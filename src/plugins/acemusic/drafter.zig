//! The pack's DSpark drafter (`drafter/`, mlx-dspark's `Qwen3DSparkModel`): five Qwen3 layers that read the LM's
//! hidden states at five logical visits and propose a block of tokens per round, quantized at the LM's bits (group
//! 64) on every linear and embedding as `load_drafter` does.
//!
//! The context: each committed LM row's taps through `fc` and `hidden_norm`, then each layer's `k_norm(k_proj)` roped
//! at the row's position, and `v_proj`. A round: the block [pending, mask x 7] at the next position attends that
//! context and itself (bidirectional, no mask), and the head scores its first `cap` rows. A row's logits add the
//! Markov bias `w2(w1[previous token])`, so the block is drawn row by row.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const resident = @import("../../sdk/weights/resident.zig");
const qwen35 = @import("qwen35.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Lin = qwen35.Lin;
const Owner = qwen35.Owner;

pub const TAPS = 5;

const Layer = struct {
    in_norm: Array,
    post_norm: Array,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: Array,
    k_norm: Array,
    gate: Lin,
    up: Lin,
    down: Lin,
};

pub const Drafter = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    own: Owner,
    layers: []Layer,
    embed: qwen35.Embedding,
    fc: Lin,
    hidden_norm: Array,
    norm: Array,
    /// The head and the Markov `w2` over the whole vocabulary, and over the music stage's rows (`Lm.music_ids`).
    head: Lin,
    head_music: Lin,
    w2: Lin,
    w2_music: Lin,
    w1: qwen35.Embedding,
    /// The LM's logical visits whose outputs the context reads, in order.
    taps: [TAPS]usize,
    mask_id: u32,
    block: c_int,
    heads: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    rope_base: f32,
    eps: f32,

    /// `dir` is the pack's `drafter/`; `depth` picks the taps (`target_layer_ids_by_depth`), `visits` bounds them,
    /// `music_ids` are the music stage's rows.
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, bits: c_int, depth: usize, visits: usize, music_ids: []const u32, s: mlx.mlx_stream) !*Drafter {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        const text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(ar, &.{ dir, "config.json" }), ar, .limited(1 << 20));
        const Cfg = struct {
            model_type: []const u8 = "",
            hidden_size: c_int,
            num_hidden_layers: usize,
            num_attention_heads: c_int,
            num_key_value_heads: c_int,
            head_dim: c_int,
            rms_norm_eps: f32 = 1e-6,
            block_size: c_int,
            mask_token_id: u32,
            markov_rank: c_int = 0,
            markov_head_type: []const u8 = "vanilla",
            hidden_act: []const u8 = "silu",
            target_layer_ids: []const usize,
            target_layer_ids_by_depth: ?std.json.ArrayHashMap([]const usize) = null,
            rope_parameters: ?struct { rope_theta: f32 = 10000, rope_type: []const u8 = "default" } = null,
            rope_theta: ?f32 = null,
        };
        const c = std.json.parseFromSliceLeaky(Cfg, ar, text, .{ .ignore_unknown_fields = true }) catch return error.BadDrafterConfig;
        // The shape this port serves: mlx-dspark's qwen3 family with a vanilla Markov head, slot 0 predicting.
        if (!std.mem.eql(u8, c.model_type, "qwen3") or !std.mem.eql(u8, c.hidden_act, "silu") or
            c.markov_rank <= 0 or !std.mem.eql(u8, c.markov_head_type, "vanilla")) return error.UnsupportedDrafter;
        if (c.block_size < 2 or c.block_size > 16 or c.num_hidden_layers == 0 or c.num_hidden_layers > 16) return error.BadDrafterConfig;
        var taps = c.target_layer_ids;
        if (c.target_layer_ids_by_depth) |by| {
            var buf: [4]u8 = undefined;
            taps = by.map.get(try std.fmt.bufPrint(&buf, "{d}", .{depth})) orelse return error.NoDrafterTaps;
        }
        if (taps.len != TAPS) return error.NoDrafterTaps;
        for (taps) |t| if (t >= visits) return error.NoDrafterTaps;
        if (c.rope_parameters) |rp| if (!std.mem.eql(u8, rp.rope_type, "default")) return error.UnsupportedDrafter;

        const d = try a.create(Drafter);
        errdefer a.destroy(d);
        d.* = .{
            .a = a,
            .s = s,
            .own = .{ .a = a, .s = s },
            .layers = &.{},
            .embed = undefined,
            .fc = undefined,
            .hidden_norm = undefined,
            .norm = undefined,
            .head = undefined,
            .head_music = undefined,
            .w2 = undefined,
            .w2_music = undefined,
            .w1 = undefined,
            .taps = taps[0..TAPS].*,
            .mask_id = c.mask_token_id,
            .block = c.block_size,
            .heads = c.num_attention_heads,
            .kv_heads = c.num_key_value_heads,
            .head_dim = c.head_dim,
            .rope_base = if (c.rope_parameters) |rp| rp.rope_theta else c.rope_theta orelse 10000,
            .eps = c.rms_norm_eps,
        };
        errdefer d.own.deinit();
        d.layers = try a.alloc(Layer, c.num_hidden_layers);
        errdefer a.free(d.layers);
        var w = try resident.loadWeightsFile(a, dir, "model.safetensors");
        defer w.deinit();
        const own = &d.own;
        var buf: [128]u8 = undefined;
        for (d.layers, 0..) |*l, i| {
            const name = struct {
                fn f(b: []u8, index: usize, rest: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ index, rest });
                }
            }.f;
            l.* = .{
                .in_norm = try own.takeAs(&w, try name(&buf, i, "input_layernorm.weight"), .bfloat16),
                .post_norm = try own.takeAs(&w, try name(&buf, i, "post_attention_layernorm.weight"), .bfloat16),
                .q = try own.lin(&w, try name(&buf, i, "self_attn.q_proj.weight"), bits),
                .k = try own.lin(&w, try name(&buf, i, "self_attn.k_proj.weight"), bits),
                .v = try own.lin(&w, try name(&buf, i, "self_attn.v_proj.weight"), bits),
                .o = try own.lin(&w, try name(&buf, i, "self_attn.o_proj.weight"), bits),
                .q_norm = try own.takeAs(&w, try name(&buf, i, "self_attn.q_norm.weight"), .bfloat16),
                .k_norm = try own.takeAs(&w, try name(&buf, i, "self_attn.k_norm.weight"), .bfloat16),
                .gate = try own.lin(&w, try name(&buf, i, "mlp.gate_proj.weight"), bits),
                .up = try own.lin(&w, try name(&buf, i, "mlp.up_proj.weight"), bits),
                .down = try own.lin(&w, try name(&buf, i, "mlp.down_proj.weight"), bits),
            };
        }
        d.embed = try qwen35.Embedding.load(own, &w, "embed_tokens.weight", bits);
        d.fc = try own.lin(&w, "fc.weight", bits);
        d.hidden_norm = try own.takeAs(&w, "hidden_norm.weight", .bfloat16);
        d.norm = try own.takeAs(&w, "norm.weight", .bfloat16);
        d.head = try own.lin(&w, "lm_head.weight", bits);
        d.w1 = try qwen35.Embedding.load(own, &w, "markov_head.markov_w1.weight", bits);
        d.w2 = try own.lin(&w, "markov_head.markov_w2.weight", bits);
        d.head_music = try d.rows(d.head, music_ids);
        d.w2_music = try d.rows(d.w2, music_ids);
        const hidden = ops.shape(d.fc.w)[0];
        if (hidden != c.hidden_size or c.num_attention_heads * c.head_dim != ops.shape(d.layers[0].q.w)[0]) return error.BadDrafterWeights;
        return d;
    }

    pub fn shareTables(d: *Drafter, embed: qwen35.Embedding, music: Lin) !void {
        inline for (.{ "w", "scales", "biases" }) |field| {
            try shareBuffer(&@field(d.embed, field), @field(embed, field));
            try shareBuffer(&@field(d.head, field), @field(embed, field));
            try shareBuffer(&@field(d.head_music, field), @field(music, field));
        }
    }

    pub fn deinit(d: *Drafter) void {
        d.own.deinit();
        d.a.free(d.layers);
        d.a.destroy(d);
    }

    /// A head's rows `ids` (quantization is per row, so rows gather cleanly; the reference's `_rows_of`).
    fn rows(d: *Drafter, l: Lin, ids: []const u32) !Lin {
        var g = Graph.init(d.a, d.s);
        defer g.deinit();
        const index = try g.fromSlice(u32, ids, &.{@intCast(ids.len)});
        var out: Lin = .{ .w = try d.own.adopt(g.escape(try g.contiguous(try g.take(l.w, index, 0)))), .bits = l.bits };
        if (l.bits != 0) {
            out.scales = try d.own.adopt(g.escape(try g.contiguous(try g.take(l.scales, index, 0))));
            out.biases = try d.own.adopt(g.escape(try g.contiguous(try g.take(l.biases, index, 0))));
        }
        return out;
    }

    /// Per layer the context's K (roped) and V, with a block's worth of scratch rows past `len`.
    pub const Context = struct {
        d: *const Drafter,
        k: []Array,
        v: []Array,
        len: c_int = 0,
        cap: c_int,

        pub fn deinit(c: *Context) void {
            for (c.k, c.v) |k, v| {
                if (k.ctx != null) _ = mlx.mlx_array_free(k);
                if (v.ctx != null) _ = mlx.mlx_array_free(v);
            }
            c.d.a.free(c.k);
            c.d.a.free(c.v);
        }

        pub fn arrays(c: *const Context, out: *std.ArrayList(Array), a: std.mem.Allocator) !void {
            for (c.k, c.v) |k, v| if (k.ctx != null) try out.appendSlice(a, &.{ k, v });
        }
    };

    /// A context for `capacity` committed rows.
    pub fn context(d: *const Drafter, capacity: usize) !Context {
        const k = try d.a.alloc(Array, d.layers.len);
        errdefer d.a.free(k);
        const v = try d.a.alloc(Array, d.layers.len);
        @memset(k, .{ .ctx = null });
        @memset(v, .{ .ctx = null });
        return .{ .d = d, .k = k, .v = v, .cap = @as(c_int, @intCast(capacity)) + d.block };
    }

    /// `taps` [1, n, 5 * hidden] (the LM's rows at the context's next positions) join the context (`update_context`).
    pub fn extend(d: *const Drafter, ctx: *Context, taps: Array) !void {
        var g = Graph.init(d.a, d.s);
        defer g.deinit();
        const n = ops.shape(taps)[1];
        if (ctx.len + n + d.block > ctx.cap) return error.ContextFull;
        const fused = try g.rmsNorm(try d.fc.apply(&g, taps), d.hidden_norm, d.eps);
        for (d.layers, 0..) |*l, i| {
            const kv = try d.keyValue(&g, l, fused, ctx.len);
            try d.write(&g, ctx, i, kv, ctx.len);
        }
        ctx.len += n;
    }

    /// A layer's K (normed, roped at `pos`) and V of `x` [1, n, hidden], as [1, kv_heads, n, head_dim].
    fn keyValue(d: *const Drafter, g: *Graph, l: *const Layer, x: Array, pos: c_int) ![2]Array {
        const n = ops.shape(x)[1];
        const perm = [_]c_int{ 0, 2, 1, 3 };
        const k = try g.transpose(try g.rmsNorm(try g.reshape(try l.k.apply(g, x), &.{ 1, n, d.kv_heads, d.head_dim }), l.k_norm, d.eps), &perm);
        const v = try g.transpose(try g.reshape(try l.v.apply(g, x), &.{ 1, n, d.kv_heads, d.head_dim }), &perm);
        return .{ try g.rope(k, d.head_dim, d.rope_base, pos), v };
    }

    /// Writes rows at `pos` of layer `i`'s K/V in place (the old handles released so MLX can donate the buffers).
    fn write(d: *const Drafter, g: *Graph, ctx: *Context, i: usize, kv: [2]Array, pos: c_int) !void {
        const n = ops.shape(kv[0])[2];
        inline for (.{ &ctx.k[i], &ctx.v[i] }, 0..) |slot, j| {
            if (slot.ctx == null) {
                var z = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 1, d.kv_heads, ctx.cap, d.head_dim }, 4, .bfloat16, d.s));
                slot.* = z;
            }
            const lo = [_]c_int{ 0, 0, pos, 0 };
            const hi = [_]c_int{ 1, d.kv_heads, pos + n, d.head_dim };
            const next = g.escape(try g.sliceUpdate(slot.*, try g.astype(kv[j], .bfloat16), &lo, &hi));
            _ = mlx.mlx_array_free(slot.*);
            slot.* = next;
        }
    }

    /// The block [pending, mask...] at the context's next position: its first `cap` rows' base logits [cap, V] f32
    /// over the stage's rows (`music`: `head_music`). `pending` is the token [1] (int32 or uint32) on the device.
    pub fn propose(d: *const Drafter, ctx: *Context, pending: Array, cap: c_int, music: bool) !Array {
        var g = Graph.init(d.a, d.s);
        defer g.deinit();
        const masks = try g.full(&.{d.block - 1}, try g.scalar(@floatFromInt(d.mask_id), .float32), .uint32);
        const ids = try g.concat(&.{ try g.astype(pending, .uint32), masks }, 0);
        var h = try g.expandDims(try d.embed.lookup(&g, ids), 0);
        const pos = ctx.len;
        const total = pos + d.block;
        const perm = [_]c_int{ 0, 2, 1, 3 };
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.head_dim)));
        for (d.layers, 0..) |*l, i| {
            var s = g.scope();
            defer s.deinit();
            const xn = try s.rmsNorm(h, l.in_norm, d.eps);
            const q = try s.rope(try s.transpose(try s.rmsNorm(try s.reshape(try l.q.apply(&s, xn), &.{ 1, d.block, d.heads, d.head_dim }), l.q_norm, d.eps), &perm), d.head_dim, d.rope_base, pos);
            // The block's K/V go into the scratch rows past the context; the next `extend` overwrites them.
            try d.write(&s, ctx, i, try d.keyValue(&s, l, xn, pos), pos);
            const keys = try s.sliceAxis(ctx.k[i], 2, 0, total);
            const values = try s.sliceAxis(ctx.v[i], 2, 0, total);
            const o = try s.sdpa(q, keys, values, scale, .none);
            const att = try l.o.apply(&s, try s.reshape(try s.transpose(o, &perm), &.{ 1, d.block, d.heads * d.head_dim }));
            const r = try s.add(h, att);
            const rn = try s.rmsNorm(r, l.post_norm, d.eps);
            const mlp = try l.down.apply(&s, try qwen35.swiglu(&s, try l.gate.apply(&s, rn), try l.up.apply(&s, rn)));
            h = try g.keep(try s.add(r, mlp));
        }
        const out = try g.rmsNorm(try g.sliceAxis(h, 1, 0, cap), d.norm, d.eps);
        const logits = try (if (music) &d.head_music else &d.head).apply(&g, out);
        return g.escape(try g.astype(try g.reshape(logits, &.{ cap, -1 }), .float32));
    }

    /// The Markov bias [V] f32 after the token `previous` ([1] on the device): `w2(w1[previous])` over the stage's rows.
    pub fn markov(d: *const Drafter, g: *Graph, previous: Array, music: bool) !Array {
        const e = try d.w1.lookup(g, try g.astype(previous, .uint32));
        const bias = try (if (music) &d.w2_music else &d.w2).apply(g, e);
        return g.astype(try g.reshape(bias, &.{-1}), .float32);
    }
};

// Both owners have materialized contiguous tables. Keep their independent
// handles and share only the backing storage that matches byte for byte.
fn shareBuffer(dst: *Array, src: Array) !void {
    if (dst.ctx == null or src.ctx == null or ops.dtype(dst.*) != ops.dtype(src)) return;
    if (!std.mem.eql(c_int, ops.shape(dst.*), ops.shape(src))) return;
    const n = mlx.mlx_array_size(src) * mlx.mlx_array_itemsize(src);
    const a = mlx.mlx_array_data_uint8(dst.*) orelse return;
    const b = mlx.mlx_array_data_uint8(src) orelse return;
    if (std.mem.eql(u8, a[0..n], b[0..n])) try mlx.check(mlx.mlx_array_set(dst, src));
}

test "acemusic drafter: identical tables share storage, different bytes and shapes keep their own" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const src = try g.fromSlice(u32, &.{ 1, 2, 3, 4 }, &.{ 2, 2 });
    var same = try g.fromSlice(u32, &.{ 1, 2, 3, 4 }, &.{ 2, 2 });
    var other = try g.fromSlice(u32, &.{ 1, 2, 3, 5 }, &.{ 2, 2 });
    var flat = try g.fromSlice(u32, &.{ 1, 2, 3, 4 }, &.{4});
    try shareBuffer(&same, src);
    try shareBuffer(&other, src);
    try shareBuffer(&flat, src);
    try std.testing.expect(mlx.mlx_array_data_uint32(same).? == mlx.mlx_array_data_uint32(src).?);
    try std.testing.expectEqual(@as(u32, 5), mlx.mlx_array_data_uint32(other).?[3]);
    try std.testing.expectEqualSlices(c_int, &.{4}, ops.shape(flat));
}
