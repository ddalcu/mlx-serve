//! Qwen3.5-MoE frame embeddings and the temporal codebook tower from mlx-audio fish_drama3.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const weights = @import("../../sdk/weights/load.zig");
const trunk = @import("../../sdk/bases/trunk.zig");
const qwen = @import("../qwen3_5/plugin.zig");
const Graph = ops.Graph;
const A = ops.Array;
const Allocator = std.mem.Allocator;

const Config = @import("config.zig").Config;
const params = @import("../../sdk/quant/params.zig");
const W = weights.Weights;

fn at(w: *const W, prefix: []const u8, suffix: []const u8) ?A {
    var buf: [256]u8 = undefined;
    return w.get(std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix }) catch return null);
}

fn floating(x: A) bool {
    return switch (ops.dtype(x)) {
        .float32, .float16, .bfloat16 => true,
        else => false,
    };
}

fn tensor(w: *const W, prefix: []const u8, suffix: []const u8, shape: []const i32) !A {
    const x = at(w, prefix, suffix) orelse return error.MissingWeight;
    if (!floating(x) or !std.mem.eql(i32, ops.shape(x), shape)) return error.InvalidDramaWeight;
    return x;
}

const Linear = struct {
    w: A,
    scales: A = .{},
    biases: A = .{},
    bits: i32 = 0,
    group: i32 = 0,

    fn load(w: *const W, prefix: []const u8, leaf: []const u8, input: i32, output: i32) !Linear {
        var buf: [220]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, leaf });
        const weight = at(w, name, ".weight") orelse return error.MissingWeight;
        const shape = ops.shape(weight);
        if (shape.len != 2 or shape[0] != output) return error.InvalidDramaWeight;
        const scales = at(w, name, ".scales") orelse {
            if (shape[1] != input or !floating(weight) or at(w, name, ".biases") != null) return error.InvalidDramaWeight;
            return .{ .w = weight };
        };
        const qp = params.affineParamsFromGeometry(weight, scales, @intCast(input)) orelse return error.InvalidDramaQuant;
        if (ops.dtype(weight) != .uint32 or !floating(scales) or ops.shape(scales).len != 2 or ops.shape(scales)[0] != output) return error.InvalidDramaQuant;
        return .{ .w = weight, .scales = scales, .biases = try tensor(w, name, ".biases", ops.shape(scales)), .bits = @intCast(qp.bits), .group = @intCast(qp.group_size) };
    }

    fn apply(l: Linear, g: *Graph, x: A) !A {
        if (l.bits != 0) return g.qmm(x, l.w, l.scales, l.biases, l.group, l.bits);
        return g.matmul(x, try g.transpose(l.w, &.{ 1, 0 }));
    }
};

fn skipOther(key: []const u8) bool {
    return !std.mem.startsWith(u8, key, "backbone.") and !std.mem.startsWith(u8, key, "tower.") and !std.mem.startsWith(u8, key, "semantic_head.");
}

fn backbone(a: Allocator, w: *W) !W {
    var out = W.init(a);
    errdefer out.deinit();
    var it = w.map.iterator();
    while (it.next()) |item| {
        const name = item.key_ptr.*;
        if (!std.mem.startsWith(u8, name, "backbone.")) continue;
        var buf: [256]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "language_model{s}", .{name["backbone".len..]});
        var v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_array_set(&v, item.value_ptr.*));
        try out.put(key, v);
    }
    return out;
}

const KV = struct {
    k: A = .{},
    v: A = .{},

    fn deinit(self: *KV) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
    }

    fn retain(self: KV, g: *Graph) KV {
        return .{ .k = g.escape(self.k), .v = g.escape(self.v) };
    }

    fn append(self: *KV, g: *Graph, k: A, v: A) !void {
        const keys = if (self.k.ctx == null) k else try g.concat(&.{ self.k, k }, 2);
        const values = if (self.v.ctx == null) v else try g.concat(&.{ self.v, v }, 2);
        self.deinit();
        self.* = .{ .k = g.escape(keys), .v = g.escape(values) };
    }
};

const Layer = struct {
    embed: A,
    enorm: A,
    hnorm: A,
    eh: Linear,
    attn_norm: A,
    qkv: Linear,
    qnorm: A,
    knorm: A,
    wo: Linear,
    ffn_norm: A,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    final: A,
    heads: i32,
    kv_heads: i32,
    hd: i32,

    fn load(w: *const W, c: Config, index: usize) !Layer {
        const shared = index < 4;
        var buf: [128]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "tower.{s}_layers.{d}.", .{ if (shared) "shared" else "residual", if (shared) index else index - 4 });
        const d = c.audio_decoder_config;
        const h = d.dim;
        const q = d.n_head * d.head_dim;
        const k = d.n_local_heads * d.head_dim;
        const ff = d.intermediate_size;
        const block = "transformer_layer.";
        const att = block ++ "attention.";
        const mlp = block ++ "feed_forward.";
        return .{
            .embed = try tensor(w, p, if (shared) "semantic_embedding.weight" else "codebook_embedding.weight", &.{ 4096, h }),
            .enorm = try tensor(w, p, "enorm.weight", &.{h}),
            .hnorm = try tensor(w, p, "hnorm.weight", &.{h}),
            .eh = try Linear.load(w, p, "eh_proj", 2 * h, h),
            .attn_norm = try tensor(w, p, block ++ "attention_norm.weight", &.{h}),
            .qkv = try Linear.load(w, p, att ++ "wqkv", h, 2 * (q + k)),
            .qnorm = try tensor(w, p, att ++ "q_norm.weight", &.{d.head_dim}),
            .knorm = try tensor(w, p, att ++ "k_norm.weight", &.{d.head_dim}),
            .wo = try Linear.load(w, p, att ++ "wo", q, h),
            .ffn_norm = try tensor(w, p, block ++ "ffn_norm.weight", &.{h}),
            .w1 = try Linear.load(w, p, mlp ++ "w1", h, ff),
            .w2 = try Linear.load(w, p, mlp ++ "w2", ff, h),
            .w3 = try Linear.load(w, p, mlp ++ "w3", h, ff),
            .final = try tensor(w, p, "final_layernorm.weight", &.{h}),
            .heads = d.n_head,
            .kv_heads = d.n_local_heads,
            .hd = d.head_dim,
        };
    }

    fn norm(g: *Graph, x: A, w: A) !A {
        return g.astype(try g.rmsNorm(try g.astype(x, .float32), w, 1e-6), ops.dtype(x));
    }

    fn project(l: *const Layer, g: *Graph, x: A, heads: i32, w: A, offset: i32) !A {
        const y = try g.reshape(x, &.{ 1, -1, heads, l.hd });
        const z = try g.transpose(if (w.ctx == null) y else try norm(g, y, w), &.{ 0, 2, 1, 3 });
        if (w.ctx == null) return z;
        const rotated = try g.call(mlx.mlx_fast_rope, .{ try g.astype(z, .float32), @divExact(l.hd, 4), true, mlx.mlx_optional_float.some(1e7), 1.0, offset, A{} });
        return g.astype(rotated, ops.dtype(x));
    }

    fn run(l: *const Layer, parent: *Graph, kv: *KV, hidden: A, codes: A, mask: A, extra: A) !A {
        var child = parent.scope();
        defer child.deinit();
        const g = &child;
        var e = try g.take(l.embed, codes, 0);
        e = try g.where(mask, e, try g.scalarLike(e, 0));
        if (extra.ctx != null) e = try g.add(e, extra);
        const x = try l.eh.apply(g, try g.concat(&.{ try norm(g, e, l.enorm), try norm(g, hidden, l.hnorm) }, -1));
        const fused = try l.qkv.apply(g, try norm(g, x, l.attn_norm));
        const qw = l.heads * l.hd;
        const kw = l.kv_heads * l.hd;
        const pos = if (kv.k.ctx == null) 0 else ops.shape(kv.k)[2];
        const q = try l.project(g, try g.sliceAxis(fused, 2, 0, qw), l.heads, l.qnorm, pos);
        const gate = try g.sigmoid(try g.sliceAxis(fused, 2, qw, qw * 2));
        const k = try l.project(g, try g.sliceAxis(fused, 2, qw * 2, qw * 2 + kw), l.kv_heads, l.knorm, pos);
        const v = try l.project(g, try g.sliceAxis(fused, 2, qw * 2 + kw, qw * 2 + kw * 2), l.kv_heads, .{}, pos);
        try kv.append(g, k, v);
        const out = try g.sdpa(q, kv.k, kv.v, 1 / @sqrt(@as(f32, @floatFromInt(l.hd))), if (ops.shape(x)[1] > 1) .causal else .none);
        const y = try g.reshape(try g.transpose(out, &.{ 0, 2, 1, 3 }), &.{ 1, -1, qw });
        const res = try g.add(x, try l.wo.apply(g, try g.mul(y, gate)));
        const z = try norm(g, res, l.ffn_norm);
        const mlp = try l.w2.apply(g, try g.mul(try g.silu(try l.w1.apply(g, z)), try l.w3.apply(g, z)));
        return parent.keep(try norm(g, try g.add(res, mlp), l.final));
    }
};

const abi = @import("../../abi/media.zig");
const Cache = struct {
    base: trunk.Cache,
    layers: [13]KV = @splat(.{}),
    fn deinit(self: *Cache) void {
        self.base.deinit();
        for (&self.layers) |*kv| kv.deinit();
    }
};

// Shared within one prompt plan only. All continuations begin with the same user opener,
// including the lookahead label of the final system row.
pub const Prefix = struct {
    base: ?trunk.Cache.Snapshot = null,
    layers: [13]KV = @splat(.{}),
    oversized: bool = false,

    pub fn deinit(self: *Prefix) void {
        if (self.base) |*snap| snap.deinit();
        for (&self.layers) |*kv| kv.deinit();
    }

    fn save(self: *Prefix, g: *Graph, cache: *const Cache) !void {
        const bytes = @import("../../sdk/kv/cache.zig").arrayBytes;
        var snap = try cache.base.snapshot();
        var total = snap.kv.bytes();
        for (snap.states) |state| total += bytes(state.conv) + bytes(state.ssm);
        for (cache.layers) |kv| total += bytes(kv.k) + bytes(kv.v);
        if (total > @import("config.zig").prefix_budget) {
            snap.deinit();
            self.oversized = true;
            return;
        }
        self.base = snap;
        for (&self.layers, cache.layers) |*dst, kv| dst.* = kv.retain(g);
    }

    fn restore(self: *const Prefix, g: *Graph, cache: *Cache) !void {
        try cache.base.restore(&self.base.?);
        for (&cache.layers, self.layers) |*dst, kv| dst.* = kv.retain(g);
    }
};

pub const Sampler = struct {
    seed: u64,
    temperature: f32 = 1,
    top_p: f32 = 0.9,
    top_k: i32 = 4097,

    // Nucleus mass is computed before top-k. The semantic draw keeps the crossing token (which can be EOS).
    fn sample(self: *Sampler, g: *Graph, x: A, k: i32, top_p: f32, temp: f32, main: bool) !A {
        const logits = try g.reshape(try g.astype(x, .float32), &.{-1});
        if (temp == 0 or k == 1) return g.reshape(try g.astype(try g.argmax(logits, 0, false), .int32), &.{ 1, 1 });
        const scaled = try g.mulScalar(logits, 1 / @max(1e-5, temp));
        const desc = try g.neg(scaled);
        const ids = if (k == ops.shape(logits)[0]) try g.argsort(desc, 0) else blk: {
            const subset = try g.sliceAxis(try g.argpartition(desc, k - 1, 0), 0, 0, k);
            break :blk try g.take(subset, try g.argsort(try g.take(desc, subset, 0), 0), 0);
        };
        const values = try g.take(scaled, ids, 0);
        const probs = try g.take(try g.softmax(scaled, 0, true), ids, 0);
        const passed = try g.call(mlx.mlx_cumsum_axis, .{ probs, 0, false, !main, mlx.mlx_optional_dtype.none() });
        const cutoff = try g.maximum(try g.scalar(top_p, .float32), try g.sliceAxis(passed, 0, 0, 1));
        const masked = try g.where(try g.greater(passed, cutoff), try g.scalar(-std.math.inf(f32), .float32), values);
        const key = try g.call(mlx.mlx_random_key, .{self.seed});
        self.seed +%= 1;
        const choice = try g.call(mlx.mlx_random_categorical, .{ masked, 0, key });
        return g.reshape(try g.astype(try g.take(ids, choice, 0), .int32), &.{ 1, 1 });
    }

    fn draw(self: *Sampler, g: *Graph, _: usize, x: A) !A {
        return self.sample(g, x, @min(30, self.top_k), self.top_p, self.temperature, false);
    }
};

fn readId(x: A) !i32 {
    try ops.eval(x);
    return (mlx.mlx_array_data_int32(x) orelse return error.NoData)[0];
}

pub const Model = struct {
    layers: [13]Layer,
    heads: [9]Linear,
    base: trunk.Trunk,
    w: W,
    head: Linear,
    table: A,
    codebooks: A,
    begin: i32,

    pub fn init(io: std.Io, a: Allocator, dir: []const u8, s: ops.Stream, c: Config) !Model {
        // No vocabulary head in this conversion. Only the final hidden rows are read.
        const overrides =
            \\{"model_type":"qwen3_5_moe","tie_word_embeddings":true,"text_config":{"model_type":"qwen3_5_moe_text","tie_word_embeddings":true,"full_attention_interval":4}}
        ;
        var base = try trunk.Trunk.parse(io, a, dir, &.{&qwen.table}, overrides);
        errdefer base.close(false);
        base.settings_json = "{\"int8_prefill\":false}";
        var w = try weights.loadWeightsOpt(io, a, dir, .{ .skip = skipOther });
        errdefer w.deinit();
        const t = c.text_config;
        const h = t.hidden_size;
        const head = try Linear.load(&w, "", "semantic_head", h, 4097);
        const codes = try tensor(&w, "tower.", "codebook_embeddings.weight", &.{ 40960, h });
        const table = try tensor(&w, "backbone.model.", "embed_tokens.weight", &.{ t.vocab_size, h });
        var layers: [13]Layer = undefined;
        var heads: [9]Linear = undefined;
        for (&layers, 0..) |*l, i| l.* = try Layer.load(&w, c, i);
        for (&heads, 0..) |*l, i| {
            var buf: [96]u8 = undefined;
            l.* = try Linear.load(&w, "", try std.fmt.bufPrint(&buf, "tower.codebook_heads.{d}", .{i}), h, 4096);
        }
        try base.load(io, a, dir, s, try backbone(a, &w));
        w.dropPrefix("backbone.model.layers.");
        return .{ .base = base, .layers = layers, .heads = heads, .w = w, .head = head, .table = table, .codebooks = codes, .begin = c.semantic_start_token_id };
    }

    pub fn deinit(m: *Model) void {
        m.base.close(true);
        m.w.deinit();
    }

    fn extras(m: *Model, g: *Graph, frames: []const [11]i32) !A {
        const n: i32 = @intCast(frames.len);
        var ids: [256][8]i32 = undefined;
        var mask: [256]bool = undefined;
        for (frames, 0..) |row, j| {
            mask[j] = row[0] >= m.begin and row[0] < m.begin + 4096;
            for (0..8) |i| ids[j][i] = row[i + 3] + @as(i32, @intCast(i + 2)) * 4096;
        }
        const ix = try g.fromSlice(i32, std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(ids[0..frames.len])), &.{ 1, n, 8 });
        const sum = try g.sum(try g.take(m.codebooks, ix, 0), 2, false);
        return g.where(try g.fromSlice(bool, mask[0..frames.len], &.{ 1, n, 1 }), sum, try g.scalarLike(sum, 0));
    }

    // A prompt row conditions the next row. Every layer advances along time, never along codebook depth.
    fn prefill(m: *Model, parent: *Graph, cache: *Cache, rows: []const [11]i32, start: usize, stop: usize, p: ?*const abi.Progress) !A {
        var i = start;
        while (i < stop) {
            var child = parent.scope();
            defer child.deinit();
            const g = &child;
            const end = @min(i + 256, stop);
            const y = try m.forward(g, &cache.base, rows[i..end]);
            const labelled = @min(end, rows.len - 1);
            const n: i32 = @intCast(labelled - i);
            var h = y;
            if (n > 0) {
                if (labelled != end) h = try g.sliceAxis(y, 1, 0, n);
                const extra = try m.extras(g, rows[i..labelled]);
                const next = try g.fromSlice(i32, std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(rows[i + 1 .. labelled + 1])), &.{ n, 11 });
                const mask = try m.semantic(g, try g.sliceAxis(next, 1, 0, 1));
                for (&m.layers, &cache.layers, 0..) |*l, *kv, j| {
                    const col: i32 = @intCast(if (j < 4) 1 else j - 3);
                    const codes = try g.reshape(try g.sliceAxis(next, 1, col, col + 1), &.{ 1, n });
                    h = try l.run(g, kv, h, codes, mask, if (j == 0) extra else .{});
                }
            }
            try ops.evalMany(&.{ y, h });
            if (p) |progress| if (progress.boundary(progress.ctx)) return error.Cancelled;
            const len: i32 = @intCast(end - i);
            if (end == stop) return parent.keep(try g.sliceAxis(y, 1, len - 1, len));
            i = end;
        }
        return error.EmptyPrompt;
    }

    fn semantic(m: *Model, g: *Graph, ids: A) !A {
        const low = try g.greater(ids, try g.scalarLike(ids, @floatFromInt(m.begin - 1)));
        const high = try g.less(ids, try g.scalarLike(ids, @floatFromInt(m.begin + 4096)));
        return g.where(low, high, low);
    }

    fn residual(m: *Model, g: *Graph, cache: *Cache, hidden: A, frame: [11]i32, c0: A, choice: anytype) !A {
        const extra = try m.extras(g, &.{frame});
        const mask = try g.ones(&.{ 1, 1, 1 }, .bool_);
        var h = hidden;
        var codes: [10]A = undefined;
        codes[0] = c0;
        for (&m.layers, &cache.layers, 0..) |*l, *kv, i| {
            h = try l.run(g, kv, h, if (i < 4) c0 else codes[i - 4], mask, if (i == 0) extra else .{});
            if (i >= 4) codes[i - 3] = try choice.draw(g, i - 4, try m.heads[i - 4].apply(g, h));
        }
        return g.concat(&codes, 1);
    }

    pub fn generate(m: *Model, a: Allocator, prompt: @import("prompt.zig").Prompt, rng: *Sampler, limit: usize, sink: anytype, prefix: ?*Prefix) ![][10]i32 {
        const rows = prompt.frames;
        const p = sink.p;
        var cache: Cache = .{ .base = try trunk.Cache.init(m.w.allocator, m.base.parsed.shell.num_hidden_layers) };
        defer cache.deinit();
        var root = Graph.init(m.w.allocator, m.base.s);
        defer root.deinit();
        if (prefix != null and prefix.?.base != null) {
            try prefix.?.restore(&root, &cache);
        } else {
            _ = try m.prefill(&root, &cache, rows, 0, prompt.system_rows, p);
            if (prefix) |saved| if (!saved.oversized) try saved.save(&root, &cache);
        }
        const first = try m.prefill(&root, &cache, rows, prompt.system_rows, rows.len, p);
        const codes = try a.alloc([10]i32, limit);
        var count: usize = 0;
        var frame = rows[rows.len - 1];
        var history: [16]i32 = @splat(-1);
        const recent = rows[rows.len -| 16..];
        for (recent, 0..) |row, i| history[i] = row[0] - m.begin;
        var sent: usize = 0;
        for (0..limit) |i| {
            var g = root.scope();
            defer g.deinit();
            const h = if (i == 0) first else try m.forward(&g, &cache.base, &.{frame});
            const logits = try m.head.apply(&g, h);
            var main = try rng.sample(&g, logits, rng.top_k, rng.top_p, rng.temperature, true);
            var id = try readId(main);
            if (id != 4096 and std.mem.indexOfScalar(i32, &history, id) != null) {
                main = try rng.sample(&g, logits, 30, 0.95, 1, true);
                id = try readId(main);
            }
            if (id == 4096) {
                // Fish emits semantic zero immediately before EOS. Decoding it leaves a click.
                if (count != 0 and codes[count - 1][0] == 0) count -= 1;
                break;
            }
            history[(recent.len + i) % 16] = id;
            const result = try g.contiguous(try m.residual(&g, &cache, h, frame, main, rng));
            try ops.eval(result);
            codes[count] = (mlx.mlx_array_data_int32(result) orelse return error.NoData)[0..10].*;
            frame[0] = m.begin + id;
            frame[1..].* = codes[count];
            count += 1;
            if (p.boundary(p.ctx)) return error.Cancelled;
            sink.progress();
            const ready = count - @as(usize, @intFromBool(id == 0));
            if (ready - sent >= sink.interval()) {
                try sink.send(codes[sent..ready]);
                sent = ready;
            }
        } else {
            @import("../../sdk/media/progress.zig").markTruncated(p);
        }
        if (count > sent) try sink.send(codes[sent..count]);
        return codes[0..count];
    }
    fn forward(m: *Model, g: *Graph, cache: *trunk.Cache, frames: []const [11]i32) !A {
        const n: i32 = @intCast(frames.len);
        for (frames) |row| if (row[0] < 0 or row[0] >= ops.shape(m.table)[0]) return error.TokenizerMismatch;
        const data = try g.fromSlice(i32, std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(frames)), &.{ n, 11 });
        const ids = try g.reshape(try g.sliceAxis(data, 1, 0, 1), &.{ 1, n });
        const text = try g.take(m.table, ids, 0);
        const idx = try g.addScalar(try g.sliceAxis(data, 1, 2, 3), 4096);
        const codes = try g.take(m.codebooks, try g.reshape(idx, &.{ 1, n }), 0);
        const mixed = try g.mulScalar(try g.add(text, codes), std.math.sqrt1_2);
        const audio = try m.semantic(g, ids);
        const embeds = try g.where(try g.expandDims(audio, 2), mixed, text);
        return g.adopt(try m.base.forward(cache, ids, .{ .embeds = embeds }));
    }
};
fn compare(g: *Graph, name: []const u8, got: A, want: A) !void {
    const x = try g.contiguous(try g.astype(got, .float32));
    try ops.evalMany(&.{ x, want });
    const n = mlx.mlx_array_size(want);
    try std.testing.expectEqual(n, mlx.mlx_array_size(x));
    const a = mlx.mlx_array_data_float32(x).?;
    const b = mlx.mlx_array_data_float32(want).?;
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (0..n) |i| {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    const cos = ab / @sqrt(aa * bb);
    const rms = @sqrt(aa / bb);
    std.debug.print("{s}: cos {d:.6}, rms {d:.5}\n", .{ name, cos, rms });
    try std.testing.expect(cos > 0.995 and @abs(rms - 1) < 0.03);
}

test "fish_drama3 teacher-forced backbone and audio heads match mlx-audio" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DRAMA3_MODEL") orelse return error.SkipZigTest);
    const fx = std.mem.span(std.c.getenv("DRAMA3_FIXTURE") orelse return error.SkipZigTest);
    const a = std.heap.c_allocator;
    var ref = try weights.loadWeightsSingleFile(a, fx);
    defer ref.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const path = try std.fmt.allocPrint(aa, "{s}/config.json", .{dir});
    const c = try Config.parse(aa, try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, aa, .limited(1 << 20)));
    const s = mlx.gpuStream();
    var m = try Model.init(std.testing.io, a, dir, s, c);
    defer m.deinit();
    var cache: Cache = .{ .base = try trunk.Cache.init(a, c.text_config.num_hidden_layers) };
    defer cache.deinit();
    var g = Graph.init(a, s);
    defer g.deinit();
    const prompt = ref.get("prompt").?;
    try ops.eval(prompt);
    const rows: [*]const [11]i32 = @ptrCast(mlx.mlx_array_data_int32(prompt).?);
    const n: usize = @intCast(ops.shape(prompt)[0]);
    var tok = try @import("../../sdk/tokenizer/tokenizer.zig").loadTokenizerAny(std.testing.io, a, dir);
    defer tok.deinit();
    const built = try @import("prompt.zig").build(aa, &tok, &.{}, &.{}, "The garden stays open until sunset.");
    try std.testing.expectEqualSlices([11]i32, rows[0..n], built.frames);
    _ = try m.prefill(&g, &cache, built.frames, 0, built.system_rows, null);
    var prefix: Prefix = .{};
    defer prefix.deinit();
    try prefix.save(&g, &cache);
    try std.testing.expect(prefix.base != null);
    var h = try m.prefill(&g, &cache, built.frames, built.system_rows, n, null);
    var frame = rows[n - 1];
    inline for (0..4) |index| {
        const suffix = std.fmt.comptimePrint("{d}", .{index});
        try compare(&g, "hidden" ++ suffix, h, ref.get("hidden" ++ suffix).?);
        try compare(&g, "semantic" ++ suffix, try m.head.apply(&g, h), ref.get("semantic" ++ suffix).?);
        const target = ref.get("frame" ++ suffix).?;
        try ops.eval(target);
        const next = mlx.mlx_array_data_int32(target).?[0..11].*;
        const Forced = struct {
            row: [11]i32,
            scores: [9]A = undefined,
            fn draw(self: *@This(), graph: *Graph, i: usize, x: A) !A {
                self.scores[i] = x;
                return graph.fromSlice(i32, &.{self.row[i + 2]}, &.{ 1, 1 });
            }
        };
        var forced: Forced = .{ .row = next };
        _ = try m.residual(&g, &cache, h, frame, try g.fromSlice(i32, &.{next[1]}, &.{ 1, 1 }), &forced);
        const heads = ref.get("heads" ++ suffix).?;
        for (forced.scores, 0..) |got, j| {
            const col: i32 = @intCast(j);
            const want = try g.contiguous(try g.sliceAxis(heads, 1, col, col + 1));
            var buf: [32]u8 = undefined;
            try compare(&g, try std.fmt.bufPrint(&buf, "frame" ++ suffix ++ ".head{d}", .{j + 1}), got, want);
        }
        frame = next;
        if (index < 3) h = try m.forward(&g, &cache.base, &.{frame});
    }

    // The first continuation must not have written into the saved backbone or tower.
    var replay: Cache = .{ .base = try trunk.Cache.init(a, c.text_config.num_hidden_layers) };
    defer replay.deinit();
    try prefix.restore(&g, &replay);
    const again = try m.prefill(&g, &replay, built.frames, built.system_rows, n, null);
    try compare(&g, "restored hidden", again, ref.get("hidden0").?);
    for (replay.layers, prefix.layers) |current, saved| {
        try std.testing.expectEqual(@as(i32, @intCast(built.system_rows)), ops.shape(saved.k)[2]);
        try std.testing.expectEqual(@as(i32, @intCast(n - 1)), ops.shape(current.k)[2]);
    }

    var codes: [263][10]i32 = undefined;
    for (&codes, 0..) |*row, j| {
        for (row, 0..) |*code, k| code.* = @intCast((j * 10 + k) * 317 % 4096);
    }
    const clone = try @import("prompt.zig").build(aa, &tok, &.{.{ .text = "A recording.", .codes = &codes }}, &.{.{ .text = "Hello.", .codes = codes[0..3] }}, "<|speaker:1|> [laughs] Hello again!");
    const context = ref.get("context").?;
    try ops.eval(context);
    const expected: [*]const [11]i32 = @ptrCast(mlx.mlx_array_data_int32(context).?);
    try std.testing.expectEqualSlices([11]i32, expected[0..@intCast(ops.shape(context)[0])], clone.frames);
    var fresh: Cache = .{ .base = try trunk.Cache.init(a, c.text_config.num_hidden_layers) };
    defer fresh.deinit();
    _ = try m.prefill(&g, &fresh, clone.frames, 0, clone.system_rows, null);
    h = try m.prefill(&g, &fresh, clone.frames, clone.system_rows, clone.frames.len, null);
    try compare(&g, "conditioned", try m.head.apply(&g, h), ref.get("conditioned").?);
    const bank = try @import("prompt.zig").build(aa, &tok, &.{
        .{ .text = "<|speaker:0|> Ready.", .codes = codes[0..3] },
        .{ .text = "<|speaker:1|> Here we are.", .codes = codes[1..4] },
        .{ .text = "<|speaker:2|> Good evening.", .codes = codes[2..5] },
    }, &.{}, "<|speaker:2|> [very happy, slow] Hello!");
    const oracle = ref.get("bank").?;
    try ops.eval(oracle);
    const bank_rows: [*]const [11]i32 = @ptrCast(mlx.mlx_array_data_int32(oracle).?);
    try std.testing.expectEqualSlices([11]i32, bank_rows[0..@intCast(ops.shape(oracle)[0])], bank.frames);
}

test "fish_drama3 rejects integer scales and unquantized packed weights" {
    var w = W.init(std.testing.allocator);
    defer w.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var g = Graph.init(std.testing.allocator, cpu);
    defer g.deinit();
    try w.put("x.weight", g.escape(try g.zeros(&.{ 2, 8 }, .uint32)));
    try std.testing.expectError(error.InvalidDramaWeight, Linear.load(&w, "", "x", 64, 2));
    for ([_][]const u8{ "x.scales", "x.biases" }) |name| try w.put(name, g.escape(try g.zeros(&.{ 2, 1 }, .uint32)));
    try std.testing.expectError(error.InvalidDramaQuant, Linear.load(&w, "", "x", 64, 2));
}
