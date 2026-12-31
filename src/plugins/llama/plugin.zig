//! Llama, Mistral and Qwen2: the dense decoder base over the engine's loaded tensors. The forward is
//! `Decoder(TableEmbed, RmsNorm, Attention, SwiGlu, ResidualTail, LmHead)`; the load reads each projection through the
//! pack's quant format, joins q|k|v and gate|up rows of quantized layers (as the engine's loader did) and builds the
//! scaled rope (`sdk/config/rope_scaling.zig`). Every layer is full attention at the shell's geometry (no cache layout hook).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const bases = @import("../../sdk/bases/bases.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const rope_scaling = @import("../../sdk/config/rope_scaling.zig");
const scaled = @import("../../sdk/blocks/rope/scaled.zig");
pub const loader = @import("load.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

const b = bases.blocks;

pub const Dense = bases.Decoder(.{
    .embed = b.embed.TableEmbed,
    .norm = b.norm.RmsNorm,
    .mixer = b.attention.Attention,
    .mlp = b.mlp.SwiGlu,
    .seam = b.seam.ResidualTail,
    .head = b.head.LmHead,
    .hooks = @import("prefill.zig"),
});

comptime {
    if (Dense.batches_decode != config.batches_decode) @compileError("llama: config.batches_decode disagrees with the base");
}

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &Table(Dense).unload,
    .forward = &Table(Dense).forward,
    .cache = &.{},
    .spec = &.{ .trunk_weight = b.trunk_weight.trunkWeightHook(Loaded(Dense)) },
    .dist = &dist_hooks,
    .weights = &.{ .keep_key = &keepKey },
};

/// A pipeline span loads its own layers, and rank 0 the ends too.
fn keepKey(p: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    return config.of(p).span.keeps(key.slice());
}

/// Single-source-of-truth TP placement for dense llama-family decoders.
pub fn tpPlacement(c: *const config.Config, world_size: u32) bases.tp.TpPlacement {
    return bases.tp.TpPlacement.plan(.{
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .vocab_size = c.vocab_size,
        .tie_word_embeddings = c.tie_word_embeddings,
        .quant_bits = c.quant.bits,
        .quant_group_size = c.quant.group_size,
        .world_size = world_size,
    });
}

fn distServe(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded(Dense) = @ptrCast(@alignCast(mp));
    return run_mod.tableServe(Dense, &m.base, f, out);
}

/// Every Mac takes at least one layer; a GGUF pack's loader reads no span.
fn distSupportsPipeline(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    const c = config.of(p);
    return c.quant.mode != .gguf and c.num_hidden_layers >= hosts;
}

fn distSupportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    const c = config.of(p);
    if (c.quant.mode == .gguf) return false;
    return tpPlacement(c, hosts).canServe();
}

const dist_hooks: abi.DistHooks = .{
    .plan = &bases.span.planByEngine,
    .serve = &distServe,
    .supports_tensor = &distSupportsTensor,
    .supports_pipeline = &distSupportsPipeline,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const Linear = b.linear.Linear;

/// Every term is the engine's default arithmetic over the shell (full attention at the shell's geometry).
fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

/// A loaded model of decoder `D`: the base's weights and every array handle it holds.
pub fn Loaded(comptime D: type) type {
    return struct {
        base: bases.Model(D),
        layers: []D.Layer = &.{},
        owned: loader.Owned = .{},

        pub fn release(m: *@This()) void {
            m.owned.release();
            gpa.free(m.layers);
            m.base.shared.deinit();
        }
    };
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadDense(Dense, ctx, plainNorm) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

fn plainNorm(_: *loader.Owned, w: Array, _: *const config.Config, _: mlx.mlx_stream) !Array {
    return w;
}

/// The weight-name prefixes mlx-lm writes for a dense decoder.
pub const prefixes = [_][]const u8{ "model", "language_model.model", "model.language_model" };

/// Loads a dense decoder `D` over this family's layout (`Config`); `normOf` wraps each RMS norm weight (owned by
/// the model already) into `D`'s norm weights.
pub fn loadDense(comptime D: type, ctx: *const abi.LoadCtx, comptime normOf: anytype) !*Loaded(D) {
    const c = config.of(ctx.parsed);
    var probe_buf: [64]u8 = undefined;
    var r = try loader.Reader.open(ctx, c.block_json, &prefixes, c.span.probe(&probe_buf));
    defer r.close();
    const s = r.s;

    const M = Loaded(D);
    const m = try gpa.create(M);
    errdefer gpa.destroy(m);
    m.* = .{ .base = .{ .weights = undefined, .shared = bases.Shared.init(c.rms_norm_eps, c.rms_norm_eps), .a = gpa, .s = s, .tp = r.tp } };
    errdefer m.release();
    m.layers = try gpa.alloc(D.Layer, c.span.count);
    const o = &m.owned;

    const placement = if (r.tp.active()) tpPlacement(c, r.tp.world_size) else bases.tp.TpPlacement{};
    if (r.tp.active() and !placement.canServe()) return error.DistShardUneven;

    scaled.logScaling(ctx.parsed.shell.model_type.slice(), c.rope);
    const freqs: Array = (try scaled.freqs(c.rope, c.head_dim, c.rope_theta)) orelse .{};
    if (freqs.ctx != null) try o.own(freqs);

    const hidden = c.hidden_size;
    const q_rows = c.num_attention_heads * c.head_dim;
    const kv_rows = c.num_key_value_heads * c.head_dim;
    var nb: [256]u8 = undefined;
    for (m.layers, 0..) |*L, j| {
        const i = c.span.layer(j);
        const dec = placement.layer(i);
        const attn_row: bases.tp.Cut = if (dec.attn_sharded) .rows else .none;
        const attn_col: bases.tp.Cut = if (dec.attn_sharded) .cols else .none;
        const mlp_row: bases.tp.Cut = if (dec.mlp_sharded) .rows else .none;
        const mlp_col: bases.tp.Cut = if (dec.mlp_sharded) .cols else .none;

        const q_base = try r.name(&nb, "layers.{d}.self_attn.q_proj", .{i});
        var q = try r.projCut(q_base, hidden, q_rows, attn_row);
        q.bias = try r.biasCut(q_base, attn_row);
        const k_base = try r.name(&nb, "layers.{d}.self_attn.k_proj", .{i});
        var k = try r.projCut(k_base, hidden, kv_rows, attn_row);
        k.bias = try r.biasCut(k_base, attn_row);
        const v_base = try r.name(&nb, "layers.{d}.self_attn.v_proj", .{i});
        var v = try r.projCut(v_base, hidden, kv_rows, attn_row);
        v.bias = try r.biasCut(v_base, attn_row);
        const ow = try r.projCut(try r.name(&nb, "layers.{d}.self_attn.o_proj", .{i}), q_rows, hidden, attn_col);
        var gate = try r.projCut(try r.name(&nb, "layers.{d}.mlp.gate_proj", .{i}), hidden, c.intermediate_size, mlp_row);
        var up = try r.projCut(try r.name(&nb, "layers.{d}.mlp.up_proj", .{i}), hidden, c.intermediate_size, mlp_row);
        const down = try r.projCut(try r.name(&nb, "layers.{d}.mlp.down_proj", .{i}), c.intermediate_size, hidden, mlp_col);
        const qkv = if (q.s.ctx != null and q.bias.ctx == null and k.bias.ctx == null and v.bias.ctx == null)
            try loader.join(&r, o, &.{ &q, &k, &v })
        else
            b.linear.Joined{};
        const gu = if (gate.s.ctx != null) try loader.join(&r, o, &.{ &gate, &up }) else b.linear.Joined{};
        for ([_]Linear{ q, k, v, ow, gate, up, down }) |l| try o.linear(l);
        const input_norm = try r.need(try r.name(&nb, "layers.{d}.input_layernorm.weight", .{i}));
        try o.own(input_norm);
        const post_norm = try r.need(try r.name(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}));
        try o.own(post_norm);
        L.* = .{
            .input_norm = try normOf(o, input_norm, c, s),
            .post_norm = try normOf(o, post_norm, c, s),
            .mixer = .{
                .q = q,
                .k = k,
                .v = v,
                .o = ow,
                .qkv = qkv,
                .geo = .{
                    .heads = @intCast(c.num_attention_heads / dec.kv_head_div),
                    .kv_heads = @intCast(c.num_key_value_heads / dec.kv_head_div),
                    .head_dim = @intCast(c.head_dim),
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
                    .rope_dims = @intCast(c.head_dim),
                    .rope_base = c.rope_theta,
                    .rope_scale = rope_scaling.positionScale(c.rope),
                    .freqs = freqs,
                    .mscale = @floatCast(rope_scaling.mscale(c.rope)),
                    .ntk = rope_scaling.ntk(c.rope, c.max_position_embeddings),
                },
                .tp_sharded = dec.attn_sharded,
            },
            .mlp = .{ .gate = gate, .up = up, .down = down, .gu = gu, .rows_joined = qkv.built(), .tp_sharded = dec.mlp_sharded },
        };
    }

    // A pipeline worker's span holds no ends: its forwards start from the residual and end before the final norm
    // (`run.Stage`), so those weights are never read.
    if (!c.span.holdsEnds()) {
        m.base.weights = .{ .embed = undefined, .layers = m.layers, .final_norm = undefined, .head = undefined };
        return m;
    }
    const embed = try r.tableAt(try r.name(&nb, "embed_tokens", .{}), hidden);
    try o.linear(embed);
    const final_norm = try r.need(try r.name(&nb, "norm.weight", .{}));
    try o.own(final_norm);
    m.base.weights = .{
        .embed = .{ .table = embed, .hidden = @intCast(hidden), .act = .bfloat16 },
        .layers = m.layers,
        .final_norm = try normOf(o, final_norm, c, s),
        .head = try loader.headOf(&r, o, embed, hidden, c.tie_word_embeddings),
    };
    if (r.tp.active()) try o.evalAll();
    return m;
}

/// `ModelTable.unload` and `forward` over a model of decoder `D`.
pub fn Table(comptime D: type) type {
    return struct {
        pub fn unload(mp: *anyopaque) callconv(.c) void {
            const m: *Loaded(D) = @ptrCast(@alignCast(mp));
            m.release();
            gpa.destroy(m);
        }

        pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
            const m: *Loaded(D) = @ptrCast(@alignCast(mp));
            // The wire carries rank 0's logits request. An untied worker released its head and drains the hidden rows.
            if (m.base.tp.rank != 0 and m.base.weights.head.w.ctx == null) {
                var worker = f.*;
                worker.logits = .none;
                worker.want_hidden = true;
                return run_mod.tableForward(D, &m.base, &worker, out);
            }
            return run_mod.tableForward(D, &m.base, f, out);
        }

    };
}

/// The tiny pack the conformance suite runs: two layers, width 64, seeded random f32 weights.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const v = 64;
    const h = 64;
    const inter = 128;
    const heads = 2;
    const kv_heads = 1;
    const hd = 32;
    var tensors: std.ArrayList(sdk.fixture.Tensor) = .empty;
    var seed: u64 = 1;
    const put = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(sdk.fixture.Tensor), sd: *u64, name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            sd.* += 1;
            try list.append(al, .{ .name = name, .shape = shape, .data = try sdk.fixture.randomF32(al, sd.*, n, scale) });
        }
    }.f;
    const ones = try a.alloc(f32, h);
    @memset(ones, 1);
    try put(a, &tensors, &seed, "model.embed_tokens.weight", &.{ v, h }, 0.5);
    try put(a, &tensors, &seed, "lm_head.weight", &.{ v, h }, 0.1);
    try tensors.append(a, .{ .name = "model.norm.weight", .shape = &.{h}, .data = ones });
    for (0..2) |i| {
        const L = struct {
            fn n(al: std.mem.Allocator, li: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "model.layers.{d}.{s}", .{ li, leaf });
            }
        };
        try tensors.append(a, .{ .name = try L.n(a, i, "input_layernorm.weight"), .shape = &.{h}, .data = ones });
        try tensors.append(a, .{ .name = try L.n(a, i, "post_attention_layernorm.weight"), .shape = &.{h}, .data = ones });
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.q_proj.weight"), &.{ heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.k_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.v_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "self_attn.o_proj.weight"), &.{ h, heads * hd }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.gate_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.up_proj.weight"), &.{ inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.down_proj.weight"), &.{ h, inter }, 0.1);
    }
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,
        \\ "num_key_value_heads":1,"head_dim":32,"vocab_size":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2}
        },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6,\"eos_token_id\":[2,3]}" },
        .{ .name = "model.safetensors", .bytes = try sdk.fixture.safetensors(a, tensors.items) },
    }) };
}

// ── tests ──

test "llama dist hooks: tensor and pipeline both serve, a pipeline only as many Macs as layers, neither GGUF" {
    const testing = std.testing;
    const d = table.dist.?;
    const cfg_json =
        \\{"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":8,
        \\ "num_key_value_heads":4,"head_dim":32,"vocab_size":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2}
    ;
    var parsed: abi.Parsed = .{};
    var mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    try testing.expect(table.parse(&dir, .of(cfg_json), .of(""), null, false, &parsed).isOk());
    defer table.free_parsed(&parsed);

    try testing.expect(d.supportsPipeline(&parsed, 2));
    try testing.expect(!d.supportsPipeline(&parsed, 3));
    try testing.expect(d.supportsTensor(&parsed, 2));
    try testing.expect(d.supportsTensor(&parsed, 4));
    var spans: [4]abi.LayerSpan = undefined;
    try testing.expectEqual(@as(u32, 0), d.plan(&parsed, 2, &spans, 4));

    // A span parses to its own layers; one past the checkpoint is refused.
    var half: abi.Parsed = .{};
    try testing.expect(table.parse(&dir, .of(cfg_json), .of(""), &.{ .first = 1, .count = 1 }, false, &half).isOk());
    defer table.free_parsed(&half);
    try testing.expectEqual(@as(u32, 1), half.shell.num_hidden_layers);
    try testing.expect(!table.weights.keep_key.?(&half, .of("model.embed_tokens.weight")));
    try testing.expect(table.weights.keep_key.?(&half, .of("model.layers.1.mlp.up_proj.weight")));
    var past: abi.Parsed = .{};
    try testing.expect(!table.parse(&dir, .of(cfg_json), .of(""), &.{ .first = 1, .count = 2 }, false, &past).isOk());

    const cfg_mut: *config.Config = @ptrCast(@alignCast(parsed.private.?));
    cfg_mut.quant.mode = .gguf;
    try testing.expect(!d.supportsTensor(&parsed, 2));
    try testing.expect(!d.supportsPipeline(&parsed, 2));
}

test "llama pipeline: two and three Macs' spans, driven stage by stage, give one Mac's logits (prefill, then decode)" {
    const testing = std.testing;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const test_cache = @import("../../sdk/testing/cache_ops.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const layers = 3;
    const cfg_json =
        \\{"model_type":"llama","hidden_size":128,"intermediate_size":256,"num_hidden_layers":3,"num_attention_heads":8,
        \\ "num_key_value_heads":4,"head_dim":16,"vocab_size":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2,"tie_word_embeddings":false}
    ;
    var mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    const Rank = struct {
        parsed: abi.Parsed = .{},
        res: @import("../../sdk/weights/resident.zig").Resident = undefined,
        m: ?*anyopaque = null,
        cache: test_cache.TestCache = undefined,

        fn load(r: *@This(), d: *const abi.PackDir, json: []const u8, span: ?*const abi.LayerSpan, st: mlx.mlx_stream) !void {
            if (!table.parse(d, .of(json), .of(""), span, false, &r.parsed).isOk()) return error.ParseFailed;
            r.res = try testWeights(testing.allocator, layers, false);
            const src = r.res.source();
            var why: Verdict = .{};
            r.m = table.load(&.{ .model_dir = .of("/tmp/llama-pp"), .dir = d, .parsed = &r.parsed, .stream = .{ .ctx = st.ctx }, .stream_kind = .cpu, .weights = &src }, &why) orelse return error.LoadFailed;
            r.cache = try test_cache.TestCache.init(testing.allocator, r.parsed.shell.num_hidden_layers);
        }
        fn deinit(r: *@This()) void {
            if (r.m) |m| {
                table.unload(m);
                r.cache.deinit();
            }
            r.res.deinit();
            table.free_parsed(&r.parsed);
        }
        fn step(r: *@This(), serve: bool, tokens: []const u32, rows_in: Array, hidden_in: bool, logits: abi.Logits, pos: u32) !abi.ForwardOut {
            const h = [_]abi.Handle{r.cache.handle()};
            const p = [_]u32{pos};
            const sl = [_]u32{1};
            var f: abi.Forward = .{
                .mode = if (@max(tokens.len, if (rows_in.ctx != null) @as(usize, @intCast(mlx.getShape(rows_in)[1])) else 0) == 1) .decode else .prefill,
                .logits = logits,
                .want_hidden = logits == .none,
                .rows = @intCast(if (rows_in.ctx != null) mlx.getShape(rows_in)[1] else @as(c_int, @intCast(tokens.len))),
                .tokens = .of(tokens),
                .slots = .of(&sl),
                .positions = .of(&p),
                .caches = .of(&h),
                .cache_ops = &test_cache.ops,
            };
            if (hidden_in) f.hidden_in = .{ .ctx = rows_in.ctx } else f.embeds = .{ .ctx = rows_in.ctx };
            var out: abi.ForwardOut = .{};
            const v = if (serve) table.dist.?.serve(r.m.?, &f, &out) else table.forward(r.m.?, &f, &out);
            if (!v.isOk()) return error.ForwardFailed;
            return out;
        }
    };

    var whole: Rank = .{};
    defer whole.deinit();
    try whole.load(&dir, cfg_json, null, s);
    const prompt = [_]u32{ 1, 4, 9, 16, 25 };
    const next = [_]u32{36};
    var want: [2]Array = undefined;
    for ([_][]const u32{ &prompt, &next }, 0..) |toks, k| {
        const o = try whole.step(false, toks, .{}, false, .last_row, if (k == 0) 0 else prompt.len);
        want[k] = .{ .ctx = o.logits.ctx };
    }
    defer for (want) |w| {
        _ = mlx.mlx_array_free(w);
    };

    for ([_][]const abi.LayerSpan{
        &.{ .{ .first = 0, .count = 2 }, .{ .first = 2, .count = 1 } },
        &.{ .{ .first = 0, .count = 1 }, .{ .first = 1, .count = 1 }, .{ .first = 2, .count = 1 } },
    }) |spans| {
        var ranks: [3]Rank = @splat(.{});
        defer for (ranks[0..spans.len]) |*r| r.deinit();
        for (spans, 0..) |*sp, r| try ranks[r].load(&dir, cfg_json, sp, s);
        for ([_][]const u32{ &prompt, &next }, 0..) |toks, k| {
            const pos: u32 = if (k == 0) 0 else prompt.len;
            // Rank 0's layers over the ids, each worker's over the last residual, then rank 0's head.
            var h: Array = .{ .ctx = (try ranks[0].step(true, toks, .{}, false, .none, pos)).hidden.ctx };
            for (1..spans.len) |r| {
                const o = try ranks[r].step(true, &.{}, h, false, .none, pos);
                _ = mlx.mlx_array_free(h);
                h = .{ .ctx = o.hidden.ctx };
            }
            const o = try ranks[0].step(true, &.{}, h, true, .last_row, pos);
            _ = mlx.mlx_array_free(h);
            const got: Array = .{ .ctx = o.logits.ctx };
            defer _ = mlx.mlx_array_free(got);
            try testing.expect(try @import("../../sdk/testing/parity.zig").maxAbsDiffF32(got, want[k], s) < 1e-4);
        }
    }
}

test "llama loader TP refusal: fp8_block128 and fp8_rows projections return DistQuantUnsupported under active TP" {
    const testing = std.testing;
    const Resident = @import("../../sdk/weights/resident.zig").Resident;
    const Weights = @import("../../sdk/weights/resident.zig").Weights;

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = Weights.init(testing.allocator);
    defer w.deinit();

    // Probe key so Reader.open locates the "model" prefix.
    var emb = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&emb, &[_]c_int{ 8, 128 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(emb));
    try w.map.put(try testing.allocator.dupe(u8, "model.embed_tokens.weight"), emb);

    // fp8_block128 tensor: uint8 weight [128, 128] + float32 weight_scale_inv [ceil(128/64)=2, ceil(128/128)=1].
    var b128_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&b128_w, &[_]c_int{ 128, 128 }, 2, .uint8, s));
    try mlx.check(mlx.mlx_array_eval(b128_w));
    var b128_s = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&b128_s, &[_]c_int{ 2, 1 }, 2, .float32, s));
    try mlx.check(mlx.mlx_array_eval(b128_s));
    try w.map.put(try testing.allocator.dupe(u8, "model.b128.weight"), b128_w);
    try w.map.put(try testing.allocator.dupe(u8, "model.b128.weight_scale_inv"), b128_s);

    // fp8_rows tensor: uint8 weight [128, 128] + float32 1-D scales [128].
    var rows_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&rows_w, &[_]c_int{ 128, 128 }, 2, .uint8, s));
    try mlx.check(mlx.mlx_array_eval(rows_w));
    var rows_s = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&rows_s, &[_]c_int{128}, 1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(rows_s));
    try w.map.put(try testing.allocator.dupe(u8, "model.frows.weight"), rows_w);
    try w.map.put(try testing.allocator.dupe(u8, "model.frows.scales"), rows_s);

    var res = Resident.adopt(w);
    // Transfer ownership to Resident (w.deinit must not double-free).
    w = Weights.init(testing.allocator);
    defer res.deinit();
    const src = res.source();
    var mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    var parsed: abi.Parsed = .{};
    const dops: abi.DistOps = .{ .ctx = null, .rank = 0, .world_size = 2, .all_sum = undefined, .all_gather = undefined };
    const lctx: abi.LoadCtx = .{
        .model_dir = .of("/tmp/llama-fp8"),
        .dir = &dir,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .cpu,
        .weights = &src,
        .dist = &dops,
    };
    var r = try loader.Reader.open(&lctx, "{}", &prefixes, "embed_tokens.weight");
    defer r.close();
    try testing.expectError(error.DistQuantUnsupported, r.projCut("model.b128", 128, 128, .rows));
    try testing.expectError(error.DistQuantUnsupported, r.projCut("model.frows", 128, 128, .rows));
}

/// A llama pack of `layers` layers (width 128, 8 heads over 4 KV heads, biased q/k/v, an untied head): seeded f32
/// tensors, for one rank's load.
fn testWeights(al: std.mem.Allocator, layers: usize, comptime exact: bool) !@import("../../sdk/weights/resident.zig").Resident {
    const Resident = @import("../../sdk/weights/resident.zig").Resident;
    const Weights = @import("../../sdk/weights/resident.zig").Weights;

    var w = Weights.init(al);
    errdefer w.deinit();
    var seed: u64 = 9001;
    const add = struct {
        fn f(m: *Weights, a: std.mem.Allocator, sd: *u64, name: []const u8, shape: []const c_int, scale: f32) !void {
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try a.alloc(f32, total);
            defer a.free(buf);
            var rng = std.Random.DefaultPrng.init(sd.*);
            sd.* += 1;
            for (buf) |*x| x.* = (rng.random().float(f32) * 2.0 - 1.0) * scale;
            // One seeded term per output keeps split reductions independent of the BLAS summation order.
            if (exact and shape.len == 2 and !std.mem.eql(u8, name, "model.embed_tokens.weight")) {
                const width: usize = @intCast(shape[1]);
                for (buf, 0..) |*x, i| {
                    if (i % width != (13 * (i / width) + 7) % width) x.* = 0;
                }
            }
            const arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            try mlx.check(mlx.mlx_array_eval(arr));
            try m.map.put(try a.dupe(u8, name), arr);
        }
    }.f;
    const addOnes = struct {
        fn f(m: *Weights, a: std.mem.Allocator, name: []const u8, len: c_int) !void {
            const buf = try a.alloc(f32, @intCast(len));
            defer a.free(buf);
            @memset(buf, 1.0);
            const arr = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{len}, 1, .float32);
            try mlx.check(mlx.mlx_array_eval(arr));
            try m.map.put(try a.dupe(u8, name), arr);
        }
    }.f;
        try add(&w, al, &seed, "model.embed_tokens.weight", &.{ 64, 128 }, 0.4);
    try add(&w, al, &seed, "lm_head.weight", &.{ 64, 128 }, 0.15);
    try addOnes(&w, al, "model.norm.weight", 128);
    for (0..layers) |li| {
        var nb: [128]u8 = undefined;
        try addOnes(&w, al, try std.fmt.bufPrint(&nb, "model.layers.{d}.input_layernorm.weight", .{li}), 128);
        try addOnes(&w, al, try std.fmt.bufPrint(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{li}), 128);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj.weight", .{li}), &.{ 128, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj.bias", .{li}), &.{128}, 0.05);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj.weight", .{li}), &.{ 64, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj.bias", .{li}), &.{64}, 0.05);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj.weight", .{li}), &.{ 64, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj.bias", .{li}), &.{64}, 0.05);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj.weight", .{li}), &.{ 128, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj.weight", .{li}), &.{ 256, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.up_proj.weight", .{li}), &.{ 256, 128 }, 0.08);
        try add(&w, al, &seed, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj.weight", .{li}), &.{ 128, 256 }, 0.08);
    }
    return Resident.adopt(w);
}

test "llama table TP2 & TP4 end-to-end load and forward parity (prefill, decode, batched_rows, verify, worker untied head release)" {
    try checkTensor("llama", null);
}

test "llama table TP2 & TP4 tensor batch keeps three mixed positions in slot order" {
    try tensorParity("llama", null, true);
}

pub fn checkTensor(family: []const u8, comptime install: ?*const fn (*abi.DistOps) void) !void {
    try tensorParity(family, install, false);
}

fn tensorParity(family: []const u8, comptime install: ?*const fn (*abi.DistOps) void, comptime exact: bool) !void {
    const testing = std.testing;
    const tp_test = @import("../../sdk/bases/tp_test.zig");
    const test_cache = @import("../../sdk/testing/cache_ops.zig");
    const parity = @import("../../sdk/testing/parity.zig");

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const cfg_json =
        \\{"model_type":"llama","hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":8,
        \\ "num_key_value_heads":4,"head_dim":16,"vocab_size":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2,"tie_word_embeddings":false}
    ;
    const json = try std.mem.replaceOwned(u8, testing.allocator, cfg_json, "llama", family);
    defer testing.allocator.free(json);
    var parsed: abi.Parsed = .{};
    var mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    try testing.expect(table.parse(&dir, .of(json), .of(""), null, false, &parsed).isOk());
    defer table.free_parsed(&parsed);

    // Load TP1 reference model through `table.load`.
    var ref_res = try testWeights(testing.allocator, 2, exact);
    defer ref_res.deinit();
    const ref_src = ref_res.source();
    var why: Verdict = .{};
    const ref_m = table.load(&.{
        .model_dir = .of("/tmp/llama-tp"),
        .dir = &dir,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .cpu,
        .weights = &ref_src,
    }, &why) orelse return error.LoadFailed;
    defer table.unload(ref_m);

    const wide = install != null;
    const rows = 65;
    var baseline: std.ArrayList(f32) = .empty;
    defer baseline.deinit(testing.allocator);
    const data = try sdk.fixture.randomF32(testing.allocator, 17, rows * 128, 0.4);
    defer testing.allocator.free(data);
    const embeds = mlx.mlx_array_new_data(data.ptr, &.{ 1, rows, 128 }, 3, .float32);
    defer _ = mlx.mlx_array_free(embeds);
    for ([_]u32{ 2, if (wide) 2 else 4 }, 0..) |n_ranks, arm| {
        const overlap = wide and arm == 1;
        var offset: usize = 0;
        var mg: tp_test.MockGroup = undefined;
        mg.init(n_ranks, s);
        defer mg.deinit();

        var models: [4]*anyopaque = undefined;
        var loaded_n: usize = 0;
        defer for (0..loaded_n) |r| table.unload(models[r]);
        var dops: [4]abi.DistOps = undefined;
        for (0..n_ranks) |r| {
            var res = try testWeights(testing.allocator, 2, exact);
            defer res.deinit();
            const src = res.source();
            dops[r] = mg.distOps(@intCast(r));
            if (overlap) install.?(&dops[r]);
            var v: Verdict = .{};
            models[r] = table.load(&.{
                .model_dir = .of("/tmp/llama-tp"),
                .dir = &dir,
                .parsed = &parsed,
                .stream = .{ .ctx = s.ctx },
                .stream_kind = .cpu,
                .weights = &src,
                .dist = &dops[r],
            }, &v) orelse return error.LoadFailed;
            loaded_n += 1;
            // Verify exact-handle source release during load for sharded projections and worker untied lm_head.
            try testing.expect(src.tensor("model.layers.0.self_attn.q_proj.weight").ctx == null);
            try testing.expect(src.tensor("model.layers.0.self_attn.q_proj.bias").ctx == null);
            try testing.expect(src.tensor("model.layers.0.mlp.down_proj.weight").ctx == null);
            if (r > 0) {
                try testing.expect(src.tensor("lm_head.weight").ctx == null);
            } else {
                try testing.expect(src.tensor("lm_head.weight").ctx != null);
            }
        }

        var ref_c0 = try test_cache.TestCache.init(testing.allocator, 2);
        defer ref_c0.deinit();
        var ref_c1 = try test_cache.TestCache.init(testing.allocator, 2);
        defer ref_c1.deinit();
        var ref_c2 = try test_cache.TestCache.init(testing.allocator, 2);
        defer ref_c2.deinit();
        var rc2: [4]test_cache.TestCache = undefined;
        var rc0: [4]test_cache.TestCache = undefined;
        var rc1: [4]test_cache.TestCache = undefined;
        for (0..n_ranks) |r| {
            rc2[r] = try test_cache.TestCache.init(testing.allocator, 2);
            rc0[r] = try test_cache.TestCache.init(testing.allocator, 2);
            rc1[r] = try test_cache.TestCache.init(testing.allocator, 2);
        }
        defer for (0..n_ranks) |r| {
            rc2[r].deinit();
            rc0[r].deinit();
            rc1[r].deinit();
        };

        const Step = struct { tokens: []const u32, mode: abi.Mode, logits: abi.Logits, slot: u8, embeds: abi.Array = .{} };
        for ([_]Step{
            if (wide)
                .{ .tokens = &@as([rows]u32, @splat(1)), .mode = .prefill, .logits = .all_rows, .slot = 0, .embeds = .{ .ctx = embeds.ctx } }
            else
                .{ .tokens = &.{ 1, 4, 9, 16 }, .mode = .prefill, .logits = .last_row, .slot = 0 },
            .{ .tokens = &.{ 2, 5, 8 }, .mode = .prefill, .logits = .last_row, .slot = 1 },
            .{ .tokens = &.{25}, .mode = .decode, .logits = .last_row, .slot = 0 },
            .{ .tokens = &.{ 8, 6 }, .mode = .prefill, .logits = .last_row, .slot = 3 },
            .{ .tokens = &.{ 27, 31, 12 }, .mode = .batched_rows, .logits = .all_rows, .slot = 2 },
            .{ .tokens = &.{ 33, 35, 39 }, .mode = .verify, .logits = .all_rows, .slot = 0 },
        }) |st| {
            const ref_single = if (st.slot == 3) &ref_c2 else if (st.slot == 1) &ref_c1 else &ref_c0;
            var ref_cs = [_]abi.Handle{ ref_c2.handle(), ref_c0.handle(), ref_c1.handle() };
            var ref_one = [_]abi.Handle{ref_single.handle()};
            const sids_b = [_]u32{ 4, 1, 2 };
            const sids_1 = [_]u32{st.slot + 1};
            const ref_pos_b = [_]u32{ @intCast(ref_c2.layers[0].rows), @intCast(ref_c0.layers[0].rows), @intCast(ref_c1.layers[0].rows) };
            const ref_pos_1 = [_]u32{@intCast(ref_single.layers[0].rows)};
            var ref_out: abi.ForwardOut = .{};
            const rf: abi.Forward = .{
                .mode = st.mode,
                .embeds = st.embeds,
                .logits = st.logits,
                .want_hidden = true,
                .rows = if (st.slot == 2) 1 else @intCast(st.tokens.len),
                .tokens = abi.Span(u32).of(st.tokens),
                .slots = if (st.slot == 2) abi.Span(u32).of(&sids_b) else abi.Span(u32).of(&sids_1),
                .positions = if (st.slot == 2) abi.Span(u32).of(&ref_pos_b) else abi.Span(u32).of(&ref_pos_1),
                .caches = if (st.slot == 2) abi.Span(abi.Handle).of(&ref_cs) else abi.Span(abi.Handle).of(&ref_one),
                .cache_ops = &test_cache.ops,
            };
            try testing.expect(table.forward(ref_m, &rf, &ref_out).isOk());
            defer {
                if (ref_out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = ref_out.logits.ctx });
                if (ref_out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = ref_out.hidden.ctx });
            }
            try mlx.check(mlx.mlx_array_eval(.{ .ctx = ref_out.logits.ctx }));
            try mlx.check(mlx.mlx_array_eval(.{ .ctx = ref_out.hidden.ctx }));

            mg.resetStep();
            const before = mg.collectives.load(.acquire);
            var outs: [4]abi.ForwardOut = @splat(.{});
            defer for (0..n_ranks) |r| {
                if (outs[r].logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = outs[r].logits.ctx });
                if (outs[r].hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = outs[r].hidden.ctx });
            };
            var errs: [4]?anyerror = @splat(null);
            const W = struct {
                fn go(g: *tp_test.MockGroup, rank: u32, mdl: *anyopaque, c0: *test_cache.TestCache, c1: *test_cache.TestCache, c2: *test_cache.TestCache, step: Step, out_p: *abi.ForwardOut, err_p: *?anyerror) void {
                    if (!g.enter(rank)) return;
                    defer g.leave(rank);
                    const ts = mlx.mlx_default_cpu_stream_new();
                    defer _ = mlx.mlx_stream_free(ts);
                    const lm: *Loaded(Dense) = @ptrCast(@alignCast(mdl));
                    lm.base.s = ts;
                    const single = if (step.slot == 3) c2 else if (step.slot == 1) c1 else c0;
                    var cs = [_]abi.Handle{ c2.handle(), c0.handle(), c1.handle() };
                    var one = [_]abi.Handle{single.handle()};
                    const sb = [_]u32{ 4, 1, 2 };
                    const s1 = [_]u32{step.slot + 1};
                    const pb = [_]u32{ @intCast(c2.layers[0].rows), @intCast(c0.layers[0].rows), @intCast(c1.layers[0].rows) };
                    const p1 = [_]u32{@intCast(single.layers[0].rows)};
                    const fwd: abi.Forward = .{
                        .mode = step.mode,
                        .embeds = step.embeds,
                        .logits = step.logits,
                        .want_hidden = rank == 0,
                        .rows = if (step.slot == 2) 1 else @intCast(step.tokens.len),
                        .tokens = abi.Span(u32).of(step.tokens),
                        .slots = if (step.slot == 2) abi.Span(u32).of(&sb) else abi.Span(u32).of(&s1),
                        .positions = if (step.slot == 2) abi.Span(u32).of(&pb) else abi.Span(u32).of(&p1),
                        .caches = if (step.slot == 2) abi.Span(abi.Handle).of(&cs) else abi.Span(abi.Handle).of(&one),
                        .cache_ops = &test_cache.ops,
                    };
                    const verdict = table.forward(mdl, &fwd, out_p);
                    if (!verdict.isOk()) {
                        std.debug.print("rank {d}: {s}\n", .{ rank, verdict.why.slice() });
                        err_p.* = error.ForwardFailed;
                        g.abort();
                        return;
                    }
                    if (rank == 0 and out_p.logits.ctx != null) {
                        mlx.check(mlx.mlx_array_eval(.{ .ctx = out_p.logits.ctx })) catch |e| {
                            err_p.* = e;
                            g.abort();
                            return;
                        };
                    }
                    if (out_p.hidden.ctx != null) {
                        mlx.check(mlx.mlx_array_eval(.{ .ctx = out_p.hidden.ctx })) catch |e| {
                            err_p.* = e;
                            g.abort();
                        };
                    }
                }
            };
            var th: [4]std.Thread = undefined;
            for (0..n_ranks) |r| th[r] = try std.Thread.spawn(.{}, W.go, .{ &mg, @as(u32, @intCast(r)), models[r], &rc0[r], &rc1[r], &rc2[r], st, &outs[r], &errs[r] });
            for (0..n_ranks) |r| th[r].join();
            for (0..n_ranks) |r| if (errs[r]) |e| return e;

            if (wide) {
                try testing.expectEqual(@as(u32, if (overlap and st.embeds.ctx != null) 8 else 4), mg.collectives.load(.acquire) - before);
                try testing.expect(outs[1].hidden.ctx != null);
                const h = try parity.hostF32(.{ .ctx = outs[0].hidden.ctx });
                const peer = try parity.hostF32(.{ .ctx = outs[1].hidden.ctx });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(h), std.mem.sliceAsBytes(peer));
                const logits = try parity.hostF32(.{ .ctx = outs[0].logits.ctx });
                for ([_][]const f32{ h, logits }) |part| {
                    if (overlap) {
                        try testing.expect(offset + part.len <= baseline.items.len);
                        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(baseline.items[offset..][0..part.len]), std.mem.sliceAsBytes(part));
                        offset += part.len;
                    } else try baseline.appendSlice(testing.allocator, part);
                }
                if (st.embeds.ctx != null) {
                    const ref = try parity.hostF32(.{ .ctx = ref_out.logits.ctx });
                    var err: f64 = 0;
                    var norm: f64 = 0;
                    for (logits, ref) |y, z| {
                        err += (y - z) * (y - z);
                        norm += z * z;
                    }
                    const rel = @sqrt(err / norm);
                    std.debug.print("[{s}] TP2 overlap={} vs TP1 F32 rel L2 {e}\n", .{ family, overlap, rel });
                    try testing.expect(rel <= 1e-6);
                }
            }

            // Rank 0 logits + argmax parity; workers have null logits and matching hidden root.
            try testing.expect((try parity.maxAbsDiffF32(.{ .ctx = outs[0].logits.ctx }, .{ .ctx = ref_out.logits.ctx }, s)) <= 2e-2);
            const n_rows: usize = if (st.logits == .last_row) 1 else st.tokens.len;
            const rl = try testing.allocator.alloc(f32, n_rows * 64);
            defer testing.allocator.free(rl);
            const tl = try testing.allocator.alloc(f32, n_rows * 64);
            defer testing.allocator.free(tl);
            try parity.testReadF32(.{ .ctx = ref_out.logits.ctx }, rl, s);
            try parity.testReadF32(.{ .ctx = outs[0].logits.ctx }, tl, s);
            for (0..n_rows) |ri| {
                try testing.expectEqual(std.mem.indexOfMax(f32, rl[ri * 64 ..][0..64]), std.mem.indexOfMax(f32, tl[ri * 64 ..][0..64]));
            }
            for (1..n_ranks) |r| {
                try testing.expect(outs[r].logits.ctx == null);
                try testing.expect(outs[r].hidden.ctx != null);
                if (st.mode == .batched_rows) {
                    var first: [3 * 128]f32 = undefined;
                    var other: @TypeOf(first) = undefined;
                    try parity.testReadF32(.{ .ctx = outs[0].hidden.ctx }, &first, s);
                    try parity.testReadF32(.{ .ctx = outs[r].hidden.ctx }, &other, s);
                    try testing.expectEqualSlices(u8, std.mem.asBytes(&first), std.mem.asBytes(&other));
                }
                try testing.expect((try parity.maxAbsDiffF32(.{ .ctx = outs[r].hidden.ctx }, .{ .ctx = ref_out.hidden.ctx }, s)) <= 2e-2);
            }
        }
        if (overlap) try testing.expectEqual(baseline.items.len, offset);
    }
}

test "llama GPU TP2 lazy safetensors load does not deadlock across CPU collective fence" {
    const testing = std.testing;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const test_cache = @import("../../sdk/testing/cache_ops.zig");
    const Resident = @import("../../sdk/weights/resident.zig").Resident;
    const Weights = @import("../../sdk/weights/resident.zig").Weights;

    const s = mlx.gpuStream();
    const cfg_json =
        \\{"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":8,
        \\ "num_key_value_heads":4,"head_dim":32,"vocab_size":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
        \\ "max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":2,"tie_word_embeddings":true}
    ;
    var parsed: abi.Parsed = .{};
    var mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    try testing.expect(table.parse(&dir, .of(cfg_json), .of(""), null, false, &parsed).isOk());
    defer table.free_parsed(&parsed);

    // Build a real safetensors file on disk and load it via `mlx_load_safetensors` on the CPU stream
    // so replicated tensors (embed_tokens, norms) enter `table.load` as genuine lazy `Load` primitives.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var tensors: std.ArrayList(sdk.fixture.Tensor) = .empty;
    var seed: u64 = 1234;
    const put = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(sdk.fixture.Tensor), sd: *u64, name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            sd.* += 1;
            try list.append(al, .{ .name = name, .shape = shape, .data = try sdk.fixture.randomF32(al, sd.*, n, scale) });
        }
    }.f;
    const ones = try aa.alloc(f32, 256);
    @memset(ones, 1.0);
    try put(aa, &tensors, &seed, "model.embed_tokens.weight", &.{ 64, 256 }, 0.1);
    try tensors.append(aa, .{ .name = "model.norm.weight", .shape = &.{256}, .data = ones });
    for (0..2) |li| {
        try tensors.append(aa, .{ .name = try std.fmt.allocPrint(aa, "model.layers.{d}.input_layernorm.weight", .{li}), .shape = &.{256}, .data = ones });
        try tensors.append(aa, .{ .name = try std.fmt.allocPrint(aa, "model.layers.{d}.post_attention_layernorm.weight", .{li}), .shape = &.{256}, .data = ones });
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.self_attn.q_proj.weight", .{li}), &.{ 256, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.self_attn.k_proj.weight", .{li}), &.{ 128, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.self_attn.v_proj.weight", .{li}), &.{ 128, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.self_attn.o_proj.weight", .{li}), &.{ 256, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.mlp.gate_proj.weight", .{li}), &.{ 512, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.mlp.up_proj.weight", .{li}), &.{ 512, 256 }, 0.05);
        try put(aa, &tensors, &seed, try std.fmt.allocPrint(aa, "model.layers.{d}.mlp.down_proj.weight", .{li}), &.{ 256, 512 }, 0.05);
    }
    const st_bytes = try sdk.fixture.safetensors(aa, tensors.items);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = st_bytes });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const tdir = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tdir}, 0);

    const load_s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(load_s);
    var st_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(st_map);
    var st_meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(st_meta);
    try mlx.check(mlx.mlx_load_safetensors(&st_map, &st_meta, st_path.ptr, load_s));

    var w = Weights.init(testing.allocator);
    const it = mlx.mlx_map_string_to_array_iterator_new(st_map);
    defer _ = mlx.mlx_map_string_to_array_iterator_free(it);
    var key_ptr: ?[*:0]const u8 = null;
    var val_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(val_arr);
    while (mlx.mlx_map_string_to_array_iterator_next(&key_ptr, &val_arr, it) == 0) {
        var copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&copy, val_arr));
        try w.map.put(try testing.allocator.dupe(u8, std.mem.span(key_ptr.?)), copy);
    }
    var res = Resident.adopt(w);
    defer res.deinit();
    const src = res.source();

    const FakeCpuSum = struct {
        fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const cs = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cs);
            var r = mlx.mlx_array_new();
            mlx.check(mlx.mlx_copy(&r, .{ .ctx = x.ctx }, cs)) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
            out.* = .{ .ctx = r.ctx };
            return .ok;
        }
        fn gather(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
            return .ok;
        }
    };
    const dops: abi.DistOps = .{ .ctx = null, .rank = 0, .world_size = 2, .all_sum = &FakeCpuSum.sum, .all_gather = &FakeCpuSum.gather };
    var why: Verdict = .{};
    const mdl = table.load(&.{
        .model_dir = .of("/tmp/llama-lazy-st"),
        .dir = &dir,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .gpu,
        .weights = &src,
        .dist = &dops,
    }, &why) orelse return error.LoadFailed;
    defer table.unload(mdl);

    var cache = try test_cache.TestCache.init(testing.allocator, 2);
    defer cache.deinit();
    const toks = [_]u32{0};
    const sids = [_]u32{1};
    const pos = [_]u32{0};
    const caches = [_]abi.Handle{cache.handle()};
    const fwd: abi.Forward = .{
        .mode = .decode,
        .logits = .last_row,
        .want_hidden = true,
        .rows = 1,
        .tokens = .of(&toks),
        .slots = .of(&sids),
        .positions = .of(&pos),
        .caches = .of(&caches),
        .cache_ops = &test_cache.ops,
    };
    var out: abi.ForwardOut = .{};
    try testing.expect(table.forward(mdl, &fwd, &out).isOk());
    defer {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    }
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = out.logits.ctx });
    _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = out.hidden.ctx });
    try mlx.check(mlx.mlx_eval(vec));
    try testing.expectEqualSlices(c_int, &.{ 1, 64 }, mlx.getShape(.{ .ctx = out.logits.ctx }));
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 256 }, mlx.getShape(.{ .ctx = out.hidden.ctx }));
}

test {
    _ = config;
}
