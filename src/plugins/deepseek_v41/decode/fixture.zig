//! A DeepSeek-V4.1 model at the release's shapes over random weights in the served formats, built through the plugin's
//! own `init` as a pair worker holding layers [lo, hi) (no embed, head or Engram), its state prefilled with `ctx`
//! random stream rows through those layers: what the decode kernels' tests and ubenches run against.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const resident = @import("../../../sdk/weights/resident.zig");
const sdk_fixture = @import("../../../sdk/testing/fixture.zig");
const config = @import("../config.zig");
const dsv41 = @import("../deepseek_v41.zig");
const abl = @import("../ablation.zig");
const decode = @import("decode.zig");
const device = @import("../../../mlx/device.zig");
const Shard = @import("../../../sdk/weights/shard.zig").Shard;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

const Trunk = decode.in_proj.Trunk;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");

pub const widths = [_]u32{ 4, 5, 6, 8 };
pub const groups = [_]u32{ 32, 64, 128 };

/// Random raw words exercise every packing boundary. Stress rows are mirrored integers in [-7,7].
pub fn affineWeights(rng: std.Random, q: Trunk, words: []f64, scales: []f64, biases: []f64, stress: ?[]const f64) void {
    if (stress) |values| {
        @memset(words, 0);
        for (values, 0..) |v, i| kc.host.setCode(words, i, q.bits, @intFromFloat(v + 8));
        @memset(scales, 1);
        @memset(biases, -8);
    } else {
        for (words) |*v| v.* = @floatFromInt(rng.int(u32));
        const mid: f64 = @floatFromInt(@as(u32, 1) << @intCast(q.bits - 1));
        for (scales, biases) |*sc, *b| {
            sc.* = (if (rng.boolean()) @as(f64, 1) else -1) * (1 + rng.float(f64)) / (32 * mid);
            b.* = -mid * sc.* + rng.float(f64) / 128;
        }
    }
}

/// Float64 oracle reads across u32 words independently of the shader's byte loads.
pub fn affineRow(k: anytype, q: Trunk, words: []const f64, scales: []const f64, biases: []const f64, n: usize, out: []f64) void {
    // MLX affine_qmv_nax rounds the dequantized operand before the dot.
    // The smaller-row qmv_wide keeps the scale and bias computation in f32.
    const bf16_operand = k.p.nax and k.shape.rows >= (if (q.bits == 4) @as(usize, 4) else 6);
    const mask = (@as(u32, 1) << @intCast(q.bits)) - 1;
    for (out, 0..) |*v, i| {
        const at = n * out.len + i;
        const bit = at * q.bits;
        const offset = bit % 32;
        var code = @as(u32, @intFromFloat(words[bit / 32])) >> @intCast(offset);
        if (offset + q.bits > 32) code |= @as(u32, @intFromFloat(words[bit / 32 + 1])) << @intCast(32 - offset);
        const value = @as(f64, @floatFromInt(code & mask)) * scales[at / q.gs] + biases[at / q.gs];
        v.* = if (bf16_operand) kc.spec.roundTo(.bf16, value) else value;
    }
}

/// Check both sides of MLX's six-row affine crossover on the matrix path.
pub fn affineShapes(comptime nax: bool, comptime rows: usize, comptime n: usize, comptime k: usize) []const kc.spec.Shape {
    return if (nax) &.{ .{ .rows = 5, .n = n, .k = k }, .{ .rows = 6, .n = n, .k = k } } else &.{.{ .rows = rows, .n = n, .k = k }};
}

pub const Opts = struct {
    lo: usize = 20,
    hi: usize = 25,
    /// Routed experts a layer (the release has 384; tests use few, a ubench the full bank).
    experts: u32 = 16,
    /// Positions prefilled before the decode step under test.
    ctx: usize = 1024,
    seed: u64 = 1,
    /// The activation dtype (f32: the reference a bf16 model's decode is measured against).
    act: mlx.mlx_dtype = .bfloat16,
    /// The model decodes on the fused kernels (`Dsv41Model.dec`); off, today's chain, what a kernel is measured against.
    fused: bool = false,
    /// The routed experts as the release ships them (mxfp4, group 32) instead of the iQ pack's affine 2/3-bit.
    experts_fp4: bool = false,
    /// This rank's slice of every expert and attention head, cut as the loader cuts it (`Shard.axis`).
    tp: ?Shard = null,
    /// Override the mixed iQ plan with one format for every routed projection.
    experts_affine: ?u32 = null,
    /// Trunk attention and shared experts use affine g64 while wo_a and normally the indexer stay MXFP8.
    trunk_affine: ?u32 = null,
    affine_indexer: bool = false,
    affine_group: c_int = 128,
    /// The tensor MoE row cap rank 0's plan hands a worker (`InitOpts.tp_moe_rows`); null, this GPU's own.
    tp_moe_rows: ?usize = null,
};

pub const DraftOpts = struct {
    /// The DSpark stages' routed experts (the release has 128).
    experts: u32 = 128,
    vocab: u32 = 129280,
    /// Committed positions the stages' windows hold.
    ctx: usize = 1024,
    act: mlx.mlx_dtype = .bfloat16,
    /// The iQ packs route their draft stages through affine 2-bit group-64 banks.
    affine: bool = false,
    /// This rank's slice of the stages and its rows of the heads, the draft sharded (`InitOpts.draft_shard`).
    tp: ?Shard = null,
};

pub const Fixture = struct {
    gpa: std.mem.Allocator,
    m: *dsv41.Dsv41Model,
    w: resident.Weights,
    seed: u64,
    draws: u64 = 0,
    /// The routed experts' affine group.
    group: c_int = 64,
    trunk: Fmt = .mxfp8,
    affine_indexer: bool = false,

    pub fn init(gpa: std.mem.Allocator, opts: Opts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.num_experts = opts.experts;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = opts.seed, .group = if (opts.experts_affine != null) opts.affine_group else 64 };
        errdefer fx.w.deinit();
        if (opts.trunk_affine) |bits| fx.trunk = .{ .trunk_g64 = bits };
        fx.affine_indexer = opts.affine_indexer;
        for (opts.lo..opts.hi) |li| try fx.putLayer(&cfg, "layers.{d}.", li, opts.experts, opts.experts_fp4, opts.experts_affine);
        if (opts.tp) |t| try fx.sliceShard(t);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = .{ .lo = opts.lo, .hi = opts.hi, .worker = true }, .act = opts.act, .tp = opts.tp, .tp_moe_rows = opts.tp_moe_rows });
        errdefer fx.m.deinit();
        if (!opts.fused) fx.m.dec.deinit();
        var p0: usize = 0;
        while (p0 < opts.ctx) {
            const L = @min(opts.ctx - p0, 2048);
            const x = try fx.stream(L);
            defer _ = mlx.mlx_array_free(x);
            const pre = try fx.cpre(L);
            defer _ = mlx.mlx_array_free(pre);
            const out = try dsv41.workerStep(fx.m, gpa, x, pre, p0, false, false);
            for (out) |o| _ = mlx.mlx_array_free(o);
            p0 += L;
        }
        if (opts.ctx == 0) fx.m.dec_state = try dsv41.initState(fx.m, gpa);
        return fx;
    }

    /// A whole-model host at the release's shapes holding only the embedding, head and DSpark stages (the trunk's
    /// layers are empty), its state at `ctx` positions with random rows in every stage's window ring: what a draft runs
    /// on. With `tp` it is that rank of a sharded draft, its weights cut as the loader cuts them.
    pub fn initDraft(gpa: std.mem.Allocator, opts: DraftOpts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.dsv41_dspark_experts = opts.experts;
        cfg.vocab_size = opts.vocab;
        cfg.dsv4_dspark_noise_token_id = @min(cfg.dsv4_dspark_noise_token_id, opts.vocab - 1);
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        try fx.putDraftHeads(&cfg);
        for (0..cfg.dsparkStages()) |si| try fx.putLayer(&cfg, "mtp.{d}.", si, opts.experts, !opts.affine, if (opts.affine) 2 else null);
        if (opts.tp) |t| try fx.sliceShard(.{ .rank = t.rank, .size = t.size, .stages = true });
        const holds_nothing: dsv41.Pair = .{ .lo = 0, .hi = cfg.num_hidden_layers, .worker = false };
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = holds_nothing, .act = opts.act, .dspark = true, .head_8bit = true, .tp = opts.tp, .draft_shard = opts.tp != null });
        errdefer fx.m.deinit();
        if (!opts.affine) fx.m.dec.deinit();
        fx.m.dec_state = try dsv41.initState(fx.m, gpa);
        try fx.fillWindows(fx.state(), opts.ctx);
        return fx;
    }

    /// Rank `tp` of a whole model at the release's widths, two trunk layers deep over a small vocabulary (its
    /// embedding, head and final norm; no Engram, no DSpark), with no state yet: what a tensor group's decode runs on.
    pub fn initWhole(gpa: std.mem.Allocator, tp: Shard) !*Fixture {
        const layers = 2;
        const experts = 8;
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.num_experts = experts;
        cfg.num_hidden_layers = layers;
        cfg.vocab_size = 1024;
        cfg.dsv41_n_engram_layers = 0;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        const d: c_int = @intCast(cfg.hidden_size);
        const v: c_int = @intCast(cfg.vocab_size);
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 1);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.05);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        for (0..layers) |li| try fx.putLayer(&cfg, "layers.{d}.", li, experts, true, null);
        try fx.sliceShard(tp);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .tp = tp });
        return fx;
    }

    /// One rank of a two-Mac tensor split at the release's widths with `experts` experts a layer (its half of every
    /// expert and head, summing nothing), one encoder layer deep (a KV and index source, as layer 2) and `dec` decoder
    /// layers past the CED split (the first a KV, index and candidate source, as layer 20), over a small vocabulary.
    pub fn initCedRank(gpa: std.mem.Allocator, dec: usize, experts: u32) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        cfg.num_experts = experts;
        const n = 1 + dec;
        cfg.num_hidden_layers = @intCast(n);
        cfg.vocab_size = 1024;
        cfg.dsv41_n_engram_layers = 0;
        cfg.dsv4_n_compress_ratios = @intCast(n);
        cfg.dsv4_compress_ratios = @splat(1);
        cfg.dsv4_compress_ratios[0] = 2;
        cfg.dsv41_kv_sources = 0b11;
        cfg.dsv41_index_sources = 0b11;
        cfg.dsv41_candidate_source = 1;
        cfg.num_attention_heads /= 2;
        cfg.dsv4_o_groups /= 2;
        cfg.moe_intermediate_size /= 2;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = 1 };
        errdefer fx.w.deinit();
        const d: c_int = @intCast(cfg.hidden_size);
        const v: c_int = @intCast(cfg.vocab_size);
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 1);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.05);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        for (0..n) |li| try fx.putLayer(&cfg, "layers.{d}.", li, experts, true, null);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{});
        errdefer fx.m.deinit();
        if ((fx.m.ced_split orelse 0) != 1) return error.TestUnexpectedResult;
        return fx;
    }

    /// `st` at `n` committed positions, random rows in every stage's window ring.
    pub fn fillWindows(fx: *Fixture, st: *dsv41.State, n: usize) !void {
        st.n = n;
        for (st.ds) |*ring| {
            _ = mlx.mlx_array_free(ring.buf);
            ring.buf = try fx.normal(&.{ @intCast(ring.cap), @intCast(ring.width) }, fx.m.act, 0, 1);
        }
    }

    fn putDraftHeads(fx: *Fixture, c: *const config.Config) !void {
        const d: c_int = @intCast(c.hidden_size);
        const v: c_int = @intCast(c.vocab_size);
        const rank: c_int = @intCast(c.dsv4_dspark_markov_rank);
        const targets: c_int = @intCast(c.dsv4_n_dspark_target_layers);
        const last = c.dsparkStages() - 1;
        try fx.putVec("embed.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.02);
        try fx.putVec("head.weight", .{}, &.{ v, d }, .bfloat16, 0, 0.02);
        try fx.putVec("norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec("mtp.0.main_proj.weight", .{}, &.{ d, targets * d }, .bfloat16, 0, 0.02);
        try fx.putVec("mtp.0.main_norm.weight", .{}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec("mtp.{d}.norm.weight", .{last}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec("mtp.{d}.markov_head.embed.weight", .{last}, &.{ v, rank }, .bfloat16, 0, 0.5);
        try fx.putVec("mtp.{d}.markov_head.head.weight", .{last}, &.{ v, rank }, .bfloat16, 0, 0.5);
        try fx.putVec("mtp.{d}.confidence_head.proj.weight", .{last}, &.{ 1, d + rank }, .bfloat16, 0, 0.02);
    }

    /// Every tensor `t.axisOf` names cut to `t`'s part of its axis, in a buffer of its own.
    fn sliceShard(fx: *Fixture, t: Shard) !void {
        const s = mlx.gpuStream();
        var it = fx.w.map.iterator();
        while (it.next()) |kv| {
            const axis = t.axisOf(kv.key_ptr.*) orelse continue;
            const shape = mlx.getShape(kv.value_ptr.*);
            const ax = axis.of(shape.len);
            const part: c_int = @divExact(shape[ax], @as(c_int, @intCast(t.size)));
            var start: [4]c_int = @splat(0);
            var stop: [4]c_int = undefined;
            const strides: [4]c_int = @splat(1);
            @memcpy(stop[0..shape.len], shape);
            start[ax] = part * @as(c_int, @intCast(t.rank));
            stop[ax] = start[ax] + part;
            var view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(view);
            try mlx.check(mlx.mlx_slice(&view, kv.value_ptr.*, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
            var copy = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(copy);
            try mlx.check(mlx.mlx_contiguous(&copy, view, false, s));
            try mlx.check(mlx.mlx_array_eval(copy));
            _ = mlx.mlx_array_free(kv.value_ptr.*);
            kv.value_ptr.* = copy;
        }
    }

    pub fn deinit(fx: *Fixture) void {
        fx.m.deinit();
        fx.w.deinit();
        fx.gpa.destroy(fx);
    }

    /// The decode state (positions [0, ctx) filled).
    pub fn state(fx: *Fixture) *dsv41.State {
        return &fx.m.dec_state.?;
    }

    pub fn layer(fx: *Fixture, li: usize) *dsv41.Layer {
        return &fx.m.layers[li];
    }

    /// Random stream rows `[R, hc, dim]`, bf16 values in the model's activation dtype (caller frees).
    pub fn stream(fx: *Fixture, rows: usize) !A {
        const c = &fx.m.cfg;
        const x = try fx.normal(&.{ @intCast(rows), @intCast(c.dsv4_hc_mult), @intCast(c.hidden_size) }, .bfloat16, 0, 1);
        if (fx.m.act == .bfloat16) return x;
        defer _ = mlx.mlx_array_free(x);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&o, x, fx.m.act, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    /// A previous mix `[R, hc]` f32 as the hc split makes it (positive, summing near 1; caller frees).
    pub fn cpre(fx: *Fixture, rows: usize) !A {
        return fx.uniform(&.{ @intCast(rows), @intCast(fx.m.cfg.dsv4_hc_mult) }, 0.05, 0.45);
    }

    /// N(mean, std) of `shape` in `dt` (caller frees).
    pub fn normal(fx: *Fixture, shape: []const c_int, dt: mlx.mlx_dtype, mean: f32, std_: f32) !A {
        const k = try fx.nextKey();
        defer _ = mlx.mlx_array_free(k);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, mean, std_, k, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    pub fn uniform(fx: *Fixture, shape: []const c_int, lo: f32, hi: f32) !A {
        const k = try fx.nextKey();
        defer _ = mlx.mlx_array_free(k);
        const s = mlx.gpuStream();
        const l = mlx.mlx_array_new_float(lo);
        defer _ = mlx.mlx_array_free(l);
        const h = mlx.mlx_array_new_float(hi);
        defer _ = mlx.mlx_array_free(h);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_uniform(&o, l, h, shape.ptr, shape.len, .float32, k, s));
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    fn nextKey(fx: *Fixture) !A {
        fx.draws += 1;
        var k = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&k, fx.seed *% 1_000_003 +% fx.draws));
        return k;
    }

    fn put(fx: *Fixture, name: []const u8, x: A) !void {
        try fx.w.put(name, x);
    }

    fn putNamed(fx: *Fixture, comptime fmt: []const u8, args: anytype, x: A) !void {
        var buf: [160]u8 = undefined;
        try fx.put(try std.fmt.bufPrint(&buf, fmt, args), x);
    }

    /// `base`.weight (+ .scales, .biases) of an `[out, in]` linear (or `[E, out, in]` bank) in `fmt`.
    fn putLin(fx: *Fixture, comptime base: []const u8, args: anytype, shape: []const c_int, fmt: Fmt) !void {
        const fan_in: f32 = @floatFromInt(shape[shape.len - 1]);
        const w = try fx.normal(shape, .bfloat16, 0, 1 / @sqrt(fan_in));
        switch (fmt) {
            .bf16 => return fx.putNamed(base ++ ".weight", args, w),
            .fp8_exact => {
                // Values an mxfp8 code holds exactly, kept as bf16 (the release's fp8 wo_a).
                defer _ = mlx.mlx_array_free(w);
                const q = try quantize(w, 32, 8, "mxfp8");
                defer for (q) |a| if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a);
                };
                var d = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_dequantize(&d, q[0], q[1], none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = .bfloat16, .has_value = true }, mlx.gpuStream()));
                try mlx.check(mlx.mlx_array_eval(d));
                return fx.putNamed(base ++ ".weight", args, d);
            },
            .mxfp8, .mxfp4, .affine, .trunk_g64 => {
                defer _ = mlx.mlx_array_free(w);
                const q = switch (fmt) {
                    .mxfp8 => try quantize(w, 32, 8, "mxfp8"),
                    .mxfp4 => try quantize(w, 32, 4, "mxfp4"),
                    .affine => |bits| try quantize(w, fx.group, @intCast(bits), "affine"),
                    .trunk_g64 => |bits| try quantize(w, 64, @intCast(bits), "affine"),
                    else => unreachable,
                };
                try fx.putNamed(base ++ ".weight", args, q[0]);
                try fx.putNamed(base ++ ".scales", args, q[1]);
                if (q[2].ctx != null) try fx.putNamed(base ++ ".biases", args, q[2]);
            },
        }
    }

    fn putVec(fx: *Fixture, comptime name: []const u8, args: anytype, shape: []const c_int, dt: mlx.mlx_dtype, mean: f32, std_: f32) !void {
        try fx.putNamed(name, args, try fx.normal(shape, dt, mean, std_));
    }

    /// One trunk layer's tensors under the names `loadLayer` reads, in the release's formats.
    /// Layer `li`'s tensors under `pfx` (a trunk layer's, or a DSpark stage's under "mtp.{d}.").
    pub fn putLayer(fx: *Fixture, c: *const config.Config, comptime pfx: []const u8, li: usize, E: u32, fp4: bool, affine: ?u32) !void {
        const d: c_int = @intCast(c.hidden_size);
        const hc: c_int = @intCast(c.dsv4_hc_mult);
        const mix = (2 + hc) * hc;
        const H: c_int = @intCast(c.num_attention_heads);
        const hd: c_int = @intCast(c.head_dim);
        const ql: c_int = @intCast(c.dsv4_q_lora_rank);
        const og: c_int = @intCast(c.dsv4_o_groups);
        const ol: c_int = @intCast(c.dsv4_o_lora_rank);
        const inter: c_int = @intCast(c.moe_intermediate_size);
        const ih: c_int = @intCast(c.dsv4_index_n_heads);
        const ihd: c_int = @intCast(c.dsv4_index_head_dim);
        const e: c_int = @intCast(E);
        const kv_src = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        const ix_src = (c.dsv41_index_sources >> @intCast(li)) & 1 != 0;
        const ratio = c.dsv4_compress_ratios[li];
        // The release's expert plan: gate/up 3-bit at layers 1-9 and 14, 2-bit elsewhere; down 3-bit.
        const gu_bits: u32 = affine orelse if ((li >= 1 and li <= 9) or li == 14) 3 else 2;
        try fx.putVec(pfx ++ "attn_norm.weight", .{li}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "ffn_norm.weight", .{li}, &.{d}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "attn.q_norm.weight", .{li}, &.{ql}, .bfloat16, 1, 0.1);
        try fx.putVec(pfx ++ "attn.kv_norm.weight", .{li}, &.{hd}, .bfloat16, 1, 0.1);
        inline for (.{ "attn", "ffn" }) |which| {
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_fn", .{li}, &.{ mix, hc * d }, .float32, 0, 0.01);
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_scale", .{li}, &.{3}, .float32, 0.5, 0.1);
            try fx.putVec(pfx ++ "hc_" ++ which ++ "_base", .{li}, &.{mix}, .float32, 0, 0.5);
        }
        try fx.putLin(pfx ++ "attn.wq_a", .{li}, &.{ ql, d }, fx.trunk);
        try fx.putLin(pfx ++ "attn.wq_b", .{li}, &.{ H * hd, ql }, fx.trunk);
        try fx.putLin(pfx ++ "attn.wkv", .{li}, &.{ hd, d }, fx.trunk);
        try fx.putLin(pfx ++ "attn.wo_a", .{li}, &.{ og * ol, @divExact(H * hd, og) }, .fp8_exact);
        try fx.putLin(pfx ++ "attn.wo_b", .{li}, &.{ d, og * ol }, fx.trunk);
        try fx.putVec(pfx ++ "attn.attn_sink", .{li}, &.{H}, .float32, 0, 1);
        if (kv_src) {
            try fx.putLin(pfx ++ "attn.compressor.wkv", .{li}, &.{ hd, d }, .bf16);
            if (ratio > 1) try fx.putLin(pfx ++ "attn.compressor.wgate", .{li}, &.{ hd, d }, .bf16);
            try fx.putVec(pfx ++ "attn.compressor.norm.weight", .{li}, &.{hd}, .bfloat16, 1, 0.1);
        }
        if (ix_src) {
            try fx.putLin(pfx ++ "attn.indexer.wq_b", .{li}, &.{ ih * ihd, ql }, if (fx.affine_indexer) fx.trunk else .mxfp8);
            try fx.putLin(pfx ++ "attn.indexer.weights_proj", .{li}, &.{ ih, d }, .bf16);
            if (kv_src) {
                try fx.putLin(pfx ++ "attn.indexer.wk", .{li}, &.{ ihd, hd }, .bf16);
                try fx.putVec(pfx ++ "attn.indexer.k_norm.weight", .{li}, &.{ihd}, .bfloat16, 1, 0.1);
            }
        }
        try fx.putLin(pfx ++ "ffn.gate", .{li}, &.{ e, d }, .bf16);
        try fx.putVec(pfx ++ "ffn.gate.bias", .{li}, &.{e}, .float32, 0, 0.05);
        try fx.putVec(pfx ++ "ffn.gate.bias_vl", .{li}, &.{e}, .float32, 0, 0.05);
        const shared: Fmt = if (fx.trunk == .trunk_g64) fx.trunk else .mxfp8;
        try fx.putLin(pfx ++ "ffn.shared_experts.w1", .{li}, &.{ inter, d }, shared);
        try fx.putLin(pfx ++ "ffn.shared_experts.w3", .{li}, &.{ inter, d }, shared);
        try fx.putLin(pfx ++ "ffn.shared_experts.w2", .{li}, &.{ d, inter }, shared);
        // One tensor an expert (the loader stacks them), so a full 384-expert bank never exists in bf16.
        for (0..E) |x| {
            try fx.putLin(pfx ++ "ffn.experts.{d}.w1", .{ li, x }, &.{ inter, d }, if (fp4) .mxfp4 else .{ .affine = gu_bits });
            try fx.putLin(pfx ++ "ffn.experts.{d}.w3", .{ li, x }, &.{ inter, d }, if (fp4) .mxfp4 else .{ .affine = gu_bits });
            try fx.putLin(pfx ++ "ffn.experts.{d}.w2", .{ li, x }, &.{ d, inter }, if (fp4) .mxfp4 else .{ .affine = affine orelse 3 });
        }
    }
};

const Fmt = union(enum) { bf16, fp8_exact, mxfp8, mxfp4, affine: u32, trunk_g64: u32 };

pub fn quantize(w: A, gs: c_int, bits: c_int, mode: [*:0]const u8) ![3]A {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), mode, none, mlx.gpuStream()));
    var out: [3]A = .{ none, none, none };
    const n = mlx.mlx_vector_array_size(qv);
    for (out[0..n], 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, qv, i));
    }
    const vec = mlx.mlx_vector_array_new_data(&out, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    return out;
}

/// The release pack's config (`src/fixtures/model-configs`), parsed by the plugin.
pub fn releaseConfig() !config.Config {
    const json = @embedFile("../../../fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json");
    const mem: sdk_fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: @import("../../../abi/plugin.zig").Parsed = .{};
    const abi = @import("../../../abi/plugin.zig");
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p).isOk()) return error.ConfigRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// Whether `a` and `b` hold the same bits in the same shape and dtype, compared on the GPU.
pub fn sameWords(a: A, b: A) !bool {
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b) or !std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const bits: mlx.mlx_dtype = switch (mlx.mlx_array_itemsize(a)) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => .uint64,
    };
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, try sc.view(a, bits), try sc.view(b, bits), false, mlx.gpuStream()));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

test "dsv41 dec fixture: layers 20..25 at the release's shapes build, prefill, and decode one token through today's path" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .ctx = 300 });
    defer fx.deinit();
    try std.testing.expectEqual(@as(usize, 300), fx.state().n);
    const ly = fx.layer(20);
    try std.testing.expect(ly.q_kv != null and ly.wo_a.qp.mode == .mxfp8 and ly.experts.gu != null and ly.idx != null and ly.comp != null);
    try std.testing.expectEqual(@as(u32, 2), ly.experts.gu.?.qp.bits);
    const x = try fx.stream(1);
    defer _ = mlx.mlx_array_free(x);
    const pre = try fx.cpre(1);
    defer _ = mlx.mlx_array_free(pre);
    const out = try dsv41.workerStep(fx.m, gpa, x, pre, 300, false, false);
    defer for (out) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const host = try dsv41.hostF32(out[0]);
    defer gpa.free(host);
    for (host) |v| try std.testing.expect(std.math.isFinite(v));
}

test "dsv41 tensor parallel: the two ranks' experts add up to the whole layer's MoE, decode and prompt rows" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var ranks: [2]*Fixture = undefined;
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.init(gpa, o);
    }
    defer for (ranks) |r| r.deinit();
    try std.testing.expectEqual(whole.m.cfg.moe_intermediate_size / 2, ranks[0].m.cfg.moe_intermediate_size);
    for ([_]usize{ 1, dsv41.region_rows + 9 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const x = try sc.keep(try whole.normal(&.{ @intCast(rows), @intCast(whole.m.cfg.hidden_size) }, .float32, 0, 1));
        const r = try dsv41.route(&sc, whole.m, whole.layer(20), x, none);
        const want = try dsv41.moeShare(whole.m, gpa, 20, x, r.idx, r.wts);
        defer _ = mlx.mlx_array_free(want);
        var got: [2]A = undefined;
        for (&got, ranks) |*g, rank| g.* = try dsv41.moeShare(rank.m, gpa, 20, x, r.idx, r.wts);
        defer for (got) |g| {
            _ = mlx.mlx_array_free(g);
        };
        const sum = try sc.add(got[0], got[1]);
        const a = try dsv41.hostF32(want);
        defer gpa.free(a);
        const b = try dsv41.hostF32(sum);
        defer gpa.free(b);
        var peak: f32 = 0;
        for (a) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (a, b) |u, v| try std.testing.expect(@abs(u - v) <= 2e-4 * peak);
    }
}

test "dsv41 tensor parallel: two ranks on half the heads and experts, summing each attention and MoE, give the whole model's stream" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var half = base;
    half.tp = .{ .rank = 1, .size = 2 };
    const rank1 = try Fixture.init(gpa, half);
    defer rank1.deinit();
    try std.testing.expectEqual(whole.m.cfg.num_attention_heads / 2, rank1.m.cfg.num_attention_heads);
    // On a NAX GPU MLX runs these f32 GEMMs as TF32 (`MLX_ENABLE_TF32`, on by default): a 10-bit mantissa. A wrong
    // shard sum is off by the summand, far above either bound.
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    // Two spans and a tail: a wide chunk, whose spans each sum their attention.
    for ([_]usize{ 1, 6, dsv41.region_rows + 9, 2 * dsv41.SPAN + 8 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        const got = try tpStream(gpa, base, in, 2, null);
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dist N-rank: four ranks on a quarter of the heads and experts, summing each attention and MoE, give the whole model's stream" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    var quarter = base;
    quarter.tp = .{ .rank = 3, .size = 4 };
    const rank3 = try Fixture.init(gpa, quarter);
    defer rank3.deinit();
    try std.testing.expectEqual(whole.m.cfg.num_attention_heads / 4, rank3.m.cfg.num_attention_heads);
    try std.testing.expectEqual(whole.m.cfg.dsv4_o_groups / 4, rank3.m.cfg.dsv4_o_groups);
    try std.testing.expectEqual(whole.m.cfg.moe_intermediate_size / 4, rank3.m.cfg.moe_intermediate_size);
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    for ([_]usize{ 1, dsv41.region_rows + 9 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        const got = try tpStream(gpa, base, in, 4, null);
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dsv41 dec batch: 1, 2, 5 and 16 states at their own positions decode the logits of a launch a state, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // One rank's widths, loaded unsplit, so the calls run a single Mac's batched layer: an encoder layer that pools
    // pairs and indexes them, then two decoder layers at ratio 1, the first a KV, index and candidate source. Eight
    // experts keep the weights small.
    const fx = try Fixture.initCedRank(gpa, 2, 8);
    defer fx.deinit();
    const m = fx.m;
    // The load builds the batch's launches on a NAX GPU only. Each call below runs once without them (a launch a
    // state) and once with them, built here where the load has none, so the bits are checked on every GPU.
    try std.testing.expectEqual(device.naxAvailable(), m.dec_batch != null);
    const batch = m.dec_batch orelse try dsv41.DecBatch.build();
    defer m.dec_batch = batch;
    try std.testing.expectEqual(device.naxAvailable(), batch.attn != null and m.dec.attn != null);
    // Each state's prompt length. Some end inside the 128-row window and some past it. One is too short for a
    // compressed row, some have fewer than 512 of them, and some have 512 picks at both ratios.
    const lens = [16]usize{ 5, 200, 1100, 40, 131, 600, 1030, 17, 300, 1200, 1, 129, 1050, 90, 520, 1024 };
    var today: [16]dsv41.State = undefined;
    var batched: [16]dsv41.State = undefined;
    var made: usize = 0;
    defer for (today[0..made], batched[0..made]) |*x, *y| {
        x.deinit();
        y.deinit();
    };
    for (lens, 0..) |len, k| {
        const prompt = try gpa.alloc(u32, len);
        defer gpa.free(prompt);
        for (prompt, 0..) |*t, i| t.* = @intCast((i * 7919 + 13 + k * 104729) % 1000);
        today[k] = try dsv41.initState(m, gpa);
        batched[k] = dsv41.initState(m, gpa) catch |e| {
            today[k].deinit();
            return e;
        };
        made += 1;
        for ([_]*dsv41.State{ &today[k], &batched[k] }) |st| _ = mlx.mlx_array_free(try dsv41.extend(m, gpa, st, prompt, .last));
    }
    var want_of: [16]*dsv41.State = undefined;
    var got_of: [16]*dsv41.State = undefined;
    for (&today, &batched, &want_of, &got_of) |*x, *y, *px, *py| {
        px.* = x;
        py.* = y;
    }
    const gens: [16]u64 = @splat(0);
    // Plain steps, one token a state. Each call leaves its states one position on, so the next call reads the rows
    // this one wrote: a state that moved apart would show in a later call's logits.
    for ([_]usize{ 16, 5, 2, 1, 16 }, 0..) |n, step| {
        var ids: [16][1]u32 = undefined;
        var chunks: [16][]const u32 = undefined;
        for (ids[0..n], chunks[0..n], 0..) |*id, *ch, k| {
            id[0] = @intCast((step * 31 + k * 17 + 3) % 1000);
            ch.* = id;
        }
        m.dec_batch = null;
        const want = try dsv41.extendBatched(m, gpa, want_of[0..n], gens[0..n], chunks[0..n], false);
        defer _ = mlx.mlx_array_free(want);
        m.dec_batch = batch;
        const got = try dsv41.extendBatched(m, gpa, got_of[0..n], gens[0..n], chunks[0..n], false);
        defer _ = mlx.mlx_array_free(got);
        m.dec_batch = null;
        try std.testing.expect(try sameWords(want, got));
    }
    // A verify block of three rows a state for four states, two rows of each kept, then a plain step over every state.
    const blocks = [4][3]u32{ .{ 44, 9, 31 }, .{ 7, 70, 3 }, .{ 50, 51, 52 }, .{ 53, 54, 55 } };
    var vchunks: [4][]const u32 = undefined;
    for (&vchunks, &blocks) |*ch, *b| ch.* = b;
    {
        m.dec_batch = null;
        const want = try dsv41.extendBatched(m, gpa, want_of[0..4], gens[0..4], &vchunks, true);
        defer _ = mlx.mlx_array_free(want);
        m.dec_batch = batch;
        const got = try dsv41.extendBatched(m, gpa, got_of[0..4], gens[0..4], &vchunks, true);
        defer _ = mlx.mlx_array_free(got);
        m.dec_batch = null;
        try std.testing.expect(try sameWords(want, got));
        for (want_of[0..4], got_of[0..4]) |x, y| {
            try dsv41.finishVerify(m, gpa, x, 2);
            try dsv41.finishVerify(m, gpa, y, 2);
            try std.testing.expectEqual(x.n, y.n);
        }
    }
    var ids: [16][1]u32 = undefined;
    var chunks: [16][]const u32 = undefined;
    for (&ids, &chunks, 0..) |*id, *ch, k| {
        id[0] = @intCast((k * 29 + 5) % 1000);
        ch.* = id;
    }
    m.dec_batch = null;
    const want = try dsv41.extendBatched(m, gpa, &want_of, &gens, &chunks, false);
    defer _ = mlx.mlx_array_free(want);
    m.dec_batch = batch;
    const got = try dsv41.extendBatched(m, gpa, &got_of, &gens, &chunks, false);
    defer _ = mlx.mlx_array_free(got);
    m.dec_batch = null;
    try std.testing.expect(try sameWords(want, got));
}

test "dsv41 tensor parallel: two ranks under an ablation give the whole ablated model's stream, ablated where it parts from the plain one" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    defer disarmPass(whole.m);
    const hidden = whole.m.cfg.hidden_size;
    const col = 3;
    const dir = try oneHot(gpa, hidden, col);
    defer _ = mlx.mlx_array_free(dir);
    const tol: f32 = if (device.naxAvailable()) 1e-2 else 1e-3;
    for ([_]usize{ 1, 6, dsv41.region_rows + 9, 2 * dsv41.SPAN + 8 }) |rows| {
        const in = try Input.of(whole, rows);
        defer in.deinit();
        const plain = try streamOf(gpa, whole, in);
        defer gpa.free(plain);
        try armPass(whole.m, ablationSpec(dir));
        const want = try streamOf(gpa, whole, in);
        defer gpa.free(want);
        disarmPass(whole.m);
        const got = try tpStream(gpa, base, in, 2, ablationSpec(dir));
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
        // Column `col` is where the ablation acts: a write a split path left unablated lands there.
        var moved: f32 = 0;
        var off: f32 = 0;
        var i: usize = col;
        while (i < want.len) : (i += hidden) {
            moved = @max(moved, @abs(plain[i] - want[i]));
            off = @max(off, @abs(got[i] - want[i]));
        }
        try std.testing.expect(moved > 0);
        try std.testing.expect(off <= moved / 8);
    }
}

test "dsv41 tensor parallel: on the fused decode kernels a layered profile empties the column only at the writes its sites name, alone and on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true, .fused = true };
    const whole = try Fixture.init(gpa, base);
    defer whole.deinit();
    defer disarmPass(whole.m);
    // A step ablates in `blockTail` only where the fused kernels take its layers.
    for (base.lo..base.hi) |li| if (decode.in_proj.planRows(whole.m, whole.layer(li), 1) == null) return error.SkipZigTest;
    const hidden = whole.m.cfg.hidden_size;
    const col = 3;
    // Layers 20 and 21 read and write the unit vector along `col` (rows 21 and 22); the rows before them are zero.
    const rows: u32 = base.hi + 1;
    const host = try gpa.alloc(f32, rows * hidden);
    defer gpa.free(host);
    @memset(host, 0);
    for (base.lo..base.hi) |li| host[(li + 1) * hidden + col] = 1;
    const table = mlx.mlx_array_new_data(host.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(hidden) }, 3, .float32);
    defer _ = mlx.mlx_array_free(table);
    const sites_abi = @import("../../../abi/plugin.zig");
    const attn = sites_abi.ablation_site_attn;
    const ffn = sites_abi.ablation_site_ffn;
    for ([_]usize{ 1, decode.max_rows }) |n| {
        const raw = try Input.of(whole, n);
        defer raw.deinit();
        // The stream enters without the column, so it leaves without it only when every write loses it.
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const keep = try sc.astype(try sc.sub(try sc.f(1), try sc.keep(try oneHot(gpa, hidden, col))), .bfloat16);
        const in: Input = .{ .x = sc.out(try sc.mul(raw.x, keep)), .pre = raw.pre };
        defer _ = mlx.mlx_array_free(in.x);
        for ([_]u8{ attn | ffn, ffn, attn }) |sites| {
            const spec: abl.Spec = .{ .directions = .{ .ctx = table.ctx }, .strength = 1, .key = 0x1a1e, .rows = rows, .reads = .{ .ctx = table.ctx }, .sites = sites };
            try armPass(whole.m, spec);
            const one = try streamOf(gpa, whole, in);
            defer gpa.free(one);
            disarmPass(whole.m);
            const two = try tpStream(gpa, base, in, 2, spec);
            defer gpa.free(two);
            for ([_][]const f32{ one, two }) |out| {
                var peak: f32 = 0;
                var i: usize = col;
                while (i < out.len) : (i += hidden) peak = @max(peak, @abs(out[i]));
                try std.testing.expectEqual(sites == attn | ffn, peak == 0);
            }
        }
    }
}

test "dsv41 tensor parallel: the ranks on the fused decode kernels decode no further from an f32 model than one model's chain" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // A bf16 rounding can flip a near-tie route and move one seed's stream by percents, the chain's too: the bar is the
    // median over seeds.
    for ([_]usize{ 1, decode.max_rows, dsv41.region_rows }) |rows| {
        var tp: [5]f64 = undefined;
        var chain: [5]f64 = undefined;
        for (&tp, &chain, 1..) |*e_tp, *e_chain, seed| {
            const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true, .seed = seed };
            var o = base;
            o.act = .float32;
            const truth = try Fixture.init(gpa, o);
            defer truth.deinit();
            const plain = try Fixture.init(gpa, base);
            defer plain.deinit();
            const in = try Input.of(plain, rows);
            defer in.deinit();
            const t = try streamOf(gpa, truth, in);
            defer gpa.free(t);
            const c = try streamOf(gpa, plain, in);
            defer gpa.free(c);
            o = base;
            o.fused = true;
            const g = try tpStream(gpa, o, in, 2, null);
            defer gpa.free(g);
            if (seed == 1 and rows <= dsv41.tpMoeRowsWanted()) {
                // The kernels ran where the group's cap takes the rows (all of them with NAX, 8 without): the ranks on
                // the chain alone land elsewhere.
                const g_chain = try tpStream(gpa, base, in, 2, null);
                defer gpa.free(g_chain);
                try std.testing.expect(!std.mem.eql(f32, g, g_chain));
            }
            e_tp.* = decode.relRms(g, t);
            e_chain.* = decode.relRms(c, t);
        }
        std.mem.sort(f64, &tp, {}, std.sort.asc(f64));
        std.mem.sort(f64, &chain, {}, std.sort.asc(f64));
        std.debug.print("[dec] tensor parallel R={d}: median new-truth {e:.2}, chain-truth {e:.2} (rel rms)\n", .{ rows, tp[2], chain[2] });
        try std.testing.expect(tp[2] <= 1.25 * chain[2] + 1e-4);
    }
}

test "dsv41 tensor parallel: rank 0 holds a DSpark stage at the whole model's widths, and its MoE sums nothing" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const base: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .act = .float32, .experts_fp4 = true };
    var tp = base;
    tp.tp = .{ .rank = 0, .size = 2 };
    var fxs: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (fxs[0..made]) |f| f.deinit();
    for ([_]Opts{ base, tp }, &fxs) |o, *f| {
        f.* = try Fixture.init(gpa, o);
        made += 1;
        // The same draws in both: the stage's tensors as the pack ships them, unsliced.
        var whole = try releaseConfig();
        whole.dsv41_dspark_experts = 8;
        f.*.m.cfg.dsv41_dspark_experts = 8;
        try f.*.putLayer(&whole, "mtp.{d}.", 0, 8, true, null);
        const m = f.*.m;
        const ly = try dsv41.loadLayer(m, &f.*.w, "mtp", 0, null);
        m.layers = try gpa.realloc(m.layers, m.n_layers + 1);
        m.layers[m.n_layers] = ly;
    }
    const whole_m = fxs[0].m;
    const rank0 = fxs[1].m;
    try std.testing.expectEqual(whole_m.cfg.num_attention_heads / 2, rank0.cfg.num_attention_heads);
    const st = &rank0.layers[rank0.n_layers];
    try std.testing.expectEqual(@as(usize, whole_m.cfg.num_attention_heads), @as(usize, @intCast(mlx.getShape(st.sink)[1])));
    try std.testing.expectEqual(@as(usize, whole_m.cfg.dsv4_o_groups), @as(usize, @intCast(mlx.getShape(st.wo_a.w)[0])));

    const Count = struct {
        var n: usize = 0;
        fn sum(x: A) anyerror!A {
            n += 1;
            var out = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&out, x);
            return out;
        }
    };
    dsv41.clusterHooks().tp_sum = &Count.sum;
    defer dsv41.clusterHooks().tp_sum = null;
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const d: c_int = @intCast(whole_m.cfg.hidden_size);
    const x = try sc.keep(try fxs[0].normal(&.{ 3, d }, .float32, 0, 1));
    var got: [2][]f32 = undefined;
    var heads: [2][]f32 = undefined;
    for ([_]*dsv41.Dsv41Model{ whole_m, rank0 }, &got, &heads) |m, *g, *h| {
        const ly = &m.layers[m.n_layers];
        g.* = try dsv41.hostF32(try dsv41.moe(&sc, m, m.n_layers, x, none));
        // The stage's heads through its own wo_a groups and wo_b.
        const q = (try dsv41.qkvRows(&sc, m, ly, x)).q;
        h.* = try dsv41.hostF32(try dsv41.attnOutRoped(&sc, m, ly, q));
    }
    defer for (got, heads) |g, h| {
        gpa.free(g);
        gpa.free(h);
    };
    try std.testing.expectEqual(@as(usize, 0), Count.n);
    try std.testing.expectEqualSlices(f32, got[0], got[1]);
    try std.testing.expectEqualSlices(f32, heads[0], heads[1]);
}

test "dsv41 tensor parallel and pair workers: a verify chunk rolled back to where the next step starts leaves the state its kept rows build" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 66, .act = .float32, .experts_fp4 = true };
    const a = try Fixture.init(gpa, o);
    defer a.deinit();
    const b = try Fixture.init(gpa, o);
    defer b.deinit();
    const chunk = try Input.of(a, 5);
    defer chunk.deinit();
    const next = try Input.of(a, 1);
    defer next.deinit();
    const p0 = o.ctx;
    const keep = 3; // past a ratio-4 group's start: the open group is re-cut from the chunk's rows
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    for (try dsv41.workerStep(a.m, gpa, chunk.x, chunk.pre, p0, false, true)) |r| _ = mlx.mlx_array_free(r);
    for (try dsv41.workerStep(b.m, gpa, try sc.slice(chunk.x, 0, 0, keep), try sc.slice(chunk.pre, 0, 0, keep), p0, false, false)) |r| _ = mlx.mlx_array_free(r);
    var got: [2][]f32 = undefined;
    for ([_]*Fixture{ a, b }, &got) |f, *g| {
        const out = try dsv41.workerStep(f.m, gpa, next.x, next.pre, p0 + keep, false, false);
        defer for (out) |r| {
            _ = mlx.mlx_array_free(r);
        };
        g.* = try dsv41.hostF32(out[0]);
    }
    defer for (got) |g| gpa.free(g);
    try std.testing.expectEqual(a.state().n, b.state().n);
    var peak: f32 = 0;
    for (got[1]) |v| peak = @max(peak, @abs(v));
    for (got[0], got[1]) |u, v| try std.testing.expect(@abs(u - v) <= 1e-4 * peak);
}

test "dsv41 tensor parallel: a worker keeps rank 0's states by gen, the one it steps the module's, a free drops either" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    // Gen 5 new here: the module holds none until its step at 0 makes one.
    try dsv41.tpActivate(m, &parked, 5);
    try std.testing.expect(m.dec_state == null);
    m.dec_state = try dsv41.initState(m, gpa);
    m.dec_state.?.n = 50;
    try dsv41.tpActivate(m, &parked, 6);
    try std.testing.expect(m.dec_state == null and parked.get(5).?.n == 50);
    m.dec_state = try dsv41.initState(m, gpa);
    m.dec_state.?.n = 60;
    try dsv41.tpActivate(m, &parked, 5);
    try std.testing.expectEqual(@as(usize, 50), m.dec_state.?.n);
    try std.testing.expectEqual(@as(u64, 5), m.state_gen);
    try std.testing.expectEqual(@as(usize, 60), parked.get(6).?.n);
    dsv41.tpWorkerFree(m, &parked, 6);
    try std.testing.expectEqual(@as(usize, 0), parked.count());
    dsv41.tpWorkerFree(m, &parked, 5);
    try std.testing.expect(m.dec_state == null);
}

test "dsv41 tensor parallel: a worker keeps its copy of rank 0's snapshots by id: take, clone, restore, capture at the boundary and free" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .tp = .{ .rank = 1, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    try dsv41.tpActivate(m, &parked, 5);
    m.dec_state = try dsv41.initState(m, gpa);
    const st = &m.dec_state.?;
    st.n = 50;
    st.snap_at = 50;
    try dsv41.snapshotStateIfDue(st, 5);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, 5, 1);
    try std.testing.expect(st.snap == null and snaps.get(1).?.n == 50);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .clone, 1, 2);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 2, 7);
    try std.testing.expectEqual(@as(u64, 7), m.state_gen);
    try std.testing.expectEqual(@as(usize, 50), m.dec_state.?.n);
    try std.testing.expect(parked.contains(5));
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .capture, 7, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, 7, 3);
    try std.testing.expectEqual(@as(usize, 50), snaps.get(3).?.n);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 3, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 1, 0);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .free, 2, 0);
    try std.testing.expectEqual(@as(usize, 0), snaps.count());
    try std.testing.expectError(error.DistPeerDiverged, dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 1, 8));
}

test "dsv41 tensor parallel: a capture at the end of a turn closes the worker's open verify chunk at rank 0's position" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 66, .act = .float32 };
    const fx = try Fixture.init(gpa, o);
    defer fx.deinit();
    const m = fx.m;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    const chunk = try Input.of(fx, 5);
    defer chunk.deinit();
    for (try dsv41.workerStep(m, gpa, chunk.x, chunk.pre, o.ctx, false, true)) |r| _ = mlx.mlx_array_free(r);
    // Rank 0 kept 3 of the 5 rows and the turn ended: no next step tells the worker.
    const host_n = o.ctx + 3;
    const gen = m.state_gen;
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .capture, gen, host_n);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .take, gen, 1);
    try dsv41.tpWorkerSnap(m, gpa, &parked, &snaps, .restore, 1, gen + 1);
    try std.testing.expectEqual(@as(usize, host_n), m.dec_state.?.n);
}

test "dsv41 tensor parallel: a chunk's image rows, sent alone, splice as the request's rows at their offset" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const m = fx.m;
    m.cfg.image_token_id = 7;
    const d = m.cfg.hidden_size;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const vals = try gpa.alloc(f32, 10 * d);
    defer gpa.free(vals);
    for (vals, 0..) |*v, k| v.* = @floatFromInt(k / d + 1);
    const all = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ 10, @intCast(d) }, 2, .float32));
    const ids = [_]u32{ 1, 7, 7, 2, 7, 3 };
    const vr: dsv41.VisionRows = .{ .rows = all, .offset = 4 };
    const sent = (try dsv41.chunkImageRows(&sc, m, &ids, vr)).?;
    const got = (try dsv41.chunkImageRows(&sc, m, &ids, .{ .rows = sent, .offset = 0 })).?;
    const id_arr = try sc.ints(@ptrCast(&ids), &.{ids.len});
    const emb = try sc.zeros(&.{ ids.len, @intCast(d) }, m.act);
    var masks: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (masks) |x| {
        _ = mlx.mlx_array_free(x);
    };
    const a = try dsv41.hostF32(try dsv41.spliceImages(&sc, m, emb, id_arr, &ids, sent, &masks[0]));
    defer gpa.free(a);
    const b = try dsv41.hostF32(try dsv41.spliceImages(&sc, m, emb, id_arr, &ids, got, &masks[1]));
    defer gpa.free(b);
    try std.testing.expectEqualSlices(f32, a, b);
    for ([_]f32{ 0, 5, 6, 0, 7, 0 }, 0..) |want, r| try std.testing.expectEqual(want, a[r * d + d / 2]);
    try std.testing.expectError(error.Dsv41VisionRowsShort, dsv41.chunkImageRows(&sc, m, &ids, .{ .rows = all, .offset = 8 }));
    try std.testing.expect(try dsv41.chunkImageRows(&sc, m, &[_]u32{ 1, 2 }, vr) == null);
}

test "dsv41 tensor parallel: a snapshot read from disk reaches the worker as its cache tensors, which rebuild it bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const fx = try Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const m = fx.m;
    const n = 301;
    const p = try dsv41.tpLoadPlan(m, n);
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const disk = try gpa.alloc(A, p.len);
    defer gpa.free(disk);
    for (p.specs(), disk, 0..) |spec, *x, k| {
        const shape = [_]c_int{ @intCast(spec.rows), @intCast(spec.width) };
        const vals = try sc.astype(try sc.arange(k, k + spec.rows * spec.width), spec.dtype);
        x.* = try sc.reshape(vals, shape[0..spec.rank()]);
    }
    const ids = try gpa.alloc(u32, n);
    defer gpa.free(ids);
    @memset(ids, 3);
    var snaps: dsv41.Snaps = .init(gpa);
    defer dsv41.dropSnaps(&snaps, gpa);
    // Rank 0's import from disk, then what it sends the worker and what the worker rebuilds from that.
    try dsv41.tpWorkerLoad(m, gpa, &snaps, 1, ids, disk);
    const sent = try dsv41.tpLoadTensors(m, gpa, snaps.getPtr(1).?);
    defer dsv41.freeArrays(gpa, sent);
    try dsv41.tpWorkerLoad(m, gpa, &snaps, 2, ids, sent);
    const back = try dsv41.tpLoadTensors(m, gpa, snaps.getPtr(2).?);
    defer dsv41.freeArrays(gpa, back);
    for (disk, sent, back) |a, b, c| {
        try expectSameArray(gpa, a, b);
        try expectSameArray(gpa, a, c);
    }
    try std.testing.expectEqual(@as(usize, n), snaps.get(2).?.n);
    try std.testing.expectError(error.DistPeerDiverged, dsv41.tpWorkerLoad(m, gpa, &snaps, 3, ids, sent[1..]));
}

/// One step's input rows: a stream and its mix.
const Input = struct {
    x: A,
    pre: A,

    fn of(fx: *Fixture, rows: usize) !Input {
        const x = try fx.stream(rows);
        errdefer _ = mlx.mlx_array_free(x);
        return .{ .x = x, .pre = try fx.cpre(rows) };
    }

    fn deinit(in: Input) void {
        _ = mlx.mlx_array_free(in.x);
        _ = mlx.mlx_array_free(in.pre);
    }

    /// One step of `m` over these rows, the stream in `m`'s activation dtype (caller frees both).
    fn step(in: Input, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model) ![2]A {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, in.x, m.act, mlx.gpuStream()));
        return dsv41.workerStep(m, gpa, x, in.pre, 0, false, false);
    }
};

/// A one-hot `[1, hidden]` f32 direction at column `col`: an ablation table's one row (caller frees).
fn oneHot(gpa: std.mem.Allocator, hidden: usize, col: usize) !A {
    const v = try gpa.alloc(f32, hidden);
    defer gpa.free(v);
    @memset(v, 0);
    v[col] = 1;
    const shape = [_]c_int{ 1, @intCast(hidden) };
    return mlx.mlx_array_new_data(v.ptr, &shape, shape.len, .float32);
}

/// `v` as a direction to ablate: `[1, v.len]` f32 of length 1 (caller frees).
pub fn unitDir(v: []f32) A {
    var n: f64 = 0;
    for (v) |x| n += @as(f64, x) * x;
    const scale: f32 = @floatCast(1 / @sqrt(n));
    for (v) |*x| x.* *= scale;
    const shape = [_]c_int{ 1, @intCast(v.len) };
    return mlx.mlx_array_new_data(v.ptr, &shape, shape.len, .float32);
}

pub fn ablationSpec(dir: A) abl.Spec {
    return .{ .directions = .{ .ctx = dir.ctx }, .strength = 1, .key = 0x5eed };
}

/// `m`'s passes under `spec`'s ablation (`Dsv41Model.ablation`), until `disarmPass`.
fn armPass(m: *dsv41.Dsv41Model, spec: abl.Spec) !void {
    m.ablation = try abl.armed(spec, m.cfg.hidden_size, mlx.gpuStream());
}

fn disarmPass(m: *dsv41.Dsv41Model) void {
    if (m.ablation) |ab| ab.deinit();
    m.ablation = null;
}

/// `fx`'s stream after its layers over `in`, from position 0 (caller frees).
fn streamOf(gpa: std.mem.Allocator, fx: *Fixture, in: Input) ![]f32 {
    const out = try in.step(gpa, fx.m);
    defer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return dsv41.hostF32(out[0]);
}

/// The stream `n` tensor ranks built from `base` reach over `in`, each on its 1/n of the heads and experts (caller
/// frees), their sums met by `Group`'s fixed point; every rank's pass under `spec`'s ablation when there is one.
fn tpStream(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, spec: ?abl.Spec) ![]f32 {
    var ranks: [Group.max]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    defer for (ranks[0..made]) |r| disarmPass(r.m);
    for (ranks[0..n], 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = @intCast(n) };
        r.* = try Fixture.init(gpa, o);
        made += 1;
        if (spec) |a| try armPass(r.*.m, a);
    }
    Group.join(n);
    defer Group.leave();
    var got: [Group.max][]f32 = @splat(&.{});
    defer for (got) |g| gpa.free(g);
    // A pass fixes at least one more sum; the last pass changes none. A wide chunk sums each span's attention.
    const spans = (@as(usize, @intCast(mlx.getShape(in.x)[0])) + dsv41.SPAN - 1) / dsv41.SPAN;
    const sums = (spans + 1) * (base.hi - base.lo);
    for (0..sums + 2) |_| for (0..n) |r| {
        Group.begin(r);
        const out = try in.step(gpa, ranks[r].m);
        defer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(got[r]);
        got[r] = &.{};
        got[r] = try dsv41.hostF32(out[0]);
    };
    for (0..n) |r| try std.testing.expectEqual(sums, Group.parts[r].items.len);
    try Group.expectSettled();
    for (1..n) |r| {
        try std.testing.expectEqualSlices(f32, got[0], got[r]);
        // The ranks' caches come off the same summed stream through whole KV weights: rank 0's snapshot is every worker's.
        try expectSameCaches(gpa, ranks[0].m, ranks[r].m);
    }
    const out = got[0];
    got[0] = &.{};
    return out;
}

fn expectSameArray(gpa: std.mem.Allocator, a: A, b: A) !void {
    try std.testing.expectEqual(a.ctx == null, b.ctx == null);
    if (a.ctx == null) return;
    const u = try dsv41.hostF32(a);
    defer gpa.free(u);
    const v = try dsv41.hostF32(b);
    defer gpa.free(v);
    try std.testing.expectEqualSlices(f32, u, v);
}

fn expectSameCaches(gpa: std.mem.Allocator, a: *const dsv41.Dsv41Model, b: *const dsv41.Dsv41Model) !void {
    for (a.dec_state.?.layers, b.dec_state.?.layers) |x, y| {
        try expectSameArray(gpa, x.win.buf, y.win.buf);
        if (x.comp) |c| try expectSameArray(gpa, c.array(), y.comp.?.array());
        if (x.idx_k) |c| try expectSameArray(gpa, c.array(), y.idx_k.?.array());
        if (x.pend_kv.ctx != null) try expectSameArray(gpa, x.pend_kv, y.pend_kv);
    }
}

/// `m`'s caches as f32, layer by layer (caller frees with `freeF32s`).
fn cachesOf(gpa: std.mem.Allocator, m: *const dsv41.Dsv41Model) ![][]f32 {
    var out: std.ArrayList([]f32) = .empty;
    errdefer {
        for (out.items) |x| gpa.free(x);
        out.deinit(gpa);
    }
    for (m.dec_state.?.layers) |ls| {
        try out.append(gpa, try dsv41.hostF32(ls.win.buf));
        if (ls.comp) |c| try out.append(gpa, try dsv41.hostF32(c.array()));
        if (ls.idx_k) |c| try out.append(gpa, try dsv41.hostF32(c.array()));
        if (ls.pend_kv.ctx != null) try out.append(gpa, try dsv41.hostF32(ls.pend_kv));
    }
    return out.toOwnedSlice(gpa);
}

fn freeF32s(gpa: std.mem.Allocator, xs: [][]f32) void {
    for (xs) |x| gpa.free(x);
    gpa.free(xs);
}

fn expectSameF32s(a: []const []f32, b: []const []f32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

/// Tensor ranks in one process: a collective meets the other ranks' parts from their latest run of the same program,
/// and each pass reruns every rank's whole program until no part changes (a part depends only on those before it, so a
/// pass fixes at least one more). A part not yet shaped as the caller's stands as zeros. Sums add in rank order, as
/// every rank sums, so the ranks agree to the bit.
pub const Group = struct {
    pub const max = 4;
    const Call = struct { gather: bool, shape: [8]c_int = @splat(0), ndim: usize, dtype: mlx.mlx_dtype };
    var rank: usize = 0;
    var size: usize = max;
    var parts: [max]std.ArrayList(A) = @splat(.empty);
    var prev: [max]std.ArrayList(A) = @splat(.empty);
    var calls: [max]std.ArrayList(Call) = @splat(.empty);

    pub fn join(n: usize) void {
        size = n;
        dsv41.clusterHooks().tp_sum = &sum;
        dsv41.clusterHooks().tp_gather = &gather;
    }

    pub fn leave() void {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_gather = null;
        for (&parts, &prev, &calls) |*a, *b, *c| {
            clear(a);
            clear(b);
            a.deinit(std.testing.allocator);
            b.deinit(std.testing.allocator);
            c.deinit(std.testing.allocator);
            a.* = .empty;
            b.* = .empty;
            c.* = .empty;
        }
    }

    /// Rank `r` starts its program again.
    pub fn begin(r: usize) void {
        rank = r;
        clear(&prev[r]);
        std.mem.swap(std.ArrayList(A), &prev[r], &parts[r]);
        calls[r].clearRetainingCapacity();
    }

    fn clear(l: *std.ArrayList(A)) void {
        for (l.items) |a| _ = mlx.mlx_array_free(a);
        l.clearRetainingCapacity();
    }

    fn keep(x: A, is_gather: bool) !usize {
        try mlx.check(mlx.mlx_array_eval(x));
        var kept = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&kept, x);
        try parts[rank].append(std.testing.allocator, kept);
        const sh = mlx.getShape(x);
        var c: Call = .{ .gather = is_gather, .ndim = sh.len, .dtype = mlx.mlx_array_dtype(x) };
        @memcpy(c.shape[0..sh.len], sh);
        try calls[rank].append(std.testing.allocator, c);
        return parts[rank].items.len - 1;
    }

    fn partOf(r: usize, k: usize, like: A) ?A {
        if (r == rank) return like;
        if (k >= parts[r].items.len) return null;
        const p = parts[r].items[k];
        if (mlx.mlx_array_dtype(p) != mlx.mlx_array_dtype(like) or !std.mem.eql(c_int, mlx.getShape(p), mlx.getShape(like))) return null;
        return p;
    }

    fn sum(x: A) anyerror!A {
        const k = try keep(x, false);
        var acc: A = none;
        for (0..size) |r| {
            const p = partOf(r, k, x) orelse continue;
            if (acc.ctx == null) {
                acc = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&acc, p);
                continue;
            }
            var next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&next, acc, p, mlx.gpuStream()));
            _ = mlx.mlx_array_free(acc);
            acc = next;
        }
        return acc;
    }

    fn gather(x: A) anyerror!A {
        const k = try keep(x, true);
        var xs: [max]A = undefined;
        var zeros: [max]A = @splat(none);
        defer for (zeros) |z| if (z.ctx != null) {
            _ = mlx.mlx_array_free(z);
        };
        for (xs[0..size], zeros[0..size], 0..) |*o, *z, r| o.* = partOf(r, k, x) orelse blk: {
            const sh = mlx.getShape(x);
            z.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(z, sh.ptr, sh.len, mlx.mlx_array_dtype(x), mlx.gpuStream()));
            break :blk z.*;
        };
        const vec = mlx.mlx_vector_array_new_data(&xs, size);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, mlx.gpuStream()));
        return o;
    }

    /// Whether no rank's part moved in the last pass.
    pub fn settled() !bool {
        for (0..size) |r| {
            if (parts[r].items.len != prev[r].items.len) return false;
            for (parts[r].items, prev[r].items) |a, b| {
                if (!std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
                const u = try dsv41.hostF32(a);
                defer std.testing.allocator.free(u);
                const v = try dsv41.hostF32(b);
                defer std.testing.allocator.free(v);
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(u), std.mem.sliceAsBytes(v))) return false;
            }
        }
        return true;
    }

    /// The group settled, and every rank issued the same collectives (kind, shape and dtype) in the same order.
    pub fn expectSettled() !void {
        try std.testing.expect(try settled());
        for (1..size) |r| try std.testing.expectEqualDeep(calls[0].items, calls[r].items);
    }
};

/// What rank 0 hands the other ranks in order (its `tp_step` and `tp_pipe` hooks), for them to replay, and the state
/// they last stepped as distributed.zig keeps it (`TpLive`).
const Ops = struct {
    const Step = struct { ids: []u32, p0: usize, snap: bool, all: bool, verify: bool, gen: u64 };
    const Arm = struct { gen: u64, wire: ?abl.Wire };
    const Batch = struct { gens: [2]u64, p0s: [2]usize, ids: [2][1]u32 };
    const Op = union(enum) { step: Step, pipe, arm: Arm, batch: Batch };
    var list: std.ArrayList(Op) = .empty;
    var live: ?struct { gen: u64, n: usize } = null;

    fn step(ids: []const u32, p0: usize, snap: bool, all: bool, verify: bool, gen: u64, images: ?A) anyerror!void {
        if (images != null) return error.TestUnexpectedResult;
        const own = try std.testing.allocator.dupe(u32, ids);
        errdefer std.testing.allocator.free(own);
        try list.append(std.testing.allocator, .{ .step = .{ .ids = own, .p0 = p0, .snap = snap, .all = all, .verify = verify, .gen = gen } });
        live = if (verify) null else .{ .gen = gen, .n = p0 + ids.len };
    }

    fn pipe(gen: u64, n: usize) anyerror!bool {
        const l = live orelse return false;
        if (l.gen != gen or l.n != n) return false;
        try list.append(std.testing.allocator, .pipe);
        live = .{ .gen = gen, .n = n + 1 };
        return true;
    }

    /// Its own handles on the wire's tables (`tpArm` frees its own); any message but a step clears the pipe, as `sendMsg` does.
    fn arm(gen: u64, w: ?*const abl.Wire) anyerror!void {
        var own: ?abl.Wire = null;
        if (w) |x| {
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&r, x.r));
            var q = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&q, x.q));
            own = x.*;
            own.?.r = r;
            own.?.q = q;
        }
        errdefer if (own) |o| {
            for ([_]mlx.mlx_array{ o.r, o.q }) |a| _ = mlx.mlx_array_free(a);
        };
        try list.append(std.testing.allocator, .{ .arm = .{ .gen = gen, .wire = own } });
        live = null;
    }

    /// One token for each of two states.
    fn batch(gens: []const u64, p0s: []const usize, chunks: []const []const u32, verify: bool) anyerror!void {
        if (gens.len != 2 or verify) return error.TestUnexpectedResult;
        try list.append(std.testing.allocator, .{ .batch = .{ .gens = gens[0..2].*, .p0s = p0s[0..2].*, .ids = .{ chunks[0][0..1].*, chunks[1][0..1].* } } });
        live = null;
    }

    fn count(tag: std.meta.Tag(Op)) usize {
        var c: usize = 0;
        for (list.items) |op| c += @intFromBool(op == tag);
        return c;
    }

    fn reset() void {
        for (list.items) |op| switch (op) {
            .step => |st| std.testing.allocator.free(st.ids),
            .arm => |a| if (a.wire) |w| {
                for ([_]mlx.mlx_array{ w.r, w.q }) |x| _ = mlx.mlx_array_free(x);
            },
            .pipe, .batch => {},
        };
        list.clearRetainingCapacity();
        live = null;
    }

    fn join(ranks: usize, pipes: bool) void {
        const h = dsv41.clusterHooks();
        h.tp_step = &step;
        h.tp_pipe = if (pipes) &pipe else null;
        h.tp_arm = &arm;
        h.tp_batch = &batch;
        Group.join(ranks);
    }

    fn leave() void {
        const h = dsv41.clusterHooks();
        h.tp_step = null;
        h.tp_pipe = null;
        h.tp_arm = null;
        h.tp_batch = null;
        Group.leave();
        reset();
        list.deinit(std.testing.allocator);
        list = .empty;
    }
};

fn argmaxOf(logits: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_argmax_axis(&o, logits, -1, false, mlx.gpuStream()));
    return o;
}

fn readToken(t: A) !u32 {
    try mlx.check(mlx.mlx_array_eval(t));
    return (mlx.mlx_array_data_uint32(t) orelse return error.NoData)[0];
}

fn asyncEval(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// Rank 0 as the engine's pipelined greedy decode drives it (`generate/step.zig` `next`): each step's forward is built
/// on the still-lazy argmax of the last logits before the token before it is read, so a stop (`eos`, the last of `max`
/// tokens) leaves the forwards already built. `snap_after`: a snapshot armed that many tokens past the prompt.
fn leadDecode(m: *dsv41.Dsv41Model, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, dir: ?A, out: *std.ArrayList(u32)) !void {
    const gpa = std.testing.allocator;
    out.clearRetainingCapacity();
    try dsv41.reset(m, gpa);
    if (dir) |d| try abl.stateArm(&m.dec_state.?, ablationSpec(d), m.cfg.hidden_size, m.s);
    m.dec_state.?.snap_at = if (snap_after) |k| prompt.len + k else null;
    const first = try dsv41.extendResumable(m, gpa, prompt, null);
    defer _ = mlx.mlx_array_free(first);
    const t1 = try argmaxOf(first);
    defer _ = mlx.mlx_array_free(t1);
    var logits = try dsv41.extendResumableGpu(m, gpa, t1);
    var pending: A = none;
    defer {
        _ = mlx.mlx_array_free(logits);
        if (pending.ctx != null) _ = mlx.mlx_array_free(pending);
    }
    try asyncEval(&.{ t1, logits });
    var next = try readToken(t1);
    while (out.items.len + 1 < max) {
        const t = try argmaxOf(logits);
        const nl = dsv41.extendResumableGpu(m, gpa, t) catch |e| {
            _ = mlx.mlx_array_free(t);
            return e;
        };
        _ = mlx.mlx_array_free(logits);
        logits = nl;
        try asyncEval(&.{ t, logits });
        if (pending.ctx != null) {
            next = try readToken(pending);
            _ = mlx.mlx_array_free(pending);
        }
        pending = t;
        if (eos != null and next == eos.?) return;
        try out.append(gpa, next);
    }
    if (pending.ctx != null) next = try readToken(pending);
    if (eos == null or next != eos.?) try out.append(gpa, next);
}

/// Rank 0's `lead` over `args` and each worker's replay of what it handed them, over and over until the group settles.
fn settle(ranks: []const *Fixture, lead: anytype, args: anytype) !void {
    var pass: usize = 0;
    while (true) : (pass += 1) {
        if (pass == 300) return error.TestNoFixedPoint;
        for (ranks, 0..) |r, i| {
            Group.begin(i);
            if (i == 0) {
                Ops.reset();
                try @call(.auto, lead, args);
            } else try followDecode(r.m);
        }
        if (pass > 0 and try Group.settled()) break;
    }
    try Group.expectSettled();
}

/// Rank 0 over two states, both under `dir`'s ablation when there is one: their prompts, a step of the second alone,
/// then a step of both as one batch. `out` is `token`'s logit after the step alone and in the batch's two rows.
fn leadBatch(m: *dsv41.Dsv41Model, dir: ?A, token: usize, out: *[3]f32) !void {
    const gpa = std.testing.allocator;
    const prompts = [2][3]u32{ .{ 11, 400, 7 }, .{ 901, 55, 23 } };
    var gens: [2]u64 = undefined;
    var first: ?dsv41.State = null;
    defer if (first) |*st| st.deinit();
    for (&prompts, &gens, 0..) |*prompt, *gen, k| {
        if (k == 1) {
            first = m.dec_state;
            m.dec_state = null;
        }
        try dsv41.reset(m, gpa);
        if (dir) |d| try abl.stateArm(&m.dec_state.?, ablationSpec(d), m.cfg.hidden_size, m.s);
        gen.* = m.state_gen;
        _ = mlx.mlx_array_free(try dsv41.extendResumable(m, gpa, prompt, null));
    }
    const alone = try dsv41.extendResumable(m, gpa, &.{5}, null);
    defer _ = mlx.mlx_array_free(alone);
    const both = try dsv41.extendBatched(m, gpa, &.{ &first.?, &m.dec_state.? }, &gens, &.{ &.{9}, &.{14} }, false);
    defer _ = mlx.mlx_array_free(both);
    const u = try dsv41.hostF32(alone);
    defer gpa.free(u);
    const v = try dsv41.hostF32(both);
    defer gpa.free(v);
    try std.testing.expectEqual(2 * m.vocab, v.len);
    out.* = .{ @abs(u[token]), @abs(v[token]), @abs(v[m.vocab + token]) };
}

/// A worker replaying what rank 0 handed it, from a fresh state.
fn followDecode(m: *dsv41.Dsv41Model) !void {
    const gpa = std.testing.allocator;
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    for (Ops.list.items) |op| switch (op) {
        .step => |s| try dsv41.tpWorkerStep(m, gpa, &parked, s.gen, s.ids, s.p0, s.snap, @as(dsv41.Want, if (s.all) .all else .last), s.verify, null),
        .pipe => try dsv41.tpWorkerPipe(m, gpa),
        .arm => |a| try dsv41.tpWorkerArm(m, a.gen, if (a.wire) |*w| w else null),
        .batch => |b| try dsv41.tpWorkerBatch(m, gpa, &parked, &b.gens, &b.p0s, &.{ &b.ids[0], &b.ids[1] }, false),
    };
}

const Decoded = struct {
    tokens: []u32,
    /// Where every rank's state ends.
    n: usize,
    /// Rank 0's steps with their header, those it piped, and its ablation arms.
    steps: usize,
    pipes: usize,
    arms: usize,
    /// Rank 0's caches at the end.
    caches: [][]f32,

    fn deinit(d: Decoded, gpa: std.mem.Allocator) void {
        gpa.free(d.tokens);
        freeF32s(gpa, d.caches);
    }
};

/// `ranks` (rank 0 first) decoding `prompt` as one tensor group, rank 0 piping its steps when `pipes` lets it, its state
/// under `dir`'s ablation when there is one; every rank meets every collective in the same order and shape, and ends
/// where rank 0 does with its caches.
fn decodeGroup(ranks: []const *Fixture, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, pipes: bool, dir: ?A) !Decoded {
    const gpa = std.testing.allocator;
    Ops.join(ranks.len, pipes);
    defer Ops.leave();
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    try settle(ranks, leadDecode, .{ ranks[0].m, prompt, max, eos, snap_after, dir, &tokens });
    const lead = ranks[0].m;
    for (ranks[1..]) |r| {
        try std.testing.expectEqual(lead.dec_state.?.n, r.m.dec_state.?.n);
        try expectSameCaches(gpa, lead, r.m);
    }
    const caches = try cachesOf(gpa, lead);
    errdefer freeF32s(gpa, caches);
    return .{ .tokens = try gpa.dupe(u32, tokens.items), .n = lead.dec_state.?.n, .steps = Ops.count(.step), .pipes = Ops.count(.pipe), .arms = Ops.count(.arm), .caches = caches };
}

test "dist N-rank: four ranks decode with the token on the GPU as with its id in a header each step, bit for bit, and end where rank 0 stops" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var ranks: [4]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        r.* = try Fixture.initWhole(gpa, .{ .rank = @intCast(i), .size = 4 });
        made += 1;
    }
    const prompt = [_]u32{ 11, 400, 7, 901, 55 };
    const max = 6;
    const ref = try decodeGroup(&ranks, &prompt, max, null, null, false, null);
    defer ref.deinit(gpa);
    try std.testing.expectEqual(@as(usize, max), ref.tokens.len);
    try std.testing.expectEqual(@as(usize, 0), ref.pipes);
    // The last of `max` tokens: every decode step after the prompt's goes by bell alone.
    const piped = try decodeGroup(&ranks, &prompt, max, null, null, true, null);
    defer piped.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref.tokens, piped.tokens);
    try std.testing.expectEqual(ref.n, piped.n);
    try std.testing.expectEqual(@as(usize, 1), piped.steps);
    try std.testing.expectEqual(ref.steps - 1, piped.pipes);
    try expectSameF32s(ref.caches, piped.caches);
    // An EOS mid-stream (the first id not seen before it); piped, a snapshot armed mid-stream sends its step's header.
    const k = for (ref.tokens[1..], 1..) |t, i| {
        if (std.mem.indexOfScalar(u32, ref.tokens[0..i], t) == null) break i;
    } else return error.TestUnexpectedResult;
    const ref_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], null, false, null);
    defer ref_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref.tokens[0..k], ref_eos.tokens);
    const piped_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], 2, true, null);
    defer piped_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref_eos.tokens, piped_eos.tokens);
    try std.testing.expectEqual(ref_eos.n, piped_eos.n);
    try std.testing.expectEqual(@as(usize, 2), piped_eos.steps);
    try std.testing.expectEqual(ref_eos.steps - 2, piped_eos.pipes);
    try expectSameF32s(ref_eos.caches, piped_eos.caches);
}

test "dist N-rank: an ablated state decodes on every rank as one, rank 0 arming its workers once, piped or not" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        r.* = try Fixture.initWhole(gpa, .{ .rank = @intCast(i), .size = 2 });
        made += 1;
    }
    const dir = try oneHot(gpa, ranks[0].m.cfg.hidden_size, 3);
    defer _ = mlx.mlx_array_free(dir);
    const prompt = [_]u32{ 11, 400, 7, 901, 55 };
    const max = 6;
    const plain = try decodeGroup(&ranks, &prompt, max, null, null, false, null);
    defer plain.deinit(gpa);
    // A worker that skipped the arm would part from rank 0's stream: `decodeGroup` holds every rank to its caches.
    const ablated = try decodeGroup(&ranks, &prompt, max, null, null, false, dir);
    defer ablated.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), plain.arms);
    try std.testing.expectEqual(@as(usize, 1), ablated.arms);
    var parts = false;
    for (plain.caches, ablated.caches) |u, v| parts = parts or !std.mem.eql(u8, std.mem.sliceAsBytes(u), std.mem.sliceAsBytes(v));
    try std.testing.expect(parts);
    // Once armed, the decode steps go by bell alone and the workers keep wearing it.
    const piped = try decodeGroup(&ranks, &prompt, max, null, null, true, dir);
    defer piped.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), piped.arms);
    try std.testing.expect(piped.pipes > 0);
    try std.testing.expectEqualSlices(u32, ablated.tokens, piped.tokens);
    try expectSameF32s(ablated.caches, piped.caches);
}

test "dist N-rank: every attention and MoE write of a group's decode step is ablated, a state alone and two as a batch" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        r.* = try Fixture.initWhole(gpa, .{ .rank = @intCast(i), .size = 2 });
        made += 1;
    }
    // `token`'s logit reads the final stream along its head row times the final norm. Ablated along that direction the
    // logit is 0, unless a write kept its part of it.
    const token = 17;
    const m = ranks[0].m;
    const dim = m.cfg.hidden_size;
    const head = try dsv41.hostF32(m.head.w);
    defer gpa.free(head);
    const norm = try dsv41.hostF32(m.norm);
    defer gpa.free(norm);
    const read = head[token * dim ..][0..dim];
    for (read, norm) |*x, n| x.* *= n;
    const dir = unitDir(read);
    defer _ = mlx.mlx_array_free(dir);
    // With the attention kernel (a NAX load's) the batch runs `batchedLayer`, without it `batchedFused`.
    const attn = [_]@TypeOf(m.dec.attn){ ranks[0].m.dec.attn, ranks[1].m.dec.attn };
    defer for (ranks, attn) |r, k| {
        r.m.dec.attn = k;
    };
    for (0..2) |k| {
        if (k == 1) for (ranks) |r| {
            r.m.dec.attn = null;
        };
        var plain: [3]f32 = undefined;
        var ablated: [3]f32 = undefined;
        Ops.join(ranks.len, false);
        defer Ops.leave();
        try settle(&ranks, leadBatch, .{ m, null, token, &plain });
        try settle(&ranks, leadBatch, .{ m, dir, token, &ablated });
        try std.testing.expectEqual(@as(usize, 1), Ops.count(.batch));
        std.debug.print("[abl] plain {any}, ablated {any}\n", .{ plain, ablated });
        for (plain, ablated) |p, a| try std.testing.expect(a <= p / 32);
    }
}
