//! A DeepSeek-V4.1 model at the release's shapes over random weights in the served formats, built through the plugin's
//! own `init` as a pair worker holding layers [lo, hi) (no embed, head or Engram), its state prefilled with `ctx`
//! random stream rows through those layers: what the decode kernels' tests and ubenches run against.

const ggemm = @import("../prompt/gate_gemm.zig");
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const resident = @import("../../../sdk/weights/resident.zig");
const sdk_fixture = @import("../../../sdk/testing/fixture.zig");
const config = @import("../config.zig");
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const device = @import("../../../mlx/device.zig");
const out_run = @import("../prompt/out_run.zig");
const digest = @import("../prompt/digest.zig");
const engram = @import("../engram.zig");
const seq_split = @import("../prompt/seq_split.zig");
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
    /// A tensor rank scores its own rows of a wide index span and gathers the picks (`Dsv41Model.idx_split`); off, every
    /// rank scores every row. Set here whatever the environment says.
    idx_split: bool = true,
    seq_split: bool = false,
    /// The sequence split's packed gathers and the run of its attention sum (`Dsv41Model.seq_pack`, `seq_sum_run`).
    seq_pack: bool = false,
    seq_sum_run: usize = 0,
    seq_halves: bool = false,
    /// The halves' experts in two parts around the other half's work (`Dsv41Model.seq_hide`).
    seq_hide: bool = false,
    /// An encode pass's halves gather CED's compressor rows (`Dsv41Model.seq_ced`).
    seq_ced: bool = false,
    /// A replaying chunk's halves gather CED's rows and the replayed rows (`Dsv41Model.tail_hide`).
    tail_hide: bool = false,
    /// A chunk past 16384 rows runs halves of up to 16384 rows (`Dsv41Model.half_wide`).
    half_wide: bool = false,
    /// A half's index picks are sent ahead of the GPU work before them (`Dsv41Model.picks_hide`).
    picks_hide: bool = false,
    /// The chunk plan's cut of a chunk's halves (`Dsv41Model.plan`).
    plan: bool = false,
    /// A step's short expert tail rides the call before it (`Dsv41Model.tail_ride`).
    tail_ride: bool = false,
    moe_rows: ?usize = null,
    /// Spans a tensor rank's wide prompt layer joins a run (`Dsv41Model.out_run`), set here whatever the environment
    /// says.
    out_run: usize = out_run.default_spans,
    /// `Dsv41Model.out_piece` and the encoder layers' dense weights kept from the load (`InitOpts.dense_keep`), set
    /// here whatever the environment says.
    out_piece: bool = false,
    dense_keep: bool = false,
    /// `Dsv41Model.combine_epi`, set here whatever the environment says.
    combine_epi: bool = false,
};

/// The plan a worker gets from rank 0, as `opts` sets it.
fn planOf(opts: Opts) dsv41.TpPlan {
    return .{ .idx_split = opts.idx_split, .seq_split = opts.seq_split, .seq_pack = opts.seq_pack, .seq_halves = opts.seq_halves, .seq_hide = opts.seq_hide, .seq_ced = opts.seq_ced, .tail_hide = opts.tail_hide, .half_wide = opts.half_wide, .picks_hide = opts.picks_hide, .plan = opts.plan, .tail_ride = opts.tail_ride, .seq_sum_run = opts.seq_sum_run, .out_run = opts.out_run };
}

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
        // The plan a worker gets from rank 0, on every rank.
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = .{ .lo = opts.lo, .hi = opts.hi, .worker = true }, .act = opts.act, .tp = opts.tp, .tensor = planOf(opts), .tp_moe_rows = opts.tp_moe_rows, .pair_line = opts.tp != null and opts.tp.?.size == 2, .out_piece = opts.out_piece, .dense_keep = opts.dense_keep, .combine_epi = opts.combine_epi });
        errdefer fx.m.deinit();
        if (!opts.fused) fx.m.dec.deinit();
        if (opts.moe_rows) |rows| fx.m.moe_rows = rows;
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

    /// One rank of a two-Mac tensor split at the release's widths and expert count (its half of every expert and head,
    /// summing nothing), one encoder layer deep (a KV and index source, as layer 2) and `dec` decoder layers past the
    /// CED split (the first a KV, index and candidate source, as layer 20), over a small vocabulary.
    pub fn initCedRank(gpa: std.mem.Allocator, dec: usize) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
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
        for (0..n) |li| try fx.putLayer(&cfg, "layers.{d}.", li, cfg.num_experts, true, null);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{});
        errdefer fx.m.deinit();
        if ((fx.m.ced_split orelse 0) != 1) return error.TestUnexpectedResult;
        return fx;
    }

    /// One rank of a tensor pair (`opts.tp`) as a pair worker over a CED model two layers deep: layer 0 pools pairs and
    /// indexes them (as layer 2), layer 1 is the CED split with its ratio-1 compressor (as layer 20). `opts` gives the
    /// experts and the plan; its layer range and context are not read.
    pub fn initCedPair(gpa: std.mem.Allocator, opts: Opts) !*Fixture {
        const fx = try gpa.create(Fixture);
        errdefer gpa.destroy(fx);
        var cfg = try releaseConfig();
        const n = 2;
        cfg.num_hidden_layers = n;
        cfg.num_experts = opts.experts;
        cfg.dsv41_n_engram_layers = 0;
        cfg.dsv4_n_compress_ratios = n;
        cfg.dsv4_compress_ratios = @splat(1);
        cfg.dsv4_compress_ratios[0] = 2;
        cfg.dsv41_kv_sources = 0b11;
        cfg.dsv41_index_sources = 0b11;
        cfg.dsv41_candidate_source = 1;
        fx.* = .{ .gpa = gpa, .m = undefined, .w = resident.Weights.init(gpa), .seed = opts.seed };
        errdefer fx.w.deinit();
        for (0..n) |li| try fx.putLayer(&cfg, "layers.{d}.", li, opts.experts, opts.experts_fp4, opts.experts_affine);
        if (opts.tp) |t| try fx.sliceShard(t);
        fx.m = try dsv41.init(gpa, &cfg, &fx.w, mlx.gpuStream(), .{ .pair = .{ .lo = 0, .hi = n, .worker = true }, .act = opts.act, .tp = opts.tp, .tensor = planOf(opts), .pair_line = opts.tp != null and opts.tp.?.size == 2, .out_piece = opts.out_piece, .dense_keep = opts.dense_keep, .combine_epi = opts.combine_epi });
        errdefer fx.m.deinit();
        if (!opts.fused) fx.m.dec.deinit();
        if (opts.moe_rows) |rows| fx.m.moe_rows = rows;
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
        // Layer 20's second span is the first to see as many groups as it keeps picks: the ranks score it in parts.
        const got = try tpStream(gpa, base, in, 2, @intFromBool(rows >= 2 * dsv41.SPAN));
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dsv41 out run: two tensor ranks reach the span-by-span stream words at every run length, one attention sum a whole run" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // The release's formats in bf16 (fp8 `wo_a`, mxfp8 `wo_b`), each rank on half the heads and output groups.
    var base: Opts = .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .experts_fp4 = true, .out_run = 1 };
    const src = try Fixture.init(gpa, base);
    defer src.deinit();
    // Eight whole spans and a short ninth: runs of 3 stay under the rows `wo_b` goes dense at, runs of 4 and 8 take the
    // dense one, and the spans after the last whole run go alone. `tpStream` holds each rank to one sum a run, and to
    // the one gather of layer 20's picks (its whole spans past the first are scored in parts at any run length).
    const in = try Input.of(src, 8 * dsv41.SPAN + 100);
    defer in.deinit();
    const want = try tpStream(gpa, base, in, 2, 1);
    defer gpa.free(want);
    for ([_]usize{ 3, 4, 8 }) |run| {
        base.out_run = run;
        const got = try tpStream(gpa, base, in, 2, 1);
        defer gpa.free(got);
        var moved: usize = 0;
        var worst: u32 = 0;
        for (want, got) |u, v| {
            const d = out_run.bf16Ulps(u, v);
            moved += @intFromBool(d != 0);
            worst = @max(worst, d);
        }
        std.debug.print("[out-run] two ranks, {d} spans a run against span by span: {d} of {d} stream words moved, at most {d} bf16 steps\n", .{ run, moved, want.len, worst });
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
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
        const got = try tpStream(gpa, base, in, 4, 0);
        defer gpa.free(got);
        var peak: f32 = 0;
        for (want) |v| peak = @max(peak, @abs(v));
        try std.testing.expect(peak > 0);
        for (want, got) |u, v| try std.testing.expect(@abs(u - v) <= tol * peak);
    }
}

test "dsv41 seq split: two ranks preserve the stream words with whole spans and a short odd last span" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]usize{ 2 * dsv41.SPAN, dsv41.SPAN + 33 }, [_]usize{ 20, 2 }) |rows, lo| {
        // Layer 20 splits the second span's picks. Layer 2 pools pairs and keeps the odd row for the next chunk.
        var o: Opts = .{ .lo = lo, .hi = lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const picks: usize = @intFromBool(lo == 20);
        const in = try Input.of(f, rows);
        defer in.deinit();
        var baseline: [][]f32 = undefined;
        const want = try tpStreamWithCaches(gpa, o, in, 2, picks, &baseline);
        defer freeF32s(gpa, baseline);
        defer gpa.free(want);
        o.seq_split = true;
        o.seq_halves = true; // Short chunks keep one attention and one MoE scatter per layer.
        // Two latent/window and three router gathers per layer, two source projections and the terminal stream and mix.
        const gathers = 5 * (o.hi - o.lo) + 2 + 2 + picks;
        var split: [][]f32 = undefined;
        const got = try tpStreamWithCaches(gpa, o, in, 2, gathers, &split);
        defer freeF32s(gpa, split);
        defer gpa.free(got);
        var moved: usize = 0;
        var worst: u32 = 0;
        for (want, got) |u, v| {
            const ulps = out_run.bf16Ulps(u, v);
            moved += @intFromBool(ulps != 0);
            worst = @max(worst, ulps);
        }
        std.debug.print("[seq-split] {d} rows: {d}/{d} stream words moved, maximum {d} bf16 steps\n", .{ rows, moved, got.len, worst });
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        try expectSameF32s(baseline, split);
    }
}

test "dsv41 seq halves: skewed ranks preserve the split stream and caches across the cut" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for ([_]usize{ 8192, 7001 }, [_]bool{ false, true }) |rows, pack| {
        // Layer 2 pools and indexes the rows. Layer 3 consumes its keys on both sides of the cut.
        var opts: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true };
        const src = try Fixture.init(gpa, opts);
        defer src.deinit();
        const in = try Input.of(src, rows);
        defer in.deinit();
        var plain: [][]f32 = undefined;
        const want = try tpStreamWithCaches(gpa, opts, in, 2, 15, &plain);
        defer freeF32s(gpa, plain);
        defer gpa.free(want);
        opts.seq_halves = true;
        opts.seq_pack = pack;
        opts.seq_sum_run = if (pack) 2 else 0;
        // Each also with `Dsv41Model.out_piece` (`wo_a`'s rows regrouped as words, one `wo_b` a full piece of a half's
        // sum) and the encoder layers' dense weights kept from the load.
        for ([_]bool{ false, true }) |piece| {
            opts.out_piece = piece;
            opts.dense_keep = piece;
            var halves: [][]f32 = undefined;
            const got = try tpStreamWithCaches(gpa, opts, in, 2, if (pack) 20 else 30, &halves);
            defer freeF32s(gpa, halves);
            defer gpa.free(got);
            var moved: usize = 0;
            var worst: u32 = 0;
            for (want, got) |x, y| {
                const ulps = out_run.bf16Ulps(x, y);
                moved += @intFromBool(ulps != 0);
                worst = @max(worst, ulps);
            }
            std.debug.print("[seq-halves] {d} rows, out piece and dense keep {}: {d} stream words moved, at most {d} bf16 steps\n", .{ rows, piece, moved, worst });
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
            try expectSameF32s(plain, halves);
        }
    }
}

test "dsv41 seq halves: full and ragged wide chunks match the plain split on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = 8192 };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    for ([_]usize{ 16384, 11350 }, [_]usize{ 8192, 5632 }) |rows, cut| {
        const in = try Input.of(f, rows);
        defer in.deinit();
        o.seq_halves = false;
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        // The halves also with `Dsv41Model.out_piece` (one `wo_b` a full piece of each half's sum) and the encoder
        // layers' dense weights kept from the load.
        for ([_]bool{ false, true }) |piece| {
            o.out_piece = piece;
            o.dense_keep = piece;
            var halves: [][]f32 = undefined;
            const got = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), &halves);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, halves);
            try std.testing.expect(try sameStream(gpa, if (piece) "skewed halves with one wo_b a piece and dense weights kept against the plain split" else "skewed halves against the plain split", want, got));
            try expectSameF32s(plain, halves);
        }
        o.out_piece = false;
        o.dense_keep = false;
    }
}

test "dsv41 seq hide: the halves' experts in two parts keep two ranks' stream, mix and caches, with the same collectives in another order" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // A 16k chunk and an 8k chunk cut in the middle, then the 109k prompt's last chunk on the plan's cut. Its half B
    // runs its last 2526 rows as a second expert call on the release bank's smaller row tile, so B's experts have two
    // gate-up parts.
    for ([_]usize{ 16384, 8192, 10718 }, [_]usize{ 8192, 4096, 6656 }) |rows, cut| {
        o.plan = rows == 10718;
        o.experts = if (o.plan) 384 else 8;
        const in = try Input.of(source, rows);
        defer in.deinit();
        const scatters = splitScatters(o, cut) + splitScatters(o, rows - cut);
        o.seq_hide = false;
        var today_calls: std.ArrayList(Group.Call) = .empty;
        defer today_calls.deinit(gpa);
        var today: [][]f32 = undefined;
        const want = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &today, &today_calls);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, today);
        o.seq_hide = true;
        var hide_calls: std.ArrayList(Group.Call) = .empty;
        defer hide_calls.deinit(gpa);
        var hidden: [][]f32 = undefined;
        const got = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &hidden, &hide_calls);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, hidden);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "hidden waits, {d} rows cut at {d}", .{ rows, cut }), want, got));
        try expectSameF32s(today, hidden);
        // Every collective is still issued, in kind, shape and dtype. A's MoE sum now follows B's two router gathers
        // (packed: the MoE input, then the ids with the weights).
        try expectSameCallSet(gpa, today_calls.items, hide_calls.items);
        const moe_rows = 2 * seq_split.Rows.init(cut, dsv41.SPAN, 0).width;
        const first = firstScatter(today_calls.items, moe_rows).?;
        try std.testing.expectEqual(first + 2, firstScatter(hide_calls.items, moe_rows).?);
    }
}

test "dsv41 picks hide: index picks sent ahead of the work before them keep two ranks' stream, mix and caches, with the same collectives in another order" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layer 2 is an index source: each half scores its rows of a span in parts and gathers every rank's picks.
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const rows = 16384;
    const cut = 8192;
    const in = try Input.of(source, rows);
    defer in.deinit();
    const scatters = splitScatters(o, cut) + splitScatters(o, rows - cut);
    // One index group a half, then groups of four spans, as a long prompt's bound cuts them.
    defer dsv41.test_index_group = null;
    for ([_]?usize{ null, 4 }) |group| {
        dsv41.test_index_group = group;
        o.picks_hide = false;
        var today_calls: std.ArrayList(Group.Call) = .empty;
        defer today_calls.deinit(gpa);
        var today: [][]f32 = undefined;
        const want = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &today, &today_calls);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, today);
        o.picks_hide = true;
        var hide_calls: std.ArrayList(Group.Call) = .empty;
        defer hide_calls.deinit(gpa);
        var hidden: [][]f32 = undefined;
        const got = try tpChunkedCalls(gpa, o, in, &.{rows}, scatters, &hidden, &hide_calls);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, hidden);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "hidden picks, index groups of {?d} spans", .{group}), want, got));
        try expectSameF32s(today, hidden);
        // Every collective is still issued; the picks, B's input and A's routes move ahead of the attention sums.
        try expectSameCallSet(gpa, today_calls.items, hide_calls.items);
        try std.testing.expect(!sameCallOrder(today_calls.items, hide_calls.items));
    }
}

/// `a` and `b` hold the same collectives in the same order.
fn sameCallOrder(a: []const Group.Call, b: []const Group.Call) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x.kind != y.kind or x.dtype != y.dtype or x.ndim != y.ndim or !std.mem.eql(c_int, &x.shape, &y.shape)) return false;
    return true;
}

test "dsv41 seq ced: an encode pass's halves hand CED its compressor rows in place of the stream, keeping two ranks' caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // Halves of 8192 and 4096 rows, and a ragged chunk whose rank 1 holds a short last span. Each also pooled span by
    // span: the CED projection then takes the other mix kernel.
    for ([_]usize{ 16384, 8192, 11350 }) |rows| for ([_]bool{ true, false }) |joined| {
        const run_env = env.override(.MLX_SERVE_DSV41_COMPRESS_RUN, if (joined) "1" else "0");
        defer run_env.restore();
        const in = try Input.of(source, rows);
        defer in.deinit();
        o.seq_ced = false;
        var stream_gathers: usize = 0;
        const want = try tpEncode(gpa, o, in, &stream_gathers);
        defer freeF32s(gpa, want);
        o.seq_ced = true;
        var ced_gathers: usize = 0;
        const got = try tpEncode(gpa, o, in, &ced_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[seq-ced] {d} rows, joined {}: {d} gathers against {d}\n", .{ rows, joined, ced_gathers, stream_gathers });
        try expectSameF32s(want, got);
        // One gather of CED's rows a half replaces the two of its stream and mix.
        try std.testing.expectEqual(stream_gathers - 2, ced_gathers);
    };
}

test "dsv41 tail hide: a replaying chunk's halves hand over CED's rows and the replayed rows in place of the stream, keeping two ranks' replay and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_ced = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // A 16k chunk alone; the 44k prompt's shape, a 16k encode chunk then its 11350-row last chunk on the plan's cut;
    // a short last chunk the halves do not take, which runs today's path with the switch on.
    const Case = struct { ends: []const usize, plan: bool, halves: bool };
    for ([_]Case{
        .{ .ends = &.{16384}, .plan = false, .halves = true },
        .{ .ends = &.{ 16384, 16384 + 11350 }, .plan = true, .halves = true },
        .{ .ends = &.{3160}, .plan = false, .halves = false },
    }) |c| {
        o.plan = c.plan;
        const in = try Input.of(source, c.ends[c.ends.len - 1]);
        defer in.deinit();
        o.tail_hide = false;
        var stream_gathers: usize = 0;
        const want = try tpReplay(gpa, o, in, c.ends, &stream_gathers);
        defer freeF32s(gpa, want);
        o.tail_hide = true;
        var tail_gathers: usize = 0;
        const got = try tpReplay(gpa, o, in, c.ends, &tail_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[tail-hide] chunks ending {any}: {d} gathers against {d}\n", .{ c.ends, tail_gathers, stream_gathers });
        try expectSameF32s(want, got);
        // The halves' two streams and two mixes become one gather of CED's rows a half and one of the replayed rows.
        try std.testing.expectEqual(if (c.halves) stream_gathers - 1 else stream_gathers, tail_gathers);
    }
}

test "dsv41 half wide: a 32768-row chunk and a ragged one past 16384 rows in wide halves match the plain split on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // 16384 + 16384 rows, each half one 16384-row expert call. 20480 + 20480 rows: calls wider than any a chunk of up
    // to 32768 rows makes. Then 16384 rows and the 44k prompt's last chunk as one chunk on the plan's cut with the
    // release's 384 experts: 13824 rows, and 13911 rows whose experts pad to 14080.
    const Case = struct { rows: usize, plan: bool, cut: usize };
    for ([_]Case{
        .{ .rows = 32768, .plan = false, .cut = 16384 },
        .{ .rows = 40960, .plan = false, .cut = 20480 },
        .{ .rows = 27735, .plan = true, .cut = 13824 },
    }) |c| {
        o.experts = if (c.plan) 384 else 8;
        const in = try Input.of(source, c.rows);
        defer in.deinit();
        o.seq_halves = false;
        o.seq_hide = false;
        o.half_wide = false;
        o.plan = false;
        const sorted = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "0");
        defer sorted.restore();
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        o.half_wide = true;
        o.plan = c.plan;
        // The halves' experts whole on the argsorts, then in two parts around the other half's work
        // (`Dsv41Model.seq_hide`) on the counting sort, whose 20480-row call counts 122880 routes.
        for ([_]bool{ false, true }) |hide| {
            o.seq_hide = hide;
            const counted = env.override(.MLX_SERVE_DSV41_MOE_CSORT, if (hide) "1" else "0");
            defer counted.restore();
            var halves: [][]f32 = undefined;
            const got = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.cut) + splitScatters(o, c.rows - c.cut), &halves);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, halves);
            var label: [112]u8 = undefined;
            try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "{d} rows in wide halves {d} + {d}, hidden waits {}, against the plain split", .{ c.rows, c.cut, c.rows - c.cut, hide }), want, got));
            try expectSameF32s(plain, halves);
        }
    }
}

test "dsv41 half wide: a 32768-row chunk in halves of 16384 gives two ranks the stream and caches of two 16384-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const half = 16384;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const in = try Input.of(source, 2 * half);
    defer in.deinit();
    // The switch off: two 16384-row chunks, halves of 8192 rows.
    var off_calls: std.ArrayList(Group.Call) = .empty;
    defer off_calls.deinit(gpa);
    var off: [][]f32 = undefined;
    const want = try tpChunkedCalls(gpa, o, in, &.{ half, 2 * half }, 4 * splitScatters(o, half / 2), &off, &off_calls);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, off);
    o.half_wide = true;
    // The switch leaves chunks of up to 16384 rows as they are: the same collectives in the same order.
    var same_calls: std.ArrayList(Group.Call) = .empty;
    defer same_calls.deinit(gpa);
    var same: [][]f32 = undefined;
    const narrow = try tpChunkedCalls(gpa, o, in, &.{ half, 2 * half }, 4 * splitScatters(o, half / 2), &same, &same_calls);
    defer _ = mlx.mlx_array_free(narrow);
    defer freeF32s(gpa, same);
    try std.testing.expect(try sameStream(gpa, "two 16384-row chunks with wide halves allowed against the switch off", want, narrow));
    try expectSameF32s(off, same);
    try std.testing.expectEqualDeep(off_calls.items, same_calls.items);
    // One 32768-row chunk: halves of 16384 rows, one expert call each.
    var wide: [][]f32 = undefined;
    const got = try tpChunked(gpa, o, in, &.{2 * half}, 2 * splitScatters(o, half), &wide);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, wide);
    try std.testing.expect(try sameStream(gpa, "one 32768-row chunk in halves of 16384 against two 16384-row chunks", want, got));
    try expectSameF32s(off, wide);
}

test "dsv41 combine epi: the shared down projection carrying the MoE's combine keeps two ranks' stream and caches in 16384-row halves and a ragged tail" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .half_wide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    // The best line's 32768-row chunk (two expert calls of 16384 rows a layer) and the 44k prompt's ragged last chunk
    // on the plan's cut with the release's 384 experts (13824 + 13911 rows, padded expert calls).
    const Case = struct { rows: usize, plan: bool, cut: usize };
    for ([_]Case{ .{ .rows = 32768, .plan = false, .cut = 16384 }, .{ .rows = 27735, .plan = true, .cut = 13824 } }) |c| {
        o.experts = if (c.plan) 384 else 8;
        o.plan = c.plan;
        const counted = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "1");
        defer counted.restore();
        const in = try Input.of(source, c.rows);
        defer in.deinit();
        const scatters = splitScatters(o, c.cut) + splitScatters(o, c.rows - c.cut);
        o.combine_epi = false;
        var off: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, scatters, &off);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, off);
        o.combine_epi = true;
        const calls = dsv41.combine_epi_calls;
        var on: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{c.rows}, scatters, &on);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, on);
        try std.testing.expect(dsv41.combine_epi_calls > calls);
        var label: [112]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "combine epi, {d} rows in halves {d} + {d}, {d} calls", .{ c.rows, c.cut, c.rows - c.cut, dsv41.combine_epi_calls - calls }), want, got));
        try expectSameF32s(off, on);
    }
}

test "dsv41 digest: a state's lines repeat, name every layer's ring and the blocks of its caches, and move with the input" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    // 33 spans: layer 2 pools them to 4224 compressed rows and index keys, a whole block and a short one.
    const rows = 8448;
    const in = try Input.of(f, rows);
    defer in.deinit();
    var lines: [3]std.ArrayList(digest.Entry) = @splat(.empty);
    defer for (&lines) |*l| l.deinit(gpa);
    {
        const out = try in.step(gpa, f.m);
        defer for (out) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const st = &f.m.dec_state.?;
        try dsv41.digestState(gpa, f.m, st, 0, rows, &lines[0]);
        try dsv41.digestState(gpa, f.m, st, 0, rows, &lines[1]);
        try std.testing.expectEqualSlices(digest.Entry, lines[0].items, lines[1].items);
        // One ring line a layer, and each cache of layer 2 in blocks that cover its rows in order.
        var rings: usize = 0;
        for ([_]digest.Kind{ .comp, .keys }, [_]?dsv41.Rows{ st.layers[o.lo].comp, st.layers[o.lo].idx_k }) |kind, cache| {
            const used = (cache orelse return error.TestUnexpectedResult).used;
            try std.testing.expectEqual(rows / 2, used);
            var at: usize = 0;
            var blocks: usize = 0;
            for (lines[0].items) |e| if (e.kind == kind and e.layer == o.lo) {
                try std.testing.expectEqual(at, e.a);
                try std.testing.expect(e.b - e.a <= digest.block_rows);
                at = e.b;
                blocks += 1;
            };
            try std.testing.expectEqual(used, at);
            try std.testing.expectEqual(2, blocks);
        }
        for (lines[0].items) |e| rings += @intFromBool(e.kind == .ring);
        try std.testing.expectEqual(st.layers.len, rings);
    }
    // Another input moves the lines of the layers that ran, and leaves the ring of a layer that did not.
    const neg = try in.negated();
    defer neg.deinit();
    const out = try neg.step(gpa, f.m);
    defer for (out) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try dsv41.digestState(gpa, f.m, &f.m.dec_state.?, 0, rows, &lines[2]);
    try std.testing.expectEqual(lines[0].items.len, lines[2].items.len);
    for (lines[0].items, lines[2].items) |a, b| {
        try std.testing.expectEqual(a.kind, b.kind);
        try std.testing.expectEqual(a.layer, b.layer);
        if (a.layer == o.lo) try std.testing.expect(a.hash != b.hash);
        if (a.layer < o.lo) try std.testing.expectEqual(a.hash, b.hash);
    }
}

/// The scatters two ranks issue for the steps that end at `ends`, each on the cut rank 0's plan gives it (no cut: a
/// plain split). A step whose last span is `region_rows` rows or fewer runs unsplit and issues none.
fn planScatters(gpa: std.mem.Allocator, o: Opts, ends: []const usize) !usize {
    var rank0 = o;
    rank0.tp = .{ .rank = 0, .size = 2 };
    const fx = try Fixture.init(gpa, rank0);
    defer fx.deinit();
    var n: usize = 0;
    var at: usize = 0;
    for (ends) |end| {
        const rows = end - at;
        at = end;
        if (rows % dsv41.SPAN != 0 and rows % dsv41.SPAN <= dsv41.region_rows) continue;
        n += if (dsv41.promptHalfCut(fx.m, rows, dsv41.SPAN)) |cut| splitScatters(o, cut) + splitScatters(o, rows - cut) else splitScatters(o, rows);
    }
    return n;
}

const RideArm = struct { ends: []const usize, ride: bool };

/// Runs `rows` rows on two ranks through the plain path over the steps ending at `plain`, then each arm's. An arm under
/// `MLX_SERVE_DSV41_TAIL_RIDE` must give the plain path's stream and caches word for word; one without it prints how
/// many stream words it moves.
fn tailRideArms(gpa: std.mem.Allocator, rows: usize, plain: []const usize, arms: []const RideArm) !void {
    // The test holds three 384-expert banks of two layers. That is 29 GB, and 36 GB while a rank's bank is cut.
    if (@import("../../../sdk/util/system.zig").getTotalMemBytes() < 64 << 30) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    // The release's 384 experts: a short call gives them its own tiles, and the shared expert its quantized kernel.
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 384, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .half_wide = true, .plan = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const counted = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "1");
    defer counted.restore();
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const in = try Input.of(source, rows);
    defer in.deinit();
    var plain_caches: [][]f32 = undefined;
    const want = blk: {
        const sorted = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "0");
        defer sorted.restore();
        break :blk try tpChunked(gpa, .{ .lo = o.lo, .hi = o.hi, .ctx = 0, .experts = o.experts, .experts_fp4 = true }, in, plain, 0, &plain_caches);
    };
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, plain_caches);
    for (arms) |arm| {
        o.tail_ride = arm.ride;
        var caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, arm.ends, try planScatters(gpa, o, arm.ends), &caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        var label: [112]u8 = undefined;
        const same = try sameStream(gpa, try std.fmt.bufPrint(&label, "tail ride {}, {d} rows in {d} steps, against the plain 8192-row chunks", .{ arm.ride, rows, arm.ends.len }), want, got);
        if (arm.ride) {
            try std.testing.expect(same);
            try expectSameF32s(plain_caches, caches);
        }
    }
}

test "dsv41 tail ride: 8192 * 2 + 50 rows as a wide step whose tail rides its expert call give two ranks the plain path's stream and caches at 8192-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Two 8192-row chunks and a 50-row tail. At 8192-row chunks the engine merges the tail into
    // the second chunk, which leads with 4096 rows, so the steps are 8192, 4096 and 4146 rows and the tail's experts
    // run inside the 4146-row call.
    const rows = 16434;
    const led = [_]usize{ 8192, 12288, rows };
    // The levers over the same led steps, then the rows as one 16434-row step and as an 8192-row lead and an
    // 8242-row step: a 32768- and a 16384-row chunk's layouts. Without the switch a wide step's last 50 rows take an
    // expert call of their own. With it they ride the wide call.
    try tailRideArms(std.testing.allocator, rows, &led, &.{
        .{ .ends = &led, .ride = false },
        .{ .ends = &.{rows}, .ride = false },
        .{ .ends = &.{rows}, .ride = true },
        .{ .ends = &.{ 8192, rows }, .ride = false },
        .{ .ends = &.{ 8192, rows }, .ride = true },
    });
}

test "dsv41 tail ride: a tail the driver runs alone and an unsplit step's short last group give two ranks the plain path's stream and caches at 8192-row chunks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // 8192 * 2 + 1030 rows. The 8192-row chunks run the 1030 rows as a chunk of their own, whose router is MLX's
    // split-K kernel. A wider chunk leads with 8704 rows and runs the other 8710 unsplit (their last span is 6
    // rows), in groups of 8192 and 518 rows: the first 512 rows of the tail take a wide group's router. With the
    // switch the driver stops the chunk at 16384 rows (`wide_tail.alone`), so the steps are 16384 and 1030 rows.
    const alone = 16384 + 1030;
    try tailRideArms(std.testing.allocator, alone, &.{ 8192, 16384, alone }, &.{
        .{ .ends = &.{ dsv41.leadRows(alone, false), alone }, .ride = false },
        .{ .ends = &.{ 16384, alone }, .ride = true },
    });
    // 8192 * 2 + 2054 rows. The tail is past the rows a short chunk has, so it stays in the wider chunk, which
    // leads with 9216 rows and runs the other 9222 unsplit. Without the switch their last group is 1030 rows with a
    // split-K router of its own, where the 8192-row chunks route those rows in the 2054-row tail chunk. With it the
    // 9222 rows run as groups of 4864 and 4358.
    const led = 16384 + 2054;
    try tailRideArms(std.testing.allocator, led, &.{ 8192, 16384, led }, &.{
        .{ .ends = &.{ dsv41.leadRows(led, false), led }, .ride = false },
        .{ .ends = &.{ dsv41.leadRows(led, false), led }, .ride = true },
    });
}

test "dsv41 half wide: wide halves hand CED its rows and the replayed rows, keeping two ranks' caches and replay" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_ced = true, .tail_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.initCedPair(gpa, o);
    defer source.deinit();
    // An encoder-only 32768-row chunk: with the switch off it has no halves and its stream crosses.
    {
        const in = try Input.of(source, 32768);
        defer in.deinit();
        o.half_wide = false;
        var stream_gathers: usize = 0;
        const want = try tpEncode(gpa, o, in, &stream_gathers);
        defer freeF32s(gpa, want);
        o.half_wide = true;
        var ced_gathers: usize = 0;
        const got = try tpEncode(gpa, o, in, &ced_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[half-wide] encode 32768 rows: {d} gathers against {d}\n", .{ ced_gathers, stream_gathers });
        try expectSameF32s(want, got);
    }
    // A replaying 32768-row chunk, then the 44k prompt's shape at 32768-row chunks: 32768 rows, then its last 11350
    // rows on the plan's cut, which are a narrow chunk either way.
    const Case = struct { ends: []const usize, plan: bool };
    for ([_]Case{ .{ .ends = &.{32768}, .plan = false }, .{ .ends = &.{ 32768, 32768 + 11350 }, .plan = true } }) |c| {
        o.plan = c.plan;
        const in = try Input.of(source, c.ends[c.ends.len - 1]);
        defer in.deinit();
        o.half_wide = false;
        var stream_gathers: usize = 0;
        const want = try tpReplay(gpa, o, in, c.ends, &stream_gathers);
        defer freeF32s(gpa, want);
        o.half_wide = true;
        var wide_gathers: usize = 0;
        const got = try tpReplay(gpa, o, in, c.ends, &wide_gathers);
        defer freeF32s(gpa, got);
        std.debug.print("[half-wide] chunks ending {any}: {d} gathers against {d}\n", .{ c.ends, wide_gathers, stream_gathers });
        try expectSameF32s(want, got);
    }
}

/// Two ranks' prompt over `in` in chunks ending at `ends`, the last replaying its tail (`dsv41.workerReplayForTest`):
/// rank 0's replayed stream, then its caches and replayed mix (`cachesOf`; caller frees with `freeF32s`). `gathers`:
/// the all-gathers a rank issued. Both ranks must issue the same collectives and end on the same rows and caches.
fn tpReplay(gpa: std.mem.Allocator, base: Opts, in: Input, ends: []const usize, gathers: *usize) ![][]f32 {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.initCedPair(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var outs: [2][2]A = @splat(.{ none, none });
    defer for (&outs) |*pair| freePair(pair);
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (ranks, &outs, 0..) |r, *out, i| {
            Group.begin(i);
            freePair(out);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, in.x, r.m.act, mlx.gpuStream()));
            out.* = try dsv41.workerReplayForTest(r.m, gpa, x, in.pre, ends);
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    try expectSameCaches(ranks[0].m, ranks[1].m);
    for (outs[0], outs[1]) |a, b| try expectSameArray(a, b);
    gathers.* = 0;
    for (Group.calls[0].items) |c| gathers.* += @intFromBool(c.kind == .gather);
    const stream = try dsv41.hostF32(outs[0][0]);
    errdefer gpa.free(stream);
    const caches = try cachesOf(gpa, ranks[0].m.dec_state.?.layers, outs[0][1]);
    defer gpa.free(caches);
    const all = try gpa.alloc([]f32, caches.len + 1);
    all[0] = stream;
    @memcpy(all[1..], caches);
    return all;
}

fn freePair(pair: *[2]A) void {
    for (pair) |*a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = none;
    };
}

/// Two ranks' caches after `in` runs as one encode pass (`dsv41.workerEncodeForTest`), rank 0's (caller frees with
/// `freeF32s`). `gathers`: the all-gathers a rank issued. Both ranks must issue the same collectives and end on the
/// same caches.
fn tpEncode(gpa: std.mem.Allocator, base: Opts, in: Input, gathers: *usize) ![][]f32 {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.initCedPair(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (ranks, 0..) |r, i| {
            Group.begin(i);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, in.x, r.m.act, mlx.gpuStream()));
            try dsv41.workerEncodeForTest(r.m, gpa, x, in.pre);
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    try expectSameCaches(ranks[0].m, ranks[1].m);
    gathers.* = 0;
    for (Group.calls[0].items) |c| gathers.* += @intFromBool(c.kind == .gather);
    return cachesOf(gpa, ranks[0].m.dec_state.?.layers, none);
}

/// The index of the first scatter in `calls` over `rows` rows.
fn firstScatter(calls: []const Group.Call, rows: usize) ?usize {
    for (calls, 0..) |c, i| if (c.kind == .scatter and c.shape[0] == rows) return i;
    return null;
}

/// `a` and `b` hold the same collectives, whatever their order.
fn expectSameCallSet(gpa: std.mem.Allocator, a: []const Group.Call, b: []const Group.Call) !void {
    const Order = struct {
        fn less(_: void, x: Group.Call, y: Group.Call) bool {
            if (x.kind != y.kind) return @intFromEnum(x.kind) < @intFromEnum(y.kind);
            if (x.dtype != y.dtype) return @intFromEnum(x.dtype) < @intFromEnum(y.dtype);
            if (x.ndim != y.ndim) return x.ndim < y.ndim;
            return std.mem.order(c_int, &x.shape, &y.shape) == .lt;
        }
    };
    const x = try gpa.dupe(Group.Call, a);
    defer gpa.free(x);
    const y = try gpa.dupe(Group.Call, b);
    defer gpa.free(y);
    std.mem.sort(Group.Call, x, {}, Order.less);
    std.mem.sort(Group.Call, y, {}, Order.less);
    try std.testing.expectEqualDeep(x, y);
}

test "dsv41 chunk plan: a prompt on the plan's chunks and cuts gives two ranks the stream and caches of today's" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // The 44k prompt's first chunk and its last, at their rows. Today the first runs as 8192 rows then 8192 (nothing
    // read its Engram rows ahead) and the last is cut in the middle, 5632 + 5719. The plan with those Engram rows in
    // the page cache runs the first chunk whole, its halves 8192 + 8192, and cuts the last at 7424 + 3927.
    const first = 16384;
    const last = 11351;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, first + last);
    defer in.deinit();
    const halves = struct {
        fn scatters(opts: Opts, rows: usize, cut: usize) usize {
            return splitScatters(opts, cut) + splitScatters(opts, rows - cut);
        }
    }.scatters;
    o.plan = true;
    var caches: [][]f32 = undefined;
    const got = try tpChunked(gpa, o, in, &.{ first, first + last }, halves(o, first, first / 2) + halves(o, last, 7424), &caches);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, caches);
    o.plan = false;
    for ([_]bool{ true, false }) |use_halves| {
        o.seq_halves = use_halves;
        const scatters = if (use_halves) 2 * halves(o, first / 2, first / 4) + halves(o, last, 5632) else 2 * splitScatters(o, first / 2) + splitScatters(o, last);
        var baseline: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{ first / 2, first, first + last }, scatters, &baseline);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, baseline);
        try std.testing.expect(try sameStream(gpa, if (use_halves) "original middle cuts" else "plain split", want, got));
        try expectSameF32s(baseline, caches);
    }
}

test "dsv41 chunk plan: tail halves match the plain split's stream, mix and caches on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true, .moe_rows = 8192 };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    for ([_]usize{ 10718, 11351, 8960, 6656, 6417 }, [_]usize{ 6656, 7424, 4096, 3328, 3328 }) |rows, cut| {
        // The 2526-row expert call must exercise the release bank's smaller row tile.
        o.experts = if (rows == 10718) 384 else 8;
        o.out_run = if (rows == 8960) 4 else 1;
        o.seq_sum_run = if (o.out_run == 1) 2 else 0;
        const in = try Input.of(source, rows);
        defer in.deinit();
        o.seq_halves = false;
        o.plan = false;
        var plain: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &plain);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, plain);
        o.seq_halves = true;
        o.plan = true;
        var halves: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), &halves);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, halves);
        var label: [64]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "{d} tail rows cut at {d}", .{ rows, cut }), want, got));
        try expectSameF32s(plain, halves);
    }
}

test "dsv41 seq collectives: packed gathers and the attention sum in pieces keep the split's stream and caches, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Two whole spans over an index layer, then a short odd last span over a pooling layer.
    try expectSeqArms(2 * dsv41.SPAN, 20);
    try expectSeqArms(dsv41.SPAN + 33, 2);
}

test "dsv41 seq collectives: seven spans, where a piece of the sum lacks rank 1's rows, keep the split's stream and caches" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Rank 0 holds four spans and rank 1 three, the last one short.
    try expectSeqArms(6 * dsv41.SPAN + 33, 20);
}

/// Two ranks' stream and caches over `rows` rows of layers [lo, lo + 2) with the sequence split's packed gathers, its
/// attention sum in pieces, and both, against the split with neither. Each arm must issue the collectives it is
/// meant to, the same on both ranks.
fn expectSeqArms(rows: usize, lo: usize) !void {
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = lo, .hi = lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true };
    const layers = o.hi - o.lo;
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, rows);
    defer in.deinit();
    // The gathers of the compressor's and the indexer's rows, one each a layer that has them; packed, one such a layer.
    var sources: usize = 0;
    var source_layers: usize = 0;
    for (o.lo..o.hi) |li| {
        const comp: usize = @intFromBool(f.layer(li).comp != null);
        const idx: usize = @intFromBool(f.layer(li).idx != null);
        sources += comp + idx;
        source_layers += @intFromBool(comp + idx > 0);
    }
    // The split with neither: two latent/window and three router gathers a layer, the source rows, the pass's last
    // stream and mix, and the index picks' gathers, which are counted here.
    var plain_gathers: usize = 0;
    var plain_caches: [][]f32 = undefined;
    const plain = try tpStreamSeen(gpa, o, in, 2, 8 * layers + 8, &plain_caches, &plain_gathers);
    defer freeF32s(gpa, plain_caches);
    defer gpa.free(plain);
    try std.testing.expect(plain_gathers >= 5 * layers + sources + 2);
    const picks = plain_gathers - (5 * layers + sources + 2);
    // The pieced arms also with one `wo_b` a full piece (`Dsv41Model.out_piece`): a piece that lacks rank 1's rows, or
    // holds its short span, then sits beside full ones.
    const Arm = struct { pack: bool, sum_run: usize, piece: bool = false };
    for ([_]Arm{ .{ .pack = true, .sum_run = 0 }, .{ .pack = false, .sum_run = 1 }, .{ .pack = true, .sum_run = 1 }, .{ .pack = true, .sum_run = 3 }, .{ .pack = true, .sum_run = 1, .piece = true }, .{ .pack = true, .sum_run = 3, .piece = true } }) |arm| {
        o.seq_pack = arm.pack;
        o.seq_sum_run = arm.sum_run;
        o.out_piece = arm.piece;
        // Packed: the latent and window rows cross as one gather a layer, the MoE input as one, the router's ids and
        // weights as one, a layer's source rows as one.
        const gathers = if (arm.pack) 3 * layers + source_layers + 2 + picks else plain_gathers;
        var caches: [][]f32 = undefined;
        const got = try tpStreamWithCaches(gpa, o, in, 2, gathers, &caches);
        defer freeF32s(gpa, caches);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain), std.mem.sliceAsBytes(got));
        try expectSameF32s(plain_caches, caches);
    }
}

test "dsv41 idx split: tensor ranks that score an index span in parts and gather the picks reach the stream of ranks that each score it whole, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layer 20 is an index source and layer 21 reads its picks.
    const base: Opts = .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true };
    var whole_spans = base;
    whole_spans.idx_split = false;
    const src = try Fixture.init(gpa, base);
    defer src.deinit();
    // From position 0 the first span sees fewer groups than it keeps picks and is scored whole; each later whole span is
    // scored in parts, one gather for the layer's one group; a short last span is scored whole.
    for ([_]usize{ 2, 4 }) |n| for ([_]usize{ 2 * dsv41.SPAN, 4 * dsv41.SPAN + 40 }) |rows| {
        const in = try Input.of(src, rows);
        defer in.deinit();
        const want = try tpStream(gpa, whole_spans, in, n, 0);
        defer gpa.free(want);
        const got = try tpStream(gpa, base, in, n, 1);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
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
            const g = try tpStream(gpa, o, in, 2, 0);
            defer gpa.free(g);
            if (seed == 1 and rows <= dsv41.tpMoeRowsWanted()) {
                // The kernels ran where the group's cap takes the rows (all of them with NAX, 8 without): the ranks on
                // the chain alone land elsewhere.
                const g_chain = try tpStream(gpa, base, in, 2, 0);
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
        try expectSameArray(a, b);
        try expectSameArray(a, c);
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

    /// The same shapes with every stream word negated (caller frees).
    fn negated(in: Input) !Input {
        var x = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_negative(&x, in.x, mlx.gpuStream()));
        var pre = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&pre, in.pre));
        return .{ .x = x, .pre = pre };
    }

    /// One step of `m` over these rows, the stream in `m`'s activation dtype (caller frees both).
    fn step(in: Input, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model) ![2]A {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, in.x, m.act, mlx.gpuStream()));
        return dsv41.workerStep(m, gpa, x, in.pre, 0, false, false);
    }

    /// The same stream and mix as `step`, evaluated at the given chunk boundaries.
    fn steps(in: Input, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, ends: []const usize) ![2]A {
        std.debug.assert(ends[ends.len - 1] == mlx.getShape(in.x)[0]);
        if (ends.len == 1) return in.step(gpa, m);
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const parts = try gpa.alloc(A, 2 * ends.len);
        defer gpa.free(parts);
        const streams = parts[0..ends.len];
        const mixes = parts[ends.len..];
        var lo: usize = 0;
        for (ends, streams, mixes) |hi, *stream, *mix| {
            const x = try sc.astype(try sc.slice(in.x, 0, lo, hi), m.act);
            const out = try dsv41.workerStep(m, gpa, x, try sc.slice(in.pre, 0, lo, hi), lo, false, false);
            stream.* = sc.keep(out[0]) catch |err| {
                _ = mlx.mlx_array_free(out[1]);
                return err;
            };
            mix.* = try sc.keep(out[1]);
            lo = hi;
        }
        const x = try sc.concat(streams, 0);
        const pre = try sc.concat(mixes, 0);
        try dsv41.evalAll(&.{ x, pre });
        return .{ sc.out(x), sc.out(pre) };
    }
};

/// `fx`'s stream after its layers over `in`, from position 0 (caller frees).
fn streamOf(gpa: std.mem.Allocator, fx: *Fixture, in: Input) ![]f32 {
    const out = try in.step(gpa, fx.m);
    defer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    return dsv41.hostF32(out[0]);
}

/// The stream `n` tensor ranks built from `base` reach over `in`, each on its 1/n of the heads and experts (caller
/// frees), their sums met by `Group`'s fixed point. `gathers`: the all-gathers a rank issues (an index layer's picks
/// made in parts, one gather an index group).
fn tpStream(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize) ![]f32 {
    return tpStreamWithCaches(gpa, base, in, n, gathers, null);
}

fn tpStreamWithCaches(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize, caches: ?*[][]f32) ![]f32 {
    return tpStreamSeen(gpa, base, in, n, gathers, caches, null);
}

/// `tpStreamWithCaches`; with `seen`, the gathers are counted into it and `gathers` only bounds them (the passes it
/// takes to settle them all).
fn tpStreamSeen(gpa: std.mem.Allocator, base: Opts, in: Input, n: usize, gathers: usize, caches: ?*[][]f32, seen: ?*usize) ![]f32 {
    var ranks: [Group.max]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (ranks[0..n], 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = @intCast(n) };
        r.* = try Fixture.init(gpa, o);
        made += 1;
    }
    Group.join(n);
    defer Group.leave();
    var got: [Group.max][]f32 = @splat(&.{});
    defer for (got) |g| gpa.free(g);
    // A pass fixes at least one more collective; the last pass changes none. A wide chunk sums each span's attention, a
    // whole run of spans' once (out_run.zig).
    const rows: usize = @intCast(mlx.getShape(in.x)[0]);
    // A split layer scatters its attention sum once, or once a piece (`Dsv41Model.seq_sum_run`), and its MoE sum once.
    const cut = if (base.seq_halves and base.lo < (ranks[0].m.ced_split orelse 0)) seq_split.halfCut(rows, dsv41.SPAN, base.out_run) else null;
    var scatters: usize = 0;
    for ([_]usize{ cut orelse rows, if (cut) |a| rows - a else 0 }) |width| {
        if (!base.seq_split or width == 0) continue;
        scatters += splitScatters(base, width);
    }
    const sums = if (base.seq_split) 0 else (out_run.sums(ranks[0].m.out_run, dsv41.SPAN, rows) + 1) * (base.hi - base.lo);
    var mix: A = none;
    defer if (mix.ctx != null) {
        _ = mlx.mlx_array_free(mix);
    };
    const passes = sums + scatters + gathers + 2;
    for (0..passes) |pass| for (0..n) |r| {
        Group.begin(r);
        const out = try in.step(gpa, ranks[r].m);
        defer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (pass + 1 != passes) continue;
        if (caches != null) {
            if (r == 0) {
                mix = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&mix, out[1]));
            } else try expectSameArray(mix, out[1]);
        }
        got[r] = try dsv41.hostF32(out[0]);
    };
    for (0..n) |r| {
        var gathered: usize = 0;
        for (Group.calls[r].items) |c| gathered += @intFromBool(c.kind == .gather);
        if (seen) |s| {
            try std.testing.expect(gathered <= gathers);
            s.* = gathered;
        } else try std.testing.expectEqual(gathers, gathered);
        try std.testing.expectEqual(sums + scatters + gathered, Group.parts[r].items.len);
        var scattered: usize = 0;
        for (Group.calls[r].items) |c| scattered += @intFromBool(c.kind == .scatter);
        try std.testing.expectEqual(scatters, scattered);
        if (cut != null and !base.seq_pack and base.seq_sum_run == 0) {
            // B projects and A routes between the attention scatters. A projects again before B's MoE scatter.
            var pos: [4]usize = undefined;
            var count: usize = 0;
            for (Group.calls[r].items, 0..) |call, i| if (call.kind == .scatter) {
                pos[count] = i;
                count += 1;
                if (count == pos.len) break;
            };
            try std.testing.expectEqual(pos.len, count);
            try std.testing.expect(pos[1] - pos[0] > 5);
            try std.testing.expect(pos[3] - pos[2] > 4);
        }
    }
    try Group.expectSettled();
    for (1..n) |r| {
        try std.testing.expectEqualSlices(f32, got[0], got[r]);
        // The ranks' caches come off the same summed stream through whole KV weights: rank 0's snapshot is every worker's.
        try expectSameCaches(ranks[0].m, ranks[r].m);
    }
    if (caches) |dst| dst.* = try cachesOf(gpa, ranks[0].m.dec_state.?.layers[base.lo..base.hi], mix);
    const out = got[0];
    got[0] = &.{};
    return out;
}

fn expectSameArray(a: A, b: A) !void {
    try std.testing.expectEqual(a.ctx == null, b.ctx == null);
    if (a.ctx != null) try std.testing.expect(try sameWords(a, b));
}

fn expectSameCaches(a: *const dsv41.Dsv41Model, b: *const dsv41.Dsv41Model) !void {
    for (a.dec_state.?.layers, b.dec_state.?.layers) |x, y| {
        try expectSameArray(x.win.buf, y.win.buf);
        for ([_]?dsv41.Rows{ x.comp, x.idx_k }, [_]?dsv41.Rows{ y.comp, y.idx_k }) |left, right| {
            try std.testing.expectEqual(left != null, right != null);
            if (left) |c| {
                try std.testing.expectEqual(c.used, right.?.used);
                try expectSameArray(c.buf, right.?.buf);
            }
        }
        try expectSameArray(x.pend_kv, y.pend_kv);
        try expectSameArray(x.pend_gate, y.pend_gate);
    }
}

/// The cache words by layer, followed by the final mix when requested (caller frees with `freeF32s`).
fn cachesOf(gpa: std.mem.Allocator, layers: []const dsv41.LState, mix: A) ![][]f32 {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var out: std.ArrayList([]f32) = .empty;
    errdefer {
        for (out.items) |x| gpa.free(x);
        out.deinit(gpa);
    }
    for (layers) |ls| {
        try out.append(gpa, try dsv41.hostF32(ls.win.buf));
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }) |rows| if (rows) |c| {
            if (c.used > 0) try out.append(gpa, try dsv41.hostF32(try sc.slice(c.buf, 0, 0, c.used)));
        };
        if (ls.pend_kv.ctx != null) try out.append(gpa, try dsv41.hostF32(ls.pend_kv));
        if (ls.pend_gate.ctx != null) try out.append(gpa, try dsv41.hostF32(ls.pend_gate));
    }
    if (mix.ctx != null) try out.append(gpa, try dsv41.hostF32(mix));
    return out.toOwnedSlice(gpa);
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

/// `sameWords` of two streams, with one line under `label`: the words that differ and their widest gap in bf16 steps.
fn sameStream(gpa: std.mem.Allocator, label: []const u8, want: A, got: A) !bool {
    const words = mlx.mlx_array_size(want);
    if (try sameWords(want, got)) {
        std.debug.print("[wide-chunk] {s}: 0 of {d} stream words moved\n", .{ label, words });
        return true;
    }
    if (words != mlx.mlx_array_size(got)) return false;
    const u = try dsv41.hostF32(want);
    defer gpa.free(u);
    const v = try dsv41.hostF32(got);
    defer gpa.free(v);
    var moved: usize = 0;
    var worst: u32 = 0;
    for (u, v) |x, y| {
        const d = out_run.bf16Ulps(x, y);
        moved += @intFromBool(d != 0);
        worst = @max(worst, d);
    }
    std.debug.print("[wide-chunk] {s}: {d} of {d} stream words moved, at most {d} bf16 steps\n", .{ label, moved, words, worst });
    return false;
}

/// The scatters a rank issues for a split chunk of `rows` rows: one a piece of each layer's attention sum and one for
/// its MoE, however many calls the MoE takes.
fn splitScatters(o: Opts, rows: usize) usize {
    const pieces = if (o.seq_sum_run > 0) seq_split.Pieces.init(rows, dsv41.SPAN, seq_split.Rows.init(rows, dsv41.SPAN, 0).width, o.seq_sum_run).count() else 1;
    return (pieces + 1) * (o.hi - o.lo);
}

/// Two ranks' stream over `in`, run as the chunks that end at `ends` (`Input.steps`), and rank 0's caches after them
/// (`cachesOf`); the caller frees both. `Group`'s fixed point meets the ranks' collectives. Both ranks must issue
/// the same ones, `scatters` of them scatters (the chunks that run split), and end on the same stream and caches.
fn tpChunked(gpa: std.mem.Allocator, base: Opts, in: anytype, ends: []const usize, scatters: usize, caches: *[][]f32) !A {
    return tpChunkedCalls(gpa, base, in, ends, scatters, caches, null);
}

/// `tpChunked`; with `calls`, rank 0's collectives in the order it issued them are added there.
fn tpChunkedCalls(gpa: std.mem.Allocator, base: Opts, in: anytype, ends: []const usize, scatters: usize, caches: *[][]f32, calls: ?*std.ArrayList(Group.Call)) !A {
    var ranks: [2]*Fixture = undefined;
    var made: usize = 0;
    defer for (ranks[0..made]) |r| r.deinit();
    for (&ranks, 0..) |*r, i| {
        var o = base;
        o.tp = .{ .rank = @intCast(i), .size = 2 };
        r.* = try Fixture.init(gpa, o);
        made += 1;
    }
    Group.join(2);
    defer Group.leave();
    var got: [2][2]A = @splat(.{ none, none });
    defer for (got) |outputs| {
        for (outputs) |x| _ = mlx.mlx_array_free(x);
    };
    // Each pass fixes at least one more collective. Stop once both ranks' inputs are stable.
    var passes: usize = 1;
    var pass: usize = 0;
    while (pass < passes) : (pass += 1) {
        for (0..2) |r| {
            Group.begin(r);
            const out = try in.steps(gpa, ranks[r].m, ends);
            for (got[r]) |x| _ = mlx.mlx_array_free(x);
            got[r] = out;
        }
        if (pass == 0) passes = Group.parts[0].items.len + 2 else if (try Group.settled()) break;
    }
    try Group.expectSettled();
    var scattered: usize = 0;
    for (Group.calls[0].items) |c| scattered += @intFromBool(c.kind == .scatter);
    try std.testing.expectEqual(scatters, scattered);
    for (got[0], got[1]) |a, b| try std.testing.expect(try sameWords(a, b));
    try expectSameCaches(ranks[0].m, ranks[1].m);
    if (calls) |c| try c.appendSlice(gpa, Group.calls[0].items);
    caches.* = try cachesOf(gpa, ranks[0].m.dec_state.?.layers[base.lo..base.hi], got[0][1]);
    const out = got[0][0];
    got[0][0] = none;
    return out;
}

fn csortStream(gpa: std.mem.Allocator, o: Opts, in: Input, rows: usize, pair: bool, caches: *[][]f32) !A {
    if (pair) {
        const cut = seq_split.halfCut(rows, dsv41.SPAN, o.out_run).?;
        return tpChunked(gpa, o, in, &.{rows}, splitScatters(o, cut) + splitScatters(o, rows - cut), caches);
    }
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const out = try in.step(gpa, f.m);
    errdefer _ = mlx.mlx_array_free(out[0]);
    defer _ = mlx.mlx_array_free(out[1]);
    caches.* = try cachesOf(gpa, f.m.dec_state.?.layers[o.lo..o.hi], out[1]);
    return out[0];
}

test "dsv41 HC tiles keep a prompt layer stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const off = env.override(.MLX_SERVE_DSV41_HC_T, "off");
    defer off.restore();
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    const in = try Input.of(base, 2051);
    defer in.deinit();
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };

    const tiles = @import("../prompt/hc_tiles.zig");
    const saved = tiles.engaged;
    defer tiles.engaged = saved;
    for ([_][:0]const u8{ "r4", "r8" }) |variant| {
        tiles.engaged = .initFill(.{});
        const on = env.override(.MLX_SERVE_DSV41_HC_T, variant);
        defer on.restore();
        const trial = try Fixture.init(gpa, opts);
        defer trial.deinit();
        const got = try in.step(gpa, trial.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try std.testing.expectEqualStrings(variant, @tagName(trial.m.hc_t));
        const stages = tiles.engaged.get(trial.m.hc_t);
        try std.testing.expect(stages.mix and stages.norm);
        for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(base.m, trial.m);
    }
}

test "dsv41 dense variants keep a prompt layer stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .dense_keep = true };
    const off = env.override(.MLX_SERVE_DSV41_DENSE_T, "off");
    defer off.restore();
    const base = try Fixture.init(gpa, opts);
    defer base.deinit();
    const in = try Input.of(base, 2048);
    defer in.deinit();
    const want = try in.step(gpa, base.m);
    defer for (want) |v| {
        _ = mlx.mlx_array_free(v);
    };

    const dense = @import("../prompt/dense_tiles.zig");
    const saved = ggemm.engaged;
    defer ggemm.engaged = saved;
    for ([_]dense.Variant{ .woa4, .route32 }) |variant| {
        ggemm.engaged = .empty;
        const on = env.override(.MLX_SERVE_DSV41_DENSE_T, @tagName(variant));
        defer on.restore();
        const trial = try Fixture.init(gpa, opts);
        defer trial.deinit();
        const got = try in.step(gpa, trial.m);
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try std.testing.expect(ggemm.engaged.contains(variant));
        for (want, got) |w, v| try std.testing.expect(try sameWords(w, v));
        try expectSameCaches(base.m, trial.m);
    }
}

test "dsv41 dense tiles keep both ranks' prompt stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const dense = @import("../prompt/dense_tiles.zig");
    const gpa = std.testing.allocator;
    const rows = 4091;
    const opts: Opts = .{ .lo = 2, .hi = 3, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true };
    const off = env.override(.MLX_SERVE_DSV41_DENSE_T, "off");
    defer off.restore();
    const in = blk: {
        const f = try Fixture.init(gpa, opts);
        defer f.deinit();
        break :blk try Input.of(f, rows);
    };
    defer in.deinit();
    const saved = ggemm.engaged;
    defer ggemm.engaged = saved;
    ggemm.engaged = .empty;
    const scatters = splitScatters(opts, rows);
    var reference: [][]f32 = undefined;
    const want = try tpChunked(gpa, opts, in, &.{rows}, scatters, &reference);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, reference);
    try std.testing.expectEqual(0, ggemm.engaged.count());
    const variants = std.enums.values(dense.Variant);
    for (0..variants.len + 1) |i| {
        const list = if (i < variants.len) @tagName(variants[i]) else "woa4,qkv3,wqb3,wob5,shg2,shd2,route64";
        ggemm.engaged = .empty;
        const on = env.override(.MLX_SERVE_DSV41_DENSE_T, list);
        defer on.restore();
        var caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, opts, in, &.{rows}, scatters, &caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, caches);
        for (dense.parse(list).values) |variant| if (variant) |v| try std.testing.expect(ggemm.engaged.contains(v));
        try std.testing.expectEqual(if (i < variants.len) @as(usize, 1) else std.enums.values(dense.Op).len, ggemm.engaged.count());
        try std.testing.expect(try sameStream(gpa, list, want, got));
        try expectSameF32s(reference, caches);
    }
}

test "dsv41 MoE counting sort keeps one and two ranks' prompt stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const env = @import("../../../env.zig");
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_sum_run = 2, .moe_rows = 8192 };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    for ([_]usize{ 8192, 16384, 7001 }) |rows| {
        const in = try Input.of(source, rows);
        defer in.deinit();
        for ([_]bool{ false, true }) |pair| {
            const off = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "0");
            defer off.restore();
            var plain: [][]f32 = undefined;
            const want = try csortStream(gpa, o, in, rows, pair, &plain);
            defer _ = mlx.mlx_array_free(want);
            defer freeF32s(gpa, plain);
            const on = env.override(.MLX_SERVE_DSV41_MOE_CSORT, "1");
            defer on.restore();
            var counted: [][]f32 = undefined;
            const got = try csortStream(gpa, o, in, rows, pair, &counted);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, counted);
            try std.testing.expect(try sameWords(want, got));
            try expectSameF32s(plain, counted);
        }
    }
}

test "dsv41 pool hold: a prompt chunk over the buffers another chunk left in MLX's pool keeps one and two ranks' stream, mix and caches word for word" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = true, .seq_hide = true, .seq_sum_run = 2, .moe_rows = 8192, .out_piece = true, .dense_keep = true };
    const source = try Fixture.init(gpa, o);
    defer source.deinit();
    const rows = 16384;
    const in = try Input.of(source, rows);
    defer in.deinit();
    // Its buffers, taken from the pool by the chunk after it, hold other values than that chunk writes.
    const other = try in.negated();
    defer other.deinit();
    for ([_]bool{ false, true }) |pair| {
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        _ = mlx.mlx_clear_cache();
        var cleared: [][]f32 = undefined;
        const want = try csortStream(gpa, o, in, rows, pair, &cleared);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, cleared);
        var left: [][]f32 = undefined;
        _ = mlx.mlx_array_free(try csortStream(gpa, o, other, rows, pair, &left));
        freeF32s(gpa, left);
        var held: [][]f32 = undefined;
        const got = try csortStream(gpa, o, in, rows, pair, &held);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, held);
        try std.testing.expect(try sameWords(want, got));
        try expectSameF32s(cleared, held);
    }
}

test "dsv41 wide chunk: a split chunk of two MoE calls gives two ranks the stream and caches of the two chunks it replaces, bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Fourteen spans a MoE call: a rank's half of one call's chunk, 1792 rows, still runs MLX's regular GEMM, as a
    // rank's 4096 rows of an 8192-row chunk do. The row-wise stages then run the same kernels at both chunk widths.
    const call = 14 * dsv41.SPAN;
    // Layer 2 pools pairs and indexes them, as a prompt's wide layers do; its later spans' picks are made in parts.
    var o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = call };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, 2 * call);
    defer in.deinit();
    var two_caches: [][]f32 = undefined;
    const two = try tpChunked(gpa, o, in, &.{ call, 2 * call }, 2 * splitScatters(o, call), &two_caches);
    defer _ = mlx.mlx_array_free(two);
    defer freeF32s(gpa, two_caches);
    var wide_caches: [][]f32 = undefined;
    const wide = try tpChunked(gpa, o, in, &.{2 * call}, splitScatters(o, 2 * call), &wide_caches);
    defer _ = mlx.mlx_array_free(wide);
    defer freeF32s(gpa, wide_caches);
    try std.testing.expect(try sameStream(gpa, "one chunk of two MoE calls against two chunks", two, wide));
    try expectSameF32s(two_caches, wide_caches);
    // One MoE call over the whole chunk (`DSV41_TEST_MOE_ROWS` past 8192) streams each bank once. Its words are
    // reported here and judged on the pair.
    o.moe_rows = 2 * call;
    var one_caches: [][]f32 = undefined;
    const one = try tpChunked(gpa, o, in, &.{2 * call}, splitScatters(o, 2 * call), &one_caches);
    defer _ = mlx.mlx_array_free(one);
    defer freeF32s(gpa, one_caches);
    _ = try sameStream(gpa, "one chunk of one MoE call against two chunks", two, one);
}

test "dsv41 wide chunk: a split chunk whose last MoE call is short gives the words of the full chunk and the short chunk it replaces" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // A full call, then seven spans and a short eighth: the ranks' halves are uneven. The short chunk it replaces runs
    // unsplit today (a rank's half of it would fall under MLX's regular GEMM), each span's attention summed alone.
    const call = 14 * dsv41.SPAN;
    const rows = call + 7 * dsv41.SPAN + 40;
    const o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .moe_rows = call };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    const in = try Input.of(f, rows);
    defer in.deinit();
    var wide_caches: [][]f32 = undefined;
    const wide = try tpChunked(gpa, o, in, &.{rows}, splitScatters(o, rows), &wide_caches);
    defer _ = mlx.mlx_array_free(wide);
    defer freeF32s(gpa, wide_caches);
    var two_caches: [][]f32 = undefined;
    const two = try tpChunked(gpa, o, in, &.{ call, rows }, splitScatters(o, call), &two_caches);
    defer _ = mlx.mlx_array_free(two);
    defer freeF32s(gpa, two_caches);
    try std.testing.expect(try sameStream(gpa, "one chunk with a short last MoE call against the two chunks", two, wide));
    try expectSameF32s(two_caches, wide_caches);
}

test "dsv41 out piece: one wo_b a full piece of a split layer's sum, and wo_a's rows regrouped as words, keep two ranks' stream and caches bit for bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Fourteen spans: a rank's half still runs MLX's regular GEMM, as in a full chunk. Runs of 2 and 3 give pieces of
    // 1024 and 1536 rows (the dense `wo_b`) and a last piece of 512 (the quantized one). A short fifteenth span leaves
    // the last piece without rank 1's whole spans: it goes span by span. Two spans make one piece of 512 rows; with no
    // pieces only the regroup changes. The last case also keeps the dense weights from the load.
    const wide = 14 * dsv41.SPAN;
    const Case = struct { rows: usize, lo: usize, run: usize, keep: bool = false };
    for ([_]Case{
        .{ .rows = wide, .lo = 2, .run = 2 },
        .{ .rows = wide, .lo = 2, .run = 3 },
        .{ .rows = wide + 40, .lo = 2, .run = 2 },
        .{ .rows = 2 * dsv41.SPAN, .lo = 20, .run = 1 },
        .{ .rows = 2 * dsv41.SPAN, .lo = 20, .run = 0 },
        .{ .rows = wide, .lo = 2, .run = 2, .keep = true },
    }) |c| {
        var o: Opts = .{ .lo = c.lo, .hi = c.lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = c.run };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const in = try Input.of(f, c.rows);
        defer in.deinit();
        var want_caches: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &want_caches);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, want_caches);
        o.out_piece = true;
        o.dense_keep = c.keep;
        var got_caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, &.{c.rows}, splitScatters(o, c.rows), &got_caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, got_caches);
        var label: [96]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "out piece, {d} rows from layer {d}, sum run {d}{s}", .{ c.rows, c.lo, c.run, if (c.keep) ", dense weights kept" else "" }), want, got));
        try expectSameF32s(want_caches, got_caches);
    }
}

test "dsv41 out piece: a piece that holds rank 0's last span alone, beside full pieces, keeps two ranks' stream and caches, in a whole chunk and in halves" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const S = dsv41.SPAN;
    // `halved`: the last chunk runs as two halves; `tpChunked` holds both ranks to that chunk's scatters.
    const Case = struct { ends: []const usize, hi: usize, run: usize, halves: bool, halved: bool };
    for ([_]Case{
        // A 3072-row chunk, then 12 spans and 122 rows at position 3072: rank 0 owns seven spans, and the last piece
        // of two holds its seventh alone. Too short for halves.
        .{ .ends = &.{ 3072, 3072 + 3194 }, .hi = 4, .run = 2, .halves = true, .halved = false },
        // Two halves of 15 spans, a span a piece: rank 0 owns eight of each, and each half's last piece is its eighth.
        .{ .ends = &.{30 * S}, .hi = 4, .run = 1, .halves = true, .halved = true },
        // Two halves of 21 spans, two spans a piece: rank 0 owns eleven, and each half's last piece is its eleventh.
        .{ .ends = &.{42 * S}, .hi = 4, .run = 2, .halves = true, .halved = true },
        // A 16384-row chunk whole: every piece is full.
        .{ .ends = &.{64 * S}, .hi = 3, .run = 2, .halves = false, .halved = false },
    }) |c| {
        var o: Opts = .{ .lo = 2, .hi = c.hi, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_halves = c.halves, .seq_sum_run = c.run, .moe_rows = 8192 };
        const f = try Fixture.init(gpa, o);
        defer f.deinit();
        const total = c.ends[c.ends.len - 1];
        const last = total - if (c.ends.len > 1) c.ends[c.ends.len - 2] else 0;
        const in = try Input.of(f, total);
        defer in.deinit();
        // Only the last chunk runs split: half of an earlier one's rows falls under MLX's regular GEMM.
        const cut = if (c.halved) seq_split.halfCut(last, S, o.out_run).? else last;
        const scatters = splitScatters(o, cut) + if (c.halved) splitScatters(o, last - cut) else 0;
        var want_caches: [][]f32 = undefined;
        const want = try tpChunked(gpa, o, in, c.ends, scatters, &want_caches);
        defer _ = mlx.mlx_array_free(want);
        defer freeF32s(gpa, want_caches);
        o.out_piece = true;
        o.dense_keep = true;
        var got_caches: [][]f32 = undefined;
        const got = try tpChunked(gpa, o, in, c.ends, scatters, &got_caches);
        defer _ = mlx.mlx_array_free(got);
        defer freeF32s(gpa, got_caches);
        var label: [112]u8 = undefined;
        try std.testing.expect(try sameStream(gpa, try std.fmt.bufPrint(&label, "out piece and dense keep, {d} rows ending a {d}-row prompt, sum run {d}, halves {}", .{ last, total, c.run, c.halved }), want, got));
        try expectSameF32s(want_caches, got_caches);
    }
}

test "dsv41 dense keep: the encoder layers' weights dequantized at load give a wide chunk the stream and caches of weights dequantized a chunk" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Layers 2 and 3 are the encoder's; 1024 rows take every dense path: q_kv, wq_b, wo_a, wo_b and the shared expert.
    var o: Opts = .{ .lo = 2, .hi = 4, .experts = 8, .ctx = 0, .experts_fp4 = true };
    const plain = try Fixture.init(gpa, o);
    defer plain.deinit();
    o.dense_keep = true;
    const kept = try Fixture.init(gpa, o);
    defer kept.deinit();
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    for (2..4) |li| {
        const a = plain.layer(li);
        const b = kept.layer(li);
        try std.testing.expect(a.q_kv != null and b.q_kv != null and a.shared_gu != null and b.shared_gu != null);
        const pairs = [_][2]*const dsv41.Lin{ .{ &a.q_kv.?, &b.q_kv.? }, .{ &a.wq_b, &b.wq_b }, .{ &a.wo_a, &b.wo_a }, .{ &a.wo_b, &b.wo_b }, .{ &a.shared_gu.?, &b.shared_gu.? }, .{ &a.shared[2], &b.shared[2] } };
        for (pairs) |p| {
            try std.testing.expect(p[0].kept.ctx == null and p[1].kept.ctx != null);
            // The kept weight is the one `dense` hands back, and holds the words a fresh dequantization makes.
            const held = try p[1].dense(&sc, kept.m.act);
            try std.testing.expectEqual(p[1].kept.ctx, held.ctx);
            try std.testing.expect(try sameWords(try p[0].dense(&sc, plain.m.act), held));
        }
    }
    // A decoder layer keeps nothing.
    o.lo = 20;
    o.hi = 21;
    const dec = try Fixture.init(gpa, o);
    defer dec.deinit();
    try std.testing.expect(dec.layer(20).wq_b.kept.ctx == null);
    const in = try Input.of(plain, dsv41.DENSE_ROWS);
    defer in.deinit();
    const want = try in.step(gpa, plain.m);
    defer for (want) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const got = try in.step(gpa, kept.m);
    defer for (got) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try std.testing.expect(try sameWords(want[0], got[0]));
    try std.testing.expect(try sameWords(want[1], got[1]));
    try expectSameCaches(plain.m, kept.m);
}

fn freeF32s(gpa: std.mem.Allocator, xs: [][]f32) void {
    for (xs) |x| gpa.free(x);
    gpa.free(xs);
}

fn expectSameF32s(a: []const []f32, b: []const []f32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

test "dsv41 seq split: gather of the rank slices restores every summed row" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    Group.join(2);
    defer Group.leave();
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const x = try sc.reshape(try sc.astype(try sc.arange(0, 12), .bfloat16), &.{ 6, 2 });
    const y = try sc.add(x, try sc.astype(try sc.i(32), .bfloat16));
    var got: A = none;
    for (0..3) |_| for ([_]A{ x, y }, 0..) |part, rank| {
        Group.begin(rank);
        const mine = try sc.keep(try Group.scatter(part));
        try std.testing.expectEqualSlices(c_int, &.{ 3, 2 }, mlx.getShape(mine));
        got = try sc.keep(try Group.gather(mine));
    };
    try Group.expectSettled();
    try expectSameArray(try sc.add(x, y), got);
}

/// Tensor ranks in one process: a collective meets the other ranks' parts from their latest run of the same program,
/// and each pass reruns every rank's whole program until no part changes (a part depends only on those before it, so a
/// pass fixes at least one more). A part not yet shaped as the caller's stands as zeros. Sums add in rank order, as
/// every rank sums, so the ranks agree to the bit.
pub const Group = struct {
    pub const max = 4;
    const Kind = enum { sum, gather, scatter };
    const Call = struct { kind: Kind, shape: [8]c_int = @splat(0), ndim: usize, dtype: mlx.mlx_dtype };
    var rank: usize = 0;
    var size: usize = max;
    var parts: [max]std.ArrayList(A) = @splat(.empty);
    var prev: [max]std.ArrayList(A) = @splat(.empty);
    var calls: [max]std.ArrayList(Call) = @splat(.empty);

    pub fn join(n: usize) void {
        size = n;
        dsv41.clusterHooks().tp_sum = &sum;
        dsv41.clusterHooks().tp_scatter = &scatter;
        dsv41.clusterHooks().tp_gather = &gather;
    }

    pub fn leave() void {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_scatter = null;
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

    fn keep(x: A, kind: Kind) !usize {
        try mlx.check(mlx.mlx_array_eval(x));
        var kept = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&kept, x);
        try parts[rank].append(std.testing.allocator, kept);
        const sh = mlx.getShape(x);
        var c: Call = .{ .kind = kind, .ndim = sh.len, .dtype = mlx.mlx_array_dtype(x) };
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
        return reduce(x, .sum);
    }

    fn scatter(x: A) anyerror!A {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        const all = try sc.keep(try reduce(x, .scatter));
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        const width = @divExact(rows, size);
        return sc.out(try sc.slice(all, 0, rank * width, (rank + 1) * width));
    }

    fn reduce(x: A, kind: Kind) !A {
        const k = try keep(x, kind);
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
        const k = try keep(x, .gather);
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
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, cpu));
        return o;
    }

    /// Whether no rank's part moved in the last pass.
    pub fn settled() !bool {
        for (0..size) |r| {
            if (parts[r].items.len != prev[r].items.len) return false;
            for (parts[r].items, prev[r].items) |a, b| {
                if (!try sameWords(a, b)) return false;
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
    const Step = struct { ids: []u32, p0: usize, snap: bool, want: dsv41.Want, replay: bool, verify: bool, gen: u64, next_rows: ?usize };
    const Op = union(enum) { step: Step, pipe };
    var list: std.ArrayList(Op) = .empty;
    var live: ?struct { gen: u64, n: usize } = null;

    fn step(ids: []const u32, p0: usize, snap: bool, want: dsv41.Want, replay: bool, verify: bool, gen: u64, vision: bool, images: ?A, next_rows: ?usize) anyerror!void {
        if (vision or images != null) return error.TestUnexpectedResult;
        const own = try std.testing.allocator.dupe(u32, ids);
        errdefer std.testing.allocator.free(own);
        try list.append(std.testing.allocator, .{ .step = .{ .ids = own, .p0 = p0, .snap = snap, .want = want, .replay = replay, .verify = verify, .gen = gen, .next_rows = next_rows } });
        live = if (verify) null else .{ .gen = gen, .n = p0 + ids.len };
    }

    fn pipe(gen: u64, n: usize) anyerror!bool {
        const l = live orelse return false;
        if (l.gen != gen or l.n != n) return false;
        try list.append(std.testing.allocator, .pipe);
        live = .{ .gen = gen, .n = n + 1 };
        return true;
    }

    fn count(tag: std.meta.Tag(Op)) usize {
        var c: usize = 0;
        for (list.items) |op| c += @intFromBool(op == tag);
        return c;
    }

    fn reset() void {
        for (list.items) |op| if (op == .step) std.testing.allocator.free(op.step.ids);
        list.clearRetainingCapacity();
        live = null;
    }

    fn deinit() void {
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
fn leadDecode(m: *dsv41.Dsv41Model, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, out: *std.ArrayList(u32)) !void {
    const gpa = std.testing.allocator;
    try dsv41.reset(m, gpa);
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

/// A worker replaying what rank 0 handed it, from a fresh state.
fn followDecode(m: *dsv41.Dsv41Model) !void {
    const gpa = std.testing.allocator;
    if (m.dec_state) |*st| st.deinit();
    m.dec_state = null;
    var parked: dsv41.Parked = .init(gpa);
    defer dsv41.dropParked(&parked);
    for (Ops.list.items) |op| switch (op) {
        .step => |s| try dsv41.tpWorkerStep(m, gpa, &parked, s.gen, s.ids, s.p0, s.snap, s.want, s.replay, s.verify, false, null, s.next_rows),
        .pipe => try dsv41.tpWorkerPipe(m, gpa),
    };
}

const Decoded = struct {
    tokens: []u32,
    /// Where every rank's state ends.
    n: usize,
    /// Rank 0's steps with their header, and those it piped.
    steps: usize,
    pipes: usize,
    /// Rank 0's caches at the end.
    caches: [][]f32,

    fn deinit(d: Decoded, gpa: std.mem.Allocator) void {
        gpa.free(d.tokens);
        freeF32s(gpa, d.caches);
    }
};

/// `ranks` (rank 0 first) decoding `prompt` as one tensor group, rank 0 piping its steps when `pipes` lets it; every
/// rank meets every collective in the same order and shape, and ends where rank 0 does with its caches.
fn decodeGroup(ranks: []const *Fixture, prompt: []const u32, max: usize, eos: ?u32, snap_after: ?usize, pipes: bool) !Decoded {
    const gpa = std.testing.allocator;
    dsv41.clusterHooks().tp_step = &Ops.step;
    dsv41.clusterHooks().tp_pipe = if (pipes) &Ops.pipe else null;
    Group.join(ranks.len);
    defer {
        dsv41.clusterHooks().tp_step = null;
        dsv41.clusterHooks().tp_pipe = null;
        Group.leave();
        Ops.deinit();
    }
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    var pass: usize = 0;
    while (true) : (pass += 1) {
        if (pass == 300) return error.TestNoFixedPoint;
        for (ranks, 0..) |r, i| {
            Group.begin(i);
            if (i == 0) {
                Ops.reset();
                tokens.clearRetainingCapacity();
                try leadDecode(r.m, prompt, max, eos, snap_after, &tokens);
            } else try followDecode(r.m);
        }
        if (pass > 0 and try Group.settled()) break;
    }
    try Group.expectSettled();
    const lead = ranks[0].m;
    for (ranks[1..]) |r| {
        try std.testing.expectEqual(lead.dec_state.?.n, r.m.dec_state.?.n);
        try expectSameCaches(lead, r.m);
    }
    const caches = try cachesOf(gpa, lead.dec_state.?.layers, none);
    errdefer freeF32s(gpa, caches);
    return .{ .tokens = try gpa.dupe(u32, tokens.items), .n = lead.dec_state.?.n, .steps = Ops.count(.step), .pipes = Ops.count(.pipe), .caches = caches };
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
    const ref = try decodeGroup(&ranks, &prompt, max, null, null, false);
    defer ref.deinit(gpa);
    try std.testing.expectEqual(@as(usize, max), ref.tokens.len);
    try std.testing.expectEqual(@as(usize, 0), ref.pipes);
    // The last of `max` tokens: every decode step after the prompt's goes by bell alone.
    const piped = try decodeGroup(&ranks, &prompt, max, null, null, true);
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
    const ref_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], null, false);
    defer ref_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref.tokens[0..k], ref_eos.tokens);
    const piped_eos = try decodeGroup(&ranks, &prompt, k + 4, ref.tokens[k], 2, true);
    defer piped_eos.deinit(gpa);
    try std.testing.expectEqualSlices(u32, ref_eos.tokens, piped_eos.tokens);
    try std.testing.expectEqual(ref_eos.n, piped_eos.n);
    try std.testing.expectEqual(@as(usize, 2), piped_eos.steps);
    try std.testing.expectEqual(ref_eos.steps - 2, piped_eos.pipes);
    try expectSameF32s(ref_eos.caches, piped_eos.caches);
}

test "dsv41 prefill ubench: one tensor rank's 8192-row chunk with its decoder replay and encoder-only (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const dec = 4;
    const fx = try Fixture.initCedRank(gpa, dec);
    defer fx.deinit();
    const m = fx.m;
    const L = 8192;
    const ids = try gpa.alloc(u32, 2 * L);
    defer gpa.free(ids);
    for (ids, 0..) |*t, k| t.* = @intCast((k * 7919 + 13) % m.vocab);
    // Each run a fresh state: its first chunk encoder-only off the clock, the buffer cache released after each chunk as
    // the engine does, then the second chunk timed with the replay or without, the arms in turn; the first run warms.
    const reps = 15;
    var ms: [2][reps]f64 = undefined;
    for (0..reps + 1) |rep| for (0..2) |k| {
        const arm = (rep + k) % 2;
        var st = try dsv41.initState(m, gpa);
        defer st.deinit();
        _ = try dsv41.extend(m, gpa, &st, ids[0..L], .encode);
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        _ = mlx.mlx_clear_cache();
        const t0 = nowUs();
        const out = try dsv41.extend(m, gpa, &st, ids[L..], if (arm == 0) .last else .encode);
        if (out.ctx != null) {
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        _ = mlx.mlx_synchronize(mlx.gpuStream());
        if (rep > 0) ms[arm][rep - 1] = @as(f64, @floatFromInt(nowUs() - t0)) / 1e3;
        _ = mlx.mlx_clear_cache();
        try std.testing.expectEqual(arm == 1, st.decoder_stale);
    };
    // A run's two arms ran back to back: the median of their differences.
    var diff: [reps]f64 = undefined;
    for (&diff, ms[0], ms[1]) |*o, a, b| o.* = a - b;
    std.mem.sort(f64, &diff, {}, std.sort.asc(f64));
    for (&ms, [_][]const u8{ "with the replay", "encoder-only" }) |*arm, name| {
        std.mem.sort(f64, arm, {}, std.sort.asc(f64));
        std.debug.print("[prefill-ubench] {s}: median {d:.1} ms (min {d:.1}, max {d:.1}) of {d}\n", .{ name, arm[reps / 2], arm[0], arm[reps - 1], reps });
    }
    std.debug.print("[prefill-ubench] one rank of two, 1 encoder + {d} decoder layers, {d} experts, an {d}-row chunk at {d}: the replay {d:.1} ms (run differences {d:.1}..{d:.1}), {d:.2} ms a decoder layer\n", .{ dec, m.cfg.num_experts, L, L, diff[reps / 2], diff[0], diff[reps - 1], diff[reps / 2] / dec });
}

fn nowUs() i64 {
    return @import("../../../sdk/util/io_util.zig").nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

/// Release-shape MXFP8 projection and gate over the four-row fixture table.
pub fn makeEngramLayer(f: *Fixture, sc: *dsv41.Scope, dir: []const u8, layer: usize) !dsv41.EngramLayer {
    const w = try f.normal(&.{ 25600, 6144 }, .bfloat16, 0, 0.01);
    defer _ = mlx.mlx_array_free(w);
    const qk = try sc.keep(try f.normal(&.{ 4, 5120 }, .float32, 1, 0.1));
    var table = try engram.Table.open(sc.a, dir, 0, 1, 4, 64);
    errdefer table.close();
    const codes = try quantize(w, 32, 8, "mxfp8");
    defer for (codes) |v| if (v.ctx != null) {
        _ = mlx.mlx_array_free(v);
    };
    return .{
        .layer = layer,
        .wkv = .{
            .w = try sc.keep(sc.out(codes[0])),
            .s = try sc.keep(sc.out(codes[1])),
            .qp = .{ .mode = .mxfp8, .group_size = 32, .bits = 8 },
        },
        .qk = qk,
        .table = table,
    };
}

const EngramInput = struct {
    input: Input,
    layer: *[1]dsv41.EngramLayer,
    ids: []const u32,
    on: bool,

    fn run(in: EngramInput, gpa: std.mem.Allocator, o: Opts, rows: usize, scatters: usize, caches: *[][]f32) !A {
        const env = @import("../../../env.zig");
        const flag = if (in.on) "1" else "0";
        const c = env.override(.MLX_SERVE_DSV41_COMPRESS_RUN, flag);
        defer c.restore();
        const e = env.override(.MLX_SERVE_DSV41_ENGRAM_RUN, flag);
        defer e.restore();
        return tpChunked(gpa, o, in, &.{rows}, scatters, caches);
    }

    /// A fresh rank-local grid and state for each pass of the simulated pair.
    fn steps(in: EngramInput, gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, ends: []const usize) ![2]A {
        try std.testing.expectEqual(in.on, m.engram_run);
        try std.testing.expectEqual(in.on, m.compress_run);
        try std.testing.expectEqual(@as(usize, 1), ends.len);
        const rows = ends[0];
        const nc = in.ids.len / rows;
        const n = (rows + m.span - 1) / m.span;
        const r = seq_split.Rows.init(rows, m.span, m.tp.?.rank);
        const ids = try gpa.dupe(u32, in.ids);
        defer gpa.free(ids);
        const spec = dsv41.engramSpec(m, 0, rows, ids, nc, m.span, m.tp.?.rank, r);
        const pf = try engram.Prefetch.start(gpa, &.{&in.layer[0].table}, &.{spec}, nc, m.span);
        defer pf.finish();
        const slots = try gpa.alloc(A, 4 * n + 2);
        defer gpa.free(slots);
        @memset(slots, none);
        defer for (slots) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        var sp = dsv41.spansOf(slots, n, 0, m.span, rows, 0);
        sp.whole = slots[4 * n ..];
        sp.ncols = nc;
        sp.prefetch = pf;
        sp.grid = .{ .at = 0, .first = r.start / m.span };
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        for (sp.xs, sp.pres, 0..) |*x, *pre, k| {
            const lo = k * m.span;
            const hi = @min(lo + m.span, rows);
            x.* = sc.out(try sc.slice(in.input.x, 0, lo, hi));
            pre.* = sc.out(try sc.slice(in.input.pre, 0, lo, hi));
        }
        m.dec_state.?.deinit();
        m.dec_state = null;
        m.dec_state = try dsv41.initState(m, gpa);
        m.engrams = in.layer;
        defer m.engrams = &.{};
        try dsv41.runLayers(m, gpa, &m.dec_state.?, &sp, slots, m.pair.?.lo, m.pair.?.hi);
        const x = try sc.concat(sp.xs, 0);
        const pre = try sc.concat(sp.pres, 0);
        try dsv41.evalAll(&.{ x, pre });
        return .{ sc.out(x), sc.out(pre) };
    }
};

test "dsv41 joined prefill: both switches preserve two ranks' streams and caches at 8192 and 16384 with and without halves" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var o: Opts = .{ .lo = 2, .hi = 4, .ctx = 0, .experts = 8, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true, .dense_keep = true };
    const f = try Fixture.init(gpa, o);
    defer f.deinit();
    var sc = dsv41.Scope.init(gpa, f.m.s);
    defer sc.deinit();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try engram.writeRawFp8Fixture(std.testing.io, td.dir);
    var path: [512]u8 = undefined;
    // Layer 2 pools and indexes the rows. Layer 3 reads those caches and applies Engram to each rank's stream.
    var layer = [_]dsv41.EngramLayer{try makeEngramLayer(f, &sc, path[0..try td.dir.realPath(std.testing.io, &path)], 3)};
    defer layer[0].table.close();
    for ([_]usize{ 8192, 16384, 7001 }) |rows| {
        const input = try Input.of(f, rows);
        defer input.deinit();
        const ids = try gpa.alloc(u32, rows * 96);
        defer gpa.free(ids);
        var rng = std.Random.DefaultPrng.init(123);
        for (ids) |*id| id.* = rng.random().uintLessThan(u32, 4);
        for ([_]bool{ false, true }) |halves| {
            o.seq_halves = halves;
            const cut = if (halves) seq_split.halfCut(rows, dsv41.SPAN, o.out_run).? else rows;
            const scatters = splitScatters(o, cut) + if (cut < rows) splitScatters(o, rows - cut) else 0;
            var prompt: EngramInput = .{ .input = input, .layer = &layer, .ids = ids, .on = false };
            var baseline: [][]f32 = undefined;
            const want = try prompt.run(gpa, o, rows, scatters, &baseline);
            defer _ = mlx.mlx_array_free(want);
            defer freeF32s(gpa, baseline);
            prompt.on = true;
            var caches: [][]f32 = undefined;
            const got = try prompt.run(gpa, o, rows, scatters, &caches);
            defer _ = mlx.mlx_array_free(got);
            defer freeF32s(gpa, caches);
            try std.testing.expect(try sameWords(want, got));
            try expectSameF32s(baseline, caches);
        }
    }
    // chunk_plan.zig: the 44k prompt's last chunk cut in the middle with both switches off, against the plan's cut
    // with both on. The plan's first half is an odd count of spans, so rank 1 holds one span fewer than rank 0.
    const rows = 11351;
    const input = try Input.of(f, rows);
    defer input.deinit();
    const ids = try gpa.alloc(u32, rows * 96);
    defer gpa.free(ids);
    var rng = std.Random.DefaultPrng.init(123);
    for (ids) |*id| id.* = rng.random().uintLessThan(u32, 4);
    o.seq_halves = true;
    var prompt: EngramInput = .{ .input = input, .layer = &layer, .ids = ids, .on = false };
    var baseline: [][]f32 = undefined;
    const want = try prompt.run(gpa, o, rows, splitScatters(o, 5632) + splitScatters(o, rows - 5632), &baseline);
    defer _ = mlx.mlx_array_free(want);
    defer freeF32s(gpa, baseline);
    o.plan = true;
    prompt.on = true;
    var caches: [][]f32 = undefined;
    const got = try prompt.run(gpa, o, rows, splitScatters(o, 7424) + splitScatters(o, rows - 7424), &caches);
    defer _ = mlx.mlx_array_free(got);
    defer freeF32s(gpa, caches);
    try std.testing.expect(try sameWords(want, got));
    try expectSameF32s(baseline, caches);
}

/// The plugin shim's probe (csrc/mlx_alloc_shim.cpp), on the macOS graphs that compile the shims.
const sched_shim: ?type = if (builtin.os.tag == .macos) struct {
    extern "c" fn dsv41_array_scheduled(a: A) c_int;
} else null;

/// One tensor rank that meets its own parts. A collective is a CPU-stream op over what the rank sends, built without
/// evaluating it, as the link's collectives are; `Group` evaluates a part before its collective, so no stream waits
/// for one there. The values are not a pair's. The streams, the waits and the collectives' order are.
pub const Loop = struct {
    /// The collectives issued, and those whose rows an evaluation had taken before the collective was built: the CPU
    /// stream waits for such rows on that evaluation's shared event (`seqGatherStart`).
    pub var calls: usize = 0;
    pub var committed: usize = 0;

    pub fn join() void {
        calls = 0;
        committed = 0;
        dsv41.clusterHooks().tp_sum = &sum;
        dsv41.clusterHooks().tp_scatter = &scatter;
        dsv41.clusterHooks().tp_gather = &gather;
    }

    pub fn leave() void {
        dsv41.clusterHooks().tp_sum = null;
        dsv41.clusterHooks().tp_scatter = null;
        dsv41.clusterHooks().tp_gather = null;
    }

    fn note(x: A) void {
        calls += 1;
        if (sched_shim) |shim| committed += @intFromBool(shim.dsv41_array_scheduled(x) == 1);
    }

    fn sum(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        return sc.out(try sc.add(x, x));
    }

    /// Rank 0's half of the two parts' sum.
    fn scatter(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        return sc.out(try sc.slice(try sc.add(x, x), 0, 0, @divExact(rows, 2)));
    }

    fn gather(x: A) anyerror!A {
        note(x);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(std.testing.allocator, cpu);
        defer sc.deinit();
        return sc.out(try sc.concat(&.{ x, x }, 0));
    }
};

/// The split arms the looped rank runs: `expectSeqArms`' packed ones, over an index layer and over a pooling layer.
const LoopArm = struct { rows: usize, lo: usize, sum_run: usize, piece: bool = false };
const loop_arms = [_]LoopArm{
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 0 },
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 1 },
    .{ .rows = 2 * dsv41.SPAN, .lo = 20, .sum_run = 1, .piece = true },
    .{ .rows = dsv41.SPAN + 33, .lo = 2, .sum_run = 0 },
    .{ .rows = dsv41.SPAN + 33, .lo = 2, .sum_run = 3 },
    .{ .rows = 6 * dsv41.SPAN + 33, .lo = 20, .sum_run = 0 },
    .{ .rows = 6 * dsv41.SPAN + 33, .lo = 20, .sum_run = 3, .piece = true },
};

/// Rank 0 of a pair on `arm`'s packed sequence split, and the chunk it steps.
const LoopRank = struct {
    source: *Fixture,
    rank: *Fixture,
    in: Input,

    fn init(gpa: std.mem.Allocator, arm: LoopArm) !LoopRank {
        var o: Opts = .{ .lo = arm.lo, .hi = arm.lo + 2, .experts = 8, .ctx = 0, .experts_fp4 = true, .seq_split = true, .seq_pack = true, .seq_sum_run = arm.sum_run, .out_piece = arm.piece };
        const source = try Fixture.init(gpa, o);
        errdefer source.deinit();
        const in = try Input.of(source, arm.rows);
        errdefer in.deinit();
        o.tp = .{ .rank = 0, .size = 2 };
        return .{ .source = source, .rank = try Fixture.init(gpa, o), .in = in };
    }

    fn deinit(l: LoopRank) void {
        l.rank.deinit();
        l.in.deinit();
        l.source.deinit();
    }

    /// One step of the chunk from position 0, its stream and mix waited for.
    fn step(l: LoopRank, gpa: std.mem.Allocator) !void {
        const out = try l.in.step(gpa, l.rank.m);
        defer for (out) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try dsv41.evalAll(&out);
    }
};

test "dsv41 fence race: no collective of a split prompt chunk takes rows an evaluation had committed" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or sched_shim == null) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    for (loop_arms) |arm| {
        const l = try LoopRank.init(gpa, arm);
        defer l.deinit();
        Loop.join();
        defer Loop.leave();
        try l.step(gpa);
        if (Loop.committed != 0) std.debug.print("[fence-race] {d} rows over layers {d}..{d}, sum run {d}, piece {}: {d} of {d} collectives took rows an evaluation had committed\n", .{ arm.rows, arm.lo, arm.lo + 2, arm.sum_run, arm.piece, Loop.committed, Loop.calls });
        try std.testing.expect(Loop.calls > 0);
        try std.testing.expectEqual(@as(usize, 0), Loop.committed);
    }
}
