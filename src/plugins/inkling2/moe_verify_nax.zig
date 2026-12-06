//! NAX-only BM=16 grouped verify/batched MoE for Inkling 2 (separate from prefill's omlx_gqmm, which requires
//! BM % 32 == 0, omits MXFP8, and uses a multi-pass argsort/tile_scan pipeline suited to large chunks):
//! 1. `vmoe_group.metal`: fused top-k routing + BM=16 expert tile grouping for S=2..128 (N <= 1024).
//! 2. `vmoe_up_nax.metal`: NAX matmul2d(16, 32, 16) gate_up + soft-capped SwiGLU across NVFP4, MXFP4, MXFP8, and Affine.
//! 3. `vmoe_down_nax.metal`: NAX matmul2d(16, 32, 16) down projection across all 4 packed formats.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const device = @import("../../mlx/device.zig");
const log = @import("../../sdk/util/log.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const Bank = @import("../../sdk/bases/blocks/moe.zig").Bank;
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Config = config.Config;
const Layer = layers.Layer;
const Kernel = kernels.Kernel;
const TArg = kernels.TArg;

/// Maximum verify/batched rows served by NAX BM=16 grouped MoE (`16 slots * 8 rows = 128`).
pub const max_verify_rows: c_int = 128;

/// Maximum picks (`S * top_k`) grouped in one `vmoe_group` threadgroup (`128 * 8 = 1024`).
pub const max_picks: c_int = 1024;

/// Tile row height for NAX verify MoE.
pub const tile_bm: c_int = 16;

pub const vmoe_header = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ kernels.bank_header ++ kernelSource("plugins/inkling2/kernels/vmoe_header.metal");

pub var vmoe_group_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_group",
    .ins = &.{ "SC", "RB", "PR" },
    .outs = &.{ "IDX", "WTS", "TEXP", "TCNT", "TPICK" },
    .source = kernelSource("plugins/inkling2/kernels/vmoe_group.metal"),
};

pub var vmoe_up_nax_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_up_nax",
    .ins = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" },
    .outs = &.{"ACT"},
    .source = kernelSource("plugins/inkling2/kernels/vmoe_up_nax.metal"),
    .header = vmoe_header,
};

pub var vmoe_down_nax_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_down_nax",
    .ins = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" },
    .outs = &.{"DN"},
    .source = kernelSource("plugins/inkling2/kernels/vmoe_down_nax.metal"),
    .header = vmoe_header,
};

var vmoe_nax_engaged: bool = false;

pub fn maxTilesFor(n: c_int, num_experts: u32) c_int {
    const e: c_int = @intCast(num_experts);
    return @min(n, e + @divTrunc(n - 1, tile_bm));
}

fn packedFormat(w: *const Bank, k_dim: c_int) ?c_int {
    if (w.s.ctx == null) return null;
    if (w.qp.mode == .affine) {
        if (w.b.ctx == null) return null;
        if (w.qp.bits < 2 or w.qp.bits > 8 or w.qp.bits == 7) return null;
        const gs: c_int = @intCast(w.qp.group_size);
        if ((gs != 32 and gs != 64 and gs != 128) or @rem(k_dim, gs) != 0) return null;
        const sdt = ops.dtype(w.s);
        if (sdt != .bfloat16 and sdt != .float16) return null;
        if (ops.dtype(w.b) != sdt) return null;
        return 3;
    }
    if (ops.dtype(w.s) != .uint8) return null;
    return switch (w.qp.mode) {
        .nvfp4 => if (w.qp.group_size == 16 and @rem(k_dim, 32) == 0) 0 else null,
        .mxfp4 => if (w.qp.group_size == 32 and @rem(k_dim, 32) == 0) 1 else null,
        .mxfp8 => if (w.qp.group_size == 32 and @rem(k_dim, 32) == 0) 2 else null,
        else => null,
    };
}

/// Fused top-k routing + BM=16 expert tile grouping (`vmoe_group.metal`).
pub fn topKGroup16(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32) ![5]Array {
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e: c_int = @intCast(num_experts);
    const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
    const n = s * k;
    const max_tiles = maxTilesFor(n, num_experts);
    const rpar: c_int = @min(s, @divTrunc(512, e));
    const tg: c_int = rpar * e;
    const maxn: c_int = if (n <= 64) 64 else if (n <= 256) 256 else if (n <= 512) 512 else max_picks;
    return kernels.launch(g, &vmoe_group_kernel, &.{ sc2, bias, scale }, 5, .{
        .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        .{ .shape = &.{max_tiles}, .dtype = .uint32 },
        .{ .shape = &.{max_tiles}, .dtype = .uint32 },
        .{ .shape = &.{max_tiles * tile_bm}, .dtype = .uint32 },
    }, tg, tg, &.{
        .{ "E", .{ .int = e } }, .{ "KSEL", .{ .int = k } }, .{ "MAXN", .{ .int = maxn } }, .{ "TG", .{ .int = tg } },
    });
}

/// NAX BM=16 grouped gate_up + soft-capped SwiGLU (`vmoe_up_nax.metal`).
pub fn upNax(
    g: *Graph,
    x: Array,
    w: *const Bank,
    gu_scale: Array,
    caps: Array,
    grp: [3]Array,
    n: c_int,
    inter: c_int,
    hidden: c_int,
    top_k: c_int,
    fmt: c_int,
    scaled: bool,
) !Array {
    const dt = ops.dtype(x);
    const max_tiles = ops.shape(grp[0])[0];
    const s_dt: Dtype = if (fmt == 3) ops.dtype(w.s) else dt;
    const wb = if (w.b.ctx != null) w.b else w.s;
    const bits: c_int = if (fmt == 3) @intCast(w.qp.bits) else 4;
    const gs: c_int = @intCast(w.qp.group_size);
    const out = try kernels.launchGrid(g, &vmoe_up_nax_kernel, &.{ x, w.w, w.s, wb, grp[0], grp[1], grp[2], gu_scale, caps }, 1, .{
        .{ .shape = &.{ n, 1, inter }, .dtype = dt },
    }, .{ 128 * @divExact(inter, 32), max_tiles, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "S", .{ .dtype = s_dt } },
        .{ "K", .{ .int = hidden } },
        .{ "I", .{ .int = inter } },
        .{ "GS", .{ .int = gs } },
        .{ "FMT", .{ .int = fmt } },
        .{ "BITS", .{ .int = bits } },
        .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "KSEL", .{ .int = top_k } },
    });
    return out[0];
}

/// NAX BM=16 grouped down projection (`vmoe_down_nax.metal`).
pub fn downNax(
    g: *Graph,
    act: Array,
    w: *const Bank,
    grp: [3]Array,
    n: c_int,
    inter: c_int,
    hidden: c_int,
    fmt: c_int,
) !Array {
    const dt = ops.dtype(act);
    const max_tiles = ops.shape(grp[0])[0];
    const s_dt: Dtype = if (fmt == 3) ops.dtype(w.s) else dt;
    const wb = if (w.b.ctx != null) w.b else w.s;
    const bits: c_int = if (fmt == 3) @intCast(w.qp.bits) else 4;
    const gs: c_int = @intCast(w.qp.group_size);
    const out = try kernels.launchGrid(g, &vmoe_down_nax_kernel, &.{ act, w.w, w.s, wb, grp[0], grp[1], grp[2] }, 1, .{
        .{ .shape = &.{ n, 1, hidden }, .dtype = dt },
    }, .{ 128 * @divExact(hidden, 64), max_tiles, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "S", .{ .dtype = s_dt } },
        .{ "I", .{ .int = inter } },
        .{ "D", .{ .int = hidden } },
        .{ "GS", .{ .int = gs } },
        .{ "FMT", .{ .int = fmt } },
        .{ "BITS", .{ .int = bits } },
    });
    return out[0];
}

/// Minimum and maximum verify/batched row counts for NAX BM=16 grouped MoE.
/// NVFP4/MXFP4 run on 36..64 rows; MXFP8/Affine run on 56..128 (open) or 56..64 (closed).
pub fn rowBoundsFor(gu_fmt: c_int, dn_fmt: c_int, is_open: bool) struct { min: c_int, max: c_int } {
    const is_8bit = (gu_fmt == 2 or dn_fmt == 2 or gu_fmt == 3 or dn_fmt == 3);
    if (is_8bit) return .{ .min = 56, .max = if (is_open) max_verify_rows else kernels.packed_rows };
    return .{ .min = 36, .max = kernels.packed_rows };
}

/// Returns whether this MoE visit is eligible for NAX BM=16 grouped verify/batched MoE.
pub fn eligible(g: *Graph, L: *const Layer, cfg: *const Config, dt: Dtype, s: c_int, is_open: bool) ?struct { gu_fmt: c_int, dn_fmt: c_int } {
    if (!mlx.streamIsGpu(g.s) or !kernels.enabled() or !device.naxAvailable()) return null;
    if (dt != .bfloat16 and dt != .float16) return null;
    if (s < 36 or s > max_verify_rows) return null;
    const top_k: c_int = @intCast(cfg.top_k);
    const n = s * top_k;
    if (n > max_picks) return null;
    if (cfg.num_experts == 0 or cfg.num_experts > 128 or @rem(cfg.num_experts, 32) != 0) return null;
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    if (@rem(hidden, 64) != 0 or @rem(inter, 64) != 0) return null;
    const gu_fmt = packedFormat(&L.gate_up, hidden) orelse return null;
    const dn_fmt = packedFormat(&L.down, inter) orelse return null;
    const bounds = rowBoundsFor(gu_fmt, dn_fmt, is_open);
    if (s < bounds.min or s > bounds.max) return null;
    return .{ .gu_fmt = gu_fmt, .dn_fmt = dn_fmt };
}

/// Full NAX BM=16 grouped MoE visit (topK+group -> upNax -> downNax -> few_tail). Returns null when ineligible.
pub fn forward(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    consts: ?*const layers.Consts,
    m: *const kernels.Middle,
    kp: Array,
    vp: Array,
    st: Array,
    open: ?*kernels.Open,
) !?kernels.Tail {
    const dt = ops.dtype(m.x);
    const s = ops.shape(m.x)[1];
    const fmts = eligible(g, L, cfg, dt, s, open != null) orelse return null;

    const top_k: c_int = @intCast(cfg.top_k);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const kt: c_int = @intCast(cfg.sconv_kernel);
    const n = s * top_k;

    const route_scale = if (consts != null and consts.?.route_scale.ctx != null) consts.?.route_scale else try g.fromSlice(f32, &.{cfg.route_scale}, &.{1});
    const tkg = try topKGroup16(g, m.scores, L.router_bias, route_scale, top_k, cfg.num_experts);
    const sel = try g.reshape(tkg[0], &.{n});
    const weights = tkg[1];
    const grp: [3]Array = .{ tkg[2], tkg[3], tkg[4] };

    const caps = if (consts != null and consts.?.caps.ctx != null) consts.?.caps else try g.fromSlice(f32, &.{ 1.0 / cfg.gate_softcap, cfg.gate_softcap, 1.0 / cfg.up_softcap, cfg.up_softcap }, &.{4});
    const conv_scale = if (consts != null and consts.?.conv_scale.ctx != null) consts.?.conv_scale else try g.fromSlice(f32, &.{1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)))}, &.{1});
    const gu_scale = if (L.gate_up_scale.ctx != null) L.gate_up_scale else caps;
    const dn_scale = if (L.down_scale.ctx != null) L.down_scale else weights;

    const act = try upNax(g, m.x, &L.gate_up, gu_scale, caps, grp, n, inter, hidden, top_k, fmts.gu_fmt, L.gate_up_scale.ctx != null);
    const dn = try downNax(g, act, &L.down, grp, n, inter, hidden, fmts.dn_fmt);

    if (!vmoe_nax_engaged) {
        vmoe_nax_engaged = true;
        log.info("[moe-nax] inkling2 vmoe_nax engaged: gu_fmt={d} dn_fmt={d} S={d} K={d} I={d} BM={d}\n", .{ fmts.gu_fmt, fmts.dn_fmt, s, hidden, inter, tile_bm });
    }

    const sw = ops.shape(st)[2];
    const nslot = ops.shape(st)[0];
    const rps = @divExact(s, nslot);
    const is_open = open != null;
    const tree_parent: ?Array = if (open) |o| (if (o.tree) |t| t.parent else null) else null;
    const par = tree_parent orelse (if (consts != null and consts.?.zero_i32.ctx != null) consts.?.zero_i32 else try g.zeros(&.{1}, .int32));
    const off = sw - hidden;
    const total_threads = hidden + if (is_open) nslot * (kt - 1) * sw + s * off else nslot * (kt - 1) * off;
    const tail_out: [2]kernels.Out = .{ .{ .shape = &.{ 1, s, hidden }, .dtype = dt }, .{ .shape = &.{ 1, s, hidden }, .dtype = dt } };
    const ft = try kernels.launch(g, &kernels.few_tail_kernel, &.{ dn, sel, dn_scale, weights, m.residual, st, L.mlp_conv, conv_scale, kp, vp, m.op, par }, 3, .{
        tail_out[0],
        tail_out[1],
        if (is_open) .{ .shape = &.{ nslot, kt - 1 + rps, sw }, .dtype = .float32 } else .{ .shape = &.{ nslot, kt - 1, sw }, .dtype = .float32 },
    }, total_threads, 64, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "WT", .{ .dtype = ops.dtype(L.mlp_conv) } },
        .{ "KSEL", .{ .int = top_k } },
        .{ "KT", .{ .int = kt } },
        .{ "SCALED", .{ .int = @intFromBool(L.down_scale.ctx != null) } },
        .{ "OPEN", .{ .int = @intFromBool(is_open) } },
        .{ "STATE", .{ .int = @intFromBool(!is_open) } },
        .{ "TREE", .{ .int = @intFromBool(tree_parent != null) } },
    });
    if (open) |v| {
        v.window = try v.g.keep(ft[2]);
        return .{ .h = ft[0], .state = st };
    }
    return .{ .h = ft[0], .state = ft[2] };
}

// ── tests ──

const testing = std.testing;

fn randArray(g: *Graph, shape: []const c_int, dt: Dtype, seed: u64, scale: f32) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    const f = try g.fromSlice(f32, buf, shape);
    return if (dt == .float32) f else g.astype(f, dt);
}

fn quantizeLinear(g: *Graph, raw: Array, mode: QuantMode, bits: u32, gs: u32) !Bank {
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    const qmode: [*:0]const u8 = switch (mode) {
        .nvfp4 => "nvfp4",
        .mxfp4 => "mxfp4",
        .mxfp8 => "mxfp8",
        else => "affine",
    };
    try mlx.check(mlx.mlx_quantize(&parts, raw, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), qmode, .{}, g.s));
    var w = mlx.mlx_array_new();
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, parts, 1));
    var bi: Array = .{};
    if (mode == .affine) {
        var b = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&b, parts, 2));
        bi = try g.adopt(b);
    }
    return .{
        .w = try g.adopt(w),
        .s = try g.adopt(sc),
        .b = bi,
        .qp = .{ .bits = bits, .group_size = gs, .mode = mode },
    };
}

// Bar: NAX BM=16 grouped verify MoE (`topKGroup16` + `upNax` + `downNax`) matches `topK` + `layers.gather` + `activation`
// across NVFP4, MXFP4, MXFP8, and affine 4/8-bit (g32/64/128) at S=2, 8, 24, 64, 96.
test "inkling2 moe_verify_nax: parity across NVFP4, MXFP4, MXFP8, and affine 4/8-bit from S=2 to S=96" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const num_experts: u32 = 32;
    const top_k: c_int = 8;
    const gate_cap: f32 = 4.0;
    const up_cap: f32 = 25.0;
    const caps = try g.fromSlice(f32, &.{ 1.0 / gate_cap, gate_cap, 1.0 / up_cap, up_cap }, &.{4});
    const rscale = try g.fromSlice(f32, &.{8.0}, &.{1});
    const rbias = try randArray(&g, &.{@intCast(num_experts)}, .float32, 0x1234, 0.2);

    const ModeCase = struct { fmt: c_int, mode: QuantMode, bits: u32, gs: u32, scaled: bool, rows: c_int };
    const cases = [_]ModeCase{
        .{ .fmt = 0, .mode = .nvfp4, .bits = 4, .gs = 16, .scaled = true, .rows = 8 },
        .{ .fmt = 0, .mode = .nvfp4, .bits = 4, .gs = 16, .scaled = true, .rows = 96 },
        .{ .fmt = 1, .mode = .mxfp4, .bits = 4, .gs = 32, .scaled = false, .rows = 24 },
        .{ .fmt = 2, .mode = .mxfp8, .bits = 8, .gs = 32, .scaled = false, .rows = 16 },
        .{ .fmt = 3, .mode = .affine, .bits = 8, .gs = 64, .scaled = false, .rows = 64 },
        .{ .fmt = 3, .mode = .affine, .bits = 4, .gs = 32, .scaled = false, .rows = 2 },
        .{ .fmt = 3, .mode = .affine, .bits = 4, .gs = 128, .scaled = false, .rows = 48 },
    };

    for (cases, 0..) |tc, ci| {
        const seed_base: u64 = 0x5500 + ci * 100;
        const x = try randArray(&g, &.{ 1, tc.rows, hidden }, .bfloat16, seed_base + 1, 0.5);
        const scores = try randArray(&g, &.{ 1, tc.rows, @intCast(num_experts) }, .float32, seed_base + 2, 1.5);
        const w_gu_f = try randArray(&g, &.{ @intCast(num_experts), 2 * inter, hidden }, .bfloat16, seed_base + 3, 0.4);
        const w_dn_f = try randArray(&g, &.{ @intCast(num_experts), hidden, inter }, .bfloat16, seed_base + 4, 0.4);

        const gu_lin = try quantizeLinear(&g, w_gu_f, tc.mode, tc.bits, tc.gs);
        const dn_lin = try quantizeLinear(&g, w_dn_f, tc.mode, tc.bits, tc.gs);
        const gu_sc = if (tc.scaled) try randArray(&g, &.{@intCast(num_experts)}, .float32, seed_base + 5, 0.25) else caps;

        // Reference: topK + layers.gather + activation + layers.gather.
        const tk_ref = try kernels.topK(&g, scores, rbias, rscale, top_k);
        const n = tc.rows * top_k;
        const sel_ref = try g.reshape(tk_ref[0], &.{n});
        const row_ids = try testing.allocator.alloc(i32, @intCast(n));
        defer testing.allocator.free(row_ids);
        for (0..@intCast(n)) |i| row_ids[i] = @intCast(i / @as(usize, @intCast(top_k)));
        const x_rep = try g.reshape(try g.take(try g.reshape(x, &.{ tc.rows, hidden }), try g.fromSlice(i32, row_ids, &.{n}), 0), &.{ n, 1, hidden });
        const gu_ref = try layers.gather(&g, x_rep, &gu_lin, sel_ref, false);
        const act_ref = try kernels.activation(&g, gu_ref, sel_ref, gu_sc, caps, tc.scaled);
        const dn_ref = try layers.gather(&g, act_ref, &dn_lin, sel_ref, false);

        // Candidate: topKGroup16 + upNax + downNax.
        const tkg = try topKGroup16(&g, scores, rbias, rscale, top_k, num_experts);
        const grp: [3]Array = .{ tkg[2], tkg[3], tkg[4] };
        const act_got = try upNax(&g, x, &gu_lin, gu_sc, caps, grp, n, inter, hidden, top_k, tc.fmt, tc.scaled);
        const dn_got = try downNax(&g, act_got, &dn_lin, grp, n, inter, hidden, tc.fmt);

        const got_f = try g.astype(dn_got, .float32);
        const ref_f = try g.astype(dn_ref, .float32);
        const idx_got = tkg[0];
        const idx_ref = tk_ref[0];
        try ops.evalMany(&.{ got_f, ref_f, idx_got, idx_ref, tkg[1], tk_ref[1] });

        // Exact routing match.
        const ig = mlx.mlx_array_data_uint32(idx_got).?;
        const ir = mlx.mlx_array_data_uint32(idx_ref).?;
        for (0..@intCast(n)) |i| try testing.expectEqual(ir[i], ig[i]);
        const wg = mlx.mlx_array_data_float32(tkg[1]).?;
        const wr = mlx.mlx_array_data_float32(tk_ref[1]).?;
        for (0..@intCast(n)) |i| try testing.expectEqual(wr[i], wg[i]);

        // Output parity within bf16 rounding tolerance.
        const gd = mlx.mlx_array_data_float32(got_f).?;
        const rd = mlx.mlx_array_data_float32(ref_f).?;
        const total = mlx.mlx_array_size(ref_f);
        try testing.expectEqual(total, mlx.mlx_array_size(got_f));
        var max_diff: f32 = 0.0;
        var max_ref: f32 = 0.0;
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..total) |i| {
            try testing.expect(!std.math.isNan(gd[i]));
            const d = gd[i] - rd[i];
            max_diff = @max(max_diff, @abs(d));
            max_ref = @max(max_ref, @abs(rd[i]));
            sum_sq_err += @as(f64, d) * @as(f64, d);
            sum_sq_ref += @as(f64, rd[i]) * @as(f64, rd[i]);
        }
        const rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        try testing.expect(rel_l2 < 1e-2);
        try testing.expect(max_diff <= 0.025 * max_ref + 2e-2);
    }
}

// Bar: rowBoundsFor keeps small-S verify on ups_grp and wide NVFP4 on MLX's BM=32/64 gather.
test "inkling2 moe_verify_nax: per-format row bounds match measured crossovers" {
    const nv_open = rowBoundsFor(0, 0, true);
    try testing.expectEqual(@as(c_int, 36), nv_open.min);
    try testing.expectEqual(kernels.packed_rows, nv_open.max);
    const mx_open = rowBoundsFor(2, 2, true);
    try testing.expectEqual(@as(c_int, 56), mx_open.min);
    try testing.expectEqual(max_verify_rows, mx_open.max);
    const mx_closed = rowBoundsFor(2, 2, false);
    try testing.expectEqual(@as(c_int, 56), mx_closed.min);
    try testing.expectEqual(kernels.packed_rows, mx_closed.max);
}
