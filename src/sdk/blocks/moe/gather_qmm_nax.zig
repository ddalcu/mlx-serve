// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
const std = @import("std");
const env = @import("../../../env.zig");
const kernel_text = @import("../../../mlx/kernels.zig");
const kernelSource = kernel_text.source;
const mlx = @import("../../../mlx/ffi.zig");
const device_mod = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");
const fp4 = @import("../../quant/fp4.zig");

/// The gathers' shared header, after the one fp4 scale decode its `Fp4Q` reads.
pub const NAX_HEADER = fp4.SCALE_HEADER ++ kernelSource("kernels/moe/gather_qmm_nax_header.metal");
/// The integer scan also feeds portable decode kernels on pre-NAX GPUs.
pub const SCAN_HEADER = "#define MLXSERVE_TILE_SCAN_ONLY\n" ++ kernelSource("kernels/moe/gather_qmm_nax_header.metal") ++ "\n" ++ kernel_text.tg1024_header;
pub const SCAN_SOURCE = kernelSource("kernels/moe/gather_qmm_nax_scan.metal") ++ kernel_text.tg1024_tail;

pub const Plan = struct { sched: enum { seg, db }, bm: c_int, bk: c_int, gx: c_int, pad: c_int, mx_regs: bool = false };
/// `mx`: an FP4 bank (uint8 scales, no biases: e8m0 per 32 for MXFP4, e4m3 per 16 for NVFP4) instead of affine.
const CanaryKey = struct { plan: Plan, bits: u32, group: u32, align_n: bool, align_k: bool, mx: bool };
const MmKey = struct { rows: c_int, n: c_int, k: c_int, max_tiles: c_int, plan: Plan, bits: u32, group: u32, mx: bool, mapped: bool = false, paired: bool = false, weighted: bool = false, limit: u32 = 0, esc: u32 = 0 };
var scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mapped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var paired_kernel: ?mlx.mlx_fast_metal_kernel = null;
var canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var mapped_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var paired_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var weighted_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var engaged_logged = false;
var mapped_engaged_logged = false;
var paired_engaged_logged = false;

/// For short expert runs the two 32-wide groups feed the matrix unit from registers.
/// For longer runs only the mapped gate/up benefits from a deeper K step.
pub fn mxPromptPlan(rows: c_int, experts: c_int, k: c_int, n: c_int, mapped: bool, dev: device_mod.Device) Plan {
    const bank = if (mapped) k == 5120 and n == 4608 else k == 2304 and n == 5120;
    if (bank and experts == 384 and dev.gen == 17 and dev.dies == 2 and dev.nax and env.notOff(.MLX_SERVE_MXFP4_PROMPT_TILES)) {
        if (rows >= 2 * experts and rows <= 40 * experts)
            return .{ .sched = .db, .bm = if (rows < 16 * experts) 32 else 64, .bk = 64, .gx = 4, .pad = 0, .mx_regs = true };
        if (mapped and rows >= 52 * experts and rows < 72 * experts)
            return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
        if (mapped and rows >= 72 * experts and rows < 120 * experts)
            return .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 0 };
        if (mapped and rows >= 120 * experts and rows <= 128 * experts)
            return .{ .sched = .seg, .bm = 160, .bk = 128, .gx = 16, .pad = 0 };
    }
    return plan(rows, experts, k, n, false);
}

/// Tile configuration by mean rows per expert and K. The 96+-row rungs are ours: oMLX's
/// seg tiles were measured against mlx 0.32.2, whose sorted kernel masked whole row blocks;
/// 0.32.3 schedules row tiles itself and the plain db 96-row tile-on-x layout is the one
/// that still beats it. The paired gate/up kernel keeps seg 128.
pub fn plan(rows: c_int, experts: c_int, k: c_int, n: c_int, paired: bool) Plan {
    if (@rem(k, 64) != 0 or @rem(n, 64) != 0) return .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    const per_expert = @divTrunc(rows, @max(experts, 1));
    // A prompt's few rows an expert (a replay's 128 rows over 384 experts): the weight reads bound it, so the
    // smallest tile wastes the least tensor work.
    if (per_expert < 4) return .{ .sched = .db, .bm = 32, .bk = 64, .gx = 0, .pad = 0 };
    if (per_expert < 36 or (k < 1024 and per_expert < 120)) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    if (k < 1024 and paired) return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
    if (k >= 1024 and per_expert < 48) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 };
    if (k < 1024 or per_expert < 96 or !paired) return .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 };
    return .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 };
}

fn supported(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, row_map: ?mlx.mlx_array, prompt: bool) bool {
    if (x.ctx == null or w.ctx == null or sc.ctx == null or idx.ctx == null) return false;
    if (mx) {
        if (bits != 4 or (group != 32 and group != 16) or bi.ctx != null or mlx.mlx_array_dtype(sc) != .uint8) return false;
    } else {
        if (bi.ctx == null) return false;
        if (bits != 2 and bits != 3 and bits != 4 and bits != 8) return false;
        if (group != 32 and group != 64 and group != 128) return false;
        if (mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16 or mlx.mlx_array_ndim(bi) != 3) return false;
        if (!std.mem.eql(c_int, mlx.getShape(sc), mlx.getShape(bi))) return false;
    }
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(idx) != .uint32) return false;
    if (mlx.mlx_array_ndim(x) != 3 or mlx.mlx_array_ndim(w) != 3 or mlx.mlx_array_ndim(sc) != 3 or mlx.mlx_array_ndim(idx) != 1) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    const ids = mlx.getShape(idx);
    if (xs[1] != 1 or xs[2] <= 0 or @rem(xs[2], 32) != 0 or @rem(xs[2], @as(c_int, @intCast(group))) != 0) return false;
    if (row_map) |map| {
        if (map.ctx == null or mlx.mlx_array_dtype(map) != .uint32 or mlx.mlx_array_ndim(map) != 1 or mlx.getShape(map)[0] != ids[0]) return false;
        if (@as(i64, xs[0]) * xs[2] >= std.math.maxInt(u32)) return false;
    } else if (xs[0] != ids[0]) return false;
    if (ws[0] <= 0 or ws[0] > 2048 or ws[1] <= 0 or @rem(ws[1], 32) != 0 or @as(i64, ws[2]) * 32 != @as(i64, xs[2]) * bits) return false;
    // Take only the calls MLX sends to its sorted row-block kernel (`B >= 16 && B / E >= 4`,
    // quantized.cpp GatherQMM::eval_gpu); below that it runs gather_qmv, which sums in another
    // order, and MTP verify rounds must keep its bits. A prompt (`prompt`) keeps no such bits: any 16 rows.
    if (ids[0] < 16 or (!prompt and @divTrunc(ids[0], ws[0]) < 4)) return false;
    return ss[0] == ws[0] and ss[1] == ws[1] and ss[2] == @divTrunc(xs[2], @as(c_int, @intCast(group)));
}

fn kernel(scan: bool) !mlx.mlx_fast_metal_kernel {
    if (scan) {
        if (scan_kernel) |v| return v;
    } else {
        if (mm_kernel) |v| return v;
    }
    const in_names_scan = [_][*:0]const u8{ "idx", "params" };
    const out_names_scan = [_][*:0]const u8{ "tiles", "tile_count" };
    const in_names_mm = [_][*:0]const u8{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" };
    const out_names_mm = [_][*:0]const u8{"y"};
    const in_vec = if (scan) mlx.mlx_vector_string_new_data(&in_names_scan, in_names_scan.len) else mlx.mlx_vector_string_new_data(&in_names_mm, in_names_mm.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = if (scan) mlx.mlx_vector_string_new_data(&out_names_scan, out_names_scan.len) else mlx.mlx_vector_string_new_data(&out_names_mm, out_names_mm.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const value = if (scan)
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_tile_scan", in_vec, out_vec, SCAN_SOURCE, SCAN_HEADER, true, false)
    else
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_affine", in_vec, out_vec, kernelSource("kernels/moe/gather_qmm_nax.metal"), NAX_HEADER, true, false);
    if (value.ctx == null) return error.MetalKernelCompileFailed;
    if (scan) scan_kernel = value else mm_kernel = value;
    return value;
}

fn mapKernel(paired: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (paired) &paired_kernel else &mapped_kernel;
    if (slot.*) |v| return v;
    const names = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "row_wt" };
    const outs = [_][*:0]const u8{"y"};
    const ins_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(ins_vec);
    const outs_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(outs_vec);
    const header = NAX_HEADER ++ kernelSource("kernels/moe/gather_qmm_nax_mapped_header.metal");
    const value = mlx.mlx_fast_metal_kernel_new(if (paired) "msv_gqmm_affine_pair" else "msv_gqmm_affine_map", ins_vec, outs_vec, kernelSource("kernels/moe/gather_qmm_nax_mapped.metal"), header, true, false);
    if (value.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = value;
    return value;
}

pub const Tiles = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,
    max_tiles: c_int,

    pub fn deinit(self: Tiles) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
    }
};

/// The expert-run tile pre-pass both matmul kernels read. Configs are built per call: their
/// output shapes carry the row count, so a cache keyed on it grew with every prompt length.
pub fn scanTiles(idx: mlx.mlx_array, m: c_int, e: c_int, bm: c_int, s: mlx.mlx_stream) !Tiles {
    const max_tiles = @divTrunc(m + bm - 1, bm) + @min(e, m);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const tile_shape = [_]c_int{max_tiles * 4};
    const one = [_]c_int{1};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &tile_shape, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAXE", 2048));
    const params = mlx.mlx_array_new_data(&[_]c_int{ m, e, max_tiles }, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const inputs = [_]mlx.mlx_array{ idx, params };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try kernel(true), in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 2) return error.MetalKernelBadOutputCount;
    const tiles = try outputAt(outs, 0);
    errdefer _ = mlx.mlx_array_free(tiles);
    return .{ .tiles = tiles, .count = try outputAt(outs, 1), .max_tiles = max_tiles };
}

var mm_configs = @import("../../../mlx/kernel_cache.zig").QsaCfgCache(MmKey, 1){};

/// Gate/up and down alternate every layer. Borrow until the next launch.
fn mmConfig(key: MmKey) !mlx.mlx_fast_metal_kernel_config {
    // Each register step reads 64 weights and both adjacent E8M0 bytes without a tail mask.
    if (key.plan.mx_regs and (!key.mx or key.bits != 4 or key.group != 32 or key.paired or
        key.plan.sched != .db or key.plan.bk != 64 or (key.plan.bm != 32 and key.plan.bm != 64) or @mod(key.k, 64) != 0 or @mod(key.n, 64) != 0))
        return error.InvalidMxRegisterPlan;
    if (mm_configs.get(key)) |hit| return hit[0];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ key.rows, 1, key.n };
    const cols = @divTrunc((if (key.paired) key.n * 2 else key.n) + 63, 64);
    const grid_x = if (key.plan.gx > 0) key.plan.gx else cols;
    const grid_y = if (key.plan.gx > 0) @divTrunc(key.max_tiles + key.plan.gx - 1, key.plan.gx) * cols else key.max_tiles;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x * 32, grid_y * 2, @divTrunc(key.plan.bm, 32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, @divTrunc(key.plan.bm, 32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(key.group)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(key.bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MX", @intFromBool(key.mx)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "MX_REGS", key.plan.mx_regs));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCHED", if (key.plan.sched == .db) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_N", @rem((if (key.paired) key.n * 2 else key.n), 64) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_K", @rem(key.k, key.plan.bk) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", key.plan.bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", key.plan.bk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GX", key.plan.gx));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAD", key.plan.pad));
    if (key.mapped) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPI", if (key.paired) 1 + @as(c_int, @intCast(key.limit)) else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ESC", @intCast(key.esc)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "WEIGHTED", key.weighted));
    }
    mm_configs.put(key, .{cfg});
    return cfg;
}

/// `limit`: a `swiglu_limit` the epilogue clamps at (whole numbers; 0 = none). `up_off`: the up rows' offset in an
/// expert of a bank fused along its rows (gate rows, then up rows; `w` is then the gate's bank too), else 0.
/// `scales`: the per-expert gate / up scales the epilogue applies (`ExpertScales`).
const Pair = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array = .{ .ctx = null }, limit: u32 = 0, up_off: c_int = 0, scales: ExpertScales = .{} };

/// Per-expert scales `[E]` in x's dtype (ModelOpt NVFP4's global `weight_scale_2`) on the paired kernel's two products:
/// `gate` multiplies the gate before the SiLU (and before a clamp), `up` the up before a clamp, each product rounded
/// to x's dtype first and the scaled value rounded again, as the split path's `scaleExperts` multiply and the fp4
/// decode kernel's GSCALE / USCALE do. Null = none (an MXFP4 bank, or ModelOpt's up scale riding the scores).
pub const ExpertScales = struct {
    gate: ?mlx.mlx_array = null,
    up: ?mlx.mlx_array = null,

    fn bits(self: ExpertScales) u32 {
        return @as(u32, @intFromBool(self.gate != null)) | (@as(u32, @intFromBool(self.up != null)) << 1);
    }

    /// Each scale an `[experts]` vector of `dt`, at least 8 long (MLX binds a shorter array in `constant`).
    fn fits(self: ExpertScales, experts: c_int, dt: mlx.mlx_dtype) bool {
        inline for (.{ self.gate, self.up }) |o| if (o) |a| {
            if (a.ctx == null or mlx.mlx_array_dtype(a) != dt or mlx.mlx_array_ndim(a) != 1 or mlx.getShape(a)[0] != experts or experts < 8) return false;
        };
        return true;
    }
};

/// An MXFP4 bank has no biases; the kernel signature still binds the slot. 16
/// elements: MLX binds an array under 8 in `constant`, not `device`.
var no_bias: mlx.mlx_array = .{ .ctx = null };
pub fn biasArg(bi: mlx.mlx_array) mlx.mlx_array {
    if (bi.ctx != null) return bi;
    if (no_bias.ctx == null) no_bias = mlx.mlx_array_new_data(&@as([16]u16, @splat(0)), &[_]c_int{16}, 1, .bfloat16);
    return no_bias;
}

var no_wt: mlx.mlx_array = .{ .ctx = null };
pub fn wtArg(wt: mlx.mlx_array) mlx.mlx_array {
    if (wt.ctx != null) return wt;
    if (no_wt.ctx == null) no_wt = mlx.mlx_array_new_data(&@as([16]f32, @splat(0)), &[_]c_int{16}, 1, .float32);
    return no_wt;
}

fn launchMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pair: ?Pair, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    return launchMappedWithTiles(x, row_map, w, sc, bi, idx, pair, null, bits, group, mx, p, s);
}

fn launchMappedWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pair: ?Pair, pre_tiles: ?Tiles, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = mlx.getShape(idx)[0];
    const e = ws[0];
    const up_off: c_int = if (pair) |v| v.up_off else 0;
    const n = ws[1] - up_off;
    const k = xs[2];
    var own_tiles: ?Tiles = null;
    defer if (own_tiles) |t| t.deinit();
    const t = pre_tiles orelse blk: {
        own_tiles = try scanTiles(idx, m, e, p.bm, s);
        break :blk own_tiles.?;
    };
    const params = mlx.mlx_array_new_data(&[_]c_int{ if (pair != null) n * 2 else n, k, up_off }, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const pw = if (pair) |v| v.w else w;
    const ps = if (pair) |v| v.sc else sc;
    const pb = if (pair) |v| v.bi else bi;
    const sigtab = if (pair) |v| v.sigtab else biasArg(.{ .ctx = null }); // unread without a pair
    const esc: ExpertScales = if (pair) |v| v.scales else .{};
    const row_wt: mlx.mlx_array = if (pair) |v| v.row_wt else .{ .ctx = null };
    // An absent scale binds the sigmoid table (a bf16 array past `constant`'s size); ESC keeps it unread.
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), pw, ps, biasArg(pb), t.tiles, t.count, params, sigtab, row_map, esc.gate orelse sigtab, esc.up orelse sigtab, wtArg(row_wt) };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx, .mapped = true, .paired = pair != null, .limit = if (pair) |v| v.limit else 0, .esc = esc.bits(), .weighted = row_wt.ctx != null });
    return applyOne(try mapKernel(pair != null), &inputs, cfg, s);
}

fn applyOne(k: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, s: mlx.mlx_stream) !mlx.mlx_array {
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 1) return error.MetalKernelBadOutputCount;
    return outputAt(outs, 0);
}

fn outputAt(vec: mlx.mlx_vector_array, index: usize) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, vec, index));
    return out;
}

fn launch(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    return launchWithTiles(x, w, sc, bi, idx, null, bits, group, mx, p, s);
}

fn launchWithTiles(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = xs[0];
    const e = ws[0];
    const n = ws[1];
    const k = xs[2];
    var own_tiles: ?Tiles = null;
    defer if (own_tiles) |t| t.deinit();
    const t = pre_tiles orelse blk: {
        own_tiles = try scanTiles(idx, m, e, p.bm, s);
        break :blk own_tiles.?;
    };
    const params = mlx.mlx_array_new_data(&[_]c_int{ n, k }, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), t.tiles, t.count, params };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx });
    return applyOne(try kernel(false), &inputs, cfg, s);
}

fn canaryCounts(key: CanaryKey) [8]u32 {
    // Keep 340 rows, with a full tile and a tail even for the 160-row MXFP4 plan.
    if (key.mx and key.plan.bm == 160) return .{ 38, 0, 5, 33, 64, 17, 172, 11 };
    return .{ 70, 0, 5, 33, 64, 17, 140, 11 };
}

fn canary(key: CanaryKey, s: mlx.mlx_stream) !bool {
    const counts = canaryCounts(key);
    const rows: c_int = 340;
    const n: c_int = if (key.align_n) 128 else 96;
    const k: c_int = if (key.align_k) 256 else if (key.plan.bk == 128) 320 else 160;
    const w_shape = [_]c_int{ 8, n, k };
    const x_shape = [_]c_int{ rows, 1, k };
    var random_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(random_key);
    try mlx.check(mlx.mlx_random_key(&random_key, 0x2267));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &w_shape, 3, .bfloat16, 0, 0.05, random_key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(key.group)), mlx.mlx_optional_int.some(@intCast(key.bits)), modeName(key.mx, key.group), .{}, s));
    const w = try outputAt(q, 0);
    defer _ = mlx.mlx_array_free(w);
    const sc = try outputAt(q, 1);
    defer _ = mlx.mlx_array_free(sc);
    const bi: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(q, 2);
    defer if (bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
    };
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &x_shape, 3, .bfloat16, 0, 0.5, random_key, s));
    var ids_data: [rows]u32 = undefined;
    var pos: usize = 0;
    for (counts, 0..) |count, expert| {
        for (0..count) |_| {
            ids_data[pos] = @intCast(expert);
            pos += 1;
        }
    }
    const ids_shape = [_]c_int{rows};
    const ids = mlx.mlx_array_new_data(&ids_data, &ids_shape, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const got = try launch(x, w, sc, bi, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(got);
    // Stock NAX reads stale activations in a K tail: compare against a dequantized fp32 product there.
    if (@rem(k, 64) != 0) return floatReferenceClose(got, x, w, sc, bi, ids, key.bits, key.group, key.mx, s);
    const ref = try stockGather(x, w, sc, bi, ids, key.bits, key.group, key.mx, s);
    defer _ = mlx.mlx_array_free(ref);
    return arraysEqual(got, ref, s);
}

fn stockGather(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, ids: mlx.mlx_array, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    var ref = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_gather_qmm(&ref, x, w, sc, bi, .{}, ids, true, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(@intCast(bits)), modeName(mx, group), .{ .ctx = null }, true, s));
    return ref;
}

/// `got` against a dequantized fp32 gather-matmul, within 1/64 of the reference's peak.
fn floatReferenceClose(got: mlx.mlx_array, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, ids: mlx.mlx_array, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream) !bool {
    var wd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wd);
    try mlx.check(mlx.mlx_dequantize(&wd, w, sc, bi, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(@intCast(bits)), modeName(mx, group), .{}, .{ .value = .float32, .has_value = true }, s));
    var gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gathered);
    try mlx.check(mlx.mlx_take_axis(&gathered, wd, ids, 0, s));
    var transposed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(transposed);
    const axes = [_]c_int{ 0, 2, 1 };
    try mlx.check(mlx.mlx_transpose_axes(&transposed, gathered, &axes, 3, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_matmul(&ref, xf, transposed, s));
    return withinPeak(got, ref, s);
}

/// max |got - ref| within 1/64 of ref's peak.
fn withinPeak(got: mlx.mlx_array, ref: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var gotf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gotf);
    try mlx.check(mlx.mlx_astype(&gotf, got, .float32, s));
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_subtract(&delta, gotf, ref, s));
    var abs_delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_delta);
    try mlx.check(mlx.mlx_abs(&abs_delta, delta, s));
    var max_delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(max_delta);
    try mlx.check(mlx.mlx_max(&max_delta, abs_delta, false, s));
    var abs_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_ref);
    try mlx.check(mlx.mlx_abs(&abs_ref, ref, s));
    var max_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(max_ref);
    try mlx.check(mlx.mlx_max(&max_ref, abs_ref, false, s));
    var err: f32 = 0;
    var scale: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&err, max_delta));
    try mlx.check(mlx.mlx_array_item_float32(&scale, max_ref));
    return std.math.isFinite(err) and err <= scale / 64;
}

/// An FP4 bank is MXFP4 at group 32 (e8m0 scales) or NVFP4 at group 16 (e4m3 scales).
fn modeName(mx: bool, group: u32) [*:0]const u8 {
    return if (!mx) "affine" else if (group == 16) "nvfp4" else "mxfp4";
}

fn armed(key: CanaryKey, s: mlx.mlx_stream) bool {
    if (canaries.get(key)) |ok| return ok;
    // The canary runs inside a prefill forward: an error an earlier op latched belongs to
    // that forward and must reach its `checkError`, so drop only a latch the canary raised.
    const had_error = mlx.errorPending();
    const ok = canary(key, s) catch blk: {
        mlx.dropLatchedErrorUnless(had_error);
        break :blk false;
    };
    canaries.put(std.heap.c_allocator, key, ok) catch return false;
    if (!ok) log.warn("[gather-nax] disabled for {d}-bit group={d} {s} bm={d} bk={d} aligned-N={any} aligned-K={any}: canary mismatch\n", .{ key.bits, key.group, @tagName(key.plan.sched), key.plan.bm, key.plan.bk, key.align_n, key.align_k });
    return ok;
}

/// Sorted rhs indices must be one contiguous run per expert.
pub fn sortedGather(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGather` for a prompt's rows, which keep no stock kernel's bits: it also takes calls of under four rows an
/// expert, which MLX would run as one gather_qmv a row (each row reading its experts' weights again).
pub fn sortedGatherPrompt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGatherPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGatherPromptWithTiles(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

/// Checks whether a bank matches the NAX sorted-gather prompt kernel's dtypes and geometry.
pub fn promptSupported(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, row_map: ?mlx.mlx_array) bool {
    return supported(x, w, sc, bi, idx, bits, group, mx, row_map, true);
}

fn sortedGatherAt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, null, prompt)) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const p = if (prompt and mx and bits == 4 and group == 32)
        mxPromptPlan(xs[0], ws[0], xs[2], ws[1], false, device_mod.device())
    else
        plan(xs[0], ws[0], xs[2], ws[1], false);
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == p.bm) pre_tiles else null;
    const out = try launchWithTiles(x, w, sc, bi, idx, use_tiles, bits, group, mx, p, s);
    if (!engaged_logged) {
        engaged_logged = true;
        log.info("[gather-nax] engaged: {s} bm={d} bk={d} M={d} E={d} N={d} K={d} {s}\n", .{ @tagName(p.sched), p.bm, p.bk, xs[0], ws[0], ws[1], xs[2], modeName(mx, group) });
    }
    return out;
}

fn arraysEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn expectBitEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !void {
    try std.testing.expect(try arraysEqual(a, b, s));
}

fn canaryMapped(key: CanaryKey, paired: bool, weighted: bool, s: mlx.mlx_stream) !bool {
    const rows: c_int = 340;
    const tokens: c_int = 97;
    const experts: c_int = 8;
    const n: c_int = if (key.align_n) 128 else 96;
    const k: c_int = if (key.align_k) 256 else if (key.plan.bk == 128) 320 else 160;
    var random_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(random_key);
    try mlx.check(mlx.mlx_random_key(&random_key, 0x2267));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, random_key, s));
    const counts = canaryCounts(key);
    var ids_data: [rows]u32 = undefined;
    var map_data: [rows]u32 = undefined;
    var wt_data: [rows]f32 = undefined;
    var pos: usize = 0;
    for (counts, 0..) |count, expert| {
        for (0..count) |_| {
            ids_data[pos] = @intCast(expert);
            map_data[pos] = @intCast((pos * 7 + 3) % tokens);
            wt_data[pos] = 0.15 + @as(f32, @floatFromInt((pos * 19 + 5) % 97)) * 0.02;
            pos += 1;
        }
    }
    const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const map = mlx.mlx_array_new_data(&map_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(map);
    const row_wt: mlx.mlx_array = if (weighted) mlx.mlx_array_new_data(&wt_data, &[_]c_int{rows}, 1, .float32) else .{ .ctx = null };
    defer if (row_wt.ctx != null) {
        _ = mlx.mlx_array_free(row_wt);
    };
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_take_axis(&x_rep, x, map, 0, s));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.05, random_key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    const group = mlx.mlx_optional_int.some(@intCast(key.group));
    const bits = mlx.mlx_optional_int.some(@intCast(key.bits));
    try mlx.check(mlx.mlx_quantize(&q, wf, group, bits, modeName(key.mx, key.group), .{}, s));
    const w = try outputAt(q, 0);
    defer _ = mlx.mlx_array_free(w);
    const sc = try outputAt(q, 1);
    defer _ = mlx.mlx_array_free(sc);
    const bi: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(q, 2);
    defer if (bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
    };
    const gate_ref = try launch(x_rep, w, sc, bi, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(gate_ref);
    if (!paired) {
        const got = try launchMapped(x, map, w, sc, bi, ids, null, key.bits, key.group, key.mx, key.plan, s);
        defer _ = mlx.mlx_array_free(got);
        return arraysEqual(got, gate_ref, s);
    }
    const two = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(two);
    var two_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(two_bf16);
    try mlx.check(mlx.mlx_astype(&two_bf16, two, .bfloat16, s));
    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_multiply(&uf, wf, two_bf16, s));
    var uq = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(uq);
    try mlx.check(mlx.mlx_quantize(&uq, uf, group, bits, modeName(key.mx, key.group), .{}, s));
    const uw = try outputAt(uq, 0);
    defer _ = mlx.mlx_array_free(uw);
    const us = try outputAt(uq, 1);
    defer _ = mlx.mlx_array_free(us);
    const ub: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(uq, 2);
    defer if (ub.ctx != null) {
        _ = mlx.mlx_array_free(ub);
    };
    const up_ref = try launch(x_rep, uw, us, ub, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(up_ref);
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    const got = try launchMapped(x, map, w, sc, bi, ids, .{ .w = uw, .sc = us, .bi = ub, .sigtab = sigtab, .row_wt = row_wt }, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(got);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate_ref, s));
    try mlx.check(mlx.mlx_multiply(&act, gate_ref, sig, s));
    try mlx.check(mlx.mlx_multiply(&ref, act, up_ref, s));
    if (!weighted) return arraysEqual(got, ref, s);
    var wt3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt3);
    try mlx.check(mlx.mlx_reshape(&wt3, row_wt, &[_]c_int{ rows, 1, 1 }, 3, s));
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_multiply(&ref_f32, ref, wt3, s));
    var ref_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_bf16);
    try mlx.check(mlx.mlx_astype(&ref_bf16, ref_f32, .bfloat16, s));
    return arraysEqual(got, ref_bf16, s);
}

fn armedMapped(key: CanaryKey, paired: bool, weighted: bool, s: mlx.mlx_stream) bool {
    const cache = if (!paired) &mapped_canaries else if (weighted) &weighted_canaries else &paired_canaries;
    if (cache.get(key)) |ok| return ok;
    const had_error = mlx.errorPending();
    const ok = canaryMapped(key, paired, weighted, s) catch blk: {
        mlx.dropLatchedErrorUnless(had_error);
        break :blk false;
    };
    cache.put(std.heap.c_allocator, key, ok) catch return false;
    if (ok and !paired and key.mx and key.group == 32 and (key.plan.mx_regs or key.plan.bk == 128))
        log.info("[gather-nax] MXFP4 prompt row map enabled regs={} bm={d} bk={d} gx={d}\n", .{ key.plan.mx_regs, key.plan.bm, key.plan.bk, key.plan.gx });
    if (!ok) log.warn("[gather-nax] {s} canary mismatch: {d}-bit group={d} {s} bm={d} bk={d}\n", .{ if (!paired) @as([]const u8, "mapped") else if (weighted) "weighted" else "paired", key.bits, key.group, @tagName(key.plan.sched), key.plan.bm, key.plan.bk });
    return ok;
}

fn mappedKey(x: mlx.mlx_array, w: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, paired: bool, prompt: bool) CanaryKey {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const rows = mlx.getShape(idx)[0];
    const p = if (prompt and !paired and mx and bits == 4 and group == 32)
        mxPromptPlan(rows, ws[0], xs[2], ws[1], true, device_mod.device())
    else
        plan(rows, ws[0], xs[2], ws[1], paired);
    return .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
}

pub fn sortedGatherMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGatherMapped` for a prompt's rows (`sortedGatherPrompt`).
pub fn sortedGatherMappedPrompt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGatherMappedPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGatherMappedPromptWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

fn sortedGatherMappedAt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, prompt)) return null;
    const key = mappedKey(x, w, idx, bits, group, mx, false, prompt);
    if (!armed(key, s) or !armedMapped(key, false, false, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == key.plan.bm) pre_tiles else null;
    const out = try launchMappedWithTiles(x, row_map, w, sc, bi, idx, null, use_tiles, bits, group, mx, key.plan, s);
    if (!mapped_engaged_logged) {
        mapped_engaged_logged = true;
        log.info("[gather-nax] row map engaged: M={d} E={d} N={d} K={d} {s}\n", .{ mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2], modeName(mx, group) });
    }
    return out;
}

fn validWt(row_wt: ?mlx.mlx_array, idx: mlx.mlx_array) bool {
    const wt = row_wt orelse return true;
    return wt.ctx != null and mlx.mlx_array_dtype(wt) == .float32 and mlx.mlx_array_ndim(wt) == 1 and mlx.getShape(wt)[0] == mlx.getShape(idx)[0];
}

pub fn sortedGateUp(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGateUp` for non-verify calls with under four rows an expert (`sortedGatherPrompt`).
pub fn sortedGateUpPrompt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGateUpPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGateUpPromptWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

var scaled_engaged_logged = false;

/// `sortedGateUp` with each expert's own gate / up scale in the epilogue (`ExpertScales`): the two gathers, the
/// `scaleExperts` multiplies and the SwiGLU (clamped under `limit`) of the split path in one dispatch, bit for bit.
pub fn sortedGateUpScaled(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, scales: ExpertScales, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, scales, null, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGateUp` with per-row routing weights `row_wt` (`[M]` f32) multiplied into the rounded activation.
pub fn sortedGateUpWeighted(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, row_wt, null, 0, bits, group, mx, nax_available, false, s);
}

/// The paired gather over two banks with the per-expert scales `scales` and the per-row weights `row_wt` (null: none).
fn sortedGateUpAll(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, scales: ExpertScales, row_wt: ?mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, prompt) or !supported(x, up_w, up_sc, up_bi, idx, bits, group, mx, row_map, prompt)) return null;
    if (!std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(up_w)) or @rem(mlx.getShape(w)[1], 32) != 0) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != .bfloat16 or mlx.mlx_array_size(sigtab) != 65536) return null;
    if (!scales.fits(mlx.getShape(w)[0], mlx.mlx_array_dtype(x))) return null;
    if (!validWt(row_wt, idx)) return null;
    const weighted = row_wt != null;
    const key = mappedKey(x, w, idx, bits, group, mx, true, false);
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == key.plan.bm) pre_tiles else null;
    const out = try launchMappedWithTiles(x, row_map, w, sc, bi, idx, .{ .w = up_w, .sc = up_sc, .bi = up_bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit, .scales = scales }, use_tiles, bits, group, mx, key.plan, s);
    if (scales.bits() != 0) {
        if (!scaled_engaged_logged) {
            scaled_engaged_logged = true;
            log.info("[gather-nax] paired SwiGLU engaged with per-expert scales (gate={} up={} limit={d}): M={d} E={d} N={d} K={d} {s}\n", .{ scales.gate != null, scales.up != null, limit, mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2], modeName(mx, group) });
        }
    } else if (!paired_engaged_logged) {
        paired_engaged_logged = true;
        log.info("[gather-nax] paired SwiGLU engaged: M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2] });
    }
    return out;
}

/// `sortedGateUp` over one bank `[E, 2 n, K]` holding each expert's gate rows then its up rows, for a prompt's rows
/// (`sortedGatherPrompt`): `[M, 1, n]`, the SwiGLU of the two products.
pub fn sortedGateUpFused(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpFusedWithWt(x, row_map, w, sc, bi, idx, sigtab, null, limit, bits, group, mx, nax_available, s);
}

/// `sortedGateUpFused` with per-row routing weights `row_wt` (`[M]` f32) multiplied into the rounded activation.
pub fn sortedGateUpFusedWeighted(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpFusedWithWt(x, row_map, w, sc, bi, idx, sigtab, row_wt, limit, bits, group, mx, nax_available, s);
}

fn sortedGateUpFusedWithWt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: ?mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, true)) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != .bfloat16 or mlx.mlx_array_size(sigtab) != 65536) return null;
    if (!validWt(row_wt, idx)) return null;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(x);
    if (@rem(ws[1], 64) != 0) return null;
    const n = @divExact(ws[1], 2);
    const weighted = row_wt != null;
    const p = fusedPlan(mlx.getShape(idx)[0], ws[0], xs[2], n, bits, group, weighted, device_mod.device());
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(n, 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, .{ .w = w, .sc = sc, .bi = bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit, .up_off = n }, bits, group, mx, p, s);
    if (!paired_engaged_logged) {
        paired_engaged_logged = true;
        log.info("[gather-nax] paired SwiGLU engaged (fused bank): M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], ws[0], n, xs[2] });
    }
    return out;
}

fn fusedPlan(rows: c_int, experts: c_int, k: c_int, n: c_int, bits: u32, group: u32, weighted: bool, dev: device_mod.Device) Plan {
    if (weighted and experts == 384 and k == 5120 and n == 2304 and
        (bits == 2 or bits == 3) and (group == 64 or group == 128) and dev.gen == 17 and dev.dies == 2)
    {
        if (rows == 3328 * 6 or rows == 4096 * 6)
            return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
        if (rows == 8192 * 6)
            return .{ .sched = .seg, .bm = if (bits == 2) 128 else 160, .bk = 128, .gx = 32, .pad = if (bits == 3 and group == 128) 8192 else 0 };
        const tail: c_int = if (bits == 3) 640 else 512;
        if (rows >= 256 * 6 and rows <= tail * 6)
            return .{ .sched = .db, .bm = 32, .bk = 64, .gx = 32, .pad = 0 };
    }
    return plan(rows, experts, k, n, true);
}

test "segmented NAX weighted affine gate/up on M5 Ultra" {
    const ultra: device_mod.Device = .{ .gen = 17, .dies = 2, .nax = true };
    const rows = 4096 * 6;
    const old = plan(rows, 384, 5120, 2304, true);
    for ([_]u32{ 2, 3 }) |bits| for ([_]u32{ 64, 128 }) |group| {
        try std.testing.expectEqualDeep(Plan{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 }, fusedPlan(3328 * 6, 384, 5120, 2304, bits, group, true, ultra));
        try std.testing.expectEqualDeep(Plan{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 }, fusedPlan(rows, 384, 5120, 2304, bits, group, true, ultra));
        const full = switch (bits) {
            2 => Plan{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 0 },
            else => Plan{ .sched = .seg, .bm = 160, .bk = 128, .gx = 32, .pad = if (group == 128) 8192 else 0 },
        };
        try std.testing.expectEqualDeep(full, fusedPlan(rows * 2, 384, 5120, 2304, bits, group, true, ultra));
        for ([_]c_int{ 256, 468, 512 }) |m|
            try std.testing.expectEqualDeep(Plan{ .sched = .db, .bm = 32, .bk = 64, .gx = 32, .pad = 0 }, fusedPlan(m * 6, 384, 5120, 2304, bits, group, true, ultra));
        for ([_]c_int{ 596, 597, 640 }) |m| {
            const expected = if (bits == 3) Plan{ .sched = .db, .bm = 32, .bk = 64, .gx = 32, .pad = 0 } else plan(m * 6, 384, 5120, 2304, true);
            try std.testing.expectEqualDeep(expected, fusedPlan(m * 6, 384, 5120, 2304, bits, group, true, ultra));
        }
        for ([_]c_int{ 128, 641, 2048, 3327, 3329, 8191 }) |m|
            try std.testing.expectEqualDeep(plan(m * 6, 384, 5120, 2304, true), fusedPlan(m * 6, 384, 5120, 2304, bits, group, true, ultra));
    };
    try std.testing.expectEqualDeep(old, fusedPlan(rows, 384, 5120, 2304, 3, 64, true, .{ .gen = 17, .nax = true }));
    try std.testing.expectEqualDeep(old, fusedPlan(rows, 384, 5120, 2304, 4, 64, true, ultra));
    try std.testing.expectEqualDeep(old, fusedPlan(rows, 384, 5120, 2304, 2, 64, false, ultra));
}

fn requireNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or !@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
}

/// A kernel failure is its test's: name it and drop its latch, or the next test inherits it.
fn dropOwnLatch() void {
    var buf: [512]u8 = undefined;
    if (mlx.takeError(&buf)) |msg| std.debug.print("[gather-nax] mlx: {s}\n", .{msg});
}

test "segmented NAX sorted gather: a failed canary keeps an earlier op's latch and drops its own" {
    try requireNax();
    const s = mlx.gpuStream();
    const key: CanaryKey = .{ .plan = plan(81920, 512, 2560, 640, false), .bits = 4, .group = 64, .align_n = true, .align_k = true, .mx = false };
    // `armed` caches the failed verdict; forget it so later tests run the real canary.
    defer _ = canaries.remove(key);
    defer mlx.armLatchingFaultForTest(0);

    _ = canaries.remove(key);
    mlx.latchErrorForTest("earlier op in this forward");
    mlx.armLatchingFaultForTest(1);
    try std.testing.expect(!armed(key, s));
    var buf: [512]u8 = undefined;
    const msg = mlx.takeError(&buf) orelse return error.EarlierLatchLost;
    try std.testing.expect(std.mem.indexOf(u8, msg, "earlier op") != null);

    _ = canaries.remove(key);
    mlx.armLatchingFaultForTest(1);
    try std.testing.expect(!armed(key, s));
    try std.testing.expect(mlx.latchingFaultFiredForTest());
    try std.testing.expect(!mlx.errorPending());
}

test "segmented NAX sorted gather planner selects measured shape classes" {
    const cases = [_]struct { rows: c_int, experts: c_int, k: c_int, n: c_int, paired: bool = false, want: Plan }{
        .{ .rows = 81920, .experts = 512, .k = 2560, .n = 640, .want = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 } },
        .{ .rows = 81920, .experts = 512, .k = 2560, .n = 640, .paired = true, .want = .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 } },
        .{ .rows = 65536, .experts = 256, .k = 2048, .n = 4096, .want = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 } },
        .{ .rows = 65536, .experts = 256, .k = 4096, .n = 2048, .paired = true, .want = .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 } },
        .{ .rows = 81920, .experts = 512, .k = 640, .n = 2560, .want = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 } },
        .{ .rows = 33010, .experts = 512, .k = 2560, .n = 640, .want = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 } },
        .{ .rows = 16384, .experts = 512, .k = 2560, .n = 640, .want = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 } },
        .{ .rows = 129, .experts = 8, .k = 96, .n = 64, .want = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 } },
    };
    for (cases) |case| try std.testing.expectEqualDeep(case.want, plan(case.rows, case.experts, case.k, case.n, case.paired));
}

test "segmented NAX sorted gather matches MLX on ragged expert runs" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const rows: c_int = 129;
    const experts: c_int = 8;
    const n: c_int = 64;
    const k: c_int = 128;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0x2267));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    const w_shape = [_]c_int{ experts, n, k };
    try mlx.check(mlx.mlx_random_normal(&wf, &w_shape, 3, .bfloat16, 0, 0.05, key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&w, q, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, q, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, q, 2));
    const x_shape = [_]c_int{ rows, 1, k };
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &x_shape, 3, .bfloat16, 0, 0.5, key, s));
    var idx_data: [rows]u32 = undefined;
    for (&idx_data, 0..) |*v, i| v.* = if (i < 70) 0 else if (i < 75) 2 else if (i < 108) 3 else if (i < 125) 5 else 7;
    const idx_shape = [_]c_int{rows};
    const idx = mlx.mlx_array_new_data(&idx_data, &idx_shape, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const got = (try sortedGather(x, w, sc, bi, idx, 4, 64, false, true, s)) orelse return error.KernelDeclinedCanary;
    defer _ = mlx.mlx_array_free(got);
    const ref = try stockGather(x, w, sc, bi, idx, 4, 64, false, s);
    defer _ = mlx.mlx_array_free(ref);
    try expectBitEqual(got, ref, s);
}

/// A top-k routing's sorted expert runs: 1 in 16 experts empty, 1 in 64 eight
/// times the mean, the rest flat; the remainder lands on the last expert.
fn skewedRouting(ids: []u32, experts: usize) void {
    var weight_sum: usize = 0;
    for (0..experts) |e| weight_sum += if (e % 16 == 5) 0 else if (e % 64 == 0) 8 else 1;
    var pos: usize = 0;
    for (0..experts) |e| {
        const weight: usize = if (e % 16 == 5) 0 else if (e % 64 == 0) 8 else 1;
        for (0..@min(ids.len * weight / weight_sum, ids.len - pos)) |_| {
            ids[pos] = @intCast(e);
            pos += 1;
        }
    }
    while (pos < ids.len) : (pos += 1) ids[pos] = @intCast(experts - 1);
}

fn testCase(rows: c_int, experts: c_int, n: c_int, k: c_int, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream) !void {
    errdefer dropOwnLatch();
    const alloc = std.testing.allocator;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    if (rows == 81920) {
        var pos: usize = 0;
        for (0..@intCast(experts)) |expert| {
            const count: usize = if (expert < 16) 0 else if (expert < 32) 320 else if (expert < 272) 150 else 170;
            for (0..@min(count, ids_data.len - pos)) |_| {
                ids_data[pos] = @intCast(expert);
                pos += 1;
            }
        }
        while (pos < ids_data.len) : (pos += 1) ids_data[pos] = @intCast(experts - 1);
    } else skewedRouting(ids_data, @intCast(experts));
    const ids_shape = [_]c_int{rows};
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &ids_shape, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const bank = try randomBank(experts, n, k, bits, group, mx, 0x2267, s);
    defer bank.deinit();
    const x_shape = [_]c_int{ rows, 1, k };
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &x_shape, 3, .bfloat16, 0, 0.5, bank.key, s));
    const got = (try sortedGather(x, bank.w, bank.sc, bank.bi, ids, bits, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(got);
    if (@rem(k, 64) != 0) {
        // Pinned stock NAX has the K-tail bug, so this arm uses fp32 dequantized matmul.
        try std.testing.expect(try floatReferenceClose(got, x, bank.w, bank.sc, bank.bi, ids, bits, group, mx, s));
        return;
    }
    // This pin includes MLX's sorted-row offset fix, so >32768 rows can use stock.
    const ref = try stockGather(x, bank.w, bank.sc, bank.bi, ids, bits, group, mx, s);
    defer _ = mlx.mlx_array_free(ref);
    try expectBitEqual(got, ref, s);
}

const Bank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    key: mlx.mlx_array,

    fn deinit(self: Bank) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        if (self.bi.ctx != null) _ = mlx.mlx_array_free(self.bi);
        _ = mlx.mlx_array_free(self.key);
    }
};

/// Quantized [experts, n, k] expert rows from a seeded normal draw; `key` is the draw's.
fn randomBank(experts: c_int, n: c_int, k: c_int, bits: u32, group: u32, mx: bool, seed: u64, s: mlx.mlx_stream) !Bank {
    var key = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.05, key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(@intCast(bits)), modeName(mx, group), .{}, s));
    const w = try outputAt(q, 0);
    errdefer _ = mlx.mlx_array_free(w);
    const sc = try outputAt(q, 1);
    errdefer _ = mlx.mlx_array_free(sc);
    const bi: mlx.mlx_array = if (mx) .{ .ctx = null } else try outputAt(q, 2);
    for ([_]mlx.mlx_array{ w, sc, bi }) |a| if (a.ctx != null) try mlx.check(mlx.mlx_array_eval(a));
    return .{ .w = w, .sc = sc, .bi = bi, .key = key };
}

test "dsv41 prefill segmented NAX sorted gather matches stock on ragged low-bit banks" {
    try requireNax();
    if (mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    for ([_]u32{ 2, 3 }) |bits| for ([_]u32{ 64, 128 }) |group| {
        try testCase(257, 16, 128, 512, bits, group, false, s);
    };
}

test "segmented NAX sorted gather matches stock across Flash Next and quantization shapes" {
    try requireNax();
    // Real Flash Next / MiMo bank shapes peak past 40 GB of Metal memory: `-Dslow-tests` only.
    if (!@import("build_options").slow_tests) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const cases = [_]struct { rows: c_int, experts: c_int, n: c_int, k: c_int, bits: u32, group: u32 }{
        .{ .rows = 81920, .experts = 512, .n = 640, .k = 2560, .bits = 4, .group = 64 },
        .{ .rows = 81920, .experts = 512, .n = 2560, .k = 640, .bits = 4, .group = 64 },
        .{ .rows = 33010, .experts = 512, .n = 64, .k = 128, .bits = 4, .group = 64 },
        .{ .rows = 2048, .experts = 32, .n = 64, .k = 128, .bits = 8, .group = 32 },
        .{ .rows = 2048, .experts = 32, .n = 96, .k = 256, .bits = 4, .group = 128 },
        .{ .rows = 4096, .experts = 32, .n = 96, .k = 96, .bits = 4, .group = 32 },
        // DeepSeek-V4.1-Flash iQ-MLX packs: 2/3-bit gate+up and 3-bit down banks at a 2048-row MoE call.
        .{ .rows = 12288, .experts = 384, .n = 4608, .k = 5120, .bits = 3, .group = 64 },
        .{ .rows = 12288, .experts = 384, .n = 4608, .k = 5120, .bits = 2, .group = 64 },
        .{ .rows = 12288, .experts = 384, .n = 5120, .k = 2304, .bits = 3, .group = 64 },
        .{ .rows = 2048, .experts = 32, .n = 96, .k = 160, .bits = 3, .group = 32 },
        .{ .rows = 2048, .experts = 32, .n = 96, .k = 160, .bits = 2, .group = 32 },
    };
    // A bank is drawn in f32: one past a Metal buffer cannot be built on this Mac.
    const max_buffer = mlx.maxBufferLength();
    for (cases) |case| {
        const drawn = @as(usize, @intCast(case.experts * case.n)) * @as(usize, @intCast(case.k)) * @sizeOf(f32);
        if (max_buffer != 0 and drawn > max_buffer) continue;
        try testCase(case.rows, case.experts, case.n, case.k, case.bits, case.group, false, s);
    }
}

test "segmented NAX sorted gather matches stock bit for bit on FP4 banks (MXFP4 MiMo shapes, NVFP4 Flash Next shapes)" {
    try requireNax();
    // Real Flash Next / MiMo bank shapes peak past 40 GB of Metal memory: `-Dslow-tests` only.
    if (!@import("build_options").slow_tests) return error.SkipZigTest;
    const s = mlx.gpuStream();
    // 65536 rows = an 8192-token top-8 chunk, past the 32768-row offset the stock kernel once overflowed.
    const cases = [_]struct { rows: c_int, experts: c_int, n: c_int, k: c_int, group: u32 }{
        .{ .rows = 65536, .experts = 256, .n = 2048, .k = 4096, .group = 32 },
        .{ .rows = 65536, .experts = 256, .n = 4096, .k = 2048, .group = 32 },
        .{ .rows = 2048, .experts = 32, .n = 64, .k = 128, .group = 32 },
        .{ .rows = 81920, .experts = 512, .n = 640, .k = 2560, .group = 16 },
        .{ .rows = 81920, .experts = 512, .n = 2560, .k = 640, .group = 16 },
        .{ .rows = 2048, .experts = 32, .n = 64, .k = 128, .group = 16 },
        .{ .rows = 4096, .experts = 32, .n = 96, .k = 96, .group = 16 },
    };
    for (cases) |c| try testCase(c.rows, c.experts, c.n, c.k, 4, c.group, true, s);
}

test "segmented NAX sorted gather row map and paired SwiGLU match composed projections" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const cases = [_]struct { tokens: c_int, bits: u32, group: u32, mx: bool = false }{
        .{ .tokens = 8192, .bits = 4, .group = 64 },
        .{ .tokens = 3301, .bits = 4, .group = 64 },
        .{ .tokens = 3301, .bits = 8, .group = 32 },
        .{ .tokens = 3301, .bits = 4, .group = 32, .mx = true },
        .{ .tokens = 3301, .bits = 4, .group = 16, .mx = true },
    };
    for (cases) |case| {
        const rows = case.tokens * 10;
        const experts: c_int = 512;
        const n: c_int = 640;
        const k: c_int = 2560;
        const alloc = std.testing.allocator;
        const ids_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(ids_data);
        const map_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(map_data);
        for (ids_data, map_data, 0..) |*id, *mapped, i| {
            const e = @min(@as(usize, @intCast(experts - 1)), (i * i / @as(usize, @intCast(rows))) * @as(usize, @intCast(experts)) / @as(usize, @intCast(rows)));
            id.* = @intCast(e);
            mapped.* = @intCast((i * 73 + 11) % @as(usize, @intCast(case.tokens)));
        }
        const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(row_map);
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 0x2267));
        var up_key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_key);
        try mlx.check(mlx.mlx_random_key(&up_key, 0x4521));
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ case.tokens, 1, k }, 3, .bfloat16, 0, 0.5, key, s));
        var x_rep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_rep);
        try mlx.check(mlx.mlx_take_axis(&x_rep, x, row_map, 0, s));
        var gate_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_f);
        var up_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up_f);
        const wshape = [_]c_int{ experts, n, k };
        try mlx.check(mlx.mlx_random_normal(&gate_f, &wshape, 3, .bfloat16, 0, 0.05, key, s));
        try mlx.check(mlx.mlx_random_normal(&up_f, &wshape, 3, .bfloat16, 0, 0.05, up_key, s));
        var gate_q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(gate_q);
        var up_q = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(up_q);
        const group = mlx.mlx_optional_int.some(@intCast(case.group));
        const bits = mlx.mlx_optional_int.some(@intCast(case.bits));
        try mlx.check(mlx.mlx_quantize(&gate_q, gate_f, group, bits, modeName(case.mx, case.group), .{}, s));
        try mlx.check(mlx.mlx_quantize(&up_q, up_f, group, bits, modeName(case.mx, case.group), .{}, s));
        const gw = try outputAt(gate_q, 0);
        defer _ = mlx.mlx_array_free(gw);
        const gs = try outputAt(gate_q, 1);
        defer _ = mlx.mlx_array_free(gs);
        const gb: mlx.mlx_array = if (case.mx) .{ .ctx = null } else try outputAt(gate_q, 2);
        defer if (gb.ctx != null) {
            _ = mlx.mlx_array_free(gb);
        };
        const uw = try outputAt(up_q, 0);
        defer _ = mlx.mlx_array_free(uw);
        const us = try outputAt(up_q, 1);
        defer _ = mlx.mlx_array_free(us);
        const ub: mlx.mlx_array = if (case.mx) .{ .ctx = null } else try outputAt(up_q, 2);
        defer if (ub.ctx != null) {
            _ = mlx.mlx_array_free(ub);
        };
        const plain_g = (try sortedGather(x_rep, gw, gs, gb, ids, case.bits, case.group, case.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(plain_g);
        const mapped_g = (try sortedGatherMapped(x, row_map, gw, gs, gb, ids, case.bits, case.group, case.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(mapped_g);
        try expectBitEqual(plain_g, mapped_g, s);
        const plain_u = (try sortedGather(x_rep, uw, us, ub, ids, case.bits, case.group, case.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(plain_u);
        const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
        const fused = (try sortedGateUp(x, row_map, gw, gs, gb, uw, us, ub, ids, sigtab, 0, case.bits, case.group, case.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(fused);
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        var act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_sigmoid(&sig, plain_g, s));
        try mlx.check(mlx.mlx_multiply(&act, plain_g, sig, s));
        try mlx.check(mlx.mlx_multiply(&ref, act, plain_u, s));
        try expectBitEqual(ref, fused, s);
        // A swiglu_limit of 1 clamps these magnitudes: the epilogue equals the clamp ops on the split gathers.
        const clamped = (try sortedGateUp(x, row_map, gw, gs, gb, uw, us, ub, ids, sigtab, 1, case.bits, case.group, case.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(clamped);
        const clamp_ref = try @import("../mlp/activations.zig").clampedSwiGLU(s, plain_g, plain_u, 1.0);
        defer _ = mlx.mlx_array_free(clamp_ref);
        try expectBitEqual(clamp_ref, clamped, s);
    }
}

test "segmented NAX sorted gather: sortedGateUpPrompt serves under 4 rows/expert bit-equal to mapped SwiGLU" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const tokens: c_int = 16;
    const rows: c_int = 128; // 0.5 rows/expert (< 4, so sortedGateUp declines while sortedGateUpPrompt engages bm=32)
    const experts: c_int = 256;
    const n: c_int = 128;
    const k: c_int = 256;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    skewedRouting(ids_data, @intCast(experts));
    const map_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(map_data);
    for (map_data, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % @as(usize, @intCast(tokens)));
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    const gate = try randomBank(experts, n, k, 4, 64, false, 0x3311, s);
    defer gate.deinit();
    const up = try randomBank(experts, n, k, 4, 64, false, 0x7722, s);
    defer up.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, gate.key, s));
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    try std.testing.expect((try sortedGateUp(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, 0, 4, 64, false, true, s)) == null);
    const got = (try sortedGateUpPrompt(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, 0, 4, 64, false, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(got);
    const pg = (try sortedGatherMappedPrompt(x, row_map, gate.w, gate.sc, gate.bi, ids, 4, 64, false, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(pg);
    const pu = (try sortedGatherMappedPrompt(x, row_map, up.w, up.sc, up.bi, ids, 4, 64, false, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(pu);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_sigmoid(&sig, pg, s));
    try mlx.check(mlx.mlx_multiply(&silu, pg, sig, s));
    try mlx.check(mlx.mlx_multiply(&ref, silu, pu, s));
    try expectBitEqual(ref, got, s);
}

test "segmented NAX sorted gather: a gate/up bank fused along its rows gives the paired kernel's bits" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const tokens: c_int = 700;
    const rows = tokens * 6;
    const experts: c_int = 32;
    const n: c_int = 256;
    const k: c_int = 1024;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    skewedRouting(ids_data, @intCast(experts));
    const map_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(map_data);
    for (map_data, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(tokens)));
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    for ([_]u32{ 2, 3 }) |bits| {
        const gate = try randomBank(experts, n, k, bits, 64, false, 0x2267, s);
        defer gate.deinit();
        const up = try randomBank(experts, n, k, bits, 64, false, 0x4521, s);
        defer up.deinit();
        var fused: [3]mlx.mlx_array = undefined;
        for ([_][2]mlx.mlx_array{ .{ gate.w, up.w }, .{ gate.sc, up.sc }, .{ gate.bi, up.bi } }, &fused) |pair, *o| {
            const v = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(o, v, 1, s));
            try mlx.check(mlx.mlx_array_eval(o.*));
        }
        defer for (fused) |f| {
            _ = mlx.mlx_array_free(f);
        };
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, gate.key, s));
        const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
        for ([_]u32{ 0, 10 }) |limit| {
            const want = (try sortedGateUp(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, limit, bits, 64, false, true, s)) orelse return error.KernelDeclinedTestShape;
            defer _ = mlx.mlx_array_free(want);
            const got = (try sortedGateUpFused(x, row_map, fused[0], fused[1], fused[2], ids, sigtab, limit, bits, 64, false, true, s)) orelse return error.KernelDeclinedTestShape;
            defer _ = mlx.mlx_array_free(got);
            try expectBitEqual(want, got, s);
        }
    }
}

/// The paired kernel with per-expert scales against the split path it replaces (`sortedDown`'s arm without it): the two
/// mapped gathers, each times its expert's scale (`take` -> multiply, `scaleExperts`), then MLX's SwiGLU chain and the
/// served `fusedSwiGLU` (unclamped: the gate's scale alone, then both), or `clampedSwiGLU` under a limit (both scales).
fn scaledPairCase(tokens: c_int, experts: c_int, top_k: c_int, n: c_int, k: c_int, group: u32, mx: bool, s: mlx.mlx_stream) !void {
    errdefer dropOwnLatch();
    const alloc = std.testing.allocator;
    const rows = tokens * top_k;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    skewedRouting(ids_data, @intCast(experts));
    const map_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(map_data);
    for (map_data, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(tokens)));
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    const gate = try randomBank(experts, n, k, 4, group, mx, 0x2267, s);
    defer gate.deinit();
    const up = try randomBank(experts, n, k, 4, group, mx, 0x4521, s);
    defer up.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, gate.key, s));
    // Per-expert scales in x's dtype over two octaves either side of 1: the multiply's rounding and the clamp both act.
    var esc: [2]mlx.mlx_array = undefined;
    for (&esc, [_]u64{ 0x5CA1E, 0x5CA1F }) |*o, seed| {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        const lo = mlx.mlx_array_new_float(0.25);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(4.0);
        defer _ = mlx.mlx_array_free(hi);
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_uniform(o, lo, hi, &[_]c_int{experts}, 1, .bfloat16, key, s));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    defer for (esc) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const bias = mlx.mlx_array{ .ctx = null };
    const mapped_g = (try sortedGatherMapped(x, row_map, gate.w, gate.sc, bias, ids, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(mapped_g);
    const mapped_u = (try sortedGatherMapped(x, row_map, up.w, up.sc, bias, ids, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(mapped_u);
    var scaled: [2]mlx.mlx_array = undefined;
    for (&scaled, [_]mlx.mlx_array{ mapped_g, mapped_u }, esc) |*o, y, sc| {
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, sc, ids, 0, s));
        var col = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(col);
        try mlx.check(mlx.mlx_reshape(&col, picked, &[_]c_int{ rows, 1, 1 }, 3, s));
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(o, y, col, s));
    }
    defer for (scaled) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    // The gate's scale alone (ModelOpt unclamped: up x down ride the scores), then both scales.
    for ([_]bool{ false, true }) |with_up| {
        const fused = (try sortedGateUpScaled(x, row_map, gate.w, gate.sc, bias, up.w, up.sc, bias, ids, sigtab, 0, .{ .gate = esc[0], .up = if (with_up) esc[1] else null }, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(fused);
        const u = if (with_up) scaled[1] else mapped_u;
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        var act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_sigmoid(&sig, scaled[0], s));
        try mlx.check(mlx.mlx_multiply(&act, scaled[0], sig, s));
        try mlx.check(mlx.mlx_multiply(&ref, act, u, s));
        try expectBitEqual(ref, fused, s);
        const served = (try @import("../mlp/fused_activations.zig").fusedSwiGLU(s, scaled[0], u)) orelse return error.FusedSwiGLUDeclined;
        defer _ = mlx.mlx_array_free(served);
        try expectBitEqual(served, fused, s);
    }
    // A swiglu_limit of 1 after both scales: the clamp ops on the scaled gathers.
    const clamped = (try sortedGateUpScaled(x, row_map, gate.w, gate.sc, bias, up.w, up.sc, bias, ids, sigtab, 1, .{ .gate = esc[0], .up = esc[1] }, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(clamped);
    const clamp_ref = try @import("../mlp/activations.zig").clampedSwiGLU(s, scaled[0], scaled[1], 1.0);
    defer _ = mlx.mlx_array_free(clamp_ref);
    try expectBitEqual(clamp_ref, clamped, s);
    // Without scales the scaled entry is `sortedGateUp`.
    const plain = (try sortedGateUp(x, row_map, gate.w, gate.sc, bias, up.w, up.sc, bias, ids, sigtab, 0, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(plain);
    const unscaled = (try sortedGateUpScaled(x, row_map, gate.w, gate.sc, bias, up.w, up.sc, bias, ids, sigtab, 0, .{}, 4, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(unscaled);
    try expectBitEqual(plain, unscaled, s);
}

test "segmented NAX paired SwiGLU with per-expert scales matches the split path (NVFP4 GLM-5.3 Pro and Flash Next shapes, MXFP4)" {
    try requireNax();
    const s = mlx.gpuStream();
    // GLM-5.3 Pro (glm_moe_dsa): 256 experts, top-8, gate/up 6144 -> 2048, NVFP4.
    try scaledPairCase(2048, 256, 8, 2048, 6144, 16, true, s);
    // Qwen3.8 Flash Next (ModelOpt NVFP4): 512 experts, top-10, 2560 -> 640 (the paired test's shape).
    try scaledPairCase(3301, 512, 10, 640, 2560, 16, true, s);
    // The same geometry on MXFP4 banks: the epilogue is format-blind.
    try scaledPairCase(3301, 512, 10, 640, 2560, 32, true, s);
}

/// `a` and `b` equal element for element, a NaN equal to a NaN.
fn expectBitEqualNan(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, true, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try std.testing.expect(same);
}

test "segmented NAX gathers on every fp4 code: all 16 e2m1 codes, every e4m3 / e8m0 scale code (NaNs, subnormals, 2^-127..2^127), NaN rows, the clamp on NaN" {
    try requireNax();
    errdefer dropOwnLatch();
    const saved = env.override(.MLX_SERVE_MXFP4_PROMPT_TILES, null);
    defer saved.restore();
    const ultra: device_mod.Device = .{ .gen = 17, .dies = 2, .nax = true };
    const s = mlx.gpuStream();
    const experts: c_int = 8;
    const n: c_int = 64;
    const k: c_int = 512;
    const tokens: c_int = 104;
    const rows = tokens * 4;
    const alloc = std.testing.allocator;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    // Exercise both sides of the 16-row and 64-row boundaries and a full 160-row tile plus a tail.
    var offset: usize = 0;
    for ([_]usize{ 1, 15, 16, 17, 63, 64, 65, 175 }, 0..) |count, expert| {
        @memset(ids_data[offset..][0..count], @intCast(expert));
        offset += count;
    }
    try std.testing.expectEqual(ids_data.len, offset);
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const map_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(map_data);
    for (map_data, 0..) |*v, i| v.* = @intCast((i * 37 + 5) % @as(usize, @intCast(tokens)));
    const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0xC0DE));
    var xn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xn);
    try mlx.check(mlx.mlx_random_normal(&xn, &[_]c_int{tokens * k}, 1, .bfloat16, 0, 0.5, key, s));
    try mlx.check(mlx.mlx_array_eval(xn));
    // Token 3 is all NaN, token 7 has one NaN: NaN must reach every output it feeds.
    const xh = try alloc.alloc(u16, @intCast(tokens * k));
    defer alloc.free(xh);
    @memcpy(xh, @as([*]const u16, @ptrCast(mlx.mlx_array_data_bfloat16(xn) orelse return error.NoData))[0..xh.len]);
    for (xh[@intCast(3 * k)..][0..@intCast(k)]) |*v| v.* = 0x7FC0;
    xh[@intCast(7 * k + 100)] = 0x7FC0;
    const x = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ tokens, 1, k }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_take_axis(&x_rep, x, row_map, 0, s));
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    for ([_]u32{ 16, 32 }) |group| {
        // Every word cycles the 16 e2m1 codes (-0 included); the scale bytes cycle all 256 codes, the up bank's
        // shifted so gate and up meet different codes.
        const words = try alloc.alloc(u32, @intCast(experts * n * @divExact(k, 8)));
        defer alloc.free(words);
        for (words, 0..) |*w, i| w.* = @as(u32, 0x76543210) +% @as(u32, @intCast(i % 2)) *% 0x88888888;
        const nsc: usize = @intCast(experts * n * @divExact(k, @as(c_int, @intCast(group))));
        var banks: [2][2]mlx.mlx_array = undefined;
        for (&banks, 0..) |*b, which| {
            const codes = try alloc.alloc(u8, nsc);
            defer alloc.free(codes);
            for (codes, 0..) |*c, i| c.* = @intCast((i * 7 + which * 101) % 256);
            b.* = .{
                mlx.mlx_array_new_data(words.ptr, &[_]c_int{ experts, n, @divExact(k, 8) }, 3, .uint32),
                mlx.mlx_array_new_data(codes.ptr, &[_]c_int{ experts, n, @divExact(k, @as(c_int, @intCast(group))) }, 3, .uint8),
            };
        }
        defer for (banks) |b| for (b) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const none = mlx.mlx_array{ .ctx = null };
        for (banks) |b| {
            const got = (try sortedGatherPrompt(x_rep, b[0], b[1], none, ids, 4, group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer _ = mlx.mlx_array_free(got);
            const ref = try stockGather(x_rep, b[0], b[1], none, ids, 4, group, true, s);
            defer _ = mlx.mlx_array_free(ref);
            try expectBitEqualNan(ref, got, s);
            if (group == 32) {
                for ([_]c_int{ 128, 2047, 3840, 6144, 8191 }) |width| {
                    const p = mxPromptPlan(6 * width, 384, 5120, 4608, true, ultra);
                    if (p.mx_regs) {
                        const down = try launch(x_rep, b[0], b[1], none, ids, 4, group, true, p, s);
                        defer _ = mlx.mlx_array_free(down);
                        try expectBitEqualNan(ref, down, s);
                    }
                    const gu = try launchMapped(x, row_map, b[0], b[1], none, ids, null, 4, group, true, p, s);
                    defer _ = mlx.mlx_array_free(gu);
                    try expectBitEqualNan(ref, gu, s);
                }
            }
        }
        // The paired kernel, clamped at 1 after per-expert scales (one NaN among them would be refused at load, so
        // finite ones here), against the split path on the same banks: a NaN gate or up stays NaN through the clamp.
        var esc: [2]mlx.mlx_array = undefined;
        for (&esc, [_]f32{ 0.75, 1.5 }) |*o, v| {
            var vals: [8]u16 = undefined;
            for (&vals, 0..) |*h, i| h.* = @truncate(@as(u32, @bitCast(v * @as(f32, @floatFromInt(i + 1)))) >> 16);
            o.* = mlx.mlx_array_new_data(&vals, &[_]c_int{experts}, 1, .bfloat16);
        }
        defer for (esc) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const mg = (try sortedGatherMapped(x, row_map, banks[0][0], banks[0][1], none, ids, 4, group, true, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(mg);
        const mu = (try sortedGatherMapped(x, row_map, banks[1][0], banks[1][1], none, ids, 4, group, true, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(mu);
        var scaled: [2]mlx.mlx_array = undefined;
        for (&scaled, [_]mlx.mlx_array{ mg, mu }, esc) |*o, y, sc| {
            var picked = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(picked);
            try mlx.check(mlx.mlx_take_axis(&picked, sc, ids, 0, s));
            var col = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(col);
            try mlx.check(mlx.mlx_reshape(&col, picked, &[_]c_int{ rows, 1, 1 }, 3, s));
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(o, y, col, s));
        }
        defer for (scaled) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for ([_]u32{ 0, 1 }) |limit| {
            const fused = (try sortedGateUpScaled(x, row_map, banks[0][0], banks[0][1], none, banks[1][0], banks[1][1], none, ids, sigtab, limit, .{ .gate = esc[0], .up = esc[1] }, 4, group, true, true, s)) orelse return error.KernelDeclinedTestShape;
            defer _ = mlx.mlx_array_free(fused);
            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            if (limit > 0) {
                _ = mlx.mlx_array_free(ref);
                ref = try @import("../mlp/activations.zig").clampedSwiGLU(s, scaled[0], scaled[1], 1.0);
            } else {
                var sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sig);
                var act = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(act);
                try mlx.check(mlx.mlx_sigmoid(&sig, scaled[0], s));
                try mlx.check(mlx.mlx_multiply(&act, scaled[0], sig, s));
                try mlx.check(mlx.mlx_multiply(&ref, act, scaled[1], s));
            }
            try expectBitEqualNan(ref, fused, s);
        }
    }
}

test "segmented NAX paired SwiGLU refuses scales it cannot bind" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const experts: c_int = 32;
    const tokens: c_int = 256;
    const rows = tokens * 4;
    const alloc = std.testing.allocator;
    const ids_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(ids_data);
    skewedRouting(ids_data, @intCast(experts));
    const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const map_data = try alloc.alloc(u32, @intCast(rows));
    defer alloc.free(map_data);
    for (map_data, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(tokens)));
    const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    const gate = try randomBank(experts, 128, 512, 4, 16, true, 0x2267, s);
    defer gate.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, 512 }, 3, .bfloat16, 0, 0.5, gate.key, s));
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    const bias = mlx.mlx_array{ .ctx = null };
    var f32_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_scale);
    try mlx.check(mlx.mlx_ones(&f32_scale, &[_]c_int{experts}, 1, .float32, s));
    var short = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short);
    try mlx.check(mlx.mlx_ones(&short, &[_]c_int{experts - 1}, 1, .bfloat16, s));
    // A scale not in x's dtype, or not one per expert, declines (the caller keeps the split path).
    for ([_]mlx.mlx_array{ f32_scale, short }) |bad| {
        try std.testing.expect((try sortedGateUpScaled(x, row_map, gate.w, gate.sc, bias, gate.w, gate.sc, bias, ids, sigtab, 0, .{ .gate = bad }, 4, 16, true, true, s)) == null);
        try std.testing.expect((try sortedGateUpScaled(x, row_map, gate.w, gate.sc, bias, gate.w, gate.sc, bias, ids, sigtab, 0, .{ .up = bad }, 4, 16, true, true, s)) == null);
    }
}

test "segmented NAX sorted gather: weighted paired SwiGLU matches unweighted times row_wt bit for bit" {
    try requireNax();
    if (mlx.virtualGpu()) return error.SkipZigTest;
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    const Case = struct { tokens: c_int, experts: c_int, top_k: c_int, bits: u32, group: u32, mx: bool, limit: u32 };
    const cases = [_]Case{
        .{ .tokens = 700, .experts = 32, .top_k = 6, .bits = 2, .group = 64, .mx = false, .limit = 10 },
        .{ .tokens = 700, .experts = 32, .top_k = 6, .bits = 3, .group = 64, .mx = false, .limit = 10 },
        .{ .tokens = 320, .experts = 32, .top_k = 6, .bits = 4, .group = 64, .mx = false, .limit = 0 },
        .{ .tokens = 320, .experts = 32, .top_k = 6, .bits = 8, .group = 32, .mx = false, .limit = 0 },
        .{ .tokens = 320, .experts = 32, .top_k = 6, .bits = 4, .group = 32, .mx = true, .limit = 0 },
        .{ .tokens = 320, .experts = 32, .top_k = 6, .bits = 4, .group = 16, .mx = true, .limit = 0 },
    };
    for (cases) |c| {
        const rows = c.tokens * c.top_k;
        const n: c_int = 128;
        const k: c_int = 1024;
        const ids_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(ids_data);
        skewedRouting(ids_data, @intCast(c.experts));
        const map_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(map_data);
        const wt_data = try alloc.alloc(f32, @intCast(rows));
        defer alloc.free(wt_data);
        for (map_data, wt_data, 0..) |*m, *w, i| {
            m.* = @intCast((i * 73 + 11) % @as(usize, @intCast(c.tokens)));
            w.* = 0.05 + @as(f32, @floatFromInt((i * 37 + 7) % 101)) * 0.025;
        }
        const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(row_map);
        const row_wt = mlx.mlx_array_new_data(wt_data.ptr, &[_]c_int{rows}, 1, .float32);
        defer _ = mlx.mlx_array_free(row_wt);
        const gate = try randomBank(c.experts, n, k, c.bits, c.group, c.mx, 0x2267, s);
        defer gate.deinit();
        const up = try randomBank(c.experts, n, k, c.bits, c.group, c.mx, 0x4521, s);
        defer up.deinit();
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ c.tokens, 1, k }, 3, .bfloat16, 0, 0.5, gate.key, s));

        const base = (try sortedGateUp(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, c.limit, c.bits, c.group, c.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(base);
        var wt3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt3);
        try mlx.check(mlx.mlx_reshape(&wt3, row_wt, &[_]c_int{ rows, 1, 1 }, 3, s));
        var ref_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_f32);
        try mlx.check(mlx.mlx_multiply(&ref_f32, base, wt3, s));
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_astype(&want, ref_f32, .bfloat16, s));

        const got_split = (try sortedGateUpWeighted(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, row_wt, c.limit, c.bits, c.group, c.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(got_split);
        try expectBitEqual(want, got_split, s);

        var fused: [3]mlx.mlx_array = undefined;
        for ([_][2]mlx.mlx_array{ .{ gate.w, up.w }, .{ gate.sc, up.sc }, .{ gate.bi, up.bi } }, &fused, 0..) |pair, *o, fi| {
            if (pair[0].ctx == null) {
                o.* = .{ .ctx = null };
                continue;
            }
            _ = fi;
            const v = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(o, v, 1, s));
            try mlx.check(mlx.mlx_array_eval(o.*));
        }
        defer for (fused) |f| if (f.ctx != null) {
            _ = mlx.mlx_array_free(f);
        };
        const got_fused = (try sortedGateUpFusedWeighted(x, row_map, fused[0], fused[1], fused[2], ids, sigtab, row_wt, c.limit, c.bits, c.group, c.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(got_fused);
        try expectBitEqual(want, got_fused, s);
    }
}

/// `a` and `b` interleaved per rep after one warm run each: per-arm medians of the wall
/// time of the build plus the eval of what it returns.
fn abMedianMs(reps: comptime_int, ctx: [2]BenchArm, a: BenchBuild, b: BenchBuild) ![2]f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var laps: [2][reps]u64 = undefined;
    for (0..reps + 1) |i| {
        for ([_]BenchBuild{ a, b }, 0..) |build, arm| {
            const mark = std.Io.Timestamp.now(io, .boot);
            const out = try build(ctx[arm]);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            if (i > 0) laps[arm][i - 1] = @intCast(mark.untilNow(io, .boot).nanoseconds);
        }
    }
    var out: [2]f64 = undefined;
    for (&laps, &out) |*l, *o| {
        std.mem.sort(u64, l, {}, std.sort.asc(u64));
        o.* = @as(f64, @floatFromInt(l[reps / 2])) / 1e6;
    }
    return out;
}

const BenchBuild = *const fn (BenchArm) anyerror!mlx.mlx_array;
const BenchArm = struct { x: mlx.mlx_array, bank: Bank, up: ?Bank = null, row_map: mlx.mlx_array = .{ .ctx = null }, sigtab: mlx.mlx_array = .{ .ctx = null }, ids: mlx.mlx_array, plan: Plan, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream, row_wt: mlx.mlx_array = .{ .ctx = null } };

fn benchStock(c: BenchArm) anyerror!mlx.mlx_array {
    return stockGather(c.x, c.bank.w, c.bank.sc, c.bank.bi, c.ids, c.bits, c.group, c.mx, c.s);
}

fn benchPort(c: BenchArm) anyerror!mlx.mlx_array {
    return launch(c.x, c.bank.w, c.bank.sc, c.bank.bi, c.ids, c.bits, c.group, c.mx, c.plan, c.s);
}

/// The live gate/up call as stock runs it: gather the token rows, two projections, the SwiGLU.
fn benchStockGateUp(c: BenchArm) anyerror!mlx.mlx_array {
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_take_axis(&x_rep, c.x, c.row_map, 0, c.s));
    const g = try stockGather(x_rep, c.bank.w, c.bank.sc, c.bank.bi, c.ids, c.bits, c.group, c.mx, c.s);
    defer _ = mlx.mlx_array_free(g);
    const u = try stockGather(x_rep, c.up.?.w, c.up.?.sc, c.up.?.bi, c.ids, c.bits, c.group, c.mx, c.s);
    defer _ = mlx.mlx_array_free(u);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, c.s));
    try mlx.check(mlx.mlx_multiply(&act, g, sig, c.s));
    try mlx.check(mlx.mlx_multiply(&out, act, u, c.s));
    return out;
}

fn benchPortGateUp(c: BenchArm) anyerror!mlx.mlx_array {
    return launchMapped(c.x, c.row_map, c.bank.w, c.bank.sc, c.bank.bi, c.ids, .{ .w = c.up.?.w, .sc = c.up.?.sc, .bi = c.up.?.bi, .sigtab = c.sigtab }, c.bits, c.group, c.mx, c.plan, c.s);
}

/// `=sweep` times every tile configuration instead of the planner's.
fn benchPlans(buf: *[32]Plan, rows: c_int, experts: c_int, k: c_int, n: c_int, paired: bool) []const Plan {
    const raw = env.get(.GQMM_UBENCH) orelse return buf[0..0];
    if (!std.mem.eql(u8, std.mem.sliceTo(raw, 0), "sweep")) {
        buf[0] = plan(rows, experts, k, n, paired);
        return buf[0..1];
    }
    var count: usize = 0;
    for ([_]c_int{ 64, 96, 128 }) |bm| for ([_]c_int{ 0, 32 }) |gx| {
        buf[count] = .{ .sched = .db, .bm = bm, .bk = 64, .gx = gx, .pad = 0 };
        count += 1;
        for ([_]c_int{ 64, 128 }) |bk| for ([_]c_int{ 0, 8192 }) |pad| {
            if (pad != 0 and bm != 128) continue;
            buf[count] = .{ .sched = .seg, .bm = bm, .bk = bk, .gx = gx, .pad = pad };
            count += 1;
        };
    };
    return buf[0..count];
}

test "segmented NAX sorted gather µbench vs stock at 8192-token chunks (diag gqmm-ubench, gqmm-ubench=sweep)" {
    if (std.mem.eql(u8, env.span(.GQMM_UBENCH) orelse return error.SkipZigTest, "dsv41")) return error.SkipZigTest;
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const tokens: c_int = 8192;
    const alloc = std.testing.allocator;
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    // MiMo-V2.6 (MXFP4, top-8) and Qwen3.8-Flash-Next (4-bit g64 and NVIDIA's NVFP4, top-10) expert shapes.
    const Shape = struct { name: []const u8, experts: c_int, top_k: c_int, n: c_int, k: c_int, bits: u32, group: u32, mx: bool, paired: bool = false };
    const shapes = [_]Shape{
        .{ .name = "mimo gate 4096->2048", .experts = 256, .top_k = 8, .n = 2048, .k = 4096, .bits = 4, .group = 32, .mx = true },
        .{ .name = "mimo down 2048->4096", .experts = 256, .top_k = 8, .n = 4096, .k = 2048, .bits = 4, .group = 32, .mx = true },
        .{ .name = "mimo gate+up+SwiGLU", .experts = 256, .top_k = 8, .n = 2048, .k = 4096, .bits = 4, .group = 32, .mx = true, .paired = true },
        .{ .name = "flash-next gate 2560->640", .experts = 512, .top_k = 10, .n = 640, .k = 2560, .bits = 4, .group = 64, .mx = false },
        .{ .name = "flash-next gate+up+SwiGLU", .experts = 512, .top_k = 10, .n = 640, .k = 2560, .bits = 4, .group = 64, .mx = false, .paired = true },
        .{ .name = "flash-next down 640->2560", .experts = 512, .top_k = 10, .n = 2560, .k = 640, .bits = 4, .group = 64, .mx = false },
        .{ .name = "flash-next nvfp4 gate 2560->640", .experts = 512, .top_k = 10, .n = 640, .k = 2560, .bits = 4, .group = 16, .mx = true },
        .{ .name = "flash-next nvfp4 gate+up+SwiGLU", .experts = 512, .top_k = 10, .n = 640, .k = 2560, .bits = 4, .group = 16, .mx = true, .paired = true },
        .{ .name = "flash-next nvfp4 down 640->2560", .experts = 512, .top_k = 10, .n = 2560, .k = 640, .bits = 4, .group = 16, .mx = true },
        .{ .name = "dsv41 gate+up 5120->4608 2-bit", .experts = 384, .top_k = 6, .n = 4608, .k = 5120, .bits = 2, .group = 64, .mx = false },
        .{ .name = "dsv41 gate+up 5120->4608 3-bit", .experts = 384, .top_k = 6, .n = 4608, .k = 5120, .bits = 3, .group = 64, .mx = false },
        .{ .name = "dsv41 down 2304->5120 3-bit", .experts = 384, .top_k = 6, .n = 5120, .k = 2304, .bits = 3, .group = 64, .mx = false },
        .{ .name = "dsv41 gate+up+SwiGLU 2-bit", .experts = 384, .top_k = 6, .n = 2304, .k = 5120, .bits = 2, .group = 64, .mx = false, .paired = true },
    };
    for (shapes) |shape| {
        const rows = tokens * shape.top_k;
        const ids_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(ids_data);
        skewedRouting(ids_data, @intCast(shape.experts));
        const ids = mlx.mlx_array_new_data(ids_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const map_data = try alloc.alloc(u32, @intCast(rows));
        defer alloc.free(map_data);
        for (map_data, 0..) |*m, i| m.* = @intCast((i * 73 + 11) % @as(usize, @intCast(tokens)));
        const row_map = mlx.mlx_array_new_data(map_data.ptr, &[_]c_int{rows}, 1, .uint32);
        defer _ = mlx.mlx_array_free(row_map);
        const bank = try randomBank(shape.experts, shape.n, shape.k, shape.bits, shape.group, shape.mx, 0x2267, s);
        defer bank.deinit();
        const up: ?Bank = if (shape.paired) try randomBank(shape.experts, shape.n, shape.k, shape.bits, shape.group, shape.mx, 0x4521, s) else null;
        defer if (up) |u| u.deinit();
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ if (shape.paired) tokens else rows, 1, shape.k }, 3, .bfloat16, 0, 0.5, bank.key, s));
        try mlx.check(mlx.mlx_array_eval(x));
        var plans: [32]Plan = undefined;
        for (benchPlans(&plans, rows, shape.experts, shape.k, shape.n, shape.paired)) |p| {
            if (p.sched == .db and (@rem(shape.k, 64) != 0 or @rem(shape.n, 64) != 0)) continue;
            const arm: BenchArm = .{ .x = x, .bank = bank, .up = up, .row_map = row_map, .sigtab = sigtab, .ids = ids, .plan = p, .bits = shape.bits, .group = shape.group, .mx = shape.mx, .s = s };
            const stock_build: BenchBuild = if (shape.paired) benchStockGateUp else benchStock;
            const port_build: BenchBuild = if (shape.paired) benchPortGateUp else benchPort;
            const ms = try abMedianMs(5, .{ arm, arm }, stock_build, port_build);
            const ref = try stock_build(arm);
            defer _ = mlx.mlx_array_free(ref);
            const got = try port_build(arm);
            defer _ = mlx.mlx_array_free(got);
            std.debug.print("[gqmm-ubench] {s} M={d}: stock {d:.2} ms, port {d:.2} ms = {d:.3}x ({s} bm={d} bk={d} gx={d} pad={d}, {s})\n", .{ shape.name, rows, ms[0], ms[1], ms[0] / ms[1], @tagName(p.sched), p.bm, p.bk, p.gx, p.pad, if (try arraysEqual(got, ref, s)) @as([]const u8, "bit-equal") else "DIFFERS" });
        }
    }
}

fn benchWeighted(c: BenchArm) anyerror!mlx.mlx_array {
    const b = c.bank;
    return launchMapped(c.x, c.row_map, b.w, b.sc, b.bi, c.ids, .{ .w = b.w, .sc = b.sc, .bi = b.bi, .sigtab = c.sigtab, .up_off = 2304, .limit = 10, .row_wt = c.row_wt }, c.bits, c.group, false, c.plan, c.s);
}

test "segmented NAX dsv41 prefill tile benchmark (diag gqmm-ubench=dsv41)" {
    if (!std.mem.eql(u8, env.span(.GQMM_UBENCH) orelse "", "dsv41")) return error.SkipZigTest;
    try requireNax();
    if (mlx.virtualGpu()) return error.SkipZigTest;
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);
    const experts = 384;
    for ([_]u32{ 2, 3 }) |bits| for ([_]u32{ 64, 128 }) |group| for ([_]bool{ true, false }) |paired| {
        const k: c_int = if (paired) 5120 else 2304;
        const n: c_int = if (paired) 2304 else 5120;
        const width = if (paired) n * 2 else n;
        // Generate the packed bank directly to avoid a temporary 18 GB bf16 tensor.
        var b: Bank = .{ .w = mlx.mlx_array_new(), .sc = mlx.mlx_array_new(), .bi = mlx.mlx_array_new(), .key = mlx.mlx_array_new() };
        defer b.deinit();
        try mlx.check(mlx.mlx_random_key(&b.key, 42));
        try mlx.check(mlx.mlx_random_bits(&b.w, &[_]c_int{ experts, width, @divExact(k, 32) * @as(c_int, @intCast(bits)) }, 3, 4, b.key, s));
        for ([_]*mlx.mlx_array{ &b.sc, &b.bi }, [_]f32{ 0.02, -0.04 }) |a, mu|
            try mlx.check(mlx.mlx_random_normal(a, &[_]c_int{ experts, width, @divExact(k, @as(c_int, @intCast(group))) }, 3, .bfloat16, mu, 0.01, b.key, s));
        for ([_]c_int{ 256, 468, 512, 596, 597, 640, 3328, 4096, 8192 }) |tokens| {
            const rows = tokens * 6;
            const data = try std.testing.allocator.alloc(u32, @intCast(rows));
            defer std.testing.allocator.free(data);
            var rng = std.Random.DefaultPrng.init(42);
            for (data) |*id| id.* = rng.random().uintLessThan(u32, experts);
            std.mem.sort(u32, data, {}, std.sort.asc(u32));
            const ids = mlx.mlx_array_new_data(data.ptr, &[_]c_int{rows}, 1, .uint32);
            defer _ = mlx.mlx_array_free(ids);
            for (data, 0..) |*id, i| id.* = @intCast(i * 73 % @as(usize, @intCast(tokens)));
            const map = mlx.mlx_array_new_data(data.ptr, &[_]c_int{rows}, 1, .uint32);
            defer _ = mlx.mlx_array_free(map);
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_random_normal(&wt, &[_]c_int{rows}, 1, .float32, 0.2, 0.05, b.key, s));
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ if (paired) tokens else rows, 1, k }, 3, .bfloat16, 0, 0.5, b.key, s));
            const build: BenchBuild = if (paired) benchWeighted else benchPort;
            const base: BenchArm = .{ .x = x, .bank = b, .row_map = map, .row_wt = wt, .ids = ids, .sigtab = sigtab, .plan = plan(rows, experts, k, n, paired), .bits = bits, .group = group, .mx = false, .s = s };
            const ref = try build(base);
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_array_eval(ref));
            if (paired) {
                const actual = (try sortedGateUpFusedWeighted(x, map, b.w, b.sc, b.bi, ids, sigtab, wt, 10, bits, group, false, true, s)) orelse return error.KernelDeclinedTestShape;
                defer _ = mlx.mlx_array_free(actual);
                try expectBitEqual(ref, actual, s);
            }
            const chosen = fusedPlan(rows, experts, k, n, bits, group, paired, device_mod.device());
            const sweep = [_]Plan{
                .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 },
                .{ .sched = .db, .bm = 96, .bk = 64, .gx = 0, .pad = 0 },
                .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 },
                if (paired and tokens == 8192) chosen else .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 },
            };
            const plans: []const Plan = if (tokens < 3328) &.{chosen} else &sweep;
            for (plans) |p| {
                if (std.meta.eql(p, base.plan)) continue;
                var alt = base;
                alt.plan = p;
                const ms = try abMedianMs(5, .{ base, alt }, build, build);
                const got = try build(alt);
                defer _ = mlx.mlx_array_free(got);
                try expectBitEqual(ref, got, s);
                std.debug.print("[dsv41-tiles] {d}b g{d} M={d} {s} base {d:.3} ms {s} bm={d} bk={d} gx={d} {d:.3} ms exact\n", .{ bits, group, tokens, if (paired) "pair" else "down", ms[0], @tagName(p.sched), p.bm, p.bk, p.gx, ms[1] });
            }
        }
    };
}

test "sortedGateUpPromptWithTiles and sortedGatherPromptWithTiles match separate scans" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const tokens: c_int = 16;
    const rows: c_int = tokens * 8;
    const experts: c_int = 256;
    const k: c_int = 256;
    const n: c_int = 128;
    const gate = try randomBank(experts, n, k, 4, 64, false, 0x3141, s);
    defer gate.deinit();
    const up = try randomBank(experts, n, k, 4, 64, false, 0x2718, s);
    defer up.deinit();
    const down = try randomBank(experts, k, n, 4, 64, false, 0x1618, s);
    defer down.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, gate.key, s));
    var ids_data: [rows]u32 = undefined;
    var map_data: [rows]u32 = undefined;
    skewedRouting(&ids_data, @intCast(experts));
    for (&map_data, 0..) |*m, i| m.* = @intCast(i % @as(usize, @intCast(tokens)));
    const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const row_map = mlx.mlx_array_new_data(&map_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(row_map);
    const sigtab = try @import("../hc/hc_prefill.zig").sigmoidTable(s);

    const p = plan(rows, experts, k, n, true);
    const tiles = try scanTiles(ids, rows, experts, p.bm, s);
    defer tiles.deinit();

    const ref_act = (try sortedGateUpPrompt(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, 0, 4, 64, false, true, s)) orelse return error.GateUpDeclined;
    defer _ = mlx.mlx_array_free(ref_act);
    const before_gate = mm_configs.builds;
    const got_act = (try sortedGateUpPromptWithTiles(x, row_map, gate.w, gate.sc, gate.bi, up.w, up.sc, up.bi, ids, sigtab, 0, tiles, p.bm, 4, 64, false, true, s)) orelse return error.GateUpTilesDeclined;
    defer _ = mlx.mlx_array_free(got_act);
    try expectBitEqual(got_act, ref_act, s);

    try std.testing.expect(before_gate > 0);
    try std.testing.expectEqual(before_gate, mm_configs.builds);
    const ref_down = (try sortedGatherPrompt(ref_act, down.w, down.sc, down.bi, ids, 4, 64, false, true, s)) orelse return error.DownDeclined;
    defer _ = mlx.mlx_array_free(ref_down);
    const before_down = mm_configs.builds;
    const got_down = (try sortedGatherPromptWithTiles(got_act, down.w, down.sc, down.bi, ids, tiles, p.bm, 4, 64, false, true, s)) orelse return error.DownTilesDeclined;
    defer _ = mlx.mlx_array_free(got_down);
    try expectBitEqual(got_down, ref_down, s);
    try std.testing.expectEqual(before_down, mm_configs.builds);
}

test "DSV41 MXFP4 prompt tiles track routed rows, GPU and bank layout" {
    const saved = env.override(.MLX_SERVE_MXFP4_PROMPT_TILES, null);
    defer saved.restore();
    const ultra: device_mod.Device = .{ .gen = 17, .dies = 2, .nax = true };
    const single: device_mod.Device = .{ .gen = 17, .nax = true };
    for ([_]c_int{ 128, 511, 1023, 1024, 1536, 2047, 2560 }) |tokens| {
        const rows = 6 * tokens;
        for ([_]bool{ true, false }) |mapped| {
            const k: c_int = if (mapped) 5120 else 2304;
            const n: c_int = if (mapped) 4608 else 5120;
            const p = mxPromptPlan(rows, 384, k, n, mapped, ultra);
            try std.testing.expect(p.mx_regs and p.sched == .db and p.bk == 64);
            try std.testing.expectEqual(@as(c_int, if (tokens < 1024) 32 else 64), p.bm);
            const stock = plan(rows, 384, k, n, false);
            try std.testing.expectEqualDeep(stock, mxPromptPlan(rows, 384, k, n, mapped, single));
            try std.testing.expectEqualDeep(stock, mxPromptPlan(rows, 384, k, n, !mapped, ultra));
            try std.testing.expectEqualDeep(plan(rows, 256, k, n, false), mxPromptPlan(rows, 256, k, n, mapped, ultra));
        }
    }
    for ([_]c_int{ 3328, 3840, 4351, 4607, 4608, 7679, 7680, 8191, 8192 }) |tokens| {
        const rows = 6 * tokens;
        const p = mxPromptPlan(rows, 384, 5120, 4608, true, ultra);
        try std.testing.expect(!p.mx_regs and p.sched == .seg and p.bk == 128);
        const bm: c_int = if (tokens < 4608) 96 else if (tokens < 7680) 128 else 160;
        try std.testing.expectEqual(bm, p.bm);
        try std.testing.expectEqualDeep(plan(rows, 384, 2304, 5120, false), mxPromptPlan(rows, 384, 2304, 5120, false, ultra));
    }
    for ([_]c_int{ 127, 2561, 3327, 8193 }) |tokens| {
        const rows = 6 * tokens;
        try std.testing.expectEqualDeep(plan(rows, 384, 5120, 4608, false), mxPromptPlan(rows, 384, 5120, 4608, true, ultra));
    }
    const regs = mxPromptPlan(2047 * 6, 384, 5120, 4608, true, ultra);
    var key: MmKey = .{ .plan = regs, .bits = 4, .group = 32, .mx = true, .rows = 340, .max_tiles = 16, .k = 96, .n = 128 };
    try std.testing.expectError(error.InvalidMxRegisterPlan, mmConfig(key));
    key.k = 128;
    key.n = 96;
    try std.testing.expectError(error.InvalidMxRegisterPlan, mmConfig(key));

    const off = env.override(.MLX_SERVE_MXFP4_PROMPT_TILES, "0");
    defer off.restore();
    for ([_]c_int{ 128, 2047, 8192 }) |tokens| {
        const rows = 6 * tokens;
        try std.testing.expectEqualDeep(plan(rows, 384, 5120, 4608, false), mxPromptPlan(rows, 384, 5120, 4608, true, ultra));
    }
}

test "DSV41 MXFP4 prompt tiles match stock on ragged sorted runs and mapped rows" {
    try requireNax();
    if (mlx.virtualGpu()) return error.SkipZigTest;
    errdefer dropOwnLatch();
    const saved = env.override(.MLX_SERVE_MXFP4_PROMPT_TILES, null);
    defer saved.restore();
    const s = mlx.gpuStream();
    const ultra: device_mod.Device = .{ .gen = 17, .dies = 2, .nax = true };
    for ([_]c_int{ 128, 2047, 3840, 6144, 8191 }) |tokens| {
        const p = mxPromptPlan(6 * tokens, 384, 5120, 4608, true, ultra);
        const key: CanaryKey = .{ .plan = p, .bits = 4, .group = 32, .align_n = true, .align_k = true, .mx = true };
        try std.testing.expect(try canary(key, s));
        try std.testing.expect(try canaryMapped(key, false, false, s));
    }
}
