// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
const std = @import("std");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");

pub const Plan = struct { sched: enum { seg, db }, bm: c_int, bk: c_int, gx: c_int, pad: c_int };
/// `mx`: an FP4 bank (uint8 scales, no biases: e8m0 per 32 for MXFP4, e4m3 per 16 for NVFP4) instead of affine.
const CanaryKey = struct { plan: Plan, bits: u32, group: u32, align_n: bool, align_k: bool, mx: bool };
const MmKey = struct { rows: c_int, n: c_int, k: c_int, max_tiles: c_int, plan: Plan, bits: u32, group: u32, mx: bool, mapped: bool = false, paired: bool = false, weighted: bool = false, limit: u32 = 0, il: bool = false };
var scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mapped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var paired_kernel: ?mlx.mlx_fast_metal_kernel = null;
var il_kernel: ?mlx.mlx_fast_metal_kernel = null;
var canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var mapped_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var paired_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var weighted_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var engaged_logged = false;
var mapped_engaged_logged = false;
var paired_engaged_logged = false;
var il_engaged_logged = false;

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

/// The bank layouts the sorted and row-mapped kernels decode (`supported`'s layout half): an FP4 bank (`mx`: 4 bits at
/// group 16, NVFP4, or 32, MXFP4, u8 scales, no biases) or affine at 2, 3, 4 or 8 bits, group 32, 64 or 128, bf16 scales
/// and biases. A caller asks this before it builds a call, and names a layout it is false for (MXFP8, affine 5 or 6
/// bits, f16 scales).
pub fn bankLayoutOk(bits: u32, group: u32, mx: bool, scales: mlx.mlx_dtype, biases: ?mlx.mlx_dtype) bool {
    if (mx) return bits == 4 and (group == 32 or group == 16) and biases == null and scales == .uint8;
    const b = biases orelse return false;
    return (bits == 2 or bits == 3 or bits == 4 or bits == 8) and (group == 32 or group == 64 or group == 128) and scales == .bfloat16 and b == .bfloat16;
}

fn supported(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, row_map: ?mlx.mlx_array, prompt: bool) bool {
    if (x.ctx == null or w.ctx == null or sc.ctx == null or idx.ctx == null) return false;
    if (!bankLayoutOk(bits, group, mx, mlx.mlx_array_dtype(sc), if (bi.ctx != null) mlx.mlx_array_dtype(bi) else null)) return false;
    if (!mx) {
        if (mlx.mlx_array_ndim(bi) != 3) return false;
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
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_tile_scan", in_vec, out_vec, kernelSource("kernels/moe/gather_qmm_nax_scan.metal"), kernelSource("kernels/moe/gather_qmm_nax_header.metal"), true, false)
    else
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_affine", in_vec, out_vec, kernelSource("kernels/moe/gather_qmm_nax.metal"), kernelSource("kernels/moe/gather_qmm_nax_header.metal"), true, false);
    if (value.ctx == null) return error.MetalKernelCompileFailed;
    if (scan) scan_kernel = value else mm_kernel = value;
    return value;
}

/// The row-mapped kernel: plain (`.map`), the paired SwiGLU (`.pair`) or the interleaved soft-capped one (`.il`, its
/// `sigtab` f32), each its own instantiation set.
const MapKind = enum { map, pair, il };

fn mapKernel(kind: MapKind) !mlx.mlx_fast_metal_kernel {
    const slot = switch (kind) {
        .map => &mapped_kernel,
        .pair => &paired_kernel,
        .il => &il_kernel,
    };
    if (slot.*) |v| return v;
    const names = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "row_wt" };
    const outs = [_][*:0]const u8{"y"};
    const ins_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(ins_vec);
    const outs_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(outs_vec);
    const header = kernelSource("kernels/moe/gather_qmm_nax_header.metal") ++ kernelSource("kernels/moe/gather_qmm_nax_mapped_header.metal");
    const value = mlx.mlx_fast_metal_kernel_new(switch (kind) {
        .map => "msv_gqmm_affine_map",
        .pair => "msv_gqmm_affine_pair",
        .il => "msv_gqmm_affine_il",
    }, ins_vec, outs_vec, kernelSource("kernels/moe/gather_qmm_nax_mapped.metal"), header, true, false);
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

/// Caller frees the config.
fn mmConfig(key: MmKey) !mlx.mlx_fast_metal_kernel_config {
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
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCHED", if (key.plan.sched == .db) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_N", @rem((if (key.paired) key.n * 2 else key.n), 64) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_K", @rem(key.k, key.plan.bk) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", key.plan.bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", key.plan.bk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GX", key.plan.gx));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAD", key.plan.pad));
    if (key.mapped) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPI", if (key.il) -1 else if (key.paired) 1 + @as(c_int, @intCast(key.limit)) else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "WEIGHTED", key.weighted));
    }
    return cfg;
}

/// `limit`: a `swiglu_limit` the epilogue clamps at (whole numbers; 0 = none). `up_off`: the up rows' offset in an
/// expert of a bank fused along its rows (gate rows, then up rows; `w` is then the gate's bank too), else 0.
/// `il`: one bank `w` of interleaved gate (even) and up (odd) rows under the soft-capped epilogue; `sigtab` is then its
/// f32 caps and per-expert scales.
const Pair = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array = .{ .ctx = null }, limit: u32 = 0, up_off: c_int = 0, il: bool = false };

/// An MXFP4 bank has no biases; the kernel signature still binds the slot. 16
/// elements: MLX binds an array under 8 in `constant`, not `device`.
var no_bias: mlx.mlx_array = .{ .ctx = null };
fn biasArg(bi: mlx.mlx_array) mlx.mlx_array {
    if (bi.ctx != null) return bi;
    if (no_bias.ctx == null) no_bias = mlx.mlx_array_new_data(&@as([16]u16, @splat(0)), &[_]c_int{16}, 1, .bfloat16);
    return no_bias;
}

var no_wt: mlx.mlx_array = .{ .ctx = null };
fn wtArg(wt: mlx.mlx_array) mlx.mlx_array {
    if (wt.ctx != null) return wt;
    if (no_wt.ctx == null) no_wt = mlx.mlx_array_new_data(&@as([16]f32, @splat(0)), &[_]c_int{16}, 1, .float32);
    return no_wt;
}

fn launchMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pair: ?Pair, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = mlx.getShape(idx)[0];
    const e = ws[0];
    const up_off: c_int = if (pair) |v| v.up_off else 0;
    const il = if (pair) |v| v.il else false;
    const n = if (il) @divExact(ws[1], 2) else ws[1] - up_off;
    const k = xs[2];
    const t = try scanTiles(idx, m, e, p.bm, s);
    defer t.deinit();
    const params = mlx.mlx_array_new_data(&[_]c_int{ if (pair != null) n * 2 else n, k, up_off }, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const pw = if (pair) |v| v.w else w;
    const ps = if (pair) |v| v.sc else sc;
    const pb = if (pair) |v| v.bi else bi;
    const sigtab = if (pair) |v| v.sigtab else biasArg(.{ .ctx = null }); // unread without a pair
    const row_wt: mlx.mlx_array = if (pair) |v| v.row_wt else .{ .ctx = null };
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), pw, ps, biasArg(pb), t.tiles, t.count, params, sigtab, row_map, wtArg(row_wt) };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx, .mapped = true, .paired = pair != null, .weighted = row_wt.ctx != null, .limit = if (pair) |v| v.limit else 0, .il = il });
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    return applyOne(try mapKernel(if (il) .il else if (pair != null) .pair else .map), &inputs, cfg, s);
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
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = xs[0];
    const e = ws[0];
    const n = ws[1];
    const k = xs[2];
    const t = try scanTiles(idx, m, e, p.bm, s);
    defer t.deinit();
    const params = mlx.mlx_array_new_data(&[_]c_int{ n, k }, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), t.tiles, t.count, params };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx });
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    return applyOne(try kernel(false), &inputs, cfg, s);
}

fn canary(key: CanaryKey, s: mlx.mlx_stream) !bool {
    const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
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
    return sortedGatherAt(x, w, sc, bi, idx, bits, group, mx, nax_available, false, s);
}

/// `sortedGather` for a prompt's rows, which keep no stock kernel's bits: it also takes calls of under four rows an
/// expert, which MLX would run as one gather_qmv a row (each row reading its experts' weights again).
pub fn sortedGatherPrompt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, bits, group, mx, nax_available, true, s);
}

fn sortedGatherAt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, null, prompt)) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const p = plan(xs[0], ws[0], xs[2], ws[1], false);
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s)) return null;
    const out = try launch(x, w, sc, bi, idx, bits, group, mx, p, s);
    if (!engaged_logged) {
        engaged_logged = true;
        log.info("[gather-nax] engaged: {s} bm={d} bk={d} M={d} E={d} N={d} K={d}\n", .{ @tagName(p.sched), p.bm, p.bk, xs[0], ws[0], ws[1], xs[2] });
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
    const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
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
    if (!ok) log.warn("[gather-nax] {s} canary mismatch: {d}-bit group={d} {s} bm={d} bk={d}\n", .{ if (!paired) @as([]const u8, "mapped") else if (weighted) "weighted" else "paired", key.bits, key.group, @tagName(key.plan.sched), key.plan.bm, key.plan.bk });
    return ok;
}

fn mappedKey(x: mlx.mlx_array, w: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, paired: bool) CanaryKey {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const p = plan(mlx.getShape(idx)[0], ws[0], xs[2], ws[1], paired);
    return .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
}

pub fn sortedGatherMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, bits, group, mx, nax_available, false, s);
}

/// `sortedGatherMapped` for a prompt's rows (`sortedGatherPrompt`).
pub fn sortedGatherMappedPrompt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, bits, group, mx, nax_available, true, s);
}

fn sortedGatherMappedAt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, prompt)) return null;
    const key = mappedKey(x, w, idx, bits, group, mx, false);
    if (!armed(key, s) or !armedMapped(key, false, false, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, null, bits, group, mx, key.plan, s);
    if (!mapped_engaged_logged) {
        mapped_engaged_logged = true;
        log.info("[gather-nax] row map engaged: M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2] });
    }
    return out;
}

fn validWt(row_wt: ?mlx.mlx_array, idx: mlx.mlx_array) bool {
    const wt = row_wt orelse return true;
    return wt.ctx != null and mlx.mlx_array_dtype(wt) == .float32 and mlx.mlx_array_ndim(wt) == 1 and mlx.getShape(wt)[0] == mlx.getShape(idx)[0];
}

pub fn sortedGateUp(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpWithWt(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, null, limit, bits, group, mx, nax_available, s);
}

pub fn sortedGateUpWeighted(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpWithWt(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, row_wt, limit, bits, group, mx, nax_available, s);
}

fn sortedGateUpWithWt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: ?mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, false) or !supported(x, up_w, up_sc, up_bi, idx, bits, group, mx, row_map, false)) return null;
    if (!std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(up_w)) or @rem(mlx.getShape(w)[1], 32) != 0) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != .bfloat16 or mlx.mlx_array_size(sigtab) != 65536) return null;
    if (!validWt(row_wt, idx)) return null;
    const weighted = row_wt != null;
    const key = mappedKey(x, w, idx, bits, group, mx, true);
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, .{ .w = up_w, .sc = up_sc, .bi = up_bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit }, bits, group, mx, key.plan, s);
    if (!paired_engaged_logged) {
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
    const p = plan(mlx.getShape(idx)[0], ws[0], xs[2], n, true);
    const weighted = row_wt != null;
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(n, 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, .{ .w = w, .sc = sc, .bi = bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit, .up_off = n }, bits, group, mx, p, s);
    if (!paired_engaged_logged) {
        paired_engaged_logged = true;
        log.info("[gather-nax] paired SwiGLU engaged (fused bank): M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], ws[0], n, xs[2] });
    }
    return out;
}

/// `sortedGatherMappedPrompt` over a bank `[E, 2 n, K]` of interleaved gate (even) and up (odd) rows with the soft-capped
/// SwiGLU in its epilogue (Inkling 2's act on the rounded products): `[M, 1, n]`. `aux` f32 `[4 + E]` holds
/// { 1 / gate cap, gate cap, 1 / up cap, up cap } then each expert's scale (ones for none). The plan is the paired
/// one (`interleavedKey`); every plan keeps the plain mapped call's K order, so the products are its products. Null
/// where it does not serve.
pub fn sortedGateUpInterleaved(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, aux: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, true)) return null;
    const ws = mlx.getShape(w);
    if (@rem(ws[1], 64) != 0) return null;
    if (aux.ctx == null or mlx.mlx_array_dtype(aux) != .float32 or mlx.mlx_array_ndim(aux) != 1 or mlx.getShape(aux)[0] != 4 + ws[0]) return null;
    const key = interleavedKey(x, w, idx, bits, group, mx);
    if (!armed(key, s) or !armedMapped(key, false, false, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, .{ .w = w, .sc = sc, .bi = bi, .sigtab = aux, .il = true }, bits, group, mx, key.plan, s);
    if (!il_engaged_logged) {
        il_engaged_logged = true;
        log.info("[gather-nax] interleaved soft-capped SwiGLU engaged: M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], ws[0], @divExact(ws[1], 2), mlx.getShape(x)[2] });
    }
    return out;
}

/// The interleaved gate_up's key: the paired kernel's plan, as its tiles hold a gate and an up product side by side
/// and read as many weight rows a tile as the paired kernel's.
fn interleavedKey(x: mlx.mlx_array, w: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool) CanaryKey {
    return mappedKey(x, w, idx, bits, group, mx, true);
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
    for (cases) |case| try testCase(case.rows, case.experts, case.n, case.k, case.bits, case.group, false, s);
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

test "segmented NAX sorted gather: the interleaved soft-capped SwiGLU epilogue is the soft-capped SwiGLU of the mapped products" {
    try requireNax();
    errdefer dropOwnLatch();
    // Every layout `bankLayoutOk` takes: NVFP4 g16 (the release), MXFP4 g32, affine 2, 3, 4 and 8 bits at g32, 64, 128.
    try interleavedCase(4, 16, true, 0x2267);
    try interleavedCase(4, 32, true, 0x2268);
    var seed: u64 = 0x2270;
    for ([_]u32{ 2, 3, 4, 8 }) |bits| for ([_]u32{ 32, 64, 128 }) |group| {
        seed += 1;
        try interleavedCase(bits, group, false, seed);
    };
}

test "segmented NAX sorted gather: a bank layout the mapped kernels do not decode is not taken" {
    try std.testing.expect(bankLayoutOk(4, 16, true, .uint8, null));
    try std.testing.expect(bankLayoutOk(4, 32, true, .uint8, null));
    try std.testing.expect(bankLayoutOk(4, 64, false, .bfloat16, .bfloat16));
    try std.testing.expect(bankLayoutOk(8, 64, false, .bfloat16, .bfloat16));
    // MXFP8, affine 5 and 6 bits, f16 scales, an affine bank without biases.
    try std.testing.expect(!bankLayoutOk(8, 32, true, .uint8, null));
    try std.testing.expect(!bankLayoutOk(5, 64, false, .bfloat16, .bfloat16));
    try std.testing.expect(!bankLayoutOk(6, 64, false, .bfloat16, .bfloat16));
    try std.testing.expect(!bankLayoutOk(4, 64, false, .float16, .float16));
    try std.testing.expect(!bankLayoutOk(4, 64, false, .bfloat16, null));
}

/// The interleaved epilogue against the f64 soft-capped SwiGLU of the plain mapped call's products, on a bank of
/// `bits` at `group` (`mx`: FP4) at Inkling 2 Mini's expert shape (2304 -> 2 x 1152, 128 experts, top 8), a short prompt.
fn interleavedCase(bits: u32, group: u32, mx: bool, bank_seed: u64) !void {
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const tokens: c_int = 700;
    const rows = tokens * 8;
    const experts: c_int = 128;
    const n2: c_int = 2304;
    const k: c_int = 2304;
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
    const bank = try randomBank(experts, n2, k, bits, group, mx, bank_seed, s);
    defer bank.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 2.0, bank.key, s));
    // Caps 4 and 25 as the release's, a per-expert scale spread around one.
    var aux_host: [4 + 128]f32 = undefined;
    aux_host[0] = 1.0 / 4.0;
    aux_host[1] = 4.0;
    aux_host[2] = 1.0 / 25.0;
    aux_host[3] = 25.0;
    for (aux_host[4..], 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 64.0;
    const aux = mlx.mlx_array_new_data(&aux_host, &[_]c_int{aux_host.len}, 1, .float32);
    defer _ = mlx.mlx_array_free(aux);
    const prod = (try sortedGatherMappedPrompt(x, row_map, bank.w, bank.sc, bank.bi, ids, bits, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(prod);
    const got = (try sortedGateUpInterleaved(x, row_map, bank.w, bank.sc, bank.bi, ids, aux, bits, group, mx, true, s)) orelse return error.KernelDeclinedTestShape;
    defer _ = mlx.mlx_array_free(got);
    var p32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p32);
    try mlx.check(mlx.mlx_astype(&p32, prod, .float32, s));
    var g32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g32);
    try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
    try mlx.check(mlx.mlx_array_eval(p32));
    try mlx.check(mlx.mlx_array_eval(g32));
    try std.testing.expectEqualSlices(c_int, &[_]c_int{ rows, 1, @divExact(n2, 2) }, mlx.getShape(got));
    const pd = (mlx.mlx_array_data_float32(p32) orelse return error.NoData)[0..mlx.mlx_array_size(p32)];
    const gd = (mlx.mlx_array_data_float32(g32) orelse return error.NoData)[0..mlx.mlx_array_size(g32)];
    const half: usize = @intCast(@divExact(n2, 2));
    var worst: f64 = 0;
    for (0..@intCast(rows)) |r| for (0..half) |i| {
        const sc = aux_host[4 + ids_data[r]];
        const g = pd[r * 2 * half + 2 * i] * sc;
        const u = pd[r * 2 * half + 2 * i + 1] * sc;
        const want: f64 = (std.math.tanh(@as(f64, g) * 0.25) * 4.0) * (std.math.tanh(@as(f64, u) / 25.0) * 25.0) / (1.0 + @exp(-@as(f64, g)));
        const have: f64 = gd[r * half + i];
        // A bf16 output: within 2^-7 of the f64 value, relative (one to two of its ulps).
        const err = @abs(have - want) / (@abs(want) * 0x1p-7 + 0x1p-30);
        worst = @max(worst, err);
    };
    std.debug.print("[gather-nax] interleaved SwiGLU epilogue, {s} {d}-bit g{d}: worst error {d:.3} of 2^-7 relative over {d} outputs\n", .{ std.mem.span(modeName(mx, group)), bits, group, worst, gd.len });
    try std.testing.expect(worst <= 1.0);
}

// Bar: at Inkling 2 Mini's 8192-token prompt chunk (128 experts, 2304 -> 2 x 1152, top 8: 512 rows an expert) the
// interleaved gate_up takes the paired seg 128 plan, and its bytes are those of the unpaired plan it took before, bit
// for bit, on the release's NVFP4 bank and on MXFP4 and affine 4-bit g64 ones.
test "segmented NAX sorted gather: the interleaved gate_up at a prompt chunk takes the paired plan, bit for bit" {
    try requireNax();
    errdefer dropOwnLatch();
    const s = mlx.gpuStream();
    const alloc = std.testing.allocator;
    const tokens: c_int = 8192;
    const rows = tokens * 8;
    const experts: c_int = 128;
    const n2: c_int = 2304;
    const k: c_int = 2304;
    const unpaired = plan(rows, experts, k, n2, false);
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
    var aux_host: [4 + 128]f32 = undefined;
    aux_host[0..4].* = .{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };
    for (aux_host[4..], 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 64.0;
    const aux = mlx.mlx_array_new_data(&aux_host, &[_]c_int{aux_host.len}, 1, .float32);
    defer _ = mlx.mlx_array_free(aux);
    const Layout = struct { bits: u32, group: u32, mx: bool };
    for ([_]Layout{ .{ .bits = 4, .group = 16, .mx = true }, .{ .bits = 4, .group = 32, .mx = true }, .{ .bits = 4, .group = 64, .mx = false } }, 0..) |c, i| {
        const bank = try randomBank(experts, n2, k, c.bits, c.group, c.mx, 0x2290 + i, s);
        defer bank.deinit();
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 2.0, bank.key, s));
        const key = interleavedKey(x, bank.w, ids, c.bits, c.group, c.mx);
        try std.testing.expectEqualDeep(Plan{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 }, key.plan);
        try std.testing.expect(!std.meta.eql(key.plan, unpaired));
        const got = (try sortedGateUpInterleaved(x, row_map, bank.w, bank.sc, bank.bi, ids, aux, c.bits, c.group, c.mx, true, s)) orelse return error.KernelDeclinedTestShape;
        defer _ = mlx.mlx_array_free(got);
        const want = try launchMapped(x, row_map, bank.w, bank.sc, bank.bi, ids, .{ .w = bank.w, .sc = bank.sc, .bi = bank.bi, .sigtab = aux, .il = true }, c.bits, c.group, c.mx, unpaired, s);
        defer _ = mlx.mlx_array_free(want);
        try expectBitEqual(got, want, s);
    }
}

/// `a` and `b` interleaved per rep after one warm run each: per-arm medians of the wall
/// time of the build plus the eval of what it returns.
fn abMedianMs(reps: comptime_int, ctx: BenchArm, a: BenchBuild, b: BenchBuild) ![2]f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var laps: [2][reps]u64 = undefined;
    for (0..reps + 1) |i| {
        for ([_]BenchBuild{ a, b }, 0..) |build, arm| {
            const mark = std.Io.Timestamp.now(io, .boot);
            const out = try build(ctx);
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
const BenchArm = struct { x: mlx.mlx_array, bank: Bank, up: ?Bank = null, row_map: mlx.mlx_array = .{ .ctx = null }, sigtab: mlx.mlx_array = .{ .ctx = null }, ids: mlx.mlx_array, plan: Plan, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream };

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
    if (env.get(.GQMM_UBENCH) == null) return error.SkipZigTest;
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
        // Inkling 2 Mini's NVFP4 experts: the interleaved gate_up's tile work (its epilogue aside) and the down.
        .{ .name = "inkling2 nvfp4 gate_up 2304->2304", .experts = 128, .top_k = 8, .n = 2304, .k = 2304, .bits = 4, .group = 16, .mx = true },
        .{ .name = "inkling2 nvfp4 down 1152->2304", .experts = 128, .top_k = 8, .n = 2304, .k = 1152, .bits = 4, .group = 16, .mx = true },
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
            const ms = try abMedianMs(5, arm, stock_build, port_build);
            const ref = try stock_build(arm);
            defer _ = mlx.mlx_array_free(ref);
            const got = try port_build(arm);
            defer _ = mlx.mlx_array_free(got);
            std.debug.print("[gqmm-ubench] {s} M={d}: stock {d:.2} ms, port {d:.2} ms = {d:.3}x ({s} bm={d} bk={d} gx={d} pad={d}, {s})\n", .{ shape.name, rows, ms[0], ms[1], ms[0] / ms[1], @tagName(p.sched), p.bm, p.bk, p.gx, p.pad, if (try arraysEqual(got, ref, s)) @as([]const u8, "bit-equal") else "DIFFERS" });
        }
    }
}
