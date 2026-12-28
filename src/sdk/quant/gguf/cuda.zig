//! The GGUF kernels on MLX's CUDA backend. The decoders and codebooks are the Metal ones
//! (`kernels.headerFor`), read through `cuda/common_header.cu`'s dialect shim; only the emitters, the
//! kernel bodies and this dispatch are per-backend.
//!
//! `dequant` is the kind that makes the path WORK: `kernels.linear` already materializes a weight
//! and takes MLX's GEMM past the matvec range (`dequantMatmul`), and MLX's GEMM runs on CUDA. The
//! fused matvec/gather kernels are a speed follow-up, per type, not a correctness one.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const quants = @import("quants.zig");
const GgmlType = quants.GgmlType;
const kernels = @import("kernels.zig");
const env = @import("../../../env.zig");

pub const Kind = enum { dequant, matvec, gather, gather_swiglu, gather_mma, matvec_q8, matvec_iq4nl, matvec_q4k, matvec_q6k, matvec_q5k, matvec_iq4xs, quant_q8_1, matvec_q4k_dp4a, matvec_q8_dp4a, matvec_q6k_dp4a, matvec_q5k_dp4a, matvec_iq4nl_dp4a, matvec_iq4xs_dp4a, gather_dp4a, gather_swiglu_dp4a, mmq_mma };

/// Warps per block of the matvec arms.
pub const MATVEC_WARPS: c_int = 4;

/// Threads per block of `dequant`. Its shared staging is BLOCK * unit * 4 bytes, so 32 keeps the
/// widest unit (256) inside 32 KiB.
pub const DEQUANT_BLOCK: c_int = 32;

/// Rows per warp and warps per block of the lane-per-unit matvec. A warp stages a unit's activations
/// once and reuses them down its rows, so more rows per warp is less activation traffic (2048x10752
/// went 322 -> 424 GB/s from 4 to 16 rows at one activation row) — bounded two ways: a lane holds
/// `rpt * per` accumulators plus `per` staged units, so the product is what fits in registers, and
/// the grid still needs blocks enough to fill the SMs (what the 2048x2048 weights hit).
/// MEASURED on sm_120 (diag `gguf-q8-ubench`).
pub fn matvecShape(rows: c_int, per: c_int) struct { rpt: c_int, warps: c_int } {
    const warps: c_int = 4;
    const min_blocks: c_int = 32;
    var rpt: c_int = 16;
    while (rpt > 1 and rpt * per > 16) rpt = @divExact(rpt, 2);
    while (rpt > 1 and @divFloor(rows + rpt * warps - 1, rpt * warps) < min_blocks) rpt = @divExact(rpt, 2);
    return .{ .rpt = rpt, .warps = warps };
}

/// The ubench forces a kernel instead of the pick in `matvec`.
pub var q8_kernel_force: ?Kind = null;
/// The ubench's shape sweep: rows per warp and warps per block of the lane-per-unit kernel.
pub var q8_rpt_force: ?c_int = null;
/// The MoE ubench's sweep: rows per warp of the gather.
pub var gather_rpt_force: ?c_int = null;
pub var q8_warps_force: ?c_int = null;

pub const Error = error{ UnsupportedType, CudaKernelCompileFailed, BadShape };

/// Types with a CUDA decoder. A type outside it is refused BY NAME (`kernels.unsupportedCuda`),
/// never served slower or silently wrong; the list grows as decoders are ported.
pub const types = kernels.all_types;

pub fn supports(ty: GgmlType) bool {
    return std.mem.indexOfScalar(GgmlType, &types, ty) != null;
}

/// Types this backend would rather read raw than let the loader transcode to MLX's affine layout:
/// our own kernel reads fewer bytes than the affine form and we control its speed. Only where a
/// per-type kernel exists — `matvec` for the rest is slower than MLX's affine matmul.
pub fn rawPreferred(ty: GgmlType) bool {
    if (!mlx.cudaAvailable()) return false;
    return ty == .q4_k or ty == .q5_k;
}

/// LOSSY, opt-in (`MLX_SERVE_GGUF_INT8_ACT`): activations to q8_1 and the dot through `__dp4a`, the
/// numerics llama.cpp's decode uses. Only where a dp4a kernel exists AND it is a win: q8_0 is
/// excluded because it is bandwidth-bound at the ceiling already, so dp4a buys it nothing and costs
/// accuracy (430 against 459 GB/s at one row, measured). q8_0's lever arm is the int8 GEMM instead.
pub fn int8Act(ty: GgmlType) bool {
    return leverApplies(ty, env.on(.MLX_SERVE_GGUF_INT8_ACT));
}

/// `int8Act` with the lever state passed in, so `pick` stays pure and testable.
fn leverApplies(ty: GgmlType, lever: bool) bool {
    return lever and ty != .q8_0 and dp4aKind(ty) != null;
}

/// The dp4a kernel for `ty`, null where none is written yet.
fn dp4aKind(ty: GgmlType) ?Kind {
    return switch (ty) {
        .q4_k => .matvec_q4k_dp4a,
        .q8_0 => .matvec_q8_dp4a,
        .q6_k => .matvec_q6k_dp4a,
        .q5_k => .matvec_q5k_dp4a,
        .iq4_nl => .matvec_iq4nl_dp4a,
        .iq4_xs => .matvec_iq4xs_dp4a,
        else => null,
    };
}

/// MoE decode: y = x w[ids]^T over an expert bank, one (token, expert) pair per instance. The CUDA
/// twin of `kernels.gatherLinear`'s per-pair arm, which is Metal-only; without it every MoE GGUF
/// fails to decode on CUDA (its prefill already goes through `dequantize` + `mlx_gather_mm`).
/// Rows per warp and warps per block for the gather. NOT Metal's `GATHER_RPT`/`GATHER_SIMDGROUPS`:
/// more rows per warp reuses a lane's staged activations down its rows, which took the plain matvec
/// from 322 to 424 GB/s, and the gather's `n_out` instances already supply the blocks that
/// `matvecShape`'s block-count floor is there to guarantee — so count them in it.
fn gatherShape(rows: c_int, n_out: c_int, min_blocks: c_int) struct { rpt: c_int, warps: c_int } {
    const warps: c_int = 4;
    var rpt: c_int = 16;
    while (rpt > 1 and @divFloor(rows + rpt * warps - 1, rpt * warps) * n_out < min_blocks) rpt = @divExact(rpt, 2);
    return .{ .rpt = rpt, .warps = warps };
}

pub fn gather(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, ids: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, n_out: c_int, xdiv: c_int, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    var sh = gatherShape(rows, n_out, 64);
    if (gather_rpt_force) |r| sh.rpt = r;
    const groups = @divFloor(rows + sh.rpt * sh.warps - 1, sh.rpt * sh.warps);
    var key = cfgKey(.gather, ty, in, row_bytes, rows, n_out, dt, out_shape);
    key.extra = xdiv;
    const config = cachedCfg(key) orelse blk: {
        const c = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "M", 1 }, .{ "RPT", sh.rpt }, .{ "XDIV", xdiv } }) |cst|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, cst[0], cst[1]));
        // Total threads per axis, as Metal: MLX divides by the block.
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, kernels.SIMD_WIDTH, sh.warps * groups, n_out));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, kernels.SIMD_WIDTH, sh.warps, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dt));
        rememberCfg(key, c);
        break :blk c;
    };

    const inputs = [_]mlx.mlx_array{ x, w, ids };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.gather, ty), in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Whether `gatherSwiGLU` serves `ty`: the types the generic gather body decodes (a dedicated kernel keeps its own).
pub fn swigluFusable(ty: GgmlType) bool {
    return serves(ty) and switch (ty) {
        .q4_k, .q5_k, .q6_k, .q8_0, .iq4_nl, .iq4_xs => false,
        else => true,
    };
}

/// `kernels.gatherSwiGLU` on CUDA: gate and up gathers plus the activation in one launch, [n_out, rows] out.
pub fn gatherSwiGLU(ty: GgmlType, x: mlx.mlx_array, wg: mlx.mlx_array, wu: mlx.mlx_array, ids: mlx.mlx_array, sigtab: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, n_out: c_int, xdiv: c_int, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    const sh = gatherShape(rows, n_out, 256);
    const groups = @divFloor(rows + sh.rpt * sh.warps - 1, sh.rpt * sh.warps);
    var key = cfgKey(.gather_swiglu, ty, in, row_bytes, rows, n_out, dt, out_shape);
    key.extra = xdiv;
    const config = cachedCfg(key) orelse blk: {
        const c = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "RPT", sh.rpt }, .{ "XDIV", xdiv } }) |cst|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, cst[0], cst[1]));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, kernels.SIMD_WIDTH, sh.warps * groups, n_out));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, kernels.SIMD_WIDTH, sh.warps, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dt));
        rememberCfg(key, c);
        break :blk c;
    };
    const inputs = [_]mlx.mlx_array{ x, wg, wu, ids, sigtab };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.gather_swiglu, ty), in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Whether the int8 gathers (`gatherDp4a`, `gatherSwiGLUDp4a`) serve `ty` at `in` inputs: the lever on and a type whose
/// integer decoder `dp4a_iq.cuh` carries.
pub fn int8Gather(ty: GgmlType, in: c_int) bool {
    if (!env.on(.MLX_SERVE_GGUF_INT8_ACT) or @mod(in, 32) != 0) return false;
    return switch (ty) {
        .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s => true,
        else => false,
    };
}

/// One launch of the int8 gathers: `xq` is `quantizeQ8_1` of x, `inputs` the kind's arrays in its input order.
fn gatherInt8(comptime kind: Kind, ty: GgmlType, inputs: []const mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, n_out: c_int, xdiv: c_int, dt: mlx.mlx_dtype, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = gatherShape(rows, n_out, if (kind == .gather_swiglu_dp4a) 256 else 64);
    const groups = @divFloor(rows + sh.rpt * sh.warps - 1, sh.rpt * sh.warps);
    var key = cfgKey(kind, ty, in, row_bytes, rows, n_out, dt, out_shape);
    key.extra = xdiv;
    const config = cachedCfg(key) orelse blk: {
        const c = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "RPT", sh.rpt }, .{ "XDIV", xdiv } }) |cst|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, cst[0], cst[1]));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, kernels.SIMD_WIDTH, sh.warps * groups, n_out));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, kernels.SIMD_WIDTH, sh.warps, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dt));
        rememberCfg(key, c);
        break :blk c;
    };
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(kind, ty), in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// `gather` over q8_1 activations `xq` (rows of `in` values, quantized by `quantizeQ8_1`), `dp4a` arithmetic.
pub fn gatherDp4a(ty: GgmlType, xq: mlx.mlx_array, w: mlx.mlx_array, ids: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, n_out: c_int, xdiv: c_int, dt: mlx.mlx_dtype, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return gatherInt8(.gather_dp4a, ty, &.{ xq, w, ids }, in, row_bytes, rows, n_out, xdiv, dt, out_shape, s);
}

/// `gatherSwiGLU` over q8_1 activations `xq`, `dp4a` arithmetic.
pub fn gatherSwiGLUDp4a(ty: GgmlType, xq: mlx.mlx_array, wg: mlx.mlx_array, wu: mlx.mlx_array, ids: mlx.mlx_array, sigtab: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, n_out: c_int, xdiv: c_int, dt: mlx.mlx_dtype, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    return gatherInt8(.gather_swiglu_dp4a, ty, &.{ xq, wg, wu, ids, sigtab }, in, row_bytes, rows, n_out, xdiv, dt, out_shape, s);
}

/// Rows per token tile of `gatherMma` (16, 32 or 64), what `runStarts` is asked to cut runs by: a tile pays one decode
/// of the expert's weights, so the taller the better until the runs are shorter than the tile.
pub fn mmaTileRows(pairs: c_int, experts: c_int) c_int {
    const per = @divFloor(pairs, experts);
    return if (per >= 48) 64 else if (per >= 24) 32 else 16;
}

/// Whether `gatherMma` decodes `ty`: a unit that divides the kernel's 64-weight K step, bf16 activations.
pub fn mmaServes(ty: GgmlType, in: c_int, rows: c_int, dt: mlx.mlx_dtype) bool {
    return serves(ty) and dt == .bfloat16 and @mod(in, 64) == 0 and @mod(rows, 8) == 0 and (ty.unitElems() == 32 or ty.unitElems() == 64);
}

/// Sorted MoE prefill on compressed banks: x [n, in] rows sorted by expert, `offs` / `tiles` from `runStarts` cut by
/// the tile height, w [experts, rows, row_bytes]. `lhs` [n] (null: none) names each sorted row's row of x. [n, rows] in x's dtype.
pub fn gatherMma(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, offs: mlx.mlx_array, tiles: mlx.mlx_array, lhs: ?mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, experts: c_int, bm: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const n: c_int = if (lhs) |l| @intCast(mlx.mlx_array_size(l)) else @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(in)));
    const dt = mlx.mlx_array_dtype(x);
    const out_shape = [_]c_int{ n, rows };
    var key = cfgKey(.gather_mma, ty, in, row_bytes, rows, experts, dt, &out_shape);
    key.extra = bm * 2 + @intFromBool(lhs != null);
    const config = cachedCfg(key) orelse blk: {
        const c = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &out_shape, out_shape.len, dt));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "E", experts }, .{ "BM", bm }, .{ "LHS", @intFromBool(lhs != null) } }) |cst|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, cst[0], cst[1]));
        const max_tiles = @divFloor(n + bm - 1, bm) + experts;
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, @divFloor(rows + 63, 64) * 128, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dt));
        rememberCfg(key, c);
        break :blk c;
    };
    const inputs = [_]mlx.mlx_array{ x, w, offs, tiles, lhs orelse offs };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.gather_mma, ty), in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Whether a kernel takes q8_1 activations (the LOSSY arm), so the caller quantizes x for it.
pub fn isDp4a(k: Kind) bool {
    return switch (k) {
        .matvec_q4k_dp4a, .matvec_q8_dp4a, .matvec_q6k_dp4a, .matvec_q5k_dp4a, .matvec_iq4nl_dp4a, .matvec_iq4xs_dp4a => true,
        else => false,
    };
}

/// Which per-type kernel serves a call of `m` rows over `in` inputs of `ty`, null for the generic
/// one. PURE so the precedence has a test: ORDER IS THE CONTRACT here. The lever is checked FIRST,
/// because an exact kernel checked before it made the lever DEAD for its type — iq4_nl and iq4_xs
/// had a dp4a kernel that nothing ever dispatched to, worth 8x at 8 rows and 21% of end-to-end
/// decode on an IQ4_NL pack. A dispatch regression is invisible to the correctness tests (every arm
/// computes the same answer, just slower), so this order is guarded by its own test, not by them.
pub fn pick(ty: GgmlType, m: c_int, in: c_int, lever: bool) ?Kind {
    if (m > kernels.MATVEC_MAX_ROWS) return null;
    // LOSSY, opt-in. The split-row kernels need the layout `isSplit` gives; q4_k/q5_k/iq4_xs read
    // plain blocks.
    if (leverApplies(ty, lever)) {
        if (ty == .q4_k or ty == .q5_k or ty == .iq4_xs or kernels.isSplit(ty, @intCast(in))) return dp4aKind(ty).?;
    }
    // EXACT, 1..8 rows: these dot one weight read against ALL M activation rows.
    const multi: ?Kind = switch (ty) {
        .q8_0 => if (kernels.isSplit(ty, @intCast(in))) .matvec_q8 else null,
        .iq4_nl => if (kernels.isSplit(ty, @intCast(in))) .matvec_iq4nl else null,
        .iq4_xs => .matvec_iq4xs,
        else => null,
    };
    if (multi) |k| return k;
    // EXACT, ONE row. The same multi-row transformation was tried on these three and REFUSED by
    // measurement: at 8 rows q4_k stayed at 7 GB/s, q5_k at 8, and q6_k FELL 18 -> 9. They are
    // load-issue bound, not weight-bandwidth bound — the dot re-reads x as 2-byte scalar loads, so M
    // rows cost M times the loads while saving only the one weight read. Past one row they belong on
    // the dp4a arm (q4_k 139, q5_k 175, q6_k 126 GB/s at 8 rows), which packs four weights per load;
    // an exact multi-row version needs vectorized x loads first.
    if (m == 1) return switch (ty) {
        .q4_k => .matvec_q4k,
        .q5_k => .matvec_q5k,
        .q6_k => if (kernels.isSplit(ty, @intCast(in))) .matvec_q6k else null,
        else => null,
    };
    return null;
}

/// MLX runs on CUDA and the type has a decoder here.
pub fn serves(ty: GgmlType) bool {
    return mlx.cudaAvailable() and supports(ty);
}

/// The Metal decoders behind the dialect shim. Same per-type file list as `kernels.headerFor`, so a
/// new codebook or decoder lands once.
fn headerFor(comptime kind: Kind, comptime ty: GgmlType) [:0]const u8 {
    const base = @embedFile("cuda/common_header.cu") ++ kernels.blocksFor(ty);
    return switch (kind) {
        .gather_dp4a, .gather_swiglu_dp4a => base ++ std.fmt.comptimePrint("#define TY {d}\n", .{@intFromEnum(ty)}) ++ @embedFile("cuda/dp4a_iq.cuh"),
        else => base,
    };
}

/// The weight side of the int8 mma GEMM, per type: how a group's 4-weight word and its two scales
/// come out of that type's blocks. A type with no prelude is not served (`mmqServes`).
fn mmaPrelude(comptime ty: GgmlType) [:0]const u8 {
    return switch (ty) {
        // Split row: nu payloads of 32 B then nu fp16 scales. No offset.
        .q8_0 =>
        \\#define GG_HAS_MIN 0
        \\#define GG_BWORD(bp, u, wi) (*(const int *)((bp) + (size_t)(u) * 32 + (wi) * 4))
        \\#define GG_BSCALE(bp, u, sc, mn) do { (sc) = gg_half((bp) + (size_t)nu * 32 + (size_t)(u) * 2, 0); (mn) = 0.0f; } while (0)
        \\
        ,
        // Raw 144-B blocks of 256: d, dmin, 12 B of 6-bit scale/min pairs, 128 B of nibbles. A group
        // is a 32-weight sub-block su: weight i is nibble (su%2) of byte 16 + 32*(su/2) + i, so one
        // word is four nibbles of one aligned int. value = d*sc*q - dmin*mn.
        .q4_k =>
        \\#define GG_HAS_MIN 1
        \\#define GG_BWORD(bp, u, wi) (int)((*(const unsigned *)((bp) + (size_t)((u) / 8) * 144 + 16 + (size_t)(((u) % 8) / 2) * 32 + (wi) * 4) >> (4 * ((u) % 2))) & 0x0F0F0F0FU)
        \\#define GG_BSCALE(bp, u, sc, mn) do { const uint8_t *bb_ = (bp) + (size_t)((u) / 8) * 144; float s_, m_; gg_scale_min_k4((u) % 8, bb_ + 4, s_, m_); (sc) = gg_half(bb_, 0) * s_; (mn) = gg_half(bb_, 2) * m_; } while (0)
        \\
        ,
        // Same 256-weight block as q4_k but 176 B, qs at 48, plus a high-bit plane at 16: bit
        // (2j + h) of qh[l] is weight l's 5th bit. Four of those bits come out of one aligned int.
        .q5_k =>
        \\#define GG_HAS_MIN 1
        \\#define GG_BWORD(bp, u, wi) (int)(((*(const unsigned *)((bp) + (size_t)((u) / 8) * 176 + 48 + (size_t)(((u) % 8) / 2) * 32 + (wi) * 4) >> (4 * ((u) % 2))) & 0x0F0F0F0FU) | (((*(const unsigned *)((bp) + (size_t)((u) / 8) * 176 + 16 + (wi) * 4) >> (2 * (((u) % 8) / 2) + ((u) % 2))) & 0x01010101U) << 4))
        \\#define GG_BSCALE(bp, u, sc, mn) do { const uint8_t *bb_ = (bp) + (size_t)((u) / 8) * 176; float s_, m_; gg_scale_min_k4((u) % 8, bb_ + 4, s_, m_); (sc) = gg_half(bb_, 0) * s_; (mn) = gg_half(bb_, 2) * m_; } while (0)
        \\
        ,
        // IQ4_NL and IQ4_XS: a nibble is a CODEBOOK index, so a word is four `kvalues_iq4nl` lookups
        // rather than bit arithmetic, and both share the nibble order (low of byte j is weight j,
        // high is weight 16+j). Neither carries an offset.
        // Split row: nu payloads of 16 B (32 weights) then nu fp16 scales.
        .iq4_nl => iq4_nibble_macros ++
            \\#define GG_HAS_MIN 0
            \\#define GG_BWORD(bp, u, wi) GG_NIBW((bp) + (size_t)(u) * 16 + GG_NIBO(wi), GG_NIBS(wi))
            \\#define GG_BSCALE(bp, u, sc, mn) do { (sc) = gg_half((bp) + (size_t)nu * 16 + (size_t)(u) * 2, 0); (mn) = 0.0f; } while (0)
            \\
        ,
        // Raw 136-B blocks of 256: d, scales_h (2 B), scales_l (4 B), then 8 x 16 B of nibbles. The
        // sub-block's scale is 6 bits across scales_l/scales_h, biased by 32 and signed.
        .iq4_xs => iq4_nibble_macros ++
            \\#define GG_HAS_MIN 0
            \\#define GG_BWORD(bp, u, wi) GG_NIBW((bp) + (size_t)((u) / 8) * 136 + 8 + (size_t)((u) % 8) * 16 + GG_NIBO(wi), GG_NIBS(wi))
            \\#define GG_BSCALE(bp, u, sc, mn) do { const uint8_t *bb_ = (bp) + (size_t)((u) / 8) * 136; const unsigned ib_ = (u) % 8; const unsigned sh_ = (unsigned)bb_[2] | ((unsigned)bb_[3] << 8); const unsigned ls_ = ((bb_[4 + ib_ / 2] >> (4 * (ib_ % 2))) & 0xF) | (((sh_ >> (2 * ib_)) & 3) << 4); (sc) = gg_half(bb_, 0) * (float)((int)ls_ - 32); (mn) = 0.0f; } while (0)
            \\
        ,
        else => "",
    };
}

/// The codebook word shared by the two IQ4 preludes: `GG_NIBW(p, sh)` packs four
/// `kvalues_iq4nl` lookups taken from nibble `sh` of p[0..4].
const iq4_nibble_macros =
    \\#define GG_NIBO(wi) ((wi) < 4 ? (wi) * 4 : (wi) * 4 - 16)
    \\#define GG_NIBS(wi) ((wi) < 4 ? 0 : 4)
    \\#define GG_NIB(p, sh, k) ((unsigned)(unsigned char)kvalues_iq4nl[((p)[k] >> (sh)) & 0xF] << (8 * (k)))
    \\#define GG_NIBW(p, sh) (int)(GG_NIB(p, sh, 0) | GG_NIB(p, sh, 1) | GG_NIB(p, sh, 2) | GG_NIB(p, sh, 3))
    \\
;

/// The decode body the MoE gather runs for `ty`: its own per-type decoder where one exists (the
/// generic byte-load body costs q4_k 244 -> ~100 GB/s), else the generic one. Both read the bank
/// through GG_W and the activations through GG_X, which is all that makes a matvec a gather.
fn gatherBody(comptime ty: GgmlType) [:0]const u8 {
    return switch (ty) {
        .q4_k => @embedFile("cuda/matvec_q4k.cu"),
        .q5_k => @embedFile("cuda/matvec_q5k.cu"),
        .q8_0 => @embedFile("cuda/matvec_q8.cu"),
        .q6_k => @embedFile("cuda/matvec_q6k.cu"),
        .iq4_nl => @embedFile("cuda/matvec_iq4nl.cu"),
        .iq4_xs => @embedFile("cuda/matvec_iq4xs.cu"),
        else => @embedFile("cuda/matvec.cu"),
    };
}

/// The IQ codebook in shared memory, `DEQ_AT` reading it there: from `__constant__` memory a lookup at a
/// data-dependent index serialises across the warp. Every thread reaches the barrier (no early return before it).
fn stagedGrid(comptime ty: GgmlType) []const u8 {
    const g = comptime kernels.gridOf(ty) orelse return "";
    return std.fmt.comptimePrint(
        \\__shared__ {s} gg_grid[{d}];
        \\for (unsigned i = threadIdx.y * blockDim.x + threadIdx.x; i < {d}; i += blockDim.x * blockDim.y) gg_grid[i] = {s}[i];
        \\__syncthreads();
        \\#undef DEQ_AT
        \\#define DEQ_AT(w, row, blk, u, o) deq_{s}((w) + ((size_t)(row) * NB + (blk)) * BB, u, o, gg_grid)
        \\
    , .{ g.elem, g.len, g.len, g.table, @tagName(ty) });
}

/// `kernels.prelude` is dialect-free (its `uint` comes from the shim), so the block constants and
/// DEQ_AT are shared too; NU bounds `dequant`'s rounded-up grid.
fn source(comptime kind: Kind, comptime ty: GgmlType) [:0]const u8 {
    return kernels.preludeFor(ty) ++ switch (kind) {
        .dequant => @embedFile("cuda/dequant.cu"),
        // The codebook stays in __constant__ memory here; Metal stages it in threadgroup memory first.
        .matvec => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ stagedGrid(ty) ++ @embedFile("cuda/matvec.cu"),
        // MoE decode: instance z is one (token, expert) pair, `ids[z]` its expert in the bank
        // w [experts, N, row bytes] and z / XDIV its activation row (XDIV = experts per token, 1
        // when the rows come already gathered). The SAME body as `.matvec`, so a new decoder lands
        // once for both kinds and both backends.
        .gather => "#define GG_W (w + (size_t)ids[z] * N * ROWB)\n#define GG_X (x + (size_t)(z / XDIV) * K)\n" ++ stagedGrid(ty) ++ gatherBody(ty),
        .gather_swiglu => stagedGrid(ty) ++ @embedFile("cuda/gather_swiglu.cu"),
        // The same two over q8_1 activations and `__dp4a`: the codebook is staged by the body itself (`dp_grid`).
        .gather_dp4a => "#define PAIR 0\n" ++ @embedFile("cuda/gather_dp4a.cu"),
        .gather_swiglu_dp4a => "#define PAIR 1\n" ++ @embedFile("cuda/gather_dp4a.cu"),
        .gather_mma => stagedGrid(ty) ++ @embedFile("cuda/gather_mma.cu"),
        .matvec_q8 => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_q8.cu"),
        .matvec_iq4nl => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_iq4nl.cu"),
        .matvec_q4k => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_q4k.cu"),
        .matvec_q6k => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_q6k.cu"),
        .matvec_q5k => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_q5k.cu"),
        .matvec_iq4xs => "#define GG_W w\n#define GG_X (x + (size_t)z * M * K)\n" ++ @embedFile("cuda/matvec_iq4xs.cu"),
        .quant_q8_1 => @embedFile("cuda/quant_q8_1.cu"),
        .matvec_q4k_dp4a => @embedFile("cuda/matvec_q4k_dp4a.cu"),
        .matvec_q8_dp4a => @embedFile("cuda/matvec_q8_dp4a.cu"),
        .matvec_q6k_dp4a => @embedFile("cuda/matvec_q6k_dp4a.cu"),
        .matvec_q5k_dp4a => @embedFile("cuda/matvec_q5k_dp4a.cu"),
        .matvec_iq4nl_dp4a => @embedFile("cuda/matvec_iq4nl_dp4a.cu"),
        .matvec_iq4xs_dp4a => @embedFile("cuda/matvec_iq4xs_dp4a.cu"),
        // The int8 mma GEMM: one body, the weight type's unpacking supplied as its prelude.
        .mmq_mma => mmaPrelude(ty) ++ @embedFile("cuda/mmq_mma.cu"),
    };
}

/// A dispatch's config is built from its shapes alone, so one per (kind, type, geometry) is reused for
/// the life of the process: a decode forward issues ~150 of these, and rebuilding one costs ten FFI
/// calls (new, output arg, the template ints, two grid setters, free) — enough to eat what fusing the
/// SwiGLU saved. MLX reuses a config across applies, as the Metal arms already rely on.
const CfgKey = struct {
    kind: Kind,
    ty: GgmlType,
    in: c_int,
    row_bytes: c_int,
    rows: c_int,
    m: c_int,
    dt: mlx.mlx_dtype,
    nd: u8,
    shape: [8]c_int,
    /// A dispatch parameter the shapes do not carry (the gather's XDIV); 0 where there is none.
    extra: c_int = 0,
};

const Cfg = struct { key: CfgKey, cfg: mlx.mlx_fast_cuda_kernel_config };
var cfgs: [192]Cfg = undefined;
var cfg_count: usize = 0;

fn cachedCfg(key: CfgKey) ?mlx.mlx_fast_cuda_kernel_config {
    for (cfgs[0..cfg_count]) |c| if (std.meta.eql(c.key, key)) return c.cfg;
    return null;
}

fn rememberCfg(key: CfgKey, cfg: mlx.mlx_fast_cuda_kernel_config) void {
    if (cfg_count == cfgs.len) return; // a model past the cache keeps the old per-call cost
    cfgs[cfg_count] = .{ .key = key, .cfg = cfg };
    cfg_count += 1;
}

fn cfgKey(kind: Kind, ty: GgmlType, in: c_int, row_bytes: c_int, rows: c_int, m: c_int, dt: mlx.mlx_dtype, out_shape: []const c_int) CfgKey {
    var k = CfgKey{ .kind = kind, .ty = ty, .in = in, .row_bytes = row_bytes, .rows = rows, .m = m, .dt = dt, .nd = @intCast(out_shape.len), .shape = @splat(0) };
    @memcpy(k.shape[0..out_shape.len], out_shape);
    return k;
}

/// One compiled kernel per (kind, type), built on first use. Only the inference thread calls MLX.
fn kernelFor(comptime kind: Kind, comptime ty: GgmlType) Error!mlx.mlx_fast_cuda_kernel {
    const Cache = struct {
        const key = .{ kind, ty };
        var kernel: ?mlx.mlx_fast_cuda_kernel = null;
    };
    _ = Cache.key;
    if (Cache.kernel) |k| return k;
    const input_names = switch (kind) {
        .dequant => [_][*:0]const u8{"w"},
        .matvec, .matvec_q8, .matvec_iq4nl, .matvec_q4k, .matvec_q6k, .matvec_q5k, .matvec_iq4xs => [_][*:0]const u8{ "x", "w" },
        .gather => [_][*:0]const u8{ "x", "w", "ids" },
        .gather_swiglu => [_][*:0]const u8{ "x", "wg", "wu", "ids", "sigtab" },
        .gather_dp4a => [_][*:0]const u8{ "xq", "w", "ids" },
        .gather_swiglu_dp4a => [_][*:0]const u8{ "xq", "wg", "wu", "ids", "sigtab" },
        .gather_mma => [_][*:0]const u8{ "x", "w", "offs", "tiles", "lhs" },
        .quant_q8_1 => [_][*:0]const u8{"x"},
        .matvec_q4k_dp4a, .matvec_q8_dp4a, .matvec_q6k_dp4a, .matvec_q5k_dp4a, .matvec_iq4nl_dp4a, .matvec_iq4xs_dp4a, .mmq_mma => [_][*:0]const u8{ "xq", "w" },
    };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    // `dequant` stages a block's units in shared memory so the write out is coalesced: the widest
    // unit (256 weights) at the largest block (64 threads) in 4 bytes is 64 KiB, so cap the block by
    // the 48 KiB a kernel gets without opting in, which `dequantize` honours when it sizes the grid.
    const shared: c_int = if (kind == .dequant) @intCast(DEQUANT_BLOCK * @as(c_int, @intCast(ty.unitElems())) * 4) else 0;
    const k = mlx.mlx_fast_cuda_kernel_new(
        "gguf_" ++ @tagName(kind) ++ "_" ++ @tagName(ty),
        in_vec,
        out_vec,
        comptime source(kind, ty),
        comptime headerFor(kind, ty),
        true,
        shared,
    );
    if (k.ctx == null) return error.CudaKernelCompileFailed;
    Cache.kernel = k;
    return k;
}

fn kernel(comptime kind: Kind, ty: GgmlType) Error!mlx.mlx_fast_cuda_kernel {
    inline for (types) |t| if (t == ty) return kernelFor(kind, t);
    return error.UnsupportedType;
}

/// w [rows, row_bytes] -> [rows, in_features] in `dtype`, the CUDA twin of `kernels.dequantize`.
pub fn dequantize(ty: GgmlType, w: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const unit: c_int = @intCast(ty.unitElems());
    const n_units = rows * @divExact(in, unit);
    const group: c_int = @min(n_units, DEQUANT_BLOCK);

    const out_shape = [_]c_int{ rows, in };
    const key = cfgKey(.dequant, ty, in, row_bytes, rows, 1, dtype, &out_shape);
    const config = cachedCfg(key) orelse blk: {
        const c = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &out_shape, out_shape.len, dtype));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{.{ "NU", n_units }}) |cst|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, cst[0], cst[1]));
        // Total threads per axis, as Metal: MLX divides by the block.
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, n_units, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, group, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dtype));
        rememberCfg(key, c);
        break :blk c;
    };

    const inputs = [_]mlx.mlx_array{w};
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.dequant, ty), in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Activations [m, K] to q8_1 blocks: m * K/32 blocks of 36 bytes, llama.cpp's layout.
pub fn quantizeQ8_1(x: mlx.mlx_array, in: c_int, m: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const nblk = m * @divExact(in, 32);
    const dt = mlx.mlx_array_dtype(x);
    const out_shape = [_]c_int{nblk * 36};
    const key = cfgKey(.quant_q8_1, .q8_0, in, 36, nblk, m, dt, &out_shape);
    const cached = cachedCfg(key);
    const config = cached orelse mlx.mlx_fast_cuda_kernel_config_new();
    if (cached == null) {
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &out_shape, 1, .uint8));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "K", in));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "NBLK", nblk));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, @divFloor(nblk + 63, 64) * 64, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 64, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
        rememberCfg(key, config);
    }
    const ins = [_]mlx.mlx_array{x};
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.quant_q8_1, .q8_0), in_vec, config, s));
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_vector_array_get(&o, outs, 0));
    return o;
}

/// Rows past which the int8 mma GEMM loses to materialize + MLX's GEMM. MEASURED on sm_120 (the
/// 2048x10752 gate, GB/s of weight stream, GEMM vs materialize + cuBLAS) at 16/32/48/64/96/128 rows:
///   q8_0   200/197/179/168/116/108 vs 70/64/64/65/57/58
///   q5_k   102/ 87/ 90/ 81/ 57/ 54 vs 38/37/36/36/35/34
///   q4_k    88/ 81/ 68/ 71/ 45/ 46 vs 38/37/36/35/34/33
///   iq4_nl  71/ 67/ 62/ 60/ 38/ 38 vs 45/37/37/35/40/33
///   iq4_xs  64/ 62/ 54/ 56/ 34/ 31 vs 37/34/35/39/32/31
/// Then 512 and 2048 rows tie or lose for every type, where it is memory-bound.
/// So a full PREFILL CHUNK (2048) is still not served: the kernel is at ~6% of the measured mma
/// issue rate there, bound by its staging barrier, and closing it needs double buffering (and
/// probably a 128x128 tile, which only pays off once there is something to overlap the barrier
/// with). What this does serve is short prompts and batched widths.
pub const MMQ_MAX_ROWS: c_int = 128;

/// Whether the tiled int8 GEMM serves this call: the width where it wins, lever on, a type with a
/// kernel.
pub fn mmqServes(ty: GgmlType, in: c_int, m: c_int) bool {
    if (!env.on(.MLX_SERVE_GGUF_INT8_ACT)) return false;
    if (m <= kernels.MATVEC_MAX_ROWS or m > MMQ_MAX_ROWS) return false;
    // Each prelude assumes its type's row layout: q8_0 the split one, q4_k whole 256-weight blocks.
    return switch (ty) {
        .q8_0, .iq4_nl => kernels.isSplit(ty, @intCast(in)),
        .q4_k, .q5_k, .iq4_xs => @mod(in, 256) == 0,
        else => false,
    };
}

/// y = x w^T for prefill widths through the tiled int8 GEMM. `out_shape` is x's shape with its last
/// axis replaced by `rows`.
pub fn mmq(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, m: c_int, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    // Must match the GG_* defines in mmq_mma.cu.
    const NT: c_int = 64;
    const MT: c_int = 64;
    const THREADS: c_int = 128;
    const key = cfgKey(.mmq_mma, ty, in, row_bytes, rows, m, dt, out_shape);
    const cached = cachedCfg(key);
    const config = cached orelse mlx.mlx_fast_cuda_kernel_config_new();
    if (cached == null) {
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, out_shape.ptr, out_shape.len, dt));
        for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "MROWS", m } }) |c|
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, c[0], c[1]));
        // y = token tiles, z = weight-row tiles.
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, THREADS, @divFloor(m + MT - 1, MT), @divFloor(rows + NT - 1, NT)));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, THREADS, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
        rememberCfg(key, config);
    }
    const xq = try quantizeQ8_1(x, in, m, s);
    defer _ = mlx.mlx_array_free(xq);
    const inputs = [_]mlx.mlx_array{ xq, w };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(.mmq_mma, ty), in_vec, config, s));
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_vector_array_get(&o, outs, 0));
    return o;
}

/// x [..., in] times w^T -> [..., rows], straight off the blocks. The Metal dispatch's shape: one warp per `rpt`
/// rows, `SIMDGROUPS` warps per block, instance z over each group of `per` activation rows.
pub fn matvec(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, in: c_int, row_bytes: c_int, rows: c_int, m: c_int, out_shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const forced = q8_kernel_force;
    // Which per-type kernel serves this call, if any. Spelled as a block because a chained
    // `else null orelse if ...` silently sent q4_k/q5_k/q6_k to the generic kernel at one row
    // (232 -> 43 GB/s); the correctness tests cannot see that, only the ubench can.
    const fast: ?Kind = if (forced) |f| (if (f == .matvec) null else f) else pick(ty, m, in, env.on(.MLX_SERVE_GGUF_INT8_ACT));
    const q8 = fast != null;
    const per = kernels.rowsPerInstance(m);
    const dt = mlx.mlx_array_dtype(x);

    const mkey = cfgKey(if (q8) (forced orelse .matvec_q8) else .matvec, ty, in, row_bytes, rows, m, dt, out_shape);
    const cached = cachedCfg(mkey);
    const config = cached orelse mlx.mlx_fast_cuda_kernel_config_new();
    if (cached == null) {
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, out_shape.ptr, out_shape.len, dt));
        if (q8) {
            for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{.{ "N", rows }}) |c|
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, c[0], c[1]));
            {
                // Lane per unit, RPT rows per warp: x is staged once and reused down the rows.
                const sh = matvecShape(rows, per);
                const r = q8_rpt_force orelse sh.rpt;
                const warps = q8_warps_force orelse sh.warps;
                const g = @divFloor(rows + r * warps - 1, r * warps);
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "M", per));
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "RPT", r));
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, kernels.SIMD_WIDTH, warps * g, @divExact(m, per)));
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, kernels.SIMD_WIDTH, warps, 1));
            }
        } else {
            // The generic kernels take the same measured shape; `matvecRpt`'s is tuned for Metal's simdgroups.
            const sh = matvecShape(rows, per);
            const warps = sh.warps;
            const g = @divFloor(rows + sh.rpt * warps - 1, sh.rpt * warps);
            for (kernels.layoutConsts(ty, in, row_bytes) ++ [_]kernels.Const{ .{ "N", rows }, .{ "M", per }, .{ "RPT", sh.rpt } }) |c|
                try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, c[0], c[1]));
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, kernels.SIMD_WIDTH, warps * g, @divExact(m, per)));
            try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, kernels.SIMD_WIDTH, warps, 1));
        }
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
        rememberCfg(mkey, config);
    }

    // The dp4a arm takes q8_1 activations in place of x.
    var xq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xq);
    const dp4a = isDp4a(fast orelse .matvec);
    if (dp4a) xq = try quantizeQ8_1(x, in, m, s);
    const inputs = [_]mlx.mlx_array{ if (dp4a) xq else x, w };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, switch (fast orelse .matvec) {
        .matvec_q8 => try kernel(.matvec_q8, ty),
        .matvec_iq4nl => try kernel(.matvec_iq4nl, ty),
        .matvec_q4k => try kernel(.matvec_q4k, ty),
        .matvec_q6k => try kernel(.matvec_q6k, ty),
        .matvec_q5k => try kernel(.matvec_q5k, ty),
        .matvec_iq4xs => try kernel(.matvec_iq4xs, ty),
        .matvec_q4k_dp4a => try kernel(.matvec_q4k_dp4a, ty),
        .matvec_q8_dp4a => try kernel(.matvec_q8_dp4a, ty),
        .matvec_q6k_dp4a => try kernel(.matvec_q6k_dp4a, ty),
        .matvec_q5k_dp4a => try kernel(.matvec_q5k_dp4a, ty),
        .matvec_iq4nl_dp4a => try kernel(.matvec_iq4nl_dp4a, ty),
        .matvec_iq4xs_dp4a => try kernel(.matvec_iq4xs_dp4a, ty),
        else => try kernel(.matvec, ty),
    }, in_vec, config, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

// ── tests ──

/// Kernel timings on this box move 10-20% run to run (clocks, other work on the card), enough to
/// fit noise instead of an effect. Every number below is the BEST of `PASSES` passes: the least
/// disturbed run, the standard bar for a kernel microbench.
const PASSES = 3;

/// The card idles at 180 MHz and ramps to 3090 under load, so the FIRST shape of a run is measured
/// mid-ramp (q8_0 read 210 GB/s there against 466 warm). Burn a little work before the table.
fn rampClocks(s: mlx.mlx_stream) !void {
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 2048, 2048 }, 2, .bfloat16, s));
    for (0..40) |_| {
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, x, x, s));
        try mlx.check(mlx.mlx_array_eval(y));
    }
}

fn bestSecs(a: std.mem.Allocator, iters: usize, ctx: anytype) !f64 {
    var best: f64 = std.math.floatMax(f64);
    for (0..PASSES) |_| {
        const ys = try a.alloc(mlx.mlx_array, iters);
        defer a.free(ys);
        const t0 = nowNs();
        for (ys) |*y| y.* = try ctx.run();
        for (ys) |y| try mlx.check(mlx.mlx_array_eval(y));
        const secs = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 / @as(f64, @floatFromInt(iters));
        for (ys) |y| _ = mlx.mlx_array_free(y);
        best = @min(best, secs);
    }
    return best;
}

/// Nanosecond monotonic clock: a matvec of these shapes runs in tens of microseconds, under the
/// millisecond resolution `crt.monotonicMs` offers.
fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, @intCast(ts.sec)) * 1_000_000_000 + @as(i128, @intCast(ts.nsec));
}

test "gguf q8_0 decode matvec ubench: GB/s per kernel over the LFM2 shapes (diag gguf-q8-ubench)" {
    if (env.get(.GGUF_Q8_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const ITERS = 200;
    try rampClocks(s);
    // One decode forward of LFM2.5-2.6B Q8_0: 30 blocks, 2048-dim, 10752 FFN.
    const shapes = [_]struct { name: []const u8, k: c_int, n: c_int, per: f64 }{
        .{ .name = "ffn_gate", .k = 2048, .n = 10752, .per = 30 },
        .{ .name = "ffn_up", .k = 2048, .n = 10752, .per = 30 },
        .{ .name = "ffn_down", .k = 10752, .n = 2048, .per = 30 },
        .{ .name = "conv_in", .k = 2048, .n = 6144, .per = 22 },
        .{ .name = "conv_out", .k = 2048, .n = 2048, .per = 22 },
        .{ .name = "attn_out", .k = 2048, .n = 2048, .per = 8 },
    };
    const kinds = [_]Kind{ .matvec, .matvec_q8 };
    std.debug.print("\n[gguf-q8-ubench] shape      K     N   per  |", .{});
    for (kinds) |kd| std.debug.print(" {s:>16}", .{@tagName(kd)});
    std.debug.print("   (GB/s)\n", .{});

    var totals: [kinds.len]f64 = @splat(0);
    for (shapes) |sh| {
        const rb = kernels.rowBytes(.q8_0, @intCast(sh.k));
        const bytes = @as(usize, @intCast(sh.n)) * rb;
        const raw = try a.alloc(u8, bytes);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x9E3);
        prng.random().bytes(raw);
        // Every scale a finite 1.0 (0x3C00): random fp16 bytes would be NaN half the time.
        const nu = @divExact(@as(usize, @intCast(sh.k)), 32);
        for (0..@intCast(sh.n)) |r| for (0..nu) |u| {
            raw[r * rb + nu * 32 + u * 2] = 0x00;
            raw[r * rb + nu * 32 + u * 2 + 1] = 0x3C;
        };
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ sh.n, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, sh.k }, 2, .bfloat16, s));

        std.debug.print("[gguf-q8-ubench] {s:<9} {d:>5} {d:>5} {d:>5.0}  |", .{ sh.name, sh.k, sh.n, sh.per });
        for (kinds, 0..) |kd, ki| {
            q8_kernel_force = kd;
            defer q8_kernel_force = null;
            // Warm the JIT and the pool, then time. Every dispatch is QUEUED and the stream is synced
            // once at the end: a per-call eval would price MLX's own round trip, not the kernel.
            for (0..3) |_| {
                const y0 = try matvec(.q8_0, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
                defer _ = mlx.mlx_array_free(y0);
                try mlx.check(mlx.mlx_array_eval(y0));
            }
            const ys = try a.alloc(mlx.mlx_array, ITERS);
            defer a.free(ys);
            const t0 = nowNs();
            for (ys) |*y| y.* = try matvec(.q8_0, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
            for (ys) |y| try mlx.check(mlx.mlx_array_eval(y));
            const secs = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 / @as(f64, ITERS);
            for (ys) |y| _ = mlx.mlx_array_free(y);
            const gbs = @as(f64, @floatFromInt(bytes)) / secs / 1e9;
            totals[ki] += sh.per * secs;
            std.debug.print(" {d:>16.1}", .{gbs});
        }
        std.debug.print("\n", .{});
    }
    std.debug.print("[gguf-q8-ubench] per-forward matvec ms:", .{});
    for (kinds, 0..) |kd, ki| std.debug.print("  {s}={d:.2}", .{ @tagName(kd), totals[ki] * 1000 });
    std.debug.print("   (decode budget at 146 tok/s = 6.85 ms)\n", .{});
}

test "gguf k-quant decode matvec ubench: GB/s of the per-type kernels over the Qwen4 shapes (diag gguf-q8-ubench)" {
    if (env.get(.GGUF_Q8_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const ITERS = 200;
    try rampClocks(s);
    const shapes = [_]struct { ty: GgmlType, k: c_int, n: c_int }{
        .{ .ty = .q4_k, .k = 2048, .n = 8192 },
        .{ .ty = .q4_k, .k = 2048, .n = 4096 },
        .{ .ty = .q5_k, .k = 2048, .n = 248320 },
        .{ .ty = .q5_k, .k = 2048, .n = 512 },
        .{ .ty = .q5_k, .k = 512, .n = 2048 },
        .{ .ty = .q6_k, .k = 2048, .n = 8192 },
        .{ .ty = .q6_k, .k = 4096, .n = 2048 },
        .{ .ty = .q6_k, .k = 2048, .n = 512 },
    };
    std.debug.print("\n", .{});
    for (shapes) |sh| {
        const rb = kernels.rowBytes(sh.ty, @intCast(sh.k));
        const bytes = @as(usize, @intCast(sh.n)) * rb;
        const raw = try a.alloc(u8, bytes);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x9E3);
        prng.random().bytes(raw);
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ sh.n, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, sh.k }, 2, .bfloat16, s));
        for (0..3) |_| {
            const y0 = try matvec(sh.ty, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
            defer _ = mlx.mlx_array_free(y0);
            try mlx.check(mlx.mlx_array_eval(y0));
        }
        const ys = try a.alloc(mlx.mlx_array, ITERS);
        defer a.free(ys);
        const t0 = nowNs();
        for (ys) |*y| y.* = try matvec(sh.ty, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
        for (ys) |y| try mlx.check(mlx.mlx_array_eval(y));
        const secs = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 / @as(f64, ITERS);
        for (ys) |y| _ = mlx.mlx_array_free(y);
        std.debug.print("[gguf-kq-ubench] {s:<5} K={d:>5} N={d:>6}  {d:>6.1} GB/s  {d:>7.1} us\n", .{ @tagName(sh.ty), sh.k, sh.n, @as(f64, @floatFromInt(bytes)) / secs / 1e9, secs * 1e6 });
    }
}

test "gguf gather_mma ubench: the compressed-bank prefill GEMM at 16 and 64 rows per expert (diag gguf-q8-ubench)" {
    if (env.get(.GGUF_Q8_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    try rampClocks(s);
    const E: c_int = 256;
    const shapes = [_]struct { ty: GgmlType, k: c_int, n: c_int }{
        .{ .ty = .iq2_s, .k = 2048, .n = 512 },
        .{ .ty = .iq3_xxs, .k = 512, .n = 2048 },
        .{ .ty = .iq2_xxs, .k = 2048, .n = 512 },
    };
    for ([_]c_int{ 16, 64 }) |per| {
        for (shapes) |sh| {
            const rb = kernels.rowBytes(sh.ty, @intCast(sh.k));
            const bytes = @as(usize, @intCast(E)) * @as(usize, @intCast(sh.n)) * rb;
            const raw = try a.alloc(u8, bytes);
            defer a.free(raw);
            var prng = std.Random.DefaultPrng.init(0x9E3);
            prng.random().bytes(raw);
            const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ E, sh.n, @intCast(rb) }, 3, .uint8);
            defer _ = mlx.mlx_array_free(w);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ E * per, sh.k }, 2, .bfloat16, s));
            // One tile per expert: `per` rows each.
            const offs_v = try a.alloc(i32, @intCast(E + 1));
            defer a.free(offs_v);
            for (offs_v, 0..) |*o, i| o.* = @intCast(i * @as(usize, @intCast(per)));
            const offs = mlx.mlx_array_new_data(offs_v.ptr, &[_]c_int{E + 1}, 1, .int32);
            defer _ = mlx.mlx_array_free(offs);
            const tv = try a.alloc(i32, @intCast(E + 1));
            defer a.free(tv);
            for (tv, 0..) |*o, i| o.* = @intCast(i);
            const tiles = mlx.mlx_array_new_data(tv.ptr, &[_]c_int{E + 1}, 1, .int32);
            defer _ = mlx.mlx_array_free(tiles);
            for (0..3) |_| {
                const y0 = try gatherMma(sh.ty, x, w, offs, tiles, null, sh.k, @intCast(rb), sh.n, E, per, s);
                defer _ = mlx.mlx_array_free(y0);
                try mlx.check(mlx.mlx_array_eval(y0));
            }
            const ITERS = 50;
            var ys: [ITERS]mlx.mlx_array = undefined;
            const t0 = nowNs();
            for (&ys) |*y| y.* = try gatherMma(sh.ty, x, w, offs, tiles, null, sh.k, @intCast(rb), sh.n, E, per, s);
            for (ys) |y| try mlx.check(mlx.mlx_array_eval(y));
            const secs = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 / ITERS;
            for (ys) |y| _ = mlx.mlx_array_free(y);
            std.debug.print("[gguf-mma-ubench] {s:<8} rows/expert {d:>2} K={d:>5} N={d:>5} {d:>7.3} ms  {d:>6.1} GB/s of weights\n", .{ @tagName(sh.ty), per, sh.k, sh.n, secs * 1e3, @as(f64, @floatFromInt(bytes)) / secs / 1e9 });
        }
    }
}

test "gguf q8_0 decode matvec shape sweep: rows per warp x warps per block (diag gguf-q8-ubench)" {
    if (env.get(.GGUF_Q8_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const ITERS = 200;
    const shapes = [_]struct { name: []const u8, k: c_int, n: c_int, per: f64 }{
        .{ .name = "ffn_gate", .k = 2048, .n = 10752, .per = 60 },
        .{ .name = "ffn_down", .k = 10752, .n = 2048, .per = 30 },
        .{ .name = "conv_in", .k = 2048, .n = 6144, .per = 22 },
        .{ .name = "small", .k = 2048, .n = 2048, .per = 30 },
    };
    const rpts = [_]c_int{ 8, 16, 32 };
    const warps = [_]c_int{ 4, 8, 16 };
    q8_kernel_force = .matvec_q8;
    defer q8_kernel_force = null;
    std.debug.print("\n[gguf-q8-sweep] rpt warps |", .{});
    for (shapes) |sh| std.debug.print(" {s:>10}", .{sh.name});
    std.debug.print("   fwd_ms\n", .{});
    for (rpts) |r| for (warps) |wp| {
        q8_rpt_force = r;
        q8_warps_force = wp;
        defer {
            q8_rpt_force = null;
            q8_warps_force = null;
        }
        var fwd: f64 = 0;
        std.debug.print("[gguf-q8-sweep] {d:>3} {d:>5} |", .{ r, wp });
        for (shapes) |sh| {
            const rb = kernels.rowBytes(.q8_0, @intCast(sh.k));
            const bytes = @as(usize, @intCast(sh.n)) * rb;
            const raw = try a.alloc(u8, bytes);
            defer a.free(raw);
            var prng = std.Random.DefaultPrng.init(0x9E3);
            prng.random().bytes(raw);
            const nu = @divExact(@as(usize, @intCast(sh.k)), 32);
            for (0..@intCast(sh.n)) |rw| for (0..nu) |u| {
                raw[rw * rb + nu * 32 + u * 2] = 0x00;
                raw[rw * rb + nu * 32 + u * 2 + 1] = 0x3C;
            };
            const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ sh.n, @intCast(rb) }, 2, .uint8);
            defer _ = mlx.mlx_array_free(w);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, sh.k }, 2, .bfloat16, s));
            for (0..3) |_| {
                const y0 = try matvec(.q8_0, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
                defer _ = mlx.mlx_array_free(y0);
                try mlx.check(mlx.mlx_array_eval(y0));
            }
            const ys = try a.alloc(mlx.mlx_array, ITERS);
            defer a.free(ys);
            const t0 = nowNs();
            for (ys) |*y| y.* = try matvec(.q8_0, x, w, sh.k, @intCast(rb), sh.n, 1, &[_]c_int{ 1, sh.n }, s);
            for (ys) |y| try mlx.check(mlx.mlx_array_eval(y));
            const secs = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 / @as(f64, ITERS);
            for (ys) |y| _ = mlx.mlx_array_free(y);
            fwd += sh.per * secs;
            std.debug.print(" {d:>10.1}", .{@as(f64, @floatFromInt(bytes)) / secs / 1e9});
        }
        std.debug.print("  {d:>7.2}\n", .{fwd * 1000});
    };
}

test "gguf linear ubench across prefill widths: materialize + GEMM vs the weight stream (diag gguf-prefill-ubench)" {
    if (env.get(.GGUF_PREFILL_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const shapes = [_]struct { name: []const u8, k: c_int, n: c_int, ty: GgmlType }{
        .{ .name = "q8_0 gate", .k = 2048, .n = 10752, .ty = .q8_0 },
        // A SMALL layer, the size a real 1B model actually dispatches: the big shape above flattered
        // the int8 GEMM by 4x while it was 5x slower end-to-end.
        .{ .name = "q8_0 small", .k = 1024, .n = 3072, .ty = .q8_0 },
        .{ .name = "q6_k gate", .k = 2048, .n = 10752, .ty = .q6_k },
        .{ .name = "iq4_xs gate", .k = 2048, .n = 10752, .ty = .iq4_xs },
        .{ .name = "iq4_nl gate", .k = 2048, .n = 10752, .ty = .iq4_nl },
        .{ .name = "q4_k gate", .k = 2048, .n = 10752, .ty = .q4_k },
        .{ .name = "q5_k gate", .k = 2048, .n = 10752, .ty = .q5_k },
    };
    try rampClocks(s);
    const widths = [_]c_int{ 1, 8, 16, 32, 48, 64, 96, 128, 512, 2048 };
    std.debug.print("\n[gguf-prefill] shape         bytes   |", .{});
    for (widths) |m| std.debug.print(" {d:>8}", .{m});
    std.debug.print("  (GB/s of weight stream; `dq` = dequantize alone)\n", .{});
    for (shapes) |sh| {
        const rb = kernels.rowBytes(sh.ty, @intCast(sh.k));
        const bytes = @as(usize, @intCast(sh.n)) * rb;
        const raw = try a.alloc(u8, bytes);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x9E3);
        prng.random().bytes(raw);
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ sh.n, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        std.debug.print("[gguf-prefill] {s:<11} {d:>6.1}MB |", .{ sh.name, @as(f64, @floatFromInt(bytes)) / 1e6 });
        for (widths) |m| {
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, m, sh.k }, 3, .bfloat16, s));
            const iters: usize = if (m > 128) 20 else 60;
            for (0..2) |_| {
                const y0 = try kernels.linear(.{ .ty = sh.ty }, x, w, s);
                defer _ = mlx.mlx_array_free(y0);
                try mlx.check(mlx.mlx_array_eval(y0));
            }
            const Lin = struct {
                ty: GgmlType,
                x: mlx.mlx_array,
                w: mlx.mlx_array,
                s: mlx.mlx_stream,
                fn run(c: @This()) !mlx.mlx_array {
                    return kernels.linear(.{ .ty = c.ty }, c.x, c.w, c.s);
                }
            };
            const secs = try bestSecs(a, iters, Lin{ .ty = sh.ty, .x = x, .w = w, .s = s });
            std.debug.print(" {d:>8.0}", .{@as(f64, @floatFromInt(bytes)) / secs / 1e9});
        }
        // The materialize half on its own, the cost a fused matmat would remove.
        const iters: usize = 30;
        for (0..2) |_| {
            const d0 = try kernels.dequantize(sh.ty, w, .bfloat16, s);
            defer _ = mlx.mlx_array_free(d0);
            try mlx.check(mlx.mlx_array_eval(d0));
        }
        const Dq = struct {
            ty: GgmlType,
            w: mlx.mlx_array,
            s: mlx.mlx_stream,
            fn run(c: @This()) !mlx.mlx_array {
                return kernels.dequantize(c.ty, c.w, .bfloat16, c.s);
            }
        };
        const dsecs = try bestSecs(a, iters, Dq{ .ty = sh.ty, .w = w, .s = s });
        std.debug.print("   dq={d:.2}ms\n", .{dsecs * 1000});
    }
}

test "gguf prefill: where dequantMatmul's time goes at one chunk (diag gguf-prefill-ubench)" {
    if (env.get(.GGUF_PREFILL_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    try rampClocks(s);
    const m: c_int = 2048;
    const shapes = [_]struct { name: []const u8, k: c_int, n: c_int, ty: GgmlType }{
        .{ .name = "q8_0 gate", .k = 2048, .n = 10752, .ty = .q8_0 },
        .{ .name = "iq4_xs gate", .k = 2048, .n = 10752, .ty = .iq4_xs },
    };
    std.debug.print("\n[gguf-prefill-split] shape         dequant  transpose     matmul      total   (ms at m={d})\n", .{m});
    for (shapes) |sh| {
        const rb = kernels.rowBytes(sh.ty, @intCast(sh.k));
        const raw = try a.alloc(u8, @as(usize, @intCast(sh.n)) * rb);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x9E3);
        prng.random().bytes(raw);
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ sh.n, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ m, sh.k }, 2, .bfloat16, s));

        const Dq = struct {
            ty: GgmlType,
            w: mlx.mlx_array,
            s: mlx.mlx_stream,
            fn run(c: @This()) !mlx.mlx_array {
                return kernels.dequantize(c.ty, c.w, .bfloat16, c.s);
            }
        };
        const dq = try bestSecs(a, 20, Dq{ .ty = sh.ty, .w = w, .s = s });

        // The dequantized weight, reused by the transpose and matmul arms below.
        const wd = try kernels.dequantize(sh.ty, w, .bfloat16, s);
        defer _ = mlx.mlx_array_free(wd);
        try mlx.check(mlx.mlx_array_eval(wd));
        const Tr = struct {
            wd: mlx.mlx_array,
            s: mlx.mlx_stream,
            fn run(c: @This()) !mlx.mlx_array {
                var o = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_transpose(&o, c.wd, c.s));
                return o;
            }
        };
        const tr = try bestSecs(a, 20, Tr{ .wd = wd, .s = s });
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, wd, s));
        try mlx.check(mlx.mlx_array_eval(wt));
        const Mm = struct {
            x: mlx.mlx_array,
            wt: mlx.mlx_array,
            s: mlx.mlx_stream,
            fn run(c: @This()) !mlx.mlx_array {
                var o = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_matmul(&o, c.x, c.wt, c.s));
                return o;
            }
        };
        const mm = try bestSecs(a, 20, Mm{ .x = x, .wt = wt, .s = s });
        const Full = struct {
            ty: GgmlType,
            x: mlx.mlx_array,
            w: mlx.mlx_array,
            s: mlx.mlx_stream,
            fn run(c: @This()) !mlx.mlx_array {
                return kernels.dequantMatmul(c.ty, c.x, c.w, c.s);
            }
        };
        const full = try bestSecs(a, 20, Full{ .ty = sh.ty, .x = x, .w = w, .s = s });
        std.debug.print("[gguf-prefill-split] {s:<11} {d:>8.2} {d:>10.2} {d:>10.2} {d:>10.2}\n", .{ sh.name, dq * 1000, tr * 1000, mm * 1000, full * 1000 });
    }
}

test "CUDA custom kernels host MMQ's int8 primitives: dp4a and the mma.s8 PTX compile and compute" {
    // Feasibility gate for reusing llama.cpp's MMQ (MIT) through MLX's JIT: MMQ's inner product is
    // `__dp4a` on the generic path and `mma.m16n8k32.s8` on Turing+. If nvrtc accepts both inside an
    // `mlx_fast_cuda_kernel`, its per-type tile loaders can be vendored as they are, since our raw
    // ggml blocks are byte-identical to what they read.
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const K4 = 16; // 64 int8 values
    const av = try a.alloc(u8, K4 * 4);
    defer a.free(av);
    const bv = try a.alloc(u8, K4 * 4);
    defer a.free(bv);
    var want: i32 = 0;
    for (av, bv, 0..) |*p, *q, i| {
        p.* = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 7)) - 3)));
        q.* = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 5)) - 2)));
        want += @as(i32, @as(i8, @bitCast(p.*))) * @as(i32, @as(i8, @bitCast(q.*)));
    }
    const aa = mlx.mlx_array_new_data(av.ptr, &[_]c_int{@intCast(av.len)}, 1, .uint8);
    defer _ = mlx.mlx_array_free(aa);
    const bb = mlx.mlx_array_new_data(bv.ptr, &[_]c_int{@intCast(bv.len)}, 1, .uint8);
    defer _ = mlx.mlx_array_free(bb);

    const src =
        \\const int *a4 = (const int *)av;
        \\const int *b4 = (const int *)bv;
        \\int acc = 0;
        \\for (int k = 0; k < K4; ++k) acc = __dp4a(a4[k], b4[k], acc);
        \\// Compile-only: the shape MMQ's Turing+ path uses. Zero operands, so it cannot change acc.
        \\int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        \\asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        \\             : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        \\             : "r"(0), "r"(0), "r"(0), "r"(0), "r"(0), "r"(0));
        \\if (threadIdx.x == 0) out[0] = (float)(acc + d0);
    ;
    const in_names = [_][*:0]const u8{ "av", "bv" };
    const out_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_cuda_kernel_new("mmq_probe", in_vec, out_vec, src, "", true, 0);
    if (k.ctx == null) return error.CudaKernelCompileFailed;
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer _ = mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{1}, 1, .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "K4", K4));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 32, 1, 1));
    const ins = [_]mlx.mlx_array{ aa, bb };
    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&o, k, v, config, s));
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    try mlx.check(mlx.mlx_array_eval(y));
    const got = (mlx.mlx_array_data_float32(y) orelse return error.BadShape)[0];
    try std.testing.expectEqual(@as(f32, @floatFromInt(want)), got);
}

test "int8-activation kernels agree with the exact ones (cos and rms, the lossy arm's bar)" {
    // The dp4a arms quantize activations to q8_1, so they CANNOT meet the exact path's bit bar. Their
    // bar is agreement, as the int8 media path (`w8a8.agreement`) is held to: direction and magnitude.
    // It is also the only correctness check these kernels get — a wrong bit field tanks the cosine.
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const K: c_int = 2048;
    const N: c_int = 512;
    const cases = [_]struct { ty: GgmlType, exact: Kind, lossy: Kind }{
        .{ .ty = .q4_k, .exact = .matvec_q4k, .lossy = .matvec_q4k_dp4a },
        .{ .ty = .q8_0, .exact = .matvec_q8, .lossy = .matvec_q8_dp4a },
        .{ .ty = .q6_k, .exact = .matvec_q6k, .lossy = .matvec_q6k_dp4a },
        .{ .ty = .q5_k, .exact = .matvec_q5k, .lossy = .matvec_q5k_dp4a },
        .{ .ty = .iq4_nl, .exact = .matvec_iq4nl, .lossy = .matvec_iq4nl_dp4a },
        .{ .ty = .iq4_xs, .exact = .matvec_iq4xs, .lossy = .matvec_iq4xs_dp4a },
    };
    inline for (cases) |c| {
        const rb = kernels.rowBytes(c.ty, @intCast(K));
        const raw = try a.alloc(u8, @as(usize, @intCast(N)) * rb);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x4A3B);
        prng.random().bytes(raw);
        // Random bytes make NaN fp16 scales half the time; pin every scale to something finite.
        const nblk = @divExact(@as(usize, @intCast(K)), c.ty.blockElems());
        for (0..@intCast(N)) |r| for (0..nblk) |b| switch (c.ty) {
            .q4_k => {
                const o = r * rb + b * 144;
                raw[o] = 0x00;
                raw[o + 1] = 0x3C; // d = 1.0
                raw[o + 2] = 0x00;
                raw[o + 3] = 0x34; // dmin = 0.25
            },
            .q8_0 => {
                const o = r * rb + nblk * 32 + b * 2;
                raw[o] = 0x00;
                raw[o + 1] = 0x3C; // d = 1.0
            },
            .iq4_nl => {
                const o = r * rb + nblk * 16 + b * 2;
                raw[o] = 0x00;
                raw[o + 1] = 0x3C; // d = 1.0
            },
            .iq4_xs => {
                const o = r * rb + b * 136;
                raw[o] = 0x00;
                raw[o + 1] = 0x3C; // d = 1.0
                raw[o + 2] = 0x20; // scales: ls around 32 so the signed scale stays small
                raw[o + 3] = 0x00;
                raw[o + 4] = 0x44;
                raw[o + 5] = 0x44;
                raw[o + 6] = 0x44;
                raw[o + 7] = 0x44;
            },
            .q5_k => {
                const o = r * rb + b * 176;
                raw[o] = 0x00;
                raw[o + 1] = 0x3C; // d = 1.0
                raw[o + 2] = 0x00;
                raw[o + 3] = 0x34; // dmin = 0.25
            },
            .q6_k => {
                const o = r * rb + nblk * 192 + b * 18;
                for (0..16) |k| raw[o + k] = @intCast(1 + (k % 7)); // small int8 scales
                raw[o + 16] = 0x00;
                raw[o + 17] = 0x3C; // d = 1.0
            },
            else => unreachable,
        };
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ N, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);
        const xv = try a.alloc(f32, @intCast(K));
        defer a.free(xv);
        for (xv) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;
        const x32 = mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ 1, K }, 2, .float32);
        defer _ = mlx.mlx_array_free(x32);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));

        const out_shape = [_]c_int{ 1, N };
        q8_kernel_force = c.exact;
        const exact = try matvec(c.ty, x, w, K, @intCast(rb), N, 1, &out_shape, s);
        defer _ = mlx.mlx_array_free(exact);
        q8_kernel_force = c.lossy;
        const lossy = try matvec(c.ty, x, w, K, @intCast(rb), N, 1, &out_shape, s);
        defer _ = mlx.mlx_array_free(lossy);
        q8_kernel_force = null;

        try expectAgree(@tagName(c.ty), exact, lossy, s);
    }
}

/// The lossy arms' bar: the int8 output's direction (cos) and magnitude (relative rms) against the exact kernel's.
fn expectAgree(tag: []const u8, exact: mlx.mlx_array, lossy: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var e32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e32);
    var l32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l32);
    try mlx.check(mlx.mlx_astype(&e32, exact, .float32, s));
    try mlx.check(mlx.mlx_astype(&l32, lossy, .float32, s));
    try mlx.check(mlx.mlx_array_eval(e32));
    try mlx.check(mlx.mlx_array_eval(l32));
    const n = mlx.mlx_array_size(e32);
    try std.testing.expectEqual(n, mlx.mlx_array_size(l32));
    const ep = (mlx.mlx_array_data_float32(e32) orelse return error.BadShape)[0..n];
    const lp = (mlx.mlx_array_data_float32(l32) orelse return error.BadShape)[0..n];

    var dot: f64 = 0;
    var ne: f64 = 0;
    var nl: f64 = 0;
    var se: f64 = 0;
    for (ep, lp) |e, l| {
        dot += @as(f64, e) * @as(f64, l);
        ne += @as(f64, e) * @as(f64, e);
        nl += @as(f64, l) * @as(f64, l);
        se += (@as(f64, e) - @as(f64, l)) * (@as(f64, e) - @as(f64, l));
    }
    const cos = dot / (@sqrt(ne) * @sqrt(nl));
    const rrms = @sqrt(se / @as(f64, @floatFromInt(n))) / @sqrt(ne / @as(f64, @floatFromInt(n)));
    std.debug.print("\n[int8-act {s}] cos={d:.6} relative rms={d:.4}\n", .{ tag, cos, rrms });
    try std.testing.expect(cos > 0.999);
    try std.testing.expect(rrms < 0.05);
}

test "int8 IQ gathers and SwiGLU agree with the exact ones at K 256 and 2048" {
    // Every IQ2/IQ3 type the dp4a gathers serve; K 256 is a lane per slice group, 2048 a full warp per row.
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const N: c_int = 48;
    const experts = 4;
    const pairs: c_int = 6;
    var prng = std.Random.DefaultPrng.init(0x1D4);
    // Borrowed from the process-wide cache: freeing it leaves every later reader a dangling handle.
    const sigtab = try @import("../../blocks/mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, a);
    inline for ([_]GgmlType{ .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s }) |ty| for ([_]c_int{ 256, 2048 }) |K| {
        const bb = ty.blockBytes();
        const nb: usize = @intCast(@divExact(K, 256));
        const rb = kernels.rowBytes(ty, @intCast(K));
        // Real blocks (finite scales, valid codebook indices) from the fixture, one per row slot.
        const fixture = @embedFile("fixtures/" ++ @tagName(ty) ++ ".bin");
        var banks: [2]mlx.mlx_array = undefined;
        for (&banks, 0..) |*bank, i| {
            const raw = try a.alloc(u8, experts * @as(usize, @intCast(N)) * rb);
            defer a.free(raw);
            for (0..experts * @as(usize, @intCast(N)) * nb) |blk| @memcpy(raw[blk * bb ..][0..bb], fixture[((blk + i * 3) % 4) * bb ..][0..bb]);
            bank.* = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ experts, N, @intCast(rb) }, 3, .uint8);
        }
        defer for (banks) |b| {
            _ = mlx.mlx_array_free(b);
        };
        const xv = try a.alloc(f32, @as(usize, @intCast(pairs * K)));
        defer a.free(xv);
        for (xv) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;
        const x32 = mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ pairs, K }, 2, .float32);
        defer _ = mlx.mlx_array_free(x32);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));
        const idv = [pairs]u32{ 2, 0, 3, 3, 1, 0 };
        const ids = mlx.mlx_array_new_data(&idv, &[_]c_int{pairs}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const xq = try quantizeQ8_1(x, K, pairs, s);
        defer _ = mlx.mlx_array_free(xq);

        const shape = [_]c_int{ pairs, 1, N };
        const exact = try gather(ty, x, banks[0], ids, K, @intCast(rb), N, pairs, 1, &shape, s);
        defer _ = mlx.mlx_array_free(exact);
        const lossy = try gatherDp4a(ty, xq, banks[0], ids, K, @intCast(rb), N, pairs, 1, .bfloat16, &shape, s);
        defer _ = mlx.mlx_array_free(lossy);
        try expectAgree(@tagName(ty) ++ " gather", exact, lossy, s);

        const swiglu_shape = [_]c_int{ pairs, N };
        const exact_fused = try gatherSwiGLU(ty, x, banks[0], banks[1], ids, sigtab, K, @intCast(rb), N, pairs, 1, &swiglu_shape, s);
        defer _ = mlx.mlx_array_free(exact_fused);
        const lossy_fused = try gatherSwiGLUDp4a(ty, xq, banks[0], banks[1], ids, sigtab, K, @intCast(rb), N, pairs, 1, .bfloat16, &swiglu_shape, s);
        defer _ = mlx.mlx_array_free(lossy_fused);
        try expectAgree(@tagName(ty) ++ " swiglu", exact_fused, lossy_fused, s);
    };
}

test "tiled int8 GEMM agrees with materialize + GEMM at prefill widths (MLX_SERVE_GGUF_INT8_ACT)" {
    // The mmq arm only exists with the lever on, so this runs under it:
    //   MLX_SERVE_GGUF_INT8_ACT=1 zig build test -Dtest-filter="tiled int8 GEMM"
    if (!mlx.cudaAvailable() or !env.on(.MLX_SERVE_GGUF_INT8_ACT)) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const K: c_int = 1024;
    const N: c_int = 256;
    // Every type the GEMM has a prelude for. Payload bytes stay random; only the fp16 scales are
    // pinned, or a random bit pattern makes them inf/nan and the comparison is meaningless.
    for ([_]GgmlType{ .q8_0, .q4_k, .q5_k, .iq4_nl, .iq4_xs }) |ty| {
        const rb = kernels.rowBytes(ty, @intCast(K));
        const raw = try a.alloc(u8, @as(usize, @intCast(N)) * rb);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x6E21);
        prng.random().bytes(raw);
        switch (ty) {
            .q8_0, .iq4_nl => {
                const nblk = @divExact(@as(usize, @intCast(K)), 32);
                const pay: usize = if (ty == .q8_0) 32 else 16;
                for (0..@intCast(N)) |r| for (0..nblk) |b| {
                    const o = r * rb + nblk * pay + b * 2;
                    raw[o] = 0x00;
                    raw[o + 1] = 0x3C; // d = 1.0
                };
            },
            // 136-B blocks: d at 0; the 6-bit scales and the nibbles stay random.
            .iq4_xs => {
                const nb = @divExact(@as(usize, @intCast(K)), 256);
                for (0..@intCast(N)) |r| for (0..nb) |b| {
                    const o = r * rb + b * 136;
                    raw[o] = 0x00;
                    raw[o + 1] = 0x3C; // d = 1.0
                };
            },
            // 144/176-B blocks: d at 0, dmin at 2. The 6-bit pairs and the nibbles stay random.
            .q4_k, .q5_k => {
                const nb = @divExact(@as(usize, @intCast(K)), 256);
                const bb: usize = if (ty == .q4_k) 144 else 176;
                for (0..@intCast(N)) |r| for (0..nb) |b| {
                    const o = r * rb + b * bb;
                    raw[o] = 0x00;
                    raw[o + 1] = 0x3C; // d = 1.0
                    raw[o + 2] = 0x00;
                    raw[o + 3] = 0x38; // dmin = 0.5
                };
            },
            else => unreachable,
        }
        const w = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ N, @intCast(rb) }, 2, .uint8);
        defer _ = mlx.mlx_array_free(w);

        for ([_]c_int{ 16, 64, 130 }) |m| {
            const xv = try a.alloc(f32, @intCast(m * K));
            defer a.free(xv);
            for (xv) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;
            const x32 = mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ m, K }, 2, .float32);
            defer _ = mlx.mlx_array_free(x32);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));

            const ref = try kernels.dequantMatmul(ty, x, w, s);
            defer _ = mlx.mlx_array_free(ref);
            const got = try mmq(ty, x, w, K, @intCast(rb), N, m, &[_]c_int{ m, N }, s);
            defer _ = mlx.mlx_array_free(got);

            var r32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r32);
            var g32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(g32);
            try mlx.check(mlx.mlx_astype(&r32, ref, .float32, s));
            try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
            try mlx.check(mlx.mlx_array_eval(r32));
            try mlx.check(mlx.mlx_array_eval(g32));
            const n: usize = @intCast(m * N);
            const rp = (mlx.mlx_array_data_float32(r32) orelse return error.BadShape)[0..n];
            const gp = (mlx.mlx_array_data_float32(g32) orelse return error.BadShape)[0..n];
            var dot: f64 = 0;
            var nr: f64 = 0;
            var ng: f64 = 0;
            var se: f64 = 0;
            for (rp, gp) |rv, gv| {
                dot += @as(f64, rv) * @as(f64, gv);
                nr += @as(f64, rv) * @as(f64, rv);
                ng += @as(f64, gv) * @as(f64, gv);
                se += (@as(f64, rv) - @as(f64, gv)) * (@as(f64, rv) - @as(f64, gv));
            }
            const cos = dot / (@sqrt(nr) * @sqrt(ng));
            const rrms = @sqrt(se / @as(f64, @floatFromInt(n))) / @sqrt(nr / @as(f64, @floatFromInt(n)));
            std.debug.print("\n[mmq {s} m={d}] cos={d:.6} relative rms={d:.4}\n", .{ @tagName(ty), m, cos, rrms });
            try std.testing.expect(cos > 0.999);
            try std.testing.expect(rrms < 0.05);
        }
    }
}

test "the lever reaches every type that has a dp4a kernel, and nothing lossy when it is off" {
    // ORDER, not arithmetic: an exact kernel checked BEFORE the lever left iq4_nl and iq4_xs with a
    // dp4a kernel that nothing ever dispatched to (8x at 8 rows, 21% of end-to-end decode on an
    // IQ4_NL pack). Every arm returns the same answer, so no correctness test can see this; `pick`
    // is pure, so this guard needs no GPU.
    const in: c_int = 2048;
    for (types) |ty| {
        const dp = dp4aKind(ty) orelse continue;
        for ([_]c_int{ 1, 2, 4, 8 }) |m| {
            const on = pick(ty, m, in, true);
            if (ty == .q8_0) {
                // The one documented exception: q8_0 is at the memory ceiling already, so dp4a is
                // lossy AND slower there (430 against 459 GB/s). It must stay on the exact kernel.
                try std.testing.expect(on == null or !isDp4a(on.?));
            } else {
                try std.testing.expectEqual(dp, on orelse return error.LeverUnreachable);
            }
            const off = pick(ty, m, in, false);
            try std.testing.expect(off == null or !isDp4a(off.?));
        }
    }
}

test "gguf MoE decode gather ubench: per-pair cost against the weight stream (diag gguf-moe-ubench)" {
    // Is a MoE decode gather bound by its weight stream or by a FIXED per-call cost? The pair count
    // scales the bytes exactly, so a time that barely moves from 1 pair to 8 is overhead, not stream.
    if (env.get(.GGUF_MOE_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    try rampClocks(s);
    // LFM2-8B-A1B: 32 experts, top-4, d_model 2048, expert FF 1792.
    const cases = [_]struct { name: []const u8, ty: GgmlType, rows: c_int, in: c_int }{
        .{ .name = "moe gate/up", .ty = .q4_k, .rows = 1792, .in = 2048 },
        .{ .name = "moe down", .ty = .q4_k, .rows = 2048, .in = 1792 },
    };
    const experts: c_int = 32;
    const pair_counts = [_]c_int{ 1, 2, 4, 8 };
    std.debug.print("\n[gguf-moe] shape        rows |", .{});
    for (pair_counts) |p| std.debug.print("   {d} pair: best", .{p});
    std.debug.print("   (one token through `pairs` experts)\n", .{});
    for (cases) |c| {
        const rb: c_int = @intCast(kernels.rowBytes(c.ty, @intCast(c.in)));
        const bank_bytes = @as(usize, @intCast(experts)) * @as(usize, @intCast(c.rows)) * @as(usize, @intCast(rb));
        const raw = try a.alloc(u8, bank_bytes);
        defer a.free(raw);
        var prng = std.Random.DefaultPrng.init(0x5A1);
        prng.random().bytes(raw);
        const bank = mlx.mlx_array_new_data(raw.ptr, &[_]c_int{ experts, c.rows, rb }, 3, .uint8);
        defer _ = mlx.mlx_array_free(bank);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, 1, c.in }, 3, .bfloat16, s));
        std.debug.print("[gguf-moe] {s:<12} {d:>5} |", .{ c.name, c.rows });
        for (pair_counts) |pairs| {
            var ids = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ids);
            const idv = [_]u32{ 0, 7, 19, 31, 2, 11, 23, 29 };
            const ids_arr = mlx.mlx_array_new_data(&idv, &[_]c_int{pairs}, 1, .uint32);
            defer _ = mlx.mlx_array_free(ids_arr);
            try mlx.check(mlx.mlx_array_set(&ids, ids_arr));
            const G = struct {
                ty: GgmlType,
                x: mlx.mlx_array,
                w: mlx.mlx_array,
                ids: mlx.mlx_array,
                in: c_int,
                rb: c_int,
                rows: c_int,
                pairs: c_int,
                out: [2]c_int,
                s: mlx.mlx_stream,
                fn run(k: @This()) !mlx.mlx_array {
                    return gather(k.ty, k.x, k.w, k.ids, k.in, k.rb, k.rows, k.pairs, k.pairs, &k.out, k.s);
                }
            };
            const g = G{ .ty = c.ty, .x = x, .w = bank, .ids = ids, .in = c.in, .rb = rb, .rows = c.rows, .pairs = pairs, .out = .{ pairs, c.rows }, .s = s };
            const read = @as(f64, @floatFromInt(@as(usize, @intCast(pairs)) * @as(usize, @intCast(c.rows)) * @as(usize, @intCast(rb))));
            var best: f64 = std.math.floatMax(f64);
            var best_rpt: c_int = 0;
            for ([_]c_int{ 2, 4, 8, 16 }) |r| {
                gather_rpt_force = r;
                cfg_count = 0; // the forced shape must not read a cached config
                for (0..2) |_| {
                    const y = try g.run();
                    _ = mlx.mlx_array_free(y);
                }
                const secs = try bestSecs(a, 60, g);
                if (secs < best) {
                    best = secs;
                    best_rpt = r;
                }
            }
            gather_rpt_force = null;
            cfg_count = 0;
            std.debug.print("  {d:>4.0}us/{d:>4.0} r{d:<2}", .{ best * 1e6, read / best / 1e9, best_rpt });
        }
        std.debug.print("\n", .{});
    }
}

test "CUDA dp4a issue rate: the ceiling any int8 GEMM of ours can reach (diag gguf-prefill-ubench)" {
    // Decides whether a dp4a GEMM can beat cuBLAS's bf16 at all on this card. Pure register dp4a,
    // no memory: 8 independent chains so the measurement is issue rate, not latency.
    if (env.get(.GGUF_PREFILL_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    try rampClocks(s);
    const threads: c_int = 1 << 20;
    const iters_in_kernel: c_int = 256;
    const src =
        \\const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
        \\int acc[8];
        \\int av[8];
        \\#pragma unroll
        \\for (int i = 0; i < 8; i++) { acc[i] = 0; av[i] = (int)(t + i + 1); }
        \\for (int k = 0; k < ITERS; k++) {
        \\#pragma unroll
        \\    for (int i = 0; i < 8; i++) acc[i] = __dp4a(av[i], av[(i + 1) & 7], acc[i]);
        \\}
        \\int sum = 0;
        \\#pragma unroll
        \\for (int i = 0; i < 8; i++) sum += acc[i];
        \\out[t] = sum;
    ;
    const names = [_][*:0]const u8{"x"};
    const outs_n = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names, 1);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs_n, 1);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_cuda_kernel_new("gg_dp4a_rate", iv, ov, src, "", true, 0);
    if (k.ctx == null) return error.CudaKernelCompileFailed;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{1}, 1, .int32, s));
    const out_shape = [_]c_int{threads};
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &out_shape, 1, .int32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "ITERS", iters_in_kernel));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const R = struct {
        k: mlx.mlx_fast_cuda_kernel,
        x: mlx.mlx_array,
        cfg: mlx.mlx_fast_cuda_kernel_config,
        s: mlx.mlx_stream,
        fn run(c: @This()) !mlx.mlx_array {
            const ins = [_]mlx.mlx_array{c.x};
            const vec = mlx.mlx_vector_array_new_data(&ins, 1);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(o);
            try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&o, c.k, vec, c.cfg, c.s));
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_vector_array_get(&r, o, 0));
            return r;
        }
    };
    const r = R{ .k = k, .x = x, .cfg = cfg, .s = s };
    for (0..2) |_| {
        const y = try r.run();
        _ = mlx.mlx_array_free(y);
    }
    const secs = try bestSecs(a, 20, r);
    // Each dp4a is 4 multiply-accumulates.
    const macs = @as(f64, @floatFromInt(threads)) * @as(f64, @floatFromInt(iters_in_kernel)) * 8.0 * 4.0;
    std.debug.print("\n[gguf-prefill] dp4a issue rate: {d:.1} T MAC/s ({d:.0} us for {d:.1} G MAC)\n", .{ macs / secs / 1e12, secs * 1e6, macs / 1e9 });
}

test "CUDA int8 tensor-core issue rate: what mma would buy over dp4a (diag gguf-prefill-ubench)" {
    // The dp4a probe says a dp4a GEMM can at best TIE cuBLAS's bf16 here, so int8 tensor cores are
    // the only prefill lever. This is their ceiling, measured before writing a GEMM around them.
    if (env.get(.GGUF_PREFILL_UBENCH) == null) return error.SkipZigTest;
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    try rampClocks(s);
    const threads: c_int = 1 << 18; // one mma is a whole warp's work
    const iters_in_kernel: c_int = 256;
    const src =
        \\const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
        \\const int a0 = (int)(t + 1), a1 = (int)(t + 2), a2 = (int)(t + 3), a3 = (int)(t + 4);
        \\const int b0 = (int)(t + 5), b1 = (int)(t + 6);
        \\int d00 = 0, d01 = 0, d02 = 0, d03 = 0;
        \\int d10 = 0, d11 = 0, d12 = 0, d13 = 0;
        \\int d20 = 0, d21 = 0, d22 = 0, d23 = 0;
        \\int d30 = 0, d31 = 0, d32 = 0, d33 = 0;
        \\for (int k = 0; k < ITERS; k++) {
        \\    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        \\                 : "+r"(d00), "+r"(d01), "+r"(d02), "+r"(d03)
        \\                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        \\    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        \\                 : "+r"(d10), "+r"(d11), "+r"(d12), "+r"(d13)
        \\                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        \\    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        \\                 : "+r"(d20), "+r"(d21), "+r"(d22), "+r"(d23)
        \\                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        \\    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        \\                 : "+r"(d30), "+r"(d31), "+r"(d32), "+r"(d33)
        \\                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        \\}
        \\const int sum = d00 + d01 + d02 + d03 + d10 + d11 + d12 + d13 + d20 + d21 + d22 + d23 + d30 + d31 + d32 + d33;
        \\out[t] = sum;
    ;
    const names = [_][*:0]const u8{"x"};
    const outs_n = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&names, 1);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs_n, 1);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_cuda_kernel_new("gg_mma_rate", iv, ov, src, "", true, 0);
    if (k.ctx == null) return error.CudaKernelCompileFailed;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{1}, 1, .int32, s));
    const out_shape = [_]c_int{threads};
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &out_shape, 1, .int32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "ITERS", iters_in_kernel));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const R = struct {
        k: mlx.mlx_fast_cuda_kernel,
        x: mlx.mlx_array,
        cfg: mlx.mlx_fast_cuda_kernel_config,
        s: mlx.mlx_stream,
        fn run(c: @This()) !mlx.mlx_array {
            const ins = [_]mlx.mlx_array{c.x};
            const vec = mlx.mlx_vector_array_new_data(&ins, 1);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(o);
            try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&o, c.k, vec, c.cfg, c.s));
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_vector_array_get(&r, o, 0));
            return r;
        }
    };
    const r = R{ .k = k, .x = x, .cfg = cfg, .s = s };
    for (0..2) |_| {
        const y = try r.run();
        _ = mlx.mlx_array_free(y);
    }
    const secs = try bestSecs(a, 20, r);
    // One m16n8k32 mma is 16*8*32 multiply-accumulates for a whole warp; 4 per thread-iteration.
    const warps = @as(f64, @floatFromInt(threads)) / 32.0;
    const macs = warps * @as(f64, @floatFromInt(iters_in_kernel)) * 4.0 * 16.0 * 8.0 * 32.0;
    std.debug.print("[gguf-prefill] int8 mma issue rate: {d:.1} T MAC/s ({d:.0} us for {d:.1} G MAC)\n", .{ macs / secs / 1e12, secs * 1e6, macs / 1e9 });
}
