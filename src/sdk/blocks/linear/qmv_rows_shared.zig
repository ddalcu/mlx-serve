//! sdk/blocks/linear/qmv_rows_shared.
//! Weights-once multi-row affine GEMV: below MLX's non-NAX row cutovers (the
//! `use_qmv_mma` minimum of 4 rows on Ultras / gen-15+, 3 on older single-die
//! GPUs, and `get_qmv_batch_limit` for the real GEMM), a transposed affine
//! matmul launches the per-row qmv kernels once per input row, re-reading the
//! whole weight per row. `msv_qmv_shr` covers that zone in slices of up to 4
//! rows, each weight pack read once per slice; per-row accumulation order is
//! stock's, so a slice is bit-exact with the row a slot computes alone.

const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const device = @import("../../../mlx/device.zig");
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const cachedScalarInt = @import("verify_qmm.zig").cachedScalarInt;
const qmvBatchLimit = @import("qmatmul.zig").qmvBatchLimit;

pub const MSV_QMV_SHR_SOURCE = kernelSource("kernels/linear/qmv_rows_shared.metal");

/// Rows folded per slice. The `x_thread[R][vpt]` + `result[R][4]` register
/// arrays set the occupancy cliff: pipeline occupancy on M1 Ultra tracks the
/// R*vpt register footprint, collapsing past ~32 values/thread.
///   vpt=16 (bits 3-5): R2 640 / R3 512 / R4 384 / R6 spilled -> cap 2.
///     Timed (metal-xray pick, K=2048 N=6144): only R2 beats the per-row
///     path (0.90x at R2, 1.01x at R3, 1.13x at R4, 4.2x at R6).
///   vpt=8 (bits 6,8):  R2 832 / R4 576 / R5 448 / R6 384 -> cap 4; the
///     R*vpt=32 footprint keeps R4 slices near the vpt=16 R2 sweet spot.
///   vpt=32 (bits 2): cap 1, one row per slice.
/// Rows 1-3 keep a single slice regardless (R3 is break-even and saves a
/// dispatch). On Ultra the mma gate keeps this kernel at rows <=3 anyway;
/// the slices matter for mma-uncovered shapes (small n, n%16!=0, nk<2M)
/// where up to 16 rows arrive.
fn sliceRows(nrows: c_int, vpt: c_int) c_int {
    const cap: c_int = @max(1, @divTrunc(32, vpt));
    return if (nrows >= 4) @min(nrows, cap) else nrows;
}

pub var msv_qmv_shr_kernel: ?mlx.mlx_fast_metal_kernel = null;
const MsvQmvShrCfgKey = struct { nrows: c_int, n: c_int, k: c_int, bits: u32, gs: u32, dtype: mlx.mlx_dtype };
pub var msv_qmv_shr_cfgs = KernelCfgCache(MsvQmvShrCfgKey, 1, 16){};
var msv_qmv_shr_logged: [9]bool = @splat(false);

fn getMsvQmvShrKernel() !mlx.mlx_fast_metal_kernel {
    if (msv_qmv_shr_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "w_q", "scales", "biases", "K_size", "N_size" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_qmv_shr",
        in_vec,
        out_vec,
        MSV_QMV_SHR_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    msv_qmv_shr_kernel = kernel;
    return kernel;
}

/// MLX's non-NAX `use_qmv_mma` (quantized.cpp): when this holds, the stock
/// dispatch already reads the weights once — the shared kernel must not
/// preempt it. Mirrored so the engage gate is exactly "stock would per-row".
fn qmvMmaRows(gen: u32, dual_die: bool, m: c_int, k: c_int, n: c_int, bits: u32) bool {
    const min_rows: c_int = if (dual_die or gen >= 15) 4 else 3;
    if (m < min_rows or @mod(k, 128) != 0 or bits < 2 or bits > 8 or bits == 7) return false;
    if (gen >= 15 and dual_die) return n >= 4096 and k >= 4096 and @mod(n, 16) == 0;
    const nk: i64 = @as(i64, n) * k;
    const nk_min: i64 = if (gen >= 15) 1 << 20 else 1 << 21;
    return n >= 512 and k >= 512 and @mod(n, 16) == 0 and nk >= nk_min;
}

/// Row-exact shared-weight qmv for 2..16 rows stock MLX would send through
/// per-row kernels (affine only; nvfp4/mx* modes take their own paths before
/// this is ever called). Tested per row `mlx_equal` against stock M=1 qmv.
pub fn msvQmvShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (bits < 3 or bits > 8 or bits == 7) return null;
    if (sc.ctx == null or bi.ctx == null) return null;
    const xd = mlx.mlx_array_dtype(x);
    if (xd != .bfloat16 and xd != .float16) return null;
    if (mlx.mlx_array_dtype(sc) != xd or mlx.mlx_array_dtype(bi) != xd) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len < 1 or xsh.len > 8) return null;
    const K = xsh[xsh.len - 1];
    var nrows: c_int = 1;
    var i: usize = 0;
    while (i + 1 < xsh.len) : (i += 1) nrows *= xsh[i];
    if (nrows < 2 or nrows > 16) return null;
    const vpt: c_int = switch (bits) {
        3, 5 => 16,
        6 => 8,
        else => @intCast((32 / bits) * 2),
    };
    const block: c_int = vpt * 32;
    if (@rem(K, block) != 0) return null;
    if (group_size < vpt or @rem(@as(c_int, @intCast(group_size)), vpt) != 0 or @rem(block, @as(c_int, @intCast(group_size))) != 0) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 2) return null;
    const Nout = wsh[0];
    if (@rem(Nout, 8) != 0) return null;
    if (@as(i64, wsh[1]) * 32 != @as(i64, K) * bits) return null;
    if (@rem(K, @as(c_int, @intCast(group_size))) != 0) return null;

    // Engage only where stock re-reads the weights: below the GEMM batch
    // limit and outside non-NAX qmv_mma coverage. NAX devices keep their own
    // row kernels; CUDA keeps qmv_cuda upstream of this call.
    const d = device.device();
    if (d.nax) return null;
    const dual = d.dies > 1;
    if (nrows >= qmvBatchLimit(dual, K, Nout)) return null;
    if (qmvMmaRows(d.gen, dual, nrows, K, Nout, bits)) return null;

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    if (xsh.len == 2 and xsh[0] == nrows) {
        try mlx.check(mlx.mlx_array_set(&x2, x));
    } else {
        try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ nrows, K }, 2, s));
    }

    const r = sliceRows(nrows, vpt);
    const slices = @divTrunc(nrows + r - 1, r);
    const key = MsvQmvShrCfgKey{ .nrows = nrows, .n = Nout, .k = K, .bits = bits, .gs = group_size, .dtype = xd };
    const config = blk: {
        if (msv_qmv_shr_cfgs.get(key)) |hit| break :blk hit[0];
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const y_shape = [_]c_int{ nrows, Nout };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 2, xd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, @divExact(Nout, 4), slices));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", xd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", r));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS", nrows));
        msv_qmv_shr_cfgs.put(key, .{cfg});
        break :blk cfg;
    };

    const K_arr = cachedScalarInt(K);
    const N_arr = cachedScalarInt(Nout);
    const inputs = [_]mlx.mlx_array{ x2, w, sc, bi, K_arr, N_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getMsvQmvShrKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    if (bits < msv_qmv_shr_logged.len and !msv_qmv_shr_logged[bits]) {
        msv_qmv_shr_logged[bits] = true;
        log.info("[qmv_shr] shared-weight rows engaged: rows={d} K={d} N={d} bits={d} gs={d}\n", .{ nrows, K, Nout, bits, group_size });
    }
    var y2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_vector_array_get(&y2, outputs_vec, 0));
    if (xsh.len == 2) return y2;
    var ysh_buf: [8]c_int = undefined;
    for (xsh[0 .. xsh.len - 1], 0..) |dm, di| ysh_buf[di] = dm;
    ysh_buf[xsh.len - 1] = Nout;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, y2, &ysh_buf, @intCast(xsh.len), s));
    _ = mlx.mlx_array_free(y2);
    return y;
}
