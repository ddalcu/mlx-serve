//! BiRefNet's deformable convolution columns as one Metal dispatch.

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");

pub const DEFORM_SOURCE = kernelSource("kernels/vision/deform_cols.metal");

var deform_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// torchvision `deform_conv2d`'s columns for BiRefNet's decoder: `x` `[h*w, C]` (f16 or bf16, C a multiple of 4),
/// `off` f32 `[h*w, 2K]` (each tap's row then column offset), `msk` `[h*w, K]` of x's dtype, K = k*k taps. Out
/// `[h*w, K*C]`, tap-major: each tap's bilinear sample (zero outside the plane) times its modulator.
pub fn deformCols(x: mlx.mlx_array, off: mlx.mlx_array, msk: mlx.mlx_array, k: c_int, h: c_int, w: c_int, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if ((dt != .float16 and dt != .bfloat16) or mlx.mlx_array_dtype(msk) != dt or mlx.mlx_array_dtype(off) != .float32) return null;
    const hw: usize = @intCast(h * w);
    const taps = k * k;
    const c: c_int = @intCast(mlx.mlx_array_size(x) / @max(hw, 1));
    if (hw == 0 or @rem(c, 4) != 0 or mlx.mlx_array_size(x) != hw * @as(usize, @intCast(c))) return null;
    if (mlx.mlx_array_size(off) != hw * @as(usize, @intCast(2 * taps)) or mlx.mlx_array_size(msk) != hw * @as(usize, @intCast(taps))) return null;
    const x2 = try rowsOf(x, c, s);
    defer _ = mlx.mlx_array_free(x2);
    const off2 = try rowsOf(off, 2 * taps, s);
    defer _ = mlx.mlx_array_free(off2);
    const msk2 = try rowsOf(msk, taps, s);
    defer _ = mlx.mlx_array_free(msk2);
    if (deform_kernel == null) {
        const ins = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "X", "OFF", "MSK" }, 3);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"O"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const kn = mlx.mlx_fast_metal_kernel_new("msv_deform_cols", ins, outs, DEFORM_SOURCE, "", true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        deform_kernel = kn;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ h * w, taps * c }, 2, dt));
    const cx = @min(@divExact(c, 4), 32);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(c, 4), taps, h * w));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, cx, 1, @divTrunc(256, cx)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KS", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W", w));
    const in = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ x2, off2, msk2 }, 3);
    defer _ = mlx.mlx_vector_array_free(in);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, deform_kernel.?, in, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// `x` as `[rows, n]`: the row-major view the kernel reads.
fn rowsOf(x: mlx.mlx_array, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const rows: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(n)));
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, x, &[_]c_int{ rows, n }, 2, s));
    return o;
}
