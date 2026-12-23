const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glue = @import("glue.zig");

pub const source = @import("../../mlx/kernels.zig").source("plugins/minimax_h3/kernels/realita_rope.metal");
var kernel: ?mlx.mlx_fast_metal_kernel = null;
const A = mlx.mlx_array;

pub fn rotate(x: A, cos: A, sin: A, s: mlx.mlx_stream) !?A {
    if (!glue.enabled() or !mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 4 or sh[0] != 1 or sh[3] != 128 or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    for ([_]A{ cos, sin }) |a| {
        if (mlx.mlx_array_dtype(a) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(a), &.{ 1, 1, sh[2], 48 })) return null;
    }
    if (kernel == null) kernel = try glue.makeKernel("msv_realita_rope", &.{ "X", "COS", "SIN" }, &.{"OUT"}, source, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, sh[2], sh[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    var out: [1]A = undefined;
    try glue.apply(kernel.?, cfg, &.{ x, cos, sin }, &out, s);
    return out[0];
}
