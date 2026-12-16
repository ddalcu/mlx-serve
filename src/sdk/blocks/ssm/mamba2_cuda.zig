//! One warp keeps a channel's f32 state live over the whole scan.
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const source = @import("../../../mlx/kernels.zig").source;
const Geo = @import("../../bases/blocks/mamba2.zig").Mamba2.Geo;
const Array = ops.Array;
pub const threads = 128;

// Other CUDA families have not been checked against MLX's reduction order.
pub const targets = [_]u32{ 120, 121 };

pub fn supportedDevice() bool {
    if (!mlx.cudaAvailable()) return false;
    const major = mlx.cudaComputeCapability(.major);
    const minor = mlx.cudaComputeCapability(.minor);
    for (targets) |sm| if (major == sm / 10 and minor == sm % 10) return true;
    return false;
}

pub fn supported(s: mlx.mlx_stream, geo: Geo, dt: mlx.mlx_dtype) bool {
    if (dt != .bfloat16) return false;
    const tested = switch (geo.heads) {
        64, 128 => geo.head_dim == 64 and geo.groups == 8 and geo.state == 128,
        4 => geo.head_dim == 32 and geo.groups == 2 and geo.state == 32,
        else => false,
    };
    return tested and supportedDevice() and mlx.streamOnGpuDevice(s);
}

var kernel: ?mlx.mlx_fast_cuda_kernel = null;

const Result = struct { y: Array, states: Array };

pub fn scan(g: *ops.Graph, geo: Geo, conv: Array, dt: Array, decay: Array, initial: Array, save: bool) !Result {
    if (kernel == null) {
        const ins = [_][*:0]const u8{ "conv", "dt", "decay", "initial" };
        const outs = [_][*:0]const u8{ "out", "states" };
        const names = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(names);
        const outputs = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(outputs);
        const header = "#include <cooperative_groups.h>\n#include <cooperative_groups/reduce.h>\n";
        const k = mlx.mlx_fast_cuda_kernel_new("msv_mamba2_scan", names, outputs, source("kernels/ssm/mamba2_scan.cu"), header, true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
        @import("../../util/log.zig").info("[ssm] CUDA Mamba2 scan engaged: {d} heads, {d} states\n", .{ geo.heads, geo.state });
    }
    const rows = ops.shape(dt)[1];
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rows, geo.heads, geo.head_dim }, 4, .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &[_]c_int{ if (save) rows else 1, 1, geo.heads, geo.head_dim, geo.state }, 5, .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, geo.inner() * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "HEADS", geo.heads));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "HEAD_DIM", geo.head_dim));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "GROUPS", geo.groups));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "STATE", geo.state));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "INNER", geo.inner()));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "CONV_DIM", geo.convDim()));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "SAVE", @intFromBool(save)));
    const args = [_]Array{ conv, dt, decay, initial };
    const inputs = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, kernel.?, inputs, cfg, g.s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    const result = try g.adopt(y);
    var states = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&states, outputs, 1));
    return .{ .y = result, .states = try g.adopt(states) };
}
