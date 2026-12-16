//! One warp keeps a channel's f32 state live over the whole scan.
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const source = @import("../../../mlx/kernels.zig").source;
const Array = ops.Array;
pub const threads = 128;

pub fn supported(s: mlx.mlx_stream, heads: c_int, dim: c_int, groups: c_int, state: c_int, dt: mlx.mlx_dtype) bool {
    return heads == 64 and dim == 64 and groups == 8 and state == 128 and dt == .bfloat16 and
        mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and mlx.cudaComputeCapability(.major) == 12 and mlx.cudaComputeCapability(.minor) == 1;
}

var kernel: ?mlx.mlx_fast_cuda_kernel = null;

const Result = struct { y: Array, states: Array };

pub fn scan(g: *ops.Graph, conv: Array, dt: Array, decay: Array, initial: Array, save: bool) !Result {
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
        @import("../../util/log.zig").info("[ssm] CUDA Mamba2 scan engaged: 64 heads, 128 states\n", .{});
    }
    const rows = ops.shape(dt)[1];
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, rows, 64, 64 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &[_]c_int{ if (save) rows else 1, 1, 64, 64, 128 }, 5, .float32));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, 4096 * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, threads, 1, 1));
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
