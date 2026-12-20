//! MLX custom kernels on the inference thread. A name identifies one source and pointer signature.
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const Scope = @import("../../mlx/scope.zig").Scope;
const log = @import("../util/log.zig");
const Array = mlx.mlx_array;

pub fn enabled(stream: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(stream);
}

pub fn decline(comptime name: []const u8, comptime reason: []const u8) ?Array {
    const Once = struct {
        const message = "[cuda] " ++ name ++ " declined: " ++ reason ++ "\n";
        var logged = false;
    };
    if (!Once.logged) {
        log.info(Once.message, .{});
        Once.logged = true;
    }
    return null;
}

pub const Kernel = struct {
    name: [:0]const u8,
    body: [:0]const u8,
    header: [:0]const u8 = "",
    contiguous: bool = true,
    shared_bytes: c_int = 0,
    /// Optional template parameter for the first output's dtype.
    dtype_arg: ?[*:0]const u8 = null,
    inputs: []const [*:0]const u8,
    outputs: []const [*:0]const u8,

    fn get(comptime self: Kernel, comptime message: []const u8, fields: anytype) !mlx.mlx_fast_cuda_kernel {
        const Cache = struct {
            const name = self.name;
            var kernel: ?mlx.mlx_fast_cuda_kernel = null;
        };
        if (Cache.kernel) |k| return k;
        const ins = mlx.mlx_vector_string_new_data(self.inputs.ptr, self.inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(self.outputs.ptr, self.outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_cuda_kernel_new(Cache.name, ins, outs, self.body, self.header, self.contiguous, self.shared_bytes);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        Cache.kernel = k;
        log.info(message, fields);
        return k;
    }
};

pub const Output = struct { shape: []const c_int, dtype: mlx.mlx_dtype };
pub const Arg = struct { [*:0]const u8, c_int };

/// MLX takes a grid in threads. Each returned array belongs to sc.
pub fn launchScope(
    sc: *Scope,
    comptime spec: Kernel,
    inputs: [spec.inputs.len]Array,
    outputs: [spec.outputs.len]Output,
    grid: [3]c_int,
    block: [3]c_int,
    args: []const Arg,
) ![spec.outputs.len]Array {
    const out = try apply(sc.s, spec, inputs, outputs, grid, block, args, "[cuda] " ++ spec.name ++ " engaged\n", .{});
    defer _ = mlx.mlx_vector_array_free(out);
    var result: [spec.outputs.len]Array = undefined;
    for (&result, 0..) |*item, i| {
        var value = mlx.mlx_array_new();
        item.* = try sc.res(mlx.mlx_vector_array_get(&value, out, i), &value);
    }
    return result;
}

/// The graph owns the outputs. Log the geometry only on first use.
pub fn launchGraph(
    g: *Graph,
    comptime spec: Kernel,
    inputs: [spec.inputs.len]Array,
    outputs: [spec.outputs.len]Output,
    grid: [3]c_int,
    block: [3]c_int,
    args: []const Arg,
    comptime message: []const u8,
    fields: anytype,
) ![spec.outputs.len]Array {
    const out = try apply(g.s, spec, inputs, outputs, grid, block, args, message, fields);
    defer _ = mlx.mlx_vector_array_free(out);
    var result: [spec.outputs.len]Array = undefined;
    for (&result, 0..) |*item, i| item.* = try g.call(mlx.mlx_vector_array_get, .{ out, i });
    return result;
}

fn apply(
    stream: mlx.mlx_stream,
    comptime spec: Kernel,
    inputs: [spec.inputs.len]Array,
    outputs: [spec.outputs.len]Output,
    grid: [3]c_int,
    block: [3]c_int,
    args: []const Arg,
    comptime message: []const u8,
    fields: anytype,
) !mlx.mlx_vector_array {
    if (comptime @import("builtin").os.tag.isDarwin()) return error.CudaUnavailable;
    const kernel = try spec.get(message, fields);
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, block[0], block[1], block[2]));
    if (spec.dtype_arg) |name| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, name, outputs[0].dtype));
    for (args) |arg| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, arg[0], arg[1]));
    for (outputs) |out| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, out.shape.ptr, out.shape.len, out.dtype));

    const in = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var out = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&out, kernel, in, config, stream));
    return out;
}
