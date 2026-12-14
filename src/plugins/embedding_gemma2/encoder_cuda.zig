const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const compiled = @import("../gemma3/compiled.zig");
const Array = ops.Array;
const Graph = ops.Graph;

const source = @import("../../mlx/kernels.zig").source;
const log = @import("../../sdk/util/log.zig");

var kernel: ?mlx.mlx_fast_cuda_kernel = null;

pub fn supported(s: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and mlx.cudaComputeCapability(.major) == 12 and mlx.cudaComputeCapability(.minor) == 1;
}

/// MLX fuses the gate's cubic with its add in GeGLU but separates them in GELU.
/// Tabulate the MLP's closure with an identity multiplier to preserve its rounding.
pub fn gegluTable(c: *const compiled.Compiled) !Array {
    var g = Graph.init(std.heap.c_allocator, c.s);
    defer g.deinit();
    const bits = try g.astype(try g.arange(0, 65536, 1, .int32), .uint16);
    const gate = try g.call(mlx.mlx_view, .{ bits, mlx.mlx_dtype.bfloat16 });
    const up = try g.ones(&.{65536}, .bfloat16);
    // Leave CUDA compilation to the first embedding request.
    return compiled.apply(c.geglu, &.{ gate, up });
}

pub fn product(g: *Graph, gate: Array, up: Array, table: Array) !?Array {
    if (table.ctx == null or ops.dtype(table) != .bfloat16 or mlx.mlx_array_size(table) != 65536) return null;
    if (ops.dtype(gate) != .bfloat16 or ops.dtype(up) != .bfloat16) return null;
    const sh = ops.shape(gate);
    if (sh.len != 3 or !std.mem.eql(c_int, sh, ops.shape(up))) return null;
    if ((sh[2] != 2048 and sh[2] != 512) or sh[0] <= 0 or sh[0] > 65535 or sh[1] <= 0 or sh[1] > 65535) return null;
    if (kernel == null) {
        const ins = mlx.mlx_vector_string_new_data(&.{ "gate", "up", "lut" }, 3);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_cuda_kernel_new("msv_eg2_geglu", ins, outs, source("plugins/embedding_gemma2/kernels/geglu.cu"), "", false, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
        log.info("[embedding_gemma2] CUDA GeGLU engaged\n", .{});
    }
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, sh[2], sh[1], sh[0]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const inputs = mlx.mlx_vector_array_new_data(&.{ gate, up, table }, 3);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outputs, kernel.?, inputs, cfg, g.s));
    return try g.call(mlx.mlx_vector_array_get, .{ outputs, 0 });
}

const parity = @import("../../sdk/testing/parity.zig");

// Cover the cutoff, every final-block occupancy (eight rows per block) and the padded token budget.
const batches = [_][2]c_int{
    .{ 1, 1 },    .{ 16, 230 }, .{ 32, 230 }, .{ 1, 8191 }, .{ 1, 8192 }, .{ 32, 256 },
    .{ 3, 2731 }, .{ 2, 4097 }, .{ 5, 1639 }, .{ 4, 2049 }, .{ 7, 1171 }, .{ 2, 4099 },
    .{ 3, 2733 }, .{ 40, 230 }, .{ 64, 230 }, .{ 32, 512 }, .{ 64, 512 },
};

test "embedding_gemma2_cuda: lazy GeGLU and strided per-layer GELU match MLX for every bf16 gate bit pattern and padded batches" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!supported(s)) return error.SkipZigTest;
    var c: compiled.Compiled = undefined;
    c.init(s, 0);
    defer c.deinit();
    const mlp = try gegluTable(&c);
    defer _ = mlx.mlx_array_free(mlp);
    try std.testing.expect(!mlx.arrayIsAvailable(mlp));
    var prng = std.Random.DefaultPrng.init(0x9e91);
    inline for ([_]c_int{ 2048, 512 }) |width| {
        const table = if (width == 512) try c.geluTable(.bfloat16) else mlp;
        const stride = if (width == 512) width * 24 else width;
        for ([_][2]c_int{.{ 2, @divExact(32768, width) }} ++ batches) |bt| {
            var g = Graph.init(std.testing.allocator, s);
            defer g.deinit();
            const sh = [_]c_int{ bt[0], bt[1], width };
            const gate = if (bt[0] * bt[1] * width == 65536) blk: {
                const bits = try g.astype(try g.arange(0, 65536, 1, .int32), .uint16);
                break :blk try g.reshape(try g.call(mlx.mlx_view, .{ bits, mlx.mlx_dtype.bfloat16 }), &sh);
            } else try g.adopt(try parity.testRandUniformBf16(prng.random(), &sh, -4, 4, s));
            const x = try g.adopt(try parity.testRandUniformBf16(prng.random(), &.{ bt[0], bt[1], stride }, -2, 2, s));
            const up = try g.sliceAxis(x, 2, stride - width, stride);
            const want = if (width == 512) try g.mul(try g.adopt(try c.geluOf(gate)), up) else try g.adopt(try compiled.apply(c.geglu, &.{ gate, up }));
            const got = try product(&g, gate, up, table) orelse return error.KernelDeclined;
            try std.testing.expect(try parity.bf16BitEqual(want, got, s));
        }
    }
}
