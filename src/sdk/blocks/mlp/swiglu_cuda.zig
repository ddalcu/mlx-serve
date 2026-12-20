//! SwiGLU on alternating blocks of eight gate and eight up values.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const cuda = @import("../cuda_launch.zig");
const embed_device = @import("../embed_device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;

var silu_tables: [2][2]?mlx.mlx_array = @splat(@splat(null));

/// Both CUDA kernels can look up the first product too, with MLX rounding each op in the gate dtype.
pub fn siluTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype) !mlx.mlx_array {
    const act = @import("fused_activations.zig");
    const index: usize = switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        else => return error.UnsupportedSwigluDtype,
    };
    const slot = &silu_tables[@intFromBool(mlx.streamOnGpuDevice(s))][index];
    if (slot.*) |t| return t;
    const sig = try act.sigmoidTableFor(s, dt);
    const gate = try act.all16BitPatterns(s, dt, std.heap.c_allocator);
    defer _ = mlx.mlx_array_free(gate);
    var table = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(table);
    try mlx.check(mlx.mlx_multiply(&table, gate, sig, s));
    try mlx.check(mlx.mlx_array_eval(table));
    slot.* = table;
    return table;
}

pub const threads = 256;
pub const kernel = cuda.Kernel{
    .name = "msv_swiglu_joined",
    .inputs = &.{ "both", "silu" },
    .outputs = &.{"y"},
    .body = kernelSource("kernels/mlp/swiglu_rows.cu"),
    .dtype_arg = "T",
};

/// [B, S, 2F] or [M, 2F] to the same leading axes with F columns.
pub fn joined(g: *ops.Graph, both: mlx.mlx_array) !?mlx.mlx_array {
    if (!embed_device.enabled(g.s)) return null;
    const dt = mlx.mlx_array_dtype(both);
    if (dt != .bfloat16 and dt != .float16) return null;
    const sh = ops.shape(both);
    if (sh.len < 2 or sh.len > 4) return null;
    const width = sh[sh.len - 1];
    if (width <= 0 or @rem(width, 16) != 0) return null;
    const chunks = mlx.mlx_array_size(both) / 16;
    if (chunks == 0 or chunks > std.math.maxInt(c_int)) return null;
    const f = @divExact(width, 2);
    const rows: c_int = @intCast(chunks / @as(usize, @intCast(@divExact(f, 8))));
    var shape: [4]c_int = undefined;
    @memcpy(shape[0..sh.len], sh);
    shape[sh.len - 1] = f;
    const out = try cuda.launchGraph(g, kernel, .{
        try g.reshape(both, &.{ rows, width }), try siluTable(g.s, dt),
    }, .{.{ .shape = shape[0..sh.len], .dtype = dt }}, .{ @intCast(chunks), 1, 1 }, .{ threads, 1, 1 }, &.{.{ "F", f }}, "[embed] joined SwiGLU engaged: rows={d} F={d}\n", .{ rows, f });
    return out[0];
}

test "swiglu_cuda: every finite bf16 and f16 gate equals the MLX chain" {
    const act = @import("fused_activations.zig");
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.enabled(s)) return error.SkipZigTest;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const patterns = try g.adopt(try act.all16BitPatterns(s, dt, testing.allocator));
        const inf: c_int = if (dt == .bfloat16) 0x7f80 else 0x7c00;
        const by_sign = try g.reshape(patterns, &.{ 2, 0x8000 });
        const gate = try g.sliceAxis(by_sign, 1, 0, inf);
        const up = try g.ones(ops.shape(gate), dt);
        const want = try g.mul(try g.mul(gate, try g.sigmoid(gate)), up);
        const shape = [_]c_int{ 2, @divExact(inf, 8), 8 };
        const pairs = try g.concat(&.{ try g.reshape(gate, &shape), try g.reshape(up, &shape) }, 2);
        const flat = try g.reshape(pairs, &.{-1});
        const shifted = try g.padAxis(flat, 0, 1, 0);
        for ([_]c_int{ 0, 1 }) |start| {
            const buf = if (start == 0) flat else try g.sliceAxis(shifted, 0, start, 4 * inf + start);
            const both = try g.reshape(buf, &.{ 2, 2 * inf });
            const got = (try joined(&g, both)) orelse return error.SwigluDeclined;
            try testing.expect(try bf16BitEqual(got, want, s));
        }
    }
}
