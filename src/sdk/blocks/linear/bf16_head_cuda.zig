//! Dense BF16 output weights, with the accumulation and logits of an F32 matrix-vector product.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const Scope = @import("../../../mlx/scope.zig").Scope;
const source = @import("../../../mlx/kernels.zig").source;
const cuda = @import("../cuda_launch.zig");
const Array = mlx.mlx_array;

pub const threads = 256;

pub fn kernel(comptime dtype: mlx.mlx_dtype) cuda.Kernel {
    return .{
        .name = switch (dtype) {
            .bfloat16 => "msv_bf16_head_bf16",
            .float32 => "msv_bf16_head_f32",
            else => unreachable,
        },
        .body = source("kernels/linear/bf16_head.cu"),
        .header = "#include <cooperative_groups/reduce.h>\n#include <cuda/std/type_traits>\n",
        .inputs = &.{ "hidden", "weight" },
        .outputs = &.{"logits"},
    };
}

pub fn project(sc: *Scope, hidden: Array, weight: Array) !?Array {
    if (!cuda.enabled(sc.s)) return null;
    const x = mlx.getShape(hidden);
    // Matrix products have a different summation order. They are normal during warm-up and verification.
    if (x.len != 2 or x[0] != 1) return null;
    if (mlx.mlx_array_dtype(weight) != .bfloat16) return cuda.decline("dense head", "weights are not BF16");
    const w = mlx.getShape(weight);
    if (w.len != 2 or w[0] < 1 or w[0] > (std.math.maxInt(c_int) - threads + 1) / 32)
        return cuda.decline("dense head", "invalid vocabulary size or matrix rank");
    if (x[1] != w[1]) return cuda.decline("dense head", "hidden and weight widths differ");
    if (w[1] <= 0 or @rem(w[1], 128) != 0) return cuda.decline("dense head", "width must be a positive multiple of 128");

    switch (mlx.mlx_array_dtype(hidden)) {
        inline .bfloat16, .float32 => |dtype| {
            const result = try cuda.launchScope(sc, kernel(dtype), .{ hidden, weight }, .{
                .{ .shape = &.{ 1, w[0] }, .dtype = .float32 },
            }, .{ 32 * w[0], 1, 1 }, .{ threads, 1, 1 }, &.{.{ "D", w[1] }});
            return result[0];
        },
        else => return cuda.decline("dense head", "hidden row must be BF16 or F32"),
    }
}
