//! NemoChonk's non-gated expert activation and FP32 wide residuals on CUDA.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const source = @import("../../mlx/kernels.zig").source;
const cuda = @import("../../sdk/blocks/cuda_launch.zig");
const Array = mlx.mlx_array;
const Dtype = mlx.mlx_dtype;

pub const threads = 256;
pub const rms_threads = 128;
pub const activation_kernel: cuda.Kernel = .{
    .name = "nemochonk_activation",
    .inputs = &.{"z"},
    .outputs = &.{"out"},
    .header = "#include <mlx/backend/cuda/device/binary_ops.cuh>\n#include <mlx/backend/cuda/device/unary_ops.cuh>\n",
    .body = source("plugins/nemochonk/kernels/activation.cu"),
};
pub const read_kernel: cuda.Kernel = .{
    .name = "nemochonk_wide_read",
    .inputs = &.{ "r", "weight", "norm" },
    .outputs = &.{"out"},
    .header = "#include <cooperative_groups/reduce.h>\n#include <cuda/std/type_traits>\n",
    .body = source("plugins/nemochonk/kernels/wide_read.cu"),
};
pub const write_kernel: cuda.Kernel = .{
    .name = "nemochonk_wide_write",
    .inputs = &.{ "r", "u", "ret", "weight" },
    .outputs = &.{"out"},
    .body = source("plugins/nemochonk/kernels/wide_write.cu"),
};

fn supported(dt: Dtype) bool {
    return dt == .bfloat16 or dt == .float32;
}

// MLX rounds the grid up in signed int arithmetic.
fn fits(n: usize) bool {
    return n > 0 and n <= std.math.maxInt(c_int) - threads;
}

// MLX caches generated pointer signatures by name and template arguments.
pub fn activation(sc: *Scope, z: Array, scale: f32, dt: Dtype) !?Array {
    if (!cuda.enabled(sc.s)) return null;
    const sh = mlx.getShape(z);
    const n = mlx.mlx_array_size(z);
    const input = mlx.mlx_array_dtype(z);
    if (!fits(n) or sh.len == 0 or sh.len > 8 or !(scale > 0) or !supported(input) or !supported(dt)) return null;

    const y = try cuda.launchScope(sc, activation_kernel, .{z}, .{
        .{ .shape = sh, .dtype = dt },
    }, .{ @intCast(n), 1, 1 }, .{ threads, 1, 1 }, &.{
        .{ "INPUT_DT", @backingInt(input) }, .{ "OUT_DT", @backingInt(dt) },
        .{ "SCALE", @bitCast(scale) },       .{ "INV_SCALE", @bitCast(1.0 / scale) },
    });
    return y[0];
}

fn factors(w: Array, streams: c_int) bool {
    return mlx.mlx_array_dtype(w) == .float32 and std.mem.eql(c_int, mlx.getShape(w), &.{ 1, 1, streams, 1 });
}

fn wide(r: Array, w: Array) bool {
    const sh = mlx.getShape(r);
    return sh.len == 4 and fits(mlx.mlx_array_size(r)) and supported(mlx.mlx_array_dtype(r)) and
        sh[2] <= @import("config.zig").max_residual_streams and factors(w, sh[2]);
}

pub fn read(sc: *Scope, r: Array, w: Array, norm: Array, eps: f32) !?Array {
    if (!cuda.enabled(sc.s) or !wide(r, w)) return null;
    const sh = mlx.getShape(r);
    // A one-stream sum is an identity in MLX. Adding +0 would lose a negative zero.
    if (sh[2] == 1) return null;
    const h = sh[3];
    const dt = mlx.mlx_array_dtype(norm);
    if (!supported(dt) or !std.mem.eql(c_int, mlx.getShape(norm), &.{h})) return null;

    // Whole 64-lane tiles keep col_reduce_small's sequential sum. Match MLX's
    // rms_norm_small block choice, including the partially filled last tile.
    const lanes: c_int = if (dt == .bfloat16) 8 else 4;
    if (@rem(h, 64 * lanes) != 0 or h > rms_threads * 8 * lanes) return null;
    const vectors = @divExact(h, lanes);
    const block: c_int = if (@rem(vectors, rms_threads) != 0 and vectors <= 64 * 8) 64 else rms_threads;
    const chunks = @divTrunc(vectors + block - 1, block);
    const y = try cuda.launchScope(sc, read_kernel, .{ r, w, norm }, .{
        .{ .shape = &.{ sh[0], sh[1], h }, .dtype = dt },
    }, .{ sh[0] * sh[1] * block, 1, 1 }, .{ block, 1, 1 }, &.{
        .{ "R_DT", @backingInt(mlx.mlx_array_dtype(r)) }, .{ "OUT_DT", @backingInt(dt) },
        .{ "STREAMS", sh[2] },                            .{ "CHUNKS", chunks },
        .{ "EPS", @bitCast(eps) },
    });
    return y[0];
}

pub fn write(sc: *Scope, r: Array, u: Array, ret: Array, w: Array) !?Array {
    if (!cuda.enabled(sc.s) or !wide(r, w)) return null;
    const sh = mlx.getShape(r);
    const dt = mlx.mlx_array_dtype(r);
    const update = mlx.mlx_array_dtype(u);
    if (!factors(ret, sh[2]) or !supported(update) or !std.mem.eql(c_int, mlx.getShape(u), &.{ sh[0], sh[1], sh[3] })) return null;
    const y = try cuda.launchScope(sc, write_kernel, .{ r, u, ret, w }, .{
        .{ .shape = sh, .dtype = dt },
    }, .{ @intCast(mlx.mlx_array_size(u)), 1, 1 }, .{ threads, 1, 1 }, &.{
        .{ "R_DT", @backingInt(dt) }, .{ "U_DT", @backingInt(update) }, .{ "STREAMS", sh[2] },
    });
    return y[0];
}
