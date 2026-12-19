//! The GPU the CUDA embedding paths were measured on (GB10, compute capability 12.1). They are on by default there
//! only; elsewhere the paths main takes serve (docs/CUDA.md: a fast path is on by default only where it was measured).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

/// 0 = not read yet, 1 = another device, 2 = the measured one. Atomic: admission reads it on connection threads, after
/// the inference thread read the device at startup (`prime`).
var cached: std.atomic.Value(u8) = .init(0);

/// Whether `s` runs on the measured GPU.
pub fn measured(s: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and defaultMeasured();
}

/// Whether the default device is the measured GPU (no stream at hand: a load's admission). Read once per process.
pub fn defaultMeasured() bool {
    const c = cached.load(.acquire);
    if (c != 0) return c == 2;
    if (!mlx.cudaAvailable()) return false;
    const v = isMeasured(mlx.cudaComputeCapability(.major), mlx.cudaComputeCapability(.minor));
    cached.store(if (v) 2 else 1, .release);
    return v;
}

/// Reads the device on the inference thread (the MLX caller) at startup, before any connection thread asks.
pub fn prime() void {
    _ = defaultMeasured();
}

/// Compute capability 12.1; an unreadable one (0) is not.
pub fn isMeasured(major: usize, minor: usize) bool {
    return major == 12 and minor == 1;
}

/// GB10 changes the output and down reductions at 17..64 rows, gate and up at 65..96.
/// Keep a short batch whole there. For a longer batch trim only as far as the original reduction allows.
pub fn projectionRows(texts: usize, rows: usize) usize {
    if (rows > 16 and rows <= 96) return rows;
    if (texts > 16 and texts <= 96) return 97;
    return texts;
}

test "embed_device: a long batch of 17 to 96 texts trims to the first safe matmul height" {
    for ([_]usize{ 17, 32, 33, 64, 65, 96 }) |n| {
        try std.testing.expectEqual(97, projectionRows(n, n * 232));
    }
    try std.testing.expectEqual(16, projectionRows(16, 3712));
    try std.testing.expectEqual(128, projectionRows(128, 29696));
    try std.testing.expectEqual(80, projectionRows(16, 80));
}

test "embed_device: only compute capability 12.1 is the measured device; a CPU stream never is" {
    try std.testing.expect(isMeasured(12, 1));
    for ([_][2]usize{ .{ 12, 0 }, .{ 9, 0 }, .{ 8, 9 }, .{ 7, 5 }, .{ 0, 0 }, .{ 11, 0 } }) |cc| try std.testing.expect(!isMeasured(cc[0], cc[1]));
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expect(!measured(s));
}
