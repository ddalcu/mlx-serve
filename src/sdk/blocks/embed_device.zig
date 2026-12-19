//! CUDA embedding kernels run on compute capability 12.x (sm_120 RTX 50, sm_121 GB10).
//! Timed on GB10. The `_cuda:` tests compare them with MLX on either device.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

/// 0 = not read yet, 1 = another device, 2 = compute capability 12.x. The inference thread primes
/// the cache at startup and connection threads read it during admission.
var cached: std.atomic.Value(u8) = .init(0);

/// Whether `s` can use the CUDA embedding kernels.
pub fn measured(s: mlx.mlx_stream) bool {
    return mlx.cudaAvailable() and mlx.streamOnGpuDevice(s) and defaultMeasured();
}

/// Load admission has no stream, so cache the default device's eligibility once per process.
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

pub fn isMeasured(major: usize, _: usize) bool {
    return major == 12;
}

test "embed_device: compute capability 12.0 and 12.1 are measured devices; a CPU stream never is" {
    try std.testing.expect(isMeasured(12, 1));
    try std.testing.expect(isMeasured(12, 0));
    for ([_][2]usize{ .{ 9, 0 }, .{ 8, 9 }, .{ 7, 5 }, .{ 0, 0 }, .{ 11, 0 } }) |cc| {
        try std.testing.expect(!isMeasured(cc[0], cc[1]));
    }
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expect(!measured(s));
}
