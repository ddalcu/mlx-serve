//! Resample to 16 kHz using the measured soxr HQ low-pass response at a 24 kHz input rate.
const std = @import("std");

pub fn mono16k(a: std.mem.Allocator, x: []const f32, sr: u32) ![]f32 {
    return @import("../../sdk/media/resample.zig").mono16k(a, x, sr, .{
        .beta = 13.04,
        .cutoff = 0.95687183,
        .width = 290.5 / 3.0,
        .padding = .zero,
        .rounding = .nearest,
    });
}

test "voice_assessment: 24 kHz audio uses the speech-mlx HQ filter with zero padding" {
    const pcm = [_]f32{ 1, 0, -1, 0, 1, -0.25, -0.5, 0.25, 0.5, 0.75, -1, 0 };
    const got = try mono16k(std.testing.allocator, &pcm, 24000);
    defer std.testing.allocator.free(got);
    const expected = [_]f32{ 0.81702715, -0.60664105, -0.04691706, 0.61529994, -0.70531535, 0.70529413, 0.1932897, -0.47918522 };
    try std.testing.expectEqual(expected.len, got.len);
    for (got, expected) |v, w| try std.testing.expectApproxEqAbs(w, v, 1e-6);
}
