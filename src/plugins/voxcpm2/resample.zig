//! mlx-audio reference WAV preprocessing, from the source rate to 16 kHz.
const std = @import("std");

const sinc = @import("../../sdk/media/resample.zig");
const filter = sinc.Kaiser{
    .beta = 14.769656459379492,
    .cutoff = 0.9475937167399596,
    .width = 64,
    .padding = .edge,
    .rounding = .ceil,
};

pub fn resample(a: std.mem.Allocator, x: []const f32, sr: u32) ![]f32 {
    return sinc.mono16k(a, x, sr, filter);
}

test "voxcpm2: 24 kHz Machinoria references follow mlx_audio's Kaiser filter and edge padding" {
    const pcm = [_]f32{ 1, 0, -1, 0, 1, -0.25, -0.5, 0.25, 0.5, 0.75, -1, 0 };
    const got = try resample(std.testing.allocator, &pcm, 24000);
    defer std.testing.allocator.free(got);
    const want = [_]f32{ 0.99616516, -0.67053139, -0.005500684, 0.58296716, -0.6779452, 0.68118477, 0.2149446, -0.49878815 };
    try std.testing.expectEqual(want.len, got.len);
    for (got, want) |v, w| try std.testing.expectApproxEqAbs(w, v, 1e-6);
}

test "voxcpm2: a split resampling grid preserves the continuous edge-padded reference" {
    const a = std.testing.allocator;
    const pcm = [_]f32{ 1, 0, -1, 0, 1, -0.25, -0.5, 0.25, 0.5, 0.75, -1 };
    const want = try resample(a, &pcm, 24000);
    defer a.free(want);
    const plan = try sinc.Plan.init(a, pcm.len, 24000, filter);
    defer a.free(plan.taps);
    var split: [8]f32 = undefined;
    try std.testing.expectEqual(split.len, plan.len);
    plan.render(&pcm, 0, split[0..3]);
    plan.render(&pcm, 3, split[3..]);
    try std.testing.expectEqualSlices(f32, want, &split);
}
