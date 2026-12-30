//! Resample to 16 kHz using the measured soxr HQ low-pass response at a 24 kHz input rate.
const std = @import("std");

const resample = @import("../../sdk/media/resample.zig");
const offload = @import("../../sdk/media/progress.zig").offload;
const Progress = @import("../../abi/media.zig").Progress;

const filter = resample.Kaiser{
    .beta = 13.04,
    .cutoff = 0.95687183,
    .width = 290.5 / 3.0,
    .padding = .zero,
    .rounding = .nearest,
};

fn makePlan(a: std.mem.Allocator, len: usize, sr: u32) !resample.Plan {
    return resample.Plan.init(a, len, sr, filter);
}

pub fn mono16k(a: std.mem.Allocator, x: []const f32, sr: u32, progress: ?*const Progress) ![]f32 {
    const plan = try offload(makePlan, .{ a, x.len, sr });
    defer a.free(plan.taps);
    const out = try a.alloc(f32, plan.len);
    errdefer a.free(out);
    var first: usize = 0;
    while (first < out.len) {
        // Only the inference thread may call the scheduler's boundary.
        if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
        const end = @min(out.len, first + 2048);
        offload(resample.Plan.render, .{ plan, x, first, out[first..end] });
        first = end;
    }
    return out;
}

test "voice_assessment: 24 kHz audio uses the speech-mlx HQ filter with zero padding" {
    const pcm = [_]f32{ 1, 0, -1, 0, 1, -0.25, -0.5, 0.25, 0.5, 0.75, -1, 0 };
    const got = try mono16k(std.testing.allocator, &pcm, 24000, null);
    defer std.testing.allocator.free(got);
    const expected = [_]f32{ 0.81702715, -0.60664105, -0.04691706, 0.61529994, -0.70531535, 0.70529413, 0.1932897, -0.47918522 };
    try std.testing.expectEqual(expected.len, got.len);
    for (got, expected) |v, w| try std.testing.expectApproxEqAbs(w, v, 1e-6);
}

test "voice_assessment: chat runs and cancellation interrupts the high-rate filter between output blocks" {
    const progress = @import("../../sdk/media/progress.zig");
    const abi = @import("../../abi/media.zig");
    const Hook = struct {
        served: u32 = 0,
        polls: u32 = 0,
        caller: std.Thread.Id,
        wrong_thread: bool = false,

        fn ignore(_: *anyopaque) void {}
        fn serve(ctx: *anyopaque, _: *const std.atomic.Value(bool)) void {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.served += 1;
        }
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn poll(ctx: ?*anyopaque) callconv(.c) bool {
            const h: *@This() = @ptrCast(@alignCast(ctx.?));
            h.wrong_thread = h.wrong_thread or h.caller != std.Thread.getCurrentId();
            h.polls += 1;
            return h.polls == 2;
        }
    };
    var hook = Hook{ .caller = std.Thread.getCurrentId() };
    const y = progress.Yield{ .ctx = &hook, .step = Hook.ignore, .serve_until = Hook.serve, .wake = Hook.ignore };
    progress.genYield().* = &y;
    defer progress.genYield().* = null;
    const p = abi.Progress{ .ctx = &hook, .report = Hook.report, .boundary = Hook.poll };
    const x = try std.testing.allocator.alloc(f32, 384000);
    defer std.testing.allocator.free(x);
    @memset(x, 0.5);
    try std.testing.expectError(error.Cancelled, mono16k(std.testing.allocator, x, 384000, &p));
    try std.testing.expect(!hook.wrong_thread and hook.served >= 2);
}

test "voice_assessment: filter chunks preserve the sample grid across seams" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 13133);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @sin(0.08 * @as(f32, @floatFromInt(i)));
    const got = try mono16k(a, x, 44100, null);
    defer a.free(got);
    const full = try resample.mono16k(a, x, 44100, filter);
    defer a.free(full);
    try std.testing.expectEqualSlices(f32, full, got);
}
