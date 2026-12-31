//! Voice activity and playback-reference cancellation for a 16 kHz microphone.
//! The client supplies 20 ms blocks. All timing uses samples, not network arrival.
const std = @import("std");

pub const frame = 320;
const Block = [frame]f32;
const preroll = 10 * frame;
const max_samples = 24 * 16000;

fn power(x: []const f32) f32 {
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    return sum;
}

// Remove the strongest delayed copy of the far end. The browser's hardware AEC
// handles the room response; this also works on an aligned digital loopback.
// Keep uncorrelated near-end speech during double talk.
const Echo = struct {
    const delay = 12 * frame;
    ref: [delay + frame]f32 = @splat(0),
    tail: usize = 0,

    fn cancel(e: *Echo, mic: *Block, playback: *const Block) void {
        if (power(playback) > 0.00001) e.tail = 13;
        if (e.tail == 0) return;
        e.tail -= 1;
        @memmove(e.ref[0..delay], e.ref[frame..]);
        @memcpy(e.ref[delay..], playback);
        const energy = power(mic);
        if (energy < 0.00001) return;
        var best: usize = 0;
        var peak: f32 = 0;
        // Search the entire delay range sparsely, then verify at full resolution.
        var offset: usize = 0;
        while (offset <= delay) : (offset += 2) {
            var dot: f32 = 0;
            var norm: f32 = 0;
            var j: usize = 0;
            while (j < frame) : (j += 8) {
                const r = e.ref[offset + j];
                norm += r * r;
                dot += mic[j] * r;
            }
            const score = dot * dot / (norm + 1e-7);
            if (score > peak) {
                peak = score;
                best = offset;
            }
        }
        var gain: f32 = 0;
        peak = 0;
        for (best -| 2..@min(best + 2, delay) + 1) |k| {
            const ref = e.ref[k..][0..frame];
            var dot: f32 = 0;
            for (mic, ref) |v, r| dot += v * r;
            const scale = dot / (power(ref) + 1e-7);
            if (dot * scale > peak) {
                peak = dot * scale;
                gain = scale;
                offset = k;
            }
        }
        if (peak < energy * 0.30 or @abs(gain) > 4) return;
        for (mic, e.ref[offset..][0..frame]) |*v, r| v.* = std.math.clamp(v.* - gain * r, -1, 1);
    }
};

pub const Event = enum { none, started, partial, final, discarded };
pub const Detector = struct {
    echo: Echo = .{},
    pcm: std.ArrayList(f32) = .empty,
    speaking: bool = false,
    run: usize = 0,
    voiced: usize = 0,
    silence: usize = 0,
    floor: f32 = 0.0015,
    next_partial: usize = 0,
    /// The last block: the echo-cancelled microphone and the playback reference.
    near: Block = @splat(0),
    far: Block = @splat(0),

    pub fn deinit(d: *Detector, a: std.mem.Allocator) void {
        d.pcm.deinit(a);
    }
    pub fn reset(d: *Detector) void {
        d.pcm.clearRetainingCapacity();
        d.speaking = false;
        d.run = 0;
        d.voiced = 0;
        d.silence = 0;
    }
    pub fn finish(d: *const Detector) Event {
        if (!d.speaking) return .none;
        return if (d.voiced >= 7) .final else .discarded;
    }
    pub fn push(d: *Detector, a: std.mem.Allocator, bytes: []const u8, reply: bool) !Event {
        const stride: usize = switch (bytes.len) {
            frame * 2 => 2,
            frame * 4 => 4,
            else => return error.InvalidFrame,
        };
        var mic: Block = undefined;
        var reference: Block = @splat(0);
        for (0..frame) |j| {
            const p = bytes[j * stride ..];
            mic[j] = @as(f32, @floatFromInt(std.mem.readInt(i16, p[0..2], .little))) / 32768;
            if (stride == 4) reference[j] = @as(f32, @floatFromInt(std.mem.readInt(i16, p[2..4], .little))) / 32768;
        }
        d.echo.cancel(&mic, &reference);
        d.near = mic;
        d.far = reference;
        const rms = @sqrt(power(&mic) / frame);
        const loud = rms > @max(if (d.speaking) @as(f32, 0.004) else 0.007, d.floor * 3);
        if (!loud and !d.speaking) d.floor += 0.03 * (@min(rms, 0.025) - d.floor);
        if (!d.speaking and d.pcm.items.len >= preroll) {
            @memmove(d.pcm.items[0 .. preroll - frame], d.pcm.items[frame..preroll]);
            d.pcm.items.len = preroll - frame;
        }
        try d.pcm.appendSlice(a, &mic);
        if (!d.speaking) {
            d.run = if (loud) d.run + 1 else 0;
            const onset: usize = if (reply) 6 else 3;
            if (d.run < onset) return .none;
            d.speaking = true;
            d.voiced = d.run;
            d.next_partial = d.pcm.items.len + 32 * frame;
            return .started;
        }
        d.voiced += @intFromBool(loud);
        d.silence = if (loud) 0 else d.silence + 1;
        if (d.silence >= 22 or d.pcm.items.len >= max_samples) return d.finish();
        if (d.pcm.items.len >= d.next_partial and loud) {
            // Re-decode a bounded prefix. Back off as it grows.
            d.next_partial = d.pcm.items.len + @max(40 * frame, d.pcm.items.len / 2);
            return .partial;
        }
        return .none;
    }
};

test "conversation: silence, speech, partial, endpoint and new onset during playback" {
    const a = std.testing.allocator;
    var d = Detector{};
    defer d.deinit(a);
    const quiet: [frame * 2]u8 = @splat(0);
    const speech: [frame * 2]u8 = @splat(9);
    for (0..18) |_| try std.testing.expectEqual(Event.none, try d.push(a, &quiet, false));
    for (0..2) |_| try std.testing.expectEqual(Event.none, try d.push(a, &speech, false));
    try std.testing.expectEqual(Event.started, try d.push(a, &speech, false));
    for (0..31) |_| _ = try d.push(a, &speech, false);
    try std.testing.expectEqual(Event.partial, try d.push(a, &speech, false));
    for (0..21) |_| try std.testing.expectEqual(Event.none, try d.push(a, &quiet, false));
    try std.testing.expectEqual(Event.final, try d.push(a, &quiet, false));
    d.reset();
    for (0..5) |_| try std.testing.expectEqual(Event.none, try d.push(a, &speech, true));
    try std.testing.expectEqual(Event.started, try d.push(a, &speech, true));
    try std.testing.expectEqual(Event.discarded, d.finish());
}
test "conversation: validate frame size and force a turn before the natural endpoint" {
    const a = std.testing.allocator;
    var d = Detector{};
    defer d.deinit(a);
    try std.testing.expectError(error.InvalidFrame, d.push(a, "short", false));
    try std.testing.expectEqual(Event.none, d.finish());
    const speech: [frame * 2]u8 = @splat(9);
    for (0..7) |_| _ = try d.push(a, &speech, false);
    try std.testing.expectEqual(Event.final, d.finish());
    d.reset();
    try std.testing.expectEqual(Event.none, d.finish());
}
test "conversation: delayed assistant echo is removed while independent speech survives" {
    var echo = Echo{};
    var rng = std.Random.DefaultPrng.init(42);
    var playback: Block = undefined;
    for (&playback) |*v| v.* = rng.random().float(f32) - 0.5;
    const quiet: Block = @splat(0);
    var mic = quiet;
    echo.cancel(&mic, &playback);
    for (&mic, playback) |*v, p| v.* = 0.4 * p;
    echo.cancel(&mic, &quiet);
    try std.testing.expect(power(&mic) < 1e-6);
    for (&mic, playback) |*v, p| v.* = 0.4 * p + 0.1 * (rng.random().float(f32) - 0.5);
    echo.cancel(&mic, &quiet);
    try std.testing.expect(power(&mic) > 0.1 and power(&mic) < 0.5);
}
test "conversation: a block leaves its microphone and playback reference behind for the listener" {
    var d = Detector{};
    defer d.deinit(std.testing.allocator);
    var stereo: [frame * 4]u8 = undefined;
    for (0..frame) |j| {
        std.mem.writeInt(i16, stereo[j * 4 ..][0..2], 16384, .little);
        std.mem.writeInt(i16, stereo[j * 4 + 2 ..][0..2], 0, .little);
    }
    _ = try d.push(std.testing.allocator, &stereo, false);
    try std.testing.expectEqual(@as(f32, 0.5), d.near[7]);
    try std.testing.expectEqual(@as(f32, 0), d.far[7]);
}
