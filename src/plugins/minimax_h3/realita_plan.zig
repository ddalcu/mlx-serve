//! Realita RefA2V streaming policy from OpenSenseNova/SenseNova-Realita,
//! sensenova_realita/{streaming,models/kv_cache}.py (Apache-2.0).
const std = @import("std");

pub const prompt_origin = 20480;
pub const media_origin = 30000;
pub const Kind = enum { global, reference, prompt, chunk, audio_chunk };
pub const Key = struct { kind: Kind, index: u32 = 0 };
pub const Chunk = struct { frame_start: u32, frame_end: u32, audio_start: u32, audio_end: u32 };

pub const max_prefix = 3 + 1 + history;
const history = 6;
const max_offset = 7;
const chunk_size = 5;

pub const Prefix = struct {
    keys: [max_prefix]Key = undefined,
    len: usize = 0,

    fn add(self: *Prefix, kind: Kind, index: u32) void {
        self.keys[self.len] = .{ .kind = kind, .index = index };
        self.len += 1;
    }

    pub fn slice(self: *const Prefix) []const Key {
        return self.keys[0..self.len];
    }
};

// Each five-latent group spans [1,4,4,4,4] video frames at 24 Hz, with audio at 40 Hz.
pub fn videoTime(frame: u32) f64 {
    const offset = frame % chunk_size;
    const frames = @as(u64, frame / chunk_size) * 17 + (4 * offset -| 3);
    return media_origin + @as(f64, @floatFromInt(frames * 5)) / 3;
}

pub const Plan = struct {
    video_t: u32,
    audio_t: u32,
    starts: []const u32 = &.{0},

    pub fn validate(self: Plan) !void {
        if (self.video_t == 0 or self.audio_t == 0 or self.starts.len == 0 or self.starts[0] != 0)
            return error.InvalidStreamingPlan;
        for (self.starts[1..], self.starts[0 .. self.starts.len - 1]) |start, prev| {
            if (start <= prev or start >= self.count()) return error.InvalidStreamingPlan;
        }
    }

    pub fn count(self: Plan) u32 {
        return std.math.divCeil(u32, self.video_t, chunk_size) catch unreachable;
    }

    pub fn rolling(self: Plan) bool {
        return self.starts.len > 1 or self.count() > max_offset + 1;
    }

    fn audioBoundary(self: Plan, i: u32) u32 {
        if (i == self.count()) return self.audio_t;
        // Exact ceil avoids an extra audio token every third chunk due to f64 drift.
        return @intCast(@min(self.audio_t, (@as(u64, i) * 85 + 2) / 3));
    }

    // At most a sink, a preceding video chunk, the current video, and six past stereo audio chunks.
    pub fn maxPositionRows(self: Plan, frame_rows: u32) usize {
        const video_frames: usize = @min(3 * chunk_size, self.video_t);
        // @min infers u8 for the 240-latent cap. Widen before doubling for stereo.
        const audio_frames: usize = @min(30 * (history + 2), self.audio_t);
        return video_frames * frame_rows + 2 * audio_frames;
    }

    pub fn chunk(self: Plan, i: u32) Chunk {
        std.debug.assert(i < self.count());
        const start = i * chunk_size;
        return .{
            .frame_start = start,
            .frame_end = @min(start + chunk_size, self.video_t),
            .audio_start = self.audioBoundary(i),
            .audio_end = self.audioBoundary(i + 1),
        };
    }

    fn order(a: u32, b: u32) std.math.Order {
        return std.math.order(a, b);
    }

    pub fn segment(self: Plan, i: u32) u32 {
        std.debug.assert(i < self.count());
        return @intCast(std.sort.upperBound(u32, self.starts, i, order) - 1);
    }

    pub fn prefix(self: Plan, current: u32, noisy: bool) Prefix {
        const seg = self.segment(current);
        const start = self.starts[seg];
        const sink = start -| 1;
        var keys = Prefix{};
        keys.add(.global, 0);
        keys.add(.reference, 0);
        if (noisy) keys.add(.prompt, seg);
        const first = current -| history;
        if (current == start) {
            if (current != 0) keys.add(.chunk, sink);
            return keys;
        }
        if (sink < first) keys.add(.chunk, sink);
        var i = first;
        while (i < current) : (i += 1) {
            keys.add(if (i == sink or i + 1 == current) .chunk else .audio_chunk, i);
        }
        return keys;
    }

    /// A one-chunk sink for a future motion switch is always the preceding full chunk.
    pub fn retain(self: Plan, index: u32, next: u32) ?Kind {
        if (next >= self.count() or index >= next) return null;
        if (index == self.starts[self.segment(next)] -| 1 or index + 1 == next) return .chunk;
        return if (next - index <= history) .audio_chunk else null;
    }

    /// Temporal offset applied to both channels of audio and all video positions.
    pub fn shift(self: Plan, index: u32, current: u32) f64 {
        std.debug.assert(index <= current);
        const sink = self.starts[self.segment(current)] -| 1;
        const offset = if (index == sink) sink else @max(sink, current -| max_offset);
        return -@as(f64, @floatFromInt(@as(u64, offset) * 85)) / 3;
    }
};

test "minimax h3 realita chunk boundaries partition video and stereo audio exactly" {
    const p = Plan{ .video_t = 17, .audio_t = 93 };
    try p.validate();
    try std.testing.expectEqual(4, p.count());
    var last: u32 = 0;
    for ([_]u32{ 29, 57, 85, 93 }, 0..) |end, i| {
        const n: u32 = @intCast(i);
        try std.testing.expectEqual(Chunk{ .frame_start = n * 5, .frame_end = @min(n * 5 + 5, 17), .audio_start = last, .audio_end = end }, p.chunk(n));
        last = end;
    }
    try std.testing.expectEqual(30085.0, videoTime(15));
    try std.testing.expectApproxEqAbs(30008.333333333332, videoTime(2), 1e-10);
}

test "minimax h3 realita motion switch hides but retains previous audio" {
    const p = Plan{ .video_t = 102, .audio_t = 575, .starts = &.{ 0, 10 } };
    try p.validate();
    const before = p.prefix(9, true);
    try std.testing.expectEqual(10, before.slice().len);
    try std.testing.expectEqual(Key{ .kind = .chunk, .index = 0 }, before.slice()[3]);
    try std.testing.expectEqual(Key{ .kind = .audio_chunk, .index = 3 }, before.slice()[4]);
    try std.testing.expectEqual(Key{ .kind = .chunk, .index = 8 }, before.slice()[9]);
    const switched = p.prefix(10, false);
    try std.testing.expectEqualSlices(Key, &.{
        .{ .kind = .global }, .{ .kind = .reference }, .{ .kind = .chunk, .index = 9 },
    }, switched.slice());
    try std.testing.expectEqual(Kind.audio_chunk, p.retain(5, 10).?);
    try std.testing.expectEqual(null, p.retain(0, 10));
    const after = p.prefix(11, true);
    try std.testing.expectEqual(Key{ .kind = .prompt, .index = 1 }, after.slice()[2]);
    try std.testing.expectEqual(Key{ .kind = .audio_chunk, .index = 5 }, after.slice()[3]);
    try std.testing.expectEqual(Key{ .kind = .chunk, .index = 9 }, after.slice()[7]);
    try std.testing.expectEqual(Key{ .kind = .chunk, .index = 10 }, after.slice()[8]);
    try std.testing.expectEqual(null, p.retain(20, 21));
}

test "minimax h3 realita rolling RoPE pins sink and caps current offset" {
    const short = Plan{ .video_t = 37, .audio_t = 207 };
    try std.testing.expect(!short.rolling());
    const longer = Plan{ .video_t = 42, .audio_t = 235 };
    try std.testing.expect(longer.rolling());
    try std.testing.expectEqual(0, short.shift(6, 7));
    try std.testing.expect(longer.shift(7, 8) != 0);
    const p = Plan{ .video_t = 120, .audio_t = 680, .starts = &.{ 0, 10 } };
    try std.testing.expectEqual(0, p.shift(0, 9));
    try std.testing.expectApproxEqAbs(-170.0 / 3.0, p.shift(8, 9), 1e-10);
    try std.testing.expectEqual(-255.0, p.shift(9, 20));
    try std.testing.expectEqual(-255.0, p.shift(10, 10));
    try std.testing.expectApproxEqAbs(-1105.0 / 3.0, p.shift(19, 20), 1e-10);
    for ([_][]const u32{ &.{}, &.{1}, &.{ 0, 1, 1 }, &.{ 0, 3, 1 }, &.{ 0, 24 } }) |starts| {
        var invalid = p;
        invalid.starts = starts;
        try std.testing.expectError(error.InvalidStreamingPlan, invalid.validate());
    }
}

test "minimax h3 realita position capacity includes both channels past 127 audio latents" {
    const p = Plan{ .video_t = 37, .audio_t = 207 };
    try std.testing.expectEqual(15 * 49 + 2 * 207, p.maxPositionRows(49));
    const long = Plan{ .video_t = 102, .audio_t = 575 };
    try std.testing.expectEqual(15 * 49 + 2 * 240, long.maxPositionRows(49));
}
