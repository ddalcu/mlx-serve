//! Splash 1.9.3's area average (`average` in its `server/images.py`, OpenCV's INTER_AREA), to the bit: the pixels,
//! and so the digest its prompt cache is keyed on, are the ones its own server makes of the same RGB.

const std = @import("std");

/// `x` rounded to the nearest integer, a half to the even one (Python's `round`, numpy's `rint`).
pub fn roundHalfEven(x: anytype) @TypeOf(x) {
    const down = @floor(x);
    const past = x - down;
    if (past != 0.5) return if (past > 0.5) down + 1 else down;
    return if (@mod(down, 2) == 0) down else down + 1;
}

/// Where new cell `i` of `size` begins among `source` old ones: a cell, and the share of it already past.
const Cut = struct {
    first: usize,
    share: f32,

    fn at(i: usize, source: usize, size: usize) Cut {
        const past: f64 = @floatFromInt(i * source % size);
        return .{ .first = i * source / size, .share = @floatCast(past / @as(f64, @floatFromInt(size))) };
    }
};

fn scaleOf(source: usize, size: usize) f32 {
    return @floatCast(@as(f64, @floatFromInt(size)) / @as(f64, @floatFromInt(source)));
}

/// numpy's pairwise sum of `n` values `stride` apart: its order decides the last bit.
fn pairwise(v: []const f32, stride: usize, n: usize) f32 {
    if (n < 8) {
        var sum: f32 = 0;
        for (0..n) |i| sum += v[i * stride];
        return sum;
    }
    if (n > 128) {
        const half = n / 2 - n / 2 % 8;
        return pairwise(v, stride, half) + pairwise(v[half * stride ..], stride, n - half);
    }
    var r: [8]f32 = undefined;
    for (&r, 0..) |*x, i| x.* = v[i * stride];
    var i: usize = 8;
    while (i < n - n % 8) : (i += 8) for (&r, 0..) |*x, k| {
        x.* += v[(i + k) * stride];
    };
    var sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while (i < n) : (i += 1) sum += v[i * stride];
    return sum;
}

/// Interleaved RGB8 resampled to `out_h` x `out_w`, each pixel the mean of the area it covers. The longer source side
/// goes first and stays in f32 for the second pass; only the result is rounded. Caller owns the pixels.
pub fn resize(allocator: std.mem.Allocator, rgb: []const u8, src_h: u32, src_w: u32, out_h: u32, out_w: u32) ![]u8 {
    if (src_h == 0 or src_w == 0 or out_h == 0 or out_w == 0) return error.InvalidImageDimensions;
    if (rgb.len != @as(usize, src_h) * src_w * 3) return error.InvalidImageBuffer;
    const tall = src_h >= src_w;
    const long: usize, const short: usize = if (tall) .{ src_h, src_w } else .{ src_w, src_h };
    const out_long: usize, const out_short: usize = if (tall) .{ out_h, out_w } else .{ out_w, out_h };
    // Pixels between two neighbours along the longer and along the shorter side.
    const step: usize, const across: usize = if (tall) .{ src_w, 1 } else .{ 1, src_w };
    const out_step: usize, const out_across: usize = if (tall) .{ out_w, 1 } else .{ 1, out_w };

    const out = try allocator.alloc(u8, @as(usize, out_h) * out_w * 3);
    errdefer allocator.free(out);
    const sums = try allocator.alloc(u32, short * 3);
    defer allocator.free(sums);
    const line = try allocator.alloc(f32, short * 3);
    defer allocator.free(line);

    const long_scale = scaleOf(long, out_long);
    const short_scale = scaleOf(short, out_short);
    for (0..out_long) |i| {
        const from: Cut = .at(i, long, out_long);
        const to: Cut = .at(i + 1, long, out_long);
        // Sums of bytes are exact in f32 too, so their order is free.
        @memset(sums, 0);
        for (from.first..to.first) |a| for (0..short) |b| {
            const p = (a * step + b * across) * 3;
            for (sums[b * 3 ..][0..3], rgb[p..][0..3]) |*s, v| s.* += v;
        };
        const last = @min(to.first, long - 1);
        for (0..short) |b| for (0..3) |c| {
            const sum: f32 = @floatFromInt(sums[b * 3 + c]);
            const add = @as(f32, @floatFromInt(rgb[(last * step + b * across) * 3 + c])) * to.share;
            const sub = @as(f32, @floatFromInt(rgb[(from.first * step + b * across) * 3 + c])) * from.share;
            line[b * 3 + c] = (sum + add - sub) * long_scale;
        };
        for (0..out_short) |j| {
            const l: Cut = .at(j, short, out_short);
            const r: Cut = .at(j + 1, short, out_short);
            const end = @min(r.first, short - 1);
            for (0..3) |c| {
                const n = r.first - l.first;
                const sum = if (n == 0) 0 else line[l.first * 3 + c] + if (n > 1) pairwise(line[(l.first + 1) * 3 + c ..], 3, n - 1) else 0;
                const mean = (sum + line[end * 3 + c] * r.share - line[l.first * 3 + c] * l.share) * short_scale;
                out[(i * out_step + j * out_across) * 3 + c] = @intFromFloat(std.math.clamp(roundHalfEven(mean), 0, 255));
            }
        }
    }
    return out;
}

test "roundHalfEven: a half goes to the even neighbour" {
    for ([_]f64{ 0.5, 1.5, 2.5, 756.525, 7.49 }, [_]f64{ 0, 2, 2, 757, 7 }) |x, want| try std.testing.expectEqual(want, roundHalfEven(x));
}
