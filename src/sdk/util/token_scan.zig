//! Backward searches of a token stream for a key, sixteen sites a compare.
const std = @import("std");

const lanes = 16;
const Lanes = @Vector(lanes, u32);

/// The latest `i < hi` where `hay[i..][0..key.len]` is `key` (`hi + key.len <= hay.len`, `key.len > 0`).
pub fn lastSite(hay: []const u32, hi: usize, key: []const u32) ?usize {
    var end = hi;
    while (lastLead(hay, end, key)) |i| : (end = i) {
        if (std.mem.eql(u32, hay[i + 2 ..][0..key.len -| 2], key[@min(2, key.len)..])) return i;
    }
    return null;
}

/// The latest `i < hi` where `hay[i..]` starts with `key`'s first two tokens (its one, when that is all it has):
/// on text one lead token matches every few dozen sites, two all but never.
fn lastLead(hay: []const u32, hi: usize, key: []const u32) ?usize {
    const a = key[0];
    const two = key.len > 1;
    const b = if (two) key[1] else 0;
    var end = hi;
    while (end >= lanes) {
        const base = end - lanes;
        const v0: Lanes = hay[base..][0..lanes].*;
        var m: u16 = @bitCast(v0 == @as(Lanes, @splat(a)));
        if (two) {
            const v1: Lanes = hay[base + 1 ..][0..lanes].*;
            m &= @bitCast(v1 == @as(Lanes, @splat(b)));
        }
        if (m != 0) return base + (lanes - 1 - @clz(m));
        end = base;
    }
    while (end > 0) {
        end -= 1;
        if (hay[end] == a and (!two or hay[end + 1] == b)) return end;
    }
    return null;
}

test "lastSite: the latest site below the bound, across lane boundaries and the scalar tail" {
    var hay: [70]u32 = undefined;
    for (&hay, 0..) |*t, i| t.* = @intCast(i % 7);
    // [3,4,5] starts at 3, 10, ..., 66: the latest below each bound.
    try std.testing.expectEqual(@as(?usize, 59), lastSite(&hay, 66, &.{ 3, 4, 5 }));
    try std.testing.expectEqual(@as(?usize, 3), lastSite(&hay, 10, &.{ 3, 4, 5 }));
    try std.testing.expectEqual(@as(?usize, null), lastSite(&hay, 3, &.{ 3, 4, 5 }));
    // one-token and two-token keys; a key whose lead pair occurs but whose third token never follows it
    try std.testing.expectEqual(@as(?usize, 62), lastSite(&hay, 69, &.{6}));
    try std.testing.expectEqual(@as(?usize, 63), lastSite(&hay, 68, &.{ 0, 1 }));
    try std.testing.expectEqual(@as(?usize, null), lastSite(&hay, 67, &.{ 0, 1, 9 }));
}
