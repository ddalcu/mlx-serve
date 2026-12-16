//! Token-stream scans, sixteen sites a compare: backward searches for a key, and shared prefixes.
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

/// How many leading tokens `a` and `b` share, sixteen a compare.
pub fn commonPrefixLen(comptime T: type, a: []const T, b: []const T) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: @Vector(lanes, T) = a[i..][0..lanes].*;
        const vb: @Vector(lanes, T) = b[i..][0..lanes].*;
        const ne: u16 = @bitCast(va != vb);
        if (ne != 0) return i + @ctz(ne);
    }
    while (i < n and a[i] == b[i]) i += 1;
    return i;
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

test "commonPrefixLen: the first differing index, across lane boundaries, the scalar tail and unequal lengths" {
    // Bar: the index a scalar walk stops at, for every split point and length.
    var a: [70]u32 = undefined;
    var b: [70]u32 = undefined;
    for (&a, 0..) |*t, i| t.* = @intCast(i * 7 + 1);
    for (0..a.len + 1) |la| for ([_]usize{ 0, 1, 15, 16, 17, 33, 69, 70 }) |lb| for (0..a.len + 1) |diff| {
        b = a;
        if (diff < b.len) b[diff] +%= 1;
        const x = a[0..la];
        const y = b[0..lb];
        var want: usize = 0;
        while (want < @min(x.len, y.len) and x[want] == y[want]) want += 1;
        try std.testing.expectEqual(want, commonPrefixLen(u32, x, y));
    };
}
