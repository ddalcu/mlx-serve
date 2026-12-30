//! Order the router's flat (token, expert) pairs for an MLX pack's SSD fetches.
const std = @import("std");

pub const Plan = struct {
    /// Each index is a pair's original position in the router output.
    calls: []const []const u32,
    /// Position of each original pair in the concatenated call results.
    inverse: []const u32,
};

pub fn plan(arena: std.mem.Allocator, ids: []const u32, experts: usize, max_experts: usize, max_pairs: usize) !Plan {
    const unassigned = std.math.maxInt(u32);
    const group_of = try arena.alloc(u32, experts);
    @memset(group_of, unassigned);
    var distinct: usize = 0;
    for (ids) |id| {
        if (id >= experts) return error.StreamedExpertId;
        if (group_of[id] != unassigned) continue;
        group_of[id] = @intCast(distinct / max_experts);
        distinct += 1;
    }
    const groups = std.math.divCeil(usize, distinct, max_experts) catch unreachable;
    const order = try arena.alloc(u32, ids.len);
    const inverse = try arena.alloc(u32, ids.len);
    var calls: std.ArrayList([]const u32) = .empty;
    var at: usize = 0;
    for (0..groups) |g| {
        const start = at;
        for (ids, 0..) |id, i| {
            if (group_of[id] != g) continue;
            order[at] = @intCast(i);
            inverse[i] = @intCast(at);
            at += 1;
        }
        var batches = std.mem.window(u32, order[start..at], max_pairs, max_pairs);
        while (batches.next()) |pairs| try calls.append(arena, pairs);
    }
    return .{ .calls = calls.items, .inverse = inverse };
}

test "8192 SSD worker rows with six routes stay within both fetch limits and restore every pair" {
    try checkWorkerRows(8192);
    try checkWorkerRows(8790);
}

fn checkWorkerRows(rows: usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = try a.alloc(u32, rows * 6);
    // Six different routes a token, biased towards the first expert group.
    for (ids, 0..) |*id, i| {
        const token = i / 6;
        id.* = @intCast(if (token % 8 == 0) (token / 8 * 6 + i % 6) % 384 else i % 6);
    }
    const p = try plan(a, ids, 384, 48, 16384);
    var at: usize = 0;
    for (p.calls) |call| {
        try std.testing.expect(call.len > 0 and call.len <= 16384);
        var seen: std.StaticBitSet(384) = .empty;
        for (call) |i| {
            seen.set(ids[i]);
            try std.testing.expectEqual(at, p.inverse[i]);
            at += 1;
        }
        try std.testing.expect(seen.count() <= 48);
    }
    try std.testing.expectEqual(ids.len, at);
}

test "SSD calls keep first-seen expert groups, exact pair boundaries and the trailing pairs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try plan(a, &.{ 2, 0, 1, 2, 0, 1, 3 }, 4, 2, 3);
    try std.testing.expectEqual(@as(usize, 3), p.calls.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 3 }, p.calls[0]);
    try std.testing.expectEqualSlices(u32, &.{4}, p.calls[1]);
    try std.testing.expectEqualSlices(u32, &.{ 2, 5, 6 }, p.calls[2]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 4, 2, 3, 5, 6 }, p.inverse);
}
