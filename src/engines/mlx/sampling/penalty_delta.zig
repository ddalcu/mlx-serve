//! CPU-side scatter inputs for newly counted token penalties.

const std = @import("std");

const Row = struct { id: i32, count: f32, subtract: f32 };
pub const Updates = std.MultiArrayList(Row);
pub const inline_bytes = 32 * @sizeOf(Row);
pub const alignment = @alignOf(Row);

pub fn collect(
    allocator: std.mem.Allocator,
    fresh: []const u32,
    counts: []f32,
    subtract: []f32,
    presence: f32,
    frequency: f32,
) std.mem.Allocator.Error!Updates {
    var updates: Updates = .empty;
    try updates.setCapacity(allocator, fresh.len);
    updates.len = fresh.len;
    const ids = updates.items(.id);
    var n: usize = 0;
    for (fresh) |id| if (id < counts.len) {
        counts[id] += 1;
        subtract[id] = presence + frequency * counts[id];
        ids[n] = @intCast(id);
        n += 1;
    };
    updates.len = n;
    // Repeated ids must scatter their final value, regardless of write order on the device.
    for (updates.items(.id), updates.items(.count), updates.items(.subtract)) |id, *c, *v| {
        c.* = counts[@intCast(id)];
        v.* = subtract[@intCast(id)];
    }
    return updates;
}

test "penalty deltas fit inline at 32 tokens and scatter final values for repeats" {
    const t = std.testing;
    var backing: [inline_bytes]u8 align(alignment) = undefined;
    var scratch: std.heap.BufferFirstAllocator = .init(&backing, t.failing_allocator);
    const a = scratch.allocator();
    var counts = [_]f32{ 2, 0, 0 };
    var subtract = [_]f32{ 0, 0, 0 };
    var fresh: [32]u32 = @splat(9);
    fresh[0..4].* = .{ 0, 1, 9, 0 };
    var updates = try collect(a, &fresh, &counts, &subtract, 0.25, 0.5);
    defer updates.deinit(a);
    try t.expectEqualSlices(i32, &.{ 0, 1, 0 }, updates.items(.id));
    try t.expectEqualSlices(f32, &.{ 4, 1, 4 }, updates.items(.count));
    try t.expectEqualSlices(f32, &.{ 2.25, 0.75, 2.25 }, updates.items(.subtract));
}

test "a large penalty delta uses one fallback allocation and frees the buffer" {
    const t = std.testing;
    var heap = t.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
    var backing: [inline_bytes]u8 align(alignment) = undefined;
    var scratch: std.heap.BufferFirstAllocator = .init(&backing, heap.allocator());
    const a = scratch.allocator();
    var counts = [_]f32{0};
    var subtract = [_]f32{0};
    const fresh: [65]u32 = @splat(0);
    var updates = try collect(a, &fresh, &counts, &subtract, 1, 0.5);
    defer updates.deinit(a);
    try t.expectEqual(@as(usize, 1), heap.allocations);
    try t.expectEqual(@as(usize, fresh.len), updates.len);
    try t.expectError(error.OutOfMemory, collect(a, &fresh, &counts, &subtract, 1, 0.5));
    try t.expectEqual(@as(f32, 65), counts[0]);
    try t.expectEqual(@as(f32, 33.5), subtract[0]);
    for (updates.items(.id), updates.items(.count), updates.items(.subtract)) |id, count, value| {
        try t.expectEqual(@as(i32, 0), id);
        try t.expectEqual(@as(f32, 65), count);
        try t.expectEqual(@as(f32, 33.5), value);
    }
}
