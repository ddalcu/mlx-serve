const std = @import("std");
const testing = std.testing;

/// A projection depends only on this layer's complete tuple of table rows.
/// Keep a full tile of 128, then restore the row order before the gate reads x.
pub const EngramRows = struct {
    take: [128]i32 = @splat(0),
    restore: [256]i32 = undefined,

    pub fn compact(ids: []const u32, stride: usize, cols: usize) ?EngramRows {
        var seen: [512]u16 = @splat(0);
        var rows: EngramRows = .{};
        var n: usize = 0;
        for (&rows.restore, 0..) |*at, i| {
            const key = ids[i * stride ..][0..cols];
            var slot = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key)) & (seen.len - 1);
            while (seen[slot] != 0) : (slot = (slot + 1) & (seen.len - 1)) {
                const first: usize = @intCast(rows.take[seen[slot] - 1]);
                if (std.mem.eql(u32, key, ids[first * stride ..][0..cols])) break;
            }
            if (seen[slot] == 0) {
                if (n == rows.take.len) return null;
                rows.take[n] = @intCast(i);
                n += 1;
                seen[slot] = @intCast(n);
            }
            at.* = seen[slot] - 1;
        }
        return rows;
    }
};

test "dsv41 prefill Engram: project once per distinct row tuple, gate in token order" {
    var ids: [256 * 4]u32 = undefined;
    for (0..256) |i| {
        ids[i * 4 ..][0..4].* = .{ 7, @intCast(i % 128), 11, @intCast(i) };
    }
    const rows = EngramRows.compact(&ids, 4, 3).?;
    for (rows.restore, 0..) |k, i| try testing.expectEqual(@as(i32, @intCast(i % 128)), rows.take[@intCast(k)]);
    ids[255 * 4 + 2] = 12;
    try testing.expect(EngramRows.compact(&ids, 4, 3) == null);

    @memset(&ids, 0);
    const repeated = EngramRows.compact(&ids, 4, 3).?;
    try testing.expect(std.mem.allEqual(i32, &repeated.restore, 0));
    try testing.expect(std.mem.allEqual(i32, &repeated.take, 0));
}
