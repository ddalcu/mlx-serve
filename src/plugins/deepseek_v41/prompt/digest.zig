//! `MLX_SERVE_DIAG=dsv41-digest`: hashes of what a prompt chunk leaves behind, one info line each, on every rank that
//! arms it. Two runs of one prompt that should give the same words (two chunk widths, a lever off and on) are compared
//! line by line: the first line that differs names the layer and the rows where they part.
//!
//! A chunk's end leaves, a layer: its window ring (the window projection of the last rows), and where the layer has
//! them its compressed rows and index keys. Those are hashed in blocks of `block_rows` rows counted from the prompt's
//! first, so a block's line does not depend on where the chunks were cut. The stream is hashed a span, by the rank
//! that holds the span's rows: under the sequence split a rank holds its own rows only, so compare these lines with
//! the rank removed. Nothing is evaluated that the chunk had not issued already. Std only.

const std = @import("std");

/// Rows in a block of a layer's compressed rows or index keys.
pub const block_rows: usize = 4096;

pub const Kind = enum { ring, comp, keys, stream, logits };

/// One line: `kind` at `layer` over rows [a, b) (a ring: the chunk's end in `b`; the logits: the prompt's), the hash
/// of the bytes, and for a span's stream the hash of its mix in `more`.
pub const Entry = struct {
    kind: Kind,
    layer: usize = 0,
    a: usize = 0,
    b: usize,
    hash: u64,
    more: u64 = 0,

    pub fn format(e: Entry, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (e.kind) {
            .ring => try w.print("ring layer={d:0>2} end={d} {x:0>16}", .{ e.layer, e.b, e.hash }),
            .comp, .keys => try w.print("{s} layer={d:0>2} rows={d}..{d} {x:0>16}", .{ @tagName(e.kind), e.layer, e.a, e.b, e.hash }),
            .stream => try w.print("stream layer={d:0>2} rows={d}..{d} x={x:0>16} mix={x:0>16}", .{ e.layer, e.a, e.b, e.hash, e.more }),
            .logits => try w.print("logits end={d} {x:0>16}", .{ e.b, e.hash }),
        }
    }
};

pub fn hash(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, bytes);
}

/// The blocks a chunk names of a cache it grew from `before` to `after` rows: every block it added a row to, from the
/// block's first row to its last or the cache's.
pub const Blocks = struct {
    after: usize,
    at: usize,

    pub fn init(before: usize, after: usize) Blocks {
        return .{ .after = after, .at = if (after > before) before / block_rows * block_rows else after };
    }

    pub fn next(it: *Blocks) ?[2]usize {
        if (it.at >= it.after) return null;
        const a = it.at;
        it.at += block_rows;
        return .{ a, @min(it.at, it.after) };
    }
};

/// The whole blocks `cuts` name, in order, for a cache that grows to each cut in turn.
fn wholeBlocks(gpa: std.mem.Allocator, cuts: []const usize) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(gpa);
    var before: usize = 0;
    for (cuts) |after| {
        var it = Blocks.init(before, after);
        while (it.next()) |r| if (r[1] - r[0] == block_rows and (out.items.len == 0 or out.items[out.items.len - 1] != r[0])) try out.append(gpa, r[0]);
        before = after;
    }
    return out.toOwnedSlice(gpa);
}

test "dsv41 digest: chunks of any width name the same whole blocks, and a cut inside a block names it again whole" {
    const gpa = std.testing.allocator;
    const wide = try wholeBlocks(gpa, &.{ 16384, 32768, 49152, 54510 });
    defer gpa.free(wide);
    const narrow = try wholeBlocks(gpa, &.{ 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 36864, 40960, 45056, 49152, 53248, 54510 });
    defer gpa.free(narrow);
    const ragged = try wholeBlocks(gpa, &.{ 4736, 9566, 27254, 54510 });
    defer gpa.free(ragged);
    try std.testing.expectEqual(13, wide.len);
    try std.testing.expectEqualSlices(usize, wide, narrow);
    try std.testing.expectEqualSlices(usize, wide, ragged);
    // The last, short block is named once, from its first row to the cache's end.
    var it = Blocks.init(49152, 54510);
    try std.testing.expectEqual([2]usize{ 49152, 53248 }, it.next().?);
    try std.testing.expectEqual([2]usize{ 53248, 54510 }, it.next().?);
    try std.testing.expectEqual(null, it.next());
    // A chunk that adds no row names none.
    var none = Blocks.init(8192, 8192);
    try std.testing.expectEqual(null, none.next());
}

test "dsv41 digest: a line carries its kind, layer and rows before its hash" {
    var buf: [96]u8 = undefined;
    try std.testing.expectEqualStrings("ring layer=02 end=32768 00000000000000ff", try std.fmt.bufPrint(&buf, "{f}", .{Entry{ .kind = .ring, .layer = 2, .b = 32768, .hash = 255 }}));
    try std.testing.expectEqualStrings("comp layer=14 rows=4096..8192 0000000000000001", try std.fmt.bufPrint(&buf, "{f}", .{Entry{ .kind = .comp, .layer = 14, .a = 4096, .b = 8192, .hash = 1 }}));
    try std.testing.expectEqualStrings("stream layer=20 rows=256..512 x=0000000000000002 mix=0000000000000003", try std.fmt.bufPrint(&buf, "{f}", .{Entry{ .kind = .stream, .layer = 20, .a = 256, .b = 512, .hash = 2, .more = 3 }}));
    try std.testing.expectEqualStrings("logits end=44118 0000000000000004", try std.fmt.bufPrint(&buf, "{f}", .{Entry{ .kind = .logits, .b = 44118, .hash = 4 }}));
    try std.testing.expect(hash("a") != hash("b"));
}
