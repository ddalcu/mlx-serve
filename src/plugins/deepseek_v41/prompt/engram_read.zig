//! File access for the first prompt grid's sorted Engram rows.
const std = @import("std");
const builtin = @import("builtin");

pub const Method = enum { off, layer, mmap, willneed, pages };
pub const Options = struct {
    method: Method = .off,
    threads: usize = 32,

    pub fn parse(value: []const u8) Options {
        var fields = std.mem.splitScalar(u8, value, '/');
        const method = std.meta.stringToEnum(Method, fields.next().?) orelse return .{};
        const threads = if (fields.next()) |s| std.fmt.parseInt(usize, s, 10) catch return .{} else 32;
        if (threads == 0 or threads > 128 or fields.next() != null) return .{};
        return .{ .method = method, .threads = threads };
    }
};

pub const Mapping = struct {
    bytes: []align(std.heap.page_size_min) const u8,

    pub fn open(fd: c_int, size: usize) ?Mapping {
        if (comptime builtin.os.tag == .windows) return null;
        if (size == 0) return null;
        const ptr = std.c.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(ptr));
        _ = std.c.madvise(base, size, std.c.MADV.RANDOM);
        return .{ .bytes = base[0..size] };
    }

    pub fn close(m: Mapping) void {
        if (comptime builtin.os.tag != .windows) _ = std.c.munmap(@constCast(m.bytes.ptr), m.bytes.len);
    }

    pub fn row(m: Mapping, off: u64, len: usize) ?[]const u8 {
        if (off > m.bytes.len or len > m.bytes.len - off) return null;
        return m.bytes[@intCast(off)..][0..len];
    }

    /// Advise just the pages a sorted batch touches. Adjacent ranges share one request.
    pub fn advise(m: Mapping, ids: []const u32, base: u64, stride: u64, len: usize, rows: u64) void {
        if (comptime builtin.os.tag == .windows) return;
        const page = std.heap.pageSize();
        var lo: usize = 0;
        var hi: usize = 0;
        for (ids) |id| {
            if (id >= rows) break;
            const off = base + id * stride;
            if (m.row(off, len) == null) break;
            const start = std.mem.alignBackward(usize, @intCast(off), page);
            const end = std.mem.alignForward(usize, @intCast(off + len), page);
            if (start > hi) {
                if (hi > lo) _ = std.c.madvise(@ptrCast(@alignCast(@constCast(m.bytes.ptr + lo))), hi - lo, std.c.MADV.WILLNEED);
                lo = start;
            }
            hi = end;
        }
        if (hi > lo) _ = std.c.madvise(@ptrCast(@alignCast(@constCast(m.bytes.ptr + lo))), hi - lo, std.c.MADV.WILLNEED);
    }
};

/// Read a page only when the next sorted row also starts on it. Singletons use their ordinary pread.
pub const Page = struct {
    bytes: [16384]u8 = undefined,
    at: u64 = 0,
    valid: usize = 0,

    pub fn row(p: *Page, fd: c_int, off: u64, len: usize, next: ?u64) ?[]const u8 {
        if (comptime builtin.os.tag == .windows) return null;
        const size = std.heap.pageSize();
        const at = off / size * size;
        const pos: usize = @intCast(off - at);
        if (size > p.bytes.len or len > size - pos) return null;
        if (at != p.at or p.valid < pos + len) {
            if (next == null or next.? / size != at / size) return null;
            const got = std.c.pread(fd, &p.bytes, size, @intCast(at));
            p.at = at;
            p.valid = @intCast(@max(0, got));
            if (p.valid < pos + len) return null;
        }
        return p.bytes[pos..][0..len];
    }
};

test "dsv41 EG2 bounds worker counts and selects only a named read method" {
    try std.testing.expectEqual(Options{ .method = .mmap, .threads = 8 }, Options.parse("mmap/8"));
    try std.testing.expectEqual(Options{ .method = .layer, .threads = 32 }, Options.parse("layer"));
    for ([_][]const u8{ "", "0", "bogus", "mmap/0", "pages/129", "willneed/8/2" }) |value|
        try std.testing.expectEqual(Method.off, Options.parse(value).method);
}
