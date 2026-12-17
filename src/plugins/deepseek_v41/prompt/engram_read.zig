//! File access for the first prompt grid's sorted Engram rows.
const std = @import("std");
const builtin = @import("builtin");

/// How a tensor pair's first grid read a table: `layer` whole on one thread through the descriptor, `mmap` through the
/// table's kept mapping (`Table.first_mapping`); `off`: span by span by deadline.
pub const Method = enum { off, layer, mmap };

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
};
