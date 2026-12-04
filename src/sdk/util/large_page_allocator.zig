//! Allocator wrapper that backs large allocations (`>= LARGE_THRESHOLD`) with
//! `std.heap.page_allocator` (`mmap`/`munmap`) while forwarding smaller ones
//! to the underlying allocator.
//!
//! On macOS, `libmalloc` caches freed `Malloc Large` regions as dirty pages in
//! `Malloc Large (empty)` (even across `malloc_zone_pressure_relief`), so bulk
//! temporary buffers (tokenizer JSON DOMs, SSD-tier safetensors staging buffers,
//! unloaded tokenizer hash maps) stay charged to `phys_footprint` until exit.
//! Routing large allocations through `page_allocator` returns them to the OS
//! immediately on `free`.

const std = @import("std");
const builtin = @import("builtin");

pub const LARGE_THRESHOLD: usize = 256 * 1024;

pub const LargePageAllocator = struct {
    backing: std.mem.Allocator,
    large: std.mem.Allocator = std.heap.page_allocator,

    pub fn init(backing: std.mem.Allocator) LargePageAllocator {
        return .{ .backing = backing };
    }

    pub fn allocator(self: *LargePageAllocator) std.mem.Allocator {
        if (comptime builtin.os.tag != .macos) return self.backing;
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    /// Always-active allocator for unit tests (independent of OS).
    fn testAllocator(self: *LargePageAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    fn isLarge(len: usize, alignment: std.mem.Alignment) bool {
        return len >= LARGE_THRESHOLD and alignment.toByteUnits() <= std.heap.page_size_min;
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *LargePageAllocator = @ptrCast(@alignCast(ctx));
        if (isLarge(len, alignment)) return self.large.rawAlloc(len, alignment, ret_addr);
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *LargePageAllocator = @ptrCast(@alignCast(ctx));
        const was_large = isLarge(memory.len, alignment);
        const now_large = isLarge(new_len, alignment);
        if (was_large != now_large) return false;
        if (was_large) return self.large.rawResize(memory, alignment, new_len, ret_addr);
        return self.backing.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *LargePageAllocator = @ptrCast(@alignCast(ctx));
        const was_large = isLarge(memory.len, alignment);
        const now_large = isLarge(new_len, alignment);
        if (was_large != now_large) return null;
        if (was_large) return self.large.rawRemap(memory, alignment, new_len, ret_addr);
        return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *LargePageAllocator = @ptrCast(@alignCast(ctx));
        if (isLarge(memory.len, alignment)) {
            self.large.rawFree(memory, alignment, ret_addr);
        } else {
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    }
};

const testing = std.testing;

test "LargePageAllocator routes large allocations to page_allocator and small to backing" {
    const Counting = struct {
        allocs: usize = 0,
        frees: usize = 0,
        inner: std.mem.Allocator,

        fn asAllocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{
                .alloc = cAlloc,
                .resize = cResize,
                .remap = cRemap,
                .free = cFree,
            } };
        }
        fn cAlloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.allocs += 1;
            return s.inner.rawAlloc(len, alignment, ra);
        }
        fn cResize(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return s.inner.rawResize(mem, alignment, new_len, ra);
        }
        fn cRemap(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return s.inner.rawRemap(mem, alignment, new_len, ra);
        }
        fn cFree(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ra: usize) void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.frees += 1;
            s.inner.rawFree(mem, alignment, ra);
        }
    };

    var small_counter: Counting = .{ .inner = testing.allocator };
    var large_counter: Counting = .{ .inner = testing.allocator };
    var lpa: LargePageAllocator = .{
        .backing = small_counter.asAllocator(),
        .large = large_counter.asAllocator(),
    };
    const a = lpa.testAllocator();

    // Small stays on backing.
    const sm = try a.alloc(u8, 1024);
    try testing.expectEqual(@as(usize, 1), small_counter.allocs);
    try testing.expectEqual(@as(usize, 0), large_counter.allocs);
    a.free(sm);
    try testing.expectEqual(@as(usize, 1), small_counter.frees);

    // Large goes to page_allocator.
    const lg = try a.alloc(u8, LARGE_THRESHOLD);
    try testing.expectEqual(@as(usize, 1), large_counter.allocs);
    a.free(lg);
    try testing.expectEqual(@as(usize, 1), large_counter.frees);

    // Growing across the threshold moves cleanly from backing to large; shrinking moves back.
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(a);
    try list.appendNTimes(a, 0xab, 4096);
    try testing.expectEqual(@as(usize, 2), small_counter.allocs);
    try list.ensureTotalCapacity(a, LARGE_THRESHOLD + 4096);
    try testing.expectEqual(@as(usize, 2), large_counter.allocs);
    try testing.expectEqual(@as(u8, 0xab), list.items[0]);
    try testing.expectEqual(@as(u8, 0xab), list.items[4095]);
    list.shrinkAndFree(a, 1024);
    try testing.expectEqual(@as(u8, 0xab), list.items[1023]);
}
