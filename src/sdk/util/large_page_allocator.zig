//! Scoped allocator for bulk transient owners (tokenizer JSON parse / tables,
//! SSD-tier safetensors staging buffers) that backs allocations `>= LARGE_THRESHOLD`
//! with `std.heap.page_allocator` (`mmap`/`munmap`) while forwarding smaller ones
//! to `std.heap.c_allocator`.
//!
//! On macOS, `libmalloc` keeps freed `Malloc Large` regions as dirty pages in
//! `Malloc Large (empty)` (even across `malloc_zone_pressure_relief`). Routing
//! only these known bulk owners through `page_allocator` returns their pages to
//! the OS on `free` without putting hot per-step decode buffers behind `mmap`,
//! and falls back to `fallback` in Debug/tests so leak checking stays intact.

const std = @import("std");
const builtin = @import("builtin");

pub const LARGE_THRESHOLD: usize = 256 * 1024;

/// Returns a stateless macOS Release allocator that maps allocations `>= LARGE_THRESHOLD`
/// directly via `std.heap.page_allocator` and smaller ones via `std.heap.c_allocator`.
/// In Debug builds, unit tests, and non-macOS targets, returns `fallback` unchanged so
/// `DebugAllocator` / `testing.allocator` observe every allocation.
pub fn scoped(fallback: std.mem.Allocator) std.mem.Allocator {
    if (comptime builtin.os.tag != .macos or builtin.mode == .debug or builtin.is_test) {
        return fallback;
    }
    return .{
        .ptr = undefined,
        .vtable = &stateless_vtable,
    };
}

fn isLarge(len: usize, alignment: std.mem.Alignment) bool {
    return len >= LARGE_THRESHOLD and alignment.toByteUnits() <= std.heap.page_size_min;
}

const stateless_vtable: std.mem.Allocator.VTable = .{
    .alloc = statelessAlloc,
    .resize = statelessResize,
    .remap = statelessRemap,
    .free = statelessFree,
};

fn statelessAlloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
    if (isLarge(len, alignment)) return std.heap.page_allocator.rawAlloc(len, alignment, ret_addr);
    return std.heap.c_allocator.rawAlloc(len, alignment, ret_addr);
}

fn statelessResize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
    const was_large = isLarge(memory.len, alignment);
    const now_large = isLarge(new_len, alignment);
    if (was_large != now_large) return false;
    if (was_large) return std.heap.page_allocator.rawResize(memory, alignment, new_len, ret_addr);
    return std.heap.c_allocator.rawResize(memory, alignment, new_len, ret_addr);
}

fn statelessRemap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
    const was_large = isLarge(memory.len, alignment);
    const now_large = isLarge(new_len, alignment);
    if (was_large != now_large) return null;
    if (was_large) return std.heap.page_allocator.rawRemap(memory, alignment, new_len, ret_addr);
    return std.heap.c_allocator.rawRemap(memory, alignment, new_len, ret_addr);
}

fn statelessFree(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
    if (isLarge(memory.len, alignment)) {
        std.heap.page_allocator.rawFree(memory, alignment, ret_addr);
    } else {
        std.heap.c_allocator.rawFree(memory, alignment, ret_addr);
    }
}

/// Parameterized instance for unit tests (always active, independent of OS/build mode).
const TestRouter = struct {
    backing: std.mem.Allocator,
    large: std.mem.Allocator,

    fn allocator(self: *TestRouter) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *TestRouter = @ptrCast(@alignCast(ctx));
        if (isLarge(len, alignment)) return self.large.rawAlloc(len, alignment, ret_addr);
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *TestRouter = @ptrCast(@alignCast(ctx));
        const was_large = isLarge(memory.len, alignment);
        const now_large = isLarge(new_len, alignment);
        if (was_large != now_large) return false;
        if (was_large) return self.large.rawResize(memory, alignment, new_len, ret_addr);
        return self.backing.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *TestRouter = @ptrCast(@alignCast(ctx));
        const was_large = isLarge(memory.len, alignment);
        const now_large = isLarge(new_len, alignment);
        if (was_large != now_large) return null;
        if (was_large) return self.large.rawRemap(memory, alignment, new_len, ret_addr);
        return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *TestRouter = @ptrCast(@alignCast(ctx));
        if (isLarge(memory.len, alignment)) {
            self.large.rawFree(memory, alignment, ret_addr);
        } else {
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    }
};

const testing = std.testing;

test "LargePageAllocator: scoped preserves testing.allocator and router splits at LARGE_THRESHOLD" {
    // In tests, scoped() returns the caller's allocator so leak checking stays active.
    const passthrough = scoped(testing.allocator);
    try testing.expectEqual(testing.allocator.vtable, passthrough.vtable);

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
    var router: TestRouter = .{
        .backing = small_counter.asAllocator(),
        .large = large_counter.asAllocator(),
    };
    const a = router.allocator();

    const sm = try a.alloc(u8, 1024);
    try testing.expectEqual(@as(usize, 1), small_counter.allocs);
    try testing.expectEqual(@as(usize, 0), large_counter.allocs);
    a.free(sm);
    try testing.expectEqual(@as(usize, 1), small_counter.frees);

    const lg = try a.alloc(u8, LARGE_THRESHOLD);
    try testing.expectEqual(@as(usize, 1), large_counter.allocs);
    a.free(lg);
    try testing.expectEqual(@as(usize, 1), large_counter.frees);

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

test "LargePageAllocator: release vtable handles small, large, and cross-threshold resize" {
    const a: std.mem.Allocator = .{
        .ptr = undefined,
        .vtable = &stateless_vtable,
    };

    const sm = try a.alloc(u8, 1024);
    @memset(sm, 0x11);
    try testing.expectEqual(@as(u8, 0x11), sm[1023]);
    a.free(sm);

    const lg = try a.alloc(u8, LARGE_THRESHOLD);
    @memset(lg, 0x22);
    try testing.expectEqual(@as(u8, 0x22), lg[LARGE_THRESHOLD - 1]);
    a.free(lg);

    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(a);
    try list.appendNTimes(a, 0x33, 4096);
    try list.ensureTotalCapacity(a, LARGE_THRESHOLD + 4096);
    try testing.expectEqual(@as(u8, 0x33), list.items[0]);
    try testing.expectEqual(@as(u8, 0x33), list.items[4095]);
    list.shrinkAndFree(a, 1024);
    try testing.expectEqual(@as(u8, 0x33), list.items[1023]);
}
