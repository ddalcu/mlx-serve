//! MLX's allocation size: the bytes MLX's Metal allocator counts in active memory for one buffer of `n` bytes, at the
//! MLX pin (`lib/mlx-src/mlx/backend/metal/allocator.cpp`, `MetalAllocator::malloc`). Every byte count the price or a
//! plugin's Bill gives for one buffer goes through `mlxAllocBytes`; no other code rounds.

const std = @import("std");

/// `vm_page_size` on Apple silicon: the unit MLX rounds a buffer past one page up to.
pub const page_bytes: u64 = 16 * 1024;

/// The length MLX's Metal allocator gives a fresh buffer of `n` bytes, which is what `active_memory` counts for it: none
/// for an empty array, `n` up to one page (a heap buffer below 256 B, a device buffer of its own length above), and `n`
/// rounded up to whole pages past one page. A buffer MLX reuses from its cache may be longer (up to two pages, or twice
/// a small size); a caller that reads active memory against this clears the cache first.
pub fn mlxAllocBytes(n: u64) u64 {
    if (n <= page_bytes) return n;
    return ((n - 1) / page_bytes + 1) *| page_bytes;
}

test "mlxAllocBytes: nothing for an empty array, a buffer's own length up to a page, whole pages past one" {
    try std.testing.expectEqual(@as(u64, 0), mlxAllocBytes(0));
    try std.testing.expectEqual(@as(u64, 1), mlxAllocBytes(1));
    try std.testing.expectEqual(@as(u64, 255), mlxAllocBytes(255));
    try std.testing.expectEqual(@as(u64, 9_000), mlxAllocBytes(9_000));
    try std.testing.expectEqual(page_bytes, mlxAllocBytes(page_bytes));
    try std.testing.expectEqual(2 * page_bytes, mlxAllocBytes(page_bytes + 1));
    try std.testing.expectEqual(3 * page_bytes, mlxAllocBytes(36_864));
    try std.testing.expectEqual(@as(u64, 1 << 30), mlxAllocBytes(1 << 30));
    try std.testing.expectEqual((std.math.maxInt(u64) / page_bytes) * page_bytes, mlxAllocBytes((std.math.maxInt(u64) / page_bytes) * page_bytes - 1));
    // Past the last whole page it saturates, as the price's sums do.
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)), mlxAllocBytes(std.math.maxInt(u64)));
}

test "mlxAllocBytes follows MLX's Metal allocator at the pin: empty buffers, page rounding, the small heap, what active memory adds" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const root = "lib/mlx-src/mlx/backend/metal/";
    const cpp = std.Io.Dir.cwd().readFileAlloc(io, root ++ "allocator.cpp", a, .limited(1 << 20)) catch |e| switch (e) {
        // The kit built outside this repo carries no MLX source; the repo's own run pins it.
        error.FileNotFound => {
            std.debug.print("mlxAllocBytes: no MLX source under lib/mlx-src here; the pin is checked in the repo\n", .{});
            return error.SkipZigTest;
        },
        else => return e,
    };
    defer a.free(cpp);
    const h = try std.Io.Dir.cwd().readFileAlloc(io, root ++ "allocator.h", a, .limited(1 << 20));
    defer a.free(h);
    const malloc_at = std.mem.indexOf(u8, cpp, "Buffer MetalAllocator::malloc(size_t size) {") orelse return error.MallocMoved;
    const body = cpp[malloc_at..];
    const end = std.mem.indexOf(u8, body, "\n}\n") orelse return error.MallocMoved;
    const malloc = body[0..end];
    // In order: no buffer for 0 bytes, the page rounding, the heap below `small_size_`, then the buffer's length added.
    const rule = [_][]const u8{
        "if (size == 0) {\n    return Buffer{nullptr};",
        "if (size > vm_page_size) {\n    size = vm_page_size * ((size + vm_page_size - 1) / vm_page_size);",
        "if (size < small_size_ && heap_) {\n      buf = heap_->newBuffer(size, resource_options);",
        "buf = device_->newBuffer(size, resource_options);",
        "active_memory_ += buf->length();",
    };
    var at: usize = 0;
    for (rule) |line| {
        const i = std.mem.indexOfPos(u8, malloc, at, line) orelse {
            std.debug.print("mlxAllocBytes: MLX's malloc no longer has, in this order: {s}\n", .{line});
            return error.MlxAllocatorRuleChanged;
        };
        at = i + line.len;
    }
    // The heap only takes buffers below one page, so its buffers are their own length.
    if (std.mem.indexOf(u8, h, "static constexpr int small_size_ = 256;") == null) return error.MlxAllocatorRuleChanged;
    try std.testing.expect(256 < page_bytes);
    // `vm_page_size` here is the page the function rounds to.
    if (@import("builtin").os.tag == .macos and @import("builtin").cpu.arch == .aarch64)
        try std.testing.expectEqual(page_bytes, @as(u64, std.heap.pageSize()));
}
