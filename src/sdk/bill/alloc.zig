//! MLX's allocation size: the bytes MLX's Metal allocator counts in active memory for one buffer of `n` bytes, at the
//! MLX pin (`lib/mlx-src/mlx/backend/metal/allocator.cpp`, `MetalAllocator::malloc`). Every byte count the price or a
//! plugin's Bill gives for one buffer goes through `mlxAllocBytes`; no other code rounds. A layer's own K and V buffers
//! at a capacity are `kvLayerBytes`, from the layout's geometry and the KV store.

const std = @import("std");
const DType = @import("../../abi/plugin.zig").DType;

/// The bytes of one element of the activation dtype `d` (amendment A4): 4 for f32, 2 for f16 and bf16 (and unset).
pub fn actBytes(d: DType) u8 {
    return if (d == .f32) 4 else 2;
}

/// `vm_page_size` on Apple silicon: the unit MLX rounds a buffer past one page up to.
pub const page_bytes: u64 = 16 * 1024;

/// The length MLX's Metal allocator gives a fresh buffer of `n` bytes, which is what `active_memory` counts for it: none
/// for an empty array, `n` up to one page (a heap buffer below 256 B, a device buffer of its own length above), and `n`
/// rounded up to whole pages past one page. A buffer MLX reuses from its cache may be longer (up to two pages, or twice
/// a small size); a caller that reads active memory against this clears the cache first.
pub fn mlxAllocBytes(n: u64) u64 {
    return mlxAllocBytesOn(backend(), n);
}

/// The allocator whose fresh-allocation rule prices a buffer: Metal on Apple builds; CUDA where the engine found a CUDA
/// device at start (`setBackend`), so prices and the recorder's sized bytes agree there.
pub const Backend = enum(u8) { metal, cuda };

pub const backend_shared = @import("../util/shared.zig").Shared(struct { b: Backend = .metal }, "mlx_alloc_backend", .{});

pub fn backend() Backend {
    if (comptime @import("builtin").os.tag.isDarwin()) return .metal;
    return backend_shared.get().b;
}

/// The engine names its backend once, at start, before any price is read.
pub fn setBackend(b: Backend) void {
    backend_shared.get().b = b;
}

/// The page CUDA's allocator rounds to past one page, and the size up to which it hands out small blocks
/// (`lib/mlx-src/mlx/backend/cuda/allocator.cpp`, `page_size`, `small_block_size`).
pub const cuda_page_bytes: u64 = 16384;
pub const cuda_small_block_bytes: u64 = 8;

/// PURE: the fresh-allocation length on `b`. Metal: `n` up to one page, whole pages past it. CUDA
/// (`CudaAllocator::malloc_async`): 8 B up to the small-block size, the next power of two below a page, whole pages
/// from a page on.
pub fn mlxAllocBytesOn(b: Backend, n: u64) u64 {
    switch (b) {
        .metal => {
            if (n <= page_bytes) return n;
            return ((n - 1) / page_bytes + 1) *| page_bytes;
        },
        .cuda => {
            if (n == 0) return 0;
            if (n <= cuda_small_block_bytes) return cuda_small_block_bytes;
            if (n < cuda_page_bytes) return std.math.ceilPowerOfTwoAssert(u64, n);
            return ((n + cuda_page_bytes - 1) / cuda_page_bytes) *| cuda_page_bytes;
        },
    }
}

/// What one layer's K and V buffers store (`CacheHooks.layout`'s `kv_heads`, `k_dim`, `v_dim` under
/// `BillFlags.prices_request`): `bits` 0 = dense rows of `elem_bytes` each, or 4 or 8 = the engine's affine scheme, a
/// packed buffer and a scale and a bias buffer per side, one pair every `affine_group` elements of `elem_bytes` each.
pub const KvStore = struct {
    bits: u8 = 0,
    elem_bytes: u8 = 2,

    /// The store at `Shape.kv_bits` (0 = the activation dtype, 32 = f32, 8 or 4 = affine) for a pack whose activation
    /// dtype is `act`: its elements, and an affine store's scales and biases, are that dtype's.
    pub fn atShapeBits(bits: u8, act: DType) KvStore {
        return switch (bits) {
            0, 16 => .{ .elem_bytes = actBytes(act) },
            32 => .{ .elem_bytes = 4 },
            else => .{ .bits = bits, .elem_bytes = actBytes(act) },
        };
    }

    /// The store of a layer that declares its affine scales' dtype (`LayerCache.scale_dtype`): an affine store's scales
    /// and biases at that dtype; a dense store, or `unset`, unchanged.
    pub fn withScales(s: KvStore, scale: DType) KvStore {
        if (s.bits == 0 or scale == .unset) return s;
        return .{ .bits = s.bits, .elem_bytes = actBytes(scale) };
    }
};

/// The engine's affine KV group (`KVQuantConfig.affine`).
pub const affine_group: u64 = 64;

/// The row bytes of each buffer one side (K or V) of a layer keeps, `heads` heads of width `dim`: one buffer dense;
/// packed, scales and biases affine.
fn sideRows(heads: u64, dim: u64, store: KvStore) [3]u64 {
    if (store.bits == 0) return .{ heads * dim * store.elem_bytes, 0, 0 };
    const pair = heads * ((dim + affine_group - 1) / affine_group);
    return .{ heads * dim * store.bits / 8, pair * store.elem_bytes, pair * store.elem_bytes };
}

/// The bytes one row adds to a layer's own K and V buffers: the rate `Bill.kv_per_token` sums over its layers (and
/// `Bill.fixed_slot_bytes` over its ring layers). Not rounded: a rate is not a buffer.
pub fn kvLayerRowBytes(heads: u64, k_dim: u64, v_dim: u64, store: KvStore) u64 {
    var sum: u64 = 0;
    for (sideRows(heads, k_dim, store) ++ sideRows(heads, v_dim, store)) |r| sum += r;
    return sum;
}

/// The bytes MLX allocates for a layer's own K and V buffers at `rows` rows of capacity: each buffer through
/// `mlxAllocBytes`.
pub fn kvLayerBytes(heads: u64, k_dim: u64, v_dim: u64, rows: u64, store: KvStore) u64 {
    var sum: u64 = 0;
    for (sideRows(heads, k_dim, store) ++ sideRows(heads, v_dim, store)) |r| sum +|= mlxAllocBytes(rows *| r);
    return sum;
}

test "kvLayerBytes: each of a layer's K and V buffers at MLX's allocation size, dense and affine" {
    // Dense bf16, 8 heads x 128: 2,048 B a row a side; 768 rows is 96 pages a side, already whole.
    try std.testing.expectEqual(@as(u64, 2 * 768 * 2048), kvLayerBytes(8, 128, 128, 768, .{}));
    try std.testing.expectEqual(@as(u64, 4096), kvLayerRowBytes(8, 128, 128, .{}));
    // Affine 8-bit: 1,024 B packed and 32 B each of scales and biases a row a side. At 384 rows the packed buffers are
    // whole pages and each 12,288 B scale or bias buffer is under a page, so its own length.
    try std.testing.expectEqual(@as(u64, 2 * (384 * 1024 + 2 * 12_288)), kvLayerBytes(8, 128, 128, 384, .{ .bits = 8 }));
    // At 768 rows a scale buffer is 24,576 B: two pages.
    try std.testing.expectEqual(@as(u64, 2 * (768 * 1024 + 2 * 32_768)), kvLayerBytes(8, 128, 128, 768, .{ .bits = 8 }));
    // The rate is the kit's kvBytesPerTokenAtBits on a 64-wide group.
    const dense = kvLayerRowBytes(8, 128, 128, .{});
    try std.testing.expectEqual(@import("prefill.zig").kvBytesPerTokenAtBits(dense, 8), kvLayerRowBytes(8, 128, 128, .{ .bits = 8 }));
    try std.testing.expectEqual(@import("prefill.zig").kvBytesPerTokenAtBits(dense, 4), kvLayerRowBytes(8, 128, 128, .{ .bits = 4 }));
    // MLA-shaped: keys 192 wide, values 128; f32.
    try std.testing.expectEqual(@as(u64, mlxAllocBytes(100 * 192 * 4) + mlxAllocBytes(100 * 128 * 4)), kvLayerBytes(1, 192, 128, 100, .atShapeBits(32, .bf16)));
    // An f32 pack's activation width is f32: twice a bf16 pack's rows, and f32 scales under an affine store.
    try std.testing.expectEqual(2 * kvLayerRowBytes(8, 128, 128, .atShapeBits(0, .bf16)), kvLayerRowBytes(8, 128, 128, .atShapeBits(0, .f32)));
    try std.testing.expectEqual(@as(u64, 2 * (1024 + 2 * 16 * 4)), kvLayerRowBytes(8, 128, 128, .atShapeBits(8, .f32)));
    try std.testing.expectEqual(@as(u64, 0), kvLayerBytes(8, 128, 128, 0, .{}));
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

test "loads CUDA: a price on CUDA rounds as CUDA's allocator does, so it agrees with the recorder's sized bytes" {
    const t = std.testing;
    // Small blocks, the next power of two below a page, whole pages from a page on.
    try t.expectEqual(@as(u64, 0), mlxAllocBytesOn(.cuda, 0));
    try t.expectEqual(@as(u64, 8), mlxAllocBytesOn(.cuda, 3));
    try t.expectEqual(@as(u64, 16), mlxAllocBytesOn(.cuda, 9));
    try t.expectEqual(@as(u64, 8192), mlxAllocBytesOn(.cuda, 5000));
    try t.expectEqual(@as(u64, 16384), mlxAllocBytesOn(.cuda, 16384));
    try t.expectEqual(@as(u64, 32768), mlxAllocBytesOn(.cuda, 16385));
    // Metal keeps its rule: a buffer up to a page is its own length.
    try t.expectEqual(@as(u64, 5000), mlxAllocBytesOn(.metal, 5000));
    try t.expectEqual(@as(u64, 32768), mlxAllocBytesOn(.metal, 16385));
}
