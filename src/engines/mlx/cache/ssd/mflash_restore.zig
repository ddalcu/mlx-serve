//! MFlashKV parallel direct-NVMe safetensors chunk restorer for `DiskTier`.
//!
//! Replaces sequential single-stream `mlx_load_safetensors` + per-chunk `mlx_eval` +
//! `mlx_concatenate_axis` with:
//!   1. Header-only pre-scan of all `n_chunks` files (reading only each chunk's small JSON header
//!      to validate dtypes, shapes, bounds, and crash-safe `have >= need` row counts before any
//!      bulk payload I/O or cache mutation).
//!   2. Zero-intermediate-buffer parallel `pread` across up to `configuredQueues()` worker threads
//!      reading each chunk's tensor slices directly into ONE reusable heap-backed capacity-sized
//!      staging buffer (`KVCache.nextCapacity`) per `(layer, kind)` — eliminating `raw_bufs`
//!      buffering, `mmap`/`munmap` page-fault storms, per-chunk GPU syncs, and concat copies.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const crt = @import("../../../../sdk/util/crt.zig");
const kv_quant = @import("../kv_quant.zig");
const transformer_mod = @import("../../transformer.zig");
const mflash_io = @import("mflash_io.zig");

const KVCache = transformer_mod.KVCache;

pub const RingLayers = std.bit_set.Integer(256);

pub const RingSpec = struct {
    layers: RingLayers = .empty,
    keep: u32 = 0,
    window: u32 = 0,
    start: u64 = 0,

    pub fn holds(r: RingSpec, layer: usize) bool {
        return layer < RingLayers.bit_length and r.layers.isSet(layer);
    }
};

const TensorLoc = struct {
    dtype: mlx.mlx_dtype,
    elem_bytes: usize,
    shape: [4]usize,
    /// Absolute byte offset within the chunk file where this tensor's payload begins.
    file_off: u64,
    byte_len: usize,
};

const ChunkMap = std.StringHashMapUnmanaged(TensorLoc);
const ParsedHeader = struct { parsed: std.json.Parsed(std.json.Value), map: ChunkMap };
fn parseSafetensorsDtype(name: []const u8) ?struct { dtype: mlx.mlx_dtype, elem_bytes: usize } {
    if (std.mem.eql(u8, name, "BF16")) return .{ .dtype = .bfloat16, .elem_bytes = 2 };
    if (std.mem.eql(u8, name, "F16")) return .{ .dtype = .float16, .elem_bytes = 2 };
    if (std.mem.eql(u8, name, "F32")) return .{ .dtype = .float32, .elem_bytes = 4 };
    if (std.mem.eql(u8, name, "U32")) return .{ .dtype = .uint32, .elem_bytes = 4 };
    if (std.mem.eql(u8, name, "I32")) return .{ .dtype = .int32, .elem_bytes = 4 };
    if (std.mem.eql(u8, name, "U16")) return .{ .dtype = .uint16, .elem_bytes = 2 };
    if (std.mem.eql(u8, name, "I16")) return .{ .dtype = .int16, .elem_bytes = 2 };
    if (std.mem.eql(u8, name, "U8")) return .{ .dtype = .uint8, .elem_bytes = 1 };
    if (std.mem.eql(u8, name, "I8")) return .{ .dtype = .int8, .elem_bytes = 1 };
    if (std.mem.eql(u8, name, "U64")) return .{ .dtype = .uint64, .elem_bytes = 8 };
    if (std.mem.eql(u8, name, "I64")) return .{ .dtype = .int64, .elem_bytes = 8 };
    if (std.mem.eql(u8, name, "BOOL")) return .{ .dtype = .bool_, .elem_bytes = 1 };
    return null;
}

fn preadExact(fd: c_int, ptr: [*]u8, len: usize, offset: i64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = crt.pread(fd, ptr + done, len - done, offset + @as(i64, @intCast(done)));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

/// Parse one safetensors header (`hdr_bytes`, starting at byte 8 in a file of total size `file_size`)
/// into a map of tensor name -> validated `TensorLoc`.
fn parseHeaderSlice(
    allocator: std.mem.Allocator,
    hdr_bytes: []const u8,
    file_size: u64,
) !ParsedHeader {
    const hdr_end: u64 = 8 + @as(u64, hdr_bytes.len);
    if (hdr_end > file_size) return error.DiskCacheCorruptChunk;
    const payload_len: u64 = file_size - hdr_end;

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, hdr_bytes, .{}) catch
        return error.DiskCacheCorruptChunk;
    errdefer parsed.deinit();

    if (parsed.value != .object) return error.DiskCacheCorruptChunk;
    var map: ChunkMap = .{};
    errdefer map.deinit(allocator);
    try map.ensureTotalCapacity(allocator, @intCast(parsed.value.object.count()));

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return error.DiskCacheCorruptChunk;
        const obj = kv.value_ptr.object;

        const dt_val = obj.get("dtype") orelse return error.DiskCacheCorruptChunk;
        if (dt_val != .string) return error.DiskCacheCorruptChunk;
        const dt_info = parseSafetensorsDtype(dt_val.string) orelse return error.DiskCacheCorruptChunk;

        const sh_val = obj.get("shape") orelse return error.DiskCacheCorruptChunk;
        if (sh_val != .array or sh_val.array.items.len != 4) return error.DiskCacheCorruptChunk;
        var shape: [4]usize = undefined;
        for (sh_val.array.items, 0..) |dim_v, d| {
            if (dim_v != .integer or dim_v.integer < 0) return error.DiskCacheCorruptChunk;
            shape[d] = @intCast(dim_v.integer);
        }
        if (shape[0] != 1) return error.DiskCacheCorruptChunk;

        const off_val = obj.get("data_offsets") orelse return error.DiskCacheCorruptChunk;
        if (off_val != .array or off_val.array.items.len != 2) return error.DiskCacheCorruptChunk;
        const o0_v = off_val.array.items[0];
        const o1_v = off_val.array.items[1];
        if (o0_v != .integer or o1_v != .integer or o0_v.integer < 0 or o1_v.integer < o0_v.integer) {
            return error.DiskCacheCorruptChunk;
        }
        const o0: u64 = @intCast(o0_v.integer);
        const o1: u64 = @intCast(o1_v.integer);
        if (o1 > payload_len) return error.DiskCacheCorruptChunk;

        const expected_bytes = std.math.mul(usize, shape[1], shape[2]) catch return error.DiskCacheCorruptChunk;
        const expected_elems = std.math.mul(usize, expected_bytes, shape[3]) catch return error.DiskCacheCorruptChunk;
        const expected_total = std.math.mul(usize, expected_elems, dt_info.elem_bytes) catch return error.DiskCacheCorruptChunk;
        if (o1 - o0 != expected_total) return error.DiskCacheCorruptChunk;

        try map.put(allocator, key, .{
            .dtype = dt_info.dtype,
            .elem_bytes = dt_info.elem_bytes,
            .shape = shape,
            .file_off = hdr_end + o0,
            .byte_len = expected_total,
        });
    }
    return .{ .parsed = parsed, .map = map };
}

fn readChunkHeaderFromFd(
    allocator: std.mem.Allocator,
    fd: c_int,
) !ParsedHeader {
    const sz = crt.seekEnd(fd);
    if (sz < 8) return error.DiskCacheCorruptChunk;
    const file_size: u64 = @intCast(sz);

    var len_buf: [8]u8 = undefined;
    if (!preadExact(fd, &len_buf, 8, 0)) return error.MlxError;
    const header_len = std.mem.readInt(u64, &len_buf, .little);
    if (header_len == 0 or header_len > file_size - 8 or header_len > 64 * 1024 * 1024) {
        return error.DiskCacheCorruptChunk;
    }

    const hdr_buf = try allocator.alloc(u8, @intCast(header_len));
    defer allocator.free(hdr_buf);
    if (!preadExact(fd, hdr_buf.ptr, hdr_buf.len, 8)) return error.MlxError;
    return parseHeaderSlice(allocator, hdr_buf, file_size);
}

const SliceRead = struct {
    file_off: i64,
    dst: [*]u8,
    len: usize,
};

fn executeChunkReadsSequential(
    root: []const u8,
    entry_id: u64,
    per_chunk: []const []const SliceRead,
) !void {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    for (per_chunk, 0..) |reads, ci| {
        if (reads.len == 0) continue;
        const pz = std.fmt.bufPrintSentinel(&pbuf, "{s}/e{d}/c{d:0>6}.safetensors", .{ root, entry_id, ci }, 0) catch return error.MlxError;
        const fd = crt.openRead(pz.ptr);
        if (fd < 0) return error.MlxError;
        defer crt.close(fd);
        for (reads) |r| {
            if (!preadExact(fd, r.dst, r.len, r.file_off)) return error.MlxError;
        }
    }
}

fn executeChunkReadsParallel(
    root: []const u8,
    entry_id: u64,
    per_chunk: []const []const SliceRead,
    max_workers: usize,
) !void {
    const n_chunks = per_chunk.len;
    if (n_chunks == 0) return;
    const n_workers = @min(n_chunks, std.math.clamp(max_workers, 1, mflash_io.MAX_QUEUES));
    if (n_workers <= 1) return executeChunkReadsSequential(root, entry_id, per_chunk);

    const Ctx = struct {
        root: []const u8,
        entry_id: u64,
        per_chunk: []const []const SliceRead,
        next_chunk: std.atomic.Value(usize),
        open_failed: std.atomic.Value(bool),
        io_failed: std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            var pbuf: [std.fs.max_path_bytes]u8 = undefined;
            while (!ctx.io_failed.load(.acquire) and !ctx.open_failed.load(.acquire)) {
                const ci = ctx.next_chunk.fetchAdd(1, .acq_rel);
                if (ci >= ctx.per_chunk.len) return;
                const reads = ctx.per_chunk[ci];
                if (reads.len == 0) continue;
                const pz = std.fmt.bufPrintSentinel(&pbuf, "{s}/e{d}/c{d:0>6}.safetensors", .{ ctx.root, ctx.entry_id, ci }, 0) catch {
                    ctx.io_failed.store(true, .release);
                    return;
                };
                const fd = crt.openRead(pz.ptr);
                if (fd < 0) {
                    ctx.open_failed.store(true, .release);
                    return;
                }
                defer crt.close(fd);
                for (reads) |r| {
                    if (!preadExact(fd, r.dst, r.len, r.file_off)) {
                        ctx.io_failed.store(true, .release);
                        return;
                    }
                }
            }
        }
    };

    var ctx: Ctx = .{
        .root = root,
        .entry_id = entry_id,
        .per_chunk = per_chunk,
        .next_chunk = std.atomic.Value(usize).init(0),
        .open_failed = std.atomic.Value(bool).init(false),
        .io_failed = std.atomic.Value(bool).init(false),
    };
    var threads: [mflash_io.MAX_QUEUES]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_workers) |w| {
        threads[w] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch {
            ctx.run();
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
    if (ctx.io_failed.load(.acquire)) return error.MlxError;
    // Under a tight RLIMIT_NOFILE where opening multiple chunks concurrently hits EMFILE,
    // fall back to sequential 1-fd-at-a-time execution cleanly.
    if (ctx.open_failed.load(.acquire)) return executeChunkReadsSequential(root, entry_id, per_chunk);
}

/// Restore positions `[0, limit)` of entry `entry_id` directly from `n_chunks` safetensors chunk
/// files into `cache` using header-only pre-scan + parallel direct `pread` straight into a
/// reusable heap staging buffer (zero `raw_bufs` copy, zero `mmap` page-fault storm, zero concat).
pub fn restoreChunksDirect(
    allocator: std.mem.Allocator,
    blob_allocator: std.mem.Allocator,
    root: []const u8,
    entry_id: u64,
    chunk_tokens: u32,
    limit: u32,
    n_chunks: u32,
    quant: kv_quant.KVQuantConfig,
    ring_spec: ?RingSpec,
    cache: *KVCache,
) !void {
    _ = blob_allocator;
    const kinds: []const []const u8 = if (quant.scheme == .off)
        &.{ "k", "v" }
    else
        &.{ "k", "v", "ks", "kb", "vs", "vb" };

    // 1. Read ONLY each chunk's tiny JSON header, closing each fd immediately (peak 1 open fd).
    const parsed_arr = try allocator.alloc(std.json.Parsed(std.json.Value), n_chunks);
    const maps = try allocator.alloc(ChunkMap, n_chunks);
    var parsed_built: usize = 0;
    defer {
        for (0..parsed_built) |ci| {
            maps[ci].deinit(allocator);
            parsed_arr[ci].deinit();
        }
        allocator.free(maps);
        allocator.free(parsed_arr);
    }

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    for (0..n_chunks) |ci| {
        const path_z = std.fmt.bufPrintSentinel(&path_buf, "{s}/e{d}/c{d:0>6}.safetensors", .{ root, entry_id, ci }, 0) catch return error.MlxError;
        const fd = crt.openRead(path_z.ptr);
        // Surface missing/unreadable chunks as MlxError so prefix_cache poisons dead entries identically to legacy.
        if (fd < 0) return error.MlxError;
        defer crt.close(fd);
        const res = try readChunkHeaderFromFd(allocator, fd);
        parsed_arr[ci] = res.parsed;
        maps[ci] = res.map;
        parsed_built = ci + 1;
    }

    const n_layers = cache.entries.len;
    const ring_start: u64 = if (ring_spec) |r| r.start else 0;

    // 2. Validate presence, row coverage, and consistent geometry across chunks before mutating `cache`.
    const present = try allocator.alloc(bool, n_layers);
    defer allocator.free(present);
    @memset(present, false);

    const LayerKindSpec = struct {
        dtype: mlx.mlx_dtype = .float32,
        elem_bytes: usize = 0,
        kv_heads: usize = 0,
        dim: usize = 0,
        set: bool = false,
    };
    const specs = try allocator.alloc(LayerKindSpec, n_layers * kinds.len);
    defer allocator.free(specs);
    @memset(specs, .{});

    var key_buf: [32]u8 = undefined;
    for (0..n_layers) |li| {
        const ring_layer = if (ring_spec) |r| r.holds(li) else false;
        var loaded_rows: u64 = 0;
        for (0..n_chunks) |ci| {
            const c0: u64 = @as(u64, @intCast(ci)) * chunk_tokens;
            const need: u64 = @min(@as(u64, chunk_tokens), @as(u64, limit) - c0);
            const lo: u64 = if (ring_layer) ring_start -| c0 else 0;
            if (lo >= need) continue;

            for (kinds, 0..) |kind, ki| {
                const key = std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind }) catch return error.DiskCacheCorruptChunk;
                const loc = maps[ci].get(key) orelse {
                    if (ki == 0 and !ring_layer) break; // layer absent (e.g. linear/SSM layer in hybrid)
                    return error.DiskCacheCorruptChunk;
                };
                if (loc.shape[2] < need) return error.DiskCacheCorruptChunk;
                const sp = &specs[li * kinds.len + ki];
                if (!sp.set) {
                    sp.* = .{
                        .dtype = loc.dtype,
                        .elem_bytes = loc.elem_bytes,
                        .kv_heads = loc.shape[1],
                        .dim = loc.shape[3],
                        .set = true,
                    };
                } else {
                    if (sp.dtype != loc.dtype or sp.kv_heads != loc.shape[1] or sp.dim != loc.shape[3]) {
                        return error.DiskCacheCorruptChunk;
                    }
                }
                if (ki == 0) {
                    present[li] = true;
                    loaded_rows += need - lo;
                }
            }
        }
        const expected_rows: u64 = @as(u64, limit) - (if (ring_layer) ring_start else 0);
        if (present[li] and loaded_rows != expected_rows) return error.DiskCacheCorruptChunk;
    }

    // 3. Allocate ONE heap buffer per present (layer, kind) from c_allocator (zero mmap page-fault
    //    storm) and enqueue ALL chunk-head pread tasks into ONE single parallel NVMe wave!
    const total_slots = n_layers * kinds.len;
    const stage_bufs = try allocator.alloc([]u8, total_slots);
    for (stage_bufs) |*b| b.* = &.{};
    defer {
        for (stage_bufs) |b| if (b.len > 0) std.heap.c_allocator.free(b);
        allocator.free(stage_bufs);
    }

    const per_chunk_lists = try allocator.alloc(std.ArrayList(SliceRead), n_chunks);
    for (per_chunk_lists) |*l| l.* = .empty;
    defer {
        for (per_chunk_lists) |*l| l.deinit(allocator);
        allocator.free(per_chunk_lists);
    }

    for (0..n_layers) |li| {
        if (!present[li]) continue;
        const ring_layer = if (ring_spec) |r| r.holds(li) else false;
        const first: usize = if (ring_layer) @intCast(ring_start) else 0;
        const rows: usize = @as(usize, limit) - first;
        const cap: usize = KVCache.nextCapacity(rows, rows + 1);

        for (kinds, 0..) |kind, ki| {
            const idx = li * kinds.len + ki;
            const sp = specs[idx];
            const row_bytes = sp.dim * sp.elem_bytes;
            const head_cap_bytes = cap * row_bytes;
            const total_bytes = sp.kv_heads * head_cap_bytes;

            const stage = try std.heap.c_allocator.alloc(u8, total_bytes);
            stage_bufs[idx] = stage;
            if (cap > rows and row_bytes > 0) {
                const spare_bytes = (cap - rows) * row_bytes;
                for (0..sp.kv_heads) |h| {
                    const tail_off = h * head_cap_bytes + rows * row_bytes;
                    @memset(stage[tail_off .. tail_off + spare_bytes], 0);
                }
            }

            const key = std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind }) catch return error.DiskCacheCorruptChunk;
            var dst_row: usize = 0;
            for (0..n_chunks) |ci| {
                const c0: u64 = @as(u64, @intCast(ci)) * chunk_tokens;
                const need: u64 = @min(@as(u64, chunk_tokens), @as(u64, limit) - c0);
                const lo: u64 = if (ring_layer) ring_start -| c0 else 0;
                if (lo >= need) continue;

                const loc = maps[ci].get(key) orelse return error.DiskCacheCorruptChunk;
                const have: usize = loc.shape[2];
                const lo_u: usize = @intCast(lo);
                const take: usize = @intCast(need - lo);
                const copy_bytes = take * row_bytes;
                if (copy_bytes > 0) {
                    const src_head_stride: u64 = @as(u64, have) * @as(u64, row_bytes);
                    for (0..sp.kv_heads) |h| {
                        const file_off: u64 = loc.file_off + @as(u64, h) * src_head_stride + @as(u64, lo_u) * @as(u64, row_bytes);
                        const dst_off: usize = h * head_cap_bytes + dst_row * row_bytes;
                        try per_chunk_lists[ci].append(allocator, .{
                            .file_off = @intCast(file_off),
                            .dst = stage.ptr + dst_off,
                            .len = copy_bytes,
                        });
                    }
                }
                dst_row += take;
            }
            std.debug.assert(dst_row == rows);
        }
    }

    // 4. Execute ALL chunk reads in parallel (1 open fd per worker; auto-falls back to 1 fd under EMFILE).
    const per_chunk_slices = try allocator.alloc([]const SliceRead, n_chunks);
    defer allocator.free(per_chunk_slices);
    for (per_chunk_lists, 0..) |l, ci| per_chunk_slices[ci] = l.items;
    try executeChunkReadsParallel(root, entry_id, per_chunk_slices, mflash_io.configuredQueues());

    // 5. Wrap each assembled buffer into MLX arrays and install into `cache`.
    for (cache.entries, 0..) |*dst, li| {
        transformer_mod.resetKVEntry(dst);
        if (!present[li]) continue;
        const ring_layer = if (ring_spec) |r| r.holds(li) else false;
        const first: usize = if (ring_layer) @intCast(ring_start) else 0;
        const rows: usize = @as(usize, limit) - first;
        const cap: usize = KVCache.nextCapacity(rows, rows + 1);

        var built_arrs: [6]mlx.mlx_array = @splat(.{ .ctx = null });
        var built_n: usize = 0;
        errdefer for (built_arrs[0..built_n]) |a| {
            _ = mlx.mlx_array_free(a);
        };

        for (0..kinds.len) |ki| {
            const idx = li * kinds.len + ki;
            const sp = specs[idx];
            const stage = stage_bufs[idx];
            const shape = [_]c_int{ 1, @intCast(sp.kv_heads), @intCast(cap), @intCast(sp.dim) };
            const arr = mlx.mlx_array_new_data(stage.ptr, &shape, 4, sp.dtype);
            if (arr.ctx == null) return error.OutOfMemory;
            built_arrs[ki] = arr;
            built_n = ki + 1;
            // Free staging buffer immediately after MLX owns its copy to halve peak memory.
            std.heap.c_allocator.free(stage);
            stage_bufs[idx] = &.{};
        }

        _ = mlx.mlx_array_free(dst.keys);
        _ = mlx.mlx_array_free(dst.values);
        dst.keys = built_arrs[0];
        dst.values = built_arrs[1];
        if (quant.scheme != .off) {
            _ = mlx.mlx_array_free(dst.keys_scales);
            _ = mlx.mlx_array_free(dst.keys_biases);
            _ = mlx.mlx_array_free(dst.values_scales);
            _ = mlx.mlx_array_free(dst.values_biases);
            dst.keys_scales = built_arrs[2];
            dst.keys_biases = built_arrs[3];
            dst.values_scales = built_arrs[4];
            dst.values_biases = built_arrs[5];
        }
        built_n = 0;
        dst.offset = limit;
        dst.initialized = true;
        if (ring_layer) if (ring_spec) |r| {
            dst.base = first;
            dst.keep = r.keep;
            dst.window = r.window;
        };
    }
    cache.step = limit;
}

// ── Tests ──

const testing = std.testing;

test "mflash_restore: parseHeaderSlice validates safetensors shape, dtype, and payload bounds" {
    const hdr = "{\"__metadata__\":{},\"l0.k\":{\"dtype\":\"F32\",\"shape\":[1,2,3,4],\"data_offsets\":[0,96]}}";
    const file_size: u64 = 8 + hdr.len + 96;

    var res = try parseHeaderSlice(testing.allocator, hdr, file_size);
    defer {
        res.map.deinit(testing.allocator);
        res.parsed.deinit();
    }
    const loc = res.map.get("l0.k").?;
    try testing.expectEqual(mlx.mlx_dtype.float32, loc.dtype);
    try testing.expectEqual(@as(usize, 4), loc.elem_bytes);
    try testing.expectEqual([4]usize{ 1, 2, 3, 4 }, loc.shape);
    try testing.expectEqual(@as(u64, 8 + hdr.len), loc.file_off);
    try testing.expectEqual(@as(usize, 96), loc.byte_len);

    // Truncated file size must be rejected as corrupt.
    try testing.expectError(error.DiskCacheCorruptChunk, parseHeaderSlice(testing.allocator, hdr, file_size - 4));
}
