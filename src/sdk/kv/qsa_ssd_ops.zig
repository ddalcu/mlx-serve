//! Gather and spill hot-path operations for pure-BF16 QSA SSD KV-offload.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const cache_mod = @import("cache.zig");
const log = @import("../util/log.zig");
const io = @import("qsa_ssd_io.zig");
const offload = @import("qsa_ssd_offload.zig");

const KVCache = cache_mod.KVCache;
const KVCacheEntry = cache_mod.KVCacheEntry;
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;
const is_darwin = builtin.os.tag.isDarwin();

fn cmpU32(context: u32, item: u32) std.math.Order {
    return std.math.order(context, item);
}

/// Gathers cold blocks referenced by `blocks` from host cache / SSD and concatenates them
/// ahead of the resident tail in `entry`, returning a caller-owned `CompactView`.
pub fn gatherCompact(
    self: *offload.QsaSsdOffload,
    entry: *const KVCacheEntry,
    layer: u32,
    blocks: mlx.mlx_array,
    ratio: u32,
    s: mlx.mlx_stream,
) !offload.CompactView {
    if (blocks.ctx == null) return error.SsdOffloadMissingBlocks;
    self.mu.lock();
    defer self.mu.unlock();
    const ls = &self.layers[layer];
    const base_blk = ls.spilled_blocks;
    if (base_blk == 0 or @as(usize, base_blk) * ratio != entry.base) {
        return error.SsdOffloadInvalidGeometry;
    }
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const blk_c = try g.contiguous(blocks);
    try mlx.check(mlx.mlx_array_eval(blk_c));
    const shape = mlx.getShape(blk_c);
    const seq_len: usize = @intCast(shape[1]);
    const kb: usize = @intCast(shape[2]);
    const total = seq_len * kb;
    const blk_ptr = mlx.mlx_array_data_int32(blk_c) orelse return error.SsdOffloadInvalidBlocks;
    const nb_i32: i32 = @intCast(entry.offset / ratio);
    const base_i32: i32 = @intCast(base_blk);
    const is_decode = seq_len <= 16;

    const unique = try self.allocator.alloc(u32, if (is_decode) total else base_blk);
    defer self.allocator.free(unique);
    const rpos = if (is_decode) @as([]u32, &.{}) else try self.allocator.alloc(u32, base_blk);
    defer if (rpos.len > 0) self.allocator.free(rpos);
    const remap = try self.allocator.alloc(i32, total);
    defer self.allocator.free(remap);

    var u_count: usize = 0;
    if (!is_decode) @memset(rpos, std.math.maxInt(u32));
    for (blk_ptr[0..total]) |b| {
        if (b < 0 or b >= base_i32) continue;
        const bid: u32 = @intCast(b);
        if (!is_decode) {
            if (rpos[bid] != std.math.maxInt(u32)) continue;
            rpos[bid] = 0;
        }
        unique[u_count] = bid;
        u_count += 1;
    }
    std.mem.sortUnstable(u32, unique[0..u_count], {}, std.sort.asc(u32));
    if (is_decode) {
        var w: usize = 0;
        for (unique[0..u_count]) |bid| {
            if (w == 0 or bid != unique[w - 1]) {
                unique[w] = bid;
                w += 1;
            }
        }
        u_count = w;
    } else {
        for (unique[0..u_count], 0..) |bid, ui| rpos[bid] = @intCast(ui);
    }

    const h_kv: usize = ls.h_kv;
    const head_dim: usize = ls.head_dim;
    const bh = @as(usize, ratio) * head_dim * 2;
    const half = h_kv * bh;
    const zc_ok = !is_decode and u_count > 0 and is_darwin and mlx.streamIsGpu(s) and half > 0;
    const u_alloc: usize = if (zc_ok) blk: {
        const gran = io.NOCACHE_ALIGN / std.math.gcd(half, io.NOCACHE_ALIGN);
        const al = std.mem.alignForward(usize, u_count, gran);
        const pad_ok = al <= base_blk and (al - u_count) * half < io.NOCACHE_ALIGN;
        break :blk if (pad_ok) al else u_count;
    } else u_count;
    const use_zc = zc_ok and (u_alloc * half) % io.NOCACHE_ALIGN == 0;

    for (blk_ptr[0..total], 0..) |b, i| {
        if (b < 0 or b >= nb_i32) {
            remap[i] = b;
        } else if (b < base_i32) {
            const bid: u32 = @intCast(b);
            const m = if (is_decode)
                std.sort.binarySearch(u32, unique[0..u_count], bid, cmpU32).?
            else
                rpos[bid];
            remap[i] = @intCast(m);
        } else {
            remap[i] = @as(i32, @intCast(u_alloc)) + (b - base_i32);
        }
    }

    const remapped_shape = [_]c_int{ 1, @intCast(seq_len), @intCast(kb) };
    const remapped = mlx.mlx_array_new_data(remap.ptr, &remapped_shape, 3, .int32);
    if (remapped.ctx == null) return error.OutOfMemory;
    // Ownership of `remapped` transfers to the returned `CompactView` on success.
    errdefer _ = mlx.mlx_array_free(remapped);
    const kv_cap: c_int = @intCast(KVCache.bufferCapacity(entry.keys));
    if (u_count == 0) {
        return .{
            .view = .{
                .k = entry.key_view,
                .v = entry.value_view,
                .owned = false,
                .kv_cap = kv_cap,
            },
            .blocks = remapped,
        };
    }

    var page_bufs: [2]?[]u8 = .{ null, null };
    defer for (page_bufs) |b| {
        if (b) |buf| std.heap.page_allocator.free(buf);
    };
    var k_ptr: [*]u8 = undefined;
    var v_ptr: [*]u8 = undefined;
    if (is_decode) {
        try io.ensurePageBuf(&self.dec_buf, 2 * u_alloc * half);
        k_ptr = self.dec_buf.ptr;
        v_ptr = self.dec_buf.ptr + u_alloc * half;
    } else {
        for (&page_bufs) |*slot| {
            const buf = try std.heap.page_allocator.alloc(u8, u_alloc * half);
            slot.* = buf;
            if (u_alloc > u_count) {
                const pad_len = (u_alloc - u_count) * bh;
                for (0..h_kv) |h| @memset(buf[(h * u_alloc + u_count) * bh ..][0..pad_len], 0);
            }
        }
        k_ptr = page_bufs[0].?.ptr;
        v_ptr = page_bufs[1].?.ptr;
    }

    const dst: io.Planes = .{ .k = k_ptr, .v = v_ptr, .head_stride = u_alloc * bh };
    const misses = try self.allocator.alloc(io.MissItem, u_count);
    defer self.allocator.free(misses);
    var miss_count: usize = 0;
    const cfg = offload.cli();
    if (is_decode) {
        cfg.cache_mu.lock();
        const ready = cfg.ensureCacheLocked(2 * half);
        for (unique[0..u_count], 0..) |bid, ui| {
            const tag: offload.CacheTag = .{ .hid = self.history_id, .layer = layer, .blk = bid };
            if (ready and std.meta.eql(cfg.cache_tags[cfg.cacheSlot(tag)], tag)) {
                const p = cfg.cache_buf.ptr + cfg.cacheSlot(tag) * (2 * half);
                io.copyBlockPlanes(dst, ui * bh, p, p + half, bh, h_kv, bh);
            } else {
                misses[miss_count] = .{ .blk_id = bid, .dst = @intCast(ui) };
                miss_count += 1;
            }
        }
        cfg.cache_mu.unlock();
    } else {
        for (unique[0..u_count], 0..) |bid, ui| {
            misses[ui] = .{ .blk_id = bid, .dst = @intCast(ui) };
        }
        miss_count = u_count;
    }

    if (miss_count > 0) {
        var runs: std.ArrayListUnmanaged(io.ReadRun) = .empty;
        defer runs.deinit(self.allocator);
        try self.appendPlannedRuns(layer, misses[0..miss_count], 2 * half, &runs);
        const Fill = struct {
            cfg: *offload.CliConfig,
            hid: u64,
            layer: u32,
            fn put(raw_ctx: *anyopaque, blk_id: u32, raw_block: []const u8) void {
                const fc: *@This() = @ptrCast(@alignCast(raw_ctx));
                fc.cfg.cache_mu.lock();
                defer fc.cfg.cache_mu.unlock();
                const bb = raw_block.len;
                if (fc.cfg.cache_tags.len == 0 or fc.cfg.cache_block_bytes != bb) return;
                const tag: offload.CacheTag = .{ .hid = fc.hid, .layer = fc.layer, .blk = blk_id };
                const slot = fc.cfg.cacheSlot(tag);
                @memcpy((fc.cfg.cache_buf.ptr + slot * bb)[0..bb], raw_block);
                fc.cfg.cache_tags[slot] = tag;
            }
        };
        var fctx: Fill = .{ .cfg = cfg, .hid = self.history_id, .layer = layer };
        const fill: ?io.CacheFill = if (is_decode)
            .{ .ctx = @ptrCast(&fctx), .put = Fill.put }
        else
            null;
        const threads: usize = if (is_decode) 6 else 16;
        if (!io.execReadRuns(runs.items, misses[0..miss_count], h_kv, bh, threads, dst, fill)) {
            return error.SsdOffloadReadFailed;
        }
    }

    const ssd_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(u_alloc * ratio), @intCast(head_dim) };
    var ssd_kv: [2]mlx.mlx_array = @splat(.{ .ctx = null });
    // Ownership of `ssd_kv[0..2]` transfers to `CompactView.view` on return.
    errdefer io.freeArrs(&ssd_kv);
    for ([_][*]u8{ k_ptr, v_ptr }, 0..) |ptr, bi| {
        if (use_zc) {
            const owned_buf = page_bufs[bi].?;
            page_bufs[bi] = null;
            ssd_kv[bi] = try io.PageRec.wrap(owned_buf, &ssd_shape);
        } else {
            ssd_kv[bi] = mlx.mlx_array_new_data(ptr, &ssd_shape, 4, .bfloat16);
            if (ssd_kv[bi].ctx == null) return error.OutOfMemory;
        }
    }
    // Complete both concatenations before escaping either handle so OOM cannot leak `cat_k`.
    const cat_k = try g.concat(&.{ ssd_kv[0], entry.key_view }, 2);
    const cat_v = try g.concat(&.{ ssd_kv[1], entry.value_view }, 2);
    return .{
        .view = .{
            .k = g.escape(cat_k),
            .v = g.escape(cat_v),
            .owned = true,
            .prefix_k = ssd_kv[0],
            .prefix_v = ssd_kv[1],
            .tail_k = entry.key_view,
            .tail_v = entry.value_view,
            .has_split_prefix = true,
            .kv_cap = kv_cap,
        },
        .blocks = remapped,
    };
}

const SpillPlan = struct {
    h_kv: u32,
    head_dim: u32,
    bh: usize,
    bb: usize,
    resident: usize,
    spill_blocks: u32,
    spill_tokens: usize,
    spill_bytes: usize,
};

fn planLayerSpill(
    cache: *const KVCache,
    layer: usize,
    ratio: u32,
    extra_tokens: usize,
    comptime check_dtype: bool,
) !?SpillPlan {
    if (!cache.ssd_offload_enabled or cache.config.scheme != .off or ratio == 0 or
        layer >= cache.entries.len) return null;
    const e = &cache.entries[layer];
    if (!e.initialized or e.keep != 0 or e.prefix_len != 0 or e.shared_view) return null;
    const cfg = offload.cli();
    const tail = @max(@as(usize, ratio), (cfg.tail_window / ratio) * ratio);
    const min_s = @max(@as(usize, ratio), (cfg.spill_min / ratio) * ratio);
    const resident = (e.offset - e.base) +| extra_tokens;
    if (resident < tail + min_s) return null;
    if (e.keys.ctx == null or e.values.ctx == null) return null;
    if (mlx.mlx_array_dtype(e.keys) != .bfloat16 or mlx.mlx_array_dtype(e.values) != .bfloat16) {
        return if (check_dtype) error.SsdOffloadUnsupportedDtype else null;
    }
    const ksh = mlx.getShape(e.keys);
    const vsh = mlx.getShape(e.values);
    if (ksh.len != 4 or vsh.len != 4 or ksh[0] != 1 or vsh[0] != 1 or
        ksh[1] != vsh[1] or ksh[3] != vsh[3]) return null;
    const h_kv: u32 = @intCast(ksh[1]);
    const head_dim: u32 = @intCast(ksh[3]);
    const bh = @as(usize, ratio) * head_dim * 2;
    const bb = 2 * @as(usize, h_kv) * bh;
    if (bb == 0) return null;
    // Keep every dense spill offset and length a multiple of `NOCACHE_ALIGN` (16 KiB) so
    // Darwin `F_NOCACHE` bypasses the page cache even for 8 KiB blocks (e.g. 0.8B on 8 GB Macs).
    const blk_gran = io.NOCACHE_ALIGN / std.math.gcd(bb, io.NOCACHE_ALIGN);
    const raw_blocks = (resident -| tail) / ratio;
    const spill_blocks: u32 = @intCast((raw_blocks / blk_gran) * blk_gran);
    if (spill_blocks == 0) return null;
    const spill_tokens: usize = @as(usize, spill_blocks) * ratio;
    return .{
        .h_kv = h_kv,
        .head_dim = head_dim,
        .bh = bh,
        .bb = bb,
        .resident = resident,
        .spill_blocks = spill_blocks,
        .spill_tokens = spill_tokens,
        .spill_bytes = @as(usize, spill_blocks) * bb,
    };
}

/// Returns true when `layer` of `cache` exceeds `tail_window + spill_min` and can spill.
pub fn willSpillLayer(cache: *const KVCache, layer: u32, ratio: u32) bool {
    return (planLayerSpill(cache, layer, ratio, 0, false) catch unreachable) != null;
}

/// Returns total aligned spill bytes across all layers of `cache` once `extra_tokens` are appended.
pub fn pendingSpillBytes(cache: *const KVCache, ratio: u32, extra_tokens: usize) u64 {
    if (!cache.ssd_offload_enabled or cache.config.scheme != .off or ratio == 0) return 0;
    var total: u64 = 0;
    for (0..cache.entries.len) |layer| {
        if (planLayerSpill(cache, layer, ratio, extra_tokens, false) catch unreachable) |p| {
            total +|= p.spill_bytes;
        }
    }
    return total;
}

fn availDiskForCache(cache: *const KVCache) u64 {
    const cfg = offload.cli();
    const avail_opt: ?u64 = if (cache.ssd_offload) |existing| blk: {
        existing.mu.lock();
        defer existing.mu.unlock();
        break :blk if (existing.fd >= 0)
            io.availDiskBytes(existing.fd)
        else
            io.availDiskBytesPath(cfg.dir());
    } else io.availDiskBytesPath(cfg.dir());
    return avail_opt orelse 0;
}

/// Returns true iff the spill volume can absorb `need_bytes` while keeping `floor_bytes` free.
pub fn hasSpillDiskRoomWithFloor(cache: *const KVCache, need_bytes: u64, floor_bytes: u64) bool {
    if (need_bytes == 0) return true;
    return io.freeSpaceSufficient(availDiskForCache(cache), need_bytes, floor_bytes);
}

/// Returns true iff the spill volume can absorb `need_bytes` above `MIN_FREE_DISK_BYTES`.
pub fn hasSpillDiskRoom(cache: *const KVCache, need_bytes: u64) bool {
    return hasSpillDiskRoomWithFloor(cache, need_bytes, io.MIN_FREE_DISK_BYTES);
}

/// Spills `layer` if eligible, optionally piggybacking evaluation of `sync_out`.
pub fn maybeSpillLayer(
    cache: *KVCache,
    layer: u32,
    ratio: u32,
    s: mlx.mlx_stream,
    sync_out: ?mlx.mlx_array,
) !bool {
    return maybeSpillLayerWithFloor(cache, layer, ratio, s, sync_out, io.MIN_FREE_DISK_BYTES);
}

/// Spills `layer` if eligible, checking `floor_bytes` free disk BEFORE any MLX work or fd open.
pub fn maybeSpillLayerWithFloor(
    cache: *KVCache,
    layer: u32,
    ratio: u32,
    s: mlx.mlx_stream,
    sync_out: ?mlx.mlx_array,
    floor_bytes: u64,
) !bool {
    const plan = (try planLayerSpill(cache, layer, ratio, 0, true)) orelse return false;
    const cfg = offload.cli();
    const entry = &cache.entries[layer];
    const resident = plan.resident;
    const h_kv = plan.h_kv;
    const head_dim = plan.head_dim;
    const bh = plan.bh;
    const bb = plan.bb;
    const spill_blocks = plan.spill_blocks;
    const spill_tokens = plan.spill_tokens;
    const spill_bytes = plan.spill_bytes;

    // Enforce the free-space floor BEFORE any MLX slice/copy/eval or fd open, and fail the
    // request loudly so a nearly full disk cannot grow unbilled KV in RAM into an OOM.
    const avail = availDiskForCache(cache);
    if (!io.freeSpaceSufficient(avail, spill_bytes, floor_bytes)) {
        const need_mb = (spill_bytes +| ((1 << 20) - 1)) >> 20;
        log.err(
            "[kv-offload-ssd] free space below 2 GiB floor (avail={d} MiB, need={d} MiB); " ++
                "aborting spill\n",
            .{ avail >> 20, need_mb },
        );
        return error.SsdOffloadLowDiskSpace;
    }

    // [0]=cold_k, [1]=cold_v, [2]=tail_k, [3]=tail_v. Owned until moved into `KVCacheEntry`.
    var arrs: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    defer io.freeArrs(&arrs);
    {
        var g = ops.Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const ck = try g.contiguous(try g.sliceAxis(entry.keys, 2, 0, @intCast(spill_tokens)));
        const cv = try g.contiguous(try g.sliceAxis(entry.values, 2, 0, @intCast(spill_tokens)));
        const tk = try g.sliceAxis(entry.keys, 2, @intCast(spill_tokens), @intCast(resident));
        const tv = try g.sliceAxis(entry.values, 2, @intCast(spill_tokens), @intCast(resident));
        arrs = .{
            g.escape(ck),
            g.escape(cv),
            try materializedOwnedCopy(s, tk),
            try materializedOwnedCopy(s, tv),
        };
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        if (sync_out) |out| {
            if (out.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, out));
        }
        for (arrs) |a| try mlx.check(mlx.mlx_vector_array_append_value(eval_vec, a));
        try mlx.check(mlx.mlx_eval(eval_vec));
    }

    if (cache.ssd_offload == null) {
        cache.ssd_offload = try offload.QsaSsdOffload.init(cache.allocator, cache.entries.len);
    }
    const off = cache.ssd_offload.?;
    off.mu.lock();
    defer off.mu.unlock();
    if (off.fd < 0) off.fd = try io.openSpillFile(cfg.dir(), &cfg.temp_seq);
    const ls = &off.layers[layer];
    if (ls.spilled_blocks > 0 and
        (ls.ratio != ratio or ls.h_kv != h_kv or ls.head_dim != head_dim))
    {
        return error.SsdOffloadGeometryMismatch;
    }
    try off.layer_extents[layer].ensureUnusedCapacity(off.allocator, 1);
    if (ls.spilled_blocks == 0) {
        ls.ratio = ratio;
        ls.h_kv = h_kv;
        ls.head_dim = head_dim;
    }
    const k_raw: [*]const u8 = @ptrCast(
        mlx.mlx_array_data_bfloat16(arrs[0]) orelse return error.SsdOffloadNullData,
    );
    const v_raw: [*]const u8 = @ptrCast(
        mlx.mlx_array_data_bfloat16(arrs[1]) orelse return error.SsdOffloadNullData,
    );
    const wb = try std.heap.page_allocator.alloc(u8, spill_bytes);
    defer std.heap.page_allocator.free(wb);
    const src_stride = spill_tokens * head_dim * 2;
    for (0..spill_blocks) |b| {
        const dp: io.Planes = .{
            .k = wb.ptr + b * bb,
            .v = wb.ptr + b * bb + h_kv * bh,
            .head_stride = bh,
        };
        io.copyBlockPlanes(dp, 0, k_raw + b * bh, v_raw + b * bh, src_stride, h_kv, bh);
    }
    // Prepare replacement view handles and complete `pwrite` before mutating cache or extents,
    // so an I/O or ENOSPC error leaves resident KV completely intact.
    var new_views: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer io.freeArrs(&new_views);
    try mlx.check(mlx.mlx_array_set(&new_views[0], arrs[2]));
    try mlx.check(mlx.mlx_array_set(&new_views[1], arrs[3]));
    const first_blk = ls.spilled_blocks;
    const file_off = off.file_end;
    if (!io.rwAll(true, off.fd, wb, file_off)) return error.SsdOffloadWriteFailed;
    off.layer_extents[layer].appendAssumeCapacity(.{
        .first_blk = first_blk,
        .n_blocks = spill_blocks,
        .file_off = file_off,
    });
    off.file_end += spill_bytes;
    ls.spilled_blocks = first_blk + spill_blocks;

    // Transfer ownership of `tail_k`/`tail_v` and `new_views` into `KVCacheEntry`.
    io.freeArrs(&.{ entry.keys, entry.values, entry.key_view, entry.value_view });
    entry.keys = arrs[2];
    entry.values = arrs[3];
    entry.key_view = new_views[0];
    entry.value_view = new_views[1];
    arrs[2] = .{ .ctx = null };
    arrs[3] = .{ .ctx = null };
    new_views = @splat(.{ .ctx = null });
    entry.base += spill_tokens;

    var cache_mem: usize = 0;
    if (mlx.streamIsGpu(s) and mlx.mlx_get_cache_memory(&cache_mem) == 0 and
        cache_mem >= 256 * 1024 * 1024) _ = mlx.mlx_clear_cache();
    if (!off.logged_engaged) {
        off.logged_engaged = true;
        log.info(
            "[kv-offload-ssd] engaged: tail_window={d} spill_min={d} cache_mb={d} dir={s}\n",
            .{ cfg.tail_window, cfg.spill_min, cfg.effectiveCacheMb(), cfg.dir() },
        );
    }
    return true;
}

/// Spills all eligible layers in `layers`, rejecting duplicate layer IDs before mutating state.
pub fn spillReadyLayers(
    cache: *KVCache,
    layers: []const u32,
    ratio: u32,
    s: mlx.mlx_stream,
    sync_out: ?mlx.mlx_array,
) !bool {
    for (layers, 0..) |layer, i| {
        for (layers[0..i]) |prev| {
            if (prev == layer) return error.SsdOffloadDuplicateLayer;
        }
    }
    var any = false;
    for (layers, 0..) |layer, i| {
        const out = if (i == 0) sync_out else null;
        if (try maybeSpillLayer(cache, layer, ratio, s, out)) any = true;
    }
    return any;
}
