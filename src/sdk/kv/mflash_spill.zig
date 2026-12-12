//! MFlashKV spill, speculative NVMe prefetch, dirty writeback, LBA relocation, and block gather.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const log = @import("../util/log.zig");
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
const mflash_slab = @import("mflash_slab.zig");
const pager_mod = @import("mflash_pager.zig");

const MFlashKvPager = pager_mod.MFlashKvPager;
const BlockGeometry = mflash_slab.BlockGeometry;
const GatheredKV = mflash_slab.GatheredKV;
const LayerKey = mflash_slab.LayerKey;
const LayerMeta = mflash_slab.LayerMeta;
const GpuBlockSlab = mflash_slab.GpuBlockSlab;
const DirtyWriteback = mflash_slab.DirtyWriteback;
const FusedUnpackCtx = mflash_slab.FusedUnpackCtx;
const BlockKey = mflash_planner.BlockKey;
const BlockAsk = mflash_planner.BlockAsk;
const BLOCK_BYTES = mflash_io.BLOCK_BYTES;
const MAX_COALESCE_EXTENT_BLOCKS = mflash_slab.MAX_COALESCE_EXTENT_BLOCKS;
const ensureAlignedBuf = mflash_slab.ensureAlignedBuf;
const buildCoalescedReadPlan = mflash_slab.buildCoalescedReadPlan;
const rollbackAfterIoErrorLocked = MFlashKvPager.rollbackAfterIoErrorLocked;

pub fn isLiveDirtyEvictionLocked(self: *const MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey) bool {
    if (ev_key.generation != slab.planner.currentGeneration(ev_key.history_id)) return false;
    const meta = self.layers.get(.{ .history_id = ev_key.history_id, .layer = ev_key.layer }) orelse return false;
    return ev_key.block_id < meta.spilled_blocks;
}

/// Snapshot any live dirty slots evicted by `misses` out of `slab` BEFORE `slab` slots are overwritten.
/// Leaves `slab.slot_dirty` intact until unpack succeeds so failed reads leave previous state unchanged.
pub fn captureDirtyEvictionsFromMissesLocked(
    self: *MFlashKvPager,
    slab: *GpuBlockSlab,
    misses: []const mflash_planner.Miss,
) !DirtyWriteback {
    var n_dirty: usize = 0;
    for (misses) |miss| {
        if (miss.evicted_key) |ev_key| {
            if (slab.slot_dirty[miss.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                n_dirty += 1;
            }
        }
    }
    if (n_dirty == 0) return .{};

    const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_dirty * slab.disk_blk_bytes);
    errdefer self.allocator.free(buf);
    const reqs = try self.allocator.alloc(mflash_io.IoRequest, n_dirty);
    errdefer self.allocator.free(reqs);
    const results = try self.allocator.alloc(mflash_io.IoStatus, n_dirty);
    errdefer self.allocator.free(results);

    var wi: usize = 0;
    for (misses) |miss| {
        if (miss.evicted_key) |ev_key| {
            if (slab.slot_dirty[miss.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                const lba = try slab.getOrAllocLba(self.allocator, ev_key);
                const dst = buf[wi * slab.disk_blk_bytes .. (wi + 1) * slab.disk_blk_bytes];
                slab.packSlotToFlat(miss.slot_idx, dst);
                reqs[wi] = .{
                    .block_id = lba,
                    .address = dst.ptr,
                    .len = @intCast(slab.disk_blk_bytes),
                };
                wi += 1;
            }
        }
    }
    return .{
        .buf = buf,
        .reqs = reqs,
        .results = results,
        .n_blocks = wi,
    };
}

pub fn submitDirtyWritebackLocked(
    self: *MFlashKvPager,
    slab: *const GpuBlockSlab,
    wb: *DirtyWriteback,
    sync_now: bool,
) !void {
    if (wb.n_blocks == 0) return;
    self.finishPendingWriteLocked();
    const bytes_total: u64 = @as(u64, wb.n_blocks) * @as(u64, slab.disk_blk_bytes);
    const st0 = crt.monotonicNs();
    try self.pool.submitJob(&self.write_job, wb.reqs[0..wb.n_blocks], wb.results[0..wb.n_blocks], .write);
    self.counters.io_submit_ns += crt.monotonicNs() -| st0;
    self.counters.lazy_writebacks += wb.n_blocks;
    self.counters.ssd_writes += @as(u64, wb.n_blocks) * @as(u64, slab.ppb);
    self.counters.bytes_written += bytes_total;
    self.counters.async_issues += 1;
    if (sync_now) {
        const wt0 = crt.monotonicNs();
        self.pool.finishJob(&self.write_job);
        self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
        for (wb.results[0..wb.n_blocks]) |st| {
            if (st.code != .success) return error.WriteFailed;
        }
        wb.deinit(self.allocator);
    } else {
        self.pending_write = .{
            .buf = wb.buf,
            .requests = wb.reqs,
            .results = wb.results,
            .bytes_total = bytes_total,
        };
        wb.* = .{};
    }
}

/// Asynchronously pack a paged layer's recurring non-protected working set into one
/// contiguous LBA extent on NVMe so subsequent decode waves coalesce into 128-256 KiB reads.
pub fn maybeSubmitLbaRelocateLocked(
    self: *MFlashKvPager,
    slab: *GpuBlockSlab,
    meta: *LayerMeta,
    history_id: u32,
    layer: u16,
    cur_gen: u32,
) !void {
    self.finishPendingRelocateLocked(false);
    if (self.pending_relocate != null or meta.all_resident or meta.relocate_count >= 2) return;
    if (!slab.planner.thrashingActive()) return;
    const min_steps: u32 = if (meta.relocate_count == 0) 2 else 32;
    if (meta.paged_steps < min_steps or meta.last_selected.items.len < 16) return;
    var keys_list: std.ArrayList(BlockKey) = .empty;
    defer keys_list.deinit(self.allocator);
    var slots_list: std.ArrayList(u32) = .empty;
    defer slots_list.deinit(self.allocator);
    var already_contiguous: usize = 0;
    var prev_lba: u64 = std.math.maxInt(u64);

    for (meta.last_selected.items) |raw_bid| {
        if (raw_bid < 0) continue;
        const bid: u32 = @intCast(raw_bid);
        const key: BlockKey = .{
            .history_id = history_id,
            .layer = layer,
            .block_id = bid,
            .generation = cur_gen,
        };
        const slot_idx = slab.planner.map.get(key) orelse continue;
        const sm = &slab.planner.meta[slot_idx];
        if (!sm.occupied or !std.meta.eql(sm.key, key)) continue;
        // Skip protected hot-tier blocks (they stay resident in RAM and aren't streamed from SSD).
        if (sm.protected) continue;
        const cur_lba = slab.lookupLba(key) orelse continue;
        if (prev_lba != std.math.maxInt(u64) and cur_lba == prev_lba + slab.ppb) {
            already_contiguous += 1;
        }
        prev_lba = cur_lba;
        try keys_list.append(self.allocator, key);
        try slots_list.append(self.allocator, slot_idx);
    }
    const n = keys_list.items.len;
    if (n < 16) return;
    // Skip relocation if >= 75% of the working set is already strictly contiguous on NVMe.
    if (already_contiguous * 4 >= n * 3) {
        meta.relocate_count += 1;
        return;
    }

    const keys = try self.allocator.dupe(BlockKey, keys_list.items);
    errdefer self.allocator.free(keys);
    const new_lbas = try self.allocator.alloc(u64, n);
    errdefer self.allocator.free(new_lbas);
    const total_bytes = n * slab.disk_blk_bytes;
    const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), total_bytes);
    errdefer self.allocator.free(buf);

    const n_extents = (n + MAX_COALESCE_EXTENT_BLOCKS - 1) / MAX_COALESCE_EXTENT_BLOCKS;
    const reqs = try self.allocator.alloc(mflash_io.IoRequest, n_extents);
    errdefer self.allocator.free(reqs);
    const results = try self.allocator.alloc(mflash_io.IoStatus, n_extents);
    errdefer self.allocator.free(results);

    const base_lba = slab.allocContiguousLbas(n);
    for (0..n) |i| {
        new_lbas[i] = base_lba + @as(u64, i) * @as(u64, slab.ppb);
        const dst = buf[i * slab.disk_blk_bytes .. (i + 1) * slab.disk_blk_bytes];
        slab.packSlotToFlat(slots_list.items[i], dst);
    }

    var ei: usize = 0;
    var bi: usize = 0;
    while (bi < n) : (ei += 1) {
        const chunk = @min(MAX_COALESCE_EXTENT_BLOCKS, n - bi);
        reqs[ei] = .{
            .block_id = base_lba + @as(u64, bi) * @as(u64, slab.ppb),
            .address = buf[bi * slab.disk_blk_bytes ..].ptr,
            .len = @intCast(chunk * slab.disk_blk_bytes),
        };
        bi += chunk;
    }

    const st0 = crt.monotonicNs();
    try self.pool.submitJob(&self.reloc_job, reqs, results, .write);
    self.counters.io_submit_ns += crt.monotonicNs() -| st0;
    self.counters.ssd_writes += @as(u64, n) * @as(u64, slab.ppb);
    self.counters.bytes_written += total_bytes;
    self.counters.async_issues += 1;
    meta.relocate_count += 1;
    self.pending_relocate = .{
        .history_id = history_id,
        .layer = layer,
        .generation = cur_gen,
        .keys = keys,
        .new_lbas = new_lbas,
        .buf = buf,
        .requests = reqs,
        .results = results,
        .bytes_total = total_bytes,
    };
}

/// Auto-discover the next paged (`!all_resident`) layer for `history_id` (wrapping around).
pub fn findNextPagedLayerLocked(self: *const MFlashKvPager, history_id: u32, cur_layer: u16) ?u16 {
    var best_after: ?u16 = null;
    var best_wrap: ?u16 = null;
    var it = self.layers.iterator();
    while (it.next()) |e| {
        const lk = e.key_ptr.*;
        if (lk.history_id != history_id or lk.layer == cur_layer) continue;
        const m = e.value_ptr;
        if (m.all_resident or m.spilled_blocks == 0 or m.last_selected.items.len == 0) continue;
        if (lk.layer > cur_layer) {
            if (best_after == null or lk.layer < best_after.?) best_after = lk.layer;
        } else {
            if (best_wrap == null or lk.layer < best_wrap.?) best_wrap = lk.layer;
        }
    }
    return best_after orelse best_wrap;
}

pub fn reconcileResidencyAfterEvictionsLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
    if (slab.planner.stats.evictions == slab.last_seen_evictions) return;
    slab.last_seen_evictions = slab.planner.stats.evictions;

    var it = self.layers.iterator();
    while (it.next()) |e| {
        const meta = e.value_ptr;
        if (!meta.all_resident) continue;
        const lk = e.key_ptr.*;
        const cur_gen = slab.planner.currentGeneration(lk.history_id);
        if (meta.host_lut.items.len < meta.spilled_blocks) {
            meta.all_resident = false;
            meta.freeGpuLut();
            continue;
        }
        var still_all = true;
        for (meta.host_lut.items[0..meta.spilled_blocks], 0..) |slot_i32, bid| {
            if (slot_i32 < 0) {
                still_all = false;
                break;
            }
            const slot_u32: u32 = @intCast(slot_i32);
            if (slot_u32 >= slab.block_cap) {
                still_all = false;
                break;
            }
            const m = &slab.planner.meta[slot_u32];
            if (!m.occupied or
                m.key.history_id != lk.history_id or
                m.key.layer != lk.layer or
                m.key.block_id != @as(u32, @intCast(bid)) or
                m.key.generation != cur_gen)
            {
                still_all = false;
                break;
            }
        }
        if (!still_all) {
            meta.all_resident = false;
            meta.freeGpuLut();
        }
    }
    self.refreshPlannerResidencyLocked(slab);
}
/// Pack completed historical KV blocks `[first_block .. end_block)` into 4 KiB pages and persist
/// them to NVMe via `MFlashStore`. `k` and `v` hold rows starting at absolute token `kv_base_tokens`.
pub fn spillCompletedBlocks(
    self: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    block_tokens: u32,
    first_block: u32,
    end_block: u32,
    kv_base_tokens: usize,
    install_hot: bool,
    s: mlx.mlx_stream,
) !u32 {
    if (end_block <= first_block or block_tokens == 0) return 0;
    if (k.ctx == null or v.ctx == null) return error.InvalidInput;
    if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return error.InvalidRank;

    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    if (ks[0] != 1 or vs[0] != 1 or ks[1] != vs[1] or ks[2] != vs[2]) return error.ShapeMismatch;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return error.DtypeMismatch;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = block_tokens,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };
    const elem_bytes = try geom.elemBytes();
    const k_head_bytes = try geom.kHeadBytes();
    const v_head_bytes = try geom.vHeadBytes();
    const k_blk_bytes = try geom.kBytes();
    const ppb = try geom.pagesPerBlock();

    const start_abs: usize = @as(usize, first_block) * @as(usize, block_tokens);
    const end_abs: usize = @as(usize, end_block) * @as(usize, block_tokens);
    const local_len: usize = @intCast(ks[2]);
    if (start_abs < kv_base_tokens or end_abs - kv_base_tokens > local_len) return error.RangeOutOfBounds;
    const rel_start: c_int = @intCast(start_abs - kv_base_tokens);
    const rel_end: c_int = @intCast(end_abs - kv_base_tokens);
    const span_tokens: usize = @intCast(rel_end - rel_start);

    // Slice ONLY the newly completed blocks before materializing to host bytes.
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var k_span = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_span);
    var v_span = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_span);
    if (rel_start == 0 and rel_end == ks[2]) {
        try mlx.check(mlx.mlx_contiguous(&k_span, k, false, s));
        try mlx.check(mlx.mlx_contiguous(&v_span, v, false, s));
    } else {
        var k_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_sl);
        var v_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_sl);
        try mlx.check(mlx.mlx_slice(&k_sl, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &strides, 4, s));
        try mlx.check(mlx.mlx_slice(&v_sl, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &strides, 4, s));
        try mlx.check(mlx.mlx_contiguous(&k_span, k_sl, false, s));
        try mlx.check(mlx.mlx_contiguous(&v_span, v_sl, false, s));
    }

    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    _ = mlx.mlx_vector_array_append_value(ev, k_span);
    _ = mlx.mlx_vector_array_append_value(ev, v_span);
    try mlx.check(mlx.mlx_eval(ev));

    const k_raw = mlx.mlx_array_data_uint8(k_span) orelse return error.UnreadableArray;
    const v_raw = mlx.mlx_array_data_uint8(v_span) orelse return error.UnreadableArray;

    const n_blocks: usize = end_block - first_block;
    const total_pages: usize = n_blocks * ppb;
    const disk_blk_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;
    const k_row_bytes: usize = @as(usize, geom.head_dim) * elem_bytes;
    const v_row_bytes: usize = @as(usize, geom.v_head_dim) * elem_bytes;

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);

    _ = self.finishPendingPrefetchLocked(s);
    self.finishPendingWriteLocked();
    const slab = try self.ensureSlabLocked(geom, s);
    const lk: LayerKey = .{ .history_id = history_id, .layer = layer };
    const gop = try self.layers.getOrPut(self.allocator, lk);
    if (!gop.found_existing) gop.value_ptr.* = .{};
    const meta = gop.value_ptr;

    const cur_gen = slab.planner.currentGeneration(history_id);
    const hot_start_rel: usize = if (!install_hot)
        n_blocks
    else if (n_blocks <= slab.block_cap)
        0
    else
        n_blocks - slab.block_cap;

    if (hot_start_rel > 0) {
        meta.all_resident = false;
        meta.freeGpuLut();
    }
    if (meta.all_resident or self.async_gpu_lut) {
        if (meta.host_lut.items.len < end_block) {
            const old_len = meta.host_lut.items.len;
            try meta.host_lut.resize(self.allocator, end_block);
            @memset(meta.host_lut.items[old_len..end_block], -1);
            meta.lut_dirty = true;
        }
    }

    // Cold blocks `[0 .. hot_start_rel)` are not kept in `gpu_slab` so they MUST be written to NVMe.
    // Hot blocks `[hot_start_rel .. n_blocks)` are installed straight into `gpu_slab` with
    // `slot_dirty = true` — ZERO CPU pack and ZERO NVMe writes unless/until evicted!
    const n_cold: usize = hot_start_rel;
    var dirty_evict_lbas: std.ArrayList(u64) = .empty;
    defer dirty_evict_lbas.deinit(self.allocator);
    var dirty_evict_bytes: std.ArrayList(u8) = .empty;
    defer dirty_evict_bytes.deinit(self.allocator);

    // Cold initial bulk spill warm-up: while persisting all `n_blocks` cleanly to NVMe
    // (`slot_dirty = false`, zero decode-time dirty writebacks), pre-install sink blocks
    // `[0..32)` on chunk 0 and the ACTUAL trailing prompt blocks on the final chunk into
    // free `gpu_slab` slots (~8% of slab per layer) so Token 1 starts warm even for 512K-1M!
    const is_prompt_tail = (end_abs + 64 >= kv_base_tokens + local_len);
    const do_clean_warmup = (!install_hot and (first_block == 0 or is_prompt_tail) and n_blocks > 64 and slab.block_cap >= 256);
    const warm_total: usize = if (do_clean_warmup) @min(n_blocks, @as(usize, slab.block_cap) / 12) else 0;
    const warm_sinks: usize = if (do_clean_warmup and first_block == 0 and warm_total > 32) 32 else 0;
    const warm_recent_start: usize = if (do_clean_warmup and is_prompt_tail and warm_total > warm_sinks) n_blocks - (warm_total - warm_sinks) else n_blocks;
    const warm_free_floor: usize = @as(usize, slab.block_cap) / 10;

    // Advance planner sequence so hot-install never collides with the previous layer's plan_seq.
    if (hot_start_rel < n_blocks or warm_total > 0) slab.planner.plan_seq += 1;
    var synced_gpu = false;
    for (0..n_blocks) |b_rel| {
        const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
        const key: BlockKey = .{
            .history_id = history_id,
            .layer = layer,
            .block_id = logical_bid,
            .generation = cur_gen,
        };
        _ = try slab.getOrAllocLba(self.allocator, key);
        if (b_rel >= hot_start_rel) {
            const inst = try slab.planner.installWarmupBlock(key);
            // If installing this hot block evicted an older LIVE DIRTY slot, capture its bytes
            // from `slab` BEFORE overwriting `inst.slot_idx`!
            if (inst.evicted_key) |ev_key| {
                if (slab.slot_dirty[inst.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                    const ev_lba = try slab.getOrAllocLba(self.allocator, ev_key);
                    try dirty_evict_lbas.append(self.allocator, ev_lba);
                    const old_len = dirty_evict_bytes.items.len;
                    try dirty_evict_bytes.resize(self.allocator, old_len + disk_blk_bytes);
                    slab.packSlotToFlat(inst.slot_idx, dirty_evict_bytes.items[old_len .. old_len + disk_blk_bytes]);
                }
            }
            if (inst.reused_slot) {
                self.ensureGpuReadersDoneLocked(s, &synced_gpu);
            }
            if (inst.evicted_key) |ev_key| {
                self.invalidateEvictedLutEntryLocked(slab, ev_key, synced_gpu or self.allPendingAttendsAvailableLocked());
            }
            slab.writeSlotFromHostSpan(inst.slot_idx, k_raw, v_raw, span_tokens, b_rel);
            slab.slot_dirty[inst.slot_idx] = true;
            if ((meta.all_resident or self.async_gpu_lut) and logical_bid < meta.host_lut.items.len) {
                meta.host_lut.items[logical_bid] = @intCast(inst.slot_idx);
                meta.lut_dirty = true;
                meta.lut_dirty_count +|= 1;
            }
        } else if (do_clean_warmup and (b_rel < warm_sinks or b_rel >= warm_recent_start) and
            slab.planner.free_list.items.len > warm_free_floor)
        {
            const inst = try slab.planner.installWarmupBlock(key);
            if (inst.reused_slot) self.ensureGpuReadersDoneLocked(s, &synced_gpu);
            if (inst.evicted_key) |ev_key| {
                self.invalidateEvictedLutEntryLocked(slab, ev_key, synced_gpu or self.allPendingAttendsAvailableLocked());
            }
            slab.writeSlotFromHostSpan(inst.slot_idx, k_raw, v_raw, span_tokens, b_rel);
            slab.slot_dirty[inst.slot_idx] = false;
            if (self.async_gpu_lut and logical_bid < meta.host_lut.items.len) {
                meta.host_lut.items[logical_bid] = @intCast(inst.slot_idx);
                meta.lut_dirty = true;
                meta.lut_dirty_count +|= 1;
            }
        } else if (slab.planner.map.get(key)) |existing_slot| {
            const m = &slab.planner.meta[existing_slot];
            if (m.occupied and std.meta.eql(m.key, key)) {
                self.ensureGpuReadersDoneLocked(s, &synced_gpu);
                slab.writeSlotFromHostSpan(existing_slot, k_raw, v_raw, span_tokens, b_rel);
                slab.slot_dirty[existing_slot] = false;
            }
        }
    }

    meta.spilled_blocks = @max(meta.spilled_blocks, end_block);
    meta.pages_per_block = ppb;
    meta.block_tokens = block_tokens;
    meta.h_kv = geom.h_kv;
    meta.head_dim = geom.head_dim;
    meta.v_head_dim = geom.v_head_dim;
    meta.dtype = geom.dtype;

    self.reconcileResidencyAfterEvictionsLocked(slab);
    self.refreshPlannerResidencyLocked(slab);

    const n_dirty_wb = dirty_evict_lbas.items.len;
    const total_write_blocks = n_cold + n_dirty_wb;
    if (total_write_blocks > 0) {
        const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), total_write_blocks * disk_blk_bytes);
        var buf_owned = true;
        defer if (buf_owned) self.allocator.free(buf);
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, total_write_blocks);
        var reqs_owned = true;
        defer if (reqs_owned) self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, total_write_blocks);
        var results_owned = true;
        defer if (results_owned) self.allocator.free(results);

        for (0..n_cold) |b_rel| {
            const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
            const key: BlockKey = .{
                .history_id = history_id,
                .layer = layer,
                .block_id = logical_bid,
                .generation = cur_gen,
            };
            const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
            const blk_flat = buf[b_rel * disk_blk_bytes .. (b_rel + 1) * disk_blk_bytes];
            @memset(blk_flat, 0);
            for (0..geom.h_kv) |h| {
                const k_src_off = (h * span_tokens + b_rel * block_tokens) * k_row_bytes;
                const k_dst_off = h * k_head_bytes;
                @memcpy(blk_flat[k_dst_off .. k_dst_off + k_head_bytes], k_raw[k_src_off .. k_src_off + k_head_bytes]);

                const v_src_off = (h * span_tokens + b_rel * block_tokens) * v_row_bytes;
                const v_dst_off = k_blk_bytes + h * v_head_bytes;
                @memcpy(blk_flat[v_dst_off .. v_dst_off + v_head_bytes], v_raw[v_src_off .. v_src_off + v_head_bytes]);
            }
            reqs[b_rel] = .{
                .block_id = lba,
                .address = blk_flat.ptr,
                .len = @intCast(disk_blk_bytes),
            };
        }
        for (0..n_dirty_wb) |di| {
            const dst_i = n_cold + di;
            const dst = buf[dst_i * disk_blk_bytes .. (dst_i + 1) * disk_blk_bytes];
            const src = dirty_evict_bytes.items[di * disk_blk_bytes .. (di + 1) * disk_blk_bytes];
            @memcpy(dst, src);
            reqs[dst_i] = .{
                .block_id = dirty_evict_lbas.items[di],
                .address = dst.ptr,
                .len = @intCast(disk_blk_bytes),
            };
        }

        const bytes_total: u64 = @as(u64, total_write_blocks) * @as(u64, disk_blk_bytes);
        const st0 = crt.monotonicNs();
        try self.pool.submitJob(&self.write_job, reqs, results, .write);
        self.counters.io_submit_ns += crt.monotonicNs() -| st0;
        self.counters.ssd_writes += @as(u64, total_write_blocks) * @as(u64, ppb);
        self.counters.bytes_written += bytes_total;
        self.counters.lazy_writebacks += n_dirty_wb;
        self.counters.async_issues += 1;
        // Overlap small write waves (e.g. decode-time dirty writebacks) asynchronously with GPU compute.
        if (n_cold == 0 or total_write_blocks <= 32) {
            self.pending_write = .{
                .buf = buf,
                .requests = reqs,
                .results = results,
                .bytes_total = bytes_total,
            };
            buf_owned = false;
            reqs_owned = false;
            results_owned = false;
        } else {
            const wt0 = crt.monotonicNs();
            self.pool.finishJob(&self.write_job);
            self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
            for (results) |st| {
                if (st.code != .success) return error.WriteFailed;
            }
        }
    }

    self.counters.blocks_spilled += n_blocks;
    self.counters.pages_spilled += total_pages;
    return @intCast(n_blocks);
}

/// Submit non-blocking speculative async NVMe prefetch for `predicted_block_ids` on `(history_id, layer)`.
/// Never mutates exact block selection: any wrong prediction is harmlessly ignored at gather time.
pub fn submitSpeculativePrefetch(
    self: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    predicted_block_ids: []const i32,
) !bool {
    if (predicted_block_ids.len == 0) return false;
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    return self.submitSpeculativePrefetchLocked(history_id, layer, predicted_block_ids);
}

/// Submit speculative async prefetch for `target_layer` using that layer's previous-step selected blocks.
pub fn submitSpeculativePrefetchFromHistory(
    self: *MFlashKvPager,
    history_id: u32,
    target_layer: u16,
) !bool {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    const meta = self.layers.get(.{ .history_id = history_id, .layer = target_layer }) orelse return false;
    if (meta.last_selected.items.len == 0 or meta.spilled_blocks == 0) return false;
    const copy = try self.allocator.dupe(i32, meta.last_selected.items);
    defer self.allocator.free(copy);
    return self.submitSpeculativePrefetchLocked(history_id, target_layer, copy);
}

pub fn submitSpeculativePrefetchLocked(
    self: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    predicted_block_ids: []const i32,
) !bool {
    const slab = if (self.gpu_slab) |*sl| sl else return false;
    const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return false;
    if (meta.all_resident or meta.spilled_blocks == 0 or slab.block_cap == 0) return false;

    // Single-pass build into `scratch_asks` + zero-alloc cold-miss detection: if every valid
    // predicted block is already resident in `gpu_slab`, skip draining writes and `planLayerEx`.
    const cur_gen = slab.planner.currentGeneration(history_id);
    self.scratch_asks.clearRetainingCapacity();
    try self.scratch_asks.ensureTotalCapacity(self.allocator, @min(predicted_block_ids.len, slab.block_cap));
    var has_cold_miss = false;
    for (predicted_block_ids) |raw_bid| {
        if (raw_bid < 0) continue;
        const bid: u32 = @intCast(raw_bid);
        if (bid >= meta.spilled_blocks) continue;
        if (self.scratch_asks.items.len >= slab.block_cap) break;
        const key: BlockKey = .{
            .history_id = history_id,
            .layer = layer,
            .block_id = bid,
            .generation = cur_gen,
        };
        const lba = slab.lookupLba(key) orelse continue;
        self.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = lba, .speculative = !slab.planner.thrashingActive() });
        if (!has_cold_miss) {
            if (slab.planner.map.get(key)) |slot_idx| {
                const m = &slab.planner.meta[slot_idx];
                if (m.occupied and std.meta.eql(m.key, key)) continue;
            }
            has_cold_miss = true;
        }
    }
    if (self.scratch_asks.items.len == 0 or !has_cold_miss) return false;

    self.finishPendingRelocateLocked(false);
    _ = self.finishPendingPrefetchLocked(null);
    self.finishPendingWriteLocked();
    const pt0 = crt.monotonicNs();
    var plan = try slab.planner.planLayerEx(self.scratch_asks.items, .{ .is_prefetch = true });
    self.counters.plan_ns += crt.monotonicNs() -| pt0;
    errdefer {
        slab.planner.rollbackMisses(plan.misses);
        plan.deinit(self.allocator);
    }
    self.reconcileResidencyAfterEvictionsLocked(slab);

    if (plan.misses.len == 0) {
        plan.deinit(self.allocator);
        return false;
    }

    // Flush any dirty evicted victims to NVMe BEFORE submitting the speculative NVMe read wave.
    var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
    errdefer dirty_wb.deinit(self.allocator);
    if (dirty_wb.n_blocks > 0) {
        try self.submitDirtyWritebackLocked(slab, &dirty_wb, true);
    }

    const st0 = crt.monotonicNs();
    const cplan = try buildCoalescedReadPlan(
        self.allocator,
        plan.misses,
        slab.ppb,
        slab.disk_blk_bytes,
        &self.spec_scratch,
        &self.spec_order,
        &self.spec_reqs,
        &self.spec_miss_offs,
        &self.spec_ranges,
    );
    try self.spec_results.resize(self.allocator, cplan.n_extents);
    const fused_unpack = self.canFuseSpecUnpackLocked(plan.misses, cplan.need_sync);
    if (fused_unpack) {
        self.spec_unpack_ctx = .{
            .slab = slab,
            .misses = plan.misses,
            .order = self.spec_order.items,
            .miss_offs = self.spec_miss_offs.items,
            .ranges = self.spec_ranges.items[0..cplan.n_extents],
            .scratch = self.spec_scratch,
        };
        try self.pool.submitJobWithPost(
            &self.spec_job,
            self.spec_reqs.items[0..cplan.n_extents],
            self.spec_results.items[0..cplan.n_extents],
            .read,
            FusedUnpackCtx.run,
            &self.spec_unpack_ctx,
        );
    } else {
        try self.pool.submitJob(&self.spec_job, self.spec_reqs.items[0..cplan.n_extents], self.spec_results.items[0..cplan.n_extents], .read);
    }
    self.counters.io_submit_ns += crt.monotonicNs() -| st0;

    self.pending_spec = .{
        .history_id = history_id,
        .layer = layer,
        .plan = plan,
        .n_extents = cplan.n_extents,
        .bytes_read = cplan.total_bytes,
        .need_sync = cplan.need_sync,
        .fused_unpack = fused_unpack,
    };
    self.counters.spec_prefetch_submitted += 1;
    self.counters.async_issues += 1;
    return true;
}

/// Await and settle any in-flight speculative NVMe prefetch wave safely.
pub fn cancelOrFinishPrefetch(self: *MFlashKvPager) void {
    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    _ = self.finishPendingPrefetchLocked(null);
}

/// Returns `true` if the GPU stream was synchronized (or verified idle) while unpacking prefetched slots.
pub fn finishPendingPrefetchLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream) bool {
    var synced_gpu = false;
    if (self.pending_spec) |*spec| {
        const was_ready = self.spec_job.isDone();
        if (was_ready) {
            self.counters.prefetch_ready += 1;
        } else {
            self.counters.prefetch_stall += 1;
        }
        const wt0 = crt.monotonicNs();
        self.pool.finishJob(&self.spec_job);
        self.counters.io_wait_ns += crt.monotonicNs() -| wt0;

        var io_errors: u32 = 0;
        for (self.spec_results.items[0..spec.n_extents]) |st| {
            if (st.code != .success) io_errors += 1;
        }
        self.counters.coalesced_runs += spec.n_extents;
        self.counters.batch_count += 1;
        self.counters.bytes_read += spec.bytes_read;

        if (self.gpu_slab) |*slab| {
            const miss_cnt = spec.plan.misses.len;
            self.counters.ssd_reads += @as(u64, miss_cnt) * @as(u64, slab.ppb);
            if (io_errors == 0 and miss_cnt > 0) {
                if (spec.fused_unpack) {
                    for (spec.plan.misses) |miss| {
                        slab.slot_dirty[miss.slot_idx] = false;
                        slab.planner.meta[miss.slot_idx].prefetched = true;
                    }
                } else {
                    if (spec.need_sync) {
                        self.ensureGpuReadersDoneLocked(s_opt, &synced_gpu);
                    }
                    const ut0 = crt.monotonicNs();
                    self.unpackMissesParallelLocked(slab, spec.plan.misses, self.spec_scratch, self.spec_miss_offs.items, true);
                    self.counters.unpack_ns += crt.monotonicNs() -| ut0;
                }
                if (self.async_gpu_lut) self.syncHostLutForMissesLocked(slab, spec.plan.misses, synced_gpu or self.allPendingAttendsAvailableLocked());
                self.counters.slab_fetch_bytes += @as(u64, miss_cnt) * @as(u64, slab.disk_blk_bytes);
            } else if (io_errors > 0 and miss_cnt > 0) {
                // Roll back failed speculative slot claims so stale bytes are never exposed as hits.
                rollbackAfterIoErrorLocked(
                    slab,
                    spec.plan.misses,
                    self.spec_results.items[0..spec.n_extents],
                    self.spec_order.items,
                    self.spec_ranges.items[0..spec.n_extents],
                    spec.fused_unpack,
                );
            }
        }
        spec.deinit(self.allocator);
        self.pending_spec = null;
    }
    return synced_gpu;
}

/// Resolve `block_ids` through `CachePlanner` (RAM slab hits + NVMe cold-miss fetches),
/// assemble compact `[1, h_kv, sel_tokens + tail_len, head_dim]` K/V arrays directly from
/// the ready RAM slab plus optional in-RAM incomplete tail, and return them for exact SDPA.
pub fn gatherSelectedBlocks(
    self: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    block_ids: []const i32,
    block_tokens: u32,
    h_kv: u32,
    head_dim: u32,
    v_head_dim: u32,
    dtype: mlx.mlx_dtype,
    tail_k: ?mlx.mlx_array,
    tail_v: ?mlx.mlx_array,
    s: mlx.mlx_stream,
) !GatheredKV {
    const geom: BlockGeometry = .{
        .h_kv = h_kv,
        .block_tokens = block_tokens,
        .head_dim = head_dim,
        .v_head_dim = v_head_dim,
        .dtype = dtype,
    };
    const elem_bytes = try geom.elemBytes();
    const tail_len: usize = if (tail_k) |tk| (if (tk.ctx != null) @intCast(mlx.getShape(tk)[2]) else 0) else 0;

    self.mutex.lockUncancelable(self.io);
    defer self.mutex.unlock(self.io);
    var synced_gpu = self.finishPendingPrefetchLocked(s);
    self.finishPendingWriteLocked();
    const slab = if (self.gpu_slab) |*sl| sl else return error.LayerNotSpilled;
    if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
    const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return error.LayerNotSpilled;
    const max_blocks_per_wave: usize = slab.block_cap;
    if (max_blocks_per_wave == 0) return error.SlabTooSmallForBlock;

    var valid_ids: std.ArrayList(u32) = .empty;
    defer valid_ids.deinit(self.allocator);
    try valid_ids.ensureTotalCapacity(self.allocator, block_ids.len);
    for (block_ids) |raw_bid| {
        if (raw_bid < 0) continue;
        const bid: u32 = @intCast(raw_bid);
        if (bid >= meta.spilled_blocks) continue;
        valid_ids.appendAssumeCapacity(bid);
    }

    meta.last_selected.clearRetainingCapacity();
    try meta.last_selected.ensureTotalCapacity(self.allocator, valid_ids.items.len);
    for (valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

    const n_sel = valid_ids.items.len;
    if (n_sel == 0) {
        if (tail_len > 0) {
            var k_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_out);
            var v_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v_out);
            try mlx.check(mlx.mlx_array_set(&k_out, tail_k.?));
            try mlx.check(mlx.mlx_array_set(&v_out, tail_v.?));
            return .{ .k = k_out, .v = v_out, .selected_blocks = 0, .tail_len = tail_len };
        }
        const k_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(head_dim) };
        const v_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(v_head_dim) };
        var k_empty = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_empty);
        var v_empty = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_empty);
        try mlx.check(mlx.mlx_zeros(&k_empty, &k_shape, 4, dtype, s));
        try mlx.check(mlx.mlx_zeros(&v_empty, &v_shape, 4, dtype, s));
        return .{ .k = k_empty, .v = v_empty, .selected_blocks = 0, .tail_len = 0 };
    }

    const sel_tokens = n_sel * @as(usize, block_tokens);
    const k_row_bytes: usize = @as(usize, head_dim) * elem_bytes;
    const v_row_bytes: usize = @as(usize, v_head_dim) * elem_bytes;
    const k_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * k_row_bytes);
    defer self.allocator.free(k_out_buf);
    const v_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * v_row_bytes);
    defer self.allocator.free(v_out_buf);

    var miss_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
    defer miss_blocks.deinit(self.allocator);
    var counted_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
    defer counted_blocks.deinit(self.allocator);

    var w_start: usize = 0;
    while (w_start < n_sel) {
        const w_end = @min(n_sel, w_start + max_blocks_per_wave);
        const chunk = valid_ids.items[w_start..w_end];
        const asks = try self.allocator.alloc(BlockAsk, chunk.len);
        defer self.allocator.free(asks);
        for (chunk, 0..) |bid, bi| {
            const key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
            const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
            asks[bi] = .{ .key = key, .ssd_block_id = lba };
        }

        var plan = try slab.planner.planLayer(asks);
        defer plan.deinit(self.allocator);
        self.reconcileResidencyAfterEvictionsLocked(slab);
        var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
        errdefer dirty_wb.deinit(self.allocator);
        try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
        try self.submitDirtyWritebackLocked(slab, &dirty_wb, false);
        self.counters.spec_prefetch_hits += plan.distinct_spec_hits;
        miss_blocks.clearRetainingCapacity();
        for (plan.misses) |miss| try miss_blocks.put(self.allocator, miss.key.block_id, {});

        for (chunk, 0..) |bid, bi| {
            const seen_gop = try counted_blocks.getOrPut(self.allocator, bid);
            if (!seen_gop.found_existing) {
                if (miss_blocks.contains(bid)) {
                    self.counters.misses += 1;
                } else {
                    self.counters.hits += 1;
                }
            }
            slab.copySlotToHostGather(plan.slots[bi], k_out_buf, v_out_buf, sel_tokens, w_start + bi);
        }
        w_start = w_end;
    }

    self.counters.fallback_gather_steps += 1;

    const k_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(head_dim) };
    const v_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(v_head_dim) };
    const k_sel = mlx.mlx_array_new_data(k_out_buf.ptr, &k_shape, 4, dtype);
    errdefer _ = mlx.mlx_array_free(k_sel);
    const v_sel = mlx.mlx_array_new_data(v_out_buf.ptr, &v_shape, 4, dtype);
    errdefer _ = mlx.mlx_array_free(v_sel);

    if (tail_len > 0) {
        const k_parts = [_]mlx.mlx_array{ k_sel, tail_k.? };
        const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        var k_final = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_final);
        try mlx.check(mlx.mlx_concatenate_axis(&k_final, k_vec, 2, s));

        const v_parts = [_]mlx.mlx_array{ v_sel, tail_v.? };
        const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        var v_final = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_final);
        try mlx.check(mlx.mlx_concatenate_axis(&v_final, v_vec, 2, s));

        _ = mlx.mlx_array_free(k_sel);
        _ = mlx.mlx_array_free(v_sel);
        return .{ .k = k_final, .v = v_final, .selected_blocks = n_sel, .tail_len = tail_len };
    }

    return .{ .k = k_sel, .v = v_sel, .selected_blocks = n_sel, .tail_len = 0 };
}

/// Unpack `misses` from `scratch` into `slab` in parallel across the warm `IoPool` workers
/// when the wave is large (>= 32 blocks), cutting GPU-coherent unified-memory unpack latency ~5x-8x.
pub fn unpackMissesParallelLocked(
    self: *MFlashKvPager,
    slab: *GpuBlockSlab,
    misses: []const mflash_planner.Miss,
    scratch: []const u8,
    miss_offs: []const usize,
    mark_prefetched: bool,
) void {
    if (misses.len < 128 or self.pool.links.len <= 1) {
        for (misses, 0..) |miss, mi| {
            const off = miss_offs[mi];
            const blk_slice = scratch[off .. off + slab.disk_blk_bytes];
            slab.unpackDiskBlockIntoSlot(miss.slot_idx, blk_slice);
            slab.slot_dirty[miss.slot_idx] = false;
            slab.planner.meta[miss.slot_idx].prefetched = mark_prefetched;
        }
        return;
    }
    const UnpackCtx = struct {
        slab: *GpuBlockSlab,
        misses: []const mflash_planner.Miss,
        scratch: []const u8,
        miss_offs: []const usize,
        chunk: usize,
        mark_prefetched: bool,

        fn run(raw: *anyopaque, ci: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            const lo = ci * c.chunk;
            const hi = @min(lo + c.chunk, c.misses.len);
            const dbb = c.slab.disk_blk_bytes;
            for (lo..hi) |mi| {
                const miss = c.misses[mi];
                const off = c.miss_offs[mi];
                c.slab.unpackDiskBlockIntoSlot(miss.slot_idx, c.scratch[off .. off + dbb]);
                c.slab.slot_dirty[miss.slot_idx] = false;
                c.slab.planner.meta[miss.slot_idx].prefetched = c.mark_prefetched;
            }
        }
    };
    const n_chunks: usize = @min(@as(usize, 8), (misses.len + 15) / 16);
    const chunk = (misses.len + n_chunks - 1) / n_chunks;
    var uctx: UnpackCtx = .{
        .slab = slab,
        .misses = misses,
        .scratch = scratch,
        .miss_offs = miss_offs,
        .chunk = chunk,
        .mark_prefetched = mark_prefetched,
    };
    self.pool.parallelRun(n_chunks, &uctx, UnpackCtx.run);
}

/// Fetch ONLY `misses` from NVMe via `IoPool` and unpack ONLY those blocks straight into `slab`.
/// Zero bytes copied and zero GPU syncs when `misses.len == 0` (warm RAM slab hit) or when
/// every miss claimed a fresh never-read free slot.
pub fn fetchPlanMissesIntoSlabLocked(
    self: *MFlashKvPager,
    slab: *GpuBlockSlab,
    misses: []mflash_planner.Miss,
    s: mlx.mlx_stream,
    synced_gpu: *bool,
) !void {
    if (misses.len == 0) return;

    const st0 = crt.monotonicNs();
    const cplan = try buildCoalescedReadPlan(
        self.allocator,
        misses,
        slab.ppb,
        slab.disk_blk_bytes,
        &slab.io_scratch,
        &self.scratch_order,
        &self.scratch_reqs,
        &self.scratch_miss_offs,
        &self.scratch_ranges,
    );
    try self.scratch_results.resize(self.allocator, cplan.n_extents);
    self.counters.io_submit_ns += crt.monotonicNs() -| st0;

    if (cplan.need_sync and self.fault_inject_read_failures == 0) {
        self.ensureGpuReadersDoneLocked(s, synced_gpu);
    }
    const fused_unpack = self.fault_inject_read_failures == 0 and (!cplan.need_sync or synced_gpu.*) and cplan.n_extents > 1;

    const wt0 = crt.monotonicNs();
    if (fused_unpack) {
        self.demand_unpack_ctx = .{
            .slab = slab,
            .misses = misses,
            .order = self.scratch_order.items,
            .miss_offs = self.scratch_miss_offs.items,
            .ranges = self.scratch_ranges.items[0..cplan.n_extents],
            .scratch = slab.io_scratch,
        };
        try self.pool.submitJobWithPost(
            &self.demand_job,
            self.scratch_reqs.items[0..cplan.n_extents],
            self.scratch_results.items[0..cplan.n_extents],
            .read,
            FusedUnpackCtx.run,
            &self.demand_unpack_ctx,
        );
        self.pool.finishJob(&self.demand_job);
    } else {
        try self.pool.readSync(self.scratch_reqs.items[0..cplan.n_extents], self.scratch_results.items[0..cplan.n_extents]);
    }
    self.counters.io_wait_ns += crt.monotonicNs() -| wt0;

    self.counters.ssd_reads += @as(u64, misses.len) * @as(u64, slab.ppb);
    self.counters.bytes_read += cplan.total_bytes;
    self.counters.coalesced_runs += cplan.n_extents;
    self.counters.batch_count += 1;

    if (self.fault_inject_read_failures > 0) {
        self.fault_inject_read_failures -= 1;
        slab.planner.rollbackMisses(misses);
        return error.NvmeReadFailed;
    }
    for (self.scratch_results.items[0..cplan.n_extents], 0..) |st, ei| {
        if (st.code != .success) {
            const req = self.scratch_reqs.items[ei];
            log.warn("[mflash-kv] NVMe read failed: extent={d}/{d} lba={d} len={d} code={s} errno={d} misses={d}\n", .{
                ei, cplan.n_extents, req.block_id, req.len, @tagName(st.code), st.errno_val, misses.len,
            });
            rollbackAfterIoErrorLocked(
                slab,
                misses,
                self.scratch_results.items[0..cplan.n_extents],
                self.scratch_order.items,
                self.scratch_ranges.items[0..cplan.n_extents],
                fused_unpack,
            );
            return error.NvmeReadFailed;
        }
    }

    if (fused_unpack) {
        for (misses) |miss| {
            slab.slot_dirty[miss.slot_idx] = false;
            slab.planner.meta[miss.slot_idx].prefetched = false;
        }
    } else {
        // Guarantee any prior GPU reader of evicted slots finished before overwriting unified memory.
        if (cplan.need_sync) {
            self.ensureGpuReadersDoneLocked(s, synced_gpu);
        }
        const ut0 = crt.monotonicNs();
        self.unpackMissesParallelLocked(slab, misses, slab.io_scratch, self.scratch_miss_offs.items, false);
        self.counters.unpack_ns += crt.monotonicNs() -| ut0;
    }
    self.counters.slab_fetch_bytes += @as(u64, misses.len) * @as(u64, slab.disk_blk_bytes);
    if (self.async_gpu_lut) self.syncHostLutForMissesLocked(slab, misses, synced_gpu.* or self.allPendingAttendsAvailableLocked());
}

pub fn patchGpuLutInPlace(meta: *LayerMeta, bid: u32, val: i32) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (meta.gpu_lut.ctx != null and mlx.arrayIsAvailable(meta.gpu_lut)) {
        const glen: usize = @intCast(mlx.getShape(meta.gpu_lut)[0]);
        if (bid < glen) {
            if (mlx.mlx_array_data_int32(meta.gpu_lut)) |gp| {
                @constCast(gp)[bid] = val;
                return true;
            }
        }
    }
    return false;
}

pub fn invalidateEvictedLutEntryLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey, gpu_idle: bool) void {
    if (ev_key.generation != slab.planner.currentGeneration(ev_key.history_id)) return;
    if (self.layers.getPtr(.{ .history_id = ev_key.history_id, .layer = ev_key.layer })) |ev_meta| {
        if (ev_key.block_id < ev_meta.host_lut.items.len) {
            ev_meta.host_lut.items[ev_key.block_id] = -1;
            if (ev_meta.gpu_lut.ctx != null) {
                if (!gpu_idle or !patchGpuLutInPlace(ev_meta, ev_key.block_id, -1)) {
                    ev_meta.lut_dirty = true;
                    ev_meta.lut_dirty_count +|= 1;
                    ev_meta.lut_has_stale_evict = true;
                }
            }
        }
    }
}

pub fn syncHostLutForMissesLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, misses: []const mflash_planner.Miss, gpu_idle: bool) void {
    for (misses) |miss| {
        if (miss.evicted_key) |ev_key| {
            self.invalidateEvictedLutEntryLocked(slab, ev_key, gpu_idle);
        }
        if (self.layers.getPtr(.{ .history_id = miss.key.history_id, .layer = miss.key.layer })) |dst_meta| {
            if (miss.key.block_id < dst_meta.host_lut.items.len) {
                const slot_i32: i32 = @intCast(miss.slot_idx);
                dst_meta.host_lut.items[miss.key.block_id] = slot_i32;
                if (!gpu_idle or !patchGpuLutInPlace(dst_meta, miss.key.block_id, slot_i32)) {
                    dst_meta.lut_dirty = true;
                    dst_meta.lut_dirty_count +|= 1;
                }
            }
        }
    }
}

pub fn allPendingAttendsAvailableLocked(self: *const MFlashKvPager) bool {
    for (self.pending_attends.items) |h| {
        if (h.ctx != null and !mlx.arrayIsAvailable(h)) return false;
    }
    return true;
}
