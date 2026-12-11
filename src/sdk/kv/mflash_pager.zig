//! Live SSD-paged active KV cache (`MFlashKvPager`): persistent unified-memory GPU block slab,
//! per-layer `gpu_lut` indirection, exact sync and opt-in approximate async GPU-LUT decode,
//! and per-model isolated global pager scopes (`--mflash-kv-ram`).

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("../../env.zig");
const log = @import("../util/log.zig");
const crt = @import("../util/crt.zig");
const Shared = @import("../util/shared.zig").Shared;
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
pub const mflash_slab = @import("mflash_slab.zig");
pub const mflash_spill = @import("mflash_spill.zig");
pub const mflash_dispatch = @import("mflash_dispatch.zig");

pub const BlockGeometry = mflash_slab.BlockGeometry;
pub const PagerStats = mflash_slab.PagerStats;
pub const GatheredKV = mflash_slab.GatheredKV;
pub const parseSizeBytes = mflash_slab.parseSizeBytes;
pub const configuredBackingDir = mflash_slab.configuredBackingDir;
pub const PagedGpuLutAttendFn = mflash_dispatch.PagedGpuLutAttendFn;
pub const SENTINEL_SLOT = mflash_slab.SENTINEL_SLOT;
pub const PagedVerifyView = mflash_dispatch.PagedVerifyView;
pub const attendCompact = mflash_dispatch.attendCompact;
pub const attendPagedSelection = mflash_dispatch.attendPagedSelection;
pub const attendPagedSelectionWithFastLut = mflash_dispatch.attendPagedSelectionWithFastLut;
pub const preparePagedVerify = mflash_dispatch.preparePagedVerify;
pub const qsaPagedDecodeWithFastLut = mflash_dispatch.qsaPagedDecodeWithFastLut;
pub const qsaPagedDecode = mflash_dispatch.qsaPagedDecode;
pub const canUseDirectSlabKernel = mflash_dispatch.canUseDirectSlabKernel;

pub const LayerKey = mflash_slab.LayerKey;
pub const LayerMeta = mflash_slab.LayerMeta;
pub const GpuBlockSlab = mflash_slab.GpuBlockSlab;
pub const PendingWrite = mflash_slab.PendingWrite;
pub const PendingRelocate = mflash_slab.PendingRelocate;
pub const DirtyWriteback = mflash_slab.DirtyWriteback;
pub const ExtentRange = mflash_slab.ExtentRange;
pub const FusedUnpackCtx = mflash_slab.FusedUnpackCtx;
pub const PendingSpec = mflash_slab.PendingSpec;
pub const CoalescedPlan = mflash_slab.CoalescedPlan;
const ensureDirExists = mflash_slab.ensureDirExists;
const currentPid = mflash_slab.currentPid;
const ensureAlignedBuf = mflash_slab.ensureAlignedBuf;
const buildCoalescedReadPlan = mflash_slab.buildCoalescedReadPlan;
const BlockKey = mflash_planner.BlockKey;
const BlockAsk = mflash_planner.BlockAsk;
const CachePlanner = mflash_planner.CachePlanner;
const BLOCK_BYTES = mflash_io.BLOCK_BYTES;
pub const DEFAULT_DECODE_SPILL_BATCH_TOKENS = mflash_slab.DEFAULT_DECODE_SPILL_BATCH_TOKENS;

pub const MFlashKvPager = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    backing_path: [:0]u8,
    extra_backing_paths: [][:0]u8 = &.{},
    ram_budget_bytes: u64,
    pool: mflash_io.IoPool,
    gpu_slab: ?GpuBlockSlab = null,
    last_gpu_stream: ?mlx.mlx_stream = null,
    /// Pending `attendPaged` outputs that may still read `slab.k`/`slab.v` on GPU (typically 0 or 1).
    pending_attends: std.ArrayList(mlx.mlx_array) = .empty,
    last_attend_plan_seq: u64 = 0,
    pending_attend_count: u32 = 0,
    next_history_id: u32 = 1,
    history_refs: std.AutoHashMapUnmanaged(u32, u32) = .{},
    layers: std.AutoHashMapUnmanaged(LayerKey, LayerMeta) = .{},
    pending_write: ?PendingWrite = null,
    write_job: mflash_io.IoJob = .{},
    pending_spec: ?PendingSpec = null,
    spec_job: mflash_io.IoJob = .{},
    spec_unpack_ctx: FusedUnpackCtx = .{},
    demand_job: mflash_io.IoJob = .{},
    demand_unpack_ctx: FusedUnpackCtx = .{},
    pending_relocate: ?PendingRelocate = null,
    reloc_job: mflash_io.IoJob = .{},
    counters: PagerStats = .{},
    last_resident_layers: u64 = 0,
    last_paged_layers: u64 = 0,
    /// Baseline stats snapshot at the start of the most recent history (for 1-line per-request summary).
    req_start_stats: PagerStats = .{},
    /// Decode-time deferred spill batch threshold in tokens (default 64).
    decode_spill_batch_tokens: u32 = DEFAULT_DECODE_SPILL_BATCH_TOKENS,
    /// Zero-stall async GPU-LUT mode (`--mflash-kv-async`): Token 1 runs exact sync; steady
    /// decode runs 100% async GPU-LUT (`-1` masked) while Dual-SSD RAID-0 backfills 1 round behind.
    async_gpu_lut: bool = false,
    /// Test-only fault-injection counter: forces the next N demand NVMe reads to fail cleanly.
    fault_inject_read_failures: u32 = 0,
    /// Reusable demand-path scratch buffers (held under `mutex`, zero steady-state heap churn).
    scratch_asks: std.ArrayList(BlockAsk) = .empty,
    scratch_valid_ids: std.ArrayList(u32) = .empty,
    scratch_sel_map: std.ArrayList(i32) = .empty,
    scratch_order: std.ArrayList(usize) = .empty,
    scratch_reqs: std.ArrayList(mflash_io.IoRequest) = .empty,
    scratch_results: std.ArrayList(mflash_io.IoStatus) = .empty,
    scratch_miss_offs: std.ArrayList(usize) = .empty,
    scratch_ranges: std.ArrayList(ExtentRange) = .empty,
    /// Reusable speculative-prefetch buffers (zero per-wave heap allocations in steady state).
    spec_scratch: []align(BLOCK_BYTES) u8 = &.{},
    spec_order: std.ArrayList(usize) = .empty,
    spec_reqs: std.ArrayList(mflash_io.IoRequest) = .empty,
    spec_results: std.ArrayList(mflash_io.IoStatus) = .empty,
    spec_miss_offs: std.ArrayList(usize) = .empty,
    spec_ranges: std.ArrayList(ExtentRange) = .empty,
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        backing_dir: []const u8,
        ram_budget_bytes: u64,
        queue_count: usize,
    ) !MFlashKvPager {
        if (ram_budget_bytes < BLOCK_BYTES) return error.InvalidCapacity;

        var dirs: std.ArrayList([]const u8) = .empty;
        defer dirs.deinit(allocator);
        var dit = std.mem.splitScalar(u8, backing_dir, ',');
        while (dit.next()) |raw_part| {
            const trimmed = std.mem.trimEnd(u8, std.mem.trim(u8, raw_part, " \t"), "/");
            if (trimmed.len > 0) {
                try ensureDirExists(allocator, trimmed);
                try dirs.append(allocator, trimmed);
            }
        }
        if (dirs.items.len == 0) return error.NoPrivateBackingDir;

        var rnd_bytes: [16]u8 = undefined;
        try io.randomSecure(&rnd_bytes);
        const rnd_hex = std.fmt.bytesToHex(rnd_bytes, .lower);
        const all_paths = try allocator.alloc([:0]u8, dirs.items.len);
        var built_paths: usize = 0;
        errdefer {
            for (all_paths[0..built_paths]) |p| {
                crt.unlink(p.ptr);
                allocator.free(p);
            }
            allocator.free(all_paths);
        }
        const path_slices = try allocator.alloc([]const u8, dirs.items.len);
        defer allocator.free(path_slices);
        for (dirs.items, 0..) |d, di| {
            all_paths[di] = if (dirs.items.len == 1)
                try std.fmt.allocPrintSentinel(allocator, "{s}/mflash-kv-{d}-{s}.bin", .{ d, currentPid(), rnd_hex }, 0)
            else
                try std.fmt.allocPrintSentinel(allocator, "{s}/mflash-kv-{d}-{s}-d{d}.bin", .{ d, currentPid(), rnd_hex, di }, 0);
            path_slices[di] = all_paths[di];
            built_paths = di + 1;
        }

        const queues = if (queue_count == 0) mflash_io.DEFAULT_QUEUES else queue_count;
        var pool = try mflash_io.IoPool.initMultiFile(allocator, io, path_slices, queues);
        errdefer pool.deinit();

        const primary_path = all_paths[0];
        var extra_paths: [][:0]u8 = &.{};
        if (all_paths.len > 1) {
            extra_paths = try allocator.dupe([:0]u8, all_paths[1..]);
        }
        allocator.free(all_paths);

        const is_async = env.one(.MLX_SERVE_MFLASH_KV_ASYNC);
        return .{
            .allocator = allocator,
            .io = io,
            .backing_path = primary_path,
            .extra_backing_paths = extra_paths,
            .ram_budget_bytes = ram_budget_bytes,
            .pool = pool,
            .decode_spill_batch_tokens = if (is_async) 512 else DEFAULT_DECODE_SPILL_BATCH_TOKENS,
            .async_gpu_lut = is_async,
        };
    }

    pub fn deinit(self: *MFlashKvPager) void {
        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        self.clearPendingAttendsLocked();
        self.pending_attends.deinit(self.allocator);
        if (self.gpu_slab) |*slab| slab.deinit(self.allocator);
        self.gpu_slab = null;
        self.pool.deinit();
        crt.unlink(self.backing_path.ptr);
        self.allocator.free(self.backing_path);
        for (self.extra_backing_paths) |ep| {
            crt.unlink(ep.ptr);
            self.allocator.free(ep);
        }
        if (self.extra_backing_paths.len > 0) self.allocator.free(self.extra_backing_paths);
        self.extra_backing_paths = &.{};

        var it = self.layers.valueIterator();
        while (it.next()) |meta| meta.deinit(self.allocator);
        self.layers.deinit(self.allocator);
        self.scratch_asks.deinit(self.allocator);
        self.scratch_valid_ids.deinit(self.allocator);
        self.scratch_sel_map.deinit(self.allocator);
        self.scratch_order.deinit(self.allocator);
        self.scratch_reqs.deinit(self.allocator);
        self.scratch_results.deinit(self.allocator);
        self.scratch_miss_offs.deinit(self.allocator);
        self.scratch_ranges.deinit(self.allocator);
        if (self.spec_scratch.len > 0) self.allocator.free(self.spec_scratch);
        self.spec_scratch = &.{};
        self.spec_order.deinit(self.allocator);
        self.spec_reqs.deinit(self.allocator);
        self.spec_results.deinit(self.allocator);
        self.spec_miss_offs.deinit(self.allocator);
        self.spec_ranges.deinit(self.allocator);
        self.history_refs.deinit(self.allocator);
    }

    pub fn allocHistory(self: *MFlashKvPager) !u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        // Process-global monotonic ID so concurrent per-model pagers never collide on `history_id`.
        const gs = shared_state.get();
        var id = gs.next_global_history_id.fetchAdd(1, .monotonic);
        if (id == 0) id = gs.next_global_history_id.fetchAdd(1, .monotonic);
        try self.history_refs.put(self.allocator, id, 1);
        self.req_start_stats = self.snapshotStatsLocked();
        return id;
    }

    pub fn retainHistory(self: *MFlashKvPager, history_id: u32) !void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const gop = try self.history_refs.getOrPut(self.allocator, history_id);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* +| 1 else 2;
    }

    pub fn releaseHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        var should_invalidate = false;
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.history_refs.getPtr(history_id)) |rc| {
                if (rc.* > 1) {
                    rc.* -= 1;
                } else {
                    _ = self.history_refs.remove(history_id);
                    should_invalidate = true;
                }
            } else {
                should_invalidate = true;
            }
        }
        if (should_invalidate) self.invalidateHistory(history_id);
    }

    /// Demote `all_resident` residency protection for one specific history (called when saving
    /// an idle prefix-cache snapshot so live concurrent requests are never affected).
    pub fn demoteHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var changed = false;
        var it = self.layers.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id and e.value_ptr.all_resident) {
                e.value_ptr.all_resident = false;
                changed = true;
            }
        }
        if (changed) {
            if (self.gpu_slab) |*slab| self.refreshPlannerResidencyLocked(slab);
        }
    }

    /// Estimate the number of paged attention layers belonging to `history_id` (falls back to 10
    /// before the first spill registers all layers).
    pub fn estimatedLayerCount(self: *MFlashKvPager, history_id: u32) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var count: u64 = 0;
        var it = self.layers.keyIterator();
        while (it.next()) |k| {
            if (k.history_id == history_id) count += 1;
        }
        return if (count > 0) count else 10;
    }

    pub fn isHistoryShared(self: *MFlashKvPager, history_id: u32) bool {
        if (history_id == 0) return false;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return (self.history_refs.get(history_id) orelse 0) > 1;
    }

    /// Prepare an already-spilled history for a new warm turn after prefix-cache restore:
    /// drains any in-flight background I/O and resets `paged_steps = 0` so Token 1 of the
    /// follow-up turn fetches any brand-new needle blocks synchronously while reusing all
    /// warm `gpu_slab` slots and SSD LBAs (zero re-spill, 100% multi-turn needle recall!).
    pub fn resetAsyncWarmup(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingRelocateLocked(false);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        var it = self.layers.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                e.value_ptr.paged_steps = 0;
                e.value_ptr.async_steps = @max(e.value_ptr.async_steps, 32);
                e.value_ptr.freePendingAsyncBlocks();
            }
        }
    }

    pub fn invalidateHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        self.clearPendingAttendsLocked();
        const cur_st = self.snapshotStatsLocked();
        if (cur_st.resident_layers > 0 or cur_st.paged_layers > 0) {
            self.last_resident_layers = cur_st.resident_layers;
            self.last_paged_layers = cur_st.paged_layers;
        }
        const d_slab = cur_st.direct_slab_steps -| self.req_start_stats.direct_slab_steps;
        const d_lut = cur_st.gpu_lut_steps -| self.req_start_stats.gpu_lut_steps;
        const d_fb = cur_st.fallback_gather_steps -| self.req_start_stats.fallback_gather_steps;
        if (d_slab + d_lut + d_fb > 0) {
            const d_hits = cur_st.hits -| self.req_start_stats.hits;
            const d_misses = cur_st.misses -| self.req_start_stats.misses;
            const d_prot = cur_st.protected_hits -| self.req_start_stats.protected_hits;
            const d_bytes_r = cur_st.bytes_read -| self.req_start_stats.bytes_read;
            const d_runs = cur_st.coalesced_runs -| self.req_start_stats.coalesced_runs;
            const d_eval_ms = @as(f64, @floatFromInt(cur_st.gpu_eval_wait_ns -| self.req_start_stats.gpu_eval_wait_ns)) / 1e6;
            const d_wait_ms = @as(f64, @floatFromInt(cur_st.io_wait_ns -| self.req_start_stats.io_wait_ns)) / 1e6;
            const d_sync_ms = @as(f64, @floatFromInt(cur_st.gpu_sync_ns -| self.req_start_stats.gpu_sync_ns)) / 1e6;
            const d_unpack_ms = @as(f64, @floatFromInt(cur_st.unpack_ns -| self.req_start_stats.unpack_ns)) / 1e6;
            const d_ready = cur_st.prefetch_ready -| self.req_start_stats.prefetch_ready;
            const d_stall = cur_st.prefetch_stall -| self.req_start_stats.prefetch_stall;
            const d_reloc = cur_st.lba_relocations -| self.req_start_stats.lba_relocations;
            log.info(
                "[mflash-kv] req hist={d}: slab={d} lut={d} layers={d}p/{d}r hits={d}(prot={d}) misses={d} read={d:.1}MB runs={d} eval={d:.1}ms io_wait={d:.1}ms sync={d:.1}ms unpack={d:.1}ms pref={d}r/{d}s reloc={d}\n",
                .{
                    history_id,
                    d_slab,
                    d_lut,
                    cur_st.paged_layers,
                    cur_st.resident_layers,
                    d_hits,
                    d_prot,
                    d_misses,
                    @as(f64, @floatFromInt(d_bytes_r)) / (1024.0 * 1024.0),
                    d_runs,
                    d_eval_ms,
                    d_wait_ms,
                    d_sync_ms,
                    d_unpack_ms,
                    d_ready,
                    d_stall,
                    d_reloc,
                },
            );
        }

        if (self.gpu_slab) |*slab| {
            slab.releaseHistory(self.allocator, history_id) catch {};
        }

        var drop_layers: std.ArrayList(LayerKey) = .empty;
        defer drop_layers.deinit(self.allocator);
        var lit = self.layers.iterator();
        while (lit.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                drop_layers.append(self.allocator, e.key_ptr.*) catch {};
            }
        }
        for (drop_layers.items) |k| {
            if (self.layers.fetchRemove(k)) |removed| {
                var m = removed.value;
                m.deinit(self.allocator);
            }
        }

    }

    pub fn rewindLayer(self: *MFlashKvPager, history_id: u32, layer: u16, spilled_blocks: u32) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            if (spilled_blocks < meta.spilled_blocks) {
                meta.spilled_blocks = spilled_blocks;
                meta.last_selected.clearRetainingCapacity();
                if (meta.host_lut.items.len > spilled_blocks) {
                    meta.host_lut.shrinkRetainingCapacity(spilled_blocks);
                }
                meta.freeGpuLut();
            }
        }
    }

    pub fn spilledBlocks(self: *MFlashKvPager, history_id: u32, layer: u16) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return 0;
        return meta.spilled_blocks;
    }

    /// True when ALL `total_layers` layers' initial `n_blocks` (plus any live resident blocks)
    /// fit inside `gpu_slab` without eviction. Prevents early layers from hoarding dirty cold
    /// blocks on overcommitted contexts (e.g. 1-2 GiB slab on a 5.6 GiB 256K context).
    pub fn canInstallAllLayersWithoutEviction(self: *MFlashKvPager, n_blocks: u32, total_layers: u32, geom: BlockGeometry) bool {
        const layers_u64: u64 = @max(@as(u64, 1), @as(u64, total_layers));
        const total_need: u64 = @as(u64, n_blocks) * layers_u64;
        if (total_need > std.math.maxInt(u32)) return false;
        const ppb = geom.pagesPerBlock() catch return false;
        const disk_blk_bytes: u64 = @as(u64, ppb) * BLOCK_BYTES;
        const cap_u64 = self.ram_budget_bytes / disk_blk_bytes;
        if (total_need > cap_u64) return false;
        return self.canInstallWithoutEviction(n_blocks, geom);
    }

    /// True when `n_blocks` new logical blocks of `geom` can be installed hot in `gpu_slab`
    /// without evicting any live resident block from any active history/layer.
    pub fn canInstallWithoutEviction(self: *MFlashKvPager, n_blocks: u32, geom: BlockGeometry) bool {
        const ppb = geom.pagesPerBlock() catch return false;
        const disk_blk_bytes: u64 = @as(u64, ppb) * BLOCK_BYTES;
        const cap_u64 = self.ram_budget_bytes / disk_blk_bytes;
        if (cap_u64 == 0) return false;
        const cap: u32 = @intCast(@min(cap_u64, @as(u64, std.math.maxInt(u32))));

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return false;
            if (slab.planner.free_list.items.len >= n_blocks) return true;
            var live_slots: u64 = 0;
            for (slab.planner.meta) |m| {
                if (m.occupied and m.key.generation == slab.planner.currentGeneration(m.key.history_id)) {
                    live_slots += 1;
                }
            }
            const avail: u64 = @as(u64, slab.block_cap) -| live_slots;
            return @as(u64, n_blocks) <= avail;
        }
        return @as(u64, n_blocks) <= cap;
    }

    pub fn ensureSlabLocked(self: *MFlashKvPager, geom: BlockGeometry, s: mlx.mlx_stream) !*GpuBlockSlab {
        if (mlx.streamIsGpu(s)) self.last_gpu_stream = s;
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
            return slab;
        }
        self.gpu_slab = try GpuBlockSlab.init(self.allocator, geom, self.ram_budget_bytes, s);
        return &self.gpu_slab.?;
    }

    pub fn finishPendingWriteLocked(self: *MFlashKvPager) void {
        if (self.pending_write) |*pw| {
            const wt0 = crt.monotonicNs();
            self.pool.finishJob(&self.write_job);
            self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
            pw.deinit(self.allocator);
            self.pending_write = null;
        }
    }

    pub fn finishPendingRelocateLocked(self: *MFlashKvPager, wait: bool) void {
        if (self.pending_relocate) |*rel| {
            if (!wait and !self.reloc_job.isDone()) return;
            if (wait) self.pool.finishJob(&self.reloc_job);
            var all_ok = true;
            for (rel.results) |st| {
                if (st.code != .success) {
                    all_ok = false;
                    break;
                }
            }
            if (self.gpu_slab) |*slab| {
                if (all_ok and slab.planner.currentGeneration(rel.history_id) == rel.generation) {
                    for (rel.keys, rel.new_lbas) |k, new_lba| {
                        if (slab.lba_map.getPtr(k)) |slot_lba| {
                            const old_lba = slot_lba.*;
                            slot_lba.* = new_lba;
                            slab.free_lbas.append(self.allocator, old_lba) catch {};
                        } else {
                            slab.free_lbas.append(self.allocator, new_lba) catch {};
                        }
                    }
                    self.counters.lba_relocations += rel.keys.len;
                } else {
                    for (rel.new_lbas) |new_lba| {
                        slab.free_lbas.append(self.allocator, new_lba) catch {};
                    }
                }
            }
            rel.deinit(self.allocator);
            self.pending_relocate = null;
        }
    }

    pub fn clearPendingAttendsLocked(self: *MFlashKvPager) void {
        for (self.pending_attends.items) |h| {
            if (h.ctx != null) _ = mlx.mlx_array_free(h);
        }
        self.pending_attends.clearRetainingCapacity();
        self.last_attend_plan_seq = 0;
        self.pending_attend_count = 0;
    }

    pub fn recordAttendOutLocked(self: *MFlashKvPager, out: mlx.mlx_array, plan_seq: u64) void {
        // Prune any prior outputs that already completed on GPU so steady-state length stays 1.
        var write_i: usize = 0;
        for (self.pending_attends.items) |h| {
            if (h.ctx != null and !mlx.arrayIsAvailable(h)) {
                self.pending_attends.items[write_i] = h;
                write_i += 1;
            } else if (h.ctx != null) {
                _ = mlx.mlx_array_free(h);
            }
        }
        self.pending_attends.shrinkRetainingCapacity(write_i);

        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, out);
        self.pending_attends.append(self.allocator, h) catch {
            _ = mlx.mlx_array_eval(h);
            _ = mlx.mlx_array_free(h);
        };
        self.last_attend_plan_seq = plan_seq;
        self.pending_attend_count = @intCast(self.pending_attends.items.len);
    }
    /// True when speculative prefetch workers can safely fuse `pread + unpack` directly into
    /// `slab.k`/`slab.v` while GPU runs the current layer's attention + MoE + intervening GDN layers.
    pub fn canFuseSpecUnpackLocked(
        self: *const MFlashKvPager,
        misses: []const mflash_planner.Miss,
        need_sync: bool,
    ) bool {
        if (self.fault_inject_read_failures > 0) return false;
        if (!need_sync or self.pending_attend_count == 0) return true;
        if (self.pending_attend_count > 1) return false;
        for (misses) |miss| {
            if (miss.reused_slot and miss.evicted_last_plan_seq >= self.last_attend_plan_seq) {
                return false;
            }
        }
        return true;
    }

    pub fn rollbackAfterIoErrorLocked(
        slab: *GpuBlockSlab,
        misses: []mflash_planner.Miss,
        results: []const mflash_io.IoStatus,
        order: []const usize,
        ranges: []const ExtentRange,
        fused_unpack: bool,
    ) void {
        if (fused_unpack) {
            // Any extent that already succeeded overwrote its slots in `slab`; release those
            // slots to `free_list` rather than restoring overwritten victim metadata as a hit.
            for (ranges, 0..) |r, ei| {
                if (ei < results.len and results[ei].code == .success) {
                    for (order[r.start..r.end]) |mi| {
                        misses[mi].evicted_key = null;
                    }
                }
            }
        }
        slab.planner.rollbackMisses(misses);
    }

    pub fn triggerNextLayerPrefetchLocked(
        self: *MFlashKvPager,
        slab: *const GpuBlockSlab,
        meta: *const LayerMeta,
        history_id: u32,
        layer: u16,
        next_prefetch_layer: ?u16,
    ) void {
        const cand = next_prefetch_layer orelse return;
        var target_prefetch: ?u16 = null;
        if (self.layers.get(.{ .history_id = history_id, .layer = cand })) |cand_meta| {
            if (!cand_meta.all_resident and cand_meta.spilled_blocks > 0) {
                target_prefetch = cand;
            }
        }
        if (target_prefetch == null) {
            target_prefetch = self.findNextPagedLayerLocked(history_id, layer);
        }
        if (target_prefetch) |next_l| {
            if (self.layers.get(.{ .history_id = history_id, .layer = next_l })) |next_meta| {
                const use_cross_layer = next_l > layer and !slab.planner.thrashingActive() and meta.last_selected.items.len > 0;
                const hint = if (use_cross_layer) meta.last_selected.items else next_meta.last_selected.items;
                if (hint.len > 0) {
                    _ = self.submitSpeculativePrefetchLocked(history_id, next_l, hint) catch false;
                }
            }
        }
    }
    /// Guarantee all prior GPU readers of `slab.k`/`slab.v` have finished before overwriting
    /// reused slab slots. Elides `mlx_synchronize(s)` when the single pending `attendPaged`
    /// output is already available (standard decode after `mlx_array_eval(blocks)`).
    pub fn ensureGpuReadersDoneLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream, synced_gpu: *bool) void {
        _ = s_opt;
        if (synced_gpu.*) return;
        if (self.pending_attends.items.len == 0) {
            self.pending_attend_count = 0;
            synced_gpu.* = true;
            return;
        }
        var to_eval_buf: [16]mlx.mlx_array = undefined;
        var n_eval: usize = 0;
        for (self.pending_attends.items) |h| {
            if (h.ctx != null and !mlx.arrayIsAvailable(h)) {
                if (n_eval < to_eval_buf.len) {
                    to_eval_buf[n_eval] = h;
                    n_eval += 1;
                } else {
                    const t0 = crt.monotonicNs();
                    _ = mlx.mlx_array_eval(h);
                    self.counters.gpu_sync_ns += crt.monotonicNs() -| t0;
                    self.counters.syncs_count += 1;
                }
            }
        }
        if (n_eval > 0) {
            const t0 = crt.monotonicNs();
            const vec = mlx.mlx_vector_array_new_data(&to_eval_buf, n_eval);
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_eval(vec);
            self.counters.gpu_sync_ns += crt.monotonicNs() -| t0;
            self.counters.syncs_count += 1;
        }
        self.clearPendingAttendsLocked();
        synced_gpu.* = true;
    }

    /// True iff `attendPagedSelection` on `(history_id, layer)` at `total_kv` tokens will execute a
    /// synchronous host `mlx_eval` (either a spill or a non-resident block-ID read). Callers with a
    /// deferred host-filled leaf (e.g. Qwen 4 `ctx.ple_pending` with `!pp.gpu`) MUST flush it before
    /// calling `attendPagedSelection` whenever this returns `true`, and may skip flushing when `false`
    /// (preserving 100% async GPU execution on the resident GPU-LUT fast path).
    pub fn willEvalHost(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        total_kv: usize,
        block_tokens: u32,
        caller_spilled_blocks: u32,
    ) bool {
        if (block_tokens == 0) return false;
        const nb: u32 = @intCast(total_kv / block_tokens);
        if (nb == 0) return false;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return true;
        const prev_spilled = @min(caller_spilled_blocks, meta.spilled_blocks);
        const batch_tokens: u32 = @max(self.decode_spill_batch_tokens, block_tokens);
        const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / block_tokens);
        if (prev_spilled == 0 or nb >= prev_spilled + batch_blocks) return true;
        if (self.async_gpu_lut and meta.paged_steps >= 1 and prev_spilled >= 8 and meta.host_lut.items.len >= prev_spilled) return false;
        if (!meta.all_resident or prev_spilled < 8 or meta.host_lut.items.len < prev_spilled) return true;
        return false;
    }

    /// Pre-upload `gpu_lut` for an already-resident layer (called at end-of-prefill so MTP
    /// Round 0 starts with zero LUT-build jitter).
    pub fn prewarmResidentGpuLut(self: *MFlashKvPager, history_id: u32, layer: u16) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return;
        const spilled = meta.spilled_blocks;
        if (!meta.all_resident or spilled < 8 or meta.host_lut.items.len < spilled) return;
        const lut_was_dirty = meta.lut_dirty or meta.gpu_lut.ctx == null or mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled));
        _ = meta.ensureGpuLut(spilled) catch return;
        if (lut_was_dirty) self.counters.lut_rebuilds += 1;
    }

    pub fn noteLayerKb(self: *MFlashKvPager, history_id: u32, layer: u16, kb: u32) void {
        if (kb == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            meta.last_kb = kb;
        } else {
            const gop = self.layers.getOrPut(self.allocator, .{ .history_id = history_id, .layer = layer }) catch return;
            if (!gop.found_existing) gop.value_ptr.* = .{};
            gop.value_ptr.last_kb = kb;
        }
    }

    pub fn refreshPlannerResidencyLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
        var non_res_layers: u64 = 0;
        var res_slots: u64 = 0;
        var kb_ref: u32 = 0;
        var it0 = self.layers.iterator();
        while (it0.next()) |e| {
            const m = e.value_ptr;
            if (m.last_kb > kb_ref) kb_ref = m.last_kb;
            if (m.last_selected.items.len > kb_ref) kb_ref = @intCast(m.last_selected.items.len);
            if (m.spilled_blocks == 0) continue;
            if (m.all_resident) {
                res_slots += m.spilled_blocks;
            } else {
                non_res_layers += 1;
            }
        }

        // Resident-layer fairness guard: when any layer is paged, never let oversized resident
        // layers (`spilled_blocks > 4 * kb`, i.e. >75% cold unused blocks like 563 MiB @ 256K)
        // hoard cold blocks and starve the shared hot LRU pool.
        if (non_res_layers > 0 and res_slots > 0 and kb_ref > 0) {
            const cold_hoard_limit: u64 = @as(u64, kb_ref) * 4;
            var it_hoard = self.layers.iterator();
            while (it_hoard.next()) |e| {
                const m = e.value_ptr;
                if (m.all_resident and m.spilled_blocks > cold_hoard_limit) {
                    m.all_resident = false;
                    m.freeGpuLut();
                    res_slots -|= m.spilled_blocks;
                    non_res_layers += 1;
                }
            }
            const target_per_paged: u64 = @as(u64, kb_ref) * 3;
            while ((@as(u64, slab.block_cap) -| res_slots) < non_res_layers * target_per_paged) {
                var best_key: ?LayerKey = null;
                var best_meta: ?*LayerMeta = null;
                var it_pick = self.layers.iterator();
                while (it_pick.next()) |e| {
                    const m = e.value_ptr;
                    if (!m.all_resident or m.spilled_blocks <= target_per_paged) continue;
                    if (best_key == null or e.key_ptr.layer > best_key.?.layer) {
                        best_key = e.key_ptr.*;
                        best_meta = m;
                    }
                }
                const victim = best_meta orelse break;
                victim.all_resident = false;
                victim.freeGpuLut();
                res_slots -|= victim.spilled_blocks;
                non_res_layers += 1;
            }
        }

        var final_non_res: u64 = 0;
        var it = self.layers.iterator();
        while (it.next()) |e| {
            const lk = e.key_ptr.*;
            const m = e.value_ptr;
            const is_res = m.all_resident and m.spilled_blocks > 0;
            slab.planner.setLayerResident(lk.history_id, lk.layer, is_res) catch {};
            if (!is_res and m.spilled_blocks > 0) final_non_res += 1;
        }
        slab.planner.non_resident_cold_age = if (final_non_res == 0) 0 else if (final_non_res == 1) 2 else final_non_res * 2;
    }

    pub fn isLiveDirtyEvictionLocked(self: *const MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey) bool {
        return mflash_spill.isLiveDirtyEvictionLocked(self, slab, ev_key);
    }
    pub fn captureDirtyEvictionsFromMissesLocked(self: *MFlashKvPager, slab: *GpuBlockSlab, misses: []const mflash_planner.Miss) !DirtyWriteback {
        return mflash_spill.captureDirtyEvictionsFromMissesLocked(self, slab, misses);
    }
    pub fn submitDirtyWritebackLocked(self: *MFlashKvPager, slab: *GpuBlockSlab, wb: *DirtyWriteback, wait: bool) !void {
        return mflash_spill.submitDirtyWritebackLocked(self, slab, wb, wait);
    }
    pub fn maybeSubmitLbaRelocateLocked(self: *MFlashKvPager, slab: *GpuBlockSlab, meta: *LayerMeta, history_id: u32, layer: u16, cur_gen: u32) !void {
        return mflash_spill.maybeSubmitLbaRelocateLocked(self, slab, meta, history_id, layer, cur_gen);
    }
    pub fn findNextPagedLayerLocked(self: *const MFlashKvPager, history_id: u32, cur_layer: u16) ?u16 {
        return mflash_spill.findNextPagedLayerLocked(self, history_id, cur_layer);
    }
    pub fn reconcileResidencyAfterEvictionsLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
        mflash_spill.reconcileResidencyAfterEvictionsLocked(self, slab);
    }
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
        return mflash_spill.spillCompletedBlocks(self, history_id, layer, k, v, block_tokens, first_block, end_block, kv_base_tokens, install_hot, s);
    }
    pub fn submitSpeculativePrefetch(self: *MFlashKvPager, history_id: u32, layer: u16, predicted_block_ids: []const i32) !bool {
        return mflash_spill.submitSpeculativePrefetch(self, history_id, layer, predicted_block_ids);
    }
    pub fn submitSpeculativePrefetchFromHistory(self: *MFlashKvPager, history_id: u32, target_layer: u16) !bool {
        return mflash_spill.submitSpeculativePrefetchFromHistory(self, history_id, target_layer);
    }
    pub fn submitSpeculativePrefetchLocked(self: *MFlashKvPager, history_id: u32, layer: u16, predicted_block_ids: []const i32) !bool {
        return mflash_spill.submitSpeculativePrefetchLocked(self, history_id, layer, predicted_block_ids);
    }
    pub fn cancelOrFinishPrefetch(self: *MFlashKvPager) void {
        mflash_spill.cancelOrFinishPrefetch(self);
    }
    pub fn finishPendingPrefetchLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream) bool {
        return mflash_spill.finishPendingPrefetchLocked(self, s_opt);
    }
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
        return mflash_spill.gatherSelectedBlocks(self, history_id, layer, block_ids, block_tokens, h_kv, head_dim, v_head_dim, dtype, tail_k, tail_v, s);
    }
    pub fn fetchPlanMissesIntoSlabLocked(self: *MFlashKvPager, slab: *GpuBlockSlab, misses: []mflash_planner.Miss, s: mlx.mlx_stream, synced_gpu: *bool) !void {
        return mflash_spill.fetchPlanMissesIntoSlabLocked(self, slab, misses, s, synced_gpu);
    }
    pub fn unpackMissesParallelLocked(self: *MFlashKvPager, slab: *GpuBlockSlab, misses: []const mflash_planner.Miss, scratch: []const u8, miss_offs: []const usize, mark_prefetched: bool) void {
        mflash_spill.unpackMissesParallelLocked(self, slab, misses, scratch, miss_offs, mark_prefetched);
    }
    pub fn invalidateEvictedLutEntryLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey, gpu_idle: bool) void {
        mflash_spill.invalidateEvictedLutEntryLocked(self, slab, ev_key, gpu_idle);
    }
    pub fn syncHostLutForMissesLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, misses: []const mflash_planner.Miss, gpu_idle: bool) void {
        mflash_spill.syncHostLutForMissesLocked(self, slab, misses, gpu_idle);
    }
    pub fn allPendingAttendsAvailableLocked(self: *const MFlashKvPager) bool {
        return mflash_spill.allPendingAttendsAvailableLocked(self);
    }
    pub fn tryAttendFastSteadyGpuLut(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        q: mlx.mlx_array,
        blocks: mlx.mlx_array,
        recent_k: ?mlx.mlx_array,
        recent_v: ?mlx.mlx_array,
        spilled_now: u32,
        kb: usize,
        ratio: c_int,
        attn_scale: f32,
        fast_lut_fn: ?PagedGpuLutAttendFn,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (!canUseDirectSlabKernel(q, slab.geom, kb, s)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
        if (meta.spilled_blocks < spilled_now or meta.host_lut.items.len < spilled_now) return null;
        const spilled = spilled_now;

        if (meta.all_resident) {
            const lut_was_dirty = meta.lut_dirty or meta.gpu_lut.ctx == null or mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled));
            const gpu_lut = try meta.ensureGpuLut(spilled);
            if (lut_was_dirty) self.counters.lut_rebuilds += 1;
            const fast_out: ?mlx.mlx_array = if (fast_lut_fn) |f|
                if (recent_k != null and recent_v != null)
                    try f(s, q, slab.k, slab.v, recent_k.?, recent_v.?, gpu_lut, blocks, ratio, attn_scale, false)
                else
                    null
            else
                null;
            const out = fast_out orelse ((try sparse_decode.attendPaged(s, q, slab.k, slab.v, blocks, gpu_lut, recent_k, recent_v, ratio, attn_scale)) orelse return null);
            if (slab.planner.non_resident_cold_age > 0) self.recordAttendOutLocked(out, slab.planner.plan_seq);
            self.counters.hits += kb;
            self.counters.gpu_lut_steps += 1;
            return out;
        }

        if (!self.async_gpu_lut or meta.paged_steps == 0) return null;
        meta.async_steps +|= 1;
        const early_warmup = meta.async_steps <= 24;
        const check_mask: u32 = if (early_warmup) 7 else 15;

        if (((meta.async_steps + layer) & check_mask) == 0 and self.pending_spec != null and self.spec_job.isDone() and self.allPendingAttendsAvailableLocked()) {
            _ = self.finishPendingPrefetchLocked(s);
        }
        if (meta.pending_async_blocks.ctx != null and mlx.arrayIsAvailable(meta.pending_async_blocks)) {
            if (self.pending_spec == null) {
                if (mlx.mlx_array_data_int32(meta.pending_async_blocks)) |b_ptr| {
                    // Scan ONLY committed row 0 (`0..kb`) so speculative draft rows never thrash
                    // the slab; backfill up to 256 blocks on early ramp-up or topic shifts (>=128
                    // cold blocks) so trunk logits stay aligned with MTP, else cap steady waves at 64.
                    const n_prev: usize = @min(mlx.mlx_array_size(meta.pending_async_blocks), kb);
                    var miss_ids: [256]i32 = undefined;
                    var n_miss: usize = 0;
                    var total_miss: usize = 0;
                    for (b_ptr[0..n_prev]) |raw_bid| {
                        if (raw_bid < 0) continue;
                        const bid: u32 = @intCast(raw_bid);
                        if (bid < spilled) {
                            const sl = meta.host_lut.items[bid];
                            if (sl < 0) {
                                total_miss += 1;
                                if (n_miss < miss_ids.len) {
                                    miss_ids[n_miss] = raw_bid;
                                    n_miss += 1;
                                }
                            } else {
                                slab.planner.touchAsyncHitSlot(@intCast(sl));
                            }
                        }
                    }
                    if (total_miss >= 32) {
                        const wave_cap: usize = if (early_warmup or total_miss >= 128) 256 else 64;
                        _ = self.submitSpeculativePrefetchLocked(history_id, layer, miss_ids[0..@min(n_miss, wave_cap)]) catch false;
                    }
                }
            }
            meta.freePendingAsyncBlocks();
        }
        const need_lut_upload = meta.gpu_lut.ctx == null or
            mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled)) or
            meta.lut_has_stale_evict or
            (meta.lut_dirty and meta.lut_dirty_count >= 96);
        const gpu_lut = if (need_lut_upload) blk: {
            meta.lut_dirty = true;
            const g = try meta.ensureGpuLut(spilled);
            self.counters.lut_rebuilds += 1;
            break :blk g;
        } else meta.gpu_lut;

        const fast_out: ?mlx.mlx_array = if (fast_lut_fn) |f|
            if (recent_k != null and recent_v != null)
                try f(s, q, slab.k, slab.v, recent_k.?, recent_v.?, gpu_lut, blocks, ratio, attn_scale, true)
            else
                null
        else
            null;
        const out = fast_out orelse ((try sparse_decode.attendPaged(s, q, slab.k, slab.v, blocks, gpu_lut, recent_k, recent_v, ratio, attn_scale)) orelse return null);
        self.recordAttendOutLocked(out, slab.planner.plan_seq);

        if (((meta.async_steps + layer) & check_mask) == check_mask and meta.pending_async_blocks.ctx == null) {
            var retained = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&retained, blocks) == 0) {
                meta.pending_async_blocks = retained;
            } else {
                _ = mlx.mlx_array_free(retained);
            }
        }
        const seq_u: usize = @intCast(mlx.getShape(q)[2]);
        self.counters.hits += kb * seq_u;
        self.counters.gpu_lut_steps += 1;
        return out;
    }

    /// Optimization #1: Zero-copy `gpu_slab` + CPU `CachePlanner` miss-delta path with fused
    /// 2-dispatch `attendPaged`, reusable scratch buffers, async dirty writeback, and automatic
    /// cross-layer speculative NVMe prefetch.
    pub fn tryAttendDirectSlab(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        next_prefetch_layer: ?u16,
        q: mlx.mlx_array,
        block_ids: []const i32,
        seq_len: usize,
        kb: usize,
        nb_total: u32,
        spilled_now: u32,
        geom: BlockGeometry,
        recent_k: ?mlx.mlx_array,
        recent_v: ?mlx.mlx_array,
        ratio: c_int,
        attn_scale: f32,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (!slab.matchesGeom(geom)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
        const spilled = @min(spilled_now, meta.spilled_blocks);
        const cur_gen = slab.planner.currentGeneration(history_id);

        // Partition selected blocks into spilled (`bid < spilled`, planned in `gpu_slab`) and
        // unspilled recent blocks (`spilled <= bid < nb_total`, read directly from `recent_k`/`recent_v`).
        // For multi-token verify (`seq_len > 1`), Row 0 is committed (`speculative = false`) while
        // Rows `1..seq_len-1` are marked `speculative = true` so rejected drafts never pollute hot LRU.
        const total_elems = seq_len * kb;
        self.scratch_asks.clearRetainingCapacity();
        self.scratch_valid_ids.clearRetainingCapacity();
        self.scratch_sel_map.clearRetainingCapacity();
        try self.scratch_asks.ensureTotalCapacity(self.allocator, total_elems);
        try self.scratch_valid_ids.ensureTotalCapacity(self.allocator, kb);
        try self.scratch_sel_map.ensureTotalCapacity(self.allocator, total_elems);

        for (0..seq_len) |r| {
            const is_spec = seq_len > 1 and r >= 2;
            const row_off = r * kb;
            for (0..kb) |j| {
                const raw_bid = block_ids[row_off + j];
                if (raw_bid < 0) {
                    self.scratch_sel_map.appendAssumeCapacity(SENTINEL_SLOT);
                    continue;
                }
                const bid: u32 = @intCast(raw_bid);
                if (bid < spilled) {
                    const key: BlockKey = .{
                        .history_id = history_id,
                        .layer = layer,
                        .block_id = bid,
                        .generation = cur_gen,
                    };
                    const ask_idx: i32 = @intCast(self.scratch_asks.items.len);
                    self.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = 0, .speculative = is_spec });
                    if (r == 0) self.scratch_valid_ids.appendAssumeCapacity(bid);
                    self.scratch_sel_map.appendAssumeCapacity(ask_idx);
                } else if (bid < nb_total and recent_k != null) {
                    // Negative encoding `-(recent_block + 1)` consumed directly by `attendPaged`.
                    const r_blk: i32 = @intCast(bid - spilled);
                    self.scratch_sel_map.appendAssumeCapacity(-(r_blk + 1));
                } else {
                    self.scratch_sel_map.appendAssumeCapacity(SENTINEL_SLOT);
                }
            }
        }
        const n_sel = total_elems;
        const n_spilled_sel = self.scratch_asks.items.len;
        if ((seq_len == 1 and n_spilled_sel > slab.block_cap) or !canUseDirectSlabKernel(q, slab.geom, kb, s)) return null;

        // Reap any completed LBA relocations and drain pending prefetch & dirty writeback.
        self.finishPendingRelocateLocked(false);
        var synced_gpu = self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();
        meta.last_selected.clearRetainingCapacity();
        try meta.last_selected.ensureTotalCapacity(self.allocator, self.scratch_valid_ids.items.len);
        for (self.scratch_valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

        var stack_slots: [4096]i32 = undefined;
        const slot_buf: []i32 = if (n_sel <= stack_slots.len)
            stack_slots[0..n_sel]
        else
            try self.allocator.alloc(i32, n_sel);
        defer if (n_sel > stack_slots.len) self.allocator.free(slot_buf);

        if (n_spilled_sel > 0) {
            const pt0 = crt.monotonicNs();
            var plan = slab.planner.planLayer(self.scratch_asks.items) catch return null;
            self.counters.plan_ns += crt.monotonicNs() -| pt0;
            defer plan.deinit(self.allocator);
            // Resolve SSD LBAs ONLY for the ~5-10% actual misses (skips 90%+ LBA hash lookups on RAM hits!).
            for (plan.misses) |*miss| {
                miss.ssd_block_id = slab.lookupLba(miss.key) orelse return error.BlockNotSpilled;
            }
            self.reconcileResidencyAfterEvictionsLocked(slab);
            var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
            errdefer dirty_wb.deinit(self.allocator);
            try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
            try self.submitDirtyWritebackLocked(slab, &dirty_wb, false);

            // Zero-alloc hit/miss tally directly from `LayerPlan` counts.
            self.counters.hits += plan.distinct_hits;
            self.counters.protected_hits += plan.distinct_protected_hits;
            self.counters.spec_prefetch_hits += plan.distinct_spec_hits;
            self.counters.misses += plan.misses.len;
            for (self.scratch_sel_map.items, 0..) |m_idx, i| {
                slot_buf[i] = if (m_idx >= 0) @intCast(plan.slots[@intCast(m_idx)]) else m_idx;
            }
        } else {
            for (self.scratch_sel_map.items, 0..) |m_idx, i| slot_buf[i] = m_idx;
        }
        self.counters.hits += n_sel - n_spilled_sel;
        self.counters.direct_slab_steps += 1;
        if (self.async_gpu_lut and meta.paged_steps == 0) noteWarmupSync(history_id);
        meta.paged_steps +|= 1;

        const b_shape = [_]c_int{ 1, @intCast(seq_len), @intCast(kb) };
        const slot_ids = mlx.mlx_array_new_data(slot_buf.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(slot_ids);

        const out = (try sparse_decode.attendPaged(s, q, slab.k, slab.v, slot_ids, null, recent_k, recent_v, ratio, attn_scale)) orelse return null;
        self.recordAttendOutLocked(out, slab.planner.plan_seq);

        // One-time background spatial LBA co-location for fragmented recurring working sets.
        self.maybeSubmitLbaRelocateLocked(slab, meta, history_id, layer, cur_gen) catch {};
        self.triggerNextLayerPrefetchLocked(slab, meta, history_id, layer, next_prefetch_layer);
        return out;
    }

    fn snapshotStatsLocked(self: *const MFlashKvPager) PagerStats {
        var st = self.counters;
        st.evictions = if (self.gpu_slab) |*slab| slab.planner.stats.evictions else 0;
        var res_l: u64 = 0;
        var paged_l: u64 = 0;
        var it = self.layers.valueIterator();
        while (it.next()) |m| {
            if (m.spilled_blocks == 0) continue;
            if (m.all_resident) res_l += 1 else paged_l += 1;
        }
        if (res_l == 0 and paged_l == 0) {
            st.resident_layers = self.last_resident_layers;
            st.paged_layers = self.last_paged_layers;
        } else {
            st.resident_layers = res_l;
            st.paged_layers = paged_l;
        }
        return st;
    }

    pub fn stats(self: *MFlashKvPager) PagerStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.snapshotStatsLocked();
    }
};

// ── Per-model isolated lazy pagers (only allocated when --mflash-kv-ram > 0) ──

const MAX_MODEL_SCOPES: usize = 8;

const ScopePagerEntry = struct {
    scope: usize = 0,
    pager: *MFlashKvPager,
};

const RAM_CACHE_UNSET: u64 = std.math.maxInt(u64);

const GlobalState = struct {
    mutex: std.Io.Mutex = .init,
    entries: [MAX_MODEL_SCOPES]?ScopePagerEntry = @splat(null),
    init_failed_logged: bool = false,
    next_global_history_id: std.atomic.Value(u32) = .init(1),
    warmup_sync_history_id: std.atomic.Value(u32) = .init(0),
    configured_ram_cache: std.atomic.Value(u64) = .init(RAM_CACHE_UNSET),
};

pub const shared_state = Shared(GlobalState, "mflash_kv_pager", .{}, @This());

/// Configured RAM slab budget in bytes (`0` = disabled). Cached atomically across units so hot-path
/// checks (`forward.zig`, `trunk/attn.zig`, `observe.zig`, `cache.zig`) do one monotonic load with
/// zero per-layer `getenv` or string parsing.
pub fn configuredRamBytes() u64 {
    const gs = shared_state.get();
    const cached = gs.configured_ram_cache.load(.monotonic);
    if (cached != RAM_CACHE_UNSET) return cached;
    const raw = env.span(.MLX_SERVE_MFLASH_KV_RAM);
    const parsed: u64 = if (raw) |r| (parseSizeBytes(r) catch 0) else 0;
    gs.configured_ram_cache.store(parsed, .monotonic);
    return parsed;
}

/// Update (or reset with `null`) the cached RAM budget (called by CLI `--mflash-kv-ram` and tests).
pub fn setConfiguredRamBytes(bytes: ?u64) void {
    shared_state.get().configured_ram_cache.store(bytes orelse RAM_CACHE_UNSET, .monotonic);
}

/// Record that `history_id`'s current forward performed a one-time MFlashKV Token-1 exact warmup sync.
pub fn noteWarmupSync(history_id: u32) void {
    if (history_id == 0) return;
    shared_state.get().warmup_sync_history_id.store(history_id, .release);
}

/// Consume the pending warmup-sync flag for `history_id` (per-history so concurrent requests never
/// steal each other's warmup transition drop).
pub fn takeWarmupSync(history_id: u32) bool {
    if (history_id == 0) return false;
    return shared_state.get().warmup_sync_history_id.cmpxchgStrong(history_id, 0, .acq_rel, .acquire) == null;
}

/// Return the isolated active-KV pager for model `scope` (e.g. `@intFromPtr(LoadedModel)`),
/// lazily initializing one slab + backing file per loaded model. Returns `null` when off.
pub fn globalPagerFor(scope: usize) ?*MFlashKvPager {
    const budget = configuredRamBytes();
    if (budget == 0) return null;
    const gs = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    gs.mutex.lockUncancelable(io);
    defer gs.mutex.unlock(io);
    var free_idx: ?usize = null;
    for (gs.entries, 0..) |maybe_e, idx| {
        if (maybe_e) |e| {
            if (e.scope == scope) return e.pager;
        } else if (free_idx == null) {
            free_idx = idx;
        }
    }
    const slot_idx = free_idx orelse {
        if (!gs.init_failed_logged) {
            gs.init_failed_logged = true;
            log.warn("[mflash-kv] exceeded max {d} concurrent model scopes\n", .{MAX_MODEL_SCOPES});
        }
        return null;
    };
    const gpa = std.heap.c_allocator;
    const dir = configuredBackingDir(gpa) catch |err| {
        if (!gs.init_failed_logged) {
            gs.init_failed_logged = true;
            log.warn("[mflash-kv] failed to resolve backing dir: {s}\n", .{@errorName(err)});
        }
        return null;
    };
    defer gpa.free(dir);
    const p = gpa.create(MFlashKvPager) catch return null;
    p.* = MFlashKvPager.init(gpa, io, dir, budget, mflash_io.DEFAULT_QUEUES) catch |err| {
        gpa.destroy(p);
        if (!gs.init_failed_logged) {
            gs.init_failed_logged = true;
            log.warn("[mflash-kv] active KV pager init failed ({s}); running in-RAM\n", .{@errorName(err)});
        }
        return null;
    };
    gs.entries[slot_idx] = .{ .scope = scope, .pager = p };
    log.info("[mflash-kv] active KV NVMe pager enabled (scope=0x{x}): ram_slab={d} MiB drives={d} queues={d} dir={s}\n", .{
        scope,
        budget / (1024 * 1024),
        1 + p.extra_backing_paths.len,
        p.pool.links.len,
        dir,
    });
    return p;
}

/// Default-scope convenience wrapper (`scope = 0`).
pub fn globalPager() ?*MFlashKvPager {
    return globalPagerFor(0);
}

/// Tear down and unlink the backing file for one unloaded model scope.
pub fn releaseGlobalScope(scope: usize) void {
    const gs = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    gs.mutex.lockUncancelable(io);
    var to_free: ?*MFlashKvPager = null;
    for (&gs.entries) |*maybe_e| {
        if (maybe_e.*) |e| {
            if (e.scope == scope) {
                to_free = e.pager;
                maybe_e.* = null;
                break;
            }
        }
    }
    gs.mutex.unlock(io);
    if (to_free) |p| {
        p.deinit();
        std.heap.c_allocator.destroy(p);
    }
}

/// Snapshot aggregate stats across all active model pagers for `/props` (null when disabled).
pub fn activeGlobalStats() ?PagerStats {
    const gs = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    gs.mutex.lockUncancelable(io);
    defer gs.mutex.unlock(io);
    var any = false;
    var acc: PagerStats = .{};
    for (gs.entries) |maybe_e| {
        if (maybe_e) |e| {
            const st = e.pager.stats();
            if (!any) {
                acc = st;
                any = true;
            } else {
                acc.add(st);
            }
        }
    }
    return if (any) acc else null;
}

/// Tear down all active per-model pagers cleanly at process exit, removing temp backing files.
pub fn shutdownGlobal() void {
    const gs = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    gs.mutex.lockUncancelable(io);
    var to_free: [MAX_MODEL_SCOPES]?*MFlashKvPager = @splat(null);
    for (&gs.entries, 0..) |*maybe_e, idx| {
        if (maybe_e.*) |e| {
            to_free[idx] = e.pager;
            maybe_e.* = null;
        }
    }
    gs.init_failed_logged = false;
    gs.mutex.unlock(io);
    for (to_free) |maybe_p| {
        if (maybe_p) |p| {
            p.deinit();
            std.heap.c_allocator.destroy(p);
        }
    }
}
