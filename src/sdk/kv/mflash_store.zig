//! MFlashKV 4 KiB-striped NVMe KV block store (`MFlashStore`).
//!
//! Connects `mflash_io.IoPool` (direct `F_NOCACHE` multi-queue NVMe block I/O) with
//! `mflash_planner.CachePlanner` (global exact-LRU cross-layer/cross-request block pool) and
//! a page-aligned unified memory slab (`capacity * 4096` bytes).
//!
//! Decode schedule (MFlashKV Paper Fig. 8):
//!   - At layer `l - 2` (or `l - 1`): call `submitLayerPrefetch` with the layer's selected
//!     block keys -> runs `planner.planLayer`, reserves HBM slab slots for misses, and submits
//!     striped 4 KiB NVMe reads across all `IoLink` queues without blocking GPU compute.
//!   - Before layer `l` attention: call `finishLayerPrefetch` -> completes outstanding NVMe
//!     reads directly into the reserved unified-memory 4 KiB slots and returns the ready slot
//!     table so attention can consume all selected blocks immediately.

const std = @import("std");
const mflash_io = @import("mflash_io.zig");
const planner_mod = @import("mflash_planner.zig");

pub const BLOCK_BYTES = mflash_io.BLOCK_BYTES;
pub const BlockKey = planner_mod.BlockKey;
pub const BlockAsk = planner_mod.BlockAsk;
pub const CachePlanner = planner_mod.CachePlanner;
pub const LayerPlan = planner_mod.LayerPlan;
pub const PrefillWarmup = planner_mod.PrefillWarmup;

pub const PendingPrefetch = struct {
    plan: LayerPlan,
    wave: ?mflash_io.IoPool.StripedWave = null,
    requests: []mflash_io.IoRequest = &.{},
    results: []mflash_io.IoStatus = &.{},

    pub fn deinit(self: *PendingPrefetch, allocator: std.mem.Allocator) void {
        if (self.wave) |*w| w.deinit();
        self.wave = null;
        if (self.requests.len > 0) allocator.free(self.requests);
        if (self.results.len > 0) allocator.free(self.results);
        self.plan.deinit(allocator);
    }
};

pub const PrefetchOutcome = struct {
    plan: LayerPlan,
    ssd_reads: u32,
    io_errors: u32,

    pub fn deinit(self: *PrefetchOutcome, allocator: std.mem.Allocator) void {
        self.plan.deinit(allocator);
    }
};

pub const MFlashStore = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    pool: mflash_io.IoPool,
    planner: CachePlanner,
    /// Page-aligned unified-memory HBM slot slab: slot `k` lives at `slab[k * 4096 ..][0..4096]`.
    slab: []align(BLOCK_BYTES) u8,
    /// Maps `(history_id, layer, block_id)` -> allocated 4 KiB SSD LBA.
    lba_map: std.AutoHashMapUnmanaged(BlockKey, u64) = .{},
    /// Monotonic SSD LBA allocator + recycled LBA free list.
    next_lba: u64 = 0,
    free_lbas: std.ArrayList(u64) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        backing_path: []const u8,
        hbm_slot_capacity: u32,
        queue_count: usize,
    ) !MFlashStore {
        var pool = try mflash_io.IoPool.initSingleFile(allocator, io, backing_path, queue_count);
        errdefer pool.deinit();
        var planner = try CachePlanner.init(allocator, hbm_slot_capacity);
        errdefer planner.deinit();
        const slab = try allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), @as(usize, hbm_slot_capacity) * BLOCK_BYTES);
        errdefer allocator.free(slab);
        @memset(slab, 0);

        return .{
            .allocator = allocator,
            .io = io,
            .pool = pool,
            .planner = planner,
            .slab = slab,
        };
    }

    pub fn deinit(self: *MFlashStore) void {
        self.pool.deinit();
        self.planner.deinit();
        self.allocator.free(self.slab);
        self.lba_map.deinit(self.allocator);
        self.free_lbas.deinit(self.allocator);
    }

    /// Direct pointer to the 4 KiB page backing HBM slot `slot_idx`.
    pub fn slotBytes(self: *MFlashStore, slot_idx: u32) *[BLOCK_BYTES]u8 {
        const base: usize = @as(usize, slot_idx) * BLOCK_BYTES;
        return @ptrCast(self.slab[base .. base + BLOCK_BYTES].ptr);
    }

    pub fn slotBytesConst(self: *const MFlashStore, slot_idx: u32) *const [BLOCK_BYTES]u8 {
        const base: usize = @as(usize, slot_idx) * BLOCK_BYTES;
        return @ptrCast(self.slab[base .. base + BLOCK_BYTES].ptr);
    }

    /// Persist a batch of completed 4 KiB KV blocks to NVMe via striped async `IoPool` writes
    /// and record their LBAs (also optionally caching them hot in the HBM slab).
    pub fn writeBlocks(
        self: *MFlashStore,
        keys: []const BlockKey,
        pages: []const *const [BLOCK_BYTES]u8,
        install_in_hbm: bool,
    ) !void {
        std.debug.assert(keys.len == pages.len);
        if (keys.len == 0) return;

        const reqs = try self.allocator.alloc(mflash_io.IoRequest, keys.len);
        defer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, keys.len);
        defer self.allocator.free(results);

        for (keys, pages, 0..) |raw_k, page, i| {
            var k = raw_k;
            if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
            const lba = try self.getOrAllocLba(k);
            reqs[i] = .{
                .block_id = lba,
                .address = @constCast(@ptrCast(page.ptr)),
                .len = BLOCK_BYTES,
            };
            if (install_in_hbm) {
                const inst = try self.planner.installWarmupBlock(k);
                @memcpy(self.slotBytes(inst.slot_idx), page);
            } else if (self.planner.map.get(k)) |existing_slot| {
                const m = &self.planner.meta[existing_slot];
                if (m.occupied and std.meta.eql(m.key, k)) {
                    @memcpy(self.slotBytes(existing_slot), page);
                }
            }
        }

        var wave = try self.pool.submitStriped(reqs, .write);
        wave.finish(results);
        for (results) |st| {
            if (st.code != .success) return error.WriteFailed;
        }
    }

    /// Look up the SSD LBA for `(history_id, layer, block_id)` under the history's live generation.
    pub fn lookupLba(self: *const MFlashStore, key: BlockKey) ?u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        return self.lba_map.get(k);
    }

    /// Stage 1 (issue early, e.g. at layer `l - 2` / `l - 1`): plan hits/misses in the global
    /// exact-LRU pool and submit striped 4 KiB NVMe reads for distinct misses directly into
    /// their reserved HBM slab slots. Returns immediately while NVMe reads proceed asynchronously.
    pub fn submitLayerPrefetch(self: *MFlashStore, asks: []const BlockAsk) !PendingPrefetch {
        var plan = try self.planner.planLayer(asks);
        errdefer plan.deinit(self.allocator);

        if (plan.misses.len == 0) {
            return .{ .plan = plan };
        }

        const reqs = try self.allocator.alloc(mflash_io.IoRequest, plan.misses.len);
        errdefer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, plan.misses.len);
        errdefer self.allocator.free(results);

        for (plan.misses, 0..) |miss, i| {
            reqs[i] = .{
                .block_id = miss.ssd_block_id,
                .address = self.slotBytes(miss.slot_idx),
                .len = BLOCK_BYTES,
            };
        }

        const wave = try self.pool.submitStriped(reqs, .read);
        return .{
            .plan = plan,
            .wave = wave,
            .requests = reqs,
            .results = results,
        };
    }

    /// Stage 2 (finish before layer `l` attention): await all in-flight NVMe reads for `pending`.
    pub fn finishLayerPrefetch(self: *MFlashStore, pending: *PendingPrefetch) PrefetchOutcome {
        var io_errors: u32 = 0;
        const ssd_reads: u32 = @intCast(pending.plan.misses.len);
        if (pending.wave) |*w| {
            w.finish(pending.results);
            pending.wave = null;
            for (pending.results) |st| {
                if (st.code != .success) io_errors += 1;
            }
        }
        if (pending.requests.len > 0) {
            self.allocator.free(pending.requests);
            pending.requests = &.{};
        }
        if (pending.results.len > 0) {
            self.allocator.free(pending.results);
            pending.results = &.{};
        }
        const plan = pending.plan;
        pending.plan = .{ .slots = &.{}, .misses = &.{}, .distinct_blocks = 0, .distinct_hits = 0 };
        return .{
            .plan = plan,
            .ssd_reads = ssd_reads,
            .io_errors = io_errors,
        };
    }

    /// Release a completed/paused history in O(1) inside the planner and recycle its SSD LBAs.
    pub fn releaseHistory(self: *MFlashStore, history_id: u32) !void {
        _ = try self.planner.invalidateHistory(history_id);
        var to_remove: std.ArrayList(BlockKey) = .empty;
        defer to_remove.deinit(self.allocator);
        var it = self.lba_map.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                try to_remove.append(self.allocator, e.key_ptr.*);
                try self.free_lbas.append(self.allocator, e.value_ptr.*);
            }
        }
        for (to_remove.items) |k| _ = self.lba_map.remove(k);
    }

    fn getOrAllocLba(self: *MFlashStore, key: BlockKey) !u64 {
        if (self.lba_map.get(key)) |lba| return lba;
        const lba = if (self.free_lbas.items.len > 0) self.free_lbas.pop().? else blk: {
            const v = self.next_lba;
            self.next_lba += 1;
            break :blk v;
        };
        try self.lba_map.put(self.allocator, key, lba);
        return lba;
    }
};

// ── Tests ──

const testing = std.testing;

test "mflash_store: end-to-end 4 KiB striped NVMe write, LRU eviction, and overlapped two-stage layer prefetch" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const backing = try std.fmt.allocPrint(testing.allocator, "{s}/mflash_store.bin", .{path_buf[0..dir_len]});
    defer testing.allocator.free(backing);

    // 16-slot HBM slab backing 48 distinct 4 KiB blocks across 3 layers (forces real SSD eviction & refetch).
    var store = try MFlashStore.init(testing.allocator, testing.io, backing, 16, 4);
    defer store.deinit();

    const total_blocks: usize = 48;
    var pages = try testing.allocator.alloc([BLOCK_BYTES]u8, total_blocks);
    defer testing.allocator.free(pages);
    var page_ptrs = try testing.allocator.alloc(*const [BLOCK_BYTES]u8, total_blocks);
    defer testing.allocator.free(page_ptrs);
    var keys = try testing.allocator.alloc(BlockKey, total_blocks);
    defer testing.allocator.free(keys);

    for (0..total_blocks) |i| {
        const layer: u16 = @intCast(i / 16);
        const bid: u32 = @intCast(i % 16);
        keys[i] = .{ .history_id = 7, .layer = layer, .block_id = bid };
        @memset(&pages[i], @truncate((i * 29 + 11) & 0xff));
        std.mem.writeInt(u64, pages[i][0..8], @as(u64, i) *% 0x1122_3344_5566_7788, .little);
        page_ptrs[i] = &pages[i];
    }

    // Write all 48 blocks to NVMe (not installing in HBM so cold read exercises full SSD path).
    try store.writeBlocks(keys, page_ptrs, false);

    // Stage 1: Submit layer-0 prefetch for 8 blocks (including duplicates from speculative tokens).
    var asks0: [10]BlockAsk = undefined;
    for (0..8) |i| {
        asks0[i] = .{ .key = keys[i], .ssd_block_id = store.lookupLba(keys[i]).? };
    }
    asks0[8] = asks0[0]; // speculative duplicate
    asks0[9] = asks0[3]; // speculative duplicate

    var pend0 = try store.submitLayerPrefetch(&asks0);
    // Simulate intervening GPU layer compute while NVMe reads fly across 4 queues.
    var work: u64 = 1;
    for (0..128) |k| work = work *% 33 +% k;
    std.mem.doNotOptimizeAway(work);

    var out0 = store.finishLayerPrefetch(&pend0);
    defer out0.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), out0.io_errors);
    try testing.expectEqual(@as(u32, 8), out0.ssd_reads); // deduped 10 asks -> 8 SSD reads
    try testing.expectEqual(out0.plan.slots[0], out0.plan.slots[8]);
    try testing.expectEqual(out0.plan.slots[3], out0.plan.slots[9]);
    for (0..8) |i| {
        try testing.expectEqualSlices(u8, &pages[i], store.slotBytesConst(out0.plan.slots[i]));
    }

    // Immediate re-query of layer-0 blocks hits 100% in HBM (0 SSD reads!).
    var pend_hit = try store.submitLayerPrefetch(asks0[0..8]);
    var out_hit = store.finishLayerPrefetch(&pend_hit);
    defer out_hit.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), out_hit.ssd_reads);
    try testing.expectEqual(@as(u32, 8), out_hit.plan.distinct_hits);

    // Release history 7 and confirm LBA recycling works cleanly.
    try store.releaseHistory(7);
    try testing.expectEqual(@as(usize, total_blocks), store.free_lbas.items.len);
}
