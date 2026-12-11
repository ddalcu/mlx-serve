//! MFlashKV global cross-layer, cross-request exact-LRU block cache planner (Paper Section 6).
//!
//! Manages one shared pool of fixed-size (4 KiB) KV block slots across ALL offloaded layers
//! and ALL active requests — avoiding the worst-layer miss valleys of isolated per-layer or
//! per-request partitions.
//!
//! Design highlights (MFlashKV Section 6.2–6.3):
//!   - 256-slot cold-to-hot descriptor chain (`DESCRIPTOR_SLOTS = 256`) with lazy compaction
//!     for O(1) exact-LRU promotion and eviction without per-slot pointer chasing.
//!   - O(1) history invalidation via per-history generation counters (`invalidateHistory`):
//!     freed sessions' slots become immediately reclaimable without scanning the pool.
//!   - Three-stage `planLayer` (`resolve` -> `access` -> `emit`): deduplicates block IDs across
//!     speculative query tokens and shared prefixes, promotes hits, reserves cold slots for
//!     distinct misses, and emits the attention block table + deduplicated SSD miss list.
//!   - Best-effort prefill tail warm-up (`PrefillWarmup`): tracks each block's latest selecting
//!     token within the last `min(L_ext, 512)` prompt tokens and preloads up to `quota` blocks
//!     before decode step 1.

const std = @import("std");

pub const DESCRIPTOR_SLOTS: usize = 256;
pub const INVALID_SLOT: u32 = std.math.maxInt(u32);
pub const DEFAULT_WARMUP_TAIL_TOKENS: usize = 512;

/// Unique identity of one 4 KiB KV block in the global pool.
pub const BlockKey = struct {
    history_id: u32,
    layer: u16,
    block_id: u32,
    generation: u32 = 0,
};

/// Zero-tombstone fixed-capacity open-addressing hash map (`BlockKey -> u32` slot index)
/// using backward-shift deletion. Eliminates `std.HashMap` tombstone saturation under
/// millions of cyclic LRU evictions, keeping lookup/insert/remove strictly O(1) (~5 ns).
const SlotMap = struct {
    const EMPTY: u32 = INVALID_SLOT;
    const Entry = struct {
        key: BlockKey = .{ .history_id = 0, .layer = 0, .block_id = 0, .generation = 0 },
        val: u32 = EMPTY,
    };

    entries: []Entry = &.{},
    mask: usize = 0,
    len: usize = 0,

    fn hashKey(k: BlockKey) usize {
        var h: u64 = (@as(u64, k.history_id) << 32) | @as(u64, k.block_id);
        h ^= (@as(u64, k.layer) << 48) | (@as(u64, k.generation) *% 0x9e3779b97f4a7c15);
        h ^= h >> 30;
        h *%= 0xbf58476d1ce4e5b9;
        h ^= h >> 27;
        h *%= 0x94d049bb133111eb;
        h ^= h >> 31;
        return @truncate(h);
    }

    fn init(allocator: std.mem.Allocator, max_live: u32) !SlotMap {
        // Keep load factor <= 25% so average miss probe length stays ~1.16 forever.
        var cap: usize = 16;
        const target: usize = @as(usize, max_live) * 4;
        while (cap < target) cap <<= 1;
        const entries = try allocator.alloc(Entry, cap);
        for (entries) |*e| e.* = .{};
        return .{ .entries = entries, .mask = cap - 1, .len = 0 };
    }

    fn deinit(self: *SlotMap, allocator: std.mem.Allocator) void {
        if (self.entries.len > 0) allocator.free(self.entries);
        self.* = .{};
    }

    pub fn count(self: *const SlotMap) usize {
        return self.len;
    }

    pub fn get(self: *const SlotMap, key: BlockKey) ?u32 {
        if (self.entries.len == 0) return null;
        var i = hashKey(key) & self.mask;
        while (true) {
            const e = self.entries[i];
            if (e.val == EMPTY) return null;
            if (e.key.block_id == key.block_id and e.key.layer == key.layer and
                e.key.history_id == key.history_id and e.key.generation == key.generation)
            {
                return e.val;
            }
            i = (i + 1) & self.mask;
        }
    }

    pub fn putNoAlloc(self: *SlotMap, key: BlockKey, val: u32) void {
        var i = hashKey(key) & self.mask;
        while (true) {
            const e = &self.entries[i];
            if (e.val == EMPTY) {
                e.* = .{ .key = key, .val = val };
                self.len += 1;
                return;
            }
            if (e.key.block_id == key.block_id and e.key.layer == key.layer and
                e.key.history_id == key.history_id and e.key.generation == key.generation)
            {
                e.val = val;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    pub fn remove(self: *SlotMap, key: BlockKey) bool {
        if (self.entries.len == 0) return false;
        var i = hashKey(key) & self.mask;
        while (true) {
            const e = self.entries[i];
            if (e.val == EMPTY) return false;
            if (e.key.block_id == key.block_id and e.key.layer == key.layer and
                e.key.history_id == key.history_id and e.key.generation == key.generation)
            {
                break;
            }
            i = (i + 1) & self.mask;
        }
        var hole = i;
        var cur = (hole + 1) & self.mask;
        while (self.entries[cur].val != EMPTY) {
            const home = hashKey(self.entries[cur].key) & self.mask;
            const dist_cur = (cur -% home) & self.mask;
            const dist_hole = (hole -% home) & self.mask;
            if (dist_hole < dist_cur) {
                self.entries[hole] = self.entries[cur];
                hole = cur;
            }
            cur = (cur + 1) & self.mask;
        }
        self.entries[hole].val = EMPTY;
        self.len -= 1;
        return true;
    }
};

/// Zero-clear stamped open-addressing deduplication map (`BlockKey -> u32`) for `planLayerEx`.
/// Bumping `stamp` resets the entire table in O(1) with zero memset or heap churn.
const StampSeenMap = struct {
    const Entry = struct {
        key: BlockKey = .{ .history_id = 0, .layer = 0, .block_id = 0, .generation = 0 },
        val: u32 = 0,
        stamp: u64 = 0,
    };

    entries: []Entry = &.{},
    mask: usize = 0,
    stamp: u64 = 0,

    fn deinit(self: *StampSeenMap, allocator: std.mem.Allocator) void {
        if (self.entries.len > 0) allocator.free(self.entries);
        self.* = .{};
    }

    fn resetForCount(self: *StampSeenMap, allocator: std.mem.Allocator, count: usize) !void {
        const target = @max(@as(usize, 64), count * 4);
        if (self.entries.len < target) {
            var cap: usize = 64;
            while (cap < target) cap <<= 1;
            const next = try allocator.alloc(Entry, cap);
            for (next) |*e| e.* = .{};
            if (self.entries.len > 0) allocator.free(self.entries);
            self.entries = next;
            self.mask = cap - 1;
            self.stamp = 1;
            return;
        }
        self.stamp +%= 1;
        if (self.stamp == 0) {
            for (self.entries) |*e| e.stamp = 0;
            self.stamp = 1;
        }
    }

    fn get(self: *const StampSeenMap, key: BlockKey) ?u32 {
        var i = SlotMap.hashKey(key) & self.mask;
        while (true) {
            const e = self.entries[i];
            if (e.stamp != self.stamp) return null;
            if (e.key.block_id == key.block_id and e.key.layer == key.layer and
                e.key.history_id == key.history_id and e.key.generation == key.generation)
            {
                return e.val;
            }
            i = (i + 1) & self.mask;
        }
    }

    fn putNoAlloc(self: *StampSeenMap, key: BlockKey, val: u32) void {
        var i = SlotMap.hashKey(key) & self.mask;
        while (true) {
            const e = &self.entries[i];
            if (e.stamp != self.stamp) {
                e.* = .{ .key = key, .val = val, .stamp = self.stamp };
                return;
            }
            if (e.key.block_id == key.block_id and e.key.layer == key.layer and
                e.key.history_id == key.history_id and e.key.generation == key.generation)
            {
                e.val = val;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
};
/// One request's block selection fed into `planLayer` (multiple query tokens or requests may
/// name the same `(history_id, layer, block_id)` — `resolve` deduplicates them).
pub const BlockAsk = struct {
    key: BlockKey,
    /// Backing SSD 4 KiB LBA for this block (used only on cache miss).
    ssd_block_id: u64,
    /// True for pinned sink/local/tail blocks that never reside in the evictable LRU pool.
    pinned: bool = false,
    /// True for speculative-only draft picks (MTP verify rows 1..S-1): quarantined so rejected
    /// draft misses are reclaimed FIRST before evicting committed working-set blocks.
    speculative: bool = false,
};

/// One deduplicated SSD miss emitted by `planLayer`.
pub const Miss = struct {
    key: BlockKey,
    ssd_block_id: u64,
    slot_idx: u32,
    /// Previous live block evicted from `slot_idx` (null if claimed from free list or stale-gen).
    evicted_key: ?BlockKey = null,
    /// True if `slot_idx` was previously occupied (GPU readers may still be in flight).
    reused_slot: bool = false,
    /// Previous protected status of the evicted victim (for atomic rollback on I/O failure).
    evicted_protected: bool = false,
    /// Previous `last_plan_seq` of the evicted victim (for atomic rollback on I/O failure).
    evicted_last_plan_seq: u64 = 0,
};

pub const PlanOptions = struct {
    /// True for speculative lookahead prefetches: never inflate block frequency and never
    /// evict protected hot-tier slots or in-flight GPU-window slots.
    is_prefetch: bool = false,
};

pub const InstallResult = struct {
    slot_idx: u32,
    already_resident: bool,
    evicted_key: ?BlockKey = null,
    reused_slot: bool = false,
};

const ClaimResult = struct {
    slot_idx: u32,
    evicted_key: ?BlockKey,
    reused_slot: bool,
    evicted_protected: bool = false,
    evicted_last_plan_seq: u64 = 0,
};

const LayerScopeKey = struct {
    history_id: u32,
    layer: u16,
};
const PendingMiss = struct {
    key: BlockKey,
    ssd_block_id: u64,
    resolved_slot: u32 = INVALID_SLOT,
    speculative: bool = false,
};

const MISS_TAG: u32 = 0x8000_0000;

/// Output of `planLayer`: resolved HBM slot indices (1:1 with input `asks`, `INVALID_SLOT` for
/// pinned asks) plus the deduplicated list of SSD reads required before attention executes.
pub const LayerPlan = struct {
    /// Length == `asks.len`. For every non-pinned ask, the reserved HBM slot index.
    slots: []u32,
    /// Distinct misses that must be fetched from SSD into their reserved `slot_idx`.
    misses: []Miss,
    /// Number of non-pinned distinct blocks requested in this plan.
    distinct_blocks: u32,
    /// Number of distinct blocks served directly from HBM (hits).
    distinct_hits: u32,
    /// Number of distinct hits served from the scan-resistant protected hot tier.
    distinct_protected_hits: u32 = 0,
    /// Number of distinct hits that consumed a freshly prefetched cold block.
    distinct_spec_hits: u32 = 0,

    pub fn deinit(self: *LayerPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.slots);
        allocator.free(self.misses);
        self.* = .{ .slots = &.{}, .misses = &.{}, .distinct_blocks = 0, .distinct_hits = 0, .distinct_protected_hits = 0, .distinct_spec_hits = 0 };
    }
};

pub const PlannerStats = struct {
    total_asks: u64 = 0,
    deduped_asks: u64 = 0,
    distinct_hits: u64 = 0,
    distinct_misses: u64 = 0,
    evictions: u64 = 0,
    invalidated_reclaims: u64 = 0,
    compactions: u64 = 0,
    warmup_installed: u64 = 0,

    pub fn hitRate(self: PlannerStats) f64 {
        const denom = self.distinct_hits + self.distinct_misses;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.distinct_hits)) / @as(f64, @floatFromInt(denom));
    }
};

const SlotMeta = struct {
    key: BlockKey = .{ .history_id = 0, .layer = 0, .block_id = 0, .generation = 0 },
    occupied: bool = false,
    /// True when this slot resides in `protected_desc` (scan-resistant hot tier, immune to
    /// 1-pass cyclic thrashing evictions when active working set > slab capacity).
    protected: bool = false,
    /// True when this slot was installed by speculative prefetch and not yet consumed by demand.
    prefetched: bool = false,
    /// True when this slot was installed solely by a speculative verify draft row (evicted first).
    speculative: bool = false,
    /// Index into `descriptors` (if `!protected`) or `protected_desc` (if `protected`).
    desc_idx: u32 = INVALID_SLOT,
    /// Position within descriptor's `slots` (`0..DESCRIPTOR_SLOTS-1`).
    desc_pos: u16 = 0,
    /// Monotonic plan sequence number when last touched (guards in-flight lookahead slots).
    last_plan_seq: u64 = 0,
};

const Descriptor = struct {
    slots: [DESCRIPTOR_SLOTS]u32 = @splat(INVALID_SLOT),
    len: u16 = 0,
    live: u16 = 0,
    scan_pos: u16 = 0,
};

pub const CachePlanner = struct {
    allocator: std.mem.Allocator,
    capacity: u32,
    /// Slots metadata table `[capacity]`.
    meta: []SlotMeta,
    /// Free slot stack (unoccupied slots claimed first before LRU eviction).
    free_list: std.ArrayList(u32) = .empty,
    /// Zero-tombstone lookup map from live `BlockKey` -> slot index.
    map: SlotMap = .{},
    descriptors: std.ArrayList(Descriptor) = .empty,
    prob_head: usize = 0,
    /// Protected hot-tier cold-to-hot descriptor chain (separated so `claimSlot` never scans protected slots!).
    protected_desc: std.ArrayList(Descriptor) = .empty,
    prot_head: usize = 0,
    /// Per-history generation counter for O(1) invalidation on session release.
    history_gen: std.AutoHashMapUnmanaged(u32, u32) = .{},
    plan_seq: u64 = 0,
    /// Minimum age (in plan calls) before an occupied live slot may be evicted (protects 2-layer
    /// lookahead in-flight fetches without per-slot pinning).
    inflight_window_plans: u64 = 2,
    stats: PlannerStats = .{},
    /// Optional per-history bitmask of `all_resident` layers (layer < 128) protected against
    /// premature eviction while non-resident layers have cold slots older than `non_resident_cold_age`.
    resident_mask: std.AutoHashMapUnmanaged(u32, u128) = .{},
    non_resident_cold_age: u64 = 0,
    cold_paged_cursor: usize = 0,
    /// Scan-resistant frequency-aware hot tier (engages automatically when active working set
    /// across paged layers exceeds `capacity`, preventing cyclic LRU thrashing).
    freq_map: std.AutoHashMapUnmanaged(BlockKey, u8) = .{},
    layer_protected_counts: std.AutoHashMapUnmanaged(LayerScopeKey, u32) = .{},
    seen_paged_layers: std.AutoHashMapUnmanaged(LayerScopeKey, void) = .{},
    protected_count: u32 = 0,
    max_layer_wave: u32 = 0,
    demand_plan_count: u64 = 0,
    stale_slot_count: usize = 0,
    /// Reusable scratch containers for `planLayer` (zero per-call scratch allocs on steady decode).
    scratch_seen: StampSeenMap = .{},
    scratch_pending: std.ArrayList(PendingMiss) = .empty,
    /// FIFO quarantine of speculative-only draft slots so rejected drafts are evicted FIRST in O(1).
    spec_quarantine: std.ArrayList(u32) = .empty,
    spec_q_head: usize = 0,

    pub fn init(allocator: std.mem.Allocator, capacity: u32) !CachePlanner {
        if (capacity == 0) return error.InvalidCapacity;
        const meta = try allocator.alloc(SlotMeta, capacity);
        errdefer allocator.free(meta);
        for (meta) |*m| m.* = .{};

        var free_list: std.ArrayList(u32) = .empty;
        errdefer free_list.deinit(allocator);
        try free_list.ensureTotalCapacity(allocator, capacity);
        // Push descending so slot 0 is handed out first.
        var i: u32 = capacity;
        while (i > 0) {
            i -= 1;
            free_list.appendAssumeCapacity(i);
        }

        var descriptors: std.ArrayList(Descriptor) = .empty;
        errdefer descriptors.deinit(allocator);
        try descriptors.append(allocator, .{});

        var protected_desc: std.ArrayList(Descriptor) = .empty;
        errdefer protected_desc.deinit(allocator);
        try protected_desc.append(allocator, .{});

        var map = try SlotMap.init(allocator, capacity);
        errdefer map.deinit(allocator);

        return .{
            .allocator = allocator,
            .capacity = capacity,
            .meta = meta,
            .free_list = free_list,
            .map = map,
            .descriptors = descriptors,
            .protected_desc = protected_desc,
        };
    }

    pub fn deinit(self: *CachePlanner) void {
        self.allocator.free(self.meta);
        self.free_list.deinit(self.allocator);
        self.map.deinit(self.allocator);
        self.descriptors.deinit(self.allocator);
        self.protected_desc.deinit(self.allocator);
        self.history_gen.deinit(self.allocator);
        self.resident_mask.deinit(self.allocator);
        self.freq_map.deinit(self.allocator);
        self.layer_protected_counts.deinit(self.allocator);
        self.seen_paged_layers.deinit(self.allocator);
        self.scratch_seen.deinit(self.allocator);
        self.scratch_pending.deinit(self.allocator);
        self.spec_quarantine.deinit(self.allocator);
    }

    /// Mark `(history_id, layer)` as `all_resident` (zero-sync GPU-LUT eligible) or paged.
    pub fn setLayerResident(self: *CachePlanner, history_id: u32, layer: u16, is_resident: bool) !void {
        if (layer >= 128) return;
        const bit: u128 = @as(u128, 1) << @intCast(layer);
        if (is_resident) {
            const gop = try self.resident_mask.getOrPut(self.allocator, history_id);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* |= bit;
        } else if (self.resident_mask.getPtr(history_id)) |mask| {
            mask.* &= ~bit;
            if (mask.* == 0) _ = self.resident_mask.remove(history_id);
            self.cold_paged_cursor = 0;
        }
    }

    fn isLayerResident(self: *const CachePlanner, history_id: u32, layer: u16) bool {
        if (layer >= 128) return false;
        const mask = self.resident_mask.get(history_id) orelse return false;
        return (mask & (@as(u128, 1) << @intCast(layer))) != 0;
    }

    /// Current valid generation for `history_id` (0 if never invalidated).
    pub fn currentGeneration(self: *const CachePlanner, history_id: u32) u32 {
        return self.history_gen.get(history_id) orelse 0;
    }

    /// O(1) history invalidation: increments the history's generation so all previously cached
    /// blocks for `history_id` immediately read as stale and are reclaimed ahead of live LRU slots.
    pub fn invalidateHistory(self: *CachePlanner, history_id: u32) !u32 {
        const gop = try self.history_gen.getOrPut(self.allocator, history_id);
        const next_gen: u32 = if (gop.found_existing) gop.value_ptr.* +% 1 else 1;
        gop.value_ptr.* = next_gen;
        _ = self.resident_mask.remove(history_id);
        self.cold_paged_cursor = 0;
        // Count exact stale slots belonging to `history_id` and move invalidated protected slots
        // back into `descriptors` so reclaim pass sees them in O(1) without scanning clean pools.
        for (self.meta, 0..) |*m, s_idx| {
            if (m.occupied and m.key.history_id == history_id) {
                m.prefetched = false;
                self.stale_slot_count += 1;
                if (m.protected) {
                    self.detachFromDescriptor(@intCast(s_idx));
                    m.protected = false;
                    self.protected_count -|= 1;
                    self.appendHot(@intCast(s_idx)) catch {};
                }
            }
        }
        var drop_f: std.ArrayList(BlockKey) = .empty;
        defer drop_f.deinit(self.allocator);
        var fit = self.freq_map.keyIterator();
        while (fit.next()) |k| {
            if (k.history_id == history_id) try drop_f.append(self.allocator, k.*);
        }
        for (drop_f.items) |k| _ = self.freq_map.remove(k);

        var drop_l: std.ArrayList(LayerScopeKey) = .empty;
        defer drop_l.deinit(self.allocator);
        var lit = self.seen_paged_layers.keyIterator();
        while (lit.next()) |k| {
            if (k.history_id == history_id) try drop_l.append(self.allocator, k.*);
        }
        for (drop_l.items) |k| {
            _ = self.seen_paged_layers.remove(k);
            _ = self.layer_protected_counts.remove(k);
        }
        if (self.seen_paged_layers.count() == 0) self.max_layer_wave = 0;
        return next_gen;
    }

    pub fn thrashingActive(self: *const CachePlanner) bool {
        const n_paged = self.seen_paged_layers.count();
        if (n_paged <= 1 or self.max_layer_wave == 0) return false;
        if (self.capacity < self.max_layer_wave + 64) return false;
        return @as(u64, n_paged) * @as(u64, self.max_layer_wave) > @as(u64, self.capacity);
    }

    fn protectedBudget(self: *const CachePlanner) u32 {
        if (!self.thrashingActive()) return 0;
        const n_paged: u32 = @intCast(self.seen_paged_layers.count());
        // Size the streaming/probation window to hold 2 full cold waves simultaneously
        // (current GPU-in-flight layer + next layer's full async speculative prefetch):
        //   capacity - P >= 2 * (max_layer_wave - P / n_paged) + 32
        //   => P <= (capacity - 2*max_layer_wave - 32) * n_paged / (n_paged - 2)
        if (n_paged > 2 and self.capacity > 2 * self.max_layer_wave + 64) {
            const num: u64 = @as(u64, self.capacity - (2 * self.max_layer_wave + 32)) * @as(u64, n_paged);
            const p_double: u32 = @intCast(@min(num / @as(u64, n_paged - 2), @as(u64, self.capacity)));
            const max_p: u32 = self.capacity -| (self.max_layer_wave + 64);
            return @min(p_double, max_p);
        }
        const reserve = @min(self.capacity / 2, @max(self.max_layer_wave + 32, 64));
        return self.capacity -| reserve;
    }

    fn perLayerProtectedCap(self: *const CachePlanner) u32 {
        const total = self.protectedBudget();
        if (total == 0) return 0;
        const n_paged: u32 = @intCast(@max(@as(usize, 1), self.seen_paged_layers.count()));
        return total / n_paged;
    }

    fn adjustLayerProtected(self: *CachePlanner, key: BlockKey, delta: i32) void {
        const lk: LayerScopeKey = .{ .history_id = key.history_id, .layer = key.layer };
        if (delta > 0) {
            const gop = self.layer_protected_counts.getOrPut(self.allocator, lk) catch return;
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
            self.protected_count += 1;
        } else if (delta < 0) {
            if (self.layer_protected_counts.getPtr(lk)) |cnt| {
                cnt.* -|= 1;
            }
            self.protected_count -|= 1;
        }
    }

    /// Strictly O(1), allocation-free LRU recency refresh + fast protected promotion for
    /// actively-attended blocks during async GPU-LUT decode (never allocates or scans `freq_map`).
    pub fn touchAsyncHitSlot(self: *CachePlanner, slot_idx: u32) void {
        if (slot_idx >= self.meta.len) return;
        const m = &self.meta[slot_idx];
        if (!m.occupied) return;
        if (m.key.generation != self.currentGeneration(m.key.history_id)) return;
        m.last_plan_seq = self.plan_seq;
        m.prefetched = false;
        m.speculative = false;
        if (!m.protected and self.protected_count < self.protectedBudget()) {
            const lk: LayerScopeKey = .{ .history_id = m.key.history_id, .layer = m.key.layer };
            const cur_layer = self.layer_protected_counts.get(lk) orelse 0;
            if (cur_layer < self.perLayerProtectedCap()) {
                self.setSlotProtected(slot_idx, m.key, true);
            }
        }
    }

    fn setSlotProtected(self: *CachePlanner, slot_idx: u32, key: BlockKey, make_protected: bool) void {
        const m = &self.meta[slot_idx];
        if (m.protected == make_protected) return;
        self.detachFromDescriptor(slot_idx);
        m.protected = make_protected;
        self.adjustLayerProtected(key, if (make_protected) 1 else -1);
        self.appendHot(slot_idx) catch {};
    }

    fn tryPromoteProtected(self: *CachePlanner, slot_idx: u32, key: BlockKey, freq: u8, seq: u64) void {
        const m = &self.meta[slot_idx];
        if (m.protected or freq < 2) return;
        const total_cap = self.protectedBudget();
        if (total_cap == 0) return;
        const layer_cap = self.perLayerProtectedCap();
        const lk: LayerScopeKey = .{ .history_id = key.history_id, .layer = key.layer };
        const cur_layer = self.layer_protected_counts.get(lk) orelse 0;
        if (self.protected_count < total_cap and cur_layer < layer_cap) {
            self.setSlotProtected(slot_idx, key, true);
            return;
        }
        // Adaptive replacement: run every 4 demand plans and bound TOTAL inspected
        // slots at 16 so protected-tier upkeep stays strictly O(1) while converging fast.
        if (freq >= 3 and (self.demand_plan_count & 3) == 0 and cur_layer >= layer_cap and layer_cap > 0) {
            var weakest_slot: ?u32 = null;
            var weakest_freq: u8 = freq -| 1;
            var scanned: usize = 0;
            var d_idx = @min(self.prot_head, self.protected_desc.items.len);
            while (d_idx < self.protected_desc.items.len and scanned < 16) : (d_idx += 1) {
                const d = &self.protected_desc.items[d_idx];
                if (d.live == 0) {
                    if (d_idx == self.prot_head and d.len == DESCRIPTOR_SLOTS) self.prot_head = d_idx + 1;
                    continue;
                }
                for (d.slots[d.scan_pos..d.len]) |s_idx| {
                    if (s_idx == INVALID_SLOT) continue;
                    scanned += 1;
                    const sm = &self.meta[s_idx];
                    if (sm.occupied and sm.protected and sm.last_plan_seq != seq and
                        sm.key.history_id == key.history_id and sm.key.layer == key.layer)
                    {
                        const sf = self.freq_map.get(sm.key) orelse 0;
                        if (sf <= weakest_freq) {
                            weakest_freq = sf;
                            weakest_slot = s_idx;
                            if (sf <= 1) break;
                        }
                    }
                    if (scanned >= 16) break;
                }
            }
            if (weakest_slot) |ws| {
                const wk = self.meta[ws].key;
                self.setSlotProtected(ws, wk, false);
                self.setSlotProtected(slot_idx, key, true);
            }
        }
    }

    /// Three-stage planning for one layer (`resolve` -> `access` -> `emit`).
    /// Two-pass execution promotes all hits in `asks` BEFORE claiming miss slots so no hit
    /// requested in the same layer plan can ever be self-evicted by a miss in that plan.
    pub fn planLayer(self: *CachePlanner, asks: []const BlockAsk) !LayerPlan {
        return self.planLayerEx(asks, .{});
    }

    pub fn planLayerEx(self: *CachePlanner, asks: []const BlockAsk, opts: PlanOptions) !LayerPlan {
        self.plan_seq += 1;
        const seq = self.plan_seq;

        const out_slots = try self.allocator.alloc(u32, asks.len);
        errdefer self.allocator.free(out_slots);
        @memset(out_slots, INVALID_SLOT);

        try self.scratch_seen.resetForCount(self.allocator, asks.len);
        self.scratch_pending.clearRetainingCapacity();
        if (!opts.is_prefetch) {
            self.demand_plan_count += 1;
            // Periodic frequency aging so shifting decode topics adapt cleanly.
            if ((self.demand_plan_count & 511) == 0 and self.freq_map.count() > 0) {
                var fit = self.freq_map.valueIterator();
                while (fit.next()) |v| v.* >>= 1;
            }
            if (asks.len > 0) {
                const first_k = asks[0].key;
                if (!self.isLayerResident(first_k.history_id, first_k.layer)) {
                    try self.seen_paged_layers.put(self.allocator, .{
                        .history_id = first_k.history_id,
                        .layer = first_k.layer,
                    }, {});
                }
            }
        }

        var distinct_blocks: u32 = 0;
        var distinct_hits: u32 = 0;
        var distinct_protected_hits: u32 = 0;
        var distinct_spec_hits: u32 = 0;
        const track_freq = !opts.is_prefetch and (self.thrashingActive() or self.demand_plan_count <= 24);
        var cached_hist_id: u32 = std.math.maxInt(u32);
        var cached_hist_gen: u32 = 0;

        // Pass 1: deduplicate asks and promote ALL hits first.
        for (asks, 0..) |ask, i| {
            self.stats.total_asks += 1;
            if (ask.pinned) {
                out_slots[i] = INVALID_SLOT;
                continue;
            }
            var norm_key = ask.key;
            const cur_gen = if (norm_key.history_id == cached_hist_id)
                cached_hist_gen
            else blk: {
                cached_hist_id = norm_key.history_id;
                cached_hist_gen = self.currentGeneration(norm_key.history_id);
                break :blk cached_hist_gen;
            };
            if (norm_key.generation == 0) {
                norm_key.generation = cur_gen;
            }

            if (self.scratch_seen.get(norm_key)) |existing_tag| {
                // If a later ask is non-speculative (committed Row 0), clear speculative quarantine!
                if (!ask.speculative) {
                    if ((existing_tag & MISS_TAG) != 0) {
                        self.scratch_pending.items[existing_tag & ~MISS_TAG].speculative = false;
                    } else if (existing_tag < self.meta.len) {
                        self.meta[existing_tag].speculative = false;
                    }
                }
                out_slots[i] = existing_tag;
                self.stats.deduped_asks += 1;
                continue;
            }

            distinct_blocks += 1;
            var cur_freq: u8 = 0;
            if (track_freq and !ask.speculative) {
                const fgop = try self.freq_map.getOrPut(self.allocator, norm_key);
                if (!fgop.found_existing) fgop.value_ptr.* = 0;
                if (fgop.value_ptr.* < 255) fgop.value_ptr.* += 1;
                cur_freq = fgop.value_ptr.*;
            }

            if (self.map.get(norm_key)) |slot_idx| {
                const m = &self.meta[slot_idx];
                if (m.occupied and std.meta.eql(m.key, norm_key) and m.key.generation == cur_gen) {
                    if (!ask.speculative) {
                        m.speculative = false;
                        try self.promoteHot(slot_idx, seq);
                    } else {
                        m.last_plan_seq = seq;
                    }
                    if (!opts.is_prefetch) {
                        if (m.prefetched) {
                            m.prefetched = false;
                            distinct_spec_hits += 1;
                        }
                        if (m.protected) {
                            distinct_protected_hits += 1;
                        } else if (!ask.speculative and cur_freq >= 2) {
                            self.tryPromoteProtected(slot_idx, norm_key, cur_freq, seq);
                        }
                    }
                    out_slots[i] = slot_idx;
                    self.scratch_seen.putNoAlloc(norm_key, slot_idx);
                    distinct_hits += 1;
                    self.stats.distinct_hits += 1;
                    continue;
                }
                _ = self.map.remove(norm_key);
            }

            const p_idx: u32 = @intCast(self.scratch_pending.items.len);
            try self.scratch_pending.append(self.allocator, .{
                .key = norm_key,
                .ssd_block_id = ask.ssd_block_id,
                .speculative = ask.speculative,
            });
            const tag = MISS_TAG | p_idx;
            out_slots[i] = tag;
            self.scratch_seen.putNoAlloc(norm_key, tag);
        }
        if (!opts.is_prefetch and distinct_blocks > self.max_layer_wave) {
            self.max_layer_wave = distinct_blocks;
        }

        // Pass 2: claim slots for distinct misses (skipped completely on 100% RAM hits).
        var misses: []Miss = &.{};
        if (self.scratch_pending.items.len > 0) {
            misses = try self.allocator.alloc(Miss, self.scratch_pending.items.len);
            var claimed_count: usize = 0;
            errdefer {
                self.rollbackMisses(misses[0..claimed_count]);
                self.allocator.free(misses);
            }
            for (self.scratch_pending.items, 0..) |*pm, mi| {
                const claimed = self.claimSlot(seq, opts.is_prefetch) catch |err| {
                    if (opts.is_prefetch and err == error.PoolExhaustedForLayer) {
                        pm.resolved_slot = INVALID_SLOT;
                        break;
                    }
                    return err;
                };
                const m = &self.meta[claimed.slot_idx];
                m.key = pm.key;
                m.occupied = true;
                m.protected = false;
                m.prefetched = false;
                m.speculative = pm.speculative;
                m.last_plan_seq = seq;
                try self.appendHot(claimed.slot_idx);
                if (pm.speculative) {
                    self.spec_quarantine.append(self.allocator, claimed.slot_idx) catch {};
                }
                self.map.putNoAlloc(pm.key, claimed.slot_idx);
                if (track_freq and !pm.speculative) {
                    const freq = self.freq_map.get(pm.key) orelse 0;
                    if (freq >= 2) self.tryPromoteProtected(claimed.slot_idx, pm.key, freq, seq);
                }
                pm.resolved_slot = claimed.slot_idx;
                misses[mi] = .{
                    .key = pm.key,
                    .ssd_block_id = pm.ssd_block_id,
                    .slot_idx = claimed.slot_idx,
                    .evicted_key = claimed.evicted_key,
                    .reused_slot = claimed.reused_slot,
                    .evicted_protected = claimed.evicted_protected,
                    .evicted_last_plan_seq = claimed.evicted_last_plan_seq,
                };
                claimed_count = mi + 1;
                self.stats.distinct_misses += 1;
            }
            if (claimed_count < misses.len) {
                misses = try self.allocator.realloc(misses, claimed_count);
            }
            for (out_slots) |*sl| {
                if (sl.* != INVALID_SLOT and (sl.* & MISS_TAG) != 0) {
                    const p_idx = sl.* & ~MISS_TAG;
                    sl.* = if (p_idx < claimed_count) self.scratch_pending.items[p_idx].resolved_slot else INVALID_SLOT;
                }
            }
        }

        try self.maybeCompactDescriptors();

        return .{
            .slots = out_slots,
            .misses = misses,
            .distinct_blocks = distinct_blocks,
            .distinct_hits = distinct_hits,
            .distinct_protected_hits = distinct_protected_hits,
            .distinct_spec_hits = distinct_spec_hits,
        };
    }

    /// Atomically undo all slot claims recorded in `misses` after an NVMe read failure so
    /// previous resident metadata/slots remain intact and failed blocks never appear as false hits.
    pub fn rollbackMisses(self: *CachePlanner, misses: []const Miss) void {
        var i: usize = misses.len;
        while (i > 0) {
            i -= 1;
            const miss = misses[i];
            const slot_idx = miss.slot_idx;
            const m = &self.meta[slot_idx];
            _ = self.map.remove(miss.key);
            self.detachFromDescriptor(slot_idx);
            if (m.protected) {
                m.protected = false;
                self.adjustLayerProtected(miss.key, -1);
            }
            m.prefetched = false;
            if (miss.evicted_key) |ev_key| {
                m.key = ev_key;
                m.occupied = true;
                m.protected = miss.evicted_protected;
                m.last_plan_seq = miss.evicted_last_plan_seq;
                if (m.protected) self.adjustLayerProtected(ev_key, 1);
                self.appendHot(slot_idx) catch {};
                self.map.putNoAlloc(ev_key, slot_idx);
                self.stats.evictions -|= 1;
            } else {
                m.occupied = false;
                m.protected = false;
                m.last_plan_seq = 0;
                self.free_list.append(self.allocator, slot_idx) catch {};
            }
            self.stats.distinct_misses -|= 1;
        }
    }

    /// Install blocks preloaded from prefill warm-up directly at the hot end of the global pool.
    /// Returns the claimed slot index (or existing slot index if already resident).
    pub fn installWarmupBlock(self: *CachePlanner, key: BlockKey) !InstallResult {
        var norm_key = key;
        if (norm_key.generation == 0) norm_key.generation = self.currentGeneration(norm_key.history_id);
        if (self.map.get(norm_key)) |existing| {
            try self.promoteHot(existing, self.plan_seq);
            return .{ .slot_idx = existing, .already_resident = true, .reused_slot = true };
        }
        const claimed = try self.claimSlot(self.plan_seq, false);
        const m = &self.meta[claimed.slot_idx];
        m.key = norm_key;
        m.occupied = true;
        m.protected = false;
        m.last_plan_seq = self.plan_seq;
        try self.appendHot(claimed.slot_idx);
        self.map.putNoAlloc(norm_key, claimed.slot_idx);
        self.stats.warmup_installed += 1;
        return .{
            .slot_idx = claimed.slot_idx,
            .already_resident = false,
            .evicted_key = claimed.evicted_key,
            .reused_slot = claimed.reused_slot,
        };
    }

    /// Number of currently occupied slots in the pool.
    pub fn liveCount(self: *const CachePlanner) usize {
        return self.capacity - self.free_list.items.len;
    }

    fn chainFor(self: *CachePlanner, is_protected: bool) *std.ArrayList(Descriptor) {
        return if (is_protected) &self.protected_desc else &self.descriptors;
    }

    fn appendHot(self: *CachePlanner, slot_idx: u32) !void {
        const chain = self.chainFor(self.meta[slot_idx].protected);
        if (chain.items.len == 0 or
            chain.items[chain.items.len - 1].len >= DESCRIPTOR_SLOTS)
        {
            try chain.append(self.allocator, .{});
        }
        const d_idx: u32 = @intCast(chain.items.len - 1);
        const d = &chain.items[d_idx];
        const pos = d.len;
        d.slots[pos] = slot_idx;
        d.len += 1;
        d.live += 1;
        self.meta[slot_idx].desc_idx = d_idx;
        self.meta[slot_idx].desc_pos = pos;
    }

    fn detachFromDescriptor(self: *CachePlanner, slot_idx: u32) void {
        const m = &self.meta[slot_idx];
        if (m.desc_idx == INVALID_SLOT) return;
        const chain = self.chainFor(m.protected);
        if (m.desc_idx < chain.items.len) {
            const d = &chain.items[m.desc_idx];
            if (m.desc_pos < d.len and d.slots[m.desc_pos] == slot_idx) {
                d.slots[m.desc_pos] = INVALID_SLOT;
                d.live -|= 1;
                if (m.desc_pos == d.scan_pos) {
                    while (d.scan_pos < d.len and d.slots[d.scan_pos] == INVALID_SLOT) {
                        d.scan_pos += 1;
                    }
                }
            }
        }
        m.desc_idx = INVALID_SLOT;
        m.desc_pos = 0;
    }

    fn promoteHot(self: *CachePlanner, slot_idx: u32, seq: u64) !void {
        self.detachFromDescriptor(slot_idx);
        self.meta[slot_idx].last_plan_seq = seq;
        try self.appendHot(slot_idx);
    }

    fn evictSlot(self: *CachePlanner, s_idx: u32) ClaimResult {
        const m = &self.meta[s_idx];
        const evicted = m.key;
        const was_prot = m.protected;
        const prev_seq = m.last_plan_seq;
        self.detachFromDescriptor(s_idx);
        if (was_prot) {
            m.protected = false;
            self.adjustLayerProtected(evicted, -1);
        }
        m.prefetched = false;
        m.speculative = false;
        _ = self.map.remove(evicted);
        m.occupied = false;
        self.stats.evictions += 1;
        return .{
            .slot_idx = s_idx,
            .evicted_key = evicted,
            .reused_slot = true,
            .evicted_protected = was_prot,
            .evicted_last_plan_seq = prev_seq,
        };
    }

    fn reclaimInvalidatedSlot(self: *CachePlanner, s_idx: u32) ClaimResult {
        const m = &self.meta[s_idx];
        self.detachFromDescriptor(s_idx);
        if (m.protected) {
            m.protected = false;
            self.adjustLayerProtected(m.key, -1);
        }
        m.prefetched = false;
        _ = self.map.remove(m.key);
        m.occupied = false;
        self.stale_slot_count -|= 1;
        self.stats.invalidated_reclaims += 1;
        return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
    }

    fn claimSlot(self: *CachePlanner, seq: u64, is_prefetch: bool) !ClaimResult {
        if (self.free_list.items.len > 0) {
            return .{
                .slot_idx = self.free_list.pop().?,
                .evicted_key = null,
                .reused_slot = false,
            };
        }

        // Speculative quarantine fast path: reclaim aged speculative-only draft slots FIRST in O(1)
        // so rejected MTP drafts never evict committed working-set blocks.
        while (self.spec_q_head < self.spec_quarantine.items.len) {
            const s_idx = self.spec_quarantine.items[self.spec_q_head];
            const m = &self.meta[s_idx];
            if (!m.occupied or !m.speculative or m.protected) {
                self.spec_q_head += 1;
                continue;
            }
            const cur_gen = self.currentGeneration(m.key.history_id);
            if (m.key.generation != cur_gen) {
                self.spec_q_head += 1;
                return self.reclaimInvalidatedSlot(s_idx);
            }
            const q_age: u64 = @max(self.inflight_window_plans, @as(u64, @intCast(self.seen_paged_layers.count())) + 2);
            if (m.last_plan_seq + q_age > seq) break;
            self.spec_q_head += 1;
            if (self.spec_q_head >= 1024 and self.spec_q_head * 2 >= self.spec_quarantine.items.len) {
                const rem = self.spec_quarantine.items.len - self.spec_q_head;
                std.mem.copyForwards(u32, self.spec_quarantine.items[0..rem], self.spec_quarantine.items[self.spec_q_head..]);
                self.spec_quarantine.shrinkRetainingCapacity(rem);
                self.spec_q_head = 0;
            }
            return self.evictSlot(s_idx);
        }
        if (self.spec_q_head == self.spec_quarantine.items.len and self.spec_q_head > 0) {
            self.spec_quarantine.clearRetainingCapacity();
            self.spec_q_head = 0;
        }

        // Two-tier fast path: when `all_resident` layers exist alongside paged layers, prefer
        // evicting genuinely cold slots from already-non-resident layers (age >= non_resident_cold_age)
        // before breaking a zero-sync GPU-LUT `all_resident` layer.
        if (self.non_resident_cold_age > 0 and self.resident_mask.count() > 0) {
            var d_idx: usize = @max(self.prob_head, @min(self.cold_paged_cursor, self.descriptors.items.len));
            while (d_idx < self.descriptors.items.len) : (d_idx += 1) {
                const d = &self.descriptors.items[d_idx];
                if (d.live == 0) {
                    if (d_idx == self.cold_paged_cursor and d.len == DESCRIPTOR_SLOTS) self.cold_paged_cursor = d_idx + 1;
                    continue;
                }
                var saw_non_res_or_stale = false;
                for (d.slots[d.scan_pos..d.len]) |s_idx| {
                    if (s_idx == INVALID_SLOT) continue;
                    const m = &self.meta[s_idx];
                    if (!m.occupied) {
                        self.detachFromDescriptor(s_idx);
                        return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                    }
                    const cur_gen = self.currentGeneration(m.key.history_id);
                    if (m.key.generation != cur_gen) return self.reclaimInvalidatedSlot(s_idx);
                    if (self.isLayerResident(m.key.history_id, m.key.layer)) continue;
                    saw_non_res_or_stale = true;
                    if (m.last_plan_seq == seq) continue;
                    if (seq >= self.non_resident_cold_age and m.last_plan_seq <= seq - self.non_resident_cold_age) {
                        return self.evictSlot(s_idx);
                    }
                }
                if (!saw_non_res_or_stale and d_idx == self.cold_paged_cursor and d.len == DESCRIPTOR_SLOTS) {
                    self.cold_paged_cursor = d_idx + 1;
                }
            }
        }

        // O(1) amortized probation-chain pass: scans ONLY non-protected slots starting from `prob_head`
        // and `d.scan_pos`. Because `descriptors` is monotonically non-decreasing in `last_plan_seq`,
        // once we reach a live valid slot inside `inflight_window_plans` (and no stale histories remain),
        // no later slot can be older — break immediately in O(1)!
        var fallback_probation: ?u32 = null;
        const has_stale = self.stale_slot_count > 0;
        var d_idx: usize = @min(self.prob_head, self.descriptors.items.len);
        prob_loop: while (d_idx < self.descriptors.items.len) : (d_idx += 1) {
            const d = &self.descriptors.items[d_idx];
            if (d.live == 0) {
                if (d_idx == self.prob_head and d.len == DESCRIPTOR_SLOTS) self.prob_head = d_idx + 1;
                continue;
            }
            while (d.scan_pos < d.len and d.slots[d.scan_pos] == INVALID_SLOT) d.scan_pos += 1;
            for (d.slots[d.scan_pos..d.len]) |s_idx| {
                if (s_idx == INVALID_SLOT) continue;
                const m = &self.meta[s_idx];
                if (!m.occupied) {
                    self.detachFromDescriptor(s_idx);
                    return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                }
                if (has_stale) {
                    const cur_gen = self.currentGeneration(m.key.history_id);
                    if (m.key.generation != cur_gen) {
                        return self.reclaimInvalidatedSlot(s_idx);
                    }
                }
                if (m.last_plan_seq == seq) {
                    if (!has_stale) break :prob_loop;
                    continue;
                }
                if (seq >= self.inflight_window_plans and m.last_plan_seq <= seq - self.inflight_window_plans) {
                    return self.evictSlot(s_idx);
                }
                if (fallback_probation == null) fallback_probation = s_idx;
                if (!has_stale) break :prob_loop;
            }
        }
        // Prefetch NEVER evicts in-flight GPU slots or protected hot slots.
        if (is_prefetch) return error.PoolExhaustedForLayer;
        if (fallback_probation) |s_idx| return self.evictSlot(s_idx);

        // Last-resort demand fallback: evict coldest slot from `protected_desc`.
        var fallback_protected_any: ?u32 = null;
        var p_idx: usize = @min(self.prot_head, self.protected_desc.items.len);
        prot_loop: while (p_idx < self.protected_desc.items.len) : (p_idx += 1) {
            const d = &self.protected_desc.items[p_idx];
            if (d.live == 0) {
                if (p_idx == self.prot_head and d.len == DESCRIPTOR_SLOTS) self.prot_head = p_idx + 1;
                continue;
            }
            while (d.scan_pos < d.len and d.slots[d.scan_pos] == INVALID_SLOT) d.scan_pos += 1;
            for (d.slots[d.scan_pos..d.len]) |s_idx| {
                if (s_idx == INVALID_SLOT) continue;
                const m = &self.meta[s_idx];
                if (!m.occupied) {
                    self.detachFromDescriptor(s_idx);
                    return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                }
                if (has_stale) {
                    const cur_gen = self.currentGeneration(m.key.history_id);
                    if (m.key.generation != cur_gen) return self.reclaimInvalidatedSlot(s_idx);
                }
                if (m.last_plan_seq == seq) {
                    if (!has_stale) break :prot_loop;
                    continue;
                }
                if (seq >= self.inflight_window_plans and m.last_plan_seq <= seq - self.inflight_window_plans) {
                    return self.evictSlot(s_idx);
                }
                if (fallback_protected_any == null) fallback_protected_any = s_idx;
                if (!has_stale) break :prot_loop;
            }
        }
        if (fallback_protected_any) |s_idx| return self.evictSlot(s_idx);
        return error.PoolExhaustedForLayer;
    }

    fn compactChain(self: *CachePlanner, chain: *std.ArrayList(Descriptor), head: *usize) !void {
        const n_desc = chain.items.len;
        if (n_desc <= 2) return;
        const max_desc = (self.capacity / DESCRIPTOR_SLOTS) * 2 + 4;
        if (n_desc <= max_desc) return;

        var next: std.ArrayList(Descriptor) = .empty;
        errdefer next.deinit(self.allocator);
        try next.append(self.allocator, .{});

        for (chain.items[head.*..]) |*d| {
            if (d.live == 0) continue;
            for (d.slots[d.scan_pos..d.len]) |s_idx| {
                if (s_idx == INVALID_SLOT) continue;
                if (next.items[next.items.len - 1].len >= DESCRIPTOR_SLOTS) {
                    try next.append(self.allocator, .{});
                }
                const d_idx: u32 = @intCast(next.items.len - 1);
                const dst = &next.items[d_idx];
                const pos = dst.len;
                dst.slots[pos] = s_idx;
                dst.len += 1;
                dst.live += 1;
                self.meta[s_idx].desc_idx = d_idx;
                self.meta[s_idx].desc_pos = pos;
            }
        }
        chain.deinit(self.allocator);
        chain.* = next;
        head.* = 0;
        self.stats.compactions += 1;
    }

    /// Compact sparse cold descriptors into dense cold-to-hot chains when fragmentation grows.
    fn maybeCompactDescriptors(self: *CachePlanner) !void {
        const before = self.stats.compactions;
        try self.compactChain(&self.descriptors, &self.prob_head);
        if (self.stats.compactions != before) self.cold_paged_cursor = 0;
        try self.compactChain(&self.protected_desc, &self.prot_head);
    }
};

/// Best-effort prefill tail warm-up tracker (MFlashKV Section 6.3).
/// Tracks the last token within the trailing `min(L_ext, 512)` prompt tokens that selected each
/// `(layer, block_id)`, then ranks blocks by recency so decode starts warm before step 1.
pub const PrefillWarmup = struct {
    allocator: std.mem.Allocator,
    tail_window: usize,
    last_touch: std.AutoHashMapUnmanaged(TouchKey, u32) = .{},

    const TouchKey = struct {
        layer: u16,
        block_id: u32,
    };

    pub const Candidate = struct {
        block_id: u32,
        last_token: u32,
    };

    pub fn init(allocator: std.mem.Allocator, tail_window: usize) PrefillWarmup {
        return .{
            .allocator = allocator,
            .tail_window = if (tail_window == 0) DEFAULT_WARMUP_TAIL_TOKENS else tail_window,
        };
    }

    pub fn deinit(self: *PrefillWarmup) void {
        self.last_touch.deinit(self.allocator);
    }

    pub fn reset(self: *PrefillWarmup) void {
        self.last_touch.clearRetainingCapacity();
    }

    /// Record that prefill token `token_pos` (within an extension of length `ext_len`) selected
    /// `block_id` at `layer`. Tokens outside the trailing `min(ext_len, tail_window)` are ignored.
    pub fn recordSelection(self: *PrefillWarmup, layer: u16, block_id: u32, token_pos: u32, ext_len: u32) !void {
        const win: u32 = @intCast(@min(ext_len, self.tail_window));
        if (ext_len > win and token_pos < ext_len - win) return;
        const k: TouchKey = .{ .layer = layer, .block_id = block_id };
        const gop = try self.last_touch.getOrPut(self.allocator, k);
        if (!gop.found_existing or token_pos > gop.value_ptr.*) {
            gop.value_ptr.* = token_pos;
        }
    }

    /// Collect up to `quota` most recently touched blocks for `layer`, sorted newest-first.
    pub fn topBlocksForLayer(self: *const PrefillWarmup, allocator: std.mem.Allocator, layer: u16, quota: usize) ![]u32 {
        var cands: std.ArrayList(Candidate) = .empty;
        defer cands.deinit(allocator);
        var it = self.last_touch.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.layer == layer) {
                try cands.append(allocator, .{ .block_id = e.key_ptr.block_id, .last_token = e.value_ptr.* });
            }
        }
        std.mem.sort(Candidate, cands.items, {}, struct {
            fn desc(_: void, a: Candidate, b: Candidate) bool {
                if (a.last_token != b.last_token) return a.last_token > b.last_token;
                return a.block_id < b.block_id;
            }
        }.desc);
        const take = @min(quota, cands.items.len);
        const out = try allocator.alloc(u32, take);
        for (cands.items[0..take], out) |c, *dst| dst.* = c.block_id;
        return out;
    }
};

// ── Tests ──

const testing = std.testing;

test "mflash_planner: exact-LRU deduplication, cross-layer sharing, and O(1) generation invalidation" {
    var planner = try CachePlanner.init(testing.allocator, 4);
    defer planner.deinit();

    // Layer 0 asks for blocks {10, 20, 10 (dup speculative token), 99 (pinned sink)}.
    var p0 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 20 }, .ssd_block_id = 101 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 99 }, .ssd_block_id = 199, .pinned = true },
    });
    defer p0.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 2), p0.distinct_blocks);
    try testing.expectEqual(@as(u32, 0), p0.distinct_hits);
    try testing.expectEqual(@as(usize, 2), p0.misses.len);
    try testing.expectEqual(p0.slots[0], p0.slots[2]); // deduped onto identical slot
    try testing.expectEqual(INVALID_SLOT, p0.slots[3]); // pinned bypasses LRU pool

    // Layer 1 (different layer, different history 2) shares the global pool for blocks {30, 40}.
    var p1 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 2, .layer = 1, .block_id = 30 }, .ssd_block_id = 200 },
        .{ .key = .{ .history_id = 2, .layer = 1, .block_id = 40 }, .ssd_block_id = 201 },
    });
    defer p1.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), p1.misses.len);
    try testing.expectEqual(@as(usize, 4), planner.liveCount());

    // Touch block (h1, L0, 10) -> promotes to hot end; (h1, L0, 20) is now coldest.
    var p2 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
    });
    defer p2.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 1), p2.distinct_hits);
    try testing.expectEqual(@as(usize, 0), p2.misses.len);

    // New block (h1, L2, 50) must evict coldest live slot (h1, L0, 20), NOT recently-used (h1, L0, 10)!
    var p3 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 2, .block_id = 50 }, .ssd_block_id = 300 },
    });
    defer p3.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), p3.misses.len);
    try testing.expectEqual(p0.slots[1], p3.misses[0].slot_idx); // evicted block 20's slot

    // O(1) invalidation of history 2 -> next miss reclaims history 2's stale slot without evicting live history 1!
    _ = try planner.invalidateHistory(2);
    var p4 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 3, .block_id = 60 }, .ssd_block_id = 400 },
    });
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), p4.misses.len);
    try testing.expect(p4.misses[0].slot_idx == p1.slots[0] or p4.misses[0].slot_idx == p1.slots[1]);
    try testing.expectEqual(@as(u64, 1), planner.stats.invalidated_reclaims);
}

test "mflash_planner: prefill tail warm-up picks trailing 512-token union newest-first within quota" {
    var wu = PrefillWarmup.init(testing.allocator, 4);
    defer wu.deinit();

    // ext_len = 10, tail window = 4 -> only token_pos in [6..9] count.
    try wu.recordSelection(0, 100, 2, 10); // outside tail -> ignored
    try wu.recordSelection(0, 101, 6, 10);
    try wu.recordSelection(0, 102, 8, 10);
    try wu.recordSelection(0, 101, 9, 10); // re-touched at newest token 9!
    try wu.recordSelection(0, 103, 7, 10);
    try wu.recordSelection(1, 200, 9, 10); // different layer

    const top2 = try wu.topBlocksForLayer(testing.allocator, 0, 2);
    defer testing.allocator.free(top2);
    try testing.expectEqualSlices(u32, &.{ 101, 102 }, top2);
}
