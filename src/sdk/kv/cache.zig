//! The engine's per-slot KV cache (`KVCache`): dense or affine-quantized K/V per layer, grown in place, with
//! snapshots for rollback. In the SDK so a plugin that drives a trunk holds one without the engine.

const std = @import("std");
const env = @import("../../env.zig");
const naxAvailable = @import("../../mlx/device.zig").naxAvailable;
const mlx = @import("../../mlx/ffi.zig");
const kv_quant = @import("../blocks/attention/kv_quant.zig");
const KVQuantConfig = kv_quant.KVQuantConfig;
const log = @import("../util/log.zig");
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;
const DenseKVView = @import("../blocks/attention/kv_view.zig").DenseKVView;

pub fn arrayBytes(arr: mlx.mlx_array) u64 {
    if (arr.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
}

// ── KV Cache (standard attention) ──

pub const KVCacheEntry = struct {
    // Storage. In `off` (dense bf16) mode `keys`/`values` are the full
    // [B,H,T,D] buffers and the `*_scales`/`*_biases` fields stay null. In
    // `affine` mode `keys`/`values` hold packed uint32 codes
    // ([B,H,T, D*bits/32]) and the matching scales/biases hold
    // [B,H,T, D/group_size] bf16. Switched on `KVCache.config.scheme`.
    keys: mlx.mlx_array,
    values: mlx.mlx_array,
    keys_scales: mlx.mlx_array,
    keys_biases: mlx.mlx_array,
    values_scales: mlx.mlx_array,
    values_biases: mlx.mlx_array,

    // Seal (scheme == .seal): raw pending tail rows (< seal_block tokens)
    // and per-block mean offsets [B,H,nb,D]; the affine banks above hold
    // the quantized residual for the first `offset` sealed rows.
    k_tail: mlx.mlx_array,
    v_tail: mlx.mlx_array,
    k_means: mlx.mlx_array,
    v_means: mlx.mlx_array,

    // Views: same layout as the storage fields above but trimmed to
    // [..., offset, ...] (or last `sw` entries during sliding-window decode).
    // SDPA reads dense arrays via `KVCache.denseView`; in `off` mode the
    // dense pair aliases `key_view`/`value_view`, in `affine` mode the
    // dense pair is freshly dequantized from these triples on read.
    key_view: mlx.mlx_array,
    value_view: mlx.mlx_array,
    key_scales_view: mlx.mlx_array,
    key_biases_view: mlx.mlx_array,
    value_scales_view: mlx.mlx_array,
    value_biases_view: mlx.mlx_array,

    offset: usize, // logical token count (may be < buffer capacity)
    initialized: bool,
    /// Absolute position of buffer row 0: a sliding ring (`KVCache.updateSliding`) drops the
    /// rows behind its window, so buffer row i holds token `base + i`.
    base: usize = 0,
    /// Rows a sliding ring keeps behind its write head, and the window every restore must still
    /// cover. 0 = a full buffer that never drops a row.
    keep: usize = 0,
    window: usize = 0,
    shared_view: bool = false,
    /// Rows the restored snapshot had written; only read while `shared_view`.
    shared_rows: usize = 0,

    /// Read-only shared prefix segment (dense bf16 mode, `keep == 0`). When
    /// `prefix_len > 0`, logical rows `[0, prefix_len)` live in `prefix_keys` /
    /// `prefix_values` and `[prefix_len, offset)` live in private tail `keys` / `values`.
    prefix_keys: mlx.mlx_array = .{ .ctx = null },
    prefix_values: mlx.mlx_array = .{ .ctx = null },
    prefix_key_view: mlx.mlx_array = .{ .ctx = null },
    prefix_value_view: mlx.mlx_array = .{ .ctx = null },
    prefix_len: usize = 0,
};

pub fn newEmptyKVEntry() KVCacheEntry {
    return .{
        .keys = mlx.mlx_array_new(),
        .values = mlx.mlx_array_new(),
        .keys_scales = mlx.mlx_array_new(),
        .keys_biases = mlx.mlx_array_new(),
        .values_scales = mlx.mlx_array_new(),
        .values_biases = mlx.mlx_array_new(),
        .k_tail = mlx.mlx_array_new(),
        .v_tail = mlx.mlx_array_new(),
        .k_means = mlx.mlx_array_new(),
        .v_means = mlx.mlx_array_new(),
        .key_view = mlx.mlx_array_new(),
        .value_view = mlx.mlx_array_new(),
        .key_scales_view = mlx.mlx_array_new(),
        .key_biases_view = mlx.mlx_array_new(),
        .value_scales_view = mlx.mlx_array_new(),
        .value_biases_view = mlx.mlx_array_new(),
        .offset = 0,
        .initialized = false,
        .prefix_keys = mlx.mlx_array_new(),
        .prefix_values = mlx.mlx_array_new(),
        .prefix_key_view = mlx.mlx_array_new(),
        .prefix_value_view = mlx.mlx_array_new(),
        .prefix_len = 0,
    };
}

/// Reset a cache entry to the empty state, freeing all storage + view
/// handles. Mirror of the per-entry reset in `KVCache.restore`; used by the
/// disk tier (kv_disk_cache.zig) when installing restored buffers.
pub fn resetKVEntry(e: *KVCacheEntry) void {
    freeKVEntry(e);
    e.* = newEmptyKVEntry();
}

pub fn freeKVEntry(e: *KVCacheEntry) void {
    _ = mlx.mlx_array_free(e.keys);
    _ = mlx.mlx_array_free(e.values);
    _ = mlx.mlx_array_free(e.keys_scales);
    _ = mlx.mlx_array_free(e.keys_biases);
    _ = mlx.mlx_array_free(e.values_scales);
    _ = mlx.mlx_array_free(e.values_biases);
    _ = mlx.mlx_array_free(e.k_tail);
    _ = mlx.mlx_array_free(e.v_tail);
    _ = mlx.mlx_array_free(e.k_means);
    _ = mlx.mlx_array_free(e.v_means);
    _ = mlx.mlx_array_free(e.key_view);
    _ = mlx.mlx_array_free(e.value_view);
    _ = mlx.mlx_array_free(e.key_scales_view);
    _ = mlx.mlx_array_free(e.key_biases_view);
    _ = mlx.mlx_array_free(e.value_scales_view);
    _ = mlx.mlx_array_free(e.value_biases_view);
    _ = mlx.mlx_array_free(e.prefix_keys);
    _ = mlx.mlx_array_free(e.prefix_values);
    _ = mlx.mlx_array_free(e.prefix_key_view);
    _ = mlx.mlx_array_free(e.prefix_value_view);
}

pub const KVCache = struct {
    /// Minimum shared-prefix length (tokens) to freeze into a read-only prefix segment on first write.
    pub const MIN_SPLIT_PREFIX: usize = 4096;
    /// Without NAX the per-step prefix+tail read costs more than the copy it saves on a short prefix: on M4 Max,
    /// 16 slots over a 6.7K-token shared prefix decoded 8.5% slower split, while 13.4K and up came out ahead.
    pub const MIN_SPLIT_PREFIX_NON_NAX: usize = 12288;

    pub fn splitPrefixMin(nax: bool) usize {
        return if (nax) MIN_SPLIT_PREFIX else MIN_SPLIT_PREFIX_NON_NAX;
    }

    entries: []KVCacheEntry,
    step: usize, // absolute sequence position (not affected by sliding window trimming)
    allocator: std.mem.Allocator,
    config: KVQuantConfig,
    /// Capacity, in tokens, this cache was asked to hold up front (the admission bill's
    /// `reservedCacheTokens`). A grow is not in place, so a long prefill's peak carried a
    /// second copy of ~6 GB of KV at 458k; reserving on the first grow removes the transient.
    reserve_tokens: usize = 0,
    /// The most tokens a grow allocates for: the context plus the widest verify (0: no limit). The proportional
    /// policy's slack past it would never be written.
    grow_limit: usize = 0,
    /// Opt-in for QSA dense-KV models: freeze long restored prefixes read-only instead of COW copying them.
    split_prefix_enabled: bool = false,
    /// Per-cache threshold; null takes the GPU's (`splitPrefixMin`). Lowered in unit tests.
    min_split_prefix: ?usize = null,

    pub fn init(allocator: std.mem.Allocator, num_layers: u32) !KVCache {
        return initWithConfig(allocator, num_layers, KVQuantConfig.dense);
    }

    pub fn initWithConfig(allocator: std.mem.Allocator, num_layers: u32, config: KVQuantConfig) !KVCache {
        const entries = try allocator.alloc(KVCacheEntry, num_layers);
        errdefer allocator.free(entries);
        for (entries) |*e| {
            e.* = newEmptyKVEntry();
        }
        return .{ .entries = entries, .step = 0, .allocator = allocator, .config = config };
    }

    pub fn deinit(self: *KVCache) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
        }
        self.allocator.free(self.entries);
    }

    /// Swap this cache for a freshly-built one under `config`. BUILD FIRST,
    /// then free: `initWithConfig` is fallible, and a caller that reached it
    /// through `cache.deinit(); cache = try init(...)` left a FREED cache
    /// installed on the Transformer on the error path, whose own `deinit`
    /// then freed every handle a second time. The class is "a fallible
    /// re-init behind a deinit"; keeping the order inside ONE helper is what
    /// stops it recurring, so the call sites are scan-pinned to use it.
    pub fn reinit(self: *KVCache, num_layers: u32, config: KVQuantConfig) !void {
        var fresh = try initWithConfig(self.allocator, num_layers, config);
        fresh.split_prefix_enabled = self.split_prefix_enabled;
        fresh.min_split_prefix = self.min_split_prefix;
        self.deinit();
        self.* = fresh;
    }

    fn splitMin(self: *const KVCache) usize {
        return self.min_split_prefix orelse splitPrefixMin(naxAvailable());
    }

    /// Whether a warm restore of `matched` tokens will freeze its prefix read-only on first write
    /// instead of copying the full prefix buffer (used by admission billing).
    pub fn willSplitSharedPrefix(self: *const KVCache, matched: usize) bool {
        if (!self.split_prefix_enabled or self.config.scheme != .off) return false;
        if (matched < self.splitMin()) return false;
        var has_init = false;
        for (self.entries) |e| {
            if (!e.initialized) continue;
            has_init = true;
            if (e.keep > 0 or e.base > 0) return false;
        }
        return has_init;
    }

    /// Capture cache state for speculative-decoding rollback (PLD/drafter).
    /// GPU bytes of the buffers this cache owns. A restored share is billed to
    /// the hot-cache entry that owns its buffer.
    pub fn residentBytes(self: *const KVCache) u64 {
        var total: u64 = 0;
        for (self.entries) |e| {
            if (!e.initialized or e.shared_view) continue;
            inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |arr| {
                total += arrayBytes(arr);
            }
        }
        return total;
    }

    /// Snapshots own array handles that share the underlying buffer with the
    /// source via refcount — cheap (no data copy) and immune to subsequent
    /// `update()` calls (which create new buffer handles when growing).
    /// `*_view` fields are excluded because `update()` recreates them every
    /// call.
    pub fn snapshot(self: *const KVCache) !KVCacheSnapshot {
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*e| freeKVEntry(e);
            self.allocator.free(out);
        }
        for (self.entries, 0..) |src, i| {
            out[i] = newEmptyKVEntry();
            built = i + 1;
            out[i].offset = src.offset;
            out[i].initialized = src.initialized;
            out[i].base = src.base;
            out[i].keep = src.keep;
            out[i].window = src.window;
            out[i].prefix_len = src.prefix_len;
            if (src.initialized) {
                if (src.prefix_len > 0) {
                    try mlx.check(mlx.mlx_array_set(&out[i].prefix_keys, src.prefix_keys));
                    try mlx.check(mlx.mlx_array_set(&out[i].prefix_values, src.prefix_values));
                }
                if (src.keys.ctx != null) try mlx.check(mlx.mlx_array_set(&out[i].keys, src.keys));
                if (src.values.ctx != null) try mlx.check(mlx.mlx_array_set(&out[i].values, src.values));
                if (self.config.scheme != .off) {
                    try mlx.check(mlx.mlx_array_set(&out[i].keys_scales, src.keys_scales));
                    try mlx.check(mlx.mlx_array_set(&out[i].keys_biases, src.keys_biases));
                    try mlx.check(mlx.mlx_array_set(&out[i].values_scales, src.values_scales));
                    try mlx.check(mlx.mlx_array_set(&out[i].values_biases, src.values_biases));
                }
            }
        }
        return .{ .entries = out, .step = self.step, .allocator = self.allocator, .config = self.config };
    }

    /// Replace cache state with `snap`. Frees current entries' arrays first;
    /// re-binds via refcount-share from snapshot. After restore, the next
    /// `update()` will recreate `*_view` fields from the restored buffers.
    pub fn restore(self: *KVCache, snap: *const KVCacheSnapshot) !void {
        std.debug.assert(self.entries.len == snap.entries.len);
        for (self.entries, snap.entries) |*dst, src| {
            freeKVEntry(dst);
            dst.* = newEmptyKVEntry();
            dst.offset = src.offset;
            dst.initialized = src.initialized;
            dst.base = src.base;
            dst.keep = src.keep;
            dst.window = src.window;
            dst.prefix_len = src.prefix_len;
            if (src.initialized) {
                if (src.prefix_len > 0) {
                    try mlx.check(mlx.mlx_array_set(&dst.prefix_keys, src.prefix_keys));
                    try mlx.check(mlx.mlx_array_set(&dst.prefix_values, src.prefix_values));
                }
                if (src.keys.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.keys, src.keys));
                if (src.values.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.values, src.values));
                if (self.config.scheme != .off) {
                    try mlx.check(mlx.mlx_array_set(&dst.keys_scales, src.keys_scales));
                    try mlx.check(mlx.mlx_array_set(&dst.keys_biases, src.keys_biases));
                    try mlx.check(mlx.mlx_array_set(&dst.values_scales, src.values_scales));
                    try mlx.check(mlx.mlx_array_set(&dst.values_biases, src.values_biases));
                }
                dst.shared_view = true;
                dst.shared_rows = src.offset - src.base;
            }
            if (self.config.scheme == .seal) {
                if (src.k_tail.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.k_tail, src.k_tail));
                if (src.v_tail.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.v_tail, src.v_tail));
                if (src.k_means.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.k_means, src.k_means));
                if (src.v_means.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.v_means, src.v_means));
            }
        }
        self.step = snap.step;
    }

    /// What a restore at `pos` (null: where the rings stand) needs from every sliding ring, copied: the window behind
    /// it and `tail_slack` rows more, from a `ring_drop_align` boundary; the other layers left empty. Decode moves a
    /// ring past its prompt, so a later turn that leaves the answer early restores here (`restoreRingTail`). Null when
    /// no ring holds those rows.
    pub fn ringTail(self: *const KVCache, at: ?usize, s: mlx.mlx_stream) !?KVCacheSnapshot {
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        for (out) |*e| e.* = newEmptyKVEntry();
        var snap: KVCacheSnapshot = .{ .entries = out, .step = 0, .allocator = self.allocator, .config = self.config };
        errdefer snap.deinit();
        var rings: usize = 0;
        for (self.entries, out) |src, *dst| {
            if (!src.initialized or src.keep == 0 or src.window == 0) continue;
            const pos = at orelse src.offset;
            snap.step = pos;
            const from = (pos -| (src.window + tail_slack)) / ring_drop_align * ring_drop_align;
            if (from < src.base or pos > src.offset) {
                snap.deinit();
                return null;
            }
            dst.offset = pos;
            dst.initialized = true;
            dst.base = from;
            dst.keep = src.keep;
            dst.window = src.window;
            const a = from - src.base;
            const b = pos - src.base;
            inline for (.{ "keys", "values", "keys_scales", "keys_biases", "values_scales", "values_biases" }, 0..) |f, k| {
                if (k < 2 or self.config.scheme != .off) {
                    const copy = try sliceRowsOwned(@field(src, f), a, b, s);
                    _ = mlx.mlx_array_free(@field(dst.*, f));
                    @field(dst.*, f) = copy;
                }
            }
            rings += 1;
        }
        if (rings == 0) {
            snap.deinit();
            return null;
        }
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (out) |*e| {
            if (!e.initialized) continue;
            inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, arr);
            }
        }
        try mlx.check(mlx.mlx_eval(vec));
        return snap;
    }

    /// Bind a `ringTail` over the ring layers of a cache just restored from its entry: they then stand at the
    /// tail's position, sharing its rows (a write grows into a fresh buffer). Every other layer is untouched.
    pub fn restoreRingTail(self: *KVCache, tail: *const KVCacheSnapshot) !void {
        std.debug.assert(self.entries.len == tail.entries.len);
        for (self.entries, tail.entries) |*dst, src| {
            if (!src.initialized) continue;
            freeKVEntry(dst);
            dst.* = newEmptyKVEntry();
            dst.offset = src.offset;
            dst.initialized = true;
            dst.base = src.base;
            dst.keep = src.keep;
            dst.window = src.window;
            try mlx.check(mlx.mlx_array_set(&dst.keys, src.keys));
            try mlx.check(mlx.mlx_array_set(&dst.values, src.values));
            if (self.config.scheme != .off) {
                try mlx.check(mlx.mlx_array_set(&dst.keys_scales, src.keys_scales));
                try mlx.check(mlx.mlx_array_set(&dst.keys_biases, src.keys_biases));
                try mlx.check(mlx.mlx_array_set(&dst.values_scales, src.values_scales));
                try mlx.check(mlx.mlx_array_set(&dst.values_biases, src.values_biases));
            }
            if (self.config.scheme == .seal) {
                if (src.k_tail.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.k_tail, src.k_tail));
                if (src.v_tail.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.v_tail, src.v_tail));
                if (src.k_means.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.k_means, src.k_means));
                if (src.v_means.ctx != null) try mlx.check(mlx.mlx_array_set(&dst.v_means, src.v_means));
            }
            dst.shared_view = true;
            dst.shared_rows = src.offset - src.base;
        }
    }

    const chunk_step = 256;

    /// Cap on the slack a single growth event adds, in tokens. Keeps the
    /// proportional term from over-allocating at very long context (25% of
    /// 200 K would be 50 K tokens of headroom).
    const max_grow_tokens = 8192;

    /// PURE: the capacity the K/V buffers must be grown to so `needed` tokens
    /// fit.
    ///
    /// Growing by a fixed `chunk_step` would mean one grow-copy-free every 256 tokens, and
    /// every superseded buffer is orphaned: MLX only reuses a cached buffer
    /// when `cached_size < requested + 2*page_size` (`buffer_cache.h`), and the
    /// next KV buffer is a full chunk past that ~32 KB tolerance. On a 64
    /// KiB/token model at 89 K context that strands ~5.6 GB per 256 generated
    /// tokens in MLX's allocator pool — invisible to `active_bytes`, which is
    /// how the reporter's process reached 81 GB while the panel read 19.6.
    ///
    /// Proportional growth (+25%, floored at one chunk, capped at
    /// `max_grow_tokens`) turns that into ~27 growth events over a 100 K-token
    /// walk instead of 391.
    pub fn nextCapacity(current_cap: usize, needed: usize) usize {
        if (needed <= current_cap) return current_cap;
        const grow = @min(@max(current_cap / 4, chunk_step), max_grow_tokens);
        const target = @max(needed, current_cap + grow);
        const n_chunks = (target + chunk_step - 1) / chunk_step;
        return n_chunks * chunk_step;
    }

    /// Tokens of capacity a request reserves: prompt + allowed generation + one chunk of slack.
    /// The one definition; `server.reservedCacheTokens` delegates here.
    pub fn reservedTokens(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
        // Short prompts keep the proportional policy: reserving costs them `max_tokens` of KV they may never use.
        if (seq < RESERVE_MIN_TOKENS) return 0;
        // An omitted `max_tokens` is maxInt(u32)/4 (~26 TB of KV), so bound by the context AND
        // by the generation headroom: reserving `ctx - prompt` billed 13 GB at 383k on a
        // 1M-context qwen4_exp. `ctx == 0` = unknown, no clamp.
        const want: u64 = @min(max_tokens, RESERVE_GEN_HEADROOM);
        const head_room: u64 = if (ctx > seq) @min(want, ctx - seq) else if (ctx > 0) 0 else want;
        return seq +| head_room +| @max(chunk, 1);
    }

    /// Tokens of generation the reservation pre-buys. Past it a decode grow takes the ordinary
    /// +25% policy, which happens between decode steps, never inside a chunk's lazy graph.
    /// 8192 covers essentially every real request at ~100 MB of KV on qwen4_exp at 8-bit.
    pub const RESERVE_GEN_HEADROOM: u64 = 8192;

    /// Prompt length at or above which a request reserves its capacity; below it the flat
    /// runtime floor already covers the transient.
    pub const RESERVE_MIN_TOKENS: u64 = 32768;

    /// How many times a KV capacity buffer actually grew (the moments a second copy of the whole cache exists).
    pub var kv_cap_buf_grows: usize = 0;

    /// Ask this cache to hold `tokens` up front. Idempotent and monotone.
    pub fn reserve(self: *KVCache, tokens: usize) void {
        if (tokens > self.reserve_tokens) self.reserve_tokens = tokens;
    }

    /// Hold every grow to `tokens` (the context plus the widest verify), rounded up to a chunk.
    pub fn limitGrowth(self: *KVCache, tokens: usize) void {
        self.grow_limit = tokens;
    }

    /// The capacity a grow takes: the proportional policy, raised to the reservation when there is one, and held to
    /// `grow_limit` (`limitedCapacity`).
    pub fn nextCapacityReserved(self: *const KVCache, current_cap: usize, needed: usize) usize {
        const policy = nextCapacity(current_cap, needed);
        if (self.reserve_tokens <= policy) return limitedCapacity(policy, needed, self.grow_limit);
        // Round the reservation the same way the policy rounds.
        const n_chunks = (self.reserve_tokens + chunk_step - 1) / chunk_step;
        return limitedCapacity(n_chunks * chunk_step, needed, self.grow_limit);
    }

    /// PURE: a grow's capacity `want` held to `limit` rounded up to a chunk (0: no limit); a write past the limit
    /// keeps `want`.
    pub fn limitedCapacity(want: usize, needed: usize, limit: usize) usize {
        if (limit == 0 or needed > limit) return want;
        return @min(want, (limit + chunk_step - 1) / chunk_step * chunk_step);
    }

    pub fn update(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        switch (self.config.scheme) {
            .off => return self.updateDense(layer, new_k, new_v, s, max_seq),
            .affine => return self.updateAffine(layer, new_k, new_v, s, max_seq),
            .seal => return self.updateSealed(layer, new_k, new_v, s, max_seq),
        }
    }

    pub fn appendBatched(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        scheme: KVQuantConfig,
    ) !void {
        if (scheme.scheme == .affine and scheme.bits == 8) {
            const Once = struct {
                var logged: bool = false;
            };
            if (!Once.logged) {
                Once.logged = true;
                log.info("[batched] affine-8 kv append engaged (slots={d}) (batched_kv_append_override=false restores per-slot appends)\n", .{caches.len});
            }
            try appendAffineBatched(stacked_k, stacked_v, caches, layer, s, max_seq, scheme);
            return;
        }
        try appendBatchedPerSlot(stacked_k, stacked_v, caches, layer, s, max_seq);
    }

    pub fn appendFromStacked(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        use_batched: bool,
    ) !void {
        if (use_batched and caches.len > 0) {
            try appendBatched(stacked_k, stacked_v, caches, layer, s, max_seq, caches[0].config);
            return;
        }
        try appendBatchedPerSlot(stacked_k, stacked_v, caches, layer, s, max_seq);
    }

    fn appendBatchedPerSlot(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
    ) !void {
        for (caches, 0..) |cache, i| {
            const k_slot = try sliceStackedRow(s, stacked_k, i);
            defer _ = mlx.mlx_array_free(k_slot);
            const v_slot = try sliceStackedRow(s, stacked_v, i);
            defer _ = mlx.mlx_array_free(v_slot);
            var view = try cache.update(layer, k_slot, v_slot, s, max_seq);
            view.deinit();
        }
    }

    pub fn sliceStackedRow(s: mlx.mlx_stream, stacked: mlx.mlx_array, i: usize) !mlx.mlx_array {
        const sh = mlx.getShape(stacked);
        const i_c: c_int = @intCast(i);
        const start = [_]c_int{ i_c, 0, 0, 0 };
        const stop = [_]c_int{ i_c + 1, sh[1], sh[2], sh[3] };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, stacked, &start, 4, &stop, 4, &strides, 4, s));
        return out;
    }

    fn sliceSeqSpan(s: mlx.mlx_stream, arr: mlx.mlx_array, from: u32, len: u32) !mlx.mlx_array {
        const sh = mlx.getShape(arr);
        const start = [_]c_int{ 0, 0, @intCast(from), 0 };
        const stop = [_]c_int{ sh[0], sh[1], @intCast(from + len), sh[3] };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, arr, &start, 4, &stop, 4, &strides, 4, s));
        return out;
    }

    /// Appends variable-length slices of `k`/`v` `[1, H, T, D]` to `caches[0..n]` at `layer` (`caches[i]` gets
    /// `lens[i]` rows from `starts[i]`; sliding ring when `ring > 0`). Homogeneous affine caches (4- or 8-bit)
    /// quantize `k` and `v` once across all lanes and skip unused dense dequant views.
    pub fn appendSpans(
        k: mlx.mlx_array,
        v: mlx.mlx_array,
        caches: []const *KVCache,
        starts: []const u32,
        lens: []const u32,
        layer: u32,
        window: u32,
        ring: u32,
        s: mlx.mlx_stream,
    ) !void {
        if (caches.len == 0) return;
        const first = caches[0].config;
        var all_affine = first.scheme == .affine and (first.bits == 4 or first.bits == 8);
        if (all_affine) {
            for (caches[1..]) |cache| {
                if (cache.config.scheme != .affine or cache.config.bits != first.bits or cache.config.group_size != first.group_size) {
                    all_affine = false;
                    break;
                }
            }
        }
        if (all_affine) {
            var new_kq = try kv_quant.quantizeAffine(s, k, first.group_size, first.bits);
            defer new_kq.deinit();
            var new_vq = try kv_quant.quantizeAffine(s, v, first.group_size, first.bits);
            defer new_vq.deinit();
            const total_t: u32 = @intCast(mlx.getShape(new_kq.q)[2]);
            for (caches, starts, lens) |cache, from, len| {
                if (ring > 0) {
                    const e = &cache.entries[layer];
                    e.keep = ring;
                    e.window = window;
                }
                if (from == 0 and len == total_t) {
                    try cache.writeAffineChunk(layer, new_kq, new_vq, s, 0);
                    continue;
                }
                const kq_q = try sliceSeqSpan(s, new_kq.q, from, len);
                defer _ = mlx.mlx_array_free(kq_q);
                const kq_s = try sliceSeqSpan(s, new_kq.scales, from, len);
                defer _ = mlx.mlx_array_free(kq_s);
                const kq_b = try sliceSeqSpan(s, new_kq.biases, from, len);
                defer _ = mlx.mlx_array_free(kq_b);
                const vq_q = try sliceSeqSpan(s, new_vq.q, from, len);
                defer _ = mlx.mlx_array_free(vq_q);
                const vq_s = try sliceSeqSpan(s, new_vq.scales, from, len);
                defer _ = mlx.mlx_array_free(vq_s);
                const vq_b = try sliceSeqSpan(s, new_vq.biases, from, len);
                defer _ = mlx.mlx_array_free(vq_b);
                try cache.writeAffineChunk(
                    layer,
                    .{ .q = kq_q, .scales = kq_s, .biases = kq_b },
                    .{ .q = vq_q, .scales = vq_s, .biases = vq_b },
                    s,
                    0,
                );
            }
            return;
        }
        for (caches, starts, lens) |cache, from, len| {
            const k_slot = try sliceSeqSpan(s, k, from, len);
            defer _ = mlx.mlx_array_free(k_slot);
            const v_slot = try sliceSeqSpan(s, v, from, len);
            defer _ = mlx.mlx_array_free(v_slot);
            var view = if (ring > 0)
                try cache.updateSliding(layer, k_slot, v_slot, s, 0, window, ring)
            else
                try cache.update(layer, k_slot, v_slot, s, 0);
            view.deinit();
        }
    }

    fn appendAffineBatched(
        stacked_k: mlx.mlx_array,
        stacked_v: mlx.mlx_array,
        caches: []const *KVCache,
        layer: u32,
        s: mlx.mlx_stream,
        max_seq: u32,
        scheme: KVQuantConfig,
    ) !void {
        var new_kq = try kv_quant.quantizeAffine(s, stacked_k, scheme.group_size, scheme.bits);
        defer new_kq.deinit();
        var new_vq = try kv_quant.quantizeAffine(s, stacked_v, scheme.group_size, scheme.bits);
        defer new_vq.deinit();
        for (caches, 0..) |cache, i| {
            var row_kq: kv_quant.QuantizedKV = .{
                .q = mlx.mlx_array_new(),
                .scales = mlx.mlx_array_new(),
                .biases = mlx.mlx_array_new(),
            };
            defer row_kq.deinit();
            _ = mlx.mlx_array_free(row_kq.q);
            row_kq.q = try sliceStackedRow(s, new_kq.q, i);
            _ = mlx.mlx_array_free(row_kq.scales);
            row_kq.scales = try sliceStackedRow(s, new_kq.scales, i);
            _ = mlx.mlx_array_free(row_kq.biases);
            row_kq.biases = try sliceStackedRow(s, new_kq.biases, i);
            var row_vq: kv_quant.QuantizedKV = .{
                .q = mlx.mlx_array_new(),
                .scales = mlx.mlx_array_new(),
                .biases = mlx.mlx_array_new(),
            };
            defer row_vq.deinit();
            _ = mlx.mlx_array_free(row_vq.q);
            row_vq.q = try sliceStackedRow(s, new_vq.q, i);
            _ = mlx.mlx_array_free(row_vq.scales);
            row_vq.scales = try sliceStackedRow(s, new_vq.scales, i);
            _ = mlx.mlx_array_free(row_vq.biases);
            row_vq.biases = try sliceStackedRow(s, new_vq.biases, i);
            try cache.writeAffineChunk(layer, row_kq, row_vq, s, max_seq);
        }
    }

    fn updateAffine(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        const entry = &self.entries[layer];
        const cfg = self.config;
        const group_size: u32 = cfg.group_size;
        const bits: u8 = cfg.bits;

        // 1. Free stale views (6 of them — dense + 4 quant scale/bias views).
        // 2. Quantize incoming K/V.
        var new_kq = try kv_quant.quantizeAffine(s, new_k, group_size, bits);
        defer new_kq.deinit();
        var new_vq = try kv_quant.quantizeAffine(s, new_v, group_size, bits);
        defer new_vq.deinit();

        // 3. Shape info: new_k is [B, heads, new_len, head_dim]. The V widths
        //    are solved from new_v's OWN head dim, not K's: an MLA arch scores
        //    over nope+rope (192) and stores values at v_head_dim (128), so a
        //    K-derived packed width writes a 16-u32 chunk into a 24-u32 window
        //    (an mlx slice_update mismatch we cannot catch). Identical on every
        //    symmetric arch — the same generalization `updateDense` carries.
        try self.writeAffineChunk(layer, new_kq, new_vq, s, max_seq);

        // 8. Dequantize K/V for SDPA. Owner of these dense arrays is the
        //    DenseKVView returned to the caller. The quant triples ride along
        //    as borrows so fused call sites can skip the dense read — mlx is
        //    lazy, so the dequant graph below costs nothing unless SDPA
        //    actually reads `.k`/`.v`. (Engagement bug class: the decode
        //    forward calls update(), not denseView() — omitting the triples
        //    here made `--kv-attn-mode fused` a silent no-op.)
        const dense_k = try kv_quant.dequantizeAffine(s, entry.key_view, entry.key_scales_view, entry.key_biases_view, group_size, bits);
        errdefer _ = mlx.mlx_array_free(dense_k);
        const dense_v = try kv_quant.dequantizeAffine(s, entry.value_view, entry.value_scales_view, entry.value_biases_view, group_size, bits);
        return .{
            .k = dense_k,
            .v = dense_v,
            .owned = true,
            .k_triple_q = entry.key_view,
            .k_triple_scales = entry.key_scales_view,
            .k_triple_biases = entry.key_biases_view,
            .v_triple_q = entry.value_view,
            .v_triple_scales = entry.value_scales_view,
            .v_triple_biases = entry.value_biases_view,
            .has_quant_triple = true,
            .bits = bits,
            .group_size = group_size,
            .kv_cap = @intCast(bufferCapacity(entry.keys)),
        };
    }

    fn writeAffineChunk(
        self: *KVCache,
        layer: u32,
        new_kq: kv_quant.QuantizedKV,
        new_vq: kv_quant.QuantizedKV,
        s: mlx.mlx_stream,
        max_seq: u32,
    ) !void {
        const entry = &self.entries[layer];
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        _ = mlx.mlx_array_free(entry.key_scales_view);
        _ = mlx.mlx_array_free(entry.key_biases_view);
        _ = mlx.mlx_array_free(entry.value_scales_view);
        _ = mlx.mlx_array_free(entry.value_biases_view);
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();
        entry.key_scales_view = mlx.mlx_array_new();
        entry.key_biases_view = mlx.mlx_array_new();
        entry.value_scales_view = mlx.mlx_array_new();
        entry.value_biases_view = mlx.mlx_array_new();

        const q_shape = mlx.getShape(new_kq.q);
        const vq_shape = mlx.getShape(new_vq.q);
        const sc_shape = mlx.getShape(new_kq.scales);
        const vsc_shape = mlx.getShape(new_vq.scales);
        const new_len: usize = @intCast(q_shape[2]);
        const B = q_shape[0];
        const heads = q_shape[1];
        const q_last = q_shape[3];
        const vq_last = vq_shape[3];
        const sc_last = sc_shape[3];
        const vsc_last = vsc_shape[3];

        const grow = self.planGrow(entry, new_len);
        if (entry.shared_view) {
            if (entry.initialized and grow == null) try cowAffineBuffers(s, entry);
            entry.shared_view = false;
        }

        // 4. Grow buffers if needed (6 of them, in lockstep on the seq axis).
        if (grow) |g| {
            kv_cap_buf_grows += 1;
            try growQuantBuf(s, &entry.keys, g, B, heads, q_last, .uint32);
            try growQuantBuf(s, &entry.values, g, B, heads, vq_last, .uint32);
            // Scales keep the dtype the quantizer emitted (the activation dtype): a
            // bf16 buffer under an f16 model widens every later layer to f32.
            const ksc_dt = mlx.mlx_array_dtype(new_kq.scales);
            const vsc_dt = mlx.mlx_array_dtype(new_vq.scales);
            try growQuantBuf(s, &entry.keys_scales, g, B, heads, sc_last, ksc_dt);
            try growQuantBuf(s, &entry.keys_biases, g, B, heads, sc_last, ksc_dt);
            try growQuantBuf(s, &entry.values_scales, g, B, heads, vsc_last, vsc_dt);
            try growQuantBuf(s, &entry.values_biases, g, B, heads, vsc_last, vsc_dt);
            entry.base += g.drop;
            entry.initialized = true;
        }

        // 5. slice_update each buffer at offset.
        const at = entry.offset - entry.base;
        try writeAtOffset(s, &entry.keys, at, new_kq.q);
        try writeAtOffset(s, &entry.values, at, new_vq.q);
        try writeAtOffset(s, &entry.keys_scales, at, new_kq.scales);
        try writeAtOffset(s, &entry.keys_biases, at, new_kq.biases);
        try writeAtOffset(s, &entry.values_scales, at, new_vq.scales);
        try writeAtOffset(s, &entry.values_biases, at, new_vq.biases);

        // 6. Update offset / step.
        entry.offset += new_len;
        if (layer == 0) self.step += new_len;

        // 7. Build views for all 6 buffers.
        const total: c_int = @intCast(entry.offset - entry.base);
        // `max_seq` is the TAIL SPAN this forward needs, not the raw window:
        // the caller sizes it with `slidingTailSpan` so a block-wide verify
        // gets `window + q_len - 1` and decode still gets `window`. 0 = keep
        // the whole cache. Honored at EVERY width — the old `new_len == 1`
        // gate is what silently made every spec verify read the full cache on
        // sliding layers.
        const view_start: c_int = if (max_seq > 0 and total > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;
        try buildSliceView(s, &entry.key_view, entry.keys, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values, total, view_start);
        try buildSliceView(s, &entry.key_scales_view, entry.keys_scales, total, view_start);
        try buildSliceView(s, &entry.key_biases_view, entry.keys_biases, total, view_start);
        try buildSliceView(s, &entry.value_scales_view, entry.values_scales, total, view_start);
        try buildSliceView(s, &entry.value_biases_view, entry.values_biases, total, view_start);
    }

    /// SealKV (arXiv:2612.02036) phase 1 — block-mean subtraction: incoming
    /// rows append to a raw tail; each full `seal_block` seals into the
    /// affine banks as residual + one per-channel mean record. `offset`
    /// counts sealed bank rows, `step` counts positions (rope/mask source).
    fn updateSealed(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        const entry = &self.entries[layer];
        // Sliding rings drop mid-block rows, which would misalign the sealed
        // block/mean correspondence; seal is a full-context scheme only.
        std.debug.assert(entry.keep == 0);
        const incoming: usize = @intCast(mlx.getShape(new_k)[2]);

        // 1. Append incoming rows to the raw tails.
        try self.appendRows(s, &entry.k_tail, new_k);
        try self.appendRows(s, &entry.v_tail, new_v);

        // 2. Seal every full block.
        const tail_len: usize = @intCast(mlx.getShape(entry.k_tail)[2]);
        const n_full = tail_len / kv_quant.seal_block * kv_quant.seal_block;
        if (n_full > 0) {
            var ksp = try kv_quant.sealBlocks(s, entry.k_tail);
            defer ksp.deinit();
            var vsp = try kv_quant.sealBlocks(s, entry.v_tail);
            defer vsp.deinit();
            _ = mlx.mlx_array_free(entry.k_tail);
            _ = mlx.mlx_array_free(entry.v_tail);
            entry.k_tail = ksp.tail;
            entry.v_tail = vsp.tail;
            ksp.tail = mlx.mlx_array_new();
            vsp.tail = mlx.mlx_array_new();

            var kq = try kv_quant.quantizeAffine(s, ksp.residual, self.config.group_size, self.config.bits);
            defer kq.deinit();
            var vq = try kv_quant.quantizeAffine(s, vsp.residual, self.config.group_size, self.config.valueBits());
            defer vq.deinit();
            // step must gain `incoming` total; the write already banked
            // n_full into it (safe to subtract — it is now >= n_full).
            try self.writeAffineChunk(layer, kq, vq, s, 0);
            if (layer == 0) self.step = self.step - n_full + incoming;
            try self.appendRows(s, &entry.k_means, ksp.means);
            try self.appendRows(s, &entry.v_means, vsp.means);
        } else if (layer == 0) {
            self.step += incoming;
        }

        // 3. Reconstruct dense K/V for SDPA (dequant residual + mean + tail).
        const k = try self.sealedDense(s, entry, true);
        errdefer _ = mlx.mlx_array_free(k);
        const v = try self.sealedDense(s, entry, false);
        errdefer _ = mlx.mlx_array_free(v);

        // 4. max_seq bounds the tail span the caller reads (same contract
        //    as affine/dense) — a verify batch may cap the read window.
        if (max_seq > 0) {
            const kt = try tailView(s, k, @intCast(max_seq));
            _ = mlx.mlx_array_free(k);
            const vt = try tailView(s, v, @intCast(max_seq));
            _ = mlx.mlx_array_free(v);
            return .{ .k = kt, .v = vt, .owned = true, .kv_cap = @intCast(bufferCapacity(entry.keys)) };
        }
        return .{ .k = k, .v = v, .owned = true, .kv_cap = @intCast(bufferCapacity(entry.keys)) };
    }

    /// Concat axis-2 append for the seal side buffers. `src` is not consumed.
    fn appendRows(self: *KVCache, s: mlx.mlx_stream, dst: *mlx.mlx_array, src_arr: mlx.mlx_array) !void {
        _ = self;
        const sh = mlx.getShape(src_arr);
        if (dst.ctx == null) {
            const start = [_]c_int{ 0, 0, 0, 0 };
            const stop = [_]c_int{ sh[0], sh[1], sh[2], sh[3] };
            const ones = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(dst, src_arr, &start, 4, &stop, 4, &ones, 4, s));
            return;
        }
        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ dst.*, src_arr }, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
        _ = mlx.mlx_array_free(dst.*);
        dst.* = out;
    }

    /// Dense reconstruction for one sealed operand: dequant residual +
    /// broadcast mean + raw tail. Owned by the caller. A sealed bank with
    /// no mean record is an error, never a silent affine read.
    fn sealedDense(self: *KVCache, s: mlx.mlx_stream, entry: *KVCacheEntry, is_k: bool) !mlx.mlx_array {
        const tail = if (is_k) entry.k_tail else entry.v_tail;
        const means = if (is_k) entry.k_means else entry.v_means;
        if (!entry.initialized or entry.offset == entry.base) {
            if (tail.ctx == null) return error.EmptySealedEntry;
            return self.copyRows(s, tail);
        }
        if (means.ctx == null) return error.MissingSealMeanOffset;
        const bits = if (is_k) self.config.bits else self.config.valueBits();
        const residual = try kv_quant.dequantizeAffine(
            s,
            if (is_k) entry.key_view else entry.value_view,
            if (is_k) entry.key_scales_view else entry.value_scales_view,
            if (is_k) entry.key_biases_view else entry.value_biases_view,
            self.config.group_size,
            bits,
        );
        defer _ = mlx.mlx_array_free(residual);
        if (@as(usize, @intCast(mlx.getShape(means)[2])) != (entry.offset - entry.base) / kv_quant.seal_block)
            return error.SealMeanCountMismatch;
        return kv_quant.sealReconstruct(s, residual, means, tail);
    }

    fn copyRows(self: *KVCache, s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
        _ = self;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        const sh = mlx.getShape(a);
        const start = [_]c_int{ 0, 0, 0, 0 };
        const stop = [_]c_int{ sh[0], sh[1], sh[2], sh[3] };
        const ones = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&out, a, &start, 4, &stop, 4, &ones, 4, s));
        return out;
    }

    /// `update` for a layer that attends only its last `window` keys: the buffer keeps the newest
    /// `keep` rows (>= window) and drops the rest on its next grow, so it stays near keep + one
    /// chunk however long the sequence runs. Positions stay absolute (`offset`, `step`).
    pub fn updateSliding(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32, window: u32, keep: u32) !DenseKVView {
        std.debug.assert(keep >= window and max_seq <= keep + @as(u32, @intCast(mlx.getShape(new_k)[2])));
        // A ring drops rows mid-block and misaligns the block/mean
        // correspondence — refuse instead of drifting.
        if (self.config.scheme == .seal) return error.SealSlidingUnsupported;
        const e = &self.entries[layer];
        e.keep = keep;
        e.window = window;
        return self.update(layer, new_k, new_v, s, max_seq);
    }

    /// A grow: the capacity to allocate, and which of the current rows move into it.
    const Grow = struct { cap: c_int, drop: usize, kept: usize };

    pub const tail_slack = @import("../config/sliding_ring.zig").tail_slack;

    /// A sliding ring drops rows in whole blocks of this many, so a whole-buffer view keeps the absolute key-block
    /// boundaries of the hd-256 band kernel (`attn256.metal` BK) and sums as a full buffer does, bit for bit.
    pub const ring_drop_align = @import("../config/sliding_ring.zig").drop_align;

    /// The grow a write of `new_len` rows needs, or null. A sliding ring carries only its newest
    /// `keep` rows (up to one drop block more) across and ignores the request's reservation, which sizes a full buffer.
    fn planGrow(self: *const KVCache, entry: *const KVCacheEntry, new_len: usize) ?Grow {
        const rows = entry.offset - entry.base;
        const oversized = self.restoredOversized(entry, new_len);
        if (entry.initialized and !oversized and rows + new_len <= bufferCapacity(entry.keys)) return null;
        const drop: usize = if (entry.initialized and entry.keep > 0 and rows > entry.keep) (rows - entry.keep) / ring_drop_align * ring_drop_align else 0;
        const kept: usize = if (entry.initialized) rows - drop else 0;
        const cur_cap = if (oversized) rows else if (entry.initialized) bufferCapacity(entry.keys) else 0;
        const cap = if (entry.keep > 0) nextCapacity(cur_cap, kept + new_len) else self.nextCapacityReserved(cur_cap, kept + new_len);
        return .{ .cap = @intCast(cap), .drop = drop, .kept = kept };
    }

    /// A restore that kept only a short prefix of a longer entry regrows from that prefix instead
    /// of copying the whole buffer: a "hi" session restored from an 80k one kept the 80k capacity.
    fn restoredOversized(self: *const KVCache, entry: *const KVCacheEntry, new_len: usize) bool {
        if (!entry.initialized or !entry.shared_view) return false;
        const rows = entry.offset - entry.base;
        return entry.shared_rows > self.nextCapacityReserved(rows, rows + new_len);
    }

    fn cowAffineBuffers(s: mlx.mlx_stream, entry: *KVCacheEntry) !void {
        const bufs = [_]*mlx.mlx_array{
            &entry.keys,
            &entry.values,
            &entry.keys_scales,
            &entry.keys_biases,
            &entry.values_scales,
            &entry.values_biases,
        };
        for (bufs) |buf| {
            const owned = try materializedOwnedCopy(s, buf.*);
            _ = mlx.mlx_array_free(buf.*);
            buf.* = owned;
        }
    }

    fn updateDense(self: *KVCache, layer: u32, new_k: mlx.mlx_array, new_v: mlx.mlx_array, s: mlx.mlx_stream, max_seq: u32) !DenseKVView {
        const entry = &self.entries[layer];

        // 1. Free stale views — drops refcount on buffer → enables buffer donation.
        //    Reset the handles at once: a failing op below must not leave freed
        //    handles for `freeKVEntry` to free again.
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();

        // 2. Get shape info from new_k: [B, heads, new_len, head_dim]. The V
        //    head dim is read off new_v, NOT new_k: an MLA arch scores over
        //    nope+rope (192) but stores values at v_head_dim (128), and MLX's
        //    SDPA serves exactly that pair with a fused vector kernel. Every
        //    buffer below is sized from its own operand; the two are identical
        //    on every symmetric arch, so this is a strict generalization.
        const new_shape = mlx.getShape(new_k);
        const new_len: usize = @intCast(new_shape[2]);
        const v_head_dim = mlx.getShape(new_v)[3];

        // Freeze a long restored dense prefix read-only instead of copying it into a private buffer.
        if (entry.prefix_len == 0 and self.split_prefix_enabled and entry.shared_view and entry.initialized and
            entry.keep == 0 and entry.base == 0 and max_seq == 0 and entry.offset >= self.splitMin())
        {
            var pk_view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(pk_view);
            var pv_view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(pv_view);
            const plen_c: c_int = @intCast(entry.offset);
            try buildSliceView(s, &pk_view, entry.keys, plen_c, 0);
            try buildSliceView(s, &pv_view, entry.values, plen_c, 0);
            _ = mlx.mlx_array_free(entry.prefix_keys);
            _ = mlx.mlx_array_free(entry.prefix_values);
            _ = mlx.mlx_array_free(entry.prefix_key_view);
            _ = mlx.mlx_array_free(entry.prefix_value_view);
            entry.prefix_keys = entry.keys;
            entry.prefix_values = entry.values;
            entry.prefix_key_view = pk_view;
            entry.prefix_value_view = pv_view;
            pk_view = .{ .ctx = null };
            pv_view = .{ .ctx = null };
            entry.prefix_len = entry.offset;
            entry.keys = mlx.mlx_array_new();
            entry.values = mlx.mlx_array_new();
            entry.shared_view = false;
            entry.shared_rows = 0;
        }

        if (entry.prefix_len > 0) {
            if (max_seq > 0) {
                try flattenSplitEntry(entry, s);
            } else {
                const tail_rows = entry.offset - entry.prefix_len;
                const tail_cap: usize = if (entry.keys.ctx != null) bufferCapacity(entry.keys) else 0;
                const tail_needed = tail_rows + new_len;
                const tail_limit: usize = if (self.grow_limit > 0) self.grow_limit -| entry.prefix_len else 0;
                const need_grow = entry.keys.ctx == null or tail_needed > tail_cap;
                if (entry.shared_view) {
                    if (!need_grow and tail_rows > 0) {
                        const k_owned = try materializedOwnedCopy(s, entry.keys);
                        _ = mlx.mlx_array_free(entry.keys);
                        entry.keys = k_owned;
                        const v_owned = try materializedOwnedCopy(s, entry.values);
                        _ = mlx.mlx_array_free(entry.values);
                        entry.values = v_owned;
                    }
                    entry.shared_view = false;
                    entry.shared_rows = 0;
                }
                if (need_grow) {
                    const cap = limitedCapacity(nextCapacity(tail_cap, tail_needed), tail_needed, tail_limit);
                    const g: Grow = .{ .cap = @intCast(cap), .drop = 0, .kept = tail_rows };
                    const dtype = mlx.mlx_array_dtype(new_k);
                    kv_cap_buf_grows += 1;
                    try growQuantBuf(s, &entry.keys, g, new_shape[0], new_shape[1], new_shape[3], dtype);
                    try growQuantBuf(s, &entry.values, g, new_shape[0], new_shape[1], v_head_dim, dtype);
                }
                try writeAtOffset(s, &entry.keys, tail_rows, new_k);
                try writeAtOffset(s, &entry.values, tail_rows, new_v);
                entry.offset += new_len;
                if (layer == 0) self.step += new_len;
                const tail_total: c_int = @intCast(entry.offset - entry.prefix_len);
                try buildSliceView(s, &entry.key_view, entry.keys, tail_total, 0);
                try buildSliceView(s, &entry.value_view, entry.values, tail_total, 0);
                return buildSplitDenseView(entry, s);
            }
        }

        const grow = self.planGrow(entry, new_len);
        if (entry.shared_view) {
            if (entry.initialized and grow == null) {
                const k_owned = try materializedOwnedCopy(s, entry.keys);
                _ = mlx.mlx_array_free(entry.keys);
                entry.keys = k_owned;
                const v_owned = try materializedOwnedCopy(s, entry.values);
                _ = mlx.mlx_array_free(entry.values);
                entry.values = v_owned;
            }
            entry.shared_view = false;
        }

        // 3. Grow buffer if needed
        if (grow) |g| {
            const dtype = mlx.mlx_array_dtype(new_k);
            kv_cap_buf_grows += 1;
            try growQuantBuf(s, &entry.keys, g, new_shape[0], new_shape[1], new_shape[3], dtype);
            try growQuantBuf(s, &entry.values, g, new_shape[0], new_shape[1], v_head_dim, dtype);
            entry.base += g.drop;
            entry.initialized = true;
        }

        // 4. slice_update — write new_k/new_v into buffer at offset
        try writeAtOffset(s, &entry.keys, entry.offset - entry.base, new_k);
        try writeAtOffset(s, &entry.values, entry.offset - entry.base, new_v);

        // 5. Update offset and absolute step
        entry.offset += new_len;
        if (layer == 0) self.step += new_len;

        // 6. Create views for attention.
        //    Skip slicing when the view covers the entire buffer — just reference it directly.
        //    This saves 2 C API calls per layer per token (84 calls/token for 42-layer models).
        const total: c_int = @intCast(entry.offset - entry.base);
        // `max_seq` is the TAIL SPAN this forward needs, not the raw window:
        // the caller sizes it with `slidingTailSpan` so a block-wide verify
        // gets `window + q_len - 1` and decode still gets `window`. 0 = keep
        // the whole cache. Honored at EVERY width — the old `new_len == 1`
        // gate is what silently made every spec verify read the full cache on
        // sliding layers.
        const view_start: c_int = if (max_seq > 0 and total > max_seq)
            total - @as(c_int, @intCast(max_seq))
        else
            0;

        // buildSliceView takes the whole-buffer shortcut itself (mlx-lm's
        // optimization: no slice when the view covers the buffer) and reads
        // each buffer's own last dim, so K and V may differ in width.
        try buildSliceView(s, &entry.key_view, entry.keys, total, view_start);
        try buildSliceView(s, &entry.value_view, entry.values, total, view_start);

        return .{ .k = entry.key_view, .v = entry.value_view, .owned = false, .kv_cap = @intCast(bufferCapacity(entry.keys)) };
    }

    fn buildSplitDenseView(entry: *KVCacheEntry, s: mlx.mlx_stream) !DenseKVView {
        const plen_c: c_int = @intCast(entry.prefix_len);
        if (entry.prefix_key_view.ctx == null) {
            try buildSliceView(s, &entry.prefix_key_view, entry.prefix_keys, plen_c, 0);
            try buildSliceView(s, &entry.prefix_value_view, entry.prefix_values, plen_c, 0);
        }
        const tail_len = entry.offset - entry.prefix_len;
        if (tail_len == 0) {
            return .{
                .k = entry.prefix_key_view,
                .v = entry.prefix_value_view,
                .owned = false,
                .kv_cap = @intCast(bufferCapacity(entry.prefix_keys)),
            };
        }
        if (entry.key_view.ctx == null) {
            const tlen_c: c_int = @intCast(tail_len);
            try buildSliceView(s, &entry.key_view, entry.keys, tlen_c, 0);
            try buildSliceView(s, &entry.value_view, entry.values, tlen_c, 0);
        }
        // Lazy concat fallback so callers unaware of `has_split_prefix` still see the full [0, offset) KV.
        // MLX never evaluates these nodes when two-segment QSA kernels read `prefix_k/v` + `tail_k/v`.
        const k_parts = [_]mlx.mlx_array{ entry.prefix_key_view, entry.key_view };
        const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        var concat_k = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(concat_k);
        try mlx.check(mlx.mlx_concatenate_axis(&concat_k, k_vec, 2, s));

        const v_parts = [_]mlx.mlx_array{ entry.prefix_value_view, entry.value_view };
        const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        var concat_v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(concat_v);
        try mlx.check(mlx.mlx_concatenate_axis(&concat_v, v_vec, 2, s));

        return .{
            .k = concat_k,
            .v = concat_v,
            .owned = true,
            .prefix_k = entry.prefix_key_view,
            .prefix_v = entry.prefix_value_view,
            .tail_k = entry.key_view,
            .tail_v = entry.value_view,
            .has_split_prefix = true,
            .kv_cap = @intCast(bufferCapacity(entry.keys)),
        };
    }

    fn flattenSplitEntry(entry: *KVCacheEntry, s: mlx.mlx_stream) !void {
        if (entry.prefix_len == 0) return;
        const tail_len = entry.offset - entry.prefix_len;
        const k_flat = if (tail_len == 0)
            try trimRowsOwned(entry.prefix_keys, entry.prefix_len, s)
        else
            try concatRowsOwned(entry.prefix_keys, entry.prefix_len, entry.keys, tail_len, s);
        errdefer _ = mlx.mlx_array_free(k_flat);
        const v_flat = if (tail_len == 0)
            try trimRowsOwned(entry.prefix_values, entry.prefix_len, s)
        else
            try concatRowsOwned(entry.prefix_values, entry.prefix_len, entry.values, tail_len, s);
        _ = mlx.mlx_array_free(entry.keys);
        _ = mlx.mlx_array_free(entry.values);
        _ = mlx.mlx_array_free(entry.key_view);
        _ = mlx.mlx_array_free(entry.value_view);
        _ = mlx.mlx_array_free(entry.prefix_keys);
        _ = mlx.mlx_array_free(entry.prefix_values);
        _ = mlx.mlx_array_free(entry.prefix_key_view);
        _ = mlx.mlx_array_free(entry.prefix_value_view);
        entry.keys = k_flat;
        entry.values = v_flat;
        entry.key_view = mlx.mlx_array_new();
        entry.value_view = mlx.mlx_array_new();
        entry.prefix_keys = mlx.mlx_array_new();
        entry.prefix_values = mlx.mlx_array_new();
        entry.prefix_key_view = mlx.mlx_array_new();
        entry.prefix_value_view = mlx.mlx_array_new();
        entry.prefix_len = 0;
        entry.shared_view = false;
        entry.shared_rows = 0;
    }

    /// Read-side accessor: return a dense `[B,H,T,D]` K/V pair for the layer.
    /// In dense mode this aliases `key_view`/`value_view` (no-op deinit).
    /// In quant mode this dequantizes on the fly from the cache's stored
    /// triples (the returned arrays are owned and freed by `deinit`).
    /// SDPA call sites use this so they don't have to know the scheme.
    pub fn denseView(self: *KVCache, layer: u32, s: mlx.mlx_stream) !DenseKVView {
        const entry = &self.entries[layer];
        if (self.config.scheme == .off and entry.initialized and entry.prefix_len > 0) {
            return buildSplitDenseView(entry, s);
        }
        if (entry.initialized and entry.key_view.ctx == null) try self.rebuildViews(entry, s);
        switch (self.config.scheme) {
            .off => return .{ .k = entry.key_view, .v = entry.value_view, .owned = false, .kv_cap = if (entry.initialized) @intCast(bufferCapacity(entry.keys)) else 0 },
            .seal => {
                const k = try self.sealedDense(s, entry, true);
                errdefer _ = mlx.mlx_array_free(k);
                const v = try self.sealedDense(s, entry, false);
                return .{ .k = k, .v = v, .owned = true, .kv_cap = @intCast(bufferCapacity(entry.keys)) };
            },
            .affine => {
                if (!entry.initialized) {
                    return .{ .k = entry.key_view, .v = entry.value_view, .owned = false };
                }
                const dense_k = try kv_quant.dequantizeAffine(s, entry.key_view, entry.key_scales_view, entry.key_biases_view, self.config.group_size, self.config.bits);
                errdefer _ = mlx.mlx_array_free(dense_k);
                const dense_v = try kv_quant.dequantizeAffine(s, entry.value_view, entry.value_scales_view, entry.value_biases_view, self.config.group_size, self.config.bits);
                return .{
                    .k = dense_k,
                    .v = dense_v,
                    .owned = true,
                    // Borrow the cache's quant triples so fused-attn call
                    // sites can skip the dense materialization above (the
                    // dequant arrays still get computed — mlx is lazy, so
                    // the cost is only paid if SDPA actually reads them).
                    .k_triple_q = entry.key_view,
                    .k_triple_scales = entry.key_scales_view,
                    .k_triple_biases = entry.key_biases_view,
                    .v_triple_q = entry.value_view,
                    .v_triple_scales = entry.value_scales_view,
                    .v_triple_biases = entry.value_biases_view,
                    .has_quant_triple = true,
                    .bits = self.config.bits,
                    .group_size = self.config.group_size,
                    .kv_cap = @intCast(bufferCapacity(entry.keys)),
                };
            },
        }
    }

    pub fn bufferCapacity(arr: mlx.mlx_array) usize {
        const shape = mlx.getShape(arr);
        if (shape.len < 3) return 0;
        return @intCast(shape[2]);
    }

    /// Pure half of `residentCapacityTokens`: the minimum capacity across the entries that
    /// hold one, 0 when none does. An uninitialized entry is skipped, never a veto: on a
    /// hybrid trunk only the attention layers ever call `update` (12 of 48 on qwen4_exp).
    pub const CapacityFold = struct {
        cap: usize = std.math.maxInt(usize),
        seen: usize = 0,

        /// `null` = this layer holds no buffer (a linear layer, or a cold cache).
        pub fn add(self: *CapacityFold, entry_cap: ?usize) void {
            const v = entry_cap orelse return;
            self.seen += 1;
            self.cap = @min(self.cap, v);
        }

        pub fn result(self: CapacityFold) usize {
            return if (self.seen == 0) 0 else self.cap;
        }
    };

    /// Tokens of capacity every caching layer's buffer already holds: the warm bill's one
    /// gate. Restored rows are free only while the buffer is reused in place; past this
    /// capacity a grow allocates a whole new buffer beside the old one. The MINIMUM across
    /// layers, since the credit must be provable for every buffer the prefill writes.
    pub fn residentCapacityTokens(self: *const KVCache) usize {
        var fold = CapacityFold{};
        // A sliding ring is billed as a fixed per-slot term, never by its capacity.
        for (self.entries) |*e| {
            if (!e.initialized or e.keep > 0) {
                fold.add(null);
            } else if (e.prefix_len > 0) {
                const tcap: usize = if (e.keys.ctx != null) bufferCapacity(e.keys) else 0;
                fold.add(e.prefix_len + tcap);
            } else {
                fold.add(bufferCapacity(e.keys));
            }
        }
        return fold.result();
    }

    /// Buffer-grow / slice-update / view-build, parameterized over the
    /// buffer's last dim and dtype: six calls per `updateAffine` (3 buffers ×
    /// K and V) and two per `updateDense`. Every caller passes the width of
    /// the operand it is writing, which is what lets K and V differ.
    pub fn growQuantBuf(s: mlx.mlx_stream, buf: *mlx.mlx_array, g: Grow, B: c_int, heads: c_int, last_dim: c_int, dtype: mlx.mlx_dtype) !void {
        const buf_shape = [_]c_int{ B, heads, g.cap, last_dim };
        if (g.kept > 0) {
            const off_c: c_int = @intCast(g.kept);
            const drop_c: c_int = @intCast(g.drop);
            const su_strides = [_]c_int{ 1, 1, 1, 1 };
            var old_data = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_data);
            try mlx.check(mlx.mlx_slice(&old_data, buf.*, &[_]c_int{ 0, 0, drop_c, 0 }, 4, &[_]c_int{ B, heads, drop_c + off_c, last_dim }, 4, &su_strides, 4, s));
            const tail_rows: c_int = g.cap - off_c;
            const updated = if (tail_rows > 0) blk: {
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                var tail_zeros = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail_zeros);
                const tail_shape = [_]c_int{ B, heads, tail_rows, last_dim };
                try mlx.check(mlx.mlx_zeros(&tail_zeros, &tail_shape, 4, dtype, s));
                const parts = [_]mlx.mlx_array{ old_data, tail_zeros };
                const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
                break :blk out;
            } else try materializedOwnedCopy(s, old_data);
            _ = mlx.mlx_array_free(buf.*);
            buf.* = updated;
        } else {
            var new_buf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(new_buf);
            try mlx.check(mlx.mlx_zeros(&new_buf, &buf_shape, 4, dtype, s));
            _ = mlx.mlx_array_free(buf.*);
            buf.* = new_buf;
            new_buf = .{ .ctx = null };
        }
    }

    fn writeAtOffset(s: mlx.mlx_stream, buf: *mlx.mlx_array, offset: usize, new_chunk: mlx.mlx_array) !void {
        const new_shape = mlx.getShape(new_chunk);
        const new_len: c_int = new_shape[2];
        const buf_shape = mlx.getShape(buf.*);
        const off: c_int = @intCast(offset);
        const off_end: c_int = off + new_len;
        const su_start = [_]c_int{ 0, 0, off, 0 };
        const su_stop = [_]c_int{ buf_shape[0], buf_shape[1], off_end, buf_shape[3] };
        const su_strides = [_]c_int{ 1, 1, 1, 1 };
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        try mlx.check(mlx.mlx_slice_update(&updated, buf.*, new_chunk, &su_start, 4, &su_stop, 4, &su_strides, 4, s));
        _ = mlx.mlx_array_free(buf.*);
        buf.* = updated;
    }

    fn buildSliceView(s: mlx.mlx_stream, view: *mlx.mlx_array, buf: mlx.mlx_array, total: c_int, view_start: c_int) !void {
        const buf_cap = bufferCapacity(buf);
        if (view_start == 0 and @as(usize, @intCast(total)) == buf_cap) {
            try mlx.check(mlx.mlx_array_set(view, buf));
        } else {
            const cur_shape = mlx.getShape(buf);
            const v_start = [_]c_int{ 0, 0, view_start, 0 };
            const v_stop = [_]c_int{ cur_shape[0], cur_shape[1], total, cur_shape[3] };
            const v_strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(view, buf, &v_start, 4, &v_stop, 4, &v_strides, 4, s));
        }
    }

    /// The newest `max` rows of a dense `[B,H,T,D]` array as an owned view.
    fn tailView(s: mlx.mlx_stream, a: mlx.mlx_array, max: usize) !mlx.mlx_array {
        const sh = mlx.getShape(a);
        const total: usize = @intCast(sh[2]);
        if (total <= max) {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_set(&out, a));
            return out;
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        const v_start = [_]c_int{ 0, 0, @intCast(total - max), 0 };
        const v_stop = [_]c_int{ sh[0], sh[1], sh[2], sh[3] };
        const v_strides = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&out, a, &v_start, 4, &v_stop, 4, &v_strides, 4, s));
        return out;
    }

    pub fn seqLen(self: *const KVCache, layer: u32) usize {
        const entry = &self.entries[layer];
        var n = entry.offset;
        if (self.config.scheme == .seal and entry.k_tail.ctx != null) {
            n += @intCast(mlx.getShape(entry.k_tail)[2]);
        }
        return n;
    }

    pub fn appendEvalArrays(self: *const KVCache, vec: mlx.mlx_vector_array) void {
        const affine = self.config.scheme != .off;
        for (self.entries) |*entry| {
            // Seal tails/means live outside the banks — eval them even
            // before the first block seals.
            if (self.config.scheme == .seal) {
                if (entry.k_tail.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.k_tail);
                if (entry.v_tail.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.v_tail);
                if (entry.k_means.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.k_means);
                if (entry.v_means.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.v_means);
            }
            if (!entry.initialized) continue;
            if (entry.prefix_len > 0) {
                if (entry.prefix_keys.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.prefix_keys);
                if (entry.prefix_values.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.prefix_values);
            }
            if (entry.keys.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.keys);
            if (entry.values.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, entry.values);
            if (affine) {
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_scales);
                _ = mlx.mlx_vector_array_append_value(vec, entry.keys_biases);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_scales);
                _ = mlx.mlx_vector_array_append_value(vec, entry.values_biases);
            }
        }
    }

    /// Evaluate all KV cache entries to materialize them on GPU.
    /// Called after prefill to ensure the cache is in optimal memory layout for decode.
    pub fn evalState(self: *KVCache) void {
        // Collect all initialized entries into a vector and batch-eval them.
        // This matches mlx_lm's `mx.eval([c.state for c in cache])` pattern.
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        self.appendEvalArrays(vec);
        if (mlx.mlx_vector_array_size(vec) > 0) {
            _ = mlx.mlx_eval(vec);
        }
    }

    /// The sequence length of the attention state this cache holds. `step` is maintained by
    /// `update` on layer 0 only: the absolute position on an attention-first trunk, a
    /// permanent zero on a linear-layer-0 trunk (GDN, Mamba2, gated-conv, KDA), where the
    /// first initialized entry's `offset` is the KV length. Attention-first trunks keep `step`.
    pub fn kvLenForBatching(self: *const KVCache) usize {
        if (self.entries.len > 0 and self.entries[0].initialized) return self.step;
        for (self.entries) |*e| {
            if (e.initialized) return e.offset;
        }
        return self.step;
    }

    /// Truncate the KV cache to keep only the first `len` tokens on the sequence axis.
    /// A draft tree's accepted path: window rows `rows` (written at base + row)
    /// move to base + 1, base + 2, ... in order; the caller truncates after.
    pub fn compactRows(self: *KVCache, base: usize, rows: []const u32, s: mlx.mlx_stream) !void {
        if (rows.len == 0) return;
        var idx_buf: [64]i32 = undefined;
        if (rows.len > idx_buf.len) return error.SpecTreeUnsupported;
        for (self.entries) |*entry| {
            if (!entry.initialized) continue;
            if (entry.prefix_len > 0) {
                var all_in_tail = entry.keys.ctx != null and base + 1 >= entry.prefix_len;
                if (all_in_tail) {
                    for (rows) |r| if (base + r < entry.prefix_len) {
                        all_in_tail = false;
                        break;
                    };
                }
                if (all_in_tail) {
                    if (entry.shared_view) {
                        const k_owned = try materializedOwnedCopy(s, entry.keys);
                        _ = mlx.mlx_array_free(entry.keys);
                        entry.keys = k_owned;
                        const v_owned = try materializedOwnedCopy(s, entry.values);
                        _ = mlx.mlx_array_free(entry.values);
                        entry.values = v_owned;
                        entry.shared_view = false;
                        entry.shared_rows = 0;
                    }
                    for (rows, 0..) |r, i| idx_buf[i] = @intCast(base + r - entry.prefix_len);
                    const idx = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{@intCast(rows.len)}, 1, .int32);
                    defer _ = mlx.mlx_array_free(idx);
                    for ([_]*mlx.mlx_array{ &entry.keys, &entry.values }) |buf| {
                        const sh = mlx.getShape(buf.*);
                        var picked = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(picked);
                        try mlx.check(mlx.mlx_take_axis(&picked, buf.*, idx, 2, s));
                        const lo: c_int = @intCast(base + 1 - entry.prefix_len);
                        const hi: c_int = lo + @as(c_int, @intCast(rows.len));
                        var moved = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_slice_update(&moved, buf.*, picked, &[_]c_int{ 0, 0, lo, 0 }, 4, &[_]c_int{ sh[0], sh[1], hi, sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                        _ = mlx.mlx_array_free(buf.*);
                        buf.* = moved;
                    }
                    continue;
                }
                try flattenSplitEntry(entry, s);
            }
            // Row indices are absolute; a sliding ring's buffer starts at `base`.
            for (rows, 0..) |r, i| idx_buf[i] = @intCast(base + r - entry.base);
            const idx = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{@intCast(rows.len)}, 1, .int32);
            defer _ = mlx.mlx_array_free(idx);
            // A quantized row's scales and biases move with it (groups run along head_dim).
            const bufs = [_]*mlx.mlx_array{ &entry.keys, &entry.values, &entry.keys_scales, &entry.keys_biases, &entry.values_scales, &entry.values_biases };
            for (bufs[0..if (self.config.scheme == .off) 2 else bufs.len]) |buf| {
                const sh = mlx.getShape(buf.*);
                var picked = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(picked);
                try mlx.check(mlx.mlx_take_axis(&picked, buf.*, idx, 2, s));
                const lo: c_int = @intCast(base + 1 - entry.base);
                const hi: c_int = lo + @as(c_int, @intCast(rows.len));
                var moved = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice_update(&moved, buf.*, picked, &[_]c_int{ 0, 0, lo, 0 }, 4, &[_]c_int{ sh[0], sh[1], hi, sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                _ = mlx.mlx_array_free(buf.*);
                buf.* = moved;
            }
            // The rows now live in this cache's own buffer, not a restored share.
            entry.shared_view = false;
        }
    }

    /// Seal truncation: `len` counts total rows (sealed + tail); rows above
    /// the cut fall back into a raw dense tail, offset lands on the new
    /// block boundary, means keep their leading blocks.
    fn truncateSealedEntry(self: *KVCache, entry: *KVCacheEntry, len: usize, s: mlx.mlx_stream) !void {
        const tail_len: usize = if (entry.k_tail.ctx != null) @intCast(mlx.getShape(entry.k_tail)[2]) else 0;
        const total = entry.offset + tail_len;
        if (len >= total) return;
        if (len == 0) {
            const bufs = [_]*mlx.mlx_array{ &entry.keys, &entry.values, &entry.keys_scales, &entry.keys_biases, &entry.values_scales, &entry.values_biases, &entry.k_tail, &entry.v_tail, &entry.k_means, &entry.v_means, &entry.key_view, &entry.value_view, &entry.key_scales_view, &entry.key_biases_view, &entry.value_scales_view, &entry.value_biases_view };
            for (bufs) |b| {
                _ = mlx.mlx_array_free(b.*);
                b.* = mlx.mlx_array_new();
            }
            entry.initialized = false;
            entry.offset = 0;
            entry.base = 0;
            return;
        }
        const dense_k = try self.sealedDense(s, entry, true);
        defer _ = mlx.mlx_array_free(dense_k);
        const dense_v = try self.sealedDense(s, entry, false);
        defer _ = mlx.mlx_array_free(dense_v);

        const new_sealed = len / kv_quant.seal_block * kv_quant.seal_block;
        const nb: c_int = @intCast(new_sealed / kv_quant.seal_block);
        const k_sh = mlx.getShape(dense_k);
        const v_sh = mlx.getShape(dense_v);
        const len_c: c_int = @intCast(len);
        const ns_c: c_int = @intCast(new_sealed);
        const zeros = [_]c_int{ 0, 0, 0, 0 };
        const ones = [_]c_int{ 1, 1, 1, 1 };

        // Tail = the dense rows above the new block boundary (may be empty).
        if (len > new_sealed) {
            const ts = [_]c_int{ 0, 0, ns_c, 0 };
            const k_stop = [_]c_int{ k_sh[0], k_sh[1], len_c, k_sh[3] };
            _ = mlx.mlx_array_free(entry.k_tail);
            entry.k_tail = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&entry.k_tail, dense_k, &ts, 4, &k_stop, 4, &ones, 4, s));
            const v_stop = [_]c_int{ v_sh[0], v_sh[1], len_c, v_sh[3] };
            _ = mlx.mlx_array_free(entry.v_tail);
            entry.v_tail = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&entry.v_tail, dense_v, &ts, 4, &v_stop, 4, &ones, 4, s));
        } else {
            _ = mlx.mlx_array_free(entry.k_tail);
            _ = mlx.mlx_array_free(entry.v_tail);
            entry.k_tail = mlx.mlx_array_new();
            entry.v_tail = mlx.mlx_array_new();
        }

        // Means keep their first nb blocks.
        if (entry.k_means.ctx != null) {
            const m_sh = mlx.getShape(entry.k_means);
            const m_stop = [_]c_int{ m_sh[0], m_sh[1], nb, m_sh[3] };
            var km = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&km, entry.k_means, &zeros, 4, &m_stop, 4, &ones, 4, s));
            _ = mlx.mlx_array_free(entry.k_means);
            entry.k_means = km;
            var vm = mlx.mlx_array_new();
            const mv_sh = mlx.getShape(entry.v_means);
            const mv_stop = [_]c_int{ mv_sh[0], mv_sh[1], nb, mv_sh[3] };
            try mlx.check(mlx.mlx_slice(&vm, entry.v_means, &zeros, 4, &mv_stop, 4, &ones, 4, s));
            _ = mlx.mlx_array_free(entry.v_means);
            entry.v_means = vm;
        }
        entry.offset = new_sealed;
        try self.rebuildViews(entry, s);
    }

    pub fn truncate(self: *KVCache, len: usize, s: mlx.mlx_stream) !void {
        // A sliding ring cannot rewind past the rows it dropped: refuse before touching any entry.
        for (self.entries) |*entry| {
            if (entry.initialized and entry.base > 0 and len > 0 and len < entry.offset and len < entry.base + entry.window) return error.SlidingRowsDropped;
        }
        self.step = len;
        for (self.entries) |*entry| {
            if (self.config.scheme == .seal) {
                try self.truncateSealedEntry(entry, len, s);
                continue;
            }
            if (!entry.initialized) continue;
            if (len >= entry.offset) continue;

            // Free stale views (all 6: dense + 4 quant scale/bias views)
            _ = mlx.mlx_array_free(entry.key_view);
            _ = mlx.mlx_array_free(entry.value_view);
            entry.key_view = mlx.mlx_array_new();
            entry.value_view = mlx.mlx_array_new();
            if (self.config.scheme != .off) {
                _ = mlx.mlx_array_free(entry.key_scales_view);
                _ = mlx.mlx_array_free(entry.key_biases_view);
                _ = mlx.mlx_array_free(entry.value_scales_view);
                _ = mlx.mlx_array_free(entry.value_biases_view);
                entry.key_scales_view = mlx.mlx_array_new();
                entry.key_biases_view = mlx.mlx_array_new();
                entry.value_scales_view = mlx.mlx_array_new();
                entry.value_biases_view = mlx.mlx_array_new();
            }

            if (len == 0) {
                _ = mlx.mlx_array_free(entry.keys);
                _ = mlx.mlx_array_free(entry.values);
                entry.keys = mlx.mlx_array_new();
                entry.values = mlx.mlx_array_new();
                _ = mlx.mlx_array_free(entry.prefix_keys);
                _ = mlx.mlx_array_free(entry.prefix_values);
                _ = mlx.mlx_array_free(entry.prefix_key_view);
                _ = mlx.mlx_array_free(entry.prefix_value_view);
                entry.prefix_keys = mlx.mlx_array_new();
                entry.prefix_values = mlx.mlx_array_new();
                entry.prefix_key_view = mlx.mlx_array_new();
                entry.prefix_value_view = mlx.mlx_array_new();
                entry.prefix_len = 0;
                entry.shared_view = false;
                entry.shared_rows = 0;
                if (self.config.scheme != .off) {
                    _ = mlx.mlx_array_free(entry.keys_scales);
                    _ = mlx.mlx_array_free(entry.keys_biases);
                    _ = mlx.mlx_array_free(entry.values_scales);
                    _ = mlx.mlx_array_free(entry.values_biases);
                    entry.keys_scales = mlx.mlx_array_new();
                    entry.keys_biases = mlx.mlx_array_new();
                    entry.values_scales = mlx.mlx_array_new();
                    entry.values_biases = mlx.mlx_array_new();
                }
                entry.initialized = false;
                entry.offset = 0;
                entry.base = 0;
                continue;
            }

            if (entry.prefix_len > 0) {
                if (len < entry.prefix_len) {
                    // Truncated inside the read-only prefix: drop tail, narrow prefix view (still zero-copy).
                    _ = mlx.mlx_array_free(entry.keys);
                    _ = mlx.mlx_array_free(entry.values);
                    entry.keys = mlx.mlx_array_new();
                    entry.values = mlx.mlx_array_new();
                    _ = mlx.mlx_array_free(entry.prefix_key_view);
                    _ = mlx.mlx_array_free(entry.prefix_value_view);
                    entry.prefix_key_view = mlx.mlx_array_new();
                    entry.prefix_value_view = mlx.mlx_array_new();
                    entry.prefix_len = len;
                    entry.offset = len;
                    entry.shared_view = false;
                    entry.shared_rows = 0;
                    const plen_c: c_int = @intCast(len);
                    try buildSliceView(s, &entry.prefix_key_view, entry.prefix_keys, plen_c, 0);
                    try buildSliceView(s, &entry.prefix_value_view, entry.prefix_values, plen_c, 0);
                } else {
                    // Stayed inside the private tail: O(1) offset rewind, prefix untouched.
                    entry.offset = len;
                    if (len > entry.prefix_len) {
                        const tlen_c: c_int = @intCast(len - entry.prefix_len);
                        try buildSliceView(s, &entry.key_view, entry.keys, tlen_c, 0);
                        try buildSliceView(s, &entry.value_view, entry.values, tlen_c, 0);
                    }
                }
                continue;
            }

            // Just update offset — the buffer still holds data but views will
            // only expose [0:len]. No need to shrink the pre-allocated buffer.
            entry.offset = len;
            try self.rebuildViews(entry, s);
        }
    }

    /// Slice the entry's buffers to its live rows `[0, offset - base)` as the read views. `truncate` needs
    /// them after a rewind, and so does a RESTORED entry, whose views start empty: a layer that reads the
    /// cache before it first appends (GLM's DSA pools the previous indexer rows) would otherwise read nothing.
    fn rebuildViews(self: *const KVCache, entry: *KVCacheEntry, s: mlx.mlx_stream) !void {
        // Each buffer is sliced against its OWN shape — an MLA cache's V is narrower than its K.
        const shape = mlx.getShape(entry.keys);
        if (shape.len < 4) return;
        const seq_end: c_int = @intCast(entry.offset - entry.base);
        const v_start = [_]c_int{ 0, 0, 0, 0 };
        const v_stop = [_]c_int{ shape[0], shape[1], seq_end, shape[3] };
        const v_strides = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&entry.key_view, entry.keys, &v_start, 4, &v_stop, 4, &v_strides, 4, s));
        const val_shape = mlx.getShape(entry.values);
        const val_stop = [_]c_int{ val_shape[0], val_shape[1], seq_end, val_shape[3] };
        try mlx.check(mlx.mlx_slice(&entry.value_view, entry.values, &v_start, 4, &val_stop, 4, &v_strides, 4, s));
        if (self.config.scheme != .off) {
            // K and V scale/bias groups are as wide as their OWN payload —
            // an MLA cache's V is narrower than its K, so the value views
            // cannot be sliced against the key scales' shape.
            const sc_shape = mlx.getShape(entry.keys_scales);
            const sv_stop = [_]c_int{ sc_shape[0], sc_shape[1], seq_end, sc_shape[3] };
            try mlx.check(mlx.mlx_slice(&entry.key_scales_view, entry.keys_scales, &v_start, 4, &sv_stop, 4, &v_strides, 4, s));
            try mlx.check(mlx.mlx_slice(&entry.key_biases_view, entry.keys_biases, &v_start, 4, &sv_stop, 4, &v_strides, 4, s));
            const vsc_shape = mlx.getShape(entry.values_scales);
            const vsv_stop = [_]c_int{ vsc_shape[0], vsc_shape[1], seq_end, vsc_shape[3] };
            try mlx.check(mlx.mlx_slice(&entry.value_scales_view, entry.values_scales, &v_start, 4, &vsv_stop, 4, &v_strides, 4, s));
            try mlx.check(mlx.mlx_slice(&entry.value_biases_view, entry.values_biases, &v_start, 4, &vsv_stop, 4, &v_strides, 4, s));
        }
    }
};

/// Snapshot of a `KVCache` at a point in time. Owns its array handles (which
/// share buffers with the source via refcount) and frees them in `deinit`.
/// Created by `KVCache.snapshot()` and consumed by `KVCache.restore()`.
pub const KVCacheSnapshot = struct {
    entries: []KVCacheEntry,
    step: usize,
    allocator: std.mem.Allocator,
    config: KVQuantConfig,

    pub fn deinit(self: *KVCacheSnapshot) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
        }
        self.allocator.free(self.entries);
    }

    /// Bytes its arrays hold (the buffers' capacity, which a shared snapshot keeps alive).
    pub fn bytes(self: *const KVCacheSnapshot) u64 {
        var total: u64 = 0;
        for (self.entries) |e| {
            if (!e.initialized) continue;
            if (e.prefix_len > 0) {
                total += arrayBytes(e.prefix_keys) + arrayBytes(e.prefix_values);
            }
            const arrays = [_]mlx.mlx_array{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases };
            for (arrays[0..if (self.config.scheme != .off) 6 else 2]) |arr| {
                total += arrayBytes(arr);
            }
        }
        return total;
    }

    /// Shortest length this snapshot restores to: a sliding ring must still hold the window
    /// behind it. 0 when no ring has dropped a row.
    pub fn ringFloor(self: *const KVCacheSnapshot) usize {
        var floor: usize = 0;
        for (self.entries) |e| {
            if (e.initialized and e.base > 0) floor = @max(floor, e.base + e.window);
        }
        return floor;
    }

    /// Give up every array handle this snapshot holds, leaving it empty but deinit-able. The
    /// second half of restore by move: `KVCache.restore` binds through `mlx_array_set`, so the
    /// snapshot's second reference made `is_donatable()` fail and the first `writeAtOffset`
    /// privatised the whole prefix (5.13 GB / ~110 ms at 393k, 45% of the warm TTFT). Called
    /// only from `donateCheckout`, right before the slot's first write, so a request refused
    /// before then still hands back an intact entry.
    pub fn releaseHandles(self: *KVCacheSnapshot) void {
        for (self.entries) |*e| {
            freeKVEntry(e);
            e.* = newEmptyKVEntry();
        }
        self.step = 0;
    }

    /// Issue #330: a materialized copy of the first `len` tokens (sequence
    /// axis 2). `KVCache.truncate` is offset-only — the views shrink but a
    /// refcount-shared snapshot keeps the full buffer alive and
    /// `snapshotBytes` keeps billing its capacity — so a byte-budget trim
    /// must be a real slice + copy into fresh buffers. Each array is sliced
    /// against its OWN shape (affine scales/biases are [B,H,T,D/gs]; the
    /// packed codes [B,H,T,D*bits/32] — all carry T at axis 2).
    pub fn trimmedCopy(self: *const KVCacheSnapshot, len: usize, s: mlx.mlx_stream) !KVCacheSnapshot {
        const out = try self.allocator.alloc(KVCacheEntry, self.entries.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*e| freeKVEntry(e);
            self.allocator.free(out);
        }
        for (self.entries, 0..) |src, i| {
            out[i] = newEmptyKVEntry();
            built = i + 1;
            out[i].initialized = src.initialized;
            out[i].offset = @min(src.offset, len);
            // Seal banks are residuals — without the mean records + raw tail a
            // trimmed copy restores wrong data. Peer export refuses seal for
            // now rather than write a corrupt record.
            if (self.config.scheme == .seal) return error.SealSnapshotUnsupported;
            out[i].base = src.base;
            out[i].keep = src.keep;
            out[i].window = src.window;
            if (src.initialized and src.base > 0 and out[i].offset < src.offset and out[i].offset < src.base + src.window) return error.SlidingRowsDropped;
            if (src.initialized) {
                const keep = out[i].offset - src.base;
                if (src.prefix_len > 0) {
                    if (keep <= src.prefix_len) {
                        out[i].keys = try trimRowsOwned(src.prefix_keys, keep, s);
                        out[i].values = try trimRowsOwned(src.prefix_values, keep, s);
                    } else {
                        out[i].keys = try concatRowsOwned(src.prefix_keys, src.prefix_len, src.keys, keep - src.prefix_len, s);
                        out[i].values = try concatRowsOwned(src.prefix_values, src.prefix_len, src.values, keep - src.prefix_len, s);
                    }
                } else {
                    out[i].keys = try trimRowsOwned(src.keys, keep, s);
                    out[i].values = try trimRowsOwned(src.values, keep, s);
                }
                if (self.config.scheme != .off) {
                    out[i].keys_scales = try trimRowsOwned(src.keys_scales, keep, s);
                    out[i].keys_biases = try trimRowsOwned(src.keys_biases, keep, s);
                    out[i].values_scales = try trimRowsOwned(src.values_scales, keep, s);
                    out[i].values_biases = try trimRowsOwned(src.values_biases, keep, s);
                }
            }
        }
        // One batched eval, like `captureSsmCheckpoint`: without it the lazy
        // copy nodes pin the parent buffers — the capacity the trim exists
        // to release.
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            var count: usize = 0;
            for (out) |*e| {
                inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |arr| {
                    if (arr.ctx != null) {
                        _ = mlx.mlx_vector_array_append_value(vec, arr);
                        count += 1;
                    }
                }
            }
            if (count > 0) _ = mlx.mlx_eval(vec);
        }
        return .{ .entries = out, .step = @min(self.step, len), .allocator = self.allocator, .config = self.config };
    }
};

/// Slice `[0:rows]` on axis 2 and force a real copy (see
/// `materializedOwnedCopy` for why a plain slice keeps the parent alive).
fn trimRowsOwned(x: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return sliceRowsOwned(x, 0, rows, s);
}

/// Concatenate `prefix[0:plen]` and `tail[0:tlen]` on axis 2 into an owned contiguous buffer.
fn concatRowsOwned(prefix: mlx.mlx_array, plen: usize, tail: mlx.mlx_array, tlen: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const psh = mlx.mlx_array_shape(prefix);
    const tsh = mlx.mlx_array_shape(tail);
    var p_slice = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p_slice);
    var t_slice = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t_slice);
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&p_slice, prefix, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ psh[0], psh[1], @intCast(plen), psh[3] }, 4, &strides, 4, s));
    try mlx.check(mlx.mlx_slice(&t_slice, tail, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ tsh[0], tsh[1], @intCast(tlen), tsh[3] }, 4, &strides, 4, s));
    const parts = [_]mlx.mlx_array{ p_slice, t_slice };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
    return materializedOwnedCopy(s, cat);
}

/// `trimRowsOwned` over buffer rows `[from, to)`.
fn sliceRowsOwned(x: mlx.mlx_array, from: usize, to: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.mlx_array_shape(x);
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    const start = [_]c_int{ 0, 0, @intCast(from), 0 };
    const stop = [_]c_int{ sh[0], sh[1], @intCast(to), sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sliced, x, &start, 4, &stop, 4, &strides, 4, s));
    return materializedOwnedCopy(s, sliced);
}

// ── tests ──

// Bar: `KVCache.appendSpans` matches per-lane `update` / `updateSliding` bit-for-bit across affine 8-bit, 4-bit, dense, and sliding rings.
test "KVCache.appendSpans matches per-lane update bit-for-bit across affine 4/8-bit, dense and sliding rings" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const testing = std.testing;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();

    const makeBf16 = struct {
        fn run(gr: *ops.Graph, shape: []const c_int, seed: u64) !ops.Array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
            return gr.astype(try gr.fromSlice(f32, buf, shape), .bfloat16);
        }
    }.run;

    const kv_heads: c_int = 8;
    const hd: c_int = 128;
    const schemes = [_]KVQuantConfig{ KVQuantConfig.affine(8), KVQuantConfig.affine(4), KVQuantConfig.dense };
    const starts = [_]u32{ 0, 5, 8, 12 };
    const lens = [_]u32{ 3, 2, 4, 1 };
    const total_t: c_int = 16;

    for (schemes, 0..) |scheme, si| {
        for ([_]bool{ false, true }) |sliding| {
            const win: u32 = if (sliding) 16 else 0;
            const ring: u32 = if (sliding) 32 else 0;
            var got_c: [4]KVCache = undefined;
            var ref_c: [4]KVCache = undefined;
            var got_ptrs: [4]*KVCache = undefined;
            var built: usize = 0;
            defer for (0..built) |i| {
                got_c[i].deinit();
                ref_c[i].deinit();
            };
            for (0..4) |i| {
                got_c[i] = try KVCache.initWithConfig(testing.allocator, 1, scheme);
                ref_c[i] = try KVCache.initWithConfig(testing.allocator, 1, scheme);
                got_ptrs[i] = &got_c[i];
                built = i + 1;
                const init_len: c_int = @intCast(20 + i * 7);
                const k0 = try makeBf16(&g, &.{ 1, kv_heads, init_len, hd }, 0x9900 + si * 50 + i * 2);
                const v0 = try makeBf16(&g, &.{ 1, kv_heads, init_len, hd }, 0x9901 + si * 50 + i * 2);
                var dv1 = if (sliding) try got_c[i].updateSliding(0, k0, v0, s, 0, win, ring) else try got_c[i].update(0, k0, v0, s, 0);
                dv1.deinit();
                var dv2 = if (sliding) try ref_c[i].updateSliding(0, k0, v0, s, 0, win, ring) else try ref_c[i].update(0, k0, v0, s, 0);
                dv2.deinit();
            }

            const k_all = try makeBf16(&g, &.{ 1, kv_heads, total_t, hd }, 0xaa00 + si);
            const v_all = try makeBf16(&g, &.{ 1, kv_heads, total_t, hd }, 0xaa01 + si);

            try KVCache.appendSpans(k_all, v_all, &got_ptrs, &starts, &lens, 0, win, ring, s);
            for (0..4) |i| {
                const a: c_int = @intCast(starts[i]);
                const b: c_int = @intCast(starts[i] + lens[i]);
                const ks = try g.sliceAxis(k_all, 2, a, b);
                const vs = try g.sliceAxis(v_all, 2, a, b);
                var dv = if (sliding) try ref_c[i].updateSliding(0, ks, vs, s, 0, win, ring) else try ref_c[i].update(0, ks, vs, s, 0);
                dv.deinit();
            }

            for (0..4) |i| {
                try testing.expectEqual(ref_c[i].entries[0].offset, got_c[i].entries[0].offset);
                try testing.expectEqual(ref_c[i].entries[0].base, got_c[i].entries[0].base);
                var gdv = try got_c[i].denseView(0, s);
                defer gdv.deinit();
                var rdv = try ref_c[i].denseView(0, s);
                defer rdv.deinit();
                const gk = try g.astype(gdv.k, .float32);
                const rk = try g.astype(rdv.k, .float32);
                const gv = try g.astype(gdv.v, .float32);
                const rv = try g.astype(rdv.v, .float32);
                try ops.evalMany(&.{ gk, rk, gv, rv });
                const n_el = mlx.mlx_array_size(rk);
                try testing.expectEqual(n_el, mlx.mlx_array_size(gk));
                const gkd = mlx.mlx_array_data_float32(gk).?;
                const rkd = mlx.mlx_array_data_float32(rk).?;
                const gvd = mlx.mlx_array_data_float32(gv).?;
                const rvd = mlx.mlx_array_data_float32(rv).?;
                for (0..n_el) |j| {
                    try testing.expectEqual(rkd[j], gkd[j]);
                    try testing.expectEqual(rvd[j], gvd[j]);
                }
            }
        }
    }
}

test "split prefix: a non-NAX GPU keeps a 6.7K-token shared prefix contiguous and splits from 13.4K" {
    try std.testing.expect(KVCache.splitPrefixMin(true) <= 6725);
    try std.testing.expect(KVCache.splitPrefixMin(false) > 6725);
    try std.testing.expect(KVCache.splitPrefixMin(false) <= 13437);
}

test "KVCache seal4 beats affine4 on offset-carried keys and round-trips offsets" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const testing = std.testing;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();

    // Offset-carried synthetic KV: a large per-channel mean plus a small
    // residual — the class of signal BMS exists for. bf16, [1,2,64,128].
    const B: c_int = 1;
    const H: c_int = 2;
    const T: c_int = 64;
    const D: c_int = 128;
    const n: usize = @intCast(B * H * T * D);
    const kbuf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(kbuf);
    const vbuf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(vbuf);
    var prng = std.Random.DefaultPrng.init(0x5ea1);
    const rng = prng.random();
    for (0..n) |i| {
        const d = i % @as(usize, @intCast(D));
        const h = (i / (@as(usize, @intCast(T)) * @as(usize, @intCast(D)))) % @as(usize, @intCast(H));
        const off = @as(f32, @floatFromInt(h)) * 2.0 + @as(f32, @floatFromInt(d)) * 0.02;
        kbuf[i] = off + (rng.float(f32) - 0.5) * 0.4;
        vbuf[i] = off * -0.5 + (rng.float(f32) - 0.5) * 0.4;
    }
    const shape = [_]c_int{ B, H, T, D };
    const k_full = try g.astype(try g.fromSlice(f32, kbuf, &shape), .bfloat16);
    const v_full = try g.astype(try g.fromSlice(f32, vbuf, &shape), .bfloat16);
    try ops.evalMany(&.{ k_full, v_full });

    var seal_c = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.seal(4, 0));
    defer seal_c.deinit();
    var aff_c = try KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(4));
    defer aff_c.deinit();

    // Feed 8 tokens at a time: tail machinery + 4 seal events across 64.
    var t: usize = 0;
    while (t < 64) : (t += 8) {
        const tc: c_int = @intCast(t);
        const kc = try g.astype(try g.sliceAxis(k_full, 2, tc, tc + 8), .bfloat16);
        const vc = try g.astype(try g.sliceAxis(v_full, 2, tc, tc + 8), .bfloat16);
        var dv = try seal_c.update(0, kc, vc, s, 0);
        dv.deinit();
        var dv2 = try aff_c.update(0, kc, vc, s, 0);
        dv2.deinit();
    }
    try testing.expectEqual(@as(usize, 64), seal_c.seqLen(0));
    try testing.expectEqual(@as(usize, 64), seal_c.step);
    try testing.expectEqual(@as(usize, 64), aff_c.step);

    var sd = try seal_c.denseView(0, s);
    defer sd.deinit();
    var ad = try aff_c.denseView(0, s);
    defer ad.deinit();
    try testing.expect(!sd.has_quant_triple);

    const kf32 = try g.astype(k_full, .float32);
    const sk = try g.astype(sd.k, .float32);
    const ak = try g.astype(ad.k, .float32);
    const sv = try g.astype(sd.v, .float32);
    const av = try g.astype(ad.v, .float32);
    const vf32 = try g.astype(v_full, .float32);
    try ops.evalMany(&.{ kf32, sk, ak, sv, av, vf32 });

    const rms = struct {
        fn run(a: mlx.mlx_array, b: mlx.mlx_array, cnt: usize) f64 {
            const ad_ = mlx.mlx_array_data_float32(a).?;
            const bd_ = mlx.mlx_array_data_float32(b).?;
            var acc: f64 = 0;
            for (0..cnt) |j| {
                const e = @as(f64, ad_[j]) - @as(f64, bd_[j]);
                acc += e * e;
            }
            return @sqrt(acc / @as(f64, @floatFromInt(cnt)));
        }
    }.run;
    const seal_err_k = rms(sk, kf32, n);
    const aff_err_k = rms(ak, kf32, n);
    const seal_err_v = rms(sv, vf32, n);
    const aff_err_v = rms(av, vf32, n);
    // BMS must beat stock affine-4 on offset-carried data (omarchy-mlx
    // receipt: 0.31 vs 0.39 rms on offset-carried keys).
    try testing.expect(seal_err_k < aff_err_k);
    try testing.expect(seal_err_v < aff_err_v);

    // Spec-decode rewind: truncate(40) drops into block 2 — sealed prefix
    // (rows 0-31) stays bit-identical, rows 32-39 land back in the raw tail.
    try seal_c.truncate(40, s);
    try testing.expectEqual(@as(usize, 40), seal_c.seqLen(0));
    try testing.expectEqual(@as(usize, 40), seal_c.step);
    try testing.expectEqual(@as(usize, 32), seal_c.entries[0].offset);
    var sd2 = try seal_c.denseView(0, s);
    defer sd2.deinit();
    const k40 = try g.astype(try g.sliceAxis(k_full, 2, 0, 40), .float32);
    const sk2 = try g.astype(sd2.k, .float32);
    try ops.evalMany(&.{ k40, sk2 });
    try testing.expect(rms(sk2, k40, 40 * @as(usize, @intCast(B * H * D))) < seal_err_k * 2.0);
}
