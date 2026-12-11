//! A block's cache calls: `CacheOps` verdicts as errors, and a view in the shape the shared attention kernels read.

const abi = @import("../../abi/plugin.zig");
const block = @import("block.zig");
const DenseKVView = @import("../blocks/attention/kv_view.zig").DenseKVView;
const KVCache = @import("../kv/cache.zig").KVCache;
const msa2 = @import("../blocks/attention/msa2.zig");

const Array = block.Array;
const Ctx = block.Ctx;

fn ok(v: abi.Verdict) !void {
    if (!v.isOk()) return error.CacheOpFailed;
}

fn ab(a: Array) abi.Array {
    return .{ .ctx = a.ctx };
}

fn mx(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

/// Appends `k`/`v` at the current layer of the solo slot; the view reads the newest `keep` rows (0 = all).
pub fn append(c: *const Ctx, k: Array, v: Array, keep: u32) !abi.KvView {
    const o = try c.cacheOps();
    var out: abi.KvView = .{};
    try ok(o.append(c.cache(), c.layer, ab(k), ab(v), keep, .{ .ctx = c.stream().ctx }, &out));
    return out;
}

/// `append` to `cache` for a layer attending its last `window` keys: with a `ring` (rows >= the widest view) the
/// cache keeps only its newest `ring` rows, also through a whole-buffer view (`keep` 0), so the ring holds from the
/// slot's first chunk; 0 = every row.
pub fn appendSliding(c: *const Ctx, cache: abi.Handle, k: Array, v: Array, keep: u32, window: u32, ring: u32) !abi.KvView {
    const o = try c.cacheOps();
    const s: abi.Stream = .{ .ctx = c.stream().ctx };
    var out: abi.KvView = .{};
    if (ring > 0)
        try ok(o.append_ring(cache, c.layer, ab(k), ab(v), keep, window, ring, s, &out))
    else
        try ok(o.append(cache, c.layer, ab(k), ab(v), keep, s, &out));
    return out;
}

/// The rows `layer` of `cache` holds.
pub fn view(c: *const Ctx, cache: abi.Handle, layer: u32) !abi.KvView {
    const o = try c.cacheOps();
    var out: abi.KvView = .{};
    try ok(o.view(cache, layer, .{ .ctx = c.stream().ctx }, &out));
    return out;
}

/// Appends row `i` of the stacked `k`/`v` to slot `i`'s cache at the current layer.
pub fn appendRows(c: *const Ctx, k: Array, v: Array, keep: u32) !void {
    const o = try c.cacheOps();
    try ok(o.append_rows(c.caches.ptr, @intCast(c.caches.len), c.layer, ab(k), ab(v), keep, .{ .ctx = c.stream().ctx }));
}

/// Appends variable-length spans of `k`/`v` `[1, H, T, D]` to `c.caches` at the current layer (`c.caches[i]` gets
/// `lens[i]` rows from `starts[i]`; sliding ring when `ring > 0`). Returns false when the host predates `append_spans`.
pub fn appendSpans(c: *const Ctx, k: Array, v: Array, starts: []const u32, lens: []const u32, window: u32, ring: u32) !bool {
    const o = try c.cacheOps();
    const f = o.appendSpansOp() orelse return false;
    try ok(f(c.caches.ptr, @intCast(c.caches.len), c.layer, ab(k), ab(v), starts.ptr, lens.ptr, window, ring, .{ .ctx = c.stream().ctx }));
    return true;
}

pub fn release(c: *const Ctx, v: *abi.KvView) void {
    if (c.cache_ops) |o| o.release(v);
}


/// Returns the backing layer's MSA2 pooled-key cache slot (plus live NVMe pager hooks when active).
pub fn msa2Slot(c: *const Ctx, layer: u32) ?msa2.Msa2KeyIndexSlot {
    const o = c.cache_ops orelse return null;
    const ptr_op = o.kvCachePtrOp() orelse return null;
    const raw = ptr_op(c.cache()) orelse return null;
    const cache: *KVCache = @ptrCast(@alignCast(raw));
    if (layer >= cache.entries.len) return null;
    const entry = &cache.entries[layer];
    const pager = cache.activeMFlashPager();
    return .{
        .k_bar = &entry.msa2_k_bar,
        .pooled_tokens = &entry.msa2_pooled_tokens,
        .pager = pager,
        .history_id = cache.mflash_history_id,
        .layer = @intCast(layer),
        .next_prefetch_layer = if (cache.entries.len > 1) @intCast((layer + 1) % cache.entries.len) else null,
        .spilled_blocks = &entry.mflash_spilled_blocks,
        .block_tokens_out = &entry.mflash_block_tokens,
        .kv_base_tokens = entry.base,
        .total_kv_tokens = entry.offset,
    };
}

/// Logical KV length for MSA2 budget gating (honors shed cold rows when paged).
pub fn msa2TotalKvLen(slot: ?msa2.Msa2KeyIndexSlot, view_len: c_int) c_int {
    if (slot) |sl| {
        if (sl.total_kv_tokens > 0) return @intCast(sl.total_kv_tokens);
        if (sl.kv_base_tokens > 0) return view_len + @as(c_int, @intCast(sl.kv_base_tokens));
    }
    return view_len;
}
/// `v` as the shared attention kernels take it (its arrays stay the view's).
pub fn dense(v: abi.KvView) DenseKVView {
    return .{
        .k = mx(v.k),
        .v = mx(v.v),
        .owned = false,
        .k_triple_q = mx(v.k_q),
        .k_triple_scales = mx(v.k_scales),
        .k_triple_biases = mx(v.k_biases),
        .v_triple_q = mx(v.v_q),
        .v_triple_scales = mx(v.v_scales),
        .v_triple_biases = mx(v.v_biases),
        .has_quant_triple = v.bits != 0,
        .bits = v.bits,
        .group_size = v.group_size,
        .kv_cap = @intCast(v.capacity),
    };
}

/// The current layer's recurrent state of the solo slot, borrowed; null before its first write.
pub fn state(c: *const Ctx, slot: abi.StateSlot) !?Array {
    const o = try c.cacheOps();
    const a = o.state(c.cache(), c.layer, slot);
    return if (a.ctx == null) null else mx(a);
}

/// Replaces the current layer's recurrent state (the cache takes its own reference).
pub fn setState(c: *const Ctx, slot: abi.StateSlot, value: Array) !void {
    const o = try c.cacheOps();
    try ok(o.set_state(c.cache(), c.layer, slot, ab(value)));
}

/// `x` owned by the layer's graph, or null.
pub fn own(c: *const Ctx, x: ?Array) !?Array {
    return if (x) |a| try c.g.adopt(a) else null;
}
