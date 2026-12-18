//! engines/mlx/ssm/group.
//! Owns SsmMergeKind, ssm_member_gen_src, nextSsmMemberGen, SsmGroupMember, SsmPatchFields, PersistentSsmGroup, and 42 more.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const pool = @import("../../../mlx/pool.zig");
const system = @import("../../../sdk/util/system.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const materializedOwnedCopy = @import("../../../mlx/array.zig").materializedOwnedCopy;
const ssmFreeQsaState = @import("../../../plugins/qwen4_exp/qsa/history.zig").ssmFreeQsaState;
const attn256MaxDiff = @import("../../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
const MAX_BATCH_ROWS = @import("../batched/layered.zig").MAX_BATCH_ROWS;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const KVCache = @import("../kv/cache.zig").KVCache;
const Transformer = @import("../transformer.zig").Transformer;
const captureSsmCheckpoint = @import("checkpoint.zig").captureSsmCheckpoint;
const restoreSsmCheckpoint = @import("checkpoint.zig").restoreSsmCheckpoint;
const SSMCacheEntry = @import("entry.zig").SSMCacheEntry;
const ssmEntryBytes = @import("entry.zig").ssmEntryBytes;
const splitSpecCaptures = @import("entry.zig").splitSpecCaptures;
const ssmFreeSpecCapture = @import("entry.zig").ssmFreeSpecCapture;
const ssmRollbackFromCapture = @import("entry.zig").ssmRollbackFromCapture;
const ssmSnapshot = @import("entry.zig").ssmSnapshot;
const ssmSnapshotDeinit = @import("entry.zig").ssmSnapshotDeinit;

pub const SsmMergeKind = packed struct {
    linear: bool = false,
    ple: bool = false,
};

/// Single process-wide owner of raised MLX buffer-pool caps across all live
/// `PersistentSsmGroup` instances so out-of-order model unloads always keep the
/// highest active target and restore the original process cap once the last owner leaves.
const SsmPoolCaps = struct {
    const MAX_OWNERS = 32;
    const Entry = struct { owner: usize = 0, target: usize = 0 };

    entries: [MAX_OWNERS]Entry = @splat(.{}),

    fn maxTarget(self: *const SsmPoolCaps) usize {
        var best: usize = 0;
        for (self.entries) |e| {
            if (e.owner != 0 and e.target > best) best = e.target;
        }
        return best;
    }

    pub fn acquire(self: *SsmPoolCaps, owner: usize, target: usize) bool {
        if (owner == 0 or target == 0) return false;
        var slot: ?usize = null;
        var existed = false;
        var prev_target: usize = 0;
        for (&self.entries, 0..) |*e, i| {
            if (e.owner == owner) {
                existed = true;
                prev_target = e.target;
                if (target > e.target) e.target = target;
                slot = i;
                break;
            }
            if (e.owner == 0 and slot == null) slot = i;
        }
        const idx = slot orelse return false;
        if (!existed) self.entries[idx] = .{ .owner = owner, .target = target };
        if (pool.setPersistentRaise(self.maxTarget())) return true;
        if (!existed) {
            self.entries[idx] = .{};
        } else {
            self.entries[idx].target = prev_target;
        }
        return false;
    }

    pub fn release(self: *SsmPoolCaps, owner: usize) void {
        if (owner == 0) return;
        var found = false;
        for (&self.entries) |*e| {
            if (e.owner == owner) {
                e.* = .{};
                found = true;
                break;
            }
        }
        if (!found) return;
        _ = pool.setPersistentRaise(self.maxTarget());
    }
};

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const SsmGroupState = struct {
    ssm_member_gen_src: std.atomic.Value(u64) = .init(1),
    pool_caps: SsmPoolCaps = .{},
};
pub const ssmGroup_shared = @import("../../../sdk/util/shared.zig").Shared(SsmGroupState, "ssm_group", .{}, @This());
inline fn ssmGroup() *SsmGroupState {
    return ssmGroup_shared.get();
}

pub fn nextSsmMemberGen() u64 {
    return ssmGroup().ssm_member_gen_src.fetchAdd(1, .monotonic);
}

const SsmGroupMember = struct {
    key: usize,
    gen: u64,
    entries: []SSMCacheEntry,
};

const SsmPatchFields = packed struct {
    conv: bool = false,
    ssm: bool = false,
    aux: bool = false,
};

/// The batched tick's one owner of the merged GDN/conv/PLE state across ticks.
/// A stable group reads the current generation and writes the next; slots hold
/// (group, row, member_gen), never a slice view. Rows leave through
/// `ssmExportRow` (materialized + evaluated) before any generation is freed, and
/// `entries[].member_gen` is the ONE guard: any write outside the group bumps it
/// and `matches()` then refuses the slot. Retirement is MLX refcount: every
/// consumer holds its own handle.
pub const VerifyPhase = enum { none, captured, deferred_ssm };

pub const PersistentSsmGroup = struct {
    allocator: std.mem.Allocator = undefined,
    n: usize = 0,
    n_live: usize = 0,
    keys: []usize = &.{},
    gens: []u64 = &.{},
    member_entries: [][]SSMCacheEntry = &.{},
    layers: []SSMCacheEntry = &.{},
    kinds: []SsmMergeKind = &.{},
    live: bool = false,
    verify_phase: VerifyPhase = .none,
    verify_len: u32 = 0,
    pending_rollback: [MAX_BATCH_ROWS]i32 = @splat(-1),
    /// `[n]` int32 GPU array when `verify_phase == .deferred_ssm`: `-1` reads `ssm_state[b]`,
    /// `>= 0` reads `spec_state_seq[idx[b], b]` inline on the next GDN kernel.
    deferred_rollback_idx: mlx.mlx_array = .{ .ctx = null },
    /// True while this group holds a process-wide MLX buffer-pool raise in `ssmGroup().pool_caps`.
    /// Highest verify sequence length whose double-buffered Metal pool has already warmed since
    /// this group became live, plus remaining cold-pool verify rounds to exclude from planner pricing.
    pool_warmed_verify_len: c_int = 0,
    pool_warmup_rounds: u8 = 0,
    pool_cap_held: bool = false,

    pub fn hasPendingVerify(self: *const PersistentSsmGroup) bool {
        return self.live and self.verify_phase != .none;
    }

    pub fn hasDeferredSsmRollback(self: *const PersistentSsmGroup) bool {
        return self.live and self.verify_phase == .deferred_ssm and self.deferred_rollback_idx.ctx != null;
    }

    /// Bytes currently held by this group's transient speculative verify captures (`spec_state_seq`,
    /// `spec_conv_input`, `spec_ple_input`). Already counted in `active_mem`, so `groupMaxRows` adds
    /// them back before sizing rotating state to avoid flapping after each verify round.
    pub fn liveSpecCaptureBytes(self: *const PersistentSsmGroup) u64 {
        if (!self.live) return 0;
        var total: u64 = 0;
        for (self.layers) |*m| {
            inline for (.{ m.spec_state_seq, m.spec_conv_input, m.spec_ple_input }) |arr| {
                if (arr.ctx != null) total +|= @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
            }
        }
        return total;
    }

    pub fn raiseSpecPoolCap(self: *PersistentSsmGroup) void {
        ssmGroupRaisePoolCap(self);
    }

    pub fn matches(self: *const PersistentSsmGroup, ctxs: []const *ForwardCtx) bool {
        if (!self.live or self.n != ctxs.len or self.n_live != self.n) return false;
        for (ctxs, 0..) |c, i| {
            const entries = c.ssm_entries orelse return false;
            if (self.keys[i] != @intFromPtr(entries.ptr)) return false;
            if (entries.len == 0 or self.gens[i] != entries[0].member_gen) return false;
        }
        return true;
    }

    pub const RowMatch = enum { none, dense, sparse };

    /// Checks whether `ctxs` is the exact live set of this group (no joiners, no un-dropped
    /// leavers) and fills `out_rows[0..ctxs.len]` with each slot's persistent row index.
    /// Keeps the current capacity until `ctxs.len <= self.n / 2`, eliminating per-exit repacks
    /// and Metal buffer-pool bucket misses during wave tails.
    pub fn matchRows(self: *const PersistentSsmGroup, ctxs: []const *ForwardCtx, out_rows: []i32) RowMatch {
        if (!self.live or ctxs.len < 2 or ctxs.len != self.n_live or ctxs.len > self.n) return .none;
        if (ctxs.len * 2 <= self.n) return .none;
        var identity = ctxs.len == self.n;
        for (ctxs, 0..) |c, i| {
            const entries = c.ssm_entries orelse return .none;
            if (entries.len == 0) return .none;
            const key = @intFromPtr(entries.ptr);
            const gen = entries[0].member_gen;
            if (i < self.n and self.keys[i] == key and self.gens[i] == gen) {
                out_rows[i] = @intCast(i);
                continue;
            }
            const r = ssmFindOldRow(self, key, gen) orelse return .none;
            out_rows[i] = @intCast(r);
            identity = false;
        }
        return if (identity) .dense else .sparse;
    }

    fn clearLayers(self: *PersistentSsmGroup) void {
        if (!self.live) return;
        ssmUnbindAll(self);
        for (self.layers) |*m| ssmFreeMergedLayer(m);
        if (self.deferred_rollback_idx.ctx != null) _ = mlx.mlx_array_free(self.deferred_rollback_idx);
        self.allocator.free(self.layers);
        self.allocator.free(self.keys);
        self.allocator.free(self.gens);
        self.allocator.free(self.member_entries);
        self.allocator.free(self.kinds);
        self.layers = &.{};
        self.keys = &.{};
        self.gens = &.{};
        self.member_entries = &.{};
        self.kinds = &.{};
        self.n = 0;
        self.n_live = 0;
        self.live = false;
        self.verify_phase = .none;
        self.verify_len = 0;
        self.pending_rollback = @splat(-1);
        self.deferred_rollback_idx = .{ .ctx = null };
        self.pool_warmed_verify_len = 0;
        self.pool_warmup_rounds = 0;
    }

    fn releasePoolCap(self: *PersistentSsmGroup) void {
        if (!self.pool_cap_held) return;
        ssmGroup().pool_caps.release(@intFromPtr(self));
        self.pool_cap_held = false;
    }

    fn clear(self: *PersistentSsmGroup) void {
        self.clearLayers();
        self.releasePoolCap();
    }

    pub fn deinit(self: *PersistentSsmGroup) void {
        self.clear();
    }
};

pub const ssmConcatAxis0 = @import("../../../mlx/array.zig").concatAxis0;

fn ssmRowRangeView(s: mlx.mlx_stream, arr: mlx.mlx_array, from: usize, to: usize) !mlx.mlx_array {
    const shape = mlx.getShape(arr);
    if (shape.len > 8) return error.SsmRankTooHigh;
    if (from == 0 and to == @as(usize, @intCast(shape[0]))) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, arr));
        return out;
    }
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    start[0] = @intCast(from);
    stop[0] = @intCast(to);
    for (1..shape.len) |d| stop[d] = shape[d];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
    return out;
}

fn ssmRowView(s: mlx.mlx_stream, arr: mlx.mlx_array, i: usize) !mlx.mlx_array {
    return ssmRowRangeView(s, arr, i, i + 1);
}

pub fn ssmFreeMergedLayer(m: *SSMCacheEntry) void {
    if (m.conv_state.ctx != null) _ = mlx.mlx_array_free(m.conv_state);
    if (m.ssm_state.ctx != null) _ = mlx.mlx_array_free(m.ssm_state);
    if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
    ssmFreeSpecCapture(m);
    m.conv_state = .{ .ctx = null };
    m.ssm_state = .{ .ctx = null };
    m.aux_state = .{ .ctx = null };
    m.initialized = false;
}

pub fn ssmMergeLayer(s: mlx.mlx_stream, ctxs: []const *ForwardCtx, layer: usize, kind: SsmMergeKind) !SSMCacheEntry {
    // The qwen4 PLE layer's dilated-conv window is merged like the SSM state.
    var out: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = kind.linear };
    errdefer ssmFreeMergedLayer(&out);
    var parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    const n = ctxs.len;
    if (kind.linear) {
        for (ctxs, 0..) |c, i| parts[i] = c.ssm_entries.?[layer].conv_state;
        out.conv_state = try ssmConcatAxis0(s, parts[0..n]);
        for (ctxs, 0..) |c, i| parts[i] = c.ssm_entries.?[layer].ssm_state;
        out.ssm_state = try ssmConcatAxis0(s, parts[0..n]);
    }
    if (kind.ple) {
        for (ctxs, 0..) |c, i| parts[i] = c.ssm_entries.?[layer].aux_state;
        out.aux_state = try ssmConcatAxis0(s, parts[0..n]);
    }
    return out;
}

pub fn ssmSplitLayer(s: mlx.mlx_stream, m: *const SSMCacheEntry, ctxs: []const *ForwardCtx, layer: usize, kind: SsmMergeKind) !void {
    for (ctxs, 0..) |c, i| {
        var e = &c.ssm_entries.?[layer];
        if (kind.linear) {
            const conv_own = try ssmRowView(s, m.conv_state, i);
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            e.conv_state = conv_own;
            const ssm_own = try ssmRowView(s, m.ssm_state, i);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            e.ssm_state = ssm_own;
            e.initialized = true;
        }
        if (kind.ple) {
            const aux_own = try ssmRowView(s, m.aux_state, i);
            ssmFreeQsaState(e);
            e.aux_state = aux_own;
        }
        try splitSpecCaptures(s, m, e, i);
    }
}

fn ssmMergeAll(alloc: std.mem.Allocator, s: mlx.mlx_stream, ctxs: []const *ForwardCtx, kinds: []const SsmMergeKind) ![]SSMCacheEntry {
    const merged = try alloc.alloc(SSMCacheEntry, kinds.len);
    var built: usize = 0;
    errdefer {
        for (merged[0..built]) |*m| ssmFreeMergedLayer(m);
        alloc.free(merged);
    }
    for (merged, 0..) |*m, l| {
        m.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
        if (!kinds[l].linear and !kinds[l].ple) {
            built = l + 1;
            continue;
        }
        m.* = try ssmMergeLayer(s, ctxs, l, kinds[l]);
        built = l + 1;
    }
    return merged;
}

pub fn ssmSplitAll(s: mlx.mlx_stream, merged: []const SSMCacheEntry, ctxs: []const *ForwardCtx, kinds: []const SsmMergeKind) !void {
    for (merged, 0..) |*m, l| {
        if (!kinds[l].linear and !kinds[l].ple) continue;
        try ssmSplitLayer(s, m, ctxs, l, kinds[l]);
    }
}

pub fn ssmBindSlotRefs(group: *PersistentSsmGroup, ctxs: []const *ForwardCtx) void {
    for (ctxs, 0..) |c, row| {
        const entries = c.ssm_entries orelse continue;
        for (entries, 0..) |*e, l| {
            e.group = group;
            e.group_row = @intCast(row);
            e.group_layer = @intCast(l);
        }
    }
}

fn ssmUnbindEntries(group: *PersistentSsmGroup, entries: []SSMCacheEntry) void {
    for (entries) |*e| {
        if (e.group == group) e.group = null;
    }
}

fn ssmUnbindAll(group: *PersistentSsmGroup) void {
    if (!group.live) return;
    for (group.member_entries) |entries| ssmUnbindEntries(group, entries);
}

fn ssmGroupAdopt(
    group: *PersistentSsmGroup,
    alloc: std.mem.Allocator,
    ctxs: []const *ForwardCtx,
    kinds: []const SsmMergeKind,
    merged: []SSMCacheEntry,
) !void {
    group.clearLayers();
    errdefer group.releasePoolCap();
    group.allocator = alloc;
    const n = ctxs.len;
    const keys = try alloc.alloc(usize, n);
    errdefer alloc.free(keys);
    const gens = try alloc.alloc(u64, n);
    errdefer alloc.free(gens);
    const member_entries = try alloc.alloc([]SSMCacheEntry, n);
    errdefer alloc.free(member_entries);
    const kinds_copy = try alloc.dupe(SsmMergeKind, kinds);
    errdefer alloc.free(kinds_copy);
    for (ctxs, 0..) |c, i| {
        const entries = c.ssm_entries.?;
        keys[i] = @intFromPtr(entries.ptr);
        gens[i] = if (entries.len > 0) entries[0].member_gen else c.ssm_member_gen;
        member_entries[i] = entries;
        c.ssm_member_gen = gens[i];
        for (entries) |*e| e.member_gen = gens[i];
    }
    group.keys = keys;
    group.gens = gens;
    group.member_entries = member_entries;
    group.kinds = kinds_copy;
    group.layers = merged;
    group.n = n;
    group.n_live = n;
    group.live = true;
    for (ctxs) |c| {
        if (c.ssm_entries) |entries| {
            for (entries) |*e| e.member_gen = c.ssm_member_gen;
        }
    }
    ssmBindSlotRefs(group, ctxs);
}

/// Copies of a group's recurrent state alive at once: two rotating generations of `ssm_state` plus
/// `spec_state_seq` (up to depth 3).
const SSM_GROUP_GENERATIONS: u64 = 8;

/// Most rows a speculative group may hold in `headroom`, each holding `row_ssm_bytes` of recurrent state.
/// Half of the headroom is left for the batch's own KV and verify transients: a group past that thrashes a
/// small-RAM Mac (36 GB at N=32 ran 20x slower than plain batched decode).
pub fn ssmGroupMaxRows(row_ssm_bytes: u64, headroom: u64) usize {
    if (row_ssm_bytes == 0) return std.math.maxInt(usize);
    return @intCast(headroom / (row_ssm_bytes *| SSM_GROUP_GENERATIONS *| 2));
}

/// Pure sizing for a live batched recurrent group's MLX buffer pool: holds two rotating
/// generations of `ssm_state` + `spec_state_seq` (up to depth 3) plus headroom, capped at RAM/4
/// and remaining GPU working-set headroom (`ws - active`).
pub fn ssmGroupPoolTargetBytes(ssm_bytes: u64, total_ram: u64, ws_headroom: ?u64) u64 {
    if (ssm_bytes == 0 or total_ram == 0) return 0;
    const GB: u64 = 1 << 30;
    const needed = ssm_bytes *| SSM_GROUP_GENERATIONS +| (2 * GB);
    const cap = @min(needed, total_ram / 4);
    return if (ws_headroom) |room| @min(cap, room) else cap;
}

fn ssmGroupRaisePoolCap(group: *PersistentSsmGroup) void {
    if (!group.live or group.n < 2 or env.span(.MLX_SERVE_CACHE_LIMIT) != null) {
        group.releasePoolCap();
        return;
    }
    var ssm_bytes: u64 = 0;
    for (group.layers, group.kinds) |*m, kind| {
        if (!kind.linear) continue;
        ssm_bytes +|= ssmEntryBytes(m);
    }
    const ws = system.deviceWorkingSet();
    const ws_headroom: ?u64 = if (ws > 0) ws -| system.memoryNow().active else null;
    const target = ssmGroupPoolTargetBytes(ssm_bytes, system.getTotalMemBytes(), ws_headroom);
    if (target == 0) {
        group.releasePoolCap();
        return;
    }
    if (ssmGroup().pool_caps.acquire(@intFromPtr(group), @intCast(target))) {
        group.pool_cap_held = true;
    } else {
        group.releasePoolCap();
    }
}

pub fn ssmBumpMemberGenEntries(entries: []SSMCacheEntry) void {
    const g = nextSsmMemberGen();
    for (entries) |*e| e.member_gen = g;
}

/// A cold write to a slot's entries (prefix-cache reset) must also leave the group,
/// or a repack would resurrect the pre-reset row from the merged buffer.
pub fn ssmDetachFromGroup(entries: []SSMCacheEntry) void {
    for (entries) |*e| {
        e.group = null;
        e.group_row = 0;
        e.group_layer = 0;
    }
    ssmBumpMemberGenEntries(entries);
}

pub fn ssmEvalHandles(arrs: []const mlx.mlx_array) void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (arrs) |a| {
        if (a.ctx == null) continue;
        _ = mlx.mlx_vector_array_append_value(vec, a);
        count += 1;
    }
    if (count > 0) _ = mlx.mlx_eval(vec);
}

fn ssmSelectStateBatch(
    s: mlx.mlx_stream,
    cur: mlx.mlx_array,
    spec_seq: mlx.mlx_array,
    verify_len: u32,
    keep_4d: mlx.mlx_array,
    idx_5d: mlx.mlx_array,
) !mlx.mlx_array {
    const seq_sh = mlx.getShape(spec_seq);
    const out_sh = [_]c_int{ seq_sh[1], seq_sh[2], seq_sh[3], seq_sh[4] };
    if (verify_len == 2) {
        var seq0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(seq0);
        if (seq_sh[0] == 1) {
            try mlx.check(mlx.mlx_reshape(&seq0, spec_seq, &out_sh, 4, s));
        } else {
            var s0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(s0);
            try mlx.check(mlx.mlx_slice(&s0, spec_seq, &.{ 0, 0, 0, 0, 0 }, 5, &.{ 1, seq_sh[1], seq_sh[2], seq_sh[3], seq_sh[4] }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
            try mlx.check(mlx.mlx_reshape(&seq0, s0, &out_sh, 4, s));
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_where(&out, keep_4d, cur, seq0, s));
        return out;
    }
    const k_steps: c_int = @intCast(verify_len - 1);
    var prefix_owned = mlx.mlx_array{ .ctx = null };
    defer if (prefix_owned.ctx != null) {
        _ = mlx.mlx_array_free(prefix_owned);
    };
    const prefix = if (seq_sh[0] == k_steps) spec_seq else blk: {
        prefix_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&prefix_owned, spec_seq, &.{ 0, 0, 0, 0, 0 }, 5, &.{ k_steps, seq_sh[1], seq_sh[2], seq_sh[3], seq_sh[4] }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
        break :blk prefix_owned;
    };
    var final_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(final_exp);
    try mlx.check(mlx.mlx_expand_dims(&final_exp, cur, 0, s));
    const all = try ssmConcatAxis0(s, &.{ prefix, final_exp });
    defer _ = mlx.mlx_array_free(all);
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_along_axis(&taken, all, idx_5d, 0, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, taken, &out_sh, 4, s));
    return out;
}

fn ssmSelectWindowBatch(
    s: mlx.mlx_stream,
    cur: mlx.mlx_array,
    spec_input: mlx.mlx_array,
    verify_len: u32,
    keep_3d: mlx.mlx_array,
    idx_4d: mlx.mlx_array,
) !mlx.mlx_array {
    const ci_sh = mlx.getShape(spec_input);
    const t_len: c_int = @intCast(verify_len);
    const state_len = ci_sh[1] - t_len;
    if (verify_len == 2) {
        var hist1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hist1);
        try mlx.check(mlx.mlx_slice(&hist1, spec_input, &.{ 0, 1, 0 }, 3, &.{ ci_sh[0], 1 + state_len, ci_sh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_where(&out, keep_3d, cur, hist1, s));
        return out;
    }
    const k_steps: usize = @intCast(verify_len - 1);
    if (k_steps > 32) return error.SsmVerifyLenTooWide;
    var wins: [32]mlx.mlx_array = @splat(.{ .ctx = null });
    var n_wins: usize = 0;
    defer for (wins[0..n_wins]) |w| {
        _ = mlx.mlx_array_free(w);
    };
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (0..k_steps) |w| {
        const cstart: c_int = @intCast(1 + w);
        var slice = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(slice);
        try mlx.check(mlx.mlx_slice(&slice, spec_input, &.{ 0, cstart, 0 }, 3, &.{ ci_sh[0], cstart + state_len, ci_sh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        wins[n_wins] = slice;
        n_wins += 1;
        _ = mlx.mlx_vector_array_append_value(vec, slice);
    }
    _ = mlx.mlx_vector_array_append_value(vec, cur);
    var stacked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_stack_axis(&stacked, vec, 0, s));
    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_along_axis(&taken, stacked, idx_4d, 0, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, taken, &.{ ci_sh[0], state_len, ci_sh[2] }, 3, s));
    return out;
}

/// Materializes a single layer's deferred GDN rollback when a fallback path cannot
/// fuse the read into the Metal recurrence kernel.
pub fn ssmMaterializeDeferredState(s: mlx.mlx_stream, m: *SSMCacheEntry, rollback_idx: mlx.mlx_array) !void {
    if (m.spec_state_seq.ctx == null or m.ssm_state.ctx == null) return;
    const seq_sh = mlx.getShape(m.spec_state_seq);
    if (seq_sh.len != 5 or seq_sh[0] < 1) return error.SsmVerifyLenTooWide;
    const n = seq_sh[1];
    const zero = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero);
    var is_keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_keep);
    try mlx.check(mlx.mlx_less(&is_keep, rollback_idx, zero, s));
    var keep_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep_4d);
    var idx_5d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_5d);
    const verify_len: u32 = @intCast(seq_sh[0] + 1);
    if (verify_len == 2) {
        try mlx.check(mlx.mlx_reshape(&keep_4d, is_keep, &[_]c_int{ n, 1, 1, 1 }, 4, s));
    } else {
        const s_prev = mlx.mlx_array_new_int(seq_sh[0]);
        defer _ = mlx.mlx_array_free(s_prev);
        var sel_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sel_idx);
        try mlx.check(mlx.mlx_where(&sel_idx, is_keep, s_prev, rollback_idx, s));
        try mlx.check(mlx.mlx_reshape(&idx_5d, sel_idx, &[_]c_int{ 1, n, 1, 1, 1 }, 5, s));
    }
    const next_ssm = try ssmSelectStateBatch(s, m.ssm_state, m.spec_state_seq, verify_len, keep_4d, idx_5d);
    _ = mlx.mlx_array_free(m.ssm_state);
    m.ssm_state = next_ssm;
    _ = mlx.mlx_array_free(m.spec_state_seq);
    m.spec_state_seq = .{ .ctx = null };
}

/// Flushes tiny conv/PLE verify captures now and defers the large per-layer GDN
/// `ssm_state` rollback into the next stable batched GDN kernel read (zero extra
/// DRAM copy). If every slot full-accepted, frees all captures with zero GPU ops.
pub fn ssmGroupDeferSsmRollback(s: mlx.mlx_stream, group: *PersistentSsmGroup) !void {
    if (!group.hasPendingVerify()) return;
    if (group.verify_phase == .deferred_ssm) return;
    const verify_len = group.verify_len;
    const n = group.n;
    const max_partial: i32 = if (verify_len > 1) @intCast(verify_len - 1) else 0;
    var any_rollback = false;
    for (group.pending_rollback[0..n]) |acc| {
        if (acc >= 0 and acc < max_partial) {
            any_rollback = true;
            break;
        }
    }
    if (!any_rollback) {
        for (group.layers) |*m| ssmFreeSpecCapture(m);
        if (group.deferred_rollback_idx.ctx != null) {
            _ = mlx.mlx_array_free(group.deferred_rollback_idx);
            group.deferred_rollback_idx = .{ .ctx = null };
        }
        group.verify_phase = .none;
        group.verify_len = 0;
        @memset(&group.pending_rollback, -1);
        return;
    }
    if (verify_len > 33) return error.SsmVerifyLenTooWide;

    var keep_3d: mlx.mlx_array = .{ .ctx = null };
    defer if (keep_3d.ctx != null) {
        _ = mlx.mlx_array_free(keep_3d);
    };
    var idx_4d: mlx.mlx_array = .{ .ctx = null };
    defer if (idx_4d.ctx != null) {
        _ = mlx.mlx_array_free(idx_4d);
    };
    const ni: c_int = @intCast(n);
    var ridx_buf: [MAX_BATCH_ROWS]i32 = undefined;
    for (0..n) |b| {
        const acc = group.pending_rollback[b];
        ridx_buf[b] = if (acc >= 0 and acc < max_partial) acc else -1;
    }
    if (verify_len == 2) {
        var keep_buf: [MAX_BATCH_ROWS]bool = undefined;
        for (0..n) |b| keep_buf[b] = ridx_buf[b] < 0;
        keep_3d = mlx.mlx_array_new_data(&keep_buf, &[_]c_int{ ni, 1, 1 }, 3, .bool_);
    } else {
        var idx_buf: [MAX_BATCH_ROWS]i32 = undefined;
        for (0..n) |b| idx_buf[b] = if (ridx_buf[b] >= 0) ridx_buf[b] else max_partial;
        idx_4d = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{ 1, ni, 1, 1 }, 4, .int32);
    }

    var any_ssm_deferred = false;
    for (group.layers) |*m| {
        if (m.spec_conv_input.ctx != null and m.conv_state.ctx != null) {
            const next_conv = try ssmSelectWindowBatch(s, m.conv_state, m.spec_conv_input, verify_len, keep_3d, idx_4d);
            _ = mlx.mlx_array_free(m.conv_state);
            m.conv_state = next_conv;
            _ = mlx.mlx_array_free(m.spec_conv_input);
            m.spec_conv_input = .{ .ctx = null };
        }
        if (m.spec_ple_input.ctx != null and m.aux_state.ctx != null) {
            const next_aux = try ssmSelectWindowBatch(s, m.aux_state, m.spec_ple_input, verify_len, keep_3d, idx_4d);
            _ = mlx.mlx_array_free(m.aux_state);
            m.aux_state = next_aux;
            _ = mlx.mlx_array_free(m.spec_ple_input);
            m.spec_ple_input = .{ .ctx = null };
        }
        if (m.spec_state_seq.ctx != null and m.ssm_state.ctx != null) {
            any_ssm_deferred = true;
            m.spec_ple_len = 0;
        } else {
            ssmFreeSpecCapture(m);
        }
    }
    if (!any_ssm_deferred) {
        if (group.deferred_rollback_idx.ctx != null) {
            _ = mlx.mlx_array_free(group.deferred_rollback_idx);
            group.deferred_rollback_idx = .{ .ctx = null };
        }
        group.verify_phase = .none;
        group.verify_len = 0;
        @memset(&group.pending_rollback, -1);
        return;
    }
    if (group.deferred_rollback_idx.ctx != null) _ = mlx.mlx_array_free(group.deferred_rollback_idx);
    group.deferred_rollback_idx = mlx.mlx_array_new_data(&ridx_buf, &[_]c_int{ni}, 1, .int32);
    group.verify_phase = .deferred_ssm;
}

/// Applies every slot's deferred verify rollback across the persistent group in one
/// batched selection per layer (zero GPU ops when every slot full-accepted) and frees
/// the transient verify captures.
pub fn ssmGroupFlushVerifyRollback(s: mlx.mlx_stream, group: *PersistentSsmGroup) !void {
    if (!group.hasPendingVerify()) return;
    const verify_len = group.verify_len;
    const n = group.n;
    const max_partial: i32 = if (verify_len > 1) @intCast(verify_len - 1) else 0;
    var any_rollback = false;
    for (group.pending_rollback[0..n]) |acc| {
        if (acc >= 0 and acc < max_partial) {
            any_rollback = true;
            break;
        }
    }
    if (!any_rollback) {
        for (group.layers) |*m| ssmFreeSpecCapture(m);
        if (group.deferred_rollback_idx.ctx != null) {
            _ = mlx.mlx_array_free(group.deferred_rollback_idx);
            group.deferred_rollback_idx = .{ .ctx = null };
        }
        group.verify_phase = .none;
        group.verify_len = 0;
        @memset(&group.pending_rollback, -1);
        return;
    }
    if (verify_len > 33) return error.SsmVerifyLenTooWide;

    var keep_4d: mlx.mlx_array = .{ .ctx = null };
    defer if (keep_4d.ctx != null) {
        _ = mlx.mlx_array_free(keep_4d);
    };
    var keep_3d: mlx.mlx_array = .{ .ctx = null };
    defer if (keep_3d.ctx != null) {
        _ = mlx.mlx_array_free(keep_3d);
    };
    var idx_5d: mlx.mlx_array = .{ .ctx = null };
    defer if (idx_5d.ctx != null) {
        _ = mlx.mlx_array_free(idx_5d);
    };
    var idx_4d: mlx.mlx_array = .{ .ctx = null };
    defer if (idx_4d.ctx != null) {
        _ = mlx.mlx_array_free(idx_4d);
    };
    const ni: c_int = @intCast(n);
    if (verify_len == 2) {
        var keep_buf: [MAX_BATCH_ROWS]bool = undefined;
        for (0..n) |b| {
            const acc = group.pending_rollback[b];
            keep_buf[b] = acc < 0 or acc >= max_partial;
        }
        keep_4d = mlx.mlx_array_new_data(&keep_buf, &[_]c_int{ ni, 1, 1, 1 }, 4, .bool_);
        keep_3d = mlx.mlx_array_new_data(&keep_buf, &[_]c_int{ ni, 1, 1 }, 3, .bool_);
    } else {
        var idx_buf: [MAX_BATCH_ROWS]i32 = undefined;
        for (0..n) |b| {
            const acc = group.pending_rollback[b];
            idx_buf[b] = if (acc >= 0 and acc < max_partial) acc else max_partial;
        }
        idx_5d = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{ 1, ni, 1, 1, 1 }, 5, .int32);
        idx_4d = mlx.mlx_array_new_data(&idx_buf, &[_]c_int{ 1, ni, 1, 1 }, 4, .int32);
    }

    for (group.layers) |*m| {
        if (m.spec_state_seq.ctx != null and m.ssm_state.ctx != null) {
            const next_ssm = try ssmSelectStateBatch(s, m.ssm_state, m.spec_state_seq, verify_len, keep_4d, idx_5d);
            _ = mlx.mlx_array_free(m.ssm_state);
            m.ssm_state = next_ssm;
            _ = mlx.mlx_array_free(m.spec_state_seq);
            m.spec_state_seq = .{ .ctx = null };
        }
        if (m.spec_conv_input.ctx != null and m.conv_state.ctx != null) {
            const next_conv = try ssmSelectWindowBatch(s, m.conv_state, m.spec_conv_input, verify_len, keep_3d, idx_4d);
            _ = mlx.mlx_array_free(m.conv_state);
            m.conv_state = next_conv;
            _ = mlx.mlx_array_free(m.spec_conv_input);
            m.spec_conv_input = .{ .ctx = null };
        }
        if (m.spec_ple_input.ctx != null and m.aux_state.ctx != null) {
            const next_aux = try ssmSelectWindowBatch(s, m.aux_state, m.spec_ple_input, verify_len, keep_3d, idx_4d);
            _ = mlx.mlx_array_free(m.aux_state);
            m.aux_state = next_aux;
            _ = mlx.mlx_array_free(m.spec_ple_input);
            m.spec_ple_input = .{ .ctx = null };
        }
        ssmFreeSpecCapture(m);
    }
    if (group.deferred_rollback_idx.ctx != null) {
        _ = mlx.mlx_array_free(group.deferred_rollback_idx);
        group.deferred_rollback_idx = .{ .ctx = null };
    }
    group.verify_phase = .none;
    group.verify_len = 0;
    @memset(&group.pending_rollback, -1);
}

/// Slices and stages row `row` back onto its slot as owned arrays, bumping
/// `member_gen` and appending the staged handles to `eval_vec` so callers exporting
/// multiple rows pay one `mlx_eval` instead of one GPU drain per row.
fn ssmExportRowInto(
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    row: usize,
    eval_vec: mlx.mlx_vector_array,
) !usize {
    try ssmGroupFlushVerifyRollback(s, group);
    const entries = group.member_entries[row];
    if (entries.len > 0 and entries[0].group == null) return 0;
    var n_exp: usize = 0;
    for (group.layers, 0..) |*m, l| {
        var e = &entries[l];
        const kind = group.kinds[l];
        if (kind.linear and m.conv_state.ctx != null) {
            const view = try ssmRowView(s, m.conv_state, row);
            defer _ = mlx.mlx_array_free(view);
            const owned = try materializedOwnedCopy(s, view);
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            e.conv_state = owned;
            _ = mlx.mlx_vector_array_append_value(eval_vec, owned);
            n_exp += 1;
            const view_s = try ssmRowView(s, m.ssm_state, row);
            defer _ = mlx.mlx_array_free(view_s);
            const owned_s = try materializedOwnedCopy(s, view_s);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            e.ssm_state = owned_s;
            e.initialized = true;
            _ = mlx.mlx_vector_array_append_value(eval_vec, owned_s);
            n_exp += 1;
        }
        if (kind.ple and m.aux_state.ctx != null) {
            const view = try ssmRowView(s, m.aux_state, row);
            defer _ = mlx.mlx_array_free(view);
            const owned = try materializedOwnedCopy(s, view);
            if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
            e.aux_state = owned;
            _ = mlx.mlx_vector_array_append_value(eval_vec, owned);
            n_exp += 1;
        }
        e.group = null;
    }
    ssmBumpMemberGenEntries(entries);
    return n_exp;
}

/// Hands a row back to its slot as an owned, evaluated array and bumps the
/// slot's `member_gen`, so a later failed repack can never re-adopt it.
fn ssmExportRow(s: mlx.mlx_stream, group: *PersistentSsmGroup, row: usize) !void {
    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    const n_exp = try ssmExportRowInto(s, group, row, eval_vec);
    if (n_exp > 0) _ = mlx.mlx_eval(eval_vec);
}

fn ssmFindOldRow(group: *const PersistentSsmGroup, key: usize, gen: u64) ?usize {
    if (key == 0) return null;
    for (group.keys, 0..) |k, i| {
        if (k == key and group.gens[i] == gen) return i;
    }
    return null;
}

fn ssmMembersFromCtxs(ctxs: []const *ForwardCtx, buf: []SsmGroupMember) ![]SsmGroupMember {
    if (ctxs.len > buf.len) return error.SsmGroupTooWide;
    for (ctxs, 0..) |c, i| {
        const entries = c.ssm_entries.?;
        const gen = if (entries.len > 0) entries[0].member_gen else c.ssm_member_gen;
        buf[i] = .{ .key = @intFromPtr(entries.ptr), .gen = gen, .entries = entries };
    }
    return buf[0..ctxs.len];
}

fn ssmSliceUpdateRow(s: mlx.mlx_stream, parent: *mlx.mlx_array, row: usize, update: mlx.mlx_array) !void {
    const sh = mlx.getShape(parent.*);
    if (sh.len > 8) return error.SsmRankTooHigh;
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    start[0] = @intCast(row);
    stop[0] = @intCast(row + 1);
    for (1..sh.len) |d| stop[d] = sh[d];
    var updated = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(updated);
    try mlx.check(mlx.mlx_slice_update(&updated, parent.*, update, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    _ = mlx.mlx_array_free(parent.*);
    parent.* = updated;
}

/// Repacks one layer field (`conv_state`, `ssm_state`, or `aux_state`) across `members`,
/// coalescing contiguous surviving runs from `old_arr` into single range slices.
fn ssmRepackField(
    s: mlx.mlx_stream,
    old_arr: mlx.mlx_array,
    old_rows: []const ?usize,
    members: []const SsmGroupMember,
    layer: usize,
    comptime field: []const u8,
) !mlx.mlx_array {
    var parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var views: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var n_parts: usize = 0;
    var n_views: usize = 0;
    defer for (views[0..n_views]) |v| {
        _ = mlx.mlx_array_free(v);
    };

    var j: usize = 0;
    while (j < members.len) {
        if (old_rows[j]) |run_start| {
            var run_end = run_start + 1;
            j += 1;
            while (j < members.len) : (j += 1) {
                const next_old = old_rows[j] orelse break;
                if (next_old != run_end) break;
                run_end += 1;
            }
            const view = try ssmRowRangeView(s, old_arr, run_start, run_end);
            views[n_views] = view;
            n_views += 1;
            parts[n_parts] = view;
            n_parts += 1;
        } else {
            parts[n_parts] = @field(members[j].entries[layer], field);
            n_parts += 1;
            j += 1;
        }
    }
    if (n_parts == 1) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, parts[0]));
        return out;
    }
    return ssmConcatAxis0(s, parts[0..n_parts]);
}

/// Builds the next generation for a new membership: survivors keep their rows,
/// joiners are imported, leavers are exported. The old `kinds` is duplicated and
/// the replacement descriptor is allocated before anything old is freed; on a
/// failure every surviving row is exported so no stream reverts to a stale entry.
fn ssmRepackMembers(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    members: []const SsmGroupMember,
    kinds: []const SsmMergeKind,
) !void {
    try ssmGroupFlushVerifyRollback(s, group);
    const n = members.len;
    var old_rows_buf: [MAX_BATCH_ROWS]?usize = undefined;
    for (members, 0..) |mem, j| old_rows_buf[j] = ssmFindOldRow(group, mem.key, mem.gen);
    const old_rows = old_rows_buf[0..n];

    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        var n_exp: usize = 0;
        errdefer if (n_exp > 0) {
            _ = mlx.mlx_eval(eval_vec);
        };
        var i: usize = 0;
        while (i < group.n) : (i += 1) {
            if (group.keys[i] == 0) continue;
            var found = false;
            for (old_rows) |r| {
                if (r == i) {
                    found = true;
                    break;
                }
            }
            if (!found) n_exp += try ssmExportRowInto(s, group, i, eval_vec);
        }
        if (n_exp > 0) _ = mlx.mlx_eval(eval_vec);
    }
    const kinds_local = try alloc.dupe(SsmMergeKind, kinds);
    errdefer alloc.free(kinds_local);
    const new_layers = try alloc.alloc(SSMCacheEntry, kinds_local.len);
    var built: usize = 0;
    errdefer {
        for (new_layers[0..built]) |*m| ssmFreeMergedLayer(m);
        alloc.free(new_layers);
    }
    for (new_layers, 0..) |*m, l| {
        m.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = kinds_local[l].linear };
        errdefer ssmFreeMergedLayer(m);
        if (!kinds_local[l].linear and !kinds_local[l].ple) {
            built = l + 1;
            continue;
        }
        if (kinds_local[l].linear) {
            m.conv_state = try ssmRepackField(s, group.layers[l].conv_state, old_rows, members, l, "conv_state");
            m.ssm_state = try ssmRepackField(s, group.layers[l].ssm_state, old_rows, members, l, "ssm_state");
        }
        if (kinds_local[l].ple) {
            m.aux_state = try ssmRepackField(s, group.layers[l].aux_state, old_rows, members, l, "aux_state");
        }
        built = l + 1;
    }
    const new_keys = try alloc.alloc(usize, n);
    errdefer alloc.free(new_keys);
    const new_gens = try alloc.alloc(u64, n);
    errdefer alloc.free(new_gens);
    const new_entries = try alloc.alloc([]SSMCacheEntry, n);
    errdefer alloc.free(new_entries);
    for (members, 0..) |mem, j| {
        new_keys[j] = mem.key;
        new_gens[j] = mem.gen;
        new_entries[j] = mem.entries;
    }
    const old_n = group.n;
    const old_layers = group.layers;
    const old_keys = group.keys;
    const old_gens = group.gens;
    const old_member_entries = group.member_entries;
    const old_kinds = group.kinds;
    ssmUnbindAll(group);
    group.layers = new_layers;
    group.keys = new_keys;
    group.gens = new_gens;
    group.member_entries = new_entries;
    group.kinds = kinds_local;
    group.n = n;
    group.n_live = n;
    group.live = true;
    for (old_layers) |*m| ssmFreeMergedLayer(m);
    alloc.free(old_layers);
    alloc.free(old_keys);
    alloc.free(old_gens);
    alloc.free(old_member_entries);
    alloc.free(old_kinds);
    for (members, 0..) |mem, row| {
        for (mem.entries, 0..) |*e, l| {
            e.group = group;
            e.group_row = @intCast(row);
            e.group_layer = @intCast(l);
            e.member_gen = mem.gen;
        }
    }
    if (group.pool_cap_held) {
        if (n <= old_n) ssmGroupRaisePoolCap(group) else group.releasePoolCap();
    }
}

/// Tombstones row `r` in O(1) without repacking the remaining members; the next
/// `ssmBindTickState` compacts all drops/releases and joiners in one pass, and
/// dropping the final live member frees the group immediately.
fn ssmTombstoneRow(group: *PersistentSsmGroup, r: usize) void {
    group.keys[r] = 0;
    group.gens[r] = 0;
    group.member_entries[r] = &.{};
    group.n_live -= 1;
    if (group.n_live == 0) group.clear();
}

pub fn ssmGroupDropMember(group: *PersistentSsmGroup, entries: []SSMCacheEntry) !void {
    if (!group.live) return;
    const key = @intFromPtr(entries.ptr);
    var row: ?usize = null;
    for (group.keys, 0..) |k, i| {
        if (k == key) {
            row = i;
            break;
        }
    }
    const r = row orelse return;
    if (group.n_live > 1 and group.verify_phase == .captured) {
        defer {
            ssmUnbindEntries(group, entries);
            ssmTombstoneRow(group, r);
        }
        try ssmGroupFlushVerifyRollback(mlx.gpuStream(), group);
        return;
    }
    group.pending_rollback[r] = -1;
    ssmUnbindEntries(group, entries);
    ssmTombstoneRow(group, r);
}

pub fn ssmGroupReleaseCtx(group: *PersistentSsmGroup, s: mlx.mlx_stream, ctx: *ForwardCtx) !void {
    const entries = ctx.ssm_entries orelse return;
    if (!group.live) return;
    try ssmGroupFlushVerifyRollback(s, group);
    const key = @intFromPtr(entries.ptr);
    var row: ?usize = null;
    for (group.keys, 0..) |k, i| {
        if (k == key) {
            row = i;
            break;
        }
    }
    const r = row orelse return;
    try ssmExportRow(s, group, r);
    if (entries.len > 0) ctx.ssm_member_gen = entries[0].member_gen;
    ssmTombstoneRow(group, r);
}

pub const BindResult = struct {
    merged: []SSMCacheEntry,
    owned: bool,
    reused: bool = false,
    deferred_rollback_idx: mlx.mlx_array = .{ .ctx = null },
    row_map: mlx.mlx_array = .{ .ctx = null },
    state_cap: c_int = 0,
};

/// The tick's bind: a stable membership returns the group's layers with no concat,
/// no slice and no allocation; when a previous verify deferred its GDN state rollback,
/// hands ownership of `deferred_rollback_idx` to the caller so the next GDN kernel
/// reads each row's winning state inline. A changed membership flushes and repacks once.
pub fn ssmBindTickState(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    ctxs: []const *ForwardCtx,
    kinds: []const SsmMergeKind,
    persist: bool,
) !BindResult {
    return ssmBindTickStateWithOpts(alloc, s, group, ctxs, kinds, persist, false);
}

pub fn ssmBindTickStateWithOpts(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    ctxs: []const *ForwardCtx,
    kinds: []const SsmMergeKind,
    persist: bool,
    allow_sparse: bool,
) !BindResult {
    if (persist and group.live and group.kinds.len == kinds.len) {
        var rows_buf: [MAX_BATCH_ROWS]i32 = undefined;
        const m = if (allow_sparse) group.matchRows(ctxs, rows_buf[0..ctxs.len]) else if (group.matches(ctxs)) PersistentSsmGroup.RowMatch.dense else .none;
        if (m != .none) {
            var row_map: mlx.mlx_array = .{ .ctx = null };
            var state_cap: c_int = 0;
            if (m == .sparse) {
                row_map = mlx.mlx_array_new_data(&rows_buf, &[_]c_int{@intCast(ctxs.len)}, 1, .int32);
                state_cap = @intCast(group.n);
            }
            errdefer if (row_map.ctx != null) {
                _ = mlx.mlx_array_free(row_map);
            };
            if (group.hasDeferredSsmRollback()) {
                const rb_idx = group.deferred_rollback_idx;
                group.deferred_rollback_idx = .{ .ctx = null };
                group.verify_phase = .none;
                group.verify_len = 0;
                @memset(&group.pending_rollback, -1);
                return .{ .merged = group.layers, .owned = false, .reused = true, .deferred_rollback_idx = rb_idx, .row_map = row_map, .state_cap = state_cap };
            }
            try ssmGroupFlushVerifyRollback(s, group);
            return .{ .merged = group.layers, .owned = false, .reused = true, .row_map = row_map, .state_cap = state_cap };
        }
    }
    try ssmGroupFlushVerifyRollback(s, group);
    if (!persist) {
        return .{ .merged = try ssmMergeAll(alloc, s, ctxs, kinds), .owned = true };
    }
    if (group.live) {
        var buf: [MAX_BATCH_ROWS]SsmGroupMember = undefined;
        try ssmRepackMembers(alloc, s, group, try ssmMembersFromCtxs(ctxs, &buf), kinds);
        return .{ .merged = group.layers, .owned = false };
    }
    const merged = try ssmMergeAll(alloc, s, ctxs, kinds);
    errdefer {
        for (merged) |*m| ssmFreeMergedLayer(m);
        alloc.free(merged);
    }
    try ssmGroupAdopt(group, alloc, ctxs, kinds, merged);
    return .{ .merged = group.layers, .owned = false };
}

pub fn ssmPatchGroupRow(
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    row: usize,
    layer: usize,
    conv: mlx.mlx_array,
    ssm: mlx.mlx_array,
    aux: mlx.mlx_array,
    fields: SsmPatchFields,
) !void {
    if (!group.live or layer >= group.layers.len) return;
    const m = &group.layers[layer];
    if (fields.conv and conv.ctx != null and m.conv_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.conv_state, row, conv);
    }
    if (fields.ssm and ssm.ctx != null and m.ssm_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.ssm_state, row, ssm);
    }
    if (fields.aux and aux.ctx != null and m.aux_state.ctx != null) {
        try ssmSliceUpdateRow(s, &m.aux_state, row, aux);
    }
}

pub fn ssmMaterializeLive(
    s: mlx.mlx_stream,
    src: *const SSMCacheEntry,
    arr: mlx.mlx_array,
) !mlx.mlx_array {
    if (arr.ctx == null) return mlx.mlx_array_new();
    if (src.group) |g| {
        if (g.live) {
            const view = try ssmRowView(s, arr, src.group_row);
            defer _ = mlx.mlx_array_free(view);
            return materializedOwnedCopy(s, view);
        }
    }
    return materializedOwnedCopy(s, arr);
}

pub fn ssmLiveAux(e: *const SSMCacheEntry) mlx.mlx_array {
    if (e.group) |g| {
        if (g.live and e.group_layer < g.layers.len) {
            const a = g.layers[e.group_layer].aux_state;
            if (a.ctx != null) return a;
        }
    }
    return e.aux_state;
}

pub fn ssmGroupDrop(self: *Transformer, entries: []SSMCacheEntry) void {
    ssmGroupDropMember(&self.ssm_group, entries) catch {};
    if (self.qwen4Trunk()) |qt| ssmGroupDropMember(&qt.ssm_group, entries) catch {};
}

/// Called at the entry of EVERY non-group forward (serial decode, prefill, the
/// MTP solo arms): a member's live row goes back to its own entries before the
/// solo path reads or writes them. A no-op for a slot that is not bound.
pub fn ssmGroupRelease(self: *Transformer, ctx: *ForwardCtx) !void {
    try ssmGroupReleaseCtx(&self.ssm_group, self.s, ctx);
    if (self.qwen4Trunk()) |qt| try ssmGroupReleaseCtx(&qt.ssm_group, qt.s, ctx);
}

// ── tests ──

pub fn ssmBumpMemberGen(ctx: *ForwardCtx) void {
    const g = nextSsmMemberGen();
    ctx.ssm_member_gen = g;
    if (ctx.ssm_entries) |entries| {
        for (entries) |*e| e.member_gen = g;
    }
}

fn ssmTickDummyArr(s: mlx.mlx_stream, v: f32, nd: usize) !mlx.mlx_array {
    const val = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(val);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (nd == 4) {
        const shape = [_]c_int{ 1, 2, 2, 2 };
        try mlx.check(mlx.mlx_full(&out, &shape, 4, val, .float32, s));
    } else {
        const shape = [_]c_int{ 1, 2, 2 };
        try mlx.check(mlx.mlx_full(&out, &shape, 3, val, .float32, s));
    }
    return out;
}

const SsmTickSlot = struct {
    off: usize = 0,
    entries: []SSMCacheEntry,
    ctx: ForwardCtx = undefined,

    fn init(alloc: std.mem.Allocator, s: mlx.mlx_stream, kinds: []const SsmMergeKind, cache: *KVCache, seed: f32) !SsmTickSlot {
        const entries = try alloc.alloc(SSMCacheEntry, kinds.len);
        errdefer alloc.free(entries);
        for (entries, 0..) |*e, l| {
            e.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = kinds[l].linear };
            if (kinds[l].linear) {
                e.conv_state = try ssmTickDummyArr(s, seed + @as(f32, @floatFromInt(l)), 3);
                e.ssm_state = try ssmTickDummyArr(s, seed + 100 + @as(f32, @floatFromInt(l)), 4);
            }
            if (kinds[l].ple) {
                e.aux_state = try ssmTickDummyArr(s, seed + 200 + @as(f32, @floatFromInt(l)), 3);
            }
        }
        const gen = nextSsmMemberGen();
        for (entries) |*e| e.member_gen = gen;
        return .{
            .entries = entries,
            .ctx = .{
                .cache = cache,
                .moe_seq_offset = undefined,
                .ssm_entries = entries,
                .ssm_member_gen = gen,
                .capture_hidden = null,
                .vision_embeddings = null,
            },
        };
    }

    fn bind(self: *SsmTickSlot) void {
        self.ctx.moe_seq_offset = &self.off;
        self.ctx.ssm_entries = self.entries;
    }

    fn deinit(self: *SsmTickSlot, alloc: std.mem.Allocator) void {
        for (self.entries) |*e| {
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
            ssmFreeSpecCapture(e);
        }
        alloc.free(self.entries);
    }
};

test "persistent group: N=4 stable ticks issue zero merge/split ops after the first" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();

    const n_linear: usize = 36;
    const n_layers: usize = n_linear + 1;
    const kinds = try alloc.alloc(SsmMergeKind, n_layers);
    defer alloc.free(kinds);
    for (kinds[0..n_linear]) |*k| k.* = .{ .linear = true, .ple = false };
    kinds[n_linear] = .{ .linear = false, .ple = true };

    var slots: [4]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);

    var ctxs: [4]*ForwardCtx = undefined;
    for (&slots, 0..) |*sl, i| ctxs[i] = &sl.ctx;

    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();

    const ticks: usize = 8;
    var after_first: u64 = 0;
    var first_delta: u64 = 0;
    var t_i: usize = 0;
    while (t_i < ticks) : (t_i += 1) {
        const ops0 = mlx.op_count.load(.monotonic);
        try ssmTickBindXfm(&xfm, &ctxs, kinds);
        const delta = mlx.op_count.load(.monotonic) - ops0;
        if (t_i == 0) {
            first_delta = delta;
        } else {
            after_first += delta;
        }
    }
    try std.testing.expect(first_delta > 0);
    try std.testing.expectEqual(@as(u64, 0), after_first);
}

fn ssmTickBumpArr(s: mlx.mlx_stream, arr: mlx.mlx_array) !mlx.mlx_array {
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, arr, one, s));
    return out;
}

fn ssmTickBumpMerged(s: mlx.mlx_stream, layers: []SSMCacheEntry, kinds: []const SsmMergeKind) !void {
    for (layers, kinds) |*m, kind| {
        if (kind.linear) {
            const c = try ssmTickBumpArr(s, m.conv_state);
            _ = mlx.mlx_array_free(m.conv_state);
            m.conv_state = c;
            const st = try ssmTickBumpArr(s, m.ssm_state);
            _ = mlx.mlx_array_free(m.ssm_state);
            m.ssm_state = st;
        }
        if (kind.ple) {
            const a = try ssmTickBumpArr(s, m.aux_state);
            _ = mlx.mlx_array_free(m.aux_state);
            m.aux_state = a;
        }
    }
}

fn ssmTickBumpSlots(s: mlx.mlx_stream, ctxs: []const *ForwardCtx, kinds: []const SsmMergeKind) !void {
    for (ctxs) |c| {
        for (c.ssm_entries.?, kinds) |*e, kind| {
            if (kind.linear) {
                const cv = try ssmTickBumpArr(s, e.conv_state);
                _ = mlx.mlx_array_free(e.conv_state);
                e.conv_state = cv;
                const st = try ssmTickBumpArr(s, e.ssm_state);
                _ = mlx.mlx_array_free(e.ssm_state);
                e.ssm_state = st;
            }
            if (kind.ple) {
                const a = try ssmTickBumpArr(s, e.aux_state);
                _ = mlx.mlx_array_free(e.aux_state);
                e.aux_state = a;
            }
        }
    }
}

fn ssmTickCompareRow(
    s: mlx.mlx_stream,
    persist_e: *const SSMCacheEntry,
    old_e: *const SSMCacheEntry,
    kind: SsmMergeKind,
) !void {
    if (kind.linear) {
        const pc = try ssmMaterializeLive(s, persist_e, if (persist_e.group) |g| g.layers[persist_e.group_layer].conv_state else persist_e.conv_state);
        defer _ = mlx.mlx_array_free(pc);
        const ps = try ssmMaterializeLive(s, persist_e, if (persist_e.group) |g| g.layers[persist_e.group_layer].ssm_state else persist_e.ssm_state);
        defer _ = mlx.mlx_array_free(ps);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pc, old_e.conv_state, s));
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(ps, old_e.ssm_state, s));
    }
    if (kind.ple) {
        const pa = try ssmMaterializeLive(s, persist_e, ssmLiveAux(persist_e));
        defer _ = mlx.mlx_array_free(pa);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pa, old_e.aux_state, s));
    }
}

fn ssmTickKinds(alloc: std.mem.Allocator, n_linear: usize) ![]SsmMergeKind {
    const kinds = try alloc.alloc(SsmMergeKind, n_linear + 1);
    for (kinds[0..n_linear]) |*k| k.* = .{ .linear = true, .ple = false };
    kinds[n_linear] = .{ .linear = true, .ple = true };
    return kinds;
}

test "persistent group: join leave cancel capture snapshot rollback restore match the old path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 2);
    defer alloc.free(kinds);

    var p_slots: [3]SsmTickSlot = undefined;
    var o_slots: [3]SsmTickSlot = undefined;
    for (0..3) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);

    var p_ctxs2 = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs2 = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_group: PersistentSsmGroup = .{ .allocator = alloc };
    defer p_group.deinit();
    var o_group: PersistentSsmGroup = .{ .allocator = alloc };
    defer o_group.deinit();

    var t_i: usize = 0;
    while (t_i < 3) : (t_i += 1) {
        try ssmTickBind(alloc, s, &p_group, &p_ctxs2, kinds, true);
        try ssmTickBumpMerged(s, p_group.layers, kinds);
        try ssmTickBind(alloc, s, &o_group, &o_ctxs2, kinds, false);
        try ssmTickBumpSlots(s, &o_ctxs2, kinds);
    }
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
    }

    var p_ctxs3 = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx, &p_slots[2].ctx };
    var o_ctxs3 = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx, &o_slots[2].ctx };
    try ssmTickBind(alloc, s, &p_group, &p_ctxs3, kinds, true);
    try ssmTickBumpMerged(s, p_group.layers, kinds);
    try ssmTickBind(alloc, s, &o_group, &o_ctxs3, kinds, false);
    try ssmTickBumpSlots(s, &o_ctxs3, kinds);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[2].entries[l], &o_slots[2].entries[l], kind);
    }

    var cp = try captureSsmCheckpoint(alloc, p_slots[1].entries, 4, s);
    defer cp.deinit(alloc);
    try ssmTickBumpMerged(s, p_group.layers, kinds);
    var cp_old = try captureSsmCheckpoint(alloc, o_slots[1].entries, 4, s);
    defer cp_old.deinit(alloc);
    try ssmTickBumpSlots(s, &o_ctxs3, kinds);
    for (cp.layers, cp_old.layers, kinds) |*pl, *ol, kind| {
        if (kind.linear) {
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pl.conv_state, ol.conv_state, s));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pl.ssm_state, ol.ssm_state, s));
        }
        if (kind.ple) {
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(pl.aux_state, ol.aux_state, s));
        }
    }

    var p_leave = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[2].ctx };
    var o_leave = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[2].ctx };
    try ssmTickBind(alloc, s, &p_group, &p_leave, kinds, true);
    try ssmTickBumpMerged(s, p_group.layers, kinds);
    try ssmTickBind(alloc, s, &o_group, &o_leave, kinds, false);
    try ssmTickBumpSlots(s, &o_leave, kinds);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[2].entries[l], &o_slots[2].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
    }

    var snap = ssmSnapshot(&p_slots[1].entries[0]);
    defer ssmSnapshotDeinit(&snap);
    var snap_old = ssmSnapshot(&o_slots[1].entries[0]);
    defer ssmSnapshotDeinit(&snap_old);
    if (kinds[0].linear) {
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(snap.conv_state, snap_old.conv_state, s));
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(snap.ssm_state, snap_old.ssm_state, s));
    }

    try restoreSsmCheckpoint(p_slots[2].entries, &cp);
    try restoreSsmCheckpoint(o_slots[2].entries, &cp_old);
    try ssmTickBind(alloc, s, &p_group, &p_leave, kinds, true);
    try ssmTickBind(alloc, s, &o_group, &o_leave, kinds, false);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[2].entries[l], &o_slots[2].entries[l], kind);
    }

    {
        const state_len: c_int = 2;
        const verify_len: c_int = 3;
        const width: c_int = 2;
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const n: f64 = @floatFromInt((state_len + verify_len) * width);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
        const shape = [_]c_int{ 1, state_len + verify_len, width };
        for ([_]*SSMCacheEntry{ &p_slots[0].entries[0], &o_slots[0].entries[0] }) |e| {
            if (e.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(e.spec_conv_input);
            e.spec_conv_input = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&e.spec_conv_input, flat, &shape, 3, s));
        }
        try ssmRollbackFromCapture(&p_slots[0].entries[0], 1, @intCast(verify_len), s);
        try ssmRollbackFromCapture(&o_slots[0].entries[0], 1, @intCast(verify_len), s);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(p_slots[0].entries[0].conv_state, o_slots[0].entries[0].conv_state, s));
    }
}

test "persistent group: a member released from a full 16-row group owns a single-row state" {
    // The bar: after `ssmGroupReleaseCtx` the leaving slot's conv/ssm state has batch 1 and
    // equals its row of the merged group, so its own verify never sees the [N, ...] arrays.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 2);
    defer alloc.free(kinds);
    const n = 16;
    var slots: [n]SsmTickSlot = undefined;
    var ctxs: [n]*ForwardCtx = undefined;
    for (0..n) |i| {
        slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        slots[i].bind();
        ctxs[i] = &slots[i].ctx;
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var group: PersistentSsmGroup = .{ .allocator = alloc };
    defer group.deinit();
    try ssmTickBind(alloc, s, &group, &ctxs, kinds, true);
    try ssmTickBumpMerged(s, group.layers, kinds);
    try ssmTickBind(alloc, s, &group, &ctxs, kinds, true);
    try ssmTickBumpMerged(s, group.layers, kinds);
    // Row 5 leaves for a serial round of its own, the way the scheduler releases a speculating slot.
    const leaver = 5;
    const expect_conv = try ssmRowView(s, group.layers[0].conv_state, leaver);
    defer _ = mlx.mlx_array_free(expect_conv);
    const expect_ssm = try ssmRowView(s, group.layers[0].ssm_state, leaver);
    defer _ = mlx.mlx_array_free(expect_ssm);
    try ssmGroupReleaseCtx(&group, s, ctxs[leaver]);
    const e = &slots[leaver].entries[0];
    try std.testing.expectEqual(@as(c_int, 1), mlx.getShape(e.conv_state)[0]);
    try std.testing.expectEqual(@as(c_int, 1), mlx.getShape(e.ssm_state)[0]);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(e.conv_state, expect_conv, s));
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(e.ssm_state, expect_ssm, s));
    try std.testing.expectEqual(@as(usize, n - 1), group.n_live);
}

test "persistent group: merge/split op counts at N=2/4/8 after the first tick are zero" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 36);
    defer alloc.free(kinds);
    const ns = [_]usize{ 2, 4, 8 };
    for (ns) |n| {
        const slots = try alloc.alloc(SsmTickSlot, n);
        defer {
            for (slots) |*sl| sl.deinit(alloc);
            alloc.free(slots);
        }
        for (slots, 0..) |*sl, i| {
            sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
            sl.bind();
        }
        const ctxs = try alloc.alloc(*ForwardCtx, n);
        defer alloc.free(ctxs);
        for (slots, 0..) |*sl, i| ctxs[i] = &sl.ctx;
        var xfm = ssmTickStubXfm(alloc, s, true);
        defer xfm.ssm_group.deinit();
        var after: u64 = 0;
        var first: u64 = 0;
        var t_i: usize = 0;
        while (t_i < 8) : (t_i += 1) {
            const ops0 = mlx.op_count.load(.monotonic);
            try ssmTickBindXfm(&xfm, ctxs, kinds);
            const delta = mlx.op_count.load(.monotonic) - ops0;
            if (t_i == 0) first = delta else after += delta;
        }
        try std.testing.expect(first > 0);
        try std.testing.expectEqual(@as(u64, 0), after);
    }
}

test "persistent group: drop a member does not free kinds the adopt still reads" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var slots: [2]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    xfm.rht = null;
    xfm.s = s;
    xfm.allocator = alloc;
    xfm.ssm_group = .{ .allocator = alloc };
    defer xfm.ssm_group.deinit();
    try ssmTickBind(alloc, s, &xfm.ssm_group, &ctxs, kinds, true);
    xfm.ssmGroupDrop(slots[0].entries);
    try std.testing.expect(xfm.ssm_group.live);
    try std.testing.expectEqual(@as(usize, 1), xfm.ssm_group.n_live);
    try std.testing.expect(xfm.ssm_group.kinds.len == kinds.len);
    try std.testing.expect(xfm.ssm_group.kinds[0].linear);
    try std.testing.expect(xfm.ssm_group.kinds[1].ple);
}

fn ssmTickStubXfm(alloc: std.mem.Allocator, s: mlx.mlx_stream, persist: bool) Transformer {
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    xfm.rht = null;
    xfm.s = s;
    xfm.allocator = alloc;
    xfm.persistent_group_state_override = persist;
    xfm.ssm_group = .{ .allocator = alloc };
    return xfm;
}

fn ssmTickBindXfm(xfm: *Transformer, ctxs: []const *ForwardCtx, kinds: []const SsmMergeKind) !void {
    try xfm.ssmBindBatched(ctxs, kinds);
}

fn ssmTickBind(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    group: *PersistentSsmGroup,
    ctxs: []const *ForwardCtx,
    kinds: []const SsmMergeKind,
    persist: bool,
) !void {
    const bind = try ssmBindTickState(alloc, s, group, ctxs, kinds, persist);
    if (bind.owned) {
        defer {
            for (bind.merged) |*m| ssmFreeMergedLayer(m);
            alloc.free(bind.merged);
        }
        try ssmSplitAll(s, bind.merged, ctxs, kinds);
    }
}

test "persistent group: a solo tick after N=2 batched ticks matches the old path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    var t_i: usize = 0;
    while (t_i < 2) : (t_i += 1) {
        try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
        try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
        try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
        try ssmTickBumpSlots(s, &o_ctxs, kinds);
    }
    try p_xfm.ssmGroupRelease(&p_slots[0].ctx);
    try ssmTickBumpSlots(s, p_ctxs[0..1], kinds);
    try ssmTickBumpSlots(s, o_ctxs[0..1], kinds);
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
    }
}

test "persistent group: PLE-only rollback patches the group window" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    var kinds = [_]SsmMergeKind{.{ .linear = false, .ple = true }};
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, &kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, &kinds);
    const state_len: c_int = 2;
    const verify_len: c_int = 3;
    const width: c_int = 2;
    const n: f64 = @floatFromInt((state_len + verify_len) * width);
    const shape = [_]c_int{ 1, state_len + verify_len, width };
    for ([_]*SSMCacheEntry{ &p_slots[0].entries[0], &o_slots[0].entries[0] }) |e| {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
        e.spec_ple_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&e.spec_ple_input, flat, &shape, 3, s));
        e.spec_ple_len = @intCast(state_len + verify_len);
    }
    try ssmRollbackFromCapture(&p_slots[0].entries[0], 1, @intCast(verify_len), s);
    try ssmRollbackFromCapture(&o_slots[0].entries[0], 1, @intCast(verify_len), s);
    try ssmTickCompareRow(s, &p_slots[0].entries[0], &o_slots[0].entries[0], kinds[0]);
}

test "persistent group: single-capture rollback does not write a stale sibling" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    var kinds = [_]SsmMergeKind{.{ .linear = true, .ple = false }};
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, &kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, &kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, &kinds);
    try ssmTickBumpSlots(s, &o_ctxs, &kinds);
    const t_len: c_int = 3;
    const km1: c_int = 2;
    const width: c_int = 2;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const n: f64 = @floatFromInt((km1 + t_len) * width);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ 1, km1 + t_len, width };
    for ([_]*SSMCacheEntry{ &p_slots[0].entries[0], &o_slots[0].entries[0] }) |e| {
        e.spec_conv_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&e.spec_conv_input, flat, &shape, 3, s));
    }
    const ssm_before = try ssmMaterializeLive(s, &p_slots[0].entries[0], p_xfm.ssm_group.layers[0].ssm_state);
    defer _ = mlx.mlx_array_free(ssm_before);
    try ssmRollbackFromCapture(&p_slots[0].entries[0], 1, @intCast(t_len), s);
    try ssmRollbackFromCapture(&o_slots[0].entries[0], 1, @intCast(t_len), s);
    const ssm_after = try ssmMaterializeLive(s, &p_slots[0].entries[0], p_xfm.ssm_group.layers[0].ssm_state);
    defer _ = mlx.mlx_array_free(ssm_after);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(ssm_after, o_slots[0].entries[0].ssm_state, s));
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(ssm_after, ssm_before, s));
}

test "persistent group: snapshot is an owned row and survives departure" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    try ssmTickBumpSlots(s, &o_ctxs, kinds);
    var snap = ssmSnapshot(&p_slots[0].entries[0]);
    defer ssmSnapshotDeinit(&snap);
    var snap_old = ssmSnapshot(&o_slots[0].entries[0]);
    defer ssmSnapshotDeinit(&snap_old);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(snap.conv_state, snap_old.conv_state, s));
    const row_n = mlx.mlx_array_size(snap.conv_state);
    const merged_n = mlx.mlx_array_size(p_xfm.ssm_group.layers[0].conv_state);
    try std.testing.expect(row_n * 2 == merged_n);
    var p_leave = [_]*ForwardCtx{&p_slots[1].ctx};
    try ssmTickBindXfm(&p_xfm, &p_leave, kinds);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(snap.conv_state, snap_old.conv_state, s));
}

test "persistent group: allocator failure before a replacement descriptor keeps the old group" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var slots: [3]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var ctxs2 = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();
    try ssmTickBindXfm(&xfm, &ctxs2, kinds);
    try std.testing.expectEqual(@as(usize, 2), xfm.ssm_group.n);
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    var ctxs3 = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx, &slots[2].ctx };
    var buf: [MAX_BATCH_ROWS]SsmGroupMember = undefined;
    const failed = ssmRepackMembers(failing.allocator(), s, &xfm.ssm_group, try ssmMembersFromCtxs(&ctxs3, &buf), kinds);
    try std.testing.expect(failed == error.OutOfMemory);
    try std.testing.expect(xfm.ssm_group.live);
    try std.testing.expectEqual(@as(usize, 2), xfm.ssm_group.n);
}

test "persistent group: cancel keeps the row until the next membership freeze" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    try ssmTickBumpSlots(s, &o_ctxs, kinds);
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    try ssmTickBumpSlots(s, &o_ctxs, kinds);
    try std.testing.expectEqual(@as(usize, 2), p_xfm.ssm_group.n);
    var p_left = [_]*ForwardCtx{&p_slots[0].ctx};
    var o_left = [_]*ForwardCtx{&o_slots[0].ctx};
    try ssmTickBindXfm(&p_xfm, &p_left, kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
    try ssmTickBindXfm(&o_xfm, &o_left, kinds);
    try ssmTickBumpSlots(s, &o_left, kinds);
    try ssmTickCompareRow(s, &p_slots[0].entries[0], &o_slots[0].entries[0], kinds[0]);
    try ssmTickCompareRow(s, &p_slots[1].entries[0], &o_slots[1].entries[0], kinds[0]);
}

test "persistent group: unload then slot-address reuse does not match the dead group" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var slots: [2]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    var xfm = ssmTickStubXfm(alloc, s, true);
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    xfm.ssm_group.deinit();
    xfm.ssm_group = .{ .allocator = alloc };
    defer xfm.ssm_group.deinit();
    ssmBumpMemberGen(&slots[0].ctx);
    ssmBumpMemberGen(&slots[1].ctx);
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    try std.testing.expect(xfm.ssm_group.live);
    try std.testing.expectEqual(@as(usize, 2), xfm.ssm_group.n);
    try std.testing.expect(xfm.ssm_group.matches(&ctxs));
}

fn ssmTickResetLikePrefixCache(entries: []SSMCacheEntry, s: mlx.mlx_stream, seed: f32, kinds: []const SsmMergeKind) !void {
    for (entries, kinds) |*e, kind| {
        if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
        if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
        e.conv_state = .{ .ctx = null };
        e.ssm_state = .{ .ctx = null };
        e.aux_state = .{ .ctx = null };
        e.initialized = kind.linear;
        ssmFreeQsaState(e);
        e.ple_prev_valid = false;
        if (kind.linear) {
            e.conv_state = try ssmTickDummyArr(s, seed, 3);
            e.ssm_state = try ssmTickDummyArr(s, seed + 1, 4);
        }
        if (kind.ple) {
            e.aux_state = try ssmTickDummyArr(s, seed + 2, 3);
        }
    }
    ssmDetachFromGroup(entries);
}

test "persistent group: resetSsmEntries departure is not resurrected from the merged buffer" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    try ssmTickBumpSlots(s, &o_ctxs, kinds);
    try ssmTickResetLikePrefixCache(p_slots[0].entries, s, 99.0, kinds);
    try ssmTickResetLikePrefixCache(o_slots[0].entries, s, 99.0, kinds);
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
    }
}

test "persistent group: export then a failed repack invalidates matches" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var slots: [2]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    try ssmExportRow(s, &xfm.ssm_group, 0);
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    var buf: [MAX_BATCH_ROWS]SsmGroupMember = undefined;
    _ = ssmRepackMembers(failing.allocator(), s, &xfm.ssm_group, try ssmMembersFromCtxs(&ctxs, &buf), kinds) catch {};
    try std.testing.expect(!xfm.ssm_group.matches(&ctxs));
}

test "persistent group: tombstone drop preserves survivor rows even when later repack fails" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var slots: [2]SsmTickSlot = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var ctxs = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx };
    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    try ssmTickBumpMerged(s, xfm.ssm_group.layers, kinds);
    const want = try ssmMaterializeLive(s, &slots[1].entries[0], xfm.ssm_group.layers[0].conv_state);
    defer _ = mlx.mlx_array_free(want);
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const drop_alloc = xfm.ssm_group.allocator;
    xfm.ssm_group.allocator = failing.allocator();
    xfm.ssmGroupDrop(slots[0].entries);
    xfm.ssm_group.allocator = drop_alloc;
    const survivor = try ssmMaterializeLive(s, &slots[1].entries[0], xfm.ssm_group.layers[0].conv_state);
    defer _ = mlx.mlx_array_free(survivor);
    try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(survivor, want, s));
}

test "persistent group: a full-width group repacks when a member leaves" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 0);
    defer alloc.free(kinds);
    var slots: [MAX_BATCH_ROWS]SsmTickSlot = undefined;
    var ctxs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
    for (&slots, 0..) |*sl, i| {
        sl.* = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        sl.bind();
        ctxs[i] = &sl.ctx;
    }
    defer for (&slots) |*sl| sl.deinit(alloc);
    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    try ssmTickBindXfm(&xfm, ctxs[1..], kinds);
    try std.testing.expect(xfm.ssm_group.matches(ctxs[1..]));
}

test "persistent group: forwardWith releases a bound member between batched ticks" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    var t_i: usize = 0;
    while (t_i < 2) : (t_i += 1) {
        try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
        try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, kinds);
        try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
        try ssmTickBumpSlots(s, &o_ctxs, kinds);
    }
    p_xfm.plugin = null;
    p_xfm.moe_layers = null;
    p_xfm.emb_w = .{ .ctx = null };
    p_xfm.config = std.mem.zeroes(ModelConfig);
    const tok_shape = [_]c_int{ 1, 1 };
    var tok_id: i32 = 1;
    const tok = mlx.mlx_array_new_data(&tok_id, &tok_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(tok);
    try std.testing.expectError(error.PluginDeclinedNoLegacy, p_xfm.forwardWith(&p_slots[0].ctx, tok));
    try std.testing.expect(p_slots[0].entries[0].group == null);
    try ssmTickBumpSlots(s, p_ctxs[0..1], kinds);
    try ssmTickBumpSlots(s, o_ctxs[0..1], kinds);
    try ssmTickBindXfm(&p_xfm, &p_ctxs, kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, kinds);
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
    }
}

test "persistent group: a row remap between bind and rollback matches the old path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    var kinds = [_]SsmMergeKind{.{ .linear = true, .ple = false }};
    var p_slots: [2]SsmTickSlot = undefined;
    var o_slots: [2]SsmTickSlot = undefined;
    for (0..2) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        o_slots[i] = try SsmTickSlot.init(alloc, s, &kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);
    var p_ctxs = [_]*ForwardCtx{ &p_slots[0].ctx, &p_slots[1].ctx };
    var o_ctxs = [_]*ForwardCtx{ &o_slots[0].ctx, &o_slots[1].ctx };
    var p_xfm = ssmTickStubXfm(alloc, s, true);
    defer p_xfm.ssm_group.deinit();
    var o_xfm = ssmTickStubXfm(alloc, s, false);
    defer o_xfm.ssm_group.deinit();
    try ssmTickBindXfm(&p_xfm, &p_ctxs, &kinds);
    try ssmTickBumpMerged(s, p_xfm.ssm_group.layers, &kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, &kinds);
    try ssmTickBumpSlots(s, &o_ctxs, &kinds);
    p_ctxs = [_]*ForwardCtx{ &p_slots[1].ctx, &p_slots[0].ctx };
    o_ctxs = [_]*ForwardCtx{ &o_slots[1].ctx, &o_slots[0].ctx };
    try ssmTickBindXfm(&p_xfm, &p_ctxs, &kinds);
    try ssmTickBindXfm(&o_xfm, &o_ctxs, &kinds);
    const t_len: c_int = 3;
    const km1: c_int = 2;
    const width: c_int = 2;
    const n: f64 = @floatFromInt((km1 + t_len) * width);
    const shape = [_]c_int{ 1, km1 + t_len, width };
    for ([_]*SSMCacheEntry{ &p_slots[0].entries[0], &o_slots[0].entries[0] }) |e| {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
        e.spec_conv_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&e.spec_conv_input, flat, &shape, 3, s));
    }
    try ssmRollbackFromCapture(&p_slots[0].entries[0], 1, @intCast(t_len), s);
    try ssmRollbackFromCapture(&o_slots[0].entries[0], 1, @intCast(t_len), s);
    try ssmTickCompareRow(s, &p_slots[0].entries[0], &o_slots[0].entries[0], kinds[0]);
    try ssmTickCompareRow(s, &p_slots[1].entries[0], &o_slots[1].entries[0], kinds[0]);
}

test "persistent group: batch drops tombstone in O(1) with zero ops until next bind and free on final drop" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 4);
    defer alloc.free(kinds);

    var slots: [8]SsmTickSlot = undefined;
    var ctxs: [8]*ForwardCtx = undefined;
    for (0..8) |i| {
        slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        slots[i].bind();
        ctxs[i] = &slots[i].ctx;
    }
    defer for (&slots) |*sl| sl.deinit(alloc);

    var xfm = ssmTickStubXfm(alloc, s, true);
    defer xfm.ssm_group.deinit();
    try ssmTickBindXfm(&xfm, &ctxs, kinds);
    try ssmTickBumpMerged(s, xfm.ssm_group.layers, kinds);

    // Snapshot surviving rows 2..6 before dropping 0, 1, 6, 7.
    var want: [4]mlx.mlx_array = undefined;
    for (0..4) |j| {
        want[j] = try ssmMaterializeLive(s, &slots[j + 2].entries[0], xfm.ssm_group.layers[0].conv_state);
    }
    defer for (want) |w| {
        _ = mlx.mlx_array_free(w);
    };

    const ops0 = mlx.op_count.load(.monotonic);
    xfm.ssmGroupDrop(slots[0].entries);
    xfm.ssmGroupDrop(slots[1].entries);
    xfm.ssmGroupDrop(slots[6].entries);
    xfm.ssmGroupDrop(slots[7].entries);
    try std.testing.expectEqual(@as(u64, 0), mlx.op_count.load(.monotonic) - ops0);
    try std.testing.expectEqual(@as(usize, 4), xfm.ssm_group.n_live);

    // Next bind compacts contiguous survivors [2..6) in one slice without losing values.
    try ssmTickBindXfm(&xfm, ctxs[2..6], kinds);
    try std.testing.expectEqual(@as(usize, 4), xfm.ssm_group.n);
    try std.testing.expectEqual(@as(usize, 4), xfm.ssm_group.n_live);
    for (0..4) |j| {
        const got = try ssmMaterializeLive(s, &slots[j + 2].entries[0], xfm.ssm_group.layers[0].conv_state);
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want[j], s));
    }

    // Dropping the remaining members clears the group immediately on the last drop.
    for (2..6) |i| xfm.ssmGroupDrop(slots[i].entries);
    try std.testing.expect(!xfm.ssm_group.live);
    try std.testing.expectEqual(@as(usize, 0), xfm.ssm_group.n_live);
}

fn ssmVerifySeedBatch(
    group: *PersistentSsmGroup,
    verify_len: u32,
    round: u32,
) !void {
    const n: c_int = @intCast(group.n);
    const t: c_int = @intCast(verify_len);
    const k_steps: c_int = t - 1;
    const base_r: f32 = @floatFromInt(round * 1000);
    for (group.layers, group.kinds, 0..) |*m, kind, l| {
        const layer_f: f32 = @floatFromInt(l * 100);
        if (kind.linear) {
            const km1: c_int = 2;
            const c_dim: c_int = 2;
            // ssm_state [N, 2, 2, 2]: final state encodes (round, layer, row, step=T-1).
            var final_buf: [MAX_BATCH_ROWS * 8]f32 = undefined;
            var seq_buf: [4 * MAX_BATCH_ROWS * 8]f32 = undefined;
            var ci_buf: [MAX_BATCH_ROWS * 6 * 2]f32 = undefined;
            var cv_buf: [MAX_BATCH_ROWS * 2 * 2]f32 = undefined;
            for (0..group.n) |b| {
                const bf: f32 = @floatFromInt(b + 1);
                for (0..8) |e| final_buf[b * 8 + e] = base_r + layer_f + bf * 10.0 + @as(f32, @floatFromInt(t - 1)) + @as(f32, @floatFromInt(e)) * 0.01;
                for (0..@intCast(k_steps)) |step| {
                    for (0..8) |e| seq_buf[(step * group.n + b) * 8 + e] = base_r + layer_f + bf * 10.0 + @as(f32, @floatFromInt(step)) + @as(f32, @floatFromInt(e)) * 0.01;
                }
                for (0..@intCast(km1 + t)) |pos| {
                    for (0..@intCast(c_dim)) |ch| {
                        ci_buf[(b * @as(usize, @intCast(km1 + t)) + pos) * 2 + ch] = base_r + layer_f + bf * 10.0 + @as(f32, @floatFromInt(pos)) + @as(f32, @floatFromInt(ch)) * 0.1;
                    }
                }
                for (0..@intCast(km1)) |j| {
                    for (0..@intCast(c_dim)) |ch| {
                        cv_buf[(b * 2 + j) * 2 + ch] = ci_buf[(b * @as(usize, @intCast(km1 + t)) + @as(usize, @intCast(t)) + j) * 2 + ch];
                    }
                }
            }
            _ = mlx.mlx_array_free(m.ssm_state);
            m.ssm_state = mlx.mlx_array_new_data(&final_buf, &.{ n, 2, 2, 2 }, 4, .float32);
            if (m.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(m.spec_state_seq);
            m.spec_state_seq = mlx.mlx_array_new_data(&seq_buf, &.{ k_steps, n, 2, 2, 2 }, 5, .float32);
            _ = mlx.mlx_array_free(m.conv_state);
            m.conv_state = mlx.mlx_array_new_data(&cv_buf, &.{ n, km1, c_dim }, 3, .float32);
            if (m.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(m.spec_conv_input);
            m.spec_conv_input = mlx.mlx_array_new_data(&ci_buf, &.{ n, km1 + t, c_dim }, 3, .float32);
        }
        if (kind.ple) {
            const st_len: c_int = 2;
            const w_dim: c_int = 2;
            var pi_buf: [MAX_BATCH_ROWS * 6 * 2]f32 = undefined;
            var aux_buf: [MAX_BATCH_ROWS * 2 * 2]f32 = undefined;
            for (0..group.n) |b| {
                const bf: f32 = @floatFromInt(b + 1);
                for (0..@intCast(st_len + t)) |pos| {
                    for (0..@intCast(w_dim)) |ch| {
                        pi_buf[(b * @as(usize, @intCast(st_len + t)) + pos) * 2 + ch] = base_r + layer_f + 50.0 + bf * 10.0 + @as(f32, @floatFromInt(pos)) + @as(f32, @floatFromInt(ch)) * 0.1;
                    }
                }
                for (0..@intCast(st_len)) |j| {
                    for (0..@intCast(w_dim)) |ch| {
                        aux_buf[(b * 2 + j) * 2 + ch] = pi_buf[(b * @as(usize, @intCast(st_len + t)) + @as(usize, @intCast(t)) + j) * 2 + ch];
                    }
                }
            }
            if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
            m.aux_state = mlx.mlx_array_new_data(&aux_buf, &.{ n, st_len, w_dim }, 3, .float32);
            if (m.spec_ple_input.ctx != null) _ = mlx.mlx_array_free(m.spec_ple_input);
            m.spec_ple_input = mlx.mlx_array_new_data(&pi_buf, &.{ n, st_len + t, w_dim }, 3, .float32);
        }
    }
    group.verify_phase = .captured;
    group.verify_len = verify_len;
    @memset(group.pending_rollback[0..group.n], -1);
}

test "persistent group verify rollback: zero merge ops across rounds and zero GPU ops on all-full-accept" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 3);
    defer alloc.free(kinds);

    var slots: [8]SsmTickSlot = undefined;
    var ctxs: [8]*ForwardCtx = undefined;
    for (0..8) |i| {
        slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        slots[i].bind();
        ctxs[i] = &slots[i].ctx;
    }
    defer for (&slots) |*sl| sl.deinit(alloc);

    var group: PersistentSsmGroup = .{ .allocator = alloc };
    defer group.deinit();

    // First bind adopts the group.
    _ = try ssmBindTickState(alloc, s, &group, &ctxs, kinds, true);
    // Consecutive all-full-accept verify rounds issue zero merge/split and zero rollback GPU ops.
    for (0..4) |round| {
        try ssmVerifySeedBatch(&group, 2, @intCast(round));
        try std.testing.expect(group.hasPendingVerify());
        const ops0 = mlx.op_count.load(.monotonic);
        try ssmGroupFlushVerifyRollback(s, &group);
        const bind = try ssmBindTickState(alloc, s, &group, &ctxs, kinds, true);
        try std.testing.expectEqual(@as(u64, 0), mlx.op_count.load(.monotonic) - ops0);
        try std.testing.expect(!bind.owned);
        try std.testing.expect(!group.hasPendingVerify());
        for (group.layers) |*m| {
            try std.testing.expect(m.spec_state_seq.ctx == null);
            try std.testing.expect(m.spec_conv_input.ctx == null);
            try std.testing.expect(m.spec_ple_input.ctx == null);
        }
    }
}

test "persistent group verify rollback: mixed accept/reject exact parity at S=2 and S=4 (N=8,32)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 2);
    defer alloc.free(kinds);

    for ([_]usize{ 8, 32 }) |N| {
        for ([_]u32{ 2, 4 }) |verify_len| {
            const p_slots = try alloc.alloc(SsmTickSlot, N);
            const o_slots = try alloc.alloc(SsmTickSlot, N);
            defer {
                for (p_slots) |*sl| sl.deinit(alloc);
                for (o_slots) |*sl| sl.deinit(alloc);
                alloc.free(p_slots);
                alloc.free(o_slots);
            }
            const p_ctxs = try alloc.alloc(*ForwardCtx, N);
            const o_ctxs = try alloc.alloc(*ForwardCtx, N);
            defer alloc.free(p_ctxs);
            defer alloc.free(o_ctxs);
            for (0..N) |i| {
                p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
                p_slots[i].bind();
                p_ctxs[i] = &p_slots[i].ctx;
                o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
                o_slots[i].bind();
                o_ctxs[i] = &o_slots[i].ctx;
            }

            var group: PersistentSsmGroup = .{ .allocator = alloc };
            defer group.deinit();
            _ = try ssmBindTickState(alloc, s, &group, p_ctxs, kinds, true);
            try ssmVerifySeedBatch(&group, verify_len, 1);

            // Mirror the exact same verify captures onto ungrouped reference slots via ssmSplitAll.
            try ssmSplitAll(s, group.layers, o_ctxs, kinds);
            const ple_l = kinds.len - 1;
            for (0..N) |b| {
                for ([_]*SSMCacheEntry{ &p_slots[b].entries[ple_l], &o_slots[b].entries[ple_l] }) |e| {
                    e.spec_ple_len = 2 + verify_len;
                    for (0..2 + verify_len) |k| e.spec_ple_tokens[k] = @intCast((b + 1) * 100 + k);
                }
                const acc: u32 = @intCast(b % verify_len);
                if (acc + 1 < verify_len) {
                    for (p_slots[b].entries) |*e| try ssmRollbackFromCapture(e, acc, verify_len, s);
                    for (o_slots[b].entries) |*e| try ssmRollbackFromCapture(e, acc, verify_len, s);
                }
            }
            try ssmGroupFlushVerifyRollback(s, &group);
            try std.testing.expect(!group.hasPendingVerify());

            for (0..N) |b| {
                try std.testing.expectEqualSlices(u32, &o_slots[b].entries[ple_l].ple_prev, &p_slots[b].entries[ple_l].ple_prev);
                for (kinds, 0..) |kind, l| {
                    try ssmTickCompareRow(s, &p_slots[b].entries[l], &o_slots[b].entries[l], kind);
                }
            }
        }
    }
}

test "persistent group verify rollback: defensive flush runs before ssmExportRow and ssmGroupDropMember" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);

    var p_slots: [4]SsmTickSlot = undefined;
    var o_slots: [4]SsmTickSlot = undefined;
    var p_ctxs: [4]*ForwardCtx = undefined;
    var o_ctxs: [4]*ForwardCtx = undefined;
    for (0..4) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        p_ctxs[i] = &p_slots[i].ctx;
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
        o_ctxs[i] = &o_slots[i].ctx;
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);

    var group: PersistentSsmGroup = .{ .allocator = alloc };
    defer group.deinit();
    _ = try ssmBindTickState(alloc, s, &group, &p_ctxs, kinds, true);
    try ssmVerifySeedBatch(&group, 2, 1);
    try ssmSplitAll(s, group.layers, &o_ctxs, kinds);
    const ple_l = kinds.len - 1;
    for (0..4) |b| {
        for ([_]*SSMCacheEntry{ &p_slots[b].entries[ple_l], &o_slots[b].entries[ple_l] }) |e| {
            e.spec_ple_len = 4;
            for (0..4) |k| e.spec_ple_tokens[k] = @intCast((b + 1) * 100 + k);
        }
    }

    // Roll back rows 0 and 2, leave rows 1 and 3 at full accept, do NOT call flush manually.
    for ([_]usize{ 0, 2 }) |b| {
        for (p_slots[b].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
        for (o_slots[b].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
    }
    try std.testing.expect(group.hasPendingVerify());

    // Exporting row 0 must flush pending rollbacks first so exported state matches rolled-back state.
    try ssmGroupReleaseCtx(&group, s, &p_slots[0].ctx);
    try std.testing.expect(!group.hasPendingVerify());
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[2].entries[l], &o_slots[2].entries[l], kind);
    }

    // Re-seed pending verify on remaining rows and verify ssmGroupDropMember flushes defensively too.
    try ssmVerifySeedBatch(&group, 2, 2);
    try ssmSplitAll(s, group.layers, &o_ctxs, kinds);
    for (0..4) |b| {
        for ([_]*SSMCacheEntry{ &p_slots[b].entries[ple_l], &o_slots[b].entries[ple_l] }) |e| {
            e.spec_ple_len = 4;
            for (0..4) |k| e.spec_ple_tokens[k] = @intCast((b + 1) * 200 + k);
        }
    }
    for (p_slots[2].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
    for (o_slots[2].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
    try std.testing.expect(group.hasPendingVerify());
    try ssmGroupDropMember(&group, p_slots[1].entries);
    try std.testing.expect(!group.hasPendingVerify());
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[2].entries[l], &o_slots[2].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[3].entries[l], &o_slots[3].entries[l], kind);
    }
}

test "persistent group verify rollback: defers ssm_state across stable bind and flushes on release" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 2);
    defer alloc.free(kinds);

    var p_slots: [8]SsmTickSlot = undefined;
    var o_slots: [8]SsmTickSlot = undefined;
    var p_ctxs: [8]*ForwardCtx = undefined;
    var o_ctxs: [8]*ForwardCtx = undefined;
    for (0..8) |i| {
        p_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        p_slots[i].bind();
        p_ctxs[i] = &p_slots[i].ctx;
        o_slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @as(f32, @floatFromInt(i + 1)));
        o_slots[i].bind();
        o_ctxs[i] = &o_slots[i].ctx;
    }
    defer for (&p_slots) |*sl| sl.deinit(alloc);
    defer for (&o_slots) |*sl| sl.deinit(alloc);

    var group: PersistentSsmGroup = .{ .allocator = alloc };
    defer group.deinit();
    _ = try ssmBindTickState(alloc, s, &group, &p_ctxs, kinds, true);
    try ssmVerifySeedBatch(&group, 4, 3);
    try ssmSplitAll(s, group.layers, &o_ctxs, kinds);
    const ple_l = kinds.len - 1;
    for (0..8) |b| {
        for ([_]*SSMCacheEntry{ &p_slots[b].entries[ple_l], &o_slots[b].entries[ple_l] }) |e| {
            e.spec_ple_len = 6;
            for (0..6) |k| e.spec_ple_tokens[k] = @intCast((b + 1) * 100 + k);
        }
        const acc: u32 = @intCast(b % 4);
        if (acc < 3) {
            for (p_slots[b].entries) |*e| try ssmRollbackFromCapture(e, acc, 4, s);
            for (o_slots[b].entries) |*e| try ssmRollbackFromCapture(e, acc, 4, s);
        }
    }

    // Deferring flushes tiny conv/PLE captures now while leaving ssm_state + spec_state_seq untouched.
    try ssmGroupDeferSsmRollback(s, &group);
    try std.testing.expect(group.hasDeferredSsmRollback());
    for (group.layers, kinds) |*m, kind| {
        try std.testing.expect(m.spec_conv_input.ctx == null);
        try std.testing.expect(m.spec_ple_input.ctx == null);
        if (kind.linear) try std.testing.expect(m.spec_state_seq.ctx != null);
    }

    // A stable bind hands ownership of deferred_rollback_idx without flushing ssm_state.
    const bind = try ssmBindTickState(alloc, s, &group, &p_ctxs, kinds, true);
    defer if (bind.deferred_rollback_idx.ctx != null) {
        _ = mlx.mlx_array_free(bind.deferred_rollback_idx);
    };
    try std.testing.expect(!bind.owned);
    try std.testing.expect(bind.deferred_rollback_idx.ctx != null);
    try std.testing.expect(!group.hasPendingVerify());
    for (bind.merged, kinds) |*m, kind| {
        if (kind.linear) {
            try std.testing.expect(m.spec_state_seq.ctx != null);
            try ssmMaterializeDeferredState(s, m, bind.deferred_rollback_idx);
            try std.testing.expect(m.spec_state_seq.ctx == null);
        }
    }
    for (0..8) |b| {
        for (kinds, 0..) |kind, l| {
            try ssmTickCompareRow(s, &p_slots[b].entries[l], &o_slots[b].entries[l], kind);
        }
    }

    // Re-seed and defer, then verify ssmGroupReleaseCtx still flushes the deferred ssm_state.
    try ssmVerifySeedBatch(&group, 2, 4);
    try ssmSplitAll(s, group.layers, &o_ctxs, kinds);
    for (0..8) |b| {
        for ([_]*SSMCacheEntry{ &p_slots[b].entries[ple_l], &o_slots[b].entries[ple_l] }) |e| {
            e.spec_ple_len = 4;
            for (0..4) |k| e.spec_ple_tokens[k] = @intCast((b + 1) * 200 + k);
        }
    }
    for (p_slots[0].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
    for (o_slots[0].entries) |*e| try ssmRollbackFromCapture(e, 0, 2, s);
    try ssmGroupDeferSsmRollback(s, &group);
    try std.testing.expect(group.hasDeferredSsmRollback());
    try ssmGroupReleaseCtx(&group, s, &p_slots[0].ctx);
    try std.testing.expect(!group.hasPendingVerify());
    for (kinds, 0..) |kind, l| {
        try ssmTickCompareRow(s, &p_slots[0].entries[l], &o_slots[0].entries[l], kind);
        try ssmTickCompareRow(s, &p_slots[1].entries[l], &o_slots[1].entries[l], kind);
    }
}

/// Concatenate every slot's `[1, …]` GDN state for one layer into a single
/// `[N, …]` entry. Both halves are concatenated on axis 0 — the batch axis
/// the recurrence kernel already indexes with `b_idx`.
pub fn mergeSsmAcrossSlots(self: *Transformer, ctxs: []const *ForwardCtx, layer: usize) !SSMCacheEntry {
    const lw = &self.moe_layers.?[layer];
    return ssmMergeLayer(self.s, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}

/// Inverse of `mergeSsmAcrossSlots`: hand row i of the advanced state back
/// to slot i, replacing what it held.
///
/// The rows are handed over as SLICE VIEWS, not copies. mlx arrays are
/// refcounted, so each view keeps the merged parent alive and the slot
/// owns a perfectly valid state array — while a copy would make
/// was the single most expensive thing on the batched path: the GDN state
/// is ~2 MB per layer per slot, so materializing it here cost a full extra
/// read+write of the whole trunk state (hundreds of MB) every step, for
/// nothing. Next tick's merge concatenates the views straight back.
///
/// Safe because the one consumer that must outlive the parent — the
/// prefix-cache checkpoint (`captureSsmCheckpoint`) — already takes
/// `materializedOwnedCopy` + a batched eval of whatever it is handed, so
/// no view escapes into storage. Do NOT read that guarantee off the
/// similarly-named `ssmSnapshot`: the PLD-rollback snapshot deliberately
/// shares the handle (transient, per-decode-step), so a snapshot taken
/// while these views are live pins the whole merged [N, …] parent until
/// the rollback window closes. Bounded, but it is the same retention
/// shape as the 3.4x hot-cache under-count.
pub fn splitSsmToSlots(self: *Transformer, m: *const SSMCacheEntry, ctxs: []const *ForwardCtx, layer: usize) !void {
    const lw = &self.moe_layers.?[layer];
    try ssmSplitLayer(self.s, m, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}

pub fn ssmBindBatched(self: *Transformer, ctxs: []const *ForwardCtx, kinds: []const SsmMergeKind) !void {
    const persist = self.persistent_group_state_override orelse true;
    const bind = try ssmBindTickState(self.allocator, self.s, &self.ssm_group, ctxs, kinds, persist);
    if (bind.owned) {
        defer {
            for (bind.merged) |*m| ssmFreeMergedLayer(m);
            self.allocator.free(bind.merged);
        }
        try ssmSplitAll(self.s, bind.merged, ctxs, kinds);
    }
}

test "ssmGroupMaxRows: a 190 GB headroom holds 64 rows of 63 MB state, a 36 GB Mac's 10 GB holds 10" {
    const GB: u64 = 1 << 30;
    const row: u64 = 63 << 20;
    try std.testing.expect(ssmGroupMaxRows(row, 190 * GB) >= 64);
    try std.testing.expectEqual(@as(usize, 10), ssmGroupMaxRows(row, 10 * GB));
    try std.testing.expectEqual(@as(usize, 0), ssmGroupMaxRows(row, 0));
    try std.testing.expectEqual(std.math.maxInt(usize), ssmGroupMaxRows(0, 0));
}

test "ssmGroupPoolTargetBytes: sizes for rotating GDN verify buffers and caps at RAM/4 and headroom" {
    const GB: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 0), ssmGroupPoolTargetBytes(0, 256 * GB, null));
    try std.testing.expectEqual(@as(u64, 0), ssmGroupPoolTargetBytes(4 * GB, 0, null));
    // 64 slots x 30L fp32 (~4 GB live state) -> 34 GB target on 256 GB Studio (covers depth 1..3).
    try std.testing.expectEqual(34 * GB, ssmGroupPoolTargetBytes(4 * GB, 256 * GB, 170 * GB));
    // Capped at RAM/4 on smaller machines (64 GB -> 16 GB ceiling).
    try std.testing.expectEqual(16 * GB, ssmGroupPoolTargetBytes(4 * GB, 64 * GB, 40 * GB));
    // Clamped to remaining GPU working-set headroom (36 GB Mac: 27 GB ws - 21 GB active = 6 GB).
    try std.testing.expectEqual(6 * GB, ssmGroupPoolTargetBytes(2 * GB, 36 * GB, 6 * GB));
    try std.testing.expectEqual(@as(u64, 0), ssmGroupPoolTargetBytes(2 * GB, 36 * GB, 0));
}

test "persistent group sparse row_map: drop while deferred_ssm avoids repack until n_live <= cap/2" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);

    var slots: [4]SsmTickSlot = undefined;
    var built: usize = 0;
    defer for (slots[0..built]) |*sl| sl.deinit(alloc);
    for (0..4) |i| {
        slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @floatFromInt(10 + i * 7));
        built = i + 1;
    }
    var group: PersistentSsmGroup = .{};
    defer group.deinit();
    const all4 = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx, &slots[2].ctx, &slots[3].ctx };
    const b0 = try ssmBindTickStateWithOpts(alloc, s, &group, &all4, kinds, true, true);
    try std.testing.expect(!b0.reused);
    try std.testing.expectEqual(@as(usize, 4), group.n);

    // Seed deferred_ssm rollback, drop slot 1 -> must NOT flush or repack on next 3-slot bind (3*2 > 4).
    try ssmVerifySeedBatch(&group, 2, 2);
    group.pending_rollback[2] = 0;
    try ssmGroupDeferSsmRollback(s, &group);
    try std.testing.expectEqual(VerifyPhase.deferred_ssm, group.verify_phase);
    try ssmGroupDropMember(&group, slots[1].entries);
    try std.testing.expectEqual(VerifyPhase.deferred_ssm, group.verify_phase);
    try std.testing.expectEqual(@as(usize, 3), group.n_live);
    try std.testing.expectEqual(@as(usize, 4), group.n);

    const live3 = [_]*ForwardCtx{ &slots[0].ctx, &slots[2].ctx, &slots[3].ctx };
    const b1 = try ssmBindTickStateWithOpts(alloc, s, &group, &live3, kinds, true, true);
    defer if (b1.deferred_rollback_idx.ctx != null) {
        _ = mlx.mlx_array_free(b1.deferred_rollback_idx);
    };
    defer if (b1.row_map.ctx != null) {
        _ = mlx.mlx_array_free(b1.row_map);
    };
    try std.testing.expect(b1.reused);
    try std.testing.expect(b1.row_map.ctx != null);
    try std.testing.expectEqual(@as(c_int, 4), b1.state_cap);
    try std.testing.expect(b1.deferred_rollback_idx.ctx != null);
    try mlx.check(mlx.mlx_array_eval(b1.row_map));
    const rmp = mlx.mlx_array_data_int32(b1.row_map).?;
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 3 }, rmp[0..3]);

    // Drop slot 3 -> 2 live slots (2*2 <= 4) triggers one clean compaction to cap=2.
    try ssmGroupDropMember(&group, slots[3].entries);
    const live2 = [_]*ForwardCtx{ &slots[0].ctx, &slots[2].ctx };
    const b2 = try ssmBindTickStateWithOpts(alloc, s, &group, &live2, kinds, true, true);
    try std.testing.expect(!b2.reused);
    try std.testing.expect(b2.row_map.ctx == null);
    try std.testing.expectEqual(@as(usize, 2), group.n);
}

test "SsmPoolCaps: two owners unload in either order and restore original cap" {
    const capNow = struct {
        fn read() usize {
            var cur: usize = 0;
            _ = mlx.mlx_set_cache_limit(&cur, 0);
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, cur);
            return cur;
        }
        fn write(v: usize) void {
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, v);
        }
    };
    const orig = capNow.read();
    defer capNow.write(orig);
    const GB: usize = 1 << 30;

    // Order 1: A (16 GiB) then B (32 GiB); unload A first -> stays 32 GiB; unload B -> restores 8 GiB.
    capNow.write(8 * GB);
    var caps: SsmPoolCaps = .{};
    try std.testing.expect(caps.acquire(1, 16 * GB));
    try std.testing.expectEqual(16 * GB, capNow.read());
    try std.testing.expect(caps.acquire(2, 32 * GB));
    try std.testing.expectEqual(32 * GB, capNow.read());
    caps.release(1);
    try std.testing.expectEqual(32 * GB, capNow.read());
    caps.release(2);
    try std.testing.expectEqual(8 * GB, capNow.read());

    // Order 2: A (16 GiB) then B (32 GiB); unload B first -> steps down to 16 GiB; unload A -> restores 8 GiB.
    try std.testing.expect(caps.acquire(1, 16 * GB));
    try std.testing.expect(caps.acquire(2, 32 * GB));
    try std.testing.expectEqual(32 * GB, capNow.read());
    caps.release(2);
    try std.testing.expectEqual(16 * GB, capNow.read());
    caps.release(1);
    try std.testing.expectEqual(8 * GB, capNow.read());

    // Order 3: group acquires during a scoped media-job lower -> stays lowered during job,
    // activates after media restore, and returns to 8 GiB on model unload.
    const media = pool.Cap.lower(2 * GB);
    try std.testing.expectEqual(2 * GB, capNow.read());
    try std.testing.expect(caps.acquire(1, 16 * GB));
    try std.testing.expectEqual(2 * GB, capNow.read());
    media.restore();
    try std.testing.expectEqual(16 * GB, capNow.read());
    caps.release(1);
    try std.testing.expectEqual(8 * GB, capNow.read());

    // Order 4: overlapping owners A(16 GiB) + B(4 GiB) on 8 GiB base; releasing A during media
    // leaves B under base so media restore returns 8 GiB, not 16 GiB.
    try std.testing.expect(caps.acquire(1, 16 * GB));
    try std.testing.expect(caps.acquire(2, 4 * GB));
    const media2 = pool.Cap.lower(2 * GB);
    try std.testing.expectEqual(2 * GB, capNow.read());
    caps.release(1);
    media2.restore();
    try std.testing.expectEqual(8 * GB, capNow.read());
    caps.release(2);
    try std.testing.expectEqual(8 * GB, capNow.read());
}

test "persistent group 3-to-2 transition repacks dense when verify fold is not proven" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gdn_decode = @import("../../../sdk/blocks/gdn/decode.zig");
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);

    var slots: [3]SsmTickSlot = undefined;
    var built: usize = 0;
    defer for (slots[0..built]) |*sl| sl.deinit(alloc);
    for (0..3) |i| {
        slots[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @floatFromInt(10 + i * 7));
        built = i + 1;
    }
    var group: PersistentSsmGroup = .{};
    defer group.deinit();
    const all3 = [_]*ForwardCtx{ &slots[0].ctx, &slots[1].ctx, &slots[2].ctx };
    const b0 = try ssmBindTickStateWithOpts(alloc, s, &group, &all3, kinds, true, false);
    try std.testing.expect(!b0.reused);
    try std.testing.expectEqual(@as(usize, 3), group.n);

    // Drop slot 1 under a forced fold threadgroup decline: foldProven(2) is false, so
    // allow_sparse stays false and the 2 remaining slots repack dense instead of sparse cap=3.
    const prev_nt = gdn_decode.fold_nt_override;
    gdn_decode.fold_nt_override = 2048;
    defer gdn_decode.fold_nt_override = prev_nt;
    try std.testing.expect(!gdn_decode.foldProven(2));

    try ssmGroupDropMember(&group, slots[1].entries);
    const live2 = [_]*ForwardCtx{ &slots[0].ctx, &slots[2].ctx };
    const b1 = try ssmBindTickStateWithOpts(alloc, s, &group, &live2, kinds, true, gdn_decode.foldProven(2));
    try std.testing.expect(!b1.reused);
    try std.testing.expect(b1.row_map.ctx == null);
    try std.testing.expectEqual(@as(usize, 2), group.n);
}

test "persistent group drain releases pool cap to pre-burst level, serves solo + second burst, preserves live owner" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const admit = @import("../admission/admit.zig");
    const model_mod = @import("../../../sdk/config/model.zig");
    const capNow = struct {
        fn read() usize {
            var cur: usize = 0;
            _ = mlx.mlx_set_cache_limit(&cur, 0);
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, cur);
            return cur;
        }
        fn write(v: usize) void {
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, v);
        }
    };
    const orig_cap = capNow.read();
    const saved_ov = memory_ceiling.overrides().*;
    defer {
        memory_ceiling.overrides().* = saved_ov;
        _ = pool.setPersistentRaise(0);
        capNow.write(orig_cap);
    }

    const GB: u64 = 1 << 30;
    // Plant a tight 36 GB M5 Max reading (27 GB working set, 21 GB active, 6 GB real headroom).
    memory_ceiling.overrides().* = .{
        .static_ceiling = 27 * GB,
        .device_working_set = 27 * GB,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 10 * GB, .request = 10 * GB },
        .mlx = .{ .active = 21 * GB, .pool = 0 },
    };
    const cfg = model_mod.ModelConfig{
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .head_dim = 256,
        .hidden_size = 2048,
        .vocab_size = 248320,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
    };
    // Lower baseline below the 2 GiB minimum target so any host RAM raises on bind.
    const pre_burst_cap: usize = 1 * GB;
    capNow.write(pre_burst_cap);

    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(alloc, 1);
    defer cache.deinit();
    const kinds = try ssmTickKinds(alloc, 1);
    defer alloc.free(kinds);

    var slots_a: [4]SsmTickSlot = undefined;
    var built_a: usize = 0;
    defer for (slots_a[0..built_a]) |*sl| sl.deinit(alloc);
    for (0..4) |i| {
        slots_a[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @floatFromInt(10 + i * 5));
        built_a = i + 1;
    }
    var slots_b: [2]SsmTickSlot = undefined;
    var built_b: usize = 0;
    defer for (slots_b[0..built_b]) |*sl| sl.deinit(alloc);
    for (0..2) |i| {
        slots_b[i] = try SsmTickSlot.init(alloc, s, kinds, &cache, @floatFromInt(40 + i * 5));
        built_b = i + 1;
    }

    var group_a: PersistentSsmGroup = .{};
    defer group_a.deinit();
    var group_b: PersistentSsmGroup = .{};
    defer group_b.deinit();

    // Burst 1: plain S=1 bind leaves the pool cap alone; raising for speculative verify holds it
    // while a concurrent 10-token request still fits.
    const all4 = [_]*ForwardCtx{ &slots_a[0].ctx, &slots_a[1].ctx, &slots_a[2].ctx, &slots_a[3].ctx };
    _ = try ssmBindTickState(alloc, s, &group_a, &all4, kinds, true);
    try std.testing.expect(!group_a.pool_cap_held);
    try std.testing.expectEqual(@as(u64, 0), pool.warmPoolReserveBytes());
    group_a.raiseSpecPoolCap();
    try std.testing.expect(group_a.pool_cap_held);
    try std.testing.expect(capNow.read() > pre_burst_cap);
    try std.testing.expect(pool.warmPoolReserveBytes() > 0);
    const mid_bill = admit.prefillAdmissionBill(&cfg, 10, 16, null, null, .{});
    try std.testing.expectEqual(6 * GB, mid_bill.available);
    try std.testing.expect(mid_bill.fits());

    // Drain burst 1 without calling deinit() (model stays loaded): reservation stays while n_live > 0,
    // and returns to pre_burst_cap as soon as the final live slot leaves.
    for (0..3) |i| {
        try ssmGroupDropMember(&group_a, slots_a[i].entries);
        try std.testing.expect(group_a.pool_cap_held);
    }
    try ssmGroupDropMember(&group_a, slots_a[3].entries);
    try std.testing.expect(!group_a.live);
    try std.testing.expect(!group_a.pool_cap_held);
    try std.testing.expectEqual(pre_burst_cap, capNow.read());
    try std.testing.expectEqual(@as(u64, 0), pool.warmPoolReserveBytes());

    // Serve a 10-token idle request and a second burst on the SAME group_a without unloading.
    const idle_bill = admit.prefillAdmissionBill(&cfg, 10, 16, null, null, .{});
    try std.testing.expectEqual(6 * GB, idle_bill.available);
    try std.testing.expect(idle_bill.fits());

    const burst2_bill = admit.prefillAdmissionBill(&cfg, 256, 256, null, null, .{});
    try std.testing.expect(burst2_bill.fits());
    _ = try ssmBindTickState(alloc, s, &group_a, &all4, kinds, true);
    group_a.raiseSpecPoolCap();
    try std.testing.expect(group_a.pool_cap_held);
    try std.testing.expect(capNow.read() > pre_burst_cap);
    try std.testing.expect(pool.warmPoolReserveBytes() > 0);

    // Multi-owner: bind sibling group_b, then drain group_a to 0 via releaseCtx; group_b stays raised.
    const pair_b = [_]*ForwardCtx{ &slots_b[0].ctx, &slots_b[1].ctx };
    _ = try ssmBindTickState(alloc, s, &group_b, &pair_b, kinds, true);
    group_b.raiseSpecPoolCap();
    try std.testing.expect(group_b.pool_cap_held);
    for (0..4) |i| try ssmGroupReleaseCtx(&group_a, s, &slots_a[i].ctx);
    try std.testing.expect(!group_a.live);
    try std.testing.expect(!group_a.pool_cap_held);
    try std.testing.expect(group_b.pool_cap_held);
    try std.testing.expect(capNow.read() > pre_burst_cap);
    try std.testing.expect(pool.warmPoolReserveBytes() > 0);

    // Drain group_b -> pre-burst cap restored cleanly.
    for (0..2) |i| try ssmGroupDropMember(&group_b, slots_b[i].entries);
    try std.testing.expect(!group_b.pool_cap_held);
    try std.testing.expectEqual(pre_burst_cap, capNow.read());
    try std.testing.expectEqual(@as(u64, 0), pool.warmPoolReserveBytes());

    // Growing a raised group via a plain repack (2 -> 4 rows) drops the verify pool raise.
    const pair_a = [_]*ForwardCtx{ &slots_a[0].ctx, &slots_a[1].ctx };
    _ = try ssmBindTickState(alloc, s, &group_a, &pair_a, kinds, true);
    group_a.raiseSpecPoolCap();
    try std.testing.expect(group_a.pool_cap_held);
    _ = try ssmBindTickState(alloc, s, &group_a, &all4, kinds, true);
    try std.testing.expect(!group_a.pool_cap_held);
    try std.testing.expectEqual(@as(u64, 0), pool.warmPoolReserveBytes());

    // liveSpecCaptureBytes reports transient verify captures on the live group and 0 when cleared.
    try std.testing.expectEqual(@as(u64, 0), group_a.liveSpecCaptureBytes());
    group_a.layers[0].spec_state_seq = try ssmTickDummyArr(s, 1.0, 4);
    try std.testing.expectEqual(@as(u64, 1 * 2 * 2 * 2 * 4), group_a.liveSpecCaptureBytes());
    group_a.clear();
    try std.testing.expectEqual(@as(u64, 0), group_a.liveSpecCaptureBytes());
}
