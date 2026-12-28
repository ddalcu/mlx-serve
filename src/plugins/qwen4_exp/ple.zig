//! The n-gram PLE layer: the host gather or GPU kernel into a deferred leaf (`ple_defer`, `flushDeferredPle`), the
//! gated value injection and its dilated causal conv, the per-slot history, and the spec capture and rollback.

const std = @import("std");
const qwen4_mod = @import("qwen4_exp.zig");
const ple_gpu = @import("ple_gpu.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const model_mod = @import("../../sdk/config/model.zig");
const log = @import("../../sdk/util/log.zig");
const io_util_mod = @import("../../sdk/util/io_util.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const layered = @import("../../engines/mlx/batched/layered.zig");
const prof = @import("prof.zig");
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const L10VerifySlots = @import("../../engines/mlx/batched/row_axis_verify.zig").L10VerifySlots;
const ProfClock = @import("../../engines/mlx/diag/profile.zig").ProfClock;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const testing = @import("../../engines/mlx/kv/cache.zig").testing;
const scalarOf = @import("../../engines/mlx/load/weights.zig").scalarOf;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const splitSpecCaptures = @import("../../engines/mlx/ssm/entry.zig").splitSpecCaptures;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const ssmRollbackFromCapture = @import("../../engines/mlx/ssm/entry.zig").ssmRollbackFromCapture;
const Trunk = @import("trunk.zig").Trunk;
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;
const qwen4ReadF32 = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
const Qwen4TestSlot = @import("forward.zig").Qwen4TestSlot;
const Qwen4Trace = @import("mtp.zig").Qwen4Trace;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const qsaArraysAllEqual = @import("../../sdk/testing/parity.zig").qsaArraysAllEqual;
const PleWeights = @import("weights.zig").PleWeights;
const applyClosure = @import("../../engines/mlx/compiled.zig").applyClosure;
const closureIn = @import("../../engines/mlx/compiled.zig").closureIn;
const closureOut = @import("../../engines/mlx/compiled.zig").closureOut;

pub var verify_fault_after_ple_row: ?usize = null;

pub fn claimPleSpecCapture(entry: *SSMCacheEntry, n: usize, ctx_len: usize, capturing: bool) bool {
    if (capturing and ctx_len + n <= entry.spec_ple_tokens.len) {
        entry.spec_ple_len = @intCast(ctx_len + n);
        return true;
    }
    entry.spec_ple_len = 0;
    return false;
}

/// A partial accept's n-gram history: the `ngram_size - 1` verify tokens ending at `t1` plus
/// `accepted` drafts, read off the capture's `prev ++ ids`.
pub fn plePrevAfterAccept(entry: *SSMCacheEntry, accepted: u32, verify_len: u32) void {
    const ctx_len: usize = @as(usize, entry.spec_ple_len) - @as(usize, verify_len);
    for (0..ctx_len) |i| entry.ple_prev[i] = entry.spec_ple_tokens[1 + accepted + i];
    entry.ple_prev_valid = true;
}

pub fn fillPleSpecTokens(entry: *SSMCacheEntry, prev: []const u32, ids: []const u32) void {
    const ctx_len = prev.len;
    for (0..ctx_len) |i| entry.spec_ple_tokens[i] = prev[i];
    for (ids, 0..) |id, j| entry.spec_ple_tokens[ctx_len + j] = id;
}

pub const PlePending = struct {
    emb: mlx.mlx_array,
    token_ids: mlx.mlx_array,
    entry: *SSMCacheEntry,
    layer: usize,
    seq_len: c_int,
    /// Whether the gather owes `entry.spec_ple_tokens` the verify history.
    /// Decided (and `spec_ple_len` claimed) at BUILD time: the PLE layer's own
    /// conv capture, later in the same forward, keys on `spec_ple_len` while
    /// this gather has not run yet, and `spec_capture_ssm` is already back to
    /// false by the time the flush happens.
    capture: bool,
    /// GPU arm: `emb` is the kernel's output, not a leaf; only the history is owed.
    gpu: bool = false,
};

/// Advance a PLE entry's (ngram_size-1)-token history past `ids`.
pub fn advancePlePrev(entry: *SSMCacheEntry, prev: [8]u32, ids: []const u32, ctx_len: usize) void {
    const n = ids.len;
    const tail_from: usize = if (n >= ctx_len) n - ctx_len else 0;
    var k: usize = 0;
    if (n < ctx_len) {
        // Shift the old history left and append everything.
        for (0..ctx_len - n) |i| entry.ple_prev[i] = prev[n + i];
        k = ctx_len - n;
    }
    for (tail_from..n) |i| {
        entry.ple_prev[k] = ids[i];
        k += 1;
    }
    entry.ple_prev_valid = true;
}

/// Test meter: device reads of a batched tick's deferred PLE ids (one per group flush).
pub var deferred_ple_group_syncs: u64 = 0;
/// Test meter: chunks that took the prefetched host gather.
pub var ple_prefetch_takes: u64 = 0;

/// Host-side n-gram gather: `[B, S, ple_embed_dim]` bf16 for this chunk's
/// token ids, advancing the token history. Serial: `entry`'s history over
/// `[1, S]`. Batched (`ctx.batch_slots`): `[N, 1]`, each row hashed
/// against ITS slot's history (`slots[i].ssm_entries[layer]`), ONE gather
/// for all N·heads rows.
pub fn pleEmbedding(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int) !mlx.mlx_array {
    const st = self.qwen4.?;
    // A pipelined serial step on the GPU arm leaves its history settle to the next forward:
    // by now those ids are evaluated, so the read waits on nothing.
    if (ctx.ple_pending) |p| if (p.gpu) try self.flushDeferredPle(ctx);
    const emb_dim: usize = st.table.?.dim * st.hash.n_heads;
    const n: usize = mlx.mlx_array_size(token_ids);
    const batch: c_int = @intCast(n / @as(usize, @intCast(seq_len)));
    const shape = [_]c_int{ batch, seq_len, @intCast(emb_dim) };
    const capture = blk: {
        if (ctx.batch_slots) |slots| {
            if (!self.spec_capture_ssm) break :blk false;
            const per: usize = @intCast(seq_len);
            var any = false;
            for (slots) |sc| {
                if (self.pleClaimSpecCapture(&sc.ssm_entries.?[layer], per)) any = true;
            }
            if (any) _ = self.pleClaimSpecCapture(entry, per);
            break :blk any;
        }
        break :blk self.pleClaimSpecCapture(entry, n);
    };
    if (st.gpu != null and mlx.streamOnGpuDevice(self.s)) {
        return self.pleEmbeddingGpu(ctx, st.gpu.?, token_ids, entry, layer, seq_len, capture, &shape);
    }
    // Packed bf16 on the host (RNE) so the upload is one copy — no
    // mid-graph eval, no GPU sync inside the layer loop.
    const pk = try self.allocator.alloc(u16, n * emb_dim);
    defer self.allocator.free(pk);
    // A streamed MoE layer evaluates router ids mid-forward (`hostIds`), so the PLE leaf cannot stay zero-filled
    // until `flushDeferredPle` after the forward: compute it synchronously when `stream_experts` is active.
    if (ctx.ple_defer and !self.hasStreamedExperts()) {
        if (ctx.ple_pending != null) return error.PlePendingAlreadySet;
        @memset(pk, 0);
        const emb = mlx.mlx_array_new_data(pk.ptr, &shape, 3, .bfloat16);
        errdefer _ = mlx.mlx_array_free(emb);
        var emb_ref = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(emb_ref);
        try mlx.check(mlx.mlx_array_set(&emb_ref, emb));
        var ids_ref = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids_ref);
        try mlx.check(mlx.mlx_array_set(&ids_ref, token_ids));
        ctx.ple_pending = .{ .emb = emb_ref, .token_ids = ids_ref, .entry = entry, .layer = layer, .seq_len = seq_len, .capture = capture };
        return emb;
    }
    try self.pleGatherBf16(ctx, token_ids, entry, layer, seq_len, pk, capture);
    return mlx.mlx_array_new_data(pk.ptr, &shape, 3, .bfloat16);
}

/// GPU arm of a serial or batched forward: the kernel reads the ids itself, lazy or not, so the build
/// needs no host read. The history moves now (eager) or when the caller flushes or settles
/// the pending record (`ple_defer`), before anything reads the history again.
pub fn pleEmbeddingGpu(self: *Trunk, ctx: *ForwardCtx, tbl: ple_gpu.Table, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, capture: bool, shape: []const c_int) !mlx.mlx_array {
    const st = self.qwen4.?;
    if (ctx.ple_defer and ctx.ple_pending != null) return error.PlePendingAlreadySet;
    const ctx_len: usize = st.hash.ngram_size - 1;
    const flat = if (ctx.batch_slots) |slots| blk: {
        var prev_buf: [MAX_BATCH_ROWS * qwen4_mod.MAX_NGRAM_SIZE]u32 = undefined;
        if (slots.len > MAX_BATCH_ROWS) return error.PleGroupTooWide;
        for (slots, 0..) |sc, i| {
            const e = &sc.ssm_entries.?[layer];
            std.debug.assert(e.ple_prev_valid); // batchedGdnReady
            @memcpy(prev_buf[i * ctx_len .. (i + 1) * ctx_len], e.ple_prev[0..ctx_len]);
        }
        break :blk try ple_gpu.embedBatched(self.s, tbl, &st.hash, &st.table.?, token_ids, prev_buf[0 .. slots.len * ctx_len], slots.len, @intCast(seq_len));
    } else blk: {
        const prev = plePrevOf(entry, st.hash.eos);
        break :blk try ple_gpu.embed(self.s, tbl, &st.hash, &st.table.?, token_ids, prev[0..ctx_len]);
    };
    defer _ = mlx.mlx_array_free(flat);
    var emb = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(emb);
    try mlx.check(mlx.mlx_reshape(&emb, flat, shape.ptr, @intCast(shape.len), self.s));
    if (!ctx.ple_defer) {
        try pleSettleCtx(self, ctx, token_ids, entry, layer, seq_len, capture);
        return emb;
    }
    var ids_ref = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ids_ref);
    try mlx.check(mlx.mlx_array_set(&ids_ref, token_ids));
    ctx.ple_pending = .{ .emb = .{ .ctx = null }, .token_ids = ids_ref, .entry = entry, .layer = layer, .seq_len = seq_len, .capture = capture, .gpu = true };
    return emb;
}

/// Claim (or clear) `entry`'s fixed spec-PLE token slot for a gather of
/// `n` ids, reporting whether the verify history fits it. ONE predicate
/// for the eager and the deferred arm: with `ple_defer` the gather that
/// would set `spec_ple_len` runs AFTER the PLE layer's conv capture, which
/// keys on it — so the length is claimed here, at build time, and the
/// gather only fills the tokens.
pub fn pleClaimSpecCapture(self: *Trunk, entry: *SSMCacheEntry, n: usize) bool {
    const ctx_len: usize = self.qwen4.?.hash.ngram_size - 1;
    return claimPleSpecCapture(entry, n, ctx_len, self.spec_capture_ssm);
}

/// Fill the leaf a `ple_defer` forward was built on: the token ids are
/// read NOW (this is the one host sync of a pipelined qwen4 step), the
/// rows gathered straight into the leaf's buffer, and the per-entry
/// n-gram history advanced. No-op without a pending leaf.
pub fn flushDeferredPle(self: *Trunk, ctx: *ForwardCtx) !void {
    const p = ctx.ple_pending orelse return;
    if (p.gpu) {
        try pleSettleCtx(self, ctx, p.token_ids, p.entry, p.layer, p.seq_len, p.capture);
    } else {
        const dst = mlx.mlx_array_data_bfloat16(p.emb) orelse return error.PleLeafUnreadable;
        const out: [*]u16 = @constCast(dst);
        try self.pleGatherBf16(ctx, p.token_ids, p.entry, p.layer, p.seq_len, out[0..mlx.mlx_array_size(p.emb)], p.capture);
    }
    ctx.ple_pending = null;
    releasePlePending(p);
}

pub fn flushDecodePle(self: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
    const p = ctx.ple_pending orelse return;
    if (!p.gpu) return flushDeferredPle(self, ctx);
    std.debug.assert(!p.capture and p.seq_len == 1);
    pleSettleBatchedHost(self.qwen4.?, ctx.batch_slots.?, p.layer, 1, false, ids);
    ctx.ple_pending = null;
    releasePlePending(p);
}

/// Fill every pending deferred-PLE leaf of a group in ONE pass. The caller retains
/// rollback state until the whole round succeeds.
pub fn flushDeferredPleGroup(self: *Trunk, ctxs: []const *ForwardCtx) !void {
    var ids: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (ids[0..n]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (ctxs.len > ids.len) return error.PleGroupTooWide;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (ctxs) |ctx| {
        const p = ctx.ple_pending orelse continue;
        ids[n] = try self.plePrepareIds(p.token_ids);
        _ = mlx.mlx_vector_array_append_value(vec, ids[n]);
        n += 1;
    }
    if (n == 0) return;
    var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    try mlx.check(mlx.mlx_eval(vec));
    self.verify_laps.ple_sync_ns = sync_lap.read();
    deferred_ple_group_syncs += 1;
    var k: usize = 0;
    for (ctxs) |ctx| {
        const p = ctx.ple_pending orelse continue;
        if (p.gpu) {
            const host = try self.pleHostIds(ids[k]);
            defer self.allocator.free(host);
            _ = pleAdvanceSerial(self.qwen4.?, p.entry, host, p.capture);
        } else {
            const dst = mlx.mlx_array_data_bfloat16(p.emb) orelse return error.PleLeafUnreadable;
            const out: [*]u16 = @constCast(dst);
            try self.pleFillFromIds(ctx, ids[k], p.entry, p.layer, p.seq_len, out[0..mlx.mlx_array_size(p.emb)], p.capture);
        }
        k += 1;
        ctx.ple_pending = null;
        releasePlePending(p);
        if (@import("builtin").is_test) {
            if (layered.verify_fail_after_flush == k) return error.InjectedGroupFlushFailure;
        }
    }
}

/// GPU arm: advance a deferred forward's history from ids the caller already read (the
/// solo MTP verify reads its drafts anyway), so the forward costs no host read of its own.
/// Runs before the round rolls the history back or builds on it. No-op without a record.
pub fn settleDeferredPle(self: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
    const p = ctx.ple_pending orelse return;
    if (!p.gpu) return error.PleLeafUnfilled;
    if (ids.len != @as(usize, @intCast(p.seq_len))) return error.PleSettleWidth;
    _ = pleAdvanceSerial(self.qwen4.?, p.entry, ids, p.capture);
    ctx.ple_pending = null;
    releasePlePending(p);
}

/// True when the pending record is the GPU arm's: the embedding is already in the graph
/// and only the history is owed, by `settleDeferredPle` or `flushDeferredPle`.
pub fn deferredPleOnGpu(ctx: *const ForwardCtx) bool {
    const p = ctx.ple_pending orelse return false;
    return p.gpu;
}

pub fn releasePlePending(p: PlePending) void {
    if (p.emb.ctx != null) _ = mlx.mlx_array_free(p.emb);
    if (p.token_ids.ctx != null) _ = mlx.mlx_array_free(p.token_ids);
}

/// Drop a pending leaf without filling it (the forward that built on it
/// is being abandoned). The spec-PLE slot the build claimed is released
/// too — no gather ever filled its tokens.
pub fn discardDeferredPle(_: *Trunk, ctx: *ForwardCtx) void {
    const p = ctx.ple_pending orelse return;
    ctx.ple_pending = null;
    p.entry.spec_ple_len = 0;
    if (ctx.batch_slots) |slots| {
        for (slots) |sc| sc.ssm_entries.?[p.layer].spec_ple_len = 0;
    }
    releasePlePending(p);
}

/// The host side of the n-gram PLE embedding: token ids → hashed rows →
/// gathered + bf16-packed into `pk` (`[n][emb_dim]`), advancing the
/// entry's n-gram history. `capture` comes from `pleClaimSpecCapture` at
/// BUILD time (never re-read off `spec_capture_ssm`, which a deferred
/// flush sees already cleared).
pub fn pleGatherBf16(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, pk: []u16, capture: bool) !void {
    const ids_c = try self.pleEvalIds(token_ids);
    defer _ = mlx.mlx_array_free(ids_c);
    return self.pleFillFromIds(ctx, ids_c, entry, layer, seq_len, pk, capture);
}

/// Advance every batched slot's PLE n-gram history from resolved host token IDs.
fn pleSettleBatchedHost(st: *const qwen4_mod.Qwen4State, slots: []const *ForwardCtx, layer: usize, seq_len: usize, capture: bool, ids: []const u32) void {
    std.debug.assert(ids.len == slots.len * seq_len);
    for (slots, 0..) |sc, i| {
        const e = &sc.ssm_entries.?[layer];
        std.debug.assert(e.ple_prev_valid); // batchedGdnReady
        _ = pleAdvanceSerial(st, e, ids[i * seq_len .. (i + 1) * seq_len], capture);
    }
}

/// Settle a GPU PLE forward for either batched (`ctx.batch_slots`) or serial history.
fn pleSettleCtx(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, capture: bool) !void {
    const slots = ctx.batch_slots orelse return self.pleSettleFromArray(token_ids, entry, capture);
    const st = self.qwen4.?;
    const S: usize = @intCast(seq_len);
    if (mlx.mlx_array_dtype(token_ids) == .int32) {
        // Evaluate `token_ids` directly without queuing a new contiguous op behind an
        // in-flight trunk command buffer; read in place when already row-contiguous.
        var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        try mlx.check(mlx.mlx_array_eval(token_ids));
        self.verify_laps.ple_sync_ns = sync_lap.read();
        const sh = mlx.getShape(token_ids);
        const st_arr = mlx.mlx_array_strides(token_ids);
        const row_contig = (sh.len == 2 and st_arr[1] == 1 and st_arr[0] == @as(usize, @intCast(sh[1]))) or
            (sh.len == 1 and st_arr[0] == 1);
        if (row_contig) {
            const ids = try self.pleHostIds(token_ids);
            defer self.allocator.free(ids);
            pleSettleBatchedHost(st, slots, layer, S, capture, ids);
            return;
        }
    }
    const ids_c = try self.pleEvalIds(token_ids);
    defer _ = mlx.mlx_array_free(ids_c);
    const ids = try self.pleHostIds(ids_c);
    defer self.allocator.free(ids);
    pleSettleBatchedHost(st, slots, layer, S, capture, ids);
}

/// The GPU arm's host half: read the ids (the one sync), advance the history.
pub fn pleSettleFromArray(self: *Trunk, token_ids: mlx.mlx_array, entry: *SSMCacheEntry, capture: bool) !void {
    // A one-token id is read in place after waiting on its own event (no new ops): the
    // cast+contiguous eval below would queue behind whatever the GPU is running, which for a
    // settle deferred past its own forward is the next forward.
    if (mlx.mlx_array_size(token_ids) == 1) {
        try mlx.check(mlx.mlx_array_eval(token_ids));
        const one: ?u32 = switch (mlx.mlx_array_dtype(token_ids)) {
            .int32 => if (mlx.mlx_array_data_int32(token_ids)) |p| @intCast(p[0]) else null,
            .uint32 => if (mlx.mlx_array_data_uint32(token_ids)) |p| p[0] else null,
            else => null,
        };
        if (one) |id| {
            _ = pleAdvanceSerial(self.qwen4.?, entry, &[_]u32{id}, capture);
            return;
        }
    }
    const ids_c = try self.pleEvalIds(token_ids);
    defer _ = mlx.mlx_array_free(ids_c);
    const ids = try self.pleHostIds(ids_c);
    defer self.allocator.free(ids);
    _ = pleAdvanceSerial(self.qwen4.?, entry, ids, capture);
}

/// `plePrepareIds` evaluated now: the host read of the ids, timed as `ple_sync`.
pub fn pleEvalIds(self: *Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    const ids_c = try self.plePrepareIds(token_ids);
    errdefer _ = mlx.mlx_array_free(ids_c);
    var sync_lap = io_util_mod.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    try mlx.check(mlx.mlx_array_eval(ids_c));
    self.verify_laps.ple_sync_ns = sync_lap.read();
    return ids_c;
}

/// An evaluated int32 id array copied out as tokens. Caller frees.
pub fn pleHostIds(self: *Trunk, ids_c: mlx.mlx_array) ![]u32 {
    const n: usize = mlx.mlx_array_size(ids_c);
    const ids = try self.allocator.alloc(u32, n);
    errdefer self.allocator.free(ids);
    const src = mlx.mlx_array_data_int32(ids_c) orelse return error.TokenIdsUnreadable;
    for (0..n) |i| ids[i] = @intCast(src[i]);
    return ids;
}

/// The gather ids as one contiguous int32 array, still LAZY: a group evaluates every
/// row's ids together so the flush costs ONE host sync, not one per row.
pub fn plePrepareIds(self: *Trunk, token_ids: mlx.mlx_array) !mlx.mlx_array {
    var ids_c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ids_c);
    if (mlx.mlx_array_dtype(token_ids) == .int32) {
        try mlx.check(mlx.mlx_contiguous(&ids_c, token_ids, false, self.s));
        return ids_c;
    }
    var ids_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_i32);
    try mlx.check(mlx.mlx_astype(&ids_i32, token_ids, .int32, self.s));
    try mlx.check(mlx.mlx_contiguous(&ids_c, ids_i32, false, self.s));
    return ids_c;
}

/// Host-only half of the gather: `ids_c` must already be evaluated. Everything that
/// MOVES state (the spec token slot, the n-gram history) happens here.
pub fn pleFillFromIds(self: *Trunk, ctx: *ForwardCtx, ids_c: mlx.mlx_array, entry: *SSMCacheEntry, layer: usize, seq_len: c_int, pk: []u16, capture: bool) !void {
    const st = self.qwen4.?;
    const ctx_len: usize = st.hash.ngram_size - 1;
    const ids = try self.pleHostIds(ids_c);
    defer self.allocator.free(ids);
    const n: usize = ids.len;
    const nh = st.hash.n_heads;
    const rows = try self.allocator.alloc(i64, n * nh);
    defer self.allocator.free(rows);
    if (ctx.batch_slots) |slots| {
        const S: usize = @intCast(seq_len);
        std.debug.assert(n == slots.len * S);
        for (slots, 0..) |sc, i| {
            const e = &sc.ssm_entries.?[layer];
            std.debug.assert(e.ple_prev_valid); // batchedGdnReady
            const ids_i = ids[i * S .. (i + 1) * S];
            const prev = pleAdvanceSerial(st, e, ids_i, capture);
            st.hash.rowIds(prev[0..ctx_len], ids_i, rows[i * S * nh ..][0 .. S * nh]);
        }
    } else {
        const prev = pleAdvanceSerial(st, entry, ids, capture);
        st.hash.rowIds(prev[0..ctx_len], ids, rows);
    }
    const emb_dim: usize = st.table.?.dim * nh;
    const host = try self.allocator.alloc(f32, n * emb_dim);
    defer self.allocator.free(host);
    // The pool's arm is a kv-length question; `ctx.moe_seq_offset` is the pre-chunk
    // position (`cache.step` is 0 forever on a GDN trunk).
    pleGatherPacked(&st.table.?, rows, host, pk, @intCast(ctx.moe_seq_offset.*), @intCast(seq_len), "");
}

/// The table read and bf16 pack (RNE): `host` and `pk` are both `[n][emb_dim]`. No mlx calls.
fn pleGatherPacked(table: *const qwen4_mod.NgramTable, rows: []const i64, host: []f32, pk: []u16, kv_len: u64, seq_len: usize, tag: []const u8) void {
    var gclk: ProfClock = if (prof.profileFwdOn()) ProfClock.init() else undefined;
    table.gather(rows, host, kv_len);
    if (prof.profileFwdOn()) log.info("[qwen4-prof] ple gather S={d}: {d:.2} ms{s}\n", .{ seq_len, @as(f64, @floatFromInt(gclk.lap())) / 1e6, tag });
    std.debug.assert(pk.len == host.len);
    for (host, pk) |v, *o| o.* = qwen4_mod.bf16Rne(v);
}

/// The history a serial entry's next ids hash against: all eos for a fresh sequence.
pub fn plePrevOf(entry: *const SSMCacheEntry, eos: u32) [8]u32 {
    return if (entry.ple_prev_valid) entry.ple_prev else @splat(eos);
}

/// A serial gather's state moves: the verify slot's `prev ++ ids`, then the history past
/// `ids`. Returns the history `ids` hash against. Both arms run exactly this.
pub fn pleAdvanceSerial(st: *const qwen4_mod.Qwen4State, entry: *SSMCacheEntry, ids: []const u32, capture: bool) [8]u32 {
    const ctx_len: usize = st.hash.ngram_size - 1;
    const prev = plePrevOf(entry, st.hash.eos);
    if (capture) {
        std.debug.assert(ctx_len + ids.len <= entry.spec_ple_tokens.len);
        fillPleSpecTokens(entry, prev[0..ctx_len], ids);
        entry.spec_ple_len = @intCast(ctx_len + ids.len);
    } else entry.spec_ple_len = 0;
    advancePlePrev(entry, prev, ids, ctx_len);
    return prev;
}

/// Minimum chunk width to run the host PLE table gather asynchronously behind the preceding layer or chunk.
pub const PLE_PREFETCH_MIN_TOKS: c_int = 256;

/// Single-slot async host PLE gather for `runQwen4LayerPass` (`layer_major`).
/// Reuses one `rows`/`host`/`pk`/`ids` buffer set across chunks (allocated/freed on the inference thread) and holds
/// exclusive ownership of `table`/`PrefetchPool` until `join()` or `deinit()`; `table.gather()` may still touch
/// pool calibration state on rare recalibration ticks, so callers must never access the table concurrently.
pub const PlePrefetch = struct {
    a: std.mem.Allocator,
    table: *const qwen4_mod.NgramTable,
    hash: *const qwen4_mod.NgramHash,
    layer_idx: usize,
    emb_dim: usize,
    nh: usize,
    rows: []i64 = &.{},
    host: []f32 = &.{},
    pk: []u16 = &.{},
    ids: []u32 = &.{},
    cur_len: usize = 0,
    cur_kv: u64 = 0,
    cur_chunk: ?usize = null,
    thread: ?std.Thread = null,

    pub fn init(a: std.mem.Allocator, st: *const qwen4_mod.Qwen4State, layer_idx: usize) PlePrefetch {
        const tbl = &st.table.?;
        const nh = st.hash.n_heads;
        return .{
            .a = a,
            .table = tbl,
            .hash = &st.hash,
            .layer_idx = layer_idx,
            .emb_dim = tbl.dim * nh,
            .nh = nh,
        };
    }

    pub fn join(self: *PlePrefetch) void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
    }

    pub fn deinit(self: *PlePrefetch) void {
        self.join();
        if (self.rows.len != 0) self.a.free(self.rows);
        if (self.host.len != 0) self.a.free(self.host);
        if (self.pk.len != 0) self.a.free(self.pk);
        if (self.ids.len != 0) self.a.free(self.ids);
        self.* = undefined;
    }

    fn ensureCap(self: *PlePrefetch, n: usize) !void {
        if (self.ids.len >= n) return;
        const need_rows = n * self.nh;
        const need_vals = n * self.emb_dim;
        if (self.rows.len != 0) self.a.free(self.rows);
        if (self.host.len != 0) self.a.free(self.host);
        if (self.pk.len != 0) self.a.free(self.pk);
        if (self.ids.len != 0) self.a.free(self.ids);
        self.rows = &.{};
        self.host = &.{};
        self.pk = &.{};
        self.ids = &.{};
        self.rows = try self.a.alloc(i64, need_rows);
        self.host = try self.a.alloc(f32, need_vals);
        self.pk = try self.a.alloc(u16, need_vals);
        self.ids = try self.a.alloc(u32, n);
    }

    fn worker(self: *PlePrefetch) void {
        const n = self.cur_len;
        pleGatherPacked(self.table, self.rows[0 .. n * self.nh], self.host[0 .. n * self.emb_dim], self.pk[0 .. n * self.emb_dim], self.cur_kv, n, " (async)");
    }

    pub fn start(self: *PlePrefetch, t: *Trunk, token_ids: mlx.mlx_array, prev: [8]u32, chunk_idx: usize, len_c: c_int, kv_len: u64) !void {
        self.join();
        self.cur_chunk = null;
        if (len_c < PLE_PREFETCH_MIN_TOKS) return;
        const n: usize = @intCast(len_c);
        if (mlx.mlx_array_size(token_ids) != n) return;
        const ids_c = try t.pleEvalIds(token_ids);
        defer _ = mlx.mlx_array_free(ids_c);
        const src = mlx.mlx_array_data_int32(ids_c) orelse return error.TokenIdsUnreadable;
        try self.ensureCap(n);
        for (0..n) |i| self.ids[i] = @intCast(src[i]);
        const ctx_len: usize = self.hash.ngram_size - 1;
        self.hash.rowIds(prev[0..ctx_len], self.ids[0..n], self.rows[0 .. n * self.nh]);
        self.cur_len = n;
        self.cur_kv = kv_len;
        self.thread = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, worker, .{self}) catch blk: {
            // Run inline on spawn failure to reuse the already-allocated buffers instead of allocating a second copy.
            worker(self);
            break :blk null;
        };
        self.cur_chunk = chunk_idx;
    }

    pub fn take(self: *PlePrefetch, t: *Trunk, entry: *SSMCacheEntry, chunk_idx: usize, len_c: c_int) !?mlx.mlx_array {
        self.join();
        if (self.cur_chunk != chunk_idx) {
            self.cur_chunk = null;
            return null;
        }
        self.cur_chunk = null;
        const n: usize = @intCast(len_c);
        if (self.cur_len != n) return null;
        const capture = t.pleClaimSpecCapture(entry, n);
        _ = pleAdvanceSerial(t.qwen4.?, entry, self.ids[0..n], capture);
        ple_prefetch_takes += 1;
        const shape = [_]c_int{ 1, len_c, @intCast(self.emb_dim) };
        return mlx.mlx_array_new_data(self.pk[0 .. n * self.emb_dim].ptr, &shape, 3, .bfloat16);
    }
};

/// Qwen4ExpTextPLELayer.forward → the `[B,S,hc*hidden]` addend. Batched
/// decode hands in the MERGED conv window as `entry.aux_state`.
/// Takes ownership of `prefetched_emb` when provided.
pub fn pleForward(self: *Trunk, ctx: *ForwardCtx, stream: mlx.mlx_array, token_ids: mlx.mlx_array, pw: *const PleWeights, entry: *SSMCacheEntry, layer: usize, batch: c_int, seq_len: c_int, prefetched_emb: ?mlx.mlx_array) !mlx.mlx_array {
    const cfg = &self.config;
    const hc: c_int = @intCast(cfg.hc_count);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const emb = if (prefetched_emb) |pe| pe else try self.pleEmbedding(ctx, token_ids, entry, layer, seq_len);
    defer _ = mlx.mlx_array_free(emb);
    if (Trunk.qwen4_trace) |tr| Qwen4Trace.set(&tr.ple_emb, emb);

    const key_raw = try self.qmatmul(emb, pw.key_w, pw.key_s, pw.key_b);
    defer _ = mlx.mlx_array_free(key_raw);
    const key4 = try self.hcGroupNorm(key_raw, pw.norm_key, batch, seq_len);
    defer _ = mlx.mlx_array_free(key4);
    const value = try self.qmatmul(emb, pw.value_w, pw.value_s, pw.value_b);
    defer _ = mlx.mlx_array_free(value);
    const query4 = try self.hcGroupNorm(stream, pw.norm_query, batch, seq_len);
    defer _ = mlx.mlx_array_free(query4);

    var kq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kq);
    try mlx.check(mlx.mlx_multiply(&kq, key4, query4, self.s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_sum_axis(&gate, kq, -1, true, self.s)); // [B,S,hc,1]
    // Scalars in the activation dtype: an f32 scalar promotes the gate
    // and, through the value product, the whole residual stream.
    const gate_dt = mlx.mlx_array_dtype(gate);
    const inv_sqrt_h = try scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))), gate_dt, self.s);
    defer _ = mlx.mlx_array_free(inv_sqrt_h);
    var gate_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sc);
    try mlx.check(mlx.mlx_multiply(&gate_sc, gate, inv_sqrt_h, self.s));
    // sqrt(max(|g|, 1e-6)) · sign(g)
    var g_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_abs);
    try mlx.check(mlx.mlx_abs(&g_abs, gate_sc, self.s));
    const floor = try scalarOf(1e-6, gate_dt, self.s);
    defer _ = mlx.mlx_array_free(floor);
    var g_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_max);
    try mlx.check(mlx.mlx_maximum(&g_max, g_abs, floor, self.s));
    var g_sqrt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sqrt);
    try mlx.check(mlx.mlx_sqrt(&g_sqrt, g_max, self.s));
    var g_sign = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sign);
    try mlx.check(mlx.mlx_sign(&g_sign, gate_sc, self.s));
    var g_signed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_signed);
    try mlx.check(mlx.mlx_multiply(&g_signed, g_sqrt, g_sign, self.s));
    var g_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sig);
    try mlx.check(mlx.mlx_sigmoid(&g_sig, g_signed, self.s));

    const v_shape = [_]c_int{ batch, seq_len, 1, hidden };
    var value4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(value4);
    try mlx.check(mlx.mlx_reshape(&value4, value, &v_shape, 4, self.s));
    const flat_shape = [_]c_int{ batch, seq_len, hc * hidden };
    // Prefill and batched verify widths: compiled kernels norm the gated value and run the conv tail, so the
    // gated value `gv` is never stored; small serial decode/verify keeps the op chain.
    const fused = batch * seq_len >= PLE_TAIL_FUSED_ROWS and self.compiled_ple_gvn != null and self.compiled_ple_tail != null;
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    var gvn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gvn);
    if (fused) {
        const gvn4 = (try applyClosure(self.compiled_ple_gvn, &.{ value4, g_sig, pw.norm_conv, self.rms_eps_arr })) orelse return error.PleClosure;
        defer _ = mlx.mlx_array_free(gvn4);
        try mlx.check(mlx.mlx_reshape(&gvn, gvn4, &flat_shape, 3, self.s));
    } else {
        var gv4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gv4);
        try mlx.check(mlx.mlx_multiply(&gv4, g_sig, value4, self.s)); // [B,S,hc,hidden]
        try mlx.check(mlx.mlx_reshape(&gv, gv4, &flat_shape, 3, self.s));
        const gvn4 = try self.hcGroupNorm(gv, pw.norm_conv, batch, seq_len);
        defer _ = mlx.mlx_array_free(gvn4);
        try mlx.check(mlx.mlx_reshape(&gvn, gvn4, &flat_shape, 3, self.s));
    }

    // Dilated depthwise causal conv over [state | gvn].
    const dilation: c_int = @intCast(cfg.ngram_size);
    const state_len: c_int = (@as(c_int, @intCast(cfg.ple_conv_kernel)) - 1) * dilation;
    const sparse_aux = self.ssm_row_map.ctx != null and entry.aux_state.ctx != null and
        mlx.getShape(entry.aux_state)[0] == self.ssm_state_cap;
    var prev_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_state);
    if (sparse_aux) {
        try mlx.check(mlx.mlx_take_axis(&prev_state, entry.aux_state, self.ssm_row_map, 0, self.s));
    } else if (entry.aux_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&prev_state, entry.aux_state));
    } else {
        const zshape = [_]c_int{ batch, state_len, hc * hidden };
        try mlx.check(mlx.mlx_zeros(&prev_state, &zshape, 3, .bfloat16, self.s));
    }
    const parts = [_]mlx.mlx_array{ prev_state, gvn };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, self.s));
    const out = if (fused) (try applyClosure(self.compiled_ple_tail, &.{ cat, pw.conv_w, value4, g_sig })) orelse return error.PleClosure else blk: {
        var conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv);
        try mlx.check(mlx.mlx_conv1d(&conv, cat, pw.conv_w, 1, 0, dilation, hc * hidden, self.s));
        const conv_act = try self.silu(conv);
        defer _ = mlx.mlx_array_free(conv_act);
        var sum = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&sum, gv, conv_act, self.s));
        break :blk sum;
    };
    errdefer _ = mlx.mlx_array_free(out);
    // New state = the last state_len rows of the concat (materialized —
    // a view outliving `cat` pins the whole buffer).
    var rm3: mlx.mlx_array = .{ .ctx = null };
    defer if (rm3.ctx != null) {
        _ = mlx.mlx_array_free(rm3);
    };
    if (sparse_aux) {
        rm3 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&rm3, self.ssm_row_map, &[_]c_int{ batch, 1, 1 }, 3, self.s));
    }
    {
        const total: c_int = state_len + seq_len;
        const start = [_]c_int{ 0, total - state_len, 0 };
        const stop = [_]c_int{ batch, total, hc * hidden };
        const strides = [_]c_int{ 1, 1, 1 };
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, cat, &start, 3, &stop, 3, &strides, 3, self.s));
        const owned = if (sparse_aux) blk: {
            var put = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(put);
            try mlx.check(mlx.mlx_put_along_axis(&put, entry.aux_state, rm3, view, 0, self.s));
            break :blk put;
        } else try materializedOwnedCopy(self.s, view);
        ssmFreeQsaState(entry); // PLE layer: no QSA state to lose
        entry.aux_state = owned;
    }
    if (self.spec_capture_ssm and entry.spec_ple_len > 0) {
        if (entry.spec_ple_input.ctx != null) _ = mlx.mlx_array_free(entry.spec_ple_input);
        entry.spec_ple_input = mlx.mlx_array_new();
        if (sparse_aux) {
            var zeros = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zeros);
            try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ self.ssm_state_cap, state_len + seq_len, hc * hidden }, 3, mlx.mlx_array_dtype(cat), self.s));
            try mlx.check(mlx.mlx_put_along_axis(&entry.spec_ple_input, zeros, rm3, cat, 0, self.s));
        } else {
            try mlx.check(mlx.mlx_array_set(&entry.spec_ple_input, cat));
        }
    }
    if (Trunk.qwen4_trace) |tr| Qwen4Trace.set(&tr.ple_out, out);
    return out;
}

/// Rows from which a PLE forward takes the compiled kernels; fewer (decode, verify) keep the op chain.
pub const PLE_TAIL_FUSED_ROWS: c_int = 17;

fn closureStream(payload: ?*anyopaque) mlx.mlx_stream {
    return @as(*const mlx.mlx_stream, @ptrCast(@alignCast(payload.?))).*;
}

/// The conv input `rms_norm(g·v)·w` over each stream's `hidden`, from the value `[B,S,1,H]` and gate `[B,S,hc,1]`:
/// the mean square is the gate's square times the value's, so only `[B,S]` is reduced and the gated value is
/// never stored. f32 inside, one rounding. Payload: the `mlx_stream`.
pub fn pleGvnCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const s = closureStream(payload);
    var in: [4]mlx.mlx_array = undefined;
    for (&in, 0..) |*a, i| a.* = closureIn(input, i) orelse return -1;
    defer for (in) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const out = pleGvn(s, in[0], in[1], in[2], in[3]) catch return -1;
    return closureOut(res, out);
}

fn pleGvn(s: mlx.mlx_stream, value4: mlx.mlx_array, gate: mlx.mlx_array, w: mlx.mlx_array, eps: mlx.mlx_array) !mlx.mlx_array {
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const v = try g.astype(value4, .float32);
    const ms = try g.mean(try g.mul(v, v), -1, true);
    const gt = try g.astype(gate, .float32);
    const r = try g.rsqrt(try g.add(try g.mul(try g.mul(gt, gt), ms), eps));
    const y = try g.mul(try g.mul(try g.mul(gt, v), r), try g.astype(w, .float32));
    return g.escape(try g.astype(y, mlx.mlx_array_dtype(value4)));
}

/// `g·v + silu(conv1d(cat, w))` for the depthwise causal conv, in `[B,S,hc,H]`: the K taps as shifted views of
/// `cat`, summed in f32 as conv1d's accumulator, `g·v` rounded as the op chain rounds it. The dilation is `cat`'s
/// state rows over K-1. Payload: the `mlx_stream`.
pub fn pleTailCallback(res: *mlx.mlx_vector_array, input: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const s = closureStream(payload);
    var in: [4]mlx.mlx_array = undefined;
    for (&in, 0..) |*a, i| a.* = closureIn(input, i) orelse return -1;
    defer for (in) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const out = pleTail(s, in[0], in[1], in[2], in[3]) catch return -1;
    return closureOut(res, out);
}

fn pleTail(s: mlx.mlx_stream, cat: mlx.mlx_array, w: mlx.mlx_array, value4: mlx.mlx_array, gate: mlx.mlx_array) !mlx.mlx_array {
    const b = mlx.mlx_array_shape(gate)[0];
    const n = mlx.mlx_array_shape(gate)[1];
    const hc = mlx.mlx_array_shape(gate)[2];
    const h = mlx.mlx_array_shape(value4)[3];
    const rows = mlx.mlx_array_shape(cat)[1];
    const taps = mlx.mlx_array_shape(w)[1];
    const dilation = @divExact(rows - n, taps - 1);
    var g = ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const cat4 = try g.reshape(cat, &.{ b, rows, hc, h });
    var acc: ?mlx.mlx_array = null;
    for (0..@intCast(taps)) |ku| {
        const k: c_int = @intCast(ku);
        const view = try g.slice(cat4, &.{ 0, k * dilation, 0, 0 }, &.{ b, k * dilation + n, hc, h });
        const tap = try g.reshape(try g.slice(w, &.{ 0, k, 0 }, &.{ hc * h, k + 1, 1 }), &.{ hc, h });
        const prod = try g.mul(try g.astype(view, .float32), try g.astype(tap, .float32));
        acc = if (acc) |a| try g.add(a, prod) else prod;
    }
    const conv = try g.astype(acc.?, mlx.mlx_array_dtype(cat));
    const act = try g.mul(conv, try g.sigmoid(conv));
    const out = try g.add(try g.mul(gate, value4), act);
    return g.escape(try g.reshape(out, &.{ b, n, hc * h }));
}

// ── tests ──

fn pleRandBf16(s: mlx.mlx_stream, rnd: std.Random, shape: []const c_int, scale: f32) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const host = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(host);
    for (host) |*v| v.* = rnd.floatNorm(f32) * scale;
    const f = mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn pleCompile(cb: anytype, s: *mlx.mlx_stream) !mlx.mlx_closure {
    const raw = mlx.mlx_closure_new_func_payload(cb, @ptrCast(s), null);
    defer _ = mlx.mlx_closure_free(raw);
    var c = mlx.mlx_closure{ .ctx = null };
    try mlx.check(mlx.mlx_compile(&c, raw, false));
    return c;
}

fn pleCat(g: *ops.Graph, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ a, b }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    return g.call(mlx.mlx_concatenate_axis, .{ vec, @as(c_int, 1) });
}

const PleErr = struct {
    sum: f64 = 0,
    max: f64 = 0,
    fn add(e: *PleErr, got: f32, want: f64) void {
        const d = @abs(got - want);
        e.sum += d;
        e.max = @max(e.max, d);
    }
    fn noWorse(e: PleErr, shipped: PleErr) !void {
        try std.testing.expect(e.sum <= shipped.sum and e.max <= shipped.max);
    }
};

test "PLE compiled kernels: the normed gated value and the conv tail no worse than the op chain vs f64" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var s = mlx.gpuStream();
    const gvn_c = try pleCompile(&pleGvnCallback, &s);
    defer _ = mlx.mlx_closure_free(gvn_c);
    const tail_c = try pleCompile(&pleTailCallback, &s);
    defer _ = mlx.mlx_closure_free(tail_c);
    var prng = std.Random.DefaultPrng.init(0x91e7a);
    const rnd = prng.random();
    const hc: usize = 4;
    const hd: usize = 128;
    const ch = hc * hd;
    const taps: usize = 4;
    const dil: usize = 3;
    const state: usize = (taps - 1) * dil;
    const eps: f32 = 1e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const ones_h = try g.ones(&.{@intCast(hd)}, .bfloat16);
    for ([_][2]usize{ .{ 1, 17 }, .{ 2, 37 }, .{ 16, 2 }, .{ 1, 1001 } }) |bn| {
        const b = bn[0];
        const n = bn[1];
        try std.testing.expect(@as(c_int, @intCast(b * n)) >= PLE_TAIL_FUSED_ROWS);
        const bi: c_int = @intCast(b);
        const ni: c_int = @intCast(n);
        const value4 = try g.adopt(try pleRandBf16(s, rnd, &.{ bi, ni, 1, @intCast(hd) }, 1.0));
        const gate = try g.sigmoid(try g.adopt(try pleRandBf16(s, rnd, &.{ bi, ni, @intCast(hc), 1 }, 2.0)));
        const wn = try g.adopt(try pleRandBf16(s, rnd, &.{ @intCast(hc), @intCast(hd) }, 1.0));
        const wc = try g.adopt(try pleRandBf16(s, rnd, &.{ @intCast(ch), @intCast(taps), 1 }, 0.5));
        const st = try g.adopt(try pleRandBf16(s, rnd, &.{ bi, @intCast(state), @intCast(ch) }, 1.0));
        const flat = [_]c_int{ bi, ni, @intCast(ch) };

        const gv = try g.reshape(try g.mul(gate, value4), &flat);
        const gvn_old = try g.reshape(try g.mul(try g.rmsNorm(try g.reshape(gv, &.{ bi, ni, @intCast(hc), @intCast(hd) }), ones_h, eps), wn), &flat);
        const cat_old = try pleCat(&g, st, gvn_old);
        const conv = try g.call(mlx.mlx_conv1d, .{ cat_old, wc, @as(c_int, 1), @as(c_int, 0), @as(c_int, @intCast(dil)), @as(c_int, @intCast(ch)) });
        const out_old = try g.add(gv, try g.mul(conv, try g.sigmoid(conv)));

        const gvn_new = try g.reshape(try g.adopt((try applyClosure(gvn_c, &.{ value4, gate, wn, eps_arr })).?), &flat);
        const cat_new = try pleCat(&g, st, gvn_new);
        const out_new = try g.adopt((try applyClosure(tail_c, &.{ cat_new, wc, value4, gate })).?);
        try std.testing.expectEqual(mlx.mlx_array_dtype(out_old), mlx.mlx_array_dtype(out_new));

        var host: [9][]f32 = undefined;
        for (&host, [_]mlx.mlx_array{ value4, gate, wn, wc, st, gvn_old, gvn_new, out_old, out_new }) |*h, x| h.* = try qwen4ReadF32(a, x, s);
        defer for (host) |h| a.free(h);
        const v, const gt, const w_n, const w_c, const sv, const go, const gn, const oo, const on = host;
        const ref_gvn = try a.alloc(f64, b * (state + n) * ch);
        defer a.free(ref_gvn);
        var e_gvn_old: PleErr = .{};
        var e_gvn_new: PleErr = .{};
        var e_out_old: PleErr = .{};
        var e_out_new: PleErr = .{};
        for (0..b) |bb| {
            for (0..state) |i| for (0..ch) |c| {
                ref_gvn[(bb * (state + n) + i) * ch + c] = sv[(bb * state + i) * ch + c];
            };
            for (0..n) |i| for (0..hc) |c| {
                var ms: f64 = 0;
                for (0..hd) |j| {
                    const x = @as(f64, gt[(bb * n + i) * hc + c]) * v[(bb * n + i) * hd + j];
                    ms += x * x;
                }
                const r = 1 / @sqrt(ms / @as(f64, @floatFromInt(hd)) + eps);
                for (0..hd) |j| {
                    const want = @as(f64, gt[(bb * n + i) * hc + c]) * v[(bb * n + i) * hd + j] * r * w_n[c * hd + j];
                    ref_gvn[(bb * (state + n) + state + i) * ch + c * hd + j] = want;
                    const at = (bb * n + i) * ch + c * hd + j;
                    e_gvn_old.add(go[at], want);
                    e_gvn_new.add(gn[at], want);
                }
            };
            for (0..n) |i| for (0..ch) |c| {
                var acc: f64 = 0;
                for (0..taps) |k| acc += @as(f64, w_c[c * taps + k]) * ref_gvn[(bb * (state + n) + i + k * dil) * ch + c];
                const want = @as(f64, gt[(bb * n + i) * hc + c / hd]) * v[(bb * n + i) * hd + c % hd] + acc / (1 + @exp(-acc));
                e_out_old.add(oo[(bb * n + i) * ch + c], want);
                e_out_new.add(on[(bb * n + i) * ch + c], want);
            };
        }
        try e_gvn_new.noWorse(e_gvn_old);
        try e_out_new.noWorse(e_out_old);
    }
}

test "pleClaimSpecCapture: two S>1 entries keep their own prev ++ ids" {
    const t = std.testing;
    var a: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    var b: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    const ctx_len: usize = 2;
    const ids_a = [_]u32{ 11, 12, 13, 14 };
    const ids_b = [_]u32{ 21, 22, 23, 24 };
    const prev_a = [_]u32{ 1, 2 };
    const prev_b = [_]u32{ 8, 9 };
    try t.expect(claimPleSpecCapture(&a, ids_a.len, ctx_len, true));
    try t.expect(claimPleSpecCapture(&b, ids_b.len, ctx_len, true));
    try t.expectEqual(@as(u32, @intCast(ctx_len + ids_a.len)), a.spec_ple_len);
    try t.expectEqual(@as(u32, @intCast(ctx_len + ids_b.len)), b.spec_ple_len);
    fillPleSpecTokens(&a, &prev_a, &ids_a);
    fillPleSpecTokens(&b, &prev_b, &ids_b);
    try t.expectEqualSlices(u32, &.{ 1, 2, 11, 12, 13, 14 }, a.spec_ple_tokens[0..a.spec_ple_len]);
    try t.expectEqualSlices(u32, &.{ 8, 9, 21, 22, 23, 24 }, b.spec_ple_tokens[0..b.spec_ple_len]);
    try t.expect(!claimPleSpecCapture(&a, 40, ctx_len, true));
    try t.expectEqual(@as(u32, 0), a.spec_ple_len);
}

test "a PLE rollback leaves no freed-but-non-null QSA handle behind" {
    // The PLE arm never assigns `qsa_pooled` after `ssmFreeQsaState`; this pins that the helper nulls what it frees.
    const t = std.testing;
    const s = mlx.gpuStream();
    var e: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        ssmFreeSpecCapture(&e);
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(&e);
    }

    const state_len: c_int = 2;
    const verify_len: c_int = 3;
    const width: c_int = 4;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const n: f64 = @floatFromInt((state_len + verify_len) * width);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ 1, state_len + verify_len, width };
    try mlx.check(mlx.mlx_reshape(&e.spec_ple_input, flat, &shape, 3, s));
    e.spec_ple_len = @intCast(state_len + verify_len);

    // The impossible-today entry: a PLE window AND a QSA pooled bank on the same layer.
    var pflat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pflat);
    try mlx.check(mlx.mlx_arange(&pflat, 0.0, 8.0, 1.0, .float32, s));
    const pshape = [_]c_int{ 1, 2, 4 };
    try mlx.check(mlx.mlx_reshape(&e.qsa_pooled, pflat, &pshape, 3, s));
    try mlx.check(mlx.mlx_reshape(&e.qsa_key_buf, pflat, &pshape, 3, s));
    e.qsa_key_rows = 2;
    e.qsa_pooled_blocks = 2;

    try ssmRollbackFromCapture(&e, 1, @intCast(verify_len), s);

    try t.expect(e.aux_state.ctx != null);
    const got = mlx.getShape(e.aux_state);
    try t.expectEqual(state_len, got[1]);
    try t.expectEqual(width, got[2]);
    // Every QSA handle the arm dropped is null, not dangling.
    try t.expect(e.qsa_pooled.ctx == null);
    try t.expect(e.qsa_key_buf.ctx == null);
    try t.expect(e.qsa_pooled_buf.ctx == null);
    try t.expect(e.qsa_score_bank.ctx == null);
    try t.expect(e.qsa_score_buf.ctx == null);
    try t.expectEqual(@as(c_int, 0), e.qsa_key_rows);
    try t.expectEqual(@as(c_int, 0), e.qsa_pooled_blocks);
}

test "splitSpecCaptures: spec_ple_input row view is the rollback shape" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const N: c_int = 2;
    const state_len: c_int = 3;
    const verify_len: c_int = 4;
    const width: c_int = 5;
    var merged: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer ssmFreeSpecCapture(&merged);
    const n: f64 = @floatFromInt(N * (state_len + verify_len) * width);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_arange(&flat, 0.0, n, 1.0, .float32, s));
    const shape = [_]c_int{ N, state_len + verify_len, width };
    merged.spec_ple_input = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&merged.spec_ple_input, flat, &shape, 3, s));

    var slots: [2]SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
    };
    defer for (&slots) |*e| {
        ssmFreeSpecCapture(e);
        if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
    };
    try splitSpecCaptures(s, &merged, &slots[0], 0);
    try splitSpecCaptures(s, &merged, &slots[1], 1);
    for (&slots, 0..) |*e, i| {
        try t.expect(e.spec_ple_input.ctx != null);
        const sh = mlx.getShape(e.spec_ple_input);
        try t.expectEqual(@as(c_int, 1), sh[0]);
        try t.expectEqual(state_len + verify_len, sh[1]);
        try t.expectEqual(width, sh[2]);
        e.spec_ple_len = @intCast(state_len + verify_len);
        const accepted: u32 = if (i == 0) 1 else 0;
        try ssmRollbackFromCapture(e, accepted, @intCast(verify_len), s);
        try t.expect(e.aux_state.ctx != null);
        const ash = mlx.getShape(e.aux_state);
        try t.expectEqual(@as(c_int, 1), ash[0]);
        try t.expectEqual(state_len, ash[1]);
        try t.expectEqual(width, ash[2]);
    }
}

const Qwen4BatchedPleRun = struct {
    logits: mlx.mlx_array,
    pending: bool,
};

pub fn qwen4BatchedPleForward(
    xfm: *Trunk,
    slots: []const *Qwen4TestSlot,
    ids: []const i32,
    seq_len: c_int,
    capture: bool,
    defer_ple: bool,
    do_flush: bool,
) !Qwen4BatchedPleRun {
    const N = slots.len;
    const ctxs = try xfm.allocator.alloc(*ForwardCtx, N);
    defer xfm.allocator.free(ctxs);
    var off_buf = try xfm.allocator.alloc(i32, N);
    defer xfm.allocator.free(off_buf);
    for (slots, 0..) |sl, i| {
        ctxs[i] = &sl.ctx;
        off_buf[i] = @intCast(sl.off);
    }
    const ml = xfm.moe_layers;
    const merged = try xfm.allocator.alloc(SSMCacheEntry, ml.len);
    defer xfm.allocator.free(merged);
    for (merged) |*m| m.* = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    defer for (merged) |*m| {
        if (m.conv_state.ctx != null) _ = mlx.mlx_array_free(m.conv_state);
        if (m.ssm_state.ctx != null) _ = mlx.mlx_array_free(m.ssm_state);
        if (m.aux_state.ctx != null) _ = mlx.mlx_array_free(m.aux_state);
        ssmFreeSpecCapture(m);
    };
    for (ml, 0..) |*lw, l| {
        if (!lw.is_linear and lw.ple == null) continue;
        merged[l] = try xfm.mergeSsmAcrossSlots(ctxs, l);
    }
    const off_shape = [_]c_int{@intCast(N)};
    const rope_offset_arr = mlx.mlx_array_new_data(off_buf.ptr, &off_shape, 1, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);
    var scratch_offset: usize = @intCast(off_buf[0]);
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = null,
        .capture_ssm_seq = capture,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        .ple_defer = defer_ple,
    };
    const tshape = [_]c_int{ @intCast(N), seq_len };
    const tarr = mlx.mlx_array_new_data(@ptrCast(ids.ptr), &tshape, 2, .int32);
    defer _ = mlx.mlx_array_free(tarr);
    const logits = try xfm.forwardQwen4With(&bctx, tarr);
    errdefer _ = mlx.mlx_array_free(logits);
    const pending = bctx.ple_pending != null;
    if (do_flush) try xfm.flushDeferredPle(&bctx) else if (bctx.ple_pending != null) xfm.discardDeferredPle(&bctx);
    for (merged, 0..) |*m, li| {
        if (!ml[li].is_linear and ml[li].ple == null) continue;
        try xfm.splitSsmToSlots(m, ctxs, li);
    }
    for (slots) |sl| sl.off += @intCast(seq_len);
    return .{ .logits = logits, .pending = pending };
}

test "batched PLE defer engages at N=2 and matches eager at S=1 and S=4" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var config = try model_mod.parseConfig(io, allocator, std.mem.span(model_dir));
    defer if (config.ngram_table_path) |p| allocator.free(p);
    var weights = try model_mod.loadWeights(io, allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_mod.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(xfm.qwen4 != null);
    xfm.qwen4_stream_f32 = true;
    xfm.compileQwen4Hc();
    xfm.compileGdnGate();
    xfm.compileMoeRouting();

    const n_layers = config.num_hidden_layers;
    const prompt_a = [_]i32{ 5, 17, 42, 9, 23, 8, 31, 2 };
    const prompt_b = [_]i32{ 11, 4, 19, 7, 28, 3 };
    const a_e = try Qwen4TestSlot.init(allocator, n_layers);
    defer a_e.deinit(allocator);
    const b_e = try Qwen4TestSlot.init(allocator, n_layers);
    defer b_e.deinit(allocator);
    const a_d = try Qwen4TestSlot.init(allocator, n_layers);
    defer a_d.deinit(allocator);
    const b_d = try Qwen4TestSlot.init(allocator, n_layers);
    defer b_d.deinit(allocator);
    _ = mlx.mlx_array_free(try a_e.forward(&xfm, &prompt_a));
    _ = mlx.mlx_array_free(try b_e.forward(&xfm, &prompt_b));
    _ = mlx.mlx_array_free(try a_d.forward(&xfm, &prompt_a));
    _ = mlx.mlx_array_free(try b_d.forward(&xfm, &prompt_b));

    const widths = [_]c_int{ 1, 4 };
    const decode_ids = [_]i32{ 13, 6 };
    const verify_ids = [_]i32{ 13, 6, 27, 3, 19, 40, 12, 8 };
    for (widths) |w| {
        const ids: []const i32 = if (w == 1) &decode_ids else &verify_ids;
        const capture = w > 1;
        const eager_slots = [_]*Qwen4TestSlot{ a_e, b_e };
        const defer_slots = [_]*Qwen4TestSlot{ a_d, b_d };
        const eager = try qwen4BatchedPleForward(&xfm, &eager_slots, ids, w, capture, false, true);
        defer _ = mlx.mlx_array_free(eager.logits);
        try testing.expect(!eager.pending);
        const deferred = try qwen4BatchedPleForward(&xfm, &defer_slots, ids, w, capture, true, true);
        defer _ = mlx.mlx_array_free(deferred.logits);
        try testing.expect(deferred.pending);
        const ea = try qwen4ReadF32(allocator, eager.logits, s);
        defer allocator.free(ea);
        const da = try qwen4ReadF32(allocator, deferred.logits, s);
        defer allocator.free(da);
        try testing.expectEqualSlices(f32, ea, da);
        for (a_e.entries, a_d.entries) |*ee, *de| {
            try testing.expectEqual(ee.ple_prev_valid, de.ple_prev_valid);
            try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
            try testing.expectEqual(ee.spec_ple_len, de.spec_ple_len);
            const n: usize = ee.spec_ple_len;
            try testing.expectEqualSlices(u32, ee.spec_ple_tokens[0..n], de.spec_ple_tokens[0..n]);
        }
        for (b_e.entries, b_d.entries) |*ee, *de| {
            try testing.expectEqual(ee.ple_prev_valid, de.ple_prev_valid);
            try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
            try testing.expectEqual(ee.spec_ple_len, de.spec_ple_len);
            const n: usize = ee.spec_ple_len;
            try testing.expectEqualSlices(u32, ee.spec_ple_tokens[0..n], de.spec_ple_tokens[0..n]);
        }
        if (capture) {
            const acc: u32 = 1;
            const vl: u32 = @intCast(w);
            for (a_e.entries, a_d.entries) |*ee, *de| {
                try ssmRollbackFromCapture(ee, acc, vl, s);
                try ssmRollbackFromCapture(de, acc, vl, s);
                try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
            }
            for (b_e.entries, b_d.entries) |*ee, *de| {
                try ssmRollbackFromCapture(ee, acc, vl, s);
                try ssmRollbackFromCapture(de, acc, vl, s);
                try testing.expectEqualSlices(u32, &ee.ple_prev, &de.ple_prev);
            }
            for (a_e.entries) |*e| ssmFreeSpecCapture(e);
            for (b_e.entries) |*e| ssmFreeSpecCapture(e);
            for (a_d.entries) |*e| ssmFreeSpecCapture(e);
            for (b_d.entries) |*e| ssmFreeSpecCapture(e);
        }
    }
}

test "qwen4PleInstalledAt accepts the MTP head's deliberate -1 and still refuses a stray PLE" {
    try testing.expect(model_mod.qwen4PleInstalledAt(&.{false}, -1));
    try testing.expect(!model_mod.qwen4PleInstalledAt(&.{true}, -1));
}

test "deferred PLE at N rows: a failed row abandons every row's claim and leaves the slots usable" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var config = try model_mod.parseConfig(io, allocator, std.mem.span(model_dir));
    defer if (config.ngram_table_path) |p| allocator.free(p);
    var weights = try model_mod.loadWeights(io, allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_mod.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(xfm.qwen4 != null);
    xfm.compileQwen4Hc();
    xfm.compileGdnGate();
    xfm.compileMoeRouting();
    const n_layers = config.num_hidden_layers;

    var ids: [640]i32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 40000);
    const prompts = [2][]const i32{ ids[0..192], ids[64..200] };
    const S: usize = 4;

    var slots = try L10VerifySlots.init(allocator, &xfm, n_layers, prompts);
    defer slots.deinit(allocator);
    var rows: [2]mlx.mlx_array = undefined;
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (0..2) |i| {
        const shape = [_]c_int{ 1, @intCast(S) };
        rows[i] = mlx.mlx_array_new_data(@ptrCast(ids[400 + i * 32 ..][0..S].ptr), &shape, 2, .int32);
    }
    const ctxs = [_]*ForwardCtx{ &slots.group[0].ctx, &slots.group[1].ctx };

    var logits: [2]mlx.mlx_array = undefined;
    var last: [2]mlx.mlx_array = undefined;
    var all: [2]mlx.mlx_array = undefined;
    const c0 = mlx.op_count.load(.monotonic);
    {
        const one_row = [_]mlx.mlx_array{rows[0]};
        const one_ctx = [_]*ForwardCtx{&slots.solo[0].ctx};
        try xfm.forwardRowAxisVerify(&one_row, &one_ctx, logits[0..1], last[0..1], all[0..1], null, null);
    }
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    for (0..1) |i| {
        _ = mlx.mlx_array_free(logits[i]);
        _ = mlx.mlx_array_free(last[i]);
        _ = mlx.mlx_array_free(all[i]);
    }
    try testing.expect(n_ops > 8);

    // A round that never commits must not move any row's n-gram history.
    const ple_layer = blk: {
        for (xfm.moe_layers, 0..) |*lw, l| {
            if (lw.ple != null) break :blk l;
        }
        return error.SkipZigTest;
    };
    var prev_before: [2][qwen4_mod.MAX_NGRAM_SIZE]u32 = undefined;
    var prev_valid_before: [2]bool = undefined;
    for (ctxs, 0..) |c, i| {
        prev_before[i] = c.ssm_entries.?[ple_layer].ple_prev;
        prev_valid_before[i] = c.ssm_entries.?[ple_layer].ple_prev_valid;
    }

    var offsets_before: [2]usize = undefined;
    var cache_steps_before: [2]usize = undefined;
    var kv_offsets_before: [2][]usize = undefined;
    for (ctxs, 0..) |ctx, row| {
        offsets_before[row] = ctx.moe_seq_offset.*;
        cache_steps_before[row] = ctx.cache.step;
        kv_offsets_before[row] = try allocator.alloc(usize, ctx.cache.entries.len);
        for (ctx.cache.entries, 0..) |entry, layer| kv_offsets_before[row][layer] = entry.offset;
    }
    defer for (kv_offsets_before) |offsets| allocator.free(offsets);

    if (xfm.qwen4VerifyRowsEligible(&rows, &ctxs)) {
        verify_fault_after_ple_row = 1;
    } else mlx.fault.arm(n_ops + 8);
    defer verify_fault_after_ple_row = null;
    const r = xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    mlx.fault.disarm();
    verify_fault_after_ple_row = null;
    try testing.expect(mlx.fault.didFire());
    try testing.expectError(error.MlxError, r);

    for (ctxs, 0..) |c, row| {
        std.debug.print("[mtp failure state] row={d} before={d} after={d}\n", .{ row, offsets_before[row], c.moe_seq_offset.* });
        try testing.expectEqual(offsets_before[row], c.moe_seq_offset.*);
        try testing.expectEqual(cache_steps_before[row], c.cache.step);
        for (c.cache.entries, 0..) |entry, layer| try testing.expectEqual(kv_offsets_before[row][layer], entry.offset);
        try testing.expect(c.ple_pending == null);
        for (c.ssm_entries.?) |*e| {
            try testing.expectEqual(@as(u32, 0), e.spec_ple_len);
            try testing.expect(e.spec_state_seq.ctx == null);
            try testing.expect(e.spec_conv_input.ctx == null);
            try testing.expect(e.spec_ple_input.ctx == null);
        }
    }
    for (ctxs, 0..) |c, i| {
        const e = &c.ssm_entries.?[ple_layer];
        try testing.expectEqualSlices(u32, &prev_before[i], &e.ple_prev);
        try testing.expectEqual(prev_valid_before[i], e.ple_prev_valid);
    }

    const sync_before = deferred_ple_group_syncs;
    layered.verify_fail_after_flush = 1;
    const flushed_failure = xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    layered.verify_fail_after_flush = null;
    try testing.expectError(error.InjectedGroupFlushFailure, flushed_failure);
    try testing.expectEqual(@as(u64, 1), deferred_ple_group_syncs - sync_before);
    for (ctxs, 0..) |ctx, row| {
        try testing.expectEqual(offsets_before[row], ctx.moe_seq_offset.*);
        for (ctx.cache.entries, 0..) |entry, layer| try testing.expectEqual(kv_offsets_before[row][layer], entry.offset);
        const entry = &ctx.ssm_entries.?[ple_layer];
        try testing.expectEqualSlices(u32, &prev_before[row], &entry.ple_prev);
        try testing.expectEqual(prev_valid_before[row], entry.ple_prev_valid);
        try testing.expect(ctx.ple_pending == null);
    }

    try xfm.forwardRowAxisVerify(&rows, &ctxs, &logits, &last, &all, null, null);
    defer for (0..2) |i| {
        _ = mlx.mlx_array_free(logits[i]);
        _ = mlx.mlx_array_free(last[i]);
        _ = mlx.mlx_array_free(all[i]);
    };
    for (0..2) |i| {
        const h = try qwen4ReadF32(allocator, logits[i], s);
        defer allocator.free(h);
        for (h) |x| try testing.expect(std.math.isFinite(x));
    }
    for (0..2) |i| {
        const reference = try Qwen4TestSlot.init(allocator, n_layers);
        defer reference.deinit(allocator);
        _ = mlx.mlx_array_free(try reference.forward(&xfm, prompts[i]));
        var ref_logits: [1]mlx.mlx_array = undefined;
        var ref_last: [1]mlx.mlx_array = undefined;
        var ref_all: [1]mlx.mlx_array = undefined;
        try xfm.forwardRowAxisVerify(rows[i..][0..1], &.{&reference.ctx}, &ref_logits, &ref_last, &ref_all, null, null);
        defer {
            _ = mlx.mlx_array_free(ref_logits[0]);
            _ = mlx.mlx_array_free(ref_last[0]);
            _ = mlx.mlx_array_free(ref_all[0]);
        }
        try testing.expect(try qsaArraysAllEqual(ref_logits[0], logits[i], s));
        try testing.expect(try qsaArraysAllEqual(ref_all[0], all[i], s));
    }
    std.debug.print("[mtp verify] deferred PLE: row 1 failure cleared both claims and preserved history; recovered logits and hidden equal solo\n", .{});
}

test "deferred PLE at N rows: every row's capacity is checked against its OWN width" {
    const ctx_len: usize = 7;
    var a: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    var b: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    try testing.expect(claimPleSpecCapture(&a, 9, ctx_len, true));
    try testing.expect(claimPleSpecCapture(&b, 2, ctx_len, true));
    try testing.expectEqual(@as(u32, 16), a.spec_ple_len);
    try testing.expectEqual(@as(u32, 9), b.spec_ple_len);
    try testing.expect(!claimPleSpecCapture(&a, 26, ctx_len, true));
    try testing.expectEqual(@as(u32, 0), a.spec_ple_len);
    try testing.expectEqual(@as(u32, 9), b.spec_ple_len);
    try testing.expect(!claimPleSpecCapture(&b, 2, ctx_len, false));
    try testing.expectEqual(@as(u32, 0), b.spec_ple_len);
}

// ── qwen4 PLE: the GPU arm against the host gather (synthetic table, no model) ──

/// A zeroed Trunk carrying only what `pleEmbedding` reads, over a synthetic 4-bit table.
/// With `gate` the table goes through `ple_gpu.load`, so the forced arm (`--ple-gpu` / `--no-ple-gpu`) is what is tested;
/// without it the table is wrapped directly, because `load`'s working-set gate (table plus
/// 16 GB headroom) rightly picks the host gather on a small CI runner, and these tests are
/// about the arms, not the gate. `arm(false)` hides the table buffer to run the host gather.
pub const PleArmFixture = struct {
    fx: ple_gpu.Fixture,
    st: qwen4_mod.Qwen4State,
    gpu: ?ple_gpu.Table,
    xfm_bytes: [@sizeOf(Trunk)]u8 align(@alignOf(Trunk)),
    cache_bytes: [@sizeOf(KVCache)]u8 align(@alignOf(KVCache)),
    off: usize,

    pub fn init(self: *PleArmFixture, gate: ?bool) !void {
        const hash = try qwen4_mod.NgramHash.init(1000, 3, 8, 500, 1, 1234, 0, 999);
        self.fx = try ple_gpu.writeFixture(4, hash.total_rows, 64, 32, 21);
        self.gpu = if (gate) |on| ple_gpu.load(&self.fx.table, if (on) .on else .off, 0, 0) else try ple_gpu.wrap(&self.fx.table);
        self.st = .{ .hash = hash, .table = self.fx.table, .gpu = self.gpu };
        self.xfm_bytes = @splat(0);
        self.cache_bytes = @splat(0);
        self.off = 0;
        const x = self.xfm();
        x.allocator = testing.allocator;
        x.s = mlx.gpuStream();
        x.qwen4 = &self.st;
    }

    pub fn deinit(self: *PleArmFixture) void {
        self.st.gpu = self.gpu;
        self.st.deinit();
        self.fx.td.cleanup();
    }

    pub fn xfm(self: *PleArmFixture) *Trunk {
        return @ptrCast(&self.xfm_bytes);
    }

    fn ctx(self: *PleArmFixture) ForwardCtx {
        return .{ .cache = @ptrCast(&self.cache_bytes), .moe_seq_offset = &self.off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    }

    pub fn arm(self: *PleArmFixture, on_gpu: bool) !void {
        if (on_gpu and self.gpu == null) return error.NoGpuArm;
        self.st.gpu = if (on_gpu) self.gpu else null;
    }
};

pub fn pleArmEntry() SSMCacheEntry {
    return .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
}

pub fn pleArmIds(ids: []const u32, batch: c_int) mlx.mlx_array {
    var buf: [64]i32 = undefined;
    for (ids, 0..) |v, i| buf[i] = @intCast(v);
    const shape = [_]c_int{ batch, @divExact(@as(c_int, @intCast(ids.len)), batch) };
    return mlx.mlx_array_new_data(&buf, &shape, 2, .int32);
}

fn pleArmRead(emb: mlx.mlx_array) ![]u16 {
    try mlx.check(mlx.mlx_array_eval(emb));
    const d = mlx.mlx_array_data_bfloat16(emb) orelse return error.MlxArrayDataNull;
    return testing.allocator.dupe(u16, d[0..mlx.mlx_array_size(emb)]);
}

/// One serial PLE embedding on the chosen arm, read back as bf16 bits.
fn pleArmEmbed(fx: *PleArmFixture, ctx: *ForwardCtx, entry: *SSMCacheEntry, ids: []const u32, on_gpu: bool) ![]u16 {
    try fx.arm(on_gpu);
    const arr = pleArmIds(ids, 1);
    defer _ = mlx.mlx_array_free(arr);
    const emb = try fx.xfm().pleEmbedding(ctx, arr, entry, 0, @intCast(ids.len));
    defer _ = mlx.mlx_array_free(emb);
    return pleArmRead(emb);
}

pub fn expectPleHistoryEqual(want: *const SSMCacheEntry, got: *const SSMCacheEntry) !void {
    try testing.expectEqual(want.ple_prev_valid, got.ple_prev_valid);
    try testing.expectEqualSlices(u32, &want.ple_prev, &got.ple_prev);
    try testing.expectEqual(want.spec_ple_len, got.spec_ple_len);
    try testing.expectEqualSlices(u32, want.spec_ple_tokens[0..want.spec_ple_len], got.spec_ple_tokens[0..got.spec_ple_len]);
}

test "qwen4 PLE gpu arm: prefill chunks and decode steps embed and advance history like the host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    var fx: PleArmFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    var ctx = fx.ctx();
    var host = pleArmEntry();
    var gpu = pleArmEntry();
    // A fresh sequence: stale tokens in `ple_prev` must hash as an all-eos history.
    host.ple_prev = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    gpu.ple_prev = host.ple_prev;
    var prng = std.Random.DefaultPrng.init(31);
    const r = prng.random();
    const widths = [_]usize{ 1, 37, 5, 1, 1, 64, 1 };
    var buf: [64]u32 = undefined;
    const d0 = ple_gpu.dispatches;
    for (widths) |w| {
        const ids = buf[0..w];
        for (ids) |*v| v.* = if (r.uintLessThan(u32, 8) == 0) 999 else r.uintLessThan(u32, 1000);
        const want = try pleArmEmbed(&fx, &ctx, &host, ids, false);
        defer testing.allocator.free(want);
        const got = try pleArmEmbed(&fx, &ctx, &gpu, ids, true);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u16, want, got);
        try expectPleHistoryEqual(&host, &gpu);
    }
    try testing.expectEqual(d0 + widths.len, ple_gpu.dispatches);
}

test "qwen4 PLE gpu arm: MTP rounds with partial accepts leave the host gather's history" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    var fx: PleArmFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    const x = fx.xfm();
    x.spec_capture_ssm = true;
    var ctx = fx.ctx();
    ctx.ple_defer = true;
    // host: leaf filled by the flush; settled: GPU arm, history from ids the round already
    // read (solo verify); flushed: GPU arm, the flush reads the ids (group verify, decode).
    var host = pleArmEntry();
    var settled = pleArmEntry();
    var flushed = pleArmEntry();
    var prng = std.Random.DefaultPrng.init(47);
    const r = prng.random();
    var t1: u32 = 42;
    var partial: usize = 0;
    for (0..24) |_| {
        const m = r.intRangeAtMost(usize, 1, 6);
        var buf: [7]u32 = undefined;
        buf[0] = t1;
        for (buf[1 .. 1 + m]) |*v| v.* = if (r.uintLessThan(u32, 6) == 0) 999 else r.uintLessThan(u32, 1000);
        const ids = buf[0 .. 1 + m];
        const arr = pleArmIds(ids, 1);
        defer _ = mlx.mlx_array_free(arr);
        const len: c_int = @intCast(ids.len);

        try fx.arm(false);
        const eh = try x.pleEmbedding(&ctx, arr, &host, 0, len);
        defer _ = mlx.mlx_array_free(eh);
        try x.flushDeferredPle(&ctx);
        try fx.arm(true);
        const es = try x.pleEmbedding(&ctx, arr, &settled, 0, len);
        defer _ = mlx.mlx_array_free(es);
        try testing.expect(ctx.ple_pending.?.gpu);
        try x.settleDeferredPle(&ctx, ids);
        try testing.expect(ctx.ple_pending == null);
        const ef = try x.pleEmbedding(&ctx, arr, &flushed, 0, len);
        defer _ = mlx.mlx_array_free(ef);
        try x.flushDeferredPle(&ctx);

        const want = try pleArmRead(eh);
        defer testing.allocator.free(want);
        for ([_]mlx.mlx_array{ es, ef }) |e| {
            const got = try pleArmRead(e);
            defer testing.allocator.free(got);
            try testing.expectEqualSlices(u16, want, got);
        }
        try expectPleHistoryEqual(&host, &settled);
        try expectPleHistoryEqual(&host, &flushed);

        const accepted = r.uintAtMost(u32, @intCast(m));
        if (accepted < m) {
            partial += 1;
            for ([_]*SSMCacheEntry{ &host, &settled, &flushed }) |e| plePrevAfterAccept(e, accepted, @intCast(ids.len));
        }
        try expectPleHistoryEqual(&host, &settled);
        try expectPleHistoryEqual(&host, &flushed);
        t1 = r.uintLessThan(u32, 1000);
    }
    try testing.expect(partial > 0);
}

test "qwen4 PLE gpu arm: batched and serial forwards dispatch the kernel bit-equal to host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var fx: PleArmFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    var e0_h = [_]SSMCacheEntry{pleArmEntry()};
    var e1_h = [_]SSMCacheEntry{pleArmEntry()};
    e0_h[0].ple_prev = .{ 5, 6, 0, 0, 0, 0, 0, 0 };
    e0_h[0].ple_prev_valid = true;
    e1_h[0].ple_prev = .{ 7, 999, 0, 0, 0, 0, 0, 0 };
    e1_h[0].ple_prev_valid = true;
    var s0_h = fx.ctx();
    s0_h.ssm_entries = &e0_h;
    var s1_h = fx.ctx();
    s1_h.ssm_entries = &e1_h;
    const slots_h = [_]*ForwardCtx{ &s0_h, &s1_h };
    var bctx_h = fx.ctx();
    bctx_h.batch_slots = &slots_h;
    var merged_h = pleArmEntry();

    var e0 = [_]SSMCacheEntry{pleArmEntry()};
    var e1 = [_]SSMCacheEntry{pleArmEntry()};
    e0[0].ple_prev = .{ 5, 6, 0, 0, 0, 0, 0, 0 };
    e0[0].ple_prev_valid = true;
    e1[0].ple_prev = .{ 7, 999, 0, 0, 0, 0, 0, 0 };
    e1[0].ple_prev_valid = true;
    var s0 = fx.ctx();
    s0.ssm_entries = &e0;
    var s1 = fx.ctx();
    s1.ssm_entries = &e1;
    const slots = [_]*ForwardCtx{ &s0, &s1 };
    var bctx = fx.ctx();
    bctx.batch_slots = &slots;
    var merged = pleArmEntry();

    const both = pleArmIds(&[_]u32{ 11, 12 }, 2);
    defer _ = mlx.mlx_array_free(both);

    try fx.arm(false);
    const eh = try fx.xfm().pleEmbedding(&bctx_h, both, &merged_h, 0, 1);
    defer _ = mlx.mlx_array_free(eh);
    const want = try pleArmRead(eh);
    defer testing.allocator.free(want);

    try fx.arm(true);
    const d0 = ple_gpu.dispatches;
    const eb = try fx.xfm().pleEmbedding(&bctx, both, &merged, 0, 1);
    defer _ = mlx.mlx_array_free(eb);
    try testing.expectEqual(d0 + 1, ple_gpu.dispatches);
    const got_b = try pleArmRead(eb);
    defer testing.allocator.free(got_b);
    try testing.expectEqualSlices(u16, want, got_b);
    try expectPleHistoryEqual(&e0_h[0], &e0[0]);
    try expectPleHistoryEqual(&e1_h[0], &e1[0]);

    var serial = fx.ctx();
    const got = try pleArmEmbed(&fx, &serial, &e0[0], &[_]u32{13}, true);
    defer testing.allocator.free(got);
    try testing.expectEqual(d0 + 2, ple_gpu.dispatches);
}

test "qwen4 PLE gpu arm: deferred batched forward settles history and spec capture bit-equal to host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var fx: PleArmFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    const x = fx.xfm();
    x.spec_capture_ssm = true;

    var e0_h = [_]SSMCacheEntry{pleArmEntry()};
    var e1_h = [_]SSMCacheEntry{pleArmEntry()};
    e0_h[0].ple_prev = .{ 5, 6, 0, 0, 0, 0, 0, 0 };
    e0_h[0].ple_prev_valid = true;
    e1_h[0].ple_prev = .{ 7, 999, 0, 0, 0, 0, 0, 0 };
    e1_h[0].ple_prev_valid = true;
    var s0_h = fx.ctx();
    s0_h.ssm_entries = &e0_h;
    var s1_h = fx.ctx();
    s1_h.ssm_entries = &e1_h;
    const slots_h = [_]*ForwardCtx{ &s0_h, &s1_h };
    var bctx_h = fx.ctx();
    bctx_h.batch_slots = &slots_h;
    bctx_h.ple_defer = false;
    var merged_h = pleArmEntry();

    var e0 = [_]SSMCacheEntry{pleArmEntry()};
    var e1 = [_]SSMCacheEntry{pleArmEntry()};
    e0[0].ple_prev = .{ 5, 6, 0, 0, 0, 0, 0, 0 };
    e0[0].ple_prev_valid = true;
    e1[0].ple_prev = .{ 7, 999, 0, 0, 0, 0, 0, 0 };
    e1[0].ple_prev_valid = true;
    var s0 = fx.ctx();
    s0.ssm_entries = &e0;
    var s1 = fx.ctx();
    s1.ssm_entries = &e1;
    const slots = [_]*ForwardCtx{ &s0, &s1 };
    var bctx = fx.ctx();
    bctx.batch_slots = &slots;
    bctx.ple_defer = true;
    var merged = pleArmEntry();

    const ids = pleArmIds(&[_]u32{ 11, 999, 12, 13 }, 2);
    defer _ = mlx.mlx_array_free(ids);

    try fx.arm(false);
    const eh = try x.pleEmbedding(&bctx_h, ids, &merged_h, 0, 2);
    defer _ = mlx.mlx_array_free(eh);
    const want = try pleArmRead(eh);
    defer testing.allocator.free(want);

    try fx.arm(true);
    const d0 = ple_gpu.dispatches;
    const eb = try x.pleEmbedding(&bctx, ids, &merged, 0, 2);
    defer _ = mlx.mlx_array_free(eb);
    try testing.expect(bctx.ple_pending != null and bctx.ple_pending.?.gpu);
    try testing.expectEqual(d0 + 1, ple_gpu.dispatches);
    x.spec_capture_ssm = false;
    try x.flushDeferredPle(&bctx);
    try testing.expect(bctx.ple_pending == null);

    const got = try pleArmRead(eb);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u16, want, got);
    try expectPleHistoryEqual(&e0_h[0], &e0[0]);
    try expectPleHistoryEqual(&e1_h[0], &e1[0]);
    try testing.expect(e0[0].spec_ple_len > 0);
    try testing.expect(e1[0].spec_ple_len > 0);
}

test "qwen4 PLE async prefetch matches synchronous pleEmbedding and advances history identically" {
    // Bar: PlePrefetch.start/take matches synchronous pleEmbedding bit-identically across mixed widths, keeps returned copies independent of pk reuse, and joins on mismatch.
    const a = testing.allocator;
    var fx: PleArmFixture = undefined;
    try fx.init(false);
    defer fx.deinit();
    var sync_entry = pleArmEntry();
    var async_entry = pleArmEntry();
    var ctx = fx.ctx();

    var c0_ids: [256]i32 = undefined;
    var c1_ids: [17]i32 = undefined;
    var c2_ids: [513]i32 = undefined;
    for (&c0_ids, 0..) |*v, i| v.* = @intCast((i * 3 + 2) % 128);
    for (&c1_ids, 0..) |*v, i| v.* = @intCast((i * 7 + 5) % 128);
    for (&c2_ids, 0..) |*v, i| v.* = @intCast((i * 5 + 13) % 128);
    const c0_arr = mlx.mlx_array_new_data(&c0_ids, &[_]c_int{ 1, c0_ids.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(c0_arr);
    const c1_arr = mlx.mlx_array_new_data(&c1_ids, &[_]c_int{ 1, c1_ids.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(c1_arr);
    const c2_arr = mlx.mlx_array_new_data(&c2_ids, &[_]c_int{ 1, c2_ids.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(c2_arr);

    const st = fx.xfm().qwen4.?;
    var pf = PlePrefetch.init(a, st, 0);
    defer pf.deinit();

    // Chunk 0 (256 tok): mismatch joins and clears so fallback cannot race.
    try pf.start(fx.xfm(), c0_arr, plePrevOf(&async_entry, st.hash.eos), 0, c0_ids.len, 0);
    try testing.expect((try pf.take(fx.xfm(), &async_entry, 99, c0_ids.len)) == null);
    try testing.expect(pf.thread == null and pf.cur_chunk == null);

    // Chunk 0 (256 tok) with matching take matches sync bit-for-bit.
    try pf.start(fx.xfm(), c0_arr, plePrevOf(&async_entry, st.hash.eos), 0, c0_ids.len, 0);
    const got0 = (try pf.take(fx.xfm(), &async_entry, 0, c0_ids.len)).?;
    defer _ = mlx.mlx_array_free(got0);
    const ref0 = try fx.xfm().pleEmbedding(&ctx, c0_arr, &sync_entry, 0, c0_ids.len);
    defer _ = mlx.mlx_array_free(ref0);
    const ref0_s = mlx.mlx_array_data_bfloat16(ref0).?[0..mlx.mlx_array_size(ref0)];
    const got0_s = mlx.mlx_array_data_bfloat16(got0).?[0..mlx.mlx_array_size(got0)];
    try testing.expectEqualSlices(u16, ref0_s, got0_s);
    try testing.expectEqual(sync_entry.ple_prev_valid, async_entry.ple_prev_valid);
    try testing.expectEqualSlices(u32, &sync_entry.ple_prev, &async_entry.ple_prev);

    // Chunk 1 (17 tok, below threshold): leaves no pending job and runs synchronously.
    try pf.start(fx.xfm(), c1_arr, plePrevOf(&async_entry, st.hash.eos), 1, c1_ids.len, c0_ids.len);
    try testing.expect((try pf.take(fx.xfm(), &async_entry, 1, c1_ids.len)) == null);
    const got1 = try fx.xfm().pleEmbedding(&ctx, c1_arr, &async_entry, 0, c1_ids.len);
    defer _ = mlx.mlx_array_free(got1);
    const ref1 = try fx.xfm().pleEmbedding(&ctx, c1_arr, &sync_entry, 0, c1_ids.len);
    defer _ = mlx.mlx_array_free(ref1);
    try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(ref1).?[0..mlx.mlx_array_size(ref1)], mlx.mlx_array_data_bfloat16(got1).?[0..mlx.mlx_array_size(got1)]);
    try testing.expectEqualSlices(u32, &sync_entry.ple_prev, &async_entry.ple_prev);

    // Chunk 2 (513 tok, grows buffers and chains from the short sync chunk at non-zero offset).
    try pf.start(fx.xfm(), c2_arr, plePrevOf(&async_entry, st.hash.eos), 2, c2_ids.len, c0_ids.len + c1_ids.len);
    const got2 = (try pf.take(fx.xfm(), &async_entry, 2, c2_ids.len)).?;
    defer _ = mlx.mlx_array_free(got2);
    const ref2 = try fx.xfm().pleEmbedding(&ctx, c2_arr, &sync_entry, 0, c2_ids.len);
    defer _ = mlx.mlx_array_free(ref2);
    try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(ref2).?[0..mlx.mlx_array_size(ref2)], mlx.mlx_array_data_bfloat16(got2).?[0..mlx.mlx_array_size(got2)]);
    try testing.expectEqualSlices(u32, &sync_entry.ple_prev, &async_entry.ple_prev);
    // Previously returned embedding remains untouched after pk buffer growth/overwrite.
    try testing.expectEqualSlices(u16, ref0_s, got0_s);
}

test "qwen4 PLE gpu arm: with --no-ple-gpu the load wraps no table buffer and a forward never dispatches" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var off: PleArmFixture = undefined;
    try off.init(false);
    defer off.deinit();
    try testing.expect(off.gpu == null);
    try testing.expect(!off.st.table.?.gpu_owns_map);
    var ctx = off.ctx();
    var e = pleArmEntry();
    const d0 = ple_gpu.dispatches;
    const got = try pleArmEmbed(&off, &ctx, &e, &[_]u32{ 1, 2, 3 }, false);
    defer testing.allocator.free(got);
    try testing.expectEqual(d0, ple_gpu.dispatches);

    if (!mlx.metalKernelsAvailable()) return;
    var on: PleArmFixture = undefined;
    try on.init(null);
    defer on.deinit();
    try testing.expect(on.gpu != null and on.st.table.?.gpu_owns_map);
}

test "qwen4 decode optimization: batched GPU PLE settles from known ids without an eval" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var fx: PleArmFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    const x = fx.xfm();
    var entries = [_]SSMCacheEntry{ pleArmEntry(), pleArmEntry() };
    var slots = [_]ForwardCtx{ fx.ctx(), fx.ctx() };
    for (&slots, &entries, 0..) |*slot, *e, i| {
        slot.ssm_entries = entries[i..][0..1];
        e.ple_prev_valid = true;
        e.ple_prev[1] = @intCast(i + 7);
    }
    var ctx = fx.ctx();
    ctx.batch_slots = &.{ &slots[0], &slots[1] };
    ctx.ple_defer = true;
    var merged = pleArmEntry();
    const ids = [_]u32{ 11, 999 };
    const arr = pleArmIds(&ids, 2);
    defer _ = mlx.mlx_array_free(arr);
    const emb = try x.pleEmbedding(&ctx, arr, &merged, 0, 1);
    defer _ = mlx.mlx_array_free(emb);
    x.verify_laps.ple_sync_ns = std.math.maxInt(u64);
    try flushDecodePle(x, &ctx, &ids);
    try testing.expect(ctx.ple_pending == null);
    try testing.expectEqualSlices(u32, &.{ 7, 11 }, entries[0].ple_prev[0..2]);
    try testing.expectEqualSlices(u32, &.{ 8, 999 }, entries[1].ple_prev[0..2]);
    try testing.expectEqual(std.math.maxInt(u64), x.verify_laps.ple_sync_ns);
}
