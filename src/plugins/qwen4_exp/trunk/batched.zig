//! The trunk's batched ticks: one decode row (or one verify block) per slot through ONE forward, every slot's GDN
//! state and PLE window merged into a batch-N entry (kept merged across ticks by the persistent group) and each
//! slot's QSA keys read from its own cache.
//! copied_from: engines/mlx/batched/{layered,caps}.zig, engines/mlx/ssm/group.zig (the qwen4_exp arm).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const naxAvailable = @import("../../../mlx/device.zig").naxAvailable;
const decode_fused = @import("../../../sdk/blocks/gdn/decode_fused.zig");
const log = @import("../../../sdk/util/log.zig");
const Trunk = @import("../trunk.zig").Trunk;
const ple = @import("../ple.zig");
const ForwardCtx = @import("../../../engines/mlx/forward_ctx.zig").ForwardCtx;
const SSMCacheEntry = @import("../../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const ssmFreeSpecCapture = @import("../../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const group = @import("../../../engines/mlx/ssm/group.zig");
const sliceBatchRows = @import("../../../engines/mlx/batched/layered.zig").sliceBatchRows;

var decode_logged = false;
var verify_rows_logged: c_int = 0;

/// Every slot's next token `[N, 1]` in one forward; N logits `[1, 1, V]` (and, with `hidden_rows`, each slot's
/// pre-mixer stream row) the caller owns.
pub fn forwardMoeBatchedDecode(self: *Trunk, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]mlx.mlx_array) ![]mlx.mlx_array {
    std.debug.assert(next_tokens.len == ctxs.len);
    if (!decode_logged) {
        decode_logged = true;
        log.info("[batched] gdn batched decode engaged (slots={d})\n", .{next_tokens.len});
    }
    // Token ids are non-negative int32 values. MLX copies the data before returning.
    for (next_tokens) |id| std.debug.assert(id <= std.math.maxInt(i32));
    const token_arr = mlx.mlx_array_new_data(next_tokens.ptr, &[_]c_int{ @intCast(next_tokens.len), 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(token_arr);
    var hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden);
    const logits = try self.forwardMoeBatchedRows(token_arr, ctxs, rope_offsets, next_tokens, if (hidden_rows != null) &hidden else null, null);
    defer _ = mlx.mlx_array_free(logits);
    if (hidden_rows) |out| out.* = try sliceBatchRows(self.allocator, self.s, hidden, next_tokens.len);
    return sliceBatchRows(self.allocator, self.s, logits, next_tokens.len);
}

/// A batched spec verify: `[N, S]` rows (every slot's `[t1, drafts…]`) with each recurrent row's state captured for
/// the slot's own rollback; logits `[N, S, V]`, the stream at the last row and at every row.
pub fn forwardMoeBatchedVerify(self: *Trunk, token_arr: mlx.mlx_array, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_last: *mlx.mlx_array, hidden_all: *mlx.mlx_array) !mlx.mlx_array {
    const width = mlx.getShape(token_arr)[1];
    const rows = @as(c_int, @intCast(ctxs.len)) * width;
    if (rows > verify_rows_logged) {
        verify_rows_logged = rows;
        log.info("[batched] gdn batched verify engaged (slots={d}, width={d})\n", .{ ctxs.len, width });
    }
    return self.forwardMoeBatchedRows(token_arr, ctxs, rope_offsets, null, hidden_last, hidden_all);
}

pub fn forwardMoeBatchedRows(self: *Trunk, token_arr: mlx.mlx_array, ctxs: []const *ForwardCtx, rope_offsets: []const u32, decode_ids: ?[]const u32, hidden_last: ?*mlx.mlx_array, hidden_all: ?*mlx.mlx_array) !mlx.mlx_array {
    const capture_ssm = decode_ids == null;
    self.fwd_gen +%= 1;
    const N: c_int = @intCast(ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers;

    // Per-slot RoPE offsets, each already carrying its own M-RoPE delta.
    const off_buf = try self.allocator.alloc(i32, rope_offsets.len);
    defer self.allocator.free(off_buf);
    for (rope_offsets, 0..) |o, i| {
        const d: i32 = if (ctxs[i].mrope_pos != null) ctxs[i].mrope_delta else 0;
        off_buf[i] = @as(i32, @intCast(o)) + d;
    }
    const rope_offset_arr = mlx.mlx_array_new_data(off_buf.ptr, &[_]c_int{N}, 1, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);

    // Each linear (and PLE) layer's per-slot state merged into one batch-N entry; `batchedGdnReady` gates on every
    // slot carrying it. Persistent verify keeps captures on `ssm_group.layers` until `ssmGroupFlushVerifyRollback`.
    const persist = self.persistent_group_state_override orelse true;
    if (!persist and self.ssm_group.live) {
        for (ctxs) |ctx| try self.ssmGroupRelease(ctx);
    }
    self.ssm_group.allocator = self.allocator;
    const gdn_decode = @import("../../../sdk/blocks/gdn/decode.zig");
    const seq_w = mlx.getShape(token_arr)[1];
    const fold_ready = seq_w == 1 or gdn_decode.foldProven(seq_w);
    const allow_sparse = persist and mlx.streamIsGpu(self.s) and naxAvailable() and
        decode_fused.gdnDecodeRecurEnabled() and decode_fused.gdnVerifyFoldEnabled() and
        fold_ready and seq_w >= 1 and seq_w <= gdn_decode.FOLD_MAX_SEQ and
        self.config.linear_conv_kernel_dim == 4 and self.config.linear_key_head_dim == 128 and self.config.linear_value_head_dim == 128;
    var kinds_buf: []group.SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const group.SsmMergeKind = if (persist and self.ssm_group.live and self.ssm_group.kinds.len == ml.len) self.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(group.SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const bind = try group.ssmBindTickStateWithOpts(self.allocator, self.s, &self.ssm_group, ctxs, kinds, persist, allow_sparse);
    if (persist and capture_ssm) group.ssmGroupRaisePoolCap(&self.ssm_group);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| group.ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };
    defer if (bind.deferred_rollback_idx.ctx != null) {
        _ = mlx.mlx_array_free(bind.deferred_rollback_idx);
    };
    defer if (bind.row_map.ctx != null) {
        _ = mlx.mlx_array_free(bind.row_map);
    };
    const prev_rb_idx = self.deferred_rollback_idx;
    self.deferred_rollback_idx = bind.deferred_rollback_idx;
    defer self.deferred_rollback_idx = prev_rb_idx;
    const prev_row_map = self.ssm_row_map;
    const prev_state_cap = self.ssm_state_cap;
    self.ssm_row_map = bind.row_map;
    self.ssm_state_cap = bind.state_cap;
    defer {
        self.ssm_row_map = prev_row_map;
        self.ssm_state_cap = prev_state_cap;
    }

    // `cache` and `moe_seq_offset` are never read on this path (attention reaches each slot's cache through
    // `batch_slots`, rope through the offsets array); slot 0's stand in for the non-optional fields.
    var scratch_offset: usize = rope_offsets[0];
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = hidden_last,
        .capture_hidden_all = hidden_all,
        .capture_ssm_seq = capture_ssm,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        // DSpine2/DFlash layer taps: one `[N,S,H]` per id into row 0's targets; the verify caller
        // slices each slot's row into its own `CaptureLayers` after the forward returns.
        .capture_layers = if (ctxs.len > 0) ctxs[0].capture_layers else null,
        .ple_defer = !self.hasStreamedExperts(),
    };
    // Persistent verify keeps captures on `ssm_group.layers` until `ssmGroupFlushVerifyRollback`;
    // non-persistent verify splits them into slots and frees the temporary merged captures.
    defer if (capture_ssm and !persist) {
        for (merged) |*m| ssmFreeSpecCapture(m);
    };
    errdefer if ((capture_ssm or bind.deferred_rollback_idx.ctx != null) and persist) {
        for (merged) |*m| ssmFreeSpecCapture(m);
        self.ssm_group.verify_phase = .none;
        self.ssm_group.verify_len = 0;
        @memset(&self.ssm_group.pending_rollback, -1);
    };
    const logits = self.forwardQwen4With(&bctx, token_arr) catch |e| {
        ple.discardDeferredPle(self, &bctx);
        return e;
    };
    errdefer {
        ple.discardDeferredPle(self, &bctx);
        _ = mlx.mlx_array_free(logits);
    }
    if (decode_ids) |ids| {
        try ple.flushDecodePle(self, &bctx, ids);
        try asyncEvalQsaHistory(self, ctxs, logits);
    } else if (bctx.ple_pending != null and bctx.ple_pending.?.gpu) {
        // GPU PLE already read `prev_buf` at build time: dispatch the trunk first so the
        // host token-id settle overlaps with trunk execution instead of stalling before it.
        try asyncEvalQsaHistory(self, ctxs, logits);
        try ple.flushDeferredPle(self, &bctx);
    } else {
        try ple.flushDeferredPle(self, &bctx);
        try asyncEvalQsaHistory(self, ctxs, logits);
    }

    if (persist) {
        if (!bind.reused) group.ssmBindSlotRefs(&self.ssm_group, ctxs);
        if (capture_ssm) {
            self.ssm_group.verify_phase = .captured;
            self.ssm_group.verify_len = @intCast(mlx.getShape(token_arr)[1]);
            @memset(self.ssm_group.pending_rollback[0..self.ssm_group.n], -1);
        } else if (bind.deferred_rollback_idx.ctx != null) {
            for (merged) |*m| ssmFreeSpecCapture(m);
        }
    } else {
        try group.ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    return logits;
}

/// Schedule evaluation of the per-slot QSA key ring and pooled-block updates created during
/// `forwardQwen4With`. While `kv <= budget + ratio - 1`, `qsaMaskBatched` returns a null mask so
/// `logits` has no dependency on these arrays; without an explicit eval they chain lazy graphs
/// across batched decode steps until Metal hits its 499k resource limit.
pub fn asyncEvalQsaHistory(self: *const Trunk, ctxs: []const *ForwardCtx, extra: mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (self.moe_layers, 0..) |*lw, li| {
        // Skip linear (GDN) and PLE layers: only full-attention (QSA) layers own QSA history
        // (`qsa_key_buf`, `qsa_pooled*`); PLE layers store their conv window in `entry.aux_state`,
        // which `ssm_group` merges and evaluates on its own path.
        if (lw.is_linear or lw.ple != null) continue;
        for (ctxs) |sc| {
            const entries = sc.ssm_entries orelse continue;
            if (li >= entries.len) continue;
            const e = &entries[li];
            inline for (.{ e.qsa_key_buf, e.aux_state, e.qsa_pooled_buf, e.qsa_pooled }) |arr| {
                if (arr.ctx != null) {
                    _ = mlx.mlx_vector_array_append_value(vec, arr);
                    count += 1;
                }
            }
        }
    }
    if (extra.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, extra);
        count += 1;
    }
    if (count == 0) return;
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// Can these slots take one batched tick? Every slot must carry live state on every linear layer and its PLE
/// window and token history (true after any prefill).
pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
    const ml = self.moe_layers;
    for (ctxs) |c| {
        const entries = c.ssm_entries orelse return false;
        if (entries.len != ml.len) return false;
        for (ml, 0..) |*lw, i| {
            if (lw.ple != null and (entries[i].aux_state.ctx == null or !entries[i].ple_prev_valid)) return false;
            if (!lw.is_linear) continue;
            if (!entries[i].initialized) return false;
            if (entries[i].conv_state.ctx == null or entries[i].ssm_state.ctx == null) return false;
        }
    }
    return true;
}

/// At the entry of every non-group forward: a member's live row goes back to its own entries first.
pub fn ssmGroupRelease(self: *Trunk, ctx: *ForwardCtx) !void {
    try group.ssmGroupReleaseCtx(&self.ssm_group, self.s, ctx);
}

pub fn ssmGroupDrop(self: *Trunk, entries: []SSMCacheEntry) void {
    group.ssmGroupDropMember(&self.ssm_group, entries) catch {};
}

/// One layer's per-slot recurrent state merged into a batch-N entry.
/// copied_from: engines/mlx/ssm/group.zig (`mergeSsmAcrossSlots`).
pub fn mergeSsmAcrossSlots(self: *Trunk, ctxs: []const *ForwardCtx, layer: usize) !SSMCacheEntry {
    const lw = &self.moe_layers[layer];
    return group.ssmMergeLayer(self.s, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}

/// Writes the batch-N entry `m` back to each slot's own entry at `layer`.
/// copied_from: engines/mlx/ssm/group.zig (`splitSsmToSlots`).
pub fn splitSsmToSlots(self: *Trunk, m: *const SSMCacheEntry, ctxs: []const *ForwardCtx, layer: usize) !void {
    const lw = &self.moe_layers[layer];
    try group.ssmSplitLayer(self.s, m, ctxs, layer, .{ .linear = lw.is_linear, .ple = lw.ple != null });
}
