//! DSpine2 block-drafter rounds for several greedy slots of one model at once: one
//! batched draft graph over the group's anchor rows, one merged `[N, 1+m]` verify
//! forward (layer / QSA / GDN taps ride the same forward per slot), then each slot
//! accepts its own prefix, rolls back its own KV/QSA/GDN state and commits its own
//! tap context. A slot alone ticks its solo round (`nextDspine2`).

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const io_util = @import("../../../../sdk/util/io_util.zig");
const graph = @import("graph.zig");
const model_mod = @import("model.zig");
const taps = @import("taps.zig");
const round = @import("round.zig");
const verify_mod = @import("../verify.zig");
const wiring = @import("../wiring.zig");
const scheduler_mod = @import("server_root").mlx_scheduler;
const Transformer = @import("../../transformer.zig").Transformer;
const ForwardCtx = @import("../../forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../../forward_ctx.zig").CaptureLayers;
const Generator = @import("../../generate/generator.zig").Generator;
const DrafterStepResult = @import("../drafter.zig").DrafterStepResult;
const Dspine2Model = model_mod.Dspine2Model;
const Dspine2TapCtx = taps.Dspine2TapCtx;
const QsaRoundTap = taps.QsaRoundTap;
const GdnRoundTap = taps.GdnRoundTap;
const Scheduler = @import("../../../../host/gpu_thread/scheduler.zig").Scheduler;
const Slot = @import("../../slot.zig").Slot;
const runSingleDecodeTick = scheduler_mod.decode.runSingleDecodeTick;
const loopGuardTick = scheduler_mod.loop_stop.loopGuardTick;
const finishSlot = scheduler_mod.finish.finishSlot;
const publishSpeculativeBlock = wiring.publishSpeculativeBlock;
const ssm_group = @import("../../ssm/group.zig");
const ssmHasSpecCapture = @import("../../ssm/entry.zig").ssmHasSpecCapture;

const A = mlx.mlx_array;

/// Slots one group round carries: `N * (1+m)` rows stay inside `MAX_BATCH_ROWS` (64).
pub const MAX_SLOTS: usize = 8;
const MAX_ROWS: usize = 64;
const MAX_CAPTURES: usize = 8;

/// Whether `slot` may take a DSpine2 group round: a DSpine2-only greedy request, at
/// the spec invariant, whose tap context stands at the trunk's committed anchor.
/// Everything else (sampled, pending pipeline, drained/stale tap, last budget token)
/// ticks its own path (`runSingleDecodeTick`) — correctness never depends on the group.
pub fn slotGroupable(slot: *const Slot) bool {
    return slotRejectReason(slot) == null;
}

/// The first gate that keeps `slot` out of a group round (null: groupable).
pub fn slotRejectReason(slot: *const Slot) ?[]const u8 {
    const gen = if (slot.legacy_gen) |*g| g else return "no-gen";
    if (gen.dspine2 == null or gen.dflash != null) return "not-dspine2";
    if (gen.done or gen.spec_disabled_runtime) return "done-or-disabled";
    if (wiring.slotSpecMode(slot, gen) != .dflash) return "spec-mode";
    if (verify_mod.specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return "unsupported";
    // Greedy only: the sampled accept path (probs/residual graphs, per-round draws)
    // stays on the solo round.
    if (gen.sampling.temperature > 0.01) return "sampled";
    if (gen.has_pending_logits or gen.has_pending_token) return "pending";
    if (gen.max_tokens -| gen.completion_tokens <= 1) return "budget";
    const tap_ctx = if (gen.dspine2_ctx) |*t| t else return "tap-missing";
    const xfm = slot.model.transformer orelse return "no-xfm";
    // The qwen4_exp plugin owns the trunk (`forwardRowAxisVerify` runs on it); `xfm.moe_layers`
    // is the engine-native MoE table and stays null on a plugin trunk.
    if (xfm.qwen4Trunk() == null) return "trunk";
    if (tap_ctx.committed_len != gen.ctx.moe_seq_offset.*) return "tap-lag";
    return null;
}

/// The decode tick's DSpine2 slots: one group round per model, `MAX_SLOTS` slots at a
/// time; a slot alone ticks solo.
pub fn runDspine2Groups(sch: *Scheduler, slots: []*Slot) !void {
    if (slots.len == 0) return;
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    // More than `MAX_SLOTS` slots for one model (e.g. 16 concurrent): the tick runs ONE
    // sub-group and rotates the window, so every slot drafts every other tick. Two group
    // rounds in the same tick measured ~7x a single round (their verify/pool work overlaps
    // on the shared trunk, and `ssm_group` holds one verify phase at a time).
    const R = struct {
        var off: usize = 0;
    };
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        const run = slots[start..end];
        if (run.len > MAX_SLOTS) {
            const off = R.off % run.len;
            std.mem.rotate(*Slot, run, off);
            R.off = (off + MAX_SLOTS) % run.len;
            try runGroupTick(sch, run[0..MAX_SLOTS]);
        } else {
            var g0: usize = 0;
            while (g0 < run.len) {
                const sub = run[g0..@min(run.len, g0 + MAX_SLOTS)];
                if (sub.len == 1) {
                    try runSingleDecodeTick(sch, sub[0]);
                } else {
                    try runGroupTick(sch, sub);
                }
                g0 += sub.len;
            }
        }
        start = end;
    }
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runGroupTickInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] DSpine2 group round aborted: MLX failure mid-generation ({s}) — failing these requests, the server keeps serving\n", .{@errorName(mlx_err)});
        for (group) |slot| slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runGroupTickInner(sch: *Scheduler, group: []*Slot) !void {
    const gpa = sch.allocator;
    // ── live slots: dynamic re-check of the spec invariant, else solo fallback ──
    var live: [MAX_SLOTS]*Slot = undefined;
    var gens: [MAX_SLOTS]*Generator = undefined;
    var n: usize = 0;
    for (group) |slot| {
        const gen = &slot.legacy_gen.?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        if (!slotGroupable(slot)) {
            try runSingleDecodeTick(sch, slot);
            continue;
        }
        // Solo `nextDspine2` checks the stop conditions before drafting (budget,
        // stall timeout, EOS/pad anchor); the group does the same and finishes the
        // slot instead of drafting on a stopping anchor.
        if (try gen.checkStop()) {
            finishSlot(sch, slot, gen.finish_reason);
            continue;
        }
        live[n] = slot;
        gens[n] = gen;
        n += 1;
    }
    if (n == 0) return;
    if (n == 1) return runSingleDecodeTick(sch, live[0]);

    const xfm = live[0].model.transformer.?;
    const trunk = xfm.qwen4Trunk().?;
    const s = xfm.s;
    const model: *Dspine2Model = gens[0].dspine2.?;
    const m: u32 = if (model.block_size > 1) model.block_size - 1 else 7;
    const width: c_int = @intCast(1 + m);
    // Rows one round carries (`N * width <= MAX_ROWS`): slots past the fit tick solo.
    const fit: usize = @max(1, MAX_ROWS / @as(usize, @intCast(width)));
    if (n > fit) {
        for (live[fit..n]) |slot| try runSingleDecodeTick(sch, slot);
        n = fit;
        if (n == 1) return runSingleDecodeTick(sch, live[0]);
    }

    {
        // One line per group-size change: confirms the batched round path is live.
        const S = struct {
            var last_n: usize = 0;
        };
        if (S.last_n != n) {
            S.last_n = n;
            log.info("[dspine2-group] batched round: slots={d} width={d} rows={d}\n", .{ n, width, n * @as(usize, @intCast(width)) });
        }
    }

    var taps_ptrs: [MAX_SLOTS]*const Dspine2TapCtx = undefined;
    var gens_ptrs: [MAX_SLOTS]*const Generator = undefined;
    var anchors: [MAX_SLOTS]usize = undefined;
    var kv_snaps: [MAX_SLOTS]usize = undefined;
    var t1s: [MAX_SLOTS]u32 = undefined;
    for (gens[0..n], 0..) |gen, k| {
        const tap_ctx = if (gen.dspine2_ctx) |*t| t else return error.Dspine2TapMissing;
        anchors[k] = gen.ctx.moe_seq_offset.*;
        kv_snaps[k] = gen.ctx.cache.step;
        t1s[k] = gen.next_token_id;
        taps_ptrs[k] = tap_ctx;
        gens_ptrs[k] = gen;
    }

    // ── draft: one batched draft graph over the group's anchor rows ──
    var built = round.buildInputsBatched(gpa, model, taps_ptrs[0..n], gens_ptrs[0..n], anchors[0..n], s) catch |e| {
        if (mlx.errorPending()) return e;
        log.warn("[dspine2-group] batched draft inputs unavailable ({s}); solo rounds\n", .{@errorName(e)});
        for (live[0..n]) |slot| try runSingleDecodeTick(sch, slot);
        return;
    };
    defer built.deinit(gpa);
    if (std.c.getenv("DSPINE2_GROUP_DEBUG") != null) log.info("[dspine2-group-dbg] inputs built\n", .{});
    var out = graph.draft(gpa, s, &model.pack, built.inp) catch |e| {
        if (mlx.errorPending()) return e;
        built.deinit(gpa);
        log.warn("[dspine2-group] batched draft graph failed ({s}); solo rounds\n", .{@errorName(e)});
        for (live[0..n]) |slot| try runSingleDecodeTick(sch, slot);
        return;
    };
    defer {
        if (out.tokens.ctx != null) _ = mlx.mlx_array_free(out.tokens);
        if (out.h_raw.ctx != null) _ = mlx.mlx_array_free(out.h_raw);
        if (out.cand.ctx != null) _ = mlx.mlx_array_free(out.cand);
    }
    try mlx.check(mlx.mlx_array_eval(out.tokens));
    if (std.c.getenv("DSPINE2_GROUP_DEBUG") != null) log.info("[dspine2-group-dbg] draft evaluated\n", .{});
    {
        const tsh = mlx.getShape(out.tokens);
        if (tsh.len != 2 or tsh[0] != @as(c_int, @intCast(n)) or tsh[1] != @as(c_int, @intCast(m))) return error.Dspine2DraftShape;
    }
    const tdata = mlx.mlx_array_data_int32(out.tokens) orelse return error.MlxArrayDataNull;
    var drafts_host: [MAX_SLOTS][16]u32 = undefined;
    const m_u: usize = @intCast(m);
    for (0..n) |k| {
        for (0..m_u) |j| {
            const v = tdata[k * m_u + j];
            if (v < 0) return error.Dspine2DraftShape;
            drafts_host[k][j] = @intCast(v);
        }
    }
    _ = mlx.mlx_array_free(out.tokens);
    out.tokens = .{ .ctx = null };
    built.deinit(gpa);

    // ── verify inputs: per-slot `[t1, drafts…]` `[1, 1+m]` i32 ──
    var verify_buf: [MAX_SLOTS][18]i32 = undefined;
    var rows: [MAX_SLOTS]A = @splat(.{ .ctx = null });
    var rows_made: usize = 0;
    defer for (rows[0..rows_made]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (0..n) |k| {
        verify_buf[k][0] = @intCast(t1s[k]);
        for (0..m_u) |j| verify_buf[k][1 + j] = @intCast(drafts_host[k][j]);
        rows[k] = mlx.mlx_array_new_data(&verify_buf[k], &[_]c_int{ 1, width }, 2, .int32);
        rows_made = k + 1;
    }

    // ── per-slot tap + capture sinks for the merged verify ──
    const tap_ids = model.captureIds();
    if (tap_ids.len == 0 or tap_ids.len > MAX_CAPTURES) return error.Dspine2TapShape;
    var cap_out: [MAX_SLOTS][MAX_CAPTURES]A = undefined;
    var qsa_taps: [MAX_SLOTS]QsaRoundTap = @splat(QsaRoundTap{});
    var gdn_taps: [MAX_SLOTS]GdnRoundTap = @splat(GdnRoundTap{});
    var cl_out: [MAX_SLOTS][]A = undefined;
    var cls: [MAX_SLOTS]CaptureLayers = undefined;
    var ctxs: [MAX_SLOTS]*ForwardCtx = undefined;
    var saved_cl: [MAX_SLOTS]?*CaptureLayers = undefined;
    var saved_qsa: [MAX_SLOTS]?*QsaRoundTap = undefined;
    var saved_gdn: [MAX_SLOTS]?*GdnRoundTap = undefined;
    var cap_inited: usize = 0;
    var ctxs_bound: usize = 0;
    defer {
        for (0..cap_inited) |k| {
            for (cap_out[k][0..tap_ids.len]) |a| _ = mlx.mlx_array_free(a);
        }
        for (0..ctxs_bound) |k| {
            ctxs[k].capture_layers = saved_cl[k];
            ctxs[k].dspine2_qsa = saved_qsa[k];
            ctxs[k].dspine2_gdn = saved_gdn[k];
        }
        for (0..n) |k| {
            qsa_taps[k].deinit();
            gdn_taps[k].deinit();
        }
    }
    for (0..n) |k| {
        for (0..tap_ids.len) |j| cap_out[k][j] = mlx.mlx_array_new();
        cap_inited = k + 1;
        cl_out[k] = cap_out[k][0..tap_ids.len];
        cls[k] = .{ .ids = tap_ids, .out = cl_out[k] };
        ctxs[k] = &gens[k].ctx;
        saved_cl[k] = ctxs[k].capture_layers;
        saved_qsa[k] = ctxs[k].dspine2_qsa;
        saved_gdn[k] = ctxs[k].dspine2_gdn;
        ctxs[k].capture_layers = &cls[k];
        ctxs[k].dspine2_qsa = &qsa_taps[k];
        ctxs[k].dspine2_gdn = &gdn_taps[k];
        ctxs_bound = k + 1;
    }

    // ── one merged verify forward for the whole group ──
    var out_logits: [MAX_SLOTS]A = @splat(.{ .ctx = null });
    var out_last: [MAX_SLOTS]A = @splat(.{ .ctx = null });
    var out_all: [MAX_SLOTS]A = @splat(.{ .ctx = null });
    defer for (0..n) |k| {
        if (out_logits[k].ctx != null) _ = mlx.mlx_array_free(out_logits[k]);
        if (out_last[k].ctx != null) _ = mlx.mlx_array_free(out_last[k]);
        if (out_all[k].ctx != null) _ = mlx.mlx_array_free(out_all[k]);
    };
    if (std.c.getenv("DSPINE2_GROUP_DEBUG") != null) log.info("[dspine2-group-dbg] verify start\n", .{});
    try xfm.forwardRowAxisVerify(rows[0..n], ctxs[0..n], out_logits[0..n], out_last[0..n], out_all[0..n], null, null);
    if (std.c.getenv("DSPINE2_GROUP_DEBUG") != null) log.info("[dspine2-group-dbg] verify done\n", .{});

    // ── per-slot greedy verdict on its own row's logits ──
    var accepted: [MAX_SLOTS]u32 = @splat(0);
    var next_tok: [MAX_SLOTS]u32 = @splat(0);
    for (0..n) |k| {
        var va = try verify_mod.verifyArgmax(out_logits[k], gens[k].sampling.suppress_mask, s);
        defer va.deinit();
        try mlx.check(mlx.mlx_array_eval(va.lazy()));
        const ids = try va.ids(@intCast(width));
        var raw: u32 = 0;
        while (raw < m) : (raw += 1) {
            if (@as(u32, @intCast(ids[raw])) != drafts_host[k][raw]) break;
            accepted[k] += 1;
        }
        accepted[k] = verify_mod.capAcceptedForTokenBudget(accepted[k], gens[k].completion_tokens, gens[k].max_tokens);
        next_tok[k] = @intCast(ids[accepted[k]]);
    }

    // ── per-slot commit: rollback, tap commit, bookkeeping ──
    var results: [MAX_SLOTS]DrafterStepResult = undefined;
    var done: usize = 0;
    errdefer for (results[0..done], live[0..done]) |r, slot| slot.allocator.free(r.tokens);
    for (0..n) |k| {
        const gen = gens[k];
        const slot = live[k];
        const n_commit: usize = 1 + accepted[k];
        if (accepted[k] < m) {
            try gen.ctx.cache.truncate(anchors[k] + n_commit, s);
            gen.ctx.cache.step = kv_snaps[k];
            if (gen.ctx.ssm_entries) |entries| {
                // Merged verify is persistent-group: captures sit on `ssm_group.layers`
                // (`entry.group`), with `entry.spec_state_seq` only on non-grouped entries.
                var gdn_captured = false;
                for (entries) |*e| if (ssmHasSpecCapture(e)) {
                    gdn_captured = true;
                    break;
                };
                if (!gdn_captured) return error.SpecRollbackUnavailable;
                try gen.rollbackSsmFromCapture(entries, accepted[k], @intCast(width), s);
            }
            gen.ctx.moe_seq_offset.* = anchors[k] + n_commit;
        }
        if (gen.dspine2_ctx) |*tap_ctx| {
            try tap_ctx.commit(
                cap_out[k][0..tap_ids.len],
                gdn_taps[k].rows,
                qsa_taps[k].blocks,
                qsa_taps[k].kv_len,
                anchors[k],
                n_commit,
                s,
            );
        }
        const tokens = try slot.allocator.alloc(u32, n_commit);
        tokens[0] = t1s[k];
        @memcpy(tokens[1..], drafts_host[k][0..@as(usize, accepted[k])]);
        results[k] = .{ .tokens = tokens, .accepted_tokens = accepted[k] };
        done = k + 1;

        try gen.generated_ids.append(slot.allocator, t1s[k]);
        for (drafts_host[k][0..@as(usize, accepted[k])]) |d| try gen.generated_ids.append(slot.allocator, d);
        gen.next_token_id = next_tok[k];
        gen.advanceStep(@intCast(n_commit));
        gen.dspine2_attempted += 1;
        gen.dspine2_accepted_tokens += accepted[k];
        if (gen.completion_tokens >= gen.max_tokens) {
            gen.done = true;
            gen.finish_reason = "length";
        }
        if (gen.recall) |*rd| rd.noteHead(n_commit);
    }

    // Settle the persistent group's verify captures / deferred rollbacks once every
    // slot has written its own pending rollback (`mtp_groups.settleGroupVerifyRollback`).
    if (trunk.ssm_group.hasPendingVerify()) {
        try ssm_group.ssmGroupDeferSsmRollback(s, &trunk.ssm_group);
    }

    for (live[0..n], gens[0..n], results[0..n]) |slot, gen, r| {
        defer slot.allocator.free(r.tokens);
        publishSpeculativeBlock(sch, slot, gen, r.tokens);
    }
}
