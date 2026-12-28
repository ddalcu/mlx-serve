//! The decode tick: grouping, single-slot ticks.

const std = @import("std");
const keep_awake = @import("runtime/keep_awake.zig");
const mlx = @import("../../mlx/ffi.zig");
const transformer_mod = @import("transformer.zig");
const generate_mod = @import("generate.zig");
const model_registry_mod = @import("../../host/registry/registry.zig");
const log = @import("../../sdk/util/log.zig");
const qsa_ssd_offload = @import("../../sdk/kv/qsa_ssd_offload.zig");
const Transformer = transformer_mod.Transformer;
const KVCache = transformer_mod.KVCache;
const Generator = generate_mod.Generator;
const testing = std.testing;

const runBatchedDecodeTick = @import("batching/tick.zig").runBatchedDecodeTick;
const MAX_BATCH_GROUP = @import("batching/verdict.zig").MAX_BATCH_GROUP;
const noteSerial = @import("batching/verdict.zig").noteSerial;
const groupKeepCount = @import("batching/verdict.zig").groupKeepCount;
const groupCtxMax = @import("batching/verdict.zig").groupCtxMax;
const groupPadsKv = @import("batching/verdict.zig").groupPadsKv;
const groupAttendsPerSlot = @import("batching/verdict.zig").groupAttendsPerSlot;
const batchedPadWaste = @import("batching/verdict.zig").batchedPadWaste;
const fillGroupPadWasteKvLens = @import("batching/verdict.zig").fillGroupPadWasteKvLens;
const finishSlot = @import("finish.zig").finishSlot;
const sumInflightGeneratedTokens = @import("prefill.zig").sumInflightGeneratedTokens;
const Scheduler = @import("scheduler.zig").Scheduler;
const Slot = @import("slot.zig").Slot;
const slotMtpGroupable = @import("spec/mtp_groups.zig").slotMtpGroupable;
const Planner = @import("spec/mtp_groups.zig").Planner;
const tryPlannerTick = @import("spec/mtp_groups.zig").tryPlannerTick;
const mtpCrowdThresholdFor = @import("spec/mtp_groups.zig").mtpCrowdThresholdFor;
const runMtpGroups = @import("spec/mtp_groups.zig").runMtpGroups;
const dspark_group = @import("spec/dspark_group.zig");
const native_group = @import("spec/native_group.zig");
const SpecTickMode = @import("spec/wiring.zig").SpecTickMode;
const specTickMode = @import("spec/wiring.zig").specTickMode;
const plannerOutputClock = @import("spec/wiring.zig").plannerOutputClock;
const publishSpeculativeBlock = @import("spec/wiring.zig").publishSpeculativeBlock;
const loopGuardTick = @import("loop_stop.zig").loopGuardTick;

var kv_skew_split_logged: bool = false; // one-shot log guard

/// The serial step's per-tick guards for a row joining a batched group. True = the row sits this tick out:
/// its guard spent the tick, or failed this row alone; a latched MLX error still ends the tick.
fn guardSpentTick(sch: *Scheduler, s: *Slot) !bool {
    const gen = if (s.legacy_gen) |*g| g else return false;
    return loopGuardTick(sch, s, gen) catch |e| {
        if (mlx.errorPending()) return e;
        log.err("[loop-stop] per-tick guards failed ({s}); failing this request only\n", .{@errorName(e)});
        s.markError(@errorName(e));
        return true;
    };
}

const max_frames = @import("../../abi/plugin.zig").SpeechHooks.max_frames;
var speech_group_peak = [2]usize{ 1, 1 };

/// Group speakers at the same kind of step. Text and audio have different inputs.
/// Each slot still emits its own samples and advances its own codec.
fn prepareSpeechSteps(active: []*Slot) void {
    const first = active[0].legacy_gen.?.speech.?;
    if (first.prepared != null or first.hooks.framesOf() == null) return;
    const frames = first.machine.wantsFrame();
    var group: [max_frames]*Generator = undefined;
    var owners: [max_frames]*Slot = undefined;
    var count: usize = 0;
    for (active) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else continue;
        const st = gen.speech orelse continue;
        if (st.model != first.model or st.hooks != first.hooks or st.prepared != null or
            st.machine.wantsFrame() != frames or slot.state == .errored or slot.cancelled.load(.acquire)) continue;
        owners[count] = slot;
        group[count] = gen;
        count += 1;
        if (count == group.len) break;
    }
    if (count < 2) return;
    // The forward can already have advanced some caches. Never retry these
    // rows or propagate their failure to the rest of the scheduler tick.
    var failure: ?anyerror = null;
    @import("generate/speech.zig").State.prepare(group[0..count]) catch |err| {
        failure = err;
    };
    if (mlx.errorPending()) mlx.checkErrorDecode() catch |err| {
        failure = err;
    };
    if (failure) |err| {
        log.err("[speech] grouped step failed for {d} speakers ({s})\n", .{ count, @errorName(err) });
        for (owners[0..count]) |slot| slot.markError(@errorName(err));
        return;
    }
    const peak = &speech_group_peak[@intFromBool(frames)];
    if (count > peak.* and first.prepared != null) {
        log.info("[speech] new peak for batched {s} prediction (speakers={d}, shared forward={})\n", .{ if (frames) "frame" else "text", count, first.prepared.?.forwarded });
        peak.* = count;
    }
}

pub fn runDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    keep_awake.tick(sch.io, active.len);
    if (active.len == 0) return;

    // Publish the in-flight generated-token aggregate for the gauge sampler.
    // Runs after the whole tick (all decode work + any finishSlot calls) on
    // every return path — race-free (inference thread owns these slots' fields)
    // and O(active), never per token. Finished slots are excluded, so the last
    // slot's completion drives this to 0 (live == total at rest).
    defer sch.inflight_generated_tokens.store(sumInflightGeneratedTokens(active), .monotonic);

    // Contention discipline for the spec cost model's kv term: it learns
    // from realized round times, and contention only ever ADDS time. Rather
    // than try to correct for it, a busy server simply stops sampling.
    for (active) |s| {
        if (s.legacy_gen) |*g| g.spec_cost_solo = active.len == 1;
    }

    if (Planner.enabled()) {
        for (active) |slot| if (slot.legacy_gen) |*gen| {
            gen.mtp_planner_width = null;
            gen.mtp_planner_probe = false;
            gen.mtp_planner_recovering = false;
            slot.planner_plain_transition = false;
            slot.planner_force_plain = false;
        };
        if (try tryPlannerTick(sch, active)) return;
        for (active) |slot| if (slot.legacy_gen) |*gen| {
            if (gen.mtp_planner_owned) slot.planner_force_plain = true;
        };
    }
    defer if (Planner.enabled()) for (active) |slot| {
        slot.planner_force_plain = false;
        if (slot.legacy_gen) |*gen| gen.mtp_planner_pending = false;
    };

    // Phase 3 gate: at len==1, route to legacy single-slot path. Bit-identical
    // to pre-Phase-2 behavior including PLD/drafter speculative decoding.
    // Phase A7 test hook: `MLX_SERVE_FORCE_BATCHED=1` bypasses the gate so the
    // byte-equivalence test can run the batched kernel at active.len==1 and
    // assert it matches the single-slot path token-for-token.
    if (active.len == 1 and !sch.force_batched) {
        try runSingleDecodeTick(sch, active[0]);
        return;
    }

    // active.len >= 2 (or force_batched at len==1): split into batchable +
    // non-batchable. Batchable slots share one `forwardBatchedDecode` call.
    // Non-batchable (slots running PLD/drafter, or a grammar still in its
    // reasoning phase) fall back to legacy single-slot decode this tick.
    //
    // Plan 05 Phase D: batched decode requires all participating slots to
    // share a transformer. We partition `batchable` by `slot.model` and
    // emit one batched call per model. The non-batchable bucket doesn't
    // care — each slot runs against its own `slot.model.transformer.?`.
    var batchable_buf: [MAX_BATCH_GROUP]*Slot = undefined;
    var batchable_n: usize = 0;
    var mtp_buf: [MAX_BATCH_GROUP]*Slot = undefined;
    var mtp_n: usize = 0;
    var ds_buf: [MAX_BATCH_GROUP]*Slot = undefined;
    var ds_n: usize = 0;
    var nat_buf: [MAX_BATCH_GROUP]*Slot = undefined;
    var nat_n: usize = 0;
    for (active, 0..) |s, at| {
        const why = @import("scheduler.zig").batchVerdict(sch, s);
        if (why == .ok and batchable_n < batchable_buf.len) {
            // A row runs the serial step's per-tick guards first: the loop cut, the reasoning budget, a forced tool call.
            if (try guardSpentTick(sch, s)) continue;
            batchable_buf[batchable_n] = s;
            batchable_n += 1;
        } else if (why == .spec_active and slotMtpGroupable(s) and mtp_n < mtp_buf.len) {
            mtp_buf[mtp_n] = s;
            mtp_n += 1;
        } else if (why == .spec_active and dspark_group.slotGroupable(s) and ds_n < ds_buf.len) {
            ds_buf[ds_n] = s;
            ds_n += 1;
        } else if (why == .spec_active and native_group.slotGroupable(s) and nat_n < nat_buf.len) {
            nat_buf[nat_n] = s;
            nat_n += 1;
        } else {
            // legacy single-slot for spec / grammar / overflow
            if (why == .speech) {
                if (s.state == .errored) continue;
                if (!sch.no_batched_decode and at + 1 < active.len) prepareSpeechSteps(active[at..]);
                if (s.state == .errored) continue;
            }
            noteSerial(sch, s, why);
            try runSingleDecodeTick(sch, s);
        }
    }
    // A crowded MTP group (measured past 3 slots on the 27B) beats its sub-grouped verify
    // rounds with ONE plain batched tick; those slots keep their head resumable by
    // capturing the hidden the tick forwards (`mtp_plain_tick`).
    var mtp_group_n: usize = 0;
    {
        std.sort.pdq(*Slot, mtp_buf[0..mtp_n], {}, struct {
            fn lt(_: void, a: *Slot, b: *Slot) bool {
                return @intFromPtr(a.model) < @intFromPtr(b.model);
            }
        }.lt);
        var i: usize = 0;
        while (i < mtp_n) {
            var j = i + 1;
            while (j < mtp_n and mtp_buf[j].model == mtp_buf[i].model) j += 1;
            var plain_same: usize = 0;
            for (batchable_buf[0..batchable_n]) |bs| if (bs.model == mtp_buf[i].model) {
                plain_same += 1;
            };
            if ((j - i) + plain_same >= mtpCrowdThresholdFor(mtp_buf[i]) and batchable_n + (j - i) <= batchable_buf.len) {
                for (mtp_buf[i..j]) |slot| {
                    if (try guardSpentTick(sch, slot)) continue;
                    const gen = &slot.legacy_gen.?;
                    gen.mtpDetachHead(slot.allocator, true) catch |e| {
                        slot.markError(@errorName(e));
                        continue;
                    };
                    gen.mtp_group_cap = 0;
                    slot.mtp_plain_tick = true;
                    batchable_buf[batchable_n] = slot;
                    batchable_n += 1;
                }
            } else {
                for (mtp_buf[i..j]) |slot| {
                    mtp_buf[mtp_group_n] = slot;
                    mtp_group_n += 1;
                }
            }
            i = j;
        }
    }
    try runMtpGroups(sch, mtp_buf[0..mtp_group_n]);
    try dspark_group.runDsparkGroups(sch, ds_buf[0..ds_n]);
    try native_group.runNativeGroups(sch, nat_buf[0..nat_n]);
    if (batchable_n == 0) {
        if (sch.metrics) |m| m.batched_group_size.set(0);
        return;
    }

    // Group batchable slots by model pointer (in-place partition by sort).
    // The order of slots within a model doesn't matter for batched decode;
    // we only need contiguous runs per model.
    std.sort.pdq(*Slot, batchable_buf[0..batchable_n], {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);

    var start: usize = 0;
    while (start < batchable_n) {
        var end = start + 1;
        while (end < batchable_n and batchable_buf[end].model == batchable_buf[start].model) end += 1;
        var group = batchable_buf[start..end];
        // Cap the group by padding waste: the batched kernel pads every slot's
        // KV to the longest in the group, so one long-context stream would make
        // its short neighbours build a tensor orders of magnitude bigger than
        // they need. Sort ascending by kv_len and let `batchedKvKeepCount` say
        // how many still fit; the tail decodes serially this tick.
        if (group.len >= 2 and groupPadsKv(group[0])) {
            var kv_lens: [MAX_BATCH_GROUP]u32 = undefined;
            var ctx_max: u32 = 0;
            {
                var caches_buf: [MAX_BATCH_GROUP]*const KVCache = undefined;
                for (group, 0..) |g, i| {
                    caches_buf[i] = &g.cache;
                }
                fillGroupPadWasteKvLens(caches_buf[0..group.len], group[0].model.config, 1, kv_lens[0..group.len]);
                ctx_max = groupCtxMax(caches_buf[0..group.len]);
                // Stable insertion sort, ascending, slots and lengths moving together.
                var i: usize = 1;
                while (i < group.len) : (i += 1) {
                    const slot_i = group[i];
                    const len_i = kv_lens[i];
                    var j = i;
                    while (j > 0 and kv_lens[j - 1] > len_i) : (j -= 1) {
                        group[j] = group[j - 1];
                        kv_lens[j] = kv_lens[j - 1];
                    }
                    group[j] = slot_i;
                    kv_lens[j] = len_i;
                }
            }
            var per_slot_capable = groupAttendsPerSlot(group[0]);
            if (per_slot_capable) for (group[1..]) |g| if (!groupAttendsPerSlot(g)) {
                per_slot_capable = false;
                break;
            };
            const keep = groupKeepCount(kv_lens[0..group.len], per_slot_capable, ctx_max);
            if (keep < group.len) {
                if (!kv_skew_split_logged) {
                    kv_skew_split_logged = true;
                    log.info("[batched] pad-waste cap: kept {d} of {d} slots (waste {d:.2}x, kv_len {d}..{d}), rest serial\n", .{
                        keep,
                        group.len,
                        batchedPadWaste(kv_lens[0..group.len]),
                        kv_lens[0],
                        kv_lens[group.len - 1],
                    });
                }
                for (group[keep..]) |s| {
                    noteSerial(sch, s, .pad_waste);
                    try runSingleDecodeTick(sch, s);
                }
                group = group[0..keep];
            }
        }
        // Honor force_batched even when only one slot is batchable so the
        // test hook actually exercises forwardBatchedDecode at N=1.
        if (group.len >= 2 or (sch.force_batched and group.len == 1)) {
            if (sch.metrics) |m| m.batched_group_size.set(group.len);
            try runBatchedDecodeTick(sch, group);
        } else if (group.len == 1) {
            try runSingleDecodeTick(sch, group[0]);
        }
        start = end;
    }
}

/// Checks whether `slot` has enough free disk above `floor_bytes` for its upcoming spill after
/// `extra_tokens` are appended, accounting for `reserved.*` already committed to earlier slots in
/// the same batched tick. Marks only `slot` errored on failure and returns false.
pub fn filterSlotSpillFloor(
    slot: *Slot,
    extra_tokens: usize,
    reserved: *u64,
    floor_bytes: u64,
) bool {
    if (!slot.cache.ssd_offload_enabled) return true;
    const ratio: u32 = if (slot.model.config) |c| c.indexer_compress_ratio else 0;
    if (ratio == 0) return true;
    const need = qsa_ssd_offload.pendingSpillBytes(&slot.cache, ratio, extra_tokens);
    if (need == 0) return true;
    const total = reserved.* +| need;
    if (!qsa_ssd_offload.hasSpillDiskRoomWithFloor(&slot.cache, total, floor_bytes)) {
        log.err(
            "[kv-offload-ssd] low disk space before batched step; failing this request only\n",
            .{},
        );
        slot.markError("SsdOffloadLowDiskSpace");
        return false;
    }
    reserved.* = total;
    return true;
}

pub fn runSingleDecodeTick(sch: *Scheduler, slot: *Slot) !void {
    return runSingleDecodeTickWith(sch, slot, runSingleDecodeTickInner);
}

fn runSingleDecodeTickWith(
    sch: *Scheduler,
    slot: *Slot,
    comptime inner_fn: anytype,
) !void {
    var inner_err: ?anyerror = null;
    inner_fn(sch, slot) catch |e| switch (e) {
        // A reasoning-protocol dead end is this request's failure; the tick
        // error path would fail every active slot.
        error.NoValidProtocolToken, error.InvalidProtocolTransition, error.InvalidProtocolPayload => {
            log.err("[grammar] reasoning protocol failed ({s}); failing this request only\n", .{@errorName(e)});
            slot.markError(@errorName(e));
        },
        error.SsdOffloadLowDiskSpace,
        error.SsdOffloadOpenFailed,
        error.SsdOffloadReadFailed,
        error.SsdOffloadWriteFailed,
        error.SsdOffloadUnsupportedDtype,
        => {
            log.err(
                "[kv-offload-ssd] spill I/O failed ({s}); failing this request only\n",
                .{@errorName(e)},
            );
            slot.markError(@errorName(e));
        },
        else => inner_err = e,
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] decode aborted: MLX failure mid-generation ({s}) — failing this request, the server keeps serving\n", .{@errorName(mlx_err)});
        slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| {
        if (slot.legacy_gen == null or slot.legacy_gen.?.speech == null) return e;
        log.err("[speech] speaker step failed ({s})\n", .{@errorName(e)});
        slot.markError(@errorName(e));
    }
}

fn runSingleDecodeTickInner(sch: *Scheduler, slot: *Slot) !void {
    const gen = if (slot.legacy_gen) |*g| g else {
        slot.markError("no_generator");
        return;
    };

    if (gen.speech) |st| {
        const out = try st.next(gen);
        if (out.codes.len > 0) slot.emitAudio(out.codes, out.samples, st.machine.f.sample_rate);
        if (!out.stop) slot.pushTokenWithLogprob(out.token, null);
        slot.was_pad_only = false;
        slot.completion_tokens = gen.completion_tokens;
        if (out.finished) finishSlot(sch, slot, gen.finish_reason);
        return;
    }
    if (try loopGuardTick(sch, slot, gen)) return;
    if (Planner.enabled() and slot.planner_force_plain) {
        gen.mtp_hidden_stale = true;
    }
    if (slot.model.transformer) |xfm| try xfm.ssmGroupRelease(&slot.ctx);

    // NOTE: no `!gen.spec_disabled_runtime` short-circuit here — the
    // generators handle the disabled fallback internally, and `nextPld`'s
    // disabled branch is also where the mid-request RE-ENABLE check lives
    // (bypassing it pinned PLD off for the rest of the request even when the
    // generated tail turned echo-heavy).
    const tick_mode: SpecTickMode = if (Planner.enabled() and slot.planner_force_plain) .regular else specTickMode(
        slot.enable_mtp,
        gen.mtp != null,
        slot.enable_drafter,
        gen.drafter != null,
        gen.dflash != null,
        slot.enable_pld,
        gen.pld_enabled,
        gen.dspark_enabled,
    );
    if (tick_mode == .dspark) {
        const result = try gen.nextDspark(slot.allocator);
        if (result == null) {
            finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }
    if (tick_mode == .mtp) {
        gen.mtp_group_cap = 0;
        const result = gen.nextMtp(slot.allocator) catch |e| {
            if (mlx.errorPending()) return e;
            log.err("[mtp] solo round failed ({s}); failing this request only\n", .{@errorName(e)});
            slot.markError(@errorName(e));
            return;
        };
        if (result == null) {
            finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    if (tick_mode == .drafter) {
        const result = try gen.nextDrafter(slot.allocator);
        if (result == null) {
            finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    if (tick_mode == .dflash) {
        const result = try gen.nextDflash(slot.allocator);
        if (result == null) {
            finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    if (tick_mode == .pld) {
        const result = try gen.nextPld(slot.allocator, slot.pld_draft_len, slot.pld_key_len);
        if (result == null) {
            finishSlot(sch, slot, gen.finish_reason);
            return;
        }
        defer slot.allocator.free(result.?.tokens);
        publishSpeculativeBlock(sch, slot, gen, result.?.tokens);
        return;
    }

    // Regular path. A request that never armed MTP teaches the round-cost table what a plain
    // serial token costs; `observeSerialTick` owns the drop rules and `serialCellWanted`.
    const tok_opt = try gen.next(slot.allocator);
    if (tok_opt == null) {
        finishSlot(sch, slot, gen.finish_reason);
        return;
    }
    gen.observeSerialTick();
    if (Planner.enabled()) {
        if (slot.planner_force_plain) gen.mtp_planner_plain_ticks += 1;
        plannerOutputClock(slot, gen);
    }
    const t = tok_opt.?;
    // Phase A5: capture per-token logprob. `gen.last_logprob` ownership
    // transfers into slot.logprobs_buf (gen sets the field, we null it here).
    // Published in the SAME critical section as the token so a streaming
    // reader that has been handed token i can read entry i — see
    // `pushTokenWithLogprob`.
    var lp_take: ?generate_mod.LogprobResult = null;
    if (slot.logprobs_n > 0) {
        if (gen.last_logprob) |lp| {
            lp_take = lp;
            gen.last_logprob = null;
        }
    }
    publishDecoded(slot, gen, t, lp_take);
    if (gen.done or slot.completion_tokens >= slot.max_tokens) {
        finishSlot(sch, slot, if (gen.done) gen.finish_reason else "length");
    }
}

/// Publishes a decoded token as every decode path must: the reasoning→payload boundary first when this token carries
/// it, so a streaming reader handed token i already sees its span (a constrained payload's content is cut by it), then
/// the token with its logprob entry.
pub fn publishDecoded(slot: *Slot, gen: *Generator, t: u32, lp: ?generate_mod.LogprobResult) void {
    if (gen.takeConstraintSpan()) |span| slot.publishConstraintSpan(span.token_index, span.byte_offset);
    slot.pushTokenWithLogprob(t, lp);
    if (t != 0) slot.was_pad_only = false;
    slot.completion_tokens = gen.completion_tokens;
}

// ── tests ──

fn expectSoloMtpRoundFailure(latched: ?[:0]const u8, want: []const u8) !void {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    var xfm: @import("../../plugins/qwen4_exp/trunk.zig").Trunk = undefined;
    xfm.outside = null;
    var model: model_registry_mod.LoadedModel = undefined;
    model.transformer = null;
    var gen: Generator = undefined;
    gen.penalty_counts = .{};
    gen.mtp_planner_owned = false;
    gen.speech = null;
    gen.generated_ids = .empty;
    gen.loop_guard_start = 0;
    gen.mtp = .{ .qwen4 = &xfm };
    gen.mtp_cache = .{ .qwen = undefined };
    gen.has_last_hidden = true;
    gen.drafter = null;
    gen.dflash = null;
    gen.pld_enabled = false;
    gen.dspark_enabled = false;
    gen.done = false;
    gen.sampling = .{};
    gen.logprobs_n = 1;
    var slot: Slot = undefined;
    // The tick's batch verdict reads `ctx.adapter_id`; a hand-built slot gives it the base model (0).
    var moe_seq: usize = 0;
    slot.ctx = .{
        .cache = &slot.cache,
        .moe_seq_offset = &moe_seq,
        .ssm_entries = &.{},
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    slot.io = testing.io;
    slot.allocator = testing.allocator;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.sink = null;
    slot.model = &model;
    slot.legacy_gen = gen;
    slot.enable_mtp = true;
    slot.enable_drafter = false;
    slot.enable_pld = false;
    slot.finished = false;
    slot.error_code = null;
    slot.cancelled = std.atomic.Value(bool).init(false);
    slot.completion_tokens = 0;
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.force_batched = false;
    sch.inflight_generated_tokens = std.atomic.Value(u64).init(0);
    var active = [_]*Slot{&slot};
    if (latched) |msg| mlx.latchErrorForTest(msg);
    try runDecodeTick(&sch, &active);
    defer testing.allocator.free(slot.error_code.?);
    try testing.expectEqualStrings(want, slot.error_code.?);
    try testing.expect(!mlx.errorPending());
    try testing.expect(slot.legacy_gen.?.spec_cost_solo);
    try testing.expectEqual(@as(u32, 0), slot.legacy_gen.?.mtp_group_cap);
    try testing.expectEqual(@as(u64, 0), sch.inflight_generated_tokens.load(.monotonic));
}

test "runSingleDecodeTick isolates each SSD offload error to its own slot" {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    const errs = [_]anyerror{
        error.SsdOffloadLowDiskSpace,
        error.SsdOffloadOpenFailed,
        error.SsdOffloadReadFailed,
        error.SsdOffloadWriteFailed,
        error.SsdOffloadUnsupportedDtype,
    };
    inline for (errs) |want_err| {
        const Fail = struct {
            fn step(_: *Scheduler, _: *Slot) anyerror!void {
                return want_err;
            }
        };
        var sch: Scheduler = undefined;
        var slot: Slot = undefined;
        slot.allocator = testing.allocator;
        slot.io = testing.io;
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
        slot.sink = null;
        slot.legacy_gen = null;
        slot.state = .decoding;
        slot.finished = false;
        slot.error_code = null;
        defer if (slot.error_code) |ec| testing.allocator.free(ec);

        try runSingleDecodeTickWith(&sch, &slot, Fail.step);
        try testing.expectEqual(.errored, slot.state);
        try testing.expectEqualStrings(@errorName(want_err), slot.error_code.?);
    }
    const Unrelated = struct {
        fn step(_: *Scheduler, _: *Slot) anyerror!void {
            return error.OutOfMemory;
        }
    };
    var sch: Scheduler = undefined;
    var slot: Slot = undefined;
    slot.allocator = testing.allocator;
    slot.io = testing.io;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    slot.sink = null;
    slot.legacy_gen = null;
    slot.state = .decoding;
    slot.finished = false;
    slot.error_code = null;
    try testing.expectError(
        error.OutOfMemory,
        runSingleDecodeTickWith(&sch, &slot, Unrelated.step),
    );
}

test "filterSlotSpillFloor reserves cumulative bytes and isolates only overflowing slot" {
    const builtin = @import("builtin");
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or
        comptime builtin.os.tag == .windows)
    {
        return error.SkipZigTest;
    }
    const io = @import("../../sdk/kv/qsa_ssd_io.zig");
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const saved = qsa_ssd_offload.cli().*;
    qsa_ssd_offload.cli().* = .{ .enabled = true, .tail_window = 128, .spill_min = 64 };
    defer {
        qsa_ssd_offload.cli().releaseCache();
        qsa_ssd_offload.cli().* = saved;
    }

    var cfg = std.mem.zeroes(@import("../../sdk/config/model.zig").ModelConfig);
    cfg.indexer_compress_ratio = 4;
    var model: model_registry_mod.LoadedModel = undefined;
    model.config = &cfg;

    var slot_a: Slot = undefined;
    var slot_b: Slot = undefined;
    for ([_]*Slot{ &slot_a, &slot_b }) |sl| {
        sl.allocator = ta;
        sl.io = testing.io;
        sl.out_mu = .init;
        sl.out_cond = .init;
        sl.out_event = .unset;
        sl.sink = null;
        sl.model = &model;
        sl.state = .decoding;
        sl.finished = false;
        sl.error_code = null;
        sl.cache = try KVCache.init(ta, 1);
        sl.cache.ssd_offload_enabled = true;
    }
    defer {
        slot_a.cache.deinit();
        slot_b.cache.deinit();
        if (slot_a.error_code) |ec| ta.free(ec);
        if (slot_b.error_code) |ec| ta.free(ec);
    }

    // Both slots need 128 KiB (191+1=192); after slot A passes, bump reserved so slot B overflows.
    const sh_a = [_]c_int{ 1, 2, 191, 256 };
    const buf_a = try ta.alloc(u16, 2 * 191 * 256);
    defer ta.free(buf_a);
    @memset(buf_a, 0);
    const ka = mlx.mlx_array_new_data(buf_a.ptr, &sh_a, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(ka);
    const va = mlx.mlx_array_new_data(buf_a.ptr, &sh_a, 4, .bfloat16);
    defer _ = mlx.mlx_array_free(va);
    var vwa = try slot_a.cache.update(0, ka, va, s, 0);
    vwa.deinit();
    var vwb = try slot_b.cache.update(0, ka, va, s, 0);
    vwb.deinit();

    const need_a = qsa_ssd_offload.pendingSpillBytes(&slot_a.cache, 4, 1);
    try testing.expect(need_a > 0);
    const avail_now = io.availDiskBytesPath(qsa_ssd_offload.cli().dir()).?;
    const slack: u64 = 16 << 20;
    const tight_floor = if (avail_now > need_a + slack) avail_now - need_a - slack else 0;
    var reserved: u64 = 0;
    try testing.expect(filterSlotSpillFloor(&slot_a, 1, &reserved, tight_floor));
    try testing.expectEqual(need_a, reserved);
    try testing.expect(slot_a.error_code == null);
    // Simulate earlier peers reserving enough so slot B pushes past `tight_floor`.
    reserved +|= slack * 4;
    try testing.expect(!filterSlotSpillFloor(&slot_b, 1, &reserved, tight_floor));
    try testing.expectEqual(.errored, slot_b.state);
    try testing.expectEqualStrings("SsdOffloadLowDiskSpace", slot_b.error_code.?);
    try testing.expect(slot_a.error_code == null);
}

test "a failed solo MTP round fails only its own request" {
    try expectSoloMtpRoundFailure(null, "SpecDecodeUnsupported");
}

test "a GPU memory failure in a solo MTP round still reaches its request as OutOfMemory" {
    try expectSoloMtpRoundFailure("[malloc] Unable to allocate 8589934592 bytes.", "OutOfMemory");
}

test "speech failures leave unrelated speakers running in the same tick" {
    const abi = @import("../../abi/plugin.zig");
    const speech = @import("generate/speech.zig");
    const Fake = struct {
        fn batch(_: *anyopaque, _: abi.Span(abi.SpeechFrame)) callconv(.c) abi.Verdict {
            return .refuse(.failed, "test batch failure");
        }
        fn single(_: *anyopaque, _: abi.Array, _: *const abi.SpeechSampling, _: abi.Span(u32), _: [*]u32) callconv(.c) abi.Verdict {
            return .refuse(.failed, "test single failure");
        }
        const hooks: abi.SpeechHooks = .{ .frame = single, .frames = batch, .frame_rows = undefined, .codec_open = undefined, .codec_push = undefined, .codec_close = undefined };
    };
    var model: model_registry_mod.LoadedModel = undefined;
    model.engine = null;
    model.transformer = null;
    model.prefix_cache = null;
    var cfg: @import("../../sdk/config/model.zig").ModelConfig = .{};
    cfg.num_hidden_layers = 0;
    var xfm: Transformer = undefined;
    xfm.allocator = testing.allocator;
    xfm.s = .{ .ctx = null };
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.force_batched = false;
    sch.no_batched_decode = false;
    sch.metrics = null;
    sch.inflight_generated_tokens = .init(0);
    var active: [3]*Slot = undefined;
    var states: [3]speech.State = undefined;
    var count: usize = 0;
    defer for (active[0..count], states[0..count]) |s, *st| {
        st.text_window.deinit(st.a);
        s.legacy_gen = null;
        s.deinit();
    };
    for (&active, &states) |*ptr, *st| {
        const s = try Slot.init(testing.allocator, testing.io, &cfg, .{ .model = &model, .prompt_ids = &.{7}, .sampling = .{}, .eos_token_ids = &.{}, .max_tokens = 12 }, .dense);
        ptr.* = s;
        count += 1;
        st.* = .{ .a = testing.allocator, .hooks = &Fake.hooks, .model = &model, .machine = speech.Machine.init(.{ .codebooks = 1 }, 7, .audio), .how = .{}, .order = &.{}, .mask = .{ .ctx = null } };
        s.serial_reason_logged = true;
        var gen: Generator = undefined;
        gen.xfm = &xfm;
        gen.speech = st;
        gen.last_hidden = .{ .ctx = null };
        gen.step = 0;
        gen.completion_tokens = 0;
        gen.last_cache_clear_step = 0;
        gen.max_tokens = 12;
        gen.mtp_planner_owned = false;
        s.legacy_gen = gen;
    }
    // The middle caller has a word ready. Only the outer two share a failing frame step.
    states[1].machine.mode = .text;
    states[1].prepared = .{ .slot = .{ .text = .{ .token = 54, .eos = false } }, .forwarded = true };
    try runDecodeTick(&sch, &active);
    for ([_]usize{ 0, 2 }) |i| try testing.expectEqualStrings("SpeechHookFailed", active[i].error_code.?);
    try testing.expect(active[1].error_code == null and active[1].completion_tokens == 1);
    states[1].machine.mode = .audio;
    try runDecodeTick(&sch, active[1..2]);
    try testing.expectEqualStrings("SpeechHookFailed", active[1].error_code.?);
}

test "a batched row whose per-tick guard fails errors alone and the tick returns" {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    try testing.expect(!mlx.errorPending());
    var cfg = std.mem.zeroes(@import("../../sdk/config/model.zig").ModelConfig);
    var model: model_registry_mod.LoadedModel = undefined;
    model.transformer = null;
    model.config = &cfg;
    // A reasoning budget already due: the guard's forced commit allocates first and fails.
    var bound: generate_mod.ThinkBound = .{ .budget = 0, .opener_id = null, .closer_id = 9, .forced = &.{ 7, 9 }, .in_think = true };
    var gen: Generator = undefined;
    gen.penalty_counts = .{};
    gen.mtp_planner_owned = false;
    gen.speech = null;
    gen.spec_disabled_runtime = true;
    gen.mtp_adaptive.sticky_serial = false;
    gen.generated_ids = .empty;
    gen.loop_guard_start = 0;
    gen.sampling = .{};
    gen.sampling.think_bound = &bound;
    gen.completion_tokens = 0;
    gen.max_tokens = 100;
    gen.has_pending_token = false;
    gen.has_pending_logits = false;
    gen.next_token_id = 0;
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var slot: Slot = undefined;
    // The tick's batch verdict reads `ctx.adapter_id`; a hand-built slot gives it the base model (0).
    var moe_seq: usize = 0;
    slot.ctx = .{
        .cache = &slot.cache,
        .moe_seq_offset = &moe_seq,
        .ssm_entries = &.{},
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    slot.allocator = failing.allocator();
    slot.io = testing.io;
    slot.model = &model;
    slot.legacy_gen = gen;
    slot.sampling = .{};
    slot.logprobs_n = 0;
    slot.eos_token_ids = &.{};
    slot.loop_guard_seen = 0;
    slot.finished = false;
    slot.error_code = null;
    slot.cancelled = std.atomic.Value(bool).init(false);
    slot.completion_tokens = 0;
    slot.sink = null;
    slot.out_mu = .init;
    slot.out_cond = .init;
    slot.out_event = .unset;
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.force_batched = true;
    sch.metrics = null;
    sch.inflight_generated_tokens = std.atomic.Value(u64).init(0);
    var active = [_]*Slot{&slot};
    try runDecodeTick(&sch, &active);
    try testing.expectEqual(.errored, slot.state);
}

test "a crowded MTP row runs the per-tick guards before it joins the batched tick" {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    try testing.expect(!mlx.errorPending());
    var cfg = std.mem.zeroes(@import("../../sdk/config/model.zig").ModelConfig);
    cfg.full_attention_interval = 4;
    // One recurrent layer and no per-slot state: the batched merge is never ready, so the tick decodes rows serially.
    var layers: [1]@import("layer_weights.zig").MoeLayerWeights = undefined;
    layers[0].is_linear = true;
    layers[0].ple = null;
    layers[0].mlp = .{ .dense = undefined };
    var xfm: Transformer = undefined;
    xfm.config = cfg;
    xfm.plugin = null;
    xfm.moe_layers = &layers;
    var model: model_registry_mod.LoadedModel = undefined;
    model.transformer = &xfm;
    model.config = &cfg;
    var trunk: @import("../../plugins/qwen4_exp/trunk.zig").Trunk = undefined;
    var bounds: [MAX_BATCH_GROUP]generate_mod.ThinkBound = undefined;
    var failing: [MAX_BATCH_GROUP]testing.FailingAllocator = undefined;
    var slots: [MAX_BATCH_GROUP]Slot = undefined;
    var active: [MAX_BATCH_GROUP]*Slot = undefined;
    slots[0].model = &model;
    const n = mtpCrowdThresholdFor(&slots[0]);
    try testing.expect(n <= MAX_BATCH_GROUP);
    var moe_seqs: [MAX_BATCH_GROUP]usize = @splat(0);
    for (slots[0..n], bounds[0..n], failing[0..n], active[0..n], 0..) |*slot, *bound, *fa, *a, i| {
        // A reasoning budget already due: the guard's forced commit allocates first and fails.
        bound.* = .{ .budget = 0, .opener_id = null, .closer_id = 9, .forced = &.{ 7, 9 }, .in_think = true };
        fa.* = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        var gen: Generator = undefined;
        gen.penalty_counts = .{};
        gen.mtp_planner_owned = false;
        gen.speech = null;
        gen.spec_disabled_runtime = false;
        gen.mtp_adaptive.sticky_serial = false;
        gen.mtp = .{ .qwen4 = &trunk };
        gen.mtp_cache = .{ .qwen = undefined };
        gen.mtp_pre_draft = null;
        gen.mtp_hist_stash = null;
        gen.has_last_hidden = true;
        gen.mtp_serial_left = 0;
        gen.mtp_serial_exit = .none;
        gen.ctx.ssm_entries = &.{};
        gen.drafter = null;
        gen.dflash = null;
        gen.pld_enabled = false;
        gen.dspark_enabled = false;
        gen.generated_ids = .empty;
        gen.loop_guard_start = 0;
        gen.sampling = .{};
        gen.sampling.think_bound = bound;
        gen.completion_tokens = 0;
        gen.max_tokens = 100;
        gen.has_pending_token = false;
        gen.has_pending_logits = false;
        gen.next_token_id = 0;
        slot.allocator = fa.allocator();
        slot.io = testing.io;
        slot.model = &model;
        slot.legacy_gen = gen;
        slot.enable_mtp = true;
        slot.allow_batch_mtp = true;
        slot.enable_drafter = false;
        slot.enable_pld = false;
        slot.sampling = .{};
        slot.logprobs_n = 0;
        slot.eos_token_ids = &.{};
        slot.loop_guard_seen = 0;
        slot.finished = false;
        slot.error_code = null;
        slot.cancelled = std.atomic.Value(bool).init(false);
        slot.completion_tokens = 0;
        slot.sink = null;
        slot.out_mu = .init;
        slot.out_cond = .init;
        slot.out_event = .unset;
        slot.cache.step = 0;
        // Same reason as above: the tick's batch verdict reads `ctx.adapter_id`.
        slot.ctx = .{
            .cache = &slot.cache,
            .moe_seq_offset = &moe_seqs[i],
            .ssm_entries = &.{},
            .capture_hidden = null,
            .vision_embeddings = null,
        };
        a.* = slot;
    }
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.force_batched = false;
    sch.metrics = null;
    sch.inflight_generated_tokens = std.atomic.Value(u64).init(0);
    try runDecodeTick(&sch, active[0..n]);
    for (slots[0..n], bounds[0..n]) |*slot, *bound| {
        try testing.expect(bound.fired);
        try testing.expectEqual(.errored, slot.state);
    }
}
