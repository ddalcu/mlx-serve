//! One chat pass of the inference loop: admission, prefill, decode, live KV residency.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const err_name = @import("../../sdk/util/err_name.zig");
const transformer_mod = @import("transformer.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const metrics_mod = @import("../../host/metrics/metrics.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const sleep_inhibit = @import("runtime/sleep_inhibit.zig");
const keep_awake = @import("runtime/keep_awake.zig");
const testing = std.testing;

const slotHoldsForMemory = @import("admission/pending.zig").slotHoldsForMemory;
const releasePromise = @import("admission/pending.zig").releasePromise;
const AdmitCand = @import("admission/pending.zig").AdmitCand;
const admitPendingTick = @import("admission/pending.zig").admitPendingTick;
const slotSingleFlight = @import("batching/verdict.zig").slotSingleFlight;
const BUDGET_REVISE_WINDOW_NS = @import("cache/budget.zig").BUDGET_REVISE_WINDOW_NS;
const reviseHotCacheBudgets = @import("cache/budget.zig").reviseHotCacheBudgets;
const reclaimSqueezedCache = @import("cache/budget.zig").reclaimSqueezedCache;
const flushOwedDiskSlices = @import("cache/budget.zig").flushOwedDiskSlices;
const noteIdle = @import("cache/budget.zig").noteIdle;
const followMemoryPressure = @import("cache/budget.zig").followMemoryPressure;
const holdsSleepWhileParked = @import("cache/budget.zig").holdsSleepWhileParked;
const runDecodeTick = @import("decode.zig").runDecodeTick;
const finishSlot = @import("finish.zig").finishSlot;
const runPrefill = @import("prefill.zig").runPrefill;
const sumInflightGeneratedTokens = @import("prefill.zig").sumInflightGeneratedTokens;
const prefillDecodeShare = @import("prefill_interleave.zig").prefillDecodeShare;
const specYieldTick = @import("prefill_interleave.zig").specYieldTick;
const orderByTail = @import("prefill_interleave.zig").orderByTail;
const emptySlotCache = @import("prefill_interleave.zig").emptySlotCache;
const slotUncachedTail = @import("prefill_interleave.zig").slotUncachedTail;
const interleaveDecodeTick = @import("prefill_interleave.zig").interleaveDecodeTick;
const Scheduler = @import("scheduler.zig").Scheduler;
const promiseMaterialized = @import("scheduler/params.zig").promiseMaterialized;
const Slot = @import("slot.zig").Slot;
const prefill_rows = @import("batched/prefill_rows.zig");
const MAX_BATCH_ROWS = @import("batched/layered.zig").MAX_BATCH_ROWS;
const publishFirstToken = @import("spec/wiring.zig").publishFirstToken;
const hasWorkPendingLocked = @import("runtime/loop.zig").hasWorkPendingLocked;
const warm_requests = @import("warm_requests.zig");
const drainSideQueues = @import("runtime/loop.zig").drainSideQueues;

/// Caller holds queue_mu. Recheck arrivals under the lock before the short, wakeable retry wait.
fn waitForDiskRetryLocked(sch: *Scheduler, ms: u32) void {
    if (hasWorkPendingLocked(sch) or sch.shutdown.load(.acquire)) return;
    sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, .{ .duration = .{ .raw = .fromMilliseconds(ms), .clock = .boot } }) catch {};
}

/// Caller holds queue_mu. Idle: follow memory pressure and land owed SSD slices before parking, so a later commit
/// rarely finds one. While a cache can follow the pressure level, park only until its next reading.
fn waitForWorkLocked(sch: *Scheduler) void {
    var disk_owed = true;
    while (!hasWorkPendingLocked(sch) and !sch.shutdown.load(.acquire)) {
        sch.queue_mu.unlock(sch.io);
        const wake_ms = followMemoryPressure(sch);
        const flushed: prefix_cache_mod.FlushResult = if (disk_owed) flushOwedDiskSlices(sch) else .done;
        if (flushed == .done) noteIdle(sch);
        sch.queue_mu.lockUncancelable(sch.io);
        if (hasWorkPendingLocked(sch) or sch.shutdown.load(.acquire)) break;
        disk_owed = flushed != .done;
        switch (flushed) {
            .busy => waitForDiskRetryLocked(sch, 10),
            // A tip inside its quiet period is written later: look again once a second, or at the next request.
            .quiet => waitForDiskRetryLocked(sch, 1000),
            .progress => {},
            .done => parkLocked(sch, wake_ms),
        }
    }
}

fn parkLocked(sch: *Scheduler, wake_ms: ?u32) void {
    if (hasWorkPendingLocked(sch) or sch.shutdown.load(.acquire)) return;
    // No later tick runs while parked, so release here.
    sleep_inhibit.setActive(holdsSleepWhileParked(sch));
    keep_awake.park(sch.io);
    if (wake_ms) |ms| return waitForDiskRetryLocked(sch, ms);
    sch.queue_cond.waitUncancelable(sch.io, &sch.queue_mu);
}

const ChatPassMode = enum { main, yield };
pub const ChatPassResult = enum { shutdown, idle, ran };

/// What became of a slot `prefillAdmitted` took through admission and prefill.
pub const AdmitOutcome = enum {
    /// Prefilled and appended to `decoding`.
    decoding,
    /// Finished before or during its prefill (cancelled).
    finished,
    /// Failed; the slot carries the error.
    errored,
    /// Does not fit beside live requests yet: the caller puts it back in `pending`.
    held,
    /// After the hot-cache restore the uncached tail is over the slot's boundary limit.
    tail_too_large,
};

/// One admitted slot's cancelled check, memory hold, prefill (with the one QSA-gap retry), first-token
/// publish and move into `decoding`. The caller holds the slot's `in_pass`.
pub fn prefillAdmitted(sch: *Scheduler, slot: *Slot) AdmitOutcome {
    const outcome = admitAndPrefill(sch, slot);
    // Only a slot in `decoding` reaches the cull that releases its promise; a requeued one is billed again.
    if (outcome != .decoding) releasePromise(sch, slot);
    return outcome;
}

fn admitAndPrefill(sch: *Scheduler, slot: *Slot) AdmitOutcome {
    if (slot.cancelled.load(.acquire)) {
        // finishSlot (not raw markFinished) so the metrics sink
        // counts the cancellation; safe pre-prefill — commit
        // no-ops with legacy_gen==null.
        finishSlot(sch, slot, "cancelled");
        return .finished;
    }
    if (slotHoldsForMemory(sch, slot)) return .held;
    var prefill_sw = io_util.Stopwatch.init(sch.io);
    var qsa_gap_retried = false;
    prefill: while (true) {
        runPrefill(sch, slot) catch |err| {
            if (err == error.Cancelled) {
                log.info("[scheduler] prefill aborted: client disconnected\n", .{});
                finishSlot(sch, slot, "cancelled");
                return .finished;
            }
            if (err == error.BoundaryTailTooLarge) return .tail_too_large;
            if (err == error.PrefillHeldForMemory) {
                emptySlotCache(slot);
                if (slot.legacy_gen) |*g| {
                    g.deinit(slot.allocator);
                    slot.legacy_gen = null;
                }
                return .held;
            }
            if (err == error.QsaHistoryGap and !qsa_gap_retried) {
                if (slot.prefix_cache) |hc| _ = prefix_cache_mod.HotPrefixCache.dropQsaGapEntry(hc);
                emptySlotCache(slot);
                if (slot.legacy_gen) |*g| {
                    g.deinit(slot.allocator);
                    slot.legacy_gen = null;
                }
                slot.skip_prefix_cache = true;
                log.warn("[hot-cache] restored entry failed the QSA history check — dropped, cold prefill\n", .{});
                qsa_gap_retried = true;
                continue :prefill;
            }
            log.err("[scheduler] prefill failed for slot: {s}\n", .{@errorName(err)});
            // The overflow 400 names both numbers: the prompt and the served context it ran past.
            if (err == error.PromptPastServedContext) {
                if (slot.model.config) |c| slot.refused_bill = .{ slot.full_prompt.len, @import("admission/context.zig").getEffectiveContextLength(c) };
            }
            slot.markError(@errorName(err));
            return .errored;
        };
        break :prefill;
    }
    if (slot.state == .errored or slot.cancelled.load(.acquire)) return .errored;
    slot.prefill_ns = prefill_sw.read() -| slot.prefill_interleaved_ns;
    slot.emitPrefilled();
    publishFirstToken(slot);
    if (slot.prefill_interleaved_ns > 0) log.debug("[interleave] prefill {d} ms, hosted decode {d} ms\n", .{
        slot.prefill_ns / std.time.ns_per_ms, slot.prefill_interleaved_ns / std.time.ns_per_ms,
    });
    // Exact time-to-first-token: elapsed from request arrival
    // (Slot.init, pre-queue-wait) to prefill completion. Captured
    // here rather than derived by subtraction in finishSlot, so a
    // slot that finishes mid-tick can't skew it (metrics TTFT fix).
    slot.first_token_ns = @intCast(slot.request_start_ts.untilNow(sch.io, .boot).nanoseconds);
    sch.queue_mu.lockUncancelable(sch.io);
    sch.decoding.append(sch.allocator, slot) catch |err| {
        sch.queue_mu.unlock(sch.io);
        slot.markError(@errorName(err));
        return .errored;
    };
    sch.queue_mu.unlock(sch.io);
    return .decoding;
}

/// A slot held this long stops what would start beside it: the live set drains and it runs.
const HELD_DRAIN_AFTER_NS: u64 = 10 * std.time.ns_per_s;

/// Re-orders `rem` so the next eligible batched-prefill wave leads it; returns the wave's
/// row count (`< GROUP_MIN_ROWS` means no further batched wave) and writes its total tokens.
fn nextPrefillWave(sch: *Scheduler, rem: []*Slot, tokens_out: *usize) usize {
    tokens_out.* = 0;
    if (rem.len < prefill_rows.GROUP_MIN_ROWS) return 0;
    var facts: [MAX_BATCH_ROWS]prefill_rows.Fact = undefined;
    var order: [MAX_BATCH_ROWS]usize = undefined;
    const m = @min(rem.len, MAX_BATCH_ROWS);
    for (rem[0..m], 0..) |s, i| facts[i] = prefill_rows.factOf(s, sch.no_batched_decode);
    const wave_n = prefill_rows.groupOrder(facts[0..m], order[0..m]);
    if (wave_n < prefill_rows.GROUP_MIN_ROWS) return 0;
    var sorted: [MAX_BATCH_ROWS]*Slot = undefined;
    for (order[0..m], 0..) |src, i| sorted[i] = rem[src];
    for (order[0..wave_n]) |src| tokens_out.* += facts[src].tail;
    @memcpy(rem[0..m], sorted[0..m]);
    return wave_n;
}

/// Prefills an admitted batch in order; each slot holds `in_pass` and is listed in `sch.prefilling`.
/// A slot held for memory goes back to `pending` and the rest are still tried: each is billed on its
/// own, and the batch is sorted by uncached tail while the bill is cold. A slot held `drain_after_ns`
/// takes the rest back with it, so it cannot be starved. The first `n_group` slots of `buf[0..len]`, with what joins
/// them from `pending` up to `GROUP_MIN_ROWS`, prefill as one batched prefill when that many (`batched/prefill_rows.zig`),
/// taking in the requests that `joins` admits from `pending` while it is open. When `next_wave` is non-null, remaining
/// eligible slots exceeding `GROUP_MAX_TOKENS` form subsequent batched waves rather than falling back to serial prefills.
/// Returns whether any slot advanced.
fn prefillBatch(sch: *Scheduler, buf: []*Slot, len: usize, comptime prefill: fn (*Scheduler, *Slot) AdmitOutcome, comptime joins: fn (*Scheduler, *Slot, *Slot, *usize, usize) bool, comptime next_wave: ?fn (*Scheduler, []*Slot, *usize) usize, drain_after_ns: u64, n_group: usize, group_tokens: usize) bool {
    defer {
        sch.queue_mu.lockUncancelable(sch.io);
        sch.prefilling_from = 0;
        sch.n_prefilling = 0;
        sch.queue_mu.unlock(sch.io);
    }
    var run: BatchRun = .{ .sch = sch, .buf = buf, .len = len, .prefill = &prefill, .joins = &joins, .drain_after_ns = drain_after_ns, .group_start = 0, .n_group = n_group, .group_tokens = group_tokens, .end = n_group };
    var wave_n = n_group;
    var wave_tokens = group_tokens;
    while (wave_n > 0) {
        const wave_start = run.next;
        run.group_start = wave_start;
        run.n_group = wave_start + wave_n;
        run.group_tokens = wave_tokens;
        run.end = run.n_group;
        var ran_joint = false;
        {
            var group: prefill_rows.Group = .{ .members = buf[wave_start..run.n_group], .rest = BatchRun.resume_, .rest_ctx = &run };
            defer group.deinit();
            run.group = &group;
            while (run.groupLen() < prefill_rows.GROUP_MIN_ROWS and run.recruit()) {}
            if (run.groupLen() >= prefill_rows.GROUP_MIN_ROWS) {
                prefill_rows.active = &group;
                defer prefill_rows.active = null;
                run.go();
                ran_joint = group.done and group.n >= 2;
            } else {
                run.n_group = wave_start;
                run.group = null;
                break;
            }
            run.group = null;
        }
        // Batched-prefill rows skip per-chunk `mlx_clear_cache` (`generate/init.zig`), so return
        // the wave's freed activation/span pool before the next wave or decode allocates on top.
        // Wave 1 rows already emitted their first token above; running subsequent waves directly
        // avoids a mid-burst batched decode tick (which builds `ssm_group` / decode scratch before
        // Wave 2 prefill, spiking peak memory and slowing Wave 2).
        if (ran_joint) _ = mlx.mlx_clear_cache();
        if (run.next >= run.len) break;
        if (next_wave) |pickWave| {
            wave_tokens = 0;
            wave_n = pickWave(sch, buf[run.next..run.len], &wave_tokens);
            if (wave_n >= prefill_rows.GROUP_MIN_ROWS) {
                sch.queue_mu.lockUncancelable(sch.io);
                @memcpy(sch.prefilling[run.next..run.len], buf[run.next..run.len]);
                sch.queue_mu.unlock(sch.io);
            } else wave_n = 0;
        } else wave_n = 0;
    }
    run.end = run.len;
    run.go();
    return run.ran;
}

/// Whether a pending `slot` joins the batched prefill `lead` opened.
fn joinsGroup(sch: *Scheduler, lead: *Slot, slot: *Slot, cur_tokens: *usize, cur_rows: usize) bool {
    if (slot.cancelled.load(.acquire) or slotSingleFlight(sch.no_batched_decode, slot) or warm_requests.liveSlot(sch) != null) return false;
    const f = prefill_rows.factOf(slot, sch.no_batched_decode);
    if (!f.eligible or f.model != @intFromPtr(lead.model)) return false;
    if (cur_rows >= prefill_rows.GROUP_MIN_ROWS and cur_tokens.* + f.tail > prefill_rows.GROUP_MAX_TOKENS) return false;
    cur_tokens.* += f.tail;
    return true;
}

/// The slots of one admitted batch, prefilled from `next` up to `end`. A batched prefill's slot resumes it from
/// inside its own prefill, so every member reaches the joint forward before any finishes.
const BatchRun = struct {
    sch: *Scheduler,
    buf: []*Slot,
    len: usize,
    prefill: *const fn (*Scheduler, *Slot) AdmitOutcome,
    joins: *const fn (*Scheduler, *Slot, *Slot, *usize, usize) bool,
    drain_after_ns: u64,
    group_start: usize = 0,
    n_group: usize,
    group_tokens: usize = 0,
    end: usize,
    group: ?*prefill_rows.Group = null,
    next: usize = 0,
    n_held: usize = 0,
    ran: bool = false,

    fn groupLen(run: *const BatchRun) usize {
        return run.n_group - run.group_start;
    }

    fn resume_(p: *anyopaque) void {
        @as(*BatchRun, @ptrCast(@alignCast(p))).go();
    }

    fn go(run: *BatchRun) void {
        while (true) {
            while (run.next < run.end) {
                const pi = run.next;
                run.next += 1;
                run.one(pi);
            }
            if (!run.recruit()) return;
        }
    }

    /// A group still open takes the first request that joins it from `pending` (no wait: what arrived while its
    /// members got ready), as the group's last member, listed in `sch.prefilling` like the rest.
    fn recruit(run: *BatchRun) bool {
        const g = run.group orelse return false;
        if (g.done or run.groupLen() == MAX_BATCH_ROWS or run.len == run.buf.len) return false;
        const sch = run.sch;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        // Past the slots this pass held back, which head `pending`.
        const from = @min(run.n_held, sch.pending.items.len);
        const i = for (sch.pending.items[from..], from..) |s, i| {
            if (run.joins(sch, run.buf[run.group_start], s, &run.group_tokens, run.groupLen())) break i;
        } else return false;
        const slot = sch.pending.orderedRemove(i);
        _ = slot.in_pass.fetchAdd(1, .acq_rel);
        const at = run.n_group;
        std.mem.copyBackwards(*Slot, run.buf[at + 1 .. run.len + 1], run.buf[at..run.len]);
        run.buf[at] = slot;
        run.len += 1;
        @memcpy(sch.prefilling[at..run.len], run.buf[at..run.len]);
        sch.n_prefilling = run.len;
        run.n_group += 1;
        run.end = run.n_group;
        g.members = run.buf[run.group_start..run.n_group];
        return true;
    }

    fn one(run: *BatchRun, pi: usize) void {
        const sch = run.sch;
        const batch = run.buf[0..run.len];
        const slot = batch[pi];
        defer _ = slot.in_pass.fetchSub(1, .acq_rel);
        // Unlisted BEFORE its pass ends: `complete()` (which may free the slot) waits on
        // `in_pass`, so a listed slot is always alive for `cancelAllInFlight`.
        defer {
            sch.queue_mu.lockUncancelable(sch.io);
            sch.prefilling_from = @max(sch.prefilling_from, pi + 1);
            sch.queue_mu.unlock(sch.io);
        }
        // Between the slots of one admitted batch, tick the streams
        // that just started decoding — a single-chunk prefill exposes
        // no chunk-boundary yield, so without this every slot's first
        // token waits for the LAST slot's prefill (the TTFT
        // staircase collapse). A batched prefill's members forward together instead.
        if (pi > 0 and pi >= run.n_group) _ = interleaveDecodeTick(sch);
        switch (run.prefill(sch, slot)) {
            .held => {
                if (slot.held_sw == null) slot.held_sw = io_util.Stopwatch.init(sch.io);
                const drain = slot.held_sw.?.read() >= run.drain_after_ns;
                // Back to `pending` ahead of what was queued, in batch order. An earlier held slot may have
                // left `pending` since (its client went, or a boundary admitted it), so the index is clamped.
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                const back = if (drain) batch[pi..] else batch[pi .. pi + 1];
                sch.prefilling_from = pi + back.len; // back in `pending`, which `cancelAllInFlight` walks
                const at = @min(run.n_held, sch.pending.items.len);
                sch.pending.insertSlice(sch.allocator, at, back) catch for (back) |s| s.markError("OutOfMemory");
                run.n_held += back.len;
                if (drain) {
                    for (back[1..]) |s| _ = s.in_pass.fetchSub(1, .acq_rel);
                    run.next = batch.len;
                    run.end = batch.len;
                    run.group = null;
                }
            },
            .decoding, .finished, .errored, .tail_too_large => run.ran = true,
        }
    }
};

/// One admission -> prefill -> decode tick -> cull pass. `.main` parks while there is no
/// work at all; `.yield` runs inside a media job, so it never parks and never touches the
/// load, unload or gen queues. `.ran` = something advanced.
/// Default non-grouped prefill admission cap per tick (cold/long prompts that cannot join a
/// short-suffix batched prefill group stay bounded to 16 per wave so tight-RAM hosts interleave
/// decode and finish early waves instead of overcommitting memory across 64 cold prompts).
const COLD_PREFILL_TICK_CAP: usize = 16;

/// How many pending candidates this tick may admit into `to_prefill`: up to `MAX_BATCH_ROWS`
/// for short-suffix batched-prefill groups fitting within `GROUP_MAX_TOKENS`, capped at
/// `COLD_PREFILL_TICK_CAP` (16) otherwise so cold long prompts stay wave-paced.
fn tickAdmitCap(facts: []const prefill_rows.Fact) usize {
    var order: [MAX_BATCH_ROWS]usize = undefined;
    const n = @min(facts.len, MAX_BATCH_ROWS);
    const group_n = prefill_rows.groupOrder(facts[0..n], order[0..n]);
    return @min(n, @max(COLD_PREFILL_TICK_CAP, group_n));
}

pub fn chatPass(sch: *Scheduler, mode: ChatPassMode) ChatPassResult {
    // 1. Wait for work. Drain pending slots into a local list under lock,
    //    run prefills outside the lock.
    if (mode == .main) _ = followMemoryPressure(sch);
    var ran = mode == .yield and drainSideQueues(sch);
    var to_prefill: [MAX_BATCH_ROWS]*Slot = undefined;
    var n_prefill: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        if (mode == .main) {
            waitForWorkLocked(sch);
            // Hold until the loop parks again.
            if (!sch.shutdown.load(.acquire)) sleep_inhibit.setActive(true);
        }
        if (sch.shutdown.load(.acquire)) return .shutdown;

        // If only vision/embed/cleanup/load work is pending, loop back to drain it.
        if (sch.pending.items.len == 0 and sch.decoding.items.len == 0) return if (ran) .ran else .idle;

        // Single-flight admission (the dsv4 class): a model with
        // MODULE-OWNED decode state admits at most one live slot; so does
        // `--no-batched-decode`, for every slot.
        // Snapshot live exclusive-model slots (same liveness predicate
        // as the step-3 active list), let `admitPendingTick` decide,
        // and leave held slots in `pending` — their conn threads keep
        // flowing SSE keepalives while they wait, and the wait
        // condition above never blocks while `pending` is non-empty,
        // so a held slot admits on the first tick after the active one
        // is culled (step 5, same mutex).
        var live_buf: [MAX_BATCH_ROWS]AdmitCand = undefined;
        var n_live: usize = 0;
        for (sch.decoding.items) |s| {
            if (s.cancelled.load(.acquire) or s.finished or s.error_code != null) continue;
            if (!slotSingleFlight(sch.no_batched_decode, s)) continue;
            if (n_live >= live_buf.len) break;
            live_buf[n_live] = .{ .model = @intFromPtr(s.model), .exclusive = true };
            n_live += 1;
        }
        var cand_buf: [MAX_BATCH_ROWS]AdmitCand = undefined;
        var cand_facts: [MAX_BATCH_ROWS]prefill_rows.Fact = undefined;
        const n_cands = @min(sch.pending.items.len, cand_buf.len);
        for (sch.pending.items[0..n_cands], 0..) |s, i| {
            cand_buf[i] = .{ .model = @intFromPtr(s.model), .exclusive = slotSingleFlight(sch.no_batched_decode, s) };
            cand_facts[i] = prefill_rows.factOf(s, sch.no_batched_decode);
        }
        const admit_cap = tickAdmitCap(cand_facts[0..n_cands]);
        var admit_idx: [to_prefill.len]usize = undefined;
        var n_admit: usize = 0;
        if (warm_requests.liveSlot(sch)) |warm| {
            // A warm request is the only candidate while it lives: admitted alone, and nothing joins it, so the
            // others wait the moment it takes to end.
            if (std.mem.indexOfScalar(*Slot, sch.pending.items, warm)) |i| {
                const alone = [_]AdmitCand{.{ .model = @intFromPtr(warm.model), .exclusive = slotSingleFlight(sch.no_batched_decode, warm) }};
                n_admit = admitPendingTick(&alone, live_buf[0..n_live], &admit_idx);
                admit_idx[0] = i;
            }
        } else {
            n_admit = admitPendingTick(cand_buf[0..n_cands], live_buf[0..n_live], &admit_idx);
            n_admit = @min(n_admit, admit_cap);
        }
        for (admit_idx[0..n_admit]) |idx| {
            to_prefill[n_prefill] = sch.pending.items[idx];
            _ = to_prefill[n_prefill].in_pass.fetchAdd(1, .acq_rel);
            n_prefill += 1;
        }
        // Remove admitted entries in DESCENDING index order so the
        // earlier (ascending) indices stay valid during removal.
        var r = n_admit;
        while (r > 0) {
            r -= 1;
            _ = sch.pending.orderedRemove(admit_idx[r]);
        }
        @memcpy(sch.prefilling[0..n_prefill], to_prefill[0..n_prefill]);
        sch.prefilling_from = 0;
        sch.n_prefilling = n_prefill;
    }

    if (mode == .main) for (to_prefill[0..n_prefill]) |s| if (s.model.prefix_cache) |hc| reclaimSqueezedCache(sch, hc);
    if (sch.budget_revise_sw) |sw| {
        if (sw.read() > BUDGET_REVISE_WINDOW_NS) sch.budget_revise_sw = null;
        if (n_prefill > 0) reviseHotCacheBudgets(sch, true);
    }

    // A batch admitted together prefills in order. A long cold prompt first would hold every short
    // request in the batch until it ends, and the chunk-boundary hook never sees them because
    // they already left `pending`. With a decode share, the smallest uncached tail goes first.
    if (n_prefill > 1 and prefillDecodeShare() > 0) {
        var tails: [to_prefill.len]usize = undefined;
        var order: [to_prefill.len]usize = undefined;
        for (to_prefill[0..n_prefill], 0..) |s, i| tails[i] = slotUncachedTail(s);
        orderByTail(tails[0..n_prefill], order[0..n_prefill]);
        var sorted: [to_prefill.len]*Slot = undefined;
        for (order[0..n_prefill], 0..) |src, i| sorted[i] = to_prefill[src];
        @memcpy(to_prefill[0..n_prefill], sorted[0..n_prefill]);
        // `prefilling_from` counts positions in this order.
        sch.queue_mu.lockUncancelable(sch.io);
        @memcpy(sch.prefilling[0..n_prefill], to_prefill[0..n_prefill]);
        sch.queue_mu.unlock(sch.io);
    }

    // Prompts that can prefill as one go first (`batched/prefill_rows.zig`).
    var n_group: usize = 0;
    var group_tokens: usize = 0;
    if (n_prefill > 0) {
        var facts: [to_prefill.len]prefill_rows.Fact = undefined;
        for (to_prefill[0..n_prefill], 0..) |s, i| facts[i] = prefill_rows.factOf(s, sch.no_batched_decode);
        var order: [to_prefill.len]usize = undefined;
        n_group = prefill_rows.groupOrder(facts[0..n_prefill], order[0..n_prefill]);
        if (n_group > 0) {
            var sorted: [to_prefill.len]*Slot = undefined;
            for (order[0..n_prefill], 0..) |src, i| sorted[i] = to_prefill[src];
            for (order[0..n_group]) |src| group_tokens += facts[src].tail;
            @memcpy(to_prefill[0..n_prefill], sorted[0..n_prefill]);
            sch.queue_mu.lockUncancelable(sch.io);
            @memcpy(sch.prefilling[0..n_prefill], to_prefill[0..n_prefill]);
            sch.queue_mu.unlock(sch.io);
        }
    }

    // 2. Prefill each pending slot (heavy; mlx ops on this thread).
    //    The inference thread is the sole mlx caller post-cleanup, so
    //    no per-tick stream rebind / mutex coexistence is needed.
    if (n_prefill > 0 and prefillBatch(sch, &to_prefill, n_prefill, prefillAdmitted, joinsGroup, nextPrefillWave, HELD_DRAIN_AFTER_NS, n_group, group_tokens)) ran = true;

    // 3. Build active-list snapshot (skip cancelled / finished / errored).
    var active: std.ArrayList(*Slot) = .empty;
    defer active.deinit(sch.allocator);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        for (sch.decoding.items) |s| {
            if (s.cancelled.load(.acquire) or s.finished or s.error_code != null) continue;
            active.append(sch.allocator, s) catch break;
            _ = s.in_pass.fetchAdd(1, .acq_rel);
        }
    }
    defer for (active.items) |s| {
        _ = s.in_pass.fetchSub(1, .acq_rel);
    };

    specYieldTick(active.items);

    // 4. Decode tick. Charge the full wall-clock tick time to each
    //    participating slot — for batched ticks this matches the per-slot
    //    throughput a user actually observes (their stream advances at
    //    the tick cadence regardless of how many peers share it).
    if (active.items.len > 0) {
        ran = true;
        var decode_sw = io_util.Stopwatch.init(sch.io);
        const outer_tick = sch.decode_tick;
        sch.decode_tick = decode_sw;
        runDecodeTick(sch, active.items) catch |err| {
            log.err("[scheduler] decode tick failed: {s}\n", .{if (err == error.EngineFailed) err_name.last() else @errorName(err)});
            for (active.items) |s| s.markError(@errorName(err));
        };
        sch.decode_tick = outer_tick;
        const tick_ns = decode_sw.read();
        for (active.items) |s| {
            if (!s.finished) s.decode_ns +|= tick_ns;
        }
    }

    // 5. Cull finished / errored / cancelled from `decoding`. The slot
    //    still belongs to its connection thread until that thread calls
    //    `complete`; we just stop touching it.
    // A slot cancelled here by the engine (SIGTERM's `cancelAllInFlight`) tells its stream, whose reader waits on
    // the stream, not the slot; a client's cancel reached the stream first. Sent past `queue_mu` (the stream locks).
    var cancelled: [64]*Slot = undefined;
    var n_cancelled: usize = 0;
    const module_bytes = @import("cache/budget.zig").moduleStateBytes(sch);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var i: usize = 0;
        while (i < sch.decoding.items.len) {
            const s = sch.decoding.items[i];
            const drop = s.cancelled.load(.acquire) or s.finished or s.error_code != null;
            const grown = if (s.legacy_gen) |*g| promiseMaterialized(g.completion_tokens) else false;
            if (drop or grown) {
                releasePromise(sch, s);
            }
            if (drop) {
                if (!s.finished and s.error_code == null) {
                    // Past the buffer, the slot stays for the next step's cull to tell.
                    if (n_cancelled == cancelled.len) {
                        i += 1;
                        continue;
                    }
                    cancelled[n_cancelled] = s;
                    n_cancelled += 1;
                }
                _ = sch.decoding.orderedRemove(i);
            } else i += 1;
        }
        publishLiveKvResidency(sch, null, module_bytes);
    }
    for (cancelled[0..n_cancelled]) |s| {
        @import("finish.zig").releasePluginSlot(s);
        s.markFinished("cancelled");
    }
    if (n_cancelled > 0) @import("cache/budget.zig").publishHotCacheResidency(sch);
    return if (ran) .ran else .idle;
}

/// Caller holds `queue_mu`; inference thread only (it owns the slots' arrays).
/// `prefilling` is the slot mid-prefill, which is not in `decoding` yet.
/// Read `module_bytes` before taking `queue_mu`; publication does not access the registry.
pub fn publishLiveKvResidency(sch: *Scheduler, prefilling: ?*Slot, module_bytes: u64) void {
    const observe = sch.metrics != null;
    sch.live_session_count = 0;
    var bytes = module_bytes;
    if (prefilling) |p| {
        const b = slotStateBytes(p);
        bytes += b;
        if (observe) recordLiveSession(sch, p, .prefill, b);
    }
    for (sch.decoding.items) |s| {
        const b = slotStateBytes(s);
        bytes += b;
        if (observe) recordLiveSession(sch, s, .decode, b);
    }
    // A shed or queued slot keeps its KV beside the decode list: bill it or the
    // published residency under-reads what the process holds. Queued slots are
    // bytes only, never sessions; a finished cleanup slot is billed as hot cache.
    for ([_][]*Slot{ sch.pending.items, sch.offloaded.items }) |queued| {
        for (queued) |s| {
            if (s == prefilling) continue; // already priced above
            bytes += slotStateBytes(s);
        }
    }
    for (sch.cleanup_queue.items) |s| {
        if (s.finished) continue; // committed: its buffers ride the hot-cache bill
        bytes += slotStateBytes(s);
    }
    sch.resident_live_kv_bytes.store(bytes, .monotonic);
    // A cancelled or errored last stream gets no further decode tick to republish this, so live == total at rest.
    sch.inflight_generated_tokens.store(sumInflightGeneratedTokens(sch.decoding.items), .monotonic);
}

fn recordLiveSession(sch: *Scheduler, s: *const Slot, phase: metrics_mod.Session.Phase, state_bytes: u64) void {
    if (sch.live_session_count == sch.live_sessions.len) return;
    const prompt: u32 = if (phase == .prefill) @intCast(s.full_prompt.len) else s.prompt_tokens;
    sch.live_sessions[sch.live_session_count] = .init(s.model.id, phase, prompt + s.completion_tokens, s.cached_tokens, s.completion_tokens, state_bytes);
    sch.live_sessions[sch.live_session_count].entry_id = s.restored_entry;
    sch.live_sessions[sch.live_session_count].request_id = s.request_id;
    sch.live_sessions[sch.live_session_count].client = s.client;
    sch.live_session_count += 1;
}

fn slotStateBytes(s: *const Slot) u64 {
    var bytes = s.cache.residentBytes();
    if (s.ssm_entries) |ents| for (ents) |*e| {
        bytes += transformer_mod.ssmEntryBytes(e);
    };
    if (s.legacy_gen) |*g| bytes += g.mtpCacheBytes();
    return bytes;
}

// ── tests ──

fn slotHoldingKvBytes(bytes: usize) !Slot {
    // A slot whose cache owns exactly `bytes` of KV, nothing else counted.
    var s: Slot = undefined;
    s.cache = try transformer_mod.KVCache.init(testing.allocator, 1);
    s.ssm_entries = null;
    s.legacy_gen = null;
    s.finished = false;
    const buf = try testing.allocator.alloc(f32, bytes / 4);
    defer testing.allocator.free(buf);
    var shape = [_]c_int{@intCast(buf.len)};
    s.cache.entries[0].keys = mlx.mlx_array_new_data(buf.ptr, &shape, 1, .float32);
    s.cache.entries[0].initialized = true;
    return s;
}

test "live residency bills the slots held off the decode list" {
    // The under-read: a shed or queued slot keeps its KV while invisible to
    // the decode walk. Listed once is billed once; a finished, committed
    // cleanup slot is billed hot, not live.
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.metrics = null;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.cleanup_queue = .empty;
    sch.offloaded = .empty;
    sch.live_session_count = 0;
    sch.resident_live_kv_bytes = .init(0);

    var held = try slotHoldingKvBytes(4096);
    defer held.cache.deinit();
    var retiring = try slotHoldingKvBytes(2048);
    defer retiring.cache.deinit();
    var donated = try slotHoldingKvBytes(8192);
    defer donated.cache.deinit();
    donated.finished = true; // finishSlot committed its cache: the hot entry bills it
    try sch.pending.append(testing.allocator, &held);
    defer sch.pending.deinit(testing.allocator);
    try sch.cleanup_queue.append(testing.allocator, &retiring);
    try sch.cleanup_queue.append(testing.allocator, &donated);
    defer sch.cleanup_queue.deinit(testing.allocator);

    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    publishLiveKvResidency(&sch, null, 1024);
    try testing.expectEqual(@as(u64, 1024 + 4096 + 2048), sch.resident_live_kv_bytes.load(.monotonic));
    publishLiveKvResidency(&sch, &held, 1024);
    try testing.expectEqual(@as(u64, 1024 + 4096 + 2048), sch.resident_live_kv_bytes.load(.monotonic));
}

test "a slot's state bytes carry the MTP head cache it owns" {
    // Request-private head history: billed by neither a hot entry nor the
    // module, so the live term must carry it.
    const Generator = @import("generate/generator.zig").Generator;
    var s: Slot = undefined;
    s.cache = try transformer_mod.KVCache.init(testing.allocator, 0);
    defer s.cache.deinit();
    s.ssm_entries = null;
    var gen: Generator = undefined;
    gen.penalty_counts = .{};
    var head_kv = try transformer_mod.KVCache.init(testing.allocator, 1);
    defer head_kv.deinit();
    var buf: [1024]f32 = @splat(1.0);
    var shape = [_]c_int{1024};
    head_kv.entries[0].keys = mlx.mlx_array_new_data(&buf, &shape, 1, .float32);
    head_kv.entries[0].initialized = true;
    gen.mtp_cache = .{ .qwen = head_kv };
    s.legacy_gen = gen;
    try testing.expectEqual(@as(u64, 4096), slotStateBytes(&s));
}

test "a busy disk retry parks until its bounded timeout or pending work" {
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.queue_cond = .init;
    sch.shutdown = .init(false);
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.vision_queue = .empty;
    sch.embed_queue = .empty;
    sch.cleanup_queue = .empty;
    sch.load_queue = .empty;
    sch.gen_queue = .empty;
    sch.unload_queue = .empty;
    sch.warm_queue = .empty;
    sch.cache_export_queue = .empty;
    sch.cache_import_queue = .empty;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const before = io_util.Stopwatch.init(sch.io);
    waitForDiskRetryLocked(&sch, 10);
    try testing.expect(before.read() >= 5 * std.time.ns_per_ms);
    sch.shutdown.store(true, .release);
    waitForDiskRetryLocked(&sch, 10);
}

test "a pass that empties the decode list publishes zero in-flight generated tokens" {
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.metrics = null;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.cleanup_queue = .empty;
    sch.offloaded = .empty;
    sch.live_session_count = 0;
    sch.resident_live_kv_bytes = .init(0);
    sch.inflight_generated_tokens = .init(500);

    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    publishLiveKvResidency(&sch, null, 0);
    try testing.expectEqual(@as(u64, 0), sch.inflight_generated_tokens.load(.monotonic));
}

test "a slot held for memory does not hold back the rest of its batch" {
    // Bar: a held warm request goes back to `pending`; the slot behind it that fits is still prefilled.
    const Stub = struct {
        var held: [2]*Slot = undefined;
        var prefilled: [4]*Slot = undefined;
        var n: usize = 0;
        fn prefill(_: *Scheduler, s: *Slot) AdmitOutcome {
            if (std.mem.indexOfScalar(*Slot, &held, s) != null) return .held;
            prefilled[n] = s;
            n += 1;
            return .decoding;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    defer sch.pending.deinit(testing.allocator);
    sch.decoding = .empty;
    var slots: [4]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
    }
    const warm_a, const small, const warm_c, const queued = .{ &slots[0], &slots[1], &slots[2], &slots[3] };
    try sch.pending.append(testing.allocator, queued);
    var batch = [_]*Slot{ warm_a, small, warm_c };
    for (batch, 0..) |s, i| {
        _ = s.in_pass.fetchAdd(1, .acq_rel);
        sch.prefilling[i] = s;
    }
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;
    Stub.held = .{ warm_a, warm_c };
    Stub.n = 0;

    try testing.expect(prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, null, HELD_DRAIN_AFTER_NS, 0, 0));
    try testing.expectEqualSlices(*Slot, &.{small}, Stub.prefilled[0..Stub.n]);
    try testing.expectEqualSlices(*Slot, &.{ warm_a, warm_c, queued }, sch.pending.items);
    for (batch) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expectEqual(@as(usize, 0), sch.n_prefilling);
}

test "a batched prefill's members all reach the joint forward before any finishes, the rest after" {
    // Bar: each member resumes the batch from inside its own prefill, so the last member to start finishes first.
    const Stub = struct {
        var started: [4]*Slot = undefined;
        var finished: [4]*Slot = undefined;
        var n_started: usize = 0;
        var n_finished: usize = 0;
        fn prefill(_: *Scheduler, s: *Slot) AdmitOutcome {
            started[n_started] = s;
            n_started += 1;
            if (prefill_rows.forSlot(s)) |g| g.rest(g.rest_ctx);
            finished[n_finished] = s;
            n_finished += 1;
            return .decoding;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.decoding = .empty;
    var slots: [4]Slot = undefined;
    for (&slots) |*s| s.in_pass = .init(1);
    var batch = [_]*Slot{ &slots[0], &slots[1], &slots[2], &slots[3] };
    @memcpy(sch.prefilling[0..batch.len], &batch);
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;

    try testing.expect(prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, null, HELD_DRAIN_AFTER_NS, 3, 0));
    try testing.expectEqualSlices(*Slot, &batch, Stub.started[0..Stub.n_started]);
    try testing.expectEqualSlices(*Slot, &.{ &slots[2], &slots[1], &slots[0], &slots[3] }, Stub.finished[0..Stub.n_finished]);
    for (batch) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expect(prefill_rows.active == null);
}

fn joinsNone(_: *Scheduler, _: *Slot, _: *Slot, _: *usize, _: usize) bool {
    return false;
}

const RecruitStub = struct {
    var started: [4]*Slot = undefined;
    var finished: [4]*Slot = undefined;
    var n_started: usize = 0;
    var n_finished: usize = 0;
    var widest: usize = 0;
    var held: ?*Slot = null;
    var joins_asked: usize = 0;
    var other: ?*Slot = null;
    fn reset() void {
        n_started = 0;
        n_finished = 0;
        widest = 0;
        held = null;
        joins_asked = 0;
        other = null;
    }
    fn prefill(_: *Scheduler, s: *Slot) AdmitOutcome {
        started[n_started] = s;
        n_started += 1;
        if (s == held) return .held;
        if (prefill_rows.forSlot(s)) |g| {
            widest = @max(widest, g.members.len);
            g.rest(g.rest_ctx);
        }
        finished[n_finished] = s;
        n_finished += 1;
        return .decoding;
    }
    fn joins(_: *Scheduler, _: *Slot, s: *Slot, _: *usize, _: usize) bool {
        joins_asked += 1;
        return s != other;
    }
};

fn recruitTestScheduler(sch: *Scheduler, batch: []*Slot) void {
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.decoding = .empty;
    @memcpy(sch.prefilling[0..batch.len], batch);
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;
}

test "a lone request takes the requests queued behind it into its batched prefill, as one group of four" {
    // Bar: each queued request joins from inside the last one's prefill, so all four start before any finishes.
    RecruitStub.reset();
    var slots: [4]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
    }
    var buf: [16]*Slot = undefined;
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    var sch: Scheduler = undefined;
    recruitTestScheduler(&sch, buf[0..1]);
    defer sch.pending.deinit(testing.allocator);
    try sch.pending.appendSlice(testing.allocator, &.{ &slots[1], &slots[2], &slots[3] });

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, null, HELD_DRAIN_AFTER_NS, 1, 0));
    try testing.expectEqualSlices(*Slot, &.{ &slots[0], &slots[1], &slots[2], &slots[3] }, RecruitStub.started[0..RecruitStub.n_started]);
    try testing.expectEqualSlices(*Slot, &.{ &slots[3], &slots[2], &slots[1], &slots[0] }, RecruitStub.finished[0..RecruitStub.n_finished]);
    try testing.expectEqual(@as(usize, 4), RecruitStub.widest);
    try testing.expectEqual(@as(usize, 0), sch.pending.items.len);
    for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expectEqual(@as(usize, 0), sch.n_prefilling);
    try testing.expect(prefill_rows.active == null);
}

test "a lone request with nothing to take prefills alone; one it took and was held goes back once" {
    // Bar: an empty queue asks nothing; a request that does not join stays queued; a held joiner is not taken again.
    RecruitStub.reset();
    var slots: [3]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
    }
    var buf: [16]*Slot = undefined;
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    var sch: Scheduler = undefined;
    recruitTestScheduler(&sch, buf[0..1]);
    defer sch.pending.deinit(testing.allocator);

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, null, HELD_DRAIN_AFTER_NS, 1, 0));
    try testing.expectEqualSlices(*Slot, &.{&slots[0]}, RecruitStub.started[0..RecruitStub.n_started]);
    try testing.expectEqual(@as(usize, 0), RecruitStub.joins_asked);

    RecruitStub.reset();
    RecruitStub.other = &slots[2];
    RecruitStub.held = &slots[1];
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    recruitTestScheduler(&sch, buf[0..1]);
    try sch.pending.appendSlice(testing.allocator, &.{ &slots[2], &slots[1] });
    _ = prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, null, HELD_DRAIN_AFTER_NS, 1, 0);
    try testing.expectEqualSlices(*Slot, &.{ &slots[0], &slots[1] }, RecruitStub.started[0..RecruitStub.n_started]);
    try testing.expectEqualSlices(*Slot, &.{ &slots[1], &slots[2] }, sch.pending.items);
    for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
}

test "a lone request with one queued behind it prefills both one by one, as an unbatched pair does" {
    // Bar: two rows never form a batched prefill; the second request still prefills in this pass, after the first.
    RecruitStub.reset();
    var slots: [2]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
    }
    var buf: [16]*Slot = undefined;
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    var sch: Scheduler = undefined;
    recruitTestScheduler(&sch, buf[0..1]);
    defer sch.pending.deinit(testing.allocator);
    try sch.pending.append(testing.allocator, &slots[1]);

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, null, HELD_DRAIN_AFTER_NS, 1, 0));
    try testing.expectEqualSlices(*Slot, &.{ &slots[0], &slots[1] }, RecruitStub.finished[0..RecruitStub.n_finished]);
    try testing.expectEqual(@as(usize, 0), RecruitStub.widest);
    try testing.expectEqual(@as(usize, 0), sch.pending.items.len);
    for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expect(prefill_rows.active == null);
}

test "a held slot that leaves `pending` mid-batch does not misplace the next one" {
    // Bar: a held slot whose client leaves is unlisted while the batch runs; the next hold still lands in `pending`.
    const Stub = struct {
        var gone: *Slot = undefined;
        var held: [2]*Slot = undefined;
        fn prefill(sch: *Scheduler, s: *Slot) AdmitOutcome {
            if (std.mem.indexOfScalar(*Slot, &held, s) != null) return .held;
            // `complete` unlists the departed held slot while this one prefills.
            const i = std.mem.indexOfScalar(*Slot, sch.pending.items, gone).?;
            _ = sch.pending.orderedRemove(i);
            return .decoding;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    defer sch.pending.deinit(testing.allocator);
    sch.decoding = .empty;
    var slots: [3]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(1);
        s.held_sw = null;
    }
    var batch = [_]*Slot{ &slots[0], &slots[1], &slots[2] };
    @memcpy(sch.prefilling[0..batch.len], &batch);
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;
    Stub.gone = &slots[0];
    Stub.held = .{ &slots[0], &slots[2] };

    _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, null, HELD_DRAIN_AFTER_NS, 0, 0);
    try testing.expectEqualSlices(*Slot, &.{&slots[2]}, sch.pending.items);
}

test "a slot held past the bound runs although small requests keep arriving" {
    // Bar: a held request is not starved by newcomers that fit; past the bound they wait while the live set drains.
    const Stub = struct {
        var w: *Slot = undefined;
        var live: usize = 3;
        var w_ran = false;
        fn prefill(_: *Scheduler, s: *Slot) AdmitOutcome {
            if (s == w) {
                if (live > 0) return .held;
                w_ran = true;
                return .decoding;
            }
            live += 1;
            return .decoding;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    defer sch.pending.deinit(testing.allocator);
    sch.decoding = .empty;
    var slots: [17]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
    }
    Stub.w = &slots[0];
    Stub.live = 3;
    Stub.w_ran = false;
    // Each pass the held W leads (smallest tail) beside a newcomer; one live stream ends per pass.
    var pass: usize = 1;
    while (pass < slots.len and !Stub.w_ran) : (pass += 1) {
        var batch = [_]*Slot{ Stub.w, &slots[pass] };
        for (batch, 0..) |s, i| {
            _ = s.in_pass.fetchAdd(1, .acq_rel);
            sch.prefilling[i] = s;
        }
        sch.prefilling_from = 0;
        sch.n_prefilling = batch.len;
        _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, null, 0, 0, 0);
        sch.pending.clearRetainingCapacity(); // the next admission takes them again
        Stub.live -|= 1;
    }
    try testing.expect(Stub.w_ran);
    for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
}

test "tickAdmitCap: cold long prompts cap at 16 per wave while short suffixes admit up to MAX_BATCH_ROWS" {
    const cold: [MAX_BATCH_ROWS]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = false, .tail = 2200 });
    try testing.expectEqual(COLD_PREFILL_TICK_CAP, tickAdmitCap(&cold));

    const long_eligible: [MAX_BATCH_ROWS]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = prefill_rows.GROUP_MAX_TAIL });
    try testing.expectEqual(COLD_PREFILL_TICK_CAP, tickAdmitCap(&long_eligible));

    const short_suffix: [MAX_BATCH_ROWS]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = 64 });
    try testing.expectEqual(@as(usize, MAX_BATCH_ROWS), tickAdmitCap(&short_suffix));
}

test "prefillBatch: driving more rows than memory fits requeues excess slots instead of refusing" {
    const Stub = struct {
        var live: usize = 0;
        var cap: usize = 12;
        var decoded: usize = 0;
        fn prefill(_: *Scheduler, _: *Slot) AdmitOutcome {
            if (live >= cap) return .held;
            live += 1;
            decoded += 1;
            return .decoding;
        }
    };
    Stub.live = 0;
    Stub.cap = 12;
    Stub.decoded = 0;

    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    defer sch.pending.deinit(testing.allocator);
    sch.decoding = .empty;

    var slots: [32]Slot = undefined;
    var batch: [32]*Slot = undefined;
    for (&slots, 0..) |*s, i| {
        s.in_pass = .init(1);
        s.held_sw = null;
        batch[i] = s;
        sch.prefilling[i] = s;
    }
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;

    // First wave admits 12 slots (memory ceiling) and requeues the remaining 20 in FIFO order.
    _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, null, HELD_DRAIN_AFTER_NS, 0, 0);
    try testing.expectEqual(@as(usize, 12), Stub.decoded);
    try testing.expectEqual(@as(usize, 20), sch.pending.items.len);
    for (sch.pending.items, 0..) |s, i| try testing.expectEqual(&slots[12 + i], s);

    // Once the first wave finishes and frees memory, wave 2 drains the held slots cleanly.
    Stub.live = 0;
    var wave2: [20]*Slot = undefined;
    for (sch.pending.items, 0..) |s, i| {
        _ = s.in_pass.fetchAdd(1, .acq_rel);
        wave2[i] = s;
        sch.prefilling[i] = s;
    }
    sch.pending.clearRetainingCapacity();
    sch.prefilling_from = 0;
    sch.n_prefilling = wave2.len;
    _ = prefillBatch(&sch, &wave2, wave2.len, Stub.prefill, joinsNone, null, HELD_DRAIN_AFTER_NS, 0, 0);
    try testing.expectEqual(@as(usize, 24), Stub.decoded);
    try testing.expectEqual(@as(usize, 8), sch.pending.items.len);
}

test "prefillBatch: oversized bursts split into multiple batched waves instead of serial prefills" {
    const abi = @import("../../abi/plugin.zig");
    const plugin_config = @import("plugin/config.zig");
    const Stub = struct {
        var waves: usize = 0;
        var wave_sizes: [4]usize = .{ 0, 0, 0, 0 };
        var serial: usize = 0;
        var finished: [16]*Slot = undefined;
        var n_finished: usize = 0;
        fn prefill(_: *Scheduler, s: *Slot) AdmitOutcome {
            if (prefill_rows.forSlot(s)) |g| {
                if (g.members[0] == s) {
                    wave_sizes[waves] = g.members.len;
                    waves += 1;
                }
                g.rest(g.rest_ctx);
            } else {
                serial += 1;
            }
            finished[n_finished] = s;
            n_finished += 1;
            return .decoding;
        }
        fn nextWave3(_: *Scheduler, rem: []*Slot, tokens_out: *usize) usize {
            tokens_out.* = 0;
            return if (rem.len >= prefill_rows.GROUP_MIN_ROWS) @min(rem.len, 3) else 0;
        }
        fn dummyGroup(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(.unsupported, "unused");
        }
    };

    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.decoding = .empty;
    sch.no_batched_decode = false;

    // 7-slot burst with 3-row waves: two batched waves of 3 (each LIFO-unwinding), then 1 lone serial slot.
    Stub.waves = 0;
    Stub.serial = 0;
    Stub.n_finished = 0;
    var slots7: [7]Slot = undefined;
    var batch7: [7]*Slot = undefined;
    for (&slots7, 0..) |*s, i| {
        s.in_pass = .init(1);
        s.held_sw = null;
        batch7[i] = s;
        sch.prefilling[i] = s;
    }
    sch.prefilling_from = 0;
    sch.n_prefilling = batch7.len;

    try testing.expect(prefillBatch(&sch, &batch7, batch7.len, Stub.prefill, joinsNone, Stub.nextWave3, HELD_DRAIN_AFTER_NS, 3, 0));
    try testing.expectEqual(@as(usize, 2), Stub.waves);
    try testing.expectEqual(@as(usize, 3), Stub.wave_sizes[0]);
    try testing.expectEqual(@as(usize, 3), Stub.wave_sizes[1]);
    try testing.expectEqual(@as(usize, 1), Stub.serial);
    try testing.expectEqualSlices(*Slot, &.{ &slots7[2], &slots7[1], &slots7[0], &slots7[5], &slots7[4], &slots7[3], &slots7[6] }, Stub.finished[0..Stub.n_finished]);
    for (batch7) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expect(prefill_rows.active == null);

    // Production policy (`prefill_rows.groupOrder` + `GROUP_MAX_TOKENS=8192` + `nextPrefillWave`)
    // on a 15x870-token distinct burst: splits into two batched waves (9 + 6) with zero serial fallback.
    var tbl: abi.ModelTable = undefined;
    tbl.size = @sizeOf(abi.ModelTable);
    tbl.name = abi.Str.of("toy");
    tbl.forward_group = &Stub.dummyGroup;
    var binding: plugin_config.Binding = .{ .table = &tbl, .parsed = .{} };
    binding.parsed.caps.batches_prefill = true;
    var xfm: transformer_mod.Transformer = undefined;
    xfm.plugin = null;
    xfm.config = .{ .plugin = &binding };
    var lm: std.meta.Child(@FieldType(Slot, "model")) = undefined;
    lm.transformer = &xfm;
    var prompt: [870]u32 = @splat(7);

    var slots15: [15]Slot = undefined;
    var batch15: [15]*Slot = undefined;
    var facts15: [15]prefill_rows.Fact = undefined;
    var order15: [15]usize = undefined;
    for (&slots15, 0..) |*s, i| {
        s.* = undefined;
        s.model = &lm;
        s.full_prompt = &prompt;
        s.skip_prefix_cache = false;
        s.cache_variant = 0;
        s.media = &.{};
        s.prefix_cache = null;
        s.warm = false;
        s.vision_embeddings = null;
        s.mrope_pos = null;
        s.prompt_logprobs = false;
        s.speech = null;
        s.dflash = null;
        s.enable_drafter = false;
        s.drafter = null;
        s.in_pass = .init(1);
        s.held_sw = null;
        batch15[i] = s;
        facts15[i] = prefill_rows.factOf(s, sch.no_batched_decode);
    }
    const wave1_n = prefill_rows.groupOrder(&facts15, &order15);
    try testing.expectEqual(@as(usize, 9), wave1_n);
    var wave1_tokens: usize = 0;
    var sorted15: [15]*Slot = undefined;
    for (order15, 0..) |src, i| sorted15[i] = batch15[src];
    for (order15[0..wave1_n]) |src| wave1_tokens += facts15[src].tail;
    @memcpy(&batch15, &sorted15);
    @memcpy(sch.prefilling[0..batch15.len], &batch15);
    sch.prefilling_from = 0;
    sch.n_prefilling = batch15.len;

    Stub.waves = 0;
    Stub.serial = 0;
    Stub.n_finished = 0;
    try testing.expect(prefillBatch(&sch, &batch15, batch15.len, Stub.prefill, joinsNone, nextPrefillWave, HELD_DRAIN_AFTER_NS, wave1_n, wave1_tokens));
    try testing.expectEqual(@as(usize, 2), Stub.waves);
    try testing.expectEqual(@as(usize, 9), Stub.wave_sizes[0]);
    try testing.expectEqual(@as(usize, 6), Stub.wave_sizes[1]);
    try testing.expectEqual(@as(usize, 0), Stub.serial);
    try testing.expectEqual(@as(usize, 15), Stub.n_finished);
    for (batch15) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expect(prefill_rows.active == null);
}
