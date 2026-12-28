//! One chat pass of the inference loop: admission, prefill, decode, live KV residency.

const std = @import("std");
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
const followCacheSettings = @import("cache/budget.zig").followCacheSettings;
const holdsSleepWhileParked = @import("cache/budget.zig").holdsSleepWhileParked;
const runDecodeTick = @import("decode.zig").runDecodeTick;
const finishSlot = @import("finish.zig").finishSlot;
const commitPromptBoundary = @import("commit.zig").commitPromptBoundary;
const runPrefill = @import("prefill.zig").runPrefill;
const sumInflightGeneratedTokens = @import("prefill.zig").sumInflightGeneratedTokens;
const prefillDecodeShare = @import("prefill_interleave.zig").prefillDecodeShare;
const specYieldTick = @import("prefill_interleave.zig").specYieldTick;
const orderByTail = @import("prefill_interleave.zig").orderByTail;
const emptySlotCache = @import("prefill_interleave.zig").emptySlotCache;
const resetRestoredSlot = @import("prefill_interleave.zig").resetRestoredSlot;
const slotJoinTail = @import("prefill_interleave.zig").slotJoinTail;
const interleaveDecodeTick = @import("prefill_interleave.zig").interleaveDecodeTick;
const joinTickOwed = @import("prefill_interleave.zig").joinTickOwed;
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

/// Caller holds queue_mu. Idle: follow the cache settings and memory pressure and land owed SSD slices before parking,
/// so a later commit rarely finds one. While a cache can follow either, park only until its next reading.
fn waitForWorkLocked(sch: *Scheduler) void {
    var disk_owed = true;
    while (!hasWorkPendingLocked(sch) and !sch.shutdown.load(.acquire)) {
        sch.queue_mu.unlock(sch.io);
        const settings_ms = followCacheSettings(sch);
        const wake_ms = followMemoryPressure(sch) orelse settings_ms;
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

fn settlePrefillFailure(slot: *Slot, cause: anyerror) anyerror {
    if (!@import("../../mlx/ffi.zig").errorPending()) {
        // The group has already drained its own failure. A solo retry can fail independently.
        if (prefill_rows.forSlot(slot)) |g| if (g.failed) |e| if (e == cause) return cause;
        switch (cause) {
            error.PrefillHeldForMemory, error.BoundaryTailTooLarge, error.QsaHistoryGap => return cause,
            else => {},
        }
    }
    return prefill_rows.drainFailure(cause);
}

fn admitAndPrefill(sch: *Scheduler, slot: *Slot) AdmitOutcome {
    const scope = log.beginRequest(slot.request_id, false);
    defer log.endRequest(scope);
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
        const pending = @import("../../mlx/ffi.zig").errorPending();
        runPrefill(sch, slot) catch |cause| {
            const err = if (pending) cause else settlePrefillFailure(slot, cause);
            if (err == error.Cancelled) {
                log.info("[scheduler] prefill aborted: client disconnected\n", .{});
                finishSlot(sch, slot, "cancelled");
                return .finished;
            }
            if (err == error.BoundaryTailTooLarge) return .tail_too_large;
            if (err == error.PrefillHeldForMemory) {
                resetRestoredSlot(slot, "held for memory");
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
    commitPromptBoundary(sch, slot);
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

/// The head of `pending` that may be admitted: it ends at a slot held past the bound, so nothing newer starts.
/// A media job's reserve does not drain, so its chat runs on. Caller holds `queue_mu`.
pub fn admissiblePending(sch: *Scheduler) []*Slot {
    if (sch.gen_reserve_bytes == 0) for (sch.pending.items, 1..) |s, end| {
        const sw = s.held_sw orelse continue;
        if (sw.read() >= HELD_DRAIN_AFTER_NS and !s.cancelled.load(.acquire)) return sch.pending.items[0..end];
    };
    return sch.pending.items;
}

/// Prefills an admitted batch in order; each slot holds `in_pass` and is listed in `sch.prefilling`.
/// A slot held for memory goes back to `pending` and the rest are still tried: each is billed on its
/// own, and the batch is sorted by uncached tail while the bill is cold. A slot held `drain_after_ns`
/// takes the rest back with it, so it cannot be starved. The first `n_group` slots of `buf[0..len]`, with what joins
/// them from `pending` up to `GROUP_MIN_ROWS`, prefill as one batched prefill when that many, (`batched/prefill_rows.zig`), which takes in the requests that `joins` admits from `pending` while
/// it is open; `buf` holds them. Returns whether any slot advanced.
fn prefillBatch(sch: *Scheduler, buf: []*Slot, len: usize, comptime prefill: fn (*Scheduler, *Slot) AdmitOutcome, comptime joins: fn (*Scheduler, *Slot, *Slot, *usize, usize) bool, drain_after_ns: u64, n_group: usize) bool {
    return prefillBatchTokens(sch, buf, len, prefill, joins, drain_after_ns, n_group, 0);
}

fn prefillBatchTokens(sch: *Scheduler, buf: []*Slot, len: usize, comptime prefill: fn (*Scheduler, *Slot) AdmitOutcome, comptime joins: fn (*Scheduler, *Slot, *Slot, *usize, usize) bool, drain_after_ns: u64, n_group: usize, group_tokens: usize) bool {
    defer {
        sch.queue_mu.lockUncancelable(sch.io);
        sch.prefilling_from = 0;
        sch.n_prefilling = 0;
        sch.queue_mu.unlock(sch.io);
    }
    var run: BatchRun = .{ .sch = sch, .buf = buf, .len = len, .prefill = &prefill, .joins = &joins, .drain_after_ns = drain_after_ns, .n_group = n_group, .group_tokens = group_tokens, .end = n_group };
    if (n_group > 0) {
        var group: prefill_rows.Group = .{ .members = buf[0..n_group], .rest = BatchRun.resume_, .rest_ctx = &run };
        defer group.deinit();
        run.group = &group;
        while (run.n_group < prefill_rows.GROUP_MIN_ROWS and run.recruit()) {}
        if (run.n_group >= prefill_rows.GROUP_MIN_ROWS) {
            prefill_rows.active = &group;
            defer prefill_rows.active = null;
            if (run.lateCandidate() and prefill_rows.canInterleave(buf[0])) run.startLate(&group) else run.go();
        } else run.n_group = 0;
        run.group = null;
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
    n_group: usize,
    group_tokens: usize = 0,
    end: usize,
    group: ?*prefill_rows.Group = null,
    next: usize = 0,
    n_held: usize = 0,
    ran: bool = false,
    tick: *const fn (*Scheduler) u64 = interleaveDecodeTick,
    /// The last tick between two of this batch's slots (null: none yet), and what has prefilled since.
    tick_ns: ?u64 = null,
    joined_ns: u64 = 0,
    waiting_seventh: bool = false,

    const LATE_ROWS = 7;
    const LATE_SPLIT_TOKENS = 5500;

    // A peer queued during the first prefill belongs to the original burst.
    fn joinedAfterFirstToken(run: *BatchRun) bool {
        const sch = run.sch;
        var arrival = run.buf[0].request_start_ts.nanoseconds;
        for (run.buf[1..run.n_group]) |s| arrival = @min(arrival, s.request_start_ts.nanoseconds);
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var live = false;
        for (sch.decoding.items) |s| {
            if (s.cancelled.load(.acquire) or s.finished or s.error_code != null) continue;
            // Logprobs and constrained sampling can defer publication beyond the prefill timestamp.
            if (s.logprobs_n != 0) return false;
            if (s.legacy_gen) |*gen| if (gen.sampling.constraint != null) return false;
            if (live or s.model != run.buf[0].model or s.first_token_ns == 0 or
                (s.early_first == null and s.completion_tokens == 0) or s.request_start_ts.nanoseconds + s.first_token_ns >= arrival) return false;
            live = true;
        }
        return live;
    }

    fn lateCandidate(run: *BatchRun) bool {
        return run.n_group <= LATE_ROWS and prefillDecodeShare() == @import("prefill_interleave.zig").DEFAULT_DECODE_SHARE and
            @import("../../mlx/device.zig").device().isG16s() and !@import("../../mlx/ffi.zig").errorPending() and run.joinedAfterFirstToken();
    }

    fn startLate(run: *BatchRun, g: *prefill_rows.Group) void {
        // Take eligible peers already queued before the first row commits to a group.
        const initial = run.n_group;
        while (run.n_group <= LATE_ROWS and run.recruit()) {}
        if (run.n_group > LATE_ROWS or (initial != run.n_group and !run.joinedAfterFirstToken())) return run.go();
        if (run.n_group < LATE_ROWS) {
            run.waiting_seventh = true;
            return run.go();
        }
        if (run.group_tokens >= LATE_SPLIT_TOKENS) {
            // A single arrival uses the ordinary solo forward. Keep the rest in one weight sweep.
            log.info("[batched-prefill] late arrivals (rows={d} tokens={d} first_wave=1)\n", .{ run.n_group, run.group_tokens });
            const one_token = run.buf[0].max_tokens == 1;
            g.members = run.buf[0..1];
            const ffi = @import("../../mlx/ffi.zig");
            const pending = ffi.errorPending();
            run.end = 1;
            run.next = 1;
            const first = run.one(0);
            if (first == .errored or first == .finished) ffi.dropLatchedErrorUnless(pending);
            if (run.group == null) return;
            g.deinit();
            g.* = .{ .members = run.buf[1..run.n_group], .rest = resume_, .rest_ctx = run };
            run.end = run.n_group;
            // The next tick finishes a one-token reply. Spend it before the joint forward.
            if (one_token and first == .decoding) {
                run.tick_ns = run.lateTick();
                run.joined_ns = 0;
                log.debug("[batched-prefill] one-token tick before group\n", .{});
                return run.go();
            }
        }
        // A solo row has already spent part of the live stream's first wait.
        run.armInterleave(if (run.next == 0) 50 else 40);
        run.go();
    }

    fn armInterleave(run: *BatchRun, percent: u8) void {
        run.group.?.interleave = .{ .tick = .{ .ctx = run, .call = onGroupEval }, .percent = percent };
    }

    fn lateTick(run: *BatchRun) u64 {
        const ffi = @import("../../mlx/ffi.zig");
        if (ffi.errorPending()) return 0;
        // The tick reports its own failures to the decoding slots.
        defer ffi.dropLatchedErrorUnless(false);
        return run.tick(run.sch);
    }

    fn onGroupEval(p: *anyopaque) void {
        const run: *BatchRun = @ptrCast(@alignCast(p));
        const g = run.group orelse return;
        g.decode_ns = run.lateTick();
        if (g.decode_ns != 0) log.debug("[batched-prefill] interleaved decode (rows={d})\n", .{g.members.len});
    }

    fn resume_(p: *anyopaque) void {
        @as(*BatchRun, @ptrCast(@alignCast(p))).go();
    }

    fn go(run: *BatchRun) void {
        while (true) {
            while (run.next < run.end) {
                const pi = run.next;
                run.next += 1;
                _ = run.one(pi);
            }
            if (!run.recruit()) return;
            // Once preparation has started, a seventh arrival can still share the forward.
            if (run.waiting_seventh and run.n_group == LATE_ROWS and run.group.?.n == LATE_ROWS - 1 and run.joinedAfterFirstToken()) {
                log.debug("[batched-prefill] seventh arrival during preparation\n", .{});
                run.armInterleave(50);
            }
        }
    }

    /// A group still open takes the first request that joins it from `pending` (no wait: what arrived while its
    /// members got ready), as the group's last member, listed in `sch.prefilling` like the rest.
    fn recruit(run: *BatchRun) bool {
        const g = run.group orelse return false;
        // A split group cannot recruit through its original lead after that slot has been released.
        if (g.done or g.members.len != run.n_group or run.n_group == MAX_BATCH_ROWS or run.len == run.buf.len) return false;
        const sch = run.sch;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        // Past the slots this pass held back, which head `pending`.
        const waiting = admissiblePending(sch);
        const from = @min(run.n_held, waiting.len);
        const i = for (waiting[from..], from..) |s, i| {
            if (run.joins(sch, run.buf[0], s, &run.group_tokens, run.n_group)) break i;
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
        g.members = run.buf[0..run.n_group];
        g.interleave = null;
        return true;
    }

    fn one(run: *BatchRun, pi: usize) AdmitOutcome {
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
        // staircase collapse). A batched prefill's members forward together instead,
        // and prompts with little left to read join several at a time.
        if (pi > 0 and pi >= run.n_group and joinTickOwed(prefillDecodeShare(), run.tick_ns, run.joined_ns, slot)) {
            run.tick_ns = run.tick(sch);
            run.joined_ns = 0;
        }
        var sw = io_util.Stopwatch.init(sch.io);
        defer run.joined_ns +|= sw.read();
        const outcome = run.prefill(sch, slot);
        switch (outcome) {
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
        return outcome;
    }
};

/// One admission -> prefill -> decode tick -> cull pass. `.main` parks while there is no
/// work at all; `.yield` runs inside a media job, so it never parks and never touches the
/// load, unload or gen queues. `.ran` = something advanced.
/// Default non-grouped prefill admission cap per tick (cold/long prompts that cannot join a
/// short-suffix batched prefill group stay bounded to 16 per wave so tight-RAM hosts interleave
/// decode and finish early waves instead of overcommitting memory across 64 cold prompts).
const COLD_PREFILL_TICK_CAP: usize = 16;

/// What this tick admits from `pending`. A batched-prefill group led by the queue's head is admitted alone (`cap` =
/// its size, its pending indices in `order[0..cap]`), so the live decoders tick before the next wave forms from what
/// is left: one forward per wave instead of a group plus a serial rest. Otherwise up to `COLD_PREFILL_TICK_CAP` in
/// queue order, so a head that cannot group is never passed over and cold long prompts stay wave-paced.
const TickAdmit = struct { cap: usize, group: bool };

fn tickAdmitCap(facts: []const prefill_rows.Fact, order: []usize) TickAdmit {
    const n = @min(facts.len, MAX_BATCH_ROWS);
    const group_n = prefill_rows.groupOrder(facts[0..n], order[0..n]);
    if (group_n >= prefill_rows.GROUP_MIN_ROWS and order[0] == 0) return .{ .cap = group_n, .group = true };
    return .{ .cap = @min(n, COLD_PREFILL_TICK_CAP), .group = false };
}

pub fn chatPass(sch: *Scheduler, mode: ChatPassMode) ChatPassResult {
    // 1. Wait for work. Drain pending slots into a local list under lock,
    //    run prefills outside the lock.
    if (mode == .main) {
        _ = followCacheSettings(sch);
        _ = followMemoryPressure(sch);
    }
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
        const waiting = admissiblePending(sch);
        const n_cands = @min(waiting.len, cand_buf.len);
        for (waiting[0..n_cands], 0..) |s, i| {
            cand_buf[i] = .{ .model = @intFromPtr(s.model), .exclusive = slotSingleFlight(sch.no_batched_decode, s) };
            cand_facts[i] = prefill_rows.factOf(s, sch.no_batched_decode);
        }
        var group_order: [MAX_BATCH_ROWS]usize = undefined;
        const admit = tickAdmitCap(cand_facts[0..n_cands], &group_order);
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
            if (admit.group) {
                // Only the group's own rows: an ineligible slot queued between them waits for the next tick.
                var kept: usize = 0;
                for (admit_idx[0..n_admit]) |idx| {
                    if (std.mem.indexOfScalar(usize, group_order[0..admit.cap], idx) == null) continue;
                    admit_idx[kept] = idx;
                    kept += 1;
                }
                n_admit = kept;
            } else n_admit = @min(n_admit, admit.cap);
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
        for (to_prefill[0..n_prefill], 0..) |s, i| tails[i] = slotJoinTail(s);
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
    if (n_prefill > 0 and prefillBatchTokens(sch, &to_prefill, n_prefill, prefillAdmitted, joinsGroup, HELD_DRAIN_AFTER_NS, n_group, group_tokens)) ran = true;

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
    // A cancelled slot finishes like any other, so its cache settles, and past `queue_mu` (the stream locks). One the
    // engine cancelled (SIGTERM's `cancelAllInFlight`) tells its stream, whose reader waits on the stream, not the slot.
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
    for (cancelled[0..n_cancelled]) |s| finishSlot(sch, s, "cancelled");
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
    const mlx = @import("../../mlx/ffi.zig");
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

// A slot may be only partially initialized. Compare its address without formatting its contents.
fn expectSlots(expected: []const *Slot, actual: []const *Slot) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |want, got| try testing.expectEqual(want, got);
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
    const mlx = @import("../../mlx/ffi.zig");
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

test "a failed solo prefill leaves no MLX error for the next decode" {
    const ffi = @import("../../mlx/ffi.zig");
    const abi = @import("../../abi/plugin.zig");
    const Fault = struct {
        called: bool = false,
        delayed: bool,

        fn forward(m: *anyopaque, f: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const fault: *@This() = @ptrCast(m);
            fault.called = f.prefill;
            const oom = "[METAL] Command buffer execution failed: Insufficient Memory.";
            if (fault.delayed) ffi.armLatchingFaultWithForTest(1, oom) else ffi.latchErrorForTest(oom);
            return .refuse(.failed, "solo forward failed");
        }
    };
    const table: abi.ModelTable = .{
        .name = .of("solo_fault"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = &Fault.forward,
        .cache = &.{},
        .weights = &.{},
    };
    for ([_]bool{ false, true }) |delayed| {
        if (delayed and ffi.noGpuBackend()) continue;
        var binding: @import("plugin/config.zig").Binding = .{ .table = &table };
        var served: @import("../../sdk/config/served_context.zig").ServedContext = .{ .state = .decided, .tokens = 128 };
        var t: @import("cache/budget.zig").TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        t.sch.promise_ledger = .{};
        t.sch.gen_reserve_bytes = 0;
        t.sch.live_gen_ms = 0;
        t.sch.no_batched_decode = false;
        t.cfg[0] = .{ .model_type = "solo_fault", .num_hidden_layers = 1, .plugin = &binding, .served = &served };
        var xfm = try @import("modules/shell.zig").moduleShell(testing.allocator, t.cfg[0], ffi.mlx_default_cpu_stream_new());
        defer xfm.deinit();
        var fault: Fault = .{ .delayed = delayed };
        var bound: @import("plugin/driver.zig").Bound = .{ .table = &table, .model = &fault };
        xfm.plugin = &bound;
        defer xfm.plugin = null;
        var tok = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer.initEmptyForTests(testing.allocator, .byte_level_bpe);
        defer tok.deinit();
        t.model[0].transformer = &xfm;
        defer t.model[0].transformer = null;
        t.model[0].tokenizer = &tok;
        defer t.model[0].tokenizer = null;
        const slot = try t.request(0, &.{ 1, 2, 3 });
        defer slot.deinit();
        slot.prefix_cache = null;
        slot.in_pass.store(1, .release);
        defer _ = slot.in_pass.fetchSub(1, .acq_rel);
        ffi.resetFaultChunkForTest();
        defer ffi.resetFaultChunkForTest();
        defer ffi.armLatchingFaultForTest(0);
        slot.boundary_max_tail = 1;
        ffi.latchErrorForTest("earlier decode failure");
        try testing.expectEqual(AdmitOutcome.tail_too_large, prefillAdmitted(&t.sch, slot));
        try testing.expectError(error.MlxFailure, ffi.checkErrorDecode());
        slot.boundary_max_tail = null;
        try testing.expectEqual(AdmitOutcome.errored, prefillAdmitted(&t.sch, slot));
        try testing.expect(fault.called);
        if (delayed) try testing.expect(ffi.latchingFaultFiredForTest());
        try ffi.checkErrorDecode();
        try testing.expectEqualStrings("OutOfMemory", slot.error_code orelse return error.MissingSlotError);
    }
}

test "a failed prefill drains cancellation after submission" {
    try expectLatePrefillError(error.Cancelled);
}

test "a failed module prefill drains an error reported after the call returns" {
    try expectLatePrefillError(error.EngineFailed);
}

fn expectLatePrefillError(cause: anyerror) !void {
    const ffi = @import("../../mlx/ffi.zig");
    if (ffi.noGpuBackend()) return error.SkipZigTest;
    var slot: Slot = undefined;
    ffi.resetFaultChunkForTest();
    defer ffi.resetFaultChunkForTest();
    defer ffi.armLatchingFaultForTest(0);
    try testing.expectEqual(cause, settlePrefillFailure(&slot, cause));
    ffi.armLatchingFaultWithForTest(1, "[METAL] Command buffer execution failed: Insufficient Memory.");
    for ([_]anyerror{ error.PrefillHeldForMemory, error.BoundaryTailTooLarge, error.QsaHistoryGap }) |control| {
        try testing.expectEqual(control, settlePrefillFailure(&slot, control));
    }
    try testing.expect(!ffi.latchingFaultFiredForTest());
    try testing.expectEqual(error.OutOfMemory, settlePrefillFailure(&slot, cause));
    try testing.expect(ffi.latchingFaultFiredForTest());
    try ffi.checkErrorDecode();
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

    try testing.expect(prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, HELD_DRAIN_AFTER_NS, 0));
    try expectSlots(&.{small}, Stub.prefilled[0..Stub.n]);
    try expectSlots(&.{ warm_a, warm_c, queued }, sch.pending.items);
    for (batch) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
    try testing.expectEqual(@as(usize, 0), sch.n_prefilling);
}

test "a request held after checking its cache entry out gives the entry back" {
    const mlx = @import("../../mlx/ffi.zig");
    const TwoModels = @import("cache/budget.zig").TwoModels;
    const admit = @import("admission/admit.zig");
    admit.installSchedulerHooks(true);
    defer admit.installSchedulerHooks(false);
    var tok = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer.initEmptyForTests(testing.allocator, .byte_level_bpe);
    defer tok.deinit();
    var t: TwoModels = .{};
    try t.init(1);
    defer t.deinit();
    var xfm = try @import("modules/shell.zig").moduleShell(testing.allocator, t.cfg[0], mlx.mlx_default_cpu_stream_new());
    defer xfm.deinit();
    t.model[0].transformer = &xfm;
    defer t.model[0].transformer = null;
    t.model[0].tokenizer = &tok;
    defer t.model[0].tokenizer = null;
    try t.save(0, 3000, 8, 20_000);
    // Another model's request is over but not freed by the loop yet: this one is held until it is.
    try t.sch.cleanup_queue.append(testing.allocator, try t.request(1, &.{1}));
    const ids = TwoModels.prompt(4096, 100_000);
    const slot = try t.request(0, &ids);
    defer slot.deinit();
    t.leaveFree(admit.prefillAdmissionBill(&t.cfg[0], ids.len, 16, .dense, null, .{}).needed - 90 * TwoModels.MIB);
    // The restore gave the slot its entry (`checkoutRestored`) before admission held it.
    const entries = &t.model[0].prefix_cache.?.entries;
    entries.items[0].checked_out_by = @intFromPtr(slot);
    try testing.expectEqual(AdmitOutcome.held, prefillAdmitted(&t.sch, slot));
    try testing.expectEqual(@as(?usize, null), entries.items[0].checked_out_by);
}

test "requests with little to read join between two ticks while the decoders keep their share" {
    const Stub = struct {
        var ticks: usize = 0;
        var tick_ns: u64 = 0;
        fn tick(_: *Scheduler) u64 {
            ticks += 1;
            return tick_ns;
        }
        fn prefill(sch: *Scheduler, _: *Slot) AdmitOutcome {
            std.Io.sleep(sch.io, .fromMilliseconds(1), .awake) catch {};
            return .decoding;
        }
    };
    const scheduler_mod = @import("server_root").mlx_scheduler;
    const share = scheduler_mod.prefill_decode_share;
    defer scheduler_mod.prefill_decode_share = share;
    var prompt: [65]u32 = @splat(7);
    var entry: @import("../../host/registry/registry.zig").LoadedModel = undefined;
    entry.transformer = null;
    var slots: [6]Slot = undefined;
    var batch: [slots.len]*Slot = undefined;
    // A prefill of 1 ms or more owes a tick of 0.1 ms, never one of an hour. The fifth prompt is one token too long to join.
    for ([_]f32{ 0.25, 0.25, 0, 0 }, [_]u64{ std.time.ns_per_hour, std.time.ns_per_ms / 10, std.time.ns_per_hour, std.time.ns_per_ms / 10 }, [_]usize{ 2, 5, 2, 5 }) |s_live, tick_ns, want| {
        scheduler_mod.prefill_decode_share = s_live;
        for (&slots, &batch, 0..) |*s, *b, i| {
            s.model = &entry;
            s.full_prompt = prompt[0..if (i == 4) 65 else 64];
            s.skip_prefix_cache = true;
            s.in_pass = .init(1);
            b.* = s;
        }
        var sch: Scheduler = undefined;
        recruitTestScheduler(&sch, &batch);
        Stub.ticks = 0;
        Stub.tick_ns = tick_ns;
        var run: BatchRun = .{ .sch = &sch, .buf = &batch, .len = batch.len, .prefill = Stub.prefill, .joins = joinsNone, .drain_after_ns = HELD_DRAIN_AFTER_NS, .n_group = 0, .end = batch.len, .tick = Stub.tick };
        run.go();
        try testing.expectEqual(want, Stub.ticks);
    }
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

    try testing.expect(prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, HELD_DRAIN_AFTER_NS, 3));
    try expectSlots(&batch, Stub.started[0..Stub.n_started]);
    try expectSlots(&.{ &slots[2], &slots[1], &slots[0], &slots[3] }, Stub.finished[0..Stub.n_finished]);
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
    sch.gen_reserve_bytes = 0;
    @memcpy(sch.prefilling[0..batch.len], batch);
    sch.prefilling_from = 0;
    sch.n_prefilling = batch.len;
}

test "a batched prefill takes nothing queued behind a slot held beyond the bound" {
    // Bar: the held slot does not join (too long to group), and the joinable one behind it is not taken past it.
    RecruitStub.reset();
    var slots: [3]Slot = undefined;
    for (&slots) |*s| {
        s.in_pass = .init(0);
        s.held_sw = null;
        s.cancelled = .init(false);
    }
    slots[1].held_sw = io_util.Stopwatch.init(testing.io);
    slots[1].held_sw.?.started_at.nanoseconds -= 60 * std.time.ns_per_s;
    RecruitStub.other = &slots[1];
    var buf: [16]*Slot = undefined;
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    var sch: Scheduler = undefined;
    recruitTestScheduler(&sch, buf[0..1]);
    defer sch.pending.deinit(testing.allocator);
    try sch.pending.appendSlice(testing.allocator, &.{ &slots[1], &slots[2] });

    _ = prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, HELD_DRAIN_AFTER_NS, 1);
    try expectSlots(&.{&slots[0]}, RecruitStub.started[0..RecruitStub.n_started]);
    try expectSlots(&.{ &slots[1], &slots[2] }, sch.pending.items);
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

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, HELD_DRAIN_AFTER_NS, 1));
    try expectSlots(&.{ &slots[0], &slots[1], &slots[2], &slots[3] }, RecruitStub.started[0..RecruitStub.n_started]);
    try expectSlots(&.{ &slots[3], &slots[2], &slots[1], &slots[0] }, RecruitStub.finished[0..RecruitStub.n_finished]);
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

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, HELD_DRAIN_AFTER_NS, 1));
    try expectSlots(&.{&slots[0]}, RecruitStub.started[0..RecruitStub.n_started]);
    try testing.expectEqual(@as(usize, 0), RecruitStub.joins_asked);

    RecruitStub.reset();
    RecruitStub.other = &slots[2];
    RecruitStub.held = &slots[1];
    buf[0] = &slots[0];
    _ = slots[0].in_pass.fetchAdd(1, .acq_rel);
    recruitTestScheduler(&sch, buf[0..1]);
    try sch.pending.appendSlice(testing.allocator, &.{ &slots[2], &slots[1] });
    _ = prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, HELD_DRAIN_AFTER_NS, 1);
    try expectSlots(&.{ &slots[0], &slots[1] }, RecruitStub.started[0..RecruitStub.n_started]);
    try expectSlots(&.{ &slots[1], &slots[2] }, sch.pending.items);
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

    try testing.expect(prefillBatch(&sch, &buf, 1, RecruitStub.prefill, RecruitStub.joins, HELD_DRAIN_AFTER_NS, 1));
    try expectSlots(&.{ &slots[0], &slots[1] }, RecruitStub.finished[0..RecruitStub.n_finished]);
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

    _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, HELD_DRAIN_AFTER_NS, 0);
    try expectSlots(&.{&slots[2]}, sch.pending.items);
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
        _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, 0, 0);
        sch.pending.clearRetainingCapacity(); // the next admission takes them again
        Stub.live -|= 1;
    }
    try testing.expect(Stub.w_ran);
    for (&slots) |*s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
}

test "tickAdmitCap: a group led by the queue's head is admitted alone, anything else in queue order" {
    var order: [MAX_BATCH_ROWS]usize = undefined;
    const cold: [MAX_BATCH_ROWS]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = false, .tail = 2200 });
    try testing.expectEqual(TickAdmit{ .cap = COLD_PREFILL_TICK_CAP, .group = false }, tickAdmitCap(&cold, &order));

    // 16 distinct ~900-token prompts: the first wave fills the token budget, the rest wait for the next tick.
    const burst: [16]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = 900 });
    const wave = tickAdmitCap(&burst, &order);
    try testing.expect(wave.group);
    try testing.expectEqual(prefill_rows.GROUP_MAX_TOKENS / 900, wave.cap);

    // Ineligible slots between the group's rows are not its members.
    var mixed: [6]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = 64 });
    mixed[1].eligible = false;
    const m = tickAdmitCap(&mixed, &order);
    try testing.expectEqual(TickAdmit{ .cap = 5, .group = true }, m);
    try testing.expectEqual(@as(?usize, null), std.mem.indexOfScalar(usize, order[0..m.cap], 1));

    // A head that cannot group is admitted in queue order, not passed over by the group behind it.
    var blocked: [6]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = 64 });
    blocked[0].eligible = false;
    try testing.expectEqual(TickAdmit{ .cap = 6, .group = false }, tickAdmitCap(&blocked, &order));

    // Two eligible rows are below GROUP_MIN_ROWS: the cold path.
    const pair: [2]prefill_rows.Fact = @splat(.{ .model = 1, .eligible = true, .tail = 64 });
    try testing.expect(!tickAdmitCap(&pair, &order).group);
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
    _ = prefillBatch(&sch, &batch, batch.len, Stub.prefill, joinsNone, HELD_DRAIN_AFTER_NS, 0);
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
    _ = prefillBatch(&sch, &wave2, wave2.len, Stub.prefill, joinsNone, HELD_DRAIN_AFTER_NS, 0);
    try testing.expectEqual(@as(usize, 24), Stub.decoded);
    try testing.expectEqual(@as(usize, 8), sch.pending.items.len);
}

test "late prefill: the first short row leaves a single group behind it" {
    const Stub = struct {
        var finished: [8]*Slot = undefined;
        var count: usize = 0;
        var hold: ?*Slot = null;
        var failed: ?*Slot = null;
        var ended = false;
        var late_join: ?*Slot = null;
        var tick_error = false;
        var inherited_error = false;
        var tick_after: ?usize = null;
        var started: usize = 0;
        var started_at_tick: usize = 0;
        fn join(_: *Scheduler, _: *Slot, _: *Slot, _: *usize, _: usize) bool {
            return true;
        }
        fn prefill(sch: *Scheduler, s: *Slot) AdmitOutcome {
            started += 1;
            if (s == hold) return .held;
            if (s == failed) {
                if (ended) return .finished;
                @import("../../mlx/ffi.zig").latchErrorForTest("solo prefill failed");
                return .errored;
            }
            if (prefill_rows.forSlot(s)) |g| {
                g.n += 1;
                defer g.n -= 1;
                if (late_join) |new| {
                    late_join = null;
                    sch.pending.append(testing.allocator, new) catch unreachable;
                }
                g.rest(g.rest_ctx);
                if (s == g.members[g.members.len - 1]) if (g.interleave) |h| h.tick.call(h.tick.ctx);
            }
            finished[count] = s;
            count += 1;
            return .decoding;
        }
        fn tick(_: *Scheduler) u64 {
            std.debug.assert(tick_after == null);
            tick_after = count;
            started_at_tick = started;
            inherited_error = @import("../../mlx/ffi.zig").errorPending();
            if (tick_error) @import("../../mlx/ffi.zig").latchErrorForTest("failed nested decode");
            return 19;
        }
    };
    const device = @import("../../mlx/device.zig");
    const gpu = device.device_override;
    defer device.device_override = gpu;
    const scheduler_mod = @import("server_root").mlx_scheduler;
    const share = scheduler_mod.prefill_decode_share;
    defer scheduler_mod.prefill_decode_share = share;
    var model: @import("../../host/registry/registry.zig").LoadedModel = undefined;
    var live: Slot = undefined;
    live.model = &model;
    live.request_start_ts = .zero;
    live.finished = false;
    live.error_code = null;
    var slots: [8]Slot = undefined;
    var buf: [slots.len]*Slot = undefined;
    const Case = enum { late, one_token, recruited, small, peer, cancelled, no_token, unpublished, logprobs, disabled, custom_share, other_gpu, other_count, held_first, held_next, failed_first, failed_one, finished_one, bad_tick, bad_one, during };
    for (std.enums.values(Case)) |case| {
        device.device_override = .{ .gen = 16, .apple_suffix = if (case == .other_gpu) 'p' else 's' };
        scheduler_mod.prefill_decode_share = if (case == .disabled) 0 else if (case == .custom_share) 0.1 else 0.25;
        const ffi = @import("../../mlx/ffi.zig");
        const pending = ffi.errorPending();
        defer ffi.dropLatchedErrorUnless(pending);
        Stub.tick_after = null;
        Stub.inherited_error = false;
        Stub.started = 0;
        Stub.late_join = null;
        Stub.tick_error = case == .bad_tick or case == .bad_one;
        live.first_token_ns = if (case == .no_token) 0 else 100;
        live.early_first = if (case == .small) 7 else null;
        live.logprobs_n = if (case == .logprobs) 1 else 0;
        live.legacy_gen = null;
        live.completion_tokens = if (case == .unpublished or case == .small) 0 else 1;
        live.cancelled = .init(case == .cancelled);
        const batch = buf[0..@as(usize, if (case == .other_count) 8 else 7)];
        for (slots[0..batch.len], batch) |*s, *b| {
            s.model = &model;
            s.request_start_ts = .fromNanoseconds(101);
            s.max_tokens = if (case == .one_token or case == .bad_one or case == .failed_one or case == .finished_one) 1 else 64;
            s.in_pass = .init(1);
            s.held_sw = null;
            b.* = s;
        }
        if (case == .peer) slots[3].request_start_ts = .fromNanoseconds(100);
        Stub.hold = if (case == .held_first) batch[0] else if (case == .held_next) batch[1] else null;
        Stub.ended = case == .finished_one;
        Stub.failed = if (case == .failed_first or case == .failed_one or Stub.ended) batch[0] else null;
        Stub.count = 0;
        var sch: Scheduler = undefined;
        recruitTestScheduler(&sch, batch);
        defer sch.pending.deinit(testing.allocator);
        defer sch.decoding.deinit(testing.allocator);
        try sch.decoding.append(testing.allocator, &live);
        const tokens: usize = if (case == .small) 3615 else 6054;
        const initial = if (case == .recruited or case == .during) batch.len - 1 else batch.len;
        if (initial < batch.len) {
            batch[initial].in_pass = .init(0);
            if (case == .during) Stub.late_join = batch[initial] else try sch.pending.append(testing.allocator, batch[initial]);
            sch.n_prefilling = initial;
        }
        var run: BatchRun = .{ .sch = &sch, .buf = &buf, .len = initial, .prefill = Stub.prefill, .joins = Stub.join, .drain_after_ns = 0, .n_group = initial, .group_tokens = tokens, .end = initial, .tick = Stub.tick };
        var group = prefill_rows.Group{ .members = batch[0..initial], .rest = BatchRun.resume_, .rest_ctx = &run };
        defer group.deinit();
        run.group = &group;
        prefill_rows.active = &group;
        defer prefill_rows.active = null;
        if (run.lateCandidate()) run.startLate(&group) else run.go();
        const tick_after: ?usize = switch (case) {
            .late, .recruited, .one_token, .bad_tick, .bad_one => 1,
            .small, .during, .failed_first, .failed_one, .finished_one => 0,
            else => null,
        };
        try testing.expectEqual(tick_after, Stub.tick_after);
        try testing.expect(!Stub.inherited_error);
        try testing.expectEqual(pending, ffi.errorPending());
        if (Stub.failed != null) try testing.expectEqual(batch.len, Stub.started_at_tick);
        if (case == .late or case == .small)
            try testing.expectEqual(@as(u8, if (case == .small) 50 else 40), group.interleave.?.percent);
        if (case == .one_token or case == .bad_one) {
            try testing.expectEqual(@as(usize, 1), Stub.started_at_tick);
            try testing.expectEqual(@as(?u64, 19), run.tick_ns);
        }
        try testing.expectEqual(@as(u64, if (tick_after == null or case == .one_token or case == .bad_one) 0 else 19), group.decode_ns);
        const held: []const *Slot = if (case == .held_first) batch else if (case == .held_next) batch[1..] else &.{};
        try expectSlots(held, sch.pending.items);
        try testing.expectEqual(batch.len, sch.prefilling_from);
        for (batch) |s| try testing.expectEqual(@as(u32, 0), s.in_pass.load(.acquire));
        try testing.expectEqual(batch.len - held.len - @intFromBool(Stub.failed != null), Stub.count);
        const solo: usize = @intFromBool(case == .late or case == .recruited or case == .held_next or case == .one_token or Stub.tick_error);
        if (solo != 0) try testing.expectEqual(batch[0], Stub.finished[0]);
        for (Stub.finished[solo..Stub.count], 1..) |s, i| try testing.expectEqual(batch[batch.len - i], s);
    }
}
