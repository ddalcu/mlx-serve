//! The inference loop: work-pending checks, side-queue drains, the main loop.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const sleep_inhibit = @import("sleep_inhibit.zig");
const keep_awake = @import("keep_awake.zig");
const testing = std.testing;

const reviseHotCacheBudgets = @import("../scheduler.zig").reviseHotCacheBudgets;
const persistAtShutdown = @import("../scheduler.zig").persistAtShutdown;
const settleSlotCache = @import("../commit.zig").settleSlotCache;
const releasePromise = @import("../admission/pending.zig").releasePromise;
const finish_mod = @import("../finish.zig");
const recordSlotCleanup = finish_mod.recordSlotCleanup;
const releasePluginSlot = finish_mod.releasePluginSlot;
const publishHotCacheResidency = @import("../cache/budget.zig").publishHotCacheResidency;
const doLoadOnInferenceThread = @import("../load.zig").doLoadOnInferenceThread;
const loadErrorName = @import("../../../host/media_jobs/plugin/engine.zig").loadErrorName;
const VisionEncodeRequest = @import("../media_encode.zig").VisionEncodeRequest;
const EmbedRequest = @import("../media_encode.zig").EmbedRequest;
const runVisionEncode = @import("../media_encode.zig").runVisionEncode;
const takeOldestLocked = @import("../media_encode.zig").takeOldestLocked;
const runEmbedRequest = @import("../media_encode.zig").runEmbedRequest;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Transformer = @import("../transformer.zig").Transformer;
const MAX_BATCH_GROUP = @import("../scheduler.zig").MAX_BATCH_GROUP;
const Slot = @import("../slot.zig").Slot;
const chatPass = @import("../step.zig").chatPass;
const warm_requests = @import("../warm_requests.zig");
const runLoadRequest = @import("load_requests.zig").runLoadRequest;
const runUnloadRequest = @import("load_requests.zig").runUnloadRequest;
const LoadRequest = @import("../../../host/gpu_thread/requests.zig").LoadRequest;
const GenRequest = @import("../../../host/gpu_thread/requests.zig").GenRequest;
const MAX_MERGED_WEIGHT = @import("../../../host/gpu_thread/requests.zig").MAX_MERGED_WEIGHT;
const UnloadRequest = @import("../../../host/gpu_thread/requests.zig").UnloadRequest;
const CacheExportRequest = @import("../../../host/gpu_thread/requests.zig").CacheExportRequest;
const CacheImportRequest = @import("../../../host/gpu_thread/requests.zig").CacheImportRequest;
const peer_transfer = @import("../cache/peer_transfer.zig");
const ThreadCtx = @import("thread.zig").ThreadCtx;
const signalStarted = @import("thread.zig").signalStarted;
const recordLoadError = @import("thread.zig").recordLoadError;
const runGenRequests = @import("media_runner.zig").runGenRequests;
const takeGenBatchLocked = @import("media_runner.zig").takeGenBatchLocked;
const runQueuedLive = @import("media_runner.zig").runQueuedLive;

pub fn hasWorkPendingLocked(sch: *const Scheduler) bool {
    return sch.pending.items.len > 0 or
        sch.decoding.items.len > 0 or
        sch.vision_queue.items.len > 0 or
        sch.embed_queue.items.len > 0 or
        sch.cleanup_queue.items.len > 0 or
        sch.load_queue.items.len > 0 or
        sch.gen_queue.items.len > 0 or
        sch.unload_queue.items.len > 0 or
        sch.cache_export_queue.items.len > 0 or
        sch.cache_import_queue.items.len > 0 or
        warm_requests.owesStepLocked(sch);
}

pub const idleEvictTickMs = @import("../../../host/http/server.zig").idleEvictTickMs;

pub fn inferenceLoop(ctx: ThreadCtx) void {
    const sch = ctx.scheduler;
    const params = ctx.params;
    defer sch.inference_done.store(true, .release);
    // Covers shutdown and startup-load failure.
    defer sleep_inhibit.release();
    defer keep_awake.park(sch.io);

    // ── Phase A1 → Plan 05: load runs on this thread (mlx GPU stream
    //    binding). On failure, mark the entry `.error_state` in the
    //    registry AND set load_failed so `Scheduler.init`'s parent sees
    //    the same shape it always has.
    //
    // Headless boot (`no_initial_load`): start with NO primary model. The
    // server runs idle until a chat or media model is loaded on demand via
    // `/v1/load-model` (or a request targeting a discovered id). Used by the
    // app's "start headless, load gen on demand" flow.
    if (params.no_initial_load) {
        log.info("Headless: no primary model loaded; models load on demand.\n", .{});
        signalStarted(sch);
    } else {
        // Startup load runs before the wait loop can acquire.
        sleep_inhibit.setActive(true);
        // `.loading` while it runs, so the startup responder's `/v1/load-progress` lists it.
        sch.registry.mutex.lockUncancelable(sch.io);
        _ = sch.registry.tryBeginLoadLocked(params.entry);
        sch.registry.mutex.unlock(sch.io);
        if (doLoadOnInferenceThread(sch, params, false)) |_| {
            // A media boot bypasses both the transformer loader and runLoadRequest.
            if (params.entry.media_plugin != null) _ = mlx.applyWiredPolicy();
            log.info("Model ready (loaded on inference thread).\n", .{});
            signalStarted(sch);
        } else |err| {
            recordLoadError(sch, loadErrorName(err));
            sch.registry.mutex.lockUncancelable(sch.io);
            sch.registry.markErrorLocked(params.entry, loadErrorName(err));
            sch.registry.mutex.unlock(sch.io);
            signalStarted(sch);
            return;
        }
    }

    while (!sch.shutdown.load(.acquire)) {
        // Phase D: cold-load drain. Process ONE load per tick — loading a
        // model is heavy (~seconds; weight read + JIT compile + warmup)
        // and we want the rest of the inference loop to stay responsive.
        // Other pending loads wait in queue and get picked up next tick.
        var load_req: ?*LoadRequest = null;
        // Media-gen + unload work items (one per tick, like load — both are
        // heavy and we re-check the loop between them). A gen job owns the
        // loop until it returns; chat runs between its steps (`GenYield`).
        // Decision jobs queued back to back for one model run as one pass
        // (`takeMergeable`).
        var gen_batch: [MAX_MERGED_WEIGHT]*GenRequest = undefined;
        var gen_n: usize = 0;
        var unload_req: ?*UnloadRequest = null;
        sch.auxiliary_work_active.store(true, .release);
        runQueuedLive(sch);
        {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            if (sch.load_queue.items.len > 0) {
                load_req = sch.load_queue.orderedRemove(0);
            }
            if (sch.unload_queue.items.len > 0) {
                unload_req = sch.unload_queue.orderedRemove(0);
            }
            gen_n = takeGenBatchLocked(sch, &gen_batch);
        }
        _ = drainSideQueues(sch);
        if (load_req) |req| runLoadRequest(sch, req);
        if (unload_req) |req| runUnloadRequest(sch, req);
        if (load_req != null or unload_req != null) reviseHotCacheBudgets(sch, load_req == null);
        if (unload_req != null) sch.budget_revise_sw = io_util.Stopwatch.init(sch.io);
        if (gen_n > 0) runGenRequests(sch, gen_batch[0..gen_n]);
        warm_requests.tick(sch);
        sch.auxiliary_work_active.store(false, .release);
        if (chatPass(sch, .main) == .shutdown) break;
    }
    warm_requests.stop(sch);
    persistAtShutdown(sch);
}

/// Cleanup, vision and embed work, drained on the inference thread. Returns
/// whether there was any.
pub fn drainSideQueues(sch: *Scheduler) bool {
    // 0a. Drain slots queued for cleanup. Conn threads hand finished
    //     slots here in `complete()` — we own the mlx stream binding,
    //     so freeing per-slot KVCache + vision_embeddings + ssm_entries
    //     is safe here even though those slots' arrays might trigger
    //     real GPU memory release on refcount-zero.
    var cleanup_batch: [MAX_BATCH_GROUP]*Slot = undefined;
    var cleanup_n: usize = 0;
    // 0b. Drain any pending vision/embed work. These run synchronously on
    //     behalf of conn threads waiting in `encodeVision` /
    //     `computeEmbedding`. Processed here (not concurrently with decode
    //     ticks) so they share the inference thread's mlx stream cleanly.
    var vision_batch: [4]*VisionEncodeRequest = undefined;
    var vision_n: usize = 0;
    var embed_batch: [4]*EmbedRequest = undefined;
    var embed_n: usize = 0;
    var export_batch: [4]*CacheExportRequest = undefined;
    var export_n: usize = 0;
    var import_batch: [4]*CacheImportRequest = undefined;
    var import_n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        while (cleanup_n < cleanup_batch.len and sch.cleanup_queue.items.len > 0) {
            cleanup_batch[cleanup_n] = sch.cleanup_queue.orderedRemove(0);
            cleanup_n += 1;
        }
        vision_n = takeOldestLocked(VisionEncodeRequest, &sch.vision_queue, &vision_batch);
        embed_n = takeOldestLocked(EmbedRequest, &sch.embed_queue, &embed_batch);
        while (export_n < export_batch.len and sch.cache_export_queue.items.len > 0) {
            export_batch[export_n] = sch.cache_export_queue.orderedRemove(0);
            export_n += 1;
        }
        while (import_n < import_batch.len and sch.cache_import_queue.items.len > 0) {
            import_batch[import_n] = sch.cache_import_queue.orderedRemove(0);
            import_n += 1;
        }
    }
    var cleanup_xfms: [MAX_BATCH_GROUP]?*const Transformer = undefined;
    for (cleanup_batch[0..cleanup_n], 0..) |s, i| {
        cleanup_xfms[i] = s.model.transformer;
        // `complete()` can take a slot off `decoding` before the cull that gives its promise back.
        releasePromise(sch, s);
        // Decode-phase cancel: `complete()` pulled this slot straight
        // into the cleanup queue, so it never went through finishSlot
        // and its committed KV (prompt + every emitted token) would die
        // right here with the slot. Commit it first — the same guards
        // as a normal finish apply inside (pad-only / error / vision /
        // empty all decline) — then flush what was committed to the
        // SSD tier, since no finishSlot will. Normally-finished slots
        // arrive here with `finished` already set (finishSlot committed
        // them) and skip; an errored slot commits nothing.
        // Runs on the inference thread — the sole mlx caller — which is
        // what makes the refcount-sharing snapshot legal here.
        const commits = s.cancelled.load(.acquire) and s.error_code == null;
        if (!s.finished) settleSlotCache(sch, s, commits);
        if (!s.finished and commits) {
            if (s.prefix_cache) |hc| {
                if (s.model.transformer) |xf| hc.flushPendingDisk(xf.s);
            }
        }
        recordSlotCleanup(sch.metrics, s);
        // Second slot-end path (a decode-phase cancel never reaches finishSlot); the
        // record must not outlive the bytes `s.deinit()` frees.
        if (s.prefix_cache) |hc| hc.releaseCheckout(@intFromPtr(s), "slot cleanup");
        if (s.prefix_cache) |hc| for (hc.entries.items) |*e| if (e.saved_by == @intFromPtr(s)) {
            e.saved_by = null;
        };
        releasePluginSlot(s);
        if (s.model.transformer) |xfm| if (xfm.qwen4Trunk()) |t| t.resetQsaPooledRope();
        s.deinit();
    }
    if (cleanup_n > 0) {
        publishHotCacheResidency(sch);
        // Sample after `s.deinit()` so cancelling a group's final live slot drops its warm pool first.
        var warm_ssm_pool = false;
        for (cleanup_xfms[0..cleanup_n]) |xfm| {
            warm_ssm_pool = warm_ssm_pool or finish_mod.keepsWarmPool(xfm);
        }
        // finishSlot's clear ran before these slots were freed, and a decode-phase cancel never reached it.
        if (finish_mod.returnsPoolOnCleanup(warm_ssm_pool)) _ = mlx.mlx_clear_cache();
    }
    for (vision_batch[0..vision_n]) |req| runVisionEncode(sch, req);
    for (embed_batch[0..embed_n]) |req| runEmbedRequest(sch, req);
    for (export_batch[0..export_n]) |req| peer_transfer.runCacheExportRequest(sch, req);
    for (import_batch[0..import_n]) |req| peer_transfer.runCacheImportRequest(sch, req);
    return cleanup_n + vision_n + embed_n + export_n + import_n > 0;
}

// ── tests ──

test "a request that is over gives back its own memory promise and no other" {
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    const scheduler_mod = @import("../scheduler.zig");
    const slotHoldsForMemory = @import("../admission/pending.zig").slotHoldsForMemory;
    const GB: u64 = 1 << 30;
    const Bill = struct {
        // Two fit side by side with the margin, a third does not.
        fn numbers(_: *const @import("../../../sdk/config/model.zig").ModelConfig, _: usize, _: u32, _: @import("../transformer.zig").KVQuantConfig, _: bool) [2]u64 {
            return .{ 10 * GB, 25 * GB };
        }
    };
    const numbers_before = scheduler_mod.globals().prefill_admission_numbers;
    defer scheduler_mod.globals().prefill_admission_numbers = numbers_before;
    scheduler_mod.globals().prefill_admission_numbers = &Bill.numbers;
    const How = enum { ended, client_left, cleaned_late };
    for ([_]How{ .ended, .client_left, .cleaned_late }) |how| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        var xfm = try @import("../modules/shell.zig").moduleShell(testing.allocator, t.cfg[0], @import("../../../mlx/ffi.zig").mlx_default_cpu_stream_new());
        defer xfm.deinit();
        t.model[0].transformer = &xfm;
        defer t.model[0].transformer = null;
        const sch = &t.sch;
        sch.allocator = testing.allocator;
        sch.queue_cond = .init;
        sch.submit_cond = .init;
        sch.in_flight = 3;
        sch.gen_reserve_bytes = 0;
        sch.promise_ledger = .{};
        if (how != .cleaned_late) {
            const long = try t.request(0, &.{1}); // `deinit` frees what is still in a list
            try testing.expect(!slotHoldsForMemory(sch, long));
            try sch.decoding.append(testing.allocator, long);
        }
        const short = try t.request(0, &.{2});
        try testing.expect(!slotHoldsForMemory(sch, short));
        if (how == .cleaned_late) {
            // `complete()` unlists it and waits for the pass that has it: the next request finds nobody live.
            const alone = try t.request(0, &.{4});
            short.in_pass = .init(1);
            try sch.decoding.append(testing.allocator, short);
            const reader = try std.Thread.spawn(.{}, scheduler_mod.complete, .{ sch, short });
            var listed: usize = 1;
            while (listed > 0) {
                std.Thread.yield() catch {};
                sch.queue_mu.lockUncancelable(sch.io);
                defer sch.queue_mu.unlock(sch.io);
                listed = sch.decoding.items.len;
            }
            const early = drainSideQueues(sch);
            const held = slotHoldsForMemory(sch, alone);
            sch.decoding.appendAssumeCapacity(alone);
            _ = short.in_pass.fetchSub(1, .acq_rel);
            reader.join();
            try testing.expect(!early and !held);
            try testing.expect(drainSideQueues(sch));
            try testing.expectEqual(alone.memory_promised, sch.promise_ledger.promised);
            continue;
        }
        try sch.decoding.append(testing.allocator, short);
        const next = try t.request(0, &.{3});
        try sch.pending.append(testing.allocator, next);
        try testing.expect(slotHoldsForMemory(sch, next));
        // Its connection thread is faster than the pass that would have culled it.
        short.finished = how == .ended;
        scheduler_mod.complete(sch, short);
        try testing.expect(drainSideQueues(sch));
        try testing.expect(!slotHoldsForMemory(sch, next));
        try testing.expectEqual(20 * GB, sch.promise_ledger.promised);
    }
}
