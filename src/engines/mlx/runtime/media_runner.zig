//! Media-gen jobs on the inference thread, and chat yielding between their steps.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const pool = @import("../../../mlx/pool.zig");
const gen_sse = @import("../../../host/media_jobs/sse.zig");
const media_progress = @import("../../../sdk/media/progress.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const system = @import("../../../sdk/util/system.zig");
const currentGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").currentGpuMemoryCeiling;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const preflight = @import("preflight.zig");
const loadRequirementBytes = preflight.loadRequirementBytes;
const status = @import("../../../host/status.zig");
const testing = std.testing;

const decodeShareBudgetNs = @import("../prefill_interleave.zig").decodeShareBudgetNs;
const invalidateDecodeClocks = @import("../prefill_interleave.zig").invalidateDecodeClocks;
const interleaveDecodeTick = @import("../prefill_interleave.zig").interleaveDecodeTick;
const Scheduler = @import("../scheduler.zig").Scheduler;
const ChatPassResult = @import("../step.zig").ChatPassResult;
const chatPass = @import("../step.zig").chatPass;
const GenRequest = @import("../../../host/gpu_thread/requests.zig").GenRequest;
const MAX_MERGED_WEIGHT = @import("../../../host/gpu_thread/requests.zig").MAX_MERGED_WEIGHT;
const takeMergeable = @import("../../../host/gpu_thread/requests.zig").takeMergeable;
const takeLive = @import("../../../host/gpu_thread/requests.zig").takeLive;
const scheduler_mod = @import("../scheduler.zig");
const cache_budget = @import("../cache/budget.zig");
const VisionEncodeRequest = @import("../media_encode.zig").VisionEncodeRequest;
const runVisionEncode = @import("../media_encode.zig").runVisionEncode;
const takeOldestLocked = @import("../media_encode.zig").takeOldestLocked;
const EmbedRequest = @import("../media_encode.zig").EmbedRequest;
const runEmbedRequest = @import("../media_encode.zig").runEmbedRequest;

/// Chat's share of wall time while a media job runs: equal, so neither side starves.
const GEN_CHAT_SHARE: f32 = 0.5;

/// Chat's turn while a media job owns the inference thread (`gen_sse.Yield`): at each
/// step boundary chat runs for as long as the step took, and while a pure-CPU stage
/// runs on a worker (`gen_sse.offload`) chat runs until it is done.
const GenYield = struct {
    sch: *Scheduler,
    step_sw: io_util.Stopwatch,
    engaged: bool = false,
    streaming: bool = false,
    debt_ns: u64 = 0,
    other_added: u64 = 0,
    other_freed: u64 = 0,
    /// The job started inside a chat prefill's chunk boundary: that prefill is paused with its
    /// state in `sch.prefilling` and `boundary_*`, which a full `chatPass` admission would
    /// overwrite. Only the decoding streams tick; pending requests wait for the job.
    decode_only: bool = false,

    fn noteOther(gy: *GenYield, before: u64, after: u64) void {
        gy.other_added +|= after -| before;
        gy.other_freed +|= before -| after;
    }

    fn pass(gy: *GenYield) ChatPassResult {
        const before = system.memoryNow().active;
        defer gy.noteOther(before, system.memoryNow().active);
        const r = if (gy.decode_only)
            (if (interleaveDecodeTick(gy.sch) > 0) ChatPassResult.ran else ChatPassResult.idle)
        else
            chatPass(gy.sch, .yield);
        if (r == .ran and !gy.engaged) {
            gy.engaged = true;
            log.debug("[gen-yield] engaged: chat runs between media steps\n", .{});
        }
        return r;
    }

    fn step(ctx: *anyopaque) void {
        const gy: *GenYield = @ptrCast(@alignCast(ctx));
        // Each speaker checks cancellation here. Motion and chat get their turns
        // between groups. Serving them per speaker multiplies the interruption.
        if (gy.streaming) return;
        const before = system.memoryNow().active;
        runQueuedLive(gy.sch);
        gy.noteOther(before, system.memoryNow().active);
        gy.share();
    }

    fn share(gy: *GenYield) void {
        const budget = decodeShareBudgetNs(gy.step_sw.read(), GEN_CHAT_SHARE);
        if (budget <= gy.debt_ns) return;
        {
            gy.sch.queue_mu.lockUncancelable(gy.sch.io);
            defer gy.sch.queue_mu.unlock(gy.sch.io);
            invalidateDecodeClocks(gy.sch.decoding.items);
        }
        const sw = io_util.Stopwatch.init(gy.sch.io);
        if (gy.streaming) {
            // A single indivisible chat pass can outlast many audio frames.
            // Pay back the overrun before allowing another interruption.
            _ = gy.pass();
            gy.debt_ns = sw.read() -| (budget - gy.debt_ns);
        } else while (sw.read() < budget and gy.pass() == .ran) {}
        gy.step_sw.reset();
    }

    fn serveUntil(ctx: *anyopaque, done: *const std.atomic.Value(bool)) void {
        const gy: *GenYield = @ptrCast(@alignCast(ctx));
        const sch = gy.sch;
        while (!done.load(.acquire)) {
            const before = system.memoryNow().active;
            runQueuedLive(sch);
            gy.noteOther(before, system.memoryNow().active);
            if (gy.pass() == .ran) continue;
            // Idle: park until a submission or the worker wakes us. The timeout covers a
            // submission that landed between the pass and this lock.
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            if (done.load(.acquire)) break;
            const deadline = (std.Io.Timeout{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }).toDeadline(sch.io);
            sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, deadline) catch {};
        }
        gy.step_sw.reset();
    }

    fn wake(ctx: *anyopaque) void {
        const sch = @as(*GenYield, @ptrCast(@alignCast(ctx))).sch;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        sch.queue_cond.broadcast(sch.io);
    }
};

fn firstMedia(sch: *Scheduler) ?usize {
    for (sch.gen_queue.items, 0..) |r, i| {
        if (!r.live) return i;
    }
    return null;
}

/// What a stream adds beside the ones running: its pack's figure for a batch, else its own whole peak.
fn joinCost(r: *const GenRequest) u64 {
    return if (r.join_bytes != 0) r.join_bytes else r.peak_bytes;
}

fn fitsAnother(sch: *Scheduler, peak: u64, reserved: u64) bool {
    if (peak == 0) return false;
    const active = system.memoryNow().active;
    const available = currentGpuMemoryCeiling(null, active) -| active;
    const live = sch.decoding.items.len + @intFromBool(sch.boundary_outer != null);
    return admissionFits(peak, available, sch.promise_ledger.outstanding(active), reserved, live);
}

/// Pop the first job of `gen_queue` that is not live (`runQueuedLive` serves those first; the head when all are) plus
/// the jobs that merge with it into `batch`; 0 when none is queued. Caller holds `queue_mu`.
pub fn takeGenBatchLocked(sch: *Scheduler, batch: *[MAX_MERGED_WEIGHT]*GenRequest) usize {
    if (sch.gen_queue.items.len == 0) return 0;
    const at = firstMedia(sch) orelse 0;
    batch[0] = sch.gen_queue.orderedRemove(at);
    if (batch[0].stream_slot != null) return 1;
    var n = takeMergeable(&sch.gen_queue, batch, 1);
    const window_us = if (batch[0].merge) |m| m.window_us else 0;
    if (window_us > 0 and n < batch.len) {
        const deadline = (std.Io.Timeout{ .duration = .{
            .raw = .fromMicroseconds(window_us),
            .clock = .awake,
        } }).toDeadline(sch.io);
        while (!sch.shutdown.load(.acquire)) {
            sch.queue_cond.waitTimeout(sch.io, &sch.queue_mu, deadline) catch break;
            n = takeMergeable(&sch.gen_queue, batch, n);
        }
        n = takeMergeable(&sch.gen_queue, batch, n);
    }
    return n;
}

/// A chat prefill's chunk boundary is the only point the inference thread is free while it
/// runs, so a queued media job starts here instead of after the whole prefill (minutes at
/// 100K+ tokens). Not from inside a media job (it owns the thread; its own yields already
/// serve chat) or a nested prefill, and not on CUDA, where chat beside a job is off.
/// The prefill's partial KV stays resident for the job, and chat admits nothing new meanwhile
/// (`GenYield.decode_only`), so no second prefill is sized against memory the paused one holds.
pub fn runQueuedGenAtBoundary(sch: *Scheduler) void {
    runQueuedGen(sch, runGenAtBoundary);
}

fn runQueuedGen(sch: *Scheduler, comptime runBatch: fn (*Scheduler, []*GenRequest) void) void {
    if (genYieldEnabled(mlx.cudaAvailable())) runQueuedLive(sch);
    if (sch.boundary_depth > 0 or media_progress.genYield().* != null or !genYieldEnabled(mlx.cudaAvailable())) return;
    var batch: [MAX_MERGED_WEIGHT]*GenRequest = undefined;
    var n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        n = takeGenBatchLocked(sch, &batch);
    }
    if (n > 0) runBatch(sch, batch[0..n]);
}

/// The live jobs waiting now, a few at most: one that arrives meanwhile waits for the next call, so clients sending
/// back to back never hold off the job or prefill this runs inside.
pub fn runQueuedLive(sch: *Scheduler) void {
    runLiveBatch(sch, 4);
}

fn runLiveBatch(sch: *Scheduler, comptime limit: usize) void {
    var batch: [limit]*GenRequest = undefined;
    var n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        while (n < batch.len) : (n += 1) batch[n] = takeLive(&sch.gen_queue) orelse break;
    }
    for (batch[0..n]) |req| runLiveJob(sch, req);
}

/// A live job alone: no yield hook, pool cap or cache clear around it, so the next chunk finds its buffers warm.
fn runLiveJob(sch: *Scheduler, req: *GenRequest) void {
    {
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        req.run(req.ctx);
    }
    sch.live_gen_ms = io_util.nowMsMonotonic(sch.io);
    finishRequest(sch, req);
}

/// Encoder work (an image, a clip) queued behind a chat prefill runs at its chunk boundary too:
/// the request that needs it is not submitted until it is done, so its own admission at a boundary
/// never comes otherwise. FIFO, a few at a time, like the loop-top drain; not from a nested prefill
/// or inside a media job, which run their own drain.
pub fn runQueuedVisionAtBoundary(sch: *Scheduler) void {
    runQueued(sch, VisionEncodeRequest, "vision_queue", runVisionEncode);
}

/// An embedding request is one short forward on its model's own cache, never a slot's, so it runs at a
/// chat prefill's chunk boundary instead of waiting out the prompt. Same limits as the encodes above.
pub fn runQueuedEmbedAtBoundary(sch: *Scheduler) void {
    runQueued(sch, EmbedRequest, "embed_queue", runEmbedRequest);
}

fn runQueued(sch: *Scheduler, comptime T: type, comptime queue: []const u8, comptime runOne: fn (*Scheduler, *T) void) void {
    if (sch.boundary_depth > 0 or media_progress.genYield().* != null) return;
    var batch: [4]*T = undefined;
    var n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        n = takeOldestLocked(T, &@field(sch, queue), &batch);
    }
    for (batch[0..n]) |req| runOne(sch, req);
}

/// Chat interleaves with media jobs except on CUDA, where a decode inside a job faulted the context.
pub fn genYieldEnabled(cuda: bool) bool {
    return !cuda;
}

/// Run one media-generation job on the inference thread. The job body
/// (`req.run`) does all mlx work + writes the HTTP/SSE response to the parked
/// connection. We bracket it with the model's `gen_busy` flag for visibility
/// and signal `done` so the conn thread in `runGeneration` wakes. Several
/// merged jobs (`takeMergeable`) run as one `run_many` call.
pub fn runGenRequests(sch: *Scheduler, reqs: []*GenRequest) void {
    runGenRequestsIn(sch, reqs, false);
}

/// `runGenRequests` for a job started at a prefill's chunk boundary.
fn runGenAtBoundary(sch: *Scheduler, reqs: []*GenRequest) void {
    runGenRequestsIn(sch, reqs, true);
}

fn runGenRequestsIn(sch: *Scheduler, reqs: []*GenRequest, decode_only: bool) void {
    const req = reqs[0];
    if (req.live) return runLiveJob(sch, req);
    req.model.gen_busy = true;
    var gy = GenYield{ .sch = sch, .step_sw = io_util.Stopwatch.init(sch.io), .decode_only = decode_only, .streaming = req.stream_slot != null };
    const hook = gen_sse.Yield{ .ctx = &gy, .step = GenYield.step, .serve_until = GenYield.serveUntil, .wake = GenYield.wake };
    if (scheduler_mod.gen_yield_enabled) media_progress.genYield().* = &hook;
    // The whole estimated peak, though live memory already holds part of it: the side that
    // cannot OOM.
    sch.gen_reserve_bytes = if (req.peak_bytes > 0) req.peak_bytes else scheduler_mod.mediaPeakFor(sch, req.model);
    defer {
        media_progress.genYield().* = null;
        media_progress.streamKeepalive().* = null;
        sch.gen_reserve_bytes = 0;
        sch.queue_mu.lockUncancelable(sch.io);
        invalidateDecodeClocks(sch.decoding.items);
        sch.queue_mu.unlock(sch.io);
    }
    // Small-RAM Macs bound the pool DURING the generation: the post-request clear below can't help mid-loop.
    // On larger Macs, return any parked warm SSM pool buffers before the media job allocates.
    if (pool.warmPoolReserveBytes() > 0) _ = mlx.mlx_clear_cache();
    makeRoomForJob(sch, req.model, sch.gen_reserve_bytes);
    const pool_cap = pool.forMediaJob(status.getTotalMemBytes());
    const gen_mem_limit = genMemoryLimit(mlx.cudaAvailable(), sch.gen_reserve_bytes);
    var mem_limit: pool.Limit = .{};
    if (gen_mem_limit) |est| {
        releaseSetsFor(sch, req.model, est, preflight.tryLoadAvail(sch.io));
        const room = jobRoom(sch, req.model, est, pool.Limit.now());
        mem_limit = .setWithin(@intCast(room.limit()), @intCast(room.cap()));
    }
    const active_before = system.memoryNow().active;
    if (req.stream_slot != null) {
        // The last stream still pins the model for cleanup. The original
        // request can already be gone, so only use the returned owner.
        reqs[0] = runSpeechStreams(sch, req, if (scheduler_mod.gen_yield_enabled) &gy else null);
    } else runGenJobs(reqs);
    mem_limit.restore();
    pool_cap.restore();
    reqs[0].model.gen_busy = false;
    // Return the generation's transients to the OS. MLX parks freed buffers
    // in its allocator cache (RSS stays), and unlike chat decode (which
    // clears every 256 steps in generate.zig) a media gen frees tens of GB
    // of denoise/VAE/encoder buffers in one burst — without this, each
    // generation ratchets process RSS upward (observed ~100 GB by gen 2).
    var cached: usize = 0;
    const job = reqs[0];
    if (job.decision) _ = mlx.mlx_get_cache_memory(&cached);
    if (shouldClearCache(job.decision, cached) and !keepAudioPool(sch, job, pool_cap)) _ = mlx.mlx_clear_cache();
    const active_after = system.memoryNow().active;
    sch.registry.noteMediaBytes(sch.io, job.model, active_before +| gy.other_added, active_after +| gy.other_freed);
    for (reqs) |r| finishRequest(sch, r);
    // A media model's weights become resident at its first job, after its load's re-check.
    if (active_after +| gy.other_freed > active_before +| gy.other_added) scheduler_mod.reviseHotCacheBudgets(sch, false);
}

/// Old prompts leave before the job when its bill misses room. The bill counts the weights its model holds already:
/// all that is active and nobody else's.
fn makeRoomForJob(sch: *Scheduler, model: *const model_registry_mod.LoadedModel, billed: u64) void {
    const active = system.memoryNow().active;
    const free = currentGpuMemoryCeiling(null, active) -| active;
    if (billed <= free) return;
    const beside = sch.registry.bytesBeside(sch.io, model) +| sch.resident_live_kv_bytes.load(.monotonic);
    const own = @max(model.bytes_live, active -| beside);
    if (cache_budget.yieldCaches(sch, billed -| free -| own, null) > 0) _ = mlx.mlx_clear_cache();
}

/// Consecutive sentences reuse the same Metal buffers. Flush at the end
/// of the burst, on small Macs, and before changing models or pool caps.
fn keepAudioPool(sch: *Scheduler, job: *GenRequest, cap: pool.Cap) bool {
    const plugin = job.model.media_plugin orelse return false;
    if (plugin.table.modality != .audio or mlx.cudaAvailable() or cap.moved or pool.warmPoolReserveBytes() != 0) return false;
    if (!nextMediaUses(sch, job.model)) return false;
    var cached: usize = 0;
    if (mlx.mlx_get_cache_memory(&cached) != 0) return false;
    return cached < @import("../../../mlx/state.zig").mlxCacheLimitBytes(status.getTotalMemBytes());
}

fn nextMediaUses(sch: *Scheduler, model: *model_registry_mod.LoadedModel) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const at = firstMedia(sch) orelse return false;
    return sch.gen_queue.items[at].model == model;
}

fn finishRequest(sch: *Scheduler, r: *GenRequest) void {
    r.done_mu.lockUncancelable(sch.io);
    r.done = true;
    r.done_cond.broadcast(sch.io);
    r.done_mu.unlock(sch.io);
}

/// WAV groups share each frame with chat, so a long answer need not
/// block new arrivals. Bound refill when chat cannot admit new work or
/// PCM needs playback headroom. Never pass an unrelated job in the queue.
fn runSpeechStreams(sch: *Scheduler, first: *GenRequest, gy: ?*GenYield) *GenRequest {
    const group = if (first.merge) |m| m.run_many else null;
    var streams: [12]*GenRequest = undefined;
    const limit: usize = if (group == null) streams.len else @import("../../../abi/media.zig").max_speakers;
    streams[0] = first;
    var n: usize = 1;
    // Compaction preserves order. Survivors from the first group always
    // occupy the front of the array, without retaining any completed request.
    const first_cost_known = joinCost(first) != 0;
    const continuous = group != null and gy != null and !gy.?.decode_only;
    var original: usize = 1;
    var admitted: usize = 1;
    var rounds: usize = 0;
    while (n != 0) {
        // Give every speaker a frame before serving the next motion chunk.
        if (gy) |g| {
            const before = system.memoryNow().active;
            runLiveBatch(sch, 1);
            g.noteOther(before, system.memoryNow().active);
        }
        if (first_cost_known and n < limit and (original != 0 or continuous) and !sch.shutdown.load(.acquire)) {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            const at = firstMedia(sch) orelse sch.gen_queue.items.len;
            while (n < limit and at < sch.gen_queue.items.len) {
                const next = sch.gen_queue.items[at];
                if (next.model != streams[0].model or next.stream_slot == null or joinCost(next) == 0) break;
                const next_group = if (next.merge) |m| m.run_many else null;
                if (next_group != group or !fitsAnother(sch, joinCost(next), sch.gen_reserve_bytes)) break;
                streams[n] = sch.gen_queue.orderedRemove(at);
                sch.gen_reserve_bytes +|= joinCost(next);
                n += 1;
                admitted += 1;
                if (admitted <= limit) original += 1;
                // Later arrivals must not keep restarting chat's waiting period.
                if (admitted <= 4) rounds = 0;
            }
        }
        if (group) |run| {
            var ctxs: [@import("../../../abi/media.zig").max_speakers]*anyopaque = undefined;
            for (streams[0..n], 0..) |r, i| ctxs[i] = r.ctx;
            const had_error = mlx.errorPending();
            run(ctxs[0..n]);
            mlx.dropLatchedErrorUnless(had_error);
        }
        var keep: usize = 0;
        var survivors: usize = 0;
        for (streams[0..n], 0..) |r, i| {
            if (group == null) {
                const had_error = mlx.errorPending();
                r.run(r.ctx);
                mlx.dropLatchedErrorUnless(had_error);
            }
            if (r.stream_slot.?.* != null) {
                if (i < original) survivors += 1;
                streams[keep] = r;
                keep += 1;
            } else {
                if (keep == 0 and i + 1 == n) return r;
                sch.gen_reserve_bytes -|= joinCost(r);
                finishRequest(sch, r);
            }
        }
        original = survivors;
        n = keep;
        // Only live PCM needs eight frames of headroom before sharing with chat.
        rounds += 1;
        if (group != null or rounds >= 8) {
            if (gy) |g| g.share();
        }
    }
    unreachable;
}

/// A latch the job raised is its own failure, already answered by its handler; left set, it
/// would fail the next chat request.
fn runGenJobs(reqs: []*GenRequest) void {
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    defer @import("../../../sdk/blocks/dit/w8a8.zig").dropMemo(); // the last activation (and its int8 copy) would stay pinned until the next job
    const req = reqs[0];
    if (reqs.len == 1) req.run(req.ctx) else {
        var ctxs: [MAX_MERGED_WEIGHT]*anyopaque = undefined;
        for (reqs, ctxs[0..reqs.len]) |r, *c| c.* = r.ctx;
        req.merge.?.run_many(ctxs[0..reqs.len]);
    }
}

/// What a CUDA media job's memory limit is made of. MLX counts the whole process against it, the estimate only this
/// job's model.
const JobRoom = struct {
    est: u64,
    /// What the server counts for the other models and the paused chats: 0 with one model, else it can be too much.
    beside: u64,
    active: u64,
    /// The job model's part of `active`.
    own: u64,
    mlx_limit: u64,
    device: u64,
    /// What this process holds of the device and can still get.
    reachable: u64,
    /// What a load wants free above the estimate: a job's peak and its buffer pool pass the limit.
    headroom: u64,

    fn limit(r: JobRoom) u64 {
        const held = @min(r.beside, r.active -| r.own);
        return @max(r.est, @min(r.cap(), r.est +| held));
    }

    /// MLX sets its own limit from the device's size, and a failed CUDA allocation throws with the buffer pool full.
    fn cap(r: JobRoom) u64 {
        return r.mlx_limit -| (r.device -| r.reachable) -| r.headroom;
    }
};

/// Read when the job starts: on CUDA no chat, load or unload runs beside it.
fn jobRoom(sch: *Scheduler, model: *const model_registry_mod.LoadedModel, est: u64, mlx_limit: u64) JobRoom {
    const now = system.memoryNow();
    var reachable = currentGpuMemoryCeiling(null, now.active);
    if (!mlx.cudaIntegrated()) reachable = @min(reachable, now.active +| now.pool +| mlx.freeDeviceMemory());
    return .{
        .est = est,
        .beside = sch.registry.bytesBeside(sch.io, model) +| sch.resident_live_kv_bytes.load(.monotonic),
        .active = now.active,
        .own = model.bytes_live,
        .mlx_limit = mlx_limit,
        .device = mlx.maxRecommendedWorkingSet(),
        .reachable = reachable,
        .headroom = loadRequirementBytes(est) - est,
    };
}

/// Another model's idle kept set goes when `avail` is short of what the job still needs.
fn releaseSetsFor(sch: *Scheduler, model: *const model_registry_mod.LoadedModel, est: u64, avail: ?u64) void {
    if (!preflight.memInsufficientForRoom(est -| model.bytes_live, avail)) return;
    _ = sch.registry.releaseMediaSets(sch.io, if (model.media_plugin) |p| p.handle else null);
}

/// MLX memory limit for a media job, null = keep MLX's own. MLX only waits on
/// in-flight work (whose graphs pin their inputs) once active memory passes this
/// limit; CUDA's default is 95% of VRAM, so a diffusion step fills the card.
fn genMemoryLimit(cuda: bool, est_peak: u64) ?usize {
    return if (cuda and est_peak > 0) @intCast(est_peak) else null;
}

/// Clear MLX's allocator cache after a job holding `cached` bytes: always for
/// media unless the next audio job reuses it, from 256 MiB for decision jobs.
fn shouldClearCache(decision: bool, cached: usize) bool {
    return !decision or cached >= 256 << 20;
}

// ── tests ──

test "grouped speech: refill freed slots without passing another model or exceeding the memory budget" {
    const Fake = struct {
        state: ?*anyopaque = null,
        ticks: usize,
        widths: *std.ArrayList(usize),
        fn one(_: *anyopaque) void {
            unreachable;
        }
        fn many(ctxs: []const *anyopaque) void {
            for (ctxs, 0..) |ctx, i| {
                const j: *@This() = @ptrCast(@alignCast(ctx));
                if (i == 0) j.widths.appendAssumeCapacity(ctxs.len);
                j.ticks -= 1;
                j.state = if (j.ticks == 0) null else ctx;
            }
        }
    };
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.gen_queue = .empty;
    sch.shutdown = .init(false);
    sch.gen_reserve_bytes = 1;
    sch.promise_ledger = .{};
    sch.decoding = .empty;
    sch.boundary_outer = null;
    defer sch.gen_queue.deinit(testing.allocator);
    var storage: [8]usize = undefined;
    var widths = std.ArrayList(usize).initBuffer(&storage);
    var jobs: [11]Fake = undefined;
    var reqs: [11]GenRequest = undefined;
    for (&reqs, &jobs, [_]usize{ 1, 2, 3, 2, 2, 2, 2, 2, 3, 1, 1 }, 0..) |*r, *j, ticks, i| {
        j.* = .{ .ticks = ticks, .widths = &widths };
        r.* = .{ .ctx = j, .run = Fake.one, .model = @ptrFromInt(0x1000), .peak_bytes = 1, .stream_slot = &j.state, .merge = .{ .run_many = Fake.many, .weight = 1 } };
        if (i > 0) try sch.gen_queue.append(testing.allocator, r);
    }
    reqs[9].model = @ptrFromInt(0x2000);
    try testing.expect(runSpeechStreams(&sch, &reqs[0], null) == &reqs[8]);
    try testing.expectEqualSlices(usize, &.{ 8, 8, 2, 1 }, widths.items);
    try testing.expectEqualSlices(*GenRequest, &.{ &reqs[9], &reqs[10] }, sch.gen_queue.items);
    for (reqs[0..8]) |r| try testing.expect(r.done);
    try testing.expectEqual(@as(u64, 1), sch.gen_reserve_bytes);
    sch.promise_ledger = .{ .base_active = std.math.maxInt(u64), .promised = std.math.maxInt(u64) };
    reqs[9].model = reqs[10].model;
    try testing.expect(runSpeechStreams(&sch, sch.gen_queue.orderedRemove(0), null) == &reqs[9]);
    try testing.expectEqual(@as(usize, 1), sch.gen_queue.items.len);

    // After all eight originals have left, a long replacement can still
    // share the next frame when the scheduler is free to admit chat.
    sch.gen_queue.clearRetainingCapacity();
    widths.clearRetainingCapacity();
    sch.promise_ledger = .{};
    for (&reqs, &jobs, [_]usize{ 1, 2, 2, 2, 2, 2, 2, 2, 3, 1, 1 }, 0..) |*r, *j, ticks, i| {
        r.model = reqs[0].model;
        r.done = false;
        j.ticks = ticks;
        if (i > 0) try sch.gen_queue.append(testing.allocator, r);
    }
    var gy = GenYield{ .sch = &sch, .step_sw = io_util.Stopwatch.init(sch.io), .streaming = true, .debt_ns = std.math.maxInt(u64) };
    try testing.expect(runSpeechStreams(&sch, &reqs[0], &gy) == &reqs[8]);
    try testing.expectEqualSlices(usize, &.{ 8, 8, 3, 1 }, widths.items);
    try testing.expectEqual(@as(usize, 0), sch.gen_queue.items.len);
    try testing.expectEqual(@as(u64, 1), sch.gen_reserve_bytes);

    // A batch pack's plain requests bill no peak of their own, only what joining
    // takes; the first one's reservation outlives them.
    widths.clearRetainingCapacity();
    sch.gen_reserve_bytes = 9;
    for (reqs[0..3], jobs[0..3], 0..) |*r, *j, i| {
        r.peak_bytes = 0;
        r.join_bytes = 1;
        r.done = false;
        j.ticks = 2;
        if (i > 0) try sch.gen_queue.append(testing.allocator, r);
    }
    try testing.expect(runSpeechStreams(&sch, &reqs[0], null) == &reqs[2]);
    try testing.expectEqualSlices(usize, &.{ 3, 3 }, widths.items);
    try testing.expectEqual(@as(u64, 9), sch.gen_reserve_bytes);
}

test "a media job on CUDA throttles MLX at its estimated peak; Metal keeps MLX's limit" {
    try testing.expectEqual(@as(?usize, 4 << 30), genMemoryLimit(true, 4 << 30));
    // No estimate (the forced aligner's pass) keeps MLX's limit: 0 would throttle every allocation.
    try testing.expectEqual(@as(?usize, null), genMemoryLimit(true, 0));
    try testing.expectEqual(@as(?usize, null), genMemoryLimit(false, 4 << 30));
}

test "a media job's memory limit is its estimate plus what the others really hold, within reach" {
    // In GB: a job estimated at 5 whose model holds 4, beside a model that holds 8, on a device of 100.
    const two: JobRoom = .{ .est = 5, .beside = 8, .active = 12, .own = 4, .mlx_limit = 95, .device = 100, .reachable = 100, .headroom = 2 };
    const Case = struct { want: u64, room: JobRoom };
    const with = struct {
        fn f(comptime field: []const u8, v: u64) JobRoom {
            var r = two;
            @field(r, field) = v;
            return r;
        }
    }.f;
    for ([_]Case{
        .{ .want = 13, .room = two },
        .{ .want = 5, .room = with("beside", 0) }, // alone: the estimate, whatever else is active
        .{ .want = 13, .room = with("beside", 8 + 6) }, // an idle image model's bill holds request scratch
        .{ .want = 13, .room = with("beside", 8 + 2) }, // a checked-out prefix is in the cache's bill and the chat's
        .{ .want = 13, .room = with("beside", 8 + 3) }, // a cancelled chat's KV is still in the gauge
        .{ .want = 8, .room = with("active", 4 + 3) }, // the other model has read 3 of its 8 so far
        .{ .want = 8, .room = with("mlx_limit", 10) },
        .{ .want = 5, .room = with("mlx_limit", 3) }, // an estimate above MLX's limit stays, as with one model
        .{ .want = 9, .room = with("reachable", 16) }, // other processes hold 84
        .{ .want = 5, .room = with("reachable", 0) },
        // In MB, FLUX.2 klein and a small embedding model on 16 GiB: at 14811 the process outgrew the card.
        .{ .want = 13619, .room = .{ .est = 13619, .beside = 1192, .active = 14661, .own = 13469, .mlx_limit = 16320, .device = 17179, .reachable = 16550, .headroom = 2776 } },
    }) |c| try testing.expectEqual(c.want, c.room.limit());
}

test "a CUDA media job runs under a limit with room for the other loaded models, then MLX's own is back" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const gib = 1 << 30;
    const registry = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 4, 100 * gib, null);
    defer registry.deinit();
    const job_model = try registry.registerStub("media", "media", 0);
    const other = try registry.registerStub("chat", "chat", 0);
    registry.mutex.lockUncancelable(testing.io);
    registry.markReadyLocked(job_model, 1 * gib);
    registry.markReadyLocked(other, 1 * gib);
    registry.mutex.unlock(testing.io);
    job_model.bytes_live = 1 * gib;
    const saved = system.memoryOverrides().mlx;
    defer system.memoryOverrides().mlx = saved;
    system.memoryOverrides().mlx = .{ .active = 2 * gib, .pool = 0 };

    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.registry = registry;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.resident_live_kv_bytes = .init(0);
    sch.hot_prefix_cache = null;
    const Job = struct {
        fn limitNow() usize {
            var now: usize = 0;
            var tmp: usize = 0;
            _ = mlx.mlx_set_memory_limit(&now, 0);
            _ = mlx.mlx_set_memory_limit(&tmp, now);
            return now;
        }
        fn run(ctx: *anyopaque) void {
            @as(*usize, @ptrCast(@alignCast(ctx))).* = limitNow();
        }
    };
    const before = Job.limitNow();
    var seen: usize = 0;
    var req: GenRequest = .{ .ctx = &seen, .run = Job.run, .model = job_model, .peak_bytes = 2 * gib };
    var reqs = [_]*GenRequest{&req};
    runGenRequests(&sch, &reqs);
    try testing.expectEqual(@as(usize, 3 * gib), seen);
    try testing.expectEqual(before, Job.limitNow());
}

test "a media job takes the room of old prompts before it runs, less what its model holds already, and none in vain" {
    const TwoModels = cache_budget.TwoModels;
    const MIB = TwoModels.MIB;
    for ([_]struct { short: u64, own: u64 = 0, left: []const u32 }{
        .{ .short = 0, .left = &.{ 1000, 2000, 3000 } },
        .{ .short = 40, .left = &.{3000} },
        .{ .short = 97, .left = &.{ 1000, 2000, 3000 } },
        .{ .short = 97, .own = 80, .left = &.{ 2000, 3000 } },
        .{ .short = 40, .own = 48, .left = &.{ 1000, 2000, 3000 } },
    }) |c| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        const media = try t.sch.registry.registerStub("media", "media", 0);
        for ([_]u32{ 1000, 2000, 3000 }, [_]i64{ 30_000, 20_000, 10_000 }) |first, age| try t.save(1, first, 32, age);
        const run = struct {
            fn f(_: *anyopaque) void {}
        }.f;
        t.sch.resident_live_kv_bytes.store(system.memoryNow().active - t.model[1].prefix_cache.?.residentBytes(), .monotonic); // what earlier tests left
        try TwoModels.ones(&t.shared[0], &.{@intCast(c.own * MIB)}, .uint8);
        t.leaveFree((200 - c.short) * MIB);
        var req: GenRequest = .{ .ctx = &t, .run = run, .model = media, .peak_bytes = 200 * MIB };
        var reqs = [_]*GenRequest{&req};
        runGenRequests(&t.sch, &reqs);
        try t.expectHeld(1, c.left);
    }
}

test "a media job short of memory releases the other H3 set and keeps its own, and a released set no longer counts" {
    const gb = 1 << 30;
    const h3 = @import("../../../plugins/minimax_h3/h3.zig");
    const Engine = @import("../../../host/media_jobs/plugin/engine.zig").Engine;
    var sets = [_]h3.Resident{ .init(testing.allocator), .init(testing.allocator) };
    var engines: [2]Engine = undefined;
    const registry = try model_registry_mod.ModelRegistry.init(testing.allocator, testing.io, null, 4, 100 * gb, null);
    defer registry.deinit();
    var models: [2]*model_registry_mod.LoadedModel = undefined;
    defer for (&sets, models) |*set, m| {
        m.media_plugin = null;
        h3.unregisterResident(set);
    };
    for (&sets, &engines, &models, [_][]const u8{ "image", "video" }) |*set, *engine, *m, name| {
        set.owner = set;
        engine.handle = set;
        h3.registerResident(set);
        m.* = try registry.registerStub(name, name, 0);
        m.*.media_plugin = engine;
        set.bytes = 3 * gb;
        registry.noteMediaBytes(testing.io, m.*, 0, 4 * gb); // the set and its decoder
        try testing.expectEqual(@as(u64, 4 * gb), m.*.bytes_live);
    }
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.registry = registry;
    for ([_]u64{ 20 * gb, 2 * gb }, [_]u64{ 3 * gb, 0 }, [_]u64{ 4 * gb, 0 }) |avail, set, live| {
        releaseSetsFor(&sch, models[0], 9 * gb, avail);
        try testing.expectEqual(set, sets[1].bytes);
        try testing.expectEqual(live, models[1].bytes_live);
        try testing.expectEqual(@as(u64, 4 * gb), models[0].bytes_live);
    }
    // The next job loads its set again and counts it once.
    sets[1].bytes = 3 * gb;
    registry.noteMediaBytes(testing.io, models[1], 0, 4 * gb);
    try testing.expectEqual(@as(u64, 4 * gb), models[1].bytes_live);
    // A job that releases the other's set gains less than it keeps.
    _ = sets[1].release();
    registry.noteMediaBytes(testing.io, models[0], 8 * gb, 4 * gb);
    try testing.expectEqual(@as(u64, 3 * gb), models[0].bytes_live);
    try testing.expectEqual(@as(u64, 0), models[1].bytes_live);
    // What a failed load leaves behind counts, though it is no set.
    registry.noteMediaBytes(testing.io, models[1], 4 * gb, 6 * gb);
    try testing.expectEqual(@as(u64, 2 * gb), models[1].bytes_live);
    try testing.expectEqual(@as(u64, 3 * gb), registry.releaseMediaSets(testing.io, null));
    for (models) |m| try testing.expectEqual(@as(u64, 0), m.bytes_live);
}

test "a media job without reuse clears the allocator cache, a decision job only from 256 MiB" {
    try testing.expect(shouldClearCache(false, 0));
    try testing.expect(!shouldClearCache(true, (256 << 20) - 1));
    try testing.expect(shouldClearCache(true, 256 << 20));
}

test "runGenJobs: a latch the job raised is dropped, one from before the job stays" {
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale); // an earlier test's latch would shadow this one's
    const job = struct {
        fn oom(_: *anyopaque) void {
            mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
        }
        fn ok(_: *anyopaque) void {}
    };
    var dummy: u8 = 0;
    const m: *model_registry_mod.LoadedModel = @ptrFromInt(0x1000);
    var failing: GenRequest = .{ .ctx = &dummy, .run = job.oom, .model = m };
    var reqs = [_]*GenRequest{&failing};
    runGenJobs(&reqs);
    try testing.expect(!mlx.errorPending());

    var clean: GenRequest = .{ .ctx = &dummy, .run = job.ok, .model = m };
    reqs[0] = &clean;
    mlx.latchErrorForTest("earlier failure");
    runGenJobs(&reqs);
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("earlier failure", mlx.takeError(&buf).?);
}

test "genYieldEnabled: off on CUDA, on elsewhere" {
    try std.testing.expect(!genYieldEnabled(true));
    try std.testing.expect(genYieldEnabled(false));
}

test "runQueuedGen: a queued job runs at a prefill chunk boundary, once, and never nested" {
    // On CUDA chat does not run beside a job, so there it stays queued.
    const runs: usize = @intFromBool(genYieldEnabled(mlx.cudaAvailable()));
    const Fake = struct {
        var ran: usize = 0;
        fn run(_: *Scheduler, reqs: []*GenRequest) void {
            ran += reqs.len;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.queue_cond = .init;
    sch.shutdown = .init(false);
    sch.gen_queue = .empty;
    sch.boundary_depth = 0;
    defer sch.gen_queue.deinit(testing.allocator);
    var dummy: u8 = 0;
    const noop = struct {
        fn run(_: *anyopaque) void {}
    };
    const m: *model_registry_mod.LoadedModel = @ptrFromInt(0x1000);
    var req: GenRequest = .{ .ctx = &dummy, .run = noop.run, .model = m };
    try sch.gen_queue.append(testing.allocator, &req);

    sch.boundary_depth = 1;
    runQueuedGen(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 0), Fake.ran);
    try testing.expectEqual(@as(usize, 1), sch.gen_queue.items.len);

    sch.boundary_depth = 0;
    runQueuedGen(&sch, Fake.run);
    try testing.expectEqual(runs, Fake.ran);
    try testing.expectEqual(1 - runs, sch.gen_queue.items.len);

    runQueuedGen(&sch, Fake.run);
    try testing.expectEqual(runs, Fake.ran);
}

test "runQueuedLive: a live job queued meanwhile waits, and never holds back the media job behind it" {
    const Fake = struct {
        sch: *Scheduler,
        next: ?*GenRequest = null,
        ran: usize = 0,
        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ran += 1;
            if (self.next) |r| self.sch.gen_queue.insert(testing.allocator, 0, r) catch unreachable;
        }
    };
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.gen_queue = .empty;
    defer sch.gen_queue.deinit(testing.allocator);
    const m: *model_registry_mod.LoadedModel = @ptrFromInt(0x1000);
    // A client that sends its next chunk the moment one is answered.
    var eager: Fake = .{ .sch = &sch };
    var live: GenRequest = .{ .ctx = &eager, .run = Fake.run, .model = m, .live = true };
    eager.next = &live;
    var slow: GenRequest = .{ .ctx = &eager, .run = Fake.run, .model = m };
    try sch.gen_queue.appendSlice(testing.allocator, &.{ &live, &slow });

    runQueuedLive(&sch);
    try testing.expectEqual(@as(usize, 1), eager.ran);
    try testing.expectEqualSlices(*GenRequest, &.{ &live, &slow }, sch.gen_queue.items);
    try testing.expect(nextMediaUses(&sch, m));
    try testing.expect(!nextMediaUses(&sch, @ptrFromInt(0x2000)));

    var batch: [MAX_MERGED_WEIGHT]*GenRequest = undefined;
    try testing.expectEqual(@as(usize, 1), takeGenBatchLocked(&sch, &batch));
    try testing.expectEqual(&slow, batch[0]);
    try testing.expect(!nextMediaUses(&sch, m));
    try testing.expectEqual(@as(usize, 1), takeGenBatchLocked(&sch, &batch));
    try testing.expectEqual(&live, batch[0]);
}

test "runQueued: queued encodes and embeddings run at a prefill chunk boundary, oldest first, never nested" {
    inline for (.{ .{ VisionEncodeRequest, "vision_queue" }, .{ EmbedRequest, "embed_queue" } }) |c| {
        const T = c[0];
        const Fake = struct {
            var order: [3]?*T = .{ null, null, null };
            var ran: usize = 0;
            fn run(_: *Scheduler, req: *T) void {
                order[ran] = req;
                ran += 1;
            }
        };
        var sch: Scheduler = undefined;
        sch.allocator = testing.allocator;
        sch.io = testing.io;
        sch.queue_mu = .init;
        const q = &@field(sch, c[1]);
        q.* = .empty;
        defer q.deinit(testing.allocator);
        var reqs: [3]T = undefined;
        for (&reqs) |*r| {
            r.* = undefined;
            try q.append(testing.allocator, r);
        }

        sch.boundary_depth = 1;
        runQueued(&sch, T, c[1], Fake.run);
        try testing.expectEqual(@as(usize, 0), Fake.ran);
        try testing.expectEqual(@as(usize, 3), q.items.len);

        sch.boundary_depth = 0;
        runQueued(&sch, T, c[1], Fake.run);
        try testing.expectEqual(@as(usize, 3), Fake.ran);
        try testing.expectEqual(@as(usize, 0), q.items.len);
        for (&reqs, 0..) |*r, i| try testing.expectEqual(r, Fake.order[i].?);
    }
}

test "phonon: PCM makes progress between queued motion chunks" {
    const Fake = struct {
        slot: ?*anyopaque = null,
        trace: std.ArrayList(u8),
        fn pcm(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.trace.appendAssumeCapacity('p');
            self.slot = if (self.slot == null) ctx else null;
        }
        fn motion(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.trace.appendAssumeCapacity('m');
        }
    };
    var storage: [4]u8 = undefined;
    var job: Fake = .{ .trace = .initBuffer(&storage) };
    const m: *model_registry_mod.LoadedModel = @ptrFromInt(0x1000);
    var first: GenRequest = .{ .ctx = &job, .run = Fake.pcm, .model = m, .stream_slot = &job.slot };
    var a: GenRequest = .{ .ctx = &job, .run = Fake.motion, .model = m, .live = true };
    var b = a;
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.gen_queue = .empty;
    defer sch.gen_queue.deinit(testing.allocator);
    try sch.gen_queue.appendSlice(testing.allocator, &.{ &a, &b });
    var gy = GenYield{ .sch = &sch, .step_sw = io_util.Stopwatch.init(sch.io), .streaming = true };
    _ = runSpeechStreams(&sch, &first, &gy);
    try testing.expectEqualStrings("mpmp", job.trace.items);
}

test "phonon: PCM peers alternate, fill idle slots and drain after the original speakers" {
    const Fake = struct {
        slot: ?*anyopaque = null,
        trace: *std.ArrayList(u8),
        id: u8,
        frames: usize = 2,
        fn tick(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.trace.appendAssumeCapacity(self.id);
            self.frames -= 1;
            self.slot = if (self.frames > 0) ctx else null;
        }
    };
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.gen_queue = .empty;
    sch.shutdown = .init(false);
    sch.gen_reserve_bytes = 1;
    sch.promise_ledger = .{};
    sch.decoding = .empty;
    sch.boundary_outer = null;
    defer sch.gen_queue.deinit(testing.allocator);
    var storage: [64]u8 = undefined;
    var trace = std.ArrayList(u8).initBuffer(&storage);
    var jobs: [25]Fake = undefined;
    var reqs: [25]GenRequest = undefined;
    for (&jobs, &reqs, "abcdefghijklmnopqrstuvwxy", 0..) |*job, *req, id, i| {
        job.* = .{ .trace = &trace, .id = id };
        req.* = .{ .ctx = job, .run = Fake.tick, .model = @ptrFromInt(0x1000), .stream_slot = &job.slot, .peak_bytes = 1 };
        if (i > 0 and i < 13) try sch.gen_queue.append(testing.allocator, req);
    }
    try testing.expect(runSpeechStreams(&sch, &reqs[0], null) == &reqs[11]);
    const first_rounds = "abcdefghijkl" ++ "abcdefghijkl";
    try testing.expectEqualStrings(first_rounds, trace.items);
    try testing.expectEqual(@as(u64, 1), sch.gen_reserve_bytes);
    for (reqs[0..11]) |r| try testing.expect(r.done);
    try testing.expect(!reqs[11].done and !reqs[12].done);
    try testing.expectEqual(@as(usize, 1), sch.gen_queue.items.len);

    // A queued sibling cannot displace already-promised memory.
    jobs[11].frames = 2;
    sch.promise_ledger = .{ .base_active = std.math.maxInt(u64), .promised = std.math.maxInt(u64) };
    try testing.expect(runSpeechStreams(&sch, &reqs[11], null) == &reqs[11]);
    try testing.expectEqual(@as(usize, 1), sch.gen_queue.items.len);

    // One long speaker, eleven short ones, and a backlog. Refill the freed
    // slots in order, even past twenty-four admissions while the first is live.
    sch.promise_ledger = .{};
    sch.gen_queue.clearRetainingCapacity();
    trace.clearRetainingCapacity();
    for (&jobs, &reqs, 0..) |*job, *req, i| {
        job.frames = if (i == 0) 7 else 2;
        req.done = false;
        if (i > 0) try sch.gen_queue.append(testing.allocator, req);
    }
    try testing.expect(runSpeechStreams(&sch, &reqs[0], null) == &reqs[0]);
    try testing.expectEqualStrings(first_rounds ++ "amnopqrstuvw" ++ "amnopqrstuvw" ++ "axyaxya", trace.items);
    try testing.expectEqual(@as(u64, 1), sch.gen_reserve_bytes);
    for (reqs[1..]) |r| try testing.expect(r.done);
    try testing.expectEqual(@as(usize, 0), sch.gen_queue.items.len);

    // A replacement that outlives the last original must not let a new
    // wave keep the media loop alive indefinitely.
    trace.clearRetainingCapacity();
    for (&jobs, &reqs, 0..) |*job, *req, i| {
        job.frames = if (i == 11) 3 else 2;
        req.done = false;
        if (i > 0) try sch.gen_queue.append(testing.allocator, req);
    }
    try testing.expect(runSpeechStreams(&sch, &reqs[0], null) == &reqs[22]);
    try testing.expectEqualStrings(first_rounds ++ "lmnopqrstuvw" ++ "mnopqrstuvw", trace.items);
    try testing.expectEqual(@as(u64, 1), sch.gen_reserve_bytes);
    try testing.expectEqualSlices(*GenRequest, &.{ &reqs[23], &reqs[24] }, sch.gen_queue.items);
}

test "3D load gate: a media job records lazy weights materialized on its first run without interleaved work's delta" {
    const GiB: u64 = 1 << 30;
    const saved_yield = scheduler_mod.gen_yield_enabled;
    defer scheduler_mod.gen_yield_enabled = saved_yield;
    scheduler_mod.gen_yield_enabled = true;
    var t: cache_budget.TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    t.sch.gen_queue = .empty;
    t.sch.shutdown = .init(false);
    defer t.sch.gen_queue.deinit(testing.allocator);
    var fake_table: @import("../../../abi/media.zig").MediaTable = undefined;
    fake_table.modality = .image;
    var fake_engine: @import("../../../host/media_jobs/plugin/engine.zig").Engine = undefined;
    var dummy_handle: u8 = 0;
    fake_engine.table = &fake_table;
    fake_engine.handle = &dummy_handle;
    const media = try t.sch.registry.registerStub("krea", "krea", 18 * GiB);
    t.sch.registry.mutex.lockUncancelable(t.sch.io);
    t.sch.registry.markReadyLocked(media, 18 * GiB);
    t.sch.registry.mutex.unlock(t.sch.io);
    media.media_plugin = &fake_engine;
    defer media.media_plugin = null;

    system.memoryOverrides().mlx = .{ .active = 200 * GiB, .pool = 0 };
    const Job = struct {
        fn live(_: *anyopaque) void {
            system.memoryOverrides().mlx.?.active += 5 * GiB; // interleaved work
        }
        fn gen(ctx: *anyopaque) void {
            const sch: *Scheduler = @ptrCast(@alignCast(ctx));
            system.memoryOverrides().mlx.?.active += 18 * GiB; // lazy media weights materialize
            var live_req: GenRequest = .{ .ctx = sch, .run = live, .model = @ptrFromInt(0x1000), .live = true };
            sch.gen_queue.append(testing.allocator, &live_req) catch unreachable;
            if (media_progress.genYield().*) |y| y.step(y.ctx);
        }
    };
    var req: GenRequest = .{ .ctx = &t.sch, .run = Job.gen, .model = media, .peak_bytes = 18 * GiB };
    var reqs = [_]*GenRequest{&req};
    runGenRequests(&t.sch, &reqs);
    try testing.expectEqual(18 * GiB, media.bytes_live);
    try testing.expectEqual(18 * GiB, t.sch.registry.residentLiveBytes(t.sch.io));
}
