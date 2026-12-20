//! Media-gen jobs on the inference thread, and chat yielding between their steps.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const pool = @import("../../../mlx/pool.zig");
const gen_sse = @import("../../../host/media_jobs/sse.zig");
const media_progress = @import("../../../sdk/media/progress.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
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
const scheduler_mod = @import("../scheduler.zig");
const VisionEncodeRequest = @import("../media_encode.zig").VisionEncodeRequest;
const runVisionEncode = @import("../media_encode.zig").runVisionEncode;
const takeVisionLocked = @import("../media_encode.zig").takeVisionLocked;
const EmbedRequest = @import("../media_encode.zig").EmbedRequest;
const runEmbedRequest = @import("../media_encode.zig").runEmbedRequest;
const takeEmbedLocked = @import("../media_encode.zig").takeEmbedLocked;

/// Chat's share of wall time while a media job runs: equal, so neither side starves.
const GEN_CHAT_SHARE: f32 = 0.5;

/// Chat's turn while a media job owns the inference thread (`gen_sse.Yield`): at each
/// step boundary chat runs for as long as the step took, and while a pure-CPU stage
/// runs on a worker (`gen_sse.offload`) chat runs until it is done.
const GenYield = struct {
    sch: *Scheduler,
    step_sw: io_util.Stopwatch,
    engaged: bool = false,
    /// The job started inside a chat prefill's chunk boundary: that prefill is paused with its
    /// state in `sch.prefilling` and `boundary_*`, which a full `chatPass` admission would
    /// overwrite. Only the decoding streams tick; pending requests wait for the job.
    decode_only: bool = false,

    fn pass(gy: *GenYield) ChatPassResult {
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
        {
            gy.sch.queue_mu.lockUncancelable(gy.sch.io);
            defer gy.sch.queue_mu.unlock(gy.sch.io);
            invalidateDecodeClocks(gy.sch.decoding.items);
        }
        const budget = decodeShareBudgetNs(gy.step_sw.read(), GEN_CHAT_SHARE);
        const sw = io_util.Stopwatch.init(gy.sch.io);
        while (sw.read() < budget and gy.pass() == .ran) {}
        gy.step_sw.reset();
    }

    fn serveUntil(ctx: *anyopaque, done: *const std.atomic.Value(bool)) void {
        const gy: *GenYield = @ptrCast(@alignCast(ctx));
        const sch = gy.sch;
        while (!done.load(.acquire)) {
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

/// Pop the head of `gen_queue` plus the jobs that merge with it into `batch`; 0 when none
/// is queued. Caller holds `queue_mu`.
pub fn takeGenBatchLocked(sch: *Scheduler, batch: *[MAX_MERGED_WEIGHT]*GenRequest) usize {
    if (sch.gen_queue.items.len == 0) return 0;
    batch[0] = sch.gen_queue.orderedRemove(0);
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

/// Encoder work (an image, a clip) queued behind a chat prefill runs at its chunk boundary too:
/// the request that needs it is not submitted until it is done, so its own admission at a boundary
/// never comes otherwise. FIFO, a few at a time, like the loop-top drain; not from a nested prefill
/// or inside a media job, which run their own drain.
pub fn runQueuedVisionAtBoundary(sch: *Scheduler) void {
    runQueuedVision(sch, runVisionEncode);
}

fn runQueuedVision(sch: *Scheduler, comptime runOne: fn (*Scheduler, *VisionEncodeRequest) void) void {
    if (sch.boundary_depth > 0 or media_progress.genYield().* != null) return;
    var batch: [4]*VisionEncodeRequest = undefined;
    var n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        n = takeVisionLocked(sch, &batch);
    }
    for (batch[0..n]) |req| runOne(sch, req);
}

/// An embedding request is one short forward on its model's own cache, never a slot's, so it runs at a
/// chat prefill's chunk boundary instead of waiting out the prompt. Same limits as the encodes above.
pub fn runQueuedEmbedAtBoundary(sch: *Scheduler) void {
    runQueuedEmbed(sch, runEmbedRequest);
}

fn runQueuedEmbed(sch: *Scheduler, comptime runOne: fn (*Scheduler, *EmbedRequest) void) void {
    if (sch.boundary_depth > 0 or media_progress.genYield().* != null) return;
    var batch: [4]*EmbedRequest = undefined;
    var n: usize = 0;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        n = takeEmbedLocked(sch, &batch);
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
    req.model.gen_busy = true;
    var gy = GenYield{ .sch = sch, .step_sw = io_util.Stopwatch.init(sch.io), .decode_only = decode_only };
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
    const pool_cap = pool.forMediaJob(status.getTotalMemBytes());
    var prev_mem_limit: usize = 0;
    const gen_mem_limit = genMemoryLimit(mlx.cudaAvailable(), sch.gen_reserve_bytes);
    if (gen_mem_limit) |lim| _ = mlx.mlx_set_memory_limit(&prev_mem_limit, lim);
    var active_before: usize = 0;
    _ = mlx.mlx_get_active_memory(&active_before);
    runGenJobs(reqs);
    if (gen_mem_limit != null) {
        var tmp: usize = 0;
        _ = mlx.mlx_set_memory_limit(&tmp, prev_mem_limit);
    }
    pool_cap.restore();
    req.model.gen_busy = false;
    // Return the generation's transients to the OS. MLX parks freed buffers
    // in its allocator cache (RSS stays), and unlike chat decode (which
    // clears every 256 steps in generate.zig) a media gen frees tens of GB
    // of denoise/VAE/encoder buffers in one burst — without this, each
    // generation ratchets process RSS upward (observed ~100 GB by gen 2).
    var cached: usize = 0;
    if (req.decision) _ = mlx.mlx_get_cache_memory(&cached);
    if (shouldClearCache(req.decision, cached)) _ = mlx.mlx_clear_cache();
    for (reqs) |r| {
        r.done_mu.lockUncancelable(sch.io);
        r.done = true;
        r.done_cond.broadcast(sch.io);
        r.done_mu.unlock(sch.io);
    }
    // A media model's weights become resident at its first job, after its load's re-check.
    var active_after: usize = 0;
    _ = mlx.mlx_get_active_memory(&active_after);
    if (active_after > active_before) scheduler_mod.reviseHotCacheBudgets(sch, false);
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

/// MLX memory limit for a media job, null = keep MLX's own. MLX only waits on
/// in-flight work (whose graphs pin their inputs) once active memory passes this
/// limit; CUDA's default is 95% of VRAM, so a diffusion step fills the card.
fn genMemoryLimit(cuda: bool, est_peak: u64) ?usize {
    return if (cuda and est_peak > 0) @intCast(est_peak) else null;
}

/// Clear MLX's allocator cache after a job holding `cached` bytes: always for
/// media, from 256 MiB for decision jobs.
fn shouldClearCache(decision: bool, cached: usize) bool {
    return !decision or cached >= 256 << 20;
}

// ── tests ──

test "a media job on CUDA throttles MLX at its estimated peak; Metal keeps MLX's limit" {
    try testing.expectEqual(@as(?usize, 4 << 30), genMemoryLimit(true, 4 << 30));
    // No estimate (the forced aligner's pass) keeps MLX's limit: 0 would throttle every allocation.
    try testing.expectEqual(@as(?usize, null), genMemoryLimit(true, 0));
    try testing.expectEqual(@as(?usize, null), genMemoryLimit(false, 4 << 30));
}

test "a media job always clears the allocator cache, a decision job only from 256 MiB" {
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
    try testing.expectEqual(@as(usize, 1), Fake.ran);
    try testing.expectEqual(@as(usize, 0), sch.gen_queue.items.len);

    runQueuedGen(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 1), Fake.ran);
}

test "runQueuedVision: queued encodes run at a prefill chunk boundary, oldest first, never nested" {
    const Fake = struct {
        var order: [3]?*VisionEncodeRequest = .{ null, null, null };
        var ran: usize = 0;
        fn run(_: *Scheduler, req: *VisionEncodeRequest) void {
            order[ran] = req;
            ran += 1;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.boundary_depth = 0;
    sch.vision_queue = .empty;
    defer sch.vision_queue.deinit(testing.allocator);
    var reqs: [3]VisionEncodeRequest = undefined;
    for (&reqs) |*r| {
        r.* = undefined;
        try sch.vision_queue.append(testing.allocator, r);
    }

    sch.boundary_depth = 1;
    runQueuedVision(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 0), Fake.ran);
    try testing.expectEqual(@as(usize, 3), sch.vision_queue.items.len);

    sch.boundary_depth = 0;
    runQueuedVision(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 3), Fake.ran);
    try testing.expectEqual(@as(usize, 0), sch.vision_queue.items.len);
    for (&reqs, 0..) |*r, i| try testing.expectEqual(r, Fake.order[i].?);
}

test "runQueuedEmbed: queued embeddings run at a prefill chunk boundary, oldest first, never nested" {
    const Fake = struct {
        var order: [3]?*EmbedRequest = .{ null, null, null };
        var ran: usize = 0;
        fn run(_: *Scheduler, req: *EmbedRequest) void {
            order[ran] = req;
            ran += 1;
        }
    };
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.boundary_depth = 0;
    sch.embed_queue = .empty;
    defer sch.embed_queue.deinit(testing.allocator);
    var reqs: [3]EmbedRequest = undefined;
    for (&reqs) |*r| {
        r.* = undefined;
        try sch.embed_queue.append(testing.allocator, r);
    }

    sch.boundary_depth = 1;
    runQueuedEmbed(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 0), Fake.ran);
    try testing.expectEqual(@as(usize, 3), sch.embed_queue.items.len);

    sch.boundary_depth = 0;
    runQueuedEmbed(&sch, Fake.run);
    try testing.expectEqual(@as(usize, 3), Fake.ran);
    try testing.expectEqual(@as(usize, 0), sch.embed_queue.items.len);
    for (&reqs, 0..) |*r, i| try testing.expectEqual(r, Fake.order[i].?);
}
