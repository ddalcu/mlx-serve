//! Load, eviction and unload requests serviced on the inference thread.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const LoadedModel = model_registry_mod.LoadedModel;

const aneWanted = @import("../../../host/engines/served.zig").aneWanted;
const engines_load = @import("engine_load.zig");
const moveHotCacheViewOff = scheduler_mod.moveHotCacheViewOff;
const cache_budget = @import("../cache/budget.zig");
const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;
const doLoadOnInferenceThread = @import("../load.zig").doLoadOnInferenceThread;
const loadErrorName = @import("../../../host/media_jobs/plugin/engine.zig").loadErrorName;
const Scheduler = @import("../scheduler.zig").Scheduler;
const LoadRequest = @import("../../../host/gpu_thread/requests.zig").LoadRequest;
const UnloadRequest = @import("../../../host/gpu_thread/requests.zig").UnloadRequest;
const loadRamRoom = @import("preflight.zig").loadRamRoom;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const scheduler_mod = @import("../scheduler.zig");
const warm_requests = @import("../warm_requests.zig");
const port = @import("../admission/port.zig");

/// Plan 05 Phase D: service a cold-load work item on the inference thread.
/// Conn thread has already:
///   * Marked `req.entry.state = .loading` (transitioned from .unloaded).
///   * (Optionally) marked `req.evict_entry.state = .evicting` and drained
///     its refcount to 0.
///   * Parsed CPU-only state (config/tok/chat_config) and handed pointers
///     in via the request.
/// We unload the victim (if any), run the load body, install everything on
/// `req.entry`, mark ready, and broadcast `req.done_cond` so the conn
/// thread wakes. On failure, mark `.error_state` so future ensureLoaded
/// calls fail fast; the conn thread surfaces a 500.
pub fn logWiredPolicy(r: mlx.WiredPolicyResult) void {
    if (r.target) |t| {
        log.info("[wired] mode={s} limit={d} MB\n", .{ @tagName(r.mode), t / (1024 * 1024) });
    } else {
        log.debug("[wired] mode={s} declined (no gpu / empty live set)\n", .{@tagName(r.mode)});
    }
}

/// Free `victims` (each marked `.evicting`, nobody holding it) on this thread.
fn evictResident(sch: *Scheduler, victims: []const *LoadedModel) void {
    const deadline_ms = cache_budget.unloadPersistDeadline(sch.io);
    for (victims) |victim| {
        const victim_bytes = victim.bytes_resident; // unloadResident zeroes it
        log.info("[registry] evicting model id={s} ({d:.2} GB resident)\n", .{
            victim.id,
            @as(f64, @floatFromInt(victim_bytes)) / 1_073_741_824.0,
        });
        moveHotCacheViewOff(sch, victim);
        warm_requests.forget(sch, victim);
        cache_budget.persistForUnload(sch, victim, deadline_ms);
        victim.unloadResident();
        sch.registry.mutex.lockUncancelable(sch.io);
        sch.registry.accountEvictedLocked(victim_bytes);
        sch.registry.finalizeEvictionLocked(victim);
        sch.registry.mutex.unlock(sch.io);
    }
    // unloadResident freed the victims into MLX's allocator cache — clear it
    // BEFORE the load: its preflight reads OS-level availability, and the
    // parked pool would make it refuse a load that fits.
    _ = mlx.mlx_clear_cache();
}

/// Unloads idle models, oldest first, when that lets a load of `weights` fit in RAM: as few as fit
/// it, none when it already fits or when even all of them cannot (`planRamEvictionsLocked`). Runs
/// past `--skip-mem-preflight` too: an idle model reloads, an overcommitted Mac kills the server.
pub fn makeRoomInRam(sch: *Scheduler, keep_id: []const u8, weights: u64) void {
    const room = loadRamRoom() orelse return;
    var r: RamRoom = .{ .sch = sch, .keep_id = keep_id, .room = room, .need = loadRequirementBytes(weights) };
    _ = port.claim(.load_ram, &.{ .ctx = &r, .fits = RamRoom.fits, .fits_alone = RamRoom.fitsAlone, .hooks = .{ .unload_idle = RamRoom.unload } });
}

/// A load's claim on RAM. Its idle step unloads, as one plan, the fewest idle models (oldest first) that make it fit.
const RamRoom = struct {
    sch: *Scheduler,
    keep_id: []const u8,
    room: u64,
    need: u64,
    planned: bool = false,

    fn of(ctx: *anyopaque) *RamRoom {
        return @ptrCast(@alignCast(ctx));
    }
    fn fits(ctx: *anyopaque) bool {
        const r = of(ctx);
        return r.planned or r.need <= r.room;
    }
    fn fitsAlone(ctx: *anyopaque) bool {
        const r = of(ctx);
        r.sch.registry.mutex.lockUncancelable(r.sch.io);
        defer r.sch.registry.mutex.unlock(r.sch.io);
        return r.sch.registry.ramReachableLocked(r.keep_id, r.room) >= r.need;
    }
    fn unload(ctx: *anyopaque, _: port.Grant) bool {
        const r = of(ctx);
        if (r.planned) return false;
        var victims: [16]*LoadedModel = undefined;
        r.sch.registry.mutex.lockUncancelable(r.sch.io);
        const n = r.sch.registry.planRamEvictionsLocked(r.keep_id, &victims, r.room, r.need);
        r.sch.registry.mutex.unlock(r.sch.io);
        if (n == 0) return false;
        log.info("[registry] {s} needs ~{d:.1} GB beside {d:.1} GB of free RAM: unloading {d} idle model(s)\n", .{
            r.keep_id,
            @as(f64, @floatFromInt(r.need)) / 1_073_741_824.0,
            @as(f64, @floatFromInt(r.room)) / 1_073_741_824.0,
            n,
        });
        evictResident(r.sch, victims[0..n]);
        r.planned = true;
        return true;
    }
};

pub fn runLoadRequest(sch: *Scheduler, req: *LoadRequest) void {
    // Step 1: evict victims (if any) BEFORE the load, so peak GPU residency
    // never holds the old + new model at once. unloadResident() drops
    // mlx_arrays — same thread-stream invariant as cleanup_queue drain.
    evictResident(sch, req.evict_entries);
    req.evict_entries = &.{};

    // A Neural Engine build runs on its own thread while the GPU keeps serving; an engine plugin's model is its own.
    if (req.gguf == null and !req.ane_declined and aneWanted(req.config, req.ane) and !@import("../../../host/plugins/loader.zig").engineServes(req.model_dir)) {
        req.entry.load_progress.start(io_util.nowMsMonotonic(sch.io));
        if (engines_load.aneAdmit(sch, req)) {
            _ = sch.ane_builds.fetchAdd(1, .acq_rel);
            const t = std.Thread.spawn(.{}, aneBuildThread, .{ sch, req }) catch return aneBuildThread(sch, req);
            t.detach();
            return;
        }
        req.ane_declined = true;
    }

    // Step 2: the actual load. On error, mark .error_state and signal done
    // (conn thread frees pre-parsed CPU state — ownership stays on req on
    // the failure path).
    const had_error = mlx.errorPending();
    doLoadOnInferenceThread(sch, req) catch |err| {
        // The load's own MLX error is reported here; latched, it would fail the next request. Its eval's other
        // command buffers fail after it, so they are waited out before the latch is dropped.
        mlx.drainGpu();
        const cause = loadFailureCause(err, had_error);
        mlx.dropLatchedErrorUnless(had_error);
        return failLoadRequest(sch, req, cause);
    };
    // Re-apply so `fit` capacity covers everything this load brought in
    // (MTP head / drafter / vision land after the mid-load apply).
    logWiredPolicy(mlx.applyWiredPolicy());
    readyLoadRequest(sch, req);
}

/// A cold Neural Engine load's build, minutes on a first load: done, or back on the load queue
/// for the GPU when the build declines. Never calls MLX.
fn aneBuildThread(sch: *Scheduler, req: *LoadRequest) void {
    defer _ = sch.ane_builds.fetchSub(1, .acq_rel);
    const built = engines_load.aneOpen(sch, req) catch |err| return failLoadRequest(sch, req, err);
    if (built) return readyLoadRequest(sch, req);
    req.ane_declined = true;
    sch.queue_mu.lockUncancelable(sch.io);
    const queued = if (sch.shutdown.load(.acquire)) error.Shutdown else sch.load_queue.insert(sch.allocator, 0, req);
    sch.queue_cond.broadcast(sch.io);
    sch.queue_mu.unlock(sch.io);
    queued catch |err| failLoadRequest(sch, req, err);
}

fn readyLoadRequest(sch: *Scheduler, req: *LoadRequest) void {
    log.info("[registry] model id={s} ready ({d:.2} GB resident)\n", .{
        req.entry.id,
        @as(f64, @floatFromInt(req.entry.bytes_resident)) / 1_073_741_824.0,
    });
    finishLoadRequest(sch, req, null);
}

/// Mark the entry and signal the waiter (conn thread frees pre-parsed CPU state — ownership stays
/// on req on the failure path).
fn failLoadRequest(sch: *Scheduler, req: *LoadRequest, err: anyerror) void {
    log.err("[registry] load failed for model id={s}: {s}\n", .{ req.entry.id, loadErrorName(err) });
    sch.registry.mutex.lockUncancelable(sch.io);
    if (failureRetries(loadErrorName(err))) {
        sch.registry.markUnloadedLocked(req.entry);
    } else {
        // markErrorLocked dupes the error name onto the entry; the
        // conn thread reads it back from the entry, not from req.
        sch.registry.markErrorLocked(req.entry, loadErrorName(err));
    }
    sch.registry.mutex.unlock(sch.io);
    finishLoadRequest(sch, req, loadErrorName(err));
}

/// A load whose own MLX error is a GPU out-of-memory or a GPU timeout fails for that reason, not as the
/// bare `PluginLoadFailed` a plugin reports. A latch set before the load belongs to someone else.
fn loadFailureCause(err: anyerror, had_error: bool) anyerror {
    if (had_error) return err;
    if (mlx.latchedErrorIs(mlx.mlxErrorIsMemory)) return error.InsufficientMemory;
    if (mlx.latchedErrorIs(mlx.mlxErrorIsGpuTimeout)) return error.GpuTimeout;
    return err;
}

/// A refusal the user fixes outside the pack (free memory, start the worker Mac) or a GPU timeout leaves
/// the entry `.unloaded`: in `.error_state` every retry would fail fast until a server restart.
fn failureRetries(name: []const u8) bool {
    return switch (model_registry_mod.ModelRegistry.loadErrorFromName(name)) {
        error.InsufficientMemory, error.DistWorkerNotJoined, error.GpuTimeout => true,
        error.LoadFailed => false,
    };
}

fn finishLoadRequest(sch: *Scheduler, req: *LoadRequest, err_name: ?[]const u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (err_name) |name| {
        if (req.error_name) |old| req.allocator.free(old);
        req.error_name = req.allocator.dupe(u8, name) catch null;
    }
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Free a model's resident mlx state on the inference thread (stream-bound,
/// same invariant as the cleanup-queue drain) and finalize the eviction
/// accounting. The conn thread already marked the entry `.evicting` and
/// drained its refcount in `unloadModel`.
pub fn runUnloadRequest(sch: *Scheduler, req: *UnloadRequest) void {
    unloadEntry(sch, req.entry);
    req.done_mu.lockUncancelable(sch.io);
    req.done = true;
    req.done_cond.broadcast(sch.io);
    req.done_mu.unlock(sch.io);
}

/// `runUnloadRequest`'s work, for an entry already `.evicting` with no holder. Inference thread only.
pub fn unloadEntry(sch: *Scheduler, entry: *LoadedModel) void {
    const bytes = entry.bytes_resident; // unloadResident zeroes it
    log.info("[registry] unloading model id={s} ({d:.2} GB resident)\n", .{
        entry.id,
        @as(f64, @floatFromInt(bytes)) / 1_073_741_824.0,
    });
    moveHotCacheViewOff(sch, entry);
    warm_requests.forget(sch, entry);
    cache_budget.persistForUnload(sch, entry, cache_budget.unloadPersistDeadline(sch.io));
    entry.unloadResident();
    // unloadResident freed the arrays into MLX's allocator cache — clear it
    // so the unload actually returns the memory to the OS (the whole point
    // of the load→generate→unload flow).
    _ = mlx.mlx_clear_cache();
    // Drop any borrowed views that pointed at this entry so post-unload reads
    // don't dangle (gen entries leave xfm null already, but an LLM unload
    // must clear them).
    if (sch.current_model == entry) {
        sch.current_model = null;
        sch.xfm = null;
        sch.weights = null;
        sch.vision_encoder = null;
        sch.drafter = null;
        sch.dflash = null;
        if (scheduler_mod.hot_cache_budget_invalidate) |f| f();
    }
    publishHotCacheResidency(sch);
    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.accountEvictedLocked(bytes);
    sch.registry.finalizeEvictionLocked(entry);
    sch.registry.mutex.unlock(sch.io);

    // Shrink `fit` capacity back to the surviving live set — leaving the
    // freed model's headroom in place is exactly the per-transient-commit
    // configuration the policy exists to avoid.
    logWiredPolicy(mlx.applyWiredPolicy());
}

test "a load refused for memory or an absent worker Mac is retried by the next request; a broken pack stays failed" {
    try std.testing.expect(failureRetries("InsufficientMemory"));
    try std.testing.expect(failureRetries("OutOfMemory"));
    try std.testing.expect(failureRetries("DistWorkerNotJoined"));
    try std.testing.expect(!failureRetries("MissingWeight"));
    try std.testing.expect(!failureRetries("DistWorkerMissingModel"));
    try std.testing.expect(failureRetries("GpuTimeout"));
    try std.testing.expect(!failureRetries("PluginLoadFailed"));
}

test "a load the GPU timed out or ran out of memory on fails for that reason, not as a broken pack" {
    var buf: [512]u8 = undefined;
    defer _ = mlx.takeError(&buf);
    // The message a busy Mac's warm reload latched, verbatim.
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout). at transforms.cpp:73");
    try std.testing.expectEqual(error.GpuTimeout, loadFailureCause(error.PluginLoadFailed, false));
    try std.testing.expect(failureRetries(loadErrorName(loadFailureCause(error.PluginLoadFailed, false))));
    // The same latch raised before the load is another request's: the load keeps its own error.
    try std.testing.expectEqual(error.PluginLoadFailed, loadFailureCause(error.PluginLoadFailed, true));
    _ = mlx.takeError(&buf);
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at transforms.cpp:15");
    try std.testing.expectEqual(error.InsufficientMemory, loadFailureCause(error.PluginLoadFailed, false));
    _ = mlx.takeError(&buf);
    // A shape error is a broken pack, and stays failed.
    mlx.latchErrorForTest("[matmul] Last dimension of first input must match.");
    try std.testing.expectEqual(error.PluginLoadFailed, loadFailureCause(error.PluginLoadFailed, false));
    try std.testing.expect(!failureRetries(loadErrorName(loadFailureCause(error.PluginLoadFailed, false))));
    _ = mlx.takeError(&buf);
    try std.testing.expectEqual(error.PluginLoadFailed, loadFailureCause(error.PluginLoadFailed, false));
}
