//! Load, eviction and unload requests serviced on the inference thread.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const pool = @import("../../../mlx/pool.zig");
const system = @import("../../../sdk/util/system.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const log = @import("../../../sdk/util/log.zig");
const glp = @import("../../../sdk/weights/glp.zig");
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
const loadHostRamRoom = @import("preflight.zig").loadHostRamRoom;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const scheduler_mod = @import("../scheduler.zig");
const warm_requests = @import("../warm_requests.zig");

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
        _ = glp.setSettings(victim.path, null);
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

/// Makes a load of `weights` fit in RAM and the GPU working set: old prompts leave first, then idle models,
/// oldest first. As few as fit it, none when it already fits or when even all of them cannot
/// (`planRamEvictionsLocked`). Runs past `--skip-mem-preflight` too: an idle model reloads, an overcommitted Mac kills the server.
pub fn makeRoomInRam(sch: *Scheduler, keep_id: []const u8, weights: u64) void {
    if (weights == 0) return;
    makeRoomBeside(sch, keep_id, loadRamRoom() orelse return, loadRequirementBytes(weights));
}

/// `makeRoomInRam` for an engine outside Metal's GPU working set (Neural Engine).
pub fn makeRoomInHostRam(sch: *Scheduler, keep_id: []const u8, weights: u64) void {
    if (weights == 0) return;
    makeRoomBeside(sch, keep_id, loadHostRamRoom() orelse return, loadRequirementBytes(weights));
}

/// Makes `gpu_need` bytes fit in the GPU working set when weights page to host RAM (`mlx.weightsPage()`).
pub fn makeRoomOnGpu(sch: *Scheduler, keep_id: []const u8, gpu_need: u64) void {
    const ws = system.deviceWorkingSet();
    if (gpu_need == 0 or ws == 0) return;
    var active = system.memoryNow().active;
    if (gpu_need > ws -| active) {
        const released = sch.registry.releaseMediaSets(sch.io, null);
        if (released > 0) {
            model_registry_mod.generations().last_unload.record(model_registry_mod.monotonicMs(), released);
            active = system.memoryNow().active;
        }
    }
    makeRoomBeside(sch, keep_id, .{ .ram = std.math.maxInt(u64), .gpu = ws -| active }, gpu_need);
}

fn makeRoomBeside(sch: *Scheduler, keep_id: []const u8, room: model_registry_mod.LoadRoom, need: u64) void {
    var one: [1]*LoadedModel = undefined;
    if (room.fits(need) or sch.registry.readyModels(&one).len == 0) return;
    var victims: [16]*LoadedModel = undefined;
    sch.registry.refreshKeepResident();
    publishHotCacheResidency(sch);
    sch.registry.mutex.lockUncancelable(sch.io);
    const prompts = sch.registry.cacheLeavesLocked();
    const n = sch.registry.planRamEvictionsLocked(keep_id, &victims, room.add(.{ .ram = prompts, .gpu = prompts }), need);
    sch.registry.mutex.unlock(sch.io);
    // Counted, not read again: the pages of an unload reach the OS late.
    var free = room;
    for (victims[0..n]) |v| {
        const cache = if (v.prefix_cache) |hc| hc.residentBytes() else 0;
        free = free.add(model_registry_mod.ModelRegistry.unloadRoomFreed(v)).add(.{ .ram = cache, .gpu = cache });
    }
    defer _ = cache_budget.yieldForLoad(sch, need -| free.min());
    if (n == 0) return;
    log.info("[registry] {s} needs ~{d:.1} GB beside {d:.1} GB of free RAM: unloading {d} idle model(s)\n", .{
        keep_id,
        @as(f64, @floatFromInt(need)) / 1_073_741_824.0,
        @as(f64, @floatFromInt(room.min())) / 1_073_741_824.0,
        n,
    });
    evictResident(sch, victims[0..n]);
}

/// Old prompts leave now for a load the cap admitted on them (`LoadedModel.load_yields`), measured again on this
/// thread. When they give back less than their bills, idle models go too. False when even that is too little.
fn makeRoomInCap(sch: *Scheduler, entry: *LoadedModel) bool {
    const reg = sch.registry;
    var victims: [16]*LoadedModel = undefined;
    while (entry.load_yields) {
        entry.load_yields = false;
        reg.mutex.lockUncancelable(sch.io);
        const reserved = reg.reserved_bytes;
        const outside_live = reg.outsideLiveTotalLocked();
        reg.mutex.unlock(sch.io);
        const missing = (system.memoryNow().active +| outside_live +| reserved) -| reg.max_resident_mem;
        if (cache_budget.yieldForLoad(sch, missing) >= missing) return true;
        reg.refreshKeepResident();
        publishHotCacheResidency(sch);
        reg.mutex.lockUncancelable(sch.io);
        const plan = reg.planEvictionsLocked(entry.id, &victims, system.memoryNow().active);
        reg.mutex.unlock(sch.io);
        const n = plan orelse return false;
        if (n == 0) return !entry.load_yields; // nothing else can go
        evictResident(sch, victims[0..n]);
    }
    return true;
}

/// Unloads the least recently used model nobody holds, but `keep_id`; false when there is none. Inference thread only.
/// A prefill cannot drain, so it is held for the loop's next drain while the model has a finished request to free.
pub fn unloadIdle(sch: *Scheduler, keep_id: []const u8) error{PrefillHeldForMemory}!bool {
    const reg = sch.registry;
    reg.refreshKeepResident();
    reg.mutex.lockUncancelable(sch.io);
    const picked = reg.pickLruEvictable(keep_id, false);
    if (picked) |v| reg.markEvictingLocked(v);
    reg.mutex.unlock(sch.io);
    const victim = picked orelse return false;
    if (cache_budget.slotQueued(sch, victim)) {
        reg.mutex.lockUncancelable(sch.io);
        defer reg.mutex.unlock(sch.io);
        reg.unmarkEvictingLocked(victim);
        return error.PrefillHeldForMemory;
    }
    unloadEntry(sch, victim);
    sch.budget_revise_sw = io_util.Stopwatch.init(sch.io);
    return true;
}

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
pub fn runLoadRequest(sch: *Scheduler, req: *LoadRequest) void {
    // Step 1: evict victims (if any) BEFORE the load, so peak GPU residency
    // never holds the old + new model at once. unloadResident() drops
    // mlx_arrays — same thread-stream invariant as cleanup_queue drain.
    evictResident(sch, req.evict_entries);
    req.evict_entries = &.{};
    if (!makeRoomInCap(sch, req.entry)) return failLoadRequest(sch, req, error.InsufficientMemory);
    // Return any parked warm SSM pool buffers to the OS before loading another model.
    if (pool.warmPoolReserveBytes() > 0) _ = mlx.mlx_clear_cache();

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
        // Unwinding freed weights/transformer into MLX's cache; return them so a retry's preflight sees the room.
        _ = mlx.mlx_clear_cache();
        mlx.dropLatchedErrorUnless(had_error);
        if (!mlx.gpuContextLost()) _ = mlx.applyWiredPolicy();
        return failLoadRequest(sch, req, cause);
    };
    // Re-apply so `fit` capacity covers everything this load brought in
    // (MTP head / drafter / vision land after the mid-load apply).
    _ = mlx.applyWiredPolicy();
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

/// Classifies a latched GPU failure that should abort a load or idle warm-up.
/// A latch raised before the call (`had_error`) belongs to another caller, except sticky context loss.
pub fn latchedLoadAbort(had_error: bool) ?error{ GpuContextLost, InsufficientMemory, GpuTimeout } {
    if (mlx.gpuContextLost()) return error.GpuContextLost;
    if (had_error) return null;
    if (mlx.latchedErrorIs(mlx.mlxErrorIsMemory)) return error.InsufficientMemory;
    if (mlx.latchedErrorIs(mlx.mlxErrorIsGpuTimeout)) return error.GpuTimeout;
    return null;
}

/// A load whose own MLX error is a GPU out-of-memory or a GPU timeout fails for that reason, not as the
/// bare `PluginLoadFailed` a plugin reports. A latch set before the load belongs to someone else.
fn loadFailureCause(err: anyerror, had_error: bool) anyerror {
    return latchedLoadAbort(had_error) orelse err;
}

/// A refusal the user fixes outside the pack (free memory, start the worker Mac), a GPU timeout or a host short of
/// file handles leaves the entry `.unloaded`: in `.error_state` every retry would fail fast until a server restart.
pub fn failureRetries(name: []const u8) bool {
    for ([_][]const u8{ "ProcessFdQuotaExceeded", "SystemFdQuotaExceeded", "SystemResources" }) |short| {
        if (std.mem.eql(u8, name, short)) return true;
    }
    return switch (model_registry_mod.ModelRegistry.loadErrorFromName(name)) {
        error.InsufficientMemory, error.DistWorkerNotJoined, error.GpuTimeout => true,
        error.GpuContextLost, error.LoadFailed, error.UnsupportedQuantMode, error.UnsupportedQuantBits => false,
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
    _ = glp.setSettings(entry.path, null);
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
    _ = mlx.applyWiredPolicy();
}

test "a load refused for memory or an absent worker Mac is retried by the next request; a broken pack stays failed" {
    try std.testing.expect(failureRetries("InsufficientMemory"));
    try std.testing.expect(failureRetries("OutOfMemory"));
    try std.testing.expect(failureRetries("DistWorkerNotJoined"));
    try std.testing.expect(!failureRetries("MissingWeight"));
    try std.testing.expect(!failureRetries("DistWorkerMissingModel"));
    try std.testing.expect(failureRetries("GpuTimeout"));
    try std.testing.expect(!failureRetries("GpuContextLost"));
    try std.testing.expect(!failureRetries("PluginLoadFailed"));
}

test "a load the GPU timed out or ran out of memory on fails for that reason, not as a broken pack" {
    var buf: [512]u8 = undefined;
    defer _ = mlx.takeError(&buf);
    defer mlx.resetGpuContextLostForTest();
    // The message a busy Mac's warm reload latched, verbatim.
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout). at transforms.cpp:73");
    try std.testing.expectEqual(error.GpuTimeout, loadFailureCause(error.PluginLoadFailed, false));
    try std.testing.expect(failureRetries(loadErrorName(loadFailureCause(error.PluginLoadFailed, false))));
    // The same latch raised before the load is another request's: the load keeps its own error.
    try std.testing.expectEqual(error.PluginLoadFailed, loadFailureCause(error.PluginLoadFailed, true));
    // Context loss arriving after a timeout takes precedence and never retries.
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored). at array.cpp:352");
    try std.testing.expectEqual(error.GpuContextLost, loadFailureCause(error.PluginLoadFailed, false));
    try std.testing.expect(!failureRetries(loadErrorName(loadFailureCause(error.PluginLoadFailed, false))));
    mlx.resetGpuContextLostForTest();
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

const testing = std.testing;
const TwoModels = cache_budget.TwoModels;
const MIB = TwoModels.MIB;

/// Admits a load of 8 MiB that is `short` MiB over the cap; `plan` is what the cap's plan answers.
fn beginTestLoad(t: *TwoModels, short: u64, plan: ?usize) !*LoadedModel {
    const est = 8 * MIB;
    const reg = t.sch.registry;
    const new = try reg.registerStub("new", "new", 0);
    var victims: [4]*LoadedModel = undefined;
    reg.mutex.lockUncancelable(t.sch.io);
    defer reg.mutex.unlock(t.sch.io);
    reg.max_resident_mem = system.memoryNow().active + est - short * MIB;
    try testing.expect(reg.tryBeginLoadLocked(new));
    reg.reserveLoadLocked(new, est);
    try testing.expectEqual(plan, reg.planEvictionsLocked(new.id, &victims, system.memoryNow().active));
    return new;
}

test "a load takes the room of the oldest prompts before it unloads or refuses: under the cap, in RAM and at its memory check" {
    const bill = &scheduler_mod.globals().prefill_admission_numbers;
    bill.* = struct {
        fn f(_: *const @import("../../../sdk/config/model.zig").ModelConfig, ids: usize, _: u32, _: @import("../transformer.zig").KVQuantConfig, _: bool) [2]u64 {
            return .{ ids * MIB, 0 };
        }
    }.f;
    defer bill.* = null;
    for ([_]struct { short: u64, fits: bool = true, waits: usize = 0, left: []const u32 }{
        .{ .short = 0, .left = &.{ 1000, 2000, 3000 } },
        .{ .short = 40, .left = &.{3000} },
        .{ .short = 40, .waits = 50, .left = &.{3000} }, // a prompt in line keeps what it was let in on
        .{ .short = 40, .waits = 60, .fits = false, .left = &.{ 1000, 2000, 3000 } },
        .{ .short = 97, .fits = false, .left = &.{ 1000, 2000, 3000 } },
    }) |c| for ([_]enum { cap, ram, check }{ .cap, .ram, .check }) |by| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        for (t.model) |m| m.refcount.store(@intFromBool(!c.fits), .release); // idle ones stay while prompts are enough
        for ([_]u32{ 1000, 2000, 3000 }, [_]i64{ 30_000, 20_000, 10_000 }) |first, age| try t.save(1, first, 32, age);
        if (c.waits > 0) try t.sch.pending.append(testing.allocator, try t.request(0, TwoModels.prompt(60, 9000)[0..c.waits]));
        publishHotCacheResidency(&t.sch);
        switch (by) {
            .cap => {
                const new = try beginTestLoad(&t, c.short, if (c.fits) 0 else null);
                if (c.fits) try testing.expect(makeRoomInCap(&t.sch, new));
            },
            .ram => makeRoomBeside(&t.sch, "", .{ .ram = MIB }, (1 + c.short) * MIB),
            .check => {
                system.memoryOverrides().device_working_set = 1 << 50;
                system.memoryOverrides().load_available = loadRequirementBytes(64 * MIB) - c.short * MIB;
                _ = @import("preflight.zig").availForLoad(t.sch.registry, t.sch.io, 64 * MIB);
            },
        }
        try t.expectHeld(1, c.left);
        for (t.model) |m| try testing.expect(m.state == .ready);
    };
}

test "a load admitted on prompts that give back less than their bills unloads idle models, and is refused without one" {
    // The last case needs what two unloads and the prompts give together: the first model's memory is not MLX's.
    for ([_]struct { short: u64 = 40, idle: bool, outside: bool = false }{ .{ .idle = false }, .{ .idle = true }, .{ .short = 60, .idle = true, .outside = true } }) |c| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        const reg = t.sch.registry;
        t.model[0].refcount.store(@intFromBool(!c.idle), .release);
        t.model[1].refcount.store(1, .release);
        t.model[0].bytes_resident = 16 * MIB;
        t.model[0].last_used_ns = 1;
        reg.current_resident_bytes = 16 * MIB;
        try t.save(1, 1000, 32, 20_000);
        try t.save(1, 2000, 32, 10_000);
        if (c.outside) {
            const other = try reg.registerStub("other", "other", 0);
            other.state = .ready;
            other.bytes_resident = 64 * MIB;
            try t.save(0, 3000, 40, 0);
            t.model[0].prefix_cache.?.entries.items[0].checked_out_by = 1; // goes with its model only
        } else try t.share(1);
        const new = try beginTestLoad(&t, c.short, 0);
        if (c.outside) reg.max_resident_mem -= 40 * MIB; // less than the plan saw
        try testing.expectEqual(c.idle, makeRoomInCap(&t.sch, new));
        try testing.expectEqual(c.idle, t.model[0].state == .unloaded);
        try t.expectHeld(1, &.{});
    }
}

test "3D load gate: makeRoomInCap counts a staged resident's unwired bytes when yielding old prompts" {
    var t: TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    var fake_media: @import("../../../host/media_jobs/plugin/engine.zig").Engine = undefined;
    var dummy_handle: u8 = 0;
    fake_media.handle = &dummy_handle;
    for (t.model) |m| m.refcount.store(1, .release);
    try t.save(1, 1000, 32, 20_000);
    try t.save(1, 2000, 32, 10_000);
    publishHotCacheResidency(&t.sch);

    const staged = try t.sch.registry.registerStub("trellis2", "trellis2", 0);
    t.sch.registry.mutex.lockUncancelable(t.sch.io);
    t.sch.registry.markReadyLocked(staged, 24 * MIB);
    t.sch.registry.mutex.unlock(t.sch.io);
    staged.media_plugin = &fake_media;
    defer staged.media_plugin = null;
    staged.refcount.store(1, .release);
    defer staged.refcount.store(0, .release);

    // `system.memoryNow().active` + `est` fits `max_resident_mem` without `staged`'s 24 MiB, so only counting
    // `outsideLiveTotalLocked` makes `makeRoomInCap` evict the oldest cached prompt to fit all three.
    const new = try beginTestLoad(&t, 0, 0);
    try testing.expect(new.load_yields);
    try testing.expect(makeRoomInCap(&t.sch, new));
    try t.expectHeld(1, &.{2000});
}

// Bar: when only the GPU working set is tight, makeRoomInRam leaves an older non-MLX engine resident and unloads MLX residents.
test "3D load gate: makeRoomInRam spares an older non-MLX engine when only the GPU working set is tight" {
    if (mlx.cudaAvailable()) return;
    const GiB: u64 = 1 << 30;
    const Served = @import("../../../host/engines/served.zig").Served;
    const abi = @import("../../../abi/engine.zig");
    const saved_unload = model_registry_mod.generations().last_unload;
    defer model_registry_mod.generations().last_unload = saved_unload;

    const NoopEngine = struct {
        var handle: u8 = 0;
        var gauges: @import("../../../host/engines/served.zig").Gauges = .{};
        fn close(_: *anyopaque) callconv(.c) void {}
        var table: abi.Engine = blk: {
            var e: abi.Engine = undefined;
            e.close = &close;
            break :blk e;
        };
        fn attach(lm: *LoadedModel) !void {
            const s = try testing.allocator.create(Served);
            s.* = .{
                .gpa = testing.allocator,
                .kind = .ane,
                .table = &table,
                .handle = &handle,
                .info = undefined,
                .host = undefined,
                .progress = &lm.load_progress,
                .gauges = &gauges,
                .metrics = null,
            };
            lm.engine = s;
        }
    };

    // Subcase 1: RAM already fits (40 GiB >= 24.5 GiB), GPU is short (15 GiB < 24.5 GiB), and only an ANE model is idle -> spare it.
    {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        for (t.model) |m| m.refcount.store(1, .release);
        const ane = try t.sch.registry.registerStub("ane", "ane", 0);
        t.sch.registry.mutex.lockUncancelable(t.sch.io);
        t.sch.registry.markReadyLocked(ane, 15 * GiB);
        t.sch.registry.mutex.unlock(t.sch.io);
        ane.last_used_ns = 1;
        try NoopEngine.attach(ane);
        defer ane.closeEngine();

        model_registry_mod.generations().last_unload = .{};
        system.memoryOverrides().* = .{
            .device_working_set = 257 * GiB,
            .mlx = .{ .active = 242 * GiB, .pool = 0 },
            .load_available = 40 * GiB,
        };
        makeRoomInRam(&t.sch, "hunyuan3d", 20 * GiB);
        try testing.expectEqual(model_registry_mod.LoadState.ready, ane.state);
        try testing.expectEqual(@as(u64, 0), model_registry_mod.generations().last_unload.bytes);
    }

    // Subcase 2: both RAM (10 GiB) and GPU (15 GiB) are short; unloading the newer 20 GiB MLX model satisfies both without evicting older ANE.
    {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        t.model[0].refcount.store(1, .release);
        t.model[1].bytes_resident = 20 * GiB;
        t.model[1].bytes_live = 20 * GiB;
        t.model[1].last_used_ns = 2;
        t.sch.registry.current_resident_bytes = 20 * GiB;
        const ane = try t.sch.registry.registerStub("ane", "ane", 0);
        t.sch.registry.mutex.lockUncancelable(t.sch.io);
        t.sch.registry.markReadyLocked(ane, 15 * GiB);
        t.sch.registry.mutex.unlock(t.sch.io);
        ane.last_used_ns = 1;
        try NoopEngine.attach(ane);
        defer ane.closeEngine();

        system.memoryOverrides().* = .{
            .device_working_set = 257 * GiB,
            .mlx = .{ .active = 242 * GiB, .pool = 0 },
            .load_available = 10 * GiB,
        };
        makeRoomInRam(&t.sch, "hunyuan3d", 20 * GiB);
        try testing.expectEqual(model_registry_mod.LoadState.ready, ane.state);
        try testing.expectEqual(model_registry_mod.LoadState.unloaded, t.model[1].state);
    }
}
