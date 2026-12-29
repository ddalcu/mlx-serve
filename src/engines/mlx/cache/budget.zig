//! Hot-cache budgets, residency publishing, SSD flush and shutdown persistence.

const std = @import("std");
const crt = @import("../../../sdk/util/crt.zig");
const mlx = @import("../../../mlx/ffi.zig");
const system = @import("../../../sdk/util/system.zig");
const env = @import("../../../env.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const metrics_mod = @import("../../../host/metrics/metrics.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const http_server = @import("../../../host/http/server.zig");
const plugin_driver = @import("../plugin/driver.zig");
const hot_cache_plan = @import("../admission/hot_cache_plan.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const PressureGauge = @import("../../../host/gpu_thread/scheduler.zig").PressureGauge;
const testing = std.testing;

const Scheduler = @import("../../../host/gpu_thread/scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("server_root").mlx_scheduler;
const drainSideQueues = scheduler_mod.loop.drainSideQueues;

/// Republish the hot cache's residency for the connection thread's admission guard.
/// Called from the inference thread after a commit, eviction, invalidation or model switch.
pub const BUDGET_REVISE_WINDOW_NS: u64 = 10 * std.time.ns_per_s;

/// How a budget resolve differs from the load-time one: the cache's own resident bytes
/// are excluded from the machine read, and the resolver keeps quiet (`setBudget` logs).
pub const BudgetRevise = @import("../../../host/gpu_thread/scheduler.zig").BudgetRevise;

/// Re-clamp every resident model's hot-cache budget after residency changed (#364): the
/// load-time clamp read the machine with the other models on it and was never revisited, so
/// a model loaded beside a large one kept a ~0 budget for life. Each cache's own resident
/// entries are excluded from the read so a full cache cannot ratchet itself down.
/// `grow_only`: the free figure lags an unload's freed pages, so a revise that follows one may
/// raise a budget but never lower it; lowering evicts entries the settled figure would keep.
pub fn reviseHotCacheBudgets(sch: *Scheduler, grow_only: bool) void {
    if (sch.prefix_cache_mem_resolver == null) return;
    sch.registry.mutex.lockUncancelable(sch.io);
    // The resolver publishes the process-global budget the admission guard reads, so the
    // current model goes last.
    for ([_]bool{ false, true }) |current_pass| {
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if ((entry == sch.current_model) != current_pass) continue;
            if (entry.state == .ready) reviseBudget(sch, entry, grow_only);
        }
    }
    sch.registry.mutex.unlock(sch.io);
    publishHotCacheResidency(sch);
}

fn reviseBudget(sch: *Scheduler, entry: *LoadedModel, grow_only: bool) void {
    const hc = entry.prefix_cache orelse return;
    if (!hc.ram_enabled) return;
    const config = entry.config orelse return;
    var idle: u64 = 0;
    const budget = sch.prefix_cache_mem_resolver.?(config, sch.prefix_cache_mem_bytes, .{ .exclude_bytes = hc.residentBytes(), .quiet = true }, &idle);
    if (grow_only and prefix_cache_mod.HotPrefixCache.budgetShrinks(hc.max_kv_bytes, budget)) return;
    hc.setBudget(budget);
    hc.ssd_idle_mem = idle;
}

/// A squeezed hot cache takes its room back from an idle media model: the media model reloads in seconds when next
/// asked for, a module-state chat model with no room for its snapshot re-prefills the whole conversation every turn.
/// Inference thread only, in the main pass before `hc`'s model prefills; the armed window revises the budgets.
pub fn reclaimSqueezedCache(sch: *Scheduler, hc: *prefix_cache_mod.HotPrefixCache) void {
    const victim = squeezedCacheVictim(sch, hc) orelse return;
    log.info("[hot-cache] budget squeezed to {d} MB: unloading idle media model id={s}\n", .{ hc.max_kv_bytes >> 20, victim.id });
    scheduler_mod.loads.unloadEntry(sch, victim);
    sch.budget_revise_sw = io_util.Stopwatch.init(sch.io);
}

/// The idle media model `reclaimSqueezedCache` unloads, marked `.evicting`; null while `hc` is not squeezed or no
/// media model is idle. One unload per squeeze: a shortage from outside the server must not take every media model.
fn squeezedCacheVictim(sch: *Scheduler, hc: *prefix_cache_mod.HotPrefixCache) ?*LoadedModel {
    if (hc.squeezed_from == 0) return null;
    sch.registry.refreshKeepResident();
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    const victim = sch.registry.pickLruMedia() orelse return null;
    sch.registry.markEvictingLocked(victim);
    hc.squeezed_from = 0;
    return victim;
}

const SETTINGS_READ_MS: i64 = 1000;
const SETTINGS_WAKE_MS: u32 = 5000;

/// Applies an edited `prefix_cache_mem` (model-settings.json) to the loaded models. Reads nothing, and lets the idle
/// loop park until work arrives (null), until a request has read a file that names the key; from then on it looks at the
/// file itself and the idle loop wakes for it. Inference thread, between passes.
pub fn followCacheSettings(sch: *Scheduler) ?u32 {
    return followCacheSettingsAt(sch, crt.monotonicMs());
}

fn followCacheSettingsAt(sch: *Scheduler, now_ms: i64) ?u32 {
    const file = sch.registry.pin_settings orelse return null;
    if (sch.prefix_cache_mem_resolver == null or !file.names_cache_mem.load(.acquire)) return null;
    if (now_ms - sch.cache_settings_ms < SETTINGS_READ_MS) return SETTINGS_WAKE_MS;
    sch.cache_settings_ms = now_ms;
    // Only this thread frees a model, so the file is read outside the registry mutex.
    var buf: [64]*LoadedModel = undefined;
    for (sch.registry.readyModels(&buf)) |entry| {
        const hc = entry.prefix_cache orelse continue;
        const config = entry.config orelse continue;
        const edit = file.cacheMemEdit(sch.io, .{ .path = entry.path, .real = entry.real_path }, entry.gguf_file, &entry.cache_mem_seen) orelse continue;
        if (std.meta.eql(config.prefix_cache_mem_override, edit.bytes)) continue;
        config.prefix_cache_mem_override = edit.bytes;
        // Lowered, the next save drops what is over it.
        if (hc.ram_enabled) hc.max_entries = hot_cache_plan.entryLimit(config, sch.prefix_cache_capacity, sch.prefix_cache_mem_bytes);
        const published = hot_cache_plan.resolvedPrefixCacheMem();
        const squeezed = hc.squeezed_from != 0;
        reviseBudget(sch, entry, false);
        // The admission guard reads the current model's budget.
        if (entry != sch.current_model) hot_cache_plan.publishResolvedPrefixCacheMem(published);
        // A size lowered by hand is no shortage: `reclaimSqueezedCache` unloads no media model for it.
        if (!squeezed) hc.squeezed_from = 0;
        publishHotCacheResidency(sch);
    }
    return SETTINGS_WAKE_MS;
}

pub fn memoryPressureGauge() PressureGauge {
    return .{ .enabled = !env.present(.MLX_SERVE_PREFIX_CACHE_PRESSURE) or env.on(.MLX_SERVE_PREFIX_CACHE_PRESSURE) };
}

/// The budgets are clamped against free memory when a model loads or unloads; another app taking that memory later
/// moves nothing here. The kernel's memory-pressure level says when it has: a worse level re-clamps every budget as
/// a load does, a better one may raise them again. Returns how long the idle loop may park before the next reading:
/// null (until work arrives) where nothing is clamped or the OS has no level, 1 s while the level is high or
/// changing, else 5 s.
pub fn followMemoryPressure(sch: *Scheduler) ?u32 {
    return followMemoryPressureAt(sch, crt.monotonicMs());
}

fn followMemoryPressureAt(sch: *Scheduler, now_ms: i64) ?u32 {
    if (sch.prefix_cache_mem_resolver == null or !sch.memory_pressure.enabled) return null;
    const gauge = &sch.memory_pressure;
    if (gauge.sampleAt(now_ms)) |move| {
        log.info("[hot-cache] memory pressure {s}: {s}, re-clamping the budgets\n", .{ @tagName(move), gauge.levelName() });
        reviseHotCacheBudgets(sch, move == .eased);
    }
    if (!gauge.readable) return null;
    return if (gauge.level != 0 or gauge.settling()) 1000 else 5000;
}

/// Active, parked and pending-capture state, counted once per model. Cache-owned snapshots bill separately.
/// Inference thread only; the caller must not hold registry.mutex.
pub fn moduleStateBytes(sch: *Scheduler) u64 {
    var bytes: u64 = 0;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        const t = entry.transformer orelse continue;
        bytes += plugin_driver.stateBytes(t);
    }
    return bytes;
}

/// The view must not outlive its cache: before `leaving`'s cache is freed, hand the view to
/// another resident chat model's, the default's when it has one, or to none.
pub fn moveHotCacheViewOff(sch: *Scheduler, leaving: *LoadedModel) void {
    const view = sch.hot_prefix_cache orelse return;
    if (leaving.prefix_cache == null or view != leaving.prefix_cache.?) return;
    sch.hot_prefix_cache = null;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry == leaving or entry.state != .ready or !ModelRegistry.chatCapable(entry)) continue;
        const hc = if (entry.prefix_cache) |h| h else continue;
        sch.hot_prefix_cache = hc;
        if (std.mem.eql(u8, sch.registry.default_id, entry.id)) break;
    }
}

pub fn publishHotCacheResidency(sch: *Scheduler) void {
    const bytes: u64 = if (sch.hot_prefix_cache) |hc| hc.residentBytes() else 0;
    sch.resident_hot_cache_bytes.store(bytes, .monotonic);
    const reclaimable: u64 = if (sch.hot_prefix_cache) |hc| hc.reclaimableBytes() else 0;
    sch.reclaimable_hot_cache_bytes.store(reclaimable, .monotonic);
    if (sch.hot_prefix_cache) |hc| {
        sch.hot_cache_parked_bytes.store(hc.parkedBytes(), .monotonic);
        sch.hot_cache_checked_out_bytes.store(hc.checkedOut().bytes, .monotonic);
        sch.hot_cache_evicted_billed_bytes.store(hc.evicted_billed_bytes, .monotonic);
        sch.hot_cache_evicted_live_bytes.store(hc.evicted_live_bytes, .monotonic);
    } else for ([_]*std.atomic.Value(u64){ &sch.hot_cache_parked_bytes, &sch.hot_cache_checked_out_bytes }) |gauge| gauge.store(0, .monotonic);
    // Live module state is published with the live KV (`publishLiveKvResidency`, per pass and per chunk), never here:
    // it is not evictable, and republishing live sessions here would drop the slot being prefilled.
    publishHotCacheDigests(sch);
    if (sch.metrics != null) publishCachedSessions(sch);
}

/// Caller must not hold `registry.mutex`.
fn publishCachedSessions(sch: *Scheduler) void {
    var rows: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined;
    var used: [metrics_mod.MAX_SESSIONS]i64 = undefined;
    var n: usize = 0;
    var total: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            const hc = if (entry.prefix_cache) |h| h else continue;
            total += hc.entries.items.len;
            for (hc.entries.items) |*e| {
                // The list has fewer rows than a cache may have entries: the last used ones get them.
                const i = if (n < rows.len) n else std.mem.indexOfMin(i64, &used);
                if (n < rows.len) n += 1 else if (e.touched_ms <= used[i]) continue;
                const len: u32 = @intCast(@min(e.tokens.len, std.math.maxInt(u32)));
                rows[i] = .init(entry.id, .cached, len, len, 0, e.kv_bytes);
                rows[i].entry_id = e.id;
                used[i] = e.touched_ms;
            }
        }
    }
    sch.hot_cache_entries.store(total, .monotonic);
    sch.digest_mu.lockUncancelable(sch.io);
    defer sch.digest_mu.unlock(sch.io);
    @memcpy(sch.cached_sessions[0..n], rows[0..n]);
    sch.cached_session_count = n;
}

/// Publish what old prompts of each model can give a load, and swap in a fresh digest snapshot (inference thread only).
/// The digests count what live requests share too: a prompt admitted on that waits for those requests.
/// An allocation failure keeps the previous snapshot: a stale digest is a hint, an empty one
/// credits bytes that exist.
fn publishHotCacheDigests(sch: *Scheduler) void {
    var buf: [64]ModelCache = undefined;
    const caches = readyCaches(sch, null, &buf);
    defer for (caches) |c| c.hc.clearHolds();
    var all: std.ArrayList(prefix_cache_mod.HotPrefixCache.EntryDigest) = .empty;
    defer all.deinit(sch.allocator);
    var residency: u64 = 0;
    for (caches) |c| {
        c.hc.markOwed();
        const leaves = c.hc.leavingBytes(true);
        residency +|= leaves;
        const own = c.hc.digestsAlloc(sch.allocator, sch.valkey_tier != null) catch return;
        defer sch.allocator.free(own);
        const model: u64 = if (c.model) |m| @intFromPtr(m.config) else 0;
        for (own) |*d| d.fingerprint ^= model; // equal prompts of two models stay apart
        all.appendSlice(sch.allocator, own) catch return;
        const rest = c.hc.residentBytes() -| leaves;
        if (rest > 0) all.append(sch.allocator, .{ .fingerprint = 0, .len = 0, .kv_bytes = rest, .rest_of = model }) catch return;
    }
    markInUse(sch, caches, null);
    const waits = waitingBill(sch);
    for (caches) |c| if (c.model) |m| m.cache_leaves.store(c.hc.leavingBytes(false) -| waits, .monotonic);
    const fresh = all.toOwnedSlice(sch.allocator) catch return;
    sch.digest_mu.lockUncancelable(sch.io);
    const old = sch.hot_cache_digests;
    sch.hot_cache_digests = fresh;
    // Published under the same lock as the digests it describes.
    sch.digest_residency = residency;
    sch.digest_mu.unlock(sch.io);
    if (old.len > 0) sch.allocator.free(old);
}

/// Connection-thread entry point: `resident` is what all models' caches hold that a prompt of `config`'s model could take,
/// `reclaimable` what of it an eviction pass can prove it will get back. Without the ids, the last loaded model's figures.
pub fn hotCacheRoomFor(server: ?*Scheduler, config: *const model_mod.ModelConfig, prompt_tokens: ?[]const u32) struct { resident: u64, reclaimable: u64 } {
    const sch = server orelse return .{ .resident = 0, .reclaimable = 0 };
    const ids = prompt_tokens orelse return .{ .resident = sch.resident_hot_cache_bytes.load(.monotonic), .reclaimable = sch.reclaimable_hot_cache_bytes.load(.monotonic) };
    const fp: ?u64 = if (prefix_cache_mod.HotPrefixCache.prefixFingerprint(ids)) |f| f ^ @intFromPtr(config) else null;
    sch.digest_mu.lockUncancelable(sch.io);
    defer sch.digest_mu.unlock(sch.io);
    var resident = sch.digest_residency;
    for (sch.hot_cache_digests) |d| if (d.rest_of == @intFromPtr(config)) {
        resident +|= d.kv_bytes;
    };
    return .{ .resident = resident, .reclaimable = prefix_cache_mod.HotPrefixCache.reclaimableFromDigests(sch.hot_cache_digests, resident, fp) };
}

/// A ready model's prefix cache; `model` is null for one the registry does not list.
const ModelCache = struct { hc: *prefix_cache_mod.HotPrefixCache, model: ?*LoadedModel };

/// The caches of all ready models, and `own`. Inference thread only: unloads run here too, so the pointers stay valid.
fn readyCaches(sch: *Scheduler, own: ?*prefix_cache_mod.HotPrefixCache, out: []ModelCache) []ModelCache {
    var n: usize = 0;
    // No view: no ready chat model has a cache.
    if (sch.hot_prefix_cache != null) {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |e| if (n < out.len and e.*.state == .ready) if (e.*.prefix_cache) |hc| {
            out[n] = .{ .hc = hc, .model = e.* };
            n += 1;
        };
    }
    for ([_]?*prefix_cache_mod.HotPrefixCache{ sch.hot_prefix_cache, own }) |extra| if (extra) |hc| {
        for (out[0..n]) |c| {
            if (c.hc == hc) break;
        } else if (n < out.len) {
            out[n] = .{ .hc = hc, .model = null };
            n += 1;
        }
    };
    return out[0..n];
}

/// Marks what stays: what live requests were restored from or have saved, which would give nothing back, what the SSD
/// tier still owes, and what the next requests in line go on from, which they may have been let in on. `keep`, a prompt
/// that asks for room, takes those last of all. Marks as shared what else those requests may hold. The caller clears it.
fn markInUse(sch: *Scheduler, caches: []const ModelCache, keep: ?*const Slot) void {
    if (caches.len == 0) return;
    for (caches) |c| {
        c.hc.markOwed();
        for (c.hc.entries.items) |*e| if (e.saved_by != null) c.hc.markStays(e.id);
        @import("../commit.zig").lookAhead(sch, c.hc, keep);
    }
    if (keep) |s| if (s.restored_entry != 0) markHeld(s);
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for ([_][]const *Slot{ sch.decoding.items, sch.cleanup_queue.items }) |live| for (live) |s| markHeld(s);
    for (sch.prefilling[sch.prefilling_from..sch.n_prefilling]) |s| if (s.restored_entry != 0) markHeld(s); // one group reads together
    for ([_]?*const Slot{ sch.boundary_slot, sch.boundary_outer }) |slot| if (slot) |s| markHeld(s);
}

fn markHeld(s: *const Slot) void {
    const hc = s.prefix_cache orelse return;
    hc.markStays(s.restored_entry);
    hc.markShared(.{ .ids = s.full_prompt, .frozen = s.cache.split_prefix_enabled });
}

/// The largest bill of the prompts in line: a load leaves them the room they were let in on, and they wait for each other.
fn waitingBill(sch: *Scheduler) u64 {
    const bill = @import("../scheduler.zig").globals().prefill_admission_numbers orelse return 0;
    var most: u64 = 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.pending.items) |s| if (s.model.config) |cfg| {
        most = @max(most, bill(cfg, s.full_prompt.len, s.max_tokens, s.cache.config, s.enable_mtp)[0]);
    };
    return most;
}

/// Old prompts make room for other work: the oldest of any model leaves first, as many as `missing` bytes take. None
/// leaves when what surely comes back is too little (`leavingBytes`). Returns what MLX got back: an entry whose buffers
/// something else still holds gives nothing, and the next one goes. Inference thread only.
pub fn yieldCaches(sch: *Scheduler, missing: u64, keep: ?*const Slot) u64 {
    if (missing == 0) return 0;
    var buf: [64]ModelCache = undefined;
    const caches = readyCaches(sch, if (keep) |s| s.prefix_cache else null, &buf);
    markInUse(sch, caches, keep);
    defer for (caches) |c| c.hc.clearHolds();
    var leaving: u64 = 0;
    for (caches) |c| leaving +|= c.hc.leavingBytes(false);
    if (leaving < missing +| if (keep == null) waitingBill(sch) else 0) return 0;
    const before = system.memoryNow().active;
    var back: u64 = 0;
    while (back < missing) {
        var oldest: ?*prefix_cache_mod.HotPrefixCache = null;
        for (caches) |c| if (c.hc.leavesNext()) |e| if (oldest == null or e.used < oldest.?.leavesNext().?.used) {
            oldest = c.hc;
        };
        const hc = oldest orelse break;
        hc.evictAt(hc.leavesNext().?.idx, "making room");
        back = before -| system.memoryNow().active;
    }
    log.info("  [hot-cache] old prompts made room: {d} MB came back of {d} MB missing\n", .{ back >> 20, missing >> 20 });
    publishHotCacheResidency(sch);
    return back;
}

/// `yieldCaches` for a load: the pages go back to the OS, and the load's memory check waits for them.
pub fn yieldForLoad(sch: *Scheduler, missing: u64) u64 {
    const back = yieldCaches(sch, missing, null);
    if (back == 0) return 0;
    _ = mlx.mlx_clear_cache();
    model_registry_mod.generations().last_unload.record(model_registry_mod.monotonicMs(), back);
    return back;
}

/// The loop is about to park with no request alive: refresh the probes and let the cache say what is still checked out.
pub fn noteIdle(sch: *Scheduler) void {
    if (sch.hot_prefix_cache) |hc| hc.noteIdle();
    publishHotCacheResidency(sch);
}

/// One bounded SSD slice per resident model that still owes one (its oldest owed session first);
/// returns progress, busy, or done. The caller re-checks for work between calls.
/// Inference thread only: unloads run here too, so the collected pointers stay valid.
pub fn flushOwedDiskSlices(sch: *Scheduler) prefix_cache_mod.FlushResult {
    var owed: [16]prefix_cache_mod.FlushTarget = undefined;
    var result: prefix_cache_mod.FlushResult = .done;
    for (owed[0..diskCaches(sch, &owed, true)]) |o| {
        const slice = if (admitModuleStaging(sch, o.hc)) o.hc.flushOwedSlice(o.s) else .busy;
        if (slice == .progress) result = .progress;
        if (slice == .busy and result != .progress) result = .busy;
        if (slice == .quiet and result == .done) result = .quiet;
    }
    return result;
}

/// Staged CPU bytes share the unified-memory ceiling with every resident binding's tensors.
pub fn stagedHostBytes(sch: *Scheduler) u64 {
    const remote_staged: u64 = if (sch.valkey_tier) |vt| vt.stagedBytes() else 0;
    var bytes: u64 = http_server.cacheTransferReservedBytes() +| remote_staged;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        if (entry.prefix_cache) |hc| bytes +|= hc.stagedHostBytes();
    }
    return bytes;
}

const ModuleStagingProbe = struct {
    sch: *Scheduler,
    hc: *prefix_cache_mod.HotPrefixCache,
    cfg: *const model_mod.ModelConfig,

    fn fits(ctx: ?*anyopaque) bool {
        const self: *@This() = @ptrCast(@alignCast(ctx.?));
        const need = self.hc.nextModuleStagingBytes();
        if (need == 0) return true;
        return need <= @import("../admission/prefill_chunk.zig").prefillHeadroomNow(self.cfg, stagedHostBytes(self.sch));
    }
};

fn admitModuleStaging(sch: *Scheduler, hc: *prefix_cache_mod.HotPrefixCache) bool {
    if (hc.nextModuleStagingBytes() == 0) return true;
    const cfg = cacheConfig(sch, hc) orelse return false;
    var probe: ModuleStagingProbe = .{ .sch = sch, .hc = hc, .cfg = cfg };
    const report = hc.evictLruToAdmit(0, &probe, ModuleStagingProbe.fits, false);
    if (report.entries > 0) publishHotCacheResidency(sch);
    return report.admitted;
}

fn cacheConfig(sch: *Scheduler, hc: *prefix_cache_mod.HotPrefixCache) ?*const model_mod.ModelConfig {
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.state == .ready and entry.prefix_cache == hc) return entry.config;
    }
    return null;
}

/// Neural Engine requests run on their workers while this thread parks, and still keep the Mac awake.
pub fn holdsSleepWhileParked(sch: *const Scheduler) bool {
    return sch.offloaded.items.len > 0;
}

/// The hot caches of ready models with a disk tier (only those owing a slice when `owed_only`).
/// Inference thread only: unloads run here too, so the collected pointers stay valid.
fn diskCaches(sch: *Scheduler, out: []prefix_cache_mod.FlushTarget, owed_only: bool) usize {
    var n: usize = 0;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        if (n == out.len) break;
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        const hc = if (entry.prefix_cache) |h| h else continue;
        if (hc.disk == null or (owed_only and !hc.disk_dirty)) continue;
        const xf = entry.transformer orelse continue;
        out[n] = .{ .hc = hc, .s = xf.s };
        n += 1;
    }
    return n;
}

/// SIGTERM's bounded SSD flush (`--shutdown-persist-secs`), on this thread once the loop has
/// stopped: what the idle flush has not landed, until the deadline `serve` armed. Off when unarmed.
pub fn persistAtShutdown(sch: *Scheduler) void {
    const deadline_ms = sch.shutdown_deadline_ms.load(.acquire);
    if (deadline_ms == 0) return;
    // A slot cancelled as `shutdown` flipped can still sit in the cleanup queue: commit it and
    // return its checkout, or its session reads as checked out.
    _ = drainSideQueues(sch);
    var targets: [16]prefix_cache_mod.FlushTarget = undefined;
    const n = diskCaches(sch, &targets, false);
    if (n == 0) return;
    const sw = io_util.Stopwatch.init(sch.io);
    const t = prefix_cache_mod.shutdownPersist(targets[0..n], io_util.MonotonicClock{ .io = sch.io }, deadline_ms);
    const mb = 1024.0 * 1024.0;
    log.info("[disk-cache] shutdown persist: {d} written ({d:.1} MB), {d} left (deadline), {d} left (store declined), {d} skipped checked-out, {d} failures, {d:.1} MB dropped at the deadline, {d:.1} s\n", .{
        t.written,
        @as(f64, @floatFromInt(t.bytes)) / mb,
        t.left_deadline,
        t.left_declined,
        t.checked_out,
        t.failures,
        @as(f64, @floatFromInt(t.dropped_bytes)) / mb,
        @as(f64, @floatFromInt(sw.read())) / std.time.ns_per_s,
    });
}

// Leave room for a long prefix write while keeping RAM reclamation responsive.
const unload_persist_budget_ms: i64 = 1_000;

pub fn unloadPersistDeadline(io: std.Io) i64 {
    return io_util.nowMsMonotonic(io) + unload_persist_budget_ms;
}

/// A finished request of `entry` (null: of any model) still waits for the loop's drain, which reads the model's cache and may save into it.
pub fn slotQueued(sch: *Scheduler, entry: ?*const LoadedModel) bool {
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (sch.cleanup_queue.items) |s| if (entry == null or s.model == entry) return true;
    return false;
}

/// Drain `entry`'s finished requests, then flush its owed prefix-cache entries to its SSD tier, before
/// `unloadResident()` frees RAM, so idle eviction / model switches shorter than the 60 s quiet window still
/// preserve warm reuse. Inference thread only; nobody holds `entry`, so no request joins the queue.
pub fn persistForUnload(sch: *Scheduler, entry: *LoadedModel, deadline_ms: i64) void {
    while (slotQueued(sch, entry)) _ = drainSideQueues(sch);
    const hc = entry.prefix_cache orelse return;
    if (hc.disk == null or !hc.diskOwed()) return;
    const xf = entry.transformer orelse return;
    const sw = io_util.Stopwatch.init(sch.io);
    const t = prefix_cache_mod.unloadPersist(hc, xf.s, io_util.MonotonicClock{ .io = sch.io }, deadline_ms, &sch.shutdown_deadline_ms);
    const mb = 1024.0 * 1024.0;
    log.info("[disk-cache] unload persist (id={s}): {d} written ({d:.1} MB), {d} left (deadline), {d} left (store declined), {d} failures, {d:.1} MB dropped at the deadline, {d:.3} s\n", .{
        entry.id,
        t.written,
        @as(f64, @floatFromInt(t.bytes)) / mb,
        t.left_deadline,
        t.left_declined,
        t.failures,
        @as(f64, @floatFromInt(t.dropped_bytes)) / mb,
        @as(f64, @floatFromInt(sw.read())) / std.time.ns_per_s,
    });
}

pub const armShutdownDeadline = @import("../../../host/http/server.zig").armShutdownDeadline;

// ── tests ──

test "staged host bytes include every ready model writer regardless of the current cache view" {
    const disk = @import("ssd/disk_tier.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    const a = try reg.registerStub("a", "/a", 1);
    const b = try reg.registerStub("b", "/b", 1);
    for ([_]*LoadedModel{ a, b }) |e| {
        e.state = .ready;
        e.prefix_cache = try testHotCache();
        const hc = e.prefix_cache.?;
        hc.disk = try disk.DiskTier.init(testing.allocator, testing.io, base, e.id, 0, 512);
        hc.disk.?.enableBackgroundWriter();
        const w = hc.disk.?.writer.?;
        w.setPaused(true);
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/staged", .{hc.disk.?.root});
        const bytes = try testing.allocator.dupe(u8, if (e == a) "one" else "second");
        try testing.expectEqual(.accepted, try w.trySubmit(path, bytes));
    }
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = testing.io;
    sch.hot_prefix_cache = b.prefix_cache;
    sch.valkey_tier = null;
    try testing.expectEqual(@as(u64, 9), stagedHostBytes(&sch));
    a.state = .unloaded;
    try testing.expectEqual(@as(u64, 6), stagedHostBytes(&sch));
    a.state = .ready;
}

test "staged host bytes include inbound and outbound cache transfer reservations" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = testing.io;
    sch.valkey_tier = null;

    try testing.expect(http_server.reserveCacheImportBytes(11));
    defer http_server.releaseCacheImportBytes(11);
    try testing.expect(http_server.reserveCacheExportBytes(17));
    defer http_server.releaseCacheExportBytes(17);
    try testing.expectEqual(@as(u64, 28), stagedHostBytes(&sch));
}

test "idle flush reports busy while submitted module files await their writer" {
    const disk = @import("ssd/disk_tier.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("module", "/module", 1);
    entry.state = .ready;
    entry.prefix_cache = try testHotCache();
    const hc = entry.prefix_cache.?;
    const Check = struct {
        fn header(_: ?*anyopaque, _: []const u8, _: *const disk.module_record.Envelope) bool {
            return true;
        }
    };
    hc.disk = try disk.DiskTier.initWithModule(testing.allocator, testing.io, base, "busy", 0, 512, .{ .identity = "fixture", .validate = &Check.header });
    const d = &hc.disk.?;
    d.armTestSpace(1 << 40, 2 << 40);
    d.enableBackgroundWriter();
    const tokens = @as([512]u32, @splat(7));
    const id = (try d.registerModule(.{ .tokens = &tokens, .prefix_key = 1, .has_tools = false, .quant = @import("kv_quant.zig").KVQuantConfig.dense, .header = "header", .tensors = &.{.{ .name = "ring", .dtype = "F32", .shape = &.{1}, .bytes = 4 }} })).?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const arr = mlx.mlx_array_new_data(&[_]f32{1}, &[_]c_int{1}, 1, .float32);
    var tensors = [_]disk.DiskTier.NamedTensor{.{ .key = @constCast("ring"), .arr = arr }};
    // Staging swaps each list entry for its contiguous copy and frees the original.
    defer _ = mlx.mlx_array_free(tensors[0].arr);
    for (0..3) |_| {
        try testing.expectEqual(.progress, try d.stageModulePart(id, &tensors, cpu));
        d.drainWriter();
    }
    d.writer.?.setPaused(true);
    try testing.expectEqual(.done, try d.submitModuleMeta(id));
    hc.disk_dirty = true;
    var xfm: @import("../transformer.zig").Transformer = undefined;
    xfm.s = cpu;
    entry.transformer = &xfm;
    defer entry.transformer = null;
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = testing.io;
    sch.valkey_tier = null;
    try testing.expectEqual(.busy, flushOwedDiskSlices(&sch));
    try testing.expectEqual(.busy, flushOwedDiskSlices(&sch));
    try testing.expectEqual(disk.module_record.State.submitted, d.moduleState(id).?);
    d.writer.?.setPaused(false);
    d.drainWriter();
    try testing.expectEqual(.done, flushOwedDiskSlices(&sch));
    try testing.expect(d.entryWholeOnDisk(id));
}

test "a parked inference thread keeps the Mac awake only while Neural Engine requests run" {
    var sch: Scheduler = undefined;
    sch.offloaded = .empty;
    defer sch.offloaded.deinit(testing.allocator);
    try testing.expect(!holdsSleepWhileParked(&sch));
    var ane: Slot = undefined;
    try sch.offloaded.append(testing.allocator, &ane);
    try testing.expect(holdsSleepWhileParked(&sch));
}

test "hot-cache view: a model's cache leaving takes the view with it, to the default chat model first" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 4, 0, null);
    defer reg.deinit();
    var chat_cfg = model_mod.ModelConfig{};
    chat_cfg.model_type = "qwen3_5";
    var tts_cfg = model_mod.ModelConfig{};
    tts_cfg.model_type = "kokoro";
    const a = try reg.registerStub("a", "/m/a", 64);
    const b = try reg.registerStub("b", "/m/b", 64);
    const c = try reg.registerStub("c", "/m/c", 64);
    const tts = try reg.registerStub("tts", "/m/tts", 64);
    defer for ([_]*LoadedModel{ a, b, c, tts }) |e| {
        e.config = null;
    };
    for ([_]*LoadedModel{ a, b, c, tts }) |e| {
        e.config = &chat_cfg;
        e.state = .ready;
        e.prefix_cache = try testHotCache();
    }
    tts.config = &tts_cfg;
    reg.default_id = "c";
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = reg.io;

    // Another model leaving does not touch the view.
    sch.hot_prefix_cache = a.prefix_cache.?;
    moveHotCacheViewOff(&sch, b);
    try testing.expectEqual(@as(?*prefix_cache_mod.HotPrefixCache, a.prefix_cache.?), sch.hot_prefix_cache);
    // The owner leaving hands it to the default chat model, never to a media model.
    moveHotCacheViewOff(&sch, a);
    try testing.expectEqual(@as(?*prefix_cache_mod.HotPrefixCache, c.prefix_cache.?), sch.hot_prefix_cache);
    // With no other chat model resident, the view is dropped, never left on a freed cache.
    b.state = .unloaded;
    a.state = .unloaded;
    moveHotCacheViewOff(&sch, c);
    try testing.expect(sch.hot_prefix_cache == null);
}

test "a model that makes room for a load goes after its finished requests, which still point into its cache" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();
    var cfg: model_mod.ModelConfig = .{ .model_type = "qwen3_5", .num_hidden_layers = 1 };
    const m = try reg.registerStub("m", "/m", 0);
    defer m.config = null;
    m.config = &cfg;
    m.state = .ready;
    m.bytes_resident = 1 << 61;
    m.prefix_cache = try testHotCache();
    var sch: Scheduler = undefined;
    initPressureTestScheduler(&sch, reg);
    emptyQueues(&sch);
    defer sch.cleanup_queue.deinit(testing.allocator);
    // One more than a drain takes.
    for (0..scheduler_mod.MAX_BATCH_GROUP + 1) |_| {
        const slot = try Slot.init(testing.allocator, testing.io, &cfg, .{ .model = m, .prompt_ids = &.{1}, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 1 }, .dense);
        try sch.cleanup_queue.append(testing.allocator, slot);
    }
    scheduler_mod.loads.makeRoomInRam(&sch, "", 1 << 60); // more than any machine has free, less than `m` holds
    try testing.expect(m.state == .unloaded);
    try testing.expectEqual(0, sch.cleanup_queue.items.len);
}

/// What the loop's drain walks, empty: for a test's bare scheduler.
pub fn emptyQueues(sch: *Scheduler) void {
    sch.queue_mu = .init;
    inline for (.{ "decoding", "cleanup_queue", "pending", "warm_queue", "offloaded", "vision_queue", "embed_queue", "cache_export_queue", "cache_import_queue" }) |q| @field(sch, q) = .empty;
    sch.prefilling_from = 0;
    sch.n_prefilling = 0;
    sch.boundary_slot = null;
    sch.boundary_outer = null;
}

/// Two ready chat models with prompts saved as real arrays, and what the guard, a prefill, a load and a job read of them.
pub const TwoModels = struct {
    pub const MIB: u64 = 1 << 20;
    cfg: [2]model_mod.ModelConfig = @splat(.{ .model_type = "qwen3_5", .num_hidden_layers = 1 }),
    model: [2]*LoadedModel = undefined,
    sch: Scheduler = undefined,
    saved: system.MemoryOverrides = undefined,
    shared: [2]mlx.mlx_array = @splat(.{}),

    /// `current` loaded last.
    pub fn init(t: *TwoModels, current: usize) !void {
        t.saved = system.memoryOverrides().*;
        const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
        for (&t.model, &t.cfg, [_][]const u8{ "a", "b" }) |*m, *cfg, id| {
            m.* = try reg.registerStub(id, id, 1);
            m.*.config = cfg;
            m.*.state = .ready;
            m.*.prefix_cache = try testHotCache();
        }
        initPressureTestScheduler(&t.sch, reg);
        t.sch.prefix_cache_mem_resolver = null;
        t.sch.hot_prefix_cache = t.model[current].prefix_cache;
        emptyQueues(&t.sch);
        t.sch.boundary_depth = 0;
        http_server.launch().global_scheduler = &t.sch;
    }

    pub fn deinit(t: *TwoModels) void {
        http_server.launch().global_scheduler = null;
        for ([_]*std.ArrayList(*Slot){ &t.sch.pending, &t.sch.decoding, &t.sch.cleanup_queue, &t.sch.offloaded }) |line| {
            for (line.items) |s| s.deinit();
            line.deinit(testing.allocator);
        }
        for (t.shared) |x| _ = mlx.mlx_array_free(x);
        for (t.model) |m| m.config = null;
        t.sch.registry.deinit();
        testing.allocator.free(t.sch.hot_cache_digests);
        system.memoryOverrides().* = t.saved;
    }

    /// Model `m` keeps a prompt of 512 ids from `first` on whose rows hold `mib` MiB, last used `age_ms` ago.
    pub fn save(t: *TwoModels, m: usize, first: u32, mib: u64, age_ms: i64) !void {
        const ids = prompt(512, first);
        var kv = try @import("../transformer.zig").KVCache.init(testing.allocator, 1);
        defer kv.deinit();
        const shape = [_]c_int{ 1, 1, ids.len, @intCast(mib * MIB / (4 * ids.len)) };
        for ([_]*mlx.mlx_array{ &kv.entries[0].keys, &kv.entries[0].values }) |x| try ones(x, &shape, .bfloat16);
        kv.entries[0].initialized = true;
        kv.step = ids.len;
        const hc = t.model[m].prefix_cache.?;
        _ = try hc.commit(&kv, &ids, false);
        hc.entries.items[hc.entries.items.len - 1].touched_ms = crt.monotonicMs() - age_ms;
        publishHotCacheResidency(&t.sch);
    }

    pub fn ones(x: *mlx.mlx_array, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try mlx.check(mlx.mlx_ones(x, shape.ptr, shape.len, dtype, cpu));
        try mlx.check(mlx.mlx_array_eval(x.*));
    }

    /// Something else holds the rows of model `m`'s first prompt too: its leaving gives nothing back.
    pub fn share(t: *TwoModels, m: usize) !void {
        const kv = &t.model[m].prefix_cache.?.entries.items[0].snapshot.entries[0];
        for (&t.shared, [_]mlx.mlx_array{ kv.keys, kv.values }) |*to, from| try mlx.check(mlx.mlx_array_set(to, from));
    }

    /// Live bytes in whole MiB: MLX may serve an array from a pooled buffer a page larger than it asked for.
    pub fn inMib(bytes: u64) u64 {
        return (bytes + MIB / 2) / MIB;
    }

    pub fn prompt(comptime n: usize, first: u32) [n]u32 {
        var ids: [n]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = first + @as(u32, @intCast(i));
        return ids;
    }

    pub fn request(t: *TwoModels, m: usize, ids: []const u32) !*Slot {
        return Slot.init(testing.allocator, testing.io, &t.cfg[m], .{ .model = t.model[m], .prompt_ids = ids, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 16 }, .dense);
    }

    /// The first ids of the prompts model `m` still holds, oldest first.
    pub fn expectHeld(t: *TwoModels, m: usize, firsts: []const u32) !void {
        const hc = t.model[m].prefix_cache.?;
        try testing.expectEqual(firsts.len, hc.entries.items.len);
        for (firsts) |f| for (hc.entries.items) |*e| {
            if (e.tokens[0] == f) break;
        } else return error.PromptGone;
    }

    /// The GPU ceiling leaves `free` bytes beside everything live now.
    pub fn leaveFree(_: *TwoModels, free: u64) void {
        system.memoryOverrides().* = .{ .static_ceiling = system.memoryNow().active + free, .device_working_set = 1 << 50, .wired_limit_mb = 0, .machine_free = .{ .idle = 1 << 50, .request = 1 << 50 } };
    }
};

/// A heap cache the registry's teardown frees, as a load allocates one.
fn testHotCache() !*prefix_cache_mod.HotPrefixCache {
    const hc = try testing.allocator.create(prefix_cache_mod.HotPrefixCache);
    hc.* = prefix_cache_mod.HotPrefixCache.init(testing.allocator, 4);
    return hc;
}

fn budget200Mb(_: *model_mod.ModelConfig, _: u64, _: BudgetRevise, idle: *u64) u64 {
    idle.* = 0;
    return 200 << 20;
}

test "hot-cache view: a revise that follows an unload raises a budget but never lowers it" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 4, 0, null);
    defer reg.deinit();
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "qwen3_5";
    const m = try reg.registerStub("m", "/m/m", 64);
    defer m.config = null;
    m.config = &cfg;
    m.state = .ready;
    m.prefix_cache = try testHotCache();
    const hc = m.prefix_cache.?;
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = reg.io;
    sch.allocator = testing.allocator;
    sch.current_model = null;
    sch.hot_prefix_cache = null;
    sch.valkey_tier = null;
    sch.prefix_cache_mem_resolver = budget200Mb;
    sch.prefix_cache_mem_bytes = 0;
    sch.metrics = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.reclaimable_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.resident_live_kv_bytes = .init(0);
    sch.queue_mu = .init;
    sch.decoding = .empty;

    hc.max_kv_bytes = 600 << 20;
    reviseHotCacheBudgets(&sch, true);
    try testing.expectEqual(@as(u64, 600 << 20), hc.max_kv_bytes);
    hc.max_kv_bytes = 100 << 20;
    reviseHotCacheBudgets(&sch, true);
    try testing.expectEqual(@as(u64, 200 << 20), hc.max_kv_bytes);
    // A load's revise is honest both ways.
    hc.max_kv_bytes = 600 << 20;
    reviseHotCacheBudgets(&sch, false);
    try testing.expectEqual(@as(u64, 200 << 20), hc.max_kv_bytes);
}

test "a squeezed hot cache takes its room back from an idle media model, never a held one or a chat model" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 4, 0, null);
    defer reg.deinit();
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "deepseek_v41";
    const chat = try reg.registerStub("chat", "/m/chat", 64);
    const other = try reg.registerStub("other", "/m/other", 64);
    const music = try reg.registerStub("music", "/m/music", 64);
    defer chat.config = null;
    defer music.media_plugin = null;
    chat.config = &cfg;
    chat.prefix_cache = try testHotCache();
    for ([_]*LoadedModel{ chat, other, music }) |e| e.state = .ready;
    other.last_used_ns = 1; // the oldest: any-model LRU would take it
    music.last_used_ns = 2;
    music.media_plugin = @ptrFromInt(0x1000);
    const hc = chat.prefix_cache.?;
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = reg.io;
    sch.allocator = testing.allocator;
    sch.current_model = null;
    sch.hot_prefix_cache = hc;
    sch.valkey_tier = null;
    sch.prefix_cache_mem_resolver = budget200Mb;
    sch.prefix_cache_mem_bytes = 0;
    sch.metrics = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.reclaimable_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.resident_live_kv_bytes = .init(0);
    sch.queue_mu = .init;
    sch.decoding = .empty;
    emptyQueues(&sch);

    try testing.expect(squeezedCacheVictim(&sch, hc) == null);
    // A cut under a quarter is the free-memory reading's noise.
    hc.max_kv_bytes = 210 << 20;
    reviseHotCacheBudgets(&sch, false);
    try testing.expect(squeezedCacheVictim(&sch, hc) == null);
    hc.max_kv_bytes = 600 << 20;
    reviseHotCacheBudgets(&sch, false);
    music.refcount.store(1, .release);
    try testing.expect(squeezedCacheVictim(&sch, hc) == null);
    music.refcount.store(0, .release);
    try testing.expectEqual(music, squeezedCacheVictim(&sch, hc).?);
    try testing.expectEqual(@as(@TypeOf(music.state), .evicting), music.state);
    // One unload per squeeze.
    music.state = .ready;
    try testing.expect(squeezedCacheVictim(&sch, hc) == null);
    // A small rise does not end a squeeze; one back near the old budget does.
    hc.max_kv_bytes = 600 << 20;
    reviseHotCacheBudgets(&sch, false);
    hc.max_kv_bytes = 190 << 20;
    reviseHotCacheBudgets(&sch, true);
    try testing.expectEqual(@as(u64, 600 << 20), hc.squeezed_from);
    hc.squeezed_from = 240 << 20;
    hc.max_kv_bytes = 100 << 20;
    reviseHotCacheBudgets(&sch, true);
    try testing.expect(squeezedCacheVictim(&sch, hc) == null);
}

test "module live residency is counted once per model and cannot be credited as evictable cache" {
    const abi = @import("../../../abi/plugin.zig");
    const Fake = struct {
        fn bytes(_: *anyopaque) callconv(.c) u64 {
            return 64;
        }
        const table: abi.ModelTable = .{
            .name = .of("live_residency_fixture"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &.{ .state_bytes = &bytes },
            .weights = &.{},
        };
    };
    const reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 4, 0, null);
    defer reg.deinit();
    var token: u8 = 0;
    var bound: plugin_driver.Bound = .{ .table = &Fake.table, .model = &token };
    var xfm: @import("../transformer.zig").Transformer = undefined;
    xfm.plugin = &bound;
    const m = try reg.registerStub("m", "/m", 1);
    m.state = .ready;
    m.transformer = &xfm;
    defer m.transformer = null;
    var sch: Scheduler = undefined;
    sch.registry = reg;
    sch.io = reg.io;
    sch.allocator = testing.allocator;
    sch.metrics = null;
    sch.hot_prefix_cache = null;
    sch.valkey_tier = null;
    sch.hot_cache_digests = &.{};
    sch.digest_mu = .init;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.pending = .empty;
    sch.cleanup_queue = .empty;
    sch.offloaded = .empty;
    sch.resident_hot_cache_bytes = .init(0);
    sch.reclaimable_hot_cache_bytes = .init(0);
    sch.resident_live_kv_bytes = .init(0);
    publishHotCacheResidency(&sch);
    try testing.expectEqual(@as(u64, 0), sch.resident_hot_cache_bytes.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sch.reclaimable_hot_cache_bytes.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sch.resident_live_kv_bytes.load(.monotonic));
    for (0..2) |_| {
        const module_bytes = moduleStateBytes(&sch);
        sch.queue_mu.lockUncancelable(sch.io);
        scheduler_mod.step.publishLiveKvResidency(&sch, null, module_bytes);
        sch.queue_mu.unlock(sch.io);
        try testing.expectEqual(@as(u64, 64), sch.resident_live_kv_bytes.load(.monotonic));
    }
    try testing.expectEqual(@as(u64, 0), sch.resident_hot_cache_bytes.load(.monotonic));
}

fn writePressureTestFile(path: [*:0]const u8, text: []const u8) !void {
    const fd = crt.openWrite(path, true);
    try testing.expect(fd >= 0);
    try testing.expectEqual(@as(isize, @intCast(text.len)), crt.write(fd, text));
    crt.close(fd);
}

fn readPressureTestFile(path: [*:0]const u8, buf: []u8) []const u8 {
    const fd = crt.openRead(path);
    if (fd < 0) return "";
    defer crt.close(fd);
    const n = crt.read(fd, buf);
    return if (n > 0) buf[0..@intCast(n)] else "";
}

fn initPressureTestScheduler(sch: *Scheduler, reg: *ModelRegistry) void {
    sch.registry = reg;
    sch.io = reg.io;
    sch.allocator = testing.allocator;
    sch.current_model = null;
    sch.hot_prefix_cache = null;
    sch.valkey_tier = null;
    sch.prefix_cache_mem_resolver = budget200Mb;
    sch.prefix_cache_mem_bytes = 0;
    sch.prefix_cache_capacity = 32;
    sch.memory_pressure = memoryPressureGauge();
    sch.cache_settings_ms = 0;
    sch.metrics = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.reclaimable_hot_cache_bytes = std.atomic.Value(u64).init(0);
    sch.resident_live_kv_bytes = .init(0);
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.kv_quant_config = .dense;
    sch.gen_reserve_bytes = 0;
    sch.promise_ledger = .{};
    sch.boundary_outer = null;
}

const PressureTestFixture = struct {
    kill_ov: env.Override(.MLX_SERVE_PREFIX_CACHE_PRESSURE),
    press_ov: env.Override(.MLX_SERVE_PRESSURE_OVERRIDE),
    tmp: testing.TmpDir,
    press_buf: [600]u8 = undefined,
    log_path_buf: [600]u8 = undefined,
    press_path: [:0]const u8 = "",
    log_path: [:0]const u8 = "",
    prev_level: log.Level = .info,
    prev_stderr: bool = true,
    reg: *ModelRegistry = undefined,
    cfg: model_mod.ModelConfig = .{},
    model: *LoadedModel = undefined,
    hc: *prefix_cache_mod.HotPrefixCache = undefined,
    sch: Scheduler = undefined,

    fn init(self: *PressureTestFixture, kill_val: ?[*:0]const u8) !void {
        self.kill_ov = env.override(.MLX_SERVE_PREFIX_CACHE_PRESSURE, kill_val);
        errdefer self.kill_ov.restore();
        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();

        var base_buf: [512]u8 = undefined;
        const base = base_buf[0..try self.tmp.dir.realPath(testing.io, &base_buf)];
        self.press_path = try std.fmt.bufPrintSentinel(&self.press_buf, "{s}/pressure.level", .{base}, 0);
        self.log_path = try std.fmt.bufPrintSentinel(&self.log_path_buf, "{s}/server.log", .{base}, 0);
        self.press_ov = env.override(.MLX_SERVE_PRESSURE_OVERRIDE, self.press_path.ptr);
        errdefer self.press_ov.restore();

        const sinks = log.sinks_shared.get();
        self.prev_level = sinks.current_level;
        self.prev_stderr = sinks.stderr_enabled;
        sinks.current_level = .info;
        sinks.stderr_enabled = false;
        errdefer {
            log.closeFile();
            sinks.current_level = self.prev_level;
            sinks.stderr_enabled = self.prev_stderr;
        }
        try log.openFile(self.log_path, 0);

        self.reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 4, 0, null);
        errdefer self.reg.deinit();
        self.cfg = .{ .model_type = "qwen3_5" };
        self.model = try self.reg.registerStub("m", "/m/m", 64);
        self.model.config = &self.cfg;
        self.model.state = .ready;
        self.model.prefix_cache = try testHotCache();
        self.hc = self.model.prefix_cache.?;
        initPressureTestScheduler(&self.sch, self.reg);
    }

    fn deinit(self: *PressureTestFixture) void {
        self.model.config = null;
        self.reg.deinit();
        const sinks = log.sinks_shared.get();
        log.closeFile();
        sinks.current_level = self.prev_level;
        sinks.stderr_enabled = self.prev_stderr;
        self.press_ov.restore();
        self.tmp.cleanup();
        self.kill_ov.restore();
    }

    fn setLevel(self: *const PressureTestFixture, text: []const u8) !void {
        try writePressureTestFile(self.press_path.ptr, text);
    }

    fn readLog(self: *const PressureTestFixture, buf: []u8) []const u8 {
        return readPressureTestFile(self.log_path.ptr, buf);
    }
};

test "prefix cache pressure: normal does nothing, warning and critical step the budget and log" {
    var fx: PressureTestFixture = undefined;
    try fx.init(null);
    defer fx.deinit();
    try testing.expect(fx.sch.memory_pressure.enabled);

    var log_buf: [4096]u8 = undefined;
    fx.hc.max_kv_bytes = 600 << 20;

    try fx.setLevel("normal\n");
    for ([_]i64{ 0, 1_000, 6_000, 40_000 }) |t_ms| {
        try testing.expectEqual(@as(?u32, 5000), followMemoryPressureAt(&fx.sch, t_ms));
        try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);
    }
    try testing.expectEqualStrings("", fx.readLog(&log_buf));

    try fx.setLevel("warning\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 41_000));
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 45_000));
    try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);
    try testing.expectEqualStrings("", fx.readLog(&log_buf));

    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 46_000));
    try testing.expectEqual(@as(u64, 200 << 20), fx.hc.max_kv_bytes);
    const warn_log = fx.readLog(&log_buf);
    try testing.expect(std.mem.indexOf(u8, warn_log, "[hot-cache] memory pressure worse: warning, re-clamping the budgets\n") != null);
    try testing.expect(std.mem.indexOf(u8, warn_log, "[hot-cache] budget revised 600 -> 200 MB\n") != null);

    fx.hc.max_kv_bytes = 500 << 20;
    try fx.setLevel("critical\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 47_000));
    try testing.expectEqual(@as(u64, 500 << 20), fx.hc.max_kv_bytes);
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 48_000));
    try testing.expectEqual(@as(u64, 200 << 20), fx.hc.max_kv_bytes);
    const crit_log = fx.readLog(&log_buf);
    try testing.expect(std.mem.indexOf(u8, crit_log, "[hot-cache] memory pressure worse: critical, re-clamping the budgets\n") != null);
    try testing.expect(std.mem.indexOf(u8, crit_log, "[hot-cache] budget revised 500 -> 200 MB\n") != null);
}

test "prefix cache pressure: normal -> warning -> critical fires on second critical reading and eased is grow-only" {
    var fx: PressureTestFixture = undefined;
    try fx.init(null);
    defer fx.deinit();

    fx.hc.max_kv_bytes = 600 << 20;
    try fx.setLevel("normal\n");
    try testing.expectEqual(@as(?u32, 5000), followMemoryPressureAt(&fx.sch, 0));

    // One warning reading, then two critical readings: escalates to critical on the 2nd critical reading.
    try fx.setLevel("warning\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 1_000));
    try fx.setLevel("critical\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 2_000));
    try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 3_000));
    try testing.expectEqual(@as(u2, 2), fx.sch.memory_pressure.level);
    try testing.expectEqual(@as(u64, 200 << 20), fx.hc.max_kv_bytes);

    // Easing back to normal requires 30 s and is grow-only (raises 100 -> 200 MB, never shrinks 600 -> 200 MB).
    fx.hc.max_kv_bytes = 100 << 20;
    try fx.setLevel("normal\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 4_000));
    // Transient unreadable file (kernel == 0) does not reset easing or fake normal.
    try fx.setLevel("bogus\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 10_000));
    try fx.setLevel("normal\n");
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 33_000));
    try testing.expectEqual(@as(u64, 100 << 20), fx.hc.max_kv_bytes);
    try testing.expectEqual(@as(?u32, 5000), followMemoryPressureAt(&fx.sch, 34_000));
    try testing.expectEqual(@as(u2, 0), fx.sch.memory_pressure.level);
    try testing.expectEqual(@as(u64, 200 << 20), fx.hc.max_kv_bytes);

    // Easing from warning -> normal must never shrink a budget already above the resolved value.
    fx.sch.memory_pressure.level = 1;
    fx.hc.max_kv_bytes = 600 << 20;
    try testing.expectEqual(@as(?u32, 1000), followMemoryPressureAt(&fx.sch, 35_000));
    try testing.expectEqual(@as(?u32, 5000), followMemoryPressureAt(&fx.sch, 65_000));
    try testing.expectEqual(@as(u2, 0), fx.sch.memory_pressure.level);
    try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);
}

test "prefix cache pressure: disabling the gauge skips every pressure level" {
    var fx: PressureTestFixture = undefined;
    try fx.init("0");
    defer fx.deinit();
    try testing.expect(!fx.sch.memory_pressure.enabled);

    fx.hc.max_kv_bytes = 600 << 20;
    var now_ms: i64 = 0;
    for ([_][]const u8{ "normal\n", "warning\n", "critical\n" }) |level_text| {
        try fx.setLevel(level_text);
        for (0..10) |_| {
            try testing.expectEqual(@as(?u32, null), followMemoryPressureAt(&fx.sch, now_ms));
            try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);
            now_ms += 1_000;
        }
    }
    try testing.expectEqual(@as(?u32, null), followMemoryPressure(&fx.sch));
    try testing.expectEqual(@as(u64, 600 << 20), fx.hc.max_kv_bytes);

    var log_buf: [4096]u8 = undefined;
    try testing.expectEqualStrings("", fx.readLog(&log_buf));
}

test "old prompts of all models make room by age: as few as it takes, none in vain, none a live request still shares" {
    const MIB = TwoModels.MIB;
    for ([_]struct { missing: u64, shared: bool = false, one_start: bool = false, a: []const u32, b: []const u32 }{
        .{ .missing = 1, .a = &.{3000}, .b = &.{ 2000, 4000 } },
        .{ .missing = 40, .a = &.{3000}, .b = &.{4000} },
        .{ .missing = 40, .shared = true, .a = &.{3000}, .b = &.{} },
        .{ .missing = 96, .a = &.{3000}, .b = &.{} },
        .{ .missing = 96, .one_start = true, .a = &.{3000}, .b = &.{} }, // chats with one system prompt: each has its own rows
        .{ .missing = 97, .a = &.{ 1000, 3000 }, .b = &.{ 2000, 4000 } },
    }) |c| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        for ([_]u32{ 1000, 2000, 3000, 4000 }, 0..) |first, i| try t.save(i % 2, first, 32, 60_000 - 10 * first);
        if (c.shared) try t.share(1);
        if (c.one_start) for (t.model) |m| @memcpy(m.prefix_cache.?.entries.items[0].tokens[0..300], m.prefix_cache.?.entries.items[1].tokens[0..300]);
        try t.sch.pending.append(testing.allocator, try t.request(1, &.{ 2000, 2001, 1 })); // a template's first tokens hold nothing
        try t.sch.decoding.append(testing.allocator, try t.request(0, &.{1})); // answers model 0's younger prompt
        t.sch.decoding.items[0].restored_entry = t.model[0].prefix_cache.?.entries.items[1].id;
        publishHotCacheResidency(&t.sch);
        try testing.expectEqual(32 * MIB, t.model[0].cache_leaves.load(.monotonic));
        // A prompt that needs the shared one too is let in and waits for its reader.
        try testing.expectEqual(4 * 32 * MIB, hotCacheRoomFor(&t.sch, &t.cfg[0], &.{1}).reclaimable);
        const back = yieldCaches(&t.sch, c.missing * MIB, null);
        try testing.expectEqual((4 - c.a.len - c.b.len - @intFromBool(c.shared)) * 32, TwoModels.inMib(back));
        try t.expectHeld(0, c.a);
        try t.expectHeld(1, c.b);
    }
}

test "what a waiting request would restore stays for a load, and leaves last of all for any model's prompt" {
    for ([_]struct { asks: ?usize, behind: usize = 0, takes: u64 = 1, left: []const u32 = &.{1000} }{
        .{ .asks = null, .takes = 2 }, // takes all it can get
        .{ .asks = null, .behind = 8, .takes = 3, .left = &.{} }, // only the next in line are looked at
        .{ .asks = 1 },
        .{ .asks = 1, .takes = 3, .left = &.{} },
        .{ .asks = 0, .takes = 3, .left = &.{} },
    }) |c| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        try t.save(0, 1000, 32, 20_000);
        try t.save(0, 2000, 32, 10_000);
        try t.save(1, 3000, 32, 5_000);
        const asks = if (c.asks) |m| try t.request(m, &.{1}) else null; // it came first
        defer if (asks) |s| s.deinit();
        for (0..c.behind) |_| try t.sch.pending.append(testing.allocator, try t.request(0, &.{1}));
        try t.sch.pending.append(testing.allocator, try t.request(0, &TwoModels.prompt(600, 1000)));
        try testing.expectEqual(c.takes * 32, TwoModels.inMib(yieldCaches(&t.sch, (c.takes * 32 - 12) * TwoModels.MIB, asks)));
        try t.expectHeld(0, c.left);
        try t.expectHeld(1, if (c.takes == 1) &.{3000} else &.{});
    }
}

test "a plan over prompts that share buffers with each other and with requests never counts more than comes back" {
    const transformer = @import("../transformer.zig");
    var prng = std.Random.DefaultPrng.init(0);
    const rng = prng.random();
    for (0..500) |_| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        const hc = t.model[0].prefix_cache.?;
        const n = rng.intRangeAtMost(u32, 2, 4);
        for ([_]u32{ 300, 40 }, 0..) |start, family| { // the second start is too short to restore rows from
            var shared: [3]mlx.mlx_array = @splat(.{}); // keys, values, a checkpoint's state
            defer for (shared) |x| {
                _ = mlx.mlx_array_free(x);
            };
            for (&shared) |*x| try TwoModels.ones(x, &.{ 1, 1, 512, 2048 * rng.intRangeAtMost(c_int, 1, 6) }, .uint8);
            for (0..n) |i| if (i % 2 == family) {
                try t.save(0, @intCast(1000 * (i + 1)), rng.intRangeAtMost(u64, 1, 4) * 2, rng.intRangeAtMost(i64, 1, 50) * 1000);
                const e = &hc.entries.items[hc.entries.items.len - 1];
                @memcpy(e.tokens[0..start], TwoModels.prompt(300, 100_000 * start)[0..start]);
                hc.current_kv_bytes -= e.kv_bytes;
                defer hc.current_kv_bytes += e.kv_bytes;
                const kv = &e.snapshot.entries[0];
                if (family == 0 and (i > 0 or rng.boolean())) for ([_]*mlx.mlx_array{ &kv.prefix_keys, &kv.prefix_values }, shared[0..2]) |to, from| {
                    kv.prefix_len = start;
                    try mlx.check(mlx.mlx_array_set(to, from));
                    e.kv_bytes += mlx.mlx_array_size(from) * mlx.mlx_array_itemsize(from);
                };
                if (i == 0 and rng.boolean()) for (shared[0..2], [_]mlx.mlx_array{ kv.keys, kv.values }) |*to, from| { // the next reads on its rows
                    try mlx.check(mlx.mlx_array_set(to, from));
                };
                if (rng.boolean()) {
                    var layers = [_]transformer.SSMCacheEntrySnapshot{.{ .conv_state = .{}, .ssm_state = shared[2], .initialized = true }};
                    e.ssm_checkpoints = try testing.allocator.alloc(transformer.SSMCheckpoint, 1);
                    e.ssm_checkpoints.?[0] = try transformer.shareSsmCheckpoint(testing.allocator, &.{ .pos = start - 10, .layers = &layers });
                    e.kv_bytes += mlx.mlx_array_size(shared[2]);
                }
            };
        }
        if (rng.boolean()) { // a request goes on from one, which it shares, takes over or has outlived, or has saved it
            const i = rng.uintLessThan(usize, n);
            const e = &hc.entries.items[i];
            const s = try t.request(0, e.tokens);
            const on = rng.uintLessThan(usize, 3); // the last list nobody reads: over, until its connection thread lets go
            try ([_]*std.ArrayList(*Slot){ &t.sch.decoding, &t.sch.cleanup_queue, &t.sch.offloaded })[on].append(testing.allocator, s);
            try s.cache.restore(&e.snapshot);
            s.cache.split_prefix_enabled = e.snapshot.entries[0].prefix_len > 0;
            if (on == 0) s.restored_entry = e.id else e.saved_by = @intFromPtr(s);
            const how = rng.uintLessThan(u8, 3);
            if (how == 1) e.checked_out_by = @intFromPtr(s);
            hc.donateCheckout(@intFromPtr(s));
            if (how == 2) hc.evictAt(i, "test: outlived");
        }
        if (rng.boolean()) // another waits for one, which then stays for a load
            try t.sch.pending.append(testing.allocator, try t.request(0, hc.entries.items[rng.uintLessThan(usize, n - 1)].tokens));
        publishHotCacheResidency(&t.sch);
        const plan = t.model[0].cache_leaves.load(.monotonic);
        try testing.expect(yieldCaches(&t.sch, plan, null) >= plan);
    }
}

test "prefix_cache_mem: a loaded model follows the settings file, and a file that never names it is left alone" {
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const GB: u64 = 1 << 30;
    var fx: PressureTestFixture = undefined;
    try fx.init("0");
    defer fx.deinit();
    fx.cfg = @import("../admission/bills_test.zig").longCtxTestConfig();
    fx.sch.current_model = fx.model;
    fx.sch.prefix_cache_mem_resolver = hot_cache_plan.prefixCacheMemForLoad;
    fx.sch.prefix_cache_mem_bytes = 2 * GB;
    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    memory_ceiling.overrides().* = .{ .static_ceiling = 400 * GB, .device_working_set = 400 * GB, .wired_limit_mb = 0, .mlx = .{ .active = 0, .pool = 0 }, .machine_free = .{ .idle = 80 * GB, .request = 80 * GB } };
    const orig_ctx = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = orig_ctx;
    http_server.serverState().server_config.max_context_size = 8192;
    defer hot_cache_plan.clearResolvedPrefixCacheMem();

    var dir_buf: [512]u8 = undefined;
    const path = try std.fs.path.join(testing.allocator, &.{ dir_buf[0..try fx.tmp.dir.realPath(testing.io, &dir_buf)], "model-settings.json" });
    defer testing.allocator.free(path);
    var settings: @import("../../../host/registry/model_settings.zig").Cache = .{ .path = path, .alloc = testing.allocator, .recheck_ms = 0 };
    defer settings.deinit();
    fx.reg.pin_settings = &settings;
    const Follow = struct {
        fx: *PressureTestFixture,
        now_ms: i64 = 0,
        fn edit(self: *@This(), body: ?[]const u8, wake_ms: ?u32) !u64 {
            if (body) |b| try self.fx.tmp.dir.writeFile(testing.io, .{ .sub_path = "model-settings.json", .data = b });
            self.now_ms += 1_000;
            try testing.expectEqual(wake_ms, followCacheSettingsAt(&self.fx.sch, self.now_ms));
            return self.fx.hc.max_kv_bytes;
        }
    };
    var follow: Follow = .{ .fx = &fx };

    // No request has seen the key: this thread opens no file, and the idle loop parks as before.
    fx.hc.max_kv_bytes = GB;
    try testing.expectEqual(GB, try follow.edit("{\"/m/m\": {\"ctx_size\": 8192}}", null));
    settings.refreshNow(testing.io);
    try testing.expectEqual(GB, try follow.edit("{\"/m/m\": {\"prefix_cache_mem\": \"24GB\"}}", null));
    try testing.expectEqual(1, settings.parses);

    settings.refreshNow(testing.io);
    try testing.expectEqual(24 * GB, try follow.edit(null, 5_000));
    try testing.expectEqual(hot_cache_plan.ENTRIES_BESIDE_A_SIZE, fx.hc.max_entries);
    try testing.expectEqual(8 * GB, try follow.edit("{\"/m/m\": {\"prefix_cache_mem\": \"8GB\"}}", 5_000));
    try testing.expectEqual(8 * GB, hot_cache_plan.resolvedPrefixCacheMem());
    // Lowered by hand, not by a shortage: no idle media model is unloaded for it.
    try testing.expectEqual(0, fx.hc.squeezed_from);

    var log_buf: [4096]u8 = undefined;
    try testing.expectEqual(8 * GB, try follow.edit("{\"/m/m\": {\"prefix_cache_mem\": \"8 gigs\"}}", 5_000));
    try testing.expect(std.mem.indexOf(u8, fx.readLog(&log_buf), "/m/m: prefix_cache_mem not applied (InvalidSize)") != null);
    for (0..2) |_| try testing.expectEqual(8 * GB, try follow.edit(null, 5_000));
    try testing.expectEqual(1, std.mem.count(u8, fx.readLog(&log_buf), "not applied"));

    // Another model's edit leaves the budget the admission guard reads at the current model's.
    fx.sch.current_model = null;
    try testing.expectEqual(16 * GB, try follow.edit("{\"/m/m\": {\"prefix_cache_mem\": \"16GB\"}}", 5_000));
    try testing.expectEqual(8 * GB, hot_cache_plan.resolvedPrefixCacheMem());

    // The key taken back: the launch flag's ask again. A squeeze from before the edit still waits for its media model.
    fx.hc.squeezed_from = 300 * GB;
    try testing.expectEqual(2 * GB, try follow.edit("{\"/m/m\": {}}", 5_000));
    try testing.expectEqual(300 * GB, fx.hc.squeezed_from);
    try testing.expectEqual(32, fx.hc.max_entries);
}

test "the session list has the cached prompts used last, whatever their model and place, and names how many there are" {
    var t: TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    const held = metrics_mod.MAX_SESSIONS + 8;
    for (t.model) |m| m.prefix_cache.?.max_entries = held;
    for (0..held) |i| try t.save(i % 2, @intCast(1000 * (i + 1)), 1, @intCast(60_000 * (i * 7 % held)));
    var m = metrics_mod.Metrics.init();
    t.sch.metrics = &m;
    publishHotCacheResidency(&t.sch);
    try testing.expectEqual(held, t.sch.hot_cache_entries.load(.monotonic));
    try testing.expectEqual(metrics_mod.MAX_SESSIONS, t.sch.cached_session_count);
    const oldest_listed = crt.monotonicMs() - 60_000 * metrics_mod.MAX_SESSIONS;
    for (t.model) |model| for (model.prefix_cache.?.entries.items) |*e| {
        const listed = for (t.sch.cached_sessions[0..t.sch.cached_session_count]) |*s| {
            if (s.entry_id == e.id and std.mem.eql(u8, s.model(), model.id)) break true;
        } else false;
        try testing.expectEqual(e.touched_ms > oldest_listed, listed);
    };
}
