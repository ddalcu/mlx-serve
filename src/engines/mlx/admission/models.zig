//! Models and jobs on the reserve (`reserve.zig`, `reserve_live.zig`): the accounts a load, a teardown and a job run
//! in, the give-back's steps 1 (cached media) and 4 (idle models), which models are idle, who leases a model, the
//! connection thread's one question ("does this fit even alone?") and the reads the context sizer and the cache plan
//! take after a load. Inference thread unless a function says otherwise.

const std = @import("std");
const log = @import("../../../sdk/util/log.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const reserve_mod = @import("reserve.zig");
const accounts = @import("accounts.zig");
const reserve_live = @import("reserve_live.zig");
const registry_mod = @import("../../../host/registry/registry.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const LoadedModel = registry_mod.LoadedModel;

pub const Handle = accounts.Handle;
pub const Record = reserve_mod.Record;
pub const Terms = reserve_mod.Terms;

/// Streamed models whose load left one prompt's room standing at once.
pub const max_standing = 8;

/// What the reserve keeps for models and jobs beside `reserve_live.Bound`'s job records (`Bound.models`).
pub const State = struct {
    /// The waiting load's config: its grant reads the ceiling with that model's wired floor in it (LJ05).
    load_config: ?*const model_mod.ModelConfig = null,
    /// A Neural Engine build's int8 copies and KV, claimed before it runs on its own thread.
    ane: Record = .{ .kind = .load },
    /// The `--ane-prefill` int8 copies, claimed inside the load before the build.
    ane_prefill: Record = .{ .kind = .load },
    /// The room a streamed load leaves for one prompt: a standing claim of the model, which that prompt's slot takes
    /// over at its first check (A13). Keyed by the model account; `keep` none, so the weights never cover it.
    standing: [max_standing]Standing = @splat(.{}),
    /// The model a running media job leases: a give-back skips it, so a waiting prompt cannot free the job's pack.
    media_lease: Handle = .none,
};

pub const Standing = struct {
    model: Handle = .none,
    rec: Record = .{ .kind = .load },
};

fn bound(sch: *Scheduler) ?*reserve_live.Bound {
    return sch.reserve;
}

fn handleOf(bits: u64) Handle {
    return @bitCast(bits);
}

// ── the give-back hooks, wired at scheduler start ──

/// Steps 1 and 4 of the give-back order. The hot cache's steps 2 and 3 are its own (`hooks.evict_entries`,
/// `hooks.cancel_pending`); every hook shares the scheduler as its context.
pub fn install(sch: *Scheduler) void {
    const b = bound(sch) orelse return;
    b.hooks.ctx = sch;
    b.hooks.drop_media = &dropMediaHook;
    b.hooks.unload_idle = &unloadIdleHook;
    @import("../../../host/media_jobs/gen.zig").media_leased.get().f = &mediaLeasedNow;
}

fn mediaLeasedNow() bool {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return false;
    return mediaLeased(sch);
}

fn schOf(ctx: ?*anyopaque) *Scheduler {
    return @ptrCast(@alignCast(ctx.?));
}

/// Step 1: the vision encoders' cached embeddings, and every resident media pack no running job leases. Returns
/// whether it freed anything.
fn dropMediaHook(ctx: ?*anyopaque) bool {
    const sch = schOf(ctx);
    var freed = false;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |e| {
            const entry = e.*;
            if (entry.state != .ready) continue;
            const ve = entry.vision_encoder orelse continue;
            if (ve.emb_cache.bytes == 0) continue;
            log.info("[admission] give-back: dropping {d} MB of cached media embeddings ({s})\n", .{ ve.emb_cache.bytes >> 20, entry.id });
            ve.emb_cache.clear();
            freed = true;
        }
    }
    if (@import("../../../host/media_jobs/gen.zig").releaseMediaResidency() > 0) {
        log.info("[admission] give-back: released a resident media pack no job leases\n", .{});
        freed = true;
    }
    return freed;
}

/// Step 4: idle models with no lease, least recently used first, each through the one teardown, until the owner's
/// ask fits. Returns whether it fits.
fn unloadIdleHook(ctx: ?*anyopaque, probe: *reserve_live.Probe) bool {
    const sch = schOf(ctx);
    return unloadIdleWith(sch, probe, sch, unloadByAccount);
}

/// The selection of step 4 over any unloader (`unload` frees the model whose account is the handle and returns
/// whether it did): the reserve's least recently used model accounts, idle and leased by no one, one at a time, the
/// probe asked after each.
pub fn unloadIdleWith(sch: *Scheduler, probe: *reserve_live.Probe, uctx: anytype, comptime unload: fn (@TypeOf(uctx), Handle) bool) bool {
    var lru: [64]Handle = undefined;
    var n: usize = 0;
    {
        const b = bound(sch) orelse return false;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        const all = b.reserve.lruOf(.model, &lru);
        for (lru[0..all]) |h| {
            const f = b.reserve.factsOf(h) orelse continue;
            if (!f.idle or f.leases > 0) continue;
            lru[n] = h;
            n += 1;
        }
    }
    for (lru[0..n]) |h| {
        if (!unload(uctx, h)) continue;
        if (probe.fits()) return true;
    }
    return probe.fits();
}

/// The registry entry whose model account is `h`, made `.evicting` if it is still idle (ready, unreferenced, not a
/// running media model, not half of a Thunderbolt pair), then torn down.
fn unloadByAccount(sch: *Scheduler, h: Handle) bool {
    const entry = blk: {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |e| {
            const entry = e.*;
            const mine: Handle = handleOf(entry.account);
            if (mine.index != h.index or mine.gen != h.gen) continue;
            if (!idleOf(entry, @import("../cluster/distributed.zig").holds(entry.path))) return false;
            sch.registry.markEvictingLocked(entry);
            break :blk entry;
        }
        return false;
    };
    log.info("[admission] give-back: unloading idle model {s} ({d:.2} GB resident)\n", .{ entry.id, @as(f64, @floatFromInt(entry.bytes_resident)) / (1 << 30) });
    @import("../runtime/load_requests.zig").teardown(sch, entry);
    return true;
}

/// PURE: a model the reserve may unload: ready, no request holds it, no media job runs on it, not half of a pair.
pub fn idleOf(entry: *const LoadedModel, holds_pair: bool) bool {
    return entry.state == .ready and entry.refcount.load(.acquire) == 0 and !entry.gen_busy and !holds_pair;
}

/// Marks each loaded model's account idle or not, from the registry now. Every pass runs it before its reading, and so
/// does the connection thread's fresh question; the unload itself checks the registry again under its mutex.
pub fn refreshIdle(sch: *Scheduler) void {
    const b = bound(sch) orelse return;
    var marks: [64]struct { h: Handle, idle: bool } = undefined;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |e| {
            const entry = e.*;
            if (entry.account == 0 or n == marks.len) continue;
            marks[n] = .{ .h = handleOf(entry.account), .idle = idleOf(entry, @import("../cluster/distributed.zig").holds(entry.path)) };
            n += 1;
        }
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (marks[0..n]) |m| b.reserve.setIdle(m.h, m.idle);
}

// ── leases ──

/// A user starts running on `m` (a slot for its life, a media job while it runs): the model's teardown waits for it,
/// and the give-back skips it. Returns the leased account (none without a reserve). Caller holds `queue_mu`.
pub fn leaseLocked(sch: *Scheduler, m: *const LoadedModel) Handle {
    const b = bound(sch) orelse return .none;
    const h = handleOf(m.account);
    if (!b.reserve.lease(h)) return .none;
    b.reserve.touch(h);
    return h;
}

pub fn unleaseLocked(sch: *Scheduler, h: Handle) void {
    const b = bound(sch) orelse return;
    b.reserve.unlease(h);
}

pub fn unlease(sch: *Scheduler, h: Handle) void {
    if (h.isNone()) return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    unleaseLocked(sch, h);
}

pub fn leases(sch: *Scheduler, m: *const LoadedModel) u16 {
    const b = bound(sch) orelse return 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return b.reserve.leases(handleOf(m.account));
}

/// A media job leases its model's residency while it runs (OL2).
pub fn leaseMedia(sch: *Scheduler, m: *const LoadedModel) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.models.media_lease = leaseLocked(sch, m);
}

pub fn unleaseMedia(sch: *Scheduler) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    unleaseLocked(sch, b.models.media_lease);
    b.models.media_lease = .none;
}

/// Whether a running media job leases a pack: a give-back then leaves every media residency alone. Any thread.
pub fn mediaLeased(sch: *Scheduler) bool {
    const b = bound(sch) orelse return false;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return b.reserve.leases(b.models.media_lease) > 0;
}

// ── loads ──

/// PURE: the config whose ceiling stands for a pass: the lowest over the ready models and a waiting load, where only
/// a set in which every model is gated keeps a wired floor (null = none).
pub fn passCeilingConfig(gated: ?*const model_mod.ModelConfig, ungated: bool, n_ready: usize, waiting: ?*const model_mod.ModelConfig) ?*const model_mod.ModelConfig {
    const w_gated = if (waiting) |c| c.longCtxGated() else false;
    if (waiting != null and !w_gated) return null;
    if (n_ready == 0) return if (w_gated) waiting else null;
    if (ungated) return null;
    return gated orelse waiting;
}

/// The load whose claim waits reads the ceiling with its own wired floor at its grant (LJ05). Inference thread.
pub fn noteLoadConfig(sch: *Scheduler, config: ?*const model_mod.ModelConfig) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.models.load_config = config;
}

/// The waiting load's config, while its claim waits. Caller holds `queue_mu`.
pub fn waitingLoadConfigLocked(b: *const reserve_live.Bound) ?*const model_mod.ModelConfig {
    if (b.load.queue == .none and !b.load.token.live()) return null;
    return b.models.load_config;
}

/// A load failed before its weights were in (any early return of the load path): its grant, if it waited for one,
/// goes back with its terms, its record goes, and the model account it opened closes. Inference thread.
pub fn loadFailed(sch: *Scheduler, m: *LoadedModel) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.reserve.cancelGrant(&b.load);
    b.reserve.release(&b.load);
    b.load.keep = .none;
    b.models.load_config = null;
    takeStandingLocked(b, handleOf(m.account));
    _ = b.reserve.close(handleOf(m.account), .none);
    _ = b.reserve.close(handleOf(m.step_account), .none);
    m.account = 0;
    m.step_account = 0;
}

/// The load returned (ready, or failed and cleaned up): no grant may be left behind it (LJ04). A token still live
/// here is a grant nobody consumed or cancelled; it goes back, and the debug build fails.
pub fn loadEnded(sch: *Scheduler) bool {
    const b = bound(sch) orelse return false;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const dropped = b.load.token.live();
    if (dropped) {
        log.err("[admission] a load grant was dropped without being consumed or cancelled\n", .{});
        b.reserve.cancelGrant(&b.load);
        b.reserve.release(&b.load);
    }
    if (b.load.queue == .none) b.models.load_config = null;
    if (std.debug.runtime_safety and !@import("builtin").is_test) std.debug.assert(!dropped);
    return dropped;
}

/// Whether a load or a Neural Engine build waits in the reserve's queue. Caller holds `queue_mu`.
pub fn loadParkedLocked(sch: *const Scheduler) bool {
    const b = sch.reserve orelse return false;
    return b.load.queue != .none or b.models.ane.queue != .none;
}

/// The bytes a load of `exact` tensor bytes and `transient` own transient needs beside everything else: the one
/// figure RAM eviction, the registry gate and the reserve compare (C1, LJ06, LJ07). No margin on the tensor bytes.
pub fn loadFigure(exact: u64, transient: u64) u64 {
    return exact +| reserve_mod.withMargin(transient);
}

// ── foreign accounts: engines beside MLX, Neural Engine copies (LJ16-LJ20) ──

/// Opens a foreign account for a model served outside MLX (a GGUF engine, an outside engine plugin, the Neural
/// Engine): it stands in the model's account slot, so its teardown closes it. Inference thread.
pub fn openForeignModel(sch: *Scheduler, m: *LoadedModel) Handle {
    const b = bound(sch) orelse return .none;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    if (b.reserve.resolve(handleOf(m.account)) == null) m.account = @bitCast(b.reserve.open(.foreign) orelse Handle.none);
    return handleOf(m.account);
}

/// A foreign account's bytes, as its site reports them (an engine's resident bytes at load, the copies built).
pub fn foreignSet(sch: *Scheduler, h: Handle, bytes: u64) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const f = b.reserve.factsOf(h) orelse return;
    f.foreign = bytes;
}

/// A claim of exact bytes on a record of this file's (`State.ane`, `State.ane_prefill`), held by the foreign account
/// `keep` as its site records them. Waiting is not parking here: the claim leaves the queue and the caller declines.
fn claimOn(sch: *Scheduler, r: *Record, keep: Handle, bytes: u64, queue_ok: bool) reserve_live.Start {
    const b = bound(sch) orelse return .started;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        r.keep = keep;
    }
    const v = reserve_live.startOrWait(sch, r, .{ .exact = bytes }, .prompt, 0, .{});
    if (v == .waiting and !queue_ok) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        b.reserve.unqueue(r);
        b.reserve.release(r);
    }
    return v;
}

/// The claim ends: the copies are in their foreign account (or the build failed and they never were).
fn endClaimOn(sch: *Scheduler, r: *Record) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.reserve.cancelGrant(r);
    b.reserve.release(r);
    r.keep = .none;
}

var ane_prefill_sch: ?*Scheduler = null;
var ane_prefill_live_before: u64 = 0;

/// Before an `--ane-prefill` build: its copies' claim answers the build's own question (`ane_prefill.build_claim`).
pub fn anePrefillBegin(sch: *Scheduler, m: *LoadedModel) void {
    if (bound(sch) == null) return;
    ane_prefill_sch = sch;
    {
        const b = bound(sch).?;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        if (b.reserve.resolve(handleOf(m.foreign_account)) == null) m.foreign_account = @bitCast(b.reserve.open(.foreign) orelse Handle.none);
    }
    ane_prefill_live_before = @import("../../../sdk/ane/offload.zig").aneState().live_int8_bytes.load(.monotonic);
    ane_prefill_model = m;
    @import("../ane_prefill.zig").build_claim = &anePrefillClaim;
}

var ane_prefill_model: ?*LoadedModel = null;

fn anePrefillClaim(bill: u64) bool {
    const sch = ane_prefill_sch orelse return true;
    const m = ane_prefill_model orelse return true;
    return claimOn(sch, &bound(sch).?.models.ane_prefill, handleOf(m.foreign_account), bill, false) == .started;
}

/// After the build: the copies it published are the model's foreign bytes, and the claim ends.
pub fn anePrefillEnd(sch: *Scheduler, m: *LoadedModel) void {
    const b = bound(sch) orelse return;
    @import("../ane_prefill.zig").build_claim = null;
    ane_prefill_sch = null;
    ane_prefill_model = null;
    const now = @import("../../../sdk/ane/offload.zig").aneState().live_int8_bytes.load(.monotonic);
    foreignSet(sch, handleOf(m.foreign_account), now -| ane_prefill_live_before);
    endClaimOn(sch, &b.models.ane_prefill);
}

/// A Neural Engine model's copies and KV (`aneBytes`), claimed before its build runs on its own thread (LJ18).
/// `.waiting` parks the load request (`loadParkedLocked`) until the grant when `park`; otherwise it declines.
pub fn aneClaim(sch: *Scheduler, m: *LoadedModel, bytes: u64, park: bool) reserve_live.Start {
    if (bound(sch) == null) return .started;
    const h = openForeignModel(sch, m);
    return claimOn(sch, &bound(sch).?.models.ane, h, bytes, park);
}

/// The build ended: built, its copies are the model's foreign bytes; failed, the account closes. Any thread.
pub fn aneBuilt(sch: *Scheduler, m: *LoadedModel, bytes: ?u64) void {
    const b = bound(sch) orelse return;
    if (bytes) |n| foreignSet(sch, handleOf(m.account), n);
    endClaimOn(sch, &b.models.ane);
    if (bytes == null) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        _ = b.reserve.close(handleOf(m.account), .none);
        m.account = 0;
    }
}

// ── standing claims of streamed models (A13) ──

/// The room a streamed load leaves for one prompt stands as a claim of `model` after the load. Inference thread.
pub fn standRoom(sch: *Scheduler, model: Handle, bytes: u64) void {
    const b = bound(sch) orelse return;
    if (bytes == 0 or model.isNone()) return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (&b.models.standing) |*s| {
        if (b.reserve.resolve(s.model) != null and !(s.model.index == model.index and s.model.gen == model.gen)) continue;
        b.reserve.release(&s.rec);
        s.model = model;
        b.reserve.admit(&s.rec, .{ .exact = bytes }, .prompt);
        return;
    }
    log.warn("[admission] no room left for a standing claim: the streamed model's prompt room is not held\n", .{});
}

/// The first prompt of a streamed model takes its standing room over: its own claim stands in for it from its first
/// check. Caller holds `queue_mu`.
pub fn takeStandingLocked(b: *reserve_live.Bound, model: Handle) void {
    if (model.isNone()) return;
    for (&b.models.standing) |*s| {
        if (s.model.index != model.index or s.model.gen != model.gen) continue;
        b.reserve.release(&s.rec);
        s.model = .none;
    }
}

/// The model's standing claim goes with its accounts (its teardown, a failed load).
pub fn dropStanding(sch: *Scheduler, m: *const LoadedModel) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    takeStandingLocked(b, handleOf(m.account));
}

// ── the connection thread's question, and the reads after a load ──

/// Whether `terms` could fit even alone, by a reading taken now (A06, A30, LJ24): the connection thread asks this and
/// refuses on its answer; it never unloads. Null without a reserve. Any thread.
pub const AloneAnswer = struct { fits: bool, alone: u64, need: u64 };

pub fn fitsAloneFresh(sch: *Scheduler, terms: Terms) ?AloneAnswer {
    if (bound(sch) == null) return null;
    refreshIdle(sch);
    return fitsAloneNow(sch, terms);
}

/// `fitsAloneFresh` with the idle marks as they stand.
pub fn fitsAloneNow(sch: *Scheduler, terms: Terms) ?AloneAnswer {
    const b = bound(sch) orelse return null;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.read();
    return .{ .fits = b.reserve.fitsAlone(terms, .prompt), .alone = b.reserve.aloneRoom(), .need = terms.reserved(.prompt) };
}

/// `aloneRoom` read now, the new model's weights in their account (A22, LJ25): the context pin and the cache plan size
/// against it after a load. Null without a reserve. Any thread that does not hold `queue_mu`.
pub fn aloneRoomFresh(sch: *Scheduler) ?u64 {
    if (bound(sch) == null) return null;
    refreshIdle(sch);
    return reserve_live.aloneRoomFresh(sch);
}

/// `aloneRoomFresh` of the server's scheduler.
pub fn aloneRoomFreshNow() ?u64 {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return null;
    return aloneRoomFresh(sch);
}

/// The ceiling a sizer plans under: what is active plus the room a request has alone, read now; the live ceiling
/// before the reserve exists.
pub fn sizerCeiling(config: *const model_mod.ModelConfig, active_mem: u64) u64 {
    if (aloneRoomFreshNow()) |alone| return active_mem +| alone;
    return @import("../../../host/registry/memory_ceiling.zig").currentGpuMemoryCeiling(config, active_mem);
}

// ── jobs ──

/// A media job's claim (LJ10, D12): its own transient, the plugin's `bill_request`, else the load peak less what the
/// model account already holds: the resident weights are the model's, never the job's.
pub fn mediaClaim(bill_request: u64, load_peak: u64, model_held: u64) u64 {
    if (bill_request > 0) return bill_request;
    return load_peak -| model_held;
}

/// One media job's claim: its transient (`mediaClaim`) and the LoRA adapters it loads into its model (LJ12).
pub fn mediaJobClaim(bill_request: u64, load_peak: u64, model_held: u64, lora_bytes: u64) u64 {
    return mediaClaim(bill_request, if (bill_request > 0) 0 else load_peak, model_held) +| lora_bytes;
}

/// How many jobs of a merged batch run (LJ13): the first always asks; each further one joins only while the sum of
/// the claims taken fits now. Returns the count and their claim.
pub fn mergedTake(sch: *Scheduler, claims: []const u64) struct { n: usize, claim: u64 } {
    var n: usize = claims.len;
    var claim: u64 = 0;
    for (claims) |c| claim +|= c;
    while (n > 1 and !fitsNow(sch, claim)) {
        n -= 1;
        claim -|= claims[n];
    }
    return .{ .n = n, .claim = claim };
}

/// The bytes a model account holds now. Any thread that does not hold `queue_mu`.
pub fn modelHeld(sch: *Scheduler, m: *const LoadedModel) u64 {
    const b = bound(sch) orelse return 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return b.reserve.heldNow(handleOf(m.account));
}

/// Every model account's held bytes, read at once (for a caller about to take the registry's lock).
pub const HeldTable = struct {
    n: usize = 0,
    h: [64]Handle = undefined,
    bytes: [64]u64 = undefined,

    pub fn of(t: *const HeldTable, m: *const LoadedModel) u64 {
        const want = handleOf(m.account);
        for (t.h[0..t.n], t.bytes[0..t.n]) |h, b| if (h.index == want.index and h.gen == want.gen) return b;
        return 0;
    }
};

pub fn heldTable(sch: *Scheduler) HeldTable {
    var t: HeldTable = .{};
    const b = bound(sch) orelse return t;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.read();
    t.n = b.reserve.lruOf(.model, &t.h);
    for (t.h[0..t.n], t.bytes[0..t.n]) |h, *out| out.* = b.reserve.heldOf(h);
    return t;
}

/// Whether a new-work claim of `bytes` would start now, beside every record and the queues (no give-back): a merged
/// media batch takes a job only when its claim fits (LJ13). Inference thread.
pub fn fitsNow(sch: *Scheduler, bytes: u64) bool {
    const b = bound(sch) orelse return true;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return b.reserve.check(null, .{ .claim = bytes }, .prompt, .new_work).verdict == .start;
}

/// The room a running job has left inside its claim (LJ11): its claim less what its account holds. Null without a
/// reserve or a job. Inference thread.
pub fn jobHeadroom(sch: *Scheduler, kind: reserve_mod.Kind) ?u64 {
    const b = bound(sch) orelse return null;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const r = switch (kind) {
        .media => &b.media,
        .vision => &b.vision,
        .embed => &b.embed,
        else => return null,
    };
    if (!r.linked) return null;
    return r.terms.claim -| b.reserve.heldNow(r.work);
}

/// A cached vision piece's rows move from the job's account to the encoder cache's entry account (LJ14), opened at
/// its first store. Inference thread.
pub fn storeEncoderRows(sch: *Scheduler, ve: *@import("../vision_encoder.zig").VisionEncoder, rows: @import("../../../mlx/ffi.zig").mlx_array) void {
    const b = bound(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    if (b.reserve.resolve(handleOf(ve.cache_account)) == null) ve.cache_account = @bitCast(b.reserve.open(.entry) orelse Handle.none);
    _ = b.reserve.move(.store, &.{@import("recorder_mlx.zig").arr(rows)}, handleOf(ve.cache_account));
}

/// Closes an account the teardown found on a model's objects (the encoder cache's), after their buffers were freed.
pub fn closeAccount(sch: *Scheduler, bits: u64) void {
    const b = bound(sch) orelse return;
    if (bits == 0) return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.close(handleOf(bits), .none);
}

/// While a job of `kind` runs, the SDK's in-job sizer (`sdk/media/job.zig` `gpuHeadroom`) asks its account's
/// headroom. Inference thread.
pub fn jobHeadroomOn(sch: *Scheduler, kind: reserve_mod.Kind) void {
    if (bound(sch) == null) return;
    headroom_kind = kind;
    @import("../../../sdk/media/job.zig").job_headroom.get().f = &headroomNow;
    @import("../../../sdk/media/job.zig").job_claim.get().f = &jobClaimNow;
}

pub fn jobHeadroomOff() void {
    @import("../../../sdk/media/job.zig").job_headroom.get().f = null;
    @import("../../../sdk/media/job.zig").job_claim.get().f = null;
}

/// A claim of `bytes` more inside the running job of `headroom_kind`, beside the running records (a running job's
/// claim: no queue); it ends with the job. Inference thread.
fn jobClaimNow(bytes: u64) bool {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return true;
    const b = bound(sch) orelse return true;
    const r = switch (headroom_kind) {
        .media => &b.media,
        .vision => &b.vision,
        .embed => &b.embed,
        else => return true,
    };
    return reserve_live.claimExact(sch, r, bytes, .running) == .started;
}

var headroom_kind: reserve_mod.Kind = .media;

fn headroomNow() ?u64 {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return null;
    return jobHeadroom(sch, headroom_kind);
}

// ── tests ──

const testing = std.testing;
const gib: u64 = 1 << 30;

test "loads: passCeilingConfig keeps a wired floor only when every model in the pass, the waiting load too, is gated" {
    var gated: model_mod.ModelConfig = .{ .model_type = "qwen4_exp" };
    gated.legacy.caps.long_ctx = true;
    var plain: model_mod.ModelConfig = .{ .model_type = "llama" };
    try testing.expect(gated.longCtxGated());
    try testing.expectEqual(@as(?*const model_mod.ModelConfig, &gated), passCeilingConfig(null, false, 0, &gated));
    try testing.expectEqual(@as(?*const model_mod.ModelConfig, null), passCeilingConfig(null, false, 0, &plain));
    try testing.expectEqual(@as(?*const model_mod.ModelConfig, null), passCeilingConfig(&gated, true, 2, &gated));
    try testing.expectEqual(@as(?*const model_mod.ModelConfig, &gated), passCeilingConfig(&gated, false, 1, null));
    try testing.expectEqual(@as(?*const model_mod.ModelConfig, null), passCeilingConfig(&gated, false, 1, &plain));
}
