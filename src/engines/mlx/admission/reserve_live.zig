//! The engine's side of the reserve (`reserve.zig`): MLX's allocator as its recorder, its reading of the machine, the
//! accounts of slots, models and jobs, the scopes that tag a forward's buffers, the give-back order, and the steps the
//! inference thread runs through it (the one check of new work, a decode grow, the grants of a pass). The census lists
//! this file as the reserve's reader: no other engine code decides from live memory whether bytes fit.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const reserve_mod = @import("reserve.zig");
const accounts = @import("accounts.zig");
const recorder_mlx = @import("recorder_mlx.zig");
const price_mod = @import("price.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;

pub const Reserve = reserve_mod.Reserve;
pub const Record = reserve_mod.Record;
pub const Terms = reserve_mod.Terms;
pub const Handle = accounts.Handle;

/// The engine's give-back order (section 5), steps 1 to 4: each frees what it can and returns whether it freed any.
/// Step 2 (the hot cache's entries) is the reserve's own; the engine sets the others at start.
pub const GiveBackHooks = struct {
    ctx: ?*anyopaque = null,
    /// 1: drop cached media embeddings and a resident media pack no job leases.
    drop_media: ?*const fn (ctx: ?*anyopaque) bool = null,
    /// 2: evict hot-cache entries, least recently used first, until `probe` fits; `grow` may take entries under a
    /// restore hold.
    evict_entries: ?*const fn (ctx: ?*anyopaque, seq_tokens: u64, probe: *Probe, grow: bool) bool = null,
    /// 3: cancel pending SSD flushes (D6).
    cancel_pending: ?*const fn (ctx: ?*anyopaque, probe: *Probe) bool = null,
    /// 4: unload idle models with no lease, least recently used first (D7).
    unload_idle: ?*const fn (ctx: ?*anyopaque, probe: *Probe) bool = null,
};

/// A give-back's question: does the owner's ask fit now? Each step checks it after every unit it frees.
pub const Probe = struct {
    sch: *Scheduler,
    owner: ?*const Record,
    add: Terms,
    phase: reserve_mod.Phase,
    ask: reserve_mod.Ask,

    pub fn fits(p: *Probe) bool {
        p.sch.queue_mu.lockUncancelable(p.sch.io);
        defer p.sch.queue_mu.unlock(p.sch.io);
        return p.sch.reserve.?.reserve.fitsAgain(p.owner, p.add, p.phase, p.ask);
    }

    /// For the hot cache's `evictLruToAdmit`, which takes a context and a predicate.
    pub fn fitsCb(ctx: ?*anyopaque) bool {
        const p: *Probe = @ptrCast(@alignCast(ctx.?));
        return p.fits();
    }
};

/// The reserve bound to one scheduler, with the records of the jobs the inference thread runs one at a time, their
/// accounts, and the config whose ceiling stands for the pass. `Scheduler.reserve` points at it.
pub const Bound = struct {
    reserve: Reserve,
    /// The config whose ceiling is the lowest over the loaded models (null = no wired floor among them). A config
    /// lives as long as its registry entry, so the pointer outlives an unload (`releaseRetainedCpuState` frees it at a
    /// reload only, while the entry is `.loading`).
    ceiling_config: ?*const model_mod.ModelConfig = null,
    n_models: usize = 0,
    media: Record = .{ .kind = .media },
    vision: Record = .{ .kind = .vision },
    embed: Record = .{ .kind = .embed },
    load: Record = .{ .kind = .load },
    staging: Record = .{ .kind = .staging },
    hooks: GiveBackHooks = .{},
    /// A media batch whose claim waits: parked on the media record's entry, back at the head of `gen_queue` at its
    /// grant, so the main loop does not spin on it.
    parked_gen: [MAX_MERGED_WEIGHT]*GenRequest = undefined,
    n_parked_gen: usize = 0,
    /// The bytes a streamed bank claimed during the running load (`bankClaim`).
    bank_claimed: u64 = 0,
    /// Alarms already logged once (an overrun, a leftover at a synchronize point, a reconciliation gap).
    overruns_logged: u64 = 0,
    /// The records of models and jobs beyond the ones above (`models.zig`).
    models: @import("models.zig").State = .{},

    fn job(b: *Bound, kind: reserve_mod.Kind) *Record {
        return switch (kind) {
            .media => &b.media,
            .vision => &b.vision,
            .embed => &b.embed,
            .load => &b.load,
            .staging, .commit, .slot => &b.staging,
        };
    }
};

const GenRequest = @import("../../../host/gpu_thread/requests.zig").GenRequest;
const MAX_MERGED_WEIGHT = @import("../../../host/gpu_thread/requests.zig").MAX_MERGED_WEIGHT;

pub fn create(sch: *Scheduler) !*Bound {
    // The profile switch leaves every account at 0: the reserve then decides on claims alone, which is not the
    // invariant. Say so on every start, at error level.
    if (@import("../../../mlx/accounts.zig").off())
        log.err("[admission] MLX_SERVE_ACCOUNTS_OFF=1: the allocator records no account; memory decisions use claims only. A profile switch: never serve with it\n", .{});
    const b = try sch.allocator.create(Bound);
    b.* = .{ .reserve = .init(.{ .ctx = sch, .read = read, .recorder = recorder_mlx.recorder() }) };
    return b;
}

pub fn destroy(sch: *Scheduler) void {
    const b = sch.reserve orelse return;
    sch.allocator.destroy(b);
    sch.reserve = null;
}

/// The scheduler's reserve, or null on a test scheduler built without one (nothing is then checked).
pub fn of(sch: *Scheduler) ?*Reserve {
    const b = sch.reserve orelse return null;
    return &b.reserve;
}

fn boundOf(ctx: ?*anyopaque) *Bound {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    return sch.reserve.?;
}

/// The machine, given every account's bytes: the ceiling adds them back to free RAM, so staged host bytes in foreign
/// accounts count once (A04).
fn read(ctx: ?*anyopaque, recorded: u64) reserve_mod.Live {
    const b = boundOf(ctx);
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    const m = memory_ceiling.recordedMachine(b.ceiling_config, recorded);
    return .{
        .ceiling = m.ceiling,
        .pool_room = m.pool_room,
        .active = active,
    };
}

/// Inference thread, `queue_mu` not held: the ceiling config of the pass (D12) from the registry. No hot-cache pointer
/// is kept: the reserve's reading touches only accounts (OL1).
pub fn beginPass(sch: *Scheduler) void {
    const b = sch.reserve orelse return;
    @import("models.zig").refreshIdle(sch);
    var gated: ?*const model_mod.ModelConfig = null;
    var ungated = false;
    var n: usize = 0;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            n += 1;
            if (entry.config) |cfg| {
                if (cfg.longCtxGated()) gated = cfg else ungated = true;
            } else ungated = true;
        }
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.n_models = n;
    // A waiting load's grant reads the ceiling with its own wired floor in it (LJ05).
    b.ceiling_config = @import("models.zig").passCeilingConfig(gated, ungated, n, @import("models.zig").waitingLoadConfigLocked(b));
    alarmsLocked(b);
}

fn alarmsLocked(b: *Bound) void {
    const rs = &b.reserve;
    if (rs.overruns > b.overruns_logged) {
        log.warn("[admission] overrun: an account holds {d} MB more than its claim ({d} so far); the reserve counts the held bytes\n", .{ rs.last_overrun >> 20, rs.overruns });
        b.overruns_logged = rs.overruns;
    }
}

// ── accounts of slots, models and jobs ──

/// The slot's keep and work accounts, opened at its first check; its decode class is priced against its model's step
/// account. Caller holds `queue_mu`.
fn openSlotLocked(b: *Bound, slot: *Slot) void {
    const rs = &b.reserve;
    if (rs.resolve(slot.rec.keep) == null) slot.rec.keep = rs.open(.keep) orelse .none;
    if (rs.resolve(slot.rec.work) == null) slot.rec.work = rs.open(.work) orelse .none;
    slot.rec.step = stepOfLocked(b, slot.model);
    // A streamed model's standing prompt room is this slot's to take over (A13).
    @import("models.zig").takeStandingLocked(b, @bitCast(slot.model.account));
}

/// A model's step account, opened at its first decode.
fn stepOfLocked(b: *Bound, m: *LoadedModel) Handle {
    const rs = &b.reserve;
    if (rs.resolve(@bitCast(m.step_account)) == null) m.step_account = @bitCast(rs.open(.step) orelse Handle.none);
    return @bitCast(m.step_account);
}

/// The slot's accounts close with it: what they still hold moves to unscoped, where it counts and raises the alarm.
/// The cleanup drain calls it after the slot's buffers are freed.
pub fn closeSlot(sch: *Scheduler, slot: *Slot) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.reserve.release(&slot.rec);
    _ = b.reserve.close(slot.rec.keep, .none);
    _ = b.reserve.close(slot.rec.work, .none);
    slot.rec.keep = .none;
    slot.rec.work = .none;
}

/// A released slot's accounts close after its buffers were freed (the cleanup drain): `rec` is the record as it was.
pub fn closeAccounts(sch: *Scheduler, rec: Record) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.close(rec.keep, .none);
    _ = b.reserve.close(rec.work, .none);
}

/// The model's account, opened when its load starts: the load runs in it, and its weights stay there.
pub fn openModel(sch: *Scheduler, m: *LoadedModel) Handle {
    const b = sch.reserve orelse return .none;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    if (b.reserve.resolve(@bitCast(m.account)) == null) m.account = @bitCast(b.reserve.open(.model) orelse Handle.none);
    return @bitCast(m.account);
}

/// The model's accounts close at its one teardown, after its leases drained.
pub fn closeModel(sch: *Scheduler, m: *LoadedModel) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.close(@bitCast(m.account), .none);
    _ = b.reserve.close(@bitCast(m.step_account), .none);
    m.account = 0;
    m.step_account = 0;
}

/// The calling thread runs in `h` until the scope leaves. No-op without a reserve.
pub fn scope(sch: *Scheduler, h: Handle) accounts.Scope {
    const rec = if (sch.reserve) |b| b.reserve.env.recorder else return accounts.Scope.enterId(null_recorder, 0);
    return accounts.Scope.enter(rec, h);
}

/// The slot's prefill and restore forwards run in its work account.
pub fn scopeWork(sch: *Scheduler, slot: *Slot) accounts.Scope {
    return scope(sch, slot.rec.work);
}

/// A model's batched decode, verify, drafter and MTP steps run in its step account.
pub fn scopeStep(sch: *Scheduler, m: *LoadedModel) accounts.Scope {
    const b = sch.reserve orelse return scope(sch, .none);
    sch.queue_mu.lockUncancelable(sch.io);
    const h = stepOfLocked(b, m);
    sch.queue_mu.unlock(sch.io);
    return scope(sch, h);
}

/// The inference thread's base account.
pub fn enterProcess(sch: *Scheduler) void {
    if (sch.reserve) |b| _ = b.reserve.env.recorder.scopeSet(accounts.process);
}

/// The adoption sweep: every buffer behind the slot's arrays moves to its keep account (`sweep.zig` walks them).
pub fn adopt(sch: *Scheduler, slot: *Slot, arrays: []const accounts.Recorder.Array) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = b.reserve.move(.adopt, arrays, slot.rec.keep);
}

/// A synchronize point: the work (or step) account must be empty. A leftover is a buffer the sweep missed: it moves to
/// unscoped, still counted, and the alarm is logged.
pub fn syncPoint(sch: *Scheduler, h: Handle, what: []const u8) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const left = b.reserve.checkEmpty(h);
    if (left > 0) log.warn("[admission] {s}: {d} KB left in a forward's account at a synchronize point (moved to unscoped)\n", .{ what, left >> 10 });
}

const null_recorder: accounts.Recorder = .{ .ctx = null, .vt = &null_vt };
const null_vt: accounts.Recorder.VTable = .{
    .scope_set = struct {
        fn f(_: ?*anyopaque, _: u32) u32 {
            return 0;
        }
    }.f,
    .scope_get = struct {
        fn f(_: ?*anyopaque) u32 {
            return 0;
        }
    }.f,
    .move_arrays = struct {
        fn f(_: ?*anyopaque, _: []const accounts.Recorder.Array, _: u32) u64 {
            return 0;
        }
    }.f,
    .close = struct {
        fn f(_: ?*anyopaque, _: u32, _: u32) u64 {
            return 0;
        }
    }.f,
    .snapshot = struct {
        fn f(_: ?*anyopaque, out: []accounts.Stat) void {
            @memset(out, .{});
        }
    }.f,
    .reset_peak = struct {
        fn f(_: ?*anyopaque, _: u32) void {}
    }.f,
    .sized_bytes = struct {
        fn f(_: ?*anyopaque, x: u64) u64 {
            return x;
        }
    }.f,
    .owner = struct {
        fn f(_: ?*anyopaque, _: accounts.Recorder.Array) ?u32 {
            return null;
        }
    }.f,
};

/// A slot's held bytes at its record's last decision (for logs, from any thread that holds the slot).
pub fn slotHeldLast(slot: *const Slot) u64 {
    return slot.rec.last_held;
}

/// A slot's held bytes: its keep and work accounts at the last decision.
pub fn slotHeld(sch: *Scheduler, slot: *const Slot) u64 {
    const b = sch.reserve orelse return 0;
    return b.reserve.heldOf(slot.rec.keep) +| b.reserve.heldOf(slot.rec.work);
}

// ── jobs and loads ──

/// A job's claim of `bytes` (a media, vision or embedding job, an SSD staging run): its estimated transient, new work
/// behind every grow (D15). The job runs in its own account, opened here.
pub fn startJob(sch: *Scheduler, kind: reserve_mod.Kind, bytes: u64) Start {
    const b = sch.reserve orelse return .started;
    const r = b.job(kind);
    sch.queue_mu.lockUncancelable(sch.io);
    if (b.reserve.resolve(r.work) == null) r.work = b.reserve.open(.job) orelse .none;
    sch.queue_mu.unlock(sch.io);
    return startOrWait(sch, r, .{ .claim = bytes }, .prompt, 0, .{});
}

/// The account a running job allocates in.
pub fn jobAccount(sch: *Scheduler, kind: reserve_mod.Kind) Handle {
    const b = sch.reserve orelse return .none;
    return b.job(kind).work;
}

/// A model load's claim: its resident tensor bytes (exact, from the tensor visitor and the heads) and its own load
/// transient (estimated), with no headroom added (C1). The load's model account holds what it loads, so its held bytes
/// cover the claim as the weights land. Waiting returns `error.LoadWaitsForMemory`: the load goes back to the head of
/// its queue, parked until its grant.
pub fn loadClaim(sch: *Scheduler, resident: u64, transient: u64, config: ?*const model_mod.ModelConfig, model: Handle) error{ LoadWaitsForMemory, InsufficientMemory }!void {
    if (@import("../scheduler.zig").skip_mem_preflight) return;
    const b = sch.reserve orelse return;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        // The claim reads the ceiling with the new model's wired floor in it (LJ05).
        const own_gated = if (config) |c| c.longCtxGated() else false;
        if (b.n_models == 0) {
            b.ceiling_config = if (own_gated) config else null;
        } else if (!own_gated) b.ceiling_config = null;
        b.models.load_config = config;
        b.load.keep = model;
    }
    switch (startOrWait(sch, &b.load, .{ .exact = resident, .claim = transient }, .prompt, 0, .{})) {
        .started => bankFillOn(sch),
        .waiting => {
            log.info("[admission] load waits: its {d} MB do not fit beside the other records\n", .{(resident + transient) >> 20});
            return error.LoadWaitsForMemory;
        },
        .refused => {
            log.err("[admission] load refused: its {d} MB do not fit in GPU memory even alone\n", .{(resident + transient) >> 20});
            return error.InsufficientMemory;
        },
    }
}

// ── a streamed bank's fill at a load ──

/// The scheduler whose load the bank-fill hooks answer for, while a load runs.
var bank_sch: ?*Scheduler = null;

/// The bytes a claim on the loading model can take now: the room less every owner's footprint and the claims queued
/// ahead, the load's own included. A bank sized from it never counts other work's claimed, unallocated bytes as free.
pub fn bankRoom(sch: *Scheduler) u64 {
    const b = sch.reserve orelse return std.math.maxInt(u64);
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const live = b.reserve.read();
    return live.room() -| b.reserve.need(&b.load, .{}, .prompt, .new_work);
}

/// The claim of the bytes a bank will fill, before it allocates: exact layout bytes on the load's record, whose model
/// account then holds them. False = they do not fit beside the other owners; the plugin sizes a smaller bank.
pub fn bankClaim(sch: *Scheduler, bytes: u64) bool {
    const b = sch.reserve orelse return true;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const c = b.reserve.check(&b.load, .{ .exact = bytes }, .prompt, .running);
    if (c.verdict != .start) return false;
    b.reserve.admit(&b.load, .{ .exact = bytes }, .prompt);
    b.bank_claimed +|= bytes;
    return true;
}

/// The bytes a streamed bank claimed during the running load, or null when no load runs.
pub fn bankClaimedNow() ?u64 {
    const sch = bank_sch orelse return null;
    return sch.reserve.?.bank_claimed;
}

fn bankRoomNow() u64 {
    return bankRoom(bank_sch orelse return std.math.maxInt(u64));
}

fn bankClaimNow(bytes: u64) bool {
    return bankClaim(bank_sch orelse return true, bytes);
}

/// The hooks answer for `sch`'s load from its claim to its end.
fn bankFillOn(sch: *Scheduler) void {
    bank_sch = sch;
    sch.reserve.?.bank_claimed = 0;
    @import("../../../sdk/quant/bank_hooks.zig").room.get().f = &bankRoomNow;
    @import("../../../sdk/quant/bank_hooks.zig").claim.get().f = &bankClaimNow;
}

fn bankFillOff() void {
    bank_sch = null;
    @import("../../../sdk/quant/bank_hooks.zig").room.get().f = null;
    @import("../../../sdk/quant/bank_hooks.zig").claim.get().f = null;
}

/// Whether the job record of `kind` waits in the new-work queue. Caller holds `queue_mu`.
pub fn jobWaitsLocked(sch: *Scheduler, kind: reserve_mod.Kind) bool {
    const b = sch.reserve orelse return false;
    return b.job(kind).queue != .none;
}

/// A job record's grant waits to be taken: its owner runs at the head of its queue. Caller holds `queue_mu`.
pub fn jobGrantedLocked(sch: *Scheduler, kind: reserve_mod.Kind) bool {
    const b = sch.reserve orelse return false;
    return b.job(kind).token.live();
}

/// The job ended (or failed before it used its grant): its record goes, its grant with it, and its account closes
/// into `heir` (none: what it still holds moves to unscoped and raises the alarm).
pub fn endJob(sch: *Scheduler, kind: reserve_mod.Kind) void {
    endJobInto(sch, kind, .none);
}

pub fn endJobInto(sch: *Scheduler, kind: reserve_mod.Kind, heir: Handle) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const r = b.job(kind);
    b.reserve.release(r);
    if (kind == .load) bankFillOff();
    if (kind != .load) {
        _ = b.reserve.close(r.work, heir);
        r.work = .none;
    }
    r.keep = .none;
}

/// The media batch whose claim waits, parked until its grant. Inference thread.
pub fn parkGen(sch: *Scheduler, reqs: []const *GenRequest) void {
    const b = sch.reserve.?;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    @memcpy(b.parked_gen[0..reqs.len], reqs);
    b.n_parked_gen = reqs.len;
}

/// Whether a media batch is parked: the main loop pops no other media job past it. Caller holds `queue_mu`.
pub fn genParkedLocked(sch: *const Scheduler) bool {
    const b = sch.reserve orelse return false;
    return b.n_parked_gen > 0;
}

fn unparkGenLocked(sch: *Scheduler, refused: bool) void {
    const b = sch.reserve.?;
    const parked = b.parked_gen[0..b.n_parked_gen];
    b.n_parked_gen = 0;
    if (!refused) {
        sch.gen_queue.insertSlice(sch.allocator, 0, parked) catch {
            for (parked) |r| endGen(sch, r);
            return;
        };
        sch.queue_cond.broadcast(sch.io);
        return;
    }
    for (parked) |r| endGen(sch, r);
}

/// Ends a media job the reserve refused: its connection thread answers by name.
pub fn endGen(sch: *Scheduler, r: *GenRequest) void {
    r.refused = true;
    r.done_mu.lockUncancelable(sch.io);
    defer r.done_mu.unlock(sch.io);
    r.done = true;
    r.done_cond.broadcast(sch.io);
}

/// A price's terms in the reserve's classes: the layout terms exact, the working sets estimated.
pub fn termsOf(p: price_mod.Price) Terms {
    return .{ .persistent = p.persistent(), .prompt = p.promptClass(), .decode = p.decodeClass() };
}

// ── the give-back order ──

/// Inference thread, `queue_mu` not held: the give-back order (section 5) until the owner's ask fits: cached media,
/// hot-cache entries least recently used first, pending SSD flushes, idle models. Returns whether it fits.
pub fn giveBack(sch: *Scheduler, owner: ?*const Record, add: Terms, phase: reserve_mod.Phase, ask: reserve_mod.Ask, seq_tokens: u64) bool {
    const b = sch.reserve orelse return true;
    var probe: Probe = .{ .sch = sch, .owner = owner, .add = add, .phase = phase, .ask = ask };
    if (probe.fits()) return true;
    const h = b.hooks;
    if (h.drop_media) |f| if (f(h.ctx) and probe.fits()) return true;
    if (evictEntries(sch, seq_tokens, &probe, ask == .grow)) return true;
    if (h.cancel_pending) |f| if (f(h.ctx, &probe)) return true;
    if (h.unload_idle) |f| if (f(h.ctx, &probe)) return true;
    @import("../cache/budget.zig").publishHotCacheResidency(sch);
    return probe.fits();
}

/// Step 2 through the hot caches of the ready models, read from the registry now (no pointer kept between passes).
fn evictEntries(sch: *Scheduler, seq_tokens: u64, probe: *Probe, grow: bool) bool {
    const b = sch.reserve.?;
    if (b.hooks.evict_entries) |f| return f(b.hooks.ctx, seq_tokens, probe, grow);
    return false;
}

/// What the one check of new work decided.
pub const Start = enum {
    /// The terms are in the owner's record: run.
    started,
    /// The owner waits in the new-work queue; nothing was allocated. Ask again after the grant.
    waiting,
    /// It cannot fit even alone: refuse it by name.
    refused,
};

/// An owner's own step before it waits (D14), kept for callers that free something only they own.
pub const GiveBack = struct {
    ctx: ?*anyopaque = null,
    run: ?*const fn (ctx: ?*anyopaque) bool = null,
};

/// The one check of new work by `r` for `add`, at `phase`: start, give back and start, or wait (D15: behind every grow).
/// A waiting owner is priced again at its grant through `pricer`. A granted owner spends its token and runs.
/// Inference thread, `queue_mu` not held.
pub fn startOrWait(sch: *Scheduler, r: *Record, add: Terms, phase: reserve_mod.Phase, seq_tokens: u64, own: GiveBack) Start {
    return startOrWaitPriced(sch, r, add, null, phase, seq_tokens, own);
}

pub fn startOrWaitPriced(sch: *Scheduler, r: *Record, add: Terms, pricer: ?reserve_mod.Pricer, phase: reserve_mod.Phase, seq_tokens: u64, own: GiveBack) Start {
    const rs = of(sch) orelse return .started;
    sch.queue_mu.lockUncancelable(sch.io);
    if (r.kind == .slot) openSlotLocked(sch.reserve.?, @alignCast(@fieldParentPtr("rec", r)));
    if (rs.consume(r)) {
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    if (r.refused) {
        r.refused = false;
        sch.queue_mu.unlock(sch.io);
        return .refused;
    }
    if (r.queue != .none) {
        sch.queue_mu.unlock(sch.io);
        return .waiting;
    }
    // An empty claim reserves nothing for real bytes (D18): the caller refuses it by name before it gets here.
    const c = rs.check(r, add, phase, .new_work);
    if (c.verdict == .start) {
        rs.admit(r, add, phase);
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    sch.queue_mu.unlock(sch.io);
    if (own.run) |run| _ = run(own.ctx);
    if (giveBack(sch, r, add, phase, .new_work, seq_tokens)) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        rs.admit(r, add, phase);
        return .started;
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = rs.read();
    if (!rs.fitsAlone(add.plus(r.terms), phase)) return .refused;
    rs.waitPriced(r, add, pricer, .new_work);
    return .waiting;
}

/// What the reserve decided for one decode grow.
pub const GrowStart = enum { grow, waiting, refused };

/// A decode grow of `grow` for slot record `r`: its new layout bytes join the record when they fit beside the grows
/// ahead (never the new work, D15); otherwise the grow waits. Inference thread, `queue_mu` not held.
pub fn growOrWait(sch: *Scheduler, r: *Record, grow: price_mod.Grow) GrowStart {
    const rs = of(sch) orelse return .grow;
    const add = growTerms(grow);
    sch.queue_mu.lockUncancelable(sch.io);
    if (r.refused) {
        r.refused = false;
        sch.queue_mu.unlock(sch.io);
        return .refused;
    }
    if (rs.consume(r)) {
        sch.queue_mu.unlock(sch.io);
        return .grow;
    }
    if (r.queue == .grow) {
        sch.queue_mu.unlock(sch.io);
        return .waiting;
    }
    const c = rs.check(r, add, .decode, .grow);
    if (c.verdict == .start) {
        rs.admit(r, add, .decode);
        sch.queue_mu.unlock(sch.io);
        return .grow;
    }
    sch.queue_mu.unlock(sch.io);
    if (c.verdict == .evict and giveBack(sch, r, add, .decode, .grow, 0)) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        rs.admit(r, add, .decode);
        return .grow;
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.wait(r, add, .grow);
    return .waiting;
}

/// A grow's terms: its new layout bytes are the slot's for good; the old layer beside them during the copy is an exact
/// claim the grow ends.
pub fn growTerms(grow: price_mod.Grow) Terms {
    return .{ .persistent = grow.bytes -| grow.old, .exact = grow.old };
}

/// The grow evaluated: its old layer is gone.
pub fn grew(sch: *Scheduler, r: *Record, grow: price_mod.Grow) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.endExact(r, grow.old);
}

/// The grants of one pass, at its start: the oldest grow first, then the oldest new work, giving back when a head fits
/// only with the credit; then the refusal rule. A granted owner holds a token, a refused one its flag. Inference
/// thread, `queue_mu` not held.
pub fn grantPass(sch: *Scheduler) void {
    const rs = of(sch) orelse return;
    beginPass(sch);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        _ = rs.read();
    }
    while (true) {
        sch.queue_mu.lockUncancelable(sch.io);
        const next = rs.nextGrant() orelse {
            while (rs.refuseOne()) |refused| refusedLocked(sch, refused);
            sch.queue_mu.unlock(sch.io);
            return;
        };
        if (next.check.verdict == .start) {
            grantLocked(sch, next.record);
            sch.queue_mu.unlock(sch.io);
            continue;
        }
        const head = next.record;
        const ask: reserve_mod.Ask = if (head.queue == .grow) .grow else .new_work;
        sch.queue_mu.unlock(sch.io);
        // The head's own terms count through its queue entry; the probe asks for nothing more.
        if (!giveBack(sch, null, .{}, .prompt, ask, 0)) {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            while (rs.refuseOne()) |refused| refusedLocked(sch, refused);
            return;
        }
        sch.queue_mu.lockUncancelable(sch.io);
        const still = rs.grows.head orelse rs.new_work.head;
        if (still == head) {
            if (rs.nextGrant()) |again| if (again.record == head and again.check.verdict == .start) grantLocked(sch, head);
        }
        sch.queue_mu.unlock(sch.io);
        if (still != head) continue;
        sch.queue_mu.lockUncancelable(sch.io);
        const granted = head.token.live();
        sch.queue_mu.unlock(sch.io);
        if (!granted) return;
    }
}

fn grantLocked(sch: *Scheduler, r: *Record) void {
    of(sch).?.grant(r);
    if (r.kind == .media and sch.reserve.?.n_parked_gen > 0) unparkGenLocked(sch, false);
    // A granted job, load or prompt wakes the loop that parked it (R2).
    sch.queue_cond.broadcast(sch.io);
}

fn refusedLocked(sch: *Scheduler, r: *Record) void {
    logRefused(r);
    if (r.kind == .media and sch.reserve.?.n_parked_gen > 0) {
        r.refused = false;
        unparkGenLocked(sch, true);
    }
    sch.queue_cond.broadcast(sch.io);
}

fn logRefused(r: *const Record) void {
    switch (r.kind) {
        .slot => if (r.phase == .decode)
            log.info("[admission] decode grow refused: no other request can free memory; the reply ends (finish_reason length)\n", .{})
        else
            log.info("[admission] prompt refused: it does not fit even alone\n", .{}),
        else => log.info("[admission] {s} refused: it does not fit even alone\n", .{@tagName(r.kind)}),
    }
}

/// A grant its owner did not run on (a failure before it used it) goes back.
pub fn cancelGrant(sch: *Scheduler, r: *Record) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.cancelGrant(r);
}

/// The slot entered decode: its prompt class stops counting.
pub fn enterDecode(sch: *Scheduler, slot: *Slot) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.enterDecode(&slot.rec);
}

/// A restore returned: its transient ends.
pub fn restored(sch: *Scheduler, slot: *Slot) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.restored(&slot.rec);
}

/// The slot finished, errored or was cancelled. Caller holds `queue_mu` (`complete`) or not (`finishSlot`): `locked`.
pub fn finish(sch: *Scheduler, slot: *Slot, locked: bool) void {
    @import("prof.zig").report();
    const rs = of(sch) orelse return;
    if (!locked) sch.queue_mu.lockUncancelable(sch.io);
    defer if (!locked) sch.queue_mu.unlock(sch.io);
    rs.finish(&slot.rec);
}

/// A commit handed the slot's KV, state and checkpoints to the hot cache: the move put them in the entry's account,
/// and the slot's classes stop counting.
pub fn handOver(sch: *Scheduler, slot: *Slot) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.finish(&slot.rec);
}

/// A started slot goes back to `pending` before it ran (a boundary admission whose tail is too long): its record goes.
pub fn unstart(sch: *Scheduler, slot: *Slot) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.release(&slot.rec);
}

/// The cleanup drain: the slot's record goes. Caller holds `queue_mu`.
pub fn releaseLocked(sch: *Scheduler, r: *Record) void {
    const rs = of(sch) orelse return;
    rs.release(r);
}

/// A claim by owner `r` (a commit copy, a plugin restore's peak, a spill) of `bytes`, exact layout bytes or an
/// estimate. A running record's copy counts the records only; every other claim is new work. Inference thread,
/// `queue_mu` not held.
pub fn claim(sch: *Scheduler, r: *Record, bytes: u64, ask: reserve_mod.Ask) Start {
    return claimTerms(sch, r, .{ .claim = bytes }, ask);
}

pub fn claimExact(sch: *Scheduler, r: *Record, bytes: u64, ask: reserve_mod.Ask) Start {
    return claimTerms(sch, r, .{ .exact = bytes }, ask);
}

fn claimTerms(sch: *Scheduler, r: *Record, add: Terms, ask: reserve_mod.Ask) Start {
    const rs = of(sch) orelse return .started;
    if (ask == .new_work) return startOrWait(sch, r, add, .prompt, 0, .{});
    sch.queue_mu.lockUncancelable(sch.io);
    const c = rs.check(r, add, r.phase, ask);
    if (c.verdict == .start) {
        rs.admit(r, add, r.phase);
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    sch.queue_mu.unlock(sch.io);
    if (c.verdict == .evict and giveBack(sch, r, add, r.phase, ask, 0)) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        rs.admit(r, add, r.phase);
        return .started;
    }
    return .refused;
}

/// The claim's estimated bytes leave owner `r`'s record; a non-slot record goes with its last claim.
pub fn endClaim(sch: *Scheduler, r: *Record, bytes: u64) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.endClaim(r, bytes);
    if (r.kind != .slot and r.terms.claim == 0 and r.terms.exact == 0) rs.release(r);
}

pub fn endExact(sch: *Scheduler, r: *Record, bytes: u64) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.endExact(r, bytes);
    if (r.kind != .slot and r.terms.claim == 0 and r.terms.exact == 0) rs.release(r);
}

/// The room a request can have alone, for the connection thread and the sizer (`aloneRoom`); null before the
/// reserve's first reading, or without a reserve.
pub fn aloneRoom(sch: *Scheduler) ?u64 {
    const rs = of(sch) orelse return null;
    const v = rs.aloneRoom();
    return if (v == std.math.maxInt(u64)) null else v;
}

/// The room alone, read now (after a load or an unload), not the last decision's figure (A06, A22).
pub fn aloneRoomFresh(sch: *Scheduler) ?u64 {
    const rs = of(sch) orelse return null;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = rs.read();
    return rs.aloneRoom();
}

/// `aloneRoom` of the server's scheduler, from any thread.
pub fn aloneRoomNow() ?u64 {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return null;
    return aloneRoom(sch);
}
