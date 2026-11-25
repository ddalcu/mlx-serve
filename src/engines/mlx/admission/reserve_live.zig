//! The engine's side of the reserve (`reserve.zig`): its reader of live memory, the ownership rule's measure of each
//! record's held bytes, the hot cache's eviction credit and the evictor, and the steps the inference thread runs
//! through it (the one check of new work, a decode grow, the grants of a pass). The census lists this file as the
//! reserve's reader: no other engine code decides from live memory whether bytes a record could reserve fit.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const reserve_mod = @import("reserve.zig");
const price_mod = @import("price.zig");
const prefix_cache_mod = @import("../cache/prefix_cache.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const ssmEntryBytes = @import("../ssm/entry.zig").ssmEntryBytes;
const ssmCheckpointBytes = @import("../ssm/checkpoint.zig").ssmCheckpointBytes;

pub const Reserve = reserve_mod.Reserve;
pub const Record = reserve_mod.Record;
pub const Terms = reserve_mod.Terms;
const HotPrefixCache = prefix_cache_mod.HotPrefixCache;

pub const max_caches = 8;

/// What one pass reads once (D12): the config whose ceiling is the lowest of the loaded models', the SSD writers'
/// staged host bytes and the hot caches an eviction may take from.
pub const PassInputs = struct {
    ceiling_config: ?*const model_mod.ModelConfig = null,
    /// Ready models read this pass; 0 = none, so a load's own config sets the ceiling.
    n_models: usize = 0,
    staged: u64 = 0,
    caches: [max_caches]*HotPrefixCache = undefined,
    n_caches: usize = 0,

    fn cacheSlice(self: *const PassInputs) []const *HotPrefixCache {
        return self.caches[0..self.n_caches];
    }
};

/// The reserve bound to one scheduler, with this pass's inputs and the records of the jobs the inference thread runs
/// one at a time. `Scheduler.reserve` points at it.
pub const Bound = struct {
    reserve: Reserve,
    pass: PassInputs = .{},
    media: Record = .{ .kind = .media },
    vision: Record = .{ .kind = .vision },
    embed: Record = .{ .kind = .embed },
    load: Record = .{ .kind = .load },
    staging: Record = .{ .kind = .staging },
    /// A media batch whose claim waits: parked on the media record's entry, back at the head of `gen_queue` at its
    /// grant, so the main loop does not spin on it.
    parked_gen: [MAX_MERGED_WEIGHT]*GenRequest = undefined,
    n_parked_gen: usize = 0,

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

/// A job's claim of `bytes` (a media, vision or embedding job, a model load, an SSD staging run): new work, behind every
/// grow (D15). A job record never counts as held, so it over-reserves what live memory already shows of it.
pub fn startJob(sch: *Scheduler, kind: reserve_mod.Kind, bytes: u64) Start {
    const b = sch.reserve orelse return .started;
    return startOrWait(sch, b.job(kind), .{ .claim = bytes }, .prompt, 0, .{});
}

/// A model load's claim of its GPU bytes, against the room beside every record (the host-RAM preflight stays the
/// loader's). Waiting returns `error.LoadWaitsForMemory`: the load request goes back to the head of its queue.
pub fn loadClaim(sch: *Scheduler, bytes: u64, config: ?*const model_mod.ModelConfig) error{ LoadWaitsForMemory, InsufficientMemory }!void {
    // `--skip-mem-preflight` bypasses every load memory check, this one too.
    if (@import("../scheduler.zig").skip_mem_preflight) return;
    // The claim reads the ceiling with the new model in it (D12): the lowest of the loaded models' and its own.
    if (sch.reserve) |b| {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        const own_gated = if (config) |c| c.longCtxGated() else false;
        if (b.pass.n_models == 0) {
            b.pass.ceiling_config = if (own_gated) config else null;
        } else if (!own_gated) b.pass.ceiling_config = null;
    }
    switch (startJob(sch, .load, bytes)) {
        .started => {},
        .waiting => {
            log.info("[admission] load waits: its {d} MB do not fit beside the other records\n", .{bytes >> 20});
            return error.LoadWaitsForMemory;
        },
        .refused => {
            log.err("[admission] load refused: its {d} MB do not fit in GPU memory even alone\n", .{bytes >> 20});
            return error.InsufficientMemory;
        },
    }
}

/// Whether the job record of `kind` waits in the new-work queue. Caller holds `queue_mu`.
pub fn jobWaitsLocked(sch: *Scheduler, kind: reserve_mod.Kind) bool {
    const b = sch.reserve orelse return false;
    return b.job(kind).queue != .none;
}

/// The job ended: its record goes.
pub fn endJob(sch: *Scheduler, kind: reserve_mod.Kind) void {
    const b = sch.reserve orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.reserve.release(b.job(kind));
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

/// Caller holds `queue_mu`: a granted media record puts its parked batch back at the head of `gen_queue`; a refused
/// one ends it by name (`GenRequest.refused`).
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

pub fn create(sch: *Scheduler) !*Bound {
    const b = try sch.allocator.create(Bound);
    b.* = .{ .reserve = .init(.{ .ctx = sch, .read = read, .held = held }) };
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

/// Inference thread, `queue_mu` not held: reads the pass inputs once. A model without the wired-limit floor gives the
/// lowest ceiling, so it stands for the pass when one is loaded.
pub fn beginPass(sch: *Scheduler) void {
    const b = sch.reserve orelse return;
    var next: PassInputs = .{};
    var gated: ?*const model_mod.ModelConfig = null;
    var ungated = false;
    {
        sch.registry.mutex.lockUncancelable(sch.io);
        defer sch.registry.mutex.unlock(sch.io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            next.n_models += 1;
            if (entry.config) |cfg| {
                if (cfg.longCtxGated()) gated = cfg else ungated = true;
            } else ungated = true;
            if (entry.prefix_cache) |hc| {
                next.staged +|= hc.stagedHostBytes();
                if (next.n_caches < max_caches) {
                    next.caches[next.n_caches] = hc;
                    next.n_caches += 1;
                }
            }
        }
    }
    next.ceiling_config = if (ungated) null else gated;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    b.pass = next;
}

fn boundOf(ctx: ?*anyopaque) *Bound {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    return sch.reserve.?;
}

fn read(ctx: ?*anyopaque) reserve_mod.Live {
    const b = boundOf(ctx);
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    const cfg = b.pass.ceiling_config;
    var credit: u64 = 0;
    var credit_live: u64 = 0;
    for (b.pass.cacheSlice()) |hc| {
        const reclaimable = hc.reclaimableBytes();
        credit +|= reclaimable;
        credit_live +|= hc.residentBytes() -| reclaimable;
    }
    return .{
        .ceiling = memory_ceiling.currentGpuMemoryCeiling(cfg, active),
        .active = active,
        .pool_room = memory_ceiling.poolRoomNow(cfg, active),
        .staged = b.pass.staged,
        .credit = credit,
        .credit_live = credit_live,
    };
}

/// A record's held bytes by the ownership rule; `Env.held` of the engine's reserve and of a test reserve.
pub const heldByRule = held;

fn held(_: ?*anyopaque, r: *const Record) u64 {
    return switch (r.kind) {
        .slot => blk: {
            const slot: *const Slot = @alignCast(@fieldParentPtr("rec", r));
            break :blk slotHeld(slot);
        },
        // A job's peak, a load, a staging run and a copy are claims: never marked held, so they over-reserve.
        .media, .vision, .embed, .load, .staging, .commit => 0,
    };
}

/// The ownership rule (section 2 of the design): a slot holds a buffer when its handle is the only engine handle to it.
/// KV and state the hot cache's RAM restore shared stay the hot cache's until the first write; a checked-out entry's
/// KV is the slot's from the checkout. A plugin that keeps the slot's KV holds what the engine reserved it (D3).
pub fn slotHeld(slot: *const Slot) u64 {
    var bytes: u64 = 0;
    const kv = slot.cache.ownedBytes(slot.checked_out_restore);
    bytes +|= kv;
    if (slot.ssm_entries) |ents| if (!slot.stateShared()) for (ents) |*e| {
        bytes +|= ssmEntryBytes(e);
    };
    if (slot.prefill_checkpoints) |cps| for (cps.items) |*cp| {
        bytes +|= ssmCheckpointBytes(cp);
    };
    if (slot.legacy_gen) |*g| {
        for (g.ssm_checkpoints.items) |*cp| bytes +|= ssmCheckpointBytes(cp);
        bytes +|= g.mtpCacheBytes();
    }
    if (slot.module_kv_cap > 0) if (slot.model.config) |cfg| {
        bytes +|= price_mod.moduleHeldBytes(cfg, price_mod.kvBitsOf(slot.cache.config), slot.module_kv_cap);
    };
    return bytes;
}

/// A price's terms in the reserve's classes.
pub fn termsOf(p: price_mod.Price) Terms {
    return .{ .persistent = p.persistent(), .prompt = p.promptClass(), .decode = p.decodeClass() };
}

/// Inference thread, `queue_mu` not held: evicts least-recently-used hot-cache entries, from each cache of the pass in
/// turn, until `need` fits the room. Returns whether it does.
pub fn evictFor(sch: *Scheduler, need: u64, seq_tokens: u64) bool {
    const b = sch.reserve orelse return true;
    const Probe = struct {
        sch: *Scheduler,
        need: u64,
        fn fits(ctx: ?*anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.sch.queue_mu.lockUncancelable(self.sch.io);
            defer self.sch.queue_mu.unlock(self.sch.io);
            return self.sch.reserve.?.reserve.fitsNow(self.need);
        }
    };
    var probe: Probe = .{ .sch = sch, .need = need };
    var caches: PassInputs = undefined;
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        caches = b.pass;
    }
    var admitted = Probe.fits(&probe);
    for (caches.cacheSlice()) |hc| {
        if (admitted) break;
        admitted = hc.evictLruToAdmit(seq_tokens, &probe, Probe.fits, false).admitted;
    }
    @import("../cache/budget.zig").publishHotCacheResidency(sch);
    return admitted;
}

/// What the one check of new work decided.
pub const Start = enum {
    /// The terms are in the owner's record: run.
    started,
    /// The terms wait in the new-work queue; nothing was allocated. Ask again after the grant.
    waiting,
    /// It cannot fit even alone: refuse it by name.
    refused,
};

/// Give-back steps an owner runs once before it joins the queue (D14): bytes that are cheap to drop.
pub const GiveBack = struct {
    ctx: ?*anyopaque = null,
    run: ?*const fn (ctx: ?*anyopaque) bool = null,
};

/// The one check of new work by `r` for `add`, at `phase`: start, evict and start, or wait (D15: behind every grow).
/// A granted record runs with what its grant moved in. Inference thread, `queue_mu` not held.
pub fn startOrWait(sch: *Scheduler, r: *Record, add: Terms, phase: reserve_mod.Phase, seq_tokens: u64, give_back: GiveBack) Start {
    const rs = of(sch) orelse return .started;
    sch.queue_mu.lockUncancelable(sch.io);
    if (r.granted) {
        r.granted = false;
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    if (r.refused) {
        r.refused = false;
        sch.queue_mu.unlock(sch.io);
        return .refused;
    }
    // Waiting new work restores and allocates nothing until its grant.
    if (r.queue != .none) {
        sch.queue_mu.unlock(sch.io);
        return .waiting;
    }
    var c = rs.check(r, add, phase, .new_work);
    if (c.verdict == .start) {
        rs.admit(r, add, phase);
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    sch.queue_mu.unlock(sch.io);
    if (give_back.run) |run| if (run(give_back.ctx)) {
        sch.queue_mu.lockUncancelable(sch.io);
        c = rs.check(r, add, phase, .new_work);
        if (c.verdict == .start) {
            rs.admit(r, add, phase);
            sch.queue_mu.unlock(sch.io);
            return .started;
        }
        sch.queue_mu.unlock(sch.io);
    };
    if (c.verdict == .evict and evictFor(sch, c.need, seq_tokens)) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        // Records only shrink off this thread (a finish), so the need read before the eviction still holds.
        rs.admit(r, add, phase);
        return .started;
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    _ = rs.read();
    if (!rs.fitsAlone(add.plus(r.terms), phase)) return .refused;
    rs.wait(r, add, .new_work);
    return .waiting;
}

/// What the reserve decided for one decode grow.
pub const GrowStart = enum { grow, waiting, refused };

/// A decode grow of `grow` for slot record `r`: the bytes join the record when they fit beside the grows ahead (never
/// the new work, D15); otherwise the grow waits in the grow queue. Inference thread, `queue_mu` not held.
pub fn growOrWait(sch: *Scheduler, r: *Record, grow: price_mod.Grow) GrowStart {
    const rs = of(sch) orelse return .grow;
    const add = growTerms(grow);
    sch.queue_mu.lockUncancelable(sch.io);
    if (r.refused) {
        r.refused = false;
        sch.queue_mu.unlock(sch.io);
        return .refused;
    }
    if (r.granted) {
        r.granted = false;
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
    if (c.verdict == .evict and evictFor(sch, c.need, 0)) {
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

/// A grow's terms: its new rows are the slot's for good; the one old buffer beside them is a claim the grow ends.
pub fn growTerms(grow: price_mod.Grow) Terms {
    return .{ .persistent = grow.bytes -| grow.old, .claim = grow.old };
}

/// The grow evaluated: its old buffer is gone.
pub fn grew(sch: *Scheduler, r: *Record, grow: price_mod.Grow) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.endClaim(r, grow.old);
}

/// The grants of one pass, at its start: the oldest grow first, then the oldest new work, evicting when a head fits
/// only with the credit; then the refusal rule. A granted or refused owner acts on its record's flag. Inference
/// thread, `queue_mu` not held.
pub fn grantPass(sch: *Scheduler) void {
    const rs = of(sch) orelse return;
    beginPass(sch);
    // Every pass publishes `aloneRoom`, so the connection thread never reads a figure from before an unload.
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
        sch.queue_mu.unlock(sch.io);
        if (!evictFor(sch, next.check.need, 0)) {
            sch.queue_mu.lockUncancelable(sch.io);
            defer sch.queue_mu.unlock(sch.io);
            while (rs.refuseOne()) |refused| refusedLocked(sch, refused);
            return;
        }
        sch.queue_mu.lockUncancelable(sch.io);
        // The head may have left its queue while the lock was free (a finish): grant only what still waits.
        const head = rs.grows.head orelse rs.new_work.head;
        if (head == next.record) grantLocked(sch, next.record);
        sch.queue_mu.unlock(sch.io);
    }
}

fn grantLocked(sch: *Scheduler, r: *Record) void {
    of(sch).?.grant(r);
    if (r.kind == .media and sch.reserve.?.n_parked_gen > 0) unparkGenLocked(sch, false);
}

fn refusedLocked(sch: *Scheduler, r: *Record) void {
    logRefused(r);
    if (r.kind == .media and sch.reserve.?.n_parked_gen > 0) {
        r.refused = false;
        unparkGenLocked(sch, true);
    }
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
    const rs = of(sch) orelse return;
    if (!locked) sch.queue_mu.lockUncancelable(sch.io);
    defer if (!locked) sch.queue_mu.unlock(sch.io);
    rs.finish(&slot.rec);
}

/// A commit handed the slot's KV, state and checkpoints to the hot cache: they leave its record.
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

/// A claim by owner `r` (a job, a load, a staging run, a commit copy, a plugin restore's peak) of `bytes`. A running
/// record's copy counts the records only; every other claim is new work. Inference thread, `queue_mu` not held.
pub fn claim(sch: *Scheduler, r: *Record, bytes: u64, ask: reserve_mod.Ask) Start {
    const rs = of(sch) orelse return .started;
    const add: Terms = .{ .claim = bytes };
    if (ask == .new_work) return startOrWait(sch, r, add, .prompt, 0, .{});
    sch.queue_mu.lockUncancelable(sch.io);
    const c = rs.check(r, add, r.phase, ask);
    if (c.verdict == .start) {
        rs.admit(r, add, r.phase);
        sch.queue_mu.unlock(sch.io);
        return .started;
    }
    sch.queue_mu.unlock(sch.io);
    if (c.verdict == .evict and evictFor(sch, c.need, 0)) {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        rs.admit(r, add, r.phase);
        return .started;
    }
    return .refused;
}

/// The claim's bytes leave owner `r`'s record; a non-slot record goes with its last claim.
pub fn endClaim(sch: *Scheduler, r: *Record, bytes: u64) void {
    const rs = of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    rs.endClaim(r, bytes);
    if (r.kind != .slot and r.terms.claim == 0) rs.release(r);
}

/// The room a request can have alone, for the connection thread and the sizer (`aloneRoom`); null before the
/// reserve's first reading, or without a reserve.
pub fn aloneRoom(sch: *Scheduler) ?u64 {
    const rs = of(sch) orelse return null;
    const v = rs.aloneRoom();
    return if (v == std.math.maxInt(u64)) null else v;
}

/// `aloneRoom` of the server's scheduler, from any thread.
pub fn aloneRoomNow() ?u64 {
    const sch = @import("../../../host/http/server.zig").launch().global_scheduler orelse return null;
    return aloneRoom(sch);
}

// ── tests ──

const testing = std.testing;

/// A slot whose cache holds `kv_bytes` of KV in one layer and whose one state entry holds `state_bytes`, nothing else.
fn heldFixture(kv_bytes: usize, state_bytes: usize, entries: *[1]@import("../ssm/entry.zig").SSMCacheEntry) !Slot {
    var s: Slot = undefined;
    s.cache = try @import("../transformer.zig").KVCache.init(testing.allocator, 1);
    errdefer s.cache.deinit();
    s.legacy_gen = null;
    s.prefill_checkpoints = null;
    s.module_kv_cap = 0;
    s.checked_out_restore = false;
    s.state_shared_step = null;
    const kv = try testing.allocator.alloc(f32, kv_bytes / 4);
    defer testing.allocator.free(kv);
    var kv_shape = [_]c_int{@intCast(kv.len)};
    s.cache.entries[0].keys = mlx.mlx_array_new_data(kv.ptr, &kv_shape, 1, .float32);
    s.cache.entries[0].initialized = true;
    const st = try testing.allocator.alloc(f32, state_bytes / 4);
    defer testing.allocator.free(st);
    var st_shape = [_]c_int{@intCast(st.len)};
    entries[0] = .{ .conv_state = mlx.mlx_array_new_data(st.ptr, &st_shape, 1, .float32), .ssm_state = .{ .ctx = null }, .initialized = true };
    s.ssm_entries = entries;
    return s;
}

test "slotHeld: the hot cache's RAM restore shares its KV until a write, and a checkout makes it the slot's" {
    var entries: [1]@import("../ssm/entry.zig").SSMCacheEntry = undefined;
    var s = try heldFixture(4096, 1024, &entries);
    defer s.cache.deinit();
    defer _ = mlx.mlx_array_free(entries[0].conv_state);
    try testing.expectEqual(@as(u64, 4096 + 1024), slotHeld(&s));
    // The restore's one share site: the entry's buffers are the hot cache's.
    s.cache.markShared();
    try testing.expectEqual(@as(u64, 1024), slotHeld(&s));
    // The slot took the entry by checkout: its KV is the slot's from the checkout.
    s.checked_out_restore = true;
    try testing.expectEqual(@as(u64, 4096 + 1024), slotHeld(&s));
}

test "slotHeld: a restored state is the hot cache's until a forward passes the restored position" {
    var entries: [1]@import("../ssm/entry.zig").SSMCacheEntry = undefined;
    var s = try heldFixture(4096, 1024, &entries);
    defer s.cache.deinit();
    defer _ = mlx.mlx_array_free(entries[0].conv_state);
    s.cache.step = 64;
    s.state_shared_step = 64;
    try testing.expectEqual(@as(u64, 4096), slotHeld(&s));
    // The first forward wrote the slot's own state.
    s.cache.step = 65;
    try testing.expectEqual(@as(u64, 4096 + 1024), slotHeld(&s));
}

test "slotHeld: the prefill's checkpoints are the slot's from its first chunk, before the Generator takes them" {
    const SSMCheckpoint = @import("../ssm/checkpoint.zig").SSMCheckpoint;
    const Snap = @import("../ssm/entry.zig").SSMCacheEntrySnapshot;
    var entries: [1]@import("../ssm/entry.zig").SSMCacheEntry = undefined;
    var s = try heldFixture(4096, 1024, &entries);
    defer s.cache.deinit();
    defer _ = mlx.mlx_array_free(entries[0].conv_state);
    const buf = try testing.allocator.alloc(f32, 512);
    defer testing.allocator.free(buf);
    var shape = [_]c_int{512};
    var layers = [_]Snap{.{ .conv_state = mlx.mlx_array_new_data(buf.ptr, &shape, 1, .float32), .ssm_state = .{ .ctx = null }, .initialized = true }};
    defer _ = mlx.mlx_array_free(layers[0].conv_state);
    var list: std.ArrayList(SSMCheckpoint) = .empty;
    defer list.deinit(testing.allocator);
    try list.append(testing.allocator, .{ .pos = 256, .layers = &layers });
    try list.append(testing.allocator, .{ .pos = 512, .layers = &layers });
    try testing.expectEqual(@as(u64, 4096 + 1024), slotHeld(&s));
    // The chunk loop publishes its list from the first chunk: each checkpoint is one more state copy the slot holds.
    s.prefill_checkpoints = &list;
    try testing.expectEqual(@as(u64, 4096 + 1024 + 2 * 2048), slotHeld(&s));
}
