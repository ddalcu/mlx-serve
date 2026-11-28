//! The hot cache's accounts (design sections 3 to 5). Every hot-cache entry and every pending SSD holder is one
//! `entry` account in the reserve, opened when the commit lands it and closed when it leaves: its bytes are what MLX's
//! allocator recorded for its buffers, never a figure the cache computes. A buffer two holders share is in one
//! account only: the last named move wins (a commit's hand-over takes the slot's buffers; an entry the commit lands
//! takes them from the pending holder that captured them first, so cancelling the holder frees exactly its own bytes).
//! A slot that still uses an entry's buffers (a RAM restore by share, a finished slot before its cleanup) holds a loan
//! on it, so the entry gives no credit; a prompt that will restore an entry holds it (D8).
//!
//! The cache reaches the reserve through a `Ledger`, resolved at each call from its `Source` (the scheduler's reserve
//! of the moment, or a test's): no reserve pointer is kept past the call. The give-back steps the reserve asks for
//! (step 2, the entries; step 3, the pending SSD flushes, D6) read the registry's caches at the moment of the give-back.

const std = @import("std");
const accounts = @import("accounts.zig");
const reserve_mod = @import("reserve.zig");

pub const Handle = accounts.Handle;
pub const Array = accounts.Recorder.Array;
pub const Reserve = reserve_mod.Reserve;

/// The reserve as the hot cache uses it, for one call. `lock` is the reserve's lock (`queue_mu`) in the engine and
/// none in a test that owns its reserve outright.
pub const Ledger = struct {
    rs: *Reserve,
    lock_ctx: ?*anyopaque = null,
    lock: ?*const fn (?*anyopaque) void = null,
    unlock: ?*const fn (?*anyopaque) void = null,

    fn enter(l: Ledger) void {
        if (l.lock) |f| f(l.lock_ctx);
    }

    fn leave(l: Ledger) void {
        if (l.unlock) |f| f(l.lock_ctx);
    }

    /// A new entry account; none when every recorder slot is open (the entry then counts in whatever account its
    /// buffers are in, and gives no credit).
    pub fn open(l: Ledger) Handle {
        l.enter();
        defer l.leave();
        const h = l.rs.open(.entry) orelse return .none;
        return h;
    }

    /// Closes `h`: what it still holds moves to `heir` (none = unscoped, where it still counts and raises the alarm).
    pub fn close(l: Ledger, h: Handle, heir: Handle) void {
        if (h.isNone()) return;
        l.enter();
        defer l.leave();
        _ = l.rs.close(h, heir);
    }

    /// A named move of the buffers behind `arrays` to `to`. Returns the moved bytes.
    pub fn move(l: Ledger, m: accounts.Move, arrays: []const Array, to: Handle) u64 {
        if (arrays.len == 0 or to.isNone()) return 0;
        l.enter();
        defer l.leave();
        return l.rs.move(m, arrays, to);
    }

    /// A named move of the buffers behind `arrays` that are in `from` to `to`; any other buffer stays. Returns the
    /// moved bytes.
    pub fn moveFrom(l: Ledger, m: accounts.Move, arrays: []const Array, from: Handle, to: Handle) u64 {
        if (arrays.len == 0 or from.isNone() or to.isNone()) return 0;
        l.enter();
        defer l.leave();
        return l.rs.moveFrom(m, arrays, from, to);
    }

    /// The checkout, one decision of the reserve under its lock: entry `from`'s buffers behind `arrays` move to the
    /// slot's keep account `to` with `claim`, the persistent bytes the slot's admission left off for them, checked like
    /// an admission (`Reserve.checkedMove`); the entry is then checked out. `moving` is the priced figure of the bytes
    /// the move takes. Returns the moved bytes, or null when refused: nothing moved and the entry is as it was. A keep
    /// account no record owns has no claim to carry: its buffers move alone.
    pub fn checkOut(l: Ledger, arrays: []const Array, from: Handle, to: Handle, claim: u64, moving: u64) ?u64 {
        l.enter();
        defer l.leave();
        const moved = if (l.rs.recordOfKeep(to)) |r| blk: {
            const c = l.rs.checkedMove(.check_out, r, arrays, from, claim, moving);
            if (c.verdict == .refused) return null;
            break :blk c.moved;
        } else l.rs.moveFrom(.check_out, arrays, from, to);
        l.rs.setCheckedOut(from, true);
        return moved;
    }

    pub fn loan(l: Ledger, h: Handle) void {
        l.enter();
        defer l.leave();
        l.rs.loan(h);
    }

    pub fn unloan(l: Ledger, h: Handle) void {
        l.enter();
        defer l.leave();
        l.rs.unloan(h);
    }

    pub fn setHold(l: Ledger, h: Handle, on: bool) void {
        l.enter();
        defer l.leave();
        l.rs.setHold(h, on);
    }

    pub fn setCheckedOut(l: Ledger, h: Handle, on: bool) void {
        l.enter();
        defer l.leave();
        l.rs.setCheckedOut(h, on);
    }

    pub fn setPending(l: Ledger, h: Handle, on: bool) void {
        l.enter();
        defer l.leave();
        l.rs.setPending(h, on);
    }

    /// The entry was used (a restore, a commit): least recently used give-back order.
    pub fn touch(l: Ledger, h: Handle) void {
        l.enter();
        defer l.leave();
        l.rs.touch(h);
    }

    /// The loans on entry `h` (0 when closed).
    pub fn loans(l: Ledger, h: Handle) u16 {
        l.enter();
        defer l.leave();
        const f = l.rs.factsOf(h) orelse return 0;
        return f.loans;
    }

    /// Whether `h` still names an open account.
    pub fn live(l: Ledger, h: Handle) bool {
        l.enter();
        defer l.leave();
        return l.rs.resolve(h) != null;
    }

    /// The bytes `h` holds now, read from the recorder.
    pub fn held(l: Ledger, h: Handle) u64 {
        return l.heldSum(&.{h});
    }

    /// Σ of the bytes the accounts `hs` hold now, from one reading of the recorder (each account once).
    pub fn heldSum(l: Ledger, hs: []const Handle) u64 {
        l.enter();
        defer l.leave();
        refreshLocked(l.rs);
        var sum: u64 = 0;
        for (hs, 0..) |h, k| {
            if (h.isNone()) continue;
            var seen = false;
            for (hs[0..k]) |o| if (o.index == h.index and o.gen == h.gen) {
                seen = true;
                break;
            };
            if (!seen) sum +|= l.rs.heldOf(h);
        }
        return sum;
    }

    /// The calling thread allocates in `h` until the scope leaves (a commit's copy lands in its entry).
    pub fn scope(l: Ledger, h: Handle) accounts.Scope {
        return accounts.Scope.enter(l.rs.env.recorder, h);
    }

    /// The backend's fresh-allocation size of a buffer of `bytes` (what a layout claim prices).
    pub fn sizedBytes(l: Ledger, bytes: u64) u64 {
        return l.rs.env.recorder.sizedBytes(bytes);
    }
};

/// Refreshes the reserve's copy of the recorder's figures (no machine reading). Caller holds the reserve's lock.
fn refreshLocked(rs: *Reserve) void {
    rs.env.recorder.snapshot(rs.snap[0..rs.table.high]);
}

/// Where the hot cache finds its ledger at each call: the scheduler's reserve of the moment in the engine, a test's
/// reserve, or none (no accounts: the cache keeps its own figures, as without a reserve).
pub const Source = struct {
    ctx: ?*anyopaque = null,
    get: ?*const fn (ctx: ?*anyopaque) ?Ledger = null,

    pub fn ledger(s: Source) ?Ledger {
        const f = s.get orelse return null;
        return f(s.ctx);
    }

    /// A test's reserve with no lock.
    pub fn ofReserve(rs: *Reserve) Source {
        return .{ .ctx = rs, .get = bare };
    }

    fn bare(ctx: ?*anyopaque) ?Ledger {
        const rs: *Reserve = @ptrCast(@alignCast(ctx.?));
        return .{ .rs = rs };
    }
};

/// A claim the cache makes before a copy it allocates (a trim): granted, or refused (the copy is skipped). The
/// committer sets it for the length of one commit and ends what was granted after.
pub const Claimer = struct {
    ctx: ?*anyopaque = null,
    claim: *const fn (ctx: ?*anyopaque, bytes: u64) bool,
};

pub const Spill = struct {
    ctx: ?*anyopaque = null,
    begin: *const fn (ctx: ?*anyopaque, bytes: u64) ?Handle,
    end: *const fn (ctx: ?*anyopaque) void,
};

/// What a commit's caller hands the cache for one commit: who keeps using the committed buffers until its cleanup (a
/// loan on the entry, D8's hand-over), and the claimer for the copies the commit allocates.
pub const CommitCtx = struct {
    /// The committing slot's keep account: the finished slot shares the entry's buffers until it is freed.
    borrower: Handle = .none,
    claimer: ?Claimer = null,
    /// A RAM-first decline's spill to the SSD tier: a staging job of its own, claimed first (PC12). `begin` returns
    /// the job's account to stage in (none: granted, no account) or null when refused; `end` ends the job.
    spill: ?Spill = null,
    /// Out: the accounts the commit left sharing the slot's buffers (the entry it landed in, the pending holder that
    /// captured the live state): the caller loans each to the slot.
    loaned: [2]Handle = .{ .none, .none },

    pub fn lend(c: *CommitCtx, h: Handle) void {
        if (h.isNone()) return;
        for (&c.loaned) |*o| {
            if (o.index == h.index and o.gen == h.gen) return;
            if (o.isNone()) {
                o.* = h;
                return;
            }
        }
    }
};

// ── the engine's side ──

const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

fn lockSch(ctx: ?*anyopaque) void {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    sch.queue_mu.lockUncancelable(sch.io);
}

fn unlockSch(ctx: ?*anyopaque) void {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    sch.queue_mu.unlock(sch.io);
}

fn schLedger(ctx: ?*anyopaque) ?Ledger {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    const b = sch.reserve orelse return null;
    return .{ .rs = &b.reserve, .lock_ctx = sch, .lock = lockSch, .unlock = unlockSch };
}

/// The scheduler's ledger source: each call resolves the reserve the scheduler has then (none = no accounts).
pub fn sourceOf(sch: *Scheduler) Source {
    return .{ .ctx = sch, .get = schLedger };
}

/// A slot's key in the hot cache's checkout mark: its keep account's handle, unique for the process (OL6); the slot's
/// address only without a reserve, where nothing else is keyed by it.
pub fn slotKey(slot: *const Slot) usize {
    if (!slot.rec.keep.isNone()) return @bitCast(slot.rec.keep);
    return @intFromPtr(slot);
}

/// The slot uses entry `h`'s buffers (a RAM restore by share, or the commit it just handed them to): the entry gives
/// no credit until the loan ends. One loan per entry per slot.
pub fn loanToSlot(sch: *Scheduler, slot: *Slot, h: Handle) void {
    if (h.isNone()) return;
    const l = schLedger(sch) orelse return;
    for (slot.entry_loans) |o| if (o.index == h.index and o.gen == h.gen) return;
    for (&slot.entry_loans) |*o| if (o.isNone()) {
        o.* = h;
        l.loan(h);
        return;
    };
    // No free mark: the entry stays loaned until the slot's cleanup ends them all (the safe direction).
    l.loan(h);
    slot.entry_loans_spilled +|= 1;
}

/// Ends the slot's loan on `h`.
pub fn unloanFromSlot(sch: *Scheduler, slot: *Slot, h: Handle) void {
    for (&slot.entry_loans) |*o| if (o.index == h.index and o.gen == h.gen and !h.isNone()) {
        o.* = .none;
        if (schLedger(sch)) |l| l.unloan(h);
        return;
    };
}

/// The slot's cleanup: every loan it holds ends (its buffers are freed). `loans` is the slot's marks as they were.
pub fn endLoans(sch: *Scheduler, loans: [4]Handle) void {
    const l = schLedger(sch) orelse return;
    for (loans) |h| if (!h.isNone()) l.unloan(h);
}

/// The restore hold of a prompt (D8): the prompt under check and the head of the new-work queue hold the entry they
/// will restore, so new work's eviction skips it; a grow's may still take it. `h` none clears it.
pub fn holdFor(sch: *Scheduler, slot: *Slot, h: Handle) void {
    const l = schLedger(sch) orelse {
        slot.restore_hold = .none;
        return;
    };
    const old = slot.restore_hold;
    if (old.index == h.index and old.gen == h.gen) return;
    if (!old.isNone()) l.setHold(old, false);
    if (!h.isNone()) l.setHold(h, true);
    slot.restore_hold = h;
}

/// `holdFor`, with the reserve's lock already held (a pricer at a decision).
pub fn holdForLocked(rs: *Reserve, slot: *Slot, h: Handle) void {
    const old = slot.restore_hold;
    if (old.index == h.index and old.gen == h.gen) return;
    if (!old.isNone()) rs.setHold(old, false);
    if (!h.isNone()) rs.setHold(h, true);
    slot.restore_hold = h;
}

/// Installs the give-back steps the hot cache owns (2: entries, 3: pending SSD flushes) on the scheduler's reserve.
pub fn install(sch: *Scheduler) void {
    const b = sch.reserve orelse return;
    b.hooks.ctx = sch;
    b.hooks.evict_entries = evictEntries;
    b.hooks.cancel_pending = cancelPending;
}

const reserve_live = @import("reserve_live.zig");
const HotPrefixCache = @import("../cache/prefix_cache.zig").HotPrefixCache;

/// The hot caches of the ready models, read from the registry now. Inference thread only: unloads run here too, so the
/// pointers stay valid for the length of this give-back, and none is kept past it.
fn readyCaches(sch: *Scheduler, out: []*HotPrefixCache) usize {
    var n: usize = 0;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        if (n == out.len) break;
        const entry = entry_ptr.*;
        if (entry.state != .ready) continue;
        const hc = entry.prefix_cache orelse continue;
        out[n] = hc;
        n += 1;
    }
    return n;
}

/// The least recently used entry account the step may take: no loan, no checkout, not a pending holder, and no
/// restore hold unless a grow asks. Caller holds the reserve's lock.
fn pickLocked(rs: *const Reserve, grow: bool, skip: []const Handle) ?Handle {
    var best: ?Handle = null;
    var best_used: u64 = std.math.maxInt(u64);
    const hi = rs.table.high;
    for (0..hi) |i| {
        const idx: u32 = @intCast(i);
        if (!rs.table.isOpen(idx) or rs.table.kindOf(idx) != .entry) continue;
        const f = rs.facts[i];
        if (f.loans > 0 or f.checked_out or f.pending) continue;
        if (f.hold and !grow) continue;
        const h: Handle = .{ .index = idx, .gen = rs.table.slots[i].gen };
        var skipped = false;
        for (skip) |s| if (s.index == h.index and s.gen == h.gen) {
            skipped = true;
            break;
        };
        if (skipped) continue;
        if (f.used < best_used) {
            best_used = f.used;
            best = h;
        }
    }
    return best;
}

/// Give-back step 2: hot-cache entries, least recently used first across every ready model's cache, until the probe
/// fits. An entry under a restore hold goes only for a grow. The eviction closes the entry's account after its
/// buffers are freed (waiting for the stream once when a command buffer still holds one, PC06).
fn evictEntries(ctx: ?*anyopaque, seq_tokens: u64, probe: *reserve_live.Probe, grow: bool) bool {
    _ = seq_tokens;
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    const l = schLedger(sch) orelse return false;
    var caches: [16]*HotPrefixCache = undefined;
    const n = readyCaches(sch, &caches);
    return giveBackEntries(l, caches[0..n], grow, probe, reserve_live.Probe.fitsCb);
}

/// Step 2 over `caches`, against `fits`: the least recently used entry account the step may take (no loan, no
/// checkout, not pending, no hold unless `grow`), evicted from the cache that has it, then `fits` again.
pub fn giveBackEntries(l: Ledger, caches: []const *HotPrefixCache, grow: bool, fits_ctx: ?*anyopaque, fits: *const fn (?*anyopaque) bool) bool {
    var skip: [256]Handle = undefined;
    var n_skip: usize = 0;
    while (true) {
        const victim = blk: {
            l.enter();
            defer l.leave();
            break :blk pickLocked(l.rs, grow, skip[0..n_skip]);
        } orelse return fits(fits_ctx);
        var evicted = false;
        for (caches) |hc| {
            if (hc.evictAccount(victim, "giving back memory to admit work")) {
                evicted = true;
                break;
            }
        }
        if (!evicted) {
            // Not a RAM entry a ready cache may give back now (a twin's, or one a commit has in hand): not again here.
            if (n_skip == skip.len) return fits(fits_ctx);
            skip[n_skip] = victim;
            n_skip += 1;
            continue;
        }
        if (fits(fits_ctx)) return true;
    }
}

/// Give-back step 3 (D6): pending SSD flushes, oldest holder first in each cache, until the probe fits. The RAM entry
/// of the session stays when it exists; only its SSD copy is lost.
fn cancelPending(ctx: ?*anyopaque, probe: *reserve_live.Probe) bool {
    const sch: *Scheduler = @ptrCast(@alignCast(ctx.?));
    var caches: [16]*HotPrefixCache = undefined;
    for (caches[0..readyCaches(sch, &caches)]) |hc| {
        while (hc.cancelOnePending()) {
            if (probe.fits()) return true;
        }
    }
    return probe.fits();
}

/// A foreign account for one SSD tier's staged host bytes, recorded at the writer's own allocation and free sites
/// (`Writer.foreign`), from any thread.
pub const Foreign = struct {
    sch: *Scheduler,
    h: Handle,

    pub fn add(ctx: ?*anyopaque, delta: i64) void {
        const f: *Foreign = @ptrCast(@alignCast(ctx.?));
        const b = f.sch.reserve orelse return;
        f.sch.queue_mu.lockUncancelable(f.sch.io);
        defer f.sch.queue_mu.unlock(f.sch.io);
        b.reserve.foreignAdd(f.h, delta);
    }
};

/// Opens the foreign account of a disk tier's writer; null without a reserve.
pub fn openForeign(sch: *Scheduler) ?*Foreign {
    const b = sch.reserve orelse return null;
    const f = sch.allocator.create(Foreign) catch return null;
    sch.queue_mu.lockUncancelable(sch.io);
    const h = b.reserve.open(.foreign) orelse Handle.none;
    sch.queue_mu.unlock(sch.io);
    f.* = .{ .sch = sch, .h = h };
    return f;
}

pub fn closeForeign(f: *Foreign) void {
    const sch = f.sch;
    if (sch.reserve) |b| {
        sch.queue_mu.lockUncancelable(sch.io);
        _ = b.reserve.close(f.h, .none);
        sch.queue_mu.unlock(sch.io);
    }
    sch.allocator.destroy(f);
}

/// A planned checkout that fell back to a share: the slot's first write copies the shared KV, so the `bytes` its
/// admission left off its persistent class are claimed now, by the checked move with nothing to move (one decision
/// under `queue_mu`). False = refused: the slot's record is as it was.
pub fn claimCheckout(sch: *Scheduler, slot: *Slot, bytes: u64) bool {
    const b = sch.reserve orelse return true;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const c = b.reserve.checkedMove(.check_out, &slot.rec, &.{}, .none, bytes, 0);
    return c.verdict == .start;
}

const Writer = @import("../cache/ssd/writer.zig").Writer;

fn closeForeignFn(ctx: ?*anyopaque) void {
    closeForeign(@ptrCast(@alignCast(ctx.?)));
}

/// Records a disk tier's staged host bytes in a foreign account of their own, at the writer's sites (PC29, PC30).
pub fn attachWriter(sch: *Scheduler, w: *Writer) void {
    const f = openForeign(sch) orelse return;
    w.setForeign(.{ .ctx = f, .add = Foreign.add, .close = closeForeignFn });
}

/// The scheduler ends: no cache or writer keeps reaching its reserve (they may outlive it).
pub fn detachAll(sch: *Scheduler) void {
    var caches: [16]*HotPrefixCache = undefined;
    for (caches[0..readyCachesAny(sch, &caches)]) |hc| {
        if (hc.disk) |*d| if (d.writer) |w| w.setForeign(null);
        hc.ledger_source = .{};
    }
}

/// Every registry cache, whatever its entry's state.
fn readyCachesAny(sch: *Scheduler, out: []*HotPrefixCache) usize {
    var n: usize = 0;
    sch.registry.mutex.lockUncancelable(sch.io);
    defer sch.registry.mutex.unlock(sch.io);
    var it = sch.registry.entries.valueIterator();
    while (it.next()) |entry_ptr| {
        if (n == out.len) break;
        const hc = entry_ptr.*.prefix_cache orelse continue;
        out[n] = hc;
        n += 1;
    }
    return n;
}

/// The bytes no hot-cache budget can count on: the process's, the loaded models' and the foreign accounts', and what
/// is unscoped, read from the recorder now. Live requests' and the hot cache's own accounts are left out, so a budget
/// sized from it neither bills the cache to itself nor shrinks for a prefill that is running (PC32). Null without a
/// reserve.
pub fn baseBytes(sch: *Scheduler) ?u64 {
    const l = schLedger(sch) orelse return null;
    return baseBytesOf(l);
}

pub fn baseBytesOf(l: Ledger) u64 {
    l.enter();
    defer l.leave();
    const rs = l.rs;
    refreshLocked(rs);
    var sum: u64 = 0;
    for (0..rs.table.high) |i| {
        const idx: u32 = @intCast(i);
        if (!rs.table.isOpen(idx)) continue;
        switch (rs.table.kindOf(idx)) {
            .process, .unscoped, .model, .foreign => sum +|= rs.snap[i].held() +| rs.facts[i].foreign,
            else => {},
        }
    }
    return sum;
}
