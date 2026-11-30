//! The reserve: the one owner of what may start beside what, and of who holds which bytes. Every MLX buffer the server
//! holds is in exactly one open account (`accounts.zig`), tagged by MLX's allocator when it is allocated and moved only
//! at a named event; host bytes staged for the GPU are in foreign accounts. The reserve opens and closes accounts,
//! keeps one record per owner of priced work (a slot, a job, a load, a commit copy), two wait queues (grows first,
//! then new work), one decision rule and one refusal rule.
//!
//! The decision rule (design section 2): each owner's footprint is the bytes its accounts hold, plus its priced bytes it
//! does not hold yet, with 5/4 on the estimated part only. New work with priced bytes `c` starts when
//!
//!     Σ footprint + c (5/4 on its estimated part) + the claims queued ahead  ≤  ceiling − pool room
//!
//! A grow counts only the grows queued ahead of it. The machine readings (free RAM, Metal's limits, the pool's size)
//! are the only live inputs; no count of the process's own bytes decides. The price (`price.zig`) says what work costs;
//! the reserve never prices. Every function here runs under the scheduler's `queue_mu`; only `aloneRoom` is read
//! without it. Eviction never runs under `queue_mu`: a check that fits only with the give-back credit returns `.evict`,
//! and the inference thread gives back outside the lock and checks again.

const std = @import("std");
const testing = std.testing;
const accounts = @import("accounts.zig");

pub const Handle = accounts.Handle;
pub const Recorder = accounts.Recorder;
pub const Stat = accounts.Stat;

/// The margin on estimated bytes not held yet: 5/4. Held bytes and exact layout bytes carry none.
pub fn withMargin(bytes: u64) u64 {
    return bytes +| bytes / 4;
}

pub const Kind = enum(u8) { slot, media, vision, embed, load, staging, commit };

/// A slot's place in its life. A non-slot record is `.prompt` while its job runs.
pub const Phase = enum(u8) { idle, prompt, decode, finished };

pub const Queue = enum(u8) { none, grow, new_work };

/// A record's priced terms, bare (no margin inside). Exact terms are layout bytes sized from their shapes (a load's
/// tensor bytes, the engine's own buffers); estimated terms are working sets and unpriced estimates, and only they get
/// the margin.
pub const Terms = struct {
    /// Exact: KV, rings, state, checkpoints, the prompt-end snapshot, the drafter, at their layouts.
    persistent: u64 = 0,
    /// Estimated: an unpriced plugin's persistent estimate.
    estimate: u64 = 0,
    /// Estimated: the prompt's working set, the runtime floor.
    prompt: u64 = 0,
    /// Exact: prompt-phase buffers sized from their shapes (a prompt's attention mask); they end with the prompt class.
    prompt_exact: u64 = 0,
    /// Estimated: the verify copy and the decode working set.
    decode: u64 = 0,
    /// Estimated: a restore's transient, its peak above the bytes it then holds. Ends at `restored`.
    restore: u64 = 0,
    /// Exact claim bytes: a load's tensors, a commit's layout bytes, a grow's old layer during its copy.
    exact: u64 = 0,
    /// Estimated claim bytes: a job's transient, a load's own transient, a staging run.
    claim: u64 = 0,

    pub fn plus(a: Terms, b: Terms) Terms {
        return .{
            .persistent = a.persistent +| b.persistent,
            .estimate = a.estimate +| b.estimate,
            .prompt = a.prompt +| b.prompt,
            .prompt_exact = a.prompt_exact +| b.prompt_exact,
            .decode = a.decode +| b.decode,
            .restore = a.restore +| b.restore,
            .exact = a.exact +| b.exact,
            .claim = a.claim +| b.claim,
        };
    }

    pub fn minus(a: Terms, b: Terms) Terms {
        return .{
            .persistent = a.persistent -| b.persistent,
            .estimate = a.estimate -| b.estimate,
            .prompt = a.prompt -| b.prompt,
            .prompt_exact = a.prompt_exact -| b.prompt_exact,
            .decode = a.decode -| b.decode,
            .restore = a.restore -| b.restore,
            .exact = a.exact -| b.exact,
            .claim = a.claim -| b.claim,
        };
    }

    /// The working-set class that counts at `phase`.
    pub fn work(t: Terms, phase: Phase) u64 {
        return switch (phase) {
            .decode => t.decode,
            .finished => 0,
            .idle, .prompt => @max(t.prompt, t.decode),
        };
    }

    pub fn exactAt(t: Terms, phase: Phase) u64 {
        const prompt: u64 = switch (phase) {
            .idle, .prompt => t.prompt_exact,
            .decode, .finished => 0,
        };
        return t.persistent +| t.exact +| prompt;
    }

    pub fn estimatedAt(t: Terms, phase: Phase) u64 {
        return t.estimate +| t.work(phase) +| t.restore +| t.claim;
    }

    /// The bytes these terms reserve at `phase`, none of them held: exact bare, estimated at 5/4.
    pub fn reserved(t: Terms, phase: Phase) u64 {
        return t.exactAt(phase) +| withMargin(t.estimatedAt(phase));
    }

    pub fn at(t: Terms, phase: Phase) u64 {
        return t.exactAt(phase) +| t.estimatedAt(phase);
    }
};

/// An owner's footprint from its priced terms and its held bytes. `held_exact` are the bytes of the account that holds
/// the exact part (a slot's keep account, a load's model account), `held_est` those of the account that holds the
/// estimated part (a slot's work account, a job's account). Held bytes past one side's price cover the other side's,
/// the exact side first, so the margin stays on estimated bytes as long as any are unheld.
pub const Footprint = struct {
    bytes: u64,
    /// Held past the price: an overrun (an account with a claim holds more than it priced).
    over: u64,
};

pub fn footprintOf(exact_p: u64, est_p: u64, held_exact: u64, held_est: u64) Footprint {
    const held = held_exact +| held_est;
    const priced = exact_p +| est_p;
    if (held >= priced) return .{ .bytes = held, .over = held - priced };
    const cx = @min(held_exact, exact_p);
    const ce = @min(held_est, est_p);
    var spare = (held_exact - cx) + (held_est - ce);
    var ux = exact_p - cx;
    var ue = est_p - ce;
    const sx = @min(spare, ux);
    ux -= sx;
    spare -= sx;
    ue -= @min(spare, ue);
    return .{ .bytes = held +| ux +| withMargin(ue), .over = 0 };
}

/// A granted claim: the owner runs on it once (`consume`) or gives it back (`cancel`) on every exit path. A record keeps
/// at most one; a token never outlives its record.
pub const Token = struct {
    seq: u64 = 0,

    pub fn live(t: Token) bool {
        return t.seq != 0;
    }
};

/// How a waiting claim is priced: again at its grant, from the facts then (A17), not from a figure stored at its wait.
pub const Pricer = struct {
    ctx: ?*anyopaque = null,
    price: *const fn (ctx: ?*anyopaque) Terms,
};

pub const Record = struct {
    kind: Kind = .slot,
    phase: Phase = .idle,
    terms: Terms = .{},
    /// The account that holds the record's exact part (a slot's keep, a load's model account), and the one that holds
    /// its estimated part (a slot's work account, a job's account). Either may be none.
    keep: Handle = .none,
    work: Handle = .none,
    /// A decoding slot's model step account: the slot's decode class is priced against the step account's bytes.
    step: Handle = .none,
    /// A queued entry, priced at its grant through `pricer` (or `entry` when it has none). In no record until then.
    entry: Terms = .{},
    pricer: ?Pricer = null,
    queue: Queue = .none,
    /// The reserve refused this record's queued entry; the owner reads it and ends (a grow: `length`).
    refused: bool = false,
    /// The grant of this record's queued entry, and the terms it moved in (taken out again on `cancelGrant`).
    token: Token = .{},
    granted_terms: Terms = .{},
    /// Arrival order of the record's queued entry; the newest grow is the one refused.
    seq: u64 = 0,
    /// The arrival order at the record's admission: the entries queued before it (`seq` below this) are the claims
    /// queued ahead of a claim it makes while it runs (`checkedMove`).
    admitted_seq: u64 = 0,
    linked: bool = false,
    next: ?*Record = null,
    prev: ?*Record = null,
    qnext: ?*Record = null,
    /// The footprint and held bytes at the last decision (for logs and tests).
    last_footprint: u64 = 0,
    last_held: u64 = 0,

    /// Whether the record will free bytes without any grant: a running slot with no queued entry, a finished
    /// slot, or a running job.
    pub fn endsOnItsOwn(r: *const Record) bool {
        if (r.queue != .none) return false;
        return switch (r.kind) {
            .slot => r.phase != .idle,
            .media, .vision, .embed => r.phase == .prompt,
            .load, .staging, .commit => false,
        };
    }

    /// What the record reserves beyond what it holds, at its last decision: its footprint less its held bytes.
    pub fn unreserved(r: *const Record) u64 {
        return r.last_footprint -| r.last_held;
    }
};

/// What the machine says, read once per decision: the only live inputs.
pub const Live = struct {
    /// `max(min(working-set limit, free RAM + every account's bytes), wired floor)`.
    ceiling: u64 = 0,
    /// How much MLX's pool of freed buffers may still grow under the engine's limit.
    pool_room: u64 = 0,
    /// MLX's active memory, for the reconciliation alarm only: it equals the recorded sum.
    active: u64 = 0,

    pub fn room(l: Live) u64 {
        return l.ceiling -| l.pool_room;
    }
};

/// The reserve's view of the machine. `read` reads the machine given every account's bytes (the ceiling adds them back
/// to free RAM); `recorder` is MLX's allocator in the engine and `accounts.Fake` in tests.
pub const Env = struct {
    ctx: ?*anyopaque = null,
    read: *const fn (ctx: ?*anyopaque, recorded: u64) Live,
    recorder: Recorder,
};

pub const Verdict = enum {
    /// The need fits the room: start.
    start,
    /// The need fits only with the give-back credit: give back outside `queue_mu`, then check again.
    evict,
    /// Join the queue.
    wait,
};

/// The answer to one check: the verdict and the need it was read against.
pub const Check = struct { verdict: Verdict, need: u64 };

/// What a check asks for.
pub const Ask = enum {
    /// A decode grow: counts the grow entries ahead only, and may take entries under a restore hold.
    grow,
    /// New work: counts every grow entry and the new-work entries ahead.
    new_work,
    /// A claim by a running record (a commit copy): counts the records only.
    running,
};

/// The give-back credit of one decision, by step of the give-back order (section 5).
pub const Credit = struct {
    /// Hot-cache entries with no loan, no restore hold and no checkout.
    entries: u64 = 0,
    /// Entries under a restore hold: a grow may take them, new work may not.
    held_entries: u64 = 0,
    /// Pending SSD holders (D6).
    pending: u64 = 0,
    /// Idle models with no lease (D7).
    models: u64 = 0,

    pub fn total(c: Credit, ask: Ask) u64 {
        const held: u64 = if (ask == .grow) c.held_entries else 0;
        return c.entries +| held +| c.pending +| c.models;
    }
};

/// Per-account facts the reserve keeps beside the recorder's figures.
pub const AccountFacts = struct {
    /// Entry: borrowers using its buffers; the entry gives no credit while any.
    loans: u16 = 0,
    /// Entry: a waiting prompt will restore it (D8).
    hold: bool = false,
    /// Entry: its buffers are checked out to a slot.
    checked_out: bool = false,
    /// Entry: a pending SSD holder (a session waiting for its flush).
    pending: bool = false,
    /// Model: users still running on it; teardown waits for zero.
    leases: u16 = 0,
    /// Model: loaded and idle, so the reserve may unload it (D7).
    idle: bool = false,
    /// Foreign: the bytes its sites recorded (outside MLX's allocator).
    foreign: u64 = 0,
    /// Order of last use, for least-recently-used give-back.
    used: u64 = 0,
};

const Fifo = struct {
    head: ?*Record = null,
    tail: ?*Record = null,

    fn push(q: *Fifo, r: *Record) void {
        r.qnext = null;
        if (q.tail) |t| t.qnext = r else q.head = r;
        q.tail = r;
    }

    fn remove(q: *Fifo, r: *Record) void {
        var prev: ?*Record = null;
        var it = q.head;
        while (it) |cur| : (it = cur.qnext) {
            if (cur == r) {
                if (prev) |p| p.qnext = cur.qnext else q.head = cur.qnext;
                if (q.tail == cur) q.tail = prev;
                cur.qnext = null;
                return;
            }
            prev = cur;
        }
    }
};

/// The phase an entry's terms count at: a grow joins a decoding record; new work starts its prompt.
fn entryPhase(r: *const Record) Phase {
    return if (r.queue == .grow) .decode else .prompt;
}

/// A queued entry's terms now: priced again from the current facts, or its stored terms.
fn entryTerms(r: *const Record) Terms {
    if (r.pricer) |p| return p.price(p.ctx);
    return r.entry;
}

pub const Reserve = struct {
    env: Env,
    table: accounts.Table = accounts.Table.init(),
    facts: [accounts.max_accounts]AccountFacts = @splat(.{}),
    records: ?*Record = null,
    grows: Fifo = .{},
    new_work: Fifo = .{},
    seq: u64 = 0,
    clock: u64 = 0,
    /// The recorder's figures at the last decision.
    snap: [accounts.max_accounts]Stat = @splat(.{}),
    /// Σ over every account of its held bytes at the last decision (MLX's buffers and the foreign bytes).
    recorded: u64 = 0,
    /// What a request can have if it runs alone, at the last decision. The connection thread reads it without `queue_mu`.
    alone_room: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),
    /// Overrun alarms raised (an account holding more than its claim), and the bytes of the last one.
    overruns: u64 = 0,
    last_overrun: u64 = 0,
    /// Reconciliation alarms: the recorded MLX bytes differed from MLX's active memory.
    reconcile_alarms: u64 = 0,

    pub fn init(env: Env) Reserve {
        return .{ .env = env };
    }

    // ── accounts ──

    /// Opens an account of `kind`. Null when every recorder slot is open.
    pub fn open(self: *Reserve, kind: accounts.Kind) ?Handle {
        const h = self.table.open(kind) orelse return null;
        self.facts[h.index] = .{};
        self.clock += 1;
        self.facts[h.index].used = self.clock;
        return h;
    }

    /// Closes `h`: its remaining buffers move to `heir` (none = unscoped, where they still count and raise the alarm),
    /// and every handle to it stops resolving. Returns the bytes that moved to the heir.
    pub fn close(self: *Reserve, h: Handle, heir: Handle) u64 {
        const i = self.table.resolve(h) orelse return 0;
        const to = self.table.resolve(heir) orelse accounts.unscoped;
        const moved = self.env.recorder.close(i, to);
        if (self.facts[i].foreign > 0 and to != accounts.unscoped) self.facts[to].foreign +|= self.facts[i].foreign;
        self.facts[i] = .{};
        _ = self.table.close(h);
        return moved;
    }

    pub fn resolve(self: *const Reserve, h: Handle) ?u32 {
        return self.table.resolve(h);
    }

    pub fn factsOf(self: *Reserve, h: Handle) ?*AccountFacts {
        const i = self.table.resolve(h) orelse return null;
        return &self.facts[i];
    }

    /// A named move of the buffers behind `arrays` from wherever they are to `to`. Returns the moved bytes.
    pub fn move(self: *Reserve, _: accounts.Move, arrays: []const Recorder.Array, to: Handle) u64 {
        const i = self.table.resolve(to) orelse return 0;
        return self.env.recorder.moveArrays(arrays, i);
    }

    /// A named move of the buffers behind `arrays` that are in account `from` to `to`; a buffer in any other account
    /// stays where it is. Returns the moved bytes.
    pub fn moveFrom(self: *Reserve, _: accounts.Move, arrays: []const Recorder.Array, from: Handle, to: Handle) u64 {
        const fi = self.table.resolve(from) orelse return 0;
        const ti = self.table.resolve(to) orelse return 0;
        if (fi == ti) return 0;
        const rec = self.env.recorder;
        var buf: [256]Recorder.Array = undefined;
        var n: usize = 0;
        var moved: u64 = 0;
        for (arrays) |a| {
            if (a == null or rec.owner(a) != fi) continue;
            buf[n] = a;
            n += 1;
            if (n == buf.len) {
                moved +|= rec.moveArrays(buf[0..n], ti);
                n = 0;
            }
        }
        if (n > 0) moved +|= rec.moveArrays(buf[0..n], ti);
        return moved;
    }

    /// What a checked move decided.
    pub const MoveCheck = struct {
        /// `start`: the bytes and the claim moved. `refused`: nothing moved and the record's terms are as they were.
        verdict: enum { start, refused },
        need: u64,
        moved: u64 = 0,
    };

    /// The checked move (the checkout's): the buffers behind `arrays` in account `from` move to `r`'s keep account, and `claim` (exact bytes: the persistent class the record's admission left off for them) joins
    /// `r`'s record, in one decision checked like an admission:
    ///
    ///     Σ footprint + c + the claims queued ahead of `r`  ≤  ceiling − pool room
    ///
    /// where `c` is the claim beyond what the move brings held (the footprint is the record's after the move): `moving`
    /// is the priced figure of the bytes the move takes (at most what `from` holds), 0 when nothing moves (a planned checkout that fell back to a share claims
    /// the copy its first write makes). The claims queued ahead of a running record are the entries that arrived before
    /// its admission. On refusal nothing moves. Caller holds `queue_mu`, once, for the whole decision.
    pub fn checkedMove(self: *Reserve, m: accounts.Move, r: *Record, arrays: []const Recorder.Array, from: Handle, claim: u64, moving: u64) MoveCheck {
        const live = self.read();
        const brought = @min(moving, self.heldIdx(from));
        // Σ footprint after the move: the record's unheld bytes with the claim in its terms and the brought bytes in its
        // keep account, in place of its unheld bytes now; the brought bytes stay in the recorded sum (they change
        // account only).
        const now: u64 = if (r.linked) self.unheldWith(r, .{}, 0) else 0;
        const after = self.unheldWith(r, .{ .persistent = claim }, brought);
        const n = (self.footprints() -| now) +| after +| self.queuedBefore(r.admitted_seq);
        if (n > live.room()) return .{ .verdict = .refused, .need = n };
        const moved = if (arrays.len > 0) self.moveFrom(m, arrays, from, r.keep) else 0;
        self.admit(r, .{ .persistent = claim }, r.phase);
        return .{ .verdict = .start, .need = n, .moved = moved };
    }

    /// `r`'s priced bytes it does not hold, at the last reading, with `add` in its terms and `keep_plus` more bytes in
    /// its keep account (the part of `footprint` beyond its held bytes).
    fn unheldWith(self: *const Reserve, r: *const Record, add: Terms, keep_plus: u64) u64 {
        const t = r.terms.plus(add);
        var est = t.estimatedAt(r.phase);
        if (r.phase == .decode and self.table.resolve(r.step) != null) est -|= t.decode;
        const hx = self.heldIdx(r.keep) +| keep_plus;
        const he = self.heldIdx(r.work);
        return footprintOf(t.exactAt(r.phase), est, hx, he).bytes -| (hx +| he);
    }

    /// The record whose keep account is `keep`, if one is linked.
    pub fn recordOfKeep(self: *const Reserve, keep: Handle) ?*Record {
        const i = self.table.resolve(keep) orelse return null;
        var it = self.records;
        while (it) |r| : (it = r.next) if (r.keep.index == i and r.keep.gen == keep.gen) return r;
        return null;
    }

    /// The reserved terms of every queued entry, both queues, that arrived before `seq`.
    pub fn queuedBefore(self: *const Reserve, seq_: u64) u64 {
        var sum: u64 = 0;
        for ([_]*const Fifo{ &self.grows, &self.new_work }) |q| {
            var it = q.head;
            while (it) |cur| : (it = cur.qnext) if (cur.seq < seq_) {
                sum +|= entryTerms(cur).reserved(entryPhase(cur));
            };
        }
        return sum;
    }

    /// A foreign account's sites record their host bytes (`delta` > 0 allocated, < 0 freed).
    pub fn foreignAdd(self: *Reserve, h: Handle, delta: i64) void {
        const i = self.table.resolve(h) orelse return;
        const f = &self.facts[i];
        f.foreign = if (delta >= 0) f.foreign +| @as(u64, @intCast(delta)) else f.foreign -| @as(u64, @intCast(-delta));
    }

    pub fn touch(self: *Reserve, h: Handle) void {
        const i = self.table.resolve(h) orelse return;
        self.clock += 1;
        self.facts[i].used = self.clock;
    }

    /// The bytes an open account holds at the last decision (its foreign bytes for a foreign account).
    pub fn heldOf(self: *const Reserve, h: Handle) u64 {
        const i = self.table.resolve(h) orelse return 0;
        return self.snap[i].held() +| self.facts[i].foreign;
    }

    /// Reads the recorder now (for a synchronize-point check or a test).
    pub fn heldNow(self: *Reserve, h: Handle) u64 {
        const i = self.table.resolve(h) orelse return 0;
        var one: [accounts.max_accounts]Stat = undefined;
        const n = self.table.high;
        self.env.recorder.snapshot(one[0..n]);
        return one[i].held() +| self.facts[i].foreign;
    }

    /// A synchronize point: a work or step account must be empty. If it is not, the leftover moves to unscoped (where
    /// it still counts) and the alarm is raised. Returns the leftover bytes.
    pub fn checkEmpty(self: *Reserve, h: Handle) u64 {
        const i = self.table.resolve(h) orelse return 0;
        const left = self.heldNow(h);
        if (left == 0) return 0;
        _ = self.env.recorder.close(i, accounts.unscoped);
        return left;
    }

    // ── records ──

    fn link(self: *Reserve, r: *Record) void {
        if (r.linked) return;
        r.linked = true;
        r.prev = null;
        r.next = self.records;
        if (self.records) |h| h.prev = r;
        self.records = r;
    }

    fn unlink(self: *Reserve, r: *Record) void {
        if (!r.linked) return;
        if (r.prev) |p| p.next = r.next else self.records = r.next;
        if (r.next) |n| n.prev = r.prev;
        r.next = null;
        r.prev = null;
        r.linked = false;
    }

    fn fifo(self: *Reserve, q: Queue) *Fifo {
        return switch (q) {
            .grow => &self.grows,
            .new_work, .none => &self.new_work,
        };
    }

    /// One reading: the recorder's figures for every account, then the machine. Publishes `aloneRoom`.
    pub fn read(self: *Reserve) Live {
        const t0 = @import("prof.zig").start();
        defer @import("prof.zig").stop(.read, t0);
        const n = self.table.high;
        self.env.recorder.snapshot(self.snap[0..n]);
        var mlx_bytes: u64 = 0;
        var foreign: u64 = 0;
        for (self.snap[0..n], self.facts[0..n]) |s, f| {
            mlx_bytes +|= s.held();
            foreign +|= f.foreign;
        }
        self.recorded = mlx_bytes +| foreign;
        const live = self.env.read(self.env.ctx, self.recorded);
        if (live.active != 0 and live.active != mlx_bytes) self.reconcile_alarms += 1;
        self.alone_room.store(self.aloneRoomOf(live), .release);
        _ = self.footprints();
        return live;
    }

    /// The bytes that stay whatever the reserve gives back: the process and unscoped accounts, every model with a lease
    /// or not idle, the foreign accounts, the entries no give-back may take, and every running record's footprint.
    fn fixedBytes(self: *const Reserve) u64 {
        const n = self.table.high;
        var sum: u64 = 0;
        for (0..n) |i| {
            if (!self.table.isOpen(@intCast(i))) continue;
            const f = self.facts[i];
            const b = self.snap[i].held() +| f.foreign;
            switch (self.table.kindOf(@intCast(i))) {
                .process, .unscoped, .foreign => sum +|= b,
                .model => if (f.leases > 0 or !f.idle) {
                    sum +|= b;
                },
                .entry => if (f.loans > 0 or f.checked_out) {
                    sum +|= b;
                },
                else => {},
            }
        }
        return sum;
    }

    /// `room` less what stays when every record but the asker and every entry and idle model went.
    fn aloneRoomOf(self: *const Reserve, live: Live) u64 {
        return live.room() -| self.fixedBytes();
    }

    pub fn aloneRoom(self: *const Reserve) u64 {
        return self.alone_room.load(.acquire);
    }

    /// The give-back credit at the last reading.
    pub fn credit(self: *const Reserve) Credit {
        const n = self.table.high;
        var c: Credit = .{};
        for (0..n) |i| {
            if (!self.table.isOpen(@intCast(i))) continue;
            const f = self.facts[i];
            const b = self.snap[i].held();
            switch (self.table.kindOf(@intCast(i))) {
                .entry => {
                    if (f.loans > 0 or f.checked_out) continue;
                    if (f.pending) c.pending +|= b else if (f.hold) c.held_entries +|= b else c.entries +|= b;
                },
                .model => if (f.idle and f.leases == 0) {
                    c.models +|= b;
                },
                else => {},
            }
        }
        return c;
    }

    fn heldIdx(self: *const Reserve, h: Handle) u64 {
        const i = self.table.resolve(h) orelse return 0;
        return self.snap[i].held() +| self.facts[i].foreign;
    }

    /// A record's footprint at the last reading. A decoding slot with a step account leaves its decode class to the
    /// step account's footprint (`stepExtra`).
    pub fn footprint(self: *const Reserve, r: *const Record) Footprint {
        var est = r.terms.estimatedAt(r.phase);
        if (r.phase == .decode and self.table.resolve(r.step) != null) est -|= r.terms.decode;
        return footprintOf(r.terms.exactAt(r.phase), est, self.heldIdx(r.keep), self.heldIdx(r.work));
    }

    /// Each step account's priced bytes not held: the decode classes of its decoding slots, less the step's bytes, at
    /// 5/4 (the step's bytes are in `recorded`).
    fn stepExtra(self: *const Reserve) u64 {
        // One sum per step account (one per loaded model), gathered in one walk of the records.
        var idx: [64]u32 = undefined;
        var priced: [64]u64 = undefined;
        var n: usize = 0;
        var overflow: u64 = 0;
        var it = self.records;
        while (it) |r| : (it = r.next) {
            if (r.phase != .decode) continue;
            const i = self.table.resolve(r.step) orelse continue;
            const k = std.mem.indexOfScalar(u32, idx[0..n], i) orelse blk: {
                if (n == idx.len) {
                    // More step accounts than slots here: count the decode class unheld, the safe side.
                    overflow +|= withMargin(r.terms.decode);
                    continue;
                }
                idx[n] = i;
                priced[n] = 0;
                n += 1;
                break :blk n - 1;
            };
            priced[k] +|= r.terms.decode;
        }
        var extra = overflow;
        for (idx[0..n], priced[0..n]) |i, p| extra +|= withMargin(p -| (self.snap[i].held() +| self.facts[i].foreign));
        return extra;
    }

    /// Σ footprint at the last reading: every account's bytes, plus each record's priced bytes it does not hold yet.
    /// Raises the overrun alarm for each record holding more than it priced.
    fn footprints(self: *Reserve) u64 {
        var sum = self.recorded;
        var it = self.records;
        while (it) |r| : (it = r.next) {
            const fp = self.footprint(r);
            const held = self.heldIdx(r.keep) +| self.heldIdx(r.work);
            r.last_footprint = fp.bytes;
            r.last_held = held;
            if (fp.over > 0 and r.terms.at(r.phase) > 0) {
                self.overruns += 1;
                self.last_overrun = fp.over;
            }
            sum +|= fp.bytes -| held;
        }
        return sum +| self.stepExtra();
    }

    fn queuedAhead(q: *const Fifo, upto: ?*const Record) u64 {
        var sum: u64 = 0;
        var it = q.head;
        while (it) |cur| : (it = cur.qnext) {
            if (upto != null and cur == upto.?) break;
            sum +|= entryTerms(cur).reserved(entryPhase(cur));
        }
        return sum;
    }

    /// The one decision rule's left side. `add` is what the owner asks for now, at `phase`; the accounts' bytes come
    /// from the last `read`. `owner`'s own footprint counts once: its current terms are in it, `add` beside it.
    pub fn need(self: *Reserve, owner: ?*const Record, add: Terms, phase: Phase, ask: Ask) u64 {
        var n = self.footprints() +| add.reserved(phase);
        switch (ask) {
            .grow => n +|= queuedAhead(&self.grows, owner),
            .new_work => n +|= queuedAhead(&self.grows, null) +| queuedAhead(&self.new_work, owner),
            .running => {},
        }
        return n;
    }

    /// One check: reads the accounts and the machine, then compares the need with the room and the give-back credit.
    pub fn check(self: *Reserve, owner: ?*const Record, add: Terms, phase: Phase, ask: Ask) Check {
        const live = self.read();
        const n = self.need(owner, add, phase, ask);
        return .{ .verdict = verdictOf(n, live, self.credit().total(ask)), .need = n };
    }

    /// A fresh check of `owner`'s ask (after a give-back): the freed bytes left the accounts it reads.
    pub fn fitsAgain(self: *Reserve, owner: ?*const Record, add: Terms, phase: Phase, ask: Ask) bool {
        const live = self.read();
        return self.need(owner, add, phase, ask) <= live.room();
    }

    /// Whether `own` could ever fit: with every record and every give-back gone, by the last reading.
    pub fn fitsAlone(self: *const Reserve, own: Terms, phase: Phase) bool {
        return own.reserved(phase) <= self.aloneRoom();
    }

    /// The check passed: the owner's new terms join its record.
    pub fn admit(self: *Reserve, r: *Record, add: Terms, phase: Phase) void {
        // Admitted now: every entry queued so far arrived before it.
        if (!r.linked) r.admitted_seq = self.seq +| 1;
        r.terms = r.terms.plus(add);
        if (@intFromEnum(phase) > @intFromEnum(r.phase)) r.phase = phase;
        r.refused = false;
        self.link(r);
    }

    /// The check did not pass: the owner waits in its queue, in no record, priced again at its grant through `pricer`
    /// (or at `add`). One entry per record: a second wait while queued does nothing.
    pub fn wait(self: *Reserve, r: *Record, add: Terms, q: Queue) void {
        self.waitPriced(r, add, null, q);
    }

    pub fn waitPriced(self: *Reserve, r: *Record, add: Terms, pricer: ?Pricer, q: Queue) void {
        std.debug.assert(q != .none);
        self.link(r);
        if (r.queue != .none) return;
        r.entry = add;
        r.pricer = pricer;
        r.queue = q;
        r.refused = false;
        self.seq += 1;
        r.seq = self.seq;
        self.fifo(q).push(r);
    }

    /// Takes `r` out of its queue, its entry dropped.
    pub fn unqueue(self: *Reserve, r: *Record) void {
        if (r.queue == .none) return;
        self.fifo(r.queue).remove(r);
        r.queue = .none;
        r.entry = .{};
        r.pricer = null;
    }

    /// The prompt class stops counting (a slot starts decoding).
    pub fn enterDecode(_: *Reserve, r: *Record) void {
        r.phase = .decode;
        r.terms.prompt = 0;
        r.terms.prompt_exact = 0;
        r.terms.restore = 0;
    }

    /// A restore returned: its transient ends.
    pub fn restored(_: *Reserve, r: *Record) void {
        r.terms.restore = 0;
    }

    /// Estimated claim bytes leave the record (the job or the copy ended).
    pub fn endClaim(_: *Reserve, r: *Record, bytes: u64) void {
        r.terms.claim -|= bytes;
    }

    /// Exact claim bytes leave the record.
    pub fn endExact(_: *Reserve, r: *Record, bytes: u64) void {
        r.terms.exact -|= bytes;
    }

    /// The slot finished or its client cancelled: its classes stop counting and its queued entry and grant go. Its
    /// accounts keep what they hold until they close. Changes counts only, so the connection thread may call it.
    pub fn finish(self: *Reserve, r: *Record) void {
        self.unqueue(r);
        self.cancelGrant(r);
        if (r.kind == .slot) r.phase = .finished;
        r.terms = .{ .claim = r.terms.claim, .exact = r.terms.exact };
    }

    /// The record goes: the slot's cleanup drain, or the end of a non-slot job. Its grant, if any, goes with it.
    pub fn release(self: *Reserve, r: *Record) void {
        self.unqueue(r);
        self.cancelGrant(r);
        self.unlink(r);
        const kind = r.kind;
        const keep = r.keep;
        const work = r.work;
        const step = r.step;
        r.* = .{ .kind = kind, .keep = keep, .work = work, .step = step };
    }

    /// The oldest entry the reserve would grant now: the grow queue first, then new work (D15). Null when the head
    /// of the queue it reaches does not fit even with the give-back credit, or no entry waits. The head is priced again.
    pub fn nextGrant(self: *Reserve) ?struct { record: *Record, check: Check } {
        const head = self.grows.head orelse self.new_work.head orelse return null;
        if (head.queue == .new_work and self.grows.head != null) return null;
        const live = self.read();
        const ask: Ask = if (head.queue == .grow) .grow else .new_work;
        const n = self.need(head, entryTerms(head), entryPhase(head), ask);
        const v = verdictOf(n, live, self.credit().total(ask));
        if (v == .wait) return null;
        return .{ .record = head, .check = .{ .verdict = v, .need = n } };
    }

    /// Moves the queued entry, priced now, into its record and gives the owner a token for it.
    pub fn grant(self: *Reserve, r: *Record) void {
        const add = entryTerms(r);
        const phase = entryPhase(r);
        // New work is admitted at its entry's arrival: the entries queued before it are ahead of it.
        if (r.queue == .new_work) r.admitted_seq = r.seq;
        self.unqueue(r);
        self.admit(r, add, phase);
        self.seq += 1;
        r.token = .{ .seq = self.seq };
        r.granted_terms = add;
    }

    /// The owner runs on its grant: the token is spent, the terms stay.
    pub fn consume(_: *Reserve, r: *Record) bool {
        if (!r.token.live()) return false;
        r.token = .{};
        r.granted_terms = .{};
        return true;
    }

    /// The owner gives its unused grant back (a failure before it ran): the granted terms leave its record.
    pub fn cancelGrant(_: *Reserve, r: *Record) void {
        if (!r.token.live()) return;
        r.terms = r.terms.minus(r.granted_terms);
        r.token = .{};
        r.granted_terms = .{};
    }

    /// The refusal rule, after the grants of a pass. When the oldest grow does not fit and no record will end on its
    /// own, the newest grow is refused. When the oldest new work cannot fit even alone, or no record will end on its
    /// own to make room for it, it is refused. Returns the refused record, or null; the caller ends it and asks again.
    pub fn refuseOne(self: *Reserve) ?*Record {
        if (self.grows.head != null) {
            if (self.anyEndsOnItsOwn()) return null;
            var newest = self.grows.head.?;
            var it = self.grows.head;
            while (it) |r| : (it = r.qnext) if (r.seq > newest.seq) {
                newest = r;
            };
            self.unqueue(newest);
            newest.refused = true;
            return newest;
        }
        const head = self.new_work.head orelse return null;
        _ = self.read();
        if (self.fitsAlone(entryTerms(head).plus(head.terms), .prompt) and self.anyEndsOnItsOwn()) return null;
        self.unqueue(head);
        head.refused = true;
        return head;
    }

    fn anyEndsOnItsOwn(self: *const Reserve) bool {
        var it = self.records;
        while (it) |r| : (it = r.next) if (r.endsOnItsOwn()) return true;
        return false;
    }

    // ── entries, loans, holds, leases ──

    /// A borrower uses the entry's buffers: the entry gives no credit until the loan ends.
    pub fn loan(self: *Reserve, entry: Handle) void {
        if (self.factsOf(entry)) |f| f.loans +|= 1;
    }

    pub fn unloan(self: *Reserve, entry: Handle) void {
        if (self.factsOf(entry)) |f| f.loans -|= 1;
    }

    /// A waiting prompt will restore the entry: eviction for new work skips it (D8).
    pub fn setHold(self: *Reserve, entry: Handle, on: bool) void {
        if (self.factsOf(entry)) |f| f.hold = on;
    }

    pub fn setCheckedOut(self: *Reserve, entry: Handle, on: bool) void {
        if (self.factsOf(entry)) |f| f.checked_out = on;
    }

    pub fn setPending(self: *Reserve, entry: Handle, on: bool) void {
        if (self.factsOf(entry)) |f| f.pending = on;
    }

    /// A user starts running on the model (a slot, a media job): its teardown waits for zero leases.
    pub fn lease(self: *Reserve, model: Handle) bool {
        const f = self.factsOf(model) orelse return false;
        f.leases +|= 1;
        return true;
    }

    pub fn unlease(self: *Reserve, model: Handle) void {
        if (self.factsOf(model)) |f| f.leases -|= 1;
    }

    pub fn leases(self: *Reserve, model: Handle) u16 {
        const f = self.factsOf(model) orelse return 0;
        return f.leases;
    }

    pub fn setIdle(self: *Reserve, model: Handle, on: bool) void {
        if (self.factsOf(model)) |f| f.idle = on;
    }

    /// Every open account of `kind`, oldest use first (the give-back order's least recently used).
    pub fn lruOf(self: *const Reserve, kind: accounts.Kind, out: []Handle) usize {
        var n: usize = 0;
        const hi = self.table.high;
        for (0..hi) |i| {
            if (!self.table.isOpen(@intCast(i)) or self.table.kindOf(@intCast(i)) != kind) continue;
            if (n == out.len) break;
            out[n] = .{ .index = @intCast(i), .gen = self.table.slots[i].gen };
            n += 1;
        }
        const Ctx = struct {
            rs: *const Reserve,
            fn less(c: @This(), a: Handle, b: Handle) bool {
                return c.rs.facts[a.index].used < c.rs.facts[b.index].used;
            }
        };
        std.mem.sort(Handle, out[0..n], Ctx{ .rs = self }, Ctx.less);
        return n;
    }
};

pub fn verdictOf(n: u64, live: Live, credit: u64) Verdict {
    const room = live.room();
    if (n <= room) return .start;
    if (n <= room +| credit) return .evict;
    return .wait;
}

// ── tests ──

const gib: u64 = 1 << 30;

/// A reserve over the fake recorder and a fixed machine reading.
pub const Fixture = struct {
    fake: accounts.Fake,
    ceiling: u64 = 100 * gib,
    pool_room: u64 = 0,

    pub fn init(ceiling: u64) Fixture {
        return .{ .fake = accounts.Fake.init(testing.allocator), .ceiling = ceiling };
    }

    pub fn deinit(f: *Fixture) void {
        f.fake.deinit();
    }

    fn readFn(ctx: ?*anyopaque, _: u64) Live {
        const f: *Fixture = @ptrCast(@alignCast(ctx.?));
        return .{ .ceiling = f.ceiling, .pool_room = f.pool_room, .active = f.fake.activeBytes() };
    }

    pub fn reserve(f: *Fixture) Reserve {
        return .init(.{ .ctx = f, .read = readFn, .recorder = f.fake.recorder() });
    }

    /// `bytes` allocated in account `h` (as one buffer); returns the buffer id.
    pub fn allocIn(f: *Fixture, h: Handle, bytes: u64) usize {
        const prev = f.fake.scope;
        f.fake.scope = h.index;
        defer f.fake.scope = prev;
        return f.fake.alloc(bytes) catch unreachable;
    }
};

test "reserve core: footprint: the margin applies once, to estimated bytes not held; held and exact bytes carry none" {
    // 8 GiB of exact KV and 4 GiB of estimated working set, nothing held.
    try testing.expectEqual(8 * gib + withMargin(4 * gib), footprintOf(8 * gib, 4 * gib, 0, 0).bytes);
    // Half the KV held: no margin on it either way.
    try testing.expectEqual(4 * gib + 4 * gib + withMargin(4 * gib), footprintOf(8 * gib, 4 * gib, 4 * gib, 0).bytes);
    // The working set allocated: its bytes are held, no margin on them.
    try testing.expectEqual(4 * gib + 4 * gib + 4 * gib, footprintOf(8 * gib, 4 * gib, 4 * gib, 4 * gib).bytes);
    // Held past the price: the footprint is the held bytes, and the overrun shows.
    const over = footprintOf(8 * gib, 4 * gib, 10 * gib, 4 * gib);
    try testing.expectEqual(14 * gib, over.bytes);
    try testing.expectEqual(2 * gib, over.over);
    // Spare bytes on the estimated side cover the exact side: 6 held, the 2 exact bytes still unheld bare.
    try testing.expectEqual(6 * gib + 2 * gib, footprintOf(4 * gib, 4 * gib, 0, 6 * gib).bytes);
    // Spare exact-side bytes then cover the estimated side: 5 held, 3 estimated bytes unheld at 5/4.
    try testing.expectEqual(5 * gib + withMargin(3 * gib), footprintOf(2 * gib, 6 * gib, 4 * gib, 1 * gib).bytes);
}

test "reserve core: need: the accounts' bytes, every record's unheld priced bytes, and the queues by ask" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const ka = rs.open(.keep).?;
    var a: Record = .{ .keep = ka };
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    _ = f.allocIn(ka, 4 * gib);
    var b: Record = .{};
    var c: Record = .{};
    rs.wait(&b, .{ .persistent = 3 * gib }, .grow);
    rs.wait(&c, .{ .prompt = 4 * gib }, .new_work);
    _ = rs.read();
    // A's 4 GiB held plus its 6 GiB unheld exact bytes; the grow ahead; c's estimated 4 GiB at 5/4.
    var d: Record = .{};
    try testing.expectEqual(10 * gib + 1 * gib + 3 * gib + withMargin(4 * gib), rs.need(&d, .{ .persistent = 1 * gib }, .prompt, .new_work));
    try testing.expectEqual(10 * gib + 2 * gib, rs.need(&b, .{ .persistent = 2 * gib }, .decode, .grow));
    try testing.expectEqual(10 * gib + 1 * gib, rs.need(&a, .{ .exact = 1 * gib }, .decode, .running));
}

test "reserve core: check: start, evict with the give-back credit, wait past it" {
    var f = Fixture.init(40 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const e = rs.open(.entry).?;
    _ = f.allocIn(e, 8 * gib);
    const p = rs.open(.process).?;
    _ = f.allocIn(p, 12 * gib);
    var r: Record = .{};
    // 20 GiB held of 40: 16 more start, 24 need the entry evicted, 30 wait.
    try testing.expectEqual(Verdict.start, rs.check(&r, .{ .persistent = 16 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.evict, rs.check(&r, .{ .persistent = 24 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.wait, rs.check(&r, .{ .persistent = 30 * gib }, .prompt, .new_work).verdict);
    // A loaned entry gives no credit.
    rs.loan(e);
    try testing.expectEqual(Verdict.wait, rs.check(&r, .{ .persistent = 24 * gib }, .prompt, .new_work).verdict);
}

test "reserve core: room: the pool's room comes off the ceiling; foreign bytes count once, as an account" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    f.pool_room = 6 * gib;
    var rs = f.reserve();
    const fx = rs.open(.foreign).?;
    rs.foreignAdd(fx, @intCast(4 * gib));
    var r: Record = .{};
    try testing.expectEqual(Verdict.start, rs.check(&r, .{ .persistent = 90 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.wait, rs.check(&r, .{ .persistent = 91 * gib }, .prompt, .new_work).verdict);
    rs.foreignAdd(fx, -@as(i64, @intCast(4 * gib)));
    try testing.expectEqual(Verdict.start, rs.check(&r, .{ .persistent = 94 * gib }, .prompt, .new_work).verdict);
}

test "reserve core: a grant is a token: consumed once, or cancelled with its terms on a failure before it ran" {
    var f = Fixture.init(30 * gib);
    defer f.deinit();
    var rs = f.reserve();
    var p: Record = .{ .kind = .load };
    rs.wait(&p, .{ .exact = 8 * gib, .claim = 2 * gib }, .new_work);
    _ = rs.read();
    try testing.expect(rs.nextGrant() != null);
    rs.grant(&p);
    try testing.expect(p.token.live());
    _ = rs.read();
    try testing.expectEqual(8 * gib + withMargin(2 * gib), rs.need(null, .{}, .prompt, .running));
    // The load fails before it used the grant: nothing of it stays.
    rs.cancelGrant(&p);
    try testing.expect(!p.token.live());
    try testing.expectEqual(@as(u64, 0), rs.need(null, .{}, .prompt, .running));
    // A spent token cannot be spent again.
    try testing.expect(!rs.consume(&p));
}

test "reserve core: a waiting claim is priced at its grant, not at its wait" {
    var f = Fixture.init(30 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const Price = struct {
        bytes: u64,
        fn price(ctx: ?*anyopaque) Terms {
            const s: *@This() = @ptrCast(@alignCast(ctx.?));
            return .{ .persistent = s.bytes };
        }
    };
    var now: Price = .{ .bytes = 4 * gib };
    var p: Record = .{};
    rs.waitPriced(&p, .{ .persistent = 4 * gib }, .{ .ctx = &now, .price = Price.price }, .new_work);
    // Its restore source changed while it waited: the grant prices the larger transient.
    now.bytes = 40 * gib;
    try testing.expect(rs.nextGrant() == null);
    now.bytes = 6 * gib;
    rs.grant(&p);
    try testing.expectEqual(6 * gib, p.terms.persistent);
}

test "reserve core: the grow queue is granted before new work, whatever the arrival order (D15)" {
    var f = Fixture.init(20 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const pr = rs.open(.process).?;
    const big = f.allocIn(pr, 19 * gib + gib / 2);
    var p: Record = .{};
    var g: Record = .{};
    var other: Record = .{};
    rs.admit(&other, .{}, .decode);
    rs.admit(&g, .{}, .decode);
    rs.wait(&p, .{ .persistent = 1 * gib }, .new_work);
    rs.wait(&g, .{ .persistent = 1 * gib }, .grow);
    try testing.expect(rs.nextGrant() == null);
    try f.fake.free(big);
    f.fake.clearPool();
    const next = rs.nextGrant().?;
    try testing.expectEqual(&g, next.record);
    rs.grant(&g);
    try testing.expectEqual(1 * gib, g.terms.persistent);
    try testing.expectEqual(&p, rs.nextGrant().?.record);
}

test "reserve core: refuseOne: the newest grow goes when no record will end on its own" {
    var f = Fixture.init(10 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const pr = rs.open(.process).?;
    _ = f.allocIn(pr, 10 * gib);
    var a: Record = .{};
    var b: Record = .{};
    rs.admit(&a, .{}, .decode);
    rs.admit(&b, .{}, .decode);
    rs.wait(&a, .{ .persistent = 1 * gib }, .grow);
    rs.wait(&b, .{ .persistent = 1 * gib }, .grow);
    try testing.expectEqual(&b, rs.refuseOne().?);
    try testing.expect(b.refused);
    try testing.expect(rs.refuseOne() == null);
}

test "reserve core: refuseOne: new work that cannot fit even alone is refused; one that can waits beside a record that ends" {
    var f = Fixture.init(40 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const pr = rs.open(.process).?;
    _ = f.allocIn(pr, 10 * gib);
    const ka = rs.open(.keep).?;
    var a: Record = .{ .keep = ka };
    rs.admit(&a, .{ .persistent = 20 * gib }, .decode);
    _ = f.allocIn(ka, 20 * gib);
    var p: Record = .{};
    // Alone it has 30 GiB: 31 GiB of exact bytes never fit.
    rs.wait(&p, .{ .persistent = 31 * gib }, .new_work);
    try testing.expectEqual(&p, rs.refuseOne().?);
    var q: Record = .{};
    rs.wait(&q, .{ .persistent = 20 * gib }, .new_work);
    try testing.expect(rs.refuseOne() == null);
}

test "reserve core: finish drops the queued grow, the grant and the classes; release unlinks the record" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    var r: Record = .{};
    var s: Record = .{};
    rs.admit(&r, .{ .persistent = 4 * gib, .decode = 1 * gib, .claim = 1 * gib }, .decode);
    rs.admit(&s, .{}, .decode);
    rs.wait(&r, .{ .persistent = 2 * gib }, .grow);
    rs.finish(&r);
    try testing.expect(rs.grows.head == null);
    try testing.expectEqual(Phase.finished, r.phase);
    _ = rs.read();
    try testing.expectEqual(withMargin(1 * gib), rs.need(null, .{}, .prompt, .running));
    rs.endClaim(&r, 1 * gib);
    rs.release(&r);
    try testing.expect(!r.linked);
    try testing.expectEqual(&s, rs.records.?);
}

test "reserve core: a decoding slot's decode class is priced against its model's step account" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const step = rs.open(.step).?;
    var a: Record = .{ .step = step };
    var b: Record = .{ .step = step };
    rs.admit(&a, .{ .decode = 2 * gib }, .decode);
    rs.admit(&b, .{ .decode = 2 * gib }, .decode);
    _ = rs.read();
    try testing.expectEqual(withMargin(4 * gib), rs.need(null, .{}, .prompt, .running));
    // The batched step allocates 3 GiB: held once, the rest at 5/4.
    _ = f.allocIn(step, 3 * gib);
    _ = rs.read();
    try testing.expectEqual(3 * gib + withMargin(1 * gib), rs.need(null, .{}, .prompt, .running));
}

test "reserve core: a synchronize point moves a work account's leftover to unscoped, where it still counts" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const w = rs.open(.work).?;
    _ = f.allocIn(w, 1 * gib);
    try testing.expectEqual(1 * gib, rs.checkEmpty(w));
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), rs.heldOf(w));
    try testing.expectEqual(1 * gib, rs.snap[accounts.unscoped].held());
    try testing.expectEqual(1 * gib, rs.need(null, .{}, .prompt, .running));
}

test "reserve core: aloneRoom: the room less what no give-back can free" {
    var f = Fixture.init(50 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const pr = rs.open(.process).?;
    _ = f.allocIn(pr, 5 * gib);
    const m = rs.open(.model).?;
    _ = f.allocIn(m, 20 * gib);
    const e = rs.open(.entry).?;
    _ = f.allocIn(e, 10 * gib);
    _ = rs.read();
    // The busy model and the process stay; the entry can go.
    try testing.expectEqual(25 * gib, rs.aloneRoom());
    // An idle model with no lease can be unloaded (D7).
    rs.setIdle(m, true);
    _ = rs.read();
    try testing.expectEqual(45 * gib, rs.aloneRoom());
    _ = rs.lease(m);
    _ = rs.read();
    try testing.expectEqual(25 * gib, rs.aloneRoom());
}

test "reserve core: credit: a restore hold keeps an entry from new work's eviction, not from a grow's (D8)" {
    var f = Fixture.init(20 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const e = rs.open(.entry).?;
    _ = f.allocIn(e, 8 * gib);
    rs.setHold(e, true);
    var r: Record = .{};
    try testing.expectEqual(Verdict.wait, rs.check(&r, .{ .persistent = 16 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.evict, rs.check(&r, .{ .persistent = 16 * gib }, .decode, .grow).verdict);
}

test "reserve core: a checked move carries the claim with the bytes, counts the claims queued ahead, and moves nothing when refused" {
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const e = rs.open(.entry).?;
    const kv = f.allocIn(e, 8 * gib);
    const keep = rs.open(.keep).?;
    // An entry queued before the slot's admission, and one after.
    var early: Record = .{};
    rs.wait(&early, .{ .persistent = 6 * gib }, .new_work);
    var r: Record = .{ .keep = keep };
    // The admission left the entry's 8 GiB off the slot's 12 GiB cold KV.
    rs.admit(&r, .{ .persistent = 4 * gib }, .prompt);
    var late: Record = .{};
    rs.wait(&late, .{ .persistent = 10 * gib }, .new_work);
    _ = rs.read();
    try testing.expectEqual(6 * gib, rs.queuedBefore(r.admitted_seq));

    // A planned checkout that fell back to a share: nothing moves, and the copy's 8 GiB is the claim. 8 held + 4 + 8
    // + the 6 queued ahead = 26 GiB; the entry queued after does not count.
    f.ceiling = 26 * gib - 1;
    const refused = rs.checkedMove(.check_out, &r, &.{}, .none, 8 * gib, 0);
    try testing.expect(refused.verdict == .refused);
    try testing.expectEqual(26 * gib, refused.need);
    // Nothing moved, nothing claimed.
    try testing.expectEqual(4 * gib, r.terms.persistent);
    try testing.expectEqual(@as(?u32, e.index), f.fake.ownerOf(kv));
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), rs.heldOf(keep));

    // The checkout itself: the KV and the claim move together, so the need does not change.
    f.ceiling = 18 * gib;
    _ = rs.read();
    const before = rs.need(null, .{}, .prompt, .running);
    const c = rs.checkedMove(.check_out, &r, &.{accounts.fakeArray(kv)}, e, 8 * gib, 8 * gib);
    try testing.expect(c.verdict == .start);
    try testing.expectEqual(8 * gib, c.moved);
    try testing.expectEqual(@as(?u32, keep.index), f.fake.ownerOf(kv));
    try testing.expectEqual(12 * gib, r.terms.persistent);
    _ = rs.read();
    try testing.expectEqual(before, rs.need(null, .{}, .prompt, .running));
    try testing.expectEqual(@as(u64, 0), rs.heldOf(e));

    // A move from an account that does not hold the buffer moves nothing; the claim beyond what it brings is checked.
    const other = rs.open(.entry).?;
    var r2: Record = .{ .keep = rs.open(.keep).? };
    rs.admit(&r2, .{}, .prompt);
    f.ceiling = 18 * gib + 8 * gib - 1;
    const none = rs.checkedMove(.check_out, &r2, &.{accounts.fakeArray(kv)}, other, 8 * gib, 8 * gib);
    try testing.expect(none.verdict == .refused);
    try testing.expectEqual(@as(?u32, keep.index), f.fake.ownerOf(kv));
}

test "reserve core: Fifo.remove keeps the tail right" {
    var q: Fifo = .{};
    var a: Record = .{};
    var b: Record = .{};
    var c: Record = .{};
    q.push(&a);
    q.push(&b);
    q.push(&c);
    q.remove(&c);
    try testing.expectEqual(&b, q.tail.?);
    q.remove(&a);
    try testing.expectEqual(&b, q.head.?);
    q.push(&a);
    try testing.expectEqual(&a, q.tail.?);
    try testing.expectEqual(&a, b.qnext.?);
}

test {
    _ = accounts;
}
