//! The reserve: the one owner of what may start beside what. One record per owner of engine memory outside a
//! forward (a slot, a media, vision or embedding job, a model load, an SSD staging run, a commit copy), two wait
//! queues (grows first, then new work), one need rule and one refusal rule.
//!
//! The price (`price.zig`) says what a request, a grow or a claim costs; the reserve never prices. It reads live
//! memory only through its `Env` (`reserve_live.zig` in the engine, a fixture in tests), so the arithmetic here is
//! MLX-free. Every function that changes a record or reads the queues runs under the scheduler's `queue_mu`; only
//! `aloneRoom` is read without it. Eviction never runs under `queue_mu`: a check that fits only with the hot cache's
//! eviction credit returns `.evict`, and the inference thread evicts outside the lock and checks again.

const std = @import("std");
const testing = std.testing;

/// Every reserved byte gets the price margin: 5/4.
pub fn withMargin(bytes: u64) u64 {
    return bytes +| bytes / 4;
}

/// Slack kept beside another running slot: a group's verify transients grow with its lanes.
pub const sibling_margin_bytes: u64 = 2 << 30;

pub const Kind = enum(u8) { slot, media, vision, embed, load, staging, commit };

/// A slot's place in its life. A non-slot record is `.prompt` while its job runs.
pub const Phase = enum(u8) { idle, prompt, decode, finished };

pub const Queue = enum(u8) { none, grow, new_work };

/// A record's priced terms, in bytes before the margin.
pub const Terms = struct {
    /// KV, rings, state, checkpoints, the prompt-end snapshot, the drafter; an unpriced slot's one estimate (D1 d).
    persistent: u64 = 0,
    /// The prompt's working set, the runtime floor, the warm grow.
    prompt: u64 = 0,
    /// The verify snapshot and the decode working set.
    decode: u64 = 0,
    /// A restore's transient: its peak above the bytes it then holds. Ends at `restored`.
    restore: u64 = 0,
    /// A claim's bytes: a job's peak, a load, a staging run, a commit copy, a plugin restore's peak.
    claim: u64 = 0,

    pub fn plus(a: Terms, b: Terms) Terms {
        return .{
            .persistent = a.persistent +| b.persistent,
            .prompt = a.prompt +| b.prompt,
            .decode = a.decode +| b.decode,
            .restore = a.restore +| b.restore,
            .claim = a.claim +| b.claim,
        };
    }

    /// The bytes these terms reserve at `phase`, none of them held.
    pub fn at(t: Terms, phase: Phase) u64 {
        const work: u64 = switch (phase) {
            .decode => t.decode,
            .finished => 0,
            .idle, .prompt => @max(t.prompt, t.decode),
        };
        return t.persistent +| work +| t.restore +| t.claim;
    }
};

pub const Record = struct {
    kind: Kind = .slot,
    phase: Phase = .idle,
    terms: Terms = .{},
    /// Bytes the owner holds now, by the ownership rule; read through `Env.held` at every check.
    held: u64 = 0,
    /// A queued entry's terms: in no record until its grant.
    entry: Terms = .{},
    queue: Queue = .none,
    /// The reserve refused this record's queued entry; the owner reads it and ends (a grow: `length`).
    refused: bool = false,
    /// The reserve granted this record's queued entry; the owner clears it when it runs.
    granted: bool = false,
    /// Arrival order of the record's queued entry; the newest grow is the one refused.
    seq: u64 = 0,
    linked: bool = false,
    next: ?*Record = null,
    prev: ?*Record = null,
    qnext: ?*Record = null,

    /// The bytes this record still needs reserved: 5/4 x what it does not hold of its persistent class, plus its
    /// transient terms.
    pub fn unreserved(r: *const Record) u64 {
        const t = r.terms;
        const transient = t.at(r.phase) -| t.persistent;
        return withMargin((t.persistent -| r.held) +| transient);
    }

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
};

/// What live memory says, read once per check.
pub const Live = struct {
    /// The one ceiling of this pass (D12): the lowest over the loaded models.
    ceiling: u64 = 0,
    /// MLX active memory: the process's bytes and every record's held bytes.
    active: u64 = 0,
    /// The base pool's room to grow while free RAM binds the ceiling.
    pool_room: u64 = 0,
    /// The SSD writer's staged host bytes.
    staged: u64 = 0,
    /// What evicting the hot cache can free, less entries a live record shares or has checked out.
    credit: u64 = 0,
    /// The entries a live record shares or has checked out: freed when that record ends.
    credit_live: u64 = 0,

    pub fn room(l: Live) u64 {
        return l.ceiling -| l.active -| l.pool_room -| l.staged;
    }
};

/// The reserve's view of the machine. `read` reads live memory; `held` measures one record's bytes by the
/// ownership rule. Both run on the caller's thread, under `queue_mu`.
pub const Env = struct {
    ctx: ?*anyopaque = null,
    read: *const fn (ctx: ?*anyopaque) Live,
    held: *const fn (ctx: ?*anyopaque, r: *const Record) u64,
};

pub const Verdict = enum {
    /// The need fits the room: start.
    start,
    /// The need fits only with the eviction credit: evict outside `queue_mu`, then check again.
    evict,
    /// Join the queue.
    wait,
};

/// The answer to one check: the verdict and the need it was read against.
pub const Check = struct { verdict: Verdict, need: u64 };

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

    /// Margined bytes of the entries before `upto` (all of them when `upto` is not queued here).
    fn bytesAhead(q: *const Fifo, upto: ?*const Record) u64 {
        var sum: u64 = 0;
        var it = q.head;
        while (it) |cur| : (it = cur.qnext) {
            if (upto != null and cur == upto.?) break;
            sum +|= withMargin(cur.entry.at(entryPhase(cur)));
        }
        return sum;
    }
};

/// The phase an entry's terms count at: a grow joins a decoding record; new work starts its prompt.
fn entryPhase(r: *const Record) Phase {
    return if (r.queue == .grow) .decode else .prompt;
}

/// What a check asks for.
pub const Ask = enum {
    /// A decode grow: counts the grow entries ahead only.
    grow,
    /// New work: counts every grow entry and the new-work entries ahead.
    new_work,
    /// A claim by a running record (a commit copy): counts the records only.
    running,
};

pub const Reserve = struct {
    env: Env,
    records: ?*Record = null,
    grows: Fifo = .{},
    new_work: Fifo = .{},
    seq: u64 = 0,
    /// `room + held + credit + credit_live` at the last read: what a request can have if it runs alone. The
    /// connection thread reads it without `queue_mu`.
    alone_room: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),

    pub fn init(env: Env) Reserve {
        return .{ .env = env };
    }

    /// `room() + every record's held bytes + the eviction credit`, the shared and checked-out entries added back.
    pub fn aloneRoom(self: *const Reserve) u64 {
        return self.alone_room.load(.acquire);
    }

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

    /// Reads live memory and every record's held bytes, and publishes `aloneRoom`.
    pub fn read(self: *Reserve) Live {
        const live = self.env.read(self.env.ctx);
        var held: u64 = 0;
        var it = self.records;
        while (it) |r| : (it = r.next) {
            r.held = self.env.held(self.env.ctx, r);
            held +|= r.held;
        }
        self.alone_room.store(live.room() +| held +| live.credit +| live.credit_live, .release);
        return live;
    }

    fn unreservedAll(self: *const Reserve) u64 {
        var sum: u64 = 0;
        var it = self.records;
        while (it) |r| : (it = r.next) sum +|= r.unreserved();
        return sum;
    }

    /// Whether another slot than `owner` decodes or prefills: the sibling margin then counts.
    fn company(self: *const Reserve, owner: ?*const Record) bool {
        var it = self.records;
        while (it) |r| : (it = r.next) {
            if (owner != null and r == owner.?) continue;
            if (r.kind == .slot and (r.phase == .prompt or r.phase == .decode)) return true;
        }
        return false;
    }

    /// The one need rule. `add` is what the owner asks for now, at `phase`; held bytes come from the last `read`.
    pub fn need(self: *const Reserve, owner: ?*const Record, add: Terms, phase: Phase, ask: Ask) u64 {
        var n = self.unreservedAll() +| withMargin(add.at(phase));
        switch (ask) {
            .grow => n +|= self.grows.bytesAhead(owner),
            .new_work => n +|= self.grows.bytesAhead(null) +| self.new_work.bytesAhead(owner),
            .running => {},
        }
        if (self.company(owner)) n +|= sibling_margin_bytes;
        return n;
    }

    /// One check: reads live memory, then compares the need with the room and the eviction credit.
    pub fn check(self: *Reserve, owner: ?*const Record, add: Terms, phase: Phase, ask: Ask) Check {
        const live = self.read();
        const n = self.need(owner, add, phase, ask);
        return .{ .verdict = verdictOf(n, live), .need = n };
    }

    /// After an eviction pass: whether `need` now fits the room.
    pub fn fitsNow(self: *Reserve, n: u64) bool {
        return n <= self.read().room();
    }

    /// Whether `need` could ever fit, by the live reading's alone room.
    pub fn fitsAlone(self: *const Reserve, own: Terms, phase: Phase) bool {
        return withMargin(own.at(phase)) <= self.aloneRoom();
    }

    /// The check passed: the owner's new terms join its record.
    pub fn admit(self: *Reserve, r: *Record, add: Terms, phase: Phase) void {
        r.terms = r.terms.plus(add);
        if (@intFromEnum(phase) > @intFromEnum(r.phase)) r.phase = phase;
        r.refused = false;
        self.link(r);
    }

    /// The check did not pass: the owner's terms wait in its queue, in no record. One entry per record: a second
    /// wait while queued does nothing.
    pub fn wait(self: *Reserve, r: *Record, add: Terms, q: Queue) void {
        std.debug.assert(q != .none);
        self.link(r);
        if (r.queue != .none) return;
        r.entry = add;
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
    }

    /// The prompt class stops counting (a slot starts decoding).
    pub fn enterDecode(_: *Reserve, r: *Record) void {
        r.phase = .decode;
        r.terms.prompt = 0;
        r.terms.restore = 0;
    }

    /// A restore returned: its transient ends, and the restored bytes read as held.
    pub fn restored(_: *Reserve, r: *Record) void {
        r.terms.restore = 0;
    }

    /// A claim's bytes leave the record (the job or the copy ended).
    pub fn endClaim(_: *Reserve, r: *Record, bytes: u64) void {
        r.terms.claim -|= bytes;
    }

    /// The slot finished or its client cancelled: its classes stop counting and its queued entry goes. Changes
    /// counts only, so the connection thread (`complete`) may call it.
    pub fn finish(self: *Reserve, r: *Record) void {
        self.unqueue(r);
        if (r.kind == .slot) r.phase = .finished;
        r.terms = .{ .claim = r.terms.claim };
    }

    /// The record goes: the slot's cleanup drain, or the end of a non-slot job.
    pub fn release(self: *Reserve, r: *Record) void {
        self.unqueue(r);
        self.unlink(r);
        r.* = .{ .kind = r.kind };
    }

    /// The oldest entry the reserve would grant now: the grow queue first, then new work (D15). Null when the head
    /// of the queue it reaches does not fit even with the eviction credit, or no entry waits.
    pub fn nextGrant(self: *Reserve) ?struct { record: *Record, check: Check } {
        const head = self.grows.head orelse self.new_work.head orelse return null;
        // A new-work head runs only when no grow waits.
        if (head.queue == .new_work and self.grows.head != null) return null;
        const live = self.read();
        const ask: Ask = if (head.queue == .grow) .grow else .new_work;
        const n = self.need(head, head.entry, entryPhase(head), ask);
        const v = verdictOf(n, live);
        if (v == .wait) return null;
        return .{ .record = head, .check = .{ .verdict = v, .need = n } };
    }

    /// Moves the queued entry's bytes into its record; the owner runs.
    pub fn grant(self: *Reserve, r: *Record) void {
        const add = r.entry;
        const phase = entryPhase(r);
        self.unqueue(r);
        self.admit(r, add, phase);
        r.granted = true;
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
        if (self.fitsAlone(head.entry.plus(head.terms), .prompt) and self.anyEndsOnItsOwn()) return null;
        self.unqueue(head);
        head.refused = true;
        return head;
    }

    fn anyEndsOnItsOwn(self: *const Reserve) bool {
        var it = self.records;
        while (it) |r| : (it = r.next) if (r.endsOnItsOwn()) return true;
        return false;
    }
};

pub fn verdictOf(n: u64, live: Live) Verdict {
    const room = live.room();
    if (n <= room) return .start;
    if (n <= room +| live.credit) return .evict;
    return .wait;
}

// ── tests ──

const gib: u64 = 1 << 30;

const Fixture = struct {
    live: Live = .{ .ceiling = 100 * gib },
    held: [8]struct { r: ?*const Record = null, bytes: u64 = 0 } = @splat(.{}),

    fn readFn(ctx: ?*anyopaque) Live {
        const f: *Fixture = @ptrCast(@alignCast(ctx.?));
        return f.live;
    }

    fn heldFn(ctx: ?*anyopaque, r: *const Record) u64 {
        const f: *Fixture = @ptrCast(@alignCast(ctx.?));
        for (f.held) |h| if (h.r != null and h.r.? == r) return h.bytes;
        return 0;
    }

    fn setHeld(f: *Fixture, r: *const Record, bytes: u64) void {
        for (&f.held) |*h| if (h.r == null or h.r.? == r) {
            h.* = .{ .r = r, .bytes = bytes };
            return;
        };
    }

    fn reserve(f: *Fixture) Reserve {
        return .init(.{ .ctx = f, .read = readFn, .held = heldFn });
    }
};

test "Record.unreserved: the margin applies to what the owner does not hold, and the classes follow the phase" {
    var r: Record = .{ .terms = .{ .persistent = 8 * gib, .prompt = 4 * gib, .decode = 2 * gib } };
    r.phase = .prompt;
    try testing.expectEqual(withMargin(12 * gib), r.unreserved());
    r.held = 6 * gib;
    try testing.expectEqual(withMargin(6 * gib), r.unreserved());
    r.phase = .decode;
    try testing.expectEqual(withMargin(4 * gib), r.unreserved());
    // Held past the price never makes a transient term free.
    r.held = 20 * gib;
    try testing.expectEqual(withMargin(2 * gib), r.unreserved());
}

test "need: a grow counts the grows ahead only; new work counts every grow and the new work ahead" {
    var f: Fixture = .{};
    var rs = f.reserve();
    var a: Record = .{};
    var b: Record = .{};
    var c: Record = .{};
    var g: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    rs.admit(&g, .{ .persistent = 1 * gib }, .decode);
    rs.wait(&b, .{ .persistent = 3 * gib }, .grow);
    rs.wait(&c, .{ .persistent = 5 * gib }, .new_work);
    _ = rs.read();
    const base = withMargin(10 * gib) + withMargin(1 * gib) + sibling_margin_bytes;
    // g's grow behind b's: b's entry counts, c's waiting prompt never does.
    try testing.expectEqual(base + withMargin(2 * gib) + withMargin(3 * gib), rs.need(&g, .{ .persistent = 2 * gib }, .decode, .grow));
    // b is the head of the grow queue: nothing ahead.
    try testing.expectEqual(base + withMargin(3 * gib), rs.need(&b, .{ .persistent = 3 * gib }, .decode, .grow));
    // New work behind c counts the grow and c.
    var d: Record = .{};
    try testing.expectEqual(base + withMargin(1 * gib) + withMargin(3 * gib) + withMargin(5 * gib), rs.need(&d, .{ .persistent = 1 * gib }, .prompt, .new_work));
    // A running claim counts the records only.
    try testing.expectEqual(base + withMargin(1 * gib), rs.need(&a, .{ .claim = 1 * gib }, .decode, .running));
}

test "check: start, evict with the credit, wait past it" {
    var f: Fixture = .{ .live = .{ .ceiling = 40 * gib, .active = 20 * gib, .credit = 8 * gib } };
    var rs = f.reserve();
    var r: Record = .{};
    try testing.expectEqual(Verdict.start, rs.check(&r, .{ .persistent = 16 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.evict, rs.check(&r, .{ .persistent = 20 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(Verdict.wait, rs.check(&r, .{ .persistent = 24 * gib }, .prompt, .new_work).verdict);
}

test "room: the base pool's room and the staged host bytes come off the ceiling" {
    const l: Live = .{ .ceiling = 100 * gib, .active = 40 * gib, .pool_room = 6 * gib, .staged = 4 * gib };
    try testing.expectEqual(50 * gib, l.room());
    const over: Live = .{ .ceiling = 10 * gib, .active = 40 * gib };
    try testing.expectEqual(@as(u64, 0), over.room());
}

test "a held record reserves only what it has not allocated; its owner's held bytes come from the ownership rule" {
    var f: Fixture = .{ .live = .{ .ceiling = 40 * gib, .active = 30 * gib } };
    var rs = f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 8 * gib }, .decode);
    f.setHeld(&a, 8 * gib);
    var b: Record = .{};
    // a holds all its bytes: b sees the room plus a's sibling margin.
    try testing.expectEqual(Verdict.start, rs.check(&b, .{ .persistent = 6 * gib }, .prompt, .new_work).verdict);
    // a's restored rows shared with the hot cache read as not held: its 8 GiB still count.
    f.setHeld(&a, 0);
    try testing.expectEqual(Verdict.wait, rs.check(&b, .{ .persistent = 6 * gib }, .prompt, .new_work).verdict);
}

test "a prompt's restore transient waits beside a decoding record's unheld verify snapshot" {
    // A reply decodes with its verify copy priced and not held; a second prompt would restore 6.6 GiB from the SSD.
    var f: Fixture = .{ .live = .{ .ceiling = 64 * gib, .active = 40 * gib } };
    var rs = f.reserve();
    var r: Record = .{};
    rs.admit(&r, .{ .persistent = 20 * gib, .decode = 9 * gib }, .decode);
    f.setHeld(&r, 20 * gib);
    var b: Record = .{};
    const cold: Terms = .{ .persistent = 7 * gib, .prompt = 1 * gib };
    // Cold alone it would start: 8 GiB at 5/4 plus R's 9 GiB copy and the sibling margin fit the 24 GiB room.
    try testing.expectEqual(Verdict.start, rs.check(&b, cold, .prompt, .new_work).verdict);
    // With the restore's transient it waits, before anything is read from the disk.
    try testing.expectEqual(Verdict.wait, rs.check(&b, cold.plus(.{ .restore = 7 * gib }), .prompt, .new_work).verdict);
}

test "the grow queue is granted before new work, whatever the arrival order (D15)" {
    var f: Fixture = .{ .live = .{ .ceiling = 20 * gib, .active = 18 * gib } };
    var rs = f.reserve();
    var p: Record = .{};
    var g: Record = .{};
    var other: Record = .{};
    rs.admit(&other, .{}, .decode);
    rs.admit(&g, .{}, .decode);
    rs.wait(&p, .{ .persistent = 1 * gib }, .new_work);
    rs.wait(&g, .{ .persistent = 1 * gib }, .grow);
    try testing.expect(rs.nextGrant() == null);
    f.live.active = 10 * gib;
    const next = rs.nextGrant().?;
    try testing.expectEqual(&g, next.record);
    try testing.expectEqual(Verdict.start, next.check.verdict);
    rs.grant(&g);
    try testing.expect(g.granted);
    try testing.expectEqual(1 * gib, g.terms.persistent);
    try testing.expectEqual(&p, rs.nextGrant().?.record);
}

test "a grow waits ahead of a waiting media job and a waiting model load" {
    var f: Fixture = .{ .live = .{ .ceiling = 20 * gib, .active = 15 * gib } };
    var rs = f.reserve();
    var media: Record = .{ .kind = .media };
    var load: Record = .{ .kind = .load };
    var g: Record = .{};
    rs.admit(&g, .{}, .decode);
    rs.wait(&media, .{ .claim = 3 * gib }, .new_work);
    rs.wait(&load, .{ .claim = 3 * gib }, .new_work);
    // The grow's need never counts the waiting jobs.
    _ = rs.read();
    try testing.expectEqual(Verdict.start, rs.check(&g, .{ .persistent = 3 * gib }, .decode, .grow).verdict);
    // A boundary admission is new work: it passes only beside every queued entry.
    var b: Record = .{};
    try testing.expectEqual(Verdict.wait, rs.check(&b, .{ .persistent = 1 * gib }, .prompt, .new_work).verdict);
}

test "wait: one queue entry per record, so a second ask in one tick does nothing" {
    var f: Fixture = .{};
    var rs = f.reserve();
    var r: Record = .{};
    rs.admit(&r, .{}, .decode);
    rs.wait(&r, .{ .persistent = 1 * gib }, .grow);
    rs.wait(&r, .{ .persistent = 1 * gib }, .grow);
    _ = rs.read();
    try testing.expectEqual(withMargin(1 * gib), rs.grows.bytesAhead(null));
}

test "finish drops the queued grow and the classes; release unlinks the record" {
    var f: Fixture = .{};
    var rs = f.reserve();
    var r: Record = .{};
    var s: Record = .{};
    rs.admit(&r, .{ .persistent = 4 * gib, .decode = 1 * gib, .claim = 1 * gib }, .decode);
    rs.admit(&s, .{}, .decode);
    rs.wait(&r, .{ .persistent = 2 * gib }, .grow);
    rs.finish(&r);
    try testing.expect(rs.grows.head == null);
    try testing.expectEqual(Phase.finished, r.phase);
    // A commit copy claimed at the finish still counts until it ends.
    try testing.expectEqual(withMargin(1 * gib), r.unreserved());
    rs.endClaim(&r, 1 * gib);
    try testing.expectEqual(@as(u64, 0), r.unreserved());
    rs.release(&r);
    try testing.expect(!r.linked);
    try testing.expectEqual(&s, rs.records.?);
    try testing.expect(s.next == null);
}

test "refuseOne: the newest grow goes when no record will end on its own" {
    var f: Fixture = .{ .live = .{ .ceiling = 10 * gib, .active = 10 * gib } };
    var rs = f.reserve();
    var a: Record = .{};
    var b: Record = .{};
    rs.admit(&a, .{}, .decode);
    rs.admit(&b, .{}, .decode);
    rs.wait(&a, .{ .persistent = 1 * gib }, .grow);
    rs.wait(&b, .{ .persistent = 1 * gib }, .grow);
    const refused = rs.refuseOne().?;
    try testing.expectEqual(&b, refused);
    try testing.expect(b.refused);
    // The refused slot then ends on its own: a waits for it.
    try testing.expect(rs.refuseOne() == null);
}

test "refuseOne: a grow waits while a running job or a finished slot can free bytes" {
    var f: Fixture = .{ .live = .{ .ceiling = 10 * gib, .active = 10 * gib } };
    var rs = f.reserve();
    var a: Record = .{};
    var job: Record = .{ .kind = .media };
    rs.admit(&a, .{}, .decode);
    rs.admit(&job, .{ .claim = 2 * gib }, .prompt);
    rs.wait(&a, .{ .persistent = 1 * gib }, .grow);
    try testing.expect(rs.refuseOne() == null);
    rs.release(&job);
    var done: Record = .{};
    rs.admit(&done, .{}, .decode);
    rs.finish(&done);
    try testing.expect(rs.refuseOne() == null);
    rs.release(&done);
    try testing.expectEqual(&a, rs.refuseOne().?);
}

test "refuseOne: new work that cannot fit even alone is refused; one that can waits" {
    var f: Fixture = .{ .live = .{ .ceiling = 40 * gib, .active = 30 * gib, .credit = 4 * gib } };
    var rs = f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    f.setHeld(&a, 10 * gib);
    var p: Record = .{};
    rs.wait(&p, .{ .persistent = 20 * gib }, .new_work);
    // Alone: room 10 + held 10 + credit 4 = 24 GiB >= 25 GiB? No: 20 GiB at 5/4 is 25 GiB.
    try testing.expectEqual(&p, rs.refuseOne().?);
    var q: Record = .{};
    rs.wait(&q, .{ .persistent = 16 * gib }, .new_work);
    try testing.expect(rs.refuseOne() == null);
}

test "refuseOne: waiting new work with no record left to end is refused, not left to wait for ever" {
    var f: Fixture = .{ .live = .{ .ceiling = 40 * gib, .active = 30 * gib } };
    var rs = f.reserve();
    var p: Record = .{};
    // It fits alone (5 GiB of 10), but nothing runs that could make room beside it.
    rs.wait(&p, .{ .persistent = 4 * gib }, .new_work);
    try testing.expectEqual(&p, rs.refuseOne().?);
    try testing.expect(p.refused);
    try testing.expect(rs.new_work.head == null);
}

test "the sibling margin counts only beside another running slot" {
    var f: Fixture = .{};
    var rs = f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{}, .prompt);
    try testing.expectEqual(@as(u64, 0), rs.need(&a, .{}, .prompt, .new_work));
    var job: Record = .{ .kind = .media };
    rs.admit(&job, .{}, .prompt);
    try testing.expectEqual(@as(u64, 0), rs.need(&a, .{}, .prompt, .new_work));
    var b: Record = .{};
    rs.admit(&b, .{}, .decode);
    try testing.expectEqual(sibling_margin_bytes, rs.need(&a, .{}, .prompt, .new_work));
}

test "aloneRoom: room plus held plus the credit, the shared and checked-out entries added back" {
    var f: Fixture = .{ .live = .{ .ceiling = 50 * gib, .active = 30 * gib, .credit = 3 * gib, .credit_live = 2 * gib } };
    var rs = f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 8 * gib }, .decode);
    f.setHeld(&a, 6 * gib);
    _ = rs.read();
    try testing.expectEqual(31 * gib, rs.aloneRoom());
}

test "enterDecode ends the prompt class and a restore's transient; restored ends the transient" {
    var f: Fixture = .{};
    var rs = f.reserve();
    var r: Record = .{};
    rs.admit(&r, .{ .persistent = 4 * gib, .prompt = 3 * gib, .decode = 1 * gib, .restore = 2 * gib }, .prompt);
    try testing.expectEqual(withMargin(9 * gib), r.unreserved());
    rs.restored(&r);
    try testing.expectEqual(withMargin(7 * gib), r.unreserved());
    rs.enterDecode(&r);
    try testing.expectEqual(withMargin(5 * gib), r.unreserved());
}

test "a grant moves the entry into the record; the waiting entry counted in no record before it" {
    var f: Fixture = .{ .live = .{ .ceiling = 30 * gib } };
    var rs = f.reserve();
    var p: Record = .{};
    rs.wait(&p, .{ .persistent = 8 * gib, .prompt = 2 * gib, .restore = 4 * gib }, .new_work);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), p.unreserved());
    const g = rs.nextGrant().?;
    try testing.expectEqual(withMargin(14 * gib), g.check.need);
    rs.grant(&p);
    try testing.expectEqual(Phase.prompt, p.phase);
    try testing.expectEqual(withMargin(14 * gib), p.unreserved());
}

test "nextGrant: an entry that fits only with the credit asks for an eviction" {
    var f: Fixture = .{ .live = .{ .ceiling = 30 * gib, .active = 25 * gib, .credit = 10 * gib } };
    var rs = f.reserve();
    var p: Record = .{};
    rs.wait(&p, .{ .persistent = 8 * gib }, .new_work);
    try testing.expectEqual(Verdict.evict, rs.nextGrant().?.check.verdict);
    try testing.expect(!rs.fitsNow(withMargin(8 * gib)));
    f.live.active = 15 * gib;
    try testing.expect(rs.fitsNow(withMargin(8 * gib)));
}

test "Fifo.remove keeps the tail right" {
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
