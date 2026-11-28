//! The invariant of memory admission, checked over random events (a property test). The reserve runs over the fake
//! recorder (`accounts.Fake`, MLX's rules: tags at allocation, frees from the tagged account on any scope, a pool that
//! hands back longer buffers) and a fixed machine. Owners submit, start, wait, get granted, fail before they run,
//! allocate inside their claims, grow, finish, commit to entries, check entries out by the checked move (or claim a
//! fallen-back checkout's copy through it), get evicted, load and unload models and run media jobs. After every event:
//!
//! 1. every live buffer is in exactly one open account (freed ones are in the pool, in none);
//! 2. whenever work starts, the sum of footprints with it fits the room;
//! 3. no grant token is left without its owner;
//! 4. no handle resolves after its owner closed it;
//! 5. no waiting owner's claim counts as running;
//! 6. on an idle server, any claim that fits alone starts;
//!
//! and the reserve's need equals an independent sum: every account's recorded bytes, plus each record's priced bytes
//! it does not hold yet (5/4 on the estimated part only), plus the claims queued ahead. It runs at a Mac-sized and at an
//! iPhone-sized ceiling.

const std = @import("std");
const testing = std.testing;
const reserve = @import("reserve.zig");
const accounts = @import("accounts.zig");

const Record = reserve.Record;
const Terms = reserve.Terms;
const Handle = accounts.Handle;
const mib: u64 = 1 << 20;

/// The rule in another form, for the oracle: the exact bytes not covered by the keep side and the work side's surplus
/// count bare, the rest of what is unheld at 5/4.
fn oracleUnheld(x: u64, e: u64, hx: u64, he: u64) u64 {
    const held = hx + he;
    if (held >= x + e) return 0;
    const surplus_e = if (he > e) he - e else 0;
    const ux = if (x > hx + surplus_e) x - hx - surplus_e else 0;
    const ue = (x + e - held) - ux;
    return ux + ue + ue / 4;
}

const Owner = struct {
    rec: Record = .{},
    /// Buffers the owner holds, by the account it allocated them in.
    bufs: std.ArrayListUnmanaged(usize) = .empty,
    live: bool = false,
    /// Its claim, as the reserve granted it: it never allocates past it.
    budget: u64 = 0,
    spent: u64 = 0,
    /// Handles it held once, to check they stop resolving.
    closed: std.ArrayListUnmanaged(Handle) = .empty,
};

const World = struct {
    gpa: std.mem.Allocator,
    fx: reserve.Fixture,
    rs: reserve.Reserve,
    rng: std.Random.DefaultPrng,
    owners: [12]Owner = @splat(.{}),
    entries: std.ArrayListUnmanaged(struct { h: Handle, bufs: std.ArrayListUnmanaged(usize) }) = .empty,
    models: std.ArrayListUnmanaged(struct { h: Handle, bufs: std.ArrayListUnmanaged(usize) }) = .empty,
    process_bufs: std.ArrayListUnmanaged(usize) = .empty,
    scale: u64,
    starts: u64 = 0,
    waits: u64 = 0,
    grants: u64 = 0,
    evictions: u64 = 0,
    checkouts: u64 = 0,

    /// On the heap: the reserve's env points at the fixture inside it.
    fn create(gpa: std.mem.Allocator, ceiling: u64, seed: u64) !*World {
        const w = try gpa.create(World);
        w.* = .{ .gpa = gpa, .fx = reserve.Fixture.init(ceiling), .rs = undefined, .rng = .init(seed), .scale = ceiling / 4 };
        w.rs = w.fx.reserve();
        return w;
    }

    fn deinit(w: *World) void {
        for (&w.owners) |*o| {
            o.bufs.deinit(w.gpa);
            o.closed.deinit(w.gpa);
        }
        for (w.entries.items) |*e| e.bufs.deinit(w.gpa);
        w.entries.deinit(w.gpa);
        for (w.models.items) |*m| m.bufs.deinit(w.gpa);
        w.models.deinit(w.gpa);
        w.process_bufs.deinit(w.gpa);
        w.fx.deinit();
        w.gpa.destroy(w);
    }

    fn r(w: *World) std.Random {
        return w.rng.random();
    }

    fn bytes(w: *World, lo: u64, hi: u64) u64 {
        return std.mem.alignForward(u64, w.r().intRangeAtMost(u64, lo * w.scale / 16, hi * w.scale / 16) + 1, 16384);
    }

    fn allocIn(w: *World, h: Handle, n: u64) usize {
        return w.fx.allocIn(h, n);
    }

    fn freeAll(w: *World, list: *std.ArrayListUnmanaged(usize)) void {
        for (list.items) |id| w.fx.fake.free(id) catch unreachable;
        list.clearRetainingCapacity();
    }

    fn randomTerms(w: *World) Terms {
        return switch (w.r().intRangeAtMost(u8, 0, 3)) {
            0 => .{ .persistent = w.bytes(1, 8), .prompt = w.bytes(1, 4) },
            1 => .{ .estimate = w.bytes(1, 8) },
            2 => .{ .exact = w.bytes(1, 6), .claim = w.bytes(1, 2) },
            else => .{ .claim = w.bytes(1, 6) },
        };
    }

    /// An owner asks to start new work: start (and its claim becomes its budget), or wait.
    fn submit(w: *World, o: *Owner) !void {
        if (o.live or o.rec.queue != .none or o.rec.linked) return;
        if (w.rs.resolve(o.rec.keep) == null) o.rec.keep = w.rs.open(.keep) orelse return;
        if (w.rs.resolve(o.rec.work) == null) o.rec.work = w.rs.open(.work) orelse return;
        const add = w.randomTerms();
        const c = w.rs.check(&o.rec, add, .prompt, .new_work);
        switch (c.verdict) {
            .start => {
                // 2: the decision's left side fits the room.
                try testing.expect(c.need <= w.fx.ceiling -| w.fx.pool_room);
                w.rs.admit(&o.rec, add, .prompt);
                o.live = true;
                o.budget = add.at(.prompt);
                o.spent = 0;
                w.starts += 1;
            },
            .evict => {
                if (try w.evictUntil(&o.rec, add)) {
                    w.rs.admit(&o.rec, add, .prompt);
                    o.live = true;
                    o.budget = add.at(.prompt);
                    o.spent = 0;
                    w.starts += 1;
                } else {
                    w.rs.wait(&o.rec, add, .new_work);
                    w.waits += 1;
                }
            },
            .wait => {
                _ = w.rs.read();
                if (!w.rs.fitsAlone(add, .prompt)) {
                    // Refused by name: it leaves nothing behind.
                    try testing.expect(!o.rec.linked);
                    return;
                }
                w.rs.wait(&o.rec, add, .new_work);
                w.waits += 1;
            },
        }
    }

    /// Give back entries, least recently used, until `add` fits.
    fn evictUntil(w: *World, owner: *const Record, add: Terms) !bool {
        while (w.entries.items.len > 0) {
            if (w.rs.fitsAgain(owner, add, .prompt, .new_work)) return true;
            var e = w.entries.orderedRemove(0);
            const f = w.rs.factsOf(e.h).?;
            if (f.loans > 0 or f.hold or f.checked_out) {
                try w.entries.append(w.gpa, e);
                return false;
            }
            w.freeAll(&e.bufs);
            e.bufs.deinit(w.gpa);
            try testing.expectEqual(@as(u64, 0), w.rs.close(e.h, .none));
            try testing.expect(w.rs.resolve(e.h) == null);
            w.evictions += 1;
        }
        return w.rs.fitsAgain(owner, add, .prompt, .new_work);
    }

    /// A running owner allocates inside its claim, in its work or keep account.
    fn allocate(w: *World, o: *Owner) !void {
        if (!o.live or o.spent >= o.budget) return;
        const room = o.budget - o.spent;
        const n = @min(room, w.bytes(1, 4));
        if (n < 16384) return;
        const h = if (w.r().boolean()) o.rec.keep else o.rec.work;
        const want = w.fx.fake.sized(n);
        if (o.spent + want > o.budget) return;
        try o.bufs.append(w.gpa, w.allocIn(h, n));
        o.spent += want;
    }

    /// A finish frees the work account's buffers; a commit hands the keep account's buffers to a new entry.
    fn finish(w: *World, o: *Owner, commit: bool) !void {
        if (!o.live) return;
        w.rs.finish(&o.rec);
        if (commit) {
            if (w.rs.open(.entry)) |eh| {
                var moved: std.ArrayListUnmanaged(usize) = .empty;
                var kept: std.ArrayListUnmanaged(usize) = .empty;
                defer kept.deinit(w.gpa);
                for (o.bufs.items) |id| {
                    if (w.fx.fake.ownerOf(id) == o.rec.keep.index) {
                        _ = w.rs.move(.hand_over, &.{accounts.fakeArray(id)}, eh);
                        try moved.append(w.gpa, id);
                    } else try kept.append(w.gpa, id);
                }
                o.bufs.clearRetainingCapacity();
                try o.bufs.appendSlice(w.gpa, kept.items);
                try w.entries.append(w.gpa, .{ .h = eh, .bufs = moved });
            }
        }
        w.freeAll(&o.bufs);
        w.rs.release(&o.rec);
        // Its accounts close: they hold nothing now.
        for ([_]Handle{ o.rec.keep, o.rec.work }) |h| {
            try testing.expectEqual(@as(u64, 0), w.rs.close(h, .none));
            try o.closed.append(w.gpa, h);
        }
        o.rec = .{};
        o.live = false;
    }

    /// A running owner's checked move: it takes an entry by checkout (the entry's buffers and the claim its admission
    /// left off for them move together), or claims a planned checkout's copy with nothing to move (one that fell back
    /// to a share). Started: the sum of footprints after it, with the claims queued ahead, is the decision's left side
    /// and fits the room. Refused: nothing moved and the record is as it was.
    fn checkout(w: *World, o: *Owner) !void {
        if (!o.live or o.rec.phase != .prompt) return;
        _ = w.rs.read();
        const share = w.entries.items.len == 0 or w.r().intRangeAtMost(u8, 0, 2) == 0;
        const k: usize = if (share) 0 else w.r().uintLessThan(usize, w.entries.items.len);
        const from: Handle = if (share) .none else w.entries.items[k].h;
        if (!share) {
            const f = w.rs.factsOf(from).?;
            if (f.loans > 0 or f.hold or f.checked_out) return;
        }
        const moving: u64 = if (share) 0 else w.rs.heldOf(from);
        const extra: u64 = if (share or w.r().boolean()) w.bytes(0, 2) else 0;
        const claim = moving + extra;
        var arrays: std.ArrayListUnmanaged(accounts.Recorder.Array) = .empty;
        defer arrays.deinit(w.gpa);
        if (!share) for (w.entries.items[k].bufs.items) |id| try arrays.append(w.gpa, accounts.fakeArray(id));
        const terms_before = o.rec.terms;
        const keep_before = w.rs.heldNow(o.rec.keep);
        const from_before = w.rs.heldNow(from);
        const c = w.rs.checkedMove(.check_out, &o.rec, arrays.items, from, claim, moving);
        switch (c.verdict) {
            .refused => {
                try testing.expect(c.need > w.fx.ceiling -| w.fx.pool_room);
                try testing.expectEqual(terms_before, o.rec.terms);
                try testing.expectEqual(keep_before, w.rs.heldNow(o.rec.keep));
                try testing.expectEqual(from_before, w.rs.heldNow(from));
            },
            .start => {
                // 2: the decision's left side fits the room, and it is the sum after the move: no byte counted twice.
                try testing.expect(c.need <= w.fx.ceiling -| w.fx.pool_room);
                try testing.expectEqual(moving, c.moved);
                _ = w.rs.read();
                try testing.expectEqual(c.need, w.rs.need(null, .{}, .prompt, .running) +| w.rs.queuedBefore(o.rec.admitted_seq));
                try testing.expectEqual(keep_before + moving, w.rs.heldNow(o.rec.keep));
                try testing.expectEqual(terms_before.persistent + claim, o.rec.terms.persistent);
                o.budget += claim;
                if (!share) {
                    var e = w.entries.orderedRemove(k);
                    try o.bufs.appendSlice(w.gpa, e.bufs.items);
                    o.spent += c.moved;
                    e.bufs.deinit(w.gpa);
                    // The entry's account holds nothing now.
                    try testing.expectEqual(@as(u64, 0), w.rs.close(e.h, .none));
                }
                w.checkouts += 1;
            },
        }
    }

    /// The grants of a pass: a granted owner runs, or fails before it ran and cancels its grant.
    fn grantPass(w: *World) !void {
        while (w.rs.nextGrant()) |g| {
            if (g.check.verdict != .start) break;
            const add = g.record.entry;
            w.rs.grant(g.record);
            w.grants += 1;
            for (&w.owners) |*o| if (&o.rec == g.record) {
                if (w.r().intRangeAtMost(u8, 0, 4) == 0) {
                    // A failure before it ran: the grant goes back with its terms.
                    w.rs.cancelGrant(&o.rec);
                    try testing.expect(!o.rec.token.live());
                    w.rs.release(&o.rec);
                } else {
                    try testing.expect(w.rs.consume(&o.rec));
                    o.live = true;
                    o.budget = add.at(.prompt);
                    o.spent = 0;
                }
            };
        }
        while (w.rs.refuseOne()) |refused| {
            for (&w.owners) |*o| if (&o.rec == refused) w.rs.release(&o.rec);
        }
    }

    fn loadModel(w: *World) !void {
        if (w.models.items.len >= 3) return;
        const h = w.rs.open(.model) orelse return;
        var load: Record = .{ .kind = .load, .keep = h };
        const weights = w.bytes(4, 16);
        const c = w.rs.check(&load, .{ .exact = weights }, .prompt, .new_work);
        if (c.verdict != .start) {
            _ = w.rs.close(h, .none);
            return;
        }
        w.rs.admit(&load, .{ .exact = weights }, .prompt);
        var bufs: std.ArrayListUnmanaged(usize) = .empty;
        try bufs.append(w.gpa, w.allocIn(h, weights));
        // The claim ends when the weights are in; their bytes stay the model's.
        w.rs.release(&load);
        w.rs.setIdle(h, true);
        try w.models.append(w.gpa, .{ .h = h, .bufs = bufs });
    }

    fn unloadModel(w: *World) !void {
        if (w.models.items.len == 0) return;
        const k = w.r().uintLessThan(usize, w.models.items.len);
        const m = &w.models.items[k];
        if (w.rs.leases(m.h) > 0) return;
        w.freeAll(&m.bufs);
        m.bufs.deinit(w.gpa);
        try testing.expectEqual(@as(u64, 0), w.rs.close(m.h, .none));
        try testing.expect(w.rs.resolve(m.h) == null);
        _ = w.models.swapRemove(k);
    }

    fn processAlloc(w: *World) !void {
        if (w.process_bufs.items.len < 4 and w.r().boolean()) {
            try w.process_bufs.append(w.gpa, w.allocIn(.{ .index = accounts.process, .gen = 1 }, w.bytes(1, 2)));
        } else if (w.process_bufs.items.len > 0) {
            const id = w.process_bufs.pop().?;
            try w.fx.fake.free(id);
        }
        if (w.r().intRangeAtMost(u8, 0, 3) == 0) w.fx.fake.clearPool();
    }

    /// The checks after every event.
    fn checkInvariant(w: *World) !void {
        // 1: each live buffer is in one open account.
        var it = w.fx.fake.bufs.valueIterator();
        while (it.next()) |b| if (b.live) {
            try testing.expect(w.rs.table.isOpen(b.account));
        };
        // 4: closed handles resolve to nothing.
        for (&w.owners) |*o| for (o.closed.items) |h| try testing.expect(w.rs.resolve(h) == null);
        // 3: a live token's owner is linked.
        for (&w.owners) |*o| if (o.rec.token.live()) try testing.expect(o.rec.linked);
        // The need, from an independent sum.
        _ = w.rs.read();
        var oracle: u64 = w.fx.fake.activeBytes();
        var it2 = w.rs.records;
        while (it2) |rec| : (it2 = rec.next) {
            // 5: a waiting owner never admitted holds no terms.
            if (rec.queue == .new_work) try testing.expectEqual(@as(u64, 0), rec.terms.at(rec.phase));
            const hx = w.rs.heldOf(rec.keep);
            const he = w.rs.heldOf(rec.work);
            oracle += oracleUnheld(rec.terms.exactAt(rec.phase), rec.terms.estimatedAt(rec.phase), hx, he);
        }
        var q = w.rs.grows.head;
        while (q) |e| : (q = e.qnext) oracle += e.entry.reserved(.decode);
        q = w.rs.new_work.head;
        while (q) |e| : (q = e.qnext) oracle += e.entry.reserved(.prompt);
        try testing.expectEqual(oracle, w.rs.need(null, .{}, .prompt, .new_work));
        // The recorder's sum is MLX's active memory.
        try testing.expectEqual(@as(u64, 0), w.rs.reconcile_alarms);
    }

    /// 6: with nothing running, a claim that fits alone starts (giving back what it may).
    fn idleClaimStarts(w: *World) !void {
        if (w.rs.records != null) return;
        _ = w.rs.read();
        const add: Terms = .{ .persistent = w.bytes(1, 8) };
        if (!w.rs.fitsAlone(add, .prompt)) return;
        var probe: Record = .{};
        const c = w.rs.check(&probe, add, .prompt, .new_work);
        if (c.verdict == .start) return;
        // Not now: entries and idle models are the give-back, and they cover it.
        try testing.expect(c.verdict == .evict);
    }

    fn step(w: *World) !void {
        const o = &w.owners[w.r().uintLessThan(usize, w.owners.len)];
        switch (w.r().intRangeAtMost(u8, 0, 10)) {
            0, 1 => try w.submit(o),
            2, 3 => try w.allocate(o),
            4 => try w.finish(o, false),
            5 => try w.finish(o, true),
            6 => try w.grantPass(),
            7 => if (w.r().boolean()) try w.loadModel() else try w.unloadModel(),
            8 => try w.processAlloc(),
            9 => try w.checkout(o),
            else => {
                // A cancel while waiting: its queued entry goes.
                if (o.rec.queue != .none) w.rs.release(&o.rec);
            },
        }
        try w.checkInvariant();
        try w.idleClaimStarts();
    }
};

fn run(ceiling: u64, seed: u64, events: usize) !*World {
    const w = try World.create(testing.allocator, ceiling, seed);
    errdefer w.deinit();
    for (0..events) |_| try w.step();
    return w;
}

test "invariant: random events keep every buffer in one open account and every decision on recorded and claimed bytes" {
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 }) |seed| {
        const w = try run(96 << 30, seed, 3000);
        defer w.deinit();
        // The run exercised starts, waits, grants, evictions and checked moves.
        try testing.expect(w.starts > 0 and w.waits > 0 and w.checkouts > 0);
    }
}

test "invariant: the same events at an iPhone-sized ceiling" {
    for ([_]u64{ 11, 12, 13, 14 }) |seed| {
        const w = try run(5632 * mib, seed, 3000);
        defer w.deinit();
        try testing.expect(w.starts > 0);
    }
}
