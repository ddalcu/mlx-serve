//! The reserve's contract, one test per way the promise ledger it replaces went wrong: what a check counts, what
//! each event ends, and when a grow waits, evicts or is refused. The reserve runs over a fixture reading of memory, so
//! every case is exact and MLX-free; the scheduler cases drive `reserve_live` through a scheduler built around one.

const std = @import("std");
const testing = std.testing;
const reserve = @import("reserve.zig");
const reserve_live = @import("reserve_live.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

const Record = reserve.Record;
const Terms = reserve.Terms;
const withMargin = reserve.withMargin;
const gib: u64 = 1 << 30;

/// A fixture reading of memory and each record's held bytes.
const Machine = struct {
    live: reserve.Live = .{ .ceiling = 100 * gib },
    held: [8]struct { r: ?*const Record = null, bytes: u64 = 0 } = @splat(.{}),

    fn read(ctx: ?*anyopaque) reserve.Live {
        const m: *Machine = @ptrCast(@alignCast(ctx.?));
        return m.live;
    }

    fn heldOf(ctx: ?*anyopaque, r: *const Record) u64 {
        const m: *Machine = @ptrCast(@alignCast(ctx.?));
        for (m.held) |h| if (h.r != null and h.r.? == r) return h.bytes;
        return 0;
    }

    fn hold(m: *Machine, r: *const Record, bytes: u64) void {
        for (&m.held) |*h| if (h.r == null or h.r.? == r) {
            h.* = .{ .r = r, .bytes = bytes };
            return;
        };
    }

    fn env(m: *Machine) reserve.Env {
        return .{ .ctx = m, .read = read, .held = heldOf };
    }
};

test "reserve: a checkout's restored rows are the slot's, so a sibling's check counts only what the slot still lacks" {
    var m: Machine = .{ .live = .{ .ceiling = 60 * gib, .active = 40 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .prompt);
    // 6 GiB of A's 10 GiB came from a checkout: held, counted once.
    m.hold(&a, 6 * gib);
    var b: Record = .{};
    _ = rs.read();
    try testing.expectEqual(withMargin(4 * gib) + withMargin(8 * gib) + reserve.sibling_margin_bytes, rs.need(&b, .{ .persistent = 8 * gib }, .prompt, .new_work));
    try testing.expectEqual(reserve.Verdict.start, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
}

test "reserve: what a record still needs follows its own held bytes, not how active memory moved since it started" {
    var m: Machine = .{ .live = .{ .ceiling = 100 * gib, .active = 20 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    _ = rs.read();
    const before = a.unreserved();
    // Another owner (a load, the hot cache) allocates 30 GiB, then an eviction frees 25: A holds nothing more.
    m.live.active = 50 * gib;
    _ = rs.read();
    try testing.expectEqual(before, a.unreserved());
    m.live.active = 25 * gib;
    _ = rs.read();
    try testing.expectEqual(before, a.unreserved());
    // A allocates its first 4 GiB: only then does its need shrink.
    m.hold(&a, 4 * gib);
    _ = rs.read();
    try testing.expectEqual(withMargin(6 * gib), a.unreserved());
}

test "reserve: with no slot decoding, a prefilling slot's terms and a waiting prompt's entry still count" {
    var m: Machine = .{ .live = .{ .ceiling = 40 * gib, .active = 10 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var prefilling: Record = .{};
    rs.admit(&prefilling, .{ .persistent = 8 * gib, .prompt = 2 * gib }, .prompt);
    var waiting: Record = .{};
    rs.wait(&waiting, .{ .persistent = 4 * gib }, .new_work);
    var c: Record = .{};
    _ = rs.read();
    // Nothing decodes, and nothing is reset: C counts the prefill, the queued entry and the prefill's sibling margin.
    try testing.expectEqual(withMargin(10 * gib) + withMargin(4 * gib) + withMargin(1 * gib) + reserve.sibling_margin_bytes, rs.need(&c, .{ .persistent = 1 * gib }, .prompt, .new_work));
}

test "reserve: a decoding record's unheld bytes count however many tokens it has decoded" {
    var m: Machine = .{};
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 12 * gib, .decode = 3 * gib }, .prompt);
    rs.enterDecode(&a);
    // A restored, still shared prefix: none of A's KV is its own yet, past any token count.
    m.hold(&a, 0);
    _ = rs.read();
    try testing.expectEqual(withMargin(15 * gib), a.unreserved());
    m.hold(&a, 12 * gib);
    _ = rs.read();
    try testing.expectEqual(withMargin(3 * gib), a.unreserved());
}

test "reserve: a prompt refused before any restore leaves no record behind" {
    var m: Machine = .{ .live = .{ .ceiling = 10 * gib, .active = 9 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&a, .{ .persistent = 20 * gib }, .prompt, .new_work).verdict);
    // A refused prompt never joins: nothing is linked, so nothing can leak.
    try testing.expect(!a.linked);
    try testing.expect(rs.records == null);
}

test "reserve: a slot that ends in its prefill (cancelled or failed) stops counting at finish and goes at release" {
    var m: Machine = .{ .live = .{ .ceiling = 40 * gib, .active = 10 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 20 * gib, .prompt = 4 * gib, .restore = 6 * gib }, .prompt);
    var b: Record = .{};
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
    rs.finish(&a);
    try testing.expectEqual(@as(u64, 0), a.unreserved());
    try testing.expectEqual(reserve.Verdict.start, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
    rs.release(&a);
    try testing.expect(!a.linked);
}

test "reserve: a grow's old buffer ends with the grow; its new rows stay the slot's" {
    var m: Machine = .{};
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    m.hold(&a, 10 * gib);
    const grow = reserve_live.growTerms(.{ .cap = 2048, .bytes = 3 * gib, .old = 1 * gib });
    rs.admit(&a, grow, .decode);
    _ = rs.read();
    try testing.expectEqual(withMargin(3 * gib), a.unreserved());
    // The grow evaluated: the old layer is gone, the new rows are held.
    rs.endClaim(&a, 1 * gib);
    m.hold(&a, 12 * gib);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), a.unreserved());
}

test "reserve: a grow that does not fit while another prompt prefills waits; the prefill ends on its own" {
    var m: Machine = .{ .live = .{ .ceiling = 20 * gib, .active = 20 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var decoding: Record = .{};
    var prefilling: Record = .{};
    rs.admit(&decoding, .{}, .decode);
    rs.admit(&prefilling, .{ .persistent = 2 * gib }, .prompt);
    rs.wait(&decoding, .{ .persistent = 1 * gib }, .grow);
    // The prefill hosting the tick will finish and free its working set: no refusal.
    try testing.expect(rs.refuseOne() == null);
    rs.finish(&prefilling);
    rs.release(&prefilling);
    try testing.expectEqual(&decoding, rs.refuseOne().?);
}

test "reserve: a grow the hot cache's eviction credit covers evicts instead of waiting" {
    var m: Machine = .{ .live = .{ .ceiling = 20 * gib, .active = 19 * gib, .credit = 6 * gib } };
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    rs.admit(&a, .{}, .decode);
    try testing.expectEqual(reserve.Verdict.evict, rs.check(&a, .{ .persistent = 3 * gib }, .decode, .grow).verdict);
    m.live.credit = 0;
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&a, .{ .persistent = 3 * gib }, .decode, .grow).verdict);
}

test "reserve: an unpriced slot's one estimate counts until release, less what it holds" {
    var m: Machine = .{};
    var rs = reserve.Reserve.init(m.env());
    var a: Record = .{};
    // D1 (d): one persistent term, today's estimate.
    rs.admit(&a, .{ .persistent = 16 * gib }, .prompt);
    rs.enterDecode(&a);
    m.hold(&a, 5 * gib);
    _ = rs.read();
    try testing.expectEqual(withMargin(11 * gib), a.unreserved());
    // Past its estimate nothing more is reserved (the part a priced model's grows cover).
    m.hold(&a, 20 * gib);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), a.unreserved());
    rs.release(&a);
    try testing.expect(rs.records == null);
}

/// A scheduler around a reserve over `m`: only the fields `reserve_live`'s record events touch.
fn schedulerOver(sch: *Scheduler, bound: *reserve_live.Bound, m: *Machine) void {
    sch.io = testing.io;
    sch.queue_mu = .init;
    bound.* = .{ .reserve = .init(m.env()) };
    sch.reserve = bound;
}

test "reserve: a slot put back in pending before it ran (a boundary tail too long) leaves its record" {
    var m: Machine = .{};
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    var slot: Slot = undefined;
    slot.rec = .{};
    bound.reserve.admit(&slot.rec, .{ .persistent = 6 * gib, .restore = 2 * gib }, .prompt);
    reserve_live.unstart(&sch, &slot);
    try testing.expect(!slot.rec.linked);
    try testing.expectEqual(reserve.Phase.idle, slot.rec.phase);
    try testing.expect(bound.reserve.records == null);
}

test "reserve: a client cancel during decode (complete, no finishSlot) stops the slot counting and drops its grow" {
    var m: Machine = .{};
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    var slot: Slot = undefined;
    slot.rec = .{};
    bound.reserve.admit(&slot.rec, .{ .persistent = 6 * gib, .decode = 1 * gib }, .decode);
    bound.reserve.wait(&slot.rec, .{ .persistent = 1 * gib }, .grow);
    sch.queue_mu.lockUncancelable(sch.io);
    reserve_live.finish(&sch, &slot, true);
    sch.queue_mu.unlock(sch.io);
    try testing.expectEqual(reserve.Phase.finished, slot.rec.phase);
    try testing.expect(bound.reserve.grows.head == null);
    try testing.expectEqual(@as(u64, 0), slot.rec.unreserved());
}

test "reserve: a commit hands the slot's bytes over, and its copy's claim ends with the commit" {
    var m: Machine = .{};
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    var slot: Slot = undefined;
    slot.rec = .{};
    bound.reserve.admit(&slot.rec, .{ .persistent = 6 * gib }, .decode);
    try testing.expectEqual(reserve_live.Start.started, reserve_live.claim(&sch, &slot.rec, 2 * gib, .running));
    try testing.expectEqual(2 * gib, slot.rec.terms.claim);
    reserve_live.endClaim(&sch, &slot.rec, 2 * gib);
    reserve_live.handOver(&sch, &slot);
    try testing.expectEqual(@as(u64, 0), slot.rec.unreserved());
    // A slot record stays until the cleanup drain releases it.
    try testing.expect(slot.rec.linked);
}
