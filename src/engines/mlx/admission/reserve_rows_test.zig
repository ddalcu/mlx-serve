//! The reserve's contract over recorded accounts: what a check counts, what each event ends, and when a grow waits,
//! gives back or is refused. The reserve runs over the fake recorder (`accounts.Fake`) and a fixed machine reading, so
//! every case is exact and MLX-free; the scheduler cases drive `reserve_live` through a scheduler built around one.

const std = @import("std");
const testing = std.testing;
const reserve = @import("reserve.zig");
const accounts = @import("accounts.zig");
const reserve_live = @import("reserve_live.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;

const Record = reserve.Record;
const Terms = reserve.Terms;
const withMargin = reserve.withMargin;
const gib: u64 = 1 << 30;

/// The fixture reserve, and one buffer per record standing for what it holds now.
const Machine = struct {
    f: reserve.Fixture,
    bufs: [8]struct { r: ?*const Record = null, id: usize = 0 } = @splat(.{}),

    fn init(ceiling: u64) Machine {
        return .{ .f = reserve.Fixture.init(ceiling) };
    }

    fn deinit(m: *Machine) void {
        m.f.deinit();
    }

    /// `r`'s keep account holds `bytes` from now (one buffer; the old one freed).
    fn hold(m: *Machine, rs: *reserve.Reserve, r: *Record, bytes: u64) void {
        if (rs.resolve(r.keep) == null) r.keep = rs.open(.keep).?;
        for (&m.bufs) |*b| if (b.r == null or b.r.? == r) {
            if (b.id != 0) m.f.fake.free(b.id) catch unreachable;
            m.f.fake.clearPool();
            b.* = .{ .r = r, .id = if (bytes > 0) m.f.allocIn(r.keep, bytes) else 0 };
            return;
        };
    }

    /// Bytes held by no record (the process's), as one buffer.
    fn other(m: *Machine, rs: *reserve.Reserve, bytes: u64) usize {
        const p: accounts.Handle = .{ .index = accounts.process, .gen = 1 };
        _ = rs;
        return m.f.allocIn(p, bytes);
    }
};

test "reserve contract: a checkout's restored rows are the slot's, so a sibling's check counts only what the slot still lacks" {
    var m = Machine.init(60 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 30 * gib);
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .prompt);
    // 6 GiB of A's 10 GiB came from a checkout: held, counted once.
    m.hold(&rs, &a, 6 * gib);
    var b: Record = .{};
    _ = rs.read();
    try testing.expectEqual(30 * gib + 10 * gib + 8 * gib, rs.need(&b, .{ .persistent = 8 * gib }, .prompt, .new_work));
    try testing.expectEqual(reserve.Verdict.start, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
}

test "reserve contract: what a record still needs follows its own held bytes, not how other owners' bytes moved" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    _ = rs.read();
    const before = rs.footprint(&a).bytes;
    // Another owner allocates 30 GiB, then frees 25: A holds nothing more.
    const x = m.other(&rs, 30 * gib);
    _ = rs.read();
    try testing.expectEqual(before, rs.footprint(&a).bytes);
    try m.f.fake.free(x);
    _ = rs.read();
    try testing.expectEqual(before, rs.footprint(&a).bytes);
    // A allocates its first 4 GiB: its footprint stays its price, 4 GiB of it held.
    m.hold(&rs, &a, 4 * gib);
    _ = rs.read();
    try testing.expectEqual(6 * gib, a.unreserved());
}

test "reserve contract: with no slot decoding, a prefilling slot's terms and a waiting prompt's entry still count" {
    var m = Machine.init(40 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 10 * gib);
    var prefilling: Record = .{};
    rs.admit(&prefilling, .{ .persistent = 8 * gib, .prompt = 2 * gib }, .prompt);
    var waiting: Record = .{};
    rs.wait(&waiting, .{ .persistent = 4 * gib }, .new_work);
    var c: Record = .{};
    _ = rs.read();
    // The prefill's exact KV bare and its working set at 5/4, the queued entry, C's own: no sibling margin (D4).
    try testing.expectEqual(10 * gib + 8 * gib + withMargin(2 * gib) + 4 * gib + 1 * gib, rs.need(&c, .{ .persistent = 1 * gib }, .prompt, .new_work));
}

test "reserve contract: a decoding record's unheld bytes count however many tokens it has decoded" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 12 * gib, .decode = 3 * gib }, .prompt);
    rs.enterDecode(&a);
    // A restored, still shared prefix: none of A's KV is its own yet, past any token count.
    _ = rs.read();
    try testing.expectEqual(12 * gib + withMargin(3 * gib), a.unreserved());
    m.hold(&rs, &a, 12 * gib);
    _ = rs.read();
    try testing.expectEqual(withMargin(3 * gib), a.unreserved());
}

test "reserve contract: a prompt refused before any restore leaves no record behind" {
    var m = Machine.init(10 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 9 * gib);
    var a: Record = .{};
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&a, .{ .persistent = 20 * gib }, .prompt, .new_work).verdict);
    try testing.expect(!a.linked);
    try testing.expect(rs.records == null);
}

test "reserve contract: a slot that ends in its prefill (cancelled or failed) stops counting at finish and goes at release" {
    var m = Machine.init(40 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 10 * gib);
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 20 * gib, .prompt = 4 * gib, .restore = 6 * gib }, .prompt);
    var b: Record = .{};
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
    rs.finish(&a);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), a.unreserved());
    try testing.expectEqual(reserve.Verdict.start, rs.check(&b, .{ .persistent = 8 * gib }, .prompt, .new_work).verdict);
    rs.release(&a);
    try testing.expect(!a.linked);
}

test "reserve contract: a grow's old layer ends with the grow; its new rows stay the slot's" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .persistent = 10 * gib }, .decode);
    m.hold(&rs, &a, 10 * gib);
    const grow = reserve_live.growTerms(.{ .cap = 2048, .bytes = 3 * gib, .old = 1 * gib });
    rs.admit(&a, grow, .decode);
    _ = rs.read();
    // Exact layout bytes: no margin on the grow.
    try testing.expectEqual(3 * gib, a.unreserved());
    rs.endExact(&a, 1 * gib);
    m.hold(&rs, &a, 12 * gib);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), a.unreserved());
}

test "reserve contract: a grow that does not fit while another prompt prefills waits; the prefill ends on its own" {
    var m = Machine.init(20 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 20 * gib);
    var decoding: Record = .{};
    var prefilling: Record = .{};
    rs.admit(&decoding, .{}, .decode);
    rs.admit(&prefilling, .{ .persistent = 2 * gib }, .prompt);
    rs.wait(&decoding, .{ .persistent = 1 * gib }, .grow);
    try testing.expect(rs.refuseOne() == null);
    rs.finish(&prefilling);
    rs.release(&prefilling);
    try testing.expectEqual(&decoding, rs.refuseOne().?);
}

test "reserve contract: a grow the hot cache's give-back covers asks for it instead of waiting" {
    var m = Machine.init(20 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    _ = m.other(&rs, 13 * gib);
    const e = rs.open(.entry).?;
    const eb = m.f.allocIn(e, 6 * gib);
    var a: Record = .{};
    rs.admit(&a, .{}, .decode);
    try testing.expectEqual(reserve.Verdict.evict, rs.check(&a, .{ .persistent = 3 * gib }, .decode, .grow).verdict);
    try m.f.fake.free(eb);
    _ = m.other(&rs, 6 * gib);
    try testing.expectEqual(reserve.Verdict.wait, rs.check(&a, .{ .persistent = 3 * gib }, .decode, .grow).verdict);
}

test "reserve contract: an unpriced slot's one estimate counts at 5/4 until release, less what it holds" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var rs = m.f.reserve();
    var a: Record = .{};
    rs.admit(&a, .{ .estimate = 16 * gib }, .prompt);
    rs.enterDecode(&a);
    m.hold(&rs, &a, 5 * gib);
    _ = rs.read();
    try testing.expectEqual(withMargin(11 * gib), a.unreserved());
    m.hold(&rs, &a, 20 * gib);
    _ = rs.read();
    try testing.expectEqual(@as(u64, 0), a.unreserved());
    rs.release(&a);
    try testing.expect(rs.records == null);
}

/// A scheduler around a reserve over `m`: only the fields `reserve_live`'s record events touch.
fn schedulerOver(sch: *Scheduler, bound: *reserve_live.Bound, m: *Machine) void {
    sch.io = testing.io;
    sch.queue_mu = .init;
    bound.* = .{ .reserve = m.f.reserve() };
    sch.reserve = bound;
}

test "reserve contract: a slot put back in pending before it ran (a boundary tail too long) leaves its record" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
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

test "reserve contract: a client cancel during decode (complete, no finishSlot) stops the slot counting and drops its grow" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    var slot: Slot = undefined;
    slot.rec = .{};
    bound.reserve.admit(&slot.rec, .{ .persistent = 6 * gib, .decode = 1 * gib }, .decode);
    bound.reserve.wait(&slot.rec, .{ .persistent = 1 * gib }, .grow);
    sch.queue_mu.lockUncancelable(sch.io);
    reserve_live.finish(&sch, &slot, true);
    _ = bound.reserve.read();
    sch.queue_mu.unlock(sch.io);
    try testing.expectEqual(reserve.Phase.finished, slot.rec.phase);
    try testing.expect(bound.reserve.grows.head == null);
    try testing.expectEqual(@as(u64, 0), slot.rec.unreserved());
}

test "reserve contract: a commit's copy is claimed at its layout bytes and ends with the commit" {
    var m = Machine.init(100 * gib);
    defer m.deinit();
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    var slot: Slot = undefined;
    slot.rec = .{};
    bound.reserve.admit(&slot.rec, .{ .persistent = 6 * gib }, .decode);
    try testing.expectEqual(reserve_live.Start.started, reserve_live.claimExact(&sch, &slot.rec, 2 * gib, .running));
    try testing.expectEqual(2 * gib, slot.rec.terms.exact);
    reserve_live.endExact(&sch, &slot.rec, 2 * gib);
    reserve_live.handOver(&sch, &slot);
    _ = bound.reserve.read();
    try testing.expectEqual(@as(u64, 0), slot.rec.unreserved());
    try testing.expect(slot.rec.linked);
}

test "reserve contract: a bank's fill room is the room less every owner's footprint; its claim lands on the load" {
    var m = Machine.init(40 * gib);
    defer m.deinit();
    var sch: Scheduler = undefined;
    var bound: reserve_live.Bound = undefined;
    schedulerOver(&sch, &bound, &m);
    // A prompt has claimed 10 GiB of KV and allocated none of it; the process holds 5 GiB.
    _ = m.other(&bound.reserve, 5 * gib);
    var prompt: Record = .{};
    bound.reserve.admit(&prompt, .{ .persistent = 10 * gib }, .prompt);
    // The load itself claims its 8 GiB of weights.
    bound.reserve.admit(&bound.load, .{ .exact = 8 * gib }, .prompt);
    try testing.expectEqual(40 * gib - 5 * gib - 10 * gib - 8 * gib, reserve_live.bankRoom(&sch));
    try testing.expect(reserve_live.bankClaim(&sch, 6 * gib));
    try testing.expectEqual(8 * gib + 6 * gib, bound.load.terms.exact);
    try testing.expect(!reserve_live.bankClaim(&sch, 12 * gib));
}
