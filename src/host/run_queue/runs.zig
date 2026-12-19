//! Lab runs that share the server with prod: each `X-MLX-Run: <id>` names one, and a prod request
//! (`X-MLX-Priority: high`) either waits for the run, preempts it, or proceeds beside it.
//! Times are milliseconds on one monotonic clock the caller supplies.

const std = @import("std");

pub const Policy = struct {
    /// The longest a prod request waits for a run, and the most run time it waits for.
    wait_cap_ms: i64 = 90_000,
    /// A run past its estimate is over once it has been quiet this long.
    grace_ms: i64 = 5_000,
};

pub const Verdict = enum { proceed, wait, preempt };

/// A request's `X-MLX-Run*` headers, borrowed from the request buffer.
pub const Marks = struct {
    id: []const u8,
    estimate_s: ?u32 = null,
    end: bool = false,
    /// `X-MLX-Run-Profile`: a JSON object with `model-settings.json`'s per-model keys.
    profile: ?[]const u8 = null,
};

pub const MAX_ID = 64;

pub const Run = struct {
    started_ms: i64,
    estimate_ms: i64,
    last_seen_ms: i64,
    /// `X-MLX-Run-End` arrived.
    end_sent: bool = false,
    /// Prod can use the run's loaded model as it is (`run-queue.json` accepts list + ctx floor).
    prod_accepts: bool = false,
    /// Requests of the run still in flight (`Table.enter` .. `Table.leave`).
    live: u32 = 0,

    /// Never while a request is in flight; `last_seen_ms` then counts from the last one finishing.
    pub fn over(r: Run, p: Policy, now_ms: i64) bool {
        if (r.live > 0) return false;
        if (r.end_sent) return true;
        return now_ms >= r.started_ms + r.estimate_ms and now_ms - r.last_seen_ms >= p.grace_ms;
    }

    /// What a prod request that arrived at `arrived_ms` does about this run at `now_ms`.
    pub fn prodVerdict(r: Run, p: Policy, arrived_ms: i64, now_ms: i64) Verdict {
        if (r.over(p, now_ms) or r.prod_accepts) return .proceed;
        const left_at_arrival = r.started_ms + r.estimate_ms - arrived_ms;
        if (left_at_arrival > p.wait_cap_ms or now_ms - arrived_ms >= p.wait_cap_ms) return .preempt;
        return .wait;
    }
};

/// One run as `Table.snapshot` copies it: its own bytes, so it outlives the table's entry.
pub const Row = struct {
    id_buf: [MAX_ID]u8,
    id_len: usize,
    run: Run,
    preempted: bool,

    pub fn id(r: *const Row) []const u8 {
        return r.id_buf[0..r.id_len];
    }
};

/// The runs the server has seen, by id; a run that is over leaves at the next look.
pub const Table = struct {
    mutex: std.Io.Mutex = .init,
    policy: Policy = .{},
    entries: [MAX_RUNS]Entry = undefined,
    n: usize = 0,

    pub const MAX_RUNS = 16;
    /// How long a stopped run's id keeps refusing requests once none is in flight.
    pub const STOPPED_KEEP_MS = 60_000;

    const Entry = struct {
        id_buf: [MAX_ID]u8,
        id_len: usize,
        run: Run,
        /// Prod stopped it; its later requests are refused, so the lab retries under a new id.
        preempted: bool = false,
        stopped_ms: i64 = 0,

        fn id(e: *const Entry) []const u8 {
            return e.id_buf[0..e.id_len];
        }

        /// A stopped run is kept by its own clock alone: its end header and its grace free nothing.
        fn gone(e: *const Entry, p: Policy, now_ms: i64) bool {
            if (e.preempted) return e.run.live == 0 and now_ms - e.stopped_ms >= STOPPED_KEEP_MS;
            return e.run.over(p, now_ms);
        }
    };

    /// Records one request of run `m.id`. A preempted run's request gets `error.Preempted`.
    pub fn note(self: *Table, io: std.Io, m: Marks, now_ms: i64) error{ Preempted, RunTableFull }!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        _ = try self.noteLocked(m, now_ms);
    }

    /// `note`, and the request counts as in flight until `leave`.
    pub fn enter(self: *Table, io: std.Io, m: Marks, now_ms: i64) error{ Preempted, RunTableFull }!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        (try self.noteLocked(m, now_ms)).run.live += 1;
    }

    pub fn leave(self: *Table, io: std.Io, id: []const u8, now_ms: i64) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const e = self.find(id) orelse return;
        e.run.live -|= 1;
        e.run.last_seen_ms = @max(e.run.last_seen_ms, now_ms);
    }

    fn noteLocked(self: *Table, m: Marks, now_ms: i64) error{ Preempted, RunTableFull }!*Entry {
        self.dropOver(now_ms);
        const e = self.find(m.id) orelse blk: {
            if (self.n == MAX_RUNS) return error.RunTableFull;
            const e = &self.entries[self.n];
            self.n += 1;
            e.* = .{ .id_buf = undefined, .id_len = m.id.len, .run = .{ .started_ms = now_ms, .estimate_ms = 0, .last_seen_ms = now_ms } };
            @memcpy(e.id_buf[0..m.id.len], m.id);
            break :blk e;
        };
        if (e.preempted) return error.Preempted;
        e.run.last_seen_ms = now_ms;
        if (m.estimate_s) |s| e.run.estimate_ms = @as(i64, s) * 1000;
        if (m.end) e.run.end_sent = true;
        return e;
    }

    pub fn setProdAccepts(self: *Table, io: std.Io, id: []const u8, accepts: bool) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.find(id)) |e| e.run.prod_accepts = accepts;
    }

    /// What a prod request that arrived at `arrived_ms` does now. Runs whose own verdict is `.preempt` are
    /// marked stopped and their ids appended to `stopped` (as many as fit); the answer is then the strictest
    /// verdict of the runs left, so `.wait` with ids in `stopped` means "cancel these, then wait".
    pub fn prodVerdict(self: *Table, io: std.Io, arrived_ms: i64, now_ms: i64, stopped: *std.ArrayList([]const u8)) Verdict {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.dropOver(now_ms);
        var worst: Verdict = .proceed;
        for (self.entries[0..self.n]) |*e| {
            if (e.preempted) continue;
            switch (e.run.prodVerdict(self.policy, arrived_ms, now_ms)) {
                .preempt => {
                    e.preempted = true;
                    e.stopped_ms = now_ms;
                    stopped.appendBounded(e.id()) catch {};
                },
                .wait => worst = .wait,
                .proceed => {},
            }
        }
        return worst;
    }

    /// Copies the runs that are not over into `out` (as many as fit), for `GET /v1/lab/runs`. Read-only.
    pub fn snapshot(self: *Table, io: std.Io, now_ms: i64, out: []Row) usize {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var n: usize = 0;
        for (self.entries[0..self.n]) |*e| {
            if (n == out.len) break;
            if (e.gone(self.policy, now_ms)) continue;
            out[n] = .{ .id_buf = e.id_buf, .id_len = e.id_len, .run = e.run, .preempted = e.preempted };
            n += 1;
        }
        return n;
    }

    fn find(self: *Table, id: []const u8) ?*Entry {
        for (self.entries[0..self.n]) |*e| if (std.mem.eql(u8, e.id(), id)) return e;
        return null;
    }

    /// A preempted run stays `STOPPED_KEEP_MS`, so a late request still learns it was stopped.
    fn dropOver(self: *Table, now_ms: i64) void {
        var i: usize = 0;
        while (i < self.n) {
            if (self.entries[i].gone(self.policy, now_ms)) {
                self.n -= 1;
                self.entries[i] = self.entries[self.n];
            } else i += 1;
        }
    }
};

const t = std.testing;

fn run(est_s: i64) Run {
    return .{ .started_ms = 0, .estimate_ms = est_s * 1000, .last_seen_ms = 0 };
}

test "run queue: a run is over at its end header, or past its estimate and quiet for the grace" {
    const p: Policy = .{};
    var r = run(60);
    r.last_seen_ms = 58_000;
    try t.expect(!r.over(p, 59_000)); // inside the estimate
    try t.expect(!r.over(p, 62_000)); // past it, quiet only 4 s
    try t.expect(r.over(p, 63_000));
    r.last_seen_ms = 62_500; // a request past the estimate keeps it alive
    try t.expect(!r.over(p, 63_000));
    r.end_sent = true;
    try t.expect(r.over(p, 63_000));
}

test "run queue: prod waits for a run ending within the cap, preempts a longer one" {
    const p: Policy = .{};
    var r = run(600);
    r.last_seen_ms = 608_000; // still busy at its estimate
    try t.expectEqual(Verdict.preempt, r.prodVerdict(p, 100_000, 100_000)); // 500 s left
    try t.expectEqual(Verdict.wait, r.prodVerdict(p, 520_000, 520_000)); // 80 s left
    try t.expectEqual(Verdict.wait, r.prodVerdict(p, 520_000, 609_999));
}

test "run queue: a waiting prod request preempts once the run overruns the cap" {
    const p: Policy = .{};
    var r = run(600);
    r.last_seen_ms = 608_000; // still busy past its estimate
    try t.expectEqual(Verdict.wait, r.prodVerdict(p, 520_000, 609_000));
    try t.expectEqual(Verdict.preempt, r.prodVerdict(p, 520_000, 610_000));
}

test "run queue: prod proceeds beside a run on a model it accepts, or one that is over" {
    const p: Policy = .{};
    var r = run(600);
    r.prod_accepts = true;
    try t.expectEqual(Verdict.proceed, r.prodVerdict(p, 100_000, 100_000));
    r.prod_accepts = false;
    r.end_sent = true;
    try t.expectEqual(Verdict.proceed, r.prodVerdict(p, 100_000, 100_000));
}

test "run queue: a table preempts every run prod cannot wait for, and refuses their later requests" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    try tab.note(io, .{ .id = "short", .estimate_s = 60 }, 0);
    try tab.note(io, .{ .id = "long", .estimate_s = 600 }, 0);
    try tab.note(io, .{ .id = "shared", .estimate_s = 600 }, 0);
    tab.setProdAccepts(io, "shared", true);
    var buf: [4][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
    try t.expectEqual(Verdict.wait, tab.prodVerdict(io, 10_000, 10_000, &stopped)); // stop "long", wait for "short"
    try t.expectEqual(@as(usize, 1), stopped.items.len);
    try t.expectEqualStrings("long", stopped.items[0]);
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "long" }, 11_000));
    try tab.note(io, .{ .id = "short" }, 11_000);
    stopped.clearRetainingCapacity();
    try t.expectEqual(Verdict.wait, tab.prodVerdict(io, 10_000, 11_000, &stopped));
    try t.expectEqual(@as(usize, 0), stopped.items.len); // stopped once
    try tab.note(io, .{ .id = "short", .end = true }, 20_000);
    try t.expectEqual(Verdict.proceed, tab.prodVerdict(io, 10_000, 20_000, &stopped)); // beside "shared"
}

test "run queue: the table is bounded, and a run that is over frees its entry" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    var name: [8]u8 = undefined;
    for (0..Table.MAX_RUNS) |i| try tab.note(io, .{ .id = try std.fmt.bufPrint(&name, "r{d}", .{i}), .estimate_s = 10 }, 0);
    try t.expectError(error.RunTableFull, tab.note(io, .{ .id = "one-more" }, 1_000));
    try tab.note(io, .{ .id = "r0", .end = true }, 1_000);
    try tab.note(io, .{ .id = "one-more" }, 1_000);
}

test "run queue: a snapshot lists the runs that are not over, and changes nothing" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    try tab.note(io, .{ .id = "cut", .estimate_s = 600 }, 0);
    try tab.note(io, .{ .id = "live", .estimate_s = 600 }, 0);
    try tab.note(io, .{ .id = "stale", .estimate_s = 10 }, 0);
    try tab.note(io, .{ .id = "ended", .estimate_s = 600, .end = true }, 0);
    tab.setProdAccepts(io, "live", true);
    var stopped_buf: [4][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&stopped_buf);
    _ = tab.prodVerdict(io, 0, 0, &stopped); // preempts "cut" only: "live" accepts, "stale" is short
    const n_before = tab.n;

    var rows: [Table.MAX_RUNS]Row = undefined;
    const n = tab.snapshot(io, 20_000, &rows); // "stale" is past its estimate and quiet, "ended" is over
    try t.expectEqual(@as(usize, 2), n);
    try t.expectEqual(n_before, tab.n);
    try t.expect(tab.find("stale") != null); // the snapshot only reads
    try t.expectEqualStrings("cut", rows[0].id());
    try t.expect(rows[0].preempted);
    try t.expect(!rows[0].run.prod_accepts);
    try t.expectEqualStrings("live", rows[1].id());
    try t.expect(!rows[1].preempted);
    try t.expect(rows[1].run.prod_accepts);
    try t.expect(!rows[1].run.end_sent);
    try t.expectEqual(@as(i64, 600_000), rows[1].run.estimate_ms);

    try t.expectEqual(@as(usize, 1), tab.snapshot(io, 20_000, rows[0..1]));
}

test "run queue: a run with a request in flight is not over, past its estimate or after its end header" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    var buf: [4][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
    try tab.enter(io, .{ .id = "slow", .estimate_s = 10 }, 0);
    try tab.enter(io, .{ .id = "last", .estimate_s = 600, .end = true }, 0);
    try t.expectEqual(Verdict.wait, tab.prodVerdict(io, 590_000, 620_000, &stopped)); // both still generating
    var rows: [Table.MAX_RUNS]Row = undefined;
    try t.expectEqual(@as(usize, 2), tab.snapshot(io, 620_000, &rows));
    try t.expectEqual(@as(u32, 1), rows[0].run.live);

    tab.leave(io, "last", 621_000); // ended and done: over at once
    tab.leave(io, "slow", 621_000); // past its estimate: over after the grace, counted from here
    try t.expectEqual(Verdict.wait, tab.prodVerdict(io, 590_000, 625_000, &stopped));
    try t.expectEqual(@as(usize, 1), tab.snapshot(io, 625_000, &rows));
    try t.expectEqualStrings("slow", rows[0].id());
    try t.expectEqual(Verdict.proceed, tab.prodVerdict(io, 590_000, 626_000, &stopped));
    try t.expectEqual(@as(usize, 0), stopped.items.len);
}

test "run queue: a waiting prod request preempts a run still generating past the cap" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    var buf: [4][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
    try tab.enter(io, .{ .id = "slow", .estimate_s = 10 }, 0);
    try t.expectEqual(Verdict.wait, tab.prodVerdict(io, 20_000, 109_999, &stopped));
    try t.expectEqual(Verdict.proceed, tab.prodVerdict(io, 20_000, 110_000, &stopped));
    try t.expectEqualStrings("slow", stopped.items[0]);
}

test "run queue: a stopped run with no request in flight frees its entry after a fixed time, whatever its estimate" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    var name: [8]u8 = undefined;
    for (0..Table.MAX_RUNS) |i| try tab.note(io, .{ .id = try std.fmt.bufPrint(&name, "r{d}", .{i}), .estimate_s = 3600 }, 0);
    try tab.enter(io, .{ .id = "r0" }, 0);
    var buf: [Table.MAX_RUNS][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
    try t.expectEqual(Verdict.proceed, tab.prodVerdict(io, 1_000, 1_000, &stopped));
    try t.expectEqual(@as(usize, Table.MAX_RUNS), stopped.items.len);
    try t.expectError(error.RunTableFull, tab.note(io, .{ .id = "new" }, 1_000 + Table.STOPPED_KEEP_MS - 1));
    try tab.note(io, .{ .id = "new" }, 1_000 + Table.STOPPED_KEEP_MS);
    try t.expectEqual(@as(usize, 2), tab.n); // "r0" stays while its request is in flight
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "r0" }, 2_000 + Table.STOPPED_KEEP_MS));
    tab.leave(io, "r0", 2_000 + Table.STOPPED_KEEP_MS);
    try tab.note(io, .{ .id = "r0" }, 3_000 + Table.STOPPED_KEEP_MS);
}

test "run queue: a stopped run's id is refused for the full keep time, after its end header or past its grace" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tab: Table = .{};
    var buf: [2][]const u8 = undefined;
    var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
    try tab.enter(io, .{ .id = "end", .estimate_s = 600, .end = true }, 0);
    try tab.enter(io, .{ .id = "quiet", .estimate_s = 600 }, 0);
    try t.expectEqual(Verdict.proceed, tab.prodVerdict(io, 1_000, 1_000, &stopped));
    try t.expectEqual(@as(usize, 2), stopped.items.len);
    tab.leave(io, "end", 1_001); // ended and done, which alone would free it at once
    tab.leave(io, "quiet", 1_001);
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "end" }, 1_002));
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "quiet", .estimate_s = 0 }, 1_002));
    var rows: [Table.MAX_RUNS]Row = undefined;
    try t.expectEqual(@as(usize, 2), tab.snapshot(io, 1_000 + Table.STOPPED_KEEP_MS - 1, &rows));
    try t.expect(rows[0].preempted and rows[1].preempted);

    // "quiet" is past its estimate and its grace well before the keep time ends.
    tab.entries[1].run.estimate_ms = 0;
    try t.expectEqualStrings("quiet", tab.entries[1].id());
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "quiet" }, 1_000 + Table.STOPPED_KEEP_MS - 1));
    try t.expectError(error.Preempted, tab.note(io, .{ .id = "end" }, 1_000 + Table.STOPPED_KEEP_MS - 1));
    try t.expectEqual(@as(usize, 0), tab.snapshot(io, 1_000 + Table.STOPPED_KEEP_MS, &rows));
    try tab.note(io, .{ .id = "end" }, 1_000 + Table.STOPPED_KEEP_MS);
    try tab.note(io, .{ .id = "quiet" }, 1_000 + Table.STOPPED_KEEP_MS);
}
