//! The run queue the router consults before a load: a lab run's request registers here for its lifetime, and a
//! prod request waits for, or preempts, the runs in its way. `Running.submit` attaches the request's stream
//! through the conn thread's `current`, so preemption reaches requests on every surface.

const std = @import("std");
const runs = @import("runs.zig");
pub const config = @import("config.zig");
const Config = config.Config;
const Stream = @import("../engines/stream.zig").Stream;
const io_util = @import("../../sdk/util/io_util.zig");
const json_text = @import("../../sdk/util/json_text.zig");

/// One in-flight request of a run, on its conn thread's stack.
pub const Live = struct {
    queue: *Queue,
    /// Borrowed from the request buffer.
    run_id: []const u8,
    stream: ?*Stream = null,
    preempted: bool = false,
    next: ?*Live = null,
};

threadlocal var current: ?*Live = null;

/// Set by `serve()`; null outside serve mode.
pub var global: ?*Queue = null;

pub const Queue = struct {
    io: std.Io,
    config: Config,
    table: runs.Table = .{},
    mu: std.Io.Mutex = .init,
    live: ?*Live = null,
    /// Monotonic ms an exclusive hold lasts until; 0 = none. Under `mu`.
    held_until_ms: i64 = 0,
    /// Moves at every `hold` and `unhold`: a `POST` answers only for the hold it took. Under `mu`.
    hold_gen: u64 = 0,
    /// `ensureLoaded` calls between `beginLoad` and `endLoad`. Under `mu`.
    loads: u32 = 0,

    pub const POLL_MS = 250;
    pub const Hold = enum { go, wait, refuse };

    pub fn init(io: std.Io, cfg: Config) Queue {
        return .{ .io = io, .config = cfg, .table = .{ .policy = cfg.policy } };
    }

    pub fn deinit(q: *Queue) void {
        q.config.deinit();
    }

    /// Records the request in its run and makes it this thread's `current` until `leave`. A run prod already
    /// stopped answers `error.Preempted`, so the lab retries it under a new id. A null `prod_accepts` keeps the
    /// run's last answer: the router knows it only once the model is loaded.
    pub fn enter(q: *Queue, live: *Live, m: runs.Marks, prod_accepts: ?bool, now_ms: i64) !void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        try q.table.enter(q.io, m, now_ms);
        if (prod_accepts) |a| q.table.setProdAccepts(q.io, m.id, a);
        live.next = q.live;
        q.live = live;
        current = live;
    }

    /// The router's gate before a load: every request waits out an exclusive hold, then prod waits or
    /// preempts; a run's request enters (`true`, `leave` after). One request cannot be both.
    pub fn admit(q: *Queue, live: *Live, prod: bool, run: ?runs.Marks) !bool {
        if (prod and run != null) return error.RunWithPriority;
        try q.waitForRelease();
        if (prod) {
            q.admitProd();
            return false;
        }
        const m = run orelse return false;
        live.* = .{ .queue = q, .run_id = m.id };
        try q.enter(live, m, null, io_util.nowMsMonotonic(q.io));
        return true;
    }

    pub fn waitForRelease(q: *Queue) !void {
        const arrived = io_util.nowMsMonotonic(q.io);
        while (true) switch (q.holdStep(arrived, io_util.nowMsMonotonic(q.io))) {
            .go => break,
            .wait => std.Io.sleep(q.io, .fromMilliseconds(POLL_MS), .awake) catch return error.ExclusiveHeld,
            .refuse => return error.ExclusiveHeld,
        };
    }

    /// Once the run's model is loaded: whether prod may use it as the run left it.
    pub fn noteLoaded(q: *Queue, live: *Live, model_id: []const u8, ctx: u32) void {
        q.table.setProdAccepts(q.io, live.run_id, q.config.acceptsForProd(model_id, ctx));
    }

    /// The profile the request needs its model loaded with, null = as it is: a run's own ("" = the model's
    /// settings); prod's is "" unless it accepts the model as loaded, whatever run marks it carries.
    pub fn wantProfile(q: *const Queue, prod: bool, run: ?runs.Marks, model_id: []const u8, ctx: u32) ?[]const u8 {
        if (prod) return if (q.config.acceptsForProd(model_id, ctx)) null else "";
        if (run) |m| return m.profile orelse "";
        return null;
    }

    /// Around every `ensureLoaded`: refused under a hold, and counted until `endLoad` so a hold taken meanwhile
    /// waits for it. Never waits itself: the caller may hold a model the hold's unload is waiting for.
    pub fn beginLoad(q: *Queue) error{ExclusiveHeld}!void {
        return q.beginLoadAt(io_util.nowMsMonotonic(q.io));
    }

    fn beginLoadAt(q: *Queue, now_ms: i64) error{ExclusiveHeld}!void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (now_ms < q.held_until_ms) return error.ExclusiveHeld;
        q.loads += 1;
    }

    pub fn endLoad(q: *Queue) void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        q.loads -= 1;
    }

    /// `POST /v1/lab/exclusive`: refuses new loads for `exclusive_ttl_ms`, itself refused inside a blocked
    /// window. The token names this hold to `drainLoads`, `holdLeftSecs` and `unholdIf`.
    pub fn hold(q: *Queue, now_ms: i64, local_minute: u16) error{ExclusiveBlocked}!u64 {
        if (q.config.exclusiveBlocked(local_minute)) return error.ExclusiveBlocked;
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        q.held_until_ms = now_ms + q.config.exclusive_ttl_ms;
        q.hold_gen += 1;
        return q.hold_gen;
    }

    pub fn unhold(q: *Queue) void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        q.held_until_ms = 0;
        q.hold_gen += 1;
    }

    /// `unhold`, unless the hold is no longer `token`'s.
    pub fn unholdIf(q: *Queue, token: u64) void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (q.hold_gen != token) return;
        q.held_until_ms = 0;
        q.hold_gen += 1;
    }

    /// Waits, off the mutex, for the loads that began before hold `token`; none begins after it.
    /// `error.HoldLost` once the hold expired or was replaced.
    pub fn drainLoads(q: *Queue, token: u64) error{HoldLost}!void {
        while (true) switch (q.drainStep(token, io_util.nowMsMonotonic(q.io))) {
            .clear => return,
            .busy => std.Io.sleep(q.io, .fromMilliseconds(POLL_MS), .awake) catch return error.HoldLost,
            .lost => return error.HoldLost,
        };
    }

    const Drain = enum { clear, busy, lost };

    fn drainStep(q: *Queue, token: u64, now_ms: i64) Drain {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (q.hold_gen != token or now_ms >= q.held_until_ms) return .lost;
        return if (q.loads == 0) .clear else .busy;
    }

    /// The time left of hold `token`, rounded up to whole seconds; null once it expired or was replaced.
    pub fn holdLeftSecs(q: *Queue, token: u64, now_ms: i64) ?i64 {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (q.hold_gen != token or now_ms >= q.held_until_ms) return null;
        return @divTrunc(q.held_until_ms - now_ms + 999, 1000);
    }

    pub const ExclusiveView = struct { held: bool, remaining_secs: i64 };

    /// Whether an exclusive hold is on at `now_ms`, and its time left rounded up to whole seconds.
    pub fn exclusiveView(q: *Queue, now_ms: i64) ExclusiveView {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (now_ms >= q.held_until_ms) return .{ .held = false, .remaining_secs = 0 };
        return .{ .held = true, .remaining_secs = @divTrunc(q.held_until_ms - now_ms + 999, 1000) };
    }

    fn holdStep(q: *Queue, arrived_ms: i64, now_ms: i64) Hold {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        if (now_ms >= q.held_until_ms) return .go;
        return if (now_ms - arrived_ms >= q.config.exclusive_wait_ms) .refuse else .wait;
    }

    pub fn leave(q: *Queue, live: *Live) void {
        q.leaveAt(live, io_util.nowMsMonotonic(q.io));
    }

    fn leaveAt(q: *Queue, live: *Live, now_ms: i64) void {
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        var at = &q.live;
        while (at.*) |l| : (at = &l.next) if (l == live) {
            at.* = l.next;
            q.table.leave(q.io, live.run_id, now_ms);
            break;
        };
        if (current == live) current = null;
    }

    /// A prod request's turn: waits while a run it may wait for is in its way, preempting the ones it may not.
    pub fn admitProd(q: *Queue) void {
        const arrived = io_util.nowMsMonotonic(q.io);
        while (q.prodStep(arrived, io_util.nowMsMonotonic(q.io)) == .wait)
            std.Io.sleep(q.io, .fromMilliseconds(POLL_MS), .awake) catch return;
    }

    fn prodStep(q: *Queue, arrived_ms: i64, now_ms: i64) runs.Verdict {
        var buf: [runs.Table.MAX_RUNS][]const u8 = undefined;
        var stopped: std.ArrayList([]const u8) = .initBuffer(&buf);
        // Keep stopped IDs stable until every matching live request has been marked.
        q.mu.lockUncancelable(q.io);
        defer q.mu.unlock(q.io);
        const v = q.table.prodVerdict(q.io, arrived_ms, now_ms, &stopped);
        if (stopped.items.len > 0) {
            var it = q.live;
            while (it) |l| : (it = l.next) for (stopped.items) |id| if (std.mem.eql(u8, l.run_id, id)) {
                l.preempted = true;
                if (l.stream) |s| s.preempt();
            };
        }
        return v;
    }
};

/// The body of `GET /v1/lab/runs`: the exclusive hold and the runs not over. Outside serve mode (`q` null) it is empty.
pub fn renderRuns(gpa: std.mem.Allocator, q: ?*Queue, now_ms: i64) ![]u8 {
    var rows: [runs.Table.MAX_RUNS]runs.Row = undefined;
    var n: usize = 0;
    var ex: Queue.ExclusiveView = .{ .held = false, .remaining_secs = 0 };
    if (q) |queue| {
        n = queue.table.snapshot(queue.io, now_ms, &rows);
        ex = queue.exclusiveView(now_ms);
    }
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{{\"exclusive\":{{\"held\":{},\"remaining_secs\":{d}}},\"runs\":[", .{ ex.held, ex.remaining_secs });
    for (rows[0..n], 0..) |r, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"id\":");
        try json_text.appendJsonString(gpa, &out, r.id());
        try out.print(gpa, ",\"age_secs\":{d},\"estimate_secs\":{d},\"idle_secs\":{d},\"live\":{d},\"end_sent\":{},\"prod_accepts\":{},\"preempted\":{}}}", .{
            @divTrunc(@max(now_ms - r.run.started_ms, 0), 1000),
            @divTrunc(r.run.estimate_ms, 1000),
            @divTrunc(@max(now_ms - r.run.last_seen_ms, 0), 1000),
            r.run.live,
            r.run.end_sent,
            r.run.prod_accepts,
            r.preempted,
        });
    }
    try out.appendSlice(gpa, "]}");
    return out.toOwnedSlice(gpa);
}

/// `Running.submit`: the conn thread's run request, if any, now has a stream. A request preempted before it got
/// one is preempted at once.
pub fn attach(stream: *Stream) void {
    const l = current orelse return;
    l.queue.mu.lockUncancelable(l.queue.io);
    defer l.queue.mu.unlock(l.queue.io);
    l.stream = stream;
    if (l.preempted) stream.preempt();
}

/// `Running.done`, before the stream is let go.
pub fn detach() void {
    const l = current orelse return;
    l.queue.mu.lockUncancelable(l.queue.io);
    defer l.queue.mu.unlock(l.queue.io);
    l.stream = null;
}

const Tm = extern struct { sec: c_int, min: c_int, hour: c_int, rest: [13]c_long };
extern "c" fn _localtime64_s(result: *Tm, timer: *const i64) c_int;
extern "c" fn localtime_r(timer: *const i64, result: *Tm) ?*Tm;

/// Minutes past local midnight, for `exclusive_blocked`.
pub fn localMinute(io: std.Io) u16 {
    const now = io_util.nowSecs(io);
    var tm: Tm = undefined;
    const ok = if (@import("builtin").os.tag == .windows) _localtime64_s(&tm, &now) == 0 else localtime_r(&now, &tm) != null;
    if (!ok) return 0;
    return @intCast(tm.hour * 60 + tm.min);
}

const t = std.testing;

test "run queue: prod preempts a long run's live requests on every attached stream, and its next request is refused" {
    const io = t.io;
    var q = Queue.init(io, Config.defaults(t.allocator));
    defer q.deinit();
    var live: Live = .{ .queue = &q, .run_id = "long" };
    try q.enter(&live, .{ .id = "long", .estimate_s = 600 }, false, 0);
    defer q.leave(&live);
    const s = try Stream.create(t.allocator, io);
    defer s.release();
    attach(s);
    try t.expectEqual(runs.Verdict.proceed, q.prodStep(1_000, 1_000));
    try t.expectEqualStrings("preempted", s.finish_reason);
    detach();
    var again: Live = .{ .queue = &q, .run_id = "long" };
    try t.expectError(error.Preempted, q.enter(&again, .{ .id = "long" }, false, 2_000));
}

test "run queue: a request preempted before its submit is preempted as it attaches" {
    const io = t.io;
    var q = Queue.init(io, Config.defaults(t.allocator));
    defer q.deinit();
    var live: Live = .{ .queue = &q, .run_id = "long" };
    try q.enter(&live, .{ .id = "long", .estimate_s = 600 }, false, 0);
    defer q.leave(&live);
    _ = q.prodStep(1_000, 1_000);
    const s = try Stream.create(t.allocator, io);
    defer s.release();
    attach(s);
    try t.expectEqualStrings("preempted", s.finish_reason);
    detach();
}

test "run queue: prod waits beside a short run and a run on a model it accepts, and leave unregisters" {
    const io = t.io;
    var q = Queue.init(io, Config.defaults(t.allocator));
    defer q.deinit();
    var short: Live = .{ .queue = &q, .run_id = "short" };
    try q.enter(&short, .{ .id = "short", .estimate_s = 60 }, false, 0);
    q.leave(&short);
    var shared: Live = .{ .queue = &q, .run_id = "shared" };
    try q.enter(&shared, .{ .id = "shared", .estimate_s = 600 }, true, 0);
    q.leave(&shared);
    try t.expect(q.live == null and current == null);
    try t.expectEqual(runs.Verdict.wait, q.prodStep(10_000, 10_000));
}

test "run queue: admit enters a run's request, lets unmarked traffic by, and a prod request past an accepted run" {
    const io = t.io;
    var q = Queue.init(io, try Config.parse(t.allocator, "{\"prod_accepts\": [\"m\"], \"prod_min_ctx\": 100}"));
    defer q.deinit();
    var live: Live = undefined;
    try t.expect(!try q.admit(&live, false, null));
    try t.expect(try q.admit(&live, false, .{ .id = "r", .estimate_s = 600 }));
    q.noteLoaded(&live, "m", 100);
    q.leave(&live);
    try t.expect(!try q.admit(&live, true, null)); // returns at once: prod accepts the run's model
    try t.expect(try q.admit(&live, false, .{ .id = "r" }));
    q.noteLoaded(&live, "m", 99);
    q.leave(&live);
    const now = io_util.nowMsMonotonic(io);
    _ = q.prodStep(now, now); // the context fell under the floor: prod stops the run
    try t.expectError(error.Preempted, q.admit(&live, false, .{ .id = "r" }));
}

test "run queue: a run wants its own profile, prod the model's settings unless it accepts the load, others take it as it is" {
    var q = Queue.init(t.io, try Config.parse(t.allocator, "{\"prod_accepts\": [\"m\"], \"prod_min_ctx\": 100}"));
    defer q.deinit();
    try t.expectEqualStrings("{\"mtp\":false}", q.wantProfile(false, .{ .id = "r", .profile = "{\"mtp\":false}" }, "m", 100).?);
    try t.expectEqualStrings("", q.wantProfile(false, .{ .id = "r" }, "m", 100).?);
    try t.expect(q.wantProfile(true, null, "m", 100) == null);
    try t.expectEqualStrings("", q.wantProfile(true, null, "m", 99).?);
    try t.expectEqualStrings("", q.wantProfile(true, null, "other", 1 << 20).?);
    try t.expect(q.wantProfile(false, null, "other", 0) == null);
    // Prod never takes a run's profile.
    try t.expect(q.wantProfile(true, .{ .id = "r", .profile = "{\"mtp\":false}" }, "m", 100) == null);
    try t.expectEqualStrings("", q.wantProfile(true, .{ .id = "r", .profile = "{\"mtp\":false}" }, "m", 99).?);
}

test "run queue: a request marked both prod and a run's is refused, and registers nothing" {
    var q = Queue.init(t.io, Config.defaults(t.allocator));
    defer q.deinit();
    var live: Live = undefined;
    try t.expectError(error.RunWithPriority, q.admit(&live, true, .{ .id = "r", .estimate_s = 600 }));
    try t.expect(q.live == null and current == null);
    try t.expectEqual(@as(usize, 0), q.table.n);
}

test "run queue: prod waits for a run whose request is still generating past its estimate or its end header, then preempts" {
    const io = t.io;
    var q = Queue.init(io, Config.defaults(t.allocator));
    defer q.deinit();
    var slow: Live = .{ .queue = &q, .run_id = "slow" };
    try q.enter(&slow, .{ .id = "slow", .estimate_s = 10 }, false, 0);
    var last: Live = .{ .queue = &q, .run_id = "last" };
    try q.enter(&last, .{ .id = "last", .estimate_s = 10, .end = true }, false, 0);
    const s = try Stream.create(t.allocator, io);
    defer s.release();
    attach(s); // `current` is "last"
    try t.expectEqual(runs.Verdict.wait, q.prodStep(20_000, 20_000));
    try t.expect(!std.mem.eql(u8, s.finish_reason, "preempted"));

    q.leaveAt(&slow, 21_000);
    try t.expectEqual(runs.Verdict.wait, q.prodStep(20_000, 109_999)); // "slow" is over, "last" still generating
    try t.expectEqual(runs.Verdict.proceed, q.prodStep(20_000, 110_000));
    try t.expectEqualStrings("preempted", s.finish_reason);
    detach();
    q.leaveAt(&last, 111_000);
    var rows: [2]runs.Row = undefined;
    try t.expectEqual(@as(usize, 1), q.table.snapshot(io, 110_000 + runs.Table.STOPPED_KEEP_MS - 1, &rows));
    try t.expectEqualStrings("last", rows[0].id()); // stopped: its end header does not free the id early
    try t.expect(rows[0].preempted);
    try t.expectEqual(@as(usize, 0), q.table.snapshot(io, 110_000 + runs.Table.STOPPED_KEEP_MS, &rows));
}

test "run queue: a hold waits out a load that began before it and refuses the load of a request admitted before it" {
    var q = Queue.init(t.io, try Config.parse(t.allocator, "{\"exclusive_ttl_secs\": 60}"));
    defer q.deinit();
    var live: Live = undefined;
    try t.expect(!try q.admit(&live, false, null)); // admitted, its load not yet begun
    try q.beginLoadAt(500); // another request's load, in flight
    const token = try q.hold(1_000, 12 * 60);
    try t.expectEqual(Queue.Drain.busy, q.drainStep(token, 2_000));
    try t.expectError(error.ExclusiveHeld, q.beginLoadAt(2_000)); // the admitted request reaches its load
    try t.expectEqual(Queue.Drain.busy, q.drainStep(token, 3_000)); // and was never counted
    q.endLoad();
    try t.expectEqual(Queue.Drain.clear, q.drainStep(token, 4_000));
    try q.drainLoads(try q.hold(io_util.nowMsMonotonic(t.io), 12 * 60)); // nothing in flight: returns at once
    try t.expectError(error.ExclusiveHeld, q.beginLoad());
    q.unhold();
    try q.beginLoad();
    q.endLoad();
    try t.expectEqual(@as(u32, 0), q.loads);
}

test "run queue: a hold that expired, was released or was replaced while it drained is lost, and one that held reports the time left" {
    var q = Queue.init(t.io, try Config.parse(t.allocator, "{\"exclusive_ttl_secs\": 60}"));
    defer q.deinit();
    try q.beginLoadAt(0);
    defer q.endLoad();
    const expired = try q.hold(1_000, 12 * 60);
    try t.expectEqual(@as(?i64, 58), q.holdLeftSecs(expired, 3_001));
    try t.expectEqual(Queue.Drain.lost, q.drainStep(expired, 61_000));
    try t.expect(q.holdLeftSecs(expired, 61_000) == null);
    try q.beginLoadAt(61_000); // the hold is over: loads begin again
    q.endLoad();

    const released = try q.hold(100_000, 12 * 60);
    q.unhold();
    try t.expectEqual(Queue.Drain.lost, q.drainStep(released, 101_000));
    try t.expect(q.holdLeftSecs(released, 101_000) == null);

    const older = try q.hold(200_000, 12 * 60);
    const newer = try q.hold(201_000, 12 * 60);
    try t.expect(q.holdLeftSecs(older, 202_000) == null);
    q.unholdIf(older); // not its hold to end
    try t.expectEqual(@as(?i64, 59), q.holdLeftSecs(newer, 202_000));
    try t.expectError(error.HoldLost, q.drainLoads(older));
    q.unholdIf(newer);
    try t.expect(q.holdLeftSecs(newer, 202_000) == null);
    try q.beginLoadAt(202_000);
    q.endLoad();
}

test "run queue: an exclusive hold makes every request wait until it ends, refuses one past the wait cap, and expires" {
    var q = Queue.init(t.io, try Config.parse(t.allocator, "{\"exclusive_ttl_secs\": 60, \"exclusive_wait_secs\": 10, \"exclusive_blocked\": [\"20:45-21:30\"]}"));
    defer q.deinit();
    try t.expect(localMinute(t.io) < 24 * 60);
    try t.expectEqual(Queue.Hold.go, q.holdStep(0, 0));
    try t.expectError(error.ExclusiveBlocked, q.hold(0, 21 * 60));
    _ = try q.hold(1_000, 12 * 60);
    try t.expectEqual(Queue.Hold.wait, q.holdStep(2_000, 5_000));
    try t.expectEqual(Queue.Hold.refuse, q.holdStep(2_000, 12_000));
    q.unhold();
    try t.expectEqual(Queue.Hold.go, q.holdStep(2_000, 5_000));
    _ = try q.hold(1_000, 12 * 60);
    try t.expectEqual(Queue.Hold.go, q.holdStep(61_000, 61_000));
}

test "run queue: GET /v1/lab/runs renders the runs with escaped ids, and an empty queue outside serve mode" {
    const io = t.io;
    const empty = try renderRuns(t.allocator, null, 0);
    defer t.allocator.free(empty);
    try t.expectEqualStrings("{\"exclusive\":{\"held\":false,\"remaining_secs\":0},\"runs\":[]}", empty);

    var q = Queue.init(io, Config.defaults(t.allocator));
    defer q.deinit();
    var live: Live = .{ .queue = &q, .run_id = "bench \"x\"" };
    try q.enter(&live, .{ .id = "bench \"x\"", .estimate_s = 3600 }, false, 0);
    defer q.leave(&live);
    _ = try q.hold(0, 12 * 60);
    const body = try renderRuns(t.allocator, &q, 2_000);
    defer t.allocator.free(body);
    try t.expectEqualStrings("{\"exclusive\":{\"held\":true,\"remaining_secs\":3598},\"runs\":[{\"id\":\"bench \\\"x\\\"\",\"age_secs\":2,\"estimate_secs\":3600,\"idle_secs\":2,\"live\":1,\"end_sent\":false,\"prod_accepts\":false,\"preempted\":false}]}", body);
}
