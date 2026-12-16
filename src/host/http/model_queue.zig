//! HTTP admission is per request, including every piece of a transcription.
const std = @import("std");
const Conn = @import("conn.zig").Conn;
const server = @import("server.zig");
const nowMs = @import("../../sdk/util/io_util.zig").nowMsMonotonic;
const testing = std.testing;

pub const Queue = struct {
    limit: u32,
    capacity: u32,
    timeout_ms: i64,
    mutex: std.Io.Mutex = .init,
    waiters: std.DoublyLinkedList = .{},
    counts: Counts = .{},

    const Counts = struct { in_flight: u32 = 0, queued: u32 = 0, rejected: u64 = 0 };
    const Result = enum { admitted, full, timeout, cancelled };
    const Waiter = struct {
        node: std.DoublyLinkedList.Node = .{},
        ready: std.Io.Condition = .init,
    };

    pub fn acquire(self: *Queue, stream: *Conn) Result {
        const io = stream.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.waiters.first == null and self.counts.in_flight < self.limit) {
            self.counts.in_flight += 1;
            return .admitted;
        }
        if (self.counts.queued == self.capacity) {
            self.counts.rejected += 1;
            return .full;
        }

        const deadline = nowMs(io) + self.timeout_ms;
        var waiter: Waiter = .{};
        self.waiters.append(&waiter.node);
        self.counts.queued += 1;
        defer {
            self.waiters.remove(&waiter.node);
            self.counts.queued -= 1;
            self.wakeNext(io);
        }
        while (true) {
            if (server.shutdown_requested.load(.acquire) or stream.peerClosed()) return .cancelled;
            const left = deadline - nowMs(io);
            if (left <= 0) {
                self.counts.rejected += 1;
                return .timeout;
            }
            if (self.waiters.first == &waiter.node and self.counts.in_flight < self.limit) {
                self.counts.in_flight += 1;
                return .admitted;
            }
            // A release signals the head. Wake periodically even without a release to notice a closed socket.
            waiter.ready.waitTimeout(io, &self.mutex, .{ .duration = .{
                .raw = .fromMilliseconds(@min(50, left)),
                .clock = .awake,
            } }) catch |err| switch (err) {
                error.Timeout => {},
                error.Canceled => return .cancelled,
            };
        }
    }

    fn wakeNext(self: *Queue, io: std.Io) void {
        if (self.counts.in_flight == self.limit) return;
        const first: *Waiter = @fieldParentPtr("node", self.waiters.first orelse return);
        first.ready.signal(io);
    }

    pub fn release(self: *Queue, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.counts.in_flight -= 1;
        self.wakeNext(io);
    }

    fn snapshot(self: *Queue, io: std.Io) Counts {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.counts;
    }
};

fn number(text: []const u8) !u32 {
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidModelLimit;
    return std.fmt.parseInt(u32, text, 10) catch error.InvalidModelLimit;
}

pub fn configure(allocator: std.mem.Allocator, spec: []const u8) !void {
    const eq = std.mem.lastIndexOfScalar(u8, spec, '=') orelse return error.InvalidModelLimit;
    const id = spec[0..eq];
    if (id.len == 0 or !std.unicode.utf8ValidateSlice(id) or server.model_queues.contains(id)) return error.InvalidModelLimit;
    for (id) |c| if (std.ascii.isControl(c)) return error.InvalidModelLimit;
    var parts = std.mem.splitScalar(u8, spec[eq + 1 ..], ':');
    const limit = try number(parts.first());
    const capacity = if (parts.next()) |n| try number(n) else std.math.mul(u32, limit, 4) catch return error.InvalidModelLimit;
    const seconds = if (parts.next()) |n| try number(n) else 120;
    if (limit == 0 or seconds == 0 or parts.next() != null) return error.InvalidModelLimit;
    try server.model_queues.put(allocator, id, .{ .limit = limit, .capacity = capacity, .timeout_ms = @as(i64, seconds) * 1000 });
}

pub fn renderPrometheus(io: std.Io, out: *std.Io.Writer) !void {
    if (server.model_queues.count() == 0) return;
    try out.writeAll("# TYPE mlx_serve:model_requests_in_flight gauge\n" ++
        "# TYPE mlx_serve:model_requests_queued gauge\n" ++
        "# TYPE mlx_serve:model_requests_rejected_total counter\n");
    var it = server.model_queues.iterator();
    while (it.next()) |entry| {
        const id = std.json.fmt(entry.key_ptr.*, .{});
        const counts = entry.value_ptr.snapshot(io);
        try out.print("mlx_serve:model_requests_in_flight{{model={f}}} {d}\n" ++
            "mlx_serve:model_requests_queued{{model={f}}} {d}\n" ++
            "mlx_serve:model_requests_rejected_total{{model={f}}} {d}\n", .{ id, counts.in_flight, id, counts.queued, id, counts.rejected });
    }
}

test "model queue: concurrent clients enter in FIFO order and a disconnected waiter leaves" {
    const Client = struct {
        conn: Conn,
        peer: std.posix.fd_t,
        rank: ?usize = null,

        fn run(self: *@This(), q: *Queue, sequence: *std.atomic.Value(usize)) void {
            if (q.acquire(&self.conn) == .admitted) {
                defer q.release(self.conn.io);
                self.rank = sequence.fetchAdd(1, .monotonic);
            }
        }

        fn waitFor(q: *Queue, queued: usize) !void {
            const end = nowMs(testing.io) + 2000;
            while (q.snapshot(testing.io).queued != queued) {
                if (nowMs(testing.io) >= end) return error.WrongQueueDepth;
                @import("../../sdk/util/crt.zig").sleepMs(1);
            }
        }
    };
    var q: Queue = .{ .limit = 2, .capacity = 4, .timeout_ms = 5000 };
    var clients: [6]Client = undefined;
    for (&clients) |*c| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        c.* = .{ .conn = undefined, .peer = sv[1] };
        c.conn.init(.{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, testing.io);
    }
    defer for (&clients) |*c| {
        c.conn.stream.close(testing.io);
        _ = std.c.close(c.peer);
    };
    try testing.expectEqual(.admitted, q.acquire(&clients[0].conn));
    defer q.release(testing.io);
    try testing.expectEqual(.admitted, q.acquire(&clients[1].conn));
    var sequence = std.atomic.Value(usize).init(0);
    {
        var threads: [4]std.Thread = undefined;
        var started: usize = 0;
        defer for (threads[0..started]) |t| t.join();
        defer q.release(testing.io);
        for (&threads, clients[2..], 0..) |*t, *client, i| {
            t.* = try std.Thread.spawn(.{}, Client.run, .{ client, &q, &sequence });
            started += 1;
            try Client.waitFor(&q, i + 1);
        }
        try testing.expectEqual(.full, q.acquire(&clients[0].conn));
        _ = std.c.shutdown(clients[3].peer, 1);
        try Client.waitFor(&q, 3);
        try testing.expectEqual(2, q.snapshot(testing.io).in_flight);
    }
    try testing.expectEqual(0, clients[2].rank.?);
    try testing.expectEqual(null, clients[3].rank);
    try testing.expectEqual(1, clients[4].rank.?);
    try testing.expectEqual(2, clients[5].rank.?);
    try testing.expectEqual(Queue.Counts{ .in_flight = 1, .rejected = 1 }, q.snapshot(testing.io));
}

test "model queue: metrics cover only configured models and escape their names" {
    const queues = &server.model_queues;
    defer queues.clearAndFree(testing.allocator);
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try renderPrometheus(testing.io, &out.writer);
    try testing.expectEqualStrings("", out.written());
    try queues.put(testing.allocator, "org/\"a\\b", .{
        .limit = 2,
        .capacity = 8,
        .timeout_ms = 1000,
        .counts = .{ .in_flight = 2, .queued = 3, .rejected = 5 },
    });
    try renderPrometheus(testing.io, &out.writer);
    for ([_][]const u8{
        \\mlx_serve:model_requests_in_flight{model="org/\"a\\b"} 2
        ,
        \\mlx_serve:model_requests_queued{model="org/\"a\\b"} 3
        ,
        \\mlx_serve:model_requests_rejected_total{model="org/\"a\\b"} 5
        ,
    }) |line| try testing.expect(std.mem.indexOf(u8, out.written(), line) != null);
}

test "model queue: the flag is per id with bounded defaults and explicit overload settings" {
    const queues = &server.model_queues;
    defer queues.clearAndFree(testing.allocator);
    try configure(testing.allocator, "org/speech=16");
    const speech = queues.getPtr("org/speech").?;
    try testing.expectEqual(16, speech.limit);
    try testing.expectEqual(64, speech.capacity);
    try testing.expectEqual(120000, speech.timeout_ms);
    try configure(testing.allocator, "other=1:0:2");
    try testing.expectEqual(0, queues.getPtr("other").?.capacity);
    try testing.expectEqual(2000, queues.getPtr("other").?.timeout_ms);
    for ([_][]const u8{ "no-limit", "=3", "m=0", "m=1:-1", "m=2::1", "m=2:2:0", "m=2:1:5:3", "m=4294967296", "org/speech=8" }) |bad| {
        try testing.expectError(error.InvalidModelLimit, configure(testing.allocator, bad));
    }
    try testing.expectEqual(2, queues.count());
}
