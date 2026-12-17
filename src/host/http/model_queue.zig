//! HTTP admission is per request, including every piece of a transcription.
const std = @import("std");
const Conn = @import("conn.zig").Conn;
const server = @import("server.zig");
const nowMs = @import("../../sdk/util/io_util.zig").nowMsMonotonic;
const testing = std.testing;
const text_gen_live = &@import("../api/request_options.zig").text_gen_live;

pub const Queue = struct {
    limit: u32,
    capacity: u32,
    timeout_ms: i64,
    mutex: std.Io.Mutex = .init,
    waiters: std.DoublyLinkedList = .{},
    counts: Counts = .{},

    const Counts = struct { in_flight: u32 = 0, queued: u32 = 0, rejected_total: u64 = 0 };
    const Result = enum { admitted, full, timeout, cancelled, stopping };
    const Waiter = struct {
        node: std.DoublyLinkedList.Node = .{},
        ready: std.Io.Condition = .init,
    };

    pub fn acquire(self: *Queue, stream: *Conn) Result {
        const io = stream.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (server.shutdown_requested.load(.acquire)) return .stopping;
        if (self.waiters.first == null and self.counts.in_flight < self.limit) {
            self.counts.in_flight += 1;
            return .admitted;
        }
        if (self.counts.queued == self.capacity) {
            self.counts.rejected_total += 1;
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
            if (server.shutdown_requested.load(.acquire)) return .stopping;
            if (stream.peerClosed()) return .cancelled;
            const left = deadline - nowMs(io);
            if (left <= 0) {
                self.counts.rejected_total += 1;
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

pub fn warnUnmatched(registry: *@import("../registry/registry.zig").ModelRegistry) void {
    var ids = server.model_queues.keyIterator();
    while (ids.next()) |id| {
        if (registry.peek(id.*) == null)
            @import("../../sdk/util/log.zig").warn("--model-max-concurrent: no registered model '{s}'\n", .{id.*});
    }
}

pub const Permit = struct {
    queue: ?*Queue = null,
    text_gen: bool = false,

    pub fn finish(self: Permit, stream: *Conn) void {
        if (self.queue != null) stream.flush() catch {};
        if (self.text_gen) _ = text_gen_live.fetchSub(1, .monotonic);
        if (self.queue) |q| q.release(stream.io);
    }
};

const Admission = union(enum) {
    admitted: Permit,
    cancelled,
    refused: struct { code: u32, reason: []const u8, message: []u8 },
};

pub fn admit(allocator: std.mem.Allocator, stream: *Conn, id: []const u8, text_gen: bool) !Admission {
    const queue = server.model_queues.getPtr(id);
    const result: Queue.Result = if (queue) |q| q.acquire(stream) else if (server.shutdown_requested.load(.acquire)) .stopping else .admitted;
    switch (result) {
        .admitted => {
            // Speculation counts company before submit, but a parked request cannot join a batch.
            if (text_gen) _ = text_gen_live.fetchAdd(1, .monotonic);
            return .{ .admitted = .{ .queue = queue, .text_gen = text_gen } };
        },
        .cancelled => return .cancelled,
        .stopping => return .{ .refused = .{
            .code = 503,
            .reason = "server_shutting_down",
            .message = try allocator.dupe(u8, "The server is shutting down."),
        } },
        .full, .timeout => {
            @import("errors.zig").countRejected();
            const full = result == .full;
            return .{ .refused = .{
                .code = 429,
                .reason = if (full) "queue_full" else "queue_timeout",
                .message = try std.fmt.allocPrint(allocator, "Model {s} has a concurrency limit {d}. The request queue {s}.", .{
                    id, queue.?.limit, if (full) "is full" else "timed out",
                }),
            } };
        },
    }
}

pub fn renderPrometheus(io: std.Io, out: *std.Io.Writer) !void {
    if (server.model_queues.count() == 0) return;
    inline for (.{
        .{ "in_flight", "gauge", "Requests holding a model slot." },
        .{ "queued", "gauge", "Requests waiting for a model slot." },
        .{ "rejected_total", "counter", "Requests refused on queue overflow or timeout." },
    }) |family| {
        const name = "mlx_serve:model_requests_" ++ family[0];
        try out.writeAll("# HELP " ++ name ++ " " ++ family[2] ++ "\n# TYPE " ++ name ++ " " ++ family[1] ++ "\n");
        var it = server.model_queues.iterator();
        while (it.next()) |entry| {
            const counts = entry.value_ptr.snapshot(io);
            try out.print(name ++ "{{model={f}}} {d}\n", .{ std.json.fmt(entry.key_ptr.*, .{}), @field(counts, family[0]) });
        }
    }
}

pub const Test = if (@import("builtin").is_test) struct {
    pub fn waitForDepth(q: *Queue, queued: usize) !void {
        const end = nowMs(testing.io) + 2000;
        while (q.snapshot(testing.io).queued != queued) {
            if (nowMs(testing.io) >= end) return error.WrongQueueDepth;
            @import("../../sdk/util/crt.zig").sleepMs(1);
        }
    }
} else void;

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
            try Test.waitForDepth(&q, i + 1);
        }
        try testing.expectEqual(.full, q.acquire(&clients[0].conn));
        _ = std.c.shutdown(clients[3].peer, 1);
        try Test.waitForDepth(&q, 3);
        try testing.expectEqual(2, q.snapshot(testing.io).in_flight);
    }
    try testing.expectEqual(0, clients[2].rank.?);
    try testing.expectEqual(null, clients[3].rank);
    try testing.expectEqual(1, clients[4].rank.?);
    try testing.expectEqual(2, clients[5].rank.?);
    try testing.expectEqual(Queue.Counts{ .in_flight = 1, .rejected_total = 1 }, q.snapshot(testing.io));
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
        .counts = .{ .in_flight = 2, .queued = 3, .rejected_total = 5 },
    });
    try configure(testing.allocator, "other=1");
    try renderPrometheus(testing.io, &out.writer);
    var lines = std.mem.tokenizeScalar(u8, out.written(), '\n');
    inline for (.{ "in_flight", "queued", "rejected_total" }, 0..) |name, i| {
        const metric = "mlx_serve:model_requests_" ++ name;
        try testing.expect(std.mem.startsWith(u8, lines.next().?, "# HELP " ++ metric ++ " "));
        try testing.expectEqualStrings("# TYPE " ++ metric ++ (if (i == 2) " counter" else " gauge"), lines.next().?);
        for (0..2) |_| try testing.expect(std.mem.startsWith(u8, lines.next().?, metric ++ "{model="));
    }
    try testing.expect(lines.next() == null);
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

test "model queue: SIGTERM refuses an immediately available slot" {
    var q: Queue = .{ .limit = 1, .capacity = 0, .timeout_ms = 1 };
    var stream: Conn = undefined;
    stream.io = testing.io;
    server.shutdown_requested.store(true, .release);
    defer server.shutdown_requested.store(false, .release);
    try testing.expectEqual(.stopping, q.acquire(&stream));
    try testing.expectEqual(Queue.Counts{}, q.snapshot(testing.io));
}

test "model queue: no limits take no locks, allocate nothing and return a no-op permit" {
    const cache = &@import("../api/request_model.zig").g_model_aliases;
    var io = testing.io;
    var vtable = io.vtable.*;
    vtable.futexWaitUncancelable = struct {
        fn failOnWait(_: ?*anyopaque, _: *const u32, _: u32) void {
            @panic("unlimited admission waited for a lock");
        }
    }.failOnWait;
    io.vtable = &vtable;
    const reg = try @import("../registry/registry.zig").ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("m", "/m", 1);
    const prev = server.global_registry;
    server.global_registry = reg;
    defer server.global_registry = prev;

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    cache.mutex.lockUncancelable(io);
    defer cache.mutex.unlock(io);
    var stream: Conn = undefined;
    stream.io = io;
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const permit = (try admit(fail.allocator(), &stream, "m", false)).admitted;
    try testing.expectEqual(Permit{}, permit);
    permit.finish(&stream);
    try testing.expect(!fail.has_induced_failure);
    try testing.expectEqual(0, server.model_queues.count());
}
