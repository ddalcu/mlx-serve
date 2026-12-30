//! HTTP admission is per request, including every piece of a transcription.
const std = @import("std");
const Conn = @import("conn.zig").Conn;
const server = @import("server.zig");
const nowMs = @import("../../sdk/util/io_util.zig").nowMsMonotonic;
const testing = std.testing;
const settings = @import("../registry/model_settings.zig");
const cache = &@import("../api/request_model.zig").g_model_aliases;
const ModelRegistry = @import("../registry/registry.zig").ModelRegistry;
const text_gen_live = &@import("../api/request_options.zig").text_gen_live;

pub const Queue = struct {
    model: settings.ModelPath,
    mutex: std.Io.Mutex = .init,
    waiters: std.DoublyLinkedList = .{},
    counts: Counts = .{},

    const Counts = struct { in_flight: u32 = 0, queued: u32 = 0, rejected_total: u64 = 0 };
    const Result = union(enum) { admitted, unlimited, full: u32, timeout: u32, cancelled, stopping };
    const Waiter = struct {
        node: std.DoublyLinkedList.Node = .{},
        ready: std.Io.Condition = .init,
    };

    pub fn acquire(self: *Queue, stream: *Conn) Result {
        return self.acquireWithWait(stream, true);
    }

    fn acquireWithWait(self: *Queue, stream: *Conn, wait: bool) Result {
        const io = stream.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (server.shutdown_requested.load(.acquire)) return .stopping;
        const limit = cache.requestLimit(io, self.model) orelse return .unlimited;
        if (self.waiters.first == null and self.counts.in_flight < limit.max_concurrent) {
            self.counts.in_flight += 1;
            return .admitted;
        }
        // An optional preview never waits ahead of committed work or
        // consumes a queue entry. Dropping it is not a request rejection.
        if (!wait) return .cancelled;
        if (self.counts.queued >= limit.queue) {
            self.counts.rejected_total += 1;
            return .{ .full = limit.max_concurrent };
        }

        const deadline = nowMs(io) + @as(i64, limit.queue_timeout_s) * 1000;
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
            // Stay linked for FIFO order, but never hold the queue lock across a Pong or Close.
            self.mutex.unlock(io);
            const alive = if (stream.ws_mode) |ws| ws.queuedAlive() else !stream.peerClosed();
            self.mutex.lockUncancelable(io);
            if (!alive) return .cancelled;
            if (server.shutdown_requested.load(.acquire)) return .stopping;
            const left = deadline - nowMs(io);
            if (left <= 0) {
                self.counts.rejected_total += 1;
                return .{ .timeout = limit.max_concurrent };
            }
            // The head follows changes even if nobody else arrives. Each waiter keeps its deadline.
            if (self.waiters.first == &waiter.node) {
                const current = cache.requestLimit(io, self.model) orelse return .unlimited;
                if (self.counts.in_flight < current.max_concurrent) {
                    self.counts.in_flight += 1;
                    return .admitted;
                }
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

pub fn deinit(allocator: std.mem.Allocator) void {
    var it = server.model_queues.valueIterator();
    while (it.next()) |q| allocator.destroy(q.*);
    server.model_queues.clearAndFree(allocator);
}

fn queueFor(io: std.Io, id: []const u8) !?*Queue {
    if (!cache.has_request_limits.load(.acquire)) return null;
    const reg = server.global_registry orelse return null;
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    if (server.model_queues.get(id)) |q| return q;
    const entry = reg.peekLocked(id) orelse return null;
    const model = entry.settingsNames();
    if (cache.requestLimit(io, model) == null) return null;
    const q = try reg.allocator.create(Queue);
    errdefer reg.allocator.destroy(q);
    q.* = .{ .model = model };
    try server.model_queues.put(reg.allocator, entry.id, q);
    return q;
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
    return admitWithWait(allocator, stream, id, text_gen, true);
}

pub fn admitWithWait(allocator: std.mem.Allocator, stream: *Conn, id: []const u8, text_gen: bool, wait: bool) !Admission {
    const queue = try queueFor(stream.io, id);
    const result: Queue.Result = if (queue) |q| q.acquireWithWait(stream, wait) else if (server.shutdown_requested.load(.acquire)) .stopping else .unlimited;
    switch (result) {
        .admitted, .unlimited => {
            // Speculation counts company before submit, but a parked request cannot join a batch.
            if (text_gen) _ = text_gen_live.fetchAdd(1, .monotonic);
            return .{ .admitted = .{ .queue = if (result == .admitted) queue else null, .text_gen = text_gen } };
        },
        .cancelled => return .cancelled,
        .stopping => return .{ .refused = .{
            .code = 503,
            .reason = "server_shutting_down",
            .message = try allocator.dupe(u8, "The server is shutting down."),
        } },
        .full, .timeout => |limit| {
            @import("errors.zig").countRejected();
            const full = result == .full;
            return .{ .refused = .{
                .code = 429,
                .reason = if (full) "queue_full" else "queue_timeout",
                .message = try std.fmt.allocPrint(allocator, "Model {s} has a concurrency limit {d}. The request queue {s}.", .{
                    id, limit, if (full) "is full" else "timed out",
                }),
            } };
        },
    }
}

pub fn renderPrometheus(io: std.Io, out: *std.Io.Writer) !void {
    cache.refreshNow(io);
    if (!cache.has_request_limits.load(.acquire)) return;
    const reg = server.global_registry orelse return;
    var rows: std.ArrayList(struct { id: []const u8, counts: Queue.Counts }) = .empty;
    defer rows.deinit(reg.allocator);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        var it = reg.entries.valueIterator();
        while (it.next()) |ptr| {
            const entry = ptr.*;
            if (cache.requestLimit(io, entry.settingsNames()) == null) continue;
            const counts = if (server.model_queues.get(entry.id)) |q| q.snapshot(io) else Queue.Counts{};
            try rows.append(reg.allocator, .{ .id = entry.id, .counts = counts });
        }
    }
    if (rows.items.len == 0) return;
    inline for (.{
        .{ "in_flight", "gauge", "Requests holding a model slot." },
        .{ "queued", "gauge", "Requests waiting for a model slot." },
        .{ "rejected_total", "counter", "Requests refused on queue overflow or timeout." },
    }) |family| {
        const name = "mlx_serve:model_requests_" ++ family[0];
        try out.writeAll("# HELP " ++ name ++ " " ++ family[2] ++ "\n# TYPE " ++ name ++ " " ++ family[1] ++ "\n");
        for (rows.items) |row|
            try out.print(name ++ "{{model={f}}} {d}\n", .{ std.json.fmt(row.id, .{}), @field(row.counts, family[0]) });
    }
}

pub const Test = if (@import("builtin").is_test) struct {
    const Client = struct {
        conn: Conn = undefined,
        peer: std.posix.fd_t = undefined,
        rank: ?usize = null,
        permit: ?Permit = null,

        fn open(c: *Client, io: std.Io) !void {
            var sv: [2]std.posix.fd_t = undefined;
            try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
            c.peer = sv[1];
            c.conn.init(.{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) } } }, io);
        }

        fn close(c: *Client) void {
            if (c.permit) |p| p.finish(&c.conn);
            c.conn.stream.close(c.conn.io);
            _ = std.c.close(c.peer);
        }

        fn takeTurn(c: *Client, q: *Queue, sequence: *std.atomic.Value(usize)) void {
            if (q.acquire(&c.conn) == .admitted) {
                defer q.release(c.conn.io);
                c.rank = sequence.fetchAdd(1, .monotonic);
            }
        }

        fn waitForPermit(c: *Client) void {
            switch (admit(testing.allocator, &c.conn, "speech", false) catch return) {
                .admitted => |slot| c.permit = slot,
                .refused => |e| testing.allocator.free(e.message),
                .cancelled => {},
            }
        }
    };

    fn save(dir: std.Io.Dir, body: []const u8) !void {
        try dir.writeFile(testing.io, .{ .sub_path = "tmp", .data = body });
        try dir.rename("tmp", dir, "model-settings.json", testing.io);
    }

    pub fn install(json: []const u8) !settings.Cache {
        const saved = cache.*;
        cache.* = .{ .path = "", .settings = try settings.parse(testing.allocator, json), .has_request_limits = .init(true) };
        return saved;
    }

    pub fn restore(saved: settings.Cache) void {
        cache.deinit();
        cache.* = saved;
    }

    pub fn queue(id: []const u8) !*Queue {
        return try queueFor(testing.io, id) orelse error.MissingModelLimit;
    }

    pub fn waitForDepth(q: *Queue, queued: usize) !void {
        const end = nowMs(testing.io) + 2000;
        while (q.snapshot(testing.io).queued != queued) {
            if (nowMs(testing.io) >= end) return error.WrongQueueDepth;
            @import("../../sdk/util/crt.zig").sleepMs(1);
        }
    }
} else void;

test "model queue: concurrent clients enter in FIFO order and a disconnected waiter leaves" {
    const saved = try Test.install(
        \\{"/m":{"max_concurrent":2,"queue":4,"queue_timeout_s":5}}
    );
    defer Test.restore(saved);
    var q: Queue = .{ .model = .{ .path = "/m" } };
    var clients: [6]Test.Client = @splat(.{});
    for (&clients) |*c| try c.open(testing.io);
    defer for (&clients) |*c| c.close();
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
            t.* = try std.Thread.spawn(.{}, Test.Client.takeTurn, .{ client, &q, &sequence });
            started += 1;
            try Test.waitForDepth(&q, i + 1);
        }
        try testing.expect(q.acquire(&clients[0].conn) == .full);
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
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const prev = server.global_registry;
    server.global_registry = reg;
    defer server.global_registry = prev;
    defer deinit(testing.allocator);
    const speech = try reg.registerStub("org/\"a\\b", "/speech", 1);
    _ = try reg.registerStub("other", "/other", 1);
    _ = try reg.registerStub("chat", "/chat", 1);
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try renderPrometheus(testing.io, &out.writer);
    try testing.expectEqualStrings("", out.written());
    const saved = try Test.install(
        \\{"/speech":{"max_concurrent":2},"/other":{"max_concurrent":1}}
    );
    defer Test.restore(saved);
    (try Test.queue(speech.id)).counts = .{ .in_flight = 2, .queued = 3, .rejected_total = 5 };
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

test "model queue: a limit set for a --model GGUF's file holds on the folder discovery lists it by, loaded or not" {
    const a = testing.allocator;
    const io = testing.io;
    const models = @import("../api/models.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "models/org/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/pack/m.gguf", .data = "GGUF" });
    try tmp.dir.symLink(io, "models/org/pack", "alias", .{ .is_directory = true });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const models_root = try std.fs.path.join(a, &.{ root, "models" });
    defer a.free(models_root);
    const file = try std.fs.path.join(a, &.{ models_root, "org/pack/m.gguf" });
    defer a.free(file);
    const alias = try std.fs.path.join(a, &.{ root, "alias" });
    defer a.free(alias);
    const json = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"max_concurrent\": 2, \"alias\": \"mine\"}}}}", .{file});
    defer a.free(json);
    const saved = try Test.install(json);
    defer Test.restore(saved);
    for ([_][]const u8{ file, std.fs.path.dirname(file).?, alias }) |named| {
        const reg = try ModelRegistry.init(a, io, try @import("../registry/discovery.zig").discoverModelsMany(io, a, &.{models_root}), 1, 0, null);
        defer reg.deinit();
        const old = server.global_registry;
        server.global_registry = reg;
        defer server.global_registry = old;
        const entry = try reg.entryForFile("m", named, file, 4);
        try testing.expectEqualStrings("org/pack", entry.id);
        for ([_]@TypeOf(entry.state){ .ready, .unloaded }) |state| {
            defer deinit(a);
            entry.state = state;
            const q = try Test.queue(entry.id);
            try testing.expectEqual(@as(u32, 2), cache.requestLimit(io, q.model).?.max_concurrent);
        }
        try models.refreshStubs(a, io, reg);
        const row = try models.renderModelEntry(a, io, entry, null);
        defer a.free(row);
        try testing.expect(std.mem.indexOf(u8, row, "\"max_concurrent\":2,") != null);
        var name: [64]u8 = undefined;
        try testing.expectEqualStrings("mine", cache.aliasForPath(io, entry.settingsNames(), &name).?);
    }
}

test "model queue: SIGTERM refuses an immediately available slot" {
    var q: Queue = .{ .model = .{ .path = "/m" } };
    var stream: Conn = undefined;
    stream.io = testing.io;
    server.shutdown_requested.store(true, .release);
    defer server.shutdown_requested.store(false, .release);
    try testing.expectEqual(.stopping, q.acquire(&stream));
    try testing.expectEqual(Queue.Counts{}, q.snapshot(testing.io));
}

test "model queue: no limits take no locks, allocate nothing and return a no-op permit" {
    var io = testing.io;
    var vtable = io.vtable.*;
    vtable.futexWaitUncancelable = struct {
        fn failOnWait(_: ?*anyopaque, _: *const u32, _: u32) void {
            @panic("unlimited admission waited for a lock");
        }
    }.failOnWait;
    io.vtable = &vtable;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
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

test "model queue: edits preserve slots and deadlines, removing the limit admits waiters" {
    const Clock = struct {
        var advanced = std.atomic.Value(bool).init(false);

        fn now(_: ?*anyopaque, which: std.Io.Clock) std.Io.Timestamp {
            const t = std.Io.Timestamp.now(testing.io, which);
            return if (which == .boot and advanced.load(.acquire)) t.addDuration(.fromSeconds(2)) else t;
        }
    };
    var io = testing.io;
    var vt = io.vtable.*;
    vt.now = Clock.now;
    io.vtable = &vt;
    const a = testing.allocator;
    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("speech", "/link", 1);
    const prev = server.global_registry;
    server.global_registry = reg;
    defer server.global_registry = prev;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const file = try std.fs.path.join(a, &.{ dir, "model-settings.json" });
    defer a.free(file);
    const saved = cache.*;
    cache.* = .{ .path = file, .alloc = a, .recheck_ms = 0 };
    defer Test.restore(saved);
    defer deinit(a);
    var clients: [3]Test.Client = @splat(.{});
    for (&clients) |*c| try c.open(io);
    defer for (&clients) |*c| c.close();

    try Test.save(tmp.dir,
        \\{"/link/":{"max_concurrent":1,"queue":2,"queue_timeout_s":5}}
    );
    cache.refreshNow(io);
    const first = (try admit(a, &clients[0].conn, "speech", false)).admitted;
    clients[0].permit = first;
    const q = first.queue orelse return error.MissingModelLimit;
    // A revisable caption can take a free slot, but never parks while
    // someone else holds it, even with room in the queue.
    try testing.expect((try admitWithWait(a, &clients[1].conn, "speech", true, false)) == .cancelled);
    try testing.expectEqual(Queue.Counts{ .in_flight = 1 }, q.snapshot(io));
    {
        const second = try std.Thread.spawn(.{}, Test.Client.waitForPermit, .{&clients[1]});
        defer second.join();
        try Test.waitForDepth(q, 1);
        const third = try std.Thread.spawn(.{}, Test.Client.waitForPermit, .{&clients[2]});
        defer third.join();
        try Test.waitForDepth(q, 2);
        try testing.expect((try admitWithWait(a, &clients[0].conn, "speech", true, false)) == .cancelled);
        try testing.expectEqual(Queue.Counts{ .in_flight = 1, .queued = 2 }, q.snapshot(io));

        // Both waiters have waited longer than the new timeout, but less than the original one.
        Clock.advanced.store(true, .release);
        try Test.save(tmp.dir,
            \\{"/link":{"max_concurrent":2,"queue":0,"queue_timeout_s":1}}
        );
        try Test.waitForDepth(q, 1);
        try testing.expectEqual(2, q.snapshot(io).in_flight);
        try Test.save(tmp.dir,
            \\{"/link":{"max_concurrent":1,"queue":0}}
        );
        try testing.expect(q.acquire(&clients[0].conn) == .full);
        try testing.expectEqual(2, q.snapshot(io).in_flight);
        try tmp.dir.deleteFile(io, "model-settings.json");
        try Test.waitForDepth(q, 0);
    }
    try testing.expectEqual(q, clients[1].permit.?.queue.?);
    try testing.expectEqual(Permit{}, clients[2].permit.?);
    try testing.expectEqual(2, q.snapshot(io).in_flight);
    try testing.expectEqual(Permit{}, (try admit(a, &clients[0].conn, "speech", false)).admitted);
}
