//! Motion from a motion pack. `POST /v1/audio/motion`: raw little-endian f32 mono PCM in, frames ([frames][dims]
//! f32) out. `Listener`: the same for a conversation socket's listener, as binary messages. Both `submit`.

const std = @import("std");
const abi = @import("../../../abi/media.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const GenRequest = @import("../../gpu_thread/requests.zig").GenRequest;
const Scheduler = @import("../../gpu_thread/scheduler.zig").Scheduler;
const LoadedModel = @import("../../registry/registry.zig").LoadedModel;
const PluginEngine = @import("../../media_jobs/plugin/engine.zig").Engine;
const plugin_http = @import("../../media_jobs/plugin/http.zig");
const http_server = @import("../../http/server.zig");
const Conn = @import("../../http/conn.zig").Conn;
const errors = @import("../../http/errors.zig");
const request_model = @import("../request_model.zig");
const queue = @import("../../http/model_queue.zig");
const WsBridge = @import("../responses/ws.zig").WsBridge;
const pairValue = request_model.pairValue;

/// f32 little-endian mono PCM bytes: the speaker's, then the partner's (either may be empty).
pub const Audio = struct { self: []const u8 = &.{}, partner: []const u8 = &.{} };

/// The plugin's result (frame rate, first frame, frame count as u32, f32 frames), owned by the caller, or its refusal.
pub const Reply = plugin_http.Direct;

const out_of_memory: Reply = .{ .refused = .{ .code = .busy, .why = "out of memory" } };

const Job = struct {
    a: std.mem.Allocator,
    engine: *PluginEngine,
    params: []const u8,
    audio: Audio,
    msg: []u8,
    /// A long clip's client; null for a live chunk, which runs to its end.
    conn: ?*Conn,
    reply: Reply = .{ .refused = .{ .code = .failed, .why = "motion generation did not run" } },

    fn run(ctx: *anyopaque) void {
        const job: *Job = @ptrCast(@alignCast(ctx));
        const inputs = [_]abi.Str{ .of(job.audio.self), .of(job.audio.partner) };
        var progress = plugin_http.no_yield;
        if (job.conn != null) {
            progress.ctx = job;
            progress.boundary = turn;
        }
        job.reply = plugin_http.direct(job.engine, job.a, job.params, &inputs, &progress, job.msg) catch out_of_memory;
    }

    /// Between a long clip's stages: live chunks and chat get their turn, and a client that left ends it.
    fn turn(ctx: ?*anyopaque) callconv(.c) bool {
        const job: *Job = @ptrCast(@alignCast(ctx.?));
        _ = plugin_http.chatTurn(null);
        return job.conn.?.peerClosed();
    }
};

/// The most audio bytes a side may hold for its job to count as a live chunk (10 s at 24 kHz).
const live_bytes = 10 * 24000 * @sizeOf(f32);

/// Run one motion job and wait for it: on this thread when the plugin can, else a live chunk ahead of other media work;
/// a long clip from `conn` takes its turn and is billed by its length (`samples` in `params`). A refusal's text is static or in `msg`.
pub fn submit(a: std.mem.Allocator, sch: *Scheduler, lm: *LoadedModel, params: []const u8, audio: Audio, msg: []u8, conn: ?*Conn) !Reply {
    const engine = lm.media_plugin orelse return error.NotAMotionModel;
    const live = @max(audio.self.len, audio.partner.len) <= live_bytes;
    if (plugin_http.beside(engine, a, params, &.{ .of(audio.self), .of(audio.partner) }, &plugin_http.no_yield, msg) catch return out_of_memory) |reply| return reply;
    var job = Job{ .a = a, .engine = engine, .params = params, .audio = audio, .msg = msg, .conn = if (live) null else conn };
    var req = GenRequest{ .ctx = &job, .run = Job.run, .model = lm, .live = live, .peak_bytes = if (live) 0 else engine.requestPeak(params) };
    try sch.runGeneration(&req);
    return job.reply;
}

pub fn serves(lm: *const LoadedModel) bool {
    return PluginEngine.serves(lm.media_plugin, abi.Modality.motion);
}

const Field = struct { name: []const u8, kind: enum { text, flag, number, numbers } };
const fields = [_]Field{
    .{ .name = "session", .kind = .text },       .{ .name = "reset", .kind = .flag },
    .{ .name = "final", .kind = .flag },         .{ .name = "cfg", .kind = .number },
    .{ .name = "temperature", .kind = .number }, .{ .name = "steps", .kind = .number },
    .{ .name = "sample_rate", .kind = .number }, .{ .name = "affect", .kind = .numbers },
};

/// The query's fields and the audio's length as the plugin's JSON parameters. A value that is not what its field takes
/// is passed as a string, so the plugin refuses it in its own words.
pub fn paramsFromQuery(a: std.mem.Allocator, raw_path: []const u8, samples: usize) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"samples\":{d}", .{samples});
    const query = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[q + 1 ..] else "";
    for (fields) |f| {
        const raw = pairValue(query, '&', f.name) orelse continue;
        var buf: [512]u8 = undefined;
        const value = request_model.percentDecoded(&buf, raw) orelse raw;
        try w.print(",\"{s}\":", .{f.name});
        switch (f.kind) {
            .text => try std.json.Stringify.encodeJsonString(value, .{}, w),
            .flag => if (std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "true"))
                try w.writeAll("true")
            else if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "false"))
                try w.writeAll("false")
            else
                try std.json.Stringify.encodeJsonString(value, .{}, w),
            .number => try writeNumber(w, value),
            .numbers => {
                try w.writeByte('[');
                var it = std.mem.splitScalar(u8, value, ',');
                var i: usize = 0;
                while (it.next()) |item| : (i += 1) {
                    if (i > 0) try w.writeByte(',');
                    try writeNumber(w, item);
                }
                try w.writeByte(']');
            },
        }
    }
    try w.writeByte('}');
    return out.toOwnedSlice();
}

fn writeNumber(w: *std.Io.Writer, value: []const u8) !void {
    if (std.fmt.parseInt(i64, value, 10)) |i| return w.print("{d}", .{i}) else |_| {}
    if (std.fmt.parseFloat(f64, value)) |f| {
        if (std.math.isFinite(f)) return w.print("{d}", .{f});
    } else |_| {}
    try std.json.Stringify.encodeJsonString(value, .{}, w);
}

fn statusOf(code: abi.Verdict.Code, why: []const u8) struct { line: []const u8, kind: []const u8, code: u32 } {
    return switch (code) {
        .unsupported => .{ .line = "400 Bad Request", .kind = "invalid_request_error", .code = 400 },
        .too_large => .{ .line = "413 Payload Too Large", .kind = "invalid_request_error", .code = 413 },
        .busy => .{ .line = "503 Service Unavailable", .kind = if (std.mem.eql(u8, why, out_of_memory.refused.why)) "out_of_memory" else "server_busy", .code = 503 },
        .ok, .failed => .{ .line = "500 Internal Server Error", .kind = "server_error", .code = 500 },
    };
}

pub fn handle(a: std.mem.Allocator, stream: *Conn, raw_path: []const u8, body: []const u8, sch: *Scheduler, lm: *LoadedModel) !void {
    if (!serves(lm)) return errors.sendWrongModel(a, stream, "This model does not generate motion: target a stella_gnm_motion model", 400);
    if (body.len % @sizeOf(f32) != 0) return errors.sendErrorResponse(a, stream, "400 Bad Request", "invalid_request_error", "The body is raw little-endian f32 mono PCM", 400);
    const params = try paramsFromQuery(a, raw_path, body.len / @sizeOf(f32));
    defer a.free(params);
    var timer = io_util.Stopwatch.init(stream.io);
    var msg: [256]u8 = undefined;
    const reply = submit(a, sch, lm, params, .{ .self = body }, &msg, stream) catch |err| {
        if (err != error.Shutdown) return err;
        return errors.sendErrorResponse(a, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
    };
    const result = switch (reply) {
        .ok => |r| r,
        .refused => |r| {
            if (stream.peerClosed()) return log.info("[gen] motion job ended: the client left\n", .{});
            const st = statusOf(r.code, r.why);
            log.warn("POST /v1/audio/motion -> {d} ({s})\n", .{ st.code, r.why });
            return errors.sendErrorResponse(a, stream, st.line, st.kind, r.why, st.code);
        },
    };
    defer a.free(result);
    if (result.len < 12) return errors.sendErrorResponse(a, stream, "500 Internal Server Error", "server_error", "the motion model returned no frames header", 500);
    const fps = std.mem.readInt(u32, result[0..4], .little);
    const start = std.mem.readInt(u32, result[4..8], .little);
    const frames = std.mem.readInt(u32, result[8..12], .little);
    var head: [512]u8 = undefined;
    const header = try std.fmt.bufPrint(&head, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {d}\r\n" ++
        "X-Motion-Start: {d}\r\nX-Motion-Frames: {d}\r\nX-Motion-Fps: {d}\r\nConnection: close\r\n" ++
        "Access-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: X-Motion-Start, X-Motion-Frames, X-Motion-Fps\r\n\r\n", .{ result.len - 12, start, frames, fps });
    try stream.writeAllNoFlush(header);
    stream.length_framed = true;
    try stream.writeAll(result[12..]);
    log.debug("  motion: frames {d}..{d} ({d}ms)\n", .{ start, start + frames, timer.read() / std.time.ns_per_ms });
    if (http_server.g_metrics) |m| m.recordMediaJob(lm.id, timer.read());
}

/// A socket frame's first word, u32 little-endian; bit 0 = these frames start a new timeline.
pub const frame_magic: u32 = 0x4D4F_0000;

/// The plugin's result as a socket message, in place: the first frame's index becomes the magic and flags, and the
/// rate before it is left off. Null when it holds no frames.
fn socketFrame(result: []u8) ?[]const u8 {
    if (result.len <= 12) return null;
    const restarted = std.mem.readInt(u32, result[4..8], .little) == 0;
    std.mem.writeInt(u32, result[4..8], frame_magic | @intFromBool(restarted), .little);
    return result[4..];
}

/// One conversation socket's listening motion: the playback reference is the speaker, the microphone the partner. It
/// runs on its own thread so the microphone reader never waits on the model.
pub const Listener = struct {
    /// 200 ms of 16 kHz audio.
    const batch = 3200;
    /// Audio the model fell this far behind on is dropped and the timeline starts over.
    const backlog = 5 * 16000;
    const a = std.heap.c_allocator;

    bridge: *WsBridge,
    sch: *Scheduler,
    model: []const u8,
    /// Names the plugin's session; random, so no request can name it too.
    id: u64 = 0,
    lock: std.Io.Mutex = .init,
    available: std.Io.Condition = .init,
    /// Microphone and playback reference not yet given to the model.
    near: std.ArrayList(f32) = .empty,
    far: std.ArrayList(f32) = .empty,
    fresh: bool = true,
    closed: bool = false,
    thread: std.Thread = undefined,

    pub fn start(l: *Listener) !void {
        l.bridge.socket.conn.io.random(std.mem.asBytes(&l.id));
        l.thread = try std.Thread.spawn(.{}, work, .{l});
    }

    /// The socket's writer must already be closed, so a job waiting for admission gives up.
    pub fn stop(l: *Listener) void {
        l.close();
        l.thread.join();
        l.near.deinit(a);
        l.far.deinit(a);
    }

    fn close(l: *Listener) void {
        const io = l.bridge.socket.conn.io;
        l.lock.lockUncancelable(io);
        defer l.lock.unlock(io);
        l.closed = true;
        l.available.signal(io);
    }

    pub fn push(l: *Listener, near: []const f32, far: []const f32) !void {
        const io = l.bridge.socket.conn.io;
        l.lock.lockUncancelable(io);
        defer l.lock.unlock(io);
        if (l.closed) return;
        if (l.near.items.len + near.len > backlog) l.clear();
        try l.near.appendSlice(a, near);
        try l.far.appendSlice(a, far);
        if (l.near.items.len >= batch) l.available.signal(io);
    }

    /// Start a new timeline with the next block.
    pub fn restart(l: *Listener) void {
        const io = l.bridge.socket.conn.io;
        l.lock.lockUncancelable(io);
        defer l.lock.unlock(io);
        l.clear();
    }

    fn clear(l: *Listener) void {
        l.near.clearRetainingCapacity();
        l.far.clearRetainingCapacity();
        l.fresh = true;
    }

    fn work(l: *Listener) void {
        const io = l.bridge.socket.conn.io;
        var near: std.ArrayList(f32) = .empty;
        var far: std.ArrayList(f32) = .empty;
        defer near.deinit(a);
        defer far.deinit(a);
        var failing = false;
        var started = false;
        defer if (started) l.discard();
        var msg: [256]u8 = undefined;
        while (true) {
            l.lock.lockUncancelable(io);
            while (l.near.items.len < batch and !l.closed) l.available.waitUncancelable(io, &l.lock);
            if (l.closed) return l.lock.unlock(io);
            std.mem.swap(std.ArrayList(f32), &near, &l.near);
            std.mem.swap(std.ArrayList(f32), &far, &l.far);
            const fresh = l.fresh;
            l.fresh = false;
            l.lock.unlock(io);
            // An error (the model does not load, or is no motion model) would only repeat, each time unloading idle
            // models to make room: the conversation goes on without motion.
            started = true;
            const why = l.run(near.items, far.items, fresh, &msg) catch |err| {
                l.report(std.fmt.bufPrint(&msg, "{t}: motion is off for this conversation", .{err}) catch @errorName(err));
                return l.close();
            };
            near.clearRetainingCapacity();
            far.clearRetainingCapacity();
            if (why) |w| {
                // Said once per failing stretch; the model missed this audio, so the timeline starts over.
                if (!failing) l.report(w);
                l.restart();
            }
            failing = why != null;
        }
    }

    /// Drop the stopped socket's history without loading an evicted pack or drawing a tail.
    fn discard(l: *Listener) void {
        const reg = l.sch.registry;
        const lm = reg.ensureLoaded(l.model) catch return;
        defer reg.release(lm);
        if (!std.mem.eql(u8, l.model, lm.id) or !serves(lm)) return;
        var params: [96]u8 = undefined;
        const json = std.fmt.bufPrint(&params, "{{\"session\":\"listen-{x}\",\"reset\":true,\"final\":true}}", .{l.id}) catch return;
        var msg: [256]u8 = undefined;
        const reply = submit(a, l.sch, lm, json, .{}, &msg, null) catch return;
        if (reply == .ok) a.free(reply.ok);
    }

    /// One batch through the model. Non-null = why it produced nothing.
    fn run(l: *Listener, near: []const f32, far: []const f32, fresh: bool, msg: *[256]u8) !?[]const u8 {
        const conn = l.bridge.socket.conn;
        const permit = switch (try queue.admit(a, conn, l.model, false)) {
            .admitted => |p| p,
            .cancelled => return null,
            .refused => |e| {
                defer a.free(e.message);
                return std.fmt.bufPrint(msg, "{s}", .{e.message}) catch e.reason;
            },
        };
        defer {
            const writing = &l.bridge.duplex.?.writing;
            writing.lockUncancelable(conn.io);
            defer writing.unlock(conn.io);
            permit.finish(conn);
        }
        const lm = try l.sch.ensureLoaded(l.model);
        defer l.sch.release(lm);
        if (!std.mem.eql(u8, l.model, lm.id)) return error.ModelChanged;
        if (!serves(lm)) return error.NotAMotionModel;
        var params: [64]u8 = undefined;
        const json = try std.fmt.bufPrint(&params, "{{\"session\":\"listen-{x}\",\"reset\":{}}}", .{ l.id, fresh });
        const reply = try submit(a, l.sch, lm, json, .{ .self = std.mem.sliceAsBytes(far), .partner = std.mem.sliceAsBytes(near) }, msg, null);
        const result = switch (reply) {
            .ok => |r| r,
            .refused => |r| return r.why,
        };
        defer a.free(result);
        if (socketFrame(result)) |out| try l.bridge.sendBinary(out);
        return null;
    }

    fn report(l: *Listener, why: []const u8) void {
        log.warn("conversation motion ({s}): {s}\n", .{ l.model, why });
        const json = std.json.Stringify.valueAlloc(a, .{ .type = "error", .source = "motion", .message = why }, .{}) catch return;
        defer a.free(json);
        l.bridge.sendText(json) catch {};
    }
};

// ── tests ──

const testing = std.testing;

test "motion query: each present field reaches the plugin's JSON, a bad value as a string it will name" {
    const got = try paramsFromQuery(testing.allocator, "/v1/audio/motion?model=m&sample_rate=24000&session=a%22b&reset=1&final=false&cfg=2.5&temperature=0.9&steps=6&affect=1,0,-0.5", 3200);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("{\"samples\":3200,\"session\":\"a\\\"b\",\"reset\":true,\"final\":false,\"cfg\":2.5,\"temperature\":0.9,\"steps\":6,\"sample_rate\":24000,\"affect\":[1,0,-0.5]}", got);
    const bad = try paramsFromQuery(testing.allocator, "/v1/audio/motion?steps=six&reset=maybe&cfg=nan", 0);
    defer testing.allocator.free(bad);
    try testing.expectEqualStrings("{\"samples\":0,\"reset\":\"maybe\",\"cfg\":\"nan\",\"steps\":\"six\"}", bad);
    const none = try paramsFromQuery(testing.allocator, "/v1/audio/motion", 0);
    defer testing.allocator.free(none);
    try testing.expectEqualStrings("{\"samples\":0}", none);
}

test "motion submit: a job beside the inference thread that runs out of memory is a 503 refusal, not an error" {
    var t: abi.MediaTable = undefined;
    t.size = @sizeOf(abi.MediaTable);
    t.beside = struct {
        fn run(_: *anyopaque, _: *const abi.Request, _: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, abi.Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
            finish(ctx, .ok, .of("frames"));
            return true;
        }
    }.run;
    var engine: PluginEngine = undefined;
    engine.table = &t;
    engine.handle = &t;
    var lm: LoadedModel = undefined;
    lm.media_plugin = &engine;
    var msg: [32]u8 = undefined;
    const reply = try submit(testing.failing_allocator, undefined, &lm, "{}", .{}, &msg, null);
    const st = statusOf(reply.refused.code, reply.refused.why);
    try testing.expectEqual(503, st.code);
    try testing.expectEqualStrings("out_of_memory", st.kind);
}

test "motion socket frame: magic, restart flag and count ahead of the frames; nothing for no frames" {
    var result = [_]u8{ 30, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 9, 9, 9, 9 };
    try testing.expectEqualSlices(u8, &.{ 1, 0, 0x4F, 0x4D, 1, 0, 0, 0, 9, 9, 9, 9 }, socketFrame(&result).?);
    result[4..8].* = .{ 3, 0, 0, 0 };
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0x4F, 0x4D }, socketFrame(&result).?[0..4]);
    try testing.expect(socketFrame(result[0..12]) == null);
}
