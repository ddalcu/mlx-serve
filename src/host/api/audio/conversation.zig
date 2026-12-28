//! Duplex input for voice clients. Recognition runs off the microphone reader
//! so even a cold ASR load can't delay the next speech-start notification.
//! With `motion_model`, the listener's motion goes back too, outside a reply.
const std = @import("std");
const Conn = @import("../../http/conn.zig").Conn;
const Scheduler = @import("../../gpu_thread/scheduler.zig").Scheduler;
const ws = @import("../../http/ws.zig");
const WsBridge = @import("../responses/ws.zig").WsBridge;
const queue = @import("../../http/model_queue.zig");
const audio = @import("../audio.zig");
const gate = @import("../media_gate.zig");
const vad = @import("activity.zig");
const Listener = @import("motion.zig").Listener;
const server = @import("../../http/server.zig");
const a = std.heap.c_allocator;
const Slice = []const u8;

const Clip = struct { pcm: []f32, turn: u32, final: bool };

const Session = struct {
    conn: *Conn,
    scheduler: *Scheduler,
    model: Slice,
    lang: ?Slice,
    lock: std.Io.Mutex = .init,
    available: std.Io.Condition = .init,
    pending: [3]Clip = undefined,
    count: usize = 0,
    // Only the worker's current partial observes this flag. A queued or
    // running final must finish even if the next turn has already begun.
    superseded: std.atomic.Value(bool) = .init(false),
    duplex: WsBridge.Duplex = .{},
    motion: ?*Listener = null,

    fn send(s: *Session, event: anytype) !void {
        const json = try std.json.Stringify.valueAlloc(a, event, .{});
        defer a.free(json);
        try s.conn.ws_mode.?.sendText(json);
    }
    fn enqueue(s: *Session, turn: u32, samples: []const f32, event: vad.Event) !void {
        const final = event == .final;
        const io = s.conn.io;
        s.lock.lockUncancelable(io);
        defer s.lock.unlock(io);
        // At most one revisable partial waiting. Never drop a committed turn.
        if (s.count > 0 and !s.pending[s.count - 1].final) {
            s.count -= 1;
            a.free(s.pending[s.count].pcm);
        }
        if (event != .partial) {
            s.superseded.store(true, .release);
            try s.send(.{ .type = "speech.stopped", .turn = turn, .discarded = !final });
            if (!final) return;
        }
        if (s.count == s.pending.len) {
            if (!final) return;
            return error.Overloaded;
        }
        s.pending[s.count] = .{ .turn = turn, .pcm = try a.dupe(f32, samples), .final = final };
        s.count += 1;
        s.available.signal(io);
    }
    fn shutdown(s: *Session, t: std.Thread) void {
        const io = s.conn.io;
        s.lock.lockUncancelable(io);
        s.duplex.closed.store(true, .release);
        s.superseded.store(true, .release);
        s.available.signal(io);
        s.lock.unlock(io);
        t.join();
        for (s.pending[0..s.count]) |item| a.free(item.pcm);
    }
    fn work(s: *Session) void {
        const io = s.conn.io;
        while (true) {
            s.lock.lockUncancelable(io);
            while (s.count == 0 and !s.duplex.closed.load(.acquire)) s.available.waitUncancelable(io, &s.lock);
            if (s.duplex.closed.load(.acquire)) {
                s.lock.unlock(io);
                return;
            }
            const clip = s.pending[0];
            if (!clip.final) s.superseded.store(false, .release);
            s.count -= 1;
            @memmove(s.pending[0..s.count], s.pending[1..][0..s.count]);
            s.lock.unlock(io);
            defer a.free(clip.pcm);
            s.recognize(clip) catch |err| {
                s.send(.{ .type = "error", .turn = clip.turn, .message = @errorName(err) }) catch return;
            };
        }
    }
    fn recognize(s: *Session, clip: Clip) !void {
        const conn = s.conn;
        const permit = switch (try queue.admitWithWait(a, conn, s.model, true, clip.final)) {
            .admitted => |p| p,
            .cancelled => return,
            .refused => |e| {
                defer a.free(e.message);
                return s.send(.{ .type = "error", .turn = clip.turn, .message = e.message });
            },
        };
        defer {
            s.duplex.writing.lockUncancelable(conn.io);
            defer s.duplex.writing.unlock(conn.io);
            permit.finish(conn);
        }
        const lm = try s.scheduler.ensureLoaded(s.model);
        defer s.scheduler.release(lm);
        if (!std.mem.eql(u8, s.model, lm.id)) return error.ModelChanged;
        if (s.duplex.closed.load(.acquire)) return;
        if (gate.textGenRejectReason(gate.textGenTargetOf(lm)) != null or !@import("../../engines/mlx.zig").facts(lm).hears)
            return error.ExpectedSpeechRecognizer;
        const heard = (try audio.transcribeClip(a, conn, lm, .{ .file = "", .language = s.lang }, clip.pcm, if (clip.final) null else &s.superseded)) orelse return;
        defer a.free(heard.raw);
        // Serialize the last partial with the endpoint notification.
        if (!clip.final) s.lock.lockUncancelable(conn.io);
        defer if (!clip.final) s.lock.unlock(conn.io);
        if (!clip.final and s.superseded.load(.acquire)) return;
        const kind: Slice = if (clip.final) "transcript.final" else "transcript.partial";
        try s.send(.{ .type = kind, .turn = clip.turn, .text = heard.t.text, .language = heard.t.language });
    }

    fn listen(s: *Session, socket: *ws.WsConn(Conn)) !void {
        var detector = vad.Detector{};
        defer detector.deinit(a);
        var turn: u32 = 0;
        var replying = false;
        try s.send(.{ .type = "ready", .model = s.model, .sample_rate = 16000, .frame_samples = vad.frame });
        while (!server.shutdown_requested.load(.acquire)) {
            const msg = try socket.readMessage(a);
            defer a.free(msg.payload);
            const event: vad.Event = switch (msg.opcode) {
                .close => return,
                .ping => {
                    s.duplex.writing.lockUncancelable(s.conn.io);
                    defer s.duplex.writing.unlock(s.conn.io);
                    try socket.writePong(msg.payload);
                    continue;
                },
                .pong => continue,
                .binary => blk: {
                    const heard = try detector.push(a, msg.payload, replying);
                    // A reply's motion is the client's to ask for ahead of playback.
                    if (s.motion) |m| if (!replying) try m.push(&detector.near, &detector.far);
                    break :blk heard;
                },
                .text => blk: {
                    if (msg.payload.len > 128) return error.InvalidControl;
                    const Control = struct { type: enum { @"response.start", @"response.stop", commit }, turn: ?u32 = null };
                    const parsed = std.json.parseFromSlice(Control, a, msg.payload, .{}) catch return error.InvalidControl;
                    defer parsed.deinit();
                    const control = parsed.value;
                    if (control.type == .commit) break :blk detector.finish();
                    if (control.turn == turn and !detector.speaking) {
                        replying = control.type == .@"response.start";
                        if (!replying) if (s.motion) |m| m.restart();
                    }
                    continue;
                },
                else => return error.WsProtocol,
            };
            switch (event) {
                .none => {},
                .started => {
                    turn += 1;
                    try s.send(.{ .type = "speech.started", .turn = turn, .interrupt = replying });
                    replying = false;
                    if (s.motion) |m| m.restart();
                },
                .partial, .final, .discarded => {
                    try s.enqueue(turn, detector.pcm.items, event);
                    if (event != .partial) detector.reset();
                },
            }
        }
    }
};

pub fn handle(conn: *Conn, headers: Slice, scheduler: *Scheduler, model: Slice, language: ?Slice, motion_model: ?Slice) !void {
    var s = Session{ .conn = conn, .scheduler = scheduler, .model = model, .lang = language };
    var socket = ws.WsConn(Conn).init(conn);
    defer socket.deinit(a);
    var bridge = WsBridge{ .socket = &socket, .allocator = a, .duplex = &s.duplex };
    try ws.handshake(conn, headers);
    conn.ws_mode = &bridge;
    conn.length_framed = true;
    defer conn.ws_mode = null;
    var listener: Listener = .{ .bridge = &bridge, .sch = scheduler, .model = motion_model orelse "" };
    if (motion_model != null) {
        try listener.start();
        s.motion = &listener;
    }
    defer if (s.motion) |m| {
        s.duplex.closed.store(true, .release);
        m.stop();
    };
    const t = try std.Thread.spawn(.{}, Session.work, .{&s});
    const result = s.listen(&socket);
    s.shutdown(t);
    if (result) |_| {
        try socket.writeClose(1000, "");
    } else |err| switch (err) {
        error.WsClosed => {},
        error.Shutdown => try socket.writeClose(1001, "shutting down"),
        error.Overloaded => try socket.writeClose(1013, "transcription backlog"),
        error.WsTooLarge => try socket.writeClose(1009, "frame too large"),
        error.InvalidControl, error.InvalidFrame, error.WsProtocol => try socket.writeClose(1002, @errorName(err)),
        else => try socket.writeClose(1011, "conversation failed"),
    }
}
