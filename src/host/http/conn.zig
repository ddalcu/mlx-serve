//! StreamHeartbeat, Conn

const std = @import("std");
const win_io = @import("../../sdk/util/win_io.zig");
const builtin = @import("builtin");
const instr = @import("../metrics/metrics.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const ollama_mod = @import("../api/ollama/translate.zig");
const nowMsMonotonic = io_util.nowMsMonotonic;
const testing = std.testing;
const http_server = @import("server.zig");
const log = @import("../../sdk/util/log.zig");

const WsBridge = @import("../api/responses/ws.zig").WsBridge;
const socketReadable = @import("listen.zig").socketReadable;
const readRequest = @import("request.zig").readRequest;
const sendResponseFramed = @import("respond.zig").sendResponseFramed;
const SSE_ALLOW_HEADERS_DEFAULT = @import("respond.zig").SSE_ALLOW_HEADERS_DEFAULT;
const sendSseHeaders = @import("respond.zig").sendSseHeaders;
const findHeaderValue = @import("request.zig").findHeaderValue;
const peerIsThisMachine = @import("auth.zig").peerIsThisMachine;
const AblationRequest = @import("../../sdk/request/ablation.zig").Request;
const readRequestOver = @import("request.zig").readRequestOver;

/// Tracks how long a streaming connection has been SILENT so the token loops
/// can emit a protocol-level keepalive before a client's idle-body timeout
/// fires. The mirror image of `generate.StallClock`: that one protects the
/// server from a wedged model, this one protects the client from a wedged-
/// looking socket.
///
/// It exists because every streaming surface buffers tokens while it might be
/// looking at a tool call or an unclosed thinking block — during a large
/// tool call (an agent one-shotting a whole file into `write_file`) the
/// handler produces no SSE output at all, sometimes for minutes. Node's
/// `fetch`/undici drops such a body after 300 s (`TypeError: terminated`).
pub const StreamHeartbeat = struct {
    /// MONOTONIC milliseconds (`io_util.nowMsMonotonic`) — an NTP step must not
    /// be able to stall the keepalive, nor spam one per token.
    last_write_ms: i64 = 0,
    interval_ms: i64 = Conn.STREAM_KEEPALIVE_MS,

    pub fn noteWrite(self: *StreamHeartbeat, now_ms: i64) void {
        self.last_write_ms = now_ms;
    }

    /// True once `interval_ms` has elapsed with no bytes handed to the socket.
    pub fn due(self: *const StreamHeartbeat, now_ms: i64) bool {
        return now_ms - self.last_write_ms >= self.interval_ms;
    }
};

/// Connection wrapper bundling a TCP stream with its `Io` and per-connection
/// reader/writer buffers. Replaces `std.net.Stream` in 0.16 — methods that took
/// a bare stream now take `*Conn` so the IO interface and buffers travel together.
pub const Conn = struct {
    stream: std.Io.net.Stream,
    io: std.Io,
    write_buf: [16 * 1024]u8,
    read_buf: [16 * 1024]u8,
    write_state: std.Io.net.Stream.Writer,
    read_state: std.Io.net.Stream.Reader,
    /// Silence tracker for the streaming keepalive. Stamped by every write
    /// path below, so it measures client-visible silence rather than "time
    /// since the last token" — a buffered tool call keeps producing tokens
    /// while emitting nothing. (`writeAllNoFlush` stamps too: every SSE emit
    /// path flushes before returning, so a stamp can't outrun the socket by
    /// more than one event.)
    heartbeat: StreamHeartbeat = .{},
    /// Non-null when this connection is bridged onto a WebSocket. Output that
    /// would otherwise be HTTP/SSE is reshaped into WS text frames at the
    /// `sendResponse` / `sendAnthropicEvent` chokepoints.
    ws_mode: ?*WsBridge = null,
    /// True once this connection has written a `text/event-stream` head: past it a generation
    /// failure can only be an SSE `error` event.
    sse_headers_sent: bool = false,
    /// True once this connection has written a response head with a `Content-Length`: the body
    /// ends by its length, not at the close, so `close` need not wait for the peer.
    length_framed: bool = false,
    retry_after: bool = false,
    /// Non-null while an Ollama /api/* handler runs an inner /v1 handler:
    /// every write the inner handler makes is fed to the sink (SSE → NDJSON
    /// re-framing) instead of the socket. The sink writes its translated
    /// output through `writer()` directly, bypassing this hook — same
    /// interception pattern as `ws_mode`. See src/host/api/ollama/translate.zig.
    ollama_sink: ?*ollama_mod.Sink = null,
    /// Agent named by the current request's User-Agent.
    client: instr.Client = .other,
    /// The current request's `X-Ablation-Key` header, borrowed from the request buffer; never logged.
    ablation_key: ?[]const u8 = null,
    /// The current request's directional ablation (`api/ablation.zig`), and the `X-Ablation` line every response
    /// head of the request carries (empty = none).
    ablation: ?AblationRequest = null,
    ablation_header: [192]u8 = undefined,
    ablation_header_len: usize = 0,
    /// The CORS lines owed to the next response head, for a browser page whose `Origin` is allowed.
    cors: [320]u8 = undefined,
    cors_len: usize = 0,
    /// The current request came through a proxy (`auth.isForwarded`).
    forwarded: bool = false,
    /// The current request's LoRA adapter (`--lora-module` alias named as the `model`, hashed at launch):
    /// stamped by the router off the raw client string, read by every submit surface. 0 = the base model.
    adapter_id: u64 = 0,
    /// The current request named the model's `+glp` variant (`request_model.glpBase`), stamped by the router.
    glp: bool = false,
    /// The id the current request named when the registry did not know it and the router fell back to the default,
    /// borrowed from the router's frame; null when the request named a registered model or none.
    fallback_from: ?[]const u8 = null,
    /// The current request's `X-Session-Key`, hashed by `sessionTag` (0 = none).
    session_key: u64 = 0,
    /// The current request's `X-Cache-Group`, hashed by `cacheGroupTag` (0 = none): a client-chosen
    /// prefix-cache partition; every submit surface folds it into the slot's cache variant.
    cache_group: u64 = 0,
    cache_deadline_ms: ?u64 = null,
    cache_deadline_invalid: bool = false,
    /// The current request's `X-MLX-Priority: high`, from loopback only, like a LoRA path: it may be prefilled at a
    /// running prefill's chunk boundaries with a longer uncached tail (`engines/mlx/prefill_interleave.zig`
    /// `PRIORITY_MAX_TAIL`). From another machine the header is ignored, not refused: it changes no output.
    priority: bool = false,
    idle_only: bool = false,
    /// Set while the inference thread writes (`holdWrites`): bytes the socket does not take within
    /// `HOLD_PATIENCE_MS` wait in `held` for `flush` on the connection thread.
    hold: bool = false,
    held: std.ArrayList(u8) = .empty,
    held_sent: usize = 0,
    /// What is left of the patience: one budget for the whole response.
    hold_wait_ms: i64 = HOLD_PATIENCE_MS,

    const HOLD_PATIENCE_MS: i64 = 250;

    /// A client that takes no byte for this long is gone: the write fails and its slot is freed.
    const SEND_STALL_LIMIT_S = 60;

    pub fn init(c: *Conn, stream: std.Io.net.Stream, io: std.Io) void {
        c.stream = stream;
        c.io = io;
        c.client = .other;
        c.priority = false;
        c.cors_len = 0;
        c.forwarded = false;
        c.clearAblation();
        tuneSocket(stream.socket.handle);
        c.write_state = stream.writer(io, &c.write_buf);
        if (comptime builtin.os.tag != .windows) c.write_state.interface.vtable = &.{ .drain = drain };
        c.read_state = stream.reader(io, &c.read_buf);
        c.ws_mode = null;
        c.ollama_sink = null;
        c.sse_headers_sent = false;
        c.length_framed = false;
        c.retry_after = false;
        c.session_key = 0;
        c.cache_group = 0;
        c.fallback_from = null;
        c.cache_deadline_ms = null;
        c.cache_deadline_invalid = false;
        c.hold = false;
        c.held = .empty;
        c.held_sent = 0;
        c.hold_wait_ms = HOLD_PATIENCE_MS;
        c.heartbeat = .{ .last_write_ms = nowMsMonotonic(io) };
    }

    /// Disable Nagle (`TCP_NODELAY`) on accepted HTTP sockets so back-to-back SSE
    /// frames flush without waiting on peer ACKs, and suppress `SIGPIPE` on Darwin.
    /// Errors (e.g. AF_UNIX socketpairs in unit tests) are ignored.
    fn tuneSocket(handle: std.Io.net.Socket.Handle) void {
        if (comptime builtin.os.tag == .windows) return;
        if (handle < 0) return;
        const one: c_int = 1;
        _ = std.c.setsockopt(handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, &one, @sizeOf(c_int));
        if (comptime builtin.os.tag.isDarwin()) {
            _ = std.c.setsockopt(handle, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, &one, @sizeOf(c_int));
        }
        const stall: std.posix.timeval = .{ .sec = SEND_STALL_LIMIT_S, .usec = 0 };
        _ = std.c.setsockopt(handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, &stall, @sizeOf(std.posix.timeval));
    }

    /// The socket writer's drain. `std`'s calls a timed-out send (`EAGAIN`) a program bug and
    /// panics, so accepted sockets send through this one.
    fn drain(io_w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const w: *std.Io.net.Stream.Writer = @alignCast(@fieldParentPtr("interface", io_w));
        try sendAll(w, io_w.buffered());
        io_w.end = 0;
        var n: usize = 0;
        for (data, 1..) |bytes, i| {
            for (0..if (i == data.len) splat else 1) |_| {
                try sendAll(w, bytes);
                n += bytes.len;
            }
        }
        return n;
    }

    fn sendAll(w: *std.Io.net.Stream.Writer, bytes: []const u8) std.Io.Writer.Error!void {
        const fd = w.stream.socket.handle;
        var sent: usize = 0;
        while (sent < bytes.len) {
            const n = std.c.send(fd, bytes[sent..].ptr, bytes.len - sent, std.posix.MSG.NOSIGNAL);
            if (n >= 0) {
                sent += @intCast(n);
                continue;
            }
            switch (std.posix.errno(n)) {
                .INTR => continue,
                .AGAIN => log.warn("[http] client stopped reading; dropping the connection\n", .{}),
                else => {},
            }
            // What is written after this, and `close`, then fail or finish at once.
            _ = std.posix.system.shutdown(fd, std.posix.SHUT.RDWR);
            w.err = error.ConnectionResetByPeer;
            return error.WriteFailed;
        }
    }

    /// Replaces the previous request's client, so a request without a User-Agent never inherits it.
    pub fn noteRequestHeaders(c: *Conn, headers: []const u8) void {
        c.noteRequestHeadersAt(headers, nowMsMonotonic(c.io));
    }

    pub fn noteRequestHeadersAt(c: *Conn, headers: []const u8, head_read_ms: i64) void {
        c.client = instr.Client.fromUserAgent(findHeaderValue(headers, "user-agent"));
        c.priority = if (findHeaderValue(headers, "x-mlx-priority")) |v| std.ascii.eqlIgnoreCase(v, "high") and peerIsThisMachine(c) else false;
        c.clearAblation();
        c.ablation_key = findHeaderValue(headers, "x-ablation-key");
        c.session_key = if (findHeaderValue(headers, "x-session-key")) |v| sessionTag(v) else 0;
        c.cache_group = if (findHeaderValue(headers, "x-cache-group")) |v| cacheGroupTag(v) else 0;
        c.cache_deadline_ms = null;
        c.cache_deadline_invalid = false;
        if (findHeaderValue(headers, "x-cache-deadline-ms")) |v| {
            const duration = parsePositiveDecimal(v) orelse {
                c.cache_deadline_invalid = true;
                return;
            };
            c.cache_deadline_ms = absoluteDeadline(head_read_ms, duration);
        }
    }

    /// The monotonic millisecond a `duration_ms` budget ends at, counted from when the request head was read.
    pub fn absoluteDeadline(head_read_ms: i64, duration_ms: u64) u64 {
        const now: u64 = @intCast(@max(head_read_ms, 0));
        return std.math.add(u64, now, duration_ms) catch std.math.maxInt(u64);
    }

    /// The tag a session's entries carry: a hash of `X-Session-Key`, never 0 (0 means untagged).
    pub fn sessionTag(key: []const u8) u64 {
        if (key.len == 0) return 0;
        const h = std.hash.Wyhash.hash(0x7365_7373_696f_6e31, key);
        return if (h == 0) 1 else h;
    }

    /// The group salt a request's entries are partitioned by: a hash of `X-Cache-Group`, never 0
    /// (0 means the shared namespace). Distinct seed from `sessionTag`: the session tag names a
    /// conversation for export, the group partitions what KV may be restored.
    pub fn cacheGroupTag(key: []const u8) u64 {
        if (key.len == 0) return 0;
        const h = std.hash.Wyhash.hash(0x6361_6368_6567_7270, key);
        return if (h == 0) 1 else h;
    }

    pub fn parsePositiveDecimal(value: []const u8) ?u64 {
        if (value.len == 0) return null;
        for (value) |byte| if (byte < '0' or byte > '9') return null;
        const parsed = std.fmt.parseInt(u64, value, 10) catch return null;
        return if (parsed > 0) parsed else null;
    }

    pub fn clearAblation(c: *Conn) void {
        c.ablation_key = null;
        c.ablation = null;
        c.ablation_header_len = 0;
    }

    /// The `X-Ablation` line of this request's response heads.
    pub fn ablationHeader(c: *const Conn) []const u8 {
        return c.ablation_header[0..c.ablation_header_len];
    }

    /// True when the connection has been silent long enough that a streaming
    /// keepalive is due.
    pub fn keepaliveDue(c: *Conn) bool {
        return c.heartbeat.due(nowMsMonotonic(c.io));
    }

    pub fn writer(c: *Conn) *std.Io.Writer {
        return &c.write_state.interface;
    }

    pub fn reader(c: *Conn) *std.Io.Reader {
        return &c.read_state.interface;
    }

    pub fn writeAll(c: *Conn, data: []const u8) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        if (c.ollama_sink) |s| return s.feed(data);
        try c.send(data);
        if (!c.hold) try c.writer().flush();
    }

    pub fn writeAllNoFlush(c: *Conn, data: []const u8) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        if (c.ollama_sink) |s| return s.feed(data);
        try c.send(data);
    }

    /// `origin` may read this request's response. False when it is too long to echo.
    pub fn allowOrigin(c: *Conn, origin: []const u8) bool {
        const lines = std.fmt.bufPrint(&c.cors, "Access-Control-Allow-Origin: {s}\r\nVary: Origin\r\n", .{origin}) catch return false;
        c.cors_len = lines.len;
        return true;
    }

    /// `data` to the socket, past the Ollama sink: what the sink translates comes out here.
    pub fn send(c: *Conn, data: []const u8) !void {
        try c.put(try c.sendCorsLines(data));
    }

    /// Puts the owed CORS lines behind the response head's status line and returns what of `data`
    /// is left to send. Here, so relayed peer and provider heads get them too; a head that already
    /// names an origin stays as it is (two would make the browser drop the reply).
    fn sendCorsLines(c: *Conn, data: []const u8) ![]const u8 {
        if (c.cors_len == 0 or !std.mem.startsWith(u8, data, "HTTP/1.1 ") or std.mem.startsWith(u8, data, "HTTP/1.1 100 ")) return data;
        const lines = c.cors[0..c.cors_len];
        const eol = (std.mem.indexOf(u8, data, "\r\n") orelse return data) + 2;
        c.cors_len = 0;
        const head = data[0 .. std.mem.indexOf(u8, data, "\r\n\r\n") orelse data.len];
        if (std.ascii.findIgnoreCase(head, "\r\nAccess-Control-Allow-Origin:") != null) return data;
        try c.put(data[0..eol]);
        try c.put(lines);
        return data[eol..];
    }

    fn put(c: *Conn, data: []const u8) !void {
        if (c.hold) return c.sendOrHold(data);
        try c.sendHeld();
        try c.writer().writeAll(data);
    }

    pub fn flush(c: *Conn) !void {
        c.heartbeat.noteWrite(nowMsMonotonic(c.io));
        if (c.ollama_sink != null) return;
        if (c.hold) return c.sendOrHold("");
        try c.sendHeld();
        try c.writer().flush();
    }

    /// On around writes from the inference thread, so a client that is not reading cannot stall it. The socket goes
    /// non-blocking meanwhile (`MSG_DONTWAIT` still blocks a large `send` on macOS). Windows keeps the blocking path.
    pub fn holdWrites(c: *Conn, on: bool) void {
        if (comptime builtin.os.tag == .windows) return;
        const fd = c.stream.socket.handle;
        const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
        const flags = std.c.fcntl(fd, std.c.F.GETFL);
        _ = std.c.fcntl(fd, std.c.F.SETFL, if (on) flags | nonblock else flags & ~nonblock);
        c.hold = on;
    }

    /// `data` behind whatever is already held, as far as the socket takes it; the rest is held.
    fn sendOrHold(c: *Conn, data: []const u8) !void {
        if (comptime builtin.os.tag == .windows) unreachable;
        c.held_sent += try c.sendSome(c.held.items[c.held_sent..]);
        var rest = data;
        if (c.held_sent == c.held.items.len) {
            c.held.clearRetainingCapacity();
            c.held_sent = 0;
            rest = data[try c.sendSome(data)..];
        }
        try c.held.appendSlice(std.heap.c_allocator, rest);
    }

    /// How much of `data` the socket accepted, waiting for room only while the patience lasts.
    fn sendSome(c: *Conn, data: []const u8) !usize {
        const fd = c.stream.socket.handle;
        var sent: usize = 0;
        while (sent < data.len) {
            const n = std.c.send(fd, data[sent..].ptr, data.len - sent, 0);
            if (n >= 0) {
                sent += @intCast(n);
                continue;
            }
            switch (std.posix.errno(n)) {
                .INTR => {},
                .AGAIN => {
                    if (c.hold_wait_ms <= 0) break;
                    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
                    const from = nowMsMonotonic(c.io);
                    const ready = std.posix.poll(&fds, @intCast(c.hold_wait_ms)) catch return error.WriteFailed;
                    c.hold_wait_ms -= @max(1, nowMsMonotonic(c.io) - from);
                    if (ready == 0) break;
                },
                else => return error.WriteFailed,
            }
        }
        return sent;
    }

    /// The connection thread's blocking send of what a held write left behind.
    fn sendHeld(c: *Conn) !void {
        if (c.held.capacity == 0) return;
        defer {
            c.held.clearAndFree(std.heap.c_allocator);
            c.held_sent = 0;
        }
        try c.writer().writeAll(c.held.items[c.held_sent..]);
        try c.writer().flush();
    }

    /// Read up to buf.len bytes; may return fewer (HTTP-style short read). Returns 0 on EOF.
    /// Uses `readVec` because `readSliceShort` blocks until the buffer is full or EOF —
    /// wrong semantics for HTTP request parsing where we read until headers terminate.
    pub fn read(c: *Conn, buf: []u8) !usize {
        if (c.ws_mode != null) {
            while (!http_server.shutdown_requested.load(.acquire)) {
                if (c.awaitReadable(250)) break;
            } else return error.Shutdown;
            const n = @min(buf.len, c.reader().bufferedLen());
            if (n != 0) {
                @memcpy(buf[0..n], try c.reader().take(n));
                return n;
            }
        }
        var bufs: [1][]u8 = .{buf};
        return c.reader().readVec(&bufs) catch |err| switch (err) {
            error.EndOfStream => 0,
            else => |e| e,
        };
    }

    /// Peek without waiting for the rest of a partial frame. The reader can hold bytes
    /// past the last message even when the kernel socket buffer is empty.
    pub fn peekReady(c: *Conn, n: usize) !?[]const u8 {
        const r = c.reader();
        while (r.bufferedLen() < n) {
            if (!try socketReadable(c.stream.socket.handle, 0)) return null;
            _ = try r.peek(r.bufferedLen() + 1);
        }
        return try r.peek(n);
    }

    /// Waits up to `ms` for bytes to read; false when none came. Bytes the reader already
    /// buffered count as readable.
    pub fn awaitReadable(c: *Conn, ms: i64) bool {
        if (c.reader().bufferedLen() > 0) return true;
        if (ms <= 0) return false;
        return socketReadable(c.stream.socket.handle, @intCast(@min(ms, std.math.maxInt(i32)))) catch true;
    }

    /// Longest `close` waits for the peer to hang up before releasing the socket anyway.
    const CLOSE_WAIT_MS: i64 = 5 * 60 * 1000;

    /// A close-delimited body (SSE, NDJSON: no `Content-Length`) ends at the close, so this sends
    /// our FIN and holds the socket until the peer closes. A socket closed under a reader that
    /// still lags is dropped by the kernel with an RST once its FIN_WAIT_2 timer runs out (60 s
    /// on macOS), so the reader gets the whole body and then ECONNRESET, not EOF. A length-framed
    /// response closes at once: its reader knows where the body ends.
    pub fn close(c: *Conn) void {
        c.flush() catch {};
        if (c.length_framed) return c.stream.close(c.io);
        if (comptime builtin.os.tag == .windows) return c.closeAfterPeerWindows();
        const fd = c.stream.socket.handle;
        _ = std.posix.system.shutdown(fd, std.posix.SHUT.WR);
        const deadline = nowMsMonotonic(c.io) + CLOSE_WAIT_MS;
        var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        var sink: [256]u8 = undefined;
        while (nowMsMonotonic(c.io) < deadline and !http_server.shutdown_requested.load(.acquire)) {
            const n = std.posix.poll(&fds, 500) catch break;
            if (n == 0) continue;
            // EOF or reset ends the wait; a byte from a pipelining client is dropped.
            if (std.c.recv(fd, &sink, sink.len, std.posix.MSG.DONTWAIT) <= 0) break;
        }
        c.stream.close(c.io);
    }

    /// Non-blocking probe: has the peer closed the connection? TCP send
    /// buffers absorb hundreds of SSE writes after the client FIN/RST so
    /// `writeAll` only fails seconds late; this surfaces the disconnect
    /// promptly so a long-running decode can be cancelled before the GPU
    /// burns more cycles.
    ///
    /// Uses `poll(timeout=0)` for HUP/ERR, and a zero-byte `recv(MSG_PEEK)`
    /// to disambiguate `POLLIN`-with-data (still alive, client sending) from
    /// `POLLIN`-with-FIN (peer closed, `recv` returns 0). Stray bytes from a
    /// pipelined client are not expected on an SSE response stream — if we
    /// see them, we conservatively treat the connection as live.
    /// Idle interval (ms) between keepalive probes while a streaming
    /// request waits on its first tokens (prefill). Short enough that an
    /// abandoned prefill is noticed and cancelled quickly and that clients
    /// never hit stream-idle timeouts; tiny traffic cost.
    pub const STREAM_KEEPALIVE_MS: i64 = 5000;

    /// `close`'s peer-hangup wait over AFD readiness (Windows sockets take no poll(2)).
    fn closeAfterPeerWindows(c: *Conn) void {
        const h = c.stream.socket.handle;
        c.stream.shutdown(c.io, .send) catch {};
        const deadline = nowMsMonotonic(c.io) + CLOSE_WAIT_MS;
        while (nowMsMonotonic(c.io) < deadline and !http_server.shutdown_requested.load(.acquire)) {
            const ev = win_io.poll(h, win_io.RECEIVE | win_io.GONE, 500) catch break;
            if (ev & win_io.GONE != 0) break;
            // A byte from a pipelining client is dropped.
            if (ev != 0) _ = c.reader().discard(.limited(256)) catch break;
        }
        c.stream.close(c.io);
    }

    pub fn peerClosed(c: *Conn) bool {
        if (comptime builtin.os.tag == .windows)
            return (win_io.poll(c.stream.socket.handle, win_io.GONE, 0) catch return false) != 0;
        const fd = c.stream.socket.handle;
        var fds = [_]std.posix.pollfd{.{
            .fd = fd,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const n = std.posix.poll(&fds, 0) catch return false;
        if (n == 0) return false;
        const revents = fds[0].revents;
        if ((revents & (std.posix.POLL.HUP | std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) return true;
        if ((revents & std.posix.POLL.IN) == 0) return false;
        var peek_buf: [1]u8 = undefined;
        const flags: c_int = std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT;
        const r = std.c.recv(fd, &peek_buf, peek_buf.len, flags);
        if (r == 0) return true; // FIN: peer closed cleanly
        return false; // negative (EAGAIN) or data available → assume alive
    }
};

// ── tests ──

test "Conn.peerClosed: alive socket returns false, closed peer returns true" {
    // Create a connected socket pair (AF_UNIX SOCK_STREAM via socketpair).
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    const rc = std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv);
    try testing.expect(rc == 0);

    const server_fd = sv[0];
    const client_fd = sv[1];

    // Build a Conn that wraps the server-side fd. We only need
    // `stream.socket.handle` for peerClosed, so the Reader/Writer state
    // can stay zeroed.
    var conn: Conn = undefined;
    conn.stream = .{ .socket = .{ .handle = server_fd, .address = undefined } };

    // Healthy connection: no data pending, no FIN → peerClosed returns false.
    try testing.expect(!conn.peerClosed());

    // Client closes its side → server should observe FIN/HUP.
    _ = std.c.close(client_fd);

    // socketpair() returns connected sockets in the kernel; close-of-peer
    // is observable immediately on the other side without delay.
    const closed = conn.peerClosed();
    _ = std.c.close(server_fd);
    try testing.expect(closed);
}

/// Runs `Conn.close` after one response, with a peer that stays connected, and checks whether it
/// held the socket (`close_delimited`) or returned at once.
fn expectCloseWaitsForPeer(close_delimited: bool) !void {
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    try testing.expect(std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv) == 0);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    const tail: []const u8 = if (close_delimited) "data: [DONE]\n\n" else "{}";
    if (close_delimited) {
        try sendSseHeaders(&conn, "test", SSE_ALLOW_HEADERS_DEFAULT);
        try conn.writeAll(tail);
    } else {
        try sendResponseFramed(&conn, "200 OK", "application/json", tail);
    }

    var closed = std.atomic.Value(bool).init(false);
    const closer = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, done: *std.atomic.Value(bool)) void {
            c.close();
            done.store(true, .release);
        }
    }.run, .{ &conn, &closed });
    var client_open = true;
    defer closer.join();
    defer if (client_open) {
        _ = std.c.close(sv[1]);
    };

    // The reader gets the whole response and then EOF ...
    var buf: [512]u8 = undefined;
    var got: usize = 0;
    while (true) {
        const n = std.c.recv(sv[1], &buf[got], buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    try testing.expect(std.mem.endsWith(u8, buf[0..got], tail));

    // ... and only a close-delimited body keeps the server's end open, so the kernel cannot
    // reset a lagging reader.
    var waited: u32 = 0;
    while (!closed.load(.acquire) and waited < 50) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(10), .real) catch {};
    }
    try testing.expectEqual(!close_delimited, closed.load(.acquire));

    _ = std.c.close(sv[1]);
    client_open = false;
    waited = 0;
    while (!closed.load(.acquire) and waited < 300) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(10), .real) catch {};
    }
    try testing.expect(closed.load(.acquire));
}

test "Conn.close keeps the socket until the peer hangs up, after a close-delimited body" {
    try expectCloseWaitsForPeer(true);
}

test "Conn.close does not wait for the peer after a Content-Length response" {
    try expectCloseWaitsForPeer(false);
}

test "readRequest: a head that expects 100-continue gets it before the body is read" {
    var body_buf: [64]u8 = undefined;
    var reply_buf: [256]u8 = undefined;
    // curl sends this for bodies over 1 MB and waits a second for the 100 before sending them.
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    defer conn.close();
    const client = try std.Thread.spawn(.{}, struct {
        fn run(fd: std.posix.fd_t, reply: []u8) void {
            const head = "POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 10\r\n\r\n";
            _ = std.c.send(fd, head, head.len, 0);
            const got = std.c.recv(fd, reply.ptr, reply.len, 0); // the body waits for the 100
            if (got > 0) _ = std.c.send(fd, "0123456789", 10, 0);
            _ = std.c.shutdown(fd, 1);
        }
    }.run, .{ sv[1], &reply_buf });
    const raw = try readRequest(testing.allocator, &conn);
    client.join();
    _ = std.c.close(sv[1]);
    const r = raw orelse return error.TestUnexpectedResult;
    defer testing.allocator.free(r.buf);
    try testing.expectEqualStrings("0123456789", r.buf[r.header_end..r.len]);
    try testing.expect(std.mem.startsWith(u8, &reply_buf, "HTTP/1.1 100 Continue\r\n\r\n"));
    const whole = try readRequestOver("POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}", &body_buf, &reply_buf);
    try testing.expectEqualStrings("", whole.reply); // the body already arrived
}

test "StreamHeartbeat: a write resets the deadline, silence expires it" {
    var hb = StreamHeartbeat{ .last_write_ms = 1_000, .interval_ms = 5_000 };

    // Silent, but not yet for a full interval.
    try testing.expect(!hb.due(1_000));
    try testing.expect(!hb.due(5_999));
    // Exactly the interval is due (the client's clock is not ours to trust).
    try testing.expect(hb.due(6_000));
    try testing.expect(hb.due(60_000));

    // Any byte written to the socket pushes the deadline out.
    hb.noteWrite(60_000);
    try testing.expect(!hb.due(60_001));
    try testing.expect(hb.due(65_000));
}

test "StreamHeartbeat: buffered tokens do NOT reset the deadline" {
    // The regression this guards: the old code beat only when NO token was
    // available (`.idle`). A tool call buffers tokens continuously while
    // writing nothing, so token arrival must not be mistaken for liveness —
    // only `noteWrite` (bytes on the socket) counts.
    var hb = StreamHeartbeat{ .last_write_ms = 0, .interval_ms = 5_000 };
    var now: i64 = 0;
    // 300 tokens arrive over 30s. Not one is written out (buffered tool call).
    var i: usize = 0;
    while (i < 300) : (i += 1) now += 100;
    try testing.expectEqual(@as(i64, 30_000), now);
    try testing.expect(hb.due(now));
}

test "Conn names the client from each request's User-Agent and keeps no header text" {
    const peer: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = peer } }, std.Io.Threaded.global_single_threaded.io());
    try std.testing.expectEqual(instr.Client.other, conn.client);

    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nUser-Agent: opencode/1.4\r\n\r\n");
    try std.testing.expectEqual(instr.Client.opencode, conn.client);
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nHost: x\r\n\r\n");
    try std.testing.expectEqual(instr.Client.other, conn.client);
}

test "Conn clears X-Cache-Deadline-Ms when the next request omits it" {
    const peer: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = peer } }, std.Io.Threaded.global_single_threaded.io());

    conn.noteRequestHeadersAt("POST /v1/cache/import HTTP/1.1\r\nX-Cache-Deadline-Ms: 5000\r\n\r\n", 1000);
    try testing.expectEqual(@as(?u64, 6000), conn.cache_deadline_ms);
    try testing.expect(!conn.cache_deadline_invalid);

    conn.noteRequestHeadersAt("POST /v1/cache/import HTTP/1.1\r\nHost: x\r\n\r\n", 1001);
    try testing.expectEqual(@as(?u64, null), conn.cache_deadline_ms);
    try testing.expect(!conn.cache_deadline_invalid);
}

test "Conn accepts only positive decimal X-Cache-Deadline-Ms values" {
    const peer: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = peer } }, std.Io.Threaded.global_single_threaded.io());

    for ([_][]const u8{ "abc", "0", "-5", "18446744073709551616" }) |value| {
        var headers: [128]u8 = undefined;
        conn.noteRequestHeaders(try std.fmt.bufPrint(&headers, "X-Cache-Deadline-Ms: {s}\r\n\r\n", .{value}));
        try testing.expect(conn.cache_deadline_invalid);
        try testing.expectEqual(@as(?u64, null), conn.cache_deadline_ms);
    }
}

test "Conn tags a request with its X-Session-Key and clears it when the next request has none" {
    const peer: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = peer } }, std.Io.Threaded.global_single_threaded.io());
    try testing.expectEqual(@as(u64, 0), conn.session_key);

    conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nX-Session-Key: abc123\r\n\r\n");
    try testing.expectEqual(Conn.sessionTag("abc123"), conn.session_key);
    try testing.expect(conn.session_key != 0);
    try testing.expect(Conn.sessionTag("abc123") != Conn.sessionTag("abc124"));

    conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nX-Session-Key: abc123\r\nX-Cache-Deadline-Ms: nope\r\n\r\n");
    try testing.expectEqual(Conn.sessionTag("abc123"), conn.session_key);

    conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    try testing.expectEqual(@as(u64, 0), conn.session_key);
}

test "Conn partitions a request with its X-Cache-Group and clears it when the next request has none" {
    const peer: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = peer } }, std.Io.Threaded.global_single_threaded.io());
    try testing.expectEqual(@as(u64, 0), conn.cache_group);

    conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nX-Cache-Group: step-7/grp-2\r\n\r\n");
    try testing.expectEqual(Conn.cacheGroupTag("step-7/grp-2"), conn.cache_group);
    try testing.expect(conn.cache_group != 0);
    try testing.expect(Conn.cacheGroupTag("step-7/grp-2") != Conn.cacheGroupTag("step-8/grp-2"));
    try testing.expectEqual(@as(u64, 0), Conn.cacheGroupTag(""));

    conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    try testing.expectEqual(@as(u64, 0), conn.cache_group);
    try testing.expectEqual(@as(u64, 0), Conn.sessionTag(""));
}

test "Conn: X-MLX-Priority: high from this machine marks its own request only" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const local: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 4242 } };
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = local } }, io);
    try testing.expect(!conn.priority);
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nx-mlx-priority: High\r\n\r\n");
    try testing.expect(conn.priority);
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nX-MLX-Priority: low\r\n\r\n");
    try testing.expect(!conn.priority);
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nX-MLX-Priority: high\r\n\r\n");
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nHost: x\r\n\r\n");
    try testing.expect(!conn.priority);
    // A client behind a proxy on this machine is somewhere else.
    conn.forwarded = true;
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nX-MLX-Priority: high\r\n\r\n");
    try testing.expect(!conn.priority);
    // From another machine the header is a normal request, the trust a LoRA path needs.
    const remote: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 10, 0, 0, 9 }, .port = 4242 } };
    Conn.init(&conn, .{ .socket = .{ .handle = -1, .address = remote } }, io);
    conn.noteRequestHeaders("POST /v1/messages HTTP/1.1\r\nX-MLX-Priority: high\r\n\r\n");
    try testing.expect(!conn.priority);
}

test "Conn: a request's X-Ablation line rides both response heads, and the next request starts without it or the key" {
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]bool{ false, true }) |sse| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, io);
        defer _ = std.c.close(sv[0]);
        conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nX-Ablation-Key: secret-value\r\n\r\n");
        try testing.expectEqualStrings("secret-value", conn.ablation_key.?);
        const line = "X-Ablation: profile=p; strength=1.000; hash=00000000000000aa\r\n";
        @memcpy(conn.ablation_header[0..line.len], line);
        conn.ablation_header_len = line.len;
        if (sse) try sendSseHeaders(&conn, "test", SSE_ALLOW_HEADERS_DEFAULT) else try sendResponseFramed(&conn, "200 OK", "application/json", "{}");
        var buf: [1024]u8 = undefined;
        const n = std.c.recv(sv[1], &buf, buf.len, 0);
        try testing.expect(n > 0);
        const got = buf[0..@intCast(n)];
        const head = got[0 .. std.mem.indexOf(u8, got, "\r\n\r\n").? + 4];
        try testing.expect(std.mem.indexOf(u8, head, "\r\n" ++ line) != null);
        // A browser may send the key and the priority cross-origin and read the X-Ablation line back.
        try testing.expect(std.mem.indexOf(u8, head, "\r\nAccess-Control-Allow-Headers: " ++ SSE_ALLOW_HEADERS_DEFAULT ++ "\r\n") != null);
        try testing.expect(std.mem.indexOf(u8, head, "\r\nAccess-Control-Expose-Headers: X-Ablation\r\n") != null);
        try testing.expect(std.mem.indexOf(u8, got, "secret-value") == null);
        conn.noteRequestHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n");
        try testing.expect(conn.ablation_key == null and conn.ablation == null and conn.ablationHeader().len == 0);
    }
}

test "Conn.init enables TCP_NODELAY (and SO_NOSIGPIPE on Darwin) on accepted TCP sockets" {
    if (comptime builtin.os.tag == .windows) return;
    const addr: std.Io.net.IpAddress = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) };
    var listener = try addr.listen(testing.io, .{ .reuse_address = true });
    defer listener.deinit(testing.io);

    var client = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
    defer client.close(testing.io);
    const accepted = try listener.accept(testing.io);

    var conn: Conn = undefined;
    Conn.init(&conn, accepted, testing.io);
    defer conn.stream.close(testing.io);

    var nodelay: c_int = 0;
    var opt_len: std.posix.socklen_t = @sizeOf(c_int);
    try testing.expectEqual(@as(c_int, 0), std.c.getsockopt(conn.stream.socket.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, &nodelay, &opt_len));
    try testing.expect(nodelay != 0);

    if (comptime builtin.os.tag.isDarwin()) {
        var nosigpipe: c_int = 0;
        opt_len = @sizeOf(c_int);
        try testing.expectEqual(@as(c_int, 0), std.c.getsockopt(conn.stream.socket.handle, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, &nosigpipe, &opt_len));
        try testing.expect(nosigpipe != 0);
    }
}

test "Conn.allowOrigin: the CORS lines go on the final head once, and not beside a relayed one" {
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    defer conn.stream.close(testing.io);
    try testing.expect(conn.allowOrigin("http://localhost:3000"));
    try conn.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
    try conn.writeAll("HTTP/1.1 200 OK\r\nA: b\r\n\r\n");
    try conn.writeAll("HTTP/1.1 in a body\r\n");
    try testing.expect(conn.allowOrigin("http://localhost:3000"));
    try conn.writeAll("HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\n\r\n");
    try testing.expect(!conn.allowOrigin(&@as([400]u8, @splat('x'))));

    const want = "HTTP/1.1 100 Continue\r\n\r\n" ++
        "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: http://localhost:3000\r\nVary: Origin\r\nA: b\r\n\r\n" ++
        "HTTP/1.1 in a body\r\n" ++
        "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    var buf: [1024]u8 = undefined;
    var len: usize = 0;
    while (len < want.len) {
        const n = std.c.recv(sv[1], buf[len..].ptr, buf.len - len, std.posix.MSG.DONTWAIT);
        if (n <= 0) break;
        len += @intCast(n);
    }
    try testing.expectEqualStrings(want, buf[0..len]);
}

test "Conn: a client that stops reading fails the write instead of holding the thread" {
    if (comptime builtin.os.tag == .windows) return;
    const addr: std.Io.net.IpAddress = .{ .ip4 = std.Io.net.Ip4Address.loopback(0) };
    var listener = try addr.listen(testing.io, .{ .reuse_address = true });
    defer listener.deinit(testing.io);
    var client = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
    defer client.close(testing.io);
    const accepted = try listener.accept(testing.io);
    var conn: Conn = undefined;
    Conn.init(&conn, accepted, testing.io);
    defer conn.stream.close(testing.io);
    const fd = accepted.socket.handle;

    var limit: std.posix.timeval = undefined;
    var len: std.posix.socklen_t = @sizeOf(std.posix.timeval);
    try testing.expectEqual(@as(c_int, 0), std.c.getsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, &limit, &len));
    try testing.expect(limit.sec > 0 and limit.sec <= 120);

    const short: std.posix.timeval = .{ .sec = 0, .usec = 100_000 };
    try std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&short));
    const body = try testing.allocator.alloc(u8, 16 * 1024 * 1024);
    defer testing.allocator.free(body);
    @memset(body, 'x');
    try testing.expectError(error.WriteFailed, conn.writeAll(body));
    // The connection is dead from here: what a handler still writes fails at once.
    const from = nowMsMonotonic(testing.io);
    try testing.expectError(error.WriteFailed, conn.writeAll(body));
    try testing.expect(nowMsMonotonic(testing.io) - from < 90);
}
