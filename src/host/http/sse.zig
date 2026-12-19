//! DeltaFields, ChunkExtras; sendSSEChunk, usage chunk; keepalive

const std = @import("std");
const io_util = @import("../../sdk/util/io_util.zig");
const nowSecs = io_util.nowSecs;
const nowMsMonotonic = io_util.nowMsMonotonic;

const Conn = @import("conn.zig").Conn;
const finishDetailsField = @import("../chat/tools/pipeline.zig").finishDetailsField;
const logHttpSseData = @import("respond.zig").logHttpSseData;
const writeJsonString = @import("../../sdk/util/json_text.zig").write;
const sendAnthropicEvent = @import("server_root").http_routes.anthropic_api.sendAnthropicEvent;

const DeltaFields = struct {
    role: ?[]const u8,
    content: ?[]const u8,
    reasoning_content: ?[]const u8 = null,
    tool_calls_json: ?[]const u8 = null,
};

/// Per-choice fields that sit BESIDE `delta`, not inside it. Defaulted so a
/// call site that has nothing to add passes `.{}` — every existing emitter
/// keeps its exact bytes, which is what makes this additive.
const ChunkExtras = struct {
    /// Already-rendered `{"content":[…]}` from `formatLogprobsObject`, or null
    /// to omit the key entirely.
    logprobs_json: ?[]const u8 = null,
};

/// How a stream ended: the wire `finish_reason` plus, when the
/// degenerate-tail guard cut it, the sibling cause (`finishDetailsField`).
const Finish = struct {
    reason: []const u8,
    details: ?[]const u8 = null,
};

/// The two halves of the request-invariant chunk frame, written ONCE for
/// `writeSSEChunk` and `ChunkFramer.init` alike — both emitters share these
/// literals, so the head cannot drift. `chunk_head_fmt` carries the `data: `
/// SSE prefix because the framer composes the whole event; the one-shot
/// writer slices it off at comptime. `created` stays a per-chunk argument:
/// the framer re-reads the clock per event exactly as `sendSSEChunk` did.
const chunk_head_fmt =
    \\data: {{"id":"chatcmpl-{d}","object":"chat.completion.chunk","created":
;
const chunk_mid_fmt =
    \\,"model":"{s}","system_fingerprint":"mlx-serve","choices":[{{"index":0,"delta":{{
;

fn writeSSEChunk(
    w: *std.Io.Writer,
    chat_id: i64,
    created: i64,
    model_name: []const u8,
    delta: DeltaFields,
    finish: ?Finish,
    usage_json: ?[]const u8,
    timings_json: ?[]const u8,
    extras: ChunkExtras,
) std.Io.Writer.Error!void {
    try w.print(chunk_head_fmt["data: ".len..], .{chat_id});
    try w.print("{d}", .{created});
    try w.print(chunk_mid_fmt, .{model_name});
    try writeDeltaAndTail(w, delta, finish, usage_json, timings_json, extras);
}

/// Everything after `"delta":{` — the delta fields, then the choice tail
/// (`finish_reason`, sibling `logprobs`), `usage`, optional `timings`, and
/// the closing `}`. Shared by `writeSSEChunk` and `ChunkFramer` so the two
/// emit paths cannot drift apart byte-wise.
fn writeDeltaAndTail(
    w: *std.Io.Writer,
    delta: DeltaFields,
    finish: ?Finish,
    usage_json: ?[]const u8,
    timings_json: ?[]const u8,
    extras: ChunkExtras,
) std.Io.Writer.Error!void {
    var need_comma = false;

    if (delta.role) |role| {
        try w.writeAll("\"role\":\"");
        try w.writeAll(role);
        try w.writeByte('"');
        need_comma = true;
    }

    if (delta.content) |content| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"content\":");
        try writeJsonString(w, content);
        need_comma = true;
    }

    if (delta.reasoning_content) |reasoning| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"reasoning_content\":");
        try writeJsonString(w, reasoning);
        need_comma = true;
    }

    if (delta.tool_calls_json) |tc_json| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"tool_calls\":");
        try w.writeAll(tc_json);
    }

    // Build the finish_reason field (+ its sibling cause, when there is one)
    var fr_buf: [64]u8 = undefined;
    const fr_str = if (finish) |f|
        std.fmt.bufPrint(&fr_buf, "\"{s}\"", .{f.reason}) catch "null"
    else
        "null";
    const fd_str = if (finish) |f| finishDetailsField(f.reason, f.details) else "";
    try w.print(
        \\}},"finish_reason":{s}{s}
    , .{ fr_str, fd_str });

    // `logprobs` is a sibling of `delta` on the choice, not a field inside it.
    if (extras.logprobs_json) |lp| {
        try w.writeAll(",\"logprobs\":");
        try w.writeAll(lp);
    }

    try w.writeAll("}],\"usage\":");
    try w.writeAll(usage_json orelse "null");

    // Optional `timings` tail. Inserted as a top-level field next to `usage`
    // — matches the llama.cpp shape so clients that key off it work as-is.
    if (timings_json) |t| {
        try w.writeAll(",\"timings\":");
        try w.writeAll(t);
    }
    try w.writeByte('}');
}

pub fn sendSSEChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    delta: DeltaFields,
    /// `null` on every mid-stream delta; the two FINAL chunks pass the reason
    /// and, when the degenerate-tail guard cut the turn, its cause. Modelled
    /// as one value so a site cannot report the reason and forget the cause.
    finish: ?Finish,
    usage_json: ?[]const u8,
    timings_json: ?[]const u8,
    extras: ChunkExtras,
) !void {
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    writeSSEChunk(&out.writer, chat_id, nowSecs(stream.io), model_name, delta, finish, usage_json, timings_json, extras) catch return error.OutOfMemory;

    const chunk = out.written();
    logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

/// A streaming request's invariant chunk frame. `chatcmpl-<id>`, the model
/// name, the fingerprint and the `"delta":{` head are the same bytes on every
/// token's event, so they are rendered ONCE here; `send` then composes the
/// whole `data: …\n\n` event in one reused buffer and writes it in a single
/// call — byte-identical to `sendSSEChunk` per event, without the per-token
/// format pass, allocator setup or the three separate stream writes.
pub const ChunkFramer = struct {
    allocator: std.mem.Allocator,
    /// `data: {"id":"chatcmpl-<id>","object":"chat.completion.chunk","created":`
    head: []u8,
    /// `,"model":"<m>","system_fingerprint":"mlx-serve","choices":[{"index":0,"delta":{`
    mid: []u8,
    /// Chunk scratch; `clearRetainingCapacity` keeps the stream's high-water
    /// allocation across tokens instead of a fresh buffer per event.
    out: std.Io.Writer.Allocating,

    pub fn init(allocator: std.mem.Allocator, chat_id: i64, model_name: []const u8) !ChunkFramer {
        var framer: ChunkFramer = .{
            .allocator = allocator,
            .head = &.{},
            .mid = &.{},
            .out = .init(allocator),
        };
        errdefer framer.deinit();
        try framer.out.writer.print(chunk_head_fmt, .{chat_id});
        framer.head = try framer.out.toOwnedSlice();
        try framer.out.writer.print(chunk_mid_fmt, .{model_name});
        framer.mid = try framer.out.toOwnedSlice();
        return framer;
    }

    pub fn deinit(self: *ChunkFramer) void {
        self.allocator.free(self.head);
        self.allocator.free(self.mid);
        self.out.deinit();
    }

    /// One `data: <chunk>\n\n` event, byte-identical to `sendSSEChunk`'s.
    pub fn send(
        self: *ChunkFramer,
        stream: *Conn,
        delta: DeltaFields,
        finish: ?Finish,
        usage_json: ?[]const u8,
        timings_json: ?[]const u8,
        extras: ChunkExtras,
    ) !void {
        self.out.clearRetainingCapacity();
        const w = &self.out.writer;
        w.writeAll(self.head) catch return error.OutOfMemory;
        w.print("{d}", .{nowSecs(stream.io)}) catch return error.OutOfMemory;
        w.writeAll(self.mid) catch return error.OutOfMemory;
        writeDeltaAndTail(w, delta, finish, usage_json, timings_json, extras) catch return error.OutOfMemory;
        w.writeAll("\n\n") catch return error.OutOfMemory;
        const event = self.out.written();
        logHttpSseData(event["data: ".len .. event.len - "\n\n".len]);
        try stream.writeAllNoFlush(event);
        try stream.flush();
        // A one-off large chunk (big tool-call args) must not pin the stream's
        // scratch at its peak — drop back to the old 4 KiB stack budget.
        if (self.out.writer.buffer.len > 4096) self.out.shrinkRetainingCapacity(4096);
    }
};

/// The `/v1/completions` twin of `ChunkFramer`: its `created` is bound once
/// per stream, so the entire head up to the JSON `text` value is
/// request-invariant and renders once. `send` emits the same bytes the
/// loop's inline writer produced: `data: ` + head + escaped text +
/// `,"logprobs":<lp>,"finish_reason":null}]}` + `\n\n` in one stream write.
pub const TextChunkFramer = struct {
    allocator: std.mem.Allocator,
    /// `data: {"id":"cmpl-<id>","object":"text_completion.chunk","created":<ts>,
    /// "model":"<m>","system_fingerprint":"mlx-serve","choices":[{"index":0,"text":`
    head: []u8,
    /// Chunk scratch, kept across tokens.
    out: std.Io.Writer.Allocating,

    pub fn init(allocator: std.mem.Allocator, cmpl_id: i64, created: i64, model_name: []const u8) !TextChunkFramer {
        var framer: TextChunkFramer = .{
            .allocator = allocator,
            .head = &.{},
            .out = .init(allocator),
        };
        errdefer framer.deinit();
        try framer.out.writer.print(
            \\data: {{"id":"cmpl-{d}","object":"text_completion.chunk","created":{d},"model":"{s}","system_fingerprint":"mlx-serve","choices":[{{"index":0,"text":
        , .{ cmpl_id, created, model_name });
        framer.head = try framer.out.toOwnedSlice();
        return framer;
    }

    pub fn deinit(self: *TextChunkFramer) void {
        self.allocator.free(self.head);
        self.out.deinit();
    }

    /// `lp_field` is the already-rendered `logprobs` VALUE (`{...}` or the
    /// literal `null`) — OpenAI sends `null`, never an absent key.
    pub fn send(self: *TextChunkFramer, stream: *Conn, token_text: []const u8, lp_field: []const u8) !void {
        self.out.clearRetainingCapacity();
        const w = &self.out.writer;
        w.writeAll(self.head) catch return error.OutOfMemory;
        writeJsonString(w, token_text) catch return error.OutOfMemory;
        w.print(",\"logprobs\":{s},\"finish_reason\":null}}]}}", .{lp_field}) catch return error.OutOfMemory;
        w.writeAll("\n\n") catch return error.OutOfMemory;
        const event = self.out.written();
        logHttpSseData(event["data: ".len .. event.len - "\n\n".len]);
        try stream.writeAllNoFlush(event);
        try stream.flush();
        if (self.out.writer.buffer.len > 4096) self.out.shrinkRetainingCapacity(4096);
    }
};

/// The `stream_options.include_usage` chunk: OpenAI's shape is an EMPTY
/// `choices` array beside the usage object — no delta, no finish_reason, no
/// logprobs (all per-choice fields; the final chunk already carried them).
pub fn sendSSEUsageChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    usage_json: []const u8,
    timings_json: ?[]const u8,
) !void {
    var stack_buf: [2048]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    (struct {
        fn write(w: *std.Io.Writer, id: i64, created: i64, model: []const u8, usage: []const u8, timings: ?[]const u8) std.Io.Writer.Error!void {
            try w.print(
                \\{{"id":"chatcmpl-{d}","object":"chat.completion.chunk","created":{d},"model":"{s}","system_fingerprint":"mlx-serve","choices":[],"usage":{s}
            , .{ id, created, model, usage });
            if (timings) |t| {
                try w.writeAll(",\"timings\":");
                try w.writeAll(t);
            }
            try w.writeByte('}');
        }
    }).write(&out.writer, chat_id, nowSecs(stream.io), model_name, usage_json, timings_json) catch return error.OutOfMemory;

    const chunk = out.written();
    logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

/// The `return_progress` prefill frame: the usage-chunk shape (EMPTY
/// `choices`, no delta) beside a top-level `prompt_progress` object — the
/// llama.cpp/vLLM convention a progress bar renders from. `processed` and
/// `total` are ABSOLUTE (the restored cache included), `time_ms` counts
/// prompt-processing time from prefill start.
pub fn sendSSEPrefillProgressChunk(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    total: u64,
    cached: u64,
    processed: u64,
    time_ms: i64,
) !void {
    var stack_buf: [2048]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();

    out.writer.print(
        \\{{"id":"chatcmpl-{d}","object":"chat.completion.chunk","created":{d},"model":"{s}","system_fingerprint":"mlx-serve","choices":[],"prompt_progress":{{"total":{d},"cache":{d},"processed":{d},"time_ms":{d}
        , .{ chat_id, nowSecs(stream.io), model_name, total, cached, processed, time_ms },
    ) catch return error.OutOfMemory;
    // Close prompt_progress, then the frame's root object: two explicit appends,
    // so no escaped-brace question hangs over the literal above.
    try out.writer.writeByte('}');
    try out.writer.writeByte('}');

    const chunk = out.written();
    logHttpSseData(chunk);
    try stream.writeAllNoFlush("data: ");
    try stream.writeAllNoFlush(chunk);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

// ── Shared utilities ──

/// SSE comment keepalive for the OpenAI-style streaming surfaces. Comments
/// are SSE-spec-legal and skipped by every SSE parser. No-op on the
/// WebSocket transport — a raw comment line would corrupt WS framing, and
/// WS has protocol-level liveness of its own.
pub fn sendStreamKeepalive(stream: *Conn) !void {
    if (stream.ws_mode != null) return;
    try stream.writeAll(": keepalive\n\n");
}

/// Which no-op event a surface uses to prove liveness.
const KeepaliveStyle = enum { sse_comment, anthropic_ping };

/// Emit a keepalive iff the socket has been SILENT for `STREAM_KEEPALIVE_MS`.
///
/// Every streaming token loop calls this once per iteration — not just on the
/// `.idle` (waiting-for-first-token) path. Those two are different facts: a
/// surface buffering tokens for tool-call or thinking detection is receiving
/// tokens steadily while writing nothing, and only bytes on the wire hold off
/// a client's idle-body timeout (Node's `fetch`/undici: 300 s, then
/// `TypeError: terminated`). A one-shot `write_file` of a whole source file
/// buffers for exactly that long.
pub fn beatStreamKeepalive(stream: *Conn, style: KeepaliveStyle) !void {
    if (!stream.keepaliveDue()) return;
    switch (style) {
        .sse_comment => try sendStreamKeepalive(stream),
        .anthropic_ping => try sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}"),
    }
    // The WS transport no-ops both senders; stamp regardless so a bridged
    // connection doesn't re-evaluate the deadline on every token.
    stream.heartbeat.noteWrite(nowMsMonotonic(stream.io));
}

// ── tests ──

test "sendSSEPrefillProgressChunk: exact wire format, zero heap allocations" {
    const testing = std.testing;
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const raw = try capture(a, struct {
        fn run(conn: *Conn) !void {
            try sendSSEPrefillProgressChunk(testing.failing_allocator, conn, 7, "m/test", 27_300, 11_715, 17_859, 3_400);
        }
    }.run, .{});
    defer a.free(raw);
    try testing.expect(std.mem.startsWith(u8, raw, "data: {\"id\":\"chatcmpl-7\",\"object\":\"chat.completion.chunk\",\"created\":"));
    try testing.expect(std.mem.indexOf(u8, raw, "\"choices\":[]") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"prompt_progress\":{\"total\":27300,\"cache\":11715,\"processed\":17859,\"time_ms\":3400}") != null);
    // The frame closes BOTH objects: prompt_progress then the root.
    try testing.expect(std.mem.endsWith(u8, raw, "3400}}\n\n"));
}

test "sendSSEChunk and sendSSEUsageChunk: zero heap allocations on normal chunks, exact wire format, and >4 KiB heap fallback" {
    const testing = std.testing;
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const jsonEscape = @import("../api/format.zig").jsonEscape;

    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";
    const esc_special = try jsonEscape(a, special);
    defer a.free(esc_special);

    // 1. Normal content, reasoning, role+content, extras/finish, and usage chunks perform 0 heap allocations.
    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn, s: []const u8) !void {
                try sendSSEChunk(testing.failing_allocator, conn, 42, "m/test", .{ .role = null, .content = s }, null, null, null, .{});
            }
        }.run, .{special});
        defer a.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "data: {\"id\":\"chatcmpl-42\",\"object\":\"chat.completion.chunk\",\"created\":"));
        try testing.expect(std.mem.endsWith(u8, raw, "\n\n"));
        const json = raw["data: ".len .. raw.len - 2];
        const want_delta = try std.fmt.allocPrint(a, "\"delta\":{{\"content\":{s}}},\"finish_reason\":null", .{esc_special});
        defer a.free(want_delta);
        try testing.expect(std.mem.indexOf(u8, json, want_delta) != null);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(special, parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string);
    }

    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn, s: []const u8) !void {
                try sendSSEChunk(testing.failing_allocator, conn, 42, "m/test", .{ .role = null, .content = null, .reasoning_content = s }, null, null, null, .{});
            }
        }.run, .{special});
        defer a.free(raw);
        const json = raw["data: ".len .. raw.len - 2];
        var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(special, parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("reasoning_content").?.string);
    }

    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn) !void {
                try sendSSEChunk(testing.failing_allocator, conn, 42, "m/test", .{ .role = "assistant", .content = "" }, .{ .reason = "stop", .details = null }, null, "{\"predicted_n\":5}", .{ .logprobs_json = "{\"content\":[]}" });
            }
        }.run, .{});
        defer a.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"stop\",\"logprobs\":{\"content\":[]}}],\"usage\":null,\"timings\":{\"predicted_n\":5}}") != null);
    }

    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn) !void {
                try sendSSEUsageChunk(testing.failing_allocator, conn, 42, "m/test", "{\"prompt_tokens\":10}", "{\"predicted_n\":5}");
            }
        }.run, .{});
        defer a.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "\"choices\":[],\"usage\":{\"prompt_tokens\":10},\"timings\":{\"predicted_n\":5}}") != null);
    }

    // 2. Payload > 4 KiB triggers heap fallback cleanly with zero leaks and exact JSON parity.
    {
        var big: [5000]u8 = @splat('A');
        big[0] = '"';
        big[2500] = '\n';
        big[4999] = '\\';
        const raw = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator, s: []const u8) !void {
                try sendSSEChunk(al, conn, 42, "m/test", .{ .role = null, .content = s }, null, null, null, .{});
            }
        }.run, .{ a, &big });
        defer a.free(raw);
        try testing.expect(std.mem.startsWith(u8, raw, "data: "));
        try testing.expect(std.mem.endsWith(u8, raw, "\n\n"));
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw["data: ".len .. raw.len - 2], .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(&big, parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("content").?.string);
    }
}

test "ChunkFramer emits byte-identical events to sendSSEChunk across every field combination" {
    const testing = std.testing;
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;

    const Case = struct {
        delta: DeltaFields,
        finish: ?Finish,
        usage_json: ?[]const u8,
        timings_json: ?[]const u8,
        extras: ChunkExtras,
    };
    const cases = [_]Case{
        .{ .delta = .{ .role = "assistant", .content = "" }, .finish = null, .usage_json = null, .timings_json = null, .extras = .{} },
        .{ .delta = .{ .role = null, .content = "hi \"q\"\n héllo " }, .finish = null, .usage_json = null, .timings_json = null, .extras = .{} },
        .{ .delta = .{ .role = null, .content = "tok" }, .finish = null, .usage_json = null, .timings_json = null, .extras = .{ .logprobs_json = "{\"content\":[{\"token\":\"tok\"}]}" } },
        .{ .delta = .{ .role = null, .content = null, .reasoning_content = "thinking <tag>" }, .finish = null, .usage_json = null, .timings_json = null, .extras = .{} },
        .{ .delta = .{ .role = null, .content = null, .tool_calls_json = "[{\"id\":\"c1\"}]" }, .finish = null, .usage_json = null, .timings_json = null, .extras = .{} },
        .{ .delta = .{ .role = null, .content = null }, .finish = .{ .reason = "stop", .details = "repetition_loop" }, .usage_json = null, .timings_json = null, .extras = .{} },
        .{ .delta = .{ .role = null, .content = null }, .finish = .{ .reason = "length" }, .usage_json = null, .timings_json = "{\"predicted_n\":5}", .extras = .{} },
        .{ .delta = .{ .role = "assistant", .content = "x", .reasoning_content = "r", .tool_calls_json = "[]" }, .finish = .{ .reason = "tool_calls" }, .usage_json = "{\"prompt_tokens\":1}", .timings_json = null, .extras = .{ .logprobs_json = "{\"content\":[]}" } },
    };

    // `created` is the real clock; normalize it so a second boundary between
    // the two sends can't flake the byte compare.
    const normCreated = struct {
        fn f(al: std.mem.Allocator, bytes: []const u8) ![]u8 {
            var out = try al.dupe(u8, bytes);
            const key = "\"created\":";
            const i = std.mem.indexOf(u8, out, key).? + key.len;
            var j = i;
            while (j < out.len and out[j] >= '0' and out[j] <= '9') : (j += 1) out[j] = '0';
            return out;
        }
    }.f;

    var framer: ChunkFramer = try .init(a, 42, "m/test");
    defer framer.deinit();
    for (cases) |c| {
        const raw_ref = try capture(a, struct {
            fn run(conn: *Conn, cc: Case) !void {
                try sendSSEChunk(testing.failing_allocator, conn, 42, "m/test", cc.delta, cc.finish, cc.usage_json, cc.timings_json, cc.extras);
            }
        }.run, .{c});
        defer a.free(raw_ref);
        const raw_new = try capture(a, struct {
            fn run(conn: *Conn, f: *ChunkFramer, cc: Case) !void {
                try f.send(conn, cc.delta, cc.finish, cc.usage_json, cc.timings_json, cc.extras);
            }
        }.run, .{ &framer, c });
        defer a.free(raw_new);
        const ref_norm = try normCreated(a, raw_ref);
        defer a.free(ref_norm);
        const new_norm = try normCreated(a, raw_new);
        defer a.free(new_norm);
        try testing.expectEqualStrings(ref_norm, new_norm);
    }
}

test "TextChunkFramer emits byte-identical events to the completions chunk writer" {
    const testing = std.testing;
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;

    // The writer completions.zig's token loop ran per chunk, verbatim.
    const RefWrite = struct {
        fn write(w: *std.Io.Writer, id: i64, created: i64, model: []const u8, text: []const u8, lp: []const u8) std.Io.Writer.Error!void {
            try w.print(
                \\{{"id":"cmpl-{d}","object":"text_completion.chunk","created":{d},"model":"{s}","system_fingerprint":"mlx-serve","choices":[{{"index":0,"text":
            , .{ id, created, model });
            try writeJsonString(w, text);
            try w.print(",\"logprobs\":{s},\"finish_reason\":null}}]}}", .{lp});
        }
    };
    const sendRef = struct {
        fn f(al: std.mem.Allocator, conn: *Conn, id: i64, created: i64, model: []const u8, text: []const u8, lp: []const u8) !void {
            var stack_buf: [4096]u8 = undefined;
            var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, al);
            var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
            defer out.deinit();
            RefWrite.write(&out.writer, id, created, model, text, lp) catch return error.OutOfMemory;
            const chunk = out.written();
            logHttpSseData(chunk);
            try conn.writeAllNoFlush("data: ");
            try conn.writeAllNoFlush(chunk);
            try conn.writeAllNoFlush("\n\n");
            try conn.flush();
        }
    }.f;

    var framer: TextChunkFramer = try .init(a, 7, 1_700_000_000, "m/test");
    defer framer.deinit();
    const cases = [_][2][]const u8{
        .{ "tok", "null" },
        .{ "hi \"q\"\n héllo ", "{\"content\":[]}" },
        .{ "\xC3\xA9 end", "null" },
    };
    for (cases) |c| {
        const raw_ref = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator, text: []const u8, lp: []const u8) !void {
                try sendRef(al, conn, 7, 1_700_000_000, "m/test", text, lp);
            }
        }.run, .{ a, c[0], c[1] });
        defer a.free(raw_ref);
        const raw_new = try capture(a, struct {
            fn run(conn: *Conn, f: *TextChunkFramer, text: []const u8, lp: []const u8) !void {
                try f.send(conn, text, lp);
            }
        }.run, .{ &framer, c[0], c[1] });
        defer a.free(raw_new);
        try testing.expectEqualStrings(raw_ref, raw_new);
    }
}
