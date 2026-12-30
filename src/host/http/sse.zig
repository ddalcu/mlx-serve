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
    tool_preview: ?@import("../chat/tools/dsml_preview.zig").Event = null,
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
    try w.print(
        \\{{"id":"chatcmpl-{d}","object":"chat.completion.chunk","created":{d},"model":"{s}","system_fingerprint":"mlx-serve","choices":[{{"index":0,"delta":{{
    , .{ chat_id, created, model_name });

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

    if (delta.tool_preview) |p| {
        if (need_comma) try w.writeByte(',');
        try w.print("\"tool_preview\":{{\"index\":{d},\"parameter\":", .{p.index});
        try writeJsonString(w, p.parameter);
        if (p.text) |text| {
            try w.writeAll(",\"type\":\"tool-input-delta\",\"text\":");
            try writeJsonString(w, text);
        } else {
            try w.writeAll(",\"type\":\"tool-input-start\",\"name\":");
            try writeJsonString(w, p.name);
        }
        try w.writeByte('}');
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
