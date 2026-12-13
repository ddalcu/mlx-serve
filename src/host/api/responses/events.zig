//! sendResponsesEvent

const std = @import("std");

const Conn = @import("../../http/conn.zig").Conn;
const sendAnthropicEvent = @import("server_root").http_routes.anthropic_api.sendAnthropicEvent;

/// Wrap a Responses-API streaming event payload with `sequence_number` (which
/// the OpenAI Responses streaming schema requires on every event), then send.
/// The `payload` is expected to be a JSON object string ending in `}`.
pub fn sendResponsesEvent(
    allocator: std.mem.Allocator,
    stream: *Conn,
    seq: *u64,
    event_name: []const u8,
    payload: []const u8,
) !void {
    if (payload.len < 2 or payload[0] != '{' or payload[payload.len - 1] != '}') {
        // Malformed payload — fall back to raw send (defensive; should not happen).
        try sendAnthropicEvent(stream, event_name, payload);
        return;
    }
    var num_buf: [32]u8 = undefined;
    const num_str = try std.fmt.bufPrint(&num_buf, "{d}", .{seq.*});
    seq.* += 1;
    // Detect whether the object has any existing fields (decides leading comma).
    var has_fields = false;
    for (payload[1 .. payload.len - 1]) |c| {
        if (!std.ascii.isWhitespace(c)) {
            has_fields = true;
            break;
        }
    }
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    const tmp = bfa.allocator();
    const field = "\"sequence_number\":";
    const needed = payload.len - 1 + @as(usize, if (has_fields) 1 else 0) + field.len + num_str.len + 1;
    const out = try tmp.alloc(u8, needed);
    defer tmp.free(out);
    var pos: usize = 0;
    @memcpy(out[pos..][0 .. payload.len - 1], payload[0 .. payload.len - 1]);
    pos += payload.len - 1;
    if (has_fields) {
        out[pos] = ',';
        pos += 1;
    }
    @memcpy(out[pos..][0..field.len], field);
    pos += field.len;
    @memcpy(out[pos..][0..num_str.len], num_str);
    pos += num_str.len;
    out[pos] = '}';
    try sendAnthropicEvent(stream, event_name, out);
}

// ── tests ──

test "sendResponsesEvent: zero heap allocations on normal payloads and >4 KiB heap fallback" {
    const testing = std.testing;
    const a = testing.allocator;
    const capture = @import("../../media_jobs/plugin/test_conn.zig").capture;

    // 1. Normal and empty-object payloads do 0 heap allocations.
    {
        var seq: u64 = 7;
        const raw = try capture(a, struct {
            fn run(conn: *Conn, s: *u64) !void {
                try sendResponsesEvent(testing.failing_allocator, conn, s, "response.output_text.delta", "{\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}");
                try sendResponsesEvent(testing.failing_allocator, conn, s, "response.ping", "{}");
            }
        }.run, .{&seq});
        defer a.free(raw);
        try testing.expectEqual(@as(u64, 9), seq);
        try testing.expectEqualStrings(
            \\event: response.output_text.delta
            \\data: {"type":"response.output_text.delta","delta":"hi","sequence_number":7}
            \\
            \\event: response.ping
            \\data: {"sequence_number":8}
            \\
            \\
        , raw);
    }

    // 2. Payload > 4 KiB triggers heap fallback cleanly with zero leaks.
    {
        var big_payload: std.ArrayList(u8) = .empty;
        defer big_payload.deinit(a);
        var zs: [4500]u8 = @splat('Z');
        try big_payload.appendSlice(a, "{\"delta\":\"");
        try big_payload.appendSlice(a, &zs);
        try big_payload.appendSlice(a, "\"}");

        var seq: u64 = 12;
        const raw = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator, s: *u64, payload: []const u8) !void {
                try sendResponsesEvent(al, conn, s, "response.output_text.delta", payload);
            }
        }.run, .{ a, &seq, big_payload.items });
        defer a.free(raw);
        try testing.expectEqual(@as(u64, 13), seq);
        const want = try std.fmt.allocPrint(a, "event: response.output_text.delta\ndata: {s},\"sequence_number\":12}}\n\n", .{big_payload.items[0 .. big_payload.items.len - 1]});
        defer a.free(want);
        try testing.expectEqualStrings(want, raw);
    }
}
