//! HTTP handlers for `POST /v1/cache/export` (by prompt body, or by session key alone) and `POST /v1/cache/import`.

const std = @import("std");
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const log = @import("../../sdk/util/log.zig");
const http_server = @import("../http/server.zig");
const Conn = @import("../http/conn.zig").Conn;
const router = @import("server_root").http_routes;
const sendResponse = @import("../http/respond.zig").sendResponse;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const sendErrorResponseWithReason = @import("../http/errors.zig").sendErrorResponseWithReason;
const chat_completions = router.chat_completions_api;
const requests = @import("../gpu_thread/requests.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const Scheduler = @import("../gpu_thread/scheduler.zig").Scheduler;

pub var max_export_bytes_override: ?usize = null;

fn effectiveMaxExportBytes() usize {
    return max_export_bytes_override orelse router.max_cache_export_bytes;
}

pub fn speechAsked(root: std.json.ObjectMap) bool {
    if (root.get("audio")) |a| {
        if (a != .null) return true;
    }
    const m = root.get("modalities") orelse return false;
    if (m == .null) return false;
    if (m != .array) return true;
    for (m.array.items) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "text")) return true;
    }
    return false;
}

pub fn handleCacheExport(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    prompt_ids: []const u32,
    has_tools: bool,
    kv_quant_override: ?kv_quant.KVQuantConfig,
    variant: u64,
    cache_key: u64,
    deadline_ms: ?u64,
) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    var req: requests.CacheExportRequest = .{
        .model = lm,
        .prompt_ids = prompt_ids,
        .has_tools = has_tools,
        .kv_quant_override = kv_quant_override,
        .variant = variant,
        .cache_key = cache_key,
        .deadline_ms = deadline_ms,
        .max_bytes = effectiveMaxExportBytes(),
        .admit_transfer_budget = true,
        .allocator = allocator,
    };
    try runExport(allocator, stream, scheduler, &req, .{ .message = "No matching RAM prefix-cache entry" });
}

/// Exports the session's newest committed entry, named by `session_key` (body) or `X-Session-Key` (header).
pub fn handleSessionExport(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    var req: requests.CacheExportRequest = .{
        .model = lm,
        .prompt_ids = &.{},
        .has_tools = false,
        .session = stream.session_key,
        .deadline_ms = stream.cache_deadline_ms,
        .max_bytes = effectiveMaxExportBytes(),
        .admit_transfer_budget = true,
        .allocator = allocator,
    };
    try runExport(allocator, stream, scheduler, &req, .{ .message = "No committed entry for this session", .reason = "session_not_found" });
}

/// What `POST /v1/cache/export`'s JSON body says beyond the chat fields: a body that carries `messages` names a
/// prompt, any other names a session (`session_key` here or `X-Session-Key`). `session_tag` is `Conn.sessionTag`
/// of the key; `deadline_ms` is a duration, counted from the request head.
pub const ExportBody = struct {
    has_messages: bool = false,
    session_tag: ?u64 = null,
    deadline_ms: ?u64 = null,
};

pub const ExportBodyError = error{ InvalidJson, NotObject, BadSessionKey, BadDeadline };

pub fn parseExportBody(allocator: std.mem.Allocator, body: []const u8) ExportBodyError!ExportBody {
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (trimmed.len == 0) return .{};
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch return error.InvalidJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.NotObject;
    const root = parsed.value.object;
    var out: ExportBody = .{ .has_messages = root.contains("messages") };
    if (root.get("session_key")) |v| if (v != .null) {
        if (v != .string or v.string.len == 0) return error.BadSessionKey;
        out.session_tag = Conn.sessionTag(v.string);
    };
    if (root.get("deadline_ms")) |v| if (v != .null) {
        if (v != .integer or v.integer <= 0) return error.BadDeadline;
        out.deadline_ms = @intCast(v.integer);
    };
    return out;
}

fn exportBodyMessage(err: ExportBodyError) []const u8 {
    return switch (err) {
        error.InvalidJson => "Invalid JSON in request body",
        error.NotObject => "Request body must be a JSON object",
        error.BadSessionKey => "session_key must be a non-empty string",
        error.BadDeadline => "deadline_ms must be a positive integer",
    };
}

/// `POST /v1/cache/export`. A body field beats its header (`X-Session-Key`, `X-Cache-Deadline-Ms`).
pub fn handleExportRoute(allocator: std.mem.Allocator, stream: *Conn, body: []const u8, lm: *LoadedModel, head_read_ms: i64) !void {
    const parsed = parseExportBody(allocator, body) catch |err| {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", exportBodyMessage(err), 400);
        return;
    };
    if (parsed.session_tag) |tag| stream.session_key = tag;
    if (parsed.deadline_ms) |duration| stream.cache_deadline_ms = Conn.absoluteDeadline(head_read_ms, duration);
    if (parsed.has_messages) return chat_completions.handleChatCompletions(allocator, stream, body, lm, .cache_export);
    if (stream.session_key == 0) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Cache export needs `messages` or a `session_key`", 400);
        return;
    }
    return handleSessionExport(allocator, stream, lm);
}

const NotFound = struct { message: []const u8, reason: ?[]const u8 = null };

fn runExport(allocator: std.mem.Allocator, stream: *Conn, scheduler: *Scheduler, req: *requests.CacheExportRequest, not_found: NotFound) !void {
    const outcome = scheduler.exportCache(req) catch |err| {
        log.warn("POST /v1/cache/export -> 500 ({s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Cache export failed", 500);
        return;
    };
    switch (outcome) {
        .deadline_passed => {
            try sendErrorResponse(allocator, stream, "408 Request Timeout", "timeout_error", "cache export refused: deadline passed before it started", 408);
        },
        .not_found => try sendErrorResponseWithReason(allocator, stream, "404 Not Found", "not_found", not_found.message, 404, not_found.reason),
        .transfer_unsupported => {
            try sendErrorResponseWithReason(allocator, stream, "409 Conflict", "conflict", transfer_unsupported_message, 409, "transfer_unsupported");
        },
        .identity_pending => {
            try sendErrorResponseWithReason(allocator, stream, "409 Conflict", "conflict", identity_pending_message, 409, "identity_pending");
        },
        .unsupported_model => {
            try sendErrorResponseWithReason(allocator, stream, "422 Unprocessable Entity", "invalid_request_error", unsupported_model_message, 422, "unsupported_model");
        },
        .too_large => |got| {
            var msg_buf: [128]u8 = undefined;
            const msg = router.payloadTooLargeMessage(&msg_buf, @intCast(@min(got, std.math.maxInt(usize))), effectiveMaxExportBytes());
            try sendErrorResponseWithReason(allocator, stream, "413 Payload Too Large", "invalid_request_error", msg, 413, "cache_transfer_too_large");
        },
        .no_memory => try sendErrorResponseWithReason(allocator, stream, "503 Service Unavailable", "insufficient_memory", "cache export refused: planned export peak exceeds available headroom", 503, "cache_export_no_memory"),
        .ok => |res| {
            defer http_server.releaseCacheExportBytes(@intCast(res.bytes.len));
            defer allocator.free(res.bytes);
            try sendExportResponse(stream, res.bytes, res.planned_peak, res.n);
        },
    }
}

fn exportHead(buf: []u8, body_len: usize, planned_peak: u64, tokens: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {d}\r\nX-Cache-Import-Peak: {d}\r\nX-Cache-Tokens: {d}\r\nConnection: close\r\n\r\n", .{ body_len, planned_peak, tokens });
}

fn sendExportResponse(stream: *Conn, body: []const u8, planned_peak: u64, tokens: usize) !void {
    var header_buf: [320]u8 = undefined;
    try stream.writeAll(try exportHead(&header_buf, body.len, planned_peak, tokens));
    stream.length_framed = true;
    try stream.writeAll(body);
}

const ImportHttpError = struct {
    status: []const u8,
    code: u32,
    kind: []const u8,
    message: []const u8,
    reason: ?[]const u8 = null,
};

const transfer_unsupported_message = "cache transfer unsupported: the model's weights could not be hashed (unreadable model path, or MLX_SERVE_KERNEL_DIR is set)";
const unsupported_model_message = "cache transfer refused: model has no module prefix cache (its plugin implements no transfer hooks)";
const identity_pending_message = "cache transfer refused: the model's pack identity is still being hashed, retry later";

fn refusalHttp(r: requests.CacheImportRefusal) ImportHttpError {
    return switch (r) {
        .deadline_passed => .{ .status = "408 Request Timeout", .code = 408, .kind = "timeout_error", .message = "cache import refused: deadline passed before it started" },
        .bad_envelope => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: invalid envelope" },
        .unknown_version => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: unknown envelope version" },
        .truncated_body => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: truncated body" },
        .bad_dtype => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: invalid tensor dtype" },
        .bad_shape => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: invalid tensor shape" },
        .bad_offsets => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: invalid payload offsets" },
        .bad_checksum => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: payload checksum mismatch" },
        .bad_quant_config => .{ .status = "400 Bad Request", .code = 400, .kind = "invalid_request_error", .message = "cache import refused: invalid quant config" },
        .unsupported_model => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = unsupported_model_message, .reason = "unsupported_model" },
        .layout_key => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: layout_key mismatch" },
        .pack_identity => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: pack_identity mismatch" },
        .settings => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: settings mismatch" },
        .quant_config => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: quant_config mismatch" },
        .import_plan => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: plugin import_plan rejected header" },
        .import_arrays => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: plugin import_arrays failed" },
        .describe_mismatch => .{ .status = "422 Unprocessable Entity", .code = 422, .kind = "invalid_request_error", .message = "cache import refused: snapshot identity mismatch" },
        .stale => .{ .status = "409 Conflict", .code = 409, .kind = "conflict", .message = "cache import refused: stale or duplicate entry" },
        .commit_declined => .{ .status = "409 Conflict", .code = 409, .kind = "conflict", .message = "cache import refused: commit declined" },
        .no_memory => .{ .status = "503 Service Unavailable", .code = 503, .kind = "insufficient_memory", .message = "cache import refused: insufficient memory headroom" },
        .transfer_unsupported => .{ .status = "409 Conflict", .code = 409, .kind = "conflict", .message = transfer_unsupported_message, .reason = "transfer_unsupported" },
        .identity_pending => .{ .status = "409 Conflict", .code = 409, .kind = "conflict", .message = identity_pending_message, .reason = "identity_pending" },
    };
}

pub fn handleCacheImport(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    var req: requests.CacheImportRequest = .{
        .model = lm,
        .body = body,
        .deadline_ms = stream.cache_deadline_ms,
        .allocator = allocator,
    };
    const outcome = scheduler.importCache(&req) catch |err| {
        log.warn("POST /v1/cache/import -> 500 ({s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Cache import failed", 500);
        return;
    };
    switch (outcome) {
        .ok => |s| {
            var json_buf: [256]u8 = undefined;
            const json = try std.fmt.bufPrint(
                &json_buf,
                "{{\"n\":{d},\"bytes\":{d},\"decode_ms\":{d},\"admit_ms\":{d},\"import_ms\":{d},\"commit_ms\":{d}}}",
                .{ s.n, s.bytes, s.decode_ms, s.admit_ms, s.import_ms, s.commit_ms },
            );
            try sendResponse(stream, "200 OK", "application/json", json);
        },
        .refused => |r| {
            const e = refusalHttp(r);
            try sendErrorResponseWithReason(allocator, stream, e.status, e.kind, e.message, e.code, e.reason);
        },
    }
}

test "parseExportBody: messages name a prompt, anything else a session" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "", "  \n", "{}", " \n{ }\n" }) |body| {
        const e = try parseExportBody(a, body);
        try std.testing.expect(!e.has_messages and e.session_tag == null and e.deadline_ms == null);
    }
    try std.testing.expect(!(try parseExportBody(a, "{\"model\":\"m\"}")).has_messages);
    try std.testing.expect((try parseExportBody(a, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")).has_messages);
    try std.testing.expect((try parseExportBody(a, "{\"model\":\"m\",\"messages\":[]}")).has_messages);
}

test "parseExportBody reads session_key and deadline_ms" {
    const a = std.testing.allocator;
    const e = try parseExportBody(a, "{\"model\":\"m\",\"session_key\":\"sess-1\",\"deadline_ms\":2500}");
    try std.testing.expectEqual(@as(?u64, Conn.sessionTag("sess-1")), e.session_tag);
    try std.testing.expectEqual(@as(?u64, 2500), e.deadline_ms);
    try std.testing.expect(!e.has_messages);
    const nulls = try parseExportBody(a, "{\"session_key\":null,\"deadline_ms\":null}");
    try std.testing.expect(nulls.session_tag == null and nulls.deadline_ms == null);
    const both = try parseExportBody(a, "{\"session_key\":\"s\",\"messages\":[]}");
    try std.testing.expect(both.has_messages and both.session_tag != null);
}

test "parseExportBody refuses a body it cannot read" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidJson, parseExportBody(a, "{not json"));
    try std.testing.expectError(error.NotObject, parseExportBody(a, "[]"));
    try std.testing.expectError(error.NotObject, parseExportBody(a, "42"));
    try std.testing.expectError(error.BadSessionKey, parseExportBody(a, "{\"session_key\":\"\"}"));
    try std.testing.expectError(error.BadSessionKey, parseExportBody(a, "{\"session_key\":7}"));
    for ([_][]const u8{ "0", "-5", "1.5", "\"100\"" }) |bad| {
        var buf: [64]u8 = undefined;
        const body = try std.fmt.bufPrint(&buf, "{{\"deadline_ms\":{s}}}", .{bad});
        try std.testing.expectError(error.BadDeadline, parseExportBody(a, body));
    }
}

test "exportHead carries the token count and the planned peak" {
    var buf: [320]u8 = undefined;
    const head = try exportHead(&buf, 1024, 4096, 42);
    try std.testing.expect(std.mem.startsWith(u8, head, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, head, "Content-Length: 1024\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, head, "X-Cache-Import-Peak: 4096\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, head, "X-Cache-Tokens: 42\r\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, head, "\r\n\r\n"));
    const max = try exportHead(&buf, std.math.maxInt(usize), std.math.maxInt(u64), std.math.maxInt(usize));
    try std.testing.expect(max.len < buf.len);
}
