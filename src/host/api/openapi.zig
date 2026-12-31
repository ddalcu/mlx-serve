//! `GET /openapi.json` — OpenAPI 3.1.0 specification generated directly from
//! `src/host/http/routes.zig`. Bodies stay permissive until handlers carry
//! typed schemas that can be generated from code without drift.

const std = @import("std");
const build_options = @import("build_options");
const routes = @import("../http/routes.zig");
const format = @import("format.zig");

fn isBinaryContentType(ct: []const u8) bool {
    return std.mem.startsWith(u8, ct, "audio/") or std.mem.eql(u8, ct, "application/octet-stream");
}

fn isJsonLikeContentType(ct: []const u8) bool {
    return std.mem.eql(u8, ct, "application/json") or
        std.mem.eql(u8, ct, "application/x-ndjson") or
        std.mem.eql(u8, ct, "multipart/form-data");
}

fn appendOperationId(allocator: std.mem.Allocator, out: *std.ArrayList(u8), route: routes.Route) !void {
    try out.appendSlice(allocator, @tagName(route.method));
    if (std.mem.eql(u8, route.path, "/")) {
        try out.appendSlice(allocator, "Root");
        return;
    }
    var cap = true;
    for (route.path) |ch| {
        if (ch == '/' or ch == '-' or ch == '.' or ch == '_') {
            cap = true;
            continue;
        }
        if (ch == '{') {
            try out.appendSlice(allocator, "By");
            cap = true;
            continue;
        }
        if (ch == '}') {
            cap = true;
            continue;
        }
        if (cap and ch >= 'a' and ch <= 'z') {
            try out.append(allocator, ch - 'a' + 'A');
            cap = false;
        } else {
            try out.append(allocator, ch);
            cap = false;
        }
    }
}

fn appendMediaType(allocator: std.mem.Allocator, out: *std.ArrayList(u8), ct: []const u8) !void {
    const schema = if (isBinaryContentType(ct))
        "{\"type\":\"string\",\"format\":\"binary\"}"
    else if (isJsonLikeContentType(ct))
        "{\"type\":\"object\"}"
    else
        "{\"type\":\"string\"}";
    try out.print(allocator, "\"{s}\":{{\"schema\":{s}}}", .{ ct, schema });
}

fn appendParameters(allocator: std.mem.Allocator, out: *std.ArrayList(u8), route: routes.Route) !void {
    const has_id = route.hasIdParam();
    if (!has_id and route.query_params.len == 0) return;

    try out.appendSlice(allocator, ",\"parameters\":[");
    var first = true;
    if (has_id) {
        first = false;
        try out.appendSlice(allocator, "{\"name\":\"id\",\"in\":\"path\",\"required\":true,\"schema\":{\"type\":\"string\"}}");
    }
    for (route.query_params) |qp| {
        if (!first) try out.append(allocator, ',');
        first = false;
        const desc = try format.jsonEscape(allocator, qp.description);
        defer allocator.free(desc);
        try out.print(allocator, "{{\"name\":\"{s}\",\"in\":\"query\",\"required\":{},\"description\":{s},\"schema\":{{\"type\":\"string\"", .{
            qp.name, qp.required, desc,
        });
        if (qp.enum_values.len > 0) {
            try out.appendSlice(allocator, ",\"enum\":[");
            for (qp.enum_values, 0..) |ev, i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "\"{s}\"", .{ev});
            }
            try out.append(allocator, ']');
        }
        try out.appendSlice(allocator, "}}");
    }
    try out.append(allocator, ']');
}

fn appendOp(allocator: std.mem.Allocator, out: *std.ArrayList(u8), route: routes.Route) !void {
    const sum = try format.jsonEscape(allocator, route.description);
    defer allocator.free(sum);

    try out.print(allocator, "\"{s}\":{{\"operationId\":\"", .{route.method.openapiName()});
    try appendOperationId(allocator, out, route);
    try out.print(allocator, "\",\"tags\":[\"{s}\"],\"summary\":{s}", .{ route.tag, sum });
    if (route.method == .ws) try out.appendSlice(allocator, ",\"x-websocket\":true");
    try appendParameters(allocator, out, route);

    if (route.request_content_type) |req_ct| {
        try out.print(allocator, ",\"requestBody\":{{\"required\":{},\"content\":{{", .{route.request_required});
        try appendMediaType(allocator, out, req_ct);
        try out.appendSlice(allocator, "}}");
    }

    if (route.method == .ws) {
        try out.appendSlice(allocator, ",\"responses\":{\"101\":{\"description\":\"Switching Protocols (WebSocket JSON frames)\",\"content\":{\"application/json\":{\"schema\":{\"type\":\"object\"}}}}");
    } else {
        try out.appendSlice(allocator, ",\"responses\":{\"200\":{\"description\":\"Success\"");
        if (route.method != .head) {
            try out.appendSlice(allocator, ",\"content\":{");
            try appendMediaType(allocator, out, route.response_content_type);
            if (route.alt_response_content_type) |alt_ct| {
                try out.append(allocator, ',');
                try appendMediaType(allocator, out, alt_ct);
            }
            if (route.streams_sse) {
                try out.appendSlice(allocator, ",\"text/event-stream\":{\"schema\":{\"type\":\"string\"}}");
            }
            try out.append(allocator, '}');
        }
        try out.append(allocator, '}');
    }

    try out.appendSlice(allocator, ",\"400\":{\"description\":\"Invalid request\",\"content\":{\"application/json\":{\"schema\":{\"type\":\"object\"}}}},\"401\":{\"description\":\"Unauthorized\"},\"403\":{\"description\":\"Forbidden\"}");
    if (route.hasIdParam()) {
        try out.appendSlice(allocator, ",\"404\":{\"description\":\"Not found\",\"content\":{\"application/json\":{\"schema\":{\"type\":\"object\"}}}}");
    }
    if (std.mem.eql(u8, route.path, "/health")) {
        try out.appendSlice(allocator, ",\"503\":{\"description\":\"Warming up or GPU context lost\",\"content\":{\"application/json\":{\"schema\":{\"type\":\"object\"}}}}");
    }
    try out.appendSlice(allocator, "}}");
}

/// Render the OpenAPI 3.1.0 specification JSON directly from `routes.ROUTES`.
pub fn renderJson(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    const ver = try format.jsonEscape(allocator, build_options.version);
    defer allocator.free(ver);
    try out.print(
        allocator,
        "{{\"openapi\":\"3.1.0\",\"info\":{{\"title\":\"mlx-serve API\",\"version\":{s},\"description\":\"OpenAI, Anthropic, and Ollama compatible local inference API plus native media generation endpoints.\"}},\"servers\":[{{\"url\":\"/\"}}],\"paths\":{{",
        .{ver},
    );

    for (routes.ALL_PATHS, 0..) |path, pi| {
        if (pi > 0) try out.append(allocator, ',');
        const escaped_path = try format.jsonEscape(allocator, path);
        defer allocator.free(escaped_path);
        try out.print(allocator, "{s}:{{", .{escaped_path});
        var first_op = true;
        for (routes.ROUTES) |route| {
            if (!std.mem.eql(u8, route.path, path)) continue;
            if (!first_op) try out.append(allocator, ',');
            first_op = false;
            try appendOp(allocator, &out, route);
        }
        try out.append(allocator, '}');
    }

    try out.appendSlice(allocator, "}}");
    return out.toOwnedSlice(allocator);
}

// ── tests ──

test "openapi: renderJson emits valid OpenAPI 3.1.0 covering every route with unique operationIds" {
    const a = std.testing.allocator;
    const body = try renderJson(a);
    defer a.free(body);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("3.1.0", root.get("openapi").?.string);
    const paths = root.get("paths").?.object;
    try std.testing.expectEqual(routes.ALL_PATHS.len, paths.count());

    var op_ids = std.StringHashMap(void).init(a);
    defer op_ids.deinit();
    for (routes.ROUTES) |r| {
        const path_item = paths.get(r.path) orelse return error.MissingPath;
        const op = path_item.object.get(r.method.openapiName()) orelse return error.MissingOperation;
        try std.testing.expectEqualStrings(r.description, op.object.get("summary").?.string);
        const op_id = op.object.get("operationId").?.string;
        try std.testing.expect(op_id.len > 0);
        const gop = try op_ids.getOrPut(op_id);
        try std.testing.expect(!gop.found_existing);
    }
}
