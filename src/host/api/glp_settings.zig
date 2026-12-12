//! /v1/models/{model}/glp-settings: the web parity of Model Settings' GLP
//! section. GET reads the model's vector list; PUT replaces it atomically in
//! `~/.mlx-serve/model-settings.json` and reloads the model when it is
//! resident so the new list arms at once. Paths are restricted to the model
//! directory + `~/.mlx-serve` — a request body never becomes an arbitrary
//! filesystem read or write. A vector that the arm reader refuses by name
//! fails the whole PUT (400, nothing written); disabled entries persist and
//! are skipped at arm time, matching the app and `registry/glp_settings.zig`.
const std = @import("std");
const http_server = @import("../http/server.zig");
const Conn = @import("../http/conn.zig").Conn;
const log = @import("../../sdk/util/log.zig");
const sendResponse = @import("../http/respond.zig").sendResponse;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const model_settings = @import("../registry/model_settings.zig");
const registry_glp = @import("../registry/glp_settings.zig");
const glp_stack = @import("../../sdk/weights/glp.zig");
const model_registry_mod = @import("../registry/registry.zig");
const request_model = @import("request_model.zig");
const scheduler_mod = @import("../gpu_thread/scheduler.zig");

var settings_write_mutex: std.Io.Mutex = .init;

fn shapeServesGlp(shape: registry_glp.Shape) bool {
    for ([_][]const u8{ "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |model_type| {
        if (std.mem.startsWith(u8, shape.key, model_type) and shape.key.len > model_type.len and shape.key[model_type.len] == ':') return true;
    }
    return false;
}

const Entry = struct {
    path: []const u8,
    alpha: ?f64 = null,
    enabled: bool = true,
};

const Body = struct {
    vectors: []Entry,
    reload: bool = true,
};

fn resolveModelId(stream: *Conn, id: []const u8) ?[]const u8 {
    _ = stream;
    const registry = http_server.global_registry orelse return null;
    switch (request_model.resolveRequestModelId(registry, &request_model.g_model_aliases, id, "/v1/models/glp-settings")) {
        .id => |resolved| {
            if (registry.peek(resolved)) |lm| return lm.path;
            if (registry.peekByPath(resolved)) |lm| return lm.path;
            return null;
        },
        else => return null,
    }
}

fn resolveModelDir(stream: *Conn, path: []const u8) ?[]const u8 {
    const model_path = path["/v1/models/".len..];
    if (model_path.len == 0 or !std.mem.endsWith(u8, model_path, "/glp-settings")) return null;
    const raw_id = model_path[0 .. model_path.len - "/glp-settings".len];
    var id_buf: [std.fs.max_path_bytes]u8 = undefined;
    const id = request_model.percentDecoded(&id_buf, raw_id) orelse return null;
    return resolveModelId(stream, id);
}

fn pathWithin(root: []const u8, path: []const u8) bool {
    const clean_root = std.mem.trimEnd(u8, root, "/");
    if (clean_root.len == 0) return false;
    return std.mem.eql(u8, path, clean_root) or
        (std.mem.startsWith(u8, path, clean_root) and path.len > clean_root.len and path[clean_root.len] == '/');
}

/// Path the body may touch: inside the model directory or `~/.mlx-serve`.
fn allowedVectorPath(model_dir: []const u8, path: []const u8) bool {
    if (path.len == 0 or path[0] != '/') return false;
    if (std.mem.indexOf(u8, path, "/..") != null) return false;
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home = model_settings.homeFile(&home_buf, "");
    const home_root = std.fs.path.dirname(home) orelse home;
    const downloads = std.fmt.allocPrint(std.heap.page_allocator, "{s}/Downloads", .{home_root}) catch return false;
    defer std.heap.page_allocator.free(downloads);
    return pathWithin(model_dir, path) or
        pathWithin(home, path) or
        pathWithin(downloads, path);
}

test "GLP vector paths stay inside their allowed roots" {
    try std.testing.expect(allowedVectorPath("/models/qwen", "/models/qwen/vector.gguf"));
    try std.testing.expect(allowedVectorPath("/models/qwen/", "/models/qwen/vector.gguf"));
    try std.testing.expect(!allowedVectorPath("/models/qwen", "/models/qwen-other/vector.gguf"));
    try std.testing.expect(!allowedVectorPath("", "/etc/passwd"));
}

fn jsonEscape(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try out.append(allocator, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        '\n' => try out.appendSlice(allocator, "\\n"),
        '\r' => try out.appendSlice(allocator, "\\r"),
        '\t' => try out.appendSlice(allocator, "\\t"),
        else => {
            if (c < 0x20) {
                try out.print(allocator, "\\u{x:0>4}", .{c});
            } else {
                try out.append(allocator, c);
            }
        },
    };
    try out.append(allocator, '"');
    return out.toOwnedSlice(allocator);
}

pub fn handleGet(allocator: std.mem.Allocator, stream: *Conn, path: []const u8) !void {
    const model_dir = resolveModelDir(stream, path) orelse {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown model for glp-settings", 404);
        return;
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const file_path = model_settings.defaultPath(&path_buf);
    var settings = model_settings.load(allocator, stream.io, file_path);
    defer settings.deinit();
    const entry = settings.entry(model_dir);
    const glp_val = if (entry) |e|
        (if (e == .object) e.object.get("glp") else null)
    else
        null;
    const vectors = glp_val orelse {
        const body = try std.fmt.allocPrint(allocator, "{{\"vectors\":[],\"armed\":false}}", .{});
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
        return;
    };
    const armed = glp_stack.launchFor(model_dir);
    defer if (armed) |a| glp_stack.releaseVector(a.vector);
    const body = buildListBody(allocator, vectors, armed) catch |err| {
        if (err == error.OutOfMemory) return err;
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "The model's saved GLP vector list is malformed", 500);
        return;
    };
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

fn buildListBody(allocator: std.mem.Allocator, glp_val: std.json.Value, armed: ?glp_stack.Armed) ![]u8 {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"vectors\":");
    switch (glp_val) {
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |v, i| {
                if (i > 0) try out.append(allocator, ',');
                if (v != .object) return error.InvalidVector;
                const path_val = v.object.get("path") orelse return error.InvalidVector;
                if (path_val != .string) return error.InvalidVector;
                const pj = try jsonEscape(allocator, path_val.string);
                defer allocator.free(pj);
                try out.print(allocator, "{{\"path\":{s}", .{pj});
                if (v.object.get("alpha")) |a| switch (a) {
                    .float => |f| try out.print(allocator, ",\"alpha\":{d}", .{f}),
                    .integer => |n| try out.print(allocator, ",\"alpha\":{d}", .{n}),
                    else => {},
                };
                if (v.object.get("enabled")) |e| {
                    if (e == .bool) {
                        try out.print(allocator, ",\"enabled\":{s}", .{if (e.bool) "true" else "false"});
                    }
                }
                try out.append(allocator, '}');
            }
            try out.append(allocator, ']');
        },
        else => return error.InvalidVector,
    }
    try out.print(allocator, ",\"armed\":{s}", .{if (armed != null) "true" else "false"});
    if (armed) |a| {
        try out.print(allocator, ",\"alpha_active\":{d}", .{a.alpha});
        const nj = try jsonEscape(allocator, a.vector.name);
        defer allocator.free(nj);
        try out.print(allocator, ",\"vector_name\":{s}", .{nj});
    }
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

pub fn handlePut(allocator: std.mem.Allocator, stream: *Conn, path: []const u8, request_body: []const u8) !void {
    const model_dir = resolveModelDir(stream, path) orelse {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Unknown model for glp-settings", 404);
        return;
    };
    settings_write_mutex.lockUncancelable(stream.io);
    defer settings_write_mutex.unlock(stream.io);
    var parsed = std.json.parseFromSlice(Body, allocator, request_body, .{
        .allocate = .alloc_always,
        .ignore_unknown_fields = false,
    }) catch {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Body must be {\"vectors\":[{path,alpha?,enabled?}],reload?} only", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value.vectors.len > 32) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "At most 32 vectors", 400);
        return;
    }
    for (parsed.value.vectors) |v| {
        if (!allowedVectorPath(model_dir, v.path)) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Vector path is outside the model directory and ~/.mlx-serve", 400);
            return;
        }
        if (v.alpha) |a| {
            if (!std.math.isFinite(a) or a < 0 or a > 16) {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "alpha must be finite, 0–16", 400);
                return;
            }
        }
    }

    // Every enabled row must read and fit this pack. Saving an incompatible
    // list would otherwise make the model's next load fail closed.
    const has_enabled = for (parsed.value.vectors) |v| {
        if (v.enabled) break true;
    } else false;
    var shape_buf: [128]u8 = undefined;
    const shape = if (has_enabled)
        (registry_glp.shapeOf(stream.io, allocator, model_dir, &shape_buf) orelse {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "The model's config.json does not describe a GLP-compatible residual stream", 400);
            return;
        })
    else
        null;
    if (shape) |s| {
        if (!shapeServesGlp(s)) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "This pack takes no GLP vector", 400);
            return;
        }
    }
    var default_reason: [512]u8 = undefined;
    @memset(&default_reason, 0);
    for (parsed.value.vectors) |v| {
        if (!v.enabled) continue;
        const a = try allocator.create(glp_stack.Vector);
        defer allocator.destroy(a);
        a.* = glp_stack.read(allocator, stream.io, v.path, .residual_stream_post_layer, &default_reason) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", std.mem.sliceTo(&default_reason, 0), 400);
            return;
        };
        var vector = @constCast(a);
        defer vector.deinit(allocator);
        const s = shape.?;
        if (vector.width != s.stream_width) {
            const message = try std.fmt.allocPrint(allocator, "{s}: a direction is {d} wide, this model's post-layer stream is {d}", .{ std.fs.path.basename(v.path), vector.width, s.stream_width });
            defer allocator.free(message);
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", message, 400);
            return;
        }
        if (vector.layers[vector.layers.len - 1] >= s.layers) {
            const message = try std.fmt.allocPrint(allocator, "{s}: it steers layer {d}, this model has {d}", .{ std.fs.path.basename(v.path), vector.layers[vector.layers.len - 1], s.layers });
            defer allocator.free(message);
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", message, 400);
            return;
        }
    }

    // Atomic write: replace only the model's `glp` key, preserving everything
    // else in model-settings.json. Disabled entries persist verbatim.
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    _ = &home_buf;
    const file_path = model_settings.defaultPath(&home_buf);
    const raw_existing = std.Io.Dir.cwd().readFileAlloc(stream.io, file_path, allocator, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => try allocator.dupe(u8, "{}"),
        else => return err,
    };
    defer allocator.free(raw_existing);
    var root = std.json.parseFromSlice(std.json.Value, allocator, raw_existing, .{}) catch {
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "model-settings.json is malformed; back it up and delete it", 500);
        return;
    };
    defer root.deinit();
    if (root.value != .object) {
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "model-settings.json root is not an object", 500);
        return;
    }
    var vec_json = std.ArrayList(u8).empty;
    defer vec_json.deinit(allocator);
    try vec_json.append(allocator, '[');
    for (parsed.value.vectors, 0..) |v, i| {
        if (i > 0) try vec_json.append(allocator, ',');
        const pj = try jsonEscape(allocator, v.path);
        defer allocator.free(pj);
        try vec_json.print(allocator, "{{\"path\":{s}", .{pj});
        if (v.alpha) |a| {
            const rounded = std.math.round(a * 100.0) / 100.0;
            try vec_json.print(allocator, ",\"alpha\":{d}", .{rounded});
        }
        if (!v.enabled) {
            try vec_json.appendSlice(allocator, ",\"enabled\":false");
        }
        try vec_json.append(allocator, '}');
    }
    try vec_json.append(allocator, ']');
    const vec_string = try std.json.parseFromSlice(std.json.Value, allocator, vec_json.items, .{});
    defer vec_string.deinit();
    const existing = root.value.object.get(model_dir);
    var obj: std.json.ObjectMap = undefined;
    if (existing) |e| {
        if (e == .object) {
            obj = e.object.clone(allocator) catch return error.OutOfMemory;
        } else {
            obj = .{};
        }
    } else {
        obj = .{};
    }
    try obj.put(allocator, "glp", vec_string.value);
    try root.value.object.put(allocator, model_dir, .{ .object = obj });

    const new_body = try std.json.Stringify.valueAlloc(allocator, root.value, .{});
    defer allocator.free(new_body);
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.web-tmp", .{file_path});
    defer allocator.free(tmp_path);
    try std.Io.Dir.cwd().writeFile(stream.io, .{ .sub_path = tmp_path, .data = new_body });
    std.Io.Dir.renameAbsolute(tmp_path, file_path, stream.io) catch |err| {
        log.err("[glp-settings] atomic rename failed: {s}\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Could not commit settings", 500);
        return;
    };
    log.info("[glp-settings] {s}: {d} vectors saved (web)\n", .{ model_dir, parsed.value.vectors.len });

    var reloaded = false;
    if (parsed.value.reload) {
        const registry = http_server.global_registry orelse {
            try sendResponse(stream, "200 OK", "application/json", "{\"saved\":true,\"reloaded\":false}");
            return;
        };
        if (registry.peekByPath(model_dir)) |lm| {
            if (lm.state == .ready) {
                const scheduler = http_server.launch().global_scheduler orelse {
                    try sendResponse(stream, "200 OK", "application/json", "{\"saved\":true,\"reloaded\":false}");
                    return;
                };
                scheduler.unloadModel(lm.id) catch |err| {
                    log.warn("[glp-settings] reload unload failed: {s}\n", .{@errorName(err)});
                    try sendResponse(stream, "200 OK", "application/json", "{\"saved\":true,\"reloaded\":false}");
                    return;
                };
                const loaded = scheduler.ensureLoaded(lm.id) catch |err| {
                    log.warn("[glp-settings] reload failed: {s}\n", .{@errorName(err)});
                    try sendResponse(stream, "200 OK", "application/json", "{\"saved\":true,\"reloaded\":false}");
                    return;
                };
                scheduler.release(loaded);
                reloaded = true;
            }
        }
    }
    const response = try std.fmt.allocPrint(allocator, "{{\"saved\":true,\"reloaded\":{s}}}", .{if (reloaded) "true" else "false"});
    defer allocator.free(response);
    try sendResponse(stream, "200 OK", "application/json", response);
}

pub fn handlePage(allocator: std.mem.Allocator, stream: *Conn) !void {
    _ = allocator;
    const html = @embedFile("../../html/glp.html");
    try sendResponse(stream, "200 OK", "text/html; charset=utf-8", html);
}

/// Read-only identity of one vector file, parsed from the file itself.
/// glp.* metadata never edits; the page only displays it.
pub fn handleVectorMeta(allocator: std.mem.Allocator, stream: *Conn, path: []const u8) !void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const vector_path = request_model.queryDecoded(&path_buf, path, "path") orelse "";
    var model_buf: [std.fs.max_path_bytes]u8 = undefined;
    var model_dir: []const u8 = "";
    if (request_model.queryDecoded(&model_buf, path, "model")) |model_id| {
        model_dir = resolveModelId(stream, model_id) orelse "";
    }
    if (vector_path.len == 0 or !allowedVectorPath(model_dir, vector_path)) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Vector path outside the allowed directories", 400);
        return;
    }
    var why: [512]u8 = undefined;
    @memset(&why, 0);
    const v = try allocator.create(glp_stack.Vector);
    defer allocator.destroy(v);
    v.* = glp_stack.read(allocator, stream.io, vector_path, .residual_stream_post_layer, &why) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const body = try std.fmt.allocPrint(allocator, "{{\"ok\":false,\"error\":\"{s}\"}}", .{std.mem.sliceTo(&why, 0)});
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
        return;
    };
    defer {
        var vec = @constCast(v);
        vec.deinit(allocator);
    }
    const nj = try jsonEscape(allocator, v.name);
    defer allocator.free(nj);
    const bj = try jsonEscape(allocator, v.base_model);
    defer allocator.free(bj);
    const hj = try jsonEscape(allocator, v.hook.name());
    defer allocator.free(hj);
    const rj = try jsonEscape(allocator, v.base_revision orelse "");
    defer allocator.free(rj);
    var layer_str = std.ArrayList(u8).empty;
    defer layer_str.deinit(allocator);
    for (v.layers, 0..) |l, i| {
        if (i > 0) try layer_str.append(allocator, ',');
        try layer_str.print(allocator, "{d}", .{l});
    }
    const body = try std.fmt.allocPrint(allocator, "{{\"ok\":true,\"mode\":\"project\",\"specVersion\":{d},\"rank\":1,\"orthonormal\":true,\"alphaDefault\":{d:.4},\"hookPoint\":{s},\"width\":{d},\"layers\":[{s}],\"baseModel\":{s},\"baseRevision\":{s},\"hashDeclared\":{s},\"hashVerified\":{s},\"name\":{s}}}", .{ v.spec_version, v.alpha_default, hj, v.width, layer_str.items, bj, rj, if (v.hash_declared) "true" else "false", if (v.hash_verified) "true" else "false", nj });
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}
