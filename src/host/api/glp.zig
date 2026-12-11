//! `/v1/glp`, `/props`' `glp`, and a request's `"glp"` field. A model's vectors are its own (`registry/glp_settings.zig`):
//! the first of its list is its default, which arms every load of it and steers a request that sends no field; the
//! others are there for a request to name. A request says which vector steers it and at what alpha, or `false` for
//! the model without one.

const std = @import("std");
const glp = @import("../../sdk/weights/glp.zig");
const log = @import("../../sdk/util/log.zig");
const auth = @import("../http/auth.zig");
const format = @import("format.zig");
const Conn = @import("../http/conn.zig").Conn;
const respond = @import("../http/respond.zig");
const errors = @import("../http/errors.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const gen_mod = @import("../media_jobs/gen.zig");
const glp_settings = @import("../registry/glp_settings.zig");
const http_server = @import("../http/server.zig");
const model_mod = @import("../../sdk/config/model.zig");
const model_registry_mod = @import("../registry/registry.zig");
const request_model = @import("request_model.zig");
const Scheduler = @import("../gpu_thread/scheduler.zig").Scheduler;

/// A refusal: the HTTP status line and its message (it may sit in the conn's buffer, live until sent).
pub const Refusal = struct { status: []const u8, code: u16, msg: []const u8 };

pub const Outcome = union(enum) {
    /// The model as it was loaded.
    default,
    steer: glp.Steer,
    refused: Refusal,
};

/// What a request's `glp` field may name: whether the model's plugin steers at all, the vector its launch armed, and
/// the stream a direction must be as wide as (`hc_count` streams of `hidden_size`), over how many layers.
pub const Served = struct { serves: bool, launch_id: ?u64, stream_width: usize, layers: u32 };

const must_be = "glp must be false or an object {\"id\": string, \"alpha\": number}";

fn bad(msg: []const u8) Outcome {
    return .{ .refused = .{ .status = "400 Bad Request", .code = 400, .msg = msg } };
}

/// Resolves a body's `glp` field. Checked in order: shape, id, model, alpha. `msg_buf` holds a refusal message that
/// names the field; it outlives the outcome.
pub fn resolve(field: ?std.json.Value, served: Served, msg_buf: []u8) Outcome {
    const v = field orelse return .default;
    if (v == .null) return .default;
    if (v == .bool) {
        if (!v.bool) return .{ .steer = .{ .off = true } };
        return bad(must_be);
    }
    if (v != .object) return bad(must_be);
    var it = v.object.iterator();
    while (it.next()) |kv| if (!std.mem.eql(u8, kv.key_ptr.*, "id") and !std.mem.eql(u8, kv.key_ptr.*, "alpha"))
        return bad(std.fmt.bufPrint(msg_buf, "unknown field 'glp.{s}'", .{kv.key_ptr.*[0..@min(kv.key_ptr.len, 64)]}) catch "unknown field in glp");
    // An omitted id is the launch's vector, which the launch armed for this model alone.
    const id: u64 = if (v.object.get("id")) |iv| switch (iv) {
        .string => |s| glp.parseId(s) orelse return bad("glp.id must be the 16 hex digits GET /v1/glp lists"),
        else => return bad("glp.id must be a string"),
    } else served.launch_id orelse return bad("glp.id is required: no GLP vector is armed for this model (name one from GET /v1/glp)");
    const info = glp.find(id) orelse return bad("unknown GLP vector");
    if (info.width != served.stream_width)
        return bad(std.fmt.bufPrint(msg_buf, "GLP vector '{s}' is for another model: a direction is {d} wide, this model's post-layer stream is {d}", .{ info.name[0..@min(info.name.len, 64)], info.width, served.stream_width }) catch "the GLP vector is for another model");
    if (info.last_layer >= served.layers)
        return bad(std.fmt.bufPrint(msg_buf, "GLP vector '{s}' is for another model: it steers layer {d}, this model has {d}", .{ info.name[0..@min(info.name.len, 64)], info.last_layer, served.layers }) catch "the GLP vector is for another model");
    if (!served.serves) return bad("this model takes no GLP vector");
    const alpha: f32 = if (v.object.get("alpha")) |av| switch (av) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => return bad("glp.alpha must be a number"),
    } else info.alpha_default;
    if (!std.math.isFinite(alpha)) return bad("glp.alpha must be a finite number");
    return .{ .steer = .{ .vector = id, .alpha = alpha } };
}

/// The `X-Glp` response header line (CRLF-terminated): what steered the request; empty when it asked for nothing.
pub fn headerLine(buf: []u8, steer: glp.Steer) []const u8 {
    if (steer.isDefault()) return "";
    if (steer.off) {
        const line = "X-Glp: off\r\n";
        if (buf.len < line.len) return "";
        @memcpy(buf[0..line.len], line);
        return buf[0..line.len];
    }
    var id_buf: [16]u8 = undefined;
    return std.fmt.bufPrint(buf, "X-Glp: vector={s}; alpha={d:.4}\r\n", .{ glp.idText(&id_buf, steer.vector), steer.alpha }) catch "";
}

/// What a save did about a default that changed: nothing (the model reads its list at its next load), or a resident
/// model reloading for it (`reloadingFor`).
pub const Reload = enum { none, reloading };

/// A model's GLP vectors, as `GET /v1/glp` and `POST /v1/glp` state them.
pub const View = struct {
    model: []const u8,
    /// `<model_type>:<stream width>x<layers>`; empty for a pack without a readable shape.
    key: []const u8 = "",
    /// False where no vector can apply: a media pack, a GGUF on the engine beside MLX, a loaded plugin without
    /// `caps.glp`.
    takes_vectors: bool = true,
    /// Resident: a request is answered without a load.
    loaded: bool = false,
    /// A load is under way; the next request waits for it.
    loading: bool = false,
    /// What steers the model's requests that send no field, now; null when nothing does.
    armed: ?glp.Armed = null,
    /// The launch armed it (`--glp`): its list cannot change that default.
    launch_armed: bool = false,
    rows: []glp_settings.Row = &.{},
    reload: Reload = .none,
};

/// What these handlers need of a registry entry.
pub const Model = struct {
    id: []const u8,
    path: []const u8,
    /// The `model_type` peeked at discovery.
    arch_hint: []const u8,
    config: ?*const model_mod.ModelConfig,
    /// Resident, or with a load under way: a default that changed sends such a model through a reload.
    ready: bool = false,
    loading: bool = false,

    fn resident(self: Model) bool {
        return self.ready or self.loading;
    }
};

pub fn ofEntry(e: *LoadedModel) Model {
    return .{ .id = e.id, .path = e.path, .arch_hint = e.arch_hint, .config = e.config, .ready = e.state == .ready, .loading = e.state == .loading };
}

/// False where no vector can apply: a media pack, a GGUF on the engine beside MLX, a loaded plugin without `caps.glp`.
fn takesVectors(m: Model) bool {
    if (m.config) |c| return if (c.plugin) |pb| pb.parsed.caps.glp else false;
    if (gen_mod.modalityFromType(m.arch_hint) != null) return false;
    return !std.mem.endsWith(u8, m.path, ".gguf");
}

fn refusalFor(m: Model) []const u8 {
    if (gen_mod.modalityFromType(m.arch_hint) != null) return "a media pack takes no GLP vector";
    if (std.mem.endsWith(u8, m.path, ".gguf")) return "the embedded llama.cpp engine (GGUF) applies no GLP vector; serve the pack on MLX to steer it";
    return "this model takes no GLP vector";
}

/// The model's view: its list, each entry resolved, and what arms it now.
pub fn viewOf(allocator: std.mem.Allocator, io: std.Io, m: Model, store: *glp_settings.Store) !View {
    var key_buf: [128]u8 = undefined;
    const shape = glp_settings.shapeOf(io, allocator, m.path, &key_buf);
    var v: View = .{
        .model = try allocator.dupe(u8, m.id),
        .key = try allocator.dupe(u8, if (shape) |s| s.key else ""),
        .takes_vectors = takesVectors(m),
        .loaded = m.ready,
        .loading = m.loading,
        .armed = glp.launchFor(m.path),
        .launch_armed = glp.armedOrigin(m.path) == .launch,
        .reload = if (store.isReloading(m.path)) .reloading else .none,
    };
    v.rows = try store.rows(allocator, io, v.key);
    // A model that is not resident takes its list's first vector at its next load: from now on that is its default.
    if (v.armed == null and !m.ready) {
        for (v.rows) |r| if (r.info) |info| {
            v.armed = .{ .vector = glp.vectorOf(info.id) orelse break, .alpha = r.alpha };
            break;
        };
    }
    // The armed vector is the default its row shows, and a launch's vector the list does not name still leads it.
    if (v.armed) |armed| {
        const id = glp.idOf(armed.vector);
        for (v.rows) |*r| r.default = r.info != null and r.info.?.id == id;
        var named = false;
        for (v.rows) |r| named = named or r.default;
        if (!named and v.launch_armed) if (glp.find(id)) |info| {
            const rows = try allocator.alloc(glp_settings.Row, v.rows.len + 1);
            rows[0] = .{ .path = try allocator.dupe(u8, info.path), .alpha = armed.alpha, .info = info, .problem = "", .default = true };
            @memcpy(rows[1..], v.rows);
            v.rows = rows;
        };
    }
    return v;
}

fn defaultJson(allocator: std.mem.Allocator, w: *std.ArrayList(u8), armed: ?glp.Armed) !void {
    const a = armed orelse return w.appendSlice(allocator, "\"default\":null");
    const v = a.vector;
    const name = try format.jsonEscape(allocator, v.name);
    defer allocator.free(name);
    var id_buf: [16]u8 = undefined;
    try w.print(allocator, "\"default\":{{\"id\":\"{s}\",\"name\":{s},\"layers\":{d},\"first_layer\":{d},\"last_layer\":{d},\"alpha\":{d:.4},\"hook\":\"{s}\"}}", .{
        glp.idText(&id_buf, glp.idOf(v)), name, v.layers.len, v.layers[0], v.layers[v.layers.len - 1], a.alpha, v.hook.name(),
    });
}

fn rowJson(allocator: std.mem.Allocator, w: *std.ArrayList(u8), r: glp_settings.Row) !void {
    const path = try format.jsonEscape(allocator, r.path);
    defer allocator.free(path);
    var id_buf: [16]u8 = undefined;
    const id = if (r.info) |info| glp.idText(&id_buf, info.id) else "";
    try w.print(allocator, "{{\"id\":{s}{s}{s},\"path\":{s},\"name\":", .{ if (r.info == null) "null" else "\"", id, if (r.info == null) "" else "\"" , path });
    if (r.info) |info| {
        const name = try format.jsonEscape(allocator, info.name);
        defer allocator.free(name);
        try w.print(allocator, "{s},\"layers\":{d},\"first_layer\":{d},\"last_layer\":{d},\"width\":{d}", .{ name, info.layers, info.first_layer, info.last_layer, info.width });
    } else {
        try w.appendSlice(allocator, "\"\",\"layers\":0,\"first_layer\":0,\"last_layer\":0,\"width\":0");
    }
    try w.print(allocator, ",\"alpha\":{d:.4},\"default\":{},\"problem\":", .{ r.alpha, r.default });
    if (r.problem.len == 0) {
        try w.appendSlice(allocator, "null}");
    } else {
        const problem = try format.jsonEscape(allocator, r.problem);
        defer allocator.free(problem);
        try w.print(allocator, "{s}}}", .{problem});
    }
}

/// `GET /v1/glp`'s and `POST /v1/glp`'s body.
pub fn viewJson(allocator: std.mem.Allocator, v: View) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const w = &out;
    const model = try format.jsonEscape(allocator, v.model);
    defer allocator.free(model);
    const key = try format.jsonEscape(allocator, v.key);
    defer allocator.free(key);
    try w.print(allocator, "{{\"model\":{s},\"key\":{s},\"takes_vectors\":{},\"loaded\":{},\"loading\":{},", .{ model, key, v.takes_vectors, v.loaded, v.loading });
    try defaultJson(allocator, w, v.armed);
    try w.appendSlice(allocator, ",\"vectors\":[");
    for (v.rows, 0..) |r, i| {
        if (i > 0) try w.append(allocator, ',');
        try rowJson(allocator, w, r);
    }
    try w.print(allocator, "],\"reload\":\"{s}\"}}", .{@tagName(v.reload)});
    return out.toOwnedSlice(allocator);
}

/// The loaded model's part of `/props`, `,"glp":{...}`; empty when nothing arms it and its list is empty.
pub fn propsFragment(allocator: std.mem.Allocator, io: std.Io, m: Model, store: *glp_settings.Store) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const v = try viewOf(arena.allocator(), io, m, store);
    if (v.armed == null and v.rows.len == 0) return allocator.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const w = &out;
    try w.appendSlice(allocator, ",\"glp\":{");
    try defaultJson(allocator, w, v.armed);
    try w.appendSlice(allocator, ",\"vectors\":[");
    for (v.rows, 0..) |r, i| {
        if (i > 0) try w.append(allocator, ',');
        try rowJson(allocator, w, r);
    }
    try w.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

/// Resolves a parsed body's `glp` field for `conn`'s request on `lm`: what it asks steers the request (and its
/// response says so); a refusal is returned for the caller to send.
pub fn forRequest(conn: *Conn, root: std.json.ObjectMap, lm: *LoadedModel) ?Refusal {
    const field = root.get("glp") orelse return null;
    const config = lm.config orelse return bad("this model takes no GLP vector").refused;
    const served: Served = .{
        .serves = if (config.plugin) |pb| pb.parsed.caps.glp else false,
        .launch_id = if (glp.launchFor(lm.path)) |a| glp.idOf(a.vector) else null,
        .stream_width = @as(usize, @intCast(if (config.hc_count > 0) config.hc_count else 1)) * @as(usize, @intCast(config.hidden_size)),
        .layers = config.num_hidden_layers,
    };
    const steer = switch (resolve(field, served, &conn.glp_msg)) {
        .refused => |r| return r,
        .default => return null,
        .steer => |s| s,
    };
    conn.glp = steer;
    conn.glp_header_len = headerLine(&conn.glp_header, steer).len;
    if (steer.off) {
        log.info("[glp] request: off (the model without its vector)\n", .{});
    } else log.info("[glp] request: {s} at alpha {d:.4}\n", .{ glp.find(steer.vector).?.name, steer.alpha });
    return null;
}

/// `GET /v1/glp[?model=<id>]`: a model's vectors; the default model's when none is named.
pub fn handleGet(allocator: std.mem.Allocator, stream: *Conn, raw_path: []const u8) !void {
    const registry = http_server.global_registry orelse {
        return errors.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "no model registry", 503);
    };
    var model_buf: [std.fs.max_path_bytes]u8 = undefined;
    const requested = request_model.queryModel(&model_buf, raw_path) orelse "";
    const entry = switch (request_model.resolveRequestModelId(registry, &request_model.g_model_aliases, requested, "/v1/glp")) {
        .id => |id| registry.resolveEntry(id) catch {
            return errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "unknown model", 404);
        },
        .unknown_name, .unknown_path => return errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "unknown model", 404),
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const body = try viewJson(aa, try viewOf(aa, stream.io, ofEntry(entry), glp_settings.process()));
    try respond.sendResponse(stream, "200 OK", "application/json", body);
}

/// A list's default: its first entry that reads.
const Listed = struct { id: u64, alpha: f32 };

fn listDefault(rows: []const glp_settings.Row) ?Listed {
    for (rows) |r| if (r.info) |info| return .{ .id = info.id, .alpha = r.alpha };
    return null;
}

fn refuse(allocator: std.mem.Allocator, refusal: *?Refusal, msg: []const u8) error{ GlpRefused, OutOfMemory }!View {
    refusal.* = .{ .status = "400 Bad Request", .code = 400, .msg = try allocator.dupe(u8, msg) };
    return error.GlpRefused;
}

/// Replaces the model's list. Every vector is read now, so one that does not read, or is for another model, is
/// refused by name and nothing is saved. The view that comes back says whether a resident model reloads for a
/// default that changed (the caller starts that reload).
pub fn save(allocator: std.mem.Allocator, io: std.Io, m: Model, store: *glp_settings.Store, list: []const glp_settings.Entry, refusal: *?Refusal, why: []u8) !View {
    const before = try viewOf(allocator, io, m, store);
    if (!before.takes_vectors) return refuse(allocator, refusal, refusalFor(m));
    var shape_buf: [128]u8 = undefined;
    const shape = glp_settings.shapeOf(io, allocator, m.path, &shape_buf);
    for (list) |e| {
        if (e.path.len == 0) return refuse(allocator, refusal, "a vector's path must name a file");
        const loaded = glp.register(std.heap.c_allocator, io, e.path, e.alpha, why) catch |err| switch (err) {
            error.GlpRefused => return refuse(allocator, refusal, try allocator.dupe(u8, std.mem.sliceTo(why.ptr, 0))),
            else => return err,
        };
        if (shape) |s| {
            const info = glp.find(loaded.id).?;
            const short = info.name[0..@min(info.name.len, 64)];
            if (info.width != s.stream_width)
                return refuse(allocator, refusal, try std.fmt.allocPrint(allocator, "GLP vector '{s}' is for another model: a direction is {d} wide, this model's post-layer stream is {d}", .{ short, info.width, s.stream_width }));
            if (info.last_layer >= s.layers)
                return refuse(allocator, refusal, try std.fmt.allocPrint(allocator, "GLP vector '{s}' is for another model: it steers layer {d}, this model has {d}", .{ short, info.last_layer, s.layers }));
        }
    }
    try store.put(io, before.key, list);
    var after = try viewOf(allocator, io, m, store);
    // A reload an earlier save started is the store's to report; whether this one needs one is decided below.
    after.reload = .none;
    // A vector no entry of the list names any more leaves the set a request may name.
    for (before.rows) |old| {
        const o = old.info orelse continue;
        var kept = false;
        for (after.rows) |r| if (r.info) |i| {
            kept = kept or i.id == o.id;
        };
        if (!kept) glp.forget(o.id);
    }
    // The launch's default stands; a resident model reloads for a default that changed.
    if (!before.launch_armed) {
        const was: ?Listed = if (before.armed) |a| .{ .id = glp.idOf(a.vector), .alpha = a.alpha } else null;
        const now = listDefault(after.rows);
        const changed = (was == null) != (now == null) or (was != null and (now.?.id != was.?.id or now.?.alpha != was.?.alpha));
        if (changed and m.resident()) after.reload = .reloading;
    }
    return after;
}

/// Unloads a model no request holds, so its next load reads its list; false when one is mid-flight or nothing is resident.
fn unloadIdle(entry: *LoadedModel) bool {
    const scheduler = http_server.launch().global_scheduler orelse return false;
    scheduler.unloadModelIfIdle(entry.id, 0) catch return false;
    return entry.state == .unloaded;
}

/// A resident model takes a default that changed by loading again: a request in flight finishes on the old one, then
/// the model is unloaded and loaded, so the request after it never meets the old default.
fn reloadingFor(entry: *LoadedModel) void {
    const scheduler = http_server.launch().global_scheduler orelse return;
    const store = glp_settings.process();
    store.noteReload(entry.path, true);
    const thread = std.Thread.spawn(.{}, reloader, .{ scheduler, entry, store }) catch {
        store.noteReload(entry.path, false);
        return;
    };
    thread.detach();
}

fn reloader(scheduler: *Scheduler, entry: *LoadedModel, store: *glp_settings.Store) void {
    defer store.noteReload(entry.path, false);
    // Ten minutes for the request in flight; past that the old default stands until the model's next load.
    var waits: usize = 0;
    while (entry.state == .ready or entry.state == .loading or entry.state == .evicting) {
        scheduler.unloadModelIfIdle(entry.id, 0) catch return;
        if (entry.state != .ready) break;
        if (waits == 6000) return;
        waits += 1;
        std.Io.sleep(std.Io.Threaded.global_single_threaded.io(), .fromMilliseconds(100), .real) catch {};
    }
    _ = glp.setSettings(entry.path, null);
    const lm = scheduler.ensureLoaded(entry.id) catch return;
    scheduler.release(lm);
}

/// `POST /v1/glp` `{"model": "<id>", "vectors": [{"path", "alpha"?}, ...]}`: replaces the model's list, its first
/// entry its default. Loopback only: the vectors are files of this machine.
pub fn handlePut(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) !void {
    if (!auth.peerIsLoopback(stream)) {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "a GLP vector is a file of this server's disk: loopback only", 403);
        return;
    }
    const Body = struct { model: []const u8 = "", vectors: []const glp_settings.Entry = &.{} };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const parsed = std.json.parseFromSlice(Body, aa, body, .{ .allocate = .alloc_always, .ignore_unknown_fields = true }) catch {
        return errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "body must be {\"model\": string, \"vectors\": [{\"path\": string, \"alpha\"?: number}]}", 400);
    };
    if (parsed.value.model.len == 0) {
        return errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "the model id is required under \"model\"", 400);
    }
    const registry = http_server.global_registry orelse {
        return errors.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "no model registry", 503);
    };
    const entry = switch (request_model.resolveRequestModelId(registry, &request_model.g_model_aliases, parsed.value.model, "/v1/glp")) {
        .id => |id| registry.resolveEntry(id) catch {
            return errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "unknown model", 404);
        },
        .unknown_name, .unknown_path => return errors.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "unknown model", 404),
    };
    const m = ofEntry(entry);
    var refusal: ?Refusal = null;
    var view = save(aa, stream.io, m, glp_settings.process(), parsed.value.vectors, &refusal, try aa.alloc(u8, 512)) catch |err| switch (err) {
        error.GlpRefused => {
            const r = refusal.?;
            log.warn("POST /v1/glp -> {d} ({s})\n", .{ r.code, r.msg });
            return errors.sendErrorResponse(allocator, stream, r.status, "invalid_request_error", r.msg, r.code);
        },
        error.GlpLoadedSetFull => return errors.sendErrorResponse(allocator, stream, "409 Conflict", "conflict", "8 GLP vectors are loaded; remove one first", 409),
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            log.warn("POST /v1/glp -> 500 ({s})\n", .{@errorName(err)});
            return errors.sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "the model's GLP list could not be saved", 500);
        },
    };
    if (view.reload == .reloading) {
        // Unloaded now when nothing holds it; a request in flight keeps the old default until it ends.
        if (unloadIdle(entry)) _ = glp.setSettings(m.path, null);
        reloadingFor(entry);
        view = try viewOf(aa, stream.io, ofEntry(entry), glp_settings.process());
    }
    log.info("[glp] {s}: {d} vectors saved, reload {s}\n", .{ m.id, parsed.value.vectors.len, @tagName(view.reload) });
    try respond.sendResponse(stream, "200 OK", "application/json", try viewJson(aa, view));
}

// ── tests ──

const testing = std.testing;

const a_dirs = [_]f32{ 1, 0, 0, 0 };
const b_dirs = [_]f32{ 0, 1, 0, 0 };
const a_layers = [_]u32{1};
const b_layers = [_]u32{2};
const e_dirs = [_]f32{ 1, 0, 0, 0, 0 };
const d_layers = [_]u32{9};

/// Two loaded vectors: `a` the launch armed at 1.5, `b` read at runtime with its file's 2.0. The set keeps their
/// addresses, so the pair lives on the heap until `close`.
const Loaded = struct {
    a: glp.Vector = .{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = 4, .layers = &a_layers, .directions = &a_dirs, .alpha_default = 1, .name = "a", .base_model = "" },
    b: glp.Vector = .{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = 4, .layers = &b_layers, .directions = &b_dirs, .alpha_default = 2, .name = "b", .base_model = "org/base" },
    a_id: u64 = 0,
    b_id: u64 = 0,

    fn open() !*@This() {
        const s = try testing.allocator.create(@This());
        errdefer testing.allocator.destroy(s);
        s.* = .{};
        errdefer glp.registry_shared.get().* = .{};
        try glp.installLaunch(.{ .vector = &s.a, .alpha = 1.5 });
        s.b_id = (try glp.load(&s.b)).id;
        s.a_id = glp.idOf(&s.a);
        return s;
    }
    fn close(s: *@This()) void {
        glp.registry_shared.get().* = .{};
        testing.allocator.destroy(s);
    }
    fn served(self: *const @This()) Served {
        return .{ .serves = true, .launch_id = self.a_id, .stream_width = 4, .layers = 8 };
    }
};

fn tag(o: Outcome) std.meta.Tag(Outcome) {
    return std.meta.activeTag(o);
}

const Entry = struct { []const u8, std.json.Value };

fn obj(allocator: std.mem.Allocator, entries: []const Entry) !std.json.ObjectMap {
    var m: std.json.ObjectMap = .{};
    for (entries) |e| try m.put(allocator, e[0], e[1]);
    return m;
}

fn idOf(id: u64) [16]u8 {
    var buf: [16]u8 = undefined;
    _ = glp.idText(&buf, id);
    return buf;
}

test "glp request: nothing is the model's own state, false is stock, an object names a vector and its alpha" {
    var why: [256]u8 = undefined;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Loaded.open();
    defer l.close();
    const b_hex = idOf(l.b_id);
    const served = l.served();
    try testing.expect(tag(resolve(null, served, &why)) == .default);
    try testing.expect(tag(resolve(.null, served, &why)) == .default);
    const off = resolve(.{ .bool = false }, served, &why).steer;
    try testing.expect(off.off and off.key() != 0);
    // A request that names no id gets the launch's vector, at the alpha it names or the launch's.
    const implicit = resolve(.{ .object = try obj(a, &.{.{ "alpha", .{ .float = 0.5 } }}) }, served, &why).steer;
    try testing.expect(implicit.vector == l.a_id and implicit.alpha == 0.5 and !implicit.isDefault());
    const named = resolve(.{ .object = try obj(a, &.{ .{ "id", .{ .string = &b_hex } }, .{ "alpha", .{ .integer = 3 } } }) }, served, &why).steer;
    try testing.expect(named.vector == l.b_id and named.alpha == 3);
    const file_alpha = resolve(.{ .object = try obj(a, &.{.{ "id", .{ .string = &b_hex } }}) }, served, &why).steer;
    try testing.expect(file_alpha.alpha == 2);
    try testing.expect(tag(resolve(.{ .object = try obj(a, &.{.{ "alpha", .{ .float = 1 } }}) }, .{ .serves = true, .launch_id = null, .stream_width = 4, .layers = 8 }, &why)) == .refused);
}

test "glp request: each malformed or unusable field is refused by name, never steered another way" {
    var why: [256]u8 = undefined;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Loaded.open();
    defer l.close();
    const dead = "000000000000dead";
    const short = "123";
    const Case = struct { v: std.json.Value, says: []const u8 };
    const cases = [_]Case{
        .{ .v = .{ .bool = true }, .says = "glp must be false or an object" },
        .{ .v = .{ .integer = 1 }, .says = "glp must be false or an object" },
        .{ .v = .{ .string = "a" }, .says = "glp must be false or an object" },
        .{ .v = .{ .object = try obj(a, &.{.{ "strength", .{ .float = 1 } }}) }, .says = "unknown field 'glp.strength'" },
        .{ .v = .{ .object = try obj(a, &.{ .{ "id", .{ .integer = 7 } }, .{ "alpha", .{ .float = 1 } } }) }, .says = "glp.id must be a string" },
        .{ .v = .{ .object = try obj(a, &.{ .{ "id", .{ .string = short } }, .{ "alpha", .{ .float = 1 } } }) }, .says = "glp.id must be the 16 hex digits" },
        .{ .v = .{ .object = try obj(a, &.{ .{ "id", .{ .string = dead } }, .{ "alpha", .{ .float = 1 } } }) }, .says = "unknown GLP vector" },
        .{ .v = .{ .object = try obj(a, &.{.{ "alpha", .{ .string = "strong" } }}) }, .says = "glp.alpha must be a number" },
    };
    for (cases) |c| {
        const out = resolve(c.v, l.served(), &why);
        if (tag(out) != .refused) {
            std.debug.print("wanted a refusal for {s}, got {s}\n", .{ c.says, @tagName(tag(out)) });
            return error.TestUnexpectedResult;
        }
        if (std.mem.indexOf(u8, out.refused.msg, c.says) == null) {
            std.debug.print("wanted '{s}' in: {s}\n", .{ c.says, out.refused.msg });
            return error.TestUnexpectedResult;
        }
        try testing.expectEqual(@as(u16, 400), out.refused.code);
    }
    // Not a finite alpha.
    try testing.expect(tag(resolve(.{ .object = try obj(a, &.{.{ "alpha", .{ .float = std.math.inf(f64) } }}) }, l.served(), &why)) == .refused);
    try testing.expect(tag(resolve(.{ .object = try obj(a, &.{.{ "alpha", .{ .number_string = "1e300" } }}) }, l.served(), &why)) == .refused);
    // A model whose plugin steers nothing takes no vector, however it is named.
    try testing.expect(tag(resolve(.{ .object = try obj(a, &.{.{ "alpha", .{ .float = 1 } }}) }, .{ .serves = false, .launch_id = l.a_id, .stream_width = 4, .layers = 8 }, &why)) == .refused);
    try testing.expect(tag(resolve(.{ .object = try obj(a, &.{.{ "id", .{ .string = dead } }}) }, .{ .serves = false, .launch_id = null, .stream_width = 4, .layers = 8 }, &why)) == .refused);
    // A vector of another width, or one that steers past the model's depth, is for another model: refused here, so
    // no forward fails on it.
    const five = glp.Vector{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = 5, .layers = &a_layers, .directions = &e_dirs, .alpha_default = 1, .name = "wide", .base_model = "" };
    const deep = glp.Vector{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = 4, .layers = &d_layers, .directions = &a_dirs, .alpha_default = 1, .name = "deep", .base_model = "" };
    const five_hex = idOf((try glp.load(&five)).id);
    const deep_hex = idOf((try glp.load(&deep)).id);
    const as_served = l.served();
    const too_wide = resolve(.{ .object = try obj(a, &.{.{ "id", .{ .string = &five_hex } }}) }, as_served, &why);
    try testing.expect(tag(too_wide) == .refused and std.mem.indexOf(u8, too_wide.refused.msg, "GLP vector 'wide' is for another model: a direction is 5 wide, this model's post-layer stream is 4") != null);
    const too_deep = resolve(.{ .object = try obj(a, &.{ .{ "id", .{ .string = &deep_hex } }, .{ "alpha", .{ .float = 1 } } }) }, as_served, &why);
    try testing.expect(tag(too_deep) == .refused and std.mem.indexOf(u8, too_deep.refused.msg, "GLP vector 'deep' is for another model: it steers layer 9, this model has 8") != null);
    // Off asks for less, so any model may.
    try testing.expect(tag(resolve(.{ .bool = false }, .{ .serves = false, .launch_id = null, .stream_width = 4, .layers = 8 }, &why)) == .steer);
}

test "glp header: the line names the vector's id and alpha, off, or nothing, out of the caller's buffer" {
    const l = try Loaded.open();
    defer l.close();
    var buf: [96]u8 = undefined;
    const line = headerLine(&buf, .{ .vector = l.b_id, .alpha = 0.5 });
    const want = try std.fmt.allocPrint(testing.allocator, "X-Glp: vector={s}; alpha=0.5000\r\n", .{&idOf(l.b_id)});
    defer testing.allocator.free(want);
    try testing.expectEqualStrings(want, line);
    try testing.expectEqualStrings("X-Glp: off\r\n", headerLine(&buf, .{ .off = true }));
    // The line lives in the caller's buffer: the conn sends that buffer's first `len` bytes.
    @memset(&buf, 0);
    const off_line = headerLine(&buf, .{ .off = true });
    try testing.expectEqualStrings("X-Glp: off\r\n", buf[0..off_line.len]);
    // The model's own state says nothing.
    try testing.expectEqual(@as(usize, 0), headerLine(&buf, .{}).len);
}

/// A pack shaped `qwen4_exp:4x8` and the vectors a test names: three that fit it, one 5 wide, one that is no file.
const Paths = struct { dir: []u8, a: []u8, b: []u8, c: []u8, wide: []u8, gone: []u8, file: []u8 };

fn pack(a: std.mem.Allocator, tmp: std.testing.TmpDir, io: std.Io) !Paths {
    const glp_file = @import("../../sdk/testing/glp_file.zig");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":4,\"num_hidden_layers\":8}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "a.gguf", .data = try glp_file.vector(a, "a", &.{ 1, 2 }, 4, 1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.gguf", .data = try glp_file.vector(a, "b", &.{ 3, 4 }, 4, 1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "c.gguf", .data = try glp_file.vector(a, "c", &.{ 5, 6 }, 4, 1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "wide.gguf", .data = try glp_file.vector(a, "wide", &.{1}, 5, 1) });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, root[0..try tmp.dir.realPath(io, &root)]);
    errdefer a.free(dir);
    return .{
        .dir = dir,
        .a = try tmp.dir.realPathFileAlloc(io, "a.gguf", a),
        .b = try tmp.dir.realPathFileAlloc(io, "b.gguf", a),
        .c = try tmp.dir.realPathFileAlloc(io, "c.gguf", a),
        .wide = try tmp.dir.realPathFileAlloc(io, "wide.gguf", a),
        .gone = try std.fmt.allocPrint(a, "{s}/gone.gguf", .{dir}),
        .file = try std.fmt.allocPrint(a, "{s}/glp.json", .{dir}),
    };
}

test "glp view: a model's list with its default armed and a broken entry saying why, in /v1/glp and in /props" {
    glp.setLaunch("", null);
    defer glp.setLaunch("", null);
    defer glp.registry_shared.get().* = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const p = try pack(aa, tmp, io);
    var store = glp_settings.Store.at(p.file);
    try store.put(io, "qwen4_exp:4x8", &.{ .{ .path = p.a, .alpha = 1.5 }, .{ .path = p.gone } });
    const m: Model = .{ .id = "m", .path = p.dir, .arch_hint = "qwen4_exp", .config = null };
    // Not resident: the list is read, its first entry loaded, and that is the default its next load takes.
    var v = try viewOf(aa, io, m, &store);
    try testing.expectEqualStrings("qwen4_exp:4x8", v.key);
    try testing.expect(v.takes_vectors and !v.loaded and !v.loading and !v.launch_armed);
    try testing.expect(v.armed != null and v.armed.?.alpha == 1.5);
    try testing.expectEqual(@as(usize, 2), v.rows.len);
    try testing.expect(v.rows[1].info == null and std.mem.indexOf(u8, v.rows[1].problem, "gone.gguf") != null);
    // A resident model shows what its load armed, and nothing more: nothing, when its list came after the load.
    const resident: Model = .{ .id = "m", .path = p.dir, .arch_hint = "qwen4_exp", .config = null, .ready = true };
    v = try viewOf(aa, io, resident, &store);
    try testing.expect(v.loaded and v.armed == null and !v.rows[0].default);
    // Armed as its load arms it, the first entry is the default.
    try testing.expect(glp.setSettings(p.dir, .{ .vector = glp.vectorOf(v.rows[0].info.?.id).?, .alpha = 1.5 }));
    v = try viewOf(aa, io, resident, &store);
    try testing.expect(v.armed != null and v.rows[0].default and !v.rows[1].default);
    const json = try viewJson(aa, v);
    var parsed = try std.json.parseFromSlice(std.json.Value, aa, json, .{});
    const vectors = parsed.value.object.get("vectors").?.array.items;
    try testing.expectEqualStrings("qwen4_exp:4x8", parsed.value.object.get("key").?.string);
    try testing.expect(vectors[0].object.get("default").?.bool and vectors[0].object.get("problem").? == .null);
    try testing.expectEqual(@as(f64, 1.5), vectors[0].object.get("alpha").?.float);
    try testing.expect(vectors[1].object.get("id").? == .null and !vectors[1].object.get("default").?.bool);
    try testing.expect(std.mem.indexOf(u8, vectors[1].object.get("problem").?.string, "gone.gguf") != null);
    try testing.expectEqualStrings("none", parsed.value.object.get("reload").?.string);
    try testing.expect(parsed.value.object.get("loaded").?.bool);
    const props = try propsFragment(aa, io, m, &store);
    try testing.expect(std.mem.startsWith(u8, props, ",\"glp\":{\"default\":{\"id\":\""));
    // A model with no vector and no list says nothing in /props.
    const bare: Model = .{ .id = "bare", .path = "/", .arch_hint = "", .config = null };
    try testing.expectEqual(@as(usize, 0), (try propsFragment(aa, io, bare, &store)).len);
    // The launch's vector, a file the list does not name, leads the list and stays the default.
    var why: [512]u8 = undefined;
    const c = try glp.register(std.heap.c_allocator, io, p.c, null, &why);
    glp.setLaunch(p.dir, .{ .vector = c.vector, .alpha = 2 });
    try glp.installLaunch(.{ .vector = c.vector, .alpha = 2 });
    v = try viewOf(aa, io, m, &store);
    try testing.expect(v.launch_armed and v.armed.?.alpha == 2);
    try testing.expectEqual(@as(usize, 3), v.rows.len);
    try testing.expect(v.rows[0].default and v.rows[0].info.?.id == c.id and !v.rows[1].default);
    // A GGUF on the engine beside MLX and a media pack take none.
    try testing.expect(!takesVectors(.{ .id = "g", .path = "/m/model.gguf", .arch_hint = "llama", .config = null }));
    try testing.expect(!takesVectors(.{ .id = "f", .path = "/m/flux", .arch_hint = "flux2-klein-4b", .config = null }));
    try testing.expectEqualStrings("a media pack takes no GLP vector", refusalFor(.{ .id = "f", .path = "/m/flux", .arch_hint = "flux2-klein-4b", .config = null }));
}

test "glp save: an unreadable or misfit vector is refused by name and nothing is saved; a changed default asks a resident model to reload" {
    glp.setLaunch("", null);
    defer glp.setLaunch("", null);
    defer glp.registry_shared.get().* = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const p = try pack(aa, tmp, io);
    var store = glp_settings.Store.at(p.file);
    const abi = @import("../../abi/plugin.zig");
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
    var binding: @import("../../engines/mlx/plugin/config.zig").Binding = .{ .table = &table };
    binding.parsed.caps.glp = true;
    var config: model_mod.ModelConfig = .{ .num_hidden_layers = 8, .hidden_size = 4, .plugin = &binding };
    const m: Model = .{ .id = "m", .path = p.dir, .arch_hint = "qwen4_exp", .config = &config, .ready = true };
    var refusal: ?Refusal = null;
    var why: [512]u8 = undefined;
    // For another model, or no file at all: refused by name, the list untouched.
    try testing.expectError(error.GlpRefused, save(aa, io, m, &store, &.{.{ .path = p.wide }}, &refusal, &why));
    try testing.expect(std.mem.indexOf(u8, refusal.?.msg, "'wide' is for another model: a direction is 5 wide") != null);
    try testing.expectError(error.GlpRefused, save(aa, io, m, &store, &.{.{ .path = p.gone }}, &refusal, &why));
    try testing.expect(std.mem.indexOf(u8, refusal.?.msg, "gone.gguf") != null);
    try testing.expectEqual(@as(usize, 0), (try store.vectorsFor(aa, io, "qwen4_exp:4x8")).len);
    binding.parsed.caps.glp = false;
    try testing.expectError(error.GlpRefused, save(aa, io, m, &store, &.{.{ .path = p.a }}, &refusal, &why));
    try testing.expectEqualStrings("this model takes no GLP vector", refusal.?.msg);
    binding.parsed.caps.glp = true;
    // Saved. A resident model with no default yet reloads for its new one.
    var v = try save(aa, io, m, &store, &.{ .{ .path = p.a, .alpha = 1.5 } }, &refusal, &why);
    try testing.expectEqual(Reload.reloading, v.reload);
    try testing.expectEqual(@as(usize, 1), (try store.vectorsFor(aa, io, "qwen4_exp:4x8")).len);
    const a_id = v.rows[0].info.?.id;
    try testing.expect(glp.setSettings(p.dir, .{ .vector = glp.vectorOf(a_id).?, .alpha = 1.5 }));
    // The same default again changes nothing; another strength does, and until then what arms it is the old one.
    v = try save(aa, io, m, &store, &.{ .{ .path = p.a, .alpha = 1.5 } }, &refusal, &why);
    try testing.expectEqual(Reload.none, v.reload);
    v = try save(aa, io, m, &store, &.{ .{ .path = p.a, .alpha = 2 } }, &refusal, &why);
    try testing.expectEqual(Reload.reloading, v.reload);
    try testing.expectEqual(@as(f32, 1.5), v.armed.?.alpha);
    try testing.expectEqual(@as(f32, 2), v.rows[0].alpha);
    // Another vector first is a new default; until the reload the old one still arms it.
    v = try save(aa, io, m, &store, &.{ .{ .path = p.b }, .{ .path = p.a } }, &refusal, &why);
    try testing.expectEqual(Reload.reloading, v.reload);
    try testing.expect(v.rows[0].info.?.id != a_id and !v.rows[0].default and v.rows[1].default);
    // An empty list: nothing left to name, still a reload, and the old default arms it until then.
    v = try save(aa, io, m, &store, &.{}, &refusal, &why);
    try testing.expectEqual(@as(usize, 0), v.rows.len);
    try testing.expectEqual(Reload.reloading, v.reload);
    try testing.expectEqual(@as(f32, 1.5), v.armed.?.alpha);
    // A model that is not resident asks for no reload: its next load reads the list.
    const idle: Model = .{ .id = "m", .path = p.dir, .arch_hint = "qwen4_exp", .config = null };
    v = try save(aa, io, idle, &store, &.{.{ .path = p.b }}, &refusal, &why);
    try testing.expectEqual(Reload.none, v.reload);
    try testing.expect(!v.loaded and !v.loading);
    // The launch's default stands: its list changes, the model does not reload.
    const c = try glp.register(std.heap.c_allocator, io, p.c, null, &why);
    glp.setLaunch(p.dir, .{ .vector = c.vector, .alpha = 2 });
    v = try save(aa, io, m, &store, &.{ .{ .path = p.a }, .{ .path = p.b } }, &refusal, &why);
    try testing.expectEqual(Reload.none, v.reload);
    try testing.expect(v.launch_armed and v.armed.?.alpha == 2 and v.rows[0].info.?.id == c.id and !v.rows[1].default);
}
