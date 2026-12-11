//! `/v1/glp` and a request's `"glp"` field. The server holds a few vectors loaded (`sdk/weights/glp.zig`): the one
//! `--glp` armed at launch and any added since by path. A request says which of them steers it and at what alpha, or
//! `false` for the model without one; a request that says nothing gets what the model was loaded with.

const std = @import("std");
const glp = @import("../../sdk/weights/glp.zig");
const log = @import("../../sdk/util/log.zig");
const auth = @import("../http/auth.zig");
const format = @import("format.zig");
const Conn = @import("../http/conn.zig").Conn;
const respond = @import("../http/respond.zig");
const errors = @import("../http/errors.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;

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

/// `GET /v1/glp`'s body: every loaded vector, the launch's first.
pub fn listJson(allocator: std.mem.Allocator) ![]u8 {
    var infos: [glp.max_loaded]glp.Info = undefined;
    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(allocator);
    const w = &body;
    try w.appendSlice(allocator, "{\"data\":[");
    for (glp.all(&infos), 0..) |r, i| {
        if (i > 0) try w.append(allocator, ',');
        const name = try format.jsonEscape(allocator, r.name);
        defer allocator.free(name);
        const base = try format.jsonEscape(allocator, r.base_model);
        defer allocator.free(base);
        var id_buf: [16]u8 = undefined;
        try w.print(allocator, "{{\"id\":\"{s}\",\"name\":{s},\"layers\":{d},\"first_layer\":{d},\"last_layer\":{d},\"width\":{d},\"alpha_default\":{d:.4},\"base_model\":{s},\"hook\":\"{s}\",\"launch\":{}}}", .{
            glp.idText(&id_buf, r.id), name,          r.layers,       r.first_layer,     r.last_layer,
            r.width,                   r.alpha_default, base,           r.hook.name(),     r.launch,
        });
    }
    try w.appendSlice(allocator, "]}");
    return body.toOwnedSlice(allocator);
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

/// `GET /v1/glp`.
pub fn handleList(allocator: std.mem.Allocator, stream: *Conn) !void {
    const body = try listJson(allocator);
    defer allocator.free(body);
    try respond.sendResponse(stream, "200 OK", "application/json", body);
}

/// `POST /v1/glp` `{"path": "<file.gguf>"}`: a vector of the server's disk, read for requests to name. Loopback only:
/// it is a file of this machine.
pub fn handleAdd(allocator: std.mem.Allocator, stream: *Conn, body: []const u8) !void {
    if (!auth.peerIsLoopback(stream)) {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "a GLP vector is read from this server's disk: loopback only", 403);
        return;
    }
    const parsed = std.json.parseFromSlice(struct { path: []const u8 }, allocator, body, .{}) catch {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "body must be {\"path\": string}", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value.path.len == 0) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "path must name a GLP file", 400);
        return;
    }
    var why: [512]u8 = undefined;
    const loaded = glp.register(std.heap.c_allocator, stream.io, parsed.value.path, &why) catch |e| switch (e) {
        error.GlpRefused => {
            log.warn("POST /v1/glp -> 400 ({s})\n", .{std.mem.sliceTo(&why, 0)});
            return errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", std.mem.sliceTo(&why, 0), 400);
        },
        error.GlpLoadedSetFull => return errors.sendErrorResponse(allocator, stream, "409 Conflict", "conflict", "8 GLP vectors are loaded; restart the server to load another", 409),
        error.OutOfMemory => return error.OutOfMemory,
    };
    log.info("[glp] loaded {s}: {s}, {d} layers {d}..{d}\n", .{ parsed.value.path, loaded.vector.name, loaded.vector.layers.len, loaded.vector.layers[0], loaded.vector.layers[loaded.vector.layers.len - 1] });
    var infos: [glp.max_loaded]glp.Info = undefined;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    for (glp.all(&infos)) |r| if (r.id == loaded.id) {
        const name = try format.jsonEscape(allocator, r.name);
        defer allocator.free(name);
        const base = try format.jsonEscape(allocator, r.base_model);
        defer allocator.free(base);
        var id_buf: [16]u8 = undefined;
        try out.print(allocator, "{{\"id\":\"{s}\",\"name\":{s},\"layers\":{d},\"first_layer\":{d},\"last_layer\":{d},\"width\":{d},\"alpha_default\":{d:.4},\"base_model\":{s},\"hook\":\"{s}\",\"launch\":{}}}", .{
            glp.idText(&id_buf, r.id), name,          r.layers,       r.first_layer,     r.last_layer,
            r.width,                   r.alpha_default, base,           r.hook.name(),     r.launch,
        });
        break;
    };
    try respond.sendResponse(stream, "200 OK", "application/json", out.items);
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

test "glp list and header: the launch's vector first, every fact, and the id both spell" {
    const l = try Loaded.open();
    defer l.close();
    const body = try listJson(testing.allocator);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("data").?.array.items;
    try testing.expectEqual(@as(usize, 2), rows.len);
    const first = rows[0].object;
    try testing.expectEqualStrings(&idOf(l.a_id), first.get("id").?.string);
    try testing.expectEqualStrings("a", first.get("name").?.string);
    try testing.expectEqual(@as(i64, 1), first.get("layers").?.integer);
    try testing.expectEqual(@as(i64, 1), first.get("first_layer").?.integer);
    try testing.expectEqual(@as(i64, 1), first.get("last_layer").?.integer);
    try testing.expectEqual(@as(i64, 4), first.get("width").?.integer);
    try testing.expectEqual(@as(f64, 1.5), first.get("alpha_default").?.float);
    try testing.expectEqualStrings("", first.get("base_model").?.string);
    try testing.expectEqualStrings("residual_stream_post_layer", first.get("hook").?.string);
    try testing.expect(first.get("launch").?.bool);
    const second = rows[1].object;
    try testing.expectEqualStrings(&idOf(l.b_id), second.get("id").?.string);
    try testing.expectEqualStrings("org/base", second.get("base_model").?.string);
    try testing.expectEqual(@as(f64, 2), second.get("alpha_default").?.float);
    try testing.expect(!second.get("launch").?.bool);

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
