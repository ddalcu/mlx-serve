//! A model's GLP vectors in `~/.mlx-serve/model-settings.json`: `glp` is a list of `{path, alpha?}`
//! entries, the first its default. The app edits that file; a load reads it here and arms the model.
//! The key comes from the pack's shape, never its quantization.
const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const model_settings = @import("model_settings.zig");
const glp = @import("../../sdk/weights/glp.zig");
const model_mod = @import("../../sdk/config/model.zig");

/// One vector of a model's list: its file, and the strength it applies at when the entry omits `alpha` (null = the
/// file's own).
pub const Entry = struct { path: []const u8, alpha: ?f32 = null, enabled: bool = true };

/// One entry of a model's list, resolved against the file on disk.
pub const Row = struct {
    path: []const u8,
    alpha: f32,
    /// The loaded vector; null when its file does not read, which `problem` then says.
    vector: ?*const glp.Vector,
    problem: []const u8,
};

/// A model's shape as its `config.json` states it: what tells whether a vector is for this model.
pub const Shape = struct {
    /// `<model_type>:<stream width>x<layers>`: the key its vectors are kept under.
    key: []const u8,
    /// The post-layer stream a vector steers: `hc_count` streams of `hidden_size`.
    stream_width: usize,
    layers: u32,
};

/// The shape of the pack at `model_dir`, its `config.json` read (`text_config` first). Null without a readable one.
pub fn shapeOf(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, buf: []u8) ?Shape {
    const path = std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir}) catch return null;
    defer allocator.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 << 20)) catch return null;
    defer allocator.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const inner = parsed.value.object.get("text_config");
    const model_type = jsonString(parsed.value.object, inner, "model_type") orelse return null;
    const hidden = jsonInt(parsed.value.object, inner, "hidden_size") orelse return null;
    const layers = jsonInt(parsed.value.object, inner, "num_hidden_layers") orelse return null;
    const streams = jsonInt(parsed.value.object, inner, "hc_count") orelse 1;
    if (hidden == 0 or layers == 0 or streams == 0 or layers > std.math.maxInt(u32)) return null;
    const width = streams * hidden;
    return .{ .key = std.fmt.bufPrint(buf, "{s}:{d}x{d}", .{ model_type, width, layers }) catch return null, .stream_width = @intCast(width), .layers = @intCast(layers) };
}

/// The value of `key` in `outer`, else in `inner` when that is an object.
fn field(outer: std.json.ObjectMap, inner: ?std.json.Value, key: []const u8) ?std.json.Value {
    if (inner) |t| if (t == .object) {
        if (t.object.get(key)) |v| return v;
    };
    return outer.get(key);
}

fn jsonString(outer: std.json.ObjectMap, inner: ?std.json.Value, key: []const u8) ?[]const u8 {
    const v = field(outer, inner, key) orelse return null;
    return if (v == .string) v.string else null;
}

fn jsonInt(outer: std.json.ObjectMap, inner: ?std.json.Value, key: []const u8) ?u64 {
    return switch (field(outer, inner, key) orelse return null) {
        .integer => |x| if (x >= 0) @intCast(x) else null,
        .float => |x| if (x >= 0 and @trunc(x) == x) @intFromFloat(x) else null,
        else => null,
    };
}

/// What a model's own list arms it with: the list of the shape its `config.json` states, resolved, then decided.
pub fn listArm(model_dir: []const u8, config: *const model_mod.ModelConfig, io: std.Io, allocator: std.mem.Allocator) !?glp.Armed {
    var key_buf: [128]u8 = undefined;
    const shape = shapeOf(io, allocator, model_dir, &key_buf) orelse return null;
    var settings = model_settings.settingsForPack(allocator, io, model_dir);
    defer settings.deinit(allocator);
    const raw = settings.glp orelse return null;
    const parsed = std.json.parseFromSlice([]const Entry, allocator, raw, .{ .allocate = .alloc_always, .ignore_unknown_fields = true }) catch {
        log.err("[glp] {s}: its saved vector list is malformed; fix or remove it in Model Settings\n", .{model_dir});
        return error.GlpUnsupported;
    };
    defer parsed.deinit();
    if (parsed.value.len == 0) return null;
    // Disabled entries stay in the file (the UI keeps them for re-enabling)
    // but never arm: the first ENABLED entry is what loads.
    const enabled_count = blk: {
        var n: usize = 0;
        for (parsed.value) |e| {
            if (e.enabled) n += 1;
        }
        break :blk n;
    };
    if (enabled_count == 0) return null;
    const rows = try allocator.alloc(Row, enabled_count);
    defer allocator.free(rows);
    defer for (rows) |r| {
        allocator.free(r.path);
        allocator.free(r.problem);
    };
    var why: [512]u8 = undefined;
    var ri: usize = 0;
    for (parsed.value) |e| {
        if (!e.enabled) continue;
        const r = &rows[ri];
        ri += 1;
        r.* = .{ .path = try allocator.dupe(u8, e.path), .alpha = 0, .vector = null, .problem = "" };
        const v = try allocator.create(glp.Vector);
        r.vector = v;
        v.* = glp.read(allocator, io, e.path, .residual_stream_post_layer, &why) catch |err| {
            allocator.destroy(v);
            r.vector = null;
            if (err == error.OutOfMemory) return error.OutOfMemory;
            r.problem = try allocator.dupe(u8, if (err == error.GlpRefused) std.mem.sliceTo(&why, 0) else @errorName(err));
            continue;
        };
        v.allocator = allocator;
        r.alpha = e.alpha orelse v.alpha_default;
    }
    const serves = if (config.plugin) |pb| pb.parsed.caps.glp else false;
    var armed: ?glp.Armed = null;
    armed = try armFromRows(model_dir, rows, serves, shape.stream_width, shape.layers);
    // Only the armed vector stays resident. A row that was skipped, or one a later save replaced, is freed here.
    defer for (rows) |r| if (r.vector) |v| {
        if (armed == null or armed.?.vector != v) {
            var old = @constCast(v);
            old.deinit(allocator);
            allocator.destroy(v);
        }
    };
    return armed;
}

/// The first entry of a model's list arms it, as the launch would. A default that cannot be read, or is for another
/// model, refuses the load by name: a model with a default is never served bare. Another entry that cannot be read
/// is skipped, its reason in the log. Nothing arms a model with an empty list; one whose plugin steers nothing is
/// refused when its list has a default.
pub fn armFromRows(model_dir: []const u8, rows: []const Row, serves: bool, stream_width: usize, layers: u32) error{GlpUnsupported}!?glp.Armed {
    const name = std.fs.path.basename(model_dir);
    for (rows, 0..) |r, i| {
        var why_buf: [160]u8 = undefined;
        const why: []const u8 = if (r.vector == null)
            r.problem
        else if (r.vector.?.width != stream_width)
            std.fmt.bufPrint(&why_buf, "a direction is {d} wide, this model's post-layer stream is {d}", .{ r.vector.?.width, stream_width }) catch "it does not fit"
        else if (r.vector.?.layers[r.vector.?.layers.len - 1] >= layers)
            std.fmt.bufPrint(&why_buf, "it steers layer {d}, this model has {d}", .{ r.vector.?.layers[r.vector.?.layers.len - 1], layers }) catch "it does not fit"
        else if (!serves)
            "this pack takes no GLP vector"
        else if (!std.math.isFinite(r.alpha) or r.alpha < 0)
            "alpha must be finite and at least 0"
        else
            "";
        if (why.len == 0) return .{ .vector = r.vector.?, .alpha = r.alpha };
        const which: []const u8 = if (i == 0) "its default vector" else "vector";
        const what: []const u8 = if (r.vector) |v| v.name else std.fs.path.basename(r.path);
        if (i == 0) {
            log.err("[glp] {s}: {s} '{s}' cannot apply: {s}; fix or remove it in Model Settings\n", .{ name, which, what, why });
            return error.GlpUnsupported;
        }
        log.warn("[glp] {s}: {s} '{s}' cannot apply: {s}\n", .{ name, which, what, why });
    }
    return null;
}

// ── tests ──

const testing = std.testing;
const glp_file = @import("../../sdk/testing/glp_file.zig");
const abi = @import("../../abi/plugin.zig");
const env = @import("../../env.zig");

fn testPack(aa: std.mem.Allocator, tmp: *testing.TmpDir, io: std.Io) ![]const u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":4,\"num_hidden_layers\":8}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "a.gguf", .data = try glp_file.vector(aa, "a", &.{ 1, 2 }, 4, 1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "wide.gguf", .data = try glp_file.vector(aa, "wide", &.{1}, 5, 1) });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    return aa.dupe(u8, root[0..try tmp.dir.realPath(io, &root)]);
}

fn rowsFor(a: std.mem.Allocator, io: std.Io, paths: []const []const u8) ![]Row {
    const rows = try a.alloc(Row, paths.len);
    var why: [512]u8 = undefined;
    for (rows, paths) |*r, path| {
        r.* = .{ .path = try a.dupe(u8, path), .alpha = 1.5, .vector = null, .problem = "" };
        const v = try a.create(glp.Vector);
        r.vector = v;
        v.* = glp.read(a, io, path, .residual_stream_post_layer, &why) catch {
            a.destroy(v);
            r.vector = null;
            r.problem = try a.dupe(u8, "gone.gguf: unreadable (FileNotFound)");
            continue;
        };
    }
    return rows;
}

fn freeRows(a: std.mem.Allocator, rows: []Row) void {
    for (rows) |r| {
        a.free(r.path);
        a.free(r.problem);
        if (r.vector) |v| {
            var old = @constCast(v);
            old.deinit(a);
            a.destroy(v);
        }
    }
    a.free(rows);
}

test "shapeOf: a model's shape is the same for every quantization of it" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    try tmp.dir.createDirPath(io, "q4");
    try tmp.dir.createDirPath(io, "q8");
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":2048,\"hc_count\":4,\"num_hidden_layers\":40,\"quantization\":{\"bits\":4}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "q8/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":2048,\"hc_count\":4,\"num_hidden_layers\":40,\"quantization\":{\"bits\":8}}" });
    var key_buf: [128]u8 = undefined;
    const q4 = try tmp.dir.realPathFileAlloc(io, "q4", a);
    defer a.free(q4);
    const q8 = try tmp.dir.realPathFileAlloc(io, "q8", a);
    defer a.free(q8);
    try testing.expectEqualStrings("qwen4_exp:8192x40", shapeOf(io, a, q4, &key_buf).?.key);
    try testing.expectEqualStrings(shapeOf(io, a, q4, &key_buf).?.key, shapeOf(io, a, q8, &key_buf).?.key);
}

test "armFromRows: the first entry arms the model; a default that cannot apply refuses the load; a later one is skipped" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const dir = try testPack(aa, &tmp, io);
    const va = try tmp.dir.realPathFileAlloc(io, "a.gguf", aa);
    const vw = try tmp.dir.realPathFileAlloc(io, "wide.gguf", aa);
    const gone = try std.fmt.allocPrint(aa, "{s}/gone.gguf", .{dir});
    const rows = try rowsFor(aa, io, &.{ va, vw });
    defer freeRows(aa, rows);
    const armed = (try armFromRows(dir, rows, true, 4, 8)).?;
    try testing.expectEqual(@as(f32, 1.5), armed.alpha);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, armed.vector.layers);
    const bad_first = try rowsFor(aa, io, &.{ vw, va });
    defer freeRows(aa, bad_first);
    try testing.expectError(error.GlpUnsupported, armFromRows(dir, bad_first, true, 4, 8));
    const gone_first = try rowsFor(aa, io, &.{ gone, va });
    defer freeRows(aa, gone_first);
    try testing.expectError(error.GlpUnsupported, armFromRows(dir, gone_first, true, 4, 8));
    const no_plugin = try rowsFor(aa, io, &.{va});
    defer freeRows(aa, no_plugin);
    try testing.expectError(error.GlpUnsupported, armFromRows(dir, no_plugin, false, 4, 8));
    rows[0].alpha = -1;
    try testing.expectError(error.GlpUnsupported, armFromRows(dir, rows, true, 4, 8));
}

test "listArm: a saved list in model-settings.json arms a load; an empty list arms nothing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const dir = try testPack(aa, &tmp, io);
    const vector_path = try tmp.dir.realPathFileAlloc(io, "a.gguf", aa);
    try tmp.dir.createDirPath(io, ".mlx-serve");
    const file = try std.fmt.allocPrint(aa, "{s}/.mlx-serve/model-settings.json", .{dir});
    defer aa.free(file);
    const body = try std.fmt.allocPrint(aa, "{{\"{s}\":{{\"glp\":[{{\"path\":\"{s}\",\"alpha\":1.5}}]}}}}", .{ dir, vector_path });
    defer aa.free(body);
    try tmp.dir.writeFile(io, .{ .sub_path = ".mlx-serve/model-settings.json", .data = body });
    const home_z = try aa.dupeSentinel(u8, dir, 0);
    env.set(.HOME, home_z.ptr);
    defer env.unset(.HOME);
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
    var binding: @import("../../engines/mlx/plugin/config.zig").Binding = .{ .table = &table };
    binding.parsed.caps.glp = true;
    const config: model_mod.ModelConfig = .{ .num_hidden_layers = 8, .hidden_size = 4, .plugin = &binding };
    const armed = (try listArm(dir, &config, io, aa)).?;
    try testing.expectEqual(@as(f32, 1.5), armed.alpha);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, armed.vector.layers);
    try tmp.dir.writeFile(io, .{ .sub_path = ".mlx-serve/model-settings.json", .data = "{}" });
    try testing.expect((try listArm(dir, &config, io, aa)) == null);
}
