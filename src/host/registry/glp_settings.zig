//! A model's GLP vectors (`~/.mlx-serve/glp.json`): the files a model is steered with, the first of them its
//! default. Kept under the model's shape as its `config.json` states it, never under one pack, so every
//! quantization of a model shares its vectors. The API writes the file; a load reads it and arms the model.
const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const os_mutex = @import("../../sdk/util/os_mutex.zig");
const Shared = @import("../../sdk/util/shared.zig").Shared;
const model_settings = @import("model_settings.zig");
const glp = @import("../../sdk/weights/glp.zig");
const model_mod = @import("../../sdk/config/model.zig");

/// One vector of a model's list: its file, and the strength it applies at when a request names none (null = the
/// file's own).
pub const Entry = struct { path: []const u8, alpha: ?f32 = null };

/// One entry of a model's list, resolved against what the server holds loaded.
pub const Row = struct {
    path: []const u8,
    /// The strength it applies at when a request names none.
    alpha: f32,
    /// The loaded vector; null when its file does not read, which `problem` then says.
    info: ?glp.Info,
    problem: []const u8,
    /// What arms the model now: its list's default, or the launch's.
    default: bool = false,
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

/// The key a model's vectors are kept under.
pub fn keyOf(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, buf: []u8) ?[]const u8 {
    const shape = shapeOf(io, allocator, model_dir, buf) orelse return null;
    return shape.key;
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

const max_file_bytes = 16 << 20;

/// Every model's list, in one file. A malformed file is logged and read as empty: a typo must not stop a load.
pub const Store = struct {
    path_buf: [std.fs.max_path_bytes]u8 = undefined,
    path_len: usize = 0,
    mutex: os_mutex.Mutex = .{},
    arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.c_allocator),
    map: std.StringArrayHashMapUnmanaged([]Entry) = .empty,
    /// Resident models reloading for a default that changed (`api/glp.zig`), a count per dir: a model's view says
    /// so until its last reload ends.
    reloading: std.StringHashMapUnmanaged(u32) = .empty,
    read: bool = false,

    /// A store over `file`; the process's own is `process()`.
    pub fn at(file: []const u8) Store {
        var s: Store = .{};
        const n = @min(file.len, s.path_buf.len);
        @memcpy(s.path_buf[0..n], file[0..n]);
        s.path_len = n;
        return s;
    }

    fn path(self: *const Store) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    fn loadLocked(self: *Store, io: std.Io) !void {
        self.read = true;
        const a = self.arena.allocator();
        const text = std.Io.Dir.cwd().readFileAlloc(io, self.path(), a, .limited(max_file_bytes)) catch |err| {
            if (err != error.FileNotFound) log.warn("[glp] {s}: unreadable ({s}), read as empty\n", .{ self.path(), @errorName(err) });
            return;
        };
        const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch {
            log.warn("[glp] {s}: malformed, read as empty\n", .{self.path()});
            return;
        };
        if (parsed.value != .object) return;
        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .array) continue;
            var list: std.ArrayList(Entry) = .empty;
            for (kv.value_ptr.array.items) |item| {
                if (item != .object) continue;
                const p = item.object.get("path") orelse continue;
                if (p != .string or p.string.len == 0) continue;
                const alpha: ?f32 = if (item.object.get("alpha")) |x| switch (x) {
                    .float => |f| @floatCast(f),
                    .integer => |i| @floatFromInt(i),
                    else => null,
                } else null;
                list.append(a, .{ .path = try a.dupe(u8, p.string), .alpha = alpha }) catch {};
            }
            self.map.put(a, try a.dupe(u8, kv.key_ptr.*), list.items) catch {};
        }
    }

    /// The model's list in order, its default first; the caller owns the copy. Empty for a model with none.
    pub fn vectorsFor(self: *Store, allocator: std.mem.Allocator, io: std.Io, key: []const u8) ![]Entry {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (!self.read) try self.loadLocked(io);
        return allocator.dupe(Entry, self.map.get(key) orelse &.{});
    }

    /// The model's list in order, each entry resolved: the loaded vector it names, or why its file does not read.
    /// An entry whose file reads now and was not loaded is loaded by this.
    pub fn rows(self: *Store, allocator: std.mem.Allocator, io: std.Io, key: []const u8) ![]Row {
        const list = try self.vectorsFor(allocator, io, key);
        defer allocator.free(list);
        const out = try allocator.alloc(Row, list.len);
        errdefer allocator.free(out);
        var why: [512]u8 = undefined;
        for (out, list) |*r, e| {
            r.* = .{ .path = try allocator.dupe(u8, e.path), .alpha = 0, .info = null, .problem = "" };
            const loaded = glp.findByPath(e.path) orelse blk: {
                const entry = glp.register(std.heap.c_allocator, io, e.path, e.alpha, &why) catch |err| {
                    r.problem = try allocator.dupe(u8, if (err == error.GlpRefused) std.mem.sliceTo(&why, 0) else @errorName(err));
                    continue;
                };
                break :blk glp.find(entry.id).?;
            };
            r.info = loaded;
            r.alpha = e.alpha orelse loaded.alpha_default;
        }
        return out;
    }

    /// Whether a reload a save started for `model_dir` is still under way.
    pub fn isReloading(self: *Store, model_dir: []const u8) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        return (self.reloading.get(model_dir) orelse 0) > 0;
    }

    /// Counts a reload of `model_dir` as started, or as ended.
    pub fn noteReload(self: *Store, model_dir: []const u8, started: bool) void {
        const a = self.arena.allocator();
        self.mutex.lock();
        defer self.mutex.unlock();
        if (!started) {
            if (self.reloading.getPtr(model_dir)) |n| n.* -|= 1;
            return;
        }
        const key = a.dupe(u8, model_dir) catch return;
        const slot = self.reloading.getOrPut(a, key) catch return;
        if (!slot.found_existing) {
            slot.key_ptr.* = key;
            slot.value_ptr.* = 0;
        }
        slot.value_ptr.* += 1;
    }

    /// Replaces the model's list; an empty one removes the model. The file is rewritten whole, through a temp file.
    pub fn put(self: *Store, io: std.Io, key: []const u8, entries: []const Entry) !void {
        const a = self.arena.allocator();
        self.mutex.lock();
        defer self.mutex.unlock();
        if (!self.read) try self.loadLocked(io);
        if (entries.len == 0) {
            _ = self.map.orderedRemove(key);
        } else {
            const copy = try a.alloc(Entry, entries.len);
            for (copy, entries) |*c, e| c.* = .{ .path = try a.dupe(u8, e.path), .alpha = e.alpha };
            try self.map.put(a, try a.dupe(u8, key), copy);
        }
        try self.writeLocked(io);
    }

    fn writeLocked(self: *Store, io: std.Io) !void {
        const a = self.arena.allocator();
        var out: std.ArrayList(u8) = .empty;
        const w = &out;
        try w.appendSlice(a, "{");
        for (self.map.keys(), self.map.values(), 0..) |k, list, i| {
            if (i > 0) try w.append(a, ',');
            try jsonQuoted(a, w, k);
            try w.appendSlice(a, ":[");
            for (list, 0..) |e, j| {
                if (j > 0) try w.append(a, ',');
                try w.appendSlice(a, "{\"path\":");
                try jsonQuoted(a, w, e.path);
                try w.appendSlice(a, ",\"alpha\":");
                if (e.alpha) |x| try w.print(a, "{d}", .{x}) else try w.appendSlice(a, "null");
                try w.append(a, '}');
            }
            try w.append(a, ']');
        }
        try w.appendSlice(a, "}\n");
        // The reader may be mid-load: it finds the old file or the new one, never a half-written list.
        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(io, std.fs.path.dirname(self.path()) orelse ".") catch {};
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const tmp = std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{self.path()}) catch return error.NameTooLong;
        try cwd.writeFile(io, .{ .sub_path = tmp, .data = out.items });
        try std.Io.Dir.renameAbsolute(tmp, self.path(), io);
    }
};

pub fn freeRows(allocator: std.mem.Allocator, rs: []Row) void {
    for (rs) |r| {
        allocator.free(r.path);
        allocator.free(r.problem);
    }
    allocator.free(rs);
}

/// What a model's own list arms it with: the list of the shape its `config.json` states, resolved, then decided.
pub fn listArm(model_dir: []const u8, config: *const model_mod.ModelConfig, io: std.Io, allocator: std.mem.Allocator, store: *Store) !?glp.Armed {
    var key_buf: [128]u8 = undefined;
    const shape = shapeOf(io, allocator, model_dir, &key_buf) orelse return null;
    const list = try store.rows(allocator, io, shape.key);
    defer freeRows(allocator, list);
    const serves = if (config.plugin) |pb| pb.parsed.caps.glp else false;
    return armFromRows(model_dir, list, serves, shape.stream_width, shape.layers);
}

/// The first entry of a model's list arms it, as the launch would. A default that cannot be read, or is for another
/// model, refuses the load by name: a model with a default is never served bare. Another entry that cannot be read
/// is skipped, its reason in the log. Nothing arms a model with an empty list; one whose plugin steers nothing is
/// refused when its list has a default.
pub fn armFromRows(model_dir: []const u8, rows: []const Row, serves: bool, stream_width: usize, layers: u32) error{GlpUnsupported}!?glp.Armed {
    const name = std.fs.path.basename(model_dir);
    for (rows, 0..) |r, i| {
        var why_buf: [160]u8 = undefined;
        const why: []const u8 = if (r.info == null)
            r.problem
        else if (r.info.?.width != stream_width)
            std.fmt.bufPrint(&why_buf, "a direction is {d} wide, this model's post-layer stream is {d}", .{ r.info.?.width, stream_width }) catch "it does not fit"
        else if (r.info.?.last_layer >= layers)
            std.fmt.bufPrint(&why_buf, "it steers layer {d}, this model has {d}", .{ r.info.?.last_layer, layers }) catch "it does not fit"
        else if (!serves)
            "this pack takes no GLP vector"
        else
            "";
        if (why.len == 0) {
            const vector = glp.vectorOf(r.info.?.id) orelse {
                log.warn("[glp] {s}: vector '{s}' left the loaded set mid-load\n", .{ name, r.info.?.name });
                continue;
            };
            return .{ .vector = vector, .alpha = r.alpha };
        }
        const which: []const u8 = if (i == 0) "its default vector" else "vector";
        const what: []const u8 = if (r.info) |info| info.name else std.fs.path.basename(r.path);
        if (i == 0) {
            log.err("[glp] {s}: {s} '{s}' cannot apply: {s}; remove it from the model's list (POST /v1/glp)\n", .{ name, which, what, why });
            return error.GlpUnsupported;
        }
        log.warn("[glp] {s}: {s} '{s}' cannot apply: {s}\n", .{ name, which, what, why });
    }
    return null;
}

/// The arm `armFromRows` decides for the `qwen4_exp:4x8` list a test stores.
fn testArm(store: *Store, dir: []const u8, io: std.Io, a: std.mem.Allocator, serves: bool) !?glp.Armed {
    const rows = try store.rows(a, io, "qwen4_exp:4x8");
    defer freeRows(a, rows);
    return armFromRows(dir, rows, serves, 4, 8);
}

fn jsonQuoted(a: std.mem.Allocator, w: *std.ArrayList(u8), s: []const u8) !void {
    try w.append(a, '"');
    for (s) |c| switch (c) {
        '"' => try w.appendSlice(a, "\\\""),
        '\\' => try w.appendSlice(a, "\\\\"),
        '\n' => try w.appendSlice(a, "\\n"),
        '\r' => try w.appendSlice(a, "\\r"),
        '\t' => try w.appendSlice(a, "\\t"),
        else => if (c < 0x20) try w.print(a, "\\u{x:0>4}", .{c}) else try w.append(a, c),
    };
    try w.append(a, '"');
}

pub const store_shared = Shared(Store, "glp_settings", .{}, @This());

/// The process's store, its path fixed on first use: `~/.mlx-serve/glp.json`.
pub fn process() *Store {
    const s = store_shared.get();
    if (s.path_len == 0) {
        s.mutex.lock();
        defer s.mutex.unlock();
        if (s.path_len == 0) s.* = Store.at(model_settings.homeFile(&s.path_buf, "glp.json"));
    }
    return s;
}

test "keyOf: a model's shape from its config.json, the same for every quantization of it" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.createDirPath(io, "q4");
    try tmp.dir.createDirPath(io, "q8");
    try tmp.dir.createDirPath(io, "other");
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":2048,\"hc_count\":4,\"num_hidden_layers\":40,\"quantization\":{\"bits\":4}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "q8/config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":2048,\"hc_count\":4,\"num_hidden_layers\":40,\"quantization\":{\"bits\":8}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "other/config.json", .data = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40}}" });
    var key_buf: [128]u8 = undefined;
    const a = testing.allocator;
    const q4 = try tmp.dir.realPathFileAlloc(io, "q4", a);
    defer a.free(q4);
    const q8 = try tmp.dir.realPathFileAlloc(io, "q8", a);
    defer a.free(q8);
    try testing.expectEqualStrings("qwen4_exp:8192x40", keyOf(io, a, q4, &key_buf).?);
    try testing.expectEqualStrings(keyOf(io, a, q4, &key_buf).?, keyOf(io, a, q8, &key_buf).?);
    const other = try tmp.dir.realPathFileAlloc(io, "other", a);
    defer a.free(other);
    try testing.expectEqualStrings("qwen3_5:2048x40", keyOf(io, a, other, &key_buf).?);
    // No config, or one without a shape: no key.
    try tmp.dir.createDirPath(io, "bare");
    const bare = try tmp.dir.realPathFileAlloc(io, "bare", a);
    defer a.free(bare);
    try testing.expect(keyOf(io, a, bare, &key_buf) == null);
}

test "Store: a model's list round-trips through the file, its default first; an empty list removes the model" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var file_buf: [std.fs.max_path_bytes]u8 = undefined;
    const file = try std.fmt.bufPrint(&file_buf, "{s}/glp.json", .{buf[0..try tmp.dir.realPath(io, &buf)]});
    var s = Store.at(file);
    try testing.expectEqual(@as(usize, 0), (try s.vectorsFor(a, io, "k")).len);
    try s.put(io, "k", &.{ .{ .path = "/v/a \"quoted\".gguf", .alpha = 1.5 }, .{ .path = "/v/b.gguf" } });
    try s.put(io, "k2", &.{.{ .path = "/v/c.gguf", .alpha = 2 }});
    // A second store reads what the first wrote.
    var again = Store.at(file);
    const list = try again.vectorsFor(a, io, "k");
    defer a.free(list);
    try testing.expectEqual(@as(usize, 2), list.len);
    try testing.expectEqualStrings("/v/a \"quoted\".gguf", list[0].path);
    try testing.expectEqual(@as(?f32, 1.5), list[0].alpha);
    try testing.expectEqual(@as(?f32, null), list[1].alpha);
    try again.put(io, "k", &.{});
    var third = Store.at(file);
    try testing.expectEqual(@as(usize, 0), (try third.vectorsFor(a, io, "k")).len);
    const kept = try third.vectorsFor(a, io, "k2");
    defer a.free(kept);
    try testing.expectEqual(@as(usize, 1), kept.len);
    // A malformed file reads as empty rather than failing a load.
    try tmp.dir.writeFile(io, .{ .sub_path = "glp.json", .data = "{not json" });
    var broken = Store.at(file);
    try testing.expectEqual(@as(usize, 0), (try broken.vectorsFor(a, io, "k2")).len);
}

test "Store reloading: a model is reloading until as many reloads ended as started, and only that model" {
    var s = Store.at("/none/glp.json");
    s.noteReload("/models/a", true);
    s.noteReload("/models/a", true);
    s.noteReload("/models/a", false);
    try testing.expect(s.isReloading("/models/a") and !s.isReloading("/models/b"));
    s.noteReload("/models/a", false);
    try testing.expect(!s.isReloading("/models/a"));
    // An end with no start counts nothing.
    s.noteReload("/models/a", false);
    s.noteReload("/models/a", true);
    try testing.expect(s.isReloading("/models/a"));
}

test "Store rows: an entry whose file reads is loaded and named; one whose file is gone carries the reader's reason" {
    const glp_file = @import("../../sdk/testing/glp_file.zig");
    defer glp.registry_shared.get().* = .{};
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    const bytes = try glp_file.vector(a, "v", &.{1}, 4, 2);
    defer a.free(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "v.gguf", .data = bytes });
    const v_path = try tmp.dir.realPathFileAlloc(io, "v.gguf", a);
    defer a.free(v_path);
    const gone = try std.fmt.allocPrint(a, "{s}/gone.gguf", .{v_path[0..std.fs.path.dirname(v_path).?.len]});
    defer a.free(gone);
    var file_buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = Store.at(try std.fmt.bufPrint(&file_buf, "{s}/glp.json", .{gone[0..std.fs.path.dirname(gone).?.len]}));
    try s.put(io, "k", &.{ .{ .path = v_path }, .{ .path = gone, .alpha = 1 } });
    const rows = try s.rows(a, io, "k");
    defer freeRows(a, rows);
    try testing.expectEqual(@as(usize, 2), rows.len);
    try testing.expect(rows[0].info != null and rows[0].info.?.name.len > 0 and rows[0].problem.len == 0);
    try testing.expectEqual(@as(f32, 2), rows[0].alpha);
    try testing.expect(rows[1].info == null and std.mem.indexOf(u8, rows[1].problem, "gone.gguf") != null);
    // Listed again, the loaded one is found without its file being read.
    const again = try s.rows(a, io, "k");
    defer freeRows(a, again);
    try testing.expectEqual(rows[0].info.?.id, again[0].info.?.id);
}

test "armFromRows: the first entry arms the model; a default that cannot apply refuses the load; a later one is skipped" {
    const glp_file = @import("../../sdk/testing/glp_file.zig");
    const abi = @import("../../abi/plugin.zig");
    defer glp.registry_shared.get().* = .{};
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":4,\"num_hidden_layers\":8}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "a.gguf", .data = try glp_file.vector(aa, "a", &.{ 1, 2 }, 4, 1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "wide.gguf", .data = try glp_file.vector(aa, "wide", &.{1}, 5, 1) });
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const dir = root[0..try tmp.dir.realPath(io, &root)];
    const va = try tmp.dir.realPathFileAlloc(io, "a.gguf", aa);
    const vw = try tmp.dir.realPathFileAlloc(io, "wide.gguf", aa);
    const gone = try std.fmt.allocPrint(aa, "{s}/gone.gguf", .{dir});
    var file_buf: [std.fs.max_path_bytes]u8 = undefined;
    var store = Store.at(try std.fmt.bufPrint(&file_buf, "{s}/glp.json", .{dir}));
    const key = "qwen4_exp:4x8";
    try store.put(io, key, &.{ .{ .path = va, .alpha = 1.5 } });
    const armed = (try testArm(&store, dir, io, aa, true)).?;
    try testing.expectEqual(@as(f32, 1.5), armed.alpha);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, armed.vector.layers);
    // A later entry that cannot apply is skipped; the same one first refuses the load.
    try store.put(io, key, &.{ .{ .path = va }, .{ .path = vw } });
    try testing.expect((try testArm(&store, dir, io, aa, true)) != null);
    try store.put(io, key, &.{ .{ .path = vw }, .{ .path = va } });
    try testing.expectError(error.GlpUnsupported, testArm(&store, dir, io, aa, true));
    try store.put(io, key, &.{ .{ .path = va }, .{ .path = gone } });
    try testing.expect((try testArm(&store, dir, io, aa, true)) != null);
    try store.put(io, key, &.{ .{ .path = gone }, .{ .path = va } });
    try testing.expectError(error.GlpUnsupported, testArm(&store, dir, io, aa, true));
    // A plugin that steers nothing takes no default; an empty list arms nothing.
    try store.put(io, key, &.{.{ .path = va }});
    try testing.expectError(error.GlpUnsupported, testArm(&store, dir, io, aa, false));
    try store.put(io, key, &.{});
    try testing.expect((try testArm(&store, dir, io, aa, false)) == null);
    // Through the config: armed for a plugin that steers, and nothing for a dir without a shape.
    try store.put(io, key, &.{.{ .path = va }});
    const table: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
    var binding: @import("../../engines/mlx/plugin/config.zig").Binding = .{ .table = &table };
    binding.parsed.caps.glp = true;
    const config: model_mod.ModelConfig = .{ .num_hidden_layers = 8, .hidden_size = 4, .plugin = &binding };
    try testing.expect((try listArm(dir, &config, io, a, &store)) != null);
    try testing.expect((try listArm(gone, &config, io, a, &store)) == null);
}

const testing = std.testing;
