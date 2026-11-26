//! A load's resident bytes from its pack's safetensors headers (amendment A3): each tensor the load keeps, one buffer
//! at MLX's allocation size. Every plugin's `WeightHooks.resident_bytes_on` builds on `residentTensorBytes`; a copy the
//! load makes adds its own rounded size. No plugin parses a header or rounds a shard total of its own.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlxAllocBytes = @import("alloc.zig").mlxAllocBytes;
const weights_load = @import("../weights/load.zig");
const weights_resident = @import("../weights/resident.zig");

/// One shard's safetensors header: the shard's name in the pack and its JSON.
pub const Header = struct { shard: []const u8, json: []const u8 };

/// The headers of the shards a pack's index names (every `*.safetensors` without an index), and the shard the index
/// gives each tensor, read once by `readPackHeaders`.
pub const PackHeaders = struct {
    arena: std.heap.ArenaAllocator,
    headers: []const Header = &.{},
    /// Tensor name -> the shard the index places it in; null = no index (each shard's own tensors count).
    owners: ?weights_load.Owners = null,

    pub fn deinit(self: *PackHeaders) void {
        self.arena.deinit();
    }
};

/// The longest header a shard may carry (the loader's bound).
const max_header_bytes: u64 = 64 * 1024 * 1024;

/// Why `readPackHeaders` failed, by file: the name of the file it could not read.
pub const Diag = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn name(d: *const Diag) []const u8 {
        return d.buf[0..d.len];
    }
    fn set(d: *Diag, n: []const u8) void {
        d.len = @min(n.len, d.buf.len);
        @memcpy(d.buf[0..d.len], n[0..d.len]);
    }
};

/// Reads the safetensors headers of the shards `model_dir`'s index names (every `*.safetensors` without one) and of the
/// files `extra` names (paths under the pack). A file the index or `extra` names that is missing or unreadable is an
/// error, its name in `diag` (amendment A5): never skipped.
pub fn readPackHeaders(io: std.Io, gpa: std.mem.Allocator, model_dir: []const u8, extra: []const []const u8, diag: ?*Diag) !PackHeaders {
    var out: PackHeaders = .{ .arena = .init(gpa) };
    errdefer out.deinit();
    const a = out.arena.allocator();
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    var referenced = weights_resident.indexShardSet(io, dir);
    defer if (referenced) |*r| weights_resident.freeShardSet(r);
    out.owners = weights_load.indexOwners(io, a, dir);
    var names: std.ArrayList([]const u8) = .empty;
    if (referenced) |r| {
        var it = r.keyIterator();
        while (it.next()) |k| try names.append(a, try a.dupe(u8, k.*));
    } else {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (std.mem.endsWith(u8, entry.name, ".safetensors")) try names.append(a, try a.dupe(u8, entry.name));
        }
    }
    for (extra) |e| try names.append(a, try a.dupe(u8, e));
    var list: std.ArrayList(Header) = .empty;
    for (names.items) |name| {
        const json = readHeader(io, a, dir, name) catch |e| {
            if (diag) |d| d.set(name);
            return switch (e) {
                error.FileNotFound => error.MissingShard,
                else => error.InvalidSafetensorsHeader,
            };
        };
        try list.append(a, .{ .shard = name, .json = json });
    }
    out.headers = try list.toOwnedSlice(a);
    return out;
}

/// One file's safetensors header JSON.
fn readHeader(io: std.Io, a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8) ![]u8 {
    var file = try dir.openFile(io, name, .{});
    defer file.close(io);
    var rbuf: [8192]u8 = undefined;
    var rs = file.reader(io, &rbuf);
    const len = try rs.interface.takeInt(u64, .little);
    if (len > max_header_bytes) return error.InvalidSafetensorsHeader;
    return rs.interface.readAlloc(a, @intCast(len));
}

/// Which tensors the load keeps: the plugin's `WeightHooks.keep_key` over its parse, or every tensor without one.
pub const Keep = struct {
    p: ?*const abi.Parsed = null,
    key: @FieldType(abi.WeightHooks, "keep_key") = null,

    fn keeps(k: Keep, name: []const u8) bool {
        const f = k.key orelse return true;
        return f(k.p.?, abi.Str.of(name));
    }
};

/// Calls `each(user, &t)` for every tensor `keep` keeps, in the shard the index gives it, with its stored dtype, element
/// count and bytes at MLX's allocation size; `each` returning false stops. A header that is not one is refused.
pub fn forEachTensor(a: std.mem.Allocator, pack: *const PackHeaders, keep: Keep, user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const abi.StoredTensor) callconv(.c) bool) !void {
    for (pack.headers) |h| {
        var parsed = std.json.parseFromSlice(std.json.Value, a, h.json, .{}) catch return error.InvalidSafetensorsHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;
        var it = parsed.value.object.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (e.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            if (pack.owners) |o| if (o.get(name)) |owner| if (!std.mem.eql(u8, owner, h.shard)) continue;
            if (!keep.keeps(name)) continue;
            const o = e.value_ptr.object;
            const offs = o.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
            if (offs != .array or offs.array.items.len != 2 or offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.InvalidSafetensorsHeader;
            const lo = offs.array.items[0].integer;
            const hi = offs.array.items[1].integer;
            if (lo < 0 or hi < lo) return error.InvalidSafetensorsHeader;
            const dtype = if (o.get("dtype")) |d| (if (d == .string) d.string else return error.InvalidSafetensorsHeader) else return error.InvalidSafetensorsHeader;
            var elements: u64 = 1;
            const shape = o.get("shape") orelse return error.InvalidSafetensorsHeader;
            if (shape != .array) return error.InvalidSafetensorsHeader;
            for (shape.array.items) |d| {
                if (d != .integer or d.integer < 0) return error.InvalidSafetensorsHeader;
                elements *|= @intCast(d.integer);
            }
            const t: abi.StoredTensor = .{ .name = .of(name), .dtype = .of(dtype), .elements = elements, .bytes = mlxAllocBytes(@intCast(hi - lo)), .file = .of(h.shard) };
            if (!each(user, &t)) return;
        }
    }
}

/// The bytes the tensors `keep` keeps hold once loaded: each tensor in the shard the index gives it, one buffer at
/// MLX's allocation size (`mlxAllocBytes`). A header that is not a safetensors header is refused by name.
pub fn residentTensorBytes(a: std.mem.Allocator, pack: *const PackHeaders, keep: Keep) !u64 {
    var total: u64 = 0;
    const Sum = struct {
        fn add(user: ?*anyopaque, t: *const abi.StoredTensor) callconv(.c) bool {
            const sum: *u64 = @ptrCast(@alignCast(user.?));
            sum.* +|= t.bytes;
            return true;
        }
    };
    try forEachTensor(a, pack, keep, &total, &Sum.add);
    return total;
}

/// The engine's `TensorVisitor` over the pack at `model_dir` (amendment A5): the I/O and the header parse are the
/// engine's, the plugin's `keep_key` decides which tensors it sees.
pub const PackVisitor = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    model_dir: []const u8,
    keep: Keep = .{},
    /// The refusal the last walk gave, by name.
    why: [320]u8 = undefined,

    pub fn visitor(self: *PackVisitor) abi.TensorVisitor {
        return .{ .ctx = self, .visit = &visit };
    }

    fn visit(ctx: ?*anyopaque, extra: abi.Span(abi.Str), user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const abi.StoredTensor) callconv(.c) bool) callconv(.c) abi.Verdict {
        const self: *PackVisitor = @ptrCast(@alignCast(ctx.?));
        var names: [32][]const u8 = undefined;
        const ex = extra.slice();
        if (ex.len > names.len) return abi.Verdict.refuse(.too_large, "more extra files than the tensor visitor reads");
        for (ex, 0..) |e, i| names[i] = e.slice();
        var diag: Diag = .{};
        var pack = readPackHeaders(self.io, self.gpa, self.model_dir, names[0..ex.len], &diag) catch |e| return self.refuse(e, diag.name());
        defer pack.deinit();
        forEachTensor(self.gpa, &pack, self.keep, user, each) catch |e| return self.refuse(e, "");
        return .ok;
    }

    fn refuse(self: *PackVisitor, e: anyerror, file: []const u8) abi.Verdict {
        const msg = std.fmt.bufPrint(&self.why, "the tensor visitor: {s}{s}{s}", .{ @errorName(e), if (file.len > 0) ": " else "", file }) catch "the tensor visitor: a file it could not read";
        return .{ .code = .failed, .why = abi.Str.of(msg) };
    }
};

// ── tests ──

const testing = std.testing;

test "residentTensorBytes: each kept tensor at MLX's allocation size, in the shard the index gives it" {
    var pack: PackHeaders = .{ .arena = .init(testing.allocator) };
    defer pack.deinit();
    const a = pack.arena.allocator();
    // A 20,480 B tensor is two pages; a 100 B one its own length; `b.skip` the plugin does not keep; `dup` sits in both
    // shards and counts in the one the index names.
    const headers = [_]Header{
        .{ .shard = "a.safetensors", .json = "{\"__metadata__\":{\"format\":\"mlx\"},\"w\":{\"dtype\":\"F32\",\"shape\":[5120],\"data_offsets\":[0,20480]},\"dup\":{\"dtype\":\"U8\",\"shape\":[7],\"data_offsets\":[20480,20487]}}" },
        .{ .shard = "b.safetensors", .json = "{\"n\":{\"dtype\":\"BF16\",\"shape\":[50],\"data_offsets\":[0,100]},\"b.skip\":{\"dtype\":\"BF16\",\"shape\":[8192],\"data_offsets\":[100,16484]},\"dup\":{\"dtype\":\"U8\",\"shape\":[7],\"data_offsets\":[16484,16491]}}" },
    };
    pack.headers = &headers;
    var owners: weights_load.Owners = .empty;
    try owners.put(a, "dup", "b.safetensors");
    pack.owners = owners;
    const T = struct {
        fn keep(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
            return !std.mem.startsWith(u8, key.slice(), "b.");
        }
    };
    const p: abi.Parsed = .{};
    try testing.expectEqual(@as(u64, 32_768 + 100 + 7), try residentTensorBytes(testing.allocator, &pack, .{ .p = &p, .key = &T.keep }));
    // Without a keep hook every tensor counts (the skipped one is 16,384 B: one page, its own length).
    try testing.expectEqual(@as(u64, 32_768 + 100 + 16_384 + 7), try residentTensorBytes(testing.allocator, &pack, .{}));
    // A header that is not one is refused by name.
    const bad = [_]Header{.{ .shard = "c.safetensors", .json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1]}}" }};
    pack.headers = &bad;
    try testing.expectError(error.InvalidSafetensorsHeader, residentTensorBytes(testing.allocator, &pack, .{}));
}

/// Writes a safetensors file of `json`'s header and `data` zero bytes.
fn writeShard(dir: std.Io.Dir, name: []const u8, comptime json: []const u8, data: usize) !void {
    var buf: [8 + json.len + 64]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], json.len, .little);
    @memcpy(buf[8..][0..json.len], json);
    @memset(buf[8 + json.len ..][0..data], 0);
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = buf[0 .. 8 + json.len + data] });
}

test "readPackHeaders: the index's shards only, each header read whole, plus the extra files a plugin names" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    try writeShard(tmp.dir, "model-1.safetensors", json, 4);
    try writeShard(tmp.dir, "stray.safetensors", json, 4);
    const dfly = "{\"d\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,16]}}";
    try writeShard(tmp.dir, "dfly.safetensors", dfly, 16);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var pack = try readPackHeaders(io, testing.allocator, path, &.{"dfly.safetensors"}, null);
    defer pack.deinit();
    try testing.expectEqual(@as(usize, 2), pack.headers.len);
    try testing.expectEqualStrings("model-1.safetensors", pack.headers[0].shard);
    try testing.expectEqualStrings(json, pack.headers[0].json);
    try testing.expectEqual(@as(u64, 4 + 16), try residentTensorBytes(testing.allocator, &pack, .{}));
}

test "readPackHeaders: a file the index or the plugin names that is missing is an error, by name" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try writeShard(tmp.dir, "model-1.safetensors", "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\",\"x\":\"model-2.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var diag: Diag = .{};
    try testing.expectError(error.MissingShard, readPackHeaders(io, testing.allocator, path, &.{}, &diag));
    try testing.expectEqualStrings("model-2.safetensors", diag.name());
    // A drafter file the plugin lists and the pack lacks.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\"}}" });
    try testing.expectError(error.MissingShard, readPackHeaders(io, testing.allocator, path, &.{"dfly.safetensors"}, &diag));
    try testing.expectEqualStrings("dfly.safetensors", diag.name());
}

test "PackVisitor: each kept tensor with its stored dtype, element count and rounded bytes; a missing file refused by name" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // An F16 router and a BF16 projection the kit tells apart, and a 20,480 B f32 tensor at two pages.
    try writeShard(tmp.dir, "model.safetensors", "{\"router\":{\"dtype\":\"F16\",\"shape\":[4,2],\"data_offsets\":[0,16]},\"proj\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[16,32]},\"big\":{\"dtype\":\"F32\",\"shape\":[5120],\"data_offsets\":[32,20512]}}", 0);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var pv: PackVisitor = .{ .io = io, .gpa = testing.allocator, .model_dir = path };
    const v = pv.visitor();
    const Seen = struct {
        n: usize = 0,
        f16: u64 = 0,
        bf16: u64 = 0,
        bytes: u64 = 0,
        fn each(user: ?*anyopaque, t: *const abi.StoredTensor) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(user.?));
            self.n += 1;
            if (std.mem.eql(u8, t.dtype.slice(), "F16")) self.f16 += t.elements;
            if (std.mem.eql(u8, t.dtype.slice(), "BF16")) self.bf16 += t.elements;
            self.bytes += t.bytes;
            return true;
        }
    };
    var seen: Seen = .{};
    try testing.expect(v.visit(v.ctx, .{}, &seen, &Seen.each).isOk());
    try testing.expectEqual(@as(usize, 3), seen.n);
    try testing.expectEqual(@as(u64, 8), seen.f16);
    try testing.expectEqual(@as(u64, 8), seen.bf16);
    try testing.expectEqual(@as(u64, 16 + 16 + 32_768), seen.bytes);
    // A file the plugin lists that is not there: refused, naming it.
    const extra = [_]abi.Str{abi.Str.of("dfly.safetensors")};
    const bad = v.visit(v.ctx, .of(&extra), &seen, &Seen.each);
    try testing.expect(!bad.isOk());
    try testing.expect(std.mem.indexOf(u8, bad.why.slice(), "dfly.safetensors") != null);
}
