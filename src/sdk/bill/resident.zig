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

/// Reads the safetensors headers of the shards `model_dir`'s index names (every `*.safetensors` without one).
pub fn readPackHeaders(io: std.Io, gpa: std.mem.Allocator, model_dir: []const u8) !PackHeaders {
    var out: PackHeaders = .{ .arena = .init(gpa) };
    errdefer out.deinit();
    const a = out.arena.allocator();
    var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
    defer dir.close(io);
    var referenced = weights_resident.indexShardSet(io, dir);
    defer if (referenced) |*r| weights_resident.freeShardSet(r);
    out.owners = weights_load.indexOwners(io, a, dir);
    var list: std.ArrayList(Header) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (referenced) |r| if (!r.contains(entry.name)) continue;
        var file = try dir.openFile(io, entry.name, .{});
        defer file.close(io);
        var rbuf: [8192]u8 = undefined;
        var rs = file.reader(io, &rbuf);
        const len = try rs.interface.takeInt(u64, .little);
        if (len > max_header_bytes) return error.InvalidSafetensorsHeader;
        const json = try rs.interface.readAlloc(a, @intCast(len));
        try list.append(a, .{ .shard = try a.dupe(u8, entry.name), .json = json });
    }
    out.headers = try list.toOwnedSlice(a);
    return out;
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

/// The bytes the tensors `keep` keeps hold once loaded: each tensor in the shard the index gives it, one buffer at
/// MLX's allocation size (`mlxAllocBytes`). A header that is not a safetensors header is refused by name.
pub fn residentTensorBytes(a: std.mem.Allocator, pack: *const PackHeaders, keep: Keep) !u64 {
    var total: u64 = 0;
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
            const offs = e.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
            if (offs != .array or offs.array.items.len != 2 or offs.array.items[0] != .integer or offs.array.items[1] != .integer) return error.InvalidSafetensorsHeader;
            const lo = offs.array.items[0].integer;
            const hi = offs.array.items[1].integer;
            if (lo < 0 or hi < lo) return error.InvalidSafetensorsHeader;
            total +|= mlxAllocBytes(@intCast(hi - lo));
        }
    }
    return total;
}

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

test "readPackHeaders: the index's shards only, each header read whole" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const json = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    for ([_][]const u8{ "model-1.safetensors", "stray.safetensors" }) |name| {
        var buf: [8 + json.len + 4]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], json.len, .little);
        @memcpy(buf[8..][0..json.len], json);
        @memset(buf[8 + json.len ..], 0);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &buf });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model-1.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var pack = try readPackHeaders(io, testing.allocator, path);
    defer pack.deinit();
    try testing.expectEqual(@as(usize, 1), pack.headers.len);
    try testing.expectEqualStrings("model-1.safetensors", pack.headers[0].shard);
    try testing.expectEqualStrings(json, pack.headers[0].json);
    try testing.expectEqual(@as(u64, 4), try residentTensorBytes(testing.allocator, &pack, .{}));
}
