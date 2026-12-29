//! A safetensors file, read as f32 on the caller's thread with no MLX: voices load beside the inference thread.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Str = []const u8;

pub const Tensor = struct {
    /// `rank` sizes, then ones.
    shape: [3]usize = @splat(1),
    rank: usize,
    dtype: Dtype = .F32,
    raw: Str,

    const Dtype = enum { F32, F16, BF16 };
    pub fn len(t: Tensor) usize {
        return t.shape[0] * t.shape[1] * t.shape[2];
    }
    pub fn at(t: Tensor, i: usize) f32 {
        return switch (t.dtype) {
            .F32 => @bitCast(std.mem.readInt(u32, t.raw[4 * i ..][0..4], .little)),
            .BF16 => @bitCast(@as(u32, std.mem.readInt(u16, t.raw[2 * i ..][0..2], .little)) << 16),
            .F16 => @as(f16, @bitCast(std.mem.readInt(u16, t.raw[2 * i ..][0..2], .little))),
        };
    }
    pub fn read(t: Tensor, a: Allocator) ![]f32 {
        const out = try a.alloc(f32, t.len());
        for (out, 0..) |*v, i| v.* = t.at(i);
        return out;
    }
};

/// Views into the file's bytes, which live in the caller's arena.
pub const Tensors = struct {
    map: std.StringHashMapUnmanaged(Tensor) = .empty,

    /// `rename` maps a file's tensor name to the one it is stored under, allocated from `a` when it differs.
    pub fn open(a: Allocator, io: std.Io, dir: std.Io.Dir, rel: Str, comptime rename: ?fn (Allocator, Str) error{OutOfMemory}!Str) !Tensors {
        return parse(a, try dir.readFileAlloc(io, rel, a, .limited(2 << 30)), rename);
    }

    fn parse(a: Allocator, file: Str, comptime rename: ?fn (Allocator, Str) error{OutOfMemory}!Str) !Tensors {
        if (file.len < 8) return error.BadWeight;
        const len = std.mem.readInt(u64, file[0..8], .little);
        if (len > @min(file.len - 8, 16 << 20)) return error.BadWeight;
        const body = file[8 + @as(usize, @intCast(len)) ..];
        const Entry = struct { dtype: Tensor.Dtype, shape: []const usize, data_offsets: [2]usize };
        const doc = std.json.parseFromSliceLeaky(std.json.Value, a, file[8..][0..@intCast(len)], .{ .allocate = .alloc_always }) catch return error.BadWeight;
        if (doc != .object) return error.BadWeight;
        var self: Tensors = .{};
        var it = doc.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            const e = std.json.parseFromValueLeaky(Entry, a, kv.value_ptr.*, .{}) catch return error.BadWeight;
            if (e.shape.len > 3 or e.data_offsets[0] > e.data_offsets[1] or e.data_offsets[1] > body.len) return error.BadWeight;
            var t = Tensor{ .rank = e.shape.len, .dtype = e.dtype, .raw = body[e.data_offsets[0]..e.data_offsets[1]] };
            var n: usize = 1;
            for (e.shape, t.shape[0..e.shape.len]) |d, *s| {
                s.* = d;
                n = std.math.mul(usize, n, d) catch return error.BadWeight;
            }
            if (n == 0 or t.raw.len % n != 0 or t.raw.len / n != @as(usize, if (e.dtype == .F32) 4 else 2)) return error.BadWeight;
            const slot = try self.map.getOrPut(a, if (rename) |f| try f(a, kv.key_ptr.*) else kv.key_ptr.*);
            if (slot.found_existing) return error.BadWeight;
            slot.value_ptr.* = t;
        }
        return self;
    }
};

test "phonon: a safetensors file reads as f32, and a bad header is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = struct {
        fn of(al: Allocator, header: Str, data: Str) !Str {
            const n: [8]u8 = @bitCast(@as(u64, header.len));
            return std.mem.concat(al, u8, &.{ &n, header, data });
        }
    }.of;
    const data = [_]u8{ 0, 0, 0xc0, 0x3f, 0xc0, 0x3f, 0, 0xc0, 0, 0x3e }; // 1.5, then bf16 1.5 and -2, then f16 1.5
    const good =
        \\{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2,1],"data_offsets":[4,8]},"c":{"dtype":"F16","shape":[],"data_offsets":[8,10]}}
    ;
    const t = try Tensors.parse(a, try file(a, good, &data), null);
    try std.testing.expectEqualSlices(f32, &.{1.5}, try t.map.get("a").?.read(a));
    try std.testing.expectEqualSlices(f32, &.{ 1.5, -2 }, try t.map.get("b").?.read(a));
    try std.testing.expectEqual([3]usize{ 2, 1, 1 }, t.map.get("b").?.shape);
    try std.testing.expectEqualSlices(f32, &.{1.5}, try t.map.get("c").?.read(a));
    for ([_]Str{
        "[]",
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,400]}}",
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}",
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
        "{\"a\":{\"dtype\":\"I8\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[9223372036854775807,9],\"data_offsets\":[0,4]}}",
    }) |bad| try std.testing.expectError(error.BadWeight, Tensors.parse(a, try file(a, bad, &data), null));
    try std.testing.expectError(error.BadWeight, Tensors.parse(a, "\xff\xff\xff\xff\xff\xff\xff\xff{}", null));
}
