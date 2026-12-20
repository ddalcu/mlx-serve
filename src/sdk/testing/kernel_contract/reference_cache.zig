//! Only deterministic shape references from a content-addressed Zig test binary are reusable.
const std = @import("std");
const metal = @import("metal.zig");
const spec = @import("spec.zig");
const io = std.testing.io;
const Hash = std.crypto.hash.Blake3;
const Key = [32]u8;
const Dir = std.Io.Dir;

fn checksum(key: Key, data: []const u8) Key {
    var sum: Key = undefined;
    Hash.hash(data, &sum, .{ .key = key });
    return sum;
}

pub fn read(dir: Dir, path: []const u8, key: Key, buf: []f64) bool {
    const f = dir.openFile(io, path, .{}) catch return false;
    defer f.close(io);
    const data = std.mem.sliceAsBytes(buf);
    var sum: Key = undefined;
    if ((f.length(io) catch return false) != data.len + sum.len) return false;
    if ((f.readPositionalAll(io, &sum, 0) catch return false) != sum.len) return false;
    if ((f.readPositionalAll(io, data, sum.len) catch return false) != data.len) return false;
    return std.mem.eql(u8, &sum, &checksum(key, data));
}

pub fn write(dir: Dir, path: []const u8, key: Key, buf: []const f64) !void {
    const f = try dir.createFile(io, path, .{});
    defer f.close(io);
    const data = std.mem.sliceAsBytes(buf);
    try f.writeStreamingAll(io, &checksum(key, data));
    try f.writeStreamingAll(io, data);
}

pub fn reference(k: anytype, shape: spec.Shape, seed: u64, buf: []f64) !void {
    const n = buf.len / 2;
    if (!@import("builtin").is_test or shape.rows * shape.n * shape.k < 1024 * 1024 or buf.len > 128 * 1024 or k.control != null)
        return k.vt.reference(k.ctx, buf[0..n], buf[n..]);
    var exe: [std.fs.max_path_bytes]u8 = undefined;
    const len = std.process.executablePath(io, &exe) catch 0;
    if (std.mem.indexOf(u8, exe[0..len], "/.zig-cache/o/") == null)
        return k.vt.reference(k.ctx, buf[0..n], buf[n..]);

    const dir = Dir.cwd().createDirPathOpen(io, ".zig-cache/contract-refs", .{}) catch
        return k.vt.reference(k.ctx, buf[0..n], buf[n..]);
    defer dir.close(io);
    var hash = Hash.init(.{});
    hash.update(k.spec.name);
    hash.update(std.mem.asBytes(&shape));
    hash.update(std.mem.asBytes(&seed));
    var id: [16]u8 = undefined;
    hash.final(&id);
    const path = std.fmt.bytesToHex(id, .lower);
    hash.update(exe[0..len]);
    for (k.vt.rig(k.ctx).ins.items) |in| {
        const data = try metal.bytes(in.parent);
        hash.update(std.mem.asBytes(&data.len));
        hash.update(data);
    }
    var key: Key = undefined;
    hash.final(&key);
    if (read(dir, &path, key, buf)) return;
    try k.vt.reference(k.ctx, buf[0..n], buf[n..]);
    write(dir, &path, key, buf) catch {};
}

test "contract fast path rejects stale and damaged reference entries" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const a = [_]f64{ 1, 2, 3, 4 };
    var b: [4]f64 = undefined;
    const key: [32]u8 = @splat(9);
    try std.testing.expect(!read(tmp.dir, "ref", key, &b));
    try write(tmp.dir, "ref", key, &a);
    try std.testing.expect(read(tmp.dir, "ref", key, &b));
    try std.testing.expectEqualSlices(f64, &a, &b);
    try std.testing.expect(!read(tmp.dir, "ref", @splat(0), &b));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ref", .data = &@as([64]u8, @splat(0)) });
    try std.testing.expect(!read(tmp.dir, "ref", key, &b));
}
