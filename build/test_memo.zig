//! Local success stamps. Each name has one slot, so edits replace stale entries.
const std = @import("std");
const Str = []const u8;
const Hash = std.crypto.hash.sha2.Sha256;
const Dir = std.Io.Dir;

var inputs: Str = "";
var dir: ?Dir = null;
const io = std.Io.Threaded.global_single_threaded.io();

pub fn init(manifest: Str) void {
    dir = Dir.cwd().createDirPathOpen(io, ".zig-cache/test-results", .{}) catch return;
    inputs = manifest;
}

pub fn scope(name: Str, kernel: bool) ?Str {
    var lines = std.mem.tokenizeScalar(u8, inputs, ',');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, ':');
        if (!std.mem.eql(u8, fields.first(), name)) continue;
        const all = fields.next() orelse return null;
        return if (kernel) fields.next() else all;
    }
    return null;
}

pub const Stamp = struct {
    path: [32]u8,
    digest: [32]u8,

    fn hit(s: Stamp, root: Dir, i: std.Io) bool {
        var buf: [33]u8 = undefined;
        const data = root.readFile(i, &s.path, &buf) catch return false;
        return std.mem.eql(u8, &s.digest, data);
    }

    fn save(s: Stamp, root: Dir, i: std.Io) void {
        root.writeFile(i, .{ .sub_path = &s.path, .data = &s.digest }) catch {};
    }

    pub fn cached(s: Stamp) bool {
        return s.hit(dir orelse return false, io);
    }
    pub fn passed(s: Stamp) void {
        s.save(dir orelse return, io);
    }
};

pub fn stamp(key: Str, parts: []const Str) Stamp {
    var h = Hash.init(.{});
    for (parts) |part| {
        h.update(std.mem.asBytes(&part.len));
        h.update(part);
    }
    var id = h;
    const name = id.finalResult();
    h.update(key);
    return .{ .path = std.fmt.bytesToHex(name[0..16].*, .lower), .digest = h.finalResult() };
}

pub fn plugin(test_name: Str) ?Stamp {
    const tail = std.mem.cutPrefix(u8, test_name, "plugins.") orelse return null;
    const name = tail[0 .. std.mem.indexOfScalar(u8, tail, '.') orelse return null];
    if (std.mem.indexOf(u8, tail, ".sharded: ") != null) return null;
    return stamp(scope(name, false) orelse return null, &.{ "test", test_name });
}

var pending: std.ArrayList(Stamp) = .empty;

pub fn deferPass(s: Stamp) !void {
    try pending.append(std.heap.page_allocator, s);
}

pub fn finish(clean: bool) void {
    if (clean) for (pending.items) |s| s.passed();
    pending.clearAndFree(std.heap.page_allocator);
}

test "test memo needs an exact match and refuses partial writes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const test_io = std.testing.io;
    const a = stamp("first", &.{ "plugin", "case" });
    const b = stamp("second", &.{ "plugin", "case" });
    try std.testing.expect(!a.hit(tmp.dir, test_io));
    a.save(tmp.dir, test_io);
    try std.testing.expect(a.hit(tmp.dir, test_io));
    try std.testing.expect(!b.hit(tmp.dir, test_io));
    try tmp.dir.writeFile(test_io, .{ .sub_path = &a.path, .data = a.digest[0..4] });
    try std.testing.expect(!a.hit(tmp.dir, test_io));
}

test "test memo separates kernel source, header, seed and scope" {
    const a = stamp("sdk", &.{ "foo", "bar", "12" });
    try std.testing.expect(!std.meta.eql(a, stamp("sdk", &.{ "fo", "obar", "12" })));
    try std.testing.expect(!std.meta.eql(a, stamp("sdk", &.{ "foo", "bar", "13" })));
    try std.testing.expect(!std.meta.eql(a, stamp("plugin", &.{ "foo", "bar", "12" })));
}

test "test memo publishes pending kernel results only for a clean test" {
    defer {
        dir = null;
        inputs = "";
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    dir = tmp.dir;
    inputs = ":base:sdk,p:one:two,";
    const k = stamp(scope("p", true).?, &.{ "kernel", "id" });
    try deferPass(k);
    finish(false);
    try std.testing.expect(!k.cached());
    try deferPass(k);
    finish(true);
    try std.testing.expect(k.cached());
    try std.testing.expect(plugin("plugins.p.test.sharded: shared") == null);
    try std.testing.expect(plugin("plugins.p.test.case") != null);
    try std.testing.expect(plugin("plugins.registry.test.all") == null);
}
