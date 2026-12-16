//! Linux loader and manifest tests, linked with libc alone.

const std = @import("std");
const testing = std.testing;
const loader = @import("host/plugins/loader.zig");
const linux = @import("host/plugins/linux.zig");
const env = @import("env.zig");

pub const http_routes = @import("host/http/router.zig");

test {
    @import("shared_all.zig").keep();
}

test "outside plugins: discovery cannot fall back to the working directory" {
    for ([_]?[*:0]const u8{ null, "", "." }) |home| {
        const saved = env.override(.HOME, home);
        defer saved.restore();
        try testing.expectError(error.NoHome, loader.homePath(testing.allocator, "plugins"));
    }
}

test "outside plugins: a system file is valid only as an explicit source" {
    if (std.c.getuid() == 0) return error.SkipZigTest;
    const path = "/etc/passwd";
    const file = try linux.openFile(testing.allocator, .cwd(), path, .source);
    defer file.close(testing.io);
    try testing.expectError(error.NotOwner, linux.openFile(testing.allocator, .cwd(), path, .installed));
}

test "outside plugins: settings, receipts and libraries reject writable files, links and pipes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.setPermissions(io, .fromMode(0o700));
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const settings = try std.fs.path.join(a, &.{ dir, "plugins.json" });
    try tmp.dir.symLink(io, ".", "plugins", .{ .is_directory = true });
    const link = try loader.loadDir(io, a, try std.fs.path.join(a, &.{ dir, "plugins" }), .{ .enabled = true }, "pin");
    try testing.expectEqual(1, link.refused.items.len);
    try testing.expect(std.mem.indexOf(u8, link.refused.items[0].why, "symlink") != null);
    try tmp.dir.writeFile(io, .{ .sub_path = "safe", .data = "{\"name\":\"toy\",\"kind\":\"model\",\"sha256\":\"00\"}", .flags = .{ .permissions = .fromMode(0o600) } });
    try tmp.dir.hardLink("safe", tmp.dir, "toy.json", io, .{});
    try tmp.dir.hardLink("safe", tmp.dir, "toy.so", io, .{});
    for ([_]struct { err: anyerror, why: []const u8 }{
        .{ .err = error.UnsafeMode, .why = "chmod go-w" },
        .{ .err = error.SymLinkLoop, .why = "symlink" },
        .{ .err = error.NotRegular, .why = "regular" },
    }) |case| {
        for ([_][:0]const u8{ "plugins.json", "toy.so", "toy.json" }) |name| {
            const config = std.mem.eql(u8, name, "plugins.json");
            if (!config) try tmp.dir.deleteFile(io, name);
            switch (case.err) {
                error.UnsafeMode => {
                    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{}" });
                    try tmp.dir.setFilePermissions(io, name, .fromMode(0o664), .{});
                },
                error.SymLinkLoop => try tmp.dir.symLink(io, "safe", name, .{}),
                else => try testing.expectEqual(0, std.os.linux.mknodat(tmp.dir.handle, name, std.posix.S.IFIFO | 0o600, 0)),
            }
            if (config) {
                try testing.expectError(case.err, loader.readSettings(io, a, settings));
                if (case.err == error.UnsafeMode) try testing.expect(std.mem.endsWith(u8, linux.reason(case.err, .settings), "chmod go-w ~/.mlx-serve/plugins.json"));
            } else {
                const set = try loader.loadDir(io, a, dir, .{ .enabled = true }, "pin");
                try testing.expectEqual(1, set.refused.items.len);
                try testing.expect(std.mem.indexOf(u8, set.refused.items[0].why, case.why) != null);
                if (case.err == error.NotRegular) {
                    try testing.expectError(error.NotRegular, linux.openFile(a, tmp.dir, name, .source));
                } else {
                    const src = try linux.openFile(a, tmp.dir, name, .source);
                    src.close(io);
                }
            }
            try tmp.dir.deleteFile(io, name);
            if (!config) try tmp.dir.hardLink("safe", tmp.dir, name, io, .{});
        }
    }
}
