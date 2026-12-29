//! Generator executable for `zig build routes-json` and golden-file sync test.

const std = @import("std");
const routes = @import("routes");

pub fn main(init: std.process.Init) !void {
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer it.deinit();
    _ = it.skip();
    const out_path = it.next() orelse std.process.fatal("usage: routes-json-gen <output path>", .{});
    const bytes = try routes.renderConsoleJson(init.gpa);
    defer init.gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = out_path, .data = bytes });
}

test "app-web/src/lib/core/routes.json matches routes.zig (run `zig build routes-json` on drift)" {
    const a = std.testing.allocator;
    const expected = try routes.renderConsoleJson(a);
    defer a.free(expected);
    const committed = @embedFile("console_routes_json");
    if (!std.mem.eql(u8, expected, committed)) {
        std.debug.print("app-web/src/lib/core/routes.json is out of date: run `zig build routes-json`\n", .{});
        return error.RoutesJsonOutOfDate;
    }
}
