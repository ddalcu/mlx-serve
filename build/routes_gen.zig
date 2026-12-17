//! Generator executable for `zig build routes-json`: writes `app-web/src/lib/core/routes.json`.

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
