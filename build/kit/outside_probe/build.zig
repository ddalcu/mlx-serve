//! Builds the outside probe from the staged kit: `zig build` writes zig-out/lib/lib_outside_probe.dylib;
//! `zig build gpu-test -Dmlx-lib=<dir>` runs `host_test.zig` as a plugin's own test executable (`testHost`).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const kit_build = @import("mlx_serve_kit");
    const lib = kit_build.plugin(b, .{ .name = "_outside_probe" });
    const run = b.step("gpu-test", "Run host_test.zig on the Metal device: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        run.dependOn(&b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    const root = lib.root_module.import_table.get("plugin").?;
    const mod = b.createModule(.{
        .root_source_file = b.path("host_test.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    kit_build.testHost(b, mod, mlx_lib);
    run.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "host-test", .root_module = mod })).step);
}
