//! The Linux plugin loader without the server graph, which requires staged MLX and llama.cpp.

const std = @import("std");

pub fn build(b: *std.Build) void {
    _ = @import("build/plugins.zig").generate(b, true);
    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/plugin_trust_tests.zig"),
            .target = b.standardTargetOptions(.{}),
            .optimize = b.standardOptimizeOption(.{}),
            .strip = true,
            .link_libc = true,
        }),
        .filters = &.{ "outside plugins:", "abi dylib: option names", "plugin install:" },
    });
    tests.root_module.addImport("server_root", tests.root_module);
    tests.root_module.addImport("mlx_stamp", @import("build/config.zig").mlxStampModule(b, "lib/mlx/.version"));
    @import("build/linux.zig").exportPluginSymbols(b, tests);
    b.getInstallStep().dependOn(&b.addInstallFile(tests.getEmittedBin(), "bin/plugin-trust").step);
}
