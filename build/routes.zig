//! `zig build routes-json` — generates `app-web/src/lib/core/routes.json` from
//! `src/host/http/routes.zig` on demand (never during configure).

const std = @import("std");

pub fn add(b: *std.Build) void {
    const routes_mod = b.createModule(.{
        .root_source_file = b.path("src/host/http/routes.zig"),
        .target = b.graph.host,
    });
    const gen = b.addExecutable(.{
        .name = "routes-json-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("build/routes_gen.zig"),
            .target = b.graph.host,
            .imports = &.{.{ .name = "routes", .module = routes_mod }},
        }),
    });
    const run = b.addRunArtifact(gen);
    const generated = run.addOutputFileArg("routes.json");
    const upd = b.addUpdateSourceFiles();
    upd.addCopyFileToSource(generated, "app-web/src/lib/core/routes.json");
    const top = b.step("routes-json", "Generate app-web/src/lib/core/routes.json from src/host/http/routes.zig");
    top.dependOn(&upd.step);
}
