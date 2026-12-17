//! The mlx-serve plugin kit. A plugin is a folder holding `plugin.zig` and `config.zig` (the same root contract as
//! a built-in plugin: `plugin`, `table`, `config`, `conformanceFixture`), a `build.zig.zon` naming this kit as the
//! dependency `mlx_serve_kit`, and a `build.zig` calling `plugin` (`mlx-serve plugin new` writes all four).
//!
//! The plugin imports `mlx_serve` (the ABI tables and the MLX-free SDK) and `mlx_c` (mlx-c's headers). It links no
//! MLX: mlx-c's symbols resolve to the server's own libmlxc when the server loads the dylib, so one MLX runs in the
//! process and the manifest's MLX pin (`mlx.version`) must equal the server's.

const std = @import("std");

pub fn build(b: *std.Build) void {
    _ = b;
}

pub const Options = struct {
    /// The plugin's name: its folder's, its declaration's, and the dylib's (`lib<name>.dylib`).
    name: []const u8,
};

/// Adds the plugin's dylib (installed to `lib/`) and a `test` step over its MLX-free `config.zig`.
pub fn plugin(b: *std.Build, opts: Options) *std.Build.Step.Compile {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const kit = b.dependency("mlx_serve_kit", .{});
    const mlx_serve = kitModule(b, kit, target, optimize);
    const tc = b.addTranslateC(.{ .root_source_file = kit.path("include/mlx/c/mlx.h"), .target = target, .optimize = optimize });
    tc.addIncludePath(kit.path("include"));
    const imports: []const std.Build.Module.Import = &.{
        .{ .name = "mlx_serve", .module = mlx_serve },
        .{ .name = "mlx_c", .module = tc.createModule() },
    };
    const root_mod = b.createModule(.{ .root_source_file = b.path("plugin.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = imports });

    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(kit.path("mlx.version"), "mlx.version");
    // The marker binds every host `Shared` the dylib reaches to the server's one storage (`sdk/util/shared.zig`), by
    // name at load: a cell the server lacks refuses the dylib.
    const entry = wf.add("dylib.zig",
        \\comptime {
        \\    @import("mlx_serve").dylib.exportManifest(@import("plugin"), @embedFile("mlx.version"));
        \\}
        \\pub const mlx_serve_unit = true;
        \\
    );
    const lib = b.addLibrary(.{ .name = opts.name, .linkage = .dynamic, .root_module = b.createModule(.{
        .root_source_file = entry,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "mlx_serve", .module = mlx_serve }, .{ .name = "plugin", .module = root_mod } },
    }) });
    // mlx-c resolves at load, against the server's libmlxc: never a second MLX in the process.
    lib.linker_allow_shlib_undefined = true;
    b.installArtifact(lib);
    if (target.result.os.tag == .macos) b.getInstallStep().dependOn(&serverSymbolGuard(b, lib, opts.name).step);

    const tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("config.zig"), .target = target, .optimize = optimize, .imports = imports }) });
    b.step("test", "Run the plugin's MLX-free tests").dependOn(&b.addRunArtifact(tests).step);
    return lib;
}

/// `kit.streamed`'s read pool (pthreads, pread into slot rows: `src/sdk/weights/streamed/csrc/`) compiled into `m`, the
/// module of a plugin that streams its bank over the kit's stream. The stream reaches MLX's internals (events, aliases)
/// through the process's `HostGpu` table. `inject`: the pool's scripted faults (a test build's).
pub fn streamSources(b: *std.Build, m: *std.Build.Module, inject: bool) void {
    const kit = b.dependency("mlx_serve_kit", .{});
    const csrc = "src/sdk/weights/streamed/csrc";
    const flags: []const []const u8 = &.{ "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread" };
    m.addCSourceFile(.{ .file = kit.path(csrc ++ "/q3_lookahead4_exl3.c"), .flags = if (inject) flags ++ &[_][]const u8{"-DQ3LD_INJECT"} else flags });
    m.addIncludePath(kit.path(csrc));
}

/// `m`, the root of a plugin's own test executable, made a process that runs plugin code as the server does: linked to
/// the server's MLX at `mlx_lib` (the directory holding its libmlx.dylib and libmlxc.dylib, refused by name unless its
/// stage is the kit's MLX pin) with the server's MLX shims compiled in, which the process's `Host` table
/// (`sdk/host_process.zig`, built on the first `Host.process()`) serves.
pub fn testHost(b: *std.Build, m: *std.Build.Module, mlx_lib: []const u8) void {
    const kit = b.dependency("mlx_serve_kit", .{});
    checkMlxPin(b, kit, mlx_lib);
    hostShims(kit, m);
    m.addLibraryPath(.{ .cwd_relative = mlx_lib });
    m.addRPath(.{ .cwd_relative = mlx_lib });
    m.linkSystemLibrary("mlxc", .{});
    m.linkSystemLibrary("mlx", .{});
    if (m.resolved_target.?.result.os.tag != .macos) return;
    // The server's process links these; a test executable links them itself.
    for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |f| m.linkFramework(f, .{});
}

/// The server's MLX shims (`HostGpu`'s one implementation over MLX's private headers, which the kit stages at its pin).
fn hostShims(kit: *std.Build.Dependency, m: *std.Build.Module) void {
    if (m.resolved_target.?.result.os.tag != .macos) return;
    const csrc = "src/sdk/weights/streamed/csrc";
    const cxx: []const []const u8 = &.{ "-std=c++20", "-O2", "-D_METAL_", "-DACCELERATE_NEW_LAPACK", "-fno-sanitize=all", "-Wall", "-Wno-unused-parameter", "-Wno-deprecated-declarations" };
    m.addCSourceFile(.{ .file = kit.path(csrc ++ "/mlx_event_shim.cpp"), .flags = cxx });
    m.addCSourceFile(.{ .file = kit.path(csrc ++ "/mlx_alloc_shim.cpp"), .flags = cxx });
    m.addCSourceFile(.{ .file = kit.path(csrc ++ "/q3_event_shim.mm"), .flags = &.{ "-O2", "-Wall", "-Wextra", "-Werror", "-fno-objc-arc" } });
    m.addIncludePath(kit.path(csrc));
    m.addIncludePath(kit.path("include"));
    m.addIncludePath(kit.path("include/metal_cpp"));
    m.link_libcpp = true;
}

/// The MLX stage `mlx_lib` sits in (`<stage>/lib`, its stamp `<stage>/.version`) must be the kit's pin: the shims bind
/// MLX's internals as the kit's headers lay them out.
fn checkMlxPin(b: *std.Build, kit: *std.Build.Dependency, mlx_lib: []const u8) void {
    const io = b.graph.io;
    const pin = kit.builder.root.root_dir.handle.readFileAlloc(io, "mlx.version", b.allocator, .limited(256)) catch |e|
        std.process.fatal("the kit's MLX pin (mlx.version): {t}", .{e});
    const stamp_path = b.pathJoin(&.{ mlx_lib, "..", ".version" });
    const stamp = std.Io.Dir.cwd().readFileAlloc(io, stamp_path, b.allocator, .limited(256)) catch |e|
        std.process.fatal("-Dmlx-lib={s}: no MLX stage stamp at {s} ({t}); the kit cannot check it against its pin", .{ mlx_lib, stamp_path, e });
    const want = std.mem.trim(u8, pin, " \n");
    const got = std.mem.trim(u8, stamp, " \n");
    if (!std.mem.eql(u8, want, got)) std.process.fatal("-Dmlx-lib={s}: its MLX ({s}) is not the kit's pin ({s})", .{ mlx_lib, got, want });
}

/// The C names of the server's MLX shims: a plugin reaches them only through `HostGpu`, so a dylib that defines or
/// imports one is refused at build.
pub const server_symbols = "^_(dsv41ev_|dsv41_alloc_|dsv41_row_qmv|dsv41_command_buffer_limits|mlxlc_|q3ld_mtl_signal|mimo_gpu_addresses|msv_ane_)";

/// Fails the build naming each server shim symbol `lib` defines or imports.
fn serverSymbolGuard(b: *std.Build, lib: *std.Build.Step.Compile, name: []const u8) *std.Build.Step.Run {
    const run = b.addSystemCommand(&.{ "/bin/sh", "-c",
        \\out=$(nm -gj "$1") || exit 2
        \\bad=$(printf '%s\n' "$out" | grep -E "$2")
        \\[ -z "$bad" ] && exit 0
        \\echo "lib$3.dylib reaches the server's MLX shims by name, not through the Host table:" $bad >&2
        \\exit 1
    , "server-symbol-guard" });
    run.addArtifactArg(lib);
    run.addArgs(&.{ server_symbols, name });
    run.expectExitCode(0);
    return run;
}

/// The kit's one Zig module, `mlx_serve`, with the `mlx_steel_sources` module `kit.blocks.qmm` embeds.
fn kitModule(b: *std.Build, kit: *std.Build.Dependency, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const steel = b.createModule(.{ .root_source_file = kit.path("lib/mlx_steel_sources.zig"), .target = target, .optimize = optimize });
    return b.createModule(.{
        .root_source_file = kit.path("src/kit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "mlx_steel_sources", .module = steel }},
    });
}

/// Builds an object compiled from the build folder's `check.zig` over the kit (`checks/blocks`): the kit's own proof that
/// every public function of `kit.blocks` builds from what the kit ships, every header `mlx_steel_sources` embeds is
/// staged, and the server's MLX shims (`testHost`) compile from the staged headers.
pub fn blocksCheck(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const kit = b.dependency("mlx_serve_kit", .{});
    const mlx_serve = kitModule(b, kit, target, optimize);
    const obj = b.addObject(.{ .name = "blocks_check", .root_module = b.createModule(.{
        .root_source_file = b.path("check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_steel_sources", .module = mlx_serve.import_table.get("mlx_steel_sources").? },
        },
    }) });
    hostShims(kit, obj.root_module);
    b.getInstallStep().dependOn(&obj.step);
}
