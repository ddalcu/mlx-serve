//! Configure-time facts every graph reads: the version stamps and engine pins checked into the tree, the macOS SDK the
//! macOS graph links, and the checks that a staged dependency is there before anything compiles.

const std = @import("std");

/// Where the macOS graph finds the SDK's frameworks.
pub const Host = struct {
    /// The macOS SDK's frameworks dir: setting any non-default target field disables Zig's native SDK detection.
    frameworks: ?[]const u8,

    /// Resolves the SDK, and on a macOS target checks the staged mlx before any step runs.
    pub fn init(b: *std.Build, target: std.Build.ResolvedTarget) Host {
        if (target.result.os.tag == .macos) verifyMlxStage(b);
        return .{ .frameworks = macosFrameworks(b, target) };
    }
};

fn macosFrameworks(b: *std.Build, target: std.Build.ResolvedTarget) ?[]const u8 {
    if (target.result.os.tag != .macos) return null;
    var code: u8 = undefined;
    const stdout = b.runAllowFail(
        &.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" },
        &code,
        .inherit,
    ) catch return null;
    const sdk = std.mem.trim(u8, stdout, " \n\r\t");
    if (sdk.len == 0) return null;
    return b.fmt("{s}/System/Library/Frameworks", .{sdk});
}

pub fn buildRootHandle(b: *std.Build) std.Io.Dir {
    return b.root.root_dir.handle;
}

/// The llama.cpp tag staged by scripts/fetch-llama.sh (it writes LLAMA_TAG to
/// `lib/llama/.version`). Read at configure time so a plain `zig build` reports
/// the real tag without app/build.sh having to pass `--llama-tag`. Returns null
/// (→ "unknown") when llama hasn't been fetched yet.
pub fn readLlamaTag(b: *std.Build) ?[]const u8 {
    const bytes = buildRootHandle(b).readFileAlloc(
        b.graph.io,
        "lib/llama/.version",
        b.allocator,
        .limited(256),
    ) catch return null;
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    return if (trimmed.len == 0) null else b.dupe(trimmed);
}

/// Benchmarks need to distinguish commits between releases. Report the revision
/// separately so API version fields and plugin kit filenames retain the release number.
pub const Version = struct {
    release: []const u8,
    // Null for a stamped build, empty for source without Git metadata.
    revision: ?[]const u8 = null,

    pub fn resolve(b: *std.Build) Version {
        if (b.option([]const u8, "version", "Version string")) |v| return .{ .release = v };

        // Git tags, HEAD and tracked edits can change between incremental builds.
        b.graph.poisonCache();
        const fallback = readAppVersion(b) orelse "0.0.0-dev";
        const root = buildRootHandle(b);
        // An unpacked source archive can itself be inside someone else's repository.
        root.access(b.graph.io, ".git", .{}) catch return .{ .release = fallback, .revision = "" };

        // Match scripts/dev-version.sh. Git's * also matches letters and extra dots,
        // so exclude those tags before Git chooses the nearest release.
        const opts: std.Build.RunOptions = .{ .cwd = .{ .dir = root }, .stderr_behavior = .ignore };
        const describe = b.runFallible(&.{
            "git",       "describe",
            "--tags",    "--long",
            "--always",  "--abbrev=12",
            "--match",   "v[0-9]*.[0-9]*.[0-9]*",
            "--exclude", "v*[!0-9.]*",
            "--exclude", "*.*.*.*",
        }, opts);
        const label = switch (describe) {
            .success => |out| std.mem.trim(u8, out, " \t\r\n"),
            else => return .{ .release = fallback, .revision = "" },
        };

        // build-mlx.sh patches the pinned submodules in place. A different pin still counts as an edit.
        const diff = b.runFallible(&.{ "git", "diff", "--quiet", "--ignore-submodules=dirty", "HEAD", "--" }, opts);
        const state: []const u8 = switch (diff) {
            .success => "",
            .bad_exit_code => |code| if (code == 1) "-dirty" else "-unknown",
            else => "-unknown",
        };

        return fromGitDescription(b.fmt("{s}{s}", .{ label, state }), fallback);
    }

    // --long gives vYY.M.N-<distance>-g<sha> even at a tag. Without a tag, --always gives just <sha>.
    fn fromGitDescription(description: []const u8, fallback: []const u8) Version {
        const tag_and_distance, const revision = std.mem.cut(u8, description, "-g") orelse
            return .{ .release = fallback, .revision = description };
        return .{ .release = std.mem.sliceTo(tag_and_distance[1..], '-'), .revision = revision };
    }

    pub fn addDisplay(self: Version, b: *std.Build, exe: *std.Build.Module) void {
        const opts = b.addOptions();
        opts.addOption([]const u8, "value", self.display(b));
        opts.addOption([]const u8, "revision", self.revision orelse "");
        exe.addOptions("cli_version", opts);
    }

    pub fn display(self: Version, b: *std.Build) []const u8 {
        const rev = self.revision orelse return self.release;
        if (rev.len == 0) return b.fmt("{s} (source)", .{self.release});
        return b.fmt("{s} (source {s})", .{ self.release, rev });
    }
};

/// Only the host reports the source revision. Keep it out of the engine and plugin object cache keys.
pub fn copyUnitImports(unit: *std.Build.Module, exe: *std.Build.Module, root: []const u8) void {
    var it = exe.import_table.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        if (std.mem.eql(u8, name, "cli_version") and !std.mem.eql(u8, root, "src/host_unit.zig")) continue;
        unit.addImport(name, if (e.value_ptr.* == exe) unit else e.value_ptr.*);
    }
}

/// The checked-in app/Info.plist supplies CFBundleShortVersionString as a fallback
/// when Git cannot identify a release tag. Packaging stamps only the bundle copy,
/// so the checked-in version can lag behind the latest release.
pub fn readAppVersion(b: *std.Build) ?[]const u8 {
    const bytes = buildRootHandle(b).readFileAlloc(
        b.graph.io,
        "app/Info.plist",
        b.allocator,
        .limited(64 * 1024),
    ) catch return null;
    const key = "<key>CFBundleShortVersionString</key>";
    const at = std.mem.indexOf(u8, bytes, key) orelse return null;
    const open = std.mem.indexOfPos(u8, bytes, at + key.len, "<string>") orelse return null;
    const start = open + "<string>".len;
    const end = std.mem.indexOfPos(u8, bytes, start, "</string>") orelse return null;
    const v = std.mem.trim(u8, bytes[start..end], " \t\r\n");
    return if (v.len > 0) b.dupe(v) else null;
}

/// The pinned mlx-c revision from lib/mlx/.version (written by
/// scripts/build-mlx.sh as "mlx=<sha> mlxc=<sha> target=<ver>"), surfaced in
/// `mlx-serve --version`. Returns null (→ "unknown") when not staged yet.
pub fn readMlxcPin(b: *std.Build) ?[]const u8 {
    const bytes = buildRootHandle(b).readFileAlloc(
        b.graph.io,
        "lib/mlx/.version",
        b.allocator,
        .limited(256),
    ) catch return null;
    var it = std.mem.tokenizeScalar(u8, std.mem.trim(u8, bytes, " \t\r\n"), ' ');
    while (it.next()) |tok| {
        if (std.mem.startsWith(u8, tok, "mlxc=")) return b.dupe(tok["mlxc=".len..]);
    }
    return null;
}

/// Module `mlx_stamp`: the staged MLX build's stamp (commits, patch inputs, CUDA arch) as
/// `bytes`, keying the CUDA kernel cache (`mlx.exportPtxCacheDir`); "" when nothing is staged.
/// Copied through the build graph: a configure-time read is cached, so a rebuilt MLX kept the old stamp.
pub fn mlxStampModule(b: *std.Build, stamp_path: []const u8) *std.Build.Module {
    const wf = b.addWriteFiles();
    const src = if (buildRootHandle(b).access(b.graph.io, stamp_path, .{})) |_| blk: {
        _ = wf.addCopyFile(b.path(stamp_path), "version");
        break :blk "pub const bytes = @embedFile(\"version\");\n";
    } else |_| "pub const bytes = \"\";\n";
    return b.createModule(.{ .root_source_file = wf.add("mlx_stamp.zig", src) });
}

/// Module `jinja_conformance`: every `src/fixtures/*.jinja` and every `src/fixtures/jinja_conformance/*.json`, embedded,
/// so a new template or a regenerated reference changes the test binary (a directory read at run time would not).
pub fn jinjaConformanceModule(b: *std.Build) *std.Build.Module {
    const wf = b.addWriteFiles();
    var src: std.ArrayList(u8) = .empty;
    src.appendSlice(b.allocator, "pub const Entry = struct { name: []const u8, bytes: []const u8 };\n") catch @panic("OOM");
    for ([_][2][]const u8{ .{ "templates", "src/fixtures" }, .{ "references", "src/fixtures/jinja_conformance" } }) |set| {
        const ext = if (std.mem.eql(u8, set[0], "templates")) ".jinja" else ".json";
        src.print(b.allocator, "pub const {s} = [_]Entry{{\n", .{set[0]}) catch @panic("OOM");
        for (sortedNames(fileNames(b, set[1], ext) catch &.{})) |name| {
            _ = wf.addCopyFile(b.path(b.fmt("{s}/{s}", .{ set[1], name })), b.fmt("{s}/{s}", .{ set[0], name }));
            src.print(b.allocator, "    .{{ .name = \"{s}\", .bytes = @embedFile(\"{s}/{s}\") }},\n", .{ name[0 .. name.len - ext.len], set[0], name }) catch @panic("OOM");
        }
        src.appendSlice(b.allocator, "};\n") catch @panic("OOM");
    }
    return b.createModule(.{ .root_source_file = wf.add("jinja_conformance.zig", src.items) });
}

fn fileNames(b: *std.Build, dir_path: []const u8, ext: []const u8) ![][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    var dir = try buildRootHandle(b).openDir(b.graph.io, dir_path, .{ .iterate = true });
    defer dir.close(b.graph.io);
    var it = dir.iterate();
    while (try it.next(b.graph.io)) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, ext)) names.append(b.allocator, b.dupe(e.name)) catch @panic("OOM");
    }
    return names.items;
}

fn sortedNames(names: [][]const u8) []const []const u8 {
    std.mem.sort([]const u8, names, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return names;
}

pub fn readWireId(b: *std.Build) i32 {
    const path = "src/engines/mlx/cluster/wire";
    b.dependOnDirectoryContents(b.path(path));
    const marks = fileNames(b, path, "") catch |e| std.process.fatal("cannot list {s}: {t}", .{ path, e });
    return wireId(marks) catch |e| std.process.fatal("{s}: {t} (expected marks named [a-z0-9-]+)", .{ path, e });
}

fn wireId(marks: [][]const u8) !i32 {
    var hash = std.hash.Fnv1a_32.init();
    var first = true;
    for (sortedNames(marks)) |name| {
        if (std.mem.startsWith(u8, name, ".")) continue;
        if (name.len == 0) return error.InvalidWireMark;
        for (name) |c| if (!std.ascii.isLower(c) and !std.ascii.isDigit(c) and c != '-') return error.InvalidWireMark;
        if (!first) hash.update("\n");
        hash.update(name);
        first = false;
    }
    if (first) return error.NoWireMarks;
    // Keep the hello positive and disjoint from sequential protocol versions.
    return @intCast(0x4000_0000 | (hash.final() & 0x3fff_ffff));
}

/// Configure-time check that scripts/build-mlx.sh has staged the pinned
/// mlx/mlx-c build. Fail loudly with the fix, never
/// let the linker produce a confusing -lmlxc error (or silently pick up a
/// leftover brew copy from /opt/homebrew/lib).
fn verifyMlxStage(b: *std.Build) void {
    const stage_ok = blk: {
        buildRootHandle(b).access(b.graph.io, "lib/mlx/lib/libmlxc.dylib", .{}) catch break :blk false;
        buildRootHandle(b).access(b.graph.io, "lib/mlx/lib/mlx.metallib", .{}) catch break :blk false;
        buildRootHandle(b).access(b.graph.io, "lib/mlx/.version", .{}) catch break :blk false;
        break :blk true;
    };
    if (!stage_ok) {
        std.debug.print(
            "\n[mlx-serve] lib/mlx is not staged (self-built mlx + mlx-c). Run:\n" ++
                "  git submodule update --init lib/mlx-src lib/mlxc-src && ./scripts/build-mlx.sh\n\n",
            .{},
        );
        std.process.exit(1);
    }
    const stamp = buildRootHandle(b).readFileAlloc(b.graph.io, "lib/mlx/.version", b.allocator, .limited(256)) catch return;
    b.dependOnFileContents(b.path("lib/mlx/.version"));
    const patch_list = "scripts/build-mlx-patches.txt";
    const inputs = [_]StageInput{
        .{ .key = "mlx=", .path = "lib/mlx-src", .have = submoduleCommit(b, "lib/mlx-src") },
        .{ .key = "mlxc=", .path = "lib/mlxc-src", .have = submoduleCommit(b, "lib/mlxc-src") },
        .{ .key = "patch=", .path = patch_list, .have = patchesSha1(b.allocator, RootReader{ .b = b }, patch_list) },
    };
    if (staleStageInput(stamp, &inputs)) |s| {
        std.debug.print(
            "\n[mlx-serve] lib/mlx was staged for {s}{s} but {s} is at {s}. Run:\n  ./scripts/build-mlx.sh\n\n",
            .{ s.input.key, s.staged, s.input.path, s.input.have.? },
        );
        std.process.exit(1);
    }
}

/// A submodule's checked-out commit, short as scripts/build-mlx.sh stamps it, read without git: its `.git` file names
/// the git dir, whose detached HEAD holds the commit. Null without a checkout or on a branch.
fn submoduleCommit(b: *std.Build, dir: []const u8) ?[]const u8 {
    const root = buildRootHandle(b);
    const link = root.readFileAlloc(b.graph.io, b.pathJoin(&.{ dir, ".git" }), b.allocator, .limited(512)) catch return null;
    const git_dir = std.mem.cutPrefix(u8, std.mem.trim(u8, link, " \t\r\n"), "gitdir: ") orelse return null;
    const head_path = std.fs.path.resolveAlloc(b.allocator, &.{ dir, git_dir, "HEAD" }) catch return null;
    const head = root.readFileAlloc(b.graph.io, head_path, b.allocator, .limited(256)) catch return null;
    b.dependOnFileContents(if (std.fs.path.isAbsolute(head_path)) .{ .cwd_relative = head_path } else b.path(head_path));
    const sha = std.mem.trim(u8, head, " \t\r\n");
    if (sha.len < 12 or std.mem.startsWith(u8, sha, "ref:")) return null;
    return sha[0..12];
}

/// The patches `list` names (`<submodule> <patch>` lines; blank and `#` lines skipped), concatenated in order, as SHA-1
/// short as `cat <patches> | shasum | cut -c1-12` prints it. Null when the list or a patch cannot be read.
fn patchesSha1(a: std.mem.Allocator, reader: anytype, list: []const u8) ?[]const u8 {
    const text = reader.read(list) catch return null;
    var sha1 = std.crypto.hash.Sha1.init(.{});
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeAny(u8, line, " \t\r");
        const submodule = fields.next() orelse continue;
        if (submodule[0] == '#') continue;
        sha1.update(reader.read(fields.next() orelse return null) catch return null);
    }
    return a.dupe(u8, std.fmt.bytesToHex(sha1.finalResult(), .lower)[0..12]) catch @panic("OOM");
}

/// Reads a file under the build root and declares it a configure input.
const RootReader = struct {
    b: *std.Build,
    fn read(self: RootReader, path: []const u8) ![]const u8 {
        self.b.dependOnFileContents(self.b.path(path));
        return buildRootHandle(self.b).readFileAlloc(self.b.graph.io, path, self.b.allocator, .limited(1 << 20));
    }
};

/// The build's own tests of this file, on the host.
pub fn addTests(b: *std.Build, step: *std.Build.Step) void {
    const t = b.addTest(.{ .name = "build-config-test", .root_module = b.createModule(.{
        .root_source_file = b.path("build/config.zig"),
        .target = b.graph.host,
    }) });
    step.dependOn(&b.addRunArtifact(t).step);
}

/// One input scripts/build-mlx.sh stamps into lib/mlx/.version: its key, where it lives, and its value now (12 hex),
/// null when this tree cannot tell (no submodule checkout), which leaves it unchecked.
const StageInput = struct { key: []const u8, path: []const u8, have: ?[]const u8 };

/// The first input whose value differs from the one `stamp` records, with the recorded value ("none" when absent).
fn staleStageInput(stamp: []const u8, inputs: []const StageInput) ?struct { input: StageInput, staged: []const u8 } {
    for (inputs) |in| {
        const have = in.have orelse continue;
        var staged: []const u8 = "none";
        var it = std.mem.tokenizeAny(u8, stamp, " \t\r\n");
        while (it.next()) |tok| {
            if (std.mem.cutPrefix(u8, tok, in.key)) |v| staged = v;
        }
        if (!std.mem.eql(u8, staged, have)) return .{ .input = in, .staged = staged };
    }
    return null;
}

test "build config: wire identity hashes the sorted marks with one newline between names" {
    var marks = [_][]const u8{ "step-2", "alpha" };
    const one = try wireId(marks[0..1]);
    const both = try wireId(&marks);
    try std.testing.expect(one != both);
    try std.testing.expectEqual(0x664c_37f2, both);
    var reversed = [_][]const u8{ "alpha", "step-2" };
    try std.testing.expectEqual(both, try wireId(&reversed));
    try std.testing.expect(one >= 0x4000_0000 and both >= 0x4000_0000);
}

test "build config: wire marks ignore hidden files and reject ambiguous names or an empty set" {
    var marks = [_][]const u8{ ".DS_Store", "step-2" };
    try std.testing.expectError(error.NoWireMarks, wireId(marks[0..1]));
    try std.testing.expectEqual(0x5da7_345c, try wireId(&marks));
    marks[0] = "Step_2";
    try std.testing.expectError(error.InvalidWireMark, wireId(&marks));
}

test "build config: a stage stamped for other pins names the first stale input; an input it cannot read is skipped" {
    const stamp = "mlx=64ea011cb65f mlxc=56b2d39fc831 patch=613a4be4d66a target=26.2\n";
    const mlxc: StageInput = .{ .key = "mlxc=", .path = "lib/mlxc-src", .have = "56b2d39fc831" };
    const patch: StageInput = .{ .key = "patch=", .path = "patches/mlxc.patch", .have = "613a4be4d66a" };
    const mlx_staged: StageInput = .{ .key = "mlx=", .path = "lib/mlx-src", .have = "64ea011cb65f" };
    const mlx_bumped: StageInput = .{ .key = "mlx=", .path = "lib/mlx-src", .have = "c69303b00f5f" };
    try std.testing.expectEqual(null, staleStageInput(stamp, &.{ mlx_staged, mlxc, patch }));
    const stale = staleStageInput(stamp, &.{ mlxc, mlx_bumped, patch }).?;
    try std.testing.expectEqualStrings("lib/mlx-src", stale.input.path);
    try std.testing.expectEqualStrings("64ea011cb65f", stale.staged);
    try std.testing.expectEqualStrings("none", staleStageInput("mlx=64ea011cb65f target=26.2", &.{patch}).?.staged);
    try std.testing.expectEqual(null, staleStageInput(stamp, &.{.{ .key = "mlx=", .path = "lib/mlx-src", .have = null }}));
}

const MapReader = struct {
    files: []const [2][]const u8,
    fn read(self: MapReader, path: []const u8) ![]const u8 {
        for (self.files) |f| if (std.mem.eql(u8, f[0], path)) return f[1];
        return error.FileNotFound;
    }
};

test "build config: patch= covers each patch the list names, hashed as `cat <patches> | shasum` prints" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = "# <submodule> <patch>\nlib/mlx-src patches/a.patch\n\nlib/mlxc-src patches/b.patch\n";
    const staged: MapReader = .{ .files = &.{ .{ "list", list }, .{ "patches/a.patch", "a\n" }, .{ "patches/b.patch", "b\n" } } };
    try std.testing.expectEqualStrings("05dec960e24d", patchesSha1(a, staged, "list").?);
    const stamp = "mlx=c69303b00f5f mlxc=56b2d39fc831 patch=05dec960e24d target=26.2";
    const edited_a: MapReader = .{ .files = &.{ .{ "list", list }, .{ "patches/a.patch", "a2\n" }, .{ "patches/b.patch", "b\n" } } };
    const edited_b: MapReader = .{ .files = &.{ .{ "list", list }, .{ "patches/a.patch", "a\n" }, .{ "patches/b.patch", "b2\n" } } };
    const dropped_b: MapReader = .{ .files = &.{ .{ "list", "lib/mlx-src patches/a.patch\n" }, .{ "patches/a.patch", "a\n" } } };
    // A list with no patch left is SHA-1 of nothing, as `cat /dev/null | shasum` prints.
    const none: MapReader = .{ .files = &.{.{ "list", "# <submodule> <patch>\n" }} };
    try std.testing.expectEqualStrings("da39a3ee5e6b", patchesSha1(a, none, "list").?);
    for ([_]MapReader{ staged, edited_a, edited_b, dropped_b }, [_]bool{ false, true, true, true }) |r, stale| {
        const in: StageInput = .{ .key = "patch=", .path = "list", .have = patchesSha1(a, r, "list") };
        try std.testing.expectEqual(stale, staleStageInput(stamp, &.{in}) != null);
    }
}

pub fn testStrip(optimize: std.builtin.OptimizeMode, strip: ?bool) ?bool {
    return strip orelse if (optimize == .fast) true else null;
}

test "ReleaseFast test binaries strip by default and respect explicit symbols" {
    try std.testing.expectEqual(true, testStrip(.fast, null).?);
    try std.testing.expectEqual(false, testStrip(.fast, false).?);
    try std.testing.expectEqual(null, testStrip(.safe, null));
}

test "build config: source revisions stay out of the release used by the API and plugin kit" {
    const tagged = Version.fromGitDescription("v26.12.6-12-g123456abcdef-dirty", "26.11.4");
    try std.testing.expectEqualStrings("26.12.6", tagged.release);
    try std.testing.expectEqualStrings("123456abcdef-dirty", tagged.revision.?);

    const untagged = Version.fromGitDescription("123456abcdef", "26.11.4");
    try std.testing.expectEqualStrings("26.11.4", untagged.release);
    try std.testing.expectEqualStrings("123456abcdef", untagged.revision.?);
}
