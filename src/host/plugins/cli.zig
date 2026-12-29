//! `mlx-serve plugin new|check|install`: a plugin folder from the kit's example, the conformance suite on a built
//! dylib, and the install into `~/.mlx-serve/plugins/` with its receipt (the hash the loader checks).

const std = @import("std");
const env = @import("../../env.zig");
const builtin = @import("builtin");
const dylib_abi = @import("../../abi/dylib.zig");
const sdk_dylib = @import("../../sdk/dylib.zig");
const conformance = @import("../../sdk/testing/conformance.zig");
const loader = @import("loader.zig");
const linux = @import("linux.zig");
const on_linux = builtin.os.tag == .linux;
const log = @import("../../sdk/util/log.zig");
const common = @import("../../abi/common.zig");
const model_abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const engine_abi = @import("../../abi/engine.zig");
const sdk_plugin = @import("../../sdk/plugin.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const FsPackDir = @import("../registry/pack_dir.zig").FsPackDir;

const Allocator = std.mem.Allocator;

pub const usage = std.fmt.comptimePrint(
    \\usage: mlx-serve plugin new <name> [--media|--quant|--engine] [--kit <dir>] [--dir <parent>]
    \\       mlx-serve plugin check <file{[suffix]s} | plugin folder> [--model <dir>]
    \\       mlx-serve plugin fixture <file{[suffix]s} | plugin folder> <dir>
    \\       mlx-serve plugin install <file{[suffix]s}> [--yes]
    \\
    \\  new      A plugin folder from the kit's example (model, or --media / --quant / --engine). The kit is the
    \\           release's mlx-serve-plugin-kit tarball, extracted to --kit, $MLX_SERVE_KIT or ~/.mlx-serve/kit.
    \\  check    Loads the {[library]s} (a folder: its zig-out/lib/*{[suffix]s}) and runs the conformance suite on its fixture;
    \\           with --model, also has it claim and validate/parse the pack in <dir> (an engine: probe it), the pack
    \\           alone when it has no fixture.
    \\  fixture  Writes the plugin's own tiny pack (its conformance fixture) into <dir>, to serve.
    \\{[install]s}
    \\
, .{
    .suffix = loader.suffix,
    .library = if (builtin.os.tag == .linux) "library" else "dylib",
    .install = if (builtin.os.tag == .linux)
        \\  install  Copies it into ~/.mlx-serve/plugins/ with a receipt of its hash. Only install trusted code.
        \\           Linux has no quarantine prompt. Set "enabled": true in ~/.mlx-serve/plugins.json to load at startup.
        \\           Keep settings private: run chmod go-w ~/.mlx-serve/plugins.json after creating it.
    else
        \\  install  Copies it into ~/.mlx-serve/plugins/ with a receipt of its hash and signature. A downloaded
        \\           (quarantined) file installs only once you confirm (--yes confirms). Plugins load at startup once
        \\           Settings (~/.mlx-serve/plugins.json) switches them on.
    ,
});

/// The MLX this binary runs: a plugin built against another is refused.
fn hostMlx() []const u8 {
    return @import("mlx_stamp").bytes;
}

pub fn cmdPlugin(gpa: Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len < 2) return fail("{s}", .{usage});
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cmd = args[0];
    if (std.mem.eql(u8, cmd, "new")) {
        var kind: Kind = .model;
        var kit: ?[]const u8 = null;
        var parent: []const u8 = ".";
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--media")) kind = .media else if (std.mem.eql(u8, args[i], "--quant")) kind = .quant else if (std.mem.eql(u8, args[i], "--engine")) kind = .engine else if (i + 1 < args.len and std.mem.eql(u8, args[i], "--kit")) {
                i += 1;
                kit = args[i];
            } else if (i + 1 < args.len and std.mem.eql(u8, args[i], "--dir")) {
                i += 1;
                parent = args[i];
            } else return fail("plugin new: unknown argument '{s}'\n{s}", .{ args[i], usage });
        }
        const kit_dir = kit orelse if (env.get(.MLX_SERVE_KIT)) |k| std.mem.span(k) else loader.homePath(a, "kit") catch |e| {
            if (on_linux) return fail("plugin new: {s}", .{linux.reason(e, .source)});
            return e;
        };
        const dest = new(io, a, args[1], kind, kit_dir, parent) catch |e| return fail("plugin new: {s}", .{newError(e)});
        try out(io, "created {s}: `zig build` there writes zig-out/lib/lib{s}" ++ loader.suffix ++ "; `mlx-serve plugin check {s}` tests it\n", .{ dest, args[1], dest });
    } else if (std.mem.eql(u8, cmd, "check")) {
        var model: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (i + 1 < args.len and std.mem.eql(u8, args[i], "--model")) {
                i += 1;
                model = args[i];
            } else return fail("plugin check: unknown argument '{s}'\n{s}", .{ args[i], usage });
        }
        // The installed plugins, as a served process loads them: a pack that needs an outside quant table is claimed.
        loader.loadAtStartup(io, a, &.{}, false, hostMlx());
        const p = try opened(io, a, "check", args[1]);
        if (checkPlugin(io, a, p)) |_| {
            try out(io, "{s} ({t}) passes the conformance suite\n", .{ p.name(), p.manifest.kind });
        } else |e| {
            if (e != error.NoFixture or model == null) return fail("plugin check: {s} fails the conformance suite (above)", .{p.name()});
            try out(io, "{s} ({t}) has no conformance fixture: the suite is skipped\n", .{ p.name(), p.manifest.kind });
        }
        if (model) |dir| {
            const what = checkPack(io, a, p, dir) catch |e| return fail("plugin check: {s} on {s}: {s}", .{ p.name(), dir, packError(e) });
            const action = if (p.manifest.kind == .quant) "validates" else "parses";
            try out(io, "{s} claims and {s} {s}: {s}\n", .{ p.name(), action, dir, what });
        }
    } else if (std.mem.eql(u8, cmd, "fixture")) {
        if (args.len != 3) return fail("{s}", .{usage});
        const p = try opened(io, a, "fixture", args[1]);
        writeFixture(io, a, p, args[2]) catch |e| return fail("plugin fixture: {s} into {s}: {t}", .{ p.name(), args[2], e });
        try out(io, "wrote {s}'s fixture pack to {s}\n", .{ p.name(), args[2] });
    } else if (std.mem.eql(u8, cmd, "install")) {
        var yes = false;
        for (args[2..]) |arg| {
            if (std.mem.eql(u8, arg, "--yes")) yes = true else return fail("plugin install: unknown argument '{s}'\n{s}", .{ arg, usage });
        }
        const dir = loader.homePath(a, "plugins") catch |e| {
            if (on_linux) return fail("plugin install: {s}", .{linux.reason(e, .directory)});
            return e;
        };
        const got = install(io, a, args[1], dir, if (yes) &confirmed else &askUser) catch |e| return fail("plugin install: {s}: {s}", .{ args[1], fileError(e) });
        switch (got) {
            .ok => |r| try out(io, "installed {s} {s} ({s}) into {s}\n  sha256    {s}\n  signature {s}\nit loads at the next start once Settings switches plugins on\n", .{ r.name, r.version, r.kind, dir, r.sha256, r.signature }),
            .refused => |why| return fail("plugin install: {s}: {s}", .{ args[1], why }),
        }
    } else return fail("{s}", .{usage});
}

/// The dylib at `path` (or a plugin folder's), opened and negotiated, or the command's failure.
fn opened(io: std.Io, a: Allocator, comptime cmd: []const u8, path: []const u8) !loader.Plugin {
    const got = openForCheck(io, a, path) catch |e| return fail("plugin " ++ cmd ++ ": {s}: {s}", .{ path, fileError(e) });
    return switch (got) {
        .ok => |p| p,
        .refused, .stale => |why| fail("plugin " ++ cmd ++ ": {s}: {s}", .{ path, why }),
    };
}

fn fileError(e: anyerror) []const u8 {
    return if (on_linux) linux.reason(e, .source) else @errorName(e);
}

fn fail(comptime fmt: []const u8, args: anytype) error{PluginCommand} {
    log.err(fmt ++ "\n", args);
    return error.PluginCommand;
}

fn out(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.print(fmt, args);
    try w.interface.flush();
}

// ── new ──

pub const Kind = enum { model, media, quant, engine };

fn exampleOf(kind: Kind) []const u8 {
    return switch (kind) {
        .model => "_example",
        .media => "_example_media",
        .quant => "_example_quant",
        .engine => "_example_engine",
    };
}

fn newError(e: anyerror) []const u8 {
    return switch (e) {
        error.BadName => "the name must start with a letter and hold only a-z, 0-9 and _ (at most 64 bytes)",
        error.KitMissing => "no plugin kit there: extract the release's mlx-serve-plugin-kit tarball and pass --kit <dir>",
        error.PathAlreadyExists => "the folder already exists",
        else => @errorName(e),
    };
}

/// `text` with example `ex`'s name replaced by `name`, lower- and upper-cased (its option names).
fn renamed(a: Allocator, text: []const u8, ex: []const u8, name: []const u8) ![]u8 {
    const lower = try std.mem.replaceOwned(u8, a, text, ex, name);
    defer a.free(lower);
    var up_ex: [64]u8 = undefined;
    var up_name: [64]u8 = undefined;
    return std.mem.replaceOwned(u8, a, lower, std.ascii.upperString(&up_ex, ex), std.ascii.upperString(&up_name, name));
}

/// Copies the kit's example for `kind` into `<parent>/<name>`, renamed, with a build.zig.zon depending on the kit at
/// `kit`.
/// Returns the new folder's path.
pub fn new(io: std.Io, a: Allocator, name: []const u8, kind: Kind, kit: []const u8, parent: []const u8) ![]const u8 {
    if (!dylib_abi.validName(name) or !std.ascii.isLower(name[0])) return error.BadName;
    const cwd = std.Io.Dir.cwd();
    var kit_buf: [std.fs.max_path_bytes]u8 = undefined;
    var kit_dir = cwd.openDir(io, kit, .{}) catch return error.KitMissing;
    defer kit_dir.close(io);
    const kit_abs = kit_buf[0..try kit_dir.realPath(io, &kit_buf)];
    const ex = exampleOf(kind);
    var src = kit_dir.openDir(io, try std.fmt.allocPrint(a, "examples/{s}", .{ex}), .{}) catch return error.KitMissing;
    defer src.close(io);
    const dest = try std.fs.path.join(a, &.{ parent, name });
    if (cwd.access(io, dest, .{})) |_| return error.PathAlreadyExists else |_| {}
    var dst = try cwd.createDirPathOpen(io, dest, .{});
    defer dst.close(io);
    for ([_][]const u8{ "build.zig", "plugin.zig", "config.zig" }) |f| {
        const text = try src.readFileAlloc(io, f, a, .limited(1 << 20));
        try dst.writeFile(io, .{ .sub_path = f, .data = try renamed(a, text, ex, name) });
    }
    var dest_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dest_abs = dest_buf[0..try dst.realPath(io, &dest_buf)];
    // Zig takes a path dependency relative to the package.
    try dst.writeFile(io, .{ .sub_path = "build.zig.zon", .data = try zon(a, io, name, try std.fs.path.relativeAllocPosix(a, "/", dest_abs, kit_abs)) });
    return dest;
}

/// A plugin package's manifest on the kit at `kit_rel` (relative to the package); the fingerprint is Zig's (a random id
/// over the name's CRC).
fn zon(a: Allocator, io: std.Io, name: []const u8, kit_rel: []const u8) ![]const u8 {
    var rnd: [4]u8 = undefined;
    io.random(&rnd);
    const id = std.math.clamp(std.mem.readInt(u32, &rnd, .little), 1, 0xfffffffe);
    const fingerprint = (@as(u64, std.hash.Crc32.hash(name)) << 32) | id;
    return std.fmt.allocPrint(a,
        \\.{{
        \\    .name = .{s},
        \\    .version = "0.0.0",
        \\    .fingerprint = 0x{x:0>16},
        \\    .minimum_zig_version = "0.17.1",
        \\    .dependencies = .{{ .mlx_serve_kit = .{{ .path = "{s}" }} }},
        \\    .paths = .{{ "build.zig", "build.zig.zon", "plugin.zig", "config.zig" }},
        \\}}
        \\
    , .{ name, fingerprint, kit_rel });
}

// ── check ──

/// `path` (a dylib, or a plugin folder holding one in zig-out/lib/), opened and negotiated; no receipt needed.
fn openForCheck(io: std.Io, a: Allocator, path: []const u8) !loader.Opened {
    const file = if (std.mem.endsWith(u8, path, loader.suffix)) path else blk: {
        const lib = try std.fs.path.join(a, &.{ path, "zig-out", "lib" });
        var dir = try std.Io.Dir.cwd().openDir(io, lib, .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        var found: ?[]const u8 = null;
        while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, loader.suffix)) {
            if (found != null) return error.SeveralDylibs;
            found = try std.fs.path.join(a, &.{ lib, e.name });
        };
        break :blk found orelse return error.NoDylibBuilt;
    };
    var lib = try loader.Library.read(io, a, .cwd(), file, .source);
    defer lib.close(io);
    return loader.open(a, file, &lib, hostMlx());
}

/// The conformance suite on an opened plugin's own fixture.
pub fn checkPlugin(io: std.Io, gpa: Allocator, p: loader.Plugin) !void {
    const m = p.manifest;
    var f: dylib_abi.Fixture = .{};
    const v = m.fixture(&f);
    if (!v.isOk()) {
        log.err("conformance: plugin {s}: its fixture ({s})\n", .{ p.name(), v.why.slice() });
        return error.NoFixture;
    }
    defer m.fixture_free(&f);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const claims = try a.alloc([]const u8, m.claims.len);
    for (m.claims.slice(), claims) |c, *o| o.* = c.slice();
    try conformance.expectSubject(io, a, .{
        .name = p.name(),
        .claims = claims,
        .table = switch (m.kind) {
            .model => .{ .model = @ptrCast(@alignCast(m.table)) },
            .media => .{ .media = @ptrCast(@alignCast(m.table)) },
            .quant => .{ .quant = @ptrCast(@alignCast(m.table)) },
            .engine => .{ .engine = @ptrCast(@alignCast(m.table)) },
            _ => unreachable, // `negotiate` refused it
        },
        .fixture = try sdk_dylib.filesOf(a, &f),
    });
}

/// Whether `p` claims the pack in `dir` and parses it (model/media) or validates its quant block: a one-line summary, or why not.
pub fn checkPack(io: std.Io, a: Allocator, p: loader.Plugin, dir: []const u8) ![]const u8 {
    var abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = std.Io.Dir.cwd().realPathFile(io, dir, &abs_buf) catch return error.NoPack;
    var fs = FsPackDir.open(io, abs_buf[0..n]) catch return error.NoPack;
    defer fs.close();
    const pd = fs.packDir();
    const cfg = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(4 << 20)) catch "";
    if (p.manifest.kind == .engine) {
        const t: *const engine_abi.Engine = @ptrCast(@alignCast(p.manifest.table));
        var v: common.Verdict = .{};
        if (!t.probe(.of(abs_buf[0..n]), .of(cfg), &v)) {
            log.err("probe: {s}\n", .{v.why.slice()});
            return error.ProbeRefused;
        }
        return "it probes the pack (the engine serves the model folders it names)";
    }
    if (p.manifest.kind == .quant) {
        const t: *const quant_abi.QuantTable = @ptrCast(@alignCast(p.manifest.table));
        return checkQuantPack(a, t, cfg, &pd);
    }
    const mt = try sdk_plugin.modelTypeOf(a, cfg);
    const e = p.entry();
    var claim: [1]common.Claim = undefined;
    if (sdk_plugin.claimsOf(&.{e}, mt, cfg, &pd, &claim)[0] == .no) return error.NotClaimed;
    const t = e.model orelse return std.fmt.allocPrint(a, "claimed ({t})", .{claim[0]});
    for ([_]bool{ true, false }) |stub| {
        var parsed: model_abi.Parsed = .{};
        const v = t.parse(&pd, .of(cfg), .{}, null, stub, &parsed);
        if (!v.isOk()) {
            log.err("parse: {s}\n", .{v.why.slice()});
            return error.ParseRefused;
        }
        defer t.free_parsed(&parsed);
        if (!stub) {
            const sh = parsed.shell;
            return std.fmt.allocPrint(a, "{s}, {d} layers, hidden {d}, vocab {d} ({t})", .{ sh.model_type.slice(), sh.num_hidden_layers, sh.hidden_size, sh.vocab_size, claim[0] });
        }
    }
    unreachable;
}

/// A quant plugin claims a quantization block, not a model type. Validate that block with the same config JSON the
/// claim saw; there is no model parse step for this kind of plugin.
fn checkQuantPack(a: Allocator, t: *const quant_abi.QuantTable, cfg: []const u8, pd: *const common.PackDir) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const root = json_text.parseValue(aa, cfg) catch return error.NotClaimed;
    if (root != .object) return error.NotClaimed;
    for ([_][]const u8{ "quantization_config", "quantization" }) |key| {
        const value = root.object.get(key) orelse continue;
        const block = try std.json.Stringify.valueAlloc(aa, value, .{});
        const claim = t.claims(.of(block), .of(cfg));
        if (claim == .no) continue;
        const v = t.validate(.of(block), .of(cfg), pd);
        if (!v.isOk()) {
            log.err("validate: {s}\n", .{v.why.slice()});
            return error.ValidateRefused;
        }
        return std.fmt.allocPrint(a, "claimed ({t}), validated the quantization block", .{claim});
    }
    return error.NotClaimed;
}

fn packError(e: anyerror) []const u8 {
    return switch (e) {
        error.NoPack => "not a readable folder",
        error.NotClaimed => "it does not claim the pack",
        error.ParseRefused => "it refuses to parse the pack (above)",
        error.ValidateRefused => "it refuses the quantization block (above)",
        error.ProbeRefused => "its probe refuses the pack (above)",
        else => @errorName(e),
    };
}

/// The plugin's conformance fixture as files under `dir` (created).
pub fn writeFixture(io: std.Io, a: Allocator, p: loader.Plugin, dir: []const u8) !void {
    var f: dylib_abi.Fixture = .{};
    const v = p.manifest.fixture(&f);
    if (!v.isOk()) {
        log.err("fixture: {s}\n", .{v.why.slice()});
        return error.NoFixture;
    }
    defer p.manifest.fixture_free(&f);
    var d = try std.Io.Dir.cwd().createDirPathOpen(io, dir, .{});
    defer d.close(io);
    for ((try sdk_dylib.filesOf(a, &f)).files) |file| {
        if (std.fs.path.isAbsolute(file.name) or std.mem.indexOf(u8, file.name, "..") != null) return error.BadFixturePath;
        if (std.fs.path.dirname(file.name)) |sub| try d.createDirPath(io, sub);
        try d.writeFile(io, .{ .sub_path = file.name, .data = file.bytes });
    }
}

// ── install ──

/// Whether macOS marked the file as downloaded.
fn quarantined(a: Allocator, path: []const u8) bool {
    if (builtin.os.tag != .macos) return false;
    const z = a.dupeSentinel(u8, path, 0) catch return false;
    defer a.free(z);
    const getxattr = @extern(*const fn ([*:0]const u8, [*:0]const u8, ?*anyopaque, usize, u32, c_int) callconv(.c) isize, .{ .name = "getxattr" });
    return getxattr(z, "com.apple.quarantine", null, 0, 0, 0) >= 0;
}

/// What the user sees before a downloaded file is installed: nothing of it has run yet.
pub const Pending = struct { path: []const u8, sha256: []const u8, signature: []const u8 };
pub const Confirm = *const fn (io: std.Io, f: Pending) bool;

fn confirmed(_: std.Io, _: Pending) bool {
    return true;
}

/// Shows the file's hash and signer and asks on the terminal; no terminal is a no.
fn askUser(io: std.Io, f: Pending) bool {
    out(io, "{s} was downloaded (quarantined)\n  sha256    {s}\n  signature {s}\nA plugin runs with your rights. Install it? [y/N] ", .{ f.path, f.sha256, f.signature }) catch return false;
    if (!(std.Io.File.stdin().isTty(io) catch false)) return false;
    var buf: [64]u8 = undefined;
    var r = std.Io.File.stdin().reader(io, &buf);
    const line = (r.interface.takeDelimiter('\n') catch return false) orelse return false;
    const ans = std.mem.trim(u8, line, " \t\r");
    return std.ascii.eqlIgnoreCase(ans, "y") or std.ascii.eqlIgnoreCase(ans, "yes");
}

pub const Installed = union(enum) { ok: loader.Receipt, refused: []const u8 };

/// Copies `src` into `dir` as `<name>.dylib` (a fresh file, without the quarantine mark), negotiates it, and writes
/// `<name>.json`, its receipt. A quarantined `src` is confirmed (`confirm`) before anything of it is opened. `a`
/// should be an arena.
pub fn install(io: std.Io, a: Allocator, src: []const u8, dir: []const u8, confirm: Confirm) !Installed {
    if (!std.mem.endsWith(u8, src, loader.suffix)) return .{ .refused = "not a " ++ loader.suffix };
    const bytes = try loader.readFile(io, a, .cwd(), src, .limited(1 << 30), .source);
    const hash = loader.sha256Hex(bytes);
    const signature = loader.signatureOf(io, a, src);
    if (quarantined(a, src) and !confirm(io, .{ .path = src, .sha256 = &hash, .signature = signature }))
        return .{ .refused = "is quarantined (downloaded) and was not confirmed: check where it came from, then rerun with --yes" };
    var plugins = if (on_linux) linux.openDir(io, dir, true) catch |e|
        return .{ .refused = try std.fmt.allocPrint(a, "{s}: {s}", .{ dir, linux.reason(e, .directory) }) }
    else
        try std.Io.Dir.cwd().createDirPathOpen(io, dir, .{});
    defer plugins.close(io);
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const tmp_name = try std.fmt.allocPrint(a, ".install-{x}" ++ (if (on_linux) "" else loader.suffix), .{std.mem.readInt(u64, &rnd, .little)});
    var lib: loader.Library = .{ .sha256 = hash };
    if (on_linux) {
        lib.file = try linux.stage(io, plugins, tmp_name, bytes, hash);
    } else {
        try plugins.writeFile(io, .{ .sub_path = tmp_name, .data = bytes });
    }
    defer lib.close(io);
    defer plugins.deleteFile(io, tmp_name) catch {};
    const p = switch (try loader.open(a, try std.fs.path.join(a, &.{ dir, tmp_name }), &lib, hostMlx())) {
        .ok => |p| p,
        .refused, .stale => |why| return .{ .refused = why },
    };
    var abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const source = if (std.Io.Dir.cwd().realPathFile(io, src, &abs_buf)) |n| abs_buf[0..n] else |_| src;
    const types = try a.alloc([]const u8, p.manifest.claims.len);
    for (p.manifest.claims.slice(), types) |c, *t| t.* = c.slice();
    const models = try a.alloc([]const u8, p.manifest.declaredModels().len);
    for (p.manifest.declaredModels(), models) |m, *o| o.* = m.slice();
    const options = try a.alloc(loader.ReceiptOption, p.manifest.declaredOptions().len);
    for (p.manifest.declaredOptions(), options) |o, *r| r.* = .{ .name = o.name.slice(), .kind = o.kind, .default = o.default_value.slice(), .help = o.help.slice() };
    const receipt: loader.Receipt = .{ .name = p.name(), .kind = @tagName(p.manifest.kind), .version = p.version(), .sha256 = try a.dupe(u8, &hash), .signature = signature, .source = try a.dupe(u8, source), .model_types = types, .models = models, .options = options };
    return publish(io, a, plugins, tmp_name, receipt);
}

fn publish(io: std.Io, a: Allocator, plugins: std.Io.Dir, tmp_name: []const u8, receipt: loader.Receipt) !Installed {
    const name = receipt.name;
    const json = try std.json.Stringify.valueAlloc(a, receipt, .{});
    if (json.len > loader.Receipt.max_bytes) return .{ .refused = try std.fmt.allocPrint(
        a,
        "install receipt exceeds the {d}-byte limit ({d} bytes). Shorten option defaults or help text and rebuild the plugin",
        .{ loader.Receipt.max_bytes, json.len },
    ) };
    if (on_linux) {
        linux.publish(io, a, plugins, tmp_name, name, json) catch |e|
            return .{ .refused = try std.fmt.allocPrint(a, "cannot publish library and receipt: {s}", .{linux.reason(e, .installed)}) };
    } else {
        try plugins.rename(tmp_name, plugins, try std.fmt.allocPrint(a, "{s}" ++ loader.suffix, .{name}), io);
        try plugins.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}.json", .{name}), .data = json });
    }
    return .{ .ok = receipt };
}

// ── tests ──

const testing = std.testing;

test "plugin new: a bad name or a missing kit is refused before anything is written" {
    try testing.expectError(error.BadName, new(testing.io, testing.allocator, "Bad-Name", .model, "/nonexistent", "."));
    try testing.expectError(error.BadName, new(testing.io, testing.allocator, "_x", .model, "/nonexistent", "."));
    try testing.expectError(error.BadName, new(testing.io, testing.allocator, "9x", .model, "/nonexistent", "."));
    try testing.expectError(error.KitMissing, new(testing.io, testing.allocator, "toy", .model, "/nonexistent-kit-dir", "."));
}

test "plugin new: the example's name is replaced in both cases, so its options take the new prefix" {
    const got = try renamed(testing.allocator, "name = \"_example_engine\", option = \"_EXAMPLE_ENGINE_REPLY\"", "_example_engine", "raw_metal");
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("name = \"raw_metal\", option = \"RAW_METAL_REPLY\"", got);
}

test "plugin new: the manifest's fingerprint carries the name's checksum, as Zig checks it" {
    const text = try zon(testing.allocator, testing.io, "toy", "../k");
    defer testing.allocator.free(text);
    const at = std.mem.indexOf(u8, text, ".fingerprint = 0x").? + ".fingerprint = 0x".len;
    const fp = try std.fmt.parseInt(u64, text[at..][0..16], 16);
    try testing.expectEqual(std.hash.Crc32.hash("toy"), @as(u32, @truncate(fp >> 32)));
    try testing.expect(@as(u32, @truncate(fp)) != 0);
    try testing.expect(std.mem.indexOf(u8, text, ".path = \"../k\"") != null and std.mem.indexOf(u8, text, ".name = .toy,") != null);
}

fn declined(_: std.Io, _: Pending) bool {
    return false;
}

test "plugin install: a file that is not a plugin is refused and leaves nothing behind" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "junk" ++ loader.suffix, .data = "junk" });
    const dir = try std.fs.path.join(a, &.{ root, "plugins" });
    const src = try std.fs.path.join(a, &.{ root, "junk" ++ loader.suffix });
    if (on_linux) {
        try tmp.dir.setFilePermissions(testing.io, "junk.so", .fromMode(0o775), .{});
        try testing.expect(std.mem.startsWith(u8, (try openForCheck(testing.io, a, src)).refused, "does not load: "));
    }
    const got = try install(testing.io, a, src, dir, &confirmed);
    try testing.expect(std.mem.startsWith(u8, got.refused, "does not load: "));
    var plugins = try tmp.dir.openDir(testing.io, "plugins", .{ .iterate = true });
    defer plugins.close(testing.io);
    var it = plugins.iterate();
    try testing.expect(try it.next(testing.io) == null);
    try testing.expectEqualStrings("not a " ++ loader.suffix, (try install(testing.io, a, root, dir, &confirmed)).refused);
}

test "plugin install: a quarantined file the user declines is refused before it is copied or opened" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "dl.dylib", .data = "junk" });
    const src = try std.fs.path.join(a, &.{ root, "dl.dylib" });
    const setxattr = @extern(*const fn ([*:0]const u8, [*:0]const u8, *const anyopaque, usize, u32, c_int) callconv(.c) c_int, .{ .name = "setxattr" });
    const mark = "0081;00000000;Safari;";
    try testing.expectEqual(@as(c_int, 0), setxattr(try a.dupeSentinel(u8, src, 0), "com.apple.quarantine", mark, mark.len, 0, 0));
    const dir = try std.fs.path.join(a, &.{ root, "plugins" });
    const got = try install(testing.io, a, src, dir, &declined);
    try testing.expect(std.mem.startsWith(u8, got.refused, "is quarantined"));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "plugins", .{}));
    // Confirmed, it goes on to be opened (and this one is not a plugin).
    try testing.expect(std.mem.startsWith(u8, (try install(testing.io, a, src, dir, &confirmed)).refused, "does not load: "));
}

test "plugin install: an oversized receipt leaves the installed library and receipt intact" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const lib = "toy" ++ loader.suffix;
    const original: loader.Receipt = .{ .name = "toy", .kind = "model", .sha256 = &loader.sha256Hex("original") };
    const before = try std.json.Stringify.valueAlloc(a, original, .{});
    try tmp.dir.writeFile(io, .{ .sub_path = lib, .data = "original" });
    try tmp.dir.writeFile(io, .{ .sub_path = "toy.json", .data = before });
    try tmp.dir.writeFile(io, .{ .sub_path = "staged", .data = "update" });
    const value: [1024]u8 = @splat('x');
    var options: [64]loader.ReceiptOption = undefined;
    for (&options, 0..) |*o, i| o.* = .{ .name = try std.fmt.allocPrint(a, "TOY_{d}", .{i}), .kind = .text, .default = &value };
    const result = try publish(io, a, tmp.dir, "staged", .{ .name = "toy", .kind = "model", .sha256 = &loader.sha256Hex("update"), .options = &options });
    try testing.expect(result == .refused);
    try testing.expect(std.mem.indexOf(u8, result.refused, "receipt exceeds") != null);
    try testing.expectEqualStrings("original", try tmp.dir.readFileAlloc(io, lib, a, .unlimited));
    try testing.expectEqualStrings(before, try tmp.dir.readFileAlloc(io, "toy.json", a, .unlimited));
}
