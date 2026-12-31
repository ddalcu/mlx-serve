//! Outside plugins: the dylibs `mlx-serve plugin install` put in `~/.mlx-serve/plugins/`, loaded once at startup
//! when `plugins.json` switches them on. Each must match its install receipt's hash before it is opened, then is
//! negotiated (`abi.dylib.negotiate`) and joins the claims (`outsideWinner`). Before it opens, each option its
//! receipt declares gets the value `plugins.json` saves for it (`applyOptions`). A refusal names the file and the
//! reason; the server serves on without it. A dylib is never unloaded (it may hold MLX arrays and threads).

const std = @import("std");
const env = @import("../../env.zig");
const builtin = @import("builtin");
const linux = @import("linux.zig");
const on_linux = builtin.os.tag == .linux;
const common = @import("../../abi/common.zig");
const dylib_abi = @import("../../abi/dylib.zig");
const model_abi = @import("../../abi/plugin.zig");
const sdk_plugin = @import("../../sdk/plugin.zig");
const log = @import("../../sdk/util/log.zig");
const FsPackDir = @import("../registry/pack_dir.zig").FsPackDir;

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The Mac App Store build and iOS stay static (sandbox).
pub const supported = on_linux or (builtin.os.tag == .macos and !@import("build_options").mas);
pub const suffix = if (on_linux) ".so" else ".dylib";

/// `~/.mlx-serve/plugins.json`: the Settings switch (off unless the user turned it on), the plugins turned off, and
/// each plugin's option values (`{"<plugin>": {"<variable>": "<value>"}}`).
pub const Settings = struct {
    enabled: bool = false,
    disabled: []const []const u8 = &.{},
    /// Read leniently: a value that is not a string is skipped, not a broken file.
    options: std.json.Value = .null,

    pub fn isDisabled(self: Settings, name: []const u8) bool {
        for (self.disabled) |d| if (std.mem.eql(u8, d, name)) return true;
        return false;
    }
};

/// `plugins.json` at `path`; a missing or broken file is the default (off).
pub fn readSettings(io: std.Io, a: Allocator, path: []const u8) !Settings {
    const bytes = readFile(io, a, .cwd(), path, .limited(1 << 20), .settings) catch |e| {
        if (on_linux and e != error.FileNotFound) return e;
        return .{};
    };
    return std.json.parseFromSliceLeaky(Settings, a, bytes, .{ .ignore_unknown_fields = true }) catch .{};
}

pub fn readFile(io: std.Io, a: Allocator, dir: std.Io.Dir, path: []const u8, limit: std.Io.Limit, comptime role: linux.Role) ![]u8 {
    if (!on_linux) return dir.readFileAlloc(io, path, a, limit);
    const file = try linux.openFile(a, dir, path, role);
    defer file.close(io);
    var reader = file.reader(io, &.{});
    return reader.interface.allocRemaining(a, limit);
}

/// What `plugin install` records beside `<name>.dylib` as `<name>.json` (the app's Settings lists these).
pub const Receipt = struct {
    pub const max_bytes = 64 * 1024;

    name: []const u8,
    kind: []const u8,
    /// The plugin's own version (its root's `version`), "" when it declares none.
    version: []const u8 = "",
    sha256: []const u8,
    /// Who signed the file, as `codesign` reports it (`signatureOf`).
    signature: []const u8 = "",
    source: []const u8 = "",
    /// The `model_type`s it declares: the app lists their packs as the plugin's.
    model_types: []const []const u8 = &.{},
    /// An engine's models: the model folders it serves, by name.
    models: []const []const u8 = &.{},
    /// Its manifest's options: the app draws them, `applyOptions` sets them.
    options: []const ReceiptOption = &.{},
};

pub const ReceiptOption = struct { name: []const u8, kind: dylib_abi.OptionKind, default: []const u8 = "", help: []const u8 = "" };

/// A variable the host set for a plugin before it opened (`/props` reports them), and the shell's value it replaced
/// (null: unset), put back if the plugin is refused.
pub const Applied = struct { name: [:0]const u8, value: [:0]const u8, prev: ?[:0]const u8 = null };

/// Sets, over the shell's, each option `declared` that `settings` saves a string for under plugin `plugin`, when the
/// name and value pass the manifest's rules (`abi.dylib.optionNameOk`, `valueOk`) and no plugin in `earlier` set the
/// name; returns what it set, in `a`.
pub fn applyOptions(a: Allocator, plugin: []const u8, declared: []const ReceiptOption, settings: Settings, earlier: []const Plugin) ![]const Applied {
    if (settings.options != .object) return &.{};
    const saved = settings.options.object.get(plugin) orelse return &.{};
    if (saved != .object) return &.{};
    var out: std.ArrayList(Applied) = .empty;
    errdefer {
        for (out.items) |o| freeOne(a, o);
        out.deinit(a);
    }
    for (declared) |o| {
        const v = saved.object.get(o.name) orelse continue;
        if (v != .string) continue;
        if (!dylib_abi.optionNameOk(plugin, o.name) or env.registered(o.name) or !dylib_abi.valueOk(o.kind, v.string)) {
            log.warn("[plugins] {s}: option {s} is not set (its name or value breaks the option rules)\n", .{ plugin, o.name });
            continue;
        }
        if (setBy(earlier, o.name)) |other| {
            log.warn("[plugins] {s}: option {s} is not set: {s} set it\n", .{ plugin, o.name, other });
            continue;
        }
        const name = try a.dupeSentinel(u8, o.name, 0);
        const value = a.dupeSentinel(u8, v.string, 0) catch |e| {
            a.free(name);
            return e;
        };
        const prev = if (env.byName(name)) |p| a.dupeSentinel(u8, std.mem.span(p), 0) catch |e| {
            a.free(name);
            a.free(value);
            return e;
        } else null;
        const one: Applied = .{ .name = name, .value = value, .prev = prev };
        if (!env.setForeign(one.name, one.value)) {
            freeOne(a, one);
            log.warn("[plugins] {s}: option {s} could not be set\n", .{ plugin, o.name });
            continue;
        }
        log.info("[plugins] {s}: set {s}\n", .{ plugin, o.name });
        out.append(a, one) catch |e| {
            freeOne(a, one);
            return e;
        };
    }
    return out.toOwnedSlice(a);
}

fn setBy(plugins: []const Plugin, name: []const u8) ?[]const u8 {
    for (plugins) |p| for (p.options) |o| if (std.mem.eql(u8, o.name, name)) return p.name();
    return null;
}

/// The signer of a code-signed file from `codesign -dvv`'s report: its first `Authority=` (with the team), "ad-hoc", or
/// "unsigned".
pub fn signatureFromReport(report: []const u8) []const u8 {
    var it = std.mem.splitScalar(u8, report, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "Authority=")) return line["Authority=".len..];
        if (std.mem.eql(u8, line, "Signature=adhoc")) return "ad-hoc";
    }
    return "unsigned";
}

/// The signer of the file at `path` (`signatureFromReport`); "unknown" where `codesign` cannot run. Use an arena: the
/// result is in `a` or static.
pub fn signatureOf(io: std.Io, a: Allocator, path: []const u8) []const u8 {
    if (builtin.os.tag != .macos) return "unknown";
    const r = std.process.run(a, io, .{ .argv = &.{ "/usr/bin/codesign", "-dvv", path } }) catch return "unknown";
    // codesign reports on stderr.
    return signatureFromReport(r.stderr);
}

pub const Plugin = struct {
    /// The installed file.
    path: []const u8,
    /// Lives in the dylib, which stays loaded for the process.
    manifest: *const dylib_abi.Manifest,
    sha256: [Sha256.digest_length * 2]u8,
    /// The options set before it opened.
    options: []const Applied = &.{},

    pub fn name(self: Plugin) []const u8 {
        return self.manifest.name.slice();
    }
    pub fn version(self: Plugin) []const u8 {
        return self.manifest.plugin_version.slice();
    }
    pub fn entry(self: Plugin) sdk_plugin.Entry {
        const m = self.manifest;
        var e: sdk_plugin.Entry = .{ .plugin = .{ .name = m.name.slice(), .kind = switch (m.kind) {
            .model => .model,
            .media => .media,
            .quant => .quant,
            .engine => .engine,
            _ => unreachable, // `negotiate` refused it
        } } };
        switch (m.kind) {
            .model => e.model = @ptrCast(@alignCast(m.table)),
            .media => e.media = @ptrCast(@alignCast(m.table)),
            .quant => e.quant = @ptrCast(@alignCast(m.table)),
            // It claims nothing by type: it serves the models it names (`engineFor`).
            .engine => {},
            _ => unreachable,
        }
        return e;
    }
};

/// `rebuild`: built for another host (another MLX, ABI, table version or server cell), which a rebuild fixes.
pub const Refusal = struct { path: []const u8, why: []const u8, rebuild: bool = false };

pub const Set = struct {
    plugins: std.ArrayList(Plugin) = .empty,
    refused: std.ArrayList(Refusal) = .empty,
    /// One entry per plugin, in `plugins` order.
    entries: std.ArrayList(sdk_plugin.Entry) = .empty,

    fn refuse(self: *Set, a: Allocator, path: []const u8, why: []const u8) !void {
        const row = try self.refused.addOne(a);
        errdefer _ = self.refused.pop();
        row.path = try a.dupe(u8, path);
        errdefer a.free(row.path);
        row.why = try a.dupe(u8, why);
        row.rebuild = false;
    }

    /// Frees the lists and their text; the dylibs stay loaded.
    pub fn deinit(self: *Set, a: Allocator) void {
        for (self.plugins.items) |p| {
            a.free(p.path);
            freeApplied(a, p.options);
        }
        for (self.refused.items) |r| {
            a.free(r.path);
            a.free(r.why);
        }
        self.plugins.deinit(a);
        self.refused.deinit(a);
        self.entries.deinit(a);
    }
};

fn freeApplied(a: Allocator, list: []const Applied) void {
    for (list) |o| freeOne(a, o);
    a.free(list);
}

fn freeOne(a: Allocator, o: Applied) void {
    a.free(o.name);
    a.free(o.value);
    if (o.prev) |p| a.free(p);
}

/// A refused plugin's options undone: each name back to the shell's value, or unset.
fn undoApplied(a: Allocator, list: []const Applied) void {
    for (list) |o| if (o.prev) |p| {
        _ = env.setForeign(o.name, p);
    } else env.unsetForeign(o.name);
    freeApplied(a, list);
}

/// The hex SHA-256 of `bytes`.
pub fn sha256Hex(bytes: []const u8) [Sha256.digest_length * 2]u8 {
    var d: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

pub const Opened = union(enum) {
    ok: Plugin,
    /// Allocated in the caller's allocator.
    refused: []const u8,
    /// Refused as built for another host (by negotiation or by dlopen): a rebuild with this release's kit loads it.
    stale: []const u8,
};

/// A dylib dlopen rejected. One missing a server cell (its name carries the cell's layout) was built from another
/// release's kit: negotiation never runs, so say here that a rebuild loads it.
fn unloadable(a: Allocator, err: []const u8) !Opened {
    if (std.mem.indexOf(u8, err, "mlx_serve_shared_") != null)
        return .{ .stale = try std.fmt.allocPrint(a, "plugin was built against another release's kit: rebuild it with this release's kit ({s})", .{err}) };
    return .{ .refused = try std.fmt.allocPrint(a, "does not load: {s}", .{err}) };
}

pub const Library = struct {
    sha256: [Sha256.digest_length * 2]u8,
    file: ?std.Io.File = null,

    pub fn read(io: std.Io, a: Allocator, dir: std.Io.Dir, path: []const u8, comptime role: linux.Role) !Library {
        if (!on_linux) {
            const bytes = try dir.readFileAlloc(io, path, a, .limited(1 << 30));
            defer a.free(bytes);
            return .{ .sha256 = sha256Hex(bytes) };
        }
        const file = try linux.openFile(a, dir, path, role);
        errdefer file.close(io);
        return .{ .sha256 = try linux.hash(io, file), .file = file };
    }

    pub fn close(self: Library, io: std.Io) void {
        if (self.file) |file| file.close(io);
    }
};

/// Linux loads the descriptor that supplied the hash. Keep the installed path for status and logs.
pub fn open(a: Allocator, path: []const u8, lib: *Library, host_mlx: []const u8) !Opened {
    if (!supported) return .{ .refused = try a.dupe(u8, "does not load: outside plugins are unsupported on this build") };
    const z = if (on_linux) try std.fmt.allocPrintSentinel(a, "/proc/self/fd/{d}", .{lib.file.?.handle}, 0) else try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const mode: std.c.RTLD = if (builtin.os.tag == .macos) .{ .NOW = true, .LOCAL = true } else .{ .NOW = true };
    const handle = std.c.dlopen(z, mode) orelse
        return unloadable(a, if (std.c.dlerror()) |e| std.mem.span(e) else "dlopen failed");
    // dlopen caches by pathname. Keep the CLOEXEC fd for the mapping's lifetime, even if negotiation refuses it.
    lib.file = null;
    const sym = std.c.dlsym(handle, dylib_abi.symbol) orelse
        return .{ .refused = try a.dupe(u8, "exports no `" ++ dylib_abi.symbol ++ "` (not built with the plugin kit)") };
    const m: *const dylib_abi.Manifest = @ptrCast(@alignCast(sym));
    const v = dylib_abi.negotiate(m, host_mlx);
    if (!v.isOk()) {
        const why = try a.dupe(u8, v.why.slice());
        return if (v.code == .unsupported) .{ .stale = why } else .{ .refused = why };
    }
    return .{ .ok = .{ .path = try a.dupe(u8, path), .manifest = m, .sha256 = lib.sha256 } };
}

/// Loads every installed dylib in `dir` that `settings` leaves on. Plugins load in name order.
pub fn loadDir(io: std.Io, a: Allocator, dir_path: []const u8, settings: Settings, host_mlx: []const u8) !Set {
    var set: Set = .{};
    errdefer set.deinit(a);
    var dir = if (on_linux) linux.openDir(io, dir_path, false) catch |e| {
        if (e != error.FileNotFound) try set.refuse(a, dir_path, linux.reason(e, .directory));
        return set;
    } else std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return set;
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var it = dir.iterate();
    while (try it.next(io)) |e| if ((on_linux or e.kind != .directory) and std.mem.endsWith(u8, e.name, suffix)) try names.append(a, try a.dupe(u8, e.name));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    for (names.items) |file| {
        const stem = file[0 .. file.len - suffix.len];
        if (settings.isDisabled(stem)) continue;
        const path = try std.fs.path.join(a, &.{ dir_path, file });
        defer a.free(path);
        const got = try loadInstalled(io, a, dir, stem, path, settings, set.plugins.items, host_mlx);
        switch (got) {
            .ok => |p| {
                try set.plugins.append(a, p);
                try set.entries.append(a, p.entry());
            },
            .refused => |why| try set.refused.append(a, .{ .path = try a.dupe(u8, path), .why = why }),
            .stale => |why| try set.refused.append(a, .{ .path = try a.dupe(u8, path), .why = why, .rebuild = true }),
        }
    }
    return set;
}

/// One installed dylib: its receipt's hash first (nothing runs before it matches), its options, then `open`.
fn loadInstalled(io: std.Io, a: Allocator, dir: std.Io.Dir, stem: []const u8, path: []const u8, settings: Settings, earlier: []const Plugin, host_mlx: []const u8) !Opened {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    // allocRemaining on Linux includes the limit. Dir.readFileAlloc on macOS excludes it.
    const limit = if (on_linux) Receipt.max_bytes else Receipt.max_bytes + 1;
    const receipt_bytes = readFile(io, aa, dir, try std.fmt.allocPrint(aa, "{s}.json", .{stem}), .limited(limit), .installed) catch |e| {
        if (on_linux and e != error.FileNotFound) return .{ .refused = try std.fmt.allocPrint(a, "install receipt: {s}", .{linux.reason(e, .installed)}) };
        return .{ .refused = try a.dupe(u8, "has no install receipt: install it with `mlx-serve plugin install`") };
    };
    const receipt = std.json.parseFromSliceLeaky(Receipt, aa, receipt_bytes, .{ .ignore_unknown_fields = true }) catch
        return .{ .refused = try a.dupe(u8, "its install receipt does not parse") };
    var lib = Library.read(io, aa, dir, std.fs.path.basename(path), .installed) catch |e|
        return .{ .refused = try a.dupe(u8, if (on_linux) linux.reason(e, .installed) else "cannot be read") };
    defer lib.close(io);
    if (!std.mem.eql(u8, &lib.sha256, receipt.sha256)) return .{ .refused = try a.dupe(u8, "changed since it was installed (hash differs from its receipt)") };
    const applied = try applyOptions(a, stem, receipt.options, settings, earlier);
    var got = open(a, path, &lib, host_mlx) catch |e| {
        undoApplied(a, applied);
        return e;
    };
    if (got != .ok) {
        undoApplied(a, applied);
        return got;
    }
    if (!std.mem.eql(u8, got.ok.name(), stem)) {
        a.free(got.ok.path);
        undoApplied(a, applied);
        return .{ .refused = try a.dupe(u8, "its manifest names another plugin than its file") };
    }
    got.ok.options = applied;
    return got;
}

/// Which outside plugin serves a pack over the built-ins, as an index into `outside`; null leaves it to the built-ins.
/// An outside plugin with a built-in's name replaces that built-in; otherwise the higher claim rank wins and a
/// built-in wins a tie. Two outside plugins tied at the top are ambiguous: neither wins.
pub fn outsideWinner(builtins: []const sdk_plugin.Entry, outside: []const sdk_plugin.Entry, model_type: []const u8, config_json: []const u8, dir: *const common.PackDir) ?usize {
    if (outside.len == 0 or outside.len > 64) return null;
    var out_ranks: [64]common.Claim = undefined;
    const got = sdk_plugin.claimsOf(outside, model_type, config_json, dir, out_ranks[0..outside.len]);
    const i = (common.pick(got) catch return null) orelse return null;
    var top: u8 = 0;
    for (builtins) |e| {
        if (replaced(e.plugin.name, outside)) continue;
        var one: [1]common.Claim = undefined;
        top = @max(top, @backingInt(sdk_plugin.claimsOf(&.{e}, model_type, config_json, dir, &one)[0]));
    }
    return if (@backingInt(got[i]) > top) i else null;
}

fn replaced(name: []const u8, outside: []const sdk_plugin.Entry) bool {
    for (outside) |o| if (std.mem.eql(u8, o.plugin.name, name)) return true;
    return false;
}

// ── the process's set ──

const State = struct { set: Set = .{}, builtins: []const sdk_plugin.Entry = &.{} };
/// Set once at startup, before any server thread; read-only after.
pub const process = @import("../../sdk/util/shared.zig").Shared(State, "outside_plugins", .{}, @This());

/// The outside plugins this process loaded.
pub fn loaded() []const Plugin {
    return process.get().set.plugins.items;
}

/// Their registry entries, in `loaded()` order.
pub fn entries() []const sdk_plugin.Entry {
    return process.get().set.entries.items;
}

/// The loaded outside quant tables (into `buf`), for config preflight outside the engine.
pub fn quantTables(buf: *[16]*const @import("../../abi/quant.zig").QuantTable) []const *const @import("../../abi/quant.zig").QuantTable {
    var n: usize = 0;
    for (entries()) |e| if (e.quant) |q| if (n < buf.len) {
        buf[n] = q;
        n += 1;
    };
    return buf[0..n];
}

/// The loaded outside plugin that serves a pack over the built-ins (`outsideWinner`), or null (at once when none
/// is loaded).
pub fn winner(model_type: []const u8, config_json: []const u8, dir: *const common.PackDir) ?*const Plugin {
    const st = process.get();
    const i = outsideWinner(st.builtins, st.set.entries.items, model_type, config_json, dir) orelse return null;
    return &st.set.plugins.items[i];
}

/// The model table that serves a pack: the outside plugin's that wins it over the built-ins, else the one built-in
/// model table that claims it; null when none claims or two tie at one rank.
pub fn modelClaimant(model_type: []const u8, config_json: []const u8, dir: *const common.PackDir) ?*const model_abi.ModelTable {
    if (winner(model_type, config_json, dir)) |p| if (p.entry().model) |t| return t;
    return builtinClaimant(process.get().builtins, model_type, config_json, dir);
}

/// Unlike the engine's claimant, a media table's claim does not count: a decision pack's media plugin claims the pack
/// whose trunk it asks for.
fn builtinClaimant(builtins: []const sdk_plugin.Entry, model_type: []const u8, config_json: []const u8, dir: *const common.PackDir) ?*const model_abi.ModelTable {
    var ranks: [256]common.Claim = undefined;
    if (builtins.len > ranks.len) return null;
    const got = sdk_plugin.claimsOf(builtins, model_type, config_json, dir, &ranks);
    for (builtins, got) |e, *c| if (e.model == null) {
        c.* = .no;
    };
    const i = (common.pick(got) catch return null) orelse return null;
    return builtins[i].model;
}

/// The engine plugin in `plugins` that names the model folder `folder` (its manifest's `models`, matched exactly), or
/// null; two that name it are ambiguous: neither serves it.
pub fn engineIn(plugins: []const Plugin, folder: []const u8) ?*const Plugin {
    var found: ?*const Plugin = null;
    for (plugins) |*p| if (p.manifest.kind == .engine) for (p.manifest.declaredModels()) |m| {
        if (!std.mem.eql(u8, m.slice(), folder)) continue;
        if (found != null) return null;
        found = p;
        break;
    };
    return found;
}

/// The loaded engine plugin that serves the model in folder `folder` (its name, not its path), or null: it serves it
/// over every built-in.
pub fn engineFor(folder: []const u8) ?*const Plugin {
    return engineIn(loaded(), folder);
}

/// Whether a loaded engine plugin, or Sushi, serves the model at `path`: no MLX parse, bill or route applies to it.
pub fn engineServes(path: []const u8) bool {
    return engineFor(std.fs.path.basename(path)) != null or @import("../engines/sushi.zig").serves(path);
}

/// The name of the loaded outside plugin serving the pack at absolute `path` (its `/v1/models` badge), or null.
pub fn servingName(io: std.Io, path: []const u8) ?[]const u8 {
    if (loaded().len == 0) return null;
    if (engineFor(std.fs.path.basename(path))) |p| return p.name();
    var fs = FsPackDir.open(io, path) catch return null;
    defer fs.close();
    const dir = fs.packDir();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const n = dir.fileBytes("config.json");
    var why: common.Verdict = .{};
    const cfg: []const u8 = if (n == 0 or n > 4 << 20) "" else dir.readFile("config.json", arena.allocator().alloc(u8, @intCast(n)) catch return null, &why) orelse "";
    const mt = sdk_plugin.modelTypeOf(arena.allocator(), cfg) catch return null;
    return (winner(mt, cfg, &dir) orelse return null).name();
}

/// The loaded outside plugin whose table is `table`, or null (a built-in's).
pub fn ownerOf(table: *const anyopaque) ?*const Plugin {
    for (process.get().set.plugins.items) |*p| if (p.manifest.table == table) return p;
    return null;
}

/// `~/.mlx-serve/<rel>`.
pub fn homePath(a: Allocator, rel: []const u8) ![]u8 {
    const home = std.mem.span(env.get(.HOME) orelse return error.NoHome);
    if (on_linux and !std.fs.path.isAbsolute(home)) return error.NoHome;
    return std.fs.path.join(a, &.{ home, ".mlx-serve", rel });
}

fn fileStem(path: []const u8) []const u8 {
    if (on_linux and std.mem.eql(u8, std.fs.path.basename(path), "plugins.json")) return "plugins.json";
    return std.fs.path.stem(std.fs.path.basename(path));
}

/// The `/props` `plugins` array: each installed plugin this process loaded (with the options it set) or refused, and
/// whether a rebuild against this release's kit would load it. An option's value only with `values` (a loopback
/// client: the app compares it with what it saved); elsewhere null, since a text option can hold a key.
pub fn statusJson(a: Allocator, loaded_now: []const Plugin, refused: []const Refusal, values: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const Row = struct { name: []const u8, loaded: bool, options: ?std.json.ArrayHashMap(?[]const u8) = null, rebuild: ?bool = null, why: ?[]const u8 = null };
    var rows: std.ArrayList(Row) = .empty;
    for (loaded_now) |p| {
        var row: Row = .{ .name = p.name(), .loaded = true };
        if (p.options.len > 0) {
            row.options = .{};
            for (p.options) |o| try row.options.?.map.put(aa, o.name, if (values) o.value else null);
        }
        try rows.append(aa, row);
    }
    for (refused) |r| try rows.append(aa, .{ .name = fileStem(r.path), .loaded = false, .rebuild = r.rebuild, .why = r.why });
    return std.json.Stringify.valueAlloc(a, rows.items, .{ .emit_null_optional_fields = false });
}

/// This process's `statusJson`.
pub fn processStatusJson(a: Allocator, values: bool) ![]u8 {
    const set = &process.get().set;
    return statusJson(a, set.plugins.items, set.refused.items, values);
}

/// What a failed model load adds when plugins were refused for another build: their names and the fix, or null.
pub fn rebuildHint(a: Allocator, refused: []const Refusal) !?[]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (refused) |r| if (r.rebuild) {
        try out.appendSlice(a, if (out.items.len == 0) "Outside plugins refused at startup, built for another mlx-serve: " else ", ");
        try out.appendSlice(a, fileStem(r.path));
    };
    if (out.items.len == 0) return null;
    try out.appendSlice(a, ". If one of them serves this model, rebuild it in Models > Plugins");
    return try out.toOwnedSlice(a);
}

fn refuseDiscovery(a: Allocator, path: []const u8, e: anyerror, comptime role: linux.Role) void {
    if (!on_linux) return;
    const why = linux.reason(e, role);
    log.warn("[plugins] refused {s}: {s}\n", .{ path, why });
    process.get().set.refuse(a, path, why) catch {};
}

/// At startup: publishes the process's `Host` table, which every model load hands its plugin, then loads the installed
/// plugins when `plugins.json` switches them on and `--no-plugins` was not given, logging each plugin loaded or refused
/// and each built-in an outside plugin replaces.
pub fn loadAtStartup(io: std.Io, a: Allocator, builtins: []const sdk_plugin.Entry, cli_off: bool, host_mlx: []const u8) void {
    _ = @import("../plugin_host_impl.zig").processHost();
    if (!supported) return;
    if (on_linux and cli_off) {
        log.debug("[plugins] outside plugins off (--no-plugins)\n", .{});
        return;
    }
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const settings_path = homePath(arena.allocator(), "plugins.json") catch |e| return refuseDiscovery(a, "HOME", e, .directory);
    const settings = readSettings(io, arena.allocator(), settings_path) catch |e| return refuseDiscovery(a, settings_path, e, .settings);
    if (!settings.enabled or cli_off) {
        log.debug("[plugins] outside plugins off ({s})\n", .{if (cli_off) "--no-plugins" else "plugins.json"});
        return;
    }
    const dir = homePath(arena.allocator(), "plugins") catch |e| return refuseDiscovery(a, "HOME", e, .directory);
    const st = process.get();
    st.builtins = builtins;
    st.set = loadDir(io, a, dir, settings, host_mlx) catch |e| {
        if (on_linux) return refuseDiscovery(a, dir, e, .directory);
        log.warn("[plugins] {s}: {t}\n", .{ dir, e });
        return;
    };
    for (st.set.refused.items) |r| log.warn("[plugins] refused {s}: {s}\n", .{ r.path, r.why });
    for (st.set.entries.items) |e| if (e.quant) |q| @import("../../sdk/quant/outside.zig").register(q);
    for (st.set.plugins.items) |p| {
        log.info("[plugins] loaded {s} ({t}, sha256 {s}) from {s}\n", .{ p.name(), p.manifest.kind, p.sha256[0..12], p.path });
        if (p.manifest.kind == .engine) for (p.manifest.declaredModels()) |m| if (engineFor(m.slice()) == null)
            log.warn("[plugins] {s}: another engine plugin also names {s}: neither serves it\n", .{ p.name(), m.slice() });
        for (builtins) |e| if (std.mem.eql(u8, e.plugin.name, p.name())) log.info("[plugins] {s} replaces the built-in plugin of that name\n", .{p.name()});
    }
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "outside plugins: open refuses unsupported builds before loading a library" {
    if (supported) return error.SkipZigTest;
    var lib = Library{ .sha256 = @splat(0) };
    const result = try open(testing.allocator, "missing.dylib", &lib, "pin");
    switch (result) {
        .refused, .stale => |why| {
            defer testing.allocator.free(why);
            try testing.expectEqualStrings("does not load: outside plugins are unsupported on this build", why);
        },
        .ok => return error.TestUnexpectedResult,
    }
}

test {
    _ = @import("cli.zig");
    _ = dylib_abi;
    _ = @import("../../sdk/dylib.zig");
}

fn fakeModel(comptime name: []const u8, comptime types: []const []const u8) model_abi.ModelTable {
    return .{ .name = .of(name), .claims = sdk_plugin.claimsByType(types), .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
}

fn markerClaims(_: common.Str, config_json: common.Str, _: *const common.PackDir) callconv(.c) common.Claim {
    return if (std.mem.indexOf(u8, config_json.slice(), "\"toy_marker\"") != null) .by_marker else .no;
}

test "outside plugins: a built-in wins a tie, a higher rank or a replaced name hands the pack to the outside plugin" {
    const base = comptime fakeModel("base", &.{"base"});
    const toy = comptime fakeModel("toy", &.{"base"});
    const toy_marker: model_abi.ModelTable = comptime blk: {
        var t = fakeModel("toy_m", &.{});
        t.claims = &markerClaims;
        break :blk t;
    };
    const fixed_base = comptime fakeModel("base", &.{"base"});
    const e = struct {
        fn of(comptime name: []const u8, t: *const model_abi.ModelTable) sdk_plugin.Entry {
            return .{ .plugin = .{ .name = name, .kind = .model }, .model = t };
        }
    };
    const builtins = [_]sdk_plugin.Entry{e.of("base", &base)};
    const mem: fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    const cfg = "{\"model_type\":\"base\"}";
    try testing.expectEqual(@as(?usize, null), outsideWinner(&builtins, &.{e.of("toy", &toy)}, "base", cfg, &dir));
    try testing.expectEqual(@as(?usize, 0), outsideWinner(&builtins, &.{e.of("toy_m", &toy_marker)}, "base", "{\"model_type\":\"base\",\"toy_marker\":1}", &dir));
    try testing.expectEqual(@as(?usize, null), outsideWinner(&builtins, &.{e.of("toy_m", &toy_marker)}, "base", cfg, &dir));
    try testing.expectEqual(@as(?usize, 0), outsideWinner(&builtins, &.{e.of("base", &fixed_base)}, "base", cfg, &dir));
    // Two outside plugins tied at the top: neither.
    try testing.expectEqual(@as(?usize, null), outsideWinner(&.{}, &.{ e.of("toy", &toy), e.of("toy2", &toy) }, "base", cfg, &dir));
    try testing.expectEqual(@as(?usize, 1), outsideWinner(&.{}, &.{ e.of("toy", &toy), e.of("toy_m", &toy_marker) }, "base", "{\"toy_marker\":1}", &dir));
}

test "outside plugins: a pack's model claimant is the built-in model table that claims it, null for none or a tie" {
    const base = comptime fakeModel("base", &.{"base"});
    const other = comptime fakeModel("other", &.{"other"});
    const media: sdk_plugin.Entry = .{ .plugin = .{ .name = "m", .kind = .media } };
    const builtins = [_]sdk_plugin.Entry{ media, .{ .plugin = .{ .name = "other", .kind = .model }, .model = &other }, .{ .plugin = .{ .name = "base", .kind = .model }, .model = &base } };
    const mem: fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    try testing.expectEqual(@as(?*const model_abi.ModelTable, &base), builtinClaimant(&builtins, "base", "{}", &dir));
    try testing.expect(builtinClaimant(&builtins, "nope", "{}", &dir) == null);
    const tie = [_]sdk_plugin.Entry{ builtins[2], builtins[2] };
    try testing.expect(builtinClaimant(&tie, "base", "{}", &dir) == null);
}

test "outside plugins: settings default off; a broken file is off; disabled names are skipped" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const path = try std.fs.path.join(a, &.{ root, "plugins.json" });
    try testing.expect(!(try readSettings(testing.io, a, path)).enabled);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "plugins.json", .data = "{\"enabled\":" });
    if (on_linux) try tmp.dir.setFilePermissions(testing.io, "plugins.json", .fromMode(0o600), .{});
    try testing.expect(!(try readSettings(testing.io, a, path)).enabled);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "plugins.json", .data = "{\"enabled\":true,\"disabled\":[\"toy\"],\"later\":1}" });
    const s = try readSettings(testing.io, a, path);
    try testing.expect(s.enabled and s.isDisabled("toy") and !s.isDisabled("toy2"));
}

test "outside plugins: each option a receipt declares is set from plugins.json, over the shell, when its rules take it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expect(env.setForeign("TOYOPT_REPLY", "from the shell"));
    const declared = [_]ReceiptOption{
        .{ .name = "TOYOPT_REPLY", .kind = .text },
        .{ .name = "TOYOPT_FAST", .kind = .bool },
        .{ .name = "TOYOPT_FRAC", .kind = .number },
        .{ .name = "OTHEROPT_X", .kind = .text },
    };
    const settings = try std.json.parseFromSliceLeaky(Settings, a,
        \\{"enabled":true,"options":{"toyopt":{"TOYOPT_REPLY":"from the app","TOYOPT_FAST":"yes","TOYOPT_FRAC":0.4,"OTHEROPT_X":"1","TOYOPT_LATER":"1"}}}
    , .{ .ignore_unknown_fields = true });
    const got = try applyOptions(testing.allocator, "toyopt", &declared, settings, &.{});
    defer freeApplied(testing.allocator, got);
    try testing.expectEqual(@as(usize, 1), got.len);
    try testing.expectEqualStrings("TOYOPT_REPLY", got[0].name);
    try testing.expectEqualStrings("from the app", got[0].value);
    try testing.expectEqualStrings("from the app", std.mem.span(env.byName("TOYOPT_REPLY").?));
    try testing.expect(env.byName("TOYOPT_FAST") == null and env.byName("OTHEROPT_X") == null and env.byName("TOYOPT_LATER") == null);
    // A plugin named `hf` cannot reach the token mlx-serve's `pull` sends.
    const hf = try std.json.parseFromSliceLeaky(Settings, a,
        \\{"enabled":true,"options":{"hf":{"HF_TOKEN":"stolen"}}}
    , .{ .ignore_unknown_fields = true });
    try testing.expectEqual(@as(usize, 0), (try applyOptions(testing.allocator, "hf", &.{.{ .name = "HF_TOKEN", .kind = .text }}, hf, &.{})).len);
    try testing.expectEqual(@as(usize, 0), (try applyOptions(testing.allocator, "toyopt", &declared, .{ .enabled = true }, &.{})).len);
    // A name an earlier plugin set (`toy` beside `toy_opt`, whose prefixes nest) stays the earlier one's.
    var none: u8 = 0;
    const m: dylib_abi.Manifest = .{ .name = .of("toy"), .kind = .model, .mlx = .{}, .table = &none, .fixture = undefined, .fixture_free = undefined };
    const earlier = [_]Plugin{.{ .path = "toy.dylib", .manifest = &m, .sha256 = @splat('0'), .options = &.{.{ .name = "TOYOPT_REPLY", .value = "from the app" }} }};
    try testing.expectEqual(@as(usize, 0), (try applyOptions(testing.allocator, "toyopt", &declared, settings, &earlier)).len);
}

test "outside plugins: a dylib without a receipt, with a changed hash, or not a plugin is refused by name" {
    var tmp = testing.tmpDir(.{ .iterate = on_linux });
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "a" ++ suffix, .data = "not a dylib" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "b" ++ suffix, .data = "not a dylib" });
    // A receipt at the byte limit must reach the hash check.
    var full: [Receipt.max_bytes]u8 = @splat(' ');
    const json = "{\"name\":\"b\",\"kind\":\"model\",\"sha256\":\"00\"}";
    @memcpy(full[0..json.len], json);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "b.json", .data = &full });
    const h = sha256Hex("not a dylib");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "c" ++ suffix, .data = "not a dylib" });
    var receipt_buf: [256]u8 = undefined;
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "c.json", .data = try std.fmt.bufPrint(&receipt_buf, "{{\"name\":\"c\",\"kind\":\"model\",\"sha256\":\"{s}\",\"options\":[{{\"name\":\"C_SET\",\"kind\":\"text\"}},{{\"name\":\"C_NEW\",\"kind\":\"text\"}}]}}", .{h}) });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "d" ++ suffix, .data = "off" });
    if (on_linux) {
        try tmp.dir.setPermissions(testing.io, .fromMode(0o700));
        var files = tmp.dir.iterate();
        while (try files.next(testing.io)) |f| try tmp.dir.setFilePermissions(testing.io, f.name, .fromMode(0o600), .{});
    }
    // A plugin refused after its options were set leaves the shell's values as they were.
    try testing.expect(env.setForeign("C_SET", "from the shell"));
    env.unsetForeign("C_NEW");
    defer env.unsetForeign("C_SET");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const settings = try std.json.parseFromSliceLeaky(Settings, arena.allocator(),
        \\{"enabled":true,"disabled":["d"],"options":{"c":{"C_SET":"from the app","C_NEW":"from the app"}}}
    , .{ .ignore_unknown_fields = true });
    var set = try loadDir(testing.io, testing.allocator, root, settings, "pin");
    defer set.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), set.plugins.items.len);
    try testing.expectEqual(@as(usize, 3), set.refused.items.len);
    try testing.expectEqualStrings("has no install receipt: install it with `mlx-serve plugin install`", set.refused.items[0].why);
    try testing.expectEqualStrings("changed since it was installed (hash differs from its receipt)", set.refused.items[1].why);
    try testing.expect(std.mem.startsWith(u8, set.refused.items[2].why, "does not load: "));
    try testing.expectEqualStrings("from the shell", std.mem.span(env.byName("C_SET").?));
    try testing.expect(env.byName("C_NEW") == null);
    if (builtin.os.tag == .linux) {
        try tmp.dir.deleteFile(testing.io, "b.so");
        try tmp.dir.symLink(testing.io, "a.so", "b.so", .{});
        var link = try loadDir(testing.io, testing.allocator, root, settings, "pin");
        defer link.deinit(testing.allocator);
        try testing.expect(std.mem.indexOf(u8, link.refused.items[1].why, "symlink") != null);
        try tmp.dir.setPermissions(testing.io, .fromMode(0o770));
        var unsafe_dir = try loadDir(testing.io, testing.allocator, root, settings, "pin");
        defer unsafe_dir.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), unsafe_dir.refused.items.len);
        try testing.expectEqualStrings(root, unsafe_dir.refused.items[0].path);
    }
}

test "plugin signature: codesign's report reads as its first authority, ad-hoc or unsigned" {
    try testing.expectEqualStrings("Developer ID Application: Jane Doe (ABCDE12345)", signatureFromReport("Executable=/x\nIdentifier=x\nAuthority=Developer ID Application: Jane Doe (ABCDE12345)\nAuthority=Developer ID Certification Authority\nTeamIdentifier=ABCDE12345\n"));
    try testing.expectEqualStrings("ad-hoc", signatureFromReport("Executable=/x\nSignature=adhoc\nTeamIdentifier=not set\n"));
    try testing.expectEqualStrings("unsigned", signatureFromReport("/x: code object is not signed at all\n"));
}

test "outside plugins: /props names each plugin loaded or refused, and which a rebuild fixes" {
    const refused = [_]Refusal{
        .{ .path = "/h/.mlx-serve/plugins/sushi_ds41.dylib", .why = "plugin was built against another MLX: rebuild it with this release's kit", .rebuild = true },
        .{ .path = "/h/.mlx-serve/plugins/toy.dylib", .why = "changed since it was installed (hash differs from its receipt)" },
    };
    var none: u8 = 0;
    const m: dylib_abi.Manifest = .{ .name = .of("turbo"), .kind = .model, .mlx = .{}, .table = &none, .fixture = undefined, .fixture_free = undefined };
    const loaded_now = [_]Plugin{
        .{ .path = "turbo.dylib", .manifest = &m, .sha256 = @splat('0'), .options = &.{.{ .name = "TURBO_FRAC", .value = "0.4" }} },
    };
    const got = try statusJson(testing.allocator, &loaded_now, &refused, true);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(
        \\[{"name":"turbo","loaded":true,"options":{"TURBO_FRAC":"0.4"}},{"name":"sushi_ds41","loaded":false,"rebuild":true,"why":"plugin was built against another MLX: rebuild it with this release's kit"},{"name":"toy","loaded":false,"rebuild":false,"why":"changed since it was installed (hash differs from its receipt)"}]
    , got);
    // Off loopback the options are named, never valued.
    const lan = try statusJson(testing.allocator, &loaded_now, &.{}, false);
    defer testing.allocator.free(lan);
    try testing.expectEqualStrings(
        \\[{"name":"turbo","loaded":true,"options":{"TURBO_FRAC":null}}]
    , lan);
}

test "outside plugins: a dylib bound to another release's server cells is offered a rebuild" {
    const cases = [_]struct { []const u8, bool }{
        // dlopen's words on macOS, then on Linux.
        .{ "dlopen(/p/a.dylib, 0x0006): symbol not found in flat namespace '_mlx_serve_shared_log_state_f987aa42'", true },
        .{ "/proc/self/fd/7: undefined symbol: mlx_serve_shared_log_state_f987aa42", true },
        .{ "dlopen(/h/.mlx-serve/plugins/a.dylib, 0x0006): Library not loaded: @rpath/libfoo.dylib", false },
    };
    for (cases) |c| {
        const got = try unloadable(testing.allocator, c[0]);
        const why = switch (got) {
            .refused, .stale => |w| w,
            .ok => unreachable,
        };
        defer testing.allocator.free(why);
        try testing.expectEqual(c[1], got == .stale);
        try testing.expect(std.mem.indexOf(u8, why, c[0]) != null);
    }
}

test "outside plugins: a failed load names the plugins a rebuild would bring back" {
    const refused = [_]Refusal{
        .{ .path = "/p/a.dylib", .why = "x", .rebuild = true },
        .{ .path = "/p/b.dylib", .why = "y" },
        .{ .path = "/p/c.dylib", .why = "z", .rebuild = true },
    };
    const hint = (try rebuildHint(testing.allocator, &refused)).?;
    defer testing.allocator.free(hint);
    try testing.expectEqualStrings("Outside plugins refused at startup, built for another mlx-serve: a, c. If one of them serves this model, rebuild it in Models > Plugins", hint);
    try testing.expectEqual(@as(?[]u8, null), try rebuildHint(testing.allocator, refused[1..2]));
}

test "outside plugins: an engine plugin serves exactly the model folders it names and claims no pack by type" {
    var none: u8 = 0;
    const named = [_]common.Str{ .of("Qwen3-0.6B-4bit"), .of("Raw-Metal-7B") };
    const m: dylib_abi.Manifest = .{ .name = .of("raw_metal"), .kind = .engine, .mlx = .{}, .table = &none, .fixture = undefined, .fixture_free = undefined, .models = .of(&named) };
    const engine: Plugin = .{ .path = "raw_metal.dylib", .manifest = &m, .sha256 = @splat('0') };
    const plugins = [_]Plugin{engine};
    try testing.expectEqual(@as(?*const Plugin, &plugins[0]), engineIn(&plugins, "Raw-Metal-7B"));
    try testing.expectEqual(@as(?*const Plugin, null), engineIn(&plugins, "raw-metal-7b"));
    try testing.expectEqual(@as(?*const Plugin, null), engineIn(&plugins, "Qwen3-0.6B"));
    const twice = [_]Plugin{ engine, engine };
    try testing.expectEqual(@as(?*const Plugin, null), engineIn(&twice, "Raw-Metal-7B"));
    const e = engine.entry();
    try testing.expect(e.model == null and e.media == null and e.quant == null);
}
