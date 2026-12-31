//! A plugin's comptime declaration (`Plugin`), the checks the generated registry runs on each plugin root, and the
//! claim over registered tables. MLX-free: a plugin's `config.zig` imports it.

const std = @import("std");
const common = @import("../abi/common.zig");
const model_abi = @import("../abi/plugin.zig");
const media_abi = @import("../abi/media.zig");
const quant_abi = @import("../abi/quant.zig");
const engine_abi = @import("../abi/engine.zig");
const dylib_abi = @import("../abi/dylib.zig");
const json_text = @import("util/json_text.zig");

const Str = common.Str;
const Claim = common.Claim;
const PackDir = common.PackDir;

/// `engine`: an outside plugin only (the kit's `_example_engine`), never in the registry.
pub const Kind = enum { model, media, quant, engine };

/// The declaration in a plugin's `plugin.zig` (`pub const plugin = sdk.Plugin{ ... }`). Beside it the root declares
/// `table` (the kind's table), `config` (its MLX-free `config.zig`, whose `claims` and, for a model, `parse` the
/// table points at) and `conformanceFixture` (the tiny pack the conformance suite runs).
pub const Plugin = struct {
    /// Equals the plugin's folder name.
    name: []const u8,
    kind: Kind,
    /// The config.json `model_type` values the plugin claims by type.
    claims: []const []const u8 = &.{},
    /// The checkpoints the gates load for this plugin.
    gate_models: []const []const u8 = &.{},
    /// An engine's models: the model folders it serves, by name, and no others.
    models: []const []const u8 = &.{},
    /// The settings it reads from its environment (`abi.dylib.Option`).
    options: []const Option = &.{},
};

/// `abi.dylib.Option` for a Zig root: `name` is the plugin's name upper-cased, `_`, then [A-Z0-9_].
pub const Option = struct { name: []const u8, kind: dylib_abi.OptionKind, default: []const u8 = "", help: []const u8 = "" };

pub fn Table(comptime kind: Kind) type {
    return switch (kind) {
        .model => model_abi.ModelTable,
        .media => media_abi.MediaTable,
        .quant => quant_abi.QuantTable,
        .engine => engine_abi.Engine,
    };
}

fn tableVersion(comptime kind: Kind) u32 {
    return switch (kind) {
        .model => model_abi.version,
        .media => media_abi.version,
        .quant => quant_abi.version,
        .engine => engine_abi.version,
    };
}

fn oneOf(s: []const u8, set: []const []const u8) bool {
    for (set) |t| if (std.mem.eql(u8, s, t)) return true;
    return false;
}

/// A model `claims` by `model_type` alone.
pub fn claimsByType(comptime types: []const []const u8) *const fn (Str, Str, *const PackDir) callconv(.c) Claim {
    return &struct {
        fn f(model_type: Str, _: Str, _: *const PackDir) callconv(.c) Claim {
            return if (oneOf(model_type.slice(), types)) .by_type else .no;
        }
    }.f;
}

/// A media `claims` by `model_type` alone.
pub fn mediaClaimsByType(comptime types: []const []const u8) *const fn (Str, *const PackDir) callconv(.c) Claim {
    return &struct {
        fn f(model_type: Str, _: *const PackDir) callconv(.c) Claim {
            return if (oneOf(model_type.slice(), types)) .by_type else .no;
        }
    }.f;
}

fn fnPtr(comptime f: anytype) if (@typeInfo(@TypeOf(f)) == .@"fn") *const @TypeOf(f) else @TypeOf(f) {
    return if (@typeInfo(@TypeOf(f)) == .@"fn") &f else f;
}

/// Compile errors naming what plugin root `M` in folder `folder` gets wrong.
pub fn check(comptime M: type, comptime folder: []const u8) void {
    comptime {
        const w = "plugin " ++ folder;
        if (!@hasDecl(M, "plugin") or @TypeOf(M.plugin) != Plugin) @compileError(w ++ ": no `pub const plugin: sdk.Plugin`");
        const p = M.plugin;
        if (!std.mem.eql(u8, p.name, folder)) @compileError(w ++ ": declares the name " ++ p.name ++ ", not its folder's");
        if (!@hasDecl(M, "table") or @TypeOf(M.table) != Table(p.kind)) @compileError(w ++ ": no `pub const table: " ++ @typeName(Table(p.kind)) ++ "`");
        if (M.table.size != @sizeOf(Table(p.kind)) or M.table.version != tableVersion(p.kind)) @compileError(w ++ ": table size or version is not this ABI's");
        if (p.kind == .engine) {
            // An engine claims nothing by type: it serves the models it names.
            if (p.models.len == 0) @compileError(w ++ ": an engine names the models it serves (`plugin.models`)");
        } else {
            if (!std.mem.eql(u8, M.table.name.slice(), p.name)) @compileError(w ++ ": its table is named " ++ M.table.name.slice());
            if (!@hasDecl(M, "config")) @compileError(w ++ ": no `pub const config = @import(\"config.zig\")`");
            if (fnPtr(M.config.claims) != M.table.claims) @compileError(w ++ ": table.claims is not config.zig's `claims`");
            if (p.kind == .model and fnPtr(M.config.parse) != M.table.parse) @compileError(w ++ ": table.parse is not config.zig's `parse`");
        }
        checkOptions(w, p);
        if (!@hasDecl(M, "conformanceFixture")) @compileError(w ++ ": no `conformanceFixture` for the conformance suite");
    }
}

/// `p`'s options against the manifest's rules, at comptime; the branch quota grows with them (a name and a text
/// default take hundreds of branches each).
pub fn checkOptions(comptime w: []const u8, comptime p: Plugin) void {
    comptime {
        @setEvalBranchQuota(1000 + 4000 * p.options.len);
        for (p.options) |o| {
            if (!dylib_abi.optionNameOk(p.name, o.name)) @compileError(w ++ ": option " ++ o.name ++ " is not named `<PLUGIN NAME>_` then [A-Z0-9_]");
            if (o.default.len > 0 and !dylib_abi.valueOk(o.kind, o.default)) @compileError(w ++ ": option " ++ o.name ++ "'s default is not a value of its kind");
        }
    }
}

test "sdk plugin: a plugin may declare 64 options" {
    comptime {
        var opts: [64]Option = undefined;
        for (&opts, 0..) |*o, i| o.* = .{ .name = "TURBOEXL3_GLM53F_OPT_" ++ [_]u8{ 'A' + i / 26, 'A' + i % 26 }, .kind = .number, .default = "0.25" };
        const all = opts;
        checkOptions("plugin turboexl3_glm53f", .{ .name = "turboexl3_glm53f", .kind = .quant, .options = &all });
    }
}

/// One registered plugin as the host sees it: its declaration and the one table of its kind.
pub const Entry = struct {
    plugin: Plugin,
    model: ?*const model_abi.ModelTable = null,
    media: ?*const media_abi.MediaTable = null,
    quant: ?*const quant_abi.QuantTable = null,
};

/// The registry's entries for `mods` (plugin roots), checked against their folder `names`.
pub fn entries(comptime mods: []const type, comptime names: []const []const u8) [mods.len]Entry {
    var out: [mods.len]Entry = undefined;
    inline for (mods, names, 0..) |M, name, i| {
        check(M, name);
        out[i] = .{ .plugin = M.plugin };
        switch (M.plugin.kind) {
            .model => out[i].model = &M.table,
            .media => out[i].media = &M.table,
            .quant => out[i].quant = &M.table,
            .engine => @compileError("plugin " ++ name ++ ": an engine is an outside plugin, never registered"),
        }
    }
    return out;
}

/// `-Dunits`: each plugin's metadata (from its MLX-free `config.zig`) with its table taken by the symbol its own
/// compile unit exports, so the host imports no plugin code.
pub fn externEntries(comptime metas: []const Plugin) [metas.len]Entry {
    var out: [metas.len]Entry = undefined;
    inline for (metas, 0..) |p, i| {
        const sym = common.exportName(p.name, tableVersion(p.kind));
        out[i] = .{ .plugin = p };
        switch (p.kind) {
            .model => out[i].model = @extern(*const model_abi.ModelTable, .{ .name = sym }),
            .media => out[i].media = @extern(*const media_abi.MediaTable, .{ .name = sym }),
            .quant => out[i].quant = @extern(*const quant_abi.QuantTable, .{ .name = sym }),
            .engine => @compileError("plugin " ++ p.name ++ ": an engine is an outside plugin, never registered"),
        }
    }
    return out;
}

/// Exports each registered table as `mlx_serve_plugin_<name>_v<version>`.
pub fn exportAll(comptime mods: []const type) void {
    inline for (mods) |M| @export(&M.table, .{ .name = common.exportName(M.plugin.name, tableVersion(M.plugin.kind)) });
}

fn stubMediaLoad(_: *const media_abi.LoadCtx, out: *common.Verdict) callconv(.c) ?*anyopaque {
    out.* = common.Verdict.refuse(.unsupported, "config-only test stub");
    return null;
}
fn stubMediaUnload(_: *anyopaque) callconv(.c) void {}
fn stubMediaStep(_: *anyopaque, _: *const media_abi.Request, _: *const media_abi.Progress) callconv(.c) common.Verdict {
    return common.Verdict.refuse(.unsupported, "config-only test stub");
}
fn stubMediaEncode(_: *anyopaque, _: *common.Str) callconv(.c) common.Verdict {
    return common.Verdict.refuse(.unsupported, "config-only test stub");
}

/// Exports config-only `MediaTable`s (`claims`, `caps`, `bill_*`, `speechInfo`, `modality`, `required_file` from `config.zig`;
/// load/step/encode stubbed) so a split test binary resolves `externEntries` without compiling those plugins' bodies.
pub fn exportMediaConfigStubs(comptime configs: []const type) void {
    inline for (configs) |C| {
        const S = struct {
            const table: media_abi.MediaTable = .{
                .name = common.Str.of(C.plugin.name),
                .claims = C.claims,
                .required_file = common.Str.of(C.required_file),
                .modality = C.modality,
                .caps = &C.caps,
                .bill_load = &C.billLoad,
                .bill_request = &C.billRequest,
                .load = &stubMediaLoad,
                .unload = &stubMediaUnload,
                .step = &stubMediaStep,
                .encode = &stubMediaEncode,
                .speech_info = if (@hasDecl(C, "speechInfo")) &C.speechInfo else null,
            };
        };
        @export(&S.table, .{ .name = common.exportName(C.plugin.name, media_abi.version) });
    }
}

fn stubModelBill(_: *const model_abi.Parsed, _: *const model_abi.Shape, out: *model_abi.Bill) callconv(.c) void {
    out.* = .{};
}
fn stubModelLoad(_: *const model_abi.LoadCtx, out: *common.Verdict) callconv(.c) ?*anyopaque {
    out.* = common.Verdict.refuse(.unsupported, "config-only test stub");
    return null;
}
fn stubModelUnload(_: *anyopaque) callconv(.c) void {}
fn stubModelForward(_: *anyopaque, _: *const model_abi.Forward, _: *model_abi.ForwardOut) callconv(.c) common.Verdict {
    return common.Verdict.refuse(.unsupported, "config-only test stub");
}

/// Exports config-only `ModelTable`s (`claims`, `parse`, `free_parsed` from `config.zig`; load/forward stubbed)
/// so a media-only split test binary resolves `externEntries` without compiling LLM plugin bodies.
pub fn exportModelConfigStubs(comptime configs: []const type) void {
    inline for (configs) |C| {
        const S = struct {
            const table: model_abi.ModelTable = .{
                .name = common.Str.of(C.plugin.name),
                .claims = C.claims,
                .parse = &C.parse,
                .free_parsed = &C.freeParsed,
                .bill = &stubModelBill,
                .load = &stubModelLoad,
                .unload = &stubModelUnload,
                .forward = &stubModelForward,
                .cache = &.{},
                .weights = &.{},
            };
        };
        @export(&S.table, .{ .name = common.exportName(C.plugin.name, model_abi.version) });
    }
}

/// Each entry's claim on one pack, into `out` (one per entry). Quant plugins claim no packs.
pub fn claimsOf(list: []const Entry, model_type: []const u8, config_json: []const u8, dir: *const PackDir, out: []Claim) []Claim {
    for (list, out[0..list.len]) |e, *c| c.* = if (e.model) |t|
        t.claims(Str.of(model_type), Str.of(config_json), dir)
    else if (e.media) |t|
        t.claims(Str.of(model_type), dir)
    else
        .no;
    return out[0..list.len];
}

/// The root `model_type` of a config.json (or inferred `"mistral_large5"` for a raw Mistral 5 `params.json`
/// carrying both `hybrid_layer_pattern` and `gdp`); empty when none or not JSON.
pub fn modelTypeOf(a: std.mem.Allocator, config_json: []const u8) ![]const u8 {
    const clean = try json_text.quoteNonFiniteIfNeeded(a, config_json);
    const val = std.json.parseFromSliceLeaky(std.json.Value, a, clean, .{}) catch |e| switch (e) {
        error.OutOfMemory => return e,
        else => return "",
    };
    if (val != .object) return "";
    return modelTypeFromObject(val.object);
}

/// Root `model_type`, or `"mistral_large5"` for a raw Mistral 5 `params.json` (`hybrid_layer_pattern` + `gdp`).
pub fn modelTypeFromObject(root: std.json.ObjectMap) []const u8 {
    if (root.get("model_type")) |v| if (v == .string and v.string.len > 0) return v.string;
    if (root.get("hybrid_layer_pattern")) |pat| if (pat == .string and pat.string.len > 0) {
        if (root.get("gdp")) |gdp| if (gdp == .object) return "mistral_large5";
    };
    return "";
}

// ── tests ──

const testing = std.testing;

test "sdk plugin: claims by type answers its own types only" {
    const f = claimsByType(&.{ "laguna", "laguna_text" });
    const dir: PackDir = undefined;
    try testing.expectEqual(Claim.by_type, f(Str.of("laguna_text"), .{}, &dir));
    try testing.expectEqual(Claim.no, f(Str.of("laguna2"), .{}, &dir));
    const g = mediaClaimsByType(&.{"flux2"});
    try testing.expectEqual(Claim.by_type, g(Str.of("flux2"), &dir));
    try testing.expectEqual(Claim.no, g(.{}, &dir));
}

test "sdk plugin: the root model_type of a config, empty for none or for a broken file" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqualStrings("laguna", try modelTypeOf(arena.allocator(), "{\"model_type\":\"laguna\",\"x\":[1]}"));
    try testing.expectEqualStrings("nemotron_h", try modelTypeOf(arena.allocator(), "{\"time_step_limit\":[0.0,Infinity],\"x\":NaN,\"model_type\":\"nemotron_h\"}"));
    try testing.expectEqualStrings("mistral_large5", try modelTypeOf(arena.allocator(), "{\"hybrid_layer_pattern\":\"M-M*E\",\"gdp\":{\"n_qk_heads\":24}}"));
    try testing.expectEqualStrings("", try modelTypeOf(arena.allocator(), "{\"hybrid_layer_pattern\":\"M-M*E\"}"));
    try testing.expectEqualStrings("", try modelTypeOf(arena.allocator(), "{\"text_config\":{\"model_type\":\"q\"}}"));
    try testing.expectEqualStrings("", try modelTypeOf(arena.allocator(), "{"));
}
