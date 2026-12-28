//! Sushi (github.com/beamivalice/sushi) as an engine beside MLX: its release's `libsushi_engine.dylib`, staged by
//! `scripts/fetch-sushi.sh` and bundled beside the binary. Its own `probe` says which packs it serves; this file names
//! no model type.

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../../abi/engine.zig");
const PackDir = @import("../../abi/common.zig").PackDir;
const log = @import("../../sdk/util/log.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const modelTypeFromObject = @import("../../sdk/plugin.zig").modelTypeFromObject;
const Mutex = @import("../../sdk/util/os_mutex.zig").Mutex;
const FsPackDir = @import("../registry/pack_dir.zig").FsPackDir;
const discovery = @import("../registry/discovery.zig");
const outside_plugins = @import("../plugins/loader.zig");

/// The app's Frameworks and the CLI's lib/ are rpaths of the binary; the build tree's lib/sushi is the dev one.
const lib_path = "@rpath/libsushi_engine.dylib";
/// Sushi exports the version 1 table under its own name, not `abi.entry_symbol`.
const entry_symbol = "sushi_engine_v1";

/// Whether Sushi serves the pack at `dir` (absolute); false when its config does not read or parse.
pub fn serves(dir: []const u8) bool {
    return servesOn(table, dir);
}

fn servesOn(engine: *const fn () ?*const abi.Engine, dir: []const u8) bool {
    if (!std.fs.path.isAbsolute(dir)) return false;
    const io = std.Io.Threaded.global_single_threaded.io();
    var root = std.Io.Dir.openDirAbsolute(io, dir, .{}) catch return false;
    defer root.close(io);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = root.readFileAlloc(io, "config.json", a, .limited(4 << 20)) catch
        root.readFileAlloc(io, "params.json", a, .limited(4 << 20)) catch return false;
    const bytes = json_text.quoteNonFiniteIfNeeded(a, raw) catch return false;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return false;
    const fs: FsPackDir = .{ .io = io, .root = root };
    return v == .object and servesConfigOn(engine, dir, v.object, bytes, &fs.packDir());
}

/// `serves` for a config already read: `root` is `config_json` parsed.
pub fn servesConfig(dir: []const u8, root: std.json.ObjectMap, config_json: []const u8, pd: *const PackDir) bool {
    return servesConfigOn(table, dir, root, config_json, pd);
}

/// Sushi's probe also accepts packs an MLX plugin serves, so it is asked only about a pack its own converter wrote or
/// one no plugin claims.
fn servesConfigOn(engine: *const fn () ?*const abi.Engine, dir: []const u8, root: std.json.ObjectMap, config_json: []const u8, pd: *const PackDir) bool {
    const model_type = modelTypeFromObject(root);
    if (model_type.len == 0) return false;
    const own = marked(root);
    if (!own and (discovery.isSupportedModelTypeWith(model_type, config_json, pd) or outside_plugins.winner(model_type, config_json, pd) != null)) return false;
    // Without the engine a pack only Sushi reads is still its own: the load then names what is missing.
    const t = engine() orelse return own;
    var why: abi.Verdict = .{};
    return t.probe(.of(dir), .of(config_json), &why);
}

/// A config Sushi's converter wrote: STQ experts, or a `sushi_*` block.
fn marked(root: std.json.ObjectMap) bool {
    for (root.keys()) |k| if (std.mem.startsWith(u8, k, "sushi_")) return true;
    const q = root.get("expert_quant") orelse return false;
    if (q != .object) return false;
    const f = q.object.get("format") orelse return false;
    return f == .string and std.mem.eql(u8, f.string, "stq");
}

const State = struct { mu: Mutex = .{}, tried: bool = false, table: ?*const abi.Engine = null };
pub const process = @import("../../sdk/util/shared.zig").Shared(State, "sushi_engine", .{}, @This());

/// Sushi's engine table, loaded once, on any thread; null (logged once) when the dylib is missing or speaks another
/// table version.
pub fn table() ?*const abi.Engine {
    // Sushi ships only as a macOS dylib; elsewhere there is nothing to load (and Windows has no dlopen).
    if (comptime builtin.os.tag != .macos) return null;
    const st = process.get();
    st.mu.lock();
    defer st.mu.unlock();
    if (st.tried) return st.table;
    st.tried = true;
    const h = std.c.dlopen(lib_path, .{ .NOW = true, .LOCAL = true }) orelse {
        log.err("[sushi] {s} does not load: {s}\n", .{ lib_path, if (std.c.dlerror()) |e| std.mem.span(e) else "dlopen failed" });
        return null;
    };
    st.table = tableIn(h);
    return st.table;
}

/// The table a loaded dylib exports, or null (logged).
fn tableIn(h: *anyopaque) ?*const abi.Engine {
    const sym = std.c.dlsym(h, entry_symbol) orelse {
        log.err("[sushi] {s} exports no {s}\n", .{ lib_path, entry_symbol });
        return null;
    };
    const t: *const abi.Engine = @ptrCast(@alignCast(sym));
    if (!accepts(t)) {
        log.err("[sushi] engine table v{d} ({d} bytes); this host takes v{d}: update Sushi\n", .{ t.version, t.size, abi.version });
        return null;
    }
    return t;
}

fn accepts(t: *const abi.Engine) bool {
    return t.version == abi.version and t.size >= abi.Engine.min_size;
}

const testing = std.testing;

// Bar: no model type is named here, so a type a new Sushi adds needs no change in this host. The fake's probe accepts a
// config that says "fake".
test "sushi serves what its probe accepts: its own formats, and types no MLX plugin serves" {
    const engine = struct {
        const fake = @import("../../testing/fake_engine.zig").host_gpu_thread;
        fn staged() ?*const abi.Engine {
            return &fake;
        }
        fn missing() ?*const abi.Engine {
            return null;
        }
    };
    const cases = [_]struct { file: []const u8 = "config.json", json: []const u8, table: bool = true, want: bool }{
        .{ .json = "{\"model_type\":\"a_new_type\",\"expert_quant\":{\"format\":\"stq\"},\"x\":\"fake\"}", .want = true },
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"stq\"},\"x\":\"fake\"}", .want = true },
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"stq\"}}", .want = false },
        // Raw Mistral 5: params.json, no model_type, the format in a block of Sushi's own.
        .{ .file = "params.json", .json = "{\"hybrid_layer_pattern\":\"M-\",\"gdp\":{},\"sushi_mistral5_pack\":{},\"x\":\"fake\"}", .want = true },
        .{ .file = "params.json", .json = "{\"hybrid_layer_pattern\":\"M-\",\"gdp\":{},\"x\":\"fake\"}", .want = false },
        .{ .json = "{\"model_type\":\"a_new_type\",\"x\":\"fake\"}", .want = true },
        .{ .json = "{\"model_type\":\"a_new_type\"}", .want = false },
        // MLX serves these, whatever Sushi's probe says.
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":4},\"x\":\"fake\"}", .want = false },
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\"},\"x\":\"fake\"}", .want = false },
        .{ .json = "{\"x\":\"fake\"}", .want = false },
        .{ .json = "not json", .want = false },
        // No engine staged: a pack only Sushi reads stays its own, so the load names the missing engine.
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"stq\"}}", .table = false, .want = true },
        .{ .json = "{\"model_type\":\"a_new_type\"}", .table = false, .want = false },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = c.file, .data = c.json });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
        testing.expectEqual(c.want, servesOn(if (c.table) engine.staged else engine.missing, dir)) catch |e| {
            std.debug.print("{s}: {s}\n", .{ c.file, c.json });
            return e;
        };
    }
}

test "the staged sushi dylib exports a table this host takes" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const h = std.c.dlopen("lib/sushi/libsushi_engine.dylib", .{ .NOW = true, .LOCAL = true }) orelse return error.SkipZigTest;
    try testing.expect(tableIn(h) != null);
}

test "sushi takes only a table of this host's version" {
    var t = @import("../../testing/fake_engine.zig").host_gpu_thread;
    try testing.expect(accepts(&t));
    t.version = abi.version + 1;
    try testing.expect(!accepts(&t));
    t.version = abi.version;
    t.size = abi.Engine.min_size - 8;
    try testing.expect(!accepts(&t));
}
