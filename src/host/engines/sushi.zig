//! Sushi (github.com/beamivalice/sushi) as an engine beside MLX: its release's `libsushi_engine.dylib`, staged by
//! `scripts/fetch-sushi.sh` and bundled beside the binary, serves STQ packs of the model types it runs. Every other
//! pack of those types stays on MLX.

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../../abi/engine.zig");
const log = @import("../../sdk/util/log.zig");

/// The app's Frameworks and the CLI's lib/ are rpaths of the binary; the build tree's lib/sushi is the dev one.
const lib_path = "@rpath/libsushi_engine.dylib";
/// Sushi exports the version 1 table under its own name, not `abi.entry_symbol`.
const entry_symbol = "sushi_engine_v1";
const model_types = [_][]const u8{ "qwen4_exp", "qwen4_moe", "deepseek_v41", "hy_v4_flash" };

/// Whether a parsed `config.json` is Sushi's: one of its model types, with `expert_quant.format` "stq".
pub fn claims(root: std.json.ObjectMap) bool {
    const mt = root.get("model_type") orelse return false;
    if (mt != .string) return false;
    for (model_types) |t| {
        if (std.mem.eql(u8, t, mt.string)) break;
    } else return false;
    const q = root.get("expert_quant") orelse return false;
    if (q != .object) return false;
    const f = q.object.get("format") orelse return false;
    return f == .string and std.mem.eql(u8, f.string, "stq");
}

/// Whether Sushi serves the pack at `dir`; false when its `config.json` does not read or parse.
pub fn serves(dir: []const u8) bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20)) catch return false;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return false;
    return v == .object and claims(v.object);
}

const State = struct { table: ?*const abi.Engine = null };
pub const process = @import("../../sdk/util/shared.zig").Shared(State, "sushi_engine", .{}, @This());

/// Sushi's engine table, loaded once; null (logged) when the dylib is missing or speaks another table version.
pub fn table() ?*const abi.Engine {
    const st = process.get();
    if (st.table) |t| return t;
    // Sushi ships only as a macOS dylib; elsewhere there is nothing to load (and Windows has no dlopen).
    if (comptime builtin.os.tag != .macos) return null;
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

fn parsed(a: std.mem.Allocator, json: []const u8) !std.json.ObjectMap {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{})).object;
}

test "sushi claims only STQ packs of its model types" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expect(claims(try parsed(a, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"stq\",\"k\":2}}")));
    try testing.expect(claims(try parsed(a, "{\"model_type\":\"hy_v4_flash\",\"expert_quant\":{\"format\":\"stq\"}}")));
    try testing.expect(!claims(try parsed(a, "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":4}}")));
    try testing.expect(!claims(try parsed(a, "{\"model_type\":\"qwen4_exp\",\"expert_quant\":{\"format\":\"exl3\"}}")));
    try testing.expect(!claims(try parsed(a, "{\"model_type\":\"glm5_next\",\"expert_quant\":{\"format\":\"stq\"}}")));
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
