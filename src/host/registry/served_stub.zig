//! What an unloaded `/v1/models` row says of its served context: the owner's `decide` over the inputs a host has
//! before any load (the pack's shell, the model's settings, the launch flags, and an in-tree or outside engine's
//! `context_for`), never a model plugin call. `refresh` runs off the registry lock and caches per model dir;
//! the render under the lock only `peek`s.

const std = @import("std");
const abi = @import("../../abi/engine.zig");
const owner = @import("served_context.zig");
const stub_cache = @import("stub_cache.zig");
const model_settings = @import("model_settings.zig");
const settingsKey = @import("model_settings_apply.zig").settingsKey;
const gguf_files = @import("../../sdk/quant/gguf/files.zig");
const engine_pick = @import("../../sdk/quant/gguf/engine_pick.zig");
const served = @import("../engines/served.zig");
const loader = @import("../plugins/loader.zig");

pub const Row = struct {
    key: u64,
    record: owner.ServedContext,
    fingerprint: u64 = 0,
    /// The predicted engine takes a JSON schema and a forced tool call (llama.cpp, the Neural Engine and Splash
    /// do not).
    structured: bool = true,
};

/// As in `owner.begin`, a remembered decision needs both the key and the runtime to match.
/// A new external draft can change the runtime alone.
pub fn shown(remembered: *const owner.ServedContext, row: Row) owner.ServedContext {
    if (remembered.key != 0 and remembered.key == row.key and remembered.runtime == row.record.runtime and remembered.state == .decided) return remembered.*;
    return row.record;
}

/// The prediction for the pack at `path` (`gguf`: the registry holds it as a GGUF its engines serve); null when
/// nothing serves chat there.
pub fn predict(io: std.Io, a: std.mem.Allocator, path: []const u8, gguf: bool, ov: *const model_settings.Override, takes_splash: bool) ?Row {
    const launch = owner.launchNow();
    var in: owner.Inputs = .{
        .model_ctx = ov.ctx_size orelse 0,
        .launch_ctx = launch.ctx_size,
        .key = owner.keyOf(path, settingsKey(ov.*), launch),
    };
    const asked = owner.decide(in).manualTokens();
    var structured = true;
    if (loader.engineFor(std.fs.path.basename(path))) |p| {
        const t: *const abi.Engine = @ptrCast(@alignCast(p.manifest.table));
        in.runtime = .outside;
        in.runtime_limit = engineAnswer(t, path, "", asked);
    } else if (@import("../engines/sushi.zig").serves(path)) {
        in.runtime = .outside;
        // Sushi 2.0 has no grammar sampler or forced tool gate. An open model reports its own caps.
        structured = false;
        in.runtime_limit = null;
    } else if (gguf) {
        const file = gguf_files.resolveGgufFile(io, a, path) catch return null;
        defer a.free(file);
        var info = engine_pick.readFromFile(io, a, file) catch return null;
        defer info.deinit(a);
        in.model_max = info.context_length;
        structured = false;
        const cfg = served.ggufConfig(a, file) catch return null;
        defer a.free(cfg);
        const pick = served.splashPick(io, a, file, cfg, served.launchSplashAsk(path, ov));
        const t = if (pick == .takes) blk: {
            a.free(pick.takes.draft);
            in.runtime = .outside;
            break :blk served.table(.splash);
        } else blk: {
            in.runtime = .llama;
            break :blk served.table(.llama);
        };
        in.runtime_limit = if (t) |e| engineAnswer(e, file, cfg, owner.decide(in).manualTokens()) else null;
    } else {
        const sm = stub_cache.stubMeta(io, a, path);
        if (!sm.found) return null;
        in.model_max = if (sm.served_pack) sm.context_cap else sm.max_position_embeddings;
        const ane = served.table(.ane).?;
        const splash = served.table(.splash).?;
        const launch_cfg = @import("../http/server.zig").launch();
        var v: abi.Verdict = .{};
        if (takes_splash) {
            in.runtime = .outside;
            in.runtime_limit = engineAnswer(splash, path, "", owner.decide(in).manualTokens());
            structured = false;
        } else if ((ov.aneChoice() orelse launch_cfg.ane) and ane.probe(abi.span(u8, path), .{}, &v)) {
            in.runtime = .ane;
            in.runtime_limit = engineAnswer(ane, path, "", owner.decide(in).manualTokens());
            structured = false;
        } else if (sm.streamed or (sm.experts_stream and ov.stream_experts != null)) {
            in.runtime = .mlx_bank;
            in.runtime_limit = null;
        }
    }
    return .{ .key = in.key, .record = owner.decide(in), .structured = structured };
}

/// What engine table `t` says it would open at `dir` for the asked context; null = it answers only once open.
fn engineAnswer(t: *const abi.Engine, dir: []const u8, config_json: []const u8, asked: u32) ?u32 {
    const f = t.contextFor() orelse return null;
    var host: abi.Host = .{ .ctx = undefined, .log = undefined, .wake = undefined };
    const o: abi.Open = .{ .model_dir = abi.span(u8, dir), .model_type = .{}, .config_json = abi.span(u8, config_json), .context = asked, .max_concurrent = 1, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = &host };
    var n: u32 = 0;
    return if (f(&o, &n).code == .ok) n else null;
}

const Cache = struct {
    gpa: std.mem.Allocator = std.heap.c_allocator,
    mutex: std.Io.Mutex = .init,
    rows: std.StringHashMapUnmanaged(Row) = .empty,
    /// Predictions computed (each read the pack and the settings).
    computed: u64 = 0,
};

var shared: Cache = .{};

/// What a prediction reads, as one number: the pack dir's entries, the settings, the launch flags and the Splash pick.
fn fingerprint(io: std.Io, a: std.mem.Allocator, path: []const u8, gguf: bool, ov: *const model_settings.Override, takes_splash: bool) ?u64 {
    var h = std.hash.Wyhash.init(@intFromBool(gguf));
    const settings_key = settingsKey(ov.*);
    h.update(std.mem.asBytes(&settings_key));
    // A draft in another model root can appear or disappear without touching the pack.
    h.update(std.mem.asBytes(&takes_splash));
    if (gguf) {
        // `predict` makes a GGUF's pick, from its header: the drafts it would find stand for it here.
        const drafts = @import("../../engines/splash/families.zig").draftsStamp(io, a, path, served.launchDrafter(path, ov.drafter), @import("../http/server.zig").launch().modelRoots());
        h.update(std.mem.asBytes(&drafts));
    }
    if (stub_cache.stampOf(io, path)) |dir_stamp| h.update(std.mem.asBytes(&dir_stamp)) else {
        // A `.gguf` registered as a file.
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return null;
        h.update(std.mem.asBytes(&st.size));
        h.update(std.mem.asBytes(&st.mtime.nanoseconds));
    }
    owner.hashAll(&h, owner.launchNow());
    return h.final();
}

/// Computes the prediction for `path` and keeps it, unless nothing it reads changed. Off the registry lock: it
/// reads files and engine headers.
/// `ov`: the model's settings entry, as the load will read it.
pub fn refresh(io: std.Io, scratch: std.mem.Allocator, path: []const u8, gguf: bool, ov: *const model_settings.Override, takes_splash: bool) void {
    const fp = fingerprint(io, scratch, path, gguf, ov, takes_splash);
    if (fp) |f| if (peek(io, path)) |kept| if (kept.fingerprint == f) return;
    var row = predict(io, scratch, path, gguf, ov, takes_splash) orelse return;
    row.fingerprint = fp orelse 0;
    shared.mutex.lockUncancelable(io);
    defer shared.mutex.unlock(io);
    shared.computed += 1;
    if (shared.rows.getPtr(path)) |r| {
        r.* = row;
        return;
    }
    const k = shared.gpa.dupe(u8, path) catch return;
    shared.rows.put(shared.gpa, k, row) catch shared.gpa.free(k);
}

/// The kept prediction for `path`; null until `refresh` has run for it. Reads nothing else.
pub fn peek(io: std.Io, path: []const u8) ?Row {
    shared.mutex.lockUncancelable(io);
    defer shared.mutex.unlock(io);
    return shared.rows.get(path);
}

/// Predictions computed so far (a test reads it to prove a render computed none).
pub fn computedCount(io: std.Io) u64 {
    shared.mutex.lockUncancelable(io);
    defer shared.mutex.unlock(io);
    return shared.computed;
}

// ── tests ──

const testing = std.testing;

test "served stub: a row shows the entry's record when a load decided it under the same key, else the prediction" {
    const predicted: Row = .{ .key = 9, .record = .{ .tokens = 1_048_576, .state = .decided } };
    var remembered: owner.ServedContext = .{};
    try testing.expectEqual(@as(u32, 1_048_576), shown(&remembered, predicted).tokens);
    remembered = .{ .tokens = 262_144, .state = .decided, .key = 9 };
    try testing.expectEqual(@as(u32, 262_144), shown(&remembered, predicted).tokens);
    remembered.key = 8;
    try testing.expectEqual(@as(u32, 1_048_576), shown(&remembered, predicted).tokens);
}

test "served stub: an unloaded pack shows its maximum, and one --ctx-size above it clamped by name" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\",\"hidden_size\":64,\"num_hidden_layers\":2,\"vocab_size\":100,\"max_position_embeddings\":32768}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const http = @import("../http/server.zig");
    const saved = http.serverState().server_config.max_context_size;
    defer http.serverState().server_config.max_context_size = saved;
    http.serverState().server_config.max_context_size = 0;
    const none: model_settings.Override = .{};
    const plain = predict(testing.io, testing.allocator, path, false, &none, false).?;
    try testing.expectEqual(@as(?u32, 32768), plain.record.advertised());
    // One --ctx-size for every model: clamped here to this model's maximum, by name.
    http.serverState().server_config.max_context_size = 65_536;
    const clamped = predict(testing.io, testing.allocator, path, false, &none, false).?;
    // A per-model ctx_size above it is refused before any load, by name.
    const too_big: model_settings.Override = .{ .ctx_size = 65_536 };
    const refused = predict(testing.io, testing.allocator, path, false, &too_big, false).?;
    try testing.expectEqual(owner.State.unservable, refused.record.state);
    try testing.expectEqual(@as(?u32, 32768), clamped.record.advertised());
    try testing.expectEqual(owner.Source.launch_flag_clamped, clamped.record.source);
}
