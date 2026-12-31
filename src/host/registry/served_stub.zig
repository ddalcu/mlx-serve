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
const families = @import("../../engines/splash/families.zig");
const loader = @import("../plugins/loader.zig");

pub const Row = struct {
    key: u64,
    record: owner.ServedContext,
    fingerprint: u64 = 0,
    /// The predicted engine takes a JSON schema and a forced tool call (llama.cpp, the Neural Engine and Splash
    /// do not).
    structured: bool = true,
    /// A GGUF whose load goes to Splash, and whether a projector goes with it.
    splash: bool = false,
    vision: bool = false,
};

/// As in `owner.begin`, a remembered decision needs both the key and the runtime to match: a new external draft can
/// change the runtime alone. MLX, its expert bank and the Neural Engine count as one, chosen between as the pack loads.
pub fn shown(remembered: *const owner.ServedContext, row: Row) owner.ServedContext {
    const same_engine = remembered.runtime == row.record.runtime or (oursToMove(remembered.runtime) and oursToMove(row.record.runtime));
    if (remembered.key != 0 and remembered.key == row.key and remembered.state == .decided and same_engine) return remembered.*;
    return row.record;
}

/// The runtimes one load of an MLX pack chooses among only once it runs (a bank, a Neural Engine that declines).
fn oursToMove(runtime: owner.Runtime) bool {
    return switch (runtime) {
        .mlx, .mlx_bank, .ane => true,
        .llama, .outside => false,
    };
}

/// The prediction for the pack at `path` (`gguf`: the registry holds it as a GGUF its engines serve), launched as
/// `launched` ("" = by no other name); null when nothing serves chat there.
pub fn predict(io: std.Io, a: std.mem.Allocator, launched: []const u8, path: []const u8, gguf: bool, ov: *const model_settings.Override, takes_splash: bool) ?Row {
    const launch = owner.launchNow();
    var in: owner.Inputs = .{
        .model_ctx = ov.ctx_size orelse 0,
        .launch_ctx = launch.ctx_size,
        .key = owner.keyOf(path, settingsKey(ov.*), launch),
    };
    const asked = owner.decide(in).manualTokens();
    var structured = true;
    var on_splash = false;
    var vision = false;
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
        const tower = served.splashTower(io, a, launched, path);
        defer if (tower) |t| a.free(t);
        const cfg = served.ggufConfig(a, file, tower != null) catch return null;
        defer a.free(cfg);
        const pick = served.splashPick(io, a, file, cfg, served.launchSplashAsk(launched, path, ov));
        const t = if (pick == .takes) blk: {
            a.free(pick.takes.draft);
            in.runtime = .outside;
            on_splash = true;
            vision = tower != null;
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
    return .{ .key = in.key, .record = owner.decide(in), .structured = structured, .splash = on_splash, .vision = vision };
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

/// What a row's prediction and its engines are read from, as one number: the pack dir's entries, the settings file and
/// the launch flags, and where Splash may take the pack, the pick (`takes_splash`, an MLX pack's), the drafts on
/// disk (`drafts`, `families.draftsStamp`) and the folders a GGUF's own draft and projector may lie in (`claim.ModelFiles`). Null when `path` is gone.
pub fn fingerprint(io: std.Io, a: std.mem.Allocator, launched: []const u8, path: []const u8, gguf: bool, ov: *const model_settings.Override, drafts: u64, takes_splash: bool) ?u64 {
    var h = std.hash.Wyhash.init(@intFromBool(gguf));
    const launch = @import("../http/server.zig").launch();
    const images = @import("../../engines/mlx/runtime/cold_load.zig").coldLoadVision(true);
    owner.hashAll(&h, .{ settingsKey(ov.*), drafts, takes_splash, images, launch.splash, launch.splash_ggufs });
    if (served.launchDrafter(path, ov.drafter)) |d| {
        if (stub_cache.stampOf(io, d)) |stamp| h.update(std.mem.asBytes(&stamp));
        // A relative `--drafter` has no stamp.
        owner.hashAll(&h, .{families.isValidDraftDir(io, d)});
    }
    if (gguf) {
        var folders: Folders = .{ .io = io, .a = a };
        defer folders.deinit();
        folders.addModel(launched) catch return null;
        folders.addModel(path) catch return null;
        for (folders.seen.keys()) |f| {
            if (stub_cache.stampOf(io, f)) |stamp| h.update(std.mem.asBytes(&stamp));
            owner.hashAll(&h, .{families.holdsDraft(io, a, f)});
        }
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

/// The folders around a model's `claim.ModelFiles`, told by names and links alone: no header is read.
const Folders = struct {
    io: std.Io,
    a: std.mem.Allocator,
    seen: std.StringArrayHashMapUnmanaged(void) = .empty,

    fn deinit(self: *Folders) void {
        for (self.seen.keys()) |f| self.a.free(f);
        self.seen.deinit(self.a);
    }

    /// `name`: a `.gguf` or its folder. Any file of a folder may be a link of its own and the one picked: a name does not
    /// always tell a model from a companion.
    fn addModel(self: *Folders, name: []const u8) !void {
        if (!std.fs.path.isAbsolute(name)) return;
        if (std.mem.endsWith(u8, name, ".gguf")) {
            try self.addAround(std.fs.path.dirname(name) orelse return);
            return self.addTarget(name);
        }
        const folder = gguf_files.trimTrailingSlash(name);
        try self.addAround(folder);
        var dir = std.Io.Dir.cwd().openDir(self.io, folder, .{ .iterate = true }) catch return;
        defer dir.close(self.io);
        var it = dir.iterate();
        while (it.next(self.io) catch null) |entry| {
            if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
            const file = try std.fs.path.join(self.a, &.{ folder, entry.name });
            defer self.a.free(file);
            try self.addTarget(file);
        }
    }

    fn addTarget(self: *Folders, file: []const u8) !void {
        const real = std.Io.Dir.cwd().realPathFileAlloc(self.io, file, self.a) catch return;
        defer self.a.free(real);
        try self.addAround(std.fs.path.dirname(real) orelse return);
    }

    fn addAround(self: *Folders, folder: []const u8) !void {
        for ([_]?[]const u8{ folder, std.fs.path.dirname(folder) }) |f| {
            const got = try self.seen.getOrPut(self.a, f orelse continue);
            if (got.found_existing) continue;
            errdefer _ = self.seen.pop();
            got.key_ptr.* = try self.a.dupe(u8, f.?);
        }
    }
};

/// Computes the prediction for `path` and keeps it, unless nothing it reads changed. Off the registry lock: it
/// reads files and engine headers.
/// `ov`: the model's settings entry, as the load will read it. `fp`: its `fingerprint`, null once `path` is gone.
pub fn refresh(io: std.Io, scratch: std.mem.Allocator, launched: []const u8, path: []const u8, gguf: bool, ov: *const model_settings.Override, takes_splash: bool, fp: ?u64) void {
    if (fp) |f| if (peek(io, path)) |kept| if (kept.fingerprint == f) return;
    var row = predict(io, scratch, launched, path, gguf, ov, takes_splash) orelse {
        // What the pack no longer says is not shown.
        shared.mutex.lockUncancelable(io);
        defer shared.mutex.unlock(io);
        if (shared.rows.fetchRemove(path)) |kept| shared.gpa.free(kept.key);
        return;
    };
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
    // MLX's own fallback holds the number it served; another engine's number is not this one's.
    remembered.key = 9;
    for ([_]owner.Runtime{ .ane, .mlx_bank, .outside, .llama }, [_]u32{ 262_144, 262_144, 1_048_576, 1_048_576 }) |runtime, want| {
        remembered.runtime = runtime;
        try testing.expectEqual(want, shown(&remembered, predicted).tokens);
    }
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
    const plain = predict(testing.io, testing.allocator, "", path, false, &none, false).?;
    try testing.expectEqual(@as(?u32, 32768), plain.record.advertised());
    // One --ctx-size for every model: clamped here to this model's maximum, by name.
    http.serverState().server_config.max_context_size = 65_536;
    const clamped = predict(testing.io, testing.allocator, "", path, false, &none, false).?;
    // A per-model ctx_size above it is refused before any load, by name.
    const too_big: model_settings.Override = .{ .ctx_size = 65_536 };
    const refused = predict(testing.io, testing.allocator, "", path, false, &too_big, false).?;
    try testing.expectEqual(owner.State.unservable, refused.record.state);
    try testing.expectEqual(@as(?u32, 32768), clamped.record.advertised());
    try testing.expectEqual(owner.Source.launch_flag_clamped, clamped.record.source);
}
