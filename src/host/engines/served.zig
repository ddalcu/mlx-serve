//! The engines beside MLX (llama.cpp, the Neural Engine, Sushi, an outside engine plugin), each behind its
//! `abi/engine.zig` table: which one serves a model, and one opened model on its registry entry. Requests reach it
//! through `requests.zig`.

const std = @import("std");
const build_options = @import("build_options");
const abi = @import("../../abi/engine.zig");
const engine_pick = @import("../../sdk/quant/gguf/engine_pick.zig");
const load_progress = @import("../registry/load_progress.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const log = @import("../../sdk/util/log.zig");
const glp = @import("../../sdk/weights/glp.zig");
const lora = @import("../../sdk/weights/lora.zig");
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const splash_families = @import("../../engines/splash/families.zig");
const splash_engine = @import("../../engines/splash/engine.zig");
const preflight = @import("../../engines/mlx/runtime/preflight.zig");
const model_settings = @import("../registry/model_settings.zig");
const env = @import("../../env.zig");
const distributed = @import("../../engines/mlx/cluster/distributed.zig");
const cold_load = @import("../../engines/mlx/runtime/cold_load.zig");
const metrics_mod = @import("../metrics/metrics.zig");

/// Which engine serves an opened model: the Model Settings `engine` spellings, and `plugin` (an outside engine plugin,
/// for the models it names; never a setting). `.mlx` has no table here.
pub const Kind = enum { mlx, ane, llama, sushi, splash, plugin };

/// The table serving `kind`; null for MLX, an outside plugin's (`loader.engineFor`) and an engine this build leaves out.
pub fn table(kind: Kind) ?*const abi.Engine {
    return switch (kind) {
        .mlx, .plugin => null,
        .llama => if (build_options.llama_engine) &@import("../../engines/llama/engine.zig").table else null,
        .ane => &@import("../../engines/ane/engine.zig").table,
        .sushi => @import("sushi.zig").table(),
        .splash => &splash_engine.table,
    };
}

/// How a refusal names the engine.
pub fn displayName(kind: Kind) []const u8 {
    return switch (kind) {
        .mlx => "MLX",
        .llama => "the embedded llama.cpp engine (GGUF)",
        .ane => "the Neural Engine",
        .sushi => "Sushi",
        .splash => "Splash (Metal 4)",
        .plugin => "an outside engine plugin",
    };
}

pub fn fromGguf(e: engine_pick.Engine) Kind {
    return switch (e) {
        .llama => .llama,
    };
}

/// Whether an MLX pack asks for the Neural Engine: its `ane` setting, else `--ane`.
pub fn aneWanted(config: anytype, flag: bool) bool {
    return config.ane_override orelse flag;
}

/// What decides whether Splash takes a pack on this launch.
pub const SplashAsk = struct {
    /// Model Settings `engine`: true = splash, false = another engine, null = automatic.
    setting: ?bool,
    /// Off under `--no-splash`.
    launch_on: bool,
    /// The pack asks for the Neural Engine.
    ane: bool,
    /// The drafter the launch or Model Settings chose: "" = none, null = find one.
    drafter: ?[]const u8,
    /// Folders searched for a draft beside the pack's own.
    roots: []const []const u8 = &.{},
    /// Whether this Mac and this build can run Splash at all.
    available: *const fn (std.Io, std.mem.Allocator) bool = splash_families.available,
};

pub const SplashPick = union(enum) {
    /// The caller frees `draft`.
    takes: struct { family: splash_families.Family, draft: []u8 },
    /// Everything fits, but no draft is on disk and none was named.
    needs_draft: splash_families.Family,
    /// Why not.
    declines: []const u8,
};

pub const DraftOffer = splash_families.DraftOffer;

/// One rule for the load and for `/v1/models`. Automatic mode also leaves to MLX (or the Neural Engine) what
/// Splash lacks: `--ane`, a cluster, GLP and LoRA.
pub fn splashPick(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, config_json: []const u8, ask: SplashAsk) SplashPick {
    if (ask.setting == false) return .{ .declines = "its engine setting names another engine" };
    if (ask.setting == null) {
        if (!ask.launch_on) return .{ .declines = "--no-splash" };
        if (ask.ane) return .{ .declines = "the pack asks for the Neural Engine" };
        if (distributed.isActive()) return .{ .declines = "a cluster is active" };
        if (glp.launchFor(dir)) |armed| {
            glp.releaseVector(armed.vector);
            return .{ .declines = "a GLP vector is armed" };
        }
        if (lora.launchFor(dir).any()) return .{ .declines = "a LoRA adapter is armed" };
    }
    if (ask.drafter) |d| if (d.len == 0) return .{ .declines = "Splash needs a DFlash2 draft and the drafter is off" };
    const family = splash_families.matchDir(io, gpa, dir, config_json) orelse return .{ .declines = "Splash does not serve this architecture or quantization" };
    if (!ask.available(io, gpa)) return .{ .declines = "Splash needs macOS 26.4+ on an M3 or later and its bundled binary" };
    const draft = splash_families.findDraft(io, gpa, family, dir, ask.drafter, ask.roots) orelse
        return if (ask.drafter == null) .{ .needs_draft = family } else .{ .declines = "no matching DFlash2 draft on disk" };
    return .{ .takes = .{ .family = family, .draft = draft } };
}

/// The ask a load of `dir` makes on this launch with the model's settings `ov`.
pub fn launchSplashAsk(dir: []const u8, ov: *const model_settings.Override) SplashAsk {
    const l = @import("../http/server.zig").launch();
    return .{
        .setting = ov.splashChoice(),
        .launch_on = l.splash,
        .ane = ov.aneChoice() orelse l.ane,
        .drafter = launchDrafter(dir, ov.drafter),
        .roots = l.modelRoots(),
    };
}

/// `family`'s draft for the pack at `dir`, only where the load preflight would pass with it in `capacity` bytes: a
/// download that could not move the pack to Splash is not offered.
pub fn fittingOffer(io: std.Io, family: splash_families.Family, dir: []const u8, capacity: u64) ?DraftOffer {
    const offer = family.draftOffer() orelse return null;
    const need = splash_engine.dirSafetensorsBytes(io, dir) + offer.bytes;
    return if (preflight.memInsufficientForLoad(need, capacity)) null else offer;
}

/// What the load preflight could grant Splash on this Mac with nothing else resident (0 = unknown, never too small).
pub fn splashCapacity(resident_cap: u64) u64 {
    return splashBudget(preflight.loadGpuLimit(), resident_cap, 0);
}

/// The draft `/v1/models` offers for the pack at `dir`: Splash would take it with that draft on disk.
pub fn splashOffer(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, ask: SplashAsk, capacity: u64) ?DraftOffer {
    return splashStatus(io, gpa, dir, ask, capacity).offer;
}

pub const SplashStatus = struct {
    takes: bool = false,
    offer: ?DraftOffer = null,
};

/// One draft search answers both the load prediction and the download offer. A pack can have neither.
pub fn splashStatus(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, ask: SplashAsk, capacity: u64) SplashStatus {
    if (!ask.available(io, gpa)) return .{}; // spares a Mac without Splash the config read
    switch (splashPick(io, gpa, dir, "", ask)) {
        .needs_draft => |family| return .{ .offer = fittingOffer(io, family, dir, capacity) },
        .takes => |t| {
            gpa.free(t.draft);
            return .{ .takes = true };
        },
        .declines => return .{},
    }
}

/// The one line a load logs when only the missing draft keeps the pack on MLX.
pub fn missingDraftNote(buf: []u8, dir: []const u8, offer: DraftOffer) []const u8 {
    return std.fmt.bufPrint(buf, "[splash] {s}: using MLX, not Splash: its DFlash2 draft is not on disk. For Splash run `mlx-serve pull {s}` ({d:.1} GB) and load the model again. Draft license: {s}", .{
        dir, offer.repo, @as(f64, @floatFromInt(offer.bytes)) / 1e9, offer.license,
    }) catch "[splash] using MLX: the DFlash2 draft is not on disk";
}

/// The drafter a load of `dir` takes on this launch with the model's `setting`: "" = none, null = find one.
pub fn launchDrafter(dir: []const u8, setting: ?[]const u8) ?[]const u8 {
    const l = @import("../http/server.zig").launch();
    return cold_load.drafterFor(l.no_drafter, cold_load.coldLoadDrafterDir(l.no_drafter, l.primary_model_dir, l.drafter_dir, dir), setting);
}

/// What a Splash load may wire in all: what the OS grants now (`avail`, 0 = unknown), no more than
/// `--max-resident-mem` (`cap`, 0 = off) leaves beside `resident`. 0 = Splash's own limit.
pub fn splashBudget(avail: u64, cap: u64, resident: u64) u64 {
    if (cap == 0) return avail;
    const room = @max(cap -| resident, 1);
    return if (avail == 0) room else @min(avail, room);
}

/// Sushi and Splash accept the host's full queue unless the user set an explicit concurrency limit.
pub fn engineRequests(asked: ?u32, queue_cap: u32) u32 {
    return @max(asked orelse queue_cap, 1);
}

/// Splash's `--kv-format` for a model's own `kv_quant`: "" (Splash's default, INT8) when it sets none, null when
/// `family` has no KV that narrow.
pub fn splashKvFormat(family: splash_families.Family, setting: ?KVQuantConfig) ?[]const u8 {
    const kv = setting orelse return "";
    if (!kv.isQuant()) return "bf16";
    if (kv.bits == 8) return "int8";
    return switch (family) {
        .qwen4_35b => "nvfp4",
        .muse_glimmer_30b => "q4_gs32_zpf16",
        else => null,
    };
}

/// Splash's `--activations` for a model's own `int8_prefill`: "" (the family's default) when it sets none.
pub fn splashActivations(setting: ?bool) []const u8 {
    return if (setting) |int8| (if (int8) "auto" else "bf16") else "";
}

/// `meta.kv_quant` of a model on Splash, which holds INT8 KV however an 8-bit setting spells it.
pub fn splashKvName(setting: ?KVQuantConfig) []const u8 {
    const kv = setting orelse return "8";
    return if (kv.bits == 8) "8" else kv.wireName();
}

/// What the host's metrics sum across the engines beside MLX: requests not yet prefilled, their prompt tokens
/// (`abi.Progress.prefill_*`), tokens generated by the ones decoding.
pub const Gauges = struct {
    prefilling: std.atomic.Value(u64) = .init(0),
    prefill_todo: std.atomic.Value(u64) = .init(0),
    prefill_done: std.atomic.Value(u64) = .init(0),
    generated: std.atomic.Value(u64) = .init(0),
};

/// One opened model. Lives on the heap from `open` to `close`: the engine holds `&host`.
pub const Served = struct {
    gpa: std.mem.Allocator,
    kind: Kind,
    table: *const abi.Engine,
    handle: *anyopaque,
    info: abi.Info,
    host: abi.Host,
    progress: *load_progress.Progress,
    gauges: *Gauges,
    metrics: ?*metrics_mod.Metrics,
    /// It has reported a prefill's progress; one that never does is counted when a prompt is read (`onEvent`).
    reports_prefill: std.atomic.Value(bool) = .init(false),

    pub const Spec = struct {
        model_dir: []const u8,
        model_type: []const u8 = "",
        context: u32 = 0,
        max_concurrent: u32 = 1,
        settings_json: []const u8 = "",
        config_json: []const u8 = "",
        memory_budget: u64 = 0,
    };

    /// Opens `kind` on `spec`; a refusal is the engine's own error by name (`OpenError`), logged.
    pub fn open(gpa: std.mem.Allocator, kind: Kind, spec: Spec, progress: *load_progress.Progress, gauges: *Gauges, metrics: ?*metrics_mod.Metrics) !*Served {
        return openTable(gpa, kind, table(kind) orelse return error.EngineUnavailable, spec, progress, gauges, metrics);
    }

    /// `open` on table `t`; an outside plugin's (`.plugin`) runs its own runtime on its own thread, or is refused.
    pub fn openTable(gpa: std.mem.Allocator, kind: Kind, t: *const abi.Engine, spec: Spec, progress: *load_progress.Progress, gauges: *Gauges, metrics: ?*metrics_mod.Metrics) !*Served {
        // A launch's GLP vector is never dropped: an engine beside MLX steers nothing, so the model is refused by name.
        if (glp.launchFor(spec.model_dir)) |armed| {
            defer glp.releaseVector(armed.vector);
            log.err("[glp] {s}: {s} applies no GLP vector; serve the model on the MLX path or drop --glp\n", .{ spec.model_dir, displayName(kind) });
            return error.GlpUnsupported;
        }
        if (lora.launchFor(spec.model_dir).any()) {
            log.err("[lora] {s}: {s} applies no LoRA adapter; serve the model on the MLX path or drop --lora\n", .{ spec.model_dir, displayName(kind) });
            return error.LoraUnsupported;
        }
        const s = try gpa.create(Served);
        errdefer gpa.destroy(s);
        s.* = .{
            .gpa = gpa,
            .kind = kind,
            .table = t,
            .handle = undefined,
            // An engine may fill `Info` member by member: nothing it leaves is garbage the host then logs.
            .info = .{ .name = .{}, .version = .{}, .caps = .{}, .threading = .own_thread, .context_window = 0, .max_concurrent = 0, .embedding_dims = 0, .eos = .{}, .startup = .{} },
            .host = .{ .ctx = s, .log = hostLog, .wake = hostWake, .progress = hostProgress },
            .progress = progress,
            .gauges = gauges,
            .metrics = metrics,
        };
        const o: abi.Open = .{
            .model_dir = abi.span(u8, spec.model_dir),
            .model_type = abi.span(u8, spec.model_type),
            .config_json = abi.span(u8, spec.config_json),
            .context = spec.context,
            .max_concurrent = spec.max_concurrent,
            .memory_budget = spec.memory_budget,
            .settings_json = abi.span(u8, spec.settings_json),
            .options_json = .{},
            .host = &s.host,
        };
        var v: abi.Verdict = .{};
        s.handle = t.open(&o, &s.info, &v) orelse {
            log.err("[{s}] engine open failed: {s}\n", .{ @tagName(kind), abi.items(u8, v.why) });
            return openError(abi.items(u8, v.why));
        };
        if ((kind == .plugin or kind == .sushi or kind == .splash) and (s.info.threading != .own_thread or t.step != null)) {
            log.err("[plugin] {s}: an outside engine runs its own runtime on its own thread (`Threading.own_thread`)\n", .{abi.items(u8, s.info.name)});
            t.close(s.handle);
            return error.EngineNotOwnThread;
        }
        log.info("[{s}] {s}\n", .{ @tagName(kind), abi.items(u8, s.info.startup) });
        return s;
    }

    /// Cancels and finishes every request, then frees the engine.
    pub fn close(s: *Served) void {
        s.table.close(s.handle);
        s.gpa.destroy(s);
    }

    pub fn caps(s: *const Served) abi.Caps {
        return s.info.caps;
    }

    /// False once the engine lost its runtime and serves nothing until it is opened again.
    pub fn alive(s: *const Served) bool {
        const f = s.table.aliveFn() orelse return true;
        return f(s.handle);
    }

    /// What the engine holds now (its weights, KV and caches; outside MLX's counters).
    pub fn memory(s: *const Served) abi.Memory {
        var m: abi.Memory = .{};
        s.table.memory(s.handle, &m);
        return m;
    }

    pub fn residentBytes(s: *const Served) u64 {
        return s.memory().active;
    }

    /// `text` through the engine's own vocabulary; `specials` adds the model's BOS where the engine has one.
    pub fn tokenize(s: *const Served, gpa: std.mem.Allocator, text: []const u8, specials: bool) ![]u32 {
        const f = s.table.tokenize orelse return error.NoTokenizer;
        return fill(gpa, text.len + 8, f, .{ s.handle, abi.span(u8, text), specials });
    }

    /// The engine's own chat template over `chat_json` (`Caps.owns_template`).
    pub fn render(s: *const Served, gpa: std.mem.Allocator, chat_json: []const u8) ![]u32 {
        const f = s.table.render orelse return error.NoChatTemplate;
        return fill(gpa, chat_json.len + 64, f, .{ s.handle, abi.span(u8, chat_json) });
    }

    /// Each id's bytes, concatenated.
    pub fn decode(s: *const Served, gpa: std.mem.Allocator, ids: []const u32) ![]u8 {
        const f = s.table.token_bytes orelse return error.NoTokenizer;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |id| try out.appendSlice(gpa, abi.items(u8, f(s.handle, id)));
        return out.toOwnedSlice(gpa);
    }

    /// Append a single id's bytes into caller-owned `out` (reusing its capacity).
    pub fn decodeAppend(s: *const Served, gpa: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
        const f = s.table.token_bytes orelse return error.NoTokenizer;
        try out.appendSlice(gpa, abi.items(u8, f(s.handle, id)));
    }

    /// The model's own chat template (a GGUF's embedded one); null when the engine ships none.
    pub fn chatTemplate(s: *const Served) ?[]const u8 {
        const f = s.table.chat_template orelse return null;
        const t = abi.items(u8, f(s.handle));
        return if (t.len == 0) null else t;
    }

    /// The ids a prompt may carry: the engine's vocabulary when it owns one.
    pub fn vocabSize(s: *const Served) u32 {
        return s.info.vocab_size;
    }
};

/// The errors the engines' opens name: a load failure keeps its name on the entry and in the 503.
pub const OpenError = error{ EngineOpenFailed, SplitGgufUnsupported, SessionCreateFailed, KernelExtractionFailed, OutOfMemory, AneUnavailable, UnsupportedArch, LoadFailed, InvalidSettings, GlpUnsupported };

fn openError(why: []const u8) OpenError {
    inline for (@typeInfo(OpenError).error_set.error_names.?) |name| if (std.mem.eql(u8, why, name)) return @field(OpenError, name);
    return error.EngineOpenFailed;
}

/// Calls a fill-style entry point (`out`, `cap` last, the full count returned) until its output fits.
fn fill(gpa: std.mem.Allocator, guess: usize, f: anytype, args: anytype) ![]u32 {
    var cap = guess;
    while (true) {
        const buf = try gpa.alloc(u32, cap);
        const n = @call(.auto, f, args ++ .{ buf.ptr, cap });
        if (n <= cap) return if (gpa.resize(buf, n)) buf[0..n] else blk: {
            defer gpa.free(buf);
            break :blk try gpa.dupe(u32, buf[0..n]);
        };
        gpa.free(buf);
        cap = n;
    }
}

/// The Host an engine sees before it is opened (`probe`'s and `load_bytes`'s `Open`): it logs, `wake` does nothing, and
/// no progress is shown. `ctx` is never read.
pub fn loadHost(ctx: *anyopaque) abi.Host {
    return .{ .ctx = ctx, .log = hostLog, .wake = hostWake };
}

fn hostLog(_: *anyopaque, level: u8, msg: abi.Str) callconv(.c) void {
    const m = abi.items(u8, msg);
    if (level == 0) log.err("{s}\n", .{m}) else log.info("{s}\n", .{m});
}

fn hostWake(_: *anyopaque) callconv(.c) void {}

fn hostProgress(ctx: *anyopaque, what: abi.Progress, n: i64) callconv(.c) void {
    const s: *Served = @ptrCast(@alignCast(ctx));
    const delta: u64 = @bitCast(n);
    switch (what) {
        .load_total => s.progress.begin(.ane_programs, @intCast(@max(n, 0)), io_util.nowMsMonotonic(std.Io.Threaded.global_single_threaded.io())),
        .load_done => s.progress.add(delta),
        .load_slow => s.progress.compiling.store(true, .monotonic),
        .prefill_todo => _ = s.gauges.prefill_todo.fetchAdd(delta, .monotonic),
        .prefill_done => {
            _ = s.gauges.prefill_done.fetchAdd(delta, .monotonic);
            // What an engine takes back when a prefill ends was read all the same. A 0 says that reports will come.
            if (n >= 0) if (s.metrics) |m| {
                s.reports_prefill.store(true, .monotonic);
                m.prefillEnded(null, delta);
            };
        },
    }
}

// ── tests ──

const testing = std.testing;

test "an engine's prefill progress counts as read, and stays read when the engine takes it back" {
    var m = metrics_mod.Metrics.init();
    var gauges: Gauges = .{};
    var s: Served = undefined;
    s.gauges = &gauges;
    s.metrics = &m;
    s.reports_prefill = .init(false);
    hostProgress(&s, .prefill_done, 0);
    try testing.expect(s.reports_prefill.load(.monotonic));
    for ([_]i64{ 512, 88, -600, 40 }) |n| hostProgress(&s, .prefill_done, n);
    try testing.expectEqual(@as(u64, 40), gauges.prefill_done.load(.monotonic));
    try testing.expectEqual(@as(u64, 640), m.prefill_tokens_ended.load());
}

test "aneWanted: the model's setting wins over --ane" {
    const Cfg = struct { ane_override: ?bool };
    try testing.expect(aneWanted(Cfg{ .ane_override = null }, true));
    try testing.expect(!aneWanted(Cfg{ .ane_override = null }, false));
    try testing.expect(!aneWanted(Cfg{ .ane_override = false }, true));
    try testing.expect(aneWanted(Cfg{ .ane_override = true }, false));
}

test "splashPick: a setting pins it; automatic mode yields to what Splash lacks" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.createDirPath(io, "draft");
    const cfg = "{\"model_type\":\"qwen4_moe\",\"vision_config\":{},\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_experts\":256,\"vocab_size\":248320}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = "{\"weight_map\":{\"model.layers.0.w\":\"a\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft/model.safetensors", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const model = try std.fs.path.join(testing.allocator, &.{ base, "model" });
    defer testing.allocator.free(model);
    const draft = try std.fs.path.join(testing.allocator, &.{ base, "draft" });
    defer testing.allocator.free(draft);

    const Can = struct {
        fn yes(_: std.Io, _: std.mem.Allocator) bool {
            return true;
        }
        fn no(_: std.Io, _: std.mem.Allocator) bool {
            return false;
        }
    };
    const auto: SplashAsk = .{ .setting = null, .launch_on = true, .ane = false, .drafter = draft, .available = Can.yes };
    const Case = struct { ask: SplashAsk, takes: bool };
    var pinned = auto;
    pinned.setting = true;
    var other = auto;
    other.setting = false;
    var off = auto;
    off.launch_on = false;
    var off_pinned = off;
    off_pinned.setting = true;
    var ane = auto;
    ane.ane = true;
    var ane_pinned = ane;
    ane_pinned.setting = true;
    var no_draft = pinned;
    no_draft.drafter = "";
    var unavailable = pinned;
    unavailable.available = Can.no;
    for ([_]Case{
        .{ .ask = auto, .takes = true },
        .{ .ask = pinned, .takes = true },
        .{ .ask = other, .takes = false },
        .{ .ask = off, .takes = false },
        .{ .ask = off_pinned, .takes = true },
        .{ .ask = ane, .takes = false },
        .{ .ask = ane_pinned, .takes = true },
        .{ .ask = no_draft, .takes = false },
        .{ .ask = unavailable, .takes = false },
    }) |c| switch (splashPick(io, testing.allocator, model, cfg, c.ask)) {
        .takes => |t| {
            testing.allocator.free(t.draft);
            try testing.expect(c.takes);
        },
        .needs_draft, .declines => try testing.expect(!c.takes),
    };
    // A launch's GLP vector or LoRA adapter leaves the automatic choice to MLX.
    lora.setLaunch(model, .{ .path = "/adapters/pi" }, &.{});
    defer lora.setLaunch("", null, &.{});
    try testing.expect(splashPick(io, testing.allocator, model, cfg, auto) == .declines);
}

test "splashOffer: only a pack that lacks nothing but its draft is offered one" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    const cfg = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_experts\":256,\"vocab_size\":248320}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = cfg });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const model = try std.fs.path.joinZ(testing.allocator, &.{ base, "model" });
    defer testing.allocator.free(model);
    // Nowhere this test does not own holds a draft.
    const home = env.override(.HOME, model.ptr);
    defer home.restore();
    const hub = env.override(.HF_HUB_CACHE, model.ptr);
    defer hub.restore();

    const Can = struct {
        fn yes(_: std.Io, _: std.mem.Allocator) bool {
            return true;
        }
        fn no(_: std.Io, _: std.mem.Allocator) bool {
            return false;
        }
    };
    const auto: SplashAsk = .{ .setting = null, .launch_on = true, .ane = false, .drafter = null, .available = Can.yes };
    const big: u64 = 256 << 30;
    try testing.expectEqualStrings("incoai/Qwen4-35B-A3B-DFlash2", splashOffer(io, testing.allocator, model, auto, big).?.repo);
    var pinned = auto;
    pinned.setting = true;
    try testing.expect(splashOffer(io, testing.allocator, model, pinned, big) != null);
    var mlx = auto;
    mlx.setting = false;
    var off = auto;
    off.launch_on = false;
    var no_drafter = auto;
    no_drafter.drafter = "";
    var named = auto;
    named.drafter = "/nowhere/draft";
    var old_mac = auto;
    old_mac.available = Can.no;
    for ([_]SplashAsk{ mlx, off, no_drafter, named, old_mac }) |ask|
        try testing.expect(splashOffer(io, testing.allocator, model, ask, big) == null);

    // Nor is one offered on a Mac the preflight would refuse with it: the oQ4e pack's size (sparse), in a 48 GB
    // Mac's working set and then a 64 GB Mac's.
    {
        const weights = try tmp.dir.createFile(io, "model/model.safetensors", .{});
        defer weights.close(io);
        try weights.setLength(io, 35_215_477_491);
    }
    try testing.expect(splashOffer(io, testing.allocator, model, auto, 36 << 30) == null);
    try testing.expect(splashOffer(io, testing.allocator, model, auto, 48 << 30) != null);

    // With the draft on disk there is nothing left to offer.
    try tmp.dir.createDirPath(io, "model/drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/model.safetensors", .data = "x" });
    try testing.expect(splashOffer(io, testing.allocator, model, auto, big) == null);
}

test "missingDraftNote: names MLX, the pull command and the license" {
    var buf: [512]u8 = undefined;
    const note = missingDraftNote(&buf, "/m/q4", splash_families.Family.qwen4_35b.draftOffer().?);
    try testing.expectEqualStrings("[splash] /m/q4: using MLX, not Splash: its DFlash2 draft is not on disk. For Splash run `mlx-serve pull incoai/Qwen4-35B-A3B-DFlash2` (0.8 GB) and load the model again. Draft license: Apache 2.0: commercial use allowed; keep its license and notices if you redistribute it", note);
}

test "splashBudget: what the OS grants, within what --max-resident-mem leaves" {
    try testing.expectEqual(@as(u64, 0), splashBudget(0, 0, 0));
    try testing.expectEqual(@as(u64, 100), splashBudget(100, 0, 30));
    try testing.expectEqual(@as(u64, 70), splashBudget(100, 100, 30));
    try testing.expectEqual(@as(u64, 40), splashBudget(40, 100, 30));
    try testing.expectEqual(@as(u64, 60), splashBudget(0, 90, 30));
    // Nothing left still bounds it: 0 would mean unbounded.
    try testing.expectEqual(@as(u64, 1), splashBudget(100, 30, 50));
}

test "engineRequests: --max-concurrent as given, else everything the host may hand over" {
    try testing.expectEqual(@as(u32, 4), engineRequests(4, 4 + 32));
    try testing.expectEqual(@as(u32, 1), engineRequests(1, 1 + 32));
    try testing.expectEqual(@as(u32, 33), engineRequests(null, 33));
}

test "a model's own kv_quant and int8_prefill pick Splash's KV and activations; unset leaves Splash's defaults" {
    const off = KVQuantConfig.dense;
    try testing.expectEqualStrings("", splashKvFormat(.qwen4_35b, null).?);
    for ([_]KVQuantConfig{ .affine(8), .symI8() }) |kv| {
        try testing.expectEqualStrings("int8", splashKvFormat(.qwen38_27b, kv).?);
        try testing.expectEqualStrings("8", splashKvName(kv));
    }
    // Every family holds BF16; 4-bit is one family's layout or refused.
    for (std.enums.values(splash_families.Family)) |f| try testing.expectEqualStrings("bf16", splashKvFormat(f, off).?);
    try testing.expectEqualStrings("nvfp4", splashKvFormat(.qwen4_35b, .affine(4)).?);
    try testing.expectEqualStrings("q4_gs32_zpf16", splashKvFormat(.muse_glimmer_30b, .affine(4)).?);
    try testing.expectEqual(@as(?[]const u8, null), splashKvFormat(.qwen38_27b, .affine(4)));
    try testing.expectEqualStrings("8", splashKvName(null));
    try testing.expectEqualStrings("off", splashKvName(off));
    try testing.expectEqualStrings("4", splashKvName(.affine(4)));
    try testing.expectEqualStrings("", splashActivations(null));
    try testing.expectEqualStrings("bf16", splashActivations(false));
    try testing.expectEqualStrings("auto", splashActivations(true));
}

test "openTable: the memory budget reaches the engine" {
    const Seen = struct {
        var budget: u64 = 0;
        fn open(o: *const abi.Open, _: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
            budget = o.memory_budget;
            out.* = abi.Verdict.refuse(.failed, "recorded");
            return null;
        }
    };
    var table_ = @import("../../testing/fake_engine.zig").own_thread;
    table_.open = &Seen.open;
    var progress: load_progress.Progress = .{};
    var gauges: Gauges = .{};
    try testing.expectError(error.EngineOpenFailed, Served.openTable(testing.allocator, .llama, &table_, .{ .model_dir = "/m", .memory_budget = 123 }, &progress, &gauges, null));
    try testing.expectEqual(@as(u64, 123), Seen.budget);
}

test "openTable: an outside engine that wants the host's GPU thread is refused by name and closed" {
    var progress: load_progress.Progress = .{};
    var gauges: Gauges = .{};
    try std.testing.expectError(error.EngineNotOwnThread, Served.openTable(std.testing.allocator, .plugin, &@import("../../testing/fake_engine.zig").host_gpu_thread, .{ .model_dir = "/m" }, &progress, &gauges, null));
}

test "openTable: a launch's GLP vector is never dropped on an engine beside MLX" {
    var progress: load_progress.Progress = .{};
    var gauges: Gauges = .{};
    const fake = &@import("../../testing/fake_engine.zig").own_thread;
    const layers = [_]u32{1};
    const directions = [_]f32{1};
    // Not `const`: the launch counts its references in the vector itself.
    var v: glp.Vector = .{ .width = 1, .layers = &layers, .directions = &directions, .alpha_default = 1, .name = "t" };
    const opened = try Served.openTable(std.testing.allocator, .llama, fake, .{ .model_dir = "/m.gguf" }, &progress, &gauges, null);
    opened.close();
    glp.setLaunch("/m.gguf", .{ .vector = &v, .alpha = 1 });
    defer glp.setLaunch("", null);
    try testing.expectError(error.GlpUnsupported, Served.openTable(std.testing.allocator, .llama, fake, .{ .model_dir = "/m.gguf" }, &progress, &gauges, null));
}

test "openTable: a launch's --lora is never dropped on an engine beside MLX" {
    var progress: load_progress.Progress = .{};
    var gauges: Gauges = .{};
    lora.setLaunch("/m.gguf", .{ .path = "/adapters/pi" }, &.{});
    defer lora.setLaunch("", null, &.{});
    const fake = &@import("../../testing/fake_engine.zig").own_thread;
    try testing.expectError(error.LoraUnsupported, Served.openTable(std.testing.allocator, .llama, fake, .{ .model_dir = "/m.gguf" }, &progress, &gauges, null));
}

test "table: each engine this build carries; MLX has none" {
    try testing.expect(table(.mlx) == null);
    try testing.expect(table(.ane) != null);
    try testing.expectEqual(build_options.llama_engine, table(.llama) != null);
}

test "openError: an engine's named open failure keeps its name; any other is EngineOpenFailed" {
    try testing.expectEqual(error.SplitGgufUnsupported, openError("SplitGgufUnsupported"));
    try testing.expectEqual(error.OutOfMemory, openError("OutOfMemory"));
    try testing.expectEqual(error.EngineOpenFailed, openError("Unexpected"));
}

test "fill: grows to the full count an entry point reports" {
    const Ten = struct {
        fn f(_: *anyopaque, out: [*]u32, cap: usize) callconv(.c) usize {
            for (0..@min(cap, 10)) |i| out[i] = @intCast(i);
            return 10;
        }
    };
    var dummy: u8 = 0;
    const ids = try fill(testing.allocator, 3, Ten.f, .{@as(*anyopaque, &dummy)});
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, ids);
}
