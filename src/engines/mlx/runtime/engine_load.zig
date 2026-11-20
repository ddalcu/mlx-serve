//! A model loaded onto an engine beside MLX: the settings each engine opens with, and the registry entry it is
//! installed on. GGUFs open on the inference thread; a Neural Engine build may run on a thread of its own.

const std = @import("std");
const abi = @import("../../../abi/engine.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const tokenize_cache_mod = @import("../../../host/tokenizer/cache.zig");
const generate_mod = @import("../generate.zig");
const dflash_mod = @import("../spec/dflash/dflash.zig");
const log = @import("../../../sdk/util/log.zig");
const served_mod = @import("../../../host/engines/served.zig");
const Served = served_mod.Served;
const Kind = served_mod.Kind;
const GgufRoute = @import("thread.zig").GgufRoute;
const Scheduler = @import("../scheduler.zig").Scheduler;
const scheduler_mod = @import("../scheduler.zig");
const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;
const makeRoomInRam = @import("load_requests.zig").makeRoomInRam;
const drafterFor = @import("cold_load.zig").drafterFor;
const availForLoad = @import("preflight.zig").availForLoad;
const memInsufficientForLoad = @import("preflight.zig").memInsufficientForLoad;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const ds4_load = @import("../../ds4/load.zig");
const AneSettings = @import("../../ane/engine.zig").Settings;
const outside = @import("../../../host/plugins/loader.zig");
const owner = @import("../../../host/registry/served_context.zig");
const gguf_pick = @import("../../../sdk/quant/gguf/engine_pick.zig");

/// A GGUF on ds4 or llama.cpp: decide the served context (the GGUF's trained length, the engine's `context_for`),
/// open at it, confirm, install, ready.
pub fn loadGguf(sch: *Scheduler, params: anytype, route: GgufRoute) !void {
    const kind = served_mod.fromGguf(route.engine);
    const settings = switch (kind) {
        .ds4 => try std.json.Stringify.valueAlloc(sch.allocator, ds4_load.Flags{
            .mtp = params.ds4_mtp,
            .dspark = params.ds4_dspark,
            .ssd_streaming = params.ds4_ssd_streaming,
            .prefill_chunk = generate_mod.explicitPrefillChunkU32(),
            .vision = scheduler_mod.coldLoadVision(true),
            .prefix_cache_disk_bytes = params.prefix_cache_disk_bytes,
        }, .{}),
        else => try std.json.Stringify.valueAlloc(sch.allocator, params.llama, .{}),
    };
    defer sch.allocator.free(settings);
    const trained: u32 = blk: {
        var info = gguf_pick.readFromFile(sch.io, sch.allocator, route.path) catch break :blk 0;
        defer info.deinit(sch.allocator);
        break :blk info.context_length;
    };
    const spec: Served.Spec = .{ .model_dir = route.path, .max_concurrent = sch.queue_cap, .settings_json = settings };
    const ctx = try decideEngineContext(params, served_mod.table(kind) orelse return error.EngineUnavailable, spec, trained, if (kind == .ds4) .ds4 else .llama);
    var at = spec;
    at.context = ctx;
    const s = try Served.open(sch.allocator, kind, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
    errdefer s.close();
    try confirmEngineContext(params, s);
    // The stub's geometry is a placeholder: the row's model maximum is the GGUF's own.
    params.config.max_position_embeddings = if (trained > 0) trained else s.info.context_window;
    // The host renders a GGUF's embedded template through its own Jinja (tool synthesis included).
    if (s.chatTemplate()) |tmpl| {
        const cc = params.chat_config;
        const dup = try cc.allocator.dupe(u8, tmpl);
        cc.allocator.free(cc.chat_template);
        cc.chat_template = dup;
    }
    install(sch, params, s, "");
    // A GGUF load takes the scheduler's current model, as the inference thread once decoded it.
    sch.current_model = params.entry;
    sch.xfm = null;
    sch.weights = null;
    sch.vision_encoder = null;
    sch.drafter = null;
    sch.dflash = null;
    publishHotCacheResidency(sch);
    if (scheduler_mod.hot_cache_budget_invalidate) |f| f();
}

/// A model an outside engine plugin names (`loader.engineFor`): its probe, its bill against what fits, then open and
/// install as the Neural Engine's models are. The engine runs its own runtime on its own thread and never calls MLX.
pub fn loadOutside(sch: *Scheduler, params: anytype, p: *const outside.Plugin) !void {
    const t: *const abi.Engine = @ptrCast(@alignCast(p.manifest.table));
    const gpa = sch.allocator;
    const cfg_path = try std.fs.path.join(gpa, &.{ params.model_dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg = std.Io.Dir.cwd().readFileAlloc(sch.io, cfg_path, gpa, .limited(4 << 20)) catch try gpa.dupe(u8, "");
    defer gpa.free(cfg);
    var v: abi.Verdict = .{};
    if (!t.probe(.of(params.model_dir), .of(cfg), &v)) {
        log.err("[plugin] {s} refuses {s}: {s}\n", .{ p.name(), params.model_dir, v.why.slice() });
        return error.EngineProbeRefused;
    }
    const host = served_mod.loadHost(sch);
    const o: abi.Open = .{ .model_dir = .of(params.model_dir), .model_type = .of(params.config.model_type), .config_json = .of(cfg), .context = 0, .max_concurrent = sch.queue_cap, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = &host };
    var need: u64 = 0;
    const bill = t.load_bytes(&o, &need);
    if (bill.code != .ok) {
        log.err("[plugin] {s} cannot bill {s}: {s}\n", .{ p.name(), params.model_dir, bill.why.slice() });
        return error.EngineProbeRefused;
    }
    makeRoomInRam(sch, params.entry.id, need);
    if (!scheduler_mod.skip_mem_preflight and memInsufficientForLoad(need, availForLoad(sch.io, need))) return error.NotEnoughMemory;
    const spec: Served.Spec = .{ .model_dir = params.model_dir, .model_type = params.config.model_type, .max_concurrent = sch.queue_cap, .config_json = cfg };
    var at = spec;
    // The engine's own window is its to say: no model maximum of ours to check it against.
    at.context = try decideEngineContext(params, t, spec, 0, .outside);
    const s = try Served.openTable(gpa, .plugin, t, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
    errdefer s.close();
    log.info("[plugin] {s} serves {s}\n", .{ p.name(), params.entry.id });
    try confirmEngineContext(params, s);
    if (s.chatTemplate()) |tmpl| {
        const cc = params.chat_config;
        const dup = try cc.allocator.dupe(u8, tmpl);
        cc.allocator.free(cc.chat_template);
        cc.chat_template = dup;
    }
    install(sch, params, s, "");
}

/// The served context of an engine beside MLX, decided before it opens: the model's maximum, an operator's context
/// and what the engine says it would open (`Engine.context_for`; an engine without it decides at load). Returns the
/// context to open at: 0 (the engine's own) when an auto record is exactly that, so its own fallbacks stay its.
fn decideEngineContext(params: anytype, t: *const abi.Engine, spec: Served.Spec, model_max: u32, runtime: owner.Runtime) !u32 {
    var in: owner.Inputs = .{
        .model_max = model_max,
        .model_ctx = params.config.ctx_override,
        .launch_ctx = @import("../../../host/http/server.zig").serverState().server_config.max_context_size,
        .runtime = runtime,
        .key = owner.keyOf(params.entry.path, params.config.settings_key, owner.launchNow()),
    };
    const pre = owner.decide(in);
    var host: abi.Host = .{ .ctx = undefined, .log = undefined, .wake = undefined };
    const o: abi.Open = .{
        .model_dir = .of(spec.model_dir),
        .model_type = .of(spec.model_type),
        .config_json = .of(spec.config_json),
        .context = if (pre.manual()) pre.tokens else 0,
        .max_concurrent = spec.max_concurrent,
        .memory_budget = 0,
        .settings_json = .of(spec.settings_json),
        .options_json = .{},
        .host = &host,
    };
    in.runtime_limit = if (t.contextFor()) |f| blk: {
        var n: u32 = 0;
        break :blk if (f(&o, &n).code == .ok) n else null;
    } else null;
    params.entry.served = owner.begin(&params.entry.served, in);
    params.config.served = &params.entry.served;
    const r = &params.entry.served;
    if (r.state == .unservable) {
        owner.logDecided(params.entry.id, r);
        return error.ContextUnservable;
    }
    return if (!r.manual() and r.tokens == r.runtime_limit) 0 else r.tokens;
}

/// The window the engine opened, through the owner: more than the record is kept (the host enforces the record),
/// less moves an auto record and refuses a per-model `ctx_size`.
fn confirmEngineContext(params: anytype, s: *Served) !void {
    const r = &params.entry.served;
    r.* = owner.confirm(r.*, s.info.context_window, s.info.startup.slice());
    owner.logDecided(params.entry.id, r);
    if (r.state == .unservable) return error.ContextUnservable;
}

/// The Neural Engine's own preflight: its layout runs there, its RAM is made and its bill fits; false serves the
/// model on the GPU (by name in the log). Inference thread: making room frees MLX models.
pub fn aneAdmit(sch: *Scheduler, params: anytype) bool {
    const t = served_mod.table(.ane).?;
    var v: abi.Verdict = .{};
    if (!t.probe(.of(params.model_dir), .{}, &v)) {
        log.warn("[ane] {s} ({s}) {s}; serving it on the GPU\n", .{ params.model_dir, params.config.model_type, v.why.slice() });
        return false;
    }
    // Its own preflight: the int8 copies outweigh a 4-bit pack's shards, and the GPU arm checks those.
    const need = aneBytes(sch.allocator, params.model_dir, params.ane_slots) orelse return false;
    makeRoomInRam(sch, params.entry.id, need);
    if (!scheduler_mod.skip_mem_preflight) {
        const avail = availForLoad(sch.io, need);
        if (memInsufficientForLoad(need, avail)) {
            log.warn("[ane] {s} needs ~{d:.1} GB on the Neural Engine, {d:.1} GB available; serving it on the GPU\n", .{
                params.model_dir,
                @as(f64, @floatFromInt(loadRequirementBytes(need))) / 1_073_741_824.0,
                @as(f64, @floatFromInt(avail)) / 1_073_741_824.0,
            });
            return false;
        }
    }
    return true;
}

/// What the Neural Engine holds for `slots` engines on the pack at `dir`: its weights and every slot's KV (the
/// table's `load_bytes`); null when the pack does not run there.
pub fn aneBytes(gpa: std.mem.Allocator, dir: []const u8, slots: u32) ?u64 {
    const settings = std.json.Stringify.valueAlloc(gpa, AneSettings{ .slots = slots }, .{}) catch return null;
    defer gpa.free(settings);
    const host: abi.Host = .{ .ctx = undefined, .log = undefined, .wake = undefined };
    const o: abi.Open = .{ .model_dir = .of(dir), .model_type = .{}, .config_json = .{}, .context = 0, .max_concurrent = slots, .memory_budget = 0, .settings_json = .of(settings), .options_json = .{}, .host = &host };
    var bytes: u64 = 0;
    return if (served_mod.table(.ane).?.load_bytes(&o, &bytes).code == .ok) bytes else null;
}

/// Build (or restore) the programs and publish the model; false when the open failed (the GPU then serves it).
/// Never calls MLX, so a cold load runs it on its own thread.
pub fn aneOpen(sch: *Scheduler, params: anytype) !bool {
    log.info("[ane] opening {s}\n", .{params.model_dir});
    const gpa = sch.allocator;
    // The drafter resolves as on the GPU: launch flags, the per-model setting, else the pack's own.
    const chosen = drafterFor(params.no_drafter, params.drafter_dir, params.config.drafter_override);
    const in_dir: ?[]u8 = if (chosen == null) dflash_mod.resolveInDirDrafter(sch.io, gpa, params.model_dir) else null;
    defer if (in_dir) |d| gpa.free(d);
    const drafter: ?[]const u8 = if (chosen) |d| (if (d.len > 0) d else null) else in_dir;
    // The GPU's sampling rule (`installSuppressMask`): reserved specials and padding rows are never drawn.
    const suppress_ids: []u32 = tokenizer_mod.reservedOutputIds(gpa, params.tok.flagged_specials, params.chat_config.chat_template, params.config.eosTokenSlice(), &params.config.mediaPlaceholderIds()) catch &.{};
    defer gpa.free(suppress_ids);
    const settings = try std.json.Stringify.valueAlloc(gpa, AneSettings{
        .slots = params.ane_slots,
        .drafter = drafter,
        .suppress_ids = suppress_ids,
        .defined_vocab = if (params.config.unpadded_vocab_size > 0) params.config.unpadded_vocab_size else @intCast(params.tok.definedVocabSize()),
        // The hot prefix cache's switches: its entry cap counts checkpoints here, each a full DeltaNet state.
        .cache = if (params.prefix_cache_capacity > 0 and params.prefix_cache_ram_enabled and params.ssm_checkpoint_stride > 0)
            .{ .max_bytes = params.prefix_cache_mem_bytes, .max_states = params.prefix_cache_capacity, .stride = params.ssm_checkpoint_stride }
        else
            null,
    }, .{});
    defer gpa.free(settings);
    const spec: Served.Spec = .{ .model_dir = params.model_dir, .model_type = params.config.model_type, .max_concurrent = params.ane_slots, .settings_json = settings };
    var at = spec;
    at.context = try decideEngineContext(params, served_mod.table(.ane).?, spec, params.config.contextCap(), .ane);
    const s = Served.open(gpa, .ane, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics) catch {
        log.err("[ane] {s} not loaded on the Neural Engine; serving it on the GPU\n", .{params.model_dir});
        return false;
    };
    errdefer s.close();
    try confirmEngineContext(params, s);
    const drafter_path: []const u8 = if (drafter != null and s.caps().drafts) try gpa.dupe(u8, drafter.?) else "";
    install(sch, params, s, drafter_path);
    return true;
}

/// The engine on the entry, the stub (or pack) CPU state moved over, the entry ready at what the engine holds.
fn install(sch: *Scheduler, params: anytype, s: *Served, drafter_path: []const u8) void {
    const entry = params.entry;
    entry.engine = s;
    entry.releaseRetainedCpuState();
    entry.config = params.config;
    entry.tokenizer = params.tok;
    if (s.imagePlaceholder()) |atom| params.chat_config.image_placeholder = atom;
    entry.chat_config = params.chat_config;
    entry.weights = null;
    entry.transformer = null;
    entry.vision_encoder = null;
    entry.drafter = null;
    entry.dflash = null;
    entry.drafter_block_size = 0;
    entry.drafter_path = drafter_path;
    entry.prefix_cache = null;
    if (params.tokenize_cache_entries > 0) {
        entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(sch.allocator, params.tokenize_cache_entries);
    }
    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.markReadyLocked(entry, s.residentBytes());
    sch.registry.mutex.unlock(sch.io);
}

test "a GGUF stub decides what its engine will open: llama.cpp's own 8192 and ds4's trained window, from the header" {
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = try gguf_pick.buildHeader(a, &.{
        .{ .key = "general.architecture", .value = .{ .str = "deepseek41" } },
        .{ .key = "deepseek41.context_length", .value = .{ .u64_v = 1_048_576 } },
    });
    defer a.free(header);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = header });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const path = try std.fs.path.join(a, &.{ dir, "m.gguf" });
    defer a.free(path);
    var host: abi.Host = .{ .ctx = undefined, .log = undefined, .wake = undefined };
    var o: abi.Open = .{ .model_dir = .of(path), .model_type = .{}, .config_json = .{}, .context = 0, .max_concurrent = 1, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = &host };
    var n: u32 = 0;
    if (served_mod.table(.llama)) |t| {
        try testing.expect(t.contextFor().?(&o, &n).isOk());
        // Unloaded, the row showed the trained 1048576 while the load opened 8192.
        const r = owner.decide(.{ .model_max = 1_048_576, .runtime_limit = n, .runtime = .llama });
        try testing.expectEqual(@as(?u32, 8192), r.advertised());
    }
    if (served_mod.table(.ds4)) |t| {
        try testing.expect(t.contextFor().?(&o, &n).isOk());
        try testing.expectEqual(@as(u32, 1_048_576), n);
        o.context = 32_768;
        try testing.expect(t.contextFor().?(&o, &n).isOk());
        try testing.expectEqual(@as(u32, 32_768), n);
        // A manual context under ds4's prefill floor: the engine holds more, the record what was asked.
        o.context = 1024;
        try testing.expect(t.contextFor().?(&o, &n).isOk());
        const r = owner.confirm(owner.decide(.{ .model_max = 1_048_576, .model_ctx = 1024, .runtime_limit = n, .runtime = .ds4 }), n, "ds4");
        try testing.expectEqual(@as(?u32, 1024), r.advertised());
    }
}

test "an engine that opens less than a per-model ctx_size fails the load by name; one under --ctx-size clamps" {
    const testing = std.testing;
    // The outside engine's own window (4096, the kit's example), known only once it opens.
    const asked = owner.decide(.{ .model_ctx = 8192, .runtime_limit = null, .runtime = .outside });
    try testing.expectEqual(@as(u32, 8192), asked.tokens);
    try testing.expectEqual(owner.State.unservable, owner.confirm(asked, 4096, "example engine").state);
    const flag = owner.confirm(owner.decide(.{ .launch_ctx = 8192, .runtime_limit = null, .runtime = .outside }), 4096, "example engine");
    try testing.expectEqual(@as(?u32, 4096), flag.advertised());
    try testing.expectEqual(owner.Source.launch_flag_clamped, flag.source);
}
