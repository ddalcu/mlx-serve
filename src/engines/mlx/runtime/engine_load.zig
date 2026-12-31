//! A model loaded onto an engine beside MLX: the settings each engine opens with, and the registry entry it is
//! installed on. GGUFs open on the inference thread; a Neural Engine build may run on a thread of its own.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const gguf_files = @import("../../../sdk/quant/gguf/files.zig");
const abi = @import("../../../abi/engine.zig");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const tokenize_cache_mod = @import("../../../host/tokenizer/cache.zig");
const generate_mod = @import("../generate.zig");
const dflash_mod = @import("../spec/dflash/dflash.zig");
const log = @import("../../../sdk/util/log.zig");
const served_mod = @import("../../../host/engines/served.zig");
const chat_mod = @import("../../../host/chat/chat.zig");
const Served = served_mod.Served;
const Kind = served_mod.Kind;
const GgufRoute = @import("thread.zig").GgufRoute;
const Scheduler = @import("../scheduler.zig").Scheduler;
const scheduler_mod = @import("../scheduler.zig");
const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;
const makeRoomInRam = @import("load_requests.zig").makeRoomInRam;
const makeRoomInHostRam = @import("load_requests.zig").makeRoomInHostRam;
const drafterFor = @import("cold_load.zig").drafterFor;
const tryAvailForLoad = @import("preflight.zig").tryAvailForLoad;
const tryHostAvailForLoad = @import("preflight.zig").tryHostAvailForLoad;
const memInsufficientForRoom = @import("preflight.zig").memInsufficientForRoom;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const AneSettings = @import("../../ane/engine.zig").Settings;
const splash_engine = @import("../../splash/engine.zig");
const glp_mod = @import("../../../sdk/weights/glp.zig");
const lora_mod = @import("../../../sdk/weights/lora.zig");
const distributed = @import("../cluster/distributed.zig");
const owner = @import("../../../host/registry/served_context.zig");
const gguf_pick = @import("../../../sdk/quant/gguf/engine_pick.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;

/// A GGUF on llama.cpp: decide the served context (the GGUF's trained length, the engine's `context_for`),
/// open at it, confirm, install, ready.
pub fn loadGguf(sch: *Scheduler, params: anytype, route: GgufRoute) !void {
    const kind = served_mod.fromGguf(route.engine);
    const settings = try std.json.Stringify.valueAlloc(sch.allocator, params.llama, .{});
    defer sch.allocator.free(settings);
    var info = gguf_pick.readFromFile(sch.io, sch.allocator, route.path) catch gguf_pick.Info{};
    defer info.deinit(sch.allocator);
    const trained = info.context_length;
    const spec: Served.Spec = .{ .model_dir = route.path, .max_concurrent = sch.queue_cap, .settings_json = settings };
    const t = served_mod.table(kind) orelse return error.EngineUnavailable;
    var at = spec;
    at.context = try decideEngineContext(params, t, spec, trained, .llama);
    const host = served_mod.loadHost(sch);
    const o: abi.Open = .{ .model_dir = .of(route.path), .model_type = .{}, .config_json = .{}, .context = at.context, .max_concurrent = sch.queue_cap, .memory_budget = 0, .settings_json = .of(settings), .options_json = .{}, .host = &host };
    try admitBill(sch, params, "llama.cpp", route.path, t, &o, gguf_files.ggufBytes(sch.io, route.path));
    const s = try Served.open(sch.allocator, kind, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
    errdefer s.close();
    try confirmEngineContext(params, s);
    adoptGguf(params.config, &info, s.info.vocab_size, s.info.context_window);
    // The host renders a GGUF's embedded template through its own Jinja (tool synthesis included).
    if (s.chatTemplate()) |tmpl| try chat_mod.adoptChatTemplate(params.chat_config, tmpl);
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

/// A model an outside engine plugin names (`loader.engineFor`), or Sushi's: its probe, its bill against what fits, then
/// open and install as the Neural Engine's models are. The engine runs its own runtime on its own thread and never calls MLX.
pub fn loadOutside(sch: *Scheduler, params: anytype, name: []const u8, kind: Kind, t: *const abi.Engine) !void {
    const gpa = sch.allocator;
    const cfg_path = try std.fs.path.join(gpa, &.{ params.model_dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg = std.Io.Dir.cwd().readFileAlloc(sch.io, cfg_path, gpa, .limited(4 << 20)) catch try gpa.dupe(u8, "");
    defer gpa.free(cfg);
    var v: abi.Verdict = .{};
    if (!t.probe(.of(params.model_dir), .of(cfg), &v)) {
        log.err("[plugin] {s} refuses {s}: {s}\n", .{ name, params.model_dir, v.why.slice() });
        return error.EngineProbeRefused;
    }
    const host = served_mod.loadHost(sch);
    const o: abi.Open = .{ .model_dir = .of(params.model_dir), .model_type = .of(params.config.model_type), .config_json = .of(cfg), .context = 0, .max_concurrent = sch.queue_cap, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = &host };
    try admitBill(sch, params, name, params.model_dir, t, &o, null);
    const spec: Served.Spec = .{ .model_dir = params.model_dir, .model_type = params.config.model_type, .max_concurrent = sch.queue_cap, .config_json = cfg };
    var at = spec;
    // The engine's own window is its to say: no model maximum of ours to check it against.
    at.context = openContext(kind, try decideEngineContext(params, t, spec, 0, .outside), params.entry.served.source);
    const s = try Served.openTable(gpa, kind, t, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
    errdefer s.close();
    log.info("[plugin] {s} serves {s}\n", .{ name, params.entry.id });
    try confirmEngineContext(params, s);
    if (s.chatTemplate()) |tmpl| try chat_mod.adoptChatTemplate(params.chat_config, tmpl);
    install(sch, params, s, "");
}

/// An engine beside MLX bills its own load (`load_bytes`): idle models make room for it, or it is refused by name.
/// `weights` marks llama.cpp, whose bill already holds the KV the load headroom stands for: the headroom is figured
/// on the weights, and the whole bill needs only its compute buffers beside it.
fn admitBill(sch: *Scheduler, params: anytype, name: []const u8, path: []const u8, t: *const abi.Engine, o: *const abi.Open, weights: ?u64) !void {
    var need: u64 = 0;
    const bill = t.load_bytes(o, &need);
    if (bill.code != .ok) {
        log.err("[engine] {s} cannot bill {s}: {s}\n", .{ name, path, bill.why.slice() });
        return error.EngineProbeRefused;
    }
    makeRoomInRam(sch, params.entry.id, need);
    if (scheduler_mod.globals().skip_mem_preflight) return;
    // Native Linux with a discrete GPU: llama.cpp loads into VRAM and the reading is host RAM.
    if (weights != null and !builtin.os.tag.isDarwin() and !mlx.weightsInDeviceMemory()) return;
    const room = tryAvailForLoad(sch.registry, sch.io, need);
    const required = @max(loadRequirementBytes(weights orelse need), need +| (1 << 30));
    if (need > 0 and if (room) |avail| avail < required else false) {
        log.err("[engine] {s} needs ~{d:.1} GB for {s}, {d:.1} GB available\n", .{
            name,
            @as(f64, @floatFromInt(required)) / 1_073_741_824.0,
            path,
            @as(f64, @floatFromInt(room.?)) / 1_073_741_824.0,
        });
        return error.InsufficientMemory;
    }
}

/// The stub's zeroed geometry takes the GGUF's own: the header's dimensions and trained window, the engine's vocab.
fn adoptGguf(config: *ModelConfig, info: *const gguf_pick.Info, vocab: u32, window: u32) void {
    config.vocab_size = vocab;
    config.hidden_size = info.embedding_length;
    config.num_hidden_layers = info.block_count;
    config.num_attention_heads = info.head_count;
    config.num_key_value_heads = info.head_count_kv;
    config.head_dim = info.headDim();
    config.max_position_embeddings = if (info.context_length > 0) info.context_length else window;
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

/// What an outside engine opens at. Sushi reserves an explicit context up front, out of its expert cache (a 1M one
/// leaves a quarter of the experts on SSD): only a per-model `ctx_size` asks it for one, and a launch `--ctx-size`
/// stays the host's cap, clamped to what Sushi opens (`confirmEngineContext`).
fn openContext(kind: Kind, decided: u32, source: owner.Source) u32 {
    return if (kind == .sushi and source != .model_setting) 0 else decided;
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
    return aneFitRam(sch, params.entry.id, params.model_dir, need);
}

fn aneFitRam(sch: *Scheduler, id: []const u8, model_dir: []const u8, need: u64) bool {
    makeRoomInHostRam(sch, id, need);
    if (!scheduler_mod.globals().skip_mem_preflight) {
        const room = tryHostAvailForLoad(sch.registry, sch.io, need);
        if (memInsufficientForRoom(need, room)) {
            log.warn("[ane] {s} needs ~{d:.1} GB on the Neural Engine, {d:.1} GB available; serving it on the GPU\n", .{
                model_dir,
                @as(f64, @floatFromInt(loadRequirementBytes(need))) / 1_073_741_824.0,
                @as(f64, @floatFromInt(room orelse 0)) / 1_073_741_824.0,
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

/// Try to open `params.model_dir` on Splash (Metal 4 + DFlash2).
/// Returns `true` when Splash opened and installed the model, `false` to fall back to MLX (auto mode).
/// When the user explicitly pinned `"engine": "splash"`, failures return an error instead of silently falling back.
pub fn splashOpen(sch: *Scheduler, params: anytype) !bool {
    // Splash is a macOS binary: elsewhere the setting means nothing.
    if (comptime builtin.os.tag != .macos) return false;
    const explicit = params.config.splash_override == true;
    const gpa = sch.allocator;
    const cfg_path = try std.fs.path.join(gpa, &.{ params.model_dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg = std.Io.Dir.cwd().readFileAlloc(sch.io, cfg_path, gpa, .limited(4 << 20)) catch |err| {
        log.debug("[splash] skip {s}: read config.json failed ({s})\n", .{ params.model_dir, @errorName(err) });
        return false;
    };
    defer gpa.free(cfg);

    const launch = @import("../../../host/http/server.zig").launch();
    const roots = launch.modelRoots();
    const pick = served_mod.splashPick(sch.io, gpa, params.model_dir, cfg, .{
        .setting = params.config.splash_override,
        .launch_on = params.splash,
        .ane = served_mod.aneWanted(params.config, params.ane),
        .drafter = drafterFor(params.no_drafter, params.drafter_dir, params.config.drafter_override),
        .roots = roots,
    });
    const fam, const draft_path = switch (pick) {
        .takes => |p| .{ p.family, p.draft },
        .needs_draft => |family| {
            var note: [1024]u8 = undefined;
            const offer = served_mod.fittingOffer(sch.io, family, params.model_dir, served_mod.splashCapacity(sch.registry.max_resident_mem));
            if (explicit) {
                log.err("[splash] {s}: no matching DFlash2 draft on disk{s}{s}\n", .{ params.model_dir, if (offer != null) "; mlx-serve pull " else "", if (offer) |o| o.repo else "" });
                return error.EngineProbeRefused;
            }
            if (offer) |o| log.warn("{s}\n", .{served_mod.missingDraftNote(&note, params.model_dir, o)});
            return false;
        },
        .declines => |why| {
            if (explicit) {
                log.err("[splash] {s}: {s}\n", .{ params.model_dir, why });
                return error.EngineProbeRefused;
            }
            log.debug("[splash] skip {s}: {s}\n", .{ params.model_dir, why });
            return false;
        },
    };
    defer gpa.free(draft_path);

    const pre_settings = try std.json.Stringify.valueAlloc(gpa, splash_engine.Settings{
        .drafter = draft_path,
        .search_roots = roots,
    }, .{});
    defer gpa.free(pre_settings);
    const host = served_mod.loadHost(sch);
    const bill_open: abi.Open = .{
        .model_dir = .of(params.model_dir),
        .model_type = .of(params.config.model_type),
        .config_json = .of(cfg),
        .context = 0,
        .max_concurrent = sch.queue_cap,
        .memory_budget = 0,
        .settings_json = .of(pre_settings),
        .options_json = .{},
        .host = &host,
    };
    var need: u64 = 0;
    const t = served_mod.table(.splash).?;
    if (t.load_bytes(&bill_open, &need).code != .ok) {
        if (explicit) return error.EngineProbeRefused;
        return false;
    }
    makeRoomInRam(sch, params.entry.id, need);
    const skip_preflight = scheduler_mod.globals().skip_mem_preflight;
    const room = tryAvailForLoad(sch.registry, sch.io, need);
    const avail = room orelse 0;
    if (!skip_preflight and memInsufficientForRoom(need, room)) {
        log.warn("[splash] {s} needs ~{d:.1} GB, {d:.1} GB available\n", .{
            params.model_dir,
            @as(f64, @floatFromInt(loadRequirementBytes(need))) / 1_073_741_824.0,
            @as(f64, @floatFromInt(avail)) / 1_073_741_824.0,
        });
        if (explicit) return error.InsufficientMemory;
        return false;
    }

    // Keep Qwen4 / Flash-Next PLE table resident in RAM when the box has >= 16 GiB headroom past weights.
    const ple_mem: u64 = if ((fam == .qwen4_35b or fam == .qwen38_flash_next) and avail >= need + (16 << 30))
        14 << 30
    else
        0;
    const kv_format = served_mod.splashKvFormat(fam, params.config.kv_quant_override);
    const settings = try std.json.Stringify.valueAlloc(gpa, splash_engine.Settings{
        .drafter = draft_path,
        .search_roots = roots,
        .kv_format = kv_format orelse "",
        .activations = served_mod.splashActivations(params.config.int8_prefill_override),
        .ple_memory_bytes = ple_mem,
        .load_vision = params.load_vision,
    }, .{});
    defer gpa.free(settings);

    const spec: Served.Spec = .{
        .model_dir = params.model_dir,
        .model_type = params.config.model_type,
        .max_concurrent = served_mod.splashRequests(launch.max_concurrent, sch.queue_cap),
        .settings_json = settings,
        .config_json = cfg,
        .memory_budget = served_mod.splashBudget(if (skip_preflight) 0 else avail, sch.registry.max_resident_mem, sch.registry.current_resident_bytes),
    };
    // What the MLX path gets back when this one gives the pack up.
    const served_prior = params.entry.served;
    const config_prior = params.config.served;
    const s = openSplash(sch, params, t, spec, fam.maxContext()) catch |err| {
        if (explicit) return err;
        log.warn("[splash] {s} failed to open ({s}); serving on MLX\n", .{ params.model_dir, @errorName(err) });
        params.entry.served = served_prior;
        params.config.served = config_prior;
        return false;
    };
    errdefer s.close();
    const owned_draft = try gpa.dupe(u8, draft_path);
    // A failed automatic open leaves the original KV choice to MLX.
    if (kv_format == null) {
        log.warn("[splash] {s}: {s} has no 4-bit KV on Splash; keeping INT8\n", .{ params.model_dir, fam.name() });
        params.config.kv_quant_override = null;
    }
    install(sch, params, s, owned_draft);
    return true;
}

/// The open itself, at the context the owner decided (a launch or per-model `ctx_size` reaches Splash).
fn openSplash(sch: *Scheduler, params: anytype, t: *const abi.Engine, spec: Served.Spec, model_max: u32) !*Served {
    var at = spec;
    at.context = openContext(.splash, try decideEngineContext(params, t, spec, model_max, .outside), params.entry.served.source);
    const s = try Served.open(sch.allocator, .splash, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
    errdefer s.close();
    try confirmEngineContext(params, s);
    return s;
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

test "a Splash context refusal leaves the model's 4-bit KV choice to MLX" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const io = testing.io;
    const families = @import("../../splash/families.zig");
    const device = &families.process.get().device;
    const saved = device.load(.acquire);
    defer device.store(saved, .release);
    device.store(.served, .release);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen3_5","hidden_size":5120,"num_hidden_layers":64,"vocab_size":248320}
    });
    try tmp.dir.createDirPath(io, "drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/model.safetensors", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    var sch = @import("../commit.zig").cacheScheduler(testing.allocator);
    sch.registry = reg;
    sch.queue_cap = 33;
    // Refuse before the engine starts, even on a Mac with the real binary installed.
    const kv = @import("../../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig.affine(4);
    var config: ModelConfig = .{ .model_type = "qwen3_5", .kv_quant_override = kv, .ctx_override = families.Family.qwen38_27b.maxContext() + 1 };
    const params: scheduler_mod.LoadParams = .{
        .registry = reg,
        .entry = try reg.registerStub("cold", path, 0),
        .model_dir = path,
        .config = &config,
        .tok = undefined,
        .chat_config = undefined,
    };
    try testing.expect(!try splashOpen(&sch, params));
    try testing.expectEqual(kv, config.kv_quant_override orelse return error.MissingKvOverride);
    config.splash_override = true;
    try testing.expectError(error.ContextUnservable, splashOpen(&sch, params));
}

test "a GGUF stub decides what llama.cpp will open: its own 8192, not the header's trained window" {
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
}

test "a GGUF row reports its header's dimensions and its engine's vocab, never the stub's" {
    // Bar: every dimension /v1/models and /props read is set, none left at the stub's.
    var config: ModelConfig = .{ .model_type = "gguf" };
    const info: gguf_pick.Info = .{ .block_count = 42, .embedding_length = 2560, .head_count = 8, .head_count_kv = 2, .key_length = 256 };
    adoptGguf(&config, &info, 262144, 8192);
    try std.testing.expectEqual(@as(u32, 262144), config.vocab_size);
    try std.testing.expectEqual(@as(u32, 2560), config.hidden_size);
    try std.testing.expectEqual(@as(u32, 42), config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 8), config.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 2), config.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 256), config.head_dim);
    try std.testing.expectEqual(@as(u32, 8192), config.max_position_embeddings);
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

test "an outside engine's memory refusal is InsufficientMemory: the load unloads idle models and retries" {
    const testing = std.testing;
    const overrides = @import("../../../sdk/util/system.zig").memoryOverrides();
    const saved = overrides.*;
    defer overrides.* = saved;
    overrides.load_available = 1;
    const Table = struct {
        fn probe(_: abi.Str, _: abi.Str, _: *abi.Verdict) callconv(.c) bool {
            return true;
        }
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 1 << 20;
            return .{};
        }
    };
    var t: abi.Engine = undefined;
    t.probe = Table.probe;
    t.load_bytes = Table.loadBytes;
    const registry = try @import("../../../host/registry/registry.zig").ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer registry.deinit();
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_cap = 1;
    sch.registry = registry;
    var config: ModelConfig = .{ .model_type = "example" };
    const params = .{
        .model_dir = @as([]const u8, "/nonexistent"),
        .config = &config,
        .entry = try registry.registerStub("cold", "/nonexistent", 0),
        .tok = @as(*tokenizer_mod.Tokenizer, undefined),
        .chat_config = @as(*chat_mod.ChatConfig, undefined),
        .tokenize_cache_entries = @as(u32, 0),
    };
    try testing.expectError(error.InsufficientMemory, loadOutside(&sch, params, "example engine", .plugin, &t));
}

test "a GGUF past free memory is refused before llama.cpp opens it" {
    const testing = std.testing;
    if (served_mod.table(.llama) == null or !builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const overrides = @import("../../../sdk/util/system.zig").memoryOverrides();
    const saved = overrides.*;
    defer overrides.* = saved;
    overrides.load_available = 1;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = try gguf_pick.buildHeader(testing.allocator, &.{.{ .key = "general.architecture", .value = .{ .str = "qwen3" } }});
    defer testing.allocator.free(header);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "m.gguf", .data = header });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fs.path.join(testing.allocator, &.{ buf[0..try tmp.dir.realPath(testing.io, &buf)], "m.gguf" });
    defer testing.allocator.free(path);
    const registry = try @import("../../../host/registry/registry.zig").ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer registry.deinit();
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.queue_cap = 1;
    sch.registry = registry;
    sch.hot_prefix_cache = null;
    sch.metrics = null;
    sch.engine_gauges = .{};
    var config: ModelConfig = .{ .model_type = "gguf" };
    const params = .{
        .entry = try registry.registerStub("cold-gguf", path, 0),
        .config = &config,
        .llama = @import("../../../sdk/quant/gguf/llama_settings.zig").Settings{},
        .tok = @as(*tokenizer_mod.Tokenizer, undefined),
        .chat_config = @as(*chat_mod.ChatConfig, undefined),
        .tokenize_cache_entries = @as(u32, 0),
    };
    try testing.expectError(error.InsufficientMemory, loadGguf(&sch, params, .{ .path = path, .engine = .llama }));
}

test "a bill that holds its KV takes the load headroom on the weights alone" {
    const testing = std.testing;
    const overrides = @import("../../../sdk/util/system.zig").memoryOverrides();
    const saved = overrides.*;
    defer overrides.* = saved;
    overrides.load_available = 1536 << 20;
    overrides.device_working_set = 1 << 40;
    const Table = struct {
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 512 << 20;
            return .{};
        }
    };
    var t: abi.Engine = undefined;
    t.load_bytes = Table.loadBytes;
    const registry = try @import("../../../host/registry/registry.zig").ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer registry.deinit();
    var sch: Scheduler = undefined;
    sch.allocator = testing.allocator;
    sch.io = testing.io;
    sch.registry = registry;
    const params = .{ .entry = try registry.registerStub("cold", "/nonexistent", 0) };
    var host: abi.Host = .{ .ctx = undefined, .log = undefined, .wake = undefined };
    const o: abi.Open = .{ .model_dir = .{}, .model_type = .{}, .config_json = .{}, .context = 0, .max_concurrent = 1, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = &host };
    try admitBill(&sch, params, "llama.cpp", "m.gguf", &t, &o, 4096);
    try testing.expectError(error.InsufficientMemory, admitBill(&sch, params, "engine", "m", &t, &o, null));
}

test "Sushi opens at its own window unless the model's ctx_size asks for one" {
    try std.testing.expectEqual(@as(u32, 0), openContext(.sushi, 1 << 20, .launch_flag));
    try std.testing.expectEqual(@as(u32, 65536), openContext(.sushi, 65536, .model_setting));
    try std.testing.expectEqual(@as(u32, 1 << 20), openContext(.plugin, 1 << 20, .launch_flag));
}

// Bar: Neural Engine admission checks host RAM only, neither evicting MLX GPU residents nor declining when Metal's working set is full.
test "3D load gate: aneAdmit checks host RAM without evicting or failing on Metal working-set headroom" {
    const testing = std.testing;
    const GiB: u64 = 1 << 30;
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    const system = @import("../../../sdk/util/system.zig");
    const reg_mod = @import("../../../host/registry/registry.zig");
    const saved_skip = scheduler_mod.globals().skip_mem_preflight;
    defer scheduler_mod.globals().skip_mem_preflight = saved_skip;
    scheduler_mod.globals().skip_mem_preflight = false;
    const saved_unload = reg_mod.generations().last_unload;
    defer reg_mod.generations().last_unload = saved_unload;

    // 40 GiB host RAM free while an idle 242 GiB MLX model leaves 15 GiB of Metal working set -> ANE fits without evicting it.
    {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        t.model[0].bytes_resident = 242 * GiB;
        t.model[0].bytes_live = 242 * GiB;
        t.model[1].refcount.store(1, .release);
        system.memoryOverrides().* = .{
            .device_working_set = 257 * GiB,
            .mlx = .{ .active = 242 * GiB, .pool = 0 },
            .load_available = 40 * GiB,
        };
        try testing.expect(aneFitRam(&t.sch, "ane", "/ane", 15 * GiB));
        try testing.expectEqual(reg_mod.LoadState.ready, t.model[0].state);
    }

    // Same machine with the 242 GiB MLX model busy -> ANE still admits on host RAM, and declines when host RAM itself is short.
    {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        for (t.model) |m| m.refcount.store(1, .release);
        system.memoryOverrides().* = .{
            .device_working_set = 257 * GiB,
            .mlx = .{ .active = 242 * GiB, .pool = 0 },
            .load_available = 40 * GiB,
        };
        try testing.expect(aneFitRam(&t.sch, "ane", "/ane", 15 * GiB));
        system.memoryOverrides().load_available = 5 * GiB;
        try testing.expect(!aneFitRam(&t.sch, "ane", "/ane", 15 * GiB));
    }
}
