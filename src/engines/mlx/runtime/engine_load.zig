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
const drafterFor = @import("cold_load.zig").drafterFor;
const availForLoad = @import("preflight.zig").availForLoad;
const memInsufficientForLoad = @import("preflight.zig").memInsufficientForLoad;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const AneSettings = @import("../../ane/engine.zig").Settings;
const splash_engine = @import("../../splash/engine.zig");
const glp_mod = @import("../../../sdk/weights/glp.zig");
const lora_mod = @import("../../../sdk/weights/lora.zig");
const distributed = @import("../cluster/distributed.zig");
const owner = @import("../../../host/registry/served_context.zig");
const cpu_state = @import("../../../host/registry/cpu_state.zig");
const moveModelSettings = @import("../../../host/registry/model_settings_apply.zig").moveModelSettings;
const gguf_pick = @import("../../../sdk/quant/gguf/engine_pick.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;

/// A GGUF on llama.cpp: decide the served context (the GGUF's trained length, the engine's `context_for`),
/// open at it, confirm, install, ready.
pub fn loadGguf(sch: *Scheduler, params: anytype, route: GgufRoute) !void {
    const kind = served_mod.fromGguf(route.engine);
    return loadGgufOn(sch, params, route, kind, served_mod.table(kind) orelse return error.EngineUnavailable);
}

/// `loadGguf` on `kind`'s table `t`.
fn loadGgufOn(sch: *Scheduler, params: anytype, route: GgufRoute, kind: Kind, t: *const abi.Engine) !void {
    const settings = try std.json.Stringify.valueAlloc(sch.allocator, params.llama, .{});
    defer sch.allocator.free(settings);
    var info = gguf_pick.readFromFile(sch.io, sch.allocator, route.path) catch gguf_pick.Info{};
    defer info.deinit(sch.allocator);
    const trained = info.context_length;
    const spec: Served.Spec = .{ .model_dir = route.path, .max_concurrent = sch.queue_cap, .settings_json = settings };
    var at = spec;
    at.context = try decideEngineContext(params, t, spec, trained, .llama);
    const host = served_mod.loadHost(sch);
    const o: abi.Open = .{ .model_dir = .of(route.path), .model_type = .{}, .config_json = .{}, .context = at.context, .max_concurrent = sch.queue_cap, .memory_budget = 0, .settings_json = .of(settings), .options_json = .{}, .host = &host };
    try admitBill(sch, params, "llama.cpp", route.path, t, &o, gguf_files.ggufBytes(sch.io, route.path));
    const s = try Served.openTable(sch.allocator, kind, t, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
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
    const avail = availForLoad(sch.registry, sch.io, need);
    const required = @max(loadRequirementBytes(weights orelse need), need +| (1 << 30));
    if (need > 0 and avail > 0 and avail < required) {
        log.err("[engine] {s} needs ~{d:.1} GB for {s}, {d:.1} GB available\n", .{
            name,
            @as(f64, @floatFromInt(required)) / 1_073_741_824.0,
            path,
            @as(f64, @floatFromInt(avail)) / 1_073_741_824.0,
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
    makeRoomInRam(sch, params.entry.id, need);
    if (!scheduler_mod.globals().skip_mem_preflight) {
        const avail = availForLoad(sch.registry, sch.io, need);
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

/// Try to open `params.model_dir` on Splash (Metal 4 + DFlash2).
/// Returns `true` when Splash opened and installed the model, `false` to fall back (auto mode): to MLX, a GGUF to llama.cpp.
/// When the user explicitly pinned `"engine": "splash"`, failures return an error instead of silently falling back.
pub fn splashOpen(sch: *Scheduler, params: anytype) !bool {
    // Splash is a macOS binary: elsewhere the setting means nothing.
    if (comptime builtin.os.tag != .macos) return false;
    return splashOpenOn(sch, params, served_mod.table(.splash).?);
}

/// `splashOpen` on Splash's table `t`.
fn splashOpenOn(sch: *Scheduler, params: anytype, t: *const abi.Engine) !bool {
    const explicit = params.config.splash_override == true;
    const gpa = sch.allocator;
    const dir = if (params.gguf) |route| route.path else params.model_dir;
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    // One answer for the config, the bill, the open and the unloaded row; a GGUF's `load_vision` was set without it.
    const tower = if (params.gguf != null) served_mod.splashTower(sch.io, gpa, params.entry.settingsNames().path, params.entry.path) else null;
    defer if (tower) |t_| gpa.free(t_);
    const cfg = if (params.gguf != null) try served_mod.ggufConfig(gpa, dir, tower != null) else std.Io.Dir.cwd().readFileAlloc(sch.io, cfg_path, gpa, .limited(4 << 20)) catch |err| {
        log.debug("[splash] skip {s}: read config.json failed ({s})\n", .{ dir, @errorName(err) });
        return false;
    };
    defer gpa.free(cfg);

    const launch = @import("../../../host/http/server.zig").launch();
    const roots = launch.modelRoots();
    const pick = served_mod.splashPick(sch.io, gpa, dir, cfg, .{
        .setting = params.config.splash_override,
        .launch_on = params.splash,
        .ggufs_on = launch.splash_ggufs,
        .ane = served_mod.aneWanted(params.config, params.ane),
        .drafter = drafterFor(params.no_drafter, params.drafter_dir, params.config.drafter_override),
        .names = .{ .launched = params.entry.settingsNames().path, .path = params.entry.path },
        .roots = roots,
    });
    const fam, const draft_path = switch (pick) {
        .takes => |p| .{ p.family, p.draft },
        .needs_draft => |family| {
            var note: [1024]u8 = undefined;
            const offer = served_mod.fittingOffer(sch.io, family, dir, served_mod.splashCapacity(sch.registry.max_resident_mem));
            if (explicit) {
                log.err("[splash] {s}: no matching DFlash2 draft on disk{s}{s}\n", .{ dir, if (offer != null) "; mlx-serve pull " else "", if (offer) |o| o.repo else "" });
                return error.EngineProbeRefused;
            }
            if (offer) |o| log.warn("{s}\n", .{served_mod.missingDraftNote(&note, dir, o)});
            return false;
        },
        .declines => |why| {
            if (explicit) {
                log.err("[splash] {s}: {s}\n", .{ dir, why });
                return error.EngineProbeRefused;
            }
            if (params.gguf != null and params.drafter_dir.len > 0)
                log.warn("[splash] {s}: serving on llama.cpp, which ignores --drafter ({s})\n", .{ dir, why })
            else
                log.debug("[splash] skip {s}: {s}\n", .{ dir, why });
            return false;
        },
    };
    defer gpa.free(draft_path);

    const pre_settings = try std.json.Stringify.valueAlloc(gpa, splash_engine.Settings{
        .drafter = draft_path,
        .search_roots = roots,
        .mmproj = tower,
    }, .{});
    defer gpa.free(pre_settings);
    const host = served_mod.loadHost(sch);
    const bill_open: abi.Open = .{
        .model_dir = .of(dir),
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
    if (t.load_bytes(&bill_open, &need).code != .ok) {
        if (explicit) return error.EngineProbeRefused;
        return false;
    }
    makeRoomInRam(sch, params.entry.id, need);
    const skip_preflight = scheduler_mod.globals().skip_mem_preflight;
    const avail = availForLoad(sch.registry, sch.io, need);
    if (!skip_preflight and memInsufficientForLoad(need, avail)) {
        log.warn("[splash] {s} needs ~{d:.1} GB, {d:.1} GB available\n", .{
            dir,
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
        .load_vision = params.load_vision or tower != null,
        .mmproj = tower,
    }, .{});
    defer gpa.free(settings);

    const spec: Served.Spec = .{
        .model_dir = dir,
        .model_type = params.config.model_type,
        .max_concurrent = served_mod.splashRequests(launch.max_concurrent, sch.queue_cap),
        .settings_json = settings,
        .config_json = cfg,
        .memory_budget = served_mod.splashBudget(if (skip_preflight) 0 else avail, sch.registry.max_resident_mem, sch.registry.current_resident_bytes),
    };
    // A GGUF's stub makes way for its own tokenizer and template, which Splash leaves to the host.
    var state: ?cpu_state.CpuState = if (params.gguf != null) cpu_state.ggufTextCpuState(gpa, sch.io, dir, tower != null) catch |err| {
        log.warn("[splash] {s}: its header makes no tokenizer or config ({s})\n", .{ dir, @errorName(err) });
        if (explicit) return err;
        return false;
    } else null;
    defer if (state) |*st| cpu_state.freeCpuState(gpa, st);
    // A GGUF's trained window bounds it as on llama.cpp, and as its unloaded row said (`served_stub.predict`).
    const model_max = if (params.gguf != null) trained: {
        var info = gguf_pick.readFromFile(sch.io, gpa, dir) catch |err| {
            log.warn("[splash] {s}: its header cannot be read ({s})\n", .{ dir, @errorName(err) });
            if (explicit) return err;
            return false;
        };
        defer info.deinit(gpa);
        break :trained info.context_length;
    } else fam.maxContext();
    // What the MLX path gets back when this one gives the pack up.
    const served_prior = params.entry.served;
    const config_prior = params.config.served;
    const s = openSplash(sch, params, t, spec, model_max) catch |err| {
        if (explicit) return err;
        log.warn("[splash] {s} failed to open ({s}); serving on {s}\n", .{ dir, @errorName(err), served_mod.splashElse(dir) });
        params.entry.served = served_prior;
        params.config.served = config_prior;
        return false;
    };
    errdefer s.close();
    const owned_draft = try gpa.dupe(u8, draft_path);
    // A failed automatic open leaves the original KV choice to the engine that takes over.
    if (kv_format == null) {
        log.warn("[splash] {s}: {s} has no 4-bit KV on Splash; keeping INT8\n", .{ dir, fam.name() });
        params.config.kv_quant_override = null;
    }
    if (state) |st| {
        moveModelSettings(params.config, params.chat_config, st.config, st.chat_config);
        std.mem.swap(ModelConfig, params.config, st.config);
        std.mem.swap(tokenizer_mod.Tokenizer, params.tok, st.tok);
        std.mem.swap(chat_mod.ChatConfig, params.chat_config, st.chat_config);
    }
    install(sch, params, s, owned_draft);
    return true;
}

/// The open itself, at the context the owner decided (a launch or per-model `ctx_size` reaches Splash).
fn openSplash(sch: *Scheduler, params: anytype, t: *const abi.Engine, spec: Served.Spec, model_max: u32) !*Served {
    var at = spec;
    at.context = openContext(.splash, try decideEngineContext(params, t, spec, model_max, .outside), params.entry.served.source);
    const s = try Served.openTable(sch.allocator, .splash, t, at, &params.entry.load_progress, &sch.engine_gauges, sch.metrics);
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

/// Splash's or llama.cpp's table with its runtime left out: `open` keeps what it was asked, or fails as an engine that
/// cannot start.
const FakeOpen = struct {
    const fake = @import("../../../testing/fake_engine.zig").own_thread;
    var fails = false;
    /// The context asked for (0 = the engine's own); null = never opened.
    var asked: ?u32 = null;
    var bf4 = false;
    /// Whether a projector was asked for.
    var mmproj = false;
    /// The file that projector's link in the assembly leads to; "" = the assembly has none.
    var linked: []const u8 = "";
    var linked_buf: [std.fs.max_path_bytes]u8 = undefined;
    /// The draft folder it was handed.
    var draft: []const u8 = "";
    var draft_buf: [std.fs.max_path_bytes]u8 = undefined;
    /// Set, the open refuses a draft whose `hidden_size` is another, as Splash does.
    var draft_width: ?u32 = null;

    fn splash() abi.Engine {
        var t = served_mod.table(.splash).?.*;
        inline for (.{ "close", "status", "memory", "trim", "alive" }) |f| @field(t, f) = @field(fake, f);
        t.open = openSplashed;
        return t;
    }

    fn llama() !abi.Engine {
        var t = fake;
        t.context_for = (served_mod.table(.llama) orelse return error.SkipZigTest).context_for;
        t.open = openLlama;
        return t;
    }

    fn openSplashed(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
        bf4 = std.mem.indexOf(u8, abi.items(u8, o.settings_json), "\"q4_gs32_zpf16\"") != null;
        mmproj = false;
        if (std.json.parseFromSlice(splash_engine.Settings, std.testing.allocator, abi.items(u8, o.settings_json), .{})) |settings| {
            defer settings.deinit();
            mmproj = settings.value.load_vision and settings.value.mmproj != null;
            linked = assembled(o, settings.value) catch "?";
            draft = std.fmt.bufPrint(&draft_buf, "{s}", .{settings.value.drafter orelse ""}) catch "?";
            if (draft_width) |width| if (!draftIs(settings.value.drafter, width)) {
                out.* = abi.Verdict.refuse(.failed, "the draft is another model's");
                return null;
            };
        } else |_| {}
        if (!fails) {
            const h = opened(o, info, out, 1_048_576);
            info.caps.images = mmproj;
            return h;
        }
        out.* = abi.Verdict.refuse(.failed, "planted");
        return null;
    }

    /// What Splash would find as `vision/mmproj.gguf` under these settings.
    fn assembled(o: *const abi.Open, s: splash_engine.Settings) ![]const u8 {
        const families = @import("../../splash/families.zig");
        const a = std.testing.allocator;
        const io = std.testing.io;
        const vision: families.Vision = if (mmproj) .{ .mmproj = s.mmproj.? } else .none;
        const root = try families.createAssembly(io, a, "m", abi.items(u8, o.model_dir), abi.items(u8, o.config_json), s.drafter.?, vision);
        defer {
            families.removeAssembly(io, root);
            a.free(root);
        }
        var dir = try std.Io.Dir.cwd().openDir(io, root, .{});
        defer dir.close(io);
        const n = dir.readLink(io, "vision/mmproj.gguf", &linked_buf) catch |err| return if (err == error.FileNotFound) "" else err;
        return std.fs.path.basename(linked_buf[0..n]);
    }

    fn draftIs(dir: ?[]const u8, width: u32) bool {
        const a = std.testing.allocator;
        const path = std.fs.path.join(a, &.{ dir orelse return false, "config.json" }) catch return false;
        defer a.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(4096)) catch return false;
        defer a.free(bytes);
        const config = std.json.parseFromSlice(struct { hidden_size: u32 = 0 }, a, bytes, .{ .ignore_unknown_fields = true }) catch return false;
        defer config.deinit();
        return config.value.hidden_size == width;
    }

    fn openLlama(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
        return opened(o, info, out, 8192);
    }

    fn opened(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict, own: u32) ?*anyopaque {
        asked = o.context;
        const h = fake.open(o, info, out);
        info.context_window = if (o.context > 0) o.context else own;
        return h;
    }
};

/// The families whose GGUFs go to Splash unasked.
const Gguf = enum { muse, nano };

/// A GGUF of `family` trained for `trained` tokens beside its draft, on a Mac with Splash and memory to spare.
const SplashGguf = struct {
    tmp: std.testing.TmpDir,
    path: []u8,
    device: @TypeOf(@import("../../splash/families.zig").process.get().device.raw),
    memory: system.MemoryOverrides,

    const families = @import("../../splash/families.zig");
    const system = @import("../../../sdk/util/system.zig");
    const nemochonk = @import("../../../sdk/quant/gguf/arch/nemochonk.zig");
    const gguf_file = @import("../../../sdk/testing/gguf_file.zig");
    /// Its folder in `tmp`, where a scan of `models` finds it as `org/pack`.
    const pack = "models/org/pack";

    fn init(a: std.mem.Allocator, family: Gguf, trained: u32) !SplashGguf {
        const io = std.testing.io;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.createDirPath(io, pack ++ "/drafter");
        switch (family) {
            .muse => {
                // The family is read off the size of the vocabulary too.
                const tokens = try arena.allocator().alloc([]const u8, 202_048);
                const types = try arena.allocator().alloc(u32, tokens.len);
                for (tokens, types, 0..) |*t, *ty, i| {
                    t.* = if (i < 5) ([_][]const u8{ "h", "i", "hi", "<|begin|>", "<|end|>" })[i] else try std.fmt.allocPrint(arena.allocator(), "t{d}", .{i});
                    ty.* = if (i == 3 or i == 4) 3 else 1;
                }
                try tmp.dir.writeFile(io, .{ .sub_path = pack ++ "/m.gguf", .data = try @import("../../../testing/muse_gguf.zig").build(arena.allocator(), trained, tokens, types) });
            },
            .nano => {
                var f = try nemochonk.testFile(a, trained);
                defer f.deinit();
                try gguf_file.write(io, a, tmp.dir, pack ++ "/m.gguf", &f);
            },
        }
        try tmp.dir.writeFile(io, .{ .sub_path = pack ++ "/drafter/config.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = pack ++ "/drafter/model.safetensors", .data = "x" });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(io, &buf)];
        const path = try std.fs.path.join(a, &.{ dir, pack, "m.gguf" });
        const memory = system.memoryOverrides().*;
        system.memoryOverrides().load_available = 1 << 40;
        system.memoryOverrides().device_working_set = 1 << 40;
        return .{ .tmp = tmp, .path = path, .device = families.process.get().device.swap(.served, .acq_rel), .memory = memory };
    }

    /// Its projector, in the same folder.
    fn addTower(self: *SplashGguf, a: std.mem.Allocator) !void {
        var f = try nemochonk.testTower(a, "Nano");
        defer f.deinit();
        try gguf_file.write(std.testing.io, a, self.tmp.dir, pack ++ "/mmproj-m.gguf", &f);
    }

    fn deinit(self: *SplashGguf, a: std.mem.Allocator) void {
        system.memoryOverrides().* = self.memory;
        families.process.get().device.store(self.device, .release);
        a.free(self.path);
        self.tmp.cleanup();
    }
};

fn testScheduler(a: std.mem.Allocator, reg: *@import("../../../host/registry/registry.zig").ModelRegistry) Scheduler {
    var sch = @import("../commit.zig").cacheScheduler(a);
    sch.registry = reg;
    sch.queue_cap = 33;
    sch.engine_gauges = .{};
    return sch;
}

const ContextCase = struct {
    launch: u32 = 0,
    setting: ?u32 = null,
    /// What the row shows before the load and the entry holds after it; null = refused.
    tokens: ?u32,
    source: owner.Source = .model_setting,
    /// What the engine is asked to open at; 0 = its own.
    asked: u32 = 0,
};

/// Each case on a fresh entry: the unloaded row, then the load through Splash's turn and, where it passes, llama.cpp's.
fn expectContexts(family: Gguf, trained: u32, kind: Kind, cases: []const ContextCase) !void {
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const served_stub = @import("../../../host/registry/served_stub.zig");
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    var gguf = try SplashGguf.init(a, family, trained);
    defer gguf.deinit(a);
    const launch_ctx = &@import("../../../host/http/server.zig").serverState().server_config.max_context_size;
    const saved = launch_ctx.*;
    defer launch_ctx.* = saved;
    FakeOpen.fails = false;
    for (cases) |c| {
        launch_ctx.* = c.launch;
        FakeOpen.asked = null;
        var ov: @import("../../../host/registry/model_settings.zig").Override = .{ .ctx_size = c.setting };
        const row = served_stub.predict(io, a, "", gguf.path, true, &ov, false).?;
        try testing.expectEqual(c.tokens, row.record.advertised());
        try testing.expectEqual(@as(owner.Runtime, if (kind == .splash) .outside else .llama), row.record.runtime);
        try testing.expectEqual(trained, row.record.model_max);

        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        var sch = testScheduler(a, reg);
        var stub = try cpu_state.buildGgufStubCpuState(a, .llama, c.launch);
        var ours = true;
        defer if (ours) cpu_state.freeCpuState(a, &stub);
        @import("../../../host/registry/model_settings_apply.zig").applyModelSettings(stub.config, stub.chat_config, &ov, true);
        const route: GgufRoute = .{ .path = gguf.path, .engine = .llama };
        const params: scheduler_mod.LoadParams = .{
            .registry = reg,
            .entry = try reg.registerStub("m", gguf.path, 0),
            .model_dir = gguf.path,
            .config = stub.config,
            .tok = stub.tok,
            .chat_config = stub.chat_config,
            .gguf = route,
        };
        if (kind == .llama or c.tokens == null) {
            // Pinned to Splash, the refusal is the load's own error.
            stub.config.splash_override = true;
            try testing.expectError(if (kind == .llama) error.EngineProbeRefused else error.ContextUnservable, splashOpenOn(&sch, params, &splash));
            stub.config.splash_override = null;
            try testing.expect(!try splashOpenOn(&sch, params, &splash));
            try testing.expectEqual(@as(?u32, null), FakeOpen.asked);
        }
        if (c.tokens == null) {
            try testing.expectEqual(owner.State.unservable, row.record.state);
            try testing.expectError(error.ContextUnservable, loadGgufOn(&sch, params, route, .llama, &llama));
            try testing.expectEqual(@as(?u32, null), FakeOpen.asked);
            continue;
        }
        if (kind == .splash) try testing.expect(try splashOpenOn(&sch, params, &splash)) else try loadGgufOn(&sch, params, route, .llama, &llama);
        ours = false; // the registry's now
        try testing.expectEqual(kind, params.entry.engine.?.kind);
        try testing.expectEqual(@as(?u32, c.asked), FakeOpen.asked);
        try testing.expectEqual(c.source, row.record.source);
        try testing.expectEqual(c.source, params.entry.served.source);
        // The row goes on showing the load's own record.
        try testing.expectEqual(params.entry.served.key, row.key);
        try testing.expectEqual(c.tokens, served_stub.shown(&params.entry.served, row).advertised());
        try testing.expectEqual(trained, params.entry.config.?.max_position_embeddings);
    }
}

test "a GGUF of Splash's native context: the load serves what its row said before it" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_]Gguf{ .muse, .nano }) |family| try expectContexts(family, 1_048_576, .splash, &.{
        .{ .tokens = 1_048_576, .source = .model_max },
        .{ .launch = 262_144, .tokens = 262_144, .source = .launch_flag, .asked = 262_144 },
        .{ .launch = 2_000_000, .tokens = 1_048_576, .source = .launch_flag_clamped, .asked = 1_048_576 },
        .{ .launch = 262_144, .setting = 65_536, .tokens = 65_536, .asked = 65_536 },
        .{ .setting = 2_000_000, .tokens = null },
    });
}

test "a GGUF of another context, which Splash refuses, is llama.cpp's before the load and after" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_]Gguf{ .muse, .nano }) |family| try expectContexts(family, 131_072, .llama, &.{
        .{ .tokens = 8192, .source = .runtime },
        .{ .launch = 262_144, .tokens = 131_072, .source = .launch_flag_clamped, .asked = 131_072 },
        .{ .launch = 262_144, .setting = 65_536, .tokens = 65_536, .asked = 65_536 },
        .{ .setting = 262_144, .tokens = null },
    });
}

test "a GGUF's engine setting outranks --mlx-gguf: Splash or llama.cpp takes the file, before the load and at it" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_]Gguf{ .muse, .nano }) |family| try expectSettingOutranks(family);
}

fn expectSettingOutranks(family: Gguf) !void {
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const http = @import("../../../host/http/server.zig");
    const models = @import("../../../host/api/models.zig");
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const claims = &@import("../../../sdk/quant/gguf/claim.zig").claimState().enabled;
    const splash = FakeOpen.splash();
    const saved = .{ claims.*, http.launch().splash_ggufs, settings.* };
    defer claims.*, http.launch().splash_ggufs, settings.* = saved;
    // What main sets for `--mlx-gguf`.
    claims.*, http.launch().splash_ggufs = .{ true, false };
    FakeOpen.fails = false;
    const Case = struct { trained: u32 = 1_048_576, engine: ?model_settings.Engine, on: enum { splash, refused, llama, mlx }, tokens: ?u32 = null };
    for ([_]Case{
        .{ .engine = .splash, .on = .splash, .tokens = 1_048_576 },
        .{ .engine = .splash, .trained = 131_072, .on = .refused, .tokens = 8192 },
        .{ .engine = .llama, .on = .llama, .tokens = 8192 },
        // MLX has no loader for a NemoChonk GGUF: the flag names an engine for GGUFs, and llama.cpp is what is left.
        .{ .engine = .mlx, .on = if (family == .nano) .llama else .mlx },
        .{ .engine = null, .on = if (family == .nano) .llama else .mlx },
    }) |c| {
        var gguf = try SplashGguf.init(a, family, c.trained);
        defer gguf.deinit(a);
        const file = if (c.engine) |e| try std.fmt.allocPrint(a, "{{\"{s}\": {{\"engine\": \"{s}\"}}}}", .{ gguf.path, @tagName(e) }) else try a.dupe(u8, "{}");
        defer a.free(file);
        settings.* = try model_settings.parse(a, file);
        defer settings.deinit();
        var ov = settings.lookup(a, gguf.path);
        defer ov.deinit(a);

        // The claim startup routes by, then the state a load on request builds by it.
        const claimed = cpu_state.mlxGgufPath(io, a, gguf.path, ov.ggufChoice());
        defer if (claimed) |p| a.free(p);
        try testing.expectEqual(c.on == .mlx, claimed != null);
        var state = try cpu_state.preloadCpuState(a, io, gguf.path, 0, ov.ggufChoice());
        defer if (state.gguf) |g| a.free(g.path);
        var ours = true;
        defer if (ours) cpu_state.freeCpuState(a, &state);
        try testing.expectEqual(c.on == .mlx, state.gguf == null);
        try testing.expectEqual(c.on != .mlx, std.mem.eql(u8, state.config.model_type, "gguf"));
        @import("../../../host/registry/model_settings_apply.zig").applyModelSettings(state.config, state.chat_config, &ov, true);

        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        // The second listing knows the claim the first one's render made.
        for (0..2) |_| {
            try models.refreshStubs(a, io, reg);
            const row = try models.renderModelEntry(a, io, entry, null);
            defer a.free(row);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
            defer parsed.deinit();
            try testing.expectEqualStrings(switch (c.on) {
                .splash => "splash",
                .mlx => "mlx-gguf",
                .refused, .llama => "gguf",
            }, parsed.value.object.get("meta").?.object.get("engine").?.string);
            if (c.tokens) |n| try testing.expectEqual(@as(i64, n), parsed.value.object.get("context_length").?.integer);
        }

        var sch = testScheduler(a, reg);
        const params: scheduler_mod.LoadParams = .{ .registry = reg, .entry = entry, .model_dir = gguf.path, .config = state.config, .tok = state.tok, .chat_config = state.chat_config, .gguf = state.gguf };
        FakeOpen.asked = null;
        switch (c.on) {
            .refused => try testing.expectError(error.EngineProbeRefused, splashOpenOn(&sch, params, &splash)),
            .llama, .mlx => try testing.expect(!try splashOpenOn(&sch, params, &splash)),
            .splash => {
                try testing.expect(try splashOpenOn(&sch, params, &splash));
                ours = false; // the registry's now
                try testing.expectEqual(Kind.splash, entry.engine.?.kind);
            },
        }
        try testing.expectEqual(c.on == .splash, FakeOpen.asked != null);
    }
}

test "a --model GGUF's engine setting still serves it once unloaded, over --mlx-gguf, discovered under another name or not" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    for ([_]Gguf{ .muse, .nano }) |family| try expectSettingKept(family);
}

fn expectSettingKept(family: Gguf) !void {
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const http = @import("../../../host/http/server.zig");
    const models = @import("../../../host/api/models.zig");
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const claims = &@import("../../../sdk/quant/gguf/claim.zig").claimState().enabled;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    const saved = .{ claims.*, http.launch().splash_ggufs, settings.* };
    defer claims.*, http.launch().splash_ggufs, settings.* = saved;
    claims.*, http.launch().splash_ggufs = .{ true, false };
    FakeOpen.fails = false;
    var gguf = try SplashGguf.init(a, family, 1_048_576);
    defer gguf.deinit(a);
    const folder = std.fs.path.dirname(gguf.path).?;
    const slashed = try std.fmt.allocPrint(a, "{s}/", .{folder});
    defer a.free(slashed);
    const root = folder[0 .. folder.len - SplashGguf.pack.len - 1];
    const models_root = try std.fs.path.join(a, &.{ root, "models" });
    defer a.free(models_root);
    try gguf.tmp.dir.symLink(io, SplashGguf.pack, "alias", .{ .is_directory = true });
    const alias = try std.fs.path.join(a, &.{ root, "alias" });
    defer a.free(alias);
    try gguf.tmp.dir.symLink(io, gguf.path, "alias.gguf", .{});
    const file_alias = try std.fs.path.join(a, &.{ root, "alias.gguf" });
    defer a.free(file_alias);
    for ([_]struct { named: []const u8, key: []const u8, engine: Kind = .splash, tokens: i64 = 1_048_576, discovered: bool = false }{
        .{ .named = slashed, .key = folder },
        .{ .named = slashed, .key = folder, .engine = .llama, .tokens = 8192 },
        // The app keys a GGUF by its file.
        .{ .named = slashed, .key = gguf.path },
        // `--model-dir` lists the pack by its real folder, which has no setting.
        .{ .named = alias, .key = alias, .discovered = true },
        .{ .named = alias, .key = alias, .engine = .llama, .tokens = 8192, .discovered = true },
        .{ .named = gguf.path, .key = gguf.path, .discovered = true },
        .{ .named = file_alias, .key = file_alias, .discovered = true },
        .{ .named = file_alias, .key = gguf.path, .engine = .llama, .tokens = 8192, .discovered = true },
    }) |c| {
        const file = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"engine\": \"{s}\", \"alias\": \"chat\"}}}}", .{ c.key, @tagName(c.engine) });
        defer a.free(file);
        settings.* = try model_settings.parse(a, file);
        defer settings.deinit();
        const found = if (c.discovered) try @import("../../../host/registry/discovery.zig").discoverModelsMany(io, a, &.{models_root}) else null;
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, found, 1, 0, null);
        defer reg.deinit();
        const file_named = try @import("../../../sdk/quant/gguf/files.zig").resolveGgufFile(io, a, c.named);
        defer a.free(file_named);
        const entry = try reg.entryForFile("m", c.named, file_named, 4);
        try testing.expectEqual(@as(usize, 1), reg.entries.count());
        try testing.expectEqualStrings(if (c.discovered) "org/pack" else "m", entry.id);
        try testing.expectEqualStrings(folder, entry.path);
        var sch = testScheduler(a, reg);
        // The boot's load, then the one after the unload.
        for (0..2) |_| {
            var ov = model_settings.lookupModel(settings, a, io, entry.settingsNames());
            defer ov.deinit(a);
            var state = try cpu_state.preloadCpuState(a, io, entry.path, 0, ov.ggufChoice());
            var ours = true;
            defer if (ours) cpu_state.freeCpuState(a, &state);
            const route = state.gguf orelse return error.ClaimedByMlx;
            defer a.free(route.path);
            try testing.expectEqualStrings(gguf.path, route.path);
            @import("../../../host/registry/model_settings_apply.zig").applyModelSettings(state.config, state.chat_config, &ov, true);
            const params: scheduler_mod.LoadParams = .{ .registry = reg, .entry = entry, .model_dir = entry.path, .config = state.config, .tok = state.tok, .chat_config = state.chat_config, .gguf = route };
            entry.state = .loading;
            const on_splash = try splashOpenOn(&sch, params, &splash);
            if (!on_splash) try loadGgufOn(&sch, params, route, .llama, &llama);
            ours = false; // the registry's now
            try testing.expectEqual(c.engine, entry.engine.?.kind);
            try expectNamed(reg, entry.id);

            entry.unloadResident();
            reg.mutex.lockUncancelable(io);
            reg.markUnloadedLocked(entry);
            reg.mutex.unlock(io);
            try expectNamed(reg, entry.id);
            for (0..2) |_| {
                try models.refreshStubs(a, io, reg);
                const row = try models.renderModelEntry(a, io, entry, null);
                defer a.free(row);
                const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
                defer parsed.deinit();
                const meta = parsed.value.object.get("meta").?.object;
                try testing.expectEqualStrings(if (c.engine == .splash) "splash" else "gguf", meta.get("engine").?.string);
                try testing.expectEqualStrings("gguf", meta.get("architecture").?.string);
                try testing.expectEqual(@as(i64, 1_048_576), meta.get("model_max_tokens").?.integer);
                try testing.expectEqual(c.tokens, parsed.value.object.get("context_length").?.integer);
            }
        }
    }
}

/// The settings' alias names the model `id`, and a name nothing listed stays unknown (404 under `--strict-model-ids`).
fn expectNamed(reg: *@import("../../../host/registry/registry.zig").ModelRegistry, id: []const u8) !void {
    const request_model = @import("../../../host/api/request_model.zig");
    const chat = "/v1/chat/completions";
    try std.testing.expectEqualStrings(id, request_model.resolveRequestModelId(reg, &request_model.g_model_aliases, "chat", chat).id);
    try std.testing.expect(request_model.resolveRequestModelId(reg, &request_model.g_model_aliases, "chats", chat) == .unknown_name);
}

/// What a client reads of a row's engine and images.
const RowSays = struct {
    engine: enum { splash, gguf },
    /// `engines` holds Splash: its pin would load.
    pinnable: bool = true,
    images: bool,
};

fn expectRow(a: std.mem.Allocator, reg: *@import("../../../host/registry/registry.zig").ModelRegistry, entry: anytype, want: RowSays) !void {
    const testing = std.testing;
    const models = @import("../../../host/api/models.zig");
    try models.refreshStubs(a, testing.io, reg);
    const row = try models.renderModelEntry(a, testing.io, entry, null);
    defer a.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqualStrings(@tagName(want.engine), root.get("meta").?.object.get("engine").?.string);
    for ([_][]const u8{ "engines", "capabilities", "input_modalities" }, [_][]const u8{ "splash", "vision", "image" }, [_]bool{ want.pinnable, want.images, want.images }) |list, item, has| {
        var found = false;
        for (root.get(list).?.array.items) |v| found = found or std.mem.eql(u8, v.string, item);
        testing.expectEqual(has, found) catch |err| {
            std.debug.print("{s} in {s}: {s}\n", .{ item, list, row });
            return err;
        };
    }
    const show = (try @import("../../../host/api/ollama_routes.zig").showJson(testing.io, a, reg, entry.id)).?;
    defer a.free(show);
    try testing.expectEqual(want.images, std.mem.indexOf(u8, show, "\"vision\"") != null);
}

test "a NemoChonk GGUF's projector: its row, its open and the loaded model agree, again after an eviction" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const splash = FakeOpen.splash();
    var gguf = try SplashGguf.init(a, .nano, 1_048_576);
    defer gguf.deinit(a);
    // Nowhere this test does not own holds a draft.
    const env = @import("../../../env.zig");
    const home_z = try a.dupeSentinel(u8, std.fs.path.dirname(gguf.path).?, 0);
    defer a.free(home_z);
    const home = env.override(.HOME, home_z.ptr);
    defer home.restore();
    const hub = env.override(.HF_HUB_CACHE, home_z.ptr);
    defer hub.restore();
    const no_vision = &scheduler_mod.globals().no_vision;
    const saved = no_vision.*;
    defer no_vision.* = saved;

    const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
    var sch = testScheduler(a, reg);
    for ([_]struct { tower: bool, off: bool = false, fails: bool = false }{
        .{ .tower = false },
        // Beside the same trunk, whose own file did not change.
        .{ .tower = true },
        .{ .tower = true, .off = true },
        .{ .tower = true, .fails = true },
    }) |c| {
        if (c.tower) try gguf.addTower(a);
        no_vision.* = c.off;
        FakeOpen.fails = c.fails;
        const images = c.tower and !c.off;
        try expectRow(a, reg, entry, .{ .engine = .splash, .images = images });

        // A GGUF's stub never says it has a tower, so neither load site asks for one.
        var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
        var ours = true;
        defer if (ours) cpu_state.freeCpuState(a, &stub);
        const params: scheduler_mod.LoadParams = .{ .registry = reg, .entry = entry, .model_dir = gguf.path, .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config, .load_vision = false, .gguf = .{ .path = gguf.path, .engine = .llama } };
        entry.state = .loading;
        const on_splash = try splashOpenOn(&sch, params, &splash);
        try testing.expectEqual(images, FakeOpen.mmproj);
        try testing.expectEqual(!c.fails, on_splash);
        if (c.fails) {
            // llama.cpp starts from the stub, not from half of Splash's state.
            try testing.expectEqualStrings("gguf", stub.config.model_type);
            try testing.expect(!stub.config.has_vision);
            entry.state = .unloaded;
            continue;
        }
        ours = false; // the registry's now
        const config = entry.config.?;
        try testing.expectEqual(images, config.has_vision);
        if (images) try testing.expectEqual(@as(u32, 10), config.image_token_id);
        try expectRow(a, reg, entry, .{ .engine = .splash, .images = images });
        const ids = try entry.tokenizer.?.encode(a, "don't 12345");
        defer a.free(ids);
        try testing.expectEqualSlices(u32, &.{ 1256, 1257, 1000 + ' ', 1258, 1259 }, ids);

        entry.unloadResident();
        reg.mutex.lockUncancelable(io);
        reg.markUnloadedLocked(entry);
        reg.mutex.unlock(io);
        try expectRow(a, reg, entry, .{ .engine = .splash, .images = images });
    }
    no_vision.* = false;
    // The projector goes, then the draft, then the draft is back: the trunk's own file never changes.
    try gguf.tmp.dir.deleteFile(io, SplashGguf.pack ++ "/mmproj-m.gguf");
    try expectRow(a, reg, entry, .{ .engine = .splash, .images = false });
    try gguf.tmp.dir.rename(SplashGguf.pack ++ "/drafter", gguf.tmp.dir, "aside", io);
    try expectRow(a, reg, entry, .{ .engine = .gguf, .pinnable = false, .images = false });
    try gguf.tmp.dir.rename("aside", gguf.tmp.dir, SplashGguf.pack ++ "/drafter", io);
    try expectRow(a, reg, entry, .{ .engine = .splash, .images = false });
}

/// No draft outside `dir` is found while it holds.
const OwnDrafts = struct {
    dir_z: [:0]u8,
    home: env_mod.Override(.HOME),
    hub: env_mod.Override(.HF_HUB_CACHE),

    const env_mod = @import("../../../env.zig");

    fn init(a: std.mem.Allocator, dir: []const u8) !OwnDrafts {
        const dir_z = try a.dupeSentinel(u8, dir, 0);
        return .{ .dir_z = dir_z, .home = env_mod.override(.HOME, dir_z.ptr), .hub = env_mod.override(.HF_HUB_CACHE, dir_z.ptr) };
    }

    fn deinit(self: *OwnDrafts, a: std.mem.Allocator) void {
        self.hub.restore();
        self.home.restore();
        a.free(self.dir_z);
    }
};

/// A load of `entry` as the scheduler makes one on request (`file`: as startup does, by the launched name), then the
/// engine it runs on.
fn loadEntry(a: std.mem.Allocator, sch: *Scheduler, entry: anytype, file: ?[]const u8, splash: *const abi.Engine, llama: *const abi.Engine) !Kind {
    const io = std.testing.io;
    var ov = @import("../../../host/registry/model_settings.zig").lookupModel(&@import("../../../host/api/request_model.zig").g_model_aliases.settings, a, io, entry.settingsNames());
    defer ov.deinit(a);
    var state = try cpu_state.preloadCpuState(a, io, entry.path, 0, ov.ggufChoice());
    var ours = true;
    defer if (ours) cpu_state.freeCpuState(a, &state);
    const found = state.gguf orelse return error.ClaimedByMlx;
    defer a.free(found.path);
    const route: GgufRoute = .{ .path = file orelse found.path, .engine = found.engine };
    @import("../../../host/registry/model_settings_apply.zig").applyModelSettings(state.config, state.chat_config, &ov, true);
    const params: scheduler_mod.LoadParams = .{ .registry = sch.registry, .entry = entry, .model_dir = entry.path, .config = state.config, .tok = state.tok, .chat_config = state.chat_config, .gguf = route };
    entry.state = .loading;
    if (!try splashOpenOn(sch, params, splash)) try loadGgufOn(sch, params, route, .llama, llama);
    ours = false; // the registry's now
    return entry.engine.?.kind;
}

fn evictEntry(reg: *@import("../../../host/registry/registry.zig").ModelRegistry, entry: anytype) void {
    entry.unloadResident();
    reg.mutex.lockUncancelable(std.testing.io);
    defer reg.mutex.unlock(std.testing.io);
    reg.markUnloadedLocked(entry);
}

test "a projector beside the launched link, or beside the file a pack links to, is the boot's, the row's and the reload's" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    for ([_]enum { launched_link, linked_file }{ .launched_link, .linked_file }) |layout| {
        errdefer std.debug.print("{t}\n", .{layout});
        var gguf = try SplashGguf.init(a, .nano, 1_048_576);
        defer gguf.deinit(a);
        const folder = std.fs.path.dirname(gguf.path).?;
        const root = folder[0 .. folder.len - SplashGguf.pack.len - 1];
        var drafts = try OwnDrafts.init(a, folder);
        defer drafts.deinit(a);
        // The projector's folder is neither the pack nor the one above it.
        try gguf.tmp.dir.createDirPath(io, "far/away");
        const launched = switch (layout) {
            .launched_link => path: {
                try gguf.tmp.dir.symLink(io, "../../" ++ SplashGguf.pack ++ "/m.gguf", "far/away/launch.gguf", .{});
                break :path try std.fs.path.join(a, &.{ root, "far/away/launch.gguf" });
            },
            .linked_file => path: {
                try gguf.tmp.dir.rename(SplashGguf.pack ++ "/m.gguf", gguf.tmp.dir, "far/away/blob.gguf", io);
                try gguf.tmp.dir.symLink(io, "../../../far/away/blob.gguf", SplashGguf.pack ++ "/m.gguf", .{});
                break :path try a.dupe(u8, folder);
            },
        };
        defer a.free(launched);
        const models_root = try std.fs.path.join(a, &.{ root, "models" });
        defer a.free(models_root);
        const found = try @import("../../../host/registry/discovery.zig").discoverModelsMany(io, a, &.{models_root});
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, found, 1, 0, null);
        defer reg.deinit();
        const file = try @import("../../../sdk/quant/gguf/files.zig").resolveGgufFile(io, a, launched);
        defer a.free(file);
        const entry = try reg.entryForFile("m", launched, file, 4);
        try testing.expectEqualStrings("org/pack", entry.id);
        var sch = testScheduler(a, reg);
        // Only the far projector changes between one listing and the next.
        for ([_]bool{ false, true, false, true }, 0..) |tower, i| {
            if (tower) {
                var f = try SplashGguf.nemochonk.testTower(a, "Nano");
                defer f.deinit();
                try SplashGguf.gguf_file.write(io, a, gguf.tmp.dir, "far/away/mmproj-n.gguf", &f);
            } else if (i > 0) try gguf.tmp.dir.deleteFile(io, "far/away/mmproj-n.gguf");
            const row: RowSays = .{ .engine = .splash, .images = tower };
            try expectRow(a, reg, entry, row);
            // The boot's load by the launched name, then one on request.
            for ([_]?[]const u8{ file, null }) |by| {
                try testing.expectEqual(Kind.splash, try loadEntry(a, &sch, entry, by, &splash, &llama));
                try testing.expectEqual(tower, FakeOpen.mmproj);
                try expectRow(a, reg, entry, row);
                evictEntry(reg, entry);
                try expectRow(a, reg, entry, row);
            }
        }
    }
}

test "a GGUF's own draft is one for the boot, the row, its engines and the reload: the launched name's, the pack's, the file's" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const saved = settings.*;
    defer settings.* = saved;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    var gguf = try SplashGguf.init(a, .nano, 1_048_576);
    defer gguf.deinit(a);
    const dir = gguf.tmp.dir;
    const folder = std.fs.path.dirname(gguf.path).?;
    const root = folder[0 .. folder.len - SplashGguf.pack.len - 1];
    var drafts = try OwnDrafts.init(a, folder);
    defer drafts.deinit(a);
    // `launch/m.gguf` leads to the pack's file, itself a link to a file named by its hash, as in a Hub cache.
    try dir.createDirPath(io, "blobs");
    try dir.createDirPath(io, "launch");
    try dir.rename(SplashGguf.pack ++ "/m.gguf", dir, "blobs/abc123", io);
    try dir.symLink(io, "../../../blobs/abc123", SplashGguf.pack ++ "/m.gguf", .{});
    try dir.symLink(io, "../" ++ SplashGguf.pack ++ "/m.gguf", "launch/m.gguf", .{});
    try dir.rename(SplashGguf.pack ++ "/drafter", dir, "other", io);
    const launched = try std.fs.path.join(a, &.{ root, "launch/m.gguf" });
    defer a.free(launched);
    const models_root = try std.fs.path.join(a, &.{ root, "models" });
    defer a.free(models_root);
    const found = try @import("../../../host/registry/discovery.zig").discoverModelsMany(io, a, &.{models_root});
    const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, found, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.entryForFile("m", launched, launched, 4);
    try testing.expectEqualStrings(folder, entry.path);
    var sch = testScheduler(a, reg);
    const homes = [_][]const u8{ "launch", SplashGguf.pack, "blobs" };
    const Case = struct { at: []const usize, want: ?[]const u8, setting: ?[]const u8 = null };
    for ([_]Case{
        .{ .at = &.{}, .want = null },
        .{ .at = &.{0}, .want = "launch/drafter" },
        .{ .at = &.{1}, .want = SplashGguf.pack ++ "/drafter" },
        .{ .at = &.{2}, .want = "blobs/drafter" },
        .{ .at = &.{ 1, 2 }, .want = SplashGguf.pack ++ "/drafter" },
        .{ .at = &.{ 0, 1 }, .want = "launch/drafter" },
        .{ .at = &.{ 0, 1 }, .want = "other", .setting = "other" },
        .{ .at = &.{ 0, 1 }, .want = null, .setting = "off" },
        .{ .at = &.{ 0, 1, 2 }, .want = "launch/drafter" },
        .{ .at = &.{}, .want = null },
        // The real file's alone goes and comes back.
        .{ .at = &.{2}, .want = "blobs/drafter" },
        .{ .at = &.{}, .want = null },
        .{ .at = &.{2}, .want = "blobs/drafter" },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        for (homes, 0..) |home, n| {
            const at = try std.fs.path.join(a, &.{ home, "drafter" });
            defer a.free(at);
            try dir.deleteTree(io, at);
            if (std.mem.indexOfScalar(usize, c.at, n) == null) continue;
            try dir.createDirPath(io, at);
            for ([_][]const u8{ "config.json", "model.safetensors" }) |name| {
                const file = try std.fs.path.join(a, &.{ at, name });
                defer a.free(file);
                try dir.writeFile(io, .{ .sub_path = file, .data = "{}" });
            }
        }
        const chosen = if (c.setting) |s| (if (std.mem.eql(u8, s, "off")) try a.dupe(u8, s) else try std.fs.path.join(a, &.{ root, s })) else null;
        defer if (chosen) |s| a.free(s);
        const json = if (chosen) |s| try std.fmt.allocPrint(a, "{{\"{s}\": {{\"drafter\": \"{s}\"}}}}", .{ launched, s }) else try a.dupe(u8, "{}");
        defer a.free(json);
        settings.* = try model_settings.parse(a, json);
        defer settings.deinit();
        const want = if (c.want) |w| try std.fs.path.join(a, &.{ root, w }) else try a.dupe(u8, "");
        defer a.free(want);
        const kind: Kind = if (c.want != null) .splash else .llama;
        const row: RowSays = .{ .engine = if (c.want != null) .splash else .gguf, .pinnable = c.want != null, .images = false };
        try expectRow(a, reg, entry, row);
        // The boot's load by the launched name, then one on request.
        for ([_]?[]const u8{ launched, null }) |by| {
            FakeOpen.draft = "";
            try testing.expectEqual(kind, try loadEntry(a, &sch, entry, by, &splash, &llama));
            try testing.expectEqualStrings(want, FakeOpen.draft);
            try testing.expectEqualStrings(want, entry.drafter_path);
            evictEntry(reg, entry);
            try expectRow(a, reg, entry, row);
        }
    }
}

test "a draft or a projector beside a pack's real file changes its row, whatever the pack and the file are named" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    // The second name is DeepSeek's published head's, which only the tensors tell from a model.
    for ([_][]const u8{ "m.gguf", "DeepSeek-V4-N-MTP-Q4.gguf" }) |name| {
        errdefer std.debug.print("{s}\n", .{name});
        var gguf = try SplashGguf.init(a, .nano, 1_048_576);
        defer gguf.deinit(a);
        const dir = gguf.tmp.dir;
        const folder = std.fs.path.dirname(gguf.path).?;
        const root = folder[0 .. folder.len - SplashGguf.pack.len - 1];
        var drafts = try OwnDrafts.init(a, folder);
        defer drafts.deinit(a);
        try dir.createDirPath(io, "hub/blobs");
        try dir.rename(SplashGguf.pack ++ "/m.gguf", dir, "hub/blobs/abc123", io);
        try dir.rename(SplashGguf.pack ++ "/drafter", dir, "aside", io);
        const link = try std.fs.path.join(a, &.{ SplashGguf.pack, name });
        defer a.free(link);
        try dir.symLink(io, "../../../hub/blobs/abc123", link, .{});
        const models_root = try std.fs.path.join(a, &.{ root, "models" });
        defer a.free(models_root);
        const found = try @import("../../../host/registry/discovery.zig").discoverModelsMany(io, a, &.{models_root});
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, found, 1, 0, null);
        defer reg.deinit();
        const file = try std.fs.path.join(a, &.{ folder, name });
        defer a.free(file);
        const entry = try reg.entryForFile("m", folder, file, 4);
        try testing.expectEqualStrings("org/pack", entry.id);
        const want = try std.fs.path.join(a, &.{ root, "hub/blobs/drafter" });
        defer a.free(want);
        var sch = testScheduler(a, reg);
        var had: struct { draft: bool = false, tower: bool = false } = .{};
        for ([_]@TypeOf(had){ .{}, .{ .draft = true }, .{}, .{ .draft = true }, .{ .draft = true, .tower = true }, .{ .draft = true }, .{ .draft = true, .tower = true } }, 0..) |c, i| {
            errdefer std.debug.print("step {d}\n", .{i});
            if (c.draft and !had.draft) try dir.rename("aside", dir, "hub/blobs/drafter", io);
            if (had.draft and !c.draft) try dir.rename("hub/blobs/drafter", dir, "aside", io);
            if (c.tower and !had.tower) {
                var f = try SplashGguf.nemochonk.testTower(a, "Nano");
                defer f.deinit();
                try SplashGguf.gguf_file.write(io, a, dir, "hub/blobs/mmproj-n.gguf", &f);
            }
            if (had.tower and !c.tower) try dir.deleteFile(io, "hub/blobs/mmproj-n.gguf");
            had = c;
            const row: RowSays = .{ .engine = if (c.draft) .splash else .gguf, .pinnable = c.draft, .images = c.tower };
            try expectRow(a, reg, entry, row);
            FakeOpen.draft = "";
            try testing.expectEqual(@as(Kind, if (c.draft) .splash else .llama), try loadEntry(a, &sch, entry, null, &splash, &llama));
            try testing.expectEqualStrings(if (c.draft) want else "", FakeOpen.draft);
            evictEntry(reg, entry);
            try expectRow(a, reg, entry, row);
        }
    }
}

test "a GGUF's row and its Splash assembly hold the same projector: one that is whole and known to be its only one" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    const Tower = struct { file: []const u8, name: ?[]const u8 = "Nano", link: ?[]const u8 = null, split: bool = false };
    for ([_]struct { towers: []const Tower, want: []const u8 }{
        .{ .towers = &.{.{ .file = "mmproj-a.gguf", .name = null }}, .want = "mmproj-a.gguf" },
        .{ .towers = &.{ .{ .file = "mmproj-a.gguf", .name = null }, .{ .file = "mmproj-b.gguf", .name = null } }, .want = "" },
        .{ .towers = &.{ .{ .file = "mmproj-a.gguf", .name = "" }, .{ .file = "mmproj-b.gguf", .name = "" } }, .want = "" },
        .{ .towers = &.{ .{ .file = "mmproj-a.gguf" }, .{ .file = "mmproj-b.gguf", .name = "Other" } }, .want = "" },
        .{ .towers = &.{ .{ .file = "mmproj-a.gguf" }, .{ .file = "mmproj-b.gguf" } }, .want = "mmproj-a.gguf" },
        .{ .towers = &.{ .{ .file = "mmproj-b.gguf", .name = null }, .{ .file = "mmproj-a.gguf", .link = "mmproj-b.gguf" } }, .want = "mmproj-b.gguf" },
        .{ .towers = &.{.{ .file = "mmproj-a", .split = true }}, .want = "" },
        .{ .towers = &.{ .{ .file = "mmproj-a", .split = true }, .{ .file = "mmproj-b.gguf", .link = "mmproj-a-00001-of-00002.gguf" } }, .want = "" },
        // The folder above is searched when this one holds none, not when it holds two.
        .{ .towers = &.{.{ .file = "../mmproj-up.gguf" }}, .want = "mmproj-up.gguf" },
        .{ .towers = &.{ .{ .file = "../mmproj-up.gguf" }, .{ .file = "mmproj-a.gguf", .name = null }, .{ .file = "mmproj-b.gguf", .name = null } }, .want = "" },
        .{ .towers = &.{ .{ .file = "../mmproj-up.gguf" }, .{ .file = "mmproj-a", .split = true } }, .want = "mmproj-up.gguf" },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var gguf = try SplashGguf.init(a, .nano, 1_048_576);
        defer gguf.deinit(a);
        var drafts = try OwnDrafts.init(a, std.fs.path.dirname(gguf.path).?);
        defer drafts.deinit(a);
        var pack = try gguf.tmp.dir.openDir(io, SplashGguf.pack, .{});
        defer pack.close(io);
        for (c.towers) |t| {
            if (t.link) |to| {
                try pack.symLink(io, to, t.file, .{});
                continue;
            }
            var f = try SplashGguf.nemochonk.testTower(a, t.name orelse "");
            defer f.deinit();
            if (t.name == null) _ = f.kv.remove("general.name");
            if (t.split) try SplashGguf.gguf_file.writeSplit(io, a, pack, t.file, &f) else try SplashGguf.gguf_file.write(io, a, pack, t.file, &f);
        }
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        var sch = testScheduler(a, reg);
        const row: RowSays = .{ .engine = .splash, .images = c.want.len > 0 };
        try expectRow(a, reg, entry, row);
        try testing.expectEqual(Kind.splash, try loadEntry(a, &sch, entry, null, &splash, &llama));
        try testing.expectEqualStrings(c.want, FakeOpen.linked);
        try expectRow(a, reg, entry, row);
        evictEntry(reg, entry);
        try expectRow(a, reg, entry, row);
    }
}

test "an evicted GGUF's row shows the context of the engine it names, once its draft goes and once it is back" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const models = @import("../../../host/api/models.zig");
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    const launch_ctx = &@import("../../../host/http/server.zig").serverState().server_config.max_context_size;
    const saved = .{ launch_ctx.*, settings.* };
    defer launch_ctx.*, settings.* = saved;
    for ([_]Gguf{ .muse, .nano }) |family| for ([_]struct { launch: u32, on_splash: i64, on_llama: i64 }{
        .{ .launch = 0, .on_splash = 1_048_576, .on_llama = 8192 },
        .{ .launch = 4096, .on_splash = 4096, .on_llama = 4096 },
    }) |c| {
        launch_ctx.* = c.launch;
        var gguf = try SplashGguf.init(a, family, 1_048_576);
        defer gguf.deinit(a);
        var drafts = try OwnDrafts.init(a, std.fs.path.dirname(gguf.path).?);
        defer drafts.deinit(a);
        const file = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"alias\": \"chat\", \"kv_quant\": \"8\"}}}}", .{gguf.path});
        defer a.free(file);
        settings.* = try model_settings.parse(a, file);
        defer settings.deinit();
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        var sch = testScheduler(a, reg);
        for ([_]Kind{ .splash, .llama, .splash, .llama }, 0..) |kind, i| {
            if (kind == .llama) try gguf.tmp.dir.rename(SplashGguf.pack ++ "/drafter", gguf.tmp.dir, "aside", io) else if (i > 0) try gguf.tmp.dir.rename("aside", gguf.tmp.dir, SplashGguf.pack ++ "/drafter", io);
            // As the last engine left the row, then loaded, then evicted.
            for (0..3) |step| {
                if (step == 1) try testing.expectEqual(kind, try loadEntry(a, &sch, entry, null, &splash, &llama));
                if (step == 2) evictEntry(reg, entry);
                try models.refreshStubs(a, io, reg);
                const row = try models.renderModelEntry(a, io, entry, null);
                defer a.free(row);
                errdefer std.debug.print("step {d}: {s}\n", .{ step, row });
                const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
                defer parsed.deinit();
                const root = parsed.value.object;
                const want = if (kind == .splash) c.on_splash else c.on_llama;
                try testing.expectEqual(want, root.get("context_length").?.integer);
                try testing.expectEqual(want, root.get("agent_budget").?.object.get("context").?.integer);
            }
            try testing.expectEqual(@import("../../../host/registry/served_stub.zig").peek(io, gguf.path).?.key, entry.served.key);
        }
    };
}

/// The engines a row lists.
fn rowEngines(a: std.mem.Allocator, reg: *@import("../../../host/registry/registry.zig").ModelRegistry, entry: anytype) !@import("../../../host/api/model_row_facts.zig").Engines {
    const models = @import("../../../host/api/models.zig");
    const row_facts = @import("../../../host/api/model_row_facts.zig");
    try models.refreshStubs(a, std.testing.io, reg);
    const row = try models.renderModelEntry(a, std.testing.io, entry, null);
    defer a.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
    defer parsed.deinit();
    var set = row_facts.Engines.empty;
    for (parsed.value.object.get("engines").?.array.items) |e| set.insert(std.meta.stringToEnum(row_facts.Engine, e.string).?);
    return set;
}

test "a row's engines follow the file at its path: gone, corrupt, back, another model; a loaded one keeps its own" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    FakeOpen.fails = false;
    const claims = &@import("../../../sdk/quant/gguf/claim.zig").claimState().enabled;
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const saved = .{ claims.*, settings.* };
    defer claims.*, settings.* = saved;
    claims.* = true;
    settings.* = try model_settings.parse(a, "{}");
    defer settings.deinit();
    const m = SplashGguf.pack ++ "/m.gguf";
    for ([_][]const u8{ "gguf", "" }) |arch_hint| {
        errdefer std.debug.print("arch hint '{s}'\n", .{arch_hint});
        var gguf = try SplashGguf.init(a, .muse, 1_048_576);
        defer gguf.deinit(a);
        var drafts = try OwnDrafts.init(a, std.fs.path.dirname(gguf.path).?);
        defer drafts.deinit(a);
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, arch_hint);
        // Nothing has read the file yet, and a render under the lock does not.
        const early = try @import("../../../host/api/models.zig").renderModelEntry(a, io, entry, null);
        defer a.free(early);
        try testing.expect(std.mem.indexOf(u8, early, "\"engines\":[]") != null);
        const whole = try rowEngines(a, reg, entry);
        try testing.expect(whole.contains(.splash) and whole.contains(.mlx));

        try gguf.tmp.dir.rename(m, gguf.tmp.dir, "aside.gguf", io);
        try testing.expectEqual(0, (try rowEngines(a, reg, entry)).count());
        try gguf.tmp.dir.writeFile(io, .{ .sub_path = m, .data = "GGUF, but no more" });
        try testing.expectEqual(0, (try rowEngines(a, reg, entry)).count());
        try gguf.tmp.dir.rename("aside.gguf", gguf.tmp.dir, m, io);
        try testing.expect((try rowEngines(a, reg, entry)).eql(whole));
        // A Nano in its place, which no MLX plugin reads.
        try gguf.tmp.dir.rename(m, gguf.tmp.dir, "muse.gguf", io);
        var nano = try SplashGguf.nemochonk.testFile(a, 1_048_576);
        defer nano.deinit();
        try SplashGguf.gguf_file.write(io, a, gguf.tmp.dir, m, &nano);
        const other = try rowEngines(a, reg, entry);
        try testing.expect(other.contains(.splash) and !other.contains(.mlx));

        // Loaded, then its file goes: the row names the engine it runs on, until the eviction.
        var sch = testScheduler(a, reg);
        try testing.expectEqual(Kind.splash, try loadEntry(a, &sch, entry, null, &splash, &llama));
        try gguf.tmp.dir.deleteFile(io, m);
        try testing.expect((try rowEngines(a, reg, entry)).eql(.initOne(.splash)));
        evictEntry(reg, entry);
        try testing.expectEqual(0, (try rowEngines(a, reg, entry)).count());
    }
}

test "a GGUF registered without its type, by its file or its folder, shows a typed one's row, and nothing once the file is gone" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const models = @import("../../../host/api/models.zig");
    const m = SplashGguf.pack ++ "/m.gguf";
    for ([_][]const u8{ "gguf", "" }) |arch_hint| for ([_]bool{ true, false }) |by_file| {
        errdefer std.debug.print("arch hint '{s}', by its file {}\n", .{ arch_hint, by_file });
        var gguf = try SplashGguf.init(a, .nano, 1_048_576);
        defer gguf.deinit(a);
        try gguf.addTower(a);
        const folder = std.fs.path.dirname(gguf.path).?;
        var drafts = try OwnDrafts.init(a, folder);
        defer drafts.deinit(a);
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", if (by_file) gguf.path else folder, 0, arch_hint);
        for ([_]bool{ true, false, true }) |there| {
            if (!there) try gguf.tmp.dir.rename(m, gguf.tmp.dir, "aside", io);
            defer if (!there) gguf.tmp.dir.rename("aside", gguf.tmp.dir, m, io) catch {};
            try expectRow(a, reg, entry, .{ .engine = if (there) .splash else .gguf, .pinnable = there, .images = there });
            const row = try models.renderModelEntry(a, io, entry, null);
            defer a.free(row);
            errdefer std.debug.print("{s}\n", .{row});
            const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
            defer parsed.deinit();
            const says = parsed.value.object;
            try testing.expectEqualStrings("gguf", says.get("meta").?.object.get("architecture").?.string);
            try testing.expectEqual(there, says.get("engines").?.array.items.len > 0);
            const context: ?i64 = if (says.get("context_length")) |n| (if (n == .integer) n.integer else null) else null;
            try testing.expectEqual(if (there) @as(?i64, 1_048_576) else null, context);
        }
    };
}

test "a GGUF's engine pin moves its row on a registry already listed, and back" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const http = @import("../../../host/http/server.zig");
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const claims = &@import("../../../sdk/quant/gguf/claim.zig").claimState().enabled;
    const saved = .{ claims.*, http.launch().splash_ggufs, settings.* };
    defer claims.*, http.launch().splash_ggufs, settings.* = saved;
    for ([_]Gguf{ .muse, .nano }) |family| for ([_]bool{ false, true }) |mlx_gguf| {
        claims.*, http.launch().splash_ggufs = .{ mlx_gguf, !mlx_gguf };
        var gguf = try SplashGguf.init(a, family, 1_048_576);
        defer gguf.deinit(a);
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        const auto = if (!mlx_gguf) "splash" else if (family == .muse) "mlx-gguf" else "gguf";
        for ([_]?[]const u8{ null, "llama", "splash", null, "splash", "llama", null }) |pin| {
            const file = if (pin) |e| try std.fmt.allocPrint(a, "{{\"{s}\": {{\"engine\": \"{s}\"}}}}", .{ gguf.path, e }) else try a.dupe(u8, "{}");
            defer a.free(file);
            settings.* = try model_settings.parse(a, file);
            defer settings.deinit();
            try testing.expect((try rowEngines(a, reg, entry)).contains(.splash));
            const row = try @import("../../../host/api/models.zig").renderModelEntry(a, io, entry, null);
            defer a.free(row);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
            defer parsed.deinit();
            const want = if (pin) |e| (if (std.mem.eql(u8, e, "llama")) "gguf" else e) else auto;
            try testing.expectEqualStrings(want, parsed.value.object.get("meta").?.object.get("engine").?.string);
        }
    };
}

test "a draft of another family, which only Splash's open tells: a pin's load fails by name, an automatic one is llama.cpp's" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    const saved = settings.*;
    defer settings.* = saved;
    defer FakeOpen.draft_width = null;
    FakeOpen.fails = false;
    FakeOpen.draft_width = 3072;
    var gguf = try SplashGguf.init(a, .nano, 1_048_576);
    defer gguf.deinit(a);
    var drafts = try OwnDrafts.init(a, std.fs.path.dirname(gguf.path).?);
    defer drafts.deinit(a);
    for ([_]struct { width: u32, pin: bool, on: ?Kind }{
        .{ .width = 3072, .pin = false, .on = .splash },
        .{ .width = 2048, .pin = false, .on = .llama },
        .{ .width = 2048, .pin = true, .on = null },
        .{ .width = 3072, .pin = true, .on = .splash },
    }) |c| {
        const config = try std.fmt.allocPrint(a, "{{\"architectures\":[\"DFlash2DraftModel\"],\"hidden_size\":{d}}}", .{c.width});
        defer a.free(config);
        try gguf.tmp.dir.writeFile(io, .{ .sub_path = SplashGguf.pack ++ "/drafter/config.json", .data = config });
        const file = if (c.pin) try std.fmt.allocPrint(a, "{{\"{s}\": {{\"engine\": \"splash\"}}}}", .{gguf.path}) else try a.dupe(u8, "{}");
        defer a.free(file);
        settings.* = try model_settings.parse(a, file);
        defer settings.deinit();
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        var sch = testScheduler(a, reg);
        if (c.on) |kind| {
            try testing.expectEqual(kind, try loadEntry(a, &sch, entry, null, &splash, &llama));
            // llama.cpp starts from the stub, not from what Splash's try left.
            try testing.expectEqualStrings(if (kind == .splash) "mistral_large5" else "gguf", entry.config.?.model_type);
        } else {
            try testing.expectError(error.EngineOpenFailed, loadEntry(a, &sch, entry, null, &splash, &llama));
            entry.state = .unloaded;
        }
    }
}

test "a NemoChonk GGUF naming another tokenizer never runs on Splash with it: a pin fails by name, else it is llama.cpp's" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const model_settings = @import("../../../host/registry/model_settings.zig");
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    const saved = settings.*;
    defer settings.* = saved;
    FakeOpen.fails = false;
    var gguf = try SplashGguf.init(a, .nano, 1_048_576);
    defer gguf.deinit(a);
    var f = try SplashGguf.nemochonk.testFile(a, 1_048_576);
    defer f.deinit();
    try f.kv.put(f.arena.allocator(), "tokenizer.ggml.pre", .{ .string = "qwen2" });
    try SplashGguf.gguf_file.write(io, a, gguf.tmp.dir, SplashGguf.pack ++ "/m.gguf", &f);
    for ([_]bool{ false, true }) |pin| {
        const file = if (pin) try std.fmt.allocPrint(a, "{{\"{s}\": {{\"engine\": \"splash\"}}}}", .{gguf.path}) else try a.dupe(u8, "{}");
        defer a.free(file);
        settings.* = try model_settings.parse(a, file);
        defer settings.deinit();
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        var sch = testScheduler(a, reg);
        if (pin) {
            try testing.expectError(error.EngineProbeRefused, loadEntry(a, &sch, entry, null, &splash, &llama));
            entry.state = .unloaded;
            try testing.expect(entry.tokenizer == null);
        } else {
            try testing.expectEqual(Kind.llama, try loadEntry(a, &sch, entry, null, &splash, &llama));
            try testing.expectEqualStrings("gguf", entry.config.?.model_type);
            try testing.expect(entry.tokenizer.?.vocab.count() < 262_144);
        }
    }
}

test "an unloaded GGUF's row follows its draft, beside the file, shared, named by its setting or by a relative `--drafter`: an empty file is none, then complete, then gone" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const models = @import("../../../host/api/models.zig");
    const env_mod = @import("../../../env.zig");
    if (served_mod.table(.llama) == null) return error.SkipZigTest;
    const settings = &@import("../../../host/api/request_model.zig").g_model_aliases.settings;
    const saved = settings.*;
    defer settings.* = saved;
    for ([_]Gguf{ .muse, .nano }) |family| for ([_][]const u8{ SplashGguf.pack ++ "/drafter", switch (family) {
        .muse => "home/.mlx-serve/drafters/meta-models/Muse-Glimmer-1.5-30B-assistant",
        .nano => "home/.mlx-serve/drafters/tlwu/NemoChonk-Nano-95B-A7B-DFlash2",
    }, "named", "launched" }) |at| {
        var gguf = try SplashGguf.init(a, family, 1_048_576);
        defer gguf.deinit(a);
        const dir = gguf.tmp.dir;
        const folder = std.fs.path.dirname(gguf.path).?;
        const home = try std.fmt.allocPrintSentinel(a, "{s}/home", .{folder[0 .. folder.len - SplashGguf.pack.len - 1]}, 0);
        defer a.free(home);
        const at_home = env_mod.override(.HOME, home.ptr);
        defer at_home.restore();
        const hub = env_mod.override(.HF_HUB_CACHE, home.ptr);
        defer hub.restore();
        try dir.deleteTree(io, SplashGguf.pack ++ "/drafter");
        try dir.createDirPath(io, "home");
        try dir.createDirPath(io, at);
        var draft = try dir.openDir(io, at, .{});
        defer draft.close(io);
        try draft.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
        const by_name = std.mem.eql(u8, at, "named");
        const json = if (by_name) try std.fmt.allocPrint(a, "{{\"{s}\": {{\"drafter\": \"{s}/../named\"}}}}", .{ gguf.path, home }) else try a.dupe(u8, "{}");
        defer a.free(json);
        settings.* = try @import("../../../host/registry/model_settings.zig").parse(a, json);
        defer settings.deinit();
        const launch = @import("../../../host/http/server.zig").launch();
        const saved_launch = launch.*;
        defer launch.* = saved_launch;
        const relative = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/launched", .{gguf.tmp.sub_path});
        defer a.free(relative);
        if (std.mem.eql(u8, at, "launched")) {
            launch.primary_model_dir = gguf.path;
            launch.drafter_dir = relative;
        }
        const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("m", gguf.path, 0, "gguf");
        // Written in place: neither the GGUF nor a folder's list of names changes.
        for ([_]?[]const u8{ "", "x", "", "x", null, "x" }, 0..) |weights, i| {
            if (weights) |w| try draft.writeFile(io, .{ .sub_path = "model.safetensors", .data = w }) else try draft.deleteFile(io, "model.safetensors");
            errdefer std.debug.print("{s}, step {d}\n", .{ at, i });
            try models.refreshStubs(a, io, reg);
            const row = try models.renderModelEntry(a, io, entry, null);
            defer a.free(row);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
            defer parsed.deinit();
            const complete = weights != null and weights.?.len > 0;
            try testing.expectEqual(@as(i64, if (complete) 1_048_576 else 8192), parsed.value.object.get("context_length").?.integer);
        }
    };
}

test "openSplash: a model maximum under Splash's own limit bounds the open" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, testing.io, null, 3, 0, null);
    defer reg.deinit();
    var sch = testScheduler(a, reg);
    const splash = FakeOpen.splash();
    FakeOpen.fails = false;
    const spec: Served.Spec = .{ .model_dir = "/m.gguf", .config_json = "{\"model_type\":\"qwen3_5\",\"hidden_size\":5120,\"num_hidden_layers\":64,\"vocab_size\":248320}" };
    const launch_ctx = &@import("../../../host/http/server.zig").serverState().server_config.max_context_size;
    const saved = launch_ctx.*;
    defer launch_ctx.* = saved;
    for ([_][]const u8{ "auto", "flag", "setting" }, [_]u32{ 0, 262_144, 0 }, [_]u32{ 0, 0, 262_144 }) |id, launch, setting| {
        launch_ctx.* = launch;
        FakeOpen.asked = null;
        var config: ModelConfig = .{ .ctx_override = setting };
        const params = .{ .entry = try reg.registerStub(id, "/m.gguf", 0), .config = &config };
        if (setting > 0) {
            try testing.expectError(error.ContextUnservable, openSplash(&sch, params, &splash, spec, 131_072));
            try testing.expectEqual(@as(?u32, null), FakeOpen.asked);
            continue;
        }
        const s = try openSplash(&sch, params, &splash, spec, 131_072);
        defer s.close();
        try testing.expectEqual(@as(?u32, 131_072), FakeOpen.asked);
        try testing.expectEqual(@as(?u32, 131_072), params.entry.served.advertised());
    }
}

test "a GGUF's reported KV is its engine's: Splash's by the model's setting, llama.cpp's own once Splash fails" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const KV = @import("../../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
    const splash = FakeOpen.splash();
    const llama = try FakeOpen.llama();
    var gguf = try SplashGguf.init(a, .muse, 1_048_576);
    defer gguf.deinit(a);
    const llama_kv = &@import("../../../host/http/server.zig").llama_settings.kv_quant;
    const saved = llama_kv.*;
    defer llama_kv.* = saved;
    // The startup load's params and a load on request.
    inline for (.{ scheduler_mod.LoadParams, scheduler_mod.LoadRequest }) |Params| {
        for ([_]struct { fails: bool, llama: @TypeOf(saved) = .off, want: []const u8 }{
            .{ .fails = false, .llama = .q8, .want = "4" },
            .{ .fails = true, .want = "off" },
            .{ .fails = true, .llama = .q8, .want = "q8" },
        }) |c| {
            FakeOpen.fails = c.fails;
            llama_kv.* = c.llama;
            const reg = try @import("../../../host/registry/registry.zig").ModelRegistry.init(a, io, null, 1, 0, null);
            defer reg.deinit();
            var sch = testScheduler(a, reg);
            var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 0);
            var ours = true;
            defer if (ours) cpu_state.freeCpuState(a, &stub);
            var ov: @import("../../../host/registry/model_settings.zig").Override = .{ .kv_quant = .affine(4) };
            @import("../../../host/registry/model_settings_apply.zig").applyModelSettings(stub.config, stub.chat_config, &ov, true);
            const entry = try reg.registerStub("m", gguf.path, 0);
            const route: GgufRoute = .{ .path = gguf.path, .engine = .llama };
            var params: Params = if (Params == scheduler_mod.LoadParams)
                .{ .registry = reg, .entry = entry, .model_dir = gguf.path, .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config, .gguf = route }
            else
                .{ .allocator = a, .entry = entry, .model_dir = gguf.path, .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config, .gguf = route };
            try testing.expectEqual(!c.fails, try splashOpenOn(&sch, &params, &splash));
            try testing.expect(FakeOpen.bf4);
            if (c.fails) try loadGgufOn(&sch, &params, route, .llama, &llama);
            ours = false; // the registry's now
            const row = try @import("../../../host/api/models.zig").renderModelEntry(a, io, entry, null);
            defer a.free(row);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
            defer parsed.deinit();
            try testing.expectEqualStrings(c.want, parsed.value.object.get("meta").?.object.get("kv_quant").?.string);
            try testing.expectEqualStrings(c.want, @import("../../../host/api/props.zig").mlxPropsSettings(entry).kv_quant);
            // The next load asks Splash for it again.
            try testing.expectEqual(@as(?KV, .affine(4)), entry.config.?.kv_quant_override);
        }
    }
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
