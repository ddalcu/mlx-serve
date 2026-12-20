//! /props, batching, settings, ANE stats, status page

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const decode_attn_quant_mod = @import("../../sdk/blocks/attention/decode_attn_quant.zig");
const mtp_acceptance_mod = @import("../../sdk/spec/mtp_acceptance.zig");
const model_mod = @import("../../sdk/config/model.zig");
const scheduler_mod = @import("../gpu_thread/scheduler.zig");
const mlx_engine = @import("../engines/mlx.zig");
const model_registry_mod = @import("../registry/registry.zig");
const cpu_state = @import("../registry/cpu_state.zig");
const engine_abi = @import("../../abi/engine.zig");
const served_mod = @import("../engines/served.zig");
const metrics = @import("../status.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const build_options = @import("build_options");
const testing = std.testing;
const http_server = @import("../http/server.zig");
const plugin_loader = @import("../plugins/loader.zig");
const auth = @import("../http/auth.zig");
const cache_rdma = @import("cache_rdma.zig");

const Conn = @import("../http/conn.zig").Conn;
const KvAttnMode = @import("request_options.zig").KvAttnMode;
const defaultEnableMtp = @import("request_options.zig").defaultEnableMtp;
const dsv4DraftStages = @import("request_options.zig").dsv4DraftStages;
const configuredKvQuantFor = @import("../http/server.zig").configuredKvQuantFor;
const resolvedPrefixCacheMem = @import("admission.zig").resolvedPrefixCacheMem;
const PldDefaults = @import("request_options.zig").PldDefaults;
const getEffectiveContextLength = @import("admission.zig").getEffectiveContextLength;
const computeMaxSafeContext = @import("admission.zig").computeMaxSafeContext;
const sendResponse = @import("../http/respond.zig").sendResponse;
const jsonEscape = @import("format.zig").jsonEscape;
const lora_stack = @import("../../sdk/weights/lora.zig");
const glp_stack = @import("../../sdk/weights/glp.zig");
const generation_settings = @import("generation_settings.zig");
const sampling = @import("sampling.zig");

/// Pure body-builder for `GET /props`. Split out from `handleProps` so it
/// can be unit-tested without standing up a real `LoadedModel`. Caller owns
/// the returned slice.
///
/// Note: the `chat_template` field that upstream llama-server exposes here
/// is intentionally omitted. Our Swift app never read it, and stock chat
/// templates are 10–100 KB of Jinja — that turned every /props poll into
/// wasted bandwidth. Capabilities still come from `/v1/models` per entry;
/// clients that genuinely need the template can still get it from the
/// model's `config.json` / `chat_template.jinja` on disk, or by rendering
/// through `/v1/chat/completions` server-side.
fn renderPropsBody(
    allocator: std.mem.Allocator,
    config: *const model_mod.ModelConfig,
    ctx_str: []const u8,
    active_mem: usize,
    peak_mem: usize,
    available_mem: u64,
    safe_ctx: u32,
    cache_mem: usize,
    /// Registry residency of every ready model, and the KV of the hot prefix cache + live slots.
    weights_mem: u64,
    kv_cache_mem: u64,
    /// Leading-comma JSON fragments spliced before the root close (the ANE
    /// object, the qwen4 n-gram warm object). Concatenated by the handler.
    extra_json: []const u8,
) ![]u8 {
    // `available_bytes` is free SYSTEM RAM, computed with the SAME formula the
    // model-load pre-flight uses (`metrics.getAvailableMemBytes`), so the tray's
    // "Free RAM" line can never drift from the number that gates a load. Distinct
    // axis from `active_bytes` (the MLX GPU-allocator footprint).
    //
    // `cache_bytes` is MLX's reclaimable buffer pool — memory the process HOLDS
    // but is not using. It is a third axis again, and its absence is why #110
    // was invisible: the panel read 19.6 GB of `active_bytes` while the process
    // sat at 81.4 GB, and nothing we served named the other 61.
    return std.fmt.allocPrint(allocator,
        \\{{"default_generation_settings":{{"model":"{s}","n_ctx":{s}}},"total_slots":1,"model_info":{{"vocab_size":{d},"hidden_size":{d},"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"quantization_bits":{d},"quantization_group_size":{d},"max_position_embeddings":{d}}},"memory":{{"active_bytes":{d},"peak_bytes":{d},"available_bytes":{d},"max_safe_context":{d},"cache_bytes":{d},"weights_bytes":{d},"kv_cache_bytes":{d}}}{s}}}
    , .{
        config.model_type,              ctx_str,
        config.vocab_size,              config.hidden_size,
        config.num_hidden_layers,       config.num_attention_heads,
        config.num_key_value_heads,     config.head_dim,
        config.quant_bits,              config.quant_group_size,
        config.max_position_embeddings, active_mem,
        peak_mem,                       available_mem,
        safe_ctx,                       cache_mem,
        weights_mem,                    kv_cache_mem,
        extra_json,
    });
}

/// The model-level half of `Scheduler.batchVerdict`: does this loaded model
/// batch decode at all? Per-slot arms (spec, grammar, logprobs) come later.
pub fn batchVerdictFor(entry: *const LoadedModel) scheduler_mod.BatchVerdict {
    // An engine beside MLX batches its own requests where it says so (llama.cpp's sequences).
    if (entry.engine) |e| return if (e.caps().batches) .ok else .embedded_engine;
    const cfg = entry.config orelse return .arch;
    return if (mlx_engine.api().batches_decode(cfg)) .ok else .arch;
}

/// The /props "batching" object: whether the loaded model rides the batched
/// decode kernel, and why not when it does not.
fn batchingPropsJson(allocator: std.mem.Allocator, why: scheduler_mod.BatchVerdict) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"batching\":{{\"supported\":{s},\"reason\":\"{s}\",\"max_group\":{d}}}", .{
        if (why == .ok) "true" else "false",
        @tagName(why),
        scheduler_mod.MAX_BATCH_GROUP,
    });
}

/// The /props "ngram_warm" object; absent when no table is open. `bytes` is the warm pass's progress
/// over `total`; `resident` is what the page cache holds now.
pub fn ngramWarmPropsJson(allocator: std.mem.Allocator, bytes: u64, total: u64, resident: u64) ![]u8 {
    if (total == 0) return allocator.dupe(u8, "");
    return std.fmt.allocPrint(allocator, ",\"ngram_warm\":{{\"bytes\":{d},\"total\":{d},\"resident\":{d}}}", .{ bytes, total, resident });
}

/// The /props "cache_transfer" object: advertises whether HTTP and RDMA KV-cache transfer are enabled.
pub fn cacheTransferPropsJson(allocator: std.mem.Allocator, enabled: bool, rdma: bool) ![]u8 {
    return std.fmt.allocPrint(allocator, ",\"cache_transfer\":{{\"enabled\":{},\"http\":{},\"rdma\":{}}}", .{ enabled, enabled, enabled and rdma });
}

/// Launch-level sampling defaults (`--temp`, `--top-p`, `--top-k`, `--max-tokens`); null = flag unset.
pub const SamplingDefaults = struct {
    temperature: ?f32 = null,
    thinking_temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    max_tokens: u32 = 0,
};

/// Effective serving settings, resolved the way a request that sends no overrides sees them.
const PropsSettings = struct {
    engine: []const u8,
    kv_quant: []const u8,
    kv_attn_mode: KvAttnMode,
    decode_attn_quant: bool,
    prefill_chunk: usize,
    mtp_loaded: bool,
    mtp_default_on: bool,
    mtp_acceptance: mtp_acceptance_mod.Mode,
    mtp_greedy_tail: bool = false,
    /// 0 = auto.
    mtp_depth: u32,
    mtp_adaptive: bool,
    /// 0 = no ceiling.
    max_mtp_ctx: u32,
    drafter: []const u8,
    pld: PldDefaults,
    max_concurrent: u32,
    prefix_cache_mem_bytes: u64,
    prefix_cache_disk_bytes: u64,
    prefix_cache_ram_enabled: bool = true,
    /// `--prefill-decode-share`: decode's target wall-time fraction during another slot's prefill.
    prefill_decode_share: f32 = 0,
    /// `--ctx-size` (0 = unlimited / auto).
    ctx_size: u32 = 0,
    /// `--timeout` in seconds (0 = no timeout).
    request_timeout_sec: u32 = 300,
    sampling_defaults: SamplingDefaults = .{},
};

const PropsEngine = @import("../engines/served.zig").Kind;

/// llama.cpp and the other engines beside MLX bypass generate.zig: MLX decode levers, PLD and the MLX drafters never run there.
fn embeddedEngineSettings(st: PropsSettings, engine: PropsEngine, engine_mtp: bool) PropsSettings {
    if (engine == .mlx) return st;
    var out = st;
    out.engine = @tagName(engine);
    out.decode_attn_quant = false;
    out.prefill_chunk = 0;
    out.mtp_loaded = engine_mtp;
    out.mtp_default_on = engine_mtp;
    out.mtp_adaptive = false;
    out.drafter = "none";
    out.pld = PldDefaults.off;
    out.prefill_decode_share = 0;
    return out;
}

fn propsSettingsFor(io: std.Io, lm: *LoadedModel) PropsSettings {
    const engine: PropsEngine = if (lm.engine) |e| e.kind else .mlx;
    // The Neural Engine drafts with a DFlash drafter, not an MTP head.
    const engine_mtp = if (lm.engine) |e| e.kind != .ane and e.caps().drafts else false;
    const gen = sampling.requestProfile(io, lm);
    var out = embeddedEngineSettings(mlxPropsSettingsWithProfile(lm, gen), engine, engine_mtp);
    if (engine == .ane) out.kv_quant = "off";
    return out;
}

fn engineIs(lm: *const LoadedModel, kind: PropsEngine) bool {
    const e = lm.engine orelse return false;
    return e.kind == kind;
}

/// Effective sampling defaults for an omitted request field. The loaded arm calls
/// `sampling.resolveSampling` with an empty request body so the fallback chain cannot drift;
/// the no-model arm has no `ModelConfig`, so it resolves global rules over launch flags only.
pub fn resolveSamplingDefaults(
    gen: generation_settings.Profile,
    config: ?*const model_mod.ModelConfig,
) SamplingDefaults {
    const cfg = http_server.serverState().server_config;
    if (config) |mc| {
        const s = sampling.resolveSampling(gen, .empty, mc);
        return .{
            .temperature = s.temperature,
            .thinking_temperature = s.thinking_temperature,
            .top_p = s.top_p,
            .top_k = s.top_k,
            .max_tokens = gen.resolve(u32, .max_tokens, null, cfg.default_max_tokens),
        };
    }
    return .{
        .temperature = gen.resolveOpt(f32, .temperature, null, cfg.default_temperature),
        .thinking_temperature = gen.resolveOpt(f32, .thinking_temperature, null, cfg.default_thinking_temperature),
        .top_p = gen.resolveOpt(f32, .top_p, null, cfg.default_top_p),
        .top_k = gen.resolveOpt(u32, .top_k, null, cfg.default_top_k),
        .max_tokens = gen.resolve(u32, .max_tokens, null, cfg.default_max_tokens),
    };
}

/// Server-wide settings before any model is loaded (shared base for both `/props` arms).
pub fn noModelPropsSettings(gen: generation_settings.Profile) PropsSettings {
    const launch = http_server.launch();
    const cfg = http_server.serverState().server_config;
    const es = mlx_engine.settings();
    const kv_q: []const u8 = if (launch.configured_kv_quant) |kv|
        (if (kv.isQuant()) (if (kv.bits == 4) "4" else "8") else "off")
    else
        "off";
    return .{
        .engine = "none",
        .kv_quant = kv_q,
        .kv_attn_mode = cfg.kv_attn_mode,
        .decode_attn_quant = false,
        .prefill_chunk = es.prefill_chunk,
        .mtp_loaded = false,
        .mtp_default_on = false,
        .mtp_acceptance = .exact,
        .mtp_greedy_tail = false,
        .mtp_depth = 0,
        .mtp_adaptive = false,
        .max_mtp_ctx = es.max_mtp_ctx,
        .drafter = "none",
        .pld = .{ .enable = cfg.default_enable_pld, .draft_len = cfg.default_pld_draft_len, .key_len = cfg.default_pld_key_len },
        .max_concurrent = http_server.max_concurrent,
        .prefix_cache_mem_bytes = resolvedPrefixCacheMem(),
        .prefix_cache_disk_bytes = launch.prefix_cache_disk_bytes,
        .prefix_cache_ram_enabled = launch.prefix_cache_capacity > 0 and launch.prefix_cache_ram_enabled,
        .prefill_decode_share = es.prefill_decode_share,
        .ctx_size = cfg.max_context_size,
        .request_timeout_sec = cfg.request_timeout_sec,
        .sampling_defaults = resolveSamplingDefaults(gen, null),
    };
}

pub fn mlxPropsSettingsWithProfile(lm: *LoadedModel, gen: generation_settings.Profile) PropsSettings {
    const config = lm.config.?;
    const kv = configuredKvQuantFor(config);
    const mp = mlx_engine.modelProps(lm);
    var out = noModelPropsSettings(gen);
    out.engine = "mlx";
    out.kv_quant = if (engineIs(lm, .llama)) @tagName(http_server.llama_settings.kv_quant) else if (kv.isQuant()) (if (kv.bits == 4) "4" else "8") else "off";
    out.decode_attn_quant = mp.decode_attn_quant;
    out.mtp_loaded = mp.mtp_loaded;
    out.mtp_default_on = defaultEnableMtp(lm.mtp != null, dsv4DraftStages(lm));
    out.mtp_acceptance = mp.mtp_acceptance;
    out.mtp_greedy_tail = mp.mtp_greedy_tail;
    out.mtp_depth = lm.mtp_depth;
    out.mtp_adaptive = true;
    out.drafter = if (lm.dflash != null) "dflash" else if (lm.drafter != null) "assistant" else "none";
    out.sampling_defaults = resolveSamplingDefaults(gen, config);
    return out;
}

pub fn mlxPropsSettings(lm: *LoadedModel) PropsSettings {
    return mlxPropsSettingsWithProfile(lm, .{});
}

fn fmtOptF32(buf: []u8, v: ?f32) ![]const u8 {
    const val = v orelse return "null";
    return std.fmt.bufPrint(buf, "{d:.4}", .{val});
}

fn fmtOptU32(buf: []u8, v: ?u32) ![]const u8 {
    const val = v orelse return "null";
    return std.fmt.bufPrint(buf, "{d}", .{val});
}

/// The /props "settings" object: leading-comma fragment spliced before the props root close.
pub fn settingsPropsJson(allocator: std.mem.Allocator, st: PropsSettings) ![]u8 {
    var param_buf: [32]u8 = undefined;
    const param: []const u8 = switch (st.mtp_acceptance) {
        .exact => "null",
        .typical => |t| try std.fmt.bufPrint(&param_buf, "{d}", .{t.delta}),
        .tokenv3 => |a| try std.fmt.bufPrint(&param_buf, "{d}", .{a}),
    };
    var mtp_buf: [512]u8 = undefined;
    const mtp_json =
        try std.fmt.bufPrint(&mtp_buf, "{{\"loaded\":{},\"default_on\":{},\"acceptance\":\"{s}\",\"acceptance_param\":{s},\"greedy_tail\":{},\"depth\":{d},\"adaptive\":{},\"max_ctx\":{d}}}", .{
            st.mtp_loaded, st.mtp_default_on, mtp_acceptance_mod.name(st.mtp_acceptance), param, st.mtp_greedy_tail, st.mtp_depth, st.mtp_adaptive, st.max_mtp_ctx,
        });
    var t_buf: [32]u8 = undefined;
    var tt_buf: [32]u8 = undefined;
    var tp_buf: [32]u8 = undefined;
    var tk_buf: [32]u8 = undefined;
    var samp_buf: [256]u8 = undefined;
    const samp_json = try std.fmt.bufPrint(&samp_buf, "{{\"temperature\":{s},\"thinking_temperature\":{s},\"top_p\":{s},\"top_k\":{s},\"max_tokens\":{d}}}", .{
        try fmtOptF32(&t_buf, st.sampling_defaults.temperature),
        try fmtOptF32(&tt_buf, st.sampling_defaults.thinking_temperature),
        try fmtOptF32(&tp_buf, st.sampling_defaults.top_p),
        try fmtOptU32(&tk_buf, st.sampling_defaults.top_k),
        st.sampling_defaults.max_tokens,
    });
    return std.fmt.allocPrint(allocator, ",\"settings\":{{\"version\":\"{s}\",\"engine\":\"{s}\",\"kv_quant\":\"{s}\",\"kv_attn_mode\":\"{s}\",\"decode_attn_quant\":{},\"prefill_chunk\":{d},\"mtp\":{s},\"drafter\":\"{s}\",\"pld\":{{\"default_on\":{},\"draft_len\":{d},\"key_len\":{d}}},\"max_concurrent\":{d},\"prefill_decode_share\":{d:.2},\"ctx_size\":{d},\"request_timeout_sec\":{d},\"sampling_defaults\":{s},\"prefix_cache\":{{\"ram_enabled\":{},\"mem_bytes\":{d},\"disk_bytes\":{d}}}}}", .{
        build_options.version,     st.engine,
        st.kv_quant,               @tagName(st.kv_attn_mode),
        st.decode_attn_quant,      st.prefill_chunk,
        mtp_json,                  st.drafter,
        st.pld.enable,             st.pld.draft_len,
        st.pld.key_len,            st.max_concurrent,
        st.prefill_decode_share,   st.ctx_size,
        st.request_timeout_sec,    samp_json,
        st.prefix_cache_ram_enabled, st.prefix_cache_mem_bytes,
        st.prefix_cache_disk_bytes,
    });
}

/// The /props "ane" object (A8): mode, coverage, geometry and the int8
/// bill of the resident ANE prefill engine, so "what is the Neural Engine
/// holding" is answerable without log-grepping. Pure — the handler feeds
/// it the engine's fields; returns a leading-comma fragment spliced before
/// the props root close (empty when there is no engine).
/// One ANE unit's dispatch evidence. Under dual this is the ONLY in-process
/// proof that both dies were addressed — a silently ignored affinity hint
/// looks identical from here, so the counters pair with the out-of-process
/// `macpow --dump | grep ANE0_` check, never replace it.
pub const AneUnitStat = struct { instance: i64, evals: u64, eval_failures: u64 };

pub fn anePropsJson(allocator: std.mem.Allocator, mode_name: []const u8, mlp_layers: usize, gdn_layers: usize, rows: u32, chunk_rows: u32, share: f32, int8_bytes: u64, units: []const AneUnitStat) ![]u8 {
    var evals: u64 = 0;
    var eval_failures: u64 = 0;
    for (units) |u| {
        evals += u.evals;
        eval_failures += u.eval_failures;
    }
    var rows_buf: [512]u8 = undefined;
    var used: usize = 0;
    for (units, 0..) |u, i| {
        const row = try std.fmt.bufPrint(rows_buf[used..], "{s}{{\"instance\":{d},\"evals\":{d},\"eval_failures\":{d}}}", .{ if (i == 0) "" else ",", u.instance, u.evals, u.eval_failures });
        used += row.len;
    }
    return std.fmt.allocPrint(allocator, ",\"ane\":{{\"mode\":\"{s}\",\"units\":{d},\"mlp_layers\":{d},\"gdn_layers\":{d},\"rows\":{d},\"chunk_rows\":{d},\"share\":{d:.2},\"int8_bytes\":{d},\"evals\":{d},\"eval_failures\":{d},\"unit_evals\":[{s}]}}", .{ mode_name, units.len, mlp_layers, gdn_layers, rows, chunk_rows, share, int8_bytes, evals, eval_failures, rows_buf[0..used] });
}

/// The loaded model's LoRA adapters (`--lora` / `--lora-module`), what the plugin published at load:
/// identity only (name, alias, net scale, digest, whether it folded) — never a path. Empty when none.
pub fn loraPropsJson(allocator: std.mem.Allocator, adapters: []const lora_stack.AdapterMeta) ![]u8 {
    if (adapters.len == 0) return allocator.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, ",\"lora\":[");
    for (adapters, 0..) |a, i| {
        if (i > 0) try out.append(allocator, ',');
        const name = try jsonEscape(allocator, a.name);
        defer allocator.free(name);
        try out.print(allocator, "{{\"name\":{s},\"scale\":{d:.4},\"folded\":{},\"digest\":{d}", .{
            name,
            a.scale,
            a.folded,
            a.digest,
        });
        if (a.alias.len > 0) {
            const alias = try jsonEscape(allocator, a.alias);
            defer allocator.free(alias);
            try out.print(allocator, ",\"alias\":{s}", .{alias});
        }
        try out.append(allocator, '}');
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

/// The loaded model's GLP control vector (its launch flag or saved setting): the file's name, the layers it steers and
/// the alpha, never a path. Empty when nothing armed it.
pub fn glpPropsJson(allocator: std.mem.Allocator, armed: ?glp_stack.Armed) ![]u8 {
    const a = armed orelse return allocator.dupe(u8, "");
    const v = a.vector;
    const name = try jsonEscape(allocator, v.name);
    defer allocator.free(name);
    return std.fmt.allocPrint(allocator, ",\"glp\":{{\"name\":{s},\"layers\":{d},\"first_layer\":{d},\"last_layer\":{d},\"alpha\":{d:.4}}}", .{ name, v.layers.len, v.layers[0], v.layers[v.layers.len - 1], a.alpha });
}

pub fn propsSafeContext(lm: *const LoadedModel, config: *const model_mod.ModelConfig, ctx_len: u32) u32 {
    if (lm.servesGguf()) return ctx_len;
    return computeMaxSafeContext(config);
}

pub fn handleProps(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel) !void {
    const config = lm.config.?;
    const ctx_len = getEffectiveContextLength(config);
    const ctx_str = if (ctx_len > 0) blk: {
        break :blk try std.fmt.allocPrint(allocator, "{d}", .{ctx_len});
    } else try std.fmt.allocPrint(allocator, "0", .{});
    defer allocator.free(ctx_str);

    const safe_ctx = propsSafeContext(lm, config, ctx_len);

    // Query memory usage: mlx's allocator counters, or a GGUF engine's own figure.
    var active_mem: usize = 0;
    var peak_mem: usize = 0;
    // MLX's reclaimable buffer pool. Always read from MLX — the embedded
    // engines don't feed it, so it correctly reads ~0 on a llama.cpp session
    // rather than needing a per-engine branch.
    var cache_mem: usize = 0;
    _ = mlx.mlx_get_cache_memory(&cache_mem);
    if (lm.servesGguf()) {
        // A GGUF engine allocates outside MLX's counters: what it says it holds (llama.cpp: the
        // GGUF, its KV unexposed), so the app's memory bar is not 0/0.
        active_mem = @intCast(lm.engine.?.residentBytes());
        peak_mem = active_mem;
    } else {
        _ = mlx.mlx_get_active_memory(&active_mem);
        _ = mlx.mlx_get_peak_memory(&peak_mem);
    }

    // Free system RAM — same calc as the model-load pre-flight, so the app's
    // "Free RAM" line stays in lockstep with what gates a load.
    const available_mem = metrics.getAvailableMemBytes();

    // The engine's own fragments: Neural Engine prefill state, the n-gram table warm, then the cluster.
    const engine_json = mlx_engine.api().model_props_json(lm, allocator) orelse return error.OutOfMemory;
    defer allocator.free(engine_json);
    const batching_json = try batchingPropsJson(allocator, batchVerdictFor(lm));
    defer allocator.free(batching_json);
    const settings_json = try settingsPropsJson(allocator, propsSettingsFor(stream.io, lm));
    defer allocator.free(settings_json);
    const cluster_json = mlx_engine.api().cluster_json(allocator) orelse return error.OutOfMemory;
    defer allocator.free(cluster_json);
    const plugins_json = try plugin_loader.processStatusJson(allocator, auth.peerIsLoopback(stream));
    defer allocator.free(plugins_json);
    const glp_armed = glp_stack.launchFor(lm.path);
    defer if (glp_armed) |armed| glp_stack.releaseVector(armed.vector);
    const glp_json = try glpPropsJson(allocator, glp_armed);
    defer allocator.free(glp_json);
    const ct_enabled = http_server.g_cache_transfer.enabled();
    const cache_transfer_json = try cacheTransferPropsJson(allocator, ct_enabled, ct_enabled and cache_rdma.isAvailable());
    defer allocator.free(cache_transfer_json);
    const extra_json = try std.fmt.allocPrint(allocator, "{s}{s}{s}{s}{s}{s},\"server_version\":\"{s}\",\"plugins\":{s},\"registry_generation\":{d}", .{ engine_json, batching_json, settings_json, cluster_json, cache_transfer_json, glp_json, build_options.version, plugins_json, registryGeneration() });
    defer allocator.free(extra_json);

    const kv_cache_mem: u64 = if (http_server.launch().global_scheduler) |sch|
        sch.resident_hot_cache_bytes.load(.monotonic) + sch.resident_live_kv_bytes.load(.monotonic)
    else
        0;
    const body = try renderPropsBody(allocator, config, ctx_str, active_mem, peak_mem, available_mem, safe_ctx, cache_mem, residentWeightsBytes(stream.io), kv_cache_mem, extra_json);
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

/// `ModelRegistry.generation`: moves with every model added and every load state change (not with
/// provider or LAN rows).
/// Moves whenever `/v1/models` would list something else: the registry or a LAN peer.
fn registryGeneration() u64 {
    const reg: u64 = if (http_server.global_registry) |r| r.generation.load(.monotonic) else 0;
    const lan: u64 = if (http_server.g_lan) |l| l.changes.load(.monotonic) else 0;
    return reg +% lan;
}

/// The registry's residency bill: the weights of every ready model, media ones included.
fn residentWeightsBytes(io: std.Io) u64 {
    const reg = http_server.global_registry orelse return 0;
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    return reg.current_resident_bytes;
}

/// Pure body-builder for no-model `GET /props` so unit tests can pin its schema
/// alongside `renderPropsBody`. Emits the same `settings` object before any load.
fn renderPropsNoModelBody(
    allocator: std.mem.Allocator,
    active_mem: usize,
    peak_mem: usize,
    available_mem: u64,
    weights_mem: u64,
    settings_json: []const u8,
    cluster_json: []const u8,
    cache_transfer_json: []const u8,
    plugins_json: []const u8,
    reg_gen: u64,
) ![]u8 {
    return std.fmt.allocPrint(allocator,
        \\{{"total_slots":1,"memory":{{"active_bytes":{d},"peak_bytes":{d},"available_bytes":{d},"max_safe_context":0,"weights_bytes":{d}}},"batching":{{"supported":false,"reason":"no_model","max_group":{d}}}{s}{s}{s},"server_version":"{s}","plugins":{s},"registry_generation":{d}}}
    , .{ active_mem, peak_mem, available_mem, weights_mem, scheduler_mod.MAX_BATCH_GROUP, settings_json, cluster_json, cache_transfer_json, build_options.version, plugins_json, reg_gen });
}

/// `/props` for a boot with no default chat model (headless serving).
/// Same `memory` and `settings` shapes as `renderPropsBody`, with the
/// model-specific blocks omitted (there is no model config to describe).
pub fn handlePropsNoModel(allocator: std.mem.Allocator, stream: *Conn) !void {
    var active_mem: usize = 0;
    var peak_mem: usize = 0;
    _ = mlx.mlx_get_active_memory(&active_mem);
    _ = mlx.mlx_get_peak_memory(&peak_mem);
    const available_mem = metrics.getAvailableMemBytes();
    const global_gen = sampling.g_generation_settings.generationDefaults(stream.io, null);
    const settings_json = try settingsPropsJson(allocator, noModelPropsSettings(global_gen));
    defer allocator.free(settings_json);
    const cluster_json = mlx_engine.api().cluster_json(allocator) orelse return error.OutOfMemory;
    defer allocator.free(cluster_json);
    const plugins_json = try plugin_loader.processStatusJson(allocator, auth.peerIsLoopback(stream));
    defer allocator.free(plugins_json);
    const ct_enabled = http_server.g_cache_transfer.enabled();
    const cache_transfer_json = try cacheTransferPropsJson(allocator, ct_enabled, ct_enabled and cache_rdma.isAvailable());
    defer allocator.free(cache_transfer_json);
    const body = try renderPropsNoModelBody(
        allocator,
        active_mem,
        peak_mem,
        available_mem,
        residentWeightsBytes(stream.io),
        settings_json,
        cluster_json,
        cache_transfer_json,
        plugins_json,
        registryGeneration(),
    );
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

/// The built-in console at `GET /`: one self-contained page built from
/// `app-web/` (never edited by hand), served byte for byte.
///
/// Takes NO model. Everything model-shaped (the picker, capabilities, memory,
/// version, whether metrics are on) is fetched client-side from `/v1/models`,
/// `/props`, `/api/version` and `/metrics.json`, which is what lets the page
/// render on a server with nothing loaded — the default boot mode — and what
/// makes the picker follow loads/unloads without a refresh.
pub fn handleStatusPage(stream: *Conn) !void {
    try sendResponse(stream, "200 OK", "text/html; charset=utf-8", @embedFile("../../html/index.html"));
}

// ── tests ──

// --- /props payload regression ------------------------------------------------
//
// The `chat_template` field used to be emitted by /props for llama.cpp
// server-compat clients. Our own Swift app never read it, and stock chat
// templates are 10–100 KB of Jinja — that's wasted bandwidth on every poll.
// `renderPropsBody` is the pure body-builder behind `handleProps`; these
// tests pin the schema so a future "let's add it back" can't slip through
// without flipping these assertions intentionally.

test "renderPropsBody omits chat_template" {
    var config = model_mod.ModelConfig{};
    config.vocab_size = 32000;
    config.hidden_size = 4096;
    config.num_hidden_layers = 32;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    config.quant_bits = 4;
    config.quant_group_size = 64;
    config.max_position_embeddings = 8192;
    config.model_type = "gemma4";

    const body = try renderPropsBody(testing.allocator, &config, "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 7777, 8888, "");
    defer testing.allocator.free(body);

    try testing.expect(std.mem.indexOf(u8, body, "\"chat_template\"") == null);
    // No ANE engine => no ane object, and the body is still valid JSON.
    try testing.expect(std.mem.indexOf(u8, body, "\"ane\"") == null);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    parsed.deinit();
}

test "anePropsJson: the /props ane object carries mode, coverage, the int8 bill and eval counts" {
    const one = [_]AneUnitStat{.{ .instance = 0, .evals = 112, .eval_failures = 0 }};
    const frag = try anePropsJson(testing.allocator, "channel", 64, 48, 8192, 8192, 0.45, 9_469_231_104, &one);
    defer testing.allocator.free(frag);
    try testing.expectEqualStrings(",\"ane\":{\"mode\":\"channel\",\"units\":1,\"mlp_layers\":64,\"gdn_layers\":48,\"rows\":8192,\"chunk_rows\":8192,\"share\":0.45,\"int8_bytes\":9469231104,\"evals\":112,\"eval_failures\":0,\"unit_evals\":[{\"instance\":0,\"evals\":112,\"eval_failures\":0}]}", frag);
    // Spliced into a props body it stays valid JSON with the object present.
    var config = model_mod.ModelConfig{};
    config.model_type = "qwen3_5_moe";
    const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const ane = parsed.value.object.get("ane") orelse return error.MissingAne;
    try testing.expectEqualStrings("channel", ane.object.get("mode").?.string);
    try testing.expectEqual(@as(i64, 48), ane.object.get("gdn_layers").?.integer);
    // The M3 Ultra tester could not verify DISPATCH from /props (the
    // engagement lines live only in the log) — evals is the probe a bench
    // harness reads: zero with a green boot = built-but-never-dispatched.
    try testing.expectEqual(@as(i64, 112), ane.object.get("evals").?.integer);
    try testing.expectEqual(@as(i64, 0), ane.object.get("eval_failures").?.integer);

    // Dual: `evals` is the TOTAL, and `unit_evals` names each die. A
    // silently ignored affinity hint is invisible in-process — both units
    // report evals and both land on one ANE — so this row is what a tester
    // cross-checks against `macpow --dump | grep ANE0_`, which must show
    // BOTH counters moving.
    const two = [_]AneUnitStat{
        .{ .instance = 1, .evals = 112, .eval_failures = 0 },
        .{ .instance = 2, .evals = 112, .eval_failures = 3 },
    };
    const dual = try anePropsJson(testing.allocator, "channel", 64, 48, 8192, 8192, 0.45, 9_469_231_104, &two);
    defer testing.allocator.free(dual);
    const dual_body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, dual);
    defer testing.allocator.free(dual_body);
    var dual_parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, dual_body, .{});
    defer dual_parsed.deinit();
    const dane = dual_parsed.value.object.get("ane").?.object;
    try testing.expectEqual(@as(i64, 2), dane.get("units").?.integer);
    try testing.expectEqual(@as(i64, 224), dane.get("evals").?.integer);
    try testing.expectEqual(@as(i64, 3), dane.get("eval_failures").?.integer);
    const rows_json = dane.get("unit_evals").?.array;
    try testing.expectEqual(@as(usize, 2), rows_json.items.len);
    try testing.expectEqual(@as(i64, 1), rows_json.items[0].object.get("instance").?.integer);
    try testing.expectEqual(@as(i64, 2), rows_json.items[1].object.get("instance").?.integer);
    try testing.expectEqual(@as(i64, 112), rows_json.items[1].object.get("evals").?.integer);
}

test "loraPropsJson: the /props lora object names identity, never a path" {
    const frag = try loraPropsJson(testing.allocator, &.{
        .{ .alias = "", .name = "adapter_model.safetensors", .scale = 0.5, .folded = true, .digest = 99 },
        .{ .alias = "pi", .name = "pi.safetensors", .scale = 2.0, .folded = false, .digest = 7 },
    });
    defer testing.allocator.free(frag);
    // Spliced into a props body it stays valid JSON.
    var config = model_mod.ModelConfig{};
    config.model_type = "inkling2_loop";
    const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const lora = parsed.value.object.get("lora") orelse return error.MissingLora;
    try testing.expectEqual(@as(usize, 2), lora.array.items.len);
    const folded = lora.array.items[0].object;
    try testing.expectEqualStrings("adapter_model.safetensors", folded.get("name").?.string);
    try testing.expect(folded.get("folded").?.bool);
    try testing.expect(folded.get("alias") == null); // the fold is the base model, not an alias
    try testing.expectEqualStrings("pi", lora.array.items[1].object.get("alias").?.string);
    // A path is never reported.
    try testing.expect(std.mem.indexOf(u8, body, "/Users") == null);
    // No adapters: no object, and the body stays valid JSON.
    const empty = try loraPropsJson(testing.allocator, &.{});
    defer testing.allocator.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);
}

test "glpPropsJson: the /props glp object names the vector, never its path" {
    const layers = [_]u32{ 1, 2 };
    const directions = [_]f32{ 1, 0, 0, 1 };
    const v: glp_stack.Vector = .{ .width = 2, .layers = &layers, .directions = &directions, .alpha_default = 1, .name = "qwen4 \"refusal\"" };
    const frag = try glpPropsJson(testing.allocator, .{ .vector = &v, .alpha = 4 });
    defer testing.allocator.free(frag);
    var config = model_mod.ModelConfig{};
    config.model_type = "qwen4_exp";
    const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const glp = parsed.value.object.get("glp") orelse return error.MissingGlp;
    try testing.expectEqualStrings("qwen4 \"refusal\"", glp.object.get("name").?.string);
    try testing.expectEqual(@as(i64, 2), glp.object.get("layers").?.integer);
    try testing.expectEqual(@as(i64, 1), glp.object.get("first_layer").?.integer);
    try testing.expectEqual(@as(i64, 2), glp.object.get("last_layer").?.integer);
    try testing.expectEqual(@as(f64, 4), glp.object.get("alpha").?.float);
    // Nothing armed: no object.
    const empty = try glpPropsJson(testing.allocator, null);
    defer testing.allocator.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);
}

test "settingsPropsJson: /props names the effective serving settings a benchmark ran under" {
    const frag = try settingsPropsJson(testing.allocator, .{
        .engine = "mlx",
        .kv_quant = "8",
        .kv_attn_mode = .auto,
        .decode_attn_quant = true,
        .prefill_chunk = 8192,
        .mtp_loaded = true,
        .mtp_default_on = true,
        .mtp_acceptance = .{ .tokenv3 = 0.95 },
        .mtp_depth = 0,
        .mtp_adaptive = true,
        .max_mtp_ctx = 32768,
        .drafter = "none",
        .pld = .{ .enable = false, .draft_len = 5, .key_len = 3 },
        .max_concurrent = 4,
        .prefix_cache_mem_bytes = 2048,
        .prefix_cache_disk_bytes = 0,
    });
    defer testing.allocator.free(frag);
    var config = model_mod.ModelConfig{};
    config.model_type = "qwen3_5";
    const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const st = (parsed.value.object.get("settings") orelse return error.MissingSettings).object;
    try testing.expectEqualStrings(build_options.version, st.get("version").?.string);
    try testing.expectEqualStrings("8", st.get("kv_quant").?.string);
    try testing.expectEqualStrings("auto", st.get("kv_attn_mode").?.string);
    try testing.expect(st.get("decode_attn_quant").?.bool);
    const mtp = st.get("mtp").?.object;
    try testing.expect(mtp.get("default_on").?.bool);
    try testing.expectEqualStrings("tokenv3", mtp.get("acceptance").?.string);
    try testing.expectApproxEqAbs(@as(f64, 0.95), mtp.get("acceptance_param").?.float, 1e-6);
    try testing.expectEqual(@as(i64, 32768), mtp.get("max_ctx").?.integer);
    try testing.expectEqual(@as(i64, 4), st.get("max_concurrent").?.integer);

    const exact = try settingsPropsJson(testing.allocator, .{ .engine = "llama", .kv_quant = "q4", .kv_attn_mode = .dense, .decode_attn_quant = false, .prefill_chunk = 4096, .mtp_loaded = false, .mtp_default_on = false, .mtp_acceptance = .exact, .mtp_depth = 3, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "dflash", .pld = PldDefaults.off, .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 0 });
    defer testing.allocator.free(exact);
    var ep = try std.json.parseFromSlice(std.json.Value, testing.allocator, exact[",\"settings\":".len..], .{});
    defer ep.deinit();
    try testing.expect(ep.value.object.get("mtp").?.object.get("acceptance_param").? == .null);
}

test "settingsPropsJson: /props names the greedy tail" {
    for ([_]bool{ false, true }) |tail| {
        const frag = try settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "8", .kv_attn_mode = .auto, .decode_attn_quant = false, .prefill_chunk = 8192, .mtp_loaded = true, .mtp_default_on = true, .mtp_acceptance = .exact, .mtp_greedy_tail = tail, .mtp_depth = 0, .mtp_adaptive = true, .max_mtp_ctx = 0, .drafter = "none", .pld = PldDefaults.off, .max_concurrent = 1, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 0 });
        defer testing.allocator.free(frag);
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, frag[",\"settings\":".len..], .{});
        defer parsed.deinit();
        const got = parsed.value.object.get("mtp").?.object.get("greedy_tail") orelse return error.MissingGreedyTail;
        try testing.expectEqual(tail, got.bool);
    }
}

test "settingsPropsJson: /props reports the prefill decode share" {
    const frag = try settingsPropsJson(testing.allocator, .{ .engine = "mlx", .kv_quant = "off", .kv_attn_mode = .auto, .decode_attn_quant = false, .prefill_chunk = 8192, .mtp_loaded = false, .mtp_default_on = false, .mtp_acceptance = .exact, .mtp_depth = 0, .mtp_adaptive = false, .max_mtp_ctx = 0, .drafter = "none", .pld = PldDefaults.off, .max_concurrent = 8, .prefix_cache_mem_bytes = 0, .prefix_cache_disk_bytes = 0, .prefill_decode_share = 0.5 });
    defer testing.allocator.free(frag);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, frag[",\"settings\":".len..], .{});
    defer parsed.deinit();
    const v = parsed.value.object.get("prefill_decode_share") orelse return error.MissingShare;
    try testing.expectApproxEqAbs(@as(f64, 0.5), v.float, 1e-6);
}

test "embeddedEngineSettings: an engine-backed model reports only the levers its engine runs" {
    const base: PropsSettings = .{ .engine = "mlx", .kv_quant = "8", .kv_attn_mode = .auto, .decode_attn_quant = true, .prefill_chunk = 8192, .mtp_loaded = false, .mtp_default_on = false, .mtp_acceptance = .exact, .mtp_depth = 0, .mtp_adaptive = true, .max_mtp_ctx = 0, .drafter = "assistant", .pld = .{ .enable = true, .draft_len = 5, .key_len = 3 }, .max_concurrent = 4, .prefix_cache_mem_bytes = 2048, .prefix_cache_disk_bytes = 0, .prefill_decode_share = 0.5 };

    const llama = embeddedEngineSettings(base, .llama, false);
    try testing.expectEqualStrings("llama", llama.engine);
    try testing.expectEqualStrings("8", llama.kv_quant);
    try testing.expect(!llama.decode_attn_quant and !llama.pld.enable and !llama.mtp_default_on);
    try testing.expectEqual(@as(f32, 0), llama.prefill_decode_share);
    const llama_mtp = embeddedEngineSettings(base, .llama, true);
    try testing.expect(llama_mtp.mtp_loaded and llama_mtp.mtp_default_on and !llama_mtp.mtp_adaptive);
    try testing.expectEqualStrings("none", llama_mtp.drafter);
    try testing.expectEqual(@as(usize, 0), llama_mtp.prefill_chunk);

    // The Neural Engine: none of the MLX levers either.
    const ane = embeddedEngineSettings(base, .ane, false);
    try testing.expectEqualStrings("ane", ane.engine);
    try testing.expect(!ane.decode_attn_quant and !ane.pld.enable and !ane.mtp_loaded);
    try testing.expectEqual(@as(usize, 0), ane.prefill_chunk);

    try testing.expect(embeddedEngineSettings(base, .mlx, false).decode_attn_quant);
    try testing.expectEqual(@as(f32, 0.5), embeddedEngineSettings(base, .mlx, false).prefill_decode_share);
}

test "ngramWarmPropsJson: /props names how far the qwen4 ngram warm has got" {
    const none = try ngramWarmPropsJson(testing.allocator, 0, 0, 0);
    defer testing.allocator.free(none);
    try testing.expectEqualStrings("", none);

    const frag = try ngramWarmPropsJson(testing.allocator, 17_179_869_184, 54_975_581_388, 12_884_901_888);
    defer testing.allocator.free(frag);
    try testing.expectEqualStrings(",\"ngram_warm\":{\"bytes\":17179869184,\"total\":54975581388,\"resident\":12884901888}", frag);

    var config = model_mod.ModelConfig{};
    config.model_type = "qwen4_exp";
    const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
    defer testing.allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const w = (parsed.value.object.get("ngram_warm") orelse return error.MissingNgramWarm).object;
    try testing.expectEqual(@as(i64, 17_179_869_184), w.get("bytes").?.integer);
    try testing.expectEqual(@as(i64, 54_975_581_388), w.get("total").?.integer);
    try testing.expectEqual(@as(i64, 12_884_901_888), w.get("resident").?.integer);

    // Both fragments splice at the same slot, so an ANE boot on a qwen4 pack
    // must still parse.
    const one = [_]AneUnitStat{.{ .instance = 0, .evals = 1, .eval_failures = 0 }};
    const ane = try anePropsJson(testing.allocator, "channel", 64, 48, 8192, 8192, 0.45, 1, &one);
    defer testing.allocator.free(ane);
    const both = try std.fmt.allocPrint(testing.allocator, "{s}{s}", .{ ane, frag });
    defer testing.allocator.free(both);
    const body2 = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, both);
    defer testing.allocator.free(body2);
    var parsed2 = try std.json.parseFromSlice(std.json.Value, testing.allocator, body2, .{});
    defer parsed2.deinit();
    try testing.expect(parsed2.value.object.get("ane") != null);
    try testing.expect(parsed2.value.object.get("ngram_warm") != null);
}

test "renderPropsBody keeps fields the Swift app + integration tests rely on" {
    var config = model_mod.ModelConfig{};
    config.model_type = "gemma4";
    config.vocab_size = 32000;
    config.hidden_size = 4096;
    config.num_hidden_layers = 32;
    config.num_attention_heads = 32;
    config.num_key_value_heads = 8;
    config.head_dim = 128;
    config.quant_bits = 4;
    config.quant_group_size = 64;
    config.max_position_embeddings = 8192;

    const body = try renderPropsBody(testing.allocator, &config, "4096", 1234, 5678, 9_000_000_000, 16384, 4321, 7777, 8888, "");
    defer testing.allocator.free(body);

    // Hit every field a known consumer reads.
    try testing.expect(std.mem.indexOf(u8, body, "\"n_ctx\":4096") != null); // integration_test.sh
    try testing.expect(std.mem.indexOf(u8, body, "\"total_slots\":1") != null); // integration_test.sh
    try testing.expect(std.mem.indexOf(u8, body, "\"model_info\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"active_bytes\":1234") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"peak_bytes\":5678") != null); // Swift fetchProps
    try testing.expect(std.mem.indexOf(u8, body, "\"available_bytes\":9000000000") != null); // Swift fetchProps (Free RAM line)
    try testing.expect(std.mem.indexOf(u8, body, "\"max_safe_context\":16384") != null); // Swift fetchProps
    // #110: the panel showed 19.6 GB (active) while the process held 81 GB.
    // The missing 61 GB was MLX's reclaimable buffer pool, which nothing we
    // expose reported — so the bug was invisible from every surface.
    try testing.expect(std.mem.indexOf(u8, body, "\"cache_bytes\":4321") != null); // Swift fetchProps
    // The tray splits active_bytes into loaded weights, the prefix KV cache and the rest.
    try testing.expect(std.mem.indexOf(u8, body, "\"weights_bytes\":7777") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"kv_cache_bytes\":8888") != null);
}

test "cacheTransferPropsJson advertises cache_transfer capability" {
    var config = model_mod.ModelConfig{};
    config.model_type = "deepseek_v41";
    for ([_]bool{ false, true }) |enabled| {
        for ([_]bool{ false, true }) |rdma| {
            const frag = try cacheTransferPropsJson(testing.allocator, enabled, rdma);
            defer testing.allocator.free(frag);
            const body = try renderPropsBody(testing.allocator, &config, "4096", 1, 2, 3, 4, 5, 0, 0, frag);
            defer testing.allocator.free(body);
            var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
            defer parsed.deinit();
            const ct = (parsed.value.object.get("cache_transfer") orelse return error.MissingCacheTransfer).object;
            try testing.expectEqual(enabled, ct.get("enabled").?.bool);
            try testing.expectEqual(enabled, ct.get("http").?.bool);
            try testing.expectEqual(enabled and rdma, ct.get("rdma").?.bool);
        }
    }
}

test "settingsPropsJson emits launch ctx_size, request_timeout_sec, and sampling_defaults" {
    const frag = try settingsPropsJson(testing.allocator, .{
        .engine = "none",
        .kv_quant = "8",
        .kv_attn_mode = .auto,
        .decode_attn_quant = false,
        .prefill_chunk = 8192,
        .mtp_loaded = false,
        .mtp_default_on = false,
        .mtp_acceptance = .exact,
        .mtp_depth = 0,
        .mtp_adaptive = false,
        .max_mtp_ctx = 0,
        .drafter = "none",
        .pld = PldDefaults.off,
        .max_concurrent = 4,
        .prefix_cache_mem_bytes = 1024,
        .prefix_cache_disk_bytes = 0,
        .ctx_size = 32768,
        .request_timeout_sec = 600,
        .sampling_defaults = .{
            .temperature = 0.7,
            .thinking_temperature = null,
            .top_p = 0.9,
            .top_k = 40,
            .max_tokens = 2048,
        },
    });
    defer testing.allocator.free(frag);

    const body = try renderPropsNoModelBody(testing.allocator, 10, 20, 30, 40, frag, "", ",\"cache_transfer\":{\"enabled\":false,\"http\":false,\"rdma\":false}", "[]", 7);
    defer testing.allocator.free(body);

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqualStrings("no_model", root.get("batching").?.object.get("reason").?.string);
    const st = (root.get("settings") orelse return error.MissingSettings).object;
    try testing.expectEqualStrings("none", st.get("engine").?.string);
    try testing.expectEqual(@as(i64, 32768), st.get("ctx_size").?.integer);
    try testing.expectEqual(@as(i64, 600), st.get("request_timeout_sec").?.integer);
    const sd = (st.get("sampling_defaults") orelse return error.MissingSamplingDefaults).object;
    try testing.expectApproxEqAbs(@as(f64, 0.7), sd.get("temperature").?.float, 1e-4);
    try testing.expect(sd.get("thinking_temperature").? == .null);
    try testing.expectApproxEqAbs(@as(f64, 0.9), sd.get("top_p").?.float, 1e-4);
    try testing.expectEqual(@as(i64, 40), sd.get("top_k").?.integer);
    try testing.expectEqual(@as(i64, 2048), sd.get("max_tokens").?.integer);
}

test "resolveSamplingDefaults delegates loaded arm to sampling.resolveSampling" {
    const prev_cfg = http_server.serverState().server_config;
    defer http_server.serverState().server_config = prev_cfg;

    var global = generation_settings.Profile{};
    global.set(.temperature, .{ .number = 0.6 }, false);
    global.set(.max_tokens, .{ .number = 1024 }, false);
    http_server.serverState().server_config = .{
        .default_temperature = 0.8,
        .default_top_p = 0.9,
        .default_max_tokens = 512,
    };

    // No-model arm: global generation-settings rules outrank launch flags; unset fields stay null.
    const no_model = resolveSamplingDefaults(global, null);
    try testing.expectApproxEqAbs(@as(f32, 0.6), no_model.temperature.?, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.9), no_model.top_p.?, 1e-4);
    try testing.expectEqual(@as(?u32, null), no_model.top_k);
    try testing.expectEqual(@as(u32, 1024), no_model.max_tokens);

    // Loaded arm: model generation_config fills fields omitted by rules and launch flags.
    http_server.serverState().server_config = .{};
    var mc = model_mod.ModelConfig{};
    mc.gen_temperature = 0.7;
    mc.gen_top_p = 0.95;
    mc.gen_top_k = 20;
    const loaded_from_cfg = resolveSamplingDefaults(.{}, &mc);
    try testing.expectApproxEqAbs(@as(f32, 0.7), loaded_from_cfg.temperature.?, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.95), loaded_from_cfg.top_p.?, 1e-4);
    try testing.expectEqual(@as(?u32, 20), loaded_from_cfg.top_k);

    // Model generation_defaults overlay replaces global rules field by field, above launch flags.
    http_server.serverState().server_config = .{
        .default_temperature = 0.8,
        .default_top_p = 0.9,
        .default_max_tokens = 512,
    };
    var model_rules = generation_settings.Profile{};
    model_rules.set(.temperature, .{ .number = 0.3 }, false);
    const overlaid = resolveSamplingDefaults(.overlay(global, model_rules), &mc);
    try testing.expectApproxEqAbs(@as(f32, 0.3), overlaid.temperature.?, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.9), overlaid.top_p.?, 1e-4);
    try testing.expectEqual(@as(?u32, 20), overlaid.top_k);
    try testing.expectEqual(@as(u32, 1024), overlaid.max_tokens);
}

test "mlxPropsSettingsWithProfile overrides no-model defaults with loaded model settings" {
    const prev_kv = http_server.launch().configured_kv_quant;
    defer http_server.launch().configured_kv_quant = prev_kv;
    http_server.launch().configured_kv_quant = .{ .scheme = .affine, .bits = 8, .group_size = 64 };

    var mc = model_mod.ModelConfig{};
    mc.gen_temperature = 0.7;
    mc.gen_top_p = 0.85;
    mc.gen_top_k = 30;
    var lm: LoadedModel = undefined;
    lm.config = &mc;
    lm.transformer = null;
    lm.engine = null;
    lm.dflash = null;
    lm.mtp_depth = 4;
    // Non-null opaque handles simulate a loaded MTP head and assistant drafter.
    lm.mtp = @ptrFromInt(8);
    lm.drafter = @ptrFromInt(8);

    const no_model = noModelPropsSettings(.{});
    try testing.expectEqualStrings("none", no_model.engine);
    try testing.expect(!no_model.mtp_adaptive);
    try testing.expectEqualStrings("none", no_model.drafter);

    var profile = generation_settings.Profile{};
    profile.set(.thinking_temperature, .{ .number = 0.5 }, false);
    const loaded = mlxPropsSettingsWithProfile(&lm, profile);
    try testing.expectEqualStrings("mlx", loaded.engine);
    try testing.expectEqualStrings("8", loaded.kv_quant);
    try testing.expect(loaded.mtp_adaptive);
    try testing.expectEqual(@as(u32, 4), loaded.mtp_depth);
    try testing.expect(loaded.mtp_default_on);
    try testing.expectEqualStrings("assistant", loaded.drafter);
    try testing.expectApproxEqAbs(@as(f32, 0.7), loaded.sampling_defaults.temperature.?, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.5), loaded.sampling_defaults.thinking_temperature.?, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.85), loaded.sampling_defaults.top_p.?, 1e-4);
    try testing.expectEqual(@as(?u32, 30), loaded.sampling_defaults.top_k);
}

test "renderPropsBody: embedded GGUF reports real engine geometry, zero for unknown fields, updates across models, and keeps native unchanged" {
    const a = testing.allocator;
    // Bar: /props model_info reflects engine-reported geometry on GGUF stubs without inventing unknown fields, clamping max_safe_context, or altering native MLX configs.
    {
        var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 8192);
        defer cpu_state.freeCpuState(a, &stub);
        served_mod.adoptGeometry(stub.config, .{
            .vocab_size = 202048,
            .hidden_size = 6656,
            .num_hidden_layers = 52,
            .num_attention_heads = 32,
            .num_key_value_heads = 2,
            .head_dim = 128,
        });
        const body = try renderPropsBody(a, stub.config, "8192", 0, 0, 0, 8192, 0, 0, 0, "");
        defer a.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const mi = parsed.value.object.get("model_info").?.object;
        try testing.expectEqual(@as(i64, 202048), mi.get("vocab_size").?.integer);
        try testing.expectEqual(@as(i64, 6656), mi.get("hidden_size").?.integer);
        try testing.expectEqual(@as(i64, 52), mi.get("num_hidden_layers").?.integer);
        try testing.expectEqual(@as(i64, 32), mi.get("num_attention_heads").?.integer);
        try testing.expectEqual(@as(i64, 2), mi.get("num_key_value_heads").?.integer);
        try testing.expectEqual(@as(i64, 128), mi.get("head_dim").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("quantization_bits").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("quantization_group_size").?.integer);
    }

    // Second GGUF from an engine table without `model_geometry` (pre-hook size): unknown fields stay 0 and `propsSafeContext` keeps the opened window (not MLX's 1024 fallback).
    {
        var stub = try cpu_state.buildGgufStubCpuState(a, .llama, 8192);
        defer cpu_state.freeCpuState(a, &stub);
        var old_table: engine_abi.Engine = std.mem.zeroes(engine_abi.Engine);
        old_table.size = @offsetOf(engine_abi.Engine, "model_geometry");
        var dummy_handle: u8 = 0;
        var old_served: served_mod.Served = undefined;
        old_served.kind = .llama;
        old_served.table = &old_table;
        old_served.handle = &dummy_handle;
        old_served.info = .{
            .name = engine_abi.span(u8, "llama.cpp"),
            .version = .{},
            .caps = .{ .owns_tokenizer = true },
            .threading = .own_thread,
            .context_window = 8192,
            .max_concurrent = 1,
            .embedding_dims = 0,
            .eos = .{},
            .startup = .{},
            .vocab_size = 32000,
        };
        old_served.applyGeometry(stub.config);
        var lm = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .config = stub.config, .engine = &old_served, .state = .ready, .refcount = std.atomic.Value(u32).init(0) });
        const safe_ctx = propsSafeContext(&lm, stub.config, 8192);
        try testing.expectEqual(@as(u32, 8192), safe_ctx);
        const body = try renderPropsBody(a, stub.config, "8192", 0, 0, 0, safe_ctx, 0, 0, 0, "");
        defer a.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const mi = parsed.value.object.get("model_info").?.object;
        try testing.expectEqual(@as(i64, 32000), mi.get("vocab_size").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("hidden_size").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("num_hidden_layers").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("num_attention_heads").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("num_key_value_heads").?.integer);
        try testing.expectEqual(@as(i64, 0), mi.get("head_dim").?.integer);
        try testing.expectEqual(@as(i64, 8192), parsed.value.object.get("memory").?.object.get("max_safe_context").?.integer);
    }

    // Native config with zero-reporting outside engine preserves all native dimensions.
    {
        var native = model_mod.ModelConfig{
            .model_type = "qwen3_5",
            .vocab_size = 151936,
            .hidden_size = 4096,
            .num_hidden_layers = 36,
            .num_attention_heads = 32,
            .num_key_value_heads = 8,
            .head_dim = 128,
            .quant_bits = 4,
            .quant_group_size = 64,
        };
        served_mod.adoptGeometry(&native, .{});
        const body = try renderPropsBody(a, &native, "8192", 0, 0, 0, 8192, 0, 0, 0, "");
        defer a.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const mi = parsed.value.object.get("model_info").?.object;
        try testing.expectEqual(@as(i64, 151936), mi.get("vocab_size").?.integer);
        try testing.expectEqual(@as(i64, 4096), mi.get("hidden_size").?.integer);
        try testing.expectEqual(@as(i64, 36), mi.get("num_hidden_layers").?.integer);
        try testing.expectEqual(@as(i64, 32), mi.get("num_attention_heads").?.integer);
        try testing.expectEqual(@as(i64, 8), mi.get("num_key_value_heads").?.integer);
        try testing.expectEqual(@as(i64, 128), mi.get("head_dim").?.integer);
        try testing.expectEqual(@as(i64, 4), mi.get("quantization_bits").?.integer);
        try testing.expectEqual(@as(i64, 64), mi.get("quantization_group_size").?.integer);
    }
}
