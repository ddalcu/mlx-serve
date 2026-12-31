//! modelEngineName, mlxGgufClaims; ReadyCaps, readyCapsJson; loadedSupportsVideo, renderModelEntry, handleModels;
//! renderModelsBody, load progress, rescan, handleLoadModelStrict; unload

const speech_api = @import("speech.zig");
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const chat_mod = @import("../chat/chat.zig");
const model_mod = @import("../../sdk/config/model.zig");
const radio_vision = @import("../../plugins/nemotron_h/radio_vision.zig");
const vision_mod = @import("../../abi/mlx_handles.zig");
const mlx_engine = @import("../engines/mlx.zig");
const log = @import("../../sdk/util/log.zig");
const model_registry_mod = @import("../registry/registry.zig");
const model_discovery = @import("../registry/discovery.zig");
const peekStubMeta = @import("../registry/stub_cache.zig").peek;
const stubMeta = @import("../registry/stub_cache.zig").stubMeta;
const stubServesEmbeddings = @import("../registry/stub_cache.zig").servesEmbeddings;
const served_context = @import("../registry/served_context.zig");
const served_stub = @import("../registry/served_stub.zig");
const model_settings_mod = @import("../registry/model_settings.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/claim.zig");
const gguf_files = @import("../../sdk/quant/gguf/files.zig");
const engine_pick = @import("../../sdk/quant/gguf/engine_pick.zig");
const served = @import("../engines/served.zig");
const EngineKind = served.Kind;
const media_mod = @import("../media_jobs/gen.zig");
const lora_stack = @import("../../sdk/weights/lora.zig");
const metrics = @import("../status.zig");
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const PluginEngine = @import("../media_jobs/plugin/engine.zig").Engine;
const io_util = @import("../../sdk/util/io_util.zig");
const lan_mod = @import("../lan/lan.zig");
const nowSecs = io_util.nowSecs;
const testing = std.testing;
const http_server = @import("../http/server.zig");
const request_model = @import("request_model.zig");
const row_facts = @import("model_row_facts.zig");

const Conn = @import("../http/conn.zig").Conn;
const ALLOW_HEADERS = @import("../http/respond.zig").ALLOW_HEADERS;
const parseModelFromBody = @import("request_model.zig").parseModelFromBody;
const resolveRequestModelId = @import("request_model.zig").resolveRequestModelId;
const embedEffectiveLimit = @import("embeddings.zig").embedEffectiveLimit;
const quantizationJson = @import("ollama_routes.zig").quantizationJson;
const getEffectiveContextLength = @import("admission.zig").getEffectiveContextLength;
const optSamplingRecJson = @import("sampling.zig").optSamplingRecJson;
const batchVerdictFor = @import("props.zig").batchVerdictFor;
const sendResponse = @import("../http/respond.zig").sendResponse;
const sendResponseFramed = @import("../http/respond.zig").sendResponseFramed;
const logHttpResponse = @import("../http/respond.zig").logHttpResponse;
const sendEnsureLoadedError = @import("../http/errors.zig").sendEnsureLoadedError;
const sendErrorResponse = @import("../http/errors.zig").sendErrorResponse;
const jsonEscape = @import("format.zig").jsonEscape;
const effort_mod = @import("../chat/effort.zig");
const resolveThinking = @import("../chat/reasoning/request.zig").resolveThinking;
const generation = @import("generation_settings.zig");
const sampling = @import("sampling.zig");

/// True when a loaded MLX entry (`engine == null`) was opened from a GGUF
/// (`--mlx-gguf`). Most GGUF loaders set `quant_mode == .gguf`, while Qwen4
/// GGUF repacks into affine weights (`quant_mode == .affine`) and is still a
/// GGUF by path / arch hint.
fn isLoadedMlxGguf(engine: ?EngineKind, quant_mode: model_mod.QuantMode, path: []const u8, arch_hint: []const u8, launch_mlx_gguf: bool) bool {
    if (engine != null) return false;
    return launch_mlx_gguf or quant_mode == .gguf or std.mem.endsWith(u8, path, ".gguf") or std.mem.eql(u8, arch_hint, "gguf");
}

/// Which backend serves this entry — surfaced as `meta.engine` in /v1/models
/// so the app's engine-aware Settings UI never has to INFER it from
/// `architecture`. "gguf" = an unloaded GGUF stub llama.cpp would serve; one
/// `--mlx-gguf` or Splash would take names that engine.
fn modelEngineName(engine: ?EngineKind, mlx_gguf_served: bool, path: []const u8, arch_hint: []const u8) []const u8 {
    if (engine) |k| return @tagName(k);
    if (@import("../engines/sushi.zig").serves(path)) return "sushi";
    if (@import("../plugins/loader.zig").engineServes(path)) return "plugin";
    if (mlx_gguf_served) return "mlx-gguf";
    if (std.mem.endsWith(u8, path, ".gguf") or std.mem.eql(u8, arch_hint, "gguf")) return "gguf";
    return "mlx";
}

/// Would src/sdk/quant/gguf claim this unloaded entry? As `refreshStubs` last answered: the header read behind
/// `servablePath` never runs under the registry lock.
fn mlxGgufClaims(entry: *const LoadedModel) bool {
    return entry.mlx_gguf_claim orelse false;
}

fn mlxGgufClaimsPath(io: std.Io, path: []const u8) bool {
    const allocator = std.heap.page_allocator;
    const p = mlx_gguf.servablePath(io, allocator, path) orelse return false;
    allocator.free(p);
    return true;
}

/// Render the JSON metadata fragment for one entry. For `.ready` entries
/// Capability flags for a READY registry entry, kept as plain booleans so the
/// JSON assembly below is hermetically testable without a LoadedModel. Every
/// engine slot on LoadedModel must have a flag here — a missing arm renders a
/// ready model with an empty capabilities list (the live `.mesh`/"3d" hole).
const ReadyCaps = struct {
    has_chat: bool = false,
    has_vision: bool = false,
    has_audio: bool = false,
    /// `/v1/audio/transcriptions` (an audio tower on a text trunk: Qwen3-ASR).
    has_transcription: bool = false,
    /// Qwen3-ForcedAligner, which times those transcripts.
    has_alignment: bool = false,
    /// Nemotron 3 Diarization, which labels their speakers.
    has_diarization: bool = false,
    /// Speech-driven facial and head motion.
    has_motion: bool = false,
    has_reasoning: bool = false,
    /// Off where the serving engine declines a schema (`Caps.grammar`).
    has_grammar: bool = true,
    /// Encoder-only (BERT/EmbeddingGemma) OR a decoder with a pooling contract
    /// (Qwen3-Embedding) — `config.hasEmbeddingCapability()`. Issue #116.
    has_embedding: bool = false,
    has_image_engine: bool = false,
    has_audio_engine: bool = false,
    /// Audio engine's backend is the ACE-Step music generator (advertises
    /// "music" ADDITIVELY beside "audio", the ready-model "3d" precedent).
    has_music_backend: bool = false,
    /// Stable Audio 3 text-to-audio: "sound" beside "audio", the same rule.
    has_sound_backend: bool = false,
    has_video_engine: bool = false,
    has_mesh_engine: bool = false,
    has_decision_engine: bool = false,
    has_speech: bool = false,
    /// It speaks its reply to a request with tools (`SpeechFacts.tools`).
    has_speech_tools: bool = false,
};

/// Chat capability for a READY entry. Template presence is NOT the gate for
/// embedded-engine (llama.cpp) models: a GGUF without a chat_template in its
/// header still serves chat via fallback formatting, and gating on the
/// template made a loaded DSV4-Flash advertise capabilities:[] — LAN clients
/// hid the peer's model as "no chat models" while chatting on it (live
/// ). The unloaded GGUF stub path already advertises the chat set
/// unconditionally; loaded must never advertise less than its stub.
/// An embedding model never chats: a decoder embedder (Qwen3-Embedding) ships a chat template too.
fn readyHasChat(serves_embeddings: bool, chat_template_len: usize, has_embedded_lm: bool) bool {
    if (serves_embeddings) return false;
    return chat_template_len > 0 or has_embedded_lm;
}

/// `capabilities` JSON array for a ready model. Caller deinits.
fn readyCapsJson(allocator: std.mem.Allocator, c: ReadyCaps) !std.ArrayList(u8) {
    var caps = std.ArrayList(u8).empty;
    errdefer caps.deinit(allocator);
    try caps.append(allocator, '[');
    var n_caps: usize = 0;
    const append_cap = struct {
        fn call(a: std.mem.Allocator, b: *std.ArrayList(u8), n: *usize, name: []const u8) !void {
            if (n.* > 0) try b.append(a, ',');
            try b.append(a, '"');
            try b.appendSlice(a, name);
            try b.append(a, '"');
            n.* += 1;
        }
    }.call;
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "chat");
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "tool_use");
    if (c.has_chat) try append_cap(allocator, &caps, &n_caps, "streaming");
    if (c.has_vision) try append_cap(allocator, &caps, &n_caps, "vision");
    if (c.has_audio) try append_cap(allocator, &caps, &n_caps, "audio");
    if (c.has_transcription) try append_cap(allocator, &caps, &n_caps, "transcription");
    if (c.has_speech) try append_cap(allocator, &caps, &n_caps, "speech");
    if (c.has_speech_tools) try append_cap(allocator, &caps, &n_caps, "speech_tools");
    if (c.has_alignment) try append_cap(allocator, &caps, &n_caps, "alignment");
    if (c.has_diarization) try append_cap(allocator, &caps, &n_caps, "diarization");
    if (c.has_motion) try append_cap(allocator, &caps, &n_caps, "motion");
    if (c.has_reasoning) try append_cap(allocator, &caps, &n_caps, "reasoning");
    if (c.has_chat and c.has_grammar) try append_cap(allocator, &caps, &n_caps, "json_schema");
    if (c.has_embedding) try append_cap(allocator, &caps, &n_caps, "embeddings");
    // Native media-generation engines (resident).
    if (c.has_image_engine) try append_cap(allocator, &caps, &n_caps, "image");
    if (c.has_audio_engine and !c.has_audio) try append_cap(allocator, &caps, &n_caps, "audio");
    if (c.has_music_backend) try append_cap(allocator, &caps, &n_caps, "music");
    if (c.has_sound_backend) try append_cap(allocator, &caps, &n_caps, "sound");
    if (c.has_video_engine) try append_cap(allocator, &caps, &n_caps, "video");
    if (c.has_mesh_engine) try append_cap(allocator, &caps, &n_caps, "3d");
    if (c.has_decision_engine) try append_cap(allocator, &caps, &n_caps, "decisions");
    try caps.append(allocator, ']');
    return caps;
}

/// OpenRouter's `supported_parameters` for a chat row, a projection of its `capabilities`; penalties, logit_bias
/// and logprobs are left out. `grammar` / `tool_gate`: the serving engine's, as far as the row knows it.
fn appendSupportedParams(a: std.mem.Allocator, out: *std.ArrayList(u8), has_chat: bool, has_reasoning: bool, grammar: bool, tool_gate: bool) !void {
    if (!has_chat) return;
    try out.appendSlice(a,
        \\,"supported_parameters":["max_tokens","temperature","top_p","top_k","min_p","stop","seed","tools"
    );
    if (tool_gate) try out.appendSlice(a, ",\"tool_choice\"");
    if (grammar) try out.appendSlice(a, ",\"response_format\",\"structured_outputs\"");
    if (has_reasoning) try out.appendSlice(a, ",\"reasoning_effort\"");
    try out.append(a, ']');
}

fn stubReasoningPart(allocator: std.mem.Allocator, io: std.Io, entry: *LoadedModel, levels: effort_mod.ReasoningLevels, arch_default: ?bool) ![]u8 {
    const gen = sampling.requestProfile(io, entry);
    const thinking = resolveThinking(gen, null, null, arch_default orelse false, -1);
    const default: ?generation.Effort = if (arch_default == null and thinking.enable != resolveThinking(gen, null, null, true, -1).enable)
        null
    else if (!thinking.enable)
        .none
    else if (thinking.effort) |e|
        levels.aliases.get(std.meta.stringToEnum(generation.Effort, e.effort.?).?)
    else
        levels.default;
    return levels.jsonPart(allocator, default);
}

pub fn loadedSupportsVideo(entry: *const LoadedModel) bool {
    return mlx_engine.api().supports_video(entry);
}

/// The served context of a row, as `/v1/models` writes it: the number (null until decided), its state and source.
/// `r` null: the off-lock pass has not reached this row yet.
fn writeContext(allocator: std.mem.Allocator, r: ?served_context.ServedContext) !struct { number: []u8, meta: []u8 } {
    const c = r orelse return .{
        .number = try allocator.dupe(u8, "null"),
        .meta = try allocator.dupe(u8, "\"context_state\":\"pending\","),
    };
    const number = if (c.advertised()) |n| try std.fmt.allocPrint(allocator, "{d}", .{n}) else try allocator.dupe(u8, "null");
    errdefer allocator.free(number);
    const why = if (c.why_len > 0) blk: {
        const esc = try jsonEscape(allocator, c.why());
        defer allocator.free(esc);
        break :blk try std.fmt.allocPrint(allocator, "\"context_note\":{s},", .{esc});
    } else try allocator.dupe(u8, "");
    defer allocator.free(why);
    return .{
        .number = number,
        .meta = try std.fmt.allocPrint(allocator, "\"context_state\":\"{s}\",\"context_source\":\"{s}\",\"context_epoch\":{d},{s}", .{ @tagName(c.state), @tagName(c.source), c.epoch, why }),
    };
}

/// pulls full capabilities/dimensions off the resident config/chat_config;
/// for non-ready entries renders a lightweight stub with state +
/// bytes_on_disk only. Returns an allocator-owned string; caller frees.
/// Called from `handleModels` per registry entry. Registry mutex must be
/// held by the caller (entry fields are read directly).
pub fn renderModelEntry(
    allocator: std.mem.Allocator,
    io: std.Io,
    entry: *LoadedModel,
    id_override: ?[]const u8,
) ![]u8 {
    var limit_buf: [40]u8 = undefined;
    const limit_meta = if (request_model.g_model_aliases.requestLimit(io, entry.settingsNames())) |limit|
        try std.fmt.bufPrint(&limit_buf, "\"max_concurrent\":{d},", .{limit.max_concurrent})
    else
        "";
    var quant_buf: [16]u8 = undefined;
    if (entry.state == .ready and entry.config != null and entry.chat_config != null) {
        const config = entry.config.?;
        const chat_config = entry.chat_config.?;
        const ctx_len = getEffectiveContextLength(config);
        const ctx_str = if (ctx_len > 0)
            try std.fmt.allocPrint(allocator, "{d}", .{ctx_len})
        else
            try std.fmt.allocPrint(allocator, "null", .{});
        defer allocator.free(ctx_str);
        // A model the owner decided (every chat load) says how; a media load carries no record.
        const ctx_meta = try writeContext(allocator, if (config.served) |r| r.* else null);
        defer allocator.free(ctx_meta.number);
        defer allocator.free(ctx_meta.meta);
        const ctx_meta_part: []const u8 = if (config.served != null) ctx_meta.meta else "";
        const limits = if (limit_meta.len != 0) try std.mem.concat(allocator, u8, &.{ limit_meta, ctx_meta_part }) else null;
        defer if (limits) |fields| allocator.free(fields);

        const has_chat = readyHasChat(
            config.hasEmbeddingCapability(),
            chat_config.chat_template.len,
            entry.engineBacked(),
        );
        const has_reasoning = has_chat and model_discovery.templateSupportsThinking(chat_config.chat_template);
        const mf = mlx_engine.facts(entry);
        const prefill = if (mf.qwen4_w8a8) |mode| switch (mode) {
            inline else => |m| ",\"qwen4_w8a8\":\"" ++ @tagName(m) ++ "\"",
        } else "";
        const has_vision = mf.images;
        const has_audio = mf.audio;
        const engine_caps = if (entry.engine) |e| e.caps() else null;
        const grammar = if (engine_caps) |c| c.grammar else true;
        const tool_gate = if (engine_caps) |c| c.tool_gate else true;
        var caps = try readyCapsJson(allocator, .{
            .has_chat = has_chat,
            .has_vision = has_vision,
            .has_audio = has_audio,
            .has_transcription = config.forced_aligner == null and mf.hears,
            .has_alignment = config.forced_aligner != null,
            .has_reasoning = has_reasoning,
            .has_grammar = grammar,
            .has_embedding = config.hasEmbeddingCapability(),
            .has_image_engine = PluginEngine.serves(entry.media_plugin, media_mod.Modality.image),
            .has_audio_engine = PluginEngine.serves(entry.media_plugin, media_mod.Modality.audio),
            .has_music_backend = PluginEngine.servesRoute(entry.media_plugin, "music"),
            .has_sound_backend = PluginEngine.servesRoute(entry.media_plugin, "sound"),
            .has_video_engine = PluginEngine.serves(entry.media_plugin, media_mod.Modality.video),
            .has_mesh_engine = PluginEngine.serves(entry.media_plugin, media_mod.Modality.mesh),
            .has_decision_engine = PluginEngine.serves(entry.media_plugin, media_mod.Modality.decision),
            .has_diarization = PluginEngine.serves(entry.media_plugin, media_mod.Modality.diarization),
            .has_motion = PluginEngine.serves(entry.media_plugin, media_mod.Modality.motion),
            .has_speech = config.speech() != null,
            .has_speech_tools = if (config.speech()) |f| f.tools else false,
        });
        defer caps.deinit(allocator);
        // Rides the capabilities slot: the row's format call is at std.fmt's 32-argument limit.
        try appendSupportedParams(allocator, &caps, has_chat, has_reasoning, grammar, tool_gate);
        // Issue #1852: a thinking row also names its distinct effort levels and the level a
        // request that omits `reasoning_effort` renders — `resolveThinking` applies the same
        // configured override as `resolveChatThinking` does on the request path. The default is
        // the bare-request read (no tools): `on_with_tools` families report their off arm.
        if (has_reasoning) {
            const gen = @import("sampling.zig").requestProfile(io, entry);
            const thinking = resolveThinking(gen, null, null, config.defaultEnableThinking(false), -1);
            if (try effort_mod.reasoningLevelsPart(allocator, chat_config.chat_template, if (thinking.effort) |e| e.effort else null, thinking.enable)) |levels| {
                defer allocator.free(levels);
                try caps.appendSlice(allocator, levels);
            }
        }
        // A model that speaks answers in audio too (`modalities` on chat, `/v1/audio/speech` in its voices).
        const speech_part = if (config.speech() != null) blk: {
            const voices = try speech_api.voicesJson(allocator);
            defer allocator.free(voices);
            break :blk try std.fmt.allocPrint(allocator, ",\"output_modalities\":[\"text\",\"audio\"],\"voices\":{s}", .{voices});
        } else try allocator.dupe(u8, "");
        defer allocator.free(speech_part);

        const mods = try inputModalities(allocator, has_vision, mf.video, has_audio);
        defer allocator.free(mods);

        // Loaded and unloaded rows report the same `architecture` — the
        // registry's arch hint (the pack's real model_type), never the stub
        // config's modality marker ("flux2" for every image backend).
        const arch_label: []const u8 = if (entry.arch_hint.len > 0) entry.arch_hint else config.model_type;
        const loaded_engine = entry.engineKind();
        // Sushi reads raw Mistral params.json itself. The host's legacy config lacks
        // its block geometry, which discovery already got from the model plugin.
        const pack_meta = peekStubMeta(io, entry.path);
        const sushi_blocks = loaded_engine == .sushi and pack_meta.served_pack and
            std.mem.eql(u8, arch_label, "mistral_large5") and pack_meta.hidden_size > 0 and pack_meta.num_hidden_layers > 0;
        // HY4.1 declares n_routed_experts, which the legacy config does not count.
        const is_moe = config.isMoe() or (loaded_engine == .sushi and pack_meta.is_moe);
        const is_mlx_gguf = isLoadedMlxGguf(loaded_engine, config.quant_mode, entry.path, entry.arch_hint, entry.launch_mlx_gguf);
        const facts = try row_facts.forEntry(allocator, io, entry, arch_label, if (has_chat) ctx_len else null);
        defer allocator.free(facts);
        const served_id: []const u8 = id_override orelse (if (entry.id.len > 0) entry.id else config.model_type);
        const model_id_json = try jsonEscape(allocator, served_id);
        defer allocator.free(model_id_json);
        const drafter_loaded = entry.hasDrafter();
        const mtp_loaded = entry.mtp != null or if (entry.engine) |e| e.kind == .llama and e.caps().drafts else false;
        const drafter_path_json = if (drafter_loaded)
            try jsonEscape(allocator, entry.drafter_path)
        else
            try allocator.dupe(u8, "null");
        defer allocator.free(drafter_path_json);
        const bytes_on_disk_str = if (entry.bytes_on_disk) |b|
            try std.fmt.allocPrint(allocator, "{d}", .{b})
        else
            try allocator.dupe(u8, "null");
        defer allocator.free(bytes_on_disk_str);

        // Model-author sampling recommendations from generation_config.json,
        // surfaced so the Swift Settings UI can show "model recommends" pills
        // next to the per-request sampling sliders. `null` when the model
        // ships no value for that field.
        const gen_temp_str = try optSamplingRecJson(allocator, f32, config.gen_temperature);
        defer allocator.free(gen_temp_str);
        const gen_top_p_str = try optSamplingRecJson(allocator, f32, config.gen_top_p);
        defer allocator.free(gen_top_p_str);
        const gen_top_k_str = try optSamplingRecJson(allocator, u32, config.gen_top_k);
        defer allocator.free(gen_top_k_str);

        // Effective embedding input ceiling (issue #117): surfaced so clients
        // can discover the limit instead of learning it from a 400. null for
        // models with no embedding capability; 0 = embedding-capable, unbounded.
        const embed_limit_str = if (config.hasEmbeddingCapability())
            try std.fmt.allocPrint(allocator, "{d}", .{embedEffectiveLimit(http_server.embedding_max_length, config.max_position_embeddings)})
        else
            try allocator.dupe(u8, "null");
        defer allocator.free(embed_limit_str);

        // The rope recipe the plugin advertises for this pack: a client renders it instead of deciding
        // which arch scales and by how much. Absent when the plugin offers none.
        const extra_meta: ?[]u8 = if (config.scalingRecipe()) |sc|
            try std.fmt.allocPrint(allocator, "{s},\"yarn\":{{\"overrides\":{s},\"window\":{d}}}", .{ prefill, sc.overrides.slice(), sc.window })
        else
            null;
        defer if (extra_meta) |meta| allocator.free(meta);

        return std.fmt.allocPrint(allocator,
            \\{{"id":{s},"object":"model","created":{d},"owned_by":"mlx-serve","loaded":true,"state":"ready","bytes_resident":{d},"bytes_on_disk":{s},"context_length":{s},"max_model_len":{s},"batched_decode":{s},"capabilities":{s},"input_modalities":{s}{s}{s},"meta":{{"architecture":"{s}","engine":"{s}","vocab_size":{d},"hidden_size":{d},"num_layers":{d},"quantization":{s},"context_length":{s},{s}"model_max_tokens":{d},"embedding_max_length":{s},"is_moe":{s},"drafter_loaded":{s},"drafter_path":{s},"mtp_loaded":{s},"mtp_available":{s},"spec_exact":{s},"kv_quant":"{s}","gen_temperature":{s},"gen_top_p":{s},"gen_top_k":{s}{s}}}}}
        , .{
            model_id_json,
            nowSecs(io),
            entry.bytes_resident,
            bytes_on_disk_str,
            // Top-level twins of meta.context_length: openai-models-list
            // discovery clients (oh-my-pi, vLLM-shaped readers) look for
            // row-level max_model_len/context_length and substitute their own
            // defaults when absent (issue #188).
            ctx_str,
            ctx_str,
            if (batchVerdictFor(entry) == .ok) "true" else "false",
            caps.items,
            mods,
            speech_part,
            facts,
            arch_label,
            modelEngineName(loaded_engine, is_mlx_gguf, entry.path, entry.arch_hint),
            config.vocab_size,
            if (sushi_blocks) pack_meta.hidden_size else config.hidden_size,
            if (sushi_blocks) pack_meta.num_hidden_layers else config.num_hidden_layers,
            quantizationJson(&quant_buf, config.quant_bits),
            ctx_str,
            limits orelse ctx_meta_part,
            config.max_position_embeddings,
            embed_limit_str,
            if (is_moe) "true" else "false",
            if (drafter_loaded) "true" else "false",
            drafter_path_json,
            if (mtp_loaded) "true" else "false",
            if (mtp_loaded or pack_meta.has_mtp) "true" else "false",
            if (config.rowExactDecode()) "true" else "false",
            served.kvName(if (entry.engine) |e| e.kind else .mlx, config),
            gen_temp_str,
            gen_top_p_str,
            gen_top_k_str,
            extra_meta orelse prefill,
        });
    }

    // Non-ready entry: stub form with state + bytes_on_disk.
    const state_str = switch (entry.state) {
        .unloaded => "unloaded",
        .loading => "loading",
        .ready => "ready",
        .error_state => "error",
        .evicting => "evicting",
    };
    const bytes_on_disk_str = if (entry.bytes_on_disk) |b|
        try std.fmt.allocPrint(allocator, "{d}", .{b})
    else
        try allocator.dupe(u8, "null");
    defer allocator.free(bytes_on_disk_str);
    const err_part: []const u8 = if (entry.error_name) |name| blk: {
        // Inline escape to avoid double allocation; the names we emit
        // never contain quotes/backslashes (they're @errorName output).
        break :blk try std.fmt.allocPrint(
            allocator,
            ",\"error\":\"{s}\"",
            .{name},
        );
    } else &[_]u8{};
    defer if (err_part.len > 0) allocator.free(err_part);
    // Stub metadata sourced from config.json (+ chat-template presence) WITHOUT faulting in weights, read off the
    // registry lock by `refreshStubs`: the render only reads what it kept.
    const sm = peekStubMeta(io, entry.path);

    // Capabilities. Encoder-only models advertise "embeddings"; chat models get
    // chat/tool_use/streaming/json_schema (gated on chat-template presence, the
    // same rule the loaded path uses) plus "vision" when a vision config is
    // present. Cached reasoning levels require a known template; audio stays load-gated.
    const is_encoder_stub = std.mem.eql(u8, entry.arch_hint, "bert") or
        (sm.found and sm.is_encoder);
    const stub_has_embedding = stubServesEmbeddings(sm, entry.path, entry.arch_hint);
    // GGUF discovery stub (issue #59): no config.json to read StubMeta from,
    // but the embedded llama.cpp engine always serves chat (the GGUF's own
    // template is adopted at load), so advertise the chat capability set the
    // ready path would.
    const is_gguf_stub = entry.isGguf();
    const arch: []const u8 = if (is_gguf_stub) "gguf" else entry.arch_hint;
    // The served context the owner decides for this row, kept off the lock (`served_stub`).
    const stub_row = served_stub.peek(io, entry.path);
    const structured = if (stub_row) |row| row.structured else true;
    const stub_vision = if (is_gguf_stub) (if (stub_row) |row| row.vision else false) else sm.found and sm.has_vision;
    const stub_served: ?served_context.ServedContext = if (stub_row) |row| served_stub.shown(&entry.served, row) else null;
    const stub_context: ?u32 = if (stub_served) |r| r.advertised() else null;
    const native_context: u32 = if (stub_served) |r| r.model_max else if (sm.found) sm.max_position_embeddings else 0;
    const stub_ctx = try writeContext(allocator, stub_served);
    defer allocator.free(stub_ctx.number);
    defer allocator.free(stub_ctx.meta);
    // Native media-gen stub (image/audio/video) — advertise the modality from
    // the discovery-peeked arch_hint so the app can find it before loading.
    const media_modality = media_mod.modalityFromType(entry.arch_hint);
    const stub_chat = media_modality == null and !is_encoder_stub and !stub_has_embedding and
        (is_gguf_stub or (sm.found and !sm.is_aligner and sm.has_chat));
    const reasoning = if (stub_chat and !is_gguf_stub and !@import("../plugins/loader.zig").engineServes(entry.path)) sm.reasoning_levels else null;
    const caps_part: []const u8 = blk: {
        if (media_modality) |m| {
            // The music backend advertises "music" beside "audio" on the stub
            // too (matches the ready-path readyCapsJson additive rule).
            if (m == .audio and media_mod.servesAudioRoute(io, entry.path, entry.arch_hint, .music))
                break :blk try allocator.dupe(u8, ",\"capabilities\":[\"audio\",\"music\"]");
            if (m == .audio and media_mod.servesAudioRoute(io, entry.path, entry.arch_hint, .sound))
                break :blk try allocator.dupe(u8, ",\"capabilities\":[\"audio\",\"sound\"]");
            break :blk try std.fmt.allocPrint(allocator, ",\"capabilities\":[\"{s}\"]", .{m.capability()});
        }
        if (is_encoder_stub) break :blk try allocator.dupe(u8, ",\"capabilities\":[\"embeddings\"]");
        if (is_gguf_stub) break :blk try std.fmt.allocPrint(allocator, ",\"capabilities\":[\"chat\",\"tool_use\",\"streaming\"{s}{s}]", .{
            if (structured) ",\"json_schema\"" else "",
            if (stub_vision) ",\"vision\"" else "",
        });
        if (sm.found and sm.has_transcription and !sm.has_chat) break :blk try allocator.dupe(u8, ",\"capabilities\":[\"transcription\"]");
        if (sm.found and sm.is_aligner) break :blk try allocator.dupe(u8, ",\"capabilities\":[\"alignment\"]");
        if (!sm.found or !(sm.has_chat or sm.has_vision or stub_has_embedding)) break :blk try allocator.dupe(u8, "");
        var b = std.ArrayList(u8).empty;
        errdefer b.deinit(allocator);
        try b.appendSlice(allocator, ",\"capabilities\":[");
        var n: usize = 0;
        const add = struct {
            fn call(a: std.mem.Allocator, list: *std.ArrayList(u8), cnt: *usize, name: []const u8) !void {
                if (cnt.* > 0) try list.append(a, ',');
                try list.append(a, '"');
                try list.appendSlice(a, name);
                try list.append(a, '"');
                cnt.* += 1;
            }
        }.call;
        if (stub_chat) {
            try add(allocator, &b, &n, "chat");
            try add(allocator, &b, &n, "tool_use");
            try add(allocator, &b, &n, "streaming");
            if (structured) try add(allocator, &b, &n, "json_schema");
        }
        if (sm.has_vision) try add(allocator, &b, &n, "vision");
        if (sm.has_transcription) try add(allocator, &b, &n, "transcription");
        if (stub_has_embedding) try add(allocator, &b, &n, "embeddings");
        if (reasoning != null) try add(allocator, &b, &n, "reasoning");
        try b.append(allocator, ']');
        break :blk try b.toOwnedSlice(allocator);
    };
    defer allocator.free(caps_part);

    var params: std.ArrayList(u8) = .empty;
    defer params.deinit(allocator);
    try appendSupportedParams(allocator, &params, stub_chat, reasoning != null, structured, structured);
    if (reasoning) |levels| {
        const part = try stubReasoningPart(allocator, io, entry, levels, sm.reasoning_default_on);
        defer allocator.free(part);
        try params.appendSlice(allocator, part);
    }
    // No number yet, no budget: an agent bakes nothing rather than a guess.
    const stub_budget: ?u64 = if (stub_chat) (if (stub_context) |n| n else null) else null;
    const facts = try row_facts.forEntry(allocator, io, entry, entry.arch_hint, stub_budget);
    defer allocator.free(facts);

    const mods_part: []const u8 = if (sm.found and (sm.has_vision or sm.has_audio or sm.has_chat) or is_gguf_stub) blk: {
        const m = try inputModalities(allocator, stub_vision, sm.found and sm.has_vision and sm.has_video, sm.found and sm.has_audio);
        defer allocator.free(m);
        break :blk try std.fmt.allocPrint(allocator, ",\"input_modalities\":{s}", .{m});
    } else try allocator.dupe(u8, "");
    defer allocator.free(mods_part);
    // The same speech facts a loaded row carries: the app picks its native-voice mic before the model loads.
    const stub_speech = if (sm.found and sm.has_speech) blk: {
        const voices = try speech_api.voicesJson(allocator);
        defer allocator.free(voices);
        break :blk try std.fmt.allocPrint(allocator, ",\"output_modalities\":[\"text\",\"audio\"],\"voices\":{s}", .{voices});
    } else try allocator.dupe(u8, "");
    defer allocator.free(stub_speech);

    const arch_part: []const u8 = if (arch.len > 0) blk: {
        // arch_hint comes from config.json's model_type via discovery, which admits [A-Za-z0-9_.-] only.
        break :blk try std.fmt.allocPrint(allocator, "\"architecture\":\"{s}\",", .{arch});
    } else &[_]u8{};
    defer if (arch_part.len > 0) allocator.free(arch_part);

    // Unloaded entries have no engine attached yet: "splash" where a GGUF's load goes there, "mlx-gguf" where the
    // MLX GGUF engine would claim the file, else "gguf" (llama.cpp) for GGUF paths/stubs, "mlx" for everything else.
    const to_splash = is_gguf_stub and stub_row != null and stub_row.?.splash;
    const engine_part = try std.fmt.allocPrint(allocator, "\"engine\":\"{s}\",", .{
        modelEngineName(if (to_splash) .splash else null, !entry.gguf_off_mlx and mlxGgufClaims(entry), entry.path, arch),
    });
    defer allocator.free(engine_part);

    // Top-level twins of meta.context_length (issue #188): openai-models-list discovery clients read row-level
    // max_model_len/context_length. A row with no number yet carries null in both.
    const top_ctx_part: []const u8 = if (sm.found or stub_served != null)
        try std.fmt.allocPrint(allocator, ",\"context_length\":{s},\"max_model_len\":{s}", .{ stub_ctx.number, stub_ctx.number })
    else
        &[_]u8{};
    defer if (top_ctx_part.len > 0) allocator.free(top_ctx_part);

    // Dimensions/context/quant/MoE — emitted only when config.json was readable.
    const dims_part: []const u8 = if (sm.found) blk: {
        break :blk try std.fmt.allocPrint(allocator, "\"vocab_size\":{d},\"hidden_size\":{d},\"num_layers\":{d},\"quantization\":{s},\"context_length\":{s},{s}\"model_max_tokens\":{d},\"is_moe\":{s},\"mtp_available\":{s},", .{
            sm.vocab_size,
            sm.hidden_size,
            sm.num_hidden_layers,
            quantizationJson(&quant_buf, sm.quant_bits),
            stub_ctx.number,
            stub_ctx.meta,
            native_context,
            if (sm.is_moe) "true" else "false",
            if (sm.has_mtp) "true" else "false",
        });
    } else if (stub_served != null)
        try std.fmt.allocPrint(allocator, "\"context_length\":{s},{s}\"model_max_tokens\":{d},", .{ stub_ctx.number, stub_ctx.meta, native_context })
    else
        &[_]u8{};
    defer if (dims_part.len > 0) allocator.free(dims_part);

    const id_json = try jsonEscape(allocator, id_override orelse entry.id);
    defer allocator.free(id_json);
    return std.fmt.allocPrint(allocator,
        \\{{"id":{s},"object":"model","created":0,"owned_by":"mlx-serve","loaded":false,"state":"{s}","bytes_resident":0,"bytes_on_disk":{s}{s}{s}{s}{s}{s}{s}{s},"meta":{{{s}{s}{s}{s}"bytes_on_disk":{s}}}}}
    , .{ id_json, state_str, bytes_on_disk_str, err_part, top_ctx_part, caps_part, params.items, mods_part, stub_speech, facts, limit_meta, arch_part, engine_part, dims_part, bytes_on_disk_str });
}

pub fn handleModels(
    allocator: std.mem.Allocator,
    stream: *Conn,
    /// True for a keyless LAN peer: list only shared models, and never the
    /// remote stubs (mirroring a peer's peer invites multi-hop loops).
    lan_filtered: bool,
) !void {
    const body = renderModelsBody(allocator, stream.io, lan_filtered) catch |err| switch (err) {
        error.RegistryNotReady => return sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Registry not ready", 503),
        else => return err,
    };
    defer allocator.free(body);
    try sendModelsResponse(stream, body);
}

/// The `/v1/models` body.
pub fn renderModelsBody(allocator: std.mem.Allocator, io: std.Io, lan_filtered: bool) ![]u8 {
    // Plan 05 Phase E: emit every registry entry (loaded + unloaded), not
    // just the default model + flat discovery list. Default model is sorted
    // first so single-model clients reading `data[0]` continue to work.
    // The mutex is held for the whole render so eviction can't fire under
    // us; each rendered entry is at most a few hundred bytes. This handler
    // does NOT route through `scheduler.ensureLoaded` — listing metadata
    // shouldn't trigger a cold load of the default model.
    const registry = http_server.global_registry orelse return error.RegistryNotReady;

    var entries_buf = std.ArrayList(u8).empty;
    defer entries_buf.deinit(allocator);

    // Collect entries while holding the mutex so iteration is safe.
    // Sort: default first, then by last_used_ns desc.
    var ordered = std.ArrayList(*LoadedModel).empty;
    defer ordered.deinit(allocator);
    var alias_buf: [std.fs.max_path_bytes]u8 = undefined;
    // Start the recheck here; the per-row alias/pin reads under the registry lock below ride the refreshed copy.
    try refreshStubs(allocator, io, registry);
    request_model.g_model_aliases.refreshNow(io);
    sampling.g_generation_settings.refreshNow(io);
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        try ordered.ensureTotalCapacity(allocator, registry.entries.count());
        var it = registry.entries.valueIterator();
        while (it.next()) |entry_ptr| ordered.appendAssumeCapacity(entry_ptr.*);
        const default_id = registry.default_id;
        const Cmp = struct {
            fn lt(ctx: []const u8, a: *LoadedModel, b: *LoadedModel) bool {
                const a_def = std.mem.eql(u8, a.id, ctx);
                const b_def = std.mem.eql(u8, b.id, ctx);
                if (a_def != b_def) return a_def;
                return a.last_used_ns > b.last_used_ns;
            }
        };
        std.sort.pdq(*LoadedModel, ordered.items, default_id, Cmp.lt);

        for (ordered.items) |entry| {
            if (lan_filtered and !http_server.g_lan.?.sharedAllows(entry.id)) continue;
            if (entries_buf.items.len > 0) try entries_buf.append(allocator, ',');
            const json = try renderModelEntry(allocator, io, entry, null);
            defer allocator.free(json);
            try appendAliasedRow(allocator, &entries_buf, json, request_model.g_model_aliases.aliasForPath(io, entry.settingsNames(), &alias_buf));
            try appendLoraAliasRows(allocator, &entries_buf, entry, io);
            try appendGlpRow(allocator, &entries_buf, entry, io);
        }
    }

    // Discovered LAN models and configured providers ride the same list for
    // local clients; neither is re-exported to the LAN.
    if (!lan_filtered) if (http_server.g_lan) |l| try l.appendRemoteEntries(allocator, &entries_buf);
    if (!lan_filtered) if (http_server.g_providers) |p| try p.appendEntries(allocator, &entries_buf);

    // What this machine is; keyed peers we hold no working key for, so the app can ask for
    // one; and every peer with what it said about itself.
    var extras = std.ArrayList(u8).empty;
    defer extras.deinit(allocator);
    const machine = try machineJson(allocator);
    defer allocator.free(machine);
    try extras.appendSlice(allocator, machine);
    if (!lan_filtered) if (http_server.g_lan) |l| {
        var list = std.ArrayList(u8).empty;
        defer list.deinit(allocator);
        try l.appendPeersNeedingKey(allocator, &list);
        if (list.items.len > 0) try extras.print(allocator, ",\"lan_needs_key\":[{s}]", .{list.items});
        list.clearRetainingCapacity();
        try l.appendPeerAddresses(allocator, &list);
        if (list.items.len > 0) try extras.print(allocator, ",\"lan_peers\":[{s}]", .{list.items});
    };
    return std.fmt.allocPrint(allocator,
        \\{{"object":"list","data":[{s}]{s}}}
    , .{ entries_buf.items, extras.items });
}

/// What the render reads of each row's pack (`StubMeta`, the served-context prediction, its engines), read OFF the registry lock:
/// it parses configs and engine headers, which must never stall a load or a request holding the lock.
pub fn refreshStubs(allocator: std.mem.Allocator, io: std.Io, registry: *ModelRegistry) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Pack = struct { id: []const u8, path: []const u8, names: model_settings_mod.ModelPath, model_type: []const u8, typed: bool, gguf: bool, is_gguf: bool = false, claimed: ?bool, off_mlx: bool = false, ready: bool, splash: served.SplashStatus = .{}, engines: ?u8, engines_key: u64 };
    var packs = std.ArrayList(Pack).empty;
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        var it = registry.entries.valueIterator();
        while (it.next()) |e| try packs.append(a, .{
            .id = try a.dupe(u8, e.*.id),
            .path = try a.dupe(u8, e.*.path),
            .names = try e.*.settingsNames().dupe(a),
            // A pack registered without its type names it once it is loaded.
            .model_type = try a.dupe(u8, if (e.*.arch_hint.len > 0 or e.*.state != .ready) e.*.arch_hint else if (e.*.config) |c| c.model_type else ""),
            .typed = e.*.arch_hint.len > 0,
            .gguf = e.*.isGguf(),
            .claimed = e.*.mlx_gguf_claim,
            .ready = e.*.state == .ready,
            .engines = e.*.engines,
            .engines_key = e.*.engines_key,
        });
    }
    const drafts = @import("../../engines/splash/families.zig").draftsStamp(io, a, http_server.launch().modelRoots());
    for (packs.items) |*p| {
        const sm = stubMeta(io, a, p.path);
        // A folder that held a GGUF stays one with the file gone, until another pack lies there.
        if (!p.typed) p.gguf = model_discovery.isGgufModelPath(io, p.path) or (p.gguf and !sm.found);
        p.is_gguf = p.gguf;
        var ov = request_model.g_model_aliases.overrideFor(io, a, p.names);
        defer ov.deinit(a);
        p.off_mlx = ov.ggufChoice().off_mlx;
        const ask = served.launchSplashAsk(p.names.path, p.path, &ov);
        const capacity = served.splashCapacity(registry.max_resident_mem);
        // An MLX pack's pick is asked on every pass. A GGUF's reads its header: its fingerprint says when to ask again.
        if (!p.gguf) p.splash = served.splashStatus(io, a, p.path, ask, capacity);
        const fp = served_stub.fingerprint(io, a, p.names.path, p.path, p.gguf, &ov, drafts, p.splash.takes);
        const key = if (fp) |f| std.hash.Wyhash.hash(f, p.model_type) else 0;
        const stale = fp == null or p.engines == null or p.engines_key != key;
        const claimed = if (stale) mlxGgufClaimsPath(io, p.path) else p.claimed orelse false;
        p.claimed = claimed;
        if (p.gguf and claimed and !p.off_mlx) {
            p.gguf = false;
            p.splash = served.splashStatus(io, a, p.path, ask, capacity);
        }
        if (!p.ready) served_stub.refresh(io, a, p.names.path, p.path, p.gguf, &ov, p.splash.takes, fp);
        if (stale) {
            // Nothing serves a pack that is gone; a loaded one's row still names the engine it runs on.
            p.engines = if (fp == null) 0 else row_facts.enginesFor(io, a, p.names.path, p.path, p.model_type, p.is_gguf, claimed, served.launchDrafter(p.path, ov.drafter)).bits.mask;
            p.engines_key = key;
        }
    }
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    for (packs.items) |p| if (registry.entries.get(p.id)) |e| {
        e.splash_offer = p.splash.offer;
        e.gguf_off_mlx = p.off_mlx;
        e.mlx_gguf_claim = p.claimed;
        e.gguf = p.is_gguf;
        e.engines = p.engines;
        e.engines_key = p.engines_key;
    };
}

/// `/v1/models`' "machine" (behind the API key, unlike `/health`): the OS, the device model
/// id the app draws its icon from, its memory (the pair card's split estimate), and the
/// Thunderbolt pair this server leads, if any.
fn machineJson(allocator: std.mem.Allocator) ![]u8 {
    const pair = mlx_engine.api().pair_fields(allocator) orelse return error.OutOfMemory;
    defer allocator.free(pair);
    var model_buf: [64]u8 = undefined;
    const status_mod = @import("../status.zig");
    return std.fmt.allocPrint(allocator, ",\"machine\":{{\"os\":\"{s}\",\"model\":{f},\"free_mib\":{d},\"total_mib\":{d}{s}}}", .{
        @tagName(builtin.os.tag),                std.json.fmt(machineModel(&model_buf), .{}),
        status_mod.getAvailableMemBytes() >> 20, status_mod.getTotalMemBytes() >> 20,
        pair,
    });
}

/// The device model id ("Mac16,5", "iPhone17,1"); empty off Apple platforms. iOS keeps it
/// in `hw.machine`, where macOS has the CPU architecture.
fn machineModel(buf: *[64]u8) []const u8 {
    const key = switch (comptime builtin.os.tag) {
        .macos => "hw.model",
        .ios, .visionos => "hw.machine",
        else => return "",
    };
    var len: usize = buf.len;
    if (std.c.sysctlbyname(key, buf, &len, null, 0) != 0) return "";
    return std.mem.sliceTo(buf[0..len], 0);
}

/// A `/v1/models` row with its Model Settings `alias` as the first field; `id`
/// stays the canonical registry id.
fn appendAliasedRow(allocator: std.mem.Allocator, out: *std.ArrayList(u8), row: []const u8, alias: ?[]const u8) !void {
    const a = alias orelse return out.appendSlice(allocator, row);
    const esc = try jsonEscape(allocator, a);
    defer allocator.free(esc);
    try out.print(allocator, "{{\"alias\":{s},{s}", .{ esc, row[1..] });
}

/// One extra `/v1/models` row per `--lora-module` alias served through this entry: the base row with
/// the alias as `id` (what a client requests), the base's own capabilities and no registry entry of
/// its own — one resident base. Rendered by `renderModelEntry` itself with the alias as the id, so
/// nothing here depends on the row's field order or a model id with an escaped quote.
fn appendLoraAliasRows(allocator: std.mem.Allocator, out: *std.ArrayList(u8), entry: *LoadedModel, io: std.Io) !void {
    const ld = lora_stack.launchModelDir();
    if (ld.len == 0 or !lora_stack.dirMatches(ld, entry.path)) return;
    for (lora_stack.launchModules()) |m| {
        const row = try renderModelEntry(allocator, io, entry, m.alias);
        defer allocator.free(row);
        try out.appendSlice(allocator, ",");
        try out.appendSlice(allocator, row);
    }
}

/// The `<id>+glp` row of an entry that serves its GLP-steered variant (`request_model.glpOffered`): the base row
/// under that id, as an adapter alias row is.
fn appendGlpRow(allocator: std.mem.Allocator, out: *std.ArrayList(u8), entry: *LoadedModel, io: std.Io) !void {
    if (!request_model.glpOffered(io, &request_model.g_model_aliases, entry)) return;
    const id = try std.mem.concat(allocator, u8, &.{ entry.id, request_model.glp_suffix });
    defer allocator.free(id);
    const row = try renderModelEntry(allocator, io, entry, id);
    defer allocator.free(row);
    try out.appendSlice(allocator, ",");
    try out.appendSlice(allocator, row);
}

/// `/v1/models` responses carry the per-process LAN token
/// (`X-MLX-LAN-Token`) when LAN mode is on, so a discovering server can
/// recognize a fetch that landed on ITSELF: a stale Bonjour record of a
/// former self (same name + port, different TXT token) walks through the
/// resolve-time TXT check, and the loopback-first fetch would install our
/// own models as a "peer" (live self-mirror after a restart).
fn sendModelsResponse(stream: *Conn, body: []const u8) !void {
    logHttpResponse("200 OK", "application/json", body);
    const l = http_server.g_lan orelse return sendResponseFramed(stream, "200 OK", "application/json", body);
    if (stream.ws_mode != null) return sendResponseFramed(stream, "200 OK", "application/json", body);
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\nX-MLX-LAN-Token: {s}\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nAccess-Control-Allow-Headers: " ++ ALLOW_HEADERS ++ "\r\n\r\n", .{
        body.len,
        &l.token_hex,
    }) catch return error.Overflow;
    try stream.writeAll(hdr);
    stream.length_framed = true;
    if (body.len > 0) try stream.writeAll(body);
}

/// `GET /v1/load-progress`: every model mid-load and what its load is doing (`load_progress.zig`).
/// Cheap enough to poll while a load runs: it reads no configs.
pub fn renderLoadProgressBody(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    return loadProgressBody(allocator, io, http_server.global_registry orelse return error.RegistryNotReady);
}

pub fn loadProgressBody(allocator: std.mem.Allocator, io: std.Io, registry: *ModelRegistry) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    const now = io_util.nowMsMonotonic(io);
    const footprint = metrics.getAppMemFootprintMb();
    try buf.appendSlice(allocator, "{\"loading\":[");
    registry.mutex.lockUncancelable(io);
    defer registry.mutex.unlock(io);
    var it = registry.entries.valueIterator();
    var first = true;
    while (it.next()) |e| {
        const entry = e.*;
        if (entry.state != .loading) continue;
        if (!first) try buf.append(allocator, ',');
        first = false;
        try buf.appendSlice(allocator, "{\"id\":");
        try chat_mod.appendJsonString(allocator, &buf, entry.id);
        try buf.appendSlice(allocator, ",\"path\":");
        try chat_mod.appendJsonString(allocator, &buf, entry.path);
        try buf.appendSlice(allocator, ",\"progress\":");
        var jb: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&jb);
        try entry.load_progress.snapshot(now, footprint).writeJson(&w);
        try buf.appendSlice(allocator, w.buffered());
        try buf.append(allocator, '}');
    }
    try buf.appendSlice(allocator, "]}");
    return buf.toOwnedSlice(allocator);
}

/// `POST /v1/models/rescan`: refresh the discovered stubs. Answers `{"added":N}`.
pub fn handleModelsRescan(allocator: std.mem.Allocator, stream: *Conn) !void {
    const registry = http_server.global_registry orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Registry not ready", 503);
        return;
    };
    const added = registry.rescan() catch |err| {
        log.warn("/v1/models/rescan failed: {s}\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "internal_error", "Model rescan failed", 500);
        return;
    };
    if (added > 0) log.info("[registry] rescan added {d} model(s)\n", .{added});
    const body = try std.fmt.allocPrint(allocator, "{{\"added\":{d}}}", .{added});
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

/// Plan 05 Phase E: `POST /v1/load-model`. Renders a status payload for the
/// resolved-and-loaded `lm` (the dispatcher already called
/// `scheduler.ensureLoaded` against the body's `model` field, so the load
/// has actually happened by the time we get here). Returns the single
/// loaded entry with resident bytes + state so clients can confirm.
/// Plan 05 Phase E: explicit cold-load. Strict on unknown ids (404 — the
/// caller asked for a specific id, not "anything"). Routes through
/// scheduler.ensureLoaded so eviction/back-pressure kicks in.
pub fn handleLoadModelStrict(allocator: std.mem.Allocator, stream: *Conn, request_body: []const u8) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    // Parse the model field with std.json (NOT the quick scanner): clients
    // like Swift's JSONSerialization legally escape '/' as '\/', and the raw
    // scanner slice would read "\/Users\/…" — missing the absolute-path
    // branch below and 404ing on the mangled id (live failure).
    var requested_id: []const u8 = "";
    // `"default": true` — promote the loaded model to the server default
    // (requests that omit `model` / the "mlx-serve" alias, and /v1/models'
    // default-first sort). Explicit opt-in: the app's model SWITCH sends it;
    // media-gen side-loads must never steal the chat default.
    var make_default = false;
    var parsed_body: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_body) |*p| p.deinit();
    if (std.json.parseFromSlice(std.json.Value, allocator, request_body, .{})) |parsed| {
        parsed_body = parsed;
        if (parsed.value == .object) {
            if (parsed.value.object.get("model")) |m| switch (m) {
                .string => |s| requested_id = s,
                .null => {},
                // Loading the default for an id the client misspelled as a number reads as success.
                else => {
                    try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'model' must be a string", 400);
                    return;
                },
            };
            if (parsed.value.object.get("default")) |d| {
                if (d == .bool) make_default = d.bool;
            }
        }
    } else |_| {
        requested_id = parseModelFromBody(request_body) orelse "";
    }
    // A LAN-discovered remote id: nothing to load here — the peer loads on
    // demand when the first proxied request arrives. Answer 200 with the
    // mirrored entry so client flows (load → generate → unload) work
    // unchanged on network models. Unknown peer/model falls through to
    // ensureLoaded's honest 404.
    if (lan_mod.splitRemoteId(requested_id) != null) {
        const remote_entry: ?[]u8 = if (http_server.g_providers) |p| p.entryFor(allocator, requested_id) else null;
        const entry_opt = remote_entry orelse if (http_server.g_lan) |l| l.remoteEntryFor(allocator, requested_id) else null;
        if (entry_opt) |entry| {
            defer allocator.free(entry);
            const body = try std.fmt.allocPrint(allocator, "{{\"model\":{s}}}", .{entry});
            defer allocator.free(body);
            try sendResponse(stream, "200 OK", "application/json", body);
            return;
        }
    }
    // Register-by-path: an absolute path to a model directory OUTSIDE the
    // --model-dir scan (e.g. the app's auto-downloaded embedding encoder).
    // The dir is validated exactly like discovery (config.json, supported
    // model_type + quant mode) before anything is registered; the load then
    // proceeds under the directory-basename id.
    if (std.mem.startsWith(u8, requested_id, "/")) {
        const registry = http_server.global_registry orelse {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Registry not ready", 503);
            return;
        };
        requested_id = registry.registerByPath(stream.io, requested_id, null) catch |err| switch (err) {
            error.ModelDirNotFound, error.InvalidModelPath => {
                try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "No loadable model directory at that path", 404);
                return;
            },
            error.UnsupportedArch => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Model at that path has an unsupported model_type", 400);
                return;
            },
            error.UnsupportedQuantMode => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Model at that path has an unsupported quantization mode", 400);
                return;
            },
            error.IncompleteMediaPack => {
                try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Model at that path is an incomplete media pack (weights still downloading, or a partial copy)", 400);
                return;
            },
            else => return err,
        };
    } else if (http_server.global_registry) |r| switch (resolveRequestModelId(r, &request_model.g_model_aliases, requested_id, "/v1/load-model")) {
        .id => |id| requested_id = id,
        else => {},
    };
    const lm = scheduler.ensureLoaded(requested_id) catch |err| {
        try sendEnsureLoadedError(allocator, stream, scheduler, requested_id, err);
        return;
    };
    defer scheduler.release(lm);
    // Promotion happens only past ensureLoaded's error switch: a load that
    // FAILED must never steal the default from a model that answers.
    if (make_default) {
        if (http_server.global_registry) |registry| {
            registry.setDefault(lm.id) catch {};
            log.info("[registry] default model -> {s} (load-model request)\n", .{lm.id});
        }
    }
    const config = lm.config orelse {
        try sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_not_ready", "Loaded model has no parsed config", 500);
        return;
    };
    const model_id_json = try jsonEscape(allocator, if (lm.id.len > 0) lm.id else config.model_type);
    defer allocator.free(model_id_json);
    const bytes_resident = lm.bytes_resident;
    const bytes_on_disk_str = if (lm.bytes_on_disk) |b|
        try std.fmt.allocPrint(allocator, "{d}", .{b})
    else
        try allocator.dupe(u8, "null");
    defer allocator.free(bytes_on_disk_str);
    const drafter_loaded = lm.hasDrafter();
    const drafter_path_json = if (drafter_loaded)
        try jsonEscape(allocator, lm.drafter_path)
    else
        try allocator.dupe(u8, "null");
    defer allocator.free(drafter_path_json);

    const body = try std.fmt.allocPrint(allocator,
        \\{{"model":{{"id":{s},"object":"model","loaded":true,"state":"ready","bytes_resident":{d},"bytes_on_disk":{s},"drafter_loaded":{s},"drafter_path":{s}}}}}
    , .{
        model_id_json,
        bytes_resident,
        bytes_on_disk_str,
        if (drafter_loaded) "true" else "false",
        drafter_path_json,
    });
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

/// Does an unload body carry keys but no usable `"model"`? `{"model_id": id}`
/// and `{"id": id}` parse fine, leave the id empty, and so resolve to the
/// DEFAULT model — which, when that default is already unloaded, answers 200
/// with `{"id":"mlx-serve","state":"unloaded"}`. That is a success-shaped
/// payload for an unload that never happened, and no client can tell it apart
/// from a real one (and on a server whose default IS resident, it unloads the
/// wrong model). Same class as the context-overflow 400: an unload that did
/// not do what was asked has to say so.
///
/// An EMPTY object (or no body at all) is left alone — "the default model" is
/// the documented shorthand this endpoint has always taken.
fn unloadBodyNamesNoModel(obj: std.json.ObjectMap) bool {
    if (obj.count() == 0) return false;
    if (obj.get("model")) |m| return m != .string;
    return true;
}

fn parseUnloadIfIdle(obj: std.json.ObjectMap) error{InvalidIfIdle}!bool {
    const raw = obj.get("if_idle") orelse return false;
    if (raw != .bool) return error.InvalidIfIdle;
    return raw.bool;
}

/// `POST /v1/unload-model` `{"model": id}`. Frees the model's resident GPU
/// state (the stub stays registered so it can reload). Idempotent. Returns a
/// small status payload confirming the model is unloaded.
pub fn handleUnloadModelStrict(allocator: std.mem.Allocator, stream: *Conn, request_body: []const u8) !void {
    const scheduler = http_server.launch().global_scheduler orelse {
        try sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", "Scheduler not ready", 503);
        return;
    };
    // Parse the model id with std.json (handles '\/'-escaped absolute paths
    // the same way /v1/load-model does), then reduce an absolute path to its
    // basename — the registry keys media + by-path models by dir basename.
    var requested_id: []const u8 = "";
    var if_idle = false;
    var parsed_body: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_body) |*p| p.deinit();
    const trimmed_body = std.mem.trim(u8, request_body, " \t\r\n");
    if (trimmed_body.len > 0) {
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed_body, .{}) catch {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON body", 400);
            return;
        };
        parsed_body = parsed;
        if (parsed.value != .object) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Unload body must be a JSON object", 400);
            return;
        }
        if (unloadBodyNamesNoModel(parsed.value.object)) {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Unload requires the model id as a string under the \"model\" key", 400);
            return;
        }
        if_idle = parseUnloadIfIdle(parsed.value.object) catch {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "\"if_idle\" must be a boolean", 400);
            return;
        };
        if (parsed.value.object.get("model")) |m| {
            if (m == .string) requested_id = m.string;
        }
    }
    if (std.mem.startsWith(u8, requested_id, "/")) {
        var trimmed = requested_id;
        while (trimmed.len > 0 and trimmed[trimmed.len - 1] == '/') trimmed = trimmed[0 .. trimmed.len - 1];
        // A discovered entry is keyed `org/name`, so the path is the only exact handle.
        const by_path = if (http_server.global_registry) |r| r.peekByPath(trimmed) else null;
        requested_id = if (by_path) |e| e.id else std.fs.path.basename(trimmed);
    } else if (http_server.global_registry) |r| switch (resolveRequestModelId(r, &request_model.g_model_aliases, requested_id, "/v1/unload-model")) {
        .id => |id| requested_id = id,
        else => {},
    };

    // Remote ids hold no residency on THIS host — idempotent 200, matching
    // the load-model no-op (the peer's owner controls its memory).
    if ((http_server.g_lan != null or http_server.g_providers != null) and lan_mod.splitRemoteId(requested_id) != null and
        (http_server.global_registry == null or http_server.global_registry.?.peek(requested_id) == null))
    {
        try sendResponse(stream, "200 OK", "application/json", "{\"status\":\"ok\"}");
        return;
    }

    const unload_res = if (if_idle)
        scheduler.unloadModelOnlyIfIdle(requested_id)
    else
        scheduler.unloadModel(requested_id);
    unload_res catch |err| switch (err) {
        error.ModelBusy => {
            try sendErrorResponse(allocator, stream, "409 Conflict", "model_busy", "Model is currently serving a request", 409);
            return;
        },
        error.UnknownModelId => {
            try sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        },
        error.NoDefaultModel => {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "no_model", "No default model configured", 503);
            return;
        },
        error.Shutdown => {
            try sendErrorResponse(allocator, stream, "503 Service Unavailable", "shutting_down", "Server is shutting down", 503);
            return;
        },
        else => {
            try sendErrorResponse(allocator, stream, "500 Internal Server Error", "model_unload_failed", "Model unload failed", 500);
            return;
        },
    };

    const id_for_body = try jsonEscape(allocator, if (requested_id.len > 0) requested_id else "mlx-serve");
    defer allocator.free(id_for_body);
    const body = try std.fmt.allocPrint(allocator,
        \\{{"model":{{"id":{s},"object":"model","loaded":false,"state":"unloaded"}}}}
    , .{id_for_body});
    defer allocator.free(body);
    try sendResponse(stream, "200 OK", "application/json", body);
}

// ── tests ──

test "renderModelEntry: a Windows path id stays valid JSON" {
    const a = std.testing.allocator;
    var e = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "C:\\Users\\d\\.mlx-serve\\models\\org\\m",
        .path = "C:\\Users\\d\\.mlx-serve\\models\\org\\m",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    const row = try renderModelEntry(a, std.testing.io, &e, null);
    defer a.free(row);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(e.id, parsed.value.object.get("id").?.string);
}

test "renderModelEntry: a ready row advertising a YaRN recipe is one valid JSON object" {
    const a = testing.allocator;
    const io = testing.io;
    const plugin_abi = @import("../../abi/plugin.zig");
    const plugin_config = @import("../../engines/mlx/plugin/config.zig");
    const t: plugin_abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{}, .weights = undefined };
    var b: plugin_config.Binding = .{ .table = &t, .bill_terms = .{ .flags = null, .prices_prompt = false } };
    b.parsed.scaling = .{
        .overrides = .of("{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4,\"original_max_position_embeddings\":262144},\"max_position_embeddings\":1048576}}"),
        .window = 1_048_576,
    };
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262144 };
    config.plugin = &b;
    try testing.expect(config.scalingRecipe() != null);
    var chat_config = chat_mod.ChatConfig{ .chat_template = "template", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var entry = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = "", .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0) });
    for ([_]?[]const u8{ null, "alias" }) |id_override| {
        const row = try renderModelEntry(a, io, &entry, id_override);
        defer a.free(row);
        // A doubled closing brace ends the row before `meta` does; the next `data` entry then fails to parse.
        const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(id_override orelse "m", parsed.value.object.get("id").?.string);
        const yarn = parsed.value.object.get("meta").?.object.get("yarn").?.object;
        try testing.expectEqual(@as(i64, 1_048_576), yarn.get("window").?.integer);
        const text_config = yarn.get("overrides").?.object.get("text_config").?.object;
        try testing.expectEqual(@as(i64, 1_048_576), text_config.get("max_position_embeddings").?.integer);
    }
}

test "appendLoraAliasRows: an alias row names the alias as its id, and only under the launch's model" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var e = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "inkling-2-mini",
        .path = "/models/inkling-2-mini",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);

    // No launch: nothing appended.
    try appendLoraAliasRows(a, &out, &e, io);
    try testing.expectEqual(@as(usize, 0), out.items.len);

    // The launch's base is another model: nothing appended.
    lora_stack.setLaunch("/models/other", null, &.{.{ .alias = "pi", .path = "/adapters/pi" }});
    defer lora_stack.setLaunch("", null, &.{});
    try appendLoraAliasRows(a, &out, &e, io);
    try testing.expectEqual(@as(usize, 0), out.items.len);

    // The base matches: one rendered row per alias, the alias as `id`, a valid row body.
    lora_stack.setLaunch(e.path, null, &.{ .{ .alias = "pi", .path = "/adapters/pi" }, .{ .alias = "base", .path = "/adapters/b" } });
    try appendLoraAliasRows(a, &out, &e, io);
    // out is ",<row>,<row>"; drop the joiner's leading comma and wrap it to parse.
    const joined = try std.fmt.allocPrint(a, "[{s}]", .{out.items[1..]});
    defer a.free(joined);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, joined, .{});
    defer parsed.deinit();
    const rows = parsed.value.array.items;
    try testing.expectEqual(@as(usize, 2), rows.len);
    try testing.expectEqualStrings("pi", rows[0].object.get("id").?.string);
    try testing.expectEqualStrings("mlx-serve", rows[0].object.get("owned_by").?.string);
    try testing.expectEqualStrings("base", rows[1].object.get("id").?.string);
}

test "appendGlpRow: a model with a vector armed lists its +glp row, one without lists none" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var e = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "qwen4",
        .path = "/models/qwen4",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendGlpRow(a, &out, &e, io);
    try testing.expectEqual(@as(usize, 0), out.items.len);

    const glp = @import("../../sdk/weights/glp.zig");
    const layers = [_]u32{1};
    const directions = [_]f32{1};
    var v: glp.Vector = .{ .width = 1, .layers = &layers, .directions = &directions, .alpha_default = 1, .name = "t" };
    glp.setLaunch(e.path, .{ .vector = &v, .alpha = 1 });
    defer glp.setLaunch("", null);
    try appendGlpRow(a, &out, &e, io);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.items[1..], .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("qwen4+glp", parsed.value.object.get("id").?.string);
}

test "machineJson names the OS and the device model, as valid JSON" {
    const a = std.testing.allocator;
    const field = try machineJson(a);
    defer a.free(field);
    const j = try std.fmt.allocPrint(a, "{{\"data\":[]{s}}}", .{field});
    defer a.free(j);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, j, .{});
    defer parsed.deinit();
    const m = parsed.value.object.get("machine").?.object;
    try std.testing.expectEqualStrings(@tagName(builtin.os.tag), m.get("os").?.string);
    if (builtin.os.tag == .macos) try std.testing.expect(m.get("model").?.string.len > 0);
    try std.testing.expect(m.get("total_mib").?.integer >= m.get("free_mib").?.integer);
}

test "an unload body naming an unrecognised key is a 400, not the default model" {
    const Case = struct { body: []const u8, rejected: bool };
    for ([_]Case{
        .{ .body = "{\"model\":\"org/repo\"}", .rejected = false },
        .{ .body = "{\"model\":\"/abs/path/org-repo\"}", .rejected = false },
        // The shorthand every other endpoint honours must keep working.
        .{ .body = "{}", .rejected = false },
        // The live bug: 200 + "mlx-serve" with the named model still resident.
        .{ .body = "{\"model_id\":\"org/repo\"}", .rejected = true },
        .{ .body = "{\"id\":\"org/repo\"}", .rejected = true },
        // A present-but-unusable `model` took the same silent path.
        .{ .body = "{\"model\":123}", .rejected = true },
        .{ .body = "{\"model\":null}", .rejected = true },
        .{ .body = "{\"model\":\"org/repo\",\"if_idle\":true}", .rejected = false },
        .{ .body = "{\"if_idle\":true}", .rejected = true },
    }) |c| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.body, .{});
        defer parsed.deinit();
        try testing.expectEqual(c.rejected, unloadBodyNamesNoModel(parsed.value.object));
    }
}

test "parseUnloadIfIdle accepts omitted or boolean and rejects other types" {
    const ok_true = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"model\":\"m\",\"if_idle\":true}", .{});
    defer ok_true.deinit();
    try testing.expect(try parseUnloadIfIdle(ok_true.value.object));

    const ok_false = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"model\":\"m\",\"if_idle\":false}", .{});
    defer ok_false.deinit();
    try testing.expect(!(try parseUnloadIfIdle(ok_false.value.object)));

    const ok_absent = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"model\":\"m\"}", .{});
    defer ok_absent.deinit();
    try testing.expect(!(try parseUnloadIfIdle(ok_absent.value.object)));

    const bad = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"model\":\"m\",\"if_idle\":\"yes\"}", .{});
    defer bad.deinit();
    try testing.expectError(error.InvalidIfIdle, parseUnloadIfIdle(bad.value.object));
}

test "appendAliasedRow: the alias rides the row, the id stays canonical" {
    const a = std.testing.allocator;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(a);
    try appendAliasedRow(a, &out, "{\"id\":\"org/Q\"}", "q");
    try appendAliasedRow(a, &out, "{\"id\":\"g\"}", null);
    try std.testing.expectEqualStrings("{\"alias\":\"q\",\"id\":\"org/Q\"}{\"id\":\"g\"}", out.items);
}

test "input_modalities renders resident video weights and native unloaded capabilities" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const native = "{\"model_type\":\"nemotron_h_omni\",\"vision_config\":{\"model_type\":\"radio\",\"num_attention_heads\":16},\"llm_config\":{\"model_type\":\"nemotron_h_puzzle\"}}";
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = native });
    var path_buf: [512]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("video", path, 0);
    defer {
        entry.config = null;
        entry.chat_config = null;
        entry.vision_encoder = null;
        entry.state = .unloaded;
    }
    var qwen_config = model_mod.ModelConfig{ .qwen_vision = true, .video_token_id = 7 };
    var radio_config = try model_mod.parseConfigFromJson(a, native);
    defer radio_config.deinit(a);
    var chat_config = chat_mod.ChatConfig{
        .chat_template = "template",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    var encoder = std.mem.zeroInit(vision_mod.VisionEncoder, .{ .allocator = a, .config = qwen_config });
    var radio = std.mem.zeroInit(radio_vision.RadioVision, .{ .allocator = a });
    const video_weight = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(video_weight);
    entry.config = &qwen_config;
    entry.chat_config = &chat_config;
    entry.vision_encoder = &encoder;
    entry.state = .ready;
    const expect_modalities = struct {
        fn check(alloc: std.mem.Allocator, runtime_io: std.Io, model: *LoadedModel, want: []const []const u8) !void {
            const json = try renderModelEntry(alloc, runtime_io, model, null);
            defer alloc.free(json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
            defer parsed.deinit();
            const modalities = parsed.value.object.get("input_modalities").?.array.items;
            try testing.expectEqual(want.len, modalities.len);
            for (want, modalities) |expected, actual| try testing.expectEqualStrings(expected, actual.string);
        }
    }.check;
    try expect_modalities(a, io, entry, &.{ "text", "image", "video" });
    entry.config = &radio_config;
    encoder.config = radio_config;
    radio.video_w = video_weight;
    encoder.radio = radio;
    try expect_modalities(a, io, entry, &.{ "text", "image", "video" });
    encoder.radio.?.video_w = .{ .ctx = null };
    try expect_modalities(a, io, entry, &.{ "text", "image" });
    entry.state = .unloaded;
    try refreshStubs(a, io, reg);
    try expect_modalities(a, io, entry, &.{ "text", "image", "video" });
}

test "a row offers the Splash draft a pack lacks, only while this launch would take it" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_experts\":256,\"vocab_size\":248320}}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const env = @import("../../env.zig");
    const home_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(home_z);
    const home = env.override(.HOME, home_z.ptr);
    defer home.restore();
    const hub = env.override(.HF_HUB_CACHE, home_z.ptr);
    defer hub.restore();
    // A Mac that runs Splash, whatever this one is.
    const device = &@import("../../engines/splash/families.zig").process.get().device;
    const saved = device.load(.acquire);
    defer device.store(saved, .release);
    device.store(.served, .release);
    const launch_splash = &http_server.launch().splash;
    defer launch_splash.* = true;

    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStubWithArch("q4", path, 0, "qwen4_moe");
    for ([_]bool{ true, false }) |on| {
        launch_splash.* = on;
        try refreshStubs(a, io, reg);
        const json = try renderModelEntry(a, io, entry, null);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const offer = parsed.value.object.get("splash_draft");
        if (!on) try testing.expect(offer == null) else try testing.expectEqualStrings("incoai/Qwen4-35B-A3B-DFlash2", offer.?.object.get("repo").?.string);
    }
}

/// A row's `input_modalities`, loaded or not: text, then what the model reads besides.
fn inputModalities(a: std.mem.Allocator, vision: bool, video: bool, audio: bool) ![]u8 {
    return std.fmt.allocPrint(a, "[\"text\"{s}{s}{s}]", .{
        if (vision) ",\"image\"" else "", if (video) ",\"video\"" else "", if (audio) ",\"audio\"" else "",
    });
}

test "GGUF accounting: an unloaded catalog row exposes the trained context and what llama.cpp opens, without config.json" {
    const a = testing.allocator;
    const io = testing.io;
    const pick = @import("../../sdk/quant/gguf/engine_pick.zig");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = try pick.buildHeader(a, &.{
        .{ .key = "general.architecture", .value = .{ .str = "glm-dsa" } },
        .{ .key = "glm-dsa.context_length", .value = .{ .u64_v = 131072 } },
    });
    defer a.free(header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = header });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const directory = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const file = try std.fs.path.join(a, &.{ directory, "model.gguf" });
    defer a.free(file);
    for ([_][]const u8{ directory, file }) |path| {
        const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStubWithArch("stub", path, 0, "gguf");
        try refreshStubs(a, io, reg);
        const json = try renderModelEntry(a, io, entry, null);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const row = parsed.value.object;
        try testing.expectEqual(@as(i64, 131072), row.get("meta").?.object.get("model_max_tokens").?.integer);
        // The served context is what llama.cpp opens with none asked: its own 8192.
        if (@import("../engines/served.zig").table(.llama) == null) continue;
        try testing.expectEqual(@as(i64, 8192), (row.get("context_length") orelse return error.TestUnexpectedResult).integer);
        try testing.expectEqual(@as(i64, 8192), row.get("max_model_len").?.integer);
        try testing.expectEqual(@as(i64, 8192), row.get("meta").?.object.get("context_length").?.integer);
        try testing.expectEqual(@as(i64, 8192), row.get("agent_budget").?.object.get("context").?.integer);
    }
}

test "an unloaded pack that sees and hears lists both, as its loaded row does" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../../engines/mlx/plugin/fixtures/mlx_lm/LiquidAI_LFM3-Omni-2B-MLX-8bit.json") });
    var path_buf: [512]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("omni", path, 0);
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, entry, null);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const mods = parsed.value.object.get("input_modalities").?.array.items;
    try testing.expectEqual(@as(usize, 4), mods.len);
    try testing.expectEqualStrings("audio", mods[3].string);
}

test "an unloaded row carries its agent budget, media modality and engines" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "chat");
    try tmp.dir.createDirPath(io, "image");
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/config.json", .data = "{\"model_type\":\"llama\",\"max_position_embeddings\":24576}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/chat_template.jinja", .data = "{{ messages }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "image/config.json", .data = "{\"model_type\":\"flux2\"}" });
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const chat_path = try std.fs.path.join(a, &.{ root, "chat" });
    defer a.free(chat_path);
    const image_path = try std.fs.path.join(a, &.{ root, "image" });
    defer a.free(image_path);
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const chat = try reg.registerStubWithArch("chat", chat_path, 0, "llama");
    const image = try reg.registerStubWithArch("image", image_path, 0, "flux2");

    try refreshStubs(a, io, reg);

    const chat_json = try renderModelEntry(a, io, chat, null);
    defer a.free(chat_json);
    const cp = try std.json.parseFromSlice(std.json.Value, a, chat_json, .{});
    defer cp.deinit();
    const budget = cp.value.object.get("agent_budget").?.object;
    try testing.expectEqual(@as(i64, 24576), budget.get("context").?.integer);
    try testing.expectEqual(@as(i64, 12288), budget.get("output").?.integer);
    try testing.expectEqual(@as(i64, 6144), budget.get("compaction_reserve").?.integer);
    try testing.expect(cp.value.object.get("modality") == null);
    try testing.expectEqualStrings("mlx", cp.value.object.get("engines").?.array.items[0].string);
    var stub_tools = false;
    for ((cp.value.object.get("supported_parameters") orelse return error.TestMissingSupportedParameters).array.items) |p| stub_tools = stub_tools or std.mem.eql(u8, p.string, "tools");
    try testing.expect(stub_tools);
    try testing.expect(cp.value.object.get("reasoning_efforts") == null);
    try testing.expect(cp.value.object.get("reasoning_default") == null);

    try refreshStubs(a, io, reg);

    const image_json = try renderModelEntry(a, io, image, null);
    defer a.free(image_json);
    const ip = try std.json.parseFromSlice(std.json.Value, a, image_json, .{});
    defer ip.deinit();
    try testing.expect(ip.value.object.get("agent_budget") == null);
    try testing.expect(ip.value.object.get("supported_parameters") == null);
    try testing.expectEqualStrings("image", ip.value.object.get("modality").?.string);
    const engines = ip.value.object.get("engines").?.array.items;
    try testing.expectEqual(@as(usize, 1), engines.len);
    try testing.expectEqualStrings("mlx", engines[0].string);
}

// The bar: the stub advertises the ctx_size pin a load serves at, not the native max.
test "an unloaded stub with a ctx_size pin advertises the pin; model_max_tokens stays native" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "chat");
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/config.json", .data = "{\"model_type\":\"llama\",\"max_position_embeddings\":1048576}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/chat_template.jinja", .data = "{{ messages }}" });
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const chat_path = try std.fs.path.join(a, &.{ root, "chat" });
    defer a.free(chat_path);
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const chat = try reg.registerStubWithArch("chat", chat_path, 0, "llama");

    const pin = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"ctx_size\": 262144}}}}", .{chat_path});
    defer a.free(pin);
    const saved = request_model.g_model_aliases.settings;
    request_model.g_model_aliases.settings = try model_settings_mod.parse(a, pin);
    defer {
        request_model.g_model_aliases.settings.deinit();
        request_model.g_model_aliases.settings = saved;
    }

    try refreshStubs(a, io, reg);

    const json = try renderModelEntry(a, io, chat, null);
    defer a.free(json);
    const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer p.deinit();
    try testing.expectEqual(@as(i64, 262144), p.value.object.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 262144), p.value.object.get("max_model_len").?.integer);
    const meta = p.value.object.get("meta").?.object;
    try testing.expectEqual(@as(i64, 262144), meta.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 1048576), meta.get("model_max_tokens").?.integer);
    try testing.expectEqual(@as(i64, 262144), p.value.object.get("agent_budget").?.object.get("context").?.integer);
}

test "an unloaded stub with no pin advertises the launch --ctx-size" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "chat");
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/config.json", .data = "{\"model_type\":\"llama\",\"max_position_embeddings\":1048576}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat/chat_template.jinja", .data = "{{ messages }}" });
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const chat_path = try std.fs.path.join(a, &.{ root, "chat" });
    defer a.free(chat_path);
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const chat = try reg.registerStubWithArch("chat", chat_path, 0, "llama");

    const saved = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = saved;
    http_server.serverState().server_config.max_context_size = 262144;

    try refreshStubs(a, io, reg);

    const json = try renderModelEntry(a, io, chat, null);
    defer a.free(json);
    const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer p.deinit();
    try testing.expectEqual(@as(i64, 262144), p.value.object.get("context_length").?.integer);
    const meta = p.value.object.get("meta").?.object;
    try testing.expectEqual(@as(i64, 262144), meta.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 1048576), meta.get("model_max_tokens").?.integer);
    try testing.expectEqual(@as(i64, 262144), p.value.object.get("agent_budget").?.object.get("context").?.integer);
}

test "an unloaded llama.cpp GGUF shows the 8192 its engine opens with no --ctx-size, not its trained length" {
    if (@import("../engines/served.zig").table(.llama) == null) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = try engine_pick.buildHeader(a, &.{
        .{ .key = "general.architecture", .value = .{ .str = "llama" } },
        .{ .key = "llama.context_length", .value = .{ .u64_v = 131072 } },
    });
    defer a.free(header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = header });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStubWithArch("stub", path, 0, "gguf");
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, entry, null);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 8192), parsed.value.object.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 8192), parsed.value.object.get("agent_budget").?.object.get("context").?.integer);
}

test "one --ctx-size across two unloaded models: served on the larger, clamped on the smaller by name" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "big", "small" }, [_]u32{ 1048576, 131072 }) |d, max| {
        try tmp.dir.createDirPath(io, d);
        var name: [64]u8 = undefined;
        var cfg: [128]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/config.json", .{d}), .data = try std.fmt.bufPrint(&cfg, "{{\"model_type\":\"llama\",\"max_position_embeddings\":{d}}}", .{max}) });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/chat_template.jinja", .{d}), .data = "{{ messages }}" });
    }
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const big_path = try std.fs.path.join(a, &.{ root, "big" });
    defer a.free(big_path);
    const small_path = try std.fs.path.join(a, &.{ root, "small" });
    defer a.free(small_path);
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const big = try reg.registerStubWithArch("big", big_path, 0, "llama");
    const small = try reg.registerStubWithArch("small", small_path, 0, "llama");
    const saved = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = saved;
    http_server.serverState().server_config.max_context_size = 262144;
    try refreshStubs(a, io, reg);
    for ([_]*LoadedModel{ big, small }, [_]i64{ 262144, 131072 }) |e, want| {
        const json = try renderModelEntry(a, io, e, null);
        defer a.free(json);
        const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try testing.expectEqual(want, p.value.object.get("context_length").?.integer);
    }
}

test "an unloaded stub whose ctx_size is past the model's maximum shows no number, the refusal instead of the pin" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\",\"max_position_embeddings\":1048576}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    var root_buf: [512]u8 = undefined;
    const path = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const chat = try reg.registerStubWithArch("chat", path, 0, "llama");
    const pin = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"ctx_size\": 2000000}}}}", .{path});
    defer a.free(pin);
    const saved = request_model.g_model_aliases.settings;
    request_model.g_model_aliases.settings = try model_settings_mod.parse(a, pin);
    defer {
        request_model.g_model_aliases.settings.deinit();
        request_model.g_model_aliases.settings = saved;
    }
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, chat, null);
    defer a.free(json);
    const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer p.deinit();
    try testing.expect(p.value.object.get("context_length").? == .null);
    const meta = p.value.object.get("meta").?.object;
    try testing.expectEqualStrings("unservable", meta.get("context_state").?.string);
    try testing.expect(std.mem.indexOf(u8, meta.get("context_note").?.string, "2000000") != null);
}

test "the /v1/models render reads no pack under the registry lock; a row the off-lock pass has not reached is pending" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "chat");
    try tmp.dir.createDirPath(io, "late");
    for ([_][]const u8{ "chat", "late" }) |d| {
        var name: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/config.json", .{d}), .data = "{\"model_type\":\"llama\",\"max_position_embeddings\":24576}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}/chat_template.jinja", .{d}), .data = "{{ messages }}" });
    }
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const chat_path = try std.fs.path.join(a, &.{ root, "chat" });
    defer a.free(chat_path);
    const late_path = try std.fs.path.join(a, &.{ root, "late" });
    defer a.free(late_path);
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const chat = try reg.registerStubWithArch("chat", chat_path, 0, "llama");
    try refreshStubs(a, io, reg);
    const late = try reg.registerStubWithArch("late", late_path, 0, "llama");
    const stub_cache = @import("../registry/stub_cache.zig");
    const reads = stub_cache.readCount(io);
    const computed = served_stub.computedCount(io);
    reg.mutex.lockUncancelable(io);
    const json = try renderModelEntry(a, io, chat, null);
    defer a.free(json);
    const late_json = try renderModelEntry(a, io, late, null);
    defer a.free(late_json);
    reg.mutex.unlock(io);
    try testing.expectEqual(reads, stub_cache.readCount(io));
    try testing.expectEqual(computed, served_stub.computedCount(io));
    const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer p.deinit();
    try testing.expectEqual(@as(i64, 24576), p.value.object.get("context_length").?.integer);
    try testing.expectEqualStrings("decided", p.value.object.get("meta").?.object.get("context_state").?.string);
    const lp = try std.json.parseFromSlice(std.json.Value, a, late_json, .{});
    defer lp.deinit();
    try testing.expect(lp.value.object.get("agent_budget") == null);
}

test "readyCapsJson: embeddings alone, or beside any chat flags it is given" {
    const a = std.testing.allocator;
    // Encoder-only (BERT/EmbeddingGemma): embeddings, nothing else.
    var enc = try readyCapsJson(a, .{ .has_embedding = true });
    defer enc.deinit(a);
    try std.testing.expectEqualStrings("[\"embeddings\"]", enc.items);
    // The composer itself pairs any flags it is given.
    var both = try readyCapsJson(a, .{ .has_chat = true, .has_embedding = true });
    defer both.deinit(a);
    try std.testing.expect(std.mem.indexOf(u8, both.items, "\"chat\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, both.items, "\"embeddings\"") != null);
}

test "readyCapsJson: an audio tower on a text trunk advertises transcription" {
    const a = std.testing.allocator;
    var asr = try readyCapsJson(a, .{ .has_transcription = true });
    defer asr.deinit(a);
    try std.testing.expectEqualStrings("[\"transcription\"]", asr.items);
    var aligner = try readyCapsJson(a, .{ .has_alignment = true });
    defer aligner.deinit(a);
    try std.testing.expectEqualStrings("[\"alignment\"]", aligner.items);
}

test "readyCapsJson: every resident media engine surfaces its capability (mesh -> 3d)" {
    const a = std.testing.allocator;

    // A ready 3D shape model (no chat template, no encoder) must advertise
    // "3d" — the stub path already did; the READY path shipped without the
    // mesh arm and rendered [] (live, test_3d_gen.sh check 1).
    var mesh = try readyCapsJson(a, .{ .has_mesh_engine = true });
    defer mesh.deinit(a);
    try std.testing.expectEqualStrings("[\"3d\"]", mesh.items);

    // The other three engine slots keep their existing capability names.
    var img = try readyCapsJson(a, .{ .has_image_engine = true });
    defer img.deinit(a);
    try std.testing.expectEqualStrings("[\"image\"]", img.items);
    var aud = try readyCapsJson(a, .{ .has_audio_engine = true });
    defer aud.deinit(a);
    try std.testing.expectEqualStrings("[\"audio\"]", aud.items);
    // A music-backend audio engine advertises "music" ADDITIVELY beside "audio".
    var mus = try readyCapsJson(a, .{ .has_audio_engine = true, .has_music_backend = true });
    defer mus.deinit(a);
    try std.testing.expectEqualStrings("[\"audio\",\"music\"]", mus.items);
    var vid = try readyCapsJson(a, .{ .has_video_engine = true });
    defer vid.deinit(a);
    try std.testing.expectEqualStrings("[\"video\"]", vid.items);

    // Chat-class flags are unaffected by the media arms.
    var chat = try readyCapsJson(a, .{ .has_chat = true, .has_reasoning = true });
    defer chat.deinit(a);
    try std.testing.expectEqualStrings(
        "[\"chat\",\"tool_use\",\"streaming\",\"reasoning\",\"json_schema\"]",
        chat.items,
    );
}

test "a loaded decoder embedding model advertises embeddings only, template or not" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = model_mod.ModelConfig{ .model_type = "qwen3", .max_position_embeddings = 32768, .pooling_mode = .last_token };
    var chat_config = chat_mod.ChatConfig{ .chat_template = "{% if enable_thinking %}<think>{% endif %}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var ready = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "Qwen3-Embedding-0.6B", .path = "", .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0) });
    const json = try renderModelEntry(a, io, &ready, null);
    defer a.free(json);
    const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer p.deinit();
    const caps = p.value.object.get("capabilities").?.array.items;
    try testing.expectEqual(@as(usize, 1), caps.len);
    try testing.expectEqualStrings("embeddings", caps[0].string);
}

test "an unloaded decoder embedding stub advertises embeddings only" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // The name rule (a folder, or a hub-cache snapshot's repo), a `1_Pooling` sidecar, an explicit `pooling_mode`:
    // each beside a chat template.
    const Case = struct { dir: []const u8, config: []const u8, sidecar: bool };
    const cases = [_]Case{
        .{ .dir = "Qwen3-Embedding-0.6B", .config = "{\"model_type\":\"qwen3\",\"max_position_embeddings\":32768}", .sidecar = false },
        .{ .dir = "models--mlx-community--Qwen3-Embedding-0.6B-4bit-DWQ/snapshots/0123456789abcdef0123456789abcdef01234567", .config = "{\"model_type\":\"qwen3\",\"max_position_embeddings\":32768}", .sidecar = false },
        .{ .dir = "my-pack", .config = "{\"model_type\":\"qwen3\",\"max_position_embeddings\":32768}", .sidecar = true },
        .{ .dir = "other-pack", .config = "{\"model_type\":\"qwen3\",\"max_position_embeddings\":32768,\"pooling_mode\":\"last_token\"}", .sidecar = false },
    };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    for (cases) |c| {
        try tmp.dir.createDirPath(io, c.dir);
        var sub: [192]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sub, "{s}/config.json", .{c.dir}), .data = c.config });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sub, "{s}/chat_template.jinja", .{c.dir}), .data = "{{ messages }}" });
        if (c.sidecar) {
            try tmp.dir.createDirPath(io, try std.fmt.bufPrint(&sub, "{s}/1_Pooling", .{c.dir}));
            try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sub, "{s}/1_Pooling/config.json", .{c.dir}), .data = "{\"pooling_mode_lasttoken\":true}" });
        }
        const path = try std.fs.path.join(a, &.{ root, c.dir });
        defer a.free(path);
        const entry = try reg.registerStubWithArch(c.dir, path, 0, "qwen3");
        try refreshStubs(a, io, reg);

        const json = try renderModelEntry(a, io, entry, null);
        defer a.free(json);
        const p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        const caps = p.value.object.get("capabilities").?.array.items;
        try testing.expectEqual(@as(usize, 1), caps.len);
        try testing.expectEqualStrings("embeddings", caps[0].string);
    }
}

/// The row advertises tools but nothing an engine without a grammar or a tool gate would refuse.
fn expectUnstructured(a: std.mem.Allocator, json: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(a);
    for (parsed.value.object.get("capabilities").?.array.items) |v| try names.append(a, v.string);
    for (parsed.value.object.get("supported_parameters").?.array.items) |v| try names.append(a, v.string);
    for ([_][]const u8{ "tool_use", "tools" }) |want| for (names.items) |n| {
        if (std.mem.eql(u8, n, want)) break;
    } else return error.TestExpectedParameter;
    for ([_][]const u8{ "json_schema", "response_format", "structured_outputs", "tool_choice" }) |gone|
        for (names.items) |n| try testing.expect(!std.mem.eql(u8, n, gone));
}

test "Sushi NemoChonk and HY4.1 keep their pack dimensions and MoE flag when ready" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const Case = struct { arch: []const u8, file: []const u8, data: []const u8, blocks: u32 };
    for ([_]Case{
        .{ .arch = "mistral_large5", .file = "params.json", .data = @embedFile("../../fixtures/model-configs/nemochonk.json"), .blocks = 40 },
        .{ .arch = "hy_v4_flash", .file = "config.json", .blocks = 42, .data =
        \\{"model_type":"hy_v4_flash","text_config":{"model_type":"hy_v4_flash","hidden_size":3072,"num_hidden_layers":42,"n_routed_experts":512,"num_experts_per_tok":16,"vocab_size":120832}}
        },
    }) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = c.file, .data = c.data });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try tmp.dir.realPath(io, &buf)];
        const stub = stubMeta(io, a, path);
        try testing.expect(stub.found and stub.is_moe);
        try testing.expectEqual(@as(u32, 3072), stub.hidden_size);
        try testing.expectEqual(c.blocks, stub.num_hidden_layers);
        var config = try model_mod.parseConfigLegacy(io, a, path);
        defer config.deinit(a);
        var table = @import("../../testing/fake_engine.zig").own_thread;
        var engine: served.Served = undefined;
        engine.table = &table;
        engine.kind = .sushi;
        engine.info.caps = .{ .batches = true };
        var chat_config = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
        var entry = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = path, .arch_hint = c.arch, .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0), .engine = &engine });
        const reads = @import("../registry/stub_cache.zig").readCount;
        const before = reads(io);
        const json = try renderModelEntry(a, io, &entry, null);
        defer a.free(json);
        try testing.expectEqual(before, reads(io));
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const meta = parsed.value.object.get("meta").?.object;
        try testing.expectEqualStrings("sushi", meta.get("engine").?.string);
        try testing.expectEqual(@as(i64, 3072), meta.get("hidden_size").?.integer);
        try testing.expectEqual(@as(i64, c.blocks), meta.get("num_layers").?.integer);
        try testing.expect(meta.get("is_moe").?.bool);
    }
}

test "a model on an engine without a grammar or tool gate advertises neither" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var table = @import("../../testing/fake_engine.zig").own_thread;
    var splash: @import("../engines/served.zig").Served = undefined;
    splash.table = &table;
    splash.kind = .splash;
    splash.info.caps = .{ .batches = true };
    var config = model_mod.ModelConfig{ .model_type = "qwen3_5", .max_position_embeddings = 32768 };
    var chat_config = chat_mod.ChatConfig{ .chat_template = "{{ messages }}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var ready = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = "", .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0), .engine = &splash });
    const json = try renderModelEntry(a, io, &ready, null);
    defer a.free(json);
    try expectUnstructured(a, json);
    // The row says what KV Splash holds: INT8, or what the model's own setting asked for.
    try testing.expect(std.mem.indexOf(u8, json, "\"kv_quant\":\"8\"") != null);
    config.kv_quant_override = .dense;
    const bf16 = try renderModelEntry(a, io, &ready, null);
    defer a.free(bf16);
    try testing.expect(std.mem.indexOf(u8, bf16, "\"kv_quant\":\"off\"") != null);
}

test "an unloaded Sushi pack offers tools without forced calls or structured output" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const state = @import("../engines/sushi.zig").process.get();
    state.mu.lock();
    const saved_tried = state.tried;
    const saved_table = state.table;
    state.tried = true;
    state.table = &@import("../../testing/fake_engine.zig").own_thread;
    state.mu.unlock();
    defer {
        state.mu.lock();
        state.tried = saved_tried;
        state.table = saved_table;
        state.mu.unlock();
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"a_new_type\",\"expert_quant\":{\"format\":\"stq\"},\"x\":\"fake\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const stub = try reg.entryForDir("m", path, true);
    try testing.expectEqualStrings("a_new_type", stub.arch_hint);
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, stub, null);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"engine\":\"sushi\"") != null);
    try expectUnstructured(a, json);
}

test "unloaded Splash prediction follows an external draft appearing and disappearing" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "target");
    try tmp.dir.writeFile(io, .{ .sub_path = "target/config.json", .data =
        \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_experts":256,"vocab_size":248320}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "target/chat_template.jinja", .data = "{{ messages }}" });
    const draft = "incoai/Qwen4-35B-A3B-DFlash2";
    try tmp.dir.createDirPath(io, draft);
    try tmp.dir.writeFile(io, .{ .sub_path = draft ++ "/config.json", .data = "{}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try a.dupeSentinel(u8, buf[0..try tmp.dir.realPath(io, &buf)], 0);
    defer a.free(root);
    const path = try std.fs.path.join(a, &.{ root, "target" });
    defer a.free(path);
    const env = @import("../../env.zig");
    const home = env.override(.HOME, root.ptr);
    defer home.restore();
    const hub = env.override(.HF_HUB_CACHE, root.ptr);
    defer hub.restore();
    const device = &@import("../../engines/splash/families.zig").process.get().device;
    const saved = device.load(.acquire);
    defer device.store(saved, .release);
    device.store(.served, .release);
    const launch = http_server.launch();
    const original = launch.*;
    defer launch.* = original;
    launch.* = .{ .model_roots_len = 1 };
    launch.model_roots_buf[0] = root;

    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("q4", path, 0, "qwen4_moe");
    for ([_]bool{ false, true, false }, 0..) |present, i| {
        if (present) {
            try tmp.dir.writeFile(io, .{ .sub_path = draft ++ "/model.safetensors", .data = "x" });
        } else if (i != 0) {
            try tmp.dir.deleteFile(io, draft ++ "/model.safetensors");
        }
        try refreshStubs(a, io, reg);
        const json = try renderModelEntry(a, io, stub, null);
        defer a.free(json);
        try testing.expectEqual(!present, std.mem.indexOf(u8, json, "\"splash_draft\"") != null);
        if (present) try expectUnstructured(a, json) else try testing.expect(std.mem.indexOf(u8, json, "\"json_schema\"") != null);
        try testing.expectEqual(present, std.mem.indexOf(u8, json, "\"splash\"") != null);
        // Simulate a load resolving its context and then being evicted. On the next pass the same
        // path and settings will select a different runtime, so this context no longer applies.
        try testing.expect(std.mem.indexOf(u8, json, "\"context_length\":12345") == null);
        stub.served = served_stub.peek(io, path).?.record;
        stub.served.state = .decided;
        stub.served.tokens = 12345;
        const computed = served_stub.computedCount(io);
        try refreshStubs(a, io, reg);
        try testing.expectEqual(computed, served_stub.computedCount(io));
    }
}

test "an unloaded pack Splash would take advertises neither structured output nor a tool gate" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const device = &@import("../../engines/splash/families.zig").process.get().device;
    const saved = device.load(.acquire);
    defer device.store(saved, .release);
    device.store(.served, .release);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\",\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_experts\":256,\"vocab_size\":248320}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    try tmp.dir.createDirPath(io, "drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter/model.safetensors", .data = "x" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("m", path, 0, "qwen3_5_moe");
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, stub, null);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"splash\"") != null);
    try expectUnstructured(a, json);
}

test "readyHasChat: embedded-engine GGUF without a chat template still advertises chat" {
    const t = std.testing;
    // MLX model with a template — chat.
    try t.expect(readyHasChat(false, 1234, false));
    // Encoder-only never chats, template or not.
    try t.expect(!readyHasChat(true, 1234, false));
    try t.expect(!readyHasChat(true, 0, true));
    // The live bug: a loaded DSV4-Flash GGUF ships no
    // chat_template in its header (fallback formatting serves chat fine), but
    // the ready path gated "chat" on template presence — the peer advertised
    // capabilities:[] and LAN clients hid the model ("No models yet" in the
    // tray while actively chatting on it). The unloaded GGUF stub path
    // already advertises the chat set; loaded must not advertise LESS.
    try t.expect(readyHasChat(false, 0, true));
    // Templateless pure-MLX entry keeps the existing conservative behavior.
    try t.expect(!readyHasChat(false, 0, false));
}

test "modelEngineName: native dsv4 reports mlx, embedded engines report themselves" {
    // Loaded entries: the attached engine pointer decides.
    try testing.expectEqualStrings("llama", modelEngineName(.llama, false, "/m/qwen.gguf", ""));
    try testing.expectEqualStrings("ane", modelEngineName(.ane, false, "/m/Qwen3.8-27B-MLX-Serve-4bit", "qwen3_5"));
    // A GGUF on the MLX path (src/sdk/quant/gguf) is its own engine: the app
    // reads "gguf" as llama.cpp.
    try testing.expectEqualStrings("mlx-gguf", modelEngineName(null, true, "/m/qwen.gguf", ""));
    // NATIVE deepseek_v4 (safetensors dir).
    try testing.expectEqualStrings("mlx", modelEngineName(null, false, "/m/ddalcu/DeepSeek-V4-Flash-MLX-Serve", "deepseek_v4"));
    // Unloaded GGUF stubs: engine undetermined until the header is read.
    try testing.expectEqualStrings("gguf", modelEngineName(null, false, "/m/x.gguf", ""));
    try testing.expectEqualStrings("gguf", modelEngineName(null, false, "/m/dir", "gguf"));
    try testing.expectEqualStrings("mlx", modelEngineName(null, false, "/m/gemma-4-12b", "gemma4"));
}

test "isLoadedMlxGguf: a ready external folder retains its launch route without changing architecture" {
    const a = testing.allocator;
    var config = model_mod.ModelConfig{ .model_type = "qwen4_exp", .quant_mode = .affine };
    var chat = chat_mod.ChatConfig{ .chat_template = "t", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var entry = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = "pack", .state = .ready, .config = &config, .chat_config = &chat, .refcount = std.atomic.Value(u32).init(0) });
    entry.mlx_gguf_claim = true; // A capability probe alone is not the launch route.
    for ([_]bool{ false, true }) |launched| {
        entry.launch_mlx_gguf = launched;
        const row = try renderModelEntry(a, testing.io, &entry, null);
        defer a.free(row);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
        defer parsed.deinit();
        const meta = parsed.value.object.get("meta").?.object;
        try testing.expectEqualStrings(if (launched) "mlx-gguf" else "mlx", meta.get("engine").?.string);
        try testing.expectEqualStrings("qwen4_exp", meta.get("architecture").?.string);
    }
}

test "isLoadedMlxGguf: affine-repacked GGUF (qwen4_exp) on MLX still reports mlx-gguf" {
    // Loaded on MLX with quant_mode == .affine (e.g. Qwen4 GGUF).
    try testing.expect(isLoadedMlxGguf(null, .affine, "/m/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", "gguf", false));
    try testing.expect(isLoadedMlxGguf(null, .affine, "/m/Qwen4-35B-A3B-GGUF", "gguf", false));
    try testing.expectEqualStrings(
        "mlx-gguf",
        modelEngineName(null, isLoadedMlxGguf(null, .affine, "/m/Qwen4-35B-A3B-UD-Q8_K_XL.gguf", "gguf", false), "/m/Qwen4-35B-A3B-UD-Q8_K_XL.gguf", "gguf"),
    );
    // A forced llama reload takes precedence over the original MLX launch.
    try testing.expect(!isLoadedMlxGguf(.llama, .affine, "/m/pack", "", true));
    // Loaded on llama.cpp: never mlx-gguf.
    try testing.expect(!isLoadedMlxGguf(.llama, .affine, "/m/Qwen4-35B-A3B-UD-Q8_K_XL.gguf", "gguf", false));
    // Native MLX safetensors dir: never mlx-gguf.
    try testing.expect(!isLoadedMlxGguf(null, .affine, "/m/Qwen3.8-27B-MLX-Serve-6bit", "qwen3_5", false));
}

test "supported_parameters: a loaded chat row lists tools and, when it thinks, reasoning_effort; an encoder row omits it" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const params = struct {
        fn of(alloc: std.mem.Allocator, runtime_io: std.Io, entry: *LoadedModel, want: []const []const u8, absent: []const []const u8) !void {
            const json = try renderModelEntry(alloc, runtime_io, entry, null);
            defer alloc.free(json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
            defer parsed.deinit();
            const row = parsed.value.object;
            if (want.len == 0) return testing.expect(row.get("supported_parameters") == null);
            const got = (row.get("supported_parameters") orelse return error.TestMissingSupportedParameters).array.items;
            for (want) |w| {
                for (got) |g| {
                    if (std.mem.eql(u8, g.string, w)) break;
                } else return error.TestExpectedParameter;
            }
            for (absent) |x| for (got) |g| try testing.expect(!std.mem.eql(u8, g.string, x));
        }
    }.of;

    var config = model_mod.ModelConfig{ .model_type = "qwen3_5", .max_position_embeddings = 32768 };
    var chat_config = chat_mod.ChatConfig{ .chat_template = "{% if enable_thinking %}<think>{% endif %}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var ready = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = "", .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0) });
    try params(a, io, &ready, &.{ "tools", "tool_choice", "response_format", "structured_outputs", "reasoning_effort", "temperature", "max_tokens" }, &.{});
    chat_config.chat_template = "{{ messages }}";
    try params(a, io, &ready, &.{ "tools", "tool_choice", "temperature" }, &.{"reasoning_effort"});
    config.is_encoder_only = true;
    try params(a, io, &ready, &.{}, &.{});
}

test "model queue: only the limited entry advertises a cap, loaded or not" {
    const a = testing.allocator;
    const cache = &request_model.g_model_aliases;
    const saved = cache.settings;
    cache.settings = try model_settings_mod.parse(a,
        \\{"/packs/speech/":{"max_concurrent":16},"/packs/chat":{"queue":1}}
    );
    defer {
        cache.settings.deinit();
        cache.settings = saved;
    }
    var config = model_mod.ModelConfig{ .model_type = "llama" };
    var chat = chat_mod.ChatConfig{ .chat_template = "t", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var entry = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "speech", .path = "/packs/chat", .state = .unloaded, .config = &config, .chat_config = &chat, .refcount = std.atomic.Value(u32).init(0) });
    const baseline = try renderModelEntry(a, testing.io, &entry, null);
    defer a.free(baseline);
    try testing.expect(std.mem.indexOf(u8, baseline, "max_concurrent") == null);
    entry.path = "/link";
    entry.real_path = "/packs/speech";
    for ([_]bool{ false, true }) |loaded| {
        if (loaded) entry.state = .ready;
        const row = try renderModelEntry(a, testing.io, &entry, null);
        defer a.free(row);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, row, .{});
        defer parsed.deinit();
        const meta = parsed.value.object.get("meta").?.object;
        try testing.expect(meta.contains("max_concurrent"));
        try testing.expectEqual(16, meta.get("max_concurrent").?.integer);
    }
}

test "reasoning efforts: a loaded thinking row lists its distinct levels and the resolved default (issue #1852)" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fields = struct {
        fn of(alloc: std.mem.Allocator, runtime_io: std.Io, entry: *LoadedModel, want_efforts: ?[]const []const u8, want_default: ?[]const u8) !void {
            const json = try renderModelEntry(alloc, runtime_io, entry, null);
            defer alloc.free(json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
            defer parsed.deinit();
            const row = parsed.value.object;
            const efforts = row.get("reasoning_efforts") orelse {
                try testing.expect(want_efforts == null);
                try testing.expect(row.get("reasoning_default") == null);
                return;
            };
            const got = efforts.array.items;
            try testing.expectEqual(want_efforts.?.len, got.len);
            for (want_efforts.?, got) |w, g| try testing.expectEqualStrings(w, g.string);
            try testing.expectEqualStrings(want_default.?, row.get("reasoning_default").?.string);
        }
    }.of;

    // The default resolve reads the global generation-settings file too: keep it out of this test.
    const saved_gen = @import("sampling.zig").g_generation_settings.settings;
    @import("sampling.zig").g_generation_settings.settings = .{};
    defer {
        @import("sampling.zig").g_generation_settings.settings.deinit();
        @import("sampling.zig").g_generation_settings.settings = saved_gen;
    }

    var config = model_mod.ModelConfig{ .model_type = "qwen3_5", .max_position_embeddings = 32768, .gen_enable_thinking = true };
    var chat_config = chat_mod.ChatConfig{ .chat_template = "{{ messages }}<think>{% set e = reasoning_effort|default('xhigh') %}", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var ready = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = "/m/x", .state = .ready, .config = &config, .chat_config = &chat_config, .refcount = std.atomic.Value(u32).init(0) });

    // Qwen3.8's vocabulary: high/xhigh/max collapse to xhigh; our omitted-effort default is low.
    try fields(a, io, &ready, &.{ "low", "medium", "xhigh" }, "low");

    // A thinking-off default emits the client's off word, "none" (not the family's
    // "off" — sending that back would resolve thinking on).
    chat_config.chat_template = "{{ messages }}<think>['xhigh', 'high', 'low', 'off']";
    config.gen_enable_thinking = false;
    try fields(a, io, &ready, &.{ "low", "high", "xhigh" }, "none");
    config.gen_enable_thinking = true;
    try fields(a, io, &ready, &.{ "low", "high", "xhigh" }, "high");

    // A configured effort rule is the level a bare request renders — the request path's
    // resolveChatThinking reads the same profile.
    chat_config.chat_template = "{{ messages }}<think>{% set e = reasoning_effort|default('xhigh') %}";
    {
        const pin =
            \\{"/m/x": {"generation_defaults": {"reasoning_effort": {"value": "high"}}}}
        ;
        const saved = request_model.g_model_aliases.settings;
        request_model.g_model_aliases.settings = try model_settings_mod.parse(a, pin);
        defer {
            request_model.g_model_aliases.settings.deinit();
            request_model.g_model_aliases.settings = saved;
        }
        try fields(a, io, &ready, &.{ "low", "medium", "xhigh" }, "xhigh");
    }

    // A thinking template that never reads `reasoning_effort` (Gemma 4, Qwen3.5) takes no level.
    chat_config.chat_template = "{{ messages }}{% if enable_thinking %}<think>{% endif %}";
    try fields(a, io, &ready, null, null);

    // A non-thinking chat row omits both fields; an encoder row too.
    chat_config.chat_template = "{{ messages }}";
    try fields(a, io, &ready, null, null);
    config.is_encoder_only = true;
    try fields(a, io, &ready, null, null);
}

test "an unloaded Nemotron Transcribe pack lists transcription beside its chat set" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"nemo_speechlm\",\"llm_config\":{\"model_type\":\"nemotron_h\",\"hidden_size\":64,\"num_hidden_layers\":2}}" });
    var path_buf: [512]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try model_registry_mod.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("nemo", path, 0);
    try refreshStubs(a, io, reg);
    const json = try renderModelEntry(a, io, entry, null);
    defer a.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"capabilities\":[\"chat\",\"tool_use\",\"streaming\",\"json_schema\",\"transcription\"]") != null);
}

test "reasoning metadata: ready and unloaded rows report distinct levels and the effective default" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const tpl = @embedFile("../../fixtures/qwen38_chat_template.jinja");
    const Check = struct {
        fn row(alloc: std.mem.Allocator, runtime_io: std.Io, entry: *LoadedModel, want: []const []const u8, default: ?[]const u8) !void {
            const json = try renderModelEntry(alloc, runtime_io, entry, null);
            defer alloc.free(json);
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
            defer parsed.deinit();
            const obj = parsed.value.object;
            if (want.len == 0) {
                try testing.expect(obj.get("reasoning_efforts") == null);
            } else {
                const levels = (obj.get("reasoning_efforts") orelse return error.TestMissingReasoningEfforts).array.items;
                try testing.expectEqual(want.len, levels.len);
                for (want, levels) |w, v| try testing.expectEqualStrings(w, v.string);
            }
            if (default) |d| {
                try testing.expectEqualStrings(d, (obj.get("reasoning_default") orelse return error.TestMissingReasoningDefault).string);
            } else try testing.expect(obj.get("reasoning_default") == null);
        }
    };
    const saved_gen = @import("sampling.zig").g_generation_settings.settings;
    @import("sampling.zig").g_generation_settings.settings = .{};
    defer {
        @import("sampling.zig").g_generation_settings.settings.deinit();
        @import("sampling.zig").g_generation_settings.settings = saved_gen;
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\",\"max_position_embeddings\":32768}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = tpl });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{\"default_chat_template_kwargs\":{\"enable_thinking\":true}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const reg = try ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("m", path, 0, "qwen3_5");
    try refreshStubs(a, io, reg);

    var cfg = model_mod.ModelConfig{ .model_type = "qwen3_5", .max_position_embeddings = 32768, .gen_enable_thinking = true };
    var chat_cfg = chat_mod.ChatConfig{ .chat_template = tpl, .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    var ready = std.mem.zeroInit(LoadedModel, .{ .allocator = a, .id = "m", .path = path, .state = .ready, .config = &cfg, .chat_config = &chat_cfg, .refcount = std.atomic.Value(u32).init(0) });
    const levels = &.{ "low", "medium", "xhigh" };
    try Check.row(a, io, &ready, levels, "low");
    try Check.row(a, io, stub, levels, "low");
    try tmp.dir.deleteFile(io, "generation_config.json");
    try refreshStubs(a, io, reg);
    try Check.row(a, io, stub, levels, null);
    cfg.gen_enable_thinking = false;
    try Check.row(a, io, &ready, levels, "none");
    cfg.gen_enable_thinking = true;

    const rules = try std.fmt.allocPrint(a, "{{\"{s}\": {{\"generation_defaults\": {{\"reasoning_effort\": {{\"value\": \"high\"}}}}}}}}", .{path});
    defer a.free(rules);
    const saved = request_model.g_model_aliases.settings;
    request_model.g_model_aliases.settings = try model_settings_mod.parse(a, rules);
    defer {
        request_model.g_model_aliases.settings.deinit();
        request_model.g_model_aliases.settings = saved;
    }
    try Check.row(a, io, &ready, levels, "xhigh");
    try Check.row(a, io, stub, levels, "xhigh");
    chat_cfg.chat_template = @embedFile("../../fixtures/inkling2_chat_template.jinja");
    try Check.row(a, io, &ready, &.{ "minimal", "low", "medium", "high", "max" }, "high");
    chat_cfg.chat_template = "{{ messages }}";
    try Check.row(a, io, &ready, &.{}, null);
    chat_cfg.chat_template = tpl;
    cfg.is_encoder_only = true;
    try Check.row(a, io, &ready, &.{}, null);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "[]" });
    try refreshStubs(a, io, reg);
    try Check.row(a, io, stub, &.{}, null);
}
