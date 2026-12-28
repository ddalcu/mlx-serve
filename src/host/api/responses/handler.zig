//! extractResponseId, extractCompletedStatus; get/delete/compact, handleResponsesInner

const auth = @import("../../http/auth.zig");
const std = @import("std");
const ablation = @import("../ablation.zig");
const schema_check = @import("../schema_check.zig");
const request_mod = @import("../../../sdk/request/request.zig");
const chat_mod = @import("../../chat/chat.zig");
const rp_mod = @import("../../../sdk/grammar/protocol.zig");
const log = @import("../../../sdk/util/log.zig");
const responses_mod = @import("model.zig");
const pld_index = @import("../../../sdk/spec/pld_index.zig");
const mlx_engine = @import("../../engines/mlx.zig");
const model_registry_mod = @import("../../registry/registry.zig");
const LoadedModel = model_registry_mod.LoadedModel;
const io_util = @import("../../../sdk/util/io_util.zig");
const nowSecs = io_util.nowSecs;
const Stopwatch = io_util.Stopwatch;
const testing = std.testing;
const http_server = @import("../../http/server.zig");

const Conn = @import("../../http/conn.zig").Conn;
const spec_gate_threshold = @import("../request_options.zig").spec_gate_threshold;
const recallGateExempts = @import("../request_options.zig").recallGateExempts;
const resolveKvAttnFlags = @import("../request_options.zig").resolveKvAttnFlags;
const parseKvAttnExplicit = @import("../request_options.zig").parseKvAttnExplicit;
const resolveSampling = @import("../sampling.zig").resolveSampling;
const parseSuppressCjk = @import("../sampling.zig").parseSuppressCjk;
const generationMaxTokens = @import("../sampling.zig").generationMaxTokens;
const requestProfile = @import("../sampling.zig").requestProfile;
const defaultEnableMtp = @import("../request_options.zig").defaultEnableMtp;
const dsv4DraftStages = @import("../request_options.zig").dsv4DraftStages;
const mtpCapable = @import("../request_options.zig").mtpCapable;
const admitMtpForCtx = @import("../request_options.zig").admitMtpForCtx;
const getTimeoutNs = @import("../../http/server.zig").getTimeoutNs;
const Utf8Carry = @import("../tokenize.zig").Utf8Carry;
const armThinkBound = @import("../../chat/reasoning/request.zig").armThinkBound;
const armToolForce = @import("../../chat/reasoning/request.zig").armToolForce;
const armToolNameWindow = @import("../../chat/reasoning/request.zig").armToolNameWindow;
const promptOpensMuseHeader = @import("../../chat/reasoning/request.zig").promptOpensMuseHeader;
const resolveReasoningProtocol = @import("../../chat/reasoning/request.zig").resolveReasoningProtocol;
const DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS = @import("store.zig").DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS;
const omittedMaxTokensDefault = @import("../sampling.zig").omittedMaxTokensDefault;
const resolveRequestMaxTokens = @import("../sampling.zig").resolveRequestMaxTokens;
const parseRequestSeed = @import("../sampling.zig").parseRequestSeed;
const clampJsonI32 = @import("../sampling.zig").clampJsonI32;
const shouldParseToolCalls = @import("../../chat/tools/pipeline.zig").shouldParseToolCalls;
const parseToolCallsFromSplit = @import("../../chat/tools/pipeline.zig").parseToolCallsFromSplit;
const getOrInitResponseStore = @import("store.zig").getOrInitResponseStore;
const getEffectiveContextLength = @import("../admission.zig").getEffectiveContextLength;
const sendGenerationError = @import("../../http/errors.zig").sendGenerationError;
const checkAttentionMemory = @import("../admission.zig").checkAttentionMemory;
const clampMaxTokens = @import("../sampling.zig").clampMaxTokens;
const mediaRejectReason = @import("../media_gate.zig").mediaRejectReason;
const dropMedia = @import("../media_gate.zig").dropMedia;
const encodeText = @import("../tokenize.zig").encodeText;
const defaultReasoningBudget = @import("../../chat/reasoning/request.zig").defaultReasoningBudget;
const forcedReasoningBudget = @import("../../chat/reasoning/request.zig").forcedReasoningBudget;
const reasoningEffortFromWord = @import("../../chat/reasoning/request.zig").reasoningEffortFromWord;
const resolveThinking = @import("../../chat/reasoning/request.zig").resolveThinking;
const schemaMasksThinking = @import("../../chat/reasoning/request.zig").schemaMasksThinking;
const resolveReasoningPolicy = @import("../../chat/reasoning/request.zig").resolveReasoningPolicy;
const splitFromStreamGate = @import("../../chat/reasoning/request.zig").splitFromStreamGate;
const splitNonStreamResponse = @import("../../chat/reasoning/request.zig").splitNonStreamResponse;
const StopWatch = @import("../../chat/reasoning/request.zig").StopWatch;
const SplitResponse = @import("../../chat/reasoning/request.zig").SplitResponse;
const requestCacheKey = @import("../request_text.zig").requestCacheKey;
const echoModelName = @import("../request_text.zig").echoModelName;
const requestPld = @import("../request_options.zig").requestPld;
const nonStreamingViaScheduler = @import("../submit.zig").nonStreamingViaScheduler;
const emitConstrainedResponses = @import("../chat_completions.zig").emitConstrainedResponses;
const StreamingTokenStream = @import("../chat_stream.zig").StreamingTokenStream;
const requestEnableDrafter = @import("../request_options.zig").requestEnableDrafter;
const requestHasCompany = @import("../request_options.zig").requestHasCompany;
const requestSpecModes = @import("../request_options.zig").requestSpecModes;
const pickStreamMode = @import("../request_options.zig").pickStreamMode;
const sendResponse = @import("../../http/respond.zig").sendResponse;
const SSE_ALLOW_HEADERS_DEFAULT = @import("../../http/respond.zig").SSE_ALLOW_HEADERS_DEFAULT;
const sendSseHeaders = @import("../../http/respond.zig").sendSseHeaders;
const logHttpSseData = @import("../../http/respond.zig").logHttpSseData;
const countRejected = @import("../../http/errors.zig").countRejected;
const contextOverflowMessage = @import("../../http/errors.zig").contextOverflowMessage;
const sendErrorResponse = @import("../../http/errors.zig").sendErrorResponse;
const cachedFormatChat = @import("../format.zig").cachedFormatChat;
const jsonEscape = @import("../format.zig").jsonEscape;
const formatTimingsObject = @import("../format.zig").formatTimingsObject;
const parseKvQuantOverride = @import("../sampling.zig").parseKvQuantOverride;
const MultimodalPrompt = @import("../../media/encode.zig").MultimodalPrompt;
const lmAcceptsMedia = @import("../../media/encode.zig").lmAcceptsMedia;
const prepareMultimodalPrompt = @import("../../media/encode.zig").prepareMultimodalPrompt;
const multimodalFailure = @import("../../media/encode.zig").multimodalFailure;
const visionPreprocFor = @import("../../media/prepare.zig").visionPreprocFor;
const appendImageUrlContent = @import("../../media/request_media.zig").appendImageUrlContent;
const IMAGE_DECODE_REJECT = @import("../../media/request_media.zig").IMAGE_DECODE_REJECT;
const sendStreamKeepalive = @import("../../http/sse.zig").sendStreamKeepalive;
const beatStreamKeepalive = @import("../../http/sse.zig").beatStreamKeepalive;
const sendResponsesEvent = @import("events.zig").sendResponsesEvent;
const renderResponsesToolsEcho = @import("envelope.zig").renderResponsesToolsEcho;
const renderResponsesToolChoiceEcho = @import("envelope.zig").renderResponsesToolChoiceEcho;
const renderResponsesTextEcho = @import("envelope.zig").renderResponsesTextEcho;
const renderResponsesReasoningEcho = @import("envelope.zig").renderResponsesReasoningEcho;
const renderResponsesMetadataEcho = @import("envelope.zig").renderResponsesMetadataEcho;
const ResponseEcho = @import("envelope.zig").ResponseEcho;
const buildResponsesEnvelope = @import("envelope.zig").buildResponsesEnvelope;
const emitResponsesReasoningStart = @import("envelope.zig").emitResponsesReasoningStart;
const emitResponsesReasoningDelta = @import("envelope.zig").emitResponsesReasoningDelta;
const emitResponsesReasoningEnd = @import("envelope.zig").emitResponsesReasoningEnd;
const emitResponsesReasoningEvents = @import("envelope.zig").emitResponsesReasoningEvents;
const emitResponsesCallEvents = @import("envelope.zig").emitResponsesCallEvents;
const emitResponsesMessageStart = @import("envelope.zig").emitResponsesMessageStart;
const emitResponsesMessageDelta = @import("envelope.zig").emitResponsesMessageDelta;
const emitResponsesMessageEnd = @import("envelope.zig").emitResponsesMessageEnd;
const emitResponsesMessageEvents = @import("envelope.zig").emitResponsesMessageEvents;
const storeResponse = @import("envelope.zig").storeResponse;

/// Pull the value of the first `"id":"resp_..."` field out of a JSON
/// payload. Returns an owned copy or null. Used by `WsBridge.sendText` to
/// learn the response id without parsing the whole envelope.
pub fn extractResponseId(allocator: std.mem.Allocator, data: []const u8) ?[]u8 {
    const needle = "\"id\":\"resp_";
    const start = std.mem.indexOf(u8, data, needle) orelse return null;
    const v_start = start + "\"id\":\"".len;
    const v_end = std.mem.indexOfScalarPos(u8, data, v_start, '"') orelse return null;
    return allocator.dupe(u8, data[v_start..v_end]) catch null;
}

/// Pull the value of `"status":"..."` (response-level, not item-level)
/// from a `response.completed`/`.failed`/`.incomplete` payload.
pub fn extractCompletedStatus(allocator: std.mem.Allocator, data: []const u8) ?[]u8 {
    // Only look in completed/failed/incomplete events.
    const is_terminal = std.mem.indexOf(u8, data, "\"type\":\"response.completed\"") != null or
        std.mem.indexOf(u8, data, "\"type\":\"response.failed\"") != null or
        std.mem.indexOf(u8, data, "\"type\":\"response.incomplete\"") != null;
    if (!is_terminal) return null;
    // Status field appears after the response object; first match is fine.
    const needle = "\"status\":\"";
    const start = std.mem.indexOf(u8, data, needle) orelse return null;
    const v_start = start + needle.len;
    const v_end = std.mem.indexOfScalarPos(u8, data, v_start, '"') orelse return null;
    return allocator.dupe(u8, data[v_start..v_end]) catch null;
}

pub fn handleResponsesGet(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) !void {
    const store = getOrInitResponseStore(stream.io, allocator);
    if (store.get(id)) |sr| {
        defer sr.release();
        try sendResponse(stream, "200 OK", "application/json", sr.body_json);
    } else {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

pub fn handleResponsesDelete(allocator: std.mem.Allocator, stream: *Conn, id: []const u8) !void {
    const store = getOrInitResponseStore(stream.io, allocator);
    if (store.delete(id)) {
        const esc_id = try jsonEscape(allocator, id);
        defer allocator.free(esc_id);
        const body = try std.fmt.allocPrint(allocator,
            \\{{"id":{s},"object":"response","deleted":true}}
        , .{esc_id});
        defer allocator.free(body);
        try sendResponse(stream, "200 OK", "application/json", body);
    } else {
        try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "Response not found", 404);
    }
}

fn buildResponsesJsonInstruction(allocator: std.mem.Allocator, schema_val: ?std.json.Value, tools_active: bool) ![]const u8 {
    var instruction_buf = std.ArrayList(u8).empty;
    defer instruction_buf.deinit(allocator);

    if (tools_active) {
        try instruction_buf.appendSlice(allocator, "If you answer without calling a function, respond with valid JSON only. Do not include markdown or explanation outside the JSON. If a function call is needed, call the function instead; this JSON format applies only to final assistant messages. ");
    } else {
        try instruction_buf.appendSlice(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. ");
    }

    if (schema_val) |sv| {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
        sv.jsonStringify(&jws) catch {};
        try instruction_buf.appendSlice(allocator, "Your response MUST conform to this JSON schema:\n");
        try instruction_buf.appendSlice(allocator, out.written());
    }

    return try allocator.dupe(u8, instruction_buf.items);
}

fn shouldInjectResponsesJsonInstruction(wants_json: bool, tools_active: bool, tool_choice_instruction: ?[]const u8) bool {
    if (!wants_json) return false;
    if (!tools_active) return true;

    // Required/forced tool calls must keep the prompt focused on tool syntax.
    // Structured-output instructions apply after the tool result is supplied.
    return tool_choice_instruction == null;
}

// Keep the model's JSON arguments in history, but send raw patch text to Codex.
fn customPatchInput(allocator: std.mem.Allocator, arguments: []const u8) !?[]u8 {
    const input = try parsePatchInput(allocator, arguments);
    if (input == null) log.warn("[responses] dropping custom apply_patch: expected a non-empty string in 'input'\n", .{});
    return input;
}

fn parsePatchInput(allocator: std.mem.Allocator, arguments: []const u8) !?[]u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, arguments, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const input = parsed.value.object.get("input") orelse return null;
    if (input != .string or input.string.len == 0) return null;
    return try allocator.dupe(u8, input.string);
}

fn isJsonObjectString(allocator: std.mem.Allocator, text: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

/// Compact a conversation into a single opaque, round-trippable item.
///
/// The OpenAI Responses spec treats `encrypted_content` as provider-defined.
/// We synthesize a base64-encoded JSON envelope of the resolved messages so
/// the returned `compaction` item can be fed back into `response.create` as
/// an `input` item — exercising the full round-trip without an LLM call.
pub fn handleResponsesCompact(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        log.warn("POST /v1/responses/compact -> 400 (invalid JSON)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;

    // ── model (required) ──
    const model_val = root.get("model");
    const has_model = model_val != null and model_val.? == .string and model_val.?.string.len > 0;
    if (!has_model) {
        try sendErrorResponse(allocator, stream, "422 Unprocessable Entity", "invalid_request_error", "model is required", 422);
        return;
    }

    // ── input (required) ──
    const input_val = root.get("input") orelse {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
        return;
    };

    // ── instructions (optional) ──
    const instructions: ?[]const u8 = if (root.get("instructions")) |v|
        (if (v == .string) v.string else null)
    else
        null;

    // ── previous_response_id (optional) ──
    const prev_id: ?[]const u8 = if (root.get("previous_response_id")) |v|
        (if (v == .string) v.string else null)
    else
        null;

    var prev_messages: ?[]const chat_mod.Message = null;
    var prev_sr: ?*responses_mod.StoredResponse = null;
    defer if (prev_sr) |p| p.release();
    if (prev_id) |pid| {
        const store = getOrInitResponseStore(stream.io, allocator);
        if (store.get(pid)) |sr| {
            prev_sr = sr;
            prev_messages = sr.history;
        } else {
            try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
            return;
        }
    }

    // ── parse → resolved message history ──
    // Compaction drops images, so the preprocessing selector is irrelevant here.
    // No tool aliases are built: an echoed call keeps the name it was declared with.
    var pi = responses_mod.parseInput(allocator, input_val, instructions, prev_messages, null, appendImageUrlContent, .{}, "\n") catch |err| {
        log.warn("POST /v1/responses/compact -> 400 (input parse: {s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Failed to parse input", 400);
        return;
    };
    defer pi.deinit();

    // ── synthesize the opaque blob ──
    const blob = try responses_mod.encodeCompactionBlob(allocator, pi.messages.items);
    defer allocator.free(blob);

    // ── mint ids ──
    const resp_id = try responses_mod.makeId(stream.io, allocator, "comp");
    defer allocator.free(resp_id);
    const item_id = try responses_mod.makeId(stream.io, allocator, "cmp");
    defer allocator.free(item_id);

    const esc_resp_id = try jsonEscape(allocator, resp_id);
    defer allocator.free(esc_resp_id);
    const esc_item_id = try jsonEscape(allocator, item_id);
    defer allocator.free(esc_item_id);
    const esc_blob = try jsonEscape(allocator, blob);
    defer allocator.free(esc_blob);

    const created_ts = nowSecs(stream.io);

    const out = try std.fmt.allocPrint(allocator,
        \\{{"id":{s},"object":"response.compaction","created_at":{d},"output":[{{"type":"compaction","id":{s},"encrypted_content":{s}}}],"usage":{{"input_tokens":0,"output_tokens":0,"total_tokens":0,"input_tokens_details":{{"cached_tokens":0}},"output_tokens_details":{{"reasoning_tokens":0}}}}}}
    , .{ esc_resp_id, created_ts, esc_item_id, esc_blob });
    defer allocator.free(out);

    log.info("POST /v1/responses/compact ({d} msgs -> {d}b blob)\n", .{ pi.messages.items.len, blob.len });
    try sendResponse(stream, "200 OK", "application/json", out);
}

/// Route entry for `/v1/responses`: gives the handler an error arm (it was the one generative
/// surface with no `catch` on its path) and owns the SSE sequence counter the terminal `error`
/// event must carry.
pub fn handleResponses(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    var seq_num: u64 = 0;
    handleResponsesInner(allocator, stream, body, lm, &seq_num) catch |err| {
        // The WS transport keeps its error: it has its own terminal frame and cleanup.
        if (stream.ws_mode != null) return err;
        log.err("  -> responses error: {s}\n", .{@errorName(err)});
        sendGenerationError(allocator, stream, err, .{ .responses = &seq_num }) catch {};
    };
}

fn handleResponsesInner(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
    /// Owned by `handleResponses` so its error arm can number the terminal `error` event.
    seq_num: *u64,
) !void {
    // No `lm.transformer.?` — engine-backed (GGUF) models have a null
    // transformer; the only gates below use `config.has_hybrid_layers`.
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        log.warn("POST /v1/responses -> 400 (invalid JSON)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON in request body", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        log.warn("POST /v1/responses -> 400 (body is not a JSON object)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;
    if (ablation.refuseOnSurface(root)) |r| {
        try sendErrorResponse(allocator, stream, r.status, "invalid_request_error", r.msg, r.code);
        return;
    }
    var suppress_cjk = false;
    if (parseSuppressCjk(root, lm, &suppress_cjk)) |msg| {
        log.warn("POST /v1/responses -> 400 ({s})\n", .{msg});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    }
    if (ablation.forModelSetting(stream, lm)) |r| {
        try sendErrorResponse(allocator, stream, r.status, "server_error", r.msg, r.code);
        return;
    }

    // ── input (required) ──
    const input_val = root.get("input") orelse {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'input' is a required field", 400);
        return;
    };

    // ── instructions ──
    const instructions: ?[]const u8 = if (root.get("instructions")) |v|
        (if (v == .string) v.string else null)
    else
        null;

    // ── previous_response_id ──
    const prev_id: ?[]const u8 = if (root.get("previous_response_id")) |v|
        (if (v == .string) v.string else null)
    else
        null;

    // ── store (default true) ──
    const should_store = if (root.get("store")) |v| (if (v == .bool) v.bool else true) else true;

    // ── streaming ──
    const is_stream = if (root.get("stream")) |v| (v == .bool and v.bool) else false;

    // ── text.format (or chat-style response_format alias) ──
    var text_format = responses_mod.parseTextFormat(root.get("text"));
    if (text_format.schema_value == null and !std.mem.eql(u8, text_format.kind, "json_schema") and !std.mem.eql(u8, text_format.kind, "json_object")) {
        // Fall back to top-level `response_format` (some clients reuse their
        // chat-completions adapter for /v1/responses).
        const alias = responses_mod.parseResponseFormatAlias(root.get("response_format"));
        if (alias.schema_value != null or std.mem.eql(u8, alias.kind, "json_schema") or std.mem.eql(u8, alias.kind, "json_object")) {
            text_format = alias;
            log.debug("[responses] using top-level response_format as text.format alias\n", .{});
        }
    }
    if (std.mem.eql(u8, text_format.kind, "json_schema") and (text_format.schema_value == null or text_format.schema_value.? != .object)) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "text.format.schema must be a JSON object when format.type is json_schema (use {\"type\":\"json_object\"} for unconstrained JSON)", 400);
        return;
    }
    if (text_format.schema_value) |sv| if (std.mem.eql(u8, text_format.kind, "json_schema")) {
        if (schema_check.grammarSchemaError(allocator, sv)) |msg| {
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
            return;
        }
    };
    const wants_json = std.mem.eql(u8, text_format.kind, "json_schema") or std.mem.eql(u8, text_format.kind, "json_object");
    // Belt + braces, mirroring the chat-completions path: bare `json_object`
    // carries no schema, so without a synthesized permissive one there is no
    // grammar constraint at all and prompt-ignoring models (Gemma 3 wraps the
    // object in a ```json fence — caught live by llmprobe
    // structured-json-mode-valid) emit invalid JSON.
    var json_object_schema_holder: ?std.json.Parsed(std.json.Value) = null;
    defer if (json_object_schema_holder) |*p| p.deinit();
    if (text_format.schema_value == null and std.mem.eql(u8, text_format.kind, "json_object")) {
        json_object_schema_holder = std.json.parseFromSlice(std.json.Value, allocator, "{\"type\":\"object\",\"additionalProperties\":true}", .{}) catch null;
    }
    const grammar_schema_val: ?std.json.Value = if (json_object_schema_holder) |*p|
        p.value
    else
        text_format.schema_value;

    // ── sampling params ──
    // Track whether the user explicitly supplied max_output_tokens so we can
    // echo `null` (vs. our internal default) in the response envelope.
    const req_max_output_tokens: ?u32 = blk: {
        const v = root.get("max_output_tokens") orelse root.get("max_tokens");
        // <= 0 is "auto" (the omitted-field default, the `--max-tokens` launch value when given).
        const r = resolveRequestMaxTokens(v, 0);
        break :blk if (r > 0) r else null;
    };
    const gen = requestProfile(stream.io, lm);
    const max_tokens: u32 = generationMaxTokens(gen, root.get("max_output_tokens") orelse root.get("max_tokens"), if (wants_json) DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS else omittedMaxTokensDefault(getEffectiveContextLength(config)));
    const sampled = resolveSampling(gen, root, config);
    const temperature = sampled.temperature;
    const top_p = sampled.top_p;
    const top_k = sampled.top_k;
    const min_p = sampled.min_p;
    const frequency_penalty = sampled.frequency_penalty;
    const repeat_penalty = sampled.repeat_penalty;
    const presence_penalty = sampled.presence_penalty;

    // ── echo fields (parsed but not consumed by generation; round-tripped
    // back into the response envelope to satisfy the OpenAI Responses schema) ──
    const top_logprobs_echo: u32 = if (root.get("top_logprobs")) |v| switch (v) {
        .integer => |i| if (i >= 0 and i <= 20) @intCast(i) else 0,
        else => 0,
    } else 0;
    const max_tool_calls_echo: ?u32 = if (root.get("max_tool_calls")) |v| switch (v) {
        .integer => |i| if (i >= 0) @as(?u32, @intCast(@min(i, std.math.maxInt(u32)))) else null,
        else => null,
    } else null;
    const truncation_echo: []const u8 = if (root.get("truncation")) |v|
        (if (v == .string and (std.mem.eql(u8, v.string, "auto") or std.mem.eql(u8, v.string, "disabled"))) v.string else "disabled")
    else
        "disabled";
    const parallel_tool_calls_echo: bool = if (root.get("parallel_tool_calls")) |v|
        (if (v == .bool) v.bool else true)
    else
        true;
    const background_echo: bool = if (root.get("background")) |v|
        (if (v == .bool) v.bool else false)
    else
        false;
    // Honest rejection: there is no queue/poll machinery behind `background`.
    // Accepting it and running synchronously returns status "completed" on a
    // request the caller expects to come back "queued" — a silent lie strict
    // clients flag. The WS transport already rejects it at body-build time.
    if (background_echo) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "background mode is not supported; remove \"background\": true and run the request synchronously", 400);
        return;
    }
    const service_tier_echo: []const u8 = if (root.get("service_tier")) |v|
        (if (v == .string) v.string else "default")
    else
        "default";
    const safety_identifier_echo: ?[]const u8 = if (root.get("safety_identifier")) |v|
        (if (v == .string) v.string else null)
    else
        null;
    const prompt_cache_key_echo: ?[]const u8 = if (root.get("prompt_cache_key")) |v|
        (if (v == .string) v.string else null)
    else
        null;
    const seed: ?u64 = parseRequestSeed(root.get("seed"));

    // ── stop sequences ──
    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    if (root.get("stop")) |sv| switch (sv) {
        .string => |s| if (s.len > 0) try stop_sequences.append(allocator, s),
        .array => |arr| for (arr.items) |it| {
            if (it == .string and it.string.len > 0) try stop_sequences.append(allocator, it.string);
        },
        else => {},
    };

    // ── reasoning ──
    // Budget precedence as on chat: explicit reasoning_budget_tokens > --reasoning-budget (or the model rule); an
    // effort word sets none.
    const default_budget = defaultReasoningBudget(gen);
    const reasoning_cfg = responses_mod.parseReasoning(root.get("reasoning"), default_budget);
    const reasoning_named = if (root.get("reasoning")) |v| v == .object else false;
    const request_effort = if (reasoning_cfg.effort) |word| reasoningEffortFromWord(word, default_budget) else null;
    const thinking = resolveThinking(gen, if (reasoning_named) reasoning_cfg.enable else null, request_effort, false, default_budget);
    var enable_thinking = thinking.enable;
    const effort_word: ?[]const u8 = if (thinking.effort) |cfg| cfg.effort else null;
    const reasoning_budget: i32 = forcedReasoningBudget(gen, if (root.get("reasoning_budget_tokens")) |v| switch (v) {
        .integer => |i| clampJsonI32(i),
        else => default_budget,
    } else default_budget);

    // ── tools ──
    const tool_choice = try responses_mod.parseToolChoice(allocator, root.get("tool_choice"), root.get("tools"));
    defer if (tool_choice.instruction) |ins| allocator.free(ins);
    if (tool_choice.forced) |ft| if (ft == .name and !chat_mod.toolsDeclare(root.get("tools"), ft.name)) {
        const msg = try std.fmt.allocPrint(allocator, "tool_choice names function \"{s}\", which is not in tools", .{ft.name});
        defer allocator.free(msg);
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", msg, 400);
        return;
    };

    // Maps every name the model may spell a namespaced call with (expanded
    // wire names, unique bare child names) back to (namespace, name), so a
    // resulting call returns with its namespace intact.
    var namespace_aliases = responses_mod.NamespaceAliases.init(allocator);
    defer responses_mod.freeNamespaceAliases(allocator, &namespace_aliases);

    const request_tools = try responsesRequestTools(allocator, root.get("tools"), tool_choice.include_tools, &namespace_aliases);
    defer if (request_tools.json) |tj| allocator.free(tj);
    const tools_json = request_tools.json;
    const has_tools = request_tools.has_tools;

    // ── model name ──
    const model_name = echoModelName(root, config.model_type);

    // ── previous response — fetch stored history ──
    var prev_messages: ?[]const chat_mod.Message = null;
    var prev_sr: ?*responses_mod.StoredResponse = null;
    defer if (prev_sr) |p| p.release();
    if (prev_id) |pid| {
        const store = getOrInitResponseStore(stream.io, allocator);
        if (store.get(pid)) |sr| {
            prev_sr = sr;
            prev_messages = sr.history;
        } else {
            try sendErrorResponse(allocator, stream, "404 Not Found", "not_found", "previous_response_id not found", 404);
            return;
        }
    }

    // ── parse input → messages ──
    var pi = responses_mod.parseInput(allocator, input_val, instructions, prev_messages, &namespace_aliases, appendImageUrlContent, visionPreprocFor(lm, config), chat_config.partSeparator()) catch |err| {
        log.warn("POST /v1/responses -> 400 (input parse: {s})\n", .{@errorName(err)});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Failed to parse input", 400);
        return;
    };
    defer pi.deinit();

    if (pi.media_budget.refusal) |why| {
        log.warn("POST /v1/responses -> 400 ({s})\n", .{why});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", why, 400);
        return;
    }
    if (pi.image_decode_failed) {
        log.warn("POST /v1/responses -> 400 (undecodable image)\n", .{});
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", IMAGE_DECODE_REJECT, 400);
        return;
    }
    if (pi.messages.items.len == 0) {
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "No valid messages found in 'input'", 400);
        return;
    }

    // Once tool outputs are supplied for a structured-output request, this turn
    // must produce the final JSON answer. Keeping tools available lets local
    // models reinterpret schema fields as fake tool calls and loop forever.
    const final_answer_mode = wants_json and pi.has_current_tool_output;
    const active_has_tools = has_tools and !final_answer_mode;
    const active_tools_json: ?[]const u8 = if (active_has_tools) tools_json else null;
    const active_tool_choice_instruction: ?[]const u8 = if (active_has_tools) tool_choice.instruction else null;
    if (final_answer_mode and has_tools) {
        log.info("[responses] final-answer mode - tools disabled after tool output\n", .{});
    }

    // ── inject json_schema instruction into system msg (prompt-side belt) ──
    var rf_allocs = std.ArrayList([]const u8).empty;
    defer {
        for (rf_allocs.items) |a| allocator.free(a);
        rf_allocs.deinit(allocator);
    }
    const inject_json_instruction = shouldInjectResponsesJsonInstruction(wants_json, active_has_tools, active_tool_choice_instruction);
    if (inject_json_instruction) {
        const owned = try buildResponsesJsonInstruction(allocator, grammar_schema_val, active_has_tools);
        try rf_allocs.append(allocator, owned);
        if (pi.messages.items.len > 0 and std.mem.eql(u8, pi.messages.items[0].role, "system")) {
            const combined = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ pi.messages.items[0].content, owned });
            try rf_allocs.append(allocator, combined);
            pi.messages.items[0].content = combined;
        } else {
            try pi.messages.insert(allocator, 0, .{ .role = "system", .content = owned });
        }
        if (active_has_tools) {
            log.info("[grammar] injected JSON schema prompt while tools are available (mask deferred for tool calls)\n", .{});
        }
    }

    if (!lmAcceptsMedia(lm)) {
        if (mediaRejectReason(pi.messages.items, false, lm.engineKind())) |reason| {
            log.warn("POST /v1/responses -> 400 ({s})\n", .{reason});
            try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", reason, 400);
            return;
        }
        try dropMedia(allocator, pi.messages.items, &rf_allocs);
    }

    // ── format chat template ──
    // Iteration 1 timing + Iteration 2 cache. Responses sees the same
    // cache as chat-completions / messages because they all hash the
    // same canonical (messages, tools, flags) tuple.
    var tokenize_sw = Stopwatch.init(stream.io);
    var prompt_ids_raw = try cachedFormatChat(allocator, stream.io, lm, tok, chat_config, pi.messages.items, active_tools_json, active_tool_choice_instruction, enable_thinking, effort_word, false);
    var schema_proto: rp_mod.Protocol = undefined;
    var schema_proto_active = false;
    if (grammar_schema_val != null and !active_has_tools and enable_thinking) {
        schema_proto_active = resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, true);
    }
    switch (schemaMasksThinking(
        grammar_schema_val != null,
        active_has_tools,
        enable_thinking,
        reasoning_budget >= 0,
        schema_proto_active,
    )) {
        .deferred => {},
        .fallback_thinking_off => {
            schema_proto_active = false;
            allocator.free(prompt_ids_raw);
            enable_thinking = false;
            prompt_ids_raw = try cachedFormatChat(allocator, stream.io, lm, tok, chat_config, pi.messages.items, active_tools_json, active_tool_choice_instruction, false, effort_word, false);
            log.info("[grammar] reasoning protocol unsupported for this model/prompt; rerendered with thinking off\n", .{});
        },
        .no_mask, .token_zero => schema_proto_active = false,
    }
    if (grammar_schema_val != null and !active_has_tools and !enable_thinking and lm.transformer != null) {
        if (!resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, false)) {
            schema_proto = rp_mod.Protocol.jsonOnly();
        }
        schema_proto_active = true;
    }
    const tokenize_ns = tokenize_sw.read();
    log.info("POST /v1/responses ({d} msgs, max_out={d}, temp={d:.2}, stream={}, thinking={}, prev={?s})\n", .{
        pi.messages.items.len, max_tokens, temperature, is_stream, enable_thinking, prev_id,
    });

    // ── vision encoder ──
    const cache_key = requestCacheKey(root);
    var mm: MultimodalPrompt = .{};
    defer mm.deinit(allocator);
    if (lmAcceptsMedia(lm)) {
        mm = prepareMultimodalPrompt(allocator, lm, config, pi.messages.items, &prompt_ids_raw) catch |err| {
            allocator.free(prompt_ids_raw);
            const f = multimodalFailure(err);
            log.warn("POST /v1/responses -> {d} ({s})\n", .{ f.code, @errorName(err) });
            try sendErrorResponse(allocator, stream, f.status, f.kind, f.message, f.code);
            return;
        };
    }
    const prompt_ids = prompt_ids_raw;
    defer allocator.free(prompt_ids);

    // ── context limit ──
    const effective_ctx = getEffectiveContextLength(config);
    if (prompt_ids.len > effective_ctx) {
        countRejected();
        var ovf_buf: @import("../../http/errors.zig").OverflowBuf = undefined;
        try sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", contextOverflowMessage(&ovf_buf, prompt_ids.len, effective_ctx), 400);
        return;
    }
    const kv_quant_override = parseKvQuantOverride(root);
    const kv_attn_explicit = parseKvAttnExplicit(root);
    // Clamp max_tokens first: the memory guard bills the reserved generation headroom, and an
    // omitted max_tokens is the maxInt(u32)/4 sentinel.
    const effective_max_tokens = clampMaxTokens(max_tokens, prompt_ids.len, effective_ctx);

    const allow_batch_mtp = if (root.get("enable_batch_mtp")) |v| v != .bool or v.bool else true;
    var enable_mtp_resp: bool = if (root.get("enable_mtp")) |v|
        (v == .bool and v.bool)
    else
        defaultEnableMtp(lm.mtp != null, dsv4DraftStages(lm));
    if (enable_mtp_resp and lm.mtp == null and !dsv4DraftStages(lm)) enable_mtp_resp = false;
    enable_mtp_resp = admitMtpForCtx(enable_mtp_resp, prompt_ids.len);

    // Check if attention computation would exceed GPU memory.
    if (!try checkAttentionMemory(allocator, stream, prompt_ids, effective_max_tokens, config, false, kv_quant_override, lm, enable_mtp_resp, mm.bytes(config))) return;

    // ── sampling ──
    var sampling = request_mod.SamplingParams{
        .temperature = temperature,
        .thinking_temperature = sampled.thinking_temperature,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = min_p,
        .repeat_penalty = repeat_penalty,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
        .seed = seed,
        .suppress_cjk = suppress_cjk,
    };
    var sc: request_mod.SchemaConstraint = undefined;
    var sc_init = false;
    defer if (sc_init) sc.deinit();
    if (grammar_schema_val) |sv| {
        if (active_has_tools) {
            log.info("[grammar] skipped JSON schema mask while tools are available (tool calls must remain reachable)\n", .{});
        } else {
            const tb = try lm.grammarTokenBytes(allocator, stream.io);
            if (sc.initFromValue(allocator, sv, tb)) {
                sc_init = true;
                var deferred = false;
                if (schema_proto_active) {
                    sc.deferWithProtocol(&schema_proto);
                    deferred = schema_proto.startState().phase != .json_body;
                }
                sampling.constraint = &sc.constraint;
                if (deferred) {
                    log.info("[grammar] deferring JSON schema until the reasoning boundary (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                } else {
                    log.info("[grammar] enforcing JSON schema from token 0 (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                }
            } else |err| {
                log.warn("[grammar] schema parse failed ({s})\n", .{@errorName(err)});
            }
        }
    }

    // The budget is enforced at decode: the server closes the thought, so this
    // surface parses a closed block like any other.
    var think_bound = armThinkBound(allocator, lm, tok, prompt_ids, enable_thinking, reasoning_budget, active_has_tools);
    defer if (think_bound) |tb| allocator.free(tb.forced);
    if (think_bound) |*tb| sampling.think_bound = tb;
    if (sampled.thinking_temperature) |tt| if (think_bound != null) log.info("  thinking_temp={d:.2} (answer={d:.2})\n", .{ tt, temperature });
    var tool_force = armToolForce(allocator, lm, tok, prompt_ids, if (active_has_tools) tool_choice.forced else null);
    defer if (tool_force) |tf| allocator.free(tf.forced);
    if (tool_force) |*tf| sampling.tool_force = tf;
    var name_arena = std.heap.ArenaAllocator.init(allocator);
    defer name_arena.deinit();
    var alias_names: std.ArrayList([]const u8) = .empty;
    var alias_keys = namespace_aliases.aliases.keyIterator();
    while (alias_keys.next()) |k| try alias_names.append(name_arena.allocator(), k.*);
    var tool_window = armToolNameWindow(allocator, name_arena.allocator(), stream.io, lm, tok, active_tools_json, alias_names.items);
    if (tool_window) |*w| sampling.tool_window = w;

    // ── pre-allocate response id (used in streaming envelopes too) ──
    const resp_id = try responses_mod.makeId(stream.io, allocator, "resp");
    defer allocator.free(resp_id);
    const esc_resp_id = try jsonEscape(allocator, resp_id);
    defer allocator.free(esc_resp_id);
    const esc_model = try jsonEscape(allocator, model_name);
    defer allocator.free(esc_model);

    // ── pre-render request echoes (live for both the streaming skeleton
    // and the final completed envelope) ──
    const echo_tools_json = try renderResponsesToolsEcho(allocator, root.get("tools"));
    defer allocator.free(echo_tools_json);
    const echo_tool_choice_json = try renderResponsesToolChoiceEcho(allocator, root.get("tool_choice"));
    defer allocator.free(echo_tool_choice_json);
    const echo_text_json = try renderResponsesTextEcho(allocator, root);
    defer allocator.free(echo_text_json);
    const echo_reasoning_json = try renderResponsesReasoningEcho(allocator, root);
    defer allocator.free(echo_reasoning_json);
    const echo_metadata_json = try renderResponsesMetadataEcho(allocator, root);
    defer allocator.free(echo_metadata_json);

    const response_echo = ResponseEcho{
        .tools_json = echo_tools_json,
        .tool_choice_json = echo_tool_choice_json,
        .text_json = echo_text_json,
        .reasoning_json = echo_reasoning_json,
        .metadata_json = echo_metadata_json,
        .instructions = instructions,
        .truncation = truncation_echo,
        .service_tier = service_tier_echo,
        .safety_identifier = safety_identifier_echo,
        .prompt_cache_key = prompt_cache_key_echo,
        .temperature = temperature,
        .top_p = top_p,
        .presence_penalty = presence_penalty,
        .frequency_penalty = frequency_penalty,
        .top_logprobs = top_logprobs_echo,
        .parallel_tool_calls = parallel_tool_calls_echo,
        .background = background_echo,
        .max_output_tokens = req_max_output_tokens,
        .max_tool_calls = max_tool_calls_echo,
    };

    // SSE event sequence counter, owned by the wrapper (see `handleResponses`).

    // ── streaming: send SSE headers + response.created + response.in_progress ──
    if (is_stream) {
        if (stream.ws_mode == null) {
            try sendSseHeaders(stream, "responses", SSE_ALLOW_HEADERS_DEFAULT);
        }

        // Skeleton envelope (status:in_progress, output:[])
        // Timings are all zero on the skeleton — the real numbers appear on
        // the final `response.completed` envelope after generation.
        const skel = try buildResponsesEnvelope(
            stream.io,
            allocator,
            esc_resp_id,
            esc_model,
            "in_progress",
            "[]",
            0,
            0,
            0,
            0,
            should_store,
            prev_id,
            false,
            false,
            response_echo,
            0,
            0,
            tokenize_ns,
            0,
        );
        defer allocator.free(skel);
        const created_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.created\",\"response\":{s}}}", .{skel});
        defer allocator.free(created_payload);
        try sendResponsesEvent(allocator, stream, seq_num, "response.created", created_payload);
        const ip_payload = try std.fmt.allocPrint(allocator, "{{\"type\":\"response.in_progress\",\"response\":{s}}}", .{skel});
        defer allocator.free(ip_payload);
        try sendResponsesEvent(allocator, stream, seq_num, "response.in_progress", ip_payload);
    }

    // ── generate (streaming path: emit deltas live; non-streaming: existing) ──
    const eos_slice = config.eosTokenSlice();

    // Streaming bookkeeping. When we live-stream a reasoning or message item,
    // we record its id + index so the post-loop block emits just the END
    // events instead of full start+delta+end via emit*Events.
    var streamed_reasoning_id: ?[]u8 = null;
    var streamed_reasoning_index: u32 = 0;
    var streamed_reasoning_started = false;
    // Bytes of the thought a tool-active stream already sent; the end sends the rest.
    var tool_reasoning_streamed: usize = 0;
    var streamed_message_id: ?[]u8 = null;
    var streamed_message_index: u32 = 0;
    var streamed_message_started = false;
    defer if (streamed_reasoning_id) |id| allocator.free(id);
    defer if (streamed_message_id) |id| allocator.free(id);

    // Wave 1.A: per-request KV-quant override (Responses path mirror).

    // Per-request PLD override for the Responses path. Mirror the
    // chat-completions auto-disable logic exactly so the same prompt picks
    // the same path on /v1/chat/completions and /v1/responses.
    const pld_explicit_in_json: bool = root.get("enable_pld") != null;
    var enable_pld_resp: bool = requestPld(root, lm);

    // Drafter (Responses-side parsing). Same disable rules as the chat
    // and Anthropic parse sites.
    const drafter_explicit_in_json: bool = root.get("enable_drafter") != null;
    var enable_drafter_resp = requestEnableDrafter(root.get("enable_drafter"), lm.drafter != null, lm.dflash != null, config.isMoe(), config.has_hybrid_layers);

    // Adaptive spec-decode gate (Responses path; mirrors chat-completions and
    // Anthropic). Score the full prompt's 3-gram repetition; novel content
    // (low score) skips PLD/drafter unless the user explicitly opted in.
    if ((enable_pld_resp and !pld_explicit_in_json) or (enable_drafter_resp and !drafter_explicit_in_json)) {
        const score = pld_index.ngramRepeatScore(allocator, prompt_ids, 3) catch 1.0;
        if (score < spec_gate_threshold) {
            // Recall exemption — same rule as the other surfaces: the record
            // can draft what earlier requests wrote, invisible to the prompt's
            // score; realized acceptance (yield gate + landing rates) governs, and only
            // requests whose prompt tail the record actually holds are exempted
            // (promptMayDraft): arming PLD otherwise pays its mode overhead for nothing.
            const recall_armed = recallGateExempts(stream, lm.tokenizer, prompt_ids);
            if (enable_pld_resp and !pld_explicit_in_json and !recall_armed) {
                log.info("  pld=disabled (ngram-score={d:.3} < gate threshold {d:.3})\n", .{ score, spec_gate_threshold });
                enable_pld_resp = false;
            }
            // DFlash exemption — same rule as the other three surfaces.
            if (enable_drafter_resp and !drafter_explicit_in_json and lm.dflash == null) {
                log.info("  drafter=disabled (ngram-score={d:.3} < gate threshold {d:.3})\n", .{ score, spec_gate_threshold });
                enable_drafter_resp = false;
            }
        }
        // Heavy-echo MTP->PLD routing retired (see the NOTE at the
        // chat-completions site): MTP wins whenever loaded.
    }
    // One token per tick: no draft round can carry the turn past the forced opener.
    if (tool_force != null) {
        enable_pld_resp = false;
        enable_drafter_resp = false;
        enable_mtp_resp = false;
    }

    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    const rp = resolveReasoningPolicy(allocator, lm, tok, prompt_ids, enable_thinking, constrained_proto);
    const opens_think = rp.opens_think;
    const dialect = rp.dialect;

    var result: request_mod.GenerationResult = undefined;
    var stream_split: ?SplitResponse = null;
    defer if (stream_split) |*sp| sp.deinit(allocator);
    if (is_stream) {
        // Pick speculative-decoding mode for the streaming Responses path.
        const stream_mode = pickStreamMode(enable_pld_resp, enable_drafter_resp, enable_mtp_resp, lm.drafter != null, lm.dflash != null, mtpCapable(lm), sampling.shapesLogits(), 0, requestHasCompany());
        if (stream_mode == .pld) log.info("  pld=enabled (streaming responses, draft_len={d}, key_len={d})\n", .{ http_server.serverState().server_config.default_pld_draft_len, http_server.serverState().server_config.default_pld_key_len });
        if (stream_mode == .drafter) log.info("  drafter=enabled (streaming responses, block_size={d})\n", .{lm.drafter_block_size});
        if (stream_mode == .mtp) log.info("  mtp=enabled (streaming responses, depth={d})\n", .{lm.mtp_depth});

        var running: ?mlx_engine.Running = null;
        defer if (running) |r| r.done();

        // Transfer vision ownership into the slot.
        const slot_ve_resp = mm.embeddings;
        mm.embeddings = null;
        const slot_mrope = mm.mrope;
        mm.mrope = .{};
        const sch = http_server.launch().global_scheduler.?;
        const kv_attn = resolveKvAttnFlags(config, kv_attn_explicit, prompt_ids.len, kv_quant_override);
        running = try mlx_engine.Running.submit(sch, .{
            .model = lm,
            .prompt_ids = prompt_ids,
            .full_prompt = prompt_ids,
            .cached_tokens = 0,
            .has_tools = active_has_tools,
            .enable_thinking = enable_thinking,
            .sampling = sampling,
            .eos_token_ids = eos_slice,
            .max_tokens = effective_max_tokens,
            .timeout_ns = getTimeoutNs(),
            .enable_pld = stream_mode == .pld,
            .recall_loopback = auth.peerIsLoopback(stream),
            .enable_drafter = stream_mode == .drafter,
            .drafter = if (stream_mode == .drafter) lm.drafter else null,
            .dflash = if (stream_mode == .drafter) lm.dflash else null,
            .drafter_block_size = lm.drafter_block_size,
            .allow_batch_mtp = allow_batch_mtp,
            .enable_mtp = stream_mode == .mtp,
            .mtp = if (stream_mode == .mtp or (stream_mode == .drafter and enable_mtp_resp and lm.dflash != null)) lm.mtp else null,
            .mtp_depth = lm.mtp_depth,
            .vision_embeddings = slot_ve_resp,
            .media = mm.media,
            .engine_media = mm.engine_media,
            .cache_key = cache_key,
            .cache_group = stream.cache_group,
            .client = stream.client,
            .priority = stream.priority,
            .ablation = stream.ablation,
            .mrope_pos = slot_mrope.pos,
            .mrope_total = slot_mrope.total,
            .mrope_delta = slot_mrope.delta,
            .pld_draft_len = http_server.serverState().server_config.default_pld_draft_len,
            .pld_key_len = http_server.serverState().server_config.default_pld_key_len,
            .kv_attn_fused = kv_attn.fused,
            .kv_attn_verify_fused = kv_attn.verify_fused,
            .logprobs_n = 0,
            .kv_quant_config = kv_quant_override,
            .glp = stream.glp,
        });
        var ts = StreamingTokenStream.initFromStream(running.?.stream, stream_mode, eos_slice);
        defer ts.deinit(allocator);

        var decode_buf = std.ArrayList(u8).empty;
        defer decode_buf.deinit(allocator);
        var token_ids_buf = std.ArrayList(u32).empty;
        defer token_ids_buf.deinit(allocator);
        var utf8_carry: Utf8Carry = .{ .strip_lead_space = !constrained_proto };
        var client_gone = false;

        var gate = chat_mod.ReasoningGate.init(.{
            .dialect = dialect,
            .atomic = rp.atomic,
            .enable_thinking = enable_thinking,
            .prompt_opened_think = opens_think and !constrained_proto,
            .split_thinking = rp.split_thinking,
            .gated = active_has_tools,
            .has_tools = active_has_tools,
            .muse_skip_header = promptOpensMuseHeader(allocator, lm, tok, prompt_ids),
            .hold_content = active_has_tools,
            .keep_reasoning_buf = true,
            .keep_raw_buf = true,
            .lead_mode = .trim_after_close,
        });
        defer gate.deinit(allocator);
        var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
        defer if (delivery) |*d| d.deinit(allocator);
        var live_output_index: u32 = 0;

        while (true) {
            // A stop cut resolved on the previous token ends the turn here.
            if (gate.stopped or gate.stopFlushed()) break;
            const next_id: ?u32 = switch (try ts.nextOrIdle(allocator, Conn.STREAM_KEEPALIVE_MS)) {
                .token => |t| t,
                .done => if (gate.holdingStop()) null else break,
                .idle => {
                    // No tokens yet (long prefill). Probe the peer: an abandoned
                    // request must cancel instead of grinding a ghost prefill
                    // (Claude Code retries pile up serially otherwise), and the
                    // keepalive stops clients timing out on stream silence.
                    if (stream.peerClosed()) {
                        log.info("  [cancel] client disconnected while waiting for tokens — cancelling slot\n", .{});
                        running.?.stream.cancel();
                        client_gone = true;
                        break;
                    }
                    sendStreamKeepalive(stream) catch {
                        log.info("  [cancel] keepalive write failed (client disconnected) — cancelling slot\n", .{});
                        running.?.stream.cancel();
                        client_gone = true;
                        break;
                    };
                    continue;
                },
            };
            if (stream.peerClosed()) {
                running.?.stream.cancel();
                client_gone = true;
                break;
            }
            const token_text: []const u8 = if (next_id) |token_id| blk: {
                try token_ids_buf.append(allocator, token_id);
                const dec = try utf8_carry.decodeAppend(allocator, lm, tok, token_id, gate.dropsCarryBefore(token_id), &decode_buf);
                if (delivery) |*d| d.noteToken(dec.raw_token_len, running.?.stream.constraintPayloadStart());
                if (dec.text.len == 0) {
                    gate.noteCarryToken();
                    continue;
                }
                break :blk dec.text;
            } else try gate.takeHeldStopInto(allocator, &decode_buf);

            if (delivery) |*d| {
                const fed = try gate.feedStopOnly(allocator, token_text, stop_sequences.items);
                if (fed.len == 0) continue;
                try d.feed(allocator, fed);
                try emitConstrainedResponses(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, &streamed_message_id, &streamed_message_index, &streamed_message_started, d);
                try beatStreamKeepalive(stream, .sse_comment);
                continue;
            }

            for (try gate.step(allocator, next_id, token_text, stop_sequences.items, utf8_carry.len)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |r| {
                    if (!streamed_reasoning_started) {
                        streamed_reasoning_id = try responses_mod.makeId(stream.io, allocator, "rs");
                        streamed_reasoning_index = live_output_index;
                        live_output_index += 1;
                        try emitResponsesReasoningStart(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?);
                        streamed_reasoning_started = true;
                    }
                    try emitResponsesReasoningDelta(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?, r);
                },
                .content => |c| {
                    if (!streamed_message_started) {
                        streamed_message_id = try responses_mod.makeId(stream.io, allocator, "msg");
                        streamed_message_index = live_output_index;
                        live_output_index += 1;
                        try emitResponsesMessageStart(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?);
                        streamed_message_started = true;
                    }
                    try emitResponsesMessageDelta(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, c);
                },
                .thought_closed, .budget_exhausted, .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
            };

            beatStreamKeepalive(stream, .sse_comment) catch {
                log.info("  [cancel] keepalive write failed (client disconnected) — cancelling slot\n", .{});
                running.?.stream.cancel();
                client_gone = true;
                break;
            };
        }

        if (!client_gone) {
            if (delivery) |*d| {
                d.clearOutput();
                try d.finish(allocator);
                try emitConstrainedResponses(allocator, stream, seq_num, &streamed_reasoning_id, &streamed_reasoning_index, &streamed_reasoning_started, &streamed_message_id, &streamed_message_index, &streamed_message_started, d);
            } else {
                for (try gate.finish(allocator)) |ev| switch (ev) {
                    .reasoning, .reasoning_bulk => |r| {
                        if (!streamed_reasoning_started) {
                            streamed_reasoning_id = try responses_mod.makeId(stream.io, allocator, "rs");
                            streamed_reasoning_index = live_output_index;
                            live_output_index += 1;
                            try emitResponsesReasoningStart(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?);
                            streamed_reasoning_started = true;
                        }
                        try emitResponsesReasoningDelta(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?, r);
                    },
                    .content => |c| {
                        if (!streamed_message_started) {
                            streamed_message_id = try responses_mod.makeId(stream.io, allocator, "msg");
                            streamed_message_index = live_output_index;
                            live_output_index += 1;
                            try emitResponsesMessageStart(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?);
                            streamed_message_started = true;
                        }
                        try emitResponsesMessageDelta(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, c);
                    },
                    .thought_closed, .budget_exhausted, .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
                };
            }
        }

        ts.finalize();

        if (client_gone) {
            // Peer disconnected mid-decode. We've already cancelled the slot;
            // tear down without spending more I/O on terminal envelope events
            // (which would just fail or pile into a dead socket buffer).
            log.info("  <- {d}+{d} tokens streamed [client_disconnect]\n", .{ ts.prompt_tokens, ts.completion_tokens });
            return;
        }

        log.debug("  reply ({d}b): {s}\n", .{ gate.raw_buf.items.len, gate.raw_buf.items });

        tool_reasoning_streamed = gate.reasoning_streamed;
        if (!constrained_proto) {
            stream_split = try splitFromStreamGate(allocator, &gate, !has_tools);
        }
        result = ts.generationResult(
            // Unconstrained streams already moved text into `stream_split`; only the constrained
            // fallback reads `result.text` via `splitNonStreamResponse` below.
            if (constrained_proto) try gate.raw_buf.toOwnedSlice(allocator) else try allocator.alloc(u8, 0),
            try token_ids_buf.toOwnedSlice(allocator),
            if (gate.stopped) "stop" else ts.finish_reason,
            if (delivery) |d| d.payload_byte else null,
        );
    } else {
        // Non-streaming Responses: `requestSpecModes` (DFlash > MTP > drafter
        // > PLD) so /v1/responses gets the same speedup as /v1/chat/completions.
        const spec = requestSpecModes(enable_pld_resp, enable_drafter_resp, enable_mtp_resp, lm.drafter != null, lm.dflash != null, mtpCapable(lm), sampling.shapesLogits(), 0, requestHasCompany());
        const use_mtp = spec.use_mtp or spec.use_mtp_standby;
        const use_drafter = spec.use_drafter;
        const use_pld = spec.use_pld;
        // Transfer vision ownership into the slot.
        const slot_ve_ns = mm.embeddings;
        mm.embeddings = null;
        const slot_mrope = mm.mrope;
        mm.mrope = .{};
        // Propagates to `handleResponses`' one error arm, shared with the streaming half.
        var watch = StopWatch.forChat(stop_sequences.items, rp, enable_thinking, active_has_tools, sampling);
        defer watch.deinit(allocator);
        result = try nonStreamingViaScheduler(allocator, http_server.launch().global_scheduler.?, lm, tok, prompt_ids, prompt_ids, effective_max_tokens, sampling, eos_slice, 0, active_has_tools, enable_thinking, use_pld, use_drafter, use_mtp, allow_batch_mtp, getTimeoutNs(), slot_ve_ns, mm.media, mm.engine_media, cache_key, slot_mrope, 0, false, kv_quant_override, kv_attn_explicit, if (rp.atomic.active()) .token_ids else .text, &watch, stream);
    }
    defer allocator.free(result.text);
    defer allocator.free(result.token_ids);

    // ── apply stop sequences & split thinking ──
    var finish_reason = result.finish_reason;
    var owned_split: ?SplitResponse = if (stream_split == null)
        try splitNonStreamResponse(allocator, lm, tok, result.text, result.emittedIds(), false, sampling, result.constraint_payload_byte, stop_sequences.items, enable_thinking, rp, active_has_tools, !has_tools)
    else
        null;
    defer if (owned_split) |*sp| sp.deinit(allocator);
    const resp_split = if (stream_split) |sp| sp else owned_split.?;
    if (resp_split.matched_stop != null) finish_reason = "stop";

    const status_str: []const u8 = if (std.mem.eql(u8, finish_reason, "length")) "incomplete" else "completed";
    const reasoning_text: ?[]const u8 = resp_split.split.reasoning_content;
    const visible_text: []const u8 = resp_split.split.content;

    var tool_calls: ?[]chat_mod.ParsedToolCall = null;
    if (active_has_tools and shouldParseToolCalls(result.finish_details)) {
        tool_calls = try parseToolCallsFromSplit(allocator, resp_split, dialect, opens_think, active_tools_json, parallel_tool_calls_echo);
    }
    defer if (tool_calls) |tcs| {
        for (tcs) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(tcs);
    };

    // ── build output[] array (shared between streaming + non-streaming) ──
    var out_buf = std.ArrayList(u8).empty;
    defer out_buf.deinit(allocator);
    try out_buf.append(allocator, '[');
    var emitted: usize = 0;
    var output_index: u32 = 0;
    var emitted_tool_calls = std.ArrayList(chat_mod.ToolCall).empty;
    defer {
        for (emitted_tool_calls.items) |tc| allocator.free(tc.id);
        emitted_tool_calls.deinit(allocator);
    }

    // With tools active the gate holds content until calls have been parsed.
    const emit_msg_first = is_stream and !active_has_tools and streamed_message_started and streamed_reasoning_started and streamed_message_index < streamed_reasoning_index;
    if (emit_msg_first) {
        if (emitted > 0) try out_buf.append(allocator, ',');
        try responses_mod.appendOutputTextMessage(allocator, &out_buf, streamed_message_id.?, visible_text);
        try emitResponsesMessageEnd(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, visible_text);
        emitted += 1;
        output_index += 1;
    }

    if (reasoning_text) |rt| if (rt.len > 0) {
        if (emitted > 0) try out_buf.append(allocator, ',');
        if (is_stream and streamed_reasoning_started) {
            // Live deltas already streamed; emit just the closing events with
            // the canonical reasoning text from splitThinkBlock.
            try responses_mod.appendReasoningItem(allocator, &out_buf, streamed_reasoning_id.?, rt);
            if (active_has_tools) while (chat_mod.nextUnstreamedCleanReasoning(rt, &tool_reasoning_streamed, dialect)) |rest| {
                try emitResponsesReasoningDelta(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?, rest);
            };
            try emitResponsesReasoningEnd(allocator, stream, seq_num, streamed_reasoning_index, streamed_reasoning_id.?, rt);
        } else {
            const rid = try responses_mod.makeId(stream.io, allocator, "rs");
            defer allocator.free(rid);
            try responses_mod.appendReasoningItem(allocator, &out_buf, rid, rt);
            if (is_stream) {
                try emitResponsesReasoningEvents(allocator, stream, seq_num, output_index, rid, rt);
            }
        }
        emitted += 1;
        output_index += 1;
    };

    if (tool_calls) |tcs| if (tcs.len > 0) {
        for (tcs) |tc| {
            const custom = namespace_aliases.custom_patch and std.mem.eql(u8, tc.name, "apply_patch");
            if (!custom and !isJsonObjectString(allocator, tc.arguments)) {
                log.warn("[responses] dropping tool call with non-object arguments: {s}\n", .{tc.name});
                continue;
            }
            // Split an expanded namespace wire name back into (namespace, name)
            // so the client resolves the call by its declared namespace.
            const split = responses_mod.splitNamespaceToolName(&namespace_aliases, tc.name);
            const emit_name = if (split) |s| s.name else tc.name;
            const emit_ns: ?[]const u8 = if (split) |s| s.namespace else null;
            const kind: responses_mod.CallKind = if (custom) .custom_tool_call else .function_call;
            const payload = if (custom) (try customPatchInput(allocator, tc.arguments)) orelse continue else tc.arguments;
            defer if (custom) allocator.free(payload);
            const fc_id = try responses_mod.makeId(stream.io, allocator, if (custom) "ctc" else "fc");
            defer allocator.free(fc_id);
            const call_id = try responses_mod.makeId(stream.io, allocator, "call");
            defer allocator.free(call_id);
            const stored_call_id = try allocator.dupe(u8, call_id);
            emitted_tool_calls.append(allocator, .{ .id = stored_call_id, .name = tc.name, .arguments = tc.arguments }) catch |err| {
                allocator.free(stored_call_id);
                return err;
            };
            if (emitted > 0) try out_buf.append(allocator, ',');
            try responses_mod.appendCallItem(kind, allocator, &out_buf, fc_id, call_id, emit_name, payload, emit_ns);
            emitted += 1;
            if (is_stream) {
                try emitResponsesCallEvents(kind, allocator, stream, seq_num, output_index, fc_id, call_id, emit_name, payload, emit_ns);
            }
            output_index += 1;
        }
    };

    const has_tool_calls = emitted_tool_calls.items.len > 0;
    if (!has_tool_calls and !emit_msg_first) {
        if (emitted > 0) try out_buf.append(allocator, ',');
        if (is_stream and streamed_message_started) {
            // Live deltas already streamed; emit just the closing events.
            try responses_mod.appendOutputTextMessage(allocator, &out_buf, streamed_message_id.?, visible_text);
            try emitResponsesMessageEnd(allocator, stream, seq_num, streamed_message_index, streamed_message_id.?, visible_text);
        } else {
            const mid = try responses_mod.makeId(stream.io, allocator, "msg");
            defer allocator.free(mid);
            try responses_mod.appendOutputTextMessage(allocator, &out_buf, mid, visible_text);
            if (is_stream) {
                try emitResponsesMessageEvents(allocator, stream, seq_num, output_index, mid, visible_text);
            }
        }
        emitted += 1;
        output_index += 1;
    }

    try out_buf.append(allocator, ']');

    // ── envelope ──
    const is_incomplete = std.mem.eql(u8, status_str, "incomplete");
    const is_completed_status = std.mem.eql(u8, status_str, "completed") or is_incomplete;
    // reasoning token count for usage.output_tokens_details (re-encode of the
    // split reasoning text — exact modulo merge boundaries).
    const reasoning_tok_count: u32 = blk: {
        const rt = reasoning_text orelse break :blk 0;
        const rids = encodeText(allocator, lm, tok, rt, false) catch break :blk 0;
        defer allocator.free(rids);
        break :blk @intCast(rids.len);
    };
    const envelope = try buildResponsesEnvelope(
        stream.io,
        allocator,
        esc_resp_id,
        esc_model,
        status_str,
        out_buf.items,
        result.prompt_tokens,
        result.completion_tokens,
        result.cached_tokens,
        reasoning_tok_count,
        should_store,
        prev_id,
        is_incomplete,
        is_completed_status,
        response_echo,
        result.prefill_ns,
        result.decode_ns,
        tokenize_ns,
        result.completion_tokens,
    );
    defer allocator.free(envelope);

    // ── store response ──
    if (should_store) {
        const stored_tool_calls: ?[]const chat_mod.ToolCall = if (emitted_tool_calls.items.len > 0) emitted_tool_calls.items else null;
        storeResponse(stream.io, allocator, resp_id, model_name, status_str, envelope, pi.messages.items, visible_text, reasoning_text, stored_tool_calls, result.finish_details) catch |err| {
            log.warn("[responses] store failed: {s}\n", .{@errorName(err)});
        };
    }

    if (is_stream) {
        // Rate-metering proxies such as llama-swap read a top-level
        // llama.cpp-style `timings` object off the stream; the envelope nests
        // it under `response`, so the terminal event repeats it beside
        // `response`, as chat completions and /v1/messages already do.
        const completed_timings = try formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, tokenize_ns);
        defer allocator.free(completed_timings);
        const completed_payload = try completedEventPayload(allocator, envelope, completed_timings);
        defer allocator.free(completed_payload);
        try sendResponsesEvent(allocator, stream, seq_num, "response.completed", completed_payload);
        // OpenAI terminates the Responses HTTP SSE stream with the same
        // `data: [DONE]` sentinel as chat completions; generic SSE middleware
        // keys stream end off it. The WS transport must NOT get one — its
        // per-response terminator is the `response.completed` event, and a
        // trailing [DONE] frame would be misread as the NEXT turn's marker
        // on a chained session (see the WS turn loop below).
        if (stream.ws_mode == null) {
            logHttpSseData("[DONE]");
            try stream.writeAll("data: [DONE]\n\n");
        }
    } else {
        try sendResponse(stream, "200 OK", "application/json", envelope);
    }
}

/// The `response.completed` SSE payload. A non-empty `timings` object (the
/// one the envelope nests under `response`) is repeated at the top level,
/// where rate-metering proxies read it; with none, the key is left out.
fn completedEventPayload(allocator: std.mem.Allocator, envelope: []const u8, timings: []const u8) ![]u8 {
    if (timings.len == 0) return std.fmt.allocPrint(allocator, "{{\"type\":\"response.completed\",\"response\":{s}}}", .{envelope});
    return std.fmt.allocPrint(allocator, "{{\"type\":\"response.completed\",\"response\":{s},\"timings\":{s}}}", .{ envelope, timings });
}

const ResponsesRequestTools = struct { json: ?[]const u8 = null, has_tools: bool = false };

/// The caller frees `json`.
fn responsesRequestTools(allocator: std.mem.Allocator, tools: ?std.json.Value, include_tools: bool, aliases: *responses_mod.NamespaceAliases) !ResponsesRequestTools {
    var out: ResponsesRequestTools = .{ .has_tools = include_tools and chat_mod.declaresTools(tools) };
    if (out.has_tools) {
        out.json = try responses_mod.buildToolsJson(allocator, tools.?.array, aliases);
        out.has_tools = out.json.?.len > 2;
    }
    return out;
}

// ─── WebSocket transport for /v1/responses ────────────────────────────────

// ── tests ──

test "responsesRequestTools: null or [] tools leave tool mode off, a function tool turns it on with its list" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var aliases = responses_mod.NamespaceAliases.init(a);
    const cases = [_]struct { tools: []const u8, include: bool, has_tools: bool }{
        .{ .tools = "null", .include = true, .has_tools = false },
        .{ .tools = "[]", .include = true, .has_tools = false },
        .{ .tools = "[{\"type\":\"web_search\"}]", .include = true, .has_tools = false },
        .{ .tools = "[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{}}]", .include = false, .has_tools = false },
        .{ .tools = "[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{}}]", .include = true, .has_tools = true },
    };
    for (cases) |c| {
        const tools = try std.json.parseFromSliceLeaky(std.json.Value, a, c.tools, .{});
        const got = try responsesRequestTools(a, tools, c.include, &aliases);
        try testing.expectEqual(c.has_tools, got.has_tools);
        if (c.has_tools) try testing.expect(std.mem.indexOf(u8, got.json.?, "\"f\"") != null);
    }
    try testing.expect(!(try responsesRequestTools(a, null, true, &aliases)).has_tools);
}

test "buildResponsesJsonInstruction scopes schema prompt when tools are active" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator,
        \\{"type":"object","properties":{"blocks":{"type":"array"}},"required":["blocks"]}
    , .{});
    defer parsed.deinit();

    const with_tools = try buildResponsesJsonInstruction(testing.allocator, parsed.value, true);
    defer testing.allocator.free(with_tools);
    try testing.expect(std.mem.indexOf(u8, with_tools, "If you answer without calling a function") != null);
    try testing.expect(std.mem.indexOf(u8, with_tools, "function call is needed") != null);
    try testing.expect(std.mem.indexOf(u8, with_tools, "\"blocks\"") != null);

    const without_tools = try buildResponsesJsonInstruction(testing.allocator, parsed.value, false);
    defer testing.allocator.free(without_tools);
    try testing.expect(std.mem.indexOf(u8, without_tools, "Respond with valid JSON only") != null);
    try testing.expect(std.mem.indexOf(u8, without_tools, "without calling a function") == null);
}

test "shouldInjectResponsesJsonInstruction skips required tool turns" {
    try testing.expect(!shouldInjectResponsesJsonInstruction(false, false, null));
    try testing.expect(shouldInjectResponsesJsonInstruction(true, false, null));
    try testing.expect(shouldInjectResponsesJsonInstruction(true, true, null));
    try testing.expect(!shouldInjectResponsesJsonInstruction(true, true, "required"));
}

test "isJsonObjectString only accepts JSON objects" {
    try testing.expect(isJsonObjectString(testing.allocator, "{\"destination\":\"CARIBBEAN\"}"));
    try testing.expect(!isJsonObjectString(testing.allocator, "[]"));
    try testing.expect(!isJsonObjectString(testing.allocator, "not-json"));
}

test "completedEventPayload repeats the envelope's timings at the top level" {
    const a = testing.allocator;
    const timings = try formatTimingsObject(a, 1000, 200, 50, 2 * std.time.ns_per_s, std.time.ns_per_s, 0);
    defer a.free(timings);
    const envelope = try std.fmt.allocPrint(a, "{{\"id\":\"resp_1\",\"status\":\"completed\",\"timings\":{s}}}", .{timings});
    defer a.free(envelope);
    const payload = try completedEventPayload(a, envelope, timings);
    defer a.free(payload);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, payload, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqualStrings("response.completed", root.get("type").?.string);
    try testing.expectEqualStrings("resp_1", root.get("response").?.object.get("id").?.string);
    const top = root.get("timings").?.object;
    const nested = root.get("response").?.object.get("timings").?.object;
    try testing.expectEqual(nested.get("prompt_n").?.integer, top.get("prompt_n").?.integer);
    try testing.expectEqual(nested.get("predicted_n").?.integer, top.get("predicted_n").?.integer);
    try testing.expect(top.get("prompt_per_second").?.float > 0);
    try testing.expect(top.get("predicted_per_second").?.float > 0);
}

test "completedEventPayload leaves timings out when there are none" {
    const a = testing.allocator;
    const payload = try completedEventPayload(a, "{\"id\":\"resp_1\"}", "");
    defer a.free(payload);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, payload, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value.object.get("timings") == null);
    try testing.expectEqualStrings("response.completed", parsed.value.object.get("type").?.string);
}

test "Responses EOS tail strip drops bare opener and preserves re-opened thought text" {
    try testing.expectEqualStrings("", chat_mod.stripLeadingThinkOpenerForEos("<|channel>thought\n", null));
    try testing.expectEqualStrings("Second.", chat_mod.stripLeadingThinkOpenerForEos("<|channel>thought\nSecond.", null));
    try testing.expect(chat_mod.streamTailIsReasoning(true, false, true));
    try testing.expect(!chat_mod.streamTailIsReasoning(false, true, true));
}

test "custom apply_patch returns raw input and rejects malformed calls" {
    const a = testing.allocator;
    const patch = (try customPatchInput(a, "{\"input\":\"first\\n+second\"}")).?;
    defer a.free(patch);
    try testing.expectEqualStrings("first\n+second", patch);
    for ([_][]const u8{ "{}", "{\"input\":13}", "{\"input\":\"\"}" }) |bad| {
        try testing.expect(try customPatchInput(a, bad) == null);
    }
}

test "custom apply_patch warns once per malformed call without logging patch text" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const path = try std.fs.path.join(testing.allocator, &.{ dir, "patch.log" });
    defer testing.allocator.free(path);
    try log.openFile(path, 0);
    defer log.closeFile();
    const good = (try customPatchInput(testing.allocator, "{\"input\":\"private text\"}")).?;
    defer testing.allocator.free(good);
    for ([_][]const u8{ "invalid", "[]", "{\"text\":\"private text\"}", "{\"input\":42}", "{\"input\":\"\"}" }) |bad| {
        try testing.expect(try customPatchInput(testing.allocator, bad) == null);
    }
    const lines = try tmp.dir.readFileAlloc(testing.io, "patch.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(lines);
    try testing.expectEqual(5, std.mem.count(u8, lines, "dropping custom apply_patch"));
    try testing.expect(std.mem.indexOf(u8, lines, "private text") == null);
}
