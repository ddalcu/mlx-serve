//! handleAnthropicStreaming, delta/thinking emitters

const auth = @import("../http/auth.zig");
const std = @import("std");
const abi = @import("../../abi/engine.zig");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const request_mod = @import("../../sdk/request/request.zig");
const chat_mod = @import("../chat/chat.zig");
const rp_mod = @import("../../sdk/grammar/protocol.zig");
const log = @import("../../sdk/util/log.zig");
const responses_mod = @import("responses/model.zig");
const MediaSpan = @import("../../sdk/kv/media_span.zig").MediaSpan;
const mlx_engine = @import("../engines/mlx.zig");
const model_registry_mod = @import("../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const io_util = @import("../../sdk/util/io_util.zig");
const nowMs = io_util.nowMs;
const Stopwatch = io_util.Stopwatch;
const testing = std.testing;
const http_server = @import("../http/server.zig");

const Conn = @import("../http/conn.zig").Conn;
const resolveKvAttnFlags = @import("request_options.zig").resolveKvAttnFlags;
const mtpCapable = @import("request_options.zig").mtpCapable;
const getTimeoutNs = @import("../http/server.zig").getTimeoutNs;
const Utf8Carry = @import("tokenize.zig").Utf8Carry;
const countTextTokens = @import("tokenize.zig").countTextTokens;
const GateEvent = @import("../chat/reasoning/gate.zig").Event;
const promptOpensMuseHeader = @import("../chat/reasoning/request.zig").promptOpensMuseHeader;
const ReasoningPolicy = @import("../chat/reasoning/request.zig").ReasoningPolicy;
const resolveReasoningPolicy = @import("../chat/reasoning/request.zig").resolveReasoningPolicy;
const toolCallFinishReason = @import("../chat/tools/pipeline.zig").toolCallFinishReason;
const shouldParseToolCalls = @import("../chat/tools/pipeline.zig").shouldParseToolCalls;
const appendRawToolDump = @import("../chat/tools/pipeline.zig").appendRawToolDump;
const parseToolCallsFromPlan = @import("../chat/tools/pipeline.zig").parseToolCallsFromPlan;
const emitConstrainedAnthropic = @import("chat_completions.zig").emitConstrainedAnthropic;
const StreamingTokenStream = @import("chat_stream.zig").StreamingTokenStream;
const requestHasCompany = @import("request_options.zig").requestHasCompany;
const pickStreamMode = @import("request_options.zig").pickStreamMode;
const SSE_ALLOW_HEADERS_ANTHROPIC = @import("../http/respond.zig").SSE_ALLOW_HEADERS_ANTHROPIC;
const sendSseHeaders = @import("../http/respond.zig").sendSseHeaders;
const formatAnthropicUsage = @import("format.zig").formatAnthropicUsage;
const formatTimingsObject = @import("format.zig").formatTimingsObject;
const formatPerfBracket = @import("format.zig").formatPerfBracket;
const jsonEscape = @import("format.zig").jsonEscape;
const writeJsonString = @import("../../sdk/util/json_text.zig").write;
const MropeData = @import("../media/encode.zig").MropeData;
const beatStreamKeepalive = @import("../http/sse.zig").beatStreamKeepalive;
const sendAnthropicEvent = @import("anthropic.zig").sendAnthropicEvent;
const anthropicStopReason = @import("anthropic.zig").anthropicStopReason;
const anthropicRunFinish = @import("anthropic.zig").anthropicRunFinish;

fn initAnthropicReasoningGate(
    rp: ReasoningPolicy,
    enable_thinking: bool,
    constrained_proto: bool,
    gated: bool,
    has_tools: bool,
    muse_skip_header: bool,
    reasoning_budget: i32,
) chat_mod.ReasoningGate {
    return chat_mod.ReasoningGate.init(.{
        .dialect = rp.dialect,
        .atomic = rp.atomic,
        .enable_thinking = enable_thinking,
        .prompt_opened_think = rp.opens_think and !constrained_proto,
        .split_thinking = rp.split_thinking,
        .gated = gated,
        .has_tools = has_tools,
        .hold_reopened_thought = true,
        .muse_skip_header = muse_skip_header,
        .reasoning_budget = reasoning_budget,
    });
}

fn emitAnthropicGateEvents(
    allocator: std.mem.Allocator,
    stream: *Conn,
    events: []const GateEvent,
    block_index: *u32,
    thinking_open: *bool,
    text_open: *bool,
    lm: ?*LoadedModel,
    tok: ?*const Tokenizer,
    extra_think_tokens: ?*u32,
) !void {
    for (events) |ev| switch (ev) {
        .reasoning => |r| try sendAnthropicThinking(allocator, stream, block_index, thinking_open, text_open, r),
        .reasoning_bulk => |r| {
            try sendAnthropicThinking(allocator, stream, block_index, thinking_open, text_open, r);
            if (extra_think_tokens) |cnt| {
                if (lm != null and tok != null) cnt.* += countTextTokens(allocator, lm.?, tok.?, r);
            }
        },
        .thought_closed, .budget_exhausted => try endAnthropicThinking(allocator, stream, block_index, thinking_open),
        .content => |c| {
            if (!text_open.*) {
                try openAnthropicTextBlock(stream, block_index.*);
                text_open.* = true;
            }
            try emitAnthropicTextDelta(allocator, stream, block_index.*, c);
        },
        .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
    };
}

fn emitAnthropicEndTail(
    allocator: std.mem.Allocator,
    stream: *Conn,
    gate: *chat_mod.ReasoningGate,
    block_index: *u32,
    thinking_open: *bool,
    text_open: *bool,
    lm: ?*LoadedModel,
    tok: ?*const Tokenizer,
    extra_think_tokens: ?*u32,
) !void {
    const tail = try gate.endTail(allocator);
    defer tail.deinit(allocator);
    while (chat_mod.nextUnstreamedCleanReasoning(tail.reasoning, &gate.reasoning_streamed, gate.dialect)) |reasoning| {
        try sendAnthropicThinking(allocator, stream, block_index, thinking_open, text_open, reasoning);
        if (extra_think_tokens) |cnt| {
            if (lm != null and tok != null) cnt.* += countTextTokens(allocator, lm.?, tok.?, reasoning);
        }
    }
    try endAnthropicThinking(allocator, stream, block_index, thinking_open);
    if (tail.content.len > 0) {
        if (!text_open.*) {
            try openAnthropicTextBlock(stream, block_index.*);
            text_open.* = true;
        }
        try emitAnthropicTextDelta(allocator, stream, block_index.*, tail.content);
    }
}

pub fn handleAnthropicStreaming(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: request_mod.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for bare-args tool-call inference); null when
    /// the request defined no tools.
    tools_json: ?[]const u8,
    definitions: []const std.json.Value,
    /// false = client set parallel_tool_calls:false (Anthropic:
    /// tool_choice.disable_parallel_tool_use) — at most one call per response.
    allow_parallel_tools: bool,
    enable_thinking: bool,
    reasoning_budget: i32,
    prompt_token_count: u32,
    enable_pld: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    vision_embeddings: ?mlx.mlx_array,
    media: []const MediaSpan,
    engine_media: []const abi.Media,
    mrope: MropeData,
    cache_key: u64,
    /// Wave 1.A: per-request KV-quant override.
    kv_quant_override: ?kv_quant.KVQuantConfig,
    kv_attn_explicit: ?bool,
    /// tokenize_ns from the parent handler, for the `timings` extension on message_delta.
    tokenize_ns: u64,
) !void {
    var timer = Stopwatch.init(stream.io);
    // Vision-array ownership: held by this handler on entry, transfers to
    // the slot on submit (slot.deinit frees). Nulled before transfer.
    var ve_local = vision_embeddings;
    defer {
        if (ve_local) |arr| _ = mlx.mlx_array_free(arr);
    }

    // Pick speculative-decoding mode (regular / PLD / drafter). The token-
    // stream adapter below feeds the per-token Anthropic state machine the
    // same way for all three modes.
    const config = lm.config.?;
    const stream_mode = pickStreamMode(enable_pld, enable_drafter, enable_mtp, lm.drafter != null, lm.dflash != null, mtpCapable(lm), sampling.shapesLogits(), 0, requestHasCompany());
    if (stream_mode == .pld) log.info("  pld=enabled (streaming, draft_len={d}, key_len={d})\n", .{ http_server.serverState().server_config.default_pld_draft_len, http_server.serverState().server_config.default_pld_key_len });
    if (stream_mode == .drafter) log.info("  drafter=enabled (streaming, block_size={d})\n", .{lm.drafter_block_size});
    if (stream_mode == .mtp) log.info("  mtp=enabled (streaming, depth={d})\n", .{lm.mtp_depth});

    var running: ?mlx_engine.Running = null;
    defer if (running) |r| r.done();

    // Transfer vision ownership into the slot.
    const slot_ve_anth = ve_local;
    ve_local = null;
    const sch = http_server.launch().global_scheduler.?;
    const kv_attn = resolveKvAttnFlags(config, kv_attn_explicit, prompt_ids.len, kv_quant_override);
    running = try mlx_engine.Running.submit(sch, .{
        .model = lm,
        .prompt_ids = prompt_ids,
        .full_prompt = prompt_ids,
        .cached_tokens = 0,
        .has_tools = has_tools,
        .enable_thinking = enable_thinking,
        .sampling = sampling,
        .eos_token_ids = eos_token_ids,
        .max_tokens = max_tokens,
        .timeout_ns = getTimeoutNs(),
        .enable_pld = stream_mode == .pld,
        .recall_loopback = auth.peerIsLoopback(stream),
        .enable_drafter = stream_mode == .drafter,
        .drafter = if (stream_mode == .drafter) lm.drafter else null,
        .dflash = if (stream_mode == .drafter) lm.dflash else null,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = allow_batch_mtp,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp or (stream_mode == .drafter and enable_mtp and lm.dflash != null)) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .pld_draft_len = http_server.serverState().server_config.default_pld_draft_len,
        .pld_key_len = http_server.serverState().server_config.default_pld_key_len,
        .kv_attn_fused = kv_attn.fused,
        .kv_attn_verify_fused = kv_attn.verify_fused,
        .logprobs_n = 0,
        .vision_embeddings = slot_ve_anth,
        .media = media,
        .engine_media = engine_media,
        .cache_key = cache_key,
        .cache_group = stream.cache_group,
        .client = stream.client,
        .priority = stream.priority,
        .ablation = stream.ablation,
        .mrope_pos = mrope.pos,
        .mrope_total = mrope.total,
        .mrope_delta = mrope.delta,
        .kv_quant_config = kv_quant_override,
        .adapter_id = stream.adapter_id,
        .glp = stream.glp,
    });
    var ts = StreamingTokenStream.initFromStream(running.?.stream, stream_mode, eos_token_ids);
    defer ts.deinit(allocator);

    // SSE headers
    try sendSseHeaders(stream, "anthropic.messages", SSE_ALLOW_HEADERS_ANTHROPIC);

    // message_start
    {
        const data = try formatAnthropicMessageStart(allocator, nowMs(stream.io), model_name, prompt_token_count);
        defer allocator.free(data);
        try sendAnthropicEvent(stream, "message_start", data);
    }
    try sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}");

    // State
    var block_index: u32 = 0;
    var text_block_open = false;
    var thinking_block_open = false;
    // Template-opened think (Qwen 3.5/3.6 render `…assistant\n<think>\n` into
    // the generation prompt): the output's thinking carries NO opener tag.
    // Needed up front by the tools branch — by the time the close tag is the
    // only evidence, visible-text flushing has already leaked the thoughts.
    // See the streaming chat site for why the prompt fact is NOT ANDed with
    // enable_thinking (LFM2.5's unconditional pre-opened `<think>`).
    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    const rp = resolveReasoningPolicy(allocator, lm, tok, prompt_ids, enable_thinking, constrained_proto);
    const dialect = rp.dialect;
    const gated_stream = has_tools or (sampling.constraint == null and dialect == .harmony);
    var gate = initAnthropicReasoningGate(rp, enable_thinking, constrained_proto, gated_stream, has_tools, promptOpensMuseHeader(allocator, lm, tok, prompt_ids), reasoning_budget);
    defer gate.deinit(allocator);
    var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
    defer if (delivery) |*d| d.deinit(allocator);
    var early: EagerInput = .{ .default_on = has_tools and env.on(.MLX_SERVE_EAGER_TOOL_INPUT) };
    defer early.deinit(allocator);
    const eager = for (definitions) |tool| {
        if (EagerInput.enabled(tool, early.default_on)) break true;
    } else false;
    var extra_think_tokens: u32 = 0;

    var raw_buf = std.ArrayList(u8).empty;
    defer raw_buf.deinit(allocator);
    var reply: log.ReplyTap = .{};
    defer reply.flush(allocator);
    var utf8_carry: Utf8Carry = .{ .strip_lead_space = !constrained_proto };
    var client_gone = false;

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
                sendAnthropicEvent(stream, "ping", "{\"type\":\"ping\"}") catch {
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
            const dec = try utf8_carry.decodeAppend(allocator, lm, tok, token_id, gate.dropsCarryBefore(token_id), &raw_buf);
            if (delivery) |*d| d.noteToken(dec.raw_token_len, running.?.stream.constraintPayloadStart());
            if (dec.text.len == 0) {
                gate.noteCarryToken();
                continue;
            }
            break :blk dec.text;
        } else try gate.takeHeldStopInto(allocator, &raw_buf);
        // A tool stream logs its raw text before the parse.
        if (!gated_stream) reply.add(allocator, token_text);

        if (delivery) |*d| {
            const fed = try gate.feedStopOnly(allocator, token_text, stop_sequences);
            if (fed.len == 0) continue;
            try d.feed(allocator, fed);
            if (d.reasoning.items.len > 0) extra_think_tokens += 1;
            try emitConstrainedAnthropic(allocator, stream, &block_index, &thinking_block_open, &text_block_open, d);
            try beatStreamKeepalive(stream, .anthropic_ping);
            continue;
        }

        try emitAnthropicGateEvents(
            allocator,
            stream,
            try gate.step(allocator, next_id, token_text, stop_sequences, utf8_carry.len),
            &block_index,
            &thinking_block_open,
            &text_block_open,
            lm,
            tok,
            &extra_think_tokens,
        );

        if (eager and !thinking_block_open and !text_block_open and !gate.atomicInThink() and
            (!rp.opens_think or gate.think_closed or gate.atomic.active()))
        {
            try early.feed(allocator, stream, block_index, definitions, gate.text_buf.items);
        }

        // See the chat-completions loop: a buffered tool call / thinking block
        // emits no events at all, so liveness must be driven off socket
        // silence, not off token arrival.
        beatStreamKeepalive(stream, .anthropic_ping) catch {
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
            try emitConstrainedAnthropic(allocator, stream, &block_index, &thinking_block_open, &text_block_open, d);
        } else {
            try emitAnthropicGateEvents(
                allocator,
                stream,
                try gate.finish(allocator),
                &block_index,
                &thinking_block_open,
                &text_block_open,
                null,
                null,
                null,
            );
        }
    }

    // Post-generation: snapshot stats from whichever source was active.
    ts.finalize();

    // Handle tool calls
    var finish_reason: []const u8 = try anthropicRunFinish(client_gone, gate.stopped, ts.finish_reason);

    if (gated_stream and !client_gone) {
        if (log.isDebug() and gate.text_buf.items.len > 0) {
            log.debug("  raw generated text before tool parse ({d}b): {s}\n", .{ gate.text_buf.items.len, gate.text_buf.items[0..@min(gate.text_buf.items.len, 4000)] });
            if (env.get(.MLX_SERVE_RAW_DUMP_FILE)) |dump_path| {
                appendRawToolDump(std.mem.span(dump_path), tools_json, gate.text_buf.items);
            }
        }
        const tool_plan = try gate.toolParsePlan(allocator);
        defer tool_plan.deinit(allocator);
        const found_calls = if (has_tools and shouldParseToolCalls(ts.finish_details))
            try parseToolCallsFromPlan(allocator, tool_plan, dialect, rp.opens_think and !gate.think_closed, tools_json, allow_parallel_tools)
        else
            null;
        defer if (found_calls) |tool_calls| {
            for (tool_calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(tool_calls);
        };
        if (early.name != null) {
            const first = if (found_calls) |calls| (if (calls.len > 0) calls[0] else null) else null;
            if (!try early.finish(allocator, stream, block_index, first)) return;
            block_index += 1;
        }
        if (found_calls) |tool_calls| {
            // Close any open text block FIRST, at its own index, before thinking or tool_use blocks.
            if (text_block_open) {
                try sendBlockStop(stream, block_index);
                block_index += 1;
                text_block_open = false;
            }

            const end_rc = gate.endReasoningForTools(tool_plan);
            while (chat_mod.nextUnstreamedCleanReasoning(end_rc, &gate.reasoning_streamed, dialect)) |reasoning| {
                try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, reasoning);
                extra_think_tokens += countTextTokens(allocator, lm, tok, reasoning);
            }
            try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);

            const remaining = if (early.name != null) tool_calls[1..] else tool_calls;
            for (remaining) |tc| {
                const tc_id = try responses_mod.makeId(stream.io, allocator, "toolu");
                defer allocator.free(tc_id);
                try sendToolUseStart(allocator, stream, block_index, tc_id, tc.name);
                try sendInputJsonDelta(allocator, stream, block_index, tc.arguments);
                try sendBlockStop(stream, block_index);
                block_index += 1;
            }
            finish_reason = toolCallFinishReason(finish_reason);
        } else {
            try emitAnthropicEndTail(allocator, stream, &gate, &block_index, &thinking_block_open, &text_block_open, lm, tok, &extra_think_tokens);
        }
    }

    const total_prompt = ts.prompt_tokens;
    const matched_stop_seq = gate.matched_stop;
    const stop_reason = anthropicStopReason(finish_reason, matched_stop_seq);
    const echo_stop_seq = std.mem.eql(u8, stop_reason, "stop_sequence");
    const stop_seq_json: []const u8 = if (echo_stop_seq) try jsonEscape(allocator, matched_stop_seq.?) else "null";
    defer if (echo_stop_seq) allocator.free(stop_seq_json);

    if (!client_gone) {
        // Close text block if open
        if (text_block_open) {
            try sendBlockStop(stream, block_index);
        }

        // Ensure at least one content block
        if (!text_block_open and block_index == 0) {
            try openAnthropicTextBlock(stream, 0);
            try sendBlockStop(stream, 0);
        }

        // Cache hits are known after prefill. Cumulative usage replaces the
        // provisional message_start counts with disjoint input buckets.
        {
            const timings_obj = try formatTimingsObject(allocator, total_prompt, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns, tokenize_ns);
            defer allocator.free(timings_obj);
            const final_think_tokens: u32 = @as(u32, @intCast(gate.thinkTokens())) + extra_think_tokens;
            const md = try formatAnthropicMessageDelta(allocator, stop_reason, stop_seq_json, total_prompt, ts.completion_tokens, ts.cached_tokens, final_think_tokens, timings_obj);
            defer allocator.free(md);
            try sendAnthropicEvent(stream, "message_delta", md);
        }
        try sendAnthropicEvent(stream, "message_stop", "{\"type\":\"message_stop\"}");
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, ts.prompt_tokens, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns);
    log.info("  <- {d}+{d} tokens streamed ({d}ms) [{s}] [{s}]\n", .{
        total_prompt, ts.completion_tokens, elapsed_ms, perf, stop_reason,
    });
}

fn formatAnthropicMessageStart(allocator: std.mem.Allocator, id: i64, model_name: []const u8, prompt_tokens: u32) ![]u8 {
    return try std.fmt.allocPrint(allocator,
        \\{{"type":"message_start","message":{{"id":"msg_{d}","type":"message","role":"assistant","content":[],"model":"{s}","stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{d},"output_tokens":1}}}}}}
    , .{ id, model_name, prompt_tokens });
}

/// `timings_obj` (formatTimingsObject; empty = none) rides as a top-level extension, as on the
/// non-streaming response, so rate-metering proxies (llama-swap) read the streamed surface too.
fn formatAnthropicMessageDelta(allocator: std.mem.Allocator, stop_reason: []const u8, stop_seq_json: []const u8, prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32, thinking_tokens: u32, timings_obj: []const u8) ![]u8 {
    const usage = try formatAnthropicUsage(allocator, prompt_tokens, completion_tokens, cached_tokens, thinking_tokens);
    defer allocator.free(usage);
    const sep: []const u8 = if (timings_obj.len > 0) ",\"timings\":" else "";
    return try std.fmt.allocPrint(allocator,
        \\{{"type":"message_delta","delta":{{"stop_reason":"{s}","stop_sequence":{s}}},"usage":{s}{s}{s}}}
    , .{ stop_reason, stop_seq_json, usage, sep, timings_obj });
}

fn sendToolUseStart(allocator: std.mem.Allocator, stream: *Conn, index: u32, id: []const u8, name: []const u8) !void {
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();
    (struct {
        fn write(w: *std.Io.Writer, idx: u32, call_id: []const u8, call_name: []const u8) std.Io.Writer.Error!void {
            try w.print(
                \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"tool_use","id":"{s}","name":
            , .{ idx, call_id });
            try writeJsonString(w, call_name);
            try w.writeAll(",\"input\":{}}}");
        }
    }).write(&out.writer, index, id, name) catch return error.OutOfMemory;
    try sendAnthropicEvent(stream, "content_block_start", out.written());
}

fn writeAnthropicBlockDelta(
    w: *std.Io.Writer,
    index: u32,
    comptime delta_type: []const u8,
    comptime field_name: []const u8,
    value: []const u8,
) std.Io.Writer.Error!void {
    try w.print(
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"{s}","{s}":
    , .{ index, delta_type, field_name });
    try writeJsonString(w, value);
    try w.writeAll("}}");
}

fn sendAnthropicBlockDelta(
    allocator: std.mem.Allocator,
    stream: *Conn,
    index: u32,
    comptime delta_type: []const u8,
    comptime field_name: []const u8,
    value: []const u8,
) !void {
    var stack_buf: [4096]u8 = undefined;
    var bfa: std.heap.BufferFirstAllocator = .init(&stack_buf, allocator);
    var out: std.Io.Writer.Allocating = try .initCapacity(bfa.allocator(), stack_buf.len);
    defer out.deinit();
    writeAnthropicBlockDelta(&out.writer, index, delta_type, field_name, value) catch return error.OutOfMemory;
    try sendAnthropicEvent(stream, "content_block_delta", out.written());
}

const EagerInput = struct {
    default_on: bool = false,
    name: ?[]const u8 = null,
    sent: std.ArrayList(u8) = .empty,
    offset: usize = 0,
    next: usize = 192,

    fn deinit(self: *@This(), a: std.mem.Allocator) void {
        self.sent.deinit(a);
    }

    fn finish(self: *@This(), a: std.mem.Allocator, conn: *Conn, index: u32, first: ?chat_mod.ParsedToolCall) !bool {
        if (first) |call| {
            if (std.mem.eql(u8, self.name.?, call.name) and std.mem.startsWith(u8, call.arguments, self.sent.items)) {
                try sendInputJsonDelta(a, conn, index, call.arguments[self.sent.items.len..]);
                try sendBlockStop(conn, index);
                return true;
            }
        }
        // Sent fragments cannot be taken back: never close the block on arguments the parser did not confirm.
        try sendAnthropicEvent(conn, "error",
            \\{"type":"error","error":{"type":"api_error","message":"Streamed tool input could not be confirmed. Retry without eager input streaming."}}
        );
        return false;
    }

    fn enabled(tool: std.json.Value, default: bool) bool {
        if (tool != .object) return false;
        const flag = tool.object.get("eager_input_streaming") orelse return default;
        return flag == .bool and flag.bool;
    }

    fn stringKey(tool: std.json.Value, key: []const u8) bool {
        var v = tool;
        for ([_][]const u8{ "input_schema", "properties", key, "type" }) |field| {
            if (v != .object) return false;
            v = v.object.get(field) orelse return false;
        }
        return v == .string and std.mem.eql(u8, v.string, "string");
    }

    fn feed(self: *@This(), a: std.mem.Allocator, conn: *Conn, index: u32, tools: []const std.json.Value, buf: []const u8) !void {
        if (buf.len < self.next) return;
        self.next = buf.len + 128;
        // Hold back a closing tag split across tokens and its CRLF, and never cut a UTF-8 character.
        var end = buf.len - 16;
        while (end > 0 and buf[end] & 0xc0 == 0x80) end -= 1;
        if (self.name != null) {
            if (std.mem.indexOf(u8, buf[self.offset..], "</parameter>") != null) {
                self.next = std.math.maxInt(usize);
                return;
            }
            const escaped = try jsonEscape(a, buf[self.offset..end]);
            defer a.free(escaped);
            const delta = escaped[1 .. escaped.len - 1];
            try self.sent.appendSlice(a, delta);
            try sendInputJsonDelta(a, conn, index, delta);
            self.offset = end;
            return;
        }

        // Only a bounded prefix of a leading canonical call is probed; all else keeps the whole-buffer parse.
        const text = std.mem.trimStart(u8, buf[0..end], " \r\n\t");
        if (buf.len > 4096 or !std.mem.startsWith(u8, text, "<tool_call>") or
            std.mem.indexOf(u8, text, "</function>") != null or std.mem.indexOf(u8, text, "</tool_call>") != null)
        {
            self.next = std.math.maxInt(usize);
            return;
        }
        const fn_tag = std.mem.trimStart(u8, text["<tool_call>".len..], " \r\n\t");
        if (!std.mem.startsWith(u8, fn_tag, "<function=")) return;
        const param = "<parameter=";
        const pos = std.mem.lastIndexOf(u8, fn_tag, param) orelse return;
        const key_start = pos + param.len;
        const gt = std.mem.indexOfScalarPos(u8, fn_tag, key_start, '>') orelse return;
        if (fn_tag.len - gt < 96 or std.mem.indexOf(u8, buf[end - fn_tag.len + gt ..], "</parameter>") != null) return;
        // Close the tags so the one parser reads the arguments so far; the `x` keeps a final newline in the value.
        const probe = try std.mem.concat(a, u8, &.{ fn_tag, "x</parameter></function>" });
        defer a.free(probe);
        const call = @import("../chat/tools/hermes.zig").parseHermesToolCall(a, probe) orelse return;
        defer a.free(call.name);
        defer a.free(call.arguments);
        if (!std.mem.endsWith(u8, call.arguments, "x\"}")) return;
        for (tools) |tool| {
            if (tool != .object) continue;
            const name = tool.object.get("name") orelse continue;
            if (name != .string or !std.mem.eql(u8, name.string, call.name)) continue;
            if (!enabled(tool, self.default_on) or !stringKey(tool, fn_tag[key_start..gt])) return;
            self.name = name.string;
            self.offset = end;
            try self.sent.appendSlice(a, call.arguments[0 .. call.arguments.len - 3]);
            const id = try responses_mod.makeId(conn.io, a, "toolu");
            defer a.free(id);
            try sendToolUseStart(a, conn, index, id, call.name);
            try sendInputJsonDelta(a, conn, index, self.sent.items);
            return;
        }
    }
};

fn sendInputJsonDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, json: []const u8) !void {
    try sendAnthropicBlockDelta(allocator, stream, index, "input_json_delta", "partial_json", json);
}

fn openAnthropicTextBlock(stream: *Conn, block_index: u32) !void {
    var buf: [128]u8 = undefined;
    const sd = std.fmt.bufPrint(&buf,
        \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"text","text":""}}}}
    , .{block_index}) catch unreachable;
    try sendAnthropicEvent(stream, "content_block_start", sd);
}

fn sendBlockStop(stream: *Conn, index: u32) !void {
    var buf: [64]u8 = undefined;
    const stop = std.fmt.bufPrint(&buf, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{index}) catch unreachable;
    try sendAnthropicEvent(stream, "content_block_stop", stop);
}

/// Emit a text_delta event for Anthropic streaming.
pub fn emitAnthropicTextDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, text: []const u8) !void {
    try sendAnthropicBlockDelta(allocator, stream, index, "text_delta", "text", text);
}

/// Emit a thinking_delta event for Anthropic streaming.
pub fn emitAnthropicThinkingDelta(allocator: std.mem.Allocator, stream: *Conn, index: u32, thinking: []const u8) !void {
    try sendAnthropicBlockDelta(allocator, stream, index, "thinking_delta", "thinking", thinking);
}

/// Open a thinking block with empty thinking and signature fields.
fn openAnthropicThinkingBlock(allocator: std.mem.Allocator, stream: *Conn, block_index: u32) !void {
    _ = allocator;
    var buf: [128]u8 = undefined;
    const sd = std.fmt.bufPrint(&buf,
        \\{{"type":"content_block_start","index":{d},"content_block":{{"type":"thinking","thinking":"","signature":""}}}}
    , .{block_index}) catch unreachable;
    try sendAnthropicEvent(stream, "content_block_start", sd);
}

pub fn closeAnthropicThinkingBlock(allocator: std.mem.Allocator, stream: *Conn, index: u32) !void {
    _ = allocator;
    var sig_buf: [128]u8 = undefined;
    const sig = std.fmt.bufPrint(&sig_buf,
        \\{{"type":"content_block_delta","index":{d},"delta":{{"type":"signature_delta","signature":"mlx-serve-local"}}}}
    , .{index}) catch unreachable;
    try sendAnthropicEvent(stream, "content_block_delta", sig);
    try sendBlockStop(stream, index);
}

/// Open the thinking block if closed, ending any open text block first so block indices stay unique.
fn ensureAnthropicThinkingOpen(allocator: std.mem.Allocator, stream: *Conn, index: *u32, open: *bool, text_open: *bool) !void {
    if (open.*) return;
    if (text_open.*) {
        try sendBlockStop(stream, index.*);
        text_open.* = false;
        index.* += 1;
    }
    try openAnthropicThinkingBlock(allocator, stream, index.*);
    open.* = true;
}

/// Stream reasoning into the thinking block at `index`, opening it on first use after closing an open text block.
fn sendAnthropicThinking(allocator: std.mem.Allocator, stream: *Conn, index: *u32, open: *bool, text_open: *bool, thinking: []const u8) !void {
    try ensureAnthropicThinkingOpen(allocator, stream, index, open, text_open);
    try emitAnthropicThinkingDelta(allocator, stream, index.*, thinking);
}

/// Close the thinking block if one is open and move past its index.
fn endAnthropicThinking(allocator: std.mem.Allocator, stream: *Conn, index: *u32, open: *bool) !void {
    if (!open.*) return;
    try closeAnthropicThinkingBlock(allocator, stream, index.*);
    open.* = false;
    index.* += 1;
}

// ─── /v1/responses (OpenAI Responses API) ────────────────────────────────

// ── tests ──

test "Anthropic usage: message_delta overwrites provisional message_start counts" {
    for ([_]u32{ 0, 40000, 91863, 92934, 92935 }) |cached_tokens| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const start = try formatAnthropicMessageStart(a, 1, "mlx-serve", 92934);
        const delta = try formatAnthropicMessageDelta(a, "end_turn", "null", 92934, 126, cached_tokens, 40, "");
        const start_event = try std.json.parseFromSliceLeaky(std.json.Value, a, start, .{});
        const delta_event = try std.json.parseFromSliceLeaky(std.json.Value, a, delta, .{});
        try testing.expectEqualStrings("message_start", start_event.object.get("type").?.string);
        try testing.expectEqualStrings("message_delta", delta_event.object.get("type").?.string);
        var usage = start_event.object.get("message").?.object.get("usage").?.object;
        try testing.expectEqual(@as(i64, 92934), usage.get("input_tokens").?.integer);
        var fields = delta_event.object.get("usage").?.object.iterator();
        while (fields.next()) |field| try usage.put(a, field.key_ptr.*, field.value_ptr.*);
        const input = usage.get("input_tokens").?.integer;
        const created = if (usage.get("cache_creation_input_tokens")) |v| v.integer else 0;
        const cached = usage.get("cache_read_input_tokens").?.integer;
        try testing.expectEqual(@as(i64, 92934), input + created + cached);
        try testing.expectEqual(@as(i64, 92934 -| cached_tokens), input);
        try testing.expectEqual(@as(i64, 0), created);
        try testing.expectEqual(@as(i64, @min(cached_tokens, 92934)), cached);
        try testing.expectEqual(@as(i64, 126), usage.get("output_tokens").?.integer);
        try testing.expectEqual(@as(?i64, 40), if (usage.get("output_tokens_details")) |d| d.object.get("thinking_tokens").?.integer else null);
    }
}

test "Anthropic streaming: message_delta carries the timings extension when there is one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const timings = try formatTimingsObject(a, 1000, 200, 50, 2 * std.time.ns_per_s, std.time.ns_per_s, 0);
    const with = try std.json.parseFromSliceLeaky(std.json.Value, a, try formatAnthropicMessageDelta(a, "end_turn", "null", 1000, 50, 200, 0, timings), .{});
    const t = with.object.get("timings").?.object;
    try testing.expectEqual(@as(f64, 400), t.get("prompt_per_second").?.float);
    try testing.expectEqual(@as(f64, 50), t.get("predicted_per_second").?.float);
    try testing.expect(with.object.get("usage") != null);
    const without = try std.json.parseFromSliceLeaky(std.json.Value, a, try formatAnthropicMessageDelta(a, "end_turn", "null", 1000, 50, 200, 0, ""), .{});
    try testing.expect(without.object.get("timings") == null);
}

test "Anthropic streaming: a thought after visible text opens its own block" {
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);

    const a = testing.allocator;
    var index: u32 = 0;
    var text_open = true;
    var thinking_open = false;
    try sendAnthropicEvent(&conn, "content_block_start", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
    try emitAnthropicTextDelta(a, &conn, index, "The template puts ");
    try sendAnthropicThinking(a, &conn, &index, &thinking_open, &text_open, " before the thought.");
    try endAnthropicThinking(a, &conn, &index, &thinking_open);
    _ = std.c.close(sv[0]);

    var buf: [4096]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(sv[1], &buf[got], buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var open: [4]bool = @splat(false);
    var lines = std.mem.splitScalar(u8, buf[0..got], '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const ev = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), line["data: ".len..], .{});
        const kind = ev.object.get("type").?.string;
        const i: usize = @intCast(ev.object.get("index").?.integer);
        if (std.mem.eql(u8, kind, "content_block_start")) {
            try testing.expect(!open[i]);
            open[i] = true;
        } else {
            try testing.expect(open[i]);
            if (std.mem.eql(u8, kind, "content_block_stop")) open[i] = false;
        }
    }
    try testing.expect(!text_open);
    try testing.expectEqual(@as(u32, 2), index);
    try testing.expect(!open[0] and !open[1]);
}

test "Anthropic streaming: a re-opened thought splits only the held tokens" {
    const a = testing.allocator;
    const run = struct {
        fn exec(al: std.mem.Allocator, dialect: ?chat_mod.Dialect, opens: bool, held: []const u8) !struct { r: []u8, c: []u8 } {
            var g = chat_mod.ReasoningGate.init(.{
                .dialect = dialect,
                .enable_thinking = true,
                .prompt_opened_think = opens,
                .split_thinking = true,
                .gated = true,
                .has_tools = true,
                .hold_reopened_thought = true,
            });
            defer g.deinit(al);
            g.think_closed = true;
            g.content_started = true;
            var r: std.ArrayList(u8) = .empty;
            errdefer r.deinit(al);
            var c: std.ArrayList(u8) = .empty;
            errdefer c.deinit(al);
            for (try g.step(al, 1, held, &.{}, 0)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |s| try r.appendSlice(al, s),
                .content => |s| try c.appendSlice(al, s),
                else => {},
            };
            const tail = try g.endTail(al);
            defer tail.deinit(al);
            try r.appendSlice(al, tail.reasoning);
            try c.appendSlice(al, tail.content);
            return .{ .r = try r.toOwnedSlice(al), .c = try c.toOwnedSlice(al) };
        }
    }.exec;

    const re_bare = try run(a, null, true, "<think>R</think>Rest");
    defer {
        a.free(re_bare.r);
        a.free(re_bare.c);
    }
    try testing.expectEqualStrings("R", re_bare.r);
    try testing.expectEqualStrings("Rest", re_bare.c);

    const re_gemma = try run(a, null, false, "<|channel>thought\nR<channel|>Rest");
    defer {
        a.free(re_gemma.r);
        a.free(re_gemma.c);
    }
    try testing.expectEqualStrings("R", re_gemma.r);
    try testing.expectEqualStrings("Rest", re_gemma.c);

    const bare_foreign = try run(a, .bare_think, true, "<|channel>thought\nR<channel|>Rest");
    defer {
        a.free(bare_foreign.r);
        a.free(bare_foreign.c);
    }
    try testing.expectEqualStrings("", bare_foreign.r);
    try testing.expectEqualStrings("<|channel>thought\nR<channel|>Rest", bare_foreign.c);
}

test "Anthropic streaming: ensureAnthropicThinkingOpen closes text before re-opening thinking" {
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const raw = try capture(a, struct {
        fn run(conn: *Conn, al: std.mem.Allocator) !void {
            var idx: u32 = 0;
            var thinking_open = false;
            var text_open = false;
            try openAnthropicTextBlock(conn, idx);
            text_open = true;
            try emitAnthropicTextDelta(al, conn, idx, "Answer 1.");
            try ensureAnthropicThinkingOpen(al, conn, &idx, &thinking_open, &text_open);
            try emitAnthropicThinkingDelta(al, conn, idx, "Plan 2.");
            try endAnthropicThinking(al, conn, &idx, &thinking_open);
            try openAnthropicTextBlock(conn, idx);
            try emitAnthropicTextDelta(al, conn, idx, "Answer 2.");
            try sendBlockStop(conn, idx);
        }
    }.run, .{a});
    defer a.free(raw);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var open: [4]bool = @splat(false);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const ev = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), line["data: ".len..], .{});
        const kind = ev.object.get("type").?.string;
        const i: usize = @intCast(ev.object.get("index").?.integer);
        if (std.mem.eql(u8, kind, "content_block_start")) {
            try testing.expect(!open[i]);
            open[i] = true;
        } else {
            try testing.expect(open[i]);
            if (std.mem.eql(u8, kind, "content_block_stop")) open[i] = false;
        }
    }
    try testing.expect(!open[0] and !open[1] and !open[2]);
}

test "Anthropic SSE emitters: zero heap allocations on normal tokens, bit-exact wire format, and >4 KiB heap fallback" {
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;

    const special = "hi \"q\"\\b\n\r\t\x00\x1b héllo \u{4e2d}\u{6587} \u{1F600}";
    const esc_special = try jsonEscape(a, special);
    defer a.free(esc_special);

    // 1. Thinking + text + tool_use + input_json deltas + block open/close perform 0 heap allocations.
    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn, sp: []const u8) !void {
                var idx: u32 = 0;
                var thinking_open = false;
                var text_open = false;
                try sendAnthropicThinking(testing.failing_allocator, conn, &idx, &thinking_open, &text_open, sp);
                try endAnthropicThinking(testing.failing_allocator, conn, &idx, &thinking_open);
                try openAnthropicTextBlock(conn, idx);
                try emitAnthropicTextDelta(testing.failing_allocator, conn, idx, sp);
                try sendBlockStop(conn, idx);
                idx += 1;
                try sendToolUseStart(testing.failing_allocator, conn, idx, "toolu_1", sp);
                try sendInputJsonDelta(testing.failing_allocator, conn, idx, sp);
                try sendBlockStop(conn, idx);
            }
        }.run, .{special});
        defer a.free(raw);

        const want = try std.fmt.allocPrint(a,
            \\event: content_block_start
            \\data: {{"type":"content_block_start","index":0,"content_block":{{"type":"thinking","thinking":"","signature":""}}}}
            \\
            \\event: content_block_delta
            \\data: {{"type":"content_block_delta","index":0,"delta":{{"type":"thinking_delta","thinking":{s}}}}}
            \\
            \\event: content_block_delta
            \\data: {{"type":"content_block_delta","index":0,"delta":{{"type":"signature_delta","signature":"mlx-serve-local"}}}}
            \\
            \\event: content_block_stop
            \\data: {{"type":"content_block_stop","index":0}}
            \\
            \\event: content_block_start
            \\data: {{"type":"content_block_start","index":1,"content_block":{{"type":"text","text":""}}}}
            \\
            \\event: content_block_delta
            \\data: {{"type":"content_block_delta","index":1,"delta":{{"type":"text_delta","text":{s}}}}}
            \\
            \\event: content_block_stop
            \\data: {{"type":"content_block_stop","index":1}}
            \\
            \\event: content_block_start
            \\data: {{"type":"content_block_start","index":2,"content_block":{{"type":"tool_use","id":"toolu_1","name":{s},"input":{{}}}}}}
            \\
            \\event: content_block_delta
            \\data: {{"type":"content_block_delta","index":2,"delta":{{"type":"input_json_delta","partial_json":{s}}}}}
            \\
            \\event: content_block_stop
            \\data: {{"type":"content_block_stop","index":2}}
            \\
            \\
        , .{ esc_special, esc_special, esc_special, esc_special });
        defer a.free(want);
        try testing.expectEqualStrings(want, raw);
    }

    // 2. Payload > 4 KiB triggers heap fallback cleanly with zero leaks and bit-exact wire output.
    {
        var big: [5000]u8 = @splat('B');
        big[0] = '"';
        big[2500] = '\n';
        big[4999] = '\\';
        const esc_big = try jsonEscape(a, &big);
        defer a.free(esc_big);

        const raw_big = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator, payload: []const u8) !void {
                try emitAnthropicTextDelta(al, conn, 1, payload);
            }
        }.run, .{ a, &big });
        defer a.free(raw_big);
        const want_big = try std.fmt.allocPrint(a,
            \\event: content_block_delta
            \\data: {{"type":"content_block_delta","index":1,"delta":{{"type":"text_delta","text":{s}}}}}
            \\
            \\
        , .{esc_big});
        defer a.free(want_big);
        try testing.expectEqualStrings(want_big, raw_big);
    }
}

test "Anthropic streaming: EOS tail flush handles unconsumed opener and re-opened thought" {
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const drive = struct {
        fn run(conn: *Conn, al: std.mem.Allocator, dialect: ?rp_mod.Kind, gated: bool, tokens: []const []const u8) !void {
            var idx: u32 = 0;
            var thinking_open = false;
            var text_open = false;
            const rp = ReasoningPolicy{
                .dialect = dialect,
                .opens_think = false,
                .split_thinking = true,
                .atomic = .{},
            };
            var g = initAnthropicReasoningGate(rp, true, false, gated, gated, false, -1);
            defer g.deinit(al);
            for (tokens, 0..) |tok, i| {
                const evs = try g.step(al, @intCast(i + 1), tok, &.{}, 0);
                try emitAnthropicGateEvents(al, conn, evs, &idx, &thinking_open, &text_open, null, null, null);
            }
            const fin = try g.finish(al);
            try emitAnthropicGateEvents(al, conn, fin, &idx, &thinking_open, &text_open, null, null, null);
            if (gated) {
                try emitAnthropicEndTail(al, conn, &g, &idx, &thinking_open, &text_open, null, null, null);
            }
        }
    }.run;

    // 1. Bare re-opened opener before EOS flushes nothing and never opens a thinking block.
    {
        const raw = try capture(a, drive, .{ a, @as(?rp_mod.Kind, .gemma), false, &[_][]const u8{ "<|channel>", "thought", "\n" } });
        defer a.free(raw);
        try testing.expectEqualStrings("", raw);
    }

    // 2. Re-opened thought tail with reasoning before EOS closes text block and flushes thinking cleanly
    //    (both plain and tools-gated paths through the production gate constructor + event emitter).
    for ([_]bool{ false, true }) |gated| {
        const raw = try capture(a, drive, .{ a, @as(?rp_mod.Kind, .gemma), gated, &[_][]const u8{ "Answer 1.", "<|channel>", "thought", "\nSecond." } });
        defer a.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "<|channel>thought") == null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"thinking\":\"Second.\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"index\":0") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"index\":1") != null);
    }
}

test "Anthropic eager input streams a long string before the closing parameter" {
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const drive = struct {
        fn run(conn: *Conn, al: std.mem.Allocator) !void {
            const tool = try std.json.parseFromSlice(std.json.Value, al,
                \\{"name":"Write","eager_input_streaming":true,"input_schema":{"properties":{"content":{"type":"string"}}}}
            , .{});
            defer tool.deinit();
            const pad: [320]u8 = @splat('a');
            const start = "<tool_call>\n<function=Write>\n<parameter=path>test</parameter>\n<parameter=content>\n" ++ "中\n" ++ pad;
            var early: EagerInput = .{};
            defer early.deinit(al);
            try early.feed(al, conn, 2, &.{tool.value}, start);
            try early.feed(al, conn, 2, &.{tool.value}, start ++ pad ++ "</par");
        }
    }.run;
    const wire = try capture(a, drive, .{a});
    defer a.free(wire);
    try testing.expectEqual(1, std.mem.count(u8, wire, "event: content_block_start"));
    try testing.expectEqual(2, std.mem.count(u8, wire, "input_json_delta"));
    try testing.expect(std.mem.indexOf(u8, wire, "</par") == null);
    try testing.expect(std.mem.indexOf(u8, wire, "event: content_block_stop") == null);
}

test "Anthropic eager input rejects missing, renamed or repaired calls without completing a block" {
    const a = testing.allocator;
    const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
    const drive = struct {
        fn run(conn: *Conn, al: std.mem.Allocator, call: ?chat_mod.ParsedToolCall) !void {
            var early: EagerInput = .{ .name = "Write" };
            defer early.deinit(al);
            try early.sent.appendSlice(al, "{\"content\":\"abc");
            try sendToolUseStart(al, conn, 0, "toolu_test", "Write");
            try sendInputJsonDelta(al, conn, 0, early.sent.items);
            try testing.expect(!try early.finish(al, conn, 0, call));
        }
    }.run;
    for ([_]?chat_mod.ParsedToolCall{
        null,
        .{ .name = "Read", .arguments = "{\"content\":\"abcd\"}" },
        .{ .name = "Write", .arguments = "{}" },
    }) |call| {
        const wire = try capture(a, drive, .{ a, call });
        defer a.free(wire);
        try testing.expect(std.mem.indexOf(u8, wire, "event: error") != null);
        try testing.expect(std.mem.indexOf(u8, wire, "event: content_block_stop") == null);
        try testing.expectEqual(1, std.mem.count(u8, wire, "input_json_delta"));
    }
}
