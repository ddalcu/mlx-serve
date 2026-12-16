//! handleAnthropicStreaming, delta/thinking emitters

const auth = @import("../http/auth.zig");
const std = @import("std");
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
const testing = std.testing;
const http_server = @import("../http/server.zig");

const Conn = @import("../http/conn.zig").Conn;
const resolveKvAttnFlags = @import("request_options.zig").resolveKvAttnFlags;
const mtpCapable = @import("request_options.zig").mtpCapable;
const getTimeoutNs = @import("../http/server.zig").getTimeoutNs;
const decodeTokenAppend = @import("tokenize.zig").decodeTokenAppend;
const countTextTokens = @import("tokenize.zig").countTextTokens;
const promptOpensMuseHeader = @import("../chat/reasoning/request.zig").promptOpensMuseHeader;
const reasoningDialect = @import("../chat/reasoning/request.zig").reasoningDialect;
const resolveReasoningPolicy = @import("../chat/reasoning/request.zig").resolveReasoningPolicy;
const toolCallFinishReason = @import("../chat/tools/pipeline.zig").toolCallFinishReason;
const shouldParseToolCalls = @import("../chat/tools/pipeline.zig").shouldParseToolCalls;
const appendRawToolDump = @import("../chat/tools/pipeline.zig").appendRawToolDump;
const parseToolCallsForRequestContent = @import("../chat/tools/pipeline.zig").parseToolCallsForRequestContent;
const parseToolCallsForDialect = @import("../chat/tools/pipeline.zig").parseToolCallsForDialect;
const StopStream = @import("../chat/stops.zig").StopStream;
const emitConstrainedAnthropic = @import("chat_completions.zig").emitConstrainedAnthropic;
const StreamingTokenStream = @import("chat_stream.zig").StreamingTokenStream;
const requestHasCompany = @import("request_options.zig").requestHasCompany;
const pickStreamMode = @import("request_options.zig").pickStreamMode;
const SSE_ALLOW_HEADERS_ANTHROPIC = @import("../http/respond.zig").SSE_ALLOW_HEADERS_ANTHROPIC;
const sendSseHeaders = @import("../http/respond.zig").sendSseHeaders;
const utf8TrailingIncomplete = @import("format.zig").utf8TrailingIncomplete;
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
    mrope: MropeData,
    cache_key: u64,
    /// Wave 1.A: per-request KV-quant override.
    kv_quant_override: ?kv_quant.KVQuantConfig,
    kv_attn_explicit: ?bool,
    /// tokenize_ns from the parent handler, for the `timings` extension on message_delta.
    tokenize_ns: u64,
) !void {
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
        .cache_key = cache_key,
        .client = stream.client,
        .priority = stream.priority,
        .mrope_pos = mrope.pos,
        .mrope_total = mrope.total,
        .mrope_delta = mrope.delta,
        .kv_quant_config = kv_quant_override,
        .adapter_id = stream.adapter_id,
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
    const prompt_opened_think = rp.opens_think;
    const opens_think = prompt_opened_think;
    const dialect = rp.dialect;
    const split_thinking = rp.split_thinking;
    const atomic = rp.atomic;
    // Prompt-opened reasoning is DELIVERED as thinking blocks even when the
    // request didn't ask for thinking — generated tokens are never dropped.
    // A stream starts inside a think block only when the RENDERED PROMPT ends
    // inside one — never because the request asked for thinking. Qwen/Gemma
    // templates render the opener when thinking is on, so `promptOpensThink`
    // sees it; LFM2-VL's generation prompt is a bare `<|im_start|>assistant`
    // and its model answers directly, so seeding from the flag routed the whole
    // answer into reasoning_content and left `content` empty.
    // A model that opens the block itself is picked up by `saw_think_open`.
    var channel_armed = false; // the `<|channel>` marker that may open a Gemma 4 thought
    const gated_stream = has_tools or (sampling.constraint == null and reasoningDialect(config) == .harmony);
    // Constrained requests route through the protocol, not the response-side
    // close scan. The stream seeds the think arm while the payload has not
    // begun (a generated opener must strip, not leak), and flips straight to
    // the content arm when the generator reports a DIRECT answer — the whole
    // point is that no reasoning block exists to scan for.
    var atomic_stream = chat_mod.AtomicStream.init(atomic, enable_thinking, prompt_opened_think, has_tools, reasoning_budget, false);
    defer atomic_stream.deinit(allocator);
    var in_think_block = prompt_opened_think and !constrained_proto;
    var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
    defer if (delivery) |*d| d.deinit(allocator);
    // Set once the buffered think block has been split + emitted (tools
    // branch). Releases the buffer hold AND tells the end-of-stream split
    // that the remaining text has no template-opened semantics.
    var think_closed = false;
    var seen_plain_token = false;
    var content_started = false;
    // Bytes of the leading thought the tools branch already streamed; every later emit site sends the remainder.
    var reasoning_streamed: usize = 0;
    // Muse-Glimmer plain-arm segment-header skip (<|start|>…<|message|>).
    var muse_skip_header = promptOpensMuseHeader(allocator, lm, tok, prompt_ids);
    var muse_head = std.ArrayList(u8).empty; // header bytes held while skipping
    defer muse_head.deinit(allocator);
    var think_buf = std.ArrayList(u8).empty;
    defer think_buf.deinit(allocator);
    var think_close_tag: []const u8 = "</think>";
    var skipped_think_open = false;
    var saw_think_open = false;
    // Reasoning tokens so far: the budget counts them, and message_delta reports them as thinking_tokens.
    var think_tokens: i32 = 0;
    var budget_exhausted = false;

    var text_buf = std.ArrayList(u8).empty;
    var stop_stream: StopStream = .{ .thinking = split_thinking, .dialect = dialect };
    defer stop_stream.deinit(allocator);
    defer text_buf.deinit(allocator);
    var raw_buf = std.ArrayList(u8).empty;
    defer raw_buf.deinit(allocator);
    var tok_buf = std.ArrayList(u8).empty;
    defer tok_buf.deinit(allocator);
    // Memoized marker scan for the think gate. Owned BESIDE text_buf and reset
    // with it — the gate is otherwise O(buffer) per token for as long as a
    // think block is open and unclosed (47.99 us/token at 113 KB).
    var think_scan: chat_mod.ThinkScan = .{ .dialect = dialect };
    var tool_scan: chat_mod.ToolScan = .{};
    var reasoning_scan: chat_mod.ReasoningScan = .{ .dialect = dialect };
    var token_slab = std.ArrayList(u8).empty;
    defer token_slab.deinit(allocator);
    var token_lens = std.ArrayList(usize).empty;
    defer token_lens.deinit(allocator);
    var stopped = false;
    var matched_stop_seq: ?[]const u8 = null;
    var client_gone = false;
    var utf8_carry: [3]u8 = undefined;
    var utf8_carry_len: u8 = 0;

    while (true) {
        // A stop cut resolved on the previous token ends the turn here.
        if (stopped or stop_stream.flushed) break;
        const next_id: ?u32 = switch (try ts.nextOrIdle(allocator, Conn.STREAM_KEEPALIVE_MS)) {
            .token => |t| t,
            .done => if (stop_stream.holding()) null else break,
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
        // UTF-8 carry handling
        var token_text: []const u8 = if (next_id) |token_id| blk: {
            raw_buf.clearRetainingCapacity();
            if (utf8_carry_len > 0) {
                if (atomic.active() and atomic.isBoundaryId(token_id)) {
                    utf8_carry_len = 0;
                } else {
                    try raw_buf.appendSlice(allocator, utf8_carry[0..utf8_carry_len]);
                    utf8_carry_len = 0;
                }
            }
            const raw_start = raw_buf.items.len;
            try decodeTokenAppend(allocator, lm, tok, token_id, &raw_buf);
            if (delivery) |*d| d.noteToken(raw_buf.items.len - raw_start, running.?.stream.constraintPayloadStart());
            const tail = utf8TrailingIncomplete(raw_buf.items);
            if (tail > 0) {
                @memcpy(utf8_carry[0..tail], raw_buf.items[raw_buf.items.len - tail ..]);
                utf8_carry_len = @intCast(tail);
                raw_buf.shrinkRetainingCapacity(raw_buf.items.len - tail);
            }
            if (raw_buf.items.len == 0) {
                if (atomic.active()) atomic_stream.noteCarryToken();
                continue;
            }
            break :blk raw_buf.items;
        } else try stop_stream.takeHeldInto(allocator, &raw_buf);

        if (atomic.active()) {
            const em = try atomic_stream.step(allocator, next_id, token_text);
            if (em.reasoning.len > 0) try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, em.reasoning);
            if (em.thought_closed) think_closed = true;
            if (em.thought_closed or em.budget_just_exhausted) try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
            if (!em.non_content) {
                var content_tok = em.content;
                if (stop_sequences.len > 0) {
                    const fed = try stop_stream.feedInto(allocator, &text_buf, content_tok, stop_sequences, null, &tok_buf);
                    content_tok = fed.send;
                    if (fed.stop) |m| {
                        stopped = true;
                        matched_stop_seq = m;
                    }
                    if (content_tok.len == 0) continue;
                } else if (gated_stream) try text_buf.appendSlice(allocator, content_tok);

                if (gated_stream) {
                    try token_slab.appendSlice(allocator, content_tok);
                    try token_lens.append(allocator, content_tok.len);
                    if (!tool_scan.holds(text_buf.items)) {
                        defer {
                            token_slab.clearRetainingCapacity();
                            token_lens.clearRetainingCapacity();
                        }
                        var off: usize = 0;
                        for (token_lens.items) |tlen| {
                            const tt = token_slab.items[off .. off + tlen];
                            off += tlen;
                            const vis = if (atomic_stream.closed()) chat_mod.streamContentLead(tt, content_started) else tt;
                            if (vis.len == 0) continue;
                            content_started = true;
                            if (!text_block_open) {
                                try openAnthropicTextBlock(stream, block_index);
                                text_block_open = true;
                            }
                            try emitAnthropicTextDelta(allocator, stream, block_index, vis);
                        }
                    }
                } else {
                    const vis = if (atomic_stream.closed()) chat_mod.streamContentLead(content_tok, content_started) else content_tok;
                    if (vis.len > 0) {
                        content_started = true;
                        if (!text_block_open) {
                            try openAnthropicTextBlock(stream, block_index);
                            text_block_open = true;
                        }
                        try emitAnthropicTextDelta(allocator, stream, block_index, vis);
                    }
                }
            }
            beatStreamKeepalive(stream, .anthropic_ping) catch {
                log.info("  [cancel] keepalive write failed (client disconnected) — cancelling slot\n", .{});
                running.?.stream.cancel();
                client_gone = true;
                break;
            };
            continue;
        }

        // Stop sequences; remember WHICH one matched (reported as stop_reason
        // "stop_sequence" + the echoed `stop_sequence` field in message_delta).
        if (stop_sequences.len > 0) {
            const fed = try stop_stream.feedInto(allocator, &text_buf, token_text, stop_sequences, prompt_opened_think and !constrained_proto and !think_closed, &tok_buf);
            token_text = fed.send;
            if (fed.stop) |m| {
                stopped = true;
                matched_stop_seq = m;
            }
            if (token_text.len == 0) continue;
        } else if (gated_stream) try text_buf.appendSlice(allocator, token_text);

        if (delivery) |*d| {
            try d.feed(allocator, token_text);
            if (d.reasoning.items.len > 0) think_tokens += 1;
            try emitConstrainedAnthropic(allocator, stream, &block_index, &thinking_block_open, &text_block_open, d);
            try beatStreamKeepalive(stream, .anthropic_ping);
            continue;
        }

        if (gated_stream) {
            // Buffer for tool detection. Detection rules live in
            // `chat.streamShouldBufferForTools` — the SAME predicate as the
            // chat-completions stream (this path once carried its own inline
            // subset, which missed the Inkling invoke marker: the
            // NAME+JSON content leak, and before that the drift class the
            // think gate was unified for).
            try token_slab.appendSlice(allocator, token_text);
            try token_lens.append(allocator, token_text.len);
            const buf = text_buf.items;
            const maybe_tool = tool_scan.holds(buf);

            if (!maybe_tool) {
                // Shared gate with the chat-completions stream (the two paths
                // drifted once: this one only recognized think openers present
                // in the OUTPUT, so Qwen-family template-opened thinking
                // streamed as visible text_deltas and a raw `</think>` leaked
                // into Claude Code transcripts). Hermetically pinned per
                // recorded model family by the corpus streaming-gate test.
                switch (chat_mod.streamThinkGateScan(buf, enable_thinking, think_closed, prompt_opened_think, &think_scan)) {
                    .hold_thinking => {
                        // Stream the leading thought as it arrives: the tool
                        // check above just passed, so these bytes are reasoning.
                        // A thought re-opened after visible text stays held until
                        // its split.
                        if (!budget_exhausted and !think_closed and !content_started) {
                            if (reasoning_scan.reasoning(token_slab.items, opens_think and !think_closed)) |split_rc| {
                                const rc = chat_mod.streamableReasoning(split_rc);
                                while (chat_mod.nextUnstreamedCleanReasoningFor(rc, &reasoning_streamed, dialect)) |fresh| {
                                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, fresh);
                                    think_tokens += 1;
                                    if (reasoning_budget >= 0 and think_tokens >= reasoning_budget) {
                                        budget_exhausted = true;
                                        try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                                        break;
                                    }
                                }
                            }
                        }
                    },
                    .split_think => {
                        // Complete think block — split once: thinking block
                        // first, then the visible remainder as text. Reasoning
                        // ships regardless of the request's thinking flag.
                        const held = try splitHeldThinkSlab(allocator, token_slab.items, split_thinking, opens_think, think_closed, dialect);
                        defer held.deinit(allocator);
                        const split = held.split;
                        if (!budget_exhausted) {
                            if (split.reasoning_content) |rc| {
                                while (chat_mod.nextUnstreamedCleanReasoningFor(rc, &reasoning_streamed, dialect)) |rest| {
                                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, rest);
                                    think_tokens += @intCast(countTextTokens(allocator, lm, tok, rest));
                                }
                            }
                        }
                        try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                        reasoning_streamed = 0;
                        if (split.content.len > 0) {
                            if (!text_block_open) {
                                try openAnthropicTextBlock(stream, block_index);
                                text_block_open = true;
                            }
                            content_started = true;
                            try emitAnthropicTextDelta(allocator, stream, block_index, split.content);
                        }
                        token_slab.clearRetainingCapacity();
                        token_lens.clearRetainingCapacity();
                        text_buf.clearRetainingCapacity();
                        think_scan.reset();
                        tool_scan.reset();
                        reasoning_scan.reset();
                        think_closed = true;
                    },
                    .flush_text => {
                        defer {
                            token_slab.clearRetainingCapacity();
                            token_lens.clearRetainingCapacity();
                        }
                        var off: usize = 0;
                        for (token_lens.items) |tlen| {
                            const tt = token_slab.items[off .. off + tlen];
                            off += tlen;
                            // Skip bare think/channel tags that leak without a block;
                            // once a bare_think thought closes, subsequent tags are payload.
                            if ((enable_thinking or opens_think or dialect != .bare_think) and !(dialect == .bare_think and think_closed) and chat_mod.isChannelMarkerTokenFor(tt, dialect)) {
                                continue;
                            }
                            const vis = chat_mod.streamContentLead(tt, content_started);
                            if (vis.len == 0) continue;
                            content_started = true;
                            if (!text_block_open) {
                                try openAnthropicTextBlock(stream, block_index);
                                text_block_open = true;
                            }
                            try emitAnthropicTextDelta(allocator, stream, block_index, vis);
                        }
                    },
                }
            }
        } else if (in_think_block) {
            try think_buf.appendSlice(allocator, token_text);
            think_tokens += 1;

            while (in_think_block) {
                if (!skipped_think_open) {
                    if (chat_mod.stripLeadingThinkOpenerStepFor(&think_buf, &think_close_tag, &saw_think_open, dialect) == .stripped) {
                        skipped_think_open = true;
                    }
                }

                // A spent budget closes the DELIVERED thinking block; the tail is withheld, never text.
                if (!budget_exhausted and reasoning_budget >= 0 and think_tokens >= reasoning_budget and skipped_think_open) {
                    budget_exhausted = true;
                    if (thinking_block_open) {
                        try closeAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = false;
                        block_index += 1;
                    }
                }

                if (chat_mod.findPlainThinkCloseFor(think_buf.items, think_close_tag, dialect)) |m| {
                    if (!budget_exhausted and m.pos > 0) {
                        var cur: usize = 0;
                        while (chat_mod.nextCleanReasoningChunkFor(think_buf.items[0..m.pos], &cur, dialect)) |chunk| {
                            try ensureAnthropicThinkingOpen(allocator, stream, &block_index, &thinking_block_open, &text_block_open);
                            try emitAnthropicThinkingDelta(allocator, stream, block_index, chunk);
                        }
                    }
                    if (thinking_block_open) {
                        try closeAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = false;
                        block_index += 1;
                    }
                    const after = m.pos + m.len;
                    const trimmed_after = std.mem.trimStart(u8, think_buf.items[after..], "\n ");
                    switch (chat_mod.classifyCloseChannelAfterFor(trimmed_after, dialect)) {
                        .reopen_thought => |tail| {
                            const off = @intFromPtr(tail.ptr) - @intFromPtr(think_buf.items.ptr);
                            chat_mod.consumePrefix(&think_buf, off);
                            skipped_think_open = false;
                            saw_think_open = true;
                            think_close_tag = "<channel|>";
                            continue;
                        },
                        .arm_channel => {
                            think_buf.clearRetainingCapacity();
                            in_think_block = false;
                            skipped_think_open = false;
                            channel_armed = true;
                            think_close_tag = if (m.is_channel) "<channel|>" else "</think>";
                            break;
                        },
                        .content => |c| {
                            var content_after = chat_mod.stripPostCloseMarkersFor(c, dialect);
                            if (dialect == .any or dialect == .muse) {
                                if (chat_mod.museContentHeaderSkip(content_after)) |hl| {
                                    content_after = content_after[hl..];
                                } else if (std.mem.startsWith(u8, content_after, "<|start|>")) {
                                    muse_skip_header = true;
                                    content_after = "";
                                }
                            }
                            if (std.mem.indexOf(u8, content_after, "<|eot|>")) |et| content_after = content_after[0..et];
                            if (std.mem.indexOf(u8, content_after, chat_mod.CTRL_TURN_END)) |ce| content_after = content_after[0..ce];
                            content_after = std.mem.trimStart(u8, content_after, "\n ");
                            if (content_after.len > 0) {
                                content_started = true;
                                if (!text_block_open) {
                                    try openAnthropicTextBlock(stream, block_index);
                                    text_block_open = true;
                                }
                                try emitAnthropicTextDelta(allocator, stream, block_index, content_after);
                            }
                            think_buf.clearRetainingCapacity();
                            in_think_block = false;
                            skipped_think_open = false;
                            think_closed = true;
                            think_close_tag = if (m.is_channel) "<channel|>" else "</think>";
                            break;
                        },
                    }
                } else if (skipped_think_open) {
                    const safe_len = chat_mod.thinkFlushSafeLenFor(think_buf.items, dialect);
                    if (safe_len > 0) {
                        if (!budget_exhausted) {
                            var cur: usize = 0;
                            while (chat_mod.nextCleanReasoningChunkFor(think_buf.items[0..safe_len], &cur, dialect)) |chunk| {
                                try ensureAnthropicThinkingOpen(allocator, stream, &block_index, &thinking_block_open, &text_block_open);
                                try emitAnthropicThinkingDelta(allocator, stream, block_index, chunk);
                            }
                        }
                        chat_mod.consumePrefix(&think_buf, safe_len);
                    }
                    break;
                } else {
                    break;
                }
            }
        } else {
            // Regular content token
            // Muse segment-header skip: <|start|>…<|message|> is never content.
            const was_skipping = muse_skip_header;
            muse_skip_header = chat_mod.museHeaderSkipNext(muse_skip_header, token_text);
            if (was_skipping or muse_skip_header) {
                if (muse_skip_header) try muse_head.appendSlice(allocator, token_text);
                // `<|message|>` resolved a header the model wrote: `to=self` is reasoning.
                if (was_skipping and !muse_skip_header and !content_started and chat_mod.museHeaderOpensReasoning(muse_head.items)) {
                    in_think_block = true;
                    skipped_think_open = true;
                    saw_think_open = true;
                    think_close_tag = "<|eom|>";
                }
                if (!muse_skip_header) muse_head.clearRetainingCapacity();
                continue;
            }
            // A think block the MODEL opens (including mid-text Gemma channel re-opens):
            // seeded before the marker skip so bare openers are never swallowed.
            const first_plain = !seen_plain_token;
            seen_plain_token = true;
            const can_open_think = if (dialect == .bare_think)
                (!content_started and !think_closed and (first_plain or split_thinking))
            else
                (dialect == .gemma or dialect == .any or !content_started);
            if (can_open_think) if (chat_mod.modelThinkOpenerFor(channel_armed, token_text, dialect)) |opener| {
                channel_armed = false;
                in_think_block = true;
                skipped_think_open = false;
                saw_think_open = true;
                try think_buf.appendSlice(allocator, opener);
                continue;
            };
            const can_skip_marker = if (dialect == .bare_think) (split_thinking and !think_closed) else true;
            if (can_skip_marker and chat_mod.isChannelMarkerTokenFor(token_text, dialect)) {
                channel_armed = (dialect == .any or dialect == .gemma) and std.mem.eql(u8, token_text, "<|channel>");
                continue;
            }
            channel_armed = false;
            const vis_token = chat_mod.streamContentLead(token_text, content_started);
            if (vis_token.len == 0) continue;
            content_started = true;
            if (!text_block_open) {
                try openAnthropicTextBlock(stream, block_index);
                text_block_open = true;
            }
            try emitAnthropicTextDelta(allocator, stream, block_index, vis_token);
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
        }
    }

    if (!client_gone and atomic.active()) {
        const tail_em = atomic_stream.finish();
        if (tail_em.reasoning.len > 0) try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, tail_em.reasoning);
        try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
        if (tail_em.content.len > 0) {
            content_started = true;
            if (!text_block_open) {
                try openAnthropicTextBlock(stream, block_index);
                text_block_open = true;
            }
            try emitAnthropicTextDelta(allocator, stream, block_index, tail_em.content);
        }
    }

    // Flush remaining think buffer (including re-opened/template blocks not yet started).
    if (!client_gone and !atomic.active() and !gated_stream and !budget_exhausted and think_buf.items.len > 0 and
        (thinking_block_open or chat_mod.streamTailIsReasoning(in_think_block, prompt_opened_think, saw_think_open)))
    {
        const tail_rc = if (!skipped_think_open) chat_mod.stripLeadingThinkOpenerForEosFor(think_buf.items, dialect) else think_buf.items;
        var cur: usize = 0;
        while (chat_mod.nextCleanReasoningChunkFor(tail_rc, &cur, dialect)) |chunk| {
            try ensureAnthropicThinkingOpen(allocator, stream, &block_index, &thinking_block_open, &text_block_open);
            try emitAnthropicThinkingDelta(allocator, stream, block_index, chunk);
        }
    } else if (!client_gone and !atomic.active() and !gated_stream and think_buf.items.len > 0 and !chat_mod.streamTailIsReasoning(in_think_block, prompt_opened_think, saw_think_open)) {
        const vis_tail = chat_mod.streamContentLead(think_buf.items, content_started);
        if (vis_tail.len > 0) {
            content_started = true;
            if (!text_block_open) {
                try openAnthropicTextBlock(stream, block_index);
                text_block_open = true;
            }
            try emitAnthropicTextDelta(allocator, stream, block_index, vis_tail);
        }
    }
    // The tools branch closes its streamed block after the end-of-stream split below.
    if (!client_gone and !atomic.active() and !gated_stream and thinking_block_open) {
        try closeAnthropicThinkingBlock(allocator, stream, block_index);
        block_index += 1;
    }

    // Post-generation: snapshot stats from whichever source was active.
    ts.finalize();

    // Handle tool calls
    var finish_reason: []const u8 = try anthropicRunFinish(client_gone, stopped, ts.finish_reason);

    if (gated_stream and !client_gone) {
        if (log.isDebug() and text_buf.items.len > 0) {
            log.debug("  raw generated text before tool parse ({d}b): {s}\n", .{ text_buf.items.len, text_buf.items[0..@min(text_buf.items.len, 4000)] });
            if (env.get(.MLX_SERVE_RAW_DUMP_FILE)) |dump_path| {
                appendRawToolDump(std.mem.span(dump_path), tools_json, text_buf.items);
            }
        }
        const norm_owned = if (!atomic.active() and split_thinking and !(think_closed and dialect == .bare_think))
            try chat_mod.normalizeEmbeddedThinkBlocksFor(allocator, text_buf.items, dialect)
        else
            null;
        defer if (norm_owned) |n| allocator.free(n);
        const gen_text: []const u8 = norm_owned orelse text_buf.items;
        const found_calls = if (has_tools and shouldParseToolCalls(ts.finish_details))
            (if (atomic.active())
                (if (!atomic_stream.inThink()) try parseToolCallsForRequestContent(allocator, text_buf.items, tools_json, allow_parallel_tools) else null)
            else if (dialect == .bare_think and think_closed)
                try parseToolCallsForRequestContent(allocator, gen_text, tools_json, allow_parallel_tools)
            else blk: {
                const raw_split = chat_mod.splitThinkBlockKeepingMarkupFor(gen_text, split_thinking, opens_think and !think_closed, dialect);
                break :blk try parseToolCallsForDialect(allocator, gen_text, raw_split.content, dialect, opens_think and !think_closed, tools_json, allow_parallel_tools);
            })
        else
            null;
        if (found_calls) |tool_calls| {
            defer {
                for (tool_calls) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(tool_calls);
            }

            // Close any open text block FIRST, at its own index, before thinking or tool_use blocks.
            if (text_block_open) {
                try sendBlockStop(stream, block_index);
                block_index += 1;
                text_block_open = false;
            }

            if (!atomic.active()) {
                // Once the in-loop split already emitted thinking, the remaining buffer has no
                // template-opened semantics — passing `opens_think` unguarded would misfile it.
                const think_split = chat_mod.splitThinkBlockFor(gen_text, split_thinking, opens_think and !think_closed, dialect);
                const end_rc = if (budget_exhausted or (think_closed and dialect == .bare_think)) "" else think_split.reasoning_content orelse "";
                while (chat_mod.nextUnstreamedCleanReasoningFor(end_rc, &reasoning_streamed, dialect)) |reasoning| {
                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, reasoning);
                    think_tokens += @intCast(countTextTokens(allocator, lm, tok, reasoning));
                }
                try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
            }

            for (tool_calls) |tc| {
                const tc_id = try responses_mod.makeId(stream.io, allocator, "toolu");
                defer allocator.free(tc_id);
                try sendToolUseStart(allocator, stream, block_index, tc_id, tc.name);
                try sendInputJsonDelta(allocator, stream, block_index, tc.arguments);
                try sendBlockStop(stream, block_index);
                block_index += 1;
            }
            finish_reason = toolCallFinishReason(finish_reason);
        } else if (atomic.active() or (dialect == .bare_think and think_closed)) {
            const can_emit = if (atomic.active()) !atomic_stream.inThink() else true;
            if (can_emit and token_slab.items.len > 0) {
                const vis = if (has_tools) chat_mod.trimLeakedToolMarkup(token_slab.items) else token_slab.items;
                const lead = if ((if (atomic.active()) atomic_stream.closed() else true)) chat_mod.streamContentLead(vis, content_started) else vis;
                if (lead.len > 0) {
                    content_started = true;
                    if (!text_block_open) {
                        try openAnthropicTextBlock(stream, block_index);
                        text_block_open = true;
                    }
                    try emitAnthropicTextDelta(allocator, stream, block_index, lead);
                }
            }
        } else {
            {
                const held = try splitHeldThinkSlab(allocator, token_slab.items, split_thinking, opens_think, think_closed, dialect);
                defer held.deinit(allocator);
                const flush_text = held.text;
                const think_split = held.split;
                const end_rc = if (budget_exhausted or (think_closed and dialect == .bare_think)) "" else think_split.reasoning_content orelse "";
                while (chat_mod.nextUnstreamedCleanReasoningFor(end_rc, &reasoning_streamed, dialect)) |reasoning| {
                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, reasoning);
                    think_tokens += @intCast(countTextTokens(allocator, lm, tok, reasoning));
                }
                try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                const tail_content = chat_mod.streamTailContent(flush_text, think_split, content_started);
                if (tail_content.len > 0) {
                    content_started = true;
                    if (!text_block_open) {
                        try openAnthropicTextBlock(stream, block_index);
                        text_block_open = true;
                    }
                    try emitAnthropicTextDelta(allocator, stream, block_index, tail_content);
                }
            }
        }
    }

    const total_prompt = ts.prompt_tokens;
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
            const final_think_tokens: u32 = @intCast(if (atomic.active()) atomic_stream.think_tokens else think_tokens);
            const md = try formatAnthropicMessageDelta(allocator, stop_reason, stop_seq_json, total_prompt, ts.completion_tokens, ts.cached_tokens, final_think_tokens, timings_obj);
            defer allocator.free(md);
            try sendAnthropicEvent(stream, "message_delta", md);
        }
        try sendAnthropicEvent(stream, "message_stop", "{\"type\":\"message_stop\"}");
    }

    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, ts.prompt_tokens, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns);
    log.info("  <- {d}+{d} tokens streamed [{s}] [{s}]\n", .{
        total_prompt, ts.completion_tokens, perf, stop_reason,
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

const HeldThinkSplit = struct {
    norm: ?[]u8,
    text: []const u8,
    split: chat_mod.ThinkSplit,

    fn deinit(self: HeldThinkSplit, allocator: std.mem.Allocator) void {
        if (self.norm) |n| allocator.free(n);
    }
};

/// Normalize and split the held `token_slab` bytes; text before them already went out as text_delta.
fn splitHeldThinkSlab(
    allocator: std.mem.Allocator,
    held: []const u8,
    split_thinking: bool,
    opens_think: bool,
    think_closed: bool,
    dialect: chat_mod.SplitDialect,
) !HeldThinkSplit {
    const norm = if (split_thinking and !(think_closed and dialect == .bare_think))
        try chat_mod.normalizeEmbeddedThinkBlocksFor(allocator, held, dialect)
    else
        null;
    const text = norm orelse held;
    return .{
        .norm = norm,
        .text = text,
        .split = chat_mod.splitThinkBlockFor(text, split_thinking, opens_think and !think_closed, dialect),
    };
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
    const re_bare = try splitHeldThinkSlab(a, "<think>R</think>Rest", true, true, true, .any);
    defer re_bare.deinit(a);
    try testing.expectEqualStrings("R", re_bare.split.reasoning_content.?);
    try testing.expectEqualStrings("Rest", re_bare.split.content);

    const re_gemma = try splitHeldThinkSlab(a, "<|channel>thought\nR<channel|>Rest", true, false, true, .any);
    defer re_gemma.deinit(a);
    try testing.expectEqualStrings("R", re_gemma.split.reasoning_content.?);
    try testing.expectEqualStrings("Rest", re_gemma.split.content);

    const bare_foreign = try splitHeldThinkSlab(a, "<|channel>thought\nR<channel|>Rest", true, true, true, .bare_think);
    defer bare_foreign.deinit(a);
    try testing.expect(bare_foreign.split.reasoning_content == null);
    try testing.expectEqualStrings("<|channel>thought\nR<channel|>Rest", bare_foreign.split.content);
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

    // 1. Bare re-opened opener before EOS flushes nothing and never opens a thinking block.
    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator) !void {
                var idx: u32 = 0;
                var thinking_open = false;
                var text_open = false;
                const buf = "<|channel>thought\n";
                if (chat_mod.streamTailIsReasoning(true, false, true)) {
                    const tail_rc = chat_mod.stripLeadingThinkOpenerForEos(buf);
                    var cur: usize = 0;
                    while (chat_mod.nextCleanReasoningChunk(tail_rc, &cur)) |chunk| {
                        try ensureAnthropicThinkingOpen(al, conn, &idx, &thinking_open, &text_open);
                        try emitAnthropicThinkingDelta(al, conn, idx, chunk);
                    }
                }
                if (thinking_open) try closeAnthropicThinkingBlock(al, conn, idx);
            }
        }.run, .{a});
        defer a.free(raw);
        try testing.expectEqualStrings("", raw);
    }

    // 2. `.reopen_thought` tail with reasoning before EOS closes text block and flushes thinking cleanly.
    {
        const raw = try capture(a, struct {
            fn run(conn: *Conn, al: std.mem.Allocator) !void {
                var idx: u32 = 0;
                var thinking_open = false;
                var text_open = false;
                try openAnthropicTextBlock(conn, idx);
                text_open = true;
                try emitAnthropicTextDelta(al, conn, idx, "Answer 1.");
                const buf = "<|channel>thought\nSecond.";
                if (chat_mod.streamTailIsReasoning(true, false, true)) {
                    const tail_rc = chat_mod.stripLeadingThinkOpenerForEos(buf);
                    var cur: usize = 0;
                    while (chat_mod.nextCleanReasoningChunk(tail_rc, &cur)) |chunk| {
                        try ensureAnthropicThinkingOpen(al, conn, &idx, &thinking_open, &text_open);
                        try emitAnthropicThinkingDelta(al, conn, idx, chunk);
                    }
                }
                if (thinking_open) try closeAnthropicThinkingBlock(al, conn, idx);
            }
        }.run, .{a});
        defer a.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "<|channel>thought") == null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"thinking\":\"Second.\"") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"index\":0") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "\"index\":1") != null);
    }
}
