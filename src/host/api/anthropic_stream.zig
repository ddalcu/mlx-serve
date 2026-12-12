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
const promptOpensThink = @import("../chat/reasoning/request.zig").promptOpensThink;
const promptOpensMuseHeader = @import("../chat/reasoning/request.zig").promptOpensMuseHeader;
const reasoningDialect = @import("../chat/reasoning/request.zig").reasoningDialect;
const toolCallFinishReason = @import("../chat/tools/pipeline.zig").toolCallFinishReason;
const shouldParseToolCalls = @import("../chat/tools/pipeline.zig").shouldParseToolCalls;
const appendRawToolDump = @import("../chat/tools/pipeline.zig").appendRawToolDump;
const parseToolCallsForRequest = @import("../chat/tools/pipeline.zig").parseToolCallsForRequest;
const toolParseText = @import("../chat/tools/pipeline.zig").toolParseText;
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
    const prompt_opened_think = promptOpensThink(allocator, lm, tok, prompt_ids);
    const opens_think = prompt_opened_think;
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
    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    var in_think_block = prompt_opened_think and !constrained_proto;
    var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
    defer if (delivery) |*d| d.deinit(allocator);
    // Set once the buffered think block has been split + emitted (tools
    // branch). Releases the buffer hold AND tells the end-of-stream split
    // that the remaining text has no template-opened semantics.
    var think_closed = false;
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
    // Reasoning tokens so far: the budget counts them, and message_delta reports them as thinking_tokens.
    var think_tokens: i32 = 0;
    var budget_exhausted = false;

    // Opt-in early tool_use header: once the buffered stream's first call
    // parses with a delimiter-stable name, its content_block_start emits and
    // the wait for a long call's arguments shows as an open block instead of
    // silence. The arguments still ship whole, repaired, at the end.
    const tool_header_early = env.on(.MLX_SERVE_TOOL_HEADER_EARLY);
    var tool_header_sent = false;
    // Copy of the name shipped in the early header (calls[0].name is freed
    // with the parse result, so the retract check needs its own bytes).
    var tool_header_early_name: ?[]u8 = null;
    defer if (tool_header_early_name) |n| allocator.free(n);
    // Reparse bound: a prose lead-in must not reparse the whole buffer per
    // delimiter token. The parse runs only once the buffer contains a byte
    // that can begin any dialect's opener (`<` or `{`) and at most every
    // 256 new bytes after the last attempt.
    var tool_scan_has_opener = false;
    var tool_parse_next_len: usize = 0;

    var text_buf = std.ArrayList(u8).empty;
    var stop_stream: StopStream = .{};
    defer stop_stream.deinit(allocator);
    defer text_buf.deinit(allocator);
    var raw_buf = std.ArrayList(u8).empty;
    defer raw_buf.deinit(allocator);
    var tok_buf = std.ArrayList(u8).empty;
    defer tok_buf.deinit(allocator);
    // Memoized marker scan for the think gate. Owned BESIDE text_buf and reset
    // with it — the gate is otherwise O(buffer) per token for as long as a
    // think block is open and unclosed (47.99 us/token at 113 KB).
    var think_scan: chat_mod.ThinkScan = .{};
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
                try raw_buf.appendSlice(allocator, utf8_carry[0..utf8_carry_len]);
                utf8_carry_len = 0;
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
            if (raw_buf.items.len == 0) continue;
            break :blk raw_buf.items;
        } else try stop_stream.takeHeldInto(allocator, &raw_buf);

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
            const maybe_tool = chat_mod.streamShouldBufferForTools(buf);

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
                            const so_far = chat_mod.splitThinkBlock(buf, true, opens_think);
                            if (so_far.reasoning_content) |split_rc| {
                                const rc = chat_mod.streamableReasoning(split_rc);
                                if (chat_mod.unstreamedReasoning(rc, reasoning_streamed)) |fresh| {
                                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, fresh);
                                    reasoning_streamed = rc.len;
                                    think_tokens += 1;
                                    if (reasoning_budget >= 0 and think_tokens >= reasoning_budget) {
                                        budget_exhausted = true;
                                        try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                                    }
                                }
                            }
                        }
                    },
                    .split_think => {
                        // Complete think block — split once: thinking block
                        // first, then the visible remainder as text. Reasoning
                        // ships regardless of the request's thinking flag.
                        const split = splitHeldThinkBytes(buf, token_slab.items.len, opens_think, think_closed);
                        if (chat_mod.unstreamedReasoning(if (budget_exhausted) "" else split.reasoning_content orelse "", reasoning_streamed)) |rest| {
                            try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, rest);
                            think_tokens += @intCast(countTextTokens(allocator, lm, tok, rest));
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
                            // Skip bare think/channel tags that leak without a block
                            if (chat_mod.isChannelMarkerToken(tt)) {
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
            } else if (tool_header_early and !tool_header_sent and nameDelimiterToken(token_text)) {
                // Buffered for tool detection. The one chokepoint parses the
                // partial buffer — a call it returns exists, so its header can
                // emit once the name reads delimiter-stable. Later calls in
                // the same reply keep the end-of-stream emit.
                //
                // Quadratic bound: without an opener byte in the buffer (a
                // long prose lead-in) the parse never runs, and once it runs
                // it reruns at most every 256 new bytes, not per delimiter.
                if (!tool_scan_has_opener and toolHeaderOpenerCandidate(token_text)) tool_scan_has_opener = true;
                if (toolHeaderParseDue(tool_scan_has_opener, text_buf.items.len, tool_parse_next_len)) {
                    tool_parse_next_len = text_buf.items.len + 256;
                    if (try parseToolCallsForRequest(allocator, toolParseText(text_buf.items, opens_think and !think_closed), tools_json, allow_parallel_tools)) |calls| {
                        defer {
                            for (calls) |tc| {
                                allocator.free(tc.name);
                                allocator.free(tc.arguments);
                            }
                            allocator.free(calls);
                        }
                        if (calls.len > 0 and toolCallNameStable(text_buf.items, calls[0].name)) {
                            if (text_block_open) {
                                try sendBlockStop(stream, block_index);
                                text_block_open = false;
                                block_index += 1;
                            }
                            try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                            const tc_id = try responses_mod.makeId(stream.io, allocator, "toolu");
                            defer allocator.free(tc_id);
                            try sendToolUseStart(allocator, stream, block_index, tc_id, calls[0].name);
                            tool_header_sent = true;
                            tool_header_early_name = try allocator.dupe(u8, calls[0].name);
                        }
                    }
                }
            }
        } else if (in_think_block) {
            // Thinking block handling. Also covers thinking-off +
            // template-opened (LFM2.5 class): the block streams as thinking
            // deltas instead of being paid for and dropped.
            try think_buf.appendSlice(allocator, token_text);
            think_tokens += 1;

            if (!skipped_think_open and (think_buf.items.len >= 7 or chat_mod.cannotOpenThink(think_buf.items))) {
                if (chat_mod.thinkOpenTagLenAt(think_buf.items)) |olen| {
                    var skip: usize = olen;
                    while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                    consumePrefix(&think_buf, skip);
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                } else if (std.mem.startsWith(u8, think_buf.items, "<|content_thinking|>")) {
                    // Inkling thinking message — closes at <|end_message|>.
                    think_close_tag = "<|end_message|>";
                    var skip: usize = "<|content_thinking|>".len;
                    while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                    consumePrefix(&think_buf, skip);
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                } else if (think_buf.items.len >= 17 and std.mem.startsWith(u8, think_buf.items, "<|channel>thought")) {
                    think_close_tag = "<channel|>";
                    var skip: usize = 17;
                    while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                    consumePrefix(&think_buf, skip);
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                } else if (chat_mod.harmonyThinkOpenerAt(think_buf.items) == .analysis) {
                    // gpt_oss: `[<|start|>assistant]<|channel|>analysis<|message|>`
                    // opens a reasoning segment that closes at <|end|>. Consume
                    // the header — every byte of it is ordinary text, and the
                    // close matcher below assumes reasoning starts at byte 0.
                    const skip = switch (chat_mod.harmonyThinkOpenerAt(think_buf.items)) {
                        .analysis => |hl| hl,
                        else => unreachable,
                    };
                    think_close_tag = "<|end|>";
                    var skip2 = skip;
                    while (skip2 < think_buf.items.len and think_buf.items[skip2] == '\n') skip2 += 1;
                    consumePrefix(&think_buf, skip2);
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                } else if (chat_mod.harmonyThinkOpenerAt(think_buf.items) == .growing) {
                    // Harmony header still arriving — wait, or `<|channel|>anal`
                    // leaks as reasoning.
                } else if (chat_mod.museThinkOpenerAt(think_buf.items) == .self_opened) {
                    // Muse-Glimmer reasoning segment (` to=self<|message|>`) —
                    // closes at <|eom|>. The direct-answer header closes via
                    // the muse arm in the close matcher below.
                    const mskip = switch (chat_mod.museThinkOpenerAt(think_buf.items)) {
                        .self_opened => |hl| hl,
                        else => unreachable,
                    };
                    think_close_tag = "<|eom|>";
                    var skip: usize = mskip;
                    while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
                    consumePrefix(&think_buf, skip);
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                } else if (chat_mod.museThinkOpenerAt(think_buf.items) == .growing) {
                    // Muse header still arriving token by token — wait.
                } else if (think_buf.items.len < 17 and std.mem.startsWith(u8, "<|channel>thought", think_buf.items)) {
                    // Partial prefix of `<|channel>thought` — wait for more tokens.
                } else if (think_buf.items.len < 32 and chat_mod.endsWithPartialThinkOpen(think_buf.items)) {
                    // Still a growing suffixed opener (`<think:opensou`) — wait.
                } else {
                    // No opener in the model's output — template injected one.
                    // Stay in the think block; close tag is detected dynamically.
                    skipped_think_open = true;
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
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

            // Check for the close tag — accept whichever appears first
            // (indexOfThinkCloseTag covers bare AND Hy3-suffixed </think…>).
            const think_match = chat_mod.indexOfThinkCloseTag(think_buf.items, 0);
            const channel_pos = std.mem.indexOf(u8, think_buf.items, "<channel|>");
            // Inkling: <|end_message|> closes the thinking message (gated on
            // the opener having switched think_close_tag); a leading
            // <|content_text|> is a DIRECT answer — empty reasoning.
            const inkling_pos: ?usize = blk_i: {
                if (std.mem.startsWith(u8, think_buf.items, "<|content_text|>")) break :blk_i 0;
                if (std.mem.eql(u8, think_close_tag, "<|end_message|>")) {
                    if (std.mem.indexOf(u8, think_buf.items, "<|end_message|>")) |p| break :blk_i p;
                }
                break :blk_i null;
            };
            const inkling_len: usize = if (inkling_pos != null and inkling_pos.? == 0 and std.mem.startsWith(u8, think_buf.items, "<|content_text|>")) "<|content_text|>".len else "<|end_message|>".len;
            // Muse: a resolved non-self header is a DIRECT answer — close at 0
            // with empty reasoning; a reasoning segment closes at its <|eom|>
            // (gated on the muse opener having latched think_close_tag).
            const muse_close: ?struct { pos: usize, len: usize } = blk_m: {
                switch (chat_mod.museThinkOpenerAt(think_buf.items)) {
                    .direct => |hl| break :blk_m .{ .pos = 0, .len = hl },
                    else => {},
                }
                if (std.mem.eql(u8, think_close_tag, "<|eom|>")) {
                    if (std.mem.indexOf(u8, think_buf.items, "<|eom|>")) |p| break :blk_m .{ .pos = p, .len = "<|eom|>".len };
                }
                break :blk_m null;
            };
            // Harmony (gpt_oss): the analysis channel closes at <|end|> (or
            // <|return|>, if the model skipped straight to a return). Its
            // reasoning also has a HEADER prefix to drop, which the pos/len
            // shape can't express — `harmony_reason_from` below carries that.
            const harmony_close: ?struct { pos: usize, len: usize } = blk_h: {
                if (!std.mem.eql(u8, think_close_tag, "<|end|>")) break :blk_h null;
                if (std.mem.indexOf(u8, think_buf.items, "<|end|>")) |q|
                    break :blk_h .{ .pos = q, .len = "<|end|>".len };
                // The model can skip straight to the return without an <|end|>.
                if (std.mem.indexOf(u8, think_buf.items, "<|return|>")) |q|
                    break :blk_h .{ .pos = q, .len = "<|return|>".len };
                break :blk_h null;
            };
            const close_match: ?struct { pos: usize, len: usize, is_channel: bool } = blk: {
                if (harmony_close) |m| break :blk .{ .pos = m.pos, .len = m.len, .is_channel = false };
                if (muse_close) |m| break :blk .{ .pos = m.pos, .len = m.len, .is_channel = false };
                if (inkling_pos) |p| break :blk .{ .pos = p, .len = inkling_len, .is_channel = false };
                if (think_match == null and channel_pos == null) break :blk null;
                if (think_match == null) break :blk .{ .pos = channel_pos.?, .len = "<channel|>".len, .is_channel = true };
                if (channel_pos == null) break :blk .{ .pos = think_match.?.pos, .len = think_match.?.len, .is_channel = false };
                if (think_match.?.pos <= channel_pos.?) break :blk .{ .pos = think_match.?.pos, .len = think_match.?.len, .is_channel = false };
                break :blk .{ .pos = channel_pos.?, .len = "<channel|>".len, .is_channel = true };
            };

            if (close_match) |m| {
                if (thinking_block_open and m.pos > 0) {
                    try emitAnthropicThinkingDelta(allocator, stream, block_index, think_buf.items[0..m.pos]);
                }
                if (thinking_block_open) {
                    try closeAnthropicThinkingBlock(allocator, stream, block_index);
                    thinking_block_open = false;
                    block_index += 1;
                }
                const after = m.pos + m.len;
                var content_after = std.mem.trimStart(u8, think_buf.items[after..], "\n ");
                if (std.mem.startsWith(u8, content_after, "<|channel>\n")) content_after = content_after[11..];
                if (std.mem.startsWith(u8, content_after, "<|channel>")) content_after = content_after[10..];
                if (std.mem.startsWith(u8, content_after, "<|message_model|>")) content_after = content_after["<|message_model|>".len..];
                if (std.mem.startsWith(u8, content_after, "<|content_text|>")) content_after = content_after["<|content_text|>".len..];
                // Harmony: the answer arrives as a whole new segment —
                // `<|start|>assistant<|channel|>final<|message|>` — and every
                // byte of that header is ordinary text that would otherwise
                // ride out as content.
                content_after = chat_mod.stripHarmonySegmentHeader(content_after);
                if (std.mem.indexOf(u8, content_after, "<|end_message|>")) |em| content_after = content_after[0..em];
                // Muse next-segment header: strip when complete, arm the
                // plain-arm skip when still arriving.
                if (chat_mod.museContentHeaderSkip(content_after)) |hl| {
                    content_after = content_after[hl..];
                } else if (std.mem.startsWith(u8, content_after, "<|start|>")) {
                    muse_skip_header = true;
                    content_after = "";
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
                think_close_tag = if (m.is_channel) "<channel|>" else "</think>";
            } else if (skipped_think_open) {
                // Hold back a still-growing partial close tag (suffixed forms
                // included), then back off to a UTF-8 boundary — a cut mid-
                // codepoint ships a lone continuation byte in the delta JSON.
                var safe_len = think_buf.items.len - chat_mod.partialThinkCloseSuffixLen(think_buf.items);
                while (safe_len > 0 and safe_len < think_buf.items.len and (think_buf.items[safe_len] & 0xC0) == 0x80) safe_len -= 1;
                if (safe_len > 0) {
                    if (thinking_block_open) try emitAnthropicThinkingDelta(allocator, stream, block_index, think_buf.items[0..safe_len]);
                    consumePrefix(&think_buf, safe_len);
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
                    think_close_tag = "<|eom|>";
                    if (!thinking_block_open) {
                        try openAnthropicThinkingBlock(allocator, stream, block_index);
                        thinking_block_open = true;
                    }
                }
                if (!muse_skip_header) muse_head.clearRetainingCapacity();
                continue;
            }
            // A think block the MODEL opens: seeded like a template-injected one.
            // Checked before the marker skip, which would swallow a bare `<think>`.
            if (!content_started) if (chat_mod.modelThinkOpener(channel_armed, token_text)) |opener| {
                channel_armed = false;
                in_think_block = true;
                try think_buf.appendSlice(allocator, opener);
                continue;
            };
            if (chat_mod.isChannelMarkerToken(token_text)) {
                channel_armed = !content_started and std.mem.eql(u8, token_text, "<|channel>");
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

    // Flush remaining think buffer
    if (!client_gone and thinking_block_open and think_buf.items.len > 0) {
        try emitAnthropicThinkingDelta(allocator, stream, block_index, think_buf.items);
    }
    // The tools branch closes its streamed block after the end-of-stream split below.
    if (!client_gone and !gated_stream and thinking_block_open) {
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
        // Merge re-opened mid-text thought channels into the leading block so
        // the split/parse below never leaks raw tags (Gemma 12B re-opens
        // channels mid-turn — observed live via Claude Code on this surface).
        const norm_owned = try chat_mod.normalizeEmbeddedThinkBlocks(allocator, text_buf.items);
        defer if (norm_owned) |n| allocator.free(n);
        const gen_text: []const u8 = norm_owned orelse text_buf.items;
        const found_calls = if (has_tools and shouldParseToolCalls(ts.finish_details)) try parseToolCallsForRequest(allocator, toolParseText(gen_text, opens_think and !think_closed), tools_json, allow_parallel_tools) else null;
        if (found_calls) |tool_calls| {
            defer {
                for (tool_calls) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(tool_calls);
            }

            // Close any open text block FIRST, at its own index. The old
            // order emitted the thinking block's start while the text block
            // still held this index, then stopped the text block at a
            // never-started index — Claude Code aborted the turn with
            // "API Error: Content block not found".
            if (text_block_open) {
                try sendBlockStop(stream, block_index);
                block_index += 1;
                text_block_open = false;
            }

            // Early-header reconciliation. A header the final parse did not
            // confirm retracts with an SSE error — clients abort on error
            // instead of executing a call the model never made, and a
            // retracted stream cannot pour call B's arguments under call A's
            // name. A confirmed header's opened block takes call 0's
            // arguments and closes here, so the thinking emit below never
            // opens a block at the still-open tool_use index.
            if (!try reconcileEarlyToolHeader(allocator, stream, &block_index, tool_header_sent, tool_header_early_name, tool_calls)) return;

            // Emit thinking from buffered text if present — delivery does not
            // key on the request's thinking flag. Once the in-loop split
            // already emitted it, the remaining buffer has no template-opened
            // semantics — passing `opens_think` unguarded would misfile the
            // visible tail as reasoning.
            {
                const think_split = chat_mod.splitThinkBlock(gen_text, true, opens_think and !think_closed);
                if (chat_mod.unstreamedReasoning(if (budget_exhausted) "" else think_split.reasoning_content orelse "", reasoning_streamed)) |reasoning| {
                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, reasoning);
                    think_tokens += @intCast(countTextTokens(allocator, lm, tok, reasoning));
                }
                try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
            }

            for (tool_calls, 0..) |tc, ci| {
                if (tool_header_sent and ci == 0) continue;
                const tc_id = try responses_mod.makeId(stream.io, allocator, "toolu");
                defer allocator.free(tc_id);
                try sendToolUseStart(allocator, stream, block_index, tc_id, tc.name);
                try sendInputJsonDelta(allocator, stream, block_index, tc.arguments);
                try sendBlockStop(stream, block_index);
                block_index += 1;
            }
            finish_reason = toolCallFinishReason(finish_reason);
        } else {
            if (tool_header_sent) {
                // No final parse result at all — the early header is
                // unconfirmed, same retraction contract.
                try sendAnthropicEvent(stream, "error", tool_header_retract_json);
                return;
            }
            // No tool calls — flush buffered tokens, splitting thinking from
            // content regardless of the request's thinking flag (split.content
            // passes trimLeakedToolMarkup, so the unparsed-markup cut the old
            // thinking-off arm did still happens).
            {
                const flush_norm = try chat_mod.normalizeEmbeddedThinkBlocks(allocator, token_slab.items);
                defer if (flush_norm) |n| allocator.free(n);
                const flush_text: []const u8 = flush_norm orelse token_slab.items;
                const think_split = chat_mod.splitThinkBlock(flush_text, true, opens_think and !think_closed);
                if (chat_mod.unstreamedReasoning(if (budget_exhausted) "" else think_split.reasoning_content orelse "", reasoning_streamed)) |reasoning| {
                    try sendAnthropicThinking(allocator, stream, &block_index, &thinking_block_open, &text_block_open, reasoning);
                    think_tokens += @intCast(countTextTokens(allocator, lm, tok, reasoning));
                }
                try endAnthropicThinking(allocator, stream, &block_index, &thinking_block_open);
                if (think_split.content.len > 0) {
                    content_started = true;
                    if (!text_block_open) {
                        try openAnthropicTextBlock(stream, block_index);
                        text_block_open = true;
                    }
                    try emitAnthropicTextDelta(allocator, stream, block_index, think_split.content);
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
            const md = try formatAnthropicMessageDelta(allocator, stop_reason, stop_seq_json, total_prompt, ts.completion_tokens, ts.cached_tokens, @intCast(think_tokens), timings_obj);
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

fn consumePrefix(buf: *std.ArrayList(u8), n: usize) void {
    const rem = buf.items.len - n;
    if (rem > 0) std.mem.copyForwards(u8, buf.items[0..rem], buf.items[n..]);
    buf.shrinkRetainingCapacity(rem);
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

/// Stream reasoning into the thinking block at `index`, opening it on first use after closing an open text block.
fn sendAnthropicThinking(allocator: std.mem.Allocator, stream: *Conn, index: *u32, open: *bool, text_open: *bool, thinking: []const u8) !void {
    if (!open.*) {
        if (text_open.*) {
            try sendBlockStop(stream, index.*);
            text_open.* = false;
            index.* += 1;
        }
        try openAnthropicThinkingBlock(allocator, stream, index.*);
        open.* = true;
    }
    try emitAnthropicThinkingDelta(allocator, stream, index.*, thinking);
}

/// Split only the held tail bytes at the end of `buf`: text before them already went out as text_delta.
fn splitHeldThinkBytes(buf: []const u8, held_len: usize, opens_think: bool, think_closed: bool) chat_mod.ThinkSplit {
    return chat_mod.splitThinkBlock(buf[buf.len - held_len ..], true, opens_think and !think_closed);
}

/// Split only the held tokens at the end of `buf`: text before them already went out as text_delta.
fn splitHeldThink(buf: []const u8, held_tokens: []const []const u8, opens_think: bool, think_closed: bool) chat_mod.ThinkSplit {
    var held: usize = 0;
    for (held_tokens) |t| held += t.len;
    return splitHeldThinkBytes(buf, held, opens_think, think_closed);
}

/// Close the thinking block if one is open and move past its index.
fn endAnthropicThinking(allocator: std.mem.Allocator, stream: *Conn, index: *u32, open: *bool) !void {
    if (!open.*) return;
    try closeAnthropicThinkingBlock(allocator, stream, index.*);
    open.* = false;
    index.* += 1;
}

/// The SSE error payload retracting an early tool_use header the end-of-
/// stream parse could not confirm. Clients abort on error instead of
/// executing a call the model never made; the caller returns before any
/// finish_reason, so a retracted stream never says tool_use.
const tool_header_retract_json =
    "{\"type\":\"error\",\"error\":{\"type\":\"runtime_error\",\"message\":\"early tool_use header retracted: the model's final tool parse did not confirm it\"}}";

/// Reconcile an early tool_use header against the final parse. A confirmed
/// header — the parse's first call carries the shipped name — pours that
/// call's arguments into the still-open block and closes it, freeing the
/// index before thinking or later calls emit there. Anything else (no
/// calls, a renamed first call, a lost early name) retracts the stream with
/// an SSE error and returns false; the caller returns without a stop reason.
fn reconcileEarlyToolHeader(
    allocator: std.mem.Allocator,
    stream: *Conn,
    block_index: *u32,
    tool_header_sent: bool,
    early_name: ?[]const u8,
    tool_calls: []const chat_mod.ParsedToolCall,
) !bool {
    if (!tool_header_sent) return true;
    const confirmed = tool_calls.len > 0 and early_name != null and
        std.mem.eql(u8, tool_calls[0].name, early_name.?);
    if (!confirmed) {
        try sendAnthropicEvent(stream, "error", tool_header_retract_json);
        return false;
    }
    try sendInputJsonDelta(allocator, stream, block_index.*, tool_calls[0].arguments);
    try sendBlockStop(stream, block_index.*);
    block_index.* += 1;
    return true;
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
    const held = [_][]const u8{ "<think>", "R", "</think>", "Rest" };
    const split = splitHeldThink("Visible text <think>R</think>Rest", &held, true, true);
    try testing.expectEqualStrings("R", split.reasoning_content.?);
    try testing.expectEqualStrings("Rest", split.content);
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

/// A tool-call NAME only completes at a structural delimiter, so the
/// mid-stream parse is only worth a token that carries one. The same token
/// must also carry a byte that can begin any tool-call dialect's opener
/// (`<` or `{`) — a prose lead-in without one never reaches the parser.
fn toolHeaderOpenerCandidate(token: []const u8) bool {
    return std.mem.indexOfAny(u8, token, "<{") != null;
}

fn nameDelimiterToken(token: []const u8) bool {
    return std.mem.indexOfAny(u8, token, "\"'>}=,: \t\n\r") != null;
}

/// Reparse bound for the early tool header. The partial parse runs only
/// once the buffered text contains a byte that can begin any dialect's
/// opener (`<` for XML-shaped dialects, `{` for bare-JSON and raw-JSON
/// inference) and only every `next_len - buf_len` bytes after the last
/// attempt — a prose lead-in pays zero parses.
fn toolHeaderParseDue(has_opener: bool, buf_len: usize, next_parse_len: usize) bool {
    return has_opener and buf_len >= next_parse_len;
}

test "toolHeaderParseDue: no opener, no parse — prose lead-in is free" {
    try std.testing.expect(!toolHeaderParseDue(false, 4096, 0));
    try std.testing.expect(toolHeaderParseDue(true, 4096, 0));
    try std.testing.expect(!toolHeaderParseDue(true, 255, 256));
    try std.testing.expect(toolHeaderParseDue(true, 256, 256));
}

test "toolHeaderOpenerCandidate: flags the bytes that can begin an opener" {
    try std.testing.expect(toolHeaderOpenerCandidate("<function="));
    try std.testing.expect(toolHeaderOpenerCandidate("{\"name\""));
    try std.testing.expect(!toolHeaderOpenerCandidate("plain words "));
    try std.testing.expect(!toolHeaderOpenerCandidate(""));
}

/// A name the parser read mid-stream is safe to ship once the byte after its
/// last occurrence is a structural delimiter — a truncated `{"name":"Wri`
/// reads no name at all, but a bare `<function=Wri` reads one that would
/// change when the rest arrives.
fn toolCallNameStable(buf: []const u8, name: []const u8) bool {
    const idx = std.mem.lastIndexOf(u8, buf, name) orelse return false;
    const after = idx + name.len;
    if (after >= buf.len) return false;
    return switch (buf[after]) {
        '"', '\'', '>', '<', ',', '}', ']', ':', ' ', '\t', '\n', '\r' => true,
        else => false,
    };
}

test "toolCallNameStable: a name is shippable only behind a delimiter" {
    try std.testing.expect(!toolCallNameStable("<function=Wri", "Wri"));
    try std.testing.expect(toolCallNameStable("<function=Write>", "Write"));
    try std.testing.expect(toolCallNameStable("<function=Write content=", "Write"));
    try std.testing.expect(toolCallNameStable("{\"name\":\"Write\",\"arguments\":{", "Write"));
    try std.testing.expect(!toolCallNameStable("{\"name\":\"Wri", "Wri"));
    try std.testing.expect(toolCallNameStable("<invoke name=\"Write\">", "Write"));
    // A name that appears nowhere is never stable.
    try std.testing.expect(!toolCallNameStable("<tool_call>{}", "Write"));
}

test "nameDelimiterToken: only delimiter-bearing tokens can complete a name" {
    try std.testing.expect(nameDelimiterToken("\">"));
    try std.testing.expect(nameDelimiterToken("Write>"));
    try std.testing.expect(!nameDelimiterToken("rite"));
    try std.testing.expect(nameDelimiterToken("\""));
}

const ReconcileResult = struct { raw: []u8, ok: bool, index: u32 };

/// Drive the mid-stream tool_use emit plus the end-of-stream reconcile over a
/// socketpair and return the wire bytes, the helper verdict, and the index it
/// left — the same calls handleAnthropicStreaming makes.
fn captureReconcile(
    a: std.mem.Allocator,
    sent_name: []const u8,
    early_name: ?[]const u8,
    tool_calls: []const chat_mod.ParsedToolCall,
) !ReconcileResult {
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    var index: u32 = 0;
    try sendToolUseStart(a, &conn, index, "toolu_1", sent_name);
    const ok = try reconcileEarlyToolHeader(a, &conn, &index, true, early_name, tool_calls);
    _ = std.c.close(sv[0]);
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.recv(sv[1], &buf, buf.len, 0);
        if (n <= 0) break;
        try out.appendSlice(a, buf[0..@intCast(n)]);
    }
    _ = std.c.close(sv[1]);
    return .{ .raw = try out.toOwnedSlice(a), .ok = ok, .index = index };
}

/// Assert the `type` of every SSE data payload on the wire, in order.
fn expectSseTypes(a: std.mem.Allocator, raw: []const u8, expected: []const []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var types: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const ev = try std.json.parseFromSliceLeaky(std.json.Value, aa, line["data: ".len..], .{});
        try types.append(aa, ev.object.get("type").?.string);
    }
    try testing.expectEqual(expected.len, types.items.len);
    for (expected, types.items) |e, t| try testing.expectEqualStrings(e, t);
}

test "early tool header: a confirmed call pours its arguments into the opened block" {
    const a = testing.allocator;
    const calls = [_]chat_mod.ParsedToolCall{.{ .name = "Write", .arguments = "{\"file_path\":\"/tmp/a\"}" }};
    const r = try captureReconcile(a, "Write", "Write", &calls);
    defer a.free(r.raw);
    try testing.expect(r.ok);
    try testing.expectEqual(@as(u32, 1), r.index);
    try expectSseTypes(a, r.raw, &.{ "content_block_start", "content_block_delta", "content_block_stop" });
    try testing.expect(std.mem.containsAtLeast(u8, r.raw, 1, "\"type\":\"input_json_delta\""));
    try testing.expect(std.mem.containsAtLeast(u8, r.raw, 1, "file_path"));
}

test "early tool header: an unconfirmed header retracts with SSE error and no stop reason" {
    const a = testing.allocator;
    const no_calls = [_]chat_mod.ParsedToolCall{};
    const renamed = [_]chat_mod.ParsedToolCall{.{ .name = "Read", .arguments = "{}" }};
    // No call in the final parse, and a first call renamed since the header —
    // both end the stream with the same error event and no finish_reason.
    for ([_][]const chat_mod.ParsedToolCall{ &no_calls, &renamed }) |calls| {
        const r = try captureReconcile(a, "Write", "Write", calls);
        defer a.free(r.raw);
        try testing.expect(!r.ok);
        try testing.expectEqual(@as(u32, 0), r.index);
        try expectSseTypes(a, r.raw, &.{ "content_block_start", "error" });
        try testing.expect(std.mem.containsAtLeast(u8, r.raw, 1, "early tool_use header retracted"));
        try testing.expect(!std.mem.containsAtLeast(u8, r.raw, 1, "\"type\":\"input_json_delta\""));
        try testing.expect(!std.mem.containsAtLeast(u8, r.raw, 1, "stop_reason"));
    }
}

test "early tool header: lever off is a no-op at the reconcile" {
    const a = testing.allocator;
    const calls = [_]chat_mod.ParsedToolCall{
        .{ .name = "Write", .arguments = "{}" },
        .{ .name = "Read", .arguments = "{}" },
    };
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    var index: u32 = 0;
    // tool_header_sent=false: nothing emits at the reconcile — the caller's
    // per-call loop produces every block itself.
    try testing.expect(try reconcileEarlyToolHeader(a, &conn, &index, false, null, &calls));
    try testing.expectEqual(@as(u32, 0), index);
    _ = std.c.close(sv[0]);
    var buf: [256]u8 = undefined;
    try testing.expect(std.c.recv(sv[1], &buf, buf.len, std.c.MSG.DONTWAIT) <= 0);
}
