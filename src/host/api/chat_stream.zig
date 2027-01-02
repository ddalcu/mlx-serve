//! StreamMode, StreamingTokenStream; handleStreamingGeneration

const auth = @import("../http/auth.zig");
const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const generate_mod = @import("../../sdk/request/request.zig");
const chat_mod = @import("../chat/chat.zig");
const rp_mod = @import("../../sdk/grammar/protocol.zig");
const log = @import("../../sdk/util/log.zig");
const responses_mod = @import("responses/model.zig");
const MediaSpan = @import("../../sdk/kv/media_span.zig").MediaSpan;
const mlx_engine = @import("../engines/mlx.zig");
const Stream = @import("../engines/stream.zig").Stream;
const abi = @import("../../abi/engine.zig");
const crt = @import("../../sdk/util/crt.zig");
const model_registry_mod = @import("../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const io_util = @import("../../sdk/util/io_util.zig");
const nowMs = io_util.nowMs;
const Stopwatch = io_util.Stopwatch;
const testing = std.testing;
const http_server = @import("../http/server.zig");

const Conn = @import("../http/conn.zig").Conn;
const capture = @import("../media_jobs/plugin/test_conn.zig").capture;
const resolveKvAttnFlags = @import("request_options.zig").resolveKvAttnFlags;
const mtpCapable = @import("request_options.zig").mtpCapable;
const getTimeoutNs = @import("../http/server.zig").getTimeoutNs;
const Utf8Carry = @import("tokenize.zig").Utf8Carry;
const countTextTokens = @import("tokenize.zig").countTextTokens;
const promptOpensMuseHeader = @import("../chat/reasoning/request.zig").promptOpensMuseHeader;
const resolveReasoningPolicy = @import("../chat/reasoning/request.zig").resolveReasoningPolicy;
const toolCallFinishReason = @import("../chat/tools/pipeline.zig").toolCallFinishReason;
const streamToolCallDelta = @import("../chat/tools/pipeline.zig").streamToolCallDelta;
const shouldParseToolCalls = @import("../chat/tools/pipeline.zig").shouldParseToolCalls;
const appendRawToolDump = @import("../chat/tools/pipeline.zig").appendRawToolDump;
const parseToolCallsFromPlan = @import("../chat/tools/pipeline.zig").parseToolCallsFromPlan;
const slotFailure = @import("../http/errors.zig").slotFailure;
const emitConstrainedChat = @import("chat_completions.zig").emitConstrainedChat;
const requestHasCompany = @import("request_options.zig").requestHasCompany;
const pickStreamMode = @import("request_options.zig").pickStreamMode;
const StreamLogprobs = @import("logprobs.zig").StreamLogprobs;
const sendSSEChunk = @import("../http/sse.zig").sendSSEChunk;
const sendSSEUsageChunk = @import("../http/sse.zig").sendSSEUsageChunk;
const sendSSEPrefillProgressChunk = @import("../http/sse.zig").sendSSEPrefillProgressChunk;
const SSE_ALLOW_HEADERS_DEFAULT = @import("../http/respond.zig").SSE_ALLOW_HEADERS_DEFAULT;
const sendSseHeaders = @import("../http/respond.zig").sendSseHeaders;
const logHttpSseData = @import("../http/respond.zig").logHttpSseData;
const formatChatUsageWithReasoning = @import("format.zig").formatChatUsageWithReasoning;
const formatTimingsObject = @import("format.zig").formatTimingsObject;
const formatPerfBracket = @import("format.zig").formatPerfBracket;
const MropeData = @import("../media/encode.zig").MropeData;
const sendStreamKeepalive = @import("../http/sse.zig").sendStreamKeepalive;
const beatStreamKeepalive = @import("../http/sse.zig").beatStreamKeepalive;

/// Token-stream adapter that drives the streaming SSE state machine the same
/// way regardless of whether speculative decoding (PLD / drafter) is on. Each
/// `next()` call yields exactly one token (or null on EOS / max_tokens), so
/// the per-token state machine in `handleStreamingGeneration` /
/// `handleAnthropicStreaming` / `handleResponses` does not need to know
/// anything about multi-token batches that PLD and drafter emit per step.
///
/// EOS-in-batch behavior matches the non-streaming `generatePld` /
/// `generateDrafter`: the stop token is NOT yielded — the loop just
/// terminates. This keeps tokens leaking past EOS impossible regardless of
/// where in an N-token batch the EOS lands.
///
/// `pld_drop_buf` is a heap-owned pending buffer (PLD can yield up to
/// `1+max_draft_len`=16 tokens per step; drafter yields up to `block_size`).
/// Caller must `deinit`.
pub const StreamMode = @import("request_options.zig").StreamMode;

/// How long a cancelled stream's numbers wait for the engine to stop: a decode round, or a prompt chunk, then the
/// request's log line goes out with what it has.
const CANCEL_STATS_WAIT_MS: i64 = 2000;

/// The streamed tokens of one request, read from its `Stream` one at a time. Post-generation stats are copied in by
/// `finalize()`.
pub const StreamingTokenStream = struct {
    stream: *Stream,
    mode: StreamMode,
    eos_token_ids: []const u32,
    finished: bool = false,

    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    finish_reason: []const u8 = "stop",
    /// Set only by the degenerate-tail guard. Rides the FINAL chunk beside `finish_reason`; the tokens themselves
    /// are already gone: a delta cannot be retracted, so streaming gets the signal, not the trim.
    finish_details: ?[]const u8 = null,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,

    /// `mode` is recorded for telemetry: the engine already routed PLD/drafter/MTP.
    pub fn initFromStream(stream: *Stream, mode: StreamMode, eos: []const u32) StreamingTokenStream {
        return .{ .stream = stream, .mode = mode, .eos_token_ids = eos };
    }

    pub fn deinit(_: *StreamingTokenStream, _: std.mem.Allocator) void {}

    /// Copies the request's numbers out of the stream; idempotent.
    pub fn finalize(self: *StreamingTokenStream) void {
        const s = self.stream;
        // A client that left cancels the stream, which reads as done before the engine stops: its numbers come with
        // the engine's `finished`, and read before it the request logged 0.0 tok/s after thousands of tokens.
        if (s.cancelled.load(.acquire)) _ = s.awaitFinished(CANCEL_STATS_WAIT_MS);
        self.prompt_tokens = s.prompt_tokens;
        self.cached_tokens = s.cached_tokens;
        self.completion_tokens = s.completion_tokens;
        self.finish_reason = s.finish_reason;
        self.finish_details = s.finish_details;
        self.prefill_ns = s.prefill_ns;
        self.decode_ns = s.decode_ns;
    }

    /// The finalized stream as a `GenerationResult`, for surfaces that share
    /// their post-generation tail with the non-streaming path.
    pub fn generationResult(self: *const StreamingTokenStream, text: []u8, token_ids: []u32, finish_reason: []const u8, constraint_payload_byte: ?usize) generate_mod.GenerationResult {
        return .{
            .text = text,
            .token_ids = token_ids,
            .prompt_tokens = self.prompt_tokens,
            .completion_tokens = self.completion_tokens,
            .finish_reason = finish_reason,
            .prefill_tps = generate_mod.prefillTokensPerSec(self.prompt_tokens, self.cached_tokens, self.prefill_ns),
            .decode_tps = generate_mod.tokensPerSec(self.completion_tokens, self.decode_ns),
            .prefill_ns = self.prefill_ns,
            .decode_ns = self.decode_ns,
            .cached_tokens = self.cached_tokens,
            .finish_details = self.finish_details,
            .constraint_payload_byte = constraint_payload_byte,
        };
    }

    const NextOrIdle = union(enum) { token: u32, done, idle };

    /// The next token, the end, or `.idle` after `timeout_ms` with no progress so the caller can poll the peer
    /// socket and send SSE keepalives during a long prefill.
    pub fn nextOrIdle(self: *StreamingTokenStream, _: std.mem.Allocator, timeout_ms: i64) !NextOrIdle {
        if (self.finished) return .done;
        const nr = self.stream.waitNextTimeout(timeout_ms) orelse return .idle;
        switch (nr) {
            .token => |t| return .{ .token = t },
            .done => {
                self.finished = true;
                return .done;
            },
            .err => return slotFailure(self.stream),
        }
    }
};

/// Cadence of `return_progress` frames: the idle wake and the emit throttle
/// share it, so a frame lands about once a second through a long prefill.
const PROGRESS_POLL_MS: i64 = 1000;

/// Emit one `prompt_progress` frame from the request's progress cell, at most
/// once per PROGRESS_POLL_MS. Silent until the engine seeds the cell, so a
/// refused or failed prefill draws nothing.
fn emitPrefillProgress(
    allocator: std.mem.Allocator,
    stream: *Conn,
    running: mlx_engine.Running,
    chat_id: i64,
    model_name: []const u8,
    last_emit_ms: *i64,
) !void {
    const now = nowMs(stream.io);
    if (last_emit_ms.* != 0 and now - last_emit_ms.* < PROGRESS_POLL_MS) return;
    const cell = &running.stream.prefill_cell;
    const start_ns = cell.start_ns.load(.acquire);
    if (start_ns == 0) return;
    const total = cell.total.load(.monotonic);
    const cached = cell.cached.load(.monotonic);
    const processed = cell.processed.load(.monotonic);
    const elapsed_ns = @as(i64, @intCast(std.Io.Timestamp.now(stream.io, .boot).nanoseconds)) -
        @as(i64, @intCast(start_ns));
    last_emit_ms.* = now;
    try sendSSEPrefillProgressChunk(
        allocator,
        stream,
        chat_id,
        model_name,
        total,
        cached,
        processed,
        @divTrunc(@max(elapsed_ns, 0), std.time.ns_per_ms),
    );
}

const Preview = @import("../chat/tools/dsml_preview.zig").Preview;

fn emitPreviews(allocator: std.mem.Allocator, stream: *Conn, chat_id: i64, model_name: []const u8, gate: *const chat_mod.ReasoningGate, preview: *Preview, tools: std.json.Value, parallel: bool) !void {
    if (gate.dialect != .bare_think and gate.dialect != .suffixed_think) return;
    if (gate.isAtomic()) {
        if (gate.atomicInThink()) return;
    } else if (gate.prompt_opened_think and !gate.think_closed) return;
    while (preview.next(gate.text_buf.items, tools, parallel)) |event| {
        try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .tool_preview = event }, null, null, null, .{});
    }
}

pub fn handleStreamingGeneration(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: generate_mod.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    include_usage: bool,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for bare-args tool-call inference); null when
    /// the request defined no tools.
    tools_json: ?[]const u8,
    /// false = client set parallel_tool_calls:false (Anthropic:
    /// tool_choice.disable_parallel_tool_use) — at most one call per response.
    allow_parallel_tools: bool,
    logprobs_n: u32,
    enable_thinking: bool,
    reasoning_budget: i32,
    enable_pld: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    vision_embeddings: ?mlx.mlx_array,
    media: []const MediaSpan,
    engine_media: []const abi.Media,
    cache_key: u64,
    mrope: MropeData,
    /// Wave 1.A: per-request KV-quant override; null = inherit scheduler default.
    kv_quant_override: ?kv_quant.KVQuantConfig,
    kv_attn_explicit: ?bool,
    /// Iteration 1: tokenize_ns measured by the request handler before
    /// dispatching here. Surfaced via `timings.tokenize_ms` on the final
    /// usage SSE chunk so streaming clients see the same metric as
    /// non-streaming.
    tokenize_ns: u64,
    /// Render `prompt_progress` frames from the request's cell while prefilling;
    /// false disables the whole path.
    return_progress: bool,
    preview_tools: ?std.json.Value,
) !void {
    var timer = Stopwatch.init(stream.io);
    // Vision array ownership: held by this handler on entry, transfers to
    // the slot on submit (slot.deinit frees). Nulled before transfer so
    // the early-return defer is a no-op.
    var ve_local = vision_embeddings;
    defer {
        if (ve_local) |arr| _ = mlx.mlx_array_free(arr);
    }

    const config = lm.config.?;
    const chat_id = nowMs(stream.io);

    // Template-opened think block (Qwen 3.5/3.6): unclosed buffered output is
    // reasoning, never content (mirrors the non-streaming split policy).
    // `prompt_opened_think` drops the `enable_thinking` conjunct on purpose:
    // whether the prompt ends inside a think block is a property of the
    // RENDERED BYTES. LFM2.5 pre-opens `<think>` unconditionally, so with
    // thinking off its reasoning is tag-free prose the gate flushed as the
    // visible answer. Families that gate the opener on
    // enable_thinking render the closed signature and stay false here.
    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    const rp = resolveReasoningPolicy(allocator, lm, tok, prompt_ids, enable_thinking, constrained_proto);
    const dialect = rp.dialect;

    // Pick the speculative-decoding mode (regular / PLD / drafter). The
    // per-token state machine below is driven by `StreamingTokenStream`,
    // which feeds `next` (regular), `nextPld` (1..1+draft_len tokens/step),
    // or `nextDrafter` (1..block_size tokens/step) through the same
    // one-token-at-a-time interface.
    const stream_mode = pickStreamMode(enable_pld, enable_drafter, enable_mtp, lm.drafter != null, lm.dflash != null, mtpCapable(lm), sampling.shapesLogits(), logprobs_n, requestHasCompany());
    if (stream_mode == .pld) log.info("  pld=enabled (streaming, draft_len={d}, key_len={d})\n", .{ http_server.serverState().server_config.default_pld_draft_len, http_server.serverState().server_config.default_pld_key_len });
    if (stream_mode == .drafter) log.info("  drafter=enabled (streaming, block_size={d})\n", .{lm.drafter_block_size});
    if (stream_mode == .mtp) log.info("  mtp=enabled (streaming, depth={d})\n", .{lm.mtp_depth});

    // Scheduler's inference thread runs prefill + per-tick decode (regular
    // / PLD / drafter) and pushes generated tokens into the slot's output
    // ring; this thread reads via `slot.waitNext` through the
    // `StreamingTokenStream.initFromSlot` adapter.
    var running: ?mlx_engine.Running = null;
    defer if (running) |r| r.done();

    // Transfer vision ownership into the slot.
    const slot_ve_s = ve_local;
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
        .logprobs_n = logprobs_n,
        .vision_embeddings = slot_ve_s,
        .media = media,
        .engine_media = engine_media,
        .cache_key = cache_key,
        .cache_group = stream.cache_group,
        .session = if (@import("../http/auth.zig").sessionTagAllowed(stream)) stream.session_key else 0,
        .client = stream.client,
        .priority = stream.priority,
        .return_progress = return_progress,
        .ablation = stream.ablation,
        .adapter_id = stream.adapter_id,
        .glp = stream.glp,
        .mrope_pos = mrope.pos,
        .mrope_total = mrope.total,
        .mrope_delta = mrope.delta,
        .kv_quant_config = kv_quant_override,
    });
    var ts = StreamingTokenStream.initFromStream(running.?.stream, stream_mode, eos_token_ids);
    defer ts.deinit(allocator);

    // Send SSE headers (no Content-Length — we stream until done)
    try sendSseHeaders(stream, "chat.completions", SSE_ALLOW_HEADERS_DEFAULT);

    // Logprobs ride the chunks beside their deltas. Requesting them already
    // forced this stream off every speculative path (see `pickStreamMode`), so
    // the cost is paid whether or not they are delivered — dropping them was
    // the worst of both.
    var lps = StreamLogprobs{
        .allocator = allocator,
        .tok = tok,
        .stream = running.?.stream,
        .enabled = logprobs_n > 0,
    };
    defer lps.deinit();

    // First chunk: role announcement
    try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = "assistant", .content = "" }, null, null, null, .{ .logprobs_json = try lps.take() });

    var raw_buf = std.ArrayList(u8).empty;
    defer raw_buf.deinit(allocator);
    var reply: log.ReplyTap = .{};
    defer reply.flush(allocator);
    var utf8_carry: Utf8Carry = .{ .strip_lead_space = !constrained_proto };
    var client_gone = false;
    // Progress-frame state: throttle spacing; rendering ends at the first token.
    var gen_started = false;
    var last_prog_ms: i64 = 0;

    const gated_stream = has_tools or (sampling.constraint == null and dialect == .harmony);
    var gate = chat_mod.ReasoningGate.init(.{
        .dialect = dialect,
        .atomic = rp.atomic,
        .enable_thinking = enable_thinking,
        .prompt_opened_think = rp.opens_think and !constrained_proto,
        .split_thinking = rp.split_thinking,
        .gated = gated_stream,
        .has_tools = has_tools,
        .muse_skip_header = promptOpensMuseHeader(allocator, lm, tok, prompt_ids),
        .reasoning_budget = reasoning_budget,
    });
    defer gate.deinit(allocator);
    var preview: Preview = .{};
    var delivery: ?rp_mod.Delivery = if (constrained_proto) rp_mod.Delivery.init(sampling.constraint.?.proto.?) else null;
    defer if (delivery) |*d| d.deinit(allocator);
    var extra_reasoning_tokens: usize = 0;

    // Generate tokens via the adapter — yields one decoded token id per call
    // regardless of whether the underlying decode is regular, PLD, or drafter.
    while (true) {
        // A stop cut resolved on the previous token ends the turn here.
        if (gate.stopped or gate.stopFlushed()) break;
        const wait_ms: i64 = if (return_progress and !gen_started) PROGRESS_POLL_MS else Conn.STREAM_KEEPALIVE_MS;
        const next_id: ?u32 = switch (try ts.nextOrIdle(allocator, wait_ms)) {
            .token => |t| blk: {
                gen_started = true;
                break :blk t;
            },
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
                if (return_progress) try emitPrefillProgress(allocator, stream, running.?, chat_id, model_name, &last_prog_ms);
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
            try lps.note(token_id);
            const dec = try utf8_carry.decodeAppend(allocator, lm, tok, token_id, gate.dropsCarryBefore(token_id), &raw_buf);
            if (dec.dropped_carry > 0) lps.sent(dec.dropped_carry, 0);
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
            lps.sent(fed.len, utf8_carry.len);
            try d.feed(allocator, fed);
            if (d.reasoning.items.len > 0) extra_reasoning_tokens += 1;
            try emitConstrainedChat(allocator, stream, chat_id, model_name, &lps, d);
            try beatStreamKeepalive(stream, .sse_comment);
            continue;
        }

        for (try gate.step(allocator, next_id, token_text, stop_sequences, utf8_carry.len)) |ev| switch (ev) {
            .reasoning => |r| try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .reasoning_content = r }, null, null, null, .{}),
            .reasoning_bulk => |r| {
                try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .reasoning_content = r }, null, null, null, .{});
                extra_reasoning_tokens += countTextTokens(allocator, lm, tok, r);
            },
            .thought_closed => preview = .{},
            .budget_exhausted => log.info("  reasoning budget exhausted ({d}/{d} tokens)\n", .{ gate.thinkTokens(), reasoning_budget }),
            .lps_sent => |s| lps.sent(s.bytes, s.carry),
            .lps_drop_pending => lps.dropPending(),
            .lps_skip_to_content => |sk| lps.skipToOffset(sk.tail_len, sk.off_in_tail),
            .content => |c| try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = c }, null, null, null, .{ .logprobs_json = try lps.take() }),
        };

        if (preview_tools) |tools| {
            emitPreviews(allocator, stream, chat_id, model_name, &gate, &preview, tools, allow_parallel_tools) catch |err| {
                running.?.stream.cancel();
                return err;
            };
        }

        // Every branch above may have written NOTHING (tool-call detection and
        // unclosed thinking blocks buffer silently, sometimes for minutes on a
        // one-shot whole-file `write_file`). Tokens flowing is not bytes
        // flowing — without this the client's idle-body timeout kills the
        // stream mid-generation.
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
            try emitConstrainedChat(allocator, stream, chat_id, model_name, &lps, d);
        } else {
            for (try gate.finish(allocator)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |r| try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .reasoning_content = r }, null, null, null, .{}),
                .thought_closed, .budget_exhausted => {},
                .lps_sent => |s| lps.sent(s.bytes, s.carry),
                .lps_drop_pending => lps.dropPending(),
                .lps_skip_to_content => |sk| lps.skipToOffset(sk.tail_len, sk.off_in_tail),
                .content => |c| try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = c }, null, null, null, .{ .logprobs_json = try lps.take() }),
            };
        }
    }

    // After generation: capture stats from whichever source was active
    // (Generator on legacy, Slot on scheduler).
    ts.finalize();

    // Check for tool calls in accumulated text
    var finish_reason: []const u8 = if (client_gone) "client_disconnect" else if (gate.stopped) "stop" else ts.finish_reason;
    if (gated_stream and !client_gone) {
        log.debug("  checking {d} bytes of streamed text for tool calls\n", .{gate.text_buf.items.len});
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
        if (found_calls) |tool_calls| {
            defer {
                for (tool_calls) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(tool_calls);
            }

            const end_rc = gate.endReasoningForTools(tool_plan);
            var budget_sent: usize = @as(usize, @intCast(gate.thinkTokens())) + extra_reasoning_tokens;
            const budget_before = budget_sent;
            while (chat_mod.nextUnstreamedCleanReasoning(end_rc, &gate.reasoning_streamed, dialect)) |reasoning| {
                try emitBudgetedChatReasoning(allocator, stream, lm, tok, chat_id, model_name, reasoning, reasoning_budget, &budget_sent);
            }
            extra_reasoning_tokens += budget_sent - budget_before;

            for (tool_calls, 0..) |tc, i| {
                const tc_id = try responses_mod.makeId(stream.io, allocator, "call");
                defer allocator.free(tc_id);
                const first_delta = try streamToolCallDelta(allocator, i, tc_id, tc.name, tc.arguments);
                defer allocator.free(first_delta);
                try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .tool_calls_json = first_delta }, null, null, null, .{ .logprobs_json = try lps.take() });
            }
            finish_reason = toolCallFinishReason(finish_reason);
        } else {
            const tail = try gate.endTail(allocator);
            defer tail.deinit(allocator);
            var budget_sent: usize = @as(usize, @intCast(gate.thinkTokens())) + extra_reasoning_tokens;
            const budget_before = budget_sent;
            while (chat_mod.nextUnstreamedCleanReasoning(tail.reasoning, &gate.reasoning_streamed, dialect)) |reasoning| {
                try emitBudgetedChatReasoning(allocator, stream, lm, tok, chat_id, model_name, reasoning, reasoning_budget, &budget_sent);
            }
            extra_reasoning_tokens += budget_sent - budget_before;
            if (tail.content.len > 0) {
                lps.skipToContent(tail.raw_slab, tail.content);
                try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = tail.content }, null, null, null, .{ .logprobs_json = try lps.take() });
            } else if (tail.raw_slab.len > 0) {
                lps.dropPending();
            }
        }
    }

    const total_prompt = ts.prompt_tokens;
    if (!client_gone) {
        const timings_obj = try formatTimingsObject(allocator, total_prompt, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns, tokenize_ns);
        defer allocator.free(timings_obj);
        // Usage chunk only if requested via stream_options.include_usage. Scheduler
        // accounts for any prompt-cache hits in `ts.prompt_tokens` directly.
        const final_think_tokens: usize = @intCast(gate.thinkTokens());
        const usage: ?StreamUsage = if (include_usage) .{ .prompt = total_prompt, .completion = ts.completion_tokens, .cached = ts.cached_tokens, .reasoning = @intCast(final_think_tokens + extra_reasoning_tokens) } else null;
        try sendStreamTail(allocator, stream, chat_id, model_name, .{ .reason = finish_reason, .details = ts.finish_details }, try lps.take(), usage, if (timings_obj.len > 0) timings_obj else null);
    }

    const elapsed_ms = timer.read() / std.time.ns_per_ms;
    // Per-slot timings come from the scheduler (ts.prefill_ns / ts.decode_ns,
    // populated in finalize); the bracket reports compute + any prefix reuse.
    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, ts.prompt_tokens, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns);
    log.info("  <- {d}+{d} tokens streamed ({d}ms) [{s}] [{s}]\n", .{
        total_prompt, ts.completion_tokens, elapsed_ms, perf, finish_reason,
    });
}

fn emitBudgetedChatReasoning(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    chat_id: i64,
    model_name: []const u8,
    reasoning: []const u8,
    reasoning_budget: i32,
    reasoning_tokens_sent: *usize,
) !void {
    const sent = reasoning_tokens_sent.*;
    if (reasoning_budget >= 0) {
        const budget_usize: usize = @intCast(reasoning_budget);
        if (sent >= budget_usize) return;
        const r_ids = try tok.encode(allocator, reasoning);
        defer allocator.free(r_ids);
        reasoning_tokens_sent.* = sent + r_ids.len;
        const remaining = budget_usize - sent;
        if (r_ids.len > remaining) {
            const truncated = try tok.decode(allocator, r_ids[0..remaining], false);
            defer allocator.free(truncated);
            if (truncated.len > 0) {
                try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .reasoning_content = truncated }, null, null, null, .{});
            }
            return;
        }
    } else {
        reasoning_tokens_sent.* = sent + countTextTokens(allocator, lm, tok, reasoning);
    }
    try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null, .reasoning_content = reasoning }, null, null, null, .{});
}

const StreamUsage = struct { prompt: u32, completion: u32, cached: u32, reasoning: u32 };

test "chat stream: nextUnstreamedCleanReasoning emits clean deltas across interior <|channel>thought" {
    const a = testing.allocator;
    const raw = try capture(a, struct {
        fn run(conn: *Conn, al: std.mem.Allocator) !void {
            var already: usize = 0;
            const full = "First.\n<|channel>thought\nSecond.";
            while (chat_mod.nextUnstreamedCleanReasoning(full, &already, null)) |chunk| {
                try sendSSEChunk(al, conn, 1, "m", .{ .role = null, .content = null, .reasoning_content = chunk }, null, null, null, .{});
            }
        }
    }.run, .{a});
    defer a.free(raw);
    try std.testing.expect(std.mem.indexOf(u8, raw, "<|channel>thought") == null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "First.\\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "Second.") != null);
}

/// The stream's end: the finish_reason chunk, the usage chunk when `usage` is set, then `[DONE]`.
/// Timings ship once: on the usage chunk when one follows, else on the finish chunk (llama.cpp's
/// shape), so proxies that meter rates (llama-swap) read them without the client opting into usage.
fn sendStreamTail(
    allocator: std.mem.Allocator,
    stream: *Conn,
    chat_id: i64,
    model_name: []const u8,
    finish: struct { reason: []const u8, details: ?[]const u8 },
    logprobs_json: ?[]const u8,
    usage: ?StreamUsage,
    timings: ?[]const u8,
) !void {
    try sendSSEChunk(allocator, stream, chat_id, model_name, .{ .role = null, .content = null }, .{ .reason = finish.reason, .details = finish.details }, null, if (usage == null) timings else null, .{ .logprobs_json = logprobs_json });
    // OpenAI ships the usage chunk with an EMPTY choices array — restating
    // finish_reason/finish_details here made every per-event client render
    // the ending twice ('s doubled truncation banner). Pending
    // logprobs all drained on the finish chunk above.
    if (usage) |u| {
        const usage_json = try formatChatUsageWithReasoning(allocator, u.prompt, u.completion, u.cached, u.reasoning);
        defer allocator.free(usage_json);
        try sendSSEUsageChunk(allocator, stream, chat_id, model_name, usage_json, timings);
    }
    logHttpSseData("[DONE]");
    try stream.writeAll("data: [DONE]\n\n");
}

// ── tests ──

test "DSML preview: gated SSE before close excludes thought and split stop bytes" {
    const a = testing.allocator;
    const raw = try capture(a, struct {
        fn run(conn: *Conn, al: std.mem.Allocator) !void {
            const tools = try std.json.parseFromSlice(std.json.Value, al,
                \\[{"function":{"name":"write_note","parameters":{"properties":{"text":{"type":"string"}}}}}]
            , .{});
            defer tools.deinit();
            var gate = chat_mod.ReasoningGate.init(.{ .dialect = .bare_think, .atomic = .{ .closer = 2 }, .prompt_opened_think = true, .enable_thinking = true, .gated = true, .has_tools = true });
            defer gate.deinit(al);
            var preview: Preview = .{};
            const open = "<｜DSML｜ calls><｜DSML｜ invoke name=\"write_note\"><｜DSML｜ parameter name=\"text\" string=\"true\">";
            {
                var text_gate = chat_mod.ReasoningGate.init(.{ .dialect = .bare_think, .enable_thinking = true, .gated = true, .has_tools = true });
                defer text_gate.deinit(al);
                var hidden: Preview = .{};
                for ([_][]const u8{ "[TH", "INK]", open, "secret" }) |part| {
                    _ = try text_gate.step(al, 1, part, &.{}, 0);
                    try emitPreviews(al, conn, 1, "m", &text_gate, &hidden, tools.value, true);
                }
            }
            for ([_][]const u8{ open ++ "secret", "</think>", open ++ "hello \"雪\"\nST", "OPignored" }, 1..) |part, id| {
                _ = try gate.step(al, @intCast(id), part, &.{"STOP"}, 0);
                try emitPreviews(al, conn, 1, "m", &gate, &preview, tools.value, true);
            }
            try testing.expect(gate.stopped);
        }
    }.run, .{a});
    defer a.free(raw);
    try testing.expectEqual(2, std.mem.count(u8, raw, "\"tool_preview\""));
    try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"tool-input-start\",\"name\":\"write_note\"") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"type\":\"tool-input-delta\",\"text\":\"hello \\\"雪\\\"\\n\"") != null);
    try testing.expect(std.mem.indexOf(u8, raw, "secret") == null);
    try testing.expect(std.mem.indexOf(u8, raw, "\"tool_calls\"") == null);
}

test "a streamed turn's result keeps the prompt-cache hit and timings the slot measured" {
    const t = std.testing;
    const ts: StreamingTokenStream = .{ .stream = undefined, .mode = .regular, .eos_token_ids = &.{}, .prompt_tokens = 3016, .cached_tokens = 2985, .completion_tokens = 40, .prefill_ns = 90_000_000, .decode_ns = 1_200_000_000 };
    var text = "ok".*;
    var ids = [_]u32{ 7, 8 };
    const r = ts.generationResult(&text, &ids, "stop", null);
    try t.expectEqual(@as(u32, 2985), r.cached_tokens);
    try t.expectEqual(ts.prefill_ns, r.prefill_ns);
    try t.expectEqual(ts.decode_ns, r.decode_ns);
}

/// The SSE `data:` payloads `sendStreamTail` writes, as parsed JSON (`[DONE]` dropped).
fn testStreamTail(a: std.mem.Allocator, usage: ?StreamUsage, timings: ?[]const u8) ![]std.json.Value {
    const raw = try capture(a, struct {
        fn run(conn: *Conn, al: std.mem.Allocator, u: ?StreamUsage, t: ?[]const u8) !void {
            try sendStreamTail(al, conn, 1, "m", .{ .reason = "stop", .details = null }, null, u, t);
        }
    }.run, .{ a, usage, timings });
    var events = std.ArrayList(std.json.Value).empty;
    var it = std.mem.tokenizeSequence(u8, raw, "\n\n");
    while (it.next()) |ev| {
        const data = ev["data: ".len..];
        if (std.mem.eql(u8, data, "[DONE]")) continue;
        try events.append(a, try std.json.parseFromSliceLeaky(std.json.Value, a, data, .{}));
    }
    return events.items;
}

test "a chat stream's timings ride the finish chunk without include_usage, and only the usage chunk with it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const timings = try formatTimingsObject(a, 1000, 0, 50, 2 * std.time.ns_per_s, std.time.ns_per_s, 0);

    const plain = try testStreamTail(a, null, timings);
    try testing.expectEqual(@as(usize, 1), plain.len);
    try testing.expectEqualStrings("stop", plain[0].object.get("choices").?.array.items[0].object.get("finish_reason").?.string);
    try testing.expectEqual(@as(f64, 50), plain[0].object.get("timings").?.object.get("predicted_per_second").?.float);

    const with_usage = try testStreamTail(a, .{ .prompt = 1000, .completion = 50, .cached = 0, .reasoning = 0 }, timings);
    try testing.expectEqual(@as(usize, 2), with_usage.len);
    try testing.expect(with_usage[0].object.get("timings") == null);
    try testing.expectEqual(@as(usize, 0), with_usage[1].object.get("choices").?.array.items.len);
    try testing.expectEqual(@as(f64, 50), with_usage[1].object.get("timings").?.object.get("predicted_per_second").?.float);
}

test "a chat stream's usage chunk reports its reasoning tokens" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const events = try testStreamTail(a, .{ .prompt = 1000, .completion = 50, .cached = 0, .reasoning = 40 }, null);
    try testing.expectEqual(@as(usize, 2), events.len);
    const usage = events[1].object.get("usage").?.object;
    try testing.expectEqual(@as(?i64, 40), if (usage.get("completion_tokens_details")) |d| d.object.get("reasoning_tokens").?.integer else null);
}

test "StreamingTokenStream.finalize: a cancelled stream reports the timings the engine's finished brings" {
    const s = try Stream.create(testing.allocator, testing.io);
    defer s.release();
    s.engineHolds();
    var ts = StreamingTokenStream.initFromStream(s, .regular, &.{});
    s.pushToken(7);
    try testing.expectEqual(StreamingTokenStream.NextOrIdle{ .token = 7 }, try ts.nextOrIdle(testing.allocator, 1000));
    s.cancel();
    const t = try std.Thread.spawn(.{}, struct {
        fn run(st: *Stream) void {
            crt.sleepMs(20);
            const stats: abi.Stats = .{ .prefill_ns = 5_000_000, .decode_ns = 40_000_000 };
            const sk = st.sink(null);
            _ = sk.event(sk.ctx, 0, &abi.Event{ .kind = .finished, .reason = .cancelled, .stats = &stats });
        }
    }.run, .{s});
    defer t.join();
    ts.finalize();
    try testing.expectEqual(@as(u64, 40_000_000), ts.decode_ns);
    try testing.expectEqual(@as(u64, 5_000_000), ts.prefill_ns);
    try testing.expectEqual(@as(u32, 1), ts.completion_tokens);
}
