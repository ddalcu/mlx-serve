//! reasoning from history, think bound, tool force, muse header, resolveReasoningProtocol; effort, thinking
//! resolution, schema thinking policy

const std = @import("std");
const tokenizer_mod = @import("../../../sdk/tokenizer/tokenizer.zig");
const request_mod = @import("../../../sdk/request/request.zig");
const generation_settings = @import("../../api/generation_settings.zig");
const chat_mod = @import("../chat.zig");
const inkling_mod = @import("inkling.zig");
const rp_mod = @import("../../../sdk/grammar/protocol.zig");
const abi = @import("../../../abi/plugin.zig");
const engine_abi = @import("../../../abi/engine.zig");
const served_mod = @import("../../engines/served.zig");
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const log = @import("../../../sdk/util/log.zig");
const model_registry_mod = @import("../../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const http_server = @import("../../http/server.zig");

const decodeTokens = @import("../../api/tokenize.zig").decodeTokens;
const Utf8Carry = @import("../../api/tokenize.zig").Utf8Carry;
const ContentTokenRange = @import("../../api/logprobs.zig").ContentTokenRange;
const stops_mod = @import("../stops.zig");

/// Assistant-history reasoning field on an incoming chat message:
/// `reasoning_content` (our own SSE/vLLM field, what pi rounds-trips) with
/// `reasoning` (the vLLM request spelling laguna's template reads first) as
/// the fallback. Non-empty strings only — an empty string would render an
/// empty <think></think> block, which is exactly the nothink signature this
/// field exists to avoid.
pub fn messageReasoningFromObj(obj: std.json.ObjectMap) ?[]const u8 {
    inline for (.{ "reasoning_content", "reasoning" }) |key| {
        if (obj.get(key)) |v| {
            if (v == .string and v.string.len > 0) return v.string;
        }
    }
    return null;
}

/// True when the rendered generation prompt ends inside a template-opened
/// think block (Qwen 3.5/3.6 render `…assistant\n<think>\n` when thinking is
/// on). Decodes the last few prompt tokens — cheap, engine-agnostic, and
/// independent of the tokenize cache. Drives the unclosed-think split policy
/// in `chat.splitThinkBlock` so a length-truncated thought never leaks into
/// visible content.
pub fn promptOpensThink(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
) bool {
    if (prompt_ids.len == 0) return false;
    const n = @min(prompt_ids.len, 8);
    const tail = decodeTokens(allocator, lm, tok, prompt_ids[prompt_ids.len - n ..], false) catch return false;
    defer allocator.free(tail);
    return chat_mod.promptTailOpensThink(tail);
}

fn promptOpensCtrlThink(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
) bool {
    if (prompt_ids.len == 0) return false;
    const n = @min(prompt_ids.len, 8);
    const tail = decodeTokens(allocator, lm, tok, prompt_ids[prompt_ids.len - n ..], false) catch return false;
    defer allocator.free(tail);
    return chat_mod.promptThinkTailClass(tail) == .ctrl;
}

/// One token id for `text`, or null when the tokenizer spells it in pieces.
fn atomicTokenId(allocator: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) ?u32 {
    const ids = tok.encode(allocator, text) catch return null;
    defer allocator.free(ids);
    return if (ids.len == 1) ids[0] else null;
}

/// Qwen's own thinking-budget recipe: the model is told time is up, then the
/// closer is committed and the answer follows.
const THINK_BOUND_EARLY_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

/// No budget (< 0) still arms the bound at an unreachable limit: it exists to
/// close a thought the loop guard convicts (`scheduler.loopRecoveryAction`).
fn thinkBoundBudget(budget: i32) u32 {
    return if (budget < 0) std.math.maxInt(u32) else @intCast(budget);
}

/// Arm a decode-time thinking bound for this request, or null when it cannot
/// close a thought (thinking off, markers not atomic). `forced` is
/// allocated; the caller frees it after generation.
pub fn armThinkBound(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32, enable_thinking: bool, budget: i32, has_tools: bool) ?request_mod.ThinkBound {
    if (!enable_thinking or lm.transformer == null) return null;
    const is_ctrl = promptOpensCtrlThink(allocator, lm, tok, prompt_ids);
    const markers = resolveThinkBoundMarkers(allocator, lm, tok, prompt_ids, is_ctrl, has_tools) orelse {
        if (budget >= 0) log.info("  reasoning budget {d}: think markers are not atomic tokens, delivery cap only\n", .{budget});
        return null;
    };
    const opened = is_ctrl or promptOpensThink(allocator, lm, tok, prompt_ids);
    if (markers.opener == null and !opened) return null;

    const forced = buildThinkBoundForced(allocator, tok, markers) orelse return null;
    if (budget >= 0) log.info("  reasoning budget {d}: enforced in-stream\n", .{budget});
    return .{ .budget = thinkBoundBudget(budget), .opener_id = markers.opener, .opener_next = markers.opener_next, .closer_id = markers.closer, .forced = forced, .in_think = opened };
}

fn buildThinkBoundForced(allocator: std.mem.Allocator, tok: *const Tokenizer, markers: ThinkBoundMarkers) ?[]u32 {
    const stop_ids = tok.encode(allocator, THINK_BOUND_EARLY_STOP) catch return null;
    defer allocator.free(stop_ids);
    const sep_ids: []const u32 = if (markers.post_close_len > 0)
        markers.post_close[0..markers.post_close_len]
    else
        tok.encode(allocator, "\n\n") catch return null;
    defer if (markers.post_close_len == 0) allocator.free(sep_ids);
    const forced = allocator.alloc(u32, stop_ids.len + 1 + sep_ids.len) catch return null;
    @memcpy(forced[0..stop_ids.len], stop_ids);
    forced[stop_ids.len] = markers.closer;
    @memcpy(forced[stop_ids.len + 1 ..], sep_ids);
    return forced;
}

const ThinkBoundMarkers = struct {
    opener: ?u32,
    opener_next: ?u32 = null,
    closer: u32,
    post_close: [2]u32 = undefined,
    post_close_len: u8 = 0,
};

/// Pick the atomic opener/closer ids for `armThinkBound`: ctrl tags first,
/// then Gemma 4's and Inkling's thought channels, then K2 marker closers
/// and bare `<think>`.
fn resolveThinkBoundMarkers(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    is_ctrl: bool,
    has_tools: bool,
) ?ThinkBoundMarkers {
    if (is_ctrl) {
        const closer = atomicTokenId(allocator, tok, chat_mod.CTRL_THINK_CLOSE) orelse return null;
        return .{ .opener = atomicTokenId(allocator, tok, chat_mod.CTRL_THINK_OPEN), .closer = closer };
    }
    if (lm.chat_config) |cc| switch (chat_mod.dialectForTemplate(cc.chat_template) orelse .bare_think) {
        .gemma => if (gemmaThought(allocator, tok)) |m| {
            return .{ .opener = m.opener, .opener_next = m.next, .closer = m.closer };
        },
        .inkling => return inklingThought(allocator, tok, has_tools),
        else => {},
    };
    if (lm.chat_config) |cc| if (std.mem.indexOf(u8, cc.chat_template, chat_mod.MISTRAL_THINK_OPEN) != null) {
        if (atomicTokenId(allocator, tok, chat_mod.MISTRAL_THINK_CLOSE)) |closer| {
            return .{ .opener = atomicTokenId(allocator, tok, chat_mod.MISTRAL_THINK_OPEN), .closer = closer };
        }
    };
    const closer = promptOpenerMarkerCloser(allocator, lm, tok, prompt_ids) orelse
        atomicTokenId(allocator, tok, chat_mod.BARE_THINK_CLOSER) orelse return null;
    return .{ .opener = atomicTokenId(allocator, tok, chat_mod.BARE_THINK_OPENER), .closer = closer };
}

const ChannelThought = struct { opener: u32, next: u32, closer: u32 };

/// Gemma 4 thinks in `<|channel>thought\n ... <channel|>`: the closer is atomic, and the opener is the channel
/// token followed by `thought`, since the bare channel token also heads the answer.
fn gemmaThought(allocator: std.mem.Allocator, tok: *const Tokenizer) ?ChannelThought {
    const closer = atomicTokenId(allocator, tok, "<channel|>") orelse return null;
    const channel = atomicTokenId(allocator, tok, "<|channel>") orelse return null;
    const ids = tok.encode(allocator, "<|channel>thought") catch return null;
    defer allocator.free(ids);
    if (ids.len != 2 or ids[0] != channel) return null;
    return .{ .opener = channel, .next = ids[1], .closer = closer };
}

/// Inkling thinks in `<|message_model|><|content_thinking|> ... <|end_message|>`. Without tools the forced
/// tail commits `<|message_model|><|content_text|>` so the reply enters the text channel directly; with tools
/// it stops at `<|message_model|>` so the model can still choose a tool call.
fn inklingThought(allocator: std.mem.Allocator, tok: *const Tokenizer, has_tools: bool) ?ThinkBoundMarkers {
    const opener = atomicTokenId(allocator, tok, inkling_mod.INKLING_THINKING_TAG) orelse return null;
    const closer = atomicTokenId(allocator, tok, inkling_mod.INKLING_END_TAG) orelse return null;
    const model_tag = atomicTokenId(allocator, tok, inkling_mod.INKLING_MODEL_TAG) orelse return null;
    if (has_tools) {
        return .{ .opener = opener, .closer = closer, .post_close = .{ model_tag, 0 }, .post_close_len = 1 };
    }
    const text_tag = atomicTokenId(allocator, tok, inkling_mod.INKLING_TEXT_TAG) orelse return null;
    return .{ .opener = opener, .closer = closer, .post_close = .{ model_tag, text_tag }, .post_close_len = 2 };
}

/// Active reasoning dialect for a loaded model, used to scope tag splitting and stream gates.
/// Null means unknown/generic (accepts any dialect).
pub fn modelSplitDialect(lm: *const LoadedModel) ?rp_mod.Kind {
    if (lm.chat_config) |cc| {
        if (cc.chat_template.len > 0) return chat_mod.dialectForTemplate(cc.chat_template);
    }
    if (lm.config) |c| {
        return switch (reasoningDialect(c)) {
            .think_tags, .ctrl_tags, .mistral_think => .bare_think,
            .gemma_channel => .gemma,
            .harmony => .harmony,
            .muse => .muse,
            .inkling, .content_thinking => .inkling,
            .unset => null,
        };
    }
    return null;
}

/// Resolved once per request: reasoning dialect, prompt-open state, and atomic marker IDs.
/// When `atomic.active()`, `ReasoningGate` decides boundaries strictly by token ID on both
/// streaming and non-streaming paths (`splitNonStreamResponse` runs the same gate over `emittedIds()`).
pub const ReasoningPolicy = struct {
    dialect: ?rp_mod.Kind,
    opens_think: bool,
    split_thinking: bool,
    atomic: chat_mod.AtomicThink,
};

pub fn resolveReasoningPolicy(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    enable_thinking: bool,
    disable_atomic: bool,
) ReasoningPolicy {
    const dialect = modelSplitDialect(lm);
    var tail_buf: ?[]u8 = null;
    defer if (tail_buf) |t| allocator.free(t);
    if (prompt_ids.len > 0) {
        const n = @min(prompt_ids.len, 8);
        tail_buf = decodeTokens(allocator, lm, tok, prompt_ids[prompt_ids.len - n ..], false) catch null;
    }
    const tail = tail_buf orelse "";
    const opens_think = chat_mod.promptTailOpensThink(tail);
    const split_thinking = enable_thinking or opens_think or !chat_mod.isBareThinkDialect(dialect);
    const atomic = if (disable_atomic)
        chat_mod.AtomicThink{}
    else
        resolveAtomicThinkFromTail(allocator, lm, tok, prompt_ids, tail, dialect, opens_think);
    return .{
        .dialect = dialect,
        .opens_think = opens_think,
        .split_thinking = split_thinking,
        .atomic = atomic,
    };
}

const BareThinkDelimiters = struct {
    kind: rp_mod.Kind = .bare_think,
    opener_buf: [rp_mod.MAX_MARKER_BYTES]u8 = undefined,
    opener_len: usize = 0,
    closer_buf: [rp_mod.MAX_MARKER_BYTES]u8 = undefined,
    closer_len: usize = 0,
    turn_end: ?[]const u8 = null,
    k2_pair: ?MarkerPair = null,
    from_prompt: bool = true,

    fn setOpener(self: *BareThinkDelimiters, text: []const u8) bool {
        if (text.len > self.opener_buf.len) return false;
        @memcpy(self.opener_buf[0..text.len], text);
        self.opener_len = text.len;
        return true;
    }

    fn setCloser(self: *BareThinkDelimiters, text: []const u8) bool {
        if (text.len > self.closer_buf.len) return false;
        @memcpy(self.closer_buf[0..text.len], text);
        self.closer_len = text.len;
        return true;
    }

    fn openerText(self: *const BareThinkDelimiters) ?[]const u8 {
        return if (self.opener_len > 0) self.opener_buf[0..self.opener_len] else null;
    }

    fn closerText(self: *const BareThinkDelimiters) []const u8 {
        return self.closer_buf[0..self.closer_len];
    }
};

/// Shared prompt-tail delimiter classifier for both `resolveAtomicThinkFromTail` and
/// `resolveReasoningProtocol`. When `fallback_bare` is true, an unopened template without
/// a literal `<think...>` tag still falls back to ctrl or bare `<think>`/`</think>`.
fn resolveBareThinkDelimiters(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    tail: []const u8,
    template: []const u8,
    fallback_bare: bool,
) ?BareThinkDelimiters {
    var d: BareThinkDelimiters = .{};
    const tail_class = if (tail.len > 0) chat_mod.promptThinkTailClass(tail) else @import("think_tags.zig").ThinkTailClass.none;
    switch (tail_class) {
        .ctrl => {
            if (!d.setOpener(chat_mod.CTRL_THINK_OPEN) or !d.setCloser(chat_mod.CTRL_THINK_CLOSE)) return null;
            d.turn_end = chat_mod.CTRL_TURN_END;
        },
        .mistral => {
            if (!d.setOpener(chat_mod.MISTRAL_THINK_OPEN) or !d.setCloser(chat_mod.MISTRAL_THINK_CLOSE)) return null;
        },
        .suffixed => |suffix| {
            d.kind = .suffixed_think;
            const open_s = std.fmt.bufPrint(&d.opener_buf, "<think:{s}>", .{suffix}) catch return null;
            const close_s = std.fmt.bufPrint(&d.closer_buf, "</think:{s}>", .{suffix}) catch return null;
            d.opener_len = open_s.len;
            d.closer_len = close_s.len;
        },
        .bare => {
            if (promptOpenerMarkerPair(allocator, lm, tok, prompt_ids)) |pair| {
                d.k2_pair = pair;
                if (tok.id_to_token.get(pair.closer)) |text| {
                    if (!d.setCloser(text)) return null;
                } else if (!fallback_bare) {
                    return null;
                }
            } else {
                if (!d.setOpener(chat_mod.BARE_THINK_OPENER) or !d.setCloser(chat_mod.BARE_THINK_CLOSER)) return null;
            }
        },
        .none => {
            d.from_prompt = false;
            if (std.mem.indexOf(u8, template, chat_mod.MISTRAL_THINK_OPEN) != null and std.mem.indexOf(u8, template, chat_mod.MISTRAL_THINK_CLOSE) != null) {
                if (!d.setOpener(chat_mod.MISTRAL_THINK_OPEN) or !d.setCloser(chat_mod.MISTRAL_THINK_CLOSE)) return null;
            } else if (templateThinkOpener(template)) |opener| {
                d.kind = if (std.mem.eql(u8, opener, rp_mod.BARE_THINK_OPENER)) .bare_think else .suffixed_think;
                if (!d.setOpener(opener)) return null;
                const close_s = std.fmt.bufPrint(&d.closer_buf, "</{s}", .{opener[1..]}) catch return null;
                d.closer_len = close_s.len;
            } else {
                if (!fallback_bare) return null;
                if (std.mem.indexOf(u8, template, chat_mod.CTRL_THINK_OPEN) != null) {
                    if (!d.setOpener(chat_mod.CTRL_THINK_OPEN) or !d.setCloser(chat_mod.CTRL_THINK_CLOSE)) return null;
                    d.turn_end = chat_mod.CTRL_TURN_END;
                } else {
                    if (!d.setOpener(chat_mod.BARE_THINK_OPENER) or !d.setCloser(chat_mod.BARE_THINK_CLOSER)) return null;
                }
            }
        },
    }
    return d;
}

fn resolveAtomicThinkFromTail(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    tail: []const u8,
    dialect: ?rp_mod.Kind,
    prompt_opened_think: bool,
) chat_mod.AtomicThink {
    if (!chat_mod.isBareThinkDialect(dialect)) return .{};
    if (lm.engine) |e| if (e.caps().owns_tokenizer) return .{};

    const template = if (lm.chat_config) |cc| cc.chat_template else "";
    const d = resolveBareThinkDelimiters(allocator, lm, tok, prompt_ids, tail, template, true) orelse return .{};
    const res: chat_mod.AtomicThink = if (d.k2_pair) |pair|
        .{ .opener = pair.opener, .closer = pair.closer }
    else blk: {
        const closer = tok.specialTokenId(d.closerText()) orelse return .{};
        break :blk .{
            .opener = if (d.openerText()) |o| tok.specialTokenId(o) else null,
            .closer = closer,
            .tool_open = if (std.mem.eql(u8, d.closerText(), chat_mod.MISTRAL_THINK_CLOSE))
                tok.specialTokenId(chat_mod.MISTRAL_TOOL_OPEN) orelse return .{}
            else
                null,
            .turn_end = if (d.turn_end) |te| tok.specialTokenId(te) else null,
        };
    };
    if (res.opener == null and !prompt_opened_think) return .{};
    return res;
}

pub const SplitResponse = struct {
    owned_reasoning: ?[]u8 = null,
    owned_content: ?[]u8 = null,
    norm_owned: ?[]u8 = null,
    routed: ?rp_mod.Delivery = null,

    split: chat_mod.ThinkSplit,
    /// Post-think content with tool markup intact (for tool parsing).
    content_for_tools: []const u8,
    /// Raw (or normalized) full text after stop cut (for Harmony/Muse/Inkling tool parsing & logprobs).
    final_text: []const u8,
    /// True when `content_for_tools` is already separated post-think content (never re-strip think tags).
    parse_content_only: bool,
    matched_stop: ?[]const u8 = null,
    /// Exact content token range when routed token-by-token (avoids `indexOf` collisions in logprobs).
    content_token_range: ?ContentTokenRange = null,

    pub fn deinit(self: *SplitResponse, allocator: std.mem.Allocator) void {
        if (self.owned_reasoning) |r| allocator.free(r);
        if (self.owned_content) |c| allocator.free(c);
        if (self.norm_owned) |n| allocator.free(n);
        if (self.routed) |*d| d.deinit(allocator);
    }
};

/// Constrained JSON-schema delivery split, falling back to the dialect-scoped think split.
pub fn splitConstrainedResponse(
    allocator: std.mem.Allocator,
    routed: *?rp_mod.Delivery,
    sampling: request_mod.SamplingParams,
    text: []const u8,
    payload_byte: ?usize,
    keep_markup: bool,
    opened: bool,
    thinking: bool,
    dialect: ?chat_mod.Dialect,
) !chat_mod.ThinkSplit {
    if (sampling.constraint) |c| {
        if (c.proto) |p| {
            routed.* = rp_mod.Delivery.init(p);
            const d = &routed.*.?;
            d.payload_byte = payload_byte;
            try d.feed(allocator, text);
            try d.finish(allocator);
            const reasoning = std.mem.trim(u8, d.reasoning.items, "\n ");
            return .{ .reasoning_content = if (reasoning.len == 0) null else reasoning, .content = d.content.items };
        }
    }
    return if (keep_markup) chat_mod.splitThinkBlockKeepingMarkup(text, thinking, opened, dialect) else chat_mod.splitThinkBlockFor(text, thinking, opened, dialect);
}

/// Finalize an already-driven `ReasoningGate` into a self-owned `SplitResponse`.
/// Used directly by streaming Responses (after the loop) and by `splitNonStreamResponse` (after
/// replaying `emittedIds()` through the same gate).
pub fn splitFromStreamGate(
    allocator: std.mem.Allocator,
    gate: *chat_mod.ReasoningGate,
    keep_markup: bool,
) !SplitResponse {
    if (gate.isAtomic()) {
        const owned_r = try gate.reasoning_buf.toOwnedSlice(allocator);
        errdefer allocator.free(owned_r);
        const owned_c = try gate.text_buf.toOwnedSlice(allocator);
        const r_trim = std.mem.trim(u8, owned_r, "\n ");
        const r_clean = if (keep_markup) r_trim else chat_mod.trimLeakedToolMarkup(r_trim);
        const c_for_tools = if (gate.atomicClosed()) std.mem.trimStart(u8, owned_c, "\n ") else owned_c;
        const c_vis = if (keep_markup) c_for_tools else chat_mod.trimLeakedToolMarkup(c_for_tools);
        return .{
            .owned_reasoning = owned_r,
            .owned_content = owned_c,
            .split = .{
                .reasoning_content = if (r_clean.len > 0) r_clean else null,
                .content = c_vis,
            },
            .content_for_tools = c_for_tools,
            .final_text = owned_c,
            .parse_content_only = true,
            .matched_stop = gate.matched_stop,
        };
    }

    const owned_raw = try gate.raw_buf.toOwnedSlice(allocator);
    errdefer allocator.free(owned_raw);
    const norm_owned = if (gate.split_thinking)
        try chat_mod.normalizeEmbeddedThinkBlocks(allocator, owned_raw, gate.dialect)
    else
        null;
    const final_text: []const u8 = norm_owned orelse owned_raw;
    const raw_split = chat_mod.splitThinkBlockKeepingMarkup(final_text, gate.split_thinking, gate.prompt_opened_think, gate.dialect);
    const vis_split = if (keep_markup) raw_split else chat_mod.splitThinkBlockFor(final_text, gate.split_thinking, gate.prompt_opened_think, gate.dialect);
    return .{
        .owned_content = owned_raw,
        .norm_owned = norm_owned,
        .split = vis_split,
        .content_for_tools = raw_split.content,
        .final_text = final_text,
        .parse_content_only = false,
        .matched_stop = gate.matched_stop,
    };
}

const ContentByteSpan = struct { token: usize, end: usize };

fn contentRangeFromSpans(full_content: []const u8, visible: []const u8, spans: []const ContentByteSpan) ContentTokenRange {
    if (visible.len == 0 or spans.len == 0) return .{ .start = 0, .end = 0 };
    const base = @intFromPtr(full_content.ptr);
    const vptr = @intFromPtr(visible.ptr);
    const v_start = if (vptr >= base and vptr + visible.len <= base + full_content.len)
        vptr - base
    else
        std.mem.indexOf(u8, full_content, visible) orelse return .{ .start = 0, .end = 0 };
    const v_end = v_start + visible.len;
    var tok_start: ?usize = null;
    var tok_end: usize = 0;
    for (spans) |sp| {
        if (sp.end <= v_start) continue;
        if (tok_start == null) tok_start = sp.token;
        tok_end = sp.token + 1;
        if (sp.end >= v_end) break;
    }
    const s = tok_start orelse return .{ .start = 0, .end = 0 };
    return .{ .start = s, .end = @max(tok_end, s) };
}

/// Unified non-streaming response split shared across chat, Anthropic, and Responses.
/// When `rp.atomic.active()`, replays `emitted_ids` through the same `ReasoningGate` used by
/// streaming so stream/non-stream parity holds by construction.
pub fn splitNonStreamResponse(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    result_text: []const u8,
    emitted_ids: []const u32,
    want_token_range: bool,
    sampling: request_mod.SamplingParams,
    constraint_payload_byte: ?usize,
    stop_sequences: []const []const u8,
    enable_thinking: bool,
    rp: ReasoningPolicy,
    has_tools: bool,
    keep_markup: bool,
) !SplitResponse {
    if (rp.atomic.active()) {
        var gate = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = enable_thinking,
            .prompt_opened_think = rp.opens_think,
            .split_thinking = rp.split_thinking,
            .has_tools = has_tools,
            .hold_content = true,
            .keep_reasoning_buf = true,
            .keep_raw_buf = true,
        });
        defer gate.deinit(allocator);

        var carry: Utf8Carry = .{};
        var tok_raw: std.ArrayList(u8) = .empty;
        defer tok_raw.deinit(allocator);
        var spans: std.ArrayList(ContentByteSpan) = .empty;
        defer spans.deinit(allocator);

        for (emitted_ids, 0..) |tid, i| {
            const dec = try carry.decodeAppend(allocator, lm, tok, tid, gate.dropsCarryBefore(tid), &tok_raw);
            if (dec.text.len == 0) {
                gate.noteCarryToken();
            } else {
                _ = try gate.step(allocator, tid, dec.text, stop_sequences, carry.len);
            }
            if (want_token_range) {
                // Record byte ownership before a later token releases a held stop prefix.
                // Leading whitespace is discarded if the next token opens a thought.
                if (gate.atomicInThink()) {
                    spans.clearRetainingCapacity();
                } else {
                    const end = gate.text_buf.items.len + gate.stop_stream.held.items.len + gate.lead_ws_buf.items.len + carry.len;
                    if (end > (if (spans.last()) |last| last.end else 0))
                        try spans.append(allocator, .{ .token = i, .end = end });
                }
            }
            if (gate.stopped) break;
        }
        if (!gate.stopped and gate.holdingStop()) {
            const tail = try gate.takeHeldStopInto(allocator, &tok_raw);
            _ = try gate.step(allocator, null, tail, stop_sequences, 0);
        }
        _ = try gate.finish(allocator);

        var out = try splitFromStreamGate(allocator, &gate, keep_markup);
        if (want_token_range) {
            out.content_token_range = contentRangeFromSpans(out.owned_content.?, out.split.content, spans.items);
        }
        return out;
    }

    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    var final_text: []const u8 = result_text;
    var matched_stop: ?[]const u8 = null;
    if (stops_mod.answerStopCut(result_text, result_text.len, stop_sequences, rp.opens_think and !constrained_proto, rp.split_thinking, rp.dialect)) |cut| {
        final_text = result_text[0..cut.index];
        matched_stop = cut.matched;
    }
    var norm_owned: ?[]u8 = null;
    errdefer if (norm_owned) |n| allocator.free(n);
    if (!constrained_proto and rp.split_thinking) {
        norm_owned = try chat_mod.normalizeEmbeddedThinkBlocks(allocator, final_text, rp.dialect);
        if (norm_owned) |n| final_text = n;
    }
    var routed: ?rp_mod.Delivery = null;
    errdefer if (routed) |*d| d.deinit(allocator);
    const vis_split = try splitConstrainedResponse(allocator, &routed, sampling, final_text, constraint_payload_byte, keep_markup, rp.opens_think, rp.split_thinking, rp.dialect);
    const raw_split = if (routed != null or keep_markup)
        vis_split
    else
        chat_mod.splitThinkBlockKeepingMarkup(final_text, rp.split_thinking, rp.opens_think, rp.dialect);
    return .{
        .norm_owned = norm_owned,
        .routed = routed,
        .split = vis_split,
        .content_for_tools = raw_split.content,
        .final_text = final_text,
        .parse_content_only = false,
        .matched_stop = matched_stop,
    };
}

/// Arm the forced tool-call opener for a `tool_choice` that obliges a call, or
/// null when the dialect has no opener we can spell or the thought cannot be
/// tracked. `forced` is allocated; the caller frees it after generation.
pub fn armToolForce(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32, forced_tool: ?chat_mod.ForcedTool) ?request_mod.ToolForce {
    const ft = forced_tool orelse return null;
    // Armed wherever the host's tokenizer is the model's (the Neural Engine too), so an engine that cannot force
    // a call refuses the request by name.
    if (lm.transformer == null and (lm.engine == null or lm.engine.?.caps().owns_tokenizer)) return null;
    const cc = lm.chat_config orelse return null;
    const text = (chat_mod.forcedToolOpener(allocator, cc.chat_template, ft) catch return null) orelse return null;
    defer allocator.free(text);
    const is_ctrl = promptOpensCtrlThink(allocator, lm, tok, prompt_ids);
    const opened = is_ctrl or promptOpensThink(allocator, lm, tok, prompt_ids);
    const closer = atomicTokenId(allocator, tok, if (is_ctrl) chat_mod.CTRL_THINK_CLOSE else chat_mod.BARE_THINK_CLOSER);
    if (opened and closer == null) return null;
    const opener = tok.encode(allocator, text) catch return null;
    defer allocator.free(opener);
    const sep = tok.encode(allocator, if (is_ctrl) "" else "\n\n") catch return null;
    defer allocator.free(sep);
    const head: usize = if (opened) 1 + sep.len else 0;
    const forced = allocator.alloc(u32, head + opener.len) catch return null;
    if (opened) {
        forced[0] = closer.?;
        @memcpy(forced[1..head], sep);
    }
    @memcpy(forced[head..], opener);
    log.info("  tool_choice: call opener enforced in-stream\n", .{});
    return .{ .closer_id = closer, .forced = forced, .opener_at = head, .in_think = opened };
}

/// The reasoning channels the model's plugin declares (`ChatFacts.reasoning_dialect`); unset off the plugin path.
pub fn reasoningDialect(c: *const ModelConfig) abi.ReasoningDialect {
    return if (c.plugin) |b| b.parsed.chat.reasoning_dialect else .unset;
}

pub fn promptOpensMuseHeader(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32) bool {
    if (modelSplitDialect(lm) != .muse or prompt_ids.len == 0) return false;
    const n = @min(prompt_ids.len, 8);
    const tail = decodeTokens(allocator, lm, tok, prompt_ids[prompt_ids.len - n ..], false) catch return false;
    defer allocator.free(tail);
    return chat_mod.promptTailOpensMuseHeader(tail);
}

/// A generated tag needs one unambiguous literal spelling in the template.
/// Dynamic or conflicting spellings retain the unsupported-format fallback.
fn templateThinkOpener(template: []const u8) ?[]const u8 {
    var found: ?[]const u8 = null;
    var offset: usize = 0;
    while (std.mem.indexOfPos(u8, template, offset, "<think")) |start| {
        const len = chat_mod.thinkOpenTagLenAt(template[start..]) orelse return null;
        const tag = template[start..][0..len];
        if (found) |previous| {
            if (!std.mem.eql(u8, previous, tag)) return null;
        }
        found = tag;
        offset = start + len;
    }
    return found;
}

const MarkerPair = struct { opener: u32, closer: u32 };

/// The aliased atomic opener+closer for the last non-whitespace prompt token, when
/// that token is a K2 think opener (`Tokenizer.markerCloserFor`).
fn promptOpenerMarkerPair(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32) ?MarkerPair {
    if (tok.marker_closers == null) return null;
    var i = prompt_ids.len;
    while (i > 0 and prompt_ids.len - i < 8) {
        i -= 1;
        const id = prompt_ids[i];
        if (tok.markerCloserFor(id)) |closer| return .{ .opener = id, .closer = closer };
        const text = decodeTokens(allocator, lm, tok, prompt_ids[i..][0..1], false) catch return null;
        defer allocator.free(text);
        if (std.mem.trim(u8, text, "\n\r\t ").len != 0) return null;
    }
    return null;
}

fn promptOpenerMarkerCloser(allocator: std.mem.Allocator, lm: *LoadedModel, tok: *const Tokenizer, prompt_ids: []const u32) ?u32 {
    return if (promptOpenerMarkerPair(allocator, lm, tok, prompt_ids)) |p| p.closer else null;
}

/// Resolve a reasoning protocol from the rendered prompt and template. Tokenizer
/// indexes and exact recovery suffixes are cached on the loaded model.
pub fn resolveReasoningProtocol(
    allocator: std.mem.Allocator,
    io: std.Io,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    chat_config: *const chat_mod.ChatConfig,
    prompt_ids: []const u32,
    proto_out: *rp_mod.Protocol,
    allow_reasoning: bool,
) bool {
    if (prompt_ids.len == 0 or lm.transformer == null) return false;
    const tail_n = @min(prompt_ids.len, 64);
    const tail = decodeTokens(allocator, lm, tok, prompt_ids[prompt_ids.len - tail_n ..], false) catch return false;
    defer allocator.free(tail);
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");

    const template = chat_config.chat_template;
    const kind = chat_mod.dialectForTemplate(template) orelse .bare_think;
    proto_out.* = .{ .kind = kind };
    const proto = proto_out;
    if (kind != .bare_think) {
        proto.configureChannels();
        if (!proto.startFromPrompt(tail)) return false;
    } else {
        const d = resolveBareThinkDelimiters(allocator, lm, tok, prompt_ids, trimmed, template, false) orelse return false;
        proto.kind = d.kind;
        if (!d.from_prompt) {
            if (!proto.setOpener(d.openerText().?)) return false;
        }
        if (!proto.setCloser(d.closerText())) return false;
    }

    var final_header: [rp_mod.MAX_MARKER_BYTES]u8 = undefined;
    if (!allow_reasoning and !proto.finalOnly(&final_header)) return false;

    const closer = lm.reasoningMarker(allocator, io, proto.closerText()) catch return false;
    proto.closer_atomic = closer.atomic;
    proto.closer_suffix = closer.suffix;
    proto.closer_suffix_buf = closer.tokens;
    proto.closer_span_candidates = closer.close_candidates;
    if (closer.atomic == null) {
        const run = closer.suffix[0];
        if (run.len == 0 or !proto.setForced(closer.tokens[run.offset..][0..run.len])) return false;
    }
    if (proto.openerText()) |text| {
        const opener = lm.reasoningMarker(allocator, io, text) catch return false;
        proto.opener_atomic = opener.atomic;
        proto.opener_suffix = opener.suffix;
        proto.opener_suffix_buf = opener.tokens;
        proto.opener_candidates = opener.open_candidates;
        if (opener.atomic == null and opener.open_candidates.len == 0) return false;
    }
    for (proto.headers[0..proto.header_len]) |*rule| {
        const marker = lm.reasoningMarker(allocator, io, rule.text) catch return false;
        if (marker.suffix[0].len == 0) return false;
        rule.text = marker.text;
        rule.candidates = marker.open_candidates;
        rule.suffix = marker.suffix;
        rule.tokens = marker.tokens;
    }
    // Structural special ids remain separate from JSON token bytes.
    if (proto.closer_atomic) |id| {
        proto.specials[proto.special_len] = .{ .id = id, .text = closer.text };
        proto.special_len += 1;
    }
    for ([_][]const u8{
        "<|start|>",         "<|channel|>",          "<|message|>",      "<|channel>",      "<channel|>",
        "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|end|>",
        "<|eom|>",           "<ctrl0>",              "<ctrl1>",          "<ctrl2>",         "<ctrl3>",
        "<ctrl4>",           "<ctrl100>",
    }) |text| {
        if (proto.special_len >= proto.specials.len) break;
        if (tok.specialTokenId(text)) |id| {
            proto.specials[proto.special_len] = .{ .id = id, .text = text };
            proto.special_len += 1;
        }
    }
    return true;
}

/// `effort` is the client's raw string, borrowed from the parsed request JSON
/// (which outlives the handler) — dsv4-family templates map it into the
/// render via `chat.dsv4EffortFor`; every other consumer only reads
/// enable/budget.
const ReasoningEffort = struct { enable: bool, budget: i32, effort: ?[]const u8 = null };

/// The request's `--reasoning-budget`: the generation-defaults budget rule replaces the flag; every effort word
/// takes it.
pub fn defaultReasoningBudget(gen: generation_settings.Profile) i32 {
    return gen.value(i32, .reasoning_budget) orelse http_server.serverState().server_config.default_reasoning_budget;
}

/// A forced budget rule replaces whatever the request and its effort word decided.
pub fn forcedReasoningBudget(gen: generation_settings.Profile, budget: i32) i32 {
    return if (gen.forced(.reasoning_budget)) gen.value(i32, .reasoning_budget).? else budget;
}

/// A request field at the top level, else inside vLLM's `chat_template_kwargs` object.
fn requestField(root: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    if (root.get(name)) |v| return v;
    const kw = root.get("chat_template_kwargs") orelse return null;
    return if (kw == .object) kw.object.get(name) else null;
}

/// OpenAI-standard `reasoning_effort` on chat/completions (none | minimal |
/// low | medium | high | xhigh — values are model-dependent, so unknown
/// strings still enable). "none" is an explicit off (the gpt-5.1 default
/// spelling). Absent or non-string → null: the vendor `enable_thinking` bool
/// stays in charge and existing clients see zero behavior change.
fn parseReasoningEffort(root: std.json.ObjectMap, default_budget: i32) ?ReasoningEffort {
    const v = requestField(root, "reasoning_effort") orelse return null;
    if (v != .string) return null;
    return reasoningEffortFromWord(v.string, default_budget);
}

/// One effort word → one thinking config, whatever field carried the word —
/// OpenAI's flat `reasoning_effort` and Anthropic's `output_config.effort`
/// must not drift on what "low" means. A word reaches the template and never caps thinking (other engines cut no
/// thought for it): only a number someone set, `default_budget`, does.
pub fn reasoningEffortFromWord(word: []const u8, default_budget: i32) ReasoningEffort {
    return .{ .enable = !std.mem.eql(u8, word, "none"), .budget = default_budget, .effort = word };
}

/// Anthropic `output_config` — the 2026 spelling Claude Code sends: `effort`
/// in place of the older `thinking` budget object, and `format` where this
/// surface previously had no structured-output request at all. Ignored, it
/// served every Claude Code request at the arch default with an UNLIMITED
/// thinking budget (8-minute retries at 16k thinking tokens
/// each) and answered `json_schema` requests with markdown prose the client
/// rejects — which is what fed the retry loop.
const AnthropicOutputConfig = struct {
    effort: ?[]const u8 = null,
    /// `format.schema` when `format.type == "json_schema"`; null otherwise.
    schema: ?std.json.Value = null,
    /// `format.type == "json_schema"` with no object schema to enforce.
    schema_invalid: bool = false,
};

pub fn parseAnthropicOutputConfig(root: std.json.ObjectMap) AnthropicOutputConfig {
    var out: AnthropicOutputConfig = .{};
    const oc = root.get("output_config") orelse return out;
    if (oc != .object) return out;
    if (oc.object.get("effort")) |e| {
        if (e == .string) out.effort = e.string;
    }
    if (oc.object.get("format")) |f| {
        if (f == .object) {
            const ftype = if (f.object.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, ftype, "json_schema")) {
                out.schema = f.object.get("schema");
                if (out.schema == null or out.schema.? != .object) {
                    out.schema = null;
                    out.schema_invalid = true;
                }
            }
        }
    }
    return out;
}

fn thinkingFrom(enable: ?bool, effort: ?ReasoningEffort, fallback: bool) bool {
    if (enable == null and effort == null) return fallback;
    return (enable orelse false) or (if (effort) |e| e.enable else false);
}

/// The model's effort word fills in only when thinking ended up on and the request named none.
fn modelEffortIfThinking(model: ?ReasoningEffort, thinking: bool) ?ReasoningEffort {
    const m = model orelse return null;
    return if (thinking and m.enable) m else null;
}

const ChatThinking = struct { enable: bool, effort: ?ReasoningEffort };

/// An EXPLICIT client signal wins (`enable_thinking`, or an effort word, "none" being an
/// explicit OFF; the two stay OR'd). When the request names neither, the generation-defaults
/// rules (the model's `chat_template_kwargs` thinking keys among them) decide: the thinking
/// rule sets on/off and the effort rule only its level, the effort rule deciding on/off only
/// without a thinking rule; then the arch. A forced thinking or effort rule replaces the
/// request's switches.
pub fn resolveThinking(gen: generation_settings.Profile, enable: ?bool, request: ?ReasoningEffort, arch_default: bool, default_budget: i32) ChatThinking {
    const ignore = gen.forced(.enable_thinking) or gen.forced(.reasoning_effort);
    const req_effort = if (ignore) null else request;
    const model: ?ReasoningEffort = if (gen.value(generation_settings.Effort, .reasoning_effort)) |e|
        reasoningEffortFromWord(@tagName(e), default_budget)
    else
        null;
    const on = if (gen.forced(.enable_thinking))
        gen.value(bool, .enable_thinking).?
    else if (gen.forced(.reasoning_effort))
        model.?.enable
    else
        thinkingFrom(enable, req_effort, gen.value(bool, .enable_thinking) orelse if (model) |m| m.enable else arch_default);
    return .{ .enable = on, .effort = req_effort orelse modelEffortIfThinking(model, on) };
}

pub fn resolveChatThinking(root: std.json.ObjectMap, gen: generation_settings.Profile, arch_default: bool, default_budget: i32) ChatThinking {
    const enable: ?bool = if (requestField(root, "enable_thinking")) |v| (if (v == .bool) v.bool else null) else null;
    return resolveThinking(gen, enable, parseReasoningEffort(root, default_budget), arch_default, default_budget);
}

const SchemaThinkingPolicy = enum {
    no_mask,
    token_zero,
    deferred,
    fallback_thinking_off,
};

/// A schema grammar is safe with thinking only when generation can hand the
/// channel machinery to a resolved reasoning protocol (a prompt-opened think
/// block whose close the tokenizer can represent, or — for think-tag
/// templates — the unresolved opener choice). Every other masked surface
/// keeps the upstream thinking-off safety net. A finite response-side
/// reasoning budget also keeps that fallback because it can end the visible
/// think block before generation reaches the grammar boundary. Tools still
/// skip the mask.
pub fn schemaMasksThinking(
    has_schema: bool,
    has_tools: bool,
    enable_thinking: bool,
    has_finite_reasoning_budget: bool,
    protocol_ready: bool,
) SchemaThinkingPolicy {
    if (!has_schema or has_tools) return .no_mask;
    if (!enable_thinking) return .token_zero;
    if (has_finite_reasoning_budget) return .fallback_thinking_off;
    if (protocol_ready) return .deferred;
    return .fallback_thinking_off;
}

// ── tests ──

test "parseReasoningEffort: standard chat reasoning_effort opt-in maps to thinking + budget" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { body: []const u8, expect: ?ReasoningEffort }{
        // Absent or wrong type → null: the vendor enable_thinking flag stays
        // in charge and nothing changes for existing clients.
        .{ .body = "{}", .expect = null },
        .{ .body = "{\"reasoning_effort\":42}", .expect = null },
        // "none" is an explicit OFF (gpt-5.1 default), never an enable.
        .{ .body = "{\"reasoning_effort\":\"none\"}", .expect = .{ .enable = false, .budget = -1 } },
        // Every effort enables thinking at the launch budget: a word never caps thinking.
        .{ .body = "{\"reasoning_effort\":\"minimal\"}", .expect = .{ .enable = true, .budget = -1 } },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .expect = .{ .enable = true, .budget = -1 } },
        .{ .body = "{\"reasoning_effort\":\"medium\"}", .expect = .{ .enable = true, .budget = -1 } },
        .{ .body = "{\"reasoning_effort\":\"high\"}", .expect = .{ .enable = true, .budget = -1 } },
        // Unknown efforts (xhigh, future values) enable with the default
        // budget — spec values are model-dependent, never reject them.
        .{ .body = "{\"reasoning_effort\":\"xhigh\"}", .expect = .{ .enable = true, .budget = -1 } },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        const got = parseReasoningEffort(parsed.value.object, -1);
        if (case.expect) |want| {
            try std.testing.expectEqual(want.enable, got.?.enable);
            try std.testing.expectEqual(want.budget, got.?.budget);
            // The raw client string always rides along (dsv4 templates map it
            // into the render); it is the request body's own bytes.
            const v = parsed.value.object.get("reasoning_effort").?;
            try std.testing.expectEqualStrings(v.string, got.?.effort.?);
        } else {
            try std.testing.expect(got == null);
        }
    }
}

test "parseReasoningEffort: no word caps thinking; --reasoning-budget binds whatever the word" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { body: []const u8, default_budget: i32 }{
        .{ .body = "{\"reasoning_effort\":\"minimal\"}", .default_budget = -1 },
        .{ .body = "{\"reasoning_effort\":\"medium\"}", .default_budget = -1 },
        .{ .body = "{\"reasoning_effort\":\"xhigh\"}", .default_budget = -1 },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .default_budget = 4096 },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        const got = parseReasoningEffort(parsed.value.object, case.default_budget).?;
        try std.testing.expect(got.enable);
        try std.testing.expectEqual(case.default_budget, got.budget);
        // The raw string rides along: a template that reads it still renders it.
        try std.testing.expectEqualStrings(parsed.value.object.get("reasoning_effort").?.string, got.effort.?);
    }
}

test "parseAnthropicOutputConfig: Claude Code's shape yields effort AND the schema" {
    const allocator = std.testing.allocator;
    // Verbatim shape from the live capture (schema abbreviated).
    const body =
        \\{"output_config":{"effort":"high","format":{"type":"json_schema","schema":{"type":"object","properties":{"title":{"type":"string"}}}}}}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    const oc = parseAnthropicOutputConfig(parsed.value.object);
    try std.testing.expectEqualStrings("high", oc.effort.?);
    try std.testing.expect(oc.schema != null);
    try std.testing.expect(oc.schema.? == .object);
}

test "parseAnthropicOutputConfig: absent, non-object, and non-schema shapes stay null" {
    const allocator = std.testing.allocator;
    const cases = [_][]const u8{
        "{}",
        \\{"output_config":"high"}
        ,
        // effort alone — no format means no schema, never a crash.
        \\{"output_config":{"effort":"low"}}
        ,
        // a format we don't serve is not a schema request.
        \\{"output_config":{"format":{"type":"text"}}}
        ,
    };
    for (cases) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const oc = parseAnthropicOutputConfig(parsed.value.object);
        try std.testing.expect(oc.schema == null);
        try std.testing.expect(!oc.schema_invalid);
    }
    // json_schema declared with nothing to enforce is flagged, never a silent fall-open.
    for ([_][]const u8{
        \\{"output_config":{"format":{"type":"json_schema"}}}
        ,
        \\{"output_config":{"format":{"type":"json_schema","schema":"nope"}}}
        ,
    }) |body| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const oc = parseAnthropicOutputConfig(parsed.value.object);
        try std.testing.expect(oc.schema == null and oc.schema_invalid);
    }
    // The effort-alone case still carries its word.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator,
        \\{"output_config":{"effort":"low"}}
    , .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("low", parseAnthropicOutputConfig(parsed.value.object).effort.?);
}

test "reasoningEffortFromWord: none disables, words budget exactly like the OpenAI surface" {
    // "none" is an explicit off with the word kept for the template.
    const off = reasoningEffortFromWord("none", -1);
    try std.testing.expect(!off.enable);
    try std.testing.expectEqualStrings("none", off.effort.?);
    // A word enables thinking and keeps the launch budget: it never caps thinking.
    const low = reasoningEffortFromWord("low", -1);
    try std.testing.expect(low.enable);
    try std.testing.expectEqual(@as(i32, -1), low.budget);
    try std.testing.expectEqual(@as(i32, 512), reasoningEffortFromWord("minimal", 512).budget);
}

test "resolveChatThinking: an explicit request value outranks the arch default, silence takes it" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { body: []const u8, arch: bool, want: bool }{
        // Silent request → the arch default, either way.
        .{ .body = "{}", .arch = false, .want = false },
        .{ .body = "{}", .arch = true, .want = true },
        // An explicit false must survive a thinking-on arch — silently
        // ignoring a field the client set is the class this exists to avoid.
        .{ .body = "{\"enable_thinking\":false}", .arch = true, .want = false },
        .{ .body = "{\"reasoning_effort\":\"none\"}", .arch = true, .want = false },
        // An explicit enable works on an arch that defaults off.
        .{ .body = "{\"enable_thinking\":true}", .arch = false, .want = true },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .arch = false, .want = true },
        // Both present stay OR'd, as they always were.
        .{ .body = "{\"enable_thinking\":false,\"reasoning_effort\":\"high\"}", .arch = false, .want = true },
        .{ .body = "{\"enable_thinking\":true,\"reasoning_effort\":\"none\"}", .arch = false, .want = true },
        // A non-bool `enable_thinking` is not a signal; with nothing else in
        // the body the arch default still applies.
        .{ .body = "{\"enable_thinking\":\"yes\"}", .arch = true, .want = true },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(case.want, resolveChatThinking(parsed.value.object, .{}, case.arch, -1).enable);
    }
}

test "resolveChatThinking: the request decides, the generation-defaults rules fill its silence or force it, then the arch" {
    const allocator = std.testing.allocator;
    const Case = struct { body: []const u8, global_on: ?bool = null, model_on: ?bool = null, model_effort: ?generation_settings.Effort = null, force: bool = false, arch: bool = false, want: bool, effort: ?[]const u8 = null };
    const cases = [_]Case{
        .{ .body = "{}", .arch = true, .want = true },
        .{ .body = "{}", .model_on = true, .want = true },
        .{ .body = "{}", .model_on = false, .arch = true, .want = false },
        .{ .body = "{}", .model_effort = .high, .want = true, .effort = "high" },
        .{ .body = "{}", .model_effort = .none, .arch = true, .want = false },
        .{ .body = "{\"enable_thinking\":false}", .model_effort = .high, .want = false },
        .{ .body = "{\"enable_thinking\":true}", .model_effort = .high, .want = true, .effort = "high" },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .model_effort = .high, .want = true, .effort = "low" },
        // The thinking rule decides on/off; the effort rule only picks the level.
        .{ .body = "{}", .model_on = false, .model_effort = .medium, .arch = true, .want = false },
        .{ .body = "{}", .model_on = true, .model_effort = .none, .want = true },
        .{ .body = "{\"enable_thinking\":true}", .model_on = false, .model_effort = .medium, .want = true, .effort = "medium" },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .model_on = false, .model_effort = .medium, .want = true, .effort = "low" },
        // The more specific layer decides: a model's effort rule beats a global thinking rule.
        .{ .body = "{}", .global_on = false, .model_effort = .high, .want = true, .effort = "high" },
        .{ .body = "{}", .global_on = false, .arch = true, .want = false },
        // A forced rule replaces the request's switches, effort word included.
        .{ .body = "{\"enable_thinking\":false,\"reasoning_effort\":\"none\"}", .model_on = true, .force = true, .want = true },
        .{ .body = "{\"enable_thinking\":true,\"reasoning_effort\":\"high\"}", .model_on = false, .force = true, .arch = true, .want = false },
        .{ .body = "{\"enable_thinking\":false}", .model_effort = .low, .force = true, .want = true, .effort = "low" },
        // vLLM's spelling; the top-level field wins over it.
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .model_on = true, .want = false },
        .{ .body = "{\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"}}", .want = true, .effort = "medium" },
        .{ .body = "{\"enable_thinking\":true,\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = true },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        var global = generation_settings.Profile{};
        if (case.global_on) |on| global.set(.enable_thinking, .{ .boolean = on }, false);
        var model = generation_settings.Profile{};
        if (case.model_on) |on| model.set(.enable_thinking, .{ .boolean = on }, case.force);
        if (case.model_effort) |e| model.set(.reasoning_effort, .{ .effort = e }, case.force);
        const got = resolveChatThinking(parsed.value.object, .overlay(global, model), case.arch, -1);
        try std.testing.expectEqual(case.want, got.enable);
        if (case.effort) |w| try std.testing.expectEqualStrings(w, got.effort.?.effort.?) else try std.testing.expect(got.effort == null);
    }
}

test "resolveThinking: forced effort outranks unforced thinking defaults" {
    inline for (.{ false, true }) |arch_default| {
            var gen = generation_settings.Profile{};
            gen.set(.enable_thinking, .{ .boolean = true }, false);
            gen.set(.reasoning_effort, .{ .effort = .none }, true);
            const off = resolveThinking(gen, false, reasoningEffortFromWord("high", -1), arch_default, -1);
            try std.testing.expect(!off.enable);
            try std.testing.expect(off.effort == null);

            gen.set(.enable_thinking, .{ .boolean = false }, false);
            gen.set(.reasoning_effort, .{ .effort = .low }, true);
            const on = resolveThinking(gen, false, reasoningEffortFromWord("none", -1), arch_default, -1);
            try std.testing.expect(on.enable);
            try std.testing.expectEqualStrings("low", on.effort.?.effort.?);

            gen.set(.enable_thinking, .{ .boolean = false }, true);
            try std.testing.expect(!resolveThinking(gen, true, null, arch_default, -1).enable);
            gen.set(.enable_thinking, .{ .boolean = true }, true);
            gen.set(.reasoning_effort, .{ .effort = .none }, true);
            try std.testing.expect(resolveThinking(gen, false, null, arch_default, -1).enable);
    }
}

test "schema thinking policy defers only a resolved reasoning protocol" {
    const decide = schemaMasksThinking;
    try std.testing.expectEqual(SchemaThinkingPolicy.no_mask, decide(false, false, true, false, true));
    try std.testing.expectEqual(SchemaThinkingPolicy.no_mask, decide(true, true, true, true, true));
    try std.testing.expectEqual(SchemaThinkingPolicy.token_zero, decide(true, false, false, true, false));
    try std.testing.expectEqual(SchemaThinkingPolicy.deferred, decide(true, false, true, false, true));
    try std.testing.expectEqual(SchemaThinkingPolicy.fallback_thinking_off, decide(true, false, true, true, true));
    try std.testing.expectEqual(SchemaThinkingPolicy.fallback_thinking_off, decide(true, false, true, false, false));

    // A suffixed think tail classifies as resolvable (the resolver owns the
    // capability checks); channel-family and plain ChatML tails do not, and
    // keep the fallback — capability is never the tail's alone to decide.
    try std.testing.expect(chat_mod.promptThinkTailClass("<|im_start|>assistant\n<think:opensource>") == .suffixed);
    const unsupported_tails = [_][]const u8{
        "<|channel|>analysis<|message|>",
        "<|im_start|>assistant\n",
    };
    for (unsupported_tails) |tail| {
        try std.testing.expectEqual(SchemaThinkingPolicy.fallback_thinking_off, decide(true, false, true, false, chat_mod.promptThinkTailClass(tail) != .none));
    }
}

test "reasoning budget: the rule stands in for --reasoning-budget, forced it replaces the request's" {
    var gen = generation_settings.Profile{};
    try std.testing.expectEqual(http_server.serverState().server_config.default_reasoning_budget, defaultReasoningBudget(gen));
    gen.set(.reasoning_budget, .{ .number = 1024 }, false);
    try std.testing.expectEqual(@as(i32, 1024), defaultReasoningBudget(gen));
    // Every word takes the default budget, so an unforced rule caps it.
    try std.testing.expectEqual(@as(i32, 1024), reasoningEffortFromWord("xhigh", defaultReasoningBudget(gen)).budget);
    try std.testing.expectEqual(@as(i32, 1024), forcedReasoningBudget(gen, reasoningEffortFromWord("medium", defaultReasoningBudget(gen)).budget));
    gen.set(.reasoning_budget, .{ .number = 16 }, true);
    try std.testing.expectEqual(@as(i32, 16), forcedReasoningBudget(gen, 32000));
}

test "messageReasoningFromObj: reasoning_content round-trip, reasoning fallback, empty dropped" {
    const t = std.testing;
    const allocator = t.allocator;
    const cases = [_]struct { body: []const u8, want: ?[]const u8 }{
        // pi/vLLM SSE spelling — the live laguna case.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":\"two plus two\"}", .want = "two plus two" },
        // vLLM request spelling.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning\":\"twice two\"}", .want = "twice two" },
        // reasoning_content wins when both are present.
        .{ .body = "{\"role\":\"assistant\",\"reasoning_content\":\"a\",\"reasoning\":\"b\"}", .want = "a" },
        // Empty string is NOT reasoning — it would render the empty
        // <think></think> nothink signature the field exists to avoid.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":\"\"}", .want = null },
        // Non-string shapes are ignored, never crash.
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\",\"reasoning_content\":{\"x\":1}}", .want = null },
        .{ .body = "{\"role\":\"assistant\",\"content\":\"4\"}", .want = null },
    };
    for (cases) |case| {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, case.body, .{});
        defer parsed.deinit();
        const got = messageReasoningFromObj(parsed.value.object);
        if (case.want) |w| {
            try t.expectEqualStrings(w, got.?);
        } else {
            try t.expect(got == null);
        }
    }
}

test "generated think tags require an unambiguous literal template opener" {
    try std.testing.expectEqualStrings("<think>", templateThinkOpener("{{ '<think>' }} <think>").?);
    try std.testing.expectEqualStrings("<think:opensource>", templateThinkOpener("{{ '<think:opensource>' }}").?);
    try std.testing.expect(templateThinkOpener("<think> <think:opensource>") == null);
    try std.testing.expect(templateThinkOpener("<think:{{ suffix }}>") == null);
    try std.testing.expect(templateThinkOpener("assistant") == null);
}

test "an absent reasoning budget arms an unreachable bound, a set one keeps its value" {
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), thinkBoundBudget(-1));
    try std.testing.expectEqual(@as(u32, 0), thinkBoundBudget(0));
    try std.testing.expectEqual(@as(u32, 2048), thinkBoundBudget(2048));
}

test "resolveAtomicThink and splitNonStreamResponse: atomic boundaries, stops, doubled/mid closers, logprob range, and loop trim" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        const text = try a.dupe(u8, buf[0..try std.unicode.utf8Encode(cp, &buf)]);
        try tok.vocab.put(text, @intCast(byte));
        try tok.id_to_token.put(@intCast(byte), text);
        try tok.unicode_to_byte.put(cp, @intCast(byte));
    }
    const OPENER: u32 = 1000;
    const CLOSER: u32 = 1001;
    const BPE_CLOSE: u32 = 1002;
    const CTRL_OPEN: u32 = 1003;
    const CTRL_CLOSE: u32 = 1004;
    const CTRL_END: u32 = 1005;
    const M_OPEN = 1006;
    const M_CLOSE = 1007;
    const M_CALL = 1008;
    for ([_]struct { id: u32, text: []const u8, special: bool }{
        .{ .id = M_OPEN, .text = "[THINK]", .special = true },
        .{ .id = M_CLOSE, .text = "[/THINK]", .special = true },
        .{ .id = M_CALL, .text = "[TOOL_CALLS]", .special = true },
        .{ .id = OPENER, .text = "<think>", .special = true },
        .{ .id = CLOSER, .text = "</think>", .special = true },
        .{ .id = BPE_CLOSE, .text = "</think>", .special = false },
        .{ .id = CTRL_OPEN, .text = "<ctrl1>", .special = true },
        .{ .id = CTRL_CLOSE, .text = "<ctrl2>", .special = true },
        .{ .id = CTRL_END, .text = "<ctrl100>", .special = true },
    }) |e| {
        const dup = try a.dupe(u8, e.text);
        try tok.id_to_token.put(e.id, dup);
        if (e.special) try tok.special_tokens.put(dup, e.id) else try tok.vocab.put(dup, e.id);
    }
    var cc = chat_mod.ChatConfig{
        .chat_template = "<|im_start|>assistant\n<think>\n",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    var lm = LoadedModel{
        .allocator = a,
        .id = "test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = &tok,
        .chat_config = &cc,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };

    try std.testing.expectEqual(@as(?rp_mod.Kind, .bare_think), modelSplitDialect(&lm));
    const rp = resolveReasoningPolicy(a, &lm, &tok, &.{OPENER}, true, false);
    try std.testing.expectEqual(@as(?rp_mod.Kind, .bare_think), rp.dialect);
    try std.testing.expect(rp.opens_think);
    try std.testing.expectEqual(@as(?u32, OPENER), rp.atomic.opener);
    try std.testing.expectEqual(@as(?u32, CLOSER), rp.atomic.closer);
    // Foreign dialect declines atomic bare_think routing.
    try std.testing.expect(!resolveAtomicThinkFromTail(a, &lm, &tok, &.{OPENER}, "<think>", .gemma, false).active());
    // Ctrl prompt resolves turn_end alongside opener/closer.
    const at_ctrl = resolveAtomicThinkFromTail(a, &lm, &tok, &.{CTRL_OPEN}, "<ctrl1>", .bare_think, true);
    try std.testing.expectEqual(@as(?u32, CTRL_CLOSE), at_ctrl.closer);
    try std.testing.expectEqual(@as(?u32, CTRL_END), at_ctrl.turn_end);

    // Reasoning with BPE `</think>` + STOP inside reasoning, then CLOSER, then content with post-close CLOSER + STOP.
    const ids = [_]u32{ 'r', BPE_CLOSE, 'S', 'T', CLOSER, 'h', 'i', CLOSER, '!', 'S', 'T', 'x' };
    const text = try tok.decode(a, &ids, false);
    defer a.free(text);
    const stops = [_][]const u8{"ST"};
    var res = try splitNonStreamResponse(a, &lm, &tok, text, &ids, true, .{}, null, &stops, true, rp, false, true);
    defer res.deinit(a);
    try std.testing.expectEqualStrings("r</think>ST", res.split.reasoning_content.?);
    try std.testing.expectEqualStrings("hi</think>!", res.split.content);
    try std.testing.expectEqualStrings("ST", res.matched_stop.?);
    // Token range covers `h`..`!` (indices 5..9), never tokens inside reasoning or past stop.
    try std.testing.expectEqual(@as(usize, 5), res.content_token_range.?.start);
    try std.testing.expectEqual(@as(usize, 9), res.content_token_range.?.end);

    // Only the first S survives the overlapping ST stop.
    var overlap = try splitNonStreamResponse(a, &lm, &tok, "", &.{ CLOSER, 'S', 'S', 'T' }, true, .{}, null, &stops, true, rp, false, true);
    defer overlap.deinit(a);
    try std.testing.expectEqualStrings("S", overlap.split.content);
    try std.testing.expectEqual(@as(usize, 2), overlap.content_token_range.?.end);

    // Loop-trimmed prefix (`emittedIds()`) splits directly without decoding search.
    const trimmed_text = try tok.decode(a, ids[0..3], false);
    defer a.free(trimmed_text);
    var res2 = try splitNonStreamResponse(a, &lm, &tok, trimmed_text, ids[0..3], false, .{}, null, &.{}, true, rp, false, true);
    defer res2.deinit(a);
    try std.testing.expectEqualStrings("r</think>S", res2.split.reasoning_content.?);
    try std.testing.expectEqualStrings("", res2.split.content);

    // Paired stream vs non-stream check: closer inside a tool argument survives verbatim for BOTH
    // dedicated-token and ordinary-BPE spellings, and prose JSON after a quoted closer is not promoted.
    const pipeline = @import("../tools/pipeline.zig");
    const write_tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}}]
    ;
    for ([_]u32{ CLOSER, BPE_CLOSE }) |arg_closer| {
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(a);
        for ("plan") |ch| try seq.append(a, ch);
        try seq.append(a, '\n');
        try seq.append(a, CLOSER);
        for ("<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"") |ch| try seq.append(a, ch);
        try seq.append(a, arg_closer);
        for ("\"}}</tool_call>") |ch| try seq.append(a, ch);

        const full = try tok.decode(a, seq.items, false);
        defer a.free(full);
        var ns = try splitNonStreamResponse(a, &lm, &tok, full, seq.items, false, .{}, null, &.{}, true, rp, true, false);
        defer ns.deinit(a);
        try std.testing.expectEqualStrings("plan", ns.split.reasoning_content.?);

        var g = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = true,
            .prompt_opened_think = true,
            .split_thinking = true,
            .gated = true,
            .has_tools = true,
            .keep_reasoning_buf = true,
        });
        defer g.deinit(a);
        var st_r: std.ArrayList(u8) = .empty;
        defer st_r.deinit(a);
        for (seq.items) |tid| {
            const piece = try tok.decode(a, &.{tid}, false);
            defer a.free(piece);
            for (try g.step(a, tid, piece, &.{}, 0)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |s| try st_r.appendSlice(a, s),
                else => {},
            };
        }
        for (try g.finish(a)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |s| try st_r.appendSlice(a, s),
            else => {},
        };

        // Deltas match both trimmed Responses summary and non-streaming reasoning.
        try std.testing.expectEqualStrings("plan", st_r.items);
        try std.testing.expectEqualStrings(st_r.items, std.mem.trim(u8, g.reasoning_buf.items, "\n "));
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try std.testing.expectEqualStrings(ns.content_for_tools, plan.text);

        for ([_][]const u8{ ns.content_for_tools, plan.text }) |c_in| {
            const calls = (try pipeline.parseToolCallsForRequestContent(a, c_in, write_tools, true)) orelse
                return error.TestExpectedEqual;
            defer {
                for (calls) |tc| {
                    a.free(tc.name);
                    a.free(tc.arguments);
                }
                a.free(calls);
            }
            try std.testing.expectEqual(@as(usize, 1), calls.len);
            try std.testing.expectEqualStrings("write", calls[0].name);
            try std.testing.expectEqualStrings("{\"text\":\"</think>\"}", calls[0].arguments);
        }
    }

    // A Markdown document can quote the closer inside a DeepSeek write argument.
    inline for (.{ "", " " }) |space| {
        const open = "<｜DSML｜" ++ space;
        const close = "</｜DSML｜" ++ space;
        const prefix = open ++ "invoke name=\"write\">" ++ open ++ "parameter name=\"content\" string=\"true\">";
        const suffix = close ++ "parameter>" ++ close ++ "invoke>";
        var g = chat_mod.ReasoningGate.init(.{ .dialect = rp.dialect, .atomic = rp.atomic, .enable_thinking = true, .prompt_opened_think = true, .split_thinking = true, .gated = true, .has_tools = true });
        defer g.deinit(a);
        _ = try g.step(a, CLOSER, "</think>", &.{}, 0);
        _ = try g.step(a, 1, prefix, &.{}, 0);
        _ = try g.step(a, 2, "at `", &.{}, 0);
        _ = try g.step(a, CLOSER, "</think>", &.{}, 0);
        _ = try g.step(a, 3, "`; Claude Code looks frozen", &.{}, 0);
        _ = try g.step(a, 4, suffix, &.{}, 0);
        _ = try g.finish(a);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        const calls = (try pipeline.parseToolCallsFromPlan(a, plan, rp.dialect, false, null, true)) orelse return error.ExpectedToolCall;
        defer {
            for (calls) |call| {
                a.free(call.name);
                a.free(call.arguments);
            }
            a.free(calls);
        }
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expectEqualStrings("{\"content\":\"at `</think>`; Claude Code looks frozen\"}", calls[0].arguments);
    }

    {
        const ids_m = resolveAtomicThinkFromTail(a, &lm, &tok, &.{M_OPEN}, "[THINK]", .bare_think, true);
        var g = chat_mod.ReasoningGate.init(.{ .dialect = .bare_think, .atomic = ids_m, .enable_thinking = true, .prompt_opened_think = true, .split_thinking = true, .gated = true, .has_tools = true });
        defer g.deinit(a);
        _ = try g.step(a, 'x', "plan", &.{}, 0);
        try std.testing.expect(ids_m.active());
        _ = try g.step(a, M_CALL, "[TOOL_CALLS]", &.{}, 0);
        _ = try g.step(a, 'y', "fn[ARGS]{}", &.{}, 0);
        _ = try g.finish(a);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try std.testing.expectEqualStrings("[TOOL_CALLS]fn[ARGS]{}", plan.text);
    }

    // Prose example after quoted `</think>` must not be promoted to a bare-JSON `read_file` call
    // on either streaming or non-streaming paths.
    const read_tools =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    for ([_]u32{ BPE_CLOSE, CLOSER }) |prose_closer| {
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(a);
        for ("plan") |ch| try seq.append(a, ch);
        try seq.append(a, CLOSER);
        for ("Example after ") |ch| try seq.append(a, ch);
        try seq.append(a, prose_closer);
        for (" {\"path\":\"demo\"}") |ch| try seq.append(a, ch);

        const full = try tok.decode(a, seq.items, false);
        defer a.free(full);
        var ns = try splitNonStreamResponse(a, &lm, &tok, full, seq.items, false, .{}, null, &.{}, true, rp, true, false);
        defer ns.deinit(a);
        var g = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = true,
            .prompt_opened_think = true,
            .split_thinking = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        for (seq.items) |tid| {
            const piece = try tok.decode(a, &.{tid}, false);
            defer a.free(piece);
            _ = try g.step(a, tid, piece, &.{}, 0);
        }
        _ = try g.finish(a);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try std.testing.expectEqualStrings("Example after </think> {\"path\":\"demo\"}", ns.content_for_tools);
        try std.testing.expectEqualStrings(ns.content_for_tools, plan.text);
        try std.testing.expect(try pipeline.parseToolCallsFromSplit(a, ns, rp.dialect, rp.opens_think, read_tools, true) == null);
        try std.testing.expect(try pipeline.parseToolCallsFromPlan(a, plan, rp.dialect, rp.opens_think, read_tools, true) == null);
    }

    // Channel-header dialects (Harmony, Muse, Inkling) with the visible split (`keep_markup=!has_tools`,
    // shared across Chat, Anthropic, and Responses) parse tool calls via `parseToolCallsFromSplit`
    // without leaking channel headers into the visible tool preamble.
    const channel_cases = [_]struct {
        dialect: rp_mod.Kind,
        text: []const u8,
        want_name: []const u8,
        want_arg: []const u8,
        want_preamble: []const u8,
    }{
        .{
            .dialect = .harmony,
            .text = "<|channel|>analysis<|message|>Need file<|end|><|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{\"path\":\"a.txt\"}<|call|>",
            .want_name = "read_file",
            .want_arg = "{\"path\":\"a.txt\"}",
            .want_preamble = "",
        },
        .{
            .dialect = .harmony,
            .text = "<|channel|>analysis<|message|>Need file<|end|><|start|>assistant<|channel|>commentary<|message|>Checking now.<|end|><|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{\"path\":\"a.txt\"}<|call|>",
            .want_name = "read_file",
            .want_arg = "{\"path\":\"a.txt\"}",
            .want_preamble = "Checking now.",
        },
        .{
            .dialect = .muse,
            .text = "<|start|>assistant to=self<|message|>Need file<|eom|><|start|>assistant to=read_file<|message|><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke><|eom|>",
            .want_name = "read_file",
            .want_arg = "{\"path\":\"a.txt\"}",
            .want_preamble = "",
        },
        .{
            .dialect = .inkling,
            .text = "<|message_model|><|content_thinking|>Need file<|end_message|><|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}<|end_message|>",
            .want_name = "read_file",
            .want_arg = "{\"path\":\"a.txt\"}",
            .want_preamble = "",
        },
    };
    for (channel_cases) |tc| {
        const ch_rp = ReasoningPolicy{ .dialect = tc.dialect, .opens_think = false, .split_thinking = true, .atomic = .{} };
        var sp = try splitNonStreamResponse(a, &lm, &tok, tc.text, &.{}, false, .{}, null, &.{}, true, ch_rp, true, false);
        defer sp.deinit(a);
        try std.testing.expectEqualStrings("Need file", sp.split.reasoning_content.?);
        const preamble = stops_mod.visibleToolPreamble(sp.split.content);
        try std.testing.expectEqualStrings(tc.want_preamble, preamble);
        try std.testing.expect(std.mem.indexOf(u8, preamble, "<|start|>") == null);
        try std.testing.expect(std.mem.indexOf(u8, preamble, "<|channel|>") == null);
        const calls = (try pipeline.parseToolCallsFromSplit(a, sp, ch_rp.dialect, ch_rp.opens_think, read_tools, true)) orelse
            return error.TestExpectedEqual;
        defer {
            for (calls) |c| {
                a.free(c.name);
                a.free(c.arguments);
            }
            a.free(calls);
        }
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings(tc.want_name, calls[0].name);
        try std.testing.expectEqualStrings(tc.want_arg, calls[0].arguments);
    }
}

test "inkling think bound: commits text channel without tools, leaves tool choice open with tools, and refuses incomplete vocabs" {
    // Inkling commits `<|message_model|><|content_text|>` when no tools are active, `<|message_model|>` with tools, never bare `</think>`.
    const a = std.testing.allocator;
    const addSpecial = struct {
        fn put(tok: *Tokenizer, al: std.mem.Allocator, id: u32, text: []const u8) !void {
            const dup = try al.dupe(u8, text);
            tok.vocab.put(dup, id) catch |err| {
                al.free(dup);
                return err;
            };
            try tok.id_to_token.put(id, dup);
            const special_dup = try al.dupe(u8, text);
            tok.special_tokens.put(special_dup, id) catch |err| {
                al.free(special_dup);
                return err;
            };
        }
    }.put;

    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        const b: u8 = @intCast(byte);
        try tok.unicode_to_byte.put(cp, b);
        var ubuf: [4]u8 = undefined;
        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
        const s = try a.dupe(u8, ubuf[0..ulen]);
        tok.vocab.put(s, @intCast(byte)) catch |err| {
            a.free(s);
            return err;
        };
        try tok.id_to_token.put(@intCast(byte), s);
    }
    const MODEL_ID: u32 = 200001;
    const TEXT_ID: u32 = 200004;
    const THINK_ID: u32 = 200008;
    const END_ID: u32 = 200010;
    try addSpecial(&tok, a, MODEL_ID, inkling_mod.INKLING_MODEL_TAG);
    try addSpecial(&tok, a, TEXT_ID, inkling_mod.INKLING_TEXT_TAG);
    try addSpecial(&tok, a, THINK_ID, inkling_mod.INKLING_THINKING_TAG);
    try addSpecial(&tok, a, END_ID, inkling_mod.INKLING_END_TAG);

    var cc = chat_mod.ChatConfig{
        .chat_template = "{{ '<|message_model|><|content_thinking|>x<|end_message|>' }}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    var lm = LoadedModel{
        .allocator = a,
        .id = "inkling-test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = null,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = &cc,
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

    // Without tools: forced tail closes the thought and commits `<|message_model|><|content_text|>`.
    const plain_markers = resolveThinkBoundMarkers(a, &lm, &tok, &.{}, false, false) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(?u32, THINK_ID), plain_markers.opener);
    try std.testing.expectEqual(@as(?u32, null), plain_markers.opener_next);
    try std.testing.expectEqual(END_ID, plain_markers.closer);
    try std.testing.expectEqual(@as(u8, 2), plain_markers.post_close_len);
    try std.testing.expectEqualSlices(u32, &.{ MODEL_ID, TEXT_ID }, plain_markers.post_close[0..plain_markers.post_close_len]);

    const plain_forced = buildThinkBoundForced(a, &tok, plain_markers) orelse return error.TestUnexpectedResult;
    defer a.free(plain_forced);
    try std.testing.expect(plain_forced.len >= 4);
    try std.testing.expectEqualSlices(u32, &.{ END_ID, MODEL_ID, TEXT_ID }, plain_forced[plain_forced.len - 3 ..]);

    // Decoded forced sequence splits cleanly into reasoning and visible content with zero leaked markers.
    var seq = std.ArrayList(u32).empty;
    defer seq.deinit(a);
    try seq.appendSlice(a, &.{ MODEL_ID, THINK_ID, 'A', 'B' });
    try seq.appendSlice(a, plain_forced);
    try seq.appendSlice(a, &.{ 'O', 'K', END_ID });
    const decoded = try tok.decode(a, seq.items, false);
    defer a.free(decoded);
    const split = inkling_mod.splitInklingChannels(decoded) orelse return error.TestUnexpectedResult;
    try std.testing.expect(split.reasoning_content != null);
    try std.testing.expect(std.mem.startsWith(u8, split.reasoning_content.?, "AB"));
    try std.testing.expectEqualStrings("OK", split.content);

    // With tools: forced tail stops at `<|message_model|>` so tool invocation remains available.
    const tool_markers = resolveThinkBoundMarkers(a, &lm, &tok, &.{}, false, true) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u8, 1), tool_markers.post_close_len);
    try std.testing.expectEqualSlices(u32, &.{MODEL_ID}, tool_markers.post_close[0..tool_markers.post_close_len]);
    const tool_forced = buildThinkBoundForced(a, &tok, tool_markers) orelse return error.TestUnexpectedResult;
    defer a.free(tool_forced);
    try std.testing.expect(tool_forced.len >= 3);
    try std.testing.expectEqualSlices(u32, &.{ END_ID, MODEL_ID }, tool_forced[tool_forced.len - 2 ..]);

    // Missing `<|content_text|>` refuses the plain text tail while still allowing the tool-enabled tail.
    var no_text = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer no_text.deinit();
    try addSpecial(&no_text, a, MODEL_ID, inkling_mod.INKLING_MODEL_TAG);
    try addSpecial(&no_text, a, THINK_ID, inkling_mod.INKLING_THINKING_TAG);
    try addSpecial(&no_text, a, END_ID, inkling_mod.INKLING_END_TAG);
    try std.testing.expect(resolveThinkBoundMarkers(a, &lm, &no_text, &.{}, false, false) == null);
    try std.testing.expect(resolveThinkBoundMarkers(a, &lm, &no_text, &.{}, false, true) != null);

    // Missing `<|message_model|>` refuses both paths even when bare `</think>` exists in the vocab.
    var incomplete = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer incomplete.deinit();
    try addSpecial(&incomplete, a, THINK_ID, inkling_mod.INKLING_THINKING_TAG);
    try addSpecial(&incomplete, a, END_ID, inkling_mod.INKLING_END_TAG);
    try addSpecial(&incomplete, a, 200099, chat_mod.BARE_THINK_CLOSER);
    try std.testing.expect(resolveThinkBoundMarkers(a, &lm, &incomplete, &.{}, false, false) == null);
    try std.testing.expect(resolveThinkBoundMarkers(a, &lm, &incomplete, &.{}, false, true) == null);
}

test "promptOpensMuseHeader: detects embedded GGUF Muse template without plugin" {
    const a = std.testing.allocator;
    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    const putTok = struct {
        fn put(t: *Tokenizer, al: std.mem.Allocator, id: u32, text: []const u8) !void {
            const dup = try al.dupe(u8, text);
            t.vocab.put(dup, id) catch |err| {
                al.free(dup);
                return err;
            };
            try t.id_to_token.put(id, dup);
        }
    }.put;
    const START_ID: u32 = 200001;
    const MSG_ID: u32 = 200002;
    const ASSIST_ID: u32 = 10;
    const USER_HDR_ID: u32 = 11;
    const OTHER_ID: u32 = 12;
    try putTok(&tok, a, START_ID, "<|start|>");
    try putTok(&tok, a, MSG_ID, "<|message|>");
    try putTok(&tok, a, ASSIST_ID, "assistant");
    try putTok(&tok, a, USER_HDR_ID, " to=user");
    try putTok(&tok, a, OTHER_ID, "<|im_start|>assistant\n");

    var gguf_cfg = ModelConfig{ .model_type = "gguf", .weight_prefix = "model", .head_dim = 128 };
    var muse_cc = chat_mod.ChatConfig{
        .chat_template = @embedFile("../../../fixtures/muse15_chat_template.jinja"),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    var lm = LoadedModel{
        .allocator = a,
        .id = "muse-gguf-test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = &gguf_cfg,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = &muse_cc,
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

    // Bar: GGUF Muse prompt ending in `<|start|>assistant` arms muse_skip_header via template or engine tokenizer; committed headers and non-Muse templates do not.
    const open_prompt = [_]u32{ START_ID, ASSIST_ID };
    const committed_prompt = [_]u32{ START_ID, ASSIST_ID, USER_HDR_ID, MSG_ID };
    try std.testing.expectEqual(@as(?rp_mod.Kind, .muse), modelSplitDialect(&lm));
    try std.testing.expect(promptOpensMuseHeader(a, &lm, &tok, &open_prompt));
    try std.testing.expect(!promptOpensMuseHeader(a, &lm, &tok, &committed_prompt));

    var empty_tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer empty_tok.deinit();
    const FakeTok = struct {
        fn tokenBytes(_: *anyopaque, id: u32) callconv(.c) engine_abi.Str {
            const s: []const u8 = switch (id) {
                START_ID => "<|start|>",
                MSG_ID => "<|message|>",
                ASSIST_ID => "assistant",
                USER_HDR_ID => " to=user",
                else => "",
            };
            return .{ .ptr = s.ptr, .len = s.len };
        }
    };
    var fake_table: engine_abi.Engine = std.mem.zeroes(engine_abi.Engine);
    fake_table.token_bytes = FakeTok.tokenBytes;
    var dummy_handle: u8 = 0;
    var fake_served: served_mod.Served = .{
        .gpa = a,
        .kind = .llama,
        .table = &fake_table,
        .handle = &dummy_handle,
        .info = .{
            .name = .{},
            .version = .{},
            .caps = .{ .owns_tokenizer = true },
            .threading = .own_thread,
            .context_window = 8192,
            .max_concurrent = 1,
            .embedding_dims = 0,
            .eos = .{},
            .startup = .{},
        },
        .host = undefined,
        .progress = undefined,
        .gauges = undefined,
        .metrics = null,
    };
    lm.engine = &fake_served;
    try std.testing.expect(promptOpensMuseHeader(a, &lm, &empty_tok, &open_prompt));
    try std.testing.expect(!promptOpensMuseHeader(a, &lm, &empty_tok, &committed_prompt));
    lm.engine = null;

    var harmony_cc = muse_cc;
    harmony_cc.chat_template = "<|start|>assistant<|channel|>analysis<|message|>";
    lm.chat_config = &harmony_cc;
    try std.testing.expectEqual(@as(?rp_mod.Kind, .harmony), modelSplitDialect(&lm));
    try std.testing.expect(!promptOpensMuseHeader(a, &lm, &tok, &open_prompt));

    var other_cc = muse_cc;
    other_cc.chat_template = "<|im_start|>assistant\n<think>\n";
    lm.chat_config = &other_cc;
    try std.testing.expect(!promptOpensMuseHeader(a, &lm, &tok, &open_prompt));
    try std.testing.expect(!promptOpensMuseHeader(a, &lm, &tok, &.{OTHER_ID}));

    var plug_buf: abi.ModelTable = undefined;
    const Binding = @typeInfo(@typeInfo(@FieldType(ModelConfig, "plugin")).optional.child).pointer.child;
    var parsed_buf: Binding = .{
        .table = &plug_buf,
        .parsed = .{ .chat = .{ .reasoning_dialect = .muse } },
    };
    var plug_cfg = ModelConfig{ .model_type = "muse", .plugin = &parsed_buf };
    var empty_cc = muse_cc;
    empty_cc.chat_template = "";
    lm.config = &plug_cfg;
    lm.chat_config = &empty_cc;
    try std.testing.expect(promptOpensMuseHeader(a, &lm, &tok, &open_prompt));
}

test "promptOpensMuseHeader: armed ReasoningGate splits embedded GGUF Muse reasoning, content, and ATEM tools" {
    const a = std.testing.allocator;
    var empty_tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer empty_tok.deinit();
    const START_ID: u32 = 200001;
    const ASSIST_ID: u32 = 10;
    const FakeTok = struct {
        fn tokenBytes(_: *anyopaque, id: u32) callconv(.c) engine_abi.Str {
            const s: []const u8 = switch (id) {
                START_ID => "<|start|>",
                ASSIST_ID => "assistant",
                else => "",
            };
            return .{ .ptr = s.ptr, .len = s.len };
        }
    };
    var fake_table: engine_abi.Engine = std.mem.zeroes(engine_abi.Engine);
    fake_table.token_bytes = FakeTok.tokenBytes;
    var dummy_handle: u8 = 0;
    var fake_served: served_mod.Served = .{
        .gpa = a,
        .kind = .llama,
        .table = &fake_table,
        .handle = &dummy_handle,
        .info = .{
            .name = .{},
            .version = .{},
            .caps = .{ .owns_tokenizer = true },
            .threading = .own_thread,
            .context_window = 8192,
            .max_concurrent = 1,
            .embedding_dims = 0,
            .eos = .{},
            .startup = .{},
        },
        .host = undefined,
        .progress = undefined,
        .gauges = undefined,
        .metrics = null,
    };
    var gguf_cfg = ModelConfig{ .model_type = "gguf", .weight_prefix = "model", .head_dim = 128 };
    var muse_cc = chat_mod.ChatConfig{
        .chat_template = @embedFile("../../../fixtures/muse15_chat_template.jinja"),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = a,
    };
    var lm = LoadedModel{
        .allocator = a,
        .id = "muse-gguf-stream-test",
        .path = "",
        .bytes_on_disk = null,
        .arch_hint = "",
        .config = &gguf_cfg,
        .weights = null,
        .transformer = null,
        .tokenizer = null,
        .chat_config = &muse_cc,
        .vision_encoder = null,
        .drafter = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .engine = &fake_served,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .unloaded,
        .error_name = null,
    };

    // Bar: embedded GGUF Muse resolves dialect + muse_skip_header via engine tokenizer and splits SSE deltas cleanly across plain, direct, and ATEM tool turns.
    const open_prompt = [_]u32{ START_ID, ASSIST_ID };
    const rp = resolveReasoningPolicy(a, &lm, &empty_tok, &open_prompt, true, false);
    const muse_skip = promptOpensMuseHeader(a, &lm, &empty_tok, &open_prompt);
    try std.testing.expectEqual(@as(?chat_mod.Dialect, .muse), rp.dialect);
    try std.testing.expect(muse_skip);

    for ([_]bool{ false, true }) |has_tools| {
        var gate = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = true,
            .prompt_opened_think = rp.opens_think,
            .split_thinking = rp.split_thinking,
            .gated = has_tools,
            .has_tools = has_tools,
            .muse_skip_header = muse_skip,
        });
        defer gate.deinit(a);
        var rc = std.ArrayList(u8).empty;
        defer rc.deinit(a);
        var vis = std.ArrayList(u8).empty;
        defer vis.deinit(a);
        for ([_][]const u8{
            " ",
            "to",
            "=",
            "self",
            "<|message|>",
            "Plan: 20+22",
            "<|eom|>",
            "<|start|>",
            "assistant",
            " to",
            "=",
            "user",
            "<|message|>",
            "{\"sum\":",
            "42}",
        }) |ch| {
            for (try gate.step(a, null, ch, &.{}, 0)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
                .content => |c| try vis.appendSlice(a, c),
                else => {},
            };
        }
        for (try gate.finish(a)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
            .content => |c| try vis.appendSlice(a, c),
            else => {},
        };
        try std.testing.expectEqualStrings("Plan: 20+22", rc.items);
        try std.testing.expectEqualStrings("{\"sum\":42}", vis.items);
        try std.testing.expect(std.mem.indexOf(u8, vis.items, "to=self") == null);
    }

    {
        var gate = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = true,
            .prompt_opened_think = rp.opens_think,
            .split_thinking = rp.split_thinking,
            .gated = false,
            .has_tools = false,
            .muse_skip_header = muse_skip,
        });
        defer gate.deinit(a);
        var rc = std.ArrayList(u8).empty;
        defer rc.deinit(a);
        var vis = std.ArrayList(u8).empty;
        defer vis.deinit(a);
        for ([_][]const u8{ " to", "=", "user", "<|message|>", "Direct answer" }) |ch| {
            for (try gate.step(a, null, ch, &.{}, 0)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
                .content => |c| try vis.appendSlice(a, c),
                else => {},
            };
        }
        for (try gate.finish(a)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
            .content => |c| try vis.appendSlice(a, c),
            else => {},
        };
        try std.testing.expectEqualStrings("", rc.items);
        try std.testing.expectEqualStrings("Direct answer", vis.items);
    }

    {
        var gate = chat_mod.ReasoningGate.init(.{
            .dialect = rp.dialect,
            .atomic = rp.atomic,
            .enable_thinking = true,
            .prompt_opened_think = rp.opens_think,
            .split_thinking = rp.split_thinking,
            .gated = true,
            .has_tools = true,
            .muse_skip_header = muse_skip,
        });
        defer gate.deinit(a);
        var rc = std.ArrayList(u8).empty;
        defer rc.deinit(a);
        var vis = std.ArrayList(u8).empty;
        defer vis.deinit(a);
        for ([_][]const u8{
            " to",
            "=self",
            "<|message|>",
            "check weather",
            "<|eom|>",
            "<|start|>",
            "assistant to=functions.get_weather",
            "<|message|>",
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Berlin</atem:parameter></atem:invoke>",
            "<|eom|>",
        }) |ch| {
            for (try gate.step(a, null, ch, &.{}, 0)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
                .content => |c| try vis.appendSlice(a, c),
                else => {},
            };
        }
        for (try gate.finish(a)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |r| try rc.appendSlice(a, r),
            .content => |c| try vis.appendSlice(a, c),
            else => {},
        };
        try std.testing.expectEqualStrings("check weather", rc.items);
        try std.testing.expectEqualStrings("", vis.items);
        const parsed = (try chat_mod.parseToolCalls(a, gate.text_buf.items)).?;
        defer {
            for (parsed) |tc| {
                a.free(tc.name);
                a.free(tc.arguments);
            }
            a.free(parsed);
        }
        try std.testing.expectEqual(@as(usize, 1), parsed.len);
        try std.testing.expectEqualStrings("get_weather", parsed[0].name);
        try std.testing.expectEqualStrings("{\"city\":\"Berlin\"}", parsed[0].arguments);
    }
}
