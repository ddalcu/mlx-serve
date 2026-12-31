//! Unified per-token reasoning gate and end-of-stream resolver.
//!
//! One state machine (`ReasoningGate`) drives every unconstrained streaming surface
//! (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`) as well as non-streaming
//! atomic replay over `emittedIds()`. When the dialect has a dedicated special-token
//! closer (`AtomicThink.active()`), boundaries are decided strictly by token ID so
//! ordinary BPE subwords spelling `</think>` stay prose and post-close closers stay
//! payload verbatim. Otherwise boundaries are decided by the dialect-scoped text
//! scanners. Handlers never branch on `atomic.active()`.

const std = @import("std");
const testing = std.testing;

const Dialect = @import("think_tags.zig").Dialect;
const ThinkSplit = @import("think_tags.zig").ThinkSplit;
const isBareThinkDialect = @import("think_tags.zig").isBareThinkDialect;
const CTRL_TURN_END = @import("think_tags.zig").CTRL_TURN_END;
const stripLeadingThinkOpenerStep = @import("think_tags.zig").stripLeadingThinkOpenerStep;
const stripLeadingThinkOpenerForEos = @import("think_tags.zig").stripLeadingThinkOpenerForEos;
const findPlainThinkClose = @import("think_tags.zig").findPlainThinkClose;
const classifyCloseChannelAfter = @import("think_tags.zig").classifyCloseChannelAfter;
const stripPostCloseMarkers = @import("think_tags.zig").stripPostCloseMarkers;
const thinkFlushSafeLen = @import("think_tags.zig").thinkFlushSafeLen;
const nextCleanReasoningChunk = @import("think_tags.zig").nextCleanReasoningChunk;
const consumePrefix = @import("think_tags.zig").consumePrefix;
const modelThinkOpener = @import("think_tags.zig").modelThinkOpener;
const isChannelMarkerToken = @import("inkling.zig").isChannelMarkerToken;
const museHeaderSkipNext = @import("muse.zig").museHeaderSkipNext;
const museHeaderOpensReasoning = @import("muse.zig").museHeaderOpensReasoning;
const museContentHeaderSkip = @import("muse.zig").museContentHeaderSkip;
const nextThinkOpen = @import("split.zig").nextThinkOpen;
const splitThinkBlockFor = @import("split.zig").splitThinkBlockFor;
const splitThinkBlockKeepingMarkup = @import("split.zig").splitThinkBlockKeepingMarkup;
const normalizeEmbeddedThinkBlocks = @import("split.zig").normalizeEmbeddedThinkBlocks;
const streamTailContent = @import("split.zig").streamTailContent;
const ThinkScan = @import("stream_gate.zig").ThinkScan;
const ToolScan = @import("stream_gate.zig").ToolScan;
const thinkOpenTagLenAt = @import("think_tags.zig").thinkOpenTagLenAt;
const ReasoningScan = @import("stream_gate.zig").ReasoningScan;
const streamThinkGateScan = @import("stream_gate.zig").streamThinkGateScan;
const streamTailIsReasoning = @import("stream_gate.zig").streamTailIsReasoning;
const streamContentLead = @import("stream_gate.zig").streamContentLead;
const streamableReasoning = @import("stream_gate.zig").streamableReasoning;
const unstreamedReasoning = @import("stream_gate.zig").unstreamedReasoning;
const nextUnstreamedCleanReasoning = @import("stream_gate.zig").nextUnstreamedCleanReasoning;
const trimLeakedToolMarkup = @import("../tools/markup_trim.zig").trimLeakedToolMarkup;
const StopStream = @import("../stops.zig").StopStream;

pub const AtomicThink = struct {
    opener: ?u32 = null,
    closer: ?u32 = null,
    turn_end: ?u32 = null,
    /// Mistral v15 starts a call without necessarily emitting [/THINK].
    tool_open: ?u32 = null,

    pub fn active(self: AtomicThink) bool {
        return self.closer != null;
    }

    pub fn isBoundaryId(self: AtomicThink, id: u32) bool {
        return (self.opener != null and id == self.opener.?) or
            (self.closer != null and id == self.closer.?) or
            self.tool_open == id or
            (self.turn_end != null and id == self.turn_end.?);
    }
};

pub const AtomicPhase = enum { undecided, reasoning, content };
pub const AtomicRoute = enum { reasoning, content, hold_ws, skip };

/// Single-pass boundary detector (`undecided -> reasoning -> content`, or straight to `content`)
/// for bare-think dialects whose tokenizer defines a dedicated special closer token.
pub const AtomicThinkRouter = struct {
    ids: AtomicThink,
    phase: AtomicPhase,
    closed: bool = false,
    seen_any_token: bool = false,
    enable_thinking: bool,

    pub fn init(ids: AtomicThink, enable_thinking: bool, prompt_opened_think: bool) AtomicThinkRouter {
        return .{
            .ids = ids,
            .phase = if (prompt_opened_think) .reasoning else if (ids.opener != null) .undecided else .content,
            .enable_thinking = enable_thinking,
        };
    }

    pub fn inThink(self: *const AtomicThinkRouter) bool {
        return self.phase == .reasoning;
    }

    /// Record a token whose bytes were held entirely in UTF-8 carry (incomplete codepoint).
    pub fn noteCarryToken(self: *AtomicThinkRouter) void {
        self.seen_any_token = true;
        if (self.phase == .undecided) self.phase = .content;
    }

    /// Advance by one token. Once in `.content`, all non-`turn_end` tokens — including any
    /// subsequent `closer` IDs — remain payload verbatim.
    pub fn step(self: *AtomicThinkRouter, token_id: u32, token_text: []const u8) AtomicRoute {
        const is_first = !self.seen_any_token;
        self.seen_any_token = true;
        if (self.ids.turn_end) |tid| if (token_id == tid) return .skip;
        switch (self.phase) {
            .reasoning => {
                if (self.ids.closer == token_id or self.ids.tool_open == token_id) {
                    self.phase = .content;
                    self.closed = true;
                    return if (self.ids.tool_open == token_id) .content else .skip;
                }
                if (is_first) if (self.ids.opener) |oid| if (token_id == oid) return .skip;
                return .reasoning;
            },
            .undecided => {
                if (self.ids.opener) |oid| if (token_id == oid) {
                    if (is_first or self.enable_thinking) {
                        self.phase = .reasoning;
                        return .skip;
                    }
                };
                if (self.enable_thinking and std.mem.trim(u8, token_text, " \t\r\n").len == 0) return .hold_ws;
                self.phase = .content;
                return .content;
            },
            .content => return .content,
        }
    }
};

pub const LeadMode = enum {
    /// Suppress an all-whitespace leading chunk (`streamContentLead`), preserving whole-token logprobs.
    whole_token,
    /// Trim leading `\n ` prefix on the first visible chunk after a closed thought (Responses).
    trim_after_close,
};

pub const ReasoningGateConfig = struct {
    dialect: ?Dialect = null,
    atomic: AtomicThink = .{},
    enable_thinking: bool = false,
    prompt_opened_think: bool = false,
    split_thinking: bool = true,
    /// Buffer content for tool-call / Harmony channel resolution.
    gated: bool = false,
    has_tools: bool = false,
    /// Suppress live content emissions (Responses with tools, or non-streaming replay).
    hold_content: bool = false,
    /// Anthropic: keep a thought re-opened after visible text buffered until its split.
    hold_reopened_thought: bool = false,
    /// Retain full accumulated reasoning buffer (Responses / non-streaming).
    keep_reasoning_buf: bool = false,
    /// Retain unbroken raw text buffer across `.split_think` clears (Responses).
    keep_raw_buf: bool = false,
    /// Plain-mode Muse prompt-opened header skip (`promptOpensMuseHeader`).
    muse_skip_header: bool = false,
    /// Stream-side reasoning token cap (< 0 = unlimited).
    reasoning_budget: i32 = -1,
    lead_mode: LeadMode = .whole_token,
};

pub const LpsSent = struct { bytes: usize, carry: usize };
pub const LpsSkip = struct { tail_len: usize, off_in_tail: usize };

pub const Event = union(enum) {
    /// Incremental reasoning delta (token count already tracked on the gate).
    reasoning: []const u8,
    /// Multi-token reasoning remainder flushed at a non-atomic `.split_think` boundary.
    reasoning_bulk: []const u8,
    thought_closed,
    budget_exhausted,
    content: []const u8,
    lps_sent: LpsSent,
    lps_drop_pending,
    lps_skip_to_content: LpsSkip,
};

pub const ToolParsePlan = struct {
    /// Text to parse for tools (empty when tool parsing must not run, e.g. unclosed thought).
    text: []const u8,
    /// True when `text` is already separated post-think content (`parseToolCallsForRequestContent`);
    /// false when channel headers or unsplit text remain (`parseToolCallsForDialect`).
    content_only: bool,
    /// Full (or Gemma-normalized) text for `parseToolCallsForDialect` and `endReasoningForTools`.
    raw_text: []const u8,
    norm_owned: ?[]u8 = null,

    pub fn deinit(self: ToolParsePlan, allocator: std.mem.Allocator) void {
        if (self.norm_owned) |n| allocator.free(n);
    }
};

pub const EndTail = struct {
    norm_owned: ?[]u8 = null,
    /// Remaining unstreamed reasoning slice (iterate with `nextUnstreamedCleanReasoning`).
    reasoning: []const u8 = "",
    /// Remaining visible content to emit when no tool calls were parsed (already trimmed/lead-checked).
    content: []const u8 = "",
    /// Raw buffer backing `content` for `StreamLogprobs.skipToContent`.
    raw_slab: []const u8 = "",

    pub fn deinit(self: EndTail, allocator: std.mem.Allocator) void {
        if (self.norm_owned) |n| allocator.free(n);
    }
};

const Span = struct { start: usize, len: usize };
const RawEvent = union(enum) {
    reasoning: Span,
    reasoning_bulk: Span,
    thought_closed,
    budget_exhausted,
    content: Span,
    lps_sent: LpsSent,
    lps_drop_pending,
    lps_skip_to_content: LpsSkip,
};

/// The reasoning the split before a tool call (or at EOS) may still send. Past the cap it was
/// streamed in full. Past a thought the stream already closed, the buffer holds what followed it,
/// streamed as content, unless a thought re-opened there and is still held.
pub fn endReasoning(text: []const u8, split: ?[]const u8, budget_exhausted: bool, think_closed: bool, dialect: ?Dialect) []const u8 {
    if (budget_exhausted) return "";
    if (think_closed and (isBareThinkDialect(dialect) or nextThinkOpen(text, 0, dialect) == null)) return "";
    return split orelse "";
}

fn contentOffsetIn(tail: []const u8, content: []const u8) ?usize {
    const base = @intFromPtr(tail.ptr);
    const cptr = @intFromPtr(content.ptr);
    if (cptr >= base and cptr + content.len <= base + tail.len) return cptr - base;
    return std.mem.indexOf(u8, tail, content);
}

pub const ReasoningGate = struct {
    dialect: ?Dialect,
    atomic: AtomicThink,
    enable_thinking: bool,
    prompt_opened_think: bool,
    split_thinking: bool,
    gated: bool,
    has_tools: bool,
    hold_content: bool,
    hold_reopened_thought: bool,
    keep_reasoning_buf: bool,
    keep_raw_buf: bool,
    reasoning_budget: i32,
    lead_mode: LeadMode,

    // Shared stream state
    stop_stream: StopStream,
    stopped: bool = false,
    matched_stop: ?[]const u8 = null,
    tok_buf: std.ArrayList(u8) = .empty,
    /// Active gate text buffer (cleared on non-atomic `.split_think`; holds all content in atomic mode).
    text_buf: std.ArrayList(u8) = .empty,
    /// Unbroken raw text buffer when `keep_raw_buf` is true (Responses).
    raw_buf: std.ArrayList(u8) = .empty,
    token_slab: std.ArrayList(u8) = .empty,
    token_lens: std.ArrayList(usize) = .empty,
    think_closed: bool = false,
    content_started: bool = false,
    think_tokens: i32 = 0,
    budget_exhausted: bool = false,
    reasoning_streamed: usize = 0,
    tool_scan: ToolScan = .{},

    // Atomic-mode state (used iff `atomic.active()`)
    router: AtomicThinkRouter,
    reasoning_started: bool = false,
    reasoning_buf: std.ArrayList(u8) = .empty,
    think_tool_scan: ToolScan = .{},
    trail_ws_buf: std.ArrayList(u8) = .empty,
    lead_ws_buf: std.ArrayList(u8) = .empty,
    content_scratch: std.ArrayList(u8) = .empty,
    /// A tools stream's trailing whitespace, unsent until more text or a call decides it: the finished
    /// reply trims it off ahead of a call, and a model copies what history carries back.
    content_ws: std.ArrayList(u8) = .empty,

    // Text-mode state (used iff `!atomic.active()`)
    in_think_block: bool,
    think_buf: std.ArrayList(u8) = .empty,
    think_close_tag: []const u8 = "</think>",
    skipped_think_open: bool = false,
    saw_think_open: bool = false,
    channel_armed: bool = false,
    seen_plain_token: bool = false,
    muse_skip_header: bool,
    muse_head: std.ArrayList(u8) = .empty,
    think_scan: ThinkScan,
    reasoning_scan: ReasoningScan,

    // Per-step event output buffers (valid until next `step`/`finish`/`deinit`)
    emit_buf: std.ArrayList(u8) = .empty,
    raw_events: std.ArrayList(RawEvent) = .empty,
    events: std.ArrayList(Event) = .empty,

    pub fn init(cfg: ReasoningGateConfig) ReasoningGate {
        return .{
            .dialect = cfg.dialect,
            .atomic = cfg.atomic,
            .enable_thinking = cfg.enable_thinking,
            .prompt_opened_think = cfg.prompt_opened_think,
            .split_thinking = cfg.split_thinking,
            .gated = cfg.gated,
            .has_tools = cfg.has_tools,
            .hold_content = cfg.hold_content,
            .hold_reopened_thought = cfg.hold_reopened_thought,
            .keep_reasoning_buf = cfg.keep_reasoning_buf,
            .keep_raw_buf = cfg.keep_raw_buf,
            .reasoning_budget = cfg.reasoning_budget,
            .lead_mode = cfg.lead_mode,
            .stop_stream = .{ .thinking = cfg.split_thinking, .dialect = cfg.dialect },
            .router = AtomicThinkRouter.init(cfg.atomic, cfg.enable_thinking, cfg.prompt_opened_think),
            .in_think_block = cfg.prompt_opened_think,
            .muse_skip_header = cfg.muse_skip_header,
            .think_scan = .{ .dialect = cfg.dialect },
            .reasoning_scan = .{ .dialect = cfg.dialect },
        };
    }

    pub fn deinit(self: *ReasoningGate, allocator: std.mem.Allocator) void {
        self.stop_stream.deinit(allocator);
        self.tok_buf.deinit(allocator);
        self.text_buf.deinit(allocator);
        self.raw_buf.deinit(allocator);
        self.token_slab.deinit(allocator);
        self.token_lens.deinit(allocator);
        self.reasoning_buf.deinit(allocator);
        self.trail_ws_buf.deinit(allocator);
        self.lead_ws_buf.deinit(allocator);
        self.content_scratch.deinit(allocator);
        self.content_ws.deinit(allocator);
        self.think_buf.deinit(allocator);
        self.muse_head.deinit(allocator);
        self.emit_buf.deinit(allocator);
        self.raw_events.deinit(allocator);
        self.events.deinit(allocator);
    }

    /// True when UTF-8 carry bytes must be discarded before decoding `token_id`.
    pub fn dropsCarryBefore(self: *const ReasoningGate, token_id: u32) bool {
        return self.atomic.active() and self.atomic.isBoundaryId(token_id);
    }

    /// Record a token whose bytes were held completely in UTF-8 carry.
    pub fn noteCarryToken(self: *ReasoningGate) void {
        if (self.atomic.active()) self.router.noteCarryToken();
    }

    pub fn holdingStop(self: *const ReasoningGate) bool {
        return self.stop_stream.holding();
    }

    pub fn stopFlushed(self: *const ReasoningGate) bool {
        return self.stop_stream.flushed;
    }

    pub fn takeHeldStopInto(self: *ReasoningGate, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) ![]const u8 {
        return self.stop_stream.takeHeldInto(allocator, out);
    }

    /// Stop-sequence helper for constrained (`rp_mod.Delivery`) streams that bypass reasoning routing.
    pub fn feedStopOnly(self: *ReasoningGate, allocator: std.mem.Allocator, token_text: []const u8, stop_sequences: []const []const u8) ![]const u8 {
        const dst = if (self.keep_raw_buf) &self.raw_buf else &self.text_buf;
        if (stop_sequences.len == 0) {
            if (self.keep_raw_buf) try dst.appendSlice(allocator, token_text);
            return token_text;
        }
        const fed = try self.stop_stream.feedInto(allocator, dst, token_text, stop_sequences, false, &self.tok_buf);
        if (fed.stop) |m| {
            self.stopped = true;
            self.matched_stop = m;
        }
        return fed.send;
    }

    pub fn thinkTokens(self: *const ReasoningGate) i32 {
        return self.think_tokens;
    }

    pub fn isAtomic(self: *const ReasoningGate) bool {
        return self.atomic.active();
    }

    pub fn atomicInThink(self: *const ReasoningGate) bool {
        return self.router.inThink();
    }

    pub fn atomicClosed(self: *const ReasoningGate) bool {
        return self.router.closed;
    }

    /// Advance by one decoded token (`token_id == null` when flushing a held `StopStream` tail).
    /// Returned events borrow internal buffers until the next `step`/`finish`/`deinit`.
    pub fn step(
        self: *ReasoningGate,
        allocator: std.mem.Allocator,
        token_id: ?u32,
        token_text: []const u8,
        stop_sequences: []const []const u8,
        utf8_carry_len: usize,
    ) ![]const Event {
        self.beginEmit();
        if (self.atomic.active()) {
            try self.stepAtomic(allocator, token_id, token_text, stop_sequences, utf8_carry_len);
        } else {
            try self.stepText(allocator, token_text, stop_sequences, utf8_carry_len);
        }
        return self.materializeEvents(allocator);
    }

    /// Flush any held tail (unclosed thought / leading whitespace / plain `think_buf`) at EOS.
    pub fn finish(self: *ReasoningGate, allocator: std.mem.Allocator) ![]const Event {
        self.beginEmit();
        if (self.atomic.active()) {
            try self.finishAtomic(allocator);
        } else {
            try self.finishText(allocator);
        }
        return self.materializeEvents(allocator);
    }

    /// End-of-stream tool-parsing plan for gated (`has_tools` / Harmony) streams.
    pub fn toolParsePlan(self: *const ReasoningGate, allocator: std.mem.Allocator) !ToolParsePlan {
        if (self.atomic.active()) {
            const text: []const u8 = if (self.router.inThink()) "" else self.text_buf.items;
            return .{ .text = text, .content_only = true, .raw_text = text };
        }
        const is_bare = isBareThinkDialect(self.dialect);
        if (is_bare and self.think_closed) {
            return .{ .text = self.text_buf.items, .content_only = true, .raw_text = self.text_buf.items };
        }
        const norm_owned = if (self.split_thinking)
            try normalizeEmbeddedThinkBlocks(allocator, self.text_buf.items, self.dialect)
        else
            null;
        const gen_text = norm_owned orelse self.text_buf.items;
        const raw_split = splitThinkBlockKeepingMarkup(gen_text, self.split_thinking, self.prompt_opened_think and !self.think_closed, self.dialect);
        return .{
            .text = raw_split.content,
            .content_only = false,
            .raw_text = gen_text,
            .norm_owned = norm_owned,
        };
    }

    /// Remaining unstreamed reasoning to emit before tool calls on a gated stream.
    pub fn endReasoningForTools(self: *const ReasoningGate, plan: ToolParsePlan) []const u8 {
        if (self.atomic.active() or self.budget_exhausted) return "";
        const think_split = splitThinkBlockFor(plan.raw_text, self.split_thinking, self.prompt_opened_think and !self.think_closed, self.dialect);
        return endReasoning(plan.raw_text, think_split.reasoning_content, self.budget_exhausted, self.think_closed, self.dialect);
    }

    /// End-of-stream tail flush for a gated stream when no tool calls were parsed: returns any
    /// remaining reasoning and whether/how buffered content may be emitted.
    pub fn endTail(self: *ReasoningGate, allocator: std.mem.Allocator) !EndTail {
        var tail = try self.slabTail(allocator);
        errdefer tail.deinit(allocator);
        // A call cut short takes the held whitespace with it, as the finished reply's trim does.
        const slab = self.token_slab.items;
        const cut_short = tail.content.len == 0 and trimLeakedToolMarkup(slab).len < slab.len;
        if (self.content_ws.items.len > 0 and !cut_short) {
            try self.content_ws.appendSlice(allocator, tail.content);
            tail.content = self.content_ws.items;
        }
        return tail;
    }

    fn slabTail(self: *const ReasoningGate, allocator: std.mem.Allocator) !EndTail {
        const is_bare = isBareThinkDialect(self.dialect);
        if (self.atomic.active() or (is_bare and self.think_closed)) {
            const can_emit = if (self.atomic.active()) !self.router.inThink() else true;
            if (!can_emit or self.token_slab.items.len == 0) return .{ .raw_slab = self.token_slab.items };
            const vis = if (self.has_tools) trimLeakedToolMarkup(self.token_slab.items) else self.token_slab.items;
            const trim_lead = if (self.atomic.active()) self.router.closed else true;
            const lead = if (trim_lead) streamContentLead(vis, self.content_started) else vis;
            return .{ .content = lead, .raw_slab = self.token_slab.items };
        }
        const norm_owned = if (self.split_thinking)
            try normalizeEmbeddedThinkBlocks(allocator, self.token_slab.items, self.dialect)
        else
            null;
        const flush_text = norm_owned orelse self.token_slab.items;
        const think_split = splitThinkBlockFor(flush_text, self.split_thinking, self.prompt_opened_think and !self.think_closed, self.dialect);
        const rc = endReasoning(flush_text, think_split.reasoning_content, self.budget_exhausted, self.think_closed, self.dialect);
        const tail_content = streamTailContent(flush_text, think_split, self.content_started);
        return .{
            .norm_owned = norm_owned,
            .reasoning = rc,
            .content = tail_content,
            .raw_slab = self.token_slab.items,
        };
    }

    // ── emit buffer helpers ──

    fn beginEmit(self: *ReasoningGate) void {
        self.emit_buf.clearRetainingCapacity();
        self.raw_events.clearRetainingCapacity();
        self.events.clearRetainingCapacity();
    }

    fn appendBytes(self: *ReasoningGate, allocator: std.mem.Allocator, bytes: []const u8) !Span {
        const start = self.emit_buf.items.len;
        try self.emit_buf.appendSlice(allocator, bytes);
        return .{ .start = start, .len = bytes.len };
    }

    fn pushReasoning(self: *ReasoningGate, allocator: std.mem.Allocator, bytes: []const u8, bulk: bool) !void {
        if (bytes.len == 0) return;
        const sp = try self.appendBytes(allocator, bytes);
        try self.raw_events.append(allocator, if (bulk) .{ .reasoning_bulk = sp } else .{ .reasoning = sp });
    }

    fn pushContent(self: *ReasoningGate, allocator: std.mem.Allocator, bytes: []const u8) !void {
        var out = bytes;
        if (self.has_tools) {
            try self.content_ws.appendSlice(allocator, bytes);
            out = std.mem.trimEnd(u8, self.content_ws.items, " \t\r\n");
        }
        if (out.len == 0) return;
        const sp = try self.appendBytes(allocator, out);
        try self.raw_events.append(allocator, .{ .content = sp });
        if (self.has_tools) consumePrefix(&self.content_ws, sp.len);
    }

    fn materializeEvents(self: *ReasoningGate, allocator: std.mem.Allocator) ![]const Event {
        try self.events.ensureTotalCapacity(allocator, self.raw_events.items.len);
        const base = self.emit_buf.items;
        for (self.raw_events.items) |re| {
            self.events.appendAssumeCapacity(switch (re) {
                .reasoning => |sp| .{ .reasoning = base[sp.start .. sp.start + sp.len] },
                .reasoning_bulk => |sp| .{ .reasoning_bulk = base[sp.start .. sp.start + sp.len] },
                .thought_closed => .thought_closed,
                .budget_exhausted => .budget_exhausted,
                .content => |sp| .{ .content = base[sp.start .. sp.start + sp.len] },
                .lps_sent => |s| .{ .lps_sent = s },
                .lps_drop_pending => .lps_drop_pending,
                .lps_skip_to_content => |sk| .{ .lps_skip_to_content = sk },
            });
        }
        return self.events.items;
    }

    fn applyLead(self: *const ReasoningGate, chunk: []const u8, allow_lead_trim: bool) []const u8 {
        if (self.content_started or !allow_lead_trim) return chunk;
        return switch (self.lead_mode) {
            .whole_token => streamContentLead(chunk, false),
            .trim_after_close => if (self.think_closed) std.mem.trimStart(u8, chunk, "\n ") else chunk,
        };
    }

    // ── atomic mode (boundary decided strictly by token ID) ──

    fn stepAtomic(
        self: *ReasoningGate,
        allocator: std.mem.Allocator,
        token_id: ?u32,
        token_text: []const u8,
        stop_sequences: []const []const u8,
        utf8_carry_len: usize,
    ) !void {
        const was_in_think = self.router.inThink();
        const route: AtomicRoute = if (token_id) |tid| self.router.step(tid, token_text) else .content;
        if (was_in_think and !self.router.inThink()) {
            self.think_closed = true;
            self.trail_ws_buf.clearRetainingCapacity();
            if ((self.has_tools or self.keep_reasoning_buf) and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
                const base = std.mem.trimEnd(u8, self.reasoning_buf.items, "\n ");
                const trimmed = if (self.has_tools) trimLeakedToolMarkup(base) else base;
                if (unstreamedReasoning(trimmed, self.reasoning_streamed)) |fresh| {
                    try self.pushReasoning(allocator, fresh, false);
                    self.reasoning_streamed = trimmed.len;
                }
            }
            self.think_tool_scan.reset();
            try self.raw_events.append(allocator, .thought_closed);
        }
        switch (route) {
            .hold_ws => {
                try self.lead_ws_buf.appendSlice(allocator, token_text);
            },
            .skip => {
                if (!was_in_think and self.router.inThink() and self.lead_ws_buf.items.len > 0) {
                    try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = self.lead_ws_buf.items.len, .carry = 0 } });
                    self.lead_ws_buf.clearRetainingCapacity();
                }
                try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = token_text.len, .carry = utf8_carry_len } });
                if (self.token_slab.items.len == 0 and self.lead_ws_buf.items.len == 0) {
                    try self.raw_events.append(allocator, .lps_drop_pending);
                }
            },
            .reasoning => {
                if (!self.budget_exhausted and self.reasoning_budget >= 0 and self.think_tokens >= self.reasoning_budget) {
                    self.budget_exhausted = true;
                    try self.raw_events.append(allocator, .budget_exhausted);
                }
                self.think_tokens += 1;
                if (!self.budget_exhausted) {
                    const r_chunk = if (!self.reasoning_started) std.mem.trimStart(u8, token_text, "\n ") else token_text;
                    if (r_chunk.len > 0) {
                        self.reasoning_started = true;
                        if (self.has_tools or self.keep_reasoning_buf) {
                            try self.reasoning_buf.appendSlice(allocator, r_chunk);
                            if (!self.has_tools or !self.think_tool_scan.holds(self.reasoning_buf.items)) {
                                // Hold trailing `\n`/` ` until a later non-ws reasoning byte arrives
                                // so streamed deltas match the trimmed final summary byte-for-byte.
                                const vis = std.mem.trimEnd(u8, self.reasoning_buf.items, "\n ");
                                if (unstreamedReasoning(vis, self.reasoning_streamed)) |fresh| {
                                    try self.pushReasoning(allocator, fresh, false);
                                    self.reasoning_streamed = vis.len;
                                }
                            }
                        } else {
                            const vis = std.mem.trimEnd(u8, r_chunk, "\n ");
                            const tail = r_chunk[vis.len..];
                            if (vis.len == 0) {
                                try self.trail_ws_buf.appendSlice(allocator, tail);
                            } else if (self.trail_ws_buf.items.len > 0) {
                                const start = self.emit_buf.items.len;
                                try self.emit_buf.appendSlice(allocator, self.trail_ws_buf.items);
                                try self.emit_buf.appendSlice(allocator, vis);
                                const len = self.emit_buf.items.len - start;
                                self.trail_ws_buf.clearRetainingCapacity();
                                if (tail.len > 0) try self.trail_ws_buf.appendSlice(allocator, tail);
                                try self.raw_events.append(allocator, .{ .reasoning = .{ .start = start, .len = len } });
                            } else {
                                if (tail.len > 0) try self.trail_ws_buf.appendSlice(allocator, tail);
                                try self.pushReasoning(allocator, vis, false);
                            }
                        }
                    }
                }
                try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = token_text.len, .carry = utf8_carry_len } });
                if (self.token_slab.items.len == 0 and self.lead_ws_buf.items.len == 0) {
                    try self.raw_events.append(allocator, .lps_drop_pending);
                }
            },
            .content => {
                var content_tok: []const u8 = token_text;
                if (self.lead_ws_buf.items.len > 0) {
                    self.content_scratch.clearRetainingCapacity();
                    try self.content_scratch.appendSlice(allocator, self.lead_ws_buf.items);
                    try self.content_scratch.appendSlice(allocator, token_text);
                    self.lead_ws_buf.clearRetainingCapacity();
                    content_tok = self.content_scratch.items;
                }
                if (stop_sequences.len > 0) {
                    const fed = try self.stop_stream.feedInto(allocator, &self.text_buf, content_tok, stop_sequences, null, &self.tok_buf);
                    content_tok = fed.send;
                    if (fed.stop) |m| {
                        self.stopped = true;
                        self.matched_stop = m;
                    }
                    if (content_tok.len == 0) return;
                } else if (self.gated or self.keep_raw_buf) {
                    try self.text_buf.appendSlice(allocator, content_tok);
                }
                try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = content_tok.len, .carry = utf8_carry_len } });
                if (self.hold_content) return;

                if (self.gated) {
                    try self.token_slab.appendSlice(allocator, content_tok);
                    try self.token_lens.append(allocator, content_tok.len);
                    if (!self.tool_scan.holds(self.text_buf.items)) {
                        var off: usize = 0;
                        for (self.token_lens.items) |tlen| {
                            const tt = self.token_slab.items[off .. off + tlen];
                            off += tlen;
                            const vis = self.applyLead(tt, self.router.closed);
                            if (vis.len == 0) {
                                try self.raw_events.append(allocator, .lps_drop_pending);
                                continue;
                            }
                            self.content_started = true;
                            try self.pushContent(allocator, vis);
                        }
                        self.token_slab.clearRetainingCapacity();
                        self.token_lens.clearRetainingCapacity();
                    }
                } else {
                    const vis = self.applyLead(content_tok, self.router.closed);
                    if (vis.len == 0) {
                        try self.raw_events.append(allocator, .lps_drop_pending);
                    } else {
                        self.content_started = true;
                        try self.pushContent(allocator, vis);
                    }
                }
            },
        }
    }

    fn finishAtomic(self: *ReasoningGate, allocator: std.mem.Allocator) !void {
        self.trail_ws_buf.clearRetainingCapacity();
        if (self.router.inThink() and (self.has_tools or self.keep_reasoning_buf) and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
            const base = std.mem.trimEnd(u8, self.reasoning_buf.items, "\n ");
            const trimmed = if (self.has_tools) trimLeakedToolMarkup(base) else base;
            if (unstreamedReasoning(trimmed, self.reasoning_streamed)) |fresh| {
                try self.pushReasoning(allocator, fresh, false);
                self.reasoning_streamed = trimmed.len;
            }
        }
        try self.raw_events.append(allocator, .thought_closed);
        if (self.lead_ws_buf.items.len > 0) {
            const ws = self.lead_ws_buf.items;
            if (self.gated or self.keep_raw_buf) try self.text_buf.appendSlice(allocator, ws);
            try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = ws.len, .carry = 0 } });
            if (!self.hold_content) {
                self.content_started = true;
                try self.pushContent(allocator, ws);
            }
            self.lead_ws_buf.clearRetainingCapacity();
        }
    }

    // ── text mode (boundary decided by dialect-scoped text scanners) ──

    /// The tool hold, off for a tag an open thought only names: that is prose, and holding on it
    /// froze the thought and the answer after it.
    fn toolHeld(self: *ReasoningGate, buf: []const u8) bool {
        if (!self.tool_scan.holds(buf)) return false;
        const head = std.mem.trimStart(u8, buf, " \n");
        const thinking = !self.think_closed and (self.prompt_opened_think or
            thinkOpenTagLenAt(head) != null or std.mem.startsWith(u8, head, "<|channel>thought"));
        return !thinking or !self.tool_scan.namesOnly(buf);
    }

    fn stepText(
        self: *ReasoningGate,
        allocator: std.mem.Allocator,
        raw_token_text: []const u8,
        stop_sequences: []const []const u8,
        utf8_carry_len: usize,
    ) !void {
        var token_text = raw_token_text;
        if (self.keep_raw_buf) {
            if (stop_sequences.len > 0) {
                const fed = try self.stop_stream.feedInto(allocator, &self.raw_buf, token_text, stop_sequences, self.prompt_opened_think, &self.tok_buf);
                token_text = fed.send;
                if (fed.stop) |m| {
                    self.stopped = true;
                    self.matched_stop = m;
                }
                if (token_text.len == 0) return;
            } else {
                try self.raw_buf.appendSlice(allocator, token_text);
            }
            if (self.gated and !self.hold_content) try self.text_buf.appendSlice(allocator, token_text);
        } else {
            if (stop_sequences.len > 0) {
                const fed = try self.stop_stream.feedInto(allocator, &self.text_buf, token_text, stop_sequences, self.prompt_opened_think and !self.think_closed, &self.tok_buf);
                token_text = fed.send;
                if (fed.stop) |m| {
                    self.stopped = true;
                    self.matched_stop = m;
                }
                if (token_text.len == 0) return;
            } else if (self.gated) {
                try self.text_buf.appendSlice(allocator, token_text);
            }
        }
        try self.raw_events.append(allocator, .{ .lps_sent = .{ .bytes = token_text.len, .carry = utf8_carry_len } });

        if (self.gated) {
            try self.stepTextGated(allocator, token_text);
        } else if (self.in_think_block) {
            try self.stepTextPlainThink(allocator, token_text);
        } else {
            try self.stepTextPlainContent(allocator, token_text);
        }
    }

    fn stepTextGated(self: *ReasoningGate, allocator: std.mem.Allocator, token_text: []const u8) !void {
        if (self.hold_content) {
            // Responses tool-active mode: stream leading reasoning incrementally while holding all content.
            if (!self.think_closed and !self.toolHeld(self.raw_buf.items)) {
                const verdict = streamThinkGateScan(self.raw_buf.items, self.enable_thinking, false, self.prompt_opened_think, &self.think_scan);
                const still_open = verdict == .hold_thinking;
                if (!still_open) self.think_closed = true;
                if (verdict != .flush_text) if (self.reasoning_scan.reasoning(self.raw_buf.items, self.prompt_opened_think)) |rc| {
                    const ready = if (still_open) streamableReasoning(rc) else rc;
                    while (nextUnstreamedCleanReasoning(ready, &self.reasoning_streamed, self.dialect)) |fresh| {
                        try self.pushReasoning(allocator, fresh, false);
                    }
                };
            }
            return;
        }

        try self.token_slab.appendSlice(allocator, token_text);
        try self.token_lens.append(allocator, token_text.len);

        const buf = self.text_buf.items;
        if (self.toolHeld(buf)) {
            // A call sketched inside Muse's opening private thought cannot be the real call.
            // Split that thought at its own boundary so its ATEM marker stops holding later updates.
            if (self.dialect != .muse or self.think_closed or self.content_started or
                !@import("muse.zig").closesPrivatePlan(buf)) return;
        }

        const is_bare = isBareThinkDialect(self.dialect);
        switch (streamThinkGateScan(buf, self.enable_thinking, self.think_closed, self.prompt_opened_think, &self.think_scan)) {
            .hold_thinking => {
                if (!self.budget_exhausted and (!self.hold_reopened_thought or (!self.think_closed and !self.content_started))) {
                    if (self.reasoning_scan.reasoning(self.token_slab.items, self.prompt_opened_think and !self.think_closed)) |split_rc| {
                        const rc = streamableReasoning(split_rc);
                        while (nextUnstreamedCleanReasoning(rc, &self.reasoning_streamed, self.dialect)) |fresh| {
                            try self.pushReasoning(allocator, fresh, false);
                            self.think_tokens += 1;
                            if (self.reasoning_budget >= 0 and self.think_tokens >= self.reasoning_budget) {
                                self.budget_exhausted = true;
                                try self.raw_events.append(allocator, .budget_exhausted);
                                break;
                            }
                        }
                    }
                }
            },
            .split_think => {
                const held = self.token_slab.items;
                const split_norm = if (self.split_thinking and !(self.think_closed and is_bare))
                    try normalizeEmbeddedThinkBlocks(allocator, held, self.dialect)
                else
                    null;
                defer if (split_norm) |n| allocator.free(n);
                const split = splitThinkBlockFor(split_norm orelse held, self.split_thinking, self.prompt_opened_think and !self.think_closed, self.dialect);
                if (split.content.len > 0) {
                    if (contentOffsetIn(held, split.content)) |off| {
                        try self.raw_events.append(allocator, .{ .lps_skip_to_content = .{ .tail_len = held.len, .off_in_tail = off } });
                    }
                } else {
                    try self.raw_events.append(allocator, .lps_drop_pending);
                }
                if (!self.budget_exhausted) {
                    if (split.reasoning_content) |rc| {
                        while (nextUnstreamedCleanReasoning(rc, &self.reasoning_streamed, self.dialect)) |fresh| {
                            try self.pushReasoning(allocator, fresh, true);
                        }
                    }
                }
                try self.raw_events.append(allocator, .thought_closed);
                self.reasoning_streamed = 0;
                if (split.content.len > 0) {
                    self.content_started = true;
                    try self.pushContent(allocator, split.content);
                }
                self.token_slab.clearRetainingCapacity();
                self.token_lens.clearRetainingCapacity();
                self.text_buf.clearRetainingCapacity();
                self.think_scan.reset();
                self.tool_scan.reset();
                self.reasoning_scan.reset();
                self.think_closed = true;
            },
            .flush_text => {
                var off: usize = 0;
                for (self.token_lens.items) |tlen| {
                    const tt = self.token_slab.items[off .. off + tlen];
                    off += tlen;
                    if ((self.enable_thinking or self.prompt_opened_think or !is_bare) and !(is_bare and self.think_closed) and isChannelMarkerToken(tt, self.dialect)) {
                        continue;
                    }
                    const vis = self.applyLead(tt, true);
                    if (vis.len == 0) {
                        try self.raw_events.append(allocator, .lps_drop_pending);
                        continue;
                    }
                    self.content_started = true;
                    try self.pushContent(allocator, vis);
                }
                self.token_slab.clearRetainingCapacity();
                self.token_lens.clearRetainingCapacity();
            },
        }
    }

    fn stepTextPlainThink(self: *ReasoningGate, allocator: std.mem.Allocator, token_text: []const u8) !void {
        try self.think_buf.appendSlice(allocator, token_text);
        self.think_tokens += 1;

        while (self.in_think_block) {
            if (!self.skipped_think_open) {
                if (stripLeadingThinkOpenerStep(&self.think_buf, &self.think_close_tag, &self.saw_think_open, self.dialect) == .stripped) {
                    self.skipped_think_open = true;
                }
            }

            if (!self.budget_exhausted and self.reasoning_budget >= 0 and self.think_tokens >= self.reasoning_budget and self.skipped_think_open) {
                self.budget_exhausted = true;
                try self.raw_events.append(allocator, .budget_exhausted);
            }

            if (findPlainThinkClose(self.think_buf.items, self.think_close_tag, self.dialect)) |m| {
                if (m.pos > 0 and !self.budget_exhausted) {
                    var cur: usize = 0;
                    while (nextCleanReasoningChunk(self.think_buf.items[0..m.pos], &cur, self.dialect)) |chunk| {
                        try self.pushReasoning(allocator, chunk, false);
                    }
                }
                try self.raw_events.append(allocator, .thought_closed);
                const after = m.pos + m.len;
                const trimmed_after = std.mem.trimStart(u8, self.think_buf.items[after..], "\n ");
                switch (classifyCloseChannelAfter(trimmed_after, self.dialect)) {
                    .reopen_thought => |tail| {
                        const off = @intFromPtr(tail.ptr) - @intFromPtr(self.think_buf.items.ptr);
                        try self.raw_events.append(allocator, .lps_drop_pending);
                        consumePrefix(&self.think_buf, off);
                        self.skipped_think_open = false;
                        self.saw_think_open = true;
                        self.think_close_tag = "<channel|>";
                        continue;
                    },
                    .arm_channel => {
                        try self.raw_events.append(allocator, .lps_drop_pending);
                        self.think_buf.clearRetainingCapacity();
                        self.in_think_block = false;
                        self.skipped_think_open = false;
                        self.channel_armed = true;
                        self.think_close_tag = if (m.is_channel) "<channel|>" else "</think>";
                        break;
                    },
                    .content => |c| {
                        var content_after = stripPostCloseMarkers(c, self.dialect);
                        if (self.dialect == null or self.dialect == .muse) {
                            if (museContentHeaderSkip(content_after)) |hl| {
                                content_after = content_after[hl..];
                            } else if (std.mem.startsWith(u8, content_after, "<|start|>")) {
                                self.muse_skip_header = true;
                                content_after = "";
                            }
                        }
                        if (std.mem.indexOf(u8, content_after, "<|eot|>")) |et| content_after = content_after[0..et];
                        if (std.mem.indexOf(u8, content_after, CTRL_TURN_END)) |ce| content_after = content_after[0..ce];
                        content_after = std.mem.trimStart(u8, content_after, "\n ");
                        if (content_after.len > 0) {
                            if (contentOffsetIn(self.think_buf.items, content_after)) |off| {
                                try self.raw_events.append(allocator, .{ .lps_skip_to_content = .{ .tail_len = self.think_buf.items.len, .off_in_tail = off } });
                            }
                            const vis = self.applyLead(content_after, true);
                            if (vis.len > 0) {
                                self.content_started = true;
                                try self.pushContent(allocator, vis);
                            }
                        } else {
                            try self.raw_events.append(allocator, .lps_drop_pending);
                        }
                        self.think_buf.clearRetainingCapacity();
                        self.in_think_block = false;
                        self.skipped_think_open = false;
                        self.think_closed = true;
                        self.think_close_tag = if (m.is_channel) "<channel|>" else "</think>";
                        break;
                    },
                }
            } else if (self.skipped_think_open) {
                const safe_len = thinkFlushSafeLen(self.think_buf.items, self.dialect);
                if (safe_len > 0) {
                    if (!self.budget_exhausted) {
                        var cur: usize = 0;
                        while (nextCleanReasoningChunk(self.think_buf.items[0..safe_len], &cur, self.dialect)) |chunk| {
                            try self.pushReasoning(allocator, chunk, false);
                        }
                    }
                    consumePrefix(&self.think_buf, safe_len);
                }
                break;
            } else {
                break;
            }
        }
    }

    fn stepTextPlainContent(self: *ReasoningGate, allocator: std.mem.Allocator, token_text: []const u8) !void {
        const was_skipping = self.muse_skip_header;
        self.muse_skip_header = museHeaderSkipNext(self.muse_skip_header, token_text);
        if (was_skipping or self.muse_skip_header) {
            if (self.muse_skip_header) try self.muse_head.appendSlice(allocator, token_text);
            if (was_skipping and !self.muse_skip_header and !self.content_started and museHeaderOpensReasoning(self.muse_head.items)) {
                self.in_think_block = true;
                self.saw_think_open = true;
                self.skipped_think_open = true;
                self.think_close_tag = "<|eom|>";
            }
            if (!self.muse_skip_header) self.muse_head.clearRetainingCapacity();
            return;
        }
        const first_plain = !self.seen_plain_token;
        self.seen_plain_token = true;
        const is_bare = isBareThinkDialect(self.dialect);
        const can_open_think = if (is_bare)
            (!self.content_started and !self.think_closed and (first_plain or self.split_thinking))
        else
            (self.dialect == .gemma or self.dialect == null or !self.content_started);
        if (can_open_think) if (modelThinkOpener(self.channel_armed, token_text, self.dialect)) |opener| {
            self.channel_armed = false;
            self.in_think_block = true;
            self.skipped_think_open = false;
            self.saw_think_open = true;
            try self.think_buf.appendSlice(allocator, opener);
            return;
        };
        const can_skip_marker = if (is_bare) (self.split_thinking and !self.think_closed) else true;
        if (can_skip_marker and isChannelMarkerToken(token_text, self.dialect)) {
            self.channel_armed = (self.dialect == null or self.dialect == .gemma) and std.mem.eql(u8, token_text, "<|channel>");
            return;
        }
        self.channel_armed = false;
        const vis = self.applyLead(token_text, true);
        if (vis.len == 0) {
            try self.raw_events.append(allocator, .lps_drop_pending);
        } else {
            self.content_started = true;
            try self.pushContent(allocator, vis);
        }
    }

    fn finishText(self: *ReasoningGate, allocator: std.mem.Allocator) !void {
        if (self.gated) return;
        if (self.think_buf.items.len > 0) {
            if (streamTailIsReasoning(self.in_think_block, self.prompt_opened_think, self.saw_think_open)) {
                if (!self.budget_exhausted) {
                    const tail_rc = if (!self.skipped_think_open) stripLeadingThinkOpenerForEos(self.think_buf.items, self.dialect) else self.think_buf.items;
                    var cur: usize = 0;
                    while (nextCleanReasoningChunk(tail_rc, &cur, self.dialect)) |chunk| {
                        try self.pushReasoning(allocator, chunk, false);
                    }
                }
            } else if (!self.hold_content) {
                const vis_tail = self.applyLead(self.think_buf.items, true);
                if (vis_tail.len > 0) {
                    self.content_started = true;
                    try self.pushContent(allocator, vis_tail);
                }
            }
            self.think_buf.clearRetainingCapacity();
        }
        try self.raw_events.append(allocator, .thought_closed);
    }
};

// ── tests ──

const OPENER: u32 = 248068;
const CLOSER: u32 = 248069;
const TURN_END: u32 = 248099;

test "AtomicThinkRouter: BPE </think> stays in reasoning and post-close closers stay payload" {
    var r = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, true, true);
    try testing.expectEqual(AtomicRoute.reasoning, r.step(10, "The tag `"));
    try testing.expectEqual(AtomicRoute.reasoning, r.step(11, "</think>"));
    try testing.expectEqual(AtomicRoute.reasoning, r.step(12, "` closes thinking."));
    try testing.expect(r.inThink());
    try testing.expectEqual(AtomicRoute.skip, r.step(CLOSER, "</think>"));
    try testing.expect(!r.inThink());
    try testing.expect(r.closed);
    try testing.expectEqual(AtomicRoute.content, r.step(13, "Use `"));
    try testing.expectEqual(AtomicRoute.content, r.step(CLOSER, "</think>"));
    try testing.expectEqual(AtomicRoute.content, r.step(14, "` to end."));
}

test "AtomicThinkRouter: thinking=false only opens when token 0 is opener_atomic, even after UTF-8 carry" {
    var r1 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.content, r1.step(20, "<think>"));
    try testing.expectEqual(AtomicRoute.content, r1.step(21, " literal prose </think>"));
    try testing.expect(!r1.inThink());

    var r2 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.content, r2.step(20, "Page 2: "));
    try testing.expectEqual(AtomicRoute.content, r2.step(OPENER, "<think>"));
    try testing.expect(!r2.inThink());

    var r3 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.skip, r3.step(OPENER, "<think>"));
    try testing.expect(r3.inThink());
    try testing.expectEqual(AtomicRoute.reasoning, r3.step(30, "thought"));
    try testing.expectEqual(AtomicRoute.skip, r3.step(CLOSER, "</think>"));
    try testing.expectEqual(AtomicRoute.content, r3.step(31, "answer"));

    var r4 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    r4.noteCarryToken();
    try testing.expectEqual(AtomicRoute.content, r4.step(OPENER, "<think>"));
    try testing.expect(!r4.inThink());
}

fn collectGateText(
    a: std.mem.Allocator,
    gate: *ReasoningGate,
    tokens: []const struct { u32, []const u8 },
    stops: []const []const u8,
) !struct { reasoning: []u8, content: []u8, closed: bool, budget_hit: bool } {
    var r: std.ArrayList(u8) = .empty;
    errdefer r.deinit(a);
    var c: std.ArrayList(u8) = .empty;
    errdefer c.deinit(a);
    var closed = false;
    var budget_hit = false;
    for (tokens) |tok| {
        if (gate.stopped) break;
        for (try gate.step(a, tok[0], tok[1], stops, 0)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |s| try r.appendSlice(a, s),
            .content => |s| try c.appendSlice(a, s),
            .thought_closed => closed = true,
            .budget_exhausted => budget_hit = true,
            .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
        };
    }
    if (!gate.stopped and gate.holdingStop()) {
        var held: std.ArrayList(u8) = .empty;
        defer held.deinit(a);
        const tail = try gate.takeHeldStopInto(a, &held);
        for (try gate.step(a, null, tail, stops, 0)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |s| try r.appendSlice(a, s),
            .content => |s| try c.appendSlice(a, s),
            .thought_closed => closed = true,
            .budget_exhausted => budget_hit = true,
            .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
        };
    }
    for (try gate.finish(a)) |ev| switch (ev) {
        .reasoning, .reasoning_bulk => |s| try r.appendSlice(a, s),
        .content => |s| try c.appendSlice(a, s),
        .thought_closed => closed = true,
        .budget_exhausted => budget_hit = true,
        .lps_sent, .lps_drop_pending, .lps_skip_to_content => {},
    };
    return .{
        .reasoning = try r.toOwnedSlice(a),
        .content = try c.toOwnedSlice(a),
        .closed = closed,
        .budget_hit = budget_hit,
    };
}

test "ReasoningGate: Muse commentary streams before a tool without exposing the call" {
    const a = testing.allocator;
    // The actual call can follow a copy sketched in the private planning segment.
    const sketch = "<atem:function_calls><atem:invoke name=\"draft\"></atem:invoke></atem:function_calls>";
    for ([_][]const u8{ "Private plan.", "Private plan.\n" ++ sketch }) |thought| {
        var g = ReasoningGate.init(.{ .dialect = .muse, .enable_thinking = true, .split_thinking = true, .gated = true, .has_tools = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, " to=self" },
            .{ 2, "<|message|>" },
            .{ 3, thought },
            .{ 4, "<|eom|>" },
            .{ 5, "<|start|>" },
            .{ 6, "assistant to=comm" },
            .{ 7, "entary" },
            .{ 8, "<|message|>" },
            .{ 9, "Checking" },
            .{ 10, " the forecast." },
            .{ 11, "<|eom|>" },
            .{ 12, "<|start|>" },
            .{ 13, "assistant to=forecast" },
            .{ 14, "<|message|>" },
            .{ 15, "<atem:function_calls><atem:invoke name=\"forecast\">" },
            .{ 16, "<atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls>" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Private plan.", out.reasoning);
        try testing.expectEqualStrings("Checking the forecast.", out.content);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        const calls = (try @import("../tools/pipeline.zig").parseToolCallsFromPlan(a, plan, .muse, false, null, true)) orelse return error.ExpectedCall;
        defer {
            for (calls) |call| {
                a.free(call.name);
                a.free(call.arguments);
            }
            a.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("forecast", calls[0].name);
        try testing.expectEqualStrings("{\"city\":\"Paris\"}", calls[0].arguments);
    }
}

test "ReasoningGate: Muse commentary leaves a later user answer visible" {
    const a = testing.allocator;
    const update = " to=commentary<|message|>Checking.<|eom|>";
    const answer = "<|start|>assistant to=user<|message|>Finished.";
    try testing.expectEqualStrings("Finished.", splitThinkBlockFor(update ++ answer, true, false, .muse).content);
    var g = ReasoningGate.init(.{ .dialect = .muse, .enable_thinking = true, .split_thinking = true, .gated = true, .has_tools = true });
    defer g.deinit(a);
    const out = try collectGateText(a, &g, &.{
        .{ 1, " to=commentary" },
        .{ 2, "<|message|>" },
        .{ 3, "Checking." },
        .{ 4, "<|eom|>" },
        .{ 5, "<|start|>" },
        .{ 6, "assistant to=user" },
        .{ 7, "<|message|>" },
        .{ 8, "Finished." },
    }, &.{});
    defer a.free(out.reasoning);
    defer a.free(out.content);
    try testing.expectEqualStrings("", out.reasoning);
    try testing.expectEqualStrings("Checking.Finished.", out.content);
}

test "ReasoningGate atomic: lead_ws, tool-markup trim, budget=0, trailing newline, stops, and post-close closer" {
    const a = testing.allocator;
    const ids = AtomicThink{ .opener = OPENER, .closer = CLOSER, .turn_end = TURN_END };

    // 1. Lead ws held then discarded when opener arrives; tool markup in reasoning held & trimmed on close.
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = ids,
            .enable_thinking = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 5, "\n" },
            .{ OPENER, "<think>" },
            .{ 10, "\nPlan " },
            .{ 11, "<" },
            .{ 12, "/think> ok" },
            .{ 13, "<tool_call>bad</tool_call>" },
            .{ CLOSER, "</think>" },
            .{ 14, "Answer" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Plan </think> ok", out.reasoning);
        try testing.expectEqualStrings("Answer", out.content);
        try testing.expect(out.closed);
    }

    // 2. Leading whitespace prepended to content when no opener arrives.
    {
        var g = ReasoningGate.init(.{ .dialect = .bare_think, .atomic = ids, .enable_thinking = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{ .{ 5, "  " }, .{ 10, "hi" } }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expectEqualStrings("  hi", out.content);
    }

    // 3. Budget 0 emits zero reasoning tokens and signals exhaustion.
    {
        var g = ReasoningGate.init(.{ .dialect = .bare_think, .atomic = ids, .enable_thinking = true, .prompt_opened_think = true, .reasoning_budget = 0 });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{ .{ 10, "hidden" }, .{ CLOSER, "</think>" }, .{ 11, "ok" } }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expect(out.budget_hit);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expectEqualStrings("ok", out.content);
    }

    // 4. Trailing newline before closer withheld across buffered & unbuffered modes so deltas == summary.
    for ([_]bool{ false, true }) |keep_buf| {
        for ([_]bool{ false, true }) |has_tools| {
            var g = ReasoningGate.init(.{
                .dialect = .bare_think,
                .atomic = ids,
                .enable_thinking = true,
                .prompt_opened_think = true,
                .gated = has_tools,
                .has_tools = has_tools,
                .keep_reasoning_buf = keep_buf,
            });
            defer g.deinit(a);
            const out = try collectGateText(a, &g, &.{
                .{ 10, "plan" },
                .{ 11, "\n" },
                .{ 12, "step 2" },
                .{ 11, "\n" },
                .{ CLOSER, "</think>" },
            }, &.{});
            defer a.free(out.reasoning);
            defer a.free(out.content);
            try testing.expectEqualStrings("plan\nstep 2", out.reasoning);
            if (keep_buf) {
                try testing.expectEqualStrings(out.reasoning, std.mem.trim(u8, g.reasoning_buf.items, "\n "));
            }
        }
    }

    // 5. Post-close atomic closer inside a tool argument survives verbatim in `toolParsePlan`.
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = ids,
            .enable_thinking = true,
            .prompt_opened_think = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 10, "plan" },
            .{ CLOSER, "</think>" },
            .{ 11, "<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"" },
            .{ CLOSER, "</think>" },
            .{ 12, "\"}}</tool_call>" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("plan", out.reasoning);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try testing.expect(plan.content_only);
        try testing.expectEqualStrings("<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"</think>\"}}</tool_call>", plan.text);
    }

    // 6. Stop sequence inside reasoning (even past BPE </think>) is ignored; stop in content cuts cleanly.
    {
        var g = ReasoningGate.init(.{ .dialect = .bare_think, .atomic = ids, .enable_thinking = true, .prompt_opened_think = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 10, "r" },
            .{ 11, "</think>" },
            .{ 12, "ST" },
            .{ CLOSER, "</think>" },
            .{ 13, "hi" },
            .{ CLOSER, "</think>" },
            .{ 14, "!STx" },
        }, &.{"ST"});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("r</think>ST", out.reasoning);
        try testing.expectEqualStrings("hi</think>!", out.content);
        try testing.expectEqualStrings("ST", g.matched_stop.?);
    }
}

// A tools stream delivers the finished reply's bytes: whitespace ahead of a call never leaves.
test "ReasoningGate: a tools stream holds trailing whitespace until more text or a call decides it" {
    const a = testing.allocator;
    const Case = struct { tokens: []const []const u8, called: bool, want: []const u8 };
    const cases = [_]Case{
        .{ .tokens = &.{ "Next.", "\n\n", "<｜DSML｜ calls>" }, .called = true, .want = "Next." },
        .{ .tokens = &.{ "Next.\n\n", "<｜DSML｜ calls>" }, .called = true, .want = "Next." },
        .{ .tokens = &.{ "a", "\n\n", "b", " \n" }, .called = false, .want = "a\n\nb \n" },
        // A call cut short parses as nothing and takes its whitespace with it.
        .{ .tokens = &.{ "Next.", "\n\n", "<｜DSML｜ calls>" }, .called = false, .want = "Next." },
    };
    for (cases) |case| for ([_]bool{ true, false }) |atomic| {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = if (atomic) .{ .opener = OPENER, .closer = CLOSER } else .{},
            .prompt_opened_think = atomic,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        var sent: std.ArrayList(u8) = .empty;
        defer sent.deinit(a);
        if (atomic) _ = try g.step(a, CLOSER, "</think>", &.{}, 0);
        for (case.tokens) |t| for (try g.step(a, 1, t, &.{}, 0)) |ev| switch (ev) {
            .content => |c| try sent.appendSlice(a, c),
            else => {},
        };
        for (try g.finish(a)) |ev| switch (ev) {
            .content => |c| try sent.appendSlice(a, c),
            else => {},
        };
        if (!case.called) {
            const tail = try g.endTail(a);
            defer tail.deinit(a);
            try sent.appendSlice(a, tail.content);
        }
        try testing.expectEqualStrings(case.want, sent.items);
    };
}

// A tag the model only names reaches both channels whole, though the gate holds everything after it.
test "ReasoningGate: a tools stream delivers a reply that names a tool tag" {
    const a = testing.allocator;
    for ([_]bool{ true, false }) |atomic| {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = if (atomic) .{ .opener = OPENER, .closer = CLOSER } else .{},
            .enable_thinking = true,
            .prompt_opened_think = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "Name the " },
            .{ 2, "<tool_call>" },
            .{ 1, " tag." },
            .{ CLOSER, "</think>" },
            .{ 1, "The raw" },
            .{ 1, " " },
            .{ 2, "<tool_call>" },
            .{ 1, " tag stays." },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        const tail = try g.endTail(a);
        defer tail.deinit(a);
        const content = try std.mem.concat(a, u8, &.{ out.content, tail.content });
        defer a.free(content);
        var reasoning: std.ArrayList(u8) = .empty;
        defer reasoning.deinit(a);
        try reasoning.appendSlice(a, out.reasoning);
        while (nextUnstreamedCleanReasoning(tail.reasoning, &g.reasoning_streamed, g.dialect)) |r| try reasoning.appendSlice(a, r);
        try testing.expectEqualStrings("Name the <tool_call> tag.", reasoning.items);
        try testing.expectEqualStrings("The raw <tool_call> tag stays.", content);
    }
}

test "ReasoningGate text mode: Gemma mid-turn re-open, bare_think foreign immunity, and endTail" {
    const a = testing.allocator;

    // Gemma plain stream: `<|channel>thought` re-opens after `<channel|>` and strips interior markers.
    {
        var g = ReasoningGate.init(.{ .dialect = .gemma, .enable_thinking = true, .split_thinking = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "<|channel>" },
            .{ 2, "thought" },
            .{ 3, "\nFirst.<channel|>\n<|channel>thought\nSecond.<channel|>Answer." },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("First.Second.", out.reasoning);
        try testing.expectEqualStrings("Answer.", out.content);
    }

    // Gated `.bare_think` after close ignores foreign `<|channel>thought` in `endTail` and `toolParsePlan`.
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .enable_thinking = true,
            .prompt_opened_think = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "Plan</think>" },
            .{ 2, "<|channel>thought\nR<channel|>Rest" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Plan", out.reasoning);
        try testing.expectEqualStrings("<|channel>thought\nR<channel|>Rest", out.content);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try testing.expect(plan.content_only);
    }

    // Unclosed thought on atomic gated stream declines tool parsing and content emission.
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = .{ .opener = OPENER, .closer = CLOSER },
            .enable_thinking = true,
            .prompt_opened_think = true,
            .gated = true,
            .has_tools = true,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "Sketch <tool_call>{\"name\":\"rm\",\"arguments\":{}}</tool_call>" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Sketch", out.reasoning);
        try testing.expectEqualStrings("", out.content);
        const plan = try g.toolParsePlan(a);
        defer plan.deinit(a);
        try testing.expectEqualStrings("", plan.text);
        const tail = try g.endTail(a);
        defer tail.deinit(a);
        try testing.expectEqualStrings("", tail.content);
    }
}

test "ReasoningGate text mode: dialect=null plain, Responses hold_content, trim_after_close, and Anthropic hold_reopened_thought" {
    const a = testing.allocator;

    // 1. Plain streaming with `dialect = null` (models without a think dialect):
    //    suppresses all-whitespace lead, skips bare channel markers, handles bare `<think>` and EOS tails.
    {
        var g = ReasoningGate.init(.{ .dialect = null, .enable_thinking = false, .split_thinking = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "\n  " },
            .{ 2, "Hello" },
            .{ 3, " world" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expectEqualStrings("Hello world", out.content);
    }
    {
        var g = ReasoningGate.init(.{ .dialect = null, .enable_thinking = true, .split_thinking = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "<think>" },
            .{ 2, "\nStep 1" },
            .{ 3, "</thi" },
            .{ 4, "nk>\n\n" },
            .{ 5, "Answer." },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Step 1", out.reasoning);
        try testing.expectEqualStrings("Answer.", out.content);
        try testing.expect(out.closed);
    }
    // `dialect = null` with bare unclosed opener at EOS flushes nothing as reasoning or content.
    {
        var g = ReasoningGate.init(.{ .dialect = null, .enable_thinking = true, .split_thinking = true });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{ .{ 1, "<think>" }, .{ 2, "\n" } }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("", out.reasoning);
        try testing.expectEqualStrings("", out.content);
    }

    // 2. Responses `hold_content = true` (tools active): streams leading reasoning deltas live,
    //    emits zero live content deltas, and retains unbroken `raw_buf` + `reasoning_streamed`.
    {
        var g = ReasoningGate.init(.{
            .dialect = .gemma,
            .enable_thinking = true,
            .split_thinking = true,
            .gated = true,
            .has_tools = true,
            .hold_content = true,
            .keep_reasoning_buf = true,
            .keep_raw_buf = true,
            .lead_mode = .trim_after_close,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "<|channel>thought\n" },
            .{ 2, "Check weather " },
            .{ 3, "for Tokyo." },
            .{ 4, "<channel|>\n" },
            .{ 5, "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("Check weather for Tokyo.", out.reasoning);
        try testing.expectEqualStrings("", out.content);
        try testing.expectEqual(out.reasoning.len, g.reasoning_streamed);
        try testing.expect(std.mem.indexOf(u8, g.raw_buf.items, "<|tool_call>call:get_weather") != null);
    }

    // 3. `lead_mode = .trim_after_close`: trims leading `\n ` prefix on the first visible chunk
    //    after a closed thought (both text and atomic), while preserving leading whitespace with no thought.
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .enable_thinking = true,
            .prompt_opened_think = true,
            .split_thinking = true,
            .lead_mode = .trim_after_close,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "plan" },
            .{ 2, "</think>" },
            .{ 3, "\n\n  Answer" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("plan", out.reasoning);
        try testing.expectEqualStrings("Answer", out.content);
    }
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .enable_thinking = false,
            .split_thinking = false,
            .lead_mode = .trim_after_close,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 1, "  indented" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("  indented", out.content);
    }
    {
        var g = ReasoningGate.init(.{
            .dialect = .bare_think,
            .atomic = .{ .opener = OPENER, .closer = CLOSER },
            .enable_thinking = true,
            .prompt_opened_think = true,
            .lead_mode = .trim_after_close,
        });
        defer g.deinit(a);
        const out = try collectGateText(a, &g, &.{
            .{ 10, "plan" },
            .{ CLOSER, "</think>" },
            .{ 11, "\n\nHi" },
        }, &.{});
        defer a.free(out.reasoning);
        defer a.free(out.content);
        try testing.expectEqualStrings("plan", out.reasoning);
        try testing.expectEqualStrings("Hi", out.content);
    }

    // 4. Anthropic `hold_reopened_thought = true`: after visible content starts, a re-opened
    //    thought holds back incremental reasoning deltas until its closer arrives, then splits cleanly.
    {
        var g = ReasoningGate.init(.{
            .dialect = .gemma,
            .enable_thinking = true,
            .split_thinking = true,
            .gated = true,
            .has_tools = true,
            .hold_reopened_thought = true,
        });
        defer g.deinit(a);

        // First block + visible answer flushes normally.
        for ([_][]const u8{ "<|channel>thought\nFirst<channel|>", "Hello. " }) |tok| {
            _ = try g.step(a, 1, tok, &.{}, 0);
        }
        try testing.expect(g.think_closed and g.content_started);

        // Re-opened thought before its closer must emit ZERO reasoning or content deltas while held.
        for ([_][]const u8{ "<|channel>thought\n", "Second ", "thought" }) |tok| {
            const evs = try g.step(a, 2, tok, &.{}, 0);
            for (evs) |ev| switch (ev) {
                .reasoning, .reasoning_bulk, .content => return error.TestUnexpectedResult,
                else => {},
            };
        }

        // Once `<channel|>` closes the re-opened thought, reasoning and trailing content emit cleanly.
        var got_r: std.ArrayList(u8) = .empty;
        defer got_r.deinit(a);
        var got_c: std.ArrayList(u8) = .empty;
        defer got_c.deinit(a);
        for (try g.step(a, 3, "<channel|>Done.", &.{}, 0)) |ev| switch (ev) {
            .reasoning, .reasoning_bulk => |s| try got_r.appendSlice(a, s),
            .content => |s| try got_c.appendSlice(a, s),
            else => {},
        };
        try testing.expectEqualStrings("Second thought", got_r.items);
        // "Hello. "'s space was held until this text followed it.
        try testing.expectEqualStrings(" Done.", got_c.items);
    }
}

test "ReasoningGate handler-config table across dialect families (chat, anthropic, responses)" {
    const a = testing.allocator;
    const Surface = enum { chat, anthropic, responses };
    const Case = struct {
        name: []const u8,
        dialect: ?Dialect,
        opens_think: bool,
        gated: bool,
        muse_skip: bool = false,
        tokens: []const []const u8,
        want_r: []const u8,
        want_c: []const u8,
    };
    const cases = [_]Case{
        .{
            .name = "null plain",
            .dialect = null,
            .opens_think = false,
            .gated = false,
            .tokens = &.{ "<think>", "\nPlan", "</think>", "\n", "42" },
            .want_r = "Plan",
            .want_c = "42",
        },
        .{
            .name = "bare_think template-opened gated",
            .dialect = .bare_think,
            .opens_think = true,
            .gated = true,
            .tokens = &.{ "Think ", "step", "</think>", "\n", "Result" },
            .want_r = "Think step",
            .want_c = "Result",
        },
        .{
            .name = "gemma channel plain",
            .dialect = .gemma,
            .opens_think = false,
            .gated = false,
            .tokens = &.{ "<|channel>", "thought", "\nReason", "<channel|>", "\n", "<|channel>", "\n", "Hi" },
            .want_r = "Reason",
            .want_c = "Hi",
        },
        .{
            .name = "harmony gated",
            .dialect = .harmony,
            .opens_think = false,
            .gated = true,
            .tokens = &.{ "<|channel|>analysis<|message|>", "Plan", "<|end|>", "<|start|>assistant<|channel|>final<|message|>", "Done" },
            .want_r = "Plan",
            .want_c = "Done",
        },
        .{
            .name = "muse plain",
            .dialect = .muse,
            .opens_think = false,
            .gated = false,
            .muse_skip = true,
            .tokens = &.{ " to=self", "<|message|>", "Plan", "<|eom|>", "<|start|>", "assistant to=user", "<|message|>", "Hi" },
            .want_r = "Plan",
            .want_c = "Hi",
        },
        .{
            .name = "inkling plain",
            .dialect = .inkling,
            .opens_think = false,
            .gated = false,
            .tokens = &.{ "<|message_model|>", "<|content_thinking|>", "Plan", "<|end_message|>", "<|message_model|>", "<|content_text|>", "Ok", "<|end_message|>" },
            .want_r = "Plan",
            .want_c = "Ok",
        },
    };

    for (cases) |tc| {
        for ([_]Surface{ .chat, .anthropic, .responses }) |surf| {
            // Responses never enters gated mode without tools (`hold_content = gated`).
            const hold_content = surf == .responses and tc.gated;
            var g = ReasoningGate.init(.{
                .dialect = tc.dialect,
                .enable_thinking = true,
                .prompt_opened_think = tc.opens_think,
                .split_thinking = true,
                .gated = tc.gated,
                .has_tools = tc.gated,
                .hold_content = hold_content,
                .hold_reopened_thought = surf == .anthropic,
                .keep_reasoning_buf = surf == .responses,
                .keep_raw_buf = surf == .responses,
                .muse_skip_header = tc.muse_skip,
                .lead_mode = if (surf == .responses) .trim_after_close else .whole_token,
            });
            defer g.deinit(a);

            var r: std.ArrayList(u8) = .empty;
            defer r.deinit(a);
            var c: std.ArrayList(u8) = .empty;
            defer c.deinit(a);
            for (tc.tokens, 0..) |tok, i| {
                for (try g.step(a, @intCast(i + 1), tok, &.{}, 0)) |ev| switch (ev) {
                    .reasoning, .reasoning_bulk => |s| try r.appendSlice(a, s),
                    .content => |s| try c.appendSlice(a, s),
                    else => {},
                };
            }
            for (try g.finish(a)) |ev| switch (ev) {
                .reasoning, .reasoning_bulk => |s| try r.appendSlice(a, s),
                .content => |s| try c.appendSlice(a, s),
                else => {},
            };
            if (tc.gated and !hold_content) {
                const tail = try g.endTail(a);
                defer tail.deinit(a);
                while (nextUnstreamedCleanReasoning(tail.reasoning, &g.reasoning_streamed, tc.dialect)) |rest| {
                    try r.appendSlice(a, rest);
                }
                try c.appendSlice(a, tail.content);
            }
            try testing.expectEqualStrings(tc.want_r, r.items);
            if (hold_content) {
                try testing.expectEqualStrings("", c.items);
                const split = splitThinkBlockFor(g.raw_buf.items, true, tc.opens_think, tc.dialect);
                try testing.expectEqualStrings(tc.want_c, split.content);
            } else {
                try testing.expectEqualStrings(tc.want_c, c.items);
            }
        }
    }
}

test "endReasoning: what followed a closed thought is never resent as reasoning" {
    const plan = "1. call the tool<channel|><|tool_call>call:f{}<tool_call|>";
    try testing.expectEqualStrings("", endReasoning(plan, "1. call the tool", false, true, null));
    const reopened = "ok <|channel>thought\nmore<|tool_call>call:f{}<tool_call|>";
    try testing.expectEqualStrings("more", endReasoning(reopened, "more", false, true, null));
    try testing.expectEqualStrings("", endReasoning("x", "past the cap", true, false, null));
    try testing.expectEqualStrings("still thinking", endReasoning("still thinking", "still thinking", false, false, null));
    const quoted = "Use <think> and </think> before <tool_call><function=Read></function></tool_call>";
    try testing.expectEqualStrings("", endReasoning(quoted, "Use", false, true, .bare_think));
    try testing.expectEqualStrings("more", endReasoning(reopened, "more", false, true, .gemma));
}

test "ReasoningGate text mode: a thought naming a tool tag streams on, and so does the answer" {
    const a = testing.allocator;
    var g = ReasoningGate.init(.{ .dialect = .gemma, .enable_thinking = true, .gated = true, .has_tools = true });
    defer g.deinit(a);
    const thought = try collectGateText(a, &g, &.{
        .{ 1, "<|channel>" }, .{ 2, "thought\n" }, .{ 3, "Explain the " },
        .{ 4, "<tool" },      .{ 5, "_call>" },    .{ 6, " tag." },
        // Prose well past the tag: the gate stops rescanning, and must not stop watching.
        .{ 7, " Then the model writes the call, and the client runs it." },
    }, &.{});
    defer a.free(thought.reasoning);
    defer a.free(thought.content);
    try testing.expectEqualStrings("Explain the <tool_call> tag. Then the model writes the call, and the client runs it.", thought.reasoning);
    const answer = try collectGateText(a, &g, &.{ .{ 7, "<channel|>" }, .{ 8, "It wraps a call." } }, &.{});
    defer a.free(answer.reasoning);
    defer a.free(answer.content);
    try testing.expectEqualStrings("It wraps a call.", answer.content);

    // A call the thought really opens stays held, the close it spells in an argument included.
    var held = ReasoningGate.init(.{ .dialect = .gemma, .enable_thinking = true, .gated = true, .has_tools = true });
    defer held.deinit(a);
    const call = try collectGateText(a, &held, &.{
        .{ 1, "<|channel>" }, .{ 2, "thought\n" }, .{ 3, "A <tool_call> tag. " },
        .{ 4, "Go. " },      .{ 5, "<|tool_call>call:w{c:<|\"|>" },
        .{ 6, "<channel|>" }, .{ 7, "x" },
    }, &.{});
    defer a.free(call.reasoning);
    defer a.free(call.content);
    try testing.expectEqualStrings("A <tool_call> tag. Go. ", call.reasoning);
    try testing.expectEqualStrings("", call.content);
}

test "ReasoningGate text mode: a direct answer with tools and thinking on streams as it arrives" {
    const a = testing.allocator;
    var g = ReasoningGate.init(.{ .dialect = .gemma, .enable_thinking = true, .gated = true, .has_tools = true });
    defer g.deinit(a);
    const direct = try collectGateText(a, &g, &.{ .{ 1, "The answer" }, .{ 2, " is 4." } }, &.{});
    defer a.free(direct.reasoning);
    defer a.free(direct.content);
    try testing.expectEqualStrings("The answer is 4.", direct.content);
    try testing.expectEqualStrings("", direct.reasoning);

    // A thought the model opens itself, after a blank lead, is still held and split.
    var t = ReasoningGate.init(.{ .dialect = .gemma, .enable_thinking = true, .gated = true, .has_tools = true });
    defer t.deinit(a);
    const own = try collectGateText(a, &t, &.{
        .{ 1, "\n" }, .{ 2, "<|channel>" }, .{ 3, "thought\n" }, .{ 4, "plan" }, .{ 5, "<channel|>" }, .{ 6, "ok" },
    }, &.{});
    defer a.free(own.reasoning);
    defer a.free(own.content);
    try testing.expectEqualStrings("plan", own.reasoning);
    try testing.expectEqualStrings("ok", own.content);
}
