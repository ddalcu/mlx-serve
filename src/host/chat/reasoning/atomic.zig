//! Token-ID-authoritative reasoning boundary routing for dialects with dedicated special tokens.
//!
//! When the tokenizer defines an atomic closer (e.g. Qwen4's `248069` for `</think>`), only that
//! token ID closes an open think block — ordinary BPE subwords spelling `</think>` stay prose.

const std = @import("std");
const testing = std.testing;

const ToolScan = @import("stream_gate.zig").ToolScan;
const unstreamedReasoning = @import("stream_gate.zig").unstreamedReasoning;
const trimLeakedToolMarkup = @import("../tools/markup_trim.zig").trimLeakedToolMarkup;

pub const AtomicThink = struct {
    opener: ?u32 = null,
    closer: ?u32 = null,
    turn_end: ?u32 = null,

    pub fn active(self: AtomicThink) bool {
        return self.closer != null;
    }

    pub fn isBoundaryId(self: AtomicThink, id: u32) bool {
        return (self.opener != null and id == self.opener.?) or
            (self.closer != null and id == self.closer.?) or
            (self.turn_end != null and id == self.turn_end.?);
    }
};

pub const AtomicRoute = enum { reasoning, content, hold_ws, skip };

/// Single-pass per-token phase machine for atomic `.bare_think` models.
pub const AtomicThinkRouter = struct {
    ids: AtomicThink,
    in_think: bool,
    closed: bool = false,
    saw_open: bool = false,
    seen_any_token: bool = false,
    saw_content_non_ws: bool = false,
    enable_thinking: bool,

    pub fn init(ids: AtomicThink, enable_thinking: bool, prompt_opened_think: bool) AtomicThinkRouter {
        return .{
            .ids = ids,
            .in_think = prompt_opened_think,
            .enable_thinking = enable_thinking,
        };
    }

    /// Record a token whose bytes were held entirely in UTF-8 carry (incomplete codepoint).
    pub fn noteCarryToken(self: *AtomicThinkRouter) void {
        self.seen_any_token = true;
        if (!self.in_think) self.saw_content_non_ws = true;
    }

    pub fn step(self: *AtomicThinkRouter, token_id: u32, token_text: []const u8) AtomicRoute {
        const is_first = !self.seen_any_token;
        self.seen_any_token = true;
        if (self.ids.turn_end) |tid| if (token_id == tid) return .skip;
        if (self.in_think) {
            if (self.ids.closer) |cid| if (token_id == cid) {
                self.in_think = false;
                self.closed = true;
                return .skip;
            };
            if (is_first) if (self.ids.opener) |oid| if (token_id == oid) {
                self.saw_open = true;
                return .skip;
            };
            return .reasoning;
        }
        // Only token 0 can open thinking when thinking=false; when thinking=true, allow leading whitespace.
        if (!self.closed) if (self.ids.opener) |oid| if (token_id == oid) {
            if (is_first or (self.enable_thinking and !self.saw_content_non_ws)) {
                self.in_think = true;
                self.saw_open = true;
                return .skip;
            }
        };
        // Hold leading whitespace before a possible opener when thinking=true so content never
        // emits ahead of reasoning (matches `splitAtomicTokens` byte-for-byte).
        if (!self.closed and self.enable_thinking and self.ids.opener != null and !self.saw_content_non_ws) {
            if (std.mem.trim(u8, token_text, " \t\r\n").len == 0) return .hold_ws;
        }
        // Drop stray atomic closer spam after a closed thought; BPE-spelled `</think>` stays content.
        if (self.closed) if (self.ids.closer) |cid| if (token_id == cid) return .skip;
        if (std.mem.trim(u8, token_text, " \t\r\n").len > 0) self.saw_content_non_ws = true;
        return .content;
    }
};

/// Shared streaming state machine for all SSE surfaces (`/v1/chat/completions`, `/v1/messages`,
/// `/v1/responses`) when `AtomicThink.active()`. Owns routing, leading-whitespace hold, tool-markup
/// hold inside reasoning, and budget enforcement; callers only format their own SSE events.
pub const AtomicStream = struct {
    router: AtomicThinkRouter,
    has_tools: bool,
    keep_reasoning_buf: bool,
    reasoning_budget: i32,
    think_tokens: i32 = 0,
    budget_exhausted: bool = false,
    reasoning_started: bool = false,
    reasoning_streamed: usize = 0,
    reasoning_buf: std.ArrayList(u8) = .empty,
    think_tool_scan: ToolScan = .{},
    lead_ws_buf: std.ArrayList(u8) = .empty,
    content_out: std.ArrayList(u8) = .empty,

    pub const Emit = struct {
        reasoning: []const u8 = "",
        content: []const u8 = "",
        thought_closed: bool = false,
        budget_just_exhausted: bool = false,
        discarded_lead_ws: usize = 0,
        held_ws: bool = false,
        non_content: bool = false,
    };

    pub fn init(
        ids: AtomicThink,
        enable_thinking: bool,
        prompt_opened_think: bool,
        has_tools: bool,
        reasoning_budget: i32,
        keep_reasoning_buf: bool,
    ) AtomicStream {
        return .{
            .router = AtomicThinkRouter.init(ids, enable_thinking, prompt_opened_think),
            .has_tools = has_tools,
            .keep_reasoning_buf = keep_reasoning_buf,
            .reasoning_budget = reasoning_budget,
        };
    }

    pub fn deinit(self: *AtomicStream, allocator: std.mem.Allocator) void {
        self.reasoning_buf.deinit(allocator);
        self.lead_ws_buf.deinit(allocator);
        self.content_out.deinit(allocator);
    }

    pub fn noteCarryToken(self: *AtomicStream) void {
        self.router.noteCarryToken();
    }

    pub fn inThink(self: *const AtomicStream) bool {
        return self.router.in_think;
    }

    pub fn closed(self: *const AtomicStream) bool {
        return self.router.closed;
    }

    pub fn holdingLeadWs(self: *const AtomicStream) bool {
        return self.lead_ws_buf.items.len > 0;
    }

    /// Route one token (or `null` for a held `StopStream` tail flush at EOS).
    /// Returned slices borrow `token_text` or internal buffers until the next `step`/`finish`.
    pub fn step(self: *AtomicStream, allocator: std.mem.Allocator, token_id: ?u32, token_text: []const u8) !Emit {
        const was_in_think = self.router.in_think;
        const route: AtomicRoute = if (token_id) |tid| self.router.step(tid, token_text) else .content;
        switch (route) {
            .hold_ws => {
                try self.lead_ws_buf.appendSlice(allocator, token_text);
                return .{ .held_ws = true, .non_content = true };
            },
            .skip => {
                var emit: Emit = .{ .non_content = true };
                if (!was_in_think and self.router.in_think and self.lead_ws_buf.items.len > 0) {
                    emit.discarded_lead_ws = self.lead_ws_buf.items.len;
                    self.lead_ws_buf.clearRetainingCapacity();
                }
                if (was_in_think and !self.router.in_think) {
                    emit.thought_closed = true;
                    if ((self.has_tools or self.keep_reasoning_buf) and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
                        const trimmed = trimLeakedToolMarkup(std.mem.trimEnd(u8, self.reasoning_buf.items, "\n "));
                        if (unstreamedReasoning(trimmed, self.reasoning_streamed)) |fresh| {
                            emit.reasoning = fresh;
                            self.reasoning_streamed = trimmed.len;
                        }
                    }
                    self.think_tool_scan.reset();
                }
                return emit;
            },
            .reasoning => {
                var emit: Emit = .{ .non_content = true };
                if (!self.budget_exhausted and self.reasoning_budget >= 0 and self.think_tokens >= self.reasoning_budget) {
                    self.budget_exhausted = true;
                    emit.budget_just_exhausted = true;
                }
                self.think_tokens += 1;
                if (!self.budget_exhausted) {
                    const r_chunk = if (!self.reasoning_started) std.mem.trimStart(u8, token_text, "\n ") else token_text;
                    if (r_chunk.len > 0) {
                        self.reasoning_started = true;
                        if (self.has_tools or self.keep_reasoning_buf) {
                            try self.reasoning_buf.appendSlice(allocator, r_chunk);
                            if (!self.has_tools or !self.think_tool_scan.holds(self.reasoning_buf.items)) {
                                if (unstreamedReasoning(self.reasoning_buf.items, self.reasoning_streamed)) |fresh| {
                                    emit.reasoning = fresh;
                                    self.reasoning_streamed = self.reasoning_buf.items.len;
                                }
                            }
                        } else {
                            emit.reasoning = r_chunk;
                        }
                    }
                }
                return emit;
            },
            .content => {
                if (self.lead_ws_buf.items.len > 0) {
                    self.content_out.clearRetainingCapacity();
                    try self.content_out.appendSlice(allocator, self.lead_ws_buf.items);
                    try self.content_out.appendSlice(allocator, token_text);
                    self.lead_ws_buf.clearRetainingCapacity();
                    return .{ .content = self.content_out.items };
                }
                return .{ .content = token_text };
            },
        }
    }

    /// Flush any remaining held reasoning (unclosed thought under tools) or held leading whitespace at EOS.
    pub fn finish(self: *AtomicStream) Emit {
        var emit: Emit = .{};
        if (self.router.in_think and self.has_tools and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
            const trimmed = trimLeakedToolMarkup(std.mem.trimEnd(u8, self.reasoning_buf.items, "\n "));
            if (unstreamedReasoning(trimmed, self.reasoning_streamed)) |fresh| {
                emit.reasoning = fresh;
                self.reasoning_streamed = trimmed.len;
            }
        }
        if (self.lead_ws_buf.items.len > 0) {
            emit.content = self.lead_ws_buf.items;
        }
        return emit;
    }
};

pub const AtomicTokenSplit = struct {
    reasoning_start: usize,
    reasoning_end: usize,
    content_start: usize,
    content_end: usize,
    in_think: bool,
    has_mid_content_skip: bool = false,
};

/// Partition a finished token sequence into reasoning and content token ranges using the same
/// rules as `AtomicThinkRouter`.
pub fn splitAtomicTokens(
    token_ids: []const u32,
    ids: AtomicThink,
    enable_thinking: bool,
    prompt_opened_think: bool,
    is_ws: ?*const fn (ctx: *const anyopaque, id: u32) bool,
    ws_ctx: *const anyopaque,
) AtomicTokenSplit {
    var effective_end = token_ids.len;
    if (ids.turn_end) |tid| {
        while (effective_end > 0 and token_ids[effective_end - 1] == tid) effective_end -= 1;
    }
    const slice = token_ids[0..effective_end];

    var r_start: usize = 0;
    var r_end: usize = 0;
    var c_start: usize = 0;
    var c_end: usize = slice.len;
    var in_think = prompt_opened_think;
    var idx: usize = 0;

    if (in_think) {
        if (slice.len > 0) if (ids.opener) |oid| if (slice[0] == oid) {
            r_start = 1;
            idx = 1;
        };
    } else if (ids.opener) |oid| {
        if (slice.len > 0 and slice[0] == oid) {
            in_think = true;
            r_start = 1;
            idx = 1;
        } else if (enable_thinking) {
            var k: usize = 0;
            while (k < slice.len) : (k += 1) {
                if (slice[k] == oid) {
                    in_think = true;
                    r_start = k + 1;
                    idx = k + 1;
                    break;
                }
                if (is_ws) |pred| {
                    if (!pred(ws_ctx, slice[k])) break;
                } else break;
            }
        }
    }

    if (in_think) {
        if (ids.closer) |cid| {
            while (idx < slice.len) : (idx += 1) {
                if (slice[idx] == cid) {
                    r_end = idx;
                    c_start = idx + 1;
                    in_think = false;
                    // Trim leading doubled closers and trailing closer spam.
                    while (c_start < c_end and (slice[c_start] == cid or (ids.turn_end != null and slice[c_start] == ids.turn_end.?))) c_start += 1;
                    while (c_end > c_start and (slice[c_end - 1] == cid or (ids.turn_end != null and slice[c_end - 1] == ids.turn_end.?))) c_end -= 1;
                    var mid_skip = false;
                    for (slice[c_start..c_end]) |t| {
                        if (t == cid or (ids.turn_end != null and t == ids.turn_end.?)) {
                            mid_skip = true;
                            break;
                        }
                    }
                    return .{
                        .reasoning_start = r_start,
                        .reasoning_end = r_end,
                        .content_start = c_start,
                        .content_end = c_end,
                        .in_think = false,
                        .has_mid_content_skip = mid_skip,
                    };
                }
            }
        }
        // Unclosed thought: every generated token is reasoning, no content.
        return .{
            .reasoning_start = r_start,
            .reasoning_end = slice.len,
            .content_start = slice.len,
            .content_end = slice.len,
            .in_think = true,
        };
    }

    var mid_skip = false;
    if (ids.turn_end) |tid| {
        for (slice) |t| if (t == tid) {
            mid_skip = true;
            break;
        };
    }
    return .{
        .reasoning_start = 0,
        .reasoning_end = 0,
        .content_start = 0,
        .content_end = slice.len,
        .in_think = false,
        .has_mid_content_skip = mid_skip,
    };
}

// ── tests ──

const OPENER: u32 = 248068;
const CLOSER: u32 = 248069;
const TURN_END: u32 = 248099;

test "AtomicThinkRouter: BPE-spelled </think> inside reasoning never closes the block" {
    var r = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, true, true);
    try testing.expectEqual(AtomicRoute.reasoning, r.step(10, "The tag `"));
    try testing.expectEqual(AtomicRoute.reasoning, r.step(11, "</think>"));
    try testing.expectEqual(AtomicRoute.reasoning, r.step(12, "` closes thinking."));
    try testing.expect(r.in_think);
    try testing.expectEqual(AtomicRoute.skip, r.step(CLOSER, "</think>"));
    try testing.expect(!r.in_think);
    try testing.expect(r.closed);
    try testing.expectEqual(AtomicRoute.content, r.step(13, "Use <think> and "));
    try testing.expectEqual(AtomicRoute.content, r.step(11, "</think>"));
    try testing.expectEqual(AtomicRoute.content, r.step(14, " tags."));
    try testing.expectEqual(AtomicRoute.skip, r.step(CLOSER, "</think>"));
}

test "AtomicThinkRouter: thinking=false only opens when token 0 is opener_atomic, even after UTF-8 carry" {
    var r1 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.content, r1.step(20, "<think>"));
    try testing.expectEqual(AtomicRoute.content, r1.step(21, " literal prose </think>"));
    try testing.expect(!r1.in_think);

    var r2 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.content, r2.step(20, "Page 2: "));
    try testing.expectEqual(AtomicRoute.content, r2.step(OPENER, "<think>"));
    try testing.expect(!r2.in_think);

    var r3 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    try testing.expectEqual(AtomicRoute.skip, r3.step(OPENER, "<think>"));
    try testing.expect(r3.in_think);
    try testing.expectEqual(AtomicRoute.reasoning, r3.step(30, "thought"));
    try testing.expectEqual(AtomicRoute.skip, r3.step(CLOSER, "</think>"));
    try testing.expectEqual(AtomicRoute.content, r3.step(31, "answer"));

    // Incomplete UTF-8 carry at token 0 prevents token 1 OPENER from opening thinking.
    var r4 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    r4.noteCarryToken();
    try testing.expectEqual(AtomicRoute.content, r4.step(OPENER, "<think>"));
    try testing.expect(!r4.in_think);
}

test "AtomicStream: handles lead_ws hold/discard, tool-markup trim in reasoning, and budget=0" {
    const a = testing.allocator;
    const ids = AtomicThink{ .opener = OPENER, .closer = CLOSER, .turn_end = TURN_END };

    // Leading whitespace held then discarded when opener arrives; tool markup in reasoning held & trimmed on close.
    {
        var s = AtomicStream.init(ids, true, false, true, -1, false);
        defer s.deinit(a);
        const e0 = try s.step(a, 5, "\n");
        try testing.expect(e0.held_ws and e0.non_content);
        const e1 = try s.step(a, OPENER, "<think>");
        try testing.expectEqual(@as(usize, 1), e1.discarded_lead_ws);
        try testing.expect(!s.holdingLeadWs());
        const e2 = try s.step(a, 10, "\nPlan ");
        try testing.expectEqualStrings("Plan ", e2.reasoning);
        // `<` triggers ToolScan tail hold; `</think>` (BPE) releases it into reasoning without closing.
        try testing.expectEqualStrings("", (try s.step(a, 11, "<")).reasoning);
        try testing.expectEqualStrings("</think> ok", (try s.step(a, 12, "/think> ok")).reasoning);
        // Real `<tool_call>` inside thought stays held and is trimmed on close.
        try testing.expectEqualStrings("", (try s.step(a, 13, "<tool_call>bad</tool_call>")).reasoning);
        const e_close = try s.step(a, CLOSER, "</think>");
        try testing.expect(e_close.thought_closed);
        try testing.expectEqualStrings("", e_close.reasoning);
        const e_ans = try s.step(a, 14, "Answer");
        try testing.expectEqualStrings("Answer", e_ans.content);
    }

    // Leading whitespace prepended to content when no opener arrives.
    {
        var s = AtomicStream.init(ids, true, false, false, -1, false);
        defer s.deinit(a);
        try testing.expect((try s.step(a, 5, "  ")).held_ws);
        const e = try s.step(a, 10, "hi");
        try testing.expectEqualStrings("  hi", e.content);
    }

    // Budget 0 emits zero reasoning tokens and signals exhaustion on the first thought token.
    {
        var s = AtomicStream.init(ids, true, true, false, 0, false);
        defer s.deinit(a);
        const e = try s.step(a, 10, "hidden");
        try testing.expect(e.budget_just_exhausted);
        try testing.expectEqualStrings("", e.reasoning);
    }

    // Held trailing tool-prefix text inside reasoning must remain valid on closer flush
    // even when `keep_reasoning_buf` is false (no use-after-clear).
    {
        var s = AtomicStream.init(ids, true, true, true, -1, false);
        defer s.deinit(a);
        const e1 = try s.step(a, 10, "check ");
        try testing.expectEqualStrings("check ", e1.reasoning);
        const e2 = try s.step(a, 11, "<");
        try testing.expectEqualStrings("", e2.reasoning);
        const e3 = try s.step(a, CLOSER, "</think>");
        try testing.expect(e3.thought_closed);
        try testing.expectEqualStrings("<", e3.reasoning);
    }
}

test "splitAtomicTokens: handles prompt-open, unclosed, thinking-off, doubled/mid closers, and turn_end" {
    const ids = AtomicThink{ .opener = OPENER, .closer = CLOSER, .turn_end = TURN_END };
    const dummy: u8 = 0;

    const t1 = [_]u32{ 10, 11, 12, CLOSER, 13, 11, 14 };
    const s1 = splitAtomicTokens(&t1, ids, true, true, null, &dummy);
    try testing.expectEqual(@as(usize, 0), s1.reasoning_start);
    try testing.expectEqual(@as(usize, 3), s1.reasoning_end);
    try testing.expectEqual(@as(usize, 4), s1.content_start);
    try testing.expectEqual(@as(usize, 7), s1.content_end);
    try testing.expect(!s1.has_mid_content_skip);

    const t2 = [_]u32{ 10, 11, 12 };
    const s2 = splitAtomicTokens(&t2, ids, true, true, null, &dummy);
    try testing.expectEqual(@as(usize, 3), s2.reasoning_end);
    try testing.expectEqual(@as(usize, 3), s2.content_start);
    try testing.expect(s2.in_think);

    const t3 = [_]u32{ 20, OPENER, 21, CLOSER, 22, TURN_END };
    const s3 = splitAtomicTokens(&t3, ids, false, false, null, &dummy);
    try testing.expectEqual(@as(usize, 0), s3.reasoning_end);
    try testing.expectEqual(@as(usize, 0), s3.content_start);
    try testing.expectEqual(@as(usize, 5), s3.content_end);

    // Doubled leading closer + trailing closer spam trimmed; mid-content closer flagged.
    const t4 = [_]u32{ OPENER, 30, CLOSER, CLOSER, 31, CLOSER, 32, CLOSER, TURN_END };
    const s4 = splitAtomicTokens(&t4, ids, false, false, null, &dummy);
    try testing.expectEqual(@as(usize, 1), s4.reasoning_start);
    try testing.expectEqual(@as(usize, 2), s4.reasoning_end);
    try testing.expectEqual(@as(usize, 4), s4.content_start);
    try testing.expectEqual(@as(usize, 7), s4.content_end);
    try testing.expect(s4.has_mid_content_skip);
}
