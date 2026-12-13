//! Token-ID-authoritative reasoning boundary routing for dialects with dedicated special tokens.
//!
//! When the tokenizer defines an atomic closer (e.g. Qwen4's `248069` for `</think>`), only that
//! token ID closes an open think block — ordinary BPE subwords spelling `</think>` stay prose.
//! Once a bare thought closes, every subsequent non-`turn_end` token is payload verbatim.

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

pub const AtomicPhase = enum { undecided, reasoning, content };
pub const AtomicRoute = enum { reasoning, content, hold_ws, skip };

/// Single-pass boundary detector (`undecided -> reasoning -> content`, or straight to `content`)
/// shared by both streaming (`AtomicStream`) and completed token sequences (`splitAtomicTokens`).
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

    /// Advance by one token using a caller-supplied whitespace flag (only consulted while
    /// `.undecided` and `enable_thinking`). Once in `.content`, all non-`turn_end` tokens —
    /// including any subsequent `closer` IDs — remain payload verbatim.
    pub fn stepFlag(self: *AtomicThinkRouter, token_id: u32, is_ws: bool) AtomicRoute {
        const is_first = !self.seen_any_token;
        self.seen_any_token = true;
        if (self.ids.turn_end) |tid| if (token_id == tid) return .skip;
        switch (self.phase) {
            .reasoning => {
                if (self.ids.closer) |cid| if (token_id == cid) {
                    self.phase = .content;
                    self.closed = true;
                    return .skip;
                };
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
                if (self.enable_thinking and is_ws) return .hold_ws;
                self.phase = .content;
                return .content;
            },
            .content => return .content,
        }
    }

    pub fn step(self: *AtomicThinkRouter, token_id: u32, token_text: []const u8) AtomicRoute {
        const is_ws = self.phase == .undecided and self.enable_thinking and
            std.mem.trim(u8, token_text, " \t\r\n").len == 0;
        return self.stepFlag(token_id, is_ws);
    }
};

/// Shared streaming state machine for all SSE surfaces (`/v1/chat/completions`, `/v1/messages`,
/// `/v1/responses`) when `AtomicThink.active()`. Owns routing, leading-whitespace hold, trailing
/// reasoning-whitespace hold, tool-markup hold inside reasoning, and budget enforcement; callers
/// only format their own SSE events.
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
    trail_ws_buf: std.ArrayList(u8) = .empty,
    reasoning_out: std.ArrayList(u8) = .empty,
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
        self.trail_ws_buf.deinit(allocator);
        self.reasoning_out.deinit(allocator);
        self.lead_ws_buf.deinit(allocator);
        self.content_out.deinit(allocator);
    }

    pub fn noteCarryToken(self: *AtomicStream) void {
        self.router.noteCarryToken();
    }

    pub fn inThink(self: *const AtomicStream) bool {
        return self.router.inThink();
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
        const was_in_think = self.router.inThink();
        const route: AtomicRoute = if (token_id) |tid| self.router.step(tid, token_text) else .content;
        switch (route) {
            .hold_ws => {
                try self.lead_ws_buf.appendSlice(allocator, token_text);
                return .{ .held_ws = true, .non_content = true };
            },
            .skip => {
                var emit: Emit = .{ .non_content = true };
                if (!was_in_think and self.router.inThink() and self.lead_ws_buf.items.len > 0) {
                    emit.discarded_lead_ws = self.lead_ws_buf.items.len;
                    self.lead_ws_buf.clearRetainingCapacity();
                }
                if (was_in_think and !self.router.inThink()) {
                    emit.thought_closed = true;
                    self.trail_ws_buf.clearRetainingCapacity();
                    if ((self.has_tools or self.keep_reasoning_buf) and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
                        const base = std.mem.trimEnd(u8, self.reasoning_buf.items, "\n ");
                        const trimmed = if (self.has_tools) trimLeakedToolMarkup(base) else base;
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
                                // Hold trailing `\n`/` ` until a later non-ws reasoning byte arrives
                                // so streamed deltas match the trimmed final summary byte-for-byte.
                                const vis = std.mem.trimEnd(u8, self.reasoning_buf.items, "\n ");
                                if (unstreamedReasoning(vis, self.reasoning_streamed)) |fresh| {
                                    emit.reasoning = fresh;
                                    self.reasoning_streamed = vis.len;
                                }
                            }
                        } else {
                            const vis = std.mem.trimEnd(u8, r_chunk, "\n ");
                            const tail = r_chunk[vis.len..];
                            if (vis.len == 0) {
                                try self.trail_ws_buf.appendSlice(allocator, tail);
                            } else if (self.trail_ws_buf.items.len > 0) {
                                self.reasoning_out.clearRetainingCapacity();
                                try self.reasoning_out.appendSlice(allocator, self.trail_ws_buf.items);
                                try self.reasoning_out.appendSlice(allocator, vis);
                                self.trail_ws_buf.clearRetainingCapacity();
                                if (tail.len > 0) try self.trail_ws_buf.appendSlice(allocator, tail);
                                emit.reasoning = self.reasoning_out.items;
                            } else {
                                if (tail.len > 0) try self.trail_ws_buf.appendSlice(allocator, tail);
                                emit.reasoning = vis;
                            }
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
        self.trail_ws_buf.clearRetainingCapacity();
        if (self.router.inThink() and self.has_tools and self.reasoning_buf.items.len > 0 and !self.budget_exhausted) {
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
    closed: bool,
    in_think: bool,
};

/// Partition a finished token sequence into reasoning and content token ranges by driving
/// `AtomicThinkRouter` directly so streaming and non-streaming share one set of rules.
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

    var router = AtomicThinkRouter.init(ids, enable_thinking, prompt_opened_think);
    var r_start: usize = 0;
    var r_end: usize = 0;
    var saw_reasoning = false;
    var c_start: usize = slice.len;
    var first_hold: ?usize = null;

    for (slice, 0..) |tid, i| {
        const ws = if (router.phase == .undecided and enable_thinking)
            (if (is_ws) |pred| pred(ws_ctx, tid) else false)
        else
            false;
        switch (router.stepFlag(tid, ws)) {
            .hold_ws => {
                if (first_hold == null) first_hold = i;
            },
            .skip => {
                if (router.phase == .reasoning) first_hold = null;
            },
            .reasoning => {
                if (!saw_reasoning) {
                    r_start = i;
                    saw_reasoning = true;
                }
                r_end = i + 1;
            },
            .content => {
                c_start = first_hold orelse i;
                break;
            },
        }
    }
    if (c_start == slice.len and first_hold != null) c_start = first_hold.?;

    return .{
        .reasoning_start = r_start,
        .reasoning_end = r_end,
        .content_start = c_start,
        .content_end = slice.len,
        .closed = router.closed,
        .in_think = router.inThink(),
    };
}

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

    // Incomplete UTF-8 carry at token 0 prevents token 1 OPENER from opening thinking.
    var r4 = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER }, false, false);
    r4.noteCarryToken();
    try testing.expectEqual(AtomicRoute.content, r4.step(OPENER, "<think>"));
    try testing.expect(!r4.inThink());
}

test "AtomicStream: handles lead_ws, tool-markup trim, budget=0, trailing newline, and post-close closer" {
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
        // Trailing space after "Plan" is held until `<` / `/think> ok` confirms more reasoning follows.
        try testing.expectEqualStrings("Plan", (try s.step(a, 10, "\nPlan ")).reasoning);
        try testing.expectEqualStrings("", (try s.step(a, 11, "<")).reasoning);
        try testing.expectEqualStrings(" </think> ok", (try s.step(a, 12, "/think> ok")).reasoning);
        try testing.expectEqualStrings("", (try s.step(a, 13, "<tool_call>bad</tool_call>")).reasoning);
        const e_close = try s.step(a, CLOSER, "</think>");
        try testing.expect(e_close.thought_closed);
        try testing.expectEqualStrings("", e_close.reasoning);
        try testing.expectEqualStrings("Answer", (try s.step(a, 14, "Answer")).content);
    }

    // Leading whitespace prepended to content when no opener arrives.
    {
        var s = AtomicStream.init(ids, true, false, false, -1, false);
        defer s.deinit(a);
        try testing.expect((try s.step(a, 5, "  ")).held_ws);
        try testing.expectEqualStrings("  hi", (try s.step(a, 10, "hi")).content);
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
        try testing.expectEqualStrings("check", (try s.step(a, 10, "check ")).reasoning);
        try testing.expectEqualStrings("", (try s.step(a, 11, "<")).reasoning);
        const e3 = try s.step(a, CLOSER, "</think>");
        try testing.expect(e3.thought_closed);
        try testing.expectEqualStrings(" <", e3.reasoning);
    }

    // Trailing newline before closer is withheld so streamed deltas match trimmed final summary
    // across both buffered (Responses) and unbuffered (chat/messages) modes, while internal newlines stay.
    for ([_]bool{ false, true }) |keep_buf| {
        for ([_]bool{ false, true }) |has_tools| {
            var s = AtomicStream.init(ids, true, true, has_tools, -1, keep_buf);
            defer s.deinit(a);
            var deltas: std.ArrayList(u8) = .empty;
            defer deltas.deinit(a);
            for ([_]struct { u32, []const u8 }{
                .{ 10, "plan" },
                .{ 11, "\n" },
                .{ 12, "step 2" },
                .{ 11, "\n" },
                .{ CLOSER, "</think>" },
            }) |tok| {
                const em = try s.step(a, tok[0], tok[1]);
                try deltas.appendSlice(a, em.reasoning);
            }
            try testing.expectEqualStrings("plan\nstep 2", deltas.items);
            if (keep_buf) {
                try testing.expectEqualStrings(deltas.items, std.mem.trim(u8, s.reasoning_buf.items, "\n "));
            }
        }
    }

    // Post-close atomic closer inside content (quoted prose or tool argument) survives verbatim.
    {
        var s = AtomicStream.init(ids, true, true, true, -1, false);
        defer s.deinit(a);
        var c: std.ArrayList(u8) = .empty;
        defer c.deinit(a);
        for ([_]struct { u32, []const u8 }{
            .{ 10, "plan" },
            .{ CLOSER, "</think>" },
            .{ 11, "<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"" },
            .{ CLOSER, "</think>" },
            .{ 12, "\"}}</tool_call>" },
        }) |tok| {
            const em = try s.step(a, tok[0], tok[1]);
            try c.appendSlice(a, em.content);
        }
        try testing.expectEqualStrings("<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"</think>\"}}</tool_call>", c.items);
    }
}

test "splitAtomicTokens: shares AtomicThinkRouter rules and preserves post-close closers" {
    const ids = AtomicThink{ .opener = OPENER, .closer = CLOSER, .turn_end = TURN_END };
    const dummy: u8 = 0;

    const t1 = [_]u32{ 10, 11, 12, CLOSER, 13, 11, 14 };
    const s1 = splitAtomicTokens(&t1, ids, true, true, null, &dummy);
    try testing.expectEqual(@as(usize, 0), s1.reasoning_start);
    try testing.expectEqual(@as(usize, 3), s1.reasoning_end);
    try testing.expectEqual(@as(usize, 4), s1.content_start);
    try testing.expectEqual(@as(usize, 7), s1.content_end);
    try testing.expect(s1.closed);

    const t2 = [_]u32{ 10, 11, 12 };
    const s2 = splitAtomicTokens(&t2, ids, true, true, null, &dummy);
    try testing.expectEqual(@as(usize, 3), s2.reasoning_end);
    try testing.expectEqual(@as(usize, 3), s2.content_start);
    try testing.expect(s2.in_think);
    try testing.expect(!s2.closed);

    const t3 = [_]u32{ 20, OPENER, 21, CLOSER, 22, TURN_END };
    const s3 = splitAtomicTokens(&t3, ids, false, false, null, &dummy);
    try testing.expectEqual(@as(usize, 0), s3.reasoning_end);
    try testing.expectEqual(@as(usize, 0), s3.content_start);
    try testing.expectEqual(@as(usize, 5), s3.content_end);
    try testing.expect(!s3.closed);

    // Once the first CLOSER ends reasoning, subsequent CLOSER tokens stay in content verbatim; trailing TURN_END is trimmed.
    const t4 = [_]u32{ OPENER, 30, CLOSER, 31, CLOSER, 32, TURN_END };
    const s4 = splitAtomicTokens(&t4, ids, false, false, null, &dummy);
    try testing.expectEqual(@as(usize, 1), s4.reasoning_start);
    try testing.expectEqual(@as(usize, 2), s4.reasoning_end);
    try testing.expectEqual(@as(usize, 3), s4.content_start);
    try testing.expectEqual(@as(usize, 6), s4.content_end);
    try testing.expect(s4.closed);
}
