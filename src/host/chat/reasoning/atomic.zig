//! Token-ID-authoritative reasoning boundary routing for dialects with dedicated special tokens.
//!
//! When the tokenizer defines an atomic closer (e.g. Qwen4's `248069` for `</think>`), only that
//! token ID closes an open think block — ordinary BPE subwords spelling `</think>` stay prose.

const std = @import("std");
const testing = std.testing;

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

/// Single-pass per-token router shared by streaming surfaces when `AtomicThink.active()`.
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

test "AtomicThinkRouter: holds leading whitespace before optional opener when thinking=true and skips turn_end" {
    var r = AtomicThinkRouter.init(.{ .opener = OPENER, .closer = CLOSER, .turn_end = TURN_END }, true, false);
    try testing.expectEqual(AtomicRoute.hold_ws, r.step(5, "\n"));
    try testing.expectEqual(AtomicRoute.skip, r.step(OPENER, "<think>"));
    try testing.expectEqual(AtomicRoute.reasoning, r.step(30, "plan"));
    try testing.expectEqual(AtomicRoute.skip, r.step(CLOSER, "</think>"));
    try testing.expectEqual(AtomicRoute.content, r.step(31, "done"));
    try testing.expectEqual(AtomicRoute.skip, r.step(TURN_END, "<ctrl100>"));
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
