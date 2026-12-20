//! Forced decode tails: the reasoning-budget bound (ThinkBound) and tool_choice enforcement (ToolForce).
const std = @import("std");
const testing = std.testing;


/// A thinking budget enforced while decoding: once `budget` tokens have been
/// generated inside the think block, `forced` (an early-stop sentence, the
/// pack's atomic closer, a separator) is committed through the model and the
/// answer follows. Markers are single token ids, so only packs whose think
/// tags are atomic tokens can be bound; `observe` walks the generated ids
/// incrementally and `due` asks whether the tail is an open block at budget.
pub const ThinkBound = struct {
    budget: u32,
    opener_id: ?u32,
    closer_id: u32,
    forced: []const u32,
    in_think: bool,
    /// A channel opener that also starts the answer (Gemma 4's `<|channel>`) opens the thought only when this
    /// token follows it (`thought`); null = the opener alone opens it.
    opener_next: ?u32 = null,
    count: u32 = 0,
    cursor: usize = 0,
    fired: bool = false,
    opener_seen: bool = false,

    const StepKind = enum { unchanged, opened, closed, pending_opener };

    fn stepPhase(self: *const ThinkBound, in_think: *bool, opener_seen: *bool, id: u32) StepKind {
        const after_opener = opener_seen.*;
        opener_seen.* = false;
        if (id == self.closer_id) {
            in_think.* = false;
            return .closed;
        } else if (self.fired and !in_think.*) {
            return .unchanged;
        } else if (after_opener and id == self.opener_next.?) {
            in_think.* = true;
            return .opened;
        } else if (self.opener_id != null and id == self.opener_id.?) {
            if (self.opener_next == null) {
                in_think.* = true;
                return .opened;
            }
            opener_seen.* = true;
            return .pending_opener;
        }
        return .unchanged;
    }

    pub fn observe(self: *ThinkBound, ids: []const u32) void {
        while (self.cursor < ids.len) : (self.cursor += 1) {
            switch (self.stepPhase(&self.in_think, &self.opener_seen, ids[self.cursor])) {
                .opened => self.count = 0,
                .unchanged => if (self.in_think) {
                    self.count += 1;
                },
                .closed, .pending_opener => {},
            }
        }
    }

    /// Whether tokens predicted after `pending` (already chosen as the next input, not yet in `generated_ids`)
    /// fall inside an open think block.
    pub fn inThinkAfter(self: *const ThinkBound, pending: ?u32) bool {
        var in_t = self.in_think;
        var seen = self.opener_seen;
        if (pending) |id| _ = self.stepPhase(&in_t, &seen, id);
        return in_t;
    }

    /// First index in `drafts` that flips `in_think` relative to the phase after `pending`, or null.
    pub fn phaseChangeIndex(self: *const ThinkBound, pending: ?u32, drafts: []const u32) ?usize {
        var in_t = self.in_think;
        var seen = self.opener_seen;
        if (pending) |id| _ = self.stepPhase(&in_t, &seen, id);
        const start_in = in_t;
        for (drafts, 0..) |id, idx| {
            _ = self.stepPhase(&in_t, &seen, id);
            if (in_t != start_in) return idx;
        }
        return null;
    }

    /// Single token ID that flips `in_think` on the very next token, or null if no single token can.
    pub fn flipTriggerId(self: *const ThinkBound) ?u32 {
        if (self.in_think) return self.closer_id;
        if (self.fired) return null;
        if (self.opener_seen) return self.opener_next;
        if (self.opener_next == null) return self.opener_id;
        return null;
    }

    pub fn due(self: *const ThinkBound) bool {
        return !self.fired and self.in_think and self.count >= self.budget;
    }
};

/// `tool_choice` that obliges a call: the family's tool-call opener is
/// committed once the think block closes, or at once when none is open. A
/// thought still open with a quarter of `max_tokens` left is closed for it, so
/// the call fits. `forced` = closer, separator, opener; `opener_at` indexes the opener.
pub const ToolForce = struct {
    closer_id: ?u32,
    forced: []const u32,
    opener_at: usize,
    in_think: bool,
    cursor: usize = 0,
    fired: bool = false,

    pub const Due = struct { tokens: []const u32, closes_thought: bool };

    /// The tokens to commit now, or null.
    pub fn due(self: *ToolForce, ids: []const u32, completion_tokens: u32, max_tokens: u32) ?Due {
        if (self.fired) return null;
        while (self.in_think and self.cursor < ids.len) : (self.cursor += 1) {
            if (ids[self.cursor] == self.closer_id) self.in_think = false;
        }
        if (!self.in_think) return .{ .tokens = self.forced[self.opener_at..], .closes_thought = false };
        if (completion_tokens +| max_tokens / 4 >= max_tokens) return .{ .tokens = self.forced, .closes_thought = true };
        return null;
    }
};

// ── tests ──


test "ToolForce: the opener after the thought closes, the closer too at the deadline, never twice" {
    const CLOSE: u32 = 11;
    const forced = [_]u32{ CLOSE, 20, 40, 41 }; // closer, separator, opener
    var tf = ToolForce{ .closer_id = CLOSE, .forced = &forced, .opener_at = 2, .in_think = true };
    try testing.expect(tf.due(&[_]u32{ 6, 7 }, 2, 100) == null);
    const after = tf.due(&[_]u32{ 6, 7, CLOSE }, 3, 100).?;
    try testing.expectEqualSlices(u32, &[_]u32{ 40, 41 }, after.tokens);
    try testing.expect(!after.closes_thought);
    tf.fired = true;
    try testing.expect(tf.due(&[_]u32{ 6, 7, CLOSE, 40 }, 4, 100) == null);

    // Still thinking with a quarter of max_tokens left: close it and call.
    var late = ToolForce{ .closer_id = CLOSE, .forced = &forced, .opener_at = 2, .in_think = true };
    try testing.expect(late.due(&[_]u32{6}, 74, 100) == null);
    const closing = late.due(&[_]u32{6}, 75, 100).?;
    try testing.expectEqualSlices(u32, &forced, closing.tokens);
    try testing.expect(closing.closes_thought);

    var open = ToolForce{ .closer_id = null, .forced = forced[2..], .opener_at = 0, .in_think = false };
    try testing.expectEqualSlices(u32, &[_]u32{ 40, 41 }, open.due(&[_]u32{}, 0, 100).?.tokens);
}

test "ThinkBound: a channel opener opens the thought only with its confirming token" {
    const CH: u32 = 100;
    const CLOSE: u32 = 101;
    const THOUGHT: u32 = 45518;
    const forced = [_]u32{ 30, CLOSE, 32 };
    var tb = ThinkBound{ .budget = 3, .opener_id = CH, .opener_next = THOUGHT, .closer_id = CLOSE, .forced = &forced, .in_think = false };

    // `<|channel>thought` opens it, and the budget counts from there.
    tb.observe(&[_]u32{ CH, THOUGHT, 1, 2 });
    try testing.expect(!tb.due());
    tb.observe(&[_]u32{ CH, THOUGHT, 1, 2, 3 });
    try testing.expect(tb.due());

    // After the thought closed, the answer's own `<|channel>` header never reopens it.
    var answer = ThinkBound{ .budget = 3, .opener_id = CH, .opener_next = THOUGHT, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    answer.observe(&[_]u32{ CH, THOUGHT, 1, CLOSE, CH, 10, 1, 2, 3, 4, 5, 6 });
    try testing.expect(!answer.in_think);
    try testing.expect(!answer.due());
}

test "ThinkBound: counts only tokens inside the think block and fires at the budget" {
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, 31, CLOSE, 32 };
    var tb = ThinkBound{ .budget = 3, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = false };

    // Content before any opener never counts.
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5 });
    try testing.expect(!tb.due());

    // Opened by the model: the budget counts from the opener.
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5, OPEN, 6, 7 });
    try testing.expect(!tb.due());
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5, OPEN, 6, 7, 8 });
    try testing.expect(tb.due());

    // A model that closed on its own is never forced.
    var closed = ThinkBound{ .budget = 3, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    closed.observe(&[_]u32{ 6, 7, CLOSE, 8, 9, 10, 11 });
    try testing.expect(!closed.due());

    // Prompt-opened: the count starts at token 0 and the forced closer ends it.
    var po = ThinkBound{ .budget = 2, .opener_id = null, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    po.observe(&[_]u32{ 6, 7 });
    try testing.expect(po.due());
    po.fired = true;
    po.observe(&[_]u32{ 6, 7, 30, 31, CLOSE, 32, 40 });
    try testing.expect(!po.in_think);
    try testing.expect(!po.due());
}

test "ThinkBound: inThinkAfter and phaseChangeIndex track bare and two-token phase transitions" {
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ CLOSE };
    var bare = ThinkBound{ .budget = 100, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    try testing.expect(bare.inThinkAfter(null));
    try testing.expect(bare.inThinkAfter(5));
    try testing.expect(!bare.inThinkAfter(CLOSE));
    try testing.expectEqual(@as(?usize, 1), bare.phaseChangeIndex(5, &.{ 6, CLOSE, 7, 8 }));
    // Once `pending` itself closes thinking, answer drafts after it stay in the answer phase.
    try testing.expectEqual(@as(?usize, null), bare.phaseChangeIndex(CLOSE, &.{ 7, 8 }));
    try testing.expectEqual(@as(?usize, 0), bare.phaseChangeIndex(CLOSE, &.{ OPEN, 9 }));

    const CH: u32 = 100;
    const THOUGHT: u32 = 45518;
    var gemma = ThinkBound{ .budget = 100, .opener_id = CH, .opener_next = THOUGHT, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    try testing.expectEqual(@as(?usize, 1), gemma.phaseChangeIndex(5, &.{ CH, THOUGHT, 7 }));
    gemma.observe(&.{ 5, CH });
    try testing.expect(!gemma.inThinkAfter(null));
    try testing.expect(gemma.inThinkAfter(THOUGHT));
    try testing.expect(!gemma.inThinkAfter(9));
    try testing.expectEqual(@as(?u32, CLOSE), bare.flipTriggerId());
    bare.in_think = false;
    try testing.expectEqual(@as(?u32, OPEN), bare.flipTriggerId());
    try testing.expectEqual(@as(?u32, THOUGHT), gemma.flipTriggerId());
    gemma.opener_seen = false;
    try testing.expectEqual(@as(?u32, null), gemma.flipTriggerId());
}

test "ThinkBound: once fired and closed, a later opener never reopens thinking" {
    // Budget enforcement closes thinking permanently so temperature and phase tracking stay in the answer phase.
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, CLOSE, 32 };
    var tb = ThinkBound{ .budget = 2, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    tb.observe(&.{ OPEN, 1, 2 });
    try testing.expect(tb.due());
    tb.fired = true;
    tb.observe(&.{ OPEN, 1, 2, 30, CLOSE, 32, OPEN, 3, 4 });
    try testing.expect(!tb.in_think);
    try testing.expect(!tb.due());
    try testing.expect(!tb.inThinkAfter(OPEN));
    try testing.expectEqual(@as(?usize, null), tb.phaseChangeIndex(null, &.{ OPEN, 5 }));
    try testing.expectEqual(@as(?u32, null), tb.flipTriggerId());

    const CH: u32 = 100;
    const THOUGHT: u32 = 45518;
    var gemma = ThinkBound{ .budget = 1, .opener_id = CH, .opener_next = THOUGHT, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    gemma.observe(&.{ CH, THOUGHT, 1 });
    try testing.expect(gemma.due());
    gemma.fired = true;
    gemma.observe(&.{ CH, THOUGHT, 1, 30, CLOSE, CH, THOUGHT, 2 });
    try testing.expect(!gemma.in_think);
    try testing.expect(!gemma.inThinkAfter(THOUGHT));
    try testing.expectEqual(@as(?u32, null), gemma.flipTriggerId());
}
