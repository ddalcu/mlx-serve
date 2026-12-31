//! Prompt-lookup drafts for the MTP round. When the last committed tokens plus
//! the round's first token occurred earlier in the prompt or output, the tokens
//! that followed make a draft with no head forward; `gate` decides when that
//! beats the MTP chain. Only committed tokens are indexed.

const std = @import("std");

pub const NGRAM: usize = 4;
/// Shorter context matches land too few drafts to pay for their verify.
pub const MIN_SUFFIX: u32 = 8;
/// Keeps an ordinary lookup's verify at S <= 8, inside the fused paths.
pub const MAX_DRAFT: u32 = 7;
/// S=16 verifies disproportionately slower than S=15.
pub const MAX_DRAFT_STRONG: u32 = 14;
/// A 16-token agreement already marks a quoted span; waiting for 32 spent the
/// quote's first rounds at the short cap.
pub const STRONG_SUFFIX: u32 = 16;
const SUFFIX_CAP: u32 = 64;
/// Longest copy a lookup drafts.
const MAX_COPY: usize = 16;
/// Earlier occurrences `matchBest` compares.
const CANDIDATES: u32 = 8;
/// Per-draft MTP head cost, in `verifyCost` units; lookup drafts are free.
const MTP_DRAFT_COST: f32 = 0.75;

/// Relative verify cost over `rows` positions: linear, with a step where verify
/// leaves the fused MoE rows and GDN recurSeq paths. Fitted on an M5 Ultra; the
/// gate uses it only where `Costs` has no measurement yet.
fn verifyCost(rows: u32) f32 {
    const r: f32 = @floatFromInt(rows);
    if (rows <= 8) return 11.4 + 2.6 * (r - 1);
    return 37.0 + 1.8 * (r - 9);
}

/// Fitted MTP round cost at `width` drafts, in `verifyCost` units.
fn mtpFitCost(width: u32) f32 {
    return verifyCost(width + 1) + MTP_DRAFT_COST * @as(f32, @floatFromInt(width));
}

/// Round ms measured on this machine and model (`round_cost.Table`), null until measured.
pub const Costs = struct {
    /// An MTP round at the chain's width.
    mtp_ms: ?f32 = null,
    /// A lookup round, by draft count.
    lookup_ms: [MAX_DRAFT_STRONG + 1]?f32 = @splat(null),
};

/// Accepted drafts per round, smoothed.
pub fn emaStep(ema: f32, accepted: u32) f32 {
    return 0.7 * ema + 0.3 * @as(f32, @floatFromInt(accepted));
}

/// Pulls the lookup EMA back toward its prior on MTP rounds, so lookups get retried.
pub fn driftStep(ema: f32) f32 {
    return 0.98 * ema + 0.02 * @as(f32, @floatFromInt(MAX_DRAFT));
}

pub const Match = struct {
    /// Borrowed from the index until its next lookup.
    draft: []const u32,
    /// Where the draft starts in the index.
    start: usize = 0,
    /// Tokens the two sites agree on going back, n-gram included. `matchBest` stops counting at `SUFFIX_CAP`; a passage
    /// counts on, replaced tokens included.
    suffix: u32,
};

/// The earlier passage a reply copies, followed past a single token the reply replaces, as a rename does.
const Passage = struct {
    /// Where in the index the reply's next token is expected. Null when it copies nothing.
    at: ?usize = null,
    suffix: u32 = 0,
    /// The last token that differed, until `SURE` after it agree: an insertion or a deletion does not get that far.
    changed: ?struct { old: u32, new: u32, agreed: u32 = 0 } = null,

    const SURE = 2;
    const Replaced = std.AutoHashMapUnmanaged(u32, u32);

    fn read(p: *const Passage, known: *const Replaced, old: u32) u32 {
        if (p.changed) |c| if (c.old == old) return c.new;
        return known.get(old) orelse old;
    }

    fn sure(p: *const Passage) bool {
        return if (p.changed) |c| c.agreed >= SURE else true;
    }

    /// The passage after the reply's token `id`.
    fn after(p: *const Passage, known: *const Replaced, toks: []const u32, id: u32) Passage {
        const at = p.at orelse return .{};
        if (at >= toks.len) return .{};
        const old = toks[at];
        var next: Passage = .{ .at = at + 1, .suffix = p.suffix + 1, .changed = p.changed };
        if (p.read(known, old) == id) {
            // The new token again where it always stood says nothing: after a deletion a run of it agrees too.
            if (next.changed) |*c| c.agreed += @intFromBool(old != c.new);
        } else {
            if (!p.sure()) return .{};
            // A replaced token that comes back as it was is known at once.
            next.changed = .{ .old = old, .new = id, .agreed = if (old == id) SURE else 0 };
        }
        return next;
    }
};

pub const Index = struct {
    allocator: std.mem.Allocator,
    toks: std.ArrayList(u32) = .empty,
    passage: Passage = .{},
    /// What the reply wrote in place of a token of the passages it copied.
    replaced: Passage.Replaced = .empty,
    copy: [MAX_COPY]u32 = undefined,
    /// n-gram -> position of the token after its latest occurrence.
    next: std.AutoHashMapUnmanaged(u128, u32) = .empty,
    /// Position of the token after an earlier occurrence of the same n-gram, by position of the later one.
    prev: std.ArrayList(u32) = .empty,

    pub fn init(allocator: std.mem.Allocator) Index {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Index) void {
        self.replaced.deinit(self.allocator);
        self.toks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
    }

    pub fn extend(self: *Index, ids: []const u32) !void {
        try self.toks.ensureUnusedCapacity(self.allocator, ids.len);
        for (ids) |id| {
            try self.follow(id);
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            if (n <= NGRAM) continue;
            const g = self.toks.items[n - 1 - NGRAM .. n - 1];
            const gop = try self.next.getOrPut(self.allocator, key(g[0], g[1], g[2], g[3]));
            try self.prev.resize(self.allocator, n);
            self.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else none;
            gop.value_ptr.* = @intCast(n - 1);
        }
    }

    fn follow(self: *Index, id: u32) !void {
        if (self.passage.at == null) return;
        self.passage = self.passage.after(&self.replaced, self.toks.items, id);
        const c = self.passage.changed orelse return;
        if (!self.passage.sure()) return;
        try self.replaced.put(self.allocator, c.old, c.new);
        self.passage.changed = null;
    }

    /// Whether the committed reply copies an earlier passage that goes on.
    pub fn copying(self: *const Index) bool {
        const at = self.passage.at orelse return false;
        return at < self.toks.items.len and self.passage.sure();
    }

    /// The reply's likely continuation after `t1` (not yet committed): that of the passage it copies, with the tokens it
    /// replaced there, or of an earlier occurrence that agrees `min_suffix` tokens back and is the passage from then on.
    /// Ask about the token that is committed next.
    pub fn copyAfter(self: *Index, t1: u32, max_draft: u32, min_suffix: u32) ?Match {
        const toks = self.toks.items;
        var p = self.passage.after(&self.replaced, toks, t1);
        if (p.at == null or p.at.? >= toks.len or !p.sure() or p.suffix < min_suffix) {
            const m = self.matchBest(t1, max_draft) orelse return null;
            if (m.suffix < min_suffix) return null;
            self.passage = .{ .at = m.start - 1, .suffix = m.suffix - 1 };
            p = self.passage.after(&self.replaced, toks, t1);
        }
        const from = toks[p.at.?..];
        const n = @min(from.len, max_draft, MAX_COPY);
        for (self.copy[0..n], from[0..n]) |*id, old| id.* = p.read(&self.replaced, old);
        return .{ .draft = self.copy[0..n], .start = p.at.?, .suffix = p.suffix };
    }

    const none: u32 = std.math.maxInt(u32);

    /// Continuation after an earlier occurrence of the last NGRAM-1 committed tokens plus `t1` (not yet committed). Of
    /// the last `CANDIDATES` the one that agrees furthest back wins, the latest among equals. An edit that left the
    /// latest occurrence on the wrong copy still finds the right one.
    pub fn matchBest(self: *const Index, t1: u32, max_draft: u32) ?Match {
        return self.matchIn(self.toks.items, t1, max_draft);
    }

    /// How far back the newest committed tokens agree with their best earlier occurrence (`matchBest` with the
    /// newest as `t1`): a copy is likely at the next round. 0 when there is none.
    pub fn tailAgreement(self: *const Index) u32 {
        const toks = self.toks.items;
        if (toks.len < NGRAM) return 0;
        const m = self.matchIn(toks[0 .. toks.len - 1], toks[toks.len - 1], 1) orelse return 0;
        return if (m.draft.len > 0) m.suffix else 0;
    }

    fn matchIn(self: *const Index, toks: []const u32, t1: u32, max_draft: u32) ?Match {
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        var p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        var best: ?Match = null;
        var seen: u32 = 0;
        while (seen < CANDIDATES) : (seen += 1) {
            const suffix = agreement(toks, p, t1);
            if (best == null or suffix > best.?.suffix) best = .{ .draft = toks[p..@min(p + max_draft, toks.len)], .start = p, .suffix = suffix };
            if (suffix >= SUFFIX_CAP or p >= self.prev.items.len or self.prev.items[p] == none) break;
            p = self.prev.items[p];
        }
        return best;
    }

    /// Tokens before `p` that agree with the committed tail (plus `t1`), capped.
    fn agreement(toks: []const u32, p: usize, t1: u32) u32 {
        var suffix: u32 = 0;
        var a: usize = p;
        var b: usize = toks.len + 1;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != (if (b == toks.len) t1 else toks[b])) break;
        }
        return suffix;
    }

    fn key(a: u32, b: u32, c: u32, d: u32) u128 {
        return (@as(u128, a) << 96) | (@as(u128, b) << 64) | (@as(u128, c) << 32) | d;
    }
};

/// Draft length for a match, or 0 to run MTP: sized to what lookups have been
/// landing, or to the cap right after one landed every draft (`streak`), and
/// taken only when it promises more tokens per cost than an MTP chain of
/// `mtp_width` drafts. Never past `remaining` or the draft itself.
pub fn gate(m: ?Match, remaining: u32, lookup_ema: f32, mtp_ema: f32, mtp_width: u32, streak: bool, costs: Costs) u32 {
    const got = m orelse return 0;
    if (got.suffix < MIN_SUFFIX) return 0;
    const cap = if (got.suffix >= STRONG_SUFFIX) MAX_DRAFT_STRONG else MAX_DRAFT;
    const sized: u32 = if (streak) cap else @as(u32, @intFromFloat(@ceil(@max(lookup_ema, 0)))) + 2;
    const k = @min(@min(cap, sized), @min(@as(u32, @intCast(got.draft.len)), remaining));
    if (k == 0) return 0;
    const kf: f32 = @floatFromInt(k);
    const lookup_fit = verifyCost(k + 1);
    const mtp_fit = mtpFitCost(mtp_width);
    // A measured side gives this machine's ms per fit unit; a side not yet measured is its fit in that unit.
    const unit: f32 = if (costs.mtp_ms) |ms| ms / mtp_fit else if (costs.lookup_ms[k]) |ms| ms / lookup_fit else 1;
    const lookup_cost = costs.lookup_ms[k] orelse lookup_fit * unit;
    const mtp_cost = costs.mtp_ms orelse mtp_fit * unit;
    const lookup_rate = ((if (streak) kf else @min(lookup_ema, kf)) + 1) / lookup_cost;
    return if (lookup_rate > (mtp_ema + 1) / mtp_cost) k else 0;
}

const testing = std.testing;

test "lookup: an earlier continuation, keyed on the tail plus t1, with how far back it agrees" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // Two earlier "1 2 3 4" sites; the later one agrees back through "0 11 12 13".
    try idx.extend(&.{ 1, 2, 3, 4, 10, 50, 0, 11, 12, 13, 1, 2, 3, 4, 77, 5 });
    try idx.extend(&.{ 60, 0, 11, 12, 13, 1, 2, 3 });
    const m = idx.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 77, 5, 60 }, m.draft);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    try testing.expect(idx.matchBest(9, 3) == null);
}

test "lookup gate: a 16-token agreement takes the strong cap" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(.{ .draft = &d, .suffix = 16 }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = 15 }, 100, 8.4, 4.6, 6, true, .{}));
}

test "lookup gate: short matches, weak lookups and exhausted budgets run MTP" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    try testing.expectEqual(@as(u32, 0), gate(.{ .draft = &d, .suffix = MIN_SUFFIX - 1 }, 100, 14, 0, 6, true, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 3.5, 4.6, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(ordinary, 100, 4.0, 5.3, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 0, 14, 0, 6, true, .{}));
}

test "lookup gate: a landing streak drafts to the cap; otherwise the draft tracks the EMA" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(strong, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = MIN_SUFFIX }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(@as(u32, 11), gate(strong, 100, 9.0, 1.0, 3, false, .{}));
    try testing.expectEqual(@as(u32, 5), gate(strong, 5, 9.0, 1.0, 3, true, .{}));
}

test "lookup gate: one measured side only sets the unit, so the answers match the cold gate" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    const cases = [_]struct { m: Match, le: f32, me: f32, w: u32, s: bool }{
        .{ .m = strong, .le = 3.5, .me = 4.6, .w = 6, .s = false },
        .{ .m = ordinary, .le = 4.0, .me = 5.3, .w = 6, .s = false },
        .{ .m = strong, .le = 9.0, .me = 1.0, .w = 3, .s = false },
        .{ .m = strong, .le = 8.4, .me = 4.6, .w = 6, .s = true },
    };
    for (cases) |c| {
        const cold = gate(c.m, 100, c.le, c.me, c.w, c.s, .{});
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, .{ .mtp_ms = 3.7 * mtpFitCost(c.w) }));
        var only_lookup = Costs{};
        for (&only_lookup.lookup_ms, 0..) |*ms, k| ms.* = 0.8 * verifyCost(@intCast(k + 1));
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, only_lookup));
    }
}

test "lookup gate: measured prices on both sides decide" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    // Cold, MTP wins (5 / 27.0 against 6.3 / 31.5); a lookup measured cheap on this chip wins.
    var cheap = Costs{ .mtp_ms = 31.5 };
    cheap.lookup_ms[6] = 20.0;
    try testing.expectEqual(@as(u32, 6), gate(ordinary, 100, 4.0, 5.3, 6, false, cheap));
    // Cold, lookup wins at 11 drafts; measured dear, MTP runs.
    var dear = Costs{ .mtp_ms = 21.45 };
    dear.lookup_ms[11] = 200.0;
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 9.0, 1.0, 3, false, dear));
}

test "lookup: matchBest takes the earlier occurrence that agrees further back over the latest one" {
    var ix = Index.init(testing.allocator);
    defer ix.deinit();
    try ix.extend(&.{ 9, 9, 9, 1, 2, 3, 4, 50, 51, 52, 53, 54, 7, 1, 2, 3, 4, 60, 61, 70, 9, 9, 9, 1, 2, 3 });
    const best = ix.matchBest(4, 4).?;
    try testing.expectEqual(@as(u32, 50), best.draft[0]);
    try testing.expectEqual(@as(u32, 7), best.suffix);
    // Alone, or with the latest already best, it is the latest.
    var one = Index.init(testing.allocator);
    defer one.deinit();
    try one.extend(&.{ 1, 2, 3, 4, 5, 6, 1, 2, 3 });
    try testing.expectEqual(@as(u32, 5), one.matchBest(4, 3).?.draft[0]);
}

test "lookup: the committed tail's agreement with an earlier occurrence that goes on, 0 for a tail seen once" {
    var idx = Index.init(std.testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u32, 0), idx.tailAgreement());
    try idx.extend(&.{ 0, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(u32, 4), idx.tailAgreement());
    try idx.extend(&.{7});
    try std.testing.expectEqual(@as(u32, 5), idx.tailAgreement());
}

/// The four tokens `idx` expects after `t1`, or none.
fn expectCopy(idx: *Index, t1: u32, want: []const u32) !void {
    const m = idx.copyAfter(t1, 4, MIN_SUFFIX);
    try testing.expectEqualSlices(u32, want, if (m) |x| x.draft else &.{});
}

/// An index of `10..17`, `passage` and `10..16`: a reply about to write 17 copies `passage`.
fn quoting(passage: []const u32) !Index {
    var idx: Index = .init(testing.allocator);
    errdefer idx.deinit();
    const quote = [MIN_SUFFIX]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    try idx.extend(&quote);
    try idx.extend(passage);
    try idx.extend(quote[0 .. quote.len - 1]);
    return idx;
}

test "lookup copy: a replaced token is learned from two that agree, used from then on, dropped when the old one returns" {
    var idx = try quoting(&.{ 1, 7, 2, 3, 7, 4, 7, 5, 7, 6, 8, 9 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 1, 7, 2, 3 });
    try idx.extend(&.{ 17, 1 });
    try expectCopy(&idx, 70, &.{});
    try idx.extend(&.{70});
    try expectCopy(&idx, 2, &.{});
    try testing.expect(!idx.copying());
    try idx.extend(&.{2});
    try expectCopy(&idx, 3, &.{ 70, 4, 70, 5 });
    // A round may ask twice.
    try expectCopy(&idx, 3, &.{ 70, 4, 70, 5 });
    try idx.extend(&.{ 3, 70, 4 });
    try testing.expect(idx.copying());
    try expectCopy(&idx, 7, &.{ 5, 7, 6, 8 });
    try idx.extend(&.{ 7, 5 });
    try expectCopy(&idx, 7, &.{ 6, 8, 9, 10 });
}

test "lookup copy: the new token next to its second use counts as agreement" {
    var idx = try quoting(&.{ 7, 2, 7, 3, 7, 4 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 7, 2, 7, 3 });
    try idx.extend(&.{ 17, 70, 2 });
    try expectCopy(&idx, 70, &.{ 3, 70, 4, 10 });
}

test "lookup copy: a deletion before a run of one token teaches no replacement" {
    var idx = try quoting(&.{ 7, 2, 2, 2, 3, 4 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 7, 2, 2, 2 });
    try idx.extend(&.{ 17, 2, 2, 2, 3 });
    try testing.expectEqual(0, idx.replaced.count());
}

test "lookup copy: a passage found again drops a replacement its own token takes back" {
    var idx = try quoting(&.{ 7, 7, 1, 2 });
    defer idx.deinit();
    try idx.replaced.put(testing.allocator, 7, 70);
    try idx.extend(&.{17});
    try testing.expectEqualSlices(u32, &.{ 7, 1, 2, 10 }, idx.copyAfter(7, 4, MIN_SUFFIX).?.draft);
}

test "lookup copy: an insertion, a deletion and two changes in a row end the copy and teach nothing" {
    for ([_][3]u32{ .{ 99, 1, 2 }, .{ 2, 3, 4 }, .{ 98, 99, 3 } }) |reply| {
        var idx = try quoting(&.{ 1, 2, 3, 4, 5, 6 });
        defer idx.deinit();
        try expectCopy(&idx, 17, &.{ 1, 2, 3, 4 });
        try idx.extend(&.{17});
        try idx.extend(reply[0..2]);
        try expectCopy(&idx, reply[2], &.{});
        try testing.expect(idx.passage.at == null and idx.replaced.count() == 0);
    }
}

test "lookup copy: a followed passage agrees further back with each token" {
    var idx = try quoting(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    defer idx.deinit();
    try testing.expectEqual(MIN_SUFFIX, idx.copyAfter(17, 4, MIN_SUFFIX).?.suffix);
    try testing.expectEqual(null, idx.copyAfter(17, 4, MIN_SUFFIX + 1));
    // The replaced 1 is in the count, so no exact occurrence goes back that far.
    try idx.extend(&.{ 17, 91, 2, 3, 4, 5, 6 });
    try testing.expectEqual(null, idx.copyAfter(7, 4, STRONG_SUFFIX));
    try idx.extend(&.{7});
    try testing.expectEqual(STRONG_SUFFIX, idx.copyAfter(8, 4, STRONG_SUFFIX).?.suffix);
}
