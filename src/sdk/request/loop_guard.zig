//! Degenerate-loop detection: exact cycles, near-repeat tails and recurring spans.
const std = @import("std");
const testing = std.testing;
const lastSite = @import("../util/token_scan.zig").lastSite;


/// Max cycle length (in tokens) scanned by `isDegenerateTailLoop`, and how many
/// identical repetitions of that cycle count as "stuck". A real answer — prose,
/// code, a markdown table — essentially never repeats an identical ≤8-token
/// cycle 16 times in a row, so these won't fire on legitimate output, while a
/// model that has collapsed into spamming one short phrase is caught within a
/// few dozen tokens instead of running all the way to `max_tokens`.
pub const degenerate_loop_max_period: usize = 8;
pub const degenerate_loop_reps: usize = 16;
/// A short cycle must also cover this many tokens before it convicts: at
/// period 1 or 2, 16 reps is a digit row or a zeroed array, not a loop.
pub const degenerate_loop_min_span: usize = 128;
// Tier 2 ( shooter wrap-up class): a two-sentence cycle of ~58
// tokens repeated 26 times evaded the 8-token tier. Long periods demand
// fewer reps — 10 verbatim repetitions of a 9..64-token cycle is
// degeneration with overwhelming probability (identical long lines in real
// code repeat a handful of times, not ten).
pub const degenerate_loop_long_max_period: usize = 64;
pub const degenerate_loop_long_reps: usize = 10;
/// ..except when the "line" is a tile-map row (a 27B wrote ten
/// identical `"100000000000000000000001",` rows, a 28-token cycle, in an
/// honest map file). The long tier also demands this much cycling: 37 such
/// rows, or a 58-token sentence 18 times. A real loop still dies in ~13 s.
pub const degenerate_loop_long_min_span: usize = 1024;

// Tier 3 ( agent-traffic class): a restatement loop that VARIES its
// phrasing has no exact cycle at any period, so both tiers above are blind by
// construction. What it does have is a long stretch of output that recycles a
// tiny vocabulary and introduces almost no new n-grams.
//
// Everything about this tier is deliberately reluctant, because unlike the
// exact tiers it is a fuzzy judgement and a false cut truncates a real answer:
// the window is LONG (a legitimate repetitive passage — a table, a block of
// near-identical code, a list scaffold — is finite and ends well inside it),
// the two ratios must BOTH be low (either one alone convicts honest output —
// a numeric table has few distinct tokens, a repeated code scaffold has few
// distinct n-grams), and the window is longer than the exact tiers' reach so
// this tier only ever speaks about spans they have already declined.
pub const near_repeat_window: usize = 1024;
pub const near_repeat_ngram: usize = 4;
pub const near_repeat_max_ngram_ratio: f32 = 0.35;
pub const near_repeat_max_token_ratio: f32 = 0.12;
/// Third ratio: how much of the window's SECOND half is n-grams
/// its first half never had. Measured across both shapes at the shipped
/// window: restatement loops 0.019-0.022, healthy repetitive output
/// 0.298-0.827 (dense procedural scene code, a markdown table, the voxel
/// artifact that was wrongly cut). 0.10 sits ~4.5x above the loops and ~3x
/// below the closest healthy case.
pub const near_repeat_max_novelty: f32 = 0.10;

/// Open-addressed distinct-counter sized for one window. Stack-resident, so
/// the whole tier is allocation-free and runs in O(window) per decode tick.
fn DistinctSet(comptime cap: usize) type {
    return struct {
        const Self = @This();
        const empty_key: u64 = std.math.maxInt(u64);
        keys: [cap]u64 = @splat(empty_key),
        n: usize = 0,

        /// True when `key` is already present. Read-only; used to ask whether
        /// the window's second half is introducing anything its first half
        /// did not have.
        fn contains(self: *const Self, key: u64) bool {
            const k = if (key == empty_key) 0 else key;
            var i: usize = @intCast(std.hash.Wyhash.hash(0, std.mem.asBytes(&k)) % cap);
            while (true) {
                if (self.keys[i] == empty_key) return false;
                if (self.keys[i] == k) return true;
                i = (i + 1) % cap;
            }
        }

        /// True when `key` was not already present.
        fn insert(self: *Self, key: u64) bool {
            // maxInt is the empty sentinel; fold the one colliding key onto 0.
            const k = if (key == empty_key) 0 else key;
            var i: usize = @intCast(std.hash.Wyhash.hash(0, std.mem.asBytes(&k)) % cap);
            while (true) {
                if (self.keys[i] == empty_key) {
                    self.keys[i] = k;
                    self.n += 1;
                    return true;
                }
                if (self.keys[i] == k) return false;
                i = (i + 1) % cap;
            }
        }
    };
}

/// The three-ratio judgement over ONE window-sized span. Split out so the trim
/// search can slide the same window backwards without re-deriving the rule.
fn nearRepeatWindowIsDegenerate(window: []const u32) bool {
    // Load factor 0.5 keeps the linear probe short even when every entry is
    // distinct (the healthy case, which is also the hot one).
    var toks = DistinctSet(near_repeat_window * 2){};
    for (window) |t| _ = toks.insert(t);
    const token_ratio = @as(f32, @floatFromInt(toks.n)) / @as(f32, @floatFromInt(window.len));
    if (token_ratio > near_repeat_max_token_ratio) return false;

    var grams = DistinctSet(near_repeat_window * 2){};
    var i: usize = 0;
    while (i + near_repeat_ngram <= window.len) : (i += 1) {
        _ = grams.insert(gramHash(window[i .. i + near_repeat_ngram]));
    }
    const n_gram_positions = window.len - near_repeat_ngram + 1;
    const gram_ratio = @as(f32, @floatFromInt(grams.n)) / @as(f32, @floatFromInt(n_gram_positions));
    if (gram_ratio > near_repeat_max_ngram_ratio) return false;

    // Third ratio: is the window still PROGRESSING? Both ratios above are
    // properties of a vocabulary, and procedurally generated code has the same
    // vocabulary profile as a loop — a fixed call template plus a small colour
    // palette (a voxel scene cut at 16241 tokens, the user got
    // no file at all). What a loop does NOT do is keep introducing material:
    // measured, a restatement loop's second half brings 1.9-2.2% n-grams its
    // first half never had, while healthy repetitive output brings 29.8-82.7%.
    // Requiring all THREE keeps the tier's reluctance in the direction that
    // matters — a missed loop still ends at max_tokens, a false cut destroys
    // work that was going fine.
    return halfNovelty(window, near_repeat_ngram) <= near_repeat_max_novelty;
}

/// Share of the window's second-half distinct n-grams absent from its first
/// half. 1.0 when the second half has no n-grams at all (nothing new because
/// there is nothing) is the loop reading, so that case returns 0.
fn halfNovelty(window: []const u32, n: usize) f32 {
    var first_half = DistinctSet(near_repeat_window * 2){};
    const mid = window.len / 2;
    var fi: usize = 0;
    while (fi + n <= mid) : (fi += 1) {
        _ = first_half.insert(gramHash(window[fi .. fi + n]));
    }
    var second_half = DistinctSet(near_repeat_window * 2){};
    var novel: usize = 0;
    var distinct_second: usize = 0;
    var si: usize = mid;
    while (si + n <= window.len) : (si += 1) {
        const h = gramHash(window[si .. si + n]);
        if (!second_half.insert(h)) continue; // count each distinct gram once
        distinct_second += 1;
        if (!first_half.contains(h)) novel += 1;
    }
    if (distinct_second == 0) return 0;
    return @as(f32, @floatFromInt(novel)) / @as(f32, @floatFromInt(distinct_second));
}

// Tier 4: a long tail span recurring verbatim. It must carry a vocabulary, so
// identical rows of a low-entropy file never count.
pub const recurring_span_len: usize = 96;
pub const recurring_span_reps: usize = 12;
pub const recurring_span_min_distinct: usize = 24;

/// Where a recurring tail span begins its SECOND copy (one copy is kept), or null. Every tail end
/// among the `fresh` newest tokens is checked, at most one window of them per call.
fn recurringSpanStart(tokens: []const u32, fresh: usize) ?usize {
    const reach = @min(@max(fresh, 1), near_repeat_window);
    var end = tokens.len;
    while (end + reach > tokens.len and end >= near_repeat_min_span) : (end -= 1) {
        if (recurringSpanEndingAt(tokens[0..end])) |s| return s;
    }
    return null;
}

/// The copies must cover `near_repeat_min_span`: a file that repeats a block ends, a loop does not.
fn recurringSpanEndingAt(tokens: []const u32) ?usize {
    const L = recurring_span_len;
    const span = tokens[tokens.len - L ..];
    var distinct = DistinctSet(L * 2){};
    for (span) |t| _ = distinct.insert(t);
    if (distinct.n < recurring_span_min_distinct) return null;

    // The span is its own latest copy; the earlier ones, latest first, down to `floor`.
    const floor = tokens.len -| (near_repeat_window + near_repeat_max_lookback);
    var count: usize = 1;
    var first: usize = tokens.len - L;
    var second: usize = first;
    var hi = first - floor;
    while (lastSite(tokens[floor..], hi, span)) |s| : (hi = s) {
        count += 1;
        second = first;
        first = floor + s;
    }
    if (count < recurring_span_reps or tokens.len - first < near_repeat_min_span) return null;
    return second;
}

/// One hash for both the ratio pass and the novelty pass — two spellings of
/// this would silently compare different things.
fn gramHash(gram: []const u32) u64 {
    var h: u64 = 0;
    for (gram) |t| h = h *% 0x100000001b3 ^ t;
    return h;
}

/// Detect a NEAR-repeat tail loop: the last `near_repeat_window` tokens keep
/// restating the same thing in slightly different words. Pure; reads only the
/// tail, so cost is independent of total generated length.
pub fn isNearRepeatTailLoop(tokens: []const u32) bool {
    if (tokens.len < near_repeat_window) return false;
    return nearRepeatWindowIsDegenerate(tokens[tokens.len - near_repeat_window ..]);
}

/// How far back the near-repeat trim search steps, and how far it may reach.
/// The window is judged whole at each stop, so the set stays window-sized
/// however long the loop ran — sizing a set to the FULL span instead would
/// put tens of KB on the inference thread's stack.
pub const near_repeat_step: usize = 128;
/// A 27B wrote five 24x19 maps of identical rows in 2.8k tokens.
pub const near_repeat_min_span: usize = 4096;
pub const near_repeat_max_lookback: usize = 8192;

/// A convicted degenerate tail: which tier saw it, and where the degenerate
/// span BEGINS in the generated ids.
///
/// The start is what makes a loop cut recoverable. An agent client re-sends
/// the cut turn's content as history, the model reads its own loop back and
/// resumes it — five loop-stops in a row, each firing sooner than the last
/// (live, under pi). Emitting only the prefix means
/// the loop cannot round-trip into the next prompt.
pub const DegenerateTail = struct {
    tier: Tier,
    /// First index of the degenerate span; `tokens[0..start]` is what a
    /// client should be shown. For the exact tiers ONE copy of the cycle is
    /// deliberately kept — the truncated answer should still show what the
    /// model was doing when it got stuck, and one copy cannot sustain a loop.
    start: usize,

    pub const Tier = enum { exact_cycle, long_cycle, near_repeat, recurring_span };
};

/// The smallest period in `[min_period, max_period]` whose cycle repeats
/// `reps` times at the tail, or null. `isDegenerateTailLoopRange` is this
/// predicate — one implementation, so the detector and the trim can never
/// disagree about what was convicted.
fn exactCyclePeriod(tokens: []const u32, min_period: usize, max_period: usize, reps: usize, min_span: usize) ?usize {
    if (max_period == 0 or reps < 2) return null;
    var p: usize = @max(min_period, 1);
    while (p <= max_period) : (p += 1) {
        const span = @max(p * reps, min_span);
        if (tokens.len < span) continue;
        const tail = tokens[tokens.len - span ..];
        var periodic = true;
        var i: usize = p;
        while (i < tail.len) : (i += 1) {
            if (tail[i] != tail[i - p]) {
                periodic = false;
                break;
            }
        }
        if (periodic) return p;
    }
    return null;
}

/// Walk the period-`p` cycle backwards past the `reps` that convicted it: a
/// loop that ran 200 times must be trimmed at 200, not at the threshold.
fn trailingCycleStart(tokens: []const u32, p: usize) usize {
    var start = tokens.len - p;
    while (start >= p) {
        if (!std.mem.eql(u32, tokens[start - p .. start], tokens[start .. start + p])) break;
        start -= p;
    }
    return start; // first index of the FIRST copy of the cycle
}

/// Convict a degenerate tail and say where it starts. Tier order matches
/// `scheduler.loopStopReason`: the exact tiers speak first, and the fuzzy
/// near-repeat tier only ever judges spans they have already declined.
/// `fresh` is how many tokens were committed since the last call: a tick can commit several.
pub fn degenerateTail(tokens: []const u32, fresh: usize) ?DegenerateTail {
    if (exactCyclePeriod(tokens, 1, degenerate_loop_max_period, degenerate_loop_reps, degenerate_loop_min_span)) |p| {
        return .{ .tier = .exact_cycle, .start = trailingCycleStart(tokens, p) + p };
    }
    if (exactCyclePeriod(
        tokens,
        degenerate_loop_max_period + 1,
        degenerate_loop_long_max_period,
        degenerate_loop_long_reps,
        degenerate_loop_long_min_span,
    )) |p| {
        return .{ .tier = .long_cycle, .start = trailingCycleStart(tokens, p) + p };
    }
    if (nearRepeatStart(tokens)) |s| return .{ .tier = .near_repeat, .start = s };
    if (recurringSpanStart(tokens, fresh)) |s| return .{ .tier = .recurring_span, .start = s };
    return null;
}

/// The near-repeat tier's verdict: where the degenerate span starts, or null.
fn nearRepeatStart(tokens: []const u32) ?usize {
    if (tokens.len < near_repeat_window) return null;
    if (!nearRepeatWindowIsDegenerate(tokens[tokens.len - near_repeat_window ..])) return null;

    // Slide the window back while it keeps convicting. A restatement loop
    // that has run for 3000 tokens is degenerate for all 3000 — trimming only
    // the last window would hand the client the rest of the loop back.
    var start = tokens.len - near_repeat_window;
    const floor = if (tokens.len > near_repeat_window + near_repeat_max_lookback)
        tokens.len - near_repeat_window - near_repeat_max_lookback
    else
        0;
    while (start >= floor + near_repeat_step) {
        const cand = start - near_repeat_step;
        if (!nearRepeatWindowIsDegenerate(tokens[cand .. cand + near_repeat_window])) break;
        start = cand;
    }
    // A file of near-identical rows (a lazy tile map, a zero-heavy table)
    // reads as a loop under every content measure; what it does that a loop
    // never does is END. Convict only once the degenerate span has outrun any
    // such file — a real restatement loop is still cut at ~4k tokens instead
    // of max_tokens, and a false cut destroys work.
    if (tokens.len - start < near_repeat_min_span) return null;
    return start;
}

/// Detect a degenerate tail loop: the model is stuck emitting the same short
/// token cycle over and over. Returns true when the last `reps` repetitions of
/// some period-`p` cycle (1 ≤ p ≤ `max_period`) are byte-identical.
///
/// Motivation: Gemma 4 12B sometimes collapses after a large/confusing tool
/// result and spams the thinking opener `<|channel>thought` forever; with no
/// repeat penalty (the default) and a now-generous `max_tokens`, nothing else
/// stops it. The decode loop calls this each tick and cuts the slot short.
///
/// Pure and cheap: only the trailing `max_period * reps` ids are inspected, so
/// cost is independent of total generated length.
pub fn isDegenerateTailLoop(tokens: []const u32, max_period: usize, reps: usize) bool {
    return exactCyclePeriod(tokens, 1, max_period, reps, degenerate_loop_min_span) != null;
}

/// Range variant so a long-period tier can scan 9..64 without also lowering
/// the rep threshold for short cycles (a few "ha ha ha" reps stay legal).
pub fn isDegenerateTailLoopRange(tokens: []const u32, min_period: usize, max_period: usize, reps: usize) bool {
    return exactCyclePeriod(tokens, min_period, max_period, reps, 0) != null;
}

// ── tests ──


test "isDegenerateTailLoop catches a repeated channel-opener cycle" {
    const P = degenerate_loop_max_period;
    const R = degenerate_loop_reps;

    // Gemma 4 12B failure mode: the model spams the thinking opener
    // `<|channel>thought\n` — model that as a 3-token cycle. After enough
    // identical repetitions the tail is a pure period-3 loop → fire.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(testing.allocator);
        try ids.appendSlice(testing.allocator, &[_]u32{ 7, 8, 9 }); // some real prefix
        var k: usize = 0;
        while (k < degenerate_loop_min_span / 3 + 1) : (k += 1) {
            try ids.appendSlice(testing.allocator, &[_]u32{ 101, 102, 103 }); // <|channel>,thought,\n
        }
        try testing.expect(isDegenerateTailLoop(ids.items, P, R));
    }

    // A single token stuck on repeat (period 1) counts once it fills the span.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(testing.allocator);
        var k: usize = 0;
        while (k < degenerate_loop_min_span + 1) : (k += 1) try ids.append(testing.allocator, 42);
        try testing.expect(isDegenerateTailLoop(ids.items, P, R));
    }
}

test "degenerateTail: a short exact cycle convicts only past the minimum span" {
    const al = testing.allocator;
    // Live (pi, Qwen3.8 per-digit tokenizer): a 24-wide map wall
    // row "111111111111111111111111" is 24 identical tokens and was cut as a
    // period-1 loop mid-thought. Short cycles are common in honest code (digit
    // rows, zeroed arrays), so the bar is a SPAN of identical cycling, not a
    // rep count that period 1 reaches in a few dozen bytes.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    try ids.appendSlice(al, &[_]u32{ 7, 8, 9, 1 });
    for (0..24) |_| try ids.append(al, 16);
    try testing.expect(degenerateTail(ids.items, 1) == null);

    // A 32-element zeroed row: `0, 0, 0, ...` is a period-2 cycle of 64 tokens.
    var zeros = std.ArrayList(u32).empty;
    defer zeros.deinit(al);
    try zeros.appendSlice(al, &[_]u32{ 7, 8, 9, 1 });
    for (0..32) |_| try zeros.appendSlice(al, &[_]u32{ 15, 11 });
    try testing.expect(degenerateTail(zeros.items, 1) == null);

    // Stuck for real: one token past the span is a loop and trims to one copy.
    for (24..degenerate_loop_min_span) |_| try ids.append(al, 16);
    const d = degenerateTail(ids.items, 1) orelse return error.TestExpectedLoop;
    try testing.expectEqual(DegenerateTail.Tier.exact_cycle, d.tier);
    try testing.expectEqual(@as(usize, 5), d.start);
}

/// Build `n` tokens by cycling through `phrasings`, which share a vocabulary.
fn tVaried(al: std.mem.Allocator, phrasings: []const []const u32, n: usize) !std.ArrayList(u32) {
    var ids = std.ArrayList(u32).empty;
    var i: usize = 0;
    while (ids.items.len < n) : (i += 1) {
        try ids.appendSlice(al, phrasings[i % phrasings.len]);
    }
    return ids;
}

test "isNearRepeatTailLoop catches a VARIED-phrasing restatement loop" {
    // Live, under pi: the model restated the same
    // intent forever while varying the wording — "I need to break this down."
    // / "I need to break this." / "I need to break this down into pieces." —
    // so no exact cycle exists at ANY period and both exact tiers are blind by
    // construction. What IS invariant is that a long stretch of output recycles
    // a tiny vocabulary and introduces almost no new n-grams.
    const al = testing.allocator;
    const phrasings = [_][]const u32{
        &[_]u32{ 40, 41, 42, 43, 44, 45, 46 }, // I need to break this down .
        &[_]u32{ 40, 41, 42, 43, 44, 46 }, // I need to break this .
        &[_]u32{ 40, 41, 42, 43, 44, 45, 47, 48, 46 }, // ... down into pieces .
        &[_]u32{ 49, 40, 41, 42, 43, 44, 45, 46 }, // So I need to break this down .
        &[_]u32{ 40, 41, 42, 43, 44, 45, 50, 46 }, // ... down first .
        &[_]u32{ 51, 42, 43, 44, 45, 46 }, // Let me break this down .
    };
    var ids = try tVaried(al, &phrasings, near_repeat_window + 64);
    defer ids.deinit(al);
    try testing.expect(isNearRepeatTailLoop(ids.items));

    // Below the window the tier says nothing at all: it is a last-resort net
    // for output that has already run a long way, and a false cut truncates a
    // real answer. Short exact cycles remain tier 1/2's job.
    try testing.expect(!isNearRepeatTailLoop(ids.items[0 .. near_repeat_window - 1]));
}

test "isNearRepeatTailLoop leaves legitimately repetitive output alone" {
    const al = testing.allocator;

    // Healthy prose/code: a repeated scaffold, but every line introduces a new
    // identifier. Recycled STRUCTURE is normal; recycled VOCABULARY is not.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(al);
        var line: u32 = 0;
        while (ids.items.len < near_repeat_window + 64) : (line += 1) {
            try ids.appendSlice(al, &[_]u32{ 10, 11, 12 }); // `const x =`
            try ids.append(al, 1000 + line); // a fresh identifier
            try ids.appendSlice(al, &[_]u32{ 13, 14 }); // `;\n`
        }
        try testing.expect(!isNearRepeatTailLoop(ids.items));
    }

    // A numeric table: FEW distinct tokens (digits + separators, and this
    // family pre-tokenizes digits singly) but the 4-grams keep changing. The
    // two ratios have to be read together — either one alone convicts this.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(al);
        var seed: u32 = 12345;
        while (ids.items.len < near_repeat_window + 64) {
            try ids.append(al, 200); // '|'
            for (0..4) |_| {
                seed = seed *% 1664525 +% 1013904223;
                try ids.append(al, 100 + (seed >> 16) % 10); // a digit
            }
            try ids.appendSlice(al, &[_]u32{ 200, 201 }); // '|', '\n'
        }
        try testing.expect(!isNearRepeatTailLoop(ids.items));
    }

    // Fully novel output.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(al);
        for (0..near_repeat_window + 64) |i| try ids.append(al, @intCast(i));
        try testing.expect(!isNearRepeatTailLoop(ids.items));
    }
}

test "degenerateTail acquits a low-entropy STRUCTURED file that ends inside the span bar" {
    // Live under pi: a tool call rewriting five 24x19 tile maps of
    // '0'/'1' on a per-digit tokenizer was cut as a near-repeat loop at window
    // fill and the agent got an empty turn. Six distinct tokens and sixteen
    // possible 4-grams satisfy every content ratio by construction, and the
    // real 27B output (rows nearly all `100000000000000000000001`) is
    // indistinguishable from a loop by content. What such a file does, and a
    // loop never does, is END: the bar is the degenerate SPAN.
    const al = testing.allocator;
    const Shape = enum { bit_grid, lazy_map, hex_dump };
    for ([_]Shape{ .bit_grid, .lazy_map, .hex_dump }) |shape| {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(al);
        var seed: u32 = 777;
        var row: usize = 0;
        while (ids.items.len < 2800) : (row += 1) {
            try ids.append(al, 200); // '"'
            for (0..24) |col| {
                seed = seed *% 1664525 +% 1013904223;
                const r = seed >> 16;
                const tok: u32 = switch (shape) {
                    .bit_grid => if (col == 0 or col == 23 or row % 19 == 0) 101 else @as(u32, if (r % 10 < 3) 101 else 100),
                    .lazy_map => if (col == 0 or col == 23 or row % 19 == 0 or (row % 5 == 0 and col != 10)) 101 else 100,
                    .hex_dump => 100 + r % 16,
                };
                try ids.append(al, tok);
            }
            try ids.appendSlice(al, &[_]u32{ 200, 201, 202 }); // '"', ',', '\n'
        }
        try testing.expect(degenerateTail(ids.items, 1) == null);
    }
}

test "isDegenerateTailLoop does not fire on healthy or briefly-repeating output" {
    const P = degenerate_loop_max_period;
    const R = degenerate_loop_reps;

    // Strictly increasing ids — no cycle at all.
    {
        var ids: [200]u32 = undefined;
        for (&ids, 0..) |*v, i| v.* = @intCast(i);
        try testing.expect(!isDegenerateTailLoop(&ids, P, R));
    }
    // A short burst of repetition (well under R reps) must be left alone — a
    // model legitimately writing "ha ha ha" or a few identical list bullets.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(testing.allocator);
        try ids.appendSlice(testing.allocator, &[_]u32{ 1, 2, 3, 4, 5 });
        var k: usize = 0;
        while (k < R - 1) : (k += 1) try ids.appendSlice(testing.allocator, &[_]u32{ 50, 51 });
        try testing.expect(!isDegenerateTailLoop(ids.items, P, R));
    }
    // Periodic tail but with a longer period than we scan for → ignored.
    {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(testing.allocator);
        var k: usize = 0;
        var base: u32 = 0;
        while (k < R) : (k += 1) {
            // period = P + 3 (> max_period); never a pure short cycle.
            var j: u32 = 0;
            while (j < P + 3) : (j += 1) try ids.append(testing.allocator, base + j);
            base = 0; // same long block repeats, but its period exceeds the scan window
        }
        try testing.expect(!isDegenerateTailLoop(ids.items, P, R));
    }
    // Too few tokens to judge.
    try testing.expect(!isDegenerateTailLoop(&[_]u32{ 1, 1 }, P, R));
}

test "isNearRepeatTailLoop leaves PROCEDURAL code alone — it recycles a vocabulary while still progressing" {
    // A pi session was asked for an elaborate voxel scene and
    // the tier cut it at 16241 generated tokens, so the user got NO file at
    // all. The output was healthy — dense `fillBox(x,y,z, x,y,z, C.name);`
    // lines — but it is exactly the shape the first two ratios were built to
    // tolerate and cannot: a fixed template plus a small colour palette gives
    // a tiny distinct-token ratio, and the templated call shape keeps the
    // 4-gram ratio low too. Measured on the real artifact: 0.068 / 0.351
    // against bars of 0.12 / 0.35 — it cleared conviction by 0.001, and the
    // generation's own tail did not.
    //
    // What separates it from a loop is PROGRESS: every line carries new
    // coordinates, so the window's second half keeps introducing n-grams the
    // first half never had (0.298-0.632 measured, against 0.019-0.022 for the
    // restatement loops this tier exists for).
    // Shape taken from the measured artifact, not invented: a CONTIGUOUS run
    // of template tokens (`\n  fillBox(`, `, C.`, `);`) followed by the
    // varying coordinates. The contiguity is what makes it convict — most
    // 4-gram windows sit entirely inside the fixed run and repeat every line.
    // This fixture scores 0.033 / 0.316 against bars of 0.12 / 0.35.
    const al = testing.allocator;
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    var rng: u32 = 99;
    while (ids.items.len < near_repeat_window * 2) {
        var f: u32 = 0;
        while (f < 14) : (f += 1) try ids.append(al, 500 + f);
        var v: usize = 0;
        while (v < 4) : (v += 1) {
            rng = rng *% 1664525 +% 1013904223;
            try ids.append(al, 600 + (rng >> 16) % 19); // a fresh coordinate
            try ids.append(al, 499); // separator
        }
    }
    try testing.expect(!isNearRepeatTailLoop(ids.items));
    try testing.expect(degenerateTail(ids.items, 1) == null);
}

test "degenerateTail: the exact tier reports its tier and keeps ONE cycle" {
    const al = testing.allocator;
    // Identical 3-token cycles past the span bar after a real prefix. The cut
    // is a truncation, so what is emitted should still SHOW what the model got
    // stuck on — one copy of the cycle survives, the rest do not.
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    try ids.appendSlice(al, &[_]u32{ 7, 8, 9, 10 });
    var k: usize = 0;
    while (k < degenerate_loop_min_span / 3 + 1) : (k += 1) try ids.appendSlice(al, &[_]u32{ 101, 102, 103 });

    const d = degenerateTail(ids.items, 1) orelse return error.TestExpectedLoop;
    try testing.expectEqual(DegenerateTail.Tier.exact_cycle, d.tier);
    // 4 prefix + 1 kept cycle = 7 tokens survive.
    try testing.expectEqual(@as(usize, 7), d.start);
    // What survives is the honest prefix plus exactly one cycle.
    try testing.expectEqualSlices(u32, &[_]u32{ 7, 8, 9, 10, 101, 102, 103 }, ids.items[0..d.start]);
}

test "degenerateTail: the trim start walks back PAST the near-repeat window" {
    const al = testing.allocator;
    // The near-repeat tier judges the last 1024 tokens, but a restatement
    // loop that has been running for 3000 tokens is degenerate for all 3000.
    // Trimming only the window would hand the client the other ~2000 back,
    // which is the whole failure this exists to stop.
    const phrasings = [_][]const u32{
        &[_]u32{ 1, 2, 3, 4, 5 },
        &[_]u32{ 1, 2, 3, 5, 4 },
        &[_]u32{ 1, 2, 4, 3, 5 },
    };
    var honest = std.ArrayList(u32).empty;
    defer honest.deinit(al);
    var i: u32 = 0;
    while (i < 900) : (i += 1) try honest.append(al, 1000 + i); // all distinct = healthy

    // Pick phrasings pseudo-randomly: a deterministic rotation would be an
    // exact cycle and the long-period tier would convict it first, which is
    // not the tier under test.
    var loop = std.ArrayList(u32).empty;
    defer loop.deinit(al);
    var rng: u32 = 12345;
    while (loop.items.len < near_repeat_min_span + 1000) {
        rng = rng *% 1664525 +% 1013904223;
        try loop.appendSlice(al, phrasings[(rng >> 16) % phrasings.len]);
    }

    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    try ids.appendSlice(al, honest.items);
    try ids.appendSlice(al, loop.items);

    const d = degenerateTail(ids.items, 1) orelse return error.TestExpectedLoop;
    try testing.expectEqual(DegenerateTail.Tier.near_repeat, d.tier);
    // Well past the single window, and never into the healthy prefix.
    try testing.expect(d.start < ids.items.len - near_repeat_window);
    try testing.expect(d.start >= honest.items.len - near_repeat_step);
}

test "degenerateTail: healthy output is never convicted, so nothing is trimmed" {
    var ids: [4000]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i);
    try testing.expect(degenerateTail(&ids, 1) == null);
}

test "degenerateTail: the long-period tier keeps one copy of its sentence cycle" {
    const al = testing.allocator;
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    try ids.appendSlice(al, &[_]u32{ 1, 2 });
    var cycle: [40]u32 = undefined;
    for (&cycle, 0..) |*v, i| v.* = @intCast(500 + i);
    var k: usize = 0;
    while (k < degenerate_loop_long_min_span / cycle.len + 1) : (k += 1) try ids.appendSlice(al, &cycle);

    const d = degenerateTail(ids.items, 1) orelse return error.TestExpectedLoop;
    try testing.expectEqual(DegenerateTail.Tier.long_cycle, d.tier);
    try testing.expectEqual(@as(usize, 2 + cycle.len), d.start);
}

/// A restatement loop: a fixed ~130-token head, then a tail reworded on every copy.
/// Tail lengths step by 8, so a 97-token head makes every copy a multiple of 8 long.
fn tFixedHeadLoop(al: std.mem.Allocator, ids: *std.ArrayList(u32), n: usize, head_len: usize, first_tail: *usize) !void {
    var rng: u32 = 4242;
    var copies: usize = 0;
    while (ids.items.len < n) : (copies += 1) {
        for (0..head_len) |i| try ids.append(al, 2000 + @as(u32, @intCast((i * 7) % 60)));
        rng = rng *% 1664525 +% 1013904223;
        const tail_len = 23 + 8 * ((rng >> 16) % 12);
        if (copies == 0) first_tail.* = tail_len;
        for (0..tail_len) |_| {
            rng = rng *% 1664525 +% 1013904223;
            try ids.append(al, 3000 + (rng >> 16) % 400);
        }
    }
}

test "degenerateTail: a fixed head with a reworded tail convicts once its copies cover the span bar" {
    const al = testing.allocator;
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    for (0..300) |i| try ids.append(al, @intCast(i)); // an honest prefix
    var first_tail: usize = 0;
    try tFixedHeadLoop(al, &ids, near_repeat_min_span + 900, 130, &first_tail);
    // The tails keep every ratio of the near-repeat tier in the healthy band.
    try testing.expect(nearRepeatStart(ids.items) == null);

    // Inside the span bar the copies are still a passage a file could hold.
    var n: usize = 0;
    while (n < 300 + near_repeat_min_span - recurring_span_len) : (n += 1) {
        try testing.expect(degenerateTail(ids.items[0..n], 1) == null);
    }
    // Past it, convicted at the first tick the tail is the head; one head and its tail survive.
    while (n <= ids.items.len) : (n += 1) if (degenerateTail(ids.items[0..n], 1)) |d| {
        try testing.expectEqual(DegenerateTail.Tier.recurring_span, d.tier);
        try testing.expectEqual(300 + 130 + first_tail, d.start);
        return;
    };
    return error.TestExpectedLoop;
}

test "degenerateTail: a fixed head convicts when each tick commits several tokens" {
    // An MTP or DFlash tick commits several tokens; the guard runs once per tick.
    const al = testing.allocator;
    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(al);
    var first_tail: usize = 0;
    try tFixedHeadLoop(al, &ids, near_repeat_min_span + 2000, recurring_span_len + 1, &first_tail);
    for (0..8) |phase| {
        var n: usize = phase + 1;
        const convicted = while (n <= ids.items.len) : (n += 8) {
            if (degenerateTail(ids.items[0..n], 8)) |d| break d.tier == .recurring_span;
        } else false;
        try testing.expect(convicted);
    }
}

test "degenerateTail: a recurring block acquits below the rep bar, under the span bar, or without a vocabulary" {
    const al = testing.allocator;
    var block: [120]u32 = undefined;
    for (&block, 0..) |*v, i| v.* = 5000 + @as(u32, @intCast(i));
    const Shape = enum { few_copies, short_burst, lazy_rows };
    for ([_]Shape{ .few_copies, .short_burst, .lazy_rows }) |shape| {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(al);
        var fresh: u32 = 10_000;
        var copies: usize = 0;
        while (ids.items.len < near_repeat_min_span + 3000) {
            switch (shape) {
                // A boilerplate block between functions, one copy short of the bar.
                .few_copies => {
                    if (copies < recurring_span_reps - 1) try ids.appendSlice(al, &block);
                    copies += 1;
                    for (0..500) |_| {
                        fresh += 1;
                        try ids.append(al, fresh);
                    }
                },
                // Many copies, then the output moves on: they never cover the span bar.
                .short_burst => {
                    if (copies < 2 * recurring_span_reps) try ids.appendSlice(al, &block);
                    copies += 1;
                    for (0..20) |_| {
                        fresh += 1;
                        try ids.append(al, fresh);
                    }
                },
                // Identical rows of a two-symbol map: every span recurs, none has a vocabulary.
                .lazy_rows => {
                    try ids.append(al, 200);
                    for (0..24) |col| try ids.append(al, if (col == 0 or col == 23) 101 else 100);
                },
            }
        }
        var n: usize = near_repeat_min_span;
        while (n <= ids.items.len) : (n += 1) try testing.expect(recurringSpanStart(ids.items[0..n], 1) == null);
    }
}

test "recurringSpanEndingAt: the vector search equals the scalar scan" {
    const ref = struct {
        fn ending(tokens: []const u32) ?usize {
            const L = recurring_span_len;
            const span = tokens[tokens.len - L ..];
            var distinct = DistinctSet(L * 2){};
            for (span) |t| _ = distinct.insert(t);
            if (distinct.n < recurring_span_min_distinct) return null;
            const floor = tokens.len -| (near_repeat_window + near_repeat_max_lookback);
            var count: usize = 0;
            var first: usize = tokens.len - L;
            var second: usize = first;
            var i: usize = tokens.len - L + 1;
            while (i > floor) {
                i -= 1;
                if (tokens[i] != span[0] or !std.mem.eql(u32, tokens[i .. i + L], span)) continue;
                count += 1;
                second = first;
                first = i;
            }
            if (count < recurring_span_reps or tokens.len - first < near_repeat_min_span) return null;
            return second;
        }
    };
    var prng = std.Random.DefaultPrng.init(0x100f);
    const r = prng.random();
    const buf = try testing.allocator.alloc(u32, 12_000);
    defer testing.allocator.free(buf);
    var convicted: usize = 0;
    for (0..300) |round| {
        const n = r.intRangeAtMost(usize, near_repeat_min_span, buf.len);
        const t = buf[0..n];
        for (t) |*x| x.* = r.uintLessThan(u32, if (round % 4 == 0) 30 else 5000);
        // a 96-token block (some tokens shared with the noise) copied 0..20 times, the last copy ending the stream
        var block: [recurring_span_len]u32 = undefined;
        for (&block) |*x| x.* = r.uintLessThan(u32, if (round % 3 == 0) 20 else 400);
        const copies = r.uintAtMost(usize, 20);
        for (0..copies) |k| {
            const at = if (k == 0) n - block.len else r.uintLessThan(usize, n - 2 * block.len);
            @memcpy(t[at..][0..block.len], &block);
        }
        if (round % 5 == 0) for (t, 0..) |*x, i| { // dense periodic copies, past the floor too
            x.* = block[i % block.len];
        };
        const want = ref.ending(t);
        try testing.expectEqual(want, recurringSpanEndingAt(t));
        if (want != null) convicted += 1;
    }
    try testing.expect(convicted > 20);
}
