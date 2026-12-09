//! DFlash round policy for a sparse target, where a verify row is NOT free (GLM-5.3-Flash: every
//! extra row routes to more distinct experts). Pure data, no MLX: the generator feeds it each
//! round and reads the next decision back.
//!
//! A round drafts once, then verifies the first R rows (t1 and R - 1 drafts). R maximizes
//! emitted tokens per ms under (a) a per-position acceptance probability calibrated online
//! from the drafter's confidence and (b) the cost of an R-row verify. R = 1 is a plain round.
//! When drafts keep failing to pay for their own forward, drafting is skipped with a probe backoff.
const std = @import("std");

const spec_rounds = @import("../../../../sdk/spec/rounds.zig");

pub const MAX_ROWS = spec_rounds.MAX_ROWS;
pub const MAX_DRAFTS = spec_rounds.MAX_DRAFTS;
pub const Costs = spec_rounds.Costs;
pub const Choice = spec_rounds.Choice;
pub const chooseRows = spec_rounds.chooseRows;
pub const Calibration = spec_rounds.Calibration;
pub const CopyStats = spec_rounds.CopyStats;

/// GLM-5.3-Flash verify ladder on an M5 Ultra at 1k context (ms by rows, linear between).
const LADDER = [_][2]f32{ .{ 1, 17.7 }, .{ 2, 25.5 }, .{ 3, 29.6 }, .{ 4, 33.6 }, .{ 5, 36.8 }, .{ 6, 42.4 }, .{ 7, 44.8 }, .{ 8, 47.9 }, .{ 9, 51.1 }, .{ 12, 60.5 }, .{ 16, 69.1 } };

/// The ladder scaled so one row costs `plain_ms`: a faster or slower machine moves it whole.
pub fn priorCosts(plain_ms: f32) Costs {
    var out: Costs = undefined;
    out[0] = 0;
    const scale = plain_ms / LADDER[0][1];
    for (1..MAX_ROWS + 1) |r| {
        const rows: f32 = @floatFromInt(r);
        var ms: f32 = LADDER[LADDER.len - 1][1];
        for (LADDER[0 .. LADDER.len - 1], LADDER[1..]) |lo, hi| {
            if (rows <= hi[0]) {
                ms = lo[1] + (hi[1] - lo[1]) * (rows - lo[0]) / (hi[0] - lo[0]);
                break;
            }
        }
        out[r] = ms * scale;
    }
    return out;
}

/// A plain round's ms when nothing has been measured yet.
pub const PRIOR_PLAIN_MS: f32 = LADDER[0][1];

/// What a plain round costs, learned from the plain rounds themselves and nothing else: slowly, and by at
/// most a quarter per sample, so a stall or a foreign GPU job cannot pose as the machine's speed. With
/// `seed > 0` the first samples are taken whole, keeping the fastest, since a stall only reads slower.
pub const PlainCost = struct {
    ms: f32 = PRIOR_PLAIN_MS,
    /// Samples still taken whole, the least of them kept: a model the prior was not measured on (`seeded`).
    seed: u8 = 0,
    /// Next seed sample replaces `ms` instead of `@min(ms, sample)`: `seeded` starts at a finite prior for
    /// round-0 sizing, then replaces it on the first measured plain step even on a slower machine.
    replace_prior: bool = false,

    /// DSpark's: finite prior until measured, then learned from the first three plain rounds on this machine.
    pub const seeded: PlainCost = .{ .ms = PRIOR_PLAIN_MS, .seed = 3, .replace_prior = true };

    pub fn sample(self: *PlainCost, ms: f32) void {
        if (!std.math.isFinite(ms) or ms <= 0) return;
        if (self.seed > 0) {
            self.seed -= 1;
            self.ms = if (self.replace_prior) ms else @min(self.ms, ms);
            self.replace_prior = false;
            return;
        }
        const bounded = std.math.clamp(ms, self.ms * 0.8, self.ms * 1.25);
        self.ms += 0.1 * (bounded - self.ms);
    }
};

/// Verify rows (t1 included) for a copy of up to `avail` drafts: each priced at this match's survival
/// against the verify ladder scaled to `plain_ms`.
pub fn copyRowsFor(copy: *const CopyStats, suffix: u32, avail: usize, plain_ms: f32) u32 {
    const costs = priorCosts(plain_ms);
    return spec_rounds.copyChoice(copy, suffix, avail, &costs).rows;
}
/// Whether this round drafts at all. Drafting costs a forward whether or not its rows are kept, so
/// a stretch where it does not pay is skipped with a probe backoff: each probe that loses doubles
/// the plain rounds before the next, a probe that wins clears the debt.
pub const Drafting = struct {
    /// Longest stretch of plain rounds between two probes.
    const MAX_PERIOD: u32 = 32;
    const ALPHA: f32 = 0.3;

    /// Averages over drafted rounds of the plain-round ms their tokens replaced and of the ms they took:
    /// the ratio weighs a round by its time, where a mean of per-round ratios swings on every short miss.
    gain: f32 = 0,
    wall: f32 = 0,
    /// Plain rounds still owed before the next draft.
    owed: u32 = 0,
    /// Plain rounds the next losing round will owe.
    period: u32 = 1,
    /// Rounds skipped, for stats.
    skipped: u64 = 0,
    /// Drafted rounds that followed a skip stretch.
    probes: u64 = 0,
    after_skip: bool = false,

    pub fn shouldDraft(self: *Drafting) bool {
        if (self.owed > 0) {
            self.owed -= 1;
            self.skipped += 1;
            self.after_skip = true;
            return false;
        }
        if (self.after_skip) self.probes += 1;
        self.after_skip = false;
        return true;
    }

    /// A round counts for at most this many times the rounds before it (the first: its own gain).
    const STALL: f32 = 2;

    /// A drafted round: `gain` = the ms of plain rounds its tokens would have cost, `took` = what it took. A stall (a
    /// kernel's first compile, a foreign GPU job) is not what a round costs, as for `PlainCost`.
    pub fn record(self: *Drafting, gain: f32, took: f32) void {
        const wall = @min(took, STALL * if (self.wall > 0) self.wall else if (gain > 0) gain else PRIOR_PLAIN_MS);
        if (self.wall <= 0) {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (wall - self.wall);
        }
        if (self.gain >= self.wall) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period;
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }

    /// A round another backoff decided (a DSpark group's) counted in this one's stats; its own debt is left as it was.
    pub fn countFollowed(self: *Drafting, drafted: bool, probe: bool) void {
        if (!drafted) self.skipped += 1 else if (probe) self.probes += 1;
    }
};

/// Which backoff decides whether a DSpark group round's slots stage-draft (`DSV41_DSPARK_GROUP_BACKOFF`).
pub const GroupBackoff = enum {
    /// The model's one backoff: every eligible slot drafts on the same rounds, and a round is scored on its totals, so
    /// the stage pass is paid once for all of them.
    group,
    /// Each slot's own backoff, charged its share of the stage pass and its own rows.
    slot,

    /// Writes whether each slot stage-drafts this round to `stage`. `eligible[k]`: slot k can (no copied draft, a row to
    /// spare); `own[k]`: its backoff, null for a slot without a policy, which always drafts.
    pub fn choose(self: GroupBackoff, group: *Drafting, own: []const ?*Drafting, eligible: []const bool, stage: []bool) void {
        switch (self) {
            .slot => for (own, eligible, stage) |d, e, *s| {
                s.* = e and if (d) |x| x.shouldDraft() else true;
            },
            .group => {
                var consulted = false;
                for (own, eligible) |d, e| consulted = consulted or (e and d != null);
                const probes = group.probes;
                const draft = !consulted or group.shouldDraft();
                const probe = group.probes > probes;
                for (own, eligible, stage) |d, e, *s| {
                    s.* = e and (d == null or draft);
                    if (e) if (d) |x| x.countFollowed(draft, probe);
                }
            },
        }
    }

    /// What a round teaches the backoff: each stage-drafted slot's kept drafts (`accepted`) at the group's plain step a
    /// token (`token_ms`) against the stage pass (`draft_ms`) and its verify rows (`rows`, `row_ms` each). `learn[k]`: slot
    /// k's round says something about its drafts (it bought a row, or the verify had one to give); a slot that a full
    /// verify left no row adds to neither side. Under `group` a round whose learning slots bought no row still pays the
    /// stage pass; under `slot` each learning slot pays its share of it.
    pub fn record(self: GroupBackoff, group: *Drafting, own: []const ?*Drafting, stage: []const bool, learn: []const bool, rows: []const u32, accepted: []const u32, token_ms: f32, row_ms: f32, draft_ms: f32) void {
        var n_stage: u32 = 0;
        for (stage) |s| n_stage += @intFromBool(s);
        var kept: u32 = 0;
        var bought: u32 = 0;
        var taught = false;
        for (own, learn, rows, accepted) |d, l, b, a| if (l) {
            kept += a;
            bought += b;
            taught = taught or d != null;
        };
        switch (self) {
            .group => if (taught) group.record(@as(f32, @floatFromInt(kept)) * token_ms, draft_ms + @as(f32, @floatFromInt(bought)) * row_ms),
            .slot => for (own, learn, rows, accepted) |d, l, b, a| if (l) if (d) |x| {
                const spent = draft_ms / @as(f32, @floatFromInt(n_stage)) + @as(f32, @floatFromInt(b)) * row_ms;
                x.record(@as(f32, @floatFromInt(a)) * token_ms, spent);
            },
        }
    }
};

/// Rows one DSpark group round verifies in all: the module batches its compiled stretches up to this many.
pub const MAX_GROUP_ROWS: u32 = 16;

pub const GroupCosts = [MAX_GROUP_ROWS + 1]f32;

/// Verify rows for slots sharing one batched verify. `p[k]` is slot k's per-draft acceptance as `chooseRows` reads it,
/// `costs[r]` the verify's ms at `r` rows in all, the slots' `t1` rows included. The most tokens any `r` rows buy are the
/// `r` likeliest drafts (a slot's in order), so the choice is the `r` with the best expected tokens per ms, the fewer
/// rows on a near tie. Writes slot k's drafts to verify to `drafts[k]`; returns the expected tokens.
pub fn chooseGroupRows(p: []const []const f32, costs: *const GroupCosts, drafts: []u32) f32 {
    const n = p.len;
    std.debug.assert(n >= 1 and n <= MAX_GROUP_ROWS);
    var alive: [MAX_GROUP_ROWS]f32 = @splat(1);
    var next: [MAX_GROUP_ROWS]u32 = @splat(0);
    var picks: [MAX_GROUP_ROWS]u8 = undefined;
    var tokens: [MAX_GROUP_ROWS + 1]f32 = undefined;
    tokens[n] = @floatFromInt(n);
    var r = n;
    while (r < MAX_GROUP_ROWS) {
        var pick: ?usize = null;
        var gain: f32 = 0;
        for (p, 0..) |pk, k| {
            if (next[k] >= pk.len) continue;
            const g = alive[k] * (if (pk[next[k]] >= 0) @min(pk[next[k]], 1) else 0); // a NaN is no acceptance
            if (g > gain) {
                pick = k;
                gain = g;
            }
        }
        const k = pick orelse break;
        alive[k] = gain;
        next[k] += 1;
        picks[r - n] = @intCast(k);
        r += 1;
        tokens[r] = tokens[r - 1] + gain;
    }
    var best: f32 = 0;
    for (n..r + 1) |rr| best = @max(best, tokens[rr] / costs[rr]);
    var chosen = n;
    for (n..r + 1) |rr| if (tokens[rr] / costs[rr] >= best * (1 - spec_rounds.ROW_TIE)) {
        chosen = rr;
        break;
    };
    @memset(drafts[0..n], 0);
    for (picks[0 .. chosen - n]) |k| drafts[k] += 1;
    return tokens[chosen];
}

/// What a DSpark group round's verify costs: `base + per_state * states + per_row * (rows - states)` ms, one row a slot
/// being the group's plain step. Fitted on an M5 Ultra (`DSV41_GROUP`), scaled by what this machine's rounds took: slowly,
/// and by at most a quarter per sample (`PlainCost`'s rule).
pub const GroupCost = struct {
    const BASE: f32 = 12;
    const PER_STATE: f32 = 4.6;
    const PER_ROW: f32 = 4.4;

    scale: f32 = 1,

    fn prior(states: usize, rows: usize) f32 {
        return BASE + PER_STATE * @as(f32, @floatFromInt(states)) + PER_ROW * @as(f32, @floatFromInt(rows -| states));
    }

    pub fn ms(self: *const GroupCost, states: usize, rows: usize) f32 {
        return self.scale * prior(states, rows);
    }

    /// What one more verify row costs.
    pub fn rowMs(self: *const GroupCost) f32 {
        return self.scale * PER_ROW;
    }

    /// The verify's ms by rows for a group of `states` slots (index = rows, below `states` unused).
    pub fn costs(self: *const GroupCost, states: usize) GroupCosts {
        var out: GroupCosts = @splat(0);
        for (states..MAX_GROUP_ROWS + 1) |r| out[r] = self.ms(states, r);
        return out;
    }

    /// A verify of `rows` rows over `states` slots took `took` ms.
    pub fn sample(self: *GroupCost, states: usize, rows: usize, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        const want = took / prior(states, rows);
        self.scale += 0.1 * (std.math.clamp(want, self.scale * 0.8, self.scale * 1.25) - self.scale);
    }
};

/// Per-draft-position acceptance and the verify widths a request ran, for `[spec-stats]`.
pub const PositionStats = struct {
    reached: [MAX_DRAFTS]u64 = @splat(0),
    accepted: [MAX_DRAFTS]u64 = @splat(0),
    /// Rounds by verify rows; index = rows.
    rows: [MAX_ROWS + 1]u64 = @splat(0),

    /// A round that verified `drafts` drafts and kept `accepted` of them: it reached every position
    /// up to the first rejection and no further.
    pub fn record(self: *PositionStats, drafts: u32, accepted: u32) void {
        const m: usize = @min(drafts, MAX_DRAFTS);
        self.rows[m + 1] += 1;
        for (0..m) |k| {
            if (k > accepted) break;
            self.reached[k] += 1;
            if (k < accepted) self.accepted[k] += 1;
        }
    }

    /// `1.00/0.95/...`: conditional acceptance by draft position, down to the deepest one any round reached.
    pub fn formatAcc(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        for (self.reached, self.accepted, 0..) |reached, kept, k| {
            if (reached == 0) break;
            if (k > 0) w.writeAll("/") catch break;
            w.print("{d:.2}", .{@as(f32, @floatFromInt(kept)) / @as(f32, @floatFromInt(reached))}) catch break;
        }
        return w.buffered();
    }

    /// `1:12,2:3,8:100`: rounds by verify rows.
    pub fn formatRows(self: *const PositionStats, buf: []u8) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        var first = true;
        for (self.rows, 0..) |n, rows| {
            if (n == 0) continue;
            if (!first) w.writeAll(",") catch break;
            first = false;
            w.print("{d}:{d}", .{ rows, n }) catch break;
        }
        return w.buffered();
    }
};

const testing = std.testing;

fn approx(a: f32, b: f32) !void {
    try testing.expectApproxEqAbs(b, a, 0.02);
}

test "priorCosts: scaled to the measured plain step, never cheaper for more rows" {
    const c = priorCosts(17.7);
    try testing.expectApproxEqAbs(@as(f32, 17.7), c[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 25.5), c[2], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 47.9), c[8], 1e-3);
    var r: u32 = 2;
    while (r <= MAX_ROWS) : (r += 1) try testing.expect(c[r] >= c[r - 1]);
    // A faster machine's plain step moves the whole ladder with it.
    const half = priorCosts(8.85);
    try testing.expectApproxEqAbs(c[8] / 2, half[8], 1e-3);
}

test "chooseRows: a plain round when nothing pays, the whole chain when everything does" {
    const costs = priorCosts(17.7);
    const weak = [_]f32{ 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1 };
    try testing.expectEqual(@as(u32, 1), chooseRows(&weak, &costs).rows);
    const sure: [7]f32 = @splat(0.96);
    const c = chooseRows(&sure, &costs);
    try testing.expectEqual(@as(u32, 8), c.rows);
    try approx(c.tokens, 6.96);
    try approx(c.ms, 47.9);
}

test "chooseRows: a fifteen-draft chain is priced through its last row, and a poisoned input still answers" {
    const costs = priorCosts(17.7);
    const sure: [15]f32 = @splat(0.98);
    const c = chooseRows(&sure, &costs);
    try testing.expect(c.rows >= 8 and c.rows <= 16);
    // A NaN probability must not leave the function without a choice.
    const bad: [3]f32 = .{ std.math.nan(f32), 0.9, 0.9 };
    try testing.expect(chooseRows(&bad, &costs).rows >= 1);
}

test "chooseRows: the second row pays for its own +8 ms jump only past 48% acceptance" {
    const costs = priorCosts(17.7);
    try testing.expectEqual(@as(u32, 1), chooseRows(&[_]f32{0.40}, &costs).rows);
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{0.60}, &costs).rows);
}

test "chooseRows: rows past a poor draft are not bought for the confident draft behind it" {
    const costs = priorCosts(17.7);
    // Draft 1 almost never lands, so draft 2 is only reached 5% of the time.
    const c = chooseRows(&[_]f32{ 0.95, 0.05, 0.99, 0.99 }, &costs);
    try testing.expectEqual(@as(u32, 2), c.rows);
}

test "chooseRows: within 2% of the best rate the cheaper verify wins" {
    var costs: Costs = @splat(20.0);
    costs[1] = 10.0;
    costs[2] = 12.0;
    costs[3] = 12.2;
    // The third row buys 1.5% over two rows: not worth verifying.
    try testing.expectEqual(@as(u32, 2), chooseRows(&[_]f32{ 0.5, 0.0958 }, &costs).rows);
    // At 15% it is.
    try testing.expectEqual(@as(u32, 3), chooseRows(&[_]f32{ 0.5, 0.5 }, &costs).rows);
}

// A drafted round is judged by `record(gain, wall)`: the plain-round ms its tokens would have cost, against
// the ms it took. Ten against ten is break-even.

test "PlainCost: a stall moves it little, a steady new speed is reached" {
    var c = PlainCost{};
    c.sample(400); // a compile stall, a foreign GPU job
    try testing.expect(c.ms > PRIOR_PLAIN_MS and c.ms < 18.5);
    var faster = PlainCost{};
    for (0..80) |_| faster.sample(14.0);
    try testing.expect(faster.ms < 14.5 and faster.ms >= 14.0);
    var slower = PlainCost{};
    for (0..80) |_| slower.sample(22.0);
    try testing.expect(slower.ms > 21.0 and slower.ms <= 22.0);
}

test "PlainCost: unseeded (DFlash) keeps the prior and walks from it, whatever the first samples read" {
    var c = PlainCost{};
    for (0..3) |_| c.sample(13.0);
    try testing.expect(c.ms > 16.5 and c.ms < PRIOR_PLAIN_MS);
    var slow = PlainCost{};
    for (0..3) |_| slow.sample(120.0);
    try testing.expect(slow.ms < 20.0);
    var ref = PlainCost{};
    var walked: f32 = PRIOR_PLAIN_MS;
    for ([_]f32{ 400, 13.0, 13.5, 14.0 }) |ms| {
        ref.sample(ms);
        walked += 0.1 * (std.math.clamp(ms, walked * 0.8, walked * 1.25) - walked);
        try approx(ref.ms, walked);
    }
}

test "PlainCost.seeded (DSpark): the first samples replace the prior, the fastest of them kept" {
    var c = PlainCost.seeded;
    c.sample(13.0);
    try approx(c.ms, 13.0);
    c.sample(19.0); // a slow tick among the seeds
    c.sample(12.2);
    try approx(c.ms, 12.2);
    c.sample(30.0); // seeded: back to the slow, bounded walk
    try testing.expect(c.ms > 12.2 and c.ms < 12.6);
    var stalled = PlainCost.seeded;
    for ([_]f32{ 400, 13.0, 13.5 }) |ms| stalled.sample(ms);
    try approx(stalled.ms, 13.0);
}

test "PlainCost.seeded (DSpark): a machine far slower than the prior is learned" {
    var c = PlainCost.seeded;
    for (0..80) |_| c.sample(120.0);
    try approx(c.ms, 120.0);
}

test "copyRowsFor: the rows chooseRows picks for a flat survival, t1 alone when the match has failed" {
    const c = CopyStats{};
    const costs = priorCosts(17.7);
    const p: [8]f32 = @splat(c.probability(20));
    try testing.expectEqual(chooseRows(&p, &costs).rows, copyRowsFor(&c, 20, 8, 17.7));
    try testing.expect(copyRowsFor(&c, 20, 8, 17.7) > 1);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&c, 20, 0, 17.7));
    var failing = CopyStats{};
    for (0..40) |_| failing.observe(20, 8, 0);
    try testing.expectEqual(@as(u32, 1), copyRowsFor(&failing, 20, 8, 17.7));
    try testing.expectEqual(copyRowsFor(&c, 20, MAX_DRAFTS, 17.7), copyRowsFor(&c, 20, 100, 17.7));
}

test "CopyStats: a strong match starts trusted, and misses teach it otherwise" {
    var c = CopyStats{};
    try testing.expect(c.probability(20) > c.probability(8));
    for (0..12) |_| c.observe(20, 14, 0);
    try testing.expect(c.probability(20) < 0.3);
    try approx(c.probability(8), 0.7); // the other class is untouched
    var d = CopyStats{};
    for (0..12) |_| d.observe(20, 14, 14);
    try testing.expect(d.probability(20) > 0.9);
}

test "Drafting: a losing draft owes plain rounds, doubling to a cap; a winning probe resets" {
    var d = Drafting{};
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses: one plain round owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    d.record(7, 10); // loses again: two owed
    try testing.expect(!d.shouldDraft());
    try testing.expect(!d.shouldDraft());
    try testing.expect(d.shouldDraft());
    var guard: u32 = 0;
    // However long it loses, the wait stops growing at 32 plain rounds.
    while (guard < 12) : (guard += 1) {
        d.record(5, 10);
        var owed: u32 = 0;
        while (!d.shouldDraft()) owed += 1;
        try testing.expect(owed <= 32);
    }
    d.record(5, 10);
    var owed: u32 = 0;
    while (!d.shouldDraft()) owed += 1;
    try testing.expectEqual(@as(u32, 32), owed);
    // A probe that pays clears the debt.
    d.record(60, 10);
    try testing.expect(d.shouldDraft());
    try testing.expect(d.probes > 0 and d.skipped > 0);
}

test "Drafting: a thin win with scattered misses keeps drafting, because the rounds are weighed by their time" {
    var d = Drafting{};
    // 1.6x on average, a quarter of the rounds below break-even: the mean of the ratios would dip under 1.
    const rounds = [_][2]f32{ .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 70, 40 }, .{ 18, 40 }, .{ 120, 45 }, .{ 18, 40 }, .{ 120, 45 }, .{ 70, 40 }, .{ 18, 40 }, .{ 70, 40 }, .{ 120, 45 } };
    for (rounds) |r| {
        try testing.expect(d.shouldDraft());
        d.record(r[0], r[1]);
    }
}

test "Drafting: one failed round among winners does not stop drafting" {
    var d = Drafting{};
    for (0..6) |_| {
        try testing.expect(d.shouldDraft());
        d.record(25, 10);
    }
    try testing.expect(d.shouldDraft());
    d.record(6, 10);
    try testing.expect(d.shouldDraft());
}

test "PositionStats: conditional acceptance counts only the positions a round reached" {
    var st = PositionStats{};
    st.record(7, 7); // every position reached and kept
    st.record(7, 2); // 0 and 1 kept, 2 rejected, 3.. never reached
    st.record(0, 0); // a plain round
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("1.00/1.00/0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
    try testing.expectEqualStrings("1:1,8:2", st.formatRows(&buf));
}

test "PositionStats: the widest copied chain records without overflow" {
    var st = PositionStats{};
    st.record(15, 15);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("16:1", st.formatRows(&buf));
}

test "PositionStats: a position no round reached is not listed" {
    var st = PositionStats{};
    st.record(3, 0);
    var buf: [128]u8 = undefined;
    try testing.expectEqualStrings("0.00", st.formatAcc(&buf));
    st.record(5, 5);
    try testing.expectEqualStrings("0.50/1.00/1.00/1.00/1.00", st.formatAcc(&buf));
}

test "chooseGroupRows: rows go to the likeliest drafts across slots, none when the group's rows do not pay" {
    var cost: GroupCost = .{};
    const c2 = cost.costs(2);
    var drafts: [2]u32 = undefined;
    // A sure copy and an unsure stage draft: the sure slot takes the rows.
    const sure: [8]f32 = @splat(0.97);
    const weak = [_]f32{ 0.2, 0.2, 0.2, 0.2, 0.2 };
    _ = chooseGroupRows(&.{ &sure, &weak }, &c2, &drafts);
    try testing.expect(drafts[0] >= 6);
    try testing.expectEqual(@as(u32, 0), drafts[1]);
    // Neither pays: the group's plain step.
    const tokens = chooseGroupRows(&.{ &weak, &weak }, &c2, &drafts);
    try testing.expectEqual([2]u32{ 0, 0 }, drafts);
    try approx(tokens, 2);
    // Two sure slots share the row budget, the total never past it.
    const c4 = cost.costs(4);
    var d4: [4]u32 = undefined;
    _ = chooseGroupRows(&.{ &sure, &sure, &sure, &sure }, &c4, &d4);
    var total: u32 = 4;
    for (d4) |d| total += d;
    try testing.expect(total <= MAX_GROUP_ROWS);
    try testing.expect(@max(d4[0], d4[3]) - @min(d4[0], d4[3]) <= 1);
}

test "chooseGroupRows: a poisoned probability is no acceptance, and the cut stays a prefix of each slot's drafts" {
    var cost: GroupCost = .{};
    const c = cost.costs(1);
    var drafts: [1]u32 = undefined;
    _ = chooseGroupRows(&.{&[_]f32{ 0.99, std.math.nan(f32), 0.99, 0.99 }}, &c, &drafts);
    try testing.expect(drafts[0] <= 1);
}

test "Drafting: a stalled round is not what a round costs" {
    // A round that emits four tokens in the time of two plain steps.
    const gain: f32 = 4 * 17.7;
    var d: Drafting = .{};
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // A kernel's first compile, a foreign GPU job: one round takes five seconds. Nothing is owed for it.
    d.record(gain, 5000);
    for (0..20) |_| {
        try testing.expect(d.shouldDraft());
        d.record(gain, 35);
    }
    // The first round of all stalls: a few plain rounds, then drafting again.
    var cold: Drafting = .{};
    cold.record(gain, 5000);
    var rounds: usize = 0;
    while (cold.skipped < 100 and rounds < 8) {
        if (cold.shouldDraft()) {
            cold.record(gain, 35);
            rounds += 1;
        }
    }
    try testing.expect(cold.skipped < 20);
    try testing.expect(cold.shouldDraft());
}

test "GroupCost: rows and states cost more, and a slower machine's rounds scale the prior within bounds" {
    var cost: GroupCost = .{};
    try testing.expect(cost.ms(2, 4) > cost.ms(2, 2) and cost.ms(3, 3) > cost.ms(2, 2));
    for (0..200) |_| cost.sample(2, 4, 2 * GroupCost.prior(2, 4));
    try testing.expectApproxEqAbs(@as(f32, 2), cost.scale, 0.05);
    cost.sample(2, 4, std.math.nan(f32));
    cost.sample(2, 4, 1e9);
    try testing.expect(cost.scale <= 2.5);
}

const WARM: f32 = 10;

fn simulateGroup(mode: GroupBackoff, group: *Drafting, own: *[4]Drafting, ticks: usize, rows: u32, kept: u32) [4]u32 {
    const cost: GroupCost = .{};
    const token_ms = cost.ms(4, 4) / 4;
    var ptrs: [4]?*Drafting = undefined;
    for (own, &ptrs) |*d, *p| p.* = d;
    const eligible: [4]bool = @splat(true);
    var drafted: [4]u32 = @splat(0);
    for (0..ticks) |_| {
        var stage: [4]bool = undefined;
        mode.choose(group, &ptrs, &eligible, &stage);
        var b: [4]u32 = @splat(0);
        var a: [4]u32 = @splat(0);
        for (stage, &b, &a, &drafted) |s, *bk, *ak, *dk| if (s) {
            bk.* = rows;
            ak.* = kept;
            dk.* += 1;
        };
        mode.record(group, &ptrs, &stage, &stage, &b, &a, token_ms, cost.rowMs(), 8);
    }
    return drafted;
}

test "dspark group backoff: four staggered slots keeping their drafts draft every round together, where alone each probe lost" {
    var own: [4]Drafting = undefined;
    for (&own, 0..) |*d, k| d.* = .{ .owed = @intCast(k), .period = 4 };
    var group: Drafting = .{};
    try testing.expectEqual([4]u32{ 64, 64, 64, 64 }, simulateGroup(.group, &group, &own, 64, 4, 3));
    try testing.expect(group.period <= 2 and group.owed == 0);
    for (own, 0..) |d, k| try testing.expect(d.owed == k and d.period == 4);
    var unused: Drafting = .{};
    for (simulateGroup(.slot, &unused, &own, 64, 4, 3)) |n| try testing.expect(n < 16);
}

test "dspark group backoff: a group whose drafts buy no row, or keep too few, backs off to the longest wait" {
    var own: [4]Drafting = @splat(.{});
    var group: Drafting = .{ .gain = WARM, .wall = WARM };
    for (simulateGroup(.group, &group, &own, 200, 0, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, group.period);
    for (own) |d| try testing.expect(d.skipped == group.skipped and d.probes == group.probes and d.skipped > 150);
    var poor: Drafting = .{ .gain = WARM, .wall = WARM };
    for (simulateGroup(.group, &poor, &own, 200, 4, 1)) |n| try testing.expect(n <= 20);
    try testing.expectEqual(Drafting.MAX_PERIOD, poor.period);
}

test "dspark group backoff: a slot bought no row adds no loss to the group's round; per slot it recorded one" {
    var group: Drafting = .{};
    var own: [2]Drafting = @splat(.{ .gain = WARM, .wall = WARM });
    const ptrs = [_]?*Drafting{ &own[0], &own[1] };
    const stage = [_]bool{ true, true };
    GroupBackoff.group.record(&group, &ptrs, &stage, &stage, &.{ 2, 0 }, &.{ 2, 0 }, 10, 4, 6);
    try testing.expectApproxEqAbs(@as(f32, 20), group.gain, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 14), group.wall, 1e-4);
    try testing.expectEqual(@as(u32, 0), group.owed);
    try testing.expect(own[0].wall == WARM and own[1].wall == WARM);
    GroupBackoff.slot.record(&group, &ptrs, &stage, &stage, &.{ 2, 0 }, &.{ 2, 0 }, 10, 4, 6);
    try testing.expectApproxEqAbs(@as(f32, 10.3), own[0].wall, 1e-4);
    try testing.expectEqual(@as(u32, 0), own[0].owed);
    try testing.expectEqual(@as(u32, 1), own[1].owed);
}

test "dspark group backoff: a slot a full verify left no row says nothing, under either rule" {
    var group: Drafting = .{};
    var own: [2]Drafting = @splat(.{ .gain = WARM, .wall = WARM });
    const ptrs = [_]?*Drafting{ &own[0], &own[1] };
    const stage = [_]bool{ true, true };
    const learn = [_]bool{ true, false };
    GroupBackoff.slot.record(&group, &ptrs, &stage, &learn, &.{ 2, 0 }, &.{ 2, 0 }, 10, 4, 6);
    try testing.expectApproxEqAbs(@as(f32, 10.3), own[0].wall, 1e-4);
    try testing.expect(own[1].wall == WARM and own[1].owed == 0 and own[1].gain == WARM);
    GroupBackoff.group.record(&group, &ptrs, &stage, &[_]bool{ false, false }, &.{ 0, 0 }, &.{ 0, 0 }, 10, 4, 6);
    try testing.expect(group.wall == 0 and group.gain == 0 and group.owed == 0);
}

test "dspark group backoff: one decision for every eligible slot, counted in each one's stats; a slot without a policy always drafts" {
    var group: Drafting = .{ .owed = 1 };
    var own: [3]Drafting = @splat(.{});
    const ptrs = [_]?*Drafting{ &own[0], null, &own[1], &own[2] };
    const eligible = [_]bool{ true, true, true, false };
    var stage: [4]bool = undefined;
    GroupBackoff.group.choose(&group, &ptrs, &eligible, &stage);
    try testing.expectEqual([4]bool{ false, true, false, false }, stage);
    try testing.expect(own[0].skipped == 1 and own[1].skipped == 1 and own[2].skipped == 0);
    GroupBackoff.group.choose(&group, &ptrs, &eligible, &stage);
    try testing.expectEqual([4]bool{ true, true, true, false }, stage);
    try testing.expect(group.probes == 1 and own[0].probes == 1 and own[1].probes == 1 and own[2].probes == 0);
    group.owed = 2;
    GroupBackoff.group.choose(&group, &ptrs, &[_]bool{ false, true, false, false }, &stage);
    try testing.expectEqual([4]bool{ false, true, false, false }, stage);
    try testing.expectEqual(@as(u32, 2), group.owed);
}

test "dspark group backoff: cold start keeping zero drafts on round 0 backs off immediately" {
    var d: Drafting = .{};
    d.record(0, 8);
    try testing.expectApproxEqAbs(@as(f32, 8), d.wall, 1e-4);
    try testing.expectEqual(@as(u32, 1), d.owed);
    try testing.expectEqual(@as(u32, 2), d.period);

    var own_g: [4]Drafting = @splat(.{});
    var group: Drafting = .{};
    for (simulateGroup(.group, &group, &own_g, 200, 0, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, group.period);

    var zero_accept: Drafting = .{};
    for (simulateGroup(.group, &zero_accept, &own_g, 200, 3, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, zero_accept.period);

    var own_s: [4]Drafting = @splat(.{});
    var unused: Drafting = .{};
    for (simulateGroup(.slot, &unused, &own_s, 200, 0, 0)) |n| try testing.expect(n <= 12);
    for (own_s) |s| try testing.expectEqual(Drafting.MAX_PERIOD, s.period);
}

