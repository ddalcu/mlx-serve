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
const offload = @import("../../../../sdk/ane/offload.zig");

fn envF32(name: [*:0]const u8, def: f32) f32 {
    if (std.c.getenv(name)) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |f| return f else |_| {}
    }
    return def;
}

pub const MAX_ROWS = spec_rounds.MAX_ROWS;
pub const MAX_DRAFTS = spec_rounds.MAX_DRAFTS;
pub const Costs = spec_rounds.Costs;
pub const Choice = spec_rounds.Choice;
pub const chooseRows = spec_rounds.chooseRows;
pub const Calibration = spec_rounds.Calibration;
pub const CopyStats = spec_rounds.CopyStats;

/// GLM-5.3-Flash verify ladder on an M5 Ultra at 1k context (ms by rows, linear between).
const LADDER = [_][2]f32{ .{ 1, 17.7 }, .{ 2, 25.5 }, .{ 3, 29.6 }, .{ 4, 33.6 }, .{ 5, 36.8 }, .{ 6, 42.4 }, .{ 7, 44.8 }, .{ 8, 47.9 }, .{ 9, 51.1 }, .{ 12, 60.5 }, .{ 16, 69.1 } };

/// NemoChonk-Nano-95B-A7B (MXFP4 routed experts + BF16 dense trunk) verify ladder on M5 Max 128 GB
/// at kv=0, measured with tests/fwd_ubench.sh (ms by rows, linear between; 1.00x..1.71x across 1..16 rows).
const NEMOCHONK_LADDER = [_][2]f32{
    .{ 1, 24.83 }, .{ 2, 27.20 }, .{ 3, 29.10 }, .{ 4, 30.87 },
    .{ 5, 32.00 }, .{ 6, 32.90 }, .{ 7, 33.60 }, .{ 8, 34.25 },
    .{ 9, 34.80 }, .{ 12, 36.44 }, .{ 16, 42.45 },
};

pub const VerifyLadder = enum {
    glm,
    nemochonk,

    pub fn priorPlainMs(self: VerifyLadder) f32 {
        return self.points()[0][1];
    }

    pub fn points(self: VerifyLadder) []const [2]f32 {
        return switch (self) {
            .glm => &LADDER,
            .nemochonk => &NEMOCHONK_LADDER,
        };
    }
};

/// The ladder scaled so one row costs `plain_ms`: a faster or slower machine moves it whole.
pub fn priorCosts(plain_ms: f32) Costs {
    return priorCostsFor(.glm, plain_ms);
}

pub fn priorCostsFor(ladder: VerifyLadder, plain_ms: f32) Costs {
    const pts = ladder.points();
    var out: Costs = undefined;
    out[0] = 0;
    const scale = plain_ms / pts[0][1];
    for (1..MAX_ROWS + 1) |r| {
        const rows: f32 = @floatFromInt(r);
        var ms: f32 = pts[pts.len - 1][1];
        for (pts[0 .. pts.len - 1], pts[1..]) |lo, hi| {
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
    pub const seeded: PlainCost = seededFor(PRIOR_PLAIN_MS);

    pub fn seededFor(prior_ms: f32) PlainCost {
        return .{ .ms = prior_ms, .seed = 3, .replace_prior = true };
    }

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
    return copyRowsForLadder(.glm, copy, suffix, avail, plain_ms);
}

pub fn copyRowsForLadder(ladder: VerifyLadder, copy: *const CopyStats, suffix: u32, avail: usize, plain_ms: f32) u32 {
    const costs = priorCostsFor(ladder, plain_ms);
    return spec_rounds.copyChoice(copy, suffix, avail, &costs).rows;
}
/// Whether this round drafts at all. Drafting costs a forward whether or not its rows are kept, so
/// a stretch where it does not pay is skipped with a probe backoff: each probe that loses doubles
/// the plain rounds before the next, a probe that wins clears the debt.
pub const Drafting = struct {
    /// Longest stretch of plain rounds between two probes.
    const MAX_PERIOD: u32 = 32;
    const ALPHA: f32 = 0.3;
    const LONG_ALPHA: f32 = 0.05;

    /// Averages over drafted rounds of the plain-round ms their tokens replaced and of the ms they took:
    /// the ratio weighs a round by its time, where a mean of per-round ratios swings on every short miss.
    gain: f32 = 0,
    wall: f32 = 0,
    /// A verify of the whole block costs the same whatever it keeps, so only `gain` swings, in bursts: a short window
    /// reads below break-even more often than the rounds do. Those rounds are also averaged over about 20 (`long_*`,
    /// a running mean until then), and drafting stays on while either average pays.
    whole_block: bool = false,
    long_gain: f32 = 0,
    long_wall: f32 = 0,
    rounds: u32 = 0,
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
        self.recordAgainst(gain, took, 0);
    }

    /// `record` for a drafter whose probe costs more as the context grows: `MAX_PERIOD` bounds the probes' share of the
    /// run only while a lost probe costs about one plain round, so one that loses k of them (`plain_ms` each) owes k
    /// times the plain rounds. `plain_ms` 0 leaves the schedule by rounds alone.
    pub fn recordAgainst(self: *Drafting, gain: f32, took: f32, plain_ms: f32) void {
        const wall = @min(took, STALL * if (self.wall > 0) self.wall else if (gain > 0) gain else PRIOR_PLAIN_MS);
        if (self.wall <= 0) {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += ALPHA * (gain - self.gain);
            self.wall += ALPHA * (wall - self.wall);
        }
        var pays = self.gain >= self.wall;
        if (self.whole_block) {
            self.rounds +|= 1;
            const alpha = @max(LONG_ALPHA, 1 / @as(f32, @floatFromInt(self.rounds)));
            self.long_gain += alpha * (gain - self.long_gain);
            self.long_wall += alpha * (wall - self.long_wall);
            pays = pays or self.long_gain >= self.long_wall;
        }
        if (pays) {
            self.owed = 0;
            self.period = @max(1, self.period / 2);
        } else {
            self.owed = self.period * lostRounds(self.wall - self.gain, plain_ms);
            self.period = @min(self.period * 2, MAX_PERIOD);
        }
    }

    /// How many plain rounds a loss of `loss_ms` is worth, at least one and at most `MAX_PERIOD`.
    fn lostRounds(loss_ms: f32, plain_ms: f32) u32 {
        if (!(plain_ms > 0) or !std.math.isFinite(loss_ms)) return 1;
        return @intFromFloat(std.math.clamp(@ceil(loss_ms / plain_ms), 1, @as(f32, MAX_PERIOD)));
    }

    /// A round another backoff decided (a DSpark group's) counted in this one's stats; its own debt is left as it was.
    pub fn countFollowed(self: *Drafting, drafted: bool, probe: bool) void {
        if (!drafted) self.skipped += 1 else if (probe) self.probes += 1;
    }

    /// Writes whether each slot stage-drafts this group round to `stage`: every eligible slot drafts on the same
    /// rounds so the batched stage pass is paid once for all of them. `own[k]` is null for a slot without a policy,
    /// which always drafts.
    pub fn chooseGroup(self: *Drafting, own: []const ?*Drafting, eligible: []const bool, stage: []bool) void {
        var consulted = false;
        for (own, eligible) |d, e| consulted = consulted or (e and d != null);
        const probes = self.probes;
        const draft = !consulted or self.shouldDraft();
        const probe = self.probes > probes;
        for (own, eligible, stage) |d, e, *s| {
            s.* = e and (d == null or draft);
            if (e) if (d) |x| x.countFollowed(draft, probe);
        }
    }

    /// Scores one DSpark group round on its totals: kept drafts across learning slots at the group's plain step per
    /// token (`token_ms`) against the shared stage pass (`draft_ms`) plus verified draft rows (`row_ms` each).
    pub fn recordGroup(self: *Drafting, own: []const ?*Drafting, learn: []const bool, rows: []const u32, accepted: []const u32, token_ms: f32, row_ms: f32, draft_ms: f32) void {
        var kept: u32 = 0;
        var bought: u32 = 0;
        var taught = false;
        for (own, learn, rows, accepted) |d, l, b, a| if (l) {
            kept += a;
            bought += b;
            taught = taught or d != null;
        };
        if (taught) self.record(@as(f32, @floatFromInt(kept)) * token_ms, draft_ms + @as(f32, @floatFromInt(bought)) * row_ms);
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

/// Pure GroupCost linear shape: `base + per_state * states + per_row * (rows - states)` ms.
pub fn priorCostMs(states: usize, rows: usize, base_ms: f32, per_state_ms: f32, per_row_ms: f32) f32 {
    return base_ms + per_state_ms * @as(f32, @floatFromInt(states)) + per_row_ms * @as(f32, @floatFromInt(rows -| states));
}

/// Concave MoE unique-expert bandwidth term: `1 - (1 - k/E)^rows` for E=256 experts, k=6 active per row.
/// Models how MoE active expert weight reads grow steeply at small batch sizes and saturate at wider batches.
pub fn moeExpertFraction(rows: usize) f32 {
    const keep: f32 = 250.0 / 256.0;
    return 1.0 - std.math.pow(f32, keep, @as(f32, @floatFromInt(rows)));
}

/// GroupCost with optional concave MoE expert-saturation term (`moe_ms == 0` reduces to `priorCostMs`).
pub fn priorCostMsMoe(states: usize, rows: usize, base_ms: f32, per_state_ms: f32, per_row_ms: f32, moe_ms: f32) f32 {
    const lin = priorCostMs(states, rows, base_ms, per_state_ms, per_row_ms);
    if (moe_ms <= 0) return lin;
    return lin + moe_ms * moeExpertFraction(rows);
}

/// What a DSpark group round's verify costs: `base + per_state * states + per_row * (rows - states)` ms, one row a slot
/// being the group's plain step. Fitted on an M5 Ultra (`DSV41_GROUP`); the M3 Ultra profile starts from the same shape
/// and the initial scale is seeded from the machine's measured plain step (`seedFromPlain`), then refined by verify
/// samples (slowly, at most a quarter per sample). `MLX_DSPARK_GROUP_BASE_MS`, `MLX_DSPARK_GROUP_PER_STATE_MS` and
/// `MLX_DSPARK_PER_ROW` override the fitted coefficients after a quiet-machine calibration
/// (`scripts/calibrate-dspark-cost.py`).
pub const GroupCost = struct {
    const BASE: f32 = 12;
    const PER_STATE: f32 = 4.6;
    const PER_ROW: f32 = 4.4;
    // M3 Ultra MoE concave fit (concurrent group-round samples, states=2..4 rows=9..24):
    // base + per_state*S + per_row*(R-S) + moe_ms*(1 - (250/256)^R).
    const M3_ULTRA_BASE: f32 = 14.96;
    const M3_ULTRA_PER_STATE: f32 = 3.50;
    const M3_ULTRA_PER_ROW: f32 = 1.20;
    const M3_ULTRA_MOE_MS: f32 = 115.0;

    scale: f32 = 1,
    /// True once seeded from a measured plain step or a verify sample; later seeds never overwrite learned scale.
    seeded: bool = false,

    fn coefficient(comptime name: @EnumLiteral(), fallback: f32) f32 {
        const str = @import("../../../../env.zig").span(name) orelse return fallback;
        const v = std.fmt.parseFloat(f32, str) catch return fallback;
        return if (std.math.isFinite(v) and v > 0) v else fallback;
    }

    fn base() f32 {
        return if (offload.isM3Ultra()) coefficient(.MLX_DSPARK_GROUP_BASE_MS, M3_ULTRA_BASE) else BASE;
    }

    fn perState() f32 {
        return if (offload.isM3Ultra()) coefficient(.MLX_DSPARK_GROUP_PER_STATE_MS, M3_ULTRA_PER_STATE) else PER_STATE;
    }

    fn perRow() f32 {
        const d: f32 = if (offload.isM3Ultra()) M3_ULTRA_PER_ROW else PER_ROW;
        return envF32("MLX_DSPARK_PER_ROW", d);
    }

    fn moeMs() f32 {
        if (!offload.isM3Ultra()) return 0;
        const str = @import("../../../../env.zig").span(.MLX_DSPARK_GROUP_MOE_MS) orelse return M3_ULTRA_MOE_MS;
        const v = std.fmt.parseFloat(f32, str) catch return M3_ULTRA_MOE_MS;
        return if (std.math.isFinite(v) and v >= 0) v else M3_ULTRA_MOE_MS;
    }

    fn prior(states: usize, rows: usize) f32 {
        return priorCostMsMoe(states, rows, base(), perState(), perRow(), moeMs());
    }

    /// Seed the prior's machine scale from the model's measured plain step (the DSpark solo ladder's normalizer).
    /// A value still equal to the unmeasured prior leaves the seed open, so the first group tick before any plain
    /// sample does not lock the generic scale; once a real measurement seeds it (or `sample` runs), it stays.
    pub fn seedFromPlain(self: *GroupCost, plain_ms: f32) void {
        if (self.seeded) return;
        if (!std.math.isFinite(plain_ms) or plain_ms <= 0) return;
        if (plain_ms == PRIOR_PLAIN_MS) return;
        self.scale = std.math.clamp(plain_ms / PRIOR_PLAIN_MS, 0.25, 4.0);
        self.seeded = true;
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
        const fixed = base();
        const state_ms = perState();
        const row_ms = perRow();
        const moe_ms = moeMs();
        for (states..MAX_GROUP_ROWS + 1) |r| out[r] = self.scale * priorCostMsMoe(states, r, fixed, state_ms, row_ms, moe_ms);
        return out;
    }

    /// A verify of `rows` rows over `states` slots took `took` ms.
    pub fn sample(self: *GroupCost, states: usize, rows: usize, took: f32) void {
        if (!std.math.isFinite(took) or took <= 0) return;
        self.seeded = true;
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

    // NemoChonk's flatter MoE verify ladder stays monotonic and prices wide verify cheaply enough for R >= 8 at p = 0.78.
    const nc = priorCostsFor(.nemochonk, 24.83);
    try testing.expectApproxEqAbs(@as(f32, 24.83), nc[1], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 36.44), nc[12], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 42.45), nc[16], 1e-2);
    var nr: u32 = 2;
    while (nr <= MAX_ROWS) : (nr += 1) try testing.expect(nc[nr] >= nc[nr - 1]);
    const p78: [15]f32 = @splat(0.78);
    try testing.expect(chooseRows(&p78, &nc).rows >= 8);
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

test "Drafting.recordAgainst: a probe that loses eight plain rounds waits eight times as long, up to eight times the cap" {
    // Probes that buy 40 ms of plain rounds for 200 ms, against a 20 ms plain round: 8 plain rounds lost each.
    var d = Drafting{ .gain = 40, .wall = 200 };
    d.recordAgainst(40, 200, 20);
    try testing.expectEqual(@as(u32, 8), d.owed);
    var guard: u32 = 0;
    while (guard < 12) : (guard += 1) {
        while (!d.shouldDraft()) {}
        d.recordAgainst(40, 200, 20);
    }
    try testing.expectEqual(8 * Drafting.MAX_PERIOD, d.owed);
    // A probe that loses less than a plain round keeps the plain schedule.
    var cheap = Drafting{};
    cheap.recordAgainst(7, 10, 20);
    try testing.expectEqual(@as(u32, 1), cheap.owed);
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

/// `slots` rounds of a verify that takes 68.6 ms against a 37.7 ms plain round, drafted rounds keeping `toks` in turn.
fn wholeBlockStretch(d: *Drafting, toks: []const u32, slots: usize) void {
    var next: usize = 0;
    for (0..slots) |_| {
        if (!d.shouldDraft()) continue;
        d.record(@as(f32, @floatFromInt(toks[next % toks.len])) * 37.7, 68.6);
        next += 1;
    }
}

test "Drafting.whole_block: bursty rounds that pay 15% keep drafting where a short window skips a quarter of them" {
    const toks = [_]u32{ 1, 2, 1, 1, 5, 1, 2, 3, 1, 1, 6, 1, 2, 1, 4, 1, 2, 1, 5, 2 };
    var short: Drafting = .{};
    var whole: Drafting = .{ .whole_block = true };
    wholeBlockStretch(&short, &toks, 200);
    wholeBlockStretch(&whole, &toks, 200);
    try testing.expect(short.skipped >= 40);
    try testing.expect(whole.skipped <= 20);
}

test "Drafting.whole_block: rounds that keep one token still back off to the longest wait" {
    var d: Drafting = .{ .whole_block = true };
    wholeBlockStretch(&d, &.{1}, 300);
    try testing.expect(d.skipped >= 280);
    try testing.expectEqual(Drafting.MAX_PERIOD, d.period);
}

test "Drafting.whole_block: after the same rounds it owes no more plain rounds than the short window" {
    const toks = [_]u32{ 1, 1, 2, 1, 5, 1, 3, 1, 1, 9, 2, 1, 1, 14, 1, 2 };
    var short: Drafting = .{};
    var whole: Drafting = .{ .whole_block = true };
    for (0..200) |i| {
        const gain = @as(f32, @floatFromInt(toks[(i * 7) % toks.len])) * 37.7;
        short.record(gain, 68.6);
        whole.record(gain, 68.6);
        try testing.expect(whole.owed <= short.owed);
        try testing.expect(whole.period <= short.period);
    }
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

test "GroupCost: seeds its prior scale from the measured plain step once, then verify samples own it" {
    var c: GroupCost = .{};
    c.seedFromPlain(8.85);
    try testing.expectApproxEqAbs(@as(f32, 0.5), c.scale, 1e-4);
    c.seedFromPlain(40.0);
    try testing.expectApproxEqAbs(@as(f32, 0.5), c.scale, 1e-4);
    var nan: GroupCost = .{};
    nan.seedFromPlain(std.math.nan(f32));
    try testing.expectEqual(@as(f32, 1), nan.scale);
    var later: GroupCost = .{};
    later.seedFromPlain(PRIOR_PLAIN_MS);
    later.seedFromPlain(8.85);
    try testing.expectApproxEqAbs(@as(f32, 0.5), later.scale, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 18.0 + 5.0 * 2 + 1.4 * 2), priorCostMs(2, 4, 18.0, 5.0, 1.4), 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 18.0 + 5.0 * 3), priorCostMs(3, 3, 18.0, 5.0, 1.4), 1e-4);
}

test "GroupCost: MoE concave saturation cost is monotone and sub-linear in rows" {
    const c4 = priorCostMsMoe(4, 4, 14.96, 3.5, 1.2, 115.0);
    const c12 = priorCostMsMoe(4, 12, 14.96, 3.5, 1.2, 115.0);
    const c24 = priorCostMsMoe(4, 24, 14.96, 3.5, 1.2, 115.0);
    try testing.expect(c12 > c4 and c24 > c12);
    // Marginal cost per row decreases as unique experts saturate.
    try testing.expect((c24 - c12) / 12.0 < (c12 - c4) / 8.0);
    // moe_ms == 0 reduces identically to priorCostMs.
    try testing.expectApproxEqAbs(priorCostMs(2, 6, 18.0, 5.0, 1.4), priorCostMsMoe(2, 6, 18.0, 5.0, 1.4, 0.0), 1e-5);
}

const WARM: f32 = 10;

fn simulateGroup(group: *Drafting, own: *[4]Drafting, ticks: usize, rows: u32, kept: u32) [4]u32 {
    const cost: GroupCost = .{};
    const token_ms = cost.ms(4, 4) / 4;
    var ptrs: [4]?*Drafting = undefined;
    for (own, &ptrs) |*d, *p| p.* = d;
    const eligible: [4]bool = @splat(true);
    var drafted: [4]u32 = @splat(0);
    for (0..ticks) |_| {
        var stage: [4]bool = undefined;
        group.chooseGroup(&ptrs, &eligible, &stage);
        var b: [4]u32 = @splat(0);
        var a: [4]u32 = @splat(0);
        for (stage, &b, &a, &drafted) |s, *bk, *ak, *dk| if (s) {
            bk.* = rows;
            ak.* = kept;
            dk.* += 1;
        };
        group.recordGroup(&ptrs, &stage, &b, &a, token_ms, cost.rowMs(), 8);
    }
    return drafted;
}

test "dspark group backoff: four staggered slots keeping their drafts draft every round together" {
    var own: [4]Drafting = undefined;
    for (&own, 0..) |*d, k| d.* = .{ .owed = @intCast(k), .period = 4 };
    var group: Drafting = .{};
    try testing.expectEqual([4]u32{ 64, 64, 64, 64 }, simulateGroup(&group, &own, 64, 4, 3));
    try testing.expect(group.period <= 2 and group.owed == 0);
    for (own, 0..) |d, k| try testing.expect(d.owed == k and d.period == 4);
}

test "dspark group backoff: a group whose drafts buy no row, or keep too few, backs off to the longest wait" {
    var own: [4]Drafting = @splat(.{});
    var group: Drafting = .{ .gain = WARM, .wall = WARM };
    for (simulateGroup(&group, &own, 200, 0, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, group.period);
    for (own) |d| try testing.expect(d.skipped == group.skipped and d.probes == group.probes and d.skipped > 150);
    var poor: Drafting = .{ .gain = WARM, .wall = WARM };
    for (simulateGroup(&poor, &own, 200, 4, 1)) |n| try testing.expect(n <= 20);
    try testing.expectEqual(Drafting.MAX_PERIOD, poor.period);
}

test "dspark group backoff: a slot bought no row adds no loss to the group's round and leaves slot debt untouched" {
    var group: Drafting = .{};
    var own: [2]Drafting = @splat(.{ .gain = WARM, .wall = WARM });
    const ptrs = [_]?*Drafting{ &own[0], &own[1] };
    const stage = [_]bool{ true, true };
    group.recordGroup(&ptrs, &stage, &.{ 2, 0 }, &.{ 2, 0 }, 10, 4, 6);
    try testing.expectApproxEqAbs(@as(f32, 20), group.gain, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 14), group.wall, 1e-4);
    try testing.expectEqual(@as(u32, 0), group.owed);
    try testing.expect(own[0].wall == WARM and own[1].wall == WARM);
}

test "dspark group backoff: a full verify leaving no learning slots records nothing" {
    var group: Drafting = .{};
    var own: [2]Drafting = @splat(.{ .gain = WARM, .wall = WARM });
    const ptrs = [_]?*Drafting{ &own[0], &own[1] };
    group.recordGroup(&ptrs, &[_]bool{ false, false }, &.{ 0, 0 }, &.{ 0, 0 }, 10, 4, 6);
    try testing.expect(group.wall == 0 and group.gain == 0 and group.owed == 0);
}

test "dspark group backoff: one decision for every eligible slot, counted in each one's stats; a slot without a policy always drafts" {
    var group: Drafting = .{ .owed = 1 };
    var own: [3]Drafting = @splat(.{});
    const ptrs = [_]?*Drafting{ &own[0], null, &own[1], &own[2] };
    const eligible = [_]bool{ true, true, true, false };
    var stage: [4]bool = undefined;
    group.chooseGroup(&ptrs, &eligible, &stage);
    try testing.expectEqual([4]bool{ false, true, false, false }, stage);
    try testing.expect(own[0].skipped == 1 and own[1].skipped == 1 and own[2].skipped == 0);
    group.chooseGroup(&ptrs, &eligible, &stage);
    try testing.expectEqual([4]bool{ true, true, true, false }, stage);
    try testing.expect(group.probes == 1 and own[0].probes == 1 and own[1].probes == 1 and own[2].probes == 0);
    group.owed = 2;
    group.chooseGroup(&ptrs, &[_]bool{ false, true, false, false }, &stage);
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
    for (simulateGroup(&group, &own_g, 200, 0, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, group.period);

    var zero_accept: Drafting = .{};
    for (simulateGroup(&zero_accept, &own_g, 200, 3, 0)) |n| try testing.expect(n <= 12);
    try testing.expectEqual(Drafting.MAX_PERIOD, zero_accept.period);
}
