const std = @import("std");
const env = @import("../../../env.zig");
const testing = std.testing;

pub const MAX_ROWS = @import("../../../sdk/bases/run.zig").MAX_BATCH_ROWS;
pub const MAX_DEPTH = 16;
pub const MIN_SAMPLES = 3;
const required_speedup = 1.05;

pub const History = struct {
    trials: [MAX_DEPTH]u16 = @splat(0),
    accepted: [MAX_DEPTH]u16 = @splat(0),
    rounds: u32 = 0,

    pub fn observe(self: *History, drafted: u32, retained_drafts: u32) void {
        const count = @min(drafted, MAX_DEPTH);
        if (count == 0) return;
        const retained = @min(retained_drafts, count);
        for (0..count) |j| {
            if (self.trials[j] >= 64) {
                self.trials[j] /= 2;
                self.accepted[j] /= 2;
            }
            self.trials[j] += 1;
            if (j < retained) self.accepted[j] += 1;
        }
        self.rounds +|= 1;
    }

    pub fn expected(self: *const History, depth: u8) f32 {
        var result: f32 = 1;
        var survival: f32 = 1;
        for (0..@min(depth, MAX_DEPTH)) |j| {
            const probability = (@as(f32, @floatFromInt(self.accepted[j])) + 0.5) / (@as(f32, @floatFromInt(self.trials[j])) + 1);
            survival = @min(survival, probability);
            result += survival;
        }
        return result;
    }
};

/// Probe rounds that calibrate the narrow widths, and after which a request probes no more.
pub const PROBES_NARROW: u8 = 12;
pub const PROBES_DONE: u8 = 16;
/// A request this close to its budget does not calibrate: its probe would outlive the request.
pub const PROBE_MIN_REMAINING: u32 = 32;

/// Trials per depth a new request inherits: enough for `choose`, few enough that its own rounds take over.
pub const PRIOR_TRIALS: u16 = 8;

/// The model's calibration, pooled over every request's grouped rounds: a new request starts from it
/// instead of probing alone, which a short request never finishes.
pub const Calibration = struct {
    history: History = .{},
    probes: u8 = 0,

    pub const Seed = struct { history: History, probes: u8 };

    pub fn observe(self: *Calibration, drafted: u32, retained: u32, probes: u8) void {
        self.history.observe(drafted, retained);
        self.probes = @max(self.probes, probes);
    }

    pub fn seed(self: Calibration) Seed {
        var history: History = .{};
        for (self.history.trials, self.history.accepted, 0..) |trials, accepted, j| {
            if (trials == 0) continue;
            const weight = @min(trials, PRIOR_TRIALS);
            history.trials[j] = weight;
            history.accepted[j] = @intCast((@as(u32, accepted) * weight + trials / 2) / trials);
        }
        // The wide probe is for a request whose narrow widths lost; a seeded one at a new group size is only unpriced.
        return .{ .history = history, .probes = if (self.probes >= PROBES_NARROW) PROBES_DONE else self.probes };
    }
};

pub const Row = struct {
    history: *const History,
    cap: u8 = 4,
    latency_ms: f32 = 100,
};

pub const Price = struct {
    ms: f32,
    variance: f32 = 0,
    samples: u32 = MIN_SAMPLES,
    max_gap_ms: f32 = 0,
    /// Throughput estimates the mean; variance still bounds an individual round.
    mean_upper_ms: ?f32 = null,
    mean_lower_ms: ?f32 = null,
};

pub const Decision = struct {
    widths: [MAX_ROWS]u8 = @splat(0),
    n: usize = 0,
    rate: f32 = 0,
    plain_rate: f32 = 0,
    upper_ms: f32 = 0,
};

fn validPrice(price: Price) bool {
    if (price.mean_upper_ms) |bound| if (!std.math.isFinite(bound) or bound < price.ms) return false;
    if (price.mean_lower_ms) |bound| if (!std.math.isFinite(bound) or bound > price.ms) return false;
    return price.samples >= MIN_SAMPLES and std.math.isFinite(price.ms) and price.ms > 0 and
        std.math.isFinite(price.variance) and price.variance >= 0 and
        std.math.isFinite(price.max_gap_ms) and price.max_gap_ms >= 0;
}

fn consider(rows: []const Row, provider: anytype, widths: []const u8, baseline: f32, decision: *Decision) void {
    var tokens: f32 = 0;
    var speculative = false;
    for (rows, widths) |row, width| {
        if (width > row.cap or width > MAX_DEPTH) return;
        if (width > 0) {
            speculative = true;
            if (row.history.trials[width - 1] < MIN_SAMPLES) return;
        }
        tokens += row.history.expected(width);
    }
    if (!speculative) return;
    const price = provider.price(widths) orelse return;
    if (!validPrice(price)) return;
    const upper = price.ms + 2 * @sqrt(price.variance);
    const delay = @max(upper, price.max_gap_ms);
    for (rows) |row| if (delay > row.latency_ms) return;
    const rate = 1000 * tokens / (price.mean_upper_ms orelse upper);
    if (rate <= baseline * required_speedup or rate <= decision.rate) return;
    @memcpy(decision.widths[0..rows.len], widths);
    decision.rate = rate;
    decision.upper_ms = upper;
}

pub fn choose(rows: []const Row, provider: anytype) Decision {
    if (rows.len == 0 or rows.len > MAX_ROWS) return .{};
    var decision = Decision{ .n = rows.len };
    for (rows) |row| if (!std.math.isFinite(row.latency_ms) or row.latency_ms <= 0) return decision;
    const plain = provider.price(decision.widths[0..rows.len]) orelse return decision;
    if (!validPrice(plain)) return decision;
    const lower = plain.mean_lower_ms orelse (plain.ms - 2 * @sqrt(plain.variance));
    if (lower <= 0) return decision;
    decision.plain_rate = 1000 * @as(f32, @floatFromInt(rows.len)) / plain.ms;
    decision.rate = decision.plain_rate;
    decision.upper_ms = plain.ms + 2 * @sqrt(plain.variance);
    const baseline = 1000 * @as(f32, @floatFromInt(rows.len)) / lower;
    var max_cap: u8 = 0;
    for (rows) |row| max_cap = @max(max_cap, row.cap);
    for ([_]u8{ 1, 2, 4, 8, 16 }) |width| {
        var base: [MAX_ROWS]u8 = @splat(0);
        for (rows, 0..) |row, i| base[i] = @min(width, row.cap);
        consider(rows, provider, base[0..rows.len], baseline, &decision);
        // Wide groups require uniform verify widths, so skip O(N) ragged perturbations past `RAGGED_SEARCH_MAX_ROWS`.
        const RAGGED_SEARCH_MAX_ROWS: usize = 8;
        if (rows.len <= RAGGED_SEARCH_MAX_ROWS) {
            for (rows, 0..) |row, i| {
                const down = base[i] -| 1;
                const up = @min(base[i] + 1, row.cap);
                for ([_]u8{ down, up, 0 }, 0..) |near, k| {
                    if (near == base[i]) continue;
                    if (k == 2 and down == 0) continue;
                    var candidate = base;
                    candidate[i] = near;
                    consider(rows, provider, candidate[0..rows.len], baseline, &decision);
                }
            }
            for ([_]bool{ false, true }) |drop| {
                if (!drop and width >= max_cap) continue;
                var scores: [MAX_ROWS]f32 = @splat(0);
                var order: [MAX_ROWS]usize = undefined;
                for (rows, 0..) |row, i| {
                    order[i] = i;
                    scores[i] = if (drop) 1 - row.history.expected(base[i]) else row.history.expected(@min(width * 2, @min(row.cap, MAX_DEPTH))) - row.history.expected(base[i]);
                }
                std.sort.insertion(usize, order[0..rows.len], scores, struct {
                    fn before(values: [MAX_ROWS]f32, a: usize, b: usize) bool {
                        return values[a] > values[b];
                    }
                }.before);
                var candidate = base;
                var changed: usize = 0;
                for (order[0 .. rows.len - 1]) |i| {
                    const next = if (drop) 0 else @min(width * 2, @min(rows[i].cap, MAX_DEPTH));
                    if (next == base[i]) continue;
                    candidate[i] = next;
                    changed += 1;
                    // The single-row search already priced a drop or a one-step increase.
                    if (changed == 1 and (drop or next == base[i] + 1)) continue;
                    consider(rows, provider, candidate[0..rows.len], baseline, &decision);
                }
            }
        }
        if (width >= max_cap) break;
    }
    return decision;
}

const Fixture = struct {
    mode: enum { ordinary, noisy, marginal, ragged, zero, unknown } = .ordinary,
    calls: usize = 0,

    fn price(self: *Fixture, widths: []const u8) ?Price {
        self.calls += 1;
        var plain = true;
        for (widths) |width| plain = plain and width == 0;
        if (plain) return .{ .ms = 20, .samples = 100 };
        if (self.mode == .unknown) return .{ .ms = 10, .samples = 2 };
        if (widths.len == 4) {
            if (std.mem.eql(u8, widths, &.{ 0, 0, 2, 2 }) and self.mode == .zero) return .{ .ms = 31 };
            if (std.mem.eql(u8, widths, &.{ 1, 1, 2, 2 })) return .{ .ms = 40 };
            if (std.mem.eql(u8, widths, &.{ 1, 1, 1, 1 })) return .{ .ms = 45 };
            if (std.mem.eql(u8, widths, &.{ 2, 2, 2, 2 })) return .{ .ms = 60 };
            return null;
        }
        if (std.mem.eql(u8, widths, &.{ 1, 1 })) return switch (self.mode) {
            .noisy => .{ .ms = 35, .variance = 25 },
            .marginal => .{ .ms = 38 },
            else => .{ .ms = 21 },
        };
        if (std.mem.eql(u8, widths, &.{ 2, 2 })) return .{ .ms = 70 };
        if (std.mem.eql(u8, widths, &.{ 4, 4 })) return .{ .ms = 100 };
        return null;
    }
};

fn healthy() History {
    var history: History = .{};
    for (0..100) |_| history.observe(4, 4);
    return history;
}

test "acceptance history is per request and width zero emits one token" {
    var a = healthy();
    const b: History = .{};
    try testing.expectEqual(@as(f32, 1), a.expected(0));
    try testing.expectEqual(@as(f32, 3), b.expected(4));
    try testing.expect(a.expected(4) > 4.9);
    for (0..100) |_| a.observe(4, 0);
    try testing.expect(a.expected(4) < 3.1);
    try testing.expectEqual(@as(f32, 3), b.expected(4));
}

test "prices a shared round once and selects a profitable narrower width" {
    const history = healthy();
    const rows = [_]Row{ .{ .history = &history }, .{ .history = &history } };
    var fixture: Fixture = .{};
    const decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expect(decision.rate > decision.plain_rate);
    try testing.expect(fixture.calls <= 256);
}

test "poor acceptance selects the real plain candidate" {
    var history: History = .{};
    for (0..100) |_| history.observe(4, 0);
    const rows = [_]Row{ .{ .history = &history }, .{ .history = &history } };
    var fixture: Fixture = .{};
    const decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    try testing.expectEqual(@as(f32, 100), decision.plain_rate);
}

test "rejects a mean win inside measured noise or the switching margin" {
    const history = healthy();
    const rows = [_]Row{ .{ .history = &history }, .{ .history = &history } };
    var fixture = Fixture{ .mode = .noisy };
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.mode = .marginal;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.mode = .ordinary;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
}

test "applies each user's latency constraint to an aggregate winner" {
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history, .latency_ms = 20 }, .{ .history = &history } };
    var fixture: Fixture = .{};
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = 22;
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
}

test "mean cost confidence can confirm a win without narrowing the latency envelope" {
    const Provider = struct {
        bound: f32 = 37,
        samples: u32 = 100,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 20, .samples = 100 };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 35, .variance = 25, .samples = self.samples, .mean_upper_ms = self.bound };
            return null;
        }
    };
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history }, .{ .history = &history } };
    var provider: Provider = .{};
    var decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    try testing.expectEqual(@as(f32, 45), decision.upper_ms);
    rows[0].latency_ms = 44;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = 100;
    provider.samples = 2;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    provider.samples = 100;
    for ([_]f32{ 34, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        provider.bound = bad;
        decision = choose(&rows, &provider);
        try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    }
}

test "mean cost compares against the optimistic ordinary mean rather than a single fast round" {
    const Provider = struct {
        lower: f32 = 19,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 20, .variance = 4, .samples = 100, .mean_lower_ms = self.lower };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 34, .variance = 4, .samples = 100, .mean_upper_ms = 35 };
            return null;
        }
    };
    const history = healthy();
    var rows = [_]Row{ .{ .history = &history }, .{ .history = &history } };
    var provider: Provider = .{};
    var decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, decision.widths[0..2]);
    rows[0].latency_ms = 37;
    decision = choose(&rows, &provider);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    rows[0].latency_ms = 100;
    for ([_]f32{ -1, 0, 21, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        provider.lower = bad;
        decision = choose(&rows, &provider);
        try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    }
}

test "considers bounded width cohorts and zero-width members" {
    var histories: [4]History = @splat(.{});
    var rows: [4]Row = undefined;
    for (&histories, 0..) |*history, i| {
        for (0..100) |_| history.observe(4, if (i < 2) 1 else 4);
        rows[i] = .{ .history = history, .cap = 2 };
    }
    var fixture = Fixture{ .mode = .ragged };
    var decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 1, 1, 2, 2 }, decision.widths[0..4]);
    try testing.expect(fixture.calls <= 256);
    fixture = .{ .mode = .zero };
    decision = choose(&rows, &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 2, 2 }, decision.widths[0..4]);
    try testing.expect(fixture.calls <= 256);
}

test "declines unmeasured rounds and row counts above MAX_ROWS" {
    const history = healthy();
    const rows: [MAX_ROWS + 1]Row = @splat(.{ .history = &history });
    var fixture = Fixture{ .mode = .unknown };
    const decision = choose(rows[0..2], &fixture);
    try testing.expectEqualSlices(u8, &.{ 0, 0 }, decision.widths[0..2]);
    fixture.calls = 0;
    _ = choose(&rows, &fixture);
    try testing.expectEqual(@as(usize, 0), fixture.calls);
}

test "choose and execution scale to MAX_ROWS and reject MAX_ROWS + 1" {
    const WideProvider = struct {
        calls: usize = 0,
        pub fn price(self: *@This(), widths: []const u8) ?Price {
            self.calls += 1;
            if (std.mem.allEqual(u8, widths, 0)) return .{ .ms = 120, .samples = 100 };
            if (std.mem.allEqual(u8, widths, 1)) return .{ .ms = 150, .samples = 100 };
            return null;
        }
    };
    const history = healthy();
    const rows: [MAX_ROWS]Row = @splat(.{ .history = &history, .cap = 4, .latency_ms = std.math.floatMax(f32) });
    var provider: WideProvider = .{};
    const decision = choose(&rows, &provider);
    try testing.expectEqual(@as(usize, MAX_ROWS), decision.n);
    try testing.expect(std.mem.allEqual(u8, decision.widths[0..MAX_ROWS], 1));
    try testing.expect(decision.rate > decision.plain_rate);
    // Wide groups evaluate only plain + uniform base widths (1, 2, 4), staying O(1).
    try testing.expect(provider.calls <= 6);

    const stale_ok: [MAX_ROWS]bool = @splat(false);
    const plan = execution(decision.widths[0..MAX_ROWS], &stale_ok);
    try testing.expectEqual(@as(usize, MAX_ROWS), plan.n);
    try testing.expectEqual(@as(usize, MAX_ROWS), plan.speculative_n);
    try testing.expectEqual(@as(usize, 0), plan.plain_n);

    const over_rows: [MAX_ROWS + 1]Row = @splat(.{ .history = &history });
    provider.calls = 0;
    try testing.expectEqual(@as(usize, 0), choose(&over_rows, &provider).n);
    try testing.expectEqual(@as(usize, 0), provider.calls);
    const over_w: [MAX_ROWS + 1]u8 = @splat(1);
    const over_stale: [MAX_ROWS + 1]bool = @splat(false);
    try testing.expectEqual(@as(usize, 0), execution(&over_w, &over_stale).n);
}

test "a new request starts from the model's calibration, weighted as a prior" {
    var model: Calibration = .{};
    model.observe(4, 3, 5);
    try testing.expectEqual(@as(u8, 5), model.seed().probes);
    for (0..200) |_| model.observe(4, 3, 12);
    const seeded = model.seed();
    try testing.expectEqual(PROBES_DONE, seeded.probes);
    for (0..3) |j| try testing.expectEqual(PRIOR_TRIALS, seeded.history.trials[j]);
    try testing.expectEqual(@as(u16, 0), seeded.history.accepted[3]);
    try testing.expect(seeded.history.trials[3] > 0);
    // A prior the request's own rounds outweigh quickly.
    try testing.expect(seeded.history.expected(3) > 3.5);
    var own = seeded.history;
    for (0..16) |_| own.observe(4, 0);
    try testing.expect(own.expected(3) < 2.5);
    // An empty model seeds an empty request.
    const empty = (Calibration{}).seed();
    try testing.expectEqual(@as(u8, 0), empty.probes);
    try testing.expectEqual(@as(u16, 0), empty.history.trials[0]);
}

pub const Action = enum { plain, prime, speculate };

pub fn action(width: u8, hidden_stale: bool) Action {
    return if (width == 0) .plain else if (hidden_stale) .prime else .speculate;
}

pub fn probeWidth(rounds: u8, remaining: u32, cap: u8) ?u8 {
    if (remaining < PROBE_MIN_REMAINING or rounds >= PROBES_DONE) return null;
    const width: u8 = if (rounds < 4) 1 else if (rounds < PROBES_NARROW) 2 else 4;
    return if (width <= cap) width else null;
}

pub fn shouldProbe(decision: Decision, rounds: u8) bool {
    if (rounds < PROBES_NARROW) return true;
    for (decision.widths[0..decision.n]) |width| if (width > 0) return false;
    return true;
}

const RECOVERY_GAP: u32 = 48;
const RECOVERY_BURST = 4;
const RETRY_GAP = RECOVERY_GAP * 8;

// Even a perfect burst must be able to turn its measured width into a winning choice.
// Use mean costs here so noisy or unpriced widths still get a chance to recover.
pub fn recoveryCanWin(rows: []const Row, widths: []const u8, plain: Price, probe: Price) bool {
    if (!validPrice(plain) or !validPrice(probe)) return true;
    var tokens: f32 = 0;
    for (rows, widths) |row, width| {
        if (width == 0 or width > MAX_DEPTH or row.history.trials[width - 1] < MIN_SAMPLES) return true;
        var optimistic = row.history.*;
        for (0..RECOVERY_BURST) |_| optimistic.observe(width, width);
        tokens += optimistic.expected(width);
    }
    return tokens * plain.ms > required_speedup * @as(f32, @floatFromInt(rows.len)) * probe.ms;
}

pub const Recovery = struct {
    last_spec_tokens: u32 = 0,
    rounds: u8 = 0,
    burst: u8 = 0,

    fn retryGap(self: Recovery) u32 {
        return if (self.rounds >= RECOVERY_BURST) RETRY_GAP else RECOVERY_GAP;
    }

    pub fn mayDefer(self: Recovery, completed: u32) bool {
        // Count the first retry from the start of plain decode, as width() does.
        return self.last_spec_tokens == 0 and completed < RETRY_GAP;
    }

    // Once plain decode discards the hidden state, reprime only after the same gap as recovery.
    pub fn cooling(self: Recovery, completed: u32, stale: bool) bool {
        return stale and self.last_spec_tokens != 0 and completed -| self.last_spec_tokens < self.retryGap();
    }

    pub fn width(self: Recovery, completed: u32, remaining: u32, cap: u8, probes: u8) ?u8 {
        if (probes < PROBES_NARROW or remaining < 96 or cap == 0 or self.rounds >= 8) return null;
        // A burst that lost measured the same acceptance four times: retry once the output has moved on.
        if (self.burst == 0 and completed -| self.last_spec_tokens < self.retryGap()) return null;
        return @min(2, cap);
    }

    pub fn observe(self: *Recovery, completed: u32, recovering: bool) void {
        self.last_spec_tokens = completed;
        if (recovering) self.rounds +|= 1;
        // Four rounds leave three recurring observations after the transition.
        self.burst = if (recovering) (self.burst + 1) % RECOVERY_BURST else 0;
    }
};

test "zero dispatches plain and stale hidden must prime before speculation" {
    try testing.expectEqual(Action.plain, action(0, false));
    try testing.expectEqual(Action.plain, action(0, true));
    try testing.expectEqual(Action.prime, action(2, true));
    try testing.expectEqual(Action.speculate, action(2, false));
}

test "calibration is bounded and declines near the token budget" {
    try testing.expectEqual(@as(?u8, 1), probeWidth(0, 300, 4));
    try testing.expectEqual(@as(?u8, 1), probeWidth(3, 300, 4));
    try testing.expectEqual(@as(?u8, 2), probeWidth(4, 300, 4));
    try testing.expectEqual(@as(?u8, 2), probeWidth(11, 300, 4));
    try testing.expectEqual(@as(?u8, 4), probeWidth(12, 300, 4));
    try testing.expect(probeWidth(16, 300, 4) == null);
    try testing.expectEqual(@as(?u8, 1), probeWidth(0, 32, 4));
    try testing.expect(probeWidth(0, 31, 4) == null);
    try testing.expect(probeWidth(4, 300, 1) == null);
    try testing.expect(probeWidth(12, 300, 2) == null);
}

test "calibration reaches width two then stops before a losing wider probe" {
    var decision = Decision{ .n = 4 };
    try testing.expect(shouldProbe(decision, 3));
    decision.widths[0] = 2;
    try testing.expect(shouldProbe(decision, 11));
    try testing.expect(!shouldProbe(decision, 12));
    decision.widths[0] = 0;
    try testing.expect(shouldProbe(decision, 12));
}

test "group recovery retries narrow depths after ordinary output and bounds its work" {
    var recovery: Recovery = .{};
    recovery.observe(30, false);
    try testing.expect(recovery.width(77, 200, 4, 12) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(78, 200, 4, 12));
    for (0..4) |round| {
        const completed: u32 = 78 + @as(u32, @intCast(round)) * 2;
        try testing.expectEqual(@as(?u8, 2), recovery.width(completed, 200, 4, 12));
        recovery.observe(completed + 2, true);
    }
    try testing.expect(recovery.width(86, 200, 4, 12) == null);
    try testing.expect(recovery.width(134, 160, 4, 12) == null);
    try testing.expect(recovery.width(469, 160, 4, 12) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(470, 160, 4, 12));
    for (0..4) |round| recovery.observe(472 + @as(u32, @intCast(round)) * 2, true);
    try testing.expect(recovery.width(200, 100, 4, 12) == null);
}

test "group recovery respects calibration caps and remaining output" {
    const recovery: Recovery = .{};
    try testing.expect(recovery.width(100, 200, 4, 11) == null);
    try testing.expect(recovery.width(100, 95, 4, 12) == null);
    try testing.expect(recovery.width(100, 200, 0, 12) == null);
    try testing.expectEqual(@as(?u8, 1), recovery.width(100, 96, 1, 12));
    try testing.expectEqual(@as(?u8, 2), recovery.width(100, 96, 2, 12));
}

test "sustained speculation ends a recovery burst and restarts the idle requirement" {
    var recovery: Recovery = .{};
    recovery.observe(100, true);
    try testing.expectEqual(@as(?u8, 2), recovery.width(101, 200, 4, 12));
    recovery.observe(103, false);
    try testing.expect(recovery.width(104, 200, 4, 12) == null);
    try testing.expectEqual(@as(?u8, 2), recovery.width(151, 200, 4, 12));
    try testing.expectEqual(@as(u8, 1), recovery.rounds);
}

pub const DEFAULT_ENABLED = true;
pub var enabled_override: ?bool = null;

pub fn enabled() bool {
    return enabled_override orelse DEFAULT_ENABLED;
}

pub const LATENCY_MS: f32 = 100;

pub const Execution = struct {
    n: usize = 0,
    prime: bool = false,
    plain: [MAX_ROWS]usize = undefined,
    speculative: [MAX_ROWS]usize = undefined,
    plain_n: usize = 0,
    speculative_n: usize = 0,
    capture: [MAX_ROWS]bool = @splat(false),
};

pub fn execution(widths: []const u8, stale: []const bool) Execution {
    if (widths.len == 0 or widths.len > MAX_ROWS or stale.len != widths.len) return .{};
    var result = Execution{ .n = widths.len };
    for (widths, stale) |width, hidden_stale| {
        if (width > MAX_DEPTH) return .{};
        result.prime = result.prime or action(width, hidden_stale) == .prime;
    }
    for (widths, 0..) |width, row| {
        if (result.prime or width == 0) {
            result.plain[result.plain_n] = row;
            result.plain_n += 1;
            result.capture[row] = result.prime and width > 0;
        } else {
            result.speculative[result.speculative_n] = row;
            result.speculative_n += 1;
        }
    }
    return result;
}

test "execution keeps zero rows in one plain tick and positive rows in one verify group" {
    const plan = execution(&.{ 0, 2, 0, 4 }, &.{ true, false, true, false });
    try testing.expectEqual(@as(usize, 2), plan.plain_n);
    try testing.expectEqual(@as(usize, 2), plan.speculative_n);
    try testing.expectEqualSlices(usize, &.{ 0, 2 }, plan.plain[0..plan.plain_n]);
    try testing.expectEqualSlices(usize, &.{ 1, 3 }, plan.speculative[0..plan.speculative_n]);
    try testing.expect(!plan.prime);
    try testing.expectEqualSlices(bool, &.{ false, false, false, false }, plan.capture[0..4]);
}

test "execution primes fresh hidden before any selected row speculates" {
    const plan = execution(&.{ 0, 2, 4 }, &.{ false, true, false });
    try testing.expect(plan.prime);
    try testing.expectEqual(@as(usize, 0), plan.speculative_n);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, plan.plain[0..plan.plain_n]);
    try testing.expectEqualSlices(bool, &.{ false, true, true }, plan.capture[0..3]);
    const overflow: [MAX_ROWS + 1]u8 = @splat(1);
    const stale: [MAX_ROWS + 1]bool = @splat(false);
    try testing.expectEqual(@as(usize, 0), execution(&overflow, &stale).n);
}

pub const Entry = enum { wait_predraft, drain, choose };

pub fn entry(pending_pipeline: bool, pending_draft: bool) Entry {
    return if (pending_draft) .wait_predraft else if (pending_pipeline) .drain else .choose;
}

test "entry drains a returning plain pipeline so new MTP rows can regroup" {
    try testing.expectEqual(Entry.drain, entry(true, false));
    try testing.expectEqual(Entry.wait_predraft, entry(false, true));
    try testing.expectEqual(Entry.wait_predraft, entry(true, true));
    try testing.expectEqual(Entry.choose, entry(false, false));
}

test "eight capped rows price each distinct cohort once" {
    const Prices = struct {
        seen: [256]u8 = @splat(0),

        fn price(self: *@This(), widths: []const u8) ?Price {
            var mask: u8 = 0;
            for (widths) |width| mask = (mask << 1) | width;
            self.seen[mask] += 1;
            return .{ .ms = if (mask == 0x3f) 10 else 20, .samples = 100 };
        }
    };
    const h = healthy();
    const rows: [8]Row = @splat(.{ .history = &h, .cap = 1 });
    var prices: Prices = .{};
    const decision = choose(&rows, &prices);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1, 1, 1, 1, 1 }, decision.widths[0..8]);
    try testing.expectEqual(1, prices.seen[0xff]);
    try testing.expectEqual(1, prices.seen[0x7f]);
    try testing.expectEqual(16, std.mem.count(u8, &prices.seen, &.{1}));
}

test "eight rows cool down after a speculative exit before priming again" {
    var recovery: Recovery = .{};
    try testing.expect(!recovery.cooling(2, true));
    recovery.observe(150, false);
    try testing.expect(recovery.cooling(151, true));
    try testing.expect(recovery.cooling(197, true));
    try testing.expect(!recovery.cooling(198, true));
    try testing.expect(!recovery.cooling(151, false));
    recovery.observe(210, true);
    try testing.expect(recovery.cooling(212, true));
    try testing.expectEqual(@as(?u8, 2), recovery.width(212, 200, 4, 16));
}

test "eight rows leave room to retry recovery in a 512-token response" {
    const recovery = Recovery{};
    try testing.expect(recovery.mayDefer(60));
    try testing.expect(!recovery.mayDefer(384));
    try testing.expectEqual(@as(?u8, 2), recovery.width(384, 512 - 384, 2, PROBES_DONE));
}

test "eight rows respect the longer recovery gap after a losing burst" {
    var recovery: Recovery = .{};
    for (0..4) |i| recovery.observe(50 + @as(u32, @intCast(i)), true);
    try testing.expect(recovery.cooling(436, true));
    try testing.expect(!recovery.cooling(437, true));
    try testing.expect(!recovery.cooling(54, false));
}
