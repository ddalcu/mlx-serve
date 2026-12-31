//! Grouped DFlash: lanes a round carries, rows each lane verifies, and what the rounds bought.

const std = @import("std");

pub const MAX_LANES: usize = @import("dflash/lanes.zig").MAX_LANES;
pub const VERIFY_ROWS: u32 = 16;

pub const Width = struct { block: u32, drafts: u32 };

pub fn widthFor(n: usize, block_size: u32, causal: bool) ?Width {
    if (n < 2 or n > MAX_LANES) return null;
    const rows = @min(VERIFY_ROWS / @as(u32, @intCast(n)), block_size);
    if (rows < 2) return null;
    return .{ .block = if (causal) rows else block_size, .drafts = rows - 1 };
}

pub fn nextGroup(left: usize) usize {
    if (left <= MAX_LANES) return left;
    return std.math.divCeil(usize, left, std.math.divCeil(usize, left, MAX_LANES) catch unreachable) catch unreachable;
}

pub const WARMUP_ROUNDS: u64 = 8;
pub const YIELD_GATE_MIN_LANES: usize = 3;

/// What a shared round costs in batched plain steps on an M5 Ultra: a lane keeping fewer tokens decodes faster plain.
pub fn breakEven(n_lanes: usize) f32 {
    return if (n_lanes == 3) 2.25 else 2.0;
}

pub const Spent = struct { draft_ns: u64, round_ns: u64 };

pub const PerWidth = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    draft_ns: u64 = 0,
    round_ns: u64 = 0,

    pub fn tokensPerRound(self: *const PerWidth) f64 {
        return ratio(self.rounds + self.accepted, self.rounds);
    }

    pub fn msPerRound(self: *const PerWidth) f64 {
        return ratio(self.round_ns, self.rounds) / std.time.ns_per_ms;
    }

    pub fn draftMsPerRound(self: *const PerWidth) f64 {
        return ratio(self.draft_ns, self.rounds) / std.time.ns_per_ms;
    }
};

fn ratio(a: u64, b: u64) f64 {
    return if (b == 0) 0 else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
}

pub const Stats = struct {
    by_lanes: [MAX_LANES + 1]PerWidth = @splat(.{}),
    lost: bool = false,
    refused: bool = false,

    pub fn sharesAt(self: *const Stats, n_lanes: usize) bool {
        return !self.refused and (!self.lost or n_lanes < YIELD_GATE_MIN_LANES);
    }

    pub fn total(self: *const Stats) PerWidth {
        var t = PerWidth{};
        for (self.by_lanes) |w| inline for (@typeInfo(PerWidth).@"struct".field_names) |name| {
            @field(t, name) += @field(w, name);
        };
        return t;
    }

    pub fn record(self: *Stats, n_lanes: usize, drafted: u32, accepted: u32, spent: Spent) void {
        const w = &self.by_lanes[n_lanes];
        w.rounds += 1;
        w.drafted += drafted;
        w.accepted += accepted;
        w.draft_ns += spent.draft_ns;
        w.round_ns += spent.round_ns;
    }
};

pub fn loses(group: []const *const Stats) bool {
    if (group.len < YIELD_GATE_MIN_LANES) return false;
    var tokens_per_group_round: f64 = 0;
    for (group) |g| {
        const w = &g.by_lanes[group.len];
        if (g.lost or w.rounds < WARMUP_ROUNDS) return false;
        tokens_per_group_round += w.tokensPerRound();
    }
    return tokens_per_group_round < breakEven(group.len) * @as(f64, @floatFromInt(group.len));
}

const testing = std.testing;

test "widthFor: two lanes verify 8 rows each, three 5, four 4, and no other count groups" {
    try testing.expectEqual(Width{ .block = 16, .drafts = 7 }, widthFor(2, 16, false).?);
    try testing.expectEqual(Width{ .block = 16, .drafts = 4 }, widthFor(3, 16, false).?);
    try testing.expectEqual(Width{ .block = 16, .drafts = 3 }, widthFor(4, 16, false).?);
    for ([_]usize{ 0, 1, 5 }) |n| try testing.expectEqual(@as(?Width, null), widthFor(n, 16, false));
}

test "widthFor: a short block caps the drafts, a causal drafter runs only the rows it verifies" {
    try testing.expectEqual(Width{ .block = 4, .drafts = 3 }, widthFor(2, 4, false).?);
    try testing.expectEqual(Width{ .block = 8, .drafts = 7 }, widthFor(2, 16, true).?);
    try testing.expectEqual(@as(?Width, null), widthFor(2, 1, false));
}

test "nextGroup: more lanes than a round carries split without leaving one alone" {
    for (2..33) |total| {
        var left = total;
        while (left > 0) {
            const g = nextGroup(left);
            try testing.expect(g >= 2 and g <= MAX_LANES);
            left -= g;
        }
    }
    try testing.expectEqual(@as(usize, 1), nextGroup(1));
    try testing.expectEqual(@as(usize, 3), nextGroup(5));
}

fn rounds(st: *Stats, n_lanes: usize, count: u64, accepted: u32) void {
    for (0..count) |_| st.record(n_lanes, widthFor(n_lanes, 16, false).?.drafts, accepted, .{ .draft_ns = 1, .round_ns = 2 });
}

test "loses: three and four lanes are judged on their mean yield, once each has warmed up at that width" {
    for ([_]usize{ 3, 4 }) |n| {
        var weak: [MAX_LANES]Stats = @splat(.{});
        var group: [MAX_LANES]*const Stats = undefined;
        for (&weak, &group) |*w, *g| {
            rounds(w, n, WARMUP_ROUNDS, 0);
            g.* = w;
        }
        try testing.expect(loses(group[0..n]));
        var newest = Stats{};
        rounds(&newest, n, WARMUP_ROUNDS - 1, 0);
        group[n - 1] = &newest;
        try testing.expect(!loses(group[0..n]));
        rounds(&newest, n, 1, 0);
        try testing.expect(loses(group[0..n]));
        var strong = Stats{};
        rounds(&strong, n, WARMUP_ROUNDS, 3);
        group[n - 1] = &strong;
        group[n - 2] = &strong;
        try testing.expect(!loses(group[0..n]));
    }
}

test "loses: two tokens a lane pay for a round of four and not for a round of three" {
    for ([_]usize{ 3, 4 }) |n| {
        var st = Stats{};
        rounds(&st, n, WARMUP_ROUNDS, 1);
        const group: [MAX_LANES]*const Stats = @splat(&st);
        try testing.expectEqual(n == 3, loses(group[0..n]));
    }
}

test "loses: a new lane is not judged on its neighbours' history, nor outweighed by it once warm" {
    var old: [3]Stats = @splat(.{});
    for (&old) |*o| {
        rounds(o, 4, 50, 0);
        rounds(o, 4, 50, 1);
    }
    var new = Stats{};
    const group = [_]*const Stats{ &old[0], &old[1], &old[2], &new };
    for (0..WARMUP_ROUNDS) |_| {
        try testing.expect(!loses(&group));
        rounds(&new, 4, 1, 3);
    }
    try testing.expect(!loses(&group));
}

test "loses: rounds at one width never decide another" {
    var weak_pair: [4]Stats = @splat(.{});
    var strong_pair: [4]Stats = @splat(.{});
    for (&weak_pair, &strong_pair) |*w, *s| {
        rounds(w, 2, 100, 0);
        rounds(s, 2, 100, 7);
    }
    const weak_group = [_]*const Stats{ &weak_pair[0], &weak_pair[1], &weak_pair[2], &weak_pair[3] };
    const strong_group = [_]*const Stats{ &strong_pair[0], &strong_pair[1], &strong_pair[2], &strong_pair[3] };
    try testing.expect(!loses(&weak_group));
    for (&weak_pair, &strong_pair) |*w, *s| {
        rounds(w, 4, WARMUP_ROUNDS, 1);
        rounds(s, 4, WARMUP_ROUNDS, 0);
    }
    try testing.expect(!loses(&weak_group));
    try testing.expect(loses(&strong_group));
}

test "loses: two lanes keep sharing at any yield, and a wider group's verdict does not part them" {
    var a = Stats{};
    var b = Stats{};
    rounds(&a, 2, 1000, 0);
    rounds(&b, 2, 1000, 0);
    try testing.expect(!loses(&.{ &a, &b }));
    a.lost = true;
    try testing.expect(a.sharesAt(2) and !a.sharesAt(3) and !a.sharesAt(4));
    b.refused = true;
    for ([_]usize{ 2, 3, 4 }) |n| try testing.expect(!b.sharesAt(n));
}

test "Stats: each width keeps its own yield and wall, the total sums them" {
    var st = Stats{};
    st.record(2, 7, 3, .{ .draft_ns = 4 * std.time.ns_per_ms, .round_ns = 30 * std.time.ns_per_ms });
    st.record(2, 7, 1, .{ .draft_ns = 6 * std.time.ns_per_ms, .round_ns = 40 * std.time.ns_per_ms });
    st.record(4, 3, 0, .{ .draft_ns = 5 * std.time.ns_per_ms, .round_ns = 50 * std.time.ns_per_ms });
    try testing.expectEqual(@as(f64, 3), st.by_lanes[2].tokensPerRound());
    try testing.expectEqual(@as(f64, 35), st.by_lanes[2].msPerRound());
    try testing.expectEqual(@as(f64, 5), st.by_lanes[2].draftMsPerRound());
    try testing.expectEqual(@as(f64, 1), st.by_lanes[4].tokensPerRound());
    try testing.expectEqual(@as(f64, 50), st.by_lanes[4].msPerRound());
    try testing.expectEqual(@as(f64, 0), st.by_lanes[3].tokensPerRound());
    const t = st.total();
    try testing.expectEqual(@as(u64, 3), t.rounds);
    try testing.expectEqual(@as(u64, 17), t.drafted);
    try testing.expectEqual(@as(u64, 4), t.accepted);
}
