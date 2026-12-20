const std = @import("std");
const testing = std.testing;

/// Typical acceptance: draft x is kept iff p(x) > min(eps, delta * e^-H(p)). The default eps 1 is no
/// cap (the rule Qwen and MiMo were measured on, and what `--mtp-typical` and a model's setting give).
/// An eps below 1 is Medusa's form (eps its posterior_threshold, delta its posterior_alpha; Medusa's
/// standard pair is eps 0.09, delta 0.3); a served drafter's `NativeDrafter.default_typical` may name one.
pub const Typical = struct { delta: f32, eps: f32 = 1.0 };

/// Installed once before generation. Exact remains the default route.
pub const Mode = union(enum) {
    exact,
    typical: Typical,
    tokenv3: f32,
    /// Plasm's coupled 1-uniform rule (ROCm/plasm #103): each verify row
    /// draws ONE categorical from its filtered target row, the draft is
    /// kept where the draw IS the draft, and the disagreeing draw is the
    /// emission — every emitted token is an exact draw from its row's p
    /// (lossless, like exact) while consuming exactly one keyed draw per
    /// emitted token, so a seeded request's output cannot move with batch
    /// composition or with speculation on/off. Acceptance is the target
    /// mass on the drafted token instead of min(1, p/q), which trades a
    /// few accepted drafts for the invariance and drops the q rows and
    /// the reject residual entirely.
    coupled,
};

/// What an acceptance graph reads: `value` is typical's delta or TokenV3's alpha (exact reads
/// nothing), `eps` typical's cap. Built from the Mode by `param`, the one place the pair is read.
pub const Param = struct { value: f32 = 0, eps: f32 = 1.0 };

pub fn param(mode: Mode) Param {
    return switch (mode) {
        .exact, .coupled => .{},
        .typical => |t| .{ .value = t.delta, .eps = t.eps },
        .tokenv3 => |alpha| .{ .value = alpha },
    };
}

pub fn parse(typical_raw: ?[]const u8, tokenv3_raw: ?[]const u8, coupled: bool) !Mode {
    const n_modes: u8 = @as(u8, @intFromBool(typical_raw != null)) + @intFromBool(tokenv3_raw != null) + @intFromBool(coupled);
    if (n_modes > 1) return error.ConflictingAcceptanceModes;
    if (coupled) return .coupled;
    if (typical_raw) |raw| {
        const delta = std.fmt.parseFloat(f32, raw) catch return error.InvalidAcceptanceValue;
        if (!std.math.isFinite(delta) or delta <= 0) return error.InvalidAcceptanceValue;
        return .{ .typical = .{ .delta = delta } };
    }
    if (tokenv3_raw) |raw| {
        const alpha = std.fmt.parseFloat(f32, raw) catch return error.InvalidAcceptanceValue;
        if (!std.math.isFinite(alpha) or alpha < 0 or alpha > 1) return error.InvalidAcceptanceValue;
        return .{ .tokenv3 = alpha };
    }
    return .exact;
}

pub const DEFAULT_TYPICAL_DELTA: f32 = 0.2;
pub const DEFAULT_TOKENV3_ALPHA: f32 = 0.95;

/// The per-model settings vocabulary: a mode by name at its default threshold.
pub fn fromName(s: []const u8) ?Mode {
    if (std.mem.eql(u8, s, "exact")) return .exact;
    if (std.mem.eql(u8, s, "typical")) return .{ .typical = .{ .delta = DEFAULT_TYPICAL_DELTA } };
    if (std.mem.eql(u8, s, "tokenv3")) return .{ .tokenv3 = DEFAULT_TOKENV3_ALPHA };
    if (std.mem.eql(u8, s, "coupled")) return .coupled;
    return null;
}

pub fn name(mode: Mode) []const u8 {
    return switch (mode) {
        .exact => "exact",
        .typical => "typical",
        .tokenv3 => "tokenv3",
        .coupled => "coupled",
    };
}

/// CPU oracle for the batched GPU entropy graph. `p` is sampler-filtered and
/// normalized; zero-mass entries make no contribution to Shannon entropy.
pub fn typicalThreshold(p: []const f64, delta: f64, eps: f64) f64 {
    var entropy: f64 = 0;
    for (p) |mass| if (mass > 0) {
        entropy -= mass * @log(mass);
    };
    return @min(eps, delta * @exp(-entropy));
}

pub fn typicalAccept(p_draft: f32, threshold: f32) bool {
    if (!std.math.isFinite(p_draft) or !std.math.isFinite(threshold)) return false;
    return if (threshold >= 1.0) p_draft >= 1.0 else p_draft > threshold;
}

pub fn tokenV3Deferred(p_draft: f64, peak_p: f64, alpha: f64) bool {
    return p_draft < peak_p * (1.0 - alpha);
}

/// Equation 11 target for the TokenV3 verifier. Used as a CPU oracle for the
/// GPU graph, which computes the same array without a host synchronization.
pub fn tokenV3Target(p: []const f64, q: []const f64, alpha: f64, pi: []f64) !void {
    if (p.len == 0 or q.len != p.len or pi.len != p.len) return error.InvalidDistributionShape;
    if (!std.math.isFinite(alpha) or alpha < 0 or alpha > 1) return error.InvalidAcceptanceValue;
    var peak: f64 = 0;
    for (p) |mass| peak = @max(peak, mass);
    var eta: f64 = 0;
    for (p, q) |p_mass, q_mass| {
        if (tokenV3Deferred(p_mass, peak, alpha)) eta += q_mass;
    }
    for (p, q, pi) |p_mass, q_mass, *target_mass| {
        target_mass.* = (if (tokenV3Deferred(p_mass, peak, alpha)) @as(f64, 0) else q_mass) + p_mass * eta;
    }
}

pub fn specAcceptProb(p_draft: f32, q_draft: f32) f32 {
    if (!std.math.isFinite(p_draft) or p_draft <= 0) return 0;
    if (!std.math.isFinite(q_draft)) return 0;
    return @min(1.0, p_draft / @max(q_draft, 1e-12));
}

/// These three entrypoints are bound on the Generator at construction, so
/// the measured per-token loop has no mode switch or mode validation.
pub const PrefixFn = *const fn ([]const f32, ?[]const f32, ?[]const bool, *std.Random.DefaultPrng) u32;

pub fn exactPrefix(p: []const f32, q: ?[]const f32, _: ?[]const bool, prng: *std.Random.DefaultPrng) u32 {
    var accepted: u32 = 0;
    for (p, 0..) |mass, k| {
        const accept_prob = if (q) |proposal| specAcceptProb(mass, proposal[k]) else @min(1.0, mass);
        if (prng.random().float(f32) >= accept_prob) break;
        accepted += 1;
    }
    return accepted;
}

pub fn typicalPrefix(p: []const f32, threshold_opt: ?[]const f32, _: ?[]const bool, _: *std.Random.DefaultPrng) u32 {
    const threshold = threshold_opt.?; // installed typical graph always supplies it
    var accepted: u32 = 0;
    for (p, threshold) |mass, floor| {
        if (!typicalAccept(mass, floor)) break;
        accepted += 1;
    }
    return accepted;
}

pub fn tokenV3Prefix(pi_draft: []const f32, q: ?[]const f32, deferred_opt: ?[]const bool, prng: *std.Random.DefaultPrng) u32 {
    const deferred = deferred_opt.?; // installed TokenV3 graph always supplies it
    var accepted: u32 = 0;
    for (pi_draft, deferred, 0..) |mass, is_deferred, k| {
        if (is_deferred) {
            const density = if (q) |proposal| proposal[k] else 1.0;
            if (prng.random().float(f32) >= specAcceptProb(mass, density)) break;
        }
        accepted += 1;
    }
    return accepted;
}

test "typical 0.2 uses the filtered-row entropy and strict floor" {
    const p = [_]f64{ 0.5, 0.5, 0.0 };
    try testing.expectApproxEqAbs(@as(f64, 0.1), typicalThreshold(&p, 0.2, 1.0), 1e-12);
    try testing.expect(!typicalAccept(0.1, 0.1));
    try testing.expect(typicalAccept(0.100001, 0.1));
    try testing.expectApproxEqAbs(@as(f64, 0.2), typicalThreshold(&[_]f64{ 1.0, 0.0 }, 0.2, 1.0), 1e-12);
}

test "TokenV3 0.95 uses the full effective target for sampled q" {
    const p = [_]f64{ 0.8, 0.19, 0.01 };
    const q = [_]f64{ 0.1, 0.2, 0.7 };
    var pi: [3]f64 = undefined;
    try tokenV3Target(&p, &q, 0.95, &pi);
    try testing.expectApproxEqAbs(@as(f64, 0.66), pi[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.333), pi[1], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.007), pi[2], 1e-12);
    try testing.expect(!tokenV3Deferred(p[1], 0.8, 0.95));
    try testing.expect(tokenV3Deferred(p[2], 0.8, 0.95));
    try testing.expectApproxEqAbs(@as(f64, 0.01), @as(f64, @floatCast(specAcceptProb(@floatCast(pi[2]), @floatCast(q[2])))), 1e-6);
}

test "acceptance launch settings are exclusive and bounded" {
    try testing.expectEqual(Mode.exact, try parse(null, null, false));
    try testing.expectEqual(Mode{ .typical = .{ .delta = 0.2, .eps = 1.0 } }, try parse("0.2", null, false));
    try testing.expectEqual(Mode{ .typical = .{ .delta = 1.5, .eps = 1.0 } }, try parse("1.5", null, false));
    try testing.expectEqual(Mode{ .tokenv3 = 0.95 }, try parse(null, "0.95", false));
    try testing.expectEqual(Mode.coupled, try parse(null, null, true));
    try testing.expectError(error.ConflictingAcceptanceModes, parse("0.2", "0.95", false));
    try testing.expectError(error.ConflictingAcceptanceModes, parse(null, "0.95", true));
    try testing.expectError(error.ConflictingAcceptanceModes, parse("0.2", null, true));
    try testing.expectError(error.InvalidAcceptanceValue, parse("0", null, false));
    try testing.expectError(error.InvalidAcceptanceValue, parse(null, "1.1", false));
}

test "the graph reads typical's pair from the mode, and nothing for exact" {
    // The model setting and --mtp-typical alone keep the uncapped rule (eps 1).
    try testing.expectEqual(Mode{ .typical = .{ .delta = 0.2, .eps = 1.0 } }, fromName("typical").?);
    try testing.expectEqual(Param{ .value = 0.2, .eps = 1.0 }, param(fromName("typical").?));
    try testing.expectEqual(Param{ .value = 0.3, .eps = 0.09 }, param(.{ .typical = .{ .delta = 0.3, .eps = 0.09 } }));
    try testing.expectEqual(Param{ .value = 0.95, .eps = 1.0 }, param(.{ .tokenv3 = 0.95 }));
    try testing.expectEqual(Param{}, param(.exact));
    try testing.expectEqual(Param{}, param(.coupled));
    try testing.expectEqual(Mode.coupled, fromName("coupled").?);
}

test "typical's eps caps the floor: a confident row's floor is eps, not delta" {
    // H = 0: delta * e^0 = 0.3, capped at 0.09, so p 0.2 is kept under the cap and rejected without it.
    const confident = [_]f64{ 1.0, 0.0 };
    try testing.expectApproxEqAbs(@as(f64, 0.09), typicalThreshold(&confident, 0.3, 0.09), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.3), typicalThreshold(&confident, 0.3, 1.0), 1e-12);
    try testing.expect(typicalAccept(0.2, @floatCast(typicalThreshold(&confident, 0.3, 0.09))));
    try testing.expect(!typicalAccept(0.2, @floatCast(typicalThreshold(&confident, 0.3, 1.0))));
    // A flat row (H = log 4): delta * e^-H = 0.075 sits under the cap, which then does nothing.
    const flat = [_]f64{ 0.25, 0.25, 0.25, 0.25 };
    try testing.expectApproxEqAbs(@as(f64, 0.075), typicalThreshold(&flat, 0.3, 0.09), 1e-12);
}

test "typical and TokenV3 keep-path decisions consume no acceptance coin" {
    var baseline = std.Random.DefaultPrng.init(5512);
    var typical_rng = std.Random.DefaultPrng.init(5512);
    var cascade_rng = std.Random.DefaultPrng.init(5512);
    try testing.expectEqual(@as(u32, 2), typicalPrefix(&.{ 0.8, 0.2 }, &.{ 0.1, 0.1 }, null, &typical_rng));
    try testing.expectEqual(@as(u32, 2), tokenV3Prefix(&.{ 0.8, 0.2 }, &.{ 0.1, 0.2 }, &.{ false, false }, &cascade_rng));
    const expected = baseline.random().float(f32);
    try testing.expectEqual(expected, typical_rng.random().float(f32));
    try testing.expectEqual(expected, cascade_rng.random().float(f32));
}

test "TokenV3 deferred path uses pi over q and stops at first rejection" {
    var rng = std.Random.DefaultPrng.init(1);
    const accepted = tokenV3Prefix(&.{ 0.66, 0.007, 0.8 }, &.{ 0.1, 0.7, 0.1 }, &.{ false, true, false }, &rng);
    try testing.expectEqual(@as(u32, 1), accepted);
}

test "specAcceptProb and typicalAccept guard non-finite inputs and eps=1.0 boundary" {
    const nan32 = std.math.nan(f32);
    const inf32 = std.math.inf(f32);
    try testing.expectEqual(@as(f32, 0), specAcceptProb(nan32, 0.5));
    try testing.expectEqual(@as(f32, 0), specAcceptProb(0.5, nan32));
    try testing.expectEqual(@as(f32, 0), specAcceptProb(0.0, 0.5));
    try testing.expectEqual(@as(f32, 0), specAcceptProb(-0.1, 0.5));
    try testing.expectEqual(@as(f32, 0), specAcceptProb(inf32, 0.5));
    try testing.expectEqual(@as(f32, 0), specAcceptProb(0.5, inf32));

    try testing.expect(!typicalAccept(nan32, 0.5));
    try testing.expect(!typicalAccept(0.5, nan32));
    try testing.expect(!typicalAccept(inf32, 0.5));
    try testing.expect(!typicalAccept(0.5, inf32));
    try testing.expect(typicalAccept(1.0, 1.0));
    try testing.expect(!typicalAccept(0.9999, 1.0));
    try testing.expect(!typicalAccept(0.5, 0.5));
    try testing.expect(typicalAccept(0.5001, 0.5));
}
