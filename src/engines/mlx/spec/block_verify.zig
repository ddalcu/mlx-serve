//! Exact block-level draft verification (Sun et al., ICML 2024) in fp64.
//! Preserves the exact marginal target distribution over both general stochastic proposals and one-hot drafts.
const std = @import("std");
const testing = std.testing;

/// Maximum drafts supported in a single block verification round (matches `PendingAccept` / `MAX_ROWS`).
pub const MAX_BLOCK: usize = 16;

/// Outcome of a single verification round: `accepted` draft tokens kept, followed by `next_token`.
pub const Verdict = struct {
    accepted: u32,
    next_token: u32,
};

/// Unnormalized residual target mass `t_mass = sum_v [eta * p(v) - q(v)]_+` and rejected proposal mass
/// `s_mass = sum_v [q(v) - eta * p(v)]_+`. Always satisfies `0 <= t_mass <= s_mass` and `s_mass - t_mass = 1 - eta`.
pub const ResidualMass = struct {
    t_mass: f64,
    s_mass: f64,
};

/// Capped prefix likelihood ratios `eta[0..k+1]` in `[0, 1]`:
/// `eta[0] = 1`, `eta[i + 1] = min(1, eta[i] * p_draft[i] / q_draft[i])`.
/// Null `q_draft` represents one-hot proposals (`q_draft[i] = 1`), giving `eta[i + 1] = prod_{m<=i} p_draft[m]`.
/// Non-finite or non-positive densities fail closed to `0`.
pub fn computePrefixRatios(p_draft: []const f64, q_draft: ?[]const f64, eta_out: []f64) void {
    const k = p_draft.len;
    std.debug.assert(eta_out.len >= k + 1);
    if (q_draft) |q| std.debug.assert(q.len == k);
    eta_out[0] = 1.0;
    for (0..k) |i| {
        const pi = p_draft[i];
        const qi: f64 = if (q_draft) |q| q[i] else 1.0;
        if (!std.math.isFinite(pi) or pi <= 0.0 or !std.math.isFinite(qi) or qi <= 0.0) {
            eta_out[i + 1] = 0.0;
        } else {
            const next = eta_out[i] * (pi / qi);
            eta_out[i + 1] = if (std.math.isFinite(next) and next > 0.0) @min(1.0, next) else 0.0;
        }
    }
}

/// Residual vector `res_out[v] = max(eta * p_row[v] - q_row[v], 0)` and its `(t_mass, s_mass)` totals.
/// When `q_row == null`, `q` is the one-hot point mass at `draft_id`.
pub fn computeResidual(eta: f64, p_row: []const f64, q_row: ?[]const f64, draft_id: u32, res_out: []f64) ResidualMass {
    std.debug.assert(res_out.len == p_row.len);
    if (q_row) |q| std.debug.assert(q.len == p_row.len);
    const e = if (std.math.isFinite(eta) and eta > 0.0) @min(1.0, eta) else 0.0;
    var t_mass: f64 = 0.0;
    var s_mass: f64 = 0.0;
    for (p_row, res_out, 0..) |p_raw, *dst, v| {
        const pv = if (std.math.isFinite(p_raw) and p_raw > 0.0) p_raw else 0.0;
        const q_raw: f64 = if (q_row) |q| q[v] else (if (v == draft_id) 1.0 else 0.0);
        const qv = if (std.math.isFinite(q_raw) and q_raw > 0.0) q_raw else 0.0;
        const diff = e * pv - qv;
        if (diff > 0.0) {
            dst.* = diff;
            t_mass += diff;
        } else {
            dst.* = 0.0;
            s_mass += -diff;
        }
    }
    return .{ .t_mass = t_mass, .s_mass = s_mass };
}

/// Conditional probability `gamma_j = min(1, t_mass / s_mass)` of stopping at prefix length `j`
/// given rejection at all longer prefixes `k, ..., j + 1`.
pub fn stopCondProb(t_mass: f64, s_mass: f64) f64 {
    if (!std.math.isFinite(t_mass) or !std.math.isFinite(s_mass) or t_mass <= 0.0 or s_mass <= 0.0) return 0.0;
    return @min(1.0, t_mass / s_mass);
}

/// Exact backward block acceptance decision over `k` drafts (`eta.len == k + 1`, `t_mass.len == k`, `s_mass.len == k`).
/// Tests `j = k` down to `1`: accepts `k` with probability `eta[k]`, else accepts `j` with conditional probability
/// `t_mass[j] / s_mass[j]`, else returns `0`.
pub fn decideAcceptLen(eta: []const f64, t_mass: []const f64, s_mass: []const f64, prng: *std.Random.DefaultPrng) u32 {
    const k = t_mass.len;
    std.debug.assert(eta.len == k + 1 and s_mass.len == k);
    if (k == 0) return 0;

    const alpha_k = if (std.math.isFinite(eta[k]) and eta[k] > 0.0) @min(1.0, eta[k]) else 0.0;
    if (prng.random().float(f64) < alpha_k) return @intCast(k);

    var j: usize = k - 1;
    while (j >= 1) : (j -= 1) {
        const gamma_j = stopCondProb(t_mass[j], s_mass[j]);
        if (prng.random().float(f64) < gamma_j) return @intCast(j);
    }
    return 0;
}

/// Exact acceptance length decision for one-hot proposals (`q_i = onehot(x_i)`), from f32 target probabilities
/// `p_draft[0..k]` evaluated in fp64.
pub fn decideAcceptLenOneHot(p_draft: []const f32, prng: *std.Random.DefaultPrng) u32 {
    const k = p_draft.len;
    if (k == 0) return 0;
    std.debug.assert(k <= MAX_BLOCK);

    var p64: [MAX_BLOCK]f64 = undefined;
    for (p_draft, p64[0..k]) |p, *dst| dst.* = @as(f64, p);

    var eta: [MAX_BLOCK + 1]f64 = undefined;
    computePrefixRatios(p64[0..k], null, eta[0 .. k + 1]);

    var t_mass: [MAX_BLOCK]f64 = undefined;
    var s_mass: [MAX_BLOCK]f64 = undefined;
    for (0..k) |j| {
        t_mass[j] = @max(0.0, eta[j] - eta[j + 1]);
        s_mass[j] = @max(0.0, 1.0 - eta[j + 1]);
    }
    return decideAcceptLen(eta[0 .. k + 1], t_mass[0..k], s_mass[0..k], prng);
}

/// Exact closed-form probability distribution `probs_out[j] = P(A = j | x_{0:k})` for `j in 0..k`
/// induced by `decideAcceptLen`. Used by the analytical exactness tests.
pub fn exactAcceptDistribution(eta: []const f64, t_mass: []const f64, s_mass: []const f64, probs_out: []f64) void {
    const k = t_mass.len;
    std.debug.assert(eta.len == k + 1 and s_mass.len == k and probs_out.len == k + 1);
    if (k == 0) {
        probs_out[0] = 1.0;
        return;
    }

    const alpha_k = if (std.math.isFinite(eta[k]) and eta[k] > 0.0) @min(1.0, eta[k]) else 0.0;
    probs_out[k] = alpha_k;
    var rem: f64 = 1.0 - alpha_k;

    var j: usize = k - 1;
    while (j >= 1) : (j -= 1) {
        const gamma_j = stopCondProb(t_mass[j], s_mass[j]);
        probs_out[j] = rem * gamma_j;
        rem *= (1.0 - gamma_j);
    }
    probs_out[0] = rem;
}

/// Sample a token id from unnormalized non-negative weights `weights[0..V]`, falling back to `fallback` if the
/// weights sum to zero or are non-finite.
pub fn sampleCategorical(weights: []const f64, fallback: []const f64, prng: *std.Random.DefaultPrng) u32 {
    var total: f64 = 0.0;
    for (weights) |w| if (std.math.isFinite(w) and w > 0.0) {
        total += w;
    };
    const dist = if (total > 1e-15) weights else fallback;
    if (total <= 1e-15) {
        total = 0.0;
        for (dist) |w| if (std.math.isFinite(w) and w > 0.0) {
            total += w;
        };
    }
    if (total <= 0.0) return 0;

    const u = prng.random().float(f64) * total;
    var acc: f64 = 0.0;
    var last_pos: u32 = 0;
    for (dist, 0..) |w, i| {
        if (!std.math.isFinite(w) or w <= 0.0) continue;
        last_pos = @intCast(i);
        acc += w;
        if (u < acc) return last_pos;
    }
    return last_pos;
}

/// Full pure-CPU exact block verification over `draft_ids[0..K]`, target rows `p_rows[0..K+1][0..V]`,
/// optional proposal rows `q_rows[0..K][0..V]` (null = one-hot drafts), capped at `accepted_cap`.
/// Truncating to `eff_k = min(K, accepted_cap)` ensures even `next_token` at `A == eff_k` comes from `p_rows[eff_k]`.
pub fn verifyBlock(
    allocator: std.mem.Allocator,
    p_rows: []const []const f64,
    q_rows: ?[]const []const f64,
    draft_ids: []const u32,
    accepted_cap: u32,
    prng: *std.Random.DefaultPrng,
) !Verdict {
    const k_raw = draft_ids.len;
    std.debug.assert(p_rows.len >= k_raw + 1);
    if (q_rows) |qs| std.debug.assert(qs.len >= k_raw);
    const k = @min(k_raw, @as(usize, accepted_cap));
    std.debug.assert(k <= MAX_BLOCK);

    if (k == 0) {
        return .{ .accepted = 0, .next_token = sampleCategorical(p_rows[0], p_rows[0], prng) };
    }

    const vocab = p_rows[0].len;
    var p_draft: [MAX_BLOCK]f64 = undefined;
    var q_draft_buf: [MAX_BLOCK]f64 = undefined;
    for (0..k) |i| {
        const id = draft_ids[i];
        p_draft[i] = if (id < vocab) p_rows[i][id] else 0.0;
        if (q_rows) |qs| q_draft_buf[i] = if (id < vocab) qs[i][id] else 0.0;
    }

    var eta: [MAX_BLOCK + 1]f64 = undefined;
    computePrefixRatios(p_draft[0..k], if (q_rows != null) q_draft_buf[0..k] else null, eta[0 .. k + 1]);

    var t_mass: [MAX_BLOCK]f64 = undefined;
    var s_mass: [MAX_BLOCK]f64 = undefined;
    const res_buf = try allocator.alloc(f64, k * vocab);
    defer allocator.free(res_buf);

    for (0..k) |j| {
        const m = computeResidual(
            eta[j],
            p_rows[j],
            if (q_rows) |qs| qs[j] else null,
            draft_ids[j],
            res_buf[j * vocab .. (j + 1) * vocab],
        );
        t_mass[j] = m.t_mass;
        s_mass[j] = m.s_mass;
    }

    const accepted = decideAcceptLen(eta[0 .. k + 1], t_mass[0..k], s_mass[0..k], prng);
    if (accepted == k) {
        return .{ .accepted = accepted, .next_token = sampleCategorical(p_rows[k], p_rows[k], prng) };
    }
    const a: usize = accepted;
    const next_tok = sampleCategorical(res_buf[a * vocab .. (a + 1) * vocab], p_rows[a], prng);
    return .{ .accepted = accepted, .next_token = next_tok };
}

// ── tests ──

const ExactStats = struct {
    max_tvd_err: f64,
    expected_block_accept: f64,
    expected_token_accept: f64,
};

/// Deterministic non-uniform conditional distribution generator indexed by prefix `(prefix_idx, pos)` over `V` tokens.
fn makeDist(comptime V: usize, seed: u64, zero_slot: ?usize) [V]f64 {
    var x = seed *% 0x9E3779B97F4A7C15 +% 0xBF58476D1CE4E5B9;
    var w: [V]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..V) |v| {
        x ^= x >> 30;
        x *%= 0xBF58476D1CE4E5B9;
        x ^= x >> 27;
        x *%= 0x94D049BB133111EB;
        x ^= x >> 31;
        if (zero_slot != null and zero_slot.? == v) {
            w[v] = 0.0;
        } else {
            // Non-uniform weights spanning ~20x range.
            const u = @as(f64, @floatFromInt(x & 0xFFFF)) / 65536.0;
            w[v] = 0.05 + u * u * 3.0;
        }
        sum += w[v];
    }
    for (&w) |*dst| dst.* /= sum;
    return w;
}

fn powUsize(base: usize, exp: usize) usize {
    var out: usize = 1;
    for (0..exp) |_| out *= base;
    return out;
}

/// Exact analytical enumeration over all `V^K` draft blocks and `V^(K+1)` output trajectories for a context-dependent
/// target tree `P(y_0, ..., y_K)` and draft tree `Q(x_0, ..., x_{K-1})`.
/// Computes the exact closed-form marginal distribution induced by block verification (with cap `accepted_cap`) and
/// compares every trajectory against `P_target`, plus computes exact expected acceptance lengths of block vs token-level.
fn exactEnumerate(
    comptime V: usize,
    comptime K: usize,
    p_fn: anytype,
    q_fn: anytype,
    accepted_cap: usize,
    one_hot_mode: bool,
) !ExactStats {
    const n_traj = comptime powUsize(V, K + 1);
    const n_draft = comptime powUsize(V, K);
    const eff_k: usize = @min(K, accepted_cap);

    var p_target: [n_traj]f64 = @splat(0.0);
    var p_block: [n_traj]f64 = @splat(0.0);

    // 1. Exact target joint distribution over all y in V^(K+1).
    for (0..n_traj) |ti| {
        var y: [K + 1]u32 = undefined;
        var tmp = ti;
        var pos: usize = K + 1;
        while (pos > 0) {
            pos -= 1;
            y[pos] = @intCast(tmp % V);
            tmp /= V;
        }
        var prob: f64 = 1.0;
        for (0..K + 1) |i| {
            const dist = p_fn(y[0..i]);
            prob *= dist[y[i]];
        }
        p_target[ti] = prob;
    }

    // 2. Exact induced distribution of block verification + exact E[A_block] vs E[A_token].
    var e_block: f64 = 0.0;
    var e_token: f64 = 0.0;

    for (0..n_draft) |di| {
        var x: [K]u32 = undefined;
        var tmp = di;
        var pos: usize = K;
        while (pos > 0) {
            pos -= 1;
            x[pos] = @intCast(tmp % V);
            tmp /= V;
        }

        // Probability Q(x) of drafting this block.
        var q_prob: f64 = 1.0;
        var q_rows: [K][V]f64 = undefined;
        var p_rows: [K + 1][V]f64 = undefined;
        for (0..K) |i| {
            p_rows[i] = p_fn(x[0..i]);
            q_rows[i] = q_fn(x[0..i]);
            q_prob *= q_rows[i][x[i]];
        }
        p_rows[K] = p_fn(x[0..K]);
        if (q_prob == 0.0) continue;

        // Expected token-level Leviathan acceptance length on this draft block (capped at eff_k).
        var tok_alive: f64 = 1.0;
        for (0..eff_k) |i| {
            const pi = p_rows[i][x[i]];
            const qi = if (one_hot_mode) 1.0 else q_rows[i][x[i]];
            const acc_i = if (qi > 0.0) @min(1.0, pi / qi) else 0.0;
            tok_alive *= acc_i;
            e_token += q_prob * tok_alive;
        }

        // Exact block verification on effective prefix `eff_k`.
        var p_draft: [MAX_BLOCK]f64 = undefined;
        var q_draft: [MAX_BLOCK]f64 = undefined;
        for (0..eff_k) |i| {
            p_draft[i] = p_rows[i][x[i]];
            q_draft[i] = q_rows[i][x[i]];
        }
        var eta: [MAX_BLOCK + 1]f64 = undefined;
        computePrefixRatios(p_draft[0..eff_k], if (one_hot_mode) null else q_draft[0..eff_k], eta[0 .. eff_k + 1]);

        var t_mass: [MAX_BLOCK]f64 = undefined;
        var s_mass: [MAX_BLOCK]f64 = undefined;
        var res_rows: [MAX_BLOCK][V]f64 = undefined;
        for (0..eff_k) |j| {
            const m = computeResidual(
                eta[j],
                &p_rows[j],
                if (one_hot_mode) null else &q_rows[j],
                x[j],
                &res_rows[j],
            );
            t_mass[j] = m.t_mass;
            s_mass[j] = m.s_mass;
        }

        var accept_dist: [MAX_BLOCK + 1]f64 = undefined;
        exactAcceptDistribution(eta[0 .. eff_k + 1], t_mass[0..eff_k], s_mass[0..eff_k], accept_dist[0 .. eff_k + 1]);

        for (0..eff_k + 1) |a| {
            const pa = accept_dist[a];
            if (pa == 0.0) continue;
            e_block += q_prob * pa * @as(f64, @floatFromInt(a));

            // Token at position `a` is drawn from bonus `p_rows[eff_k]` if `a == eff_k`, else normalized `res_rows[a]`.
            var emit_a: [V]f64 = undefined;
            if (a == eff_k) {
                emit_a = p_rows[eff_k];
            } else if (t_mass[a] > 0.0) {
                for (0..V) |v| emit_a[v] = res_rows[a][v] / t_mass[a];
            } else {
                emit_a = p_rows[a];
            }

            // Remaining suffix tokens `a+1 .. K` are generated by subsequent exact target rounds.
            const suffix_len = K - a;
            const n_suffix = powUsize(V, suffix_len);
            for (0..V) |tok_a| {
                const p_emit = emit_a[tok_a];
                if (p_emit == 0.0) continue;
                for (0..n_suffix) |si| {
                    var y: [K + 1]u32 = undefined;
                    for (0..a) |i| y[i] = x[i];
                    y[a] = @intCast(tok_a);
                    var st = si;
                    var sp: usize = K + 1;
                    while (sp > a + 1) {
                        sp -= 1;
                        y[sp] = @intCast(st % V);
                        st /= V;
                    }
                    var cont: f64 = 1.0;
                    for (a + 1..K + 1) |i| {
                        const dist = p_fn(y[0..i]);
                        cont *= dist[y[i]];
                    }
                    var ti: usize = 0;
                    for (0..K + 1) |i| ti = ti * V + y[i];
                    p_block[ti] += q_prob * pa * p_emit * cont;
                }
            }
        }
    }

    var max_err: f64 = 0.0;
    var sum_block: f64 = 0.0;
    var sum_target: f64 = 0.0;
    for (p_block, p_target) |b, t| {
        sum_block += b;
        sum_target += t;
        max_err = @max(max_err, @abs(b - t));
    }
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum_target, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sum_block, 1e-12);
    return .{ .max_tvd_err = max_err, .expected_block_accept = e_block, .expected_token_accept = e_token };
}

fn prefixKey(prefix: []const u32, salt: u64) u64 {
    var h: u64 = salt ^ (@as(u64, prefix.len) *% 0x517cc1b727220a95);
    for (prefix) |t| h = h *% 31 +% t +% 1;
    return h;
}

test "block_verify: exact analytical marginal distribution for stochastic proposals (V=4, K=3)" {
    const V = 4;
    const K = 3;
    const S = struct {
        fn p(prefix: []const u32) [V]f64 {
            return makeDist(V, prefixKey(prefix, 0x1111), null);
        }
        fn q(prefix: []const u32) [V]f64 {
            return makeDist(V, prefixKey(prefix, 0x2222), null);
        }
    };
    const st = try exactEnumerate(V, K, S.p, S.q, K, false);
    try testing.expect(st.max_tvd_err < 1e-12);
    // Sun et al. Theorem 1: block verification strictly increases expected acceptance length on stochastic proposals.
    try testing.expect(st.expected_block_accept > st.expected_token_accept + 1e-4);
}

test "block_verify: exact analytical marginal distribution for deterministic one-hot proposals (V=5, K=3)" {
    const V = 5;
    const K = 3;
    const S = struct {
        fn p(prefix: []const u32) [V]f64 {
            return makeDist(V, prefixKey(prefix, 0x3333), null);
        }
        fn q(prefix: []const u32) [V]f64 {
            // Deterministic drafter picks a single token per prefix (one-hot q).
            var out: [V]f64 = @splat(0.0);
            out[@intCast(prefixKey(prefix, 0x4444) % V)] = 1.0;
            return out;
        }
    };
    const st = try exactEnumerate(V, K, S.p, S.q, K, true);
    try testing.expect(st.max_tvd_err < 1e-12);
    // One-hot proposals have p/q <= 1 everywhere, so block and token expected acceptance coincide identically.
    try testing.expectApproxEqAbs(st.expected_token_accept, st.expected_block_accept, 1e-12);
}

test "block_verify: boundary cases (p=0, q=0, p==q, cap < K, cap == 0) preserve exact target distribution" {
    const V = 3;
    const K = 3;

    // 1. Support zeros in both p and q (disjoint / partial overlap, q=0 on tokens with p>0 and p=0 on tokens with q>0).
    {
        const S = struct {
            fn p(prefix: []const u32) [V]f64 {
                return makeDist(V, prefixKey(prefix, 0xA1), @intCast(prefix.len % V));
            }
            fn q(prefix: []const u32) [V]f64 {
                return makeDist(V, prefixKey(prefix, 0xB2), @intCast((prefix.len + 1) % V));
            }
        };
        const st = try exactEnumerate(V, K, S.p, S.q, K, false);
        try testing.expect(st.max_tvd_err < 1e-12);
        try testing.expect(st.expected_block_accept >= st.expected_token_accept - 1e-12);
    }

    // 2. Identical distributions p == q: full block accepted with probability 1.
    {
        const S = struct {
            fn p(prefix: []const u32) [V]f64 {
                return makeDist(V, prefixKey(prefix, 0xC3), null);
            }
        };
        const st = try exactEnumerate(V, K, S.p, S.p, K, false);
        try testing.expect(st.max_tvd_err < 1e-12);
        try testing.expectApproxEqAbs(@as(f64, K), st.expected_block_accept, 1e-12);
    }

    // 3. Budget cap < K (cap = 2 and cap = 0) stays exact on both stochastic and one-hot proposals.
    {
        const S = struct {
            fn p(prefix: []const u32) [V]f64 {
                return makeDist(V, prefixKey(prefix, 0xD4), null);
            }
            fn q(prefix: []const u32) [V]f64 {
                return makeDist(V, prefixKey(prefix, 0xE5), null);
            }
            fn qOneHot(prefix: []const u32) [V]f64 {
                var out: [V]f64 = @splat(0.0);
                out[@intCast(prefixKey(prefix, 0xF6) % V)] = 1.0;
                return out;
            }
        };
        for ([_]usize{ 0, 1, 2 }) |cap| {
            const st_s = try exactEnumerate(V, K, S.p, S.q, cap, false);
            try testing.expect(st_s.max_tvd_err < 1e-12);
            const st_o = try exactEnumerate(V, K, S.p, S.qOneHot, cap, true);
            try testing.expect(st_o.max_tvd_err < 1e-12);
        }
    }
}

test "block_verify: K=2 concrete example proves block verification strictly outperforms token-level" {
    // At x0=0: p0(0)=0.2, q0(0)=0.5 (ratio 0.4); at x1=0: p1(0)=0.9, q1(0)=0.3 (ratio 3.0).
    // Token-level accepts (0, 0) with prob 0.4; block verification accepts (0, 0) with prob min(1, 0.4*3.0) = 1.0.
    const V = 2;
    const K = 2;
    const S = struct {
        fn p(prefix: []const u32) [V]f64 {
            return switch (prefix.len) {
                0 => .{ 0.2, 0.8 },
                1 => if (prefix[0] == 0) .{ 0.9, 0.1 } else .{ 0.5, 0.5 },
                else => .{ 0.3, 0.7 },
            };
        }
        fn q(prefix: []const u32) [V]f64 {
            return switch (prefix.len) {
                0 => .{ 0.5, 0.5 },
                1 => if (prefix[0] == 0) .{ 0.3, 0.7 } else .{ 0.8, 0.2 },
                else => .{ 0.5, 0.5 },
            };
        }
    };
    const st = try exactEnumerate(V, K, S.p, S.q, K, false);
    try testing.expect(st.max_tvd_err < 1e-12);
    // E[A | x0=0] increases from 0.56 to 0.74 (overall +0.09).
    try testing.expect(st.expected_block_accept > st.expected_token_accept + 0.08);
}

test "block_verify: PRNG verifyBlock and decideAcceptLenOneHot match exact analytical distribution" {
    const V = 3;
    const p0 = [_]f64{ 0.2, 0.5, 0.3 };
    const p1 = [_]f64{ 0.7, 0.2, 0.1 };
    const p2 = [_]f64{ 0.1, 0.3, 0.6 };
    const q0 = [_]f64{ 0.5, 0.3, 0.2 };
    const q1 = [_]f64{ 0.2, 0.5, 0.3 };
    const p_rows = [_][]const f64{ &p0, &p1, &p2 };
    const q_rows = [_][]const f64{ &q0, &q1 };
    const drafts = [_]u32{ 0, 0 };

    // Exact distribution for drafts = (0, 0): eta = [1.0, 0.4, 1.0] -> P(A=2)=1.0, next_token ~ p2.
    var prng = std.Random.DefaultPrng.init(42);
    const trials: usize = 4000;
    var bonus_counts: [V]usize = @splat(0);
    for (0..trials) |_| {
        const v = try verifyBlock(testing.allocator, &p_rows, &q_rows, &drafts, 2, &prng);
        try testing.expectEqual(@as(u32, 2), v.accepted);
        bonus_counts[v.next_token] += 1;
    }
    for (0..V) |tok| {
        const emp = @as(f64, @floatFromInt(bonus_counts[tok])) / @as(f64, @floatFromInt(trials));
        try testing.expectApproxEqAbs(p2[tok], emp, 0.03);
    }

    // One-hot PRNG path matches P(A = j) = eta_j - eta_{j+1} for p = [0.6, 0.5, 0.5].
    const p_oh = [_]f32{ 0.6, 0.5, 0.5 };
    const want = [_]f64{ 0.4, 0.3, 0.15, 0.15 };
    var counts: [4]usize = @splat(0);
    const oh_trials: usize = 20_000;
    for (0..oh_trials) |_| counts[decideAcceptLenOneHot(&p_oh, &prng)] += 1;
    for (want, counts) |w, c| {
        const emp = @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(oh_trials));
        try testing.expectApproxEqAbs(w, emp, 0.015);
    }
}

test "block_verify: non-finite and non-positive densities fail closed without panicking" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    var eta: [4]f64 = undefined;
    computePrefixRatios(&.{ nan, 0.8, 0.9 }, null, &eta);
    try testing.expectEqual(@as(f64, 1.0), eta[0]);
    try testing.expectEqual(@as(f64, 0.0), eta[1]);
    try testing.expectEqual(@as(f64, 0.0), eta[2]);
    try testing.expectEqual(@as(f64, 0.0), eta[3]);

    computePrefixRatios(&.{ 0.8, inf, 0.9 }, &.{ 0.5, 0.5, 0.5 }, &eta);
    try testing.expectEqual(@as(f64, 1.0), eta[1]);
    try testing.expectEqual(@as(f64, 0.0), eta[2]);

    computePrefixRatios(&.{ 0.8, 0.5, 0.9 }, &.{ 0.0, 0.5, 0.5 }, &eta);
    try testing.expectEqual(@as(f64, 0.0), eta[1]);

    var prng = std.Random.DefaultPrng.init(7);
    const nan32 = std.math.nan(f32);
    try testing.expectEqual(@as(u32, 0), decideAcceptLenOneHot(&.{ nan32, 0.9 }, &prng));
    try testing.expectEqual(@as(u32, 0), decideAcceptLenOneHot(&.{ -0.5, 0.9 }, &prng));
    try testing.expectEqual(@as(u32, 0), decideAcceptLenOneHot(&.{}, &prng));
}
