//! Pocket neuron input-weight fitter: CPU Adam on squared hinge loss over captured
//! shared-expert input activations (bf16). Pushes `u · x >= 1` on fact key rows and
//! `u · x <= -margin` on steady/near-miss/other rows, with optional Gram-Schmidt
//! orthogonal projection to keep previously fitted rows unchanged.
//!
//! Ported from TensorFold (Apache-2.0): zig/src/living/pocket_fit.zig

const std = @import("std");
const affine = @import("affine.zig");

pub const default_steps: usize = 400;
pub const default_rate: f32 = 0.01;

pub const Kind = enum(u8) { fact, held, steady, other, none };

pub const Fit = struct {
    fact_least: f32 = 0,
    fact_on: f32 = 0,
    held_mean: f32 = 0,
    held_on: f32 = 0,
    steady_most: f32 = 0,
    other_most: f32 = 0,
    fires: usize = 0,

    /// Ranking score for selecting the best layers for a fact (higher is better).
    /// Strongly prefers layers with zero false fires, high held-out activation, and clean margin.
    pub fn score(f: Fit) f32 {
        const fire_pen: f32 = @as(f32, @floatFromInt(f.fires)) * 10.0;
        const margin_gap = f.fact_least - @max(f.steady_most, f.other_most);
        return f.fact_on * 4.0 + f.held_on * 4.0 + @min(f.held_mean, 2.0) + margin_gap - fire_pen;
    }
};

/// Fits `u` (`[d]`) on bf16 rows `xs`: `u · x >= 1` on `.fact`, `u · x <= -below` on `.steady`/`.other`.
/// When `fixed > 0`, projects each Adam step orthogonal to the span of `xs[0..fixed]`.
pub fn fit(
    gpa: std.mem.Allocator,
    xs: []const []const u16,
    kinds: []const Kind,
    d: usize,
    u: []f32,
    warm: bool,
    steps: usize,
    fixed: usize,
    below: f32,
) !Fit {
    const n = kinds.len;
    if (n == 0 or d == 0) return .{};

    var scale: f32 = 0;
    for (xs) |x| scale += @sqrt(sumSquaresBf16(x));
    scale /= @floatFromInt(@max(n, 1));
    if (scale <= 0 or !std.math.isFinite(scale)) return .{ .fires = std.math.maxInt(usize) };
    const inv = 1.0 / scale;

    var counts: [5]f32 = @splat(0);
    for (kinds) |k| counts[@intFromEnum(k)] += 1;

    const buf = try gpa.alloc(f32, 8 * d);
    defer gpa.free(buf);
    @memset(buf, 0);
    const mean_fact = buf[0..d];
    const mean_rest = buf[d .. 2 * d];
    const m = buf[2 * d .. 3 * d];
    const v = buf[3 * d .. 4 * d];
    const g = buf[4 * d .. 5 * d];
    const parts = buf[5 * d .. 8 * d];

    if (warm) {
        for (u) |*o| o.* *= scale;
    } else {
        for (kinds, xs) |k, x| switch (k) {
            .fact => axpyBf16(mean_fact, inv / @max(counts[0], 1), x),
            .steady, .other => axpyBf16(mean_rest, inv / @max(counts[2] + counts[3], 1), x),
            .held, .none => {},
        };
        for (u, mean_fact, mean_rest) |*o, a, b| o.* = a - b;
        const at_fact = dotF32(u, mean_fact);
        if (at_fact > 1e-6) {
            for (u) |*o| o.* /= at_fact;
        }
    }

    const basis = try gpa.alloc(f32, 2 * fixed * d);
    defer gpa.free(basis);
    const own = basis[fixed * d ..];
    for (0..fixed) |i| {
        for (own[i * d ..][0..d], xs[i]) |*o, b| o.* = affine.f32FromBf16(b) * inv;
    }
    const rank = orthonormal(basis[0 .. fixed * d], own, d);

    for (1..steps + 1) |s| {
        @memset(parts, 0);
        var wrong: [3]f32 = @splat(0);
        for (kinds, xs) |k, x| {
            const z = dotBf16(u, x) * inv;
            switch (k) {
                .fact => if (z < 1.0) {
                    wrong[0] += 1;
                    axpyBf16(parts[0..d], -2.0 * (1.0 - z), x);
                },
                .steady, .other => if (z > -below) {
                    const at: usize = if (k == .steady) 1 else 2;
                    wrong[at] += 1;
                    axpyBf16(parts[at * d ..][0..d], 2.0 * (z + below), x);
                },
                .held, .none => {},
            }
        }
        // Early stop if zero hinge violations remain.
        if (wrong[0] == 0 and wrong[1] == 0 and wrong[2] == 0) break;

        @memset(g, 0);
        for (0..3) |at| axpyF32(g, inv / @max(wrong[at], 1), parts[at * d ..][0..d]);

        const tt: f32 = @floatFromInt(s);
        const bc1 = 1.0 - std.math.pow(f32, 0.9, tt);
        const bc2 = 1.0 - std.math.pow(f32, 0.999, tt);
        for (u, m, v, g) |ui, *mi, *vi, *gi| {
            const gg = gi.* + 2e-4 * ui;
            mi.* = 0.9 * mi.* + 0.1 * gg;
            vi.* = 0.999 * vi.* + 0.001 * gg * gg;
            gi.* = default_rate * (mi.* / bc1) / (@sqrt(vi.* / bc2) + 1e-8);
        }

        for (0..rank) |j| {
            const b = basis[j * d ..][0..d];
            axpyF32(g, -dotF32(g, b), b);
        }
        for (u, g) |*ui, st| ui.* -= st;
    }

    var res: Fit = .{
        .fact_least = std.math.inf(f32),
        .steady_most = -std.math.inf(f32),
        .other_most = -std.math.inf(f32),
    };
    for (kinds, xs) |k, x| {
        const zi = dotBf16(u, x) * inv;
        switch (k) {
            .fact => {
                res.fact_least = @min(res.fact_least, zi);
                res.fact_on += @floatFromInt(@intFromBool(zi >= 0.5));
            },
            .held => {
                res.held_mean += if (zi > 0) zi * zi else 0;
                res.held_on += @floatFromInt(@intFromBool(zi >= 0.5));
            },
            .steady => {
                res.steady_most = @max(res.steady_most, zi);
                res.fires += @intFromBool(zi > 0);
            },
            .other => {
                res.other_most = @max(res.other_most, zi);
                res.fires += @intFromBool(zi > 0);
            },
            .none => {},
        }
    }
    res.fact_on /= @max(counts[0], 1);
    res.held_mean /= @max(counts[1], 1);
    res.held_on /= @max(counts[1], 1);
    if (!std.math.isFinite(res.fact_least)) res.fact_least = 0;
    if (!std.math.isFinite(res.steady_most)) res.steady_most = 0;
    if (!std.math.isFinite(res.other_most)) res.other_most = 0;

    // Rescale u back to unnormalized input space.
    for (u) |*o| o.* *= inv;
    return res;
}

pub fn dotBf16(u: []const f32, x: []const u16) f32 {
    var acc: @Vector(8, f32) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= u.len) : (i += 8) {
        const uv: @Vector(8, f32) = u[i..][0..8].*;
        var xv: [8]f32 = undefined;
        inline for (0..8) |k| xv[k] = affine.f32FromBf16(x[i + k]);
        acc += uv * @as(@Vector(8, f32), xv);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < u.len) : (i += 1) sum += u[i] * affine.f32FromBf16(x[i]);
    return sum;
}

fn sumSquaresBf16(x: []const u16) f32 {
    var sum: f32 = 0;
    for (x) |b| {
        const v = affine.f32FromBf16(b);
        sum += v * v;
    }
    return sum;
}

fn axpyBf16(dst: []f32, alpha: f32, x: []const u16) void {
    const av: @Vector(8, f32) = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        var dv: @Vector(8, f32) = dst[i..][0..8].*;
        var xv: [8]f32 = undefined;
        inline for (0..8) |k| xv[k] = affine.f32FromBf16(x[i + k]);
        dv += av * @as(@Vector(8, f32), xv);
        dst[i..][0..8].* = dv;
    }
    while (i < dst.len) : (i += 1) dst[i] += alpha * affine.f32FromBf16(x[i]);
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    var acc: @Vector(8, f32) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        acc += @as(@Vector(8, f32), a[i..][0..8].*) * @as(@Vector(8, f32), b[i..][0..8].*);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub fn axpyF32(dst: []f32, alpha: f32, src: []const f32) void {
    const av: @Vector(8, f32) = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        var dv: @Vector(8, f32) = dst[i..][0..8].*;
        dv += av * @as(@Vector(8, f32), src[i..][0..8].*);
        dst[i..][0..8].* = dv;
    }
    while (i < dst.len) : (i += 1) dst[i] += alpha * src[i];
}

fn orthonormal(out: []f32, src: []const f32, d: usize) usize {
    const n = src.len / d;
    var rank: usize = 0;
    for (0..n) |i| {
        const dst = out[rank * d ..][0..d];
        @memcpy(dst, src[i * d ..][0..d]);
        for (0..rank) |j| {
            const b = out[j * d ..][0..d];
            axpyF32(dst, -dotF32(dst, b), b);
        }
        const norm = @sqrt(dotF32(dst, dst));
        if (norm > 1e-5) {
            for (dst) |*v| v.* /= norm;
            rank += 1;
        }
    }
    return rank;
}

test "pocket_fit separates fact rows (>=1) from steady/other rows (<=-0.5) with zero false fires" {
    const gpa = std.testing.allocator;
    const d = 64;
    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();

    var fact_rows: [4][d]u16 = undefined;
    var steady_rows: [8][d]u16 = undefined;
    for (&fact_rows) |*row| {
        for (row, 0..) |*x, j| {
            const base: f32 = if (j < 8) 1.5 else 0.0;
            x.* = affine.bf16FromF32(base + r.floatNorm(f32) * 0.25);
        }
    }
    for (&steady_rows) |*row| {
        for (row, 0..) |*x, j| {
            const base: f32 = if (j < 8) -0.3 else 0.2;
            x.* = affine.bf16FromF32(base + r.floatNorm(f32) * 0.25);
        }
    }

    var xs: [12][]const u16 = undefined;
    var kinds: [12]Kind = undefined;
    for (0..4) |i| {
        xs[i] = &fact_rows[i];
        kinds[i] = .fact;
    }
    for (0..8) |i| {
        xs[4 + i] = &steady_rows[i];
        kinds[4 + i] = .steady;
    }

    var u: [d]f32 = @splat(0);
    const res = try fit(gpa, &xs, &kinds, d, &u, false, default_steps, 0, 0.5);
    try std.testing.expectEqual(@as(usize, 0), res.fires);
    try std.testing.expect(res.fact_least >= 0.9);
    try std.testing.expect(res.steady_most <= -0.45);
}
