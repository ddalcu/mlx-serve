//! Takes a direction out of a stream: a request's directional ablation (deepseek_v41) and a GLP control vector
//! (qwen4_exp) both apply it.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;

/// `y - s (y . r) r` over the last axis of `y`, in f32, back in `y`'s dtype: `col` `[n, 1]` and `r` `[n]` the unit
/// direction, `s` the 0-d strength. `y` stays the caller's; the result is a new array the caller owns.
pub fn projectOut(y: A, col: A, s: A, r: A, st: S) !A {
    var t: [5]A = @splat(mlx.mlx_array_new());
    defer for (t) |x| {
        _ = mlx.mlx_array_free(x);
    };
    const dt = mlx.mlx_array_dtype(y);
    const yf = if (dt == .float32) y else blk: {
        try mlx.check(mlx.mlx_astype(&t[0], y, .float32, st));
        break :blk t[0];
    };
    try mlx.check(mlx.mlx_matmul(&t[1], yf, col, st));
    try mlx.check(mlx.mlx_multiply(&t[2], t[1], s, st));
    try mlx.check(mlx.mlx_multiply(&t[3], t[2], r, st));
    try mlx.check(mlx.mlx_subtract(&t[4], yf, t[3], st));
    var out = mlx.mlx_array_new();
    if (dt == .float32) {
        std.mem.swap(A, &out, &t[4]);
        return out;
    }
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, t[4], dt, st));
    return out;
}

/// `x - s (mean_c(x) . r) r` broadcast across the stream-copy axis `1` of `[T, C, n]`, in f32, back in `x`'s dtype.
/// Used at GLP v3 `hc_fold_pre_engram` sites so every copy shifts by the same rank-1 term and the mean shifts by
/// `s (mean_c(x) . r) r` exactly.
pub fn projectOutMean(x: A, col: A, s: A, r: A, st: S) !A {
    var t: [6]A = @splat(mlx.mlx_array_new());
    defer for (t) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const dt = mlx.mlx_array_dtype(x);
    const xf = if (dt == .float32) x else blk: {
        try mlx.check(mlx.mlx_astype(&t[0], x, .float32, st));
        break :blk t[0];
    };
    try mlx.check(mlx.mlx_mean_axis(&t[1], xf, 1, true, st));
    try mlx.check(mlx.mlx_matmul(&t[2], t[1], col, st));
    try mlx.check(mlx.mlx_multiply(&t[3], t[2], s, st));
    try mlx.check(mlx.mlx_multiply(&t[4], t[3], r, st));
    try mlx.check(mlx.mlx_subtract(&t[5], xf, t[4], st));
    var out = mlx.mlx_array_new();
    if (dt == .float32) {
        std.mem.swap(A, &out, &t[5]);
        return out;
    }
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, t[5], dt, st));
    return out;
}

test "projectOut: every row loses s times its component along r, in f32, returned in its own dtype" {
    const a = std.testing.allocator;
    const parity = @import("../testing/parity.zig");
    const st = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(st);
    const n = 8;
    var r: [n]f32 = undefined;
    var norm: f32 = 0;
    for (&r, 0..) |*x, i| {
        x.* = @floatFromInt(i + 1);
        norm += x.* * x.*;
    }
    for (&r) |*x| x.* /= @sqrt(norm);
    var y: [2 * n]f32 = undefined;
    for (&y, 0..) |*x, i| x.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.7) * 2);
    const ra = mlx.mlx_array_new_data(&r, &[_]c_int{n}, 1, .float32);
    defer _ = mlx.mlx_array_free(ra);
    const col = mlx.mlx_array_new_data(&r, &[_]c_int{ n, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(col);
    const s = mlx.mlx_array_new_float(1.5);
    defer _ = mlx.mlx_array_free(s);
    const yf = mlx.mlx_array_new_data(&y, &[_]c_int{ 2, n }, 2, .float32);
    defer _ = mlx.mlx_array_free(yf);
    inline for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
        var yd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(yd);
        try mlx.check(mlx.mlx_astype(&yd, yf, dt, st));
        const out = try projectOut(yd, col, s, ra, st);
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expectEqual(dt, mlx.mlx_array_dtype(out));
        const got = try parity.evalToF32(a, out, y.len, st);
        defer a.free(got);
        // The reference reads the input as the stream holds it; the tolerance is the output dtype's one rounding.
        const held = try parity.evalToF32(a, yd, y.len, st);
        defer a.free(held);
        for (0..2) |row| {
            const h = held[row * n ..][0..n];
            var coef: f64 = 0;
            var max_abs: f32 = 0;
            for (h, r) |x, dj| {
                coef += @as(f64, x) * dj;
                max_abs = @max(max_abs, @abs(x));
            }
            const tol: f32 = if (dt == .bfloat16) max_abs / 128 else 1e-5;
            for (h, r, 0..) |x, dj, j| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, x) - 1.5 * coef * dj)), got[row * n + j], tol);
        }
    }
}

test "projectOutMean: every copy loses s times the copy-mean component along r" {
    const a = std.testing.allocator;
    const parity = @import("../testing/parity.zig");
    const st = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(st);
    const rows = 2;
    const copies = 4;
    const n = 8;
    var r: [n]f32 = undefined;
    var norm: f32 = 0;
    for (&r, 0..) |*x, i| {
        x.* = @floatFromInt(i + 1);
        norm += x.* * x.*;
    }
    for (&r) |*x| x.* /= @sqrt(norm);
    var vals: [rows * copies * n]f32 = undefined;
    for (&vals, 0..) |*x, i| x.* = @floatCast(@cos(@as(f64, @floatFromInt(i)) * 0.43) * 2.5);
    const ra = mlx.mlx_array_new_data(&r, &[_]c_int{n}, 1, .float32);
    defer _ = mlx.mlx_array_free(ra);
    const col = mlx.mlx_array_new_data(&r, &[_]c_int{ n, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(col);
    const s = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(s);
    const xf = mlx.mlx_array_new_data(&vals, &[_]c_int{ rows, copies, n }, 3, .float32);
    defer _ = mlx.mlx_array_free(xf);
    inline for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
        var xd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xd);
        try mlx.check(mlx.mlx_astype(&xd, xf, dt, st));
        const out = try projectOutMean(xd, col, s, ra, st);
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expectEqual(dt, mlx.mlx_array_dtype(out));
        const held = try parity.evalToF32(a, xd, vals.len, st);
        defer a.free(held);
        const got = try parity.evalToF32(a, out, vals.len, st);
        defer a.free(got);
        for (0..rows) |row| {
            var mean: [n]f64 = @splat(0);
            var max_abs: f32 = 0;
            for (0..copies) |c| {
                const slice = held[(row * copies + c) * n ..][0..n];
                for (slice, 0..) |v, j| {
                    mean[j] += v;
                    max_abs = @max(max_abs, @abs(v));
                }
            }
            var coef: f64 = 0;
            for (&mean, r) |*m, dj| {
                m.* /= copies;
                coef += m.* * dj;
            }
            const tol: f32 = if (dt == .bfloat16) max_abs / 128 else 1e-5;
            for (0..copies) |c| {
                for (0..n) |j| {
                    const idx = (row * copies + c) * n + j;
                    const want: f32 = @floatCast(@as(f64, held[idx]) - coef * r[j]);
                    try std.testing.expectApproxEqAbs(want, got[idx], tol);
                }
            }
        }
    }
}
