//! Takes a direction out of a stream: a request's directional ablation (deepseek_v41) and a GLP control vector
//! (qwen4_exp) both apply it.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glp_mod = @import("../weights/glp.zig");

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

/// `y - sum_j alpha[j] (y . d_j) d_j` over the last axis of `y`, in f32, back in `y`'s dtype: `col` `[n, k]` and
/// `basis` `[k, n]` hold the orthonormal basis, `alpha` `[k]` holds the per-direction strengths.
pub fn projectOutBasis(y: A, col: A, alpha: A, basis: A, st: S) !A {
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
    try mlx.check(mlx.mlx_multiply(&t[2], t[1], alpha, st));
    try mlx.check(mlx.mlx_matmul(&t[3], t[2], basis, st));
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

/// `x - sum_j alpha[j] (mean_c(x) . d_j) d_j` broadcast across the stream-copy axis `1` of `[T, C, n]`, in f32,
/// back in `x`'s dtype.
pub fn projectOutMeanBasis(x: A, col: A, alpha: A, basis: A, st: S) !A {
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
    try mlx.check(mlx.mlx_multiply(&t[3], t[2], alpha, st));
    try mlx.check(mlx.mlx_matmul(&t[4], t[3], basis, st));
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

/// One steered layer's GLP basis on device in f32: `[width, rank]` (`col`), `[rank, width]` or `[width]` (`basis`),
/// and per-direction strength `[rank]` or 0-d (`alpha`).
pub const GlpLayer = struct {
    col: A,
    basis: A,
    alpha: A,

    pub fn deinit(self: GlpLayer) void {
        _ = mlx.mlx_array_free(self.col);
        _ = mlx.mlx_array_free(self.basis);
        _ = mlx.mlx_array_free(self.alpha);
    }

    pub fn project(self: GlpLayer, y: A, rank: u32, st: S) !A {
        return if (rank == 1) projectOut(y, self.col, self.alpha, self.basis, st) else projectOutBasis(y, self.col, self.alpha, self.basis, st);
    }

    pub fn projectMean(self: GlpLayer, x: A, rank: u32, st: S) !A {
        return if (rank == 1) projectOutMean(x, self.col, self.alpha, self.basis, st) else projectOutMeanBasis(x, self.col, self.alpha, self.basis, st);
    }
};

/// Per-layer armed GLP directions (rank >= 1), ready for `projectOut` / `projectOutMean`.
pub const GlpStack = struct {
    allocator: std.mem.Allocator,
    layers: []?GlpLayer,
    rank: u32,

    pub fn init(a: std.mem.Allocator, v: *const glp_mod.Vector, n_layers: usize, alpha: f32) !GlpStack {
        const layers = try a.alloc(?GlpLayer, n_layers);
        errdefer a.free(layers);
        @memset(layers, null);
        errdefer for (layers) |l| if (l) |x| x.deinit();

        const r: usize = v.rank;
        const w: usize = v.width;
        if (alpha == 0 or r == 0) return .{ .allocator = a, .layers = layers, .rank = v.rank };

        const col_buf: []f32 = if (r > 1) try a.alloc(f32, w * r) else &.{};
        defer if (r > 1) a.free(col_buf);
        const alpha_buf: []f32 = if (r > 1) try a.alloc(f32, r) else &.{};
        defer if (r > 1) a.free(alpha_buf);

        for (v.layers, 0..) |id, i| {
            if (id >= n_layers) continue;
            const l_scale = v.layerScale(i);
            const d = v.basis(i);
            if (r == 1) {
                const eff = alpha * v.dirScale(0) * l_scale;
                if (eff == 0) continue;
                const wi: c_int = @intCast(w);
                layers[id] = .{
                    .col = mlx.mlx_array_new_data(d.ptr, &[_]c_int{ wi, 1 }, 2, .float32),
                    .basis = mlx.mlx_array_new_data(d.ptr, &[_]c_int{wi}, 1, .float32),
                    .alpha = mlx.mlx_array_new_float(eff),
                };
            } else {
                var any_nonzero = false;
                for (0..r) |j| {
                    alpha_buf[j] = alpha * v.dirScale(j) * l_scale;
                    if (alpha_buf[j] != 0) any_nonzero = true;
                }
                if (!any_nonzero) continue;
                for (0..r) |j| {
                    const row = d[j * w ..][0..w];
                    for (row, 0..) |val, c| col_buf[c * r + j] = val;
                }
                const wi: c_int = @intCast(w);
                const ri: c_int = @intCast(r);
                layers[id] = .{
                    .col = mlx.mlx_array_new_data(col_buf.ptr, &[_]c_int{ wi, ri }, 2, .float32),
                    .basis = mlx.mlx_array_new_data(d.ptr, &[_]c_int{ ri, wi }, 2, .float32),
                    .alpha = mlx.mlx_array_new_data(alpha_buf.ptr, &[_]c_int{ri}, 1, .float32),
                };
            }
        }
        return .{ .allocator = a, .layers = layers, .rank = v.rank };
    }

    pub fn deinit(self: *GlpStack) void {
        for (self.layers) |l| if (l) |x| x.deinit();
        self.allocator.free(self.layers);
    }

    pub fn has(self: *const GlpStack, layer: usize) bool {
        return layer < self.layers.len and self.layers[layer] != null;
    }

    pub fn at(self: *const GlpStack, layer: usize) ?GlpLayer {
        return if (layer < self.layers.len) self.layers[layer] else null;
    }

    /// Resident bytes billed for an armed GLP vector: one column and one row per direction in f32.
    pub fn residentBytes(armed: glp_mod.Armed) u64 {
        if (armed.alpha == 0) return 0;
        return @as(u64, armed.vector.layers.len) * armed.vector.rank * armed.vector.width * 2 * 4;
    }
};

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

test "projectOutBasis and projectOutMeanBasis: rank-3 orthonormal basis with per-direction alphas matches exact f64 sum" {
    const a = std.testing.allocator;
    const parity = @import("../testing/parity.zig");
    const st = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(st);
    const n = 8;
    const k = 3;
    const b = [_]f32{
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 0.6, 0.8, 0, 0, 0, 0,
    };
    const v: glp_mod.Vector = .{
        .width = n,
        .layers = &.{1},
        .directions = &b,
        .alpha_default = 2.0,
        .name = "r3",
        .rank = k,
        .dir_scales = &.{ 1.0, 0.5, 1.5 },
        .layer_scales = &.{0.5},
    };
    var stack = try GlpStack.init(a, &v, 3, 2.0);
    defer stack.deinit();
    try std.testing.expect(!stack.has(0));
    try std.testing.expect(stack.has(1));
    try std.testing.expect(!stack.has(2));
    const layer = stack.at(1).?;
    const eff = [_]f64{ 1.0, 0.5, 1.5 }; // 2.0 * dir_scales * 0.5

    var vals: [2 * 4 * n]f32 = undefined;
    for (&vals, 0..) |*x, i| x.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.37) * 2.0);
    const yf = mlx.mlx_array_new_data(&vals, &[_]c_int{ 8, n }, 2, .float32);
    defer _ = mlx.mlx_array_free(yf);
    const xf = mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4, n }, 3, .float32);
    defer _ = mlx.mlx_array_free(xf);

    inline for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
        var yd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(yd);
        try mlx.check(mlx.mlx_astype(&yd, yf, dt, st));
        const out_y = try layer.project(yd, k, st);
        defer _ = mlx.mlx_array_free(out_y);
        const held_y = try parity.evalToF32(a, yd, vals.len, st);
        defer a.free(held_y);
        const got_y = try parity.evalToF32(a, out_y, vals.len, st);
        defer a.free(got_y);
        for (0..8) |row| {
            const h = held_y[row * n ..][0..n];
            var max_abs: f32 = 0;
            for (h) |val| max_abs = @max(max_abs, @abs(val));
            const tol: f32 = if (dt == .bfloat16) max_abs / 64 else 1e-5;
            for (0..n) |j| {
                var want: f64 = h[j];
                for (0..k) |r_i| {
                    var coef: f64 = 0;
                    for (h, b[r_i * n ..][0..n]) |hv, dv| coef += @as(f64, hv) * dv;
                    want -= eff[r_i] * coef * b[r_i * n + j];
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got_y[row * n + j], tol);
            }
        }

        var xd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xd);
        try mlx.check(mlx.mlx_astype(&xd, xf, dt, st));
        const out_x = try layer.projectMean(xd, k, st);
        defer _ = mlx.mlx_array_free(out_x);
        const held_x = try parity.evalToF32(a, xd, vals.len, st);
        defer a.free(held_x);
        const got_x = try parity.evalToF32(a, out_x, vals.len, st);
        defer a.free(got_x);
        for (0..2) |row| {
            var mean: [n]f64 = @splat(0);
            var max_abs: f32 = 0;
            for (0..4) |c| {
                for (held_x[(row * 4 + c) * n ..][0..n], 0..) |val, j| {
                    mean[j] += val / 4.0;
                    max_abs = @max(max_abs, @abs(val));
                }
            }
            const tol: f32 = if (dt == .bfloat16) max_abs / 64 else 1e-5;
            var delta: [n]f64 = @splat(0);
            for (0..k) |r_i| {
                var coef: f64 = 0;
                for (mean, b[r_i * n ..][0..n]) |mv, dv| coef += mv * dv;
                for (0..n) |j| delta[j] += eff[r_i] * coef * b[r_i * n + j];
            }
            for (0..4) |c| {
                for (0..n) |j| {
                    const idx = (row * 4 + c) * n + j;
                    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, held_x[idx]) - delta[j])), got_x[idx], tol);
                }
            }
        }
    }
}
