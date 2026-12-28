//! The CPU math Phonon runs on: matrix products (Accelerate on Apple, a portable loop elsewhere) and f32 vector ops.
const std = @import("std");
const apple = @import("builtin").os.tag.isDarwin();

const lanes = 16;
const V = @Vector(lanes, f32);
const U = @Vector(lanes, u32);

/// A weight stored `[in][out]`, a checkpoint's `[out, in]` transposed: the order BLAS multiplies fastest.
pub const Mat = struct {
    w: []const f32,
    in: usize,
    out: usize,

    /// `y[rows][out] = x[rows][in] · w`
    pub fn mul(m: Mat, y: []f32, x: []const f32) void {
        m.run(y, x, false);
    }
    /// `y += x · w`
    pub fn mulAdd(m: Mat, y: []f32, x: []const f32) void {
        m.run(y, x, true);
    }
    fn run(m: Mat, y: []f32, x: []const f32, accumulate: bool) void {
        const rows = x.len / m.in;
        std.debug.assert(rows * m.in == x.len and y.len >= rows * m.out);
        product(.{ .rows = rows, .inner = m.in, .cols = m.out, .x = x.ptr, .ldx = m.in, .w = m.w.ptr, .ldw = m.out, .y = y.ptr, .ldy = m.out, .accumulate = accumulate });
    }
};

/// `y[rows][cols] = scale · x[rows][inner] · w`, `w` being `[inner][cols]`, or `[cols][inner]` when `transposed`.
/// `accumulate` adds to `y` instead.
pub const Product = struct {
    rows: usize,
    inner: usize,
    cols: usize,
    x: [*]const f32,
    ldx: usize,
    w: [*]const f32,
    ldw: usize,
    y: [*]f32,
    ldy: usize,
    scale: f32 = 1,
    transposed: bool = false,
    accumulate: bool = false,
};

pub fn product(p: Product) void {
    if (apple) blas(p) else portable(p);
}

const row_major = 101;
const no_trans = 111;
const trans = 112;
extern "c" fn cblas_sgemv(order: c_int, t: c_int, m: c_int, n: c_int, alpha: f32, a: [*]const f32, lda: c_int, x: [*]const f32, incx: c_int, beta: f32, y: [*]f32, incy: c_int) void;
extern "c" fn cblas_sgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

fn blas(p: Product) void {
    const rows: c_int = @intCast(p.rows);
    const inner: c_int = @intCast(p.inner);
    const cols: c_int = @intCast(p.cols);
    const ldw: c_int = @intCast(p.ldw);
    const beta: f32 = if (p.accumulate) 1 else 0;
    if (p.rows == 1) {
        if (p.transposed) cblas_sgemv(row_major, no_trans, cols, inner, p.scale, p.w, ldw, p.x, 1, beta, p.y, 1) else cblas_sgemv(row_major, trans, inner, cols, p.scale, p.w, ldw, p.x, 1, beta, p.y, 1);
        return;
    }
    cblas_sgemm(row_major, no_trans, if (p.transposed) trans else no_trans, rows, cols, inner, p.scale, p.x, @intCast(p.ldx), p.w, ldw, beta, p.y, @intCast(p.ldy));
}

/// Takes the weights in tiles that stay in the first cache for every row of `x`.
fn portable(p: Product) void {
    const depth = 8;
    const width = 512;
    if (!p.accumulate) for (0..p.rows) |r| @memset(p.y[r * p.ldy ..][0..p.cols], 0);
    if (p.transposed) {
        for (0..p.rows) |r| for (p.y[r * p.ldy ..][0..p.cols], 0..) |*o, c| {
            o.* += p.scale * dot(p.x[r * p.ldx ..][0..p.inner], p.w[c * p.ldw ..][0..p.inner]);
        };
        return;
    }
    var i: usize = 0;
    while (i < p.inner) {
        const n: usize = if (i + depth <= p.inner) depth else 1;
        var c: usize = 0;
        while (c < p.cols) : (c += width) for (0..p.rows) |r| {
            const y = p.y[r * p.ldy + c ..][0..@min(width, p.cols - c)];
            const x = p.x + r * p.ldx + i;
            const w = p.w + i * p.ldw + c;
            if (n == depth) addScaled(depth, y, x, w, p.ldw, p.scale) else addScaled(1, y, x, w, p.ldw, p.scale);
        };
        i += n;
    }
}

/// `y += scale · x[n] · w[n][..]`
fn addScaled(comptime n: usize, y: []f32, x: [*]const f32, w: [*]const f32, ldw: usize, scale: f32) void {
    var k: [n]f32 = undefined;
    for (&k, x[0..n]) |*v, a| v.* = scale * a;
    var i: usize = 0;
    while (i + lanes <= y.len) : (i += lanes) {
        var acc: V = y[i..][0..lanes].*;
        inline for (0..n) |j| acc = @mulAdd(V, w[j * ldw + i ..][0..lanes].*, @splat(k[j]), acc);
        y[i..][0..lanes].* = acc;
    }
    while (i < y.len) : (i += 1) for (k, 0..) |v, j| {
        y[i] += v * w[j * ldw + i];
    };
}

fn dot(x: []const f32, y: []const f32) f32 {
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) acc = @mulAdd(V, x[i..][0..lanes].*, y[i..][0..lanes].*, acc);
    var s = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * y[i];
    return s;
}

pub fn add(noalias y: []f32, noalias x: []const f32) void {
    for (y, x) |*a, b| a.* += b;
}

pub fn mul(noalias y: []f32, noalias x: []const f32) void {
    for (y, x) |*a, b| a.* *= b;
}

/// Adds `bias` to every row of `y`.
pub fn addRows(y: []f32, bias: []const f32) void {
    var i: usize = 0;
    while (i < y.len) : (i += bias.len) add(y[i..][0..bias.len], bias);
}

/// Sets every row of `y` to `bias`.
pub fn fillRows(y: []f32, bias: []const f32) void {
    if (bias.len == 1) return @memset(y, bias[0]);
    var i: usize = 0;
    while (i < y.len) : (i += bias.len) @memcpy(y[i..][0..bias.len], bias);
}

fn exp(x: V) V {
    const c = @min(@max(x, @as(V, @splat(-87))), @as(V, @splat(88)));
    const n = @round(c * @as(V, @splat(std.math.log2e)));
    const r = @mulAdd(V, n, @splat(2.12194440e-4), @mulAdd(V, n, @splat(-0.693359375), c));
    var p: V = @splat(1.9875691500e-4);
    inline for (.{ 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1, 1 }) |k| p = @mulAdd(V, p, r, @splat(k));
    const e: @Vector(lanes, i32) = @trunc(n);
    return p * @as(V, @bitCast(@as(U, @bitCast(e + @as(@Vector(lanes, i32), @splat(127)))) << @splat(23)));
}

fn each(y: []f32, x: []const f32, comptime f: fn (V) V) void {
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) y[i..][0..lanes].* = f(x[i..][0..lanes].*);
    if (i == x.len) return;
    var last: [lanes]f32 = @splat(0);
    @memcpy(last[0 .. x.len - i], x[i..]);
    last = f(last);
    @memcpy(y[i..x.len], last[0 .. x.len - i]);
}

/// `y` may be `x`.
pub fn elu(y: []f32, x: []const f32) void {
    each(y, x, struct {
        fn f(v: V) V {
            return @select(f32, v > @as(V, @splat(0)), v, exp(v) - @as(V, @splat(1)));
        }
    }.f);
}

pub fn silu(x: []f32) void {
    each(x, x, struct {
        fn f(v: V) V {
            return v / (@as(V, @splat(1)) + exp(-v));
        }
    }.f);
}

/// `x · Φ(x)`, with erf from Abramowitz & Stegun 7.1.26 (absolute error 1.5e-7).
pub fn geluErf(x: []f32) void {
    each(x, x, struct {
        fn f(v: V) V {
            const one: V = @splat(1);
            const z = @abs(v) * @as(V, @splat(std.math.sqrt1_2));
            const t = one / @mulAdd(V, z, @splat(0.3275911), one);
            var p: V = @splat(1.061405429);
            inline for (.{ -1.453152027, 1.421413741, -0.284496736, 0.254829592, 0 }) |k| p = @mulAdd(V, p, t, @splat(k));
            const tail = @as(V, @splat(0.5)) * v * p * exp(-z * z);
            return @select(f32, v > @as(V, @splat(0)), v - tail, tail);
        }
    }.f);
}

pub fn geluTanh(x: []f32) void {
    each(x, x, struct {
        fn f(v: V) V {
            const s = v * @mulAdd(V, v * v, @splat(0.044715), @splat(1)) * @as(V, @splat(-2 * std.math.sqrt(2.0 / std.math.pi)));
            return v / (@as(V, @splat(1)) + exp(s));
        }
    }.f);
}

pub fn softmax(x: []f32) void {
    var hi: f32 = -std.math.inf(f32);
    for (x) |v| hi = @max(hi, v);
    for (x) |*v| v.* -= hi;
    each(x, x, exp);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) acc += x[i..][0..lanes].*;
    var sum = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) sum += x[i];
    for (x) |*v| v.* /= sum;
}

/// One row to zero mean and unit variance.
pub fn standardize(noalias y: []f32, noalias x: []const f32, eps: f32) void {
    const n: f32 = @floatFromInt(x.len);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) acc += x[i..][0..lanes].*;
    var mean = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) mean += x[i];
    mean /= n;
    for (y, x) |*a, b| a.* = b - mean;
    const s = 1 / @sqrt(dot(y, y) / n + eps);
    for (y) |*v| v.* *= s;
}

const testing = std.testing;

test "phonon: vector functions match the scalar ones, tails included" {
    var x: [203]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 101) / 9;
    inline for (.{ elu, silu, geluErf, geluTanh }, 0..) |f, which| {
        var y = x;
        if (which == 0) f(&y, &x) else f(&y);
        for (x, y) |a, b| {
            const v: f64 = a;
            const want = switch (which) {
                0 => if (v > 0) v else @exp(v) - 1,
                1 => v / (1 + @exp(-v)),
                // Φ by the midpoint rule, from -12.
                2 => blk: {
                    var s: f64 = 0;
                    const h = (v + 12) / 4000;
                    for (0..4000) |k| {
                        const u = -12 + (@as(f64, @floatFromInt(k)) + 0.5) * h;
                        s += @exp(-u * u / 2);
                    }
                    break :blk v * s * h / @sqrt(2 * std.math.pi);
                },
                else => 0.5 * v * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (v + 0.044715 * v * v * v))),
            };
            try testing.expectApproxEqAbs(want, @as(f64, b), 3e-6);
        }
    }
    softmax(&x);
    var sum: f64 = 0;
    for (x) |v| sum += v;
    try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-6);
    try testing.expectApproxEqRel(@exp(@as(f64, 1.0 / 9.0)), @as(f64, x[150] / x[149]), 1e-5);
}

test "phonon: the platform's product matches the portable one" {
    var prng = std.Random.DefaultPrng.init(5);
    var x: [5 * 40]f32 = undefined;
    var w: [37 * 37]f32 = undefined;
    for (&x) |*v| v.* = prng.random().floatNorm(f32);
    for (&w) |*v| v.* = prng.random().floatNorm(f32);
    for ([_]usize{ 1, 5 }) |rows| for ([_]bool{ false, true }) |transposed| {
        for ([_]bool{ false, true }) |accumulate| {
            var got: [5 * 30]f32 = @splat(7);
            var want = got;
            var p = Product{ .rows = rows, .inner = 33, .cols = 29, .x = &x, .ldx = 40, .w = &w, .ldw = 37, .y = &got, .ldy = 30, .scale = 0.5, .transposed = transposed, .accumulate = accumulate };
            product(p);
            p.y = &want;
            portable(p);
            // The columns past `cols` stay untouched.
            for (got, want) |a, b| try testing.expectApproxEqAbs(b, a, 1e-4);
        }
    };
}
