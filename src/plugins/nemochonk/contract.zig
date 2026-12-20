//! NemoChonk's fused Metal kernels under the kernel contract, at the Nano geometry (`fixtures/model-configs/
//! nemochonk.json`): the GDP decode row, conv, norms and Householder recurrences, the DSA indexer and sparse MQA, the
//! wide-residual read and write, the clamped ReLU², the gated RMS norm and the bf16 LM head. Served shapes cut the
//! independent axes (heads, vocabulary rows, tokens) to a few where the float64 reference would run for seconds;
//! each runs the same code at its own index.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../deepseek_v4/contract_kit.zig");
const gdn = @import("../../sdk/blocks/gdn/contract.zig");
const att = @import("../../sdk/blocks/attention/contract.zig");
const v41 = @import("../deepseek_v41/contract.zig");
const kernels = @import("kernels.zig");
const gdp_test = @import("gdp_test.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;
const Fill = spec.Fill;
const Sum = kit.Sum;
const Val = host.Val;
const U = host.U;
const inf = kit.inf;

const act: mlx.mlx_dtype = .bfloat16;
// GDP mixer: heads, key / value widths, Householder steps a token, conv taps.
const H = 24;
const DK = 128;
const DV = 64;
const KHH = 3;
const W = 4;
// Wide residual: hidden size and streams; the MoE expert width; DSA: query heads, head width, indexer heads.
const HID = 3072;
const S = 3;
const FF = 4096;
const HQ = 16;
const HD = 256;
const H_IDX = 4;
const D_IDX = 128;

fn ci(x: usize) c_int {
    return @intCast(x);
}

/// `v` as output `i` and its error as gate 3's allowance (depth one, f32 sums).
fn put(out: []f64, mag: []f64, i: usize, v: Val) void {
    out[i] = v.v;
    mag[i] = host.allowance(v.e);
}

const eps6 = spec.roundTo(.f32, 1e-6);

/// `xs` scaled in place to unit length as the GDP kernels do (eps 1e-6, precise rsqrt, the inverse times `scale`
/// rounded once, then each product rounded).
fn unit(xs: []Val, scale: ?Val, sum: Sum, terms: []f64) void {
    var inv = gdn.rmsInv(xs, 1, eps6, sum.acc, sum.order, terms);
    if (scale) |sc| inv = host.round(.float32, host.mul(inv, sc));
    for (xs) |*x| x.* = host.round(.float32, host.mul(x.*, inv));
}

/// rsqrt(sum(x^2) / n + eps) over a row `depth` roundings deep: the divide and the add round once each (n need not be
/// a power of two), precise rsqrt.
fn rmsInv(xs: []const Val, n: f64, eps: f64, depth: f64, sum: Sum, terms: []f64) Val {
    var e: f64 = 0;
    var m: f64 = 0;
    for (xs, terms[0..xs.len]) |x, *t| {
        t.* = x.v * x.v;
        e += 2 * @abs(x.v) * x.e + x.e * x.e;
        m += t.*;
    }
    const ss = sum.of(terms[0..xs.len]);
    const mean = ss / n;
    const ms = Val{ .v = mean + eps, .e = (e + spec.gamma(depth, U) * m) / n + U * (@abs(mean) + @abs(mean + eps)) };
    const r = 1 / @sqrt(ms.v);
    return .{ .v = r, .e = r * (0.51 * ms.e / ms.v + 4 * U) };
}

/// The shipped wrapper's outputs, in the launch's order.
const Outs = struct {
    a: [9]mlx.mlx_array = undefined,
    n: usize = 0,
    fn add(o: *Outs, x: mlx.mlx_array) void {
        o.a[o.n] = x;
        o.n += 1;
    }
};

// ── GDP: the Householder recurrence (decay, Khh delta-rule steps, one read-out a token) ──

const Route = enum { hh, hh_seq, dec, blk };

/// Shape: rows the heads, n the tokens, k the key width.
const Recur = struct {
    pub const Params = struct { route: Route };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        const h = s.rows;
        const t = s.n;
        if (h == 0 or t == 0 or s.k != DK or (p.route == .blk and t < 16)) return null;
        const db: usize = if (p.route == .blk) @intCast(kernels.gdpBlockRows(ci(t), ci(h), DV, @import("../../mlx/device.zig").device())) else 0;
        var g = if (p.route == .blk)
            metal.Geometry{ .grid = .{ ci(db * 8), ci(DV / db), ci(h) }, .tg = .{ ci(db * 8), 1, 1 } }
        else
            metal.Geometry{ .grid = .{ 32, DV, ci(h) }, .tg = .{ 32, 4, 1 } };
        g.out(&.{ 1, ci(t), ci(h), DV }, .float32);
        // The rig holds four dims: the kernels index their outputs flat, so [T, 1, H, Dv, Dk] lands as [T, H, Dv, Dk].
        if (p.route == .hh_seq) g.out(&.{ ci(t), ci(h), DV, DK }, .float32);
        g.out(&.{ 1, ci(h), DV, DK }, .float32);
        g.int("Dk", DK);
        g.int("Dv", DV);
        g.int("H", h);
        g.int("Khh", KHH);
        if (p.route == .blk) {
            g.int("DB", db);
            g.int("TB", 8);
        }
        return g;
    }

    fn normed(p: Params) bool {
        return p.route == .hh or p.route == .hh_seq;
    }

    /// q [1, T, H, Dk], k [T, H, Khh, Dk], v [T, H, Khh, Dv] (flat as the kernels read them), g [1, T, H], beta
    /// [1, T, H, Khh], the state [1, H, Dv, Dk]; the in-kernel-norm routes add T (and the capture's stride). Their q
    /// and k are raw conv outputs; the others' unit rows (q times 1 / sqrt(Dk)) as the conv kernel leaves them.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const h = c.shape.rows;
        const t = c.shape.n;
        const q = try c.add(.float32, &.{ 1, t, h, DK });
        const k = try c.add(.float32, &.{ t, h, KHH, DK });
        const v = try c.add(.float32, &.{ t, h, KHH, DV });
        const g = try c.add(.float32, &.{ 1, t, h });
        const beta = try c.add(.float32, &.{ 1, t, h, KHH });
        const s0 = try c.add(.float32, &.{ 1, h, DV, DK });
        kit.uniform(rng, q, -1, 1);
        kit.uniform(rng, k, -1, 1);
        kit.uniform(rng, v, -2, 2);
        kit.uniform(rng, g, 0.8, 1);
        kit.uniform(rng, beta, 0.1, 0.9);
        kit.uniform(rng, s0, -1, 1);
        if (normed(c.p)) {
            (try c.add(.int32, &.{}))[0] = @floatFromInt(t);
            if (c.p.route == .hh_seq) (try c.add(.int32, &.{}))[0] = @floatFromInt(h * DV * DK);
        } else {
            unitRows(q, 1 / @sqrt(@as(f64, DK)));
            unitRows(k, 1);
        }
        switch (f) {
            .random => {},
            .nonfinite => {
                host.plant(v, t * h * KHH, DV);
                s0[DK * 3 + 9] = kit.nan;
            },
            // A state and values past fp16's range: the state . k sums overflow it in any order.
            .stress => {
                kit.uniform(rng, v, -0x1p17, 0x1p17);
                kit.uniform(rng, s0, -0x1p17, 0x1p17);
            },
        }
    }

    fn unitRows(x: []f64, scale: f64) void {
        var r: usize = 0;
        while (r < x.len) : (r += DK) {
            var ss: f64 = 0;
            for (x[r..][0..DK]) |v| ss += v * v;
            for (x[r..][0..DK]) |*v| v.* *= scale / @sqrt(ss);
        }
    }

    pub fn count(p: Params, s: Shape) usize {
        const plane = s.rows * DV * DK;
        return s.n * s.rows * DV + (if (p.route == .hh_seq) s.n * plane else 0) + plane;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const h = c.shape.rows;
        const t = c.shape.n;
        const st = try a.alloc(Val, DK);
        defer a.free(st);
        const kv = try a.alloc(Val, DK);
        defer a.free(kv);
        const qv = try a.alloc(Val, DK);
        defer a.free(qv);
        const terms = try a.alloc(f64, DK);
        defer a.free(terms);
        const nrm = normed(c.p);
        const seq = c.p.route == .hh_seq;
        const y_len = t * h * DV;
        const plane = h * DV * DK;
        const qs = Val{ .v = 1 / @sqrt(@as(f64, DK)), .e = 2 * U / @sqrt(@as(f64, DK)) };
        for (0..h) |hh| for (0..DV) |dv| {
            const row = (hh * DV + dv) * DK;
            for (st, c.in(5)[row..][0..DK]) |*o, x| o.* = .exact(x);
            for (0..t) |tt| {
                const th = tt * h + hh;
                for (qv, c.in(0)[th * DK ..][0..DK]) |*o, x| o.* = .exact(x);
                if (nrm) unit(qv, qs, sum, terms);
                var y: Val = undefined;
                for (0..KHH) |j| {
                    for (kv, c.in(1)[(th * KHH + j) * DK ..][0..DK]) |*o, x| o.* = .exact(x);
                    if (nrm) unit(kv, null, sum, terms);
                    // The decay lands once, before the first step; later steps see a gate of exactly one.
                    const g = [1]Val{.exact(if (j == 0) c.in(3)[th] else 1)};
                    y = gdn.step(st, kv, qv, .exact(c.in(2)[(th * KHH + j) * DV + dv]), &g, .exact(c.in(4)[th * KHH + j]), 9, sum.acc, sum.order, terms);
                }
                put(out, mag, th * DV + dv, y);
                if (seq) for (st, 0..) |x, i| put(out, mag, y_len + tt * plane + row + i, x);
            }
            const fin = y_len + (if (seq) t * plane else 0);
            for (st, 0..) |x, i| put(out, mag, fin + row + i, x);
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const x = c.args;
        const t = ci(c.shape.n);
        const h = ci(c.shape.rows);
        const k = try sc.reshape(x[1], &.{ 1, t, h, KHH, DK });
        const v = try sc.reshape(x[2], &.{ 1, t, h, KHH, DV });
        const r = switch (c.p.route) {
            .hh, .hh_seq => try kernels.gdpHouseholder(sc, x[0], k, v, x[3], x[4], x[5], c.p.route == .hh_seq),
            .dec, .blk => try kernels.gdpHouseholderPrefill(sc, x[0], k, v, x[3], x[4], x[5]),
        };
        o.add(r.y);
        if (c.p.route == .hh_seq) o.add(r.state_seq);
        o.add(r.state);
    }
};

// ── GDP: depthwise causal conv, SiLU, q / k unit rows (q times 1 / sqrt(Dk)), the conv tail ──

/// Shape: rows the tokens, n the heads, k the key width.
const Conv = struct {
    pub const Params = struct {};
    /// Projection columns past the conv's (the gate's), which the strided read skips.
    const EXTRA = 64;

    fn dim(h: usize) usize {
        return h * (DK + KHH * DK + KHH * DV);
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        const t = s.rows;
        const h = s.n;
        if (t == 0 or h == 0 or s.k != DK) return null;
        const bt: usize = if (t >= 8) 8 else t;
        const slices = h * (1 + 2 * KHH);
        const tz: usize = if (slices >= 4) 4 else 1;
        var g = metal.Geometry{ .grid = .{ 32, ci((t + bt - 1) / bt), ci((slices + tz - 1) / tz * tz) }, .tg = .{ 32, 1, ci(tz) } };
        g.out(&.{ 1, ci(t), ci(h), DK }, .float32);
        // [1, T, H, Khh, D] flat, as the kernel indexes it (the rig holds four dims).
        g.out(&.{ ci(t), ci(h), KHH, DK }, .float32);
        g.out(&.{ ci(t), ci(h), KHH, DV }, .float32);
        g.out(&.{ 1, W - 1, ci(dim(h)) }, act);
        g.dtype("ConvT", act);
        g.int("W", W);
        g.int("H", h);
        g.int("Dk", DK);
        g.int("Dv", DV);
        g.int("Khh", KHH);
        g.int("BT", bt);
        return g;
    }

    /// The conv tail [1, W-1, conv], the projection [1, T, conv + EXTRA], the taps [conv, W, 1] in f32.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const t = c.shape.rows;
        const cd = dim(c.shape.n);
        const prev = try c.add(act, &.{ 1, W - 1, cd });
        const src = try c.add(act, &.{ 1, t, cd + EXTRA });
        const cw = try c.add(.float32, &.{ cd, W, 1 });
        kit.uniform(rng, prev, -2, 2);
        kit.uniform(rng, src, -2, 2);
        kit.uniform(rng, cw, -0.5, 0.5);
        if (f == .nonfinite) kit.plantRows(src, t, cd + EXTRA);
    }

    fn qN(s: Shape) usize {
        return s.rows * s.n * DK;
    }
    fn kN(s: Shape) usize {
        return s.rows * s.n * KHH * DK;
    }
    fn vN(s: Shape) usize {
        return s.rows * s.n * KHH * DV;
    }
    fn tailN(s: Shape) usize {
        return (W - 1) * dim(s.n);
    }
    const outs = [_]spec.Part{ .{ .elem = .f32, .count = qN }, .{ .elem = .f32, .count = kN }, .{ .elem = .f32, .count = vN }, .{ .elem = .bf16, .count = tailN } };

    pub fn count(_: Params, s: Shape) usize {
        return qN(s) + kN(s) + vN(s) + tailN(s);
    }

    /// Row `r` of concat(conv tail, projection), channel `ch`.
    fn row(c: anytype, r: usize, ch: usize) f64 {
        const cd = dim(c.shape.n);
        return if (r < W - 1) c.in(0)[r * cd + ch] else c.in(1)[(r - (W - 1)) * (cd + EXTRA) + ch];
    }

    fn activate(xs: [W]f64, taps: *const [W]f64) Val {
        var v: f64 = 0;
        var m: f64 = 0;
        for (xs, taps) |x, w| {
            v += x * w;
            m += @abs(x * w);
        }
        return host.round(.float32, host.silu(.{ .v = v, .e = spec.gamma(W, U) * m }));
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const t = c.shape.rows;
        const h = c.shape.n;
        const cd = dim(h);
        const acts = try a.alloc(Val, t * cd);
        defer a.free(acts);
        const terms = try a.alloc(f64, DK);
        defer a.free(terms);
        for (0..t) |tt| for (0..cd) |ch| {
            var xs: [W]f64 = undefined;
            for (&xs, 0..) |*x, r| x.* = row(c, tt + r, ch);
            acts[tt * cd + ch] = activate(xs, c.in(2)[ch * W ..][0..W]);
        };
        const qs = Val{ .v = 1 / @sqrt(@as(f64, DK)), .e = 2 * U / @sqrt(@as(f64, DK)) };
        const k0 = qN(c.shape);
        const v0 = k0 + kN(c.shape);
        const n0 = v0 + vN(c.shape);
        for (0..t) |tt| for (0..h) |hh| {
            const base = acts[tt * cd ..];
            const q = base[hh * DK ..][0..DK];
            unit(q, qs, sum, terms);
            for (q, 0..) |x, i| put(out, mag, (tt * h + hh) * DK + i, x);
            for (0..KHH) |j| {
                const r = (tt * h + hh) * KHH + j;
                const k = base[h * DK + (hh * KHH + j) * DK ..][0..DK];
                unit(k, null, sum, terms);
                for (k, 0..) |x, i| put(out, mag, k0 + r * DK + i, x);
                for (base[h * DK + h * KHH * DK + (hh * KHH + j) * DV ..][0..DV], 0..) |x, i| put(out, mag, v0 + r * DV + i, x);
            }
        };
        for (0..W - 1) |r| for (0..cd) |ch| {
            out[n0 + r * cd + ch] = row(c, t + r, ch);
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const r = try kernels.gdpConvSiluL2(sc, c.args[0], c.args[1], c.args[2], ci(c.shape.n), DK, DV, KHH);
        for ([_]mlx.mlx_array{ r.q_hat, r.k_hat, r.v_act, r.new_conv }) |x| o.add(x);
    }
};

/// Shape: rows counts heads and n counts independent slots, each with a single projected row.
const DecodeRow = struct {
    pub const Params = struct { slots: usize };
    const CONV = Conv.dim(1);
    const WIDTH = CONV + DV + 1 + KHH;
    const EPS: f32 = 1e-5;
    const FLOOR: f32 = -20;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        const h = s.rows;
        if (h == 0 or s.k != DK or s.n != p.slots) return null;
        var g = metal.Geometry{ .grid = .{ 32, 8, ci(h * s.n) }, .tg = .{ 32, 8, 1 } };
        g.out(&.{ 1, ci(s.n), ci(h * DV) }, act);
        for (0..s.n) |_| g.out(&.{ 1, W - 1, ci(h * CONV) }, act);
        for (0..s.n) |_| g.out(&.{ 1, ci(h), DV, DK }, .float32);
        g.int("H", h);
        g.int("EPS", @as(c_int, @bitCast(EPS)));
        g.int("FLOOR", @as(c_int, @bitCast(FLOOR)));
        return g;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const h = c.shape.rows;
        const n = c.shape.n;
        const p = try c.add(act, &.{ 1, n, h * WIDTH });
        const taps = try c.add(.float32, &.{ h * CONV, W, 1 });
        const exp_a = try c.add(.float32, &.{h});
        const bias = try c.add(.float32, &.{h});
        const weight = try c.add(.float32, &.{ 1, 1, h, DV });
        kit.uniform(rng, p, -2, 2);
        for (0..n) |i| {
            const row = p[i * h * WIDTH ..][0 .. h * WIDTH];
            kit.uniform(rng, row[h * (CONV + DV) ..][0..h], -8, 24);
            kit.uniform(rng, row[h * (CONV + DV + 1) ..], -12, 12);
        }
        kit.uniform(rng, taps, -0.5, 0.5);
        kit.uniform(rng, exp_a, 0.01, 1.5);
        kit.uniform(rng, bias, -1, 1);
        kit.uniform(rng, weight, 0.5, 1.5);
        for (0..n) |_| kit.uniform(rng, try c.add(act, &.{ 1, W - 1, h * CONV }), -2, 2);
        for (0..n) |i| {
            const state = try c.add(.float32, &.{ 1, h, DV, DK });
            // The stress case puts state values outside fp16's range.
            if (f == .stress) kit.uniform(rng, state, -0x1p17, 0x1p17) else kit.uniform(rng, state, -1, 1);
            if (f == .nonfinite and i == 0) state[DK * 3 + 9] = kit.nan;
        }
        if (f == .nonfinite) host.plant(p, n, h * WIDTH);
    }

    fn flatN(s: Shape) usize {
        return s.n * s.rows * DV;
    }
    fn tailN(s: Shape) usize {
        return s.n * (W - 1) * s.rows * CONV;
    }
    fn stateN(s: Shape) usize {
        return s.n * s.rows * DV * DK;
    }
    const outs = [_]spec.Part{ .{ .elem = .bf16, .count = flatN }, .{ .elem = .bf16, .count = tailN }, .{ .elem = .f32, .count = stateN } };

    pub fn count(_: Params, s: Shape) usize {
        return flatN(s) + tailN(s) + stateN(s);
    }

    fn decay(x: f64, bias: f64, a: f64) Val {
        const u = host.rt(.float32, x + bias);
        const soft = if (u <= 20) std.math.log1p(@exp(u)) else u;
        // Allow four ulps for each precise transcendental in softplus and the final exp.
        const sp = Val{ .v = soft, .e = if (u <= 20) U * @abs(u) / (1 + @exp(-u)) + 16 * U * soft else 0 };
        const g = host.mul(sp, .exact(-a));
        const v = @exp(@max(g.v, FLOOR));
        return .{ .v = v, .e = v * (g.e + U * @abs(g.v) + 8 * U) };
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const h = c.shape.rows;
        const n = c.shape.n;
        const cd = h * CONV;
        const acts = try a.alloc(Val, cd);
        defer a.free(acts);
        var st: [DK]Val = undefined;
        var terms: [DK]f64 = undefined;
        const qs = Val{ .v = 1 / @sqrt(@as(f64, DK)), .e = 2 * U / @sqrt(@as(f64, DK)) };
        for (0..n) |slot| {
            const p = c.in(0)[slot * h * WIDTH ..][0 .. h * WIDTH];
            const past = c.in(5 + slot);
            const tail = flatN(c.shape) + slot * (W - 1) * cd;
            @memcpy(out[tail..][0 .. (W - 2) * cd], past[cd..]);
            @memcpy(out[tail + (W - 2) * cd ..][0..cd], p[0..cd]);
            for (acts, 0..) |*x, ch| {
                x.* = Conv.activate(.{ past[ch], past[cd + ch], past[2 * cd + ch], p[ch] }, c.in(1)[ch * W ..][0..W]);
            }
            const keys = acts[h * DK ..];
            const values = keys[h * KHH * DK ..];
            const logits = p[cd + h * DV ..];
            for (0..h) |hh| {
                const q = acts[hh * DK ..][0..DK];
                unit(q, qs, sum, &terms);
                const g = [1]Val{decay(logits[hh], c.in(3)[hh], c.in(2)[hh])};
                var beta: [KHH]Val = undefined;
                for (&beta, 0..) |*b, j| {
                    unit(keys[(hh * KHH + j) * DK ..][0..DK], null, sum, &terms);
                    b.* = host.mlxSig(.float32, .exact(logits[h + hh * KHH + j]));
                }
                var z: [DV]Val = undefined;
                for (&z, 0..) |*o, dv| {
                    const row = (hh * DV + dv) * DK;
                    for (&st, c.in(5 + n + slot)[row..][0..DK]) |*x, v| x.* = .exact(v);
                    var y: Val = undefined;
                    for (beta, 0..) |b, j| {
                        const at = hh * KHH + j;
                        const one = [1]Val{.exact(1)};
                        y = gdn.step(&st, keys[at * DK ..][0..DK], q, values[at * DV + dv], if (j == 0) &g else &one, b, 9, sum.acc, sum.order, &terms);
                    }
                    const dst = flatN(c.shape) + tailN(c.shape) + slot * h * DV * DK + row;
                    for (st, 0..) |x, i| put(out, mag, dst + i, x);
                    const gate = host.round(.float32, host.silu(.exact(p[cd + hh * DV + dv])));
                    o.* = host.round(.float32, host.mul(y, gate));
                }
                const inv = rmsInv(&z, DV, EPS, 7, sum, &terms);
                for (z, 0..) |x, dv| {
                    const norm = host.round(.float32, host.mul(x, inv));
                    put(out, mag, (slot * h + hh) * DV + dv, host.round(.float32, host.mul(norm, .exact(c.in(4)[hh * DV + dv]))));
                }
            }
        }
    }

    fn weights(c: anytype) kernels.GdpDecodeWeights {
        return .{ .conv_w = c.args[1], .exp_a = c.args[2], .dt_bias = c.args[3], .o_norm = c.args[4], .floor = FLOOR, .eps = EPS };
    }

    pub fn replaced(c: anytype) ![]const u8 {
        var sc = Scope.init(c.scratch(), c.rig.stream());
        defer sc.deinit();
        const n = c.shape.n;
        var rows: [4]mlx.mlx_array = undefined;
        var all: [9]mlx.mlx_array = undefined;
        for (0..n) |i| {
            const p = try sc.slice(c.args[0], 1, ci(i), ci(i + 1));
            const r = try gdp_test.chain(&sc, p, c.args[5 + i], c.args[5 + n + i], weights(c));
            rows[i] = r.flat;
            all[1 + i] = r.conv;
            all[1 + n + i] = r.state;
        }
        all[0] = try sc.concat(rows[0..n], 1);
        return c.rig.bytesOf(all[0 .. 1 + 2 * n]);
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const n = c.shape.n;
        const r = try kernels.gdpDecode(sc, c.args[0], c.args[5..][0..n], c.args[5 + n ..][0..n], weights(c));
        o.add(r.flat);
        for (r.conv[0..n]) |x| o.add(x);
        for (r.state[0..n]) |x| o.add(x);
    }
};

// ── GDP read-out: z = o * silu(gate) from the projection's strided columns, per-head RMS norm, per-head weight ──

/// Shape: rows the tokens, n the heads, k the value width.
const NormGate = struct {
    pub const Params = struct {};
    const OFF = 32;

    fn cols(s: Shape) usize {
        return OFF + s.n * s.k + 16;
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        const t = s.rows;
        const h = s.n;
        if (t == 0 or h == 0 or s.k == 0 or s.k > 1024) return null;
        const nsg: usize = if (h >= 8) 8 else if (h >= 4) 4 else 1;
        var g = metal.Geometry{ .grid = .{ 32, ci(t), ci((h + nsg - 1) / nsg * nsg) }, .tg = .{ 32, 1, ci(nsg) } };
        g.out(&.{ 1, ci(t), ci(h * s.k) }, act);
        g.dtype("OutT", act);
        g.int("H", h);
        g.int("Dv", s.k);
        g.int("PER_HEAD_W", 1);
        return g;
    }

    /// o [1, T, H, Dv] f32, the projection [1, T, cols] (the gate at OFF), the per-head weight, OFF, eps.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const t = c.shape.rows;
        const o = try c.add(.float32, &.{ 1, t, c.shape.n, c.shape.k });
        const gate = try c.add(act, &.{ 1, t, cols(c.shape) });
        const w = try c.add(.float32, &.{c.shape.n * c.shape.k});
        (try c.add(.int32, &.{}))[0] = OFF;
        (try c.add(.float32, &.{}))[0] = 1e-5;
        kit.uniform(rng, o, -2, 2);
        kit.uniform(rng, gate, -4, 4);
        kit.uniform(rng, w, 0.5, 1.5);
        switch (f) {
            .random => {},
            .nonfinite => kit.plantRows(gate, t, cols(c.shape)),
            // Rows past fp16's range: their sums of squares overflow it in any order.
            .stress => kit.uniform(rng, o, -0x1p9, 0x1p9),
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n * s.k;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const dv = c.shape.k;
        const z = try a.alloc(Val, dv);
        defer a.free(z);
        const terms = try a.alloc(f64, dv);
        defer a.free(terms);
        const eps = c.in(4)[0];
        for (0..c.shape.rows) |t| for (0..c.shape.n) |h| {
            const at = (t * c.shape.n + h) * dv;
            for (z, 0..) |*x, d| {
                const g = host.round(.float32, host.silu(.exact(c.in(1)[t * cols(c.shape) + OFF + h * dv + d])));
                x.* = host.round(.float32, host.mul(.exact(c.in(0)[at + d]), g));
            }
            const inv = rmsInv(z, @floatFromInt(dv), eps, @floatFromInt((dv + 31) / 32 + 5), sum, terms);
            for (z, 0..) |x, d| put(out, mag, at + d, host.round(.float32, host.mul(host.round(.float32, host.mul(x, inv)), .exact(c.in(2)[h * dv + d]))));
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.rmsNormGatedPostStrided(sc, c.args[0], c.args[1], OFF, c.args[2], @floatCast(c.in(4)[0]), act));
    }
};

// ── wide residual: read (mix the streams, cast, RMS norm) and write (decay the streams, add the update) ──

/// Shape: rows the tokens, n the hidden size, k the streams.
const WideRead = struct {
    pub const Params = struct { rt: mlx.mlx_dtype };

    fn tg(h: usize) usize {
        return if (h <= 128) 32 else if (h <= 512) 128 else if (h <= 4096) 256 else 512;
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n > 16384 or s.k == 0 or s.k > 16) return null;
        var g = metal.Geometry{ .grid = .{ ci(tg(s.n)), ci(s.rows), 1 }, .tg = .{ ci(tg(s.n)), 1, 1 } };
        g.out(&.{ 1, ci(s.rows), ci(s.n) }, act);
        g.dtype("OutT", act);
        g.int("S", s.k);
        g.int("H", s.n);
        g.int("TG", tg(s.n));
        return g;
    }

    /// The streams [1, T, S, H], read weights (sigmoids), the norm's weight, eps.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const r = try c.add(c.p.rt, &.{ 1, c.shape.rows, c.shape.k, c.shape.n });
        const wr = try c.add(.float32, &.{c.shape.k});
        const nw = try c.add(act, &.{c.shape.n});
        (try c.add(.float32, &.{}))[0] = 1e-5;
        kit.uniform(rng, r, -2, 2);
        kit.uniform(rng, wr, 0.1, 0.9);
        kit.uniform(rng, nw, 0.5, 1.5);
        switch (f) {
            .random => {},
            .nonfinite => kit.plantRows(r, c.shape.rows * c.shape.k, c.shape.n),
            // Streams of one sign past fp16's range: the mixed row's sum of squares overflows it in any order.
            .stress => kit.uniform(rng, r, 0x1p8, 0x1p9),
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const h = c.shape.n;
        const ns = c.shape.k;
        const mix = try a.alloc(Val, h);
        defer a.free(mix);
        const terms = try a.alloc(f64, h);
        defer a.free(terms);
        // Each thread's chain over its elements, the lanes' tree, the simdgroups' tree.
        const depth: f64 = @floatFromInt((h + tg(h) - 1) / tg(h) + 10);
        for (0..c.shape.rows) |t| {
            for (mix, 0..) |*x, d| {
                var v: f64 = 0;
                var m: f64 = 0;
                for (0..ns) |s| {
                    const p = c.in(0)[(t * ns + s) * h + d] * c.in(1)[s];
                    v += p;
                    m += @abs(p);
                }
                x.* = host.round(act, .{ .v = v, .e = spec.gamma(@floatFromInt(ns), U) * m });
            }
            const inv = rmsInv(mix, @floatFromInt(h), c.in(3)[0], depth, sum, terms);
            for (mix, 0..) |x, d| put(out, mag, t * h + d, host.round(.float32, host.mul(host.round(.float32, host.mul(x, inv)), .exact(c.in(2)[d]))));
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.wideReadRms(sc, c.args[0], c.args[1], c.args[2], @floatCast(c.in(3)[0])));
    }
};

/// Shape: rows the tokens, n the hidden size, k the streams.
const WideWrite = struct {
    pub const Params = struct { rt: mlx.mlx_dtype };

    fn tg(h: usize) usize {
        return if (h <= 64) 64 else if (h <= 128) 128 else 256;
    }

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or s.k > 16) return null;
        var g = metal.Geometry{ .grid = .{ ci((s.n + tg(s.n) - 1) / tg(s.n) * tg(s.n)), ci(s.rows), 1 }, .tg = .{ ci(tg(s.n)), 1, 1 } };
        g.out(&.{ 1, ci(s.rows), ci(s.k), ci(s.n) }, p.rt);
        g.dtype("RT", p.rt);
        g.int("S", s.k);
        g.int("H", s.n);
        return g;
    }

    /// The streams [1, T, S, H], the update [1, T, H], retention and write weights.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const r = try c.add(c.p.rt, &.{ 1, c.shape.rows, c.shape.k, c.shape.n });
        const u = try c.add(act, &.{ 1, c.shape.rows, c.shape.n });
        const ret = try c.add(.float32, &.{c.shape.k});
        const ww = try c.add(.float32, &.{c.shape.k});
        kit.uniform(rng, r, -2, 2);
        kit.uniform(rng, u, -2, 2);
        kit.uniform(rng, ret, 0.5, 1);
        kit.uniform(rng, ww, 0, 2);
        if (f == .nonfinite) kit.plantRows(r, c.shape.rows * c.shape.k, c.shape.n);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.k * s.n;
    }

    /// fma(r, ret, u * w_w): the product rounds to f32, the fma once more before a bf16 store (the f32 store is the
    /// bound's own rounding); a cancelling sum keeps the product's error, not one relative to the result.
    pub fn compute(c: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const h = c.shape.n;
        const ns = c.shape.k;
        for (0..c.shape.rows) |t| for (0..ns) |s| for (0..h) |d| {
            const i = (t * ns + s) * h + d;
            const uw = host.round(.float32, .exact(c.in(1)[t * h + d] * c.in(3)[s]));
            const v = c.in(0)[i] * c.in(2)[s] + uw.v;
            put(out, mag, i, .{ .v = v, .e = uw.e + (if (c.p.rt == .float32) 0 else U * @abs(v)) });
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.wideWrite(sc, c.args[0], c.args[1], c.args[2], c.args[3]));
    }
};

// ── MoE activation: relu(C * tanh(z / C))^2 ──

const CLAMP: f64 = 16;

/// Shape: rows the tokens, n the expert width.
const Relu2 = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        const n = s.rows * s.n;
        if (n == 0 or s.k != 1) return null;
        var g = metal.Geometry{ .grid = .{ ci(((n + 3) / 4 + 255) / 256 * 256), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n) }, act);
        g.dtype("OutT", act);
        return g;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const z = try c.add(act, &.{ c.shape.rows, c.shape.n });
        const p = try c.add(.float32, &.{2});
        p[0] = CLAMP;
        p[1] = 1 / CLAMP;
        (try c.add(.int32, &.{}))[0] = @floatFromInt(z.len);
        kit.uniform(rng, z, -40, 40);
        if (f == .nonfinite) kit.plantRows(z, c.shape.rows, c.shape.n);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(c: anytype, out: []f64, _: []f64, _: Sum) !void {
        for (out, c.in(0)) |*o, v| {
            const clamped = spec.roundTo(.bf16, CLAMP * std.math.tanh(v / CLAMP));
            const r = if (std.math.isNan(v)) v else @max(clamped, 0);
            o.* = r * r;
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.clampedRelu2(sc, c.args[0], CLAMP, act));
    }
};

// ── LM head: f32 logits of bf16 rows ──

const MxUp = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.k != 768 or s.rows == 0 or s.rows > 8 or s.n == 0 or s.n > FF or s.n % 8 != 0) return null;
        var g = metal.Geometry{ .grid = .{ 64, ci(s.n / 8), ci(s.rows * 10) }, .tg = .{ 64, 1, 1 } };
        g.out(&.{ ci(s.rows), 10, 1, ci(s.n) }, act);
        g.int("N", s.n);
        return g;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const s = c.shape;
        const x = try c.add(act, &.{ s.rows, 1, 1, s.k });
        const w = try c.add(.uint32, &.{ 3, s.n, s.k / 8 });
        const scales = try c.add(.uint8, &.{ 3, s.n, s.k / 32 });
        const ids = try c.add(.uint32, &.{ s.rows, 10 });
        kit.uniform(rng, x, -2, 2);
        for (w) |*v| v.* = @floatFromInt(rng.int(u32));
        for (scales) |*v| v.* = @floatFromInt(119 + @as(u8, rng.int(u3)));
        for (ids, 0..) |*v, i| v.* = @floatFromInt(i % 3);
        if (f == .nonfinite) kit.plantRows(x, s.rows, s.k);
        if (f == .stress) {
            @memset(scales, 127);
            @memset(w, 0x77777777);
            for (0..s.rows) |r| {
                const v = x[r * s.k ..][0..768];
                for (v[0..384], v[384..]) |*p, *q| {
                    p.* = @floatFromInt(rng.intRangeAtMost(u8, 1, 128));
                    q.* = -p.*;
                }
                v[0] += 1;
                rng.shuffle(f64, v[384..]);
            }
        }
    }

    // Four-term dot, pair, three stripes and a 32-lane reduction.
    fn depth(_: Shape) usize {
        return 4 + 1 + 3 + 5;
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * 10 * s.n;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        var t: [768]f64 = undefined;
        for (out, mag, 0..) |*y, *m, i| {
            const slot = i / c.shape.n;
            const e: usize = @intFromFloat(c.in(3)[slot]);
            const row = e * c.shape.n + i % c.shape.n;
            for (&t, 0..) |*p, j| {
                const packed_w: u32 = @intFromFloat(c.in(1)[row * 96 + j / 8]);
                const code: u4 = @truncate(packed_w >> @intCast(j % 8 * 4));
                p.* = c.in(0)[slot / 10 * 768 + j] * host.e2m1(code) * host.e8m0(@intFromFloat(c.in(2)[row * 24 + j / 32]));
                m.* += @abs(p.*);
            }
            y.* = sum.of(&t);
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add((try kernels.mxUp(sc, c.args[0], c.args[1], c.args[2], c.args[3])) orelse return error.KernelDeclined);
    }
};

/// Shape: rows the tokens (1..8 small or 9..24 wide a launch), n the vocabulary rows, k the hidden size.
fn LmHead(comptime wide: bool) type {
    return struct {
        pub const Params = struct {};

        pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
            const max_r: usize = if (wide) 24 else 8;
            const tile_n: usize = if (wide) 8 else 16;
            if (s.rows == 0 or s.rows > max_r or s.n == 0 or s.k < 8 or s.k % 4 != 0) return null;
            var g = metal.Geometry{ .grid = .{ 256, ci((s.n + tile_n - 1) / tile_n), 1 }, .tg = .{ 256, 1, 1 } };
            g.out(&.{ ci(s.rows), ci(s.n) }, .float32);
            g.dtype("XT", act);
            g.int("M", s.rows);
            g.int("K", s.k);
            return g;
        }

        pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
            const k = c.shape.k;
            const x = try c.add(act, &.{ c.shape.rows, k });
            const w = try c.add(.bfloat16, &.{ c.shape.n, k });
            (try c.add(.int32, &.{}))[0] = @floatFromInt(c.shape.n);
            kit.uniform(rng, x, -2, 2);
            kit.uniform(rng, w, -0.05, 0.05);
            switch (f) {
                .random => {},
                .nonfinite => kit.plantRows(x, c.shape.rows, k),
                .stress => {
                    try v41.stressDot(rng, x[0..k], w, c.shape.n, k, 64, 7, c.scratch());
                    for (1..c.shape.rows) |r| @memcpy(x[r * k ..][0..k], x[0..k]);
                },
            }
        }

        pub fn count(_: Params, s: Shape) usize {
            return s.rows * s.n;
        }

        pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
            const k = c.shape.k;
            const t = try c.scratch().alloc(f64, k);
            defer c.scratch().free(t);
            for (0..c.shape.rows) |m| for (0..c.shape.n) |v| {
                for (t, 0..) |*p, i| p.* = c.in(0)[m * k + i] * c.in(1)[v * k + i];
                out[m * c.shape.n + v] = sum.of(t);
                for (t) |p| mag[m * c.shape.n + v] += @abs(p);
            };
        }

        pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
            o.add(try kernels.lmHeadBf16F32(sc, c.args[0], c.args[1]));
        }
    };
}

/// A lane's fma chain (four products an iteration, a stride of 128), then the 32-lane tree.
fn depthLm(s: Shape) usize {
    return (s.k + 127) / 128 * 4 + 5;
}

// ── DSA: the Lightning indexer's scores and the sparse MQA over its picks ──

/// Shape: rows the queries, n the cached tokens (the queries the last of them), k the indexer's head width.
const Indexer = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n < s.rows or s.k < 8 or s.k > 128 or s.k % 8 != 0) return null;
        var g = metal.Geometry{ .grid = .{ 128, ci((s.rows + 15) / 16), ci((s.n + 31) / 32) }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n) }, .float32);
        g.dtype("KT", act);
        g.int("H_idx", H_IDX);
        g.int("D_idx", s.k);
        g.int("K_NDIM", 4);
        g.int("W_NDIM", 3);
        return g;
    }

    /// q [T, H_idx, D_idx], the cache's keys [1, 1, T_all, HD + D_idx] (the indexer's columns last), the head
    /// weights [1, T, H_idx], the columns' offset, the weights' scale, the first query's position.
    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const t = c.shape.rows;
        const n = c.shape.n;
        const d = c.shape.k;
        const q = try c.add(act, &.{ t, H_IDX, d });
        const keys = try c.add(act, &.{ 1, 1, n, HD + d });
        const w = try c.add(act, &.{ 1, t, H_IDX });
        (try c.add(.int32, &.{}))[0] = HD;
        const wsc = try c.add(.float32, &.{});
        (try c.add(.int32, &.{}))[0] = @floatFromInt(n - t);
        kit.uniform(rng, q, -1, 1);
        kit.uniform(rng, keys, -1, 1);
        kit.uniform(rng, w, -1, 1);
        wsc[0] = 1 / @sqrt(@as(f64, @floatFromInt(d * H_IDX)));
        switch (f) {
            .random => {},
            .nonfinite => kit.plantRows(q, t * H_IDX, d),
            .stress => {
                // One head, unit weights, mirrored integer rows (`stressDot`), keys negated so relu passes the
                // small positive totals; their partial sums overflow fp16 in any order.
                @memset(w, 1);
                wsc[0] = 1;
                @memset(q, 0);
                const xs = try c.scratch().alloc(f64, d);
                defer c.scratch().free(xs);
                const ks = try c.scratch().alloc(f64, n * d);
                defer c.scratch().free(ks);
                try v41.stressDot(rng, xs, ks, n, d, 256, 256, c.scratch());
                for (0..n) |s| for (0..d) |j| {
                    keys[s * (HD + d) + HD + j] = -ks[s * d + j];
                };
                for (0..t) |l| @memcpy(q[l * H_IDX * d ..][0..d], xs);
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const t = c.shape.rows;
        const n = c.shape.n;
        const d = c.shape.k;
        const off: usize = @intFromFloat(c.in(5)[0]);
        const terms = try c.scratch().alloc(f64, d);
        defer c.scratch().free(terms);
        var heads: [H_IDX]f64 = undefined;
        for (0..t) |l| for (0..n) |s| {
            const i = l * n + s;
            if (s > off + l) {
                out[i] = -inf;
                continue;
            }
            for (&heads, 0..) |*hv, h| {
                for (terms, 0..) |*p, j| p.* = c.in(0)[(l * H_IDX + h) * d + j] * c.in(1)[s * (HD + d) + HD + j];
                const dot = sum.of(terms);
                var dm: f64 = 0;
                for (terms) |p| dm += @abs(p);
                const w = spec.roundTo(.f32, c.in(2)[l * H_IDX + h] * c.in(4)[0]);
                hv.* = w * (if (std.math.isNan(dot)) dot else @max(dot, 0));
                mag[i] += @abs(w) * (dm + @abs(dot));
            }
            out[i] = sum.of(&heads);
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.dsaIndexerScores(sc, c.args[0], c.args[1], HD, c.args[2], @floatCast(c.in(4)[0]), @intFromFloat(c.in(5)[0])));
    }
};

fn depthIdx(s: Shape) usize {
    return s.k + H_IDX + 1;
}

/// Shape: rows the query heads, n the queries, k the picks a query (K_top). The cache holds 2 K_top tokens before the
/// queries; each query's picks are distinct positions, some past its own (masked), one past the cache (skipped).
const Sparse = struct {
    pub const Params = struct {};
    const BK = 16;
    const KCOLS = HD + D_IDX;

    fn nsg(hq: usize) usize {
        return if (hq <= 16) 2 else 4;
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n < 16 or s.k == 0) return null;
        const bh = nsg(s.rows) * 8;
        var g = metal.Geometry{ .grid = .{ ci(nsg(s.rows) * 32), ci(s.n), ci((s.rows + bh - 1) / bh) }, .tg = .{ ci(nsg(s.rows) * 32), 1, 1 } };
        g.out(&.{ 1, ci(s.n), ci(s.rows), HD }, act);
        g.dtype("T", act);
        g.int("D", HD);
        g.int("BK", BK);
        g.int("NSG", nsg(s.rows));
        return g;
    }

    fn cached(s: Shape) usize {
        return 2 * s.k + s.n;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const t = c.shape.n;
        const kt = c.shape.k;
        const n = cached(c.shape);
        const q = try c.add(act, &.{ 1, t, c.shape.rows, HD });
        const keys = try c.add(act, &.{ 1, 1, n, KCOLS });
        const v = try c.add(act, &.{ 1, 1, n, HD });
        const sel = try c.add(.uint32, &.{ t, kt });
        (try c.add(.int32, &.{}))[0] = @floatFromInt(2 * kt);
        (try c.add(.float32, &.{}))[0] = 1 / @sqrt(@as(f64, HD));
        kit.uniform(rng, q, -1, 1);
        kit.uniform(rng, keys, -1, 1);
        kit.uniform(rng, v, -2, 2);
        const pos = try c.scratch().alloc(usize, n);
        defer c.scratch().free(pos);
        for (pos, 0..) |*p, i| p.* = i;
        for (0..t) |r| {
            rng.shuffle(usize, pos);
            for (sel[r * kt ..][0..kt], pos[0..kt]) |*o, p| o.* = @floatFromInt(p);
            sel[r * kt + kt - 1] = 0xFFFF_FFFF;
        }
        switch (f) {
            .random => {},
            .nonfinite => {
                kit.plantRows(v, n, HD);
                for (0..4) |i| sel[i] = @floatFromInt(i);
            },
            // Positive q and keys in [16, 32]: every q . k is at least 256 * 256, past fp16's 65504 in any order.
            .stress => {
                kit.uniform(rng, q, 16, 32);
                kit.uniform(rng, keys, 16, 32);
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.n * s.rows * HD;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const a = c.scratch();
        const hq = c.shape.rows;
        const t = c.shape.n;
        const kt = c.shape.k;
        const n = cached(c.shape);
        const off = 2 * kt;
        const keys = try a.alloc(att.Key, kt);
        defer a.free(keys);
        const ends = try a.alloc(usize, (kt + BK - 1) / BK);
        defer a.free(ends);
        for (ends, 0..) |*e, b| e.* = @min((b + 1) * BK, kt);
        const zero = try a.alloc(f64, HD);
        defer a.free(zero);
        @memset(zero, 0);
        const o = try a.alloc(f64, HD);
        defer a.free(o);
        const eo = try a.alloc(f64, HD);
        defer a.free(eo);
        const terms = try a.alloc(f64, HD);
        defer a.free(terms);
        const scale = spec.roundTo(.f32, spec.roundTo(.f32, c.in(5)[0]) * spec.roundTo(.f32, std.math.log2e));
        const sim: att.Sim = if (sum.acc) |acc| .{ .acc = acc, .order = sum.order } else null;
        for (0..t) |tt| for (0..hq) |h| {
            const qrow = c.in(0)[(tt * hq + h) * HD ..][0..HD];
            for (keys, c.in(3)[tt * kt ..][0..kt]) |*k, pf| {
                const p: usize = @intFromFloat(pf);
                if (p > off + tt or p >= n) {
                    k.* = .{ .s = -inf, .on = false, .v = zero };
                    continue;
                }
                const d = att.dot(qrow, c.in(1)[p * KCOLS ..][0..HD], scale, HD + 1, 2, sim, terms);
                k.* = .{ .s = d.v, .e = d.e, .v = c.in(2)[p * HD ..][0..HD] };
            }
            const r = att.online(.{ .base2 = true }, .{ .m = spec.roundTo(.f32, -3.0e38) }, keys, ends, o, eo);
            // No visible pick: the kernel writes zeros.
            if (r.l == 0) {
                @memset(o, 0);
                @memset(eo, 0);
            } else att.normalize(r, o, eo);
            const at = (tt * hq + h) * HD;
            for (o, eo, 0..) |x, e, i| put(out, mag, at + i, .{ .v = x, .e = e });
        };
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try kernels.dsaSparseMqaPrefill(sc, c.args[0], c.args[1], c.args[2], c.args[3], @intFromFloat(c.in(4)[0]), @floatCast(c.in(5)[0])));
    }
};

// ── launches ──

/// `m12`: the least M1 and M2 limit `kernel contract offline` compiled across the launch's shapes (both families
/// agree for every NemoChonk kernel).
fn launch(comptime name: [:0]const u8, comptime ins: []const [*:0]const u8, comptime outs: []const [*:0]const u8, comptime src: [:0]const u8, comptime header: [:0]const u8, contiguous: bool, tg_bytes: u32, m12: u32) metal.Launch {
    return .{ .name = name, .inputs = ins, .outputs = outs, .source = src, .header = header, .contiguous = contiguous, .tg_bytes = tg_bytes, .m1 = m12, .m2 = m12 };
}

const recur_ins = [_][*:0]const u8{ "q", "k", "v", "g_decay", "beta", "state_in", "T" };
const recur_seq_ins = [_][*:0]const u8{ "q", "k", "v", "g_decay", "beta", "state_in", "T", "seq_stride" };
const prenorm_ins = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "g_decay", "beta", "state_in" };

const hh_l = launch("nemochonk_gdp_hh", &recur_ins, &.{ "y", "state_out" }, kernels.gdpHouseholderSource(false), "", true, 0, 1024);
const hh_seq_l = launch("nemochonk_gdp_hh_seq", &recur_seq_ins, &.{ "y", "state_seq", "state_out" }, kernels.gdpHouseholderSource(true), "", true, 0, 1024);
const dec_l = launch("nemochonk_gdp_hh_prenorm_dec", &prenorm_ins, &.{ "y", "state_out" }, kernels.GDP_HH_PRENORM_DECODE_SOURCE, "", false, 0, 1024);
// k_s, q_s, v_s, g_s and b_s in f32 at TB 8, Khh 3, Dk 128, DB 32.
const blk_l = launch("nemochonk_gdp_hh_prefill_blk", &prenorm_ins, &.{ "y", "state_out" }, kernels.GDP_HH_PREFILL_BLOCKED_SOURCE, "", false, 4 * 8 * (KHH * (DK + 4) + (DK + 4) + KHH * (32 + 4) + 1 + KHH), 448);
const conv_l = launch("nemochonk_gdp_conv_silu_l2", &.{ "prev_conv", "qkv_src", "conv_w" }, &.{ "q_hat", "k_hat", "v_act", "new_conv" }, kernels.GDP_CONV_SILU_L2_SOURCE, "", false, 0, 1024);

fn decodeLaunch(comptime slots: usize) metal.Launch {
    const k = kernels.GdpDecodeKernel(slots);
    const bytes = 4 * (DK + KHH * DK + KHH * DV + DV + 1 + KHH);
    // 256 is the required thread count pending offline M1/M2 measurements.
    return launch(k.name, &k.inputs, &k.outputs, kernels.GDP_DECODE_SOURCE, k.header, true, bytes, 256);
}

const decode_ls = [_]metal.Launch{ decodeLaunch(1), decodeLaunch(2), decodeLaunch(4) };

const norm_l = launch("nemochonk_rms_norm_gated_post_strided", &.{ "o_f32", "gate_src", "weight", "gate_col_offset", "eps" }, &.{"out"}, kernels.RMS_NORM_GATED_POST_SOURCE, "", false, 0, 1024);
const read_l = launch("nemochonk_wide_read_rms", &.{ "r_streams", "w_r", "norm_w", "eps" }, &.{"out"}, kernels.WIDE_READ_RMS_SOURCE, "", true, 4 * 32, 1024);
const write_l = launch("nemochonk_wide_write", &.{ "r_streams", "u", "ret", "w_w" }, &.{"out"}, kernels.WIDE_WRITE_SOURCE, "", true, 0, 1024);
const relu2_l = launch("nemochonk_clamped_relu2", &.{ "z", "params", "N_elem" }, &.{"out"}, kernels.CLAMPED_RELU2_SOURCE, "", true, 0, 1024);
const mx_up_l = launch("nemochonk_mx_up", &.{ "x", "w", "s", "ids" }, &.{"out"}, kernels.MX_UP_SOURCE, "", true, 0, 1024);
const lm_l = launch("nemochonk_lm_head_bf16_f32", &.{ "x", "w", "V_dim" }, &.{"out"}, kernels.LM_HEAD_BF16_F32_SOURCE, "", true, 0, 768);
const lm_wide_l = launch("nemochonk_lm_head_bf16_f32_wide", &.{ "x", "w", "V_dim" }, &.{"out"}, kernels.LM_HEAD_BF16_F32_WIDE_SOURCE, "", true, 0, 512);
// Ks [D_idx][BS + 8] in KT (bf16).
const idx_l = launch("nemochonk_dsa_indexer_scores", &.{ "q_idx", "k_full", "w_idx", "k_col_offset", "weights_scale", "offset" }, &.{"out"}, kernels.DSA_INDEXER_SCORES_SOURCE, kernels.MMA_HEADER, false, 2 * D_IDX * 40, 1024);
// KVs: the larger of Ks [D][BK + 2] and Vs [BK][D + 2] in T (bf16), and pos_s [BK].
const sparse_l = launch("nemochonk_dsa_sparse_mqa_prefill", &.{ "q", "k_full", "v_all", "sel_idx", "offset", "sm_scale" }, &.{"out"}, kernels.DSA_SPARSE_MQA_PREFILL_SOURCE, kernels.MMA_HEADER, false, 2 * HD * (Sparse.BK + 2) + 4 * Sparse.BK, 1024);

fn recurSpec(comptime name: []const u8, served: []const Shape, tiles: [3]spec.Tile) spec.Spec {
    return .{ .name = name, .accum = .f32, .depth = host.depthOne, .out = .f32, .tiles = tiles, .served = served, .sums = .{ .exact = false } };
}

const one_step: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "one fused multiply-add an element: no sums" };

pub fn register(set: *kc.Set) !void {
    try kit.add(set, MxUp, &mx_up_l, .{}, .{
        .name = "nemochonk MXFP4 up",
        .accum = .f32,
        .depth = MxUp.depth,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 8, .step = 8, .min = 8 }, .{ .size = 256, .step = 768, .min = 768 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 768 }, .{ .rows = 4, .n = 32, .k = 768 } },
    });
    try kit.add(set, Recur, &hh_l, .{ .route = .hh }, recurSpec("nemochonk gdp_hh (in-kernel l2 norms)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 4, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &hh_seq_l, .{ .route = .hh_seq }, recurSpec("nemochonk gdp_hh_seq (verify, per-token states)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 4, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &dec_l, .{ .route = .dec }, recurSpec("nemochonk gdp_hh_prenorm_dec (T < 16)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 15, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &blk_l, .{ .route = .blk }, recurSpec("nemochonk gdp_hh_prefill_blk (T >= 16)", &.{ .{ .rows = H, .n = 16, .k = DK }, .{ .rows = 2, .n = 64, .k = DK } }, .{ .{}, .{ .size = 24, .min = 16 }, .{} }));
    try kit.add(set, Conv, &conv_l, .{}, .{
        .name = "nemochonk gdp_conv_silu_l2",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .outs = &Conv.outs,
        .tiles = .{ .{ .size = 8 }, .{}, .{} },
        .served = &.{ .{ .rows = 1, .n = H, .k = DK }, .{ .rows = 64, .n = H, .k = DK } },
        .sums = .{ .exact = false },
    });
    inline for (.{ 1, 2, 4 }, &decode_ls) |slots, *l| try kit.add(set, DecodeRow, l, .{ .slots = slots }, .{
        .name = std.fmt.comptimePrint("nemochonk gdp_decode ({d} slots)", .{slots}),
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .outs = &DecodeRow.outs,
        .replaces = "the gate ops, gdp_conv_silu_l2, gdp_hh_prenorm_dec and rms_norm_gated_post_strided",
        .served = &.{ .{ .rows = H, .n = slots, .k = DK }, .{ .rows = 12, .n = slots, .k = DK }, .{ .rows = 20, .n = slots, .k = DK }, .{ .rows = 40, .n = slots, .k = DK } },
        .sums = .{ .exact = false },
    });
    // fp16 sums of the stress rows' squares overflow; a bf16 sum of positive squares stays within a few of its own
    // roundings, which the bf16 output's rounding hides.
    const norm_sums: spec.Sums = .{ .bf16 = 0, .exact = false, .why = "positive squares: a bf16 sum stays near the bf16 output's own rounding" };
    try kit.add(set, NormGate, &norm_l, .{}, .{
        .name = "nemochonk rms_norm_gated_post_strided",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32 } },
        .served = &.{ .{ .rows = 1, .n = H, .k = DV }, .{ .rows = 16, .n = H, .k = DV } },
        .sums = norm_sums,
    });
    inline for (.{ .{ "bf16", mlx.mlx_dtype.bfloat16 }, .{ "f32", mlx.mlx_dtype.float32 } }) |rt| {
        try kit.add(set, WideRead, &read_l, .{ .rt = rt[1] }, .{
            .name = "nemochonk wide_read_rms (" ++ rt[0] ++ " streams)",
            .accum = .f32,
            .depth = host.depthOne,
            .out = .bf16,
            .served = &.{ .{ .rows = 1, .n = HID, .k = S }, .{ .rows = 16, .n = HID, .k = S } },
            .sums = norm_sums,
        });
        try kit.add(set, WideWrite, &write_l, .{ .rt = rt[1] }, .{
            .name = "nemochonk wide_write (" ++ rt[0] ++ " streams)",
            .accum = .f32,
            .depth = host.depthOne,
            .out = host.elemOf(rt[1]),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
            .served = &.{ .{ .rows = 1, .n = HID, .k = S }, .{ .rows = 16, .n = HID, .k = S } },
            .sums = one_step,
        });
    }
    try kit.add(set, Relu2, &relu2_l, .{}, .{
        .name = "nemochonk clamped_relu2",
        .accum = .none,
        .depth = host.depthOne,
        // tanh's 5 ulps (precise) and the square's rounding, doubled by the square: 21 f32 units.
        .ops = 21,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 4 }, .{} },
        .served = &.{ .{ .rows = 1, .n = FF, .k = 1 }, .{ .rows = 64, .n = FF, .k = 1 } },
    });
    try kit.add(set, LmHead(false), &lm_l, .{}, .{
        .name = "nemochonk lm_head_bf16_f32",
        .accum = .f32,
        .depth = depthLm,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 16 }, .{ .size = 128, .step = 4, .min = 4 } },
        .served = &.{ .{ .rows = 1, .n = 1029, .k = HID }, .{ .rows = 8, .n = 1029, .k = HID } },
    });
    try kit.add(set, LmHead(true), &lm_wide_l, .{}, .{
        .name = "nemochonk lm_head_bf16_f32_wide",
        .accum = .f32,
        .depth = depthLm,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 8 }, .{ .size = 128, .step = 4, .min = 4 } },
        .served = &.{ .{ .rows = 9, .n = 1029, .k = HID }, .{ .rows = 24, .n = 1029, .k = HID } },
    });
    try kit.add(set, Indexer, &idx_l, .{}, .{
        .name = "nemochonk dsa_indexer_scores",
        .accum = .f32,
        .depth = depthIdx,
        .out = .f32,
        .tiles = .{ .{ .size = 16 }, .{ .size = 32 }, .{} },
        .served = &.{ .{ .rows = 16, .n = 80, .k = D_IDX }, .{ .rows = 64, .n = 200, .k = D_IDX } },
        .known = v41.relu_nan,
    });
    try kit.add(set, Sparse, &sparse_l, .{}, .{
        .name = "nemochonk dsa_sparse_mqa_prefill",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, .{}, .{ .size = Sparse.BK } },
        .served = &.{ .{ .rows = HQ, .n = 16, .k = 64 }, .{ .rows = HQ, .n = 32, .k = 128 } },
        .sums = .{ .exact = false },
    });
}

// ── tests ──

fn expectWrapper(comptime D: type, l: *const metal.Launch, p: D.Params, shape: Shape) !void {
    const a = std.testing.allocator;
    var c = kit.Case(D).init(a, l, p);
    defer c.deinit();
    try std.testing.expect(try c.prepare(shape, .random, 7));
    try c.run();
    const ours = try a.dupe(u8, c.rig.outputBytes());
    defer a.free(ours);
    var sc = Scope.init(a, c.rig.stream());
    defer sc.deinit();
    var o = Outs{};
    try D.shipped(&c, &sc, &o);
    try std.testing.expectEqualSlices(u8, try c.rig.bytesOf(o.a[0..o.n]), ours);
}

test "kernel contract nemochonk: gates 1-4 pass on every kernel" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY nemochonk contract: {d}/{d} kernels pass gates 1-4, {d} problems\n", .{ t.passed, t.kernels, t.problems() });
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}

test "kernel contract nemochonk: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (@import("../../mlx/device.zig").naxAvailable()) try expectWrapper(MxUp, &mx_up_l, .{}, .{ .rows = 4, .n = 32, .k = 768 });
    try expectWrapper(Recur, &hh_l, .{ .route = .hh }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &hh_seq_l, .{ .route = .hh_seq }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &dec_l, .{ .route = .dec }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &blk_l, .{ .route = .blk }, .{ .rows = 2, .n = 20, .k = DK });
    try expectWrapper(Conv, &conv_l, .{}, .{ .rows = 9, .n = H, .k = DK });
    inline for (.{ 1, 2, 4 }, &decode_ls) |slots, *l| try expectWrapper(DecodeRow, l, .{ .slots = slots }, .{ .rows = 20, .n = slots, .k = DK });
    try expectWrapper(NormGate, &norm_l, .{}, .{ .rows = 3, .n = H, .k = DV });
    try expectWrapper(WideRead, &read_l, .{ .rt = .bfloat16 }, .{ .rows = 2, .n = HID, .k = S });
    try expectWrapper(WideWrite, &write_l, .{ .rt = .float32 }, .{ .rows = 2, .n = HID, .k = S });
    try expectWrapper(Relu2, &relu2_l, .{}, .{ .rows = 3, .n = FF, .k = 1 });
    try expectWrapper(LmHead(false), &lm_l, .{}, .{ .rows = 5, .n = 1029, .k = HID });
    try expectWrapper(LmHead(true), &lm_wide_l, .{}, .{ .rows = 24, .n = 1029, .k = HID });
    try expectWrapper(Indexer, &idx_l, .{}, .{ .rows = 16, .n = 80, .k = D_IDX });
    try expectWrapper(Sparse, &sparse_l, .{}, .{ .rows = HQ, .n = 16, .k = 64 });
}

test "nemochonk gdp decode: one threadgroup per head and slot with private cache buffers" {
    var set = kc.Set.init(std.testing.allocator);
    defer set.deinit();
    try register(&set);
    inline for (.{ 1, 2, 4 }) |slots| {
        const name = std.fmt.comptimePrint("nemochonk gdp_decode ({d} slots)", .{slots});
        for (set.kernels.items) |k| {
            if (!std.mem.eql(u8, k.spec.name, name)) continue;
            const l = k.vt.launch.?(k.ctx);
            try std.testing.expectEqual(5 + 2 * slots, l.inputs.len);
            try std.testing.expectEqual(1 + 2 * slots, l.outputs.len);
            try std.testing.expect(k.vt.replaced != null);
            for (k.spec.served) |s| {
                const g = k.vt.geometry.?(k.ctx, s).?;
                try std.testing.expectEqual([3]c_int{ 32, 8, 1 }, g.tg);
                try std.testing.expectEqual([3]c_int{ 32, 8, ci(s.rows * slots) }, g.grid);
            }
            break;
        } else return error.MissingGdpDecodeLaunch;
    }
}

test "nemochonk gdp decode: float64 reference agrees with the separate stages on CPU" {
    mlx.dropLatchedErrorUnless(false); // The rig checks the process-wide latch after evaluating the CPU chain.
    const a = std.testing.allocator;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const s = spec.Spec{ .name = "nemochonk gdp_decode", .accum = .f32, .depth = host.depthOne, .out = .f32, .outs = &DecodeRow.outs, .served = &.{} };
    for ([_]usize{ 1, 2, 4 }, &decode_ls) |slots, *l| for ([_]Fill{ .random, .stress, .nonfinite }) |fill| {
        var c = kit.Case(DecodeRow).init(a, l, .{ .slots = slots });
        defer c.deinit();
        c.rig.s = cpu;
        const shape = Shape{ .rows = 5, .n = slots, .k = DK };
        try std.testing.expect(try c.prepare(shape, fill, 12));
        const n = c.count();
        const buf = try a.alloc(f64, 2 * n);
        defer a.free(buf);
        try c.reference(buf[0..n], buf[n..]);
        const got = try c.replaced();
        var other: usize = 0;
        for (buf[0..n], buf[n..], 0..) |want, mag, i| {
            const o = spec.readOut(s, shape, got, i);
            try std.testing.expectEqual(spec.classOf(want), spec.classOf(o.v));
            if (spec.classOf(want) != .finite) {
                other += 1;
                continue;
            }
            const bound = spec.bound(s, o.elem, shape, want, mag);
            try std.testing.expectApproxEqAbs(want, o.v, bound);
        }
        try std.testing.expect((other > 0) == (fill == .nonfinite) and other < n);
    };
}

test "nemochonk GDP contract models the dual-die interleaved prefill grid" {
    const device = @import("../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .gen = 17, .dies = 2 };
    const grid = Recur.geometry(.{ .route = .blk }, .{ .rows = H, .n = 2048, .k = DK }).?;
    try std.testing.expectEqual([3]c_int{ 128, 4, 24 }, grid.grid);
}

test "nemochonk MXFP4 verify gather matches MLX for repeated and distinct expert ids" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var c = kit.Case(MxUp).init(a, &mx_up_l, .{});
    defer c.deinit();
    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |rows| {
        try std.testing.expect(try c.prepare(.{ .rows = rows, .n = FF, .k = 768 }, .random, rows));
        var sc = Scope.init(a, c.rig.stream());
        defer sc.deinit();
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm(&ref, c.args[0], c.args[1], c.args[2], .{}, .{}, c.args[3], 4, 32, .mxfp4, false, sc.s);
        var o = Outs{};
        try MxUp.shipped(&c, &sc, &o);
        const want = try a.dupe(u8, try c.rig.bytesOf(&.{ref}));
        defer a.free(want);
        try std.testing.expectEqualSlices(u8, want, try c.rig.bytesOf(o.a[0..o.n]));
    }
}
