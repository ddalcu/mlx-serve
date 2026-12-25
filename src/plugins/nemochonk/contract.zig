//! NemoChonk's fused Metal kernels under the kernel contract, at the Nano geometry (`fixtures/model-configs/
//! nemochonk.json`): the GDP conv + norms and the four Householder recurrences, the DSA indexer and sparse MQA, the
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
const compact = @import("compact.zig");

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
    a: [4]mlx.mlx_array = undefined,
    n: usize = 0,
    fn add(o: *Outs, x: mlx.mlx_array) void {
        o.a[o.n] = x;
        o.n += 1;
    }
};

// ── GDP: the Householder recurrence (decay, Khh delta-rule steps, one read-out a token) ──

const Route = enum { hh, hh_seq, dec, dec_seq, blk };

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
        if (p.route == .hh_seq or p.route == .dec_seq) g.out(&.{ ci(t), ci(h), DV, DK }, .float32);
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
        return s.n * s.rows * DV + (if (p.route == .hh_seq or p.route == .dec_seq) s.n * plane else 0) + plane;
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
        const seq = c.p.route == .hh_seq or c.p.route == .dec_seq;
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
            .dec_seq => try kernels.gdpHouseholderPrenormSeq(sc, x[0], k, v, x[3], x[4], x[5]),
        };
        o.add(r.y);
        if (c.p.route == .hh_seq or c.p.route == .dec_seq) o.add(r.state_seq);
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
            var v: f64 = 0;
            var m: f64 = 0;
            for (0..W) |r| {
                const p = row(c, tt + r, ch) * c.in(2)[ch * W + r];
                v += p;
                m += @abs(p);
            }
            acts[tt * cd + ch] = host.round(.float32, host.silu(.{ .v = v, .e = spec.gamma(W, U) * m }));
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

// ── MXFP4 experts ──

const moe_contract = @import("../../sdk/blocks/moe/contract.zig");
const expert_widths = [_]usize{ 768, 1536, 4096, 7168 };

/// Rows count tokens for picks and sorted picks for runs. Mapped inputs are shared across picks (w1).
const Expert = struct {
    const E = 10;
    const P = 10;
    pub const Mode = enum { plain, act, down_sum };
    pub const Params = struct {
        runs: bool,
        mapped: bool = true,
        mode: Mode = .plain,
        pattern: enum { random, cancel, edge } = .random,
    };

    fn maxRuns(rows: usize) usize {
        return moe_contract.naxMaxTiles(rows, E, kernels.EXPERT_RUN_ROWS);
    }

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 8 != 0 or s.k == 0 or s.k % 256 != 0) return null;
        if (p.mode == .down_sum) {
            if (p.runs) return null;
            var g = metal.Geometry{ .grid = .{ 32 * P, ci(s.n / 4), ci(s.rows) }, .tg = .{ 32 * P, 1, 1 } };
            g.out(&.{ ci(s.rows), ci(s.n) }, .float32);
            g.int("N", s.n);
            g.int("K", s.k);
            g.int("PICKS", P);
            return g;
        }
        const slots = if (p.runs) @min(maxRuns(s.rows), s.rows) else s.rows * P;
        const grid = kernels.mxExpertGrid(p.runs, ci(s.n), ci(slots));
        var g = metal.Geometry{ .grid = grid.grid, .tg = grid.tg };
        g.out(&.{ ci(s.rows), if (p.runs) 1 else P, 1, ci(s.n) }, act);
        g.int("N", s.n);
        g.int("K", s.k);
        if (p.runs) g.flag("MAPPED", p.mapped) else g.int("PICKS", if (p.mapped) @as(usize, P) else 1);
        return g;
    }

    fn sortedExpert(slot: usize) usize {
        for (1..E) |n| if (slot < n * (n + 1) / 2) return n - 1;
        return E - 1;
    }

    fn sortedIds(c: anytype) ![]f64 {
        const ids = try c.arena.allocator().alloc(f64, c.shape.rows);
        for (ids, 0..) |*id, i| id.* = @floatFromInt(sortedExpert(i));
        return ids;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const s = c.shape;
        const tokens = if (c.p.mapped) @min(8, s.rows) else s.rows;
        const x = if (c.p.runs)
            try c.add(act, &.{ tokens, 1, s.k })
        else
            try c.add(act, &.{ s.rows, if (c.p.mode == .down_sum or !c.p.mapped) @as(usize, P) else 1, 1, s.k });
        const w = try c.add(.uint32, &.{ E, s.n, s.k / 8 });
        const scales = try c.add(.uint8, &.{ E, s.n, s.k / 32 });
        if (c.p.runs) {
            for (try c.add(.uint32, &.{s.rows}), 0..) |*v, i| v.* = @floatFromInt(i * 5 % tokens);
            const tiles = try c.arena.allocator().alloc(u32, 4 * maxRuns(s.rows));
            const n = moe_contract.hostTiles(try sortedIds(c), E, kernels.EXPERT_RUN_ROWS, maxRuns(s.rows), tiles);
            for (try c.add(.uint32, &.{tiles.len}), tiles) |*v, t| v.* = @floatFromInt(t);
            (try c.add(.uint32, &.{1}))[0] = @floatFromInt(n);
        } else {
            for (try c.add(.uint32, &.{ s.rows, P }), 0..) |*v, i| v.* = @floatFromInt((i * 3 + i / P) % E);
        }
        if (c.p.mode == .act) {
            const p = try c.add(.float32, &.{2});
            p[0] = CLAMP;
            p[1] = 1 / CLAMP;
        } else if (c.p.mode == .down_sum) {
            const wts = try c.add(.float32, &.{ s.rows, P, 1 });
            if (f == .stress) @memset(wts, 1) else kit.uniform(rng, wts, 0.05, 0.25);
        }
        kit.uniform(rng, x, -1, 1);
        for (w) |*v| v.* = @floatFromInt(rng.int(u32));
        for (scales) |*v| v.* = @floatFromInt(119 + @as(u8, rng.int(u3)));
        const rows = x.len / s.k;
        if (f == .nonfinite) kit.plantRows(x, rows, s.k);
        if (f == .stress) {
            @memset(scales, 127);
            @memset(w, 0x77777777);
            if (c.p.mode == .act) {
                fillActStressRow(x[0..s.k]);
                for (1..rows) |r| stressRow(rng, x[r * s.k ..][0..s.k]);
            } else for (0..rows) |r| {
                const v = x[r * s.k ..][0..s.k];
                for (v[0 .. s.k / 2], v[s.k / 2 ..]) |*p, *q| {
                    p.* = @floatFromInt(rng.intRangeAtMost(u8, 1, 128));
                    q.* = -p.*;
                }
                v[0] += 1;
                rng.shuffle(f64, v[s.k / 2 ..]);
            }
        }
        switch (c.p.pattern) {
            .random => {},
            .cancel => {
                // Rotate the groups one place and negate x in the second half. Only rounding survives.
                for (scales) |*v| v.* = @floatFromInt(rng.intRangeAtMost(u8, 100, 144));
                const half = s.k / 64;
                for (0..half) |g| {
                    const from = (g + 1) % half;
                    for (0..E * s.n) |r| {
                        const at = r * 2 * half;
                        scales[at + half + g] = scales[at + from];
                        @memcpy(w[4 * (at + half + g) ..][0..4], w[4 * (at + from) ..][0..4]);
                    }
                    for (0..rows) |r| for (x[r * s.k + 32 * (half + g) ..][0..32], x[r * s.k + 32 * from ..][0..32]) |*q, v| {
                        q.* = -v;
                    };
                }
            },
            .edge => {
                for (0..E * s.n) |r| {
                    @memset(w[r * (s.k / 8) ..][0 .. s.k / 8], @floatFromInt((r % 16) * 0x11111111));
                    if (r % s.n >= 16) scales[r * (s.k / 32) + r % (s.k / 32)] = if (r % s.n < 32) 0 else 255;
                }
            },
        }
    }

    fn depth(s: Shape) usize {
        const words: usize = if (s.k % 512 == 0) 2 else 1;
        return 3 + 2 * words + s.k / (256 * words) + 5;
    }

    pub fn count(p: Params, s: Shape) usize {
        if (p.mode == .down_sum) return s.rows * s.n;
        return s.rows * s.n * (if (p.runs) @as(usize, 1) else P);
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const k = c.shape.k;
        const terms = try c.scratch().alloc(f64, k);
        defer c.scratch().free(terms);
        if (c.p.mode == .down_sum) {
            var picks_v: [P]f64 = undefined;
            for (out, mag, 0..) |*y, *m, i| {
                const r = i / c.shape.n;
                const col = i % c.shape.n;
                var pm: f64 = 0;
                for (0..P) |p| {
                    const slot = r * P + p;
                    const expert: usize = @intFromFloat(c.in(3)[slot]);
                    const row = expert * c.shape.n + col;
                    var tm: f64 = 0;
                    for (terms, c.in(0)[slot * k ..][0..k], 0..) |*t, x, j| {
                        const word: u32 = @intFromFloat(c.in(1)[row * (k / 8) + j / 8]);
                        const code: u4 = @truncate(word >> @intCast(j % 8 * 4));
                        t.* = x * host.e2m1(code) * host.e8m0(@intFromFloat(c.in(2)[row * (k / 32) + j / 32]));
                        tm += @abs(t.*);
                    }
                    const wt = c.in(4)[slot];
                    picks_v[p] = spec.roundTo(.bf16, sum.of(terms)) * wt;
                    pm += tm * @abs(wt);
                }
                y.* = sum.of(&picks_v);
                m.* = pm;
            }
            return;
        }
        for (out, mag, 0..) |*y, *m, i| {
            const slot = i / c.shape.n;
            const input = if (!c.p.mapped) slot else if (c.p.runs) @as(usize, @intFromFloat(c.in(3)[slot])) else slot / P;
            const expert: usize = if (c.p.runs) sortedExpert(slot) else @intFromFloat(c.in(3)[slot]);
            const row = expert * c.shape.n + i % c.shape.n;
            for (terms, c.in(0)[input * k ..][0..k], 0..) |*p, x, j| {
                const word: u32 = @intFromFloat(c.in(1)[row * (k / 8) + j / 8]);
                const code: u4 = @truncate(word >> @intCast(j % 8 * 4));
                p.* = x * host.e2m1(code) * host.e8m0(@intFromFloat(c.in(2)[row * (k / 32) + j / 32]));
                m.* += @abs(p.*);
            }
            const raw = sum.of(terms);
            if (c.p.mode == .act) {
                const v = spec.roundTo(.bf16, raw);
                const clamped = spec.roundTo(.bf16, CLAMP * std.math.tanh(v / CLAMP));
                const r = if (std.math.isNan(v)) v else @max(clamped, 0);
                y.* = r * r;
            } else {
                y.* = raw;
            }
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const bank: @import("weights.zig").ExpertBank = .{ .w = c.args[1], .s = c.args[2], .mode = .mxfp4, .bits = 4, .group_size = 32 };
        const y = if (c.p.runs)
            try kernels.mxExpertRuns(sc, c.args[0], &bank, c.args[3], c.p.mapped, .{ .tiles = c.args[4], .count = c.args[5], .max_tiles = ci(maxRuns(c.shape.rows)) })
        else switch (c.p.mode) {
            .plain => try kernels.mxExpertPicks(sc, c.args[0], &bank, c.args[3]),
            .act => try kernels.mxExpertPicksAct(sc, c.args[0], &bank, c.args[3], CLAMP),
            .down_sum => try kernels.mxExpertPicksDownSum(sc, c.args[0], &bank, c.args[3], c.args[4]),
        };
        o.add(y orelse return error.KernelDeclined);
    }

    pub fn replaced(c: *kit.Case(Expert)) ![]const u8 {
        var sc = Scope.init(c.scratch(), c.rig.stream());
        defer sc.deinit();
        const bank: @import("weights.zig").ExpertBank = .{ .w = c.args[1], .s = c.args[2], .mode = .mxfp4, .bits = 4, .group_size = 32 };
        const y = switch (c.p.mode) {
            .plain => return error.NotAReplacement,
            .act => try kernels.clampedRelu2(&sc, (try kernels.mxExpertPicks(&sc, c.args[0], &bank, c.args[3])) orelse return error.KernelDeclined, CLAMP, act),
            .down_sum => blk: {
                const d = (try kernels.mxExpertPicks(&sc, c.args[0], &bank, c.args[3])) orelse return error.KernelDeclined;
                const y32 = try sc.reshape(try sc.astype(d, .float32), &.{ ci(c.shape.rows), P, ci(c.shape.n) });
                break :blk try sc.sumAxis(try sc.mul(y32, c.args[4]), 1);
            },
        };
        return c.rig.bytesOf(&.{y});
    }
};

fn expertSpec(comptime runs: bool) spec.Spec {
    const served = comptime blk: {
        var shapes: [expert_widths.len]Shape = undefined;
        for (&shapes, expert_widths, 0..) |*s, k, i| s.* = .{ .rows = if (runs) 24 else 4, .n = if (i == 0) 16 else 32, .k = k };
        break :blk shapes;
    };
    return .{
        .name = if (runs) "nemochonk MXFP4 expert runs" else "nemochonk MXFP4 expert picks",
        .accum = .f32,
        .depth = Expert.depth,
        .out = .bf16,
        .tiles = .{ if (runs) .{ .size = kernels.EXPERT_RUN_ROWS } else .{}, .{ .size = 32, .step = 8, .min = 8 }, .{ .size = 256, .step = 256, .min = 256 } },
        .served = &served,
    };
}

fn expertDepthSum(s: Shape) usize {
    return Expert.depth(s) + Expert.P;
}

fn expertFusedSpec(comptime mode: Expert.Mode) spec.Spec {
    const served = comptime blk: {
        var shapes: [expert_widths.len]Shape = undefined;
        for (&shapes, expert_widths, 0..) |*s, k, i| s.* = .{ .rows = 4, .n = if (i == 0) 16 else 32, .k = k };
        break :blk shapes;
    };
    return .{
        .name = if (mode == .act)
            "nemochonk MXFP4 expert picks act"
        else
            "nemochonk MXFP4 expert picks down sum",
        .accum = .f32,
        .depth = if (mode == .down_sum) expertDepthSum else Expert.depth,
        .ops = if (mode == .act) 21 else 1,
        .mids = if (mode == .act) 2 else 0,
        .out = if (mode == .down_sum) .f32 else .bf16,
        .replaces = if (mode == .act)
            "nemochonk_mx_expert_picks + clamped_relu2"
        else
            "nemochonk_mx_expert_picks + col_reduce_small",
        .tiles = .{ .{}, .{ .size = if (mode == .down_sum) 4 else 32, .step = 8, .min = 8 }, .{ .size = 256, .step = 256, .min = 256 } },
        .served = &served,
    };
}

// ── LM head: f32 logits of bf16 rows ──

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

// ── compact experts: the decode kernels over a layer's live channels (`compact.zig`) ──

/// Three experts, every token picks all three: one with every channel live, one with every third, one with a single
/// live channel. A compact expert holds its live channels padded to a multiple of 8.
const CE = 3;
const CTOPK = 3;

fn liveCount(e: usize, n: usize) usize {
    return switch (e) {
        0 => n,
        1 => (n + 2) / 3,
        else => 1,
    };
}

fn isLive(e: usize, n: usize, c: usize) bool {
    return switch (e) {
        0 => true,
        1 => c % 3 == 0,
        else => c == n / 2 + 1,
    };
}

fn padded(e: usize, n: usize) usize {
    return (liveCount(e, n) + 7) / 8 * 8;
}

/// The layer's compact W1 rows; rows past an expert's width come out zero. Shape: rows the tokens, n the dense
/// channels per expert (the widest compact one), k the latent.
const CompactUp = struct {
    pub const Params = struct { act_fused: bool = false };

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 8 != 0 or s.k == 0 or s.k % 512 != 0) return null;
        var g = metal.Geometry{ .grid = .{ 64, ci(s.n / 8), ci(s.rows * CTOPK) }, .tg = .{ 64, 1, 1 } };
        g.out(&.{ ci(s.rows * CTOPK), ci(s.n) }, act);
        g.int("K", s.k);
        g.int("CAP", s.n);
        g.int("TOPK", CTOPK);
        return g;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const s = c.shape;
        var off_v: [CE + 1]usize = @splat(0);
        for (0..CE) |e| off_v[e + 1] = off_v[e] + padded(e, s.n);
        const x = try c.add(act, &.{ s.rows, s.k });
        const w = try c.add(.uint32, &.{ off_v[CE], s.k / 8 });
        const scales = try c.add(.uint8, &.{ off_v[CE], s.k / 32 });
        const off = try c.add(.int32, &.{CE + 1});
        const ids = try c.add(.uint32, &.{ s.rows, CTOPK });
        if (c.p.act_fused) {
            const p = try c.add(.float32, &.{2});
            p[0] = CLAMP;
            p[1] = 1 / CLAMP;
        }
        kit.uniform(rng, x, -2, 2);
        for (w) |*v| v.* = @floatFromInt(rng.int(u32));
        for (scales) |*v| v.* = @floatFromInt(119 + @as(u8, rng.int(u3)));
        for (off, off_v) |*o, v| o.* = @floatFromInt(v);
        for (ids, 0..) |*v, i| v.* = @floatFromInt((i / CTOPK + i % CTOPK) % CE);
        if (f == .nonfinite) kit.plantRows(x, s.rows, s.k);
        if (f == .stress) {
            @memset(scales, 127);
            @memset(w, 0x77777777);
            if (c.p.act_fused) {
                fillActStressRow(x[0..s.k]);
                for (1..s.rows) |r| stressRow(rng, x[r * s.k ..][0..s.k]);
            } else for (0..s.rows) |r| stressRow(rng, x[r * s.k ..][0..s.k]);
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * CTOPK * s.n;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const s = c.shape;
        const t = try c.scratch().alloc(f64, s.k);
        defer c.scratch().free(t);
        for (0..s.rows * CTOPK) |p| {
            const e: usize = @intFromFloat(c.in(4)[p]);
            const base: usize = @intFromFloat(c.in(3)[e]);
            for (0..s.n) |j| {
                const i = p * s.n + j;
                if (j >= padded(e, s.n)) {
                    out[i] = 0;
                    continue;
                }
                const row = base + j;
                for (t, 0..) |*q, k| {
                    const word: u32 = @intFromFloat(c.in(1)[row * (s.k / 8) + k / 8]);
                    const code: u4 = @truncate(word >> @intCast(k % 8 * 4));
                    q.* = c.in(0)[p / CTOPK * s.k + k] * host.e2m1(code) * host.e8m0(@intFromFloat(c.in(2)[row * (s.k / 32) + k / 32]));
                    mag[i] += @abs(q.*);
                }
                const raw = sum.of(t);
                if (c.p.act_fused) {
                    const v = spec.roundTo(.bf16, raw);
                    const clamped = spec.roundTo(.bf16, CLAMP * std.math.tanh(v / CLAMP));
                    const r = if (std.math.isNan(v)) v else @max(clamped, 0);
                    out[i] = r * r;
                } else {
                    out[i] = raw;
                }
            }
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const bank: compact.Bank = .{ .latent = ci(c.shape.k), .cap = ci(c.shape.n), .w1 = c.args[1], .s1 = c.args[2], .off = c.args[3] };
        o.add(if (c.p.act_fused)
            try compact.upAct(sc, &bank, c.args[0], c.args[4], CLAMP)
        else
            try compact.up(sc, &bank, c.args[0], c.args[4]));
    }

    pub fn replaced(c: *kit.Case(CompactUp)) ![]const u8 {
        if (!c.p.act_fused) return error.NotAReplacement;
        var sc = Scope.init(c.scratch(), c.rig.stream());
        defer sc.deinit();
        const bank: compact.Bank = .{ .latent = ci(c.shape.k), .cap = ci(c.shape.n), .w1 = c.args[1], .s1 = c.args[2], .off = c.args[3] };
        return c.rig.bytesOf(&.{try kernels.clampedRelu2(&sc, try compact.up(&sc, &bank, c.args[0], c.args[4]), CLAMP, act)});
    }
};

/// The compact W2 columns against the compact activations. Shape: rows the tokens, n the output rows (the latent),
/// k the dense channels per expert.
const CompactDown = struct {
    pub const Params = struct { sum_fused: bool = false };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 8 != 0 or s.k == 0 or s.k % 512 != 0) return null;
        if (p.sum_fused) {
            var g = metal.Geometry{ .grid = .{ 32 * CTOPK, ci(s.n / 4), ci(s.rows) }, .tg = .{ 32 * CTOPK, 1, 1 } };
            g.out(&.{ ci(s.rows), ci(s.n) }, .float32);
            g.int("N", s.n);
            g.int("K", s.k);
            g.int("CAP", s.k);
            g.int("PICKS", CTOPK);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 64, ci(s.n / 8), ci(s.rows * CTOPK) }, .tg = .{ 64, 1, 1 } };
        g.out(&.{ ci(s.rows), CTOPK, 1, ci(s.n) }, act);
        g.int("N", s.n);
        g.int("K", s.k);
        g.int("CAP", s.k);
        return g;
    }

    pub fn fill(c: anytype, f: Fill, rng: std.Random) !void {
        const s = c.shape;
        const spans = s.k / 16;
        var off_v: [CE + 1]usize = @splat(0);
        for (0..CE) |e| off_v[e + 1] = off_v[e] + padded(e, s.k);
        const hc = try c.add(act, &.{ s.rows * CTOPK, s.k });
        // Two zero words trail the blocks: the kernel's three-word windows run past the last row.
        const w = try c.add(.uint32, &.{off_v[CE] * (s.n / 8) + 2});
        const scales = try c.add(.uint8, &.{ CE, s.n, s.k / 32 });
        const seg = try c.add(.uint32, &.{ CE, spans });
        const off = try c.add(.int32, &.{CE + 1});
        const ids = try c.add(.uint32, &.{ s.rows, CTOPK });
        if (c.p.sum_fused) {
            const wts = try c.add(.float32, &.{ s.rows, CTOPK, 1 });
            if (f == .stress) @memset(wts, 1) else kit.uniform(rng, wts, 0.05, 0.25);
        }
        kit.uniform(rng, hc, -2, 2);
        for (w) |*v| v.* = @floatFromInt(rng.int(u32));
        @memset(w[w.len - 2 ..], 0);
        for (scales) |*v| v.* = @floatFromInt(119 + @as(u8, rng.int(u3)));
        for (off, off_v) |*o, v| o.* = @floatFromInt(v);
        for (ids, 0..) |*v, i| v.* = @floatFromInt((i / CTOPK + i % CTOPK) % CE);
        for (0..CE) |e| {
            var rank: u32 = 0;
            for (0..spans) |sp| {
                var mask: u32 = 0;
                for (0..16) |j| if (isLive(e, s.k, sp * 16 + j)) {
                    mask |= @as(u32, 1) << @intCast(j);
                };
                seg[e * spans + sp] = @floatFromInt(mask << 16 | rank);
                rank += @popCount(mask);
            }
        }
        if (f == .nonfinite) kit.plantRows(hc, s.rows * CTOPK, s.k);
        if (f == .stress) {
            @memset(scales, 127);
            @memset(w, 0x77777777);
            for (0..s.rows * CTOPK) |p| {
                const e: usize = @intFromFloat(ids[p]);
                stressRow(rng, hc[p * s.k ..][0..liveCount(e, s.k)]);
            }
        }
    }

    pub fn count(p: Params, s: Shape) usize {
        if (p.sum_fused) return s.rows * s.n;
        return s.rows * CTOPK * s.n;
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const s = c.shape;
        const spans = s.k / 16;
        const t = try c.scratch().alloc(f64, s.k);
        defer c.scratch().free(t);
        if (c.p.sum_fused) {
            var picks_v: [CTOPK]f64 = undefined;
            for (0..s.rows) |row| for (0..s.n) |r| {
                var pm: f64 = 0;
                for (0..CTOPK) |pick| {
                    const p = row * CTOPK + pick;
                    const e: usize = @intFromFloat(c.in(5)[p]);
                    const base: usize = @intFromFloat(c.in(4)[e]);
                    const words = (@as(usize, @intFromFloat(c.in(4)[e + 1])) - base) / 8;
                    var n_t: usize = 0;
                    var tm: f64 = 0;
                    for (0..spans) |sp| {
                        const span: u32 = @intFromFloat(c.in(3)[e * spans + sp]);
                        var rank: usize = span & 0xffff;
                        for (0..16) |j| if ((span >> 16) >> @intCast(j) & 1 == 1) {
                            const word: u32 = @intFromFloat(c.in(1)[base * (s.n / 8) + r * words + rank / 8]);
                            const code: u4 = @truncate(word >> @intCast(rank % 8 * 4));
                            const scale = c.in(2)[(e * s.n + r) * (s.k / 32) + (sp * 16 + j) / 32];
                            const term = c.in(0)[p * s.k + rank] * host.e2m1(code) * host.e8m0(@intFromFloat(scale));
                            t[n_t] = term;
                            tm += @abs(term);
                            n_t += 1;
                            rank += 1;
                        };
                    }
                    const wt = c.in(6)[p];
                    picks_v[pick] = spec.roundTo(.bf16, sum.of(t[0..n_t])) * wt;
                    pm += tm * @abs(wt);
                }
                const i = row * s.n + r;
                out[i] = sum.of(&picks_v);
                mag[i] = pm;
            };
            return;
        }
        for (0..s.rows * CTOPK) |p| {
            const e: usize = @intFromFloat(c.in(5)[p]);
            const base: usize = @intFromFloat(c.in(4)[e]);
            const words = (@as(usize, @intFromFloat(c.in(4)[e + 1])) - base) / 8;
            for (0..s.n) |r| {
                var n_t: usize = 0;
                for (0..spans) |sp| {
                    const span: u32 = @intFromFloat(c.in(3)[e * spans + sp]);
                    var rank: usize = span & 0xffff;
                    for (0..16) |j| if ((span >> 16) >> @intCast(j) & 1 == 1) {
                        const word: u32 = @intFromFloat(c.in(1)[base * (s.n / 8) + r * words + rank / 8]);
                        const code: u4 = @truncate(word >> @intCast(rank % 8 * 4));
                        const scale = c.in(2)[(e * s.n + r) * (s.k / 32) + (sp * 16 + j) / 32];
                        t[n_t] = c.in(0)[p * s.k + rank] * host.e2m1(code) * host.e8m0(@intFromFloat(scale));
                        n_t += 1;
                        rank += 1;
                    };
                }
                const i = p * s.n + r;
                out[i] = sum.of(t[0..n_t]);
                for (t[0..n_t]) |v| mag[i] += @abs(v);
            }
        }
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const bank: compact.Bank = .{ .latent = ci(c.shape.n), .inter = ci(c.shape.k), .cap = ci(c.shape.k), .w2 = c.args[1], .s2 = c.args[2], .seg = c.args[3], .off = c.args[4] };
        o.add(if (c.p.sum_fused)
            try compact.downSum(sc, &bank, c.args[0], c.args[5], c.args[6])
        else
            try compact.down(sc, &bank, c.args[0], c.args[5]));
    }

    pub fn replaced(c: *kit.Case(CompactDown)) ![]const u8 {
        if (!c.p.sum_fused) return error.NotAReplacement;
        var sc = Scope.init(c.scratch(), c.rig.stream());
        defer sc.deinit();
        const bank: compact.Bank = .{ .latent = ci(c.shape.n), .inter = ci(c.shape.k), .cap = ci(c.shape.k), .w2 = c.args[1], .s2 = c.args[2], .seg = c.args[3], .off = c.args[4] };
        const d = try compact.down(&sc, &bank, c.args[0], c.args[5]);
        const y32 = try sc.reshape(try sc.astype(d, .float32), &.{ ci(c.shape.rows), CTOPK, ci(c.shape.n) });
        return c.rig.bytesOf(&.{try sc.sumAxis(try sc.mul(y32, c.args[6]), 1)});
    }
};

// ── compact experts: the relayout kernels (`compact.pack`, `compact.expand`) ──
//
// They move nibbles, words and bytes and sum nothing: each reference is the output's bytes, built on the host from the
// layout's definition, and every gate asks for them exactly. Shape: rows the experts, n the dense channels per expert,
// k the latent (W2's rows, W1's input). Expert e's live channels follow `isLive`'s pattern e % CE.

const relayout_rule = "integer words and bytes, no arithmetic: every output equals the host relayout's bits";

fn relLive(e: usize, n: usize, c: usize) bool {
    return isLive(e % CE, n, c);
}

/// The widest expert, padded: the pack's `cap`.
fn relCap(s: Shape) usize {
    var m: usize = 0;
    for (0..s.rows) |e| m = @max(m, padded(e % CE, s.n));
    return m;
}

/// Compact rows over every expert (`off[E]`).
fn relRows(s: Shape) usize {
    var t: usize = 0;
    for (0..s.rows) |e| t += padded(e % CE, s.n);
    return t;
}

fn nib(word: u32, j: usize) u32 {
    return word >> @intCast(4 * j) & 0xf;
}

fn word32(v: f64) u32 {
    return @intFromFloat(v);
}

fn put32(out: []u8, i: usize, v: u32) void {
    std.mem.writeInt(u32, out[4 * i ..][0..4], v, .little);
}

/// W2 `[E, L, I / 8]`: a dead channel holds ±0 in every row, a live one random nibbles, and every seventh live one a
/// magnitude in one row only, ±0 in the rest.
fn fillW2(rng: std.Random, w: []f64, s: Shape) void {
    for (0..s.rows) |e| for (0..s.k) |r| for (0..s.n / 8) |wi| {
        var word: u32 = 0;
        for (0..8) |j| {
            const ch = wi * 8 + j;
            const sign: u32 = if (rng.boolean()) 8 else 0;
            const v: u32 = if (!relLive(e, s.n, ch))
                sign
            else if (ch % 7 == 3)
                (if (r == ch % s.k) 1 + rng.uintLessThan(u32, 7) else sign)
            else
                rng.int(u4);
            word |= v << @intCast(4 * j);
        }
        w[(e * s.k + r) * (s.n / 8) + wi] = @floatFromInt(word);
    };
}

/// `off` `[E + 1]` and `seg` `[E, I / 16]` for the pattern: per span of 16 channels, its live mask << 16 | the rank of
/// its first live channel (`compact.Bank`).
fn fillLayout(s: Shape, off: []f64, seg: ?[]f64) void {
    var at: usize = 0;
    for (0..s.rows) |e| {
        off[e] = @floatFromInt(at);
        at += padded(e % CE, s.n);
        const g = seg orelse continue;
        var rank: u32 = 0;
        for (0..s.n / 16) |sp| {
            var mask: u32 = 0;
            for (0..16) |j| if (relLive(e, s.n, sp * 16 + j)) {
                mask |= @as(u32, 1) << @intCast(j);
            };
            g[e * (s.n / 16) + sp] = @floatFromInt(mask << 16 | rank);
            rank += @popCount(mask);
        }
    }
    off[s.rows] = @floatFromInt(at);
}

/// Channel `ch` of expert `e` is live in `seg`.
fn segLive(seg: []const f64, s: Shape, e: usize, ch: usize) bool {
    return word32(seg[e * (s.n / 16) + ch / 16]) >> @intCast(16 + ch % 16) & 1 == 1;
}

/// The host's bytes (`D.want`) as the gates read the outputs: `words` u32s, then one byte each (as i8, the byte
/// element the gates know).
fn relCompute(comptime D: type, c: anytype, out: []f64, mag: []f64, words: usize) !void {
    const b = try c.scratch().alloc(u8, D.bytes(c.shape));
    defer c.scratch().free(b);
    try D.want(c, b);
    for (out, 0..) |*o, i| o.* = if (i < words)
        @floatFromInt(std.mem.readInt(u32, b[4 * i ..][0..4], .little))
    else
        @floatFromInt(@as(i8, @bitCast(b[3 * words + i])));
    @memset(mag, 0);
}

/// The run's bytes against the host's, exact at every gate.
fn relCheck(comptime D: type, c: anytype) !?[]const u8 {
    const got = c.rig.outputBytes();
    if (got.len != D.bytes(c.shape)) return std.fmt.bufPrint(&c.msg, "{d} output bytes where the layout has {d}", .{ got.len, D.bytes(c.shape) }) catch "size";
    const want = try c.scratch().alloc(u8, got.len);
    defer c.scratch().free(want);
    try D.want(c, want);
    const i = std.mem.indexOfDiff(u8, got, want) orelse return null;
    return std.fmt.bufPrint(&c.msg, "output byte {d} is {x:0>2} where the host relayout gives {x:0>2}", .{ i, got[i], want[i] }) catch "differs";
}

/// Per word of W2's 8 channels, the ones any row gives a nonzero magnitude.
const CompactMasks = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or s.k == 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(s.n / 8), ci(s.rows), 1 }, .tg = .{ 32, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n / 8) }, .uint32);
        g.int("L", s.k);
        g.int("I", s.n);
        return g;
    }

    pub fn fill(c: anytype, _: Fill, rng: std.Random) !void {
        fillW2(rng, try c.add(.uint32, &.{ c.shape.rows, c.shape.k, c.shape.n / 8 }), c.shape);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n / 8;
    }

    fn bytes(s: Shape) usize {
        return 4 * count(.{}, s);
    }

    fn want(c: anytype, out: []u8) !void {
        const s = c.shape;
        for (0..s.rows) |e| for (0..s.n / 8) |wi| {
            var m: u32 = 0;
            for (0..s.k) |r| {
                const w = word32(c.in(0)[(e * s.k + r) * (s.n / 8) + wi]);
                for (0..8) |j| if (nib(w, j) & 7 != 0) {
                    m |= @as(u32, 1) << @intCast(j);
                };
            }
            put32(out, e * (s.n / 8) + wi, m);
        };
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, _: Sum) !void {
        try relCompute(@This(), c, out, mag, out.len);
    }

    pub fn check(c: anytype, _: spec.Gate) !?[]const u8 {
        return relCheck(@This(), c);
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try compact.liveMasks(sc, c.args[0]));
    }
};

/// W2's live columns, gathered per row into each expert's compact block; two zero words trail the blocks.
const CompactPack2 = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or s.k == 0 or s.k % 8 != 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(relCap(s) / 8), ci(s.k), ci(s.rows) }, .tg = .{ 32, 8, 1 }, .poison = 0 };
        g.out(&.{ci(count(.{}, s))}, .uint32);
        g.int("L", s.k);
        g.int("I", s.n);
        return g;
    }

    /// The dense W2, each rank's channel (-1 a pad) and each expert's first rank.
    pub fn fill(c: anytype, _: Fill, rng: std.Random) !void {
        const s = c.shape;
        const w = try c.add(.uint32, &.{ s.rows, s.k, s.n / 8 });
        const src = try c.add(.int32, &.{relRows(s)});
        const off = try c.add(.int32, &.{s.rows + 1});
        fillW2(rng, w, s);
        fillLayout(s, off, null);
        @memset(src, -1);
        for (0..s.rows) |e| {
            var at: usize = @intFromFloat(off[e]);
            for (0..s.n) |ch| if (relLive(e, s.n, ch)) {
                src[at] = @floatFromInt(ch);
                at += 1;
            };
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return relRows(s) * (s.k / 8) + 2;
    }

    fn bytes(s: Shape) usize {
        return 4 * count(.{}, s);
    }

    fn want(c: anytype, out: []u8) !void {
        const s = c.shape;
        @memset(out, 0);
        for (0..s.rows) |e| {
            const base: usize = @intFromFloat(c.in(2)[e]);
            const words = (@as(usize, @intFromFloat(c.in(2)[e + 1])) - base) / 8;
            for (0..s.k) |r| for (0..words) |wi| {
                var w: u32 = 0;
                for (0..8) |j| {
                    const ch = c.in(1)[base + 8 * wi + j];
                    if (ch < 0) continue;
                    const chu: usize = @intFromFloat(ch);
                    w |= nib(word32(c.in(0)[(e * s.k + r) * (s.n / 8) + chu / 8]), chu % 8) << @intCast(4 * j);
                }
                put32(out, base * (s.k / 8) + r * words + wi, w);
            };
        }
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, _: Sum) !void {
        try relCompute(@This(), c, out, mag, out.len);
    }

    pub fn check(c: anytype, _: spec.Gate) !?[]const u8 {
        return relCheck(@This(), c);
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        o.add(try compact.packW2(sc, c.args[0], c.args[1], c.args[2], ci(relCap(c.shape))));
    }
};

/// The dense W1 rows and scales from the compact ones: a live channel's own row, a dead one its expert's first.
const CompactExpand1 = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or s.k == 0 or s.k % 32 != 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(s.k / 8), ci(s.n), ci(s.rows) }, .tg = .{ 32, 8, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n), ci(s.k / 8) }, .uint32);
        g.out(&.{ ci(s.rows), ci(s.n), ci(s.k / 32) }, .uint8);
        g.int("L", s.k);
        g.int("I", s.n);
        return g;
    }

    /// Random compact rows and scales (every byte, 255 too), the pattern's layout, every expert needed.
    pub fn fill(c: anytype, _: Fill, rng: std.Random) !void {
        const s = c.shape;
        const w1 = try c.add(.uint32, &.{ relRows(s), s.k / 8 });
        const s1 = try c.add(.uint8, &.{ relRows(s), s.k / 32 });
        const seg = try c.add(.uint32, &.{ s.rows, s.n / 16 });
        const off = try c.add(.int32, &.{s.rows + 1});
        const need = try c.add(.uint8, &.{s.rows});
        for (w1) |*v| v.* = @floatFromInt(rng.int(u32));
        for (s1) |*v| v.* = @floatFromInt(rng.int(u8));
        fillLayout(s, off, seg);
        @memset(need, 1);
    }

    fn words(s: Shape) usize {
        return s.rows * s.n * (s.k / 8);
    }

    fn scales(s: Shape) usize {
        return s.rows * s.n * (s.k / 32);
    }

    pub fn count(_: Params, s: Shape) usize {
        return words(s) + scales(s);
    }

    fn bytes(s: Shape) usize {
        return 4 * words(s) + scales(s);
    }

    fn want(c: anytype, out: []u8) !void {
        const s = c.shape;
        const out_s = out[4 * words(s) ..];
        for (0..s.rows) |e| {
            const base: usize = @intFromFloat(c.in(3)[e]);
            var rank: usize = 0;
            for (0..s.n) |ch| {
                const live = segLive(c.in(2), s, e, ch);
                const row = base + if (live) rank else 0;
                const dst = e * s.n + ch;
                for (0..s.k / 8) |wi| put32(out, dst * (s.k / 8) + wi, word32(c.in(0)[row * (s.k / 8) + wi]));
                for (0..s.k / 32) |b| out_s[dst * (s.k / 32) + b] = @intFromFloat(c.in(1)[row * (s.k / 32) + b]);
                if (live) rank += 1;
            }
        }
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, _: Sum) !void {
        try relCompute(@This(), c, out, mag, words(c.shape));
    }

    pub fn check(c: anytype, _: spec.Gate) !?[]const u8 {
        return relCheck(@This(), c);
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const s = c.shape;
        const bank: compact.Bank = .{ .n_exp = ci(s.rows), .latent = ci(s.k), .inter = ci(s.n), .w1 = c.args[0], .s1 = c.args[1], .seg = c.args[2], .off = c.args[3] };
        const d = try compact.expandW1(sc, &bank, c.args[4]);
        o.add(d[0]);
        o.add(d[1]);
    }
};

/// The dense W2 words from the compact blocks: a live channel's nibble by its rank, a dead one +0.
const CompactExpand2 = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or s.k == 0 or s.k % 8 != 0) return null;
        var g = metal.Geometry{ .grid = .{ ci(s.n / 8), ci(s.k), ci(s.rows) }, .tg = .{ 32, 8, 1 } };
        g.out(&.{ ci(s.rows), ci(s.k), ci(s.n / 8) }, .uint32);
        g.int("L", s.k);
        g.int("I", s.n);
        return g;
    }

    /// Random compact blocks with their two zero trailing words, the pattern's layout, every expert needed.
    pub fn fill(c: anytype, _: Fill, rng: std.Random) !void {
        const s = c.shape;
        const w2 = try c.add(.uint32, &.{relRows(s) * (s.k / 8) + 2});
        const seg = try c.add(.uint32, &.{ s.rows, s.n / 16 });
        const off = try c.add(.int32, &.{s.rows + 1});
        const need = try c.add(.uint8, &.{s.rows});
        for (w2[0 .. w2.len - 2]) |*v| v.* = @floatFromInt(rng.int(u32));
        fillLayout(s, off, seg);
        @memset(need, 1);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.k * (s.n / 8);
    }

    fn bytes(s: Shape) usize {
        return 4 * count(.{}, s);
    }

    fn want(c: anytype, out: []u8) !void {
        const s = c.shape;
        for (0..s.rows) |e| {
            const base: usize = @intFromFloat(c.in(2)[e]);
            const words = (@as(usize, @intFromFloat(c.in(2)[e + 1])) - base) / 8;
            for (0..s.k) |r| {
                var rank: usize = 0;
                for (0..s.n / 8) |wi| {
                    var w: u32 = 0;
                    for (0..8) |j| if (segLive(c.in(1), s, e, wi * 8 + j)) {
                        w |= nib(word32(c.in(0)[base * (s.k / 8) + r * words + rank / 8]), rank % 8) << @intCast(4 * j);
                        rank += 1;
                    };
                    put32(out, (e * s.k + r) * (s.n / 8) + wi, w);
                }
            }
        }
    }

    pub fn compute(c: anytype, out: []f64, mag: []f64, _: Sum) !void {
        try relCompute(@This(), c, out, mag, out.len);
    }

    pub fn check(c: anytype, _: spec.Gate) !?[]const u8 {
        return relCheck(@This(), c);
    }

    pub fn shipped(c: anytype, sc: *Scope, o: *Outs) !void {
        const s = c.shape;
        const bank: compact.Bank = .{ .n_exp = ci(s.rows), .latent = ci(s.k), .inter = ci(s.n), .w2 = c.args[0], .seg = c.args[1], .off = c.args[2] };
        o.add(try compact.expandW2(sc, &bank, c.args[3]));
    }
};

/// Integers that cancel in pairs, then a 1: with every weight 6.0 each partial sum is exact in f32 in any order, and
/// the row sums to 1.
fn stressRow(rng: std.Random, v: []f64) void {
    const half = v.len / 2;
    for (v[0..half], v[half .. 2 * half]) |*p, *q| {
        p.* = @floatFromInt(rng.intRangeAtMost(u8, 1, 128));
        q.* = -p.*;
    }
    rng.shuffle(f64, v[half .. 2 * half]);
    if (v.len % 2 == 1) v[v.len - 1] = 0;
    v[0] += 1;
}

// Exact zero in fp32; 16384*6 overflows fp16 to +Inf, and bf16 drops -16*6 terms next to 98304 in every sum order.
fn fillActStressRow(v: []f64) void {
    @memset(v, 0);
    const n: usize = @min(v.len - 1, 1024);
    v[0] = @floatFromInt(16 * n);
    @memset(v[1 .. 1 + n], -16);
}

/// A four-term dot, four of them, the scale, a stripe of 512 channels per iteration and a 32-lane reduction.
fn depthCompact(s: Shape) usize {
    return 4 + 4 + 1 + s.k / 512 + 5;
}

fn compactDepthSum(s: Shape) usize {
    return depthCompact(s) + CTOPK;
}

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
const dec_seq_l = launch("nemochonk_gdp_hh_prenorm_seq", &prenorm_ins, &.{ "y", "state_seq", "state_out" }, kernels.GDP_HH_PRENORM_SEQ_SOURCE, "", false, 0, 1024);
// k_s, q_s, v_s, g_s and b_s in f32 at TB 8, Khh 3, Dk 128, DB 32.
const blk_l = launch("nemochonk_gdp_hh_prefill_blk", &prenorm_ins, &.{ "y", "state_out" }, kernels.GDP_HH_PREFILL_BLOCKED_SOURCE, "", false, 4 * 8 * (KHH * (DK + 4) + (DK + 4) + KHH * (32 + 4) + 1 + KHH), 448);
const conv_l = launch("nemochonk_gdp_conv_silu_l2", &.{ "prev_conv", "qkv_src", "conv_w" }, &.{ "q_hat", "k_hat", "v_act", "new_conv" }, kernels.GDP_CONV_SILU_L2_SOURCE, "", false, 0, 1024);
const norm_l = launch("nemochonk_rms_norm_gated_post_strided", &.{ "o_f32", "gate_src", "weight", "gate_col_offset", "eps" }, &.{"out"}, kernels.RMS_NORM_GATED_POST_SOURCE, "", false, 0, 1024);
const read_l = launch("nemochonk_wide_read_rms", &.{ "r_streams", "w_r", "norm_w", "eps" }, &.{"out"}, kernels.WIDE_READ_RMS_SOURCE, "", true, 4 * 32, 1024);
const write_l = launch("nemochonk_wide_write", &.{ "r_streams", "u", "ret", "w_w" }, &.{"out"}, kernels.WIDE_WRITE_SOURCE, "", true, 0, 1024);
const relu2_l = launch("nemochonk_clamped_relu2", &.{ "z", "params", "N_elem" }, &.{"out"}, kernels.CLAMPED_RELU2_SOURCE, kernels.MOE_FUSION_HEADER, true, 0, 1024);
const picks_l = launch("nemochonk_mx_expert_picks", &kernels.MX_PICKS_INS, &.{"out"}, kernels.MX_PICKS_SOURCE, kernels.MX_EXPERT_HEADER, true, 0, 1024);
const picks_act_l = launch("nemochonk_mx_expert_picks_act", &kernels.MX_PICKS_ACT_INS, &.{"out"}, kernels.MX_PICKS_ACT_SOURCE, kernels.MX_EXPERT_HEADER, true, 0, 1024);
const picks_down_sum_l = launch("nemochonk_mx_expert_picks_down_sum", &kernels.MX_PICKS_DOWN_SUM_INS, &.{"out"}, kernels.MX_PICKS_DOWN_SUM_SOURCE, kernels.MX_EXPERT_HEADER, true, 4 * 16 * 4, 1024);
const runs_l = launch("nemochonk_mx_expert_runs", &kernels.MX_RUNS_INS, &.{"out"}, kernels.MX_RUNS_SOURCE, kernels.MX_EXPERT_HEADER, true, 0, 1024);
const compact_up_l = launch("nemochonk_compact_up", &.{ "x", "w", "s", "off", "ids" }, &.{"out"}, compact.UP_SOURCE, compact.HEADER, true, 0, 1024);
const compact_up_act_l = launch("nemochonk_compact_up_act", &.{ "x", "w", "s", "off", "ids", "params" }, &.{"out"}, compact.UP_ACT_SOURCE, compact.HEADER, true, 0, 1024);
const compact_down_l = launch("nemochonk_compact_down", &.{ "hc", "w", "s", "seg", "off", "ids" }, &.{"out"}, compact.DOWN_SOURCE, compact.HEADER, true, 0, 512);
const compact_down_sum_l = launch("nemochonk_compact_down_sum", &.{ "hc", "w", "s", "seg", "off", "ids", "wts" }, &.{"out"}, compact.DOWN_SUM_SOURCE, compact.HEADER, true, 4 * 16 * 4, 512);
const compact_masks_l = launch("nemochonk_compact_masks", &.{"w"}, &.{"out"}, compact.MASKS_SOURCE, compact.HEADER, true, 0, 1024);
const compact_pack2_l = launch("nemochonk_compact_pack2", &.{ "w", "src", "off" }, &.{"out"}, compact.PACK2_SOURCE, compact.HEADER, true, 0, 1024);
const compact_expand1_l = launch("nemochonk_compact_expand1", &.{ "w1", "s1", "seg", "off", "need" }, &.{ "out_w", "out_s" }, compact.EXPAND1_SOURCE, compact.HEADER, true, 0, 1024);
const compact_expand2_l = launch("nemochonk_compact_expand2", &.{ "w2", "seg", "off", "need" }, &.{"out"}, compact.EXPAND2_SOURCE, compact.HEADER, true, 0, 1024);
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
    const check = kc.limits.checkCudaAll;
    try check(set.a, .{ .name = "nemochonk_gdp_prework", .threads = 32 }, 0);
    try check(set.a, .{ .name = "nemochonk_gdp_gatenorm", .threads = 32 }, 0);
    // Four rows of Q, K, V, reads, decay and beta at the largest fused geometry.
    const shared = 4 * (128 + 64 + 1) * (8 + 1) * @sizeOf(f32);
    inline for (.{ "", "_seq" }) |suffix| {
        try check(set.a, .{ .name = "nemochonk_gdp_decode" ++ suffix, .threads = 256 }, shared);
        try check(set.a, .{ .name = "nemochonk_gdp_recur" ++ suffix, .threads = 128 }, 0);
    }

    const fusion = @import("fusion_cuda.zig");
    inline for (.{ fusion.activation_kernel, fusion.write_kernel }) |k| {
        try kc.limits.checkCudaAll(set.a, .{ .name = k.name, .threads = fusion.threads }, 0);
    }
    try kc.limits.checkCudaAll(set.a, .{ .name = fusion.read_kernel.name, .threads = fusion.rms_threads }, 4 * @sizeOf(f32));

    try kit.add(set, Expert, &picks_l, .{ .runs = false }, expertSpec(false));
    try kit.add(set, Expert, &picks_act_l, .{ .runs = false, .mode = .act }, expertFusedSpec(.act));
    try kit.add(set, Expert, &picks_down_sum_l, .{ .runs = false, .mode = .down_sum }, expertFusedSpec(.down_sum));
    try kit.add(set, Expert, &runs_l, .{ .runs = true }, expertSpec(true));
    try kit.add(set, CompactUp, &compact_up_l, .{}, .{
        .name = "nemochonk compact experts up",
        .accum = .f32,
        .depth = depthCompact,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 8, .step = 8, .min = 8 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 1536 }, .{ .rows = 8, .n = 40, .k = 1536 }, .{ .rows = 24, .n = 16, .k = 1536 } },
    });
    try kit.add(set, CompactUp, &compact_up_act_l, .{ .act_fused = true }, .{
        .name = "nemochonk compact experts up act",
        .accum = .f32,
        .depth = depthCompact,
        .ops = 21,
        .mids = 2,
        .out = .bf16,
        .replaces = "nemochonk_compact_up + clamped_relu2",
        .tiles = .{ .{}, .{ .size = 8, .step = 8, .min = 8 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 1536 }, .{ .rows = 8, .n = 40, .k = 1536 }, .{ .rows = 24, .n = 16, .k = 1536 } },
    });
    try kit.add(set, CompactDown, &compact_down_l, .{}, .{
        .name = "nemochonk compact experts down",
        .accum = .f32,
        .depth = depthCompact,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 8, .step = 8, .min = 8 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 1024 }, .{ .rows = 8, .n = 24, .k = 1536 }, .{ .rows = 24, .n = 16, .k = 512 } },
    });
    try kit.add(set, CompactDown, &compact_down_sum_l, .{ .sum_fused = true }, .{
        .name = "nemochonk compact experts down sum",
        .accum = .f32,
        .depth = compactDepthSum,
        .ops = 1,
        .out = .f32,
        .replaces = "nemochonk_compact_down + col_reduce_small",
        .tiles = .{ .{}, .{ .size = 4, .step = 8, .min = 8 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 1, .n = 16, .k = 1024 }, .{ .rows = 8, .n = 24, .k = 1536 }, .{ .rows = 24, .n = 16, .k = 512 } },
    });
    // Flash's latent and expert width, the experts cut to a few: each expert runs the same code at its own index.
    const relayout: []const Shape = &.{ .{ .rows = 2, .n = 1024, .k = 1536 }, .{ .rows = 1, .n = 7168, .k = 1536 } };
    try kit.add(set, CompactMasks, &compact_masks_l, .{}, .{ .name = "nemochonk compact live masks", .accum = .none, .depth = host.depthOne, .out = .u32, .nan = .{ .stated = relayout_rule }, .served = relayout });
    try kit.add(set, CompactPack2, &compact_pack2_l, .{}, .{ .name = "nemochonk compact W2 pack", .accum = .none, .depth = host.depthOne, .out = .u32, .nan = .{ .stated = relayout_rule }, .served = relayout });
    try kit.add(set, CompactExpand1, &compact_expand1_l, .{}, .{
        .name = "nemochonk compact W1 expand",
        .accum = .none,
        .depth = host.depthOne,
        .out = .u32,
        .outs = &.{ .{ .elem = .u32, .count = CompactExpand1.words }, .{ .elem = .i8, .count = CompactExpand1.scales } },
        .nan = .{ .stated = relayout_rule },
        .served = relayout,
    });
    try kit.add(set, CompactExpand2, &compact_expand2_l, .{}, .{ .name = "nemochonk compact W2 expand", .accum = .none, .depth = host.depthOne, .out = .u32, .nan = .{ .stated = relayout_rule }, .served = relayout });
    try kit.add(set, Recur, &hh_l, .{ .route = .hh }, recurSpec("nemochonk gdp_hh (in-kernel l2 norms)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 4, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &hh_seq_l, .{ .route = .hh_seq }, recurSpec("nemochonk gdp_hh_seq (verify, per-token states)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 4, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &dec_l, .{ .route = .dec }, recurSpec("nemochonk gdp_hh_prenorm_dec (T < 16)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 15, .k = DK } }, .{ .{}, .{}, .{} }));
    try kit.add(set, Recur, &dec_seq_l, .{ .route = .dec_seq }, recurSpec("nemochonk gdp_hh_prenorm_seq (verify, per-token states)", &.{ .{ .rows = H, .n = 1, .k = DK }, .{ .rows = H, .n = 4, .k = DK }, .{ .rows = H, .n = 16, .k = DK } }, .{ .{}, .{}, .{} }));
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
    for ([_]bool{ true, false }) |mapped| {
        try expectWrapper(Expert, &picks_l, .{ .runs = false, .mapped = mapped }, .{ .rows = 4, .n = 32, .k = 768 });
        try expectWrapper(Expert, &runs_l, .{ .runs = true, .mapped = mapped }, .{ .rows = 37, .n = 64, .k = 1536 });
    }
    try expectWrapper(Expert, &picks_act_l, .{ .runs = false, .mapped = true, .mode = .act }, .{ .rows = 4, .n = 32, .k = 768 });
    try expectWrapper(Expert, &picks_down_sum_l, .{ .runs = false, .mapped = true, .mode = .down_sum }, .{ .rows = 4, .n = 32, .k = 768 });
    try expectWrapper(CompactUp, &compact_up_l, .{}, .{ .rows = 4, .n = 32, .k = 1536 });
    try expectWrapper(CompactUp, &compact_up_act_l, .{ .act_fused = true }, .{ .rows = 4, .n = 32, .k = 1536 });
    try expectWrapper(CompactDown, &compact_down_l, .{}, .{ .rows = 4, .n = 32, .k = 1024 });
    try expectWrapper(CompactDown, &compact_down_sum_l, .{ .sum_fused = true }, .{ .rows = 4, .n = 32, .k = 1024 });
    try expectWrapper(CompactMasks, &compact_masks_l, .{}, .{ .rows = 3, .n = 1024, .k = 1536 });
    try expectWrapper(CompactPack2, &compact_pack2_l, .{}, .{ .rows = 3, .n = 1024, .k = 1536 });
    try expectWrapper(CompactExpand1, &compact_expand1_l, .{}, .{ .rows = 3, .n = 1024, .k = 1536 });
    try expectWrapper(CompactExpand2, &compact_expand2_l, .{}, .{ .rows = 3, .n = 1024, .k = 1536 });
    try expectWrapper(Recur, &hh_l, .{ .route = .hh }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &hh_seq_l, .{ .route = .hh_seq }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &dec_l, .{ .route = .dec }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &dec_seq_l, .{ .route = .dec_seq }, .{ .rows = H, .n = 4, .k = DK });
    try expectWrapper(Recur, &blk_l, .{ .route = .blk }, .{ .rows = 2, .n = 20, .k = DK });
    try expectWrapper(Conv, &conv_l, .{}, .{ .rows = 9, .n = H, .k = DK });
    try expectWrapper(NormGate, &norm_l, .{}, .{ .rows = 3, .n = H, .k = DV });
    try expectWrapper(WideRead, &read_l, .{ .rt = .bfloat16 }, .{ .rows = 2, .n = HID, .k = S });
    try expectWrapper(WideWrite, &write_l, .{ .rt = .float32 }, .{ .rows = 2, .n = HID, .k = S });
    try expectWrapper(Relu2, &relu2_l, .{}, .{ .rows = 3, .n = FF, .k = 1 });
    try expectWrapper(LmHead(false), &lm_l, .{}, .{ .rows = 5, .n = 1029, .k = HID });
    try expectWrapper(LmHead(true), &lm_wide_l, .{}, .{ .rows = 24, .n = 1029, .k = HID });
    try expectWrapper(Indexer, &idx_l, .{}, .{ .rows = 16, .n = 80, .k = D_IDX });
    try expectWrapper(Sparse, &sparse_l, .{}, .{ .rows = HQ, .n = 16, .k = 64 });
}

test "nemochonk GDP contract models the dual-die interleaved prefill grid" {
    const device = @import("../../mlx/device.zig");
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = .{ .gen = 17, .dies = 2 };
    const grid = Recur.geometry(.{ .route = .blk }, .{ .rows = H, .n = 2048, .k = DK }).?;
    try std.testing.expectEqual([3]c_int{ 128, 4, 24 }, grid.grid);
}

test "kernel contract nemochonk: all four MXFP4 launches fit Nano and Flash on every Metal family" {
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var problems: std.ArrayList(u8) = .empty;
    defer problems.deinit(a);
    var found: usize = 0;
    for (set.kernels.items) |kernel| {
        if (!std.mem.startsWith(u8, kernel.spec.name, "nemochonk MXFP4")) continue;
        const l = kernel.vt.launch.?(kernel.ctx);
        try std.testing.expect(l.min_gen <= 13);
        for ([_][2]usize{ .{ 768, 4096 }, .{ 1536, 7168 } }) |pair| for (0..2) |i| {
            const shape: Shape = .{ .rows = 8, .k = pair[i], .n = pair[1 - i] };
            const g = kernel.vt.geometry.?(kernel.ctx, shape) orelse return error.UnsupportedExpertWidth;
            try std.testing.expectEqual(@as(usize, 0), try kc.limits.metalAll(&.{l.record(kernel.spec.name, shape, g.threads())}, &problems, a));
        };
        found += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), found);
}

const ExpertCase = kit.Case(Expert);

fn stockExpert(c: *ExpertCase, sc: *Scope) !mlx.mlx_array {
    const rows = c.shape.rows;
    const ids = if (c.p.runs) try c.rig.input(.uint32, &.{ci(rows)}, try Expert.sortedIds(c)) else c.args[3];
    const lhs = if (c.p.runs and c.p.mapped) c.args[3] else mlx.mlx_array{};
    var ref = mlx.mlx_array_new();
    @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm(&ref, c.args[0], c.args[1], c.args[2], .{}, lhs, ids, 4, 32, .mxfp4, false, sc.s) catch |err| {
        _ = mlx.mlx_array_free(ref);
        return err;
    };
    return sc.keep(ref);
}

test "nemochonk experts: the float64 references match MLX's CPU gather at every width" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    inline for (.{ false, true }) |runs| {
        var c = ExpertCase.init(a, if (runs) &runs_l else &picks_l, .{ .runs = runs });
        defer c.deinit();
        c.rig.s = s;
        for (expert_widths) |k| {
            var sc = Scope.init(a, s);
            defer sc.deinit();
            try std.testing.expect(try c.prepare(.{ .rows = if (runs) 19 else 2, .n = 8, .k = k }, .random, k));
            const want = try a.alloc(f64, 2 * c.count());
            defer a.free(want);
            const mag = want[c.count()..];
            try c.reference(want[0..c.count()], mag);
            const got = try metal.bytes(try stockExpert(&c, &sc));
            for (want[0..c.count()], mag, 0..) |v, m, i|
                try std.testing.expectApproxEqAbs(v, spec.read(.bf16, got, i), spec.bound(expertSpec(runs), .bf16, c.shape, v, m));
        }
    }
}

fn expectStock(p: Expert.Params, shape: Shape) !void {
    var c = ExpertCase.init(std.testing.allocator, if (p.runs) &runs_l else &picks_l, p);
    const stream = c.rig.stream();
    defer _ = mlx.mlx_stream_free(stream);
    defer c.deinit();
    try std.testing.expect(try c.prepare(shape, .random, 0x12a4 + shape.k + shape.rows));
    var sc = Scope.init(std.testing.allocator, stream);
    defer sc.deinit();
    const ref = try stockExpert(&c, &sc);
    var o = Outs{};
    try Expert.shipped(&c, &sc, &o);
    const want = try metal.bytes(ref);
    const got = try metal.bytes(o.a[0]);
    if (p.pattern == .edge) {
        for (0..c.count()) |i| {
            const v = spec.read(.bf16, got, i);
            try std.testing.expectEqual(i % shape.n >= 32, std.math.isNan(v));
            try std.testing.expectEqual(spec.classOf(spec.read(.bf16, want, i)), spec.classOf(v));
            if (!std.math.isNan(v)) try std.testing.expectEqualSlices(u8, want[i * 2 ..][0..2], got[i * 2 ..][0..2]);
        }
        return;
    }
    if (p.pattern == .cancel) {
        var nonzero: usize = 0;
        for (0..c.count()) |i| nonzero += @intFromBool(spec.read(.bf16, want, i) != 0);
        try std.testing.expect(nonzero > c.count() / 10);
    }
    try std.testing.expectEqualSlices(u8, want, got);
}

test "nemochonk experts: picks match MLX for repeated and distinct expert ids at 1 to 8 rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    for (expert_widths) |k| for (1..9) |rows| {
        try expectStock(.{ .runs = false, .mapped = k == 768 or k == 1536 }, .{ .rows = rows, .n = 32, .k = k });
    };
    try expectStock(.{ .runs = false }, .{ .rows = 4, .n = FF, .k = 768 });
}

test "nemochonk experts: picks and runs keep MLX's one-row bits where the sum is all rounding, at every served width" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    for (expert_widths ++ [_]usize{ 256, 512, 1280, 2048, 3584 }) |k| {
        for ([_]bool{ false, true }) |runs| for ([_]bool{ false, true }) |mapped| {
            try expectStock(.{ .runs = runs, .mapped = mapped, .pattern = .cancel }, .{ .rows = if (runs) 24 else 4, .n = 32, .k = k });
        };
    }
}

test "nemochonk experts: both launches read every MXFP4 code and the scale bytes 0 and 255 like MLX" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    for ([_]bool{ false, true }) |runs| {
        try expectStock(.{ .runs = runs, .pattern = .edge }, .{ .rows = if (runs) 16 else 1, .n = 48, .k = 768 });
    }
}
