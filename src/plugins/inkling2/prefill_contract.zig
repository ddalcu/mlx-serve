//! Kernel contract registrations (Gates 1-5 + wrapper parity) for Inkling 2's in-place `pre.metal` and `prep.metal`
//! kernels (`norm.metal` lives in `contract.zig`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const source = @import("../../mlx/kernels.zig").source;
const kernels = @import("kernels.zig");
const layers = @import("layers.zig");
const config = @import("config.zig");
const parent = @import("contract.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

const NORM_EPS: f32 = 1e-6;
const KT: usize = 4;
const PREP_STRIP: c_int = 32;
const PREP_HD: usize = 128;
const PREP_DREL: usize = 16;

fn dtTag(comptime dt: mlx.mlx_dtype) []const u8 {
    return comptime switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        else => "f32",
    };
}
fn cint(v: usize) c_int {
    return @intCast(v);
}
fn rowLen(shape: Shape) usize {
    return shape.k;
}
fn sumAcc(terms: []const f64, acc: ?spec.Accum, order: spec.Order) f64 {
    if (acc) |ac| return spec.sumIn(ac, order, terms);
    var t: f64 = 0;
    for (terms) |v| t += v;
    return t;
}
fn softmaxIn(logits: []const f64, out: []f64) void {
    var mx = logits[0];
    for (logits[1..]) |v| mx = @max(mx, v);
    var tot: f64 = 0;
    for (logits, out) |v, *o| {
        o.* = @exp(v - mx);
        tot += o.*;
    }
    for (out) |*o| o.* /= tot;
}

// ── 1. pre.metal ──

const pre_launch = metal.Launch{
    .name = "msv_inkling2_pre",
    .inputs = &.{ "HIN", "BLK", "QY", "NW0", "NW1", "NW2", "BANK", "BPART", "MQ", "PR" },
    .outputs = &.{ "X", "NORMED", "A", "MSGO", "BOTH" },
    .source = source("plugins/inkling2/kernels/pre.metal"),
    // Worst-case TG memory at TG=768 (NSG=24), Q=3, NB=12, NBK=6 (R1=68, R2=7) or VEC4 TG=288 with softmax tables.
    .tg_bytes = 4 * ((768 / 32) * (68 + 7) + 68 + 7 + 39 + 28),
    .m1 = 384,
    .m2 = 576,
    .adapts = true,
};

fn preOutCount(comptime mult: usize) fn (Shape) usize {
    return struct {
        fn f(s: Shape) usize {
            return mult * s.rows * s.k;
        }
    }.f;
}

fn Pre(comptime dt: mlx.mlx_dtype, comptime q_cols: usize, comptime msg: bool, comptime write_norm: bool, comptime a_compact: bool, comptime vec4: bool) type {
    return struct {
        const Self = @This();
        const QC: usize = if (q_cols > 0) q_cols else 1;
        const J_IN: usize = if (msg or q_cols == 3) 3 else 1;
        const NBK: usize = if (msg) 2 else 0;
        const A_OUT: usize = if (a_compact) QC else 3;
        rig: metal.Rig,
        launch: *const metal.Launch = &pre_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        hin: []f64 = &.{},
        blk: []f64 = &.{},
        qy: []f64 = &.{},
        nw: [3][]f64 = undefined,
        bank: []f64 = &.{},
        bpart: []f64 = &.{},
        mq: []f64 = &.{},
        args: [10]mlx.mlx_array = undefined,

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }
        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }
        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.k == 0 or (q_cols == 0 and shape.n != 0)) return null;
            const s = cint(shape.rows);
            const d = cint(shape.k);
            const tg = if (vec4) (kernels.streamGroupVec4(@intCast(shape.k), kernels.pre_vec4_max_threads) orelse return null) else (kernels.streamGroup(@intCast(shape.k)) orelse return null);
            const one_tg = vec4 or (s >= 64 and @divExact(d, tg) <= 4);
            var geo = metal.Geometry{ .grid = .{ if (one_tg) tg else d, s, 1 }, .tg = .{ tg, 1, 1 } };
            if (msg) geo.out(&.{1}, .float32) else geo.out(&.{ cint(J_IN), s, d }, dt);
            if (write_norm) geo.out(&.{ 1, s, d }, .float32) else geo.out(&.{1}, .float32);
            if (msg) {
                geo.out(&.{ cint(A_OUT), s, d }, .float32);
                geo.out(&.{ 4, s, d }, .float32);
                geo.out(&.{ 3, s, 2 * d }, dt);
            } else for (0..3) |_| geo.out(&.{1}, .float32);
            geo.unread = (if (msg) @as(u32, 0b00001) else @as(u32, 0b11100)) | (if (write_norm) @as(u32, 0) else @as(u32, 0b00010));
            geo.dtype("T", dt);
            geo.dtype("GT", if (msg) dt else .float32);
            geo.int("TG", tg);
            geo.int("D", d);
            geo.int("Q", cint(q_cols));
            geo.int("J", cint(J_IN));
            geo.int("NB", cint(shape.n));
            geo.int("MSG", @as(c_int, @intFromBool(msg)));
            geo.int("NBK", cint(NBK));
            geo.int("ONE_TG", @as(c_int, @intFromBool(one_tg)));
            geo.int("VEC4", @as(c_int, @intFromBool(vec4)));
            geo.int("WRITE_NORM", @as(c_int, @intFromBool(write_norm)));
            geo.int("A_COMPACT", @as(c_int, @intFromBool(a_compact)));
            return geo;
        }
        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const al = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const s = shape.rows;
            const nb = shape.n;
            const d = shape.k;
            const sc = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
            self.hin = try host.uniform(al, rng, s * d, -2, 2, dt);
            self.blk = if (nb > 0) try host.uniform(al, rng, s * nb * d, -2, 2, .float32) else &.{};
            self.qy = if (q_cols > 0) try host.uniform(al, rng, d * q_cols, -sc, sc, .float32) else &.{};
            for (&self.nw) |*w| w.* = try host.uniform(al, rng, d, -2, 2, dt);
            if (msg) {
                self.bank = try host.uniform(al, rng, s * NBK * d, -2, 2, .float32);
                self.bpart = try host.uniform(al, rng, s * d, -2, 2, .float32);
                self.mq = try host.uniform(al, rng, d * 4, -sc, sc, .float32);
            }
            if (fill == .nonfinite) parent.plant(self.hin, d);
            if (fill == .stress) {
                for (self.hin) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 33))) - 16);
                for (self.nw) |w| @memset(w, 1);
            }
            self.rig.reset();
            const h_in = try self.rig.input(dt, &.{ 1, cint(s), cint(d) }, self.hin);
            self.args = .{
                h_in,
                if (nb > 0) try self.rig.input(.float32, &.{ 1, cint(s), cint(nb), cint(d) }, self.blk) else h_in,
                if (q_cols > 0) try self.rig.input(.float32, &.{ cint(d), cint(q_cols) }, self.qy) else h_in,
                try self.rig.input(dt, &.{cint(d)}, self.nw[0]),
                try self.rig.input(dt, &.{cint(d)}, self.nw[1]),
                try self.rig.input(dt, &.{cint(d)}, self.nw[2]),
                if (msg) try self.rig.input(.float32, &.{ 1, cint(s), cint(NBK), cint(d) }, self.bank) else h_in,
                if (msg) try self.rig.input(.float32, &.{ 1, cint(s), cint(d) }, self.bpart) else h_in,
                if (msg) try self.rig.input(.float32, &.{ cint(d), 4 }, self.mq) else h_in,
                try self.rig.input(.float32, &.{1}, &.{@as(f64, NORM_EPS)}),
            };
            return true;
        }
        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }
        pub fn count(self: *const Self) usize {
            const per = self.shape.rows * self.shape.k;
            const wn: usize = if (write_norm) per else 0;
            return if (msg) wn + (A_OUT + 4 + 6) * per else J_IN * per + wn;
        }
        fn mixStream(src: []const f64, last: []const f64, q: []const f64, n_prev: usize, n_q: usize, d: usize, terms: []f64, out: []f64, out_abs: []f64, acc: ?spec.Accum, order: spec.Order) void {
            var logits: [8]f64 = undefined;
            var w: [8]f64 = undefined;
            const ns = n_prev + 1;
            for (0..n_q) |j| {
                for (0..n_prev) |n| {
                    for (0..d) |c| terms[c] = src[n * d + c] * q[c * n_q + j];
                    logits[n] = sumAcc(terms, acc, order);
                }
                for (0..d) |c| terms[c] = last[c] * q[c * n_q + j];
                logits[n_prev] = sumAcc(terms, acc, order);
                softmaxIn(logits[0..ns], w[0..ns]);
                for (0..d) |c| {
                    var v = w[n_prev] * last[c];
                    var av = @abs(v);
                    for (0..n_prev) |n| {
                        const t = w[n] * src[n * d + c];
                        v += t;
                        av += @abs(t);
                    }
                    out[j * d + c] = v;
                    out_abs[j * d + c] = av;
                }
            }
        }
        fn outputsIn(self: *const Self, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
            const s = self.shape.rows;
            const nb = self.shape.n;
            const d = self.shape.k;
            const per = s * d;
            const mc: usize = if (msg) 4 else 1;
            const buf = try self.arena.child_allocator.alloc(f64, (2 + 2 * QC + 2 * mc) * d);
            defer self.arena.child_allocator.free(buf);
            const hn = buf[0..d];
            const terms = buf[d .. 2 * d];
            const a_rows = buf[2 * d .. (2 + QC) * d];
            const a_abs = buf[(2 + QC) * d .. (2 + 2 * QC) * d];
            const m_rows = buf[(2 + 2 * QC) * d .. (2 + 2 * QC + mc) * d];
            const m_abs = buf[(2 + 2 * QC + mc) * d ..];
            const off_norm: usize = if (msg) 0 else J_IN * per;
            const off_a: usize = off_norm + (if (write_norm) per else 0);
            const off_m: usize = off_a + A_OUT * per;
            const off_both: usize = off_m + 4 * per;
            for (0..s) |r| {
                const h = self.hin[r * d ..][0..d];
                for (terms, h) |*o, v| o.* = v * v;
                const hs = 1 / @sqrt(sumAcc(terms, acc, order) / @as(f64, @floatFromInt(d)) + 1e-6);
                for (hn, h) |*o, v| o.* = v * hs;
                if (write_norm) for (0..d) |c| {
                    want[off_norm + r * d + c] = hn[c];
                    if (mag) |m| m[off_norm + r * d + c] = @abs(hn[c]);
                };
                if (q_cols > 0)
                    mixStream(if (nb > 0) self.blk[r * nb * d ..] else &.{}, hn, self.qy, nb, q_cols, d, terms, a_rows, a_abs, acc, order)
                else {
                    @memcpy(a_rows[0..d], h);
                    for (a_abs[0..d], h) |*o, v| o.* = @abs(v);
                }
                var a_inv: [3]f64 = undefined;
                for (0..QC) |j| {
                    for (0..d) |c| terms[c] = a_rows[j * d + c] * a_rows[j * d + c];
                    a_inv[j] = 1 / @sqrt(sumAcc(terms, acc, order) / @as(f64, @floatFromInt(d)) + (if (msg) 1e-6 else @as(f64, NORM_EPS)));
                }
                if (!msg) {
                    for (0..J_IN) |j| {
                        const ci = @min(j, QC - 1);
                        for (0..d) |c| {
                            const val = a_rows[ci * d + c] * a_inv[ci] * self.nw[j][c];
                            want[(j * s + r) * d + c] = val;
                            if (mag) |m| m[(j * s + r) * d + c] = @abs(val) + a_abs[ci * d + c] * a_inv[ci] * @abs(self.nw[j][c]);
                        }
                    }
                } else {
                    mixStream(self.bank[r * NBK * d ..], self.bpart[r * d ..][0..d], self.mq, NBK, 4, d, terms, m_rows, m_abs, acc, order);
                    var m_inv: [4]f64 = undefined;
                    for (0..4) |j| {
                        for (0..d) |c| terms[c] = m_rows[j * d + c] * m_rows[j * d + c];
                        m_inv[j] = 1 / @sqrt(sumAcc(terms, acc, order) / @as(f64, @floatFromInt(d)) + 1e-6);
                    }
                    for (0..A_OUT) |j| {
                        const ci = @min(j, QC - 1);
                        for (0..d) |c| {
                            want[off_a + (j * s + r) * d + c] = a_rows[ci * d + c];
                            if (mag) |m| m[off_a + (j * s + r) * d + c] = a_abs[ci * d + c];
                        }
                    }
                    for (0..4) |j| for (0..d) |c| {
                        want[off_m + (j * s + r) * d + c] = m_rows[j * d + c];
                        if (mag) |m| m[off_m + (j * s + r) * d + c] = m_abs[j * d + c];
                    };
                    for (0..3) |j| {
                        const ci = @min(j, QC - 1);
                        const base = off_both + (j * s + r) * (2 * d);
                        for (0..d) |c| {
                            want[base + c] = a_rows[ci * d + c] * a_inv[ci];
                            want[base + d + c] = m_rows[j * d + c] * m_inv[j];
                            if (mag) |m| {
                                m[base + c] = a_abs[ci * d + c] * a_inv[ci];
                                m[base + d + c] = m_abs[j * d + c] * m_inv[j];
                            }
                        }
                    }
                }
            }
        }
        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            try self.outputsIn(want, mag, null, .sequential);
        }
        pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
            try self.outputsIn(out, null, acc, order);
        }
        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            var cfg = std.mem.zeroes(config.Config);
            cfg.hidden_size = @intCast(self.shape.k);
            cfg.rms_norm_eps = NORM_EPS;
            const x = self.args;
            const o = try kernels.streams(&g, &cfg, null, x[0], if (self.shape.n > 0) x[1] else null, if (q_cols > 0) x[2] else .{}, .{ x[3], x[4], x[5] }, cint(J_IN), if (msg) .{ .bank = x[6], .partial = x[7], .query = x[8], .gt = dt } else null, write_norm, a_compact);
            var outs: [5]ops.Array = undefined;
            var n: usize = 0;
            if (!msg) {
                outs[n] = o[0];
                n += 1;
            }
            if (write_norm) {
                outs[n] = o[1];
                n += 1;
            }
            if (msg) {
                outs[n..][0..3].* = .{ o[2], o[3], o[4] };
                n += 3;
            }
            return self.rig.bytesOf(outs[0..n]);
        }
    };
}

// ── 2. prep.metal ──

const prep_launch = metal.Launch{
    .name = "msv_inkling2_prep",
    .inputs = &.{ "QP", "GP", "RP", "KP", "VP", "KDY", "VDY", "ST", "KW", "VW", "QS", "RS", "RJ", "PR", "PARENT" },
    .outputs = &.{ "Q", "GATE", "K", "V", "BIAS", "REL" },
    .source = source("plugins/inkling2/kernels/prep.metal"),
    .contiguous = false,
    .tg_bytes = 4 * 2 * (PREP_HD / 32),
    .m1 = 1024,
    .m2 = 1024,
};

fn prepQCount(s: Shape) usize {
    return s.rows * s.n * 3 * PREP_HD;
}
fn prepKvCount(s: Shape) usize {
    return s.rows * s.n * PREP_HD;
}
fn prepRelCount(s: Shape) usize {
    return s.rows * s.n * 3 * PREP_DREL;
}

fn Prep(comptime dt: mlx.mlx_dtype, comptime dyn: bool, comptime strip_on: bool, comptime head_major: bool, comptime write_gate: bool) type {
    return struct {
        const Self = @This();
        const QK_CLIP: f32 = 22.627416997969522;
        const REL_CLIP: f32 = 8.0;
        rig: metal.Rig,
        launch: *const metal.Launch = &prep_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        qp: []f64 = &.{},
        gp: []f64 = &.{},
        rp: []f64 = &.{},
        kp: []f64 = &.{},
        vp: []f64 = &.{},
        kdy: []f64 = &.{},
        vdy: []f64 = &.{},
        st: []f64 = &.{},
        kw: []f64 = &.{},
        vw: []f64 = &.{},
        qs: []f64 = &.{},
        rs: []f64 = &.{},
        views: [5]mlx.mlx_array = @splat(.{}),
        args: [15]mlx.mlx_array = undefined,

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }
        fn freeViews(self: *Self) void {
            for (&self.views) |*v| {
                if (v.ctx != null) _ = mlx.mlx_array_free(v.*);
                v.* = .{};
            }
        }
        pub fn deinit(self: *Self) void {
            self.freeViews();
            self.rig.deinit();
            self.arena.deinit();
        }
        fn sliceCol(self: *Self, idx: usize, jb: mlx.mlx_array, s: usize, lo: usize, hi: usize) !mlx.mlx_array {
            const start = [_]c_int{ 0, 0, cint(lo) };
            const stop = [_]c_int{ 1, cint(s), cint(hi) };
            const strides = [_]c_int{ 1, 1, 1 };
            var v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&v, jb, &start, 3, &stop, 3, &strides, 3, self.rig.stream()));
            try mlx.check(mlx.mlx_array_eval(v));
            self.views[idx] = v;
            return v;
        }
        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.n == 0 or shape.k != PREP_HD) return null;
            const h = shape.n * 3;
            const strip: c_int = if (strip_on) PREP_STRIP else 0;
            const grid: [3]c_int = if (strip_on) blk: {
                const rel_blks = (h * PREP_DREL + PREP_HD - 1) / PREP_HD;
                const nstrips = (shape.rows + @as(usize, @intCast(PREP_STRIP)) - 1) / @as(usize, @intCast(PREP_STRIP));
                break :blk .{ cint(nstrips * PREP_HD), cint(h + 2 * shape.n + rel_blks), 1 };
            } else .{ cint(h * PREP_HD + 2 * shape.n * PREP_HD + h * PREP_DREL), cint(shape.rows), 1 };
            var geo = metal.Geometry{ .grid = grid, .tg = .{ cint(PREP_HD), 1, 1 } };
            if (head_major)
                geo.out(&.{ 1, cint(h), cint(shape.rows), cint(PREP_HD) }, dt)
            else
                geo.out(&.{ 1, cint(shape.rows), cint(h), cint(PREP_HD) }, dt);
            if (write_gate) geo.out(&.{cint(shape.rows * h * PREP_HD)}, .float32) else geo.out(&.{1}, .float32);
            geo.out(&.{ 1, cint(shape.n), cint(shape.rows), cint(PREP_HD) }, dt);
            geo.out(&.{ 1, cint(shape.n), cint(shape.rows), cint(PREP_HD) }, dt);
            geo.out(&.{1}, .float32);
            geo.out(&.{ 1, cint(shape.rows), cint(h), cint(PREP_DREL) }, dt);
            geo.unread = 0b010000 | (if (write_gate) @as(u32, 0) else @as(u32, 0b000010));
            geo.dtype("T", dt);
            geo.dtype("WT", dt);
            geo.dtype("S", dt);
            geo.int("H", cint(h));
            geo.int("HD", cint(PREP_HD));
            geo.int("HKV", cint(shape.n));
            geo.int("DREL", cint(PREP_DREL));
            geo.int("KT", cint(KT));
            geo.int("DYN", @as(c_int, @intFromBool(dyn)));
            geo.int("WIDE", @as(c_int, 1));
            geo.int("TREE", @as(c_int, 0));
            geo.int("STRIP", strip);
            geo.int("HEAD_MAJOR", @as(c_int, @intFromBool(head_major)));
            geo.int("WRITE_GATE", @as(c_int, @intFromBool(write_gate)));
            return geo;
        }
        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const al = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const s = shape.rows;
            const hkv = shape.n;
            const h = hkv * 3;
            const qd = h * PREP_HD;
            const cdim = hkv * PREP_HD;
            const rdim = h * PREP_DREL;
            const sw = 2 * cdim + 64;
            const jw = 2 * qd + rdim + 2 * cdim + 16;
            self.qp = try host.uniform(al, rng, s * qd, -2, 2, dt);
            self.gp = try host.uniform(al, rng, s * qd, -3, 3, dt);
            self.rp = try host.uniform(al, rng, s * rdim, -2, 2, dt);
            self.kp = try host.uniform(al, rng, s * cdim, -2, 2, dt);
            self.vp = try host.uniform(al, rng, s * cdim, -2, 2, dt);
            self.kdy = try host.uniform(al, rng, s * hkv * KT, -0.3, 0.3, dt);
            self.vdy = try host.uniform(al, rng, s * hkv * KT, -0.3, 0.3, dt);
            self.st = try host.uniform(al, rng, (KT - 1) * sw, -1, 1, .float32);
            self.kw = try host.uniform(al, rng, cdim * KT, -0.5, 0.5, dt);
            self.vw = try host.uniform(al, rng, cdim * KT, -0.5, 0.5, dt);
            self.qs = try host.uniform(al, rng, qd, 0.5, 1.5, dt);
            self.rs = try host.uniform(al, rng, rdim, 0.5, 1.5, dt);
            if (fill == .nonfinite) {
                parent.plant(self.qp, qd);
                parent.plant(self.kp, cdim);
                parent.plant(self.vp, cdim);
                parent.plant(self.rp, rdim);
                if (write_gate) parent.plant(self.gp, qd);
            }
            if (fill == .stress) {
                for (self.qp) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 33))) - 16);
                @memset(self.qs, 1);
            }
            const joined = try al.alloc(f64, s * jw);
            @memset(joined, 0);
            for (0..s) |r| {
                const dst = joined[r * jw ..];
                @memcpy(dst[0..qd], self.qp[r * qd ..][0..qd]);
                @memcpy(dst[qd .. 2 * qd], self.gp[r * qd ..][0..qd]);
                @memcpy(dst[2 * qd .. 2 * qd + rdim], self.rp[r * rdim ..][0..rdim]);
                @memcpy(dst[2 * qd + rdim .. 2 * qd + rdim + cdim], self.kp[r * cdim ..][0..cdim]);
                @memcpy(dst[2 * qd + rdim + cdim .. 2 * qd + rdim + 2 * cdim], self.vp[r * cdim ..][0..cdim]);
            }
            self.freeViews();
            self.rig.reset();
            const jb = try self.rig.input(dt, &.{ 1, cint(s), cint(jw) }, joined);
            const cs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(if (dyn) 2 * KT + 1 else KT + 1)));
            const qp_a = try self.sliceCol(0, jb, s, 0, qd);
            const gp_a = try self.sliceCol(1, jb, s, qd, 2 * qd);
            const rp_a = try self.sliceCol(2, jb, s, 2 * qd, 2 * qd + rdim);
            const kp_a = try self.sliceCol(3, jb, s, 2 * qd + rdim, 2 * qd + rdim + cdim);
            const vp_a = try self.sliceCol(4, jb, s, 2 * qd + rdim + cdim, 2 * qd + rdim + 2 * cdim);
            const wsh: []const c_int = if (dyn) &.{ cint(KT), cint(cdim) } else &.{ cint(cdim), cint(KT), 1 };
            const rj_zeros: [PREP_DREL * 16]f64 = @splat(0);
            self.args = .{
                qp_a, gp_a, rp_a, kp_a, vp_a,
                if (dyn) try self.rig.input(dt, &.{ 1, cint(s), cint(hkv * KT) }, self.kdy) else kp_a,
                if (dyn) try self.rig.input(dt, &.{ 1, cint(s), cint(hkv * KT) }, self.vdy) else vp_a,
                try self.rig.input(.float32, &.{ 1, cint(KT - 1), cint(sw) }, self.st),
                try self.rig.input(dt, wsh, self.kw),
                try self.rig.input(dt, wsh, self.vw),
                try self.rig.input(dt, &.{ cint(h), cint(PREP_HD) }, self.qs),
                try self.rig.input(dt, &.{ cint(h), cint(PREP_DREL) }, self.rs),
                try self.rig.input(.float32, &.{ cint(PREP_DREL), 16 }, &rj_zeros),
                try self.rig.input(.float32, &.{6}, &.{ @as(f64, QK_CLIP), @as(f64, REL_CLIP), @as(f64, NORM_EPS), 1.0, @as(f64, cs), 0.0 }),
                try self.rig.input(.int32, &.{1}, &.{0}),
            };
            return true;
        }
        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }
        pub fn count(self: *const Self) usize {
            return prepQCount(self.shape) + (if (write_gate) prepQCount(self.shape) else 0) + 2 * prepKvCount(self.shape) + prepRelCount(self.shape);
        }
        fn outputsIn(self: *const Self, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
            const s = self.shape.rows;
            const hkv = self.shape.n;
            const h = hkv * 3;
            const qd = h * PREP_HD;
            const cdim = hkv * PREP_HD;
            const rdim = h * PREP_DREL;
            const sw = 2 * cdim + 64;
            const cs: f64 = @as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(if (dyn) 2 * KT + 1 else KT + 1))));
            const off_g: usize = prepQCount(self.shape);
            const off_k: usize = off_g + (if (write_gate) prepQCount(self.shape) else 0);
            const off_v: usize = off_k + prepKvCount(self.shape);
            const off_r: usize = off_v + prepKvCount(self.shape);
            for (0..s) |r| for (0..h) |hi| {
                var sc: [PREP_HD]f64 = undefined;
                var sq: [PREP_HD]f64 = undefined;
                for (0..PREP_HD) |d| {
                    sc[d] = self.qp[r * qd + hi * PREP_HD + d] * self.qs[hi * PREP_HD + d];
                    sq[d] = sc[d] * sc[d];
                }
                const f = @min(@as(f64, QK_CLIP) / (@sqrt(sumAcc(&sq, acc, order)) + 1e-6), 1.0);
                for (0..PREP_HD) |d| {
                    const qi = if (head_major) (hi * s + r) * PREP_HD + d else (r * h + hi) * PREP_HD + d;
                    want[qi] = sc[d] * f;
                    if (mag) |m| m[qi] = @abs(want[qi]);
                    if (write_gate) {
                        const gi = off_g + r * qd + hi * PREP_HD + d;
                        want[gi] = 1.0 / (1.0 + @exp(-self.gp[r * qd + hi * PREP_HD + d]));
                        if (mag) |m| m[gi] = @abs(want[gi]);
                    }
                }
            };
            for (0..2) |is_v| for (0..s) |r| for (0..hkv) |hi| {
                const src = if (is_v == 1) self.vp else self.kp;
                const wts = if (is_v == 1) self.vw else self.kw;
                const dys = if (is_v == 1) self.vdy else self.kdy;
                var mine: [PREP_HD]f64 = undefined;
                var sq: [PREP_HD]f64 = undefined;
                var mv_err: [PREP_HD]f64 = undefined;
                for (0..PREP_HD) |d| {
                    const c = hi * PREP_HD + d;
                    const x = src[r * cdim + c];
                    var y: f64 = 0;
                    var y_abs: f64 = 0;
                    for (0..KT) |j| {
                        const p: isize = @as(isize, @intCast(r)) + @as(isize, @intCast(j)) - @as(isize, @intCast(KT - 1));
                        const wv = if (p < 0) self.st[@as(usize, @intCast(@as(isize, @intCast(KT - 1)) + p)) * sw + is_v * cdim + c] else if (j + 1 < KT) src[@as(usize, @intCast(p)) * cdim + c] else x;
                        const wt = if (dyn) wts[(KT - 1 - j) * cdim + c] + dys[(r * hkv + hi) * KT + (KT - 1 - j)] else wts[c * KT + j];
                        const prod = wv * wt;
                        y += prod;
                        y_abs += @abs(prod);
                    }
                    const yr = if (!dyn) host.round(dt, .{ .v = y, .e = 8 * host.U * y_abs }) else host.Val{ .v = y, .e = 8 * host.U * y_abs };
                    const mvr = host.round(dt, .{ .v = (yr.v + x) * cs, .e = (yr.e + 2 * host.U * (@abs(yr.v) + @abs(x))) * cs });
                    mine[d] = mvr.v;
                    mv_err[d] = mvr.e;
                    sq[d] = mine[d] * mine[d];
                }
                const n2 = sumAcc(&sq, acc, order);
                const scale = if (is_v == 1) 1.0 / @sqrt(n2 / @as(f64, @floatFromInt(PREP_HD)) + @as(f64, NORM_EPS)) else @min(@as(f64, QK_CLIP) / (@sqrt(n2) + 1e-6), 1.0);
                const out_off = if (is_v == 1) off_v else off_k;
                const g_row = spec.gamma(@as(f64, @floatFromInt(PREP_HD)), host.U);
                for (0..PREP_HD) |d| {
                    const idx = out_off + (hi * s + r) * PREP_HD + d;
                    want[idx] = mine[d] * scale;
                    if (mag) |m| m[idx] = @abs(want[idx]) + (mv_err[d] * scale) / g_row;
                }
            };
            for (0..s) |r| for (0..h) |hi| {
                var sc: [PREP_DREL]f64 = undefined;
                var sq: [PREP_DREL]f64 = undefined;
                for (0..PREP_DREL) |d| {
                    sc[d] = self.rp[r * rdim + hi * PREP_DREL + d] * self.rs[hi * PREP_DREL + d];
                    sq[d] = sc[d] * sc[d];
                }
                const f = @min(@as(f64, REL_CLIP) / (@sqrt(sumAcc(&sq, acc, order)) + 1e-6), 1.0);
                for (0..PREP_DREL) |d| {
                    const idx = off_r + (r * h + hi) * PREP_DREL + d;
                    want[idx] = sc[d] * f;
                    if (mag) |m| m[idx] = @abs(want[idx]);
                }
            };
        }
        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            try self.outputsIn(want, mag, null, .sequential);
        }
        pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
            try self.outputsIn(out, null, acc, order);
        }
        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            var cfg = std.mem.zeroes(config.Config);
            cfg.num_attention_heads = @intCast(self.shape.n * 3);
            cfg.num_key_value_heads = @intCast(self.shape.n);
            cfg.head_dim = PREP_HD;
            cfg.d_rel = PREP_DREL;
            cfg.sconv_kernel = KT;
            cfg.qk_clip = QK_CLIP;
            cfg.rel_clip = REL_CLIP;
            cfg.rms_norm_eps = NORM_EPS;
            const x = self.args;
            var L: layers.Layer = undefined;
            L.global = write_gate;
            L.q_scale = x[10];
            L.rel_scale = x[11];
            L.rel_proj_rev = x[12];
            L.k_conv = if (dyn) .{ .dynamic = .{ .static = x[8], .proj = .{} } } else .{ .static = x[8] };
            L.v_conv = if (dyn) .{ .dynamic = .{ .static = x[9], .proj = .{} } } else .{ .static = x[9] };
            const proj = [6]ops.Array{ x[0], x[1], x[2], x[0], x[3], x[4] };
            const p = (try kernels.prepWithConsts(&g, &L, &cfg, null, &proj, if (dyn) .{ x[5], x[6] } else null, x[7], 1.0, 0, null, head_major)).?;
            return if (write_gate) self.rig.bytesOf(&.{ p.q, p.gate, p.k, p.v, p.rel }) else self.rig.bytesOf(&.{ p.q, p.k, p.v, p.rel });
        }
    };
}

// ── registration & wrapper parity ──

const pre_cases = .{
    // Scalar VEC4=0 paths (ONE_TG=0 at 1 row, ONE_TG=1 at 64 rows).
    .{ mlx.mlx_dtype.bfloat16, 1, false, true, false, false, "scalar MSG=0 Q=1 bound" },
    .{ mlx.mlx_dtype.bfloat16, 1, true, false, false, false, "scalar MSG=1 Q=1" },
    // Vectorized VEC4=1 paths across every shipped flag combination.
    .{ mlx.mlx_dtype.bfloat16, 0, false, true, false, true, "vec4 MSG=0 Q=0 bound" },
    .{ mlx.mlx_dtype.bfloat16, 1, false, false, false, true, "vec4 MSG=0 Q=1" },
    .{ mlx.mlx_dtype.bfloat16, 1, false, true, false, true, "vec4 MSG=0 Q=1 bound" },
    .{ mlx.mlx_dtype.float16, 1, false, false, false, true, "vec4 MSG=0 Q=1" },
    .{ mlx.mlx_dtype.float32, 1, false, false, false, true, "vec4 MSG=0 Q=1" },
    .{ mlx.mlx_dtype.bfloat16, 3, false, false, false, true, "vec4 MSG=0 Q=3" },
    .{ mlx.mlx_dtype.bfloat16, 3, false, true, false, true, "vec4 MSG=0 Q=3 bound" },
    .{ mlx.mlx_dtype.bfloat16, 1, true, false, true, true, "vec4 MSG=1 Q=1 compact A" },
    .{ mlx.mlx_dtype.bfloat16, 1, true, true, true, true, "vec4 MSG=1 Q=1 bound compact A" },
    .{ mlx.mlx_dtype.float16, 1, true, false, true, true, "vec4 MSG=1 Q=1 compact A" },
    .{ mlx.mlx_dtype.bfloat16, 3, true, false, true, true, "vec4 MSG=1 Q=3 compact A" },
    .{ mlx.mlx_dtype.bfloat16, 3, true, true, true, true, "vec4 MSG=1 Q=3 bound compact A" },
    .{ mlx.mlx_dtype.bfloat16, 1, true, false, false, true, "vec4 MSG=1 Q=1 full A" },
};
const prep_cases = .{
    // STRIP=0 (verify/small rows with SIMD-group norm reductions).
    .{ mlx.mlx_dtype.bfloat16, false, false, false, true, "unstripped static" },
    .{ mlx.mlx_dtype.bfloat16, true, false, false, true, "unstripped dynamic" },
    // STRIP=32, HEAD_MAJOR=0 (all GPUs including M1-M4).
    .{ mlx.mlx_dtype.bfloat16, false, true, false, true, "strip static" },
    .{ mlx.mlx_dtype.bfloat16, true, true, false, true, "strip dynamic" },
    .{ mlx.mlx_dtype.float32, false, true, false, true, "strip static" },
    // STRIP=32, HEAD_MAJOR=1 (paired with relattn_nax GATED=1/2).
    .{ mlx.mlx_dtype.bfloat16, false, true, true, false, "strip head-major static, raw gate" },
    .{ mlx.mlx_dtype.float16, false, true, true, false, "strip head-major static, raw gate" },
    .{ mlx.mlx_dtype.bfloat16, false, true, true, true, "strip head-major static, write gate" },
    .{ mlx.mlx_dtype.float16, false, true, true, true, "strip head-major static, write gate" },
    .{ mlx.mlx_dtype.bfloat16, true, true, true, true, "strip head-major dynamic, write gate" },
    .{ mlx.mlx_dtype.float16, true, true, true, true, "strip head-major dynamic, write gate" },
    .{ mlx.mlx_dtype.bfloat16, true, true, true, false, "strip head-major dynamic, raw gate" },
};

pub fn register(set: *kc.Set) !void {
    inline for (pre_cases) |c| {
        const el = comptime parent.elemOf(c[0]);
        const qc: usize = if (c[1] > 0) c[1] else 1;
        const j_in: usize = if (c[2] or c[1] == 3) 3 else 1;
        const a_out: usize = if (c[4]) qc else 3;
        const outs: []const spec.Part = comptime if (!c[2] and c[3])
            &.{ .{ .elem = el, .count = preOutCount(j_in) }, .{ .elem = .f32, .count = preOutCount(1) } }
        else if (!c[2])
            &.{.{ .elem = el, .count = preOutCount(j_in) }}
        else if (c[3])
            &.{ .{ .elem = .f32, .count = preOutCount(1) }, .{ .elem = .f32, .count = preOutCount(a_out) }, .{ .elem = .f32, .count = preOutCount(4) }, .{ .elem = el, .count = preOutCount(6) } }
        else
            &.{ .{ .elem = .f32, .count = preOutCount(a_out) }, .{ .elem = .f32, .count = preOutCount(4) }, .{ .elem = el, .count = preOutCount(6) } };
        const served: []const Shape = if (!c[5])
            &.{ .{ .rows = 1, .n = 2, .k = 2304 }, .{ .rows = 64, .n = 2, .k = 2304 } }
        else if (c[1] == 0)
            &.{ .{ .rows = 65, .n = 0, .k = 2304 }, .{ .rows = 70, .n = 0, .k = 256 } }
        else
            &.{ .{ .rows = 65, .n = 2, .k = 2304 }, .{ .rows = 70, .n = 0, .k = 256 } };
        try set.add(Pre(c[0], c[1], c[2], c[3], c[4], c[5]), .init(set.a), .{
            .name = "inkling2 pre " ++ comptime dtTag(c[0]) ++ " (" ++ c[6] ++ ")",
            .accum = .f32,
            .depth = rowLen,
            .ops = 32,
            .out = el,
            .outs = outs,
            .served = served,
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "softmax exp leaves no sum exact: stress checks fp32 sums within float64 bound" },
        }, null);
    }
    inline for (prep_cases) |c| {
        const el = comptime parent.elemOf(c[0]);
        const outs: []const spec.Part = comptime if (c[4])
            &.{ .{ .elem = el, .count = prepQCount }, .{ .elem = .f32, .count = prepQCount }, .{ .elem = el, .count = prepKvCount }, .{ .elem = el, .count = prepKvCount }, .{ .elem = el, .count = prepRelCount } }
        else
            &.{ .{ .elem = el, .count = prepQCount }, .{ .elem = el, .count = prepKvCount }, .{ .elem = el, .count = prepKvCount }, .{ .elem = el, .count = prepRelCount } };
        try set.add(Prep(c[0], c[1], c[2], c[3], c[4]), .init(set.a), .{
            .name = "inkling2 prep " ++ comptime dtTag(c[0]) ++ " (" ++ c[5] ++ ")",
            .accum = .f32,
            .depth = rowLen,
            .ops = 16,
            .mids = 3,
            .out = el,
            .outs = outs,
            .tiles = if (c[2]) .{ .{ .size = 32, .min = 1 }, .{}, .{} } else .{ .{}, .{}, .{} },
            .served = if (c[2]) &.{ .{ .rows = 40, .n = 2, .k = PREP_HD }, .{ .rows = 70, .n = 8, .k = PREP_HD } } else &.{ .{ .rows = 7, .n = 2, .k = PREP_HD }, .{ .rows = 32, .n = 8, .k = PREP_HD } },
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "conv and norm clip leave no sum exact: stress checks fp32 sums within float64 bound" },
        }, null);
    }
}

fn checkOne(comptime T: type, a: std.mem.Allocator, k: kc.gates.Kernel) !void {
    const p: *T = @ptrCast(@alignCast(k.ctx));
    for (k.spec.served) |shape| {
        try std.testing.expect(try p.prepare(shape, .random, 7));
        try p.run();
        const ours = try a.dupe(u8, p.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
    }
}

pub fn checkWrappers(a: std.mem.Allocator, items: []const kc.gates.Kernel) !void {
    const nax = @import("../../mlx/device.zig").naxAvailable();
    var at: usize = 0;
    inline for (pre_cases) |c| {
        try checkOne(Pre(c[0], c[1], c[2], c[3], c[4], c[5]), a, items[at]);
        at += 1;
    }
    inline for (prep_cases) |c| {
        if (!c[3] or nax) try checkOne(Prep(c[0], c[1], c[2], c[3], c[4]), a, items[at]);
        at += 1;
    }
    try std.testing.expectEqual(items.len, at);
}
