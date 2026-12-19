//! The rope area's kernel contract: the fused per-head QK-norm + RoPE kernels (hd 128 and hd 256), each bit-equal to
//! the composed chain it replaces (fast::rms_norm -> transpose -> fast::rope, optional mscale multiply). Listed in
//! `kernel_contract/registry.zig`. Served on every Apple GPU (M1 and up).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const qk = @import("qk_norm_rope.zig");
const scope_mod = @import("../../../mlx/scope.zig");
const dinov3 = @import("../../vision/dinov3.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

/// One launch per instantiation: M1/M2 compile each for its own thread limit (`offline.zig`).
fn launch128(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_qk_norm_rope",
        .inputs = &.{ "q", "k", "qw", "kw", "angles", "ms", "eps" },
        .outputs = &.{ "oq", "ok" },
        .source = qk.QK_NORM_ROPE_SOURCE,
        .tg_bytes = 0,
        .m1 = m,
        .m2 = m,
    };
}

/// The hd-128 multi-row arm: same input slots and thread-limit records as the
/// single-row launch (its per-thread work is the same instruction stream).
fn launch128w(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_qk_norm_rope_128w",
        .inputs = &.{ "q", "k", "qw", "kw", "angles", "ms", "eps" },
        .outputs = &.{ "oq", "ok" },
        .source = qk.QK_NORM_ROPE_128W_SOURCE,
        .tg_bytes = 0,
        .m1 = m,
        .m2 = m,
    };
}

/// Threadgroup bytes: `local_sums[32]` + `local_inv[1]` (f32) and the staged row `nrm[256]` (2-byte T).
fn launch256(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_qk_norm_rope_256",
        .inputs = &.{ "q", "k", "v", "qw", "kw", "vw", "angles", "eps" },
        .outputs = &.{ "oq", "ok", "ov" },
        .source = qk.QK_NORM_ROPE_256_SOURCE,
        .tg_bytes = 132 + 512,
        .m1 = m,
        .m2 = m,
    };
}

const EPS: f32 = 1e-6;
const BASE: f32 = 10000;
/// The decode position the random fills rotate at (gate 4's fill sits at 0, where the rotation is the identity).
const OFFSET: c_int = 4093;

/// One instantiation. hd 128: a shape's rows are the q heads (k heads fixed), one position. hd 256: a shape's rows
/// are the positions S; the head counts are fixed.
const Config = struct {
    wide: bool,
    hd: usize = 128,
    dt: mlx.mlx_dtype = .bfloat16,
    hq: usize = 0,
    hk: usize,
    hv: usize = 0,
    rd: usize,
    scaled: bool = false,
    norm: bool = true,
};

const QkRope = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    cfg: Config,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    offset: c_int = 0,
    offsets: []i32 = &.{},
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    qw: []f64 = &.{},
    kw: []f64 = &.{},
    vw: []f64 = &.{},
    angles: []f64 = &.{},
    ms: []f64 = &.{},
    args: [8]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch, cfg: Config) QkRope {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .cfg = cfg, .arena = .init(a) };
    }

    pub fn deinit(self: *QkRope) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn hd(self: *const QkRope) usize {
        return if (self.cfg.wide) self.cfg.hd else 128;
    }

    const Dims = struct { hq: usize, hk: usize, hv: usize, seq: usize, batch: usize };

    /// (q heads, k heads, v heads, positions, batch) at `shape`.
    fn dims(self: *const QkRope, shape: Shape) Dims {
        const c = self.cfg;
        if (c.wide) return .{ .hq = c.hq, .hk = c.hk, .hv = c.hv, .seq = shape.rows, .batch = shape.n };
        return .{ .hq = shape.rows, .hk = c.hk, .hv = 0, .seq = 1, .batch = 1 };
    }

    pub fn geometry(self: *const QkRope, shape: Shape) ?metal.Geometry {
        const c = self.cfg;
        const d = self.dims(shape);
        const hq: c_int = @intCast(d.hq);
        const hk: c_int = @intCast(d.hk);
        const hv: c_int = @intCast(d.hv);
        const s: c_int = @intCast(d.seq);
        const b: c_int = @intCast(d.batch);
        if (d.hq == 0 or d.batch == 0) return null;
        if (!c.wide) {
            if (d.batch != 1) return null;
            var g = metal.Geometry{ .grid = .{ (hq + hk) * 32, 1, 1 }, .tg = .{ 32, 1, 1 } };
            g.out(&.{ 1, hq, 1, 128 }, c.dt);
            g.out(&.{ 1, hk, 1, 128 }, c.dt);
            g.dtype("T", c.dt);
            g.int("HQ", hq);
            g.int("RD", c.rd);
            g.int("SCALED", @intFromBool(c.scaled));
            return g;
        }
        if (s < 1 or s > 32) return null;
        const n: c_int = @intCast(c.hd);
        if (n == 256) {
            if (d.batch > qk.MAX_BATCH_ROWS) return null;
        } else if (d.batch != 1) return null;
        const lanes: c_int = @divExact(n, 4);
        var g = metal.Geometry{ .grid = .{ (hq + hk + hv) * s * lanes, b, 1 }, .tg = .{ lanes, 1, 1 } };
        g.out(&.{ b, hq, s, n }, c.dt);
        g.out(&.{ b, hk, s, n }, c.dt);
        if (n == 256) {
            g.out(&.{ if (hv > 0) b else 1, @max(hv, 1), if (hv > 0) s else 1, 256 }, c.dt);
            if (hv == 0) g.unread = 0b100;
        }
        g.dtype("T", c.dt);
        g.int("HQ", hq);
        g.int("HK", hk);
        if (n == 256) g.int("HV", hv);
        g.int("S", s);
        g.int("RD", c.rd);
        if (n == 256) g.flag("NORM", c.norm) else g.int("SCALED", @intFromBool(c.scaled));
        return g;
    }

    pub fn prepare(self: *QkRope, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const c = self.cfg;
        const d = self.dims(shape);
        const n = self.hd();
        const dt = c.dt;
        self.offsets = try a.alloc(i32, d.batch);
        for (self.offsets, 0..) |*o, bi| o.* = if (fill == .stress) 0 else OFFSET + @as(i32, @intCast(bi)) * 137;
        self.offset = self.offsets[0];
        if (fill == .stress) {
            // Gate 4: integer rows whose squares sum past fp16's range, unit weights, the identity rotation.
            self.q = try host.ints(a, rng, d.batch * d.hq * d.seq * n, -64, 64);
            self.k = try host.ints(a, rng, d.batch * d.hk * d.seq * n, -64, 64);
            self.v = try host.ints(a, rng, d.batch * @max(d.hv, 1) * d.seq * n, -64, 64);
        } else {
            self.q = try host.uniform(a, rng, d.batch * d.hq * d.seq * n, -3, 3, dt);
            self.k = try host.uniform(a, rng, d.batch * d.hk * d.seq * n, -3, 3, dt);
            self.v = try host.uniform(a, rng, d.batch * @max(d.hv, 1) * d.seq * n, -3, 3, dt);
        }
        self.qw = try host.uniform(a, rng, n, 0.5, 1.5, dt);
        self.kw = try host.uniform(a, rng, n, 0.5, 1.5, dt);
        self.vw = try host.uniform(a, rng, n, 1, 1, dt);
        self.ms = try host.uniform(a, rng, n, 0.9, 1.2, dt);
        if (fill == .stress) for ([_][]f64{ self.qw, self.kw, self.ms }) |t| @memset(t, 1);
        if (fill == .nonfinite) {
            host.plant(self.q, d.batch * d.hq * d.seq, n);
            self.k[self.k.len / 2] = std.math.nan(f64);
        }
        self.rig.reset();
        // The angle table comes from the stock rope kernel, as the wrapper's callers build it.
        if (c.rd > 0) {
            const rows = if (d.batch == 1)
                try qk.ropeAngleRows(self.rig.stream(), @intCast(c.rd), .{ .value = BASE, .has_value = true }, .{ .ctx = null }, self.offset, @intCast(d.seq), self.rig.a, 1.0, 1.0)
            else blk: {
                const offs_arr = mlx.mlx_array_new_data(self.offsets.ptr, &[_]c_int{@intCast(d.batch)}, 1, .int32);
                defer _ = mlx.mlx_array_free(offs_arr);
                break :blk try qk.ropeAngleRowsDyn(self.rig.stream(), @intCast(c.rd), .{ .value = BASE, .has_value = true }, .{ .ctx = null }, offs_arr, @intCast(d.batch), @intCast(d.seq), self.rig.a, 1.0);
            };
            defer _ = mlx.mlx_array_free(rows);
            self.angles = try host.read(a, rows, self.rig.stream());
        } else self.angles = try host.uniform(a, rng, 8, 0, 0, .float32);
        try self.bind();
        return true;
    }

    fn bind(self: *QkRope) !void {
        const rig = &self.rig;
        const c = self.cfg;
        const d = self.dims(self.shape);
        const dt = c.dt;
        const n: c_int = @intCast(self.hd());
        const ang = try rig.input(.float32, &.{@intCast(self.angles.len)}, self.angles);
        const eps = try rig.scalar(EPS);
        if (!c.wide) {
            const q = try rig.input(dt, &.{ 1, 1, @intCast(d.hq * 128) }, self.q);
            const k = try rig.input(dt, &.{ 1, 1, @intCast(d.hk * 128) }, self.k);
            const qw = try rig.input(dt, &.{n}, self.qw);
            const kw = try rig.input(dt, &.{n}, self.kw);
            // The unscaled arm binds the q norm weight in the mscale slot, as the wrapper does.
            const ms = if (c.scaled) try rig.input(dt, &.{n}, self.ms) else qw;
            self.args[0..7].* = .{ q, k, qw, kw, ang, ms, eps };
            return;
        }
        const b: c_int = @intCast(d.batch);
        const s: c_int = @intCast(d.seq);
        const q = try rig.input(dt, &.{ b, s, @intCast(d.hq), n }, self.q);
        const k = try rig.input(dt, &.{ b, s, @intCast(d.hk), n }, self.k);
        if (c.hd == 128) {
            const qw = try rig.input(dt, &.{n}, self.qw);
            const kw = try rig.input(dt, &.{n}, self.kw);
            // The unscaled arm binds the q norm weight in the mscale slot, as the wrapper does.
            const ms = if (c.scaled) try rig.input(dt, &.{n}, self.ms) else qw;
            self.args[0..7].* = .{ q, k, qw, kw, ang, ms, eps };
            return;
        }
        const v = if (d.hv > 0) try rig.input(dt, &.{ b, s, @intCast(d.hv), n }, self.v) else k;
        const qw = if (c.norm) try rig.input(dt, &.{n}, self.qw) else q;
        const kw = if (c.norm) try rig.input(dt, &.{n}, self.kw) else k;
        const vw = if (d.hv > 0) try rig.input(dt, &.{n}, self.vw) else k;
        self.args = .{ q, k, v, qw, kw, vw, ang, eps };
    }

    fn nargs(self: *const QkRope) usize {
        return if (self.cfg.wide and self.cfg.hd == 256) 8 else 7;
    }

    pub fn run(self: *QkRope) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.nargs()]);
    }

    pub fn count(self: *const QkRope) usize {
        const d = self.dims(self.shape);
        return d.batch * (d.hq + d.hk + d.hv) * d.seq * self.hd();
    }

    /// Every output row (q, then k, then v; batch-major, heads, positions inside), float64 with the sum of squares
    /// run in `acc` (null: float64) in `order`.
    fn outputsIn(self: *const QkRope, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const c = self.cfg;
        const d = self.dims(self.shape);
        const n = self.hd();
        const half = c.rd / 2;
        const sq = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(sq);
        const nrm = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(nrm);
        var at: usize = 0;
        const heads_of = [3]usize{ d.hq, d.hk, d.hv };
        for (0..3) |which| {
            const nh = heads_of[which];
            for (0..d.batch) |b| for (0..nh) |h| for (0..d.seq) |p| {
                const src = switch (which) {
                    0 => self.q[((b * d.seq + p) * d.hq + h) * n ..][0..n],
                    1 => self.k[((b * d.seq + p) * d.hk + h) * n ..][0..n],
                    else => self.v[((b * d.seq + p) * d.hv + h) * n ..][0..n],
                };
                const w = switch (which) {
                    0 => self.qw,
                    1 => self.kw,
                    else => self.vw,
                };
                for (sq, src) |*o, x| o.* = x * x;
                const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else host.sum(sq);
                const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(n)) + EPS);
                for (nrm, src, w) |*o, x, wi| o.* = if (c.norm or which == 2) wi * x * inv else x;
                const out = want[at..][0..n];
                const row = self.angles[(b * d.seq + p) * c.rd ..];
                for (out, 0..) |*o, j| {
                    var cond_mag: f64 = undefined;
                    if (which == 2 or j >= c.rd) {
                        o.* = nrm[j];
                        cond_mag = @abs(nrm[j]);
                    } else if (j < half) {
                        const t0 = nrm[j] * row[j];
                        const t1 = nrm[j + half] * row[half + j];
                        o.* = t0 - t1;
                        cond_mag = @abs(t0) + @abs(t1);
                    } else {
                        const t0 = nrm[j - half] * row[j];
                        const t1 = nrm[j] * row[j - half];
                        o.* = t0 + t1;
                        cond_mag = @abs(t0) + @abs(t1);
                    }
                    if (c.scaled) {
                        o.* *= self.ms[j];
                        cond_mag *= @abs(self.ms[j]);
                    }
                    if (mag) |m| m[at + j] = @max(@abs(o.*), cond_mag);
                }
                at += n;
            };
        }
    }

    pub fn reference(self: *const QkRope, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const QkRope, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }

    /// The composed chain on the same inputs: per head rms_norm, transpose to head-major, rope, mscale.
    pub fn replaced(self: *QkRope) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const c = self.cfg;
        const d = self.dims(self.shape);
        const x = self.args;
        const n: c_int = @intCast(self.hd());
        const heads_of = [3]usize{ d.hq, d.hk, d.hv };
        const offs: ?ops.Array = if (d.batch > 1) try g.fromSlice(i32, self.offsets, &.{@intCast(d.batch)}) else null;
        var outs: [3]mlx.mlx_array = undefined;
        const parts: usize = if (d.hv > 0) 3 else 2;
        for (0..parts) |which| {
            const nh: c_int = @intCast(heads_of[which]);
            const src = if (c.wide) x[which] else try g.reshape(x[which], &.{ 1, 1, nh, n });
            const w = if (c.wide and c.hd == 256) x[3 + which] else x[2 + which];
            const normed = if (c.norm or which == 2) try g.rmsNorm(src, w, EPS) else src;
            const t = try g.transpose(normed, &.{ 0, 2, 1, 3 });
            const roped = if (which == 2 or c.rd == 0) t else if (offs) |o|
                try g.ropeEach(t, @intCast(c.rd), BASE, o)
            else
                try g.rope(t, @intCast(c.rd), BASE, self.offset);
            outs[which] = if (c.scaled) try g.mul(roped, x[5]) else roped;
        }
        return self.rig.bytesOf(outs[0..parts]);
    }

    /// The shipped wrapper on the same inputs.
    fn wrapper(self: *QkRope) ![]const u8 {
        const c = self.cfg;
        const d = self.dims(self.shape);
        const x = self.args;
        const s = self.rig.stream();
        const none = mlx.mlx_array{ .ctx = null };
        if (!c.wide) {
            const got = (try qk.fusedQkNormRope(s, x[0], x[1], x[2], x[3], x[4], if (c.scaled) x[5] else null, x[6], @intCast(d.hq), @intCast(d.hk), @intCast(c.rd))) orelse return error.Declined;
            defer for (got) |o| {
                _ = mlx.mlx_array_free(o);
            };
            return self.rig.bytesOf(&got);
        }
        if (c.hd == 128) {
            const got = (try qk.fusedQkNormRope128Wide(s, x[0], x[1], x[2], x[3], x[4], if (c.scaled) x[5] else null, x[6], @intCast(d.hq), @intCast(d.hk), @intCast(d.seq), @intCast(c.rd))) orelse return error.Declined;
            defer for (got) |o| {
                _ = mlx.mlx_array_free(o);
            };
            return self.rig.bytesOf(&got);
        }
        const with_v = d.hv > 0;
        const got = (try qk.fusedQkNormRope256(s, x[0], x[1], if (with_v) x[2] else none, if (c.norm) x[3] else none, if (c.norm) x[4] else none, if (with_v) x[5] else none, x[6], x[7], @intCast(d.hq), @intCast(d.hk), @intCast(d.seq), @intCast(c.rd))) orelse return error.Declined;
        defer for (got) |o| if (o.ctx != null) {
            _ = mlx.mlx_array_free(o);
        };
        return self.rig.bytesOf(if (with_v) got[0..3] else got[0..2]);
    }
};

fn headDim(shape: Shape) usize {
    return shape.k;
}

fn qkSpec(comptime name: []const u8, cfg: Config, served: []const Shape) spec.Spec {
    const norm_mids: f64 = if (cfg.norm) 2 else 0;
    return .{
        .name = name,
        .accum = if (cfg.norm) .f32 else .none,
        .depth = headDim,
        // The mean, + eps, rsqrt (2), the product with the row; the rotation's two products and its add.
        .ops = 8,
        // T(x * inv) and the weight product; the rotation's own rounding before an mscale multiply.
        .mids = norm_mids + @as(f64, if (cfg.scaled) 1 else 0),
        .out = host.elemOf(cfg.dt),
        .replaces = if (cfg.scaled) "rms_norm -> transpose -> rope -> mscale multiply" else if (cfg.rd == 0) "rms_norm -> transpose" else if (cfg.norm) "rms_norm -> transpose -> rope" else "transpose -> rope",
        .served = served,
        // A 128- or 256-term sum of squares: summed in bf16 it stays near the bf16 output's own rounding.
        // fp16 sums overflow (the output reads 0); the bound's mid roundings cap a bf16 output's margin at 85x.
        .sums = .{ .f16 = if (cfg.dt == .bfloat16) 50 else 100, .bf16 = 0, .why = "positive squares: a bf16 sum stays near the output's rounding" },
    };
}

/// hd 128: rows = q heads.
fn heads(comptime list: []const usize) []const Shape {
    comptime var out: [list.len]Shape = undefined;
    inline for (list, 0..) |r, i| out[i] = .{ .rows = r, .n = 1, .k = 128 };
    const final = out;
    return &final;
}

/// hd 256: rows = positions.
fn positions(comptime list: []const usize) []const Shape {
    comptime var out: [list.len]Shape = undefined;
    inline for (list, 0..) |r, i| out[i] = .{ .rows = r, .n = 1, .k = 256 };
    const final = out;
    return &final;
}

/// hd 256 batched: `{ batch, seq }` pairs mapped to `{ rows = seq, n = batch, k = 256 }`.
fn batched256(comptime list: []const [2]usize) []const Shape {
    comptime var out: [list.len]Shape = undefined;
    inline for (list, 0..) |bs, i| out[i] = .{ .rows = bs[1], .n = bs[0], .k = 256 };
    const final = out;
    return &final;
}

/// hd 128 multi-row: rows = positions.
fn positions128(comptime list: []const usize) []const Shape {
    comptime var out: [list.len]Shape = undefined;
    inline for (list, 0..) |r, i| out[i] = .{ .rows = r, .n = 1, .k = 128 };
    const final = out;
    return &final;
}

const qwen_rd32 = Config{ .wide = false, .hk = 2, .rd = 32 };
const laguna_yarn = Config{ .wide = false, .hk = 4, .rd = 64, .scaled = true };
const sliding_rd128 = Config{ .wide = false, .hk = 2, .rd = 128 };
const nope_rd0 = Config{ .wide = false, .hk = 4, .rd = 0 };
const qwen35_bf16 = Config{ .wide = true, .hd = 256, .hq = 24, .hk = 4, .rd = 64 };
const qwen35_f16 = Config{ .wide = true, .hd = 256, .dt = .float16, .hq = 24, .hk = 4, .rd = 64 };
const gemma_v_rd256 = Config{ .wide = true, .hd = 256, .hq = 8, .hk = 2, .hv = 2, .rd = 256 };
const gemma_v_rd64 = Config{ .wide = true, .hd = 256, .hq = 8, .hk = 2, .hv = 2, .rd = 64 };
const spark_rope_only = Config{ .wide = true, .hd = 256, .hq = 16, .hk = 4, .rd = 256, .norm = false };
const qwen3_w128 = Config{ .wide = true, .hd = 128, .hq = 32, .hk = 8, .rd = 128 };
const qwen3_w128_yarn = Config{ .wide = true, .hd = 128, .hq = 32, .hk = 8, .rd = 64, .scaled = true };

const registrations = .{
    .{ "qk_norm_rope bf16 (rd 32)", qwen_rd32, heads(&.{ 8, 16 }), launch128(832) },
    .{ "qk_norm_rope bf16 (rd 64, YaRN mscale)", laguna_yarn, heads(&.{ 32, 8 }), launch128(928) },
    .{ "qk_norm_rope bf16 (rd 128)", sliding_rd128, heads(&.{ 8, 32 }), launch128(832) },
    .{ "qk_norm_rope bf16 (rd 0, NoPE)", nope_rd0, heads(&.{ 32, 4 }), launch128(1024) },
    .{ "qk_norm_rope_256 bf16 (24q/4kv, rd 64)", qwen35_bf16, positions(&.{ 1, 3, 8, 16, 32 }), launch256(1024) },
    .{ "qk_norm_rope_256 bf16 batched (24q/4kv, rd 64)", qwen35_bf16, batched256(&.{ .{ 16, 1 }, .{ 4, 2 } }), launch256(1024) },
    .{ "qk_norm_rope_256 f16 (24q/4kv, rd 64)", qwen35_f16, positions(&.{ 1, 9, 32 }), launch256(1024) },
    .{ "qk_norm_rope_256 bf16 (8q/2kv + v, rd 256)", gemma_v_rd256, positions(&.{1}), launch256(1024) },
    .{ "qk_norm_rope_256 bf16 (8q/2kv + v, rd 64)", gemma_v_rd64, positions(&.{1}), launch256(1024) },
    .{ "qk_norm_rope_256 bf16 (rope only, rd 256)", spark_rope_only, positions(&.{1}), launch256(1024) },
    .{ "qk_norm_rope_128w bf16 (32q/8kv, rd 128)", qwen3_w128, positions128(&.{ 1, 4, 16, 32 }), launch128w(832) },
    .{ "qk_norm_rope_128w bf16 (32q/8kv, rd 64, YaRN mscale)", qwen3_w128_yarn, positions128(&.{ 1, 8, 32 }), launch128w(928) },
};

// ── DINOv3: rotate-half RoPE on the patch tokens + heads-major layout ──

const dinov3_launch: metal.Launch = .{ .name = "msv_dinov3_rope", .inputs = &.{ "X", "COS", "SIN" }, .outputs = &.{"O"}, .source = dinov3.ROPE_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// x [L, H*D] token-major, cos and sin [L - P, D] -> [1, H, L, D]: `rows` L, `n` H, `k` D; P = 5 (CLS + 4 registers).
const Dinov3Rope = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &dinov3_launch,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    arena: std.heap.ArenaAllocator,
    x: []f64 = &.{},
    cos: []f64 = &.{},
    sin: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    const P = 5;

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) Dinov3Rope {
        return .{ .rig = metal.Rig.init(a), .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *Dinov3Rope) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Dinov3Rope, shape: Shape) ?metal.Geometry {
        if (shape.rows < P or shape.n == 0 or shape.k == 0 or shape.k % 2 != 0) return null;
        const pairs: c_int = @intCast(shape.n * shape.k / 2);
        var g = metal.Geometry{ .grid = .{ pairs, @intCast(shape.rows), 1 }, .tg = .{ @min(pairs, 256), 1, 1 } };
        g.out(&.{ 1, @intCast(shape.n), @intCast(shape.rows), @intCast(shape.k) }, self.dt);
        g.dtype("T", self.dt);
        g.int("H", shape.n);
        g.int("D", shape.k);
        g.int("P", P);
        return g;
    }

    pub fn prepare(self: *Dinov3Rope, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = shape.n * shape.k;
        const table = (shape.rows - P) * shape.k;
        self.x = try host.uniform(a, rng, shape.rows * width, -4, 4, self.dt);
        self.cos = try host.uniform(a, rng, table, -1, 1, self.dt);
        self.sin = try host.uniform(a, rng, table, -1, 1, self.dt);
        if (fill == .nonfinite) host.plant(self.x, shape.rows, width);
        self.rig.reset();
        const tab = [_]c_int{ @intCast(shape.rows - P), @intCast(shape.k) };
        self.args = .{
            try self.rig.input(self.dt, &.{ @intCast(shape.rows), @intCast(width) }, self.x),
            try self.rig.input(self.dt, &tab, self.cos),
            try self.rig.input(self.dt, &tab, self.sin),
        };
        return true;
    }

    pub fn run(self: *Dinov3Rope) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Dinov3Rope) usize {
        return self.shape.rows * self.shape.n * self.shape.k;
    }

    /// Prefix tokens as they are; each product rounded to T, the sum exact.
    pub fn reference(self: *const Dinov3Rope, want: []f64, mag: []f64) !void {
        const e = host.elemOf(self.dt);
        const n = self.shape.n;
        const d = self.shape.k;
        const half = d / 2;
        for (0..self.shape.rows) |r| for (0..n) |h| for (0..d) |j| {
            const at = (h * self.shape.rows + r) * d + j;
            const x = self.x[r * n * d + h * d + j];
            if (r < P) {
                want[at] = x;
                mag[at] = @abs(x);
                continue;
            }
            const partner = self.x[r * n * d + h * d + (j + half) % d];
            const t = (r - P) * d + j;
            const a = spec.roundTo(e, x * self.cos[t]);
            const b = spec.roundTo(e, (if (j < half) -partner else partner) * self.sin[t]);
            want[at] = a + b;
            mag[at] = @max(@abs(a), @abs(b));
        };
    }

    /// DINOv3's chain: reshape, transpose to heads, then `Encoder.rope`.
    pub fn replaced(self: *Dinov3Rope) ![]const u8 {
        var sc = scope_mod.Scope.init(self.rig.a, self.rig.stream());
        defer sc.deinit();
        const n = self.shape.n;
        const enc: dinov3.Encoder = .{ .gpa = self.rig.a, .cfg = .{ .hidden = n * self.shape.k, .heads = n, .layers = 0, .mlp = 0, .patch = 16, .registers = P - 1, .rope_theta = 100, .eps = 1e-5 }, .w = undefined, .cls = undefined, .registers = undefined, .patch_w = undefined, .patch_b = undefined, .layers = &.{} };
        const x = try sc.transpose(try sc.reshape(self.args[0], &.{ 1, @intCast(self.shape.rows), @intCast(n), @intCast(self.shape.k) }), &.{ 0, 2, 1, 3 });
        return self.rig.bytesOf(&.{try enc.rope(&sc, x, self.args[1], self.args[2])});
    }

    /// The shipped wrapper on the same inputs.
    fn wrapper(self: *Dinov3Rope) ![]const u8 {
        var sc = scope_mod.Scope.init(self.rig.a, self.rig.stream());
        defer sc.deinit();
        const y = try sc.reshape(self.args[0], &.{ 1, @intCast(self.shape.rows), @intCast(self.shape.n * self.shape.k) });
        const got = (try dinov3.ropeHeads(y, self.args[1], self.args[2], @intCast(self.shape.n), P, self.rig.stream())) orelse return error.Declined;
        return self.rig.bytesOf(&.{try sc.keep(got)});
    }
};

fn noDepth(_: Shape) usize {
    return 0;
}

fn dinov3Spec(comptime name: []const u8, dt: mlx.mlx_dtype, served: []const Shape) spec.Spec {
    return .{
        .name = name,
        .accum = .none,
        .depth = noDepth,
        // The rotation's two products and its add.
        .ops = 3,
        .mids = 2,
        .out = host.elemOf(dt),
        .replaces = "transpose -> rotate-half rope (patch tokens)",
        .tiles = .{ .{ .size = 5, .min = 5 }, .{}, .{ .size = 2, .step = 2, .min = 2 } },
        .served = served,
    };
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    inline for (registrations) |r| {
        const l = &struct {
            const launch = r[3];
        }.launch;
        try set.add(QkRope, .init(a, l, r[1]), qkSpec(r[0], r[1], r[2]), null);
    }
    // Idol's ViT-H+ in bf16 (20 heads); TRELLIS.2's ViT-L in f32 (16 heads).
    try set.add(Dinov3Rope, .init(a, .bfloat16), dinov3Spec("dinov3_rope bf16 (rotate-half, heads-major)", .bfloat16, &.{ .{ .rows = 69, .n = 20, .k = 64 }, .{ .rows = 21, .n = 2, .k = 16 } }), null);
    try set.add(Dinov3Rope, .init(a, .float32), dinov3Spec("dinov3_rope f32 (rotate-half, heads-major)", .float32, &.{ .{ .rows = 69, .n = 16, .k = 64 }, .{ .rows = 21, .n = 2, .k = 16 } }), null);
}

// ── tests ──

test "kernel contract rope: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    qk.qk_fused_override = true;
    defer qk.qk_fused_override = null;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    for (set.kernels.items) |k| {
        if (std.mem.startsWith(u8, k.spec.name, "dinov3_rope")) {
            const t: *Dinov3Rope = @ptrCast(@alignCast(k.ctx));
            try std.testing.expect(try t.prepare(k.spec.served[0], .random, 7));
            try t.run();
            const ours = try a.dupe(u8, t.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
            continue;
        }
        const t: *QkRope = @ptrCast(@alignCast(k.ctx));
        try std.testing.expect(try t.prepare(k.spec.served[0], .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = try t.wrapper();
        if (!std.mem.eql(u8, ours, theirs)) std.debug.print("{s}: the declared launch differs from the wrapper's\n", .{k.spec.name});
        try std.testing.expectEqualSlices(u8, theirs, ours);
    }
}

test "kernel contract rope: qk_norm_rope_256 batched grid.y matches float64 reference and composed chain" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    qk.qk_fused_override = true;
    defer qk.qk_fused_override = null;
    const launch = launch256(1024);
    const shapes = batched256(&.{ .{ 16, 1 }, .{ 4, 2 } });
    const sp = qkSpec("qk_norm_rope_256 bf16 batched (24q/4kv, rd 64)", qwen35_bf16, shapes);
    var t = QkRope.init(a, &launch, qwen35_bf16);
    defer t.deinit();
    for (shapes, 0..) |shape, si| {
        try std.testing.expect(try t.prepare(shape, .random, 0xB256 + @as(u64, @intCast(si))));
        try t.run();
        const out = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(out);
        try std.testing.expectEqualSlices(u8, try t.replaced(), out);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), out);
    }
    var set = kc.Set.init(a);
    defer set.deinit();
    try set.add(QkRope, QkRope.init(a, &launch, qwen35_bf16), sp, null);
    for ([_]kc.gates.Gate{ .nonfinite, .repeat, .shapes, .sums }) |gate| {
        const v = try kc.gates.one(a, gate, set.kernels.items[0], 0xB256);
        try std.testing.expectEqual(kc.gates.Verdict.pass, v);
    }
}
