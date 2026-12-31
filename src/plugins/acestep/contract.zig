//! ACE-Step v1.5's kernel contract: the 8 fused Metal kernels (Oobleck VAE snake, snake_res, polyphase conv_t1 overlap;
//! DiT AdaLN, res_norm, QKV norm+RoPE, head_norm, sliding-window FlashAttention). Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const k = @import("kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const EPS: f32 = 1e-6;
const WIN: c_int = 128;

const snake_launch = metal.Launch{ .name = "msv_ace_snake", .inputs = &.{ "x", "log_alpha", "log_beta", "bias" }, .outputs = &.{"y"}, .source = k.SNAKE_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const snake_res_launch = metal.Launch{ .name = "msv_ace_snake_res", .inputs = &.{ "res", "x", "log_alpha", "log_beta", "bias" }, .outputs = &.{ "sum_out", "y" }, .source = k.SNAKE_RES_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const convt1_launch = metal.Launch{ .name = "msv_ace_convt1_overlap", .inputs = &.{ "poly", "bias" }, .outputs = &.{"out"}, .source = k.CONVT1_OVERLAP_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const adaln_launch = metal.Launch{ .name = "msv_ace_dit_adaln", .inputs = &.{ "x", "norm_w", "tbl", "proj", "eps" }, .outputs = &.{"y"}, .source = k.DIT_ADALN_SOURCE, .tg_bytes = 32, .m1 = 1024, .m2 = 1024 };
const res_norm_launch = metal.Launch{ .name = "msv_ace_dit_res_norm", .inputs = &.{ "h", "x", "norm_w", "gate_tbl", "mod_tbl", "proj", "eps" }, .outputs = &.{ "h_out", "y" }, .source = k.DIT_RES_NORM_SOURCE, .tg_bytes = 32, .m1 = 1024, .m2 = 1024 };
const qkv_rope_launch = metal.Launch{ .name = "msv_ace_dit_qkv_rope", .inputs = &.{ "y", "qn", "kn", "inv_freq", "eps" }, .outputs = &.{ "q", "k", "vo" }, .source = k.DIT_QKV_ROPE_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const head_norm_launch = metal.Launch{ .name = "msv_ace_dit_head_norm", .inputs = &.{ "y", "qn", "eps" }, .outputs = &.{"q"}, .source = k.DIT_HEAD_NORM_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const sliding_launch = metal.Launch{ .name = "msv_ace_sliding_attn", .inputs = &.{ "q", "k", "v", "scale" }, .outputs = &.{"out"}, .source = k.SLIDING_ATTN_SOURCE, .tg_bytes = 32 * 136 * 2, .m1 = 1024, .m2 = 1024 };

fn elemOf(dt: mlx.mlx_dtype) spec.Elem {
    return switch (dt) {
        .float32 => .f32,
        .float16 => .f16,
        else => .bf16,
    };
}

fn sumF64(xs: []const f64) f64 {
    var s: f64 = 0;
    for (xs) |v| s += v;
    return s;
}

fn depthConst1(_: Shape) usize {
    return 1;
}
fn depthConst2(_: Shape) usize {
    return 2;
}
fn depthK(s: Shape) usize {
    return s.k;
}
fn depth128(_: Shape) usize {
    return 128;
}
fn depthSlide(s: Shape) usize {
    return @min(s.rows, @as(usize, @intCast(2 * WIN + 1)));
}

// ── 1 & 2. Oobleck VAE Snake (plain / bias / residual+bias) ──

const Snake = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    has_res: bool,
    has_bias: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    res: []f64 = &.{},
    x: []f64 = &.{},
    la: []f64 = &.{},
    lb: []f64 = &.{},
    bias: []f64 = &.{},
    args: [5]mlx.mlx_array = undefined,
    n_args: usize = 0,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch, dt: mlx.mlx_dtype, has_res: bool, has_bias: bool) Snake {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .dt = dt, .has_res = has_res, .has_bias = has_bias, .arena = .init(a) };
    }

    pub fn deinit(self: *Snake) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Snake, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return null;
        const l: c_int = @intCast(shape.rows);
        const c: c_int = @intCast(shape.n);
        const c4 = @divExact(c, 4);
        const ty = @divTrunc(l + k.SNAKE_TSTEP - 1, k.SNAKE_TSTEP);
        const tg = k.snakeTg(c4);
        var g = metal.Geometry{
            .grid = .{ @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0], @divTrunc(ty + tg[1] - 1, tg[1]) * tg[1], 1 },
            .tg = .{ tg[0], tg[1], 1 },
        };
        if (self.has_res) g.out(&.{ 1, l, c }, self.dt);
        g.out(&.{ 1, l, c }, self.dt);
        g.dtype("T", self.dt);
        g.int("TSTEP", k.SNAKE_TSTEP);
        g.flag("HAS_BIAS", self.has_bias);
        return g;
    }

    pub fn prepare(self: *Snake, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const el = elemOf(self.dt);
        const n = shape.rows * shape.n;
        self.x = try a.alloc(f64, n);
        self.la = try a.alloc(f64, shape.n);
        self.lb = try a.alloc(f64, shape.n);
        self.bias = try a.alloc(f64, shape.n);
        if (self.has_res) self.res = try a.alloc(f64, n);
        for (self.x) |*v| v.* = spec.roundTo(el, rng.float(f64) * 4 - 2);
        if (self.has_res) for (self.res) |*v| {
            v.* = spec.roundTo(el, rng.float(f64) * 4 - 2);
        };
        for (self.la) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 0.6 - 0.3);
        for (self.lb) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 0.6 - 0.3);
        for (self.bias) |*v| v.* = spec.roundTo(el, rng.float(f64) - 0.5);
        if (fill == .nonfinite) {
            self.x[0] = std.math.nan(f64);
            self.x[1] = std.math.inf(f64);
            self.x[2] = -std.math.inf(f64);
            if (self.has_res) {
                self.res[1] = -std.math.inf(f64);
            }
        }
        const rig = &self.rig;
        rig.reset();
        const shp = [_]c_int{ 1, @intCast(shape.rows), @intCast(shape.n) };
        const csh = [_]c_int{@intCast(shape.n)};
        const x_a = try rig.input(self.dt, &shp, self.x);
        const la_a = try rig.input(.float32, &csh, self.la);
        const lb_a = try rig.input(.float32, &csh, self.lb);
        const b_a = if (self.has_bias) try rig.input(self.dt, &csh, self.bias) else x_a;
        if (self.has_res) {
            self.args[0] = try rig.input(self.dt, &shp, self.res);
            self.args[1] = x_a;
            self.args[2] = la_a;
            self.args[3] = lb_a;
            self.args[4] = b_a;
            self.n_args = 5;
        } else {
            self.args[0] = x_a;
            self.args[1] = la_a;
            self.args[2] = lb_a;
            self.args[3] = b_a;
            self.n_args = 4;
        }
        return true;
    }

    pub fn run(self: *Snake) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.n_args]);
    }

    pub fn count(self: *const Snake) usize {
        return self.shape.rows * self.shape.n * (if (self.has_res) @as(usize, 2) else 1);
    }

    pub fn reference(self: *const Snake, want: []f64, mag: []f64) !void {
        const el = elemOf(self.dt);
        const n = self.shape.rows * self.shape.n;
        const c_len = self.shape.n;
        for (0..n) |idx| {
            const c = idx % c_len;
            const ea = @exp(self.la[c]);
            const eb = @exp(self.lb[c]) + 1.0e-9;
            var xf = self.x[idx];
            if (self.has_bias) xf = spec.roundTo(el, xf + self.bias[c]);
            if (self.has_res) {
                const sv = spec.roundTo(el, self.res[idx] + xf);
                want[idx] = sv;
                mag[idx] = @abs(self.res[idx]) + @abs(xf);
                xf = sv;
            }
            const sn = @sin(xf * ea);
            const yf = xf + (sn * sn) / eb;
            const dst = if (self.has_res) n + idx else idx;
            want[dst] = yf;
            mag[dst] = @abs(xf) + (sn * sn) / eb + 1.0;
        }
    }
};

// ── 3. Polyphase ConvTranspose1d Overlap-Add ──

const ConvT1Overlap = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    stride: c_int,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    poly: []f64 = &.{},
    bias: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, stride: c_int) ConvT1Overlap {
        return .{ .rig = metal.Rig.init(a), .launch = &convt1_launch, .stride = stride, .arena = .init(a) };
    }

    pub fn deinit(self: *ConvT1Overlap) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const ConvT1Overlap, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return null;
        const l_in: c_int = @intCast(shape.rows);
        const c: c_int = @intCast(shape.n);
        const l_out = l_in * self.stride;
        const c4 = @divExact(c, 4);
        const tg = k.snakeTg(c4);
        var g = metal.Geometry{
            .grid = .{ @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0], @divTrunc(l_out + tg[1] - 1, tg[1]) * tg[1], 1 },
            .tg = .{ tg[0], tg[1], 1 },
        };
        g.out(&.{ 1, l_out, c }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("STRIDE", self.stride);
        g.flag("HAS_BIAS", true);
        return g;
    }

    pub fn prepare(self: *ConvT1Overlap, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const su: usize = @intCast(self.stride);
        const p_cols = 2 * su * shape.n;
        self.poly = try a.alloc(f64, shape.rows * p_cols);
        self.bias = try a.alloc(f64, shape.n);
        for (self.poly) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        for (self.bias) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) - 0.5);
        if (fill == .nonfinite) {
            self.poly[0] = std.math.nan(f64);
            self.poly[su * shape.n] = std.math.inf(f64);
            self.bias[1] = -std.math.inf(f64);
        }
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(p_cols) }, self.poly);
        self.args[1] = try rig.input(.bfloat16, &.{@intCast(shape.n)}, self.bias);
        return true;
    }

    pub fn run(self: *ConvT1Overlap) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const ConvT1Overlap) usize {
        return self.shape.rows * @as(usize, @intCast(self.stride)) * self.shape.n;
    }

    pub fn reference(self: *const ConvT1Overlap, want: []f64, mag: []f64) !void {
        const su: usize = @intCast(self.stride);
        const half_s = su / 2;
        const c_len = self.shape.n;
        const sb = 2 * su * c_len;
        const l_out = self.shape.rows * su;
        for (0..l_out) |o| {
            const b = o / su;
            const r = o % su;
            for (0..c_len) |c| {
                const t0 = self.poly[b * sb + (r + half_s) * c_len + c];
                const t1: f64 = if (r < half_s)
                    (if (b > 0) self.poly[(b - 1) * sb + (r + su + half_s) * c_len + c] else 0.0)
                else
                    (if (b + 1 < self.shape.rows) self.poly[(b + 1) * sb + (r - half_s) * c_len + c] else 0.0);
                const bv = self.bias[c];
                want[o * c_len + c] = t0 + t1 + bv;
                mag[o * c_len + c] = @abs(t0) + @abs(t1) + @abs(bv);
            }
        }
    }
};

// ── 4 & 5. DiT AdaLN & Residual+Gate+RMSNorm+Mod ──

const DitNorm = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    has_res: bool,
    has_gate: bool,
    has_mod: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    h: []f64 = &.{},
    x: []f64 = &.{},
    nw: []f64 = &.{},
    gtbl: []f64 = &.{},
    mtbl: []f64 = &.{},
    proj: []f64 = &.{},
    args: [7]mlx.mlx_array = undefined,
    n_args: usize = 0,

    fn init(a: std.mem.Allocator, has_res: bool, has_gate: bool, has_mod: bool) DitNorm {
        return .{
            .rig = metal.Rig.init(a),
            .launch = if (has_res) &res_norm_launch else &adaln_launch,
            .has_res = has_res,
            .has_gate = has_gate,
            .has_mod = has_mod,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *DitNorm) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DitNorm, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0 or shape.k % 4 != 0) return null;
        const d: c_int = @intCast(shape.k);
        const rows: c_int = @intCast(shape.rows);
        const nt = k.normTg(d);
        if (nt.max_it > 8) return null;
        var g = metal.Geometry{ .grid = .{ nt.tg, rows, 1 }, .tg = .{ nt.tg, 1, 1 } };
        if (self.has_res) g.out(&.{ 1, rows, d }, .bfloat16);
        g.out(&.{ 1, rows, d }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("TG", nt.tg);
        g.int("MAX_IT", nt.max_it);
        if (self.has_res) {
            g.flag("HAS_GATE", self.has_gate);
            g.int("GATE_SLOT", 2);
        }
        g.flag("HAS_MOD", self.has_mod);
        g.int("SHIFT_SLOT", 0);
        g.int("SCALE_SLOT", 1);
        return g;
    }

    pub fn prepare(self: *DitNorm, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows * shape.k;
        self.x = try a.alloc(f64, n);
        self.nw = try a.alloc(f64, shape.k);
        self.gtbl = try a.alloc(f64, 6 * shape.k);
        self.mtbl = try a.alloc(f64, 6 * shape.k);
        self.proj = try a.alloc(f64, 6 * shape.k);
        if (self.has_res) self.h = try a.alloc(f64, n);
        for (self.x) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        if (self.has_res) for (self.h) |*v| {
            v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        };
        for (self.nw) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        for (self.gtbl) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) - 0.5);
        for (self.mtbl) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) - 0.5);
        for (self.proj) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) - 0.5);
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.x[0] = std.math.nan(f64);
                if (shape.rows > 1) self.x[shape.k] = std.math.inf(f64);
                if (shape.rows > 2) self.x[2 * shape.k] = -std.math.inf(f64);
            },
            .stress => {
                for (self.x) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
                if (self.has_res) for (self.h) |*v| {
                    v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
                };
            },
        }
        const rig = &self.rig;
        rig.reset();
        const xsh = [_]c_int{ 1, @intCast(shape.rows), @intCast(shape.k) };
        const tsh = [_]c_int{ 1, 6, @intCast(shape.k) };
        const x_a = try rig.input(.bfloat16, &xsh, self.x);
        const nw_a = try rig.input(.bfloat16, &.{@intCast(shape.k)}, self.nw);
        const mt_a = try rig.input(.bfloat16, &tsh, self.mtbl);
        const pr_a = try rig.input(.bfloat16, &tsh, self.proj);
        const ep_a = try rig.scalar(EPS);
        if (self.has_res) {
            self.args[0] = try rig.input(.bfloat16, &xsh, self.h);
            self.args[1] = x_a;
            self.args[2] = nw_a;
            self.args[3] = try rig.input(.bfloat16, &tsh, self.gtbl);
            self.args[4] = mt_a;
            self.args[5] = pr_a;
            self.args[6] = ep_a;
            self.n_args = 7;
        } else {
            self.args[0] = x_a;
            self.args[1] = nw_a;
            self.args[2] = mt_a;
            self.args[3] = pr_a;
            self.args[4] = ep_a;
            self.n_args = 5;
        }
        return true;
    }

    pub fn run(self: *DitNorm) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.n_args]);
    }

    pub fn count(self: *const DitNorm) usize {
        return self.shape.rows * self.shape.k * (if (self.has_res) @as(usize, 2) else 1);
    }

    fn eval(self: *const DitNorm, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.arena.child_allocator;
        const d = self.shape.k;
        const n = self.shape.rows * d;
        const sq = try a.alloc(f64, d);
        defer a.free(sq);
        const vals = try a.alloc(f64, d);
        defer a.free(vals);
        for (0..self.shape.rows) |r| {
            const off = r * d;
            for (0..d) |c| {
                var xv = self.x[off + c];
                if (self.has_res) {
                    if (self.has_gate) {
                        const gt = spec.roundTo(.bf16, self.gtbl[2 * d + c] + self.proj[2 * d + c]);
                        xv = spec.roundTo(.bf16, xv * gt);
                    }
                    const sv = spec.roundTo(.bf16, self.h[off + c] + xv);
                    want[off + c] = sv;
                    if (mag) |m| m[off + c] = @abs(self.h[off + c]) + @abs(xv);
                    vals[c] = sv;
                } else {
                    vals[c] = xv;
                }
                sq[c] = vals[c] * vals[c];
            }
            const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else sumF64(sq);
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(d)) + @as(f64, EPS));
            const dst = if (self.has_res) n + off else off;
            for (0..d) |c| {
                var yv = spec.roundTo(.bf16, vals[c] * inv * self.nw[c]);
                if (self.has_mod) {
                    const sh = spec.roundTo(.bf16, self.mtbl[c] + self.proj[c]);
                    const sc = spec.roundTo(.bf16, self.mtbl[d + c] + self.proj[d + c]);
                    yv = yv * (1.0 + sc) + sh;
                }
                want[dst + c] = yv;
                if (mag) |m| m[dst + c] = @abs(yv) + 1.0;
            }
        }
    }

    pub fn reference(self: *const DitNorm, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DitNorm, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

// ── 6. DiT QKV Norm + Half-Split RoPE ──

const DitQkvRope = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    h: c_int,
    kv: c_int,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    y: []f64 = &.{},
    qn: []f64 = &.{},
    kn: []f64 = &.{},
    freqs: [64]f64 = undefined,
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, h: c_int, kv: c_int) DitQkvRope {
        return .{ .rig = metal.Rig.init(a), .launch = &qkv_rope_launch, .h = h, .kv = kv, .arena = .init(a) };
    }

    pub fn deinit(self: *DitQkvRope) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DitQkvRope, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0) return null;
        const l: c_int = @intCast(shape.rows);
        const slots = self.h + 2 * self.kv;
        var g = metal.Geometry{ .grid = .{ 256 * @divTrunc(slots + 7, 8), l, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, self.h, l, 128 }, .bfloat16);
        g.out(&.{ 1, self.kv, l, 128 }, .bfloat16);
        g.out(&.{ 1, self.kv, l, 128 }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", self.h);
        g.int("KV", self.kv);
        return g;
    }

    pub fn prepare(self: *DitQkvRope, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nt: usize = @intCast((self.h + 2 * self.kv) * 128);
        self.y = try a.alloc(f64, shape.rows * nt);
        self.qn = try a.alloc(f64, 128);
        self.kn = try a.alloc(f64, 128);
        for (self.y) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        for (self.qn) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        for (self.kn) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        for (0..64) |i| {
            const exp_v: f64 = -@as(f64, @floatFromInt(2 * i)) / 128.0;
            self.freqs[i] = spec.roundTo(.f32, std.math.pow(f64, 1_000_000.0, exp_v));
        }
        if (fill == .nonfinite) {
            self.y[0] = std.math.nan(f64);
            self.y[128] = std.math.inf(f64);
            self.y[@as(usize, @intCast(self.h)) * 128] = -std.math.inf(f64);
        } else if (fill == .stress) {
            for (self.y) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
        }
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{ 1, @intCast(shape.rows), @intCast(nt) }, self.y);
        self.args[1] = try rig.input(.bfloat16, &.{128}, self.qn);
        self.args[2] = try rig.input(.bfloat16, &.{128}, self.kn);
        self.args[3] = try rig.input(.float32, &.{64}, &self.freqs);
        self.args[4] = try rig.scalar(EPS);
        return true;
    }

    pub fn run(self: *DitQkvRope) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DitQkvRope) usize {
        return self.shape.rows * @as(usize, @intCast(self.h + 2 * self.kv)) * 128;
    }

    fn eval(self: *const DitQkvRope, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const l = self.shape.rows;
        const hu: usize = @intCast(self.h);
        const kvu: usize = @intCast(self.kv);
        const nt = (hu + 2 * kvu) * 128;
        const q_off: usize = 0;
        const k_off: usize = hu * l * 128;
        const v_off: usize = (hu + kvu) * l * 128;
        var sq: [128]f64 = undefined;
        for (0..l) |t| {
            for (0..hu + 2 * kvu) |slot| {
                const src = self.y[t * nt + slot * 128 ..][0..128];
                if (slot >= hu + kvu) {
                    const head = slot - hu - kvu;
                    const dst = v_off + (head * l + t) * 128;
                    for (0..128) |d| {
                        want[dst + d] = src[d];
                        if (mag) |m| m[dst + d] = @abs(src[d]);
                    }
                    continue;
                }
                const is_q = slot < hu;
                const head = if (is_q) slot else slot - hu;
                const dst = (if (is_q) q_off else k_off) + (head * l + t) * 128;
                const nw = if (is_q) self.qn else self.kn;
                for (0..128) |d| sq[d] = src[d] * src[d];
                const ss = if (acc) |ac| spec.sumIn(ac, order, &sq) else sumF64(&sq);
                const inv = 1.0 / @sqrt(ss / 128.0 + @as(f64, EPS));
                for (0..64) |i| {
                    const lo = spec.roundTo(.bf16, src[i] * inv * nw[i]);
                    const hi = spec.roundTo(.bf16, src[64 + i] * inv * nw[64 + i]);
                    const ang = @as(f64, @floatFromInt(t)) * self.freqs[i];
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    want[dst + i] = lo * cs - hi * sn;
                    want[dst + 64 + i] = hi * cs + lo * sn;
                    if (mag) |m| {
                        const b = @abs(lo) + @abs(hi) + 1.0;
                        m[dst + i] = b;
                        m[dst + 64 + i] = b;
                    }
                }
            }
        }
    }

    pub fn reference(self: *const DitQkvRope, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DitQkvRope, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

// ── 7. DiT Cross-Attention Head-Split + RMSNorm ──

const DitHeadNorm = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    h: c_int,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    y: []f64 = &.{},
    qn: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, h: c_int) DitHeadNorm {
        return .{ .rig = metal.Rig.init(a), .launch = &head_norm_launch, .h = h, .arena = .init(a) };
    }

    pub fn deinit(self: *DitHeadNorm) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DitHeadNorm, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0) return null;
        const l: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ 256 * @divTrunc(self.h + 7, 8), l, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, self.h, l, 128 }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", self.h);
        return g;
    }

    pub fn prepare(self: *DitHeadNorm, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nt: usize = @intCast(self.h * 128);
        self.y = try a.alloc(f64, shape.rows * nt);
        self.qn = try a.alloc(f64, 128);
        for (self.y) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        for (self.qn) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        if (fill == .nonfinite) {
            self.y[0] = std.math.nan(f64);
            self.y[128] = std.math.inf(f64);
        } else if (fill == .stress) {
            for (self.y) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
        }
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{ 1, @intCast(shape.rows), @intCast(nt) }, self.y);
        self.args[1] = try rig.input(.bfloat16, &.{128}, self.qn);
        self.args[2] = try rig.scalar(EPS);
        return true;
    }

    pub fn run(self: *DitHeadNorm) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DitHeadNorm) usize {
        return self.shape.rows * @as(usize, @intCast(self.h)) * 128;
    }

    fn eval(self: *const DitHeadNorm, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const l = self.shape.rows;
        const hu: usize = @intCast(self.h);
        const nt = hu * 128;
        var sq: [128]f64 = undefined;
        for (0..l) |t| for (0..hu) |head| {
            const src = self.y[t * nt + head * 128 ..][0..128];
            const dst = (head * l + t) * 128;
            for (0..128) |d| sq[d] = src[d] * src[d];
            const ss = if (acc) |ac| spec.sumIn(ac, order, &sq) else sumF64(&sq);
            const inv = 1.0 / @sqrt(ss / 128.0 + @as(f64, EPS));
            for (0..128) |d| {
                want[dst + d] = src[d] * inv * self.qn[d];
                if (mag) |m| m[dst + d] = @abs(want[dst + d]) + 1.0;
            }
        };
    }

    pub fn reference(self: *const DitHeadNorm, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DitHeadNorm, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

// ── 8. DiT Bidirectional Sliding-Window FlashAttention ──

const SlidingAttn = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    h: c_int,
    kv: c_int,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    kv_k: []f64 = &.{},
    kv_v: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, h: c_int, kv: c_int) SlidingAttn {
        return .{ .rig = metal.Rig.init(a), .launch = &sliding_launch, .h = h, .kv = kv, .arena = .init(a) };
    }

    pub fn deinit(self: *SlidingAttn) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const SlidingAttn, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0) return null;
        const l: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ 128 * @divTrunc(l + 31, 32), self.h, 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ 1, l, self.h * 128 }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", self.h);
        g.int("KV", self.kv);
        g.int("WIN", WIN);
        return g;
    }

    pub fn prepare(self: *SlidingAttn, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hu: usize = @intCast(self.h);
        const kvu: usize = @intCast(self.kv);
        self.q = try a.alloc(f64, hu * shape.rows * 128);
        self.kv_k = try a.alloc(f64, kvu * shape.rows * 128);
        self.kv_v = try a.alloc(f64, kvu * shape.rows * 128);
        for (self.q) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
        for (self.kv_k) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
        for (self.kv_v) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.q[0] = std.math.nan(f64);
                if (shape.rows > 2) self.kv_k[128] = std.math.inf(f64);
                if (shape.rows > 3) self.kv_v[2 * 128] = -std.math.inf(f64);
            },
            .stress => {
                for ([_][]f64{ self.q, self.kv_k, self.kv_v }) |arr| for (arr) |*v| {
                    v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
                };
            },
        }
        const rig = &self.rig;
        rig.reset();
        const l: c_int = @intCast(shape.rows);
        self.args[0] = try rig.input(.bfloat16, &.{ 1, self.h, l, 128 }, self.q);
        self.args[1] = try rig.input(.bfloat16, &.{ 1, self.kv, l, 128 }, self.kv_k);
        self.args[2] = try rig.input(.bfloat16, &.{ 1, self.kv, l, 128 }, self.kv_v);
        self.args[3] = try rig.scalar(@as(f32, (1.0 / @sqrt(128.0)) * std.math.log2e));
        return true;
    }

    pub fn run(self: *SlidingAttn) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SlidingAttn) usize {
        return self.shape.rows * @as(usize, @intCast(self.h)) * 128;
    }

    fn eval(self: *const SlidingAttn, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.arena.child_allocator;
        const l = self.shape.rows;
        const hu: usize = @intCast(self.h);
        const kvu: usize = @intCast(self.kv);
        const gqa = hu / kvu;
        const win: usize = @intCast(WIN);
        const scale: f64 = 1.0 / @sqrt(128.0);
        const max_k = @min(l, 2 * win + 1);
        const sc = try a.alloc(f64, max_k);
        defer a.free(sc);
        const sa = try a.alloc(f64, max_k);
        defer a.free(sa);
        const terms = try a.alloc(f64, @max(max_k, 128));
        defer a.free(terms);
        const g_k = spec.gamma(@floatFromInt(max_k), spec.unit(.f32));
        const g_d = spec.gamma(128.0, spec.unit(.f32));

        for (0..hu) |hi| {
            const kvh = hi / gqa;
            for (0..l) |qi| {
                const k_lo = qi -| win;
                const k_hi = @min(l, qi + win + 1);
                const nk = k_hi - k_lo;
                const q_row = self.q[(hi * l + qi) * 128 ..][0..128];
                var mx = -std.math.inf(f64);
                for (0..nk) |j| {
                    const ki = k_lo + j;
                    const k_row = self.kv_k[(kvh * l + ki) * 128 ..][0..128];
                    var abs_s: f64 = 0;
                    for (0..128) |d| {
                        terms[d] = q_row[d] * k_row[d];
                        abs_s += @abs(terms[d]);
                    }
                    const dot = if (acc) |ac| spec.sumIn(ac, order, terms[0..128]) else sumF64(terms[0..128]);
                    sc[j] = dot * scale;
                    sa[j] = abs_s * scale;
                    mx = @max(mx, sc[j]);
                }
                var lsum: f64 = 0;
                for (0..nk) |j| {
                    sc[j] = @exp(sc[j] - mx);
                    lsum += sc[j];
                }
                const o_off = qi * hu * 128 + hi * 128;
                for (0..128) |d| {
                    var pv_abs: f64 = 0;
                    for (0..nk) |j| {
                        const ki = k_lo + j;
                        const p = spec.roundTo(.bf16, sc[j]);
                        terms[j] = p * self.kv_v[(kvh * l + ki) * 128 + d];
                        pv_abs += @abs(terms[j]);
                    }
                    const o = (if (acc) |ac| spec.sumIn(ac, order, terms[0..nk]) else sumF64(terms[0..nk])) / lsum;
                    want[o_off + d] = o;
                    if (mag) |m| {
                        var spread: f64 = 0;
                        for (0..nk) |j| {
                            const ki = k_lo + j;
                            spread += sc[j] * @abs(self.kv_v[(kvh * l + ki) * 128 + d] - o) * (g_d * sa[j] + 8 * spec.unit(.f32));
                        }
                        // P is rounded to bf16 before P@V, contributing up to unit(bf16) * sum(|P*V|) / lsum even when o cancels near 0.
                        const p_round = spec.unit(.bf16) * (pv_abs / lsum);
                        m[o_off + d] = (4 * g_k * (pv_abs / lsum + @abs(o)) + spread / lsum + p_round) / g_k;
                    }
                }
            }
        }
    }

    pub fn reference(self: *const SlidingAttn, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const SlidingAttn, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const no_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "elementwise / transcendental kernel without long reductions" };
    const norm_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16 output rounding hides fp16/bf16 rsqrt variance; stress inputs verify fp32 sum within float64 bound" };
    const attn_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "softmax exp and bf16 P rounding leave no sum exact; stress inputs verify fp32 sum within float64 bound" };

    try set.add(Snake, .init(a, &snake_launch, .bfloat16, false, true), .{
        .name = "acestep snake_beta_log bf16",
        .accum = .none,
        .depth = depthConst1,
        .ops = 16,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 65, .n = 128, .k = 1 }, .{ .rows = 17, .n = 512, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(Snake, .init(a, &snake_res_launch, .bfloat16, true, true), .{
        .name = "acestep snake_res_beta_log bf16",
        .accum = .none,
        .depth = depthConst2,
        .ops = 16,
        .mids = 2,
        .out = .bf16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 65, .n = 128, .k = 1 }, .{ .rows = 17, .n = 256, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(ConvT1Overlap, .init(a, 10), .{
        .name = "acestep conv_t1_overlap s10 bf16",
        .accum = .none,
        .depth = depthConst2,
        .ops = 4,
        .out = .bf16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 9, .n = 128, .k = 1 }, .{ .rows = 17, .n = 64, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(DitNorm, .init(a, false, false, true), .{
        .name = "acestep dit_adaln bf16",
        .accum = .f32,
        .depth = depthK,
        .ops = 16,
        .mids = 2,
        .out = .bf16,
        .served = &.{ .{ .rows = 17, .n = 1, .k = 2560 }, .{ .rows = 5, .n = 1, .k = 64 } },
        .sums = norm_sums,
    }, null);

    try set.add(DitNorm, .init(a, true, true, true), .{
        .name = "acestep dit_res_norm bf16",
        .accum = .f32,
        .depth = depthK,
        .ops = 16,
        .mids = 3,
        .out = .bf16,
        .served = &.{ .{ .rows = 17, .n = 1, .k = 2560 }, .{ .rows = 5, .n = 1, .k = 64 } },
        .sums = norm_sums,
    }, null);

    try set.add(DitQkvRope, .init(a, 8, 2), .{
        .name = "acestep dit_qkv_rope bf16",
        .accum = .f32,
        .depth = depth128,
        .ops = 24,
        .mids = 1,
        .out = .bf16,
        .served = &.{ .{ .rows = 17, .n = 12, .k = 128 }, .{ .rows = 3, .n = 12, .k = 128 } },
        .sums = norm_sums,
    }, null);

    try set.add(DitHeadNorm, .init(a, 8), .{
        .name = "acestep dit_head_norm bf16",
        .accum = .f32,
        .depth = depth128,
        .ops = 12,
        .out = .bf16,
        .served = &.{ .{ .rows = 17, .n = 8, .k = 128 }, .{ .rows = 3, .n = 8, .k = 128 } },
        .sums = norm_sums,
    }, null);

    try set.add(SlidingAttn, .init(a, 8, 2), .{
        .name = "acestep sliding_attn w128 bf16",
        .accum = .f32,
        .depth = depthSlide,
        .ops = 32,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{ .size = 32, .step = 1, .min = 1 }, .{}, .{} },
        .served = &.{ .{ .rows = 165, .n = 8, .k = 128 }, .{ .rows = 31, .n = 8, .k = 128 } },
        .sums = attn_sums,
    }, null);
}

// ── drift guard: each declared launch matches its shipped wrapper byte for byte ──

const testing = std.testing;

test "kernel contract acestep: gates 1-4 pass on all 8 kernels" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY acestep contract: {d}/{d} kernels pass gates 1-4, {d} problems\n", .{ t.passed, t.kernels, t.problems() });
    try testing.expectEqual(@as(usize, 0), t.problems());
}

test "kernel contract acestep: each declared launch matches its shipped wrapper byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;

    // 1. snake
    {
        var t = Snake.init(a, &snake_launch, .bfloat16, false, true);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 33, .n = 128, .k = 1 }, .random, 1));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.snakeBetaLog(t.args[0], t.args[1], t.args[2], t.args[3], t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{theirs}), ours);
    }
    // 2. snake_res
    {
        var t = Snake.init(a, &snake_res_launch, .bfloat16, true, true);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 33, .n = 128, .k = 1 }, .random, 2));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.snakeResBetaLog(t.args[0], t.args[1], t.args[4], t.args[2], t.args[3], t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs.sum);
        defer _ = mlx.mlx_array_free(theirs.y);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ theirs.sum, theirs.y }), ours);
    }
    // 3. conv_t1_overlap
    {
        var t = ConvT1Overlap.init(a, 10);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 9, .n = 64, .k = 1 }, .random, 3));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.convT1Overlap(t.args[0], t.args[1], 10, 64, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{theirs}), ours);
    }
    // 4. dit_adaln
    {
        var t = DitNorm.init(a, false, false, true);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 17, .n = 1, .k = 2560 }, .random, 4));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.ditAdaLn(t.args[0], t.args[1], t.args[2], t.args[3], EPS, true, 0, 1, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{theirs}), ours);
    }
    // 5. dit_res_norm
    {
        var t = DitNorm.init(a, true, true, true);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 17, .n = 1, .k = 2560 }, .random, 5));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.ditResNorm(t.args[0], t.args[1], t.args[2], t.args[3], t.args[4], t.args[5], EPS, true, 2, true, 0, 1, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs.h);
        defer _ = mlx.mlx_array_free(theirs.y);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ theirs.h, theirs.y }), ours);
    }
    // 6. dit_qkv_rope
    {
        var t = DitQkvRope.init(a, 8, 2);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 17, .n = 12, .k = 128 }, .random, 6));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.ditQkvRope(t.args[0], t.args[1], t.args[2], t.args[3], 8, 2, EPS, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs.q);
        defer _ = mlx.mlx_array_free(theirs.k);
        defer _ = mlx.mlx_array_free(theirs.v);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ theirs.q, theirs.k, theirs.v }), ours);
    }
    // 7. dit_head_norm
    {
        var t = DitHeadNorm.init(a, 8);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 17, .n = 8, .k = 128 }, .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.ditHeadNorm(t.args[0], t.args[1], 8, EPS, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{theirs}), ours);
    }
    // 8. sliding_attn
    {
        var t = SlidingAttn.init(a, 8, 2);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 65, .n = 8, .k = 128 }, .random, 8));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const theirs = (try k.slidingAttn(t.args[0], t.args[1], t.args[2], 1.0 / @sqrt(128.0), WIN, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(theirs);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{theirs}), ours);
    }
}
