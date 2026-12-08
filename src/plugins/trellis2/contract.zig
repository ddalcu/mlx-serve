//! TRELLIS.2's kernel contract: bias + per-head QK norm + RoPE + heads-major split, bias + GELU. Listed in
//! `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const k = @import("kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const HEAD_EPS: f32 = 1e-12;

fn depth128(_: Shape) usize {
    return 128;
}

fn depth3(_: Shape) usize {
    return 3;
}

/// A host value of the kind the kernels read: bf16 numbers in `[lo, hi)`, or small integers under `.stress`.
fn fillBf16(rng: std.Random, out: []f64, lo: f64, hi: f64, fill: spec.Fill) void {
    for (out) |*v| v.* = if (fill == .stress)
        @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2)
    else
        spec.roundTo(.bf16, lo + rng.float(f64) * (hi - lo));
}

/// Plants a NaN, a +Inf and a -Inf at known positions of `v` for the non-finite gate.
fn plant(v: []f64, fill: spec.Fill) void {
    if (fill != .nonfinite) return;
    v[0] = std.math.nan(f64);
    v[v.len / 3] = std.math.inf(f64);
    v[v.len / 2 + 1] = -std.math.inf(f64);
}

// ── qkv_heads ────────────────────────────────────────────────────────────────

const qkv_launch = metal.Launch{
    .name = "msv_t2_qkv_heads",
    .inputs = &.{ "y", "bias", "gq", "gk", "cs", "sn", "eps" },
    .outputs = &.{ "q", "k", "vo" },
    .source = k.QKV_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const QkvHeads = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    h: c_int,
    kv: c_int,
    rope: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    y: []f64 = &.{},
    bias: []f64 = &.{},
    gq: []f64 = &.{},
    cs: []f64 = &.{},
    sn: []f64 = &.{},
    args: [7]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, h: c_int, kv: c_int, rope: bool) QkvHeads {
        return .{ .rig = metal.Rig.init(a), .launch = &qkv_launch, .h = h, .kv = kv, .rope = rope, .arena = .init(a) };
    }

    pub fn deinit(self: *QkvHeads) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn slots(self: *const QkvHeads) usize {
        return @intCast(self.h + 2 * self.kv);
    }

    pub fn geometry(self: *const QkvHeads, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0) return null;
        const l: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ 256 * @divTrunc(self.h + 2 * self.kv + 7, 8), l, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(if (self.h > 0) &.{ 1, self.h, l, 128 } else &.{ 1, 1, 1, 128 }, .bfloat16);
        g.out(if (self.kv > 0) &.{ 1, self.kv, l, 128 } else &.{ 1, 1, 1, 128 }, .bfloat16);
        g.out(if (self.kv > 0) &.{ 1, self.kv, l, 128 } else &.{ 1, 1, 1, 128 }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", self.h);
        g.int("KV", self.kv);
        g.flag("ROPE", self.rope);
        g.dtype("W", .bfloat16);
        if (self.h == 0) g.unread |= 1;
        if (self.kv == 0) g.unread |= 6;
        return g;
    }

    pub fn prepare(self: *QkvHeads, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const l = shape.rows;
        const nt = self.slots() * 128;
        const heads: usize = @intCast(@max(self.h, self.kv));
        self.y = try a.alloc(f64, l * nt);
        self.bias = try a.alloc(f64, nt);
        self.gq = try a.alloc(f64, heads * 128);
        self.cs = try a.alloc(f64, l * 128);
        self.sn = try a.alloc(f64, l * 128);
        fillBf16(rng, self.y, -2, 2, fill);
        fillBf16(rng, self.bias, -0.5, 0.5, fill);
        fillBf16(rng, self.gq, 0.5, 1.5, fill);
        for (0..l) |t| for (0..64) |p| {
            const ang = rng.float(f64) * 6.28;
            const c = spec.roundTo(.f32, @cos(ang));
            const s = spec.roundTo(.f32, @sin(ang));
            self.cs[t * 128 + 2 * p] = c;
            self.cs[t * 128 + 2 * p + 1] = c;
            self.sn[t * 128 + 2 * p] = -s;
            self.sn[t * 128 + 2 * p + 1] = s;
        };
        plant(self.y, fill);
        const rig = &self.rig;
        rig.reset();
        const lc: c_int = @intCast(l);
        const ntc: c_int = @intCast(nt);
        const hc: c_int = @intCast(heads);
        self.args[0] = try rig.input(.bfloat16, &.{ lc, ntc }, self.y);
        self.args[1] = try rig.input(.bfloat16, &.{ntc}, self.bias);
        self.args[2] = try rig.input(.bfloat16, &.{ hc, 128 }, self.gq);
        self.args[3] = self.args[2];
        if (self.rope) {
            self.args[4] = try rig.input(.float32, &.{ lc, 1, 128 }, self.cs);
            self.args[5] = try rig.input(.float32, &.{ lc, 1, 128 }, self.sn);
        } else {
            self.args[4] = self.args[2];
            self.args[5] = self.args[2];
        }
        self.args[6] = try rig.scalar(HEAD_EPS);
        return true;
    }

    pub fn run(self: *QkvHeads) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const QkvHeads) usize {
        const l = self.shape.rows;
        return (@as(usize, @intCast(self.h)) + 2 * @as(usize, @intCast(self.kv))) * l * 128;
    }

    fn eval(self: *const QkvHeads, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const l = self.shape.rows;
        const hu: usize = @intCast(self.h);
        const kvu: usize = @intCast(self.kv);
        const nt = self.slots() * 128;
        var v: [128]f64 = undefined;
        var sq: [128]f64 = undefined;
        var n: [128]f64 = undefined;
        for (0..l) |t| for (0..hu + 2 * kvu) |slot| {
            const col = slot * 128;
            for (0..128) |d| v[d] = spec.roundTo(.bf16, self.y[t * nt + col + d] + self.bias[col + d]);
            const is_q = slot < hu;
            const is_k = !is_q and slot < hu + kvu;
            const head = if (is_q) slot else if (is_k) slot - hu else slot - hu - kvu;
            // outputs in order q, k, v: the ones this instance writes, packed
            const base: usize = if (is_q) 0 else if (is_k) hu * l * 128 else (hu + kvu) * l * 128;
            const dst = base + (head * l + t) * 128;
            if (!is_q and !is_k) {
                for (0..128) |d| {
                    want[dst + d] = v[d];
                    if (mag) |m| m[dst + d] = @abs(v[d]);
                }
                continue;
            }
            for (0..128) |d| sq[d] = v[d] * v[d];
            const ss = if (acc) |ac| spec.sumIn(ac, order, &sq) else blk: {
                var s: f64 = 0;
                for (sq) |x| s += x;
                break :blk s;
            };
            const inv = 1.0 / @sqrt(ss / 128.0 + @as(f64, HEAD_EPS));
            for (0..128) |d| n[d] = v[d] * inv * self.gq[head * 128 + d];
            for (0..128) |d| {
                if (!self.rope) {
                    want[dst + d] = n[d];
                    if (mag) |m| m[dst + d] = @abs(n[d]);
                    continue;
                }
                const pair = d ^ 1;
                want[dst + d] = n[d] * self.cs[t * 128 + d] + n[pair] * self.sn[t * 128 + d];
                if (mag) |m| m[dst + d] = @abs(n[d] * self.cs[t * 128 + d]) + @abs(n[pair] * self.sn[t * 128 + d]);
            }
        };
    }

    pub fn reference(self: *const QkvHeads, want: []f64, mag: []f64) !void {
        self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const QkvHeads, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.eval(out, null, acc, order);
    }
};

// ── bias_gelu ────────────────────────────────────────────────────────────────

const bias_gelu_launch = metal.Launch{
    .name = "msv_t2_bias_gelu",
    .inputs = &.{ "y", "b" },
    .outputs = &.{"o"},
    .source = k.BIAS_GELU_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const BiasGelu = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    y: []f64 = &.{},
    b: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) BiasGelu {
        return .{ .rig = metal.Rig.init(a), .launch = &bias_gelu_launch, .arena = .init(a) };
    }

    pub fn deinit(self: *BiasGelu) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const BiasGelu, shape: Shape) ?metal.Geometry {
        _ = self;
        if (shape.rows == 0 or shape.n % 4 != 0) return null;
        const n4: c_int = @intCast(shape.rows * shape.n / 4);
        var g = metal.Geometry{ .grid = .{ @divTrunc(n4 + 255, 256) * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ @intCast(shape.rows), @intCast(shape.n) }, .bfloat16);
        g.dtype("T", .bfloat16);
        return g;
    }

    pub fn prepare(self: *BiasGelu, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.y = try a.alloc(f64, shape.rows * shape.n);
        self.b = try a.alloc(f64, shape.n);
        fillBf16(rng, self.y, -5, 5, fill);
        fillBf16(rng, self.b, -1, 1, fill);
        plant(self.y, fill);
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.n) }, self.y);
        self.args[1] = try rig.input(.bfloat16, &.{@intCast(shape.n)}, self.b);
        return true;
    }

    pub fn run(self: *BiasGelu) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const BiasGelu) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *const BiasGelu, want: []f64, mag: []f64) !void {
        const n = self.shape.n;
        for (self.y, 0..) |y, i| {
            const v = y + self.b[i % n];
            const u = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            want[i] = 0.5 * v * (1.0 + std.math.tanh(u));
            mag[i] = @abs(v) * (1.0 + 0.05 * v * v);
        }
    }

    pub fn simulate(self: *const BiasGelu, _: spec.Accum, _: spec.Order, out: []f64) !void {
        const mag = try self.rig.a.alloc(f64, out.len);
        defer self.rig.a.free(mag);
        try self.reference(out, mag);
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const norm_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16 output rounding hides fp16/bf16 rsqrt variance; stress inputs verify fp32 sum within float64 bound" };
    const add_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .why = "a three-term elementwise chain: the output's bf16 rounding hides the accumulator's width" };
    const row_shapes = [_]Shape{ .{ .rows = 1029, .n = 4608, .k = 128 }, .{ .rows = 4096, .n = 4608, .k = 128 } };
    try set.add(QkvHeads, .init(a, 12, 12, true), .{
        .name = "trellis2 qkv_heads bf16 (self attention: bias, QK norm, RoPE)",
        .accum = .f32,
        .depth = depth128,
        .ops = 12,
        .mids = 1,
        .out = .bf16,
        .served = &row_shapes,
        .sums = norm_sums,
    }, null);
    try set.add(QkvHeads, .init(a, 12, 0, false), .{
        .name = "trellis2 qkv_heads bf16 (cross attention q: bias, QK norm)",
        .accum = .f32,
        .depth = depth128,
        .ops = 6,
        .mids = 1,
        .out = .bf16,
        .served = &.{ .{ .rows = 1029, .n = 1536, .k = 128 }, .{ .rows = 4096, .n = 1536, .k = 128 } },
        .sums = norm_sums,
    }, null);
    try set.add(QkvHeads, .init(a, 0, 12, false), .{
        .name = "trellis2 qkv_heads bf16 (cross attention k, v: bias, K norm)",
        .accum = .f32,
        .depth = depth128,
        .ops = 6,
        .mids = 1,
        .out = .bf16,
        .served = &.{ .{ .rows = 1029, .n = 3072, .k = 128 }, .{ .rows = 1374, .n = 3072, .k = 128 } },
        .sums = norm_sums,
    }, null);
    try set.add(BiasGelu, .init(a), .{
        .name = "trellis2 bias_gelu bf16 (gelu_tanh(y + bias))",
        .accum = .f32,
        .depth = depth3,
        .ops = 8,
        .out = .bf16,
        .served = &.{ .{ .rows = 1029, .n = 8192, .k = 1 }, .{ .rows = 4096, .n = 8192, .k = 1 } },
        .sums = add_sums,
    }, null);
}

test "kernel contract trellis2: declared launches match the wrappers byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    {
        var t = QkvHeads.init(a, 12, 12, true);
        defer t.deinit();
        try std.testing.expect(try t.prepare(.{ .rows = 37, .n = 4608, .k = 128 }, .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.qkvHeads(t.args[0], t.args[1], t.args[2], t.args[3], .{ t.args[4], t.args[5] }, 12, 12, HEAD_EPS, t.rig.stream())).?;
        defer for ([_]mlx.mlx_array{ w.q, w.k, w.v }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ w.q, w.k, w.v }), ours);
    }
    {
        var t = BiasGelu.init(a);
        defer t.deinit();
        try std.testing.expect(try t.prepare(.{ .rows = 37, .n = 8192, .k = 1 }, .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.biasGelu(t.args[0], t.args[1], t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(w);
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{w}), ours);
    }
}
