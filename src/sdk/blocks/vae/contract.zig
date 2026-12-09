//! The vae area's kernel contract: fused Oobleck `snake_beta_log`, `snake_res_beta_log`, and
//! generalized even+odd polyphase `conv_t1_overlap`. Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const k = @import("oobleck.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const snake_launch = metal.Launch{ .name = "msv_vae_snake", .inputs = &.{ "x", "log_alpha", "log_beta", "bias" }, .outputs = &.{"y"}, .source = k.SNAKE_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const snake_res_launch = metal.Launch{ .name = "msv_vae_snake_res", .inputs = &.{ "res", "x", "log_alpha", "log_beta", "bias" }, .outputs = &.{ "sum_out", "y" }, .source = k.SNAKE_RES_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };
const convt1_launch = metal.Launch{ .name = "msv_vae_convt1_overlap", .inputs = &.{ "poly", "bias" }, .outputs = &.{"out"}, .source = k.CONVT1_OVERLAP_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

fn elemOf(dt: mlx.mlx_dtype) spec.Elem {
    return switch (dt) {
        .float32 => .f32,
        .float16 => .f16,
        else => .bf16,
    };
}

fn depthConst1(_: Shape) usize {
    return 1;
}
fn depthConst4(_: Shape) usize {
    return 4;
}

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
        const n = shape.rows * shape.n;
        const el = elemOf(self.dt);
        self.x = try a.alloc(f64, n);
        self.la = try a.alloc(f64, shape.n);
        self.lb = try a.alloc(f64, shape.n);
        self.bias = try a.alloc(f64, shape.n);
        if (self.has_res) self.res = try a.alloc(f64, n);
        for (self.x) |*v| v.* = spec.roundTo(el, rng.float(f64) * 4 - 2);
        for (self.la) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 0.6 - 0.3);
        for (self.lb) |*v| v.* = spec.roundTo(.f32, rng.float(f64) * 0.6 - 0.3);
        for (self.bias) |*v| v.* = spec.roundTo(el, rng.float(f64) - 0.5);
        if (self.has_res) for (self.res) |*v| {
            v.* = spec.roundTo(el, rng.float(f64) * 4 - 2);
        };
        if (fill == .nonfinite) {
            self.x[0] = std.math.nan(f64);
            if (n > 1) self.x[1] = std.math.inf(f64);
            if (n > 2) self.x[2] = -std.math.inf(f64);
        }
        const rig = &self.rig;
        rig.reset();
        const l: c_int = @intCast(shape.rows);
        const c: c_int = @intCast(shape.n);
        if (self.has_res) {
            self.args[0] = try rig.input(self.dt, &.{ 1, l, c }, self.res);
            self.args[1] = try rig.input(self.dt, &.{ 1, l, c }, self.x);
            self.args[2] = try rig.input(.float32, &.{c}, self.la);
            self.args[3] = try rig.input(.float32, &.{c}, self.lb);
            self.args[4] = if (self.has_bias) try rig.input(self.dt, &.{c}, self.bias) else self.args[1];
            self.n_args = 5;
        } else {
            self.args[0] = try rig.input(self.dt, &.{ 1, l, c }, self.x);
            self.args[1] = try rig.input(.float32, &.{c}, self.la);
            self.args[2] = try rig.input(.float32, &.{c}, self.lb);
            self.args[3] = if (self.has_bias) try rig.input(self.dt, &.{c}, self.bias) else self.args[0];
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

    pub fn simulate(self: *const Snake, _: spec.Accum, _: spec.Order, out: []f64) !void {
        const mag = try self.rig.a.alloc(f64, self.count());
        defer self.rig.a.free(mag);
        try self.reference(out, mag);
    }
};

const ConvT1Overlap = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    stride: c_int,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    poly: []f64 = &.{},
    bias: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, stride: c_int, dt: mlx.mlx_dtype) ConvT1Overlap {
        return .{ .rig = metal.Rig.init(a), .launch = &convt1_launch, .stride = stride, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *ConvT1Overlap) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const ConvT1Overlap, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return null;
        const l_in: c_int = @intCast(shape.rows);
        const c: c_int = @intCast(shape.n);
        const l_out = k.convT1OutLen(l_in, self.stride);
        if (l_out <= 0) return null;
        const c4 = @divExact(c, 4);
        const tg = k.snakeTg(c4);
        var g = metal.Geometry{
            .grid = .{ @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0], @divTrunc(l_out + tg[1] - 1, tg[1]) * tg[1], 1 },
            .tg = .{ tg[0], tg[1], 1 },
        };
        g.out(&.{ 1, l_out, c }, self.dt);
        g.dtype("T", self.dt);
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
        const el = elemOf(self.dt);
        const p_cols = 2 * su * shape.n;
        self.poly = try a.alloc(f64, shape.rows * p_cols);
        self.bias = try a.alloc(f64, shape.n);
        for (self.poly) |*v| v.* = spec.roundTo(el, rng.float(f64) * 4 - 2);
        for (self.bias) |*v| v.* = spec.roundTo(el, rng.float(f64) - 0.5);
        if (fill == .nonfinite) {
            self.poly[0] = std.math.nan(f64);
            self.poly[su * shape.n] = std.math.inf(f64);
            self.bias[1] = -std.math.inf(f64);
        }
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(self.dt, &.{ @intCast(shape.rows), @intCast(p_cols) }, self.poly);
        self.args[1] = try rig.input(self.dt, &.{@intCast(shape.n)}, self.bias);
        return true;
    }

    pub fn run(self: *ConvT1Overlap) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const ConvT1Overlap) usize {
        return @as(usize, @intCast(k.convT1OutLen(@intCast(self.shape.rows), self.stride))) * self.shape.n;
    }

    pub fn reference(self: *const ConvT1Overlap, want: []f64, mag: []f64) !void {
        const su: usize = @intCast(self.stride);
        const pad = (su + 1) / 2;
        const l_in = self.shape.rows;
        const l_out: usize = @intCast(k.convT1OutLen(@intCast(l_in), self.stride));
        const c_len = self.shape.n;
        const stride_b = 2 * su * c_len;
        for (0..l_out) |o| {
            const u = o + pad;
            const q = u / su;
            const m = u - q * su;
            for (0..c_len) |c| {
                var acc: f64 = self.bias[c];
                var ab: f64 = @abs(self.bias[c]);
                if (q < l_in) {
                    const v = self.poly[q * stride_b + m * c_len + c];
                    acc += v;
                    ab += @abs(v);
                }
                if (q > 0) {
                    const v = self.poly[(q - 1) * stride_b + (m + su) * c_len + c];
                    acc += v;
                    ab += @abs(v);
                }
                want[o * c_len + c] = acc;
                mag[o * c_len + c] = ab;
            }
        }
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const no_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "elementwise / transcendental kernel without long reductions" };

    try set.add(Snake, .init(a, &snake_launch, .float16, false, true), .{
        .name = "vae snake_beta_log f16",
        .accum = .none,
        .depth = depthConst1,
        .ops = 16,
        .mids = 1,
        .out = .f16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 65, .n = 128, .k = 1 }, .{ .rows = 17, .n = 64, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(Snake, .init(a, &snake_res_launch, .float16, true, true), .{
        .name = "vae snake_res_beta_log f16",
        .accum = .f32,
        .depth = depthConst4,
        .ops = 16,
        .mids = 2,
        .out = .f16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 65, .n = 128, .k = 1 }, .{ .rows = 17, .n = 64, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(ConvT1Overlap, .init(a, 5, .float16), .{
        .name = "vae conv_t1_overlap s5 f16 (odd stride)",
        .accum = .none,
        .depth = depthConst4,
        .ops = 8,
        .out = .f16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 9, .n = 128, .k = 1 }, .{ .rows = 17, .n = 64, .k = 1 } },
        .sums = no_sums,
    }, null);

    try set.add(ConvT1Overlap, .init(a, 6, .float16), .{
        .name = "vae conv_t1_overlap s6 f16 (even stride)",
        .accum = .none,
        .depth = depthConst4,
        .ops = 8,
        .out = .f16,
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 9, .n = 128, .k = 1 }, .{ .rows = 17, .n = 64, .k = 1 } },
        .sums = no_sums,
    }, null);
}

test "kernel contract vae: declared launches match oobleck wrappers byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const shape: Shape = .{ .rows = 17, .n = 64, .k = 1 };
    {
        var t = Snake.init(a, &snake_launch, .float32, false, true);
        defer t.deinit();
        try std.testing.expect(try t.prepare(shape, .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.snakeBetaLog(t.args[0], t.args[1], t.args[2], t.args[3], t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(w);
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{w}), ours);
    }
    {
        var t = Snake.init(a, &snake_res_launch, .float32, true, true);
        defer t.deinit();
        try std.testing.expect(try t.prepare(shape, .random, 8));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.snakeResBetaLog(t.args[0], t.args[1], t.args[4], t.args[2], t.args[3], t.rig.stream())).?;
        defer {
            _ = mlx.mlx_array_free(w.sum);
            _ = mlx.mlx_array_free(w.y);
        }
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ w.sum, w.y }), ours);
    }
    {
        var t = ConvT1Overlap.init(a, 5, .float32);
        defer t.deinit();
        try std.testing.expect(try t.prepare(shape, .random, 9));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.convT1Overlap(t.args[0], t.args[1], 5, 64, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(w);
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{w}), ours);
    }
}
