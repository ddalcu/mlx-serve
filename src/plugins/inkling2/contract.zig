//! Inkling 2's kernel contract (`kernel_contract/registry.zig` lists it): the kernels with no sum of their own.
//! `gated` is the attention read times its output gate, bit-equal to the cast, multiply, cast it replaces; `state` a
//! visit's conv state after its rows; `relmask` a few rows' additive attention mask; `act` the experts' soft-capped
//! SwiGLU over a prompt's gathered gate and up rows; `relsplit` and `relcomb` the split read of a few rows behind a
//! cache (each split's online softmax, then the join under the output gate); `oproj` one row's output projection
//! under its gate (affine at every width, or dense).
//! Shapes: `gated` rows x 1 x (heads * head_dim); `state` rows x (kv width) x (hidden); `relmask` rows x keys x
//! window (0 on a global layer); `act` picks x (1, or 2 with per-expert scales) x (expert width).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const source = @import("../../mlx/kernels.zig").source;
const kernels = @import("kernels.zig");
const dflash2 = @import("dflash2.zig");
const vision_contract = @import("vision_contract.zig");
const prefill_contract = @import("prefill_contract.zig");
const layers = @import("layers.zig");
const config = @import("config.zig");
const abi = @import("../../abi/plugin.zig");
const attn = @import("../../sdk/blocks/attention/contract.zig");
const gqn = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

pub fn elemOf(dt: mlx.mlx_dtype) spec.Elem {
    return switch (dt) {
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => .f32,
    };
}

/// `n` values of `e`, magnitudes spread over 2^-8 .. 2^8.
pub fn spread(a: std.mem.Allocator, rng: std.Random, n: usize, e: spec.Elem) ![]f64 {
    const out = try a.alloc(f64, n);
    for (out) |*v| v.* = spec.roundTo(e, (rng.float(f64) * 2 - 1) * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))));
    return out;
}

/// NaN in row 0, +Inf in row 1, -Inf in row 2, both infinities in row 3, for the rows `x` (`width` a row) holds.
pub fn plant(x: []f64, width: usize) void {
    const at = [_][2]usize{ .{ 0, width / 3 }, .{ 1, width / 2 }, .{ 2, width - 1 }, .{ 3, 0 }, .{ 3, width - 1 } };
    const put = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64), -std.math.inf(f64) };
    for (at, put) |p, v| if (p[0] * width + p[1] < x.len) {
        x[p[0] * width + p[1]] = v;
    };
}

const gated_launch = metal.Launch{ .name = "msv_inkling2_gated", .inputs = &.{ "ATT", "GATE" }, .outputs = &.{"OUT"}, .source = source("plugins/inkling2/kernels/gated.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

fn Gated(comptime dt: mlx.mlx_dtype) type {
    return struct {
        rig: metal.Rig,
        launch: *const metal.Launch = &gated_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        att: []f64 = &.{},
        gate: []f64 = &.{},
        args: [2]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.k == 0 or shape.rows * shape.k % 64 != 0) return null;
            var g = metal.Geometry{ .grid = .{ @intCast(shape.rows * shape.k), 1, 1 }, .tg = .{ 64, 1, 1 } };
            g.out(&.{ 1, @intCast(shape.rows), @intCast(shape.k) }, dt);
            g.dtype("T", dt);
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const n = shape.rows * shape.k;
            self.att = try spread(a, rng, n, elemOf(dt));
            // A sigmoid's range, away from zero so an infinity keeps its sign.
            self.gate = try a.alloc(f64, n);
            for (self.gate) |*v| v.* = spec.roundTo(.f32, 0.02 + 0.97 * rng.float(f64));
            if (fill == .nonfinite) plant(self.att, shape.k);
            self.rig.reset();
            // The attention read arrives as heads, the gate flat.
            self.args = .{
                try self.rig.input(dt, &.{ 1, @intCast(shape.rows), 1, @intCast(shape.k) }, self.att),
                try self.rig.input(.float32, &.{@intCast(n)}, self.gate),
            };
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return self.shape.rows * self.shape.k;
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            for (want, mag, self.att, self.gate) |*w, *m, x, gt| {
                w.* = x * gt;
                m.* = @abs(w.*);
            }
        }

        /// The chain it replaces on the same inputs: the read in f32 times the gate, rounded once.
        pub fn replaced(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            const flat = try g.reshape(self.args[0], &.{ 1, @intCast(self.shape.rows), @intCast(self.shape.k) });
            const gate = try g.reshape(self.args[1], &.{ 1, @intCast(self.shape.rows), @intCast(self.shape.k) });
            return self.rig.bytesOf(&.{try g.astype(try g.mul(try g.astype(flat, .float32), gate), dt)});
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            return self.rig.bytesOf(&.{try kernels.gated(&g, self.args[0], self.args[1], @intCast(self.shape.rows))});
        }
    };
}

const oproj_launch = metal.Launch{ .name = "msv_inkling2_oproj", .inputs = &.{ "ATT", "GATE", "WQ", "WS", "WB" }, .outputs = &.{"Y"}, .source = source("plugins/inkling2/kernels/oproj.metal"), .header = kernels.bank_header, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// One row's output projection under its gate: an affine weight of `bits` at group `gs`, or dense (`bits` 0). Shape:
/// (output rows) x 1 x (heads * head_dim): the rows the gates vary are the weight's.
const OProj = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &oproj_launch,
    bits: u32,
    gs: usize,
    shape: Shape = undefined,
    /// The gated read as the kernel rounds it, its magnitudes, and a dense weight's values.
    x: []f64 = &.{},
    ax: []f64 = &.{},
    dense: []f64 = &.{},
    w: host.Affine,
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, bits: u32, gs: usize) OProj {
        return .{ .rig = metal.Rig.init(a), .bits = bits, .gs = gs, .w = .{ .bits = @max(bits, 2), .gs = gs, .n = 0, .k = 0 } };
    }

    pub fn deinit(self: *OProj) void {
        const a = self.rig.a;
        self.rig.deinit();
        for ([_][]f64{ self.x, self.ax, self.dense }) |v| a.free(v);
        self.w.deinit(a);
    }

    pub fn geometry(self: *const OProj, shape: Shape) ?metal.Geometry {
        if (shape.n != 1 or shape.rows == 0 or shape.k == 0 or shape.k % 16 != 0 or shape.k % self.gs != 0) return null;
        const rows: usize = @intCast(kernels.oprojRows(@intCast(shape.rows)));
        var g = metal.Geometry{ .grid = .{ 32, @intCast(shape.rows / rows), 1 }, .tg = .{ 32, 4, 1 } };
        g.out(&.{ 1, 1, @intCast(shape.rows) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.dtype("S", .bfloat16);
        g.int("K", shape.k);
        g.int("GS", if (self.bits == 0) @as(usize, 16) else self.gs);
        g.int("BITS", if (self.bits == 0) @as(u32, 16) else self.bits);
        g.int("FMT", @as(u32, if (self.bits == 0) 4 else 3));
        g.int("ROWS", rows);
        return g;
    }

    pub fn prepare(self: *OProj, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        const n = shape.rows;
        const k = shape.k;
        for ([_]*[]f64{ &self.x, &self.ax, &self.dense }) |v| {
            a.free(v.*);
            v.* = &.{};
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        const att = try a.alloc(f64, k);
        defer a.free(att);
        const gate = try a.alloc(f64, k);
        defer a.free(gate);
        // Stress: integer reads under a gate of one, so the gated read is the read and every sum is exact in fp32.
        if (stress) host.mirrored(rng, att, k) else host.uniformInto(rng, att, -2, 2, .bfloat16);
        for (gate) |*v| v.* = if (stress) 1 else spec.roundTo(.f32, 0.02 + 0.97 * rng.float(f64));
        self.x = try a.alloc(f64, k);
        self.ax = try a.alloc(f64, k);
        for (self.x, self.ax, att, gate) |*x, *m, v, gt| {
            x.* = spec.roundTo(.bf16, v * gt);
            m.* = @abs(x.*);
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ 1, @intCast(k) }, att);
        self.args[1] = try self.rig.input(.float32, &.{@intCast(k)}, gate);
        if (self.bits == 0) {
            self.dense = try a.alloc(f64, n * k);
            if (stress) {
                // As the affine stress: integers under 16, each row's halves equal, against the mirrored inputs.
                const h = k / 2;
                for (0..n) |r| for (0..h) |j| {
                    const v: f64 = @floatFromInt(rng.intRangeAtMost(i32, 0, 15));
                    self.dense[r * k + j] = v;
                    self.dense[r * k + h + j] = v;
                };
            } else host.uniformInto(rng, self.dense, -0.05, 0.05, .bfloat16);
            // Every output reads every input, so the planted values go in the weight's rows: NaN in row 0, +Inf in 1,
            // -Inf in 2, both in 3.
            if (fill == .nonfinite) plant(self.dense, k);
            self.args[2] = try self.rig.input(.bfloat16, &.{ @intCast(n), @intCast(k) }, self.dense);
            self.args[3] = self.args[2];
            self.args[4] = self.args[2];
        } else {
            try self.w.fill(a, rng, n, k, .bfloat16, stress);
            // A NaN scale in rows 0 and 1 (an infinite scale's sign would follow each chunk's partial sum, not the row's).
            if (fill == .nonfinite) for (0..@min(2, n)) |r| {
                self.w.scales[r * k / self.gs + r] = std.math.nan(f64);
            };
            self.args[2] = try self.rig.input(.uint32, &.{ @intCast(n), @intCast(k * self.bits / 32) }, self.w.words);
            self.args[3] = try self.rig.input(.bfloat16, &.{ @intCast(n), @intCast(k / self.gs) }, self.w.scales);
            self.args[4] = try self.rig.input(.bfloat16, &.{ @intCast(n), @intCast(k / self.gs) }, self.w.biases);
        }
        return true;
    }

    pub fn run(self: *OProj) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const OProj) usize {
        return self.shape.rows;
    }

    /// Row `r` in float64 and its terms' magnitude, factored per group for an affine weight as the kernel sums it.
    fn output(self: *const OProj, r: usize) [2]f64 {
        const k = self.shape.k;
        if (self.bits == 0) return host.dot(self.x, self.dense[r * k ..][0..k]);
        var y: f64 = 0;
        var mag: f64 = 0;
        var g: usize = 0;
        while (g < k) : (g += self.gs) {
            var xq: f64 = 0;
            var xsum: f64 = 0;
            var aq: f64 = 0;
            var ax: f64 = 0;
            for (g..g + self.gs) |i| {
                const q: f64 = @floatFromInt(self.w.codes[r * k + i]);
                xq += self.x[i] * q;
                xsum += self.x[i];
                aq += @abs(self.x[i] * q);
                ax += self.ax[i];
            }
            const s = self.w.scales[(r * k + g) / self.gs];
            const b = self.w.biases[(r * k + g) / self.gs];
            y += s * xq + b * xsum;
            mag += @abs(s) * aq + @abs(b) * ax;
        }
        return .{ y, mag };
    }

    pub fn reference(self: *OProj, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, r| {
            const o = self.output(r);
            w.* = o[0];
            m.* = o[1];
        }
    }

    /// fp32 sums of the integer stress terms are exact in any order; fp16 and bf16 run for the first eight rows.
    pub fn simulate(self: *OProj, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const a = self.rig.a;
        const mag = try a.alloc(f64, out.len);
        defer a.free(mag);
        try self.reference(out, mag);
        if (acc == .f32) {
            for (mag) |m| if (m >= 0x1p24) return error.StressPastExact;
            return;
        }
        const k = self.shape.k;
        const t = try a.alloc(f64, 3 * k);
        defer a.free(t);
        for (0..@min(8, self.shape.rows)) |r| {
            if (self.bits == 0) @memcpy(t[0..k], self.dense[r * k ..][0..k]) else self.w.row(r, t[0..k], t[k .. 2 * k]);
            for (t[2 * k ..], t[0..k], self.x) |*o, w, x| o.* = x * w;
            out[r] = spec.sumIn(acc, order, t[2 * k ..]);
        }
    }

    fn linear(self: *const OProj) layers.Linear {
        if (self.bits == 0) return .{ .w = self.args[2] };
        return .{ .w = self.args[2], .s = self.args[3], .b = self.args[4], .bits = self.bits, .group_size = @intCast(self.gs) };
    }

    fn wrapper(self: *OProj) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const o = self.linear();
        return self.rig.bytesOf(&.{try kernels.oGated(&g, &o, self.args[0], self.args[1])});
    }
};

fn oprojDepth(shape: Shape) usize {
    return shape.k + 4; // a row's sum, behind the gate's product and the dequant
}

fn oprojSpec(comptime what: []const u8, step: usize, sums: spec.Sums) spec.Spec {
    return .{
        .name = what,
        .accum = .f32,
        .depth = oprojDepth,
        .ops = 2,
        .mids = 1,
        .out = .bf16,
        // Rows: four SIMD groups of one row a threadgroup; k: a sweep of 32 lanes x 16 inputs.
        .tiles = .{ .{ .size = 4, .step = 4, .min = 1 }, .{}, .{ .size = 512, .step = step, .min = step } },
        // The release's geometry (24 x 128 into 2304) and a narrow row count.
        .served = &.{ .{ .rows = 2304, .n = 1, .k = 3072 }, .{ .rows = 64, .n = 1, .k = 3072 } },
        .sums = sums,
    };
}

const state_launch = metal.Launch{ .name = "msv_inkling2_state", .inputs = &.{ "ST", "KP", "VP", "OP", "XM" }, .outputs = &.{"NST"}, .source = source("plugins/inkling2/kernels/state.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .contiguous = false };

/// The conv kernel's taps: the state holds one row fewer.
const KT = 4;

fn State(comptime dt: mlx.mlx_dtype) type {
    return struct {
        rig: metal.Rig,
        launch: *const metal.Launch = &state_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        /// `st` `[KT - 1, 2 C + 2 D]`, then the rows' `kp`, `vp` `[S, C]` and `op`, `xm` `[S, D]`.
        st: []f64 = &.{},
        new: [4][]f64 = @splat(&.{}),
        args: [5]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        fn width(shape: Shape) usize {
            return 2 * shape.n + 2 * shape.k;
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or (KT - 1) * width(shape) % 64 != 0) return null;
            var g = metal.Geometry{ .grid = .{ @intCast((KT - 1) * width(shape)), 1, 1 }, .tg = .{ 64, 1, 1 } };
            g.out(&.{ 1, KT - 1, @intCast(width(shape)) }, .float32);
            g.int("KT", @as(c_int, KT));
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const s: c_int = @intCast(shape.rows);
            self.st = try spread(a, rng, (KT - 1) * width(shape), .f32);
            const widths = [4]usize{ shape.n, shape.n, shape.k, shape.k };
            for (&self.new, widths) |*x, w| x.* = try spread(a, rng, shape.rows * w, elemOf(dt));
            if (fill == .nonfinite) {
                plant(self.st, width(shape));
                // The newest row is always kept.
                for (self.new, widths, [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64) }) |x, w, v| x[(shape.rows - 1) * w + w / 2] = v;
            }
            self.rig.reset();
            self.args[0] = try self.rig.input(.float32, &.{ 1, KT - 1, @intCast(width(shape)) }, self.st);
            for (self.args[1..], self.new, widths) |*arg, x, w| arg.* = try self.rig.input(dt, &.{ 1, s, @intCast(w) }, x);
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return (KT - 1) * width(self.shape);
        }

        /// Row `at` of [the old state | the new rows], column `col`.
        fn value(self: *const Self, at: usize, col: usize) f64 {
            const sw = width(self.shape);
            if (at < KT - 1) return self.st[at * sw + col];
            const r = at - (KT - 1);
            const c = self.shape.n;
            const d = self.shape.k;
            if (col < c) return self.new[0][r * c + col];
            if (col < 2 * c) return self.new[1][r * c + col - c];
            if (col < 2 * c + d) return self.new[2][r * d + col - 2 * c];
            return self.new[3][r * d + col - 2 * c - d];
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            const sw = width(self.shape);
            for (want, mag, 0..) |*w, *m, e| {
                w.* = self.value(self.shape.rows + e / sw, e % sw);
                m.* = @abs(w.*);
            }
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            const x = self.args;
            return self.rig.bytesOf(&.{try kernels.convState(&g, x[0], x[1], x[2], x[3], x[4])});
        }
    };
}

const mask_launch = metal.Launch{ .name = "msv_inkling2_relmask", .inputs = &.{ "rel", "sinks", "sizes" }, .outputs = &.{"M"}, .source = source("plugins/inkling2/kernels/relmask.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// The model's query heads and relative extent.
const HQ = 24;
const R = 1024;

fn Mask(comptime dt: mlx.mlx_dtype) type {
    return struct {
        rig: metal.Rig,
        launch: *const metal.Launch = &mask_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        /// `[L, HQ, R]` and `[L, HQ]`.
        rel: []f64 = &.{},
        sinks: []f64 = &.{},
        args: [3]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.rows > kernels.small_rows or shape.n < shape.rows) return null;
            const keys: c_int = @intCast(shape.n);
            var g = metal.Geometry{ .grid = .{ @divTrunc(keys + 32, 32) * 32, @intCast(shape.rows), HQ }, .tg = .{ 32, 1, 1 } };
            g.out(&.{ 1, HQ, @intCast(shape.rows), keys + 1 }, dt);
            g.dtype("T", dt);
            g.int("HQ", @as(c_int, HQ));
            g.int("R", @as(c_int, R));
            g.int("WINDOW", shape.k);
            g.int("SINK", @as(c_int, 1));
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            self.rel = try spread(a, rng, shape.rows * HQ * R, elemOf(dt));
            self.sinks = try spread(a, rng, shape.rows * HQ, .f32);
            if (fill == .nonfinite) {
                // Distance 0 is visible to every row: head 0's rows carry the classes.
                for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }, 0..) |v, row| if (row < shape.rows) {
                    self.rel[row * HQ * R] = v;
                };
                self.sinks[0] = std.math.inf(f64);
                self.sinks[HQ - 1] = std.math.nan(f64);
            }
            self.rig.reset();
            const l: c_int = @intCast(shape.rows);
            self.args = .{
                try self.rig.input(dt, &.{ 1, l, HQ, R }, self.rel),
                try self.rig.input(.float32, &.{ 1, l, HQ }, self.sinks),
                try self.rig.input(.int32, &.{2}, &.{ @floatFromInt(shape.rows), @floatFromInt(shape.n) }),
            };
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return HQ * self.shape.rows * (self.shape.n + 1);
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            const l = self.shape.rows;
            const keys = self.shape.n;
            const window = self.shape.k;
            for (want, mag, 0..) |*w, *m, e| {
                const key = e % (keys + 1);
                const row = e / (keys + 1) % l;
                const head = e / (keys + 1) / l;
                w.* = if (key == keys) self.sinks[row * HQ + head] else blk: {
                    // The key's distance behind the row; a key ahead of it, or past the window, is masked.
                    const at = keys - l + row;
                    if (key > at or (window > 0 and at - key >= window)) break :blk -std.math.inf(f64);
                    break :blk if (at - key < R) self.rel[(row * HQ + head) * R + at - key] else 0;
                };
                m.* = if (std.math.isFinite(w.*)) @abs(w.*) else 0;
            }
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            return self.rig.bytesOf(&.{try kernels.relMask(&g, self.args[0], self.args[1], @intCast(self.shape.n), @intCast(self.shape.k), true)});
        }
    };
}

const act_launch = metal.Launch{ .name = "msv_inkling2_act", .inputs = &.{ "GU", "IDX", "SC", "PR" }, .outputs = &.{"ACT"}, .source = source("plugins/inkling2/kernels/act.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// The model's experts and its soft caps on the gate and up arms.
const EXPERTS = 128;
const caps = [4]f64{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };

/// The stream's dtype in every pack: bf16.
const Act = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &act_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    /// `[picks, 2 I]`: each pick's gate (even) and up (odd) rows.
    gu: []f64 = &.{},
    idx: []f64 = &.{},
    sc: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) Act {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Act) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn scaled(shape: Shape) bool {
        return shape.n == 2;
    }

    pub fn geometry(_: *const Act, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0 or shape.n == 0 or shape.n > 2 or shape.rows * shape.k % 64 != 0) return null;
        const vec4 = shape.k % 256 == 0;
        var g = metal.Geometry{ .grid = .{ @intCast(if (vec4) shape.rows * (shape.k / 4) else shape.rows * shape.k), 1, 1 }, .tg = .{ 64, 1, 1 } };
        g.out(&.{ @intCast(shape.rows), 1, @intCast(shape.k) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("SCALED", @as(c_int, @intFromBool(scaled(shape))));
        g.int("VEC4", @as(c_int, @intFromBool(vec4)));
        return g;
    }

    pub fn prepare(self: *Act, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // Rows of a normed stream through an expert: tens at most (past 88 the sigmoid's exp leaves fp32).
        self.gu = try a.alloc(f64, shape.rows * 2 * shape.k);
        for (self.gu) |*v| v.* = spec.roundTo(.bf16, (rng.float(f64) * 2 - 1) * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -8, 5))));
        self.idx = try a.alloc(f64, shape.rows);
        for (self.idx) |*v| v.* = @floatFromInt(rng.uintLessThan(u32, EXPERTS));
        self.sc = try a.alloc(f64, EXPERTS);
        for (self.sc) |*v| v.* = spec.roundTo(.f32, 0.25 + rng.float(f64));
        if (fill == .nonfinite) plant(self.gu, 2 * shape.k);
        self.rig.reset();
        self.args = .{
            try self.rig.input(.bfloat16, &.{ @intCast(shape.rows), 1, @intCast(2 * shape.k) }, self.gu),
            try self.rig.input(.uint32, &.{@intCast(shape.rows)}, self.idx),
            try self.rig.input(.float32, &.{EXPERTS}, self.sc),
            try self.rig.input(.float32, &.{4}, &caps),
        };
        return true;
    }

    pub fn run(self: *Act) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Act) usize {
        return self.shape.rows * self.shape.k;
    }

    pub fn reference(self: *const Act, want: []f64, mag: []f64) !void {
        const i_n = self.shape.k;
        for (want, mag, 0..) |*w, *m, e| {
            const k = e / i_n;
            const sc: f64 = if (scaled(self.shape)) self.sc[@intFromFloat(self.idx[k])] else 1;
            const gate = self.gu[k * 2 * i_n + 2 * (e % i_n)] * sc;
            const up = self.gu[k * 2 * i_n + 2 * (e % i_n) + 1] * sc;
            w.* = (std.math.tanh(gate * caps[0]) * caps[1]) * (std.math.tanh(up * caps[2]) * caps[3]) / (1 + @exp(-gate));
            m.* = @abs(w.*);
        }
    }

    fn wrapper(self: *Act) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        return self.rig.bytesOf(&.{try kernels.activation(&g, x[0], x[1], x[2], x[3], scaled(self.shape))});
    }
};

const sum_launch = metal.Launch{ .name = "msv_inkling2_sum", .inputs = &.{ "DN", "IDX", "INV", "SC", "WTS", "RES", "ST", "MW", "PR", "PARENT", "KP", "VP", "OP" }, .outputs = &.{ "HOUT", "XM", "NST" }, .source = source("plugins/inkling2/kernels/sum.metal"), .contiguous = false, .tg_bytes = 0, .m1 = 928, .m2 = 928 };

/// The model's picks a row, and the kv width a conv state carries before its two stream-wide halves.
const PICKS = 8;
const KV = 1024;

/// A prompt's rows: `rows` x (1, or 2 with per-expert scales) x hidden, bf16 with bf16 conv taps.
const Sum = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &sum_launch,
    arena: std.heap.ArenaAllocator,
    state: bool = false,
    shape: Shape = undefined,
    /// `[rows * PICKS, D]` in expert order, `inv[row * PICKS + k]` the place of pair (row, pick) in it.
    dn: []f64 = &.{},
    idx: []f64 = &.{},
    inv: []f64 = &.{},
    sc: []f64 = &.{},
    wts: []f64 = &.{},
    res: []f64 = &.{},
    /// `[KT - 1, 2 KV + 2 D]`: the conv reads its last D columns.
    st: []f64 = &.{},
    mw: []f64 = &.{},
    kp: []f64 = &.{},
    vp: []f64 = &.{},
    op: []f64 = &.{},
    pr: f64 = 0,
    args: [13]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) Sum {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    fn initState(a: std.mem.Allocator) Sum {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .state = true };
    }

    pub fn deinit(self: *Sum) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn scaled(shape: Shape) bool {
        return shape.n == 2;
    }

    fn width(shape: Shape) usize {
        return 2 * KV + 2 * shape.k;
    }

    fn stripOf(self: *const Sum, shape: Shape) bool {
        return self.state and shape.k % 256 == 0 and shape.rows >= @max(@as(usize, 8), KT - 1);
    }

    fn stripSize(shape: Shape) usize {
        return if (shape.rows < 256) 16 else if (shape.rows < 1024) 32 else 64;
    }

    pub fn geometry(self: *const Sum, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0 or shape.n == 0 or shape.n > 2 or shape.rows * shape.k % 64 != 0) return null;
        const out: []const c_int = &.{ 1, @intCast(shape.rows), @intCast(shape.k) };
        const vec4 = shape.k % 256 == 0;
        const strip = self.stripOf(shape);
        const ts = stripSize(shape);
        const nstrips = if (strip) (shape.rows + ts - 1) / ts else shape.rows;
        const n_comp = nstrips * (if (vec4) shape.k / 4 else shape.k);
        const off = width(shape) - shape.k;
        const total_threads = if (self.state) n_comp + (KT - 1) * off else n_comp;
        var g = metal.Geometry{ .grid = .{ @intCast(total_threads), 1, 1 }, .tg = .{ 64, 1, 1 } };
        g.out(out, .bfloat16);
        if (self.state) {
            g.out(&.{1}, .float32);
            g.out(&.{ 1, KT - 1, @intCast(width(shape)) }, .float32);
            g.unread = 0b010;
        } else {
            g.out(out, .bfloat16);
            g.out(&.{1}, .float32);
            g.unread = 0b100;
        }
        g.dtype("T", .bfloat16);
        g.dtype("WT", .bfloat16);
        g.int("K", @as(c_int, PICKS));
        g.int("KT", @as(c_int, KT));
        g.int("SCALED", @as(c_int, @intFromBool(scaled(shape))));
        g.int("TREE", @as(c_int, 0));
        g.int("VEC4", @as(c_int, @intFromBool(vec4)));
        g.int("STRIP", @as(c_int, @intFromBool(strip)));
        g.int("STATE", @as(c_int, @intFromBool(self.state)));
        return g;
    }

    pub fn prepare(self: *Sum, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d = shape.k;
        const n = shape.rows * PICKS;
        const stress = fill == .stress;
        const ints = struct {
            fn of(al: std.mem.Allocator, r: std.Random, len: usize, most: i32) ![]f64 {
                const out = try al.alloc(f64, len);
                for (out) |*v| v.* = @floatFromInt(r.intRangeAtMost(i32, -most, most));
                return out;
            }
        };
        const unit = struct {
            fn of(al: std.mem.Allocator, r: std.Random, len: usize, e: spec.Elem, lo: f64, hi: f64) ![]f64 {
                const out = try al.alloc(f64, len);
                for (out) |*v| v.* = spec.roundTo(e, (lo + (hi - lo) * r.float(f64)) * (if (r.boolean()) @as(f64, 1) else -1));
                return out;
            }
        };
        // Stress: integers every sum and product of holds exactly in fp32 and in the bf16 it is rounded to.
        self.dn = if (stress) try ints.of(a, rng, n * d, 1) else try unit.of(a, rng, n * d, .bf16, 0.01, 1);
        self.idx = try a.alloc(f64, n);
        for (self.idx) |*v| v.* = @floatFromInt(rng.uintLessThan(u32, EXPERTS));
        // A shuffle: where each (row, pick) pair sits in the expert order.
        self.inv = try a.alloc(f64, n);
        for (self.inv, 0..) |*v, i| v.* = @floatFromInt(i);
        rng.shuffle(f64, self.inv);
        self.sc = try a.alloc(f64, EXPERTS);
        for (self.sc) |*v| v.* = if (stress) 1 else spec.roundTo(.f32, 0.25 + rng.float(f64));
        self.wts = try a.alloc(f64, n);
        for (self.wts) |*v| v.* = if (stress) 1 else spec.roundTo(.f32, 0.05 + 0.3 * rng.float(f64));
        // The stream beside the MLP's output: larger, so a rounding of the output inside it stays under the bound.
        self.res = if (stress) try ints.of(a, rng, shape.rows * d, 64) else try unit.of(a, rng, shape.rows * d, .f32, 16, 64);
        self.st = if (stress) try ints.of(a, rng, (KT - 1) * width(shape), 8) else try unit.of(a, rng, (KT - 1) * width(shape), .f32, 0.01, 1);
        self.mw = if (stress) try ints.of(a, rng, d * KT, 2) else try unit.of(a, rng, d * KT, .bf16, 0.01, 0.5);
        self.pr = if (stress) 0.5 else spec.roundTo(.f32, 1.0 / @sqrt(@as(f64, KT + 1)));
        if (self.state) {
            self.kp = if (stress) try ints.of(a, rng, shape.rows * KV, 8) else try unit.of(a, rng, shape.rows * KV, .bf16, 0.01, 1);
            self.vp = if (stress) try ints.of(a, rng, shape.rows * KV, 8) else try unit.of(a, rng, shape.rows * KV, .bf16, 0.01, 1);
            self.op = if (stress) try ints.of(a, rng, shape.rows * d, 8) else try unit.of(a, rng, shape.rows * d, .bf16, 0.01, 1);
        }
        if (fill == .nonfinite) {
            // A NaN, a +Inf and a -Inf in three rows' picks, both infinities in a fourth's residual and state.
            for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }, 0..) |v, row| if (row < shape.rows) {
                self.dn[@as(usize, @intFromFloat(self.inv[row * PICKS])) * d + row] = v;
            };
            self.res[(shape.rows - 1) * d + d - 1] = std.math.inf(f64);
            self.st[2 * KV + d + d / 2] = -std.math.inf(f64);
            if (self.state) {
                const last = shape.rows - 1;
                self.kp[last * KV + KV / 2] = std.math.nan(f64);
                self.vp[last * KV + KV / 3] = std.math.inf(f64);
                self.op[last * d + d / 3] = -std.math.inf(f64);
            }
        }
        self.rig.reset();
        const rows: c_int = @intCast(shape.rows);
        const dd: c_int = @intCast(d);
        const dn_in = try self.rig.input(.bfloat16, &.{ @intCast(n), 1, dd }, self.dn);
        const pr_in = if (self.stripOf(shape))
            try self.rig.input(.float32, &.{2}, &.{ self.pr, @floatFromInt(stripSize(shape)) })
        else
            try self.rig.input(.float32, &.{1}, &.{self.pr});
        self.args = .{
            dn_in,
            try self.rig.input(.uint32, &.{@intCast(n)}, self.idx),
            try self.rig.input(.uint32, &.{@intCast(n)}, self.inv),
            try self.rig.input(.float32, &.{EXPERTS}, self.sc),
            try self.rig.input(.float32, &.{ 1, rows, PICKS }, self.wts),
            try self.rig.input(.float32, &.{ 1, rows, dd }, self.res),
            try self.rig.input(.float32, &.{ 1, KT - 1, @intCast(width(shape)) }, self.st),
            try self.rig.input(.bfloat16, &.{ dd, KT, 1 }, self.mw),
            pr_in,
            try self.rig.input(.int32, &.{1}, &.{0}),
            if (self.state) try self.rig.input(.bfloat16, &.{ 1, rows, KV }, self.kp) else dn_in,
            if (self.state) try self.rig.input(.bfloat16, &.{ 1, rows, KV }, self.vp) else dn_in,
            if (self.state) try self.rig.input(.bfloat16, &.{ 1, rows, dd }, self.op) else dn_in,
        };
        return true;
    }

    pub fn run(self: *Sum) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    /// HOUT's elements, then XM's (or NST's when `state` is set).
    pub fn count(self: *const Sum) usize {
        return if (self.state) self.shape.rows * self.shape.k + (KT - 1) * width(self.shape) else 2 * self.shape.rows * self.shape.k;
    }

    /// Row `r`'s pick terms at column `c`, in pick order.
    fn picks(self: *const Sum, r: usize, c: usize, t: *[PICKS]f64) void {
        for (t, 0..) |*v, k| {
            const at: usize = @intFromFloat(self.inv[r * PICKS + k]);
            const sc: f64 = if (scaled(self.shape)) self.sc[@intFromFloat(self.idx[at])] else 1;
            v.* = self.dn[at * self.shape.k + c] * sc * self.wts[r * PICKS + k];
        }
    }

    /// The outputs with the pick sum and the conv sum run by `add` (float64: the reference).
    fn outputs(self: *const Sum, ctx: anytype, out: []f64, mag: ?[]f64) void {
        const d = self.shape.k;
        const rows = self.shape.rows;
        const sw = width(self.shape);
        const off = sw - d;
        var t: [PICKS]f64 = undefined;
        for (0..rows * d) |e| {
            const s = e / d;
            const c = e % d;
            // Tap j is row `s + j` of [the state | the rows' MLP outputs, rounded as the stream holds them].
            var win: [KT]f64 = undefined;
            var mine: f64 = 0;
            var mine_mag: f64 = 0;
            for (&win, 0..) |*w, j| {
                if (s + j < KT - 1) {
                    w.* = self.st[(s + j) * sw + off + c];
                    continue;
                }
                self.picks(s + j - (KT - 1), c, &t);
                const x = ctx.add(&t);
                w.* = spec.roundTo(.bf16, x);
                if (j == KT - 1) {
                    mine = x;
                    for (t) |v| mine_mag += @abs(v);
                }
            }
            var taps: [KT]f64 = undefined;
            for (&taps, win, 0..) |*v, w, j| v.* = w * self.mw[c * KT + j];
            const y = spec.roundTo(.bf16, ctx.add(&taps));
            const inner = spec.roundTo(.bf16, (y + win[KT - 1]) * self.pr);
            out[e] = self.res[e] + inner;
            if (!self.state) out[rows * d + e] = mine;
            if (mag) |m| {
                m[e] = @abs(self.res[e]) + @abs(inner);
                if (!self.state) m[rows * d + e] = mine_mag;
            }
        }
        if (self.state) {
            const base = rows * d;
            const g_sum = spec.gamma(@floatFromInt(sumDepth(self.shape)), host.U);
            const g_picks = spec.gamma(@floatFromInt(PICKS + 2), host.U);
            for (0..KT - 1) |j| for (0..sw) |col| {
                const idx = base + j * sw + col;
                const at = rows + j;
                if (at < KT - 1) {
                    out[idx] = self.st[at * sw + col];
                    if (mag) |m| m[idx] = @abs(out[idx]);
                } else {
                    const r = at - (KT - 1);
                    if (col < KV) {
                        out[idx] = self.kp[r * KV + col];
                        if (mag) |m| m[idx] = @abs(out[idx]);
                    } else if (col < 2 * KV) {
                        out[idx] = self.vp[r * KV + col - KV];
                        if (mag) |m| m[idx] = @abs(out[idx]);
                    } else if (col < off) {
                        out[idx] = self.op[r * d + col - 2 * KV];
                        if (mag) |m| m[idx] = @abs(out[idx]);
                    } else {
                        self.picks(r, col - off, &t);
                        const x = ctx.add(&t);
                        var p_mag: f64 = 0;
                        for (t) |v| p_mag += @abs(v);
                        const rd = host.round(.bfloat16, .{ .v = x, .e = g_picks * p_mag });
                        out[idx] = rd.v;
                        if (mag) |m| m[idx] = p_mag + (if (rd.e > 0) rd.e / g_sum else 0);
                    }
                }
            };
        }
    }

    pub fn reference(self: *const Sum, want: []f64, mag: []f64) !void {
        const exact = struct {
            fn add(_: @This(), t: []const f64) f64 {
                var x: f64 = 0;
                for (t) |v| x += v;
                return x;
            }
        };
        self.outputs(exact{}, want, mag);
    }

    pub fn simulate(self: *const Sum, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const In = struct {
            acc: spec.Accum,
            order: spec.Order,
            fn add(x: @This(), t: []const f64) f64 {
                return spec.sumIn(x.acc, x.order, t);
            }
        };
        self.outputs(In{ .acc = acc, .order = order }, out, null);
    }

    fn wrapper(self: *Sum) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        if (self.state) {
            const o = try kernels.pickSumState(&g, null, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[10], x[11], x[12], PICKS, scaled(self.shape));
            return self.rig.bytesOf(&.{ o.h, o.state });
        }
        const o = try kernels.pickSum(&g, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], PICKS, scaled(self.shape));
        return self.rig.bytesOf(&o);
    }
};

const gate_launch = metal.Launch{ .name = "msv_inkling2_gate", .inputs = &.{ "A", "MS", "ST", "F", "G" }, .outputs = &.{"Y"}, .source = source("plugins/inkling2/kernels/gate.metal"), .tg_bytes = 0, .m1 = 928, .m2 = 928 };

/// The model's gate rank.
const RANK = 64;

/// One row's loop message gates, the threads taking the forget and message projections themselves: gates x 1 x
/// hidden, the gates' states bf16 (the stream's dtype).
const Gate = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &gate_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    /// `[J, D]` each; `st` `[J, RANK]`; `f`, `g` `[J, D, RANK]`.
    a: []f64 = &.{},
    ms: []f64 = &.{},
    st: []f64 = &.{},
    f: []f64 = &.{},
    g: []f64 = &.{},
    args: [5]mlx.mlx_array = undefined,
    /// The forget and message projections' stored dtype: the release's bf16, a converted pack's f32.
    wt: mlx.mlx_dtype,

    fn init(al: std.mem.Allocator, wt: mlx.mlx_dtype) Gate {
        return .{ .rig = metal.Rig.init(al), .arena = .init(al), .wt = wt };
    }

    pub fn deinit(self: *Gate) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Gate, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != 1 or shape.k == 0 or shape.rows * shape.k % 64 != 0) return null;
        var geo = metal.Geometry{ .grid = .{ @intCast(shape.rows * shape.k), 1, 1 }, .tg = .{ 64, 1, 1 } };
        geo.out(&.{ @intCast(shape.rows), 1, @intCast(shape.k) }, .float32);
        geo.int("D", shape.k);
        geo.int("RANK", @as(c_int, RANK));
        geo.int("PROJ", @as(c_int, 0));
        return geo;
    }

    pub fn prepare(self: *Gate, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const al = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const j = shape.rows;
        const d = shape.k;
        self.a = try spread(al, rng, j * d, .f32);
        self.ms = try spread(al, rng, j * d, .f32);
        self.st = try al.alloc(f64, j * RANK);
        for (self.st) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 2 - 1);
        self.f = try al.alloc(f64, j * d * RANK);
        self.g = try al.alloc(f64, j * d * RANK);
        for ([_][]f64{ self.f, self.g }) |w| for (w) |*v| {
            v.* = spec.roundTo(elemOf(self.wt), 0.2 * (rng.float(f64) * 2 - 1));
        };
        switch (fill) {
            .random => {},
            .nonfinite => {
                plant(self.a, d);
                // An infinite state saturates its gate: the stream leaves, the message stays whole.
                if (j > 1) self.st[RANK + 3] = std.math.inf(f64);
            },
            // Gate 4: states of one, projections 1, then 62 of 2^-12, then -1: fp32 adds every small one, a half
            // or bf16 sum drops those it meets beside the 1. The stream and its message differ, so a sum shows.
            .stress => {
                @memset(self.a, 2);
                @memset(self.ms, 1);
                @memset(self.st, 1);
                for ([_][]f64{ self.f, self.g }) |w| for (w, 0..) |*v, i| {
                    v.* = switch (i % RANK) {
                        0 => 1,
                        RANK - 1 => -1,
                        else => 0x1p-12,
                    };
                };
            },
        }
        self.rig.reset();
        const jj: c_int = @intCast(j);
        const dd: c_int = @intCast(d);
        self.args = .{
            try self.rig.input(.float32, &.{ jj, 1, dd }, self.a),
            try self.rig.input(.float32, &.{ jj, 1, dd }, self.ms),
            try self.rig.input(.bfloat16, &.{ jj, 1, RANK }, self.st),
            try self.rig.input(self.wt, &.{ jj, dd, RANK }, self.f),
            try self.rig.input(self.wt, &.{ jj, dd, RANK }, self.g),
        };
        return true;
    }

    pub fn run(self: *Gate) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Gate) usize {
        return self.shape.rows * self.shape.k;
    }

    /// Element `e`'s forget and message terms.
    fn terms(self: *const Gate, e: usize, tf: *[RANK]f64, tg: *[RANK]f64) void {
        const j = e / self.shape.k;
        for (tf, tg, 0..) |*x, *y, r| {
            x.* = self.f[e * RANK + r] * self.st[j * RANK + r];
            y.* = self.g[e * RANK + r] * self.st[j * RANK + r];
        }
    }

    fn mix(self: *const Gate, e: usize, f: f64, g: f64) f64 {
        return (1 - std.math.tanh(f)) * self.a[e] + std.math.tanh(g) * self.ms[e];
    }

    pub fn reference(self: *const Gate, want: []f64, mag: []f64) !void {
        var tf: [RANK]f64 = undefined;
        var tg: [RANK]f64 = undefined;
        for (want, mag, 0..) |*w, *m, e| {
            self.terms(e, &tf, &tg);
            var f: f64 = 0;
            var g: f64 = 0;
            var af: f64 = 0;
            var ag: f64 = 0;
            for (tf, tg) |x, y| {
                f += x;
                g += y;
                af += @abs(x);
                ag += @abs(y);
            }
            w.* = self.mix(e, f, g);
            // A sum's error reaches the output through a tanh (slope at most one) times what it gates.
            m.* = af * @abs(self.a[e]) + ag * @abs(self.ms[e]) + @abs((1 - std.math.tanh(f)) * self.a[e]) + @abs(std.math.tanh(g) * self.ms[e]);
            if (!std.math.isFinite(m.*)) m.* = 0;
        }
    }

    pub fn simulate(self: *const Gate, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var tf: [RANK]f64 = undefined;
        var tg: [RANK]f64 = undefined;
        for (out, 0..) |*o, e| {
            self.terms(e, &tf, &tg);
            o.* = self.mix(e, spec.sumIn(acc, order, &tf), spec.sumIn(acc, order, &tg));
        }
    }

    fn wrapper(self: *Gate) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const gates: layers.Gates = .{ .down = x[2], .forget = x[3], .message = x[4] };
        return self.rig.bytesOf(&.{try kernels.gate(&g, &gates, x[0], x[1], x[2], 0, @intCast(self.shape.rows))});
    }
};

fn rankDepth(_: Shape) usize {
    return RANK;
}

const topk_launch = metal.Launch{ .name = "msv_inkling2_topk", .inputs = &.{ "SC", "RB", "PR" }, .outputs = &.{ "IDX", "WTS" }, .source = source("plugins/inkling2/kernels/topk.metal"), .tg_bytes = 4 * EXPERTS + 8 * PICKS, .m1 = 928, .m2 = 928 };

/// The router's picks: `rows` x PICKS x EXPERTS. A row's indices, then its weights.
const TopK = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &topk_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    sc: []f64 = &.{},
    rb: []f64 = &.{},
    pr: f64 = 0,
    note: [200]u8 = undefined,
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) TopK {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *TopK) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const TopK, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != PICKS or shape.k != EXPERTS) return null;
        const out: []const c_int = &.{ 1, @intCast(shape.rows), PICKS };
        var g = metal.Geometry{ .grid = .{ EXPERTS, @intCast(shape.rows), 1 }, .tg = .{ EXPERTS, 1, 1 } };
        g.out(out, .uint32);
        g.out(out, .float32);
        g.int("E", @as(c_int, EXPERTS));
        g.int("K", @as(c_int, PICKS));
        return g;
    }

    pub fn prepare(self: *TopK, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.sc = try a.alloc(f64, shape.rows * EXPERTS);
        for (self.sc) |*v| v.* = spec.roundTo(.f32, 8 * (rng.float(f64) * 2 - 1));
        self.rb = try a.alloc(f64, EXPERTS);
        for (self.rb) |*v| v.* = spec.roundTo(.f32, 0.2 * (rng.float(f64) * 2 - 1));
        self.pr = spec.roundTo(.f32, 2.5);
        switch (fill) {
            .random => {},
            // A NaN, a +Inf and a -Inf logit in three rows, both infinities in a fourth, and a row with three logits
            // that are numbers at all: its other five slots keep experts 3 to 7 at weight zero.
            .nonfinite => {
                const at = [_][2]usize{ .{ 0, 5 }, .{ 1, 64 }, .{ 2, EXPERTS - 1 }, .{ 3, 0 }, .{ 3, 9 } };
                const put = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64), -std.math.inf(f64) };
                for (at, put) |p, v| if (p[0] < shape.rows) {
                    self.sc[p[0] * EXPERTS + p[1]] = v;
                };
                if (shape.rows > 4) for (self.sc[4 * EXPERTS ..][0..EXPERTS], 0..) |*v, e| {
                    if (e % 50 != 7) v.* = std.math.nan(f64);
                };
            },
            // Gate 4: one pick whose sigmoid is 1 and seven near 2^-12, which fp32 adds to it and a half or bf16
            // sum drops; the rest far below. No bias, a scale that is a power of two.
            .stress => {
                @memset(self.rb, 0);
                self.pr = 0.5;
                for (self.sc, 0..) |*v, i| {
                    const e = i % EXPERTS;
                    v.* = if (e == 11) 40 else if (e % 16 == 3 and e < 16 * 7) spec.roundTo(.f32, -@log(4095.0)) else -40;
                }
            },
        }
        self.rig.reset();
        self.args = .{
            try self.rig.input(.float32, &.{ @intCast(shape.rows), EXPERTS }, self.sc),
            try self.rig.input(.float32, &.{EXPERTS}, self.rb),
            try self.rig.input(.float32, &.{1}, &.{self.pr}),
        };
        return true;
    }

    pub fn run(self: *TopK) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const TopK) usize {
        return 2 * self.shape.rows * PICKS;
    }

    fn half(shape: Shape) usize {
        return shape.rows * PICKS;
    }

    fn sigmoid(x: f64) f64 {
        return 1 / (1 + @exp(-x));
    }

    /// Row `r`'s picks by rank in float64 (ties to the lower index; a NaN ranks nowhere), and how many ranked.
    fn rank(self: *const TopK, r: usize, sel: *[PICKS]usize) usize {
        var keys: [EXPERTS]f64 = undefined;
        for (&keys, 0..) |*k, e| k.* = sigmoid(self.sc[r * EXPERTS + e]) + self.rb[e];
        var used: [EXPERTS]bool = @splat(false);
        var got: usize = 0;
        for (sel, 0..) |*s, slot| {
            s.* = slot;
            if (got < slot) continue;
            var best: ?usize = null;
            for (keys, 0..) |k, e| {
                if (std.math.isNan(k) or used[e]) continue;
                if (best == null or k > keys[best.?]) best = e;
            }
            if (best) |e| {
                s.* = e;
                used[e] = true;
                got += 1;
            }
        }
        return got;
    }

    /// The weights of row `r`'s picks, their sum run by `ctx`.
    fn weights(self: *const TopK, r: usize, ctx: anytype, idx: []f64, wts: []f64) void {
        var sel: [PICKS]usize = undefined;
        const ranked = self.rank(r, &sel);
        var raw: [PICKS]f64 = @splat(0);
        for (sel[0..ranked], raw[0..ranked]) |e, *v| v.* = sigmoid(self.sc[r * EXPERTS + e]);
        const total = ctx.add(&raw);
        for (idx, wts, sel, raw) |*i, *w, e, v| {
            i.* = @floatFromInt(e);
            w.* = v / (total + 1e-20) * self.pr;
        }
    }

    pub fn reference(self: *const TopK, want: []f64, mag: []f64) !void {
        const exact = struct {
            fn add(_: @This(), t: []const f64) f64 {
                var x: f64 = 0;
                for (t) |v| x += v;
                return x;
            }
        };
        const n = half(self.shape);
        for (0..self.shape.rows) |r| self.weights(r, exact{}, want[r * PICKS ..][0..PICKS], want[n + r * PICKS ..][0..PICKS]);
        @memcpy(mag, want);
    }

    pub fn simulate(self: *const TopK, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const In = struct {
            acc: spec.Accum,
            order: spec.Order,
            fn add(x: @This(), t: []const f64) f64 {
                return spec.sumIn(x.acc, x.order, t);
            }
        };
        const n = half(self.shape);
        for (0..self.shape.rows) |r| self.weights(r, In{ .acc = acc, .order = order }, out[r * PICKS ..][0..PICKS], out[n + r * PICKS ..][0..PICKS]);
    }

    fn fail(self: *TopK, comptime fmt: []const u8, args: anytype) []const u8 {
        return std.fmt.bufPrint(&self.note, fmt, args) catch "a pick breaks the rule";
    }

    /// The stated rule on the device's picks: each ranked slot holds an expert whose key is the float64 key of that
    /// rank (two keys fp32 cannot tell apart may swap), never a NaN one; a slot past the ranked keeps its own index
    /// at weight zero; the weights are the picks' sigmoids over their sum.
    pub fn check(self: *TopK, _: spec.Gate) !?[]const u8 {
        const bytes = self.rig.outputBytes();
        const n = half(self.shape);
        for (0..self.shape.rows) |r| {
            var want: [PICKS]usize = undefined;
            const ranked = self.rank(r, &want);
            var total: f64 = 0;
            var sig: [PICKS]f64 = @splat(0);
            for (0..PICKS) |k| {
                const e: usize = @intFromFloat(spec.read(.u32, bytes, r * PICKS + k));
                if (e >= EXPERTS) return self.fail("row {d} slot {d} holds expert {d} of {d}", .{ r, k, e, EXPERTS });
                if (k >= ranked) {
                    if (e != k) return self.fail("row {d} slot {d} past its {d} ranked keys holds {d}", .{ r, k, ranked, e });
                    continue;
                }
                const key = sigmoid(self.sc[r * EXPERTS + e]) + self.rb[e];
                const best = sigmoid(self.sc[r * EXPERTS + want[k]]) + self.rb[want[k]];
                if (!(@abs(key - best) <= 0x1p-21 * @max(1, @abs(best)))) return self.fail("row {d} rank {d}: expert {d} (key {d}) where {d} ranks ({d})", .{ r, k, e, key, want[k], best });
                sig[k] = sigmoid(self.sc[r * EXPERTS + e]);
                total += sig[k];
            }
            for (0..PICKS) |k| {
                const got = spec.read(.f32, bytes[4 * n ..], r * PICKS + k);
                const w = sig[k] / (total + 1e-20) * self.pr;
                // The sum's eight adds, the sigmoids' exp, add and divide, the divide and the scale.
                if (!(@abs(got - w) <= (PICKS + 8) * 0x1p-24 * @abs(w) + 0x1p-149)) return self.fail("row {d} slot {d}: weight {e} where float64 gives {e}", .{ r, k, got, w });
            }
        }
        return null;
    }

    fn wrapper(self: *TopK) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const o = try kernels.topK(&g, self.args[0], self.args[1], self.args[2], PICKS);
        return self.rig.bytesOf(&o);
    }
};

/// The model's head width and query heads a KV head; the split read's keys a threadgroup and a tile.
const SD = 128;
const SG = 3;
const SKPS = 128;
const SBK = 16;
/// The kernels' f32 log2(e).
const LOG2E: f64 = @as(f32, 1.4426950408889634);
/// P rounds to half before P·V (2^-11 of it, 2^-25 at least); q, k and v enter as halves, exact for bf16 values
/// but under half's normal range, where they move by at most 2^-25.
const split_soft = attn.Soft{ .base2 = true, .p_unit = 0x1p-11, .p_abs = 0x1p-25 };
const HALF_SUB = 0x1p-25;
const half_sub_row: [SD]f64 = @splat(HALF_SUB);

const split_launch = metal.Launch{ .name = "msv_inkling2_relsplit", .inputs = &.{ "q", "k", "v", "kb", "vb", "rel", "sinks", "sizes", "scale" }, .outputs = &.{ "PART", "ML" }, .source = source("plugins/inkling2/kernels/relsplit.metal"), .contiguous = false, .tg_bytes = 2 * (SD * (SBK + 8) + SBK * (SD + 8)), .m1 = 1024, .m2 = 1024 };

/// The split read's splits of a few rows behind a cache: rows = KV heads, n = rows read, k = keys; `window` 0 on a
/// global layer. `own`: the rows' keys and values are a second source behind the cache's (a verify's open read).
const RelSplit = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &split_launch,
    arena: std.heap.ArenaAllocator,
    window: usize,
    own: bool,
    shape: Shape = undefined,
    /// `[HQ, L, SD]`, `[HKV, S, SD]` twice, `[L, HQ, R]`, `[L, HQ]`.
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    rel: []f64 = &.{},
    sinks: []f64 = &.{},
    scale: f64 = @as(f32, 1.0 / @sqrt(@as(f32, SD))),
    args: [9]mlx.mlx_array = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator, window: usize, own: bool) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .window = window, .own = own };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn first(self: *const Self, shape: Shape) usize {
        return if (self.window > 0 and shape.k + 1 > shape.n + self.window) shape.k + 1 - shape.n - self.window else 0;
    }

    fn kpsOf(self: *const Self, shape: Shape) usize {
        return @intCast(kernels.splitKps(@intCast(shape.k - self.first(shape)), 1));
    }

    fn splits(self: *const Self, shape: Shape) usize {
        const kps = self.kpsOf(shape);
        return @max(1, (shape.k - self.first(shape) + kps - 1) / kps);
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n < 1 or shape.n > kernels.split_rows or shape.k < shape.n) return null;
        // A second source holds the rows' keys behind at least one of the cache's.
        if (self.own and shape.k == shape.n) return null;
        const ns: c_int = @intCast(self.splits(shape));
        const lh: c_int = @intCast(shape.n * shape.rows * SG);
        var g = metal.Geometry{ .grid = .{ ns * 32 * SG, @intCast(shape.rows), 1 }, .tg = .{ 32 * SG, 1, 1 } };
        g.out(&.{ ns, lh, SD }, .float32);
        g.out(&.{ ns, lh, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("D", @as(c_int, SD));
        g.int("HQ", @as(c_int, @intCast(shape.rows * SG)));
        g.int("HKV", @as(c_int, @intCast(shape.rows)));
        g.int("R", @as(c_int, R));
        g.int("WINDOW", @as(c_int, @intCast(self.window)));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hq = shape.rows * SG;
        self.q = try host.uniform(a, rng, hq * shape.n * SD, -2, 2, .bfloat16);
        self.k = try host.uniform(a, rng, shape.rows * shape.k * SD, -2, 2, .bfloat16);
        self.v = try host.uniform(a, rng, shape.rows * shape.k * SD, -2, 2, .bfloat16);
        self.rel = try host.uniform(a, rng, shape.n * hq * R, -2, 2, .bfloat16);
        self.sinks = try host.uniform(a, rng, shape.n * hq, -3, 3, .float32);
        if (fill == .nonfinite) {
            host.plant(self.q, hq * shape.n, SD);
            host.plant(self.v, shape.rows * shape.k, SD);
        }
        self.rig.reset();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        // The keys before the rows', and the rows' own: one source holds them all and reads the second never.
        const cached = if (self.own) shape.k - shape.n else shape.k;
        var kv: [4]mlx.mlx_array = undefined;
        for ([_][]const f64{ self.k, self.v }, 0..) |all, i| {
            const head = try a.alloc(f64, shape.rows * cached * SD);
            const tail = try a.alloc(f64, shape.rows * (shape.k - cached) * SD);
            for (0..shape.rows) |h| {
                const row = all[h * shape.k * SD ..][0 .. shape.k * SD];
                @memcpy(head[h * cached * SD ..][0 .. cached * SD], row[0 .. cached * SD]);
                @memcpy(tail[h * (shape.k - cached) * SD ..][0 .. (shape.k - cached) * SD], row[cached * SD ..]);
            }
            kv[i] = try self.rig.input(.bfloat16, &.{ 1, ci(shape.rows), ci(cached), SD }, head);
            kv[2 + i] = if (self.own) try self.rig.input(.bfloat16, &.{ 1, ci(shape.rows), ci(shape.k - cached), SD }, tail) else kv[i];
        }
        self.args = .{
            try self.rig.input(.bfloat16, &.{ 1, ci(hq), ci(shape.n), SD }, self.q),
            kv[0],
            kv[1],
            kv[2],
            kv[3],
            try self.rig.input(.bfloat16, &.{ 1, ci(shape.n), ci(hq), R }, self.rel),
            try self.rig.input(.float32, &.{ 1, ci(shape.n), ci(hq) }, self.sinks),
            try self.rig.input(.int32, &.{5}, &.{ @floatFromInt(shape.n), @floatFromInt(shape.k), @floatFromInt(self.first(shape)), @floatFromInt(cached), @floatFromInt(self.kpsOf(shape)) }),
            try self.rig.scalar(@floatCast(self.scale)),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return self.splits(self.shape) * self.shape.n * self.shape.rows * SG * (SD + 2);
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const a = self.rig.a;
        const l = self.shape.n;
        const keys_n = self.shape.k;
        const hq = self.shape.rows * SG;
        const ns = self.splits(self.shape);
        const kps = self.kpsOf(self.shape);
        const keys = try a.alloc(attn.Key, kps);
        defer a.free(keys);
        const ends = try a.alloc(usize, kps);
        defer a.free(ends);
        const terms = try a.alloc(f64, SD);
        defer a.free(terms);
        const eo = try a.alloc(f64, SD);
        defer a.free(eo);
        const qs: f64 = @as(f32, @floatCast(self.scale * LOG2E));
        const parts = ns * l * hq;
        for (0..ns) |s| for (0..l) |r| for (0..hq) |h| {
            const kv = h / SG;
            const kbeg = self.first(self.shape) + s * kps;
            const kend = @min(keys_n, kbeg + kps);
            const q = self.q[(h * l + r) * SD ..][0..SD];
            var n: usize = 0;
            var nb: usize = 0;
            var t0 = kbeg;
            while (t0 < kend) : (t0 += SBK) {
                for (t0..@min(t0 + SBK, kend)) |j| {
                    // The key's distance behind the row; a key ahead of it, or past the window, is masked, its value
                    // still in the tile's P·V at weight 0.
                    const at = keys_n - l + r;
                    const vrow = self.v[(kv * keys_n + j) * SD ..][0..SD];
                    if (j > at or (self.window > 0 and at - j >= self.window)) {
                        keys[n] = .{ .s = -std.math.inf(f64), .on = false, .v = vrow, .ve = &half_sub_row };
                        n += 1;
                        continue;
                    }
                    const k = self.k[(kv * keys_n + j) * SD ..][0..SD];
                    const d = attn.dot(q, k, qs, SD, 1, sim, terms);
                    var under: f64 = 0;
                    for (q, k) |x, y| under += @abs(x) + @abs(y);
                    const b: f64 = if (at - j < R) @as(f64, @as(f32, @floatCast(self.rel[(r * hq + h) * R + at - j] * LOG2E))) else 0;
                    const sv = d.v + b;
                    keys[n] = .{ .s = sv, .e = d.e + qs * HALF_SUB * under + host.U * (@abs(b) + @abs(sv)), .v = vrow, .ve = &half_sub_row };
                    n += 1;
                }
                ends[nb] = n;
                nb += 1;
            }
            const start: attn.Init = if (s == 0)
                .{ .m = @as(f32, @floatCast(self.sinks[r * hq + h] * LOG2E)), .l = 1 }
            else
                .{ .m = @as(f32, -1e30) };
            const at = (s * l + r) * hq + h;
            const o = want[at * SD ..][0..SD];
            const st = attn.online(split_soft, start, keys[0..n], ends[0..nb], o, eo);
            want[parts * SD + 2 * at] = st.m;
            want[parts * SD + 2 * at + 1] = st.l;
            if (mag) |m| {
                for (m[at * SD ..][0..SD], eo) |*x, e| x.* = host.allowance(e);
                m[parts * SD + 2 * at] = host.allowance(st.em);
                m[parts * SD + 2 * at + 1] = host.allowance(st.el);
            }
        };
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const parts = try kernels.splitParts(&g, x[0], x[1], x[2], if (self.own) .{ x[3], x[4] } else null, x[5], x[6], @intCast(self.window));
        return self.rig.bytesOf(&parts);
    }
};

const DHQ = 32;
const DHKV = 8;
const DB = 8;
const DWIN = 2048;
const DBK = 16;
const dflash_launch = metal.Launch{ .name = "msv_inkling2_dflash_attn", .inputs = &.{ "q", "kb", "vb", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "LANES", "scale" }, .outputs = &.{ "PART", "ML" }, .source = source("plugins/inkling2/kernels/dflash_attn.metal"), .tg_bytes = 2 * (SD * (DBK + 8) + DBK * (SD + 8)), .m1 = 1024, .m2 = 1024 };

/// The DFlash2 draft's block rows (`dflash_attn`): rows = lanes, each lane's 8 rows of 32 query heads over 8 KV heads
/// reading its context ring and its block's own keys; n = lane 0's context rows (each later lane's fewer, its ring
/// sized as the drafter sizes it), k = how far the positions run past the context (where the rings wrap).
const DflashAttn = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &dflash_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    /// `[NL, HQ, B, D]`, `[NL, HKV, B, D]` twice, a lane's ring `[2 HKV, C, D]` (keys then values).
    q: []f64 = &.{},
    kb: []f64 = &.{},
    vb: []f64 = &.{},
    rings: [dflash2.max_lanes][]f64 = undefined,
    scale: f64 = @as(f32, 1.0 / @sqrt(@as(f32, SD))),
    args: [21]mlx.mlx_array = undefined,

    const Self = @This();
    const Lane = struct { n: usize, pos: usize, c: usize, kps: usize };

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn lane(shape: Shape, j: usize) Lane {
        const n = 1 + (shape.n - 1) * (shape.rows - j) / shape.rows;
        const nl: c_int = @intCast(shape.rows);
        return .{
            .n = n,
            .pos = n + shape.k + 17 * j,
            .c = @intCast(dflash2.ringSlots(@intCast(n), DWIN - 1)),
            .kps = @intCast(dflash2.keysPerSplit(nl, DHKV, @intCast(n + DB))),
        };
    }

    fn splits(shape: Shape) usize {
        var most: usize = 1;
        for (0..shape.rows) |j| {
            const l = lane(shape, j);
            most = @max(most, (l.n + DB + l.kps - 1) / l.kps);
        }
        return most;
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        _ = self;
        if (shape.rows == 0 or shape.rows > dflash2.max_lanes or shape.n < 1 or shape.n > DWIN - 1) return null;
        const ns: c_int = @intCast(splits(shape));
        const rows: c_int = @intCast(shape.rows * DB * DHQ);
        var g = metal.Geometry{ .grid = .{ ns * 32 * (DHQ / DHKV), DHKV, @intCast(shape.rows) }, .tg = .{ 32 * (DHQ / DHKV), 1, 1 } };
        g.out(&.{ ns, rows, SD }, .float32);
        g.out(&.{ ns, rows, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("D", @as(c_int, SD));
        g.int("HQ", @as(c_int, DHQ));
        g.int("HKV", @as(c_int, DHKV));
        g.int("B", @as(c_int, DB));
        g.int("WINDOW", @as(c_int, DWIN));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nl = shape.rows;
        self.q = try host.uniform(a, rng, nl * DHQ * DB * SD, -2, 2, .bfloat16);
        self.kb = try host.uniform(a, rng, nl * DHKV * DB * SD, -2, 2, .bfloat16);
        self.vb = try host.uniform(a, rng, nl * DHKV * DB * SD, -2, 2, .bfloat16);
        for (0..nl) |j| self.rings[j] = try host.uniform(a, rng, 2 * DHKV * lane(shape, j).c * SD, -2, 2, .bfloat16);
        if (fill == .nonfinite) {
            host.plant(self.q, nl * DHQ * DB, SD);
            host.plant(self.vb, nl * DHKV * DB, SD);
        }
        self.rig.reset();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        const meta = try a.alloc(f64, 4 * nl);
        for (0..nl) |j| {
            const l = lane(shape, j);
            meta[4 * j ..][0..4].* = .{ @floatFromInt(l.pos), @floatFromInt(l.n), @floatFromInt(l.c), @floatFromInt(l.kps) };
        }
        self.args[0] = try self.rig.input(.bfloat16, &.{ ci(nl), DHQ, DB, SD }, self.q);
        self.args[1] = try self.rig.input(.bfloat16, &.{ ci(nl), DHKV, DB, SD }, self.kb);
        self.args[2] = try self.rig.input(.bfloat16, &.{ ci(nl), DHKV, DB, SD }, self.vb);
        for (0..dflash2.max_lanes) |j| self.args[3 + j] = if (j < nl) try self.rig.input(.bfloat16, &.{ 1, 2 * DHKV, ci(lane(shape, j).c), SD }, self.rings[j]) else self.args[3];
        self.args[19] = try self.rig.input(.int32, &.{ ci(nl), 4 }, meta);
        self.args[20] = try self.rig.scalar(@floatCast(self.scale));
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return splits(self.shape) * self.shape.rows * DB * DHQ * (SD + 2);
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const a = self.rig.a;
        const nl = self.shape.rows;
        const ns = splits(self.shape);
        const keys = try a.alloc(attn.Key, self.shape.n + DB);
        defer a.free(keys);
        const ends = try a.alloc(usize, self.shape.n + DB);
        defer a.free(ends);
        const terms = try a.alloc(f64, SD);
        defer a.free(terms);
        const eo = try a.alloc(f64, SD);
        defer a.free(eo);
        const qs: f64 = @as(f32, @floatCast(self.scale * LOG2E));
        const parts = ns * nl * DB * DHQ;
        for (0..ns) |s| for (0..nl) |z| for (0..DB) |r| for (0..DHQ) |h| {
            const l = lane(self.shape, z);
            const kvh = h / (DHQ / DHKV);
            const kbeg = s * l.kps;
            const kend = @min(l.n + DB, kbeg + l.kps);
            const q = self.q[((z * DHQ + h) * DB + r) * SD ..][0..SD];
            var n: usize = 0;
            var nb: usize = 0;
            var t0 = kbeg;
            while (t0 < kend) : (t0 += DBK) {
                for (t0..@min(t0 + DBK, kend)) |j| {
                    // Context key j sits at ring slot (pos - n + j) % C; the block's own keys follow it.
                    const own = j >= l.n;
                    const slot = (l.pos - l.n + j) % l.c;
                    const k = if (own) self.kb[((z * DHKV + kvh) * DB + j - l.n) * SD ..][0..SD] else self.rings[z][(kvh * l.c + slot) * SD ..][0..SD];
                    const vrow = if (own) self.vb[((z * DHKV + kvh) * DB + j - l.n) * SD ..][0..SD] else self.rings[z][((DHKV + kvh) * l.c + slot) * SD ..][0..SD];
                    // A context key past the row's window is masked, its value still in the tile's P·V at weight 0.
                    if (!own and l.n + r - j >= DWIN) {
                        keys[n] = .{ .s = -std.math.inf(f64), .on = false, .v = vrow, .ve = &half_sub_row };
                        n += 1;
                        continue;
                    }
                    const d = attn.dot(q, k, qs, SD, 1, sim, terms);
                    var under: f64 = 0;
                    for (q, k) |x, y| under += @abs(x) + @abs(y);
                    keys[n] = .{ .s = d.v, .e = d.e + qs * HALF_SUB * under, .v = vrow, .ve = &half_sub_row };
                    n += 1;
                }
                ends[nb] = n;
                nb += 1;
            }
            const at = ((s * nl + z) * DB + r) * DHQ + h;
            const o = want[at * SD ..][0..SD];
            const st = attn.online(split_soft, .{ .m = @as(f32, -1e30) }, keys[0..n], ends[0..nb], o, eo);
            want[parts * SD + 2 * at] = st.m;
            want[parts * SD + 2 * at + 1] = st.l;
            if (mag) |m| {
                for (m[at * SD ..][0..SD], eo) |*x, e| x.* = host.allowance(e);
                m[parts * SD + 2 * at] = host.allowance(st.em);
                m[parts * SD + 2 * at + 1] = host.allowance(st.el);
            }
        };
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const parts = try dflash2.attnParts(&g, x[0], x[1], x[2], x[3..][0..self.shape.rows], x[19], x[20], @intCast(splits(self.shape)), DWIN);
        return self.rig.bytesOf(&parts);
    }
};

const NAX_DREL = 16;
const nax_launch = metal.Launch{ .name = "msv_inkling2_relattn_nax", .inputs = &.{ "q", "k", "v", "rel", "rproj", "sinks", "GATE", "sizes", "params" }, .outputs = &.{"out"}, .source = source("plugins/inkling2/kernels/relattn_nax.metal"), .header = "#define MULTI 0\n" ++ source("kernels/common/mpp_tensor_ops.metal"), .contiguous = false, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 };
const nax_pass_launch = metal.Launch{ .name = "msv_inkling2_relattn_nax_pass", .inputs = &.{ "q", "k", "v", "rel", "rproj", "sinks", "GATE", "SO_IN", "SML_IN", "sizes", "params" }, .outputs = &.{ "out", "SO_OUT", "SML_OUT" }, .source = source("plugins/inkling2/kernels/relattn_nax.metal"), .header = "#define MULTI 1\n" ++ source("kernels/common/mpp_tensor_ops.metal"), .contiguous = false, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 };
const NAX_ROWS = 16;
const NAX_BK = 32;

const NaxPass = enum { single, first, middle, last };

/// A prompt's rows on the tensor unit: rows = query rows, n = KV heads (3 query heads each), k = keys, the rows at the last
/// `rows` of them; `window` 0 on a global layer. Each SIMD group's 16 rows walk 32-key tiles from their first row's window
/// to their last row, the keys a row may not see entering P V at weight 0.
const RelNax = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &nax_launch,
    arena: std.heap.ArenaAllocator,
    dt: mlx.mlx_dtype,
    window: usize,
    gated: u8 = 0,
    global: bool = false,
    pass: NaxPass = .single,
    shape: Shape = undefined,
    /// `[HQ, L, SD]`, `[HKV, S, SD]` twice, `[L, HQ, NAX_DREL]`, `[R, NAX_DREL]`, `[L, HQ]`.
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    rel: []f64 = &.{},
    rproj: []f64 = &.{},
    sinks: []f64 = &.{},
    gate: []f64 = &.{},
    scale: f64 = @as(f32, 1.0 / @sqrt(@as(f32, SD))),
    log_alpha: f64 = 0.2,
    log_n_floor: usize = 16,
    gate_view: mlx.mlx_array = .{},
    args: [11]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype, window: usize, gated: u8, global: bool) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .dt = dt, .window = window, .gated = gated, .global = global };
    }

    fn initPass(a: std.mem.Allocator, dt: mlx.mlx_dtype, window: usize, gated: u8, global: bool, pass: NaxPass) Self {
        return .{ .rig = metal.Rig.init(a), .launch = &nax_pass_launch, .arena = .init(a), .dt = dt, .window = window, .gated = gated, .global = global, .pass = pass };
    }

    fn isFirst(self: *const Self) bool {
        return self.pass == .single or self.pass == .first;
    }

    fn isLast(self: *const Self) bool {
        return self.pass == .single or self.pass == .last;
    }

    fn passRange(self: *const Self, keys_n: usize) [2]usize {
        if (self.pass == .single) return .{ 0, keys_n };
        const p1 = (keys_n / (3 * NAX_BK)) * NAX_BK;
        const p2 = ((2 * keys_n) / (3 * NAX_BK)) * NAX_BK;
        return switch (self.pass) {
            .single => .{ 0, keys_n },
            .first => .{ 0, p1 },
            .middle => .{ p1, p2 },
            .last => .{ p2, keys_n },
        };
    }

    fn freeGateView(self: *Self) void {
        if (self.gate_view.ctx != null) _ = mlx.mlx_array_free(self.gate_view);
        self.gate_view = .{};
    }

    pub fn deinit(self: *Self) void {
        self.freeGateView();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn sinkDtype(self: *const Self) mlx.mlx_dtype {
        return if (self.gated != 0 or self.global) self.dt else .float32;
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k < shape.rows) return null;
        if (self.pass != .single and shape.k < 3 * NAX_BK) return null;
        const hq: c_int = @intCast(shape.n * SG);
        const rows_c: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ @intCast((shape.rows + 63) / 64 * 128), hq, 1 }, .tg = .{ 128, 1, 1 } };
        if (self.isLast()) {
            if (self.gated != 0)
                g.out(&.{ 1, rows_c, hq * @as(c_int, SD) }, self.dt)
            else
                g.out(&.{ 1, rows_c, hq, @as(c_int, SD) }, self.dt);
            if (self.pass != .single) {
                g.out(&.{1}, .float32);
                g.out(&.{1}, .float32);
                g.unread = 0b110;
            }
        } else {
            g.out(&.{1}, self.dt);
            g.out(&.{ hq, rows_c, @as(c_int, SD) }, .float32);
            g.out(&.{ hq, rows_c, 2 }, .float32);
            g.unread = 0b001;
        }
        g.dtype("T", self.dt);
        g.dtype("ST", self.sinkDtype());
        g.int("D", @as(c_int, SD));
        g.int("HQ", hq);
        g.int("HKV", @as(c_int, @intCast(shape.n)));
        g.int("R", @as(c_int, R));
        g.int("DREL", @as(c_int, NAX_DREL));
        g.int("WINDOW", @as(c_int, @intCast(self.window)));
        g.int("GATED", @as(c_int, self.gated));
        g.int("GLOBAL", @as(c_int, @intFromBool(self.global)));
        if (self.pass != .single) {
            g.int("FIRST", @as(c_int, @intFromBool(self.isFirst())));
            g.int("LAST", @as(c_int, @intFromBool(self.isLast())));
        }
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!@import("../../mlx/device.zig").naxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hq = shape.n * SG;
        self.q = try host.uniform(a, rng, hq * shape.rows * SD, -2, 2, self.dt);
        self.k = try host.uniform(a, rng, shape.n * shape.k * SD, -2, 2, self.dt);
        self.v = try host.uniform(a, rng, shape.n * shape.k * SD, -2, 2, self.dt);
        self.rel = try host.uniform(a, rng, shape.rows * hq * NAX_DREL, -1, 1, self.dt);
        self.rproj = try host.uniform(a, rng, R * NAX_DREL, -0.5, 0.5, self.dt);
        self.sinks = try host.uniform(a, rng, shape.rows * hq, -3, 3, self.sinkDtype());
        if (self.gated == 1) {
            self.gate = try a.alloc(f64, shape.rows * hq * SD);
            for (self.gate) |*v| v.* = spec.roundTo(.f32, 0.02 + 0.97 * rng.float(f64));
        } else if (self.gated == 2) {
            self.gate = try host.uniform(a, rng, shape.rows * hq * SD, -3, 3, self.dt);
        }
        if (fill == .nonfinite) {
            host.plant(self.q, hq * shape.rows, SD);
            host.plant(self.v, shape.n * shape.k, SD);
            // Distinct rows from q/v so non-finite GP tests fast::exp(-float(Gc[i])) on finite attention outputs.
            if (self.gated == 2 and shape.rows >= 8) host.plant(self.gate[4 * hq * SD ..], 4 * hq, SD);
        }
        self.freeGateView();
        self.rig.reset();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        const offset: usize = if (self.global) shape.k - shape.rows else 0;
        const floor: usize = if (self.global) self.log_n_floor else 0;
        const params = try self.rig.input(.float32, &.{2}, &.{ self.scale, if (self.global) self.log_alpha else 0.0 });
        const gate_in = if (self.gated == 2) blk: {
            // Slice GP from a wider row buffer to exercise non-contiguous GATE_strides[1].
            const gdim = hq * SD;
            const stride = gdim + 64;
            const joined = try a.alloc(f64, shape.rows * stride);
            @memset(joined, 0);
            for (0..shape.rows) |r| @memcpy(joined[r * stride ..][0..gdim], self.gate[r * gdim ..][0..gdim]);
            const parent = try self.rig.input(self.dt, &.{ 1, ci(shape.rows), ci(stride) }, joined);
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ 1, ci(shape.rows), ci(gdim) };
            const st = [_]c_int{ 1, 1, 1 };
            var v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&v, parent, &start, 3, &stop, 3, &st, 3, self.rig.stream()));
            try mlx.check(mlx.mlx_array_eval(v));
            self.gate_view = v;
            break :blk v;
        } else if (self.gated == 1)
            try self.rig.input(.float32, &.{ci(shape.rows * hq * SD)}, self.gate)
        else
            try self.rig.input(.float32, &.{16}, &@as([16]f64, @splat(0)));
        const range = self.passRange(shape.k);
        self.args[0..7].* = .{
            try self.rig.input(self.dt, &.{ 1, ci(hq), ci(shape.rows), SD }, self.q),
            try self.rig.input(self.dt, &.{ 1, ci(shape.n), ci(shape.k), SD }, self.k),
            try self.rig.input(self.dt, &.{ 1, ci(shape.n), ci(shape.k), SD }, self.v),
            try self.rig.input(self.dt, &.{ 1, ci(shape.rows), ci(hq), NAX_DREL }, self.rel),
            try self.rig.input(self.dt, &.{ R, NAX_DREL }, self.rproj),
            try self.rig.input(self.sinkDtype(), &.{ 1, ci(shape.rows), ci(hq) }, self.sinks),
            gate_in,
        };
        if (self.pass == .single) {
            self.args[7..9].* = .{
                try self.rig.input(.int32, &.{4}, &.{ @floatFromInt(shape.rows), @floatFromInt(shape.k), @floatFromInt(offset), @floatFromInt(floor) }),
                params,
            };
        } else {
            const so_in, const sml_in = if (self.isFirst()) blk: {
                const dummy = try self.rig.input(.float32, &.{8}, &@as([8]f64, @splat(0)));
                break :blk .{ dummy, dummy };
            } else blk: {
                const state_n = hq * shape.rows * (SD + 2);
                const st_want = try a.alloc(f64, state_n);
                const st_allow = try a.alloc(f64, state_n);
                try self.outputsRange(range[0], false, st_want, st_allow);
                const so_n = hq * shape.rows * SD;
                break :blk .{
                    try self.rig.input(.float32, &.{ ci(hq), ci(shape.rows), SD }, st_want[0..so_n]),
                    try self.rig.input(.float32, &.{ ci(hq), ci(shape.rows), 2 }, st_want[so_n..state_n]),
                };
            };
            self.args[7..11].* = .{
                so_in,
                sml_in,
                try self.rig.input(.int32, &.{6}, &.{ @floatFromInt(shape.rows), @floatFromInt(shape.k), @floatFromInt(offset), @floatFromInt(floor), @floatFromInt(range[0]), @floatFromInt(range[1]) }),
                params,
            };
        }
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, if (self.pass == .single) self.args[0..9] else &self.args);
    }

    pub fn count(self: *const Self) usize {
        if (!self.isLast()) return self.shape.rows * self.shape.n * SG * (SD + 2);
        return self.shape.rows * self.shape.n * SG * SD;
    }

    fn elem(self: *const Self) spec.Elem {
        if (!self.isLast()) return .f32;
        return if (self.dt == .bfloat16) .bf16 else .f16;
    }

    /// Float64's outputs and what the device may differ by: the shared online softmax over each row's tiles (P rounded to
    /// the input type before P V, the 128-term f32 score sums, the fast exp), then the output's own rounding (and gate).
    fn outputs(self: *const Self, want: []f64, allow: []f64) !void {
        const range = self.passRange(self.shape.k);
        try self.outputsRange(range[1], self.isLast(), want, allow);
    }

    fn outputsRange(self: *const Self, k_end_cap: usize, final_out: bool, want: []f64, allow: []f64) !void {
        const a = self.rig.a;
        const l = self.shape.rows;
        const keys_n = self.shape.k;
        const hq = self.shape.n * SG;
        const offset = if (self.global) keys_n - l else 0;
        const keys = try a.alloc(attn.Key, keys_n + NAX_BK);
        defer a.free(keys);
        const ends = try a.alloc(usize, keys_n / NAX_BK + 2);
        defer a.free(ends);
        const terms = try a.alloc(f64, SD);
        defer a.free(terms);
        const o = try a.alloc(f64, SD);
        defer a.free(o);
        const eo = try a.alloc(f64, SD);
        defer a.free(eo);
        const qs: f64 = @as(f32, @floatCast(self.scale * LOG2E));
        const wide = self.dt == .bfloat16;
        const soft = attn.Soft{ .base2 = true, .p_unit = if (wide) 0x1p-8 else 0x1p-11, .p_abs = if (wide) 0 else 0x1p-25 };
        const out_unit: f64 = if (wide) 0x1p-8 else 0x1p-11;
        const so_n = hq * l * SD;
        for (0..l) |r| for (0..hq) |h| {
            const kv = h / SG;
            const at = keys_n - l + r;
            const tau: f64 = if (self.global and offset + 1 + r > self.log_n_floor)
                @as(f32, @floatCast(1.0 + self.log_alpha * @log(@as(f64, @floatFromInt(offset + 1 + r)) / @as(f64, @floatFromInt(self.log_n_floor)))))
            else
                1.0;
            // The tile this row's SIMD group walks: its first row's window start to its last row's position.
            const g0 = r / NAX_ROWS * NAX_ROWS;
            const d0 = keys_n - l + g0;
            const d_last = keys_n - l + @min(g0 + NAX_ROWS, l) - 1;
            const pass_end = @min(d_last + 1, k_end_cap);
            const k_begin: usize = if (self.window > 0 and d0 + 1 > self.window) (d0 + 1 - self.window) / NAX_BK * NAX_BK else 0;
            const q = self.q[(h * l + r) * SD ..][0..SD];
            var n: usize = 0;
            var nb: usize = 0;
            var t0 = k_begin;
            while (t0 < pass_end) : (t0 += NAX_BK) {
                for (t0..@min(t0 + NAX_BK, keys_n)) |j| {
                    const vrow = self.v[(kv * keys_n + j) * SD ..][0..SD];
                    if (j >= pass_end or j > at or (self.window > 0 and at - j >= self.window)) {
                        keys[n] = .{ .s = -std.math.inf(f64), .on = false, .v = vrow };
                        n += 1;
                        continue;
                    }
                    const k = self.k[(kv * keys_n + j) * SD ..][0..SD];
                    const d = attn.dot(q, k, qs, SD, 1, null, terms);
                    var b: f64 = 0;
                    var bmag: f64 = 0;
                    if (at - j < R) {
                        const rs = self.rel[(r * hq + h) * NAX_DREL ..][0..NAX_DREL];
                        const rp = self.rproj[(at - j) * NAX_DREL ..][0..NAX_DREL];
                        for (rs, rp) |rx, ry| {
                            const t = rx * ry;
                            b += t;
                            bmag += @abs(t);
                        }
                        b *= LOG2E;
                        bmag *= LOG2E;
                    }
                    const sv = (d.v + b) * tau;
                    const se = (d.e + host.U * (@as(f64, NAX_DREL + 2) * bmag + @abs(d.v + b))) * tau + host.U * @abs(sv);
                    keys[n] = .{ .s = sv, .e = se, .v = vrow };
                    n += 1;
                }
                ends[nb] = n;
                nb += 1;
            }
            const row = attn.online(soft, .{ .m = @as(f32, @floatCast(self.sinks[r * hq + h] * LOG2E)), .l = 1 }, keys[0..n], ends[0..nb], o, eo);
            if (!final_out) {
                const base = (h * l + r) * SD;
                for (o, eo, 0..) |x, e, c| {
                    want[base + c] = x;
                    allow[base + c] = host.allowance(e) + host.U * @abs(x);
                }
                const ml = so_n + (h * l + r) * 2;
                want[ml] = row.m;
                want[ml + 1] = row.l;
                allow[ml] = host.allowance(row.em) + host.U * @abs(row.m);
                allow[ml + 1] = host.allowance(row.el) + host.U * @abs(row.l);
                continue;
            }
            attn.normalize(row, o, eo);
            for (o, eo, 0..) |x, e, c| {
                const i = (r * hq + h) * SD + c;
                if (self.gated != 0) {
                    const gv = if (self.gated == 2) 1.0 / (1.0 + @exp(-self.gate[i])) else self.gate[i];
                    const xv = spec.roundTo(self.elem(), x) * gv;
                    want[i] = xv;
                    allow[i] = (e + out_unit * @abs(x)) * @abs(gv) + (if (self.gated == 2) 4 * host.U * @abs(x) else 0) + out_unit * @abs(xv);
                } else {
                    want[i] = x;
                    allow[i] = e + out_unit * @abs(x);
                }
            }
        };
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.outputs(want, mag);
    }

    /// The rule: within the allowance of `outputs`, in the float64 output's class (a planted NaN or infinity reaches every
    /// row whose tiles hold it, a masked key's value included).
    pub fn check(self: *Self, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        try self.outputs(buf[0..n], buf[n .. 2 * n]);
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(self.elem(), self.rig.outputBytes(), i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        if (self.pass != .single) {
            const range = self.passRange(self.shape.k);
            const o = try kernels.naxReadPassSlice(
                &g,
                null,
                x[0],
                x[1],
                x[2],
                x[3],
                x[4],
                x[5],
                if (self.gated != 0) x[6] else null,
                self.gated == 2,
                @intCast(self.window),
                self.global,
                @intCast(if (self.global) self.shape.k - self.shape.rows else 0),
                @intCast(if (self.global) self.log_n_floor else 0),
                if (self.global) @floatCast(self.log_alpha) else 0.0,
                x[7],
                x[8],
                @intCast(range[0]),
                @intCast(range[1]),
                self.isFirst(),
                self.isLast(),
            );
            return if (self.isLast()) self.rig.bytesOf(&.{o[0]}) else self.rig.bytesOf(&.{ o[1], o[2] });
        }
        const out = if (self.gated == 0 and !self.global)
            try kernels.naxRead(&g, x[0], x[1], x[2], x[3], x[4], x[5], @intCast(self.window))
        else
            try kernels.naxReadFullMode(
                &g,
                null,
                x[0],
                x[1],
                x[2],
                x[3],
                x[4],
                x[5],
                if (self.gated != 0) x[6] else null,
                self.gated == 2,
                @intCast(self.window),
                self.global,
                @intCast(if (self.global) self.shape.k - self.shape.rows else 0),
                @intCast(if (self.global) self.log_n_floor else 0),
                if (self.global) @floatCast(self.log_alpha) else 0.0,
            );
        return self.rig.bytesOf(&.{out});
    }
};

const relsplit_nax_launch = metal.Launch{
    .name = "msv_inkling2_relsplit_nax",
    .inputs = &.{ "q", "k0", "k1", "k2", "k3", "v0", "v1", "v2", "v3", "q0", "q1", "q2", "q3", "kb", "vb", "rel", "sinks", "GATE", "TMETA", "sizes", "params" },
    .outputs = &.{ "PART", "ML", "OUT" },
    .source = source("plugins/inkling2/kernels/relsplit_nax.metal"),
    .header = source("kernels/common/mpp_tensor_ops.metal"),
    .contiguous = false,
    // Dual BK x D bf16 staging tiles (Ks_v + Vs_v) when BITS > 0; eliminated when BITS == 0.
    .tg_bytes = 2 * NAX_BK * SD * 2,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

const relsplit_lanes_launch = metal.Launch{
    .name = "msv_inkling2_relsplit_lanes",
    .inputs = relsplit_nax_launch.inputs,
    .outputs = relsplit_nax_launch.outputs,
    .source = source("plugins/inkling2/kernels/relsplit_lanes.metal"),
    .header = kernels.lanes_header,
    .contiguous = false,
    // Ks [D x 24] and Vs [16 x (D + 8)] at the float element.
    .tg_bytes = (SD * 24 + 16 * (SD + 8)) * 4,
    .m1 = 1024,
    .m2 = 1024,
};

/// `RelSplitNax`'s read on a GPU without NAX (`relsplit_lanes.metal`, 16-key tiles): same shapes, same reference.
/// Single-split (`DIRECT=1`) NAX verify read over dense (`bits == 0`, up to 4 lanes) or affine-quantized (`bits == 4|8`,
/// up to 2 lanes) cached KV and dense own keys: rows = verify rows L (2..16), n = lanes, k = cached keys per lane.
const RelSplitNax = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &relsplit_nax_launch,
    arena: std.heap.ArenaAllocator,
    bits: u32,
    gs: usize,
    window: usize,
    lanes: bool = false,
    shape: Shape = undefined,
    q: []f64 = &.{},
    kb: []f64 = &.{},
    vb: []f64 = &.{},
    rel: []f64 = &.{},
    sinks: []f64 = &.{},
    gate: []f64 = &.{},
    kd: [kernels.nax_lanes][]f64 = undefined,
    vd: [kernels.nax_lanes][]f64 = undefined,
    kq: [kernels.nax_quant_lanes]host.Quant = undefined,
    vq: [kernels.nax_quant_lanes]host.Quant = undefined,
    scale: f64 = @as(f32, 1.0 / @sqrt(@as(f32, SD))),
    log_alpha: f64 = 0.2,
    log_n_floor: usize = 16,
    args: [21]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    const Self = @This();
    const HQS = SHKV * SG;

    fn init(a: std.mem.Allocator, bits: u32, gs: usize, window: usize) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .bits = bits, .gs = gs, .window = window };
    }

    fn initLanes(a: std.mem.Allocator, bits: u32, gs: usize, window: usize) Self {
        var s = init(a, bits, gs, window);
        s.lanes = true;
        s.launch = &relsplit_lanes_launch;
        return s;
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn tile(self: *const Self) usize {
        return if (self.lanes) 16 else NAX_BK;
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const max_l: usize = if (self.bits == 0) kernels.nax_lanes else kernels.nax_quant_lanes;
        if (shape.rows < 2 or shape.rows > kernels.open_rows or shape.n == 0 or shape.n > max_l or shape.k == 0) return null;
        if (self.bits == 0) {
            if (shape.k * SHKV * SD * 2 < 4096 or shape.rows * SHKV * SD * 2 < 4096) return null;
        } else {
            if (shape.k * SHKV * (SD / self.gs) < 8 or shape.n * shape.rows * SHKV * SD * 2 < 4096) return null;
        }
        const total = shape.k + shape.rows;
        const first: usize = if (self.window > 0 and total + 1 > shape.rows + self.window) total + 1 - shape.rows - self.window else 0;
        const span = total - first;
        const kps: usize = @intCast(kernels.splitKps(@intCast(span), shape.n));
        if ((span + kps - 1) / kps != 1) return null;
        const rows: c_int = @intCast(shape.n * shape.rows);
        var g = metal.Geometry{ .grid = .{ 32 * SG, SHKV, @intCast(shape.n) }, .tg = .{ 32 * SG, 1, 1 } };
        g.out(&.{1}, .float32);
        g.out(&.{1}, .float32);
        g.out(&.{ 1, rows, HQS * SD }, .bfloat16);
        g.unread = 0b011;
        g.dtype("T", .bfloat16);
        g.dtype("ST", .bfloat16);
        g.int("D", @as(c_int, SD));
        g.int("HQ", @as(c_int, HQS));
        g.int("HKV", @as(c_int, SHKV));
        g.int("R", @as(c_int, R));
        g.int("WINDOW", @as(c_int, @intCast(self.window)));
        g.int("GLOBAL", @as(c_int, @intFromBool(self.window == 0)));
        g.int("DIRECT", @as(c_int, 1));
        g.int("TREE", @as(c_int, 0));
        g.int("BITS", @as(c_int, @intCast(self.bits)));
        g.int("GS", @as(c_int, @intCast(self.gs)));
        if (self.lanes) g.int("NR", @as(c_int, if (shape.rows > 8) 2 else 1));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        // The wrapper reads on the tensor unit where there is one, so the lanes kernel is proven only off it.
        if (@import("../../mlx/device.zig").naxAvailable() == self.lanes) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const l = shape.rows;
        const nl = shape.n;
        const cached = shape.k;
        const li = nl * l;
        self.q = try host.uniform(a, rng, li * HQS * SD, -2, 2, .bfloat16);
        self.kb = try host.uniform(a, rng, SHKV * li * SD, -2, 2, .bfloat16);
        self.vb = try host.uniform(a, rng, SHKV * li * SD, -2, 2, .bfloat16);
        self.rel = try host.uniform(a, rng, li * HQS * R, -2, 2, .bfloat16);
        self.sinks = try host.uniform(a, rng, li * HQS, -3, 3, .bfloat16);
        self.gate = try a.alloc(f64, li * HQS * SD);
        for (self.gate) |*v| v.* = spec.roundTo(.f32, 0.02 + 0.97 * rng.float(f64));
        if (self.bits == 0) {
            for (0..nl) |z| {
                self.kd[z] = try host.uniform(a, rng, SHKV * cached * SD, -2, 2, .bfloat16);
                self.vd[z] = try host.uniform(a, rng, SHKV * cached * SD, -2, 2, .bfloat16);
            }
        } else {
            for (0..nl) |z| {
                self.kq[z] = try host.quantize(a, rng, SHKV * cached, SD, self.bits, self.gs, .bfloat16);
                self.vq[z] = try host.quantize(a, rng, SHKV * cached, SD, self.bits, self.gs, .bfloat16);
            }
        }
        if (fill == .nonfinite) {
            host.plant(self.q, li * HQS, SD);
            host.plant(self.vb, SHKV * li, SD);
        }
        self.rig.reset();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        var in_k: [4]mlx.mlx_array = undefined;
        var in_v: [4]mlx.mlx_array = undefined;
        var in_q: [4]mlx.mlx_array = undefined;
        if (self.bits == 0) {
            for (0..nl) |z| {
                in_k[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), SD }, self.kd[z]);
                in_v[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), SD }, self.vd[z]);
            }
            for (nl..4) |z| {
                in_k[z] = in_k[0];
                in_v[z] = in_v[0];
            }
            in_q = .{ in_k[0], in_k[0], in_k[0], in_k[0] };
        } else {
            const q_w = SD * self.bits / 32;
            const sc_w = SD / self.gs;
            var kq_a: [2]mlx.mlx_array = undefined;
            var ks_a: [2]mlx.mlx_array = undefined;
            var kb_a: [2]mlx.mlx_array = undefined;
            var vq_a: [2]mlx.mlx_array = undefined;
            var vs_a: [2]mlx.mlx_array = undefined;
            var vb_a: [2]mlx.mlx_array = undefined;
            for (0..nl) |z| {
                kq_a[z] = try self.rig.input(.uint32, &.{ 1, SHKV, ci(cached), ci(q_w) }, self.kq[z].words);
                ks_a[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), ci(sc_w) }, self.kq[z].scales);
                kb_a[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), ci(sc_w) }, self.kq[z].biases);
                vq_a[z] = try self.rig.input(.uint32, &.{ 1, SHKV, ci(cached), ci(q_w) }, self.vq[z].words);
                vs_a[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), ci(sc_w) }, self.vq[z].scales);
                vb_a[z] = try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(cached), ci(sc_w) }, self.vq[z].biases);
            }
            if (nl == 1) {
                kq_a[1] = kq_a[0];
                ks_a[1] = ks_a[0];
                kb_a[1] = kb_a[0];
                vq_a[1] = vq_a[0];
                vs_a[1] = vs_a[0];
                vb_a[1] = vb_a[0];
            }
            in_k = .{ kq_a[0], kq_a[1], ks_a[0], ks_a[1] };
            in_v = .{ vq_a[0], vq_a[1], kb_a[0], kb_a[1] };
            in_q = .{ vs_a[0], vs_a[1], vb_a[0], vb_a[1] };
        }
        const total = cached + l;
        const first: usize = if (self.window > 0 and total + 1 > l + self.window) total + 1 - l - self.window else 0;
        const kps: usize = @intCast(kernels.splitKps(@intCast(total - first), nl));
        var sizes: [35]f64 = @splat(0);
        for (0..nl) |z| {
            sizes[z * 8 ..][0..7].* = .{ @floatFromInt(l), @floatFromInt(total), @floatFromInt(first), @floatFromInt(cached), @floatFromInt(cached), @floatFromInt(z * l), @floatFromInt(z * l) };
        }
        sizes[32] = @floatFromInt(kps);
        sizes[33] = @floatFromInt(self.log_n_floor);
        sizes[34] = @floatFromInt(li);
        self.args = .{
            try self.rig.input(.bfloat16, &.{ 1, ci(li), HQS, SD }, self.q),
            in_k[0],                                                         in_k[1], in_k[2], in_k[3],
            in_v[0],                                                         in_v[1], in_v[2], in_v[3],
            in_q[0],                                                         in_q[1], in_q[2], in_q[3],
            try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(li), SD }, self.kb),
            try self.rig.input(.bfloat16, &.{ 1, SHKV, ci(li), SD }, self.vb),
            try self.rig.input(.bfloat16, &.{ 1, ci(li), HQS, R }, self.rel),
            try self.rig.input(.bfloat16, &.{ 1, ci(li), HQS }, self.sinks),
            try self.rig.input(.float32, &.{ci(li * HQS * SD)}, self.gate),
            try self.rig.input(.int32, &.{ 1, 2 }, &.{ 0, 0 }),
            try self.rig.input(.int32, &.{35}, &sizes),
            try self.rig.input(.float32, &.{2}, &.{ self.scale, self.log_alpha }),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return self.shape.n * self.shape.rows * HQS * SD;
    }

    fn outputs(self: *const Self, want: []f64, allow: []f64) !void {
        const a = self.rig.a;
        const l = self.shape.rows;
        const nl = self.shape.n;
        const cached = self.shape.k;
        const total = cached + l;
        const li = nl * l;
        const bk = self.tile();
        const keys = try a.alloc(attn.Key, total + bk);
        defer a.free(keys);
        const ends = try a.alloc(usize, total / bk + 4);
        defer a.free(ends);
        const terms = try a.alloc(f64, SD);
        defer a.free(terms);
        const o = try a.alloc(f64, SD);
        defer a.free(o);
        const eo = try a.alloc(f64, SD);
        defer a.free(eo);
        const kbuf = try a.alloc(f64, total * SD);
        defer a.free(kbuf);
        const vbuf = try a.alloc(f64, total * SD);
        defer a.free(vbuf);
        const qs: f64 = @as(f32, @floatCast(self.scale * LOG2E));
        const soft = attn.Soft{ .base2 = true, .p_unit = 0x1p-8, .p_abs = 0 };
        const out_unit: f64 = 0x1p-8;
        for (0..nl) |z| for (0..l) |r| for (0..HQS) |h| {
            const kv = h / SG;
            const at = cached + r;
            const row_in = z * l + r;
            const tau: f64 = if (self.window == 0 and cached + 1 + r > self.log_n_floor)
                @as(f32, @floatCast(1.0 + self.log_alpha * @log(@as(f64, @floatFromInt(cached + 1 + r)) / @as(f64, @floatFromInt(self.log_n_floor)))))
            else
                1.0;
            const q = self.q[(row_in * HQS + h) * SD ..][0..SD];
            var n: usize = 0;
            var nb: usize = 0;
            var t0: usize = 0;
            while (t0 < cached) : (t0 += bk) {
                for (t0..@min(t0 + bk, cached)) |j| {
                    const kr = if (self.bits == 0) self.kd[z][(kv * cached + j) * SD ..][0..SD] else blk: {
                        const dst = kbuf[j * SD ..][0..SD];
                        for (dst, self.kq[z].w[(kv * cached + j) * SD ..][0..SD]) |*d_, s_| d_.* = spec.roundTo(.bf16, s_);
                        break :blk dst;
                    };
                    const vr = if (self.bits == 0) self.vd[z][(kv * cached + j) * SD ..][0..SD] else blk: {
                        const dst = vbuf[j * SD ..][0..SD];
                        for (dst, self.vq[z].w[(kv * cached + j) * SD ..][0..SD]) |*d_, s_| d_.* = spec.roundTo(.bf16, s_);
                        break :blk dst;
                    };
                    if (self.window > 0 and at - j >= self.window) {
                        keys[n] = .{ .s = -std.math.inf(f64), .on = false, .v = vr };
                        n += 1;
                        continue;
                    }
                    const d = attn.dot(q, kr, qs, SD, 1, null, terms);
                    const b: f64 = if (at - j < R) self.rel[(row_in * HQS + h) * R + (at - j)] * LOG2E else 0;
                    const sv = (d.v + b) * tau;
                    const se = (d.e + host.U * (@abs(b) + @abs(d.v + b))) * tau + host.U * @abs(sv);
                    keys[n] = .{ .s = sv, .e = se, .v = vr };
                    n += 1;
                }
                ends[nb] = n;
                nb += 1;
            }
            var o0: usize = 0;
            while (o0 < l) : (o0 += bk) {
                for (o0..@min(o0 + bk, l)) |j| {
                    const col = cached + j;
                    const vrow = self.vb[(kv * li + z * l + j) * SD ..][0..SD];
                    if (col > at or (self.window > 0 and at - col >= self.window)) {
                        keys[n] = .{ .s = -std.math.inf(f64), .on = false, .v = vrow };
                        n += 1;
                        continue;
                    }
                    const krow = self.kb[(kv * li + z * l + j) * SD ..][0..SD];
                    const d = attn.dot(q, krow, qs, SD, 1, null, terms);
                    const b: f64 = if (at - col < R) self.rel[(row_in * HQS + h) * R + (at - col)] * LOG2E else 0;
                    const sv = (d.v + b) * tau;
                    const se = (d.e + host.U * (@abs(b) + @abs(d.v + b))) * tau + host.U * @abs(sv);
                    keys[n] = .{ .s = sv, .e = se, .v = vrow };
                    n += 1;
                }
                ends[nb] = n;
                nb += 1;
            }
            const row = attn.online(soft, .{ .m = @as(f32, @floatCast(self.sinks[row_in * HQS + h] * LOG2E)), .l = 1 }, keys[0..n], ends[0..nb], o, eo);
            attn.normalize(row, o, eo);
            for (o, eo, 0..) |x, e, c| {
                const i = (row_in * HQS + h) * SD + c;
                const gv = self.gate[i];
                const xv = spec.roundTo(.bf16, x) * gv;
                want[i] = xv;
                allow[i] = (e + out_unit * @abs(x)) * @abs(gv) + out_unit * @abs(xv);
            }
        };
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.outputs(want, mag);
    }

    pub fn check(self: *Self, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        try self.outputs(buf[0..n], buf[n .. 2 * n]);
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(.bf16, self.rig.outputBytes(), i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const nl = self.shape.n;
        var cfg = std.mem.zeroes(config.Config);
        cfg.num_attention_heads = HQS;
        cfg.num_key_value_heads = SHKV;
        cfg.head_dim = SD;
        cfg.sliding_window = @intCast(if (self.window > 0) self.window else 1024);
        cfg.log_n_floor = @intCast(self.log_n_floor);
        cfg.log_alpha = @floatCast(self.log_alpha);
        const eye = try self.rig.a.alloc(f32, R * R);
        defer self.rig.a.free(eye);
        @memset(eye, 0);
        for (0..R) |i| eye[i * R + i] = 1;
        var L: layers.Layer = undefined;
        L.global = self.window == 0;
        L.rel_proj = try g.astype(try g.fromSlice(f32, eye, &.{ R, R }), .bfloat16);
        var offsets: [kernels.nax_lanes]c_int = undefined;
        for (0..nl) |z| offsets[z] = @intCast(self.shape.k);
        const out = if (self.bits == 0) blk: {
            const rows: c_int = @intCast(self.shape.rows);
            break :blk (if (self.lanes)
                try kernels.splitReadLanesM4(&g, &L, &cfg, x[0], x[15], x[16], x[1 .. 1 + nl], x[5 .. 5 + nl], .{ x[13], x[14] }, offsets[0..nl], x[17], rows, null)
            else
                try kernels.splitReadNaxLanesTree(&g, &L, &cfg, x[0], x[15], x[16], x[1 .. 1 + nl], x[5 .. 5 + nl], .{ x[13], x[14] }, offsets[0..nl], x[17], rows, null)) orelse return error.TestUnexpectedResult;
        } else blk: {
            var views: [kernels.nax_quant_lanes]abi.KvView = undefined;
            for (0..nl) |z| views[z] = .{
                .bits = @intCast(self.bits),
                .group_size = @intCast(self.gs),
                .packed_reads = true,
                .k_q = .{ .ctx = x[1 + z].ctx },
                .k_scales = .{ .ctx = x[3 + z].ctx },
                .k_biases = .{ .ctx = x[7 + z].ctx },
                .v_q = .{ .ctx = x[5 + z].ctx },
                .v_scales = .{ .ctx = x[9 + z].ctx },
                .v_biases = .{ .ctx = x[11 + z].ctx },
            };
            break :blk (try kernels.splitReadNaxQuantLanesTree(&g, &L, &cfg, x[0], x[15], x[16], views[0..nl], .{ x[13], x[14] }, offsets[0..nl], x[17], @intCast(self.shape.rows), null)) orelse return error.TestUnexpectedResult;
        };
        return self.rig.bytesOf(&.{out});
    }
};

const slots_launch = metal.Launch{
    .name = "msv_inkling2_relslots",
    .inputs = &.{ "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "rel", "sinks", "KEYS", "scale" },
    .outputs = &.{ "PART", "ML" },
    .source = source("plugins/inkling2/kernels/relslots.metal"),
    .contiguous = false,
    // sm, sl [NSG][G] and so [NSG][G][D] f32 at 8 groups of 3 heads.
    .tg_bytes = 4 * (2 * 8 * SG + 8 * SG * SD),
    .m1 = 1024,
    .m2 = 1024,
};
const slots_nax_launch = metal.Launch{
    .name = "msv_inkling2_relslots_nax",
    .inputs = &.{ "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "rel", "sinks", "GATE", "sizes" },
    .outputs = &.{ "PART", "ML" },
    .source = source("plugins/inkling2/kernels/relslots_nax.metal"),
    .contiguous = false,
    .tg_bytes = 4 * (2 * 8 * SG + 8 * SG * SD),
    .m1 = 1024,
    .m2 = 1024,
};
/// The KV heads and SIMD groups.
const SHKV = 8;
const SLOT_NSG = 8;

/// Batched slots' one-row reads, each behind its own cache: dense (`bits == 0`) takes `rows` = slots (1..8),
/// `n` = slot 0's keys; quantized (`bits > 0`) swaps `rows` = slot 0's keys, `n` = slots (1..2) so Gate 1's row clamp
/// stays within 2 slots; slot i holds `37 * i` more keys, `k` = window (0 global). Multi-split emits PART + ML f32;
/// `direct` (NAX only) emits gated PART `[1, slots, HQ * SD]` bf16 with ML unread.
const RelSlots = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &slots_launch,
    arena: std.heap.ArenaAllocator,
    nax: bool = false,
    bits: u32 = 0,
    gs: usize = 1,
    direct: bool = false,
    shape: Shape = undefined,
    /// `[NS, HQ, SD]`, `[NS, HQ, R]`, `[NS, HQ]`, `[NS * HQ * SD]`; slot i's K and V `[HKV, keys_i, SD]`.
    q: []f64 = &.{},
    rel: []f64 = &.{},
    sinks: []f64 = &.{},
    gate: []f64 = &.{},
    k: [8][]f64 = undefined,
    v: [8][]f64 = undefined,
    kq: [2]host.Quant = undefined,
    vq: [2]host.Quant = undefined,
    scale: f64 = @as(f32, 1.0 / @sqrt(@as(f32, SD))),
    owned: [16]mlx.mlx_array = @splat(.{ .ctx = null }),
    args: [21]mlx.mlx_array = undefined,

    const Self = @This();
    const HQS = SHKV * SG;

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    fn initNax(a: std.mem.Allocator, bits: u32, gs: usize, direct: bool) Self {
        return .{ .rig = metal.Rig.init(a), .launch = &slots_nax_launch, .arena = .init(a), .nax = true, .bits = bits, .gs = gs, .direct = direct };
    }

    fn freeOwned(self: *Self) void {
        for (&self.owned) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    pub fn deinit(self: *Self) void {
        self.freeOwned();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn nsOf(self: *const Self, shape: Shape) usize {
        return if (self.bits > 0) shape.n else shape.rows;
    }

    fn keys(self: *const Self, shape: Shape, slot: usize) usize {
        const base = if (self.bits > 0) shape.rows else shape.n;
        return base + 37 * slot;
    }

    fn first(self: *const Self, shape: Shape, slot: usize) usize {
        const n = self.keys(shape, slot);
        return if (shape.k > 0 and n > shape.k) n - shape.k else 0;
    }

    fn mostSeen(self: *const Self, shape: Shape) usize {
        var most: usize = 1;
        for (0..self.nsOf(shape)) |i| most = @max(most, self.keys(shape, i) - self.first(shape, i));
        return most;
    }

    fn kpsOf(self: *const Self, shape: Shape) usize {
        return @intCast(kernels.slotKps(@intCast(self.mostSeen(shape)), self.nsOf(shape)));
    }

    fn splits(self: *const Self, shape: Shape) usize {
        const kps = self.kpsOf(shape);
        return @max(1, (self.mostSeen(shape) + kps - 1) / kps);
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const max_ns: usize = if (self.bits > 0) kernels.slots_quant_per_read else kernels.slots_per_read;
        const ns_u = self.nsOf(shape);
        const base = if (self.bits > 0) shape.rows else shape.n;
        if (ns_u == 0 or ns_u > max_ns or base == 0) return null;
        if (self.bits > 0 and base * SHKV * (SD / self.gs) < 8) return null;
        const nsp = self.splits(shape);
        if (self.direct and nsp != 1) return null;
        const ns = cint(nsp);
        const lh = cint(ns_u * HQS);
        var g = metal.Geometry{ .grid = .{ ns * 32 * SLOT_NSG, SHKV, cint(ns_u) }, .tg = .{ 32 * SLOT_NSG, 1, 1 } };
        if (self.direct) {
            g.out(&.{ 1, cint(ns_u), HQS * SD }, .bfloat16);
            g.out(&.{1}, .float32);
            g.unread = 0b10;
        } else {
            g.out(&.{ ns, lh, SD }, .float32);
            g.out(&.{ ns, lh, 2 }, .float32);
        }
        g.dtype("T", .bfloat16);
        if (self.nax) {
            g.dtype("ST", .bfloat16);
            g.int("D", @as(c_int, SD));
            g.int("HQ", @as(c_int, HQS));
            g.int("HKV", @as(c_int, SHKV));
            g.int("R", @as(c_int, R));
            g.int("NSG", @as(c_int, SLOT_NSG));
            g.int("WINDOW", cint(shape.k));
            g.int("BITS", cint(self.bits));
            g.int("GS", cint(self.gs));
            g.int("DIRECT", @as(c_int, @intFromBool(self.direct)));
        } else {
            g.int("D", @as(c_int, SD));
            g.int("HQ", @as(c_int, HQS));
            g.int("HKV", @as(c_int, SHKV));
            g.int("R", @as(c_int, R));
            g.int("NS", cint(ns_u));
            g.int("NSG", @as(c_int, SLOT_NSG));
            g.int("WINDOW", cint(shape.k));
        }
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (self.nax and !@import("../../mlx/device.zig").naxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        self.freeOwned();
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const ns = self.nsOf(shape);
        self.q = try host.uniform(a, rng, ns * HQS * SD, -0.5, 0.5, .bfloat16);
        self.rel = try host.uniform(a, rng, ns * HQS * R, -2, 2, .bfloat16);
        self.sinks = try host.uniform(a, rng, ns * HQS, -3, 3, .float32);
        self.gate = try a.alloc(f64, ns * HQS * SD);
        for (self.gate) |*v| v.* = spec.roundTo(.f32, 0.02 + 0.97 * rng.float(f64));
        if (self.bits == 0) {
            for (0..ns) |i| {
                self.k[i] = try host.uniform(a, rng, SHKV * self.keys(shape, i) * SD, -2, 2, .bfloat16);
                self.v[i] = try host.uniform(a, rng, SHKV * self.keys(shape, i) * SD, -2, 2, .bfloat16);
            }
        } else {
            for (0..ns) |i| {
                self.kq[i] = try host.quantize(a, rng, SHKV * self.keys(shape, i), SD, self.bits, self.gs, .bfloat16);
                self.vq[i] = try host.quantize(a, rng, SHKV * self.keys(shape, i), SD, self.bits, self.gs, .bfloat16);
            }
        }
        if (fill == .nonfinite) {
            host.plant(self.q, ns * HQS, SD);
            if (self.bits == 0) host.plant(self.v[0], SHKV * self.keys(shape, 0), SD);
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ 1, cint(ns), HQS, SD }, self.q);
        if (self.bits == 0) {
            // Each slot's K and V a view of the first keys of a longer buffer, as a cache holds them.
            var pad = std.Random.DefaultPrng.init(91);
            var views: [16]mlx.mlx_array = undefined;
            for (0..ns) |i| for ([_][]const f64{ self.k[i], self.v[i] }, 0..) |src, kvi| {
                const n = self.keys(shape, i);
                const cap = n + 24;
                const buf = try host.uniform(a, pad.random(), SHKV * cap * SD, -1, 1, .bfloat16);
                for (0..SHKV) |h| @memcpy(buf[h * cap * SD ..][0 .. n * SD], src[h * n * SD ..][0 .. n * SD]);
                const full = try self.rig.input(.bfloat16, &.{ 1, SHKV, cint(cap), SD }, buf);
                const at = 2 * i + kvi;
                self.owned[at] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&self.owned[at], full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, SHKV, cint(n), SD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, self.rig.stream()));
                views[at] = self.owned[at];
            };
            for (0..8) |j| {
                const i = if (j < ns) j else 0;
                self.args[1 + j] = views[2 * i];
                self.args[9 + j] = views[2 * i + 1];
            }
        } else {
            const q_w = SD * self.bits / 32;
            const sc_w = SD / self.gs;
            var kq_a: [2]mlx.mlx_array = undefined;
            var ks_a: [2]mlx.mlx_array = undefined;
            var kb_a: [2]mlx.mlx_array = undefined;
            var vq_a: [2]mlx.mlx_array = undefined;
            var vs_a: [2]mlx.mlx_array = undefined;
            var vb_a: [2]mlx.mlx_array = undefined;
            for (0..ns) |i| {
                const n = self.keys(shape, i);
                kq_a[i] = try self.rig.input(.uint32, &.{ 1, SHKV, cint(n), cint(q_w) }, self.kq[i].words);
                ks_a[i] = try self.rig.input(.bfloat16, &.{ 1, SHKV, cint(n), cint(sc_w) }, self.kq[i].scales);
                kb_a[i] = try self.rig.input(.bfloat16, &.{ 1, SHKV, cint(n), cint(sc_w) }, self.kq[i].biases);
                vq_a[i] = try self.rig.input(.uint32, &.{ 1, SHKV, cint(n), cint(q_w) }, self.vq[i].words);
                vs_a[i] = try self.rig.input(.bfloat16, &.{ 1, SHKV, cint(n), cint(sc_w) }, self.vq[i].scales);
                vb_a[i] = try self.rig.input(.bfloat16, &.{ 1, SHKV, cint(n), cint(sc_w) }, self.vq[i].biases);
            }
            if (ns == 1) {
                kq_a[1] = kq_a[0];
                ks_a[1] = ks_a[0];
                kb_a[1] = kb_a[0];
                vq_a[1] = vq_a[0];
                vs_a[1] = vs_a[0];
                vb_a[1] = vb_a[0];
            }
            self.args[1..9].* = .{ kq_a[0], kq_a[1], ks_a[0], ks_a[1], vs_a[0], vs_a[1], kq_a[0], kq_a[0] };
            self.args[9..17].* = .{ vq_a[0], vq_a[1], kb_a[0], kb_a[1], vb_a[0], vb_a[1], vq_a[0], vq_a[0] };
        }
        self.args[17] = try self.rig.input(.bfloat16, &.{ 1, cint(ns), HQS, R }, self.rel);
        self.args[18] = try self.rig.input(.float32, &.{ 1, cint(ns), HQS }, self.sinks);
        if (self.nax) {
            var sizes: [11]f64 = @splat(0);
            for (0..ns) |i| sizes[i] = @floatFromInt(self.keys(shape, i));
            sizes[8] = @floatFromInt(self.kpsOf(shape));
            const sc_bits: i32 = @bitCast(@as(f32, @floatCast(self.scale)));
            sizes[9] = @floatFromInt(sc_bits);
            sizes[10] = @floatFromInt(ns);
            self.args[19] = try self.rig.input(.float32, &.{cint(ns * HQS * SD)}, self.gate);
            self.args[20] = try self.rig.input(.int32, &.{11}, &sizes);
        } else {
            var ks_f: [9]f64 = undefined;
            for (0..ns) |i| ks_f[i] = @floatFromInt(self.keys(shape, i));
            ks_f[ns] = @floatFromInt(self.kpsOf(shape));
            self.args[19] = try self.rig.input(.int32, &.{cint(ns + 1)}, ks_f[0 .. ns + 1]);
            self.args[20] = try self.rig.scalar(@floatCast(self.scale));
        }
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        if (self.direct) return self.nsOf(self.shape) * HQS * SD;
        return self.splits(self.shape) * self.nsOf(self.shape) * HQS * (SD + 2);
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const a = self.rig.a;
        const ns = self.nsOf(self.shape);
        const nsp = self.splits(self.shape);
        const kps = self.kpsOf(self.shape);
        const parts = nsp * ns * HQS;
        const qs: f64 = @as(f32, @floatCast(self.scale * LOG2E));
        const keys_buf = try a.alloc(attn.Key, kps);
        defer a.free(keys_buf);
        const ends = try a.alloc(usize, kps);
        defer a.free(ends);
        const terms = try a.alloc(f64, SD);
        defer a.free(terms);
        const kbuf = try a.alloc(f64, kps * SD);
        defer a.free(kbuf);
        const vbuf = try a.alloc(f64, kps * SD);
        defer a.free(vbuf);
        var qv: [SD]f64 = undefined;
        var so: [SLOT_NSG][SD]f64 = undefined;
        var se: [SLOT_NSG][SD]f64 = undefined;
        var rows: [SLOT_NSG]attn.Row = undefined;
        for (0..nsp) |sp| for (0..ns) |slot| for (0..HQS) |h| {
            const kv = h / SG;
            const n = self.keys(self.shape, slot);
            const kbeg = self.first(self.shape, slot) + sp * kps;
            const kend = @min(n, kbeg + kps);
            // As the kernel: q times the f32 scale, rounded to f32, a lane's share.
            for (&qv, self.q[(slot * HQS + h) * SD ..][0..SD]) |*x, y| x.* = @as(f32, @floatCast(y * qs));
            for (0..SLOT_NSG) |t| {
                var m: usize = 0;
                var j = kbeg + t;
                while (j < kend) : (j += SLOT_NSG) {
                    const krow = if (self.bits == 0) self.k[slot][(kv * n + j) * SD ..][0..SD] else blk: {
                        const dst = kbuf[(j - kbeg) * SD ..][0..SD];
                        for (dst, self.kq[slot].w[(kv * n + j) * SD ..][0..SD]) |*d_, s_| d_.* = spec.roundTo(.bf16, s_);
                        break :blk dst;
                    };
                    const vrow = if (self.bits == 0) self.v[slot][(kv * n + j) * SD ..][0..SD] else blk: {
                        const dst = vbuf[(j - kbeg) * SD ..][0..SD];
                        for (dst, self.vq[slot].w[(kv * n + j) * SD ..][0..SD]) |*d_, s_| d_.* = spec.roundTo(.bf16, s_);
                        break :blk dst;
                    };
                    const d = attn.dot(&qv, krow, 1, SD, 0, sim, terms);
                    const dist = n - 1 - j;
                    const b: f64 = if (dist < R) @as(f32, @floatCast(self.rel[(slot * HQS + h) * R + dist] * LOG2E)) else 0;
                    const sv = d.v + b;
                    keys_buf[m] = .{ .s = sv, .e = d.e + host.U * (@abs(b) + @abs(sv)), .v = vrow };
                    ends[m] = m + 1;
                    m += 1;
                }
                const start: attn.Init = if (sp == 0 and t == 0) .{ .m = @as(f32, @floatCast(self.sinks[slot * HQS + h] * LOG2E)), .l = 1 } else .{ .m = @as(f32, -1e30) };
                rows[t] = attn.online(.{ .base2 = true }, start, keys_buf[0..m], ends[0..m], &so[t], &se[t]);
            }
            // The groups joined as the kernel's last group does: weights exp2(m_t - max), a fast exp each.
            var mx = -std.math.inf(f64);
            for (rows) |r| mx = @max(mx, r.m);
            var ls: f64 = 0;
            var el: f64 = 0;
            var o_tmp: [SD]f64 = @splat(0);
            var eo: [SD]f64 = @splat(0);
            const join = spec.gamma(SLOT_NSG + 1, host.U);
            for (rows, so, se) |r, ot, et| {
                const w = @exp2(r.m - mx);
                const ew = host.fastExp((mx - r.m) * std.math.ln2) + join;
                ls += w * r.l;
                el += w * (r.el + r.l * ew);
                for (&o_tmp, &eo, ot, et) |*x, *e, v, ev| {
                    x.* += w * v;
                    e.* += w * (ev + @abs(v) * ew);
                }
            }
            if (self.direct) {
                for (o_tmp, eo, 0..) |xv, e, c| {
                    const idx = (slot * HQS + h) * SD + c;
                    const val = xv / ls;
                    const e_norm = (e + @abs(val) * el) / @abs(ls) + host.U * @abs(val);
                    const gv = self.gate[idx];
                    want[idx] = val * gv;
                    if (mag) |mg| mg[idx] = if (std.math.isFinite(e_norm)) host.allowance(e_norm * @abs(gv)) else 0;
                }
            } else {
                const at = (sp * ns + slot) * HQS + h;
                @memcpy(want[at * SD ..][0..SD], &o_tmp);
                want[parts * SD + 2 * at] = mx;
                want[parts * SD + 2 * at + 1] = ls;
                if (mag) |mg| {
                    var em: f64 = 0;
                    for (rows) |r| em = @max(em, r.em);
                    for (mg[at * SD ..][0..SD], eo) |*x, e| x.* = if (std.math.isFinite(e)) host.allowance(e) else 0;
                    mg[parts * SD + 2 * at] = host.allowance(em);
                    mg[parts * SD + 2 * at + 1] = if (std.math.isFinite(el)) host.allowance(el) else 0;
                }
            }
        };
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const ns = self.nsOf(self.shape);
        if (!self.nax) {
            const parts = try kernels.slotParts(&g, x[0], x[1 .. 1 + ns], x[9 .. 9 + ns], x[17], x[18], @intCast(self.shape.k));
            return self.rig.bytesOf(&parts);
        }
        if (self.bits == 0) {
            if (self.direct) {
                const out = try kernels.slotsReadNax(&g, x[0], x[1 .. 1 + ns], x[9 .. 9 + ns], x[17], x[18], @intCast(self.shape.k), x[19]);
                return self.rig.bytesOf(&.{out});
            }
            const parts = try kernels.slotPartsNax(&g, x[0], x[1 .. 1 + ns], x[9 .. 9 + ns], x[17], x[18], @intCast(self.shape.k));
            return self.rig.bytesOf(&parts);
        }
        var views: [2]abi.KvView = undefined;
        for (0..ns) |i| views[i] = .{
            .bits = @intCast(self.bits),
            .group_size = @intCast(self.gs),
            .packed_reads = true,
            .k_q = .{ .ctx = x[1 + i].ctx },
            .k_scales = .{ .ctx = x[3 + i].ctx },
            .k_biases = .{ .ctx = x[11 + i].ctx },
            .v_q = .{ .ctx = x[9 + i].ctx },
            .v_scales = .{ .ctx = x[5 + i].ctx },
            .v_biases = .{ .ctx = x[13 + i].ctx },
        };
        if (self.direct) {
            const out = try kernels.slotsReadQuant(&g, x[0], views[0..ns], x[17], x[18], @intCast(self.shape.k), x[19]);
            return self.rig.bytesOf(&.{out});
        }
        const parts = try kernels.slotPartsQuant(&g, x[0], views[0..ns], x[17], x[18], @intCast(self.shape.k));
        return self.rig.bytesOf(&parts);
    }
};

const comb_launch = metal.Launch{ .name = "msv_inkling2_relcomb", .inputs = &.{ "PART", "ML", "GATE" }, .outputs = &.{"OUT"}, .source = source("plugins/inkling2/kernels/relcomb.metal"), .tg_bytes = 4 * 128, .m1 = 1024, .m2 = 1024 };

/// The split read's join: rows = rows read (24 query heads each), n = splits, k = head width.
const RelComb = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &comb_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    /// `[NS, LH, D]`, `[NS, LH]` twice, `[LH, D]`.
    o: []f64 = &.{},
    m: []f64 = &.{},
    l: []f64 = &.{},
    gate: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn lh(shape: Shape) usize {
        return shape.rows * HQ;
    }

    pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 4 != 0) return null;
        var g = metal.Geometry{ .grid = .{ 32, @intCast(lh(shape)), 1 }, .tg = .{ 32, 1, 1 } };
        g.out(&.{ 1, @intCast(shape.rows), @intCast(HQ * shape.k) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("D", @as(c_int, @intCast(shape.k)));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = lh(shape);
        const ns = shape.n;
        const d = shape.k;
        self.m = try host.uniform(a, rng, ns * rows, -3, 3, .float32);
        self.l = try host.uniform(a, rng, ns * rows, 1, 20, .float32);
        self.o = try host.uniform(a, rng, ns * rows * d, -20, 20, .float32);
        self.gate = try host.uniform(a, rng, rows * d, 0, 1, .float32);
        switch (fill) {
            .random => {},
            .nonfinite => host.plant(self.o, ns * rows, d),
            // Gate 4: maxes 0, sums 1, gate 1; the outputs' first half cancels the second but for small integers, so
            // the true sum is small while its partial sums leave fp16's range.
            .stress => {
                @memset(self.m, 0);
                @memset(self.l, 1);
                @memset(self.gate, 1);
                for (0..ns) |s| for (0..rows * d) |i| {
                    const at = s * rows * d + i;
                    self.o[at] = if (s < ns / 2) @floatFromInt(rng.intRangeAtMost(i32, 20000, 40000)) else if (s < 2 * (ns / 2)) -self.o[at - (ns / 2) * rows * d] + @as(f64, @floatFromInt(rng.intRangeAtMost(i32, 0, 3))) else 1;
                };
            },
        }
        if (fill != .stress) for (0..rows) |r| if (r % 3 == 1 and ns > 1) {
            // A split past a row's visible keys: max at the kernel's floor, sum and output zero.
            self.m[(ns - 1) * rows + r] = @as(f32, -1e30);
            self.l[(ns - 1) * rows + r] = 0;
            @memset(self.o[((ns - 1) * rows + r) * d ..][0..d], 0);
        };
        const ml = try a.alloc(f64, 2 * ns * rows);
        for (0..ns * rows) |i| {
            ml[2 * i] = self.m[i];
            ml[2 * i + 1] = self.l[i];
        }
        self.rig.reset();
        const n: c_int = @intCast(ns);
        const lr: c_int = @intCast(rows);
        self.args = .{
            try self.rig.input(.float32, &.{ n, lr, @intCast(d) }, self.o),
            try self.rig.input(.float32, &.{ n, lr, 2 }, ml),
            try self.rig.input(.float32, &.{@intCast(rows * d)}, self.gate),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return lh(self.shape) * self.shape.k;
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const rows = lh(self.shape);
        const ns = self.shape.n;
        const d = self.shape.k;
        const t = try self.rig.a.alloc(f64, 2 * ns);
        defer self.rig.a.free(t);
        // A precise exp2 (one f32 ulp) a weight, the f32 sums, the divide.
        const sums = spec.gamma(@floatFromInt(ns + 1), host.U);
        for (0..rows) |r| {
            var mx = -std.math.inf(f64);
            for (0..ns) |s| mx = @max(mx, self.m[s * rows + r]);
            for (0..d) |i| {
                var num: f64 = 0;
                var den: f64 = 0;
                var en: f64 = 0;
                var ed: f64 = 0;
                for (0..ns) |s| {
                    const w = @exp2(self.m[s * rows + r] - mx);
                    const x = self.o[(s * rows + r) * d + i];
                    t[s] = w * x;
                    t[ns + s] = w * self.l[s * rows + r];
                    num += t[s];
                    den += t[ns + s];
                    en += @abs(t[s]) * (0x1p-23 + sums);
                    ed += @abs(t[ns + s]) * (0x1p-23 + sums);
                }
                if (sim) |x| {
                    num = spec.sumIn(x.acc, x.order, t[0..ns]);
                    den = spec.sumIn(x.acc, x.order, t[ns..]);
                }
                const read = num / den;
                const g = self.gate[r * d + i];
                want[r * d + i] = read * g;
                if (mag) |m| {
                    const err = (en + @abs(read) * ed) / den + host.U * @abs(read);
                    m[r * d + i] = if (std.math.isFinite(err)) host.allowance(err * g) else 0;
                }
            }
        }
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        return self.rig.bytesOf(&.{try kernels.splitJoin(&g, .{ x[0], x[1] }, x[2], @intCast(self.shape.rows), .bfloat16)});
    }
};

// ── the drafter's Markov step ──

/// The block's steps, the previous-token table's rows a test binds (one is read), f32 unit roundoff of a precise
/// tanh / exp (a few ulps).
const MSTEPS = 7;
const MPREV = 64;
const PRECISE = 4 * 0x1p-24;
const NONE_IDX: f64 = 0xffffffff;
/// The release's logit soft cap.
const MCAP = 30.0;

/// `x` under the soft cap, as the kernels' precise tanh gives it.
fn capped(x: f64) f64 {
    return MCAP * std.math.tanh(x / MCAP);
}

fn markovLaunch(comptime file: [:0]const u8, comptime ins: []const [*:0]const u8, comptime outs: []const [*:0]const u8, comptime header: bool, comptime tg_bytes: u32) metal.Launch {
    return .{ .name = "msv_inkling2_" ++ file, .inputs = ins, .outputs = outs, .source = source("plugins/inkling2/kernels/" ++ file ++ ".metal"), .header = if (header) source("plugins/inkling2/kernels/markov_header.metal") else "", .tg_bytes = tg_bytes, .m1 = 1024, .m2 = 1024 };
}

const mk_rnn_launch = markovLaunch("markov_rnn", &.{ "W", "B", "ST", "PREV", "ROWS", "NEW", "TOK", "AT" }, &.{"P"}, false, 0);
const mk_fold_launch = markovLaunch("markov_fold", &.{ "P", "FOLD", "FB", "BASE", "AT", "CAP" }, &.{ "PM", "PI", "PS" }, true, 4 * (256 + 3 * 8));
const mk_pick_launch = markovLaunch("markov_pick", &.{ "PM", "PI", "PS", "P", "ST", "CAP" }, &.{ "TOKN", "CONF", "NST" }, true, 4 * 3 * 8);
const mk_fold_batch_launch = markovLaunch("markov_fold_batch", &.{ "P", "FOLD", "FB", "BASE", "AT", "CAP", "FS", "FQB" }, &.{ "PM", "PI", "PS" }, true, 4 * (8 * 256 + 8 * 4 + 3 * 8));
const mk_pick_batch_launch = markovLaunch("markov_pick_batch", &.{ "PM", "PI", "PS", "P", "ST", "CAP" }, &.{ "TOKN", "CONF", "NST" }, true, 4 * 3 * 8);
const mk_pick_sample_launch = markovLaunch("markov_pick_sample", &.{ "PM", "PI", "P", "ST", "CAP", "LPARAMS", "SEEDS", "AT" }, &.{ "TOKN", "CANDS", "PROBS", "DRAW", "NST" }, true, 4 * (2 * 8 + 2 * 16 + 2));

fn cint(x: usize) c_int {
    return @intCast(x);
}

/// `x` rounded to bf16 where the device holds it within `e` of it.
fn bf(x: host.Val) host.Val {
    return host.round(.bfloat16, x);
}

/// MLX's argmax order (markov_header.metal): a NaN first, the lower index among NaNs and equal values.
fn better(va: f64, ia: usize, vb: f64, ib: usize) bool {
    if (std.math.isNan(va)) return !std.math.isNan(vb) or ia < ib;
    return !std.math.isNan(vb) and (va > vb or (va == vb and ia < ib));
}

/// A step's RNN projection: n = rank, k = hidden (rows unused: one step). `P [3 R]` f32 holding T(T(W . fed) + B).
const MarkovRnn = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mk_rnn_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    w: []f64 = &.{},
    b: []f64 = &.{},
    st: []f64 = &.{},
    prev: []f64 = &.{},
    rows: []f64 = &.{},
    new: []f64 = &.{},
    tok: usize = 0,
    at: usize = 0,
    args: [8]mlx.mlx_array = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn in(shape: Shape) usize {
        return 2 * shape.n + 2 * shape.k;
    }

    pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.n == 0 or shape.k == 0 or 3 * shape.n * 32 % 256 != 0) return null;
        var g = metal.Geometry{ .grid = .{ cint(32 * 3 * shape.n), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{cint(3 * shape.n)}, .float32);
        g.dtype("T", .bfloat16);
        g.int("R", cint(shape.n));
        g.int("H", cint(shape.k));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const r = shape.n;
        const h = shape.k;
        self.w = try host.uniform(a, rng, 3 * r * in(shape), -0.05, 0.05, .bfloat16);
        self.b = try host.uniform(a, rng, 3 * r, -0.2, 0.2, .bfloat16);
        self.st = try host.uniform(a, rng, r, -1, 1, .bfloat16);
        self.prev = try host.uniform(a, rng, MPREV * r, -0.5, 0.5, .bfloat16);
        self.rows = try host.uniform(a, rng, MSTEPS * h, -1, 1, .bfloat16);
        self.new = try host.uniform(a, rng, h, -1, 1, .bfloat16);
        self.tok = rng.uintLessThan(usize, MPREV);
        self.at = rng.uintLessThan(usize, MSTEPS);
        if (fill == .nonfinite) host.plant(self.w, 3 * r, in(shape));
        self.rig.reset();
        self.args = .{
            try self.rig.input(.bfloat16, &.{ cint(3 * r), cint(in(shape)) }, self.w),
            try self.rig.input(.bfloat16, &.{cint(3 * r)}, self.b),
            try self.rig.input(.bfloat16, &.{ 1, 1, cint(r) }, self.st),
            try self.rig.input(.bfloat16, &.{ MPREV, cint(r) }, self.prev),
            try self.rig.input(.bfloat16, &.{ 1, MSTEPS, cint(h) }, self.rows),
            try self.rig.input(.bfloat16, &.{ 1, 1, cint(h) }, self.new),
            try self.rig.input(.int32, &.{1}, &.{@floatFromInt(self.tok)}),
            try self.rig.input(.int32, &.{1}, &.{@floatFromInt(self.at)}),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return 3 * self.shape.n;
    }

    fn fed(self: *const Self, c: usize) f64 {
        const r = self.shape.n;
        const h = self.shape.k;
        if (c < r) return self.st[c];
        if (c < 2 * r) return self.prev[self.tok * r + c - r];
        if (c < 2 * r + h) return self.rows[self.at * h + c - 2 * r];
        return self.new[c - 2 * r - h];
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const n = in(self.shape);
        const t = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(t);
        for (want, 0..) |*w, row| {
            var abs: f64 = 0;
            for (t, 0..) |*x, c| {
                x.* = self.w[row * n + c] * self.fed(c);
                abs += @abs(x.*);
            }
            const s = if (sim) |x| spec.sumIn(x.acc, x.order, t) else host.sum(t);
            const r1 = bf(.{ .v = s, .e = spec.gamma(@floatFromInt(n), host.U) * abs });
            const r2 = bf(.{ .v = r1.v + self.b[row], .e = r1.e });
            w.* = r2.v;
            if (mag) |m| m[row] = if (std.math.isFinite(r2.e)) host.allowance(r2.e) else 0;
        }
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        return self.rig.bytesOf(&.{try kernels.markovRnn(&g, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])});
    }
};

/// The fold's columns a threadgroup (markov_fold's TG x VPT).
const MCOLS = 256 * 8;

fn foldGroups(shape: Shape) usize {
    return (shape.k + MCOLS - 1) / MCOLS;
}

/// A step's latent bias and its threadgroups' share of the pick: rows = rank, n = the fold's columns, k = the
/// vocab's real ones. PM, PI, PS a threadgroup.
const MarkovFold = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mk_fold_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    p: []f64 = &.{},
    fold: []f64 = &.{},
    fb: []f64 = &.{},
    base: []f64 = &.{},
    at: usize = 0,
    /// Each real column's logit and its error.
    logit: []host.Val = &.{},
    note: [200]u8 = undefined,
    args: [6]mlx.mlx_array = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0 or shape.k > shape.n or shape.n % 8 != 0) return null;
        const ng = cint(foldGroups(shape));
        var g = metal.Geometry{ .grid = .{ ng * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ng}, .float32);
        g.out(&.{ng}, .uint32);
        g.out(&.{ng}, .float32);
        g.dtype("T", .bfloat16);
        g.int("R", cint(shape.rows));
        g.int("TG", @as(c_int, 256));
        g.int("VPT", @as(c_int, 8));
        g.int("VOCAB", cint(shape.k));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const r = shape.rows;
        const v = shape.n;
        self.p = try host.uniform(a, rng, 3 * r, -2, 2, .float32);
        self.fold = try host.uniform(a, rng, r * v, -0.3, 0.3, .bfloat16);
        self.fb = try host.uniform(a, rng, v, -0.5, 0.5, .bfloat16);
        self.base = try host.uniform(a, rng, MSTEPS * v, -8, 8, .float32);
        self.at = rng.uintLessThan(usize, MSTEPS);
        const row = self.base[self.at * v ..][0..v];
        switch (fill) {
            .random => {},
            // A NaN in the first group, +Inf in the second, -Inf in the third.
            .nonfinite => for ([_]usize{ 5, MCOLS + 9, 2 * MCOLS + 1 }, [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |c, x| {
                if (c < shape.k) row[c] = x;
            },
            // Gate 4: one column a group stands 40 above the rest, so the pick has no near tie.
            .stress => for (0..foldGroups(shape)) |g| {
                row[@min(shape.k - 1, g * MCOLS + rng.uintLessThan(usize, MCOLS))] = 48;
            },
        }
        self.logit = try a.alloc(host.Val, shape.k);
        self.rig.reset();
        self.args = .{
            try self.rig.input(.float32, &.{cint(3 * r)}, self.p),
            try self.rig.input(.bfloat16, &.{ cint(r), cint(v) }, self.fold),
            try self.rig.input(.bfloat16, &.{ 1, 1, cint(v) }, self.fb),
            try self.rig.input(.float32, &.{ 1, MSTEPS, cint(v) }, self.base),
            try self.rig.input(.int32, &.{1}, &.{@floatFromInt(self.at)}),
            try self.rig.input(.float32, &.{1}, &.{MCAP}),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return 3 * foldGroups(self.shape);
    }

    /// Each real column's logit as the kernel rounds it, the latent's sums in `sim`'s accumulator.
    fn logits(self: *Self, sim: attn.Sim) !void {
        const r = self.shape.rows;
        const v = self.shape.n;
        const a = self.rig.a;
        const lat = try a.alloc(host.Val, r);
        defer a.free(lat);
        for (lat, 0..) |*l, i| {
            const t = std.math.tanh(self.p[2 * r + i]);
            l.* = bf(.{ .v = t, .e = PRECISE * @abs(t) });
        }
        const t = try a.alloc(f64, r);
        defer a.free(t);
        for (self.logit, 0..) |*o, c| {
            var abs: f64 = 0;
            var flips: f64 = 0;
            for (t, lat, 0..) |*x, l, i| {
                x.* = l.v * self.fold[i * v + c];
                abs += @abs(x.*);
                flips += l.e * @abs(self.fold[i * v + c]);
            }
            const s = if (sim) |x| spec.sumIn(x.acc, x.order, t) else host.sum(t);
            const r1 = bf(.{ .v = s, .e = spec.gamma(@floatFromInt(r), host.U) * abs + flips });
            const r2 = bf(.{ .v = r1.v + self.fb[c], .e = r1.e });
            const x = self.base[self.at * v + c] + r2.v;
            o.* = .{ .v = x, .e = r2.e + host.U * @abs(x) };
        }
    }

    /// Group `g`'s argmax column in MLX's order, its largest error, and its sum of exp(logit - the max).
    fn group(self: *const Self, g: usize) struct { at: usize, e: f64, sum: f64 } {
        const lo = g * MCOLS;
        const hi = @min(self.shape.k, lo + MCOLS);
        var best = lo;
        var e: f64 = 0;
        for (lo..hi) |c| {
            if (better(self.logit[c].v, c, self.logit[best].v, best)) best = c;
            if (std.math.isFinite(self.logit[c].e)) e = @max(e, self.logit[c].e);
        }
        var sum: f64 = 0;
        for (lo..hi) |c| sum += @exp(capped(self.logit[c].v) - capped(self.logit[best].v));
        return .{ .at = best, .e = e, .sum = sum };
    }

    fn emit(self: *Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        try self.logits(sim);
        const ng = foldGroups(self.shape);
        for (0..ng) |g| {
            const x = self.group(g);
            want[g] = self.logit[x.at].v;
            want[ng + g] = @floatFromInt(x.at);
            want[2 * ng + g] = x.sum;
            if (mag) |m| {
                m[g] = host.allowance(x.e);
                m[ng + g] = 0;
                // Every term moves by its own and the max's error, and a precise exp's.
                m[2 * ng + g] = host.allowance(x.sum * (2 * x.e + PRECISE + spec.gamma(@floatFromInt(MCOLS), host.U)));
            }
        }
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try @constCast(self).emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try @constCast(self).emit(out, null, .{ .acc = acc, .order = order });
    }

    fn fail(self: *Self, comptime fmt: []const u8, args: anytype) []const u8 {
        return std.fmt.bufPrint(&self.note, fmt, args) catch "a group breaks the rule";
    }

    /// The stated rule: each group's pick is a column whose logit can be the group's largest within the columns'
    /// rounding errors (MLX's order: a NaN first), PM is that column's logit, PS its sum of exp(c(logit) - c(PM)) under
    /// the soft cap c.
    pub fn check(self: *Self, _: spec.Gate) !?[]const u8 {
        try self.logits(null);
        const bytes = self.rig.outputBytes();
        const ng = foldGroups(self.shape);
        for (0..ng) |g| {
            const x = self.group(g);
            const pm = spec.read(.f32, bytes, g);
            const pi: usize = @intFromFloat(spec.read(.u32, bytes[4 * ng ..], g));
            const ps = spec.read(.f32, bytes[8 * ng ..], g);
            const top = self.logit[x.at];
            if (!std.math.isFinite(top.v)) {
                if (pi != x.at) return self.fail("group {d}: column {d} where {d} leads", .{ g, pi, x.at });
                if (std.math.isNan(top.v) != std.math.isNan(pm) or (!std.math.isNan(top.v) and pm != top.v)) return self.fail("group {d}: max {d} where float64 gives {d}", .{ g, pm, top.v });
                if (std.math.isNan(x.sum) != std.math.isNan(ps)) return self.fail("group {d}: sum {d} where float64 gives {d}", .{ g, ps, x.sum });
                continue;
            }
            if (pi < g * MCOLS or pi >= @min(self.shape.k, (g + 1) * MCOLS)) return self.fail("group {d}: column {d} outside it", .{ g, pi });
            const mine = self.logit[pi];
            if (!(mine.v + mine.e + x.e >= top.v)) return self.fail("group {d}: column {d} ({d}) where {d} leads ({d})", .{ g, pi, mine.v, x.at, top.v });
            if (!(@abs(pm - mine.v) <= mine.e + 0x1p-24 * @abs(mine.v))) return self.fail("group {d}: max {d} where its column's logit is {d}", .{ g, pm, mine.v });
            var sum: f64 = 0;
            for (g * MCOLS..@min(self.shape.k, (g + 1) * MCOLS)) |c| sum += @exp(capped(self.logit[c].v) - capped(mine.v));
            if (!(@abs(ps - sum) <= sum * (2 * x.e + PRECISE + spec.gamma(@floatFromInt(MCOLS), host.U)))) return self.fail("group {d}: sum {d} where float64 gives {d}", .{ g, ps, sum });
        }
        return null;
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        return self.rig.bytesOf(&(try kernels.markovFold(&g, x[0], x[1], x[2], x[3], x[4], @intCast(self.shape.k), x[5])));
    }
};

/// A step's pick and next state: rows = rank, n = the fold's threadgroups. TOKN, CONF, then NST [R].
const MarkovPick = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mk_pick_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    pm: []f64 = &.{},
    pi: []f64 = &.{},
    ps: []f64 = &.{},
    p: []f64 = &.{},
    st: []f64 = &.{},
    args: [6]mlx.mlx_array = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0) return null;
        var g = metal.Geometry{ .grid = .{ 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{1}, .int32);
        g.out(&.{1}, .float32);
        g.out(&.{ 1, 1, cint(shape.rows) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("R", cint(shape.rows));
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.n;
        self.pm = try host.uniform(a, rng, n, -8, 8, .float32);
        self.ps = try host.uniform(a, rng, n, 1, 300, .float32);
        self.pi = try a.alloc(f64, n);
        for (self.pi, 0..) |*x, g| x.* = @floatFromInt(g * MCOLS + rng.uintLessThan(usize, MCOLS));
        // The vocab's last group may hold no column.
        if (n > 2) self.pi[n - 1] = NONE_IDX;
        self.p = try host.uniform(a, rng, 3 * shape.rows, -3, 3, .float32);
        self.st = try host.uniform(a, rng, shape.rows, -1, 1, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                if (n > 3) self.pm[3] = std.math.nan(f64);
                host.plant(self.p, 3, shape.rows);
            },
            // Gate 4: maxes equal and integer sums: exact in fp32 in any order, past fp16's range in a few.
            .stress => {
                @memset(self.pm, 0);
                for (self.ps) |*x| x.* = @floatFromInt(rng.intRangeAtMost(i32, 20000, 40000));
            },
        }
        self.rig.reset();
        self.args = .{
            try self.rig.input(.float32, &.{cint(n)}, self.pm),
            try self.rig.input(.uint32, &.{cint(n)}, self.pi),
            try self.rig.input(.float32, &.{cint(n)}, self.ps),
            try self.rig.input(.float32, &.{cint(3 * shape.rows)}, self.p),
            try self.rig.input(.bfloat16, &.{ 1, 1, cint(shape.rows) }, self.st),
            try self.rig.input(.float32, &.{1}, &.{MCAP}),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return 2 + self.shape.rows;
    }

    fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
        const n = self.shape.n;
        var best: ?usize = null;
        for (0..n) |g| if (self.pi[g] != NONE_IDX) {
            if (best == null or better(self.pm[g], @intFromFloat(self.pi[g]), self.pm[best.?], @intFromFloat(self.pi[best.?]))) best = g;
        };
        const top = self.pm[best.?];
        const t = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(t);
        var k: usize = 0;
        for (0..n) |g| if (self.pi[g] != NONE_IDX) {
            t[k] = self.ps[g] * @exp(capped(self.pm[g]) - capped(top));
            k += 1;
        };
        const tot = if (sim) |x| spec.sumIn(x.acc, x.order, t[0..k]) else host.sum(t[0..k]);
        want[0] = self.pi[best.?];
        want[1] = 1 / tot;
        if (mag) |m| {
            m[0] = 0;
            m[1] = host.allowance(@abs(want[1]) * (PRECISE + spec.gamma(@floatFromInt(k + 8), host.U)));
        }
        // The state as the chain rounds it: MLX's sigmoid in bf16, then four bf16 roundings.
        const r = self.shape.rows;
        for (0..r) |i| {
            const keep = host.mlxSig(.bfloat16, .{ .v = self.p[i] });
            const th = std.math.tanh(self.p[r + i]);
            const cand = bf(.{ .v = th, .e = PRECISE * @abs(th) });
            const kept = bf(.{ .v = keep.v * self.st[i], .e = keep.e * @abs(self.st[i]) });
            const left = bf(.{ .v = 1 - keep.v, .e = keep.e });
            const blend = bf(.{ .v = left.v * cand.v, .e = left.e * @abs(cand.v) + cand.e * @abs(left.v) });
            const out = bf(.{ .v = kept.v + blend.v, .e = kept.e + blend.e });
            want[2 + i] = out.v;
            if (mag) |m| m[2 + i] = if (std.math.isFinite(out.e)) host.allowance(out.e) else 0;
        }
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        try self.emit(want, mag, null);
    }

    pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.emit(out, null, .{ .acc = acc, .order = order });
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        return self.rig.bytesOf(&(try kernels.markovPick(&g, .{ x[0], x[1], x[2] }, x[3], x[4], x[5])));
    }
};

fn foldBatchVpt(comptime B: usize, comptime q8: bool) usize {
    return if (q8 or B <= 4) 4 else 2;
}

fn foldBatchNb(comptime B: usize, comptime q8: bool) usize {
    return if (B <= 2) 2 else if (q8 or B <= 4) 4 else 8;
}

fn foldBatchCols(comptime B: usize, comptime q8: bool) usize {
    return 256 * foldBatchVpt(B, q8);
}

fn foldBatchGroups(comptime B: usize, comptime q8: bool, shape: Shape) usize {
    const cols = foldBatchCols(B, q8);
    return (shape.k + cols - 1) / cols;
}

fn foldBatchCount(comptime B: usize, comptime q8: bool) fn (Shape) usize {
    return struct {
        fn f(shape: Shape) usize {
            return B * foldBatchGroups(B, q8, shape);
        }
    }.f;
}

/// Batched Markov fold over `B` lanes: rows = rank, n = fold columns, k = real vocab. PM, PI, PS [B, groups].
fn MarkovFoldBatch(comptime B: usize, comptime q8: bool, comptime base_dt: mlx.mlx_dtype) type {
    return struct {
        const VPT_B = foldBatchVpt(B, q8);
        const NB_B = foldBatchNb(B, q8);
        const MCOLS_B = foldBatchCols(B, q8);
        const GS_B: usize = 64;
        rig: metal.Rig,
        launch: *const metal.Launch = &mk_fold_batch_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        p: []f64 = &.{},
        fold: []f64 = &.{},
        fold_abs: []f64 = &.{},
        fb: []f64 = &.{},
        base: []f64 = &.{},
        at: usize = 0,
        logit: []host.Val = &.{},
        note: [200]u8 = undefined,
        args: [8]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        fn groupSize(r: usize) usize {
            return if (r >= GS_B) GS_B else r;
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.k == 0 or shape.k > shape.n or shape.n % 8 != 0) return null;
            const gs = if (q8) groupSize(shape.rows) else GS_B;
            if (q8 and shape.rows % gs != 0) return null;
            const ng = cint(foldBatchGroups(B, q8, shape));
            const bg: c_int = @intCast((B + NB_B - 1) / NB_B);
            var g = metal.Geometry{ .grid = .{ ng * 256, bg, 1 }, .tg = .{ 256, 1, 1 } };
            g.out(&.{ cint(B), ng }, .float32);
            g.out(&.{ cint(B), ng }, .uint32);
            g.out(&.{ cint(B), ng }, .float32);
            g.dtype("T", .bfloat16);
            g.dtype("BT", base_dt);
            g.int("R", cint(shape.rows));
            g.int("TG", @as(c_int, 256));
            g.int("VPT", cint(VPT_B));
            g.int("VOCAB", cint(shape.k));
            g.int("NB", cint(NB_B));
            g.int("SG_OUT", @as(c_int, 0));
            g.int("Q8", @as(c_int, @intFromBool(q8)));
            g.int("GS", cint(gs));
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const r = shape.rows;
            const v = shape.n;
            self.p = try host.uniform(a, rng, B * 3 * r, -2, 2, .float32);
            self.fb = try host.uniform(a, rng, v, -0.5, 0.5, .bfloat16);
            self.base = try host.uniform(a, rng, B * MSTEPS * v, -8, 8, base_dt);
            self.at = rng.uintLessThan(usize, MSTEPS);
            switch (fill) {
                .random => {},
                .nonfinite => for (0..B) |b| {
                    const row = self.base[(b * MSTEPS + self.at) * v ..][0..v];
                    for ([_]usize{ 5, MCOLS_B + 9, 2 * MCOLS_B + 1 }, [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |c, x| {
                        if (c < shape.k) row[c] = x;
                    }
                },
                .stress => for (0..B) |b| {
                    const row = self.base[(b * MSTEPS + self.at) * v ..][0..v];
                    for (0..foldBatchGroups(B, q8, shape)) |g| {
                        row[@min(shape.k - 1, g * MCOLS_B + rng.uintLessThan(usize, MCOLS_B))] = 48;
                    }
                },
            }
            self.logit = try a.alloc(host.Val, B * shape.k);
            self.rig.reset();
            var fold_a: mlx.mlx_array = undefined;
            var fs_a: mlx.mlx_array = undefined;
            var fqb_a: mlx.mlx_array = undefined;
            if (q8) {
                const gs = groupSize(r);
                const ng_r = r / gs;
                const fq = try a.alloc(f64, r * v);
                for (fq) |*x| x.* = @floatFromInt(rng.uintLessThan(u16, 256));
                const fs = try host.uniform(a, rng, ng_r * v, 0.001, 0.005, .float16);
                const fqb = try host.uniform(a, rng, ng_r * v, -0.3, 0.3, .float16);
                self.fold = try a.alloc(f64, r * v);
                self.fold_abs = try a.alloc(f64, r * v);
                for (0..r) |i| {
                    const gr = i / gs;
                    for (0..v) |c| {
                        const qterm = fq[i * v + c] * fs[gr * v + c];
                        const bterm = fqb[gr * v + c];
                        self.fold[i * v + c] = qterm + bterm;
                        self.fold_abs[i * v + c] = @abs(qterm) + @abs(bterm);
                    }
                }
                fold_a = try self.rig.input(.uint8, &.{ cint(r), cint(v) }, fq);
                fs_a = try self.rig.input(.float16, &.{ cint(ng_r), cint(v) }, fs);
                fqb_a = try self.rig.input(.float16, &.{ cint(ng_r), cint(v) }, fqb);
            } else {
                self.fold = try host.uniform(a, rng, r * v, -0.3, 0.3, .bfloat16);
                self.fold_abs = &.{};
                fold_a = try self.rig.input(.bfloat16, &.{ cint(r), cint(v) }, self.fold);
                fs_a = fold_a;
                fqb_a = fold_a;
            }
            self.args = .{
                try self.rig.input(.float32, &.{ cint(B), cint(3 * r) }, self.p),
                fold_a,
                try self.rig.input(.bfloat16, &.{ 1, 1, cint(v) }, self.fb),
                try self.rig.input(base_dt, &.{ cint(B), MSTEPS, cint(v) }, self.base),
                try self.rig.input(.int32, &.{1}, &.{@floatFromInt(self.at)}),
                try self.rig.input(.float32, &.{1}, &.{MCAP}),
                fs_a,
                fqb_a,
            };
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return 3 * B * foldBatchGroups(B, q8, self.shape);
        }

        fn logits(self: *Self, sim: attn.Sim) !void {
            const r = self.shape.rows;
            const v = self.shape.n;
            const k = self.shape.k;
            const a = self.rig.a;
            const lat = try a.alloc(host.Val, r);
            defer a.free(lat);
            const t = try a.alloc(f64, r);
            defer a.free(t);
            for (0..B) |b| {
                for (lat, 0..) |*l, i| {
                    const th = std.math.tanh(self.p[b * 3 * r + 2 * r + i]);
                    l.* = bf(.{ .v = th, .e = PRECISE * @abs(th) });
                }
                for (self.logit[b * k ..][0..k], 0..) |*o, c| {
                    var abs: f64 = 0;
                    var flips: f64 = 0;
                    for (t, lat, 0..) |*x, l, i| {
                        const w = self.fold[i * v + c];
                        const wa = if (q8) self.fold_abs[i * v + c] else @abs(w);
                        x.* = l.v * w;
                        abs += @abs(l.v) * wa;
                        flips += l.e * wa;
                    }
                    const s = if (sim) |x| spec.sumIn(x.acc, x.order, t) else host.sum(t);
                    const r1 = bf(.{ .v = s, .e = spec.gamma(@floatFromInt(r), host.U) * abs + flips });
                    const r2 = bf(.{ .v = r1.v + self.fb[c], .e = r1.e });
                    const x = self.base[(b * MSTEPS + self.at) * v + c] + r2.v;
                    o.* = .{ .v = x, .e = r2.e + host.U * @abs(x) };
                }
            }
        }

        fn group(self: *const Self, b: usize, g: usize) struct { at: usize, e: f64, sum: f64 } {
            const k = self.shape.k;
            const lane_l = self.logit[b * k ..][0..k];
            const lo = g * MCOLS_B;
            const hi = @min(k, lo + MCOLS_B);
            var best = lo;
            var e: f64 = 0;
            for (lo..hi) |c| {
                if (better(lane_l[c].v, c, lane_l[best].v, best)) best = c;
                if (std.math.isFinite(lane_l[c].e)) e = @max(e, lane_l[c].e);
            }
            var sum: f64 = 0;
            for (lo..hi) |c| sum += @exp(capped(lane_l[c].v) - capped(lane_l[best].v));
            return .{ .at = best, .e = e, .sum = sum };
        }

        fn emit(self: *Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
            try self.logits(sim);
            const ng = foldBatchGroups(B, q8, self.shape);
            const tot = B * ng;
            const k = self.shape.k;
            for (0..B) |b| for (0..ng) |g| {
                const idx = b * ng + g;
                const x = self.group(b, g);
                want[idx] = self.logit[b * k + x.at].v;
                want[tot + idx] = @floatFromInt(x.at);
                want[2 * tot + idx] = x.sum;
                if (mag) |m| {
                    m[idx] = host.allowance(x.e);
                    m[tot + idx] = 0;
                    m[2 * tot + idx] = host.allowance(x.sum * (2 * x.e + PRECISE + spec.gamma(@floatFromInt(MCOLS_B), host.U)));
                }
            };
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            try @constCast(self).emit(want, mag, null);
        }

        pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
            try @constCast(self).emit(out, null, .{ .acc = acc, .order = order });
        }

        fn fail(self: *Self, comptime fmt: []const u8, args: anytype) []const u8 {
            return std.fmt.bufPrint(&self.note, fmt, args) catch "a group breaks the rule";
        }

        pub fn check(self: *Self, _: spec.Gate) !?[]const u8 {
            try self.logits(null);
            const bytes = self.rig.outputBytes();
            const ng = foldBatchGroups(B, q8, self.shape);
            const tot = B * ng;
            const k = self.shape.k;
            for (0..B) |b| {
                const lane_l = self.logit[b * k ..][0..k];
                for (0..ng) |g| {
                    const idx = b * ng + g;
                    const x = self.group(b, g);
                    const pm = spec.read(.f32, bytes, idx);
                    const pi: usize = @intFromFloat(spec.read(.u32, bytes[4 * tot ..], idx));
                    const ps = spec.read(.f32, bytes[8 * tot ..], idx);
                    const top = lane_l[x.at];
                    if (!std.math.isFinite(top.v)) {
                        if (pi != x.at) return self.fail("lane {d} group {d}: column {d} where {d} leads", .{ b, g, pi, x.at });
                        if (std.math.isNan(top.v) != std.math.isNan(pm) or (!std.math.isNan(top.v) and pm != top.v)) return self.fail("lane {d} group {d}: max {d} != {d}", .{ b, g, pm, top.v });
                        if (std.math.isNan(x.sum) != std.math.isNan(ps)) return self.fail("lane {d} group {d}: sum {d} != {d}", .{ b, g, ps, x.sum });
                        continue;
                    }
                    if (pi < g * MCOLS_B or pi >= @min(k, (g + 1) * MCOLS_B)) return self.fail("lane {d} group {d}: column {d} outside", .{ b, g, pi });
                    const mine = lane_l[pi];
                    if (!(mine.v + mine.e + x.e >= top.v)) return self.fail("lane {d} group {d}: column {d} behind {d}", .{ b, g, pi, x.at });
                    if (!(@abs(pm - mine.v) <= mine.e + 0x1p-24 * @abs(mine.v))) return self.fail("lane {d} group {d}: max mismatch", .{ b, g });
                    var sum: f64 = 0;
                    for (g * MCOLS_B..@min(k, (g + 1) * MCOLS_B)) |c| sum += @exp(capped(lane_l[c].v) - capped(mine.v));
                    if (!(@abs(ps - sum) <= sum * (2 * x.e + PRECISE + spec.gamma(@floatFromInt(MCOLS_B), host.U)))) return self.fail("lane {d} group {d}: sum mismatch", .{ b, g });
                }
            }
            return null;
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            const x = self.args;
            if (q8) return self.rig.bytesOf(&(try kernels.markovFoldBatchQ8(&g, x[0], x[1], x[6], x[7], x[2], x[3], x[4], @intCast(self.shape.k), x[5], .bfloat16)));
            return self.rig.bytesOf(&(try kernels.markovFoldBatch(&g, x[0], x[1], x[2], x[3], x[4], @intCast(self.shape.k), x[5])));
        }
    };
}

fn batchLanes(comptime B: usize) fn (Shape) usize {
    return struct {
        fn f(_: Shape) usize {
            return B;
        }
    }.f;
}

fn batchState(comptime B: usize) fn (Shape) usize {
    return struct {
        fn f(shape: Shape) usize {
            return B * shape.rows;
        }
    }.f;
}

/// Batched Markov pick over `B` lanes: rows = rank, n = fold threadgroups. TOKN [B], CONF [B], NST [B, 1, R].
fn MarkovPickBatch(comptime B: usize) type {
    return struct {
        rig: metal.Rig,
        launch: *const metal.Launch = &mk_pick_batch_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        pm: []f64 = &.{},
        pi: []f64 = &.{},
        ps: []f64 = &.{},
        p: []f64 = &.{},
        st: []f64 = &.{},
        args: [6]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.n == 0) return null;
            var g = metal.Geometry{ .grid = .{ 256, cint(B), 1 }, .tg = .{ 256, 1, 1 } };
            g.out(&.{cint(B)}, .int32);
            g.out(&.{cint(B)}, .float32);
            g.out(&.{ cint(B), 1, cint(shape.rows) }, .bfloat16);
            g.dtype("T", .bfloat16);
            g.int("R", cint(shape.rows));
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const n = shape.n;
            const r = shape.rows;
            self.pm = try host.uniform(a, rng, B * n, -8, 8, .float32);
            self.ps = try host.uniform(a, rng, B * n, 1, 300, .float32);
            self.pi = try a.alloc(f64, B * n);
            for (0..B) |b| {
                for (0..n) |g| self.pi[b * n + g] = @floatFromInt(g * 512 + rng.uintLessThan(usize, 512));
                if (n > 2) self.pi[b * n + n - 1] = NONE_IDX;
            }
            self.p = try host.uniform(a, rng, B * 3 * r, -3, 3, .float32);
            self.st = try host.uniform(a, rng, B * r, -1, 1, .bfloat16);
            switch (fill) {
                .random => {},
                .nonfinite => for (0..B) |b| {
                    if (n > 3) self.pm[b * n + 3] = std.math.nan(f64);
                    host.plant(self.p[b * 3 * r ..][0 .. 3 * r], 3, r);
                },
                .stress => {
                    @memset(self.pm, 0);
                    for (self.ps) |*x| x.* = @floatFromInt(rng.intRangeAtMost(i32, 20000, 40000));
                },
            }
            self.rig.reset();
            self.args = .{
                try self.rig.input(.float32, &.{ cint(B), cint(n) }, self.pm),
                try self.rig.input(.uint32, &.{ cint(B), cint(n) }, self.pi),
                try self.rig.input(.float32, &.{ cint(B), cint(n) }, self.ps),
                try self.rig.input(.float32, &.{ cint(B), cint(3 * r) }, self.p),
                try self.rig.input(.bfloat16, &.{ cint(B), 1, cint(r) }, self.st),
                try self.rig.input(.float32, &.{1}, &.{MCAP}),
            };
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return B * (2 + self.shape.rows);
        }

        fn emit(self: *const Self, want: []f64, mag: ?[]f64, sim: attn.Sim) !void {
            const n = self.shape.n;
            const r = self.shape.rows;
            const t = try self.rig.a.alloc(f64, n);
            defer self.rig.a.free(t);
            for (0..B) |b| {
                const pm = self.pm[b * n ..][0..n];
                const pi = self.pi[b * n ..][0..n];
                const ps = self.ps[b * n ..][0..n];
                var best: ?usize = null;
                for (0..n) |g| if (pi[g] != NONE_IDX) {
                    if (best == null or better(pm[g], @intFromFloat(pi[g]), pm[best.?], @intFromFloat(pi[best.?]))) best = g;
                };
                const top = pm[best.?];
                var k: usize = 0;
                for (0..n) |g| if (pi[g] != NONE_IDX) {
                    t[k] = ps[g] * @exp(capped(pm[g]) - capped(top));
                    k += 1;
                };
                const tot = if (sim) |x| spec.sumIn(x.acc, x.order, t[0..k]) else host.sum(t[0..k]);
                want[b] = pi[best.?];
                want[B + b] = 1 / tot;
                if (mag) |m| {
                    m[b] = 0;
                    m[B + b] = host.allowance(@abs(want[B + b]) * (PRECISE + spec.gamma(@floatFromInt(k + 8), host.U)));
                }
                const pb = self.p[b * 3 * r ..][0 .. 3 * r];
                const stb = self.st[b * r ..][0..r];
                for (0..r) |i| {
                    const keep = host.mlxSig(.bfloat16, .{ .v = pb[i] });
                    const th = std.math.tanh(pb[r + i]);
                    const cand = bf(.{ .v = th, .e = PRECISE * @abs(th) });
                    const kept = bf(.{ .v = keep.v * stb[i], .e = keep.e * @abs(stb[i]) });
                    const left = bf(.{ .v = 1 - keep.v, .e = keep.e });
                    const blend = bf(.{ .v = left.v * cand.v, .e = left.e * @abs(cand.v) + cand.e * @abs(left.v) });
                    const out = bf(.{ .v = kept.v + blend.v, .e = kept.e + blend.e });
                    want[2 * B + b * r + i] = out.v;
                    if (mag) |m| m[2 * B + b * r + i] = if (std.math.isFinite(out.e)) host.allowance(out.e) else 0;
                }
            }
        }

        pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
            try self.emit(want, mag, null);
        }

        pub fn simulate(self: *const Self, acc: spec.Accum, order: spec.Order, out: []f64) !void {
            try self.emit(out, null, .{ .acc = acc, .order = order });
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            const x = self.args;
            return self.rig.bytesOf(&(try kernels.markovPickBatch(&g, .{ x[0], x[1], x[2] }, x[3], x[4], x[5])));
        }
    };
}

fn batchCand(comptime B: usize) fn (Shape) usize {
    return struct {
        fn f(_: Shape) usize {
            return B * @as(usize, @intCast(kernels.markov_sample_k));
        }
    }.f;
}

/// Batched sampled Markov pick over `B` lanes: rows = rank, n = fold simdgroups.
/// Outputs: TOKN [B] i32, CANDS [B, K] i32, PROBS [B, K] f32, DRAW [B] u8, NST [B, 1, R] bf16.
fn MarkovPickSample(comptime B: usize) type {
    return struct {
        const K: usize = @intCast(kernels.markov_sample_k);
        rig: metal.Rig,
        launch: *const metal.Launch = &mk_pick_sample_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        pm: []f64 = &.{},
        pi: []f64 = &.{},
        p: []f64 = &.{},
        st: []f64 = &.{},
        lparams: [B * 4]f64 = undefined,
        seeds: [B]u64 = undefined,
        step: u32 = 0,
        note: [200]u8 = undefined,
        args: [8]mlx.mlx_array = undefined,

        const Self = @This();

        fn init(a: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.n == 0) return null;
            var g = metal.Geometry{ .grid = .{ 256, cint(B), 1 }, .tg = .{ 256, 1, 1 } };
            g.out(&.{cint(B)}, .int32);
            g.out(&.{ cint(B), cint(K) }, .int32);
            g.out(&.{ cint(B), cint(K) }, .float32);
            g.out(&.{cint(B)}, .uint8);
            g.out(&.{ cint(B), 1, cint(shape.rows) }, .bfloat16);
            g.dtype("T", .bfloat16);
            g.int("R", cint(shape.rows));
            g.int("K", cint(K));
            return g;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const a = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const n = shape.n;
            const r = shape.rows;
            self.pm = try host.uniform(a, rng, B * n, -8, 8, .float32);
            self.pi = try a.alloc(f64, B * n);
            for (0..B) |b| {
                for (0..n) |g| self.pi[b * n + g] = @floatFromInt(g * 64 + rng.uintLessThan(usize, 64));
                if (n > 2) self.pi[b * n + n - 1] = NONE_IDX;
            }
            self.p = try host.uniform(a, rng, B * 3 * r, -3, 3, .float32);
            self.st = try host.uniform(a, rng, B * r, -1, 1, .bfloat16);
            self.step = rng.uintLessThan(u32, MSTEPS);
            var seed_u32: [B * 2]f64 = undefined;
            for (0..B) |b| {
                self.lparams[b * 4 + 0] = if (b == 0) 0.0 else 0.7 + 0.25 * @as(f64, @floatFromInt(b));
                self.lparams[b * 4 + 1] = if (b == 2) 8.0 else 0.0;
                self.lparams[b * 4 + 2] = if (b == 1) 0.95 else 1.0;
                self.lparams[b * 4 + 3] = if (b == 3) 0.05 else 0.0;
                self.seeds[b] = rng.int(u64);
                seed_u32[b * 2 + 0] = @floatFromInt(@as(u32, @truncate(self.seeds[b])));
                seed_u32[b * 2 + 1] = @floatFromInt(@as(u32, @truncate(self.seeds[b] >> 32)));
            }
            if (fill == .nonfinite) {
                for (0..B) |b| {
                    if (n > 3) self.pm[b * n + 3] = std.math.nan(f64);
                    host.plant(self.p[b * 3 * r ..][0 .. 3 * r], 3, r);
                }
            }
            self.rig.reset();
            self.args = .{
                try self.rig.input(.float32, &.{ cint(B), cint(n) }, self.pm),
                try self.rig.input(.uint32, &.{ cint(B), cint(n) }, self.pi),
                try self.rig.input(.float32, &.{ cint(B), cint(3 * r) }, self.p),
                try self.rig.input(.bfloat16, &.{ cint(B), 1, cint(r) }, self.st),
                try self.rig.input(.float32, &.{1}, &.{MCAP}),
                try self.rig.input(.float32, &.{ cint(B), 4 }, &self.lparams),
                try self.rig.input(.uint32, &.{ cint(B), 2 }, &seed_u32),
                try self.rig.input(.int32, &.{1}, &.{@floatFromInt(self.step)}),
            };
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return B * (2 + 2 * K + self.shape.rows);
        }

        fn fail(self: *Self, comptime fmt: []const u8, args: anytype) []const u8 {
            return std.fmt.bufPrint(&self.note, fmt, args) catch "mismatch";
        }

        pub fn reference(_: *const Self, want: []f64, mag: []f64) !void {
            @memset(want, 0);
            @memset(mag, 0);
        }

        pub fn check(self: *Self, _: spec.Gate) !?[]const u8 {
            const bytes = self.rig.outputBytes();
            const n = self.shape.n;
            const r = self.shape.rows;
            const off_tok: usize = 0;
            const off_cands: usize = off_tok + 4 * B;
            const off_probs: usize = off_cands + 4 * B * K;
            const off_draw: usize = off_probs + 4 * B * K;
            const off_nst: usize = off_draw + B;
            for (0..B) |b| {
                const pm = self.pm[b * n ..][0..n];
                const pi = self.pi[b * n ..][0..n];
                var top_v: [K]f64 = @splat(-std.math.inf(f64));
                var top_i: [K]usize = @splat(0xffffffff);
                var nv: usize = 0;
                for (0..K) |k| {
                    var best: ?usize = null;
                    for (0..n) |g| if (pi[g] != NONE_IDX) {
                        const gid: usize = @intFromFloat(pi[g]);
                        if (k > 0 and !better(top_v[k - 1], top_i[k - 1], pm[g], gid)) continue;
                        if (best == null or better(pm[g], gid, pm[best.?], @intFromFloat(pi[best.?]))) best = g;
                    };
                    if (best == null) break;
                    top_v[k] = pm[best.?];
                    top_i[k] = @intFromFloat(pi[best.?]);
                    nv = k + 1;
                }
                const got_tok = std.mem.readInt(i32, bytes[off_tok + 4 * b ..][0..4], .little);
                const got_draw = bytes[off_draw + b];
                var want_probs: [K]f64 = @splat(0);
                var want_draw: usize = 0;
                const temp = self.lparams[b * 4 + 0];
                const top_k: usize = @intFromFloat(self.lparams[b * 4 + 1]);
                const top_p = self.lparams[b * 4 + 2];
                const min_p = self.lparams[b * 4 + 3];
                if (nv > 0) {
                    if (temp <= 0 or top_k == 1) {
                        want_probs[0] = 1.0;
                        want_draw = 0;
                    } else {
                        var c: [K]f64 = undefined;
                        var max_s: f64 = -std.math.inf(f64);
                        const inv_t = 1.0 / temp;
                        for (0..nv) |k| {
                            c[k] = capped(top_v[k]);
                            max_s = @max(max_s, c[k] * inv_t);
                        }
                        var sum_w: f64 = 0;
                        for (0..nv) |k| {
                            want_probs[k] = @exp(c[k] * inv_t - max_s);
                            sum_w += want_probs[k];
                        }
                        for (0..nv) |k| want_probs[k] /= sum_w;
                        var keep: usize = nv;
                        if (top_k > 0 and top_k < keep) keep = top_k;
                        if (min_p > 0) {
                            const cut = min_p * want_probs[0];
                            var mkeep: usize = 1;
                            while (mkeep < keep and want_probs[mkeep] >= cut) : (mkeep += 1) {}
                            keep = mkeep;
                        }
                        if (top_p > 0 and top_p < 1.0) {
                            var cum: f64 = 0;
                            var pkeep: usize = 0;
                            while (pkeep < keep) {
                                cum += want_probs[pkeep];
                                pkeep += 1;
                                if (cum >= top_p) break;
                            }
                            keep = @max(@as(usize, 1), pkeep);
                        }
                        var kept_sum: f64 = 0;
                        for (0..keep) |k| kept_sum += want_probs[k];
                        for (0..nv) |k| want_probs[k] = if (k < keep) want_probs[k] / kept_sum else 0.0;
                        var h = self.seeds[b] ^ (0x9e3779b97f4a7c15 *% (@as(u64, self.step) + 1));
                        h = (h ^ (h >> 30)) *% 0xbf58476d1ce4e5b9;
                        h = (h ^ (h >> 27)) *% 0x94d049bb133111eb;
                        h = h ^ (h >> 31);
                        const u: f64 = (@as(f64, @floatFromInt(h >> 41)) + 0.5) * 0x1p-23;
                        var acc: f64 = 0;
                        want_draw = keep - 1;
                        for (0..keep) |k| {
                            acc += want_probs[k];
                            if (acc >= u) {
                                want_draw = k;
                                break;
                            }
                        }
                    }
                }
                for (0..K) |k| {
                    const gc = std.mem.readInt(i32, bytes[off_cands + 4 * (b * K + k) ..][0..4], .little);
                    const wc: i32 = if (k < nv) @intCast(top_i[k]) else -1;
                    if (gc != wc) return self.fail("lane {d} cand {d}: got {d} want {d}", .{ b, k, gc, wc });
                    const gp = spec.read(.f32, bytes[off_probs..], b * K + k);
                    if (std.math.isNan(want_probs[k])) {
                        if (!std.math.isNan(gp)) return self.fail("lane {d} prob {d}: expected NaN", .{ b, k });
                    } else if (!(@abs(gp - want_probs[k]) <= 2e-5)) {
                        return self.fail("lane {d} prob {d}: got {d} want {d}", .{ b, k, gp, want_probs[k] });
                    }
                }
                if (nv > 0 and !std.math.isNan(want_probs[0])) {
                    if (got_draw != want_draw) return self.fail("lane {d}: draw {d} want {d}", .{ b, got_draw, want_draw });
                    if (got_tok != @as(i32, @intCast(top_i[want_draw]))) return self.fail("lane {d}: tok {d} want {d}", .{ b, got_tok, top_i[want_draw] });
                }
                const p_row = self.p[b * 3 * r ..][0 .. 3 * r];
                const st_row = self.st[b * r ..][0..r];
                for (0..r) |i| {
                    const keep = host.mlxSig(.bfloat16, .{ .v = p_row[i] });
                    const th = std.math.tanh(p_row[r + i]);
                    const cand = bf(.{ .v = th, .e = PRECISE * @abs(th) });
                    const kept = bf(.{ .v = keep.v * st_row[i], .e = keep.e * @abs(st_row[i]) });
                    const left = bf(.{ .v = 1 - keep.v, .e = keep.e });
                    const blend = bf(.{ .v = left.v * cand.v, .e = left.e * @abs(cand.v) + cand.e * @abs(left.v) });
                    const out = bf(.{ .v = kept.v + blend.v, .e = kept.e + blend.e });
                    const gn = spec.read(.bf16, bytes[off_nst..], b * r + i);
                    if (std.math.isNan(out.v) != std.math.isNan(gn)) return self.fail("lane {d} state {d}: NaN mismatch", .{ b, i });
                    if (std.math.isFinite(out.v) and !(@abs(gn - out.v) <= host.allowance(out.e) + 1e-2 * @abs(out.v) + 1e-3)) {
                        return self.fail("lane {d} state {d}: got {d} want {d}", .{ b, i, gn, out.v });
                    }
                }
            }
            return null;
        }

        fn wrapper(self: *Self) ![]const u8 {
            var g = ops.Graph.init(self.rig.a, self.rig.stream());
            defer g.deinit();
            const x = self.args;
            const o = try kernels.markovPickSample(&g, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], @intCast(K));
            return self.rig.bytesOf(&.{ o.token, o.cands, o.probs, o.draw, o.state });
        }
    };
}

fn one(_: Shape) usize {
    return 1;
}

fn picksOf(shape: Shape) usize {
    return shape.rows * PICKS;
}

fn picksDepth(_: Shape) usize {
    return PICKS;
}

/// The picks' chain of adds, then the taps'.
fn sumDepth(_: Shape) usize {
    return PICKS + KT;
}

fn none(_: Shape) usize {
    return 0;
}

const router_launch = metal.Launch{ .name = "msv_inkling2_router", .inputs = &.{ "X", "RT" }, .outputs = &.{"SC"}, .source = source("plugins/inkling2/kernels/router.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// The widest stream a router row reads here.
const ROUTER_MAX_D = 4096;

/// A few rows' router logits: rows x experts x hidden, f32 throughout (`kernels.routerRows`).
const Router = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &router_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    /// `x` `[S, D]`, `rt` `[E, D]`.
    x: []f64 = &.{},
    rt: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(al: std.mem.Allocator) Router {
        return .{ .rig = metal.Rig.init(al), .arena = .init(al) };
    }

    pub fn deinit(self: *Router) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Router, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k > ROUTER_MAX_D) return null;
        var geo = metal.Geometry{ .grid = .{ @intCast(32 * shape.n), @intCast(shape.rows), 1 }, .tg = .{ 32, 1, 1 } };
        geo.out(&.{ @intCast(shape.rows), @intCast(shape.n) }, .float32);
        geo.int("D", shape.k);
        geo.int("E", shape.n);
        return geo;
    }

    pub fn prepare(self: *Router, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const al = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d = shape.k;
        self.x = try spread(al, rng, shape.rows * d, .f32);
        self.rt = try spread(al, rng, shape.n * d, .f32);
        switch (fill) {
            .random => {},
            // In the router's rows, which every row of the stream reads.
            .nonfinite => plant(self.rt, d),
            // Gate 4: a stream of ones over rows of 1, then 2^-12s, then -1: fp32 adds every small one, a half or
            // bf16 sum drops those it meets beside the 1.
            .stress => {
                @memset(self.x, 1);
                for (self.rt, 0..) |*v, i| v.* = if (i % d == 0) 1 else if (i % d == d - 1) -1 else 0x1p-12;
            },
        }
        self.rig.reset();
        self.args = .{
            try self.rig.input(.float32, &.{ 1, @intCast(shape.rows), @intCast(d) }, self.x),
            try self.rig.input(.float32, &.{ @intCast(shape.n), @intCast(d) }, self.rt),
        };
        return true;
    }

    pub fn run(self: *Router) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Router) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Output `o`'s products, row by expert.
    fn products(self: *const Router, o: usize, out: []f64) void {
        const d = self.shape.k;
        const xr = self.x[(o / self.shape.n) * d ..][0..d];
        const wr = self.rt[(o % self.shape.n) * d ..][0..d];
        for (out, xr, wr) |*t, p, q| t.* = p * q;
    }

    pub fn reference(self: *const Router, want: []f64, mag: []f64) !void {
        var t: [ROUTER_MAX_D]f64 = undefined;
        const terms = t[0..self.shape.k];
        for (want, mag, 0..) |*w, *m, o| {
            self.products(o, terms);
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (terms) |v| {
                sum += v;
                abs += @abs(v);
            }
            w.* = sum;
            m.* = if (std.math.isFinite(abs)) abs else 0;
        }
    }

    pub fn simulate(self: *const Router, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var t: [ROUTER_MAX_D]f64 = undefined;
        const terms = t[0..self.shape.k];
        for (out, 0..) |*o, i| {
            self.products(i, terms);
            o.* = spec.sumIn(acc, order, terms);
        }
    }

    fn wrapper(self: *Router) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        return self.rig.bytesOf(&.{try kernels.routerRows(&g, self.args[0], self.args[1])});
    }
};

fn routerDepth(shape: Shape) usize {
    return shape.k;
}

const norm_launch = metal.Launch{ .name = "msv_inkling2_norm", .inputs = &.{ "Y", "NW0", "NW1", "NW2", "RT", "PR", "A", "MS", "F", "G" }, .outputs = &.{ "X", "SCORES" }, .source = source("plugins/inkling2/kernels/norm.metal"), .tg_bytes = 4 * ((768 / 32) * 3 + 3), .m1 = 1024, .m2 = 1024, .adapts = true };

/// The model's norm epsilon, as the kernel reads it.
const NORM_EPS: f32 = 1e-6;

fn sum64(x: []const f64) f64 {
    var t: f64 = 0;
    for (x) |v| t += v;
    return t;
}

/// The visit's weighted RMS norms (`kernels.norm` and `kernels.normGated`): a later pass's three attention inputs, or
/// the MLP input (with the router's scores over it when `routed`), optionally fusing the message gate (`gated_in`).
fn Norm(comptime dt: mlx.mlx_dtype, comptime routed: bool, comptime gated_in: bool, comptime streams: usize) type {
    return NormEx(dt, routed, gated_in, streams, false, false);
}

/// Weighted RMS norm over `streams` rows (`norm.metal`), with optional `vec4` float4 path and broadcast `compact_a`.
fn NormEx(comptime dt: mlx.mlx_dtype, comptime routed: bool, comptime gated_in: bool, comptime streams: usize, comptime vec4: bool, comptime compact_a: bool) type {
    return struct {
        const Self = @This();
        const J: usize = streams;
        const E: usize = if (routed) EXPERTS else 0;
        rig: metal.Rig,
        launch: *const metal.Launch = &norm_launch,
        arena: std.heap.ArenaAllocator,
        shape: Shape = undefined,
        /// `y` `[J, S, D]` (or `a`, `ms`, `f`, `g` when `gated_in`), `nw` `[D]` each, `rt` `[E, D]`.
        y: []f64 = &.{},
        a_buf: []f64 = &.{},
        ms_buf: []f64 = &.{},
        f_buf: []f64 = &.{},
        g_buf: []f64 = &.{},
        nw: [3][]f64 = undefined,
        rt: []f64 = &.{},
        args: [10]mlx.mlx_array = undefined,

        fn init(al: std.mem.Allocator) Self {
            return .{ .rig = metal.Rig.init(al), .arena = .init(al) };
        }

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            self.arena.deinit();
        }

        pub fn geometry(_: *const Self, shape: Shape) ?metal.Geometry {
            if (shape.rows == 0 or shape.n != J or shape.k == 0) return null;
            const d: c_int = @intCast(shape.k);
            if (vec4) {
                const tg = kernels.streamGroupVec4(@intCast(shape.k), kernels.norm_vec4_max_threads) orelse return null;
                var geo = metal.Geometry{ .grid = .{ tg, @intCast(shape.rows), 1 }, .tg = .{ tg, 1, 1 } };
                geo.out(&.{ @intCast(J), @intCast(shape.rows), d }, dt);
                geo.out(&.{1}, .float32);
                geo.unread = 0b10;
                geo.dtype("T", dt);
                geo.int("TG", tg);
                geo.int("D", d);
                geo.int("J", @as(c_int, J));
                geo.int("E", @as(c_int, 0));
                geo.int("ONE_TG", @as(c_int, 1));
                geo.int("GATED", @as(c_int, 1));
                geo.int("VEC4", @as(c_int, 1));
                return geo;
            }
            const tg = kernels.streamGroup(@intCast(shape.k)) orelse return null;
            const one_tg = if (gated_in)
                @divExact(d, tg) <= 4
            else
                shape.rows >= 64 and !routed and @divExact(d, tg) <= 4 and @import("../../mlx/device.zig").naxAvailable();
            const extra: c_int = if (routed) @divTrunc(@as(c_int, E) * 32 + tg - 1, tg) * tg else 0;
            var geo = metal.Geometry{ .grid = .{ if (one_tg) tg else d + extra, @intCast(shape.rows), 1 }, .tg = .{ tg, 1, 1 } };
            geo.out(&.{ @intCast(J), @intCast(shape.rows), d }, dt);
            if (routed) geo.out(&.{ @intCast(shape.rows), @intCast(E) }, .float32) else {
                geo.out(&.{1}, .float32);
                geo.unread = 0b10;
            }
            geo.dtype("T", dt);
            geo.int("TG", tg);
            geo.int("D", d);
            geo.int("J", @as(c_int, J));
            geo.int("E", @as(c_int, E));
            geo.int("ONE_TG", @as(c_int, @intFromBool(one_tg)));
            geo.int("GATED", @as(c_int, @intFromBool(gated_in)));
            geo.int("VEC4", @as(c_int, 0));
            return geo;
        }

        pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
            if (self.geometry(shape) == null) return false;
            self.shape = shape;
            _ = self.arena.reset(.retain_capacity);
            const al = self.arena.allocator();
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const d = shape.k;
            const total = J * shape.rows * d;
            const ja: usize = if (compact_a) 1 else J;
            for (&self.nw) |*w| w.* = try spread(al, rng, d, elemOf(dt));
            self.rt = try spread(al, rng, E * d, .f32);
            if (gated_in) {
                self.a_buf = try spread(al, rng, ja * shape.rows * d, .f32);
                self.ms_buf = try spread(al, rng, total, .f32);
                self.f_buf = try host.uniform(al, rng, total, -2, 2, .float32);
                self.g_buf = try host.uniform(al, rng, total, -2, 2, .float32);
                switch (fill) {
                    .random => {},
                    .nonfinite => plant(self.a_buf, d),
                    .stress => {
                        for (self.a_buf) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 65))) - 32);
                        @memset(self.ms_buf, 0);
                        @memset(self.f_buf, 0);
                        @memset(self.g_buf, 0);
                        for (self.nw) |w| @memset(w, 1);
                    },
                }
            } else {
                self.y = try spread(al, rng, total, .f32);
                switch (fill) {
                    .random => {},
                    .nonfinite => plant(self.y, d),
                    // Gate 4: the sums of squares over integers (exact in fp32, past fp16's range); weights of one and a
                    // router of zeros, so only those sums can miss.
                    .stress => {
                        for (self.y) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 65))) - 32);
                        for (self.nw) |w| @memset(w, 1);
                        @memset(self.rt, 0);
                    },
                }
            }
            self.rig.reset();
            const dd: c_int = @intCast(d);
            const s: c_int = @intCast(shape.rows);
            const nw0 = try self.rig.input(dt, &.{dd}, self.nw[0]);
            const nw1 = try self.rig.input(dt, &.{dd}, self.nw[1]);
            const nw2 = try self.rig.input(dt, &.{dd}, self.nw[2]);
            const eps = try self.rig.input(.float32, &.{1}, &.{@as(f64, NORM_EPS)});
            if (gated_in) {
                const a_in = try self.rig.input(.float32, &.{ @intCast(ja), s, dd }, self.a_buf);
                const ms_in = try self.rig.input(.float32, &.{ @intCast(J), s, dd }, self.ms_buf);
                const f_in = try self.rig.input(.float32, &.{ @intCast(J), s, dd }, self.f_buf);
                const g_in = try self.rig.input(.float32, &.{ @intCast(J), s, dd }, self.g_buf);
                self.args = .{ a_in, nw0, nw1, nw2, a_in, eps, a_in, ms_in, f_in, g_in };
            } else {
                const y = try self.rig.input(.float32, &.{ @intCast(J), s, dd }, self.y);
                self.args = .{ y, nw0, nw1, nw2, if (routed) try self.rig.input(.float32, &.{ @intCast(E), dd }, self.rt) else y, eps, y, y, y, y };
            }
            return true;
        }

        pub fn run(self: *Self) !void {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
        }

        pub fn count(self: *const Self) usize {
            return (J * self.shape.k + E) * self.shape.rows;
        }

        /// Every output: float64 (`acc` null) or with the sums run in `acc` in `order` (gate 4).
        fn outputsIn(self: *const Self, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
            const s = self.shape.rows;
            const d = self.shape.k;
            const nx = J * s * d;
            const a = self.arena.child_allocator;
            const row_buf = try a.alloc(f64, d);
            defer a.free(row_buf);
            const row_abs = try a.alloc(f64, d);
            defer a.free(row_abs);
            const sq = try a.alloc(f64, d);
            defer a.free(sq);
            const normed = try a.alloc(f64, d);
            defer a.free(normed);
            const terms = try a.alloc(f64, d);
            defer a.free(terms);
            for (0..J) |j| for (0..s) |r| {
                const off = (j * s + r) * d;
                const a_off = ((if (compact_a) 0 else j) * s + r) * d;
                const row: []const f64 = if (gated_in) blk: {
                    for (0..d) |c| {
                        const t1 = (1 - std.math.tanh(self.f_buf[off + c])) * self.a_buf[a_off + c];
                        const t2 = std.math.tanh(self.g_buf[off + c]) * self.ms_buf[off + c];
                        row_buf[c] = t1 + t2;
                        row_abs[c] = @abs(t1) + @abs(t2);
                    }
                    break :blk row_buf;
                } else self.y[off..][0..d];
                for (sq, row) |*q, v| q.* = v * v;
                const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else sum64(sq);
                const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(d)) + @as(f64, NORM_EPS));
                for (want[off..][0..d], row, self.nw[j], 0..) |*o, v, w, c| {
                    o.* = v * inv * w;
                    if (mag) |m| m[off + c] = @abs(o.*) / 2 + (if (gated_in) row_abs[c] * inv * @abs(w) else 0);
                }
                if (!routed or j != 0) continue;
                // The router reads the normed row as the stream holds it.
                for (normed, row, self.nw[0]) |*n, v, w| n.* = spec.roundTo(elemOf(dt), v * inv * w);
                for (0..E) |ex| {
                    for (terms, normed, self.rt[ex * d ..][0..d]) |*t, n, q| t.* = n * q;
                    want[nx + r * E + ex] = if (acc) |ac| spec.sumIn(ac, order, terms) else sum64(terms);
                    if (mag) |m| {
                        var abs: f64 = 0;
                        for (terms) |t| abs += @abs(t);
                        m[nx + r * E + ex] = if (std.math.isFinite(abs)) abs else 0;
                    }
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
            var cfg: config.Config = undefined;
            cfg.hidden_size = @intCast(self.shape.k);
            cfg.num_experts = @intCast(EXPERTS);
            cfg.rms_norm_eps = NORM_EPS;
            const x = self.args;
            if (gated_in) {
                const o = try kernels.normGated(&g, &cfg, null, x[6], x[7], x[8], x[9], .{ x[1], x[2], x[3] }, @intCast(J), dt);
                return self.rig.bytesOf(&.{o});
            }
            const o = try kernels.norm(&g, &cfg, x[0], .{ x[1], x[2], x[3] }, @intCast(J), dt, if (routed) x[4] else null);
            return self.rig.bytesOf(if (routed) &.{ o[0], o[1] } else &.{o[0]});
        }
    };
}

fn sumHout(shape: Shape) usize {
    return shape.rows * shape.k;
}

fn sumNst(shape: Shape) usize {
    return (KT - 1) * (2 * KV + 2 * shape.k);
}

fn normsOf(shape: Shape) usize {
    return shape.n * shape.rows * shape.k;
}

fn scoresOf(shape: Shape) usize {
    return shape.rows * EXPERTS;
}

fn rowLength(shape: Shape) usize {
    return shape.k;
}

// ── sort_inv and NAX prefill gate_up (`moe_nax_up`) ──

const sort_inv_launch = metal.Launch{ .name = "msv_inkling2_sort_inv", .inputs = &.{ "ORDER", "FLAT" }, .outputs = &.{ "SEL", "RMAP", "INV" }, .source = source("plugins/inkling2/kernels/sort_inv.metal"), .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// `sort_inv.metal`: rows = tokens S, n = top_k, k = experts E (`N = S * top_k`). Exact permutation check.
const SortInv = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &sort_inv_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    order: []u32 = &.{},
    flat: []u32 = &.{},
    args: [2]mlx.mlx_array = undefined,
    msg: [200]u8 = undefined,

    fn init(a: std.mem.Allocator) SortInv {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *SortInv) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const SortInv, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return null;
        const n: c_int = @intCast(shape.rows * shape.n);
        var g = metal.Geometry{ .grid = .{ n, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{n}, .uint32);
        g.out(&.{n}, .uint32);
        g.out(&.{n}, .uint32);
        g.int("KSEL", shape.n);
        return g;
    }

    pub fn prepare(self: *SortInv, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows * shape.n;
        self.flat = try a.alloc(u32, n);
        self.order = try a.alloc(u32, n);
        if (fill == .nonfinite) {
            const v: u32 = if (rng.boolean()) @intCast(shape.k - 1) else 0;
            @memset(self.flat, v);
        } else {
            for (self.flat) |*v| v.* = rng.uintLessThan(u32, @intCast(shape.k));
        }
        for (self.order, 0..) |*o, i| o.* = @intCast(i);
        const Ctx = struct {
            flat: []const u32,
            fn less(ctx: @This(), x: u32, y: u32) bool {
                return if (ctx.flat[x] != ctx.flat[y]) ctx.flat[x] < ctx.flat[y] else x < y;
            }
        };
        std.mem.sort(u32, self.order, Ctx{ .flat = self.flat }, Ctx.less);
        const of = try a.alloc(f64, n);
        const ff = try a.alloc(f64, n);
        for (of, self.order) |*d, v| d.* = @floatFromInt(v);
        for (ff, self.flat) |*d, v| d.* = @floatFromInt(v);
        self.rig.reset();
        self.args = .{
            try self.rig.input(.uint32, &.{@intCast(n)}, of),
            try self.rig.input(.uint32, &.{@intCast(n)}, ff),
        };
        return true;
    }

    pub fn run(self: *SortInv) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SortInv) usize {
        return 3 * self.shape.rows * self.shape.n;
    }

    pub fn reference(_: *const SortInv, _: []f64, _: []f64) !void {
        return error.IntegerKernelHasNoFloat64Outputs;
    }

    pub fn check(self: *SortInv, _: spec.Gate) !?[]const u8 {
        const out = self.rig.outputBytes();
        const n = self.shape.rows * self.shape.n;
        const ksel = self.shape.n;
        for (0..n) |i| {
            const o = self.order[i];
            const got_sel = std.mem.readInt(u32, out[4 * i ..][0..4], .little);
            const got_rmap = std.mem.readInt(u32, out[4 * (n + i) ..][0..4], .little);
            const got_inv = std.mem.readInt(u32, out[4 * (2 * n + o) ..][0..4], .little);
            if (got_sel != self.flat[o]) return std.fmt.bufPrint(&self.msg, "SEL[{d}] = {d}, want {d}", .{ i, got_sel, self.flat[o] }) catch &self.msg;
            if (got_rmap != o / ksel) return std.fmt.bufPrint(&self.msg, "RMAP[{d}] = {d}, want {d}", .{ i, got_rmap, o / ksel }) catch &self.msg;
            if (got_inv != i) return std.fmt.bufPrint(&self.msg, "INV[{d}] = {d}, want {d}", .{ o, got_inv, i }) catch &self.msg;
        }
        return null;
    }

    fn wrapper(self: *SortInv) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const o = try kernels.sortInvOrder(&g, self.args[0], self.args[1], @intCast(self.shape.n));
        return self.rig.bytesOf(&o);
    }
};

const MoeFmt = enum { affine, nvfp4, mxfp4 };
const MOE_NAX_E: usize = 16;
const moe_nax_up_launch = metal.Launch{
    .name = "msv_inkling2_moe_nax_up",
    .inputs = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params", "rmap", "esc", "caps" },
    .outputs = &.{"y"},
    .source = source("plugins/inkling2/kernels/moe_nax_up.metal"),
    .header = gqn.NAX_HEADER ++ source("kernels/moe/gather_qmm_nax_mapped_header.metal"),
    .tg_bytes = 2 * 64 * (64 + 8) * 2,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

fn moeReflect(codes: []u8, rows: usize, k: usize) void {
    for (0..rows) |r| {
        const c = codes[r * k ..][0..k];
        for (32..40) |j| c[j] &= 1;
        for (0..k / 2) |j| c[k - 1 - j] = c[j];
    }
}

fn moeStressX(rng: std.Random, v: []f64, k: usize) void {
    host.mirroredWide(rng, v, k);
    const h = k / 2;
    for (0..v.len / k) |r| std.mem.reverse(f64, v[r * k + h ..][0 .. k - h]);
}

fn moeHostTiles(ids: []const f64, ne: usize, bm: usize, max_tiles: usize, tiles: []u32) u32 {
    @memset(tiles, 0);
    var t: usize = 0;
    for (0..ne) |e| {
        var start: usize = 0;
        var end: usize = 0;
        for (ids, 0..) |v, i| if (@as(usize, @intFromFloat(v)) == e) {
            if (end == 0) start = i;
            end = i + 1;
        };
        const cnt = end - start;
        for (0..(cnt + bm - 1) / bm) |j| {
            if (t < max_tiles) {
                const r = start + j * bm;
                tiles[4 * t ..][0..4].* = .{ @intCast(r), @intCast(e), @intCast(@min(bm, start + cnt - r)), 0 };
            }
            t += 1;
        }
    }
    return @intCast(@min(t, max_tiles));
}

fn moeNaxDepth(shape: Shape) usize {
    return shape.k + 4;
}

/// NAX prefill `gate_up` (`moe_nax_up.metal`): direct `rmap` gather + interleaved soft-capped SwiGLU across
/// NVFP4, MXFP4 and affine 2/3/4/8-bit. `rows` = tokens S (`M = S * PICKS`), `n` = intermediate width I (`N_full = 2 I`), `k` = hidden K.
const MoeNaxUp = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &moe_nax_up_launch,
    arena: std.heap.ArenaAllocator,
    fmt: MoeFmt,
    bits: u32,
    gs: usize,
    scaled: bool,
    shape: Shape = undefined,
    m: usize = 0,
    x: []f64 = &.{},
    rmap: []f64 = &.{},
    ids: []f64 = &.{},
    esc: []f64 = &.{},
    aff: host.Affine,
    fp4_codes: []u8 = &.{},
    fp4_sc: []u8 = &.{},
    w_bf16: []f64 = &.{},
    dv: []f64 = &.{},
    dm: []f64 = &.{},
    args: [10]mlx.mlx_array = undefined,
    sel_arr: mlx.mlx_array = .{ .ctx = null },
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, fmt: MoeFmt, bits: u32, gs: usize, scaled: bool) MoeNaxUp {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .fmt = fmt, .bits = bits, .gs = gs, .scaled = scaled, .aff = .{ .bits = bits, .gs = gs, .n = 0, .k = 0 } };
    }

    pub fn deinit(self: *MoeNaxUp) void {
        self.rig.deinit();
        self.aff.deinit(self.rig.a);
        self.arena.deinit();
    }

    fn mx(self: *const MoeNaxUp) bool {
        return self.fmt != .affine;
    }

    fn routed(shape: Shape) usize {
        return shape.rows * PICKS;
    }

    fn planAt(shape: Shape) gqn.Plan {
        return gqn.plan(@intCast(routed(shape)), MOE_NAX_E, @intCast(shape.k), @intCast(2 * shape.n), false);
    }

    fn maxTiles(shape: Shape, bm: usize) usize {
        const m = routed(shape);
        return (m + bm - 1) / bm + @min(MOE_NAX_E, m);
    }

    fn weightAt(self: *const MoeNaxUp, r: usize, i: usize) f64 {
        const at = r * self.shape.k + i;
        if (self.fmt == .affine) {
            const g = at / self.gs;
            return @as(f64, @floatFromInt(self.aff.codes[at])) * self.aff.scales[g] + self.aff.biases[g];
        }
        const s = self.fp4_sc[at / self.gs];
        if (self.fmt == .mxfp4) return host.e2m1(self.fp4_codes[at]) * host.e8m0(s);
        if (s & 0x7f == 0x7f) return std.math.nan(f64);
        return host.e2m1(self.fp4_codes[at]) * host.e4m3(s);
    }

    pub fn geometry(self: *const MoeNaxUp, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return null;
        if ((2 * shape.n) % 64 != 0 or shape.k % 32 != 0 or shape.k % self.gs != 0) return null;
        const m = routed(shape);
        if (m < 16) return null;
        const p = planAt(shape);
        const mt: c_int = @intCast(maxTiles(shape, @intCast(p.bm)));
        const n_full: c_int = @intCast(2 * shape.n);
        const cols = @divTrunc(n_full + 63, 64);
        const gx = if (p.gx > 0) p.gx else cols;
        const gy = if (p.gx > 0) @divTrunc(mt + p.gx - 1, p.gx) * cols else mt;
        var g = metal.Geometry{ .grid = .{ gx * 32, gy * 2, @divTrunc(p.bm, 32) }, .tg = .{ 32, 2, @divTrunc(p.bm, 32) } };
        g.out(&.{ @intCast(m), 1, @intCast(shape.n) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("GS", self.gs);
        g.int("BITS", self.bits);
        g.int("MX", @as(c_int, @intFromBool(self.mx())));
        g.int("SCHED", @as(c_int, if (p.sched == .db) 1 else 0));
        g.int("ALIGN_N", @as(c_int, @intFromBool(@rem(n_full, 64) == 0)));
        g.int("ALIGN_K", @as(c_int, @intFromBool(@rem(@as(c_int, @intCast(shape.k)), p.bk) == 0)));
        g.int("BM", p.bm);
        g.int("BK", p.bk);
        g.int("GX", p.gx);
        g.int("PAD", p.pad);
        g.int("SCALED", @as(c_int, @intFromBool(self.scaled)));
        return g;
    }

    pub fn prepare(self: *MoeNaxUp, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (!@import("../../mlx/device.zig").naxAvailable()) return error.NaxOnly;
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        self.m = routed(shape);
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.w_bf16 = &.{};
        self.dv = &.{};
        self.dm = &.{};
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        const n_full = 2 * shape.n;
        const k = shape.k;
        const total_w_rows = MOE_NAX_E * n_full;

        // Ragged sorted expert ids over MOE_NAX_E experts (one empty, one 4x heavy, rest uniform).
        self.ids = try a.alloc(f64, self.m);
        var wsum: usize = 0;
        for (0..MOE_NAX_E) |e| wsum += if (e == 5) 0 else if (e % 8 == 0) 4 else 1;
        var pos: usize = 0;
        for (0..MOE_NAX_E) |e| {
            const wt: usize = if (e == 5) 0 else if (e % 8 == 0) 4 else 1;
            for (0..@min(self.m * wt / wsum, self.m - pos)) |_| {
                self.ids[pos] = @floatFromInt(e);
                pos += 1;
            }
        }
        while (pos < self.m) : (pos += 1) self.ids[pos] = @floatFromInt(MOE_NAX_E - 1);

        self.x = try a.alloc(f64, shape.rows * k);
        if (stress) moeStressX(rng, self.x, k) else host.uniformInto(rng, self.x, -1, 1, .bfloat16);
        if (fill == .nonfinite) host.plant(self.x, shape.rows, k);
        self.rmap = try a.alloc(f64, self.m);
        for (self.rmap, 0..) |*v, i| v.* = @floatFromInt((i * 73 + 11) % shape.rows);
        self.esc = try a.alloc(f64, MOE_NAX_E);
        for (self.esc) |*v| v.* = if (stress) 1.0 else spec.roundTo(.f32, 0.25 + 1.25 * rng.float(f64));

        self.rig.reset();
        const ci = struct {
            fn f(x: usize) c_int {
                return @intCast(x);
            }
        }.f;
        var w_arr: mlx.mlx_array = undefined;
        var s_arr: mlx.mlx_array = undefined;
        var b_arr: mlx.mlx_array = undefined;
        const zeros16: [16]f64 = @splat(0);
        if (self.fmt == .affine) {
            try self.aff.fill(self.rig.a, rng, total_w_rows, k, .bfloat16, stress);
            if (stress) {
                moeReflect(self.aff.codes, total_w_rows, k);
                self.rig.a.free(self.aff.words);
                self.aff.words = try host.packAffine(self.rig.a, self.aff.codes, total_w_rows, k, self.bits);
            }
            w_arr = try self.rig.input(.uint32, &.{ MOE_NAX_E, ci(n_full), ci(k * self.bits / 32) }, self.aff.words);
            s_arr = try self.rig.input(.bfloat16, &.{ MOE_NAX_E, ci(n_full), ci(k / self.gs) }, self.aff.scales);
            b_arr = try self.rig.input(.bfloat16, &.{ MOE_NAX_E, ci(n_full), ci(k / self.gs) }, self.aff.biases);
        } else {
            self.fp4_codes = try a.alloc(u8, total_w_rows * k);
            self.fp4_sc = try a.alloc(u8, total_w_rows * (k / self.gs));
            rng.bytes(self.fp4_codes);
            for (self.fp4_codes) |*c| c.* &= 15;
            const nv = self.fmt == .nvfp4;
            if (stress) {
                for (self.fp4_codes) |*c| c.* &= 7;
                moeReflect(self.fp4_codes, total_w_rows, k);
                @memset(self.fp4_sc, if (nv) 0x38 else 127);
            } else {
                for (self.fp4_sc) |*s| s.* = if (nv) host.e4m3Code(rng, -4, 0, false) else 121 + rng.uintLessThan(u8, 7);
            }
            const words = try host.packNibbles(a, self.fp4_codes);
            const scf = try a.alloc(f64, self.fp4_sc.len);
            for (scf, self.fp4_sc) |*o, s| o.* = @floatFromInt(s);
            w_arr = try self.rig.input(.uint32, &.{ MOE_NAX_E, ci(n_full), ci(k / 8) }, words);
            s_arr = try self.rig.input(.uint8, &.{ MOE_NAX_E, ci(n_full), ci(k / self.gs) }, scf);
            b_arr = try self.rig.input(.bfloat16, &.{16}, &zeros16);
        }

        const p = planAt(shape);
        const mt = maxTiles(shape, @intCast(p.bm));
        const tiles_u32 = try a.alloc(u32, 4 * mt);
        const tc = moeHostTiles(self.ids, MOE_NAX_E, @intCast(p.bm), mt, tiles_u32);
        const tf = try a.alloc(f64, tiles_u32.len);
        for (tf, tiles_u32) |*o, v| o.* = @floatFromInt(v);

        self.sel_arr = try self.rig.input(.uint32, &.{ci(self.m)}, self.ids);
        self.args = .{
            try self.rig.input(.bfloat16, &.{ ci(shape.rows), 1, ci(k) }, self.x),
            w_arr,
            s_arr,
            b_arr,
            try self.rig.input(.uint32, &.{ci(tf.len)}, tf),
            try self.rig.input(.uint32, &.{1}, &.{@floatFromInt(tc)}),
            try self.rig.input(.int32, &.{2}, &.{ @floatFromInt(n_full), @floatFromInt(k) }),
            try self.rig.input(.uint32, &.{ci(self.m)}, self.rmap),
            if (self.scaled) try self.rig.input(.float32, &.{MOE_NAX_E}, self.esc) else try self.rig.input(.float32, &.{16}, &zeros16),
            try self.rig.input(.float32, &.{4}, &caps),
        };
        return true;
    }

    pub fn run(self: *MoeNaxUp) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const MoeNaxUp) usize {
        return self.m * self.shape.n;
    }

    fn dots(self: *MoeNaxUp) !void {
        if (self.dv.len > 0) return;
        const a = self.arena.allocator();
        const n_full = 2 * self.shape.n;
        const k = self.shape.k;
        const w_rows = MOE_NAX_E * n_full;
        self.w_bf16 = try a.alloc(f64, w_rows * k);
        for (0..w_rows) |wr| for (0..k) |i| {
            self.w_bf16[wr * k + i] = host.rt(.bfloat16, self.weightAt(wr, i));
        };
        self.dv = try a.alloc(f64, self.m * n_full);
        self.dm = try a.alloc(f64, self.m * n_full);
        for (0..self.m) |r| {
            const e: usize = @intFromFloat(self.ids[r]);
            const xr = self.x[@as(usize, @intFromFloat(self.rmap[r])) * k ..][0..k];
            for (0..n_full) |col| {
                const wr = e * n_full + col;
                const d = host.dot(xr, self.w_bf16[wr * k ..][0..k]);
                self.dv[r * n_full + col] = d[0];
                self.dm[r * n_full + col] = d[1];
            }
        }
    }

    fn epilogue(self: *const MoeNaxUp, dv: []const f64, dm: []const f64, want: []f64, allow: ?[]f64) void {
        const n = self.shape.n;
        const n_full = 2 * n;
        const g32 = spec.gamma(@floatFromInt(self.shape.k + 4), host.U);
        for (0..self.m) |r| {
            const s: f64 = if (self.scaled) self.esc[@intFromFloat(self.ids[r])] else 1.0;
            for (0..n) |j| {
                const i = r * n + j;
                const g_i = r * n_full + 2 * j;
                const u_i = g_i + 1;
                const g_r = host.round(.bfloat16, .{ .v = dv[g_i], .e = g32 * dm[g_i] });
                const u_r = host.round(.bfloat16, .{ .v = dv[u_i], .e = g32 * dm[u_i] });
                const gv = g_r.v * s;
                const uv = u_r.v * s;
                const tg = std.math.tanh(gv * caps[0]);
                const tu = std.math.tanh(uv * caps[2]);
                const sig = 1.0 / (1.0 + @exp(-gv));
                const y = (tg * caps[1]) * (tu * caps[3]) * sig;
                want[i] = y;
                if (allow) |al| {
                    if (std.math.isFinite(y) and std.math.isFinite(gv) and std.math.isFinite(uv)) {
                        const eg = g_r.e * @abs(s) + host.U * @abs(gv);
                        const eu = u_r.e * @abs(s) + host.U * @abs(uv);
                        const df_dg = @abs(tu * caps[3]) * @abs(caps[1] * ((1.0 - tg * tg) * caps[0] * sig + tg * sig * (1.0 - sig)));
                        const df_du = @abs(tg * caps[1] * sig) * @abs(caps[3] * (1.0 - tu * tu) * caps[2]);
                        const err = df_dg * eg + df_du * eu + 16.0 * host.U * @abs(y);
                        al[i] = err + 0x1p-8 * (@abs(y) + err) + 0x1p-133;
                    } else {
                        al[i] = 0;
                    }
                }
            }
        }
    }

    pub fn reference(self: *MoeNaxUp, want: []f64, mag: []f64) !void {
        try self.dots();
        self.epilogue(self.dv, self.dm, want, mag);
    }

    pub fn simulate(self: *MoeNaxUp, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.dots();
        if (acc == .f32) {
            for (self.dm) |m| if (m >= 0x1p24) return error.StressPastExact;
            self.epilogue(self.dv, self.dm, out, null);
            return;
        }
        const a = self.rig.a;
        const n_full = 2 * self.shape.n;
        const k = self.shape.k;
        const dv = try a.dupe(f64, self.dv);
        defer a.free(dv);
        const t = try a.alloc(f64, k);
        defer a.free(t);
        for (0..self.m) |r| {
            const e: usize = @intFromFloat(self.ids[r]);
            const xr = self.x[@as(usize, @intFromFloat(self.rmap[r])) * k ..][0..k];
            for (0..@min(32, n_full)) |col| {
                const wr = e * n_full + col;
                for (t, xr, self.w_bf16[wr * k ..][0..k]) |*o, xv, wv| o.* = xv * wv;
                dv[r * n_full + col] = spec.sumIn(acc, order, t);
            }
        }
        self.epilogue(dv, self.dm, out, null);
    }

    pub fn check(self: *MoeNaxUp, at: spec.Gate) !?[]const u8 {
        try self.dots();
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        self.epilogue(self.dv, self.dm, buf[0..n], buf[n .. 2 * n]);
        const out = self.rig.outputBytes();
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(.bf16, out, i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }

    fn wrapper(self: *MoeNaxUp) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const mode: QuantMode = switch (self.fmt) {
            .affine => .affine,
            .nvfp4 => .nvfp4,
            .mxfp4 => .mxfp4,
        };
        const bank = struct {
            w: mlx.mlx_array,
            s: mlx.mlx_array,
            b: mlx.mlx_array,
            qp: struct { bits: u32, group_size: u32, mode: QuantMode },
        }{
            .w = self.args[1],
            .s = self.args[2],
            .b = if (self.mx()) .{ .ctx = null } else self.args[3],
            .qp = .{ .bits = self.bits, .group_size = @intCast(self.gs), .mode = mode },
        };
        const p = planAt(self.shape);
        const tiles: gqn.Tiles = .{ .tiles = self.args[4], .count = self.args[5], .max_tiles = @intCast(maxTiles(self.shape, @intCast(p.bm))) };
        const esc: mlx.mlx_array = if (self.scaled) self.args[8] else .{ .ctx = null };
        const y = try kernels.moeNaxUp(&g, self.args[0], self.args[7], &bank, esc, self.sel_arr, self.args[9], tiles, p);
        return self.rig.bytesOf(&.{y});
    }
};

const dtypes = [_]mlx.mlx_dtype{ .bfloat16, .float32 };

fn name(comptime what: []const u8, comptime dt: mlx.mlx_dtype) []const u8 {
    return what ++ (if (dt == .bfloat16) " bf16" else " f32");
}

pub fn register(set: *kc.Set) !void {
    try set.add(Act, .init(set.a), .{
        .name = "inkling2 act bf16",
        .accum = .none,
        .depth = none,
        // The scale, each arm's two products and tanh, their product, the sigmoid's exp and add, the divide.
        .ops = 11,
        .out = .bf16,
        // A 32-row and a 2048-row prompt chunk's picks (8 a row), without and with the release's per-expert scales.
        .served = &.{ .{ .rows = 256, .n = 1, .k = 1152 }, .{ .rows = 256, .n = 2, .k = 1152 }, .{ .rows = 16384, .n = 2, .k = 1152 } },
    }, null);
    try set.add(Sum, .init(set.a), .{
        .name = "inkling2 sum bf16",
        .accum = .f32,
        .depth = sumDepth,
        // A pick's two products; the tap products, the scale and the residual's add.
        .ops = 5,
        // The MLP output as the stream holds it, the conv's sum, and the scaled output, each rounded before the next.
        .mids = 3,
        .out = .bf16,
        // The conv's window: rows under it read the state.
        .tiles = .{ .{ .size = KT - 1 }, .{}, .{} },
        // A 32-row chunk without and with the release's per-expert scales, the narrowed prompt chunk.
        .served = &.{ .{ .rows = 32, .n = 1, .k = 2304 }, .{ .rows = 32, .n = 2, .k = 2304 }, .{ .rows = 2048, .n = 2, .k = 2304 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "eight picks and four taps, each sum then rounded to bf16: a half or bf16 sum's error is inside that rounding" },
    }, null);
    // Fused conv state update (`STATE=1`): short rows (`STRIP=0`, `RPS < KT-1`) and wide strips (`STRIP=1`, ts=16/32).
    try set.add(Sum, .initState(set.a), .{
        .name = "inkling2 sum bf16 (fused state)",
        .accum = .f32,
        .depth = sumDepth,
        .ops = 5,
        .mids = 3,
        .out = .bf16,
        .outs = &.{ .{ .elem = .bf16, .count = sumHout }, .{ .elem = .f32, .count = sumNst } },
        .tiles = .{ .{ .size = KT - 1 }, .{}, .{} },
        .served = &.{ .{ .rows = 32, .n = 1, .k = 2304 }, .{ .rows = 2, .n = 1, .k = 2304 }, .{ .rows = 32, .n = 2, .k = 2304 }, .{ .rows = 512, .n = 2, .k = 2304 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "eight picks and four taps, each sum then rounded to bf16: a half or bf16 sum's error is inside that rounding" },
    }, null);
    try set.add(TopK, .init(set.a), .{
        .name = "inkling2 topk",
        .accum = .f32,
        .depth = picksDepth,
        // The sigmoids' exp, add and divide; the weight's add, divide and scale.
        .ops = 6,
        .out = .f32,
        .outs = &.{ .{ .elem = .u32, .count = picksOf }, .{ .elem = .f32, .count = picksOf } },
        .nan = .{ .stated = "a NaN logit ranks nowhere; a slot past the ranked keys keeps its own index at weight zero" },
        // One row, a draft verify, a prompt chunk.
        .served = &.{ .{ .rows = 1, .n = PICKS, .k = EXPERTS }, .{ .rows = 8, .n = PICKS, .k = EXPERTS }, .{ .rows = 2048, .n = PICKS, .k = EXPERTS } },
        .sums = .{ .f16 = 100, .bf16 = 100, .exact = false },
    }, null);
    try set.add(Gate, .init(set.a, .float32), .{
        .name = "inkling2 gate (one row, f32 projections)",
        .accum = .f32,
        .depth = rankDepth,
        // Each arm's tanh and product, the one's complement, their add.
        .ops = 6,
        .out = .f32,
        // The attention inputs' three gates and the MLP's one, of a looped visit.
        .served = &.{ .{ .rows = 3, .n = 1, .k = 2304 }, .{ .rows = 1, .n = 1, .k = 2304 } },
        .sums = .{ .f16 = 16, .exact = false, .why = "a half sum drops only the few small terms it meets beside the one" },
    }, null);
    inline for (dtypes) |dt| {
        try set.add(Gated(dt), .init(set.a), .{
            .name = name("inkling2 gated", dt),
            .accum = .none,
            .depth = none,
            // The f32 product.
            .ops = 1,
            .out = elemOf(dt),
            .replaces = "astype f32 -> multiply -> astype",
            // One row, a draft verify, a prompt chunk: rows of 24 heads x 128.
            .served = &.{ .{ .rows = 1, .n = 1, .k = 3072 }, .{ .rows = 8, .n = 1, .k = 3072 }, .{ .rows = 2048, .n = 1, .k = 3072 } },
        }, null);
        try set.add(State(dt), .init(set.a), .{
            .name = name("inkling2 state", dt),
            .accum = .none,
            .depth = none,
            .out = .f32,
            // Fewer rows than the state holds keep some of the old one.
            .tiles = .{ .{ .size = KT - 1 }, .{}, .{} },
            // One row, and the narrowed prompt chunk: kv width 1024, hidden 2304.
            .served = &.{ .{ .rows = 1, .n = 1024, .k = 2304 }, .{ .rows = 2048, .n = 1024, .k = 2304 } },
        }, null);
        try set.add(Mask(dt), .init(set.a), .{
            .name = name("inkling2 relmask", dt),
            .accum = .none,
            .depth = none,
            .out = elemOf(dt),
            // A draft verify on a sliding and on a global layer, the most rows it takes.
            .served = &.{ .{ .rows = 8, .n = 1031, .k = 1024 }, .{ .rows = 8, .n = 4104, .k = 0 }, .{ .rows = kernels.small_rows, .n = 1055, .k = 1024 }, .{ .rows = 2, .n = 2, .k = 1024 } },
        }, null);
    }
    const split_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the softmax's exp leaves no sum exact: the stress inputs check the fp32 sums within the float64 bound" };
    // 4 and 8 rows behind a sliding layer's window and a global layer's keys; 8 KV heads of 3 query heads.
    try set.add(RelSplit, .init(set.a, 1024, false), .{
        .name = "inkling2 relsplit bf16 (sliding 1024)",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .tiles = .{ .{}, .{}, .{ .size = SKPS, .min = kernels.split_rows } },
        .served = &.{ .{ .rows = 8, .n = kernels.split_rows, .k = 1031 }, .{ .rows = 8, .n = kernels.split_from, .k = 1027 } },
        .sums = split_sums,
    }, null);
    try set.add(RelSplit, .init(set.a, 0, false), .{
        .name = "inkling2 relsplit bf16 (global)",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .tiles = .{ .{}, .{}, .{ .size = SKPS, .min = kernels.split_rows } },
        .served = &.{ .{ .rows = 8, .n = kernels.split_rows, .k = 4104 }, .{ .rows = 8, .n = kernels.split_from, .k = 300 } },
        .sums = split_sums,
    }, null);
    // A verify's read: 2 and 8 rows of their own behind a sliding window's keys and a global layer's.
    try set.add(RelSplit, .init(set.a, 1024, true), .{
        .name = "inkling2 relsplit bf16 (sliding 1024, own rows)",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .tiles = .{ .{}, .{}, .{ .size = SKPS, .min = kernels.split_rows + 1 } },
        .served = &.{ .{ .rows = 8, .n = kernels.split_rows, .k = 1031 }, .{ .rows = 8, .n = 2, .k = 1025 } },
        .sums = split_sums,
    }, null);
    try set.add(RelSplit, .init(set.a, 0, true), .{
        .name = "inkling2 relsplit bf16 (global, own rows)",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .tiles = .{ .{}, .{}, .{ .size = SKPS, .min = kernels.split_rows + 1 } },
        .served = &.{ .{ .rows = 8, .n = kernels.split_rows, .k = 4104 }, .{ .rows = 8, .n = 2, .k = 300 } },
        .sums = split_sums,
    }, null);
    // The DFlash2 draft: one lane, four at the full window (its oldest keys past the later rows' reach, the rings
    // wrapped), and sixteen short rings, every lane input bound.
    try set.add(DflashAttn, .init(set.a), .{
        .name = "inkling2 dflash_attn bf16",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = DBK }, .{} },
        .served = &.{ .{ .rows = 1, .n = 200, .k = 0 }, .{ .rows = 4, .n = DWIN - 1, .k = 900 }, .{ .rows = dflash2.max_lanes, .n = 120, .k = 333 } },
        .sums = split_sums,
    }, null);
    // A prompt's rows on the tensor unit: sliding and global, ungated/gated/raw-gated and inline global log-scaling, both dtypes.
    inline for (.{ .{ mlx.mlx_dtype.bfloat16, "bf16" }, .{ mlx.mlx_dtype.float16, "f16" } }) |d| inline for (.{
        .{ 1024, @as(u8, 0), false, "sliding 1024" },
        .{ 1024, @as(u8, 1), false, "sliding 1024, gated" },
        .{ 1024, @as(u8, 2), false, "sliding 1024, raw gate" },
        .{ 0, @as(u8, 0), false, "global" },
        .{ 0, @as(u8, 0), true, "global, log-scaled" },
        .{ 0, @as(u8, 1), true, "global, gated + log-scaled" },
    }) |w| {
        try set.add(RelNax, .init(set.a, d[0], w[0], w[1], w[2]), .{
            .name = "inkling2 relattn_nax " ++ d[1] ++ " (" ++ w[3] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = if (d[0] == .bfloat16) .bf16 else .f16,
            .nan = .{ .stated = "a planted NaN or infinity reaches every row whose key tiles hold it, a masked key's value at weight 0 included" },
            .nax = true,
            // 64 query rows a threadgroup in tiles of 16, keys in tiles of 32.
            .tiles = .{ .{ .size = 64, .min = 1 }, .{}, .{ .size = NAX_BK, .min = 1 } },
            .served = &.{ .{ .rows = 70, .n = 1, .k = 1200 }, .{ .rows = 40, .n = 2, .k = 64 } },
        }, null);
    };
    inline for (.{
        .{ NaxPass.first, "first pass" },
        .{ NaxPass.middle, "middle pass" },
        .{ NaxPass.last, "last pass" },
    }) |p| {
        try set.add(RelNax, .initPass(set.a, .bfloat16, 0, 1, true, p[0]), .{
            .name = "inkling2 relattn_nax bf16 (global, gated + log-scaled, " ++ p[1] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = if (p[0] == .last) .bf16 else .f32,
            .nan = .{ .stated = "a planted NaN or infinity reaches every row whose key tiles hold it, a masked key's value at weight 0 included" },
            .nax = true,
            .tiles = .{ .{ .size = 64, .min = 1 }, .{}, .{ .size = NAX_BK, .min = 1 } },
            .served = &.{ .{ .rows = 70, .n = 1, .k = 1200 }, .{ .rows = 40, .n = 2, .k = 128 } },
        }, null);
    }
    try set.add(RelComb, .init(set.a), .{
        .name = "inkling2 relcomb bf16",
        .accum = .f32,
        .depth = host.depthOne,
        // The gate's product, after the read's rounding to bf16.
        .ops = 1,
        .mids = 1,
        .out = .bf16,
        // 8 and 4 rows over a sliding window's 9 splits, a 4k and a 16k global layer's.
        .served = &.{ .{ .rows = 8, .n = 9, .k = SD }, .{ .rows = 4, .n = 33, .k = SD }, .{ .rows = 8, .n = 129, .k = SD } },
    }, null);
    // 8 slots behind a sliding window and behind a global layer's keys, and a two-slot launch.
    try set.add(RelSlots, .init(set.a), .{
        .name = "inkling2 relslots bf16",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .served = &.{ .{ .rows = 8, .n = 1031, .k = 1024 }, .{ .rows = 8, .n = 4104, .k = 0 }, .{ .rows = 2, .n = 300, .k = 0 } },
        .sums = split_sums,
    }, null);
    const markov_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the outputs round to bf16 or pass an exp: the stress inputs check the fp32 sums within the float64 bound" };
    // The release's drafter: rank 256, hidden 2304, 201024 head rows (the fold's real vocab 200058, 98 groups).
    try set.add(MarkovRnn, .init(set.a), .{
        .name = "inkling2 markov_rnn bf16",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .served = &.{.{ .rows = 1, .n = 256, .k = 2304 }},
        .sums = markov_sums,
    }, null);
    try set.add(MarkovFold, .init(set.a), .{
        .name = "inkling2 markov_fold bf16",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .outs = &.{ .{ .elem = .f32, .count = foldGroups }, .{ .elem = .u32, .count = foldGroups }, .{ .elem = .f32, .count = foldGroups } },
        .nan = .{ .stated = "MLX's argmax order: a NaN logit is a group's pick, its max and sum NaN" },
        .served = &.{ .{ .rows = 256, .n = 16384, .k = 16000 }, .{ .rows = 256, .n = 4096, .k = 4096 } },
        .sums = markov_sums,
    }, null);
    try set.add(MarkovPick, .init(set.a), .{
        .name = "inkling2 markov_pick bf16",
        .accum = .f32,
        .depth = host.depthOne,
        // The probability's exp and divide; the state's four bf16 roundings before its last.
        .ops = 2,
        .mids = 4,
        .out = .bf16,
        .outs = &.{ .{ .elem = .u32, .count = one }, .{ .elem = .f32, .count = one }, .{ .elem = .bf16, .count = one } },
        .served = &.{ .{ .rows = 256, .n = 98, .k = 1 }, .{ .rows = 256, .n = 8, .k = 1 } },
        .sums = markov_sums,
    }, null);
    const mfb_cases = .{
        .{ 2, false, .float32, "inkling2 markov_fold_batch bf16 (2 lanes)", &[_]Shape{ .{ .rows = 256, .n = 4096, .k = 4000 }, .{ .rows = 256, .n = 2048, .k = 2048 } } },
        .{ 4, false, .float32, "inkling2 markov_fold_batch bf16 (4 lanes)", &[_]Shape{ .{ .rows = 256, .n = 4096, .k = 4000 }, .{ .rows = 256, .n = 1024, .k = 1024 } } },
        .{ 9, false, .float32, "inkling2 markov_fold_batch bf16 (9 lanes)", &[_]Shape{.{ .rows = 256, .n = 1024, .k = 1000 }} },
        .{ 2, true, .bfloat16, "inkling2 markov_fold_batch q8 bf16-base (2 lanes)", &[_]Shape{ .{ .rows = 256, .n = 4096, .k = 4000 }, .{ .rows = 256, .n = 2048, .k = 2048 } } },
        .{ 4, true, .bfloat16, "inkling2 markov_fold_batch q8 bf16-base (4 lanes)", &[_]Shape{ .{ .rows = 256, .n = 4096, .k = 4000 }, .{ .rows = 256, .n = 1024, .k = 1024 } } },
        .{ 6, true, .bfloat16, "inkling2 markov_fold_batch q8 bf16-base (6 lanes)", &[_]Shape{.{ .rows = 256, .n = 1024, .k = 1000 }} },
    };
    inline for (mfb_cases) |mc| {
        const cnt = foldBatchCount(mc[0], mc[1]);
        try set.add(MarkovFoldBatch(mc[0], mc[1], mc[2]), .init(set.a), .{
            .name = mc[3],
            .accum = .f32,
            .depth = host.depthOne,
            .out = .f32,
            .outs = &.{ .{ .elem = .f32, .count = cnt }, .{ .elem = .u32, .count = cnt }, .{ .elem = .f32, .count = cnt } },
            .nan = .{ .stated = "MLX's argmax order: a NaN logit is a group's pick, its max and sum NaN" },
            .served = mc[4],
            .sums = markov_sums,
        }, null);
    }
    try set.add(MarkovPickBatch(4), .init(set.a), .{
        .name = "inkling2 markov_pick_batch bf16 (4 lanes)",
        .accum = .f32,
        .depth = host.depthOne,
        .ops = 2,
        .mids = 4,
        .out = .bf16,
        .outs = &.{ .{ .elem = .u32, .count = batchLanes(4) }, .{ .elem = .f32, .count = batchLanes(4) }, .{ .elem = .bf16, .count = batchState(4) } },
        .served = &.{ .{ .rows = 256, .n = 98, .k = 1 }, .{ .rows = 256, .n = 8, .k = 1 } },
        .sums = markov_sums,
    }, null);
    try set.add(MarkovPickSample(4), .init(set.a), .{
        .name = "inkling2 markov_pick_sample bf16 (4 lanes)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .outs = &.{ .{ .elem = .u32, .count = batchLanes(4) }, .{ .elem = .u32, .count = batchCand(4) }, .{ .elem = .f32, .count = batchCand(4) }, .{ .elem = .i8, .count = batchLanes(4) }, .{ .elem = .bf16, .count = batchState(4) } },
        .nan = .{ .stated = "MLX's argmax order: a NaN logit leads top-K and turns sampled softmax probabilities NaN" },
        .served = &.{ .{ .rows = 256, .n = 128, .k = 1 }, .{ .rows = 256, .n = 16, .k = 1 } },
    }, null);
    try set.add(Gate, .init(set.a, .bfloat16), .{
        .name = "inkling2 gate (one row, bf16 projections)",
        .accum = .f32,
        .depth = rankDepth,
        // Each arm's tanh and product, the one's complement, their add.
        .ops = 6,
        .out = .f32,
        // The attention inputs' three gates and the MLP's one, of a looped visit.
        .served = &.{ .{ .rows = 3, .n = 1, .k = 2304 }, .{ .rows = 1, .n = 1, .k = 2304 } },
        .sums = .{ .f16 = 16, .exact = false, .why = "a half sum drops only the few small terms it meets beside the one" },
    }, null);
    try set.add(Router, .init(set.a), .{
        .name = "inkling2 router (few rows, f32)",
        .accum = .f32,
        .depth = routerDepth,
        // Each product.
        .ops = 1,
        .out = .f32,
        // A draft verify's rows, two rows and `small_rows`, over the model's experts.
        .served = &.{ .{ .rows = 8, .n = EXPERTS, .k = 2304 }, .{ .rows = 2, .n = EXPERTS, .k = 2304 }, .{ .rows = kernels.small_rows, .n = EXPERTS, .k = 2304 } },
    }, null);
    inline for (dtypes) |dt| {
        try set.add(Norm(dt, false, false, 3), .init(set.a), .{
            .name = name("inkling2 norm (three streams)", dt),
            .accum = .f32,
            .depth = rowLength,
            // f32 roundings after the sum: the mean, + eps, rsqrt (2), the products with the row and the weight.
            .ops = 6,
            .out = elemOf(dt),
            // A later pass's attention inputs: one row, a draft verify, a prompt chunk.
            .served = &.{ .{ .rows = 1, .n = 3, .k = 2304 }, .{ .rows = 8, .n = 3, .k = 2304 }, .{ .rows = 512, .n = 3, .k = 2304 } },
            .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
        }, null);
        try set.add(Norm(dt, true, false, 1), .init(set.a), .{
            .name = name("inkling2 norm (MLP input + router)", dt),
            .accum = .f32,
            .depth = rowLength,
            .ops = 6,
            .out = elemOf(dt),
            .outs = &.{ .{ .elem = comptime elemOf(dt), .count = normsOf }, .{ .elem = .f32, .count = scoresOf } },
            // A later pass's MLP input with its router: one row, a draft verify, a prompt chunk.
            .served = &.{ .{ .rows = 1, .n = 1, .k = 2304 }, .{ .rows = 8, .n = 1, .k = 2304 }, .{ .rows = 64, .n = 1, .k = 2304 } },
            .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
        }, null);
        try set.add(Norm(dt, false, true, 3), .init(set.a), .{
            .name = name("inkling2 norm gated (three streams)", dt),
            .accum = .f32,
            .depth = rowLength,
            .ops = 14,
            .out = elemOf(dt),
            .served = &.{ .{ .rows = 32, .n = 3, .k = 2304 }, .{ .rows = 64, .n = 3, .k = 2304 } },
            .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
        }, null);
        try set.add(Norm(dt, false, true, 1), .init(set.a), .{
            .name = name("inkling2 norm gated (MLP input)", dt),
            .accum = .f32,
            .depth = rowLength,
            .ops = 14,
            .out = elemOf(dt),
            .served = &.{ .{ .rows = 64, .n = 1, .k = 2304 }, .{ .rows = 512, .n = 1, .k = 2304 } },
            .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
        }, null);
    }
    try set.add(NormEx(.bfloat16, false, true, 3, false, true), .init(set.a), .{
        .name = "inkling2 norm gated bf16 (three streams, compact A)",
        .accum = .f32,
        .depth = rowLength,
        .ops = 14,
        .out = .bf16,
        .served = &.{ .{ .rows = 32, .n = 3, .k = 2304 }, .{ .rows = 64, .n = 3, .k = 2304 } },
        .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
    }, null);
    inline for (.{
        .{ mlx.mlx_dtype.bfloat16, true, "bf16 (compact A)" },
        .{ mlx.mlx_dtype.bfloat16, false, "bf16 (full A)" },
        .{ mlx.mlx_dtype.float16, true, "f16 (compact A)" },
        .{ mlx.mlx_dtype.float32, false, "f32 (full A)" },
    }) |c| {
        try set.add(NormEx(c[0], false, true, 3, true, c[1]), .init(set.a), .{
            .name = "inkling2 norm vec4 " ++ c[2],
            .accum = .f32,
            .depth = rowLength,
            .ops = 14,
            .out = elemOf(c[0]),
            .served = &.{ .{ .rows = 65, .n = 3, .k = 2304 }, .{ .rows = 512, .n = 3, .k = 2304 }, .{ .rows = 128, .n = 3, .k = 256 } },
            .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a pairwise bf16 sum stays near the output's rounding" },
        }, null);
    }
    // Every affine width a pack's attention may carry at g64, 4-bit at g32 and g128, and the release's dense bf16.
    inline for (.{ 2, 3, 4, 5, 6, 8 }) |bits| try set.add(OProj, .init(set.a, bits, 64), oprojSpec(std.fmt.comptimePrint("inkling2 oproj bf16 ({d}-bit g64)", .{bits}), 64, .{}), null);
    try set.add(OProj, .init(set.a, 4, 32), oprojSpec("inkling2 oproj bf16 (4-bit g32)", 32, .{ .f16 = 40, .why = "stress codes under 16 in groups of 32: an fp16 sum misses by ~45x, short of 100x but far past fp32's exact sums" }), null);
    try set.add(OProj, .init(set.a, 4, 128), oprojSpec("inkling2 oproj bf16 (4-bit g128)", 128, .{}), null);
    try set.add(OProj, .init(set.a, 0, 16), oprojSpec("inkling2 oproj bf16 (dense)", 16, .{}), null);
    // NAX verify reads: dense (BITS=0, up to 4 lanes) and affine 4/8-bit across g32/g64/g128 (up to 2 lanes), sliding and global.
    const dense_served = [_]Shape{ .{ .rows = 8, .n = 1, .k = 40 }, .{ .rows = 4, .n = 4, .k = 32 } };
    const qkv_served = [_]Shape{ .{ .rows = 8, .n = 1, .k = 40 }, .{ .rows = 4, .n = 2, .k = 32 } };
    inline for (.{
        .{ 0, 1, 1024, "dense, sliding 1024" },
        .{ 0, 1, 0, "dense, global" },
        .{ 4, 64, 1024, "4-bit g64, sliding 1024" },
        .{ 4, 64, 0, "4-bit g64, global" },
        .{ 8, 64, 1024, "8-bit g64, sliding 1024" },
        .{ 8, 64, 0, "8-bit g64, global" },
        .{ 4, 32, 0, "4-bit g32, global" },
        .{ 4, 128, 0, "4-bit g128, global" },
        .{ 8, 32, 0, "8-bit g32, global" },
        .{ 8, 128, 0, "8-bit g128, global" },
    }) |c| {
        try set.add(RelSplitNax, .init(set.a, c[0], c[1], c[2]), .{
            .name = "inkling2 relsplit_nax bf16 (" ++ c[3] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = .bf16,
            .nan = .{ .stated = "a planted NaN or infinity reaches every row whose key tiles hold it, a masked key's value at weight 0 included" },
            .nax = true,
            .tiles = .{ .{}, .{}, .{ .size = NAX_BK, .min = 8 } },
            .served = if (c[0] == 0) &dense_served else &qkv_served,
        }, null);
    }
    // The same reads off NAX (`relsplit_lanes.metal`).
    inline for (.{
        .{ 0, 1, 1024, "dense, sliding 1024" },
        .{ 0, 1, 0, "dense, global" },
        .{ 4, 64, 1024, "4-bit g64, sliding 1024" },
        .{ 4, 64, 0, "4-bit g64, global" },
        .{ 8, 64, 1024, "8-bit g64, sliding 1024" },
        .{ 8, 64, 0, "8-bit g64, global" },
        .{ 4, 32, 0, "4-bit g32, global" },
        .{ 4, 128, 0, "4-bit g128, global" },
        .{ 8, 32, 0, "8-bit g32, global" },
        .{ 8, 128, 0, "8-bit g128, global" },
    }) |c| {
        try set.add(RelSplitNax, .initLanes(set.a, c[0], c[1], c[2]), .{
            .name = "inkling2 relsplit_lanes bf16 (" ++ c[3] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = .bf16,
            .nan = .{ .stated = "a planted NaN or infinity reaches every row whose key tiles hold it, a masked key's value at weight 0 included" },
            .tiles = .{ .{}, .{}, .{ .size = 16, .min = 8 } },
            .served = if (c[0] == 0) &dense_served else &qkv_served,
        }, null);
    }
    // NAX batched slot reads (`relslots_nax.metal`): dense multi-split, dense direct, and affine-quantized 4/8-bit g32/64/128.
    const nax_dense_served = [_]Shape{ .{ .rows = 8, .n = 300, .k = 1024 }, .{ .rows = 2, .n = 300, .k = 0 } };
    try set.add(RelSlots, .initNax(set.a, 0, 1, false), .{
        .name = "inkling2 relslots_nax bf16 (dense)",
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .nax = true,
        .served = &nax_dense_served,
        .sums = split_sums,
    }, null);
    const direct_dense_served = [_]Shape{ .{ .rows = 8, .n = 300, .k = 200 }, .{ .rows = 2, .n = 120, .k = 0 } };
    try set.add(RelSlots, .initNax(set.a, 0, 1, true), .{
        .name = "inkling2 relslots_nax bf16 (dense, direct)",
        .accum = .f32,
        .depth = host.depthOne,
        .ops = 1,
        .mids = 1,
        .out = .bf16,
        .nax = true,
        .served = &direct_dense_served,
        .sums = split_sums,
    }, null);
    const qslot_multi_served = [_]Shape{ .{ .rows = 1031, .n = 2, .k = 1024 }, .{ .rows = 1500, .n = 2, .k = 0 } };
    const qslot_direct_served = [_]Shape{ .{ .rows = 120, .n = 2, .k = 0 }, .{ .rows = 64, .n = 1, .k = 1024 } };
    inline for (.{
        .{ 4, 32, "4-bit g32" },
        .{ 4, 64, "4-bit g64" },
        .{ 4, 128, "4-bit g128" },
        .{ 8, 32, "8-bit g32" },
        .{ 8, 64, "8-bit g64" },
        .{ 8, 128, "8-bit g128" },
    }) |c| {
        try set.add(RelSlots, .initNax(set.a, c[0], c[1], false), .{
            .name = "inkling2 relslots_nax bf16 (" ++ c[2] ++ ")",
            .accum = .f32,
            .depth = host.depthOne,
            .out = .f32,
            .nax = true,
            .served = &qslot_multi_served,
            .sums = split_sums,
        }, null);
        try set.add(RelSlots, .initNax(set.a, c[0], c[1], true), .{
            .name = "inkling2 relslots_nax bf16 (" ++ c[2] ++ ", direct)",
            .accum = .f32,
            .depth = host.depthOne,
            .ops = 1,
            .mids = 1,
            .out = .bf16,
            .nax = true,
            .served = &qslot_direct_served,
            .sums = split_sums,
        }, null);
    }
    // NAX prefill sort+invert (`sort_inv.metal`) and fused gate_up (`moe_nax_up.metal`) across every quant width it serves.
    try set.add(SortInv, .init(set.a), .{
        .name = "inkling2 sort_inv",
        .accum = .none,
        .depth = none,
        .out = .u32,
        .nan = .{ .stated = "integer permutation in, integer indices out: no non-finite value exists; extremes (all picks on expert 0 or E-1) stay exact" },
        .tiles = .{ .{ .size = 256 / PICKS, .min = 1 }, .{}, .{} },
        .served = &.{ .{ .rows = 8, .n = PICKS, .k = EXPERTS }, .{ .rows = 65, .n = PICKS, .k = EXPERTS }, .{ .rows = 2048, .n = PICKS, .k = EXPERTS } },
    }, null);
    const moe_nax_served: []const Shape = &.{ .{ .rows = 16, .n = 64, .k = 128 }, .{ .rows = 64, .n = 64, .k = 256 } };
    const moe_nax_seg: []const Shape = &.{ .{ .rows = 16, .n = 64, .k = 128 }, .{ .rows = 16, .n = 64, .k = 160 }, .{ .rows = 64, .n = 64, .k = 256 } };
    inline for (.{
        .{ MoeFmt.nvfp4, 4, 16, false, "NVFP4", moe_nax_seg },
        .{ MoeFmt.nvfp4, 4, 16, true, "NVFP4, scaled", moe_nax_served },
        .{ MoeFmt.mxfp4, 4, 32, false, "MXFP4", moe_nax_seg },
        .{ MoeFmt.affine, 2, 64, false, "2-bit g64", moe_nax_served },
        .{ MoeFmt.affine, 3, 64, false, "3-bit g64", moe_nax_served },
        .{ MoeFmt.affine, 4, 32, false, "4-bit g32", moe_nax_seg },
        .{ MoeFmt.affine, 4, 64, false, "4-bit g64", moe_nax_served },
        .{ MoeFmt.affine, 4, 64, true, "4-bit g64, scaled", moe_nax_served },
        .{ MoeFmt.affine, 4, 128, false, "4-bit g128", moe_nax_served },
        .{ MoeFmt.affine, 8, 32, false, "8-bit g32", moe_nax_seg },
        .{ MoeFmt.affine, 8, 64, false, "8-bit g64", moe_nax_served },
    }) |c| {
        try set.add(MoeNaxUp, .init(set.a, c[0], c[1], c[2], c[3]), .{
            .name = "inkling2 moe_nax_up bf16 (" ++ c[4] ++ ")",
            .accum = .f32,
            .depth = moeNaxDepth,
            .ops = 16,
            .out = .bf16,
            .nax = true,
            .served = c[5],
            .sums = .{ .f16 = 100, .bf16 = 100, .exact = false },
        }, null);
    }
    try vision_contract.register(set);
    try prefill_contract.register(set);
}

// ── tests ──

test "kernel contract inkling2: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    inline for (.{ Act, Sum, Sum, TopK, Gate }, 0..) |T, i| {
        const k = set.kernels.items[i];
        const p: *T = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
    var at: usize = 5;
    inline for (dtypes) |dt| inline for (.{ Gated(dt), State(dt), Mask(dt) }) |T| {
        const k = set.kernels.items[at];
        at += 1;
        const p: *T = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    };
    inline for (.{ RelSplit, RelSplit, RelSplit, RelSplit, DflashAttn, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelNax, RelComb, RelSlots, MarkovRnn, MarkovFold, MarkovPick, MarkovFoldBatch(2, false, .float32), MarkovFoldBatch(4, false, .float32), MarkovFoldBatch(9, false, .float32), MarkovFoldBatch(2, true, .bfloat16), MarkovFoldBatch(4, true, .bfloat16), MarkovFoldBatch(6, true, .bfloat16), MarkovPickBatch(4), MarkovPickSample(4), Gate, Router, Norm(.bfloat16, false, false, 3), Norm(.bfloat16, true, false, 1), Norm(.bfloat16, false, true, 3), Norm(.bfloat16, false, true, 1), Norm(.float32, false, false, 3), Norm(.float32, true, false, 1), Norm(.float32, false, true, 3), Norm(.float32, false, true, 1), NormEx(.bfloat16, false, true, 3, false, true), NormEx(.bfloat16, false, true, 3, true, true), NormEx(.bfloat16, false, true, 3, true, false), NormEx(.float16, false, true, 3, true, true), NormEx(.float32, false, true, 3, true, false) }) |T| {
        const k = set.kernels.items[at];
        at += 1;
        // Off NAX the tensor-unit and NAX kernels are not dispatched.
        const served = !k.spec.nax or @import("../../mlx/device.zig").naxAvailable();
        const p: *T = @ptrCast(@alignCast(k.ctx));
        if (served) for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        };
    }
    var end = at;
    while (end < set.kernels.items.len and std.mem.startsWith(u8, set.kernels.items[end].spec.name, "inkling2 oproj")) end += 1;
    for (set.kernels.items[at..end]) |k| {
        const p: *OProj = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
    var qend = end;
    while (qend < set.kernels.items.len and std.mem.startsWith(u8, set.kernels.items[qend].spec.name, "inkling2 relsplit_nax")) qend += 1;
    var lend = qend;
    while (lend < set.kernels.items.len and std.mem.startsWith(u8, set.kernels.items[lend].spec.name, "inkling2 relsplit_lanes")) lend += 1;
    // Each family's wrapper dispatches only on its own GPU: the tensor-unit reads on NAX, the lanes reads off it.
    const read_here = if (@import("../../mlx/device.zig").naxAvailable()) set.kernels.items[end..qend] else set.kernels.items[qend..lend];
    for (read_here) |k| {
        const p: *RelSplitNax = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
    var rend = lend;
    while (rend < set.kernels.items.len and std.mem.startsWith(u8, set.kernels.items[rend].spec.name, "inkling2 relslots_nax")) rend += 1;
    for (set.kernels.items[lend..rend]) |k| {
        if (k.spec.nax and !@import("../../mlx/device.zig").naxAvailable()) continue;
        const p: *RelSlots = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
    // `sort_inv` and `moe_nax_up` (NAX only).
    const sort_k = set.kernels.items[rend];
    {
        const p: *SortInv = @ptrCast(@alignCast(sort_k.ctx));
        for (sort_k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
    var mend = rend + 1;
    while (mend < set.kernels.items.len and std.mem.startsWith(u8, set.kernels.items[mend].spec.name, "inkling2 moe_nax_up")) mend += 1;
    if (@import("../../mlx/device.zig").naxAvailable()) for (set.kernels.items[rend + 1 .. mend]) |k| {
        const p: *MoeNaxUp = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |shape| {
            try std.testing.expect(try p.prepare(shape, .random, 7));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    };
    var vend = mend;
    while (vend < set.kernels.items.len and !std.mem.startsWith(u8, set.kernels.items[vend].spec.name, "inkling2 pre ")) vend += 1;
    try vision_contract.checkWrappers(a, set.kernels.items[mend..vend]);
    try prefill_contract.checkWrappers(a, set.kernels.items[vend..]);
}

// Bar: gates 1-4 on this area alone (the registry's sharded test runs them with every other area).
test "kernel contract inkling2: gates 1-4 pass" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
    // Off NAX the tensor-unit reads skip.
    try std.testing.expectEqual(set.kernels.items.len, t.passed + t.skipped);
}
