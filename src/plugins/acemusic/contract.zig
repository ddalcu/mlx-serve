//! ACE-Music's kernel contract: the decoder's tensor-matmul convolutions (wide, with each epilogue it ships, and
//! narrow). Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const k = @import("kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const wide_launch = metal.Launch{ .name = "msv_acemusic_tensor_conv", .inputs = &k.TENSOR_INPUTS, .outputs = &.{ "y", "z" }, .source = k.TENSOR_SOURCE, .header = k.TENSOR_HEADER, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 };
const narrow_launch = metal.Launch{ .name = "msv_acemusic_narrow_conv", .inputs = &k.NARROW_INPUTS, .outputs = &.{"y"}, .source = k.NARROW_SOURCE, .header = k.TENSOR_HEADER, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 };

/// Snake's slope bounds how far an input error moves its output: |1 + ib * a * sin(2 a v)|.
fn snakeSlope(v: f64, a: f64, ib: f64) f64 {
    return @abs(1 + ib * a * @sin(2 * a * v));
}

/// Snake: x + sin(a x)^2 / b. An infinite input stays infinite, the limit (Metal's sin of an infinity is finite).
fn snake(v: f64, a: f64, ib: f64) f64 {
    if (std.math.isInf(v)) return v;
    const w = @sin(v * a);
    return v + ib * w * w;
}

/// The wide convolution at x [1, h, rows, k] -> [1, h, rows, n]; `variant` fixes the layer and its epilogue.
const Wide = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &wide_launch,
    v: Variant,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    bias: []f64 = &.{},
    sc: []f64 = &.{},
    al: []f64 = &.{},
    ib: []f64 = &.{},
    nal: []f64 = &.{},
    nib: []f64 = &.{},
    args: [9]mlx.mlx_array = undefined,

    /// The image width; `shape.rows` is its height.
    const width: c_int = 16;
    const Variant = struct { kh: c_int, kw: c_int, groups: c_int, low_w: [2]c_int, shortcut: bool = false, snake: bool = false, snake_next: bool = false };

    fn init(a: std.mem.Allocator, v: Variant) Wide {
        return .{ .rig = metal.Rig.init(a), .v = v, .arena = .init(a) };
    }

    pub fn deinit(self: *Wide) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn conv(self: *const Wide, shape: Shape) k.Wide {
        return .{ .out = @intCast(shape.n), .groups = self.v.groups, .channels = @intCast(shape.k), .kh = self.v.kh, .kw = self.v.kw, .low_h = @divTrunc(self.v.kh - 1, 2), .low_w = self.v.low_w };
    }

    fn scChannels(self: *const Wide, shape: Shape) usize {
        return if (self.v.shortcut) shape.n / @as(usize, @intCast(self.v.groups)) else shape.n;
    }

    pub fn geometry(self: *const Wide, shape: Shape) ?metal.Geometry {
        const c = self.conv(shape);
        const w = width;
        const h: c_int = @intCast(shape.rows);
        if (shape.n == 0 or shape.k == 0 or @rem(c.out, c.groups) != 0) return null;
        // wideGeometry reads only the shortcut's last dimension; this stands for it.
        const sc_c: c_int = @intCast(self.scChannels(shape));
        if (self.v.shortcut and (sc_c & (sc_c - 1)) != 0) return null;
        const geo = k.wideGeometry(c, 1, h, w, .{}) orelse return null;
        var g = metal.Geometry{ .grid = geo[0], .tg = geo[1] };
        g.out(&.{ 1, h, w, c.out }, .float16);
        if (self.v.snake_next) g.out(&.{ 1, h, w, c.out }, .float16) else {
            g.out(&.{1}, .float16);
            g.unread = 1 << 1;
        }
        const log_w: c_int = @intCast(std.math.log2_int(u32, @intCast(w)));
        inline for (.{
            .{ "POSITIONS", h * w },    .{ "OUT", c.out },             .{ "GROUP_OUT", @divExact(c.out, c.groups) }, .{ "CHANNELS", c.channels },
            .{ "KERNEL_HEIGHT", c.kh }, .{ "KERNEL_WIDTH", c.kw },      .{ "LOW_HEIGHT", c.low_h },                  .{ "LOW_WIDTH_0", c.low_w[0] },
            .{ "LOW_WIDTH_1", c.low_w[1] }, .{ "WIDTH", w },           .{ "LOG_WIDTH", log_w },                     .{ "HEIGHT", h },
            .{ "SHORTCUT_CHANNELS", sc_c }, .{ "PHASES", @divExact(c.out, sc_c) },
        }) |kv| g.int(kv[0], kv[1]);
        g.flag("SHORTCUT", self.v.shortcut);
        g.flag("SNAKE", self.v.snake);
        g.flag("SNAKE_NEXT", self.v.snake_next);
        return g;
    }

    fn taps(self: *const Wide) usize {
        return @intCast(self.v.kh * self.v.kw);
    }

    pub fn prepare(self: *Wide, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hw = shape.rows * width;
        const depth = self.taps() * shape.k;
        const phases = shape.n / self.scChannels(shape);
        self.x = try a.alloc(f64, hw * shape.k);
        self.w = try a.alloc(f64, depth * shape.n);
        self.bias = try a.alloc(f64, shape.n);
        self.sc = try a.alloc(f64, hw * self.scChannels(shape));
        self.al = try a.alloc(f64, width);
        self.ib = try a.alloc(f64, width);
        self.nal = try a.alloc(f64, width * phases);
        self.nib = try a.alloc(f64, width * phases);
        const ws = 1 / @sqrt(@as(f64, @floatFromInt(depth)));
        for (self.x) |*e| e.* = spec.roundTo(.f16, rng.float(f64) * 2 - 1);
        for (self.w) |*e| e.* = spec.roundTo(.f16, (rng.float(f64) * 2 - 1) * ws);
        for ([_][]f64{ self.bias, self.sc }) |arr| for (arr) |*e| {
            e.* = spec.roundTo(.f16, (rng.float(f64) * 2 - 1) * 0.5);
        };
        for ([_][]f64{ self.al, self.nal }) |arr| for (arr) |*e| {
            e.* = spec.roundTo(.f16, 0.5 + rng.float(f64));
        };
        for ([_][]f64{ self.ib, self.nib }) |arr| for (arr) |*e| {
            e.* = spec.roundTo(.f16, rng.float(f64) * 0.5);
        };
        switch (fill) {
            .random => {},
            .nonfinite => {
                // A NaN, a +Inf and a -Inf in separate windows, and one position whose window holds both infinities.
                self.x[1 * shape.k] = std.math.nan(f64);
                self.x[(hw / 2) * shape.k + 1] = std.math.inf(f64);
                self.x[(hw - 1) * shape.k + 2] = -std.math.inf(f64);
                self.x[(hw - 2) * shape.k + 2] = std.math.inf(f64);
            },
            .stress => {
                // Small integers: every sum exact in fp32.
                for (self.x) |*e| e.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 3))) - 1);
                for (self.w) |*e| e.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 3))) - 1);
                for ([_][]f64{ self.bias, self.sc }) |arr| for (arr) |*e| {
                    e.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
                };
            },
        }
        const rig = &self.rig;
        rig.reset();
        const zeros = try rig.input(.float16, &.{@intCast(shape.k + 32)}, try zeroed(a, shape.k + 32));
        const hc: c_int = @intCast(shape.rows);
        const rows: c_int = width;
        self.args = .{
            try rig.input(.float16, &.{ 1, hc, rows, @intCast(shape.k) }, self.x),
            try rig.input(.float16, &.{ @intCast(depth), @intCast(shape.n) }, self.w),
            try rig.input(.float16, &.{@intCast(shape.n)}, self.bias),
            zeros,
            if (self.v.shortcut) try rig.input(.float16, &.{ 1, hc, rows, @intCast(self.scChannels(shape)) }, self.sc) else zeros,
            if (self.v.snake) try rig.input(.float16, &.{rows}, self.al) else zeros,
            if (self.v.snake) try rig.input(.float16, &.{rows}, self.ib) else zeros,
            if (self.v.snake_next) try rig.input(.float16, &.{@intCast(width * phases)}, self.nal) else zeros,
            if (self.v.snake_next) try rig.input(.float16, &.{@intCast(width * phases)}, self.nib) else zeros,
        };
        return true;
    }

    pub fn run(self: *Wide) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Wide) usize {
        const n = self.shape.rows * width * self.shape.n;
        return if (self.v.snake_next) 2 * n else n;
    }

    /// The definition in float64 (y, then z): the sum over taps and channels, the bias, the shortcut, then the
    /// Snake on the value rounded as stored.
    fn outputsIn(self: *const Wide, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.arena.child_allocator;
        const shape = self.shape;
        const c = self.conv(shape);
        const terms = try a.alloc(f64, self.taps() * shape.k);
        defer a.free(terms);
        const hh = shape.rows;
        const w: usize = width;
        const out = shape.n;
        const gout = out / @as(usize, @intCast(c.groups));
        const sc_c = self.scChannels(shape);
        const half = hh * w * out;
        for (0..hh) |y| for (0..w) |x| for (0..out) |o| {
            const low_w = c.low_w[o / gout];
            var nt: usize = 0;
            var abs_sum: f64 = 0;
            for (0..@intCast(c.kh)) |th| for (0..@intCast(c.kw)) |tw| {
                const yy = @as(isize, @intCast(y + th)) - c.low_h;
                const xx = @as(isize, @intCast(x + tw)) - low_w;
                const tap = th * @as(usize, @intCast(c.kw)) + tw;
                for (0..shape.k) |ch| {
                    const xv = if (yy < 0 or yy >= @as(isize, @intCast(hh)) or xx < 0 or xx >= @as(isize, @intCast(w))) 0 else self.x[((@as(usize, @intCast(yy)) * w + @as(usize, @intCast(xx))) * shape.k) + ch];
                    terms[nt] = xv * self.w[(tap * shape.k + ch) * out + o];
                    abs_sum += @abs(terms[nt]);
                    nt += 1;
                }
            };
            const pos = y * w + x;
            var v = (if (acc) |ac| spec.sumIn(ac, order, terms[0..nt]) else sumF64(terms[0..nt])) + self.bias[o];
            abs_sum += @abs(self.bias[o]);
            if (self.v.shortcut) {
                v += self.sc[pos * sc_c + (o % sc_c)];
                abs_sum += @abs(self.sc[pos * sc_c + (o % sc_c)]);
            }
            var slope: f64 = 1;
            var y_out = v;
            if (self.v.snake) {
                const stored = spec.roundTo(.f16, v);
                y_out = snake(stored, self.al[x], self.ib[x]);
                slope = snakeSlope(stored, self.al[x], self.ib[x]);
            }
            const at = pos * out + o;
            want[at] = y_out;
            if (mag) |m| m[at] = abs_sum * @max(1, slope);
            if (self.v.snake_next) {
                const stored = spec.roundTo(.f16, v);
                const bin = x * (out / sc_c) + o / sc_c;
                want[half + at] = snake(stored, self.nal[bin], self.nib[bin]);
                if (mag) |m| m[half + at] = abs_sum * @max(1, snakeSlope(stored, self.nal[bin], self.nib[bin]));
            }
        };
    }

    pub fn reference(self: *const Wide, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const Wide, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
};

/// The narrow convolution at x [1, h, rows, k] with a [n, 7, 7, k] kernel, padding 3.
const Narrow = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &narrow_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    bias: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    /// The image width; `shape.rows` is its height.
    const width: c_int = 32;
    const kk: usize = 7;
    const low: c_int = 3;

    fn init(a: std.mem.Allocator) Narrow {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *Narrow) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Narrow, shape: Shape) ?metal.Geometry {
        const w = width;
        const h: c_int = @intCast(shape.rows);
        const out: c_int = @intCast(shape.n);
        const geo = k.narrowGeometry(out, @intCast(shape.k), 1, h, w) orelse return null;
        var g = metal.Geometry{ .grid = geo[0], .tg = geo[1] };
        g.out(&.{ 1, h, w, out }, .float16);
        inline for (.{
            .{ "POSITIONS", h * w }, .{ "OUT", out }, .{ "CHANNELS", @as(c_int, @intCast(shape.k)) }, .{ "TAPS", @as(c_int, kk * kk) },
            .{ "KERNEL_HEIGHT", @as(c_int, kk) }, .{ "KERNEL_WIDTH", @as(c_int, kk) }, .{ "LOW_HEIGHT", low }, .{ "LOW_WIDTH", low },
            .{ "WIDTH", w }, .{ "LOG_WIDTH", @as(c_int, @intCast(std.math.log2_int(u32, @intCast(w)))) }, .{ "HEIGHT", h },
        }) |kv| g.int(kv[0], kv[1]);
        return g;
    }

    pub fn prepare(self: *Narrow, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hw = shape.rows * width;
        self.x = try a.alloc(f64, hw * shape.k);
        self.w = try a.alloc(f64, shape.n * kk * kk * shape.k);
        self.bias = try a.alloc(f64, shape.n);
        const ws = 1 / @sqrt(@as(f64, @floatFromInt(kk * kk * shape.k)));
        for (self.x) |*e| e.* = spec.roundTo(.f16, rng.float(f64) * 2 - 1);
        for (self.w) |*e| e.* = spec.roundTo(.f16, (rng.float(f64) * 2 - 1) * ws);
        for (self.bias) |*e| e.* = spec.roundTo(.f16, rng.float(f64) - 0.5);
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.x[1 * shape.k] = std.math.nan(f64);
                self.x[(hw / 2) * shape.k + 1] = std.math.inf(f64);
                self.x[(hw - 1) * shape.k + 2] = -std.math.inf(f64);
                self.x[(hw - 3) * shape.k + 2] = std.math.inf(f64);
            },
            .stress => {
                for (self.x) |*e| e.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 3))) - 1);
                for (self.w) |*e| e.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 3))) - 1);
            },
        }
        const rig = &self.rig;
        rig.reset();
        self.args = .{
            try rig.input(.float16, &.{ 1, @intCast(shape.rows), width, @intCast(shape.k) }, self.x),
            try rig.input(.float16, &.{ @intCast(shape.n), kk, kk, @intCast(shape.k) }, self.w),
            try rig.input(.float16, &.{@intCast(shape.n)}, self.bias),
            try rig.input(.float16, &.{@intCast(shape.k + 16)}, try zeroed(a, shape.k + 16)),
        };
        return true;
    }

    pub fn run(self: *Narrow) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Narrow) usize {
        return self.shape.rows * width * self.shape.n;
    }

    fn outputsIn(self: *const Narrow, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.arena.child_allocator;
        const shape = self.shape;
        const terms = try a.alloc(f64, kk * kk * shape.k);
        defer a.free(terms);
        const h = shape.rows;
        const w: usize = width;
        for (0..h) |y| for (0..w) |x| for (0..shape.n) |o| {
            var nt: usize = 0;
            var abs_sum: f64 = 0;
            for (0..kk) |th| for (0..kk) |tw| {
                const yy = @as(isize, @intCast(y + th)) - low;
                const xx = @as(isize, @intCast(x + tw)) - low;
                for (0..shape.k) |ch| {
                    const xv = if (yy < 0 or yy >= @as(isize, @intCast(h)) or xx < 0 or xx >= @as(isize, @intCast(w))) 0 else self.x[((@as(usize, @intCast(yy)) * w + @as(usize, @intCast(xx))) * shape.k) + ch];
                    terms[nt] = xv * self.w[((o * kk + th) * kk + tw) * shape.k + ch];
                    abs_sum += @abs(terms[nt]);
                    nt += 1;
                }
            };
            const at = (y * w + x) * shape.n + o;
            want[at] = (if (acc) |ac| spec.sumIn(ac, order, terms[0..nt]) else sumF64(terms[0..nt])) + self.bias[o];
            if (mag) |m| m[at] = abs_sum + @abs(self.bias[o]);
        };
    }

    pub fn reference(self: *const Narrow, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const Narrow, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
};

/// `n` zeros (the arena owns them).
fn zeroed(a: std.mem.Allocator, n: usize) ![]f64 {
    const z = try a.alloc(f64, n);
    @memset(z, 0);
    return z;
}

fn sumF64(xs: []const f64) f64 {
    var s: f64 = 0;
    for (xs) |v| s += v;
    return s;
}

fn depth1x1(shape: Shape) usize {
    return shape.k + 1;
}

fn depth3x3(shape: Shape) usize {
    return 9 * shape.k + 2;
}

fn depth3x2(shape: Shape) usize {
    return 6 * shape.k + 3;
}

fn depth7x7(shape: Shape) usize {
    return 49 * shape.k + 1;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const out_rounds: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the output is f16: a sum large enough to miss in an fp16 accumulator rounds at the store as well" };
    try set.add(Wide, .init(a, .{ .kh = 1, .kw = 1, .groups = 1, .low_w = .{ 0, 0 } }), .{
        .name = "acemusic tensor conv 1x1 f16",
        .accum = .f32,
        .depth = depth1x1,
        .out = .f16,
        .tiles = .{ .{}, .{ .size = 128, .step = 32, .min = 32 }, .{ .size = 64, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 16, .n = 128, .k = 64 }, .{ .rows = 32, .n = 256, .k = 128 } },
        .sums = out_rounds,
        .nax = true,
    }, null);
    try set.add(Wide, .init(a, .{ .kh = 3, .kw = 3, .groups = 1, .low_w = .{ 1, 1 }, .snake = true }), .{
        .name = "acemusic tensor conv 3x3 + snake f16",
        .accum = .f32,
        .depth = depth3x3,
        .ops = 4,
        .mids = 2,
        .out = .f16,
        .served = &.{ .{ .rows = 16, .n = 128, .k = 64 }, .{ .rows = 32, .n = 64, .k = 96 } },
        .sums = out_rounds,
        .nax = true,
    }, null);
    try set.add(Wide, .init(a, .{ .kh = 3, .kw = 2, .groups = 2, .low_w = .{ 1, 0 }, .shortcut = true, .snake_next = true }), .{
        .name = "acemusic tensor conv phases + shortcut + next snake f16",
        .accum = .f32,
        .depth = depth3x2,
        .ops = 4,
        .mids = 2,
        .out = .f16,
        .served = &.{ .{ .rows = 16, .n = 128, .k = 64 }, .{ .rows = 32, .n = 64, .k = 32 } },
        .sums = out_rounds,
        .nax = true,
    }, null);
    try set.add(Narrow, .init(a), .{
        .name = "acemusic narrow conv 7x7 f16",
        .accum = .f32,
        .depth = depth7x7,
        .out = .f16,
        .served = &.{ .{ .rows = 8, .n = 2, .k = 32 }, .{ .rows = 16, .n = 2, .k = 128 } },
        .sums = out_rounds,
        .nax = true,
    }, null);
}

// ── tests ──

const testing = std.testing;

test "kernel contract acemusic: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    {
        var t = Wide.init(a, .{ .kh = 3, .kw = 2, .groups = 2, .low_w = .{ 1, 0 }, .shortcut = true, .snake_next = true });
        defer t.deinit();
        const shape: Shape = .{ .rows = 16, .n = 128, .k = 64 };
        try testing.expect(try t.prepare(shape, .random, 3));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const r = (try k.wide(t.args[0], t.args[1], t.args[2], t.args[3], t.conv(shape), .{ .shortcut = t.args[4], .snake_next = .{ t.args[7], t.args[8] } }, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(r.y);
        defer _ = mlx.mlx_array_free(r.z.?);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ r.y, r.z.? }), ours);
    }
    {
        var t = Narrow.init(a);
        defer t.deinit();
        try testing.expect(try t.prepare(.{ .rows = 8, .n = 2, .k = 32 }, .random, 4));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const y = (try k.narrow(t.args[0], t.args[1], t.args[2], t.args[3], .{ 3, 3 }, t.rig.stream())).?;
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{y}), ours);
    }
}
