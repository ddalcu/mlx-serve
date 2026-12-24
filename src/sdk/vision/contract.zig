//! The vision area's kernel contract: BiRefNet's deformable convolution columns. Listed in
//! `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../testing/kernel_contract/root.zig");
const deform = @import("deform.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

const deform_f16: metal.Launch = .{ .name = "msv_deform_cols", .inputs = &.{ "X", "OFF", "MSK" }, .outputs = &.{"O"}, .source = deform.DEFORM_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// x [H*H, C], offsets [H*H, 2K], modulators [H*H, K] -> columns [H*H, K*C]: `rows` is the plane's side H, `n` the
/// kernel size k (K = k*k taps), `k` the channels C.
const DeformCols = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    shape: Shape = undefined,
    arena: std.heap.ArenaAllocator,
    x: []f64 = &.{},
    off: []f64 = &.{},
    msk: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch, dt: mlx.mlx_dtype) DeformCols {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *DeformCols) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DeformCols, shape: Shape) ?metal.Geometry {
        const side: c_int = @intCast(shape.rows);
        const ks: c_int = @intCast(shape.n);
        const c: c_int = @intCast(shape.k);
        if (side == 0 or ks == 0 or @rem(ks, 2) != 1 or c == 0 or @rem(c, 4) != 0) return null;
        const cx = @min(@divExact(c, 4), 32);
        var g = metal.Geometry{ .grid = .{ @divExact(c, 4), ks * ks, side * side }, .tg = .{ cx, 1, @divTrunc(256, cx) } };
        g.out(&.{ side * side, ks * ks * c }, self.dt);
        g.dtype("T", self.dt);
        g.int("KS", ks);
        g.int("H", side);
        g.int("W", side);
        return g;
    }

    pub fn prepare(self: *DeformCols, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hw = shape.rows * shape.rows;
        const taps = shape.n * shape.n;
        self.x = try host.uniform(a, rng, hw * shape.k, -3, 3, self.dt);
        // Offsets up to a third of the plane: taps land inside, on the border and outside.
        const reach: f64 = @floatFromInt(@max(shape.rows / 3, 2));
        self.off = try host.uniform(a, rng, hw * 2 * taps, -reach, reach, .float32);
        self.msk = try host.uniform(a, rng, hw * taps, 0, 2, self.dt);
        switch (fill) {
            .random => {},
            .nonfinite => host.plant(self.x, hw, shape.k),
            .stress => {
                // Gate 4: integer samples and half-pixel offsets, so every corner weight is a power of two.
                for (self.x) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 17))) - 8);
                for (self.off) |*v| v.* = 0.5 * @as(f64, @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2));
                @memset(self.msk, 1);
            },
        }
        self.rig.reset();
        self.args = .{
            try self.rig.input(self.dt, &.{ @intCast(hw), @intCast(shape.k) }, self.x),
            try self.rig.input(.float32, &.{ @intCast(hw), @intCast(2 * taps) }, self.off),
            try self.rig.input(self.dt, &.{ @intCast(hw), @intCast(taps) }, self.msk),
        };
        return true;
    }

    pub fn run(self: *DeformCols) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DeformCols) usize {
        return self.shape.rows * self.shape.rows * self.shape.n * self.shape.n * self.shape.k;
    }

    /// Each column: the valid corners' weighted samples summed (in `acc`, null: float64) times the modulator. `mag` is
    /// the corners' magnitude times the modulator: the positions' rounding moves the weights by the plane's ulps.
    fn outputsIn(self: *const DeformCols, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        const side = self.shape.rows;
        const ks = self.shape.n;
        const taps = ks * ks;
        const c = self.shape.k;
        const pad: f64 = @floatFromInt(ks / 2);
        for (0..side * side) |pos| for (0..taps) |p| {
            const y: f64 = @floatFromInt(pos / side);
            const x: f64 = @floatFromInt(pos % side);
            const py = y + @as(f64, @floatFromInt(p / ks)) - pad + self.off[pos * 2 * taps + 2 * p];
            const px = x + @as(f64, @floatFromInt(p % ks)) - pad + self.off[pos * 2 * taps + 2 * p + 1];
            const fy = @floor(py);
            const fx = @floor(px);
            const m = self.msk[pos * taps + p];
            for (0..c) |ch| {
                var terms: [4]f64 = @splat(0);
                var abs: f64 = 0;
                for (0..2) |dy| for (0..2) |dx| {
                    const yy = fy + @as(f64, @floatFromInt(dy));
                    const xx = fx + @as(f64, @floatFromInt(dx));
                    if (yy < 0 or yy >= @as(f64, @floatFromInt(side)) or xx < 0 or xx >= @as(f64, @floatFromInt(side))) continue;
                    const wy = if (dy == 0) 1 - (py - fy) else py - fy;
                    const wx = if (dx == 0) 1 - (px - fx) else px - fx;
                    const v = self.x[(@as(usize, @intFromFloat(yy)) * side + @as(usize, @intFromFloat(xx))) * c + ch];
                    terms[dy * 2 + dx] = wy * wx * v;
                    abs += @abs(v);
                };
                const s = if (acc) |ac| spec.sumIn(ac, order, &terms) else terms[0] + terms[1] + terms[2] + terms[3];
                const at = pos * taps * c + p * c + ch;
                want[at] = s * m;
                if (mag) |mg| mg[at] = abs * m;
            }
        };
    }

    pub fn reference(self: *const DeformCols, want: []f64, mag: []f64) !void {
        self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DeformCols, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.outputsIn(out, null, acc, order);
    }
};

/// The deformable columns' rounding depth: four corners, and positions as large as the plane.
fn planeDepth(shape: Shape) usize {
    return 2 * shape.rows + 4;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    try set.add(DeformCols, .init(a, &deform_f16, .float16), .{
        .name = "vision deform_cols f16 (deform_conv2d columns: bilinear taps times their modulator)",
        .accum = .f32,
        .depth = planeDepth,
        // The modulator's product.
        .ops = 1,
        .out = .f16,
        .served = &.{ .{ .rows = 32, .n = 7, .k = 64 }, .{ .rows = 16, .n = 3, .k = 64 }, .{ .rows = 8, .n = 1, .k = 64 } },
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "four corners of samples within the output's own range: an fp16 sum stays near its rounding" },
    }, null);
}

// ── tests ──

test "kernel contract vision: the deformable columns pass gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 0), t.problems());

    var dc = DeformCols.init(a, &deform_f16, .float16);
    defer dc.deinit();
    try std.testing.expect(try dc.prepare(.{ .rows = 16, .n = 3, .k = 64 }, .random, 9));
    try dc.run();
    const dc_bytes = try a.dupe(u8, dc.rig.outputBytes());
    defer a.free(dc_bytes);
    const cols = (try deform.deformCols(dc.args[0], dc.args[1], dc.args[2], 3, 16, 16, dc.rig.stream())) orelse return error.Declined;
    defer _ = mlx.mlx_array_free(cols);
    try std.testing.expectEqualSlices(u8, try dc.rig.bytesOf(&.{cols}), dc_bytes);
}
