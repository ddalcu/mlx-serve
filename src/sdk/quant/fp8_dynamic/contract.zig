//! Contract for packed activation blocks, dense projections, clamped gate pairs and routed partials.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const spec = kc.spec;
const metal = kc.metal;
const fp = @import("../fp8_dynamic.zig");
const ref = @import("../fp8_dynamic_ref.zig");
const t = std.testing;
const Shape = spec.Shape;
const Array = mlx.mlx_array;
const q_launch = metal.Launch{ .name = "fp8_dynamic_quant", .inputs = &.{"x"}, .outputs = &.{"y"}, .source = fp.quant_source, .header = fp.header, .tg_bytes = 0, .m1 = 128, .m2 = 128 };
const p_launch = metal.Launch{ .name = "fp8_dynamic_gemv", .inputs = fp.gemv_inputs, .outputs = &.{"y"}, .source = fp.gemv_source, .header = fp.header, .tg_bytes = 0, .m1 = 128, .m2 = 128 };

fn pack(x: []const u16, words: []u32) !void {
    for (0..x.len / 128) |b| {
        const block = words[b * 33 ..][0..33];
        var scale: [1]f32 = undefined;
        ref.quantize(x[128 * b ..][0..128], std.mem.sliceAsBytes(block[0..32]), &scale) catch |err| switch (err) {
            error.NonFiniteActivation => {
                @memset(block[0..32], 0);
                scale[0] = std.math.nan(f32);
            },
            else => return err,
        };
        block[32] = @bitCast(scale[0]);
    }
}

fn plant(x: []u16, k: usize) void {
    x[0] = 0x7fc0;
    x[k] = 0x7f80;
    x[2 * k] = 0xff80;
    x[3 * k] = 0x7f80;
    x[3 * k + 1] = 0xff80;
}

const Quant = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &q_launch,
    x: Array = .{},
    words: []u32 = &.{},
    shape: Shape = undefined,

    pub fn deinit(c: *Quant) void {
        c.rig.a.free(c.words);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Quant, z: Shape) ?metal.Geometry {
        if (z.k % 128 != 0 or z.rows > 128) return null;
        const blocks: c_int = @intCast(z.k / 128);
        const rows: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ 32, rows * blocks, 1 }, .tg = .{ 32, 1, 1 }, .poison = 12345 };
        g.out(&.{ rows, blocks, 33 }, .uint32);
        return g;
    }
    pub fn prepare(c: *Quant, z: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.shape = z;
        const a = c.rig.a;
        const x = try a.alloc(u16, z.rows * z.k);
        defer a.free(x);
        var r = std.Random.DefaultPrng.init(seed);
        for (x) |*v| v.* = spec.toBf16(r.random().floatNorm(f32));
        if (fill == .nonfinite) plant(x, z.k);
        c.rig.a.free(c.words);
        c.words = &.{};
        c.words = try a.alloc(u32, x.len / 128 * 33);
        try pack(x, c.words);
        c.x = try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows), @intCast(z.k) }, std.mem.sliceAsBytes(x));
        return true;
    }
    pub fn run(c: *Quant) !void {
        try c.rig.launch(c.launch, c.geometry(c.shape).?, &.{c.x});
    }
    pub fn count(c: *const Quant) usize {
        return c.words.len;
    }
    pub fn reference(c: *const Quant, want: []f64, mag: []f64) !void {
        for (want, c.words) |*v, w| v.* = @floatFromInt(w);
        @memset(mag, 0);
    }
    pub fn check(c: *Quant, _: spec.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.words))) null else "activation bytes or F32 scale differ";
    }
    fn wrapper(c: *Quant) !Array {
        return fp.quantize(c.x, c.rig.stream());
    }
};

const Arm = enum { dense, partial, shared, gate, down };
const Fault = enum { none, axes, early, route };
const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &p_launch,
    arena: std.heap.ArenaAllocator,
    arm: Arm,
    fault: Fault,
    shape: Shape = undefined,
    args: [7]Array = undefined,
    q: []u32 = undefined,
    codes: []u8 = undefined,
    scales: []f32 = undefined,
    ids: []u32 = undefined,

    pub fn deinit(c: *Case) void {
        c.arena.deinit();
        c.rig.deinit();
    }
    fn top(c: *const Case) usize {
        return if (c.arm == .gate or c.arm == .down) 8 else 1;
    }
    fn routes(c: *const Case) c_int {
        return if (c.top() == 8) 8 else 0;
    }
    fn limit(c: *const Case) c_int {
        return if (c.arm == .gate or c.arm == .shared) 10 else 0;
    }
    fn dtype(c: *const Case) mlx.mlx_dtype {
        return if (c.arm == .partial or c.arm == .down) .float32 else .bfloat16;
    }
    pub fn geometry(c: *const Case, z: Shape) ?metal.Geometry {
        if (z.k % 128 != 0 or z.n % 128 != 0 or z.rows > 16) return null;
        const tile = fp.tile(@intCast(z.rows), c.routes(), c.limit());
        const jobs: c_int = @intCast(z.rows * c.top());
        const n: c_int = @intCast(z.n);
        var g = metal.Geometry{ .grid = .{ 32, n, @divTrunc(jobs + tile - 1, tile) }, .tg = .{ 32, 4, 1 } };
        g.out(&.{ jobs, n }, c.dtype());
        g.int("TILE", tile);
        g.int("ROUTES", c.routes());
        g.int("LIMIT", c.limit());
        g.dtype("T", c.dtype());
        return g;
    }
    pub fn prepare(c: *Case, z: Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        _ = c.arena.reset(.free_all);
        const a = c.arena.allocator();
        c.shape = z;
        const rows = if (c.arm == .down) z.rows * c.top() else z.rows;
        const blocks = z.k / 128;
        c.q = try a.alloc(u32, rows * blocks * 33);
        const x = try a.alloc(u16, rows * z.k);
        var r = std.Random.DefaultPrng.init(seed);
        // Exact dyadic dots isolate the nonlinear BF16 boundaries from changes in F32 reduction order.
        const dyadic = c.limit() != 0 and fill == .random;
        for (x, 0..) |*v, i| {
            const value: f32 = if (!dyadic) r.random().floatNorm(f32) else if (i % 128 == 0) 448 else @floatFromInt(r.random().int(i4));
            v.* = spec.toBf16(value);
        }
        if (fill == .nonfinite) plant(x, z.k);
        if (fill == .stress) {
            @memset(x, 0);
            for (0..rows) |i| {
                const b = x[i * z.k ..];
                b[0] = spec.toBf16(64);
                b[1] = spec.toBf16(1);
                b[2] = spec.toBf16(448);
                b[127] = spec.toBf16(-64);
            }
        }
        try pack(x, c.q);
        c.args[0] = try c.rig.inputRaw(.uint32, &.{ @intCast(rows), @intCast(blocks), 33 }, std.mem.sliceAsBytes(c.q));
        const experts = c.top();
        c.codes = try a.alloc(u8, experts * z.n * z.k);
        c.scales = try a.alloc(f32, experts * (z.n / 128) * blocks);
        for (c.codes, 0..) |*v, i| {
            if (dyadic) {
                v.* = if (i % 128 == 0) 0 else ref.encode(@floatFromInt(r.random().int(i4)));
                continue;
            }
            v.* = if (fill == .stress) switch (i % z.k) {
                0, 127 => ref.encode(64),
                1 => ref.encode(1),
                else => 0,
            } else r.random().uintLessThan(u8, 127) | (r.random().int(u8) & 128);
        }
        for (c.scales) |*v| {
            v.* = if (fill == .stress) 1 else if (dyadic)
                @as(f32, @floatFromInt(r.random().uintLessThan(u8, 8) + 1)) / 512
            else
                0.001 + r.random().float(f32) * 0.01;
        }
        const sw = try a.dupe(f32, c.scales);
        switch (c.fault) {
            .axes => std.mem.swap(f32, &sw[1], &sw[2]),
            .early => for (sw) |*v| {
                v.* = ref.bf(v.*);
            },
            else => {},
        }
        const dims = [_]c_int{ @intCast(experts), @intCast(z.n), @intCast(z.k) };
        const grid = [_]c_int{ dims[0], @intCast(z.n / 128), @intCast(blocks) };
        const start: usize = if (experts == 1) 1 else 0;
        c.args[1] = try c.rig.inputRaw(.uint8, dims[start..], c.codes);
        c.args[2] = try c.rig.inputRaw(.float32, grid[start..], std.mem.sliceAsBytes(sw));
        c.args[3] = c.args[1];
        c.args[4] = c.args[2];
        c.ids = try a.alloc(u32, z.rows * experts);
        const order = try a.alloc(u32, c.ids.len);
        for (c.ids, 0..) |*v, i| {
            v.* = @intCast((i + i / experts) % experts);
            order[v.* * z.rows + i / experts] = @intCast(i);
        }
        const ids = try a.dupe(u32, c.ids);
        if (c.fault == .route) std.mem.swap(u32, &ids[0], &ids[1]);
        const sh = [_]c_int{@intCast(ids.len)};
        c.args[5] = if (experts == 1) c.args[0] else try c.rig.inputRaw(.uint32, &sh, std.mem.sliceAsBytes(ids));
        c.args[6] = if (experts == 1) c.args[0] else try c.rig.inputRaw(.uint32, &sh, std.mem.sliceAsBytes(order));
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.shape).?, &c.args);
    }
    pub fn count(c: *const Case) usize {
        return c.shape.n * c.ids.len;
    }

    fn finish(c: *const Case, v: f64) f64 {
        if (c.limit() == 0 or !std.math.isFinite(v)) return v;
        const g = @min(spec.roundTo(.bf16, v), 10);
        return spec.roundTo(.bf16, g / (1 + @exp(-g))) * @max(-10, g);
    }

    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const z = c.shape;
        const blocks = z.k / 128;
        for (want, mag, 0..) |*y, *m, i| {
            const slot = i / z.n;
            const row = c.ids[slot] * z.n + i % z.n;
            const xr = if (c.arm == .gate) slot / c.top() else slot;
            var sum: f64 = 0;
            m.* = 0;
            for (0..blocks) |b| {
                const words = c.q[(xr * blocks + b) * 33 ..][0..33];
                const sx: f32 = @bitCast(words[32]);
                const d = ref.dot64(std.mem.sliceAsBytes(words[0..32]), c.codes[row * z.k + b * 128 ..][0..128], &.{sx}, &.{c.scales[row / 128 * blocks + b]});
                sum += d.sum;
                m.* += d.mag;
            }
            y.* = c.finish(sum);
        }
    }

    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        // The only nonzero stress block is 4096 + 1 - 4096. All slots and columns have the same dot.
        var terms: [128]f64 = @splat(0);
        const q = std.mem.sliceAsBytes(c.q[0..32]);
        for (&terms, q, c.codes[0..128]) |*v, x, w| v.* = @as(f64, ref.decode(x)) * ref.decode(w);
        @memset(out, c.finish(spec.sumIn(acc, order, &terms)));
    }
    fn wrapper(c: *Case) !Array {
        const routes_opt: ?fp.Routes = if (c.routes() == 0) null else .{ .rows = @intCast(c.shape.rows), .top = c.routes(), .ids = c.args[5], .order = c.args[6] };
        const w = fp.Weight{ .codes = c.args[1], .grid = c.args[2] };
        return fp.project(c.args[0], w, if (c.limit() == 0) null else w, routes_opt, c.limit(), c.dtype(), c.rig.stream());
    }
};

fn depth(z: Shape) usize {
    return 3 + 5 + 2 + z.k / 128;
}
const served = &[_]Shape{ .{ .rows = 5, .n = 256, .k = 256 }, .{ .rows = 16, .n = 128, .k = 512 } };
const edges = [3]spec.Tile{ .{ .size = 4 }, .{ .size = 128, .min = 128, .step = 128 }, .{ .size = 128, .min = 128, .step = 128 } };

pub fn register(set: *kc.Set) !void {
    try set.add(Quant, .{ .rig = metal.Rig.init(set.a) }, .{
        .name = "fp8 dynamic quant",
        .accum = .none,
        .depth = depth,
        .out = .u32,
        .tiles = edges,
        .served = served,
        .nan = .{ .stated = "nonfinite BF16 poisons its 128-column block with zero codes and a NaN scale" },
    }, null);
    inline for (.{ Arm.dense, Arm.partial, Arm.shared, Arm.gate, Arm.down }) |arm| {
        inline for (.{ Fault.none, Fault.axes, Fault.early, Fault.route }) |fault| {
            if (fault != .none and !(arm == .partial and fault != .route) and !(arm == .down and fault == .route)) continue;
            const c = Case{ .rig = metal.Rig.init(set.a), .arena = std.heap.ArenaAllocator.init(set.a), .arm = arm, .fault = fault };
            try set.add(Case, c, .{
                .name = "fp8 dynamic " ++ @tagName(arm) ++ if (fault == .none) "" else " control " ++ @tagName(fault),
                .accum = .f32,
                .depth = depth,
                .out = if (c.dtype() == .float32) .f32 else .bf16,
                .tiles = edges,
                .served = served,
                .ops = if (c.limit() != 0) 4 else 0,
                .mids = if (c.limit() != 0) 1 else 0,
            }, if (fault == .none) null else .shapes);
        }
    }
}

test "fp8 dynamic: contract gate controls and shipped wrappers" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = t.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &tally);
    try t.expectEqual(6, tally.passed);
    try t.expectEqual(3, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        if (k.spec.out == .u32) try drift(Quant, k) else try drift(Case, k);
    }
}
fn drift(comptime C: type, k: kc.gates.Kernel) !void {
    const c: *C = @ptrCast(@alignCast(k.ctx));
    try t.expect(try c.prepare(k.spec.served[0], .random, 7));
    try c.run();
    const y = try c.wrapper();
    defer _ = mlx.mlx_array_free(y);
    try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{y}));
}

test "fp8 dynamic: every served dispatch fits M1 through M5" {
    const a = t.allocator;
    var errors: std.ArrayList(u8) = .empty;
    defer errors.deinit(a);
    for (served) |z| {
        const q = Quant{ .rig = metal.Rig.init(a) };
        try limits(q.launch, z, q.geometry(z).?, &errors);
        inline for (.{ Arm.dense, Arm.partial, Arm.shared, Arm.gate, Arm.down }) |arm| {
            const c = Case{ .rig = metal.Rig.init(a), .arena = std.heap.ArenaAllocator.init(a), .arm = arm, .fault = .none };
            try limits(c.launch, z, c.geometry(z).?, &errors);
        }
    }
}

fn limits(l: *const metal.Launch, z: Shape, g: metal.Geometry, errors: *std.ArrayList(u8)) !void {
    const a = t.allocator;
    try t.expectEqual(0, try kc.limits.metalAll(&.{l.record(l.name, z, g.threads())}, errors, a));
    try t.expectEqual(0, try l.described(l.name, g, errors, a));
}
