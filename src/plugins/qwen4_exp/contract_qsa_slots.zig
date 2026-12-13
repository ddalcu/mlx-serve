//! Kernel contract for packed multi-slot QSA decode indexer kernels (`msv_qsa_ring_slots` and
//! `msv_qsa_score_slots`): ring shift-and-append across up to 24 slots and pure-SIMD 4-head
//! ReLU-summed block scoring across up to 12 slots.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const host = @import("../../sdk/testing/kernel_contract/host.zig");
const batched_slots = @import("qsa/batched_slots.zig");
const QSA_RING_ROWS = @import("qsa/history.zig").QSA_RING_ROWS;

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const D = 128;
const HEADS = 4;
const RING = @as(usize, @intCast(QSA_RING_ROWS));

const ring_launch: metal.Launch = .{
    .name = "msv_qsa_ring_slots",
    .inputs = &batched_slots.QSA_RING_SLOTS_INPUTS,
    .outputs = &.{"OUT"},
    .source = batched_slots.QSA_RING_SLOTS_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const score_launch: metal.Launch = .{
    .name = "msv_qsa_score_slots",
    .inputs = &batched_slots.QSA_SCORE_SLOTS_INPUTS,
    .outputs = &.{"OUT"},
    .source = batched_slots.QSA_SCORE_SLOTS_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

fn none(_: Shape) usize {
    return 0;
}

fn scoreDepth(_: Shape) usize {
    return D + HEADS;
}

pub const RingSlots = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &ring_launch,
    arena: std.heap.ArenaAllocator,
    seq_len: usize = 1,
    shape: Shape = undefined,
    k_new: []f64 = &.{},
    rings: []f64 = &.{},
    args: [1 + batched_slots.QSA_RING_SLOTS_MAX]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) RingSlots {
        return initSeq(a, 1);
    }

    fn initSeq(a: std.mem.Allocator, seq_len: usize) RingSlots {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .seq_len = seq_len };
    }

    pub fn deinit(self: *RingSlots) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const RingSlots, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > batched_slots.QSA_RING_SLOTS_MAX) return null;
        if (shape.n != RING or shape.k != D) return null;
        if (self.seq_len < 1 or self.seq_len > batched_slots.QSA_RING_SLOTS_MAX_S or self.seq_len >= RING) return null;
        const k_c: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ 256, 1, k_c }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ k_c, QSA_RING_ROWS, D }, .bfloat16);
        g.int("S", @as(c_int, @intCast(self.seq_len)));
        return g;
    }

    pub fn prepare(self: *RingSlots, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const k = shape.rows;
        const sl = self.seq_len;
        self.k_new = try a.alloc(f64, k * sl * D);
        self.rings = try a.alloc(f64, k * RING * D);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.k_new) |*v| v.* = host.rt(.bfloat16, rng.floatNorm(f64));
        for (self.rings) |*v| v.* = host.rt(.bfloat16, rng.floatNorm(f64));
        if (fill == .nonfinite) {
            self.rings[sl * D + 3] = std.math.nan(f64);
            self.k_new[7] = std.math.inf(f64);
            self.rings[(RING - 1) * D + 11] = -std.math.inf(f64);
            if (k > 1) {
                self.rings[(1 * RING + sl) * D + 5] = std.math.nan(f64);
                self.k_new[(1 * sl + sl - 1) * D + 9] = -std.math.inf(f64);
            }
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(k), @intCast(sl), D }, self.k_new);
        for (0..k) |j| {
            self.args[1 + j] = try self.rig.input(.bfloat16, &.{ 1, QSA_RING_ROWS, D }, self.rings[j * RING * D ..][0 .. RING * D]);
        }
        for (k..batched_slots.QSA_RING_SLOTS_MAX) |j| {
            self.args[1 + j] = self.args[1];
        }
        return true;
    }

    pub fn run(self: *RingSlots) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const RingSlots) usize {
        return self.shape.rows * RING * D;
    }

    pub fn reference(self: *const RingSlots, want: []f64, mag: []f64) !void {
        const sl = self.seq_len;
        for (0..self.shape.rows) |bb| {
            for (0..RING) |r| {
                const src = if (r < RING - sl)
                    self.rings[(bb * RING + r + sl) * D ..][0..D]
                else
                    self.k_new[(bb * sl + (r - (RING - sl))) * D ..][0..D];
                for (0..D) |d| {
                    const idx = (bb * RING + r) * D + d;
                    want[idx] = src[d];
                    mag[idx] = @abs(src[d]);
                }
            }
        }
    }

    pub fn replaced(self: *RingSlots) ![]const u8 {
        const s = self.rig.stream();
        const k = self.shape.rows;
        const sl_c: c_int = @intCast(self.seq_len);
        const strides3 = [_]c_int{ 1, 1, 1 };
        var rows: [batched_slots.QSA_RING_SLOTS_MAX]mlx.mlx_array = undefined;
        var built: usize = 0;
        defer for (rows[0..built]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..k) |j| {
            const j_c: c_int = @intCast(j);
            var old_tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_tail);
            try mlx.check(mlx.mlx_slice(&old_tail, self.args[1 + j], &[_]c_int{ 0, sl_c, 0 }, 3, &[_]c_int{ 1, QSA_RING_ROWS, D }, 3, &strides3, 3, s));
            var k_j = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_j);
            try mlx.check(mlx.mlx_slice(&k_j, self.args[0], &[_]c_int{ j_c, 0, 0 }, 3, &[_]c_int{ j_c + 1, sl_c, D }, 3, &strides3, 3, s));
            const parts = [_]mlx.mlx_array{ old_tail, k_j };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            rows[j] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&rows[j], vec, 1, s));
            built = j + 1;
        }
        const vec_all = mlx.mlx_vector_array_new_data(&rows, k);
        defer _ = mlx.mlx_vector_array_free(vec_all);
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec_all, 0, s));
        return self.rig.bytesOf(&.{out});
    }

    fn wrapper(self: *RingSlots) ![]const u8 {
        const out = (try batched_slots.qsaRingAppendSlots(self.rig.stream(), self.args[0], self.args[1 .. 1 + self.shape.rows])) orelse return error.RingSlotsDeclined;
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }
};

pub const ScoreSlots = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &score_launch,
    arena: std.heap.ArenaAllocator,
    seq_len: usize = 1,
    shape: Shape = undefined,
    q: []f64 = &.{},
    pools: []f64 = &.{},
    args: [2 + batched_slots.QSA_SCORE_SLOTS_MAX]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) ScoreSlots {
        return initSeq(a, 1);
    }

    fn initSeq(a: std.mem.Allocator, seq_len: usize) ScoreSlots {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .seq_len = seq_len };
    }

    pub fn deinit(self: *ScoreSlots) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const ScoreSlots, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > batched_slots.QSA_SCORE_SLOTS_MAX) return null;
        if (shape.n < 1 or shape.k != D) return null;
        if (self.seq_len < 1 or self.seq_len > batched_slots.QSA_SCORE_SLOTS_MAX_S) return null;
        const k_c: c_int = @intCast(shape.rows);
        const s_c: c_int = @intCast(self.seq_len);
        const nb: c_int = @intCast(shape.n);
        const nsg = batched_slots.QSA_SCORE_SLOTS_NSG;
        const bps = batched_slots.QSA_SCORE_SLOTS_BPS;
        const bptg = nsg * 2 * bps;
        const ntg = @divTrunc(nb + bptg - 1, bptg);
        var g = metal.Geometry{ .grid = .{ ntg * nsg * 32, 1, k_c }, .tg = .{ nsg * 32, 1, 1 } };
        g.out(&.{ 1, k_c * s_c, nb }, .float32);
        g.int("NSG", nsg);
        g.int("BPS", bps);
        g.int("SVAL", s_c);
        return g;
    }

    pub fn prepare(self: *ScoreSlots, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const k = shape.rows;
        const sl = self.seq_len;
        const nb = shape.n;
        self.q = try a.alloc(f64, k * HEADS * sl * D);
        self.pools = try a.alloc(f64, k * nb * D);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            host.mirroredWide(rng, self.q, D);
            for (0..self.q.len / D) |r| {
                const row = self.q[r * D ..][0..D];
                // Keep every head dot strictly positive (sum = +2.0) with sub-ULP-of-fp16
                // terms (`0.0625` against `big >= 2048`) so ReLU never masks fp16/bf16 loss.
                @memset(row[32..64], 0.0625);
                @memset(row[96..128], 0.0);
            }
            @memset(self.pools, 1);
        } else {
            for (self.q) |*v| v.* = host.rt(.bfloat16, rng.floatNorm(f64));
            for (self.pools) |*v| v.* = host.rt(.bfloat16, rng.floatNorm(f64));
        }
        if (fill == .nonfinite) {
            self.q[((0 * HEADS + 0) * sl + 0) * D + 3] = std.math.nan(f64);
            self.q[((0 * HEADS + 1) * sl + (sl - 1)) * D + 9] = std.math.inf(f64);
            if (nb > 2) self.pools[2 * D + 5] = -std.math.inf(f64);
            if (k > 1) {
                self.q[((1 * HEADS + 0) * sl + 0) * D + 1] = std.math.inf(f64);
                self.q[((1 * HEADS + 0) * sl + 0) * D + 2] = -std.math.inf(f64);
                self.pools[(1 * nb + 0) * D + 1] = 1.0;
                self.pools[(1 * nb + 0) * D + 2] = 1.0;
            }
        }
        self.rig.reset();
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(k), HEADS, @intCast(sl), D }, self.q);
        var meta_f64: [1 + batched_slots.QSA_SCORE_SLOTS_MAX]f64 = undefined;
        meta_f64[0] = @floatFromInt(nb);
        for (0..k) |j| meta_f64[1 + j] = @floatFromInt(nb);
        self.args[1] = try self.rig.input(.int32, &.{@intCast(1 + k)}, meta_f64[0 .. 1 + k]);
        for (0..k) |j| {
            self.args[2 + j] = try self.rig.input(.bfloat16, &.{ 1, @intCast(nb), D }, self.pools[j * nb * D ..][0 .. nb * D]);
        }
        for (k..batched_slots.QSA_SCORE_SLOTS_MAX) |j| {
            self.args[2 + j] = self.args[2];
        }
        return true;
    }

    pub fn run(self: *ScoreSlots) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const ScoreSlots) usize {
        return self.shape.rows * self.seq_len * self.shape.n;
    }

    fn outputs(self: *const ScoreSlots, acc: ?spec.Accum, order: spec.Order, want: []f64, mag: []f64) void {
        var t: [D]f64 = undefined;
        const nb = self.shape.n;
        const sl = self.seq_len;
        for (0..self.shape.rows) |bb| {
            for (0..sl) |r| {
                for (0..nb) |n| {
                    var v: f64 = 0;
                    var m: f64 = 0;
                    const prow = self.pools[(bb * nb + n) * D ..][0..D];
                    for (0..HEADS) |h| {
                        const qrow = self.q[((bb * HEADS + h) * sl + r) * D ..][0..D];
                        for (&t, qrow, prow) |*x, a, b| x.* = a * b;
                        const d = if (acc) |ac| spec.sumIn(ac, order, &t) else host.sum(&t);
                        const relu = if (std.math.isNan(d)) d else @max(d, 0);
                        v = if (acc) |ac| spec.sumIn(ac, .sequential, &.{ v, relu }) else v + relu;
                        m += host.sumAbs(&t);
                    }
                    want[(bb * sl + r) * nb + n] = v;
                    mag[(bb * sl + r) * nb + n] = m;
                }
            }
        }
    }

    pub fn reference(self: *const ScoreSlots, want: []f64, mag: []f64) !void {
        self.outputs(null, .sequential, want, mag);
    }

    pub fn simulate(self: *ScoreSlots, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const scratch = try self.rig.a.alloc(f64, out.len);
        defer self.rig.a.free(scratch);
        self.outputs(acc, order, out, scratch);
    }

    fn wrapper(self: *ScoreSlots) ![]const u8 {
        const k = self.shape.rows;
        const nb: c_int = @intCast(self.shape.n);
        var nbs: [batched_slots.QSA_SCORE_SLOTS_MAX]c_int = undefined;
        for (0..k) |j| nbs[j] = nb;
        const out = (try batched_slots.qsaScoreSlots(self.rig.stream(), self.args[0], self.args[2 .. 2 + k], nbs[0..k], nb, @intCast(self.seq_len))) orelse return error.ScoreSlotsDeclined;
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }
};

pub fn register(set: *kc.Set) !void {
    inline for (.{ 1, 2, 4 }) |sl| {
        try set.add(RingSlots, .initSeq(set.a, sl), .{
            .name = std.fmt.comptimePrint("qsa_ring_slots bf16 (S={d}, batched 32-row key ring shift, up to 24 slots)", .{sl}),
            .accum = .none,
            .depth = none,
            .out = .bf16,
            .replaces = "per-slot slice(aux_state, S..32) -> concatenate(k_raw)",
            .tiles = .{ .{ .size = 24, .step = 1, .min = 1 }, .{}, .{} },
            .served = if (sl == 1)
                &.{
                    .{ .rows = 1, .n = RING, .k = D },
                    .{ .rows = 2, .n = RING, .k = D },
                    .{ .rows = 12, .n = RING, .k = D },
                    .{ .rows = 24, .n = RING, .k = D },
                }
            else
                &.{
                    .{ .rows = 2, .n = RING, .k = D },
                    .{ .rows = 12, .n = RING, .k = D },
                    .{ .rows = 24, .n = RING, .k = D },
                },
        }, null);
    }
    inline for (.{ 1, 2, 4 }) |sl| {
        try set.add(ScoreSlots, .initSeq(set.a, sl), .{
            .name = std.fmt.comptimePrint("qsa_score_slots f32 (S={d}, batched pure-SIMD 4-head relu sum, up to 12 slots)", .{sl}),
            .accum = .f32,
            .depth = scoreDepth,
            .out = .f32,
            .tiles = .{ .{ .size = 12, .step = 1, .min = 1 }, .{ .size = 64, .step = 1, .min = 1 }, .{} },
            .served = if (sl == 1)
                &.{
                    .{ .rows = 1, .n = 513, .k = D },
                    .{ .rows = 2, .n = 2048, .k = D },
                    .{ .rows = 8, .n = 4096, .k = D },
                    .{ .rows = 12, .n = 8192, .k = D },
                    .{ .rows = 4, .n = 28672, .k = D },
                }
            else
                &.{
                    .{ .rows = 2, .n = 513, .k = D },
                    .{ .rows = 8, .n = 4096, .k = D },
                    .{ .rows = 12, .n = 8192, .k = D },
                },
        }, null);
    }
}

// ── tests ──

test "kernel contract qwen4_exp: qsa_ring_slots and qsa_score_slots declared launches match wrappers" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    for ([_]usize{ 1, 2, 4 }) |sl| {
        {
            var k = RingSlots.initSeq(a, sl);
            defer k.deinit();
            for ([_]Shape{ .{ .rows = 2, .n = RING, .k = D }, .{ .rows = 24, .n = RING, .k = D } }) |shape| {
                try std.testing.expect(try k.prepare(shape, .random, 11 + sl));
                try k.run();
                const ours = try a.dupe(u8, k.rig.outputBytes());
                defer a.free(ours);
                try std.testing.expectEqualSlices(u8, try k.wrapper(), ours);
            }
        }
        {
            var k = ScoreSlots.initSeq(a, sl);
            defer k.deinit();
            for ([_]Shape{ .{ .rows = 2, .n = 513, .k = D }, .{ .rows = 12, .n = 2048, .k = D } }) |shape| {
                try std.testing.expect(try k.prepare(shape, .random, 13 + sl));
                try k.run();
                const ours = try a.dupe(u8, k.rig.outputBytes());
                defer a.free(ours);
                try std.testing.expectEqualSlices(u8, try k.wrapper(), ours);
            }
        }
    }
}
