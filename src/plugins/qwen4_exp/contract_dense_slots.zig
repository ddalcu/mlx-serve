//! Dense slot attention. The partials are unnormalized online softmax states, in MLX reduction order.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const slots = @import("trunk/dense_slots.zig");
const attention = @import("../../sdk/blocks/attention/contract.zig");
const metal = kc.metal;
const host = kc.host;
const spec = kc.spec;
const Shape = spec.Shape;

const part: metal.Launch = .{
    .name = "msv_qwen4_slots_part",
    .inputs = &slots.inputs,
    .outputs = &.{ "vals_out", "weight" },
    .source = slots.part_source,
    .contiguous = false,
    .tg_bytes = 0,
    .offline = false,
    .min_gen = 16,
};

const merge: metal.Launch = .{
    .name = "msv_qwen4_slots_merge",
    .inputs = &.{ "part", "weight", "meta" },
    .outputs = &.{"out"},
    .source = slots.merge_source,
    .contiguous = false,
    .tg_bytes = 0,
    .offline = false,
    .min_gen = 16,
};

fn splits(sh: Shape) usize {
    return if (sh.k < 1024) 32 else if (sh.k == 1024) 64 else 128;
}

fn values(sh: Shape) usize {
    return sh.rows * 16 * splits(sh) * 256;
}

fn weights(sh: Shape) usize {
    return sh.rows * 16 * splits(sh) * 2;
}

fn dtype(sh: Shape) mlx.mlx_dtype {
    return if (sh.k < 1024) .float32 else .bfloat16;
}

const Fixture = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    args: [slots.inputs.len]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch) Fixture {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .arena = .init(a) };
    }

    pub fn deinit(self: *Fixture) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Fixture, sh: Shape) ?metal.Geometry {
        if (sh.rows != 8 or sh.n != 256 or sh.k < 512 or sh.k > 2048) return null;
        const b: c_int = @intCast(sh.rows);
        const ns: c_int = @intCast(splits(sh));
        if (self.launch == &part) {
            var g = metal.Geometry{ .grid = .{ ns * 128, 2, b }, .tg = .{ 128, 1, 1 } };
            g.out(&.{ b * 16 * ns, 256 }, dtype(sh));
            g.out(&.{ b * 16 * ns, 2 }, .float32);
            g.dtype("U", dtype(sh));
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 32, 32, 16 * b }, .tg = .{ 32, 8, 1 } };
        g.out(&.{ b, 16, 1, 256 }, .bfloat16);
        return g;
    }

    pub fn prepare(self: *Fixture, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        self.shape = sh;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: c_int = @intCast(sh.k);
        const b: c_int = @intCast(sh.rows);
        const ns: c_int = @intCast(splits(sh));
        var meta: [33]i32 = undefined;
        meta[0] = @bitCast(@as(f32, 0.0625));
        for (0..8) |i| meta[1 + 4 * i ..][0..4].* = .{ n, n * 256, @as(i32, @intCast(i)) * ns, ns };
        const desc = try self.rig.inputRaw(.int32, &.{33}, std.mem.asBytes(&meta));
        if (self.launch == &part) {
            self.q = try host.uniform(a, rng, sh.rows * 16 * 256, -1, 1, .bfloat16);
            self.k = try host.uniform(a, rng, 2 * sh.k * 256, -1, 1, .bfloat16);
            self.v = try host.uniform(a, rng, self.k.len, -1, 1, .bfloat16);
            if (fill == .nonfinite) host.plant(self.v, 2 * sh.k, 256);
            if (fill == .stress) {
                // Each dot cancels exactly. The rotated halves defeat pairwise low-precision sums.
                for (self.q, 0..) |*v, i| v.* = if (i % 256 < 128) 251 else -251;
                for (0..sh.k) |i| {
                    const row = self.k[i * 256 ..][0..256];
                    host.intsInto(rng, row[0..128], 2, 127);
                    for (0..128) |j| row[j + 128] = row[(j + 1) % 128];
                }
                @memcpy(self.k[sh.k * 256 ..], self.k[0 .. sh.k * 256]);
                @memset(self.v, 1);
            }
            self.args[0] = try self.rig.input(.bfloat16, &.{ b, 16, 1, 256 }, self.q);
            self.args[1] = desc;
            const k = try self.rig.input(.bfloat16, &.{ 1, 2, n, 256 }, self.k);
            const v = try self.rig.input(.bfloat16, &.{ 1, 2, n, 256 }, self.v);
            for (0..8) |i| self.args[2 + 2 * i ..][0..2].* = .{ k, v };
        } else {
            self.v = try host.uniform(a, rng, values(sh), -1, 1, dtype(sh));
            self.k = try host.uniform(a, rng, weights(sh), 0.25, 2, .float32);
            if (fill == .nonfinite) host.plant(self.v, self.v.len / 256, 256);
            if (fill == .stress) {
                for (self.v, 0..) |*x, i| x.* = switch (i / 256 % 4) {
                    0 => 8192,
                    2 => -8192,
                    else => 1,
                };
                for (self.k, 0..) |*x, i| x.* = @floatFromInt(i % 2);
            }
            self.args[0] = try self.rig.input(dtype(sh), &.{ b * 16 * ns, 256 }, self.v);
            self.args[1] = try self.rig.input(.float32, &.{ b * 16 * ns, 2 }, self.k);
            self.args[2] = desc;
        }
        return true;
    }

    pub fn run(self: *Fixture) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.launch.inputs.len]);
    }

    pub fn count(self: *const Fixture) usize {
        return if (self.launch == &part) values(self.shape) + weights(self.shape) else self.shape.rows * 16 * 256;
    }

    fn partials(self: *const Fixture, sim: attention.Sim, out: []f64, mag: ?[]f64) void {
        const sh = self.shape;
        const ns = splits(sh);
        var keys: [32]attention.Key = undefined;
        var ends: [32]usize = undefined;
        var terms: [256]f64 = undefined;
        var err: [256]f64 = undefined;
        const heads = if (sim != null) 1 else sh.rows * 16;
        for (0..heads) |h| {
            const q = self.q[h * 256 ..][0..256];
            for (0..ns) |block| {
                var pos = block;
                var used: usize = 0;
                while (pos < sh.k) : (pos += ns) {
                    const j = ((h % 16 / 8) * sh.k + pos) * 256;
                    const score = attention.dot(q, self.k[j..][0..256], 0.0625, 13, 0, sim, &terms);
                    keys[used] = .{ .s = score.v, .e = score.e, .v = self.v[j..][0..256] };
                    used += 1;
                    ends[used - 1] = used;
                }
                const u = (h * ns + block) * 256;
                const w = values(sh) + (h * ns + block) * 2;
                const row = attention.online(.{}, .{ .m = -std.math.inf(f64) }, keys[0..used], ends[0..used], out[u..][0..256], &err);
                out[w..][0..2].* = .{ row.m, row.l };
                if (mag) |m| {
                    for (m[u..][0..256], err) |*x, e| x.* = host.allowance(e);
                    m[w..][0..2].* = .{ host.allowance(row.em), host.allowance(row.el) };
                }
            }
        }
        // All stress queries and both groups' keys are identical.
        if (sim != null) for (1..sh.rows * 16) |h| {
            @memcpy(out[h * ns * 256 ..][0 .. ns * 256], out[0 .. ns * 256]);
            @memcpy(out[values(sh) + h * ns * 2 ..][0 .. ns * 2], out[values(sh)..][0 .. ns * 2]);
        };
    }

    pub fn reference(self: *const Fixture, want: []f64, mag: []f64) !void {
        if (self.launch == &part) return self.partials(null, want, mag);
        const ns = splits(self.shape);
        var keys: [128]attention.Key = undefined;
        var err: [256]f64 = undefined;
        for (0..self.shape.rows * 16) |h| {
            for (keys[0..ns], 0..) |*key, i| {
                const j = h * ns + i;
                key.* = .{ .s = self.k[j * 2], .w = self.k[j * 2 + 1], .v = self.v[j * 256 ..][0..256] };
            }
            const y = want[h * 256 ..][0..256];
            const row = attention.online(.{}, .{ .m = -std.math.inf(f64) }, keys[0..ns], &.{ns}, y, &err);
            attention.normalize(row, y, &err);
            for (mag[h * 256 ..][0..256], err) |*x, e| x.* = host.allowance(e);
        }
    }

    pub fn simulate(self: *const Fixture, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        if (self.launch == &part) return self.partials(.{ .acc = acc, .order = order }, out, null);
        // In the stress merge all maxima are zero, all weights one and every component identical.
        const ns = splits(self.shape);
        var t: [128]f64 = undefined;
        for (t[0..ns], 0..) |*x, i| x.* = self.v[i * 256];
        @memset(out, spec.sumIn(acc, order, t[0..ns]) / @as(f64, @floatFromInt(ns)));
    }
};

pub fn register(set: *kc.Set) !void {
    inline for (.{ true, false }) |wide| {
        const suffix = if (wide) "fp32" else "bf16";
        const shapes: []const Shape = if (wide) &.{.{ .rows = 8, .n = 256, .k = 513 }} else &.{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 8, .n = 256, .k = 1025 } };
        try set.add(Fixture, .init(set.a, &part), .{
            .name = "qwen4 dense slots partials " ++ suffix,
            .g16s = true,
            .accum = .f32,
            .depth = host.depthOne,
            .out = .f32,
            .outs = &.{ .{ .elem = if (wide) .f32 else .bf16, .count = values }, .{ .elem = .f32, .count = weights } },
            .served = shapes,
        }, null);
        try set.add(Fixture, .init(set.a, &merge), .{
            .name = "qwen4 dense slots merge " ++ suffix,
            .g16s = true,
            .accum = .f32,
            .depth = host.depthOne,
            .out = .bf16,
            .served = shapes,
        }, null);
    }
}

pub fn verify() !void {
    if (!slots.eligible(@import("../../mlx/device.zig").device())) return error.SkipZigTest;
    const View = @import("../../sdk/blocks/attention/kv_view.zig").DenseKVView;
    const a = std.testing.allocator;
    var p = Fixture.init(a, &part);
    defer p.deinit();
    var m = Fixture.init(a, &merge);
    defer m.deinit();
    for ([_]*Fixture{ &p, &m }) |fixture| {
        try std.testing.expect(fixture.geometry(.{ .rows = 4, .n = 256, .k = 512 }) == null);
    }
    for ([_]usize{ 513, 1024, 1025 }) |n| {
        const sh = Shape{ .rows = 8, .n = 256, .k = n };
        try std.testing.expect(try p.prepare(sh, .random, 1512));
        try p.run();
        try m.rig.launch(&merge, m.geometry(sh).?, &.{ p.rig.output(0), p.rig.output(1), p.args[1] });
        const views: [8]View = @splat(.{ .k = p.args[2], .v = p.args[3], .owned = false, .kv_cap = @intCast(n) });
        const out = (try slots.attend(p.rig.stream(), p.args[0], &views, 0.0625)) orelse return error.DenseSlotsDeclined;
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expectEqualSlices(u8, m.rig.outputBytes(), try metal.bytes(out));
    }
}
