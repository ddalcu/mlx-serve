//! GDP decode against the separate Metal stages. The kernel contract shares the same baseline.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const metal = @import("../../sdk/testing/kernel_contract/metal.zig");
const abi = @import("../../abi/plugin.zig");
const cache = @import("../../sdk/testing/cache_ops.zig");
const config = @import("config.zig");
const weights = @import("weights.zig");
const gdp = @import("gdp.zig");
const kernels = @import("kernels.zig");

const A = mlx.mlx_array;
const Row = struct { flat: A, conv: A, state: A };

pub fn chain(sc: *Scope, projected: A, conv: A, state: A, w: kernels.GdpDecodeWeights) !Row {
    const h: c_int = @intCast(mlx.mlx_array_size(w.exp_a));
    const decay = try sc.slice(projected, 2, 768 * h, 769 * h);
    const beta = try sc.slice(projected, 2, 769 * h, 772 * h);
    const gates = try gdp.gatesF32(sc, decay, beta, w.exp_a, w.dt_bias, w.floor, h, 3);
    const c = try kernels.gdpConvSiluL2(sc, conv, projected, w.conv_w, h, 128, 64, 3);
    const r = try kernels.gdpHouseholderPrefill(sc, c.q_hat, c.k_hat, c.v_act, gates.decay, gates.beta, state);
    return .{
        .flat = try kernels.rmsNormGatedPostStrided(sc, r.y, projected, 704 * h, w.o_norm, w.eps, .bfloat16),
        .conv = c.new_conv,
        .state = r.state,
    };
}

fn uniform(sc: *Scope, rng: std.Random, shape: []const c_int, lo: f32, hi: f32, dt: mlx.mlx_dtype) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try sc.a.alloc(f32, n);
    defer sc.a.free(buf);
    for (buf) |*x| x.* = lo + (hi - lo) * rng.float(f32);
    const f = try sc.fromF32(buf, shape);
    return if (dt == .float32) f else sc.astype(f, dt);
}

fn projection(sc: *Scope, rng: std.Random, rows: c_int, h: c_int) !A {
    return sc.concat(&.{
        try uniform(sc, rng, &.{ 1, rows, 768 * h }, -2, 2, .bfloat16),
        try uniform(sc, rng, &.{ 1, rows, h }, -8, 24, .bfloat16),
        try uniform(sc, rng, &.{ 1, rows, 3 * h }, -40, 10, .bfloat16),
    }, 2);
}

fn randomWeights(sc: *Scope, rng: std.Random, h: c_int, floor: ?f32) !kernels.GdpDecodeWeights {
    return .{
        .conv_w = try uniform(sc, rng, &.{ 704 * h, 4, 1 }, -0.5, 0.5, .float32),
        .exp_a = try uniform(sc, rng, &.{h}, 0.01, 2, .float32),
        .dt_bias = try uniform(sc, rng, &.{h}, -1, 1, .float32),
        .o_norm = try uniform(sc, rng, &.{ 1, 1, h, 64 }, 0.5, 1.5, .float32),
        .floor = floor,
        .eps = 1e-5,
    };
}

fn expectBits(want: A, got: A) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    try testing.expectEqualSlices(u8, try metal.bytes(want), try metal.bytes(got));
}

test "nemochonk gdp decode: one launch keeps the four stages' bits at 1, 2 and 4 slots after prefill" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x12b);
    const rng = prng.random();
    for ([_]c_int{ 12, 20, 24, 40 }, [_]?f32{ null, -20, null, -20 }) |h, floor| {
        var keep = Scope.init(testing.allocator, mlx.gpuStream());
        defer keep.deinit();
        const w = try randomWeights(&keep, rng, h, floor);
        const zero_conv = try keep.zeros(&.{ 1, 3, 704 * h }, .bfloat16);
        const zero_state = try keep.zeros(&.{ 1, h, 64, 128 }, .float32);
        var tails: [4]A = undefined;
        var states: [4]A = undefined;
        for (&tails, &states) |*c, *s| {
            const pre = try chain(&keep, try projection(&keep, rng, 20, h), zero_conv, zero_state, w);
            c.* = pre.conv;
            s.* = pre.state;
        }
        try mlx.evalFields(.{ tails, states });
        for ([_]usize{ 1, 2, 4 }) |n| {
            var sc = Scope.init(testing.allocator, keep.s);
            defer sc.deinit();
            var old_conv = tails;
            var old_state = states;
            var conv = tails;
            var state = states;
            // Keep both histories independent so a one-bit state error can propagate into later rows.
            for (0..40) |step| {
                const p = try projection(&sc, rng, @intCast(n), h);
                const new = try kernels.gdpDecode(&sc, p, conv[0..n], state[0..n], w);
                var old: [4]Row = undefined;
                for (old[0..n], 0..) |*row, i| {
                    row.* = try chain(&sc, try sc.slice(p, 1, @intCast(i), @intCast(i + 1)), old_conv[i], old_state[i], w);
                    old_conv[i] = row.conv;
                    old_state[i] = row.state;
                }
                try mlx.evalFields(.{ old[0..n], new });
                for (old[0..n], 0..) |row, i| {
                    errdefer std.debug.print("GDP heads {d}, step {d}, slot {d}/{d}\n", .{ h, step + 1, i, n });
                    try expectBits(row.conv, new.conv[i]);
                    try expectBits(row.state, new.state[i]);
                    try expectBits(row.flat, try sc.slice(new.flat, 1, @intCast(i), @intCast(i + 1)));
                }
                conv = new.conv;
                state = new.state;
                sc.releaseExcept(&(conv ++ state ++ old_conv ++ old_state));
            }
        }
    }
}

test "nemochonk gdp decode: only dense BF16 single rows at the shipped geometry qualify" {
    const cfg: config.Config = .{ .gdp_num_heads = 20 };
    try testing.expect(gdp.oneLaunch(&cfg, 1, false, .bfloat16, .bfloat16, false));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, true, .bfloat16, .bfloat16, false));
    try testing.expect(!gdp.oneLaunch(&cfg, 2, false, .bfloat16, .bfloat16, false));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, false, .float32, .bfloat16, false));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, false, .bfloat16, .float32, false));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, false, .bfloat16, .bfloat16, true));
    inline for (.{ "gdp_qk_head_dim", "gdp_v_head_dim", "gdp_num_householder", "gdp_conv_kernel" }) |field| {
        var other = cfg;
        @field(other, field) += 1;
        try testing.expect(!gdp.oneLaunch(&other, 1, false, .bfloat16, .bfloat16, false));
    }
}

test "nemochonk gdp decode: all finite BF16 logits match MLX's gate ops" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const h = 48;
    var vals: [65280]f32 = undefined;
    var n: usize = 0;
    for (0..65536) |bits| {
        const x: f32 = @bitCast(@as(u32, @intCast(bits)) << 16);
        if (!std.math.isFinite(x)) continue;
        vals[n] = x;
        n += 1;
    }
    try testing.expectEqual(vals.len, n);
    const probe = metal.Launch{
        .name = "nemochonk_gdp_gate_probe",
        .inputs = &.{ "x", "bias", "exp_a" },
        .outputs = &.{ "decay", "beta" },
        .header = kernels.GDP_GATES,
        .source = @import("../../mlx/kernels.zig").source("plugins/nemochonk/kernels/gdp_gate_probe.metal"),
        .tg_bytes = 0,
    };
    var geom = metal.Geometry{ .grid = .{ vals.len, 1, 1 }, .tg = .{ 128, 1, 1 } };
    geom.int("H", h);
    geom.out(&.{ 1, vals.len / h, h }, .float32);
    geom.out(&.{ 1, vals.len / h, h / 3, 3 }, .float32);
    var rig = metal.Rig.init(testing.allocator);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(65536);
    const rng = prng.random();
    for (0..8) |round| {
        var sc = Scope.init(testing.allocator, rig.stream());
        defer sc.deinit();
        std.mem.rotate(f32, &vals, round);
        const x = try sc.astype(try sc.fromF32(&vals, &.{ 1, vals.len / h, h }), .bfloat16);
        const bias = try uniform(&sc, rng, &.{h}, -2, 2, .float32);
        const exp_a = try uniform(&sc, rng, &.{h}, 0.001, 4, .float32);
        const want = try gdp.gatesF32(&sc, x, x, exp_a, bias, -20, h / 3, 3);
        try rig.launch(&probe, geom, &.{ x, bias, exp_a });
        try expectBits(want.decay, rig.output(0));
        try expectBits(want.beta, rig.output(1));
    }
}

test "nemochonk gdp decode: forward joins groups in order and updates each slot's own history" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const h = 20;
    const hidden = 64;
    const cfg: config.Config = .{ .hidden_size = hidden, .gdp_num_heads = h, .gdp_decay_lower_bound = -20 };
    var prng = std.Random.DefaultPrng.init(16);
    const rng = prng.random();
    var keep = Scope.init(testing.allocator, mlx.gpuStream());
    defer keep.deinit();
    const dw = try randomWeights(&keep, rng, h, cfg.gdp_decay_lower_bound);
    const w: weights.GdpWeights = .{
        .in_proj = .{ .w = try uniform(&keep, rng, &.{ hidden, h * 772 }, -0.1, 0.1, .bfloat16) },
        .wo = .{ .w = try uniform(&keep, rng, &.{ h * 64, hidden }, -0.1, 0.1, .bfloat16) },
        .conv_w_f32 = dw.conv_w,
        .exp_a = dw.exp_a,
        .dt_bias = dw.dt_bias,
        .o_norm_f32 = dw.o_norm,
    };
    var slots: [16]cache.TestCache = undefined;
    var handles: [16]abi.Handle = undefined;
    var initialized: usize = 0;
    defer for (slots[0..initialized]) |*slot| slot.deinit();
    for (&slots, &handles) |*slot, *handle| {
        slot.* = try .init(testing.allocator, 1);
        initialized += 1;
        handle.* = slot.handle();
    }
    const zero_conv = try keep.zeros(&.{ 1, 3, h * 704 }, .bfloat16);
    const zero_state = try keep.zeros(&.{ 1, h, 64, 128 }, .float32);
    // Each increase adds fresh slots alongside running ones. `groups` is the launch split: 4s, then a 2, then a 1.
    const steps = [_]struct { n: usize, groups: []const c_int }{
        .{ .n = 1, .groups = &.{1} },
        .{ .n = 2, .groups = &.{2} },
        .{ .n = 3, .groups = &.{ 2, 1 } },
        .{ .n = 4, .groups = &.{4} },
        .{ .n = 5, .groups = &.{ 4, 1 } },
        .{ .n = 8, .groups = &.{ 4, 4 } },
        .{ .n = 16, .groups = &.{ 4, 4, 4, 4 } },
        .{ .n = 16, .groups = &.{ 4, 4, 4, 4 } },
    };
    for (steps) |step| {
        const n = step.n;
        var sc = Scope.init(testing.allocator, keep.s);
        defer sc.deinit();
        const shape = [_]c_int{ @intCast(n), 1, hidden };
        const x = try uniform(&sc, rng, &shape, -1, 1, .bfloat16);
        const p = try w.in_proj.forward(&sc, x);
        var ref: [16]Row = undefined;
        var rows: [16]A = undefined;
        for (slots[0..n], 0..) |slot, i| {
            const l = slot.layers[0];
            const row = try sc.slice(p, 0, @intCast(i), @intCast(i + 1));
            ref[i] = try chain(&sc, row, if (l.conv.ctx == null) zero_conv else l.conv, if (l.ssm.ctx == null) zero_state else l.ssm, dw);
            rows[i] = ref[i].flat;
        }
        const want = try w.wo.forward(&sc, try sc.concat(rows[0..n], 0));
        var parts: [16]A = @splat(.{});
        const got = try gdp.forward(&sc, &cfg, &w, x, &cache.ops, handles[0..n], 0, false, parts[0..n]);
        try mlx.evalFields(.{ want, got });
        try expectBits(want, got);
        // Each one-launch group leaves its [1, g, H*64] output in `parts`; the per-slot chain leaves one entry per slot.
        for (step.groups, parts[0..step.groups.len]) |g, part| try testing.expectEqualSlices(c_int, &.{ 1, g, h * 64 }, mlx.getShape(part));
        for (parts[step.groups.len..n]) |part| try testing.expect(part.ctx == null);
        for (slots[0..n], ref[0..n]) |slot, row| {
            try expectBits(row.conv, slot.layers[0].conv);
            try expectBits(row.state, slot.layers[0].ssm);
        }
    }
}
