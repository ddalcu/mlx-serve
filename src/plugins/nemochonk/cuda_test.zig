const std = @import("std");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const exact = @import("../../mlx/ops.zig").expectBitEqual;
const Scope = @import("../../mlx/scope.zig").Scope;
const abi = @import("../../abi/plugin.zig");
const cache = @import("../../sdk/testing/cache_ops.zig");
const randomF32 = @import("../../sdk/testing/fixture.zig").randomF32;
const cuda = @import("cuda.zig");
const gdp = @import("gdp.zig");
const kernels = @import("kernels.zig");
const GdpWeights = @import("weights.zig").GdpWeights;
const Config = @import("config.zig").Config;
const Array = mlx.mlx_array;
const heads = [_]c_int{ 24, 12, 6, 40, 20, 10 };

fn draw(sc: *Scope, seed: u64, shape: []const c_int, scale: f32) !Array {
    var count: usize = 1;
    for (shape) |dim| count *= @intCast(dim);
    const data = try randomF32(sc.a, seed, count, scale);
    defer sc.a.free(data);
    return sc.keep(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32));
}

fn row(sc: *Scope, x: Array, t: c_int) !Array {
    return sc.slice(x, 1, t, t + 1);
}

fn checkSequence(sc: *Scope, p: cuda.Prepared, initial: Array, seq: Array) !void {
    const t = mlx.getShape(p.q)[1];
    const st = mlx.getShape(initial);
    try testing.expectEqualSlices(c_int, &.{ t, 1, st[1], st[2], st[3] }, mlx.getShape(seq));
    var state = initial;
    var i: c_int = 0;
    while (i < t) : (i += 1) {
        const step = try kernels.gdpHouseholderPrefill(
            sc,
            try row(sc, p.q, i),
            try row(sc, p.k, i),
            try row(sc, p.v, i),
            try row(sc, p.decay, i),
            try row(sc, p.beta, i),
            state,
        );
        try exact(try sc.reshape(try sc.slice(seq, 0, i, i + 1), st), step.state);
        state = step.state;
    }
}

test "nemochonk CUDA: head-major GDP preserves every F32 state after three terms" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for (heads) |h| {
        for ([_]c_int{ 1, 4, 65 }) |t| {
            var sc = Scope.init(testing.allocator, s);
            defer sc.deinit();
            const p = cuda.Prepared{
                .q = try draw(&sc, 1, &.{ 1, t, h, 128 }, 0.01),
                .k = try draw(&sc, 2, &.{ 1, t, h, 3, 128 }, 0.08),
                .v = try draw(&sc, 3, &.{ 1, t, h, 3, 64 }, 0.5),
                .decay = try sc.sigmoid(try draw(&sc, 4, &.{ 1, t, h }, 1)),
                .beta = try sc.sigmoid(try draw(&sc, 5, &.{ 1, t, h, 3 }, 1)),
                .history = .{},
            };
            const state = try draw(&sc, 6, &.{ 1, h, 64, 128 }, 0.5);
            const got = try cuda.recur(&sc, p, state, true);
            const ref = try kernels.gdpHouseholderPrefill(&sc, p.q, p.k, p.v, p.decay, p.beta, state);
            try exact(got.y, ref.y);
            try exact(got.state, ref.state);
            try checkSequence(&sc, p, state, got.state_seq);
        }
    }
}

fn weights(sc: *Scope, l: cuda.Layout) !GdpWeights {
    return .{
        .conv_w_f32 = try draw(sc, 7, &.{ l.channels(), l.taps, 1 }, 0.4),
        .exp_a = try sc.addS(try draw(sc, 8, &.{l.heads}, 0.1), 1),
        .dt_bias = try draw(sc, 9, &.{l.heads}, 20),
        .o_norm_f32 = try draw(sc, 10, &.{ 1, 1, l.heads, l.dv }, 1),
    };
}

fn checkPacked(sc: *Scope, l: cuda.Layout, t: c_int, floor: ?f32) !void {
    const h = l.heads;
    const c = l.channels();
    const d = c + h * l.dv;
    const end = d + h * (1 + l.terms);
    const w = try weights(sc, l);
    const projected = try sc.astype(try draw(sc, 11, &.{ 1, t, end }, 0.5), .bfloat16);
    const history = try sc.astype(try draw(sc, 12, &.{ 1, l.taps - 1, c }, 0.5), .bfloat16);
    const state = try draw(sc, 13, &.{ 1, h, l.dv, l.dk }, 0.5);
    try testing.expectEqual(l, cuda.layoutOf(projected, &w) orelse return error.KernelDeclined);
    const conv = try kernels.gdpConvSiluL2(sc, history, projected, w.conv_w_f32, h, l.dk, l.dv, l.terms);
    const decay = try sc.slice(projected, 2, d, d + h);
    const beta = try sc.slice(projected, 2, d + h, end);
    const gates = try gdp.gatesF32(sc, decay, beta, w.exp_a, w.dt_bias, floor, h, l.terms);
    const pre = try cuda.prepare(sc, l, projected, history, &w, floor, false);
    try exact(pre.q, conv.q_hat);
    try exact(pre.k, conv.k_hat);
    try exact(pre.v, conv.v_act);
    try exact(pre.history, conv.new_conv);
    try exact(pre.decay, gates.decay);
    try exact(pre.beta, gates.beta);

    const ref = try kernels.gdpHouseholderPrefill(sc, conv.q_hat, conv.k_hat, conv.v_act, gates.decay, gates.beta, state);
    const flat = try kernels.rmsNormGatedPostStrided(sc, ref.y, projected, c, w.o_norm_f32, 1e-5, .bfloat16);
    for ([_]bool{ false, true }) |capture| {
        const got = try cuda.update(sc, l, projected, history, state, &w, floor, 1e-5, capture);
        try exact(got.flat, flat);
        try exact(got.state, ref.state);
        try exact(got.tail, conv.new_conv);
        if (!capture) {
            try testing.expect(got.raw.ctx == null and got.seq.ctx == null);
            continue;
        }
        try exact(got.raw, try sc.concat(&.{ history, try sc.slice(projected, 2, 0, c) }, 1));
        try checkSequence(sc, pre, state, got.seq);
    }
}

test "nemochonk CUDA: packed GDP uses head-major rows, F32 convolution and raw rollback history" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for (heads) |h| {
        for ([_]c_int{ 1, 4, 17 }) |t| {
            for ([_]?f32{ null, -5 }) |floor| {
                var sc = Scope.init(testing.allocator, s);
                defer sc.deinit();
                try checkPacked(&sc, .{ .heads = h, .dk = 128, .dv = 64, .terms = 3, .taps = 4 }, t, floor);
            }
        }
    }
}

const small = cuda.Layout{ .heads = 2, .dk = 64, .dv = 32, .terms = 2, .taps = 3 };

test "nemochonk CUDA: GDP takes its term count and widths from the packed input" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    try checkPacked(&sc, small, 2, null);
    const w = try weights(&sc, small);
    const truncated = try sc.zeros(&.{ 1, 2, 581 }, .bfloat16);
    try testing.expect(cuda.layoutOf(truncated, &w) == null);
    for ([_]cuda.Layout{
        .{ .heads = 2, .dk = 96, .dv = 32, .terms = 2, .taps = 3 },
        .{ .heads = 2, .dk = 64, .dv = 48, .terms = 2, .taps = 3 },
        .{ .heads = 2, .dk = 64, .dv = 32, .terms = 9, .taps = 3 },
        .{ .heads = 2, .dk = 64, .dv = 32, .terms = 2, .taps = 17 },
    }) |bad| {
        const invalid = try weights(&sc, bad);
        const cols = bad.channels() + bad.heads * (bad.dv + 1 + bad.terms);
        try testing.expect(cuda.layoutOf(try sc.zeros(&.{ 1, 1, cols }, .bfloat16), &invalid) == null);
    }
    const wide = cuda.Layout{ .heads = 2, .dk = 128, .dv = 96, .terms = 1, .taps = 2 };
    try checkPacked(&sc, wide, 1, -5);
    try checkPacked(&sc, wide, 65, null);
    try checkPacked(&sc, .{ .heads = 2, .dk = 128, .dv = 64, .terms = 8, .taps = 16 }, 4, -5);
    try checkPacked(&sc, small, 5, null);
    try checkPacked(&sc, .{ .heads = 2, .dk = 64, .dv = 128, .terms = 8, .taps = 16 }, 5, null);
}

test "nemochonk CUDA: a mismatched second GDP state falls back before either slot advances" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const cfg = Config{ .gdp_num_heads = 2, .gdp_qk_head_dim = 64, .gdp_v_head_dim = 32, .gdp_num_householder = 2, .gdp_conv_kernel = 3 };
    var w = try weights(&sc, small);
    w.in_proj.w = try sc.astype(try draw(&sc, 14, &.{ 16, 582 }, 0.25), .bfloat16);
    w.wo.w = try sc.astype(try draw(&sc, 15, &.{ 64, 16 }, 0.25), .bfloat16);
    const x = try sc.astype(try draw(&sc, 16, &.{ 2, 2, 16 }, 1), .bfloat16);
    const shared = try draw(&sc, 17, &.{ 1, 1, 32, 64 }, 0.25);
    var slots: [4]cache.TestCache = undefined;
    var count: usize = 0;
    defer for (slots[0..count]) |*slot| slot.deinit();
    for (&slots, 0..) |*slot, i| {
        slot.* = try cache.TestCache.init(testing.allocator, 1);
        count += 1;
        if (i % 2 == 1) try testing.expect(cache.ops.set_state(slot.handle(), 0, .ssm, .{ .ctx = shared.ctx }).isOk());
    }
    // A flat per-head weight forces the same composed math even with valid caches.
    var composed = w;
    composed.o_norm_f32 = try sc.reshape(w.o_norm_f32, &.{64});
    var parts: [2]Array = undefined;
    const control = [_]abi.Handle{ slots[0].handle(), slots[1].handle() };
    const candidate = [_]abi.Handle{ slots[2].handle(), slots[3].handle() };
    const projected = try sc.reshape(try w.in_proj.forward(&sc, x), &.{ 1, 4, 582 });
    try testing.expect(try cuda.forward(&sc, &cfg, &w, projected, &cache.ops, &candidate, 0, true, &parts, 2) == null);
    try testing.expect(slots[2].layers[0].conv.ctx == null and slots[2].layers[0].ssm.ctx == null);

    // Broadcasting restores the full state shape. The second call can use CUDA.
    for (0..2) |_| {
        const ref = try gdp.forward(&sc, &cfg, &composed, x, &cache.ops, &control, 0, true, &parts, false);
        const got = try gdp.forward(&sc, &cfg, &w, x, &cache.ops, &candidate, 0, true, &parts, false);
        try exact(got, ref);
        for (slots[0..2], slots[2..]) |want, actual| {
            inline for (.{ "conv", "ssm", "conv_input", "state_seq" }) |field| {
                try exact(@field(actual.layers[0], field), @field(want.layers[0], field));
            }
        }
    }
}
