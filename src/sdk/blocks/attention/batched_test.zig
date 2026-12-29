//! `batched.zig`'s tests, out of its import graph: a plugin unit that reaches `batched.zig` never compiles them.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const ops = @import("../../../mlx/ops.zig");
const testRandWeightBf16 = @import("../../testing/parity.zig").testRandWeightBf16;
const DenseKVView = @import("kv_view.zig").DenseKVView;
const Transformer = @import("../../../engines/mlx/transformer.zig").Transformer;
const batched = @import("batched.zig");
const slot_reads = @import("../../bases/blocks/slot_reads.zig");
const KVCache = @import("../../../engines/mlx/kv/cache.zig").KVCache;
const KVQuantConfig = @import("kv_quant.zig").KVQuantConfig;
const verify_projection = @import("../linear/verify_projection.zig");

fn maxAbsDiff(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(af);
    try mlx.check(mlx.mlx_astype(&af, a, .float32, s));
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, b, .float32, s));
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, af, bf, s));
    var mag = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mag);
    try mlx.check(mlx.mlx_abs(&mag, diff, s));
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, mag, false, s));
    try mlx.check(mlx.mlx_array_eval(mx));
    var worst: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&worst, mx));
    return worst;
}

fn randTyped(rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const bf = try testRandWeightBf16(rnd, shape, s);
    if (dt == .bfloat16) return bf;
    defer _ = mlx.mlx_array_free(bf);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, bf, dt, s));
    return out;
}

fn serialSdpaRef(s: mlx.mlx_stream, q: mlx.mlx_array, views: []const DenseKVView, seq: c_int, scale: f32) !mlx.mlx_array {
    const none = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none);
    var outs: [32]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (outs[0..n]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    const qs = mlx.getShape(q);
    const mode: [:0]const u8 = if (seq > 1) "causal" else "";
    for (views, 0..) |dv, i| {
        const ic: c_int = @intCast(i);
        var qi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qi);
        try mlx.check(mlx.mlx_slice(&qi, q, &[_]c_int{ ic, 0, 0, 0 }, 4, &[_]c_int{ ic + 1, qs[1], qs[2], qs[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, qi, dv.k, dv.v, scale, mode.ptr, none, .{ .ctx = null }, false, s));
        outs[n] = o;
        n += 1;
    }
    const vec = mlx.mlx_vector_array_new_data(&outs, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, s));
    return joined;
}

test "batched decode mask at verify width: row j of slot n sees its own causal prefix only" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const t = std.testing;
    var xfm: Transformer = undefined;
    xfm.rht = null;
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;
    // Two slots, three verify rows each; kv_len is the length AFTER the rows were appended.
    const kv_lens = [_]i32{ 5, 8 };
    const mask = try xfm.buildBatchedDecodeMask(&kv_lens, 8, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(mask);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, mask, .float32, xfm.s));
    try mlx.check(mlx.mlx_array_eval(f));
    const d = mlx.mlx_array_data_float32(f) orelse return error.MlxArrayDataNull;
    const sh = mlx.getShape(f);
    try t.expectEqual(@as(c_int, 2), sh[0]);
    try t.expectEqual(@as(c_int, 3), sh[2]);
    try t.expectEqual(@as(c_int, 8), sh[3]);
    for (0..2) |n| for (0..3) |j| for (0..8) |pos| {
        const visible = @as(i32, @intCast(pos)) < kv_lens[n] - 3 + 1 + @as(i32, @intCast(j));
        const v = d[(n * 3 + j) * 8 + pos];
        if (visible) try t.expectEqual(@as(f32, 0.0), v) else try t.expect(v == -std.math.inf(f32));
    };
}

test "per-slot batched attention equals the stacked arm on skewed slot lengths" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const t = std.testing;
    var xfm: Transformer = undefined;
    xfm.rht = null;
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x51075);
    const rnd = prng.random();
    const lens = [_]c_int{ 37, 1500 };
    var views: [2]DenseKVView = undefined;
    var made: usize = 0;
    defer for (views[0..made]) |dv| {
        _ = mlx.mlx_array_free(dv.k);
        _ = mlx.mlx_array_free(dv.v);
    };
    for (lens, 0..) |len, i| {
        views[i] = .{
            .k = try testRandWeightBf16(rnd, &[_]c_int{ 1, 4, len, 256 }, xfm.s),
            .v = try testRandWeightBf16(rnd, &[_]c_int{ 1, 4, len, 256 }, xfm.s),
            .owned = false,
        };
        made += 1;
    }
    for ([_]c_int{ 1, 4 }) |seq| {
        const q = try testRandWeightBf16(rnd, &[_]c_int{ 2, 24, seq, 256 }, xfm.s);
        defer _ = mlx.mlx_array_free(q);
        const stacked = try xfm.stackedBatchedAttn(q, &views, seq, 0.0625, .{ .ctx = null });
        defer _ = mlx.mlx_array_free(stacked);
        const fused = [_]bool{ false, false };
        const per_slot = try xfm.perSlotBatchedAttn(q, &views, &fused, seq, 0.0625);
        defer _ = mlx.mlx_array_free(per_slot);
        try t.expectEqualSlices(c_int, mlx.getShape(stacked), mlx.getShape(per_slot));
        const worst = try maxAbsDiff(stacked, per_slot, xfm.s);
        // Values are U(-0.5, 0.5) averages; two kernels agree to bf16 rounding.
        try t.expect(worst < 5e-3);
    }
}

test "batched decode mask is built in the query dtype: an f16 batch attends through it" {
    // A bf16 mask against f16 queries is an MLX error mid-generation (sdpa
    // requires the mask to promote to the output dtype).
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var xfm: Transformer = undefined;
    xfm.rht = null;
    xfm.s = mlx.gpuStream();
    const kv_lens = [_]i32{ 5, 8 };
    const mask = try xfm.buildBatchedDecodeMask(&kv_lens, 8, 3, .float16);
    defer _ = mlx.mlx_array_free(mask);
    try std.testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(mask));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var kv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv);
    try mlx.check(mlx.mlx_ones(&q, &[_]c_int{ 2, 4, 3, 64 }, 4, .float16, xfm.s));
    try mlx.check(mlx.mlx_ones(&kv, &[_]c_int{ 2, 2, 8, 64 }, 4, .float16, xfm.s));
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, kv, kv, 0.125, "array", mask, .{ .ctx = null }, false, xfm.s));
    try mlx.check(mlx.mlx_array_eval(out));
    try std.testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(out));
}

fn buildAffineTailViews(
    alloc: std.mem.Allocator,
    rnd: std.Random,
    s: mlx.mlx_stream,
    hkv: c_int,
    d: c_int,
    dt: mlx.mlx_dtype,
    bits: u8,
    lens: []const usize,
    caches: []KVCache,
    views: []DenseKVView,
) !usize {
    var built: usize = 0;
    errdefer for (caches[0..built]) |*c| c.deinit();
    var v_made: usize = 0;
    errdefer for (views[0..v_made]) |*dv| dv.deinit();
    for (lens, 0..) |len, i| {
        caches[i] = try KVCache.initWithConfig(alloc, 1, KVQuantConfig.affine(bits));
        built += 1;
        const kp = try randTyped(rnd, &[_]c_int{ 1, hkv, @intCast(len), d }, dt, s);
        defer _ = mlx.mlx_array_free(kp);
        const vp = try randTyped(rnd, &[_]c_int{ 1, hkv, @intCast(len), d }, dt, s);
        defer _ = mlx.mlx_array_free(vp);
        var dv0 = try caches[i].update(0, kp, vp, s, 0);
        dv0.deinit();

        const k1 = try randTyped(rnd, &[_]c_int{ 1, hkv, 1, d }, dt, s);
        defer _ = mlx.mlx_array_free(k1);
        const v1 = try randTyped(rnd, &[_]c_int{ 1, hkv, 1, d }, dt, s);
        defer _ = mlx.mlx_array_free(v1);
        var dv1 = try caches[i].update(0, k1, v1, s, 0);
        dv1.deinit();
        views[i] = try caches[i].denseView(0, s);
        v_made += 1;
        try std.testing.expect(views[i].has_quant_triple);
        try std.testing.expect(views[i].kv_cap > mlx.getShape(views[i].k)[2]);
    }
    return v_made;
}

test "batched descriptor quantized attention: affine 4-bit and 8-bit KV matches serial SDPA on skewed lengths" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved_gen = device.device_gen_override;
    const saved_arch = verify_projection.arch_override;
    device.device_gen_override = .{ .gen = 17, .phone = false };
    verify_projection.arch_override = "applegpu_g17d";
    defer {
        device.device_gen_override = saved_gen;
        verify_projection.arch_override = saved_arch;
    }
    var prng = std.Random.DefaultPrng.init(0xAF48);
    const rnd = prng.random();
    const lens = [_]usize{ 128, 2048, 3072, 4096, 256, 2560 };

    const Cases = [_]struct { bits: u8, dt: mlx.mlx_dtype, hq: c_int, hkv: c_int, d: c_int, tol: f32 }{
        .{ .bits = 8, .dt = .bfloat16, .hq = 12, .hkv = 2, .d = 256, .tol = 5e-3 },
        .{ .bits = 4, .dt = .bfloat16, .hq = 12, .hkv = 2, .d = 256, .tol = 5e-3 },
        .{ .bits = 8, .dt = .float16, .hq = 16, .hkv = 4, .d = 128, .tol = 2e-3 },
    };
    for (Cases) |cfg| {
        var caches: [6]KVCache = undefined;
        var views: [6]DenseKVView = undefined;
        const n = try buildAffineTailViews(t.allocator, rnd, s, cfg.hkv, cfg.d, cfg.dt, cfg.bits, &lens, &caches, &views);
        defer for (views[0..n]) |*dv| dv.deinit();
        defer for (caches[0..n]) |*c| c.deinit();

        const q = try randTyped(rnd, &[_]c_int{ 6, cfg.hq, 1, cfg.d }, cfg.dt, s);
        defer _ = mlx.mlx_array_free(q);
        const packed_reads: [6]bool = @splat(true);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.d)));

        // Declines cleanly on kv_cap == 0, packed_reads=false, or seq_len > 1.
        const saved_cap = views[0].kv_cap;
        views[0].kv_cap = 0;
        try t.expect((try batched.descBatchedAttn(s, q, &views, &packed_reads, 1, scale)) == null);
        views[0].kv_cap = saved_cap;

        const unfused: [6]bool = @splat(false);
        try t.expect((try batched.descBatchedAttn(s, q, &views, &unfused, 1, scale)) == null);

        const q2 = try randTyped(rnd, &[_]c_int{ 6, cfg.hq, 2, cfg.d }, cfg.dt, s);
        defer _ = mlx.mlx_array_free(q2);
        try t.expect((try batched.descBatchedAttn(s, q2, &views, &packed_reads, 2, scale)) == null);

        const got = (try batched.descBatchedAttn(s, q, &views, &packed_reads, 1, scale)) orelse return error.ExpectedDescQuantAttn;
        defer _ = mlx.mlx_array_free(got);
        const ref = try serialSdpaRef(s, q, &views, 1, scale);
        defer _ = mlx.mlx_array_free(ref);
        try t.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
        try t.expect((try maxAbsDiff(ref, got, s)) < cfg.tol);
    }
}

test "batched descriptor quantized attention: multi-chunk c=2,4,8,12,16 matches serial SDPA and shared perSlot helpers" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved_gen = device.device_gen_override;
    const saved_arch = verify_projection.arch_override;
    device.device_gen_override = .{ .gen = 17, .phone = false };
    verify_projection.arch_override = "applegpu_g17d";
    defer {
        device.device_gen_override = saved_gen;
        verify_projection.arch_override = saved_arch;
    }
    var prng = std.Random.DefaultPrng.init(0xC0CA8);
    const rnd = prng.random();
    const hq: c_int = 16;
    const hkv: c_int = 8;
    const d: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const lens = [_]usize{ 2048, 256, 2560, 512, 3072, 128, 2240, 1024, 2400, 384, 2800, 768, 2176, 640, 3584, 1536 };

    var caches: [16]KVCache = undefined;
    var views: [16]DenseKVView = undefined;
    const n = try buildAffineTailViews(t.allocator, rnd, s, hkv, d, .bfloat16, 8, &lens, &caches, &views);
    defer for (views[0..n]) |*dv| dv.deinit();
    defer for (caches[0..n]) |*c| c.deinit();
    const packed_reads: [16]bool = @splat(true);

    for ([_]usize{ 2, 4, 8, 12, 16 }) |c| {
        const q = try randTyped(rnd, &[_]c_int{ @intCast(c), hq, 1, d }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(q);
        const got = (try batched.descBatchedAttn(s, q, views[0..c], packed_reads[0..c], 1, scale)) orelse return error.ExpectedDescQuantAttn;
        defer _ = mlx.mlx_array_free(got);
        const ref = try serialSdpaRef(s, q, views[0..c], 1, scale);
        defer _ = mlx.mlx_array_free(ref);
        try t.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
        try t.expect((try maxAbsDiff(ref, got, s)) < 5e-3);
    }

    const q17 = try randTyped(rnd, &[_]c_int{ 17, hq, 1, d }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q17);
    var views17: [17]DenseKVView = undefined;
    @memcpy(views17[0..16], &views);
    views17[16] = views[0];
    const reads17: [17]bool = @splat(true);
    try t.expect((try batched.descBatchedAttn(s, q17, &views17, &reads17, 1, scale)) == null);

    const q4 = try randTyped(rnd, &[_]c_int{ 4, hq, 1, d }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q4);
    var xfm: Transformer = undefined;
    xfm.rht = null;
    xfm.s = s;
    xfm.allocator = t.allocator;
    const eng_out = try xfm.perSlotBatchedAttn(q4, views[0..4], packed_reads[0..4], 1, scale);
    defer _ = mlx.mlx_array_free(eng_out);
    var g = ops.Graph.init(t.allocator, s);
    defer g.deinit();
    const sdk_arr = try slot_reads.perSlot(&g, .{ .ctx = q4.ctx }, views[0..4], packed_reads[0..4], 1, scale);
    try t.expectEqual(@as(f32, 0.0), try maxAbsDiff(eng_out, .{ .ctx = sdk_arr.ctx }, s));
}

test "batched descriptor quantized attention: gated to M5 Max and Ultra (declines gen 15, 16, 18, phone, and applegpu_g17g)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved_gen = device.device_gen_override;
    const saved_arch = verify_projection.arch_override;
    defer {
        device.device_gen_override = saved_gen;
        verify_projection.arch_override = saved_arch;
    }
    var prng = std.Random.DefaultPrng.init(0x6E417);
    const rnd = prng.random();
    const hq: c_int = 8;
    const hkv: c_int = 2;
    const d: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const lens = [_]usize{ 2048, 2048 };

    var caches: [2]KVCache = undefined;
    var views: [2]DenseKVView = undefined;
    const n = try buildAffineTailViews(t.allocator, rnd, s, hkv, d, .bfloat16, 8, &lens, &caches, &views);
    defer for (views[0..n]) |*dv| dv.deinit();
    defer for (caches[0..n]) |*c| c.deinit();

    const q = try randTyped(rnd, &[_]c_int{ 2, hq, 1, d }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q);
    const packed_reads = [_]bool{ true, true };

    for ([_]struct { g: device.DeviceGen, arch: []const u8 }{
        .{ .g = .{ .gen = 15, .phone = false }, .arch = "applegpu_g17d" },
        .{ .g = .{ .gen = 16, .phone = false }, .arch = "applegpu_g17d" },
        .{ .g = .{ .gen = 18, .phone = false }, .arch = "applegpu_g17d" },
        .{ .g = .{ .gen = 17, .phone = true }, .arch = "applegpu_g17d" },
        .{ .g = .{ .gen = 17, .phone = false }, .arch = "applegpu_g17g" },
    }) |case| {
        device.device_gen_override = case.g;
        verify_projection.arch_override = case.arch;
        try t.expect((try batched.descBatchedAttn(s, q, &views, &packed_reads, 1, scale)) == null);
    }

    device.device_gen_override = .{ .gen = 17, .phone = false };
    verify_projection.arch_override = "applegpu_g17d";
    var caches64: [2]KVCache = undefined;
    var views64: [2]DenseKVView = undefined;
    const n64 = try buildAffineTailViews(t.allocator, rnd, s, hkv, 64, .bfloat16, 8, &lens, &caches64, &views64);
    defer for (views64[0..n64]) |*dv| dv.deinit();
    defer for (caches64[0..n64]) |*c| c.deinit();
    const q64 = try randTyped(rnd, &[_]c_int{ 2, hq, 1, 64 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q64);
    try t.expect((try batched.descBatchedAttn(s, q64, &views64, &packed_reads, 1, 1.0 / @sqrt(@as(f32, 64.0)))) == null);

    for ([_][]const u8{ "applegpu_g17d", "applegpu_g17s" }) |arch| {
        verify_projection.arch_override = arch;
        const got = (try batched.descBatchedAttn(s, q, &views, &packed_reads, 1, scale)) orelse return error.ExpectedDescQuantAttn;
        _ = mlx.mlx_array_free(got);
    }
}

test "batched descriptor quantized attention: declines kv_len > 32768" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved_gen = device.device_gen_override;
    const saved_arch = verify_projection.arch_override;
    device.device_gen_override = .{ .gen = 17, .phone = false };
    verify_projection.arch_override = "applegpu_g17d";
    defer {
        device.device_gen_override = saved_gen;
        verify_projection.arch_override = saved_arch;
    }
    var prng = std.Random.DefaultPrng.init(0x32769);
    const rnd = prng.random();
    const d: c_int = 128;
    const lens = [_]usize{ 32768, 128 };
    var caches: [2]KVCache = undefined;
    var views: [2]DenseKVView = undefined;
    const n = try buildAffineTailViews(t.allocator, rnd, s, 1, d, .bfloat16, 4, &lens, &caches, &views);
    defer for (views[0..n]) |*dv| dv.deinit();
    defer for (caches[0..n]) |*c| c.deinit();
    const q = try randTyped(rnd, &[_]c_int{ 2, 1, 1, d }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q);
    const packed_reads = [_]bool{ true, true };
    try t.expect((try batched.descBatchedAttn(s, q, &views, &packed_reads, 1, 1.0 / @sqrt(@as(f32, @floatFromInt(d))))) == null);
}
