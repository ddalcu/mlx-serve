//! Dynamic E4M3FN host oracle. Each scale row covers 128 outputs and uses one F32 scale per 128 inputs.
const std = @import("std");
const plan = @import("fp8_block128_gemv.zig");
const t = std.testing;

/// Storage diagnostic. Expert boundaries coincide with scale rows because N is a multiple of 128.
pub fn dequantize(g: plan.Grid, codes: []const u8, sw: []const f32, out: []f32) !void {
    const e = g.experts orelse 1;
    if (g.n <= 0 or g.k <= 0 or e <= 0 or @rem(g.n, 128) != 0 or @rem(g.k, 128) != 0) return error.Fp8Shape;
    const k: usize = @intCast(g.k);
    if (codes.len != out.len or codes.len % k != 0 or codes.len / k != @as(usize, @intCast(g.n)) * @as(usize, @intCast(e)) or sw.len != codes.len / (128 * 128)) return error.Fp8Shape;
    try validate(codes, sw);
    for (codes, out, 0..) |v, *y, i| y.* = decode(v) * sw[(i / k / 128) * (k / 128) + i % k / 128];
}

pub fn validate(w: []const u8, scales: []const f32) !void {
    for (w) |c| if (c & 127 == 127) return error.NonFiniteFp8Code;
    for (scales) |s| if (!std.math.isFinite(s)) return error.NonFiniteFp8Scale;
}

pub fn decode(c: u8) f32 {
    if (c & 127 == 127) return std.math.nan(f32);
    const e = (c >> 3) & 15;
    const m: f32 = @floatFromInt((c & 7) + @as(u8, if (e == 0) 0 else 8));
    const v = m * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(e -| 1))) / 512;
    return if (c & 128 == 0) v else -v;
}

/// Nearest representable magnitude, ties to even. Finite inputs only.
pub fn encode(v: f32) u8 {
    var lo: u8 = 0;
    var hi: u8 = 126;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (decode(mid) < @abs(v)) lo = mid else hi = mid;
    }
    const half = (decode(lo) + decode(hi)) * 0.5;
    const mag = if (@abs(v) > half or (@abs(v) == half and hi & 1 == 0)) hi else lo;
    return mag | if (std.math.signbit(v)) @as(u8, 128) else 0;
}

pub fn bf(v: f32) f32 {
    return plan.bf16ToF32(plan.f32ToBf16(v));
}

/// Flat BF16 rows of whole blocks. Scales are F32, without power-of-two rounding.
pub fn quantize(x: []const u16, q: []u8, sx: []f32) !void {
    if (x.len != q.len or x.len != sx.len * 128) return error.Fp8Shape;
    for (sx, 0..) |*s, b| {
        const block = x[b * 128 ..][0..128];
        var peak: f32 = 1e-10;
        for (block) |v| {
            if (v & 0x7f80 == 0x7f80) return error.NonFiniteActivation;
            peak = @max(peak, @abs(plan.bf16ToF32(v)));
        }
        s.* = peak / 448;
        for (block, q[b * 128 ..][0..128]) |v, *c| c.* = encode(plan.bf16ToF32(v) / s.*);
    }
}

/// One projection element before its BF16 cast. Pass the local K slice for a rank partial.
pub fn dot(q: []const u8, w: []const u8, sx: []const f32, sw: []const f32) f32 {
    var sum: f32 = 0;
    for (sx, sw, 0..) |x, s, b| {
        var lanes: [32]f32 = @splat(0);
        for (&lanes, 0..) |*a, l| {
            for (0..4) |j| {
                const i = 128 * b + l * 4 + j;
                a.* += decode(q[i]) * decode(w[i]);
            }
        }
        for ([_]usize{ 16, 8, 4, 2, 1 }) |off| {
            for (0..off) |i| lanes[i] += lanes[i + off];
        }
        sum += lanes[0] * x * s;
    }
    return sum;
}

pub fn dot64(q: []const u8, w: []const u8, sx: []const f32, sw: []const f32) struct { sum: f64, mag: f64 } {
    var sum: f64 = 0;
    var mag: f64 = 0;
    for (q, w, 0..) |a, c, i| {
        const v = @as(f64, decode(a)) * decode(c) * sx[i / 128] * sw[i / 128];
        sum += v;
        mag += @abs(v);
    }
    return .{ .sum = sum, .mag = mag };
}

/// F32 dequantized weights and the original BF16 input, without activation quantization.
pub fn diagnostic(x: []const u16, w: []const u8, sw: []const f32) f32 {
    var sum: f32 = 0;
    for (x, w, 0..) |v, c, i| sum += plan.bf16ToF32(v) * (decode(c) * sw[i / 128]);
    return sum;
}

pub fn swiglu(gate: f32, up: f32, limit: f32) f32 {
    const g = @min(bf(gate), limit);
    const u = std.math.clamp(bf(up), -limit, limit);
    return bf(bf(g / (1 + @exp(-g))) * u);
}

test "fp8 dynamic: storage, signed zero, subnormals, maximum and invalid pack bytes" {
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        if (c & 127 == 127) {
            try t.expectError(error.NonFiniteFp8Code, validate(&.{c}, &.{1}));
            continue;
        }
        try t.expectEqual(@as(u32, @bitCast(plan.decodeHalf(c) * 256)), @as(u32, @bitCast(decode(c))));
        try t.expectEqual(c, encode(decode(c)));
    }
    try t.expectEqual(@as(f32, 0x1p-9), decode(1));
    try t.expectEqual(@as(f32, -448), decode(0xfe));
    try t.expectError(error.NonFiniteFp8Scale, validate(&.{1}, &.{std.math.inf(f32)}));
    try t.expectError(error.NonFiniteFp8Scale, validate(&.{1}, &.{std.math.nan(f32)}));
    try t.expectEqual(@as(f32, 0.0017547607421875), bf(decode(9) * 0.1));
    try t.expect(bf(decode(9) * 0.1) != bf(decode(9) * bf(0.1)));
}

test "fp8 dynamic: per-row per-block scales, ties to even, zero floor and rejection" {
    var x: [384]u16 = @splat(0);
    for ([_]f32{ 448, -0.0, 1.0625, 1.1875, -0x1p-10, 0x3p-10 }, 0..) |v, i| x[i] = plan.f32ToBf16(v);
    x[128] = plan.f32ToBf16(-224);
    var q: [384]u8 = undefined;
    var sx: [3]f32 = undefined;
    try quantize(&x, &q, &sx);
    try t.expectEqualSlices(f32, &.{ 1, 0.5, @as(f32, 1e-10) / 448 }, &sx);
    try t.expectEqualSlices(u8, &.{ 126, 128, 56, 58, 128, 2 }, q[0..6]);
    try t.expectEqual(@as(u8, 254), q[128]);
    x[383] = 0x7fc0;
    try t.expectError(error.NonFiniteActivation, quantize(&x, &q, &sx));
}

test "fp8 dynamic: split and unsplit projections, F64 bound, dequant diagnostic and planted mistakes" {
    var r = std.Random.DefaultPrng.init(57);
    var x: [512]u16 = undefined;
    var w: [512]u8 = undefined;
    for (&x, &w) |*v, *c| {
        v.* = plan.f32ToBf16(r.random().floatNorm(f32));
        c.* = r.random().uintLessThan(u8, 127) | (r.random().int(u8) & 128);
    }
    var q: [512]u8 = undefined;
    var sx: [4]f32 = undefined;
    try quantize(&x, &q, &sx);
    const sw = [_]f32{ 0.1, 0.007, 0.5, 0.6 };
    const a = dot(q[0..256], w[0..256], sx[0..2], sw[0..2]);
    const b = dot(q[256..], w[256..], sx[2..], sw[2..]);
    const full = dot(&q, &w, &sx, &sw);
    const wide = dot64(&q, &w, &sx, &sw);
    const bound = 15 * 0x1p-24 * wide.mag;
    try t.expect(@abs(full - wide.sum) <= bound and @abs((a + b) - wide.sum) <= bound);
    try t.expect(@abs((a + a) - wide.sum) > bound);
    const swapped = [_]f32{ sw[0], sw[2], sw[1], sw[3] };
    try t.expect(@abs(dot(&q, &w, &sx, &swapped) - wide.sum) > bound);
    try t.expect(@abs(diagnostic(&x, &w, &sw) - wide.sum) > bound);
    try t.expectEqual(@as(f32, 100), swiglu(12, 13, 10));
    try t.expectEqual(@as(f32, -100), swiglu(12, -13, 10));
    try t.expect(swiglu(-12, 10, 10) != swiglu(-10, 10, 10));
}

test "fp8 dynamic: storage expands the F32 grid on both axes with contiguous experts" {
    const a = t.allocator;
    const codes = try a.alloc(u8, 2 * 256 * 256);
    defer a.free(codes);
    const out = try a.alloc(f32, codes.len);
    defer a.free(out);
    @memset(codes, 9);
    const sw = [_]f32{ 0.1, 0.2, 0.3, 0.4, 1, 2, 3, 4 };
    try dequantize(.{ .n = 256, .k = 256, .experts = 2 }, codes, &sw, out);
    for (sw, 0..) |s, i| {
        const last = (i / 2 * 128 + 127) * 256 + (i % 2 * 128 + 127);
        try t.expectEqual(@as(f32, 9.0 / 512.0) * s, out[last]);
    }
    try t.expectError(error.Fp8Shape, dequantize(.{ .n = 256, .k = 256 }, codes, &sw, out));
}
