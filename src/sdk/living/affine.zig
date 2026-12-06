//! Host-side MLX affine quantization/dequantization for Living Weights pockets.
//! Supports 4-bit and 8-bit codes packed into u32 words with BF16 or F16 scales/biases.
//!
//! Ported from TensorFold (Apache-2.0): zig/src/living/affine.zig

const std = @import("std");
pub const Quant = struct {
    bits: u8,
    group: usize,

    pub fn perWord(q: Quant) usize {
        return 32 / @as(usize, q.bits);
    }
};

pub const Float16Kind = enum { bf16, f16 };

pub fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Nearest bf16, ties to even; NaN stays NaN.
pub fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn f32FromHalf(bits: u16, kind: Float16Kind) f32 {
    return switch (kind) {
        .bf16 => f32FromBf16(bits),
        .f16 => @floatCast(@as(f16, @bitCast(bits))),
    };
}

pub fn halfFromF32(x: f32, kind: Float16Kind) u16 {
    return switch (kind) {
        .bf16 => bf16FromF32(x),
        .f16 => @bitCast(@as(f16, @floatCast(x))),
    };
}

pub fn wordsOf(q: Quant, n: usize) usize {
    return n * @as(usize, q.bits) / 32;
}

/// Dequantize affine codes (`scale * code + bias`) into `out`.
pub fn dequantize(q: Quant, kind: Float16Kind, words: []align(1) const u32, scales: []align(1) const u16, biases: []align(1) const u16, out: []f32) void {
    const per = q.perWord();
    const mask: u32 = (@as(u32, 1) << @intCast(q.bits)) - 1;
    for (out, 0..) |*o, i| {
        const shift: u5 = @intCast(@as(usize, q.bits) * (i % per));
        const c: u32 = (words[i / per] >> shift) & mask;
        const g = i / q.group;
        o.* = f32FromHalf(scales[g], kind) * @as(f32, @floatFromInt(c)) + f32FromHalf(biases[g], kind);
    }
}

/// Quantize `values` into affine `words`, `scales`, `biases` (group min -> bias, range/top -> scale).
pub fn quantize(q: Quant, kind: Float16Kind, values: []const f32, words: []align(1) u32, scales: []align(1) u16, biases: []align(1) u16) void {
    encode(q, kind, values, words, scales, biases, false);
}

/// Quantize with fixed endpoint codes so a subsequent ordinary quantize is a fixed point.
pub fn quantizeFixed(q: Quant, kind: Float16Kind, values: []const f32, words: []align(1) u32, scales: []align(1) u16, biases: []align(1) u16) void {
    encode(q, kind, values, words, scales, biases, true);
}

fn encode(q: Quant, kind: Float16Kind, values: []const f32, words: []align(1) u32, scales: []align(1) u16, biases: []align(1) u16, fixed: bool) void {
    const per = q.perWord();
    const top_u32: u32 = (@as(u32, 1) << @intCast(q.bits)) - 1;
    const top: f32 = @floatFromInt(top_u32);
    @memset(words, 0);
    const num_groups = values.len / q.group;
    for (0..num_groups) |g| {
        const v = values[g * q.group ..][0..q.group];
        const lo = std.mem.min(f32, v);
        const hi = std.mem.max(f32, v);
        biases[g] = halfFromF32(lo, kind);
        if (fixed and f32FromHalf(biases[g], kind) == 0) biases[g] = 0;
        const b = f32FromHalf(biases[g], kind);
        const range = if (fixed) (if (lo == hi) 0 else @max(hi - b, 0)) else hi - lo;
        scales[g] = halfFromF32(range / top, kind);
        const s = f32FromHalf(scales[g], kind);
        for (v, g * q.group..) |x, i| {
            const invalid = fixed and (!std.math.isFinite(s) or !std.math.isFinite(b));
            const c: u32 = if (s == 0 or invalid or (fixed and x == lo))
                0
            else if (fixed and x == hi)
                top_u32
            else
                @intFromFloat(std.math.clamp(@round((x - b) / s), 0, top));
            const shift: u5 = @intCast(@as(usize, q.bits) * (i % per));
            words[i / per] |= c << shift;
        }
    }
}

test "affine 4-bit bf16 round-trip lands within half a step and is a fixed point" {
    const q: Quant = .{ .bits = 4, .group = 64 };
    var values: [128]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.12;
    @memset(values[64..], -0.05);

    var words: [16]u32 = undefined;
    var scales: [2]u16 = undefined;
    var biases: [2]u16 = undefined;
    quantize(q, .bf16, &values, &words, &scales, &biases);

    var back: [128]f32 = undefined;
    dequantize(q, .bf16, &words, &scales, &biases, &back);
    for (values, back, 0..) |v, b, i| {
        try std.testing.expect(@abs(v - b) <= f32FromBf16(scales[i / 64]) * 0.51 + 1e-3);
    }

    var words2: [16]u32 = undefined;
    var scales2: [2]u16 = undefined;
    var biases2: [2]u16 = undefined;
    quantize(q, .bf16, &back, &words2, &scales2, &biases2);
    var back2: [128]f32 = undefined;
    dequantize(q, .bf16, &words2, &scales2, &biases2, &back2);
    for (back, back2) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-6);
}

test "affine 4-bit f16 round-trip" {
    const q: Quant = .{ .bits = 4, .group = 32 };
    var values: [32]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 15.0) * 0.02;
    var words: [4]u32 = undefined;
    var scales: [1]u16 = undefined;
    var biases: [1]u16 = undefined;
    quantize(q, .f16, &values, &words, &scales, &biases);
    var back: [32]f32 = undefined;
    dequantize(q, .f16, &words, &scales, &biases, &back);
    for (values, back) |v, b| try std.testing.expect(@abs(v - b) <= f32FromHalf(scales[0], .f16) * 0.51 + 1e-3);
}
