//! GGUF block types that ARE an affine code: every group of weights (32; 64 for Q2_0) shares one (scale, bias) and
//! w = scale * q + bias for an unsigned q. Such a tensor moves into MLX's affine layout (`mx.quantize` packing) without
//! requantizing: the codes stay, only the scales round to bf16. The loader does it where `Arch.transcodes` says (Q8_0
//! only where the fused kernels are affine-keyed), so those tensors run on MLX's own affine kernels; every other type
//! keeps its ggml blocks. Q6_K is the one type REQUANTIZED into the layout (`layoutBits`): its scales cover 16 weights
//! and MLX's smallest group is 32, so each 32 take a fresh 8-bit code.
const std = @import("std");
const builtin = @import("builtin");
const quants = @import("quants.zig");
const GgmlType = quants.GgmlType;

/// The code width an MLX affine layout holds `ty` at, null when `ty` is not an affine code per group.
pub fn bitsOf(ty: GgmlType) ?u32 {
    return switch (ty) {
        .q2_0 => 2,
        .q4_0, .q4_1, .q4_k => 4,
        .q5_0, .q5_1, .q5_k => 5,
        .q8_0 => 8,
        else => null,
    };
}

/// The code width `ty` takes in an MLX affine layout: its own (`bitsOf`), or 8 for Q6_K, requantized per 32 weights
/// (two of its 6-bit sub-blocks) to within half an 8-bit step of ggml's decode.
pub fn layoutBits(ty: GgmlType) ?u32 {
    return bitsOf(ty) orelse if (ty == .q6_k) 8 else null;
}

/// Weights per scale and bias of `ty`'s affine layout.
pub fn groupOf(ty: GgmlType) usize {
    return if (ty == .q2_0) 64 else 32;
}

fn half(b: []const u8, off: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[off..][0..2], .little))));
}

const bit_mask16 = @Vector(16, u8){ 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };

/// Expands two bitmask bytes into 16 lanes of `0` or `16` (fifth bit of Q5_0/Q5_1 codes).
inline fn expandHighBits16(b0: u8, b1: u8) @Vector(16, u8) {
    const bytes: @Vector(16, u8) = .{ b0, b0, b0, b0, b0, b0, b0, b0, b1, b1, b1, b1, b1, b1, b1, b1 };
    return @select(u8, (bytes & bit_mask16) != @as(@Vector(16, u8), @splat(0)), @as(@Vector(16, u8), @splat(16)), @as(@Vector(16, u8), @splat(0)));
}

/// Unpacks 16 bytes of 4 packed 2-bit codes each (LSB first) into 64 unsigned `0..3` codes.
inline fn unpackQ2_0(src: *const [16]u8, dst: *[64]u8) void {
    const V16 = @Vector(16, u8);
    const v: V16 = src.*;
    const mask3: V16 = @splat(3);
    const p0 = v & mask3;
    const p1 = (v >> @splat(@as(u3, 2))) & mask3;
    const p2 = (v >> @splat(@as(u3, 4))) & mask3;
    const p3 = v >> @splat(@as(u3, 6));
    // Interleave (p0, p1) -> 32 bytes and (p2, p3) -> 32 bytes, then interleave 2-byte pairs.
    const zip_lo = [16]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1), 2, ~@as(i32, 2), 3, ~@as(i32, 3), 4, ~@as(i32, 4), 5, ~@as(i32, 5), 6, ~@as(i32, 6), 7, ~@as(i32, 7) };
    const zip_hi = [16]i32{ 8, ~@as(i32, 8), 9, ~@as(i32, 9), 10, ~@as(i32, 10), 11, ~@as(i32, 11), 12, ~@as(i32, 12), 13, ~@as(i32, 13), 14, ~@as(i32, 14), 15, ~@as(i32, 15) };
    const e01_lo = @shuffle(u8, p0, p1, zip_lo);
    const e01_hi = @shuffle(u8, p0, p1, zip_hi);
    const e23_lo = @shuffle(u8, p2, p3, zip_lo);
    const e23_hi = @shuffle(u8, p2, p3, zip_hi);
    const pair_lo = [16]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1), 2, 3, ~@as(i32, 2), ~@as(i32, 3), 4, 5, ~@as(i32, 4), ~@as(i32, 5), 6, 7, ~@as(i32, 6), ~@as(i32, 7) };
    const pair_hi = [16]i32{ 8, 9, ~@as(i32, 8), ~@as(i32, 9), 10, 11, ~@as(i32, 10), ~@as(i32, 11), 12, 13, ~@as(i32, 12), ~@as(i32, 13), 14, 15, ~@as(i32, 14), ~@as(i32, 15) };
    dst[0..16].* = @shuffle(u8, e01_lo, e23_lo, pair_lo);
    dst[16..32].* = @shuffle(u8, e01_lo, e23_lo, pair_hi);
    dst[32..48].* = @shuffle(u8, e01_hi, e23_hi, pair_lo);
    dst[48..64].* = @shuffle(u8, e01_hi, e23_hi, pair_hi);
}

/// One row of whole GGUF blocks (`src`) as codes `q[in]` and one scale and bias per `groupOf(ty)` weights.
pub fn decodeRow(ty: GgmlType, src: []const u8, q: []u8, scale: []f32, bias: []f32) void {
    const be = ty.blockElems();
    const bb = ty.blockBytes();
    std.debug.assert(src.len == q.len / be * bb and scale.len == q.len / groupOf(ty) and bias.len == scale.len);
    for (0..q.len / be) |i| {
        const b = src[i * bb ..][0..bb];
        const qs = q[i * be ..][0..be];
        const g = i * be / groupOf(ty);
        switch (ty) {
            .q2_0 => {
                const d = half(b, 0);
                unpackQ2_0(b[2..18], qs[0..64]);
                scale[g] = d;
                bias[g] = -d;
            },
            .q4_0, .q4_1 => {
                const d = half(b, 0);
                const at: usize = if (ty == .q4_0) 2 else 4;
                const v: @Vector(16, u8) = b[at..][0..16].*;
                qs[0..16].* = v & @as(@Vector(16, u8), @splat(0x0F));
                qs[16..32].* = v >> @splat(@as(u3, 4));
                scale[g] = d;
                bias[g] = if (ty == .q4_0) -8 * d else half(b, 2);
            },
            .q5_0, .q5_1 => {
                const d = half(b, 0);
                const at: usize = if (ty == .q5_0) 6 else 8;
                const v: @Vector(16, u8) = b[at..][0..16].*;
                const h_lo = expandHighBits16(b[at - 4], b[at - 3]);
                const h_hi = expandHighBits16(b[at - 2], b[at - 1]);
                qs[0..16].* = (v & @as(@Vector(16, u8), @splat(0x0F))) | h_lo;
                qs[16..32].* = (v >> @splat(@as(u3, 4))) | h_hi;
                scale[g] = d;
                bias[g] = if (ty == .q5_0) -16 * d else half(b, 2);
            },
            .q8_0 => {
                const d = half(b, 0);
                const v: @Vector(32, u8) = b[2..34].*;
                qs[0..32].* = v ^ @as(@Vector(32, u8), @splat(0x80)); // int8 q -> q + 128
                scale[g] = d;
                bias[g] = -128 * d;
            },
            .q4_k, .q5_k => {
                const five = ty == .q5_k;
                const d = half(b, 0);
                const min = half(b, 2);
                const scales = b[4..16];
                const qh_v: @Vector(32, u8) = if (five) b[16..48].* else @splat(0);
                const ql_all = if (five) b[48..176] else b[16..144];
                const zero32: @Vector(32, u8) = @splat(0);
                const sixteen32: @Vector(32, u8) = @splat(16);
                const mask0f: @Vector(32, u8) = @splat(0x0F);
                for (0..4) |j| {
                    const ql: @Vector(32, u8) = ql_all[32 * j ..][0..32].*;
                    inline for (0..2) |h| {
                        const sub = 2 * j + h;
                        const sm = scaleMinK4(sub, scales);
                        var codes: @Vector(32, u8) = if (h == 0) ql & mask0f else ql >> @splat(@as(u3, 4));
                        if (five) {
                            const hbit: @Vector(32, u8) = @splat(@as(u8, 1) << @intCast(sub));
                            codes |= @select(u8, (qh_v & hbit) != zero32, sixteen32, zero32);
                        }
                        qs[32 * sub ..][0..32].* = codes;
                        scale[g + sub] = d * sm[0];
                        bias[g + sub] = -min * sm[1];
                    }
                }
            },
            .q6_k => {
                var y: [256]f32 = undefined;
                quants.dequantize(.q6_k, b, &y) catch unreachable;
                for (0..8) |j| requant8(y[32 * j ..][0..32], qs[32 * j ..][0..32], &scale[g + j], &bias[g + j]);
            },
            else => unreachable,
        }
    }
}

/// 32 weights as one 8-bit affine group: `w` is within `scale / 2` of `scale * q + bias`, with a scale and bias that
/// are exact in bf16 (the layout stores them there), the bias at or below the smallest weight.
fn requant8(w: *const [32]f32, q: *[32]u8, scale: *f32, bias: *f32) void {
    const V8 = @Vector(8, f32);
    var lo_v: V8 = w[0..8].*;
    var hi_v: V8 = lo_v;
    inline for (1..4) |k| {
        const v: V8 = w[k * 8 ..][0..8].*;
        lo_v = @min(lo_v, v);
        hi_v = @max(hi_v, v);
    }
    const lo = @reduce(.Min, lo_v);
    const hi = @reduce(.Max, hi_v);
    var b = fromBf16(bf16(lo));
    if (b > lo) b = fromBf16(bf16Step(bf16(lo), false));
    var s = fromBf16(bf16((hi - b) / 255));
    if (b + 255 * s < hi) s = fromBf16(bf16Step(bf16((hi - b) / 255), true));
    if (s == 0) {
        @memset(q, 0);
    } else {
        const vb: V8 = @splat(b);
        const vs: V8 = @splat(s);
        const zero: V8 = @splat(0);
        const max255: V8 = @splat(255);
        inline for (0..4) |k| {
            const v: V8 = w[k * 8 ..][0..8].*;
            const r = @min(max255, @max(zero, @round((v - vb) / vs)));
            q[k * 8 ..][0..8].* = @as(@Vector(8, u8), @intFromFloat(r));
        }
    }
    scale.* = s;
    bias.* = b;
}

fn fromBf16(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

/// The next bf16 above (`up`) or below `u`.
fn bf16Step(u: u16, up: bool) u16 {
    const neg = u & 0x8000 != 0;
    if (u & 0x7FFF == 0) return if (up) 0x0001 else 0x8001;
    return if (neg == up) u - 1 else u + 1;
}

fn scaleMinK4(j: usize, q: []const u8) struct { f32, f32 } {
    const f = struct {
        fn of(v: u8) f32 {
            return @floatFromInt(v);
        }
    }.of;
    if (j < 4) return .{ f(q[j] & 63), f(q[j + 4] & 63) };
    return .{ f((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)), f((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) };
}

/// Codes packed as `mx.quantize` packs them: code i at bit i * bits of a little-endian u32 stream.
pub fn packCodes(bits: u32, q: []const u8, out: []u32) void {
    std.debug.assert(q.len * bits == out.len * 32);
    switch (bits) {
        8 => {
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(out), q);
            } else {
                for (out, 0..) |*w, i| w.* = std.mem.readInt(u32, q[4 * i ..][0..4], .little);
            }
            return;
        },
        4 => {
            const V16 = @Vector(16, u8);
            const even_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, ~@as(i32, 0), ~@as(i32, 2), ~@as(i32, 4), ~@as(i32, 6), ~@as(i32, 8), ~@as(i32, 10), ~@as(i32, 12), ~@as(i32, 14) };
            const odd_mask = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, ~@as(i32, 1), ~@as(i32, 3), ~@as(i32, 5), ~@as(i32, 7), ~@as(i32, 9), ~@as(i32, 11), ~@as(i32, 13), ~@as(i32, 15) };
            var w: usize = 0;
            if (comptime builtin.cpu.arch.endian() == .little) {
                while (w + 4 <= out.len) : (w += 4) {
                    const v0: V16 = q[w * 8 ..][0..16].*;
                    const v1: V16 = q[w * 8 + 16 ..][0..16].*;
                    const lo = @shuffle(u8, v0, v1, even_mask);
                    const hi = @shuffle(u8, v0, v1, odd_mask);
                    out[w..][0..4].* = @bitCast(lo | (hi << @splat(@as(u3, 4))));
                }
            }
            while (w < out.len) : (w += 1) {
                const s = q[w * 8 ..][0..8];
                const b = [4]u8{
                    s[0] | (s[1] << 4),
                    s[2] | (s[3] << 4),
                    s[4] | (s[5] << 4),
                    s[6] | (s[7] << 4),
                };
                out[w] = std.mem.readInt(u32, &b, .little);
            }
            return;
        },
        2 => {
            const V16 = @Vector(16, u8);
            const even_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, ~@as(i32, 0), ~@as(i32, 2), ~@as(i32, 4), ~@as(i32, 6), ~@as(i32, 8), ~@as(i32, 10), ~@as(i32, 12), ~@as(i32, 14) };
            const odd_mask = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, ~@as(i32, 1), ~@as(i32, 3), ~@as(i32, 5), ~@as(i32, 7), ~@as(i32, 9), ~@as(i32, 11), ~@as(i32, 13), ~@as(i32, 15) };
            var w: usize = 0;
            if (comptime builtin.cpu.arch.endian() == .little) {
                while (w + 4 <= out.len) : (w += 4) {
                    const base = w * 16;
                    const v0: V16 = q[base..][0..16].*;
                    const v1: V16 = q[base + 16 ..][0..16].*;
                    const v2: V16 = q[base + 32 ..][0..16].*;
                    const v3: V16 = q[base + 48 ..][0..16].*;
                    const p0 = @shuffle(u8, v0, v1, even_mask) | (@shuffle(u8, v0, v1, odd_mask) << @splat(@as(u3, 2)));
                    const p1 = @shuffle(u8, v2, v3, even_mask) | (@shuffle(u8, v2, v3, odd_mask) << @splat(@as(u3, 2)));
                    out[w..][0..4].* = @bitCast(@shuffle(u8, p0, p1, even_mask) | (@shuffle(u8, p0, p1, odd_mask) << @splat(@as(u3, 4))));
                }
            }
            while (w < out.len) : (w += 1) {
                const s = q[w * 16 ..][0..16];
                var b: [4]u8 = undefined;
                inline for (0..4) |k| b[k] = s[4 * k] | (s[4 * k + 1] << 2) | (s[4 * k + 2] << 4) | (s[4 * k + 3] << 6);
                out[w] = std.mem.readInt(u32, &b, .little);
            }
            return;
        },
        5 => {
            var w: usize = 0;
            var i: usize = 0;
            while (w + 5 <= out.len) : ({
                w += 5;
                i += 32;
            }) {
                const s = q[i..][0..32];
                var lo64: u64 = 0;
                inline for (0..13) |k| lo64 |= @as(u64, s[k]) << @intCast(k * 5);
                var mid64: u64 = @as(u64, s[12]) >> 4;
                inline for (13..26) |k| mid64 |= @as(u64, s[k]) << @intCast((k - 13) * 5 + 1);
                var hi32: u32 = @as(u32, s[25]) >> 3;
                inline for (26..32) |k| hi32 |= @as(u32, s[k]) << @intCast((k - 26) * 5 + 2);
                out[w + 0] = @truncate(lo64);
                out[w + 1] = @truncate(lo64 >> 32);
                out[w + 2] = @truncate(mid64);
                out[w + 3] = @truncate(mid64 >> 32);
                out[w + 4] = hi32;
            }
            return;
        },
        else => {},
    }
    @memset(out, 0);
    for (q, 0..) |c, i| {
        const at = i * bits;
        const w = at / 32;
        const sh: u5 = @intCast(at % 32);
        out[w] |= @as(u32, c) << sh;
        if (@as(usize, sh) + bits > 32) out[w + 1] |= @as(u32, c) >> @intCast(32 - @as(usize, sh));
    }
}

/// f32 to bf16, round to nearest even.
pub fn bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// Repacks `n_blocks` ggml MXFP4 blocks (17 B: 1 E8M0 scale + 16 nibble bytes, low nibbles 0..15 / high 16..31)
/// into MLX's dense MXFP4 layout (1 scale byte + 16 interleaved nibble bytes per block).
pub fn repackMxfp4(src: []const u8, codes: []u8, sc: []u8) void {
    const n_blocks = sc.len;
    std.debug.assert(src.len == n_blocks * 17 and codes.len == n_blocks * 16);
    const even8 = [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 };
    const odd8 = [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 };
    const mask0f: @Vector(8, u8) = @splat(0x0F);
    const sh4: @Vector(8, u3) = @splat(4);
    for (0..n_blocks) |b| {
        const blk = src[b * 17 ..][0..17];
        sc[b] = blk[0];
        const v: @Vector(16, u8) = blk[1..17].*;
        const ev = @shuffle(u8, v, undefined, even8);
        const od = @shuffle(u8, v, undefined, odd8);
        codes[b * 16 ..][0..8].* = (ev & mask0f) | ((od & mask0f) << sh4);
        codes[b * 16 + 8 ..][0..8].* = (ev >> sh4) | ((od >> sh4) << sh4);
    }
}

/// Converts a slice of f32 to bf16 (round to nearest even), 8 lanes at a time.
pub fn bf16Slice(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    const U32 = @Vector(8, u32);
    const U16 = @Vector(8, u16);
    const bias: U32 = @splat(0x7FFF);
    const one: U32 = @splat(1);
    const sh16: @Vector(8, u5) = @splat(16);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const u: U32 = @bitCast(@as(@Vector(8, f32), src[i..][0..8].*));
        const r = (u +% bias +% ((u >> sh16) & one)) >> sh16;
        dst[i..][0..8].* = @as(U16, @truncate(r));
    }
    while (i < src.len) : (i += 1) dst[i] = bf16(src[i]);
}

/// Affine reconstruction of `fixture`'s blocks against ggml's own dequant (`quants.zig`'s fixtures).
fn expectAffineMatchesGgml(ty: GgmlType, comptime fixture: []const u8) !void {
    const data = @embedFile("fixtures/" ++ fixture);
    const n_blocks = data.len / (ty.blockBytes() + 4 * ty.blockElems());
    const n = n_blocks * ty.blockElems();
    const src = data[0 .. n_blocks * ty.blockBytes()];
    const want = data[src.len..];
    const a = std.testing.allocator;
    const q = try a.alloc(u8, n);
    defer a.free(q);
    const g = groupOf(ty);
    const sc = try a.alloc(f32, n / g);
    defer a.free(sc);
    const bi = try a.alloc(f32, n / g);
    defer a.free(bi);
    decodeRow(ty, src, q, sc, bi);
    const max = (@as(u32, 1) << @intCast(bitsOf(ty).?)) - 1;
    for (0..n) |i| {
        try std.testing.expect(q[i] <= max);
        const w: f32 = @bitCast(std.mem.readInt(u32, want[4 * i ..][0..4], .little));
        const got = sc[i / g] * @as(f32, @floatFromInt(q[i])) + bi[i / g];
        try std.testing.expectApproxEqAbs(w, got, 1e-5 * @max(1.0, @abs(w)));
    }
}

test "every affine-coded GGUF type decodes to ggml's own weights" {
    try expectAffineMatchesGgml(.q4_0, "q4_0.bin");
    try expectAffineMatchesGgml(.q4_1, "q4_1.bin");
    try expectAffineMatchesGgml(.q5_0, "q5_0.bin");
    try expectAffineMatchesGgml(.q5_1, "q5_1.bin");
    try expectAffineMatchesGgml(.q8_0, "q8_0.bin");
    try expectAffineMatchesGgml(.q4_k, "q4_k.bin");
    try expectAffineMatchesGgml(.q5_k, "q5_k.bin");
    try expectAffineMatchesGgml(.q2_0, "q2_0.bin");
    try std.testing.expect(bitsOf(.q6_k) == null and bitsOf(.iq4_nl) == null);
    try std.testing.expect(groupOf(.q2_0) == 64 and groupOf(.q4_k) == 32);
}

test "Q6_K requantizes to 8-bit groups of 32 within half a step of ggml's weights, on bf16 scales and biases" {
    const ty: GgmlType = .q6_k;
    const data = @embedFile("fixtures/q6_k.bin");
    const n_blocks = data.len / (ty.blockBytes() + 4 * ty.blockElems());
    const n = n_blocks * ty.blockElems();
    const src = data[0 .. n_blocks * ty.blockBytes()];
    const want = data[src.len..];
    var q: [4 * 256]u8 = undefined;
    var sc: [4 * 8]f32 = undefined;
    var bi: [4 * 8]f32 = undefined;
    try std.testing.expect(n <= q.len and layoutBits(ty).? == 8 and layoutBits(.q5_k).? == 5 and layoutBits(.iq4_nl) == null);
    decodeRow(ty, src, q[0..n], sc[0 .. n / 32], bi[0 .. n / 32]);
    var widest: f32 = 0;
    for (0..n / 32) |g| {
        try std.testing.expectEqual(sc[g], fromBf16(bf16(sc[g])));
        try std.testing.expectEqual(bi[g], fromBf16(bf16(bi[g])));
        var lo = std.math.inf(f32);
        var hi = -std.math.inf(f32);
        for (0..32) |k| {
            const w: f32 = @bitCast(std.mem.readInt(u32, want[4 * (32 * g + k) ..][0..4], .little));
            lo = @min(lo, w);
            hi = @max(hi, w);
            const got = sc[g] * @as(f32, @floatFromInt(q[32 * g + k])) + bi[g];
            try std.testing.expect(@abs(w - got) <= 0.5 * sc[g] * 1.001);
        }
        // The step is the group's range over 255, widened only by the bf16 rounding of its ends.
        try std.testing.expect(sc[g] <= (hi - lo) / 255 * 1.02 + 1e-12);
        widest = @max(widest, hi - lo);
    }
    try std.testing.expect(widest > 0);

    try std.testing.expectEqual(@as(u16, 0x0001), bf16Step(0, true));
    try std.testing.expectEqual(@as(u16, 0x8001), bf16Step(0, false));
    try std.testing.expect(fromBf16(bf16Step(bf16(-1.5), false)) < -1.5 and fromBf16(bf16Step(bf16(-1.5), true)) > -1.5);
    try std.testing.expect(fromBf16(bf16Step(bf16(1.5), false)) < 1.5 and fromBf16(bf16Step(bf16(1.5), true)) > 1.5);
}

test "packCodes packs densely across all supported bit widths and matches scalar bit-for-bit" {
    const a = std.testing.allocator;
    const refPack = struct {
        fn run(bits: u32, q: []const u8, out: []u32) void {
            @memset(out, 0);
            for (q, 0..) |c, i| {
                const at = i * bits;
                const w = at / 32;
                const sh: u5 = @intCast(at % 32);
                out[w] |= @as(u32, c) << sh;
                if (@as(usize, sh) + bits > 32) out[w + 1] |= @as(u32, c) >> @intCast(32 - @as(usize, sh));
            }
        }
    }.run;
    for ([_]struct { bits: u32, lens: []const usize }{
        .{ .bits = 2, .lens = &.{ 16, 32, 48, 64, 80, 256, 336 } },
        .{ .bits = 4, .lens = &.{ 8, 16, 24, 32, 40, 256, 280 } },
        .{ .bits = 5, .lens = &.{ 32, 64, 96, 256 } },
        .{ .bits = 8, .lens = &.{ 4, 8, 12, 32, 64, 256 } },
    }) |case| {
        const mask: u8 = @intCast((@as(u32, 1) << @intCast(case.bits)) - 1);
        for (case.lens) |n| {
            const q = try a.alloc(u8, n);
            defer a.free(q);
            for (q, 0..) |*c, i| c.* = @as(u8, @truncate(i * 13 + 5)) & mask;
            const words = n * case.bits / 32;
            const got = try a.alloc(u32, words);
            defer a.free(got);
            const want = try a.alloc(u32, words);
            defer a.free(want);
            @memset(got, 0xAAAA_AAAA);
            packCodes(case.bits, q, got);
            refPack(case.bits, q, want);
            try std.testing.expectEqualSlices(u32, want, got);
        }
    }
}

test "bf16Slice matches scalar bf16 bit-for-bit across edge lengths and special floats" {
    const specials = [_]f32{
        0.0,                    -0.0,                            1.0,                             -1.0,
        1.5,                    -3.25,                           std.math.floatMin(f32),          std.math.floatTrueMin(f32),
        std.math.floatMax(f32), -std.math.floatMax(f32),         std.math.inf(f32),               -std.math.inf(f32),
        std.math.nan(f32),      @bitCast(@as(u32, 0xFFFF_8000)), @bitCast(@as(u32, 0xFFFF_FFFF)), 0.1234567,
        -98765.43,              1e-38,                           1e38,
    };
    for ([_]usize{ 0, 1, 2, 7, 8, 9, 15, 16, 17, 19 }) |n| {
        var got: [19]u16 = undefined;
        bf16Slice(specials[0..n], got[0..n]);
        for (specials[0..n], got[0..n]) |v, g| try std.testing.expectEqual(bf16(v), g);
    }
}

test "repackMxfp4 matches scalar nibble repack bit-for-bit" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4f4e_0001);
    const rnd = prng.random();
    for ([_]usize{ 0, 1, 2, 7, 16, 33 }) |n_blocks| {
        const src = try a.alloc(u8, n_blocks * 17);
        defer a.free(src);
        for (src) |*b| b.* = rnd.int(u8);
        const got_codes = try a.alloc(u8, n_blocks * 16);
        defer a.free(got_codes);
        const got_sc = try a.alloc(u8, n_blocks);
        defer a.free(got_sc);
        const want_codes = try a.alloc(u8, n_blocks * 16);
        defer a.free(want_codes);
        const want_sc = try a.alloc(u8, n_blocks);
        defer a.free(want_sc);
        for (0..n_blocks) |b| {
            const blk = src[b * 17 ..][0..17];
            want_sc[b] = blk[0];
            for (0..8) |k| {
                want_codes[b * 16 + k] = (blk[1 + 2 * k] & 0xF) | (blk[2 + 2 * k] & 0xF) << 4;
                want_codes[b * 16 + 8 + k] = blk[1 + 2 * k] >> 4 | (blk[2 + 2 * k] >> 4) << 4;
            }
        }
        repackMxfp4(src, got_codes, got_sc);
        try std.testing.expectEqualSlices(u8, want_sc, got_sc);
        try std.testing.expectEqualSlices(u8, want_codes, got_codes);
    }
}
