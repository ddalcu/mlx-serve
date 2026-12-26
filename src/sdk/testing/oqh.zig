//! An oQh v2 pack's matrices for tests, in float64 on the CPU: a ring decoder written from FITQ's FORMAT.md v1.0.5, the
//! packs' word order, random matrices and the products they stand for.

const std = @import("std");
const Tensors = @import("tensors.zig").Tensors;
const fwht = @import("kernel_contract/host.zig").fwht;
const Code = @import("../quant/oqh/codes.zig").Code;

/// A tile's 256 values from its words in the format's own order.
pub fn decodeTile(c: Code, w: []const u32) [256]u8 {
    const one = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
    const k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
    const k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };
    const ring = c.step * 64;
    const fine = w[ring / 32 ..];
    var q: [256]u8 = undefined;
    for (0..64) |t| {
        const len: usize = if (std.mem.eql(u8, c.name, "t3p5")) 24 else 32;
        var x: u32 = 0;
        for (0..len) |i| {
            const at = (ring + (t + 1) * c.step - len + i) % ring;
            x = x << 1 | (w[at / 32] >> @intCast(31 - at % 32) & 1);
        }
        const a = x *% (if (c.fine == 0) one else k0)[t & 3];
        const b = x *% k1[t & 3];
        for (0..4) |v| {
            const byte: u5 = @intCast(8 * v);
            q[4 * t + v] = if (c.fine == 0) @truncate(((a & 0x87878787) *% 0x11 +% a) >> byte) else blk: {
                var coarse = (a >> byte & 15) + (a >> byte >> 4 & 15);
                if (c.muls == 3) coarse += b >> byte & 15;
                break :blk @intCast(c.scale * coarse + c.delta * fineOf(c.fine, fine, t, v));
            };
        }
    }
    return q;
}

fn fineOf(bits: u32, w: []const u32, t: usize, v: usize) u32 {
    if (bits != 3) {
        const per = 8 / bits;
        return w[t / per] >> @intCast(8 * v + bits * (t % per)) & ((@as(u32, 1) << @intCast(bits)) - 1);
    }
    const a = w[3 * (t / 8) ..][0..3];
    const s: u32 = @intCast(t % 8);
    const at: u5 = @intCast(8 * v);
    if (s < 6) return a[s / 2] >> @intCast(8 * v + 3 * (s % 2)) & 7;
    if (s == 6) return (a[0] >> at >> 6 & 3) | (a[1] >> at >> 6 & 1) << 2;
    return (a[1] >> at >> 7 & 1) | (a[2] >> at >> 6 & 3) << 1;
}

pub fn xorshift(x: *u32) u32 {
    x.* ^= x.* << 13;
    x.* ^= x.* >> 17;
    x.* ^= x.* << 5;
    return x.*;
}

/// The words of `[n, k]` tiles in the packs' order: 32 tiles side by side in fours, each tile's quarters led by their
/// first four words, a quarter's fine words before its coarse ones.
pub fn arrange(a: std.mem.Allocator, c: Code, tiles: []const u32, k: usize) ![]u32 {
    const out = try a.alloc(u32, tiles.len);
    const nf = 2 * c.fine;
    const quarter = c.words / 4;
    for (out, 0..) |*o, at| {
        const band = at / (k / 16 * c.words);
        const in_band = at % (k / 16 * c.words);
        const first = in_band / (32 * c.words) * 32;
        const stride: usize = @min(32, k / 16 - first);
        const in_group = in_band - first * c.words;
        const j = in_group / (4 * stride) * 4 + in_group % 4;
        const g = if (j < 16) j / 4 else (j - 16) / (quarter - 4);
        const i = if (j < 16) j % 4 else 4 + (j - 16) % (quarter - 4);
        const word = if (i < nf) 2 * c.step + nf * g + i else (quarter - nf) * g + i - nf;
        o.* = tiles[((band * (k / 16)) + first + in_group / 4 % stride) * c.words + word];
    }
    return out;
}

/// A random pack matrix (`e` of them, 0: a linear) and the float64 it stands for. An arena allocator is expected.
pub const Matrix = struct {
    a: std.mem.Allocator,
    n: usize,
    k: usize,
    r: usize,
    core: []f64,
    in: []f64,
    out: []f64,

    /// Adds `<base>.tq_*` to `t`. Input signs are each expert's own, but one row for all of a joined gate and up.
    pub fn init(t: *Tensors, base: []const u8, c: Code, e: usize, n: usize, k: usize, seed: u32) !Matrix {
        const a = t.a;
        const m = @max(e, 1);
        const own_in = e > 0 and !std.mem.endsWith(u8, base, ".gate_up_proj");
        const r: usize = @min(4096, k & (~k + 1));
        var x = seed;
        const tiles = try drawn(a, m * n * k / 256 * c.words, &x);
        const scale = try a.alloc(f32, m * n);
        for (scale) |*s| s.* = 1e-4 + @as(f32, @floatFromInt(xorshift(&x) >> 8)) * 0x1p-24 * 1e-3;
        const in_bits = try drawn(a, (if (own_in) m else 1) * k / 32, &x);
        const out_bits = try drawn(a, m * n / 32, &x);
        const words = try arrange(a, c, tiles, k);

        const lead: usize = if (e > 0) 0 else 1;
        const lead_in: usize = if (own_in) 0 else 1;
        try t.put("{s}.tq_words", .{base}, .U32, (&[_]u64{ m, n, k * c.words / 256 })[lead..], std.mem.sliceAsBytes(words));
        try t.put("{s}.tq_rscale", .{base}, .F32, (&[_]u64{ m, n })[lead..], std.mem.sliceAsBytes(scale));
        try t.put("{s}.tq_isign", .{base}, .U32, (&[_]u64{ m, k / r, r / 32 })[lead_in..], std.mem.sliceAsBytes(in_bits));
        try t.put("{s}.tq_osign", .{base}, .U32, (&[_]u64{ m, n / 128, 4 })[lead..], std.mem.sliceAsBytes(out_bits));

        const core = try a.alloc(f64, m * n * k);
        for (0..tiles.len / c.words) |at| {
            const row = at / (k / 16) * 16;
            for (decodeTile(c, tiles[at * c.words ..][0..c.words]), 0..) |v, p|
                core[(row + p / 16) * k + at % (k / 16) * 16 + p % 16] = scale[row + p / 16] * (@as(f64, @floatFromInt(v)) - @as(f64, @floatFromInt(c.center256)) / 256);
        }
        return .{ .a = a, .n = n, .k = k, .r = r, .core = core, .in = try signsOf(a, in_bits), .out = try signsOf(a, out_bits) };
    }

    fn drawn(a: std.mem.Allocator, len: usize, x: *u32) ![]u32 {
        const out = try a.alloc(u32, len);
        for (out) |*o| o.* = xorshift(x);
        return out;
    }

    fn signsOf(a: std.mem.Allocator, bits: []const u32) ![]f64 {
        const out = try a.alloc(f64, bits.len * 32);
        for (out, 0..) |*o, i| o.* = if (bits[i / 32] >> @intCast(i % 32) & 1 == 1) -1 else 1;
        return out;
    }

    /// `x` through matrix `e`, into `y` [n].
    pub fn apply(m: *const Matrix, e: usize, x: []const f64, y: []f64) !void {
        const v = try m.a.dupe(f64, x);
        for (v, m.in[if (m.in.len > m.k) e * m.k else 0..][0..m.k]) |*o, s| o.* *= s;
        rotate(v, m.r);
        for (y, 0..) |*o, i| {
            o.* = 0;
            for (m.core[(e * m.n + i) * m.k ..][0..m.k], v) |w, xv| o.* += w * xv;
        }
        rotate(y, 128);
        for (y, m.out[e * m.n ..][0..m.n]) |*o, s| o.* *= s;
    }

    pub fn rotate(v: []f64, block: usize) void {
        var at: usize = 0;
        while (at < v.len) : (at += block) {
            fwht(v[at..][0..block]);
            for (v[at..][0..block]) |*o| o.* /= @sqrt(@as(f64, @floatFromInt(block)));
        }
    }

    /// Matrix `e` written out, `[n, k]`.
    pub fn dense(m: *const Matrix, e: usize) ![]f32 {
        const to = try m.a.alloc(f32, m.n * m.k);
        const x = try m.a.alloc(f64, m.k);
        const y = try m.a.alloc(f64, m.n);
        for (0..m.k) |col| {
            @memset(x, 0);
            x[col] = 1;
            try m.apply(e, x, y);
            for (y, 0..) |v, row| to[row * m.k + col] = @floatCast(v);
        }
        return to;
    }
};
