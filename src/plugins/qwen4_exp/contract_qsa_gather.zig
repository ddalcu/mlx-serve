//! QSA's block-gathered prefill attention in the kernel contract: each query token attends to the keys of its sorted
//! selected blocks, then its own incomplete tail, with an online softmax over BK-key tiles. Two kernels compute it:
//! the SIMD-matrix kernel (`msv_attn_qsa256`; at Qwen4's GQA 8 one threadgroup holds two tokens, a simdgroup each)
//! and the NAX one Flash Next's geometry takes on M5 (`msv_qsa_nax_precise`, P split in two halves for the tensor
//! unit; at GQA 8 one tile holds two tokens). A paired pair walks the union of its selections, each token masking the
//! other's picks. Both are held to float64 per (token, head): each weight's score error and the online rescales priced
//! as one relative error per term (the common factor of the running max cancels in the ratio), the sums' gamma, the
//! divide and the bf16 store. Rows = query tokens, n = kv, k = the selection width. Heads over 2 kv heads: Flash
//! Next's 24 and Qwen4's 16, hd 256, scale 1/16.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const host = @import("../../sdk/testing/kernel_contract/host.zig");
const gather = @import("qsa/gather.zig");
const device = @import("../../mlx/device.zig");
const DenseKVView = @import("../../sdk/blocks/attention/kv_view.zig").DenseKVView;

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const BD = 256;
const HK = 2;
const RATIO = 4;
const GS = 64;
const SCALE: f32 = 1.0 / 16.0;

const Kv = enum { dense, q8, q4 };

fn bitsOf(kv: Kv) u32 {
    return switch (kv) {
        .dense => 16,
        .q8 => 8,
        .q4 => 4,
    };
}
const LOG2E: f64 = 1.44269504088896340736;
const SENTINEL: f64 = std.math.maxInt(i32);
/// A score's chain: the 256 products' f32 sums in any order, then the f32 scale (two roundings and the constant's).
const SCORE_DEPTH = BD + 3;
const U: f64 = 0x1p-24;
/// exp2's relative error, priced at 16 f32 ulps.
const EXP2_ERR: f64 = 0x1p-20;
/// Rows of the cache past kv: the view the kernels read is strided.
const SPARE = 64;
/// Keys a tile (the stock kernel's default BK; NAX's eight blocks a step).
const BK: usize = gather.QSA_GATHER_BK_DEFAULT;

/// The host loops run eight lanes wide: this file's float64 work is a few hundred million terms a shape.
const V8 = @Vector(8, f64);

fn lanes(x: []const f64, i: usize) V8 {
    return x[8 * i ..][0..8].*;
}

/// q . k and sum |q k| over the 256 dims.
fn dot(q: []const f64, k: []const f64) [2]f64 {
    var d: V8 = @splat(0);
    var m: V8 = @splat(0);
    for (0..BD / 8) |i| {
        const x = lanes(q, i) * lanes(k, i);
        d += x;
        m += @abs(x);
    }
    return .{ @reduce(.Add, d), @reduce(.Add, m) };
}

const launches = [_]metal.Launch{
    .{
        .name = "msv_attn_qsa256",
        .inputs = &.{ "q", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_KERNEL_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsaGatherTileBytes(@as(c_int, BK)),
        .m1 = 1024,
        .m2 = 1024,
    },
    .{
        .name = "msv_attn_qsa256",
        .inputs = &.{ "q", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_KERNEL_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_pair_tg_bytes,
        .m1 = 1024,
        .m2 = 1024,
    },
    .{
        .name = "msv_qsa_nax_precise",
        .inputs = &.{ "q", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_HEADER,
        .contiguous = false,
        // The two halves' partial score exchange.
        .tg_bytes = 2 * 8 * 32 * 4,
        .offline = false,
        .min_gen = 17,
    },
    .{
        .name = "msv_qsa_nax_precise",
        .inputs = &.{ "q", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_nax_pair_tg_bytes,
        .offline = false,
        .min_gen = 17,
    },
};

const launches_2seg = [_]metal.Launch{
    .{
        .name = "msv_attn_qsa256_2seg",
        .inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_2SEG_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsaGatherTileBytes(@as(c_int, BK)),
        .m1 = 1024,
        .m2 = 1024,
    },
    .{
        .name = "msv_attn_qsa256_2seg",
        .inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_2SEG_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_pair_tg_bytes,
        .m1 = 1024,
        .m2 = 1024,
    },
    .{
        .name = "msv_qsa_nax_precise_2seg",
        .inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_2SEG_HEADER,
        .contiguous = false,
        .tg_bytes = 2 * 8 * 32 * 4,
        .offline = false,
        .min_gen = 17,
    },
    .{
        .name = "msv_qsa_nax_precise_2seg",
        .inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_2SEG_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_nax_pair_tg_bytes,
        .offline = false,
        .min_gen = 17,
    },
};

const launches_quant = [_]metal.Launch{
    .{
        .name = "msv_attn_qsa256_q",
        .inputs = &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_QUANT_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsaGatherTileBytes(@as(c_int, BK)),
        .m1 = 832,
        .m2 = 832,
    },
    .{
        .name = "msv_attn_qsa256_q",
        .inputs = &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.ATTN_QSA256_KERNEL_SOURCE,
        .header = gather.ATTN_QSA256_QUANT_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_pair_tg_bytes,
        .m1 = 512,
        .m2 = 512,
    },
    .{
        .name = "msv_qsa_nax_precise_q",
        .inputs = &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_QUANT_HEADER,
        .contiguous = false,
        .tg_bytes = 2 * 8 * 32 * 4,
        .offline = false,
        .min_gen = 17,
    },
    .{
        .name = "msv_qsa_nax_precise_q",
        .inputs = &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "blocks" },
        .outputs = &.{"out"},
        .source = gather.QSA_NAX_SOURCE,
        .header = gather.QSA_NAX_QUANT_HEADER,
        .contiguous = false,
        .tg_bytes = gather.qsa_nax_pair_tg_bytes,
        .offline = false,
        .min_gen = 17,
    },
};

/// Which kernel serves: the stock kernel one token a threadgroup, the stock kernel two tokens a threadgroup (GQA 8),
/// or the NAX kernel (which pairs at GQA 8 by itself).
const Arm = enum { stock, pair, nax, range, range_bad };

const Gather = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arm: Arm,
    hq: usize,
    kv: Kv = .dense,
    two_seg: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    blocks: []f64 = &.{},
    /// Token s's visible cache rows are `rows[off[s]..off[s + 1]]`; head h's scores of them (log2 units) and their
    /// bounds sit at `h * off[tokens] + off[s]` in `t` and `dt`.
    off: []usize = &.{},
    rows: []usize = &.{},
    t: []f64 = &.{},
    dt: []f64 = &.{},
    args: [9]mlx.mlx_array = undefined,
    n_args: usize = 5,
    views: [6]mlx.mlx_array = @splat(.{ .ctx = null }),
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, arm: Arm, hq: usize) Gather {
        const nax_pair = arm == .nax and gather.qsaNaxPaired(@intCast(hq / HK));
        const l: *const metal.Launch = switch (arm) {
            .range => &range_combine_launch,
            .range_bad => &range_combine_bad_launch,
            else => &launches[if (nax_pair) 3 else if (arm == .nax) 2 else @intFromBool(arm == .pair)],
        };
        return .{ .rig = metal.Rig.init(a), .launch = l, .arm = arm, .hq = hq, .arena = .init(a) };
    }

    fn initQuant(a: std.mem.Allocator, arm: Arm, hq: usize, kv: Kv) Gather {
        const nax_pair = arm == .nax and gather.qsaNaxPaired(@intCast(hq / HK));
        const l: *const metal.Launch = switch (arm) {
            .range => &range_combine_launch,
            .range_bad => &range_combine_bad_launch,
            else => &launches_quant[if (nax_pair) 3 else if (arm == .nax) 2 else @intFromBool(arm == .pair)],
        };
        return .{ .rig = metal.Rig.init(a), .launch = l, .arm = arm, .hq = hq, .kv = kv, .arena = .init(a) };
    }

    fn isRange(self: *const Gather) bool {
        return self.arm == .range or self.arm == .range_bad;
    }

    fn initTwoSeg(a: std.mem.Allocator, arm: Arm, hq: usize) Gather {
        const nax_pair = arm == .nax and gather.qsaNaxPaired(@intCast(hq / HK));
        return .{ .rig = metal.Rig.init(a), .launch = &launches_2seg[if (nax_pair) 3 else if (arm == .nax) 2 else @intFromBool(arm == .pair)], .arm = arm, .hq = hq, .two_seg = true, .arena = .init(a) };
    }

    fn nax(self: *const Gather) bool {
        return self.arm == .nax or self.isRange();
    }

    fn paired(self: *const Gather) bool {
        return self.arm == .pair or (self.nax() and gather.qsaNaxPaired(@intCast(self.gqa())));
    }

    /// Token s's blocks in walk order: its selection, then its tail block when it has tail keys.
    fn walk(self: *const Gather, s: usize, out: []usize) []usize {
        const p = self.shape.n - self.shape.rows + s;
        const complete = (p + 1) / RATIO;
        const sel = @min(complete, self.shape.k);
        for (out[0..sel], self.blocks[s * self.shape.k ..][0..sel]) |*o, b| o.* = @intFromFloat(b);
        const tail = p + 1 > complete * RATIO;
        if (tail) out[sel] = complete;
        return out[0 .. sel + @intFromBool(tail)];
    }

    /// The tile steps (eight blocks each, one rescale each) token s rides: its own blocks, or paired, the union of its
    /// pair's two sorted lists.
    fn steps(self: *const Gather, s: usize) usize {
        var a: [513]usize = undefined;
        var b: [513]usize = undefined;
        const s0 = if (self.paired()) s & ~@as(usize, 1) else s;
        const x = self.walk(s0, &a);
        const y = if (self.paired() and s0 + 1 < self.shape.rows) self.walk(s0 + 1, &b) else b[0..0];
        var i: usize = 0;
        var j: usize = 0;
        var u: usize = 0;
        while (i < x.len or j < y.len) : (u += 1) {
            if (j == y.len or (i < x.len and x[i] < y[j])) {
                i += 1;
            } else if (i == x.len or y[j] < x[i]) {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        return (u + 7) / 8;
    }

    fn gqa(self: *const Gather) usize {
        return self.hq / HK;
    }

    pub fn deinit(self: *Gather) void {
        self.dropViews();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn dropViews(self: *Gather) void {
        for (&self.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    fn cap(self: *const Gather) usize {
        return self.shape.n + SPARE;
    }

    /// The wrapper's dispatch: one threadgroup a (token, kv head), NSG simdgroups of 8 heads (paired: one a token;
    /// NAX: the two 128-dim halves, the GQA heads rows of one 16-row tile); a paired arm and NAX serve only the
    /// 512-block selection, NAX from 16 tokens.
    pub fn geometry(self: *const Gather, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.n < shape.rows or shape.k < 1) return null;
        if (self.arm != .stock and shape.k != 512) return null;
        const s: c_int = @intCast(shape.rows);
        if (self.isRange()) {
            const nrows = @as(c_int, @intCast(self.hq)) * s;
            const ntg = @divTrunc(nrows + 3, 4);
            var g = metal.Geometry{ .grid = .{ ntg * 128, 1, 1 }, .tg = .{ 128, 1, 1 } };
            g.out(&.{ 1, @intCast(self.hq), s, BD }, .bfloat16);
            g.int("NSPLIT", 4);
            g.int("NROWS", nrows);
            return g;
        }
        const nsg: c_int = gather.qsaGatherNsg(self.nax(), self.paired(), @intCast(self.gqa()));
        var g = metal.Geometry{ .grid = .{ gather.qsaGatherGroups(s, self.paired()) * 32, HK * nsg, 1 }, .tg = .{ 32, nsg, 1 } };
        g.out(&.{ 1, @intCast(self.hq), s, BD }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("NSG", nsg);
        g.int("BK", @as(c_int, BK));
        g.int("RATIO", RATIO);
        if (self.nax()) g.int("GQA", @as(c_int, @intCast(self.gqa())));
        g.int("PAIR", @intFromBool(self.paired()));
        if (self.kv != .dense) {
            g.int("BITS", bitsOf(self.kv));
            g.int("GS", GS);
        }
        return g;
    }

    /// Token s (at key position p, bottom-right aligned) sees its `min(complete, k)` selected blocks, then the
    /// keys of its incomplete block up to p.
    fn listRows(self: *Gather, a: std.mem.Allocator) !void {
        const S = self.shape.rows;
        self.off = try a.alloc(usize, S + 1);
        var total: usize = 0;
        for (0..S) |s| {
            const p = self.shape.n - S + s;
            const complete = (p + 1) / RATIO;
            self.off[s] = total;
            total += @min(complete, self.shape.k) * RATIO + p + 1 - complete * RATIO;
        }
        self.off[S] = total;
        self.rows = try a.alloc(usize, total);
        for (0..S) |s| {
            const p = self.shape.n - S + s;
            const complete = (p + 1) / RATIO;
            const sel = @min(complete, self.shape.k) * RATIO;
            for (self.rows[self.off[s]..self.off[s + 1]], 0..) |*r, vi| {
                r.* = if (vi < sel) @as(usize, @intFromFloat(self.blocks[s * self.shape.k + vi / RATIO])) * RATIO + vi % RATIO else complete * RATIO + vi - sel;
            }
        }
    }

    fn visibleRows(self: *const Gather, s: usize) []const usize {
        return self.rows[self.off[s]..self.off[s + 1]];
    }

    /// Random bf16 operands and, per token, a sorted random selection of its complete blocks (all of them below
    /// the width), INT_MAX after. Stress: q 0 (every score 0, every weight 1), every token the first blocks, and V's
    /// first 2048 rows mirrored integers down each column (big values whose partial sums overflow fp16 and leave
    /// bf16's grid, summing to a small integer; fp32 exact in any order). Non-finite: a NaN in head 0's q at
    /// token 0, a +Inf in kv head 1's first key token 0 sees, a -Inf in kv head 0's value at token 0's own key.
    pub fn prepare(self: *Gather, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.q = try a.alloc(f64, self.hq * shape.rows * BD);
        self.k = try a.alloc(f64, HK * self.cap() * BD);
        self.v = try a.alloc(f64, HK * self.cap() * BD);
        var k_codes: []u8 = &.{};
        var k_scales: []f64 = &.{};
        var k_biases: []f64 = &.{};
        var v_codes: []u8 = &.{};
        var v_scales: []f64 = &.{};
        var v_biases: []f64 = &.{};
        for (self.q) |*e| e.* = host.rt(.bfloat16, rng.floatNorm(f64));
        if (self.kv == .dense) {
            for ([_][]f64{ self.k, self.v }) |x| for (x) |*e| {
                e.* = host.rt(.bfloat16, rng.floatNorm(f64));
            };
        } else {
            const top: f64 = @floatFromInt((@as(u32, 1) << @intCast(bitsOf(self.kv))) - 1);
            const n = HK * self.cap() * BD;
            k_codes = try a.alloc(u8, n);
            k_scales = try a.alloc(f64, n / GS);
            k_biases = try a.alloc(f64, n / GS);
            v_codes = try a.alloc(u8, n);
            v_scales = try a.alloc(f64, n / GS);
            v_biases = try a.alloc(f64, n / GS);
            for ([_][]u8{ k_codes, v_codes }) |cs| for (cs) |*c| {
                c.* = @intCast(rng.uintAtMost(u32, @intFromFloat(top)));
            };
            for ([_][2][]f64{ .{ k_scales, k_biases }, .{ v_scales, v_biases } }) |pair| {
                for (pair[0], pair[1]) |*sc, *bi| {
                    sc.* = host.rt(.bfloat16, (4 / top) * (0.5 + rng.float(f64)));
                    bi.* = host.rt(.bfloat16, -2 + rng.float(f64));
                }
            }
        }
        self.blocks = try a.alloc(f64, shape.rows * shape.k);
        @memset(self.blocks, SENTINEL);
        const pool = try a.alloc(usize, shape.n / RATIO + 1);
        for (0..shape.rows) |s| {
            const complete = (shape.n - shape.rows + s + 1) / RATIO;
            for (pool[0..complete], 0..) |*b, i| b.* = i;
            if (fill != .stress) rng.shuffle(usize, pool[0..complete]);
            const picks = @min(complete, shape.k);
            const row = self.blocks[s * shape.k ..][0..picks];
            for (row, pool[0..picks]) |*x, b| x.* = @floatFromInt(b);
            std.mem.sort(f64, row, {}, std.sort.asc(f64));
        }
        try self.listRows(a);
        if (fill == .stress) {
            @memset(self.q, 0);
            const half = @min(2048, self.cap()) / 2;
            if (self.kv == .dense) {
                for (0..HK) |g| for (0..BD) |d| {
                    const col = self.v[g * self.cap() * BD + d ..];
                    for (0..self.cap()) |r| col[r * BD] = 3;
                    for (0..half) |i| {
                        // Sixteen of these overflow fp16 together; they and an offset of 32 are on bf16's grid.
                        const big: f64 = @floatFromInt(32 * (128 + rng.uintLessThan(u32, 128)));
                        col[i * BD] = big;
                        col[(half + i) * BD] = -big + @as(f64, if (i % 5 == 0) 32 else 0);
                    }
                };
            } else {
                const bits = bitsOf(self.kv);
                const step: f64 = if (bits == 4) 512 else 64;
                const base: f64 = 8192;
                for (0..HK) |g| {
                    const row0 = g * self.cap();
                    for (0..self.cap()) |r| {
                        const big = r < half;
                        const neg = r >= half and r < 2 * half;
                        const off: f64 = if (neg and (r - half) % 5 == 0) 64 else 0;
                        for (0..BD / GS) |grp| {
                            const gi = (row0 + r) * (BD / GS) + grp;
                            v_scales[gi] = if (big) step else if (neg) -step else 0;
                            v_biases[gi] = if (big) base else if (neg) -base + off else 3;
                        }
                        for (0..BD) |d| {
                            const idx = (row0 + r) * BD + d;
                            v_codes[idx] = if (neg) v_codes[(row0 + r - half) * BD + d] else @intCast(rng.uintLessThan(u32, if (bits == 4) 16 else 128));
                        }
                    }
                }
            }
        }
        if (fill == .nonfinite) {
            const own = self.visibleRows(0);
            self.q[3] = std.math.nan(f64);
            const kat = (1 * self.cap() + own[0]) * BD + 7;
            const vat = (0 * self.cap() + own[own.len - 1]) * BD + 11;
            if (self.kv == .dense) {
                self.k[kat] = std.math.inf(f64);
                self.v[vat] = -std.math.inf(f64);
            } else {
                k_scales[kat / GS] = std.math.nan(f64);
                v_biases[vat / GS] = -std.math.inf(f64);
            }
        }
        if (self.kv != .dense) {
            for (self.k, k_codes, 0..) |*x, qv, i| {
                const f: f32 = @floatCast(@as(f64, @floatFromInt(qv)) * k_scales[i / GS] + k_biases[i / GS]);
                x.* = host.rt(.bfloat16, f);
            }
            for (self.v, v_codes, 0..) |*x, qv, i| {
                const f: f32 = @floatCast(@as(f64, @floatFromInt(qv)) * v_scales[i / GS] + v_biases[i / GS]);
                x.* = host.rt(.bfloat16, f);
            }
        }
        const total = self.off[shape.rows];
        self.t = try a.alloc(f64, self.hq * total);
        self.dt = try a.alloc(f64, self.hq * total);
        const c = @as(f64, SCALE) * LOG2E;
        for (0..self.hq) |h| for (0..shape.rows) |s| {
            const qr = self.q[(h * shape.rows + s) * BD ..][0..BD];
            for (self.visibleRows(s), h * total + self.off[s]..) |r, i| {
                const d = dot(qr, self.k[((h / self.gqa()) * self.cap() + r) * BD ..][0..BD]);
                self.t[i] = d[0] * c;
                self.dt[i] = spec.gamma(SCORE_DEPTH, U) * d[1] * c;
            }
        };
        self.rig.reset();
        self.dropViews();
        const st = self.rig.stream();
        const q_in = try self.rig.input(.bfloat16, &.{ 1, @intCast(self.hq), @intCast(shape.rows), BD }, self.q);
        const scl_in = try self.rig.input(.float32, &.{1}, &.{SCALE});
        const blk_in = try self.rig.input(.int32, &.{ 1, @intCast(shape.rows), @intCast(shape.k) }, self.blocks);
        if (self.kv != .dense) {
            const bits = bitsOf(self.kv);
            const wpr: c_int = @intCast(BD * bits / 32);
            const capc: c_int = @intCast(self.cap());
            const kvn: c_int = @intCast(shape.n);
            const kw = try host.packAffine(a, k_codes, HK * self.cap(), BD, bits);
            const vw = try host.packAffine(a, v_codes, HK * self.cap(), BD, bits);
            const full = [6]mlx.mlx_array{
                try self.rig.input(.uint32, &.{ 1, HK, capc, wpr }, kw),
                try self.rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, k_scales),
                try self.rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, k_biases),
                try self.rig.input(.uint32, &.{ 1, HK, capc, wpr }, vw),
                try self.rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, v_scales),
                try self.rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, v_biases),
            };
            const widths = [6]c_int{ wpr, BD / GS, BD / GS, wpr, BD / GS, BD / GS };
            for (full, widths, self.views[0..6]) |f, w, *view| {
                view.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(view, f, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, kvn, w }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            }
            self.args = .{ q_in, self.views[0], self.views[1], self.views[2], self.views[3], self.views[4], self.views[5], scl_in, blk_in };
            self.n_args = 9;
        } else if (self.two_seg) {
            const tl: usize = @max(@as(usize, 17), @min(shape.n / 4, @as(usize, 67)));
            const pl = shape.n - tl;
            const pcap = pl + SPARE;
            const tcap = tl + SPARE;
            const pbuf = try a.alloc(f64, HK * pcap * BD);
            const tbuf = try a.alloc(f64, HK * tcap * BD);
            for ([_][]const f64{ self.k, self.v }, 0..) |src, ki| {
                @memset(pbuf, 0);
                @memset(tbuf, 0);
                for (0..HK) |g| {
                    @memcpy(pbuf[g * pcap * BD ..][0 .. pl * BD], src[g * self.cap() * BD ..][0 .. pl * BD]);
                    @memcpy(tbuf[g * tcap * BD ..][0 .. tl * BD], src[(g * self.cap() + pl) * BD ..][0 .. tl * BD]);
                }
                const pf = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(pcap), BD }, pbuf);
                const tf = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(tcap), BD }, tbuf);
                self.views[ki] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&self.views[ki], pf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(pl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
                self.views[2 + ki] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&self.views[2 + ki], tf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(tl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            }
            self.args[0..7].* = .{ q_in, self.views[0], self.views[1], self.views[2], self.views[3], scl_in, blk_in };
            self.n_args = 7;
        } else {
            const full = [2]mlx.mlx_array{
                try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(self.cap()), BD }, self.k),
                try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(self.cap()), BD }, self.v),
            };
            for (self.views[0..2], full) |*view, f| {
                view.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(view, f, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(shape.n), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            }
            self.args[0..5].* = .{ q_in, self.views[0], self.views[1], scl_in, blk_in };
            self.n_args = 5;
        }
        return true;
    }

    pub fn run(self: *Gather) !void {
        if (self.isRange()) {
            const s: c_int = @intCast(self.shape.rows);
            const nq_grp = gather.qsaGatherGroups(s, true);
            var sg = metal.Geometry{ .grid = .{ HK * 4 * nq_grp * 32, 2, 1 }, .tg = .{ 32, 2, 1 } };
            sg.out(&.{ 1, @intCast(self.hq), s, 4 * BD }, .float32);
            sg.out(&.{ 1, @intCast(self.hq), s, 4 * 2 }, .float32);
            sg.int("GQA", 8);
            sg.int("PAIR", 1);
            sg.int("TOPK", 512);
            sg.dtype("PT", .bfloat16);
            sg.int("PV_TERMS", 2);
            sg.int("NSPLIT", 4);
            if (self.kv != .dense) {
                sg.int("BITS", bitsOf(self.kv));
                sg.int("GS", GS);
            }
            var srig = metal.Rig.init(self.rig.a);
            defer srig.deinit();
            const r_launch: *const metal.Launch = if (self.kv != .dense) &range_launch_quant else if (self.two_seg) &range_launch_2seg else &range_launch;
            try srig.launch(r_launch, sg, self.args[0..self.n_args]);
            const comb_ins = [_]mlx.mlx_array{ srig.output(0), srig.output(1) };
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &comb_ins);
            return;
        }
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.n_args]);
    }

    pub fn count(self: *const Gather) usize {
        return self.hq * self.shape.rows * BD;
    }

    fn vrow(self: *const Gather, h: usize, r: usize) []const f64 {
        return self.v[((h / self.gqa()) * self.cap() + r) * BD ..][0..BD];
    }

    /// Head h's scores and their bounds at token s.
    fn scores(self: *const Gather, h: usize, s: usize) [2][]const f64 {
        const i = h * self.off[self.shape.rows] + self.off[s];
        const L = self.off[s + 1] - self.off[s];
        return .{ self.t[i..][0..L], self.dt[i..][0..L] };
    }

    /// Head h's exact weights 2^(t - max t) at token s into `p`, and its output with both sums in `acc` (null:
    /// float64) into `out`.
    fn exact(self: *const Gather, h: usize, s: usize, acc: ?spec.Accum, order: spec.Order, p: []f64, terms: []f64, out: []f64) void {
        const t = self.scores(h, s)[0];
        const rows = self.visibleRows(s);
        var m: f64 = -std.math.inf(f64);
        for (t) |x| m = if (std.math.isNan(x) or std.math.isNan(m)) std.math.nan(f64) else @max(m, x);
        for (p, t) |*w, x| w.* = std.math.exp2(x - m);
        const ac = acc orelse {
            var o: [BD / 8]V8 = @splat(@splat(0));
            for (p, rows) |w, r| {
                const v = self.vrow(h, r);
                for (&o, 0..) |*x, i| x.* += @as(V8, @splat(w)) * lanes(v, i);
            }
            const l: V8 = @splat(host.sum(p));
            for (o, 0..) |x, i| out[8 * i ..][0..8].* = x / l;
            return;
        };
        const l = spec.sumIn(ac, order, p);
        for (out, 0..) |*o, d| {
            for (terms, p, rows) |*x, w, r| x.* = w * self.vrow(h, r)[d];
            o.* = spec.sumIn(ac, order, terms) / l;
        }
    }

    fn outputs(self: *Gather, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const n = self.shape.k * RATIO + RATIO;
        const buf = try self.rig.a.alloc(f64, 2 * n);
        defer self.rig.a.free(buf);
        for (0..self.hq) |h| for (0..self.shape.rows) |s| {
            const L = self.off[s + 1] - self.off[s];
            self.exact(h, s, acc, order, buf[0..L], buf[n..][0..L], out[(h * self.shape.rows + s) * BD ..][0..BD]);
        };
    }

    pub fn reference(self: *Gather, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.outputs(null, .sequential, want);
    }

    pub fn simulate(self: *Gather, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputs(acc, order, out);
    }

    /// Per (token, head): o = sum(p v) / sum(p) over the exact weights p = 2^(t - max t). The kernel's weight is
    /// p (1 + delta) up to a factor common to every key: delta prices the score's error, the subtractions against
    /// the running max (which climbs by at most the scores' range), each exp2 and each rescale. NAX's two-half P
    /// adds 2^-22 p + 2^-25 to the values' weights; a flushed exp2 adds 2^-126.
    pub fn check(self: *Gather, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const out = self.rig.outputBytes();
        const n = self.shape.k * RATIO + RATIO;
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        var got: [BD]f64 = undefined;
        var want: [BD]f64 = undefined;
        var allow: [BD]f64 = undefined;
        var num: [BD]f64 = undefined;
        var mag: [BD]f64 = undefined;
        var planted: usize = 0;
        for (0..self.hq) |h| for (0..self.shape.rows) |s| {
            const base = (h * self.shape.rows + s) * BD;
            for (&got, 0..) |*g, d| g.* = spec.read(.bf16, out, base + d);
            const rows = self.visibleRows(s);
            const L = rows.len;
            const sc = self.scores(h, s);
            const p = buf[0..L];
            const delta = buf[n..][0..L];
            self.exact(h, s, null, .sequential, p, buf[2 * n ..][0..L], &want);
            var hi: f64 = -std.math.inf(f64);
            var lo: f64 = std.math.inf(f64);
            var dmax: f64 = 0;
            for (sc[0], sc[1]) |x, e| {
                hi = @max(hi, x);
                lo = @min(lo, x);
                dmax = @max(dmax, e);
            }
            const tiles: f64 = @floatFromInt(@max((L + BK - 1) / BK, self.steps(s)));
            const eta = std.math.exp2(2 * U * (hi - lo + 2 * dmax)) * std.math.pow(f64, 1 + EXP2_ERR, tiles + 1) * std.math.pow(f64, 1 + U, tiles) - 1;
            const g = spec.gamma(@as(f64, @floatFromInt(L)) + 2 * tiles + 2, U);
            var l_lo: f64 = 0;
            var l_hi: f64 = 0;
            for (delta, p, sc[1]) |*dl, w, e| {
                dl.* = std.math.exp2(e) * (1 + eta) - 1;
                l_lo += w * (1 - dl.*);
                l_hi += w * (1 + dl.*);
            }
            var nv: [BD / 8]V8 = @splat(@splat(0));
            var mv: [BD / 8]V8 = @splat(@splat(0));
            for (p, delta, rows) |w, dl, r| {
                const piece: V8 = @splat(0x1p-126 + (if (self.nax()) 0x1p-22 * w + 0x1p-25 else 0));
                const wd: V8 = @splat(w * dl);
                const wm: V8 = @splat(w * (1 + dl));
                const v = self.vrow(h, r);
                for (&nv, &mv, 0..) |*nu, *mg, i| {
                    const x = lanes(v, i);
                    nu.* += wd * @abs(x - lanes(&want, i)) + piece * @abs(x);
                    mg.* += wm * @abs(x);
                }
            }
            for (nv, mv, 0..) |x, y, i| {
                num[8 * i ..][0..8].* = x;
                mag[8 * i ..][0..8].* = y;
            }
            const flushed = 0x1p-126 * @as(f64, @floatFromInt(L));
            for (&allow, want, num, mag) |*al, o, nu, mg| {
                const e1 = (nu + flushed * @abs(o) + g * (mg + @abs(o) * l_hi)) / (l_lo * (1 - g));
                const e2 = e1 + 2 * U * (@abs(o) + e1);
                al.* = e2 + 0x1p-8 * (@abs(o) + e2) + 0x1p-134;
            }
            for (want) |x| {
                if (spec.classOf(x) != .finite) planted += 1;
            }
            var why: [200]u8 = undefined;
            if (host.within(&why, if (at == .nonfinite) .repeat else at, &got, &want, &allow)) |w| {
                return std.fmt.bufPrint(&self.msg, "token {d} head {d}: {s}", .{ s, h, w }) catch &self.msg;
            }
        };
        if (at == .nonfinite and planted == 0) return "the planted values leave every output finite: no proof";
        return null;
    }

    /// The shipped wrapper on the same operands, its NAX and paired arms forced on or off.
    fn wrapper(self: *Gather) ![]const u8 {
        const prev_nax = gather.qsa_nax_override;
        const prev_pair = gather.qsa_pair_override;
        defer {
            gather.qsa_nax_override = prev_nax;
            gather.qsa_pair_override = prev_pair;
        }
        gather.qsa_nax_override = self.nax();
        gather.qsa_pair_override = self.arm == .pair;
        const out = if (self.kv != .dense) blk: {
            const view: DenseKVView = .{
                .k = .{ .ctx = null },
                .v = .{ .ctx = null },
                .owned = false,
                .k_triple_q = self.args[1],
                .k_triple_scales = self.args[2],
                .k_triple_biases = self.args[3],
                .v_triple_q = self.args[4],
                .v_triple_scales = self.args[5],
                .v_triple_biases = self.args[6],
                .has_quant_triple = true,
                .bits = @intCast(bitsOf(self.kv)),
                .group_size = GS,
            };
            break :blk (try gather.gatherQsa256Quant(self.rig.stream(), self.args[0], &view, SCALE, self.args[8], RATIO)) orelse return error.Declined;
        } else if (self.two_seg)
            (try gather.gatherQsa256TwoSeg(self.rig.stream(), self.args[0], self.args[1], self.args[2], self.args[3], self.args[4], SCALE, self.args[6], RATIO)) orelse return error.Declined
        else
            (try gather.gatherQsa256(self.rig.stream(), self.args[0], self.args[1], self.args[2], SCALE, self.args[4], RATIO)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(out);
        try std.testing.expectEqual(self.nax(), gather.qsa_gather_used_nax);
        try std.testing.expectEqual(self.paired(), gather.qsa_gather_used_pair);
        return self.rig.bytesOf(&.{out});
    }
};

fn depth(shape: Shape) usize {
    // The longest sum: every visible key, plus a rescale a tile.
    const L = shape.k * RATIO + RATIO;
    return L + 2 * (L / BK + 1);
}

/// Flash Next prefill: a chunk just past the budget and one deep in a long prompt (full 512-block selections), a
/// short prompt below it (every complete block selected), each token's tail 0..3 keys. Tokens are independent
/// threadgroups, so a few stand in for a 2048-token chunk; NAX takes chunks from 16 tokens.
const served: []const Shape = &.{ .{ .rows = 8, .n = 2100, .k = 512 }, .{ .rows = 4, .n = 8192, .k = 512 }, .{ .rows = 16, .n = 700, .k = 512 } };
/// Paired (NAX from 16 tokens): an odd count leaves a pair's last token alone; a deep chunk's random picks barely overlap.
const pair_served: []const Shape = &.{ .{ .rows = 16, .n = 2100, .k = 512 }, .{ .rows = 16, .n = 700, .k = 512 }, .{ .rows = 17, .n = 2100, .k = 512 }, .{ .rows = 17, .n = 8192, .k = 512 } };

const inf_nan: spec.Known = .{ .gate = .nonfinite, .finding = "P reaches the tensor unit as two half pieces summing to it; a weight exact in half leaves a zero second piece, and zero times an infinite value is NaN: an infinite value comes out NaN where float64 gives the infinity" };

/// Flash Next's 24 query heads and Qwen4's 16, each over 2 kv heads; the stock kernel pairs Qwen4's.
const cases = [_]struct { hq: usize, arm: Arm }{
    .{ .hq = 24, .arm = .stock },
    .{ .hq = 24, .arm = .nax },
    .{ .hq = 16, .arm = .stock },
    .{ .hq = 16, .arm = .pair },
    .{ .hq = 16, .arm = .nax },
};

const range_launch: metal.Launch = .{
    .name = "msv_qsa_nax_range",
    .inputs = &.{ "q", "k", "v", "scl", "blocks" },
    .outputs = &.{ "pacc", "pml" },
    .source = gather.QSA_NAX_SOURCE,
    .header = gather.QSA_NAX_RANGE_HEADER,
    .contiguous = false,
    .tg_bytes = gather.qsa_nax_pair_tg_bytes,
    .offline = false,
    .min_gen = 17,
};

const range_launch_2seg: metal.Launch = blk: {
    var launch = range_launch;
    launch.name = "msv_qsa_nax_range_2seg";
    launch.inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" };
    launch.header = gather.QSA_NAX_RANGE_2SEG_HEADER;
    break :blk launch;
};

const range_launch_quant: metal.Launch = blk: {
    var launch = range_launch;
    launch.name = "msv_qsa_nax_range_q";
    launch.inputs = &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "blocks" };
    launch.header = gather.QSA_NAX_RANGE_QUANT_HEADER;
    break :blk launch;
};

const range_combine_launch: metal.Launch = .{
    .name = "msv_qsa_nax_range_combine",
    .inputs = &.{ "pacc", "pml" },
    .outputs = &.{"out"},
    .source = gather.QSA_NAX_RANGE_COMBINE_SOURCE,
    .header = "",
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

// Planted control: skips the last slice in combine so gate `.shapes` must fail.
const range_combine_bad_source: [:0]const u8 = blk: {
    const src = gather.QSA_NAX_RANGE_COMBINE_SOURCE;
    const needle = "for (int s = 0; s < NSPLIT; ++s) {\n    const float f = sc[s];";
    const repl = "for (int s = 0; s < NSPLIT - 1; ++s) {\n    const float f = sc[s];";
    const idx = std.mem.indexOf(u8, src, needle) orelse @compileError("needle missing in qsa_nax_range_combine.metal");
    break :blk src[0..idx] ++ repl ++ src[idx + needle.len ..];
};

const range_combine_bad_launch: metal.Launch = .{
    .name = "msv_qsa_nax_range_combine_bad_slice",
    .inputs = &.{ "pacc", "pml" },
    .outputs = &.{"out"},
    .source = range_combine_bad_source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const range_served: []const Shape = &.{ .{ .rows = 16, .n = 2100, .k = 512 }, .{ .rows = 17, .n = 8192, .k = 512 } };

fn registerRange(set: *kc.Set) !void {
    for ([_]bool{ false, true }) |two_seg| {
        var k = Gather.init(set.a, .range, 16);
        k.two_seg = two_seg;
        try set.add(Gather, k, .{
            .name = if (two_seg) "qsa_nax_range_2seg bf16, 16 heads (shared-prefix QSA prefill, NAX)" else "qsa_nax_range bf16, 16 heads (SLC range-sliced QSA prefill, NAX)",
            .accum = .f32,
            .depth = depth,
            .ops = 3,
            .out = .bf16,
            .served = range_served,
            .known = inf_nan,
            .nax = true,
        }, null);
    }
    inline for (.{ Kv.q8, Kv.q4 }) |kv| {
        try set.add(Gather, .initQuant(set.a, .range, 16, kv), .{
            .name = "qsa_nax_range_q " ++ switch (kv) {
                .q8 => "8-bit (g64)",
                .q4 => "4-bit (g64)",
                .dense => unreachable,
            } ++ ", 16 heads (SLC range-sliced QSA prefill, NAX)",
            .accum = .f32,
            .depth = depth,
            .ops = 3,
            .out = .bf16,
            .served = range_served,
            .known = inf_nan,
            .nax = true,
        }, null);
    }
    try set.add(Gather, .init(set.a, .range_bad, 16), .{
        .name = "control: qsa_nax_range_combine dropping last slice",
        .accum = .f32,
        .depth = depth,
        .ops = 3,
        .out = .bf16,
        .served = &.{.{ .rows = 16, .n = 8192, .k = 512 }},
        .known = inf_nan,
        .nax = true,
    }, .shapes);
}

pub fn register(set: *kc.Set) !void {
    inline for (cases) |c| {
        const is_nax = c.arm == .nax;
        try set.add(Gather, .init(set.a, c.arm, c.hq), .{
            .name = std.fmt.comptimePrint("{s} bf16, {d} heads (gathered QSA prefill attention{s})", .{ if (is_nax) "qsa_nax_precise" else "attn_qsa256", c.hq, switch (c.arm) {
                .stock => "",
                .pair => ", two tokens a threadgroup",
                .nax => ", NAX",
                .range, .range_bad => unreachable,
            } }),
            .accum = .f32,
            .depth = depth,
            // The reciprocal of the denominator and the product with it.
            .ops = 2,
            .out = .bf16,
            .served = if (c.arm == .stock) served else pair_served,
            .known = if (is_nax) inf_nan else null,
            .nax = is_nax,
        }, null);
    }
    try registerRange(set);
    inline for ([_]struct { hq: usize, arm: Arm }{
        .{ .hq = 16, .arm = .stock },
        .{ .hq = 16, .arm = .pair },
        .{ .hq = 16, .arm = .nax },
    }) |c| {
        const is_nax = c.arm == .nax;
        try set.add(Gather, .initTwoSeg(set.a, c.arm, c.hq), .{
            .name = std.fmt.comptimePrint("{s}_2seg bf16, {d} heads (shared-prefix QSA prefill{s})", .{ if (is_nax) "qsa_nax_precise" else "attn_qsa256", c.hq, switch (c.arm) {
                .stock => "",
                .pair => ", paired",
                .nax => ", NAX",
                .range, .range_bad => unreachable,
            } }),
            .accum = .f32,
            .depth = depth,
            .ops = 2,
            .out = .bf16,
            .served = if (c.arm == .stock) served else pair_served,
            .known = if (is_nax) inf_nan else null,
            .nax = is_nax,
        }, null);
    }
    inline for (.{ Kv.q8, Kv.q4 }) |kv| {
        inline for ([_]struct { hq: usize, arm: Arm }{
            .{ .hq = 16, .arm = .stock },
            .{ .hq = 16, .arm = .pair },
            .{ .hq = 16, .arm = .nax },
        }) |c| {
            const is_nax = c.arm == .nax;
            try set.add(Gather, .initQuant(set.a, c.arm, c.hq, kv), .{
                .name = std.fmt.comptimePrint("{s}_q {d}-bit (g64), {d} heads (quantized QSA prefill{s})", .{ if (is_nax) "qsa_nax_precise" else "attn_qsa256", comptime bitsOf(kv), c.hq, switch (c.arm) {
                    .stock => "",
                    .pair => ", paired",
                    .nax => ", NAX",
                    .range, .range_bad => unreachable,
                } }),
                .accum = .f32,
                .depth = depth,
                .ops = 2,
                .out = .bf16,
                .served = if (c.arm == .stock) served else pair_served,
                .known = if (is_nax) inf_nan else null,
                .nax = is_nax,
            }, null);
        }
    }
}

// ── tests ──

test "kernel contract qwen4_exp: qsa_nax_range passes device gates, catches control, and matches wrapper byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!gather.qsaNaxEnabled() or !device.naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try registerRange(&set);
    var tally = kc.gates.Tally{};
    try kc.gates.runAll(a, set.kernels.items, 0x51C_0004, &tally);
    try std.testing.expectEqual(@as(usize, 4), tally.passed);
    try std.testing.expectEqual(@as(usize, 1), tally.caught);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());

    // Byte-for-byte wrapper drift guard against gather.qsaNaxRangeSplit.
    for ([_]bool{ false, true }) |two_seg| {
        var k = Gather.init(a, .range, 16);
        defer k.deinit();
        k.two_seg = two_seg;
        for (range_served) |shape| {
            try std.testing.expect(try k.prepare(shape, .random, 9));
            try k.run();
            const ours = try a.dupe(u8, k.rig.outputBytes());
            defer a.free(ours);
            const qs = mlx.getShape(k.args[0]);
            const theirs_arr = try gather.qsaNaxRangeSplit(k.rig.stream(), k.args[0..k.n_args], qs, HK, 8, 4);
            defer _ = mlx.mlx_array_free(theirs_arr);
            const theirs = try k.rig.bytesOf(&.{theirs_arr});
            try std.testing.expectEqualSlices(u8, theirs, ours);
        }
    }
    inline for (.{ Kv.q8, Kv.q4 }) |kv| {
        var k = Gather.initQuant(a, .range, 16, kv);
        defer k.deinit();
        for (range_served) |shape| {
            try std.testing.expect(try k.prepare(shape, .random, 19 + bitsOf(kv)));
            try k.run();
            const ours = try a.dupe(u8, k.rig.outputBytes());
            defer a.free(ours);
            const qs = mlx.getShape(k.args[0]);
            const theirs_arr = try gather.qsaNaxRangeSplitQuant(k.rig.stream(), k.args[0..k.n_args], qs, HK, 8, 4, @intCast(bitsOf(kv)), GS);
            defer _ = mlx.mlx_array_free(theirs_arr);
            const theirs = try k.rig.bytesOf(&.{theirs_arr});
            try std.testing.expectEqualSlices(u8, theirs, ours);
        }
    }
}

test "kernel contract qwen4_exp: the declared gathered-attention launches are the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    inline for (cases) |c| if (c.arm != .nax or (gather.qsaNaxEnabled() and device.naxAvailable())) {
        var k = Gather.init(a, c.arm, c.hq);
        defer k.deinit();
        for (if (c.arm == .stock) served else pair_served) |shape| {
            try std.testing.expect(try k.prepare(shape, .random, 4));
            try k.run();
            const ours = try a.dupe(u8, k.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try k.wrapper(), ours);
        }
    };
    inline for ([_]struct { hq: usize, arm: Arm }{
        .{ .hq = 16, .arm = .stock },
        .{ .hq = 16, .arm = .pair },
        .{ .hq = 16, .arm = .nax },
    }) |c| if (c.arm != .nax or (gather.qsaNaxEnabled() and device.naxAvailable())) {
        var k = Gather.initTwoSeg(a, c.arm, c.hq);
        defer k.deinit();
        for (if (c.arm == .stock) served else pair_served) |shape| {
            try std.testing.expect(try k.prepare(shape, .random, 14));
            try k.run();
            const ours = try a.dupe(u8, k.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try k.wrapper(), ours);
        }
    };
    inline for (.{ Kv.q8, Kv.q4 }) |kv| {
        inline for ([_]struct { hq: usize, arm: Arm }{
            .{ .hq = 16, .arm = .stock },
            .{ .hq = 16, .arm = .pair },
            .{ .hq = 16, .arm = .nax },
        }) |c| if (c.arm != .nax or (gather.qsaNaxEnabled() and device.naxAvailable())) {
            var k = Gather.initQuant(a, c.arm, c.hq, kv);
            defer k.deinit();
            for (if (c.arm == .stock) served else pair_served) |shape| {
                try std.testing.expect(try k.prepare(shape, .random, 24 + bitsOf(kv)));
                try k.run();
                const ours = try a.dupe(u8, k.rig.outputBytes());
                defer a.free(ours);
                try std.testing.expectEqualSlices(u8, try k.wrapper(), ours);
            }
        };
    }
}
