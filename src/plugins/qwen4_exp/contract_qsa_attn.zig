//! The fused QSA sparse attention at verify widths (2..15 tokens) in the kernel contract: a split-K pass over each
//! token's own selected blocks and tail (`msv_attn_qsa256_dsplit` on a bf16 cache, `msv_attn_qsa256_qsplit` on
//! the 8- and 4-bit affine cache, unpacked in the kernel), then `msv_attn_qsa256_qmerge`. The split pass is held to
//! float64 per (token, head, split) on the kernel's own running max: the max within the scores' bound, l and the
//! unnormalized output within each weight's score, exp2 and rescale errors and the sums. The quantized cache's
//! values are the kernel's own bf16 dequant (an exact product, one f32 add, one bf16 store), reproduced on the host.
//! The merge is held to float64 on its inputs. Chained, the launches are `qsaSparseAttn`'s bytes. Split: rows =
//! tokens, n = kv, k = the selection width; merge: rows = tokens, n = 256, k = splits. Flash Next's heads.

const std = @import("std");
const device = @import("../../mlx/device.zig");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const host = @import("../../sdk/testing/kernel_contract/host.zig");
const sparse = @import("qsa/sparse_attn.zig");
const gather = @import("qsa/gather.zig");
const qsa_decode = @import("../../sdk/blocks/attention/sparse_block/decode.zig");
const DenseKVView = @import("../../sdk/blocks/attention/kv_view.zig").DenseKVView;

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const BD = 256;
const HQ = 24;
const HK = 2;
const GQA = HQ / HK;
const NSG = (GQA + 7) / 8;
const RATIO = 4;
const GS = 64;
const SCALE: f32 = 1.0 / 16.0;
const LOG2E: f64 = 1.44269504088896340736;
const SENTINEL: f64 = std.math.maxInt(i32);
const BK: usize = sparse.QSA_ATTN_BK;
const NS: usize = sparse.QSA_ATTN_NSPLIT_DEFAULT;
const U: f64 = 0x1p-24;
/// exp2's relative error, priced at 16 f32 ulps.
const EXP2_ERR: f64 = 0x1p-20;
/// A score's chain: the 256 products' f32 sums in any order, then the f32 scale (two roundings and the constant's).
const SCORE_DEPTH = BD + 3;
/// Rows of the cache past kv: the views the kernels read are strided.
const SPARE = 64;

const V8 = @Vector(8, f64);

fn lanes(x: []const f64, i: usize) V8 {
    return x[8 * i ..][0..8].*;
}

/// The cache: bf16, affine at 8 or 4 bits (group 64), or symmetric int8 (group 16, fp16 scales).
const Kv = enum { dense, q8, q4, sym8 };

fn bitsOf(kv: Kv) u32 {
    return switch (kv) {
        .dense => 16,
        .q8, .sym8 => 8,
        .q4 => 4,
    };
}

fn gsOf(kv: Kv) usize {
    return switch (kv) {
        .sym8 => 16,
        else => GS,
    };
}

const split_tg = (BK + 8) * BD * 2;

const nax_split_launch: metal.Launch = .{
    .name = "msv_qsa_nax_split",
    .inputs = &.{ "q", "k", "v", "scl", "blocks" },
    .outputs = &.{ "pacc", "pml" },
    .source = gather.QSA_NAX_SOURCE,
    .header = sparse.QSA_NAX_SPLIT_HEADER,
    .contiguous = false,
    .tg_bytes = sparse.qsa_nax_split_tg_bytes,
    .offline = false,
    .min_gen = 17,
};

const nax_split_2seg_launch: metal.Launch = .{
    .name = "msv_qsa_nax_split_2seg",
    .inputs = &.{ "q", "pk", "pv", "k", "v", "scl", "blocks" },
    .outputs = &.{ "pacc", "pml" },
    .source = gather.QSA_NAX_SOURCE,
    .header = sparse.QSA_NAX_SPLIT_2SEG_HEADER,
    .contiguous = false,
    .tg_bytes = sparse.qsa_nax_split_tg_bytes,
    .offline = false,
    .min_gen = 17,
};

const dsplit_2seg_launch: metal.Launch = .{
    .name = "msv_attn_qsa256_dsplit_2seg",
    .inputs = &.{ "q", "scl", "blocks", "kq", "vq", "pk", "pv" },
    .outputs = &.{ "pacc", "pml" },
    .source = sparse.QSA_ATTN_D_2SEG_SOURCE,
    .header = gather.ATTN_QSA256_2SEG_HEADER,
    .contiguous = false,
    .tg_bytes = split_tg,
    .m1 = 1024,
    .m2 = 1024,
};

const split_launches = [_]metal.Launch{
    .{ .name = "msv_attn_qsa256_dsplit", .inputs = &.{ "q", "scl", "blocks", "kq", "vq" }, .outputs = &.{ "pacc", "pml" }, .source = sparse.QSA_ATTN_D_SOURCE, .header = gather.ATTN_QSA256_KERNEL_HEADER, .contiguous = false, .tg_bytes = split_tg, .m1 = 1024, .m2 = 1024 },
    .{ .name = "msv_attn_qsa256_qsplit", .inputs = &.{ "q", "scl", "blocks", "kq", "ksc", "kbi", "vq", "vsc", "vbi" }, .outputs = &.{ "pacc", "pml" }, .source = sparse.QSA_ATTN_Q_SOURCE, .header = gather.ATTN_QSA256_KERNEL_HEADER, .contiguous = false, .tg_bytes = split_tg, .m1 = 1024, .m2 = 1024 },
    .{ .name = "msv_attn_qsa256_sym8_split", .inputs = &.{ "q", "scl", "blocks", "kq", "ksc", "vq", "vsc" }, .outputs = &.{ "pacc", "pml" }, .source = sparse.QSA_ATTN_SYM8_SOURCE, .header = gather.ATTN_QSA256_KERNEL_HEADER, .contiguous = false, .tg_bytes = split_tg, .m1 = 1024, .m2 = 1024 },
};

const slots_launch: metal.Launch = .{
    .name = "msv_attn_qsa256_qsplit_slots",
    .inputs = &(.{ "q", "scl", "blocks" } ++ slotNames() ++ .{"meta"}),
    .outputs = &.{ "pacc", "pml" },
    .source = sparse.QSA_ATTN_SLOTS_SOURCE,
    .header = gather.ATTN_QSA256_KERNEL_HEADER,
    .contiguous = false,
    .tg_bytes = split_tg,
    .m1 = 1024,
    .m2 = 1024,
};

const sym8_slots_launch: metal.Launch = .{
    .name = "msv_attn_qsa256_sym8_slots",
    .inputs = &(.{ "q", "scl", "blocks" } ++ sym8SlotNames() ++ .{"meta"}),
    .outputs = &.{ "pacc", "pml" },
    .source = sparse.QSA_ATTN_SYM8_SLOTS_SOURCE,
    .header = gather.ATTN_QSA256_KERNEL_HEADER,
    .contiguous = false,
    .tg_bytes = split_tg,
    .m1 = 1024,
    .m2 = 1024,
};

const dslots_launch: metal.Launch = .{
    .name = "msv_attn_qsa256_dsplit_slots",
    .inputs = &(.{ "q", "scl", "blocks" } ++ denseSlotNames() ++ .{"meta"}),
    .outputs = &.{ "pacc", "pml" },
    .source = sparse.QSA_ATTN_DSLOTS_SOURCE,
    .header = gather.ATTN_QSA256_KERNEL_HEADER,
    .contiguous = false,
    .tg_bytes = split_tg,
    .m1 = 1024,
    .m2 = 1024,
};

const dec_sym8_parts_launch: metal.Launch = .{
    .name = "msv_qsa_dec_parts_sym8",
    .inputs = &.{ "q", "scl", "blocks", "kq", "ksc", "vq", "vsc", "place" },
    .outputs = &.{ "pacc", "pml" },
    .source = sparse.QSA_DECODE_SYM8_PARTS_SOURCE,
    .header = sparse.QSA_DECODE_SYM8_HEADER,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const dec_sym8_merge_launch: metal.Launch = .{
    .name = "msv_qsa_dec_merge_sym8",
    .inputs = &.{ "pacc", "pml" },
    .outputs = &.{"out"},
    .source = qsa_decode.MERGE_SOURCE,
    .header = sparse.QSA_DECODE_SYM8_HEADER,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

/// Each slot's six cache arrays, slot-major.
fn slotNames() [24][*:0]const u8 {
    var nm: [24][*:0]const u8 = undefined;
    for (0..24) |i| nm[i] = std.fmt.comptimePrint("{s}{d}", .{ ([_][]const u8{ "kq", "ksc", "kbi", "vq", "vsc", "vbi" })[i % 6], i / 6 });
    return nm;
}

/// Each sym8 slot's four cache arrays, slot-major.
fn sym8SlotNames() [4 * sparse.QSA_ATTN_SYM8_SLOTS_MAX][*:0]const u8 {
    var nm: [4 * sparse.QSA_ATTN_SYM8_SLOTS_MAX][*:0]const u8 = undefined;
    for (0..4 * sparse.QSA_ATTN_SYM8_SLOTS_MAX) |i| nm[i] = std.fmt.comptimePrint("{s}{d}", .{ ([_][]const u8{ "kq", "ksc", "vq", "vsc" })[i % 4], i / 4 });
    return nm;
}

/// Each dense slot's (kq, vq) pair, slot-major.
fn denseSlotNames() [2 * sparse.QSA_ATTN_DSLOTS_MAX][*:0]const u8 {
    var nm: [2 * sparse.QSA_ATTN_DSLOTS_MAX][*:0]const u8 = undefined;
    for (0..sparse.QSA_ATTN_DSLOTS_MAX) |i| {
        nm[2 * i] = std.fmt.comptimePrint("kq{d}", .{i});
        nm[2 * i + 1] = std.fmt.comptimePrint("vq{d}", .{i});
    }
    return nm;
}

const merge_launch: metal.Launch = .{ .name = "msv_attn_qsa256_qmerge", .inputs = &.{ "pacc", "pml" }, .outputs = &.{"out"}, .source = sparse.QSA_ATTN_MERGE_SOURCE, .header = gather.ATTN_QSA256_KERNEL_HEADER, .contiguous = false, .tg_bytes = 0, .m1 = 1024, .m2 = 1024 };

/// One K or V cache as the kernels bind it: the values the attention reads (bf16, or the dequantized codes), and
/// for the affine scheme its codes, scales and biases.
const Cache = struct {
    vals: []f64 = &.{},
    codes: []u8 = &.{},
    scales: []f64 = &.{},
    biases: []f64 = &.{},
};

const Split = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    kv: Kv,
    nax: bool = false,
    two_seg: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    k: Cache = .{},
    v: Cache = .{},
    blocks: []f64 = &.{},
    /// Token s's visible cache rows are `rows[off[s]..off[s + 1]]`; head h's scores of them (log2 units) and their
    /// bounds sit at `h * off[tokens] + off[s]` in `t` and `dt`.
    off: []usize = &.{},
    rows: []usize = &.{},
    t: []f64 = &.{},
    dt: []f64 = &.{},
    args: [9]mlx.mlx_array = undefined,
    n_args: usize = 0,
    views: [6]mlx.mlx_array = @splat(.{ .ctx = null }),
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, kv: Kv) Split {
        const idx: usize = switch (kv) {
            .dense => 0,
            .q8, .q4 => 1,
            .sym8 => 2,
        };
        return .{ .rig = metal.Rig.init(a), .launch = &split_launches[idx], .kv = kv, .arena = .init(a) };
    }

    fn initNax(a: std.mem.Allocator) Split {
        return .{ .rig = metal.Rig.init(a), .launch = &nax_split_launch, .kv = .dense, .nax = true, .arena = .init(a) };
    }

    fn initDenseTwoSeg(a: std.mem.Allocator, nax: bool) Split {
        return .{ .rig = metal.Rig.init(a), .launch = if (nax) &nax_split_2seg_launch else &dsplit_2seg_launch, .kv = .dense, .nax = nax, .two_seg = true, .arena = .init(a) };
    }

    fn nsFor(self: *const Split, rows: usize) usize {
        return if (self.nax) @intCast(sparse.qsaNaxSplitNSplit(@intCast(rows))) else NS;
    }

    fn tileK(self: *const Split) usize {
        return if (self.nax) gather.QSA_NAX_TILE_KEYS else BK;
    }

    pub fn deinit(self: *Split) void {
        self.dropViews();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn dropViews(self: *Split) void {
        for (&self.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    fn cap(self: *const Split) usize {
        return self.shape.n + SPARE;
    }

    /// The wrapper's split pass: one threadgroup a (token, kv head, split), NSG simdgroups of 8 heads (or 2 halves for NAX).
    pub fn geometry(self: *const Split, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > 15 or shape.n < shape.rows or shape.k < 1 or shape.rows * shape.k < 8) return null;
        if (self.nax and (shape.rows < 2 or shape.k != gather.QSA_NAX_TOPK)) return null;
        const s: c_int = @intCast(shape.rows);
        const nsp: c_int = @intCast(self.nsFor(shape.rows));
        if (self.nax) {
            var g = metal.Geometry{ .grid = .{ s * 32, HK * 2, nsp }, .tg = .{ 32, 2, 1 } };
            g.out(&.{ HQ, s, nsp, BD }, .float32);
            g.out(&.{ HQ, s, nsp, 2 }, .float32);
            g.int("GQA", GQA);
            g.int("PAIR", 0);
            g.int("NSPLIT", nsp);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ s * 32, HK * NSG, nsp }, .tg = .{ 32, NSG, 1 } };
        g.out(&.{ HQ, s, nsp, BD }, .float32);
        g.out(&.{ HQ, s, nsp, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("NSG", NSG);
        g.int("BK", @as(c_int, BK));
        g.int("RATIO", RATIO);
        if (self.kv == .sym8) {
            g.int("GS", @as(c_int, @intCast(gsOf(self.kv))));
        } else if (self.kv != .dense) {
            g.int("BITS", bitsOf(self.kv));
            g.int("GS", GS);
        }
        g.int("NSPLIT", nsp);
        return g;
    }

    fn visibleRows(self: *const Split, s: usize) []const usize {
        return self.rows[self.off[s]..self.off[s + 1]];
    }

    /// A cache of random bf16 values, or of random codes under random bf16 scales and biases (each group's values
    /// near [-2, 2]); its values are what the kernel reads.
    fn fillCache(self: *Split, a: std.mem.Allocator, rng: std.Random, c: *Cache) !void {
        const n = HK * self.cap() * BD;
        c.vals = try a.alloc(f64, n);
        if (self.kv == .dense) {
            for (c.vals) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
            return;
        }
        if (self.kv == .sym8) {
            const gs = gsOf(self.kv);
            c.codes = try a.alloc(u8, n);
            c.scales = try a.alloc(f64, n / gs);
            c.biases = &.{};
            for (c.codes) |*x| {
                const v: i8 = @intCast(rng.intRangeAtMost(i32, -127, 127));
                x.* = @bitCast(v);
            }
            for (c.scales) |*sc| sc.* = host.rt(.float16, 0.004 + 0.016 * rng.float(f64));
            return;
        }
        const top: f64 = @floatFromInt((@as(u32, 1) << @intCast(bitsOf(self.kv))) - 1);
        c.codes = try a.alloc(u8, n);
        c.scales = try a.alloc(f64, n / GS);
        c.biases = try a.alloc(f64, n / GS);
        for (c.codes) |*x| x.* = @intCast(rng.uintAtMost(u32, @intFromFloat(top)));
        for (c.scales, c.biases) |*sc, *b| {
            sc.* = host.rt(.bfloat16, (4 / top) * (0.5 + rng.float(f64)));
            b.* = host.rt(.bfloat16, -2 + rng.float(f64));
        }
    }

    /// The kernel's dequant: bf16(int8 * sanitized fp16 scale) for sym8, or bf16(code * scale + bias) for affine.
    fn dequant(self: *const Split, c: *Cache) void {
        if (c.codes.len == 0) return;
        if (self.kv == .sym8) {
            const gs = gsOf(self.kv);
            for (c.vals, c.codes, 0..) |*x, q, i| {
                const raw_sc = c.scales[i / gs];
                const sc: f64 = if (std.math.isFinite(raw_sc)) raw_sc else 0.0;
                const q_i8: i8 = @bitCast(q);
                const f: f32 = @floatCast(@as(f64, @floatFromInt(q_i8)) * sc);
                x.* = host.rt(.bfloat16, f);
            }
            return;
        }
        for (c.vals, c.codes, 0..) |*x, q, i| {
            const f: f32 = @floatCast(@as(f64, @floatFromInt(q)) * c.scales[i / GS] + c.biases[i / GS]);
            x.* = host.rt(.bfloat16, f);
        }
    }

    /// Random q and caches, each token a sorted random selection of its complete blocks (all of them below the
    /// width), INT_MAX after. Stress: q 0 (every score 0, every weight 1), every token the first blocks, and each
    /// 16-key tile of V's first 2048 rows mirrored down every column (8 big values, then their negatives with a
    /// small offset): any split, whole tiles, sums to a small integer past fp16 and off bf16's grid, fp32 exact in
    /// any order; the rows after hold 3. Non-finite: a NaN in head 0's q at token 0, a +Inf in kv head 1's first key
    /// token 0 sees, a -Inf in kv head 0's value at token 0's own key (the bf16 cache; the affine one gets a NaN
    /// scale on K and a +Inf bias on V instead).
    pub fn prepare(self: *Split, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        try self.fillHost(shape, fill, seed);
        self.rig.reset();
        self.dropViews();
        self.args[0] = try self.rig.input(.bfloat16, &.{ 1, HQ, @intCast(shape.rows), BD }, self.q);
        self.args[1] = try self.rig.input(.float32, &.{1}, &.{SCALE});
        self.args[2] = try self.rig.input(.int32, &.{ 1, @intCast(shape.rows), @intCast(shape.k) }, self.blocks);
        self.n_args = 3 + try self.bindCaches(&self.rig, &self.views, self.args[3..]);
        return true;
    }

    /// The host operands at `shape` (the scores and their bounds included), nothing bound.
    fn fillHost(self: *Split, shape: Shape, fill: spec.Fill, seed: u64) !void {
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.q = try a.alloc(f64, HQ * shape.rows * BD);
        for (self.q) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        try self.fillCache(a, rng, &self.k);
        try self.fillCache(a, rng, &self.v);
        self.blocks = try a.alloc(f64, shape.rows * shape.k);
        @memset(self.blocks, SENTINEL);
        const pool = try a.alloc(usize, shape.n / RATIO + 1);
        self.off = try a.alloc(usize, shape.rows + 1);
        var total: usize = 0;
        for (0..shape.rows) |s| {
            const p = shape.n - shape.rows + s;
            const complete = (p + 1) / RATIO;
            for (pool[0..complete], 0..) |*b, i| b.* = i;
            if (fill != .stress) rng.shuffle(usize, pool[0..complete]);
            const picks = @min(complete, shape.k);
            const row = self.blocks[s * shape.k ..][0..picks];
            for (row, pool[0..picks]) |*x, b| x.* = @floatFromInt(b);
            std.mem.sort(f64, row, {}, std.sort.asc(f64));
            self.off[s] = total;
            total += picks * RATIO + p + 1 - complete * RATIO;
        }
        self.off[shape.rows] = total;
        self.rows = try a.alloc(usize, total);
        for (0..shape.rows) |s| {
            const p = shape.n - shape.rows + s;
            const complete = (p + 1) / RATIO;
            const sel = @min(complete, shape.k) * RATIO;
            for (self.rows[self.off[s]..self.off[s + 1]], 0..) |*r, vi| {
                r.* = if (vi < sel) @as(usize, @intFromFloat(self.blocks[s * shape.k + vi / RATIO])) * RATIO + vi % RATIO else complete * RATIO + vi - sel;
            }
        }
        if (fill == .stress) {
            @memset(self.q, 0);
            try self.stressV(rng);
        }
        if (fill == .nonfinite) {
            const own = self.visibleRows(0);
            self.q[3] = std.math.nan(f64);
            const kat = (1 * self.cap() + own[0]) * BD + 7;
            const vat = (0 * self.cap() + own[own.len - 1]) * BD + 11;
            if (self.kv == .dense) {
                self.k.vals[kat] = std.math.inf(f64);
                self.v.vals[vat] = -std.math.inf(f64);
            } else if (self.kv == .sym8) {
                const gs = gsOf(self.kv);
                self.k.scales[kat / gs] = std.math.nan(f64);
                self.v.scales[vat / gs] = std.math.inf(f64);
            } else {
                self.k.scales[kat / GS] = std.math.nan(f64);
                self.v.biases[vat / GS] = std.math.inf(f64);
            }
        }
        self.dequant(&self.k);
        self.dequant(&self.v);
        self.t = try a.alloc(f64, HQ * total);
        self.dt = try a.alloc(f64, HQ * total);
        const c = @as(f64, SCALE) * LOG2E;
        for (0..HQ) |h| for (0..shape.rows) |s| {
            const qr = self.q[(h * shape.rows + s) * BD ..][0..BD];
            for (self.visibleRows(s), h * total + self.off[s]..) |r, i| {
                const kr = self.k.vals[((h / GQA) * self.cap() + r) * BD ..][0..BD];
                var d: V8 = @splat(0);
                var m: V8 = @splat(0);
                for (0..BD / 8) |j| {
                    const x = lanes(qr, j) * lanes(kr, j);
                    d += x;
                    m += @abs(x);
                }
                self.t[i] = @reduce(.Add, d) * c;
                self.dt[i] = spec.gamma(SCORE_DEPTH, U) * @reduce(.Add, m) * c;
            }
        };
    }

    /// V's stress columns: the bf16 values directly, or codes the scheme's scale and bias turn into them.
    fn stressV(self: *Split, rng: std.Random) !void {
        const tiles = @min(2048, self.cap()) / BK;
        const half = BK / 2;
        if (self.kv == .sym8) {
            const gs = gsOf(self.kv);
            for (0..HK) |g| {
                const row0 = g * self.cap();
                for (0..self.cap()) |r| {
                    const big = r < tiles * BK and r % BK < half;
                    const neg = r < tiles * BK and !big;
                    const off: i8 = if (neg and (r % BK - half) % 5 == 0) 1 else 0;
                    const sc: f64 = if (big or neg) 128.0 else 1.0;
                    for (0..BD / gs) |grp| self.v.scales[(row0 + r) * (BD / gs) + grp] = sc;
                    for (0..BD) |d| {
                        const i = (row0 + r) * BD + d;
                        if (neg) {
                            const prev: i8 = @bitCast(self.v.codes[i - half * BD]);
                            self.v.codes[i] = @bitCast(-prev + off);
                        } else if (big) {
                            const c: i8 = @intCast(100 + rng.uintLessThan(u32, 27));
                            self.v.codes[i] = @bitCast(c);
                        } else {
                            self.v.codes[i] = @bitCast(@as(i8, 3));
                        }
                    }
                }
            }
            return;
        }
        const bits = bitsOf(self.kv);
        // A big value is 64 (128 + c) (8-bit codes c < 128) or 512 (16 + c) (4-bit): eight of them overflow fp16.
        const step: f64 = if (bits == 4) 512 else 64;
        const base: f64 = 8192;
        for (0..HK) |g| {
            const row0 = g * self.cap();
            for (0..self.cap()) |r| {
                const off: f64 = if (r < tiles * BK and r % BK >= half and (r % BK - half) % 5 == 0) 64 else 0;
                const big = r < tiles * BK and r % BK < half;
                const neg = r < tiles * BK and !big;
                if (self.kv != .dense) for (0..BD / GS) |grp| {
                    const gi = (row0 + r) * (BD / GS) + grp;
                    self.v.scales[gi] = if (big) step else if (neg) -step else 0;
                    self.v.biases[gi] = if (big) base else if (neg) -base + off else 3;
                };
                for (0..BD) |d| {
                    const i = (row0 + r) * BD + d;
                    if (neg) {
                        // The partner row's code: the value's negative.
                        if (self.kv == .dense) self.v.vals[i] = -self.v.vals[i - half * BD] + off else self.v.codes[i] = self.v.codes[i - half * BD];
                        continue;
                    }
                    const code: u8 = @intCast(rng.uintLessThan(u32, if (bits == 4) 16 else 128));
                    if (self.kv == .dense) {
                        self.v.vals[i] = if (big) base + step * @as(f64, @floatFromInt(code)) else 3;
                    } else self.v.codes[i] = code;
                }
            }
        }
    }

    /// K and V (bf16, or each one's codes, scales and biases) through `rig`, as kv-row views of their capacity;
    /// `views` owns the views, `out` gets them in binding order. Returns how many.
    fn bindCaches(self: *Split, rig: *metal.Rig, views: []mlx.mlx_array, out: []mlx.mlx_array) !usize {
        const st = rig.stream();
        const capc: c_int = @intCast(self.cap());
        const kvn: c_int = @intCast(self.shape.n);
        if (self.two_seg) {
            std.debug.assert(self.kv == .dense);
            const a = self.arena.allocator();
            const tl: usize = @max(@as(usize, 17), @min(self.shape.n / 4, @as(usize, 67)));
            const pl = self.shape.n - tl;
            const pcap = pl + SPARE;
            const tcap = tl + SPARE;
            const pbuf = try a.alloc(f64, HK * pcap * BD);
            const tbuf = try a.alloc(f64, HK * tcap * BD);
            // Output order: tail K, tail V, prefix K, prefix V (matches dsplit_2seg: kq, vq, pk, pv).
            for ([_]*Cache{ &self.k, &self.v }, 0..) |c, ki| {
                @memset(pbuf, 0);
                @memset(tbuf, 0);
                for (0..HK) |g| {
                    @memcpy(pbuf[g * pcap * BD ..][0 .. pl * BD], c.vals[g * self.cap() * BD ..][0 .. pl * BD]);
                    @memcpy(tbuf[g * tcap * BD ..][0 .. tl * BD], c.vals[(g * self.cap() + pl) * BD ..][0 .. tl * BD]);
                }
                const pf = try rig.input(.bfloat16, &.{ 1, HK, @intCast(pcap), BD }, pbuf);
                const tf = try rig.input(.bfloat16, &.{ 1, HK, @intCast(tcap), BD }, tbuf);
                views[ki] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&views[ki], tf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(tl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
                views[2 + ki] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&views[2 + ki], pf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(pl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
                out[ki] = views[ki];
                out[2 + ki] = views[2 + ki];
            }
            return 4;
        }
        var full: [6]mlx.mlx_array = undefined;
        var width: [6]c_int = undefined;
        var n: usize = 0;
        for ([_]*Cache{ &self.k, &self.v }) |c| {
            if (self.kv == .dense) {
                full[n] = try rig.input(.bfloat16, &.{ 1, HK, capc, BD }, c.vals);
                width[n] = BD;
                n += 1;
                continue;
            }
            if (self.kv == .sym8) {
                const gs = gsOf(self.kv);
                const wpr: c_int = BD / 4;
                const sc_w: c_int = @intCast(BD / gs);
                const words = try host.packAffine(self.arena.allocator(), c.codes, HK * self.cap(), BD, 8);
                full[n] = try rig.input(.uint32, &.{ 1, HK, capc, wpr }, words);
                full[n + 1] = try rig.input(.float16, &.{ 1, HK, capc, sc_w }, c.scales);
                width[n..][0..2].* = .{ wpr, sc_w };
                n += 2;
                continue;
            }
            const bits = bitsOf(self.kv);
            const wpr: c_int = @intCast(BD * bits / 32);
            const words = try host.packAffine(self.arena.allocator(), c.codes, HK * self.cap(), BD, bits);
            full[n] = try rig.input(.uint32, &.{ 1, HK, capc, wpr }, words);
            full[n + 1] = try rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, c.scales);
            full[n + 2] = try rig.input(.bfloat16, &.{ 1, HK, capc, BD / GS }, c.biases);
            width[n..][0..3].* = .{ wpr, BD / GS, BD / GS };
            n += 3;
        }
        for (full[0..n], width[0..n], views[0..n], out[0..n]) |f, w, *view, *arg| {
            view.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(view, f, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, kvn, w }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            arg.* = view.*;
        }
        return n;
    }

    pub fn run(self: *Split) !void {
        if (self.nax) {
            if (self.two_seg) {
                try self.rig.launch(self.launch, self.geometry(self.shape).?, &.{ self.args[0], self.args[5], self.args[6], self.args[3], self.args[4], self.args[1], self.args[2] });
            } else {
                try self.rig.launch(self.launch, self.geometry(self.shape).?, &.{ self.args[0], self.args[3], self.args[4], self.args[1], self.args[2] });
            }
            return;
        }
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.n_args]);
    }

    pub fn count(self: *const Split) usize {
        return HQ * self.shape.rows * self.nsFor(self.shape.rows) * (BD + 2);
    }

    /// Split j of token s: its virtual keys [lo, hi) (empty when lo >= hi), whole tileK tiles but the last.
    fn range(self: *const Split, s: usize, j: usize) [2]usize {
        const L = self.off[s + 1] - self.off[s];
        const tk = self.tileK();
        const nsp = self.nsFor(self.shape.rows);
        const per = ((L + tk - 1) / tk + nsp - 1) / nsp * tk;
        return .{ j * per, @min(L, j * per + per) };
    }

    fn vrow(self: *const Split, h: usize, r: usize) []const f64 {
        return self.v.vals[((h / GQA) * self.cap() + r) * BD ..][0..BD];
    }

    /// Exact outputs, every split's max taken exactly and its sums in `acc` (null: float64): gate 4.
    fn exact(self: *Split, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const a = self.rig.a;
        const total = self.off[self.shape.rows];
        const nsp = self.nsFor(self.shape.rows);
        const n_acc = HQ * self.shape.rows * nsp * BD;
        const max_split = @max(2 * BK * NS, 2 * gather.QSA_NAX_TILE_KEYS * nsp);
        const buf = try a.alloc(f64, max_split);
        defer a.free(buf);
        for (0..HQ) |h| for (0..self.shape.rows) |s| for (0..nsp) |j| {
            const row = (h * self.shape.rows + s) * nsp + j;
            const r = self.range(s, j);
            const o = out[row * BD ..][0..BD];
            if (r[0] >= r[1]) {
                @memset(o, 0);
                out[n_acc + 2 * row] = -std.math.inf(f64);
                out[n_acc + 2 * row + 1] = 0;
                continue;
            }
            const t = self.t[h * total + self.off[s] ..][r[0]..r[1]];
            const rows = self.visibleRows(s)[r[0]..r[1]];
            const p = buf[0..t.len];
            const terms = buf[t.len..][0..t.len];
            var m: f64 = -std.math.inf(f64);
            for (t) |x| m = if (std.math.isNan(x) or std.math.isNan(m)) std.math.nan(f64) else @max(m, x);
            for (p, t) |*w, x| w.* = std.math.exp2(x - m);
            for (o, 0..) |*y, d| {
                for (terms, p, rows) |*x, w, kr| x.* = w * self.vrow(h, kr)[d];
                y.* = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms);
            }
            out[n_acc + 2 * row] = m;
            out[n_acc + 2 * row + 1] = if (acc) |ac| spec.sumIn(ac, order, p) else host.sum(p);
        };
    }

    pub fn reference(self: *Split, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.exact(null, .sequential, want);
    }

    pub fn simulate(self: *Split, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.exact(acc, order, out);
    }

    /// Per (token, head, split): m within the scores' bound of their max (NaN with a NaN score); then l and the
    /// output on the kernel's own m, each weight 2^(t - m) off by its score's bound, the subtractions against the
    /// running max (which climbs by at most the split's score range), each exp2 and rescale, and the sums.
    pub fn check(self: *Split, at: spec.Gate) !?[]const u8 {
        return self.checkBytes(self.rig.outputBytes(), at);
    }

    /// `check` on `out`, this split pass's outputs (acc, then the m and l pairs).
    fn checkBytes(self: *Split, out: []const u8, at: spec.Gate) !?[]const u8 {
        const total = self.off[self.shape.rows];
        const nsp = self.nsFor(self.shape.rows);
        const tk = self.tileK();
        const n_acc = HQ * self.shape.rows * nsp * BD;
        var got: [BD + 2]f64 = undefined;
        var want: [BD + 2]f64 = undefined;
        var allow: [BD + 2]f64 = undefined;
        var planted: usize = 0;
        for (0..HQ) |h| for (0..self.shape.rows) |s| for (0..nsp) |j| {
            const row = (h * self.shape.rows + s) * nsp + j;
            for (got[0..BD], 0..) |*g, d| g.* = spec.read(.f32, out, row * BD + d);
            got[BD] = spec.read(.f32, out, n_acc + 2 * row);
            got[BD + 1] = spec.read(.f32, out, n_acc + 2 * row + 1);
            const r = self.range(s, j);
            if (r[0] >= r[1]) {
                // An empty split: the merge's identity.
                @memset(&want, 0);
                want[BD] = -std.math.inf(f64);
                @memset(&allow, 0);
            } else {
                const base = h * total + self.off[s];
                const t = self.t[base..][r[0]..r[1]];
                const dt = self.dt[base..][r[0]..r[1]];
                const rows = self.visibleRows(s)[r[0]..r[1]];
                var hi: f64 = -std.math.inf(f64);
                var lo: f64 = std.math.inf(f64);
                var dmax: f64 = 0;
                var nan = false;
                for (t, dt) |x, e| {
                    if (std.math.isNan(x)) nan = true;
                    hi = @max(hi, x);
                    lo = @min(lo, x);
                    dmax = @max(dmax, e);
                }
                want[BD] = if (nan) std.math.nan(f64) else hi;
                allow[BD] = dmax;
                const mk = got[BD];
                const tiles: f64 = @floatFromInt((t.len + tk - 1) / tk);
                const eta = std.math.exp2(2 * U * (hi - lo + 2 * dmax)) * std.math.pow(f64, 1 + EXP2_ERR, tiles + 1) * std.math.pow(f64, 1 + U, tiles) - 1;
                const g = spec.gamma(@as(f64, @floatFromInt(t.len)) + 2 * tiles + 2, U);
                // NAX splits P into two fp16 pieces (residual <= 2^-21 of p).
                const piece_err: f64 = if (self.nax) 0x1p-21 else 0;
                var acc: [BD / 8]V8 = @splat(@splat(0));
                var err: [BD / 8]V8 = @splat(@splat(0));
                var mag: [BD / 8]V8 = @splat(@splat(0));
                var vmx: [BD / 8]V8 = @splat(@splat(0));
                var l: f64 = 0;
                var le: f64 = 0;
                for (t, dt, rows) |x, e, kr| {
                    const p = std.math.exp2(x - mk);
                    const delta = std.math.exp2(e) * (1 + eta) - 1;
                    l += p;
                    le += p * delta;
                    const v = self.vrow(h, kr);
                    const pv: V8 = @splat(p);
                    const pd: V8 = @splat(p * (delta + piece_err));
                    for (&acc, &err, &mag, &vmx, 0..) |*y, *ye, *ym, *ymx, i| {
                        const x8 = lanes(v, i);
                        y.* += pv * x8;
                        ye.* += pd * @abs(x8);
                        ym.* += pv * @abs(x8);
                        ymx.* = @max(ymx.*, @abs(x8));
                    }
                }
                // A weight exp2 flushes to zero is off by up to 2^-126.
                const flushed = 0x1p-126 * @as(f64, @floatFromInt(t.len));
                for (acc, err, mag, vmx, 0..) |y, ye, ym, ymx, i| {
                    want[8 * i ..][0..8].* = y;
                    allow[8 * i ..][0..8].* = ye + @as(V8, @splat(g)) * (ym + ye) + @as(V8, @splat(flushed)) * ymx + @as(V8, @splat(0x1p-149));
                }
                want[BD + 1] = l;
                allow[BD + 1] = le + g * (l + le) + flushed + 0x1p-149;
            }
            for (want) |x| {
                if (spec.classOf(x) != .finite) planted += 1;
            }
            var why: [200]u8 = undefined;
            // An empty split's -Inf max is its flag, not a planted value.
            if (r[0] >= r[1]) planted -= 1;
            if (host.within(&why, if (at == .nonfinite) .repeat else at, &got, &want, &allow)) |w| {
                return std.fmt.bufPrint(&self.msg, "token {d} head {d} split {d}: {s}", .{ s, h, j, w }) catch &self.msg;
            }
        };
        if (at == .nonfinite and planted == 0) return "the planted values leave every output finite: no proof";
        return null;
    }

    /// The split and merge launches chained, and `qsaSparseAttn` on the same operands: ours and its bytes.
    fn chained(self: *Split) ![2][]const u8 {
        const a = self.rig.a;
        try self.run();
        var pa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pa);
        var pm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pm);
        try mlx.check(mlx.mlx_array_set(&pa, self.rig.output(0)));
        try mlx.check(mlx.mlx_array_set(&pm, self.rig.output(1)));
        try self.rig.launch(&merge_launch, Merge.geometryAt(.{ .rows = self.shape.rows, .n = BD, .k = NS }).?, &.{ pa, pm });
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);
        var view: DenseKVView = if (self.two_seg) .{
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .owned = false,
            .prefix_k = self.args[5],
            .prefix_v = self.args[6],
            .tail_k = self.args[3],
            .tail_v = self.args[4],
            .has_split_prefix = true,
        } else .{ .k = self.args[3], .v = self.args[4], .owned = false };
        if (self.kv == .sym8) {
            view = .{
                .k = .{ .ctx = null },
                .v = .{ .ctx = null },
                .owned = false,
                .scheme = .sym_i8,
                .k_triple_q = self.args[3],
                .k_triple_scales = self.args[4],
                .v_triple_q = self.args[5],
                .v_triple_scales = self.args[6],
                .bits = 8,
                .group_size = 16,
                .kv_cap = @intCast(self.cap()),
            };
        } else if (self.kv != .dense) view = .{
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .owned = false,
            .k_triple_q = self.args[3],
            .k_triple_scales = self.args[4],
            .k_triple_biases = self.args[5],
            .v_triple_q = self.args[6],
            .v_triple_scales = self.args[7],
            .v_triple_biases = self.args[8],
            .has_quant_triple = true,
            .bits = @intCast(bitsOf(self.kv)),
            .group_size = GS,
            .kv_cap = @intCast(self.cap()),
        };
        const y = (try sparse.qsaSparseAttn(self.rig.stream(), self.args[0], &view, self.args[2], RATIO, SCALE)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

/// The batched decode/verify step's split pass: 2..4 affine or 2..12 dense bf16 slots of `q_len` tokens, each over
/// its own cache (rows = width, n = slot 0's kv, each later slot 37 keys longer, k = slots). Each slot is held to
/// `Split`'s check on its share of the outputs.
const Slots = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    kv: Kv,
    q_len: usize = 1,
    shape: Shape = undefined,
    slot: [sparse.QSA_ATTN_DSLOTS_MAX]Split,
    args: [28]mlx.mlx_array = undefined,
    views: [24]mlx.mlx_array = @splat(.{ .ctx = null }),
    bytes: std.ArrayList(u8) = .empty,
    msg: [300]u8 = undefined,

    fn initSeq(a: std.mem.Allocator, kv: Kv, q_len: usize) Slots {
        var s: Slots = .{
            .rig = metal.Rig.init(a),
            .launch = switch (kv) {
                .dense => &dslots_launch,
                .sym8 => &sym8_slots_launch,
                .q8, .q4 => &slots_launch,
            },
            .kv = kv,
            .q_len = q_len,
            .slot = undefined,
        };
        for (&s.slot) |*x| x.* = Split.init(a, kv);
        return s;
    }

    fn maxSlots(self: *const Slots) usize {
        return switch (self.kv) {
            .dense => sparse.QSA_ATTN_DSLOTS_MAX,
            .sym8 => sparse.QSA_ATTN_SYM8_SLOTS_MAX,
            .q8, .q4 => 4,
        };
    }

    fn perSlot(self: *const Slots) usize {
        return switch (self.kv) {
            .dense => 2,
            .sym8 => 4,
            .q8, .q4 => 6,
        };
    }

    pub fn deinit(self: *Slots) void {
        for (&self.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
        for (&self.slot) |*x| x.deinit();
        self.bytes.deinit(self.rig.a);
        self.rig.deinit();
    }

    fn slotShape(self: *const Slots, shape: Shape, i: usize) Shape {
        return .{ .rows = self.q_len, .n = shape.n + 37 * i, .k = shape.rows };
    }

    pub fn geometry(self: *const Slots, shape: Shape) ?metal.Geometry {
        // The block lists bind as one array: under 8 elements MLX would pass it by value.
        if (shape.k < 2 or shape.k > self.maxSlots() or shape.rows < 1 or self.q_len < 1 or self.q_len > 15 or self.q_len * shape.rows * shape.k < 8 or shape.n < self.q_len) return null;
        const n: c_int = @intCast(shape.k);
        const ql: c_int = @intCast(self.q_len);
        var g = metal.Geometry{ .grid = .{ ql * 32, HK * NSG, n * @as(c_int, NS) }, .tg = .{ 32, NSG, 1 } };
        g.out(&.{ n * HQ, ql, @as(c_int, NS), BD }, .float32);
        g.out(&.{ n * HQ, ql, @as(c_int, NS), 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("NSG", NSG);
        g.int("BK", @as(c_int, BK));
        g.int("RATIO", RATIO);
        if (self.kv == .sym8) {
            g.int("GS", @as(c_int, @intCast(gsOf(self.kv))));
        } else if (self.kv != .dense) {
            g.int("BITS", bitsOf(self.kv));
            g.int("GS", GS);
        }
        g.int("NSPLIT", @as(c_int, NS));
        return g;
    }

    /// Each slot filled as `Split` fills `q_len` tokens; q and the block lists bound stacked, each slot's cache
    /// arrays after them (an absent slot repeats slot 0's), then `meta`: Hq, Hk, KB, qL, each slot's kv and capacity.
    pub fn prepare(self: *Slots, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        const a = self.rig.a;
        const n = shape.k;
        const ql = self.q_len;
        const ps = self.perSlot();
        const q_per_slot = HQ * ql * BD;
        const blk_per_slot = ql * shape.rows;
        for (self.slot[0..n], 0..) |*x, i| try x.fillHost(self.slotShape(shape, i), fill, seed +% i);
        self.rig.reset();
        for (&self.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
        const q = try a.alloc(f64, n * q_per_slot);
        defer a.free(q);
        const blocks = try a.alloc(f64, n * blk_per_slot);
        defer a.free(blocks);
        var meta_buf: [4 + 2 * sparse.QSA_ATTN_DSLOTS_MAX]f64 = @splat(0);
        const meta = meta_buf[0 .. 4 + 2 * self.maxSlots()];
        meta[0..4].* = .{ HQ, HK, @floatFromInt(shape.rows), @floatFromInt(ql) };
        for (self.slot[0..n], 0..) |*x, i| {
            @memcpy(q[i * q_per_slot ..][0..q_per_slot], x.q);
            @memcpy(blocks[i * blk_per_slot ..][0..blk_per_slot], x.blocks);
            _ = try x.bindCaches(&self.rig, self.views[ps * i ..][0..ps], self.args[3 + ps * i ..][0..ps]);
            meta[4 + 2 * i ..][0..2].* = .{ @floatFromInt(x.shape.n), @floatFromInt(x.cap()) };
        }
        for (n..self.maxSlots()) |i| @memcpy(self.args[3 + ps * i ..][0..ps], self.args[3 .. 3 + ps]);
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(n), HQ, @intCast(ql), BD }, q);
        self.args[1] = try self.rig.input(.float32, &.{1}, &.{SCALE});
        self.args[2] = try self.rig.input(.int32, &.{ @intCast(n), @intCast(ql), @intCast(shape.rows) }, blocks);
        self.args[27] = try self.rig.input(.int32, &.{@intCast(meta.len)}, meta);
        return true;
    }

    pub fn run(self: *Slots) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    fn per(self: *const Slots) [2]usize {
        return .{ HQ * self.q_len * NS * BD, HQ * self.q_len * NS * 2 };
    }

    pub fn count(self: *const Slots) usize {
        const p = self.per();
        return self.shape.k * (p[0] + p[1]);
    }

    /// Each slot's outputs from `exact`, scattered to the stacked layout (every slot's acc, then every slot's pairs).
    fn outputs(self: *Slots, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const p = self.per();
        const n = self.shape.k;
        const buf = try self.rig.a.alloc(f64, p[0] + p[1]);
        defer self.rig.a.free(buf);
        for (self.slot[0..n], 0..) |*x, i| {
            try x.exact(acc, order, buf);
            @memcpy(out[i * p[0] ..][0..p[0]], buf[0..p[0]]);
            @memcpy(out[n * p[0] + i * p[1] ..][0..p[1]], buf[p[0]..]);
        }
    }

    pub fn reference(self: *Slots, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.outputs(null, .sequential, want);
    }

    pub fn simulate(self: *Slots, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputs(acc, order, out);
    }

    pub fn check(self: *Slots, at: spec.Gate) !?[]const u8 {
        const p = self.per();
        const n = self.shape.k;
        const out = self.rig.outputBytes();
        for (self.slot[0..n], 0..) |*x, i| {
            self.bytes.clearRetainingCapacity();
            try self.bytes.appendSlice(self.rig.a, out[4 * i * p[0] ..][0 .. 4 * p[0]]);
            try self.bytes.appendSlice(self.rig.a, out[4 * (n * p[0] + i * p[1]) ..][0 .. 4 * p[1]]);
            if (try x.checkBytes(self.bytes.items, at)) |why| return std.fmt.bufPrint(&self.msg, "slot {d}: {s}", .{ i, why }) catch why;
        }
        return null;
    }

    /// The slot launch and the merge chained, and `qsaSparseAttnFloor` over the same slots: ours and its bytes.
    fn chained(self: *Slots) ![2][]const u8 {
        const a = self.rig.a;
        try self.run();
        var pa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pa);
        var pm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pm);
        try mlx.check(mlx.mlx_array_set(&pa, self.rig.output(0)));
        try mlx.check(mlx.mlx_array_set(&pm, self.rig.output(1)));
        const n: c_int = @intCast(self.shape.k);
        const ql: c_int = @intCast(self.q_len);
        var g = metal.Geometry{ .grid = .{ BD, ql, n * HQ }, .tg = .{ BD, 1, 1 } };
        g.out(&.{ n, HQ, ql, BD }, .bfloat16);
        g.dtype("T", .bfloat16);
        try self.rig.launch(&merge_launch, g, &.{ pa, pm });
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);
        var views: [sparse.QSA_ATTN_DSLOTS_MAX]DenseKVView = undefined;
        var blocks: [sparse.QSA_ATTN_DSLOTS_MAX]mlx.mlx_array = undefined;
        const st = self.rig.stream();
        defer for (blocks[0..self.shape.k]) |b| {
            _ = mlx.mlx_array_free(b);
        };
        for (self.slot[0..self.shape.k], 0..) |*x, i| {
            if (self.kv == .dense) {
                const t = self.args[3 + 2 * i ..][0..2];
                views[i] = .{ .k = t[0], .v = t[1], .owned = false, .kv_cap = @intCast(x.cap()) };
            } else if (self.kv == .sym8) {
                const t = self.args[3 + 4 * i ..][0..4];
                views[i] = .{ .k = .{ .ctx = null }, .v = .{ .ctx = null }, .owned = false, .scheme = .sym_i8, .k_triple_q = t[0], .k_triple_scales = t[1], .v_triple_q = t[2], .v_triple_scales = t[3], .bits = 8, .group_size = 16, .kv_cap = @intCast(x.cap()) };
            } else {
                const t = self.args[3 + 6 * i ..][0..6];
                views[i] = .{ .k = .{ .ctx = null }, .v = .{ .ctx = null }, .owned = false, .k_triple_q = t[0], .k_triple_scales = t[1], .k_triple_biases = t[2], .v_triple_q = t[3], .v_triple_scales = t[4], .v_triple_biases = t[5], .has_quant_triple = true, .bits = @intCast(bitsOf(self.kv)), .group_size = GS, .kv_cap = @intCast(x.cap()) };
            }
            blocks[i] = mlx.mlx_array_new();
            const k: c_int = @intCast(self.shape.rows);
            const ii: c_int = @intCast(i);
            try mlx.check(mlx.mlx_slice(&blocks[i], self.args[2], &[_]c_int{ ii, 0, 0 }, 3, &[_]c_int{ ii + 1, ql, k }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        }
        const y = (try sparse.qsaSparseAttnFloor(st, self.args[0], views[0..self.shape.k], blocks[0..self.shape.k], RATIO, SCALE, 1)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

const Merge = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &merge_launch,
    shape: Shape = undefined,
    acc: []f64 = &.{},
    ml: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator) Merge {
        return .{ .rig = metal.Rig.init(a) };
    }

    pub fn deinit(self: *Merge) void {
        self.rig.a.free(self.acc);
        self.rig.a.free(self.ml);
        self.rig.deinit();
    }

    /// One 256-thread group a (q head, token).
    fn geometryAt(shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.n != BD or shape.k < 1 or shape.k > 64) return null;
        const s: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ BD, s, HQ }, .tg = .{ BD, 1, 1 } };
        g.out(&.{ 1, HQ, s, BD }, .bfloat16);
        g.dtype("T", .bfloat16);
        return g;
    }

    pub fn geometry(_: *const Merge, shape: Shape) ?metal.Geometry {
        return geometryAt(shape);
    }

    fn rowsOf(self: *const Merge) usize {
        return HQ * self.shape.rows;
    }

    /// Splits with a max in [-4, 24] and a denominator in [1, 64], their outputs a denominator's worth of values in
    /// [-1, 1); each row's last split empty (m -Inf, l 0). Stress: equal maxes and unit denominators over integer
    /// outputs that telescope. Non-finite: a NaN, +Inf and -Inf output in rows 0..2 and a NaN denominator in row 3.
    pub fn prepare(self: *Merge, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        const ns = shape.k;
        const nr = self.rowsOf();
        a.free(self.acc);
        a.free(self.ml);
        self.acc = try a.alloc(f64, nr * ns * BD);
        self.ml = try a.alloc(f64, nr * ns * 2);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..nr) |h| for (0..ns) |s| {
            const r = h * ns + s;
            const empty = s + 1 == ns and ns > 1;
            const l: f64 = if (fill == .stress) 1 else host.rt(.float32, 1 + 63 * rng.float(f64));
            self.ml[2 * r] = if (empty) -std.math.inf(f64) else if (fill == .stress) 0 else host.rt(.float32, -4 + 28 * rng.float(f64));
            self.ml[2 * r + 1] = if (empty) 0 else l;
            for (self.acc[r * BD ..][0..BD]) |*x| x.* = if (empty) 0 else host.rt(.float32, l * (2 * rng.float(f64) - 1));
        };
        if (fill == .stress) {
            // Down each column's splits: B_i + r_i, then -B_(i+1); the column telescopes to the small sum of the r,
            // every B overflows fp16 alone and every partial sum stays under 2^24.
            const used = ns - @intFromBool(ns > 1);
            const half = used / 2;
            var bs: [64]f64 = undefined;
            for (0..nr) |h| for (0..BD) |d| {
                for (bs[0..half]) |*b| b.* = @floatFromInt(65536 + rng.uintLessThan(u32, 65536));
                for (0..used) |s| self.acc[(h * ns + s) * BD + d] = if (s < half) bs[s] + @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 15))) else if (s < 2 * half) -bs[(s - half + 1) % half] else 3;
            };
        }
        if (fill == .nonfinite) {
            self.acc[(0 * ns) * BD + 5] = std.math.nan(f64);
            self.acc[(1 * ns) * BD + 6] = std.math.inf(f64);
            self.acc[(2 * ns) * BD + 7] = -std.math.inf(f64);
            if (nr > 3) self.ml[2 * (3 * ns) + 1] = std.math.nan(f64);
        }
        self.rig.reset();
        const s: c_int = @intCast(shape.rows);
        const cns: c_int = @intCast(ns);
        self.args = .{ try self.rig.input(.float32, &.{ HQ, s, cns, BD }, self.acc), try self.rig.input(.float32, &.{ HQ, s, cns, 2 }, self.ml) };
        return true;
    }

    pub fn run(self: *Merge) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Merge) usize {
        return self.rowsOf() * BD;
    }

    /// Row h's weights 2^(m - M) over its non-empty splits (a NaN l is a split like any other), and Z.
    fn weights(self: *const Merge, h: usize, w: []f64) f64 {
        const ns = self.shape.k;
        var M: f64 = -std.math.inf(f64);
        for (0..ns) |s| {
            if (!(self.ml[2 * (h * ns + s) + 1] == 0)) M = @max(M, self.ml[2 * (h * ns + s)]);
        }
        var z: f64 = 0;
        for (w, 0..) |*x, s| {
            const l = self.ml[2 * (h * ns + s) + 1];
            x.* = if (l == 0) 0 else std.math.exp2(self.ml[2 * (h * ns + s)] - M);
            z += x.* * l;
        }
        return z;
    }

    /// The float64 output on sums run in `acc` (null: exact), with each output's allowance.
    fn outputs(self: *const Merge, acc: ?spec.Accum, order: spec.Order, want: []f64, allow: []f64) !void {
        const a = self.rig.a;
        const ns = self.shape.k;
        const w = try a.alloc(f64, ns);
        defer a.free(w);
        const t = try a.alloc(f64, ns);
        defer a.free(t);
        for (0..self.rowsOf()) |h| {
            const z = self.weights(h, w);
            for (0..BD) |d| {
                var mag: f64 = 0;
                for (t, w, 0..) |*x, wj, s| {
                    x.* = wj * self.acc[(h * ns + s) * BD + d];
                    mag += @abs(x.*);
                }
                const y = (if (acc) |ac| spec.sumIn(ac, order, t) else host.sum(t)) / z;
                want[h * BD + d] = y;
                // exp2 on each weight, the column's and Z's sequential sums, the division and the bf16 output.
                const rel = 2 * EXP2_ERR + spec.gamma(@floatFromInt(2 * ns + 4), U);
                const work = rel * (mag / @abs(z) + @abs(y));
                allow[h * BD + d] = work + 0x1p-8 * (@abs(y) + work) + 0x1p-133;
            }
        }
    }

    pub fn reference(self: *Merge, want: []f64, mag: []f64) !void {
        try self.outputs(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Merge, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const scratch = try self.rig.a.alloc(f64, out.len);
        defer self.rig.a.free(scratch);
        try self.outputs(acc, order, out, scratch);
    }

    pub fn check(self: *Merge, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        try self.outputs(null, .sequential, buf[0..n], buf[n .. 2 * n]);
        const out = self.rig.outputBytes();
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(.bf16, out, i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }
};

fn noDepth(_: Shape) usize {
    return 0;
}

fn depthMerge(shape: Shape) usize {
    return 2 * shape.k + 4;
}

const nan_split: spec.Known = .{ .gate = .nonfinite, .finding = "a split's running max goes through metal::max, which drops a NaN score: a split holding one reports a finite m (-3e38 when every score is NaN) where float64 gives NaN (l and acc carry the NaN)" };

/// Verify steps of 8 and 2 tokens just past the budget and deep in a long cache (full 512-block selections), 15 on
/// a short cache (every complete block selected); each token's tail 0..3 keys.
const served: []const Shape = &.{ .{ .rows = 8, .n = 2100, .k = 512 }, .{ .rows = 2, .n = 9000, .k = 512 }, .{ .rows = 15, .n = 700, .k = 512 } };

const nax_split_served: []const Shape = &.{
    .{ .rows = 3, .n = 2100, .k = 512 }, // narrow verify (NSPLIT=32, full 512-block selection)
    .{ .rows = 8, .n = 2100, .k = 512 }, // wide verify (NSPLIT=16, full 512-block selection)
    .{ .rows = 3, .n = 128, .k = 512 },  // short cache: exercises empty splits (-INFINITY, 0)
};

const DEC_HQ: usize = 16;
const DEC_GQA: usize = DEC_HQ / HK;
const DEC_CH: usize = @intCast(sparse.QSA_DECODE_SYM8_CH);
const DEC_EMPTY_M: f64 = @as(f64, @as(f32, -3.0e38));

/// Direct solo `S=1` QSA decode split pass over `sym8gs16` KV (`msv_qsa_dec_parts_sym8`, `PLACED=0/1`).
const DecSym8 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &dec_sym8_parts_launch,
    placed: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    live_end: usize = 0,
    dead_end: usize = 0,
    q: []f64 = &.{},
    k_vals: []f64 = &.{},
    v_vals: []f64 = &.{},
    blocks: []f64 = &.{},
    args: [8]mlx.mlx_array = undefined,
    views: [4]mlx.mlx_array = @splat(.{ .ctx = null }),
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, placed: bool) DecSym8 {
        return .{ .rig = metal.Rig.init(a), .placed = placed, .arena = .init(a) };
    }

    pub fn deinit(self: *DecSym8) void {
        self.dropViews();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn dropViews(self: *DecSym8) void {
        for (&self.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    fn cap(self: *const DecSym8) usize {
        return self.shape.n + SPARE;
    }

    fn splitCount(self: *const DecSym8) usize {
        const kb: c_int = @intCast(self.shape.k);
        if (self.placed) return @intCast(qsa_decode.placedSplits(kb, RATIO, 8));
        return @intCast(@divTrunc(kb * RATIO + RATIO - 1 + sparse.QSA_DECODE_SYM8_CH - 1, sparse.QSA_DECODE_SYM8_CH));
    }

    fn visibleLen(self: *const DecSym8) usize {
        const le = if (self.placed) self.live_end else self.shape.n;
        const nb = le / RATIO;
        return @min(nb, self.shape.k) * RATIO + (self.shape.n - nb * RATIO);
    }

    fn isDead(self: *const DecSym8, j: usize) bool {
        if (!self.placed) return false;
        const nb = self.live_end / RATIO;
        const sel_len = @min(nb, self.shape.k) * RATIO;
        if (j < sel_len) return false;
        const tpos = nb * RATIO + (j - sel_len);
        return tpos >= self.live_end and tpos < self.dead_end;
    }

    fn rowPos(self: *const DecSym8, j: usize) usize {
        const le = if (self.placed) self.live_end else self.shape.n;
        const nb = le / RATIO;
        const sel_len = @min(nb, self.shape.k) * RATIO;
        if (j < sel_len) return @as(usize, @intFromFloat(self.blocks[j / RATIO])) * RATIO + (j % RATIO);
        return nb * RATIO + (j - sel_len);
    }

    pub fn geometry(self: *const DecSym8, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > 8 or shape.k < 8 or shape.n < 16) return null;
        const kb: c_int = @intCast(shape.k);
        const ns: c_int = if (self.placed) qsa_decode.placedSplits(kb, RATIO, 8) else @divTrunc(kb * RATIO + RATIO - 1 + sparse.QSA_DECODE_SYM8_CH - 1, sparse.QSA_DECODE_SYM8_CH);
        var g = metal.Geometry{ .grid = .{ ns * @as(c_int, DEC_GQA) * 32, HK, 1 }, .tg = .{ @as(c_int, DEC_GQA) * 32, 1, 1 } };
        g.out(&.{ DEC_HQ, ns, BD }, .float32);
        g.out(&.{ DEC_HQ, ns, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("GQA", @as(c_int, DEC_GQA));
        g.int("KB", kb);
        g.int("RATIO", RATIO);
        g.int("CH", sparse.QSA_DECODE_SYM8_CH);
        g.int("NS", ns);
        g.int("PLACED", @intFromBool(self.placed));
        return g;
    }

    pub fn prepare(self: *DecSym8, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        self.dead_end = if (self.placed) shape.n - 3 else shape.n;
        self.live_end = if (self.placed) self.dead_end - 5 else shape.n;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const n_kv = HK * self.cap() * BD;
        self.q = try a.alloc(f64, DEC_HQ * BD);
        for (self.q) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        const k_codes = try a.alloc(u8, n_kv);
        const v_codes = try a.alloc(u8, n_kv);
        const k_scales = try a.alloc(f64, n_kv / 16);
        const v_scales = try a.alloc(f64, n_kv / 16);
        for ([_][]u8{ k_codes, v_codes }) |cs| for (cs) |*c| {
            const v: i8 = @intCast(rng.intRangeAtMost(i32, -127, 127));
            c.* = @bitCast(v);
        };
        for ([_][]f64{ k_scales, v_scales }) |scs| for (scs) |*sc| {
            sc.* = host.rt(.float16, 0.004 + 0.016 * rng.float(f64));
        };

        const le = if (self.placed) self.live_end else shape.n;
        const complete = le / RATIO;
        const picks = @min(complete, shape.k);
        self.blocks = try a.alloc(f64, shape.k);
        @memset(self.blocks, SENTINEL);
        const pool = try a.alloc(usize, complete);
        for (pool, 0..) |*b, i| b.* = i;
        if (fill != .stress) rng.shuffle(usize, pool);
        for (self.blocks[0..picks], pool[0..picks]) |*b, p| b.* = @floatFromInt(p);
        std.mem.sort(f64, self.blocks[0..picks], {}, std.sort.asc(f64));

        if (fill == .stress) {
            @memset(self.q, 0);
            const tiles = @min(2048, self.cap()) / DEC_CH;
            const half = DEC_CH / 2;
            for (0..HK) |g| for (0..self.cap()) |r| {
                const big = r < tiles * DEC_CH and r % DEC_CH < half;
                const neg = r < tiles * DEC_CH and !big;
                const off: i8 = if (neg and (r % DEC_CH - half) % 5 == 0) 1 else 0;
                const sc: f64 = if (big or neg) 128.0 else 1.0;
                for (0..BD / 16) |grp| v_scales[(g * self.cap() + r) * (BD / 16) + grp] = sc;
                for (0..BD) |d| {
                    const idx = (g * self.cap() + r) * BD + d;
                    if (neg) {
                        const prev: i8 = @bitCast(v_codes[idx - half * BD]);
                        v_codes[idx] = @bitCast(-prev + off);
                    } else if (big) {
                        const c: i8 = @intCast(100 + rng.uintLessThan(u32, 27));
                        v_codes[idx] = @bitCast(c);
                    } else {
                        v_codes[idx] = @bitCast(@as(i8, 3));
                    }
                }
            };
        }
        if (fill == .nonfinite) {
            self.q[3] = std.math.nan(f64);
            const p0 = self.rowPos(0);
            k_scales[((1 * self.cap() + p0) * BD + 7) / 16] = std.math.nan(f64);
            v_scales[((0 * self.cap() + p0) * BD + 11) / 16] = std.math.inf(f64);
        }

        // `qsa_decode_parts_sym8` unpacks `float(int8) * float(sanitized_half_scale)` in f32 (no bf16 round).
        self.k_vals = try a.alloc(f64, n_kv);
        self.v_vals = try a.alloc(f64, n_kv);
        for ([_][3]usize{ .{ 0, 0, 0 }, .{ 1, 1, 1 } }) |tag| {
            const vals = if (tag[0] == 0) self.k_vals else self.v_vals;
            const codes = if (tag[0] == 0) k_codes else v_codes;
            const scales = if (tag[0] == 0) k_scales else v_scales;
            for (vals, codes, 0..) |*dst, q, i| {
                const raw_sc = scales[i / 16];
                const sc: f64 = if (std.math.isFinite(raw_sc)) raw_sc else 0.0;
                const q_i8: i8 = @bitCast(q);
                const f: f32 = @floatCast(@as(f64, @floatFromInt(q_i8)) * sc);
                dst.* = f;
            }
        }

        self.rig.reset();
        self.dropViews();
        const st = self.rig.stream();
        const capc: c_int = @intCast(self.cap());
        const kvn: c_int = @intCast(shape.n);
        const k_words = try host.packAffine(a, k_codes, HK * self.cap(), BD, 8);
        const v_words = try host.packAffine(a, v_codes, HK * self.cap(), BD, 8);
        const full = [4]mlx.mlx_array{
            try self.rig.input(.uint32, &.{ 1, HK, capc, BD / 4 }, k_words),
            try self.rig.input(.float16, &.{ 1, HK, capc, BD / 16 }, k_scales),
            try self.rig.input(.uint32, &.{ 1, HK, capc, BD / 4 }, v_words),
            try self.rig.input(.float16, &.{ 1, HK, capc, BD / 16 }, v_scales),
        };
        const widths = [4]c_int{ BD / 4, BD / 16, BD / 4, BD / 16 };
        for (full, widths, &self.views) |f, w, *view| {
            view.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(view, f, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, kvn, w }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
        }
        const place_vals = [2]f64{
            if (self.placed) @floatFromInt(self.live_end) else 0,
            if (self.placed) @floatFromInt(self.dead_end) else 0,
        };
        self.args = .{
            try self.rig.input(.bfloat16, &.{ 1, DEC_HQ, 1, BD }, self.q),
            try self.rig.input(.float32, &.{1}, &.{SCALE}),
            try self.rig.input(.int32, &.{ 1, 1, @intCast(shape.k) }, self.blocks),
            self.views[0],
            self.views[1],
            self.views[2],
            self.views[3],
            try self.rig.input(.int32, &.{2}, &place_vals),
        };
        return true;
    }

    pub fn run(self: *DecSym8) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DecSym8) usize {
        return DEC_HQ * self.splitCount() * (BD + 2);
    }

    fn score(self: *const DecSym8, h: usize, j: usize) [2]f64 {
        const g = h / DEC_GQA;
        const pos = self.rowPos(j);
        const qr = self.q[h * BD ..][0..BD];
        const kr = self.k_vals[(g * self.cap() + pos) * BD ..][0..BD];
        var d: V8 = @splat(0);
        var m: V8 = @splat(0);
        for (0..BD / 8) |i| {
            const x = lanes(qr, i) * lanes(kr, i);
            d += x;
            m += @abs(x);
        }
        const c = @as(f64, SCALE) * LOG2E;
        return .{ @reduce(.Add, d) * c, spec.gamma(SCORE_DEPTH, U) * @reduce(.Add, m) * c };
    }

    fn vrow(self: *const DecSym8, h: usize, j: usize) []const f64 {
        const g = h / DEC_GQA;
        return self.v_vals[(g * self.cap() + self.rowPos(j)) * BD ..][0..BD];
    }

    fn exact(self: *DecSym8, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const ns = self.splitCount();
        const n_acc = DEC_HQ * ns * BD;
        const L = self.visibleLen();
        var live_js: [DEC_CH]usize = undefined;
        var p: [DEC_CH]f64 = undefined;
        var t: [DEC_CH]f64 = undefined;
        for (0..DEC_HQ) |h| for (0..ns) |s| {
            const row = h * ns + s;
            const lo = s * DEC_CH;
            const hi = @min(lo + DEC_CH, L);
            var terms: usize = 0;
            if (lo < hi) {
                for (lo..hi) |j| if (!self.isDead(j)) {
                    live_js[terms] = j;
                    terms += 1;
                };
            }
            if (terms == 0) {
                @memset(out[row * BD ..][0..BD], 0);
                out[n_acc + 2 * row] = DEC_EMPTY_M;
                out[n_acc + 2 * row + 1] = 0;
                continue;
            }
            var m: f64 = -std.math.inf(f64);
            for (live_js[0..terms], 0..) |j, i| {
                t[i] = self.score(h, j)[0];
                m = if (std.math.isNan(t[i]) or std.math.isNan(m)) std.math.nan(f64) else @max(m, t[i]);
            }
            for (p[0..terms], t[0..terms]) |*w, x| w.* = std.math.exp2(x - m);
            for (0..BD) |d| {
                for (t[0..terms], p[0..terms], live_js[0..terms]) |*x, w, j| x.* = w * self.vrow(h, j)[d];
                out[row * BD + d] = if (acc) |ac| spec.sumIn(ac, order, t[0..terms]) else host.sum(t[0..terms]);
            }
            out[n_acc + 2 * row] = m;
            out[n_acc + 2 * row + 1] = if (acc) |ac| spec.sumIn(ac, order, p[0..terms]) else host.sum(p[0..terms]);
        };
    }

    pub fn reference(self: *DecSym8, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.exact(null, .sequential, want);
    }

    pub fn simulate(self: *DecSym8, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.exact(acc, order, out);
    }

    pub fn check(self: *DecSym8, at: spec.Gate) !?[]const u8 {
        const ns = self.splitCount();
        const out = self.rig.outputBytes();
        const n_acc = DEC_HQ * ns * BD;
        const L = self.visibleLen();
        var got: [BD + 2]f64 = undefined;
        var want: [BD + 2]f64 = undefined;
        var allow: [BD + 2]f64 = undefined;
        var sc: [DEC_CH][2]f64 = undefined;
        var live_js: [DEC_CH]usize = undefined;
        var planted: usize = 0;
        for (0..DEC_HQ) |h| for (0..ns) |s| {
            const row = h * ns + s;
            for (0..BD) |d| got[d] = spec.read(.f32, out, row * BD + d);
            got[BD] = spec.read(.f32, out, n_acc + 2 * row);
            got[BD + 1] = spec.read(.f32, out, n_acc + 2 * row + 1);
            const lo = s * DEC_CH;
            const hi = @min(lo + DEC_CH, L);
            var terms: usize = 0;
            if (lo < hi) {
                for (lo..hi) |j| if (!self.isDead(j)) {
                    live_js[terms] = j;
                    terms += 1;
                };
            }
            if (terms == 0) {
                @memset(&want, 0);
                want[BD] = DEC_EMPTY_M;
                @memset(&allow, 0);
            } else {
                var hi_s: f64 = -std.math.inf(f64);
                var lo_s: f64 = std.math.inf(f64);
                var dmax: f64 = 0;
                var nan = false;
                for (live_js[0..terms], 0..) |j, i| {
                    sc[i] = self.score(h, j);
                    if (std.math.isNan(sc[i][0])) nan = true else {
                        hi_s = @max(hi_s, sc[i][0]);
                        lo_s = @min(lo_s, sc[i][0]);
                    }
                    dmax = @max(dmax, sc[i][1]);
                }
                want[BD] = if (nan) std.math.nan(f64) else hi_s;
                allow[BD] = dmax;
                const mk = got[BD];
                const tiles: f64 = @floatFromInt((terms + 7) / 8);
                const eta = std.math.exp2(2 * U * (hi_s - lo_s + 2 * dmax)) * std.math.pow(f64, 1 + EXP2_ERR, tiles + 1) * std.math.pow(f64, 1 + U, tiles) - 1;
                const g = spec.gamma(@as(f64, @floatFromInt(terms)) + 2 * tiles + 2, U);
                var acc: [BD / 8]V8 = @splat(@splat(0));
                var err: [BD / 8]V8 = @splat(@splat(0));
                var mag: [BD / 8]V8 = @splat(@splat(0));
                var vmx: [BD / 8]V8 = @splat(@splat(0));
                var l: f64 = 0;
                var le: f64 = 0;
                for (0..terms) |i| {
                    const p = std.math.exp2(sc[i][0] - mk);
                    const delta = std.math.exp2(sc[i][1]) * (1 + eta) - 1;
                    l += p;
                    le += p * delta;
                    const v = self.vrow(h, live_js[i]);
                    const pv: V8 = @splat(p);
                    const pd: V8 = @splat(p * delta);
                    for (&acc, &err, &mag, &vmx, 0..) |*y, *ye, *ym, *ymx, k| {
                        const x8 = lanes(v, k);
                        y.* += pv * x8;
                        ye.* += pd * @abs(x8);
                        ym.* += pv * @abs(x8);
                        ymx.* = @max(ymx.*, @abs(x8));
                    }
                }
                const flushed = 0x1p-126 * @as(f64, @floatFromInt(terms));
                for (acc, err, mag, vmx, 0..) |y, ye, ym, ymx, k| {
                    want[8 * k ..][0..8].* = y;
                    allow[8 * k ..][0..8].* = ye + @as(V8, @splat(g)) * (ym + ye) + @as(V8, @splat(flushed)) * ymx + @as(V8, @splat(0x1p-149));
                }
                want[BD + 1] = l;
                allow[BD + 1] = le + g * (l + le) + flushed + 0x1p-149;
            }
            for (want) |x| {
                if (spec.classOf(x) != .finite) planted += 1;
            }
            var why: [200]u8 = undefined;
            if (host.within(&why, if (at == .nonfinite) .repeat else at, &got, &want, &allow)) |w| {
                return std.fmt.bufPrint(&self.msg, "head {d} split {d}: {s}", .{ h, s, w }) catch &self.msg;
            }
        };
        if (at == .nonfinite and planted == 0) return "the planted values leave every output finite: no proof";
        return null;
    }

    fn chained(self: *DecSym8) ![2][]const u8 {
        const a = self.rig.a;
        try self.run();
        var pa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pa);
        var pm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pm);
        try mlx.check(mlx.mlx_array_set(&pa, self.rig.output(0)));
        try mlx.check(mlx.mlx_array_set(&pm, self.rig.output(1)));
        const ns: c_int = @intCast(self.splitCount());
        var mg = metal.Geometry{ .grid = .{ BD * @as(c_int, DEC_HQ), 1, 1 }, .tg = .{ BD, 1, 1 } };
        mg.out(&.{ 1, DEC_HQ, 1, BD }, .bfloat16);
        mg.dtype("T", .bfloat16);
        mg.int("NS", ns);
        try self.rig.launch(&dec_sym8_merge_launch, mg, &.{ pa, pm });
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);
        const view = DenseKVView{
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .owned = false,
            .scheme = .sym_i8,
            .k_triple_q = self.args[3],
            .k_triple_scales = self.args[4],
            .v_triple_q = self.args[5],
            .v_triple_scales = self.args[6],
            .bits = 8,
            .group_size = 16,
            .kv_cap = @intCast(self.cap()),
        };
        var le_arr = mlx.mlx_array_new();
        defer if (le_arr.ctx != null) {
            _ = mlx.mlx_array_free(le_arr);
        };
        const le_opt: ?mlx.mlx_array = if (self.placed) blk: {
            const le_val = [_]i32{@intCast(self.live_end)};
            le_arr = mlx.mlx_array_new_data(&le_val, &[_]c_int{1}, 1, .int32);
            break :blk le_arr;
        } else null;
        const y = (try sparse.qsaDecodeSym8(self.rig.stream(), self.args[0], &view, self.args[2], RATIO, SCALE, le_opt, @intCast(self.dead_end), if (self.placed) 8 else 0)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

const dec_sym8_served: []const Shape = &.{ .{ .rows = 1, .n = 2100, .k = 512 }, .{ .rows = 1, .n = 4100, .k = 512 }, .{ .rows = 1, .n = 300, .k = 64 } };

pub fn register(set: *kc.Set) !void {
    try set.add(Split, .initNax(set.a), .{
        .name = "qsa_nax_split bf16 cache (verify widths, NAX split-K)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .served = nax_split_served,
        .known = nan_split,
        .nax = true,
    }, null);
    try set.add(Split, .initDenseTwoSeg(set.a, true), .{
        .name = "qsa_nax_split_2seg bf16 cache (verify widths, shared-prefix NAX split-K)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .served = nax_split_served,
        .known = nan_split,
        .nax = true,
    }, null);
    try set.add(Split, .initDenseTwoSeg(set.a, false), .{
        .name = "qsa_attn dsplit_2seg bf16 cache (verify widths, shared-prefix 16 splits)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .served = served,
        .known = nan_split,
    }, null);
    inline for (.{ Kv.dense, Kv.q8, Kv.q4, Kv.sym8 }) |kv| {
        try set.add(Split, .init(set.a, kv), .{
            .name = "qsa_attn split " ++ switch (kv) {
                .dense => "bf16 cache",
                .q8 => "8-bit cache (g64)",
                .q4 => "4-bit cache (g64)",
                .sym8 => "sym8gs16 cache (g16)",
            } ++ " (verify widths, 16 splits)",
            .accum = .f32,
            .depth = noDepth,
            .out = .f32,
            .served = served,
            .known = nan_split,
        }, null);
    }
    inline for (.{ Kv.dense, Kv.q8, Kv.q4, Kv.sym8 }) |kv| {
        inline for (.{ 1, 2, 4 }) |ql| {
            try set.add(Slots, .initSeq(set.a, kv, ql), .{
                .name = "qsa_attn split slots " ++ switch (kv) {
                    .dense => "bf16 cache",
                    .q8 => "8-bit cache (g64)",
                    .q4 => "4-bit cache (g64)",
                    .sym8 => "sym8gs16 cache (g16)",
                } ++ std.fmt.comptimePrint(" (S={d}, 16 splits)", .{ql}),
                .accum = .f32,
                .depth = noDepth,
                .out = .f32,
                .served = switch (kv) {
                    .dense => if (ql == 1)
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 9000, .k = 4 }, .{ .rows = 512, .n = 2052, .k = 12 } }
                    else
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 2052, .k = 4 } },
                    .sym8 => if (ql == 1)
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 9000, .k = 4 }, .{ .rows = 512, .n = 2052, .k = 6 } }
                    else
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 2052, .k = 4 } },
                    .q8, .q4 => if (ql == 1)
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 9000, .k = 3 }, .{ .rows = 512, .n = 2052, .k = 4 } }
                    else
                        &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 2052, .k = 4 } },
                },
                .known = nan_split,
            }, null);
        }
    }
    inline for (.{ false, true }) |placed| {
        try set.add(DecSym8, .init(set.a, placed), .{
            .name = if (placed) "qsa_decode_parts sym8gs16 placed (one token, 16 heads, dead tail)" else "qsa_decode_parts sym8gs16 (one token, 16 heads)",
            .accum = .f32,
            .depth = noDepth,
            .out = .f32,
            .served = dec_sym8_served,
            .known = nan_split,
        }, null);
    }
    try set.add(Merge, .init(set.a), .{
        .name = "qsa_attn merge (16 splits)",
        .accum = .f32,
        .depth = depthMerge,
        .out = .bf16,
        .served = &.{ .{ .rows = 8, .n = BD, .k = NS }, .{ .rows = 15, .n = BD, .k = NS } },
        .tiles = .{ .{}, .{}, .{ .size = 16, .step = 1, .min = 1 } },
    }, null);
}

// ── tests ──

test "kernel contract qwen4_exp: the qsa_attn launches, chained over strided cache views, are qsaSparseAttn's bytes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    {
        // Stock dsplit / qsplit launches match `qsaSparseAttn` byte for byte when NAX split is off.
        const prev_nax = gather.qsa_nax_override;
        gather.qsa_nax_override = false;
        defer gather.qsa_nax_override = prev_nax;
        inline for (.{ Kv.dense, Kv.q8, Kv.q4, Kv.sym8 }) |kv| {
            var p = Split.init(a, kv);
            defer p.deinit();
            for (served) |shape| {
                try std.testing.expect(try p.prepare(shape, .random, shape.n));
                const got = try p.chained();
                defer a.free(got[0]);
                try std.testing.expectEqualSlices(u8, got[1], got[0]);
            }
        }
        {
            var p2 = Split.initDenseTwoSeg(a, false);
            defer p2.deinit();
            for (served) |shape| {
                try std.testing.expect(try p2.prepare(shape, .random, shape.n + 7));
                const got = try p2.chained();
                defer a.free(got[0]);
                try std.testing.expectEqualSlices(u8, got[1], got[0]);
            }
        }
    }
    // On M5+ NAX, chained `msv_qsa_nax_split` + `msv_attn_qsa256_qmerge` matches `qsaSparseAttn` byte for byte
    // across narrow (NSPLIT=32) and wide (NSPLIT=16) verify shapes (both contiguous and two-segment).
    if (gather.qsaNaxReady()) {
        {
            var p2 = Split.initDenseTwoSeg(a, true);
            defer p2.deinit();
            for ([_]Shape{
                .{ .rows = 3, .n = 4096, .k = 512 },
                .{ .rows = 8, .n = 9000, .k = 512 },
            }) |shape| {
                try std.testing.expect(try p2.prepare(shape, .random, shape.n + shape.rows + 13));
                const got = try p2.chained();
                defer a.free(got[0]);
                try std.testing.expectEqualSlices(u8, got[1], got[0]);
            }
        }
        for ([_]Shape{
            .{ .rows = 3, .n = 4096, .k = 512 },
            .{ .rows = 8, .n = 9000, .k = 512 },
        }) |shape| {
            var p = Split.init(a, .dense);
            defer p.deinit();
            try std.testing.expect(try p.prepare(shape, .random, shape.n + shape.rows));
            const s = p.rig.stream();
            const q_len: c_int = @intCast(shape.rows);
            const nsplit = sparse.qsaNaxSplitNSplit(q_len);
            var sg = metal.Geometry{ .grid = .{ q_len * 32, HK * 2, nsplit }, .tg = .{ 32, 2, 1 } };
            sg.out(&.{ HQ, q_len, nsplit, BD }, .float32);
            sg.out(&.{ HQ, q_len, nsplit, 2 }, .float32);
            sg.int("GQA", GQA);
            sg.int("PAIR", 0);
            sg.int("NSPLIT", nsplit);
            try p.rig.launch(&nax_split_launch, sg, &.{ p.args[0], p.args[3], p.args[4], p.args[1], p.args[2] });
            var mg = metal.Geometry{ .grid = .{ BD, q_len, HQ }, .tg = .{ BD, 1, 1 } };
            mg.out(&.{ 1, HQ, q_len, BD }, .bfloat16);
            mg.dtype("T", .bfloat16);
            var m = metal.Rig.init(a);
            defer m.deinit();
            try m.launch(&merge_launch, mg, &.{ p.rig.output(0), p.rig.output(1) });
            const ours = try a.dupe(u8, m.outputBytes());
            defer a.free(ours);
            const dv = DenseKVView{ .k = p.args[3], .v = p.args[4], .owned = false };
            const got = (try sparse.qsaSparseAttn(s, p.args[0], &dv, p.args[2], RATIO, SCALE)) orelse return error.Declined;
            defer _ = mlx.mlx_array_free(got);
            try std.testing.expectEqualSlices(u8, try m.bytesOf(&.{got}), ours);
        }
    }
    inline for (.{ Kv.q8, Kv.q4 }) |kv| {
        for ([_]usize{ 1, 2, 4 }) |ql| {
            var p = Slots.initSeq(a, kv, ql);
            defer p.deinit();
            for ([_]usize{ 2, 4 }) |n| {
                try std.testing.expect(try p.prepare(.{ .rows = 512, .n = 2100, .k = n }, .random, n + ql * 17));
                const got = try p.chained();
                defer a.free(got[0]);
                try std.testing.expectEqualSlices(u8, got[1], got[0]);
            }
        }
    }
    for ([_]usize{ 1, 2, 4 }) |ql| {
        var p = Slots.initSeq(a, .sym8, ql);
        defer p.deinit();
        const ns: []const usize = if (ql == 1) &[_]usize{ 2, 4, 6 } else &[_]usize{ 2, 4 };
        for (ns) |n| {
            try std.testing.expect(try p.prepare(.{ .rows = 512, .n = 2100, .k = n }, .random, n + ql * 19));
            const got = try p.chained();
            defer a.free(got[0]);
            try std.testing.expectEqualSlices(u8, got[1], got[0]);
        }
    }
    inline for (.{ false, true }) |placed| {
        var d = DecSym8.init(a, placed);
        defer d.deinit();
        for (dec_sym8_served) |shape| {
            try std.testing.expect(try d.prepare(shape, .random, shape.n + @intFromBool(placed)));
            const got = try d.chained();
            defer a.free(got[0]);
            try std.testing.expectEqualSlices(u8, got[1], got[0]);
        }
    }
    if (device.naxAvailable()) {
        for ([_]usize{ 1, 2, 4 }) |ql| {
            var p = Slots.initSeq(a, .dense, ql);
            defer p.deinit();
            const ns: []const usize = if (ql == 1) &[_]usize{ 2, 4, 12 } else &[_]usize{ 2, 4 };
            for (ns) |n| {
                try std.testing.expect(try p.prepare(.{ .rows = 512, .n = 2100, .k = n }, .random, n + ql * 23));
                const got = try p.chained();
                defer a.free(got[0]);
                try std.testing.expectEqualSlices(u8, got[1], got[0]);
            }
        }
    }
}

test "kernel contract qwen4_exp: qsa_attn dense slots passes gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    inline for (.{ 1, 2, 4 }) |ql| {
        try set.add(Slots, .initSeq(a, .dense, ql), .{
            .name = std.fmt.comptimePrint("qsa_attn split slots bf16 cache (S={d}, 16 splits)", .{ql}),
            .accum = .f32,
            .depth = noDepth,
            .out = .f32,
            .served = if (ql == 1)
                &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 9000, .k = 4 }, .{ .rows = 512, .n = 2052, .k = 12 } }
            else
                &.{ .{ .rows = 512, .n = 2100, .k = 2 }, .{ .rows = 512, .n = 2052, .k = 4 } },
            .known = nan_split,
        }, null);
    }
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 3), t.passed);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}
