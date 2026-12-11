//! qsa_decode's two launches in the kernel contract. The split pass gives each (head, split of 32 visible keys) its
//! running max m (log2 units), denominator l and unnormalized output acc; the merge pass rescales the splits and
//! divides. Parts (rows = q heads per kv head, n = kv, k = the 256 head dims) is held to float64 per split on the
//! kernel's own m: |m - max score| within the scores' bound, l and acc within each term's exp2 and sum errors. Merge
//! (rows = q heads, n = 256, k = splits) is held to float64 on its inputs. Chained, the launches are
//! `qsa_decode.attend`'s bytes, over a strided cache view as the decode step binds it.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const kc = @import("../../../testing/kernel_contract/root.zig");
const host = @import("../../../testing/kernel_contract/host.zig");
const qsa_decode = @import("decode.zig");
const DenseKVView = @import("../kv_view.zig").DenseKVView;

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const BD = 256;
const CH = 32;
const HK = 2;
const KB = 512;
const RATIO = 4;
const SCALE: f32 = 1.0 / 16.0;
const LOG2E: f64 = 1.44269504088896340736;
/// A score's chain: q times the f32 scale, the lane's two fma chains of four and their sum, the five-stage butterfly.
const SCORE_DEPTH = 12;
/// exp2's relative error, priced at 16 f32 ulps.
const EXP2_ERR: f64 = 0x1p-20;
/// An empty split's max as the kernel writes it (f32).
const EMPTY_M: f64 = @as(f32, -3.0e38);
/// Rows of the cache past kv: the view the kernels read is strided.
const SPARE = 64;

const parts_launch: metal.Launch = .{
    .name = "msv_qsa_dec_parts",
    .inputs = &.{ "q", "scl", "blocks", "k", "v", "dk", "dv", "place" },
    .outputs = &.{ "pacc", "pml" },
    .source = qsa_decode.PARTS_SOURCE,
    .header = qsa_decode.HEADER,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const parts_2seg_launch: metal.Launch = .{
    .name = "msv_qsa_dec_parts_2seg",
    .inputs = &.{ "q", "scl", "blocks", "pk", "pv", "k", "v", "dk", "dv", "place" },
    .outputs = &.{ "pacc", "pml" },
    .source = qsa_decode.PARTS_SOURCE,
    .header = qsa_decode.TWO_SEG_HEADER,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const shared_slots_names = qsa_decode.sharedSlotInputNames();
const shared_slots_launch: metal.Launch = .{
    .name = "msv_qsa_dec_parts_shared_slots",
    .inputs = &shared_slots_names,
    .outputs = &.{ "pacc", "pml" },
    .source = qsa_decode.SHARED_SLOTS_SOURCE,
    .header = qsa_decode.HEADER,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const merge_launch: metal.Launch = .{
    .name = "msv_qsa_dec_merge",
    .inputs = &.{ "pacc", "pml" },
    .outputs = &.{"out"},
    .source = qsa_decode.MERGE_SOURCE,
    .header = qsa_decode.HEADER,
    .contiguous = false,
    // NS floats and the denominator, at the longest served cache.
    .tg_bytes = 4 * 512 + 4,
    .m1 = 1024,
    .m2 = 1024,
};

/// Splits for `kb` picks of RATIO keys and the incomplete tail, as the wrapper counts them.
fn splits(kb: usize) usize {
    return (kb * RATIO + RATIO - 1 + CH - 1) / CH;
}

/// The decode step's operands: q, a strided K/V cache view and the indexer's sorted picks.
const Operands = struct {
    hq: usize = 0,
    kv: usize = 0,
    placed: bool = false,
    draft_len: usize = 0,
    live_end: usize = 0,
    dead_end: usize = 0,
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    dk: []f64 = &.{},
    dv: []f64 = &.{},
    picks: []f64 = &.{},
    views: [4]mlx.mlx_array = @splat(.{ .ctx = null }),

    fn deinit(o: *Operands, a: std.mem.Allocator) void {
        for ([_][]f64{ o.q, o.k, o.v, o.dk, o.dv, o.picks }) |x| a.free(x);
        o.dropViews();
        o.* = .{};
    }

    fn dropViews(o: *Operands) void {
        for (&o.views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    fn cap(o: *const Operands) usize {
        return o.kv + SPARE;
    }

    /// Random bf16 operands; under `.nonfinite` head 0's q holds a NaN, one visible key of kv head 1 a +Inf and one
    /// value of kv head 0 a -Inf. `.stress`: q 1 and K 0 (every score exactly 0, every weight 1), V mirrored integers
    /// down each split's 32 keys (big values a split's partial sums carry past fp16 and off bf16's grid).
    fn fill(o: *Operands, a: std.mem.Allocator, hq: usize, kv: usize, placed: bool, draft_len: usize, fill_kind: spec.Fill, seed: u64) !void {
        o.deinit(a);
        o.hq = hq;
        o.kv = kv;
        o.placed = placed;
        o.draft_len = draft_len;
        o.live_end = if (placed) kv - 6 else kv;
        o.dead_end = if (placed and draft_len == 0) kv - 2 else if (placed) 0 else kv;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        o.q = try a.alloc(f64, hq * BD);
        o.k = try a.alloc(f64, HK * o.cap() * BD);
        o.v = try a.alloc(f64, HK * o.cap() * BD);
        if (draft_len > 0) {
            o.dk = try a.alloc(f64, HK * draft_len * BD);
            o.dv = try a.alloc(f64, HK * draft_len * BD);
            for (o.dk) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
            for (o.dv) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        }
        for (o.q) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        for (o.k) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        for (o.v) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        const nb = o.live_end / RATIO;
        const pool = try a.alloc(usize, nb);
        defer a.free(pool);
        for (pool, 0..) |*p, i| p.* = i;
        rng.shuffle(usize, pool);
        o.picks = try a.alloc(f64, KB);
        for (o.picks, pool[0..KB]) |*p, b| p.* = @floatFromInt(b);
        std.mem.sort(f64, o.picks, {}, std.sort.asc(f64));
        if (fill_kind == .stress) {
            @memset(o.q, 1);
            @memset(o.k, 0);
            if (draft_len > 0) @memset(o.dk, 0);
            const L = o.visible();
            var live_js: [CH]usize = undefined;
            for (0..HK) |g| for (0..BD) |d| {
                var j: usize = 0;
                while (j < L) : (j += CH) {
                    const hi = @min(j + CH, L);
                    var n: usize = 0;
                    for (j..hi) |jj| if (!o.isDead(jj)) {
                        live_js[n] = jj;
                        n += 1;
                    };
                    for (0..n / 2) |i| {
                        // Sixteen of these overflow fp16 together; they and an offset of 32 are on bf16's grid.
                        const big: f64 = @floatFromInt(32 * (128 + rng.uintLessThan(u32, 128)));
                        o.vSlot(g, live_js[i], d).* = big;
                        o.vSlot(g, live_js[n / 2 + i], d).* = -big + @as(f64, if (i % 5 == 0) 32 else 0);
                    }
                    if (n % 2 == 1) o.vSlot(g, live_js[n - 1], d).* = 3;
                }
            };
        }
        if (fill_kind == .nonfinite) {
            o.q[3] = std.math.nan(f64);
            o.k[(1 * o.cap() + o.pos(40)) * BD + 7] = std.math.inf(f64);
            o.v[(0 * o.cap() + o.pos(900)) * BD + 11] = -std.math.inf(f64);
        }
    }

    fn selLen(o: *const Operands) usize {
        const nb: usize = o.live_end / RATIO;
        return (if (nb < KB) nb else KB) * RATIO;
    }

    fn tailStart(o: *const Operands) usize {
        return (o.live_end / RATIO) * RATIO;
    }

    /// Visible keys: the picks' blocks, then the live tail + draft rows (or full tail when draft_len == 0).
    fn visible(o: *const Operands) usize {
        if (o.placed and o.draft_len > 0) return o.selLen() + (o.live_end - o.tailStart()) + o.draft_len;
        return o.selLen() + (o.kv - o.tailStart());
    }

    fn draftIdx(o: *const Operands, j: usize) ?usize {
        if (!o.placed or o.draft_len == 0) return null;
        const base = o.selLen() + (o.live_end - o.tailStart());
        if (j >= base) return j - base;
        return null;
    }

    /// The cache row of key slot `j` (for non-draft slots).
    fn pos(o: *const Operands, j: usize) usize {
        const sl = o.selLen();
        if (j < sl) return @as(usize, @intFromFloat(o.picks[j / RATIO])) * RATIO + j % RATIO;
        return o.tailStart() + (j - sl);
    }

    fn vSlot(o: *Operands, g: usize, j: usize, d: usize) *f64 {
        if (o.draftIdx(j)) |dp| return &o.dv[(g * o.draft_len + dp) * BD + d];
        return &o.v[(g * o.cap() + o.pos(j)) * BD + d];
    }

    fn vRow(o: *const Operands, g: usize, j: usize) []const f64 {
        if (o.draftIdx(j)) |dp| return o.dv[(g * o.draft_len + dp) * BD ..][0..BD];
        return o.v[(g * o.cap() + o.pos(j)) * BD ..][0..BD];
    }

    fn isDead(o: *const Operands, j: usize) bool {
        if (!o.placed or o.draft_len > 0 or j < o.selLen()) return false;
        const p = o.pos(j);
        return p >= o.live_end and p < o.dead_end;
    }

    /// q, scl, blocks, K, V, dk, dv and place as `attend` binds them, the caches sliced to kv rows of their capacity.
    fn bind(o: *Operands, rig: *metal.Rig) ![8]mlx.mlx_array {
        o.dropViews();
        const s = rig.stream();
        const q = try rig.input(.bfloat16, &.{ 1, @intCast(o.hq), 1, BD }, o.q);
        const scl = try rig.input(.float32, &.{1}, &.{SCALE});
        const blocks = try rig.input(.int32, &.{ 1, 1, KB }, o.picks);
        const place_vals = [2]f64{
            if (o.placed) @floatFromInt(o.live_end) else 0,
            if (o.placed and o.draft_len == 0) @floatFromInt(o.dead_end) else 0,
        };
        const place = try rig.input(.int32, &.{2}, &place_vals);
        const full = [2]mlx.mlx_array{ try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.cap()), BD }, o.k), try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.cap()), BD }, o.v) };
        for (o.views[0..2], full) |*view, f| {
            view.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(view, f, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(o.kv), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        }
        const dk = if (o.draft_len > 0) try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.draft_len), BD }, o.dk) else o.views[0];
        const dv = if (o.draft_len > 0) try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.draft_len), BD }, o.dv) else o.views[1];
        return .{ q, scl, blocks, o.views[0], o.views[1], dk, dv, place };
    }

    fn splitPrefixLen(kv: usize) usize {
        return kv - @max(@as(usize, 17), @min(kv / 4, 67));
    }

    fn bindTwoSeg(o: *Operands, a: std.mem.Allocator, rig: *metal.Rig) ![10]mlx.mlx_array {
        o.dropViews();
        const s = rig.stream();
        const q = try rig.input(.bfloat16, &.{ 1, @intCast(o.hq), 1, BD }, o.q);
        const scl = try rig.input(.float32, &.{1}, &.{SCALE});
        const blocks = try rig.input(.int32, &.{ 1, 1, KB }, o.picks);
        const place_vals = [2]f64{
            if (o.placed) @floatFromInt(o.live_end) else 0,
            if (o.placed and o.draft_len == 0) @floatFromInt(o.dead_end) else 0,
        };
        const place = try rig.input(.int32, &.{2}, &place_vals);
        const pl = splitPrefixLen(o.kv);
        const tl = o.kv - pl;
        const pcap = pl + SPARE;
        const tcap = tl + SPARE;
        const pbuf = try a.alloc(f64, HK * pcap * BD);
        defer a.free(pbuf);
        const tbuf = try a.alloc(f64, HK * tcap * BD);
        defer a.free(tbuf);
        for ([_][]const f64{ o.k, o.v }, 0..) |src, ki| {
            @memset(pbuf, 0);
            @memset(tbuf, 0);
            for (0..HK) |g| {
                @memcpy(pbuf[g * pcap * BD ..][0 .. pl * BD], src[g * o.cap() * BD ..][0 .. pl * BD]);
                @memcpy(tbuf[g * tcap * BD ..][0 .. tl * BD], src[(g * o.cap() + pl) * BD ..][0 .. tl * BD]);
            }
            const pf = try rig.input(.bfloat16, &.{ 1, HK, @intCast(pcap), BD }, pbuf);
            const tf = try rig.input(.bfloat16, &.{ 1, HK, @intCast(tcap), BD }, tbuf);
            o.views[ki] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&o.views[ki], pf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(pl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            o.views[2 + ki] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&o.views[2 + ki], tf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(tl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        }
        const dk = if (o.draft_len > 0) try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.draft_len), BD }, o.dk) else o.views[2];
        const dv = if (o.draft_len > 0) try rig.input(.bfloat16, &.{ 1, HK, @intCast(o.draft_len), BD }, o.dv) else o.views[3];
        return .{ q, scl, blocks, o.views[0], o.views[1], o.views[2], o.views[3], dk, dv, place };
    }

    /// Head `h`'s score of visible key `j` (log2 units) and its bound.
    fn score(o: *const Operands, h: usize, j: usize) [2]f64 {
        const g = h / (o.hq / HK);
        const krow = if (o.draftIdx(j)) |dp|
            o.dk[(g * o.draft_len + dp) * BD ..][0..BD]
        else
            o.k[(g * o.cap() + o.pos(j)) * BD ..][0..BD];
        const d = host.dot(o.q[h * BD ..][0..BD], krow);
        const c = @as(f64, SCALE) * LOG2E;
        return .{ d[0] * c, spec.gamma(SCORE_DEPTH, 0x1p-24) * d[1] * c };
    }
};

pub const Parts = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &parts_launch,
    placed: bool = false,
    draft_len: usize = 0,
    two_seg: bool = false,
    /// Planted control: launches `PLACED=0` against the placed reference so gate `.shapes` must fail.
    control_drop_placed: bool = false,
    ops: Operands = .{},
    shape: Shape = undefined,
    args: [10]mlx.mlx_array = undefined,
    n_args: usize = 8,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator) Parts {
        return .{ .rig = metal.Rig.init(a) };
    }

    fn initPlaced(a: std.mem.Allocator) Parts {
        return .{ .rig = metal.Rig.init(a), .placed = true };
    }

    fn initPlacedDraft(a: std.mem.Allocator) Parts {
        return .{ .rig = metal.Rig.init(a), .placed = true, .draft_len = 3 };
    }

    fn initTwoSeg(a: std.mem.Allocator, placed: bool) Parts {
        return .{ .rig = metal.Rig.init(a), .launch = &parts_2seg_launch, .placed = placed, .two_seg = true };
    }
    }

    fn initPlacedControl(a: std.mem.Allocator) Parts {
        return .{ .rig = metal.Rig.init(a), .placed = true, .control_drop_placed = true };
    }

    fn initPlacedDraftControl(a: std.mem.Allocator) Parts {
        return .{ .rig = metal.Rig.init(a), .placed = true, .draft_len = 3, .control_drop_placed = true };
    }

    fn splitCount(self: *const Parts) usize {
        if (self.placed and self.draft_len > 0) return @intCast(qsa_decode.placedSplits(KB, RATIO, 0));
        return if (self.placed) @intCast(qsa_decode.placedSplits(KB, RATIO, 8)) else splits(KB);
    }

    pub fn deinit(self: *Parts) void {
        self.ops.deinit(self.rig.a);
        self.rig.deinit();
    }

    pub fn geometry(self: *const Parts, shape: Shape) ?metal.Geometry {
        const live_end = if (self.placed) shape.n -| 6 else shape.n;
        if (shape.rows < 1 or shape.rows > 32 or shape.k != BD or live_end / RATIO < KB) return null;
        const gqa: c_int = @intCast(shape.rows);
        const ns: c_int = @intCast(self.splitCount());
        const hq = gqa * HK;
        var g = metal.Geometry{ .grid = .{ ns * gqa * 32, HK, 1 }, .tg = .{ gqa * 32, 1, 1 } };
        g.out(&.{ hq, ns, BD }, .float32);
        g.out(&.{ hq, ns, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("GQA", gqa);
        g.int("KB", KB);
        g.int("RATIO", RATIO);
        g.int("CH", CH);
        g.int("NS", ns);
        g.int("PLACED", @intFromBool(self.placed and !self.control_drop_placed));
        return g;
    }

    pub fn prepare(self: *Parts, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        self.rig.reset();
        try self.ops.fill(self.rig.a, shape.rows * HK, shape.n, self.placed, self.draft_len, fill, seed);
        if (self.two_seg) {
            self.args = try self.ops.bindTwoSeg(self.rig.a, &self.rig);
            self.n_args = 10;
        } else {
            self.args[0..8].* = try self.ops.bind(&self.rig);
            self.n_args = 8;
        }
        return true;
    }

    pub fn run(self: *Parts) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.n_args]);
    }

    pub fn count(self: *const Parts) usize {
        return self.ops.hq * self.splitCount() * (BD + 2);
    }

    /// The outputs with each split's max taken exactly and its sums run in `acc` (null: float64): gate 4, whose
    /// stress scores are all 0.
    fn exact(self: *Parts, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const a = self.rig.a;
        const o = &self.ops;
        const ns = self.splitCount();
        const n_acc = o.hq * ns * BD;
        const L = o.visible();
        const t = try a.alloc(f64, CH);
        defer a.free(t);
        const p = try a.alloc(f64, CH);
        defer a.free(p);
        var live_js: [CH]usize = undefined;
        for (0..o.hq) |h| for (0..ns) |s| {
            const row = h * ns + s;
            const lo = s * CH;
            const hi = @min(lo + CH, L);
            var terms: usize = 0;
            if (lo < hi) {
                for (lo..hi) |j| if (!o.isDead(j)) {
                    live_js[terms] = j;
                    terms += 1;
                };
            }
            if (terms == 0) {
                @memset(out[row * BD ..][0..BD], 0);
                out[n_acc + 2 * row] = EMPTY_M;
                out[n_acc + 2 * row + 1] = 0;
                continue;
            }
            var m: f64 = -std.math.inf(f64);
            for (live_js[0..terms]) |j| m = @max(m, o.score(h, j)[0]);
            for (p[0..terms], live_js[0..terms]) |*x, j| x.* = std.math.exp2(o.score(h, j)[0] - m);
            const g = h / (o.hq / HK);
            for (0..BD) |d| {
                for (t[0..terms], p[0..terms], live_js[0..terms]) |*x, w, j| x.* = w * o.vRow(g, j)[d];
                out[row * BD + d] = if (acc) |ac| spec.sumIn(ac, order, t[0..terms]) else host.sum(t[0..terms]);
            }
            out[n_acc + 2 * row] = m;
            out[n_acc + 2 * row + 1] = if (acc) |ac| spec.sumIn(ac, order, p[0..terms]) else host.sum(p[0..terms]);
        };
    }

    pub fn reference(self: *Parts, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.exact(null, .sequential, want);
    }

    pub fn simulate(self: *Parts, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.exact(acc, order, out);
    }

    /// Per (head, split): m within the scores' bound of their max (a NaN score makes it NaN); then l and acc on the
    /// kernel's own m, each term 2^(score - m) priced with its score's bound, exp2 and the rescales, and the sums.
    pub fn check(self: *Parts, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const o = &self.ops;
        const ns = self.splitCount();
        const out = self.rig.outputBytes();
        const n_acc = o.hq * ns * BD;
        const L = o.visible();
        const got = try a.alloc(f64, BD + 2);
        defer a.free(got);
        const want = try a.alloc(f64, 3 * (BD + 2));
        defer a.free(want);
        const sc = try a.alloc(f64, 2 * CH);
        defer a.free(sc);
        var live_js: [CH]usize = undefined;
        var planted: usize = 0;
        for (0..o.hq) |h| for (0..ns) |s| {
            const row = h * ns + s;
            for (0..BD) |d| got[d] = spec.read(.f32, out, row * BD + d);
            got[BD] = spec.read(.f32, out, n_acc + 2 * row);
            got[BD + 1] = spec.read(.f32, out, n_acc + 2 * row + 1);
            const lo = s * CH;
            const hi = @min(lo + CH, L);
            var terms: usize = 0;
            if (lo < hi) {
                for (lo..hi) |j| if (!o.isDead(j)) {
                    live_js[terms] = j;
                    terms += 1;
                };
            }
            const w = want[0 .. BD + 2];
            const allow = want[BD + 2 .. 2 * (BD + 2)];
            if (terms == 0) {
                // An empty split: no live key, the skip flag.
                @memset(w, 0);
                w[BD] = EMPTY_M;
                @memset(allow, 0);
            } else {
                var m: f64 = -std.math.inf(f64);
                var dm: f64 = 0;
                var nan = false;
                for (live_js[0..terms], 0..) |j, i| {
                    const x = o.score(h, j);
                    sc[2 * i] = x[0];
                    sc[2 * i + 1] = x[1];
                    if (std.math.isNan(x[0])) nan = true else m = @max(m, x[0]);
                    dm = @max(dm, x[1]);
                }
                w[BD] = if (nan) std.math.nan(f64) else m;
                allow[BD] = dm;
                const mk = got[BD];
                const g = h / (o.hq / HK);
                var l: f64 = 0;
                var lm: f64 = 0;
                for (0..terms) |i| {
                    const p = std.math.exp2(sc[2 * i] - mk);
                    l += p;
                    lm += p * (std.math.exp2(sc[2 * i + 1]) - 1 + 6 * EXP2_ERR);
                }
                w[BD + 1] = l;
                allow[BD + 1] = lm + spec.gamma(@floatFromInt(terms + 8), 0x1p-24) * @abs(l) + 0x1p-149;
                for (0..BD) |d| {
                    var acc: f64 = 0;
                    var am: f64 = 0;
                    var mag: f64 = 0;
                    for (0..terms) |i| {
                        const p = std.math.exp2(sc[2 * i] - mk);
                        const v = o.vRow(g, live_js[i])[d];
                        acc += p * v;
                        am += @abs(p * v) * (std.math.exp2(sc[2 * i + 1]) - 1 + 6 * EXP2_ERR);
                        mag += @abs(p * v);
                    }
                    w[d] = acc;
                    allow[d] = am + spec.gamma(@floatFromInt(terms + 8), 0x1p-24) * mag + 0x1p-149;
                }
            }
            for (w) |x| {
                if (spec.classOf(x) != .finite) planted += 1;
            }
            var why_buf: [200]u8 = undefined;
            if (host.within(&why_buf, if (at == .nonfinite) .repeat else at, got, w, allow)) |why| {
                return std.fmt.bufPrint(&self.msg, "head {d} split {d}: {s}", .{ h, s, why }) catch &self.msg;
            }
        };
        if (at == .nonfinite and planted == 0) return "the planted values leave every output finite: no proof";
        return null;
    }

    /// Both launches through the declared ones and `qsa_decode.attend` on the same operands: ours and its bytes.
    fn chained(self: *Parts) ![2][]const u8 {
        const a = self.rig.a;
        try self.run();
        var pa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pa);
        var pm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pm);
        try mlx.check(mlx.mlx_array_set(&pa, self.rig.output(0)));
        try mlx.check(mlx.mlx_array_set(&pm, self.rig.output(1)));
        try self.rig.launch(&merge_launch, Merge.geometryAt(.{ .rows = self.ops.hq, .n = BD, .k = splits(KB) }).?, &.{ pa, pm });
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);
        const y = if (self.two_seg)
            (try qsa_decode.attendTwoSeg(self.rig.stream(), self.args[0], self.args[3], self.args[4], self.args[5], self.args[6], self.args[2], RATIO, SCALE)) orelse return error.Declined
        else
            (try qsa_decode.attend(self.rig.stream(), self.args[0], self.args[3], self.args[4], self.args[2], RATIO, SCALE)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

/// Batched shared-prefix slots (`msv_qsa_dec_parts_shared_slots`): `shape.rows` = GQA heads,
/// `shape.n` = shared prefix length, `shape.k` = active slot count (2..11). Each slot has its
/// own tail length and picks while sharing one strided prefix `(pk, pv)`.
pub const SharedSlots = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &shared_slots_launch,
    shape: Shape = undefined,
    ops: [qsa_decode.MAX_SHARED_SLOTS]Operands = @splat(.{}),
    n_slots: usize = 0,
    p_len: usize = 0,
    p_cap: usize = 0,
    t_caps: [qsa_decode.MAX_SHARED_SLOTS]usize = @splat(0),
    t_lens: [qsa_decode.MAX_SHARED_SLOTS]usize = @splat(0),
    p_views: [2]mlx.mlx_array = @splat(.{ .ctx = null }),
    t_views: [2 * qsa_decode.MAX_SHARED_SLOTS]mlx.mlx_array = @splat(.{ .ctx = null }),
    args: [6 + 2 * qsa_decode.MAX_SHARED_SLOTS]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator) SharedSlots {
        return .{ .rig = metal.Rig.init(a) };
    }

    fn dropViews(self: *SharedSlots) void {
        for (&self.p_views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
        for (&self.t_views) |*x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x.*);
            x.* = .{ .ctx = null };
        };
    }

    pub fn deinit(self: *SharedSlots) void {
        self.dropViews();
        for (self.ops[0..self.n_slots]) |*o| o.deinit(self.rig.a);
        self.rig.deinit();
    }

    pub fn geometry(_: *const SharedSlots, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > 32 or shape.k < 2 or shape.k > qsa_decode.MAX_SHARED_SLOTS) return null;
        if (shape.n / RATIO < KB) return null;
        const gqa: c_int = @intCast(shape.rows);
        const n: c_int = @intCast(shape.k);
        const ns: c_int = @intCast(splits(KB));
        const total_hq = n * gqa * HK;
        var g = metal.Geometry{ .grid = .{ ns * gqa * 32, HK, n }, .tg = .{ gqa * 32, 1, 1 } };
        g.out(&.{ total_hq, ns, BD }, .float32);
        g.out(&.{ total_hq, ns, 2 }, .float32);
        g.dtype("T", .bfloat16);
        g.int("GQA", gqa);
        g.int("KB", KB);
        g.int("RATIO", RATIO);
        g.int("CH", CH);
        g.int("NS", ns);
        return g;
    }

    pub fn prepare(self: *SharedSlots, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.dropViews();
        for (self.ops[0..self.n_slots]) |*o| o.deinit(a);
        self.shape = shape;
        self.n_slots = shape.k;
        self.p_len = shape.n;
        self.p_cap = shape.n + SPARE;
        const hq = shape.rows * HK;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        // One shared prefix K/V for all slots.
        const pk_host = try a.alloc(f64, HK * self.p_cap * BD);
        defer a.free(pk_host);
        const pv_host = try a.alloc(f64, HK * self.p_cap * BD);
        defer a.free(pv_host);
        for (pk_host) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));
        for (pv_host) |*x| x.* = host.rt(.bfloat16, rng.floatNorm(f64));

        // Build per-slot Operands with identical [0..p_len) prefix and distinct private tails.
        for (0..self.n_slots) |si| {
            const tl = 19 + si * 7;
            self.t_lens[si] = tl;
            self.t_caps[si] = tl + SPARE;
            const kv = self.p_len + tl;
            try self.ops[si].fill(a, hq, kv, false, if (fill == .stress) .stress else .random, seed + 100 + si);
            if (fill == .stress) {
                if (si == 0) {
                    for (0..HK) |g| {
                        @memcpy(pk_host[g * self.p_cap * BD ..][0 .. self.p_len * BD], self.ops[0].k[g * self.ops[0].cap() * BD ..][0 .. self.p_len * BD]);
                        @memcpy(pv_host[g * self.p_cap * BD ..][0 .. self.p_len * BD], self.ops[0].v[g * self.ops[0].cap() * BD ..][0 .. self.p_len * BD]);
                    }
                } else {
                    @memcpy(self.ops[si].picks, self.ops[0].picks);
                    @memset(self.ops[si].v, 3);
                    for (0..HK) |g| {
                        @memcpy(self.ops[si].k[g * self.ops[si].cap() * BD ..][0 .. self.p_len * BD], pk_host[g * self.p_cap * BD ..][0 .. self.p_len * BD]);
                        @memcpy(self.ops[si].v[g * self.ops[si].cap() * BD ..][0 .. self.p_len * BD], pv_host[g * self.p_cap * BD ..][0 .. self.p_len * BD]);
                    }
                }
            } else {
                for (0..HK) |g| {
                    @memcpy(self.ops[si].k[g * self.ops[si].cap() * BD ..][0 .. self.p_len * BD], pk_host[g * self.p_cap * BD ..][0 .. self.p_len * BD]);
                    @memcpy(self.ops[si].v[g * self.ops[si].cap() * BD ..][0 .. self.p_len * BD], pv_host[g * self.p_cap * BD ..][0 .. self.p_len * BD]);
                }
            }
        }
        if (fill == .nonfinite) {
            self.ops[0].q[3] = std.math.nan(f64);
            const p0 = self.ops[0].pos(40);
            if (p0 < self.p_len) {
                pk_host[(1 * self.p_cap + p0) * BD + 7] = std.math.inf(f64);
                for (0..self.n_slots) |si| self.ops[si].k[(1 * self.ops[si].cap() + p0) * BD + 7] = std.math.inf(f64);
            } else {
                self.ops[0].k[(1 * self.ops[0].cap() + p0) * BD + 7] = std.math.inf(f64);
            }
            const pv_pos = self.ops[self.n_slots - 1].pos(self.ops[self.n_slots - 1].visible() - 1);
            self.ops[self.n_slots - 1].v[(0 * self.ops[self.n_slots - 1].cap() + pv_pos) * BD + 11] = -std.math.inf(f64);
            if (pv_pos < self.p_len) {
                pv_host[(0 * self.p_cap + pv_pos) * BD + 11] = -std.math.inf(f64);
                for (0..self.n_slots) |si| self.ops[si].v[(0 * self.ops[si].cap() + pv_pos) * BD + 11] = -std.math.inf(f64);
            }
        }

        self.rig.reset();
        const st = self.rig.stream();
        const q_all = try a.alloc(f64, self.n_slots * hq * BD);
        defer a.free(q_all);
        const b_all = try a.alloc(f64, self.n_slots * KB);
        defer a.free(b_all);
        for (0..self.n_slots) |si| {
            @memcpy(q_all[si * hq * BD ..][0 .. hq * BD], self.ops[si].q);
            @memcpy(b_all[si * KB ..][0..KB], self.ops[si].picks);
        }
        self.args[0] = try self.rig.input(.bfloat16, &.{ @intCast(self.n_slots), @intCast(hq), 1, BD }, q_all);
        self.args[1] = try self.rig.input(.float32, &.{1}, &.{SCALE});
        self.args[2] = try self.rig.input(.int32, &.{ @intCast(self.n_slots), 1, KB }, b_all);
        const pk_full = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(self.p_cap), BD }, pk_host);
        const pv_full = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(self.p_cap), BD }, pv_host);
        self.p_views[0] = mlx.mlx_array_new();
        self.p_views[1] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&self.p_views[0], pk_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(self.p_len), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
        try mlx.check(mlx.mlx_slice(&self.p_views[1], pv_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(self.p_len), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
        self.args[3] = self.p_views[0];
        self.args[4] = self.p_views[1];

        var meta_f: [5 + 2 * qsa_decode.MAX_SHARED_SLOTS]f64 = @splat(0);
        meta_f[0] = @floatFromInt(hq);
        meta_f[1] = @floatFromInt(HK);
        meta_f[2] = @floatFromInt(self.p_len);
        meta_f[3] = @floatFromInt(self.p_cap);
        meta_f[4] = @floatFromInt(self.n_slots);
        for (0..self.n_slots) |si| {
            const tl = self.t_lens[si];
            const tcap = self.t_caps[si];
            const tk_host = try a.alloc(f64, HK * tcap * BD);
            defer a.free(tk_host);
            const tv_host = try a.alloc(f64, HK * tcap * BD);
            defer a.free(tv_host);
            @memset(tk_host, 0);
            @memset(tv_host, 0);
            for (0..HK) |g| {
                @memcpy(tk_host[g * tcap * BD ..][0 .. tl * BD], self.ops[si].k[(g * self.ops[si].cap() + self.p_len) * BD ..][0 .. tl * BD]);
                @memcpy(tv_host[g * tcap * BD ..][0 .. tl * BD], self.ops[si].v[(g * self.ops[si].cap() + self.p_len) * BD ..][0 .. tl * BD]);
            }
            const tkf = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(tcap), BD }, tk_host);
            const tvf = try self.rig.input(.bfloat16, &.{ 1, HK, @intCast(tcap), BD }, tv_host);
            self.t_views[2 * si] = mlx.mlx_array_new();
            self.t_views[2 * si + 1] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&self.t_views[2 * si], tkf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(tl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            try mlx.check(mlx.mlx_slice(&self.t_views[2 * si + 1], tvf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, HK, @intCast(tl), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, st));
            self.args[5 + 2 * si] = self.t_views[2 * si];
            self.args[5 + 2 * si + 1] = self.t_views[2 * si + 1];
            meta_f[5 + 2 * si] = @floatFromInt(tl);
            meta_f[6 + 2 * si] = @floatFromInt(tcap);
        }
        for (self.n_slots..qsa_decode.MAX_SHARED_SLOTS) |si| {
            self.args[5 + 2 * si] = self.t_views[0];
            self.args[5 + 2 * si + 1] = self.t_views[1];
            meta_f[5 + 2 * si] = @floatFromInt(self.t_lens[0]);
            meta_f[6 + 2 * si] = @floatFromInt(self.t_caps[0]);
        }
        self.args[5 + 2 * qsa_decode.MAX_SHARED_SLOTS] = try self.rig.input(.int32, &.{meta_f.len}, &meta_f);
        return true;
    }

    pub fn run(self: *SharedSlots) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SharedSlots) usize {
        return self.n_slots * (self.shape.rows * HK) * splits(KB) * (BD + 2);
    }

    fn exact(self: *SharedSlots, acc: ?spec.Accum, order: spec.Order, out: []f64) !void {
        const a = self.rig.a;
        const hq = self.shape.rows * HK;
        const ns = splits(KB);
        const total_hq = self.n_slots * hq;
        const n_acc = total_hq * ns * BD;
        const t = try a.alloc(f64, CH);
        defer a.free(t);
        const p = try a.alloc(f64, CH);
        defer a.free(p);
        for (0..self.n_slots) |si| {
            const o = &self.ops[si];
            const L = o.visible();
            for (0..hq) |h| for (0..ns) |s| {
                const row = (si * hq + h) * ns + s;
                const lo = s * CH;
                const hi = @min(lo + CH, L);
                if (lo >= hi) {
                    @memset(out[row * BD ..][0..BD], 0);
                    out[n_acc + 2 * row] = EMPTY_M;
                    out[n_acc + 2 * row + 1] = 0;
                    continue;
                }
                const terms = hi - lo;
                var m: f64 = -std.math.inf(f64);
                for (lo..hi) |j| m = @max(m, o.score(h, j)[0]);
                for (p[0..terms], lo..hi) |*x, j| x.* = std.math.exp2(o.score(h, j)[0] - m);
                const g = (h / (hq / HK)) * o.cap();
                for (0..BD) |d| {
                    for (t[0..terms], p[0..terms], lo..hi) |*x, w, j| x.* = w * o.v[(g + o.pos(j)) * BD + d];
                    out[row * BD + d] = if (acc) |ac| spec.sumIn(ac, order, t[0..terms]) else host.sum(t[0..terms]);
                }
                out[n_acc + 2 * row] = m;
                out[n_acc + 2 * row + 1] = if (acc) |ac| spec.sumIn(ac, order, p[0..terms]) else host.sum(p[0..terms]);
            };
        }
    }

    pub fn reference(self: *SharedSlots, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.exact(null, .sequential, want);
    }

    pub fn simulate(self: *SharedSlots, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.exact(acc, order, out);
    }

    pub fn check(self: *SharedSlots, at: spec.Gate) !?[]const u8 {
        const out = self.rig.outputBytes();
        const hq = self.shape.rows * HK;
        const ns = splits(KB);
        const total_hq = self.n_slots * hq;
        const n_acc = total_hq * ns * BD;
        var planted: usize = 0;
        const U: f64 = 0x1p-24;
        for (0..self.n_slots) |si| {
            const o = &self.ops[si];
            const L = o.visible();
            for (0..hq) |h| for (0..ns) |s| {
                const row = (si * hq + h) * ns + s;
                const lo = s * CH;
                const hi = @min(lo + CH, L);
                const gm = spec.read(.f32, out, n_acc + 2 * row);
                const gl = spec.read(.f32, out, n_acc + 2 * row + 1);
                if (lo >= hi) {
                    if (gm != EMPTY_M or gl != 0) return std.fmt.bufPrint(&self.msg, "slot {d} head {d} split {d}: empty split wrote ({d}, {d})", .{ si, h, s, gm, gl }) catch &self.msg;
                    for (0..BD) |d| if (spec.read(.f32, out, row * BD + d) != 0) return std.fmt.bufPrint(&self.msg, "slot {d} head {d} split {d} dim {d}: empty acc non-zero", .{ si, h, s, d }) catch &self.msg;
                    continue;
                }
                var sc: [CH]f64 = undefined;
                var dsc: [CH]f64 = undefined;
                var wm: f64 = -std.math.inf(f64);
                var dm: f64 = 0;
                for (lo..hi, 0..) |j, i| {
                    const pair = o.score(h, j);
                    sc[i] = pair[0];
                    dsc[i] = pair[1];
                    wm = if (std.math.isNan(wm) or std.math.isNan(pair[0])) std.math.nan(f64) else @max(wm, pair[0]);
                    dm = @max(dm, pair[1]);
                }
                if (spec.classOf(wm) != .finite) planted += 1;
                var why: [200]u8 = undefined;
                if (host.within(&why, at, &.{gm}, &.{wm}, &.{dm + U * @abs(wm) + 0x1p-149})) |w| {
                    return std.fmt.bufPrint(&self.msg, "slot {d} head {d} split {d} m: {s}", .{ si, h, s, w }) catch &self.msg;
                }
                const m = if (std.math.isFinite(gm)) gm else wm;
                const terms = hi - lo;
                const nb = (terms + 7) / 8;
                const rescales = std.math.pow(f64, 1 + EXP2_ERR, @floatFromInt(nb)) * std.math.pow(f64, 1 + U, @floatFromInt(nb)) - 1;
                var p: [CH]f64 = undefined;
                var dp: [CH]f64 = undefined;
                for (0..terms) |i| {
                    p[i] = std.math.exp2(sc[i] - m);
                    dp[i] = p[i] * (std.math.exp2(dsc[i]) * (1 + rescales) - 1) + 0x1p-126;
                }
                const wl = host.sum(p[0..terms]);
                const al = host.sum(dp[0..terms]) + spec.gamma(@floatFromInt(terms + nb), U) * (wl + host.sum(dp[0..terms])) + 0x1p-149;
                if (host.within(&why, at, &.{gl}, &.{wl}, &.{al})) |w| {
                    return std.fmt.bufPrint(&self.msg, "slot {d} head {d} split {d} l: {s}", .{ si, h, s, w }) catch &self.msg;
                }
                var got: [BD]f64 = undefined;
                var want: [BD]f64 = undefined;
                var allow: [BD]f64 = undefined;
                const g = (h / (hq / HK)) * o.cap();
                for (0..BD) |d| {
                    got[d] = spec.read(.f32, out, row * BD + d);
                    var acc_v: [CH]f64 = undefined;
                    var mag: f64 = 0;
                    var perr: f64 = 0;
                    for (0..terms) |i| {
                        const v = o.v[(g + o.pos(lo + i)) * BD + d];
                        acc_v[i] = p[i] * v;
                        mag += @abs(acc_v[i]);
                        perr += dp[i] * @abs(v);
                    }
                    want[d] = host.sum(acc_v[0..terms]);
                    if (spec.classOf(want[d]) != .finite) planted += 1;
                    allow[d] = perr + spec.gamma(@floatFromInt(terms + nb + 1), U) * (mag + perr) + 0x1p-149;
                }
                if (host.within(&why, at, &got, &want, &allow)) |w| {
                    return std.fmt.bufPrint(&self.msg, "slot {d} head {d} split {d} acc: {s}", .{ si, h, s, w }) catch &self.msg;
                }
            };
        }
        if (at == .nonfinite and planted == 0) return "the planted values leave every output finite: no proof";
        return null;
    }

    fn chained(self: *SharedSlots) ![2][]const u8 {
        const a = self.rig.a;
        const st = self.rig.stream();
        const hq = self.shape.rows * HK;
        try self.run();
        var pa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pa);
        var pm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pm);
        try mlx.check(mlx.mlx_array_set(&pa, self.rig.output(0)));
        try mlx.check(mlx.mlx_array_set(&pm, self.rig.output(1)));
        var mg = metal.Geometry{ .grid = .{ @as(c_int, BD) * @as(c_int, @intCast(self.n_slots * hq)), 1, 1 }, .tg = .{ BD, 1, 1 } };
        mg.out(&.{ @intCast(self.n_slots), @intCast(hq), 1, BD }, .bfloat16);
        mg.dtype("T", .bfloat16);
        mg.int("NS", splits(KB));
        try self.rig.launch(&merge_launch, mg, &.{ pa, pm });
        const ours = try a.dupe(u8, self.rig.outputBytes());
        errdefer a.free(ours);

        var views: [qsa_decode.MAX_SHARED_SLOTS]DenseKVView = undefined;
        var blks: [qsa_decode.MAX_SHARED_SLOTS]mlx.mlx_array = undefined;
        defer for (blks[0..self.n_slots]) |b| {
            _ = mlx.mlx_array_free(b);
        };
        try mlx.check(mlx.mlx_array_eval(self.p_views[0]));
        try mlx.check(mlx.mlx_array_eval(self.p_views[1]));
        for (0..self.n_slots) |si| {
            views[si] = .{
                .k = .{ .ctx = null },
                .v = .{ .ctx = null },
                .owned = false,
                .prefix_k = self.p_views[0],
                .prefix_v = self.p_views[1],
                .tail_k = self.t_views[2 * si],
                .tail_v = self.t_views[2 * si + 1],
                .has_split_prefix = true,
                .prefix_cap = @intCast(self.p_cap),
                .kv_cap = @intCast(self.t_caps[si]),
            };
            blks[si] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&blks[si], self.args[2], &[_]c_int{ @intCast(si), 0, 0 }, 3, &[_]c_int{ @intCast(si + 1), 1, KB }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        }
        const y = (try qsa_decode.attendSharedSlots(a, st, self.args[0], views[0..self.n_slots], blks[0..self.n_slots], RATIO, SCALE)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(y);
        return .{ ours, try self.rig.bytesOf(&.{y}) };
    }
};

pub const Merge = struct {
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

    fn geometryAt(shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.n != BD or shape.k < 1 or shape.k > 512) return null;
        const hq: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ BD * hq, 1, 1 }, .tg = .{ BD, 1, 1 } };
        g.out(&.{ 1, hq, 1, BD }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("NS", shape.k);
        return g;
    }

    pub fn geometry(_: *const Merge, shape: Shape) ?metal.Geometry {
        return geometryAt(shape);
    }

    /// Splits with a max in [-4, 24] and a denominator in [1, 64], their outputs a denominator's worth of values in
    /// [-1, 1); every head's last split empty (m -3e38, l 0). Stress: equal maxes and unit denominators over integer
    /// outputs that telescope. Non-finite: a NaN, +Inf and -Inf output in heads 0..2 and a NaN denominator in head 3.
    pub fn prepare(self: *Merge, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        const ns = shape.k;
        a.free(self.acc);
        a.free(self.ml);
        self.acc = try a.alloc(f64, shape.rows * ns * BD);
        self.ml = try a.alloc(f64, shape.rows * ns * 2);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..shape.rows) |h| for (0..ns) |s| {
            const r = h * ns + s;
            const empty = s + 1 == ns and ns > 1;
            const l: f64 = if (fill == .stress) 1 else host.rt(.float32, 1 + 63 * rng.float(f64));
            self.ml[2 * r] = if (empty) -3.0e38 else if (fill == .stress) 0 else host.rt(.float32, -4 + 28 * rng.float(f64));
            self.ml[2 * r + 1] = if (empty) 0 else l;
            for (self.acc[r * BD ..][0..BD]) |*x| x.* = if (empty) 0 else host.rt(.float32, l * (2 * rng.float(f64) - 1));
        };
        if (fill == .stress) {
            // Down each column's splits: B_i + r_i, then -B_(i+1). No two terms in one strided lane or one half
            // cancel, the column telescopes to the small sum of the r, every B overflows fp16 alone and every
            // partial sum stays under 2^24 (fp32 exact in any order).
            const used = ns - @intFromBool(ns > 1);
            const half = used / 2;
            var bs: [256]f64 = undefined;
            for (0..shape.rows) |h| for (0..BD) |d| {
                for (bs[0..half]) |*b| b.* = @floatFromInt(65536 + rng.uintLessThan(u32, 65536));
                for (0..used) |s| self.acc[(h * ns + s) * BD + d] = if (s < half) bs[s] + @as(f64, @floatFromInt(1 + rng.uintLessThan(u32, 15))) else if (s < 2 * half) -bs[(s - half + 1) % half] else 3;
            };
        }
        if (fill == .nonfinite) {
            self.acc[(0 * ns) * BD + 5] = std.math.nan(f64);
            self.acc[(1 * ns) * BD + 6] = std.math.inf(f64);
            self.acc[(2 * ns) * BD + 7] = -std.math.inf(f64);
            if (shape.rows > 3) self.ml[2 * (3 * ns) + 1] = std.math.nan(f64);
        }
        self.rig.reset();
        const hq: c_int = @intCast(shape.rows);
        const cns: c_int = @intCast(ns);
        self.args = .{ try self.rig.input(.float32, &.{ hq, cns, BD }, self.acc), try self.rig.input(.float32, &.{ hq, cns, 2 }, self.ml) };
        return true;
    }

    pub fn run(self: *Merge) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Merge) usize {
        return self.shape.rows * BD;
    }

    /// Head h's weights 2^(m - M) over the splits with l > 0 (a NaN l is a split like any other), and Z.
    fn weights(self: *const Merge, h: usize, w: []f64) f64 {
        const ns = self.shape.k;
        var M: f64 = -std.math.inf(f64);
        for (0..ns) |s| {
            const l = self.ml[2 * (h * ns + s) + 1];
            if (!(l == 0)) M = @max(M, self.ml[2 * (h * ns + s)]);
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
        for (0..self.shape.rows) |h| {
            const z = self.weights(h, w);
            for (0..BD) |d| {
                var mag: f64 = 0;
                for (t, w, 0..) |*x, wj, s| {
                    x.* = wj * self.acc[(h * ns + s) * BD + d];
                    mag += @abs(x.*);
                }
                const num = if (acc) |ac| spec.sumIn(ac, order, t) else host.sum(t);
                const y = num / z;
                want[h * BD + d] = y;
                // exp2 on each weight, the column's and Z's sums, the division and the bf16 output.
                const rel = 2 * EXP2_ERR + spec.gamma(@floatFromInt(ns / 4 + 4), 0x1p-24);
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

fn depthMerge(shape: Shape) usize {
    return shape.k / 4 + 4;
}

fn noDepth(_: Shape) usize {
    return 0;
}

const nan_split: spec.Known = .{ .gate = .nonfinite, .finding = "a split's running max goes through metal::max, which drops a NaN score: a split whose scores are all NaN reports m = -3e38 where float64 gives NaN (l and acc carry the NaN)" };

pub fn register(set: *kc.Set) !void {
    // Flash Next: 24 q heads over 2 kv heads; the cache just past the 2048-key budget, mid and long.
    try set.add(Parts, .init(set.a), .{
        .name = "qsa_decode parts (one token, 512 picks of 4 keys)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 12, .n = 2052, .k = BD }, .{ .rows = 12, .n = 8079, .k = BD }, .{ .rows = 12, .n = 11000, .k = BD } },
        .known = nan_split,
    }, null);
    try set.add(Parts, .initPlaced(set.a), .{
        .name = "qsa_decode parts placed (one token, 512 picks of 4 keys, dead tail)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 12, .n = 2060, .k = BD }, .{ .rows = 12, .n = 8079, .k = BD }, .{ .rows = 12, .n = 11000, .k = BD } },
        .known = nan_split,
    }, null);
    try set.add(Parts, .initPlacedDraft(set.a), .{
        .name = "qsa_decode parts placed draft-scratch (one token, 512 picks of 4 keys, 3 draft rows)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 12, .n = 2060, .k = BD }, .{ .rows = 12, .n = 8079, .k = BD }, .{ .rows = 12, .n = 11000, .k = BD } },
        .known = nan_split,
    }, null);
    try set.add(Parts, .initTwoSeg(set.a, false), .{
        .name = "qsa_decode parts 2seg (one token, shared prefix + private tail)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 8, .n = 2052, .k = BD }, .{ .rows = 12, .n = 8079, .k = BD } },
        .known = nan_split,
    }, null);
    try set.add(Parts, .initTwoSeg(set.a, true), .{
        .name = "qsa_decode parts 2seg placed (one token, shared prefix + private tail, dead tail)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 8, .n = 2060, .k = BD }, .{ .rows = 12, .n = 8079, .k = BD } },
        .known = nan_split,
    }, null);
    try set.add(SharedSlots, .init(set.a), .{
        .name = "qsa_decode shared-prefix slots (2..11 slots, shared prefix + private tails)",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{ .{ .rows = 8, .n = 2052, .k = 2 }, .{ .rows = 8, .n = 4096, .k = 4 }, .{ .rows = 8, .n = 4096, .k = qsa_decode.MAX_SHARED_SLOTS } },
        .known = nan_split,
    }, null);
    try set.add(Parts, .initPlacedControl(set.a), .{
        .name = "control: qsa_decode placed ignoring dead tail",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{.{ .rows = 12, .n = 8079, .k = BD }},
    }, .shapes);
    try set.add(Parts, .initPlacedDraftControl(set.a), .{
        .name = "control: qsa_decode placed draft-scratch ignoring draft rows",
        .accum = .f32,
        .depth = noDepth,
        .out = .f32,
        .nan = .propagate,
        .served = &.{.{ .rows = 12, .n = 8079, .k = BD }},
    }, .shapes);
    try set.add(Merge, .init(set.a), .{
        .name = "qsa_decode merge (65 splits, one empty)",
        .accum = .f32,
        .depth = depthMerge,
        .out = .bf16,
        .served = &.{.{ .rows = 24, .n = BD, .k = comptime splits(KB) }},
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 1, .min = 1 } },
    }, null);
}

// ── tests ──

test "kernel contract sparse_block: the qsa_decode launches, chained over a strided cache view, are attend's bytes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var p = Parts.init(a);
    defer p.deinit();
    for ([_]usize{ 2052, 8079 }) |kv| {
        try std.testing.expect(try p.prepare(.{ .rows = 12, .n = kv, .k = BD }, .random, kv));
        const got = try p.chained();
        defer a.free(got[0]);
        try std.testing.expectEqualSlices(u8, got[1], got[0]);
    }
}

test "kernel contract sparse_block: the qsa_decode placed launch matches attendPlaced byte-for-byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var p = Parts.init(a);
    defer p.deinit();
    const kv: usize = 8079;
    try std.testing.expect(try p.prepare(.{ .rows = 12, .n = kv, .k = BD }, .random, 9001));
    const live_end: c_int = @intCast(kv - 6);
    const dead_end: c_int = @intCast(kv - 2);
    const ns_p: c_int = qsa_decode.placedSplits(KB, RATIO, 8);
    const gqa: c_int = 12;
    const hq = gqa * HK;
    var g = metal.Geometry{ .grid = .{ ns_p * gqa * 32, HK, 1 }, .tg = .{ gqa * 32, 1, 1 } };
    g.out(&.{ hq, ns_p, BD }, .float32);
    g.out(&.{ hq, ns_p, 2 }, .float32);
    g.dtype("T", .bfloat16);
    g.int("GQA", gqa);
    g.int("KB", KB);
    g.int("RATIO", RATIO);
    g.int("CH", CH);
    g.int("NS", ns_p);
    g.int("PLACED", 1);
    const place_vals = [_]i32{ @intCast(live_end), @intCast(dead_end) };
    const place_arr = mlx.mlx_array_new_data(&place_vals, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(place_arr);
    var args = p.args[0..8].*;
    args[7] = place_arr;
    try p.rig.launch(&parts_launch, g, &args);
    var pa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pa);
    var pm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pm);
    try mlx.check(mlx.mlx_array_set(&pa, p.rig.output(0)));
    try mlx.check(mlx.mlx_array_set(&pm, p.rig.output(1)));
    try p.rig.launch(&merge_launch, Merge.geometryAt(.{ .rows = p.ops.hq, .n = BD, .k = @intCast(ns_p) }).?, &.{ pa, pm });
    const ours = try a.dupe(u8, p.rig.outputBytes());
    defer a.free(ours);
    const le = mlx.mlx_array_new_int(live_end);
    defer _ = mlx.mlx_array_free(le);
    const y = (try qsa_decode.attendPlaced(p.rig.stream(), args[0], args[3], args[4], args[2], RATIO, SCALE, le, dead_end, 8)) orelse return error.Declined;
    defer _ = mlx.mlx_array_free(y);
    const want = try p.rig.bytesOf(&.{y});
    try std.testing.expectEqualSlices(u8, want, ours);
}

test "kernel contract sparse_block: the qsa_decode placed draft-scratch launch matches attendPlacedDraft byte-for-byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var p = Parts.initPlacedDraft(a);
    defer p.deinit();
    const kv: usize = 8079;
    try std.testing.expect(try p.prepare(.{ .rows = 12, .n = kv, .k = BD }, .random, 9002));
    const ns_p = p.splitCount();
    try p.rig.launch(&parts_launch, p.geometry(p.shape).?, p.args[0..p.n_args]);
    var pa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pa);
    var pm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pm);
    try mlx.check(mlx.mlx_array_set(&pa, p.rig.output(0)));
    try mlx.check(mlx.mlx_array_set(&pm, p.rig.output(1)));
    try p.rig.launch(&merge_launch, Merge.geometryAt(.{ .rows = p.ops.hq, .n = BD, .k = ns_p }).?, &.{ pa, pm });
    const ours = try a.dupe(u8, p.rig.outputBytes());
    defer a.free(ours);
    const le = mlx.mlx_array_new_int(@intCast(p.ops.live_end));
    defer _ = mlx.mlx_array_free(le);
    const y = (try qsa_decode.attendPlacedDraft(p.rig.stream(), p.args[0], p.args[3], p.args[4], p.args[5], p.args[6], p.args[2], RATIO, SCALE, le)) orelse return error.Declined;
    defer _ = mlx.mlx_array_free(y);
    const want = try p.rig.bytesOf(&.{y});
    try std.testing.expectEqualSlices(u8, want, ours);
}

test "kernel contract sparse_block: qsa_decode 2seg and shared-prefix slots match wrappers byte-for-byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    {
        var p = Parts.initTwoSeg(a, false);
        defer p.deinit();
        for ([_]usize{ 2052, 8079 }) |kv| {
            try std.testing.expect(try p.prepare(.{ .rows = 8, .n = kv, .k = BD }, .random, kv));
            const got = try p.chained();
            defer a.free(got[0]);
            try std.testing.expectEqualSlices(u8, got[1], got[0]);
        }
    }
    {
        var ss = SharedSlots.init(a);
        defer ss.deinit();
        for ([_]usize{ 2, 4, qsa_decode.MAX_SHARED_SLOTS }) |n| {
            try std.testing.expect(try ss.prepare(.{ .rows = 8, .n = 2052, .k = n }, .random, 0x5107 + n));
            const got = try ss.chained();
            defer a.free(got[0]);
            try std.testing.expectEqualSlices(u8, got[1], got[0]);
        }
    }
}

test "kernel contract sparse_block: qsa_decode placed passes all 4 device gates and its planted control fails" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var tally = kc.gates.Tally{};
    try kc.gates.runAll(a, set.kernels.items, 0xD3C0DE, &tally);
    try std.testing.expectEqual(@as(usize, 0), tally.failed);
    try std.testing.expectEqual(tally.controls, tally.caught);
    try std.testing.expect(tally.controls >= 1);
}
