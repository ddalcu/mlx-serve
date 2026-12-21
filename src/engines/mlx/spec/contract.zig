//! The spec area's kernel contract: DFlash2's grouped dynamic conv (bit-equal to its bf16 op chain), DFlash's per-row
//! top-k, and the MTP rerank's exact top-32 shortlist (partial and final). The selections check themselves
//! (`check`): an exact replay of their stated order. Served on every Apple GPU (M1 and up).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const dflash = @import("dflash/dflash.zig");
const mtp = @import("../../../sdk/spec/mtp/mtp.zig");
const device = @import("../../../mlx/device.zig").device;

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

const dyn_conv_launch: metal.Launch = .{
    .name = "msv_dflash_dyn_conv",
    .inputs = &.{ "x", "dyn", "base", "res" },
    .outputs = &.{"y"},
    .source = kernelSource("kernels/spec/dflash_dyn_conv.metal"),
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

/// Threadgroup bytes: `sv`, `si` [8 * K] at K 32.
const topk_launch: metal.Launch = .{
    .name = "msv_dflash_topk_rows",
    .inputs = &.{"logits"},
    .outputs = &.{ "idx", "val" },
    .source = kernelSource("kernels/spec/dflash_topk.metal"),
    .tg_bytes = 2 * 8 * 32 * 4,
    .m1 = 704,
    .m2 = 704,
};

/// Threadgroup bytes: eight sorted lists of 32 (ordinal, index) pairs.
const top32_partial_launch: metal.Launch = .{
    .name = "msv_mtp_top32_partial",
    .inputs = &.{"logits"},
    .outputs = &.{ "cand_ord", "cand_idx" },
    .source = kernelSource("kernels/spec/mtp_top32_partial.metal"),
    .header = kernelSource("kernels/spec/mtp_top32_ordinal_header.metal"),
    .tg_bytes = 2 * 8 * 32 * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const top32_final_launch: metal.Launch = .{
    .name = "msv_mtp_top32_finalize",
    .inputs = &.{ "cand_ord", "cand_idx" },
    .outputs = &.{"token_ids"},
    .source = kernelSource("kernels/spec/mtp_top32_final.metal"),
    .header = kernelSource("kernels/spec/mtp_top32_ordinal_header.metal"),
    .tg_bytes = 2 * 8 * 32 * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const topk_vals_final_launch: metal.Launch = .{
    .name = "msv_mtp_topk_vals_finalize",
    .inputs = &.{ "cand_ord", "cand_idx" },
    .outputs = &.{ "out_idx", "out_val" },
    .source = kernelSource("kernels/spec/mtp_top32_final.metal"),
    .header = "#define TOP32_EMIT(row, r, mo, mi) do { out_idx[size_t(row) * TOPK + r] = int(mi); out_val[size_t(row) * TOPK + r] = msv_top32_from_ordinal(mo); } while (0)\n" ++
        kernelSource("kernels/spec/mtp_top32_ordinal_header.metal"),
    .tg_bytes = 2 * 8 * 32 * 4,
    .m1 = 1024,
    .m2 = 1024,
};


/// Threadgroup bytes: `sh_unary`, `sh_scores`, `sh_top`, `sh_top_u` [32] + `shared_prev`.
const rerank_select_launch: metal.Launch = .{
    .name = "msv_dflash_rerank_select",
    .inputs = &.{ "x", "hp", "cands", "lm_w", "lm_s", "lm_b", "pred_cb", "succ_cb", "anchor" },
    .outputs = &.{"out_ids"},
    .source = kernelSource("kernels/spec/dflash_rerank_select.metal"),
    .tg_bytes = (32 * 4 + 1) * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const rerank_rule = "exact top-K by trunk unary logit (distinct slots; NaNs lose to finite values; ties break to lowest slot; all-NaN takes lowest unused slots), then greedy argmax over unary + codebook edge (NaNs lose; ties to lowest slot)";

// ── grouped dynamic conv ──

/// A shape's rows are the block rows L, `n` the hidden width, `k` the taps; channel groups of GS share a dynamic
/// coefficient.
const DynConv = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    gs: usize,
    stages: usize,
    stage: usize,
    add_res: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    dyn: []f64 = &.{},
    base: []f64 = &.{},
    res: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, gs: usize) DynConv {
        return initStage(a, gs, 1, 0, false);
    }

    fn initStage(a: std.mem.Allocator, gs: usize, stages: usize, stage: usize, add_res: bool) DynConv {
        return .{ .rig = metal.Rig.init(a), .launch = &dyn_conv_launch, .gs = gs, .stages = stages, .stage = stage, .add_res = add_res, .arena = .init(a) };
    }

    pub fn deinit(self: *DynConv) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DynConv, shape: Shape) ?metal.Geometry {
        if (shape.n % self.gs != 0) return null;
        const l: c_int = @intCast(shape.rows);
        const h: c_int = @intCast(shape.n);
        var g = metal.Geometry{ .grid = .{ l * h, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, l, h }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("L", l);
        g.int("H", h);
        g.int("KS", shape.k);
        g.int("GS", self.gs);
        g.int("STAGES", self.stages);
        g.int("STAGE", self.stage);
        g.int("ADD_RES", @intFromBool(self.add_res));
        return g;
    }

    pub fn prepare(self: *DynConv, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const l = shape.rows;
        const h = shape.n;
        const groups = h / self.gs;
        self.x = try host.uniform(a, rng, l * h, -3, 3, .bfloat16);
        self.dyn = try host.uniform(a, rng, l * self.stages * shape.k * groups, -1, 1, .bfloat16);
        self.base = try host.uniform(a, rng, self.stages * shape.k * h, -1, 1, .bfloat16);
        self.res = try host.uniform(a, rng, l * h, -2, 2, .bfloat16);
        if (fill == .nonfinite) host.plant(self.x, l, h);
        const rig = &self.rig;
        rig.reset();
        const dyn_arr = if (self.stages == 1)
            try rig.input(.bfloat16, &.{ 1, @intCast(l), @intCast(shape.k), @intCast(groups) }, self.dyn)
        else
            try rig.input(.bfloat16, &.{ 1, @intCast(l), @intCast(self.stages * shape.k * groups) }, self.dyn);
        const base_arr = if (self.stages == 1)
            try rig.input(.bfloat16, &.{ @intCast(shape.k), @intCast(h) }, self.base)
        else
            try rig.input(.bfloat16, &.{ @intCast(self.stages), @intCast(shape.k), @intCast(h) }, self.base);
        self.args = .{
            try rig.input(.bfloat16, &.{ 1, @intCast(l), @intCast(h) }, self.x),
            dyn_arr,
            base_arr,
            try rig.input(.bfloat16, &.{ 1, @intCast(l), @intCast(h) }, self.res),
        };
        return true;
    }

    pub fn run(self: *DynConv) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DynConv) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Each tap adds base * x then dyn * x, every product and sum rounded to bf16 (the chain's own roundings).
    pub fn reference(self: *const DynConv, want: []f64, mag: []f64) !void {
        const h = self.shape.n;
        const taps = self.shape.k;
        const groups = h / self.gs;
        for (0..self.shape.rows) |t| for (0..h) |c| {
            var acc: f64 = 0;
            var m: f64 = 0;
            for (0..taps) |tap| {
                const v = if (t >= tap) self.x[(t - tap) * h + c] else 0;
                const b = host.rt(.bfloat16, self.base[(self.stage * taps + tap) * h + c] * v);
                acc = host.rt(.bfloat16, acc + b);
                const d = host.rt(.bfloat16, self.dyn[((t * self.stages + self.stage) * taps + tap) * groups + c / self.gs] * v);
                acc = acc + d;
                if (tap + 1 < taps or self.add_res) acc = host.rt(.bfloat16, acc);
                m += @abs(b) + @abs(d);
            }
            if (self.add_res) {
                const r = self.res[t * h + c];
                acc = acc + r;
                m += @abs(r);
            }
            want[t * h + c] = acc;
            mag[t * h + c] = m;
        };
    }

    pub fn replaced(self: *DynConv) ![]const u8 {
        if (self.stages == 1) {
            const y = try dflash.groupedDynConvOps(self.args[0], self.args[1], self.args[2], @intCast(self.gs), self.rig.stream());
            defer _ = mlx.mlx_array_free(y);
            return self.rig.bytesOf(&.{y});
        }
        const s = self.rig.stream();
        const l: c_int = @intCast(self.shape.rows);
        const h: c_int = @intCast(self.shape.n);
        const ks: c_int = @intCast(self.shape.k);
        const groups: c_int = @divExact(h, @as(c_int, @intCast(self.gs)));
        const st: c_int = @intCast(self.stage);
        var dyn5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dyn5);
        try mlx.check(mlx.mlx_reshape(&dyn5, self.args[1], &.{ 1, l, @intCast(self.stages), ks, groups }, 5, s));
        var dcut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dcut);
        try mlx.check(mlx.mlx_slice(&dcut, dyn5, &.{ 0, 0, st, 0, 0 }, 5, &.{ 1, l, st + 1, ks, groups }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
        var d4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d4);
        try mlx.check(mlx.mlx_reshape(&d4, dcut, &.{ 1, l, ks, groups }, 4, s));
        var bcut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bcut);
        try mlx.check(mlx.mlx_slice(&bcut, self.args[2], &.{ st, 0, 0 }, 3, &.{ st + 1, ks, h }, 3, &.{ 1, 1, 1 }, 3, s));
        var b2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b2);
        try mlx.check(mlx.mlx_reshape(&b2, bcut, &.{ ks, h }, 2, s));
        const conv = try dflash.groupedDynConvOps(self.args[0], d4, b2, @intCast(self.gs), s);
        defer _ = mlx.mlx_array_free(conv);
        if (!self.add_res) return self.rig.bytesOf(&.{conv});
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_add(&y, conv, self.args[3], s));
        return self.rig.bytesOf(&.{y});
    }

    fn wrapper(self: *DynConv) ![]const u8 {
        const y = if (self.stages == 1)
            try dflash.groupedDynConv(self.args[0], self.args[1], self.args[2], @intCast(self.gs), self.rig.stream())
        else
            (try dflash.dynConvStage(self.args[0], self.args[1], self.args[2], if (self.add_res) self.args[3] else null, @intCast(self.stage), @intCast(self.gs), self.rig.stream())) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(y);
        return self.rig.bytesOf(&.{y});
    }
};

// ── DFlash per-row top-k ──

/// A shape's rows are the block rows M, `k` the vocabulary; K is the selector's top-k.
const TopK = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    kk: usize,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    args: [1]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, kk: usize, dt: mlx.mlx_dtype) TopK {
        return .{ .rig = metal.Rig.init(a), .launch = &topk_launch, .kk = kk, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *TopK) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const TopK, shape: Shape) ?metal.Geometry {
        if (shape.k < 256 * self.kk) return null;
        const m: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ 256, m, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, m, @intCast(self.kk) }, .int32);
        g.out(&.{ 1, m, @intCast(self.kk) }, .float32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        g.int("K", self.kk);
        return g;
    }

    pub fn prepare(self: *TopK, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.logits = try host.uniform(a, rng, shape.rows * shape.k, -10, 10, self.dt);
        if (fill == .nonfinite) host.plant(self.logits, shape.rows, shape.k);
        self.rig.reset();
        self.args = .{try self.rig.input(self.dt, &.{ 1, @intCast(shape.rows), @intCast(shape.k) }, self.logits)};
        return true;
    }

    pub fn run(self: *TopK) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const TopK) usize {
        return 2 * self.shape.rows * self.kk;
    }

    pub fn reference(_: *const TopK, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *TopK, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "check failed";
    }

    /// The stated rule: each row's K largest values in descending order (NaN and -Inf never selected), each id
    /// distinct and holding its value; equal values may come in either id order.
    pub fn check(self: *TopK, _: spec.Gate) !?[]const u8 {
        const out = self.rig.outputBytes();
        const v = self.shape.k;
        const kk = self.kk;
        const n = self.shape.rows * kk;
        const a = self.rig.a;
        const sorted = try a.alloc(f64, v);
        defer a.free(sorted);
        for (0..self.shape.rows) |r| {
            const row = self.logits[r * v ..][0..v];
            var len: usize = 0;
            for (row) |x| if (!std.math.isNan(x) and x != -std.math.inf(f64)) {
                sorted[len] = x;
                len += 1;
            };
            std.mem.sort(f64, sorted[0..len], {}, std.sort.desc(f64));
            for (0..kk) |j| {
                const id: usize = @intCast(std.mem.readInt(i32, out[4 * (r * kk + j) ..][0..4], .little));
                const val = spec.read(.f32, out[4 * n ..], r * kk + j);
                if (id >= v) return self.fail("row {d} slot {d}: id {d} past the vocabulary", .{ r, j, id });
                if (val != sorted[j]) return self.fail("row {d} slot {d}: value {d} where the {d}th largest is {d}", .{ r, j, val, j, sorted[j] });
                if (row[id] != val) return self.fail("row {d} slot {d}: id {d} holds {d}, not {d}", .{ r, j, id, row[id], val });
                for (0..j) |i| if (std.mem.readInt(i32, out[4 * (r * kk + i) ..][0..4], .little) == @as(i32, @intCast(id)))
                    return self.fail("row {d}: id {d} selected twice", .{ r, id });
            }
        }
        return null;
    }

    fn wrapper(self: *TopK) ![]const u8 {
        const got = (try dflash.topKRows(self.args[0], self.kk, self.rig.stream())) orelse return error.Declined;
        defer for (got) |o| {
            _ = mlx.mlx_array_free(o);
        };
        return self.rig.bytesOf(&got);
    }
};

// ── MTP top-32 shortlist ──

const TOPK32 = 32;
const TILES = 64;
const CANDS = TILES * TOPK32;

/// The kernels' monotone map: value order, NaN above every number, -0 == +0.
fn ordinal(v: f64) u32 {
    if (std.math.isNan(v)) return 0xFFFFFFFF;
    const f: f32 = @floatCast(v);
    if (f == 0) return 0x80000000;
    const u: u32 = @bitCast(f);
    return if (u & 0x80000000 != 0) ~u else u | 0x80000000;
}

const Pair = struct {
    ord: u32,
    idx: u32,

    fn before(_: void, a: Pair, b: Pair) bool {
        return a.ord > b.ord or (a.ord == b.ord and a.idx > b.idx);
    }
};

/// One vocabulary row (`k` its width; a shape's rows are ignored). `final` tests the second stage on candidate
/// lists the first would write.
const Top32 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    final: bool,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    cands: []Pair = &.{},
    args: [2]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, final: bool, dt: mlx.mlx_dtype) Top32 {
        return .{ .rig = metal.Rig.init(a), .launch = if (final) &top32_final_launch else &top32_partial_launch, .final = final, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *Top32) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Top32, shape: Shape) ?metal.Geometry {
        if (self.final) {
            var g = metal.Geometry{ .grid = .{ 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
            g.out(&.{TOPK32}, .uint32);
            g.int("KV", TOPK32);
            return g;
        }
        if (shape.k < TILES * 256 or (shape.k + TILES * 256 - 1) / (TILES * 256) > 32) return null;
        var g = metal.Geometry{ .grid = .{ TILES * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{CANDS}, .uint32);
        g.out(&.{CANDS}, .uint32);
        g.int("RC", shape.k);
        g.int("KV", TOPK32);
        g.int("SKIP_NAN", 0);
        return g;
    }

    pub fn prepare(self: *Top32, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // Coarse logits: ties are common at bf16, which the (value, index) order breaks.
        self.logits = try host.uniform(a, rng, shape.k, -12, 12, self.dt);
        if (fill == .nonfinite) {
            host.plant(self.logits, 1, shape.k);
            self.logits[shape.k / 5] = std.math.inf(f64);
            self.logits[shape.k / 7] = -std.math.inf(f64);
        }
        self.rig.reset();
        if (!self.final) {
            self.args[0] = try self.rig.input(self.dt, &.{@intCast(shape.k)}, self.logits);
            return true;
        }
        // The first stage's output: each tile's top 32, best first.
        self.cands = try a.alloc(Pair, CANDS);
        const tile = try a.alloc(Pair, (shape.k + TILES * 256 - 1) / TILES + 256);
        for (0..TILES) |t| {
            var n: usize = 0;
            var i = t * 256;
            while (i < shape.k) : (i += TILES * 256) for (i..@min(i + 256, shape.k)) |j| {
                tile[n] = .{ .ord = ordinal(self.logits[j]), .idx = @intCast(j) };
                n += 1;
            };
            std.mem.sort(Pair, tile[0..n], {}, Pair.before);
            @memcpy(self.cands[t * TOPK32 ..][0..TOPK32], tile[0..TOPK32]);
        }
        const ords = try a.alloc(f64, CANDS);
        const idxs = try a.alloc(f64, CANDS);
        for (self.cands, ords, idxs) |c, *o, *x| {
            o.* = @floatFromInt(c.ord);
            x.* = @floatFromInt(c.idx);
        }
        self.args = .{ try self.rig.input(.uint32, &.{CANDS}, ords), try self.rig.input(.uint32, &.{CANDS}, idxs) };
        return true;
    }

    pub fn run(self: *Top32) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..if (self.final) 2 else 1]);
    }

    pub fn count(self: *const Top32) usize {
        return if (self.final) TOPK32 else 2 * CANDS;
    }

    pub fn reference(_: *const Top32, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Top32, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "check failed";
    }

    fn word(self: *Top32, i: usize) u32 {
        return std.mem.readInt(u32, self.rig.outputBytes()[4 * i ..][0..4], .little);
    }

    /// The stated order, exactly: (ordinal, index) descending per tile (stage 1, best first), the 32 best of all
    /// candidates ascending (stage 2).
    pub fn check(self: *Top32, _: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        if (self.final) {
            const all = try a.dupe(Pair, self.cands);
            defer a.free(all);
            std.mem.sort(Pair, all, {}, Pair.before);
            for (0..TOPK32) |r| if (self.word(TOPK32 - 1 - r) != all[r].idx)
                return self.fail("slot {d}: id {d} where the order gives {d}", .{ TOPK32 - 1 - r, self.word(TOPK32 - 1 - r), all[r].idx });
            return null;
        }
        const k = self.shape.k;
        const tile = try a.alloc(Pair, (k + TILES * 256 - 1) / TILES + 256);
        defer a.free(tile);
        for (0..TILES) |t| {
            var n: usize = 0;
            var i = t * 256;
            while (i < k) : (i += TILES * 256) for (i..@min(i + 256, k)) |j| {
                tile[n] = .{ .ord = ordinal(self.logits[j]), .idx = @intCast(j) };
                n += 1;
            };
            std.mem.sort(Pair, tile[0..n], {}, Pair.before);
            for (0..TOPK32) |r| {
                const at = t * TOPK32 + r;
                if (self.word(at) != tile[r].ord or self.word(CANDS + at) != tile[r].idx)
                    return self.fail("tile {d} slot {d}: ({x}, {d}) where the order gives ({x}, {d})", .{ t, r, self.word(at), self.word(CANDS + at), tile[r].ord, tile[r].idx });
            }
        }
        return null;
    }
};

fn depthNone(_: Shape) usize {
    return 0;
}

fn convDepth(shape: Shape) usize {
    return 2 * shape.k;
}

fn selection(comptime name: []const u8, rule: []const u8, served: []const Shape) spec.Spec {
    return .{ .name = name, .accum = .none, .depth = depthNone, .out = .f32, .nan = .{ .stated = rule }, .served = served };
}

const topk_rule = "NaN and -Inf are never selected; +Inf ranks above every number; equal values in either id order";
const top32_rule = "NaN ranks above every number, then +Inf; -0 equals +0; ties go to the higher index";

const block_rows: []const Shape = &.{ .{ .rows = 8, .n = 2560, .k = 2 }, .{ .rows = 9, .n = 2560, .k = 2 } };
const draft_vocab: []const Shape = &.{ .{ .rows = 8, .n = 1, .k = 248320 }, .{ .rows = 1, .n = 1, .k = 248320 } };
const vocab_row: []const Shape = &.{.{ .rows = 1, .n = 1, .k = 248320 }};
const qwen3_row: []const Shape = &.{.{ .rows = 1, .n = 1, .k = 151936 }};


// ── DFlash2 fused exact rerank + greedy path selector ──

/// A shape's `rows` are the draft positions M, `n` the hidden width H, `k` the selector rank.
const RerankSelect = struct {
    const V: usize = 64;
    const K: usize = 16;
    const RK: usize = 32;

    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    bits: usize,
    gs: usize,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    hp: []f64 = &.{},
    cands: []i32 = &.{},
    lm_w: []u32 = &.{},
    lm_s: []f64 = &.{},
    lm_b: []f64 = &.{},
    pred_cb: []f64 = &.{},
    succ_cb: []f64 = &.{},
    anchor: i32 = 0,
    args: [9]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype, bits: usize, gs: usize) RerankSelect {
        return .{ .rig = metal.Rig.init(a), .launch = &rerank_select_launch, .dt = dt, .bits = bits, .gs = gs, .arena = .init(a) };
    }

    pub fn deinit(self: *RerankSelect) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const RerankSelect, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n % self.gs != 0 or (shape.n * self.bits) % 32 != 0) return null;
        const m: c_int = @intCast(shape.rows);
        const tg: c_int = @intCast(K * 32);
        var g = metal.Geometry{ .grid = .{ tg, 1, 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ 1, m }, .int32);
        g.dtype("T", self.dt);
        g.int("M", shape.rows);
        g.int("K", K);
        g.int("RK", RK);
        g.int("H", shape.n);
        g.int("RANK", shape.k);
        g.int("BITS", self.bits);
        g.int("GS", self.gs);
        return g;
    }

    pub fn prepare(self: *RerankSelect, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const m = shape.rows;
        const h = shape.n;
        const rank = shape.k;
        const w_words = (h * self.bits) / 32;
        const n_grp = h / self.gs;

        self.x = try host.uniform(a, rng, m * h, -1.0, 1.0, self.dt);
        self.hp = try host.uniform(a, rng, m * rank, -0.5, 0.5, self.dt);
        self.cands = try a.alloc(i32, m * RK);
        for (0..m) |t| {
            var perm: [V]i32 = undefined;
            for (0..V) |i| perm[i] = @intCast(i);
            rng.shuffle(i32, &perm);
            @memcpy(self.cands[t * RK .. (t + 1) * RK], perm[0..RK]);
        }
        self.lm_w = try a.alloc(u32, V * w_words);
        for (self.lm_w) |*w| w.* = rng.int(u32);
        self.lm_s = try host.uniform(a, rng, V * n_grp, 0.01, 0.1, self.dt);
        self.lm_b = try host.uniform(a, rng, V * n_grp, -0.5, 0.5, self.dt);
        if (fill == .nonfinite) {
            // Plant NaN in half the vocab rows' biases so both mixed-NaN and all-NaN tie-breaks exercise.
            for (0..V / 2) |r| self.lm_b[r * n_grp] = std.math.nan(f64);
        }
        self.pred_cb = try host.uniform(a, rng, V * rank, -0.5, 0.5, self.dt);
        self.succ_cb = try host.uniform(a, rng, V * rank, -0.5, 0.5, self.dt);
        self.anchor = @intCast(rng.intRangeLessThan(usize, 0, V));

        self.rig.reset();
        const anchor_arr = [_]i32{self.anchor};
        self.args = .{
            try self.rig.input(self.dt, &.{ 1, @intCast(m), @intCast(h) }, self.x),
            try self.rig.input(self.dt, &.{ 1, @intCast(m), @intCast(rank) }, self.hp),
            try self.rig.inputRaw(.int32, &.{ 1, @intCast(m), @intCast(RK) }, std.mem.sliceAsBytes(self.cands)),
            try self.rig.inputRaw(.uint32, &.{ @intCast(V), @intCast(w_words) }, std.mem.sliceAsBytes(self.lm_w)),
            try self.rig.input(self.dt, &.{ @intCast(V), @intCast(n_grp) }, self.lm_s),
            try self.rig.input(self.dt, &.{ @intCast(V), @intCast(n_grp) }, self.lm_b),
            try self.rig.input(self.dt, &.{ @intCast(V), @intCast(rank) }, self.pred_cb),
            try self.rig.input(self.dt, &.{ @intCast(V), @intCast(rank) }, self.succ_cb),
            try self.rig.inputRaw(.int32, &.{1}, std.mem.sliceAsBytes(&anchor_arr)),
        };
        return true;
    }

    pub fn run(self: *RerankSelect) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const RerankSelect) usize {
        return self.shape.rows;
    }

    pub fn reference(_: *const RerankSelect, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *RerankSelect, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "check failed";
    }

    pub fn check(self: *RerankSelect, _: spec.Gate) !?[]const u8 {
        const out_ids = std.mem.bytesAsSlice(i32, self.rig.outputBytes());
        const m = self.shape.rows;
        const h = self.shape.n;
        const rank = self.shape.k;
        const w_words = (h * self.bits) / 32;
        const n_grp = h / self.gs;
        const mask: u32 = (@as(u32, 1) << @intCast(self.bits)) - 1;
        var prev: usize = @intCast(self.anchor);

        for (0..m) |t| {
            var unary: [RK]f64 = undefined;
            for (0..RK) |cj| {
                const cand: usize = @intCast(self.cands[t * RK + cj]);
                const lw = self.lm_w[cand * w_words .. (cand + 1) * w_words];
                var u: f64 = 0;
                for (0..n_grp) |g| {
                    const sc = self.lm_s[cand * n_grp + g];
                    const bi = self.lm_b[cand * n_grp + g];
                    var dot: f64 = 0;
                    var xsum: f64 = 0;
                    for (0..self.gs) |i| {
                        const col = g * self.gs + i;
                        const bit = col * self.bits;
                        const wi = bit >> 5;
                        const off: u5 = @intCast(bit & 31);
                        const q: u32 = (if (off + self.bits <= 32) (lw[wi] >> off) else ((lw[wi] >> off) | (lw[wi + 1] << @intCast(32 - @as(u32, off))))) & mask;
                        const xv = self.x[t * h + col];
                        dot += xv * @as(f64, @floatFromInt(q));
                        xsum += xv;
                    }
                    u += sc * dot + bi * xsum;
                }
                unary[cj] = u;
            }
            var used: u32 = 0;
            var top_tok: [K]i32 = undefined;
            var top_u: [K]f64 = undefined;
            for (0..K) |oi| {
                var bi_idx: usize = 0;
                var has_unused = false;
                var has_valid = false;
                var bv: f64 = -std.math.inf(f64);
                for (0..RK) |j| {
                    if (((used >> @intCast(j)) & 1) != 0) continue;
                    if (!has_unused) {
                        bi_idx = j;
                        has_unused = true;
                    }
                    const v = unary[j];
                    if (!std.math.isNan(v) and (!has_valid or v > bv)) {
                        bv = v;
                        bi_idx = j;
                        has_valid = true;
                    }
                }
                used |= @as(u32, 1) << @intCast(bi_idx);
                top_tok[oi] = self.cands[t * RK + bi_idx];
                top_u[oi] = if (has_valid) bv else -std.math.inf(f64);
            }
            var best_tok: i32 = top_tok[0];
            var has_best = false;
            var best_sc: f64 = -std.math.inf(f64);
            var got_sc: f64 = -std.math.inf(f64);
            var got_in_top = false;
            for (0..K) |j| {
                const cand: usize = @intCast(top_tok[j]);
                var edge: f64 = 0;
                for (0..rank) |d| edge += self.pred_cb[prev * rank + d] * self.hp[t * rank + d] * self.succ_cb[cand * rank + d];
                const sc = top_u[j] + edge;
                if (!std.math.isNan(sc) and (!has_best or sc > best_sc)) {
                    best_sc = sc;
                    best_tok = top_tok[j];
                    has_best = true;
                }
                if (top_tok[j] == out_ids[t]) {
                    got_sc = sc;
                    got_in_top = true;
                }
            }
            if (!got_in_top) return self.fail("t={d}: got {d} outside top-K", .{ t, out_ids[t] });
            if (has_best and out_ids[t] != best_tok and !(got_sc > best_sc - 1e-3))
                return self.fail("t={d}: got {d} (sc={d:.4}) want {d} (sc={d:.4})", .{ t, out_ids[t], got_sc, best_tok, best_sc });
            prev = @intCast(out_ids[t]);
        }
        return null;
    }

    fn wrapper(self: *RerankSelect) ![]const u8 {
        const y = try dflash.rerankSelectApply(
            self.args[0], self.args[1], self.args[2], self.args[3], self.args[4], self.args[5],
            self.args[6], self.args[7], self.args[8],
            self.shape.rows, K, RK, @intCast(self.shape.n), @intCast(self.shape.k), @intCast(self.bits), @intCast(self.gs), self.rig.stream(),
        );
        defer _ = mlx.mlx_array_free(y);
        return self.rig.bytesOf(&.{y});
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    try set.add(DynConv, .init(a, 16), .{
        .name = "dflash_dyn_conv bf16 (2 taps, groups of 16)",
        // Every product and sum is rounded to bf16, as the op chain it replaces does.
        .accum = .bf16,
        .depth = convDepth,
        .out = .bf16,
        .replaces = "per tap: multiply -> add, multiply -> add (bf16)",
        .served = block_rows,
    }, null);
    const stage_rows: []const Shape = &.{
        .{ .rows = 8, .n = 3072, .k = 4 },
        .{ .rows = 16, .n = 3072, .k = 4 },
    };
    try set.add(DynConv, .initStage(a, 16, 2, 0, false), .{
        .name = "dflash_dyn_conv bf16 stage-0 prepare (4 taps, groups of 16)",
        .accum = .bf16,
        .depth = convDepth,
        .out = .bf16,
        .replaces = "slice dyn[0] + per tap: multiply -> add (bf16)",
        .served = stage_rows,
    }, null);
    try set.add(DynConv, .initStage(a, 16, 2, 1, true), .{
        .name = "dflash_dyn_conv bf16 stage-1 finish+res (4 taps, groups of 16)",
        .accum = .bf16,
        .depth = convDepth,
        .out = .bf16,
        .replaces = "slice dyn[1] + per tap: multiply -> add + residual add (bf16)",
        .served = stage_rows,
    }, null);
    try set.add(TopK, .init(a, 16, .bfloat16), selection("dflash_topk_rows bf16 (K 16)", topk_rule, draft_vocab), null);
    try set.add(TopK, .init(a, 32, .float32), selection("dflash_topk_rows f32 (K 32)", topk_rule, draft_vocab[1..]), null);
    try set.add(Top32, .init(a, false, .bfloat16), selection("mtp_top32_partial bf16", top32_rule, vocab_row), null);
    try set.add(Top32, .init(a, false, .float32), selection("mtp_top32_partial f32", top32_rule, qwen3_row), null);
    try set.add(Top32, .init(a, true, .bfloat16), selection("mtp_top32_final", top32_rule, vocab_row), null);
    const rerank_shapes: []const Shape = &.{
        .{ .rows = 1, .n = 2048, .k = 256 },
        .{ .rows = 3, .n = 2048, .k = 256 },
        .{ .rows = 7, .n = 2048, .k = 256 },
    };
    try set.add(RerankSelect, .init(a, .bfloat16, 5, 64), selection("dflash_rerank_select bf16 (5-bit g64)", rerank_rule, rerank_shapes), null);
    try set.add(RerankSelect, .init(a, .bfloat16, 6, 64), selection("dflash_rerank_select bf16 (6-bit g64)", rerank_rule, rerank_shapes), null);
    try set.add(RerankSelect, .init(a, .bfloat16, 8, 32), selection("dflash_rerank_select bf16 (8-bit g32)", rerank_rule, rerank_shapes), null);
    try set.add(RerankSelect, .init(a, .bfloat16, 8, 128), selection("dflash_rerank_select bf16 (8-bit g128)", rerank_rule, rerank_shapes), null);
}

// ── tests ──

test "kernel contract spec: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    {
        var t = DynConv.init(a, 16);
        defer t.deinit();
        try std.testing.expect(try t.prepare(block_rows[0], .random, 5));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    for ([_]struct { stage: usize, add_res: bool }{ .{ .stage = 0, .add_res = false }, .{ .stage = 1, .add_res = true } }) |scfg| {
        var t = DynConv.initStage(a, 16, 2, scfg.stage, scfg.add_res);
        defer t.deinit();
        try std.testing.expect(try t.prepare(.{ .rows = 16, .n = 3072, .k = 4 }, .random, 50 + scfg.stage));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    {
        // Narrow vocab (< TOP32_MIN_ROWS): single-TG `dflash_topk_rows` fallback.
        var t = TopK.init(a, 16, .bfloat16);
        defer t.deinit();
        try std.testing.expect(try t.prepare(.{ .rows = 8, .n = 1, .k = 8192 }, .random, 6));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    {
        // Wide vocab (TOP32_MIN_ROWS..TOP32_MAX_ROWS): the launch `dflash.topKRows` takes on this GPU, byte for byte.
        var t = TopK.init(a, 16, .bfloat16);
        defer t.deinit();
        try std.testing.expect(try t.prepare(draft_vocab[0], .nonfinite, 7));
        const rows: c_int = @intCast(t.shape.rows);
        var p_rig = metal.Rig.init(a);
        defer p_rig.deinit();
        if (dflash.splitTopKWins(rows, device().gpu_cores)) {
            const v: c_int = @intCast(t.shape.k);
            const kk: c_int = @intCast(t.kk);
            var pg = metal.Geometry{ .grid = .{ TILES * 256, rows, 1 }, .tg = .{ 256, 1, 1 } };
            pg.out(&.{ rows, TILES * kk }, .uint32);
            pg.out(&.{ rows, TILES * kk }, .uint32);
            pg.int("RC", v);
            pg.int("KV", kk);
            pg.int("SKIP_NAN", 1);
            try p_rig.launch(&top32_partial_launch, pg, &t.args);
            var fg = metal.Geometry{ .grid = .{ 256, rows, 1 }, .tg = .{ 256, 1, 1 } };
            fg.out(&.{ 1, rows, kk }, .int32);
            fg.out(&.{ 1, rows, kk }, .float32);
            fg.int("KV", kk);
            try t.rig.launch(&topk_vals_final_launch, fg, &.{ p_rig.output(0), p_rig.output(1) });
        } else {
            // A GPU too small for these rows keeps one threadgroup a row, so that is the launch the wrapper ships.
            try t.run();
        }
        if (try t.check(undefined)) |msg| return std.testing.expectEqualStrings("", msg);
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    // The two shortlist stages chained equal `draftTop32`.
    var p = Top32.init(a, false, .bfloat16);
    defer p.deinit();
    try std.testing.expect(try p.prepare(vocab_row[0], .random, 8));
    try p.run();
    var f = Top32.init(a, true, .bfloat16);
    defer f.deinit();
    try std.testing.expect(try f.prepare(vocab_row[0], .random, 8));
    try f.rig.launch(f.launch, f.geometry(f.shape).?, &.{ p.rig.output(0), p.rig.output(1) });
    const ours = try a.dupe(u8, f.rig.outputBytes());
    defer a.free(ours);
    const ids = try mtp.draftTop32(p.rig.stream(), p.args[0], 248320);
    defer _ = mlx.mlx_array_free(ids);
    try std.testing.expectEqualSlices(u8, try f.rig.bytesOf(&.{ids}), ours);
    for ([_][2]usize{ .{ 5, 64 }, .{ 6, 64 }, .{ 8, 32 }, .{ 8, 128 } }) |cfg_bg| {
        var r = RerankSelect.init(a, .bfloat16, cfg_bg[0], cfg_bg[1]);
        defer r.deinit();
        try std.testing.expect(try r.prepare(.{ .rows = 7, .n = 2048, .k = 256 }, .nonfinite, 9 + cfg_bg[0]));
        try r.run();
        if (try r.check(undefined)) |msg| return std.testing.expectEqualStrings("", msg);
        const r_ours = try a.dupe(u8, r.rig.outputBytes());
        defer a.free(r_ours);
        try std.testing.expectEqualSlices(u8, try r.wrapper(), r_ours);
    }
}
