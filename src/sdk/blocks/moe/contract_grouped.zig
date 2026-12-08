//! Kernel contract registrations and drift guards for expert-grouped affine MoE decode
//! (`grouped_route`, `grouped_gateup`, `grouped_down`).

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const host = @import("../../testing/kernel_contract/host.zig");
const fa = @import("../mlp/fused_activations.zig");
const gq = @import("grouped_qmv.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const DT: mlx.mlx_dtype = .bfloat16;
const TOPK: usize = 8;
const MAX_TILE: usize = 4;
const UT: f64 = 0x1p-8;
const FLOOR: f64 = 0x1p-133;

const route_launch = metal.Launch{
    .name = "grouped_route",
    .inputs = &.{"inds"},
    .outputs = &.{ "inverse", "sorted_rows", "tiles", "tile_count" },
    .source = gq.GROUPED_ROUTE_SOURCE,
    .tg_bytes = 5 * 512 * 4 + 4,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

const gateup_in = [_][*:0]const u8{
    "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "tiles", "tile_count", "sorted_rows", "sigtab",
};
const down_in = [_][*:0]const u8{ "x", "w_q", "scales", "biases", "tiles", "tile_count" };

const proj_launches = [2]metal.Launch{
    .{ .name = "grouped_gateup", .inputs = &gateup_in, .outputs = &.{"y"}, .source = gq.GROUPED_GATEUP_SOURCE, .header = gq.GROUPED_DOT16_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 },
    .{ .name = "grouped_down", .inputs = &down_in, .outputs = &.{"y"}, .source = gq.GROUPED_DOWN_SOURCE, .header = gq.GROUPED_DOT16_SOURCE, .tg_bytes = 0, .m1 = 1024, .m2 = 1024, .offline = false, .min_gen = 17 },
};

fn buildRouteTables(a: std.mem.Allocator, inds: []const u32, e_count: usize) !struct { inverse: []u32, sorted_rows: []u32, tiles: []u32, tile_count: u32 } {
    const m = inds.len;
    const hist = try a.alloc(u32, e_count);
    defer a.free(hist);
    const cursor = try a.alloc(u32, e_count);
    defer a.free(cursor);
    @memset(hist, 0);
    for (inds) |e| if (e < e_count) {
        hist[e] += 1;
    };

    const inverse = try a.alloc(u32, m);
    errdefer a.free(inverse);
    const sorted_rows = try a.alloc(u32, m);
    errdefer a.free(sorted_rows);
    const tiles = try a.alloc(u32, m * 3);
    errdefer a.free(tiles);
    @memset(sorted_rows, 0);
    @memset(tiles, 0);

    const max_tile: u32 = MAX_TILE;
    var off: u32 = 0;
    var tb: u32 = 0;
    for (0..e_count) |e| {
        const c = hist[e];
        cursor[e] = off;
        var t: u32 = 0;
        while (t * max_tile < c) : (t += 1) {
            const rem = c - t * max_tile;
            const cnt = @min(rem, max_tile);
            const ti = (tb + t) * 3;
            tiles[ti] = @intCast(e);
            tiles[ti + 1] = off + t * max_tile;
            tiles[ti + 2] = cnt;
        }
        off += c;
        tb += (c + max_tile - 1) / max_tile;
    }

    for (inds, 0..) |e, i| {
        if (e < e_count) {
            const pos = cursor[e];
            cursor[e] = pos + 1;
            inverse[i] = pos;
            sorted_rows[pos] = @intCast(i / TOPK);
        } else {
            inverse[i] = off;
        }
    }
    return .{ .inverse = inverse, .sorted_rows = sorted_rows, .tiles = tiles, .tile_count = tb };
}

// ── grouped_route ──

const Route = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &route_launch,
    e_count: usize,
    e_max: usize,
    shape: Shape = undefined,
    ids: []u32 = &.{},
    arg: [1]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, e_count: usize, e_max: usize) Route {
        return .{ .rig = metal.Rig.init(a), .e_count = e_count, .e_max = e_max };
    }

    pub fn deinit(self: *Route) void {
        self.rig.deinit();
        self.rig.a.free(self.ids);
    }

    pub fn geometry(self: *const Route, shape: Shape) ?metal.Geometry {
        if (shape.rows < 2 or shape.rows > gq.MAX_SLOTS or shape.n != 1 or shape.k != TOPK) return null;
        const m: c_int = @intCast(shape.rows * TOPK);
        var g = metal.Geometry{ .grid = .{ 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{m}, .uint32);
        g.out(&.{m}, .uint32);
        g.out(&.{m * 3}, .uint32);
        g.out(&.{1}, .uint32);
        g.int("TOPK", TOPK);
        g.int("E", self.e_count);
        g.int("E_MAX", self.e_max);
        g.int("MAX_TILE", MAX_TILE);
        return g;
    }

    pub fn prepare(self: *Route, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        a.free(self.ids);
        const m = shape.rows * TOPK;
        self.ids = try a.alloc(u32, m);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.ids) |*v| v.* = rng.uintLessThan(u32, @intCast(self.e_count));
        if (fill == .nonfinite) {
            self.ids[0] = 0;
            self.ids[1] = @intCast(self.e_count - 1);
            self.ids[2] = @intCast(self.e_count);
            self.ids[3] = @intCast(self.e_max);
            self.ids[4] = 0xffffffff;
        }
        const fvals = try a.alloc(f64, m);
        defer a.free(fvals);
        for (self.ids, fvals) |v, *o| o.* = @floatFromInt(v);
        self.rig.reset();
        self.arg[0] = try self.rig.input(.uint32, &.{@intCast(m)}, fvals);
        return true;
    }

    pub fn run(self: *Route) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.arg);
    }

    pub fn count(self: *const Route) usize {
        return 5 * self.shape.rows * TOPK + 1;
    }

    pub fn reference(_: *const Route, _: []f64, _: []f64) !void {
        return error.IntegerKernelHasNoFloat64Outputs;
    }

    pub fn check(self: *Route, _: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const t = try buildRouteTables(a, self.ids, self.e_count);
        defer {
            a.free(t.inverse);
            a.free(t.sorted_rows);
            a.free(t.tiles);
        }
        const m = self.ids.len;
        const out = self.rig.outputBytes();
        const sections = [_][]const u32{ t.inverse, t.sorted_rows, t.tiles, &.{t.tile_count} };
        var elem: usize = 0;
        for (sections) |sec| {
            for (sec) |w| {
                const got = std.mem.readInt(u32, out[4 * elem ..][0..4], .little);
                if (got != w) return std.fmt.bufPrint(&self.msg, "output {d} (m={d}) is {d}, want {d}", .{ elem, m, got, w }) catch &self.msg;
                elem += 1;
            }
        }
        return null;
    }
};

// ── grouped_gateup & grouped_down ──

const ProjPart = enum { gateup, down };

const GroupedProj = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    part: ProjPart,
    bits: u32,
    gs: usize,
    ne: usize = 8,
    shape: Shape = undefined,
    banks: [2]host.Affine,
    x: []f64 = &.{},
    inds: []u32 = &.{},
    sorted_rows: []u32 = &.{},
    tiles: []u32 = &.{},
    tile_count: u32 = 0,
    table: []f64 = &.{},
    dv: []f64 = &.{},
    dm: []f64 = &.{},
    gu: [11]mlx.mlx_array = undefined,
    dn: [6]mlx.mlx_array = undefined,
    msg: [200]u8 = undefined,

    fn init(a: std.mem.Allocator, part: ProjPart, bits: u32, gs: usize) GroupedProj {
        return .{
            .rig = metal.Rig.init(a),
            .launch = &proj_launches[@intFromBool(part == .down)],
            .part = part,
            .bits = bits,
            .gs = gs,
            .banks = @splat(.{ .bits = bits, .gs = gs, .n = 0, .k = 0 }),
        };
    }

    pub fn deinit(self: *GroupedProj) void {
        const a = self.rig.a;
        self.rig.deinit();
        for (&self.banks) |*b| b.deinit(a);
        self.freeVecs();
        a.free(self.table);
    }

    fn freeVecs(self: *GroupedProj) void {
        const a = self.rig.a;
        for ([_]*[]f64{ &self.x, &self.dv, &self.dm }) |p| {
            a.free(p.*);
            p.* = &.{};
        }
        for ([_]*[]u32{ &self.inds, &self.sorted_rows, &self.tiles }) |p| {
            a.free(p.*);
            p.* = &.{};
        }
    }

    fn sgsPerTg(self: *const GroupedProj) c_int {
        return if (self.part == .gateup) gq.gateup_sgs_per_tg else gq.down_sgs_per_tg;
    }

    fn rowsPerSg(self: *const GroupedProj) c_int {
        return if (self.part == .gateup) gq.gateup_rows_per_sg else gq.down_rows_per_sg;
    }

    pub fn geometry(self: *const GroupedProj, shape: Shape) ?metal.Geometry {
        if (shape.rows < 2 or shape.rows > gq.MAX_SLOTS or shape.n < 2 or shape.n % 2 != 0 or shape.k < 512 or shape.k % 512 != 0 or shape.k % self.gs != 0) return null;
        const m: c_int = @intCast(shape.rows * TOPK);
        const n: c_int = @intCast(shape.n);
        const k: c_int = @intCast(shape.k);
        const rps = self.rowsPerSg();
        const spt = self.sgsPerTg();
        const rpt = rps * spt;
        const grid_y = @divTrunc(n + rpt - 1, rpt) * spt;
        var g = metal.Geometry{ .grid = .{ 32, grid_y, m }, .tg = .{ 32, spt, 1 } };
        g.out(&.{ m, n }, DT);
        g.dtype("T", DT);
        g.int("K", k);
        g.int("N", n);
        g.int("BITS", self.bits);
        g.int("GS", self.gs);
        g.int("ROWS_PER_SG", rps);
        g.int("SGS_PER_TG", spt);
        return g;
    }

    fn toF64(a: std.mem.Allocator, src: []const u32) ![]f64 {
        const out = try a.alloc(f64, src.len);
        for (src, out) |v, *o| o.* = @floatFromInt(v);
        return out;
    }

    fn bank3(rig: *metal.Rig, b: *const host.Affine, ne: usize, n: usize, k: usize) ![3]mlx.mlx_array {
        const ce: c_int = @intCast(ne);
        const cn: c_int = @intCast(n);
        return .{
            try rig.input(.uint32, &.{ ce, cn, @intCast(k * b.bits / 32) }, b.words),
            try rig.input(DT, &.{ ce, cn, @intCast(k / b.gs) }, b.scales),
            try rig.input(DT, &.{ ce, cn, @intCast(k / b.gs) }, b.biases),
        };
    }

    pub fn prepare(self: *GroupedProj, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        self.freeVecs();
        if (self.part == .gateup and self.table.len == 0) {
            self.table = try host.read(a, try fa.swigluSigTable(self.rig.stream(), DT, std.heap.c_allocator), self.rig.stream());
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        const nb: usize = if (self.part == .gateup) 2 else 1;
        for (self.banks[0..nb]) |*b| {
            try b.fill(a, rng, self.ne * shape.n, shape.k, DT, stress);
            if (stress) {
                for (0..b.n) |r| {
                    for (32..40) |j| b.codes[r * b.k + j] &= 1;
                    for (0..b.k / 2) |j| b.codes[r * b.k + b.k - 1 - j] = b.codes[r * b.k + j];
                }
                a.free(b.words);
                b.words = try host.packAffine(a, b.codes, b.n, b.k, self.bits);
            }
        }

        const x_rows = if (self.part == .gateup) shape.rows else shape.rows * TOPK;
        self.x = try a.alloc(f64, x_rows * shape.k);
        if (stress) {
            host.mirroredWide(rng, self.x, shape.k);
            const h = shape.k / 2;
            for (0..x_rows) |r| std.mem.reverse(f64, self.x[r * shape.k + h ..][0 .. shape.k - h]);
        } else {
            const lo: f64 = if (fill == .nonfinite) 0.25 else -2.0;
            host.uniformInto(rng, self.x, lo, 2.0, DT);
        }

        // Guarantee tile counts C=1, 2, 3, 4 on experts 0..3; draw remaining slots from 4..ne.
        const m = shape.rows * TOPK;
        self.inds = try a.alloc(u32, m);
        const prefix = [_]u32{ 0, 0, 0, 0, 1, 1, 1, 2, 2, 3 };
        @memcpy(self.inds[0..prefix.len], &prefix);
        for (self.inds[prefix.len..]) |*v| v.* = 4 + rng.uintLessThan(u32, @intCast(self.ne - 4));
        rng.shuffle(u32, self.inds);

        const rt_res = try buildRouteTables(a, self.inds, self.ne);
        a.free(rt_res.inverse);
        self.sorted_rows = rt_res.sorted_rows;
        self.tiles = rt_res.tiles;
        self.tile_count = rt_res.tile_count;

        if (fill == .nonfinite) {
            const n = shape.n;
            const grps = shape.k / self.gs;
            // Positive finite scales/biases and nonzero codes at planted cols avoid 0*Inf class divergence.
            for (self.banks[0..nb]) |*b| {
                @memset(b.scales, 0.25);
                @memset(b.biases, 0.25);
                for (0..b.n) |r| {
                    for ([_]usize{ 0, shape.k / 3, shape.k / 2, shape.k - 1 }) |col| {
                        b.codes[r * b.k + col] |= 1;
                    }
                }
                a.free(b.words);
                b.words = try host.packAffine(a, b.codes, b.n, b.k, self.bits);
            }
            host.plant(self.x, x_rows, shape.k);
            self.banks[0].scales[0] = std.math.nan(f64);
            if (self.part == .gateup) {
                self.banks[1].biases[(1 * n + (1 % n)) * grps] = std.math.inf(f64);
                self.banks[1].biases[(2 * n + (2 % n)) * grps] = -std.math.inf(f64);
            } else {
                self.banks[0].biases[(1 * n + (1 % n)) * grps] = std.math.inf(f64);
                self.banks[0].biases[(2 * n + (2 % n)) * grps] = -std.math.inf(f64);
            }
        }

        const rig = &self.rig;
        rig.reset();
        const sr_f = try toF64(a, self.sorted_rows);
        defer a.free(sr_f);
        const tl_f = try toF64(a, self.tiles);
        defer a.free(tl_f);
        const tc_f = [_]f64{@floatFromInt(self.tile_count)};

        const x_arr = try rig.input(DT, &.{ @intCast(x_rows), @intCast(shape.k) }, self.x);
        const b0 = try bank3(rig, &self.banks[0], self.ne, shape.n, shape.k);
        const tl_arr = try rig.input(.uint32, &.{@intCast(m * 3)}, tl_f);
        const tc_arr = try rig.input(.uint32, &.{1}, &tc_f);
        if (self.part == .gateup) {
            const b1 = try bank3(rig, &self.banks[1], self.ne, shape.n, shape.k);
            const sr_arr = try rig.input(.uint32, &.{@intCast(m)}, sr_f);
            const sig_arr = try rig.input(DT, &.{65536}, self.table);
            self.gu = .{ x_arr, b0[0], b0[1], b0[2], b1[0], b1[1], b1[2], tl_arr, tc_arr, sr_arr, sig_arr };
        } else {
            self.dn = .{ x_arr, b0[0], b0[1], b0[2], tl_arr, tc_arr };
        }
        return true;
    }

    pub fn run(self: *GroupedProj) !void {
        const g = self.geometry(self.shape).?;
        if (self.part == .gateup) try self.rig.launch(self.launch, g, &self.gu) else try self.rig.launch(self.launch, g, &self.dn);
    }

    pub fn count(self: *const GroupedProj) usize {
        return self.shape.rows * TOPK * self.shape.n;
    }

    fn rowDot(b: *const host.Affine, r: usize, xr: []const f64) [2]f64 {
        const gs = b.gs;
        var v: f64 = 0;
        var m: f64 = 0;
        for (0..b.k / gs) |gi| {
            var qx: f64 = 0;
            var qm: f64 = 0;
            var xs: f64 = 0;
            var xm: f64 = 0;
            for (gi * gs..(gi + 1) * gs) |i| {
                const q: f64 = @floatFromInt(b.codes[r * b.k + i]);
                qx += q * xr[i];
                qm += @abs(q * xr[i]);
                xs += xr[i];
                xm += @abs(xr[i]);
            }
            const s = b.scales[r * (b.k / gs) + gi];
            const bb = b.biases[r * (b.k / gs) + gi];
            v += s * qx + bb * xs;
            m += @abs(s) * qm + @abs(bb) * xm;
        }
        return .{ v, m };
    }

    fn dots(self: *GroupedProj) !void {
        if (self.dv.len > 0) return;
        const a = self.rig.a;
        const m = self.shape.rows * TOPK;
        const n = self.shape.n;
        const k = self.shape.k;
        const nb: usize = if (self.part == .gateup) 2 else 1;
        self.dv = try a.alloc(f64, nb * m * n);
        self.dm = try a.alloc(f64, nb * m * n);

        var t: u32 = 0;
        while (t < self.tile_count) : (t += 1) {
            const eid = self.tiles[t * 3];
            const start = self.tiles[t * 3 + 1];
            const cnt = self.tiles[t * 3 + 2];
            for (0..cnt) |c_off| {
                const pos = start + @as(u32, @intCast(c_off));
                const x_row = if (self.part == .gateup) self.sorted_rows[pos] else pos;
                const xr = self.x[x_row * k ..][0..k];
                for (0..nb) |bi| for (0..n) |j| {
                    const r = eid * n + j;
                    const d = rowDot(&self.banks[bi], r, xr);
                    const at = (bi * m + pos) * n + j;
                    self.dv[at] = d[0];
                    self.dm[at] = d[1];
                };
            }
        }
    }

    fn epilogue(self: *const GroupedProj, dv: []const f64, dm: []const f64, exact: bool, want: []f64, allow: []f64) void {
        const m = self.shape.rows * TOPK;
        const n = self.shape.n;
        const dep = projDepth(self.shape);
        const g32 = spec.gamma(@floatFromInt(dep), 0x1p-24);
        if (self.part == .gateup) {
            const mn = m * n;
            for (want, allow, 0..) |*y, *l, at| {
                if (!exact) {
                    const gt = host.rt(DT, dv[at]);
                    y.* = host.rt(DT, gt * self.table[spec.toBf16(@floatCast(gt))]) * host.rt(DT, dv[mn + at]);
                    l.* = 0;
                    continue;
                }
                const g = dv[at];
                const u = dv[mn + at];
                const sg = g / (1 + @exp(-g));
                y.* = sg * u;
                const eg = g32 * dm[at];
                const eu = g32 * dm[mn + at];
                const dg = eg + UT * (@abs(g) + eg);
                const du = eu + UT * (@abs(u) + eu);
                const ds = 1.1 * dg + 2 * UT * (@abs(sg) + 1.1 * dg);
                const work = @abs(u) * ds + (@abs(sg) + ds) * du;
                l.* = work + UT * (@abs(y.*) + work) + FLOOR;
            }
            return;
        }
        for (want, allow, dv[0 .. m * n], dm[0 .. m * n]) |*y, *l, v, mag| {
            if (!exact) {
                y.* = host.rt(DT, v);
                l.* = 0;
                continue;
            }
            y.* = v;
            const e = g32 * mag;
            l.* = e + UT * (@abs(v) + e) + FLOOR;
        }
    }

    pub fn reference(self: *GroupedProj, want: []f64, mag: []f64) !void {
        try self.dots();
        self.epilogue(self.dv, self.dm, false, want, mag);
    }

    pub fn simulate(self: *GroupedProj, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.dots();
        const a = self.rig.a;
        const scratch = try a.alloc(f64, out.len);
        defer a.free(scratch);
        if (acc == .f32) {
            for (self.dm) |m_val| if (m_val >= 0x1p24) return error.StressPastExact;
            return self.epilogue(self.dv, self.dm, false, out, scratch);
        }
        const dv = try a.dupe(f64, self.dv);
        defer a.free(dv);
        const m = self.shape.rows * TOPK;
        const n = self.shape.n;
        const k = self.shape.k;
        const nb: usize = if (self.part == .gateup) 2 else 1;
        const term = try a.alloc(f64, k);
        defer a.free(term);

        var t: u32 = 0;
        while (t < self.tile_count) : (t += 1) {
            const eid = self.tiles[t * 3];
            const start = self.tiles[t * 3 + 1];
            const cnt = self.tiles[t * 3 + 2];
            for (0..cnt) |c_off| {
                const pos = start + @as(u32, @intCast(c_off));
                const x_row = if (self.part == .gateup) self.sorted_rows[pos] else pos;
                const xr = self.x[x_row * k ..][0..k];
                for (0..nb) |bi| for (0..@min(16, n)) |j| {
                    const r = eid * n + j;
                    const b = &self.banks[bi];
                    for (term, xr, 0..) |*o, xv, i| {
                        const q: f64 = @floatFromInt(b.codes[r * k + i]);
                        o.* = xv * (q * b.scales[(r * k + i) / b.gs] + b.biases[(r * k + i) / b.gs]);
                    }
                    dv[(bi * m + pos) * n + j] = spec.sumIn(acc, order, term);
                };
            }
        }
        self.epilogue(dv, self.dm, false, out, scratch);
    }

    pub fn check(self: *GroupedProj, at: spec.Gate) !?[]const u8 {
        try self.dots();
        const a = self.rig.a;
        const n = self.count();
        const buf = try a.alloc(f64, 3 * n);
        defer a.free(buf);
        self.epilogue(self.dv, self.dm, at == .shapes, buf[0..n], buf[n .. 2 * n]);
        const out = self.rig.outputBytes();
        for (buf[2 * n ..], 0..) |*g, i| g.* = spec.read(.bf16, out, i);
        return host.within(&self.msg, at, buf[2 * n ..], buf[0..n], buf[n .. 2 * n]);
    }
};

fn projDepth(shape: Shape) usize {
    return shape.k + (shape.k / 32) * 4 + 8;
}

fn noneDepth(_: Shape) usize {
    return 0;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const route_rule = "integer ids in, integer positions and (eid, start, count) tiles out; out-of-range ids >= E leave sorted_rows/tiles zero-padded and inverse=off";
    const route_served: []const Shape = &.{ .{ .rows = 8, .n = 1, .k = 8 }, .{ .rows = 64, .n = 1, .k = 8 } };
    const route_tiles = [3]spec.Tile{ .{ .size = 32, .step = 1, .min = 2 }, .{}, .{} };
    try set.add(Route, Route.init(a, 256, 256), .{ .name = "grouped_route (256 experts, top-8)", .accum = .none, .depth = noneDepth, .out = .u32, .nan = .{ .stated = route_rule }, .tiles = route_tiles, .served = route_served, .nax = true }, null);
    try set.add(Route, Route.init(a, 384, 512), .{ .name = "grouped_route (384/512 experts, top-8)", .accum = .none, .depth = noneDepth, .out = .u32, .nan = .{ .stated = route_rule }, .tiles = route_tiles, .served = route_served, .nax = true }, null);

    const gu_served: []const Shape = &.{ .{ .rows = 8, .n = 128, .k = 2048 }, .{ .rows = 64, .n = 32, .k = 512 } };
    const dn_served: []const Shape = &.{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 64, .n = 32, .k = 512 } };
    inline for (.{ .{ 4, 64 }, .{ 8, 64 }, .{ 3, 64 }, .{ 5, 32 }, .{ 6, 64 }, .{ 2, 128 } }) |bg| {
        try set.add(GroupedProj, GroupedProj.init(a, .gateup, bg[0], bg[1]), .{
            .name = std.fmt.comptimePrint("grouped_gateup bf16 ({d}-bit g{d}, C=1..4)", .{ bg[0], bg[1] }),
            .accum = .f32,
            .depth = projDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 9, .step = 1, .min = 2 }, .{ .size = 8, .step = 2, .min = 2 }, .{ .size = 512, .step = 512, .min = 512 } },
            .served = gu_served,
            .nax = true,
        }, null);
        try set.add(GroupedProj, GroupedProj.init(a, .down, bg[0], bg[1]), .{
            .name = std.fmt.comptimePrint("grouped_down bf16 ({d}-bit g{d}, C=1..4)", .{ bg[0], bg[1] }),
            .accum = .f32,
            .depth = projDepth,
            .out = .bf16,
            .tiles = .{ .{ .size = 9, .step = 1, .min = 2 }, .{ .size = 16, .step = 2, .min = 2 }, .{ .size = 512, .step = 512, .min = 512 } },
            .served = dn_served,
            .nax = true,
        }, null);
    }
}

// ── tests ──

fn checkChainedDrift(a: std.mem.Allocator, b: usize, h: usize, i_dim: usize, bits: u32, gs: usize, seed: u64) !void {
    var gu = GroupedProj.init(a, .gateup, bits, gs);
    defer gu.deinit();
    try std.testing.expect(try gu.prepare(.{ .rows = b, .n = i_dim, .k = h }, .random, seed));

    var rk = Route.init(a, gu.ne, 256);
    defer rk.deinit();
    rk.shape = .{ .rows = b, .n = 1, .k = TOPK };
    rk.ids = try a.dupe(u32, gu.inds);
    const rk_fvals = try a.alloc(f64, rk.ids.len);
    defer a.free(rk_fvals);
    for (rk.ids, rk_fvals) |v, *o| o.* = @floatFromInt(v);
    rk.arg[0] = try rk.rig.input(.uint32, &.{@intCast(rk.ids.len)}, rk_fvals);
    try rk.run();
    var inv_arr = mlx.mlx_array_new();
    var sr_arr = mlx.mlx_array_new();
    var tiles_arr = mlx.mlx_array_new();
    var tc_arr = mlx.mlx_array_new();
    defer for ([_]mlx.mlx_array{ inv_arr, sr_arr, tiles_arr, tc_arr }) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    try mlx.check(mlx.mlx_array_set(&inv_arr, rk.rig.output(0)));
    try mlx.check(mlx.mlx_array_set(&sr_arr, rk.rig.output(1)));
    try mlx.check(mlx.mlx_array_set(&tiles_arr, rk.rig.output(2)));
    try mlx.check(mlx.mlx_array_set(&tc_arr, rk.rig.output(3)));

    gu.gu[7] = tiles_arr;
    gu.gu[8] = tc_arr;
    gu.gu[9] = sr_arr;
    try gu.rig.launch(gu.launch, gu.geometry(.{ .rows = b, .n = i_dim, .k = h }).?, &gu.gu);
    var act_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_arr);
    try mlx.check(mlx.mlx_array_set(&act_arr, gu.rig.output(0)));

    var dn = GroupedProj.init(a, .down, bits, gs);
    defer dn.deinit();
    try std.testing.expect(try dn.prepare(.{ .rows = b, .n = h, .k = i_dim }, .random, seed + 6));
    dn.dn[0] = act_arr;
    dn.dn[4] = tiles_arr;
    dn.dn[5] = tc_arr;
    try dn.rig.launch(dn.launch, dn.geometry(.{ .rows = b, .n = h, .k = i_dim }).?, &dn.dn);
    var dn_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_arr);
    try mlx.check(mlx.mlx_array_set(&dn_arr, dn.rig.output(0)));

    const scores_host = try a.alloc(f64, b * TOPK);
    defer a.free(scores_host);
    for (scores_host, 0..) |*s, idx| s.* = 0.05 + 0.25 * @as(f64, @floatFromInt((idx * 13 + 5) % 97)) / 97.0;
    const scores_2d = try rk.rig.input(DT, &.{ @intCast(b), @intCast(TOPK) }, scores_host);
    var scores_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_3d);
    try mlx.check(mlx.mlx_reshape(&scores_3d, scores_2d, &.{ @intCast(b), 1, @intCast(TOPK) }, 3, rk.rig.stream()));
    const red = (try @import("verify_kernels.zig").groupedExpertReduce(rk.rig.stream(), dn_arr, inv_arr, scores_3d)).?;
    defer _ = mlx.mlx_array_free(red);
    const ours = try a.dupe(u8, try rk.rig.bytesOf(&.{red}));
    defer a.free(ours);

    var inds_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_2d);
    try mlx.check(mlx.mlx_reshape(&inds_2d, rk.arg[0], &.{ @intCast(b), @intCast(TOPK) }, 2, rk.rig.stream()));
    const wrap = (try gq.moeGrouped(
        rk.rig.stream(),
        gu.gu[0],
        inds_2d,
        scores_2d,
        gu.gu[1],
        gu.gu[2],
        gu.gu[3],
        gu.gu[4],
        gu.gu[5],
        gu.gu[6],
        dn.dn[1],
        dn.dn[2],
        dn.dn[3],
        bits,
        @intCast(gs),
        .affine,
        bits,
        @intCast(gs),
        .affine,
    )).?;
    defer _ = mlx.mlx_array_free(wrap);
    try std.testing.expectEqualSlices(u8, try rk.rig.bytesOf(&.{wrap}), ours);
}

test "kernel contract moe: grouped affine chained drift matches moeGrouped wrapper" {
    if (!builtin.os.tag.isDarwin() or mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    gq.setGroupedOverride(true);
    defer gq.setGroupedOverride(null);

    try checkChainedDrift(a, 9, 2048, 512, 4, 64, 29);
    try checkChainedDrift(a, 16, 4096, 1024, 4, 64, 30);
    try checkChainedDrift(a, 8, 2048, 512, 8, 64, 31);
    try checkChainedDrift(a, 64, 2048, 512, 4, 64, 41);
}
