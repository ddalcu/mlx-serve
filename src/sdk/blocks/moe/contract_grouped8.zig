//! Kernel contract registrations and drift guards for expert-grouped 8-bit MoE decode
//! (`grouped_route8`, `grouped_gateup8`, `grouped_down8`) and `shared_gate_add`.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const host = @import("../../testing/kernel_contract/host.zig");
const fa = @import("../mlp/fused_activations.zig");
const g8 = @import("grouped_qmv8.zig");
const sga = @import("shared_gate_add.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const DT: mlx.mlx_dtype = .bfloat16;
const TOPK: usize = 8;
const MAX_TILE: usize = 4;
const GS: usize = 64;
const UT: f64 = 0x1p-8;
const FLOOR: f64 = 0x1p-133;

const route_launch = metal.Launch{
    .name = "grouped_route8",
    .inputs = &.{"inds"},
    .outputs = &.{ "inverse", "sorted_rows", "tiles", "tile_count" },
    .source = g8.GROUPED_ROUTE8_SOURCE,
    .tg_bytes = 5 * 512 * 4,
    .m1 = 256,
    .m2 = 256,
};

const gateup_in = [_][*:0]const u8{
    "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "tiles", "tile_count", "sorted_rows", "sigtab",
};
const down_in = [_][*:0]const u8{ "x", "w_q", "scales", "biases", "tiles", "tile_count" };

const proj_launches = [2]metal.Launch{
    .{ .name = "grouped_gateup8", .inputs = &gateup_in, .outputs = &.{"y"}, .source = g8.GROUPED_GATEUP8_SOURCE, .tg_bytes = 0, .m1 = 256, .m2 = 256 },
    .{ .name = "grouped_down8", .inputs = &down_in, .outputs = &.{"y"}, .source = g8.GROUPED_DOWN8_SOURCE, .tg_bytes = 0, .m1 = 256, .m2 = 256 },
};

const sga_launch = metal.Launch{
    .name = "msv_shared_gate_add",
    .inputs = &.{ "ES", "GL", "DN" },
    .outputs = &.{"OUT"},
    .source = sga.SOURCE,
    .contiguous = false,
    .tg_bytes = 0,
    .m1 = 256,
    .m2 = 256,
};

fn buildRouteTables(a: std.mem.Allocator, inds: []const u32, e_max: usize) !struct { inverse: []u32, sorted_rows: []u32, tiles: []u32, tile_count: u32 } {
    const m = inds.len;
    const hist = try a.alloc(u32, e_max);
    defer a.free(hist);
    const cursor = try a.alloc(u32, e_max);
    defer a.free(cursor);
    @memset(hist, 0);
    for (inds) |e| if (e < e_max) {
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
    for (0..e_max) |e| {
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
        if (e < e_max) {
            const pos = cursor[e];
            cursor[e] = pos + 1;
            inverse[i] = pos;
            sorted_rows[pos] = @intCast(i / TOPK);
        } else {
            inverse[i] = 0;
        }
    }
    return .{ .inverse = inverse, .sorted_rows = sorted_rows, .tiles = tiles, .tile_count = tb };
}

// ── grouped_route8 ──

const Route8 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &route_launch,
    e_max: usize,
    shape: Shape = undefined,
    ids: []u32 = &.{},
    arg: [1]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, e_max: usize) Route8 {
        return .{ .rig = metal.Rig.init(a), .e_max = e_max };
    }

    pub fn deinit(self: *Route8) void {
        self.rig.deinit();
        self.rig.a.free(self.ids);
    }

    pub fn geometry(self: *const Route8, shape: Shape) ?metal.Geometry {
        if (shape.rows < 2 or shape.rows > g8.MAX_SLOTS or shape.n != 1 or shape.k != TOPK) return null;
        const m: c_int = @intCast(shape.rows * TOPK);
        var g = metal.Geometry{ .grid = .{ 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{m}, .uint32);
        g.out(&.{m}, .uint32);
        g.out(&.{m * 3}, .uint32);
        g.out(&.{1}, .uint32);
        g.int("TOPK", TOPK);
        g.int("E_MAX", self.e_max);
        g.int("MAX_TILE", MAX_TILE);
        return g;
    }

    pub fn prepare(self: *Route8, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        a.free(self.ids);
        const m = shape.rows * TOPK;
        self.ids = try a.alloc(u32, m);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.ids) |*v| v.* = rng.uintLessThan(u32, @intCast(self.e_max));
        if (fill == .nonfinite) {
            self.ids[0] = 0;
            self.ids[1] = @intCast(self.e_max - 1);
            self.ids[2] = @intCast(self.e_max);
            self.ids[3] = 0xffffffff;
        }
        const fvals = try a.alloc(f64, m);
        defer a.free(fvals);
        for (self.ids, fvals) |v, *o| o.* = @floatFromInt(v);
        self.rig.reset();
        self.arg[0] = try self.rig.input(.uint32, &.{@intCast(m)}, fvals);
        return true;
    }

    pub fn run(self: *Route8) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.arg);
    }

    pub fn count(self: *const Route8) usize {
        return 5 * self.shape.rows * TOPK + 1;
    }

    pub fn reference(_: *const Route8, _: []f64, _: []f64) !void {
        return error.IntegerKernelHasNoFloat64Outputs;
    }

    pub fn check(self: *Route8, _: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const t = try buildRouteTables(a, self.ids, self.e_max);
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

// ── grouped_gateup8 & grouped_down8 ──

const ProjPart = enum { gateup, down };

const GroupedProj = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    part: ProjPart,
    ne: usize = 8,
    shape: Shape = undefined,
    banks: [2]host.Affine = @splat(.{ .bits = 8, .gs = GS, .n = 0, .k = 0 }),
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

    fn init(a: std.mem.Allocator, part: ProjPart) GroupedProj {
        return .{
            .rig = metal.Rig.init(a),
            .launch = &proj_launches[@intFromBool(part == .down)],
            .part = part,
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
        return if (self.part == .gateup) g8.gateup_sgs_per_tg else g8.down_sgs_per_tg;
    }

    fn rowsPerSg(self: *const GroupedProj) c_int {
        return if (self.part == .gateup) g8.gateup_rows_per_sg else g8.down_rows_per_sg;
    }

    pub fn geometry(self: *const GroupedProj, shape: Shape) ?metal.Geometry {
        if (shape.rows < 2 or shape.rows > g8.MAX_SLOTS or shape.n < 2 or shape.n % 2 != 0 or shape.k < 512 or shape.k % 512 != 0) return null;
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
        g.int("GS", GS);
        g.int("ROWS_PER_SG", rps);
        g.int("SGS_PER_TG", spt);
        g.int("MAX_TILE", MAX_TILE);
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
            try rig.input(.uint32, &.{ ce, cn, @intCast(k / 4) }, b.words),
            try rig.input(DT, &.{ ce, cn, @intCast(k / GS) }, b.scales),
            try rig.input(DT, &.{ ce, cn, @intCast(k / GS) }, b.biases),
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
                b.words = try host.packAffine(a, b.codes, b.n, b.k, 8);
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

        // Guarantee tile counts C=1, 2, 3, 4 on experts 0..3; remaining slots random across ne.
        const m = shape.rows * TOPK;
        self.inds = try a.alloc(u32, m);
        const prefix = [_]u32{ 0, 0, 0, 0, 1, 1, 1, 2, 2, 3 };
        @memcpy(self.inds[0..prefix.len], &prefix);
        for (self.inds[prefix.len..]) |*v| v.* = rng.uintLessThan(u32, @intCast(self.ne));
        rng.shuffle(u32, self.inds);

        const rt_res = try buildRouteTables(a, self.inds, self.ne);
        a.free(rt_res.inverse);
        self.sorted_rows = rt_res.sorted_rows;
        self.tiles = rt_res.tiles;
        self.tile_count = rt_res.tile_count;

        if (fill == .nonfinite) {
            const n = shape.n;
            const grps = shape.k / GS;
            if (self.part == .gateup) {
                // Keep gate > 0 on cols 1..2 so +/-Inf on up doesn't hit 0*Inf.
                @memset(self.banks[0].biases[(1 * n + (1 % n)) * grps ..][0..grps], 1.0);
                @memset(self.banks[0].biases[(2 * n + (2 % n)) * grps ..][0..grps], 1.0);
                self.banks[0].scales[0] = std.math.nan(f64);
                self.banks[1].biases[(1 * n + (1 % n)) * grps] = std.math.inf(f64);
                self.banks[1].biases[(2 * n + (2 % n)) * grps] = -std.math.inf(f64);
            } else {
                self.banks[0].scales[0] = std.math.nan(f64);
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
        var v: f64 = 0;
        var m: f64 = 0;
        for (0..b.k / GS) |gi| {
            var qx: f64 = 0;
            var qm: f64 = 0;
            var xs: f64 = 0;
            var xm: f64 = 0;
            for (gi * GS..(gi + 1) * GS) |i| {
                const q: f64 = @floatFromInt(b.codes[r * b.k + i]);
                qx += q * xr[i];
                qm += @abs(q * xr[i]);
                xs += xr[i];
                xm += @abs(xr[i]);
            }
            const s = b.scales[r * (b.k / GS) + gi];
            const bb = b.biases[r * (b.k / GS) + gi];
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
                        o.* = xv * (q * b.scales[(r * k + i) / GS] + b.biases[(r * k + i) / GS]);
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
    return shape.k + (shape.k / GS) * 4 + 8;
}

// ── msv_shared_gate_add ──

const SharedGateAdd = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &sga_launch,
    dt: mlx.mlx_dtype = .bfloat16,
    shape: Shape = undefined,
    es: []f64 = &.{},
    gl: []f64 = &.{},
    dn: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) SharedGateAdd {
        return .{ .rig = metal.Rig.init(a), .dt = dt };
    }

    pub fn deinit(self: *SharedGateAdd) void {
        const a = self.rig.a;
        self.rig.deinit();
        a.free(self.es);
        a.free(self.gl);
        a.free(self.dn);
    }

    pub fn geometry(self: *const SharedGateAdd, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.rows * shape.n < 8 or shape.k != 1) return null;
        const r: c_int = @intCast(shape.rows);
        const d: c_int = @intCast(shape.n);
        var g = metal.Geometry{ .grid = .{ 256, r, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ r, d }, self.dt);
        g.dtype("T", self.dt);
        g.int("D", d);
        return g;
    }

    pub fn prepare(self: *SharedGateAdd, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        const a = self.rig.a;
        self.shape = shape;
        a.free(self.es);
        a.free(self.gl);
        a.free(self.dn);
        const n = shape.rows * shape.n;
        self.es = try a.alloc(f64, n);
        self.gl = try a.alloc(f64, shape.rows);
        self.dn = try a.alloc(f64, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        host.uniformInto(rng, self.es, -2.0, 2.0, self.dt);
        host.uniformInto(rng, self.gl, -3.0, 3.0, self.dt);
        host.uniformInto(rng, self.dn, -2.0, 2.0, self.dt);
        if (fill == .nonfinite) {
            self.es[0] = std.math.nan(f64);
            self.gl[1] = 1.0;
            self.dn[shape.n] = std.math.inf(f64);
            self.es[2 * shape.n] = -std.math.inf(f64);
            self.gl[3] = std.math.inf(f64);
            self.gl[4] = -std.math.inf(f64);
        }
        self.rig.reset();
        const r: c_int = @intCast(shape.rows);
        const d: c_int = @intCast(shape.n);
        self.args[0] = try self.rig.input(self.dt, &.{ r, d }, self.es);
        self.args[1] = try self.rig.input(self.dt, &.{r}, self.gl);
        self.args[2] = try self.rig.input(self.dt, &.{ r, d }, self.dn);
        return true;
    }

    pub fn run(self: *SharedGateAdd) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SharedGateAdd) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *const SharedGateAdd, want: []f64, mag: []f64) !void {
        const d = self.shape.n;
        for (0..self.shape.rows) |r| {
            const sig = host.mlxSig(self.dt, host.Val.exact(self.gl[r]));
            for (0..d) |c| {
                const i = r * d + c;
                const prod = host.round(self.dt, .{ .v = sig.v * self.dn[i], .e = @abs(self.dn[i]) * sig.e });
                want[i] = host.rt(self.dt, self.es[i] + prod.v);
                mag[i] = prod.e + UT * (@abs(self.es[i] + prod.v) + prod.e);
            }
        }
    }

    pub fn check(self: *SharedGateAdd, at: spec.Gate) !?[]const u8 {
        const a = self.rig.a;
        const n = self.count();
        const want = try a.alloc(f64, n);
        defer a.free(want);
        const allow = try a.alloc(f64, n);
        defer a.free(allow);
        const got = try a.alloc(f64, n);
        defer a.free(got);
        try self.reference(want, allow);
        const out = self.rig.outputBytes();
        const el = host.elemOf(self.dt);
        for (got, 0..) |*g, i| g.* = spec.read(el, out, i);
        return host.within(&self.msg, at, got, want, allow);
    }

    pub fn replaced(self: *SharedGateAdd) ![]const u8 {
        const s = self.rig.stream();
        var g = ops.Graph.init(self.rig.a, s);
        defer g.deinit();
        const gl = try g.reshape(self.args[1], &.{ @intCast(self.shape.rows), 1 });
        var sig = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_sigmoid(&sig, gl, s));
        const sig_a = try g.adopt(sig);
        const res = try g.add(self.args[0], try g.mul(sig_a, self.args[2]));
        return self.rig.bytesOf(&.{res});
    }
};

fn noneDepth(_: Shape) usize {
    return 0;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const route_rule = "integer ids in, integer positions and (eid, start, count) tiles out; out-of-range ids >= E_MAX leave sorted_rows/tiles zero-padded and inverse=0";
    try set.add(Route8, Route8.init(a, 256), .{ .name = "grouped_route8 (256 experts, top-8)", .accum = .none, .depth = noneDepth, .out = .f32, .nan = .{ .stated = route_rule }, .served = &.{ .{ .rows = 8, .n = 1, .k = 8 }, .{ .rows = 32, .n = 1, .k = 8 } } }, null);
    try set.add(Route8, Route8.init(a, 512), .{ .name = "grouped_route8 (512 experts, top-8)", .accum = .none, .depth = noneDepth, .out = .f32, .nan = .{ .stated = route_rule }, .served = &.{ .{ .rows = 8, .n = 1, .k = 8 }, .{ .rows = 32, .n = 1, .k = 8 } } }, null);

    try set.add(GroupedProj, GroupedProj.init(a, .gateup), .{
        .name = "grouped_gateup8 bf16 (8-bit g64, C=1..4)",
        .accum = .f32,
        .depth = projDepth,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 8, .step = 2, .min = 2 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 8, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 512, .k = 512 } },
    }, null);
    try set.add(GroupedProj, GroupedProj.init(a, .down), .{
        .name = "grouped_down8 bf16 (8-bit g64, C=1..4)",
        .accum = .f32,
        .depth = projDepth,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 16, .step = 2, .min = 2 }, .{ .size = 512, .step = 512, .min = 512 } },
        .served = &.{ .{ .rows = 8, .n = 2048, .k = 512 }, .{ .rows = 16, .n = 512, .k = 512 } },
    }, null);

    const sga_chain = "expert_sum + sigmoid(gate_logit) * down";
    const sga_served: []const Shape = &.{ .{ .rows = 12, .n = 2048, .k = 1 }, .{ .rows = 5, .n = 13, .k = 1 }, .{ .rows = 8, .n = 2049, .k = 1 } };
    try set.add(SharedGateAdd, SharedGateAdd.init(a, .bfloat16), .{ .name = "shared_gate_add bf16", .accum = .none, .depth = noneDepth, .out = .bf16, .replaces = sga_chain, .served = sga_served }, null);
    try set.add(SharedGateAdd, SharedGateAdd.init(a, .float16), .{ .name = "shared_gate_add f16", .accum = .none, .depth = noneDepth, .out = .f16, .replaces = sga_chain, .served = &.{.{ .rows = 8, .n = 2048, .k = 1 }} }, null);
    try set.add(SharedGateAdd, SharedGateAdd.init(a, .float32), .{ .name = "shared_gate_add f32", .accum = .none, .depth = noneDepth, .out = .f32, .replaces = sga_chain, .served = &.{.{ .rows = 8, .n = 13, .k = 1 }} }, null);
}

// ── tests ──

test "kernel contract moe: grouped8 and shared_gate_add launches match wrappers and pass gates 1-4" {
    if (!builtin.os.tag.isDarwin() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;

    // 1. Register and run gates 1-4 on the 4 new kernels.
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY grouped8: {d}/{d} pass gates 1-4, {d} known, {d} skipped\n", .{ t.passed, t.kernels, t.known, t.skipped });
    try std.testing.expectEqual(@as(usize, 0), t.skipped);
    try std.testing.expectEqual(set.kernels.items.len, t.passed);
    try std.testing.expectEqual(@as(usize, 0), t.problems());

    // 2. Drift guard: shared_gate_add launch bytes equal moeSharedGateAdd.
    var sga_k = SharedGateAdd.init(a, .bfloat16);
    defer sga_k.deinit();
    try std.testing.expect(try sga_k.prepare(.{ .rows = 12, .n = 2048, .k = 1 }, .random, 17));
    try sga_k.run();
    const sga_ours = try a.dupe(u8, sga_k.rig.outputBytes());
    defer a.free(sga_ours);
    const sga_wrap = (try sga.moeSharedGateAdd(sga_k.args[0], sga_k.args[1], sga_k.args[2], sga_k.rig.stream())).?;
    defer _ = mlx.mlx_array_free(sga_wrap);
    try std.testing.expectEqualSlices(u8, try sga_k.rig.bytesOf(&.{sga_wrap}), sga_ours);

    // 3. Drift guard: chained grouped_route8 -> grouped_gateup8 -> grouped_down8 -> groupedExpertReduce equals moeGrouped8bit.
    const b: usize = 8;
    const h: usize = 2048;
    const i_dim: usize = 512;
    var gu = GroupedProj.init(a, .gateup);
    defer gu.deinit();
    try std.testing.expect(try gu.prepare(.{ .rows = b, .n = i_dim, .k = h }, .random, 31));

    var rk = Route8.init(a, 256);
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

    var dn = GroupedProj.init(a, .down);
    defer dn.deinit();
    try std.testing.expect(try dn.prepare(.{ .rows = b, .n = h, .k = i_dim }, .random, 37));
    dn.dn[0] = act_arr;
    dn.dn[4] = tiles_arr;
    dn.dn[5] = tc_arr;
    try dn.rig.launch(dn.launch, dn.geometry(.{ .rows = b, .n = h, .k = i_dim }).?, &dn.dn);
    var dn_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_arr);
    try mlx.check(mlx.mlx_array_set(&dn_arr, dn.rig.output(0)));

    var scores_host: [b * TOPK]f64 = @splat(0.125);
    const scores_2d = try rk.rig.input(DT, &.{ @intCast(b), @intCast(TOPK) }, &scores_host);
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
    const wrap = (try g8.moeGrouped8bit(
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
        8,
        GS,
        .affine,
    )).?;
    defer _ = mlx.mlx_array_free(wrap);
    try std.testing.expectEqualSlices(u8, try rk.rig.bytesOf(&.{wrap}), ours);
}
