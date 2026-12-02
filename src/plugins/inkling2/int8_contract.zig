//! Inkling 2's int8 kernels (`PF_INT8`, NAX only) in the kernel contract (`contract.zig` registers them).
//! `i8_gate_up` and `i8_gate_up_coop`: the experts' gate_up on w8a8's grouped GEMM with the soft-capped SwiGLU and its
//! int8 quantize in the epilogue; checked against float64 sums of their int8 operands by their own rule (`check`).
//! Shape: sorted pairs x gate_up columns (gate and up interleaved) x hidden. The down GEMMs (`msv_inkling2_i8_down`,
//! `_down_coop`) are the SDK's store kernels' text, registered with w8a8's grouped GEMM in the SDK's contract.
//! The producers' twins write main's kernel's outputs and an int8 copy of X: `pre_rq`, `norm_row_rq` and `gated_rq`
//! replace main's kernel then w8a8's quantize (bit for bit); `mid_i8` and `norm_row_i8` write main's outputs and X in
//! 128-groups by their rule. Shape: prompt rows x streams x width. Each kernel has a planted control.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const source = @import("../../mlx/kernels.zig").source;
const kernels = @import("kernels.zig");
const layers = @import("layers.zig");
const config = @import("config.zig");
const contract = @import("contract.zig");
const experts_i8 = @import("experts_i8.zig");
const pf_int8 = @import("pf_int8.zig");
const grouped = @import("../../sdk/blocks/dit/w8a8_grouped.zig");
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;
const U = host.U;

// ── Inkling 2 Mini's sizes ──

/// The stream width, the experts' width and the MLP input's scale group (`experts_i8.gu_group`).
const D = 2304;
const INTER = 1152;
const GU: usize = experts_i8.gu_group;
const DN: usize = experts_i8.dn_group;
/// The output projection's input: 24 heads of 128.
const ATT = 3072;
/// Experts a registration's bank holds (the release's 128, cut to keep the float64 sums small).
const NE = 8;
const TILE_M: usize = grouped.tile_m;
/// `mid`'s conv taps, the conv state's offset (two kv widths) and a prompt's open blocks.
const KT = 4;
const OFF = 2048;
const NB = 2;
const EPS: f64 = 1e-6;
/// `mid`'s conv scale, 1 / sqrt(KT + 1).
const MID_SCALE: f64 = 0.4472136;
/// The soft caps as AUX holds them: { 1 / gate cap, gate cap, 1 / up cap, up cap }.
const CAPS = [4]f64{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };
/// The act's own roundings, as `contract.zig`'s `act` counts them.
const ACT_OPS = 11;

const NormSrc3 = contract.Norm(.bfloat16, false, true);
const NormSrc1 = contract.Norm(.bfloat16, true, true);
const KTArg = @typeInfo(kernels.TArgs).pointer.child;

const amax_drops_nan: spec.Known = .{ .gate = .nonfinite, .finding = "the group amax runs through metal::max, which returns the other operand for a NaN: a group holding a NaN gets a finite scale (and undefined codes) where float64 gives NaN" };

// ── shared ──

fn ci(x: usize) c_int {
    return @intCast(x);
}

fn none(_: Shape) usize {
    return 0;
}

fn fmtMsg(buf: []u8, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, f, args) catch buf;
}

/// A code's allowance: rounding to nearest (half) plus the fp32 error of the quotient it rounds (`rel` of |t|) and
/// any absolute error `abs` of t (dit's contract's rule).
fn codeOk(code: f64, t: f64, rel: f64, abs: f64) bool {
    const c = std.math.clamp(t, -127.0, 127.0);
    return @abs(code - c) <= 0.5 + rel * @abs(t) + abs;
}

fn codes(a: std.mem.Allocator, rng: std.Random, n: usize) ![]i8 {
    const v = try a.alloc(i8, n);
    for (v) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    return v;
}

/// w8a8's ±1 vector over `k` as a twin reads it; `flip` flips one sign (the planted controls).
fn rotation(a: std.mem.Allocator, st: mlx.mlx_stream, k: c_int, flip: bool) ![]f64 {
    const v = try host.read(a, try w8a8.signsFor(k, .bfloat16, st), st);
    if (flip) v[5] = -v[5];
    return v;
}

/// The declared launch's template args as `kernels.launchGrid` takes them (main's kernel, the shipped wrapper's).
fn targsOf(geo: *const metal.Geometry, buf: *[20]KTArg) kernels.TArgs {
    for (geo.targs[0..geo.n_targs], buf[0..geo.n_targs]) |t, *o| o.* = .{ t.name, switch (t.v) {
        .int => |v| kernels.TArg{ .int = v },
        .flag => |v| kernels.TArg{ .flag = v },
        .dtype => |v| kernels.TArg{ .dtype = v },
    } };
    return buf[0..geo.n_targs];
}

/// The declared launch's first `n` outputs as `kernels.launchGrid` takes them.
fn outsOf(comptime n: usize, geo: *const metal.Geometry) [n]kernels.Out {
    var o: [n]kernels.Out = undefined;
    for (&o, geo.outs[0..n]) |*x, *y| x.* = .{ .shape = y.shape[0..y.ndim], .dtype = y.dtype };
    return o;
}

/// Whether `d` values of `e` at `start` of `bytes` are all finite.
fn rowFinite(e: spec.Elem, bytes: []const u8, start: usize, d: usize) bool {
    for (0..d) |i| if (!std.math.isFinite(spec.read(e, bytes, start + i))) return false;
    return true;
}

/// Gate 1's rule for a twin of w8a8's quantize: `out`'s first `head` bytes (main's outputs) are `base`'s, and each
/// row's `d` codes at `q` and f32 scale at `s` are `base`'s where the row is finite.
fn twinRule(msg: []u8, out: []const u8, base: []const u8, head: usize, q: usize, s: usize, d: usize, finite: []const bool) ?[]const u8 {
    if (out.len != base.len) return fmtMsg(msg, "{d} output bytes where the chain writes {d}", .{ out.len, base.len });
    if (!std.mem.eql(u8, out[0..head], base[0..head])) return fmtMsg(msg, "main's outputs differ from main's kernel from byte {d}", .{std.mem.indexOfDiff(u8, out[0..head], base[0..head]).?});
    var planted: usize = 0;
    for (finite, 0..) |f, r| {
        if (!f) {
            planted += 1;
            continue;
        }
        if (!std.mem.eql(u8, out[q + r * d ..][0..d], base[q + r * d ..][0..d])) return fmtMsg(msg, "row {d}: codes differ from w8a8's quantize", .{r});
        if (!std.mem.eql(u8, out[s + 4 * r ..][0..4], base[s + 4 * r ..][0..4])) return fmtMsg(msg, "row {d}: scale differs from w8a8's quantize", .{r});
    }
    if (planted == 0 or planted == finite.len) return "the planted values leave no row of one class: no proof";
    return null;
}

/// `i8_rows.metal`'s rule over `rows` rows of X (bf16 bytes `x`): each 128-group's scale (f32 `s`) its amax over 127,
/// NaN with a NaN in the group; each code (`q`) its value over the scale rounded to nearest, at the shapes gate.
fn groupRule(msg: []u8, at: spec.Gate, x: []const u8, q: []const u8, s: []const u8, rows: usize) ?[]const u8 {
    var planted: usize = 0;
    var finite: usize = 0;
    for (0..rows) |r| for (0..D / GU) |gi| {
        const at0 = r * D + gi * GU;
        var am: f64 = 0;
        var nan = false;
        for (0..GU) |i| {
            const v = spec.read(.bf16, x, at0 + i);
            if (std.math.isNan(v)) nan = true else am = @max(am, @abs(v));
        }
        const want = if (nan) std.math.nan(f64) else am / 127;
        const got = spec.read(.f32, s, r * (D / GU) + gi);
        if (spec.classOf(want) != .finite) planted += 1 else finite += 1;
        if (spec.classOf(got) != spec.classOf(want)) return fmtMsg(msg, "row {d} group {d}: scale {t} where float64 gives {t}", .{ r, gi, spec.classOf(got), spec.classOf(want) });
        if (at != .shapes or spec.classOf(want) != .finite) continue;
        if (@abs(got - want) > 0x1p-22 * want) return fmtMsg(msg, "row {d} group {d}: scale {e} where float64 gives {e}", .{ r, gi, got, want });
        for (0..GU) |i| {
            const v = spec.read(.bf16, x, at0 + i);
            const code = spec.read(.i8, q, at0 + i);
            const t = if (got > 0) v / got else 0;
            if (!codeOk(code, t, 0x1p-21, 0)) return fmtMsg(msg, "row {d} value {d}: code {d} where {e} / {e} rounds to {d}", .{ r, gi * GU + i, code, v, got, @round(t) });
        }
    };
    if (at == .nonfinite and (planted == 0 or finite == 0)) return "the planted values leave no group of one class: no proof";
    return null;
}

fn control(s: spec.Spec, name: []const u8, served: []const Shape) spec.Spec {
    var c = s;
    c.name = name;
    c.served = served;
    c.known = null;
    return c;
}

// ── i8_gate_up, i8_gate_up_coop ──

const gate_up_launch = metal.Launch{ .name = "msv_inkling2_i8_gate_up", .inputs = &grouped.INPUTS, .outputs = &.{ "YQ", "YS" }, .source = grouped.GEMM_BODY ++ source("plugins/inkling2/kernels/i8_gqmm_act.metal"), .header = grouped.HEADER, .tg_bytes = 2 * 128 * 80 + 2 * 128 * 4, .offline = false, .min_gen = 17 };
/// The staged rows (two groups of 64 x 128) and every group's scales at Inkling 2 Mini's hidden.
const gate_up_coop_launch = metal.Launch{ .name = "msv_inkling2_i8_gate_up_coop", .inputs = &grouped.INPUTS, .outputs = &.{ "YQ", "YS" }, .source = grouped.GEMM_COOP ++ source("plugins/inkling2/kernels/i8_gqmm_coop_act.metal"), .header = grouped.HEADER, .tg_bytes = 2 * 64 * 128 + (64 + 128) * (D / 128) * 4, .offline = false, .min_gen = 17 };

/// The tile scan on the host: each expert's run of the sorted `ids` cut into `TILE_M`-row tiles (start, expert, rows,
/// 0), as `kernels.tileScan` writes them; the count.
fn tilesOf(ids: []const u32, out: []f64) u32 {
    @memset(out, 0);
    var t: usize = 0;
    var i: usize = 0;
    while (i < ids.len) {
        var j = i;
        while (j < ids.len and ids[j] == ids[i]) j += 1;
        var r = i;
        while (r < j) : (r += TILE_M) {
            if (4 * t < out.len) out[4 * t ..][0..4].* = .{ @floatFromInt(r), @floatFromInt(ids[i]), @floatFromInt(@min(TILE_M, j - r)), 0 };
            t += 1;
        }
        i = j;
    }
    return @intCast(@min(t, out.len / 4));
}

/// `kernels.tileScan`'s bound on the tiles of `rows` pairs.
fn maxTiles(rows: usize) usize {
    return (rows + TILE_M - 1) / TILE_M + @min(NE, rows);
}

/// The tokens the pairs read: four pairs a token.
fn tokensOf(rows: usize) usize {
    return @max(1, (rows + 3) / 4);
}

fn actCodes(shape: Shape) usize {
    return shape.rows * shape.n / 2;
}

fn actScales(shape: Shape) usize {
    return shape.rows * shape.n / 128;
}

/// The gate_up GEMM over a prompt's sorted pairs (rows), `n` columns (gate even, up odd) and `k` inputs in 128-groups,
/// the rows read through the row map, then `i8_gqmm_act`'s epilogue: YQ the soft-capped SwiGLU times the expert's scale
/// as int8 over each row's 64 outputs of a threadgroup, YS their scales. The rule (`check`): float64 sums of the int8
/// operands, each output's error carried to its code through the act's slopes.
const GateUp = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    coop: bool,
    /// The planted control: TCOUNT one short, so the last tile's rows are never written.
    drop: bool,
    shape: Shape = undefined,
    ids: []u32 = &.{},
    rmap: []u32 = &.{},
    xq: []i8 = &.{},
    wq: []i8 = &.{},
    xs: []f64 = &.{},
    ws: []f64 = &.{},
    /// AUX as bound: the caps, then each expert's scale.
    aux: []f64 = &.{},
    args: [8]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, coop: bool, drop: bool) GateUp {
        return .{ .rig = metal.Rig.init(a), .launch = if (coop) &gate_up_coop_launch else &gate_up_launch, .arena = .init(a), .coop = coop, .drop = drop };
    }

    pub fn deinit(self: *GateUp) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const GateUp, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or !grouped.takes(@intCast(shape.k), @intCast(shape.n), GU)) return null;
        var geo = metal.Geometry{ .grid = .{ ci(32 * (shape.n / 128)), ci(8 * maxTiles(shape.rows)), 1 }, .tg = .{ 32, 8, 1 } };
        geo.out(&.{ ci(shape.rows), ci(shape.n / 2) }, .int8);
        geo.out(&.{ ci(shape.rows), ci(shape.n / 128) }, .float32);
        geo.int("K", ci(shape.k));
        geo.int("N", ci(shape.n));
        geo.int("FG", ci(GU));
        geo.int("MAP", @as(c_int, 1));
        return geo;
    }

    pub fn prepare(self: *GateUp, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const kg = k / GU;
        const tokens = tokensOf(rows);
        self.ids = try a.alloc(u32, rows);
        grouped.reference.routing(self.ids, NE);
        self.rmap = try a.alloc(u32, rows);
        for (self.rmap, 0..) |*v, r| v.* = @intCast((r * 73 + 11) % tokens);
        self.xq = try codes(a, rng, tokens * k);
        self.wq = try codes(a, rng, NE * n * k);
        // Scales that put a pair's gate and up sums within a few of zero, where the soft caps bend.
        self.xs = try host.uniform(a, rng, tokens * kg, 0.5e-3, 1.5e-3, .float32);
        self.ws = try host.uniform(a, rng, NE * n * kg, 0.5e-2, 1.5e-2, .float32);
        self.aux = try a.alloc(f64, 4 + NE);
        for (self.aux[0..4], CAPS) |*o, v| o.* = spec.roundTo(.f32, v);
        for (self.aux[4..], 0..) |*o, e| o.* = spec.roundTo(.f32, 0.5 + @as(f64, @floatFromInt(e)) / 32);
        if (fill == .nonfinite) {
            // NaN in token 0's first group, +Inf and -Inf in tokens 1 and 2, both in token 3.
            const at = [_][2]usize{ .{ 0, 0 }, .{ 1, 1 }, .{ 2, 2 }, .{ 3, 0 }, .{ 3, 1 } };
            const put = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), std.math.inf(f64), -std.math.inf(f64) };
            for (at, put) |p, v| {
                if (p[0] < tokens) self.xs[p[0] * kg + p[1]] = v;
            }
        }
        const mt = maxTiles(rows);
        const tiles = try a.alloc(f64, 4 * mt);
        const count_ = tilesOf(self.ids, tiles);
        const rmap = try a.alloc(f64, rows);
        for (rmap, self.rmap) |*o, v| o.* = @floatFromInt(v);
        const rig = &self.rig;
        rig.reset();
        self.args = .{
            try rig.inputRaw(.int8, &.{ ci(tokens), ci(k) }, std.mem.sliceAsBytes(self.xq)),
            try rig.input(.float32, &.{ ci(tokens), ci(kg) }, self.xs),
            try rig.inputRaw(.int8, &.{ NE, ci(n), ci(k) }, std.mem.sliceAsBytes(self.wq)),
            try rig.input(.float32, &.{ NE, ci(n), ci(kg) }, self.ws),
            try rig.input(.uint32, &.{ci(4 * mt)}, tiles),
            try rig.input(.uint32, &.{1}, &[_]f64{@floatFromInt(count_ - @intFromBool(self.drop))}),
            try rig.input(.uint32, &.{ci(rows)}, rmap),
            try rig.input(.float32, &.{4 + NE}, self.aux),
        };
        return true;
    }

    pub fn run(self: *GateUp) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const GateUp) usize {
        return actCodes(self.shape) + actScales(self.shape);
    }

    pub fn reference(_: *const GateUp, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnRule;
    }

    /// GEMM column `col` of pair `r`: the float64 sum over its K / 128 groups of xs * ws * the group's int32 sum, and
    /// its terms' magnitude.
    fn sumOf(self: *const GateUp, r: usize, col: usize) [2]f64 {
        const k = self.shape.k;
        const kg = k / GU;
        const t: usize = self.rmap[r];
        const row = @as(usize, self.ids[r]) * self.shape.n + col;
        const xa = self.xq[t * k ..][0..k];
        const wa = self.wq[row * k ..][0..k];
        var y: f64 = 0;
        var m: f64 = 0;
        for (0..kg) |gi| {
            var c: i32 = 0;
            for (xa[gi * GU ..][0..GU], wa[gi * GU ..][0..GU]) |p, q| c += @as(i32, p) * @as(i32, q);
            const term = self.xs[t * kg + gi] * self.ws[row * kg + gi] * @as(f64, @floatFromInt(c));
            y += term;
            m += @abs(term);
        }
        return .{ y, m };
    }

    /// The rule: each 64-output group's scale is the float64 act's amax over 127 (NaN with a NaN in the group) within
    /// its outputs' worst error over 127, and each code its act over the scale rounded to nearest within that error.
    /// An output's error: each sum's (gamma over its groups, the scale's product) through the act's first-order slopes,
    /// and the act's own roundings.
    pub fn check(self: *GateUp, at: spec.Gate) !?[]const u8 {
        const sh = self.shape;
        const half = sh.n / 2;
        const groups = sh.n / 128;
        const kg: f64 = @floatFromInt(sh.k / GU);
        const out = self.rig.outputBytes();
        const scales = out[sh.rows * half ..];
        const c = self.aux[0..4];
        const g_sum = spec.gamma(kg + 1, U);
        var v: [64]f64 = undefined;
        var err: [64]f64 = undefined;
        var planted: usize = 0;
        var finite: usize = 0;
        for (0..sh.rows) |r| {
            const esc = self.aux[4 + @as(usize, self.ids[r])];
            for (0..groups) |gi| {
                var nan = false;
                var am: f64 = 0;
                var emax: f64 = 0;
                for (&v, &err, 0..) |*o, *e, i| {
                    const col = gi * 64 + i;
                    const gs = self.sumOf(r, 2 * col);
                    const us = self.sumOf(r, 2 * col + 1);
                    const gt = gs[0] * esc;
                    const up = us[0] * esc;
                    const ta = std.math.tanh(gt * c[0]);
                    const tb = std.math.tanh(up * c[2]);
                    const sig = 1 / (1 + @exp(-gt));
                    const fa = ta * c[1];
                    const fb = tb * c[3];
                    o.* = fa * fb * sig;
                    const eg = esc * g_sum * gs[1] + U * @abs(gt);
                    const eu = esc * g_sum * us[1] + U * @abs(up);
                    const dg = @abs(fb) * (c[0] * c[1] * (1 - ta * ta) * sig + @abs(fa) * sig * (1 - sig));
                    const du = @abs(fa) * sig * c[2] * c[3] * (1 - tb * tb);
                    e.* = dg * eg + du * eu + ACT_OPS * U * @abs(o.*);
                    if (std.math.isNan(o.*)) nan = true else {
                        am = @max(am, @abs(o.*));
                        emax = @max(emax, e.*);
                    }
                }
                const want = if (nan) std.math.nan(f64) else am / 127;
                const got = spec.read(.f32, scales, r * groups + gi);
                if (spec.classOf(want) != .finite) planted += 1 else finite += 1;
                if (spec.classOf(got) != spec.classOf(want)) return fmtMsg(&self.msg, "pair {d} group {d}: scale {t} where float64 gives {t}", .{ r, gi, spec.classOf(got), spec.classOf(want) });
                if (at != .shapes or spec.classOf(want) != .finite) continue;
                if (@abs(got - want) > emax / 127 + 0x1p-22 * want) return fmtMsg(&self.msg, "pair {d} group {d}: scale {e} where float64 gives {e}", .{ r, gi, got, want });
                for (v, err, 0..) |x, e, i| {
                    const code = spec.read(.i8, out, r * half + gi * 64 + i);
                    const t = if (got > 0) x / got else 0;
                    const ae = if (got > 0) e / got else 0;
                    if (!codeOk(code, t, 0x1p-21, ae)) return fmtMsg(&self.msg, "pair {d} output {d}: code {d} where {e} / {e} rounds to {d}", .{ r, gi * 64 + i, code, x, got, @round(t) });
                }
            }
        }
        if (at == .nonfinite and (planted == 0 or finite == 0)) return "the planted values leave no group of one class: no proof";
        return null;
    }

    /// The shipped wrapper (`experts_i8.runOn`, its own tile scan) over the same operands: its act's codes and scales.
    fn wrapper(self: *GateUp) ![]const u8 {
        const st = self.rig.stream();
        var g = ops.Graph.init(self.rig.a, st);
        defer g.deinit();
        const sh = self.shape;
        var cfg: config.Config = undefined;
        cfg.hidden_size = @intCast(sh.k);
        cfg.moe_intermediate_size = @intCast(sh.n / 2);
        cfg.num_experts = NE;
        const idf = try self.arena.allocator().alloc(f64, sh.rows);
        for (idf, self.ids) |*o, v| o.* = @floatFromInt(v);
        var L: layers.Layer = undefined;
        L.gate_up_i8 = .{ .q = self.args[2], .s = self.args[3] };
        L.gate_up_scale = try self.rig.input(.float32, &.{NE}, self.aux[4..]);
        // The down runs after the act and reads it alone: any bank of its shape.
        L.down_i8 = .{ .q = try g.zeros(&.{ NE, ci(sh.k), ci(sh.n / 2) }, .int8), .s = try g.ones(&.{ NE, ci(sh.k), ci(sh.n / 2 / DN) }, .float32) };
        const sel = try self.rig.input(.uint32, &.{ci(sh.rows)}, idf);
        const caps = try self.rig.input(.float32, &.{4}, self.aux[0..4]);
        const ks: [2]*kernels.Kernel = if (self.coop) .{ &experts_i8.gate_up_coop_kernel, &experts_i8.down_coop_kernel } else .{ &experts_i8.gate_up_kernel, &experts_i8.down_kernel };
        const o = try experts_i8.runOn(&g, &L, &cfg, self.args[0], self.args[1], self.args[6], sel, caps, .bfloat16, ks);
        return self.rig.bytesOf(&.{ o[0], o[1] });
    }
};

/// A prompt chunk's pairs at Inkling 2 Mini's hidden: 65 tokens' picks over two output groups, and the whole gate_up
/// width over a few pairs.
const gate_up_served = [_]Shape{ .{ .rows = 520, .n = 256, .k = D }, .{ .rows = 24, .n = 2 * INTER, .k = D } };

fn gateUpSpec(comptime name: []const u8) spec.Spec {
    return .{
        .name = name,
        .accum = .none,
        .depth = none,
        .out = .i8,
        .outs = &.{ .{ .elem = .i8, .count = actCodes }, .{ .elem = .f32, .count = actScales } },
        .nan = .{ .stated = "a 64-output group whose sums meet a NaN has a NaN scale; codes exist for finite groups only" },
        .nax = true,
        // 64-row expert tiles; K in 128-groups.
        .tiles = .{ .{ .size = TILE_M }, .{}, .{ .size = GU, .step = GU, .min = GU } },
        .served = &gate_up_served,
        .known = amax_drops_nan,
    };
}

// ── pre_rq ──

const rq_header = source("plugins/inkling2/kernels/rq_header.metal");
const rq_tail = source("plugins/inkling2/kernels/rq_rows.metal");
const i8_tail = source("plugins/inkling2/kernels/i8_rows.metal");

/// pre's sums at TG 768, three inputs over two blocks, then X's three rows staged as bf16 and each block's amax.
const pre_rq_launch = metal.Launch{ .name = "msv_inkling2_pre_rq", .inputs = &(kernels.pre_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outputs = &(kernels.pre_outs.* ++ [_][*:0]const u8{ "XQ", "XS" }), .source = source("plugins/inkling2/kernels/pre.metal") ++ source("plugins/inkling2/kernels/pre_rq.metal") ++ rq_tail, .header = rq_header, .tg_bytes = 4 * (24 * 10 + 24 * 3 + 10 + 3) + 3 * D * 2 + 3 * (D / 256) * 4, .adapts = true, .offline = false, .min_gen = 17 };

/// `pre` on a prompt's first pass (MSG 0, one threadgroup a row) with its X rotated and quantized: rows x inputs
/// (1 or 3) x D. Replaces `pre` then w8a8's quantize of X; the planted control flips one of its SIGNS.
const PreRq = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &pre_rq_launch,
    arena: std.heap.ArenaAllocator,
    planted: bool,
    shape: Shape = undefined,
    args: [11]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, planted: bool) PreRq {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .planted = planted };
    }

    pub fn deinit(self: *PreRq) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const PreRq, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or (shape.n != 1 and shape.n != 3) or shape.k != D) return null;
        const tg = kernels.streamGroup(D) orelse return null;
        if (@divTrunc(@as(c_int, D), tg) > kernels.row_elems) return null;
        const j = ci(shape.n);
        const s = ci(shape.rows);
        var geo = metal.Geometry{ .grid = .{ tg, s, 1 }, .tg = .{ tg, 1, 1 } };
        geo.out(&.{ j, s, D }, .bfloat16);
        geo.out(&.{ 1, s, D }, .float32);
        for (0..3) |_| geo.out(&.{1}, .float32);
        geo.out(&.{ j, s, D }, .int8);
        geo.out(&.{ j, s }, .float32);
        geo.unread = 0b11100;
        geo.dtype("T", .bfloat16);
        geo.dtype("GT", .float32);
        geo.int("TG", tg);
        geo.int("D", @as(c_int, D));
        geo.int("Q", j);
        geo.int("J", j);
        geo.int("NB", @as(c_int, NB));
        geo.int("MSG", @as(c_int, 0));
        geo.int("NBK", @as(c_int, 0));
        geo.int("ONE_TG", @as(c_int, 1));
        return geo;
    }

    pub fn prepare(self: *PreRq, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const s = shape.rows;
        const hin = try host.uniform(a, rng, s * D, -3, 3, .bfloat16);
        if (fill == .nonfinite) host.plant(hin, s, D);
        const blk = try host.uniform(a, rng, s * NB * D, -2, 2, .float32);
        const qy = try host.uniform(a, rng, D * shape.n, -0.02, 0.02, .float32);
        var nw: [3][]f64 = undefined;
        for (&nw) |*w| w.* = try host.uniform(a, rng, D, 0.5, 1.5, .bfloat16);
        const sg = try rotation(a, self.rig.stream(), D, self.planted);
        const rig = &self.rig;
        rig.reset();
        const h = try rig.input(.bfloat16, &.{ 1, ci(s), D }, hin);
        self.args = .{
            h,
            try rig.input(.float32, &.{ 1, ci(s), NB, D }, blk),
            try rig.input(.float32, &.{ D, ci(shape.n) }, qy),
            try rig.input(.bfloat16, &.{D}, nw[0]),
            try rig.input(.bfloat16, &.{D}, nw[1]),
            try rig.input(.bfloat16, &.{D}, nw[2]),
            h,
            h,
            h,
            try rig.input(.float32, &.{1}, &[_]f64{EPS}),
            try rig.input(.bfloat16, &.{D}, sg),
        };
        return true;
    }

    pub fn run(self: *PreRq) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const PreRq) usize {
        return (self.shape.n * 2 + 1) * self.shape.rows * D + self.shape.n * self.shape.rows;
    }

    pub fn reference(_: *const PreRq, _: []f64, _: []f64) !void {
        return error.CheckedByItsChain;
    }

    /// The chain it replaces on the same inputs: main's `pre`, then w8a8's quantize of X's rows.
    pub fn replaced(self: *PreRq) ![]const u8 {
        const st = self.rig.stream();
        var g = ops.Graph.init(self.rig.a, st);
        defer g.deinit();
        const geo = self.geometry(self.shape).?;
        var buf: [20]KTArg = undefined;
        const o = try kernels.launchGrid(&g, &kernels.pre_kernel, self.args[0..10], 5, outsOf(5, &geo), geo.grid, geo.tg, targsOf(&geo, &buf));
        var act = try w8a8.quantize(try g.reshape(o[0], &.{ ci(self.shape.n * self.shape.rows), D }), st);
        defer act.deinit();
        return self.rig.bytesOf(&.{ o[0], o[1], act.xq, act.xs });
    }

    /// Gate 1's rule: main's X and NORMED, and w8a8's codes and scale on every row whose X is finite.
    pub fn check(self: *PreRq, _: spec.Gate) !?[]const u8 {
        const al = self.rig.a;
        const out = try al.dupe(u8, self.rig.outputBytes());
        defer al.free(out);
        const base = try self.replaced();
        const rows = self.shape.n * self.shape.rows;
        const head = rows * D * 2 + self.shape.rows * D * 4;
        const finite = try al.alloc(bool, rows);
        defer al.free(finite);
        for (finite, 0..) |*f, r| f.* = rowFinite(.bf16, base, r * D, D);
        return twinRule(&self.msg, out, base, head, head, head + rows * D, D, finite);
    }

    /// The shipped wrapper (`kernels.streams` with its quantized rows).
    fn wrapper(self: *PreRq) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        var cfg: config.Config = undefined;
        cfg.hidden_size = D;
        cfg.rms_norm_eps = @floatCast(EPS);
        var rq: [2]mlx.mlx_array = .{ .{}, .{} };
        const x = self.args;
        const o = try kernels.streams(&g, &cfg, null, x[0], x[1], x[2], .{ x[3], x[4], x[5] }, ci(self.shape.n), null, &rq);
        if (rq[0].ctx == null) return error.TestUnexpectedResult;
        return self.rig.bytesOf(&.{ o[0], o[1], rq[0], rq[1] });
    }
};

const pre_rq_spec: spec.Spec = .{
    .name = "inkling2 pre_rq bf16 (a first pass's inputs, rotated and quantized; NAX)",
    .accum = .none,
    .depth = none,
    .out = .i8,
    .replaces = "pre, then w8a8's quantize of its X",
    .nan = .{ .stated = "main's X and NORMED; w8a8's codes and scale on every row whose X is finite (a code of a non-finite value is undefined)" },
    .nax = true,
    // A sliding layer's one input and a global layer's three, at the smallest prompt chunk and a longer one.
    .served = &.{ .{ .rows = 64, .n = 1, .k = D }, .{ .rows = 300, .n = 1, .k = D }, .{ .rows = 300, .n = 3, .k = D } },
};

// ── norm_row_rq ──

/// norm's sums at TG 768 over three streams, then X's three rows staged as bf16 and each block's amax.
const norm_rq_launch = metal.Launch{ .name = "msv_inkling2_norm_row_rq", .inputs = &(kernels.norm_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outputs = &.{ "X", "SCORES", "XQ", "XS" }, .source = source("plugins/inkling2/kernels/norm.metal") ++ source("plugins/inkling2/kernels/norm_rq.metal") ++ rq_tail, .header = rq_header, .tg_bytes = 4 * (24 * 3 + 3) + 3 * D * 2 + 3 * (D / 256) * 4, .adapts = true, .offline = false, .min_gen = 17 };

/// The row norm over a later pass's three streams (ROW 1, no router) with its X rotated and quantized: rows x 3 x D,
/// `contract.zig`'s norm inputs. Replaces `norm_row` then w8a8's quantize of X; the planted control flips a sign.
const NormRq = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &norm_rq_launch,
    arena: std.heap.ArenaAllocator,
    /// The registered norm's test, for its inputs.
    src: NormSrc3,
    planted: bool,
    shape: Shape = undefined,
    args: [7]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, planted: bool) NormRq {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .src = .{ .rig = metal.Rig.init(a), .arena = .init(a) }, .planted = planted };
    }

    pub fn deinit(self: *NormRq) void {
        self.src.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const NormRq, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != 3 or shape.k != D) return null;
        const tg = kernels.streamGroup(D) orelse return null;
        if (@divTrunc(@as(c_int, D), tg) > kernels.row_elems) return null;
        const s = ci(shape.rows);
        var geo = metal.Geometry{ .grid = .{ tg, s, 1 }, .tg = .{ tg, 1, 1 } };
        geo.out(&.{ 3, s, D }, .bfloat16);
        geo.out(&.{1}, .float32);
        geo.out(&.{ 3, s, D }, .int8);
        geo.out(&.{ 3, s }, .float32);
        geo.unread = 0b10;
        geo.dtype("T", .bfloat16);
        geo.int("TG", tg);
        geo.int("D", @as(c_int, D));
        geo.int("J", @as(c_int, 3));
        geo.int("E", @as(c_int, 0));
        geo.int("ROW", @as(c_int, 1));
        return geo;
    }

    pub fn prepare(self: *NormRq, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        if (!try self.src.prepare(shape, fill, seed)) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const sg = try rotation(self.arena.allocator(), self.rig.stream(), D, self.planted);
        const rig = &self.rig;
        rig.reset();
        const y = try rig.input(.float32, &.{ 3, ci(shape.rows), D }, self.src.y);
        self.args = .{
            y,
            try rig.input(.bfloat16, &.{D}, self.src.nw[0]),
            try rig.input(.bfloat16, &.{D}, self.src.nw[1]),
            try rig.input(.bfloat16, &.{D}, self.src.nw[2]),
            y,
            try rig.input(.float32, &.{1}, &[_]f64{EPS}),
            try rig.input(.bfloat16, &.{D}, sg),
        };
        return true;
    }

    pub fn run(self: *NormRq) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const NormRq) usize {
        return 3 * self.shape.rows * (2 * D + 1);
    }

    pub fn reference(_: *const NormRq, _: []f64, _: []f64) !void {
        return error.CheckedByItsChain;
    }

    /// The chain it replaces on the same inputs: main's `norm_row`, then w8a8's quantize of X's rows.
    pub fn replaced(self: *NormRq) ![]const u8 {
        const st = self.rig.stream();
        var g = ops.Graph.init(self.rig.a, st);
        defer g.deinit();
        const geo = self.geometry(self.shape).?;
        var buf: [20]KTArg = undefined;
        const o = try kernels.launchGrid(&g, &kernels.norm_row_kernel, self.args[0..6], 2, outsOf(2, &geo), geo.grid, geo.tg, targsOf(&geo, &buf));
        var act = try w8a8.quantize(try g.reshape(o[0], &.{ ci(3 * self.shape.rows), D }), st);
        defer act.deinit();
        return self.rig.bytesOf(&.{ o[0], act.xq, act.xs });
    }

    /// Gate 1's rule: main's X, and w8a8's codes and scale on every row whose X is finite.
    pub fn check(self: *NormRq, _: spec.Gate) !?[]const u8 {
        const al = self.rig.a;
        const out = try al.dupe(u8, self.rig.outputBytes());
        defer al.free(out);
        const base = try self.replaced();
        const rows = 3 * self.shape.rows;
        const head = rows * D * 2;
        const finite = try al.alloc(bool, rows);
        defer al.free(finite);
        for (finite, 0..) |*f, r| f.* = rowFinite(.bf16, base, r * D, D);
        return twinRule(&self.msg, out, base, head, head, head + rows * D, D, finite);
    }

    /// The shipped wrapper (`pf_int8.normRows`).
    fn wrapper(self: *NormRq) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        var cfg: config.Config = undefined;
        cfg.hidden_size = D;
        cfg.rms_norm_eps = @floatCast(EPS);
        const consts: layers.Consts = .{};
        const x = self.args;
        const o = (try pf_int8.normRows(&g, .prompt, &cfg, &consts, x[0], .{ x[1], x[2], x[3] }, .bfloat16)) orelse return error.TestUnexpectedResult;
        return self.rig.bytesOf(&.{ o[0], o[1], o[2] });
    }
};

const norm_rq_spec: spec.Spec = .{
    .name = "inkling2 norm_row_rq bf16 (a later pass's three inputs, rotated and quantized; NAX)",
    .accum = .none,
    .depth = none,
    .out = .i8,
    .replaces = "norm_row, then w8a8's quantize of its X",
    .nan = .{ .stated = "main's X; w8a8's codes and scale on every row whose X is finite (a code of a non-finite value is undefined)" },
    .nax = true,
    .served = &.{ .{ .rows = 64, .n = 3, .k = D }, .{ .rows = 512, .n = 3, .k = D } },
};

// ── gated_rq ──

const gated_rq_launch = metal.Launch{ .name = "msv_inkling2_gated_rq", .inputs = &.{ "ATT", "GATE", "SIGNS" }, .outputs = &.{ "XQ", "XS" }, .source = source("plugins/inkling2/kernels/gated_rq.metal"), .header = rq_header, .tg_bytes = (ATT / 256) * 4, .adapts = true, .offline = false, .min_gen = 17 };

/// A prompt chunk's attention rows times their output gate, rotated and quantized: rows x 1 x (heads * head_dim).
/// Replaces `gated` then w8a8's quantize; the planted control flips one of its SIGNS.
const GatedRq = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &gated_rq_launch,
    arena: std.heap.ArenaAllocator,
    planted: bool,
    shape: Shape = undefined,
    att: []f64 = &.{},
    args: [3]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, planted: bool) GatedRq {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .planted = planted };
    }

    pub fn deinit(self: *GatedRq) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const GatedRq, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != 1 or shape.k == 0 or shape.k % 256 != 0) return null;
        const s = ci(shape.rows);
        var geo = metal.Geometry{ .grid = .{ 256, s, 1 }, .tg = .{ 256, 1, 1 } };
        geo.out(&.{ s, ci(shape.k) }, .int8);
        geo.out(&.{s}, .float32);
        geo.dtype("T", .bfloat16);
        geo.int("D", ci(shape.k));
        return geo;
    }

    pub fn prepare(self: *GatedRq, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const s = shape.rows;
        const k = shape.k;
        self.att = try host.uniform(a, rng, s * k, -2, 2, .bfloat16);
        if (fill == .nonfinite) host.plant(self.att, s, k);
        // The output gate's sigmoid.
        const gate = try host.uniform(a, rng, s * k, 0.01, 0.99, .float32);
        const sg = try rotation(a, self.rig.stream(), ci(k), self.planted);
        const rig = &self.rig;
        rig.reset();
        self.args = .{
            try rig.input(.bfloat16, &.{ ci(s), ci(k) }, self.att),
            try rig.input(.float32, &.{ ci(s), ci(k) }, gate),
            try rig.input(.bfloat16, &.{ci(k)}, sg),
        };
        return true;
    }

    pub fn run(self: *GatedRq) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const GatedRq) usize {
        return self.shape.rows * (self.shape.k + 1);
    }

    pub fn reference(_: *const GatedRq, _: []f64, _: []f64) !void {
        return error.CheckedByItsChain;
    }

    /// The chain it replaces on the same inputs: main's `gated`, then w8a8's quantize of its rows.
    pub fn replaced(self: *GatedRq) ![]const u8 {
        const st = self.rig.stream();
        var g = ops.Graph.init(self.rig.a, st);
        defer g.deinit();
        const s = ci(self.shape.rows);
        const ga = try kernels.gated(&g, self.args[0], self.args[1], s);
        var act = try w8a8.quantize(try g.reshape(ga, &.{ s, ci(self.shape.k) }), st);
        defer act.deinit();
        return self.rig.bytesOf(&.{ act.xq, act.xs });
    }

    /// Gate 1's rule: w8a8's codes and scale on every row whose attention rows are finite.
    pub fn check(self: *GatedRq, _: spec.Gate) !?[]const u8 {
        const al = self.rig.a;
        const out = try al.dupe(u8, self.rig.outputBytes());
        defer al.free(out);
        const base = try self.replaced();
        const s = self.shape.rows;
        const k = self.shape.k;
        const finite = try al.alloc(bool, s);
        defer al.free(finite);
        for (finite, 0..) |*f, r| {
            f.* = true;
            for (self.att[r * k ..][0..k]) |v| f.* = f.* and std.math.isFinite(v);
        }
        return twinRule(&self.msg, out, base, 0, 0, s * k, k, finite);
    }

    /// The shipped wrapper (`pf_int8.gatedAct`).
    fn wrapper(self: *GatedRq) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const act = (try pf_int8.gatedAct(&g, self.args[0], self.args[1], ci(self.shape.k))) orelse return error.TestUnexpectedResult;
        return self.rig.bytesOf(&.{ act.xq, act.xs });
    }
};

const gated_rq_spec: spec.Spec = .{
    .name = "inkling2 gated_rq bf16 (the output gate, rotated and quantized; NAX)",
    .accum = .none,
    .depth = none,
    .out = .i8,
    .replaces = "gated, then w8a8's quantize of its rows",
    .nan = .{ .stated = "w8a8's codes and scale on every row whose attention rows are finite (a code of a non-finite value is undefined)" },
    .nax = true,
    // Just past `packed_rows`, and a longer chunk; 24 heads of 128.
    .served = &.{ .{ .rows = 65, .n = 1, .k = ATT }, .{ .rows = 300, .n = 1, .k = ATT } },
};

// ── mid_i8 ──

/// mid's sums at TG 768 over two blocks, then each 32-value amax of X.
const mid_i8_launch = metal.Launch{ .name = "msv_inkling2_mid_i8", .inputs = kernels.mid_ins, .outputs = &.{ "RES", "X", "X32", "M", "BOTH", "XQ", "XS" }, .source = source("plugins/inkling2/kernels/mid.metal") ++ source("plugins/inkling2/kernels/mid_i8.metal") ++ i8_tail, .tg_bytes = 4 * (24 * 4 + 24 + 4 + 1) + (D / 32) * 4, .adapts = true, .offline = false, .min_gen = 17 };

/// `mid` on a prompt's first pass (MSG 0, one threadgroup a row) with an int8 copy of X in 128-groups: rows x 1 x D.
/// RES, X and X32 must be main's `mid`'s bytes, X's copy by the rule (`groupRule`). The planted control reads a post
/// norm weight main's `mid` does not.
const MidI8 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mid_i8_launch,
    arena: std.heap.ArenaAllocator,
    planted: bool,
    shape: Shape = undefined,
    args: [11]mlx.mlx_array = undefined,
    /// `args` with the true post norm weight: what main's `mid` reads.
    base_args: [11]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, planted: bool) MidI8 {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .planted = planted };
    }

    pub fn deinit(self: *MidI8) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const MidI8, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != 1 or shape.k != D) return null;
        const tg = kernels.streamGroup(D) orelse return null;
        if (@divTrunc(@as(c_int, D), tg) > kernels.row_elems) return null;
        const s = ci(shape.rows);
        var geo = metal.Geometry{ .grid = .{ tg, s, 1 }, .tg = .{ tg, 1, 1 } };
        geo.out(&.{ 1, s, D }, .float32);
        geo.out(&.{ 1, s, D }, .bfloat16);
        geo.out(&.{ 1, s, D }, .float32);
        geo.out(&.{1}, .float32);
        geo.out(&.{1}, .float32);
        geo.out(&.{ s, D }, .int8);
        geo.out(&.{ s, D / GU }, .float32);
        geo.unread = 0b11000;
        geo.dtype("T", .bfloat16);
        geo.dtype("XT", .bfloat16);
        geo.dtype("WT", .bfloat16);
        geo.dtype("GT", .float32);
        geo.int("TG", tg);
        geo.int("D", @as(c_int, D));
        geo.int("KT", @as(c_int, KT));
        geo.int("OFF", @as(c_int, OFF));
        geo.int("NB", @as(c_int, NB));
        geo.int("BOUND", @as(c_int, 0));
        geo.int("MSG", @as(c_int, 0));
        geo.int("TREE", @as(c_int, 0));
        geo.int("ONE_TG", @as(c_int, 1));
        return geo;
    }

    pub fn prepare(self: *MidI8, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const s = shape.rows;
        const op = try host.uniform(a, rng, s * D, -2, 2, .bfloat16);
        const state = try host.uniform(a, rng, (KT - 1) * (OFF + 2 * D), -1, 1, .float32);
        const aw = try host.uniform(a, rng, D * KT, -0.3, 0.3, .bfloat16);
        const hin = try host.uniform(a, rng, s * D, -2, 2, .bfloat16);
        const normed = try host.uniform(a, rng, s * D, -1, 1, .float32);
        const blk = try host.uniform(a, rng, s * NB * D, -1, 1, .float32);
        const qy = try host.uniform(a, rng, D, -0.02, 0.02, .float32);
        const pn = try host.uniform(a, rng, D, 0.9, 1.1, .bfloat16);
        // Through the weight, not the stream: the conv would carry a planted row into whole rows of NaN, and a group
        // must hold a NaN beside finite values to show the amax rule.
        if (fill == .nonfinite) for ([_]usize{ D / 3, D / 2, D - 1 }, [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |i, v| {
            pn[i] = v;
        };
        const rig = &self.rig;
        rig.reset();
        const h = try rig.input(.bfloat16, &.{ 1, ci(s), D }, hin);
        self.base_args = .{
            try rig.input(.bfloat16, &.{ 1, ci(s), D }, op),
            try rig.input(.float32, &.{ 1, KT - 1, OFF + 2 * D }, state),
            try rig.input(.bfloat16, &.{ D, KT, 1 }, aw),
            h,
            try rig.input(.float32, &.{ 1, ci(s), D }, normed),
            try rig.input(.float32, &.{ 1, ci(s), NB, D }, blk),
            try rig.input(.float32, &.{D}, qy),
            try rig.input(.bfloat16, &.{D}, pn),
            h,
            try rig.input(.float32, &.{2}, &[_]f64{ MID_SCALE, EPS }),
            try rig.input(.int32, &.{1}, &[_]f64{0}),
        };
        self.args = self.base_args;
        if (self.planted) {
            const pw = try a.dupe(f64, pn);
            pw[7] *= 2;
            self.args[7] = try rig.input(.bfloat16, &.{D}, pw);
        }
        return true;
    }

    pub fn run(self: *MidI8) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const MidI8) usize {
        return self.shape.rows * (4 * D + D / GU);
    }

    pub fn reference(_: *const MidI8, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnRule;
    }

    /// Main's `mid` on the true inputs: RES, X, X32.
    fn mainBytes(self: *MidI8) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const geo = self.geometry(self.shape).?;
        var buf: [20]KTArg = undefined;
        const o = try kernels.launchGrid(&g, &kernels.mid_kernel, &self.base_args, 5, outsOf(5, &geo), geo.grid, geo.tg, targsOf(&geo, &buf));
        return self.rig.bytesOf(&.{ o[0], o[1], o[2] });
    }

    /// The rule: RES, X and X32 are main's `mid`'s bytes; X's copy is `groupRule`'s.
    pub fn check(self: *MidI8, at: spec.Gate) !?[]const u8 {
        const al = self.rig.a;
        const out = try al.dupe(u8, self.rig.outputBytes());
        defer al.free(out);
        const s = self.shape.rows;
        const head = s * D * (4 + 2 + 4);
        const base = try self.mainBytes();
        if (base.len != head or !std.mem.eql(u8, out[0..head], base)) return fmtMsg(&self.msg, "RES, X and X32 are not main's mid's bytes", .{});
        return groupRule(&self.msg, at, out[s * D * 4 ..][0 .. s * D * 2], out[head..][0 .. s * D], out[head + s * D ..], s);
    }

    /// The shipped kernel (`experts_i8.mid_kernel`) as `kernels.midAt` launches it.
    fn wrapper(self: *MidI8) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const geo = self.geometry(self.shape).?;
        var buf: [20]KTArg = undefined;
        const o = try kernels.launchGrid(&g, &experts_i8.mid_kernel, &self.args, 7, outsOf(7, &geo), geo.grid, geo.tg, targsOf(&geo, &buf));
        return self.rig.bytesOf(&.{ o[0], o[1], o[2], o[5], o[6] });
    }
};

const mid_i8_spec: spec.Spec = .{
    .name = "inkling2 mid_i8 bf16 (a first pass's MLP input and its int8 copy; NAX)",
    .accum = .none,
    .depth = none,
    .out = .i8,
    .nan = .{ .stated = "main's RES, X and X32; a 128-group's scale is its amax over 127, NaN with a NaN in the group; codes exist for finite groups only" },
    .nax = true,
    .served = &.{ .{ .rows = 64, .n = 1, .k = D }, .{ .rows = 200, .n = 1, .k = D } },
    .known = amax_drops_nan,
};

// ── norm_row_i8 ──

/// norm's sums at TG 768 over one stream, then each 32-value amax of X.
const norm_i8_launch = metal.Launch{ .name = "msv_inkling2_norm_row_i8", .inputs = kernels.norm_ins, .outputs = &.{ "X", "SCORES", "XQ", "XS" }, .source = source("plugins/inkling2/kernels/norm.metal") ++ source("plugins/inkling2/kernels/norm_i8.metal") ++ i8_tail, .tg_bytes = 4 * (24 + 1) + (D / 32) * 4, .adapts = true, .offline = false, .min_gen = 17 };

/// The row norm over a later pass's MLP input (ROW 1, one stream, no router) with an int8 copy of X in 128-groups: rows
/// x 1 x D, `contract.zig`'s norm inputs. X must be main's `norm_row`'s bytes, its copy by the rule (`groupRule`). The
/// planted control reads a weight main's norm does not.
const NormI8 = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &norm_i8_launch,
    arena: std.heap.ArenaAllocator,
    /// The registered norm's test, for its inputs.
    src: NormSrc1,
    planted: bool,
    shape: Shape = undefined,
    args: [6]mlx.mlx_array = undefined,
    /// `args` with the true weight: what main's `norm_row` reads.
    base_args: [6]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    fn init(a: std.mem.Allocator, planted: bool) NormI8 {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .src = .{ .rig = metal.Rig.init(a), .arena = .init(a) }, .planted = planted };
    }

    pub fn deinit(self: *NormI8) void {
        self.src.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const NormI8, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n != 1 or shape.k != D) return null;
        const tg = kernels.streamGroup(D) orelse return null;
        if (@divTrunc(@as(c_int, D), tg) > kernels.row_elems) return null;
        const s = ci(shape.rows);
        var geo = metal.Geometry{ .grid = .{ tg, s, 1 }, .tg = .{ tg, 1, 1 } };
        geo.out(&.{ 1, s, D }, .bfloat16);
        geo.out(&.{1}, .float32);
        geo.out(&.{ s, D }, .int8);
        geo.out(&.{ s, D / GU }, .float32);
        geo.unread = 0b10;
        geo.dtype("T", .bfloat16);
        geo.int("TG", tg);
        geo.int("D", @as(c_int, D));
        geo.int("J", @as(c_int, 1));
        geo.int("E", @as(c_int, 0));
        geo.int("ROW", @as(c_int, 1));
        return geo;
    }

    pub fn prepare(self: *NormI8, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        if (!verifyQmmNaxAvailable()) return error.NaxOnly;
        if (!try self.src.prepare(shape, fill, seed)) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const rig = &self.rig;
        rig.reset();
        const y = try rig.input(.float32, &.{ 1, ci(shape.rows), D }, self.src.y);
        const nw = try rig.input(.bfloat16, &.{D}, self.src.nw[0]);
        const eps = try rig.input(.float32, &.{1}, &[_]f64{EPS});
        self.base_args = .{ y, nw, nw, nw, y, eps };
        self.args = self.base_args;
        if (self.planted) {
            const pw = try self.arena.allocator().dupe(f64, self.src.nw[0]);
            pw[7] *= 2;
            const p = try rig.input(.bfloat16, &.{D}, pw);
            self.args = .{ y, p, p, p, y, eps };
        }
        return true;
    }

    pub fn run(self: *NormI8) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const NormI8) usize {
        return self.shape.rows * (2 * D + D / GU);
    }

    pub fn reference(_: *const NormI8, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnRule;
    }

    /// Main's `norm_row` on the true inputs: X.
    fn mainBytes(self: *NormI8) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const geo = self.geometry(self.shape).?;
        var buf: [20]KTArg = undefined;
        const o = try kernels.launchGrid(&g, &kernels.norm_row_kernel, &self.base_args, 2, outsOf(2, &geo), geo.grid, geo.tg, targsOf(&geo, &buf));
        return self.rig.bytesOf(&.{o[0]});
    }

    /// The rule: X is main's `norm_row`'s bytes; its copy is `groupRule`'s.
    pub fn check(self: *NormI8, at: spec.Gate) !?[]const u8 {
        const al = self.rig.a;
        const out = try al.dupe(u8, self.rig.outputBytes());
        defer al.free(out);
        const s = self.shape.rows;
        const head = s * D * 2;
        const base = try self.mainBytes();
        if (base.len != head or !std.mem.eql(u8, out[0..head], base)) return fmtMsg(&self.msg, "X is not main's norm_row's bytes", .{});
        return groupRule(&self.msg, at, out[0..head], out[head..][0 .. s * D], out[head + s * D ..], s);
    }

    /// The shipped wrapper (`experts_i8.normRows`).
    fn wrapper(self: *NormI8) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        var cfg: config.Config = undefined;
        cfg.hidden_size = D;
        const x = self.args;
        const o = (try experts_i8.normRows(&g, .prompt, &cfg, x[5], x[0], x[1], .bfloat16)) orelse return error.TestUnexpectedResult;
        return self.rig.bytesOf(&.{ o[0], o[1], o[2] });
    }
};

const norm_i8_spec: spec.Spec = .{
    .name = "inkling2 norm_row_i8 bf16 (a later pass's MLP input and its int8 copy; NAX)",
    .accum = .none,
    .depth = none,
    .out = .i8,
    .nan = .{ .stated = "main's X; a 128-group's scale is its amax over 127, NaN with a NaN in the group; codes exist for finite groups only" },
    .nax = true,
    .served = &.{ .{ .rows = 64, .n = 1, .k = D }, .{ .rows = 512, .n = 1, .k = D } },
    .known = amax_drops_nan,
};

// ── registration ──

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const gate_up_spec = gateUpSpec("inkling2 i8_gate_up (the experts' int8 SwiGLU epilogue; NAX)");
    const gate_up_coop_spec = gateUpSpec("inkling2 i8_gate_up_coop (the experts' int8 SwiGLU epilogue, one cooperative op a tile; NAX)");
    try set.add(GateUp, .init(a, false, false), gate_up_spec, null);
    try set.add(GateUp, .init(a, true, false), gate_up_coop_spec, null);
    try set.add(PreRq, .init(a, false), pre_rq_spec, null);
    try set.add(NormRq, .init(a, false), norm_rq_spec, null);
    try set.add(GatedRq, .init(a, false), gated_rq_spec, null);
    try set.add(MidI8, .init(a, false), mid_i8_spec, null);
    try set.add(NormI8, .init(a, false), norm_i8_spec, null);

    // The planted controls, last (`checkWrappers` walks the kernels before them): each launch with one fault gate 3
    // must catch.
    const tile_short: []const Shape = &.{.{ .rows = 130, .n = 256, .k = D }};
    try set.add(GateUp, .init(a, false, true), control(gate_up_spec, "control inkling2 i8_gate_up its last tile dropped (its rows never written)", tile_short), .shapes);
    try set.add(GateUp, .init(a, true, true), control(gate_up_coop_spec, "control inkling2 i8_gate_up_coop its last tile dropped (its rows never written)", tile_short), .shapes);
    try set.add(PreRq, .init(a, true), control(pre_rq_spec, "control inkling2 pre_rq with one rotation sign flipped", &.{.{ .rows = 64, .n = 3, .k = D }}), .shapes);
    try set.add(NormRq, .init(a, true), control(norm_rq_spec, "control inkling2 norm_row_rq with one rotation sign flipped", &.{.{ .rows = 64, .n = 3, .k = D }}), .shapes);
    try set.add(GatedRq, .init(a, true), control(gated_rq_spec, "control inkling2 gated_rq with one rotation sign flipped", &.{.{ .rows = 65, .n = 1, .k = ATT }}), .shapes);
    try set.add(MidI8, .init(a, true), control(mid_i8_spec, "control inkling2 mid_i8 reading a post norm weight main's mid does not", &.{.{ .rows = 64, .n = 1, .k = D }}), .shapes);
    try set.add(NormI8, .init(a, true), control(norm_i8_spec, "control inkling2 norm_row_i8 reading a weight main's norm does not", &.{.{ .rows = 64, .n = 1, .k = D }}), .shapes);
}

/// `T`'s declared launch against its shipped wrapper at every served shape.
fn drift(comptime T: type, k: kc.gates.Kernel) !void {
    const p: *T = @ptrCast(@alignCast(k.ctx));
    for (k.spec.served) |shape| {
        try std.testing.expect(try p.prepare(shape, .random, 7));
        try p.run();
        const ours = try p.rig.a.dupe(u8, p.rig.outputBytes());
        defer p.rig.a.free(ours);
        try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
    }
}

/// The drift guard of `register`'s kernels, from the first (`items` starts there): each declared launch's bytes equal
/// the shipped wrapper's. The wrappers run on NAX only.
pub fn checkWrappers(items: []const kc.gates.Kernel) !void {
    if (!verifyQmmNaxAvailable()) return;
    inline for (.{ GateUp, GateUp, PreRq, NormRq, GatedRq, MidI8, NormI8 }, 0..) |T, i| try drift(T, items[i]);
}
