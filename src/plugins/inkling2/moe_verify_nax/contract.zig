//! Kernel contracts (Gates 1-5) for Inkling 2's NAX BM=16 grouped verify/batched MoE kernels:
//! `vmoe_group.metal` (fused top-k + BM=16 tile grouping), `vmoe_up_nax.metal` (gate_up + SwiGLU),
//! and `vmoe_down_nax.metal` (down projection) across NVFP4, MXFP4, MXFP8, and Affine 2-8-bit.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const device = @import("../../../mlx/device.zig");
const source = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const Bank = @import("../../../sdk/bases/blocks/moe.zig").Bank;
const QuantMode = @import("../../../sdk/quant/params.zig").QuantMode;
const kernels = @import("../kernels.zig");
const moe_nax = @import("../moe_verify_nax.zig");

const spec = kc.spec;
const host = kc.host;
const metal = kc.metal;
const Shape = spec.Shape;

fn inputFromArray(rig: *metal.Rig, arr: mlx.mlx_array) !mlx.mlx_array {
    const raw = try rig.bytesOf(&.{arr});
    const sh = mlx.getShape(arr);
    const dt = mlx.mlx_array_dtype(arr);
    return rig.inputRaw(dt, sh, raw);
}

const vmoe_group_launch = metal.Launch{
    .name = "msv_inkling2_vmoe_group",
    .inputs = &.{ "SC", "RB", "PR" },
    .outputs = &.{ "IDX", "WTS", "TEXP", "TCNT", "TPICK" },
    .source = source("plugins/inkling2/kernels/vmoe_group.metal"),
    .tg_bytes = 8256,
    .m1 = 1024,
    .m2 = 1024,
};

const vmoe_up_nax_launch = metal.Launch{
    .name = "msv_inkling2_vmoe_up_nax",
    .inputs = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" },
    .outputs = &.{"ACT"},
    .source = source("plugins/inkling2/kernels/vmoe_up_nax.metal"),
    .header = moe_nax.vmoe_header,
    .tg_bytes = 11648,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

const vmoe_down_nax_launch = metal.Launch{
    .name = "msv_inkling2_vmoe_down_nax",
    .inputs = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" },
    .outputs = &.{"DN"},
    .source = source("plugins/inkling2/kernels/vmoe_down_nax.metal"),
    .header = moe_nax.vmoe_header,
    .tg_bytes = 11648,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

/// `vmoe_group`: rows = S, n = E (32..128), k = top_k (8).
const VmoeGroup = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &vmoe_group_launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    k_norm: usize = 0,
    sc: []f64 = &.{},
    rb: []f64 = &.{},
    scale: f64 = 8.0,
    args: [3]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    fn initCal(a: std.mem.Allocator, k_norm: usize) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .k_norm = k_norm };
    }

    fn normK(self: *const Self) usize {
        return if (self.k_norm > 0) self.k_norm else self.shape.k;
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const s: c_int = @intCast(shape.rows);
        const e: c_int = @intCast(shape.n);
        const k: c_int = @intCast(shape.k);
        if (s < 2 or s > moe_nax.max_verify_rows or e == 0 or e > 128 or @rem(e, 32) != 0 or k == 0 or k > 16) return null;
        const n = s * k;
        if (n > moe_nax.max_picks) return null;
        const max_tiles = moe_nax.maxTilesFor(n, @intCast(e));
        const rpar: c_int = @min(s, @divTrunc(512, e));
        const tg: c_int = rpar * e;
        const maxn: c_int = if (n <= 64) 64 else if (n <= 256) 256 else if (n <= 512) 512 else moe_nax.max_picks;
        var g = metal.Geometry{ .grid = .{ tg, 1, 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ 1, s, k }, .uint32);
        g.out(&.{ 1, s, k }, .float32);
        g.out(&.{max_tiles}, .uint32);
        g.out(&.{max_tiles}, .uint32);
        g.out(&.{max_tiles * moe_nax.tile_bm}, .uint32);
        g.unread = 1 << 4; // trailing unused pick slots beyond TCNT[tile] are unread by design
        g.int("E", e);
        g.int("KSEL", k);
        const kn: c_int = if (self.k_norm > 0) @intCast(self.k_norm) else k;
        g.int("KNORM", kn);
        g.int("KRANK", @max(k, kn));
        g.int("MAXN", maxn);
        g.int("TG", tg);
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.sc = try a.alloc(f64, shape.rows * shape.n);
        self.rb = try a.alloc(f64, shape.n);
        for (self.sc) |*v| v.* = spec.roundTo(.f32, (rng.float(f64) * 2.0 - 1.0) * 2.0);
        for (self.rb) |*v| v.* = spec.roundTo(.f32, (rng.float(f64) * 2.0 - 1.0) * 0.2);
        if (fill == .nonfinite) self.sc[0] = std.math.nan(f64);
        self.rig.reset();
        self.args = .{
            try self.rig.input(.float32, &.{ @intCast(shape.rows), @intCast(shape.n) }, self.sc),
            try self.rig.input(.float32, &.{@intCast(shape.n)}, self.rb),
            try self.rig.input(.float32, &.{1}, &.{self.scale}),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Self) usize {
        return self.shape.rows * self.shape.k;
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        const s = self.shape.rows;
        const e = self.shape.n;
        const k = self.shape.k;
        const k_norm = self.normK();
        const k_rank = @max(k, k_norm);
        for (0..s) |r| {
            var keys: [128]f64 = undefined;
            var sigs: [128]f64 = undefined;
            for (0..e) |j| {
                sigs[j] = 1.0 / (1.0 + @exp(-self.sc[r * e + j]));
                keys[j] = sigs[j] + self.rb[j];
            }
            var raw_top: [16]f64 = @splat(0.0);
            for (0..e) |j| {
                const mine = keys[j];
                if (std.math.isNan(mine)) continue;
                var rank: usize = 0;
                for (0..e) |f| {
                    if (keys[f] > mine or (keys[f] == mine and f < j)) rank += 1;
                }
                if (rank < k_rank) raw_top[rank] = sigs[j];
            }
            var tot: f64 = 0.0;
            for (0..k_norm) |j| tot += raw_top[j];
            for (0..k) |j| {
                const w = raw_top[j] / (tot + 1e-20) * self.scale;
                want[r * k + j] = w;
                mag[r * k + j] = @abs(w);
            }
        }
    }

    pub fn check(self: *Self, gate: kc.gates.Gate) !?[]const u8 {
        const n = self.count();
        const got_w = mlx.mlx_array_data_float32(self.rig.output(1)).?[0..n];
        if (gate == .nonfinite) {
            for (got_w) |v| if (std.math.isNan(v)) return "unexpected NaN weight";
            return null;
        }
        const want = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(want);
        const mag = try self.rig.a.alloc(f64, n);
        defer self.rig.a.free(mag);
        try self.reference(want, mag);
        for (got_w, want, 0..) |g, w, i| {
            if (@abs(@as(f64, g) - w) > 1e-4) {
                return std.fmt.bufPrint(&self.msg, "weight[{d}] got={d:.6} want={d:.6}", .{ i, g, w }) catch "weight mismatch";
            }
        }
        return null;
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const out = try moe_nax.topKGroup16Calibrated(&g, self.args[0], self.args[1], self.args[2], @intCast(self.shape.k), @intCast(self.normK()), @intCast(self.shape.n));
        return self.rig.bytesOf(&.{ out[0], out[1], out[2], out[3] });
    }
};

/// Shared contract harness for `vmoe_up_nax` (is_up=true) and `vmoe_down_nax` (is_up=false).
/// Shape: rows = S (verify rows), n = out_dim (I for up, D for down), k = in_dim (K for up, I for down).
const VmoeNax = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    is_up: bool,
    fmt: c_int,
    mode: QuantMode,
    bits: u32,
    gs: u32,
    scaled: bool,
    shape: Shape = undefined,
    num_experts: u32 = 32,
    top_k: c_int = 8,
    max_tiles: c_int = 0,
    x_arr: mlx.mlx_array = .{},
    bank: Bank = undefined,
    gu_sc: mlx.mlx_array = .{},
    caps: mlx.mlx_array = .{},
    grp: [3]mlx.mlx_array = .{ .{}, .{}, .{} },
    sel: mlx.mlx_array = .{},
    up_args: [9]mlx.mlx_array = undefined,
    dn_args: [7]mlx.mlx_array = undefined,
    ref_vals: []f64 = &.{},
    msg: [256]u8 = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator, is_up: bool, fmt: c_int, mode: QuantMode, bits: u32, gs: u32, scaled: bool) Self {
        return .{
            .rig = metal.Rig.init(a),
            .launch = if (is_up) &vmoe_up_nax_launch else &vmoe_down_nax_launch,
            .arena = .init(a),
            .is_up = is_up,
            .fmt = fmt,
            .mode = mode,
            .bits = bits,
            .gs = gs,
            .scaled = scaled,
        };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const s: c_int = @intCast(shape.rows);
        const n_out: c_int = @intCast(shape.n);
        const k_in: c_int = @intCast(shape.k);
        if (s < 2 or s > moe_nax.max_verify_rows) return null;
        if (@rem(n_out, 64) != 0 or @rem(k_in, 64) != 0) return null;
        if (@rem(k_in, @as(c_int, @intCast(self.gs))) != 0) return null;
        const picks = s * self.top_k;
        if (picks > moe_nax.max_picks) return null;
        const mt = moe_nax.maxTilesFor(picks, self.num_experts);
        const bits_arg: c_int = if (self.fmt == 3) @intCast(self.bits) else 4;
        if (self.is_up) {
            var g = metal.Geometry{ .grid = .{ 128 * @divExact(n_out, 32), mt, 1 }, .tg = .{ 128, 1, 1 } };
            g.out(&.{ picks, 1, n_out }, .bfloat16);
            g.dtype("T", .bfloat16);
            g.dtype("S", .bfloat16);
            g.int("K", k_in);
            g.int("I", n_out);
            g.int("GS", self.gs);
            g.int("FMT", self.fmt);
            g.int("BITS", bits_arg);
            g.int("SCALED", @intFromBool(self.scaled));
            g.int("KSEL", self.top_k);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 128 * @divExact(n_out, 64), mt, 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ picks, 1, n_out }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.dtype("S", .bfloat16);
        g.int("I", k_in);
        g.int("D", n_out);
        g.int("GS", self.gs);
        g.int("FMT", self.fmt);
        g.int("BITS", bits_arg);
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const s: c_int = @intCast(shape.rows);
        const n_out: c_int = @intCast(shape.n);
        const k_in: c_int = @intCast(shape.k);
        const picks: c_int = s * self.top_k;
        self.max_tiles = moe_nax.maxTilesFor(picks, self.num_experts);

        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();

        const x_elems: usize = @intCast((if (self.is_up) s else picks) * k_in);
        const x_buf = try a.alloc(f64, x_elems);
        for (x_buf) |*v| v.* = spec.roundTo(.bf16, (rng.float(f64) * 2.0 - 1.0) * 0.5);
        if (fill == .nonfinite) x_buf[0] = std.math.nan(f64);
        self.x_arr = if (self.is_up)
            try self.rig.input(.bfloat16, &.{ 1, s, k_in }, x_buf)
        else
            try self.rig.input(.bfloat16, &.{ picks, 1, k_in }, x_buf);

        const w_rows: c_int = if (self.is_up) 2 * n_out else n_out;
        const w_elems: usize = @intCast(@as(i64, self.num_experts) * @as(i64, w_rows) * @as(i64, k_in));
        const w_f = try a.alloc(f32, w_elems);
        for (w_f) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.35;
        const w_raw = try g.astype(try g.fromSlice(f32, w_f, &.{ @intCast(self.num_experts), w_rows, k_in }), .bfloat16);
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        const qmode: [*:0]const u8 = switch (self.mode) {
            .nvfp4 => "nvfp4",
            .mxfp4 => "mxfp4",
            .mxfp8 => "mxfp8",
            else => "affine",
        };
        try mlx.check(mlx.mlx_quantize(&parts, w_raw, mlx.mlx_optional_int.some(@intCast(self.gs)), mlx.mlx_optional_int.some(@intCast(self.bits)), qmode, .{}, g.s));
        var wq_tmp = mlx.mlx_array_new();
        var ws_tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wq_tmp);
        defer _ = mlx.mlx_array_free(ws_tmp);
        try mlx.check(mlx.mlx_vector_array_get(&wq_tmp, parts, 0));
        try mlx.check(mlx.mlx_vector_array_get(&ws_tmp, parts, 1));
        const wq = try inputFromArray(&self.rig, wq_tmp);
        const ws = try inputFromArray(&self.rig, ws_tmp);
        var wb = ws;
        var has_wb = false;
        if (self.mode == .affine) {
            var wb_tmp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wb_tmp);
            try mlx.check(mlx.mlx_vector_array_get(&wb_tmp, parts, 2));
            wb = try inputFromArray(&self.rig, wb_tmp);
            has_wb = true;
        }
        self.bank = .{
            .w = wq,
            .s = ws,
            .b = if (has_wb) wb else .{},
            .qp = .{ .bits = self.bits, .group_size = self.gs, .mode = self.mode },
        };

        const sc_buf = try a.alloc(f32, @intCast(@as(i64, s) * @as(i64, self.num_experts)));
        for (sc_buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
        const sc_arr = try g.fromSlice(f32, sc_buf, &.{ s, @intCast(self.num_experts) });
        const rb_arr = try g.zeros(&.{@intCast(self.num_experts)}, .float32);
        const rs_arr = try g.fromSlice(f32, &.{8.0}, &.{1});
        const tkg = try moe_nax.topKGroup16(&g, sc_arr, rb_arr, rs_arr, self.top_k, self.num_experts);
        self.sel = try inputFromArray(&self.rig, try g.reshape(tkg[0], &.{picks}));
        for (0..3) |i| self.grp[i] = try inputFromArray(&self.rig, tkg[2 + i]);

        const caps_f = [_]f64{ 0.25, 4.0, 0.04, 25.0 };
        self.caps = try self.rig.input(.float32, &.{4}, &caps_f);
        const gsc_buf = try a.alloc(f64, self.num_experts);
        for (gsc_buf) |*v| v.* = spec.roundTo(.f32, 0.2 + rng.float(f64) * 0.3);
        self.gu_sc = if (self.scaled) try self.rig.input(.float32, &.{@intCast(self.num_experts)}, gsc_buf) else self.caps;

        const ref_out = if (self.is_up) blk: {
            const rids = try a.alloc(i32, @intCast(picks));
            for (0..@intCast(picks)) |i| rids[i] = @intCast(i / @as(usize, @intCast(self.top_k)));
            const x_rep = try g.reshape(try g.take(try g.reshape(self.x_arr, &.{ s, k_in }), try g.fromSlice(i32, rids, &.{picks}), 0), &.{ picks, 1, k_in });
            const gu = try @import("../layers.zig").gather(&g, x_rep, &self.bank, self.sel, false);
            break :blk try kernels.activation(&g, gu, self.sel, self.gu_sc, self.caps, self.scaled);
        } else try @import("../layers.zig").gather(&g, self.x_arr, &self.bank, self.sel, false);
        const ref_f = try g.astype(ref_out, .float32);
        try ops.eval(ref_f);
        const rd = mlx.mlx_array_data_float32(ref_f).?;
        const total: usize = @intCast(picks * n_out);
        self.ref_vals = try a.alloc(f64, total);
        for (0..total) |i| self.ref_vals[i] = rd[i];

        if (self.is_up) {
            self.up_args = .{ self.x_arr, wq, ws, wb, self.grp[0], self.grp[1], self.grp[2], self.gu_sc, self.caps };
        } else {
            self.dn_args = .{ self.x_arr, wq, ws, wb, self.grp[0], self.grp[1], self.grp[2] };
        }
        return true;
    }

    pub fn run(self: *Self) !void {
        if (self.is_up) {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.up_args);
        } else {
            try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.dn_args);
        }
    }

    pub fn count(self: *const Self) usize {
        return self.shape.rows * @as(usize, @intCast(self.top_k)) * self.shape.n;
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        for (want, mag, self.ref_vals) |*w, *m, v| {
            w.* = v;
            m.* = @abs(v);
        }
    }

    pub fn check(self: *Self, gate: kc.gates.Gate) !?[]const u8 {
        const bytes = self.rig.outputBytes();
        const total = self.count();
        if (gate == .nonfinite) {
            for (0..total) |i| if (std.math.isNan(spec.read(.bf16, bytes, i))) return null;
            return "planted NaN did not propagate";
        }
        var sum_sq_err: f64 = 0;
        var sum_sq_ref: f64 = 0;
        var max_diff: f64 = 0;
        var max_ref: f64 = 0;
        for (0..total) |i| {
            const g = spec.read(.bf16, bytes, i);
            const r = self.ref_vals[i];
            if (std.math.isNan(g)) return "unexpected NaN";
            const d = g - r;
            max_diff = @max(max_diff, @abs(d));
            max_ref = @max(max_ref, @abs(r));
            sum_sq_err += d * d;
            sum_sq_ref += r * r;
        }
        const rel = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        if (rel >= 1e-2 or max_diff > 0.03 * max_ref + 3e-2) {
            return std.fmt.bufPrint(&self.msg, "rel_l2={e:.3} max_diff={d:.4} max_ref={d:.3}", .{ rel, max_diff, max_ref }) catch "parity fail";
        }
        return null;
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const s: c_int = @intCast(self.shape.rows);
        const n_out: c_int = @intCast(self.shape.n);
        const k_in: c_int = @intCast(self.shape.k);
        const picks: c_int = s * self.top_k;
        const out = if (self.is_up)
            try moe_nax.upNax(&g, self.x_arr, &self.bank, self.gu_sc, self.caps, self.grp, picks, n_out, k_in, self.top_k, self.fmt, self.scaled)
        else
            try moe_nax.downNax(&g, self.x_arr, &self.bank, self.grp, picks, k_in, n_out, self.fmt);
        return self.rig.bytesOf(&.{out});
    }
};

pub fn register(set: *kc.Set) !void {
    try set.add(VmoeGroup, .init(set.a), .{
        .name = "inkling2 vmoe_group (BM=16 routing + tile pack)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN router score is excluded from top-k selection; remaining weights stay finite" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &.{ .{ .rows = 8, .n = 32, .k = 8 }, .{ .rows = 48, .n = 128, .k = 8 }, .{ .rows = 96, .n = 128, .k = 8 } },
    }, null);
    try set.add(VmoeGroup, .initCal(set.a, 8), .{
        .name = "inkling2 vmoe_group calibrated (k=4,12 / k_norm=8)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN router score is excluded from top-k selection; remaining weights stay finite" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &.{ .{ .rows = 8, .n = 32, .k = 4 }, .{ .rows = 8, .n = 32, .k = 12 } },
    }, null);

    const nax_served = [_]Shape{ .{ .rows = 8, .n = 128, .k = 256 }, .{ .rows = 32, .n = 128, .k = 256 } };
    inline for (.{
        .{ 0, QuantMode.nvfp4, 4, 16, true, "nvfp4" },
        .{ 1, QuantMode.mxfp4, 4, 32, false, "mxfp4" },
        .{ 2, QuantMode.mxfp8, 8, 32, false, "mxfp8" },
        .{ 3, QuantMode.affine, 2, 64, false, "affine q2 g64" },
        .{ 3, QuantMode.affine, 3, 64, false, "affine q3 g64" },
        .{ 3, QuantMode.affine, 4, 32, false, "affine q4 g32" },
        .{ 3, QuantMode.affine, 5, 64, false, "affine q5 g64" },
        .{ 3, QuantMode.affine, 6, 64, false, "affine q6 g64" },
        .{ 3, QuantMode.affine, 8, 64, false, "affine q8 g64" },
        .{ 3, QuantMode.affine, 4, 128, false, "affine q4 g128" },
    }) |c| {
        try set.add(VmoeNax, .init(set.a, true, c[0], c[1], c[2], c[3], c[4]), .{
            .name = "inkling2 vmoe_up_nax bf16 (" ++ c[5] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = .bf16,
            .nan = .{ .stated = "planted NaN propagates through tile activation outputs" },
            .nax = true,
            .tiles = .{ .{}, .{}, .{} },
            .served = &nax_served,
        }, null);
        try set.add(VmoeNax, .init(set.a, false, c[0], c[1], c[2], c[3], false), .{
            .name = "inkling2 vmoe_down_nax bf16 (" ++ c[5] ++ ")",
            .accum = .none,
            .depth = host.depthOne,
            .out = .bf16,
            .nan = .{ .stated = "planted NaN propagates through down projection outputs" },
            .nax = true,
            .tiles = .{ .{}, .{}, .{} },
            .served = &nax_served,
        }, null);
    }
}

// ── tests ──

test "kernel contract inkling2 moe_verify_nax: each declared launch matches its shipped wrapper byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    for (set.kernels.items) |k| {
        if (std.mem.indexOf(u8, k.spec.name, "vmoe_group") != null) {
            const p: *VmoeGroup = @ptrCast(@alignCast(k.ctx));
            const shape = k.spec.served[0];
            try std.testing.expect(try p.prepare(shape, .random, 11));
            try p.run();
            const ours = try a.dupe(u8, try p.rig.bytesOf(&.{ p.rig.output(0), p.rig.output(1), p.rig.output(2), p.rig.output(3) }));
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        } else {
            const p: *VmoeNax = @ptrCast(@alignCast(k.ctx));
            const shape = k.spec.served[0];
            try std.testing.expect(try p.prepare(shape, .random, 13));
            try p.run();
            const ours = try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
}

test "kernel contract inkling2 moe_verify_nax: gates 1-4" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}
