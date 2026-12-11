//! Kernel contract for the two-pass chunked WY-form NAX Gated DeltaNet prefill kernels
//! (`msv_gdn_wy_nax_prep` and `msv_gdn_wy_nax_scan`): exact float64 reference over the
//! chunked WY recurrence, planted control dropping the chunk decay, and byte-for-byte
//! drift guard against `wy_nax.gdnWyNax`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../testing/kernel_contract/root.zig");
const naxAvailable = @import("../../../mlx/device.zig").naxAvailable;
const wy = @import("wy_nax.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

const HK: usize = 16;
const HV: usize = 32;
const DK: usize = 128;
const DV: usize = 128;
const C: usize = @intCast(wy.GDN_WY_CHUNK);

const prep_launch: metal.Launch = .{
    .name = "msv_gdn_wy_nax_prep",
    .inputs = &.{ "q", "k", "g", "beta", "T_arr" },
    .outputs = &.{ "M", "P", "G_out" },
    .source = wy.GDN_WY_NAX_PREP_SOURCE,
    .header = wy.GDN_WY_NAX_HEADER,
    .tg_bytes = wy.GDN_WY_PREP_TG_BYTES,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

const scan_launch: metal.Launch = .{
    .name = "msv_gdn_wy_nax_scan",
    .inputs = &.{ "q", "k", "v", "beta", "M", "P", "G_in", "state_in", "T_arr" },
    .outputs = &.{ "y", "state_out" },
    .source = wy.GDN_WY_NAX_SCAN_SOURCE,
    .header = wy.GDN_WY_NAX_HEADER,
    .tg_bytes = wy.GDN_WY_SCAN_TG_BYTES,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

// Planted control: omits the per-chunk state decay `ct_S[e] *= gl`, so gate `.shapes` must fail.
const scan_bad_source: [:0]const u8 = blk: {
    const src = wy.GDN_WY_NAX_SCAN_SOURCE;
    const needle = "for (ushort e = 0; e < ct_S.get_capacity(); ++e) ct_S[e] *= gl;";
    const repl = "for (ushort e = 0; e < ct_S.get_capacity(); ++e) ct_S[e] *= 1.0f;";
    const idx = std.mem.indexOf(u8, src, needle) orelse @compileError("needle missing in gdn_wy_nax_scan.metal");
    break :blk src[0..idx] ++ repl ++ src[idx + needle.len ..];
};

const scan_bad_launch: metal.Launch = .{
    .name = "msv_gdn_wy_nax_scan_bad_decay",
    .inputs = &.{ "q", "k", "v", "beta", "M", "P", "G_in", "state_in", "T_arr" },
    .outputs = &.{ "y", "state_out" },
    .source = scan_bad_source,
    .header = wy.GDN_WY_NAX_HEADER,
    .tg_bytes = wy.GDN_WY_SCAN_TG_BYTES,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

const Mode = enum { prep_g, scan_y, scan_state };

/// Contract fixture covering both `gdn_wy_nax_prep` (verified via G_out + host WY matrices)
/// and `gdn_wy_nax_scan` (verified on `y` and `state_out` against the float64 sequential delta rule).
const WyFixture = struct {
    rig: metal.Rig,
    launch_ptr: *const metal.Launch,
    mode: Mode,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    k: []f64 = &.{},
    v: []f64 = &.{},
    g: []f64 = &.{},
    beta: []f64 = &.{},
    st0: []f64 = &.{},
    prep_args: [5]mlx.mlx_array = @splat(.{ .ctx = null }),
    scan_args: [9]mlx.mlx_array = @splat(.{ .ctx = null }),
    t_arr: mlx.mlx_array = .{ .ctx = null },

    fn init(a: std.mem.Allocator, l: *const metal.Launch, mode: Mode) WyFixture {
        return .{ .rig = metal.Rig.init(a), .launch_ptr = l, .mode = mode, .arena = .init(a) };
    }

    pub fn deinit(self: *WyFixture) void {
        self.freeExtra();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn freeExtra(self: *WyFixture) void {
        if (self.t_arr.ctx != null) {
            _ = mlx.mlx_array_free(self.t_arr);
            self.t_arr = .{ .ctx = null };
        }
        for (4..7) |i| if (self.scan_args[i].ctx != null) {
            _ = mlx.mlx_array_free(self.scan_args[i]);
            self.scan_args[i] = .{ .ctx = null };
        };
    }

    pub fn launch(self: *const WyFixture) *const metal.Launch {
        return self.launch_ptr;
    }

    pub fn geometry(self: *const WyFixture, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.n != HV or shape.k != DK) return null;
        const t_len: c_int = @intCast(shape.rows);
        const nc: c_int = @divTrunc(t_len + wy.GDN_WY_CHUNK - 1, wy.GDN_WY_CHUNK);
        if (self.mode == .prep_g) {
            var g = metal.Geometry{
                .grid = .{ nc * wy.GDN_WY_PREP_NSG * 32, HK, 1 },
                .tg = .{ wy.GDN_WY_PREP_NSG * 32, 1, 1 },
            };
            g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK * wy.GDN_WY_CHUNK }, .bfloat16);
            g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK * wy.GDN_WY_CHUNK }, .bfloat16);
            g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK }, .float32);
            g.unread = (1 << 0) | (1 << 1);
            g.int("Hk", HK);
            g.int("Hv", HV);
            return g;
        }
        var g = metal.Geometry{
            .grid = .{ wy.GDN_WY_NS * wy.GDN_WY_SCAN_NSG * 32, HV, 1 },
            .tg = .{ wy.GDN_WY_SCAN_NSG * 32, 1, 1 },
        };
        g.out(&.{ 1, t_len, HV, DV }, .bfloat16);
        g.out(&.{ 1, HV, DV, DK }, .float32);
        g.unread = if (self.mode == .scan_y) (1 << 1) else (1 << 0);
        g.int("Hk", HK);
        g.int("Hv", HV);
        return g;
    }

    fn prepGeometry(t_len: c_int) metal.Geometry {
        const nc: c_int = @divTrunc(t_len + wy.GDN_WY_CHUNK - 1, wy.GDN_WY_CHUNK);
        var g = metal.Geometry{
            .grid = .{ nc * wy.GDN_WY_PREP_NSG * 32, HK, 1 },
            .tg = .{ wy.GDN_WY_PREP_NSG * 32, 1, 1 },
        };
        g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK * wy.GDN_WY_CHUNK }, .bfloat16);
        g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK * wy.GDN_WY_CHUNK }, .bfloat16);
        g.out(&.{ 1, HV, nc, wy.GDN_WY_CHUNK }, .float32);
        g.int("Hk", HK);
        g.int("Hv", HV);
        return g;
    }

    pub fn prepare(self: *WyFixture, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.freeExtra();
        self.rig.reset();
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const T = shape.rows;
        const t_c: c_int = @intCast(T);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        self.q = try a.alloc(f64, T * HK * DK);
        self.k = try a.alloc(f64, T * HK * DK);
        self.v = try a.alloc(f64, T * HV * DV);
        self.g = try a.alloc(f64, T * HV);
        self.beta = try a.alloc(f64, T * HV);
        self.st0 = try a.alloc(f64, HV * DV * DK);

        // Production-scale normalized k/q (`||k|| ~ 1` over Dk=128 -> entries ~0.15) and
        // beta up to 1.5 so `A = beta * exp(dG) * (K K^T)` is non-trivial and `(I+A)^{-1}` is genuinely exercised.
        for (self.q) |*x| x.* = host.round(.bfloat16, .{ .v = (rng.float(f64) * 2.0 - 1.0) * 0.12, .e = 0 }).v;
        for (self.k) |*x| x.* = host.round(.bfloat16, .{ .v = (rng.float(f64) * 2.0 - 1.0) * 0.15, .e = 0 }).v;
        for (self.v) |*x| x.* = host.round(.bfloat16, .{ .v = (rng.float(f64) * 2.0 - 1.0) * 0.25, .e = 0 }).v;
        for (self.g) |*x| x.* = @floatCast(@as(f32, @floatCast(@exp(-rng.float(f64) * 0.08))));
        for (self.beta) |*x| x.* = @floatCast(@as(f32, @floatCast(0.3 + rng.float(f64) * 1.1)));
        for (self.st0) |*x| x.* = @floatCast(@as(f32, @floatCast((rng.float(f64) * 2.0 - 1.0) * 0.05)));

        if (fill == .nonfinite) {
            if (self.mode == .prep_g) {
                self.g[0] = std.math.nan(f64);
            } else {
                self.v[0] = std.math.nan(f64);
            }
        }

        const q_arr = try self.rig.input(.bfloat16, &.{ 1, t_c, HK, DK }, self.q);
        const k_arr = try self.rig.input(.bfloat16, &.{ 1, t_c, HK, DK }, self.k);
        const v_arr = try self.rig.input(.bfloat16, &.{ 1, t_c, HV, DV }, self.v);
        const g_arr = try self.rig.input(.float32, &.{ 1, t_c, HV }, self.g);
        const b_arr = try self.rig.input(.float32, &.{ 1, t_c, HV }, self.beta);
        const st_arr = try self.rig.input(.float32, &.{ 1, HV, DV, DK }, self.st0);
        const t_val = [_]i32{t_c};
        const one = [_]c_int{1};
        self.t_arr = mlx.mlx_array_new_data(&t_val, &one, 1, .int32);
        self.prep_args = .{ q_arr, k_arr, g_arr, b_arr, self.t_arr };

        if (self.mode != .prep_g) {
            // Run prep once into owned arrays feeding scan_args[4..7].
            var prig = metal.Rig.init(self.rig.a);
            defer prig.deinit();
            try prig.launch(&prep_launch, prepGeometry(t_c), &self.prep_args);
            const s = self.rig.stream();
            var m_c = mlx.mlx_array_new();
            var p_c = mlx.mlx_array_new();
            var g_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_copy(&m_c, prig.output(0), s));
            try mlx.check(mlx.mlx_copy(&p_c, prig.output(1), s));
            try mlx.check(mlx.mlx_copy(&g_c, prig.output(2), s));
            try mlx.check(mlx.mlx_array_eval(m_c));
            try mlx.check(mlx.mlx_array_eval(p_c));
            try mlx.check(mlx.mlx_array_eval(g_c));
            self.scan_args = .{ q_arr, k_arr, v_arr, b_arr, m_c, p_c, g_c, st_arr, self.t_arr };
        }
        return true;
    }

    pub fn run(self: *WyFixture) !void {
        const g = self.geometry(self.shape).?;
        if (self.mode == .prep_g) {
            try self.rig.launch(self.launch_ptr, g, &self.prep_args);
        } else {
            try self.rig.launch(self.launch_ptr, g, &self.scan_args);
        }
    }

    pub fn count(self: *const WyFixture) usize {
        const T = self.shape.rows;
        const nc = (T + C - 1) / C;
        return switch (self.mode) {
            .prep_g => HV * nc * C,
            .scan_y => T * HV * DV,
            .scan_state => HV * DV * DK,
        };
    }

    pub fn reference(self: *WyFixture, want: []f64, mag: []f64) !void {
        const T = self.shape.rows;
        const nc = (T + C - 1) / C;
        if (self.mode == .prep_g) {
            for (0..HV) |hv| for (0..nc) |ch| {
                var acc: f64 = 0.0;
                const t0 = ch * C;
                const tt = @min(C, T - t0);
                for (0..C) |r| {
                    if (r < tt) {
                        const gv = self.g[(t0 + r) * HV + hv];
                        acc += if (std.math.isNan(gv)) gv else @log(@max(gv, 1e-30));
                    }
                    const oi = (hv * nc + ch) * C + r;
                    want[oi] = acc;
                    mag[oi] = host.allowance(@abs(acc) * 1e-4 + 1e-4);
                }
            };
            return;
        }
        // Exact float64 sequential delta-rule reference (allowance covers bf16 NAX state quantization).
        var st: [DK]f64 = undefined;
        for (0..HV) |hv| {
            const hk = hv / 2;
            for (0..DV) |dv| {
                const s_base = (hv * DV + dv) * DK;
                @memcpy(&st, self.st0[s_base .. s_base + DK]);
                for (0..T) |t| {
                    const gv = self.g[t * HV + hv];
                    const bv = self.beta[t * HV + hv];
                    const k_row = self.k[(t * HK + hk) * DK ..][0..DK];
                    const q_row = self.q[(t * HK + hk) * DK ..][0..DK];
                    const vv = self.v[(t * HV + hv) * DV + dv];
                    var kv: f64 = 0.0;
                    for (0..DK) |i| {
                        st[i] *= gv;
                        kv += st[i] * k_row[i];
                    }
                    const delta = (vv - kv) * bv;
                    var out: f64 = 0.0;
                    for (0..DK) |i| {
                        st[i] += k_row[i] * delta;
                        out += st[i] * q_row[i];
                    }
                    if (self.mode == .scan_y) {
                        const oi = (t * HV + hv) * DV + dv;
                        want[oi] = out;
                        mag[oi] = host.allowance(0.004 + @abs(out) * 0.02);
                    }
                }
                if (self.mode == .scan_state) {
                    for (0..DK) |i| {
                        want[s_base + i] = st[i];
                        mag[s_base + i] = host.allowance(0.004 + @abs(st[i]) * 0.02);
                    }
                }
            }
        }
    }

    pub fn simulate(self: *WyFixture, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const scratch = try self.rig.a.alloc(f64, out.len);
        defer self.rig.a.free(scratch);
        try self.reference(out, scratch);
        if (acc == .f32) return;
        for (out) |*x| x.* = spec.sumIn(acc, order, &.{x.*});
    }
};

const served_shapes = [_]Shape{
    .{ .rows = 1024, .n = HV, .k = DK },
    .{ .rows = 1085, .n = HV, .k = DK },
};

pub fn register(set: *kc.Set) !void {
    try set.add(WyFixture, .init(set.a, &prep_launch, .prep_g), .{
        .name = "gdn_wy_nax_prep (C=64, NAX; G_out)",
        .nax = true,
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .served = &served_shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "cumulative log-decay sums 64 scalars in f32 via simd_prefix_inclusive_sum" },
    }, null);
    try set.add(WyFixture, .init(set.a, &scan_launch, .scan_y), .{
        .name = "gdn_wy_nax_scan (C=64, NAX; y)",
        .nax = true,
        .accum = .f32,
        .depth = host.depthOne,
        .out = .bf16,
        .served = &served_shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16 output y rounds away f16/bf16 summation differences at this scale" },
    }, null);
    try set.add(WyFixture, .init(set.a, &scan_launch, .scan_state), .{
        .name = "gdn_wy_nax_scan (C=64, NAX; state)",
        .nax = true,
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .served = &served_shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "state_out accumulates bf16-staged NAX products in f32 across chunks" },
    }, null);
    try set.add(WyFixture, .init(set.a, &scan_bad_launch, .scan_state), .{
        .name = "control: gdn_wy_nax_scan dropping chunk decay",
        .nax = true,
        .accum = .f32,
        .depth = host.depthOne,
        .out = .f32,
        .served = &.{.{ .rows = 256, .n = HV, .k = DK }},
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "control targets shapes gate" },
    }, .shapes);
}

test "kernel contract gdn_wy_nax: passes device gates, catches control, and matches gdnWyNax wrapper byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!naxAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var tally = kc.gates.Tally{};
    try kc.gates.runAll(a, set.kernels.items, 0x6D4_0064, &tally);
    try std.testing.expectEqual(@as(usize, 3), tally.passed);
    try std.testing.expectEqual(@as(usize, 1), tally.caught);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());

    // Byte-for-byte wrapper drift guard against wy.gdnWyNax.
    const wy_ov = @import("../../../env.zig").override(.MLX_SERVE_GDN_WY_NAX, "1");
    defer wy_ov.restore();
    var fx = WyFixture.init(a, &scan_launch, .scan_y);
    defer fx.deinit();
    for (served_shapes) |shape| {
        try std.testing.expect(try fx.prepare(shape, .random, 11));
        var g = fx.geometry(shape).?;
        g.unread = 0;
        try fx.rig.launch(&scan_launch, g, &fx.scan_args);
        const s = fx.rig.stream();
        const ours_y_dup = try a.dupe(u8, try fx.rig.bytesOf(&.{fx.rig.output(0)}));
        defer a.free(ours_y_dup);
        const ours_st_dup = try a.dupe(u8, try fx.rig.bytesOf(&.{fx.rig.output(1)}));
        defer a.free(ours_st_dup);
        const got = (try wy.gdnWyNax(s, fx.prep_args[0], fx.prep_args[1], fx.scan_args[2], fx.prep_args[2], fx.prep_args[3], fx.scan_args[7], HK, HV, DK, DV, 1, @intCast(shape.rows), .bfloat16)) orelse return error.WyDeclined;
        defer _ = mlx.mlx_array_free(got.y);
        defer _ = mlx.mlx_array_free(got.state);
        const theirs_y = try fx.rig.bytesOf(&.{got.y});
        try std.testing.expectEqualSlices(u8, theirs_y, ours_y_dup);
        const theirs_st = try fx.rig.bytesOf(&.{got.state});
        try std.testing.expectEqualSlices(u8, theirs_st, ours_st_dup);
    }
}
