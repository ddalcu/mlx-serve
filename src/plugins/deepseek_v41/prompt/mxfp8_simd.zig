//! M3+ (`gen >= 15`, `!nax`) `simdgroup_matrix` MXFP8 linear, grouped-transpose `wo_a` GEMM,
//! and packed `[L, 2*HC + D]` `(gate, value)` sequence-parallel Engram kernels.

const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kernels_mod = @import("../../../mlx/kernels.zig");
const kernelSource = kernels_mod.source;
const fp4 = @import("../../../sdk/quant/fp4.zig");

const A = mlx.mlx_array;

pub const header = "#include <metal_simdgroup_matrix>\n" ++ fp4.SCALE_HEADER;
pub const gemm_source = kernelSource("plugins/deepseek_v41/kernels/mxfp8_gemm_simd.metal");
pub const gemm_ins = [_][*:0]const u8{ "x", "w", "scales", "params" };

pub const engram_gv_source = kernelSource("plugins/deepseek_v41/kernels/engram_gv_simd.metal") ++ kernels_mod.tg1024_tail;
pub const engram_gv_ins = [_][*:0]const u8{ "x", "kv", "qk", "cst", "params" };
pub const engram_add_gv_source = kernelSource("plugins/deepseek_v41/kernels/engram_add_gv_simd.metal");
pub const engram_add_gv_ins = [_][*:0]const u8{ "x", "gv", "params" };

pub const Kernels = struct {
    gemm: mlx.mlx_fast_metal_kernel,
    engram_gv: mlx.mlx_fast_metal_kernel,
    engram_add_gv: mlx.mlx_fast_metal_kernel,

    pub fn init() !Kernels {
        const gemm = try d.buildKernel("dsv41_mxfp8_gemm_simd", &gemm_ins, &.{"y"}, gemm_source, header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(gemm);
        const egv = try d.buildKernel("dsv41_engram_gv_simd", &engram_gv_ins, &.{"gv"}, engram_gv_source, kernels_mod.tg1024_header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(egv);
        const eagv = try d.buildKernel("dsv41_engram_add_gv_simd", &engram_add_gv_ins, &.{"y"}, engram_add_gv_source, "");
        return .{ .gemm = gemm, .engram_gv = egv, .engram_add_gv = eagv };
    }

    pub fn deinit(self: Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.gemm);
        _ = mlx.mlx_fast_metal_kernel_free(self.engram_gv);
        _ = mlx.mlx_fast_metal_kernel_free(self.engram_add_gv);
    }
};

pub fn available() bool {
    return !device.naxAvailable() and device.deviceGeneration().gen >= 15;
}

fn isRowContig2D(arr: A, d0: c_int, d1: c_int) bool {
    const sh = mlx.getShape(arr);
    if (sh.len != 2 or sh[0] != d0 or sh[1] != d1) return false;
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    return st[1] == 1 and st[0] == @as(usize, @intCast(d1));
}

fn isRowContig3D(arr: A, d0: c_int, d1: c_int, d2: c_int) bool {
    const sh = mlx.getShape(arr);
    if (sh.len != 3 or sh[0] != d0 or sh[1] != d1 or sh[2] != d2) return false;
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    return st[2] == 1 and st[1] == @as(usize, @intCast(d2)) and st[0] == @as(usize, @intCast(d1)) * @as(usize, @intCast(d2));
}

fn dispatch(sc: *d.Scope, kernels: Kernels, x_contig: A, w: A, s: A, m_rows: c_int, n_cols: c_int, k_cols: c_int, groups: c_int) !A {
    const params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ m_rows, n_cols, k_cols, groups }, &[_]c_int{4}, 1, .int32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m_rows, groups * n_cols }, 2, .bfloat16));
    const tiles_n = @divTrunc(n_cols + 63, 64);
    const tiles_m = @divTrunc(m_rows + 63, 64);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tiles_n * 128, tiles_m, groups));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));

    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x_contig, w, s, params }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernels.gemm, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}

pub fn linear(sc: *d.Scope, kernels: Kernels, l: *const d.Lin, x: A) !?A {
    if (l.ext != null or l.b.ctx != null or l.s.ctx == null) return null;
    if (l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return null;

    const xs = mlx.getShape(x);
    const ws = mlx.getShape(l.w);
    const ss = mlx.getShape(l.s);
    if (xs.len != 2 or ws.len != 2 or ss.len != 2) return null;
    const m_rows = xs[0];
    const k_cols = xs[1];
    const n_cols = ws[0];
    if (m_rows < 64 or n_cols < 32 or k_cols < 32) return null;
    if (@rem(n_cols, 32) != 0 or @rem(k_cols, 32) != 0) return null;
    if (ws[1] * 4 != k_cols or ss[0] != n_cols or ss[1] * 32 != k_cols) return null;
    if (!isRowContig2D(l.w, n_cols, ws[1]) or !isRowContig2D(l.s, n_cols, ss[1])) return null;

    const x_in = if (isRowContig2D(x, m_rows, k_cols)) x else blk: {
        var xc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&xc, x, false, sc.s), &xc);
    };
    return try dispatch(sc, kernels, x_in, l.w, l.s, m_rows, n_cols, k_cols, 1);
}

pub fn groupedWoA(sc: *d.Scope, kernels: Kernels, l: *const d.Lin, ob: A) !?A {
    if (l.ext != null or l.b.ctx != null or l.s.ctx == null) return null;
    if (l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return null;
    if (mlx.mlx_array_dtype(ob) != .bfloat16 or mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return null;

    const os = mlx.getShape(ob);
    const ws = mlx.getShape(l.w);
    const ss = mlx.getShape(l.s);
    if (os.len != 3 or ws.len != 3 or ss.len != 3) return null;
    const groups = os[0];
    const m_rows = os[1];
    const k_cols = os[2];
    const n_cols = ws[1];
    if (groups < 1 or m_rows < 64 or n_cols < 32 or k_cols < 32) return null;
    if (@rem(n_cols, 32) != 0 or @rem(k_cols, 32) != 0) return null;
    if (ws[0] != groups or ws[2] * 4 != k_cols or ss[0] != groups or ss[1] != n_cols or ss[2] * 32 != k_cols) return null;
    if (!isRowContig3D(l.w, groups, n_cols, ws[2]) or !isRowContig3D(l.s, groups, n_cols, ss[2])) return null;

    const ob_in = if (isRowContig3D(ob, groups, m_rows, k_cols)) ob else blk: {
        var oc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&oc, ob, false, sc.s), &oc);
    };
    return try dispatch(sc, kernels, ob_in, l.w, l.s, m_rows, n_cols, k_cols, groups);
}

fn rowReduceThreads(n: usize) c_int {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @intCast(@min(@as(usize, 1024), ((n + 3) / 4 + 31) / 32 * 32));
}

pub fn engramPackGv(sc: *d.Scope, kernels: Kernels, x: A, kv: A, qk: A, cst: A) !?A {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(kv) != .bfloat16 or
        mlx.mlx_array_dtype(qk) != .float32 or mlx.mlx_array_dtype(cst) != .float32) return null;
    const xs = mlx.getShape(x);
    const kvs = mlx.getShape(kv);
    const qks = mlx.getShape(qk);
    if (xs.len != 3 or kvs.len != 2 or qks.len != 2) return null;
    const rows = xs[0];
    const hc = xs[1];
    const d_cols = xs[2];
    if (rows <= 0 or hc <= 0 or hc > 8 or d_cols <= 0 or @rem(d_cols, 4) != 0) return null;
    if (kvs[0] != rows or kvs[1] != (hc + 1) * d_cols or qks[0] != hc or qks[1] != d_cols) return null;

    const x_in = if (isRowContig3D(x, rows, hc, d_cols)) x else blk: {
        var xc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&xc, x, false, sc.s), &xc);
    };
    const kv_in = if (isRowContig2D(kv, rows, (hc + 1) * d_cols)) kv else blk: {
        var kc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&kc, kv, false, sc.s), &kc);
    };
    const qk_in = if (isRowContig2D(qk, hc, d_cols)) qk else blk: {
        var qc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&qc, qk, false, sc.s), &qc);
    };
    const params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ hc, d_cols }, &[_]c_int{2}, 1, .int32));
    const g_stride = 2 * hc + d_cols;
    const tg = rowReduceThreads(@intCast(d_cols));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, g_stride }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, hc, rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));

    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x_in, kv_in, qk_in, cst, params }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernels.engram_gv, iv, cfg, sc.s));
    var gv = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&gv, ov, 0), &gv);
}

pub fn engramApplyGv(sc: *d.Scope, kernels: Kernels, x: A, gv: A) !?A {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(gv) != .bfloat16) return null;
    const xs = mlx.getShape(x);
    const gs = mlx.getShape(gv);
    if (xs.len != 3 or gs.len != 2) return null;
    const rows = xs[0];
    const hc = xs[1];
    const d_cols = xs[2];
    if (rows <= 0 or hc <= 0 or hc > 8 or d_cols <= 0 or @rem(d_cols, 4) != 0) return null;
    const g_stride = 2 * hc + d_cols;
    if (gs[0] != rows or gs[1] != g_stride) return null;

    const x_in = if (isRowContig3D(x, rows, hc, d_cols)) x else blk: {
        var xc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&xc, x, false, sc.s), &xc);
    };
    const gv_in = if (isRowContig2D(gv, rows, g_stride)) gv else blk: {
        var gc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&gc, gv, false, sc.s), &gc);
    };
    const params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ rows, hc, d_cols }, &[_]c_int{3}, 1, .int32));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, hc, d_cols }, 3, .bfloat16));
    const n_vec: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(hc)) * @as(usize, @intCast(@divExact(d_cols, 4)));
    if (n_vec > 0x7FFF_FE00) return null;
    const grid_x: c_int = @intCast(((n_vec + 255) / 256) * 256);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x_in, gv_in, params }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernels.engram_add_gv, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}

// ── kernel contract ──

const kcontract = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const cx = @import("../contract.zig");

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn depthK(s: Shape) usize {
    return s.k;
}

fn depthOne(_: Shape) usize {
    return 1;
}

const gemm_l = metal.Launch{
    .name = "dsv41_mxfp8_gemm_simd",
    .inputs = &gemm_ins,
    .outputs = &.{"y"},
    .source = gemm_source,
    .header = header,
    .tg_bytes = 2 * 64 * 40 * 2,
    .offline = false,
    .min_gen = 15,
};

const engram_gv_l = metal.Launch{
    .name = "dsv41_engram_gv_simd",
    .inputs = &engram_gv_ins,
    .outputs = &.{"gv"},
    .source = engram_gv_source,
    .header = kernels_mod.tg1024_header,
    .tg_bytes = 3 * 32 * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const engram_add_gv_l = metal.Launch{
    .name = "dsv41_engram_add_gv_simd",
    .inputs = &engram_add_gv_ins,
    .outputs = &.{"y"},
    .source = engram_add_gv_source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const int_codes = [_]u8{ 0x00, 0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58 };

fn packBytes(words: []f64, bytes: []const u8) void {
    for (words, 0..) |*w, i| w.* = @floatFromInt(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

fn mxfp8At(words: []const f64, exps: []const f64, r: usize, i: usize, k: usize) f64 {
    const word: u32 = @intFromFloat(words[r * (k / 4) + i / 4]);
    const byte: u8 = @truncate(word >> @intCast(8 * (i % 4)));
    return cx.bf(kcontract.host.e4m3(byte) * std.math.pow(f64, 2, exps[r * (k / 32) + i / 32] - 127));
}

fn fillMxfp8(rng: std.Random, words: []f64, exps: []f64, rows: usize, K: usize, f: Fill, perm: []const usize, scratch: std.mem.Allocator) !void {
    const bytes = try scratch.alloc(u8, rows * K);
    defer scratch.free(bytes);
    switch (f) {
        .random, .nonfinite => {
            for (bytes) |*b| b.* = @as(u8, @intCast(rng.uintLessThan(u32, 2))) << 7 | @as(u8, @intCast(5 + rng.uintLessThan(u32, 5))) << 3 | @as(u8, @intCast(rng.uintLessThan(u32, 8)));
            for (exps) |*e| e.* = @floatFromInt(120 + rng.uintLessThan(u32, 3));
        },
        .stress => {
            const h = K / 2;
            for (0..rows) |r| for (0..h) |i| {
                const c: u8 = if (i < 8) 1 else @intCast(rng.intRangeAtMost(u32, 1, 8));
                bytes[r * K + i] = int_codes[c];
                bytes[r * K + h + perm[i]] = int_codes[c] | 0x80;
            };
            @memset(exps, 127);
        },
    }
    packBytes(words, bytes);
}

fn mirrorRow(rng: std.Random, x: []f64, perm: []const usize) void {
    const h = x.len / 2;
    for (0..h) |i| {
        x[i] = @floatFromInt(rng.intRangeAtMost(i32, 1, 64));
        x[h + perm[i]] = x[i] + @as(f64, if (i < 8) 1 else 0);
    }
}

const Mxfp8GemmSimd = struct {
    pub const Params = struct { groups: usize = 1 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n < 32 or s.k < 32 or s.n % 32 != 0 or s.k % 32 != 0 or p.groups < 1) return null;
        const tiles_n = (s.n + 63) / 64;
        const tiles_m = (s.rows + 63) / 64;
        var g = metal.Geometry{ .grid = .{ ci(tiles_n * 128), ci(tiles_m), ci(p.groups) }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(p.groups * s.n) }, .bfloat16);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const G = k.p.groups;
        const M = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const x = if (G == 1) try k.add(.bfloat16, &.{ M, K }) else try k.add(.bfloat16, &.{ G, M, K });
        const w = if (G == 1) try k.add(.uint32, &.{ N, K / 4 }) else try k.add(.uint32, &.{ G, N, K / 4 });
        const sc = if (G == 1) try k.add(.uint8, &.{ N, K / 32 }) else try k.add(.uint8, &.{ G, N, K / 32 });
        const params = try k.add(.int32, &.{4});
        params[0] = @floatFromInt(M);
        params[1] = @floatFromInt(N);
        params[2] = @floatFromInt(K);
        params[3] = @floatFromInt(G);

        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, x, -2, 2);
                try fillMxfp8(rng, w, sc, G * N, K, f, perm, k.scratch());
                if (f == .nonfinite) kit.plantRows(x, G * M, K);
            },
            .stress => {
                cx.mirroredX(rng, x[0..K], perm);
                for (1..G * M) |r| mirrorRow(rng, x[r * K ..][0..K], perm);
                try fillMxfp8(rng, w, sc, G * N, K, f, perm, k.scratch());
            },
        }
    }

    pub fn count(p: Params, s: Shape) usize {
        return s.rows * p.groups * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const G = k.p.groups;
        const M = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const a = k.scratch();
        const w_row = try a.alloc(f64, K);
        defer a.free(w_row);
        const t = try a.alloc(f64, K);
        defer a.free(t);
        for (0..G) |g| for (0..N) |n| {
            for (w_row, 0..) |*wv, i| wv.* = mxfp8At(k.in(1), k.in(2), g * N + n, i, K);
            for (0..M) |r| {
                const xr = k.in(0)[(g * M + r) * K ..][0..K];
                var m: f64 = 0;
                for (0..K) |i| {
                    const term = xr[i] * w_row[i];
                    t[i] = term;
                    m += @abs(term);
                }
                const idx = r * (G * N) + g * N + n;
                out[idx] = sum.of(t);
                mag[idx] = m;
            }
        };
    }
};

const EngramGvSimd = struct {
    pub const Params = struct {};

    pub fn gateCount(s: Shape) usize {
        return s.rows * cx.HC;
    }

    pub fn valCount(s: Shape) usize {
        return s.rows * s.k;
    }

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.k == 0 or s.k % 4 != 0) return null;
        const tg = rowReduceThreads(s.k);
        var g = metal.Geometry{ .grid = .{ tg, ci(cx.HC), ci(s.rows) }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(2 * cx.HC + s.k) }, .bfloat16);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const L = k.shape.rows;
        const D = k.shape.k;
        const x = try k.add(.bfloat16, &.{ L, cx.HC, D });
        const kv = try k.add(.bfloat16, &.{ L, (cx.HC + 1) * D });
        const qk = try k.add(.float32, &.{ cx.HC, D });
        const cst = try k.add(.float32, &.{3});
        const params = try k.add(.int32, &.{2});
        kit.uniform(rng, x, -2, 2);
        kit.uniform(rng, kv, -2, 2);
        kit.uniform(rng, qk, 0.5, 1.5);
        const df: f64 = @floatFromInt(D);
        cst[0] = spec.roundTo(.f32, 1 / df);
        cst[1] = cx.EPS_RMS;
        cst[2] = spec.roundTo(.f32, 1 / @as(f64, @sqrt(@as(f32, @floatCast(df)))));
        params[0] = cx.HC;
        params[1] = @floatFromInt(D);
        if (f == .nonfinite) {
            kit.plantRows(x, L * cx.HC, D);
            if (L > 1) kv[(cx.HC + 1) * D + cx.HC * D] = kit.nan;
        }
    }

    pub fn output(k: anytype, out: *std.ArrayList(u8)) !void {
        const L = k.shape.rows;
        const D = k.shape.k;
        const raw = k.rig.outputBytes();
        const gate_b = 4 * cx.HC;
        const val_b = 2 * D;
        const stride_b = gate_b + val_b;
        try out.ensureTotalCapacity(k.scratch(), L * stride_b);
        for (0..L) |l| out.appendSliceAssumeCapacity(raw[l * stride_b ..][0..gate_b]);
        for (0..L) |l| out.appendSliceAssumeCapacity(raw[l * stride_b + gate_b ..][0..val_b]);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (cx.HC + s.k);
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const L = k.shape.rows;
        const D = k.shape.k;
        const t = try k.scratch().alloc(f64, 3 * D);
        defer k.scratch().free(t);
        const cst = k.in(3);
        for (0..L) |l| {
            for (0..cx.HC) |j| {
                const h = k.in(0)[(l * cx.HC + j) * D ..][0..D];
                const key = k.in(1)[l * (cx.HC + 1) * D + j * D ..][0..D];
                const gs = cx.engramGateStep(h, key, k.in(2)[j * D ..][0..D], cst, t, sum);
                out[l * cx.HC + j] = gs.g;
                mag[l * cx.HC + j] = gs.g * (1 - gs.g) * @abs(gs.s) * gs.rel;
            }
            const v = k.in(1)[l * (cx.HC + 1) * D + cx.HC * D ..][0..D];
            @memcpy(out[L * cx.HC + l * D ..][0..D], v);
            @memset(mag[L * cx.HC + l * D ..][0..D], 0);
        }
    }

    pub fn check(k: anytype, gate: spec.Gate) !?[]const u8 {
        const a = k.scratch();
        const L = k.shape.rows;
        const D = k.shape.k;
        const ng = L * cx.HC;
        const n = count(k.p, k.shape);
        const buf = try a.alloc(f64, 4 * n);
        defer a.free(buf);
        const want = buf[0..n];
        const mag = buf[n .. 2 * n];
        const got = buf[2 * n .. 3 * n];
        const allow = buf[3 * n .. 4 * n];
        try compute(k, want, mag, .{});
        const bytes = k.outBytes();
        for (0..ng) |i| got[i] = spec.read(.f32, bytes, i);
        for (0..L * D) |i| got[ng + i] = spec.read(.bf16, bytes[4 * ng ..], i);
        if (gate == .nonfinite) {
            var planted: usize = 0;
            for (want, got, 0..) |w, g, i| {
                if (spec.classOf(w) != .finite) planted += 1;
                if (spec.classOf(g) != spec.classOf(w)) {
                    return std.fmt.bufPrint(&k.msg, "output {d} is {e} where float64 gives {e}", .{ i, g, w }) catch "class";
                }
            }
            if (planted == 0 or planted == n) return "planted count degenerate";
            return null;
        }
        for (0..ng) |i| allow[i] = spec.bound(engram_gv_spec, .f32, k.shape, want[i], mag[i]);
        @memset(allow[ng..n], 0);
        return kit.within(&k.msg, got, want, allow);
    }
};

const engram_gv_spec = spec.Spec{
    .name = "dsv41 engram_gv_simd (sequence-parallel packed gate + value)",
    .accum = .f32,
    .depth = depthK,
    .ops = 20,
    .out = .f32,
    .outs = &.{ .{ .elem = .f32, .count = EngramGvSimd.gateCount }, .{ .elem = .bf16, .count = EngramGvSimd.valCount } },
    .tiles = .{ .{}, .{}, .{ .size = 64, .step = 4, .min = 4 } },
    .served = &.{ .{ .rows = 2, .n = cx.HC, .k = 5120 }, .{ .rows = 17, .n = cx.HC, .k = 256 } },
    .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "simd_sum over 32-lane strided reductions" },
};

const EngramAddGvSimd = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.k == 0 or s.k % 4 != 0) return null;
        const n_vec = s.rows * cx.HC * (s.k / 4);
        if (n_vec > 0x7FFF_FE00) return null;
        const grid_x = ((n_vec + 255) / 256) * 256;
        var g = metal.Geometry{ .grid = .{ ci(grid_x), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.rows), cx.HC, ci(s.k) }, .bfloat16);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const L = k.shape.rows;
        const D = k.shape.k;
        const stride = 2 * cx.HC + D;
        const x = try k.add(.bfloat16, &.{ L, cx.HC, D });
        const gv = try k.add(.bfloat16, &.{ L, stride });
        const params = try k.add(.int32, &.{3});
        kit.uniform(rng, x, -2, 2);
        for (0..L) |l| {
            // Low u16 = 0x0000, high u16 = bf16(gate) encodes exact bf16-rounded IEEE-754 f32 in little-endian memory.
            for (0..cx.HC) |j| {
                gv[l * stride + 2 * j + 0] = 0;
                gv[l * stride + 2 * j + 1] = cx.bf(rng.float(f64));
            }
            kit.uniform(rng, gv[l * stride + 2 * cx.HC ..][0..D], -2, 2);
        }
        params[0] = @floatFromInt(L);
        params[1] = cx.HC;
        params[2] = @floatFromInt(D);
        if (f == .nonfinite) kit.plantRows(x, L * cx.HC, D);
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * cx.HC * s.k;
    }

    pub fn compute(k: anytype, out: []f64, _: []f64, _: Sum) !void {
        const L = k.shape.rows;
        const D = k.shape.k;
        const stride = 2 * cx.HC + D;
        for (0..L) |l| for (0..cx.HC) |j| {
            const g = k.in(1)[l * stride + 2 * j + 1];
            const v = k.in(1)[l * stride + 2 * cx.HC ..][0..D];
            const xr = k.in(0)[(l * cx.HC + j) * D ..][0..D];
            for (0..D) |c| out[(l * cx.HC + j) * D + c] = xr[c] + g * v[c];
        };
    }
};

pub fn register(set: *kcontract.Set) !void {
    try kit.add(set, Mxfp8GemmSimd, &gemm_l, .{ .groups = 1 }, .{
        .name = "dsv41 mxfp8_gemm_simd (M3+ simdgroup_matrix mxfp8 linear)",
        .accum = .f32,
        .depth = depthK,
        .out = .bf16,
        .tiles = .{ .{ .size = 64 }, .{ .size = 64, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 64, .n = 64, .k = 256 }, .{ .rows = 97, .n = 96, .k = 512 } },
    });
    try kit.add(set, Mxfp8GemmSimd, &gemm_l, .{ .groups = 4 }, .{
        .name = "dsv41 mxfp8_gemm_simd grouped (M3+ simdgroup_matrix grouped wo_a)",
        .accum = .f32,
        .depth = depthK,
        .out = .bf16,
        .tiles = .{ .{ .size = 64 }, .{ .size = 64, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 64, .n = 64, .k = 512 }, .{ .rows = 73, .n = 96, .k = 256 } },
    });
    try kit.add(set, EngramGvSimd, &engram_gv_l, .{}, engram_gv_spec);
    try kit.add(set, EngramAddGvSimd, &engram_add_gv_l, .{}, .{
        .name = "dsv41 engram_add_gv_simd (sequence-parallel gated value write)",
        .accum = .none,
        .depth = depthOne,
        .ops = 2,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 64, .step = 4, .min = 4 } },
        .served = &.{ .{ .rows = 2, .n = cx.HC, .k = 5120 }, .{ .rows = 17, .n = cx.HC, .k = 256 } },
    });
}

// ── tests ──

const testing = std.testing;

test "kernel contract dsv41 mxfp8_simd: registered launches pass gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kcontract.Set.init(testing.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kcontract.gates.Tally = .{};
    try kcontract.gates.runAll(testing.allocator, set.kernels.items, 0xc0de, &tally);
    try testing.expectEqual(@as(usize, 0), tally.problems());
}

test "kernel contract dsv41 mxfp8_simd: declared launches match shipped wrappers byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (device.deviceGeneration().gen < 15) return error.SkipZigTest;
    const a = testing.allocator;
    const kern = try Kernels.init();
    defer kern.deinit();

    {
        var c = kit.Case(Mxfp8GemmSimd).init(a, &gemm_l, .{ .groups = 1 });
        defer c.deinit();
        try testing.expect(try c.prepare(.{ .rows = 65, .n = 96, .k = 128 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = d.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const lin: d.Lin = .{ .w = c.args[1], .s = c.args[2], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        const theirs = (try linear(&sc, kern, &lin, c.args[0])) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
    {
        var c = kit.Case(Mxfp8GemmSimd).init(a, &gemm_l, .{ .groups = 4 });
        defer c.deinit();
        try testing.expect(try c.prepare(.{ .rows = 65, .n = 64, .k = 128 }, .random, 11));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = d.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const lin: d.Lin = .{ .w = c.args[1], .s = c.args[2], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        const theirs = (try groupedWoA(&sc, kern, &lin, c.args[0])) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
    {
        var c = kit.Case(EngramGvSimd).init(a, &engram_gv_l, .{});
        defer c.deinit();
        try testing.expect(try c.prepare(.{ .rows = 5, .n = cx.HC, .k = 256 }, .random, 13));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = d.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const gv = (try engramPackGv(&sc, kern, c.args[0], c.args[1], c.args[2], c.args[3])) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{gv}), mine);

        // Chained with engramApplyGv, the packed (gate, value) path matches engramGateOps.
        const applied = (try engramApplyGv(&sc, kern, c.args[0], gv)) orelse return error.Declined;
        var m: d.Dsv41Model = undefined;
        m.cfg = .{};
        m.cfg.hidden_size = 256;
        m.cfg.dsv4_hc_mult = cx.HC;
        m.cfg.rms_norm_eps = cx.EPS_RMS;
        const ref = try d.engramGateOps(&sc, &m, c.args[2], c.args[0], c.args[1]);
        const got_f = try d.hostF32(applied);
        defer a.free(got_f);
        const ref_f = try d.hostF32(ref);
        defer a.free(ref_f);
        for (got_f, ref_f) |g_v, r_v| try testing.expectApproxEqAbs(r_v, g_v, 2e-2 * @max(1.0, @abs(r_v)));
    }
    {
        var c = kit.Case(EngramAddGvSimd).init(a, &engram_add_gv_l, .{});
        defer c.deinit();
        try testing.expect(try c.prepare(.{ .rows = 5, .n = cx.HC, .k = 256 }, .random, 17));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = d.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const theirs = (try engramApplyGv(&sc, kern, c.args[0], c.args[1])) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }
}
