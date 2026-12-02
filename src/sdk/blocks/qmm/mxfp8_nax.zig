//! MXFP8 matmul2d(16, 32, 32) NAX acceleration for 9..32 rows on M5 Ultra (dual-die gen 17).
//! M4, non-Ultra M5, and 1..8 rows stay on mxfp8_qmv/MLX; >32 rows fall back to MLX's staged NAX matmul.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");
const dualDieArch = @import("../linear/verify_projection.zig").dualDieArch;
const verifyArch = @import("../linear/verify_projection.zig").verifyArch;

pub const MIN_ROWS: c_int = 9;
pub const MAX_ROWS: c_int = 32;
pub const NSG: c_int = 6;

pub const HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ kernelSource("kernels/qmm/mxfp8_qmv_header.metal");
pub const SOURCE = kernelSource("kernels/qmm/mxfp8_nax.metal");

pub const Plan = struct {
    bm: c_int,
    gx: c_int,
    gy: c_int,
};

var kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged = false;
pub var arch_override: ?[]const u8 = null;

fn isNaxGpu() bool {
    if (!device.naxAvailable()) return false;
    // Measured on M5 Ultra (dual-die gen 17); non-Ultra M5 and other families keep MLX until measured.
    const g = device.deviceGeneration();
    return g.gen == 17 and !g.phone and dualDieArch(arch_override orelse verifyArch() orelse "");
}

/// Shared dispatch geometry and gate used by both `linear` and `contract.zig`.
pub fn plan(dt: mlx.mlx_dtype, rows: c_int, n: c_int, k: c_int) ?Plan {
    if (dt != .float16 and dt != .bfloat16) return null;
    if (rows < MIN_ROWS or rows > MAX_ROWS or n <= 0 or k <= 0 or @mod(k, 32) != 0) return null;
    // TG dequant staging ties or trails MLX's register-dequant fp_qmv_nax for k >= 5120 at <= 16 rows
    // (protecting wide-K down-projections like 5120x17408 and 8192x5120).
    if (rows <= 16 and k >= 5120) return null;
    // For huge-N shapes (> 8192) above 16 rows, MLX switches to single-pass 64x64 fp_qmm_nax.
    if (rows > 16 and n > 8192) return null;
    const bm: c_int = if (rows > 16) 32 else 16;
    return .{
        .bm = bm,
        .gx = @divTrunc(n + 31, 32) * 32 * NSG,
        .gy = @divTrunc(rows + bm - 1, bm),
    };
}

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "w_q", "scales" };
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("mlxserve_mxfp8_nax", in_vec, out_vec, SOURCE, HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

/// y [.., N] = x [.., K] . W^T for 9..32 rows on M5 Ultra (TG dequant + matmul2d(16, 32, 32)), or null to fall back.
pub fn linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !isNaxGpu()) return null;
    const dt = mlx.mlx_array_dtype(x);
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(sc);
    if (wsh.len != 2 or ssh.len != 2 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .uint8) return null;
    const N = wsh[0];
    const K = wsh[1] * 4;
    if (ssh[0] != N or ssh[1] * 32 != K) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len == 0 or xsh.len > 8 or xsh[xsh.len - 1] != K) return null;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;

    const p = plan(dt, rows, N, K) orelse return null;
    const k = try getKernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0..xsh.len], xsh);
    out_shape[xsh.len - 1] = N;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, xsh.len, dt));

    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, p.gx, p.gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * NSG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", p.bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", NSG));

    const inputs = [_]mlx.mlx_array{ x, w, sc };
    const v = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, k, v, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    if (!engaged) {
        engaged = true;
        log.info("[mxfp8] nax matmul2d engaged: rows={d} N={d} K={d} dtype={s}\n", .{ rows, N, K, @tagName(dt) });
    }
    return y;
}

const testing = std.testing;

/// Random GPU tensor helper shared by mxfp8_qmv and mxfp8_nax parity tests.
pub fn testRandArr(a: std.mem.Allocator, rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try a.alloc(f32, n);
    defer a.free(buf);
    for (buf) |*val| val.* = (rnd.float(f32) - 0.5) * 2.0 * scale;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Quantize-dequantize fp32 parity check helper shared by mxfp8_qmv and mxfp8_nax tests.
pub fn checkParityCase(
    a: std.mem.Allocator,
    dt: mlx.mlx_dtype,
    N: c_int,
    K: c_int,
    rows_list: []const c_int,
    noncontig: bool,
    weight_scale: f32,
    seed: u64,
    call_fn: anytype,
) !void {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const w = try testRandArr(a, rnd, &.{ N, K }, dt, weight_scale, s);
    defer _ = mlx.mlx_array_free(w);
    var t = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(t);
    try mlx.check(mlx.mlx_quantize(&t, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{}, s));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_vector_array_get(&q, t, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, t, 1));
    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(&deq, q, sc, .{ .ctx = null }, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    var deq_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq_t);
    try mlx.check(mlx.mlx_transpose(&deq_t, deq, s));

    for (rows_list) |rows| {
        const raw_x = if (noncontig) try testRandArr(a, rnd, &.{ K, rows }, dt, 1.0, s) else try testRandArr(a, rnd, &.{ 1, rows, K }, dt, 1.0, s);
        defer _ = mlx.mlx_array_free(raw_x);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        if (noncontig) {
            try mlx.check(mlx.mlx_transpose(&x, raw_x, s));
        } else {
            try mlx.check(mlx.mlx_array_set(&x, raw_x));
        }
        var x32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x32);
        try mlx.check(mlx.mlx_astype(&x32, x, .float32, s));
        var truth = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(truth);
        try mlx.check(mlx.mlx_matmul(&truth, x32, deq_t, s));
        var stock = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stock);
        try mlx.check(mlx.mlx_quantized_matmul(&stock, x, q, sc, .{ .ctx = null }, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", s));
        const ours = (try call_fn(x, q, sc, s)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ours);
        try testing.expectEqualSlices(c_int, mlx.getShape(stock), mlx.getShape(ours));

        var errs: [2]f64 = undefined;
        for ([_]mlx.mlx_array{ stock, ours }, &errs) |got, *e| {
            var g32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(g32);
            try mlx.check(mlx.mlx_astype(&g32, got, .float32, s));
            try mlx.check(mlx.mlx_array_eval(g32));
            try mlx.check(mlx.mlx_array_eval(truth));
            const pg = mlx.mlx_array_data_float32(g32).?;
            const pt = mlx.mlx_array_data_float32(truth).?;
            var se: f64 = 0;
            var st: f64 = 0;
            for (0..@intCast(rows * N)) |i| {
                se += (pg[i] - pt[i]) * (pg[i] - pt[i]);
                st += pt[i] * pt[i];
            }
            e.* = @sqrt(se / st);
        }
        try testing.expect(errs[1] <= errs[0] * 1.05 + 1e-6);
    }
}

test "mxfp8 nax: 9..32 rows parity vs fp32 truth across f16, bf16, unaligned N, small weights" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    device.device_gen_override = .{ .gen = 17, .phone = false };
    defer device.device_gen_override = null;
    arch_override = "applegpu_g17d";
    defer arch_override = null;
    // Standard shapes, unaligned N, transposed non-contiguous x, both dtypes, and 1e-4 small weights.
    try checkParityCase(testing.allocator, .float16, 640, 2560, &.{ 9, 12, 16, 17, 25, 32 }, false, 1.0, 0x5A7F, linear);
    try checkParityCase(testing.allocator, .bfloat16, 640, 2560, &.{ 9, 12, 16, 17, 25, 32 }, false, 1.0, 0x5A7F, linear);
    try checkParityCase(testing.allocator, .float16, 300, 320, &.{ 12, 19 }, true, 1.0, 0x5A7F, linear);
    try checkParityCase(testing.allocator, .float16, 300, 320, &.{ 12, 19 }, true, 1e-4, 0x5A80, linear);
    try checkParityCase(testing.allocator, .bfloat16, 300, 320, &.{ 12, 19 }, true, 1.0, 0x5A7F, linear);
}

test "mxfp8 nax: row bounds, non-Ultra M5/non-M5/phone GPU, CPU stream, 8K+<=16, and wide-N r>16 decline cleanly" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    defer device.device_gen_override = null;
    defer arch_override = null;
    const s = mlx.gpuStream();
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 640, 640 }, 2, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 640, 80 }, 2, .uint8, s));

    arch_override = "applegpu_g17d";

    // Rows <= 8 and > 32 decline (handled by mxfp8_qmv and MLX staged qmm).
    for ([_]c_int{ 1, 8, 33 }) |rows| {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ rows, 2560 }, 2, .float16, s));
        try testing.expect((try linear(x, w, sc, s)) == null);
    }

    // Accepted inside 9..32 on M5 Ultra; declined on CPU, non-Ultra M5, M4 (16), gen 18, and phone.
    var x12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x12);
    try mlx.check(mlx.mlx_zeros(&x12, &[_]c_int{ 12, 2560 }, 2, .float16, s));
    try testing.expect((try linear(x12, w, sc, cpu_s)) == null);
    for ([_]device.DeviceGen{
        .{ .gen = 16, .phone = false },
        .{ .gen = 18, .phone = false },
        .{ .gen = 17, .phone = true },
        .{ .gen = 18, .phone = true },
    }) |dg| {
        device.device_gen_override = dg;
        try testing.expect((try linear(x12, w, sc, s)) == null);
        try testing.expect((try @import("mxfp8_qmv.zig").linear(x12, w, sc, s)) == null);
    }
    device.device_gen_override = .{ .gen = 17, .phone = false };
    for ([_][]const u8{ "applegpu_g17s", "applegpu_g17", "" }) |non_ultra| {
        arch_override = non_ultra;
        try testing.expect((try linear(x12, w, sc, s)) == null);
        try testing.expect((try @import("mxfp8_qmv.zig").linear(x12, w, sc, s)) == null);
    }
    arch_override = "applegpu_g17d";
    const accepted = (try linear(x12, w, sc, s)) orelse return error.KernelDeclined;
    _ = mlx.mlx_array_free(accepted);
    const routed = (try @import("mxfp8_qmv.zig").linear(x12, w, sc, s)) orelse return error.KernelDeclined;
    _ = mlx.mlx_array_free(routed);

    // Wide-K (k >= 5120) shapes decline at <= 16 rows and accept at 17..32; huge-N (> 8192) declines at r > 16 and accepts <= 16.
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        try testing.expect(plan(dt, 4, 640, 2560) == null);
        try testing.expect(plan(dt, 16, 5120, 5120) == null);
        try testing.expect(plan(dt, 9, 5120, 17408) == null);
        try testing.expect(plan(dt, 17, 5120, 5120) != null);
        try testing.expect(plan(dt, 16, 8192, 5120) == null);
        try testing.expect(plan(dt, 17, 8192, 5120) != null);
        try testing.expect(plan(dt, 16, 8192, 8192) == null);
        try testing.expect(plan(dt, 17, 8192, 8192) != null);
        try testing.expect(plan(dt, 16, 151936, 4096) != null);
        try testing.expect(plan(dt, 17, 151936, 4096) == null);
    }
    var w8k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w8k);
    try mlx.check(mlx.mlx_zeros(&w8k, &[_]c_int{ 8192, 2048 }, 2, .uint32, s));
    var sc8k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc8k);
    try mlx.check(mlx.mlx_zeros(&sc8k, &[_]c_int{ 8192, 256 }, 2, .uint8, s));
    var x16bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x16bf);
    try mlx.check(mlx.mlx_zeros(&x16bf, &[_]c_int{ 16, 8192 }, 2, .bfloat16, s));
    try testing.expect((try linear(x16bf, w8k, sc8k, s)) == null);
    var x17bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x17bf);
    try mlx.check(mlx.mlx_zeros(&x17bf, &[_]c_int{ 17, 8192 }, 2, .bfloat16, s));
    const y17 = (try linear(x17bf, w8k, sc8k, s)) orelse return error.KernelDeclined;
    _ = mlx.mlx_array_free(y17);
}
