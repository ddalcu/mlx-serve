//! MXFP8 matmul2d(16, 32, 32) NAX acceleration for 9..32 rows on M5+ GPUs (Metal 4.1+).
//! M4 and 1..8 rows stay on mxfp8_qmv; >32 rows fall back to MLX's staged NAX matmul.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");

pub const MIN_ROWS: c_int = 9;
pub const MAX_ROWS: c_int = 32;
pub const NSG: c_int = 6;

pub const HEADER_DQ = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ kernelSource("kernels/qmm/mxfp8_qmv_header.metal");
pub const HEADER_NATIVE = "#define MXFP8_NAX_NATIVE 1\n" ++ HEADER_DQ;
pub const SOURCE = kernelSource("kernels/qmm/mxfp8_nax.metal");

var kernel_native: ?mlx.mlx_fast_metal_kernel = null;
var kernel_dq: ?mlx.mlx_fast_metal_kernel = null;
var native_fp8_cache: ?bool = null;
var engaged = false;

/// Metal 4.1+ (macOS 27.0+) exposes metal_fp8_e4m3_format for native half x fp8 matmul2d(16, 32, 32).
pub fn nativeFp8Supported() bool {
    if (native_fp8_cache) |v| return v;
    var ver_buf: [64]u8 = undefined;
    const ver = device.macosProductVersion(&ver_buf) orelse "";
    const ok = device.macosVersionAtLeast(ver, 27, 0);
    native_fp8_cache = ok;
    return ok;
}

fn isNaxGpu() bool {
    if (!device.naxAvailable()) return false;
    const g = device.deviceGeneration();
    return g.gen >= (if (g.phone) @as(u32, 18) else 17);
}

fn getKernel(native: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (native) &kernel_native else &kernel_dq;
    if (slot.*) |k| return k;
    const ins = [_][*:0]const u8{ "x", "w_q", "scales" };
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const name: [*:0]const u8 = if (native) "mlxserve_mxfp8_nax_fp8" else "mlxserve_mxfp8_nax_dq";
    const hdr: [*:0]const u8 = if (native) HEADER_NATIVE else HEADER_DQ;
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, SOURCE, hdr, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// y [.., N] = x [.., K] . W^T for 9..32 rows on M5+ NAX GPUs, or null to fall back.
pub fn linear(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !isNaxGpu()) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(sc);
    if (wsh.len != 2 or ssh.len != 2 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .uint8) return null;
    const N = wsh[0];
    const K = wsh[1] * 4;
    if (N <= 0 or K <= 0 or @mod(K, 32) != 0) return null;
    if (ssh[0] != N or ssh[1] * 32 != K) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len == 0 or xsh.len > 8 or xsh[xsh.len - 1] != K) return null;
    var rows: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| rows *= d;
    if (rows < MIN_ROWS or rows > MAX_ROWS) return null;

    // On 8K+ bfloat16 shapes at <= 16 rows, MLX's register-dequant fp_qmv_nax edges out TG staging.
    if (dt == .bfloat16 and rows <= 16 and N >= 8192 and K >= 8192) return null;

    const use_native = dt == .float16 and nativeFp8Supported();
    const bm: c_int = if (!use_native and rows > 16) 32 else 16;
    const k = try getKernel(use_native);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0..xsh.len], xsh);
    out_shape[xsh.len - 1] = N;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, xsh.len, dt));

    const gx = @divTrunc(N + 31, 32);
    const gy = @divTrunc(rows + bm - 1, bm);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx * 32 * NSG, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * NSG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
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
        log.info("[mxfp8] nax matmul2d engaged: rows={d} N={d} K={d} dt={s} path={s}\n", .{
            rows,
            N,
            K,
            @tagName(dt),
            if (use_native) "native-fp8" else "dq-tg",
        });
    }
    return y;
}

const testing = std.testing;

fn randArr(rnd: std.Random, shape: []const c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*val| val.* = (rnd.float(f32) - 0.5) * 2.0;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn checkCase(dt: mlx.mlx_dtype, N: c_int, K: c_int, rows_list: []const c_int, noncontig: bool) !void {
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5A7F);
    const rnd = prng.random();
    const w = try randArr(rnd, &.{ N, K }, dt, s);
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
        const raw_x = if (noncontig) try randArr(rnd, &.{ K, rows }, dt, s) else try randArr(rnd, &.{ 1, rows, K }, dt, s);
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
        const ours = (try linear(x, q, sc, s)) orelse return error.KernelDeclined;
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

test "mxfp8 nax: 9..32 rows parity vs fp32 truth (f16 native fp8, bf16 dq, unaligned N, noncontig)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    // Standard and unaligned N (< 32 remainder), including 3D and transposed non-contiguous x.
    try checkCase(.float16, 640, 2560, &.{ 9, 12, 16, 17, 25, 32 }, false);
    try checkCase(.bfloat16, 640, 2560, &.{ 9, 12, 16, 17, 25, 32 }, false);
    try checkCase(.float16, 300, 320, &.{ 12, 19 }, true);
    try checkCase(.bfloat16, 300, 320, &.{ 12, 19 }, true);
}

test "mxfp8 nax: row bounds, non-NAX GPU, CPU stream, and bf16 8K+<=16 decline cleanly" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    defer device.device_gen_override = null;
    const s = mlx.gpuStream();
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 640, 640 }, 2, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 640, 80 }, 2, .uint8, s));

    // Rows <= 8 and > 32 decline (handled by mxfp8_qmv and MLX staged qmm).
    for ([_]c_int{ 1, 8, 33 }) |rows| {
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ rows, 2560 }, 2, .float16, s));
        try testing.expect((try linear(x, w, sc, s)) == null);
    }

    // Accepted rows inside 9..32 on NAX, declined on M4 (gen 16) and on CPU stream.
    var x12 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x12);
    try mlx.check(mlx.mlx_zeros(&x12, &[_]c_int{ 12, 2560 }, 2, .float16, s));
    try testing.expect((try linear(x12, w, sc, cpu_s)) == null);
    device.device_gen_override = .{ .gen = 16, .phone = false };
    try testing.expect((try linear(x12, w, sc, s)) == null);
    device.device_gen_override = .{ .gen = 17, .phone = false };
    const accepted = (try linear(x12, w, sc, s)) orelse return error.KernelDeclined;
    _ = mlx.mlx_array_free(accepted);

    // Dispatch hook through mxfp8_qmv routes 9..32 to mxfp8_nax on NAX GPUs.
    const routed = (try @import("mxfp8_qmv.zig").linear(x12, w, sc, s)) orelse return error.KernelDeclined;
    _ = mlx.mlx_array_free(routed);

    // Wide 8K+ bfloat16 with <= 16 rows keeps MLX register fp_qmv_nax; 17+ rows engage NAX kernel.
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
