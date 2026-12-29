//! Fused Metal kernels for Oobleck audio VAE decoders (YuE2, ACE-Step), the two Snakes with CUDA twins:
//! - `snakeBetaLog`: `x (+ bias) -> x + sin(x*e^a)^2 / (e^b + 1e-9)` in one pass (f32 math).
//! - `snakeResBetaLog`: `sum = res + (x + bias); y = snakeBetaLog(sum)` in one pass.
//! - `convT1Overlap`: polyphase overlap-add + bias for `conv_transpose1d` with `K = 2*stride`,
//!   `padding = ceil(stride/2)` (supports both even and odd strides, e.g. YuE2's stride 5).

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");

const S = mlx.mlx_stream;

pub const SNAKE_SOURCE = kernelSource("kernels/vae/snake_beta_log.metal");
pub const SNAKE_RES_SOURCE = kernelSource("kernels/vae/snake_res_beta_log.metal");
pub const CONVT1_OVERLAP_SOURCE = kernelSource("kernels/vae/conv_t1_overlap.metal");
pub const SNAKE_CUDA_SOURCE = kernelSource("kernels/vae/snake_beta_log.cu");
pub const SNAKE_RES_CUDA_SOURCE = kernelSource("kernels/vae/snake_res_beta_log.cu");

pub const SNAKE_TSTEP: c_int = 16;

var snake_kernel: ?mlx.mlx_fast_metal_kernel = null;
var snake_res_kernel: ?mlx.mlx_fast_metal_kernel = null;
var convt1_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn isFloat(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Threadgroup (tg_x, tg_y) with tg_x * tg_y <= 256, coalesced along channel vectors c4 = C / 4.
pub fn snakeTg(c4: c_int) [2]c_int {
    const tg_x: c_int = if (c4 >= 256) 256 else if (c4 >= 128) 128 else if (c4 >= 64) 64 else if (c4 >= 32) 32 else @max(@as(c_int, 1), c4);
    const tg_y: c_int = @max(@as(c_int, 1), @divTrunc(256, tg_x));
    return .{ tg_x, tg_y };
}

/// Fused `snakeBetaLog` on `[1, L, C]` (`C % 4 == 0`), computed in f32 and rounded to `x`'s dtype.
/// Optionally adds `bias` `[C]` before activation (`conv + bias + snake`). Returns null if ineligible.
pub fn snakeBetaLog(x: mlx.mlx_array, log_alpha: mlx.mlx_array, log_beta: mlx.mlx_array, bias: ?mlx.mlx_array, s: S) !?mlx.mlx_array {
    if (!mlx.streamOnGpuDevice(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!isFloat(dt)) return null;
    if (mlx.mlx_array_dtype(log_alpha) != .float32 or mlx.mlx_array_dtype(log_beta) != .float32) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;
    if (!mlx.metalKernelsAvailable()) {
        if (!mlx.cudaAvailable()) return null;
        const r = try snakeCuda(null, x, log_alpha, log_beta, bias, s);
        return r.y;
    }

    if (snake_kernel == null) {
        snake_kernel = try newKernel("msv_vae_snake", &.{ "x", "log_alpha", "log_beta", "bias" }, &.{"y"}, SNAKE_SOURCE);
    }
    const c4 = @divExact(sh[2], 4);
    const ty = @divTrunc(sh[1] + SNAKE_TSTEP - 1, SNAKE_TSTEP);
    const tg = snakeTg(c4);
    const gx = @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0];
    const gy = @divTrunc(ty + tg[1] - 1, tg[1]) * tg[1];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TSTEP", SNAKE_TSTEP));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_BIAS", bias != null));

    const ins = [_]mlx.mlx_array{ x, log_alpha, log_beta, bias orelse x };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, snake_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const SnakeResOut = struct { sum: mlx.mlx_array, y: mlx.mlx_array };

/// Fused `sum = res + (x + bias); y = snakeBetaLog(sum)` in one dispatch.
pub fn snakeResBetaLog(res: mlx.mlx_array, x: mlx.mlx_array, bias: ?mlx.mlx_array, log_alpha: mlx.mlx_array, log_beta: mlx.mlx_array, s: S) !?SnakeResOut {
    if (!mlx.streamOnGpuDevice(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!isFloat(dt) or mlx.mlx_array_dtype(res) != dt) return null;
    if (mlx.mlx_array_dtype(log_alpha) != .float32 or mlx.mlx_array_dtype(log_beta) != .float32) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;
    if (!mlx.metalKernelsAvailable()) {
        if (!mlx.cudaAvailable()) return null;
        const r = try snakeCuda(res, x, log_alpha, log_beta, bias, s);
        return .{ .sum = r.sum.?, .y = r.y };
    }

    if (snake_res_kernel == null) {
        snake_res_kernel = try newKernel("msv_vae_snake_res", &.{ "res", "x", "log_alpha", "log_beta", "bias" }, &.{ "sum_out", "y" }, SNAKE_RES_SOURCE);
    }
    const c4 = @divExact(sh[2], 4);
    const ty = @divTrunc(sh[1] + SNAKE_TSTEP - 1, SNAKE_TSTEP);
    const tg = snakeTg(c4);
    const gx = @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0];
    const gy = @divTrunc(ty + tg[1] - 1, tg[1]) * tg[1];

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TSTEP", SNAKE_TSTEP));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_BIAS", bias != null));

    const ins = [_]mlx.mlx_array{ res, x, log_alpha, log_beta, bias orelse x };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, snake_res_kernel.?, iv, cfg, s));
    var sum_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum_out);
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sum_out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 1));
    return .{ .sum = sum_out, .y = y };
}

var snake_cuda_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var snake_res_cuda_kernel: ?mlx.mlx_fast_cuda_kernel = null;

/// The CUDA arm of `snakeBetaLog` (`res` null) and `snakeResBetaLog`; the callers checked shapes and dtypes.
fn snakeCuda(res: ?mlx.mlx_array, x: mlx.mlx_array, log_alpha: mlx.mlx_array, log_beta: mlx.mlx_array, bias: ?mlx.mlx_array, s: S) !struct { sum: ?mlx.mlx_array, y: mlx.mlx_array } {
    const with_res = res != null;
    const slot = if (with_res) &snake_res_cuda_kernel else &snake_cuda_kernel;
    if (slot.* == null) {
        const ins: []const [*:0]const u8 = if (with_res) &.{ "res", "x", "log_alpha", "log_beta", "bias" } else &.{ "x", "log_alpha", "log_beta", "bias" };
        const outs: []const [*:0]const u8 = if (with_res) &.{ "sum_out", "y" } else &.{"y"};
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_cuda_kernel_new(if (with_res) "msv_vae_snake_res" else "msv_vae_snake", iv, ov, if (with_res) SNAKE_RES_CUDA_SOURCE else SNAKE_CUDA_SOURCE, "", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        slot.* = k;
    }
    const sh = mlx.getShape(x);
    const dt = mlx.mlx_array_dtype(x);
    const c4 = @divExact(sh[2], 4);
    const ty = @divTrunc(sh[1] + SNAKE_TSTEP - 1, SNAKE_TSTEP);
    const tg = snakeTg(c4);
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    if (with_res) try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0], @divTrunc(ty + tg[1] - 1, tg[1]) * tg[1], 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, tg[0], tg[1], 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "TSTEP", SNAKE_TSTEP));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, "HAS_BIAS", @intFromBool(bias != null)));
    var ins: [5]mlx.mlx_array = undefined;
    var n: usize = 0;
    if (res) |r| {
        ins[0] = r;
        n = 1;
    }
    for ([_]mlx.mlx_array{ x, log_alpha, log_beta, bias orelse x }) |a| {
        ins[n] = a;
        n += 1;
    }
    const iv = mlx.mlx_vector_array_new_data(&ins, n);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&ov, slot.*.?, iv, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, if (with_res) 1 else 0));
    if (!with_res) return .{ .sum = null, .y = y };
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sum, ov, 0));
    return .{ .sum = sum, .y = y };
}

/// Output length of `conv_transpose1d` with kernel `2*stride` and padding `ceil(stride/2)`.
pub fn convT1OutLen(l_in: c_int, stride: c_int) c_int {
    const pad = @divTrunc(stride + 1, 2);
    return l_in * stride + stride - 2 * pad;
}

/// Polyphase overlap-add + bias for `conv_transpose1d` with `K = 2*stride`, `padding = ceil(stride/2)`.
/// Handles both even and odd strides (`stride >= 1`, `c_out % 4 == 0`).
/// `poly` is `[L_in, 2*stride*C_out]` from `x @ w_poly`; returns `[1, convT1OutLen(L_in, stride), C_out]`.
pub fn convT1Overlap(poly: mlx.mlx_array, bias: ?mlx.mlx_array, stride: c_int, c_out: c_int, s: S) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (stride <= 0 or c_out <= 0 or @rem(c_out, 4) != 0) return null;
    const sh = mlx.getShape(poly);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != 2 * stride * c_out) return null;
    const l_out = convT1OutLen(sh[0], stride);
    if (l_out <= 0) return null;
    const dt = mlx.mlx_array_dtype(poly);
    if (!isFloat(dt)) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;

    if (convt1_kernel == null) {
        convt1_kernel = try newKernel("msv_vae_convt1_overlap", &.{ "poly", "bias" }, &.{"out"}, CONVT1_OVERLAP_SOURCE);
    }
    const c4 = @divExact(c_out, 4);
    const tg = snakeTg(c4);
    const gx = @divTrunc(c4 + tg[0] - 1, tg[0]) * tg[0];
    const gy = @divTrunc(l_out + tg[1] - 1, tg[1]) * tg[1];

    // Dummy 1D bias shape [c_out] when bias is null so bias_shape[0] always equals c_out.
    var dummy_bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy_bias);
    const b_arr = if (bias) |b| b else blk: {
        try mlx.check(mlx.mlx_slice(&dummy_bias, poly, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, c_out }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var flat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat, dummy_bias, &[_]c_int{c_out}, 1, s));
        _ = mlx.mlx_array_free(dummy_bias);
        dummy_bias = flat;
        break :blk dummy_bias;
    };

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, l_out, c_out }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STRIDE", stride));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_BIAS", bias != null));

    const ins = [_]mlx.mlx_array{ poly, b_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, convt1_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Repack Oobleck `conv_transpose1d` weight `[C_out, K, C_in]` → `[C_in, K*C_out]` for polyphase GEMM.
pub fn repackConvT1Weight(w: mlx.mlx_array, s: S) !mlx.mlx_array {
    const sh = mlx.getShape(w);
    const c_out = sh[0];
    const k = sh[1];
    const c_in = sh[2];
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    const axes = [_]c_int{ 2, 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&wt, w, &axes, 3, s));
    var w2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2);
    try mlx.check(mlx.mlx_reshape(&w2, wt, &[_]c_int{ c_in, k * c_out }, 2, s));
    var wc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wc);
    try mlx.check(mlx.mlx_contiguous(&wc, w2, false, s));
    try mlx.check(mlx.mlx_array_eval(wc));
    return wc;
}

// ── tests ──

const testing = std.testing;
const ops = @import("../../../mlx/ops.zig");
const snake_mod = @import("snake.zig");

test "oobleck convT1Overlap: even and odd strides (including stride 5) match mlx_conv_transpose1d" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    for ([_]c_int{ 2, 4, 5, 6 }, 0..) |stride, si| {
        const l_in: c_int = 17;
        const c_in: c_int = 32;
        const c_out: c_int = 16;
        const k1 = try g.call(mlx.mlx_random_key, .{@as(u64, 100 + si * 3)});
        const k2 = try g.call(mlx.mlx_random_key, .{@as(u64, 101 + si * 3)});
        const k3 = try g.call(mlx.mlx_random_key, .{@as(u64, 102 + si * 3)});
        const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, l_in, c_in }, 3, .float32, 0, 0.5, k1 });
        const w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ c_out, 2 * stride, c_in }, 3, .float32, 0, 0.2, k2 });
        const b = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{c_out}, 1, .float32, 0, 0.1, k3 });
        const pad = @divTrunc(stride + 1, 2);
        const ref = try g.add(try g.convTranspose1d(x, w, stride, pad, 1, 0, 1), b);
        const w_poly = try g.adopt(try repackConvT1Weight(w, s));
        const poly = try g.matmul(try g.reshape(x, &.{ l_in, c_in }), w_poly);
        const got = try g.adopt((try convT1Overlap(poly, b, stride, c_out, s)).?);
        try testing.expectEqualSlices(c_int, ops.shape(ref), ops.shape(got));
        const diff = try g.max(try g.abs(try g.sub(ref, got)), 0, false);
        const m = try g.max(try g.max(diff, 0, false), 0, false);
        try ops.eval(m);
        var val: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&val, m));
        try testing.expect(val < 1e-2);
    }
}

test "oobleck snakeBetaLog and snakeResBetaLog match unfused ops on f32" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 130, 64 }, 3, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{201}) });
    const res = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 130, 64 }, 3, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{202}) });
    const bias = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{64}, 1, .float32, 0, 0.2, try g.call(mlx.mlx_random_key, .{203}) });
    const la = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{64}, 1, .float32, 0, 0.3, try g.call(mlx.mlx_random_key, .{204}) });
    const lb = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{64}, 1, .float32, 0, 0.3, try g.call(mlx.mlx_random_key, .{205}) });

    const ref1 = try snake_mod.snakeBetaLog(&g, try g.add(x, bias), la, lb);
    const got1 = try g.adopt((try snakeBetaLog(x, la, lb, bias, s)).?);
    const d1 = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(ref1, got1)), false });
    try ops.eval(d1);
    var v1: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v1, d1));
    try testing.expect(v1 < 1e-4);

    const ref_sum = try g.add(res, try g.add(x, bias));
    const ref2 = try snake_mod.snakeBetaLog(&g, ref_sum, la, lb);
    const got2 = (try snakeResBetaLog(res, x, bias, la, lb, s)).?;
    const gsum = try g.adopt(got2.sum);
    const gy = try g.adopt(got2.y);
    const ds = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(ref_sum, gsum)), false });
    const dy = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(ref2, gy)), false });
    try ops.eval(ds);
    try ops.eval(dy);
    var vs: f32 = 0;
    var vy: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&vs, ds));
    try mlx.check(mlx.mlx_array_item_float32(&vy, dy));
    try testing.expect(vs < 1e-5);
    try testing.expect(vy < 1e-4);
}
