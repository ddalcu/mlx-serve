//! Fused Metal kernels for ACE-Step v1.5 (Oobleck VAE + DiT); the Snakes take sdk's CUDA twins on CUDA.
//!
//! Keeps every kernel strictly within M1..M5 limits (tg <= 256 threads, <= 16 KB tg_bytes) and falls back cleanly
//! when called off GPU or on non-standard shapes (e.g. tiny conformance fixtures).

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const oobleck = @import("../../sdk/blocks/vae/oobleck.zig");

const S = mlx.mlx_stream;

pub const SNAKE_SOURCE = kernelSource("plugins/acestep/kernels/snake_beta_log.metal");
pub const SNAKE_RES_SOURCE = kernelSource("plugins/acestep/kernels/snake_res_beta_log.metal");
pub const CONVT1_OVERLAP_SOURCE = kernelSource("plugins/acestep/kernels/conv_t1_overlap.metal");
pub const DIT_ADALN_SOURCE = kernelSource("plugins/acestep/kernels/dit_adaln.metal");
pub const DIT_RES_NORM_SOURCE = kernelSource("plugins/acestep/kernels/dit_res_norm.metal");
pub const DIT_QKV_ROPE_SOURCE = kernelSource("plugins/acestep/kernels/dit_qkv_rope.metal");
pub const DIT_HEAD_NORM_SOURCE = kernelSource("plugins/acestep/kernels/dit_head_norm.metal");
pub const SLIDING_ATTN_SOURCE = kernelSource("plugins/acestep/kernels/sliding_attn.metal");
const DIT_ADALN_CUDA = kernelSource("plugins/acestep/kernels/dit_adaln.cu");
const DIT_RES_NORM_CUDA = kernelSource("plugins/acestep/kernels/dit_res_norm.cu");
const DIT_QKV_ROPE_CUDA = kernelSource("plugins/acestep/kernels/dit_qkv_rope.cu");
const DIT_HEAD_NORM_CUDA = kernelSource("plugins/acestep/kernels/dit_head_norm.cu");

pub const SNAKE_TSTEP: c_int = 16;

var snake_kernel: ?mlx.mlx_fast_metal_kernel = null;
var snake_res_kernel: ?mlx.mlx_fast_metal_kernel = null;
var convt1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var adaln_kernel: ?mlx.mlx_fast_metal_kernel = null;
var res_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qkv_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var head_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sliding_attn_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

var adaln_cuda: ?mlx.mlx_fast_cuda_kernel = null;
var res_norm_cuda: ?mlx.mlx_fast_cuda_kernel = null;
var qkv_rope_cuda: ?mlx.mlx_fast_cuda_kernel = null;
var head_norm_cuda: ?mlx.mlx_fast_cuda_kernel = null;

/// The DiT kernels' CUDA twins run where Metal's do not. Without them the fallback's f32 `1.0` promotes the
/// stream to f32 after layer 0, which the Mac never does (its kernels keep it bf16) and which doubles every
/// elementwise pass on CUDA.
fn ditCuda(s: S) bool {
    return !mlx.metalKernelsAvailable() and mlx.cudaAvailable() and mlx.streamOnGpuDevice(s);
}

const CudaInt = struct { [*:0]const u8, c_int };

/// One launch of a DiT twin: outputs of `out_shapes` in `dt`, `grid` and `tg` in threads, `T` = `dt`.
fn cudaRun(slot: *?mlx.mlx_fast_cuda_kernel, name: [*:0]const u8, in_names: []const [*:0]const u8, out_names: []const [*:0]const u8, src: [*:0]const u8, ins: []const mlx.mlx_array, out_shapes: []const []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, tg: [3]c_int, ints: []const CudaInt, outs: []mlx.mlx_array, s: S) !void {
    if (slot.* == null) {
        const iv = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_cuda_kernel_new(name, iv, ov, src, "", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        slot.* = k;
    }
    const cfg = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(cfg);
    for (out_shapes) |sh| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    for (ints) |kv| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&ov, slot.*.?, iv, cfg, s));
    var got: usize = 0;
    errdefer for (outs[0..got]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for (outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        got += 1;
    }
}

fn isFloat16Or32(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Threadgroup (tg_x, tg_y) with tg_x * tg_y <= 256, coalesced along channel vectors c4 = C / 4.
pub fn snakeTg(c4: c_int) [2]c_int {
    const tg_x: c_int = if (c4 >= 256) 256 else if (c4 >= 128) 128 else if (c4 >= 64) 64 else if (c4 >= 32) 32 else @max(@as(c_int, 1), c4);
    const tg_y: c_int = @max(@as(c_int, 1), @divTrunc(256, tg_x));
    return .{ tg_x, tg_y };
}

/// Fused `snakeBetaLog` on `[1, L, C]` (channels-last, `C % 4 == 0`), computed in f32 and rounded to `x`'s dtype.
/// Optionally adds `bias` `[C]` before activation (`conv1 + bias + snake`). Returns null if ineligible.
pub fn snakeBetaLog(x: mlx.mlx_array, log_alpha: mlx.mlx_array, log_beta: mlx.mlx_array, bias: ?mlx.mlx_array, s: S) !?mlx.mlx_array {
    if (!mlx.metalKernelsAvailable()) return oobleck.snakeBetaLog(x, log_alpha, log_beta, bias, s);
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!isFloat16Or32(dt)) return null;
    if (mlx.mlx_array_dtype(log_alpha) != .float32 or mlx.mlx_array_dtype(log_beta) != .float32) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;

    if (snake_kernel == null) {
        snake_kernel = try newKernel("msv_ace_snake", &.{ "x", "log_alpha", "log_beta", "bias" }, &.{"y"}, SNAKE_SOURCE);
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
    if (!mlx.metalKernelsAvailable()) {
        const r = try oobleck.snakeResBetaLog(res, x, bias, log_alpha, log_beta, s) orelse return null;
        return .{ .sum = r.sum, .y = r.y };
    }
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!isFloat16Or32(dt) or mlx.mlx_array_dtype(res) != dt) return null;
    if (mlx.mlx_array_dtype(log_alpha) != .float32 or mlx.mlx_array_dtype(log_beta) != .float32) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;

    if (snake_res_kernel == null) {
        snake_res_kernel = try newKernel("msv_ace_snake_res", &.{ "res", "x", "log_alpha", "log_beta", "bias" }, &.{ "sum_out", "y" }, SNAKE_RES_SOURCE);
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

/// Polyphase overlap-add + bias for `conv_transpose1d` with `K = 2*stride`, `padding = stride/2` (even stride).
/// `poly` is `[L_in, 2*stride*C_out]` from `x @ w_poly`; returns `[1, L_in*stride, C_out]`.
pub fn convT1Overlap(poly: mlx.mlx_array, bias: ?mlx.mlx_array, stride: c_int, c_out: c_int, s: S) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (stride <= 0 or @rem(stride, 2) != 0 or c_out <= 0 or @rem(c_out, 4) != 0) return null;
    const sh = mlx.getShape(poly);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] != 2 * stride * c_out) return null;
    const dt = mlx.mlx_array_dtype(poly);
    if (!isFloat16Or32(dt)) return null;
    if (bias) |b| if (mlx.mlx_array_dtype(b) != dt) return null;

    if (convt1_kernel == null) {
        convt1_kernel = try newKernel("msv_ace_convt1_overlap", &.{ "poly", "bias" }, &.{"out"}, CONVT1_OVERLAP_SOURCE);
    }
    const l_out = sh[0] * stride;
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

/// Repack Oobleck `conv_t1.weight` `[C_out, 2*S, C_in]` → `[C_in, 2*S*C_out]` for polyphase GEMM.
pub fn repackConvT1Weight(w: mlx.mlx_array, s: S) !mlx.mlx_array {
    const sh = mlx.getShape(w);
    const c_out = sh[0];
    const k = sh[1];
    const c_in = sh[2];
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    const axes = [_]c_int{ 2, 1, 0 }; // [C_in, K, C_out]
    try mlx.check(mlx.mlx_transpose_axes(&wt, w, &axes, 3, s));
    var w2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2);
    try mlx.check(mlx.mlx_reshape(&w2, wt, &[_]c_int{ c_in, k * c_out }, 2, s));
    var wc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&wc, w2, false, s));
    _ = mlx.mlx_array_eval(wc);
    return wc;
}

/// Threadgroup size (32..256) and per-thread vec4 iteration count for DiT norm kernels.
pub fn normTg(d: c_int) struct { tg: c_int, max_it: c_int } {
    const tg: c_int = if (d >= 1024) 256 else 32;
    const max_it = @divTrunc(@divExact(d, 4) + tg - 1, tg);
    return .{ .tg = tg, .max_it = max_it };
}

/// Fused AdaLN: `rmsNorm(x, norm_w, eps) * (1 + (tbl[scale_slot] + proj[scale_slot])) + (tbl[shift_slot] + proj[shift_slot])`.
pub fn ditAdaLn(x: mlx.mlx_array, norm_w: mlx.mlx_array, tbl: mlx.mlx_array, proj: mlx.mlx_array, eps: f32, has_mod: bool, shift_slot: c_int, scale_slot: c_int, s: S) !?mlx.mlx_array {
    const cuda = ditCuda(s);
    if (!cuda and !mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(norm_w) != dt or mlx.mlx_array_dtype(tbl) != dt or mlx.mlx_array_dtype(proj) != dt) return null;
    const nt = normTg(sh[2]);
    if (nt.max_it > 8) return null;

    if (cuda) {
        const eps_c = mlx.mlx_array_new_float(eps);
        defer _ = mlx.mlx_array_free(eps_c);
        var out: [1]mlx.mlx_array = undefined;
        try cudaRun(&adaln_cuda, "msv_ace_dit_adaln", &.{ "x", "norm_w", "tbl", "proj", "eps" }, &.{"y"}, DIT_ADALN_CUDA, &.{ x, norm_w, tbl, proj, eps_c }, &.{sh}, dt, .{ nt.tg, sh[1], 1 }, .{ nt.tg, 1, 1 }, &.{ .{ "TG", nt.tg }, .{ "MAX_IT", nt.max_it }, .{ "HAS_MOD", @intFromBool(has_mod) }, .{ "SHIFT_SLOT", shift_slot }, .{ "SCALE_SLOT", scale_slot } }, &out, s);
        return out[0];
    }

    if (adaln_kernel == null) {
        adaln_kernel = try newKernel("msv_ace_dit_adaln", &.{ "x", "norm_w", "tbl", "proj", "eps" }, &.{"y"}, DIT_ADALN_SOURCE);
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nt.tg, sh[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt.tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", nt.tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_IT", nt.max_it));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_MOD", has_mod));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SHIFT_SLOT", shift_slot));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCALE_SLOT", scale_slot));

    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    const ins = [_]mlx.mlx_array{ x, norm_w, tbl, proj, eps_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, adaln_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

pub const ResNormOut = struct { h: mlx.mlx_array, y: mlx.mlx_array };

/// Fused Residual (+ optional Gate) + RMSNorm (+ optional AdaLN mod):
/// `h_out = h + x * (gate_tbl[gate_slot] + proj[gate_slot])` (or `h + x` when `!has_gate`),
/// `y = rmsNorm(h_out, norm_w, eps)` (+ optional AdaLN from `mod_tbl` + `proj`).
pub fn ditResNorm(
    h: mlx.mlx_array,
    x: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    gate_tbl: mlx.mlx_array,
    mod_tbl: mlx.mlx_array,
    proj: mlx.mlx_array,
    eps: f32,
    has_gate: bool,
    gate_slot: c_int,
    has_mod: bool,
    shift_slot: c_int,
    scale_slot: c_int,
    s: S,
) !?ResNormOut {
    const cuda = ditCuda(s);
    if (!cuda and !mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or @rem(sh[2], 4) != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(h) != dt or mlx.mlx_array_dtype(norm_w) != dt or mlx.mlx_array_dtype(gate_tbl) != dt or mlx.mlx_array_dtype(mod_tbl) != dt or mlx.mlx_array_dtype(proj) != dt) return null;
    const nt = normTg(sh[2]);
    if (nt.max_it > 8) return null;

    if (cuda) {
        const eps_c = mlx.mlx_array_new_float(eps);
        defer _ = mlx.mlx_array_free(eps_c);
        var out: [2]mlx.mlx_array = undefined;
        try cudaRun(&res_norm_cuda, "msv_ace_dit_res_norm", &.{ "h", "x", "norm_w", "gate_tbl", "mod_tbl", "proj", "eps" }, &.{ "h_out", "y" }, DIT_RES_NORM_CUDA, &.{ h, x, norm_w, gate_tbl, mod_tbl, proj, eps_c }, &.{ sh, sh }, dt, .{ nt.tg, sh[1], 1 }, .{ nt.tg, 1, 1 }, &.{ .{ "TG", nt.tg }, .{ "MAX_IT", nt.max_it }, .{ "HAS_GATE", @intFromBool(has_gate) }, .{ "GATE_SLOT", gate_slot }, .{ "HAS_MOD", @intFromBool(has_mod) }, .{ "SHIFT_SLOT", shift_slot }, .{ "SCALE_SLOT", scale_slot } }, &out, s);
        return .{ .h = out[0], .y = out[1] };
    }

    if (res_norm_kernel == null) {
        res_norm_kernel = try newKernel("msv_ace_dit_res_norm", &.{ "h", "x", "norm_w", "gate_tbl", "mod_tbl", "proj", "eps" }, &.{ "h_out", "y" }, DIT_RES_NORM_SOURCE);
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nt.tg, sh[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt.tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", nt.tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_IT", nt.max_it));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_GATE", has_gate));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GATE_SLOT", gate_slot));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "HAS_MOD", has_mod));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SHIFT_SLOT", shift_slot));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCALE_SLOT", scale_slot));

    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    const ins = [_]mlx.mlx_array{ h, x, norm_w, gate_tbl, mod_tbl, proj, eps_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, res_norm_kernel.?, iv, cfg, s));
    var h_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h_out);
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&h_out, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 1));
    return .{ .h = h_out, .y = y };
}

/// Precompute `[64]` f32 inverse frequencies for half-split RoPE (head_dim = 128).
pub fn ropeInvFreq(theta: f32) mlx.mlx_array {
    var freqs: [64]f32 = undefined;
    for (0..64) |i| {
        const exp_v: f64 = -@as(f64, @floatFromInt(2 * i)) / 128.0;
        freqs[i] = @floatCast(std.math.pow(f64, @as(f64, theta), exp_v));
    }
    const sh = [_]c_int{64};
    return mlx.mlx_array_new_data(&freqs, &sh, 1, .float32);
}

pub const QkvOut = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

/// Fused Q/K/V head-split + Q/K per-head RMSNorm + half-split RoPE (`head_dim = 128`).
pub fn ditQkvRope(y: mlx.mlx_array, qn: mlx.mlx_array, kn: mlx.mlx_array, inv_freq: mlx.mlx_array, heads: c_int, kv_heads: c_int, eps: f32, s: S) !?QkvOut {
    const cuda = ditCuda(s);
    if (!cuda and !mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(y);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] != (heads + 2 * kv_heads) * 128) return null;
    const dt = mlx.mlx_array_dtype(y);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(qn) != dt or mlx.mlx_array_dtype(kn) != dt) return null;

    if (cuda) {
        const l = sh[1];
        const slots = heads + 2 * kv_heads;
        const eps_c = mlx.mlx_array_new_float(eps);
        defer _ = mlx.mlx_array_free(eps_c);
        const qs = [_]c_int{ 1, heads, l, 128 };
        const ks = [_]c_int{ 1, kv_heads, l, 128 };
        var out: [3]mlx.mlx_array = undefined;
        try cudaRun(&qkv_rope_cuda, "msv_ace_dit_qkv_rope", &.{ "y", "qn", "kn", "inv_freq", "eps" }, &.{ "q", "k", "vo" }, DIT_QKV_ROPE_CUDA, &.{ y, qn, kn, inv_freq, eps_c }, &.{ &qs, &ks, &ks }, dt, .{ 256 * @divTrunc(slots + 7, 8), l, 1 }, .{ 256, 1, 1 }, &.{ .{ "H", heads }, .{ "KV", kv_heads } }, &out, s);
        return .{ .q = out[0], .k = out[1], .v = out[2] };
    }

    if (qkv_rope_kernel == null) {
        qkv_rope_kernel = try newKernel("msv_ace_dit_qkv_rope", &.{ "y", "qn", "kn", "inv_freq", "eps" }, &.{ "q", "k", "vo" }, DIT_QKV_ROPE_SOURCE);
    }
    const l = sh[1];
    const slots = heads + 2 * kv_heads;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, heads, l, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, kv_heads, l, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, kv_heads, l, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256 * @divTrunc(slots + 7, 8), l, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KV", kv_heads));

    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    const ins = [_]mlx.mlx_array{ y, qn, kn, inv_freq, eps_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, qkv_rope_kernel.?, iv, cfg, s));
    var r: [3]mlx.mlx_array = undefined;
    for (&r, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
    }
    return .{ .q = r[0], .k = r[1], .v = r[2] };
}

/// Fused cross-attention Q head-split + per-head RMSNorm (`head_dim = 128`): `[1, L, H*128]` → `[1, H, L, 128]`.
pub fn ditHeadNorm(y: mlx.mlx_array, qn: mlx.mlx_array, heads: c_int, eps: f32, s: S) !?mlx.mlx_array {
    const cuda = ditCuda(s);
    if (!cuda and !mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(y);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] != heads * 128) return null;
    const dt = mlx.mlx_array_dtype(y);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(qn) != dt) return null;

    if (cuda) {
        const eps_c = mlx.mlx_array_new_float(eps);
        defer _ = mlx.mlx_array_free(eps_c);
        const qs = [_]c_int{ 1, heads, sh[1], 128 };
        var out: [1]mlx.mlx_array = undefined;
        try cudaRun(&head_norm_cuda, "msv_ace_dit_head_norm", &.{ "y", "qn", "eps" }, &.{"q"}, DIT_HEAD_NORM_CUDA, &.{ y, qn, eps_c }, &.{&qs}, dt, .{ 256 * @divTrunc(heads + 7, 8), sh[1], 1 }, .{ 256, 1, 1 }, &.{.{ "H", heads }}, &out, s);
        return out[0];
    }

    if (head_norm_kernel == null) {
        head_norm_kernel = try newKernel("msv_ace_dit_head_norm", &.{ "y", "qn", "eps" }, &.{"q"}, DIT_HEAD_NORM_SOURCE);
    }
    const l = sh[1];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, heads, l, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256 * @divTrunc(heads + 7, 8), l, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", heads));

    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    const ins = [_]mlx.mlx_array{ y, qn, eps_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, head_norm_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Bidirectional sliding-window FlashAttention (`|i - j| <= window`, `head_dim = 128`, GQA), writing
/// token-major `[1, T, H*128]` directly (skipping `mergeHeads` and the `[1,1,T,T]` mask).
pub fn slidingAttn(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, scale: f32, window: c_int, s: S) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(k);
    const vsh = mlx.getShape(v);
    if (qsh.len != 4 or ksh.len != 4 or vsh.len != 4) return null;
    if (qsh[0] != 1 or ksh[0] != 1 or vsh[0] != 1) return null;
    if (qsh[3] != 128 or ksh[3] != 128 or vsh[3] != 128) return null;
    const h = qsh[1];
    const kv = ksh[1];
    const t_len = qsh[2];
    if (t_len <= 0 or ksh[2] != t_len or vsh[2] != t_len or vsh[1] != kv) return null;
    if (kv <= 0 or h <= 0 or @rem(h, kv) != 0 or window <= 0) return null;
    const dt = mlx.mlx_array_dtype(q);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(k) != dt or mlx.mlx_array_dtype(v) != dt) return null;

    if (sliding_attn_kernel == null) {
        sliding_attn_kernel = try newKernel("msv_ace_sliding_attn", &.{ "q", "k", "v", "scale" }, &.{"out"}, SLIDING_ATTN_SOURCE);
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t_len, h * 128 }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * @divTrunc(t_len + 31, 32), h, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KV", kv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIN", window));

    const sc_a = mlx.mlx_array_new_float(scale * std.math.log2e);
    defer _ = mlx.mlx_array_free(sc_a);
    const ins = [_]mlx.mlx_array{ q, k, v, sc_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, sliding_attn_kernel.?, iv, cfg, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

// ── unit tests: exact parity + speed sanity on GPU ──

const testing = std.testing;
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");
const ops = @import("../../mlx/ops.zig");
const snake_block = @import("../../sdk/blocks/vae/snake.zig");

test "acestep kernels: fused snakeBetaLog and snakeResBetaLog match reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;

    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const x = try w8a8.randn(&.{ 1, 257, 128 }, 1, dt, s);
        defer _ = mlx.mlx_array_free(x);
        const res = try w8a8.randn(&.{ 1, 257, 128 }, 2, dt, s);
        defer _ = mlx.mlx_array_free(res);
        const bias = try w8a8.randn(&.{128}, 3, dt, s);
        defer _ = mlx.mlx_array_free(bias);
        const la = try w8a8.randn(&.{128}, 4, .float32, s);
        defer _ = mlx.mlx_array_free(la);
        const lb = try w8a8.randn(&.{128}, 5, .float32, s);
        defer _ = mlx.mlx_array_free(lb);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        // Plain snake
        const want_plain = try g.astype(try snake_block.snakeBetaLog(&g, try g.astype(x, .float32), la, lb), dt);
        const got_plain = (try snakeBetaLog(x, la, lb, null, s)).?;
        defer _ = mlx.mlx_array_free(got_plain);
        try testing.expect(try w8a8.relRms(got_plain, want_plain, s) < 1e-4);

        // Bias + snake
        const xb = try g.add(x, bias);
        const want_b = try g.astype(try snake_block.snakeBetaLog(&g, try g.astype(xb, .float32), la, lb), dt);
        const got_b = (try snakeBetaLog(x, la, lb, bias, s)).?;
        defer _ = mlx.mlx_array_free(got_b);
        try testing.expect(try w8a8.relRms(got_b, want_b, s) < 1e-4);

        // Res + bias + snake
        const want_sum = try g.add(res, xb);
        const want_ry = try g.astype(try snake_block.snakeBetaLog(&g, try g.astype(want_sum, .float32), la, lb), dt);
        const got_r = (try snakeResBetaLog(res, x, bias, la, lb, s)).?;
        defer _ = mlx.mlx_array_free(got_r.sum);
        defer _ = mlx.mlx_array_free(got_r.y);
        try testing.expect(try w8a8.relRms(got_r.sum, want_sum, s) < 1e-5);
        try testing.expect(try w8a8.relRms(got_r.y, want_ry, s) < 1e-4);
    }
}

test "acestep kernels: polyphase conv_t1 matches mlx_conv_transpose1d across all Oobleck strides" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    for ([_]c_int{ 10, 6, 4, 2 }) |stride| {
        const pad = @divExact(stride, 2);
        const l_in: c_int = 17;
        const c_in: c_int = 64;
        const c_out: c_int = 32;
        const x = try w8a8.randn(&.{ 1, l_in, c_in }, @intCast(10 + stride), .bfloat16, s);
        defer _ = mlx.mlx_array_free(x);
        const w = try w8a8.randn(&.{ c_out, 2 * stride, c_in }, @intCast(20 + stride), .bfloat16, s);
        defer _ = mlx.mlx_array_free(w);
        const b = try w8a8.randn(&.{c_out}, @intCast(30 + stride), .bfloat16, s);
        defer _ = mlx.mlx_array_free(b);

        // Reference: mlx_conv_transpose1d + bias
        var ref0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref0);
        try mlx.check(mlx.mlx_conv_transpose1d(&ref0, x, w, stride, pad, 1, 0, 1, s));
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try mlx.check(mlx.mlx_add(&ref, ref0, b, s));

        // Polyphase GEMM + overlap-add
        const w_poly = try repackConvT1Weight(w, s);
        defer _ = mlx.mlx_array_free(w_poly);
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ l_in, c_in }, 2, s));
        var poly = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(poly);
        try mlx.check(mlx.mlx_matmul(&poly, x2, w_poly, s));
        const got = (try convT1Overlap(poly, b, stride, c_out, s)).?;
        defer _ = mlx.mlx_array_free(got);

        try testing.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
        const err = try w8a8.relRms(got, ref, s);
        try testing.expect(err < 5e-3);
    }
}

test "acestep kernels: ditAdaLn, ditResNorm, ditQkvRope, ditHeadNorm, and slidingAttn match MLX references" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    const eps: f32 = 1e-6;

    // 1. ditAdaLn & ditResNorm at D=2560
    {
        const T_len: c_int = 37;
        const D: c_int = 2560;
        const h = try w8a8.randn(&.{ 1, T_len, D }, 41, .bfloat16, s);
        defer _ = mlx.mlx_array_free(h);
        const x = try w8a8.randn(&.{ 1, T_len, D }, 42, .bfloat16, s);
        defer _ = mlx.mlx_array_free(x);
        const nw = try w8a8.randn(&.{D}, 43, .bfloat16, s);
        defer _ = mlx.mlx_array_free(nw);
        const tbl = try w8a8.randn(&.{ 1, 6, D }, 44, .bfloat16, s);
        defer _ = mlx.mlx_array_free(tbl);
        const proj = try w8a8.randn(&.{ 1, 6, D }, 45, .bfloat16, s);
        defer _ = mlx.mlx_array_free(proj);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const mod6 = try g.add(tbl, proj);
        const sh0 = try g.sliceAxis(mod6, 1, 0, 1);
        const sc1 = try g.sliceAxis(mod6, 1, 1, 2);
        const gt2 = try g.sliceAxis(mod6, 1, 2, 3);
        const one = try g.scalar(1.0, .float32);

        const want_ada = try g.add(try g.mul(try g.rmsNorm(x, nw, eps), try g.add(sc1, one)), sh0);
        const got_ada = (try ditAdaLn(x, nw, tbl, proj, eps, true, 0, 1, s)).?;
        defer _ = mlx.mlx_array_free(got_ada);
        try testing.expect(try w8a8.relRms(got_ada, want_ada, s) < 5e-3);

        const want_h1 = try g.add(h, try g.mul(x, gt2));
        const want_rn = try g.add(try g.mul(try g.rmsNorm(want_h1, nw, eps), try g.add(sc1, one)), sh0);
        const got_rn = (try ditResNorm(h, x, nw, tbl, tbl, proj, eps, true, 2, true, 0, 1, s)).?;
        defer _ = mlx.mlx_array_free(got_rn.h);
        defer _ = mlx.mlx_array_free(got_rn.y);
        try testing.expect(try w8a8.relRms(got_rn.h, want_h1, s) < 1e-4);
        try testing.expect(try w8a8.relRms(got_rn.y, want_rn, s) < 5e-3);
    }

    // 2. ditQkvRope & ditHeadNorm at H=32, KV=8, D=128
    {
        const T_len: c_int = 65;
        const H: c_int = 32;
        const KV: c_int = 8;
        const y = try w8a8.randn(&.{ 1, T_len, (H + 2 * KV) * 128 }, 51, .bfloat16, s);
        defer _ = mlx.mlx_array_free(y);
        const qn = try w8a8.randn(&.{128}, 52, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qn);
        const kn = try w8a8.randn(&.{128}, 53, .bfloat16, s);
        defer _ = mlx.mlx_array_free(kn);
        const inv_f = ropeInvFreq(1_000_000.0);
        defer _ = mlx.mlx_array_free(inv_f);

        const got = (try ditQkvRope(y, qn, kn, inv_f, H, KV, eps, s)).?;
        defer _ = mlx.mlx_array_free(got.q);
        defer _ = mlx.mlx_array_free(got.k);
        defer _ = mlx.mlx_array_free(got.v);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_raw = try g.sliceAxis(y, 2, 0, H * 128);
        const k_raw = try g.sliceAxis(y, 2, H * 128, (H + KV) * 128);
        const v_raw = try g.sliceAxis(y, 2, (H + KV) * 128, (H + 2 * KV) * 128);
        const qh = try g.transpose(try g.reshape(q_raw, &.{ 1, T_len, H, 128 }), &.{ 0, 2, 1, 3 });
        const kh = try g.transpose(try g.reshape(k_raw, &.{ 1, T_len, KV, 128 }), &.{ 0, 2, 1, 3 });
        const vh = try g.transpose(try g.reshape(v_raw, &.{ 1, T_len, KV, 128 }), &.{ 0, 2, 1, 3 });
        const qnorm = try g.rmsNorm(qh, qn, eps);
        const knorm = try g.rmsNorm(kh, kn, eps);
        var qr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qr);
        try mlx.check(mlx.mlx_fast_rope(&qr, qnorm, 128, false, mlx.mlx_optional_float.some(1_000_000.0), 1.0, 0, .{ .ctx = null }, s));
        var kr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kr);
        try mlx.check(mlx.mlx_fast_rope(&kr, knorm, 128, false, mlx.mlx_optional_float.some(1_000_000.0), 1.0, 0, .{ .ctx = null }, s));

        try testing.expect(try w8a8.relRms(got.q, qr, s) < 5e-3);
        try testing.expect(try w8a8.relRms(got.k, kr, s) < 5e-3);
        try testing.expect(try w8a8.relRms(got.v, vh, s) < 1e-6);

        const got_hn = (try ditHeadNorm(q_raw, qn, H, eps, s)).?;
        defer _ = mlx.mlx_array_free(got_hn);
        try testing.expect(try w8a8.relRms(got_hn, qnorm, s) < 5e-3);
    }

    // 3. slidingAttn vs MLX sdpa with slidingBandMask (ragged T=333, W=128, GQA H=32 KV=8); Metal only, CUDA
    // keeps MLX's masked SDPA.
    if (mlx.metalKernelsAvailable()) {
        const T_len: c_int = 333;
        const H: c_int = 32;
        const KV: c_int = 8;
        const WIN: c_int = 128;
        const scale: f32 = 1.0 / @sqrt(128.0);
        const q = try w8a8.randn(&.{ 1, H, T_len, 128 }, 61, .bfloat16, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try w8a8.randn(&.{ 1, KV, T_len, 128 }, 62, .bfloat16, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try w8a8.randn(&.{ 1, KV, T_len, 128 }, 63, .bfloat16, s);
        defer _ = mlx.mlx_array_free(v);

        const got = (try slidingAttn(q, k, v, scale, WIN, s)).?;
        defer _ = mlx.mlx_array_free(got);

        // Build exact additive band mask [1, 1, T, T]
        var g = ops.Graph.init(a, s);
        defer g.deinit();
        var ar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ar);
        try mlx.check(mlx.mlx_arange(&ar, 0.0, @floatFromInt(T_len), 1.0, .float32, s));
        const col = try g.reshape(ar, &.{ T_len, 1 });
        const row = try g.reshape(ar, &.{ 1, T_len });
        const ad = try g.abs(try g.sub(col, row));
        const wlim = try g.scalar(@floatFromInt(WIN), .float32);
        var inside = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inside);
        try mlx.check(mlx.mlx_less_equal(&inside, ad, wlim, s));
        var m = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(m);
        try mlx.check(mlx.mlx_where(&m, inside, try g.scalar(0.0, .float32), try g.scalar(-1e9, .float32), s));
        const mask = try g.astype(try g.reshape(m, &.{ 1, 1, T_len, T_len }), .bfloat16);
        var ref_sdpa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_sdpa);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ref_sdpa, q, k, v, scale, "array", mask, .{ .ctx = null }, false, s));
        const ref = try g.reshape(try g.transpose(ref_sdpa, &.{ 0, 2, 1, 3 }), &.{ 1, T_len, H * 128 });

        try testing.expectEqualSlices(c_int, mlx.getShape(ref), mlx.getShape(got));
        const err = try w8a8.relRms(got, ref, s);
        try testing.expect(err < 5e-3);
    }
}
