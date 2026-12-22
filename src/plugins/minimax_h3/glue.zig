//! Fused elementwise glue for the MiniMax-H3 DiT step. Each kernel replaces an op chain that
//! makes several full passes over [S, hidden]-sized tensors (S ~ 15k rows): q/k RMSNorm + partial
//! RoPE + the head-major transposes feeding SDPA, and SwiGLU over the fused fc1 output.
//!
//! Outputs are BIT-EQUAL to the chain they replace (same f32 arithmetic, same bf16 rounding
//! points), so the chain stays both the fallback and the oracle. `MINIMAX_H3_GLUE_FUSED=0`
//! turns every kernel here off.
const std = @import("std");
const env = @import("../../env.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");

var enabled_cache: ?bool = null;
pub var disabled_for_test = false; // lets a test run the chain these kernels replace

pub fn enabled() bool {
    if (disabled_for_test) return false;
    if (enabled_cache) |v| return v;
    const raw = env.get(.MINIMAX_H3_GLUE_FUSED);
    const on = raw == null or !std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0");
    enabled_cache = on;
    return on;
}

fn eligibleDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16;
}

pub const SNAKE_SOURCE = kernelSource("plugins/minimax_h3/kernels/snake.metal");
var snake_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn snake(x: mlx.mlx_array, alpha: mlx.mlx_array, beta: mlx.mlx_array, up: mlx.mlx_array, down: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!enabled() or !mlx.streamIsGpu(s)) return null;
    const shape = mlx.getShape(x);
    if (shape.len != 3 or shape[2] < 8 or @mod(shape[2], 8) != 0 or shape[1] <= 0) return null;
    const inputs = [_]mlx.mlx_array{ x, alpha, beta, up, down };
    for (inputs) |v| if (mlx.mlx_array_dtype(v) != .float32) return null;
    const c: usize = @intCast(shape[2]);
    if (mlx.mlx_array_size(alpha) != c or mlx.mlx_array_size(beta) != c or mlx.mlx_array_size(up) != 12 or mlx.mlx_array_size(down) != 12) return null;
    if (snake_kernel == null) snake_kernel = try makeKernel("msv_h3_snake", &.{ "x", "alpha", "beta", "up", "down" }, &.{"y"}, SNAKE_SOURCE, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(shape[1] + 31, 32) * 256, @divExact(shape[2], 8), shape[0]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    var out: [1]mlx.mlx_array = undefined;
    try apply(snake_kernel.?, cfg, &inputs, &out, s);
    return out[0];
}

pub fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

/// Runs `kernel`; `outs` receives one handle per declared output.
pub fn apply(kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, arrs: []const mlx.mlx_array, outs: []mlx.mlx_array, s: mlx.mlx_stream) !void {
    const v = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, kernel, v, cfg, s));
    if (mlx.mlx_vector_array_size(o) != outs.len) return error.MetalKernelBadOutputCount;
    var got: usize = 0;
    errdefer for (outs[0..got]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (outs, 0..) |*slot, i| {
        slot.* = mlx.mlx_array_new();
        got = i + 1;
        try mlx.check(mlx.mlx_vector_array_get(slot, o, i));
    }
}

// ── q/k RMSNorm + partial RoPE + head-major layout ──────────────────────────
//
// One simdgroup per (row, head): lane l owns elements [4l, 4l+4) of the 128-wide head. The RMS half
// mirrors MLX's `rms_single_row` at axis 128 (f32 squares in index order, `simd_sum`,
// `precise::rsqrt`, `w * T(x*inv)`); the rotation is the chain's own five-op bf16 sequence
// (x1*cos, x2*sin, subtract, x1*sin, x2*cos, add), each product rounded to T. Pair p couples
// elements p and p+HALF, so the partner lane is HALF/4 away; the tail past 2*HALF passes through.
// v is only transposed. Output [1, H, S, 128] for q, k and v.
pub const QKV_SOURCE = kernelSource("plugins/minimax_h3/kernels/qkv_prep.metal");

var qkv_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const QkvMode = enum { dit, streaming, vae };
const QkvKey = struct { mode: QkvMode, h: c_int, half: c_int, seq: c_int, dt: mlx.mlx_dtype };
var qkv_key: ?QkvKey = null;
var qkv_cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };
var qkv_engaged = false;

pub const Qkv = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

/// The DiT packs Q|K|V in thirds. The VAE interleaves them per head and has no norm weights.
pub fn qkvPrep(mode: QkvMode, qkv: mlx.mlx_array, q_w: mlx.mlx_array, k_w: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, eps: f32, heads: c_int, half: c_int, s: mlx.mlx_stream) !?Qkv {
    if (!enabled() or !mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(qkv);
    if (!eligibleDtype(dt)) return null;
    const hd: c_int = if (mode == .vae) 64 else 128;
    if (mlx.mlx_array_dtype(cos) != dt or mlx.mlx_array_dtype(sin) != dt) return null;
    if (mode != .vae and (mlx.mlx_array_dtype(q_w) != dt or mlx.mlx_array_dtype(k_w) != dt)) return null;
    const sh = mlx.getShape(qkv);
    if (sh.len != 2 or sh[1] != 3 * heads * hd) return null;
    if (half <= 0 or @rem(half, 4) != 0 or half * 2 > hd) return null;
    const seq = sh[0];
    if (mlx.mlx_array_size(cos) != @as(usize, @intCast(seq)) * @as(usize, @intCast(half)) or mlx.mlx_array_size(sin) != mlx.mlx_array_size(cos)) return null;

    const tab_shape = [_]c_int{ seq, half };
    var cos2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos2);
    try mlx.check(mlx.mlx_reshape(&cos2, cos, &tab_shape, 2, s));
    var sin2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sin2);
    try mlx.check(mlx.mlx_reshape(&sin2, sin, &tab_shape, 2, s));

    if (qkv_kernel == null) qkv_kernel = try makeKernel("msv_h3_qkv_prep", &[_][*:0]const u8{ "QKV", "QW", "KW", "COS", "SIN", "eps" }, &[_][*:0]const u8{ "OQ", "OK", "OV" }, QKV_SOURCE, "");
    const key = QkvKey{ .mode = mode, .h = heads, .half = half, .seq = seq, .dt = dt };
    if (qkv_key == null or !std.meta.eql(qkv_key.?, key)) {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ 1, heads, seq, hd };
        for (0..3) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * 3 * heads, seq, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", heads));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HALF", half));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(c, "STREAMING", mode == .streaming));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(c, "VAE", mode == .vae));
        if (qkv_cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(qkv_cfg);
        qkv_cfg = c;
        qkv_key = key;
    }
    // A 0-dim f32 binds `constant float&`; a [1] array would bind a pointer.
    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    var outs: [3]mlx.mlx_array = undefined;
    // The decoder specialization never reads the two norm buffers.
    try apply(qkv_kernel.?, qkv_cfg, &[_]mlx.mlx_array{ qkv, if (mode == .vae) cos2 else q_w, if (mode == .vae) sin2 else k_w, cos2, sin2, eps_a }, &outs, s);
    if (!qkv_engaged) {
        qkv_engaged = true;
        log.info("[minimax-h3] fused q/k norm+rope+layout engaged: rows={d} heads={d} rope={d}\n", .{ seq, heads, half * 2 });
    }
    return .{ .q = outs[0], .k = outs[1], .v = outs[2] };
}

// ── SwiGLU over the fused fc1 output ────────────────────────────────────────
//
// y [S, 2F] = gate | up; out = silu(gate) * up, with silu = x * sigmoid(x) rounded like the chain's
// sigmoid -> multiply -> multiply (each result rounded to T). `sigm` is MLX's own expression.
pub const SWIGLU_HEADER = kernelSource("kernels/dit/swiglu_header.metal");
pub const SWIGLU_SOURCE = kernelSource("plugins/minimax_h3/kernels/swiglu.metal");

var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;
const SwigluKey = struct { rows: c_int, f: c_int, dt: mlx.mlx_dtype };
var swiglu_key: ?SwigluKey = null;
var swiglu_cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };
var swiglu_engaged = false;

/// y [S, 2F] -> [S, F]. Null outside the envelope.
pub fn swiglu(y: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!enabled() or !mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(y);
    if (!eligibleDtype(dt)) return null;
    const sh = mlx.getShape(y);
    if (sh.len != 2 or @rem(sh[1], 8) != 0 or @as(i64, sh[0]) * sh[1] > std.math.maxInt(c_int)) return null;
    const rows = sh[0];
    const f = @divExact(sh[1], 2);
    if (swiglu_kernel == null) swiglu_kernel = try makeKernel("msv_h3_swiglu", &[_][*:0]const u8{"Y"}, &[_][*:0]const u8{"OUT"}, SWIGLU_SOURCE, SWIGLU_HEADER);
    const key = SwigluKey{ .rows = rows, .f = f, .dt = dt };
    if (swiglu_key == null or !std.meta.eql(swiglu_key.?, key)) {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ rows, f };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(rows * f, 4), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "F", f));
        if (swiglu_cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(swiglu_cfg);
        swiglu_cfg = c;
        swiglu_key = key;
    }
    var outs: [1]mlx.mlx_array = undefined;
    try apply(swiglu_kernel.?, swiglu_cfg, &[_]mlx.mlx_array{y}, &outs, s);
    if (!swiglu_engaged) {
        swiglu_engaged = true;
        log.info("[minimax-h3] fused swiglu engaged: rows={d} ffn={d}\n", .{ rows, f });
    }
    return outs[0];
}
