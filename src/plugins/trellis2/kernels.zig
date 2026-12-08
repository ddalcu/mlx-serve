//! TRELLIS.2's fused DiT glue, one launch each: bias + per-head QK norm + RoPE + heads-major split, bias + GELU.
//! Each computes in f32 and rounds once; null where the stream, shape or dtype is outside it (the caller keeps the
//! op chain).

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");

const S = mlx.mlx_stream;
const A = mlx.mlx_array;

pub const QKV_SOURCE = kernelSource("plugins/trellis2/kernels/qkv_heads.metal");
pub const BIAS_GELU_SOURCE = kernelSource("plugins/trellis2/kernels/bias_gelu.metal");

pub const HEAD: c_int = 128;

var qkv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var bias_gelu_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn kernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn floatDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Launches `k` over `inputs`; `outs` shapes in order, template `T` = `dt` plus `ints`.
fn run(k: mlx.mlx_fast_metal_kernel, inputs: []const A, outs: []const []const c_int, dt: mlx.mlx_dtype, grid: [2]c_int, tg: c_int, ints: []const struct { [*:0]const u8, c_int }, extra: anytype, results: []A, s: S) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |sh| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    inline for (extra) |kv| switch (@TypeOf(kv[1])) {
        bool => try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, kv[0], kv[1])),
        mlx.mlx_dtype => try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, kv[0], kv[1])),
        else => unreachable,
    };
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    for (results, 0..) |*r, i| {
        r.* = mlx.mlx_array_new();
        errdefer for (results[0..i]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        try mlx.check(mlx.mlx_vector_array_get(r, ov, i));
    }
}

pub const Qkv = struct { q: A, k: A, v: A };

/// `y` `[L, (H + 2 KV) * 128]` (a projection's output without its `bias`), q heads then k heads then v heads:
/// bias add, per-head L2 norm times `gq` / `gk` `[H or KV, 128]`, and, with `cs` / `sn` `[L, 128]` f32, the
/// RoPE table, written heads-major `q [1, H, L, 128]`, `k` and `v [1, KV, L, 128]`. A side with no heads (cross
/// attention's q alone, k and v alone) comes back as a one-row placeholder to free.
pub fn qkvHeads(y: A, bias: A, gq: A, gk: A, rope: ?[2]A, h: c_int, kv: c_int, eps: f32, s: S) !?Qkv {
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(y);
    const dt = mlx.mlx_array_dtype(y);
    if (sh.len != 2 or sh[1] != (h + 2 * kv) * HEAD or !floatDtype(dt) or mlx.mlx_array_dtype(bias) != dt) return null;
    const l = sh[0];
    const kern = try kernel(&qkv_kernel, "msv_t2_qkv_heads", &.{ "y", "bias", "gq", "gk", "cs", "sn", "eps" }, &.{ "q", "k", "vo" }, QKV_SOURCE);
    const e = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(e);
    const dummy = [_]A{ gq, gq };
    const tabs = rope orelse dummy;
    const inputs = [_]A{ y, bias, gq, gk, tabs[0], tabs[1], e };
    const none = [_]c_int{ 1, 1, 1, HEAD };
    const qs = [_]c_int{ 1, h, l, HEAD };
    const ks = [_]c_int{ 1, kv, l, HEAD };
    var r: [3]A = undefined;
    try run(kern, &inputs, &.{ if (h > 0) &qs else &none, if (kv > 0) &ks else &none, if (kv > 0) &ks else &none }, dt, .{ 256 * @divTrunc(h + 2 * kv + 7, 8), l }, 256, &.{ .{ "H", h }, .{ "KV", kv } }, .{ .{ "ROPE", rope != null }, .{ "W", mlx.mlx_array_dtype(gq) } }, &r, s);
    return .{ .q = r[0], .k = r[1], .v = r[2] };
}

/// Cross attention's queries alone: `y` `[L, H * 128]` (a projection's output without its `bias`), bias add and per-head
/// L2 norm times `gamma` `[H, 128]`, written heads-major `[1, H, L, 128]`.
pub fn crossQ(y: A, bias: A, gamma: A, h: c_int, eps: f32, s: S) !?A {
    const r = (try qkvHeads(y, bias, gamma, gamma, null, h, 0, eps, s)) orelse return null;
    _ = mlx.mlx_array_free(r.k);
    _ = mlx.mlx_array_free(r.v);
    return r.q;
}

/// Cross attention's keys and values alone: `y` `[Lc, 2 * H * 128]`, the key half normed by `gamma`, both heads-major
/// `[1, H, Lc, 128]`.
pub fn crossKv(y: A, bias: A, gamma: A, h: c_int, eps: f32, s: S) !?struct { k: A, v: A } {
    const r = (try qkvHeads(y, bias, gamma, gamma, null, 0, h, eps, s)) orelse return null;
    _ = mlx.mlx_array_free(r.q);
    return .{ .k = r.k, .v = r.v };
}

/// `gelu_tanh(y + b)` over `[L, C]`, C a multiple of 4.
pub fn biasGelu(y: A, b: A, s: S) !?A {
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(y);
    const dt = mlx.mlx_array_dtype(y);
    if (sh.len != 2 or @rem(sh[1], 4) != 0 or !floatDtype(dt) or mlx.mlx_array_dtype(b) != dt) return null;
    const kern = try kernel(&bias_gelu_kernel, "msv_t2_bias_gelu", &.{ "y", "b" }, &.{"o"}, BIAS_GELU_SOURCE);
    var r: [1]A = undefined;
    const n4: c_int = @intCast(@divExact(@as(usize, @intCast(sh[0])) * @as(usize, @intCast(sh[1])), 4));
    try run(kern, &.{ y, b }, &.{sh}, dt, .{ @divTrunc(n4 + 255, 256) * 256, 1 }, 256, &.{}, .{}, &r, s);
    return r[0];
}
