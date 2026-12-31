//! Fused glue for image/video DiT blocks (Krea, Qwen-Image; FLUX.2 on CUDA).
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const cuda = @import("../cuda_launch.zig");
const fused_act = @import("../mlp/fused_activations.zig");

/// q/k/v of one fused projection `y` [L, NT] (columns `q_off`, `k_off`, `v_off`,
/// 128 per head), per-head RMS norm and complex-pair RoPE on q and k, written
/// heads-major for SDPA: q [1, heads, L, 128], k and v [1, kv_heads, L, 128].
/// One launch for what was three column copies, two norms, two RoPE chains and
/// three transposes. `round_norm` rounds the normalized value to y's dtype
/// before RoPE, as an unfused chain in that dtype does.
pub const QkvHeads = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

pub const QKV_SOURCE = kernelSource("kernels/dit/dit_qkv.metal");

var qkv_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const QkvLayout = struct { heads: c_int, kv_heads: c_int, q_off: c_int, k_off: c_int, v_off: c_int };

/// `y` [L, NT] row-contiguous in a float dtype; `qn`/`kn` [128] (any float);
/// `cos`/`sin` f32 holding [L, 64] contiguously.
pub fn qkvHeads(y: mlx.mlx_array, lay: QkvLayout, qn: mlx.mlx_array, kn: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, eps: f32, round_norm: bool, s: mlx.mlx_stream) !QkvHeads {
    const L = mlx.getShape(y)[0];
    const dt = mlx.mlx_array_dtype(y);
    if (qkv_kernel == null) {
        const ins = [_][*:0]const u8{ "y", "qn", "kn", "cs", "sn", "eps" };
        const outs = [_][*:0]const u8{ "q", "k", "vo" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kk = mlx.mlx_fast_metal_kernel_new("msv_dit_qkv_heads", iv, ov, QKV_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        qkv_kernel = kk;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, lay.heads, L, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, lay.kv_heads, L, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, lay.kv_heads, L, 128 }, 4, dt));
    const slots = lay.heads + 2 * lay.kv_heads;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256 * @divTrunc(slots + 7, 8), L, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "W", mlx.mlx_array_dtype(qn)));
    inline for (.{ .{ "H", lay.heads }, .{ "KV", lay.kv_heads }, .{ "QO", lay.q_off }, .{ "KO", lay.k_off }, .{ "VO", lay.v_off } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ROUND", round_norm));
    const e = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(e);
    const inputs = [_]mlx.mlx_array{ y, qn, kn, cos, sin, e };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, qkv_kernel.?, iv, cfg, s));
    var r: [3]mlx.mlx_array = undefined;
    for (&r, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, outs, i));
    }
    return .{ .q = r[0], .k = r[1], .v = r[2] };
}

pub const qkv_cuda: cuda.Kernel = .{
    .name = "msv_dit_qkv_heads",
    .body = kernelSource("kernels/dit/dit_qkv.cu"),
    .header = kernelSource("kernels/dit/dit_qkv_header.cu"),
    .inputs = &.{ "yq", "yk", "yv", "qn", "kn", "cs", "sn", "eps" },
    .outputs = &.{ "q", "k", "vo" },
};

/// `qkvHeads` on CUDA with q, k and v from their own bf16 projections [1, L, *] (one projection may be all three, told
/// apart by `lay`'s offsets). Null off CUDA and outside bf16, 128-wide heads: the caller keeps its chain.
pub fn qkvHeadsCuda(parent: *ops.Graph, y: [3]mlx.mlx_array, lay: QkvLayout, qn: mlx.mlx_array, kn: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, eps: f32) !?QkvHeads {
    if (!cuda.enabled(parent.s)) return null;
    var g = parent.scope();
    defer g.deinit();
    const L = ops.shape(y[0])[1];
    const ends = [3]c_int{ lay.q_off + lay.heads * 128, lay.k_off + lay.kv_heads * 128, lay.v_off + lay.kv_heads * 128 };
    var rows: [3]mlx.mlx_array = undefined;
    for (&rows, y, ends) |*r, a, end| {
        const sh = ops.shape(a);
        if (sh.len != 3 or sh[0] != 1 or sh[1] != L or sh[2] < end or ops.dtype(a) != .bfloat16) return null;
        r.* = try g.reshape(a, &.{ L, sh[2] });
    }
    for ([_]mlx.mlx_array{ qn, kn }) |w| if (ops.dtype(w) != .bfloat16 or mlx.mlx_array_size(w) != 128) return null;
    for ([_]mlx.mlx_array{ cos, sin }) |t| if (ops.dtype(t) != .float32 or mlx.mlx_array_size(t) != @as(usize, @intCast(L)) * 64) return null;
    const kv_shape = [_]c_int{ 1, lay.kv_heads, L, 128 };
    const h = try cuda.launchGraph(&g, qkv_cuda, .{ rows[0], rows[1], rows[2], qn, kn, cos, sin, try g.scalar(eps, .float32) }, .{
        .{ .shape = &.{ 1, lay.heads, L, 128 }, .dtype = .bfloat16 },
        .{ .shape = &kv_shape, .dtype = .bfloat16 },
        .{ .shape = &kv_shape, .dtype = .bfloat16 },
    }, .{ 256 * @divTrunc(lay.heads + 2 * lay.kv_heads + 7, 8), L, 1 }, .{ 256, 1, 1 }, &.{
        .{ "H", lay.heads },  .{ "KV", lay.kv_heads }, .{ "QO", lay.q_off },
        .{ "KO", lay.k_off }, .{ "VO", lay.v_off },
    }, "[dit] fused q/k/v heads kernel engaged: heads={d}/{d} rows={d}\n", .{ lay.heads, lay.kv_heads, L });
    return .{ .q = try parent.keep(h[0]), .k = try parent.keep(h[1]), .v = try parent.keep(h[2]) };
}

pub const attn_swiglu: cuda.Kernel = .{
    .name = "msv_dit_attn_swiglu",
    .body = kernelSource("kernels/dit/attn_swiglu.cu"),
    .inputs = &.{ "at", "y", "sigtab" },
    .outputs = &.{"o"},
};

/// [merged attention | silu(gate) · up] of a parallel block, [1, L, heads·128 + f]: `at` [1, heads, L, 128] as SDPA
/// leaves it, gate and up `f` columns each from `off` in `y` [1, L, *]. The op chain's bits; null off CUDA and outside
/// bf16, 128-wide heads.
pub fn attnSwigluCuda(parent: *ops.Graph, at: mlx.mlx_array, y: mlx.mlx_array, off: c_int, f: c_int) !?mlx.mlx_array {
    if (!cuda.enabled(parent.s)) return null;
    const ash = ops.shape(at);
    const ysh = ops.shape(y);
    if (ops.dtype(at) != .bfloat16 or ops.dtype(y) != .bfloat16 or ash.len != 4 or ysh.len != 3) return null;
    if (ash[0] != 1 or ysh[0] != 1 or ash[3] != 128 or ash[2] != ysh[1] or @rem(f, 8) != 0 or ysh[2] < off + 2 * f) return null;
    var g = parent.scope();
    defer g.deinit();
    const width = ash[1] * 128 + f;
    const blocks = @divTrunc(@divExact(width, 8) + 255, 256);
    const table = try fused_act.sigmoidTableFor(g.s, .bfloat16);
    const o = try cuda.launchGraph(&g, attn_swiglu, .{ at, try g.reshape(y, &.{ ysh[1], ysh[2] }), table }, .{.{ .shape = &.{ 1, ysh[1], width }, .dtype = .bfloat16 }}, .{ blocks * 256, ysh[1], 1 }, .{ 256, 1, 1 }, &.{ .{ "H", ash[1] }, .{ "F", f }, .{ "OFF", off } }, "[dit] fused attention + SwiGLU row kernel engaged: {d} columns\n", .{width});
    return try parent.keep(o[0]);
}

// ── tests ──

const kit = @import("testkit.zig");
const rope = @import("rope.zig");
const parity = @import("../../testing/parity.zig");

test "dit qkv heads: the CUDA kernel is the norm + RoPE chain, from one projection or three" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const L = 7;
    const angle = try kit.randn(&g, &.{ 1, 1, L, 64 }, 1, .float32, 1);
    const cos = try g.cos(angle);
    const sin = try g.sin(angle);
    const qn = try kit.randn(&g, &.{128}, 3, .bfloat16, 1);
    const kn = try kit.randn(&g, &.{128}, 4, .bfloat16, 1);
    // q 3 heads, k and v 2, and a tail the kernel must not read.
    const lay: QkvLayout = .{ .heads = 3, .kv_heads = 2, .q_off = 0, .k_off = 384, .v_off = 640 };
    const y = try kit.randn(&g, &.{ 1, L, 960 }, 5, .bfloat16, 1);
    const parts = [3]mlx.mlx_array{ try g.sliceAxis(y, 2, 0, 384), try g.sliceAxis(y, 2, 384, 640), try g.sliceAxis(y, 2, 640, 896) };
    const h = (try qkvHeadsCuda(&g, @splat(y), lay, qn, kn, cos, sin, 1e-5)).?;
    const h3 = (try qkvHeadsCuda(&g, parts, .{ .heads = 3, .kv_heads = 2, .q_off = 0, .k_off = 0, .v_off = 0 }, qn, kn, cos, sin, 1e-5)).?;
    var chain: [3]mlx.mlx_array = undefined;
    for (&chain, parts, [_]c_int{ 3, 2, 2 }, [_]?mlx.mlx_array{ qn, kn, null }) |*o, p, heads, norm| {
        const t = try g.transpose(try g.reshape(p, &.{ 1, L, heads, 128 }), &.{ 0, 2, 1, 3 });
        o.* = if (norm) |w| try rope.ropePairs(&g, try g.astype(try g.rmsNorm(try g.astype(t, .float32), w, 1e-5), .bfloat16), cos, sin, .bfloat16) else t;
    }
    for ([_][3]mlx.mlx_array{ .{ h.q, h.k, h.v }, .{ h3.q, h3.k, h3.v } }) |got| {
        try ops.expectBitEqual(got[2], chain[2]);
        // One bf16 step below 16: a value at a rounding tie may fall the other way.
        for (got[0..2], chain[0..2]) |a, b| try std.testing.expect(try parity.maxAbsDiffF32(a, b, s) <= 0.0625);
    }
    // Outside its envelope the caller keeps the chain.
    try std.testing.expect(try qkvHeadsCuda(&g, @splat(try g.astype(y, .float32)), lay, qn, kn, cos, sin, 1e-5) == null);
    try std.testing.expect(try qkvHeadsCuda(&g, @splat(parts[0]), lay, qn, kn, cos, sin, 1e-5) == null);
}

test "dit attn + swiglu: the CUDA kernel is the merge, SwiGLU and concat chain bit for bit" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const L = 5;
    const at = try kit.randn(&g, &.{ 1, 3, L, 128 }, 1, .bfloat16, 1);
    const y = try kit.randn(&g, &.{ 1, L, 100 + 2 * 264 + 12 }, 2, .bfloat16, 3);
    const got = (try attnSwigluCuda(&g, at, y, 100, 264)).?;
    const act = try g.mul(try g.silu(try g.sliceAxis(y, 2, 100, 364)), try g.sliceAxis(y, 2, 364, 628));
    const merged = try g.reshape(try g.transpose(at, &.{ 0, 2, 1, 3 }), &.{ 1, L, 384 });
    try ops.expectBitEqual(got, try g.concat(&.{ merged, act }, 2));
    try std.testing.expect(try attnSwigluCuda(&g, at, y, 200, 264) == null);
}
