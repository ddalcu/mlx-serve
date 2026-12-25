//! Symmetric INT8 (gs=16, FP16 scales, zero bias) packed-KV attention kernels:
//! decode (`qkv_dec_sym8`, `qkv_dec_mma_sym8`), verify (`qkv_verify_sym8`), and NAX (`qkv_mpp_sym8`).

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const verifyQmmTile = @import("../linear/verify_qmm_nax.zig").verifyQmmTile;
const kv_quant = @import("kv_quant.zig");
const DenseKVView = @import("kv_view.zig").DenseKVView;
const kv_attn = @import("kv_quant_attn.zig");

const QKV_DEC_NT: c_int = 128;
pub const QKV_MPP_SYM8_MAX_MPAD: c_int = 64;

pub const QKV_DEC_SYM8_KERNEL_SOURCE = kernelSource("kernels/attention/qkv_dec_sym8.metal");
pub const QKV_DEC_MMA_SYM8_KERNEL_SOURCE = kernelSource("kernels/attention/qkv_dec_mma_sym8.metal");
pub const QKV_VERIFY_SYM8_KERNEL_SOURCE = kernelSource("kernels/attention/qkv_verify_sym8.metal");
pub const QKV_MPP_SYM8_KERNEL_SOURCE = kernelSource("kernels/attention/qkv_mpp_sym8.metal");

var qkv_dec_sym8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qkv_dec_mma_sym8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qkv_ver_sym8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qkv_mpp_sym8_kernel: ?mlx.mlx_fast_metal_kernel = null;

const QkvDecSym8CfgKey = struct {
    hq: c_int,
    dk: c_int,
    dv: c_int,
    gs: u32,
    gqa: c_int,
    nblk: c_int,
    mask: u8,
    dtype: mlx.mlx_dtype,
};
const QkvDecMmaSym8CfgKey = struct {
    hq: c_int,
    hkv: c_int,
    dk: c_int,
    dv: c_int,
    gs: u32,
    gqa: c_int,
    nsplit: c_int,
    mask: u8,
    dtype: mlx.mlx_dtype,
};
const QkvVerSym8CfgKey = struct {
    hq: c_int,
    dk: c_int,
    dv: c_int,
    gs: u32,
    gqa: c_int,
    tq: c_int,
    nblk: c_int,
    dtype: mlx.mlx_dtype,
};
const QkvMppSym8CfgKey = struct {
    hq: c_int,
    dk: c_int,
    gs: u32,
    gqa: c_int,
    tq: c_int,
    nsplit: c_int,
    dtype: mlx.mlx_dtype,
};

pub var qkv_dec_sym8_cfg_cache: KernelCfgCache(QkvDecSym8CfgKey, 1, 8) = .{};
pub var qkv_dec_mma_sym8_cfg_cache: KernelCfgCache(QkvDecMmaSym8CfgKey, 1, 8) = .{};
var qkv_ver_sym8_cfgs: [@intCast(kv_attn.QKV_VERIFY_MAX_TQ + 1)]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var qkv_ver_sym8_cfg_keys: [@intCast(kv_attn.QKV_VERIFY_MAX_TQ + 1)]QkvVerSym8CfgKey = @splat(std.mem.zeroes(QkvVerSym8CfgKey));
var qkv_mpp_sym8_cfgs: [@intCast(kv_attn.QKV_VERIFY_MAX_TQ + 1)]?mlx.mlx_fast_metal_kernel_config = @splat(null);
var qkv_mpp_sym8_cfg_keys: [@intCast(kv_attn.QKV_VERIFY_MAX_TQ + 1)]QkvMppSym8CfgKey = @splat(std.mem.zeroes(QkvMppSym8CfgKey));

var qkv_dec_sym8_engaged: bool = false;
var qkv_dec_mma_sym8_engaged: bool = false;
var qkv_ver_sym8_engaged_mask: u16 = 0;
var qkv_mpp_sym8_engaged: bool = false;
pub var qkv_dec_mma_sym8_calls: usize = 0;

/// Threadgroup block length along KV for `qkv_dec_sym8`: prefers <= 10 KiB for residency,
/// then relaxes to 16/24 KiB so wider GQA (e.g. gqa=8, dk=256) stays eligible.
pub fn qkvDecSym8BlockFor(gqa: c_int, dk: c_int) ?c_int {
    const cands = [_]c_int{ 512, 256, 128, 64 };
    inline for (.{ 10_000, 16_000, 24_000 }) |cap_bytes| {
        for (cands) |b| {
            const bytes: i64 = @as(i64, gqa) * @as(i64, b) * 4 + @as(i64, gqa) * @as(i64, dk) * 4 + QKV_DEC_NT * 4 + 256;
            if (bytes <= cap_bytes) return b;
        }
    }
    return null;
}

fn kernelNamed(
    cache: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    inputs: []const [*:0]const u8,
    outputs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (cache.*) |k| return k;
    const in_vec = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    cache.* = k;
    return k;
}

fn validSym8View(view: *const DenseKVView) bool {
    if (!view.isSym8()) return false;
    if (view.bits != 8 or view.group_size != kv_quant.sym_i8_group_size) return false;
    if (mlx.mlx_array_dtype(view.k_triple_q) != .uint32 or mlx.mlx_array_dtype(view.v_triple_q) != .uint32) return false;
    if (mlx.mlx_array_dtype(view.k_triple_scales) != .float16 or mlx.mlx_array_dtype(view.v_triple_scales) != .float16) return false;
    return true;
}

fn decodeMmaSym8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: *const DenseKVView,
    scale: f32,
    mask: ?mlx.mlx_array,
    mask_kind: u8,
    sinks: ?mlx.mlx_array,
    h_q: c_int,
    h_kv: c_int,
    dk: c_int,
    dv: c_int,
    t_k: c_int,
    qdt: mlx.mlx_dtype,
) !mlx.mlx_array {
    const kernel = try kernelNamed(
        &qkv_dec_mma_sym8_kernel,
        "qkv_attn_dec_mma_sym8",
        &.{ "q", "kq", "ksc", "vq", "vsc", "scl", "tk", "msk" },
        &.{ "m_out", "l_out", "o_out" },
        QKV_DEC_MMA_SYM8_KERNEL_SOURCE,
        "#include <metal_simdgroup_matrix>\n",
    );
    const gqa = @divExact(h_q, h_kv);
    const nsplit = kv_attn.qkvDecMmaSplits(t_k);
    const key = QkvDecMmaSym8CfgKey{
        .hq = h_q,
        .hkv = h_kv,
        .dk = dk,
        .dv = dv,
        .gs = view.group_size,
        .gqa = gqa,
        .nsplit = nsplit,
        .mask = mask_kind,
        .dtype = qdt,
    };
    const dec_cfg: mlx.mlx_fast_metal_kernel_config = if (qkv_dec_mma_sym8_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const ml_shape = [_]c_int{ h_q, nsplit };
        const o_shape = [_]c_int{ h_q, nsplit, dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, QKV_DEC_NT, h_kv, nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, QKV_DEC_NT, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", qdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", @intCast(view.group_size)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DV", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HAS_MASK", mask_kind));
        qkv_dec_mma_sym8_cfg_cache.put(key, .{config});
        break :blk config;
    };
    const one = [_]c_int{1};
    const scl = mlx.mlx_array_new_data(&[_]f32{scale}, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const tk = mlx.mlx_array_new_data(&[_]i32{t_k}, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tk);
    const inputs_arr = [_]mlx.mlx_array{
        q,
        view.k_triple_q,
        view.k_triple_scales,
        view.v_triple_q,
        view.v_triple_scales,
        scl,
        tk,
        mask orelse kv_attn.cachedZeroF32(),
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, dec_cfg, s));
    var parts: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (parts) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&parts, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, outputs_vec, i));
    const o_t = try kv_attn.mergeFusedSinks(s, parts[0], parts[1], parts[2], qdt, sinks);
    defer _ = mlx.mlx_array_free(o_t);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, o_t, &[_]c_int{ 1, h_q, 1, dv }, 4, s));
    qkv_dec_mma_sym8_calls += 1;
    if (!qkv_dec_mma_sym8_engaged) {
        qkv_dec_mma_sym8_engaged = true;
        log.info("[kv-attn] sym8 decode kernel (simdgroup matrix) engaged: gs={d} DK={d} DV={d} Hq={d} Hkv={d} splits={d} mask={d} sinks={}\n", .{ view.group_size, dk, dv, h_q, h_kv, nsplit, mask_kind, sinks != null });
    }
    return out;
}

/// Solo decode split-K for `sym_i8` (`gs=16`, FP16 scales, zero bias), optional mask (additive or bool) & sinks.
pub fn decodeKernelSym8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: *const DenseKVView,
    scale: f32,
    mask_mode: []const u8,
    mask_in: mlx.mlx_array,
    sinks_in: ?mlx.mlx_array,
) !?mlx.mlx_array {
    if (!validSym8View(view)) return null;
    if (mlx.mlx_array_ndim(q) != 4) return null;
    const qs = mlx.getShape(q);
    if (qs[0] != 1 or qs[2] != 1) return null;
    const qdt = mlx.mlx_array_dtype(q);
    if (qdt != .bfloat16 and qdt != .float16 and qdt != .float32) return null;
    if (mlx.mlx_array_ndim(view.k_triple_q) != 4 or mlx.mlx_array_ndim(view.v_triple_q) != 4) return null;
    const ks = mlx.getShape(view.k_triple_q);
    const vs = mlx.getShape(view.v_triple_q);
    const dk: c_int = ks[3] * 4;
    const dv: c_int = vs[3] * 4;
    if (qs[3] != dk) return null;
    if (@rem(dk, 32) != 0 or @rem(dv, 32) != 0) return null;
    const gs: c_int = @intCast(view.group_size);
    if (@rem(dk, gs) != 0 or @rem(dv, gs) != 0) return null;
    const h_q: c_int = qs[1];
    const h_kv: c_int = ks[1];
    if (h_kv <= 0 or @rem(h_q, h_kv) != 0) return null;
    if (vs[1] != h_kv or vs[2] != ks[2] or ks[0] != 1 or vs[0] != 1) return null;
    const gqa: c_int = @divExact(h_q, h_kv);
    const t_k: c_int = ks[2];
    if (t_k <= 0) return null;
    const ksc_sh = mlx.getShape(view.k_triple_scales);
    const vsc_sh = mlx.getShape(view.v_triple_scales);
    if (ksc_sh.len != 4 or vsc_sh.len != 4) return null;
    if (ksc_sh[3] != @divExact(dk, gs) or vsc_sh[3] != @divExact(dv, gs)) return null;
    if (ksc_sh[1] != h_kv or ksc_sh[2] != t_k or vsc_sh[1] != h_kv or vsc_sh[2] != t_k) return null;

    var mask_kind: u8 = 0;
    var mask_arr = mask_in;
    var sinks: ?mlx.mlx_array = null;
    if (std.mem.eql(u8, mask_mode, "array")) {
        if (mask_in.ctx == null) return null;
        const msize = mlx.mlx_array_size(mask_in);
        const is_bool = mlx.mlx_array_dtype(mask_in) == .bool_;
        if (msize == @as(usize, @intCast(t_k))) {
            mask_kind = if (is_bool) 3 else 1;
        } else if (msize == @as(usize, @intCast(h_q)) * @as(usize, @intCast(t_k))) {
            mask_kind = if (is_bool) 4 else 2;
        } else return null;
    } else if (!std.mem.eql(u8, mask_mode, "") and !std.mem.eql(u8, mask_mode, "causal")) {
        return null;
    }
    if (sinks_in) |sk| {
        if (sk.ctx == null or mlx.mlx_array_size(sk) != @as(usize, @intCast(h_q))) return null;
    }

    const mma_ahead_of_mpp = kv_attn.qkv_dec_mma_override orelse (kv_attn.qkvDecMmaEnabled() and (sinks_in != null or verifyQmmTile() != .nax));
    if (!kv_attn.qkvVerifyForced() and mask_kind == 0 and sinks_in == null and kv_attn.qkvMppWins(1, t_k) and !mma_ahead_of_mpp) {
        if (try mppKernelSym8(s, q, view, scale, mask_mode)) |o| return o;
    }

    var owned: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (mask_kind != 0) {
        try mlx.check(mlx.mlx_contiguous(&owned[0], mask_in, false, s));
        mask_arr = owned[0];
    }
    if (sinks_in) |sk| {
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, sk, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&owned[1], f, false, s));
        sinks = owned[1];
    }

    const mma_allow = kv_attn.qkv_dec_mma_override orelse kv_attn.qkvDecMmaEnabled();
    if (mma_allow and kv_attn.qkvDecMmaFits(gqa, dk, dv, gs)) {
        return try decodeMmaSym8(s, q, view, scale, if (mask_kind != 0) mask_arr else null, mask_kind, sinks, h_q, h_kv, dk, dv, t_k, qdt);
    }

    const kernel = kernelNamed(
        &qkv_dec_sym8_kernel,
        "qkv_attn_dec_sym8",
        &.{ "q", "kq", "ksc", "vq", "vsc", "scl", "tk", "msk" },
        &.{ "m_out", "l_out", "o_out" },
        QKV_DEC_SYM8_KERNEL_SOURCE,
        "",
    ) catch return null;
    const block = qkvDecSym8BlockFor(gqa, dk) orelse return null;
    const nblk: c_int = @divTrunc(t_k + block - 1, block);

    const key = QkvDecSym8CfgKey{
        .hq = h_q,
        .dk = dk,
        .dv = dv,
        .gs = view.group_size,
        .gqa = gqa,
        .nblk = nblk,
        .mask = mask_kind,
        .dtype = qdt,
    };
    const dec_cfg: mlx.mlx_fast_metal_kernel_config = if (qkv_dec_sym8_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const ml_shape = [_]c_int{ h_q, nblk };
        const o_shape = [_]c_int{ h_q, nblk, dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, QKV_DEC_NT, h_kv, nblk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, QKV_DEC_NT, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", qdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DV", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BLOCK", block));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "HAS_MASK", mask_kind));
        qkv_dec_sym8_cfg_cache.put(key, .{config});
        break :blk config;
    };

    const one = [_]c_int{1};
    const scl = mlx.mlx_array_new_data(&[_]f32{scale}, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const tk = mlx.mlx_array_new_data(&[_]i32{t_k}, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tk);
    const inputs_arr = [_]mlx.mlx_array{
        q,
        view.k_triple_q,
        view.k_triple_scales,
        view.v_triple_q,
        view.v_triple_scales,
        scl,
        tk,
        if (mask_kind != 0) mask_arr else kv_attn.cachedZeroF32(),
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, dec_cfg, s));
    const o_t = try kv_attn.qkvMergePartials(s, outputs_vec, qdt, sinks);
    defer _ = mlx.mlx_array_free(o_t);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, o_t, &[_]c_int{ 1, h_q, 1, dv }, 4, s));
    if (!qkv_dec_sym8_engaged) {
        qkv_dec_sym8_engaged = true;
        log.info("[kv-attn] sym8 decode kernel engaged: gs={d} DK={d} DV={d} Hq={d} Hkv={d} block={d} mask={d} sinks={}\n", .{ view.group_size, dk, dv, h_q, h_kv, block, mask_kind, sinks != null });
    }
    return out;
}

/// Verify-width (`t_q = 2..8`, causal) packed attention for `sym_i8`: MPP/NAX when eligible, else Metal 3 block-parallel.
pub fn verifyKernelSym8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    view: *const DenseKVView,
    scale: f32,
    mask_mode: []const u8,
) !?mlx.mlx_array {
    if (!validSym8View(view)) return null;
    if (!kv_attn.qkvVerifyForced() and mlx.mlx_array_ndim(q) == 4 and mlx.mlx_array_ndim(view.k_triple_q) == 4) {
        if (kv_attn.qkvMppWins(mlx.getShape(q)[2], mlx.getShape(view.k_triple_q)[2])) {
            if (try mppKernelSym8(s, q, view, scale, mask_mode)) |o| return o;
        }
    }
    if (!kv_attn.qkvVerifyKernelEnabled()) return null;
    if (mlx.mlx_array_ndim(q) != 4) return null;
    const qs = mlx.getShape(q);
    const t_q: c_int = qs[2];
    if (qs[0] != 1 or t_q < 2 or t_q > kv_attn.QKV_VERIFY_MAX_TQ) return null;
    if (!std.mem.eql(u8, mask_mode, "causal")) return null;
    const qdt = mlx.mlx_array_dtype(q);
    if (qdt != .bfloat16 and qdt != .float16 and qdt != .float32) return null;
    if (mlx.mlx_array_ndim(view.k_triple_q) != 4 or mlx.mlx_array_ndim(view.v_triple_q) != 4) return null;
    const ks = mlx.getShape(view.k_triple_q);
    const vs = mlx.getShape(view.v_triple_q);
    const dk: c_int = ks[3] * 4;
    const dv: c_int = vs[3] * 4;
    if (qs[3] != dk) return null;
    if (@rem(dk, 32) != 0 or @rem(dv, 32) != 0) return null;
    if (dk > 256) return null;
    const gs: c_int = @intCast(view.group_size);
    if (@rem(dk, gs) != 0 or @rem(dv, gs) != 0) return null;
    const h_q: c_int = qs[1];
    const h_kv: c_int = ks[1];
    if (h_kv <= 0 or @rem(h_q, h_kv) != 0) return null;
    if (vs[1] != h_kv or vs[2] != ks[2] or ks[0] != 1 or vs[0] != 1) return null;
    const gqa: c_int = @divExact(h_q, h_kv);
    const lq: c_int = gqa * t_q;
    if (lq > QKV_DEC_NT) return null;
    if (!kv_attn.qkvVerifyRowsPay(gqa, t_q) and !kv_attn.qkvVerifyForced()) return null;
    const t_k: c_int = ks[2];
    if (t_k < t_q) return null;
    const ksc_sh = mlx.getShape(view.k_triple_scales);
    const vsc_sh = mlx.getShape(view.v_triple_scales);
    if (ksc_sh.len != 4 or vsc_sh.len != 4) return null;
    if (ksc_sh[3] != @divExact(dk, gs) or vsc_sh[3] != @divExact(dv, gs)) return null;
    if (ksc_sh[1] != h_kv or ksc_sh[2] != t_k or vsc_sh[1] != h_kv or vsc_sh[2] != t_k) return null;

    const kernel = kernelNamed(
        &qkv_ver_sym8_kernel,
        "qkv_attn_verify_sym8",
        &.{ "q", "kq", "ksc", "vq", "vsc", "scl", "tk" },
        &.{ "m_out", "l_out", "o_out" },
        QKV_VERIFY_SYM8_KERNEL_SOURCE,
        "",
    ) catch return null;
    const block = kv_attn.qkvVerifyBlockFor(gqa, t_q) orelse return null;
    const nblk: c_int = @divTrunc(t_k + block - 1, block);

    const slot: usize = @intCast(t_q);
    const key = QkvVerSym8CfgKey{
        .hq = h_q,
        .dk = dk,
        .dv = dv,
        .gs = view.group_size,
        .gqa = gqa,
        .tq = t_q,
        .nblk = nblk,
        .dtype = qdt,
    };
    if (qkv_ver_sym8_cfgs[slot] == null or !std.meta.eql(qkv_ver_sym8_cfg_keys[slot], key)) {
        if (qkv_ver_sym8_cfgs[slot]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const rows_total: c_int = h_q * t_q;
        const ml_shape = [_]c_int{ rows_total, nblk };
        const o_shape = [_]c_int{ rows_total, nblk, dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, QKV_DEC_NT, h_kv, nblk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, QKV_DEC_NT, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", qdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DV", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TQ", t_q));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "BLOCK", block));
        qkv_ver_sym8_cfgs[slot] = config;
        qkv_ver_sym8_cfg_keys[slot] = key;
    }

    const one = [_]c_int{1};
    const scl = mlx.mlx_array_new_data(&[_]f32{scale}, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const tk = mlx.mlx_array_new_data(&[_]i32{t_k}, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tk);
    const inputs_arr = [_]mlx.mlx_array{
        q,
        view.k_triple_q,
        view.k_triple_scales,
        view.v_triple_q,
        view.v_triple_scales,
        scl,
        tk,
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, qkv_ver_sym8_cfgs[slot].?, s));
    const o_t = try kv_attn.qkvMergePartials(s, outputs_vec, qdt, null);
    defer _ = mlx.mlx_array_free(o_t);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, o_t, &[_]c_int{ 1, h_q, t_q, dv }, 4, s));
    const bit: u16 = @as(u16, 1) << @intCast(t_q);
    if (qkv_ver_sym8_engaged_mask & bit == 0) {
        qkv_ver_sym8_engaged_mask |= bit;
        log.info("[kv-attn] sym8 verify kernel engaged: Tq={d} gs={d} DK={d} DV={d} Hq={d} Hkv={d} block={d}\n", .{ t_q, view.group_size, dk, dv, h_q, h_kv, block });
    }
    return out;
}

/// Metal 4 MPP/NAX `matmul2d` packed-KV attention for `sym_i8` (`D=256`, `gs=16`, `t_q = 1..8`, `MPAD <= 64`).
pub fn mppKernelSym8(
    s: mlx.mlx_stream,
    q_in: mlx.mlx_array,
    view: *const DenseKVView,
    scale: f32,
    mask_mode: []const u8,
) !?mlx.mlx_array {
    if (verifyQmmTile() == .off) return null;
    if (!validSym8View(view)) return null;
    if (mlx.mlx_array_ndim(q_in) != 4) return null;
    const qs = mlx.getShape(q_in);
    const t_q: c_int = qs[2];
    if (qs[0] != 1 or t_q < 1 or t_q > kv_attn.QKV_VERIFY_MAX_TQ) return null;
    const causal = std.mem.eql(u8, mask_mode, "causal");
    if (!causal and !(t_q == 1 and mask_mode.len == 0)) return null;
    const qdt = mlx.mlx_array_dtype(q_in);
    if (qdt != .bfloat16 and qdt != .float16) return null;
    if (mlx.mlx_array_ndim(view.k_triple_q) != 4 or mlx.mlx_array_ndim(view.v_triple_q) != 4) return null;
    const ks = mlx.getShape(view.k_triple_q);
    const vs = mlx.getShape(view.v_triple_q);
    const dk: c_int = ks[3] * 4;
    if (qs[3] != dk or vs[3] != ks[3] or dk != 256) return null;
    const gs: c_int = @intCast(view.group_size);
    const h_q: c_int = qs[1];
    const h_kv: c_int = ks[1];
    if (h_kv <= 0 or @rem(h_q, h_kv) != 0 or vs[1] != h_kv or vs[2] != ks[2] or ks[0] != 1 or vs[0] != 1) return null;
    const gqa: c_int = @divExact(h_q, h_kv);
    const real_rows: c_int = gqa * t_q;
    const m_rows: c_int = @divTrunc(real_rows + 7, 8) * 8;
    if (m_rows > QKV_MPP_SYM8_MAX_MPAD) return null;
    const t_k: c_int = ks[2];
    if (t_k < t_q) return null;
    const ksc_sh = mlx.getShape(view.k_triple_scales);
    const vsc_sh = mlx.getShape(view.v_triple_scales);
    if (ksc_sh.len != 4 or vsc_sh.len != 4) return null;
    if (ksc_sh[3] != @divExact(dk, gs) or vsc_sh[3] != @divExact(dk, gs)) return null;
    if (ksc_sh[1] != h_kv or ksc_sh[2] != t_k or vsc_sh[1] != h_kv or vsc_sh[2] != t_k) return null;

    const kernel = kernelNamed(
        &qkv_mpp_sym8_kernel,
        "msv_qkv_mpp_sym8",
        &.{ "q", "kq", "ksc", "vq", "vsc", "scl", "tk" },
        &.{ "m_out", "l_out", "o_out" },
        QKV_MPP_SYM8_KERNEL_SOURCE,
        kv_attn.QSA_SCORE_KERNEL_HEADER,
    ) catch return null;

    const nsplit = kv_attn.qkvMppSplits(t_k);
    const slot: usize = @intCast(t_q);
    const key = QkvMppSym8CfgKey{
        .hq = h_q,
        .dk = dk,
        .gs = view.group_size,
        .gqa = gqa,
        .tq = t_q,
        .nsplit = nsplit,
        .dtype = qdt,
    };
    if (qkv_mpp_sym8_cfgs[slot] == null or !std.meta.eql(qkv_mpp_sym8_cfg_keys[slot], key)) {
        if (qkv_mpp_sym8_cfgs[slot]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const ml_shape = [_]c_int{ h_kv, nsplit, m_rows };
        const o_shape = [_]c_int{ h_kv, nsplit, m_rows, dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ml_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &o_shape, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256, h_kv, nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", qdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GS", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "DK", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "GQA", gqa));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "TQ", t_q));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "MPAD", m_rows));
        qkv_mpp_sym8_cfgs[slot] = config;
        qkv_mpp_sym8_cfg_keys[slot] = key;
    }

    var q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q3);
    try mlx.check(mlx.mlx_reshape(&q3, q_in, &[_]c_int{ h_kv, real_rows, dk }, 3, s));
    var qp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qp);
    {
        const zero = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero);
        const axes = [_]c_int{1};
        const lo = [_]c_int{0};
        const hi = [_]c_int{m_rows - real_rows};
        try mlx.check(mlx.mlx_pad(&qp, q3, &axes, 1, &lo, 1, &hi, 1, zero, "constant", s));
    }
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_contiguous(&q, qp, false, s));
    const one = [_]c_int{1};
    const scl = mlx.mlx_array_new_data(&[_]f32{scale}, &one, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const tk = mlx.mlx_array_new_data(&[_]i32{t_k}, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(tk);
    const inputs_arr = [_]mlx.mlx_array{
        q,
        view.k_triple_q,
        view.k_triple_scales,
        view.v_triple_q,
        view.v_triple_scales,
        scl,
        tk,
    };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, qkv_mpp_sym8_cfgs[slot].?, s));

    var parts: [3]mlx.mlx_array = undefined;
    var n_parts: usize = 0;
    defer for (parts[0..n_parts]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (0..3) |i| {
        var raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_vector_array_get(&raw, outputs_vec, i));
        var sw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sw);
        const ax4 = [_]c_int{ 0, 2, 1, 3 };
        try mlx.check(mlx.mlx_transpose_axes(&sw, raw, &ax4, if (i == 2) 4 else 3, s));
        var cut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cut);
        const start = [_]c_int{ 0, 0, 0, 0 };
        const stop = [_]c_int{ h_kv, real_rows, nsplit, dk };
        const strd = [_]c_int{ 1, 1, 1, 1 };
        const nd: usize = if (i == 2) 4 else 3;
        try mlx.check(mlx.mlx_slice(&cut, sw, &start, nd, &stop, nd, &strd, nd, s));
        var flat = mlx.mlx_array_new();
        const sh3 = [_]c_int{ h_kv * real_rows, nsplit, dk };
        try mlx.check(mlx.mlx_reshape(&flat, cut, &sh3, if (i == 2) 3 else 2, s));
        parts[n_parts] = flat;
        n_parts += 1;
    }
    const o_t = try kv_attn.qkvMergeArrays(s, parts[0], parts[1], parts[2], qdt);
    defer _ = mlx.mlx_array_free(o_t);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, o_t, &[_]c_int{ 1, h_q, t_q, dk }, 4, s));
    if (!qkv_mpp_sym8_engaged) {
        qkv_mpp_sym8_engaged = true;
        log.info("[kv-attn] sym8 matmul2d packed attention engaged: gs={d} Hq={d} Hkv={d} Tq={d}\n", .{ view.group_size, h_q, h_kv, t_q });
    }
    return out;
}
