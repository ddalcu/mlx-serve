//! KV-cache quantization backend.
//!
//! This module owns the storage / dispatch contract between the cache
//! (`KVCache` in `transformer.zig`) and the attention call sites. SDPA always
//! reads dense `[B, H, T, head_dim]` tensors via `KVCache.denseView` — what the
//! cache buffers actually hold is decided here.
//!
//! One non-trivial scheme: affine group-wise quantization at 4 or 8 bits,
//! mathematically identical to mlx-c's `mlx_quantize` weight path. The buffers
//! grow to 3 arrays per K and V (q, scales, biases); attention is unchanged
//! because `denseView` calls `dequantizeAffine` before returning.
//!
//! Adding a scheme: one `Scheme` variant, a quantize/dequantize pair here,
//! one arm each in `KVCache.update` (write) and `KVCache.denseView` (read).
//! SDPA call sites never change; the cache contract holds. The fused
//! quantized-attention kernels key on the affine triple (`transformer.zig`).

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const log = @import("../../util/log.zig");

/// Default group size for symmetric signed INT8 KV quantization (`sym_i8`).
pub const sym_i8_group_size: u32 = 16;

/// Packed `uint32` words along the last axis for `dim` elements at `bits` bits.
pub fn packedWords(dim: c_int, bits: u8) c_int {
    return @divExact(dim * @as(c_int, bits), 32);
}

/// Unpacked element count along the last axis for `words` `uint32` words at `bits` bits.
pub fn unpackedDim(words: c_int, bits: u8) c_int {
    return @divExact(words * 32, @as(c_int, bits));
}

/// KV-cache storage scheme.
///   * `off`    — dense bf16.
///   * `affine` — group-wise affine quant via `mlx_quantize`/`mlx_dequantize` (6 buffers: q, scales, biases).
///   * `sym_i8` — symmetric signed INT8 at gs=16 with FP16 scales and zero bias (4 buffers: q, scales).
pub const Scheme = enum { off, affine, sym_i8 };

/// Configuration for the cache's storage backend. Stored on `KVCache.config`
/// and switched on at every read/write boundary.
pub const KVQuantConfig = struct {
    scheme: Scheme,
    /// Affine: 4 or 8; `sym_i8`: 8. Ignored when `scheme == .off`.
    bits: u8,
    /// Elements sharing one scale (and bias for affine) along the last axis:
    /// 64 for affine 4/8-bit, 16 for `sym_i8`.
    group_size: u32,
    /// The prefix-cache variant whose weights or steering computed the rows (`ablation.cacheVariant`), 0 = plain.
    /// Part of the config so every reuse check keeps variants apart, as it does layouts.
    variant: u64 = 0,

    pub const dense: KVQuantConfig = .{ .scheme = .off, .bits = 0, .group_size = 0 };

    pub fn affine(bits: u8) KVQuantConfig {
        std.debug.assert(bits == 4 or bits == 8);
        return .{ .scheme = .affine, .bits = bits, .group_size = 64 };
    }

    pub fn symI8() KVQuantConfig {
        return .{ .scheme = .sym_i8, .bits = 8, .group_size = sym_i8_group_size };
    }

    pub fn isSym8(self: KVQuantConfig) bool {
        return self.scheme == .sym_i8;
    }

    /// `self`, or null with a warning where this backend cannot hold it: sym8gs16 quantizes, appends and reads its
    /// KV only in Metal kernels.
    pub fn servable(self: KVQuantConfig, source: []const u8) ?KVQuantConfig {
        if (self.scheme != .sym_i8 or mlx.metalKernelsAvailable()) return self;
        log.warn("{s}: sym8gs16 needs Metal; use off, 4 or 8 on this backend\n", .{source});
        return null;
    }

    pub fn isQuant(self: KVQuantConfig) bool {
        return self.scheme != .off;
    }

    pub fn hasBiases(self: KVQuantConfig) bool {
        return self.scheme == .affine;
    }

    /// Number of cache buffers per layer: 2 (`off`), 4 (`sym_i8`), 6 (`affine`).
    pub fn bufferCount(self: KVQuantConfig) usize {
        return switch (self.scheme) {
            .off => 2,
            .sym_i8 => 4,
            .affine => 6,
        };
    }

    /// True iff `dim` is valid for this quantization layout along the last axis.
    pub fn validWidth(self: KVQuantConfig, dim: u32) bool {
        return switch (self.scheme) {
            .off => dim > 0,
            .affine => dim > 0 and self.group_size > 0 and dim % self.group_size == 0,
            .sym_i8 => dim > 0 and self.bits == 8 and self.group_size == sym_i8_group_size and dim % self.group_size == 0,
        };
    }

    /// Parse CLI / wire string: "off"/"0", "4", "8" (affine), "sym8gs16"/"sym8"/"sym_i8".
    pub fn fromString(s: []const u8) ?KVQuantConfig {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return dense;
        if (std.mem.eql(u8, s, "4")) return affine(4);
        if (std.mem.eql(u8, s, "8")) return affine(8);
        if (std.mem.eql(u8, s, "sym8gs16") or std.mem.eql(u8, s, "sym8") or std.mem.eql(u8, s, "sym_i8")) return symI8();
        return null;
    }

    /// The wire vocabulary shared by the per-request `kv_quant` body field and
    /// `model-settings.json`: "off"/0, "4", "8", "sym8gs16" (aliases "sym8", "sym_i8"). Null = unrecognized.
    pub fn fromJsonValue(v: std.json.Value) ?KVQuantConfig {
        switch (v) {
            .string => |s| return fromString(s),
            .integer => |i| {
                if (i == 0) return dense;
                if (i == 4) return affine(4);
                if (i == 8) return affine(8);
                return null;
            },
            else => return null,
        }
    }

    /// Canonical wire vocabulary for reporting (`/v1/models`, `/props`, `meta.kv_quant`).
    pub fn wireName(self: KVQuantConfig) []const u8 {
        return switch (self.scheme) {
            .off => "off",
            .affine => if (self.bits == 4) "4" else "8",
            .sym_i8 => "sym8gs16",
        };
    }
};

/// One quantized K or V triple. Layout for input shape `[..., D]`:
///   q      : `[..., D * bits / 32]` uint32   (packed)
///   scales : `[..., D / group_size]` bf16
///   biases : `[..., D / group_size]` bf16
///
/// Owns its three array handles. Caller frees via `deinit`.
pub const QuantizedKV = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,

    pub fn deinit(self: *QuantizedKV) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
        self.q = mlx.mlx_array_new();
        self.scales = mlx.mlx_array_new();
        self.biases = mlx.mlx_array_new();
    }
};

/// Affine quantize `dense_x` group-wise along the last axis. Returns a
/// `QuantizedKV` triple owned by the caller. Caller's input `dense_x` is
/// not consumed (refcount semantics — the caller still owns it).
pub fn quantizeAffine(
    s: mlx.mlx_stream,
    dense_x: mlx.mlx_array,
    group_size: u32,
    bits: u8,
) !QuantizedKV {
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);

    try mlx.check(mlx.mlx_quantize(
        &vec,
        dense_x,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{}, // global_scale (null)
        s,
    ));

    // mlx-c convention: the vector contains [q, scales, biases] in that order.
    // Mirror the unpack pattern used elsewhere when consuming a
    // `mlx_vector_array` (e.g. concatenate fan-out).
    const n = mlx.mlx_vector_array_size(vec);
    if (n != 3) return error.UnexpectedQuantizeOutput;

    var out: QuantizedKV = .{
        .q = mlx.mlx_array_new(),
        .scales = mlx.mlx_array_new(),
        .biases = mlx.mlx_array_new(),
    };
    errdefer out.deinit();

    try mlx.check(mlx.mlx_vector_array_get(&out.q, vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scales, vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.biases, vec, 2));
    return out;
}

/// Affine dequantize a `(q, scales, biases)` triple to the scales dtype. Caller
/// owns the returned array.
pub fn dequantizeAffine(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    group_size: u32,
    bits: u8,
) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_dequantize(
        &out,
        q,
        scales,
        biases,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{}, // global_scale (null)
        // The scales carry the dtype the cache was fed: a hardcoded bf16 met an
        // f16 query in attention and widened the whole residual stream to f32.
        .{ .value = mlx.mlx_array_dtype(scales), .has_value = true },
        s,
    ));
    return out;
}

// ── Symmetric INT8 (`sym_i8`, default gs=16, fp16 scales, zero bias) ──

/// One symmetric INT8 K or V pair. Layout for input shape `[..., D]`:
///   q      : `[..., D / 4]` uint32 (4 signed `int8_t` bytes per word, little-endian)
///   scales : `[..., D / group_size]` float16 (`half`)
pub const QuantizedSymI8 = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,

    pub fn deinit(self: *QuantizedSymI8) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
        self.q = mlx.mlx_array_new();
        self.scales = mlx.mlx_array_new();
    }
};

/// Paired symmetric INT8 K and V quantized outputs from a single dispatch.
pub const QuantizedSymI8Pair = struct {
    k: QuantizedSymI8,
    v: QuantizedSymI8,

    pub fn deinit(self: *QuantizedSymI8Pair) void {
        self.k.deinit();
        self.v.deinit();
    }
};

/// Non-owning borrow of a symmetric INT8 `(q, scales)` pair.
pub const BorrowedSym8 = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
};

pub const SYM8_KV_QUANT_SOURCE = kernelSource("kernels/attention/sym8_kv_quant.metal");
pub const SYM8_KV_DEQUANT_SOURCE = kernelSource("kernels/attention/sym8_kv_dequant.metal");
pub const SYM8_KV_APPEND_SOURCE = kernelSource("kernels/attention/sym8_kv_append.metal");

var sym8_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sym8_dequant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sym8_append_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn getSym8QuantKernel() !mlx.mlx_fast_metal_kernel {
    if (sym8_quant_kernel) |k| return k;
    const ins = [_][*:0]const u8{"x"};
    const outs = [_][*:0]const u8{ "q_out", "sc_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("msv_kv_sym_i8_quantize", iv, ov, SYM8_KV_QUANT_SOURCE, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    sym8_quant_kernel = k;
    return k;
}

pub fn getSym8DequantKernel() !mlx.mlx_fast_metal_kernel {
    if (sym8_dequant_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "sc" };
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("msv_kv_sym_i8_dequantize", iv, ov, SYM8_KV_DEQUANT_SOURCE, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    sym8_dequant_kernel = k;
    return k;
}

pub fn getSym8AppendKernel() !mlx.mlx_fast_metal_kernel {
    if (sym8_append_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "src_k", "src_v" };
    const outs = [_][*:0]const u8{ "k_q", "k_sc", "v_q", "v_sc" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // `ensure_row_contiguous = false`: reads transposed [B, H, S, D] directly via `_strides` with zero copy.
    const k = mlx.mlx_fast_metal_kernel_new("msv_kv_sym_i8_append", iv, ov, SYM8_KV_APPEND_SOURCE, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    sym8_append_kernel = k;
    return k;
}

const Sym8QuantCfgKey = struct {
    dtype: mlx.mlx_dtype,
    gs: u32,
    dim: c_int,
    rows: c_int,
};
const Sym8AppendCfgKey = struct {
    dtype: mlx.mlx_dtype,
    gs: u32,
    b: c_int,
    h: c_int,
    seq: c_int,
    k_dim: c_int,
    v_dim: c_int,
};

var sym8_quant_cfg_cache: KernelCfgCache(Sym8QuantCfgKey, 1, 16) = .{};
var sym8_dequant_cfg_cache: KernelCfgCache(Sym8QuantCfgKey, 1, 16) = .{};
var sym8_append_cfg_cache: KernelCfgCache(Sym8AppendCfgKey, 1, 16) = .{};

fn validSym8GroupSize(group_size: u32) bool {
    return group_size == 16 or group_size == 32 or group_size == 64 or group_size == 128;
}

/// Symmetric signed INT8 quantize `dense_x` group-wise along the last axis (`q` uint32 + `scales` float16).
pub fn quantizeSymI8(
    s: mlx.mlx_stream,
    dense_x: mlx.mlx_array,
    group_size: u32,
) !QuantizedSymI8 {
    if (!validSym8GroupSize(group_size)) return error.InvalidGroupSize;
    const ndim = mlx.mlx_array_ndim(dense_x);
    if (ndim < 1 or ndim > 8) return error.UnexpectedShape;
    const sh = mlx.getShape(dense_x);
    const dim = sh[ndim - 1];
    const gs: c_int = @intCast(group_size);
    if (dim <= 0 or @rem(dim, gs) != 0) return error.UnexpectedShape;
    const dt = mlx.mlx_array_dtype(dense_x);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return error.UnsupportedDtype;

    var rows_i64: i64 = 1;
    for (sh[0 .. ndim - 1]) |d| {
        if (d <= 0) return error.UnexpectedShape;
        rows_i64 *= d;
    }
    if (rows_i64 <= 0 or rows_i64 > std.math.maxInt(c_int)) return error.UnexpectedShape;
    const rows: c_int = @intCast(rows_i64);
    const words = packedWords(dim, 8);
    const groups = @divExact(dim, gs);

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const flat_sh = [_]c_int{ rows, dim };
    try mlx.check(mlx.mlx_reshape(&flat, dense_x, &flat_sh, 2, s));

    const key: Sym8QuantCfgKey = .{ .dtype = dt, .gs = group_size, .dim = dim, .rows = rows };
    const cfg = if (sym8_quant_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ rows, words };
        const sc_sh = [_]c_int{ rows, groups };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sc_sh, 2, .float16));
        const gx: c_int = groups * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(gx, 256), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        sym8_quant_cfg_cache.put(key, .{c});
        break :blk c;
    };

    const ins = [_]mlx.mlx_array{flat};
    const iv = mlx.mlx_vector_array_new_data(&ins, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getSym8QuantKernel(), iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != 2) return error.UnexpectedQuantizeOutput;

    var q_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_2d);
    var sc_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_2d);
    try mlx.check(mlx.mlx_vector_array_get(&q_2d, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc_2d, ov, 1));

    var out_q_sh: [8]c_int = undefined;
    var out_sc_sh: [8]c_int = undefined;
    for (0..ndim - 1) |i| {
        out_q_sh[i] = sh[i];
        out_sc_sh[i] = sh[i];
    }
    out_q_sh[ndim - 1] = words;
    out_sc_sh[ndim - 1] = groups;

    var out: QuantizedSymI8 = .{
        .q = mlx.mlx_array_new(),
        .scales = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_reshape(&out.q, q_2d, &out_q_sh, ndim, s));
    try mlx.check(mlx.mlx_reshape(&out.scales, sc_2d, &out_sc_sh, ndim, s));
    return out;
}

/// Symmetric signed INT8 dequantize `(q, scales)` to `out_dtype`. Caller owns the returned array.
pub fn dequantizeSymI8(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    group_size: u32,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    if (!validSym8GroupSize(group_size)) return error.InvalidGroupSize;
    const ndim = mlx.mlx_array_ndim(q);
    if (ndim < 1 or ndim > 8 or mlx.mlx_array_ndim(scales) != ndim) return error.UnexpectedShape;
    if (out_dtype != .bfloat16 and out_dtype != .float16 and out_dtype != .float32) return error.UnsupportedDtype;
    if (mlx.mlx_array_dtype(q) != .uint32 or mlx.mlx_array_dtype(scales) != .float16) return error.UnsupportedDtype;
    const qs = mlx.getShape(q);
    const scs = mlx.getShape(scales);
    const gs: c_int = @intCast(group_size);
    const words = qs[ndim - 1];
    if (words <= 0) return error.UnexpectedShape;
    const dim = unpackedDim(words, 8);
    if (dim <= 0 or @rem(dim, gs) != 0 or scs[ndim - 1] != @divExact(dim, gs)) return error.UnexpectedShape;
    var rows_i64: i64 = 1;
    for (0..ndim - 1) |i| {
        if (qs[i] != scs[i] or qs[i] <= 0) return error.UnexpectedShape;
        rows_i64 *= qs[i];
    }
    if (rows_i64 <= 0 or rows_i64 > std.math.maxInt(c_int)) return error.UnexpectedShape;
    const rows: c_int = @intCast(rows_i64);

    var q_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_2d);
    var sc_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_2d);
    const q2_sh = [_]c_int{ rows, words };
    const sc2_sh = [_]c_int{ rows, scs[ndim - 1] };
    try mlx.check(mlx.mlx_reshape(&q_2d, q, &q2_sh, 2, s));
    try mlx.check(mlx.mlx_reshape(&sc_2d, scales, &sc2_sh, 2, s));

    const key: Sym8QuantCfgKey = .{ .dtype = out_dtype, .gs = group_size, .dim = dim, .rows = rows };
    const cfg = if (sym8_dequant_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ rows, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, words, rows, 1));
        const tg_x = @min(words, 128);
        const tg_y = @min(rows, @divTrunc(256, tg_x));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
        sym8_dequant_cfg_cache.put(key, .{c});
        break :blk c;
    };

    const ins = [_]mlx.mlx_array{ q_2d, sc_2d };
    const iv = mlx.mlx_vector_array_new_data(&ins, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getSym8DequantKernel(), iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != 1) return error.UnexpectedQuantizeOutput;

    var out_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_2d);
    try mlx.check(mlx.mlx_vector_array_get(&out_2d, ov, 0));

    var out_sh: [8]c_int = undefined;
    for (0..ndim - 1) |i| out_sh[i] = qs[i];
    out_sh[ndim - 1] = dim;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, out_2d, &out_sh, ndim, s));
    return out;
}

/// Fused single-dispatch symmetric INT8 quantization of paired 4D `[B, H, S, D]` K and V
/// (supports strided non-contiguous transposed K/V with zero copy). Falls back to paired
/// `quantizeSymI8` when shapes or dtypes do not match the 4D fused contract.
pub fn quantizeSymI8Pair(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    group_size: u32,
) !QuantizedSymI8Pair {
    if (!validSym8GroupSize(group_size)) return error.InvalidGroupSize;
    const dt = mlx.mlx_array_dtype(new_k);
    if (mlx.mlx_array_ndim(new_k) == 4 and mlx.mlx_array_ndim(new_v) == 4 and
        mlx.mlx_array_dtype(new_v) == dt and (dt == .bfloat16 or dt == .float16 or dt == .float32))
    {
        const ks = mlx.getShape(new_k);
        const vs = mlx.getShape(new_v);
        const gs: c_int = @intCast(group_size);
        const rows_i64 = @as(i64, ks[0]) * @as(i64, ks[1]) * @as(i64, ks[2]);
        if (ks[0] > 0 and ks[1] > 0 and ks[2] > 0 and ks[3] > 0 and vs[3] > 0 and
            vs[0] == ks[0] and vs[1] == ks[1] and vs[2] == ks[2] and
            @rem(ks[3], gs) == 0 and @rem(vs[3], gs) == 0 and
            rows_i64 > 0 and rows_i64 <= std.math.maxInt(c_int))
        {
            const k_groups = @divExact(ks[3], gs);
            const v_groups = @divExact(vs[3], gs);
            const total_groups_i64 = @as(i64, k_groups) + @as(i64, v_groups);
            if (total_groups_i64 * 32 <= std.math.maxInt(c_int)) {
                const key: Sym8AppendCfgKey = .{
                    .dtype = dt,
                    .gs = group_size,
                    .b = ks[0],
                    .h = ks[1],
                    .seq = ks[2],
                    .k_dim = ks[3],
                    .v_dim = vs[3],
                };
                const cfg = if (sym8_append_cfg_cache.get(key)) |hit| hit[0] else blk: {
                    const c = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    const kq_sh = [_]c_int{ ks[0], ks[1], ks[2], packedWords(ks[3], 8) };
                    const ksc_sh = [_]c_int{ ks[0], ks[1], ks[2], k_groups };
                    const vq_sh = [_]c_int{ vs[0], vs[1], vs[2], packedWords(vs[3], 8) };
                    const vsc_sh = [_]c_int{ vs[0], vs[1], vs[2], v_groups };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &kq_sh, 4, .uint32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ksc_sh, 4, .float16));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &vq_sh, 4, .uint32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &vsc_sh, 4, .float16));
                    const gx: c_int = @intCast(total_groups_i64 * 32);
                    const gy: c_int = @intCast(rows_i64);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, gy, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(gx, 256), 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", gs));
                    sym8_append_cfg_cache.put(key, .{c});
                    break :blk c;
                };
                const ins = [_]mlx.mlx_array{ new_k, new_v };
                const iv = mlx.mlx_vector_array_new_data(&ins, 2);
                defer _ = mlx.mlx_vector_array_free(iv);
                var ov = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ov);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getSym8AppendKernel(), iv, cfg, s));
                if (mlx.mlx_vector_array_size(ov) != 4) return error.UnexpectedQuantizeOutput;
                var out: QuantizedSymI8Pair = .{
                    .k = .{ .q = mlx.mlx_array_new(), .scales = mlx.mlx_array_new() },
                    .v = .{ .q = mlx.mlx_array_new(), .scales = mlx.mlx_array_new() },
                };
                errdefer out.deinit();
                try mlx.check(mlx.mlx_vector_array_get(&out.k.q, ov, 0));
                try mlx.check(mlx.mlx_vector_array_get(&out.k.scales, ov, 1));
                try mlx.check(mlx.mlx_vector_array_get(&out.v.q, ov, 2));
                try mlx.check(mlx.mlx_vector_array_get(&out.v.scales, ov, 3));
                return out;
            }
        }
    }
    var kq = try quantizeSymI8(s, new_k, group_size);
    errdefer kq.deinit();
    const vq = try quantizeSymI8(s, new_v, group_size);
    return .{ .k = kq, .v = vq };
}

/// Quantize `new_k` and `new_v` with symmetric INT8 (single paired dispatch) and write
/// `{k_q, k_sc, v_q, v_sc}` into `dsts` at sequence offset `offset` via buffer-donating `mlx_slice_update`.
pub fn appendSymI8InPlace(
    s: mlx.mlx_stream,
    new_k: mlx.mlx_array,
    new_v: mlx.mlx_array,
    dsts: *[4]mlx.mlx_array,
    offset: usize,
    group_size: u32,
) !void {
    var pair = try quantizeSymI8Pair(s, new_k, new_v, group_size);
    defer pair.deinit();
    const chunks = [4]mlx.mlx_array{ pair.k.q, pair.k.scales, pair.v.q, pair.v.scales };
    const off: c_int = @intCast(offset);
    for (chunks, 0..) |chunk, i| {
        const ch_sh = mlx.getShape(chunk);
        const dst_sh = mlx.getShape(dsts[i]);
        const start = [_]c_int{ 0, 0, off, 0 };
        const stop = [_]c_int{ dst_sh[0], dst_sh[1], off + ch_sh[2], dst_sh[3] };
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var updated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(updated);
        try mlx.check(mlx.mlx_slice_update(&updated, dsts[i], chunk, &start, 4, &stop, 4, &strides, 4, s));
        _ = mlx.mlx_array_free(dsts[i]);
        dsts[i] = updated;
    }
}

// ── Fused quant-attention path (opt-in via --kv-attn-mode fused) ──
//
// `quantAttention` reads K and V directly from their quantized triples,
// avoiding the dense materialization that `KVCache.denseView` performs in
// the default path. The fusion comes from `mlx_quantized_matmul`, Apple's
// kernel that internally dequantizes one operand and multiplies in a
// single Metal pass — same primitive `qmatmulBits` already uses for weight
// quantization throughout `transformer.zig`.
//
// Tradeoff vs `mlx_fast_scaled_dot_product_attention` (flash-attention):
//   * Dense SDPA fuses Q@K^T → scale → mask → softmax → @V into a single
//     tiled pass with no intermediate HBM writes. Wins at short context.
//   * Hand-rolled qmm × 2 + softmax loses tile-level fusion but skips the
//     dense K/V materialization. Wins at long context where K/V bandwidth
//     dominates.
// The crossover is data-driven; v1 ships behind `--kv-attn-mode fused` so the
// default is unchanged.
//
// Shape contract:
//   q_dense      : [B, H,    T_q, D] bf16 (Q already scaled or not; we apply scale below)
//   k_q/sc/bi    : K affine-quantized along last axis (D). Shape of the
//                  triple is whatever `mlx_quantize` produced.
//   v_q/sc/bi    : V same as K.
// GQA: when H > H_kv, Q is RESHAPED down to H_kv groups of g·T_q rows
// (never the triples expanded up to H_q — that materializes the packed
// bank ×g per layer per token). See the body comment in `quantAttention`.

/// A read-only borrow of a `QuantizedKV` triple — the cache owns the
/// arrays; the call site borrows them for the duration of one attention.
/// Used to thread quant triples through `DenseKVView` without altering
/// refcount semantics.
pub const BorrowedTriple = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
};

/// Hand-rolled attention that consumes K and V triples directly.
/// `scale` is the standard 1/sqrt(D) factor SDPA applies before softmax.
/// `mask_mode` mirrors `mlx_fast_scaled_dot_product_attention`:
///   * "causal": apply a Q-aligned causal mask (upper triangular -inf).
///     For T_q == 1 (decode tick) this is a no-op.
///   * "":       no mask.
///   * "array":  add `mask_arr` to the pre-softmax scores. Must be
///               additive (mlx convention: -inf for masked positions).
/// Returns a `[B, H, T_q, D]` bf16 array; caller owns and frees.
pub fn quantAttention(
    q_dense: mlx.mlx_array,
    k_triple: BorrowedTriple,
    v_triple: BorrowedTriple,
    bits: u8,
    group_size: u32,
    scale: f32,
    mask_mode: []const u8,
    mask_arr: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    // GQA handling (docs/kv-quant-perf.md Phase 1). mlx_quantized_matmul
    // does not broadcast across the head dim the way
    // mlx_fast_scaled_dot_product_attention does, and expanding the K/V
    // triples to H_q materializes the packed bank ×(H_q/H_kv) per layer per
    // token (mlx_quantized_matmul makes non-contiguous operands contiguous
    // on read). Instead we reshape Q the other way:
    //   [B, H_q, T_q, D] → [B, H_kv, g·T_q, D]   where g = H_q / H_kv.
    // Pure relabel in logical row-major order: element (b, hkv·g+gi, t, d)
    // maps to row r = gi·T_q + t of block hkv. The packed triples are then
    // read IN PLACE with no expansion at all; the output reshapes back.
    // Masking under grouped rows: row r is query position r % T_q, so a
    // [T_q, T_k] mask TILED g times along rows (g-major, matching the row
    // order above) masks every group identically.
    const q_shape = mlx.getShape(q_dense);
    if (q_shape.len < 4) return error.UnexpectedQShape;
    const k_q_shape = mlx.getShape(k_triple.q);
    if (k_q_shape.len < 4) return error.UnexpectedKShape;
    const B: c_int = q_shape[0];
    const H_q: c_int = q_shape[1];
    const T_q: c_int = q_shape[2];
    const D: c_int = q_shape[3];
    const H_kv: c_int = k_q_shape[1];
    if (H_kv <= 0 or @mod(H_q, H_kv) != 0) return error.UnsupportedGqaRatio;
    const g: c_int = @divExact(H_q, H_kv);

    // Group Q down to H_kv blocks. Borrow when g == 1 (no GQA).
    var q_used = q_dense;
    var owns_q = false;
    defer if (owns_q) {
        _ = mlx.mlx_array_free(q_used);
    };
    if (g > 1) {
        const gshape = [_]c_int{ B, H_kv, g * T_q, D };
        var qg = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&qg, q_dense, &gshape, 4, s));
        q_used = qg;
        owns_q = true;
    }

    // 1) scores = Q @ K^T. transpose_w=true contracts on K's quantized
    //    last axis (D), the same dim Q contracts. Output: [B, H_kv, g·T_q, T_k].
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_quantized_matmul(
        &scores,
        q_used,
        k_triple.q,
        k_triple.scales,
        k_triple.biases,
        true,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        s,
    ));

    // 2) scale. Fold into a single multiply rather than dividing inside
    //    softmax — saves one op per call.
    const scale_arr = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(scale_arr);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, scores, scale_arr, s));

    // 3) mask. We build masked_scores into `pre_softmax` and free the
    //    intermediates at scope exit. The branches assign `pre_softmax`
    //    to either an owned array or a borrow of `scaled`; `owns_pre`
    //    tracks which.
    var pre_softmax: mlx.mlx_array = .{};
    var owns_pre = false;
    defer {
        if (owns_pre) _ = mlx.mlx_array_free(pre_softmax);
    }
    if (std.mem.eql(u8, mask_mode, "causal")) {
        // Causal mask over the UNGROUPED query axis: T_q comes from the
        // caller's Q shape, never from the (possibly grouped) scores rows.
        // For decode (T_q == 1) every grouped row is the same position and
        // the mask is identically zero — skip building it.
        const scores_shape = mlx.getShape(scaled);
        if (scores_shape.len < 2) return error.UnexpectedShape;
        const t_k: c_int = scores_shape[scores_shape.len - 1];
        if (T_q == 1) {
            pre_softmax = scaled;
        } else {
            // Build a `[T_q, T_k]` additive mask: -inf above the diagonal
            // anchored to the right edge (Q position 0 corresponds to
            // K position (T_k - T_q)).
            const offset: c_int = t_k - T_q;
            const shape2 = [_]c_int{ T_q, t_k };
            var ones2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ones2);
            try mlx.check(mlx.mlx_ones(&ones2, &shape2, 2, .bfloat16, s));
            var upper = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(upper);
            // triu(ones, k=offset+1) yields 1s strictly above the causal
            // diagonal (positions Q can't see) and 0s on/below.
            try mlx.check(mlx.mlx_triu(&upper, ones2, offset + 1, s));
            const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
            defer _ = mlx.mlx_array_free(neg_inf);
            var neg_inf_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(neg_inf_bf16);
            try mlx.check(mlx.mlx_astype(&neg_inf_bf16, neg_inf, .bfloat16, s));
            // mask = where(upper, -inf, 0). NEVER `upper * -inf`: the
            // below-diagonal zeros make 0 x -inf = NaN, which poisons the
            // whole softmax (live symptom: gemma answered "<pad><pad>" —
            // caught only once the parity loops became NaN-aware).
            const half = mlx.mlx_array_new_float(0.5);
            defer _ = mlx.mlx_array_free(half);
            var upper_bool = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(upper_bool);
            try mlx.check(mlx.mlx_greater(&upper_bool, upper, half, s));
            const zero_f = mlx.mlx_array_new_float(0.0);
            defer _ = mlx.mlx_array_free(zero_f);
            var zero_bf16 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zero_bf16);
            try mlx.check(mlx.mlx_astype(&zero_bf16, zero_f, .bfloat16, s));
            var add_mask = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(add_mask);
            try mlx.check(mlx.mlx_where(&add_mask, upper_bool, neg_inf_bf16, zero_bf16, s));
            // Tile g-major along rows so every Q-group sees the same mask.
            var tiled_mask = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tiled_mask);
            if (g > 1) {
                const reps = [_]c_int{ g, 1 };
                try mlx.check(mlx.mlx_tile(&tiled_mask, add_mask, &reps, 2, s));
            } else {
                try mlx.check(mlx.mlx_array_set(&tiled_mask, add_mask));
            }
            pre_softmax = mlx.mlx_array_new();
            owns_pre = true;
            try mlx.check(mlx.mlx_add(&pre_softmax, scaled, tiled_mask, s));
        }
    } else if (std.mem.eql(u8, mask_mode, "array")) {
        // External additive mask `[..., T_q, T_k]`. When Q is grouped and
        // T_q > 1 the mask's row axis must be tiled ×g (g-major). At
        // T_q == 1 the mask row broadcasts over the g grouped rows as-is.
        var mask_used = mask_arr;
        var owns_mask = false;
        defer if (owns_mask) {
            _ = mlx.mlx_array_free(mask_used);
        };
        if (g > 1 and T_q > 1) {
            const m_shape = mlx.getShape(mask_arr);
            if (m_shape.len < 2) return error.UnexpectedMaskShape;
            var reps_buf: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
            if (m_shape.len > reps_buf.len) return error.UnexpectedMaskShape;
            reps_buf[m_shape.len - 2] = g;
            var tm = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_tile(&tm, mask_arr, &reps_buf, m_shape.len, s));
            mask_used = tm;
            owns_mask = true;
        }
        pre_softmax = mlx.mlx_array_new();
        owns_pre = true;
        try mlx.check(mlx.mlx_add(&pre_softmax, scaled, mask_used, s));
    } else {
        // No mask: borrow `scaled` for the softmax input.
        pre_softmax = scaled;
    }

    // 4) softmax along last axis. `precise=true` matches the fast SDPA
    //    kernel's accumulation order (f32 reductions inside softmax) more
    //    closely than the default; trades a small perf hit for tighter
    //    equivalence to dense SDPA.
    var attn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn);
    try mlx.check(mlx.mlx_softmax_axis(&attn, pre_softmax, -1, true, s));

    // 5) out = attn @ V. transpose_w=false contracts attn's last axis
    //    (T_k) with V's second-to-last (T_k) — V's quantized last axis
    //    (D) becomes the output dim. mlx_quantized_matmul dequantizes V
    //    on-the-fly without materializing a dense intermediate.
    var out_grouped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_grouped);
    try mlx.check(mlx.mlx_quantized_matmul(
        &out_grouped,
        attn,
        v_triple.q,
        v_triple.scales,
        v_triple.biases,
        false,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        s,
    ));

    // 6) Ungroup: [B, H_kv, g·T_q, D] → [B, H_q, T_q, D] (same relabel,
    //    inverted). No-op reshape when g == 1.
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (g > 1) {
        const oshape = [_]c_int{ B, H_q, T_q, D };
        try mlx.check(mlx.mlx_reshape(&out, out_grouped, &oshape, 4, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&out, out_grouped));
    }
    return out;
}

// ── Tests ──

const testing = std.testing;

/// Build a `[1, 1, 8, head_dim]` bf16 tensor whose values vary smoothly per
/// position so quantization error is non-trivial but bounded.
fn buildSmoothBf16(s: mlx.mlx_stream, head_dim: c_int) !mlx.mlx_array {
    const T: usize = 8;
    const D: usize = @intCast(head_dim);
    const buf = try testing.allocator.alloc(f32, T * D);
    defer testing.allocator.free(buf);
    for (0..T) |t| {
        for (0..D) |d| {
            // Range roughly [-1, 1]; smooth so adjacent group elements are
            // close (best case for affine), with some variation across groups.
            const fi: f32 = @floatFromInt(t * D + d);
            const denom: f32 = @floatFromInt(T * D);
            buf[t * D + d] = (fi / denom) * 2.0 - 1.0;
        }
    }
    const shape = [_]c_int{ 1, 1, @intCast(T), head_dim };
    const f32_arr = mlx.mlx_array_new_data(buf.ptr, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf16_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s));
    return bf16_arr;
}

/// Read a flat float32 host buffer for a small array (eval-and-copy via
/// `mlx_astype` to float32 then reshape to 1D).
fn readF32Flat(s: mlx.mlx_stream, arr: mlx.mlx_array, allocator: std.mem.Allocator) ![]f32 {
    var f32_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_view);
    try mlx.check(mlx.mlx_astype(&f32_view, arr, .float32, s));

    const n: c_int = @intCast(mlx.mlx_array_size(f32_view));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    {
        const sh = [_]c_int{n};
        try mlx.check(mlx.mlx_reshape(&flat, f32_view, &sh, 1, s));
    }
    {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, flat);
        try mlx.check(mlx.mlx_eval(ev));
    }
    const ptr = mlx.mlx_array_data_float32(flat) orelse return error.NullData;
    const out = try allocator.alloc(f32, @intCast(n));
    @memcpy(out, ptr[0..@intCast(n)]);
    return out;
}

test "quantizeAffine + dequantizeAffine round-trip at 4 bits" {
    const s = mlx.gpuStream();
    const src = try buildSmoothBf16(s, 256);
    defer _ = mlx.mlx_array_free(src);

    var qkv = try quantizeAffine(s, src, 64, 4);
    defer qkv.deinit();

    // Shape sanity: q is [..., D * bits / 32] = [..., 256 * 4 / 32] = [..., 32]
    const q_shape = mlx.getShape(qkv.q);
    try testing.expectEqual(@as(c_int, 32), q_shape[q_shape.len - 1]);
    // scales/biases last dim = D / group_size = 256 / 64 = 4
    const sc_shape = mlx.getShape(qkv.scales);
    try testing.expectEqual(@as(c_int, 4), sc_shape[sc_shape.len - 1]);

    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, 4);
    defer _ = mlx.mlx_array_free(deq);

    const orig = try readF32Flat(s, src, testing.allocator);
    defer testing.allocator.free(orig);
    const got = try readF32Flat(s, deq, testing.allocator);
    defer testing.allocator.free(got);

    try testing.expectEqual(orig.len, got.len);
    var max_err: f32 = 0;
    for (orig, got) |o, g| {
        try testing.expect(!std.math.isNan(g));
        const e = @abs(o - g);
        if (e > max_err) max_err = e;
    }
    // 4-bit affine on smooth data with group=64: empirical ceiling well under 0.05.
    try testing.expect(max_err < 0.05);
}

test "quantizeAffine + dequantizeAffine round-trip at 8 bits" {
    const s = mlx.gpuStream();
    const src = try buildSmoothBf16(s, 256);
    defer _ = mlx.mlx_array_free(src);

    var qkv = try quantizeAffine(s, src, 64, 8);
    defer qkv.deinit();

    // Shape: q = [..., 256 * 8 / 32] = [..., 64]
    const q_shape = mlx.getShape(qkv.q);
    try testing.expectEqual(@as(c_int, 64), q_shape[q_shape.len - 1]);

    const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, 8);
    defer _ = mlx.mlx_array_free(deq);

    const orig = try readF32Flat(s, src, testing.allocator);
    defer testing.allocator.free(orig);
    const got = try readF32Flat(s, deq, testing.allocator);
    defer testing.allocator.free(got);

    var max_err: f32 = 0;
    for (orig, got) |o, g| {
        try testing.expect(!std.math.isNan(g));
        const e = @abs(o - g);
        if (e > max_err) max_err = e;
    }
    // 8-bit affine: ~256x finer steps than 4-bit; expect < 0.005 on smooth data.
    try testing.expect(max_err < 0.01);
}

test "dequantizeAffine returns the dtype the cache was fed" {
    const s = mlx.gpuStream();
    const bf16_src = try buildSmoothBf16(s, 256);
    defer _ = mlx.mlx_array_free(bf16_src);
    for ([_]mlx.mlx_dtype{ .float16, .bfloat16 }) |dt| {
        var src = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(src);
        try mlx.check(mlx.mlx_astype(&src, bf16_src, dt, s));
        var qkv = try quantizeAffine(s, src, 64, 8);
        defer qkv.deinit();
        const deq = try dequantizeAffine(s, qkv.q, qkv.scales, qkv.biases, 64, 8);
        defer _ = mlx.mlx_array_free(deq);
        try testing.expectEqual(dt, mlx.mlx_array_dtype(deq));
    }
}

test "KVQuantConfig.affine builds a sane config" {
    const c4 = KVQuantConfig.affine(4);
    try testing.expectEqual(Scheme.affine, c4.scheme);
    try testing.expectEqual(@as(u8, 4), c4.bits);
    try testing.expectEqual(@as(u32, 64), c4.group_size);

    const c8 = KVQuantConfig.affine(8);
    try testing.expectEqual(@as(u8, 8), c8.bits);

    const cd = KVQuantConfig.dense;
    try testing.expectEqual(Scheme.off, cd.scheme);
}

// ── Fused-attention validation ──
//
// The two tests below are the validation harness Phase 2 v1 relies on
// before wiring `quantAttention` into transformer.zig SDPA call sites.
// They prove (a) `mlx_quantized_matmul` semantics match dequant+matmul
// in both transpose modes, and (b) the assembled `quantAttention`
// produces logits within the same loose tolerance (0.05 max-abs-diff)
// the existing affine round-trip tests use.

/// Build a `[B, H, T, D]` dense bf16 with smooth ramped values per
/// `(b, h, t, d)` so quantization is non-trivial. Caller frees.
fn buildSmoothBHTD(s: mlx.mlx_stream, B: c_int, H: c_int, T: c_int, D: c_int) !mlx.mlx_array {
    const total: usize = @intCast(B * H * T * D);
    const buf = try testing.allocator.alloc(f32, total);
    defer testing.allocator.free(buf);
    var i: usize = 0;
    for (0..@intCast(B)) |b| {
        for (0..@intCast(H)) |h| {
            for (0..@intCast(T)) |t| {
                for (0..@intCast(D)) |d| {
                    const f: f32 = @floatFromInt(b * 17 + h * 5 + t * 3 + d);
                    const denom: f32 = @floatFromInt(total);
                    buf[i] = (f / denom) * 2.0 - 1.0;
                    i += 1;
                }
            }
        }
    }
    const shape = [_]c_int{ B, H, T, D };
    const f32_arr = mlx.mlx_array_new_data(buf.ptr, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf16_arr = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s));
    return bf16_arr;
}

test "mlx_quantized_matmul transpose=true matches dequant+matmul (4-bit, 4D)" {
    const s = mlx.gpuStream();
    // x: [1, 2, 3, 64]  (Q-shaped: B, H, T_q, D)
    // w: [1, 2, 5, 64]  (K-shaped: B, H_kv, T_k, D, will be quantized along D)
    // Expected: x @ w.T → [1, 2, 3, 5]
    const x = try buildSmoothBHTD(s, 1, 2, 3, 64);
    defer _ = mlx.mlx_array_free(x);
    const w = try buildSmoothBHTD(s, 1, 2, 5, 64);
    defer _ = mlx.mlx_array_free(w);

    var qw = try quantizeAffine(s, w, 64, 4);
    defer qw.deinit();

    // Reference: dequantize w, then dense matmul with explicit transpose.
    const w_deq = try dequantizeAffine(s, qw.q, qw.scales, qw.biases, 64, 4);
    defer _ = mlx.mlx_array_free(w_deq);
    // Transpose w_deq along last two dims: [1,2,5,64] → [1,2,64,5]
    var w_deq_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_deq_t);
    const axes_t = [_]c_int{ 0, 1, 3, 2 };
    try mlx.check(mlx.mlx_transpose_axes(&w_deq_t, w_deq, &axes_t, 4, s));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_matmul(&ref, x, w_deq_t, s));

    // Candidate: fused qmm with transpose=true.
    var cand = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand);
    try mlx.check(mlx.mlx_quantized_matmul(
        &cand,
        x,
        qw.q,
        qw.scales,
        qw.biases,
        true,
        mlx.mlx_optional_int.some(64),
        mlx.mlx_optional_int.some(4),
        "affine",
        s,
    ));

    // Shape sanity.
    const ref_shape = mlx.getShape(ref);
    const cand_shape = mlx.getShape(cand);
    try testing.expectEqual(ref_shape.len, cand_shape.len);
    for (ref_shape, cand_shape) |r, c| try testing.expectEqual(r, c);

    const ref_flat = try readF32Flat(s, ref, testing.allocator);
    defer testing.allocator.free(ref_flat);
    const cand_flat = try readF32Flat(s, cand, testing.allocator);
    defer testing.allocator.free(cand_flat);
    var max_err: f32 = 0;
    var max_ref: f32 = 0;
    for (ref_flat, cand_flat) |r, c| {
        try testing.expect(!std.math.isNan(c));
        const e = @abs(r - c);
        if (e > max_err) max_err = e;
        if (@abs(r) > max_ref) max_ref = @abs(r);
    }
    // bf16 reductions inside qmm don't bit-match an explicit dequant +
    // mlx_matmul because the order of additions differs. Compare in
    // relative terms (the smooth-ramp test produces outputs in the
    // [-N*D*1.0, N*D*1.0] range so absolute thresholds are misleading).
    const rel_err = if (max_ref > 0) max_err / max_ref else max_err;
    if (rel_err >= 0.02) {
        std.debug.print("max_err={d} max_ref={d} rel_err={d}\n", .{ max_err, max_ref, rel_err });
    }
    try testing.expect(rel_err < 0.02);
}

test "mlx_quantized_matmul transpose=false matches dequant+matmul (4-bit, 4D)" {
    const s = mlx.gpuStream();
    // x: [1, 2, 3, 5]  (attn-shaped: B, H, T_q, T_k)
    // w: [1, 2, 5, 64] (V-shaped:    B, H_kv, T_k, D)
    // Expected: x @ w → [1, 2, 3, 64], contracting over T_k.
    // For V, the quantized last axis is D — so transpose=false should
    // dequantize each D-column on the fly while contracting over T_k.
    const x = try buildSmoothBHTD(s, 1, 2, 3, 5);
    defer _ = mlx.mlx_array_free(x);
    const w = try buildSmoothBHTD(s, 1, 2, 5, 64);
    defer _ = mlx.mlx_array_free(w);

    var qw = try quantizeAffine(s, w, 64, 4);
    defer qw.deinit();

    // Reference: dequant + plain matmul.
    const w_deq = try dequantizeAffine(s, qw.q, qw.scales, qw.biases, 64, 4);
    defer _ = mlx.mlx_array_free(w_deq);
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_matmul(&ref, x, w_deq, s));

    var cand = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand);
    try mlx.check(mlx.mlx_quantized_matmul(
        &cand,
        x,
        qw.q,
        qw.scales,
        qw.biases,
        false,
        mlx.mlx_optional_int.some(64),
        mlx.mlx_optional_int.some(4),
        "affine",
        s,
    ));

    const ref_shape = mlx.getShape(ref);
    const cand_shape = mlx.getShape(cand);
    try testing.expectEqual(ref_shape.len, cand_shape.len);
    for (ref_shape, cand_shape) |r, c| try testing.expectEqual(r, c);

    const ref_flat = try readF32Flat(s, ref, testing.allocator);
    defer testing.allocator.free(ref_flat);
    const cand_flat = try readF32Flat(s, cand, testing.allocator);
    defer testing.allocator.free(cand_flat);
    var max_err: f32 = 0;
    for (ref_flat, cand_flat) |r, c| {
        // NaN-blind comparisons pass on an all-NaN candidate (NaN > x is
        // false) — the composed causal arm shipped NaN for months behind
        // exactly this hole. Finiteness is asserted BEFORE the diff.
        try testing.expect(!std.math.isNan(c));
        const e = @abs(r - c);
        if (e > max_err) max_err = e;
    }
    try testing.expect(max_err < 0.05);
}

test "quantAttention matches dense SDPA at 4-bit (decode, T_q=1)" {
    const s = mlx.gpuStream();
    const B: c_int = 1;
    const H: c_int = 2;
    const T_k: c_int = 8;
    const D: c_int = 64;
    const q = try buildSmoothBHTD(s, B, H, 1, D);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try buildSmoothBHTD(s, B, H, T_k, D);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try buildSmoothBHTD(s, B, H, T_k, D);
    defer _ = mlx.mlx_array_free(v_dense);

    var qk = try quantizeAffine(s, k_dense, 64, 4);
    defer qk.deinit();
    var qv = try quantizeAffine(s, v_dense, 64, 4);
    defer qv.deinit();

    // Dense reference. We pass the dequantized K/V so any mismatch
    // attributable to quantization itself is folded into both paths.
    const k_ref = try dequantizeAffine(s, qk.q, qk.scales, qk.biases, 64, 4);
    defer _ = mlx.mlx_array_free(k_ref);
    const v_ref = try dequantizeAffine(s, qv.q, qv.scales, qv.biases, 64, 4);
    defer _ = mlx.mlx_array_free(v_ref);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    const none_mask = mlx.mlx_array{ .ctx = null };
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(
        &ref,
        q,
        k_ref,
        v_ref,
        scale,
        "",
        none_mask,
        .{ .ctx = null },
        false,
        s,
    ));

    const cand = try quantAttention(
        q,
        .{ .q = qk.q, .scales = qk.scales, .biases = qk.biases },
        .{ .q = qv.q, .scales = qv.scales, .biases = qv.biases },
        4,
        64,
        scale,
        "",
        none_mask,
        s,
    );
    defer _ = mlx.mlx_array_free(cand);

    const ref_flat = try readF32Flat(s, ref, testing.allocator);
    defer testing.allocator.free(ref_flat);
    const cand_flat = try readF32Flat(s, cand, testing.allocator);
    defer testing.allocator.free(cand_flat);
    try testing.expectEqual(ref_flat.len, cand_flat.len);
    var max_err: f32 = 0;
    for (ref_flat, cand_flat) |r, c| {
        // NaN-blind comparisons pass on an all-NaN candidate (NaN > x is
        // false) — the composed causal arm shipped NaN for months behind
        // exactly this hole. Finiteness is asserted BEFORE the diff.
        try testing.expect(!std.math.isNan(c));
        const e = @abs(r - c);
        if (e > max_err) max_err = e;
    }
    // Matches the bf16 reduction tolerance used elsewhere in this file.
    try testing.expect(max_err < 0.05);
}

/// Shared harness for the grouped-Q GQA parity tests: build smooth Q at
/// `[1, H_q, T_q, D]` and K/V at `[1, H_kv, T_k, D]`, quantize K/V, then
/// compare `quantAttention` against dense SDPA fed the SAME dequantized K/V
/// (no-worse-than-reference — quantization error folds into both paths;
/// what's under test is the grouped-Q contraction + mask tiling).
fn gqaParityCase(
    H_q: c_int,
    H_kv: c_int,
    T_q: c_int,
    T_k: c_int,
    bits: u8,
    mask_mode: [:0]const u8,
    mask_arr: mlx.mlx_array,
) !void {
    return gqaParityCaseD(H_q, H_kv, T_q, T_k, 64, bits, mask_mode, mask_arr);
}

fn gqaParityCaseD(
    H_q: c_int,
    H_kv: c_int,
    T_q: c_int,
    T_k: c_int,
    D: c_int,
    bits: u8,
    mask_mode: [:0]const u8,
    mask_arr: mlx.mlx_array,
) !void {
    const s = mlx.gpuStream();
    const q = try buildSmoothBHTD(s, 1, H_q, T_q, D);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try buildSmoothBHTD(s, 1, H_kv, T_k, D);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try buildSmoothBHTD(s, 1, H_kv, T_k, D);
    defer _ = mlx.mlx_array_free(v_dense);

    var qk = try quantizeAffine(s, k_dense, 64, bits);
    defer qk.deinit();
    var qv = try quantizeAffine(s, v_dense, 64, bits);
    defer qv.deinit();

    const k_ref = try dequantizeAffine(s, qk.q, qk.scales, qk.biases, 64, bits);
    defer _ = mlx.mlx_array_free(k_ref);
    const v_ref = try dequantizeAffine(s, qv.q, qv.scales, qv.biases, 64, bits);
    defer _ = mlx.mlx_array_free(v_ref);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    // MLX's fast SDPA broadcasts GQA natively (H_q vs H_kv).
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(
        &ref,
        q,
        k_ref,
        v_ref,
        scale,
        mask_mode,
        mask_arr,
        .{ .ctx = null },
        false,
        s,
    ));

    const cand = try quantAttention(
        q,
        .{ .q = qk.q, .scales = qk.scales, .biases = qk.biases },
        .{ .q = qv.q, .scales = qv.scales, .biases = qv.biases },
        bits,
        64,
        scale,
        mask_mode,
        mask_arr,
        s,
    );
    defer _ = mlx.mlx_array_free(cand);

    // Output shape must be the ungrouped [1, H_q, T_q, D].
    const cand_shape = mlx.getShape(cand);
    try testing.expectEqual(@as(usize, 4), cand_shape.len);
    try testing.expectEqual(H_q, cand_shape[1]);
    try testing.expectEqual(T_q, cand_shape[2]);
    try testing.expectEqual(D, cand_shape[3]);

    const ref_flat = try readF32Flat(s, ref, testing.allocator);
    defer testing.allocator.free(ref_flat);
    const cand_flat = try readF32Flat(s, cand, testing.allocator);
    defer testing.allocator.free(cand_flat);
    try testing.expectEqual(ref_flat.len, cand_flat.len);
    var max_err: f32 = 0;
    for (ref_flat, cand_flat) |r, c| {
        // NaN-blind comparisons pass on an all-NaN candidate (NaN > x is
        // false) — the composed causal arm shipped NaN for months behind
        // exactly this hole. Finiteness is asserted BEFORE the diff.
        try testing.expect(!std.math.isNan(c));
        const e = @abs(r - c);
        if (e > max_err) max_err = e;
    }
    if (max_err >= 0.05) {
        std.debug.print("gqaParityCase Hq={d} Hkv={d} Tq={d} Tk={d} D={d} bits={d} mode={s}: max_err={d}\n", .{ H_q, H_kv, T_q, T_k, D, bits, mask_mode, max_err });
    }
    try testing.expect(max_err < 0.05);
}

test "quantAttention GQA 4:1 decode (T_q=1) matches dense SDPA, 4/8-bit" {
    const none = mlx.mlx_array{ .ctx = null };
    try gqaParityCase(8, 2, 1, 16, 4, "", none);
    try gqaParityCase(8, 2, 1, 16, 8, "", none);
}

test "quantAttention GQA 6:1 decode (T_q=1) matches dense SDPA (laguna ratio)" {
    const none = mlx.mlx_array{ .ctx = null };
    try gqaParityCase(48, 8, 1, 24, 8, "", none);
}

test "quantAttention GQA 4:1 causal T_q=4 matches dense SDPA" {
    const none = mlx.mlx_array{ .ctx = null };
    try gqaParityCase(8, 2, 4, 12, 4, "causal", none);
    try gqaParityCase(8, 2, 4, 12, 8, "causal", none);
}

test "quantAttention GQA 6:1 causal T_q=9 matches dense SDPA (MTP verify width)" {
    const none = mlx.mlx_array{ .ctx = null };
    try gqaParityCase(12, 2, 9, 24, 8, "causal", none);
}

test "quantAttention GQA 4:1 causal at gemma geometry (D=256, T=15, 4-bit)" {
    // The exact live shape that answered "<pad><pad>" on gemma-4-e4b under
    // --kv-attn-mode fused (Hq=8, Hkv=2, hd 256, 4-bit, 15-token prefill).
    const none = mlx.mlx_array{ .ctx = null };
    try gqaParityCaseD(8, 2, 15, 15, 256, 4, "causal", none);
}

test "quantAttention GQA 4:1 array mask T_q=4 matches dense SDPA" {
    const s = mlx.gpuStream();
    // Additive [1, 1, 4, 12] mask: block the first 3 kv positions for every
    // query row (sliding-window-ish shape), 0 elsewhere.
    const t_q: usize = 4;
    const t_k: usize = 12;
    var buf: [t_q * t_k]f32 = undefined;
    for (0..t_q) |r| {
        for (0..t_k) |c| {
            buf[r * t_k + c] = if (c < 3) -std.math.inf(f32) else 0.0;
        }
    }
    const shape = [_]c_int{ 1, 1, t_q, t_k };
    const mask_f32 = mlx.mlx_array_new_data(&buf, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(mask_f32);
    var mask_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_bf16);
    try mlx.check(mlx.mlx_astype(&mask_bf16, mask_f32, .bfloat16, s));

    try gqaParityCase(8, 2, 4, 12, 8, "array", mask_bf16);
}

test "kv-quant decode µbench (diag kvq-ubench)" {
    // Phase 0 deliverable (docs/kv-quant-perf.md): time the three decode
    // read paths at T_q=1 — (a) fused grouped-Q quantAttention, (b) dense
    // mode (full-cache dequant + SDPA, what --kv-quant users get today),
    // (c) kv-quant off (SDPA over resident dense K/V). µbench wins can lose
    // live — this SCOPES the work; the live A/B decides defaults.
    const raw = env.get(.KVQ_UBENCH);
    if (raw == null or std.mem.eql(u8, std.mem.sliceTo(raw.?, 0), "0")) return;

    const s = mlx.gpuStream();
    const D: c_int = 128;
    const ratios = [_][2]c_int{ .{ 8, 8 }, .{ 32, 8 }, .{ 48, 8 } };
    const lens = [_]c_int{ 2048, 8192, 32768 };
    const bits_list = [_]u8{ 4, 8 };
    const iters: usize = 20;
    const warmup: usize = 3;

    std.debug.print("\n[kvq-ubench] Hq/Hkv  T_k    bits  fused_ms  dense_ms  off_ms\n", .{});
    for (ratios) |r| {
        const H_q = r[0];
        const H_kv = r[1];
        for (lens) |T_k| {
            for (bits_list) |bits| {
                const q = try buildSmoothBHTD(s, 1, H_q, 1, D);
                defer _ = mlx.mlx_array_free(q);
                const k_dense = try buildSmoothBHTD(s, 1, H_kv, T_k, D);
                defer _ = mlx.mlx_array_free(k_dense);
                const v_dense = try buildSmoothBHTD(s, 1, H_kv, T_k, D);
                defer _ = mlx.mlx_array_free(v_dense);
                var qk = try quantizeAffine(s, k_dense, 64, bits);
                defer qk.deinit();
                var qv = try quantizeAffine(s, v_dense, 64, bits);
                defer qv.deinit();
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
                const none = mlx.mlx_array{ .ctx = null };

                // Pre-evaluate inputs so setup cost never bills a path.
                {
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_vector_array_append_value(ev, q);
                    _ = mlx.mlx_vector_array_append_value(ev, k_dense);
                    _ = mlx.mlx_vector_array_append_value(ev, qk.q);
                    _ = mlx.mlx_vector_array_append_value(ev, qv.q);
                    try mlx.check(mlx.mlx_eval(ev));
                }

                // Zig 0.17 has no std.time.Timer; time via std.Io
                // (same pattern as transformer.zig's ProfClock).
                const io = std.Io.Threaded.global_single_threaded.io();
                var mark = std.Io.Timestamp.now(io, .boot);
                const Lap = struct {
                    fn reset(m: *std.Io.Timestamp, io_: std.Io) void {
                        m.* = std.Io.Timestamp.now(io_, .boot);
                    }
                    fn read(m: *const std.Io.Timestamp, io_: std.Io) u64 {
                        return @intCast(m.untilNow(io_, .boot).nanoseconds);
                    }
                };

                // (a) fused grouped-Q
                var fused_ns: u64 = 0;
                for (0..warmup + iters) |i| {
                    if (i == warmup) Lap.reset(&mark, io);
                    const out = try quantAttention(
                        q,
                        .{ .q = qk.q, .scales = qk.scales, .biases = qk.biases },
                        .{ .q = qv.q, .scales = qv.scales, .biases = qv.biases },
                        bits,
                        64,
                        scale,
                        "",
                        none,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(out);
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_vector_array_append_value(ev, out);
                    try mlx.check(mlx.mlx_eval(ev));
                }
                fused_ns = Lap.read(&mark, io);

                // (b) dense mode: full dequant + SDPA per step
                var dense_ns: u64 = 0;
                for (0..warmup + iters) |i| {
                    if (i == warmup) Lap.reset(&mark, io);
                    const kd = try dequantizeAffine(s, qk.q, qk.scales, qk.biases, 64, bits);
                    defer _ = mlx.mlx_array_free(kd);
                    const vd = try dequantizeAffine(s, qv.q, qv.scales, qv.biases, 64, bits);
                    defer _ = mlx.mlx_array_free(vd);
                    var out = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, kd, vd, scale, "", none, .{ .ctx = null }, false, s));
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_vector_array_append_value(ev, out);
                    try mlx.check(mlx.mlx_eval(ev));
                }
                dense_ns = Lap.read(&mark, io);

                // (c) kv-quant off: SDPA over resident dense K/V
                var off_ns: u64 = 0;
                for (0..warmup + iters) |i| {
                    if (i == warmup) Lap.reset(&mark, io);
                    var out = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, k_dense, v_dense, scale, "", none, .{ .ctx = null }, false, s));
                    const ev = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev);
                    _ = mlx.mlx_vector_array_append_value(ev, out);
                    try mlx.check(mlx.mlx_eval(ev));
                }
                off_ns = Lap.read(&mark, io);

                const to_ms = struct {
                    fn f(ns: u64, n: usize) f64 {
                        return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(n)) / 1e6;
                    }
                }.f;
                std.debug.print("[kvq-ubench] {d}/{d}  {d}  {d}  {d:.3}  {d:.3}  {d:.3}\n", .{
                    H_q, H_kv, T_k, bits, to_ms(fused_ns, iters), to_ms(dense_ns, iters), to_ms(off_ns, iters),
                });
                _ = mlx.mlx_clear_cache();
            }
        }
    }
}

test "quantAttention causal mask matches dense SDPA (prefill, T_q=T_k=4)" {
    const s = mlx.gpuStream();
    const B: c_int = 1;
    const H: c_int = 2;
    const T: c_int = 4;
    const D: c_int = 64;
    const q = try buildSmoothBHTD(s, B, H, T, D);
    defer _ = mlx.mlx_array_free(q);
    const k_dense = try buildSmoothBHTD(s, B, H, T, D);
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try buildSmoothBHTD(s, B, H, T, D);
    defer _ = mlx.mlx_array_free(v_dense);

    var qk = try quantizeAffine(s, k_dense, 64, 4);
    defer qk.deinit();
    var qv = try quantizeAffine(s, v_dense, 64, 4);
    defer qv.deinit();

    const k_ref = try dequantizeAffine(s, qk.q, qk.scales, qk.biases, 64, 4);
    defer _ = mlx.mlx_array_free(k_ref);
    const v_ref = try dequantizeAffine(s, qv.q, qv.scales, qv.biases, 64, 4);
    defer _ = mlx.mlx_array_free(v_ref);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    const none_mask = mlx.mlx_array{ .ctx = null };
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(
        &ref,
        q,
        k_ref,
        v_ref,
        scale,
        "causal",
        none_mask,
        .{ .ctx = null },
        false,
        s,
    ));

    const cand = try quantAttention(
        q,
        .{ .q = qk.q, .scales = qk.scales, .biases = qk.biases },
        .{ .q = qv.q, .scales = qv.scales, .biases = qv.biases },
        4,
        64,
        scale,
        "causal",
        none_mask,
        s,
    );
    defer _ = mlx.mlx_array_free(cand);

    const ref_flat = try readF32Flat(s, ref, testing.allocator);
    defer testing.allocator.free(ref_flat);
    const cand_flat = try readF32Flat(s, cand, testing.allocator);
    defer testing.allocator.free(cand_flat);
    var max_err: f32 = 0;
    for (ref_flat, cand_flat) |r, c| {
        // NaN-blind comparisons pass on an all-NaN candidate (NaN > x is
        // false) — the composed causal arm shipped NaN for months behind
        // exactly this hole. Finiteness is asserted BEFORE the diff.
        try testing.expect(!std.math.isNan(c));
        const e = @abs(r - c);
        if (e > max_err) max_err = e;
    }
    try testing.expect(max_err < 0.05);
}


test "KVQuantConfig.symI8 geometry, parsing and wireName preserve affine backward compatibility" {
    const sym = KVQuantConfig.symI8();
    try testing.expectEqual(Scheme.sym_i8, sym.scheme);
    try testing.expectEqual(@as(u8, 8), sym.bits);
    try testing.expectEqual(@as(u32, 16), sym.group_size);
    try testing.expect(sym.isSym8());
    try testing.expect(sym.isQuant());
    try testing.expect(!sym.hasBiases());
    try testing.expectEqual(@as(usize, 4), sym.bufferCount());
    try testing.expect(sym.validWidth(128));
    try testing.expect(sym.validWidth(192));
    try testing.expect(sym.validWidth(256));
    try testing.expect(!sym.validWidth(0));
    try testing.expect(!sym.validWidth(24));
    try testing.expectEqualStrings("sym8gs16", sym.wireName());

    // Backward compat: "8" / 8 remain affine(8) with 6 buffers.
    const a8_str = KVQuantConfig.fromString("8").?;
    try testing.expectEqual(KVQuantConfig.affine(8), a8_str);
    try testing.expect(a8_str.hasBiases());
    try testing.expect(!a8_str.isSym8());
    try testing.expectEqual(@as(usize, 6), a8_str.bufferCount());
    try testing.expectEqualStrings("8", a8_str.wireName());
    try testing.expectEqual(KVQuantConfig.affine(8), KVQuantConfig.fromJsonValue(.{ .integer = 8 }).?);
    try testing.expectEqual(KVQuantConfig.dense, KVQuantConfig.fromString("off").?);
    try testing.expectEqual(@as(usize, 2), KVQuantConfig.dense.bufferCount());

    for ([_][]const u8{ "sym8gs16", "sym8", "sym_i8" }) |tok| {
        try testing.expectEqual(sym, KVQuantConfig.fromString(tok).?);
        try testing.expectEqual(sym, KVQuantConfig.fromJsonValue(.{ .string = tok }).?);
    }
    try testing.expectEqual(@as(?KVQuantConfig, null), KVQuantConfig.fromString("sym4"));
    try testing.expectEqual(@as(?KVQuantConfig, null), KVQuantConfig.fromJsonValue(.{ .integer = 16 }));
}

test "quantizeSymI8 + dequantizeSymI8 round-trip at gs=16 (D=256 and D=192) with finite extremes and exact ties" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    for ([_]c_int{ 256, 192 }) |dim| {
        const src = try buildSmoothBf16(s, dim);
        defer _ = mlx.mlx_array_free(src);

        var qkv = try quantizeSymI8(s, src, sym_i8_group_size);
        defer qkv.deinit();

        try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(qkv.q));
        try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(qkv.scales));
        const qs = mlx.getShape(qkv.q);
        const scs = mlx.getShape(qkv.scales);
        try testing.expectEqual(@divExact(dim, 4), qs[qs.len - 1]);
        try testing.expectEqual(@divExact(dim, 16), scs[scs.len - 1]);

        const deq = try dequantizeSymI8(s, qkv.q, qkv.scales, sym_i8_group_size, .bfloat16);
        defer _ = mlx.mlx_array_free(deq);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(deq));

        const orig = try readF32Flat(s, src, testing.allocator);
        defer testing.allocator.free(orig);
        const got = try readF32Flat(s, deq, testing.allocator);
        defer testing.allocator.free(got);
        try testing.expectEqual(orig.len, got.len);
        var max_err: f32 = 0;
        for (orig, got) |o, g| {
            try testing.expect(std.math.isFinite(g));
            max_err = @max(max_err, @abs(o - g));
        }
        try testing.expect(max_err < 0.02);
    }

    // Extremes: 2^110 clamp, zero group, NaN/+Inf/-Inf excluded from peak & quantized to 0,
    // subnormal floor 2^-24 preserved while 2^-30 rounds to 0, exact half-to-even tie via precise::divide.
    var vals: [80]f32 = @splat(0);
    for (0..16) |i| vals[i] = std.math.ldexp(@as(f32, 1.0), 110);
    for (16..32) |i| vals[i] = 0.0;
    for (32..48) |i| vals[i] = if (i == 35) std.math.nan(f32) else 1.5;
    vals[36] = std.math.inf(f32);
    vals[37] = -std.math.inf(f32);
    vals[48] = 0x1p-24;
    vals[49] = 0x1p-30;
    const scale: f32 = 1.044921875;
    vals[64] = 127.0 * scale;
    vals[65] = 62.5 * scale;
    vals[66] = -62.5 * scale;
    const shape = [_]c_int{ 1, 1, 1, vals.len };
    const ext = mlx.mlx_array_new_data(&vals, &shape, 4, .float32);
    defer _ = mlx.mlx_array_free(ext);
    var qe = try quantizeSymI8(s, ext, sym_i8_group_size);
    defer qe.deinit();
    const de = try dequantizeSymI8(s, qe.q, qe.scales, sym_i8_group_size, .float32);
    defer _ = mlx.mlx_array_free(de);
    const out = try readF32Flat(s, de, testing.allocator);
    defer testing.allocator.free(out);
    try testing.expectEqual(@as(f32, 127.0 * 65504.0), out[0]);
    for ([_]usize{ 16, 35, 36, 37, 49 }) |i| try testing.expectEqual(@as(f32, 0.0), out[i]);
    try testing.expectEqual(@as(f32, 0x1p-24), out[48]);
    try testing.expectEqual(62.0 * scale, out[65]);
    try testing.expectEqual(-62.0 * scale, out[66]);
    for (out) |v| try testing.expect(std.math.isFinite(v));
}

test "dequantizeSymI8 sanitizes non-finite fp16 scales to zero" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const q_rows = [_]u32{
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
        0x01010101, 0x01010101, 0x01010101, 0x01010101,
    };
    const q_sh = [_]c_int{ 1, 1, 4, 4 };
    const qr = mlx.mlx_array_new_data(&q_rows, &q_sh, 4, .uint32);
    defer _ = mlx.mlx_array_free(qr);
    // fp16 bit patterns: NaN = 0x7e00, +Inf = 0x7c00, -Inf = 0xfc00, finite 1.0 = 0x3c00
    const sc_bits = [_]u16{ 0x7e00, 0x7c00, 0xfc00, 0x3c00 };
    const sc_sh = [_]c_int{ 1, 1, 4, 1 };
    const sc = mlx.mlx_array_new_data(&sc_bits, &sc_sh, 4, .float16);
    defer _ = mlx.mlx_array_free(sc);
    const de = try dequantizeSymI8(s, qr, sc, sym_i8_group_size, .float32);
    defer _ = mlx.mlx_array_free(de);
    const out = try readF32Flat(s, de, testing.allocator);
    defer testing.allocator.free(out);
    for (out[0..48]) |v| try testing.expectEqual(@as(f32, 0.0), v);
    for (out[48..64]) |v| try testing.expectEqual(@as(f32, 1.0), v);
}

test "quantizeSymI8Pair and appendSymI8InPlace match quantizeSymI8 bit-for-bit on transposed strided K/V" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    // Build [B=1, S=5, H=2, D] then transpose axes [0,2,1,3] -> strided [1, 2, 5, D] with strides[3]==1.
    const k_raw = try buildSmoothBHTD(s, 1, 5, 2, 192);
    defer _ = mlx.mlx_array_free(k_raw);
    const v_raw = try buildSmoothBHTD(s, 1, 5, 2, 128);
    defer _ = mlx.mlx_array_free(v_raw);
    const axes = [_]c_int{ 0, 2, 1, 3 };
    var k_strided = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_strided);
    var v_strided = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_strided);
    try mlx.check(mlx.mlx_transpose_axes(&k_strided, k_raw, &axes, 4, s));
    try mlx.check(mlx.mlx_transpose_axes(&v_strided, v_raw, &axes, 4, s));

    var pair = try quantizeSymI8Pair(s, k_strided, v_strided, sym_i8_group_size);
    defer pair.deinit();
    var ref_k = try quantizeSymI8(s, k_strided, sym_i8_group_size);
    defer ref_k.deinit();
    var ref_v = try quantizeSymI8(s, v_strided, sym_i8_group_size);
    defer ref_v.deinit();

    for ([_][2]mlx.mlx_array{
        .{ pair.k.q, ref_k.q },
        .{ pair.k.scales, ref_k.scales },
        .{ pair.v.q, ref_v.q },
        .{ pair.v.scales, ref_v.scales },
    }) |ab| {
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, ab[0], ab[1], false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }

    var dsts = [4]mlx.mlx_array{
        mlx.mlx_array_new(),
        mlx.mlx_array_new(),
        mlx.mlx_array_new(),
        mlx.mlx_array_new(),
    };
    defer for (dsts) |d| {
        _ = mlx.mlx_array_free(d);
    };
    try mlx.check(mlx.mlx_zeros(&dsts[0], &[_]c_int{ 1, 2, 8, 48 }, 4, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&dsts[1], &[_]c_int{ 1, 2, 8, 12 }, 4, .float16, s));
    try mlx.check(mlx.mlx_zeros(&dsts[2], &[_]c_int{ 1, 2, 8, 32 }, 4, .uint32, s));
    try mlx.check(mlx.mlx_zeros(&dsts[3], &[_]c_int{ 1, 2, 8, 8 }, 4, .float16, s));
    try appendSymI8InPlace(s, k_strided, v_strided, &dsts, 2, sym_i8_group_size);
    for (dsts, [_]mlx.mlx_array{ ref_k.q, ref_k.scales, ref_v.q, ref_v.scales }) |dst, ref| {
        const sh = mlx.getShape(dst);
        var sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, dst, &[_]c_int{ 0, 0, 2, 0 }, 4, &[_]c_int{ sh[0], sh[1], 7, sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, sl, ref, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}
