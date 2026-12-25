//! Fused Apple Silicon Metal kernels for NemoChonk (`mistral_large5`):
//! - `gdpConvSiluL2`: fused strided depthwise causal Conv1d (FP32) + SiLU + L2-norm(Q, K) + conv cache tail
//! - `gdpHouseholder` / `gdpHouseholderPrefill`: fused K_hh Householder delta-rule recurrence (decode/verify + blocked-SRAM prefill)
//! - `dsaIndexerScores` / `dsaSparseMqaPrefill`: fused MMA Lightning Indexer scoring + zero-materialization Flash Sparse MQA prefill
//! - `wideReadRms` / `wideWrite`: fused FP32 wide-residual stream readout + RMSNorm and stream write
//! - `clampedRelu2` / `rmsNormGatedPostStrided`: fused Clamped-ReLU² and strided multi-SG gate-first RMSNormGated
//! - `lmHeadBf16F32`: BF16-weight -> FP32-logits GEMV / small-GEMM directly on row-major `[V, K]` BF16 weights.
//!
//! The expert activation and wide residuals also dispatch on CUDA. Unsupported streams and shapes use MLX ops.

const std = @import("std");
const fusion = @import("fusion_cuda.zig");
const device = @import("../../mlx/device.zig");
const KernelCfgCache = @import("../../mlx/kernel_cache.zig").KernelCfgCache;
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;

const Array = mlx.mlx_array;

const ShapeKey = struct {
    dims: [8]c_int = @splat(0),
    len: u8 = 0,

    fn from(sh: []const c_int) ShapeKey {
        var key: ShapeKey = .{};
        for (sh, 0..) |d, i| key.dims[i] = d;
        key.len = @intCast(sh.len);
        return key;
    }
};

const GdpConvCfgKey = struct { t_len: c_int, k_w: c_int, h: c_int, dk: c_int, dv: c_int, khh: c_int, conv_dt: mlx.mlx_dtype };
const GdpBlkCfgKey = struct { t_len: c_int, h: c_int, dk: c_int, dv: c_int, khh: c_int, db: c_int };
const GdpDecCfgKey = struct { t_len: c_int, h: c_int, dk: c_int, dv: c_int, khh: c_int };
const WideReadCfgKey = struct { b: c_int, t: c_int, s_cnt: c_int, h: c_int, out_dt: mlx.mlx_dtype };
const WideWriteCfgKey = struct { b: c_int, t: c_int, s_cnt: c_int, h: c_int, r_dt: mlx.mlx_dtype };
const Relu2CfgKey = struct { shape: ShapeKey, out_dt: mlx.mlx_dtype };
const RmsNormGatedCfgKey = struct { t: c_int, h: c_int, dv: c_int, out_dt: mlx.mlx_dtype, per_head_w: bool };
const LmHeadCfgKey = struct { m: c_int, v: c_int, k: c_int, x_dt: mlx.mlx_dtype };
const MxExpertKey = struct { runs: bool, mapped: bool, rows: c_int, picks: c_int, slots: c_int, n: c_int, k: c_int };

var gdp_conv_cfgs = KernelCfgCache(GdpConvCfgKey, 1, 8){};
var gdp_conv_tree_cfgs = KernelCfgCache(GdpConvCfgKey, 1, 8){};
var gdp_blk_cfgs = KernelCfgCache(GdpBlkCfgKey, 1, 8){};
var gdp_dec_cfgs = KernelCfgCache(GdpDecCfgKey, 1, 8){};
var gdp_dec_seq_cfgs = KernelCfgCache(GdpDecCfgKey, 1, 8){};
var gdp_dec_tree_cfgs = KernelCfgCache(GdpDecCfgKey, 1, 8){};
var wide_read_cfgs = KernelCfgCache(WideReadCfgKey, 1, 8){};
var wide_write_cfgs = KernelCfgCache(WideWriteCfgKey, 1, 8){};
var clamped_relu2_cfgs = KernelCfgCache(Relu2CfgKey, 1, 8){};
var rms_norm_gated_cfgs = KernelCfgCache(RmsNormGatedCfgKey, 1, 8){};
var lm_head_small_cfgs = KernelCfgCache(LmHeadCfgKey, 1, 8){};
var lm_head_wide_cfgs = KernelCfgCache(LmHeadCfgKey, 1, 8){};
var mx_expert_cfgs = KernelCfgCache(MxExpertKey, 1, 8){};

pub const GdpResult = struct {
    /// Output `[1, T, H, Dv]` float32.
    y: Array,
    /// Final state `[1, H, Dv, Dk]` float32.
    state: Array,
    /// Per-token post-Householder states `[T, 1, H, Dv, Dk]` float32 when `capture_seq == true`, else `.{}`.
    state_seq: Array = .{},
};

pub const GdpConvResult = struct {
    /// Post-conv SiLU + L2-normalized Q * (1/sqrt(Dk)): `[1, T, H, Dk]` float32.
    q_hat: Array,
    /// Post-conv SiLU + L2-normalized K: `[1, T, H, Khh, Dk]` float32.
    k_hat: Array,
    /// Post-conv SiLU V: `[1, T, H, Khh, Dv]` float32.
    v_act: Array,
    /// Updated conv cache tail `[1, W-1, conv_dim]` in `prev_conv`'s dtype.
    new_conv: Array,
};

pub fn useMetal(s: mlx.mlx_stream) bool {
    return mlx.metalKernelsAvailable() and mlx.streamIsGpu(s);
}

pub fn compileKernelEx(
    comptime name: [*:0]const u8,
    comptime input_names: []const [*:0]const u8,
    comptime output_names: []const [*:0]const u8,
    comptime source: [*:0]const u8,
    comptime header: [*:0]const u8,
    comptime ensure_row_contiguous: bool,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(output_names.ptr, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, ensure_row_contiguous, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn compileKernel(
    comptime name: [*:0]const u8,
    comptime input_names: []const [*:0]const u8,
    comptime output_names: []const [*:0]const u8,
    comptime source: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    return compileKernelEx(name, input_names, output_names, source, "", true);
}

pub const MMA_HEADER: [:0]const u8 =
    \\#include <metal_simdgroup_matrix>
    \\inline short2 nc_coord(ushort lane) {
    \\  const short qid = lane / 4;
    \\  const short fm = (qid & 4) + ((lane / 2) % 4);
    \\  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    \\  return short2(fn, fm);
    \\}
    \\inline void nc_mma(thread float2 &d, float2 a, float2 b) {
    \\  metal::simdgroup_float8x8 D, A, B, C;
    \\  A.thread_elements()[0] = a.x;
    \\  A.thread_elements()[1] = a.y;
    \\  B.thread_elements()[0] = b.x;
    \\  B.thread_elements()[1] = b.y;
    \\  C.thread_elements()[0] = d.x;
    \\  C.thread_elements()[1] = d.y;
    \\  simdgroup_multiply_accumulate(D, A, B, C);
    \\  d.x = D.thread_elements()[0];
    \\  d.y = D.thread_elements()[1];
    \\}
    \\inline float nc_row_max(float2 v) {
    \\  float t = metal::max(v.x, v.y);
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
    \\  t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
    \\  return t;
    \\}
    \\inline float nc_row_sum(float2 v) {
    \\  float t = v.x + v.y;
    \\  t += metal::simd_shuffle_xor(t, ushort(1));
    \\  t += metal::simd_shuffle_xor(t, ushort(8));
    \\  return t;
    \\}
    \\
;

// ── 1. Fused GDP Householder Recurrence ──

pub fn gdpHouseholderSource(comptime capture_seq: bool) [:0]const u8 {
    const seq_write = if (capture_seq)
        \\  const size_t seq_off = size_t(t) * size_t(seq_stride) + st_off;
        \\  for (int i = 0; i < N; ++i) {
        \\    state_seq[seq_off + uint(i) * 32 + dk_idx] = state[i];
        \\  }
        \\
    else
        "";
    return std.fmt.comptimePrint(
        \\const uint dk_idx = thread_position_in_threadgroup.x;
        \\const uint dv_idx = thread_position_in_grid.y;
        \\const uint h_idx  = thread_position_in_grid.z;
        \\constexpr int N = Dk / 32;
        \\const int T_len = T;
        \\const size_t st_off = (size_t(h_idx) * size_t(Dv) + size_t(dv_idx)) * size_t(Dk);
        \\float state[N];
        \\for (int i = 0; i < N; ++i) {{
        \\  state[i] = state_in[st_off + uint(i) * 32 + dk_idx];
        \\}}
        \\const float q_scale = metal::precise::rsqrt(float(Dk));
        \\for (int t = 0; t < T_len; ++t) {{
        \\  const size_t th = size_t(t) * size_t(H) + size_t(h_idx);
        \\  const float gd = g_decay[th];
        \\  for (int i = 0; i < N; ++i) {{
        \\    state[i] *= gd;
        \\  }}
        \\  const size_t khh_base = th * size_t(Khh);
        \\  for (int j = 0; j < Khh; ++j) {{
        \\    const size_t k_off = (khh_base + size_t(j)) * size_t(Dk);
        \\    float kv[N];
        \\    float k_ss = 0.0f;
        \\    for (int i = 0; i < N; ++i) {{
        \\      const float x = k[k_off + uint(i) * 32 + dk_idx];
        \\      kv[i] = x;
        \\      k_ss = fma(x, x, k_ss);
        \\    }}
        \\    const float k_inv = metal::precise::rsqrt(simd_sum(k_ss) + 1e-6f);
        \\    float kv_mem = 0.0f;
        \\    for (int i = 0; i < N; ++i) {{
        \\      kv[i] *= k_inv;
        \\      kv_mem = fma(state[i], kv[i], kv_mem);
        \\    }}
        \\    const float v_val = v[(khh_base + size_t(j)) * size_t(Dv) + size_t(dv_idx)];
        \\    const float b_val = beta[khh_base + size_t(j)];
        \\    const float delta = (v_val - simd_sum(kv_mem)) * b_val;
        \\    for (int i = 0; i < N; ++i) {{
        \\      state[i] = fma(kv[i], delta, state[i]);
        \\    }}
        \\  }}
        \\  const size_t q_off = th * size_t(Dk);
        \\  float qv[N];
        \\  float q_ss = 0.0f;
        \\  for (int i = 0; i < N; ++i) {{
        \\    const float x = q[q_off + uint(i) * 32 + dk_idx];
        \\    qv[i] = x;
        \\    q_ss = fma(x, x, q_ss);
        \\  }}
        \\  const float q_inv = metal::precise::rsqrt(simd_sum(q_ss) + 1e-6f) * q_scale;
        \\  float out = 0.0f;
        \\  for (int i = 0; i < N; ++i) {{
        \\    out = fma(state[i], qv[i] * q_inv, out);
        \\  }}
        \\  out = simd_sum(out);
        \\  if (thread_index_in_simdgroup == 0) {{
        \\    y[th * size_t(Dv) + size_t(dv_idx)] = out;
        \\  }}
        \\{s}}}
        \\for (int i = 0; i < N; ++i) {{
        \\  state_out[st_off + uint(i) * 32 + dk_idx] = state[i];
        \\}}
    , .{seq_write});
}

fn getGdpKernel(comptime capture_seq: bool) !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        const cap = capture_seq;
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = if (capture_seq)
        [_][*:0]const u8{ "q", "k", "v", "g_decay", "beta", "state_in", "T", "seq_stride" }
    else
        [_][*:0]const u8{ "q", "k", "v", "g_decay", "beta", "state_in", "T" };
    const out_names = if (capture_seq)
        [_][*:0]const u8{ "y", "state_seq", "state_out" }
    else
        [_][*:0]const u8{ "y", "state_out" };
    const name = if (capture_seq) "nemochonk_gdp_hh_seq" else "nemochonk_gdp_hh";
    const k = try compileKernel(name, &in_names, &out_names, gdpHouseholderSource(capture_seq));
    Cache.kernel = k;
    return k;
}

fn l2NormOps(sc: *Scope, x: Array, eps: f32) !Array {
    const sq = try sc.mul(x, x);
    var sum_raw = mlx.mlx_array_new();
    const ss = try sc.res(mlx.mlx_sum_axis(&sum_raw, sq, -1, true, sc.s), &sum_raw);
    const denom = try sc.addS(ss, eps);
    var rsq_raw = mlx.mlx_array_new();
    const inv = try sc.res(mlx.mlx_rsqrt(&rsq_raw, denom, sc.s), &rsq_raw);
    return sc.mul(x, inv);
}

fn gdpHouseholderOps(
    sc: *Scope,
    q: Array,
    k: Array,
    v: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
    capture_seq: bool,
) !GdpResult {
    const qsh = mlx.getShape(q); // [1, T, H, Dk]
    const ksh = mlx.getShape(k); // [1, T, H, Khh, Dk]
    const vsh = mlx.getShape(v); // [1, T, H, Khh, Dv]
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];

    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    const q_hat = try sc.mulS(try l2NormOps(sc, q, 1e-6), q_scale);
    const k_hat = try l2NormOps(sc, k, 1e-6);

    var state = state_in;
    const ys = try sc.a.alloc(Array, @intCast(t_len));
    defer sc.a.free(ys);
    const seqs = try sc.a.alloc(Array, if (capture_seq) @intCast(t_len) else 0);
    defer sc.a.free(seqs);

    var t: c_int = 0;
    while (t < t_len) : (t += 1) {
        const gt = try sc.reshape(try sc.slice(g_decay, 1, t, t + 1), &.{ 1, h, 1, 1 });
        state = try sc.mul(state, gt);

        var j: c_int = 0;
        while (j < khh) : (j += 1) {
            const kt_5 = try sc.slice(try sc.slice(k_hat, 1, t, t + 1), 3, j, j + 1);
            const k_col = try sc.reshape(kt_5, &.{ 1, h, dk, 1 });
            const k_row = try sc.reshape(kt_5, &.{ 1, h, 1, dk });
            const vt_5 = try sc.slice(try sc.slice(v, 1, t, t + 1), 3, j, j + 1);
            const v_col = try sc.reshape(vt_5, &.{ 1, h, dv, 1 });
            const bt_4 = try sc.slice(try sc.slice(beta, 1, t, t + 1), 3, j, j + 1);
            const b_b = try sc.reshape(bt_4, &.{ 1, h, 1, 1 });

            const kv_mem = try sc.matmul(state, k_col);
            const delta = try sc.mul(try sc.sub(v_col, kv_mem), b_b);
            state = try sc.add(state, try sc.matmul(delta, k_row));
        }

        const qt = try sc.reshape(try sc.slice(q_hat, 1, t, t + 1), &.{ 1, h, dk, 1 });
        const yt = try sc.reshape(try sc.matmul(state, qt), &.{ 1, 1, h, dv });
        ys[@intCast(t)] = yt;
        if (capture_seq) seqs[@intCast(t)] = state;
    }

    const y_all = if (t_len == 1) ys[0] else try sc.concat(ys, 1);
    const seq_all: Array = if (capture_seq) blk: {
        const vec = mlx.mlx_vector_array_new_data(seqs.ptr, seqs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var st_seq = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_stack_axis(&st_seq, vec, 0, sc.s), &st_seq);
    } else .{};
    return .{ .y = y_all, .state = state, .state_seq = seq_all };
}

/// Fused GDP Householder recurrence: L2-norms `q` (with `1/sqrt(Dk)`) and `k` (`eps=1e-6`),
/// applies single `g_decay` per token, runs `Khh` Householder updates, reads out once per token,
/// and optionally captures `[T, 1, H, Dv, Dk]` per-token states in one Metal dispatch.
pub fn gdpHouseholder(
    sc: *Scope,
    q: Array,
    k: Array,
    v: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
    capture_seq: bool,
) !GdpResult {
    const qsh = mlx.getShape(q); // [1, T, H, Dk]
    const ksh = mlx.getShape(k); // [1, T, H, Khh, Dk]
    const vsh = mlx.getShape(v); // [1, T, H, Khh, Dv]
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];

    if (useMetal(sc.s) and dk >= 32 and @rem(dk, 32) == 0 and dv >= 1 and khh >= 1 and
        mlx.mlx_array_dtype(q) == .float32 and mlx.mlx_array_dtype(k) == .float32 and
        mlx.mlx_array_dtype(v) == .float32 and mlx.mlx_array_dtype(g_decay) == .float32 and
        mlx.mlx_array_dtype(beta) == .float32 and mlx.mlx_array_dtype(state_in) == .float32)
    {
        const kern = if (capture_seq) try getGdpKernel(true) else try getGdpKernel(false);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        const y_shape = [_]c_int{ 1, t_len, h, dv };
        const st_shape = [_]c_int{ 1, h, dv, dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 4, .float32));
        if (capture_seq) {
            const seq_shape = [_]c_int{ t_len, 1, h, dv, dk };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &seq_shape, 5, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &st_shape, 4, .float32));

        const tg_y: c_int = if (@rem(dv, 4) == 0) 4 else if (@rem(dv, 2) == 0) 2 else 1;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, dv, h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Dk", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Dv", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Khh", khh));

        const t_arr = try sc.keep(mlx.mlx_array_new_int(t_len));
        const stride_arr = if (capture_seq) try sc.keep(mlx.mlx_array_new_int(h * dv * dk)) else Array{};
        const ins = [_]Array{ q, k, v, g_decay, beta, state_in, t_arr, stride_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, if (capture_seq) 8 else 7);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));

        var y_raw = mlx.mlx_array_new();
        const y = try sc.res(mlx.mlx_vector_array_get(&y_raw, ov, 0), &y_raw);
        if (capture_seq) {
            var seq_raw = mlx.mlx_array_new();
            const seq = try sc.res(mlx.mlx_vector_array_get(&seq_raw, ov, 1), &seq_raw);
            var st_raw = mlx.mlx_array_new();
            const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 2), &st_raw);
            return .{ .y = y, .state = st, .state_seq = seq };
        }
        var st_raw = mlx.mlx_array_new();
        const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 1), &st_raw);
        return .{ .y = y, .state = st };
    }
    return gdpHouseholderOps(sc, q, k, v, g_decay, beta, state_in, capture_seq);
}

// ── 1b. Fused Strided GDP Conv1d + SiLU + L2-Norm & Fast Prefill/Decode Householder ──

pub fn gdpConvSiluL2Source(comptime tree: bool) [:0]const u8 {
    const tile_hdr = if (tree) "" else
        \\const int t_tile = int(threadgroup_position_in_grid.y);
        \\
    ;
    const tile_bounds = if (tree) "" else
        \\const int t0 = t_tile * BT;
        \\if (t0 >= T_len) return;
        \\const int t_end = metal::min(t0 + BT, T_len);
        \\
    ;
    const win_decl = if (tree) "" else
        \\float win[MAX_N][W > 1 ? W - 1 : 1];
        \\
    ;
    const win_init = if (tree) "" else
        \\    for (int r = 0; r < W - 1; ++r) {
        \\      const int src_t = t0 + r - (W - 1);
        \\      if (src_t < 0) {
        \\        win[i][r] = float(prev_conv[long(src_t + W - 1) * prev_s1 + long(c)]);
        \\      } else {
        \\        win[i][r] = float(qkv_src[long(src_t) * src_s1 + long(c)]);
        \\      }
        \\    }
        \\
    ;
    const win_zero = if (tree) "" else
        \\    for (int r = 0; r < W - 1; ++r) win[i][r] = 0.0f;
        \\
    ;
    const loop_hdr = if (tree)
        \\for (int t = 0; t < T_len; ++t) {
        \\  float act[MAX_N];
        \\  float ss = 0.0f;
        \\  const int tap_base = T_len + t * W;
    else
        \\for (int t = t0; t < t_end; ++t) {
        \\  float act[MAX_N];
        \\  float ss = 0.0f;
        \\  const long row_off = long(t) * src_s1 + long(c_base);
    ;
    const tap_dot = if (tree)
        \\      const int c = c_base + d;
        \\      float acc = 0.0f;
        \\      for (int r = 0; r < W; ++r) {
        \\        const int src = tree_table[tap_base + r];
        \\        const float xt = (src < W - 1)
        \\          ? float(prev_conv[long(src) * prev_s1 + long(c)])
        \\          : float(qkv_src[long(src - (W - 1)) * src_s1 + long(c)]);
        \\        acc = fma(xt, cw[i][r], acc);
        \\      }
    else
        \\      const float x_cur = float(qkv_src[row_off + long(d)]);
        \\      float acc = 0.0f;
        \\      for (int r = 0; r < W - 1; ++r) {
        \\        acc = fma(win[i][r], cw[i][r], acc);
        \\      }
        \\      acc = fma(x_cur, cw[i][W - 1], acc);
        \\      for (int r = 0; r + 1 < W - 1; ++r) {
        \\        win[i][r] = win[i][r + 1];
        \\      }
        \\      if (W > 1) win[i][W - 2] = x_cur;
    ;
    const tail_write = if (tree)
        \\if (W > 1) {
        \\  const int last_tap_base = T_len + (T_len - 1) * W;
        \\  for (int i = 0; i < n_iters; ++i) {
        \\    const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\    if (d < dim) {
        \\      const int c = c_base + d;
        \\      for (int r = 0; r < W - 1; ++r) {
        \\        const int src = tree_table[last_tap_base + r + 1];
        \\        const float xt = (src < W - 1)
        \\          ? float(prev_conv[long(src) * prev_s1 + long(c)])
        \\          : float(qkv_src[long(src - (W - 1)) * src_s1 + long(c)]);
        \\        new_conv[long(r) * long(CONV_DIM) + long(c)] = ConvT(xt);
        \\      }
        \\    }
        \\  }
        \\}
    else
        \\if (t_end == T_len && W > 1) {
        \\  for (int i = 0; i < n_iters; ++i) {
        \\    const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\    if (d < dim) {
        \\      const int c = c_base + d;
        \\      for (int r = 0; r < W - 1; ++r) {
        \\        new_conv[long(r) * long(CONV_DIM) + long(c)] = ConvT(win[i][r]);
        \\      }
        \\    }
        \\  }
        \\}
    ;
    return std.fmt.comptimePrint(
        \\const uint lane = thread_position_in_threadgroup.x;
        \\{s}const int slice_id = int(thread_position_in_grid.z);
        \\constexpr int P = 1 + 2 * Khh;
        \\if (slice_id >= H * P) return;
        \\const int h = slice_id / P;
        \\const int part = slice_id % P;
        \\const int T_len = qkv_src_shape[1];
        \\{s}const bool is_q = (part == 0);
        \\const bool is_k = (part >= 1 && part <= Khh);
        \\const int j_idx = is_k ? (part - 1) : (part - 1 - Khh);
        \\const int dim = (is_q || is_k) ? Dk : Dv;
        \\constexpr int Q_DIM = H * Dk;
        \\constexpr int K_DIM = H * Khh * Dk;
        \\constexpr int CONV_DIM = Q_DIM + K_DIM + H * Khh * Dv;
        \\const int c_base = is_q ? (h * Dk)
        \\  : (is_k ? (Q_DIM + (h * Khh + j_idx) * Dk)
        \\          : (Q_DIM + K_DIM + (h * Khh + j_idx) * Dv));
        \\constexpr int MAX_N = ((Dk > Dv ? Dk : Dv) + 31) / 32;
        \\const int n_iters = (dim + 31) / 32;
        \\const bool contig_vec = ((dim & 31) == 0);
        \\float cw[MAX_N][W];
        \\{s}const long prev_s1 = prev_conv_strides[1];
        \\const long src_s1 = qkv_src_strides[1];
        \\for (int i = 0; i < n_iters; ++i) {{
        \\  const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\  if (d < dim) {{
        \\    const int c = c_base + d;
        \\    for (int k = 0; k < W; ++k) {{
        \\      cw[i][k] = conv_w[long(c) * long(W) + k];
        \\    }}
        \\{s}  }} else {{
        \\    for (int k = 0; k < W; ++k) cw[i][k] = 0.0f;
        \\{s}  }}
        \\}}
        \\const float q_scale = is_q ? metal::precise::rsqrt(float(Dk)) : 1.0f;
        \\{s}
        \\  for (int i = 0; i < n_iters; ++i) {{
        \\    const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\    if (d < dim) {{
        \\{s}
        \\      const float e = metal::exp(-metal::abs(acc));
        \\      const float sig = (acc >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
        \\      const float yv = acc * sig;
        \\      act[i] = yv;
        \\      ss = fma(yv, yv, ss);
        \\    }} else {{
        \\      act[i] = 0.0f;
        \\    }}
        \\  }}
        \\  if (is_q) {{
        \\    const float inv = metal::precise::rsqrt(simd_sum(ss) + 1e-6f) * q_scale;
        \\    const long obase = (long(t) * long(H) + long(h)) * long(Dk);
        \\    for (int i = 0; i < n_iters; ++i) {{
        \\      const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\      if (d < Dk) q_hat[obase + d] = act[i] * inv;
        \\    }}
        \\  }} else if (is_k) {{
        \\    const float inv = metal::precise::rsqrt(simd_sum(ss) + 1e-6f);
        \\    const long obase = ((long(t) * long(H) + long(h)) * long(Khh) + long(j_idx)) * long(Dk);
        \\    for (int i = 0; i < n_iters; ++i) {{
        \\      const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\      if (d < Dk) k_hat[obase + d] = act[i] * inv;
        \\    }}
        \\  }} else {{
        \\    const long obase = ((long(t) * long(H) + long(h)) * long(Khh) + long(j_idx)) * long(Dv);
        \\    for (int i = 0; i < n_iters; ++i) {{
        \\      const int d = contig_vec ? (int(lane) * n_iters + i) : (int(lane) + i * 32);
        \\      if (d < Dv) v_act[obase + d] = act[i];
        \\    }}
        \\  }}
        \\}}
        \\{s}
    , .{ tile_hdr, tile_bounds, win_decl, win_init, win_zero, loop_hdr, tap_dot, tail_write });
}

pub const GDP_CONV_SILU_L2_SOURCE: [:0]const u8 = gdpConvSiluL2Source(false);
pub const GDP_CONV_SILU_L2_TREE_SOURCE: [:0]const u8 = gdpConvSiluL2Source(true);

fn getGdpConvSiluL2Kernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "prev_conv", "qkv_src", "conv_w" };
    const out_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "new_conv" };
    const k = try compileKernelEx("nemochonk_gdp_conv_silu_l2", &in_names, &out_names, GDP_CONV_SILU_L2_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

/// Fused depthwise causal Conv1d (FP32) + SiLU + L2-norm(Q * 1/sqrt(Dk), K) + conv cache tail update.
/// Reads `qkv_src` `[1, T, src_dim]` directly at columns `0..conv_dim` (zero `qkv` copy, zero `conv_in` concat,
/// zero `[1, T, conv_dim]` FP32 intermediates). Works for all `T >= 1`.
pub fn gdpConvSiluL2(
    sc: *Scope,
    prev_conv: Array,
    qkv_src: Array,
    conv_w_f32: Array,
    h: c_int,
    dk: c_int,
    dv: c_int,
    khh: c_int,
) !GdpConvResult {
    const psh = mlx.getShape(prev_conv); // [1, W-1, conv_dim]
    const ssh = mlx.getShape(qkv_src); // [1, T, src_dim]
    const wsh = mlx.getShape(conv_w_f32); // [conv_dim, W, 1]
    const t_len = ssh[1];
    const k_w = wsh[1];
    const q_dim = h * dk;
    const k_dim = h * khh * dk;
    const v_dim = h * khh * dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const conv_dt = mlx.mlx_array_dtype(prev_conv);

    if (useMetal(sc.s) and t_len > 0 and k_w >= 2 and k_w <= 8 and psh[1] == k_w - 1 and
        psh[2] == conv_dim and ssh[2] >= conv_dim and dk >= 1 and dk <= 256 and dv >= 1 and dv <= 256 and
        mlx.mlx_array_dtype(conv_w_f32) == .float32)
    {
        const bt: c_int = if (t_len >= 8) 8 else t_len;
        const n_t_tiles: c_int = @divTrunc(t_len + bt - 1, bt);
        const total_slices: c_int = h * (1 + 2 * khh);
        const tg_z: c_int = if (total_slices >= 4) 4 else 1;
        const gz: c_int = @divTrunc(total_slices + tg_z - 1, tg_z) * tg_z;

        const kern = try getGdpConvSiluL2Kernel();
        const cfg_key: GdpConvCfgKey = .{ .t_len = t_len, .k_w = k_w, .h = h, .dk = dk, .dv = dv, .khh = khh, .conv_dt = conv_dt };
        const cfg = if (gdp_conv_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            const q_shape = [_]c_int{ 1, t_len, h, dk };
            const k_shape = [_]c_int{ 1, t_len, h, khh, dk };
            const v_shape = [_]c_int{ 1, t_len, h, khh, dv };
            const nc_shape = [_]c_int{ 1, k_w - 1, conv_dim };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &k_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &v_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &nc_shape, 3, conv_dt));

            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, n_t_tiles, gz));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, tg_z));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ConvT", conv_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "W", k_w));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BT", bt));
            gdp_conv_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const ins = [_]Array{ prev_conv, qkv_src, conv_w_f32 };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));

        var q_raw = mlx.mlx_array_new();
        const q_hat = try sc.res(mlx.mlx_vector_array_get(&q_raw, ov, 0), &q_raw);
        var k_raw = mlx.mlx_array_new();
        const k_hat = try sc.res(mlx.mlx_vector_array_get(&k_raw, ov, 1), &k_raw);
        var v_raw = mlx.mlx_array_new();
        const v_act = try sc.res(mlx.mlx_vector_array_get(&v_raw, ov, 2), &v_raw);
        var nc_raw = mlx.mlx_array_new();
        const new_conv = try sc.res(mlx.mlx_vector_array_get(&nc_raw, ov, 3), &nc_raw);
        return .{ .q_hat = q_hat, .k_hat = k_hat, .v_act = v_act, .new_conv = new_conv };
    }

    // Exact MLX fallback.
    const qkv = if (ssh[2] == conv_dim) qkv_src else try sc.slice(qkv_src, 2, 0, conv_dim);
    const qkv_c = if (mlx.mlx_array_dtype(qkv) == conv_dt) qkv else try sc.astype(qkv, conv_dt);
    const conv_in = try sc.concat(&.{ prev_conv, qkv_c }, 1);
    const new_conv = try sc.slice(conv_in, 1, t_len, t_len + k_w - 1);
    const conv_in_f32 = if (conv_dt == .float32) conv_in else try sc.astype(conv_in, .float32);
    var conv_raw = mlx.mlx_array_new();
    const conv_y = try sc.res(mlx.mlx_conv1d(&conv_raw, conv_in_f32, conv_w_f32, 1, 0, 1, conv_dim, sc.s), &conv_raw);
    const conv_act = try sc.silu(conv_y);
    const q_c = try sc.reshape(try sc.slice(conv_act, 2, 0, q_dim), &.{ 1, t_len, h, dk });
    const k_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim, q_dim + k_dim), &.{ 1, t_len, h, khh, dk });
    const v_act = try sc.reshape(try sc.slice(conv_act, 2, q_dim + k_dim, conv_dim), &.{ 1, t_len, h, khh, dv });
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    const q_hat = try sc.mulS(try l2NormOps(sc, q_c, 1e-6), q_scale);
    const k_hat = try l2NormOps(sc, k_c, 1e-6);
    return .{ .q_hat = q_hat, .k_hat = k_hat, .v_act = v_act, .new_conv = new_conv };
}

pub const GdpPrenormMode = enum { decode, seq, tree };

pub fn gdpHouseholderPrenormSource(comptime mode: GdpPrenormMode) [:0]const u8 {
    const plane_decl = if (mode == .decode) "" else
        \\const size_t plane = size_t(H) * size_t(Dv) * size_t(Dk);
        \\
    ;
    const parent_reload = if (mode == .tree)
        \\  const int p = tree_table[t];
        \\  if (p < 0) {
        \\    for (int i = 0; i < N; ++i) state[i] = state_in[st_off + uint(i) * 32 + dk_idx];
        \\  } else if (p < t && p != t - 1) {
        \\    const size_t p_off = size_t(p) * plane + st_off;
        \\    for (int i = 0; i < N; ++i) state[i] = state_seq[p_off + uint(i) * 32 + dk_idx];
        \\  }
        \\
    else
        "";
    const seq_write = if (mode != .decode)
        \\  const size_t seq_off = size_t(t) * plane + st_off;
        \\  for (int i = 0; i < N; ++i) {
        \\    state_seq[seq_off + uint(i) * 32 + dk_idx] = state[i];
        \\  }
        \\
    else
        "";
    return std.fmt.comptimePrint(
        \\const uint dk_idx = thread_position_in_threadgroup.x;
        \\const uint dv_idx = thread_position_in_grid.y;
        \\const uint h_idx  = thread_position_in_grid.z;
        \\constexpr int N = Dk / 32;
        \\const int T_len = q_hat_shape[1];
        \\{s}const size_t st_off = (size_t(h_idx) * size_t(Dv) + size_t(dv_idx)) * size_t(Dk);
        \\float state[N];
        \\for (int i = 0; i < N; ++i) {{
        \\  state[i] = state_in[st_off + uint(i) * 32 + dk_idx];
        \\}}
        \\for (int t = 0; t < T_len; ++t) {{
        \\{s}  const size_t th = size_t(t) * size_t(H) + size_t(h_idx);
        \\  const float gd = g_decay[long(t) * g_decay_strides[1] + long(h_idx) * g_decay_strides[2]];
        \\  for (int i = 0; i < N; ++i) state[i] *= gd;
        \\  const size_t khh_base = th * size_t(Khh);
        \\  for (int j = 0; j < Khh; ++j) {{
        \\    const size_t k_off = (khh_base + size_t(j)) * size_t(Dk);
        \\    float kv[N];
        \\    float kv_mem = 0.0f;
        \\    for (int i = 0; i < N; ++i) {{
        \\      const float x = k_hat[k_off + uint(i) * 32 + dk_idx];
        \\      kv[i] = x;
        \\      kv_mem = fma(state[i], x, kv_mem);
        \\    }}
        \\    const float v_val = v_act[(khh_base + size_t(j)) * size_t(Dv) + size_t(dv_idx)];
        \\    const float b_val = beta[long(t) * beta_strides[1] + long(h_idx) * beta_strides[2] + long(j) * beta_strides[3]];
        \\    const float delta = (v_val - simd_sum(kv_mem)) * b_val;
        \\    for (int i = 0; i < N; ++i) {{
        \\      state[i] = fma(kv[i], delta, state[i]);
        \\    }}
        \\  }}
        \\  const size_t q_off = th * size_t(Dk);
        \\  float out = 0.0f;
        \\  for (int i = 0; i < N; ++i) {{
        \\    out = fma(state[i], q_hat[q_off + uint(i) * 32 + dk_idx], out);
        \\  }}
        \\  out = simd_sum(out);
        \\  if (thread_index_in_simdgroup == 0) {{
        \\    y[th * size_t(Dv) + size_t(dv_idx)] = out;
        \\  }}
        \\{s}}}
        \\for (int i = 0; i < N; ++i) {{
        \\  state_out[st_off + uint(i) * 32 + dk_idx] = state[i];
        \\}}
    , .{ plane_decl, parent_reload, seq_write });
}

pub const GDP_HH_PRENORM_DECODE_SOURCE: [:0]const u8 = gdpHouseholderPrenormSource(.decode);
pub const GDP_HH_PRENORM_SEQ_SOURCE: [:0]const u8 = gdpHouseholderPrenormSource(.seq);
pub const GDP_HH_PRENORM_TREE_SOURCE: [:0]const u8 = gdpHouseholderPrenormSource(.tree);

pub const GDP_HH_PREFILL_BLOCKED_SOURCE: [:0]const u8 =
    \\const int tid = int(thread_position_in_threadgroup.x);
    \\const int blk = int(threadgroup_position_in_grid.y);
    \\const int hv  = int(threadgroup_position_in_grid.z);
    \\const int T_len = q_hat_shape[1];
    \\const int dv0 = blk * DB;
    \\constexpr int NT = DB * 8;
    \\constexpr int F4 = Dk / 32;
    \\constexpr int K_STRIDE = Dk + 4;
    \\constexpr int V_STRIDE = DB + 4;
    \\const int dvr = tid / 8;
    \\const int seg = tid % 8;
    \\const int d0 = seg * (F4 * 4);
    \\const int lane_base = (tid % 32) / 8 * 8;
    \\
    \\threadgroup float k_s[TB][Khh][K_STRIDE];
    \\threadgroup float q_s[TB][K_STRIDE];
    \\threadgroup float v_s[TB][Khh][V_STRIDE];
    \\threadgroup float g_s[TB];
    \\threadgroup float b_s[TB][Khh];
    \\
    \\float4 st[F4];
    \\{
    \\  const size_t s_off = (size_t(hv) * size_t(Dv) + size_t(dv0 + dvr)) * size_t(Dk) + size_t(d0);
    \\  for (int i = 0; i < F4; ++i) {
    \\    st[i] = float4(state_in[s_off + i * 4 + 0], state_in[s_off + i * 4 + 1],
    \\                   state_in[s_off + i * 4 + 2], state_in[s_off + i * 4 + 3]);
    \\  }
    \\}
    \\
    \\for (int t0 = 0; t0 < T_len; t0 += TB) {
    \\  const int tt = metal::min(TB, T_len - t0);
    \\  for (int p = tid; p < tt * Khh * (Dk / 4); p += NT) {
    \\    const int c4 = p % (Dk / 4);
    \\    const int tmp = p / (Dk / 4);
    \\    const int j = tmp % Khh;
    \\    const int r = tmp / Khh;
    \\    const size_t ko = ((size_t(t0 + r) * size_t(H) + size_t(hv)) * size_t(Khh) + size_t(j)) * size_t(Dk) + size_t(c4 * 4);
    \\    k_s[r][j][c4 * 4 + 0] = k_hat[ko + 0];
    \\    k_s[r][j][c4 * 4 + 1] = k_hat[ko + 1];
    \\    k_s[r][j][c4 * 4 + 2] = k_hat[ko + 2];
    \\    k_s[r][j][c4 * 4 + 3] = k_hat[ko + 3];
    \\  }
    \\  for (int p = tid; p < tt * (Dk / 4); p += NT) {
    \\    const int c4 = p % (Dk / 4);
    \\    const int r = p / (Dk / 4);
    \\    const size_t qo = (size_t(t0 + r) * size_t(H) + size_t(hv)) * size_t(Dk) + size_t(c4 * 4);
    \\    q_s[r][c4 * 4 + 0] = q_hat[qo + 0];
    \\    q_s[r][c4 * 4 + 1] = q_hat[qo + 1];
    \\    q_s[r][c4 * 4 + 2] = q_hat[qo + 2];
    \\    q_s[r][c4 * 4 + 3] = q_hat[qo + 3];
    \\  }
    \\  for (int p = tid; p < tt * Khh * DB; p += NT) {
    \\    const int d = p % DB;
    \\    const int tmp = p / DB;
    \\    const int j = tmp % Khh;
    \\    const int r = tmp / Khh;
    \\    const size_t vo = ((size_t(t0 + r) * size_t(H) + size_t(hv)) * size_t(Khh) + size_t(j)) * size_t(Dv) + size_t(dv0 + d);
    \\    v_s[r][j][d] = v_act[vo];
    \\  }
    \\  if (tid < tt) {
    \\    g_s[tid] = g_decay[long(t0 + tid) * g_decay_strides[1] + long(hv) * g_decay_strides[2]];
    \\    for (int j = 0; j < Khh; ++j) {
    \\      b_s[tid][j] = beta[long(t0 + tid) * beta_strides[1] + long(hv) * beta_strides[2] + long(j) * beta_strides[3]];
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  for (int r = 0; r < tt; ++r) {
    \\    const float gt = g_s[r];
    \\    for (int j = 0; j < Khh; ++j) {
    \\      const threadgroup float4* k4 = reinterpret_cast<const threadgroup float4*>(&k_s[r][j][d0]);
    \\      float4 kf[F4];
    \\      float4 p4 = float4(0.0f);
    \\      for (int i = 0; i < F4; ++i) {
    \\        if (j == 0) st[i] *= gt;
    \\        kf[i] = k4[i];
    \\        p4 = fma(st[i], kf[i], p4);
    \\      }
    \\      float part = (p4.x + p4.y) + (p4.z + p4.w);
    \\      part += simd_shuffle_down(part, 4);
    \\      part += simd_shuffle_down(part, 2);
    \\      part += simd_shuffle_down(part, 1);
    \\      const float kv_mem = simd_shuffle(part, lane_base);
    \\      const float delta = (v_s[r][j][dvr] - kv_mem) * b_s[r][j];
    \\      for (int i = 0; i < F4; ++i) st[i] = fma(kf[i], delta, st[i]);
    \\    }
    \\    const threadgroup float4* q4 = reinterpret_cast<const threadgroup float4*>(&q_s[r][d0]);
    \\    float4 o4 = float4(0.0f);
    \\    for (int i = 0; i < F4; ++i) o4 = fma(st[i], q4[i], o4);
    \\    float out = (o4.x + o4.y) + (o4.z + o4.w);
    \\    out += simd_shuffle_down(out, 4);
    \\    out += simd_shuffle_down(out, 2);
    \\    out += simd_shuffle_down(out, 1);
    \\    if (seg == 0) {
    \\      y[(size_t(t0 + r) * size_t(H) + size_t(hv)) * size_t(Dv) + size_t(dv0 + dvr)] = out;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
    \\{
    \\  const size_t s_off = (size_t(hv) * size_t(Dv) + size_t(dv0 + dvr)) * size_t(Dk) + size_t(d0);
    \\  for (int i = 0; i < F4; ++i) {
    \\    state_out[s_off + i * 4 + 0] = st[i].x;
    \\    state_out[s_off + i * 4 + 1] = st[i].y;
    \\    state_out[s_off + i * 4 + 2] = st[i].z;
    \\    state_out[s_off + i * 4 + 3] = st[i].w;
    \\  }
    \\}
;

fn getGdpPrenormDecodeKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "g_decay", "beta", "state_in" };
    const out_names = [_][*:0]const u8{ "y", "state_out" };
    const k = try compileKernelEx("nemochonk_gdp_hh_prenorm_dec", &in_names, &out_names, GDP_HH_PRENORM_DECODE_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

fn getGdpPrenormSeqKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "g_decay", "beta", "state_in" };
    const out_names = [_][*:0]const u8{ "y", "state_seq", "state_out" };
    const k = try compileKernelEx("nemochonk_gdp_hh_prenorm_seq", &in_names, &out_names, GDP_HH_PRENORM_SEQ_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

fn getGdpPrefillBlockedKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "g_decay", "beta", "state_in" };
    const out_names = [_][*:0]const u8{ "y", "state_out" };
    const k = try compileKernelEx("nemochonk_gdp_hh_prefill_blk", &in_names, &out_names, GDP_HH_PREFILL_BLOCKED_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

fn gdpHouseholderPrenormOps(
    sc: *Scope,
    q_hat: Array,
    k_hat: Array,
    v_act: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
    capture_seq: bool,
) !GdpResult {
    const qsh = mlx.getShape(q_hat);
    const ksh = mlx.getShape(k_hat);
    const vsh = mlx.getShape(v_act);
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];

    var state = state_in;
    const ys = try sc.a.alloc(Array, @intCast(t_len));
    defer sc.a.free(ys);
    const seqs = try sc.a.alloc(Array, if (capture_seq) @intCast(t_len) else 0);
    defer sc.a.free(seqs);

    var t: c_int = 0;
    while (t < t_len) : (t += 1) {
        const gt = try sc.reshape(try sc.slice(g_decay, 1, t, t + 1), &.{ 1, h, 1, 1 });
        state = try sc.mul(state, gt);

        var j: c_int = 0;
        while (j < khh) : (j += 1) {
            const kt_5 = try sc.slice(try sc.slice(k_hat, 1, t, t + 1), 3, j, j + 1);
            const k_col = try sc.reshape(kt_5, &.{ 1, h, dk, 1 });
            const k_row = try sc.reshape(kt_5, &.{ 1, h, 1, dk });
            const vt_5 = try sc.slice(try sc.slice(v_act, 1, t, t + 1), 3, j, j + 1);
            const v_col = try sc.reshape(vt_5, &.{ 1, h, dv, 1 });
            const bt_4 = try sc.slice(try sc.slice(beta, 1, t, t + 1), 3, j, j + 1);
            const b_b = try sc.reshape(bt_4, &.{ 1, h, 1, 1 });

            const kv_mem = try sc.matmul(state, k_col);
            const delta = try sc.mul(try sc.sub(v_col, kv_mem), b_b);
            state = try sc.add(state, try sc.matmul(delta, k_row));
        }

        const qt = try sc.reshape(try sc.slice(q_hat, 1, t, t + 1), &.{ 1, h, dk, 1 });
        ys[@intCast(t)] = try sc.reshape(try sc.matmul(state, qt), &.{ 1, 1, h, dv });
        if (capture_seq) seqs[@intCast(t)] = state;
    }
    const y_all = if (t_len == 1) ys[0] else try sc.concat(ys, 1);
    const seq_all: Array = if (capture_seq) blk: {
        const vec = mlx.mlx_vector_array_new_data(seqs.ptr, seqs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var st_seq = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_stack_axis(&st_seq, vec, 0, sc.s), &st_seq);
    } else .{};
    return .{ .y = y_all, .state = state, .state_seq = seq_all };
}

pub fn gdpBlockRows(t_len: c_int, h: c_int, dv: c_int, dev: device.Device) c_int {
    // Double the independent value blocks for Nano’s interleaved prefill chunk.
    if (t_len == 2048 and h == 24 and dv == 64 and dev.gen == 17 and dev.dies == 2) return 16;
    return if (t_len >= 1024 and @rem(dv, 32) == 0) 32 else if (@rem(dv, 16) == 0) 16 else if (@rem(dv, 8) == 0) 8 else 4;
}

/// Fast GDP Householder recurrence on pre-normalized contiguous inputs from `gdpConvSiluL2` (`!capture_verify`).
/// Dispatches a low-latency pre-normalized kernel for `T < 16` and a blocked-SRAM cooperative kernel
/// (sharing `k_hat`/`q_hat` across `DB` dv-rows per threadgroup) for `T >= 16`.
pub fn gdpHouseholderPrefill(
    sc: *Scope,
    q_hat: Array,
    k_hat: Array,
    v_act: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
) !GdpResult {
    const qsh = mlx.getShape(q_hat); // [1, T, H, Dk]
    const ksh = mlx.getShape(k_hat); // [1, T, H, Khh, Dk]
    const vsh = mlx.getShape(v_act); // [1, T, H, Khh, Dv]
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];

    if (useMetal(sc.s) and dk >= 32 and @rem(dk, 32) == 0 and dk <= 128 and dv >= 1 and khh >= 1 and khh <= 4 and
        mlx.mlx_array_dtype(q_hat) == .float32 and mlx.mlx_array_dtype(k_hat) == .float32 and
        mlx.mlx_array_dtype(v_act) == .float32 and mlx.mlx_array_dtype(g_decay) == .float32 and
        mlx.mlx_array_dtype(beta) == .float32 and mlx.mlx_array_dtype(state_in) == .float32)
    {
        const y_shape = [_]c_int{ 1, t_len, h, dv };
        const st_shape = [_]c_int{ 1, h, dv, dk };
        const ins = [_]Array{ q_hat, k_hat, v_act, g_decay, beta, state_in };

        if (t_len >= 16 and (@rem(dv, 32) == 0 or @rem(dv, 16) == 0 or @rem(dv, 8) == 0 or @rem(dv, 4) == 0)) {
            const db = gdpBlockRows(t_len, h, dv, device.device());
            const tb: c_int = 8;
            const nt: c_int = db * 8;
            const n_blk: c_int = @divExact(dv, db);

            const kern = try getGdpPrefillBlockedKernel();
            const cfg_key: GdpBlkCfgKey = .{ .t_len = t_len, .h = h, .dk = dk, .dv = dv, .khh = khh, .db = db };
            const cfg = if (gdp_blk_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_shape, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_shape, 4, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nt, n_blk, h));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DB", db));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TB", tb));
                gdp_blk_cfgs.put(cfg_key, .{c});
                break :blk c;
            };

            const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
            var y_raw = mlx.mlx_array_new();
            const y = try sc.res(mlx.mlx_vector_array_get(&y_raw, ov, 0), &y_raw);
            var st_raw = mlx.mlx_array_new();
            const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 1), &st_raw);
            return .{ .y = y, .state = st };
        }

        const kern = try getGdpPrenormDecodeKernel();
        const cfg_key: GdpDecCfgKey = .{ .t_len = t_len, .h = h, .dk = dk, .dv = dv, .khh = khh };
        const cfg = if (gdp_dec_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            const tg_y: c_int = if (@rem(dv, 4) == 0) 4 else if (@rem(dv, 2) == 0) 2 else 1;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, dv, h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
            gdp_dec_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var y_raw = mlx.mlx_array_new();
        const y = try sc.res(mlx.mlx_vector_array_get(&y_raw, ov, 0), &y_raw);
        var st_raw = mlx.mlx_array_new();
        const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 1), &st_raw);
        return .{ .y = y, .state = st };
    }
    return gdpHouseholderPrenormOps(sc, q_hat, k_hat, v_act, g_decay, beta, state_in, false);
}

/// Fast GDP Householder verify recurrence on pre-normalized contiguous inputs from `gdpConvSiluL2`:
/// emits `y`, per-token rollback `state_seq` (`[T, 1, H, Dv, Dk]`), and final `state` in one cached Metal dispatch.
pub fn gdpHouseholderPrenormSeq(
    sc: *Scope,
    q_hat: Array,
    k_hat: Array,
    v_act: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
) !GdpResult {
    const qsh = mlx.getShape(q_hat);
    const ksh = mlx.getShape(k_hat);
    const vsh = mlx.getShape(v_act);
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];

    if (useMetal(sc.s) and dk >= 32 and @rem(dk, 32) == 0 and dk <= 128 and dv >= 1 and khh >= 1 and khh <= 4 and
        mlx.mlx_array_dtype(q_hat) == .float32 and mlx.mlx_array_dtype(k_hat) == .float32 and
        mlx.mlx_array_dtype(v_act) == .float32 and mlx.mlx_array_dtype(g_decay) == .float32 and
        mlx.mlx_array_dtype(beta) == .float32 and mlx.mlx_array_dtype(state_in) == .float32)
    {
        const y_shape = [_]c_int{ 1, t_len, h, dv };
        const seq_shape = [_]c_int{ t_len, 1, h, dv, dk };
        const st_shape = [_]c_int{ 1, h, dv, dk };
        const ins = [_]Array{ q_hat, k_hat, v_act, g_decay, beta, state_in };

        const kern = try getGdpPrenormSeqKernel();
        const cfg_key: GdpDecCfgKey = .{ .t_len = t_len, .h = h, .dk = dk, .dv = dv, .khh = khh };
        const cfg = if (gdp_dec_seq_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            const tg_y: c_int = if (@rem(dv, 4) == 0) 4 else if (@rem(dv, 2) == 0) 2 else 1;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &seq_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, dv, h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
            gdp_dec_seq_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var y_raw = mlx.mlx_array_new();
        const y = try sc.res(mlx.mlx_vector_array_get(&y_raw, ov, 0), &y_raw);
        var sq_raw = mlx.mlx_array_new();
        const sq = try sc.res(mlx.mlx_vector_array_get(&sq_raw, ov, 1), &sq_raw);
        var st_raw = mlx.mlx_array_new();
        const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 2), &st_raw);
        return .{ .y = y, .state = st, .state_seq = sq };
    }
    return gdpHouseholderPrenormOps(sc, q_hat, k_hat, v_act, g_decay, beta, state_in, true);
}

fn getGdpConvSiluL2TreeKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "prev_conv", "qkv_src", "conv_w", "tree_table" };
    const out_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "new_conv" };
    const k = try compileKernelEx("nemochonk_gdp_conv_silu_l2_tree", &in_names, &out_names, GDP_CONV_SILU_L2_TREE_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

/// Tree-structured depthwise causal Conv1d + SiLU + L2-norm reading each row's ancestor taps from `tree_table` (`[6*T]` i32).
pub fn gdpConvSiluL2Tree(
    sc: *Scope,
    prev_conv: Array,
    qkv_src: Array,
    conv_w_f32: Array,
    tree_table: Array,
    h: c_int,
    dk: c_int,
    dv: c_int,
    khh: c_int,
) !GdpConvResult {
    const psh = mlx.getShape(prev_conv);
    const ssh = mlx.getShape(qkv_src);
    const wsh = mlx.getShape(conv_w_f32);
    const t_len = ssh[1];
    const k_w = wsh[1];
    const q_dim = h * dk;
    const k_dim = h * khh * dk;
    const v_dim = h * khh * dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const conv_dt = mlx.mlx_array_dtype(prev_conv);
    if (t_len <= 0 or k_w < 2) return error.InvalidTreeLength;
    const need_tbl = std.math.mul(usize, @intCast(t_len), 1 + @as(usize, @intCast(k_w))) catch return error.InvalidTreeTable;
    if (mlx.mlx_array_dtype(tree_table) != .int32 or mlx.mlx_array_size(tree_table) < need_tbl)
        return error.InvalidTreeTable;

    if (useMetal(sc.s) and t_len > 0 and k_w == 4 and psh[1] == 3 and
        psh[2] == conv_dim and ssh[2] >= conv_dim and dk >= 1 and dk <= 256 and dv >= 1 and dv <= 256 and
        mlx.mlx_array_dtype(conv_w_f32) == .float32 and mlx.mlx_array_dtype(tree_table) == .int32 and
        mlx.mlx_array_size(tree_table) == @as(usize, @intCast(6 * t_len)))
    {
        const total_slices: c_int = h * (1 + 2 * khh);
        const tg_z: c_int = if (total_slices >= 4) 4 else 1;
        const gz: c_int = @divTrunc(total_slices + tg_z - 1, tg_z) * tg_z;
        const kern = try getGdpConvSiluL2TreeKernel();
        const cfg_key: GdpConvCfgKey = .{ .t_len = t_len, .k_w = k_w, .h = h, .dk = dk, .dv = dv, .khh = khh, .conv_dt = conv_dt };
        const cfg = if (gdp_conv_tree_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const q_shape = [_]c_int{ 1, t_len, h, dk };
            const k_shape = [_]c_int{ 1, t_len, h, khh, dk };
            const v_shape = [_]c_int{ 1, t_len, h, khh, dv };
            const nc_shape = [_]c_int{ 1, k_w - 1, conv_dim };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &k_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &v_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &nc_shape, 3, conv_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, 1, gz));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, tg_z));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ConvT", conv_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "W", k_w));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
            gdp_conv_tree_cfgs.put(cfg_key, .{c});
            break :blk c;
        };
        const ins = [_]Array{ prev_conv, qkv_src, conv_w_f32, tree_table };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var q_raw = mlx.mlx_array_new();
        const q_hat = try sc.res(mlx.mlx_vector_array_get(&q_raw, ov, 0), &q_raw);
        var k_raw = mlx.mlx_array_new();
        const k_hat = try sc.res(mlx.mlx_vector_array_get(&k_raw, ov, 1), &k_raw);
        var v_raw = mlx.mlx_array_new();
        const v_act = try sc.res(mlx.mlx_vector_array_get(&v_raw, ov, 2), &v_raw);
        var nc_raw = mlx.mlx_array_new();
        const new_conv = try sc.res(mlx.mlx_vector_array_get(&nc_raw, ov, 3), &nc_raw);
        return .{ .q_hat = q_hat, .k_hat = k_hat, .v_act = v_act, .new_conv = new_conv };
    }

    // Exact MLX fallback (CPU / non-Metal): gather each node's W ancestor rows from concat(prev_conv, qkv).
    try mlx.check(mlx.mlx_array_eval(tree_table));
    const tbl = mlx.mlx_array_data_int32(tree_table) orelse return error.NullArrayData;
    const qkv = if (ssh[2] == conv_dim) qkv_src else try sc.slice(qkv_src, 2, 0, conv_dim);
    const qkv_c = if (mlx.mlx_array_dtype(qkv) == conv_dt) qkv else try sc.astype(qkv, conv_dt);
    const conv_in = try sc.concat(&.{ prev_conv, qkv_c }, 1);
    const conv_in_f32 = if (conv_dt == .float32) conv_in else try sc.astype(conv_in, .float32);
    const parts = try sc.a.alloc(Array, @intCast(t_len));
    defer sc.a.free(parts);
    var t: usize = 0;
    while (t < @as(usize, @intCast(t_len))) : (t += 1) {
        const tap_slice = tbl[@as(usize, @intCast(t_len)) + t * @as(usize, @intCast(k_w)) ..][0..@intCast(k_w)];
        const tap_idx = try sc.keep(mlx.mlx_array_new_data(tap_slice.ptr, &.{k_w}, 1, .int32));
        var win_raw = mlx.mlx_array_new();
        const win = try sc.res(mlx.mlx_take_axis(&win_raw, conv_in_f32, tap_idx, 1, sc.s), &win_raw);
        var c_raw = mlx.mlx_array_new();
        parts[t] = try sc.res(mlx.mlx_conv1d(&c_raw, win, conv_w_f32, 1, 0, 1, conv_dim, sc.s), &c_raw);
    }
    const last_taps = tbl[@as(usize, @intCast(t_len)) + (@as(usize, @intCast(t_len)) - 1) * @as(usize, @intCast(k_w)) + 1 ..][0..@intCast(k_w - 1)];
    const nc_idx = try sc.keep(mlx.mlx_array_new_data(last_taps.ptr, &.{k_w - 1}, 1, .int32));
    var nc_raw = mlx.mlx_array_new();
    const new_conv = try sc.res(mlx.mlx_take_axis(&nc_raw, conv_in, nc_idx, 1, sc.s), &nc_raw);
    const conv_y = if (t_len == 1) parts[0] else try sc.concat(parts, 1);
    const conv_act = try sc.silu(conv_y);
    const q_c = try sc.reshape(try sc.slice(conv_act, 2, 0, q_dim), &.{ 1, t_len, h, dk });
    const k_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim, q_dim + k_dim), &.{ 1, t_len, h, khh, dk });
    const v_act = try sc.reshape(try sc.slice(conv_act, 2, q_dim + k_dim, conv_dim), &.{ 1, t_len, h, khh, dv });
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    const q_hat = try sc.mulS(try l2NormOps(sc, q_c, 1e-6), q_scale);
    const k_hat = try l2NormOps(sc, k_c, 1e-6);
    return .{ .q_hat = q_hat, .k_hat = k_hat, .v_act = v_act, .new_conv = new_conv };
}

fn getGdpPrenormTreeKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q_hat", "k_hat", "v_act", "g_decay", "beta", "state_in", "tree_table" };
    const out_names = [_][*:0]const u8{ "y", "state_seq", "state_out" };
    const k = try compileKernelEx("nemochonk_gdp_hh_prenorm_tree", &in_names, &out_names, GDP_HH_PRENORM_TREE_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

/// Tree-structured GDP Householder recurrence reading each node's parent state (`tree_table[t] < 0` -> `state_in`,
/// else `state_seq[parent]`). Single-thread coherent per `(dk_idx, dv_idx, h_idx)`. Always emits `state_seq`.
pub fn gdpHouseholderPrenormTree(
    sc: *Scope,
    q_hat: Array,
    k_hat: Array,
    v_act: Array,
    g_decay: Array,
    beta: Array,
    state_in: Array,
    tree_table: Array,
) !GdpResult {
    const qsh = mlx.getShape(q_hat);
    const ksh = mlx.getShape(k_hat);
    const vsh = mlx.getShape(v_act);
    const t_len = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const khh = ksh[3];
    const dv = vsh[4];
    if (t_len <= 0) return error.InvalidTreeLength;
    if (mlx.mlx_array_dtype(tree_table) != .int32 or mlx.mlx_array_size(tree_table) < @as(usize, @intCast(t_len)))
        return error.InvalidTreeTable;

    if (useMetal(sc.s) and dk >= 32 and @rem(dk, 32) == 0 and dk <= 128 and dv >= 1 and khh >= 1 and khh <= 4 and
        mlx.mlx_array_dtype(q_hat) == .float32 and mlx.mlx_array_dtype(k_hat) == .float32 and
        mlx.mlx_array_dtype(v_act) == .float32 and mlx.mlx_array_dtype(g_decay) == .float32 and
        mlx.mlx_array_dtype(beta) == .float32 and mlx.mlx_array_dtype(state_in) == .float32 and
        mlx.mlx_array_dtype(tree_table) == .int32 and mlx.mlx_array_size(tree_table) >= @as(usize, @intCast(t_len)))
    {
        const y_shape = [_]c_int{ 1, t_len, h, dv };
        const seq_shape = [_]c_int{ t_len, 1, h, dv, dk };
        const st_shape = [_]c_int{ 1, h, dv, dk };
        const ins = [_]Array{ q_hat, k_hat, v_act, g_decay, beta, state_in, tree_table };
        const kern = try getGdpPrenormTreeKernel();
        const cfg_key: GdpDecCfgKey = .{ .t_len = t_len, .h = h, .dk = dk, .dv = dv, .khh = khh };
        const cfg = if (gdp_dec_tree_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
            const tg_y: c_int = if (@rem(dv, 4) == 0) 4 else if (@rem(dv, 2) == 0) 2 else 1;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &y_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &seq_shape, 5, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &st_shape, 4, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, dv, h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, tg_y, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Khh", khh));
            gdp_dec_tree_cfgs.put(cfg_key, .{c});
            break :blk c;
        };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var y_raw = mlx.mlx_array_new();
        const y = try sc.res(mlx.mlx_vector_array_get(&y_raw, ov, 0), &y_raw);
        var sq_raw = mlx.mlx_array_new();
        const sq = try sc.res(mlx.mlx_vector_array_get(&sq_raw, ov, 1), &sq_raw);
        var st_raw = mlx.mlx_array_new();
        const st = try sc.res(mlx.mlx_vector_array_get(&st_raw, ov, 2), &st_raw);
        return .{ .y = y, .state = st, .state_seq = sq };
    }

    // Exact MLX fallback (CPU / non-Metal).
    try mlx.check(mlx.mlx_array_eval(tree_table));
    const tbl = mlx.mlx_array_data_int32(tree_table) orelse return error.NullArrayData;
    const ys = try sc.a.alloc(Array, @intCast(t_len));
    defer sc.a.free(ys);
    const seqs = try sc.a.alloc(Array, @intCast(t_len));
    defer sc.a.free(seqs);
    var t: c_int = 0;
    while (t < t_len) : (t += 1) {
        const p = tbl[@intCast(t)];
        if (p >= t) return error.InvalidTreeTable;
        var state = if (p < 0) state_in else seqs[@intCast(p)];
        const gt = try sc.reshape(try sc.slice(g_decay, 1, t, t + 1), &.{ 1, h, 1, 1 });
        state = try sc.mul(state, gt);
        var j: c_int = 0;
        while (j < khh) : (j += 1) {
            const kt_5 = try sc.slice(try sc.slice(k_hat, 1, t, t + 1), 3, j, j + 1);
            const k_col = try sc.reshape(kt_5, &.{ 1, h, dk, 1 });
            const k_row = try sc.reshape(kt_5, &.{ 1, h, 1, dk });
            const vt_5 = try sc.slice(try sc.slice(v_act, 1, t, t + 1), 3, j, j + 1);
            const v_col = try sc.reshape(vt_5, &.{ 1, h, dv, 1 });
            const bt_4 = try sc.slice(try sc.slice(beta, 1, t, t + 1), 3, j, j + 1);
            const b_b = try sc.reshape(bt_4, &.{ 1, h, 1, 1 });
            const kv_mem = try sc.matmul(state, k_col);
            const delta = try sc.mul(try sc.sub(v_col, kv_mem), b_b);
            state = try sc.add(state, try sc.matmul(delta, k_row));
        }
        const qt = try sc.reshape(try sc.slice(q_hat, 1, t, t + 1), &.{ 1, h, dk, 1 });
        ys[@intCast(t)] = try sc.reshape(try sc.matmul(state, qt), &.{ 1, 1, h, dv });
        seqs[@intCast(t)] = state;
    }
    const y_all = if (t_len == 1) ys[0] else try sc.concat(ys, 1);
    const vec = mlx.mlx_vector_array_new_data(seqs.ptr, seqs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var st_seq = mlx.mlx_array_new();
    const seq_all = try sc.res(mlx.mlx_stack_axis(&st_seq, vec, 0, sc.s), &st_seq);
    return .{ .y = y_all, .state = seqs[@intCast(t_len - 1)], .state_seq = seq_all };
}

// ── 1c. Fused MMA DSA Lightning Indexer & Zero-Materialization Sparse MQA Prefill ──

pub const DSA_INDEXER_SCORES_SOURCE: [:0]const u8 =
    \\constexpr int BT = 16;
    \\constexpr int BS = 32;
    \\constexpr int LDS = BS + 8;
    \\constexpr int NT = 128;
    \\const int T_len = q_idx_shape[0];
    \\const int T_all = (K_NDIM == 4) ? k_full_shape[2] : k_full_shape[0];
    \\const int t0 = int(threadgroup_position_in_grid.y) * BT;
    \\const int s0 = int(threadgroup_position_in_grid.z) * BS;
    \\const int tix = int(thread_position_in_threadgroup.x);
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const int max_t = metal::min(t0 + BT, T_len) - 1;
    \\if (t0 >= T_len || s0 >= T_all) return;
    \\
    \\// Early causal skip: entire BT x BS tile sits strictly above the causal diagonal.
    \\if (s0 > offset + max_t) {
    \\  const int tr_cnt = metal::min(BT, T_len - t0);
    \\  const int sr_cnt = metal::min(BS, T_all - s0);
    \\  for (int i = tix; i < tr_cnt * sr_cnt; i += NT) {
    \\    const int r = i / sr_cnt;
    \\    const int c = i % sr_cnt;
    \\    out[long(t0 + r) * long(T_all) + long(s0 + c)] = -INFINITY;
    \\  }
    \\  return;
    \\}
    \\
    \\threadgroup KT Ks[D_idx * LDS];
    \\const long k_row_s = (K_NDIM == 4) ? k_full_strides[2] : k_full_strides[0];
    \\const long k_col_s = (K_NDIM == 4) ? k_full_strides[3] : k_full_strides[1];
    \\const int rows_k = metal::min(BS, T_all - s0);
    \\for (int i = tix; i < BS * (D_idx / 4); i += NT) {
    \\  const int r = i / (D_idx / 4);
    \\  const int c4 = i % (D_idx / 4);
    \\  const int d = c4 * 4;
    \\  if (r < rows_k) {
    \\    const long kb = long(s0 + r) * k_row_s + long(k_col_offset + d) * k_col_s;
    \\    Ks[(d + 0) * LDS + r] = k_full[kb + 0 * k_col_s];
    \\    Ks[(d + 1) * LDS + r] = k_full[kb + 1 * k_col_s];
    \\    Ks[(d + 2) * LDS + r] = k_full[kb + 2 * k_col_s];
    \\    Ks[(d + 3) * LDS + r] = k_full[kb + 3 * k_col_s];
    \\  } else {
    \\    Ks[(d + 0) * LDS + r] = KT(0);
    \\    Ks[(d + 1) * LDS + r] = KT(0);
    \\    Ks[(d + 2) * LDS + r] = KT(0);
    \\    Ks[(d + 3) * LDS + r] = KT(0);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\const short2 sc = nc_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const int sg_t = int(warp) / 2;
    \\const int sg_s = int(warp) % 2;
    \\const int tr = t0 + sg_t * 8 + int(sm);
    \\const int sr0 = s0 + sg_s * 16 + int(sn);
    \\const bool row_ok = (tr < T_len);
    \\const long q_s0 = q_idx_strides[0];
    \\const long q_s1 = q_idx_strides[1];
    \\const long q_s2 = q_idx_strides[2];
    \\const long w_s0 = (W_NDIM == 3) ? w_idx_strides[1] : w_idx_strides[0];
    \\const long w_s1 = (W_NDIM == 3) ? w_idx_strides[2] : w_idx_strides[1];
    \\
    \\float2 acc0 = float2(0.0f);
    \\float2 acc1 = float2(0.0f);
    \\for (int h = 0; h < H_idx; ++h) {
    \\  float2 d0 = float2(0.0f);
    \\  float2 d1 = float2(0.0f);
    \\  const long q_base = row_ok ? (long(tr) * q_s0 + long(h) * q_s1) : 0;
    \\  for (int dd = 0; dd < D_idx / 8; ++dd) {
    \\    float2 qf = float2(0.0f);
    \\    if (row_ok) {
    \\      const long qo = q_base + long(dd * 8 + int(sn)) * q_s2;
    \\      qf = float2(float(q_idx[qo]), float(q_idx[qo + q_s2]));
    \\    }
    \\    const int kbase = (dd * 8 + int(sm)) * LDS + sg_s * 16 + int(sn);
    \\    const float2 kf0 = float2(float(Ks[kbase]), float(Ks[kbase + 1]));
    \\    const float2 kf1 = float2(float(Ks[kbase + 8]), float(Ks[kbase + 9]));
    \\    nc_mma(d0, qf, kf0);
    \\    nc_mma(d1, qf, kf1);
    \\  }
    \\  const float wh = row_ok ? (float(w_idx[long(tr) * w_s0 + long(h) * w_s1]) * weights_scale) : 0.0f;
    \\  acc0 = fma(metal::max(d0, float2(0.0f)), float2(wh), acc0);
    \\  acc1 = fma(metal::max(d1, float2(0.0f)), float2(wh), acc1);
    \\}
    \\
    \\if (row_ok) {
    \\  const int lim = offset + tr;
    \\  const long ob = long(tr) * long(T_all);
    \\  for (int jj = 0; jj < 2; ++jj) {
    \\    const int c0 = sr0 + jj;
    \\    if (c0 < T_all) out[ob + c0] = (c0 > lim) ? -INFINITY : acc0[jj];
    \\    const int c1 = sr0 + 8 + jj;
    \\    if (c1 < T_all) out[ob + c1] = (c1 > lim) ? -INFINITY : acc1[jj];
    \\  }
    \\}
;

fn getDsaIndexerScoresKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q_idx", "k_full", "w_idx", "k_col_offset", "weights_scale", "offset" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernelEx("nemochonk_dsa_indexer_scores", &in_names, &out_names, DSA_INDEXER_SCORES_SOURCE, MMA_HEADER, false);
    Cache.kernel = k;
    return k;
}

/// Fused Lightning Indexer score matrix `I[t, s] = sum_h (w[t,h] * scale) * ReLU(q[t,h] . k[s])`
/// with in-kernel causal masking (`s > offset + t -> -inf`) and zero `[T, H_idx, T_all]` intermediates.
/// - `q_idx`: `[T, H_idx, D_idx]` bf16/f32
/// - `k_full`: `[1, 1, T_all, D_k_total]` or `[T_all, D_k_total]` bf16/f32 (reads `k_col_offset .. +D_idx`, zero copy)
/// - `w_idx`: `[T, H_idx]` or `[1, T, H_idx]` bf16/f32
/// Returns `[T, T_all]` float32.
pub fn dsaIndexerScores(
    sc: *Scope,
    q_idx: Array,
    k_full: Array,
    k_col_offset: c_int,
    w_idx: Array,
    weights_scale: f32,
    offset: c_int,
) !Array {
    const qsh = mlx.getShape(q_idx); // [T, H_idx, D_idx]
    const k_ndim = mlx.mlx_array_ndim(k_full);
    const ksh = mlx.getShape(k_full);
    const w_ndim = mlx.mlx_array_ndim(w_idx);
    const t_len = qsh[0];
    const h_idx = qsh[1];
    const d_idx = qsh[2];
    const t_all = if (k_ndim == 4) ksh[2] else ksh[0];
    const k_cols = if (k_ndim == 4) ksh[3] else ksh[1];
    const k_dt = mlx.mlx_array_dtype(k_full);

    if (useMetal(sc.s) and t_len > 0 and t_all > 0 and h_idx >= 1 and h_idx <= 16 and
        d_idx >= 8 and @rem(d_idx, 8) == 0 and d_idx <= 128 and
        (k_ndim == 2 or k_ndim == 4) and (w_ndim == 2 or w_ndim == 3) and
        k_col_offset >= 0 and k_col_offset + d_idx <= k_cols and
        (k_dt == .bfloat16 or k_dt == .float32))
    {
        const n_ty: c_int = @divTrunc(t_len + 15, 16);
        const n_tz: c_int = @divTrunc(t_all + 31, 32);

        const kern = try getDsaIndexerScoresKernel();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        const out_shape = [_]c_int{ t_len, t_all };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, n_ty, n_tz));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", k_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H_idx", h_idx));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D_idx", d_idx));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_NDIM", @intCast(k_ndim)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W_NDIM", @intCast(w_ndim)));

        const col_arr = try sc.keep(mlx.mlx_array_new_int(k_col_offset));
        const ws_arr = try sc.keep(mlx.mlx_array_new_float(weights_scale));
        const off_arr = try sc.keep(mlx.mlx_array_new_int(offset));
        const ins = [_]Array{ q_idx, k_full, w_idx, col_arr, ws_arr, off_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    // Exact MLX fallback.
    const q_f32 = if (mlx.mlx_array_dtype(q_idx) == .float32) q_idx else try sc.astype(q_idx, .float32);
    const q_flat = try sc.reshape(q_f32, &.{ t_len * h_idx, d_idx });
    const k_2d_all = if (k_ndim == 4) try sc.reshape(k_full, &.{ t_all, k_cols }) else k_full;
    const k_slice = if (k_col_offset == 0 and k_cols == d_idx)
        k_2d_all
    else
        try sc.slice(k_2d_all, 1, k_col_offset, k_col_offset + d_idx);
    const k_f32 = if (mlx.mlx_array_dtype(k_slice) == .float32) k_slice else try sc.astype(k_slice, .float32);
    const k_t = try sc.transpose(k_f32, &.{ 1, 0 });
    const w_f32 = if (mlx.mlx_array_dtype(w_idx) == .float32) w_idx else try sc.astype(w_idx, .float32);
    const w_scaled = try sc.reshape(try sc.mulS(w_f32, weights_scale), &.{ t_len, h_idx, 1 });
    const dots = try sc.reshape(try sc.matmul(q_flat, k_t), &.{ t_len, h_idx, t_all });
    const weighted = try sc.mul(w_scaled, try sc.relu(dots));
    var sum_raw = mlx.mlx_array_new();
    const scores = try sc.res(mlx.mlx_sum_axis(&sum_raw, weighted, 1, false, sc.s), &sum_raw);

    var qp_raw = mlx.mlx_array_new();
    const q_pos = try sc.reshape(
        try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(offset), @floatFromInt(offset + t_len), 1.0, .int32, sc.s), &qp_raw),
        &.{ t_len, 1 },
    );
    var kp_raw = mlx.mlx_array_new();
    const k_pos = try sc.reshape(
        try sc.res(mlx.mlx_arange(&kp_raw, 0.0, @floatFromInt(t_all), 1.0, .int32, sc.s), &kp_raw),
        &.{ 1, t_all },
    );
    var mask_raw = mlx.mlx_array_new();
    const causal_ok = try sc.res(mlx.mlx_less_equal(&mask_raw, k_pos, q_pos, sc.s), &mask_raw);
    const neg_inf = try sc.scalar(-std.math.inf(f32));
    var masked_raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_where(&masked_raw, causal_ok, scores, neg_inf, sc.s), &masked_raw);
}

pub const DSA_SPARSE_MQA_PREFILL_SOURCE: [:0]const u8 =
    \\constexpr int BH = NSG * 8;
    \\constexpr int NT = NSG * 32;
    \\constexpr int LDK = BK + 2;
    \\constexpr int LDV = D + 2;
    \\constexpr int SMEM_ELEMS = (D * LDK > BK * LDV) ? (D * LDK) : (BK * LDV);
    \\const int Hq = q_shape[2];
    \\const int T_all = k_full_shape[2];
    \\const int K_top = sel_idx_shape[1];
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int hb = int(threadgroup_position_in_grid.z);
    \\const int tix = int(thread_position_in_threadgroup.x);
    \\const ushort lane = ushort(thread_index_in_simdgroup);
    \\const ushort warp = ushort(simdgroup_index_in_threadgroup);
    \\const short2 sc = nc_coord(lane);
    \\const short sn = sc.x;
    \\const short sm = sc.y;
    \\const int hq = hb * BH + int(warp) * 8 + int(sm);
    \\const bool hq_ok = (hq < Hq);
    \\const int max_pos = offset + t;
    \\const float scale_log2e = sm_scale * 1.44269504088896340736f;
    \\
    \\float2 Qfrag[D / 8];
    \\{
    \\  if (hq_ok) {
    \\    const long qb = long(t) * q_strides[1] + long(hq) * q_strides[2];
    \\    for (int dd = 0; dd < D / 8; ++dd) {
    \\      const long o = qb + long(dd * 8 + int(sn));
    \\      Qfrag[dd] = float2(float(q[o]), float(q[o + 1]));
    \\    }
    \\  } else {
    \\    for (int dd = 0; dd < D / 8; ++dd) Qfrag[dd] = float2(0.0f);
    \\  }
    \\}
    \\
    \\float2 Ofrag[D / 8];
    \\for (int dd = 0; dd < D / 8; ++dd) Ofrag[dd] = float2(0.0f);
    \\float max_score = -3.0e38f;
    \\float sum_score = 0.0f;
    \\
    \\threadgroup T KVs[SMEM_ELEMS];
    \\threadgroup T* Ks = KVs;
    \\threadgroup T* Vs = KVs;
    \\threadgroup int pos_s[BK];
    \\
    \\const long sel_s0 = sel_idx_strides[0];
    \\const long sel_s1 = sel_idx_strides[1];
    \\const long k_s2 = k_full_strides[2];
    \\const long v_s2 = v_all_strides[2];
    \\const int Ks_off = int(sm) * LDK + int(sn);
    \\const int Vs_off = int(sm) * LDV + int(sn);
    \\
    \\for (int c0 = 0; c0 < K_top; c0 += BK) {
    \\  const int rows_k = metal::min(BK, K_top - c0);
    \\  if (tix < BK) {
    \\    int p_val = -1;
    \\    if (tix < rows_k) {
    \\      const long raw_p = long(sel_idx[long(t) * sel_s0 + long(c0 + tix) * sel_s1]);
    \\      if (raw_p >= 0 && raw_p <= long(max_pos) && raw_p < long(T_all)) {
    \\        p_val = int(raw_p);
    \\      }
    \\    }
    \\    pos_s[tix] = p_val;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  bool any_valid = false;
    \\  for (int r = 0; r < BK; ++r) any_valid = any_valid || (pos_s[r] >= 0);
    \\  if (!any_valid) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    continue;
    \\  }
    \\
    \\  // Stage K[pos_s[r], 0..D-1] transposed into Ks[d][r] ONCE for all BH query heads.
    \\  for (int i = tix; i < BK * (D / 4); i += NT) {
    \\    const int r = i / (D / 4);
    \\    const int c4 = i % (D / 4);
    \\    const int d = c4 * 4;
    \\    const int pos = pos_s[r];
    \\    if (pos >= 0) {
    \\      const long kb = long(pos) * k_s2 + long(d);
    \\      const T k0 = k_full[kb + 0];
    \\      const T k1 = k_full[kb + 1];
    \\      const T k2 = k_full[kb + 2];
    \\      const T k3 = k_full[kb + 3];
    \\      Ks[(d + 0) * LDK + r] = k0;
    \\      Ks[(d + 1) * LDK + r] = k1;
    \\      Ks[(d + 2) * LDK + r] = k2;
    \\      Ks[(d + 3) * LDK + r] = k3;
    \\    } else {
    \\      Ks[(d + 0) * LDK + r] = T(0);
    \\      Ks[(d + 1) * LDK + r] = T(0);
    \\      Ks[(d + 2) * LDK + r] = T(0);
    \\      Ks[(d + 3) * LDK + r] = T(0);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  // S = Q @ K^T in FP32 MMA.
    \\  float2 Sfrag[BK / 8];
    \\  for (int kt = 0; kt < BK / 8; ++kt) Sfrag[kt] = float2(0.0f);
    \\  for (int dd = 0; dd < D / 8; ++dd) {
    \\    const float2 qf = Qfrag[dd];
    \\    const int kbase = Ks_off + dd * 8 * LDK;
    \\    for (int kt = 0; kt < BK / 8; ++kt) {
    \\      const float2 kf = float2(float(Ks[kbase + kt * 8]), float(Ks[kbase + kt * 8 + 1]));
    \\      nc_mma(Sfrag[kt], qf, kf);
    \\    }
    \\  }
    \\
    \\  float m_new = max_score;
    \\  for (int kt = 0; kt < BK / 8; ++kt) {
    \\    Sfrag[kt] *= scale_log2e;
    \\    for (int jj = 0; jj < 2; ++jj) {
    \\      if (pos_s[kt * 8 + int(sn) + jj] < 0) Sfrag[kt][jj] = -INFINITY;
    \\    }
    \\    m_new = metal::max(m_new, nc_row_max(Sfrag[kt]));
    \\  }
    \\  const float rescale = metal::exp2(max_score - m_new);
    \\  max_score = m_new;
    \\  sum_score *= rescale;
    \\  for (int dd = 0; dd < D / 8; ++dd) Ofrag[dd] *= rescale;
    \\
    \\  float2 Pfrag[BK / 8];
    \\  for (int kt = 0; kt < BK / 8; ++kt) {
    \\    Pfrag[kt] = float2(metal::exp2(Sfrag[kt].x - max_score), metal::exp2(Sfrag[kt].y - max_score));
    \\    sum_score += nc_row_sum(Pfrag[kt]);
    \\  }
    \\
    \\  // Stage V[pos_s[r], 0..D-1] row-major into Vs[r][d] (reusing KVs smem).
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int i = tix; i < BK * (D / 4); i += NT) {
    \\    const int r = i / (D / 4);
    \\    const int c4 = i % (D / 4);
    \\    const int d = c4 * 4;
    \\    const int pos = pos_s[r];
    \\    if (pos >= 0) {
    \\      const long vb = long(pos) * v_s2 + long(d);
    \\      Vs[r * LDV + d + 0] = v_all[vb + 0];
    \\      Vs[r * LDV + d + 1] = v_all[vb + 1];
    \\      Vs[r * LDV + d + 2] = v_all[vb + 2];
    \\      Vs[r * LDV + d + 3] = v_all[vb + 3];
    \\    } else {
    \\      Vs[r * LDV + d + 0] = T(0);
    \\      Vs[r * LDV + d + 1] = T(0);
    \\      Vs[r * LDV + d + 2] = T(0);
    \\      Vs[r * LDV + d + 3] = T(0);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  // O += P @ V in FP32 MMA.
    \\  for (int dd = 0; dd < D / 8; ++dd) {
    \\    float2 oa = Ofrag[dd];
    \\    const int vbase = Vs_off + dd * 8;
    \\    for (int kt = 0; kt < BK / 8; ++kt) {
    \\      const int vo = vbase + kt * 8 * LDV;
    \\      const float2 vf = float2(float(Vs[vo]), float(Vs[vo + 1]));
    \\      nc_mma(oa, Pfrag[kt], vf);
    \\    }
    \\    Ofrag[dd] = oa;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\
    \\if (hq_ok) {
    \\  const float inv_l = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
    \\  const long ob = (long(t) * long(Hq) + long(hq)) * long(D);
    \\  for (int dd = 0; dd < D / 8; ++dd) {
    \\    out[ob + dd * 8 + int(sn) + 0] = T(Ofrag[dd].x * inv_l);
    \\    out[ob + dd * 8 + int(sn) + 1] = T(Ofrag[dd].y * inv_l);
    \\  }
    \\}
;

fn getDsaSparseMqaPrefillKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "q", "k_full", "v_all", "sel_idx", "offset", "sm_scale" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernelEx("nemochonk_dsa_sparse_mqa_prefill", &in_names, &out_names, DSA_SPARSE_MQA_PREFILL_SOURCE, MMA_HEADER, false);
    Cache.kernel = k;
    return k;
}

/// Fused FlashAttention-style Sparse MQA Prefill (zero `k_sel`/`v_sel`/`logits`/`probs` materialization).
/// Shares each staged KV block across all `H_q` query heads per token (`16x-32x` fewer KV reads).
/// - `q`: `[1, T, H_q, D]` bf16/f32
/// - `k_full`: `[1, 1, T_all, D_k_total]` bf16/f32 (`D_k_total >= D`, reads cols `0..D` directly, zero copy)
/// - `v_all`: `[1, 1, T_all, D]` bf16/f32 (zero copy)
/// - `sel_idx`: `[T, K_top]` uint32/int32 (in-kernel causal guard skips `pos < 0 || pos > offset + t || pos >= T_all`)
/// Returns `[1, T, H_q, D]` in `q`'s dtype.
pub fn dsaSparseMqaPrefill(
    sc: *Scope,
    q: Array,
    k_full: Array,
    v_all: Array,
    sel_idx: Array,
    offset: c_int,
    sm_scale: f32,
    tree_ok: ?Array,
) !Array {
    const qsh = mlx.getShape(q); // [1, T, H_q, D]
    const ksh = mlx.getShape(k_full); // [1, 1, T_all, D_k_total]
    const ssh = mlx.getShape(sel_idx); // [T, K_top]
    const t_len = qsh[1];
    const h_q = qsh[2];
    const d = qsh[3];
    const t_all = ksh[2];
    const k_top = ssh[1];
    const q_dt = mlx.mlx_array_dtype(q);
    const k_dt = mlx.mlx_array_dtype(k_full);
    const v_dt = mlx.mlx_array_dtype(v_all);
    const idx_dt = mlx.mlx_array_dtype(sel_idx);

    if (tree_ok == null and useMetal(sc.s) and t_len >= 16 and h_q > 0 and d >= 8 and @rem(d, 8) == 0 and d <= 256 and
        ksh[1] == 1 and ksh[3] >= d and k_top > 0 and
        (q_dt == .bfloat16 or q_dt == .float32) and k_dt == q_dt and v_dt == q_dt and
        (idx_dt == .uint32 or idx_dt == .int32))
    {
        const bk: c_int = 16;
        const nsg: c_int = if (h_q <= 16) 2 else 4;
        const bh: c_int = nsg * 8;
        const nt: c_int = nsg * 32;
        const n_hb: c_int = @divTrunc(h_q + bh - 1, bh);

        const kern = try getDsaSparseMqaPrefillKernel();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        const out_shape = [_]c_int{ 1, t_len, h_q, d };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 4, q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nt, t_len, n_hb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", q_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", bk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));

        const off_arr = try sc.keep(mlx.mlx_array_new_int(offset));
        const scale_arr = try sc.keep(mlx.mlx_array_new_float(sm_scale));
        const ins = [_]Array{ q, k_full, v_all, sel_idx, off_arr, scale_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    // Small-T GPU fast path (e.g. T=2..8 MTP verify): gather native-dtype KV (only ~4 MB at T=4) and run
    // MLX's fused SDPA across all GPU cores instead of under-utilizing the GPU with T threadgroups.
    const k_all = if (ksh[3] == d) k_full else try sc.slice(k_full, 3, 0, d);
    const sel_flat = try sc.reshape(sel_idx, &.{t_len * k_top});
    const k_2d = try sc.reshape(k_all, &.{ t_all, d });
    const v_2d = try sc.reshape(v_all, &.{ t_all, d });

    const ok_mask = if (tree_ok) |tm| blk: {
        var tk_raw = mlx.mlx_array_new();
        const picked = try sc.res(mlx.mlx_take_along_axis(&tk_raw, tm, sel_idx, -1, sc.s), &tk_raw);
        break :blk try sc.reshape(picked, &.{ t_len, 1, 1, k_top });
    } else blk: {
        var qp_raw = mlx.mlx_array_new();
        const q_pos = try sc.reshape(
            try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(offset), @floatFromInt(offset + t_len), 1.0, .int32, sc.s), &qp_raw),
            &.{ t_len, 1, 1, 1 },
        );
        const sel_i32 = try sc.reshape(try sc.astype(sel_idx, .int32), &.{ t_len, 1, 1, k_top });
        var ok_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_less_equal(&ok_raw, sel_i32, q_pos, sc.s), &ok_raw);
    };

    if (useMetal(sc.s) and t_len > 0 and t_len < 16 and ksh[1] == 1 and
        (q_dt == .bfloat16 or q_dt == .float32) and k_dt == q_dt and v_dt == q_dt)
    {
        var ks_raw = mlx.mlx_array_new();
        const k_sel = try sc.reshape(try sc.res(mlx.mlx_take_axis(&ks_raw, k_2d, sel_flat, 0, sc.s), &ks_raw), &.{ t_len, 1, k_top, d });
        var vs_raw = mlx.mlx_array_new();
        const v_sel = try sc.reshape(try sc.res(mlx.mlx_take_axis(&vs_raw, v_2d, sel_flat, 0, sc.s), &vs_raw), &.{ t_len, 1, k_top, d });
        const q_t = try sc.reshape(q, &.{ t_len, h_q, 1, d });
        const none = Array{ .ctx = null };
        var a_raw = mlx.mlx_array_new();
        const attn = try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q_t, k_sel, v_sel, sm_scale, "array", ok_mask, none, false, sc.s), &a_raw);
        return sc.reshape(attn, &.{ 1, t_len, h_q, d });
    }

    // Exact FP32 fallback (CPU / non-Metal or mixed dtypes).
    var ks_raw = mlx.mlx_array_new();
    const k_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&ks_raw, k_2d, sel_flat, 0, sc.s), &ks_raw), &.{ t_len, 1, k_top, d }), .float32);
    var vs_raw = mlx.mlx_array_new();
    const v_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&vs_raw, v_2d, sel_flat, 0, sc.s), &vs_raw), &.{ t_len, 1, k_top, d }), .float32);
    const q_t = try sc.astype(try sc.reshape(q, &.{ t_len, h_q, 1, d }), .float32);
    const logits = try sc.mulS(try sc.matmul(q_t, try sc.transpose(k_sel, &.{ 0, 1, 3, 2 })), sm_scale);
    const neg_inf = try sc.scalar(-std.math.inf(f32));
    var lm_raw = mlx.mlx_array_new();
    const logits_masked = try sc.res(mlx.mlx_where(&lm_raw, ok_mask, logits, neg_inf, sc.s), &lm_raw);
    var sm_raw = mlx.mlx_array_new();
    const probs = try sc.res(mlx.mlx_softmax_axis(&sm_raw, logits_masked, -1, true, sc.s), &sm_raw);
    const out_f32 = try sc.reshape(try sc.matmul(probs, v_sel), &.{ 1, t_len, h_q, d });
    return if (q_dt == .float32) out_f32 else sc.astype(out_f32, q_dt);
}

// ── 2. Fused Wide Residual Readout+RMSNorm and Write ──

pub const WIDE_READ_RMS_SOURCE: [:0]const u8 =
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint row = thread_position_in_grid.y;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint sl = thread_index_in_simdgroup;
    \\constexpr int ELEMS = (H + TG - 1) / TG;
    \\constexpr int NSG = TG / 32;
    \\float wr[S];
    \\for (int s = 0; s < S; ++s) {
    \\  wr[s] = w_r[s];
    \\}
    \\const size_t row_base = size_t(row) * size_t(S) * size_t(H);
    \\float vals[ELEMS];
    \\float sumsq = 0.0f;
    \\for (int i = 0; i < ELEMS; ++i) {
    \\  const uint d = lid + uint(i) * uint(TG);
    \\  if (d < uint(H)) {
    \\    float acc = 0.0f;
    \\    for (int s = 0; s < S; ++s) {
    \\      acc = fma(float(r_streams[row_base + size_t(s) * size_t(H) + d]), wr[s], acc);
    \\    }
    \\    const float cf = float(OutT(acc));
    \\    vals[i] = cf;
    \\    sumsq = fma(cf, cf, sumsq);
    \\  }
    \\}
    \\sumsq = simd_sum(sumsq);
    \\threadgroup float sg_sums[32];
    \\if (sl == 0) sg_sums[sg] = sumsq;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float total = (sl < uint(NSG)) ? sg_sums[sl] : 0.0f;
    \\total = simd_sum(total);
    \\const float inv = metal::precise::rsqrt(total / float(H) + eps);
    \\const size_t out_base = size_t(row) * size_t(H);
    \\for (int i = 0; i < ELEMS; ++i) {
    \\  const uint d = lid + uint(i) * uint(TG);
    \\  if (d < uint(H)) {
    \\    out[out_base + d] = OutT(vals[i] * inv * float(norm_w[d]));
    \\  }
    \\}
;

fn getWideReadRmsKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "r_streams", "w_r", "norm_w", "eps" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_wide_read_rms", &in_names, &out_names, WIDE_READ_RMS_SOURCE);
    Cache.kernel = k;
    return k;
}

/// Fused FP32 wide-residual stream readout (`sum_s(r[b,t,s,h].f32 * w_r[s])`), cast to `norm_w` dtype,
/// and RMSNorm in one Metal dispatch. Returns `[B, T, H]` in `norm_w`'s dtype.
pub fn wideReadRms(sc: *Scope, r_streams: Array, w_r: Array, norm_w: Array, eps: f32) !Array {
    const sh = mlx.getShape(r_streams); // [B, T, S, H]
    const b = sh[0];
    const t = sh[1];
    const s_cnt = sh[2];
    const h = sh[3];
    const out_dt = mlx.mlx_array_dtype(norm_w);

    if (useMetal(sc.s) and s_cnt >= 1 and s_cnt <= 16 and h >= 1 and h <= 16384 and b * t > 0) {
        const tg: c_int = if (h <= 128) 32 else if (h <= 512) 128 else if (h <= 4096) 256 else 512;
        const kern = try getWideReadRmsKernel();
        const cfg_key: WideReadCfgKey = .{ .b = b, .t = t, .s_cnt = s_cnt, .h = h, .out_dt = out_dt };
        const cfg = if (wide_read_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            const out_shape = [_]c_int{ b, t, h };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 3, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tg, b * t, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S", s_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", tg));
            wide_read_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const eps_arr = try sc.keep(mlx.mlx_array_new_float(eps));
        const ins = [_]Array{ r_streams, w_r, norm_w, eps_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    if (try fusion.read(sc, r_streams, w_r, norm_w, eps)) |out| return out;
    return wideReadOps(sc, r_streams, w_r, norm_w, eps);
}

fn wideReadOps(sc: *Scope, r_streams: Array, w_r: Array, norm_w: Array, eps: f32) !Array {
    const r_dt = mlx.mlx_array_dtype(r_streams);
    const out_dt = mlx.mlx_array_dtype(norm_w);
    const r_f32 = if (r_dt == .float32) r_streams else try sc.astype(r_streams, .float32);
    const weighted = try sc.mul(r_f32, w_r);
    var summed = mlx.mlx_array_new();
    const mix = try sc.res(mlx.mlx_sum_axis(&summed, weighted, 2, false, sc.s), &summed);
    const cast = if (mlx.mlx_array_dtype(mix) == out_dt) mix else try sc.astype(mix, out_dt);
    return sc.rms(cast, norm_w, eps);
}

pub const WIDE_WRITE_SOURCE: [:0]const u8 =
    \\const uint d = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\if (d >= uint(H)) return;
    \\const float u_val = float(u[size_t(row) * size_t(H) + d]);
    \\const size_t base = size_t(row) * size_t(S) * size_t(H) + d;
    \\for (int s = 0; s < S; ++s) {
    \\  const size_t idx = base + size_t(s) * size_t(H);
    \\  const float r_val = float(r_streams[idx]);
    \\  out[idx] = RT(fma(r_val, ret[s], u_val * w_w[s]));
    \\}
;

fn getWideWriteKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "r_streams", "u", "ret", "w_w" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_wide_write", &in_names, &out_names, WIDE_WRITE_SOURCE);
    Cache.kernel = k;
    return k;
}

/// Fused FP32 wide-residual write `(r.f32 * ret[s] + u.f32 * w_w[s]).to(r_dtype)` in one Metal dispatch.
/// Returns `[B, T, S, H]` in `r_streams`'s dtype.
pub fn wideWrite(sc: *Scope, r_streams: Array, u: Array, ret: Array, w_w: Array) !Array {
    const sh = mlx.getShape(r_streams); // [B, T, S, H]
    const b = sh[0];
    const t = sh[1];
    const s_cnt = sh[2];
    const h = sh[3];
    const r_dt = mlx.mlx_array_dtype(r_streams);

    if (useMetal(sc.s) and s_cnt >= 1 and s_cnt <= 16 and h >= 1 and b * t > 0) {
        const tg: c_int = if (h <= 64) 64 else if (h <= 128) 128 else 256;
        const gx: c_int = @divTrunc(h + tg - 1, tg) * tg;
        const kern = try getWideWriteKernel();
        const cfg_key: WideWriteCfgKey = .{ .b = b, .t = t, .s_cnt = s_cnt, .h = h, .r_dt = r_dt };
        const cfg = if (wide_write_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, sh.ptr, 4, r_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, b * t, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "RT", r_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S", s_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            wide_write_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const ins = [_]Array{ r_streams, u, ret, w_w };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    if (try fusion.write(sc, r_streams, u, ret, w_w)) |out| return out;
    return wideWriteOps(sc, r_streams, u, ret, w_w);
}

fn wideWriteOps(sc: *Scope, r_streams: Array, u: Array, ret: Array, w_w: Array) !Array {
    const r_dt = mlx.mlx_array_dtype(r_streams);
    const r_f32 = if (r_dt == .float32) r_streams else try sc.astype(r_streams, .float32);
    const u_f32 = if (mlx.mlx_array_dtype(u) == .float32) u else try sc.astype(u, .float32);
    var u_exp_raw = mlx.mlx_array_new();
    const u_exp = try sc.res(mlx.mlx_expand_dims(&u_exp_raw, u_f32, 2, sc.s), &u_exp_raw);
    const next_f32 = try sc.add(try sc.mul(r_f32, ret), try sc.mul(u_exp, w_w));
    return if (r_dt == .float32) next_f32 else sc.astype(next_f32, r_dt);
}

// ── 3. Fused Clamped-ReLU² and Gate-First RMSNormGated ──

pub const CLAMPED_RELU2_SOURCE: [:0]const u8 =
    \\const uint base = thread_position_in_grid.x * 4;
    \\const uint N = uint(N_elem);
    \\if (base >= N) return;
    \\const float C = params[0];
    \\const float inv_C = params[1];
    \\const uint lim = min(uint(4), N - base);
    \\for (uint i = 0; i < lim; ++i) {
    \\  const float v = float(z[base + i]);
    \\  float y = 0.0f;
    \\  if (v > 0.0f) {
    \\    float c = C * metal::precise::tanh(v * inv_C);
    \\    if constexpr (metal::is_same_v<OutT, bfloat>) c = float(bfloat(c));
    \\    y = c * c;
    \\  } else if (v != v) {
    \\    y = v;
    \\  }
    \\  out[base + i] = OutT(y);
    \\}
;

fn getClampedRelu2Kernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "z", "params", "N_elem" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_clamped_relu2", &in_names, &out_names, CLAMPED_RELU2_SOURCE);
    Cache.kernel = k;
    return k;
}

/// Only BF16 output rounds the scaled tanh before the square.
pub fn clampedRelu2(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    const sh = mlx.getShape(z);
    var total_i64: i64 = 1;
    for (sh) |d| total_i64 *= @as(i64, d);

    if (useMetal(sc.s) and sh.len > 0 and sh.len <= 8 and total_i64 > 0 and total_i64 <= std.math.maxInt(c_int) and clamp_scale > 0.0) {
        const n: c_int = @intCast(total_i64);
        const n_vec: c_int = @divTrunc(n + 3, 4);
        const tg: c_int = 256;
        const gx: c_int = @divTrunc(n_vec + tg - 1, tg) * tg;

        const kern = try getClampedRelu2Kernel();
        const cfg_key: Relu2CfgKey = .{ .shape = ShapeKey.from(sh), .out_dt = out_dt };
        const cfg = if (clamped_relu2_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, sh.ptr, sh.len, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dt));
            clamped_relu2_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const pvals = [_]f32{ clamp_scale, 1.0 / clamp_scale };
        const psh = [_]c_int{2};
        const params = try sc.keep(mlx.mlx_array_new_data(&pvals, &psh, 1, .float32));
        const n_arr = try sc.keep(mlx.mlx_array_new_int(n));
        const ins = [_]Array{ z, params, n_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    if (try fusion.activation(sc, z, clamp_scale, out_dt)) |out| return out;
    return clampedRelu2Ops(sc, z, clamp_scale, out_dt);
}

fn clampedRelu2Ops(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    const zf = if (mlx.mlx_array_dtype(z) == .float32) z else try sc.astype(z, .float32);
    const scaled = try sc.mulS(zf, 1.0 / clamp_scale);
    const clamped = try sc.mulS(try sc.tanh(scaled), clamp_scale);
    if (out_dt == .bfloat16) {
        const rounded = try sc.relu(try sc.astype(clamped, .bfloat16));
        return sc.mul(rounded, rounded);
    }
    const pos = try sc.relu(clamped);
    const sq = try sc.mul(pos, pos);
    return if (out_dt == .float32) sq else sc.astype(sq, out_dt);
}

pub const RMS_NORM_GATED_POST_SOURCE: [:0]const u8 =
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const int t = int(thread_position_in_grid.y);
    \\const int h = int(thread_position_in_grid.z);
    \\if (h >= H) return;
    \\constexpr int N = (Dv + 31) / 32;
    \\const long o_base = long(t) * o_f32_strides[1] + long(h) * o_f32_strides[2];
    \\const long o_s3 = o_f32_strides[3];
    \\const long g_base = long(t) * gate_src_strides[1] + long(gate_col_offset + h * Dv) * gate_src_strides[2];
    \\const long g_s2 = gate_src_strides[2];
    \\const long out_base = (long(t) * long(H) + long(h)) * long(Dv);
    \\const long w_base = (PER_HEAD_W != 0) ? (long(h) * long(Dv)) : 0;
    \\float zv[N];
    \\float sumsq = 0.0f;
    \\for (int i = 0; i < N; ++i) {
    \\  const int d = int(lane) + i * 32;
    \\  if (d < Dv) {
    \\    const float gv = float(gate_src[g_base + long(d) * g_s2]);
    \\    const float e = metal::exp(-metal::abs(gv));
    \\    const float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    \\    const float z = float(o_f32[o_base + long(d) * o_s3]) * (gv * sig);
    \\    zv[i] = z;
    \\    sumsq = fma(z, z, sumsq);
    \\  }
    \\}
    \\const float inv = metal::precise::rsqrt(simd_sum(sumsq) / float(Dv) + eps);
    \\for (int i = 0; i < N; ++i) {
    \\  const int d = int(lane) + i * 32;
    \\  if (d < Dv) {
    \\    out[out_base + d] = OutT(zv[i] * inv * float(weight[w_base + d]));
    \\  }
    \\}
;

fn getRmsNormGatedPostKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "o_f32", "gate_src", "weight", "gate_col_offset", "eps" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernelEx("nemochonk_rms_norm_gated_post_strided", &in_names, &out_names, RMS_NORM_GATED_POST_SOURCE, "", false);
    Cache.kernel = k;
    return k;
}

/// Fused gate-first `RMSNormGated(norm_before_gate=False, silu)` with zero-copy strided `gate_src`:
/// `z = o_f32 * silu(gate_src[:, :, gate_col_offset..+H*Dv].f32)`, per-head `RMSNorm(z, weight, eps)`, cast to `out_dt`.
/// Packs up to 8 heads per threadgroup (multi-SG) to eliminate tiny 1-SG launch overhead during prefill.
/// Returns flat `[1, T, H * Dv]` in `out_dt`.
pub fn rmsNormGatedPostStrided(
    sc: *Scope,
    o_f32: Array,
    gate_src: Array,
    gate_col_offset: c_int,
    weight: Array,
    eps: f32,
    out_dt: mlx.mlx_dtype,
) !Array {
    const osh = mlx.getShape(o_f32); // [1, T, H, Dv]
    const t = osh[1];
    const h = osh[2];
    const dv = osh[3];
    const w_size = mlx.mlx_array_size(weight);
    const per_head_w: bool = (w_size == @as(usize, @intCast(h)) * @as(usize, @intCast(dv)));

    const g_3d = if (mlx.mlx_array_ndim(gate_src) == 4)
        try sc.reshape(gate_src, &.{ 1, t, h * dv })
    else
        gate_src;
    const gsh = mlx.getShape(g_3d);

    if (useMetal(sc.s) and t > 0 and h > 0 and dv > 0 and dv <= 1024 and
        mlx.mlx_array_ndim(g_3d) == 3 and gate_col_offset >= 0 and gate_col_offset + h * dv <= gsh[2] and
        (per_head_w or w_size == @as(usize, @intCast(dv))))
    {
        const nsg: c_int = if (h >= 8) 8 else if (h >= 4) 4 else 1;
        const gz: c_int = @divTrunc(h + nsg - 1, nsg) * nsg;

        const kern = try getRmsNormGatedPostKernel();
        const cfg_key: RmsNormGatedCfgKey = .{ .t = t, .h = h, .dv = dv, .out_dt = out_dt, .per_head_w = per_head_w };
        const cfg = if (rms_norm_gated_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

            const out_shape = [_]c_int{ 1, t, h * dv };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 3, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, t, gz));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PER_HEAD_W", if (per_head_w) 1 else 0));
            rms_norm_gated_cfgs.put(cfg_key, .{c});
            break :blk c;
        };

        const col_arr = try sc.keep(mlx.mlx_array_new_int(gate_col_offset));
        const eps_arr = try sc.keep(mlx.mlx_array_new_float(eps));
        const ins = [_]Array{ o_f32, g_3d, weight, col_arr, eps_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    const gate_slice = if (gate_col_offset == 0 and gsh[2] == h * dv)
        g_3d
    else
        try sc.slice(g_3d, 2, gate_col_offset, gate_col_offset + h * dv);
    const gate_f32 = try sc.reshape(
        if (mlx.mlx_array_dtype(gate_slice) == .float32) gate_slice else try sc.astype(gate_slice, .float32),
        &.{ 1, t, h, dv },
    );
    const w_raw = if (mlx.mlx_array_dtype(weight) == .float32) weight else try sc.astype(weight, .float32);
    const w_f32 = if (per_head_w) try sc.reshape(w_raw, &.{ 1, 1, h, dv }) else try sc.reshape(w_raw, &.{ 1, 1, 1, dv });
    const z = try sc.mul(o_f32, try sc.silu(gate_f32));
    const z_sq = try sc.mul(z, z);
    var mean_raw = mlx.mlx_array_new();
    const z_var = try sc.res(mlx.mlx_mean_axis(&mean_raw, z_sq, -1, true, sc.s), &mean_raw);
    var rsq_raw = mlx.mlx_array_new();
    const inv_rms = try sc.res(mlx.mlx_rsqrt(&rsq_raw, try sc.addS(z_var, eps), sc.s), &rsq_raw);
    const normed_f32 = try sc.mul(try sc.mul(z, inv_rms), w_f32);
    const normed = if (out_dt == .float32) normed_f32 else try sc.astype(normed_f32, out_dt);
    return sc.reshape(normed, &.{ 1, t, h * dv });
}

/// Fused gate-first `RMSNormGated(norm_before_gate=False, silu)` for contiguous `gate` (`gate_col_offset = 0`).
pub fn rmsNormGatedPost(sc: *Scope, o_f32: Array, gate: Array, weight: Array, eps: f32, out_dt: mlx.mlx_dtype) !Array {
    return rmsNormGatedPostStrided(sc, o_f32, gate, 0, weight, eps, out_dt);
}

// ── 4. Fused BF16-Weight -> FP32-Logits LM Head ──

pub const LM_HEAD_BF16_F32_SOURCE: [:0]const u8 =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tg_y = threadgroup_position_in_grid.y;
    \\const uint row0 = tg_y * 16 + sg * 2;
    \\const uint row1 = row0 + 1;
    \\const uint V = uint(V_dim);
    \\if (row0 >= V) return;
    \\const bool has1 = (row1 < V);
    \\constexpr uint K4 = uint(K) / 4;
    \\const device bfloat4* w0 = reinterpret_cast<const device bfloat4*>(w + size_t(row0) * size_t(K));
    \\const device bfloat4* w1 = has1 ? reinterpret_cast<const device bfloat4*>(w + size_t(row1) * size_t(K)) : w0;
    \\float acc0[M];
    \\float acc1[M];
    \\for (int m = 0; m < M; ++m) {
    \\  acc0[m] = 0.0f;
    \\  acc1[m] = 0.0f;
    \\}
    \\for (uint k4 = lane; k4 < K4; k4 += 32) {
    \\  const float4 wv0 = float4(w0[k4]);
    \\  const float4 wv1 = has1 ? float4(w1[k4]) : float4(0.0f);
    \\  for (int m = 0; m < M; ++m) {
    \\    const device XT* xm = x + size_t(m) * size_t(K) + size_t(k4) * 4;
    \\    const float4 xv = float4(float(xm[0]), float(xm[1]), float(xm[2]), float(xm[3]));
    \\    acc0[m] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[m]))));
    \\    if (has1) {
    \\      acc1[m] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[m]))));
    \\    }
    \\  }
    \\}
    \\for (int m = 0; m < M; ++m) {
    \\  const float s0 = simd_sum(acc0[m]);
    \\  const float s1 = has1 ? simd_sum(acc1[m]) : 0.0f;
    \\  if (lane == 0) {
    \\    out[size_t(m) * size_t(V) + row0] = s0;
    \\    if (has1) out[size_t(m) * size_t(V) + row1] = s1;
    \\  }
    \\}
;

pub const LM_HEAD_BF16_F32_WIDE_SOURCE: [:0]const u8 =
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tg_y = threadgroup_position_in_grid.y;
    \\const uint row = tg_y * 8 + sg;
    \\const uint V = uint(V_dim);
    \\if (row >= V) return;
    \\constexpr uint K4 = uint(K) / 4;
    \\const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w + size_t(row) * size_t(K));
    \\float acc[M];
    \\for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    \\for (uint k4 = lane; k4 < K4; k4 += 32) {
    \\  const float4 wv = float4(wp[k4]);
    \\  for (int m = 0; m < M; ++m) {
    \\    const device XT* xm = x + size_t(m) * size_t(K) + size_t(k4) * 4;
    \\    const float4 xv = float4(float(xm[0]), float(xm[1]), float(xm[2]), float(xm[3]));
    \\    acc[m] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[m]))));
    \\  }
    \\}
    \\for (int m = 0; m < M; ++m) {
    \\  const float s = simd_sum(acc[m]);
    \\  if (lane == 0) out[size_t(m) * size_t(V) + row] = s;
    \\}
;

fn getLmHeadKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "x", "w", "V_dim" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_lm_head_bf16_f32", &in_names, &out_names, LM_HEAD_BF16_F32_SOURCE);
    Cache.kernel = k;
    return k;
}

fn getLmHeadWideKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "x", "w", "V_dim" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_lm_head_bf16_f32_wide", &in_names, &out_names, LM_HEAD_BF16_F32_WIDE_SOURCE);
    Cache.kernel = k;
    return k;
}

fn lmHeadSmallMetal(sc: *Scope, x: Array, w: Array, m: c_int, v: c_int, k: c_int) !Array {
    const x_dt = mlx.mlx_array_dtype(x);
    const kern = try getLmHeadKernel();
    const cfg_key: LmHeadCfgKey = .{ .m = m, .v = v, .k = k, .x_dt = x_dt };
    const cfg = if (lm_head_small_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

        const out_shape = [_]c_int{ m, v };
        const gy: c_int = @divTrunc(v + 15, 16);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        lm_head_small_cfgs.put(cfg_key, .{c});
        break :blk c;
    };

    const v_arr = try sc.keep(mlx.mlx_array_new_int(v));
    const ins = [_]Array{ x, w, v_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
}

fn lmHeadWideMetal(sc: *Scope, x: Array, w: Array, m: c_int, v: c_int, k: c_int) !Array {
    const x_dt = mlx.mlx_array_dtype(x);
    const kern = try getLmHeadWideKernel();
    const cfg_key: LmHeadCfgKey = .{ .m = m, .v = v, .k = k, .x_dt = x_dt };
    const cfg = if (lm_head_wide_cfgs.get(cfg_key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);

        const out_shape = [_]c_int{ m, v };
        const gy: c_int = @divTrunc(v + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M", m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        lm_head_wide_cfgs.put(cfg_key, .{c});
        break :blk c;
    };

    const v_arr = try sc.keep(mlx.mlx_array_new_int(v));
    const ins = [_]Array{ x, w, v_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
}

/// Fused BF16-weight -> FP32-logits GEMV / small-GEMM: `logits[m, n] = sum_k x[m, k].f32 * w[n, k].f32`.
/// Reads untransposed row-major `w` (`[V, K]` bfloat16) directly, halving DRAM traffic vs FP32 `lm_head_t`
/// and eliminating the 3.22 GB FP32 copy while producing FP32 logits.
/// Uses 2-row/SG for `M in 1..8`, 1-row/SG single-pass for `M in 9..24` (and chunks `25..64` by 24); falls
/// back cleanly to chunked FP32 matmul for larger `M` or non-Metal / non-BF16 weights.
pub fn lmHeadBf16F32(sc: *Scope, x: Array, w: Array) !Array {
    const xsh = mlx.getShape(x); // [M, K]
    const wsh = mlx.getShape(w); // [V, K]
    const m = xsh[0];
    const k = xsh[1];
    const v = wsh[0];

    // k >= 8: MLX binds an input under 8 elements as `constant`, which the kernel's `device` pointers cannot take.
    if (useMetal(sc.s) and mlx.mlx_array_dtype(w) == .bfloat16 and k >= 8 and @rem(k, 4) == 0 and m > 0 and v > 0) {
        if (m <= 8) return lmHeadSmallMetal(sc, x, w, m, v, k);
        if (m <= 24) return lmHeadWideMetal(sc, x, w, m, v, k);
        if (m <= 64) {
            const n_chunks: usize = @intCast(@divTrunc(m + 23, 24));
            const parts = try sc.a.alloc(Array, n_chunks);
            defer sc.a.free(parts);
            var row: c_int = 0;
            var ci: usize = 0;
            while (row < m) : (ci += 1) {
                const end = @min(row + 24, m);
                const chunk = end - row;
                const xm = try sc.slice(x, 0, row, end);
                parts[ci] = if (chunk <= 8)
                    try lmHeadSmallMetal(sc, xm, w, chunk, v, k)
                else
                    try lmHeadWideMetal(sc, xm, w, chunk, v, k);
                row = end;
            }
            return sc.concat(parts, 0);
        }
    }

    // Fallback for M > 64 or non-Metal / non-BF16: chunk across vocab rows so peak memory stays bounded.
    const x_f32 = if (mlx.mlx_array_dtype(x) == .float32) x else try sc.astype(x, .float32);
    const v_chunk: c_int = 16384;
    if (v <= v_chunk) {
        const w_f32 = if (mlx.mlx_array_dtype(w) == .float32) w else try sc.astype(w, .float32);
        const w_t = try sc.transpose(w_f32, &.{ 1, 0 });
        return sc.matmul(x_f32, w_t);
    }
    const n_chunks: usize = @intCast(@divTrunc(v + v_chunk - 1, v_chunk));
    const parts = try sc.a.alloc(Array, n_chunks);
    defer sc.a.free(parts);
    var v0: c_int = 0;
    var ci: usize = 0;
    while (v0 < v) : (ci += 1) {
        const v1 = @min(v0 + v_chunk, v);
        const ws = try sc.slice(w, 0, v0, v1);
        const wf = if (mlx.mlx_array_dtype(ws) == .float32) ws else try sc.astype(ws, .float32);
        const wt = try sc.transpose(wf, &.{ 1, 0 });
        parts[ci] = try sc.matmul(x_f32, wt);
        v0 = v1;
    }
    return sc.concat(parts, 1);
}

pub const EXPERT_RUN_ROWS = 4;
pub const MX_PICKS_INS = [_][*:0]const u8{ "x", "w", "s", "ids" };
pub const MX_RUNS_INS = [_][*:0]const u8{ "x", "w", "s", "lhs", "tiles", "tile_count" };

const kernelSource = @import("../../mlx/kernels.zig").source;
pub const MX_EXPERT_HEADER = @import("../../sdk/quant/fp4.zig").SCALE_HEADER ++ kernelSource("plugins/nemochonk/kernels/mx_expert_header.metal");
pub const MX_PICKS_SOURCE = kernelSource("plugins/nemochonk/kernels/mx_expert_picks.metal");
pub const MX_RUNS_SOURCE = kernelSource("plugins/nemochonk/kernels/mx_expert_runs.metal");

const ExpertBank = @import("weights.zig").ExpertBank;
const Tiles = @import("../../sdk/blocks/moe/gather_qmm_nax.zig").Tiles;

pub fn mxExpertFits(bank: *const ExpertBank, k: c_int) bool {
    if (bank.mode != .mxfp4 or bank.group_size != 32 or bank.bits != 4 or bank.b.ctx != null or
        bank.w.ctx == null or bank.s.ctx == null or mlx.mlx_array_dtype(bank.w) != .uint32 or mlx.mlx_array_dtype(bank.s) != .uint8) return false;
    const w = mlx.getShape(bank.w);
    return k > 0 and @rem(k, 256) == 0 and w.len == 3 and w[0] > 0 and w[1] > 0 and @rem(w[1], 8) == 0 and
        w[2] == @divExact(k, 8) and mlx.mlx_array_size(bank.w) <= std.math.maxInt(u32) and
        std.mem.eql(c_int, mlx.getShape(bank.s), &.{ w[0], w[1], @divExact(k, 32) });
}

pub fn mxExpertGrid(runs: bool, n: c_int, slots: c_int) struct { grid: [3]c_int, tg: [3]c_int } {
    // The run count lives on the GPU. Wider groups reduce the cost of the empty slots.
    const cols: c_int = if (runs and @rem(n, 32) == 0) 32 else 8;
    return .{ .grid = .{ cols * 8, @divExact(n, cols), slots }, .tg = .{ cols * 8, 1, 1 } };
}

pub var expert_launches: struct { picks: usize = 0, runs: usize = 0 } = .{};

fn mxExpertLaunch(sc: *Scope, key: MxExpertKey, inputs: []const Array) !Array {
    const Cache = struct {
        var kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);
    };
    const slot = &Cache.kernels[@intFromBool(key.runs)];
    if (slot.* == null) {
        slot.* = if (key.runs)
            try compileKernelEx("nemochonk_mx_expert_runs", &MX_RUNS_INS, &.{"out"}, MX_RUNS_SOURCE, MX_EXPERT_HEADER, true)
        else
            try compileKernelEx("nemochonk_mx_expert_picks", &MX_PICKS_INS, &.{"out"}, MX_PICKS_SOURCE, MX_EXPERT_HEADER, true);
        @import("../../sdk/util/log.zig").info("[nemochonk] MXFP4 expert {s} engaged K={d} N={d}\n", .{ if (key.runs) "runs" else "picks", key.k, key.n });
    }
    const cfg = if (mx_expert_cfgs.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const g = mxExpertGrid(key.runs, key.n, key.slots);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ key.rows, key.picks, 1, key.n }, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, g.grid[0], g.grid[1], g.grid[2]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, g.tg[0], 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", key.n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", key.k));
        if (key.runs) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(c, "MAPPED", key.mapped));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PICKS", if (key.mapped) key.picks else 1));
        }
        mx_expert_cfgs.put(key, .{c});
        break :blk c;
    };
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, slot.*.?, iv, cfg, sc.s));
    if (@import("builtin").is_test) {
        if (key.runs) expert_launches.runs += 1 else expert_launches.picks += 1;
    }
    var raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
}

/// w1 shares one input across the token's picks. w2 has a separate input per pick.
/// The SDK row kernels fuse SwiGLU or a 16-bit weighted sum and change MLX's one-row FP4 summation order.
pub fn mxExpertPicks(sc: *Scope, x: Array, bank: *const ExpertBank, ids: Array) !?Array {
    if (!useMetal(sc.s) or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32) return null;
    const xs = mlx.getShape(x);
    const is = mlx.getShape(ids);
    if (xs.len != 4 or is.len != 2 or is[0] <= 0 or is[1] <= 0 or xs[0] != is[0] or
        (xs[1] != 1 and xs[1] != is[1]) or xs[2] != 1 or !mxExpertFits(bank, xs[3])) return null;
    const key: MxExpertKey = .{
        .runs = false,
        .mapped = xs[1] == 1,
        .rows = is[0],
        .picks = is[1],
        .slots = is[0] * is[1],
        .n = mlx.getShape(bank.w)[1],
        .k = xs[3],
    };
    return try mxExpertLaunch(sc, key, &.{ x, bank.w, bank.s, ids });
}

/// w1 uses the sort's row map. w2 reads the already sorted activations.
pub fn mxExpertRuns(sc: *Scope, x: Array, bank: *const ExpertBank, lhs: Array, mapped: bool, runs: Tiles) !?Array {
    if (!useMetal(sc.s) or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(lhs) != .uint32) return null;
    const xs = mlx.getShape(x);
    if (xs.len == 0 or mlx.mlx_array_ndim(lhs) != 1 or !mxExpertFits(bank, xs[xs.len - 1])) return null;
    const rows = mlx.getShape(lhs)[0];
    const key: MxExpertKey = .{
        .runs = true,
        .mapped = mapped,
        .rows = rows,
        .picks = 1,
        .slots = @min(runs.max_tiles, rows),
        .n = mlx.getShape(bank.w)[1],
        .k = xs[xs.len - 1],
    };
    return try mxExpertLaunch(sc, key, &.{ x, bank.w, bank.s, lhs, runs.tiles, runs.count });
}

// ── Tests ──

const testing = std.testing;

fn randF32(a: std.mem.Allocator, seed: u64, n: usize, scale: f32) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const out = try a.alloc(f32, n);
    for (out) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * scale;
    return out;
}

fn hostF32(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    if (mlx.mlx_array_dtype(arr) == .float32) {
        try mlx.check(mlx.mlx_copy(&f, arr, s));
    } else {
        try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    }
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const ptr = mlx.mlx_array_data_float32(f) orelse return error.NullArrayData;
    const out = try a.alloc(f32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "nemochonk kernels: gdpHouseholder matches exact FP32 ops across T=1,4,16 and capture_seq" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const H: c_int = 24;
    const Dk: c_int = 128;
    const Dv: c_int = 64;
    const Khh: c_int = 3;

    for ([_]c_int{ 1, 4, 16 }) |T| {
        for ([_]bool{ false, true }) |cap| {
            var sc = Scope.init(a, s);
            defer sc.deinit();

            const q_buf = try randF32(a, 100 + @as(u64, @intCast(T)), @intCast(T * H * Dk), 0.5);
            defer a.free(q_buf);
            const k_buf = try randF32(a, 200 + @as(u64, @intCast(T)), @intCast(T * H * Khh * Dk), 0.5);
            defer a.free(k_buf);
            const v_buf = try randF32(a, 300 + @as(u64, @intCast(T)), @intCast(T * H * Khh * Dv), 0.5);
            defer a.free(v_buf);
            const g_buf = try randF32(a, 400 + @as(u64, @intCast(T)), @intCast(T * H), 0.15);
            defer a.free(g_buf);
            for (g_buf) |*x| x.* = 0.8 + x.*;
            const b_buf = try randF32(a, 500 + @as(u64, @intCast(T)), @intCast(T * H * Khh), 0.25);
            defer a.free(b_buf);
            for (b_buf) |*x| x.* = 0.5 + x.*;
            const st_buf = try randF32(a, 600 + @as(u64, @intCast(T)), @intCast(H * Dv * Dk), 0.2);
            defer a.free(st_buf);

            const q = try sc.keep(mlx.mlx_array_new_data(q_buf.ptr, &[_]c_int{ 1, T, H, Dk }, 4, .float32));
            const k = try sc.keep(mlx.mlx_array_new_data(k_buf.ptr, &[_]c_int{ 1, T, H, Khh, Dk }, 5, .float32));
            const v = try sc.keep(mlx.mlx_array_new_data(v_buf.ptr, &[_]c_int{ 1, T, H, Khh, Dv }, 5, .float32));
            const g = try sc.keep(mlx.mlx_array_new_data(g_buf.ptr, &[_]c_int{ 1, T, H }, 3, .float32));
            const beta = try sc.keep(mlx.mlx_array_new_data(b_buf.ptr, &[_]c_int{ 1, T, H, Khh }, 4, .float32));
            const state_in = try sc.keep(mlx.mlx_array_new_data(st_buf.ptr, &[_]c_int{ 1, H, Dv, Dk }, 4, .float32));

            const got = try gdpHouseholder(&sc, q, k, v, g, beta, state_in, cap);
            // The reference runs on the CPU: on NAX GPUs MLX's fp32 matmul rounds to ~1e-4, the kernel does not.
            var sc_ref = Scope.init(a, mlx.mlx_default_cpu_stream_new());
            defer sc_ref.deinit();
            const ref = try gdpHouseholderOps(&sc_ref, q, k, v, g, beta, state_in, cap);

            const got_y = try hostF32(a, got.y, s);
            defer a.free(got_y);
            const ref_y = try hostF32(a, ref.y, s);
            defer a.free(ref_y);
            try testing.expect(maxAbsDiff(got_y, ref_y) < 1e-5);

            const got_st = try hostF32(a, got.state, s);
            defer a.free(got_st);
            const ref_st = try hostF32(a, ref.state, s);
            defer a.free(ref_st);
            try testing.expect(maxAbsDiff(got_st, ref_st) < 1e-5);

            if (cap) {
                const got_seq = try hostF32(a, got.state_seq, s);
                defer a.free(got_seq);
                const ref_seq = try hostF32(a, ref.state_seq, s);
                defer a.free(ref_seq);
                try testing.expect(maxAbsDiff(got_seq, ref_seq) < 1e-5);
            } else {
                try testing.expect(got.state_seq.ctx == null);
            }
        }
    }
}

test "nemochonk kernels: wideReadRms and wideWrite match exact reference across BF16 and F32 streams" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const S: c_int = 3;
    const eps: f32 = 1e-5;

    for ([_]c_int{ 1, 4, 16 }) |T| {
        for ([_]c_int{ 64, 3072 }) |H| {
            for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |r_dt| {
                var sc = Scope.init(a, s);
                defer sc.deinit();

                const r_buf = try randF32(a, 1000 + @as(u64, @intCast(T * 7 + H)), @intCast(T * S * H), 1.0);
                defer a.free(r_buf);
                const u_buf = try randF32(a, 2000 + @as(u64, @intCast(T * 7 + H)), @intCast(T * H), 0.5);
                defer a.free(u_buf);
                const nw_buf = try randF32(a, 3000 + @as(u64, @intCast(H)), @intCast(H), 0.5);
                defer a.free(nw_buf);
                for (nw_buf) |*x| x.* = 1.0 + x.*;
                const wr_buf = [_]f32{ 0.31, 0.52, 0.77 };
                const ret_buf = [_]f32{ 0.991, 0.985, 0.998 };
                const ww_buf = [_]f32{ 0.85, 1.12, 0.94 };

                const r_f32 = try sc.keep(mlx.mlx_array_new_data(r_buf.ptr, &[_]c_int{ 1, T, S, H }, 4, .float32));
                const r_in = if (r_dt == .float32) r_f32 else try sc.astype(r_f32, .bfloat16);
                const u_f32 = try sc.keep(mlx.mlx_array_new_data(u_buf.ptr, &[_]c_int{ 1, T, H }, 3, .float32));
                const u_in = try sc.astype(u_f32, .bfloat16);
                const nw_f32 = try sc.keep(mlx.mlx_array_new_data(nw_buf.ptr, &[_]c_int{H}, 1, .float32));
                const nw = try sc.astype(nw_f32, .bfloat16);
                const w_r = try sc.keep(mlx.mlx_array_new_data(&wr_buf, &[_]c_int{ 1, 1, S, 1 }, 4, .float32));
                const ret = try sc.keep(mlx.mlx_array_new_data(&ret_buf, &[_]c_int{ 1, 1, S, 1 }, 4, .float32));
                const w_w = try sc.keep(mlx.mlx_array_new_data(&ww_buf, &[_]c_int{ 1, 1, S, 1 }, 4, .float32));

                // wideReadRms vs reference ops
                const got_read = try wideReadRms(&sc, r_in, w_r, nw, eps);
                const ref_rf = if (r_dt == .float32) r_in else try sc.astype(r_in, .float32);
                var sum_raw = mlx.mlx_array_new();
                const mix = try sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(ref_rf, w_r), 2, false, s), &sum_raw);
                const ref_read = try sc.rms(try sc.astype(mix, .bfloat16), nw, eps);

                const gr = try hostF32(a, got_read, s);
                defer a.free(gr);
                const rr = try hostF32(a, ref_read, s);
                defer a.free(rr);
                // BF16 outputs allow at most 1 ULP on bf16 (~1e-2 on large values, < 2e-2).
                try testing.expect(maxAbsDiff(gr, rr) <= 2e-2);

                // wideWrite vs reference ops
                const got_write = try wideWrite(&sc, r_in, u_in, ret, w_w);
                var u_exp_raw = mlx.mlx_array_new();
                const u_exp = try sc.res(mlx.mlx_expand_dims(&u_exp_raw, try sc.astype(u_in, .float32), 2, s), &u_exp_raw);
                const next_f32 = try sc.add(try sc.mul(ref_rf, ret), try sc.mul(u_exp, w_w));
                const ref_write = if (r_dt == .float32) next_f32 else try sc.astype(next_f32, .bfloat16);

                const gw = try hostF32(a, got_write, s);
                defer a.free(gw);
                const rw = try hostF32(a, ref_write, s);
                defer a.free(rw);
                const tol: f32 = if (r_dt == .float32) 1e-5 else 2e-2;
                try testing.expect(maxAbsDiff(gw, rw) <= tol);
            }
        }
    }
}

fn expectBf16Relu2(s: mlx.mlx_stream) !void {
    const spec = @import("../../sdk/testing/kernel_contract/spec.zig");
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const n = 1 << 16;
    const words = try testing.allocator.alloc(u16, n);
    defer testing.allocator.free(words);
    for (words, 0..) |*w, i| w.* = @intCast(i);
    const z = try sc.keep(mlx.mlx_array_new_data(words.ptr, &.{n}, 1, .bfloat16));
    const y = try clampedRelu2(&sc, z, 16, .bfloat16);
    try testing.expectEqual(.bfloat16, mlx.mlx_array_dtype(y));
    try testing.expectEqual(words.len, mlx.mlx_array_size(y));
    try mlx.check(mlx.mlx_array_eval(y));
    const got = mlx.mlx_array_data_bfloat16(y) orelse return error.NullArrayData;
    var mismatches: usize = 0;
    for (words, got[0..n]) |bits, actual| {
        const x = spec.fromBf16(bits);
        if (std.math.isNan(x)) {
            try testing.expect(std.math.isNan(spec.fromBf16(actual)));
            continue;
        }
        const clamp = spec.toBf16(16 * std.math.tanh(x / 16));
        const r: f64 = @max(spec.fromBf16(clamp), 0);
        const square = r * r;
        const below_normal = square < 0x1p-126;
        // Keep the oracle independent of the host's F32 flush mode.
        const want: u16 = if (below_normal)
            @intFromFloat(std.c.rint(square * 0x1p133))
        else
            spec.toBf16(@floatCast(square));
        if (actual == want or (below_normal and actual == 0)) continue;
        if (mismatches == 0) std.debug.print("BF16 input 0x{x}: expected 0x{x}, got 0x{x}\n", .{ bits, want, actual });
        mismatches += 1;
    }
    try testing.expectEqual(0, mismatches);
}

test "nemochonk kernels: clampedRelu2 on every BF16 input on CPU" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try expectBf16Relu2(s);
}

test "nemochonk kernels: clampedRelu2 on every BF16 input on GPU" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try expectBf16Relu2(s);
}

test "nemochonk kernels: clampedRelu2 and rmsNormGatedPost match exact reference" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    // 1. clampedRelu2 across arbitrary 3D shape (incl. negative, zero, extreme positive values)
    {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const n_elem: usize = 4 * 10 * 4096;
        const z_buf = try randF32(a, 777, n_elem, 25.0);
        defer a.free(z_buf);
        z_buf[0] = -100.0;
        z_buf[1] = 0.0;
        z_buf[2] = 100.0;
        const z_f32 = try sc.keep(mlx.mlx_array_new_data(z_buf.ptr, &[_]c_int{ 4, 10, 4096 }, 3, .float32));
        const z_bf = try sc.astype(z_f32, .bfloat16);

        const got_f32 = try clampedRelu2(&sc, z_bf, 16.0, .float32);
        const zf = try sc.astype(z_bf, .float32);
        const ref_c = try sc.mulS(try sc.tanh(try sc.mulS(zf, 1.0 / 16.0)), 16.0);
        const ref_p = try sc.relu(ref_c);
        const ref_f32 = try sc.mul(ref_p, ref_p);

        const gf = try hostF32(a, got_f32, s);
        defer a.free(gf);
        const rf = try hostF32(a, ref_f32, s);
        defer a.free(rf);
        try testing.expect(maxAbsDiff(gf, rf) < 1e-4);

        const got_bf = try clampedRelu2(&sc, z_bf, 16.0, .bfloat16);
        const ref_pos_bf = try sc.relu(try sc.astype(ref_c, .bfloat16));
        const ref_bf = try sc.mul(ref_pos_bf, ref_pos_bf);
        const gb = try hostF32(a, got_bf, s);
        defer a.free(gb);
        const rb = try hostF32(a, ref_bf, s);
        defer a.free(rb);
        try testing.expect(maxAbsDiff(gb, rb) == 0.0);
    }

    // 2. rmsNormGatedPost across T=1, 4, 16 and H=24, Dv=64 (per-head [1,1,H,Dv] and shared [Dv])
    for ([_]struct { t: c_int, h: c_int, dv: c_int, per_head: bool }{
        .{ .t = 1, .h = 24, .dv = 64, .per_head = true },
        .{ .t = 4, .h = 24, .dv = 64, .per_head = true },
        .{ .t = 16, .h = 4, .dv = 16, .per_head = false },
    }) |tc| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const o_buf = try randF32(a, 800 + @as(u64, @intCast(tc.t * 31 + tc.dv)), @intCast(tc.t * tc.h * tc.dv), 1.5);
        defer a.free(o_buf);
        const g_buf = try randF32(a, 900 + @as(u64, @intCast(tc.t * 31 + tc.dv)), @intCast(tc.t * tc.h * tc.dv), 4.0);
        defer a.free(g_buf);
        const w_len: usize = if (tc.per_head) @intCast(tc.h * tc.dv) else @intCast(tc.dv);
        const w_buf = try randF32(a, 950 + @as(u64, @intCast(tc.dv)), w_len, 0.3);
        defer a.free(w_buf);
        for (w_buf) |*x| x.* = 1.0 + x.*;

        const o = try sc.keep(mlx.mlx_array_new_data(o_buf.ptr, &[_]c_int{ 1, tc.t, tc.h, tc.dv }, 4, .float32));
        const g_f = try sc.keep(mlx.mlx_array_new_data(g_buf.ptr, &[_]c_int{ 1, tc.t, tc.h * tc.dv }, 3, .float32));
        const g_bf = try sc.astype(g_f, .bfloat16);
        const w = if (tc.per_head)
            try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ 1, 1, tc.h, tc.dv }, 4, .float32))
        else
            try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{tc.dv}, 1, .float32));

        const got = try rmsNormGatedPost(&sc, o, g_bf, w, 1e-5, .float32);
        const g4 = try sc.reshape(try sc.astype(g_bf, .float32), &.{ 1, tc.t, tc.h, tc.dv });
        const z = try sc.mul(o, try sc.silu(g4));
        var mean_raw = mlx.mlx_array_new();
        const zv = try sc.res(mlx.mlx_mean_axis(&mean_raw, try sc.mul(z, z), -1, true, s), &mean_raw);
        var rsq_raw = mlx.mlx_array_new();
        const inv = try sc.res(mlx.mlx_rsqrt(&rsq_raw, try sc.addS(zv, 1e-5), s), &rsq_raw);
        const ref = try sc.reshape(try sc.mul(try sc.mul(z, inv), w), &.{ 1, tc.t, tc.h * tc.dv });

        const got_h = try hostF32(a, got, s);
        defer a.free(got_h);
        const ref_h = try hostF32(a, ref, s);
        defer a.free(ref_h);
        try testing.expect(maxAbsDiff(got_h, ref_h) < 1e-5);
    }
}

test "nemochonk kernels: lmHeadBf16F32 matches exact FP32 matmul across M=1..32 and odd V" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const K: c_int = 3072;

    for ([_]struct { m: c_int, v: c_int }{
        .{ .m = 1, .v = 4096 },
        .{ .m = 4, .v = 4096 },
        .{ .m = 8, .v = 257 },
        .{ .m = 9, .v = 257 },
        .{ .m = 12, .v = 513 },
        .{ .m = 16, .v = 511 },
        .{ .m = 24, .v = 513 },
        .{ .m = 25, .v = 257 },
        .{ .m = 32, .v = 259 },
    }) |tc| {
        var sc = Scope.init(a, s);
        defer sc.deinit();

        const x_buf = try randF32(a, 1100 + @as(u64, @intCast(tc.m * 17 + tc.v)), @intCast(tc.m * K), 0.3);
        defer a.free(x_buf);
        const w_buf = try randF32(a, 1200 + @as(u64, @intCast(tc.v)), @intCast(tc.v * K), 0.1);
        defer a.free(w_buf);

        const x_f32 = try sc.keep(mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ tc.m, K }, 2, .float32));
        const x_bf = try sc.astype(x_f32, .bfloat16);
        const w_f32 = try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ tc.v, K }, 2, .float32));
        const w_bf = try sc.astype(w_f32, .bfloat16);

        const got = try lmHeadBf16F32(&sc, x_bf, w_bf);
        const ref = try sc.matmul(try sc.astype(x_bf, .float32), try sc.transpose(try sc.astype(w_bf, .float32), &.{ 1, 0 }));

        const got_h = try hostF32(a, got, s);
        defer a.free(got_h);
        const ref_h = try hostF32(a, ref, s);
        defer a.free(ref_h);
        try testing.expect(maxAbsDiff(got_h, ref_h) < 1e-4);
    }
}

test "nemochonk kernels: gdpConvSiluL2 and gdpHouseholderPrefill match exact reference across T=1,2,4,16,64" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const H: c_int = 24;
    const Dk: c_int = 128;
    const Dv: c_int = 64;
    const Khh: c_int = 3;
    const W: c_int = 4;
    const q_dim = H * Dk;
    const k_dim = H * Khh * Dk;
    const v_dim = H * Khh * Dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const src_dim = conv_dim + H * Dv + H + H * Khh; // Exact fused `in_proj` width (18,528)

    for ([_]c_int{ 1, 2, 4, 16, 64 }) |T| {
        var sc = Scope.init(a, s);
        defer sc.deinit();

        const prev_buf = try randF32(a, 2001 + @as(u64, @intCast(T)), @intCast((W - 1) * conv_dim), 0.4);
        defer a.free(prev_buf);
        const src_buf = try randF32(a, 2101 + @as(u64, @intCast(T)), @intCast(T * src_dim), 0.4);
        defer a.free(src_buf);
        const cw_buf = try randF32(a, 2201 + @as(u64, @intCast(T)), @intCast(conv_dim * W), 0.3);
        defer a.free(cw_buf);
        const g_buf = try randF32(a, 2301 + @as(u64, @intCast(T)), @intCast(T * H), 0.15);
        defer a.free(g_buf);
        for (g_buf) |*x| x.* = 0.8 + x.*;
        const b_buf = try randF32(a, 2401 + @as(u64, @intCast(T)), @intCast(T * H * Khh), 0.25);
        defer a.free(b_buf);
        for (b_buf) |*x| x.* = 0.5 + x.*;
        const st_buf = try randF32(a, 2501 + @as(u64, @intCast(T)), @intCast(H * Dv * Dk), 0.2);
        defer a.free(st_buf);

        const prev_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(prev_buf.ptr, &[_]c_int{ 1, W - 1, conv_dim }, 3, .float32)), .bfloat16);
        const src_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(src_buf.ptr, &[_]c_int{ 1, T, src_dim }, 3, .float32)), .bfloat16);
        const cw = try sc.keep(mlx.mlx_array_new_data(cw_buf.ptr, &[_]c_int{ conv_dim, W, 1 }, 3, .float32));
        const g = try sc.keep(mlx.mlx_array_new_data(g_buf.ptr, &[_]c_int{ 1, T, H }, 3, .float32));
        const beta = try sc.keep(mlx.mlx_array_new_data(b_buf.ptr, &[_]c_int{ 1, T, H, Khh }, 4, .float32));
        const state_in = try sc.keep(mlx.mlx_array_new_data(st_buf.ptr, &[_]c_int{ 1, H, Dv, Dk }, 4, .float32));

        // Fused path: strided `gdpConvSiluL2` -> `gdpHouseholderPrefill`
        const c_got = try gdpConvSiluL2(&sc, prev_bf, src_bf, cw, H, Dk, Dv, Khh);
        const r_got = try gdpHouseholderPrefill(&sc, c_got.q_hat, c_got.k_hat, c_got.v_act, g, beta, state_in);

        // Exact reference path: slice -> concat -> f32 -> conv1d -> silu -> gdpHouseholder
        const qkv = try sc.slice(src_bf, 2, 0, conv_dim);
        const conv_in = try sc.concat(&.{ prev_bf, qkv }, 1);
        const ref_nc = try sc.slice(conv_in, 1, T, T + W - 1);
        var conv_raw = mlx.mlx_array_new();
        const conv_y = try sc.res(mlx.mlx_conv1d(&conv_raw, try sc.astype(conv_in, .float32), cw, 1, 0, 1, conv_dim, s), &conv_raw);
        const conv_act = try sc.silu(conv_y);
        const q_c = try sc.reshape(try sc.slice(conv_act, 2, 0, q_dim), &.{ 1, T, H, Dk });
        const k_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim, q_dim + k_dim), &.{ 1, T, H, Khh, Dk });
        const v_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim + k_dim, conv_dim), &.{ 1, T, H, Khh, Dv });
        const r_ref = try gdpHouseholder(&sc, q_c, k_c, v_c, g, beta, state_in, false);

        const g_nc = try hostF32(a, c_got.new_conv, s);
        defer a.free(g_nc);
        const r_nc = try hostF32(a, ref_nc, s);
        defer a.free(r_nc);
        try testing.expect(maxAbsDiff(g_nc, r_nc) == 0.0);

        const gy = try hostF32(a, r_got.y, s);
        defer a.free(gy);
        const ry = try hostF32(a, r_ref.y, s);
        defer a.free(ry);
        try testing.expect(maxAbsDiff(gy, ry) < 1e-4);

        const gs = try hostF32(a, r_got.state, s);
        defer a.free(gs);
        const rs = try hostF32(a, r_ref.state, s);
        defer a.free(rs);
        try testing.expect(maxAbsDiff(gs, rs) < 1e-4);

        if (T <= 16) {
            const r_seq = try gdpHouseholderPrenormSeq(&sc, c_got.q_hat, c_got.k_hat, c_got.v_act, g, beta, state_in);
            const r_seq_ref = try gdpHouseholder(&sc, q_c, k_c, v_c, g, beta, state_in, true);
            const gsq = try hostF32(a, r_seq.state_seq, s);
            defer a.free(gsq);
            const rsq = try hostF32(a, r_seq_ref.state_seq, s);
            defer a.free(rsq);
            try testing.expect(maxAbsDiff(gsq, rsq) < 1e-4);
        }
    }
}

test "nemochonk kernels: dsaIndexerScores and dsaSparseMqaPrefill match exact FP32 reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    // 1. dsaIndexerScores on packed 4D k_full `[1, 1, T_all, D + D_idx]` with offset=0 and offset>0
    for ([_]struct { t: c_int, t_all: c_int, off: c_int, h_idx: c_int, d_idx: c_int, bf16: bool }{
        .{ .t = 37, .t_all = 95, .off = 0, .h_idx = 4, .d_idx = 128, .bf16 = true },
        .{ .t = 64, .t_all = 160, .off = 96, .h_idx = 8, .d_idx = 128, .bf16 = true },
        .{ .t = 19, .t_all = 50, .off = 31, .h_idx = 4, .d_idx = 64, .bf16 = false },
    }) |tc| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const d_main: c_int = 256;
        const k_total = d_main + tc.d_idx;
        const q_buf = try randF32(a, 3001 + @as(u64, @intCast(tc.t)), @intCast(tc.t * tc.h_idx * tc.d_idx), 0.5);
        defer a.free(q_buf);
        const k_buf = try randF32(a, 3101 + @as(u64, @intCast(tc.t_all)), @intCast(tc.t_all * k_total), 0.5);
        defer a.free(k_buf);
        const w_buf = try randF32(a, 3201 + @as(u64, @intCast(tc.t)), @intCast(tc.t * tc.h_idx), 0.5);
        defer a.free(w_buf);

        const q_f = try sc.keep(mlx.mlx_array_new_data(q_buf.ptr, &[_]c_int{ tc.t, tc.h_idx, tc.d_idx }, 3, .float32));
        const k_f = try sc.keep(mlx.mlx_array_new_data(k_buf.ptr, &[_]c_int{ 1, 1, tc.t_all, k_total }, 4, .float32));
        const w_f = try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ 1, tc.t, tc.h_idx }, 3, .float32));
        const q_in = if (tc.bf16) try sc.astype(q_f, .bfloat16) else q_f;
        const k_in = if (tc.bf16) try sc.astype(k_f, .bfloat16) else k_f;
        const w_in = if (tc.bf16) try sc.astype(w_f, .bfloat16) else w_f;
        const ws: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tc.d_idx * tc.h_idx)));

        const got = try dsaIndexerScores(&sc, q_in, k_in, d_main, w_in, ws, tc.off);

        // Reference via MLX ops
        const q_flat = try sc.reshape(try sc.astype(q_in, .float32), &.{ tc.t * tc.h_idx, tc.d_idx });
        const k_idx = try sc.reshape(try sc.astype(try sc.slice(k_in, 3, d_main, k_total), .float32), &.{ tc.t_all, tc.d_idx });
        const dots = try sc.reshape(try sc.matmul(q_flat, try sc.transpose(k_idx, &.{ 1, 0 })), &.{ tc.t, tc.h_idx, tc.t_all });
        const w_sc = try sc.reshape(try sc.mulS(try sc.astype(w_in, .float32), ws), &.{ tc.t, tc.h_idx, 1 });
        var sum_raw = mlx.mlx_array_new();
        const scores = try sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(w_sc, try sc.relu(dots)), 1, false, s), &sum_raw);
        var qp_raw = mlx.mlx_array_new();
        const qp = try sc.reshape(try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(tc.off), @floatFromInt(tc.off + tc.t), 1.0, .int32, s), &qp_raw), &.{ tc.t, 1 });
        var kp_raw = mlx.mlx_array_new();
        const kp = try sc.reshape(try sc.res(mlx.mlx_arange(&kp_raw, 0.0, @floatFromInt(tc.t_all), 1.0, .int32, s), &kp_raw), &.{ 1, tc.t_all });
        var m_raw = mlx.mlx_array_new();
        const ok = try sc.res(mlx.mlx_less_equal(&m_raw, kp, qp, s), &m_raw);
        var w_raw = mlx.mlx_array_new();
        const ref = try sc.res(mlx.mlx_where(&w_raw, ok, scores, try sc.scalar(-std.math.inf(f32)), s), &w_raw);

        const gh = try hostF32(a, got, s);
        defer a.free(gh);
        const rh = try hostF32(a, ref, s);
        defer a.free(rh);
        for (gh, rh) |gv, rv| {
            if (std.math.isInf(rv)) {
                try testing.expect(std.math.isInf(gv) and gv < 0.0);
            } else {
                try testing.expect(@abs(gv - rv) < 1e-4);
            }
        }
    }

    // 2. dsaSparseMqaPrefill across BOTH paths: t>=16 Metal Flash kernel (Nano Hq=16, Flash Hq=32) and t<16 native SDPA verify (t=4, ragged Hq=4)
    for ([_]struct { t: c_int, hq: c_int, d: c_int, t_all: c_int, k_top: c_int, off: c_int, bf16: bool, u32_idx: bool }{
        .{ .t = 20, .hq = 16, .d = 256, .t_all = 96, .k_top = 48, .off = 0, .bf16 = true, .u32_idx = true },
        .{ .t = 16, .hq = 32, .d = 256, .t_all = 128, .k_top = 64, .off = 112, .bf16 = true, .u32_idx = false },
        .{ .t = 4, .hq = 16, .d = 256, .t_all = 128, .k_top = 64, .off = 120, .bf16 = true, .u32_idx = true },
        .{ .t = 10, .hq = 4, .d = 64, .t_all = 40, .k_top = 20, .off = 5, .bf16 = false, .u32_idx = true },
    }) |tc| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const k_total = tc.d + 128; // Packed [K, k_idx]
        const q_buf = try randF32(a, 4001 + @as(u64, @intCast(tc.hq)), @intCast(tc.t * tc.hq * tc.d), 0.5);
        defer a.free(q_buf);
        const k_buf = try randF32(a, 4101 + @as(u64, @intCast(tc.hq)), @intCast(tc.t_all * k_total), 0.5);
        defer a.free(k_buf);
        const v_buf = try randF32(a, 4201 + @as(u64, @intCast(tc.hq)), @intCast(tc.t_all * tc.d), 0.5);
        defer a.free(v_buf);

        var prng = std.Random.DefaultPrng.init(4301 + @as(u64, @intCast(tc.hq)));
        const rng = prng.random();
        const idx_u32 = try a.alloc(u32, @intCast(tc.t * tc.k_top));
        defer a.free(idx_u32);
        var ti: usize = 0;
        while (ti < @as(usize, @intCast(tc.t))) : (ti += 1) {
            const max_p: usize = @intCast(tc.off + @as(c_int, @intCast(ti)));
            // Ensure position 0 is always included so every row has >= 1 valid causal key.
            idx_u32[ti * @as(usize, @intCast(tc.k_top))] = @intCast(@min(max_p, @as(usize, @intCast(tc.t_all - 1))));
            var ki: usize = 1;
            while (ki < @as(usize, @intCast(tc.k_top))) : (ki += 1) {
                idx_u32[ti * @as(usize, @intCast(tc.k_top)) + ki] = rng.uintLessThan(u32, @intCast(tc.t_all));
            }
        }

        const q_f = try sc.keep(mlx.mlx_array_new_data(q_buf.ptr, &[_]c_int{ 1, tc.t, tc.hq, tc.d }, 4, .float32));
        const k_f = try sc.keep(mlx.mlx_array_new_data(k_buf.ptr, &[_]c_int{ 1, 1, tc.t_all, k_total }, 4, .float32));
        const v_f = try sc.keep(mlx.mlx_array_new_data(v_buf.ptr, &[_]c_int{ 1, 1, tc.t_all, tc.d }, 4, .float32));
        const q_in = if (tc.bf16) try sc.astype(q_f, .bfloat16) else q_f;
        const k_in = if (tc.bf16) try sc.astype(k_f, .bfloat16) else k_f;
        const v_in = if (tc.bf16) try sc.astype(v_f, .bfloat16) else v_f;
        const sel_u = try sc.keep(mlx.mlx_array_new_data(idx_u32.ptr, &[_]c_int{ tc.t, tc.k_top }, 2, .uint32));
        const sel = if (tc.u32_idx) sel_u else try sc.astype(sel_u, .int32);
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tc.d)));

        const got = try dsaSparseMqaPrefill(&sc, q_in, k_in, v_in, sel, tc.off, sm_scale, null);

        // Exact FP32 reference
        const k_all = try sc.slice(k_in, 3, 0, tc.d);
        const sel_flat = try sc.reshape(sel, &.{tc.t * tc.k_top});
        var ks_raw = mlx.mlx_array_new();
        const k_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&ks_raw, try sc.reshape(k_all, &.{ tc.t_all, tc.d }), sel_flat, 0, s), &ks_raw), &.{ tc.t, 1, tc.k_top, tc.d }), .float32);
        var vs_raw = mlx.mlx_array_new();
        const v_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&vs_raw, try sc.reshape(v_in, &.{ tc.t_all, tc.d }), sel_flat, 0, s), &vs_raw), &.{ tc.t, 1, tc.k_top, tc.d }), .float32);
        const q_t = try sc.astype(try sc.reshape(q_in, &.{ tc.t, tc.hq, 1, tc.d }), .float32);
        const logits = try sc.mulS(try sc.matmul(q_t, try sc.transpose(k_sel, &.{ 0, 1, 3, 2 })), sm_scale);
        var qp_raw = mlx.mlx_array_new();
        const qp = try sc.reshape(try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(tc.off), @floatFromInt(tc.off + tc.t), 1.0, .int32, s), &qp_raw), &.{ tc.t, 1, 1, 1 });
        var ok_raw = mlx.mlx_array_new();
        const ok = try sc.res(mlx.mlx_less_equal(&ok_raw, try sc.reshape(try sc.astype(sel, .int32), &.{ tc.t, 1, 1, tc.k_top }), qp, s), &ok_raw);
        var lm_raw = mlx.mlx_array_new();
        const lm = try sc.res(mlx.mlx_where(&lm_raw, ok, logits, try sc.scalar(-std.math.inf(f32)), s), &lm_raw);
        var sm_raw = mlx.mlx_array_new();
        const probs = try sc.res(mlx.mlx_softmax_axis(&sm_raw, lm, -1, true, s), &sm_raw);
        const ref_f = try sc.reshape(try sc.matmul(probs, v_sel), &.{ 1, tc.t, tc.hq, tc.d });
        const ref = if (tc.bf16) try sc.astype(ref_f, .bfloat16) else ref_f;

        const gh = try hostF32(a, got, s);
        defer a.free(gh);
        const rh = try hostF32(a, ref, s);
        defer a.free(rh);
        const tol: f32 = if (tc.bf16) 1e-2 else 1e-4;
        try testing.expect(maxAbsDiff(gh, rh) < tol);
    }
}

test "nemochonk kernels: rmsNormGatedPostStrided reads fused in_proj slice without copy" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const H: c_int = 24;
    const Dv: c_int = 64;
    const conv_dim: c_int = 16896;
    const gate_dim: c_int = H * Dv;
    const src_dim: c_int = conv_dim + gate_dim + H + H * 3;

    for ([_]c_int{ 1, 16, 64 }) |T| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const o_buf = try randF32(a, 5001 + @as(u64, @intCast(T)), @intCast(T * H * Dv), 1.5);
        defer a.free(o_buf);
        const all_buf = try randF32(a, 5101 + @as(u64, @intCast(T)), @intCast(T * src_dim), 3.0);
        defer a.free(all_buf);
        const w_buf = try randF32(a, 5201, @intCast(H * Dv), 0.3);
        defer a.free(w_buf);
        for (w_buf) |*x| x.* = 1.0 + x.*;

        const o = try sc.keep(mlx.mlx_array_new_data(o_buf.ptr, &[_]c_int{ 1, T, H, Dv }, 4, .float32));
        const all_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(all_buf.ptr, &[_]c_int{ 1, T, src_dim }, 3, .float32)), .bfloat16);
        const w = try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ 1, 1, H, Dv }, 4, .float32));

        const got = try rmsNormGatedPostStrided(&sc, o, all_bf, conv_dim, w, 1e-5, .bfloat16);
        const gate_slice = try sc.slice(all_bf, 2, conv_dim, conv_dim + gate_dim);
        const ref = try rmsNormGatedPost(&sc, o, gate_slice, w, 1e-5, .bfloat16);

        const gh = try hostF32(a, got, s);
        defer a.free(gh);
        const rh = try hostF32(a, ref, s);
        defer a.free(rh);
        try testing.expect(maxAbsDiff(gh, rh) == 0.0);
    }
}

test "nemochonk GDP: Nano dual-die 2048 chunk spans at least 80 threadgroups" {
    const ultra: device.Device = .{ .gen = 17, .dies = 2 };
    try testing.expect(24 * @divExact(@as(c_int, 64), gdpBlockRows(2048, 24, 64, ultra)) >= 80);
    try testing.expectEqual(32, gdpBlockRows(4096, 24, 64, ultra));
    try testing.expectEqual(32, gdpBlockRows(2048, 24, 64, .{ .gen = 17 }));
}

test "nemochonk CUDA: the activation and residuals pin no full-size intermediates" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    const z = try sc.zeros(&.{ 4, 10, 4096 }, .bfloat16);
    const r = try sc.zeros(&.{ 1, 4, 3, 3072 }, .bfloat16);
    const w = try sc.zeros(&.{ 1, 1, 3, 1 }, .float32);
    const norm = try sc.zeros(&.{3072}, .bfloat16);
    const start = sc.items.items.len;
    const act = try clampedRelu2(&sc, z, 16, .bfloat16);
    const x = try wideReadRms(&sc, r, w, norm, 1e-5);
    const next = try wideWrite(&sc, r, x, w, w);
    try mlx.check(mlx.mlx_array_eval(act));
    try mlx.check(mlx.mlx_array_eval(next));

    // The forward scope keeps each intermediate alive until the next eval boundary.
    for (sc.items.items[start..]) |a| {
        if (a.ctx == act.ctx or a.ctx == x.ctx or a.ctx == next.ctx) continue;
        try testing.expect(mlx.mlx_array_size(a) < mlx.mlx_array_size(x));
    }
}

fn expectSameBits(want: Array, got: Array) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    const n = mlx.mlx_array_size(want);
    switch (mlx.mlx_array_dtype(want)) {
        .bfloat16 => try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(want).?[0..n], mlx.mlx_array_data_bfloat16(got).?[0..n]),
        .float32 => try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(want).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(got).?[0..n])),
        else => unreachable,
    }
}

test "nemochonk CUDA: clamped ReLU squared keeps the clamp and square rounding points" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    const n = 1 << 16;
    const words = try testing.allocator.alloc(u16, n);
    defer testing.allocator.free(words);
    for (words, 0..) |*w, i| w.* = @intCast(i);
    const all = try sc.keep(mlx.mlx_array_new_data(words.ptr, &.{n}, 1, .bfloat16));
    const tail = try randF32(testing.allocator, 42, 3 * 257, 32);
    defer testing.allocator.free(tail);
    const z = try sc.keep(mlx.mlx_array_new_data(tail.ptr, &.{ 1, 3, 257 }, 3, .float32));
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        try expectSameBits(try clampedRelu2Ops(&sc, all, 16, dt), (try fusion.activation(&sc, all, 16, dt)).?);
        try expectSameBits(try clampedRelu2Ops(&sc, z, 7, dt), (try fusion.activation(&sc, z, 7, dt)).?);
    }
}

test "nemochonk CUDA: wide read RMS and write keep the stream order and separate products" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        const zeros: [512]f32 = @splat(-0.0);
        const ones: [512]f32 = @splat(1);
        const r = try sc.keep(mlx.mlx_array_new_data(&zeros, &.{ 1, 1, 1, 512 }, 4, .float32));
        const w = try sc.keep(mlx.mlx_array_new_data(&ones, &.{ 1, 1, 1, 1 }, 4, .float32));
        const norm = try sc.keep(mlx.mlx_array_new_data(&ones, &.{512}, 1, .float32));
        try expectSameBits(try wideReadOps(&sc, r, w, norm, 1e-5), try wideReadRms(&sc, r, w, norm, 1e-5));
    }
    for ([_]c_int{ 1, 4, 33 }) |rows| {
        for ([_]c_int{ 512, 3072, 5632 }) |h| {
            var sc = Scope.init(a, s);
            defer sc.deinit();
            const r_buf = try randF32(a, 123, @intCast(rows * 3 * h), 3);
            defer a.free(r_buf);
            const u_buf = try randF32(a, 456, @intCast(rows * h), 1);
            defer a.free(u_buf);
            const r32 = try sc.keep(mlx.mlx_array_new_data(r_buf.ptr, &.{ 1, rows, 3, h }, 4, .float32));
            const u32_in = try sc.keep(mlx.mlx_array_new_data(u_buf.ptr, &.{ 1, rows, h }, 3, .float32));
            const norm32 = try sc.keep(mlx.mlx_array_new_data(u_buf.ptr, &.{h}, 1, .float32));
            const norm = try sc.astype(norm32, .bfloat16);
            const w = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.31, 0.52, 0.77 }, &.{ 1, 1, 3, 1 }, 4, .float32));
            const ret = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 0.991, 0.985, 0.998 }, &.{ 1, 1, 3, 1 }, 4, .float32));
            for ([_]Array{ try sc.astype(r32, .bfloat16), r32 }) |r| {
                try expectSameBits(try wideReadOps(&sc, r, w, norm, 1e-5), (try fusion.read(&sc, r, w, norm, 1e-5)).?);
                const read32 = try fusion.read(&sc, r, w, norm32, 1e-5);
                if (h <= 4096) {
                    try expectSameBits(try wideReadOps(&sc, r, w, norm32, 1e-5), read32.?);
                } else {
                    try testing.expect(read32 == null);
                    try expectSameBits(try wideReadOps(&sc, r, w, norm32, 1e-5), try wideReadRms(&sc, r, w, norm32, 1e-5));
                }
                for ([_]Array{ try sc.astype(u32_in, .bfloat16), u32_in }) |u| {
                    try expectSameBits(try wideWriteOps(&sc, r, u, ret, w), (try fusion.write(&sc, r, u, ret, w)).?);
                }
            }
        }
    }
}
