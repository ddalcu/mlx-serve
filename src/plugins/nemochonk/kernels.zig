//! Fused Apple Silicon Metal kernels for NemoChonk (`mistral_large5`):
//! - `gdpHouseholder`: single-dispatch L2-norm + K_hh Householder delta-rule recurrence + optional verify `state_seq` capture
//! - `wideReadRms` / `wideWrite`: fused FP32 wide-residual stream readout + RMSNorm and stream write
//! - `clampedRelu2` / `rmsNormGatedPost`: fused Clamped-ReLU² and gate-first per-head RMSNormGated
//! - `lmHeadBf16F32`: BF16-weight -> FP32-logits GEMV / small-GEMM directly on row-major `[V, K]` BF16 weights.
//!
//! Every entry point dispatches its Metal kernel on Apple Silicon GPU streams when geometry qualifies, and
//! falls back to exact MLX ops on non-Metal / CPU streams or unaligned shapes.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;

const Array = mlx.mlx_array;

pub const GdpResult = struct {
    /// Output `[1, T, H, Dv]` float32.
    y: Array,
    /// Final state `[1, H, Dv, Dk]` float32.
    state: Array,
    /// Per-token post-Householder states `[T, 1, H, Dv, Dk]` float32 when `capture_seq == true`, else `.{}`.
    state_seq: Array = .{},
};

fn useMetal(s: mlx.mlx_stream) bool {
    return mlx.metalKernelsAvailable() and mlx.streamIsGpu(s);
}

fn compileKernel(
    comptime name: [*:0]const u8,
    comptime input_names: []const [*:0]const u8,
    comptime output_names: []const [*:0]const u8,
    comptime source: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(input_names.ptr, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(output_names.ptr, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

// ── 1. Fused GDP Householder Recurrence ──

fn gdpHouseholderSource(comptime capture_seq: bool) [:0]const u8 {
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

// ── 2. Fused Wide Residual Readout+RMSNorm and Write ──

const WIDE_READ_RMS_SOURCE: [:0]const u8 =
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
    const r_dt = mlx.mlx_array_dtype(r_streams);
    const out_dt = mlx.mlx_array_dtype(norm_w);

    if (useMetal(sc.s) and s_cnt >= 1 and s_cnt <= 16 and h >= 1 and h <= 16384 and b * t > 0) {
        const tg: c_int = if (h <= 128) 32 else if (h <= 512) 128 else if (h <= 4096) 256 else 512;
        const kern = try getWideReadRmsKernel();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        const out_shape = [_]c_int{ b, t, h };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, b * t, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OutT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", s_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", tg));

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

    const r_f32 = if (r_dt == .float32) r_streams else try sc.astype(r_streams, .float32);
    const weighted = try sc.mul(r_f32, w_r);
    var summed = mlx.mlx_array_new();
    const mix = try sc.res(mlx.mlx_sum_axis(&summed, weighted, 2, false, sc.s), &summed);
    const cast = if (mlx.mlx_array_dtype(mix) == out_dt) mix else try sc.astype(mix, out_dt);
    return sc.rms(cast, norm_w, eps);
}

const WIDE_WRITE_SOURCE: [:0]const u8 =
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
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, 4, r_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, b * t, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "RT", r_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", s_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));

        const ins = [_]Array{ r_streams, u, ret, w_w };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    const r_f32 = if (r_dt == .float32) r_streams else try sc.astype(r_streams, .float32);
    const u_f32 = if (mlx.mlx_array_dtype(u) == .float32) u else try sc.astype(u, .float32);
    var u_exp_raw = mlx.mlx_array_new();
    const u_exp = try sc.res(mlx.mlx_expand_dims(&u_exp_raw, u_f32, 2, sc.s), &u_exp_raw);
    const next_f32 = try sc.add(try sc.mul(r_f32, ret), try sc.mul(u_exp, w_w));
    return if (r_dt == .float32) next_f32 else sc.astype(next_f32, r_dt);
}

// ── 3. Fused Clamped-ReLU² and Gate-First RMSNormGated ──

const CLAMPED_RELU2_SOURCE: [:0]const u8 =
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
    \\    const float c = C * metal::precise::tanh(v * inv_C);
    \\    y = c * c;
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

/// Fused `relu(C * tanh(z.f32 / C))^2` cast to `out_dt` in one Metal dispatch (any tensor shape).
pub fn clampedRelu2(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    const sh = mlx.getShape(z);
    var total_i64: i64 = 1;
    for (sh) |d| total_i64 *= @as(i64, d);

    if (useMetal(sc.s) and total_i64 > 0 and total_i64 <= std.math.maxInt(c_int) and clamp_scale > 0.0) {
        const n: c_int = @intCast(total_i64);
        const n_vec: c_int = @divTrunc(n + 3, 4);
        const tg: c_int = 256;
        const gx: c_int = @divTrunc(n_vec + tg - 1, tg) * tg;

        const kern = try getClampedRelu2Kernel();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OutT", out_dt));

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

    const zf = if (mlx.mlx_array_dtype(z) == .float32) z else try sc.astype(z, .float32);
    const scaled = try sc.mulS(zf, 1.0 / clamp_scale);
    const clamped = try sc.mulS(try sc.tanh(scaled), clamp_scale);
    const pos = try sc.relu(clamped);
    const sq = try sc.mul(pos, pos);
    return if (out_dt == .float32) sq else sc.astype(sq, out_dt);
}

const RMS_NORM_GATED_POST_SOURCE: [:0]const u8 =
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint t = thread_position_in_grid.y;
    \\const uint h = thread_position_in_grid.z;
    \\constexpr int N = (Dv + 31) / 32;
    \\const size_t base = (size_t(t) * size_t(H) + size_t(h)) * size_t(Dv);
    \\const size_t w_base = (PER_HEAD_W != 0) ? (size_t(h) * size_t(Dv)) : 0;
    \\float zv[N];
    \\float sumsq = 0.0f;
    \\for (int i = 0; i < N; ++i) {
    \\  const uint d = lane + uint(i) * 32;
    \\  if (d < uint(Dv)) {
    \\    const float gv = float(gate[base + d]);
    \\    const float e = metal::exp(-metal::abs(gv));
    \\    const float sig = (gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    \\    const float z = float(o_f32[base + d]) * (gv * sig);
    \\    zv[i] = z;
    \\    sumsq = fma(z, z, sumsq);
    \\  }
    \\}
    \\const float inv = metal::precise::rsqrt(simd_sum(sumsq) / float(Dv) + eps);
    \\for (int i = 0; i < N; ++i) {
    \\  const uint d = lane + uint(i) * 32;
    \\  if (d < uint(Dv)) {
    \\    out[base + d] = OutT(zv[i] * inv * float(weight[w_base + d]));
    \\  }
    \\}
;

fn getRmsNormGatedPostKernel() !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "o_f32", "gate", "weight", "eps" };
    const out_names = [_][*:0]const u8{"out"};
    const k = try compileKernel("nemochonk_rms_norm_gated_post", &in_names, &out_names, RMS_NORM_GATED_POST_SOURCE);
    Cache.kernel = k;
    return k;
}

/// Fused gate-first `RMSNormGated(norm_before_gate=False, silu)`:
/// `z = o_f32 * silu(gate.f32)`, per-head `RMSNorm(z, weight, eps)`, cast to `out_dt`.
/// Inputs: `o_f32` `[1, T, H, Dv]` f32, `gate` `[1, T, H * Dv]` or `[1, T, H, Dv]` (bf16/f32),
/// `weight` `[1, 1, H, Dv]` / `[H * Dv]` (per-head) or `[Dv]` (shared).
/// Returns flat `[1, T, H * Dv]` in `out_dt`.
pub fn rmsNormGatedPost(sc: *Scope, o_f32: Array, gate: Array, weight: Array, eps: f32, out_dt: mlx.mlx_dtype) !Array {
    const osh = mlx.getShape(o_f32); // [1, T, H, Dv]
    const t = osh[1];
    const h = osh[2];
    const dv = osh[3];
    const w_size = mlx.mlx_array_size(weight);
    const per_head_w: bool = (w_size == @as(usize, @intCast(h)) * @as(usize, @intCast(dv)));

    if (useMetal(sc.s) and t > 0 and h > 0 and dv > 0 and dv <= 1024 and (per_head_w or w_size == @as(usize, @intCast(dv)))) {
        const kern = try getRmsNormGatedPostKernel();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

        const out_shape = [_]c_int{ 1, t, h * dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, t, h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OutT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Dv", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PER_HEAD_W", if (per_head_w) 1 else 0));

        const eps_arr = try sc.keep(mlx.mlx_array_new_float(eps));
        const ins = [_]Array{ o_f32, gate, weight, eps_arr };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var raw = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&raw, ov, 0), &raw);
    }

    const gate_f32 = try sc.reshape(
        if (mlx.mlx_array_dtype(gate) == .float32) gate else try sc.astype(gate, .float32),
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

// ── 4. Fused BF16-Weight -> FP32-Logits LM Head ──

const LM_HEAD_BF16_F32_SOURCE: [:0]const u8 =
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

fn lmHeadSmallMetal(sc: *Scope, x: Array, w: Array, m: c_int, v: c_int, k: c_int) !Array {
    const x_dt = mlx.mlx_array_dtype(x);
    const kern = try getLmHeadKernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);

    const out_shape = [_]c_int{ m, v };
    const gy: c_int = @divTrunc(v + 15, 16);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", x_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", m));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));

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
/// Uses the Metal kernel for `M in 1..8` (and chunks `M in 9..64` in slices of 8); falls back cleanly to
/// chunked FP32 matmul for larger `M` or non-Metal / non-BF16 weights.
pub fn lmHeadBf16F32(sc: *Scope, x: Array, w: Array) !Array {
    const xsh = mlx.getShape(x); // [M, K]
    const wsh = mlx.getShape(w); // [V, K]
    const m = xsh[0];
    const k = xsh[1];
    const v = wsh[0];

    if (useMetal(sc.s) and mlx.mlx_array_dtype(w) == .bfloat16 and k >= 4 and @rem(k, 4) == 0 and m > 0 and v > 0) {
        if (m <= 8) return lmHeadSmallMetal(sc, x, w, m, v, k);
        if (m <= 64) {
            const n_chunks: usize = @intCast(@divTrunc(m + 7, 8));
            const parts = try sc.a.alloc(Array, n_chunks);
            defer sc.a.free(parts);
            var row: c_int = 0;
            var ci: usize = 0;
            while (row < m) : (ci += 1) {
                const end = @min(row + 8, m);
                const xm = try sc.slice(x, 0, row, end);
                parts[ci] = try lmHeadSmallMetal(sc, xm, w, end - row, v, k);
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
            const ref = try gdpHouseholderOps(&sc, q, k, v, g, beta, state_in, cap);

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

test "nemochonk kernels: clampedRelu2 and rmsNormGatedPost match exact reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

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
        const ref_bf = try sc.astype(ref_f32, .bfloat16);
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

test "nemochonk kernels: lmHeadBf16F32 matches exact FP32 matmul across M=1,4,8,12 and odd V" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const K: c_int = 3072;

    for ([_]struct { m: c_int, v: c_int }{
        .{ .m = 1, .v = 4096 },
        .{ .m = 4, .v = 4096 },
        .{ .m = 8, .v = 257 },
        .{ .m = 12, .v = 513 },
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
