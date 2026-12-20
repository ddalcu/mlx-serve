//! GDP (Gated DeltaProduct) Linear Attention (`M` mixer):
//! - Q/K/V/wo_gate/w_decay/w_beta projections
//! - Depthwise causal Conv1d (width 4, FP32 accumulation) + SiLU with `.conv` state `[1, W-1, conv_dim]`
//! - FP32 `g = -exp(A_log) * softplus(decay_logits + dt_bias)` (optional clamp `decay_lower_bound`), `beta = sigmoid(beta_logits)`
//! - FP32 L2-norm Q/K (`eps = 1e-6` on sum of squares) + `1/sqrt(D_k)` Q scale
//! - Fused `K_hh`-step Householder delta-rule recurrence + L2-norm + optional verify capture (`kernels.gdpHouseholder`)
//! - Fused gate-first `RMSNormGated(norm_before_gate=False, silu)` (`kernels.rmsNormGatedPost`) + `o_proj`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;

fn stableSoftplusF32(sc: *Scope, x: Array) !Array {
    const thresh = try sc.scalar(20.0);
    var le_raw = mlx.mlx_array_new();
    const le = try sc.res(mlx.mlx_less_equal(&le_raw, x, thresh, sc.s), &le_raw);
    var clamped_raw = mlx.mlx_array_new();
    const clamped = try sc.res(mlx.mlx_minimum(&clamped_raw, x, thresh, sc.s), &clamped_raw);
    var exp_raw = mlx.mlx_array_new();
    const ex = try sc.res(mlx.mlx_exp(&exp_raw, clamped, sc.s), &exp_raw);
    var log1p_raw = mlx.mlx_array_new();
    const sp = try sc.res(mlx.mlx_log1p(&log1p_raw, ex, sc.s), &log1p_raw);
    var out_raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_where(&out_raw, le, sp, x, sc.s), &out_raw);
}

pub fn gatesF32(sc: *Scope, decay_raw: Array, beta_raw: Array, exp_a: Array, dt_bias: Array, floor: ?f32, h: c_int, khh: c_int) !struct { decay: Array, beta: Array } {
    const decay_f32 = if (mlx.mlx_array_dtype(decay_raw) == .float32) decay_raw else try sc.astype(decay_raw, .float32);
    const u = try sc.add(decay_f32, dt_bias);
    const sp = try stableSoftplusF32(sc, u);
    var log_g = try sc.neg(try sc.mul(exp_a, sp));
    if (floor) |lb| {
        const lb_arr = try sc.scalar(lb);
        var clamp_raw = mlx.mlx_array_new();
        log_g = try sc.res(mlx.mlx_maximum(&clamp_raw, log_g, lb_arr, sc.s), &clamp_raw);
    }
    var g_dec_raw = mlx.mlx_array_new();
    const g_decay = try sc.res(mlx.mlx_exp(&g_dec_raw, log_g, sc.s), &g_dec_raw);

    const beta_f32 = if (mlx.mlx_array_dtype(beta_raw) == .float32) beta_raw else try sc.astype(beta_raw, .float32);
    const beta = try sc.reshape(try sc.sigmoid(beta_f32), &.{ 1, mlx.getShape(decay_raw)[1], h, khh });
    return .{ .decay = g_decay, .beta = beta };
}

pub fn oneLaunch(cfg: *const config.Config, t: c_int, capture: bool, act: mlx.mlx_dtype, projected: mlx.mlx_dtype, quantized: bool) bool {
    return t == 1 and !capture and !quantized and act == .bfloat16 and projected == .bfloat16 and
        cfg.gdp_qk_head_dim == 128 and cfg.gdp_v_head_dim == 64 and cfg.gdp_num_householder == 3 and cfg.gdp_conv_kernel == 4;
}

fn carried(sc: *Scope, ops: *const abi.CacheOps, cache: abi.Handle, layer: u32, kind: abi.StateSlot, shape: []const c_int, dt: mlx.mlx_dtype) !Array {
    const prev = ops.state(cache, layer, kind);
    return if (prev.ctx != null) .{ .ctx = prev.ctx } else sc.zeros(shape, dt);
}

fn decodeRows(sc: *Scope, cfg: *const config.Config, w: *const weights.GdpWeights, projected: Array, ops: *const abi.CacheOps, caches: []const abi.Handle, layer: u32, parts: []Array, conv_shape: [3]c_int, state_shape: [4]c_int) !Array {
    var at: usize = 0;
    var count: usize = 0;
    while (at < caches.len) : (count += 1) {
        const left = caches.len - at;
        const n: usize = if (left >= 4) 4 else if (left >= 2) 2 else 1;
        const group = caches[at..][0..n];
        var conv: [4]Array = undefined;
        var state: [4]Array = undefined;
        for (group, conv[0..n], state[0..n]) |cache, *c, *s| {
            c.* = try carried(sc, ops, cache, layer, .conv, &conv_shape, .bfloat16);
            s.* = try carried(sc, ops, cache, layer, .ssm, &state_shape, .float32);
        }
        const rows = if (n == caches.len) projected else try sc.slice(projected, 1, @intCast(at), @intCast(at + n));
        const out = try kernels.gdpDecode(sc, rows, conv[0..n], state[0..n], .{
            .conv_w = w.conv_w_f32,
            .exp_a = w.exp_a,
            .dt_bias = w.dt_bias,
            .o_norm = w.o_norm_f32,
            .floor = cfg.gdp_decay_lower_bound,
            .eps = cfg.rms_norm_eps,
        });
        for (group, out.conv[0..n], out.state[0..n]) |cache, c, s| {
            if (!ops.set_state(cache, layer, .conv, .{ .ctx = c.ctx }).isOk()) return error.CacheOpFailed;
            if (!ops.set_state(cache, layer, .ssm, .{ .ctx = s.ctx }).isOk()) return error.CacheOpFailed;
        }
        parts[count] = out.flat;
        at += n;
    }
    return if (count == 1) parts[0] else sc.concat(parts[0..count], 1);
}

/// Forward one GDP linear-attention layer with independent per-slot states and joined projections.
/// When `capture_verify` is true (`Mode.verify`), also records `.conv_input` (`[1, W-1+T, conv_dim]`)
/// and `.state_seq` (`[T, 1, Hv, Dv, Dk]`) for zero-reforward speculative rollback on partial accept.
pub fn forward(
    sc: *Scope,
    cfg: *const config.Config,
    w: *const weights.GdpWeights,
    input: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    capture_verify: bool,
    parts: []Array,
) !Array {
    const sh = mlx.getShape(input);
    const t = sh[1];
    const total = sh[0] * t;

    const act_dt = mlx.mlx_array_dtype(input);
    const h: c_int = @intCast(cfg.gdp_num_heads);
    const dk: c_int = @intCast(cfg.gdp_qk_head_dim);
    const dv: c_int = @intCast(cfg.gdp_v_head_dim);
    const khh: c_int = @intCast(cfg.gdp_num_householder);
    const k_w: c_int = @intCast(cfg.gdp_conv_kernel);
    const q_dim = h * dk;
    const k_dim = h * khh * dk;
    const v_dim = h * khh * dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const gate_dim = h * dv;

    // 1. Projections (single fused matmul + zero-copy strided slices when dense, else 6-way fallback).
    var qkv_src: Array = undefined;
    var gate_src: Array = undefined;
    var gate_col_offset: c_int = 0;
    var decay_raw: Array = undefined;
    var beta_raw: Array = undefined;
    if (w.in_proj.w.ctx != null) {
        const projected = try w.in_proj.forward(sc, input);
        const all = if (caches.len == 1) projected else try sc.reshape(projected, &.{ 1, total, -1 });
        if (kernels.useMetal(sc.s) and oneLaunch(cfg, t, capture_verify, act_dt, mlx.mlx_array_dtype(all), w.in_proj.s.ctx != null)) {
            const flat = try decodeRows(sc, cfg, w, all, ops, caches, layer, parts, .{ 1, k_w - 1, conv_dim }, .{ 1, h, dv, dk });
            return w.wo.forward(sc, if (caches.len == 1) flat else try sc.reshape(flat, &.{ sh[0], t, gate_dim }));
        }
        qkv_src = all;
        gate_src = all;
        gate_col_offset = conv_dim;
        var db_src = all;
        var db_off: c_int = conv_dim + gate_dim;
        if (w.decay_beta.w.ctx != null) {
            const db = try w.decay_beta.forward(sc, input);
            db_src = if (caches.len == 1) db else try sc.reshape(db, &.{ 1, total, -1 });
            db_off = 0;
        }
        decay_raw = try sc.slice(db_src, 2, db_off, db_off + h);
        beta_raw = try sc.slice(db_src, 2, db_off + h, db_off + h + h * khh);
    } else {
        const x = if (caches.len == 1) input else try sc.reshape(input, &.{ 1, total, sh[2] });
        const q_raw = try w.wq.forward(sc, x);
        const k_raw = try w.wk.forward(sc, x);
        const v_raw = try w.wv.forward(sc, x);
        qkv_src = try sc.concat(&.{ q_raw, k_raw, v_raw }, 2);
        gate_src = try w.wo_gate.forward(sc, x);
        decay_raw = try w.w_decay.forward(sc, x);
        beta_raw = try w.w_beta.forward(sc, x);
    }

    // 2. Gates (`g`, `beta`) in FP32 (`w.exp_a` precomputed at load).
    const gates = try gatesF32(sc, decay_raw, beta_raw, w.exp_a, w.dt_bias, cfg.gdp_decay_lower_bound, h, khh);

    // 3. Depthwise causal Conv1d + SiLU + L2-norm + K_hh Householder recurrence.
    for (caches, 0..) |cache, i| {
        const start = @as(c_int, @intCast(i)) * t;
        const qkv_row = if (caches.len == 1) qkv_src else try sc.slice(qkv_src, 1, start, start + t);
        const g_row = if (caches.len == 1) gates.decay else try sc.slice(gates.decay, 1, start, start + t);
        const beta_row = if (caches.len == 1) gates.beta else try sc.slice(gates.beta, 1, start, start + t);
        const prev_conv = try carried(sc, ops, cache, layer, .conv, &.{ 1, k_w - 1, conv_dim }, act_dt);
        const state_in = try carried(sc, ops, cache, layer, .ssm, &.{ 1, h, dv, dk }, .float32);

        const rec: kernels.GdpResult = if (!capture_verify) blk: {
            // Fused zero-copy Conv1d+SiLU+L2Norm (reads `qkv_row` strided; skips concat / 3x FP32 buffers)
            // + pre-normalized recurrence (blocked-SRAM prefill for T >= 16, fast decode for T < 16).
            const conv = try kernels.gdpConvSiluL2(sc, prev_conv, qkv_row, w.conv_w_f32, h, dk, dv, khh);
            if (!ops.set_state(cache, layer, .conv, .{ .ctx = conv.new_conv.ctx }).isOk()) return error.CacheOpFailed;
            break :blk try kernels.gdpHouseholderPrefill(sc, conv.q_hat, conv.k_hat, conv.v_act, g_row, beta_row, state_in);
        } else blk: {
            // Verify path (`Mode.verify`): also records `.conv_input` and `.state_seq` for partial-accept rollback.
            const qkv = if (w.in_proj.w.ctx != null) try sc.slice(qkv_row, 2, 0, conv_dim) else qkv_row;
            const conv_in = try sc.concat(&.{ prev_conv, qkv }, 1);
            const new_conv = try sc.slice(conv_in, 1, t, t + k_w - 1);
            if (!ops.set_state(cache, layer, .conv, .{ .ctx = new_conv.ctx }).isOk()) return error.CacheOpFailed;
            if (!ops.set_state(cache, layer, .conv_input, .{ .ctx = conv_in.ctx }).isOk()) return error.CacheOpFailed;

            const conv_in_f32 = if (mlx.mlx_array_dtype(conv_in) == .float32) conv_in else try sc.astype(conv_in, .float32);
            var conv_raw = mlx.mlx_array_new();
            const conv_y = try sc.res(mlx.mlx_conv1d(&conv_raw, conv_in_f32, w.conv_w_f32, 1, 0, 1, conv_dim, sc.s), &conv_raw);
            const conv_act = try sc.silu(conv_y);

            const q_c = try sc.reshape(try sc.slice(conv_act, 2, 0, q_dim), &.{ 1, t, h, dk });
            const k_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim, q_dim + k_dim), &.{ 1, t, h, khh, dk });
            const v_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim + k_dim, conv_dim), &.{ 1, t, h, khh, dv });
            break :blk try kernels.gdpHouseholder(sc, q_c, k_c, v_c, g_row, beta_row, state_in, true);
        };
        if (!ops.set_state(cache, layer, .ssm, .{ .ctx = rec.state.ctx }).isOk()) return error.CacheOpFailed;
        if (capture_verify) {
            if (!ops.set_state(cache, layer, .state_seq, .{ .ctx = rec.state_seq.ctx }).isOk()) return error.CacheOpFailed;
        }

        parts[i] = rec.y;
    }
    const y = if (caches.len == 1) parts[0] else try sc.concat(parts, 1);

    // 4. Fused strided gate-first RMSNormGated(norm_before_gate=False, silu) -> flat `[1, T, H*Dv]` -> `wo`.
    const flat = try kernels.rmsNormGatedPostStrided(sc, y, gate_src, gate_col_offset, w.o_norm_f32, cfg.rms_norm_eps, act_dt);
    return w.wo.forward(sc, if (caches.len == 1) flat else try sc.reshape(flat, &.{ sh[0], t, gate_dim }));
}
