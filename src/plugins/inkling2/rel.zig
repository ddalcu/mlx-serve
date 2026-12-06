//! Inkling's relative-logit bias, its mask and its log-scaling, shared by inkling2's layers and fused kernels.
//! Reference: inkling_mlx/attention.py.

const mlx = @import("../../mlx/ffi.zig");

/// Hidden-state-conditioned relative position bias (`InklingRelativeLogits`):
/// rel_states [B, Lq, H, d_rel] × proj [d_rel, extent] → per-distance bias,
/// gathered per (q, kv) pair as bias[b,h,i,j] = profile[clip(qpos_i - kvpos_j)]
/// and zeroed outside 0 <= distance < extent. `kv_start` = the absolute
/// position of the view's first key (non-zero when a sliding-layer decode
/// reads the last-window KV view). Returns [B, H, Lq, kv_len] f32.
pub fn inklingRelBias(s: mlx.mlx_stream, rel_states: mlx.mlx_array, proj: mlx.mlx_array, q_start: i64, kv_len: c_int, kv_start: c_int) !mlx.mlx_array {
    const rs_shape = mlx.getShape(rel_states); // [B, Lq, H, d_rel]
    const batch = rs_shape[0];
    const lq = rs_shape[1];
    const heads = rs_shape[2];
    const extent = mlx.getShape(proj)[1];

    var rs32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rs32);
    try mlx.check(mlx.mlx_astype(&rs32, rel_states, .float32, s));
    var proj32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(proj32);
    try mlx.check(mlx.mlx_astype(&proj32, proj, .float32, s));

    // [B, Lq, H, extent] → [B, H, Lq, extent]
    var rel_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rel_logits);
    try mlx.check(mlx.mlx_matmul(&rel_logits, rs32, proj32, s));
    var rel_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rel_t);
    try mlx.check(mlx.mlx_transpose_axes(&rel_t, rel_logits, &[_]c_int{ 0, 2, 1, 3 }, 4, s));

    // distance[i, j] = (q_start + i) - j, [Lq, kv_len] int32
    var q_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_pos);
    try mlx.check(mlx.mlx_arange(&q_pos, @floatFromInt(q_start), @floatFromInt(q_start + lq), 1, .int32, s));
    var q_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_col);
    try mlx.check(mlx.mlx_reshape(&q_col, q_pos, &[_]c_int{ lq, 1 }, 2, s));
    var kv_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv_pos);
    try mlx.check(mlx.mlx_arange(&kv_pos, @floatFromInt(kv_start), @floatFromInt(kv_start + kv_len), 1, .int32, s));
    var distance = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(distance);
    try mlx.check(mlx.mlx_subtract(&distance, q_col, kv_pos, s));

    // gather = clip(distance, 0, extent-1), broadcast [B, H, Lq, kv_len]
    const zero_i = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero_i);
    const max_i = mlx.mlx_array_new_int(extent - 1);
    defer _ = mlx.mlx_array_free(max_i);
    var lo = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lo);
    try mlx.check(mlx.mlx_maximum(&lo, distance, zero_i, s));
    var gather = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather);
    try mlx.check(mlx.mlx_minimum(&gather, lo, max_i, s));
    var gather4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather4);
    try mlx.check(mlx.mlx_reshape(&gather4, gather, &[_]c_int{ 1, 1, lq, kv_len }, 4, s));
    var gather_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather_b);
    try mlx.check(mlx.mlx_broadcast_to(&gather_b, gather4, &[_]c_int{ batch, heads, lq, kv_len }, 4, s));

    var bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_take_along_axis(&bias, rel_t, gather_b, 3, s));

    // valid = 0 <= distance < extent (per the reference, additive-zero outside)
    var ge0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ge0);
    try mlx.check(mlx.mlx_greater_equal(&ge0, distance, zero_i, s));
    const ext_i = mlx.mlx_array_new_int(extent);
    defer _ = mlx.mlx_array_free(ext_i);
    var lt_ext = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lt_ext);
    try mlx.check(mlx.mlx_less(&lt_ext, distance, ext_i, s));
    var valid = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid);
    try mlx.check(mlx.mlx_logical_and(&valid, ge0, lt_ext, s));
    var valid4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(valid4);
    try mlx.check(mlx.mlx_reshape(&valid4, valid, &[_]c_int{ 1, 1, lq, kv_len }, 4, s));

    const zero_f = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, valid4, bias, zero_f, s));
    return out;
}

/// Fold the causal (or sliding-window) constraint into the rel bias as ONE
/// additive mask: where allowed, the bias; elsewhere -1e30 (the reference's
/// NEG_INF — built with where, never indicator × -inf). Returns f32
/// [.., Lq, kv_len] broadcastable against the bias shape.
pub fn inklingCombineMask(s: mlx.mlx_stream, bias: mlx.mlx_array, q_start: c_int, kv_len: c_int, kv_start: c_int, window: ?c_int) !mlx.mlx_array {
    const b_shape = mlx.getShape(bias); // [B, H, Lq, kv_len]
    const lq = b_shape[2];
    var q_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_pos);
    try mlx.check(mlx.mlx_arange(&q_pos, @floatFromInt(q_start), @floatFromInt(q_start + lq), 1, .int32, s));
    var q_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_col);
    try mlx.check(mlx.mlx_reshape(&q_col, q_pos, &[_]c_int{ lq, 1 }, 2, s));
    var kv_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kv_pos);
    try mlx.check(mlx.mlx_arange(&kv_pos, @floatFromInt(kv_start), @floatFromInt(kv_start + kv_len), 1, .int32, s));
    var distance = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(distance);
    try mlx.check(mlx.mlx_subtract(&distance, q_col, kv_pos, s));

    const zero_i = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero_i);
    var allowed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed);
    try mlx.check(mlx.mlx_greater_equal(&allowed, distance, zero_i, s));
    if (window) |w| {
        const w_i = mlx.mlx_array_new_int(w);
        defer _ = mlx.mlx_array_free(w_i);
        var in_win = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(in_win);
        try mlx.check(mlx.mlx_less(&in_win, distance, w_i, s));
        var both = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_logical_and(&both, allowed, in_win, s));
        _ = mlx.mlx_array_free(allowed);
        allowed = both;
    }
    var allowed4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed4);
    try mlx.check(mlx.mlx_reshape(&allowed4, allowed, &[_]c_int{ 1, 1, lq, kv_len }, 4, s));

    const neg_inf = mlx.mlx_array_new_float(-1e30);
    defer _ = mlx.mlx_array_free(neg_inf);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, allowed4, bias, neg_inf, s));
    return out;
}

/// Per-query log-scaling factor for global layers past the floor:
/// tau_i = 1 + alpha·ln(max((q_start + i + 1)/n_floor, 1)), f32 [1,1,Lq,1].
pub fn inklingLogScaleTau(s: mlx.mlx_stream, q_start: c_int, lq: c_int, n_floor: u32, alpha: f32) !mlx.mlx_array {
    var eff_n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eff_n);
    try mlx.check(mlx.mlx_arange(&eff_n, @floatFromInt(q_start + 1), @floatFromInt(q_start + lq + 1), 1, .float32, s));
    const floor_f = mlx.mlx_array_new_float(@floatFromInt(n_floor));
    defer _ = mlx.mlx_array_free(floor_f);
    var ratio = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ratio);
    try mlx.check(mlx.mlx_divide(&ratio, eff_n, floor_f, s));
    const one_f = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one_f);
    var clamped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clamped);
    try mlx.check(mlx.mlx_maximum(&clamped, ratio, one_f, s));
    var logv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logv);
    try mlx.check(mlx.mlx_log(&logv, clamped, s));
    const alpha_f = mlx.mlx_array_new_float(alpha);
    defer _ = mlx.mlx_array_free(alpha_f);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, logv, alpha_f, s));
    var tau_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tau_flat);
    try mlx.check(mlx.mlx_add(&tau_flat, scaled, one_f, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, tau_flat, &[_]c_int{ 1, 1, lq, 1 }, 4, s));
    return out;
}
