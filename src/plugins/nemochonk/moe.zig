//! NemoChonk Dense Clamped-ReLU² FFN (`-`) and Shortcut Latent MoE (`E`):
//! - `clamped_relu2(z, C=16.0) = relu(C * tanh(z / C))^2` (FP32 compute, cast to act_dtype)
//! - Dense FFN: `w2(clamped_relu2(w1(x)))`
//! - Shortcut Latent MoE:
//!   - Shared expert reads post-mixer `ffn_in`
//!   - FP32 router reads pre-mixer `shortcut_in`: `scores = sigmoid(logits)`, top-k selected on `scores + bias` (Nano `.score`)
//!     or `logits + bias` (Flash `.logit`), weights ALWAYS from unbiased `sigmoid(logits)` normalized * `routed_scale`
//!   - `routed_expert_down_proj(shortcut_in)` -> 512 non-gated `clamped_relu2` MXFP4/MLX/dense experts -> weighted sum ->
//!     `RMSNorm(routed_expert_norm)` -> `routed_expert_up_proj`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const gatherExpertMm = @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm;
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;

/// Widest token window using unsorted in-place `gatherExpertMm`; wider prefills sort by expert id.
pub const UNSORTED_MAX_TOKENS = 8;

/// `relu(C * tanh(z.float() / C))^2`, cast to `out_dt`.
pub fn clampedRelu2(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    return kernels.clampedRelu2(sc, z, clamp_scale, out_dt);
}

/// Non-gated 2-layer Clamped-ReLU² FFN: `w2(clamped_relu2(w1(x), C))`.
pub fn forwardDense(sc: *Scope, w: *const weights.DenseFfnWeights, x: Array, clamp_scale: f32) !Array {
    const h = try w.w1.forward(sc, x);
    const act = try clampedRelu2(sc, h, clamp_scale, mlx.mlx_array_dtype(x));
    return w.w2.forward(sc, act);
}

fn gatherBank(sc: *Scope, x: Array, bank: *const weights.ExpertBank, rhs_idx: Array, sorted: bool) !Array {
    if (!sorted and bank.mode == .mxfp4 and bank.bits == 4 and bank.group_size == 32) {
        if (try kernels.mxUp(sc, x, bank.w, bank.s, rhs_idx)) |out| return out;
    }
    var out = mlx.mlx_array_new();
    gatherExpertMm(&out, x, bank.w, bank.s, bank.b, .{}, rhs_idx, bank.bits, bank.group_size, bank.mode, sorted, sc.s) catch |e| {
        _ = mlx.mlx_array_free(out);
        return e;
    };
    return sc.keep(out);
}

/// Group-limited selection masking on `[N, E]` keys when `n_group > 1` and `topk_group < n_group`.
fn applyGroupLimit(sc: *Scope, keys: Array, n_tok: c_int, n_exp: c_int, n_group: c_int, topk_group: c_int) !Array {
    const per_g = @divExact(n_exp, n_group);
    const grouped = try sc.reshape(keys, &.{ n_tok, n_group, per_g });
    var gmax_raw = mlx.mlx_array_new();
    const g_score = try sc.res(mlx.mlx_max_axis(&gmax_raw, grouped, -1, false, sc.s), &gmax_raw); // [N, G]
    const neg_gs = try sc.neg(g_score);
    var gp_raw = mlx.mlx_array_new();
    const gp = try sc.res(mlx.mlx_argpartition_axis(&gp_raw, neg_gs, topk_group - 1, -1, sc.s), &gp_raw);
    const drop_g = try sc.slice(gp, 1, topk_group, n_group); // [N, G - topk_group]
    // Build [N, G] mask: compare group indices against kept groups.
    const keep_g = try sc.slice(gp, 1, 0, topk_group); // [N, topk_group]
    _ = drop_g;
    var gr_raw = mlx.mlx_array_new();
    const g_ids = try sc.reshape(
        try sc.res(mlx.mlx_arange(&gr_raw, 0.0, @floatFromInt(n_group), 1.0, .uint32, sc.s), &gr_raw),
        &.{ 1, n_group, 1 },
    );
    const keep_3d = try sc.reshape(keep_g, &.{ n_tok, 1, topk_group });
    var eq_raw = mlx.mlx_array_new();
    const eq = try sc.res(mlx.mlx_equal(&eq_raw, g_ids, keep_3d, sc.s), &eq_raw); // [N, G, topk_group]
    const eq_i = try sc.astype(eq, .int32);
    var sum_raw = mlx.mlx_array_new();
    const sum_kept = try sc.res(mlx.mlx_sum_axis(&sum_raw, eq_i, -1, true, sc.s), &sum_raw); // [N, G, 1]
    const zero_i = try sc.keep(mlx.mlx_array_new_int(0));
    var any_raw = mlx.mlx_array_new();
    const kept = try sc.res(mlx.mlx_greater(&any_raw, sum_kept, zero_i, sc.s), &any_raw); // [N, G, 1] bool
    const neg_inf = try sc.scalar(-std.math.inf(f32));
    var masked_raw = mlx.mlx_array_new();
    const masked = try sc.res(mlx.mlx_where(&masked_raw, kept, grouped, neg_inf, sc.s), &masked_raw);
    return sc.reshape(masked, &.{ n_tok, n_exp });
}

const Routes = struct { ids: Array, weights: Array };

fn route(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, s_flat: Array) !Routes {
    const n_tok = mlx.getShape(s_flat)[0];
    const n_exp: c_int = @intCast(cfg.num_experts);
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const s_f32 = if (mlx.mlx_array_dtype(s_flat) == .float32) s_flat else try sc.astype(s_flat, .float32);
    const logits = try sc.matmul(s_f32, w.gate_f32_t);
    if (n_tok <= 4 and n_exp == 512 and k == 10 and cfg.n_group == 1 and cfg.router_bias_space == .score and
        cfg.use_load_balancing_bias and @import("../../mlx/device.zig").naxAvailable())
    {
        // Nano clamps the normalization denominator, while the shared router adds epsilon.
        if (try @import("../../sdk/blocks/moe/router_kernel.zig").moeRouterTopK(sc.s, logits, w.router_biases, k, .sigmoid_bias, false, 1, .float32, 1, 1, null)) |r| {
            const ids = sc.keep(r.inds) catch |err| {
                _ = mlx.mlx_array_free(r.norm_scores);
                return err;
            };
            return normalize(sc, cfg, ids, try sc.keep(r.norm_scores));
        }
    }
    const scores = try sc.sigmoid(logits); // [N, E] f32

    var keys = switch (cfg.router_bias_space) {
        .score => scores,
        .logit => logits,
    };
    if (cfg.use_load_balancing_bias and w.router_biases.ctx != null) {
        keys = try sc.add(keys, w.router_biases);
    }
    if (cfg.n_group > 1 and cfg.topk_group < cfg.n_group) {
        keys = try applyGroupLimit(sc, keys, n_tok, n_exp, @intCast(cfg.n_group), @intCast(cfg.topk_group));
    }

    const neg_keys = try sc.neg(keys);
    var part_raw = mlx.mlx_array_new();
    const part = try sc.res(mlx.mlx_argpartition_axis(&part_raw, neg_keys, k - 1, -1, sc.s), &part_raw);
    const topk_ids = try sc.slice(part, 1, 0, k); // [N, K] uint32

    // Weights ALWAYS come from unbiased `sigmoid(logits)`.
    var tw_raw = mlx.mlx_array_new();
    const topk_w = try sc.res(mlx.mlx_take_along_axis(&tw_raw, scores, topk_ids, -1, sc.s), &tw_raw);
    return normalize(sc, cfg, topk_ids, topk_w);
}

fn normalize(sc: *Scope, cfg: *const config.Config, topk_ids: Array, raw: Array) !Routes {
    var topk_w = raw;
    if (cfg.norm_topk_prob) {
        var sum_raw = mlx.mlx_array_new();
        const w_sum = try sc.res(mlx.mlx_sum_axis(&sum_raw, topk_w, -1, true, sc.s), &sum_raw);
        const eps = try sc.scalar(1e-20);
        var den_raw = mlx.mlx_array_new();
        const denom = try sc.res(mlx.mlx_maximum(&den_raw, w_sum, eps, sc.s), &den_raw);
        topk_w = try sc.div(topk_w, denom);
    }
    if (cfg.routed_scaling_factor != 1.0) {
        topk_w = try sc.mulS(topk_w, cfg.routed_scaling_factor);
    }
    return .{ .ids = topk_ids, .weights = topk_w };
}

/// Forward one Shortcut Latent MoE sublayer:
/// - `shortcut_in` `[B, T, H]`: pre-mixer residual readout + `shortcut_moe_pre_norm` (feeds router + routed experts)
/// - `ffn_in` `[B, T, H]`: post-mixer residual readout + `ffn_norm` (feeds shared expert).
pub fn forwardMoe(
    sc: *Scope,
    cfg: *const config.Config,
    w: *const weights.MoeWeights,
    shortcut_in: Array,
    ffn_in: Array,
) !Array {
    const sh = mlx.getShape(shortcut_in);
    const b: c_int = sh[0];
    const t: c_int = sh[1];
    const h: c_int = sh[2];
    const n_tok: c_int = b * t;
    const act_dt = mlx.mlx_array_dtype(ffn_in);
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const latent: c_int = @intCast(cfg.moe_latent_size);

    // 1. Shared expert on post-mixer `ffn_in`.
    const shared_out: ?Array = if (w.shared) |*shw|
        try forwardDense(sc, shw, ffn_in, cfg.activation_tanh_clamp_scale)
    else
        null;

    // 2. FP32 router on pre-mixer `shortcut_in`.
    const s_flat = try sc.reshape(shortcut_in, &.{ n_tok, h });
    // Keep the router dot and normalization reductions identical to single-slot decode.
    const routed = if (b == 1) try route(sc, cfg, w, s_flat) else blk: {
        var ids: [UNSORTED_MAX_TOKENS]Array = undefined;
        var probs: [ids.len]Array = undefined;
        const n: usize = @intCast(b);
        for (0..n) |i| {
            const start = @as(c_int, @intCast(i)) * t;
            const r = try route(sc, cfg, w, try sc.slice(s_flat, 0, start, start + t));
            ids[i] = r.ids;
            probs[i] = r.weights;
        }
        break :blk Routes{ .ids = try sc.concat(ids[0..n], 0), .weights = try sc.concat(probs[0..n], 0) };
    };
    const topk_ids = routed.ids;
    const topk_w = routed.weights;
    const topk_w3 = try sc.reshape(topk_w, &.{ n_tok, k, 1 }); // [N, K, 1] f32

    // 3. Latent down-projection + 512 routed non-gated Clamped-ReLU² experts.
    const z = try sc.reshape(try w.down_proj.forward(sc, shortcut_in), &.{ n_tok, latent }); // [N, latent]
    const y_experts = if (n_tok <= UNSORTED_MAX_TOKENS) blk: {
        const x_rep = try sc.reshape(z, &.{ n_tok, 1, 1, latent });
        const h1 = try gatherBank(sc, x_rep, &w.w1, topk_ids, false);
        const h1_act = try clampedRelu2(sc, h1, cfg.activation_tanh_clamp_scale, act_dt);
        const y2 = try gatherBank(sc, h1_act, &w.w2, topk_ids, false);
        break :blk try sc.reshape(y2, &.{ n_tok, k, latent });
    } else blk: {
        // Global sort by expert id so gather_qmm streams each expert's rows once.
        const total = n_tok * k;
        const flat_ids = try sc.reshape(topk_ids, &.{total});
        var ord_raw = mlx.mlx_array_new();
        const order = try sc.res(mlx.mlx_argsort_axis(&ord_raw, flat_ids, 0, sc.s), &ord_raw);
        var inv_raw = mlx.mlx_array_new();
        const inv_order = try sc.res(mlx.mlx_argsort_axis(&inv_raw, order, 0, sc.s), &inv_raw);
        var sids_raw = mlx.mlx_array_new();
        const sorted_ids = try sc.res(mlx.mlx_take_axis(&sids_raw, flat_ids, order, 0, sc.s), &sids_raw);
        const k_sc = try sc.keep(mlx.mlx_array_new_int(k));
        var tidx_raw = mlx.mlx_array_new();
        const tok_idx = try sc.res(mlx.mlx_floor_divide(&tidx_raw, try sc.astype(order, .int32), k_sc, sc.s), &tidx_raw);
        var xs_raw = mlx.mlx_array_new();
        const x_sorted = try sc.reshape(try sc.res(mlx.mlx_take_axis(&xs_raw, z, tok_idx, 0, sc.s), &xs_raw), &.{ total, 1, latent });

        const h1 = try gatherBank(sc, x_sorted, &w.w1, sorted_ids, true);
        const h1_act = try clampedRelu2(sc, h1, cfg.activation_tanh_clamp_scale, act_dt);
        const y_sorted = try sc.reshape(try gatherBank(sc, h1_act, &w.w2, sorted_ids, true), &.{ total, latent });
        var yu_raw = mlx.mlx_array_new();
        const y_unsorted = try sc.res(mlx.mlx_take_axis(&yu_raw, y_sorted, inv_order, 0, sc.s), &yu_raw);
        break :blk try sc.reshape(y_unsorted, &.{ n_tok, k, latent });
    };

    // 4. Weighted sum in FP32 -> latent RMSNorm -> up-projection.
    const y_f32 = if (mlx.mlx_array_dtype(y_experts) == .float32) y_experts else try sc.astype(y_experts, .float32);
    var sum_raw = mlx.mlx_array_new();
    const y_lat_f32 = try sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(y_f32, topk_w3), 1, false, sc.s), &sum_raw);
    const norm_dt = mlx.mlx_array_dtype(w.expert_norm);
    const y_lat = if (norm_dt == .float32) y_lat_f32 else try sc.astype(y_lat_f32, norm_dt);
    const y_normed = try sc.rms(y_lat, w.expert_norm, cfg.rms_norm_eps);
    const routed_out = try w.up_proj.forward(sc, try sc.reshape(y_normed, &.{ b, t, latent }));

    return if (shared_out) |so| sc.add(routed_out, so) else routed_out;
}

test "nemochonk Nano fused router preserves ordered ids and FP32 weights at decode and verify widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const router = @import("../../sdk/blocks/moe/router_kernel.zig");
    const saved = router.moe_router_fused_override;
    defer router.moe_router_fused_override = saved;
    const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10, .routed_scaling_factor = 3.16 };
    const s = mlx.gpuStream();
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var gate: [512]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    for (&gate) |*v| v.* = rng.random().float(f32) * 10 - 5;
    var bias: [512]f32 = @splat(0);
    @memset(bias[32..48], 0.125);
    const w: weights.MoeWeights = .{
        .gate_f32_t = try sc.keep(mlx.mlx_array_new_data(&gate, &.{ 1, 512 }, 2, .float32)),
        .router_biases = try sc.keep(mlx.mlx_array_new_data(&bias, &.{512}, 1, .float32)),
    };
    const rows = [_]f32{ 1, 0, -0.5, 2 };
    for (1..5) |m| {
        const x = try sc.keep(mlx.mlx_array_new_data(&rows, &.{ @intCast(m), 1 }, 2, .float32));
        router.moe_router_fused_override = false;
        const before = sc.items.items.len;
        const ref = try route(&sc, &cfg, &w, x);
        router.moe_router_fused_override = true;
        const start = sc.items.items.len;
        const got = try route(&sc, &cfg, &w, x);
        try std.testing.expect(sc.items.items.len - start < start - before);
        inline for (.{ "ids", "weights" }) |field| {
            try std.testing.expect(try @import("../../sdk/testing/parity.zig").qsaArraysAllEqual(@field(got, field), @field(ref, field), s));
        }
    }
}
