//! DSA Sparse MQA Attention (`*` mixer) + Lightning Indexer (completely NoPE):
//! - MQA (`1` KV head, `head_dim = 256`, `sm_scale = 1 / sqrt(head_dim)`)
//! - Packs `[K, k_idx]` into `CacheOps.append` (`k_dim = head_dim + index_head_dim` when `.full`, else `head_dim`)
//! - Dense causal SDPA when `T_all <= index_topk` or `sharing == .off`
//! - Exact Lightning Indexer top-`index_topk` causal selection + sparse MQA attention when `T_all > index_topk`
//! - Supports `sharing`: `.full` (computes & publishes top-k), `.shared` (reuses prior `.full` top-k), `.off` (dense).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const config = @import("config.zig");
const weights = @import("weights.zig");

const Array = mlx.mlx_array;

/// Compute Lightning Indexer top-`k_top` causal token indices `[T, k_top]` (uint32) in FP32.
fn selectIndexerTopk(
    sc: *Scope,
    cfg: *const config.Config,
    ix: *const weights.IndexerWeights,
    x: Array,
    wp_pre: ?Array,
    k_idx_all: Array,
    offset: c_int,
    t: c_int,
    t_all: c_int,
) !Array {
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const k_top: c_int = @intCast(cfg.dsa_topk);

    // q_idx = wq_b(LayerNorm(x, q_input_norm, eps_idx)) -> [T, H_idx, D_idx] f32
    var qn_raw = mlx.mlx_array_new();
    const q_in = try sc.res(mlx.mlx_fast_layer_norm(&qn_raw, x, ix.q_input_norm_w, ix.q_input_norm_b, cfg.dsa_norm_eps, sc.s), &qn_raw);
    const q_proj = try ix.wq_b.forward(sc, q_in);
    const q_f32 = if (mlx.mlx_array_dtype(q_proj) == .float32) q_proj else try sc.astype(q_proj, .float32);
    const q_flat = try sc.reshape(q_f32, &.{ t * h_idx, d_idx });

    // k_idx_all: [1, 1, T_all, D_idx] -> [D_idx, T_all] f32
    const k_2d = try sc.reshape(
        if (mlx.mlx_array_dtype(k_idx_all) == .float32) k_idx_all else try sc.astype(k_idx_all, .float32),
        &.{ t_all, d_idx },
    );
    const k_t = try sc.transpose(k_2d, &.{ 1, 0 });

    // weights = weights_proj(x) * (1 / sqrt(D_idx * H_idx)) -> [T, H_idx, 1] f32
    const wp = wp_pre orelse try ix.weights_proj.forward(sc, x);
    const wp_f32 = if (mlx.mlx_array_dtype(wp) == .float32) wp else try sc.astype(wp, .float32);
    const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.dsa_index_head_dim * cfg.dsa_index_heads)));
    const w_scaled = try sc.reshape(try sc.mulS(wp_f32, w_scale), &.{ t, h_idx, 1 });

    // I[t, s] = sum_h w_scaled[t, h] * ReLU(dot(q[t, h], k[s])) -> [T, T_all] f32
    const dots = try sc.reshape(try sc.matmul(q_flat, k_t), &.{ t, h_idx, t_all });
    const acts = try sc.relu(dots);
    const weighted = try sc.mul(w_scaled, acts);
    var sum_raw = mlx.mlx_array_new();
    const scores = try sc.res(mlx.mlx_sum_axis(&sum_raw, weighted, 1, false, sc.s), &sum_raw);

    // Causal mask: mask positions s > offset + t to -inf.
    var qp_raw = mlx.mlx_array_new();
    const q_pos = try sc.reshape(
        try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(offset), @floatFromInt(offset + t), 1.0, .int32, sc.s), &qp_raw),
        &.{ t, 1 },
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
    const scores_masked = try sc.res(mlx.mlx_where(&masked_raw, causal_ok, scores, neg_inf, sc.s), &masked_raw);

    // Select top-k_top via argpartition on negated scores.
    const neg_scores = try sc.neg(scores_masked);
    var part_raw = mlx.mlx_array_new();
    const part = try sc.res(mlx.mlx_argpartition_axis(&part_raw, neg_scores, k_top - 1, -1, sc.s), &part_raw);
    return sc.slice(part, 1, 0, k_top);
}

/// Forward one DSA Sparse MQA layer for a single slot (`x` `[1, T, hidden]`).
/// `shared_topk` holds an owned `[T, K_top]` index array written by `.full` layers when `T_all > topk`
/// and consumed by downstream `.shared` layers (caller frees `shared_topk` at end of forward).
pub fn forward(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    x: Array,
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: u32,
    shared_topk: *?Array,
) !Array {
    const sh = mlx.getShape(x);
    const t: c_int = sh[1];
    const act_dt = mlx.mlx_array_dtype(x);
    const h_q: c_int = @intCast(cfg.num_attention_heads);
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const none = Array{ .ctx = null };

    // 1. QKV (+ optional indexer wk & weights_proj) projections (NoPE).
    const q_dim = h_q * hd;
    const kv_dim = h_kv * hd;
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);
    var q_raw: Array = undefined;
    var k_raw: Array = undefined;
    var v_raw: Array = undefined;
    var ik_raw_pre: ?Array = null;
    var wp_pre: ?Array = null;
    if (w.qkv_proj.w.ctx != null) {
        const all = try w.qkv_proj.forward(sc, x);
        q_raw = try sc.slice(all, 2, 0, q_dim);
        k_raw = try sc.slice(all, 2, q_dim, q_dim + kv_dim);
        v_raw = try sc.slice(all, 2, q_dim + kv_dim, q_dim + 2 * kv_dim);
        if (w.qkv_includes_idx) {
            const o_ik = q_dim + 2 * kv_dim;
            ik_raw_pre = try sc.slice(all, 2, o_ik, o_ik + d_idx);
            wp_pre = try sc.slice(all, 2, o_ik + d_idx, o_ik + d_idx + h_idx);
        }
    } else {
        q_raw = try w.wq.forward(sc, x);
        k_raw = try w.wk.forward(sc, x);
        v_raw = try w.wv.forward(sc, x);
    }

    const q = try sc.transpose(try sc.reshape(q_raw, &.{ 1, t, h_q, hd }), &.{ 0, 2, 1, 3 });
    const k = try sc.transpose(try sc.reshape(k_raw, &.{ 1, t, h_kv, hd }), &.{ 0, 2, 1, 3 });
    const v = try sc.transpose(try sc.reshape(v_raw, &.{ 1, t, h_kv, hd }), &.{ 0, 2, 1, 3 });

    // 2. Append KV (and indexer K packed into `k` when `sharing == .full`) to the engine's KV cache.
    const k_to_cache = if (spec.dsa_sharing == .full) blk: {
        const ix = &w.indexer.?;
        const ik_raw = ik_raw_pre orelse try ix.wk.forward(sc, x);
        var ikn_raw = mlx.mlx_array_new();
        const ikn = try sc.res(mlx.mlx_fast_layer_norm(&ikn_raw, ik_raw, ix.k_norm_w, ix.k_norm_b, cfg.dsa_norm_eps, sc.s), &ikn_raw);
        const ikn_cast = if (mlx.mlx_array_dtype(ikn) == mlx.mlx_array_dtype(k)) ikn else try sc.astype(ikn, mlx.mlx_array_dtype(k));
        const ik_4d = try sc.reshape(ikn_cast, &.{ 1, h_kv, t, d_idx });
        break :blk try sc.concat(&.{ k, ik_4d }, 3);
    } else k;

    var view: abi.KvView = .{};
    if (!ops.append(cache, layer, .{ .ctx = k_to_cache.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = sc.s.ctx }, &view).isOk())
        return error.CacheOpFailed;
    defer ops.release(&view);

    const view_k: Array = .{ .ctx = view.k.ctx };
    const view_v: Array = .{ .ctx = view.v.ctx };
    const t_all: c_int = mlx.getShape(view_k)[2];
    const k_all = if (spec.dsa_sharing == .full) try sc.slice(view_k, 3, 0, hd) else view_k;
    const k_idx_all: Array = if (spec.dsa_sharing == .full) try sc.slice(view_k, 3, hd, hd + d_idx) else .{};

    // 3. Attention: dense causal SDPA when `T_all <= topk` or `sharing == .off`; sparse top-k MQA otherwise.
    const use_sparse = spec.dsa_sharing != .off and t_all > @as(c_int, @intCast(cfg.dsa_topk));
    const attn = if (!use_sparse) blk: {
        if (spec.dsa_sharing == .full) {
            if (shared_topk.*) |prev| _ = mlx.mlx_array_free(prev);
            shared_topk.* = null;
        }
        var a_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_all, view_v, sm_scale, if (t > 1) "causal" else "", none, none, false, sc.s), &a_raw);
    } else blk: {
        const k_top: c_int = @intCast(cfg.dsa_topk);
        const sel: Array = switch (spec.dsa_sharing) {
            .full => sblk: {
                const idx = try selectIndexerTopk(sc, cfg, &w.indexer.?, x, wp_pre, k_idx_all, @intCast(offset), t, t_all);
                if (shared_topk.*) |prev| _ = mlx.mlx_array_free(prev);
                shared_topk.* = sc.out(idx);
                break :sblk idx;
            },
            .shared => shared_topk.* orelse return error.MissingSharedIndexerTopk,
            .off => unreachable,
        };

        if (t == 1) {
            // Decode fast path: gather `[1, h_kv, k_top, hd]` and attend with fused SDPA.
            const idx_1d = try sc.reshape(sel, &.{k_top});
            var ks_raw = mlx.mlx_array_new();
            const k_sel = try sc.res(mlx.mlx_take_axis(&ks_raw, k_all, idx_1d, 2, sc.s), &ks_raw);
            var vs_raw = mlx.mlx_array_new();
            const v_sel = try sc.res(mlx.mlx_take_axis(&vs_raw, view_v, idx_1d, 2, sc.s), &vs_raw);
            var a_raw = mlx.mlx_array_new();
            break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_sel, v_sel, sm_scale, "", none, none, false, sc.s), &a_raw);
        }

        // Prefill sparse MQA (O(T * K_top) memory/compute, causal-masked for early rows where pos_t + 1 < K_top).
        if (h_kv != 1) return error.SparseMultiKvHeadUnsupported;
        const sel_flat = try sc.reshape(sel, &.{t * k_top});
        const k_2d = try sc.reshape(k_all, &.{ t_all, hd });
        const v_2d = try sc.reshape(view_v, &.{ t_all, hd });
        var ks_raw = mlx.mlx_array_new();
        const k_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&ks_raw, k_2d, sel_flat, 0, sc.s), &ks_raw), &.{ t, 1, k_top, hd }), .float32);
        var vs_raw = mlx.mlx_array_new();
        const v_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&vs_raw, v_2d, sel_flat, 0, sc.s), &vs_raw), &.{ t, 1, k_top, hd }), .float32);

        const q_t = try sc.astype(try sc.reshape(try sc.transpose(q, &.{ 0, 2, 1, 3 }), &.{ t, h_q, 1, hd }), .float32);
        const logits = try sc.mulS(try sc.matmul(q_t, try sc.transpose(k_sel, &.{ 0, 1, 3, 2 })), sm_scale); // [T, H_q, 1, K_top]

        // Causal guard: rows with offset + r < K_top - 1 may have future indices in `sel`; mask sel > offset + r.
        var qp_raw = mlx.mlx_array_new();
        const q_pos = try sc.reshape(
            try sc.res(mlx.mlx_arange(&qp_raw, @floatFromInt(@as(c_int, @intCast(offset))), @floatFromInt(@as(c_int, @intCast(offset)) + t), 1.0, .int32, sc.s), &qp_raw),
            &.{ t, 1, 1, 1 },
        );
        const sel_i32 = try sc.reshape(try sc.astype(sel, .int32), &.{ t, 1, 1, k_top });
        var ok_raw = mlx.mlx_array_new();
        const ok_mask = try sc.res(mlx.mlx_less_equal(&ok_raw, sel_i32, q_pos, sc.s), &ok_raw);
        const neg_inf = try sc.scalar(-std.math.inf(f32));
        var lm_raw = mlx.mlx_array_new();
        const logits_masked = try sc.res(mlx.mlx_where(&lm_raw, ok_mask, logits, neg_inf, sc.s), &lm_raw);

        var sm_raw = mlx.mlx_array_new();
        const probs = try sc.res(mlx.mlx_softmax_axis(&sm_raw, logits_masked, -1, true, sc.s), &sm_raw);
        const out_f32 = try sc.matmul(probs, v_sel); // [T, H_q, 1, hd]
        const out_4d = try sc.transpose(try sc.reshape(out_f32, &.{ 1, t, h_q, hd }), &.{ 0, 2, 1, 3 });
        break :blk if (act_dt == .float32) out_4d else try sc.astype(out_4d, act_dt);
    };

    const flat = try sc.reshape(try sc.transpose(attn, &.{ 0, 2, 1, 3 }), &.{ 1, t, h_q * hd });
    return w.wo.forward(sc, flat);
}
