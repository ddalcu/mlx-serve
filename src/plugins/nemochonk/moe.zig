//! NemoChonk Dense Clamped-ReLU² FFN (`-`) and Shortcut Latent MoE (`E`):
//! - `clamped_relu2(z, C=16.0) = relu(C * tanh(z / C))^2` (BF16 rounds after both the clamp and the square)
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
const gather_qmm_nax = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
const router_kernel = @import("../../sdk/blocks/moe/router_kernel.zig");
const verify_kernels = @import("../../sdk/blocks/moe/verify_kernels.zig");
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const tp = @import("tp.zig");
const compact = @import("compact.zig");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;

/// Widest token window using unsorted in-place `gatherExpertMm`; wider prefills sort by expert id.
pub const UNSORTED_MAX_TOKENS = 8;
/// Batched rows at or past this width sort their routes even off NAX: the sorted gather's per-row
/// fallback still walks each expert's duplicate routes adjacently, so the repeats hit L2.
pub const SORTED_MIN_TOKENS: c_int = 16;
/// Widest batch the expert-runs kernel takes: 64 rows off NAX. Matrix-unit chips keep 32, past which their sorted
/// NAX gather is unmeasured against the runs kernel.
pub fn expertRunsMaxTokens() c_int {
    return if (verifyQmmNaxAvailable()) 32 else 64;
}
const DecodePath = enum { none, picks, runs };

fn decodePath(w1: *const weights.ExpertBank, w2: *const weights.ExpertBank, z: Array, ids: Array, act_dt: mlx.mlx_dtype, experts: c_int) DecodePath {
    const rows = mlx.getShape(z)[0];
    const latent = mlx.getShape(z)[1];
    if (rows < 1 or rows > expertRunsMaxTokens() or experts < 1 or experts > 2048 or
        act_dt != .bfloat16 or mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32 or
        !kernels.mxExpertFits(w1, latent) or !kernels.mxExpertFits(w2, mlx.getShape(w1.w)[1]) or
        mlx.getShape(w1.w)[0] != experts or mlx.getShape(w2.w)[0] != experts or mlx.getShape(w2.w)[1] != latent) return .none;
    return if (rows <= UNSORTED_MAX_TOKENS) .picks else .runs;
}

/// Whether `n_tok` tokens read their experts in place, one gather per token and pick, instead of sorted by expert id.
/// Off-NAX, stock `gather_qmm(..., sorted=true)` falls back to per-row `gather_qmv` below 4 rows/expert.
/// A compact layer takes the dense layer's own rule: a sorted call sums in another order than an in-place one.
pub fn readsInPlace(n_tok: c_int, top_k: c_int, n_exp: c_int, nax_sorted: bool) bool {
    return n_tok <= UNSORTED_MAX_TOKENS or (!nax_sorted and n_tok * top_k < 4 * n_exp);
}

/// Off NAX past the expert-runs window a quantized bank still sorts: the sorted gather's per-row
/// fallback walks each expert's duplicate routes adjacently, so the repeats hit L2. A dense bank's
/// gather ignores the sorted hint, so it keeps the in-place path (and skips the route pack).
pub fn sortPastRuns(n_tok: c_int, nax_sorted: bool, runs_path: bool, has_bank: bool, quantized: bool) bool {
    return n_tok >= SORTED_MIN_TOKENS and !nax_sorted and !runs_path and has_bank and quantized;
}

pub fn clampedRelu2(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    return kernels.clampedRelu2(sc, z, clamp_scale, out_dt);
}

fn expertActivation(sc: *Scope, h: Array, scale: f32, dtype: mlx.mlx_dtype, f32_parts: bool) !Array {
    // Preserve the activation's rounding at both the clamp and the square.
    const act = try clampedRelu2(sc, h, scale, dtype);
    return if (f32_parts) sc.astype(act, .float32) else act;
}

/// Non-gated 2-layer Clamped-ReLU² FFN: `w2(clamped_relu2(w1(x), C))`.
pub fn forwardDense(sc: *Scope, w: *const weights.DenseFfnWeights, x: Array, clamp_scale: f32, f32_parts: bool) !Array {
    const h = try w.w1.forward(sc, x);
    const act = try clampedRelu2(sc, h, clamp_scale, mlx.mlx_array_dtype(x));
    return w.w2.partial(sc, act, f32_parts);
}

const DenseBanks = struct { w1: weights.ExpertBank, w2: weights.ExpertBank };

/// The banks the dense gathers read: the layer's own, or for a compact layer the dense ones rebuilt into `tmp`, only the
/// experts `picks` names.
fn denseBanks(tmp: *Scope, w: *const weights.MoeWeights, picks: Array) !DenseBanks {
    const cb = &(w.compact orelse return .{ .w1 = w.w1, .w2 = w.w2 });
    const d = try compact.expand(tmp, cb, picks);
    return .{
        .w1 = .{ .w = d.w1, .s = d.s1, .bits = 4, .group_size = 32, .mode = .mxfp4 },
        .w2 = .{ .w = d.w2, .s = cb.s2, .bits = 4, .group_size = 32, .mode = .mxfp4 },
    };
}

const Gather = enum { picks, unsorted, sorted };

fn gatherBank(sc: *Scope, x: Array, bank: *const weights.ExpertBank, rhs_idx: Array, mode: Gather) !Array {
    if (mode == .picks) {
        if (try kernels.mxExpertPicks(sc, x, bank, rhs_idx)) |out| return out;
    }
    var out = mlx.mlx_array_new();
    gatherExpertMm(&out, x, bank.w, bank.s, bank.b, .{}, rhs_idx, bank.bits, bank.group_size, bank.mode, mode == .sorted, sc.s) catch |e| {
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
    if (cfg.n_group == 1 and cfg.use_load_balancing_bias and w.router_biases.ctx != null and (k > 1 or !cfg.norm_topk_prob)) {
        const mode: router_kernel.RouterMode = switch (cfg.router_bias_space) {
            .score => .sigmoid_bias,
            .logit => .logit_bias,
        };
        if (try router_kernel.moeRouterTopK(sc.s, logits, w.router_biases, k, mode, cfg.norm_topk_prob, cfg.routed_scaling_factor, .float32, 1, 1, null)) |r| {
            const ids = sc.keep(r.inds) catch |err| {
                _ = mlx.mlx_array_free(r.norm_scores);
                return err;
            };
            return .{ .ids = ids, .weights = try sc.keep(r.norm_scores) };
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
    return forwardMoeRank(sc, cfg, w, shortcut_in, ffn_in, .{});
}

pub fn forwardMoeRank(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, shortcut_in: Array, ffn_in: Array, rank: tp.Rank) !Array {
    const sh = mlx.getShape(shortcut_in);
    const b: c_int = sh[0];
    const t: c_int = sh[1];
    const h: c_int = sh[2];
    const n_tok: c_int = b * t;
    const act_dt = mlx.mlx_array_dtype(ffn_in);
    const f32_parts = tp.f32Parts(rank, shortcut_in);
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const latent: c_int = @intCast(cfg.moe_latent_size);

    // 1. Shared expert on post-mixer `ffn_in`.
    var shared_out: ?Array = if (w.shared) |*shw|
        try forwardDense(sc, shw, ffn_in, cfg.activation_tanh_clamp_scale, f32_parts)
    else
        null;

    // 2. FP32 router on pre-mixer `shortcut_in` (single batched matmul + fused top-k/norm).
    const s_flat = try sc.reshape(shortcut_in, &.{ n_tok, h });
    const routed = try route(sc, cfg, w, s_flat);
    const topk_ids = routed.ids;
    const topk_w = routed.weights;
    const topk_w3 = try sc.reshape(topk_w, &.{ n_tok, k, 1 }); // [N, K, 1] f32

    // 3. Latent down-projection + routed non-gated Clamped-ReLU² experts.
    const z = try sc.reshape(try w.down_proj.forward(sc, shortcut_in), &.{ n_tok, latent }); // [N, latent]

    // 4. Weighted sum in FP32 -> latent RMSNorm -> up-projection.
    var y_lat_f32 = try expertSum(sc, cfg, w, z, topk_ids, topk_w3, act_dt, f32_parts);
    // The latent norm needs the full sum. Carry the shared partial in the same collective.
    if (rank.active()) {
        if (shared_out) |shared| {
            const flat = try sc.reshape(try sc.astype(shared, .float32), &.{ n_tok, h });
            const both = try tp.sum(rank, sc, try sc.concat(&.{ flat, y_lat_f32 }, 1), null);
            shared_out = try sc.reshape(try sc.astype(try sc.slice(both, 1, 0, h), act_dt), sh);
            y_lat_f32 = try sc.slice(both, 1, h, h + latent);
        } else {
            y_lat_f32 = try tp.sum(rank, sc, y_lat_f32, null);
        }
    }
    const norm_dt = mlx.mlx_array_dtype(w.expert_norm);
    const y_lat = if (norm_dt == .float32) y_lat_f32 else try sc.astype(y_lat_f32, norm_dt);
    const y_normed = try sc.rms(y_lat, w.expert_norm, cfg.rms_norm_eps);
    const routed_out = try w.up_proj.forward(sc, try sc.reshape(y_normed, &.{ b, t, latent }));

    return if (shared_out) |so| sc.add(routed_out, so) else routed_out;
}

fn expertSum(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, z: Array, topk_ids: Array, topk_w3: Array, act_dt: mlx.mlx_dtype, f32_parts: bool) !Array {
    const n_tok = mlx.getShape(z)[0];
    const latent = mlx.getShape(z)[1];
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const total = n_tok * k;
    const n_exp: c_int = @intCast(cfg.num_experts);
    const metal = mlx.streamIsGpu(sc.s);
    // A compact layer's dense banks, where a path reads them: rebuilt for this call and gone once it has run.
    var rebuilt = Scope.init(sc.a, sc.s);
    defer rebuilt.deinit();
    // A compact layer must sum in the dense layer's order, so a width that runs expert runs on a dense layer rebuilds its
    // banks and runs them too. Narrower calls read in place: `compact.decode` matches picks bit for bit.
    const runs_banks: ?DenseBanks = if (metal and w.compact != null and n_tok > UNSORTED_MAX_TOKENS and n_tok <= expertRunsMaxTokens())
        try denseBanks(&rebuilt, w, topk_ids)
    else
        null;
    const path = if (!metal) .none else if (runs_banks) |bk| decodePath(&bk.w1, &bk.w2, z, topk_ids, act_dt, n_exp) else if (w.compact == null) decodePath(&w.w1, &w.w2, z, topk_ids, act_dt, n_exp) else .none;
    const nax_avail = metal and verifyQmmNaxAvailable();
    const nax_sorted = nax_avail and total >= 16 and (w.compact != null or w.w1.s.ctx != null) and (w.w1.mode == .affine or w.w1.mode.isFp4());
    const sort_past_runs = sortPastRuns(n_tok, nax_sorted, path == .runs, w.compact != null or w.w1.s.ctx != null, w.w1.mode == .affine or w.w1.mode.isFp4());
    const y_experts = if (readsInPlace(n_tok, k, n_exp, nax_sorted or path == .runs) and !sort_past_runs) blk: {
        if (w.compact) |*cb| {
            if (metal and !f32_parts and k >= 1 and k <= 16) {
                if (try compact.decodeSum(sc, cb, z, topk_ids, topk_w3, cfg.activation_tanh_clamp_scale)) |y_sum| return y_sum;
            }
            if (try compact.decode(sc, cb, z, topk_ids, cfg.activation_tanh_clamp_scale)) |y| {
                break :blk try sc.reshape(y, &.{ n_tok, k, latent });
            }
        }
        if (path == .picks and !f32_parts and w.compact == null and k >= 1 and k <= 16 and
            mlx.mlx_array_dtype(topk_w3) == .float32 and
            kernels.mxExpertFits(&w.w2, mlx.getShape(w.w1.w)[1]))
        {
            const ws = mlx.getShape(topk_w3);
            if (ws.len == 3 and ws[0] == n_tok and ws[1] == k and ws[2] == 1) {
                const x_rep_f = try sc.reshape(z, &.{ n_tok, 1, 1, latent });
                if (try kernels.mxExpertPicksAct(sc, x_rep_f, &w.w1, topk_ids, cfg.activation_tanh_clamp_scale)) |act| {
                    if (try kernels.mxExpertPicksDownSum(sc, act, &w.w2, topk_ids, topk_w3)) |y_sum| {
                        return y_sum;
                    }
                }
            }
        }
        const bk = try denseBanks(&rebuilt, w, topk_ids);
        const x_rep = try sc.reshape(z, &.{ n_tok, 1, 1, latent });
        const mode: Gather = if (path == .picks) .picks else .unsorted;
        const h1 = try gatherBank(sc, x_rep, &bk.w1, topk_ids, mode);
        const h1_act = try expertActivation(sc, h1, cfg.activation_tanh_clamp_scale, act_dt, f32_parts);
        const y2 = try gatherBank(sc, h1_act, &bk.w2, topk_ids, mode);
        break :blk try sc.reshape(y2, &.{ n_tok, k, latent });
    } else blk: {
        const bk = runs_banks orelse try denseBanks(&rebuilt, w, topk_ids);
        // Global sort by expert id so grouped NAX / sorted gather streams each active expert once.
        const flat_ids = try sc.reshape(topk_ids, &.{total});
        var route_pack = (try verify_kernels.moeBatchedRoutePack(sc.s, flat_ids, k, n_exp)) orelse
            try verify_kernels.moePrefillRoutePack(sc.s, flat_ids, k, n_exp);
        defer if (route_pack) |*rp| rp.deinit();
        var shared_tiles: ?gather_qmm_nax.Tiles = null;
        var shared_tiles_bm: c_int = 0;
        defer if (shared_tiles) |tiles| tiles.deinit();

        var inv_order: Array = undefined;
        var sorted_ids: Array = undefined;
        var tok_idx: Array = undefined;
        if (route_pack) |*rp| {
            shared_tiles = rp.tiles;
            rp.tiles = null;
            shared_tiles_bm = if (shared_tiles != null) 32 else 0;
            inv_order = rp.inverse;
            sorted_ids = rp.sorted;
            tok_idx = rp.lhs;
        } else {
            var ord_raw = mlx.mlx_array_new();
            const order = try sc.res(mlx.mlx_argsort_axis(&ord_raw, flat_ids, 0, sc.s), &ord_raw);
            var inv_raw = mlx.mlx_array_new();
            inv_order = try sc.res(mlx.mlx_argsort_axis(&inv_raw, order, 0, sc.s), &inv_raw);
            var sids_raw = mlx.mlx_array_new();
            sorted_ids = try sc.res(mlx.mlx_take_axis(&sids_raw, flat_ids, order, 0, sc.s), &sids_raw);
            const k_sc = try sc.keep(mlx.mlx_array_new_int(k));
            var tidx_raw = mlx.mlx_array_new();
            tok_idx = try sc.res(mlx.mlx_floor_divide(&tidx_raw, try sc.astype(order, .int32), k_sc, sc.s), &tidx_raw);
        }

        const y_sorted_raw = sorted_mm: {
            if (path == .runs or nax_sorted) {
                const row_map = if (mlx.mlx_array_dtype(tok_idx) == .uint32) tok_idx else try sc.astype(tok_idx, .uint32);
                if (path == .runs) {
                    const runs = try gather_qmm_nax.scanTiles(sorted_ids, total, n_exp, kernels.EXPERT_RUN_ROWS, sc.s);
                    defer runs.deinit();
                    const h = (try kernels.mxExpertRuns(sc, z, &bk.w1, row_map, true, runs)) orelse return error.KernelDeclined;
                    const act = try expertActivation(sc, h, cfg.activation_tanh_clamp_scale, act_dt, f32_parts);
                    // Runs are BF16-only. MLX needs one [1, width] matrix per sorted expert id.
                    if (f32_parts) break :sorted_mm try gatherBank(sc, try sc.reshape(act, &.{ total, 1, -1 }), &bk.w2, sorted_ids, .sorted);
                    break :sorted_mm (try kernels.mxExpertRuns(sc, act, &bk.w2, row_map, false, runs)) orelse return error.KernelDeclined;
                }
                const x_tok = try sc.reshape(z, &.{ n_tok, 1, latent });
                const w1_mx = bk.w1.mode.isFp4();
                if (shared_tiles == null and mlx.mlx_array_dtype(sorted_ids) == .uint32 and
                    gather_qmm_nax.promptSupported(x_tok, bk.w1.w, bk.w1.s, bk.w1.b, sorted_ids, bk.w1.bits, bk.w1.group_size, w1_mx, row_map))
                {
                    const w1_plan = gather_qmm_nax.plan(total, n_exp, latent, mlx.getShape(bk.w1.w)[1], false);
                    shared_tiles = try gather_qmm_nax.scanTiles(sorted_ids, total, n_exp, w1_plan.bm, sc.s);
                    shared_tiles_bm = w1_plan.bm;
                }
                if (try gather_qmm_nax.sortedGatherMappedPromptWithTiles(x_tok, row_map, bk.w1.w, bk.w1.s, bk.w1.b, sorted_ids, shared_tiles, shared_tiles_bm, bk.w1.bits, bk.w1.group_size, w1_mx, nax_avail, sc.s)) |h1_raw| {
                    const h1 = try sc.keep(h1_raw);
                    const h1_act = try expertActivation(sc, h1, cfg.activation_tanh_clamp_scale, act_dt, f32_parts);
                    const y2_opt = if (bk.w2.s.ctx != null and (bk.w2.mode == .affine or bk.w2.mode.isFp4()))
                        try gather_qmm_nax.sortedGatherPromptWithTiles(h1_act, bk.w2.w, bk.w2.s, bk.w2.b, sorted_ids, shared_tiles, shared_tiles_bm, bk.w2.bits, bk.w2.group_size, bk.w2.mode.isFp4(), nax_avail, sc.s)
                    else
                        null;
                    break :sorted_mm if (y2_opt) |y2_raw| try sc.keep(y2_raw) else try gatherBank(sc, h1_act, &bk.w2, sorted_ids, .sorted);
                }
            }
            var xs_raw = mlx.mlx_array_new();
            const x_sorted = try sc.reshape(try sc.res(mlx.mlx_take_axis(&xs_raw, z, tok_idx, 0, sc.s), &xs_raw), &.{ total, 1, latent });
            const h1 = try gatherBank(sc, x_sorted, &bk.w1, sorted_ids, .sorted);
            const h1_act = try expertActivation(sc, h1, cfg.activation_tanh_clamp_scale, act_dt, f32_parts);
            break :sorted_mm try gatherBank(sc, h1_act, &bk.w2, sorted_ids, .sorted);
        };
        const y_sorted = try sc.reshape(y_sorted_raw, &.{ total, latent });
        var yu_raw = mlx.mlx_array_new();
        const y_unsorted = try sc.res(mlx.mlx_take_axis(&yu_raw, y_sorted, inv_order, 0, sc.s), &yu_raw);
        break :blk try sc.reshape(y_unsorted, &.{ n_tok, k, latent });
    };
    // A lazy gather holds the rebuilt banks until its eval, a layer group away: run it before they are handed back.
    if (rebuilt.items.items.len > 0) try mlx.check(mlx.mlx_array_eval(y_experts));

    const y_f32 = if (mlx.mlx_array_dtype(y_experts) == .float32) y_experts else try sc.astype(y_experts, .float32);
    var sum_raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(y_f32, topk_w3), 1, false, sc.s), &sum_raw);
}

test "nemochonk experts: the sorted preference past the runs window is for quantized banks only" {
    // Past the runs window a quantized bank sorts for L2 reuse.
    try std.testing.expect(sortPastRuns(48, false, false, true, true));
    try std.testing.expect(sortPastRuns(16, false, false, true, true));
    // A runs path is already sorted; a dense bank's gather ignores the hint; NAX sorts anyway.
    try std.testing.expect(!sortPastRuns(48, false, true, true, true));
    try std.testing.expect(!sortPastRuns(48, false, false, false, true));
    try std.testing.expect(!sortPastRuns(48, false, false, true, false));
    try std.testing.expect(!sortPastRuns(48, true, false, true, true));
    // Narrow rows keep the in-place path.
    try std.testing.expect(!sortPastRuns(8, false, false, true, true));
}

test "nemochonk Nano fused router preserves ordered ids and FP32 weights across decode, verify, and 24-user widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const saved = router_kernel.moe_router_fused_override;
    defer router_kernel.moe_router_fused_override = saved;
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
    var rows: [24]f32 = undefined;
    rows[0] = 1.0;
    rows[1] = 0.0;
    rows[2] = -0.5;
    rows[3] = 2.0;
    for (rows[4..], 4..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.73) * 2.0;
    for ([_]config.RouterBiasSpace{ .score, .logit }) |space| {
        const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10, .routed_scaling_factor = 3.16, .router_bias_space = space };
        for ([_]c_int{ 1, 4, 8, 9, 24 }) |m| {
            const x = try sc.keep(mlx.mlx_array_new_data(&rows, &.{ m, 1 }, 2, .float32));
            router_kernel.moe_router_fused_override = false;
            const before = sc.items.items.len;
            const ref = try route(&sc, &cfg, &w, x);
            router_kernel.moe_router_fused_override = true;
            const start = sc.items.items.len;
            const got = try route(&sc, &cfg, &w, x);
            try std.testing.expect(sc.items.items.len - start < start - before);
            inline for (.{ "ids", "weights" }) |field| {
                try std.testing.expect(try @import("../../sdk/testing/parity.zig").qsaArraysAllEqual(@field(got, field), @field(ref, field), s));
            }
        }
    }
}

fn expectExpertRelu2(s: mlx.mlx_stream, rows: c_int) !void {
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    // Both MXFP4 matrices average the row. A large epsilon keeps RMSNorm from hiding the rounding difference.
    const cfg: config.Config = .{ .num_experts = 1, .num_experts_per_tok = 1, .moe_latent_size = 64, .rms_norm_eps = 3 };
    const codes: [64 * 8]u32 = @splat(0x22222222);
    const scales: [64 * 2]u8 = @splat(127 - 6);
    const bank: weights.ExpertBank = .{
        .w = try sc.keep(mlx.mlx_array_new_data(&codes, &.{ 1, 64, 8 }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(&scales, &.{ 1, 64, 2 }, 3, .uint8)),
        .mode = .mxfp4,
        .bits = 4,
        .group_size = 32,
    };
    var raw = mlx.mlx_array_new();
    const ones = try sc.res(mlx.mlx_ones(&raw, &.{64}, 1, .bfloat16, s), &raw);
    const w: weights.MoeWeights = .{
        .gate_f32_t = try sc.zeros(&.{ 1, 1 }, .float32),
        .down_proj = .{ .w = try sc.reshape(ones, &.{ 1, 64 }) },
        .up_proj = .{ .w = try sc.reshape(ones, &.{ 64, 1 }) },
        .expert_norm = ones,
        .w1 = bank,
        .w2 = bank,
    };
    const x = try sc.reshape(try sc.slice(ones, 0, 0, rows), &.{ 1, rows, 1 });
    const y = try forwardMoe(&sc, &cfg, &w, x, x);
    const got = try @import("../../sdk/testing/parity.zig").hostF32(try sc.astype(y, .float32));
    try std.testing.expectEqual(@as(usize, @intCast(rows)), got.len);
    for (got) |v| try std.testing.expectEqual(@as(f32, 32), v);
}

test "nemochonk experts: BF16 clampedRelu2 in MXFP4 decode on CPU" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try expectExpertRelu2(s, 1);
}

test "nemochonk experts: BF16 clampedRelu2 in sorted MXFP4 prefill on CPU" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try expectExpertRelu2(s, 16);
}

test "nemochonk experts: BF16 clampedRelu2 in MXFP4 decode and prefill on Metal" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try expectExpertRelu2(s, 1);
    try expectExpertRelu2(s, 16);
}

fn testBank(sc: *Scope, rng: std.Random, e: c_int, n: c_int, k: c_int) !weights.ExpertBank {
    const words = try sc.a.alloc(u32, @intCast(e * n * @divExact(k, 8)));
    defer sc.a.free(words);
    rng.bytes(std.mem.sliceAsBytes(words));
    const scales = try sc.a.alloc(u8, words.len / 4);
    defer sc.a.free(scales);
    for (scales) |*v| v.* = 118 + @as(u8, rng.int(u3));
    return .{
        .mode = .mxfp4,
        .group_size = 32,
        .bits = 4,
        .w = try sc.keep(mlx.mlx_array_new_data(words.ptr, &.{ e, n, @divExact(k, 8) }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &.{ e, n, @divExact(k, 32) }, 3, .uint8)),
    };
}

test "nemochonk experts: decode requires matching MXFP4 g32 banks, BF16 rows and Metal" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(12);
    const bank = try testBank(&sc, prng.random(), 4, 256, 256);
    var w = weights.MoeWeights{ .w1 = bank, .w2 = bank };
    try std.testing.expect(!kernels.mxExpertFits(&try testBank(&sc, prng.random(), 4, 12, 256), 256));
    try std.testing.expect(!kernels.mxExpertFits(&try testBank(&sc, prng.random(), 4, 256, 128), 128));
    try std.testing.expect(!kernels.mxExpertFits(&bank, 512));
    const max = expertRunsMaxTokens();
    for (1..@intCast(max + 2)) |rows| {
        const n: c_int = @intCast(rows);
        const z = try sc.zeros(&.{ n, 256 }, .bfloat16);
        const ids = try sc.zeros(&.{ n, 4 }, .uint32);
        const path = decodePath(&w.w1, &w.w2, z, ids, .bfloat16, 4);
        try std.testing.expectEqual(@as(DecodePath, if (n <= 8) .picks else if (n <= max) .runs else .none), path);
        if (n == 1) try std.testing.expectEqual(null, try kernels.mxExpertPicks(&sc, try sc.reshape(z, &.{ 1, 1, 1, 256 }), &bank, ids));
        if (n == 9) {
            try std.testing.expectEqual(.none, decodePath(&w.w1, &w.w2, z, ids, .float32, 4));
            try std.testing.expectEqual(.none, decodePath(&w.w1, &w.w2, try sc.astype(z, .float32), ids, .bfloat16, 4));
            try std.testing.expectEqual(.none, decodePath(&w.w1, &w.w2, z, try sc.astype(ids, .int32), .bfloat16, 4));
            try std.testing.expectEqual(.none, decodePath(&w.w1, &w.w2, z, ids, .bfloat16, 3));
            inline for (.{ .{ "mode", .nvfp4 }, .{ "mode", .affine }, .{ "bits", 8 }, .{ "group_size", 16 }, .{ "s", z }, .{ "b", z } }) |change| {
                @field(w.w2, change[0]) = change[1];
                try std.testing.expectEqual(.none, decodePath(&w.w1, &w.w2, z, ids, .bfloat16, 4));
                w.w2 = bank;
            }
        }
    }
    const cfg: config.Config = .{ .num_experts = 4, .num_experts_per_tok = 4 };
    for ([_]c_int{ 1, 9, 32 }) |n| {
        const y = try expertSum(&sc, &cfg, &w, try sc.zeros(&.{ n, 256 }, .bfloat16), try sc.zeros(&.{ n, 4 }, .uint32), try sc.zeros(&.{ n, 4, 1 }, .float32), .bfloat16, false);
        try mlx.check(mlx.mlx_array_eval(y));
        try std.testing.expectEqualSlices(c_int, &.{ n, 256 }, mlx.getShape(y));
    }
}

test "nemochonk experts: a row's sum is the same bits alone and inside a 4, 9 or 16 row step" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const parity = @import("../../sdk/testing/parity.zig");
    const bytes = @import("../../sdk/testing/kernel_contract/metal.zig").bytes;
    var prng = std.Random.DefaultPrng.init(0x12b1);
    const rng = prng.random();
    const P = 10;
    const E = 160;
    const cfg: config.Config = .{ .num_experts = E, .num_experts_per_tok = P };
    for ([_]c_int{ 768, 1536 }) |latent| {
        var banks = Scope.init(std.testing.allocator, s);
        defer banks.deinit();
        const w: weights.MoeWeights = .{
            .w1 = try testBank(&banks, rng, E, 512, latent),
            .w2 = try testBank(&banks, rng, E, latent, 512),
        };
        for ([_]usize{ 4, 8, 9, 16, 32, 33, 64 }) |rows| for ([_]usize{ E, 24, P }) |pool| {
            if ((rows == 8 or rows > 16) and pool != 24) continue;
            var sc = Scope.init(std.testing.allocator, s);
            defer sc.deinit();
            const n: c_int = @intCast(rows);
            var ids: [64 * P]u32 = undefined;
            for (ids[0 .. rows * P], 0..) |*id, i| id.* = @intCast((i * 13) % pool);
            const z = try sc.keep(try parity.testRandWeightBf16(rng, &.{ n, latent }, s));
            const id = try sc.keep(mlx.mlx_array_new_data(&ids, &.{ n, P }, 2, .uint32));
            const weight = try sc.astype(try sc.keep(try parity.testRandWeightBf16(rng, &.{ n, P, 1 }, s)), .float32);
            const before = kernels.expert_launches;
            const step = try expertSum(&sc, &cfg, &w, z, id, weight, .bfloat16, false);
            try mlx.check(mlx.mlx_array_eval(step));
            try std.testing.expectEqual(before.picks + @as(usize, if (rows <= 8) 2 else 0), kernels.expert_launches.picks);
            try std.testing.expectEqual(before.runs + @as(usize, if (rows > 8 and rows <= expertRunsMaxTokens()) 2 else 0), kernels.expert_launches.runs);
            if (rows > expertRunsMaxTokens()) continue;
            for (0..rows) |i| {
                const at: c_int = @intCast(i);
                const row = try sc.slice(z, 0, at, at + 1);
                const picks = try sc.slice(id, 0, at, at + 1);
                const scores = try sc.slice(weight, 0, at, at + 1);
                const x = try sc.reshape(row, &.{ 1, 1, 1, latent });
                const h = try gatherBank(&sc, x, &w.w1, picks, .unsorted);
                const act = try clampedRelu2(&sc, h, cfg.activation_tanh_clamp_scale, .bfloat16);
                const y = try gatherBank(&sc, act, &w.w2, picks, .unsorted);
                const values = try sc.reshape(try sc.astype(y, .float32), &.{ 1, P, latent });
                const want = try bytes(try sc.sumAxis(try sc.mul(values, scores), 1));
                const alone = try expertSum(&sc, &cfg, &w, row, picks, scores, .bfloat16, false);
                try std.testing.expectEqualSlices(u8, want, try bytes(alone));
                try std.testing.expectEqualSlices(u8, want, try bytes(try sc.slice(step, 0, at, at + 1)));
            }
        };
    }
}

fn expectTensorExpertSum(s: mlx.mlx_stream) !void {
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const cfg: config.Config = .{ .num_experts = 2, .num_experts_per_tok = 2 };
    // Both activations round to one. The first expert's first output is 256.5, which BF16 would round to 256.
    var codes: [2 * 256 * 32]u32 = @splat(0x22222222);
    codes[0] = 0x22222223;
    const scales: [2 * 256 * 8]u8 = @splat(127);
    const bank: weights.ExpertBank = .{
        .w = try sc.keep(mlx.mlx_array_new_data(&codes, &.{ 2, 256, 32 }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(&scales, &.{ 2, 256, 8 }, 3, .uint8)),
        .mode = .mxfp4,
        .bits = 4,
        .group_size = 32,
    };
    const w: weights.MoeWeights = .{ .w1 = bank, .w2 = bank };
    const picks = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ 1, 0 }, &.{2}, 1, .uint32));
    var group: @import("../../sdk/bases/tp_test.zig").MockGroup = undefined;
    group.init(2, s);
    defer group.deinit();
    for ([_]c_int{ 1, 8, 9, 16, 17 }) |n| {
        const x = try sc.astype(try sc.broadcast(try sc.scalar(1.0 / 256.0), &.{ 1, n, 256 }), .bfloat16);
        const z = try sc.reshape(x, &.{ n, 256 });
        const ids = try sc.broadcast(picks, &.{ n, 2 });
        const scores = try sc.broadcast(try sc.scalar(0.5), &.{ n, 2, 1 });
        const y = try expertSum(&sc, &cfg, &w, z, ids, scores, .bfloat16, tp.f32Parts(group.tp(0), x));
        const values = try @import("../../sdk/testing/parity.zig").hostF32(y);
        for (0..@intCast(n)) |row| try std.testing.expectEqual(@as(f32, if (n <= 16) 256.25 else 256), values[row * 256]);
    }
}

test "nemochonk tensor: MXFP4 w2 stays F32 through weighting on CPU" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try expectTensorExpertSum(s);
}

test "nemochonk tensor: MXFP4 w2 stays F32 through weighting on Metal" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try expectTensorExpertSum(s);
}

test "nemochonk experts: expertSum fused picks match unfused ops bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const parity = @import("../../sdk/testing/parity.zig");
    const bytes = @import("../../sdk/testing/kernel_contract/metal.zig").bytes;
    var prng = std.Random.DefaultPrng.init(0x7e57);
    const rng = prng.random();
    const E: c_int = 16;
    const P: c_int = 10;
    const latent: c_int = 768;
    const cfg: config.Config = .{ .num_experts = E, .num_experts_per_tok = P };
    var banks = Scope.init(std.testing.allocator, s);
    defer banks.deinit();
    const w: weights.MoeWeights = .{
        .w1 = try testBank(&banks, rng, E, 512, latent),
        .w2 = try testBank(&banks, rng, E, latent, 512),
    };
    for ([_]c_int{ 1, 4, 8 }) |rows| {
        var sc = Scope.init(std.testing.allocator, s);
        defer sc.deinit();
        const ids_buf = try sc.a.alloc(u32, @intCast(rows * P));
        defer sc.a.free(ids_buf);
        for (ids_buf, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % @as(usize, @intCast(E)));
        const z = try sc.keep(try parity.testRandWeightBf16(rng, &.{ rows, latent }, s));
        const id = try sc.keep(mlx.mlx_array_new_data(ids_buf.ptr, &.{ rows, P }, 2, .uint32));
        const wt = try sc.astype(try sc.keep(try parity.testRandWeightBf16(rng, &.{ rows, P, 1 }, s)), .float32);
        const before = kernels.expert_launches;
        const got = try expertSum(&sc, &cfg, &w, z, id, wt, .bfloat16, false);
        try mlx.check(mlx.mlx_array_eval(got));
        try std.testing.expectEqual(before.fused_picks + 2, kernels.expert_launches.fused_picks);
        const x = try sc.reshape(z, &.{ rows, 1, 1, latent });
        const h = try gatherBank(&sc, x, &w.w1, id, .unsorted);
        const act = try clampedRelu2(&sc, h, cfg.activation_tanh_clamp_scale, .bfloat16);
        const y = try gatherBank(&sc, act, &w.w2, id, .unsorted);
        const ref = try sc.sumAxis(try sc.mul(try sc.reshape(try sc.astype(y, .float32), &.{ rows, P, latent }), wt), 1);
        try std.testing.expectEqualSlices(u8, try bytes(ref), try bytes(got));
    }
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const z_host = try sc.a.alloc(f32, @intCast(latent));
    defer sc.a.free(z_host);
    for (z_host, 0..) |*v, i| v.* = if (i % 2 == 0) 256.0 else -256.0;
    z_host[0] = std.math.nan(f32);
    const z_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(z_host.ptr, &.{ 1, latent }, 2, .float32)), .bfloat16);
    var ids_arr: [P]u32 = undefined;
    for (&ids_arr, 0..) |*id, i| id.* = @intCast(i % @as(usize, @intCast(E)));
    const id = try sc.keep(mlx.mlx_array_new_data(&ids_arr, &.{ 1, P }, 2, .uint32));
    const wt = try sc.astype(try sc.keep(try parity.testRandWeightBf16(rng, &.{ 1, P, 1 }, s)), .float32);
    const got = try expertSum(&sc, &cfg, &w, z_bf, id, wt, .bfloat16, false);
    const h = try gatherBank(&sc, try sc.reshape(z_bf, &.{ 1, 1, 1, latent }), &w.w1, id, .unsorted);
    const act = try clampedRelu2(&sc, h, cfg.activation_tanh_clamp_scale, .bfloat16);
    const y = try gatherBank(&sc, act, &w.w2, id, .unsorted);
    const ref = try sc.sumAxis(try sc.mul(try sc.reshape(try sc.astype(y, .float32), &.{ 1, P, latent }), wt), 1);
    const rf = std.mem.bytesAsSlice(f32, try bytes(ref));
    const gf = std.mem.bytesAsSlice(f32, try bytes(got));
    try std.testing.expectEqual(rf.len, gf.len);
    for (rf, gf) |rv, gv| {
        if (std.math.isNan(rv)) try std.testing.expect(std.math.isNan(gv)) else try std.testing.expectEqual(@as(u32, @bitCast(rv)), @as(u32, @bitCast(gv)));
    }
}
