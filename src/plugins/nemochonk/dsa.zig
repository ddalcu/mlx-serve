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
const fusedSdpa256Prefill = @import("../../sdk/blocks/attention/attn256.zig").fusedSdpa256Prefill;
const qsaSelectTopBlocks = @import("../../sdk/blocks/attention/sparse_block/select.zig").qsaSelectTopBlocks;
const config = @import("config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;
const INDEXER_Q_TILE: c_int = 512;

/// Each row's `k` best columns of F32 `[R, N]`, `R <= INDEXER_Q_TILE`, as uint32 `[R, k]`: score down, then position up.
/// MLX's Metal argpartition sorts the whole row, so there the radix select finds the picks and only they are sorted.
/// The select ranks a NaN score first, the sort last.
fn topPicks(sc: *Scope, scores: Array, k: c_int) !Array {
    const sh = mlx.getShape(scores);
    // A few rows, or not many more positions than picks, sort as fast as they select.
    if (sh[0] >= 32 and sh[1] > 2 * k and kernels.useMetal(sc.s)) {
        // The scores already hold the causal mask as -inf, so every column stays selectable, as in the sort.
        const all: [INDEXER_Q_TILE]i32 = @splat(sh[1]);
        const bounds = try sc.fromI32(all[0..@intCast(sh[0])], &.{sh[0]});
        if (try qsaSelectTopBlocks(sc.s, try sc.reshape(scores, &.{ 1, sh[0], sh[1] }), bounds, k)) |raw| {
            const by_position = try sc.reshape(try sc.keep(raw), &.{ sh[0], k });
            var order = mlx.mlx_array_new();
            const by_score = try sc.res(mlx.mlx_argsort_axis(&order, try sc.neg(try sc.takeAlong(scores, by_position, -1)), -1, sc.s), &order);
            return sc.astype(try sc.takeAlong(by_position, by_score, -1), .uint32);
        }
    }
    return sc.slice(try sc.argpartition(try sc.neg(scores), k - 1, -1), 1, 0, k);
}

/// Build `[t, offset + t]` boolean ancestor mask for a draft tree (`true` = visible).
fn buildTreeMask(sc: *Scope, tree: abi.Tree, offset: c_int, t: c_int) !Array {
    const d_cnt: c_int = tree.max_depth + 1;
    const depth: Array = .{ .ctx = tree.depth.ctx };
    const path: Array = .{ .ctx = tree.path.ctx };
    var d_raw = mlx.mlx_array_new();
    const d_idx = try sc.reshape(try sc.res(mlx.mlx_arange(&d_raw, 0.0, @floatFromInt(d_cnt), 1.0, .int32, sc.s), &d_raw), &.{ 1, d_cnt, 1 });
    const depth_3d = try sc.reshape(depth, &.{ t, 1, 1 });
    var v_raw = mlx.mlx_array_new();
    const valid = try sc.res(mlx.mlx_less_equal(&v_raw, d_idx, depth_3d, sc.s), &v_raw);

    var c_raw = mlx.mlx_array_new();
    const col = try sc.reshape(try sc.res(mlx.mlx_arange(&c_raw, 0.0, @floatFromInt(t), 1.0, .int32, sc.s), &c_raw), &.{ 1, 1, t });
    const path_3d = try sc.reshape(path, &.{ t, d_cnt, 1 });
    var eq_raw = mlx.mlx_array_new();
    const eq = try sc.res(mlx.mlx_equal(&eq_raw, col, path_3d, sc.s), &eq_raw);

    var and_raw = mlx.mlx_array_new();
    const both = try sc.res(mlx.mlx_logical_and(&and_raw, valid, eq, sc.s), &and_raw);
    var sum_raw = mlx.mlx_array_new();
    const cnt = try sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.astype(both, .int32), 1, false, sc.s), &sum_raw);
    var gt_raw = mlx.mlx_array_new();
    const anc = try sc.res(mlx.mlx_greater(&gt_raw, cnt, try sc.keep(mlx.mlx_array_new_int(0)), sc.s), &gt_raw);
    if (offset == 0) return anc;
    var ones_raw = mlx.mlx_array_new();
    const prefix = try sc.res(mlx.mlx_ones(&ones_raw, &.{ t, offset }, 2, .bool_, sc.s), &ones_raw);
    return sc.concat(&.{ prefix, anc }, 1);
}

/// Compute Lightning Indexer top-`k_top` causal token indices `[T, k_top]` (uint32) in FP32.
/// Tiles query rows in blocks of `INDEXER_Q_TILE` so score buffers stay bounded (`<= 32 MB` at 16K ctx).
fn selectIndexerTopk(
    sc: *Scope,
    cfg: *const config.Config,
    ix: *const weights.IndexerWeights,
    x: Array,
    wp_pre: ?Array,
    view_k: Array,
    k_col_offset: c_int,
    offset: c_int,
    t: c_int,
    tree_ok: ?Array,
) !Array {
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const k_top: c_int = @intCast(cfg.dsa_topk);

    // q_idx = wq_b(LayerNorm(x, q_input_norm, eps_idx)) -> [T, H_idx, D_idx]
    var qn_raw = mlx.mlx_array_new();
    const q_in = try sc.res(mlx.mlx_fast_layer_norm(&qn_raw, x, ix.q_input_norm_w, ix.q_input_norm_b, cfg.dsa_norm_eps, sc.s), &qn_raw);
    const q_proj = try ix.wq_b.forward(sc, q_in);
    const q_3d = try sc.reshape(q_proj, &.{ t, h_idx, d_idx });

    // weights_proj(x) -> [1, T, H_idx]; fused kernel applies `1 / sqrt(D_idx * H_idx)` + causal mask.
    const wp = wp_pre orelse try ix.weights_proj.forward(sc, x);
    const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.dsa_index_head_dim * cfg.dsa_index_heads)));

    if (t <= INDEXER_Q_TILE) {
        const t_all = mlx.getShape(view_k)[2];
        var scores = try kernels.dsaIndexerScores(sc, q_3d, view_k, k_col_offset, wp, w_scale, if (tree_ok != null) t_all - 1 else offset);
        if (tree_ok) |tm| {
            var w_raw = mlx.mlx_array_new();
            scores = try sc.res(mlx.mlx_where(&w_raw, tm, scores, try sc.scalar(-std.math.inf(f32)), sc.s), &w_raw);
        }
        return topPicks(sc, scores, k_top);
    }
    if (tree_ok != null) return error.TreeExceedsIndexerTile;

    const n_tiles: usize = @intCast(@divTrunc(t + INDEXER_Q_TILE - 1, INDEXER_Q_TILE));
    const parts = try sc.a.alloc(Array, n_tiles);
    defer sc.a.free(parts);
    var q0: c_int = 0;
    var ci: usize = 0;
    while (q0 < t) : (ci += 1) {
        const q1 = @min(q0 + INDEXER_Q_TILE, t);
        const q_tile = try sc.slice(q_3d, 0, q0, q1);
        const w_tile = try sc.slice(wp, 1, q0, q1);
        const scores = try kernels.dsaIndexerScores(sc, q_tile, view_k, k_col_offset, w_tile, w_scale, offset + q0);
        parts[ci] = try topPicks(sc, scores, k_top);
        q0 = q1;
    }
    return sc.concat(parts, 0);
}

const Projections = struct {
    x: Array,
    q: Array,
    k: Array,
    v: Array,
    wp: ?Array,
};

fn slotSlice(sc: *Scope, arr: Array, slots: usize, idx: usize) !Array {
    if (slots == 1) return arr;
    const start: c_int = @intCast(idx);
    return sc.slice(arr, 0, start, start + 1);
}

/// Project the batch together. Each slot has its own KV length and shared indexer result.
pub fn forward(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    input: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    positions: []const u32,
    topk: []?Array,
    parts: []Array,
    f32_parts: bool,
) !Array {
    return forwardTree(sc, cfg, spec, w, input, ops, caches, layer, positions, .{}, topk, parts, f32_parts);
}

pub fn forwardTree(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    input: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    positions: []const u32,
    tree: abi.Tree,
    topk: []?Array,
    parts: []Array,
    f32_parts: bool,
) !Array {
    const sh = mlx.getShape(input);
    const b: c_int = sh[0];
    const t: c_int = sh[1];
    const h_q: c_int = @intCast(cfg.num_attention_heads);
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);

    // 1. Batched QKV (+ optional indexer wk & weights_proj) projections (NoPE).
    const q_dim = h_q * hd;
    const kv_dim = h_kv * hd;
    var q_raw: Array = undefined;
    var k_raw: Array = undefined;
    var v_raw: Array = undefined;
    var ik_raw_pre: ?Array = null;
    var wp_pre: ?Array = null;
    if (w.qkv_proj.w.ctx != null) {
        const all = try w.qkv_proj.forward(sc, input);
        // cuDNN reads 16 bytes at a time. The indexer's four BF16 weights leave alternate rows misaligned.
        const qkv_end = q_dim + 2 * kv_dim;
        const qkv = if (w.qkv_includes_idx and b * t > 1 and
            mlx.cudaAvailable() and mlx.streamOnGpuDevice(sc.s) and
            (@as(usize, @intCast(mlx.getShape(all)[2])) * mlx.mlx_array_itemsize(all)) % 16 != 0)
        blk: {
            const rows = try sc.slice(all, 2, 0, qkv_end);
            var packed_rows = mlx.mlx_array_new();
            break :blk try sc.res(mlx.mlx_contiguous(&packed_rows, rows, false, sc.s), &packed_rows);
        } else all;
        q_raw = try sc.slice(qkv, 2, 0, q_dim);
        k_raw = try sc.slice(qkv, 2, q_dim, q_dim + kv_dim);
        v_raw = try sc.slice(qkv, 2, q_dim + kv_dim, qkv_end);
        if (w.qkv_includes_idx) {
            ik_raw_pre = try sc.slice(all, 2, qkv_end, qkv_end + d_idx);
            wp_pre = try sc.slice(all, 2, qkv_end + d_idx, qkv_end + d_idx + h_idx);
        }
    } else {
        q_raw = try w.wq.forward(sc, input);
        k_raw = try w.wk.forward(sc, input);
        v_raw = try w.wv.forward(sc, input);
    }

    const k = try sc.transpose(try sc.reshape(k_raw, &.{ b, t, h_kv, hd }), &.{ 0, 2, 1, 3 });
    const v = try sc.transpose(try sc.reshape(v_raw, &.{ b, t, h_kv, hd }), &.{ 0, 2, 1, 3 });

    // 2. Pack indexer K into `k` across the whole batch when `sharing == .full`.
    const k_to_cache = if (spec.dsa_sharing == .full) blk: {
        const ix = &w.indexer.?;
        const ik_raw = ik_raw_pre orelse try ix.wk.forward(sc, input);
        var ikn_raw = mlx.mlx_array_new();
        const ikn = try sc.res(mlx.mlx_fast_layer_norm(&ikn_raw, ik_raw, ix.k_norm_w, ix.k_norm_b, cfg.dsa_norm_eps, sc.s), &ikn_raw);
        const ikn_cast = if (mlx.mlx_array_dtype(ikn) == mlx.mlx_array_dtype(k)) ikn else try sc.astype(ikn, mlx.mlx_array_dtype(k));
        const ik_4d = try sc.reshape(ikn_cast, &.{ b, h_kv, t, d_idx });
        break :blk try sc.concat(&.{ k, ik_4d }, 3);
    } else k;

    const proj: Projections = .{ .x = input, .q = q_raw, .k = k_to_cache, .v = v, .wp = wp_pre };
    const slot_tree: abi.Tree = if (caches.len == 1) tree else .{};
    for (caches, positions, 0..) |cache, pos, i| {
        parts[i] = try attend(sc, cfg, spec, w, proj, caches.len, i, ops, cache, layer, pos, slot_tree, &topk[i]);
    }
    return w.wo.partial(sc, if (caches.len == 1) parts[0] else try sc.concat(parts, 0), f32_parts);
}

fn attend(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    proj: Projections,
    slots: usize,
    slot_i: usize,
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: u32,
    tree: abi.Tree,
    shared_topk: *?Array,
) !Array {
    const q_raw = try slotSlice(sc, proj.q, slots, slot_i);
    const k_to_cache = try slotSlice(sc, proj.k, slots, slot_i);
    const v = try slotSlice(sc, proj.v, slots, slot_i);
    const t: c_int = mlx.getShape(q_raw)[1];
    const h_q: c_int = @intCast(cfg.num_attention_heads);
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const none = Array{ .ctx = null };

    var view: abi.KvView = .{};
    if (!ops.append(cache, layer, .{ .ctx = k_to_cache.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = sc.s.ctx }, &view).isOk())
        return error.CacheOpFailed;
    defer ops.release(&view);

    const view_k: Array = .{ .ctx = view.k.ctx };
    const view_v: Array = .{ .ctx = view.v.ctx };
    const t_all: c_int = mlx.getShape(view_k)[2];

    const tree_ok: ?Array = if (tree.table.ctx != null) try buildTreeMask(sc, tree, @intCast(offset), t) else null;

    // 3. Attention: dense causal SDPA when `T_all <= topk` or `sharing == .off`; sparse top-k MQA otherwise.
    const use_sparse = spec.dsa_sharing != .off and t_all > @as(c_int, @intCast(cfg.dsa_topk));
    if (spec.dsa_sharing == .full) {
        if (shared_topk.*) |prev| _ = mlx.mlx_array_free(prev);
        shared_topk.* = null;
        if (use_sparse) {
            const x_slot = try slotSlice(sc, proj.x, slots, slot_i);
            const wp_slot = if (proj.wp) |all| try slotSlice(sc, all, slots, slot_i) else null;
            const idx = try selectIndexerTopk(sc, cfg, &w.indexer.?, x_slot, wp_slot, view_k, hd, @intCast(offset), t, tree_ok);
            shared_topk.* = sc.out(idx);
        }
    }
    if (use_sparse and t > 1) {
        // Fused sparse MQA prefill: zero k_sel/v_sel/logits/probs materialization, reads packed `view_k` directly.
        if (h_kv != 1) return error.SparseMultiKvHeadUnsupported;
        const sel = shared_topk.* orelse return error.MissingSharedIndexerTopk;
        const q_bthd = try sc.reshape(q_raw, &.{ 1, t, h_q, hd });
        const out_bthd = try kernels.dsaSparseMqaPrefill(sc, q_bthd, view_k, view_v, sel, @intCast(offset), sm_scale, tree_ok);
        return sc.reshape(out_bthd, &.{ 1, t, h_q * hd });
    }

    const q = try sc.transpose(try sc.reshape(q_raw, &.{ 1, t, h_q, hd }), &.{ 0, 2, 1, 3 });
    const k_all = if (spec.dsa_sharing == .full) try sc.slice(view_k, 3, 0, hd) else view_k;
    const attn = if (!use_sparse) blk: {
        if (tree_ok) |tm| {
            const mask_4d = try sc.reshape(tm, &.{ 1, 1, t, t_all });
            var a_raw = mlx.mlx_array_new();
            break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_all, view_v, sm_scale, "array", mask_4d, none, false, sc.s), &a_raw);
        }
        const k_stride_aligned = spec.dsa_sharing != .full or @rem(hd + d_idx, 8) == 0;
        if (t > 1 and t_all == @as(c_int, @intCast(offset)) + t and k_stride_aligned) {
            if (try fusedSdpa256Prefill(sc.s, q, k_all, view_v, sm_scale, 0)) |fa| {
                break :blk try sc.keep(fa);
            }
        }
        var a_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_all, view_v, sm_scale, if (t > 1) "causal" else "", none, none, false, sc.s), &a_raw);
    } else blk: {
        // Decode fast path (`t == 1`): gather `[1, h_kv, k_top, hd]` and attend with fused SDPA.
        const k_top: c_int = @intCast(cfg.dsa_topk);
        const sel = shared_topk.* orelse return error.MissingSharedIndexerTopk;
        const idx_1d = try sc.reshape(sel, &.{k_top});
        var ks_raw = mlx.mlx_array_new();
        const k_sel = try sc.res(mlx.mlx_take_axis(&ks_raw, k_all, idx_1d, 2, sc.s), &ks_raw);
        var vs_raw = mlx.mlx_array_new();
        const v_sel = try sc.res(mlx.mlx_take_axis(&vs_raw, view_v, idx_1d, 2, sc.s), &vs_raw);
        var a_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_sel, v_sel, sm_scale, "", none, none, false, sc.s), &a_raw);
    };

    return sc.reshape(try sc.transpose(attn, &.{ 0, 2, 1, 3 }), &.{ 1, t, h_q * hd });
}

const testing = std.testing;

test "nemochonk dsa: the radix select gives argpartition's picks in argpartition's order" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const select = @import("../../sdk/blocks/attention/sparse_block/select.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(53);
    const rng = prng.random();
    // A prompt's last rows, then full tiles.
    for ([_][3]c_int{ .{ 32, 4097, 2048 }, .{ 45, 129, 64 }, .{ 40, 70000, 2048 }, .{ 512, 4097, 2048 }, .{ 512, 24576, 2048 } }) |shape| {
        const rows, const cols, const k = shape;
        errdefer std.debug.print("rows={d} cols={d} k={d}\n", .{ rows, cols, k });
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const n: usize = @intCast(cols);
        const host = try testing.allocator.alloc(f32, @as(usize, @intCast(rows)) * n);
        defer testing.allocator.free(host);
        // Smooth, tied at the cut, coarse, zeros of both signs, then the causal mask with none to a few positions open.
        for (host, 0..) |*v, i| {
            const u = rng.float(f32);
            const row = i / n;
            v.* = switch (row % 5) {
                0 => u * 3 - 1,
                1 => if (u > 0.02) 0 else u,
                2 => @round(u * 9) / 7,
                3 => if (u < 0.4) -0.0 else if (u < 0.99) 0 else u,
                else => if (i % n + 4 < row) u else -std.math.inf(f32),
            };
        }
        const scores = try sc.keep(mlx.mlx_array_new_data(host.ptr, &.{ rows, cols }, 2, .float32));
        const picks = try topPicks(&sc, scores, k);
        // The select keeps a NaN and the sort drops it, so each arm shows that it ran.
        host[n - 1] = std.math.nan(f32);
        const marked = try sc.keep(mlx.mlx_array_new_data(host.ptr, &.{ rows, cols }, 2, .float32));
        const selected = try topPicks(&sc, marked, k);
        select.qsa_select_kernel_override = false;
        defer select.qsa_select_kernel_override = null;
        for ([_]Array{ selected, try topPicks(&sc, marked, k) }, [_]bool{ true, false }) |arm, kept| {
            try mlx.check(mlx.mlx_array_eval(arm));
            try testing.expectEqual(kept, std.mem.findScalar(u32, mlx.mlx_array_data_uint32(arm).?[0..@intCast(k)], @intCast(n - 1)) != null);
        }
        try @import("../../mlx/ops.zig").expectBitEqual(picks, try topPicks(&sc, scores, k));
    }
}
