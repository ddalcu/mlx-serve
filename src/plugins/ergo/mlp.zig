//! Amazon Ergo FFNs: 2-matrix ReLU^2 dense MLP (`down(relu(up(x))^2)`, layer 0) and MoE (layers 1..63) with FP32
//! `sigmoid_topk` routing (`scores + router_bias` selection, unbiased sum-normalized scaled weights), 2-matrix ReLU^2
//! MXFP4/dense routed experts, per-expert FP32 output RMSNorm (`expert_output_norm.scale[e]`), and a ReLU^2 shared
//! expert with FP32 output RMSNorm (`shared_expert_output_norm.scale`).

const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const block = @import("../../sdk/bases/block.zig");
const linear = @import("../../sdk/bases/blocks/linear.zig");
const Bank = @import("../../sdk/bases/blocks/moe.zig").Bank;
const routing = @import("../../sdk/blocks/moe/routing.zig");
const router_kernel = @import("../../sdk/blocks/moe/router_kernel.zig");
const verify_kernels = @import("../../sdk/blocks/moe/verify_kernels.zig");
const gatherExpertMm = @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = linear.Linear;

/// `relu(x)^2` in `x`'s dtype.
pub fn relu2(parent: *Graph, x: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    const zero = try t.scalarLike(x, 0.0);
    return parent.keep(try t.square(try t.maximum(x, zero)));
}

/// 2-matrix ReLU^2 dense MLP (`layers.0.feed_forward.{up,down}`).
pub const DenseMlp = struct {
    pub const kind: block.Kind = .mlp;
    pub const supports_batched_rows = false;
    pub const Weights = struct {
        up: Linear,
        down: Linear,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        var t = c.g.scope();
        defer t.deinit();
        const u = try w.up.forward(&t, x);
        const act = try relu2(&t, u);
        return c.g.keep(try w.down.forward(&t, act));
    }
};

/// Routed ReLU^2 MoE with per-expert output RMSNorm + shared ReLU^2 expert with output RMSNorm.
pub const Moe = struct {
    pub const kind: block.Kind = .mlp;
    pub const supports_batched_rows = false;
    pub const Weights = struct {
        /// FP32 `[hidden, experts]` router kernel (`gate_kernel` pre-cast at load for FP32 accumulation).
        router: Array,
        /// FP32 `[experts]` selection bias added to sigmoid scores.
        router_bias: Array,
        up: Bank,
        down: Bank,
        /// FP32 `[experts, hidden]` per-expert output RMSNorm scale; null when `moe_expert_output_rms_norm == false`.
        expert_output_norm: Array = .{},
        /// Shared FP32 `[hidden]` ones vector for unit RMSNorm before multiplying `expert_output_norm[e]`.
        ones_h: Array,
        shared_up: Linear = .{},
        shared_down: Linear = .{},
        /// FP32 `[hidden]` shared expert output RMSNorm scale; null when disabled.
        shared_norm: Array = .{},
        top_k: c_int,
        experts: c_int,
        inter: c_int,
        route_scale: f32,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const parent = c.g;
        var t = parent.scope();
        defer t.deinit();
        const g = &t;

        const xs = ops.shape(x);
        const B = xs[0];
        const S = xs[1];
        const H = xs[2];
        const dt = ops.dtype(x);

        // Router matmul accumulates in FP32; weights round through branch dtype.
        const logits = try g.matmul(try g.astype(x, .float32), w.router);
        const r = try route(w, g, logits, dt);
        const inds = r[0];
        const scores = r[1];
        const K = w.top_k;
        const total = B * S * K;
        const flat = try g.reshape(inds, &.{total});
        const none = Array{ .ctx = null };

        const experts_out = if (B * S == 1) blk: {
            const x1 = try g.reshape(x, &.{ 1, 1, H });
            const up3 = try expertMm(g, x1, &w.up, none, flat, false);
            const act = try relu2(g, try g.reshape(up3, &.{ K, w.inter }));
            const down3 = try expertMm(g, try g.expandDims(act, -2), &w.down, none, flat, false);
            var down = try g.reshape(down3, &.{ K, H });
            if (w.expert_output_norm.ctx != null)
                down = try applyExpertNorm(g, down, w.ones_h, w.expert_output_norm, flat, c.shared.eps, dt);
            break :blk try g.reshape(down, &.{ B, S, K, H });
        } else blk: {
            var inv: Array = undefined;
            var sorted_inds: Array = undefined;
            var lhs: Array = undefined;
            if (try verify_kernels.moePrefillRoutePack(g.s, flat, K, w.experts)) |p| {
                inv = g.adopt(p.inverse) catch |e| {
                    _ = mlx.mlx_array_free(p.sorted);
                    _ = mlx.mlx_array_free(p.lhs);
                    return e;
                };
                sorted_inds = g.adopt(p.sorted) catch |e| {
                    _ = mlx.mlx_array_free(p.lhs);
                    return e;
                };
                lhs = try g.adopt(p.lhs);
            } else {
                const order = try g.argsort(flat, 0);
                inv = try g.argsort(order, 0);
                sorted_inds = try g.take(flat, order, 0);
                lhs = try g.call(mlx.mlx_floor_divide, .{ order, try g.adopt(mlx.mlx_array_new_int(K)) });
            }
            const x_flat = try g.reshape(x, &.{ B * S, H });
            const x_rep = try g.reshape(try g.take(x_flat, lhs, 0), &.{ total, 1, H });
            const up3 = try expertMm(g, x_rep, &w.up, none, sorted_inds, true);
            const act = try relu2(g, try g.reshape(up3, &.{ total, w.inter }));
            const down3 = try expertMm(g, try g.expandDims(act, -2), &w.down, none, sorted_inds, true);
            var down = try g.reshape(down3, &.{ total, H });
            if (w.expert_output_norm.ctx != null)
                down = try applyExpertNorm(g, down, w.ones_h, w.expert_output_norm, sorted_inds, c.shared.eps, dt);
            const unsorted = try g.take(down, inv, 0);
            break :blk try g.reshape(unsorted, &.{ B, S, K, H });
        };

        // Weighted combine over top-k experts in FP32, then cast back to branch dtype.
        const w_f32 = try g.expandDims(try g.astype(scores, .float32), -1);
        const routed_sum = try g.astype(try g.sum(try g.mul(try g.astype(experts_out, .float32), w_f32), -2, false), dt);

        if (w.shared_up.w.ctx == null) return parent.keep(routed_sum);

        const sh_up = try w.shared_up.forward(g, x);
        const sh_act = try relu2(g, sh_up);
        var sh_down = try w.shared_down.forward(g, sh_act);
        if (w.shared_norm.ctx != null)
            sh_down = try g.astype(try g.rmsNorm(try g.astype(sh_down, .float32), w.shared_norm, c.shared.eps), dt);
        return parent.keep(try g.add(routed_sum, sh_down));
    }
};

/// `ErgoExpertNorm`: `rms_norm(y.float(), eps) * scale[sel]` in FP32, cast back to `out_dt`.
fn applyExpertNorm(parent: *Graph, y: Array, ones_h: Array, scale: Array, sel: Array, eps: f32, out_dt: ops.Dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const normed_unit = try t.rmsNorm(try t.astype(y, .float32), ones_h, eps);
    const s_sel = try t.take(scale, sel, 0);
    return parent.keep(try t.astype(try t.mul(normed_unit, s_sel), out_dt));
}

/// `[inds, scores]` owned by `g`: fused sigmoid+bias router kernel on GPU, else `hy3RoutingChain`.
fn route(w: *const Moe.Weights, g: *Graph, logits: Array, out_dt: ops.Dtype) ![2]Array {
    const r = (try router_kernel.moeRouterTopK(g.s, logits, w.router_bias, w.top_k, .sigmoid_bias, true, w.route_scale, out_dt, 0, 0, null)) orelse
        try routing.hy3RoutingChain(logits, w.router_bias, w.top_k, true, w.route_scale, g.s);
    if (r.gate_logit.ctx != null) _ = mlx.mlx_array_free(r.gate_logit);
    const inds = g.adopt(r.inds) catch |e| {
        _ = mlx.mlx_array_free(r.norm_scores);
        return e;
    };
    const scores = try g.adopt(r.norm_scores);
    return .{ inds, if (ops.dtype(scores) != out_dt) try g.astype(scores, out_dt) else scores };
}

fn expertMm(parent: *Graph, x: Array, bank: *const Bank, lhs: Array, rhs: Array, is_sorted: bool) !Array {
    var t = parent.scope();
    defer t.deinit();
    var y = mlx.mlx_array_new();
    gatherExpertMm(&y, x, bank.w, bank.s, bank.b, lhs, rhs, bank.qp.bits, bank.qp.group_size, bank.qp.mode, is_sorted, t.s) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return parent.keep(try t.adopt(y));
}
