//! The generic routed-expert MLP: a router (softmax top-k renormed, sigmoid + selection-only `expert_bias`,
//! group-limited, or top-k on biased fp32 logits), the experts (one-token fused kernels, the batched-rows kernels,
//! the sorted `gather_qmm` prefill, the stock gather) and an optional shared expert, gated or always added.
//! Serves qwen3_5_moe, laguna, flint, kolibri1, hy_v3 and lfm2_moe as the legacy MoE forward does.
//! copied_from: sdk/blocks/moe/moe.zig (`moeMLP2WithRouter`, `moeRouterLogits`, the shared-expert helpers, without
//! the GLM, tensor-parallel, qwen4 verify-feature, Gemma 4 sigma-MoE and gpt_oss bias arms),
//! sdk/blocks/moe/decode.zig (the decode arms), sdk/blocks/moe/routing.zig (`computeMoeRouting`,
//! `computeHy3Routing`), sdk/blocks/mlp/activations.zig (`computeGeglu`'s silu arms).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const log = @import("../../util/log.zig");
const block = @import("../block.zig");
const linear = @import("linear.zig");
const compiled = @import("compiled.zig");
const QuantParams = @import("../../quant/params.zig").QuantParams;
const quant_abi = @import("../../../abi/quant.zig");
const routing = @import("../../blocks/moe/routing.zig");
const router_kernel = @import("../../blocks/moe/router_kernel.zig");
const moe_decode = @import("../../blocks/moe/decode.zig");
const moe_fp4 = @import("../../blocks/moe/moe_fp4.zig");
const moe_cuda = @import("../../blocks/moe/moe_cuda.zig");
const moe_prefill_cuda = @import("../../blocks/moe/moe_prefill_cuda.zig");
const moe_affine4 = @import("../../blocks/moe/moe_affine4.zig");
const gather_qmv = @import("../../blocks/moe/gather_qmv.zig");
const gather_qmv_rows = @import("../../blocks/moe/gather_qmv_rows.zig");
const gather_qmm_nax = @import("../../blocks/moe/gather_qmm_nax.zig");
const down_reduce = @import("../../blocks/moe/down_reduce.zig");
const verify_kernels = @import("../../blocks/moe/verify_kernels.zig");
const gatherExpertMm = @import("../../blocks/moe/experts.zig").gatherExpertMm;
const verifyQmmNaxAvailable = @import("../../blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const prefillComputeDtype = @import("../../blocks/linear/prefill_dq_gemm.zig").prefillComputeDtype;
const fused_act = @import("../../blocks/mlp/fused_activations.zig");
const clampedSwiGLU = @import("../../blocks/mlp/activations.zig").clampedSwiGLU;
const sigmoidTable = @import("../../blocks/hc/hc_prefill.zig").sigmoidTable;
const routed = @import("../../weights/routed.zig");
const streamed = @import("../../weights/streamed.zig");
const HiddenAct = @import("../../blocks/mlp/activations.zig").HiddenAct;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = linear.Linear;

/// An expert bank `[E, out, in]` and its quant geometry.
pub const Bank = struct {
    w: Array,
    s: Array = .{ .ctx = null },
    b: Array = .{ .ctx = null },
    qp: QuantParams,
    /// ModelOpt NVFP4: each expert's global scale `[E]` on this projection's output; null = none.
    expert_scale: Array = .{ .ctx = null },

    fn a4(bank: *const Bank) moe_affine4.Bank {
        return .{ .w = bank.w, .s = bank.s, .b = bank.b };
    }
};

/// How the router picks and weights the top-k.
pub const Router = union(enum) {
    /// Softmax over the experts, top-k renormalized (qwen3_5_moe).
    softmax,
    /// Sigmoid scores; top-k selected on scores + `expert_bias` `[E]` f32, weighted by the unbiased scores
    /// (laguna, flint, hy_v3, lfm2_moe), group-limited when `n_group > 1`.
    sigmoid_bias: struct { expert_bias: Array, norm: bool, scale: f32, n_group: c_int = 1, topk_group: c_int = 1 },
    /// Top-k on the f32 logits + `expert_bias`, weights sigmoid(logits) (kolibri1; the router weight is f32 `[in, E]`).
    logit_bias: Array,
};

/// Routed experts a quant format runs as one SwiGLU dispatch (`QuantTable.swiglu`, EXL3): its three banks as the
/// format loaded them; the `Bank`s stay unbuilt.
pub const FormatBanks = struct {
    table: *const quant_abi.QuantTable,
    gate: quant_abi.Weight,
    up: quant_abi.Weight,
    down: quant_abi.Weight,
};

/// A model's own router for a MoE layer (`Moe.Weights.router_hook`), for a kernel the block does not hold: `run` gives
/// the layer's routes for `x`, the routed ids and their weights as the stock route gives them (bit for bit, its gate
/// logit included where the stock route folds one), each a new array the block adopts; or null where it does not serve
/// the call, and the block's own route runs.
pub const RouterHook = struct {
    ctx: ?*const anyopaque = null,
    run: *const fn (ctx: ?*const anyopaque, w: *const Moe.Weights, s: ops.Stream, x: Array) anyerror!?routing.MoeRouting,
};

/// The shared expert; `gate_logit` unset = always added.
pub const SharedExpert = struct {
    gate: Linear,
    up: Linear,
    down: Linear,
    /// One logit per token whose sigmoid scales the shared expert (`shared_expert_gate`).
    gate_logit: Linear = .{},
    /// `gate_logit`'s weight as one contiguous `[hidden]` vector: the softmax router kernel dots it in at one row.
    gate_vec: Array = .{ .ctx = null },
    /// Shared expert weights are tensor-sharded across ranks (summed locally with routed experts before one `allSum`).
    tp_sharded: bool = false,

    fn gated(se: *const SharedExpert) bool {
        return se.gate_logit.w.ctx != null;
    }
};

pub const Moe = struct {
    pub const kind: block.Kind = .mlp;
    pub const supports_batched_rows = true;
    pub const Weights = struct {
        router: Linear,
        route: Router,
        gate: Bank,
        up: Bank,
        down: Bank,
        shared: ?SharedExpert = null,
        /// One-expert views of the affine-4 banks the one-token kernels bind.
        bank_views: ?moe_affine4.Views = null,
        top_k: c_int,
        experts: c_int,
        /// A whole-number SwiGLU clamp (0 = none); null = a clamp no kernel serves.
        clamp: ?u32 = 0,
        /// The clamp as the composed chain applies it (`swiglu_limit` with `swiglu_clamp`); 0 = none.
        clamp_limit: f32 = 0,
        /// The routed experts' SwiGLU clamped after the SiLU, min(silu(g), L) * clamp(u, -L, L) (Ling-3.1's
        /// `expert_swiglu_limit_list`); 0 = none. The composed chain applies it (set `clamp` null so no kernel claims the
        /// layer); a bound bank (`streamed`) applies its own.
        limit_out: f32 = 0,
        /// The shared expert's SwiGLU clamped after the SiLU (Ling-3.1's `share_expert_swiglu_limit_list`); 0 = none.
        shared_limit_out: f32 = 0,
        /// The routing chain compiled (`compileRouting`); null = op by op.
        route_fn: compiled.Closure = .{ .ctx = null },
        /// Set: the experts are the format's (`gate`/`up`/`down` unread).
        format_banks: ?FormatBanks = null,
        /// Set: the experts are a streamed bank's (`gate`/`up`/`down` give its quant params only).
        streamed: ?Streamed = null,
        /// ModelOpt NVFP4: each expert's up x down global scale `[E]`, multiplied into its routing weight.
        route_scale: Array = .{ .ctx = null },
        /// A model's own kernel for the routed and shared experts together; tried before the block's arms.
        fused: ?Fused = null,
        /// A model's own router for the layer, tried before the block's route (`RouterHook`); null = the block's.
        router_hook: ?RouterHook = null,
        /// Expert banks are tensor-sharded across `Ctx.tp` (intermediate width split across ranks).
        tp_sharded: bool = false,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (c.tp.active()) {
            if (w.format_banks != null or w.streamed != null or w.fused != null) return error.DistFeatureUnsupported;
            const shared_sharded = if (w.shared) |se| se.tp_sharded else false;
            if (w.tp_sharded) {
                if (w.shared != null and !shared_sharded) return mlpTpReplicatedShared(w, c, x);
                const total = try mlp(w, c.g, x);
                return c.tp.allSum(c.g, total);
            }
            if (shared_sharded) return mlpTpReplicatedRouted(w, c, x);
        }
        return mlp(w, c.g, x);
    }
};

/// Routed experts streamed from an SSD bank (`sdk/weights/streamed.zig`): model layer `layer`'s through `routed`.
pub const Streamed = struct {
    routed: routed.Routed,
    layer: u32,
    /// The next routed layer's router (dense f32 `[hidden, experts]`) and selection bias: a decode call's
    /// `sigmoid(x @ router) + bias` starts that layer's likely reads (`Routed.trunk`'s scores); null = none.
    next: ?struct { router: Array, bias: Array } = null,
};

/// Routes `w`'s experts through the stream's layer `prefix` (the pack's `<prefix>.{switch_mlp,experts}.*`): the banks
/// keep their quant params; their arrays stay the caller's, never read. What the streamed arm does not run (a format's
/// or a model's own expert kernel, one-expert views, non-affine or per-expert-scaled banks) is refused by name.
pub fn bindStreamed(w: *Moe.Weights, x: *streamed.Streamed, prefix: []const u8) !void {
    try admitRouted(w, true);
    const layer = x.layerOf(prefix) orelse return error.StreamedLayerMissing;
    bind(w, x.routedSource(), layer);
}

/// Routes `w`'s experts through model layer `layer` of `r` (an outside quant plugin's bank, `outside.Bank.routed`): the
/// banks keep their quant params, their arrays are never read. Refused by name as `bindStreamed`; a `source` bank runs
/// its own math, so its banks' quant layout is not asked.
pub fn bindRouted(w: *Moe.Weights, r: routed.Routed, layer: u32) !void {
    try admitRouted(w, r.math == .trunk);
    bind(w, r, layer);
}

fn admitRouted(w: *const Moe.Weights, gathers: bool) !void {
    if (w.format_banks != null or w.fused != null or w.bank_views != null or w.route_scale.ctx != null) return error.StreamedExpertsUnsupported;
    if (gathers) inline for (.{ &w.gate, &w.up, &w.down }) |bk| {
        if (bk.qp.mode != .affine) return error.StreamedPackNotAffine;
        if (bk.expert_scale.ctx != null) return error.StreamedExpertScales;
    };
}

fn bind(w: *Moe.Weights, r: routed.Routed, layer: u32) void {
    inline for (.{ &w.gate, &w.up, &w.down }) |bk| bk.* = .{ .w = .{ .ctx = null }, .qp = bk.qp };
    w.streamed = .{ .routed = r, .layer = layer };
}

/// A model's one-kernel MoE at up to `rows` rows (GLM's `moeDecode`): the routed sum plus the shared expert in `x`'s
/// shape, or null to take the block's arms. `limit` is the model's SwiGLU limit as its kernel reads it.
pub const Fused = struct {
    rows: c_int,
    limit: f32 = 0,
    run: *const fn (f: *const Fused, w: *const Moe.Weights, s: ops.Stream, x: Array, inds: Array, scores: Array) anyerror!?Array,
};

// ── routing ──

const RoutePayload = struct { k: c_int, norm: bool, scale: f32, sigmoid: bool, s: ops.Stream };

fn routeBody(p: *const RoutePayload, in: []const Array, out: *[2]Array) anyerror!void {
    const r = if (p.sigmoid)
        try routing.hy3RoutingChain(in[0], in[1], p.k, p.norm, p.scale, p.s)
    else
        try routing.moeRoutingChain(in[0], p.k, p.s);
    out.* = .{ r.inds, r.norm_scores };
}

/// The routing chain compiled per input shape, as the legacy load compiles it (the sigmoid form for a
/// `sigmoid_bias` router).
pub fn compileRouting(w: *const Moe.Weights, s: ops.Stream) compiled.Closure {
    const p: RoutePayload = switch (w.route) {
        .softmax => .{ .k = w.top_k, .norm = true, .scale = 1.0, .sigmoid = false, .s = s },
        .sigmoid_bias => |r| .{ .k = w.top_k, .norm = r.norm, .scale = r.scale, .sigmoid = true, .s = s },
        .logit_bias => return .{ .ctx = null },
    };
    return compiled.compile(RoutePayload, p, 2, routeBody, false);
}

const Routed = struct { inds: Array, scores: Array, gate_logit: ?Array = null };

fn adoptRouting(g: *Graph, r: anytype) !Routed {
    const inds = g.adopt(r.inds) catch |e| {
        _ = mlx.mlx_array_free(r.norm_scores);
        if (r.gate_logit.ctx != null) _ = mlx.mlx_array_free(r.gate_logit);
        return e;
    };
    const scores = g.adopt(r.norm_scores) catch |e| {
        if (r.gate_logit.ctx != null) _ = mlx.mlx_array_free(r.gate_logit);
        return e;
    };
    const gl: ?Array = if (r.gate_logit.ctx != null) try g.adopt(r.gate_logit) else null;
    return .{ .inds = inds, .scores = scores, .gate_logit = gl };
}

/// The layer's routes from its router hook (`Moe.Weights.router_hook`), or null: the block's route runs.
fn hookRouted(w: *const Moe.Weights, g: *Graph, x: Array) !?Routed {
    const h = w.router_hook orelse return null;
    const r = (try h.run(h.ctx, w, g.s, x)) orelse return null;
    return try adoptRouting(g, r);
}

fn routerLogits(w: *const Moe.Weights, parent: *Graph, x: Array) !Array {
    if (w.route != .logit_bias) return w.router.forward(parent, x);
    var t = parent.scope();
    defer t.deinit();
    return parent.keep(try t.matmul(try t.astype(x, .float32), w.router.w));
}

fn route(w: *const Moe.Weights, g: *Graph, logits: Array, fold: ?router_kernel.RouterGate) !Routed {
    switch (w.route) {
        .logit_bias => |bias| {
            if (try router_kernel.moeRouterTopK(g.s, logits, bias, w.top_k, .logit_bias, false, 1.0, .float32, 0, 0, null)) |r| return adoptRouting(g, r);
            return adoptRouting(g, try routing.kolibriRoutingChain(logits, bias, w.top_k, g.s));
        },
        .sigmoid_bias => |r| {
            if (r.n_group > 1) return adoptRouting(g, try routing.groupLimitedRouting(logits, r.expert_bias, w.top_k, r.n_group, r.topk_group, r.norm, r.scale, g.s));
            if (try router_kernel.moeRouterTopK(g.s, logits, r.expert_bias, w.top_k, .sigmoid_bias, r.norm, r.scale, .bfloat16, 0, 0, null)) |f| return adoptRouting(g, f);
            if (w.route_fn.ctx != null) if (try compiled.apply(g, w.route_fn, &.{ logits, r.expert_bias }, 2)) |o| return .{ .inds = o[0], .scores = o[1] };
            return adoptRouting(g, try routing.hy3RoutingChain(logits, r.expert_bias, w.top_k, r.norm, r.scale, g.s));
        },
        .softmax => {
            if (try router_kernel.moeRouterTopK(g.s, logits, .{ .ctx = null }, w.top_k, .softmax, true, 1.0, ops.dtype(logits), 0, 0, fold)) |r| return adoptRouting(g, r);
            if (w.route_fn.ctx != null) if (try compiled.apply(g, w.route_fn, &.{logits}, 2)) |o| return .{ .inds = o[0], .scores = o[1] };
            return adoptRouting(g, try routing.moeRoutingChain(logits, w.top_k, g.s));
        },
    }
}

// ── the MLP ──

/// `act(gate) * up`: SiLU, clamped where the pack clamps.
fn geglu(w: *const Moe.Weights, parent: *Graph, gate: Array, up: Array) !Array {
    return swigluAct(w, parent, gate, up, w.limit_out);
}

/// `geglu` with a clamp after the SiLU at `limit_out` (0 = the layer's own SwiGLU): the routed experts' at `w.limit_out`,
/// the shared expert's at `w.shared_limit_out`.
fn swigluAct(w: *const Moe.Weights, parent: *Graph, gate: Array, up: Array, limit_out: f32) !Array {
    const s = parent.s;
    if (limit_out > 0) return parent.adopt(try swigluClampOut(s, gate, up, limit_out));
    if (w.clamp_limit > 0) {
        if (try fused_act.fusedClampedSwiGLU(s, gate, up, w.clamp_limit)) |y| return parent.adopt(y);
        return parent.adopt(try clampedSwiGLU(s, gate, up, w.clamp_limit));
    }
    if (try fused_act.fusedSwiGLU(s, gate, up)) |y| return parent.adopt(y);
    var t = parent.scope();
    defer t.deinit();
    return parent.keep(try t.mul(try t.mul(gate, try t.sigmoid(gate)), up));
}

/// At one row the shared expert's gate logit rides the softmax router kernel.
fn routerFold(w: *const Moe.Weights, x: Array, logits: Array) ?router_kernel.RouterGate {
    const se = w.shared orelse return null;
    if (w.route != .softmax or !se.gated() or se.gate_vec.ctx == null) return null;
    const lsh = ops.shape(logits);
    var rows: usize = 1;
    for (lsh[0 .. lsh.len - 1]) |d| rows *= @intCast(d);
    if (rows != 1 or mlx.mlx_array_size(x) != mlx.mlx_array_size(se.gate_vec)) return null;
    return .{ .x = x, .w = se.gate_vec };
}

pub fn mlp(w: *const Moe.Weights, parent: *Graph, x: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var r = (try hookRouted(w, g, x)) orelse stock: {
        const logits = try routerLogits(w, g, x);
        break :stock try route(w, g, logits, routerFold(w, x, logits));
    };
    const shared_down: ?Array = if (r.gate_logit != null) try sharedDown(w, g, &w.shared.?, x, false) else null;
    try routeWeights(w, g, &r, x);
    if (w.fused) |*f| {
        const xs = ops.shape(x);
        if (xs[0] * xs[1] <= f.rows) if (try f.run(f, w, g.s, x, r.inds, r.scores)) |y| return parent.keep(try g.adopt(y));
    }
    // A decode-lane call's ungated shared expert built first goes to the source as its hoist: the same ops, the same add.
    const hoist: ?Array = if (hoistsShared(w, rowsOf(x))) try sharedDown(w, g, &w.shared.?, x, false) else null;
    const y = try routedExperts(w, g, x, r, shared_down, null, hoist);
    if (y.shared_fused) return parent.keep(y.sum);
    if (hoist) |h| return parent.keep(try g.add(y.sum, h));
    return parent.keep(try sharedFinish(w, g, x, y.sum, shared_down, r.gate_logit));
}

/// Tensor-parallel MoE where routed experts are sharded across ranks while the shared expert is replicated whole:
/// reduce routed partials with one `allSum`, then add the replicated shared expert once.
fn mlpTpReplicatedShared(w: *const Moe.Weights, c: *Ctx, x: Array) !Array {
    var t = c.g.scope();
    defer t.deinit();
    const g = &t;
    var r = (try hookRouted(w, g, x)) orelse stock: {
        const logits = try routerLogits(w, g, x);
        break :stock try route(w, g, logits, null);
    };
    try routeWeights(w, g, &r, x);
    const y = try routedExperts(w, g, x, r, null, null, null);
    const routed_full = try c.tp.allSum(g, y.sum);
    return c.g.keep(try sharedFinish(w, g, x, routed_full, null, r.gate_logit));
}

/// Tensor-parallel MoE where routed experts are replicated whole while the shared expert is sharded across ranks:
/// reduce only the sharded shared expert partial with one `allSum`, then add it to the replicated routed output.
fn mlpTpReplicatedRouted(w: *const Moe.Weights, c: *Ctx, x: Array) !Array {
    var t = c.g.scope();
    defer t.deinit();
    const g = &t;
    var r = (try hookRouted(w, g, x)) orelse stock: {
        const logits = try routerLogits(w, g, x);
        break :stock try route(w, g, logits, null);
    };
    try routeWeights(w, g, &r, x);
    const y = try routedExperts(w, g, x, r, null, null, null);
    const se = w.shared.?;
    const shared_partial = try sharedDown(w, g, &se, x, false);
    const shared_full = try c.tp.allSum(g, shared_partial);
    if (!se.gated()) return c.g.keep(try g.add(y.sum, shared_full));
    const l = r.gate_logit orelse try se.gate_logit.forward(g, x);
    return c.g.keep(try g.add(y.sum, try g.mul(try g.sigmoid(l), shared_full)));
}

/// Whether `mlp` builds a call's shared expert before its routed call and hands it to the streamed source as its hoist
/// (`Routed.source_hoist`): an ungated shared expert, a source that takes a hoist, and a call of `rows` rows the
/// source's decode lane takes (at most `decode_ids` ids). MLX-free.
pub fn hoistsShared(w: *const Moe.Weights, rows: c_int) bool {
    const st = w.streamed orelse return false;
    if (st.routed.math != .source or st.routed.source_hoist == null) return false;
    const se = w.shared orelse return false;
    if (se.gated() or rows < 1) return false;
    return @as(usize, @intCast(rows)) * @as(usize, @intCast(w.top_k)) <= st.routed.decode_ids;
}

/// The rows of `x` `[.., D]`: every dim but the last.
fn rowsOf(x: Array) c_int {
    const xs = ops.shape(x);
    var n: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| n *= d;
    return n;
}

/// The routes' weights as `mlp` applies them: in `x`'s dtype (the group-limited chain hands them back in f32), times
/// the pack's `route_scale` where it has one.
fn routeWeights(w: *const Moe.Weights, g: *Graph, r: *Routed, x: Array) !void {
    if (ops.dtype(r.scores) != ops.dtype(x)) r.scores = try g.astype(r.scores, ops.dtype(x));
    if (w.route_scale.ctx != null) r.scores = try g.mul(r.scores, try g.call(mlx.mlx_take, .{ w.route_scale, r.inds }));
}

/// `sum` plus the shared expert, gated or not, as `mlp` ends; `down` and `logit` where the caller has them already.
fn sharedFinish(w: *const Moe.Weights, g: *Graph, x: Array, sum: Array, down: ?Array, logit: ?Array) !Array {
    const se = w.shared orelse return sum;
    if (!se.gated()) return g.add(sum, try sharedDown(w, g, &se, x, false));
    const d = down orelse try sharedDown(w, g, &se, x, false);
    const l = logit orelse try se.gate_logit.forward(g, x);
    return g.add(sum, try g.mul(try g.sigmoid(l), d));
}

/// `mlp` split around its routed call, for a prompt whose spans route and finish one at a time while one call takes
/// several spans' rows: `mlpRoute` (the routes, their weights in `x`'s dtype), `routedSum` over the joined rows, then
/// `mlpFinish` on each span's rows of that sum. Op for op `mlp` wherever no router fold, gate logit or model kernel
/// applies; `mlpRoute` refuses where one does.
pub const SpanRoute = struct { inds: Array, scores: Array };

pub fn mlpRoute(w: *const Moe.Weights, parent: *Graph, x: Array) !SpanRoute {
    // `mlp` tries the layer's own kernel at up to `rows` rows: a span it may take is not this split's
    if (w.fused) |f| {
        const xs = ops.shape(x);
        if (xs[0] * xs[1] <= f.rows) return error.MoeSpanFusedArm;
    }
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var r = (try hookRouted(w, g, x)) orelse stock: {
        const logits = try routerLogits(w, g, x);
        if (routerFold(w, x, logits) != null) return error.MoeSpanRouterFold;
        break :stock try route(w, g, logits, null);
    };
    if (r.gate_logit != null) return error.MoeSpanGateLogit;
    try routeWeights(w, g, &r, x);
    return .{ .inds = try parent.keep(r.inds), .scores = try parent.keep(r.scores) };
}

/// `mlp`'s end over `x`'s rows of the routed sum (`sum`, `[B, S, D]`): the shared expert, gated or not, added.
pub fn mlpFinish(w: *const Moe.Weights, parent: *Graph, x: Array, sum: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    return parent.keep(try sharedFinish(w, &t, x, sum, null, null));
}

/// Whether a prompt span of `rows` rows may share one `routedSum` call with other such spans and keep its own call's
/// bytes: the layer's experts are a streamed bank's `.source` arm that declares each prompt row summed by itself
/// (`Routed.rows_independent`, the bank's `Bank.rows_independent`); the span is a prompt call alone (more routed ids
/// than `decode_ids`: a decode-lane span gets the decode kernels' bytes on its own call); and it is too wide for the
/// layer's `fused` arm, so `mlpRoute` serves it. A model joins the spans that pass and runs each other span on its own
/// call. MLX-free.
pub fn spanJoins(w: *const Moe.Weights, rows: c_int) bool {
    if (w.format_banks != null) return false;
    const st = w.streamed orelse return false;
    if (st.routed.math != .source or !st.routed.rows_independent) return false;
    if (rows < 1) return false;
    if (@as(usize, @intCast(rows)) * @as(usize, @intCast(w.top_k)) <= st.routed.decode_ids) return false;
    if (w.fused) |f| if (rows <= f.rows) return false;
    return true;
}

/// Whether one `routedSum` call may take all of several prompt spans' rows joined (`rows`: each span's row count, in
/// order) and give each span its own call's bytes, so `mlpRoute`, one `routedSum` over the joined rows and `mlpFinish`
/// per span equal `mlp` span by span: two spans or more, each of which `spanJoins`. MLX-free: a model checks every layer
/// before it joins one.
pub fn joinServes(w: *const Moe.Weights, rows: []const c_int) bool {
    if (rows.len < 2) return false;
    for (rows) |n| if (!spanJoins(w, n)) return false;
    return true;
}

/// `mlp`'s output at `x`'s last row alone (`[1, S, D]`, S >= 2, gives `[1, 1, D]`), for a call whose other rows are never
/// read (an MTP head's draft step): the route and the ungated shared expert over every row as `mlp` runs them, the
/// format bank's routed experts over the last row only, then `mlp`'s add. Exact where the format sums each row by
/// itself at up to `max_rows` rows (its decode chain); null where `mlp` takes another arm or the call is wider, and the
/// caller runs `mlp`.
pub fn mlpLastRow(w: *const Moe.Weights, parent: *Graph, x: Array, max_rows: c_int) !?Array {
    const fb = w.format_banks orelse return null;
    if (w.fused != null or w.streamed != null or w.route_scale.ctx != null) return null;
    const se = w.shared orelse return null;
    if (se.gated()) return null;
    const xs = ops.shape(x);
    if (xs.len != 3 or xs[0] != 1 or xs[1] < 2 or xs[1] > max_rows) return null;
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    // More than one row: `mlp`'s route takes no gate fold.
    var r = (try hookRouted(w, g, x)) orelse try route(w, g, try routerLogits(w, g, x), null);
    if (r.gate_logit != null) return null;
    if (ops.dtype(r.scores) != ops.dtype(x)) r.scores = try g.astype(r.scores, ops.dtype(x));
    const n = xs[1];
    const last: Routed = .{ .inds = try g.sliceAxis(r.inds, 1, n - 1, n), .scores = try g.sliceAxis(r.scores, 1, n - 1, n) };
    const routed1 = try formatSwiglu(w, &fb, g, try g.sliceAxis(x, 1, n - 1, n), last);
    const sd = try sharedDown(w, g, &se, x, false);
    return try parent.keep(try g.add(routed1, try g.sliceAxis(sd, 1, n - 1, n)));
}

/// `mlp` with each row of one sequence's `x` `[1, S, D]` given its own one-row call's bytes (a verify that must equal
/// serial decode). Over a streamed source (`Routed.math == .source`): the router and the shared expert through
/// `Linear.forwardRows`, the routes over every row, the source called a decode lane of rows at a time where it declares
/// them exact (`Routed.exact_rows`), else a row at a time; the caller keeps its bank in the decode phase. Anything else
/// runs `mlp` a row at a time.
pub fn mlpRows(w: *const Moe.Weights, parent: *Graph, x: Array) !Array {
    const xs = ops.shape(x);
    if (xs[0] * xs[1] <= 1) return mlp(w, parent, x);
    if (xs[0] != 1) return error.MoeRowsOneSequence;
    const st = if (w.streamed) |*v| v else null;
    // One row's softmax router folds a gated shared expert in, and a model's one-kernel arm sums its own way.
    if (st == null or st.?.routed.math != .source or w.fused != null or w.route == .softmax) return eachRowMlp(w, parent, x);
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var r = try route(w, g, try w.router.forwardRows(g, x), null);
    if (ops.dtype(r.scores) != ops.dtype(x)) r.scores = try g.astype(r.scores, ops.dtype(x));
    if (w.route_scale.ctx != null) r.scores = try g.mul(r.scores, try g.call(mlx.mlx_take, .{ w.route_scale, r.inds }));
    const sum = try sourceRows(w, st.?, g, x, r);
    const se = w.shared orelse return parent.keep(sum);
    const down = try sharedDown(w, g, &se, x, true);
    if (!se.gated()) return parent.keep(try g.add(sum, down));
    return parent.keep(try g.add(sum, try g.mul(try g.sigmoid(try se.gate_logit.forwardRows(g, x)), down)));
}

/// `mlp` on each row alone; a streamed row evaluated before the next row's fetch rewrites its slots.
fn eachRowMlp(w: *const Moe.Weights, parent: *Graph, x: Array) !Array {
    const Call = struct {
        w: *const Moe.Weights,
        g: *const Graph,
        fn run(c: @This(), row: Array) anyerror!Array {
            var t = c.g.scope();
            defer t.deinit();
            const y = try mlp(c.w, &t, row);
            if (c.w.streamed != null) try ops.eval(y);
            return t.escape(y);
        }
    };
    return parent.adopt(try linear.eachRows(x, 1, parent.s, Call{ .w = w, .g = parent }, Call.run));
}

/// A streamed source's routed sum with each row given its own call's bytes: calls of the source's decode lane where it
/// declares them exact, else of one row, each evaluated before the next call's fetch.
fn sourceRows(w: *const Moe.Weights, st: *const Streamed, g: *Graph, x: Array, r: Routed) !Array {
    const S = ops.shape(x)[1];
    const K: usize = @intCast(ops.shape(r.inds)[ops.shape(r.inds).len - 1]);
    const lane: c_int = @intCast(@min(st.routed.decode_ids / K, 1 << 16));
    const per: c_int = if (st.routed.exact_rows) @max(1, lane) else 1;
    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(g.a);
    var lo: c_int = 0;
    while (lo < S) : (lo += per) {
        const hi = @min(S, lo + per);
        const rc: Routed = .{ .inds = try g.sliceAxis(r.inds, 1, lo, hi), .scores = try g.sliceAxis(r.scores, 1, lo, hi) };
        const y = try streamedRouted(w, st, g, try g.sliceAxis(x, 1, lo, hi), rc, null, null, false, null);
        if (hi < S) try ops.eval(y.out);
        try outs.append(g.a, y.out);
    }
    return g.concat(outs.items, 1);
}

/// The routed experts' weighted sum `[B, S, D]` for routes `inds` and their weights `scores` (in `x`'s dtype), no
/// shared expert: `mlp`'s arms, as the Routed hook's contract reads them.
pub fn routedSum(w: *const Moe.Weights, parent: *Graph, x: Array, inds: Array, scores: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    return parent.keep((try routedExperts(w, &t, x, .{ .inds = inds, .scores = scores }, null, null, null)).sum);
}

/// Standalone routed sum over `s` (for trunks outside `sdk/bases` that borrow a bound streamed `Moe.Weights`).
pub fn forwardRoutedStreamed(w: *const Moe.Weights, a: std.mem.Allocator, s: ops.Stream, x: Array, inds: Array, scores: Array) !Array {
    var g = Graph.init(a, s);
    defer g.deinit();
    return g.escape(try routedSum(w, &g, x, inds, scores));
}

/// One compact slot bank holding a streamed call's experts and each routed pair's remapped row index.
pub const CallBank = struct { banks: [3]Bank, inds: Array };

/// Fetches a streamed trunk call's experts into a single compact bank owned by `g`; null when the distinct experts
/// exceed one fetch (`routed.max_call_experts`) so the caller falls back to `forwardRoutedStreamed`. Optional
/// `next_logits` is evaluated alongside `inds` in one GPU barrier and forwarded for speculative next-layer lookahead.
pub fn fetchCallBank(w: *const Moe.Weights, g: *Graph, inds: Array, next_logits: ?Array) !?CallBank {
    const st = &(w.streamed orelse return null);
    if (st.routed.math != .trunk) return null;
    if (w.gate.expert_scale.ctx != null or w.up.expert_scale.ctx != null) return error.StreamedExpertScales;
    if (mlx.mlx_array_size(inds) > routed.max_call_ids) return null;
    const sc = if (next_logits) |nl| try g.contiguous(try g.astype(nl, .float32)) else null;
    const ids = try hostIds(g, inds, sc, routed.max_call_ids);
    defer g.a.free(ids);
    if (ids.len == 0 or distinctCount(ids) > routed.max_call_experts) return null;
    const scores: []const f32 = if (sc) |s| (mlx.mlx_array_data_float32(s) orelse return error.NoData)[0..mlx.mlx_array_size(s)] else &.{};
    const sl = try fetchSlotsWith(w, st, ids, scores);
    const sh = ops.shape(inds);
    return try callBank(g, &sl, sh);
}

const Summed = struct { sum: Array, shared_fused: bool };

/// The routed experts' sum; `shared_fused` when the kernel added the shared expert (`shared_down`) itself. `slots`: `w`'s
/// banks hold a streamed call's experts, whose sorted arm runs on the call's slot banks (`sortedSlots`). `hoist`: the
/// shared expert a streamed source's decode call takes (`hoistsShared`).
fn routedExperts(w: *const Moe.Weights, g: *Graph, x: Array, r: Routed, shared_down: ?Array, slots: ?SlotCall, hoist: ?Array) anyerror!Summed {
    const xs = ops.shape(x);
    const B = xs[0];
    const S = xs[1];
    const D = xs[xs.len - 1];
    const K = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    const total: c_int = B * S * K;
    const gq = w.gate.qp;
    const uq = w.up.qp;
    const dq = w.down.qp;
    const has_gate_scale = w.gate.expert_scale.ctx != null;
    const do_sort = B * S > 1 or total >= 64 or has_gate_scale;

    var out: Array = undefined;
    var reduced = false;
    var shared_fused = false;
    const fast_ok = shardedFastDecodeEligible(w);
    const ungated_a4: ?moe_affine4.Ungated = if (B * S != 1 or !fast_ok) null else ungatedA4(w, gq.bits, gq.group_size);
    const fp4_shared: ?moe_affine4.Shared = if (B * S == 1) if (shared_down) |sd| .{ .down = sd, .logit = r.gate_logit.? } else null else null;
    const cuda_fmt = if (mlx.cudaAvailable()) gather_qmv_rows.moeCudaFormat(B * S, gq, uq, dq, true, false, w.up.expert_scale.ctx != null, w.clamp_limit > 0 or w.limit_out > 0) else null;
    if (w.format_banks) |fb| {
        out = try formatSwiglu(w, &fb, g, x, r);
        reduced = true;
    } else if (w.streamed) |*st| {
        const y = try streamedRouted(w, st, g, x, r, shared_down, fp4_shared, cuda_fmt != null and cuda_fmt != .affine4, hoist);
        out = y.out;
        reduced = y.reduced;
        shared_fused = y.shared_fused;
    } else if (fast_ok and moe_decode.moeFp4DecodeEligible(B * S, false, w.clamp, ops.dtype(x), gq.mode, uq.mode, dq.mode) and
        try fp4Decode(w, g, &out, x, r, fp4_shared))
    {
        reduced = true;
        shared_fused = fp4_shared != null;
    } else if (fast_ok and B * S == 1 and (w.clamp orelse 1) == 0 and gq.mode == .affine and uq.mode == .affine and dq.mode == .affine and
        (gq.bits == 3 or gq.bits == 4) and gq.bits == uq.bits and gq.bits == dq.bits and gq.group_size == uq.group_size and gq.group_size == dq.group_size and
        try affine4Decode(w, g, &out, x, r, if (shared_down) |sd| .{ .down = sd, .logit = r.gate_logit.? } else null, ungated_a4))
    {
        reduced = true;
        shared_fused = shared_down != null or ungated_a4 != null;
    } else if (fast_ok and gather_qmv_rows.moeDecodeDispatchArm(B, S, K, false, gather_qmv_rows.rowsDeclineClamp(w.clamp)) == .rows and
        useGatherQmv(w) and w.gate.s.ctx != null and w.up.s.ctx != null and w.down.s.ctx != null and
        try gatherQmvRows(w, g, &out, x, r, D, K, B, S))
    {
        gather_qmv_rows.moeStats().moe_rows_fused_layers +%= 1;
        reduced = true;
    } else if (fast_ok and cuda_fmt != null and try cudaDecode(w, g, &out, x, r, cuda_fmt.?)) {
        reduced = true;
    } else if (do_sort) {
        gather_qmv_rows.moeStats().moe_sorted_layers +%= 1;
        const s = if (slots) |sc| try sortedSlots(w, g, x, r, sc.sl, sc.n, B, S, D, K) else try sorted(w, g, x, r, B, S, D, K);
        out = s.out;
        reduced = s.reduced;
    } else if (fast_ok and B * S == 1 and useGatherQmv(w) and w.gate.s.ctx != null and w.up.s.ctx != null and w.down.s.ctx != null and
        try gatherQmvDecode(w, g, &out, &reduced, x, r, D, K, B, S))
    {} else {
        const x5 = try g.reshape(x, &.{ B, S, 1, 1, D });
        const gate = try g.call(mlx.mlx_squeeze, .{try expertMm(g, x5, &w.gate, .{ .ctx = null }, r.inds, false)});
        const up = try g.call(mlx.mlx_squeeze, .{try expertMm(g, x5, &w.up, .{ .ctx = null }, r.inds, false)});
        const act = try g.expandDims(try geglu(w, g, gate, up), -2);
        out = try g.call(mlx.mlx_squeeze, .{try expertMm(g, act, &w.down, .{ .ctx = null }, r.inds, false)});
    }

    return .{ .sum = if (reduced) out else try g.sum(try g.mul(out, try g.expandDims(r.scores, -1)), -2, false), .shared_fused = shared_fused };
}

/// The format's routed SwiGLU over the top-k, weighted and summed (an outside quant plugin's banks).
fn formatSwiglu(w: *const Moe.Weights, fb: *const FormatBanks, g: *Graph, x: Array, r: Routed) !Array {
    const swiglu = fb.table.swiglu orelse return error.QuantFormatHasNoSwiglu;
    // A clamp after the SiLU goes only to a table that reads it (`QuantTable.clampsOut`).
    const opts: quant_abi.Swiglu = if (w.limit_out > 0)
        (if (fb.table.clampsOut()) .{ .limit_out = w.limit_out } else return error.QuantFormatClampUnsupported)
    else
        .{ .limit = @intCast(w.clamp orelse return error.QuantFormatClampUnsupported) };
    var y: quant_abi.Array = .{};
    const v = swiglu(&fb.gate, &fb.up, &fb.down, .{ .ctx = x.ctx }, .{ .ctx = r.inds.ctx }, .{ .ctx = r.scores.ctx }, &opts, .{ .ctx = g.s.ctx }, &y);
    if (!v.isOk()) return error.QuantFormatSwigluFailed;
    return g.adopt(.{ .ctx = y.ctx });
}

/// The shared expert's rows; `rows`: each row its one-row call's bytes (`Linear.forwardRows`).
fn sharedDown(w: *const Moe.Weights, parent: *Graph, se: *const SharedExpert, x: Array, rows: bool) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    if (!rows) return parent.keep(try se.down.forward(g, try swigluAct(w, g, try se.gate.forward(g, x), try se.up.forward(g, x), w.shared_limit_out)));
    return parent.keep(try se.down.forwardRows(g, try swigluAct(w, g, try se.gate.forwardRows(g, x), try se.up.forwardRows(g, x), w.shared_limit_out)));
}

/// min(silu(g), L) * clamp(u, -L, L) in f32, cast back to `gate`'s dtype: Ling-3.1's SwiGLU on a clamped layer
/// (inclusionAI's modeling_bailing_moe_v3.py; exllamav3's `act_limit` with SiLU). A NaN passes through.
pub fn swigluClampOut(s: mlx.mlx_stream, gate: Array, up: Array, limit: f32) !Array {
    const dt = mlx.mlx_array_dtype(gate);
    var tmp: [10]Array = @splat(mlx.mlx_array_new());
    defer for (tmp) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_astype(&tmp[0], gate, .float32, s));
    try mlx.check(mlx.mlx_astype(&tmp[1], up, .float32, s));
    try mlx.check(mlx.mlx_sigmoid(&tmp[2], tmp[0], s));
    try mlx.check(mlx.mlx_multiply(&tmp[3], tmp[0], tmp[2], s));
    tmp[4] = mlx.mlx_array_new_float(limit);
    tmp[5] = mlx.mlx_array_new_float(-limit);
    try mlx.check(mlx.mlx_minimum(&tmp[6], tmp[3], tmp[4], s));
    try mlx.check(mlx.mlx_clip(&tmp[7], tmp[1], tmp[5], tmp[4], s));
    try mlx.check(mlx.mlx_multiply(&tmp[8], tmp[6], tmp[7], s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, tmp[8], dt, s));
    return out;
}

/// Fast MoE decode kernels require sharded intermediate width to align to `@max(64, group_size)` when TP-sharded;
/// otherwise fall back cleanly to stock `gatherExpertMm` / sorted dispatch.
fn shardedFastDecodeEligible(w: *const Moe.Weights) bool {
    if (!w.tp_sharded) return true;
    if (w.gate.s.ctx == null or w.up.s.ctx == null or w.down.s.ctx == null) return false;
    const gsh = ops.shape(w.gate.w);
    if (gsh.len != 3) return false;
    const inter = gsh[1];
    const gs = w.down.qp.group_size;
    if (gs == 0 or inter <= 0) return false;
    const align_w: c_int = @intCast(@max(@as(u32, 64), gs));
    return @rem(inter, align_w) == 0;
}

/// An ungated shared expert the affine-4 kernels carry: 3- or 4-bit affine at the routed bit-width and group size.
fn ungatedA4(w: *const Moe.Weights, bits: u32, group_size: u32) ?moe_affine4.Ungated {
    if (bits != 3 and bits != 4) return null;
    const se = w.shared orelse return null;
    if (w.tp_sharded != se.tp_sharded) return null;
    if (se.gated() or se.gate.s.ctx == null) return null;
    for ([_]*const Linear{ &se.gate, &se.up, &se.down }) |l| {
        // The kernels read the raw weights: an adapted shared expert (`--lora`) takes `sharedDown`, which adds it.
        if (l.lora_count > 0) return null;
        if (l.mode != .affine or l.bits != bits or l.group_size != group_size) return null;
    }
    if (w.tp_sharded) {
        const gsh = ops.shape(w.gate.w);
        const ssh = ops.shape(se.gate.w);
        if (gsh.len != 3 or ssh.len != 2 or gsh[1] <= 0 or @rem(ssh[0], gsh[1]) != 0) return null;
    }
    return .{
        .gate = .{ .w = se.gate.w, .s = se.gate.s, .b = se.gate.b },
        .up = .{ .w = se.up.w, .s = se.up.s, .b = se.up.b },
        .down = .{ .w = se.down.w, .s = se.down.s, .b = se.down.b },
    };
}

fn useGatherQmv(w: *const Moe.Weights) bool {
    if (w.gate.qp.mode == .gguf) return false;
    if (w.clamp == null) return false;
    if (!gather_qmv.gatherQmvGateUpEnabled()) return false;
    return w.gate.qp.bits == w.up.qp.bits and w.gate.qp.group_size == w.up.qp.group_size and w.gate.qp.mode == w.up.qp.mode;
}

fn expertMm(g: *Graph, x: Array, bank: *const Bank, lhs: Array, rhs: Array, is_sorted: bool) !Array {
    var y = mlx.mlx_array_new();
    gatherExpertMm(&y, x, bank.w, bank.s, bank.b, lhs, rhs, bank.qp.bits, bank.qp.group_size, bank.qp.mode, is_sorted, g.s) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return g.adopt(y);
}

/// Owned by `g`, or false (`out` untouched) when the kernels decline.
fn put(g: *Graph, out: *Array, y: ?Array, shape: []const c_int) !bool {
    const v = y orelse return false;
    out.* = try g.reshape(try g.adopt(v), shape);
    return true;
}

fn fp4Decode(w: *const Moe.Weights, g: *Graph, out: *Array, x: Array, r: Routed, shared: ?moe_affine4.Shared) !bool {
    const xs = ops.shape(x);
    const rows = xs[0] * xs[1];
    const k = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    const x2 = try g.reshape(x, &.{ rows, xs[2] });
    const ind = try g.astype(try g.reshape(r.inds, &.{ rows, k }), .uint32);
    const sc = try g.reshape(r.scores, &.{ rows, k });
    const sigtab = try fused_act.swigluSigTable(g.s, ops.dtype(x), std.heap.c_allocator);
    const scales: moe_fp4.Scales = .{
        .gate = if (w.gate.expert_scale.ctx != null) w.gate.expert_scale else null,
        .up = if (w.up.expert_scale.ctx != null) w.up.expert_scale else null,
        .clamp = w.clamp orelse return false,
    };
    const y = try moe_fp4.decode(g.s, x2, .{ .w = w.gate.w, .s = w.gate.s }, .{ .w = w.up.w, .s = w.up.s }, .{ .w = w.down.w, .s = w.down.s }, w.bank_views, scales, shared, ind, sc, sigtab, w.gate.qp.mode, w.gate.qp.group_size);
    return put(g, out, y, &.{ xs[0], xs[1], xs[2] });
}

fn affine4Decode(w: *const Moe.Weights, g: *Graph, out: *Array, x: Array, r: Routed, shared: ?moe_affine4.Shared, ungated: ?moe_affine4.Ungated) !bool {
    // The sigmoid table covers 16-bit patterns only.
    const xd = ops.dtype(x);
    if (xd != .bfloat16 and xd != .float16) return false;
    const xs = ops.shape(x);
    const k = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    const x1 = try g.reshape(x, &.{xs[2]});
    const ind = try g.astype(try g.reshape(r.inds, &.{k}), .uint32);
    const sc = try g.reshape(r.scores, &.{k});
    const sigtab = try fused_act.swigluSigTable(g.s, xd, std.heap.c_allocator);
    const y = try moe_affine4.decode(g.s, x1, w.gate.a4(), w.up.a4(), w.down.a4(), w.bank_views, shared, null, ungated, ind, sc, sigtab, w.gate.qp.group_size);
    return put(g, out, y, &.{ xs[0], xs[1], xs[2] });
}

fn cudaDecode(w: *const Moe.Weights, g: *Graph, out: *Array, x: Array, r: Routed, fmt: moe_cuda.Format) !bool {
    const xs = ops.shape(x);
    const rows = xs[0] * xs[1];
    const k = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    const x2 = try g.reshape(x, &.{ rows, xs[2] });
    const ind = try g.astype(try g.reshape(r.inds, &.{ rows, k }), .uint32);
    const sc = try g.reshape(r.scores, &.{ rows, k });
    const gscale: ?Array = if (w.gate.expert_scale.ctx != null) w.gate.expert_scale else null;
    const y = try moe_cuda.decode(
        g.s,
        x2,
        .{ .w = w.gate.w, .s = w.gate.s, .b = w.gate.b },
        .{ .w = w.up.w, .s = w.up.s, .b = w.up.b },
        .{ .w = w.down.w, .s = w.down.s, .b = w.down.b },
        gscale,
        ind,
        sc,
        fmt,
        null,
    );
    return put(g, out, y, &.{ xs[0], xs[1], xs[2] });
}

/// The layer's per-expert gate / up scales and whole-number clamp, as the fused decode kernels take them.
fn expertScales(w: *const Moe.Weights) gather_qmv.Scales {
    return .{
        .gate = if (w.gate.expert_scale.ctx != null) w.gate.expert_scale else null,
        .up = if (w.up.expert_scale.ctx != null) w.up.expert_scale else null,
        .clamp = w.clamp.?,
    };
}

fn gatherQmvRows(w: *const Moe.Weights, g: *Graph, out: *Array, x: Array, r: Routed, D: c_int, K: c_int, batch: c_int, seq: c_int) !bool {
    const B = batch * seq;
    if (!down_reduce.gatherQmvDownReduceRowsEligible(HiddenAct.silu, w.gate.qp, w.up.qp, w.down.qp, D)) return false;
    const ind = try g.astype(try g.reshape(r.inds, &.{ B, K }), .uint32);
    const x2 = try g.reshape(x, &.{ B, D });
    const act = try g.adopt((try gather_qmv_rows.gatherQmvGateUpRowsScaled(g.s, x2, w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, ind, w.gate.qp.bits, w.gate.qp.group_size, w.gate.qp.mode, expertScales(w))) orelse return false);
    const sc = try g.reshape(r.scores, &.{ B, K });
    const sum = (try down_reduce.gatherQmvDownReduceRows(g.s, act, w.down.w, w.down.s, w.down.b, ind, sc, w.down.qp.bits, w.down.qp.group_size, w.down.qp.mode, null)) orelse return false;
    const hidden = ops.shape(sum)[1];
    _ = try put(g, out, sum, &.{ batch, seq, hidden });
    if (seq > 1 and !gather_qmv_rows.moe_verify_rows_logged) {
        gather_qmv_rows.moe_verify_rows_logged = true;
        log.info("[moe-rows] verify rows engaged: S={d} K={d}\n", .{ seq, K });
    }
    return true;
}

fn gatherQmvDecode(w: *const Moe.Weights, g: *Graph, out: *Array, reduced: *bool, x: Array, r: Routed, D: c_int, K: c_int, B: c_int, S: c_int) !bool {
    const ind = try g.astype(try g.reshape(r.inds, &.{K}), .uint32);
    const x1 = try g.reshape(x, &.{D});
    const gq = w.gate.qp;
    const uq = w.up.qp;
    const dq = w.down.qp;
    var act: ?Array = null;
    if (gq.bits == uq.bits and gq.group_size == uq.group_size and gq.mode == uq.mode) {
        if (try gather_qmv.gatherQmvGateUpScaled(g.s, x1, w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, ind, gq.bits, gq.group_size, gq.mode, expertScales(w))) |y|
            act = try g.adopt(y);
    }
    if (act == null) {
        const gate2 = try g.adopt((try gather_qmv.gatherQmv(g.s, x1, w.gate.w, w.gate.s, w.gate.b, ind, gq.bits, gq.group_size, gq.mode, false)) orelse return false);
        const up2 = try g.adopt((try gather_qmv.gatherQmv(g.s, x1, w.up.w, w.up.s, w.up.b, ind, uq.bits, uq.group_size, uq.mode, false)) orelse return false);
        const inter = ops.shape(gate2)[1];
        const e = try geglu(w, g, try g.reshape(gate2, &.{ K, 1, inter }), try g.reshape(up2, &.{ K, 1, inter }));
        act = try g.reshape(e, &.{ K, inter });
    }
    const inter = ops.shape(act.?)[1];
    const sc = try g.reshape(r.scores, &.{K});
    if (try down_reduce.gatherQmvDownReduce(g.s, act.?, w.down.w, w.down.s, w.down.b, ind, sc, dq.bits, dq.group_size, dq.mode)) |sum| {
        const hidden = ops.shape(sum)[0];
        _ = try put(g, out, sum, &.{ B, S, hidden });
        reduced.* = true;
        if (!down_reduce.downred_engaged) {
            down_reduce.downred_engaged = true;
            log.info("[moe] fused down+reduce kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, dq.bits, dq.group_size });
        }
        if (!gather_qmv.gqmv_engaged) {
            gather_qmv.gqmv_engaged = true;
            log.info("[moe] gather-qmv kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, gq.bits, gq.group_size });
        }
        return true;
    }
    const down2 = try g.adopt((try gather_qmv.gatherQmv(g.s, act.?, w.down.w, w.down.s, w.down.b, ind, dq.bits, dq.group_size, dq.mode, true)) orelse return false);
    const hidden = ops.shape(down2)[1];
    out.* = try g.reshape(down2, &.{ B, S, K, hidden });
    if (!gather_qmv.gqmv_engaged) {
        gather_qmv.gqmv_engaged = true;
        log.info("[moe] gather-qmv kernel engaged: E_topk={d} inter={d} hidden={d} bits={d} gs={d}\n", .{ K, inter, hidden, gq.bits, gq.group_size });
    }
    return true;
}

/// `w`'s per-expert scale on `y`'s rows (by `sel`), as `scaleExperts`.
fn scaleExperts(parent: *Graph, y: Array, scale: Array, sel: Array) !Array {
    if (scale.ctx == null) return y;
    var t = parent.scope();
    defer t.deinit();
    return parent.keep(try t.mul(y, try t.expandDims(try t.take(scale, sel, 0), -1)));
}

/// mlx-lm's `_gather_sort`: every (token, expert) assignment sorted by expert so consecutive rows read one bank,
/// the down output weighted and summed back in token order.
fn sorted(w: *const Moe.Weights, g: *Graph, x: Array, r: Routed, B: c_int, S: c_int, D: c_int, K: c_int) !Sorted {
    const total = B * S * K;
    const flat = try g.reshape(r.inds, &.{total});
    var inv: Array = undefined;
    var sorted_inds: Array = undefined;
    var lhs: Array = undefined;
    if (try verify_kernels.moePrefillRoutePack(g.s, flat, K, w.experts)) |p| {
        inv = try g.adopt(p.inverse);
        sorted_inds = try g.adopt(p.sorted);
        lhs = try g.adopt(p.lhs);
        if (!route_pack_logged) {
            route_pack_logged = true;
            log.info("[moe] prefill counting-sort route packing engaged (assignments={d})\n", .{total});
        }
    } else {
        const order = try g.argsort(flat, 0);
        inv = try g.argsort(order, 0);
        sorted_inds = try g.take(flat, order, 0);
        lhs = try g.call(mlx.mlx_floor_divide, .{ order, try g.adopt(mlx.mlx_array_new_int(K)) });
    }
    const experts = ops.shape(w.gate.w)[0];
    const row_block = total >= 16 and experts > 0 and @divTrunc(total, experts) >= 4;
    const down = try sortedDown(w, g, try g.reshape(x, &.{ B * S, D }), lhs, &w.gate, &w.up, &w.down, sorted_inds, row_block, true);
    return sortedSum(g, down, inv, r.scores, B, S, K);
}

/// The sorted rows `down` `[n, D]` back in the router's order (`inv`), weighted and summed where the fused kernel serves.
fn sortedSum(g: *Graph, down: Array, inv: Array, scores: Array, B: c_int, S: c_int, K: c_int) !Sorted {
    if (try verify_kernels.moePrefillExpertReduce(g.s, down, inv, scores)) |sum| {
        if (!prefill_reduce_logged) {
            prefill_reduce_logged = true;
            log.info("[moe] fused prefill weighted sum engaged (tokens={d})\n", .{B * S});
        }
        return .{ .out = try g.adopt(sum), .reduced = true };
    }
    const unsorted = try g.take(down, inv, 0);
    return .{ .out = try g.reshape(unsorted, &.{ B, S, K, ops.shape(unsorted)[1] }), .reduced = false };
}

const Sorted = struct { out: Array, reduced: bool, shared_fused: bool = false };

/// One sorted call's down rows `[n, D]` over `gate`/`up`/`down` at rows `idx` (sorted), token `lhs[i]` of `x_flat` for
/// row i: in `blocked` (MLX's row-block class) the NAX kernels where they serve the bank, else gathers of the gathered
/// rows (`is_sorted` on MLX's).
fn sortedDown(w: *const Moe.Weights, g: *Graph, x_flat: Array, lhs: Array, gate: *const Bank, up: *const Bank, down: *const Bank, idx: Array, blocked: bool, is_sorted: bool) !Array {
    const gq = gate.qp;
    const uq = up.qp;
    const n = ops.shape(idx)[0];
    const D = ops.shape(x_flat)[1];
    var act: ?Array = null;
    var mapped_gate: ?Array = null;
    var mapped_up: ?Array = null;
    const nax = verifyQmmNaxAvailable();
    if (blocked and nax and gq.mode == uq.mode and (gq.mode == .affine or gq.mode.isFp4())) {
        const x_tok = try g.reshape(x_flat, &.{ ops.shape(x_flat)[0], 1, D });
        const row_map = try g.astype(lhs, .uint32);
        if (fused_act.swigluFusedEnabled() and w.clamp != null and
            gq.bits == uq.bits and gq.group_size == uq.group_size)
        {
            const sigtab = try sigmoidTable(g.s);
            const esc: gather_qmm_nax.ExpertScales = .{
                .gate = if (gate.expert_scale.ctx != null) gate.expert_scale else null,
                .up = if (up.expert_scale.ctx != null) up.expert_scale else null,
            };
            if (try gather_qmm_nax.sortedGateUpScaled(x_tok, row_map, gate.w, gate.s, gate.b, up.w, up.s, up.b, idx, sigtab, w.clamp.?, esc, gq.bits, gq.group_size, gq.mode.isFp4(), nax, g.s)) |a3| {
                const sh = ops.shape(a3);
                act = try g.reshape(try g.adopt(a3), &.{ sh[0], sh[2] });
            }
        }
        if (act == null) {
            mapped_gate = if (try gather_qmm_nax.sortedGatherMapped(x_tok, row_map, gate.w, gate.s, gate.b, idx, gq.bits, gq.group_size, gq.mode.isFp4(), nax, g.s)) |y| try g.adopt(y) else null;
            mapped_up = if (try gather_qmm_nax.sortedGatherMapped(x_tok, row_map, up.w, up.s, up.b, idx, uq.bits, uq.group_size, uq.mode.isFp4(), nax, g.s)) |y| try g.adopt(y) else null;
            if (mapped_gate == null or mapped_up == null) {
                mapped_gate = null;
                mapped_up = null;
            }
        }
    }
    if (act == null and mapped_gate == null and mlx.cudaAvailable() and w.clamp_limit == 0 and
        up.expert_scale.ctx == null and gq.mode == uq.mode and (gq.mode == .nvfp4 or gq.mode == .mxfp8))
    {
        const row_map = try g.astype(lhs, .uint32);
        const fmt: moe_prefill_cuda.Format = if (gq.mode == .nvfp4) .nvfp4 else .mxfp8;
        const gscale: ?Array = if (gate.expert_scale.ctx != null) gate.expert_scale else null;
        if (try moe_prefill_cuda.gateUp(g.s, x_flat, row_map, idx, gate.w, gate.s, up.w, up.s, gscale, fmt)) |y| act = try g.adopt(y);
    }
    const expert_act = act orelse blk: {
        const x_rep: ?Array = if (mapped_gate == null) try g.reshape(try g.take(x_flat, lhs, 0), &.{ n, 1, D }) else null;
        const none = Array{ .ctx = null };
        const gate3 = mapped_gate orelse try expertMm(g, x_rep.?, gate, none, idx, is_sorted);
        const gate_y = try scaleExperts(g, try rows2(g, gate3, n), gate.expert_scale, idx);
        const up3 = mapped_up orelse try expertMm(g, x_rep.?, up, none, idx, is_sorted);
        const up_y = try scaleExperts(g, try rows2(g, up3, n), up.expert_scale, idx);
        break :blk try geglu(w, g, gate_y, up_y);
    };
    return rows2(g, try expertMm(g, try g.expandDims(expert_act, -2), down, .{ .ctx = null }, idx, is_sorted), n);
}

/// `y` as `[n, width]` (a gather's `[n, 1, width]`, or the NAX kernels' rows).
fn rows2(g: *Graph, y: Array, n: c_int) !Array {
    const sh = ops.shape(y);
    return g.reshape(y, &.{ n, sh[sh.len - 1] });
}

// ── streamed experts ──

/// A call's slot banks (`routed.Fetched`): per bank its gate, up and down at the pack's quant params, and per routed
/// pair (the fetched ids' order) its bank and row.
const Slots = struct { banks: [3]?[3]Bank = @splat(null), kind: []const u8, row: []const u32 };

/// A streamed call's slots and the call's routed pairs, whose count sets the sorted gathers' kernel class.
const SlotCall = struct { sl: *const Slots, n: usize };

/// The routes `inds` as host expert ids (owned by `g.a`), optionally evaluating `extra` in the same GPU barrier.
fn hostIds(g: *Graph, inds: Array, extra: ?Array, max_ids: usize) ![]u16 {
    const host = try g.contiguous(try g.astype(inds, .uint32));
    if (extra) |x| try ops.evalMany(&.{ host, x }) else try mlx.check(mlx.mlx_array_eval(host));
    const n = mlx.mlx_array_size(host);
    if (n > max_ids) return error.StreamedCallTooWide;
    const src = (mlx.mlx_array_data_uint32(host) orelse return error.NoData)[0..n];
    const ids = try g.a.alloc(u16, n);
    for (ids, src) |*d, v| d.* = @intCast(v);
    return ids;
}

/// A decode call's prediction of the next routed layer (`Streamed.next`) as host f32, evaluated with the routes;
/// empty past the decode lane's rows or without a predictor.
fn nextScores(st: *const Streamed, g: *Graph, x: Array, inds: Array) ![]const f32 {
    const nx = st.next orelse return &.{};
    const xs = ops.shape(x);
    const rows = xs[0] * xs[1];
    if (rows > 8) return &.{};
    const sc = try g.add(try g.sigmoid(try g.matmul(try g.astype(try g.reshape(x, &.{ rows, xs[2] }), .float32), nx.router)), nx.bias);
    try ops.evalMany(&.{ sc, inds });
    return (mlx.mlx_array_data_float32(sc) orelse return error.NoData)[0..mlx.mlx_array_size(sc)];
}

fn fetchSlots(w: *const Moe.Weights, st: *const Streamed, ids: []const u16) !Slots {
    return fetchSlotsWith(w, st, ids, &.{});
}

fn fetchSlotsWith(w: *const Moe.Weights, st: *const Streamed, ids: []const u16, scores: []const f32) !Slots {
    const f = try st.routed.math.trunk(st.routed.ctx, st.layer, ids, scores).get();
    var out: Slots = .{ .kind = f.kind, .row = f.row };
    for (f.banks, &out.banks) |maybe, *o| if (maybe) |bk| {
        o.* = .{
            .{ .w = bk.gate.w, .s = bk.gate.scales, .b = bk.gate.biases, .qp = w.gate.qp },
            .{ .w = bk.up.w, .s = bk.up.scales, .b = bk.up.biases, .qp = w.up.qp },
            .{ .w = bk.down.w, .s = bk.down.scales, .b = bk.down.biases, .qp = w.down.qp },
        };
    };
    return out;
}

/// Distinct experts among `ids`.
fn distinctCount(ids: []const u16) usize {
    var seen = std.StaticBitSet(1 << 16).empty;
    for (ids) |e| seen.set(e);
    return seen.count();
}

/// The routed experts of a streamed bank: the source's sum (`source`), or (`trunk`) the in-memory arms run on the call's
/// slots, so each pair's rows and the k-sum's order are the arm's over the in-memory banks: one token and the rows arm
/// on one bank holding the call's experts (`slotArms`), the sorted gathers on the slot banks a group of experts at a
/// time (`sortedGroups`).
fn streamedRouted(w: *const Moe.Weights, st: *const Streamed, g: *Graph, x: Array, r: Routed, shared_down: ?Array, fp4_shared: ?moe_affine4.Shared, cuda: bool, hoist: ?Array) anyerror!Sorted {
    const xs = ops.shape(x);
    const B = xs[0];
    const S = xs[1];
    const D = xs[xs.len - 1];
    const K = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    switch (st.routed.math) {
        .source => |f| {
            const xf = try g.reshape(x, &.{ B * S, D });
            const idx = try g.reshape(r.inds, &.{ B * S, K });
            const wts = try g.reshape(r.scores, &.{ B * S, K });
            const call = if (hoist) |h| st.routed.source_hoist.?(st.routed.ctx, st.layer, xf, idx, wts, h) else f(st.routed.ctx, st.layer, xf, idx, wts);
            const y = try g.adopt(try call.get());
            return .{ .out = try g.reshape(try g.astype(y, ops.dtype(x)), &.{ B, S, D }), .reduced = true };
        },
        .trunk => {},
    }
    if (cuda) return error.StreamedArmUnsupported;
    if (w.gate.expert_scale.ctx != null or w.up.expert_scale.ctx != null) return error.StreamedExpertScales;
    const gq = w.gate.qp;
    const n_total: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(S)) * @as(usize, @intCast(K));
    const one_row = @as(usize, @intCast(B)) * @as(usize, @intCast(S)) == 1;
    const rows_arm = gather_qmv_rows.moeDecodeDispatchArm(B, S, K, false, gather_qmv_rows.rowsDeclineClamp(w.clamp)) == .rows;
    const fp4_dec = moe_decode.moeFp4DecodeEligible(B * S, false, w.clamp, ops.dtype(x), gq.mode, w.up.qp.mode, w.down.qp.mode);
    if (n_total > routed.max_call_ids) {
        if (!one_row and !rows_arm and !fp4_dec) {
            // Wide sorted prefill calls scan all rows per expert group in one pass instead of
            // splitting at `max_call_ids` and re-reading evicted experts on every piece.
            const ids = try hostIds(g, r.inds, null, std.math.maxInt(usize));
            defer g.a.free(ids);
            return sortedGroups(w, st, g, x, r, ids, B, S, D, K);
        }
        return wideCall(w, st, g, x, r, S, K);
    }
    const scores = try nextScores(st, g, x, r.inds);
    const ids = try hostIds(g, r.inds, null, routed.max_call_ids);
    defer g.a.free(ids);
    const n: usize = ids.len;
    if (fp4_dec) {
        const sl = try fetchSlotsWith(w, st, ids, scores);
        if (try fp4DecodeSlots(w, g, x, r, &sl, fp4_shared)) |y| return .{ .out = y, .reduced = true, .shared_fused = fp4_shared != null };
        return slotArms(w, g, x, r, &sl, shared_down, n);
    }
    if (!one_row and !rows_arm) return sortedGroups(w, st, g, x, r, ids, B, S, D, K);
    if (distinctCount(ids) <= routed.max_call_experts) return slotArms(w, g, x, r, &(try fetchSlotsWith(w, st, ids, scores)), shared_down, n);
    return rowChunks(w, st, g, x, r, ids, B, S, D, K);
}

/// A prompt chunk past the bank's pair cap (`routed.max_call_ids`): its rows in calls under the cap, each piece summed
/// over its top-k.
fn wideCall(w: *const Moe.Weights, st: *const Streamed, g: *Graph, x: Array, r: Routed, S: c_int, K: c_int) anyerror!Sorted {
    if (ops.shape(x)[0] != 1) return error.StreamedCallTooWide;
    // Even pieces: a short tail would take a narrower arm's numerics than the rest of the chunk.
    const per: usize = routed.max_call_ids / @as(usize, @intCast(K));
    const rows: usize = @intCast(S);
    const pieces = std.math.divCeil(usize, rows, per) catch unreachable;
    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(g.a);
    for (0..pieces) |c| {
        const lo: c_int = @intCast(rows * c / pieces);
        const hi: c_int = @intCast(rows * (c + 1) / pieces);
        const rc: Routed = .{
            .inds = try g.sliceAxis(r.inds, 1, lo, hi),
            .scores = try g.sliceAxis(r.scores, 1, lo, hi),
            .gate_logit = if (r.gate_logit) |gl| try g.sliceAxis(gl, 1, lo, hi) else null,
        };
        const y = try streamedRouted(w, st, g, try g.sliceAxis(x, 1, lo, hi), rc, null, null, false, null);
        try outs.append(g.a, if (y.reduced) y.out else try g.sum(try g.mul(y.out, try g.expandDims(rc.scores, -1)), -2, false));
    }
    return .{ .out = try g.concat(outs.items, 1), .reduced = true };
}

/// The in-memory arms of `routedExperts` on a bank holding the call's experts (`callBank`), every pair's route its row
/// there; the sorted arm on the slot banks themselves, in the class of the call's `n` pairs.
fn slotArms(w: *const Moe.Weights, g: *Graph, x: Array, r: Routed, sl: *const Slots, shared_down: ?Array, n: usize) anyerror!Sorted {
    const k = ops.shape(r.inds).len;
    const cb = try callBank(g, sl, ops.shape(r.inds)[0..k]);
    var wv = w.*;
    wv.gate = cb.banks[0];
    wv.up = cb.banks[1];
    wv.down = cb.banks[2];
    wv.bank_views = null;
    wv.streamed = null;
    const y = try routedExperts(&wv, g, x, .{ .inds = cb.inds, .scores = r.scores, .gate_logit = r.gate_logit }, shared_down, .{ .sl = sl, .n = n }, null);
    return .{ .out = y.sum, .reduced = true, .shared_fused = y.shared_fused };
}

/// One bank holding the call's experts and each pair's row in it (`shape`: the routes'): the slot bank itself when
/// every pair sits in one, else the call's slots gathered from their banks (a pair's rows are a copy of its slot's).
fn callBank(g: *Graph, sl: *const Slots, shape: []const c_int) !CallBank {
    const n = sl.kind.len;
    const first = sl.kind[0];
    const one = for (sl.kind) |k| {
        if (k != first) break false;
    } else true;
    if (one) return .{ .banks = sl.banks[first].?, .inds = try g.fromSlice(u32, sl.row, shape) };
    const at = try g.a.alloc(u32, n);
    defer g.a.free(at);
    var taken: [3]std.ArrayList(u32) = @splat(.empty);
    defer for (&taken) |*t| t.deinit(g.a);
    for (sl.kind, sl.row, at) |b, row, *o| {
        const i = std.mem.indexOfScalar(u32, taken[b].items, row) orelse blk: {
            try taken[b].append(g.a, row);
            break :blk taken[b].items.len - 1;
        };
        o.* = @intCast(i);
    }
    var base: [3]u32 = undefined;
    var total: u32 = 0;
    for (taken, &base) |t, *bs| {
        bs.* = total;
        total += @intCast(t.items.len);
    }
    for (sl.kind, at) |b, *o| o.* += base[b];
    var banks: [3]Bank = undefined;
    for (&banks, 0..) |*out, p| {
        var parts: [3][3]Array = undefined;
        var np: usize = 0;
        for (sl.banks, taken) |maybe, t| if (t.items.len > 0) {
            const bk = &maybe.?[p];
            const rows = try g.fromSlice(u32, t.items, &.{@intCast(t.items.len)});
            parts[np] = .{ try g.take(bk.w, rows, 0), try g.take(bk.s, rows, 0), if (bk.b.ctx != null) try g.take(bk.b, rows, 0) else .{ .ctx = null } };
            np += 1;
        };
        var cat: [3]Array = undefined;
        for (0..3) |c| {
            if (parts[0][c].ctx == null) {
                cat[c] = .{ .ctx = null };
                continue;
            }
            var list: [3]Array = undefined;
            for (parts[0..np], list[0..np]) |pt, *l| l.* = pt[c];
            cat[c] = try g.concat(list[0..np], 0);
        }
        out.* = .{ .w = cat[0], .s = cat[1], .b = cat[2], .qp = sl.banks[first].?[p].qp };
    }
    return .{ .banks = banks, .inds = try g.fromSlice(u32, at, shape) };
}

/// A call of 2..8 rows whose experts outnumber one fetch: its rows in chunks of at least two (the arm the whole call
/// takes; each row's sum is its own), each fetched, run and evaluated before the next.
fn rowChunks(w: *const Moe.Weights, st: *const Streamed, g: *Graph, x: Array, r: Routed, ids: []const u16, B: c_int, S: c_int, D: c_int, K: c_int) anyerror!Sorted {
    const rows: usize = @intCast(B * S);
    const k: usize = @intCast(K);
    const per = routed.max_call_experts / k;
    if (per < 2) return error.StreamedCallTooWide;
    const chunks = std.math.divCeil(usize, rows, per) catch unreachable;
    const xf = try g.reshape(x, &.{ B * S, D });
    const inds = try g.reshape(r.inds, &.{ B * S, K });
    const scores = try g.reshape(r.scores, &.{ B * S, K });
    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(g.a);
    var lo: usize = 0;
    for (0..chunks) |c| {
        const hi = rows * (c + 1) / chunks;
        const m: c_int = @intCast(hi - lo);
        const sh: [2]c_int = if (B == 1) .{ 1, m } else .{ m, 1 };
        const lo_i: c_int = @intCast(lo);
        const hi_i: c_int = @intCast(hi);
        const rc: Routed = .{
            .inds = try g.reshape(try g.sliceAxis(inds, 0, lo_i, hi_i), &.{ sh[0], sh[1], K }),
            .scores = try g.reshape(try g.sliceAxis(scores, 0, lo_i, hi_i), &.{ sh[0], sh[1], K }),
        };
        const sl = try fetchSlots(w, st, ids[lo * k .. hi * k]);
        const y = try slotArms(w, g, try g.reshape(try g.sliceAxis(xf, 0, lo_i, hi_i), &.{ sh[0], sh[1], D }), rc, &sl, null, ids.len);
        const yr = try g.reshape(y.out, &.{ m, D });
        try mlx.check(mlx.mlx_array_eval(yr));
        try outs.append(g.a, yr);
        lo = hi;
    }
    return .{ .out = try g.reshape(try g.concat(outs.items, 0), &.{ B, S, D }), .reduced = true };
}

/// True when prefill would cast or promote any slot bank's full scales/biases tensor (unsafe with concurrent prefetch).
fn bankCastsPrefill(xd: mlx.mlx_dtype, banks: [3]?[3]Bank) bool {
    for (banks) |mb| if (mb) |bk| {
        for (bk) |proj| {
            if (prefillComputeDtype(xd, proj.qp.mode, proj.b.ctx != null) != xd) return true;
            if (proj.s.ctx != null and ops.dtype(proj.s) != xd) return true;
            if (proj.b.ctx != null and ops.dtype(proj.b) != xd) return true;
        }
    };
    return false;
}

/// `sorted` on a streamed bank: the call's distinct experts a fetch's worth at a time, each group's pairs gathered on its
/// slot banks in the class of the whole call (`slotDown`) and evaluated before the next group's fetch, the rows put back
/// in the router's order and weighted and summed as `sorted` does.
fn sortedGroups(w: *const Moe.Weights, st: *const Streamed, g: *Graph, x: Array, r: Routed, ids: []const u16, B: c_int, S: c_int, D: c_int, K: c_int) anyerror!Sorted {
    const a = g.a;
    const n = ids.len;
    var experts = std.StaticBitSet(1 << 16).empty;
    for (ids) |e| experts.set(e);
    const x_flat = try g.reshape(x, &.{ B * S, D });
    const order = try a.alloc(u32, n);
    defer a.free(order);
    const g_kind = try a.alloc(u8, n);
    defer a.free(g_kind);
    const g_row = try a.alloc(u32, n);
    defer a.free(g_row);
    const slot_idx = try a.alloc(u8, 1 << 16);
    defer a.free(slot_idx);
    const distinct_all = try a.alloc(u16, experts.count());
    defer a.free(distinct_all);
    var it = experts.iterator(.{});
    var d_len: usize = 0;
    while (it.next()) |e| : (d_len += 1) distinct_all[d_len] = @intCast(e);
    var parts: std.ArrayList(Array) = .empty;
    defer parts.deinit(a);
    var at: usize = 0;
    errdefer st.routed.settle() catch {};
    var g_off: usize = 0;
    while (g_off < d_len) : (g_off += routed.max_call_experts) {
        const g_end = @min(g_off + routed.max_call_experts, d_len);
        const cur_ids = distinct_all[g_off..g_end];
        var group = std.StaticBitSet(1 << 16).empty;
        for (cur_ids, 0..) |e, di| {
            group.set(e);
            slot_idx[e] = @intCast(di);
        }
        const f = try fetchSlots(w, st, cur_ids);
        const first = at;
        for (ids, 0..) |e, i| if (group.isSet(e)) {
            const di = slot_idx[e];
            order[at] = @intCast(i);
            const off = at - first;
            g_kind[off] = f.kind[di];
            g_row[off] = f.row[di];
            at += 1;
        };
        const sl: Slots = .{ .kind = g_kind[0 .. at - first], .row = g_row[0 .. at - first], .banks = f.banks };
        var t = g.scope();
        defer t.deinit();
        const d = try slotDown(w, &t, x_flat, &sl, order[first..at], n, K);
        // Overlap the next expert group's SSD reads with this group's GPU matmuls.
        if (g_end < d_len and !bankCastsPrefill(ops.dtype(x), f.banks)) if (st.routed.prefetch_fn) |pf| {
            const next_end = @min(g_end + routed.max_call_experts, d_len);
            try pf(st.routed.ctx, st.layer, distinct_all[g_end..next_end]).get();
        };
        try mlx.check(mlx.mlx_array_eval(d));
        try parts.append(a, try g.adopt(t.escape(d)));
    }
    const inv = try a.alloc(u32, n);
    defer a.free(inv);
    for (order, 0..) |p, j| inv[p] = @intCast(j);
    return sortedSum(g, try g.concat(parts.items, 0), try g.fromSlice(u32, inv, &.{@intCast(n)}), r.scores, B, S, K);
}

/// The slot banks present, in order, and each pair's index among them (`kinds`).
fn presentBanks(sl: *const Slots, list: *[3][3]Bank, kinds: []u32) usize {
    var at: [3]u32 = undefined;
    var n: usize = 0;
    for (sl.banks, 0..) |maybe, b| if (maybe) |bk| {
        list[n] = bk;
        at[b] = @intCast(n);
        n += 1;
    };
    for (kinds, sl.kind[0..kinds.len]) |*k, b| k.* = at[b];
    return n;
}

fn fp4DecodeSlots(w: *const Moe.Weights, g: *Graph, x: Array, r: Routed, sl: *const Slots, shared: ?moe_affine4.Shared) !?Array {
    const xs = ops.shape(x);
    const rows = xs[0] * xs[1];
    const k = ops.shape(r.inds)[ops.shape(r.inds).len - 1];
    const n: usize = @intCast(rows * k);
    var list: [3][3]Bank = undefined;
    const kinds = try g.a.alloc(u32, n);
    defer g.a.free(kinds);
    const nb = presentBanks(sl, &list, kinds);
    var fp: [3][3]moe_fp4.Bank = undefined;
    for (list[0..nb], fp[0..nb]) |bk, *o| o.* = .{ .{ .w = bk[0].w, .s = bk[0].s }, .{ .w = bk[1].w, .s = bk[1].s }, .{ .w = bk[2].w, .s = bk[2].s } };
    const x2 = try g.reshape(x, &.{ rows, xs[2] });
    const sc = try g.reshape(r.scores, &.{ rows, k });
    const sigtab = try fused_act.swigluSigTable(g.s, ops.dtype(x), std.heap.c_allocator);
    const y = try moe_fp4.decodeBanks(g.s, x2, fp[0..nb], try g.fromSlice(u32, kinds, &.{ rows, k }), .{ .clamp = w.clamp.? }, shared, try g.fromSlice(u32, sl.row[0..n], &.{ rows, k }), sc, sigtab, w.gate.qp.mode, w.gate.qp.group_size);
    const v = y orelse return null;
    return try g.reshape(try g.adopt(v), &.{ xs[0], xs[1], xs[2] });
}

/// `sorted` over the slot banks for a call of `n` pairs.
fn sortedSlots(w: *const Moe.Weights, g: *Graph, x: Array, r: Routed, sl: *const Slots, n: usize, B: c_int, S: c_int, D: c_int, K: c_int) !Sorted {
    const pairs = try g.a.alloc(u32, sl.kind.len);
    defer g.a.free(pairs);
    for (pairs, 0..) |*p, i| p.* = @intCast(i);
    const down = try slotDown(w, g, try g.reshape(x, &.{ B * S, D }), sl, pairs, n, K);
    return sortedSum(g, down, try g.arange(0, @floatFromInt(pairs.len), 1, .uint32), r.scores, B, S, K);
}

/// The down rows `[pairs.len, D]` of a call's pairs `pairs` (flat router indices, pair i at slot `sl.kind[i]` /
/// `sl.row[i]`), in `pairs`' order, each gather in the kernel class `sorted` takes for the whole call of `n` pairs. MLX
/// and the NAX gathers choose it by rows per expert, `n / E` over a bank of `E` rows, and within a class a row's sums are
/// its own. In the row-block class (`q = n / experts` >= 4) a bank's pairs run, sorted by row, in calls of `B` pairs
/// with `B / E` = q (padded with an active pinned row from the bank); below it, unsorted (the per-pair kernel, as MLX
/// runs a sorted call there).
fn slotDown(w: *const Moe.Weights, g: *Graph, x_flat: Array, sl: *const Slots, pairs: []const u32, n: usize, K: c_int) !Array {
    const a = g.a;
    const m = pairs.len;
    const q: usize = n / @as(usize, @intCast(w.experts));
    const blocked = n >= 16 and q >= 4;
    const inv = try a.alloc(u32, m);
    defer a.free(inv);
    const own = try a.alloc(u32, m);
    defer a.free(own);
    var parts: std.ArrayList(Array) = .empty;
    defer parts.deinit(a);
    var at: u32 = 0;
    for (sl.banks, 0..) |maybe, b| if (maybe) |*bk| {
        var cnt: usize = 0;
        for (0..m) |i| if (sl.kind[i] == b) {
            own[cnt] = @intCast(i);
            cnt += 1;
        };
        if (cnt == 0) continue;
        std.sort.block(u32, own[0..cnt], sl.row, struct {
            fn lt(rows: []const u32, p: u32, o: u32) bool {
                return rows[p] < rows[o];
            }
        }.lt);
        const E: usize = @intCast(ops.shape(bk[0].w)[0]);
        // Keep the row-block kernel class (`q_bank >= 4` and at least 16 rows on tiny banks)
        // without padding a sparse group up to the full call's `q * E` (e.g. 256 * 64 = 16,384).
        const q_min = @max(@as(usize, 4), std.math.divCeil(usize, 16, E) catch unreachable);
        const q_bank = if (blocked) @min(q, @max(q_min, cnt / E)) else q;
        const lo = @max(q_bank * E, 16);
        const hi = if (blocked) (q_bank + 1) * E - 1 else cnt;
        if (blocked and hi < lo) return error.StreamedBankTooFewRows;
        var off: usize = 0;
        while (off < cnt) {
            const take_n = @min(hi, cnt - off);
            const pad = if (blocked and take_n < lo) lo - take_n else 0;
            const calls = pad + take_n;
            const tok_rows = try a.alloc(u32, 2 * calls);
            defer a.free(tok_rows);
            @memset(tok_rows, 0);
            // Pad with an active, pinned row from this bank (avoiding unconditional row-0 padding during prefetch).
            if (pad > 0) @memset(tok_rows[calls..][0..pad], sl.row[own[off]]);
            for (own[off..][0..take_n], pad..) |i, j| {
                tok_rows[j] = pairs[i] / @as(u32, @intCast(K));
                tok_rows[calls + j] = sl.row[i];
                inv[i] = at + @as(u32, @intCast(j));
            }
            const c: c_int = @intCast(calls);
            const lhs = try g.fromSlice(u32, tok_rows[0..calls], &.{c});
            const idx = try g.fromSlice(u32, tok_rows[calls..], &.{c});
            try parts.append(a, try sortedDown(w, g, x_flat, lhs, &bk[0], &bk[1], &bk[2], idx, blocked, blocked));
            at += @intCast(calls);
            off += take_n;
        }
    };
    return g.take(try g.concat(parts.items, 0), try g.fromSlice(u32, inv, &.{@intCast(m)}), 0);
}

var route_pack_logged = false;
var prefill_reduce_logged = false;

test "moe: swigluClampOut is min(silu(g), L) * clamp(u, -L, L) at Ling-3.1's L = 10, a NaN passing through" {
    const s = mlx.mlx_default_cpu_stream_new();
    const g = [_]f32{ -20, -1, 0, 0.5, 3, 12, 40, std.math.nan(f32) };
    const u = [_]f32{ -30, -10, 7, 2, -11, 9, 30, 1 };
    const ga = mlx.mlx_array_new_data(&g, &[_]c_int{g.len}, 1, .float32);
    defer _ = mlx.mlx_array_free(ga);
    const ua = mlx.mlx_array_new_data(&u, &[_]c_int{u.len}, 1, .float32);
    defer _ = mlx.mlx_array_free(ua);
    const y = try swigluClampOut(s, ga, ua, 10);
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
    const got = mlx.mlx_array_data_float32(y).?[0..g.len];
    for (g, u, got) |gv, uv, yv| {
        if (std.math.isNan(gv)) {
            try std.testing.expect(std.math.isNan(yv));
            continue;
        }
        const gd: f64 = gv;
        const silu = gd / (1 + @exp(-gd));
        const want = @min(silu, 10.0) * std.math.clamp(@as(f64, uv), -10.0, 10.0);
        try std.testing.expectApproxEqAbs(want, @as(f64, yv), 1e-4 * @max(1.0, @abs(want)));
    }
}

fn testBank(g: *Graph, experts: c_int, n: c_int, k: c_int, qp: QuantParams, seed: u64) !Bank {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.05, key });
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, w, mlx.mlx_optional_int.some(@intCast(qp.group_size)), mlx.mlx_optional_int.some(@intCast(qp.bits)), @tagName(qp.mode), .{ .ctx = null }, g.s));
    const b: Array = if (mlx.mlx_vector_array_size(q) > 2) try g.call(mlx.mlx_vector_array_get, .{ q, 2 }) else .{ .ctx = null };
    return .{ .w = try g.call(mlx.mlx_vector_array_get, .{ q, 0 }), .s = try g.call(mlx.mlx_vector_array_get, .{ q, 1 }), .b = b, .qp = qp };
}

test "moe: experts clamped after the SiLU (limit_out) decline the CUDA fused decode, which does not apply the clamp" {
    if (!mlx.cudaAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const D = 256;
    const I = 128;
    const E = 8;
    const key = try g.call(mlx.mlx_random_key, .{7});
    const router = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ D, E }, 2, .bfloat16, 0, 0.1, key });
    const bias = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{E}, 1, .float32, 0, 0.1, key });
    const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 1, D }, 3, .bfloat16, 0, 1, key });
    for ([_]QuantParams{ .{ .mode = .mxfp8, .bits = 8, .group_size = 32 }, .{ .bits = 4, .group_size = 64 } }) |qp| {
        var w: Moe.Weights = .{
            .router = .{ .w = router },
            .route = .{ .sigmoid_bias = .{ .expert_bias = bias, .norm = true, .scale = 2.5 } },
            .gate = try testBank(&g, E, I, D, qp, 1),
            .up = try testBank(&g, E, I, D, qp, 2),
            .down = try testBank(&g, E, D, I, qp, 3),
            .top_k = 2,
            .experts = E,
        };
        // The plain SwiGLU takes the fused arm, so the clamped layer below reaches the same branch.
        const before = moe_cuda.served;
        _ = try mlp(&w, &g, x);
        try testing.expectEqual(before + 1, moe_cuda.served);
        // As a Ling-3.1 layer loads: no kernel claims the clamp and clamp_limit stays 0.
        w.clamp = null;
        w.limit_out = 0.05;
        _ = try mlp(&w, &g, x);
        try testing.expectEqual(before + 1, moe_cuda.served);
    }
}

/// A streamed source whose routed sum is each row times its routing weights' sum; it counts its calls and their rows.
const RowsSource = struct {
    var calls: u32 = 0;
    var widest: c_int = 0;
    fn rows(_: *anyopaque, _: u32, x: Array, _: Array, wts: Array) routed.Ret(Array) {
        return routed.Ret(Array).of(sum(x, wts));
    }
    fn sum(x: Array, wts: Array) !Array {
        calls += 1;
        widest = @max(widest, ops.shape(x)[0]);
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        return g.escape(try g.mul(try g.astype(x, .float32), try g.sum(try g.astype(wts, .float32), -1, true)));
    }
    fn settle(_: *anyopaque) routed.Ret(void) {
        return .{};
    }
    fn of(exact: bool) routed.Routed {
        return .{ .ctx = @ptrCast(&calls), .math = .{ .source = &rows }, .settle_fn = &settle, .decode_ids = 4, .exact_rows = exact };
    }
};

fn testAffine(g: *Graph, prng: *std.Random.DefaultPrng, out: c_int, in: c_int) !Linear {
    const buf = try g.a.alloc(f32, @intCast(out * in));
    defer g.a.free(buf);
    for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, try g.astype(try g.fromSlice(f32, buf, &.{ out, in }), .bfloat16), mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{ .ctx = null }, g.s));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, q, i));
        p.* = try g.adopt(t);
    }
    return .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 4, .group_size = 64 };
}

test "moe: mlpRows over a streamed source gives each row its one-row mlp's bytes, the source called a lane at a time only where it declares the lane exact" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(5);
    const D = 128;
    const E = 8;
    const S = 5;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    for (&bias) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    var w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .streamed = .{ .routed = RowsSource.of(false), .layer = 0 },
    };
    var xbuf: [S * D]f32 = @splat(0);
    for (&xbuf) |*v| v.* = prng.random().floatNorm(f32);
    const x = try g.astype(try g.fromSlice(f32, &xbuf, &.{ 1, S, D }), .bfloat16);
    // Each want row from a buffer of its own, through the one-row mlp a serial decode step runs.
    var want: [S]Array = undefined;
    for (&want, 0..) |*o, r| o.* = try mlp(&w, &g, try g.astype(try g.fromSlice(f32, xbuf[r * D ..][0..D], &.{ 1, 1, D }), .bfloat16));
    const all = try g.concat(&want, 1);
    // A lane of 4 ids at top-2 is 2 rows: 5 rows in calls of 2, 2 and 1 where declared exact, else 5 calls of one.
    for ([_]bool{ false, true }) |exact| {
        w.streamed = .{ .routed = RowsSource.of(exact), .layer = 0 };
        RowsSource.calls = 0;
        RowsSource.widest = 0;
        try ops.expectBitEqual(try mlpRows(&w, &g, x), all);
        try testing.expectEqual(@as(u32, if (exact) 3 else S), RowsSource.calls);
        try testing.expectEqual(@as(c_int, if (exact) 2 else 1), RowsSource.widest);
    }
}

/// `RowsSource` that takes a hoist: the same sum, the hoists it was handed counted.
const HoistSource = struct {
    var hoists: u32 = 0;
    fn rows(ctx: *anyopaque, layer: u32, x: Array, idx: Array, wts: Array, hoist: Array) routed.Ret(Array) {
        if (hoist.ctx != null) hoists += 1;
        return RowsSource.rows(ctx, layer, x, idx, wts);
    }
    fn of() routed.Routed {
        var r = RowsSource.of(false);
        r.source_hoist = &rows;
        return r;
    }
};

test "moe: a decode-lane call over a source that takes a hoist hands it the shared expert and keeps mlp's bytes; a wider call does not" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const D = 128;
    const E = 8;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    for (&bias) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    var w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
    };
    // The decode lane is 4 ids at top-2: 1 and 2 rows take the hoist, 3 rows do not.
    for ([_]c_int{ 1, 2, 3 }) |n| {
        const buf = try g.a.alloc(f32, @intCast(n * D));
        defer g.a.free(buf);
        for (buf) |*v| v.* = prng.random().floatNorm(f32);
        const x = try g.astype(try g.fromSlice(f32, buf, &.{ 1, n, D }), .bfloat16);
        w.streamed = .{ .routed = RowsSource.of(false), .layer = 0 };
        const want = try mlp(&w, &g, x);
        w.streamed = .{ .routed = HoistSource.of(), .layer = 0 };
        HoistSource.hoists = 0;
        try ops.expectBitEqual(try mlp(&w, &g, x), want);
        try testing.expectEqual(@as(u32, if (n <= 2) 1 else 0), HoistSource.hoists);
    }
}

test "moe: hoistsShared only for an ungated shared expert, a source that takes a hoist and a call its decode lane takes" {
    const t = std.testing;
    const none: Array = .{ .ctx = null };
    const bank: Bank = .{ .w = none, .qp = .{ .bits = 3, .group_size = 64 } };
    var source: routed.Routed = .{ .ctx = &JoinSeams.ctx, .math = .{ .source = &JoinSeams.source }, .settle_fn = &JoinSeams.settle, .decode_ids = 32 };
    source.source_hoist = &JoinSeams.hoisted;
    const shared: SharedExpert = .{ .gate = .{}, .up = .{}, .down = .{} };
    var w: Moe.Weights = .{ .router = .{}, .route = .softmax, .gate = bank, .up = bank, .down = bank, .shared = shared, .top_k = 8, .experts = 288, .streamed = .{ .routed = source, .layer = 3 } };
    // 4 rows x 8 ids = decode_ids: a decode or verify window; 5 rows is a prompt call
    try t.expect(hoistsShared(&w, 1) and hoistsShared(&w, 4));
    try t.expect(!hoistsShared(&w, 5) and !hoistsShared(&w, 0));
    // a gated shared expert (its sigmoid gate scales it) and no shared expert keep the stock order
    w.shared.?.gate_logit = .{ .w = .{ .ctx = @ptrCast(&JoinSeams.ctx) } };
    try t.expect(!hoistsShared(&w, 1));
    w.shared = null;
    try t.expect(!hoistsShared(&w, 1));
    w.shared = shared;
    // a source that takes no hoist, the trunk's own gathers, and resident experts: none
    w.streamed.?.routed.source_hoist = null;
    try t.expect(!hoistsShared(&w, 1));
    w.streamed.?.routed.source_hoist = &JoinSeams.hoisted;
    w.streamed.?.routed.math = .{ .trunk = &JoinSeams.trunkMath };
    try t.expect(!hoistsShared(&w, 1));
    w.streamed = null;
    try t.expect(!hoistsShared(&w, 1));
}

test "moe: spans routed apart, one routed call over their joined rows, then each span's finish equal mlp span by span" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(9);
    const D = 128;
    const E = 8;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    for (&bias) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    const w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .streamed = .{ .routed = RowsSource.of(false), .layer = 0 },
    };
    const spans = [_]c_int{ 3, 9, 20 };
    var xs: [spans.len]Array = undefined;
    var want: [spans.len]Array = undefined;
    var routes: [spans.len]SpanRoute = undefined;
    for (&xs, &want, &routes, spans) |*x, *o, *r, n| {
        const buf = try g.a.alloc(f32, @intCast(n * D));
        defer g.a.free(buf);
        for (buf) |*v| v.* = prng.random().floatNorm(f32);
        x.* = try g.astype(try g.fromSlice(f32, buf, &.{ 1, n, D }), .bfloat16);
        o.* = try mlp(&w, &g, x.*);
        r.* = try mlpRoute(&w, &g, x.*);
    }
    var inds: [spans.len]Array = undefined;
    var scores: [spans.len]Array = undefined;
    for (routes, &inds, &scores) |r, *i, *s| {
        i.* = r.inds;
        s.* = r.scores;
    }
    RowsSource.calls = 0;
    const sum = try routedSum(&w, &g, try g.concat(&xs, 1), try g.concat(&inds, 1), try g.concat(&scores, 1));
    try testing.expectEqual(@as(u32, 1), RowsSource.calls);
    var at: c_int = 0;
    for (xs, want, spans) |x, o, n| {
        try ops.expectBitEqual(try mlpFinish(&w, &g, x, try g.sliceAxis(sum, 1, at, at + n)), o);
        at += n;
    }
}

/// A streamed layer's seams, never called: `joinServes` reads which arm a layer's weights name.
const JoinSeams = struct {
    var ctx: u8 = 0;
    fn source(_: *anyopaque, _: u32, _: Array, _: Array, _: Array) routed.Ret(Array) {
        return .{};
    }
    fn hoisted(_: *anyopaque, _: u32, _: Array, _: Array, _: Array, _: Array) routed.Ret(Array) {
        return .{};
    }
    fn trunkMath(_: *anyopaque, _: u32, _: []const u16, _: []const f32) routed.Ret(routed.Fetched) {
        return .{};
    }
    fn settle(_: *anyopaque) routed.Ret(void) {
        return .{};
    }
    fn fused(_: *const Fused, _: *const Moe.Weights, _: ops.Stream, _: Array, _: Array, _: Array) anyerror!?Array {
        return null;
    }
};

test "moe: prompt spans join one routed call only on a streamed source that declares independent rows, every span a prompt call off the fused arm" {
    const t = std.testing;
    const none: Array = .{ .ctx = null };
    const bank: Bank = .{ .w = none, .qp = .{ .bits = 3, .group_size = 64 } };
    const source: routed.Routed = .{ .ctx = &JoinSeams.ctx, .math = .{ .source = &JoinSeams.source }, .settle_fn = &JoinSeams.settle, .decode_ids = 128, .rows_independent = true };
    var w: Moe.Weights = .{ .router = .{}, .route = .softmax, .gate = bank, .up = bank, .down = bank, .top_k = 8, .experts = 288, .streamed = .{ .routed = source, .layer = 3 } };
    // a 16K prompt's last chunk and its 31-row held-back span; three spans of a whole-prompt pass
    try t.expect(joinServes(&w, &.{ 16_356, 31 }));
    try t.expect(joinServes(&w, &.{ 2048, 2048, 512 }));
    // one span is no join; an empty span is no span
    try t.expect(!joinServes(&w, &.{16_356}));
    try t.expect(!joinServes(&w, &.{ 16_356, 0 }));
    // a span the bank's decode lane takes alone (16 rows x 8 ids = decode_ids) gets the decode kernels' bytes there
    try t.expect(!joinServes(&w, &.{ 16_356, 16 }));
    try t.expect(joinServes(&w, &.{ 16_356, 17 }));
    // a source that does not declare independent rows: a row's bytes may depend on the call's other rows
    w.streamed.?.routed.rows_independent = false;
    try t.expect(!joinServes(&w, &.{ 16_356, 31 }));
    w.streamed.?.routed.rows_independent = true;
    // a model kernel of up to 20 rows: a span it would take is not `mlpRoute`'s
    w.fused = .{ .rows = 20, .limit = 10, .run = &JoinSeams.fused };
    try t.expect(joinServes(&w, &.{ 40, 21 }));
    try t.expect(!joinServes(&w, &.{ 40, 20 }));
    w.fused = null;
    // the trunk's own gathers on fetched slots, and resident experts: no joined source call
    w.streamed.?.routed.math = .{ .trunk = &JoinSeams.trunkMath };
    try t.expect(!joinServes(&w, &.{ 40, 31 }));
    w.streamed = null;
    try t.expect(!joinServes(&w, &.{ 40, 31 }));
}

test "moe: in a list of prompt spans one short span alone fails spanJoins, and joinServes over the whole list stays false" {
    const t = std.testing;
    const none: Array = .{ .ctx = null };
    const bank: Bank = .{ .w = none, .qp = .{ .bits = 3, .group_size = 64 } };
    const source: routed.Routed = .{ .ctx = &JoinSeams.ctx, .math = .{ .source = &JoinSeams.source }, .settle_fn = &JoinSeams.settle, .decode_ids = 64, .rows_independent = true };
    var w: Moe.Weights = .{ .router = .{}, .route = .softmax, .gate = bank, .up = bank, .down = bank, .top_k = 8, .experts = 288, .streamed = .{ .routed = source, .layer = 3 } };
    // a whole-prompt pass's spans: two chunks, a remainder of 5 rows (5 x 8 ids = 40, a decode-lane call alone), the tail
    const spans = [_]c_int{ 16_384, 16_384, 5, 31 };
    for (spans) |n| try t.expectEqual(n != 5, spanJoins(&w, n));
    try t.expect(!joinServes(&w, &spans));
    // the eligible spans join; the short one runs on its own call
    try t.expect(joinServes(&w, &.{ 16_384, 16_384, 31 }));
    // 8 rows x 8 ids = decode_ids: still the decode lane's
    try t.expect(!spanJoins(&w, 8) and spanJoins(&w, 9));
    // a layer that cannot join: no span joins
    w.streamed.?.routed.rows_independent = false;
    for (spans) |n| try t.expect(!spanJoins(&w, n));
}

test "moe: a mixed span list, joined where spans join and alone where they do not, equals one routed call per span bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    const D = 128;
    const E = 8;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    for (&bias) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    var src = RowsSource.of(false);
    src.rows_independent = true;
    const w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .streamed = .{ .routed = src, .layer = 0 },
    };
    // [long, short, long]: the 2-row span's 4 routed ids are the source's decode lane (decode_ids 4)
    const spans = [_]c_int{ 9, 2, 7 };
    var xs: [spans.len]Array = undefined;
    var routes: [spans.len]SpanRoute = undefined;
    for (&xs, &routes, spans) |*x, *r, n| {
        const buf = try g.a.alloc(f32, @intCast(n * D));
        defer g.a.free(buf);
        for (buf) |*v| v.* = prng.random().floatNorm(f32);
        x.* = try g.astype(try g.fromSlice(f32, buf, &.{ 1, n, D }), .bfloat16);
        r.* = try mlpRoute(&w, &g, x.*);
    }
    try testing.expect(spanJoins(&w, spans[0]) and !spanJoins(&w, spans[1]) and spanJoins(&w, spans[2]));
    try testing.expect(joinServes(&w, &.{ spans[0], spans[2] }) and !joinServes(&w, &spans));
    // arm 2: one routed call per span
    RowsSource.calls = 0;
    var apart: [spans.len]Array = undefined;
    for (&apart, xs, routes) |*o, x, r| o.* = try routedSum(&w, &g, x, r.inds, r.scores);
    const calls_apart = RowsSource.calls;
    // arm 1: the joinable spans in one call, the short one alone
    RowsSource.calls = 0;
    const joined = try routedSum(&w, &g, try g.concat(&.{ xs[0], xs[2] }, 1), try g.concat(&.{ routes[0].inds, routes[2].inds }, 1), try g.concat(&.{ routes[0].scores, routes[2].scores }, 1));
    const short = try routedSum(&w, &g, xs[1], routes[1].inds, routes[1].scores);
    try testing.expectEqual(calls_apart - 1, RowsSource.calls);
    try ops.expectBitEqual(try g.sliceAxis(joined, 1, 0, spans[0]), apart[0]);
    try ops.expectBitEqual(short, apart[1]);
    try ops.expectBitEqual(try g.sliceAxis(joined, 1, spans[0], spans[0] + spans[2]), apart[2]);
    // and each span's mlp, finished on its rows of the sum
    try ops.expectBitEqual(try mlpFinish(&w, &g, xs[1], short), try mlp(&w, &g, xs[1]));
    try ops.expectBitEqual(try mlpFinish(&w, &g, xs[2], try g.sliceAxis(joined, 1, spans[0], spans[0] + spans[2])), try mlp(&w, &g, xs[2]));
}

test "moe: mlpRoute serves a span wider than the layer's fused arm, and refuses one it would take" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(13);
    const D = 128;
    const E = 8;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    const w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .streamed = .{ .routed = RowsSource.of(false), .layer = 0 },
        .fused = .{ .rows = 4, .limit = 10, .run = &JoinSeams.fused },
    };
    for ([_]c_int{ 4, 9 }) |n| {
        const buf = try g.a.alloc(f32, @intCast(n * D));
        defer g.a.free(buf);
        for (buf) |*v| v.* = prng.random().floatNorm(f32);
        const x = try g.astype(try g.fromSlice(f32, buf, &.{ 1, n, D }), .bfloat16);
        if (n <= 4) {
            try testing.expectError(error.MoeSpanFusedArm, mlpRoute(&w, &g, x));
            continue;
        }
        const r = try mlpRoute(&w, &g, x);
        try ops.expectBitEqual(try mlpFinish(&w, &g, x, try routedSum(&w, &g, x, r.inds, r.scores)), try mlp(&w, &g, x));
    }
}

/// A router hook that hands back fixed routes (`inds`, `scores`), or declines; `calls` counts its calls.
const FixedRouter = struct {
    var calls: u32 = 0;
    var serve = true;
    var inds: Array = .{ .ctx = null };
    var scores: Array = .{ .ctx = null };
    fn run(_: ?*const anyopaque, _: *const Moe.Weights, _: ops.Stream, _: Array) anyerror!?routing.MoeRouting {
        calls += 1;
        if (!serve) return null;
        var i = mlx.mlx_array_new();
        var s = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&i, inds));
        try mlx.check(mlx.mlx_array_set(&s, scores));
        return .{ .inds = i, .norm_scores = s };
    }
};

test "moe: softmax router preserves ordered ids and bf16 rounding at E=256 K=8" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const testing = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try testing.expect(mlx.streamOnGpuDevice(s));
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const E = 256;
    const K = 8;
    const w: Moe.Weights = .{
        .router = undefined,
        .gate = undefined,
        .up = undefined,
        .down = undefined,
        .route = .softmax,
        .top_k = K,
        .experts = E,
    };

    const old = router_kernel.moe_router_fused_override;
    router_kernel.moe_router_fused_override = true;
    defer router_kernel.moe_router_fused_override = old;

    var values: [2 * E]f32 = @splat(0);
    @memset(values[0..E], -100);
    values[255] = 0;
    @memset(values[32..40], -1);
    const ids = [_]u32{ 255, 32, 33, 34, 35, 36, 37, 38, 0, 1, 2, 3, 4, 5, 6, 7 };
    // Row 0 sums to 0.91015625 with bf16 rounding after each add, versus 0.90625 with a single final round.
    var weights: [2 * K]f32 = @splat(0.125);
    weights[0] = 0.279296875;
    @memset(weights[1..K], 0.1025390625);
    for ([_]c_int{ 1, 2 }) |rows| {
        const n: usize = @intCast(rows);
        const shape = [_]c_int{ 1, rows, K };
        const logits = try g.astype(try g.fromSlice(f32, values[0 .. n * E], &.{ 1, rows, E }), .bfloat16);
        const got = try route(&w, &g, logits, null);
        try ops.expectBitEqual(got.inds, try g.fromSlice(u32, ids[0 .. n * K], &shape));
        try ops.expectBitEqual(got.scores, try g.astype(try g.fromSlice(f32, weights[0 .. n * K], &shape), .bfloat16));
    }
}

test "moe: a layer's router hook decides its routes in mlp and mlpRoute, and a declining hook leaves the stock route" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(17);
    const D = 128;
    const E = 8;
    const S = 6;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    var w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .streamed = .{ .routed = RowsSource.of(false), .layer = 0 },
    };
    var xb: [S * D]f32 = undefined;
    for (&xb) |*v| v.* = prng.random().floatNorm(f32);
    const x = try g.astype(try g.fromSlice(f32, &xb, &.{ 1, S, D }), .bfloat16);
    const stock = try mlp(&w, &g, x);
    // routes no stock router gives: experts 7 and 0 on every row, weights 0.75 and 0.25
    var ib: [S * 2]i32 = undefined;
    var sb: [S * 2]f32 = undefined;
    for (0..S) |i| {
        ib[2 * i] = 7;
        ib[2 * i + 1] = 0;
        sb[2 * i] = 0.75;
        sb[2 * i + 1] = 0.25;
    }
    FixedRouter.inds = try g.astype(try g.fromSlice(i32, &ib, &.{ 1, S, 2 }), .uint32);
    FixedRouter.scores = try g.astype(try g.fromSlice(f32, &sb, &.{ 1, S, 2 }), .bfloat16);
    w.router_hook = .{ .run = &FixedRouter.run };
    FixedRouter.calls = 0;
    FixedRouter.serve = true;
    const hooked = try mlp(&w, &g, x);
    try ops.expectBitEqual(hooked, try mlpFinish(&w, &g, x, try routedSum(&w, &g, x, FixedRouter.inds, FixedRouter.scores)));
    const r = try mlpRoute(&w, &g, x);
    try ops.expectBitEqual(r.inds, FixedRouter.inds);
    try ops.expectBitEqual(r.scores, FixedRouter.scores);
    try testing.expectEqual(@as(u32, 2), FixedRouter.calls);
    // a hook that declines: mlp is the stock route's, bit for bit
    FixedRouter.serve = false;
    try ops.expectBitEqual(try mlp(&w, &g, x), stock);
    try testing.expectEqual(@as(u32, 3), FixedRouter.calls);
}

/// A format's bank whose routed sum is row-local (each row's input times its routes' summed weights): `swiglu` alone
/// is read; the table's other entries are never called.
const RowLocalFormat = struct {
    var rows_seen: c_int = 0;
    fn swiglu(_: *const quant_abi.Weight, _: *const quant_abi.Weight, _: *const quant_abi.Weight, x: quant_abi.Array, _: quant_abi.Array, scores: quant_abi.Array, _: *const quant_abi.Swiglu, _: quant_abi.Stream, out: *quant_abi.Array) callconv(.c) quant_abi.Verdict {
        const xa: Array = .{ .ctx = x.ctx };
        const sh = ops.shape(xa);
        rows_seen = sh[sh.len - 2];
        const y = rowLocal(xa, .{ .ctx = scores.ctx }) catch return .{ .code = .failed };
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
    fn rowLocal(x: Array, scores: Array) !Array {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        return g.escape(try g.mul(try g.astype(x, .float32), try g.sum(try g.astype(scores, .float32), -1, true)));
    }
    fn claims(_: quant_abi.Str, _: quant_abi.Str) callconv(.c) quant_abi.Claim {
        return .no;
    }
    fn validate(_: quant_abi.Str, _: quant_abi.Str, _: *const quant_abi.PackDir) callconv(.c) quant_abi.Verdict {
        return .ok;
    }
    fn bill(_: quant_abi.Str, _: quant_abi.Str, _: u64) callconv(.c) u64 {
        return 0;
    }
    fn open(_: *quant_abi.LoadCtx) callconv(.c) quant_abi.Verdict {
        return .ok;
    }
    fn close(_: *quant_abi.LoadCtx) callconv(.c) void {}
    fn load(_: *const quant_abi.LoadCtx, _: quant_abi.Str, _: u32, _: *quant_abi.Weight) callconv(.c) quant_abi.Verdict {
        return .ok;
    }
    fn release(_: *quant_abi.Weight) callconv(.c) void {}
    fn matmul(_: *const quant_abi.Weight, _: quant_abi.Array, _: quant_abi.Stream, _: *quant_abi.Array) callconv(.c) quant_abi.Verdict {
        return .{ .code = .failed };
    }
    fn moeCall(_: *const quant_abi.Weight, _: quant_abi.Array, _: quant_abi.Array, _: quant_abi.Array, _: bool, _: quant_abi.Stream, _: *quant_abi.Array) callconv(.c) quant_abi.Verdict {
        return .{ .code = .failed };
    }
    const table: quant_abi.QuantTable = .{ .name = .of("row-local"), .claims = &claims, .validate = &validate, .bill = &bill, .open = &open, .close = &close, .load_tensor = &load, .load_bank = &load, .release = &release, .matmul = &matmul, .moe = &moeCall, .swiglu = &swiglu };
};

test "moe: mlpLastRow over a format bank that sums each row by itself is mlp's last row, the bank called on that row alone" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(23);
    const D = 128;
    const E = 8;
    const S = 5;
    var router: [D * E]f32 = @splat(0);
    for (&router) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var bias: [E]f32 = @splat(0);
    for (&bias) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const unbuilt: Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    var w: Moe.Weights = .{
        .router = .{ .w = try g.astype(try g.fromSlice(f32, &router, &.{ D, E }), .bfloat16) },
        .route = .{ .sigmoid_bias = .{ .expert_bias = try g.fromSlice(f32, &bias, &.{E}), .norm = true, .scale = 2.5 } },
        .gate = unbuilt,
        .up = unbuilt,
        .down = unbuilt,
        .shared = .{ .gate = try testAffine(&g, &prng, 64, D), .up = try testAffine(&g, &prng, 64, D), .down = try testAffine(&g, &prng, D, 64) },
        .top_k = 2,
        .experts = E,
        .format_banks = .{ .table = &RowLocalFormat.table, .gate = .{}, .up = .{}, .down = .{} },
    };
    var xb: [S * D]f32 = undefined;
    for (&xb) |*v| v.* = prng.random().floatNorm(f32);
    const x = try g.astype(try g.fromSlice(f32, &xb, &.{ 1, S, D }), .bfloat16);
    const full = try mlp(&w, &g, x);
    const last = (try mlpLastRow(&w, &g, x, 8)).?;
    try testing.expectEqual(@as(c_int, 1), RowLocalFormat.rows_seen);
    try ops.expectBitEqual(last, try g.sliceAxis(full, 1, S - 1, S));
    // wider than the decode chain's rows, one row, or another arm: the caller runs mlp
    try testing.expect((try mlpLastRow(&w, &g, x, 4)) == null);
    try testing.expect((try mlpLastRow(&w, &g, try g.sliceAxis(x, 1, 0, 1), 8)) == null);
    w.route_scale = try g.fromSlice(f32, &bias, &.{E});
    try testing.expect((try mlpLastRow(&w, &g, x, 8)) == null);
}

test "moe: wide streamed sorted call fetches each distinct expert group once and matches resident" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(41);
    const D = 64;
    const I = 64;
    const E = 64;
    const K = 8;
    // 2049 * 8 = 16392 > routed.max_call_ids (16384): wideCall would split into 2 pieces (4 fetches).
    const S = 2049;
    const qp: QuantParams = .{ .bits = 4, .group_size = 64 };
    const gate = try testBank(&g, E, I, D, qp, 1);
    const up = try testBank(&g, E, I, D, qp, 2);
    const down = try testBank(&g, E, D, I, qp, 3);
    const Mock = struct {
        gate: Bank,
        up: Bank,
        down: Bank,
        calls: usize = 0,
        max_distinct: usize = 0,
        prefetches: usize = 0,
        last_prefetch_len: usize = 0,
        prefetch_before_second: bool = false,
        kind: [routed.max_call_ids]u8 = @splat(0),
        row: [routed.max_call_ids]u32 = undefined,

        fn fetch(ctx: *anyopaque, _: u32, ids: []const u16, _: []const f32) routed.Ret(routed.Fetched) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            var seen = std.StaticBitSet(1 << 16).empty;
            for (ids) |e| seen.set(e);
            self.max_distinct = @max(self.max_distinct, seen.count());
            if (seen.count() > routed.max_call_experts) return .of(error.StreamedCallTooWide);
            for (ids, 0..) |e, i| self.row[i] = e;
            var banks: [3]?routed.Banks = @splat(null);
            banks[0] = .{
                .gate = .{ .w = self.gate.w, .scales = self.gate.s, .biases = self.gate.b },
                .up = .{ .w = self.up.w, .scales = self.up.s, .biases = self.up.b },
                .down = .{ .w = self.down.w, .scales = self.down.s, .biases = self.down.b },
            };
            return .of(.{ .kind = self.kind[0..ids.len], .row = self.row[0..ids.len], .banks = banks });
        }
        fn prefetch(ctx: *anyopaque, _: u32, ids: []const u16) routed.Ret(void) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.prefetch_before_second = self.calls == 1;
            self.prefetches += 1;
            self.last_prefetch_len = ids.len;
            return .of({});
        }
        fn settle(_: *anyopaque) routed.Ret(void) {
            return .of({});
        }
    };
    var mock: Mock = .{ .gate = gate, .up = up, .down = down };
    var w: Moe.Weights = .{
        .router = .{ .w = .{ .ctx = null } },
        .route = .softmax,
        .gate = gate,
        .up = up,
        .down = down,
        .top_k = K,
        .experts = E,
    };
    var xb: [S * D]f32 = undefined;
    for (&xb) |*v| v.* = prng.random().floatNorm(f32) * 0.2;
    const x = try g.astype(try g.fromSlice(f32, &xb, &.{ 1, S, D }), .bfloat16);
    var inds_buf: [S * K]i32 = undefined;
    var sc_buf: [S * K]f32 = undefined;
    for (0..S) |t| {
        var sum_s: f32 = 0;
        for (0..K) |j| {
            inds_buf[t * K + j] = @intCast((t * 3 + j * 7) % E);
            const s = 0.2 + prng.random().float(f32);
            sc_buf[t * K + j] = s;
            sum_s += s;
        }
        for (0..K) |j| sc_buf[t * K + j] /= sum_s;
    }
    const r: Routed = .{
        .inds = try g.fromSlice(i32, &inds_buf, &.{ 1, S, K }),
        .scores = try g.astype(try g.fromSlice(f32, &sc_buf, &.{ 1, S, K }), .bfloat16),
    };
    const prefill_dq_gemm = @import("../../blocks/linear/prefill_dq_gemm.zig");
    const saved_f16 = prefill_dq_gemm.f16_prefill_override;
    defer prefill_dq_gemm.f16_prefill_override = saved_f16;
    prefill_dq_gemm.f16_prefill_override = false;
    const ref = (try routedExperts(&w, &g, x, r, null, null, null)).sum;
    const st: Streamed = .{
        .routed = .{ .ctx = &mock, .math = .{ .trunk = Mock.fetch }, .settle_fn = Mock.settle, .prefetch_fn = Mock.prefetch },
        .layer = 0,
    };
    w.streamed = st;
    const got = (try routedExperts(&w, &g, x, r, null, null, null)).sum;
    // 64 experts in groups of 48 => 2 fetches (48 + 16), 1 prefetch for the trailing 16.
    try testing.expectEqual(@as(usize, 2), mock.calls);
    try testing.expectEqual(@as(usize, routed.max_call_experts), mock.max_distinct);
    try testing.expectEqual(@as(usize, 1), mock.prefetches);
    try testing.expect(mock.prefetch_before_second);
    try testing.expectEqual(@as(usize, E - routed.max_call_experts), mock.last_prefetch_len);
    try ops.expectBitEqual(got, ref);
    // When f16_prefill casts full-bank scales/biases, concurrent prefetch is skipped.
    mock.calls = 0;
    mock.prefetches = 0;
    prefill_dq_gemm.f16_prefill_override = true;
    _ = (try routedExperts(&w, &g, x, r, null, null, null)).sum;
    try testing.expectEqual(@as(usize, 2), mock.calls);
    try testing.expectEqual(@as(usize, 0), mock.prefetches);
    // FP32 activations implicitly promote BF16 scales/biases in MLX gather even with f16_prefill off: skip prefetch.
    mock.calls = 0;
    mock.prefetches = 0;
    prefill_dq_gemm.f16_prefill_override = false;
    const x_f32 = try g.astype(x, .float32);
    _ = (try routedExperts(&w, &g, x_f32, r, null, null, null)).sum;
    try testing.expectEqual(@as(usize, 2), mock.calls);
    try testing.expectEqual(@as(usize, 0), mock.prefetches);
    prefill_dq_gemm.f16_prefill_override = saved_f16;

    // Tiny bank regression guard: E=2, q=256 (S=64, K=8), sparse bank 0 (cnt=6) must keep lo=16 <= hi=17.
    const SplitMock = struct {
        gate: Bank,
        up: Bank,
        down: Bank,
        kind: [routed.max_call_experts]u8 = undefined,
        row: [routed.max_call_experts]u32 = undefined,

        fn fetch(ctx: *anyopaque, _: u32, ids: []const u16, _: []const f32) routed.Ret(routed.Fetched) {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (ids, 0..) |e, i| {
                self.kind[i] = if (e == 0) 0 else 1;
                self.row[i] = e;
            }
            const bk: routed.Banks = .{
                .gate = .{ .w = self.gate.w, .scales = self.gate.s, .biases = self.gate.b },
                .up = .{ .w = self.up.w, .scales = self.up.s, .biases = self.up.b },
                .down = .{ .w = self.down.w, .scales = self.down.s, .biases = self.down.b },
            };
            return .of(.{ .kind = self.kind[0..ids.len], .row = self.row[0..ids.len], .banks = .{ bk, bk, null } });
        }
        fn settle(_: *anyopaque) routed.Ret(void) {
            return .of({});
        }
    };
    const t_gate = try testBank(&g, 2, I, D, qp, 11);
    const t_up = try testBank(&g, 2, I, D, qp, 12);
    const t_down = try testBank(&g, 2, D, I, qp, 13);
    var t_mock: SplitMock = .{ .gate = t_gate, .up = t_up, .down = t_down };
    var tw: Moe.Weights = .{ .router = .{ .w = .{ .ctx = null } }, .route = .softmax, .gate = t_gate, .up = t_up, .down = t_down, .top_k = K, .experts = 2 };
    var t_inds: [64 * K]i32 = undefined;
    var t_sc: [64 * K]f32 = undefined;
    for (0..64 * K) |i| {
        t_inds[i] = if (i < 6) 0 else 1;
        t_sc[i] = 1.0 / @as(f32, K);
    }
    const tx = try g.astype(try g.fromSlice(f32, xb[0 .. 64 * D], &.{ 1, 64, D }), .bfloat16);
    const tr: Routed = .{
        .inds = try g.fromSlice(i32, &t_inds, &.{ 1, 64, K }),
        .scores = try g.astype(try g.fromSlice(f32, &t_sc, &.{ 1, 64, K }), .bfloat16),
    };
    const t_ref = (try routedExperts(&tw, &g, tx, tr, null, null, null)).sum;
    tw.streamed = .{ .routed = .{ .ctx = &t_mock, .math = .{ .trunk = SplitMock.fetch }, .settle_fn = SplitMock.settle }, .layer = 0 };
    const t_got = (try routedExperts(&tw, &g, tx, tr, null, null, null)).sum;
    try ops.expectBitEqual(t_got, t_ref);
}
