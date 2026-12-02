//! Amazon Ergo (`ergo`, ErgoForCausalLM): FP32 residual stream with sandwich norms + spherical gated updates, 3:1
//! sliding-window interleaved-RoPE / global-NoPE GQA with per-head FP32 Q/K RMSNorm, dense ReLU^2 layer 0, and
//! MXFP4/dense ReLU^2 MoE layers 1..N-1 with FP32 `sigmoid_topk` routing, per-expert output RMSNorm and a shared
//! ReLU^2 expert.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const reader = @import("../../sdk/bases/reader.zig");
const Attention = @import("attention.zig").Attention;
const mlp = @import("mlp.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

const b = bases.blocks;
const Array = ops.Array;
const Graph = ops.Graph;
const Linear = b.linear.Linear;
const Bank = b.moe.Bank;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

pub const Mlp = union(enum) {
    dense: mlp.DenseMlp.Weights,
    moe: mlp.Moe.Weights,
};

pub const ErgoHead = struct {
    pub const kind: block.Kind = .head;
    pub const supports_batched_rows = false;
    pub const Weights = Linear;

    pub fn forward(w: *const Weights, c: *block.Ctx, x: Array) !Array {
        var t = c.g.scope();
        defer t.deinit();
        const y = try b.head.project(&t, w, x);
        return c.g.keep(try t.astype(y, .float32));
    }
};

pub const Model = struct {
    pub const batches_decode = false;

    pub const Embed = struct {
        table: Linear,
        hidden: c_int,
    };

    pub const Layer = struct {
        attention_norm: Array,
        attention: Attention.Weights,
        post_attention_norm: Array,
        post_attention_b: Array,
        post_attention_r: Array,
        ffn_norm: Array,
        mlp: Mlp,
        post_ffn_norm: Array,
        post_ffn_b: Array,
        post_ffn_r: Array,
    };

    pub const Weights = struct {
        embed: Embed,
        layers: []const Layer,
        final_norm: Array,
        head: Linear,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
        if (run.mode == .batched_rows) return error.BatchedRowsUnsupported;
        var c = run.ctx(g, shared);
        var memo: block.Memo = .{ .g = g };
        c.memo = &memo;
        var h = try run.input(g, try embedF32(&w.embed, g, ids), ids);
        var dt = mlx.DtypeTrace.begin("ergo", h, null);

        for (w.layers, 0..) |*L, i| {
            var lg = g.scope();
            defer lg.deinit();
            c.g = &lg;
            c.layer = @intCast(i);

            const attn_in = try preNorm(&lg, h, L.attention_norm, shared.eps);
            const attn_out = try Attention.forward(&L.attention, &c, attn_in);
            const h_mid = try sphericalResidual(&lg, h, attn_out, L.post_attention_norm, L.post_attention_b, L.post_attention_r, shared.eps);

            const ffn_in = try preNorm(&lg, h_mid, L.ffn_norm, shared.eps);
            const ffn_out = switch (L.mlp) {
                .dense => |*d| try mlp.DenseMlp.forward(d, &c, ffn_in),
                .moe => |*mo| try mlp.Moe.forward(mo, &c, ffn_in),
            };
            const h_end = try sphericalResidual(&lg, h_mid, ffn_out, L.post_ffn_norm, L.post_ffn_b, L.post_ffn_r, shared.eps);

            c.g = g;
            const old_h = h;
            h = try g.keep(h_end);
            g.drop(old_h);
            dt.layer(h, i);
            try run.capture(g, @intCast(i), h);
            try run.cadence(i, w.layers.len, h);
        }

        dt.end(h);
        c.g = g;
        const final = try preNorm(g, h, w.final_norm, shared.eps);
        return run.finish(g, &c, final, ErgoHead, &w.head);
    }
};

comptime {
    if (Model.batches_decode != config.batches_decode) @compileError("ergo: config.batches_decode disagrees with Model");
}

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = config.layout },
    .weights = &.{},
    .spec = &.{ .trunk_weight = b.trunk_weight.trunkWeightHook(Loaded) },
};

fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

/// Token embedding gathered directly into FP32 so the residual stream stays FP32 from layer 0.
fn embedF32(w: *const Model.Embed, parent: *Graph, ids: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    const sh = ops.shape(ids);
    const flat = try t.reshape(ids, &.{sh[0] * sh[1]});
    const rows = try b.embed.gatherRows(&t, &w.table, flat, .float32);
    return parent.keep(try t.reshape(rows, &.{ sh[0], sh[1], w.hidden }));
}

/// Pre-norm on FP32 residual, cast to branch dtype (BF16).
fn preNorm(parent: *Graph, h: Array, w: Array, eps: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const normed = try t.rmsNorm(h, w, eps);
    return parent.keep(try t.astype(normed, .bfloat16));
}

/// Sandwich post-norm in FP32 + spherical gated residual update: `b * rms_norm(branch.f32, post_w) + r * res`.
pub fn sphericalResidual(parent: *Graph, res: Array, branch: Array, post_norm_w: Array, gate_b: Array, gate_r: Array, eps: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const br32 = try t.astype(branch, .float32);
    const normed = try t.rmsNorm(br32, post_norm_w, eps);
    return parent.keep(try t.add(try t.mul(gate_b, normed), try t.mul(gate_r, res)));
}

/// Precomputes the spherical residual gates from `scale`:
/// `b = sigmoid(w)`, `r = sqrt(1 + b) * exp(-0.5 * softplus(w))` (= `sqrt(1 - b^2)` without cancellation).
pub fn sphericalGates(scale: Array, s: mlx.mlx_stream) ![2]Array {
    var g = Graph.init(gpa, s);
    defer g.deinit();
    const w = try g.astype(scale, .float32);
    const gb = try g.sigmoid(w);
    const sp = try g.call(mlx.mlx_logaddexp, .{ w, try g.scalar(0.0, .float32) });
    const gr = try g.mul(try g.sqrt(try g.addScalar(gb, 1.0)), try g.exp(try g.mulScalar(sp, -0.5)));
    try ops.evalMany(&.{ gb, gr });
    return .{ g.escape(gb), g.escape(gr) };
}

pub const Loaded = struct {
    base: bases.Model(Model),
    layers: []Model.Layer = &.{},
    owned: reader.Owned = .{},

    fn release(m: *Loaded) void {
        m.owned.deinit();
        gpa.free(m.layers);
        m.base.shared.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

fn probeRootPrefix(ctx: *const abi.LoadCtx) ![]const u8 {
    const src = ctx.weights orelse return error.NoWeightSource;
    if (src.tensor("tok_embeddings.weight").ctx != null) return "";
    if (src.tensor("model.tok_embeddings.weight").ctx != null) return "model";
    return error.MissingWeight;
}

/// Loads a tensor as FP32, avoiding a copy when the checkpoint already stores F32.
fn loadF32(r: *reader.Reader, o: *reader.Owned, full: []const u8) !Array {
    const raw = try r.need(full);
    if (ops.dtype(raw) == .float32) {
        errdefer _ = mlx.mlx_array_free(raw);
        try o.own(raw);
        return raw;
    }
    defer _ = mlx.mlx_array_free(raw);
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const f32_arr = try g.astype(raw, .float32);
    try ops.eval(f32_arr);
    const owned = g.escape(f32_arr);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    return owned;
}

fn loadSpherical(r: *reader.Reader, o: *reader.Owned, full: []const u8) ![2]Array {
    const scale = try r.need(full);
    defer _ = mlx.mlx_array_free(scale);
    const pair = try sphericalGates(scale, r.s);
    var b_owned = false;
    var r_owned = false;
    errdefer {
        if (!b_owned) {
            _ = mlx.mlx_array_free(pair[0]);
        }
        if (!r_owned) {
            _ = mlx.mlx_array_free(pair[1]);
        }
    }
    try o.own(pair[0]);
    b_owned = true;
    try o.own(pair[1]);
    r_owned = true;
    return pair;
}

/// Loads `gate_kernel` (`BF16 [H, E]`, already `[in, out]`) as FP32 `[H, E]` for FP32 router matmul.
/// Also accepts `gate_kernel.weight` (`[E, H]`), transposing to `[H, E]`.
fn loadRouter(r: *reader.Reader, o: *reader.Owned, base: []const u8, hidden: u32, experts: u32) !Array {
    var nb: [256]u8 = undefined;
    const raw_direct = r.has(base);
    const full = if (raw_direct) base else try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
    const raw = try r.need(full);
    defer _ = mlx.mlx_array_free(raw);
    const sh = ops.shape(raw);
    if (sh.len != 2) return error.InvalidRouterShape;
    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    const oriented = if (raw_direct) blk: {
        if (sh[0] != @as(c_int, @intCast(hidden)) or sh[1] != @as(c_int, @intCast(experts))) return error.InvalidRouterShape;
        break :blk try g.astype(raw, .float32);
    } else blk: {
        if (sh[0] != @as(c_int, @intCast(experts)) or sh[1] != @as(c_int, @intCast(hidden))) return error.InvalidRouterShape;
        break :blk try g.contiguous(try g.transpose(try g.astype(raw, .float32), &.{ 1, 0 }));
    };
    try ops.eval(oriented);
    const owned = g.escape(oriented);
    errdefer _ = mlx.mlx_array_free(owned);
    try o.own(owned);
    return owned;
}

/// Loads a raw `[in, out]` parameter (`shared_up_proj`, `shared_down_proj`) directly for `x @ w`,
/// or a `.weight`-suffixed `[out, in]` projection through `r.proj`.
fn loadRawInOut(r: *reader.Reader, o: *reader.Owned, base: []const u8, in_dim: u32, out_dim: u32) !Linear {
    if (r.has(base)) {
        const w = try r.need(base);
        var owned = false;
        errdefer if (!owned) {
            _ = mlx.mlx_array_free(w);
        };
        const sh = ops.shape(w);
        if (sh.len != 2 or sh[0] != @as(c_int, @intCast(in_dim)) or sh[1] != @as(c_int, @intCast(out_dim)))
            return error.InvalidSharedExpertShape;
        try o.own(w);
        owned = true;
        return .{ .w = w };
    }
    const l = try r.proj(base, in_dim);
    try o.linear(l);
    return l;
}

/// Loads an Ergo MoE expert bank: raw OCP MXFP4 (`U8 [E, out, in/2]` reinterpreted as `U32 [E, out, in/8]` beside
/// `U8 [E, out, in/32]` UE8M0 scales), or a `.weight`-suffixed bank through `r.proj`.
fn loadExpertBank(r: *reader.Reader, o: *reader.Owned, base: []const u8, in_dim: u32, experts: u32, out_dim: u32) !Bank {
    var nb: [256]u8 = undefined;
    if (r.has(base)) {
        const raw_w = try r.need(base);
        defer _ = mlx.mlx_array_free(raw_w);
        const raw_s = try r.need(try std.fmt.bufPrint(&nb, "{s}_scale", .{base}));
        var s_owned = false;
        errdefer if (!s_owned) {
            _ = mlx.mlx_array_free(raw_s);
        };

        const wsh = ops.shape(raw_w);
        const ssh = ops.shape(raw_s);
        if (wsh.len != 3 or ssh.len != 3) return error.InvalidExpertShape;
        if (ops.dtype(raw_w) != .uint8 or ops.dtype(raw_s) != .uint8) return error.InvalidExpertDtype;
        if (in_dim % 32 != 0) return error.InvalidExpertShape;
        if (wsh[0] != @as(c_int, @intCast(experts)) or wsh[1] != @as(c_int, @intCast(out_dim)) or wsh[2] != @as(c_int, @intCast(in_dim / 2)))
            return error.InvalidExpertShape;
        if (ssh[0] != wsh[0] or ssh[1] != wsh[1] or ssh[2] != @as(c_int, @intCast(in_dim / 32)))
            return error.InvalidExpertShape;

        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const w_u32 = try g.call(mlx.mlx_view, .{ try g.contiguous(raw_w), mlx.mlx_dtype.uint32 });
        try ops.eval(w_u32);
        const owned_w = g.escape(w_u32);
        var w_owned = false;
        errdefer if (!w_owned) {
            _ = mlx.mlx_array_free(owned_w);
        };
        try o.own(owned_w);
        w_owned = true;
        try o.own(raw_s);
        s_owned = true;
        return .{
            .w = owned_w,
            .s = raw_s,
            .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 },
        };
    }
    const l = try r.proj(base, in_dim);
    try o.linear(l);
    return .{
        .w = l.w,
        .s = l.s,
        .b = l.b,
        .qp = if (l.s.ctx != null)
            .{ .bits = l.bits, .group_size = l.group_size, .mode = l.mode }
        else
            .{ .bits = 0, .group_size = 32 },
    };
}

fn loadHead(r: *reader.Reader, o: *reader.Owned, embed: Linear, hidden: u32, tied: bool) !Linear {
    var nb: [160]u8 = undefined;
    var kb: [176]u8 = undefined;
    const candidates = [_][]const u8{
        try r.name(&nb, "output", .{}),
        "output",
        "lm_head",
    };
    for (candidates) |base| {
        if (!r.has(try std.fmt.bufPrint(&kb, "{s}.weight", .{base}))) continue;
        const head = try r.table(base, hidden);
        try o.linear(head);
        return head;
    }
    if (!tied) return error.MissingWeight;
    return embed;
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    const prefix = try probeRootPrefix(ctx);
    var r = try reader.Reader.open(ctx, c.block_json, prefix);
    defer r.close();

    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    m.* = .{ .base = .{
        .weights = undefined,
        .shared = bases.Shared.init(c.rms_norm_eps, c.rms_norm_eps),
        .a = gpa,
        .s = r.s,
        .placeholders = ctx.parsed.placeholder_ids,
    } };
    errdefer m.release();

    const o = &m.owned;
    const ones_h = blk: {
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const ones = try g.ones(&.{@intCast(c.hidden_size)}, .float32);
        try ops.eval(ones);
        const owned = g.escape(ones);
        errdefer _ = mlx.mlx_array_free(owned);
        try o.own(owned);
        break :blk owned;
    };

    m.layers = try gpa.alloc(Model.Layer, c.num_hidden_layers);
    var nb: [256]u8 = undefined;
    for (m.layers, 0..) |*L, i| {
        const global = c.isGlobalLayer(i);
        const wqkv = try r.proj(try r.name(&nb, "layers.{d}.attention.wqkv", .{i}), c.hidden_size);
        try o.linear(wqkv);
        const wo = try r.proj(try r.name(&nb, "layers.{d}.attention.wo", .{i}), c.num_attention_heads * c.head_dim);
        try o.linear(wo);
        const q_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.attention.q_norm.weight", .{i}));
        const k_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.attention.k_norm.weight", .{i}));

        const attn_gates = try loadSpherical(&r, o, try r.name(&nb, "layers.{d}.post_attention_residual.scale", .{i}));
        const ffn_gates = try loadSpherical(&r, o, try r.name(&nb, "layers.{d}.post_ffn_residual.scale", .{i}));

        const layer_mlp: Mlp = if (c.isDenseLayer(i)) blk: {
            const up = try r.proj(try r.name(&nb, "layers.{d}.feed_forward.up", .{i}), c.hidden_size);
            try o.linear(up);
            const down = try r.proj(try r.name(&nb, "layers.{d}.feed_forward.down", .{i}), c.first_dense_intermediate_size);
            try o.linear(down);
            break :blk .{ .dense = .{ .up = up, .down = down } };
        } else blk: {
            const router_w = try loadRouter(&r, o, try r.name(&nb, "layers.{d}.feed_forward.gate_kernel", .{i}), c.hidden_size, c.num_experts);
            const router_bias = try loadF32(&r, o, try r.name(&nb, "layers.{d}.feed_forward.router_bias", .{i}));
            const up_bank = try loadExpertBank(&r, o, try r.name(&nb, "layers.{d}.feed_forward.up_proj", .{i}), c.hidden_size, c.num_experts, c.moe_intermediate_size);
            const down_bank = try loadExpertBank(&r, o, try r.name(&nb, "layers.{d}.feed_forward.down_proj", .{i}), c.moe_intermediate_size, c.num_experts, c.hidden_size);
            const exp_norm: Array = if (c.moe_expert_output_rms_norm)
                try loadF32(&r, o, try r.name(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{i}))
            else
                .{};
            var sh_up: Linear = .{};
            var sh_down: Linear = .{};
            var sh_norm: Array = .{};
            if (c.shared_intermediate_size > 0) {
                sh_up = try loadRawInOut(&r, o, try r.name(&nb, "layers.{d}.feed_forward.shared_up_proj", .{i}), c.hidden_size, c.shared_intermediate_size);
                sh_down = try loadRawInOut(&r, o, try r.name(&nb, "layers.{d}.feed_forward.shared_down_proj", .{i}), c.shared_intermediate_size, c.hidden_size);
                const sh_norm_name = try r.name(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i});
                if (c.moe_expert_output_rms_norm or r.has(sh_norm_name)) {
                    sh_norm = try loadF32(&r, o, sh_norm_name);
                }
            }
            break :blk .{ .moe = .{
                .router = router_w,
                .router_bias = router_bias,
                .up = up_bank,
                .down = down_bank,
                .expert_output_norm = exp_norm,
                .ones_h = ones_h,
                .shared_up = sh_up,
                .shared_down = sh_down,
                .shared_norm = sh_norm,
                .top_k = @intCast(c.num_experts_per_tok),
                .experts = @intCast(c.num_experts),
                .inter = @intCast(c.moe_intermediate_size),
                .route_scale = c.moe_routed_scaling_factor,
            } };
        };

        L.* = .{
            .attention_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.attention_norm.weight", .{i})),
            .attention = .{
                .wqkv = wqkv,
                .wo = wo,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .heads = @intCast(c.num_attention_heads),
                .kv_heads = @intCast(c.num_key_value_heads),
                .head_dim = @intCast(c.head_dim),
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
                .rope_base = c.rope_theta,
                .global = global,
                .global_qk_scale = if (global) (if (c.global_attention_scale) |gs| @sqrt(gs) else 1.0) else 1.0,
                .window = if (global) 0 else c.local_attention_window,
                .ring = if (global) 0 else ctx.parsed.cache.sliding_ring,
            },
            .post_attention_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.post_attention_norm.weight", .{i})),
            .post_attention_b = attn_gates[0],
            .post_attention_r = attn_gates[1],
            .ffn_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.ffn_norm.weight", .{i})),
            .mlp = layer_mlp,
            .post_ffn_norm = try loadF32(&r, o, try r.name(&nb, "layers.{d}.post_ffn_norm.weight", .{i})),
            .post_ffn_b = ffn_gates[0],
            .post_ffn_r = ffn_gates[1],
        };
    }

    const embed = try r.table(try r.name(&nb, "tok_embeddings", .{}), c.hidden_size);
    try o.gather(embed);
    const final_norm = try loadF32(&r, o, try r.name(&nb, "norm.weight", .{}));
    const head = try loadHead(&r, o, embed, c.hidden_size, c.tie_word_embeddings);

    m.base.weights = .{
        .embed = .{ .table = embed, .hidden = @intCast(c.hidden_size) },
        .layers = m.layers,
        .final_norm = final_norm,
        .head = head,
    };
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    if (f.mode == .batched_rows) return Verdict.refuse(.unsupported, "forward mode not declared");
    const m: *Loaded = @ptrCast(@alignCast(mp));
    return run_mod.tableForward(Model, &m.base, f, out);
}

/// Tiny 4-layer Amazon Ergo pack matching the real checkpoint's layout and dtypes:
/// L0 dense ReLU^2 + SWA-4 interleaved RoPE, L1..2 MoE MXFP4 + SWA-4, L3 MoE MXFP4 + Global NoPE.
pub const fixture_config =
    \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","bos_token_id":2,"eos_token_id":1,
    \\ "tie_word_embeddings":false,"vocab_size":64,"max_position_embeddings":4096,"num_hidden_layers":4,
    \\ "num_dense_blocks":1,"hidden_size":64,"first_dense_intermediate_size":96,"intermediate_size":64,
    \\ "moe_intermediate_size":64,"shared_intermediate_size":48,"moe_latent_size":0,"num_attention_heads":4,
    \\ "num_key_value_heads":2,"head_dim":16,"local_attention_window":4,"global_attention_every_n_layers":4,
    \\ "global_attention_scale":null,"rope_theta":1000000.0,"rms_norm_eps":1e-12,"num_experts":4,
    \\ "num_experts_per_tok":2,"moe_expert_output_rms_norm":true,"moe_routed_scaling_factor":2.8284271247461903,
    \\ "moe_routing_method":"sigmoid_topk","quantization_config":{"quant_method":"mxfp4"}}
;

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const V = 64;
    const H = 64;
    const DENSE_I = 96;
    const MOE_I = 64;
    const SHARED_I = 48;
    const HEADS = 4;
    const KV = 2;
    const HD = 16;
    const E = 4;
    var t = sdk.tensors.Tensors.init(a, 0xE260);
    try t.rand("tok_embeddings.weight", .{}, &.{ V, H }, .F32, 0.5);
    try t.fill("norm.weight", .{}, &.{H}, .F32, 1.0);
    try t.rand("output.weight", .{}, &.{ V, H }, .BF16, 0.2);

    for (0..4) |i| {
        try t.fill("layers.{d}.attention_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.post_attention_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.rand("layers.{d}.post_attention_residual.scale", .{i}, &.{H}, .F32, 0.5);
        try t.fill("layers.{d}.ffn_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.fill("layers.{d}.post_ffn_norm.weight", .{i}, &.{H}, .F32, 1.0);
        try t.rand("layers.{d}.post_ffn_residual.scale", .{i}, &.{H}, .F32, 0.5);

        try t.rand("layers.{d}.attention.wqkv.weight", .{i}, &.{ (HEADS + 2 * KV) * HD, H }, .BF16, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{i}, &.{ H, HEADS * HD }, .BF16, 0.1);
        try t.fill("layers.{d}.attention.q_norm.weight", .{i}, &.{HD}, .F32, 1.0);
        try t.fill("layers.{d}.attention.k_norm.weight", .{i}, &.{HD}, .F32, 1.0);

        if (i == 0) {
            try t.rand("layers.{d}.feed_forward.up.weight", .{i}, &.{ DENSE_I, H }, .BF16, 0.1);
            try t.rand("layers.{d}.feed_forward.down.weight", .{i}, &.{ H, DENSE_I }, .BF16, 0.1);
        } else {
            const up_q = try a.alloc(u8, E * MOE_I * (H / 2));
            t.prng.random().bytes(up_q);
            const up_sc = try a.alloc(u8, E * MOE_I * (H / 32));
            for (up_sc) |*s| s.* = 120 + t.prng.random().uintLessThan(u8, 4);
            try t.put("layers.{d}.feed_forward.up_proj", .{i}, .U8, &.{ E, MOE_I, H / 2 }, up_q);
            try t.put("layers.{d}.feed_forward.up_proj_scale", .{i}, .U8, &.{ E, MOE_I, H / 32 }, up_sc);

            const dn_q = try a.alloc(u8, E * H * (MOE_I / 2));
            t.prng.random().bytes(dn_q);
            const dn_sc = try a.alloc(u8, E * H * (MOE_I / 32));
            for (dn_sc) |*s| s.* = 120 + t.prng.random().uintLessThan(u8, 4);
            try t.put("layers.{d}.feed_forward.down_proj", .{i}, .U8, &.{ E, H, MOE_I / 2 }, dn_q);
            try t.put("layers.{d}.feed_forward.down_proj_scale", .{i}, .U8, &.{ E, H, MOE_I / 32 }, dn_sc);

            try t.fill("layers.{d}.feed_forward.expert_output_norm.scale", .{i}, &.{ E, H }, .F32, 1.0);
            try t.rand("layers.{d}.feed_forward.gate_kernel", .{i}, &.{ H, E }, .BF16, 0.2);
            try t.rand("layers.{d}.feed_forward.router_bias", .{i}, &.{E}, .F32, 0.1);
            try t.rand("layers.{d}.feed_forward.shared_up_proj", .{i}, &.{ H, SHARED_I }, .BF16, 0.1);
            try t.rand("layers.{d}.feed_forward.shared_down_proj", .{i}, &.{ SHARED_I, H }, .BF16, 0.1);
            try t.fill("layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i}, &.{H}, .F32, 1.0);
        }
    }
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = fixture_config },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}

// ── tests ──

test {
    _ = config;
}
