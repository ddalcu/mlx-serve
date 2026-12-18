//! NemoChonk MTP (Multi-Token Prediction) speculative drafting head behind `SpecHooks.head` (`abi.HeadHooks`):
//! - Pairs post-final-norm trunk hidden `h` (`Forward.hidden_in`) with next token `embed(ids)` (`Forward.ids`)
//! - `norm_strategy == .megatron`: `e = RMSNorm(embed, mtp_norm_e)`, `h = RMSNorm(hidden_in, mtp_norm_h)` (`.eagle`: raw)
//! - `x = mtp_linear(concat([e, h], axis=-1))` (`inputs_embeds` first, `hidden_states` second)
//! - Single-residual `mtp_layers.0`: NoPE DSA Sparse MQA (`sharing=.full`, layer 0 of head KV cache) + Shortcut Latent MoE
//!   (or dense Clamped-ReLU² FFN when `!is_moe`)
//! - Final `mtp_norm(residual + ffn_out)` returns `[1, 1, H]` for `trunk_weight(.head)` projection AND next-step chaining.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const spliceVisionRows = @import("../../sdk/vision/splice.zig").spliceVisionRows;
const config = @import("config.zig");
const weights = @import("weights.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");

const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;
const Verdict = abi.Verdict;

/// Optional intermediate capture for parity tests.
pub const DebugTrace = struct {
    proj_out: Array = .{},
    attn_out: Array = .{},
    ffn_out: Array = .{},

    pub fn deinit(self: *DebugTrace) void {
        if (self.proj_out.ctx != null) _ = mlx.mlx_array_free(self.proj_out);
        if (self.attn_out.ctx != null) _ = mlx.mlx_array_free(self.attn_out);
        if (self.ffn_out.ctx != null) _ = mlx.mlx_array_free(self.ffn_out);
        self.* = .{};
    }
};

pub const MtpHead = struct {
    mcfg: config.MtpConfig,
    /// Copy of trunk config with DSA parameters overridden from `mcfg`.
    dsa_cfg: config.Config,
    norm_e: Array = .{},
    norm_h: Array = .{},
    linear: weights.Linear = .{},
    attn_norm: Array = .{},
    dsa_w: weights.DsaWeights = .{},
    ffn_norm: Array = .{},
    shortcut_norm: Array = .{},
    ffn: weights.FfnWeights = .none,
    mtp_norm: Array = .{},

    pub fn deinit(self: *MtpHead) void {
        inline for (.{ self.norm_e, self.norm_h, self.attn_norm, self.ffn_norm, self.shortcut_norm, self.mtp_norm }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.linear.deinit();
        self.dsa_w.deinit();
        self.ffn.deinit();
    }

    /// Load in-checkpoint `mtp_*` weights when `cfg.mtp` is present and weights exist in `ctx.weights`.
    /// Returns `null` cleanly when the pack has no MTP config or no MTP tensors.
    pub fn load(ctx: *const abi.LoadCtx, cfg: *const config.Config) !?MtpHead {
        const mcfg = cfg.mtp orelse return null;
        const src = ctx.weights orelse return null;
        const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
        const r = weights.Reader.init(src, cfg, s);

        const lin_base: []const u8 = blk: {
            inline for (.{ "mtp_linear", "model.mtp_linear", "mtp.linear" }) |cand| {
                if (r.has(cand ++ ".weight")) break :blk cand;
            }
            return null;
        };

        var dsa_cfg = cfg.*;
        dsa_cfg.dsa_topk = mcfg.dsa_topk;
        dsa_cfg.dsa_index_heads = mcfg.dsa_index_heads;
        dsa_cfg.dsa_index_head_dim = mcfg.dsa_index_head_dim;
        dsa_cfg.dsa_norm_eps = mcfg.dsa_norm_eps;

        var h: MtpHead = .{ .mcfg = mcfg, .dsa_cfg = dsa_cfg };
        errdefer h.deinit();

        h.linear = try r.loadLinear(lin_base, cfg.hidden_size * 2);

        if (mcfg.norm_strategy == .megatron) {
            const ne_k: []const u8 = blk: {
                inline for (.{ "mtp_norm_e.weight", "model.mtp_norm_e.weight", "mtp.norm_e.weight" }) |c| {
                    if (r.has(c)) break :blk c;
                }
                return error.MissingWeight;
            };
            const nh_k: []const u8 = blk: {
                inline for (.{ "mtp_norm_h.weight", "model.mtp_norm_h.weight", "mtp.norm_h.weight" }) |c| {
                    if (r.has(c)) break :blk c;
                }
                return error.MissingWeight;
            };
            h.norm_e = try r.share(ne_k);
            h.norm_h = try r.share(nh_k);
        }

        const mn_k: []const u8 = blk: {
            inline for (.{ "mtp_norm.weight", "model.mtp_norm.weight", "mtp.norm.weight", "mtp.out_norm.weight" }) |c| {
                if (r.has(c)) break :blk c;
            }
            return error.MissingWeight;
        };
        h.mtp_norm = try r.share(mn_k);

        const lp = [_][]const u8{ "mtp_layers.0", "model.mtp_layers.0", "mtp.layers.0", "mtp.layer" };
        var kb: [256]u8 = undefined;

        h.attn_norm = try r.share(r.findKey(&kb, &lp, "attention_norm.weight") catch
            try r.findKey(&kb, &lp, "input_layernorm.weight"));

        // DSA Sparse MQA + Lightning Indexer (always full indexer on MTP layer 0).
        h.dsa_w = blk: {
            var dw: weights.DsaWeights = .{};
            errdefer dw.deinit();
            const q_dim = cfg.num_attention_heads * cfg.head_dim;
            dw.wq = try r.loadLinearOf(&lp, &.{ "attention.wq", "self_attn.wq", "self_attn.q_proj" }, cfg.hidden_size);
            dw.wk = try r.loadLinearOf(&lp, &.{ "attention.wk", "self_attn.wk", "self_attn.k_proj" }, cfg.hidden_size);
            dw.wv = try r.loadLinearOf(&lp, &.{ "attention.wv", "self_attn.wv", "self_attn.v_proj" }, cfg.hidden_size);
            dw.wo = r.loadLinearAny(&lp, "attention.wo", q_dim) catch try r.loadLinearAny(&lp, "self_attn.o_proj", q_dim);

            dw.indexer = iblk: {
                var ix: weights.IndexerWeights = .{};
                errdefer ix.deinit();
                ix.q_input_norm_w = try r.share(r.findKey(&kb, &lp, "attention.indexer.q_input_norm.weight") catch try r.findKey(&kb, &lp, "self_attn.indexer.q_input_norm.weight"));
                ix.q_input_norm_b = try r.share(r.findKey(&kb, &lp, "attention.indexer.q_input_norm.bias") catch try r.findKey(&kb, &lp, "self_attn.indexer.q_input_norm.bias"));
                ix.wq_b = r.loadLinearAny(&lp, "attention.indexer.wq_b", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.wq_b", cfg.hidden_size);
                ix.wk = r.loadLinearAny(&lp, "attention.indexer.wk", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.wk", cfg.hidden_size);
                ix.k_norm_w = try r.share(r.findKey(&kb, &lp, "attention.indexer.k_norm.weight") catch try r.findKey(&kb, &lp, "self_attn.indexer.k_norm.weight"));
                ix.k_norm_b = try r.share(r.findKey(&kb, &lp, "attention.indexer.k_norm.bias") catch try r.findKey(&kb, &lp, "self_attn.indexer.k_norm.bias"));
                ix.weights_proj = r.loadLinearAny(&lp, "attention.indexer.weights_proj", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.weights_proj", cfg.hidden_size);
                break :iblk ix;
            };
            try weights.fuseDsaInputs(&dw, s);
            break :blk dw;
        };

        h.ffn_norm = try r.share(r.findKey(&kb, &lp, "ffn_norm.weight") catch
            try r.findKey(&kb, &lp, "post_attention_layernorm.weight"));

        if (mcfg.is_moe) {
            if (mcfg.shortcut_moe) {
                h.shortcut_norm = try r.share(try r.findKeyOf(&kb, &lp, &.{ "shortcut_moe_pre_norm.weight", "mlp.shortcut_norm.weight", "shortcut_pre_norm.weight" }));
            }
            h.ffn = .{ .moe = mblk: {
                var mw: weights.MoeWeights = .{};
                errdefer mw.deinit();

                const gk = r.findKey(&kb, &lp, "gate.weight") catch try r.findKey(&kb, &lp, "mlp.gate.weight");
                mw.gate_f32_t = gblk: {
                    const gf = try r.shareF32(gk);
                    defer _ = mlx.mlx_array_free(gf);
                    var gt = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(gt);
                    try mlx.check(mlx.mlx_transpose_axes(&gt, gf, &[_]c_int{ 1, 0 }, 2, s));
                    try mlx.check(mlx.mlx_array_eval(gt));
                    break :gblk gt;
                };
                if (cfg.use_load_balancing_bias) {
                    const bk = r.findKey(&kb, &lp, "router_biases") catch try r.findKey(&kb, &lp, "mlp.router_biases");
                    mw.router_biases = try r.shareF32(bk);
                }
                mw.down_proj = r.loadLinearAny(&lp, "routed_expert_down_proj", cfg.hidden_size) catch try r.loadLinearAny(&lp, "mlp.routed_expert_down_proj", cfg.hidden_size);
                mw.expert_norm = try r.share(r.findKey(&kb, &lp, "routed_expert_norm.weight") catch try r.findKey(&kb, &lp, "mlp.routed_expert_norm.weight"));
                mw.up_proj = r.loadLinearAny(&lp, "routed_expert_up_proj", cfg.moe_latent_size) catch try r.loadLinearAny(&lp, "mlp.routed_expert_up_proj", cfg.moe_latent_size);

                if (cfg.num_shared_experts > 0) {
                    const shared_inter = cfg.moe_intermediate_size * cfg.num_shared_experts;
                    mw.shared = sblk: {
                        var sh: weights.DenseFfnWeights = .{};
                        errdefer sh.deinit();
                        sh.w1 = r.loadLinearAny(&lp, "shared_experts.w1", cfg.hidden_size) catch try r.loadLinearAny(&lp, "mlp.shared_experts.w1", cfg.hidden_size);
                        sh.w2 = r.loadLinearAny(&lp, "shared_experts.w2", shared_inter) catch try r.loadLinearAny(&lp, "mlp.shared_experts.w2", shared_inter);
                        break :sblk sh;
                    };
                }
                mw.w1 = try r.loadExpertBank(&lp, "w1", cfg.moe_latent_size);
                mw.w2 = try r.loadExpertBank(&lp, "w2", cfg.moe_intermediate_size);
                break :mblk mw;
            } };
        } else {
            h.ffn = .{ .dense = dblk: {
                var df: weights.DenseFfnWeights = .{};
                errdefer df.deinit();
                df.w1 = r.loadLinearAny(&lp, "feed_forward.w1", cfg.hidden_size) catch
                    r.loadLinearAny(&lp, "ffn.ffn.w1", cfg.hidden_size) catch
                    try r.loadLinearAny(&lp, "mlp.w1", cfg.hidden_size);
                df.w2 = r.loadLinearAny(&lp, "feed_forward.w2", cfg.intermediate_size) catch
                    r.loadLinearAny(&lp, "ffn.ffn.w2", cfg.intermediate_size) catch
                    try r.loadLinearAny(&lp, "mlp.w2", cfg.intermediate_size);
                break :dblk df;
            } };
        }

        return h;
    }
};

/// Forward `mtp_layers.0` over `ids_1t` `[1, T]` and `hidden_in` `[1, T, H]` (appending to layer 0 of `cache`
/// at `ops.len(cache, 0)`). Returns post-`mtp_norm` output: `[1, 1, H]` if `last_row_only`, else `[1, T, H]`.
pub fn forwardRows(
    sc: *Scope,
    m: *const @import("plugin.zig").Model,
    h: *const MtpHead,
    ids_1t: Array,
    hidden_in: Array,
    media: Array,
    media_offset: u32,
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    last_row_only: bool,
    trace: ?*DebugTrace,
) !Array {
    const plugin_mod = @import("plugin.zig");
    const cfg = &m.cfg;
    const t: c_int = mlx.getShape(ids_1t)[1];
    const hidden_dim: c_int = @intCast(cfg.hidden_size);
    const offset: u32 = @intCast(ops.len(cache, 0));

    // 1. Embed tokens (+ splice multimodal embeddings if present) and align `hidden_in` dtype/rank.
    var emb = try plugin_mod.embedIds(sc, m, ids_1t);
    if (media.ctx != null) {
        const img_id: u32 = if (cfg.vision) |v| v.image_token_id else return error.MissingVisionConfig;
        const media_3d = blk: {
            const msh = mlx.getShape(media);
            if (msh.len == 2) break :blk try sc.reshape(media, &.{ 1, msh[0], msh[1] });
            break :blk media;
        };
        const spliced = try spliceVisionRows(sc.out(emb), ids_1t, media_3d, img_id, 0, 0, media_offset, sc.s);
        emb = try sc.keep(spliced);
    }
    const emb_dt = mlx.mlx_array_dtype(emb);
    const hid_3d = blk: {
        const hsh = mlx.getShape(hidden_in);
        const h_cast = if (mlx.mlx_array_dtype(hidden_in) == emb_dt) hidden_in else try sc.astype(hidden_in, emb_dt);
        if (hsh.len == 2) break :blk try sc.reshape(h_cast, &.{ 1, t, hidden_dim });
        break :blk h_cast;
    };

    // 2. Pre-concat RMSNorms (megatron) and `mtp_linear(concat([e, h], dim=-1))`.
    const e_in = if (h.mcfg.norm_strategy == .megatron) try sc.rms(emb, h.norm_e, cfg.rms_norm_eps) else emb;
    const h_in = if (h.mcfg.norm_strategy == .megatron) try sc.rms(hid_3d, h.norm_h, cfg.rms_norm_eps) else hid_3d;
    const cat = try sc.concat(&.{ e_in, h_in }, 2);
    const x = try h.linear.forward(sc, cat);
    if (trace) |tr| tr.proj_out = sc.out(x);

    // 3. Single-residual `mtp_layers.0`: DSA Sparse MQA + Shortcut Latent MoE (or Dense FFN).
    const normed_attn = try sc.rms(x, h.attn_norm, cfg.rms_norm_eps);
    const shortcut_in: ?Array = if (h.mcfg.is_moe and h.mcfg.shortcut_moe)
        try sc.rms(x, h.shortcut_norm, cfg.rms_norm_eps)
    else
        null;

    var shared_topk = [_]?Array{null};
    defer if (shared_topk[0]) |st| {
        _ = mlx.mlx_array_free(st);
    };
    const spec: config.BlockSpec = .{ .mixer = .dsa, .dsa_sharing = .full };
    var part: [1]Array = undefined;
    const attn_out = try dsa.forward(sc, &h.dsa_cfg, spec, &h.dsa_w, normed_attn, ops, &.{cache}, 0, &.{offset}, &shared_topk, &part);
    if (trace) |tr| tr.attn_out = sc.out(attn_out);

    const x1 = try sc.add(x, attn_out);
    const normed_ffn = try sc.rms(x1, h.ffn_norm, cfg.rms_norm_eps);
    const ffn_out = switch (h.ffn) {
        .moe => |*mw| try moe.forwardMoe(sc, cfg, mw, shortcut_in orelse normed_ffn, normed_ffn),
        .dense => |*df| try moe.forwardDense(sc, df, normed_ffn, cfg.activation_tanh_clamp_scale),
        .none => unreachable,
    };
    if (trace) |tr| tr.ffn_out = sc.out(ffn_out);

    const y = try sc.add(x1, ffn_out);
    const out_pre = if (last_row_only and t > 1) try sc.slice(y, 1, t - 1, t) else y;
    return sc.rms(out_pre, h.mtp_norm, cfg.rms_norm_eps);
}

fn loadHook(mp: *anyopaque, ctx: *const abi.LoadCtx) callconv(.c) Verdict {
    const m: *@import("plugin.zig").Model = @ptrCast(@alignCast(mp));
    if (m.mtp == null and ctx.weights != null) {
        m.mtp = MtpHead.load(ctx, &m.cfg) catch |e| return Verdict.named(.failed, @errorName(e));
    }
    // Engine treats "MissingMtpWeight" as benign "no MTP head in this pack" and disables MTP cleanly.
    if (m.mtp == null) return Verdict.refuse(.unsupported, "MissingMtpWeight");
    m.mtp_ready = true;
    return .ok;
}

fn forwardHook(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *@import("plugin.zig").Model = @ptrCast(@alignCast(mp));
    if (!m.mtp_ready) return Verdict.refuse(.failed, "nemochonk: MTP head not loaded");
    const h = &(m.mtp orelse return Verdict.refuse(.failed, "nemochonk: MTP head not loaded"));
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "nemochonk: MTP forward requires cache_ops");
    if (f.caches.len != 1 or f.hidden_in.ctx == null or f.head != 0)
        return Verdict.refuse(.unsupported, "nemochonk: MTP supports single head and single cache");

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();

    const ids_1t = blk: {
        if (f.ids.ctx != null) {
            const dev: Array = .{ .ctx = f.ids.ctx };
            const sh = mlx.getShape(dev);
            if (sh.len == 2) break :blk dev;
            break :blk sc.reshape(dev, &.{ 1, sh[0] }) catch |e| return Verdict.named(.failed, @errorName(e));
        }
        const toks = f.tokens.slice();
        if (toks.len == 0) return Verdict.refuse(.failed, "nemochonk: empty MTP tokens");
        break :blk sc.keep(mlx.mlx_array_new_data(toks.ptr, &[_]c_int{ 1, @intCast(toks.len) }, 2, .uint32)) catch |e|
            return Verdict.named(.failed, @errorName(e));
    };

    const normed = forwardRows(
        &sc,
        m,
        h,
        ids_1t,
        .{ .ctx = f.hidden_in.ctx },
        .{ .ctx = f.media.ctx },
        f.media_offset,
        ops,
        f.caches.slice()[0],
        true,
        null,
    ) catch |e| return Verdict.named(.failed, @errorName(e));

    if (f.want_hidden) {
        out.hidden = .{ .ctx = sc.out(normed).ctx };
    }
    return .ok;
}

fn noop(_: *anyopaque, _: u32) callconv(.c) Verdict {
    return .ok;
}
fn release(_: *anyopaque, _: u32) callconv(.c) void {}
fn truncate(_: *anyopaque, _: u32, _: u64) callconv(.c) void {}
fn adopt(_: *anyopaque, _: u32, _: abi.Handle) callconv(.c) Verdict {
    return .ok;
}
fn select(_: *anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "the engine selects drafts");
}
fn bill(_: *const abi.Parsed) callconv(.c) u64 {
    return 0;
}

pub const hooks: abi.HeadHooks = .{
    .load = &loadHook,
    .activate = &noop,
    .release = &release,
    .forward = &forwardHook,
    .truncate = &truncate,
    .adopt = &adopt,
    .mark = &release,
    .draft_select = &select,
    .bill = &bill,
};
