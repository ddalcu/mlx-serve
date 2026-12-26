//! qwen4_exp's full-attention layer: gated q/k/v projection, the QSA indexer's mask or block picks, and the
//! attention arm that reads them (dense, gathered, or the fused decode kernel).

const mlx = @import("../../mlx/ffi.zig");
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const FullAttnWeights = @import("../../engines/mlx/layer_weights.zig").FullAttnWeights;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const Trunk = @import("trunk.zig").Trunk;
const AttnVerifyInputs = @import("trunk/verify.zig").AttnVerifyInputs;
const qwen4Standin = @import("../../sdk/diag/standin.zig").qwen4Standin;
const Qwen4Trace = @import("mtp.zig").Qwen4Trace;
const Qwen4AttnProf = @import("prof.zig").Qwen4AttnProf;
const headPlaceVisibility = @import("qsa/head_place.zig").headPlaceVisibility;
const qsaMaskFromBlocks = @import("../../sdk/blocks/attention/sparse_block/mask.zig").qsaMaskFromBlocks;

/// Full-attention layer with the QSA mask threaded through
/// `gatedFullAttnWith` (q-gate, QK norm, partial RoPE, KV cache all shared).
pub fn qwen4AttnWith(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool) !mlx.mlx_array {
    return self.qwen4AttnProjected(ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len, is_prefill, null, false);
}

pub fn qwen4AttnProjected(self: *Trunk, ctx: *ForwardCtx, x: mlx.mlx_array, fa: *const FullAttnWeights, entry: *SSMCacheEntry, layer: u32, cache_len: c_int, pos_base: c_int, batch: c_int, seq_len: c_int, is_prefill: bool, projected: ?*const AttnVerifyInputs, skip_output: bool) !mlx.mlx_array {
    // Registered above the fallible builders: `qsaMask` can throw with `ctx.qsa_blocks` already written.
    defer {
        if (ctx.qsa_mask.ctx != null) _ = mlx.mlx_array_free(ctx.qsa_mask);
        ctx.qsa_mask = .{ .ctx = null };
        if (ctx.qsa_blocks.ctx != null) _ = mlx.mlx_array_free(ctx.qsa_blocks);
        ctx.qsa_blocks = .{ .ctx = null };
        if (ctx.batch_slots) |slots| {
            for (slots) |sc| {
                if (sc.qsa_mask.ctx != null) _ = mlx.mlx_array_free(sc.qsa_mask);
                sc.qsa_mask = .{ .ctx = null };
                if (sc.qsa_blocks.ctx != null) _ = mlx.mlx_array_free(sc.qsa_blocks);
                sc.qsa_blocks = .{ .ctx = null };
            }
        }
    }
    const prof = Qwen4AttnProf.begin(x, seq_len);
    defer Qwen4AttnProf.active = false;
    if (fa.idx_qk_w.ctx != null and !qwen4Standin().attn_qsa) {
        ctx.qsa_mask = if (projected != null and projected.?.idx_qk.ctx != null)
            (if (ctx.batch_slots) |slots|
                try self.qsaMaskBatched(slots, projected.?.idx_qk, fa, layer)
            else
                try self.qsaMaskFromQk(ctx, projected.?.idx_qk, fa, entry, cache_len, pos_base, batch, seq_len, layer, true))
        else
            try self.qsaMask(ctx, x, fa, entry, layer, cache_len, pos_base, batch, seq_len);
    }
    // DSpine2 drafter: retain this layer's QSA block picks for the round's target tap. Batched
    // slots select against their own history: the picks live on each slot ctx (`sc.qsa_blocks`,
    // written by `qsaMaskBatched` above and kept set on the gather path, freed+null on the dense
    // fallback — read them after the mask call either way), so the tap copies them per slot;
    // null picks = dense/all-visible, synthesized at commit.
    if (ctx.batch_slots) |slots| {
        const ratio: c_int = @intCast(self.config.indexer_compress_ratio);
        for (slots) |sc| {
            const q = sc.dspine2_qsa orelse continue;
            const slot = q.slotFor(layer) orelse continue;
            if (sc.qsa_blocks.ctx != null) {
                if (q.blocks[slot].ctx != null) {
                    _ = mlx.mlx_array_free(q.blocks[slot]);
                    q.blocks[slot] = .{ .ctx = null };
                }
                _ = mlx.mlx_array_set(&q.blocks[slot], sc.qsa_blocks);
            } else {
                if (q.blocks[slot].ctx != null) _ = mlx.mlx_array_free(q.blocks[slot]);
                q.blocks[slot] = .{ .ctx = null };
            }
            const vl: c_int = @as(c_int, @intCast(sc.moe_seq_offset.*)) + seq_len;
            q.kv_len[slot] = vl;
            q.complete_blocks[slot] = @divTrunc(vl, ratio);
        }
    } else if (ctx.dspine2_qsa) |q| if (q.slotFor(layer)) |slot| {
        if (ctx.qsa_blocks.ctx != null) {
            if (q.blocks[slot].ctx != null) {
                _ = mlx.mlx_array_free(q.blocks[slot]);
                q.blocks[slot] = .{ .ctx = null };
            }
            _ = mlx.mlx_array_set(&q.blocks[slot], ctx.qsa_blocks);
        } else {
            if (q.blocks[slot].ctx != null) _ = mlx.mlx_array_free(q.blocks[slot]);
            q.blocks[slot] = .{ .ctx = null };
        }
        q.kv_len[slot] = cache_len + seq_len;
        q.complete_blocks[slot] = @divTrunc(q.kv_len[slot], @as(c_int, @intCast(self.config.indexer_compress_ratio)));
    };
    if (prof) Qwen4AttnProf.lap(if (ctx.qsa_blocks.ctx != null) ctx.qsa_blocks else ctx.qsa_mask, .indexer);
    if (ctx.head_place) |p| if (ctx.qsa_blocks.ctx == null) {
        const vis = try headPlaceVisibility(self.s, ctx.qsa_mask, p, @intCast(self.config.indexer_compress_ratio), cache_len + seq_len);
        if (ctx.qsa_mask.ctx != null) _ = mlx.mlx_array_free(ctx.qsa_mask);
        ctx.qsa_mask = vis;
    };
    if (layer == 3) if (Trunk.qwen4_trace) |tr| {
        if (ctx.qsa_mask.ctx != null) {
            Qwen4Trace.set(&tr.qsa_mask, ctx.qsa_mask);
        } else if (ctx.qsa_blocks.ctx != null) {
            const m = try qsaMaskFromBlocks(self.s, ctx.qsa_blocks, cache_len + seq_len, @intCast(self.config.indexer_compress_ratio));
            defer _ = mlx.mlx_array_free(m);
            Qwen4Trace.set(&tr.qsa_mask, m);
        }
    };
    const out = try self.gatedFullAttnProjected(ctx, x, fa, layer, pos_base + cache_len, batch, seq_len, is_prefill, projected, skip_output);
    if (prof) Qwen4AttnProf.lap(out, .tail);
    return out;
}
