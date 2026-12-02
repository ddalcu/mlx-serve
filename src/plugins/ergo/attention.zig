//! Amazon Ergo attention: fused `wqkv` split `[Q | K | V]`, per-head FP32 `q_norm`/`k_norm` (`eps=1e-12`) cast back
//! to branch dtype, 3:1 hybrid SWA with interleaved GPT-J (`traditional=true`) FP32 RoPE vs global NoPE (with optional
//! `global_attention_scale`), and dense `wo`. Serial only in M1.
//! copied_from: sdk/bases/blocks/decoder_attention.zig (sliding view, band/decode masks, kvq, sdpa).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const block = @import("../../sdk/bases/block.zig");
const kv = @import("../../sdk/bases/kv.zig");
const linear = @import("../../sdk/bases/blocks/linear.zig");
const sliding = @import("../../sdk/bases/blocks/sliding.zig");
const da = @import("../../sdk/bases/blocks/decoder_attention.zig");
const sdpa = @import("../../sdk/blocks/attention/sdpa.zig");
const kvq = @import("../../sdk/blocks/attention/kv_quant_attn.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = linear.Linear;

const perm = [_]c_int{ 0, 2, 1, 3 };

pub const Attention = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = false;
    pub const Weights = struct {
        wqkv: Linear,
        wo: Linear,
        /// Per-head FP32 RMSNorm weights `[head_dim]`.
        q_norm: Array,
        k_norm: Array,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        rope_base: f32,
        /// Global NoPE layer when true; sliding window + interleaved RoPE when false.
        global: bool,
        /// `sqrt(global_attention_scale)` on global layers when configured, else 1.0.
        global_qk_scale: f32 = 1.0,
        /// Sliding window size on local layers; 0 on global layers.
        window: u32 = 0,
        /// Ring rows kept by the KV cache on sliding layers; 0 on global layers.
        ring: u32 = 0,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const s = c.rows;
        const offset: c_int = @intCast(c.offset());
        const dt = ops.dtype(x);

        const qkv_raw = try w.wqkv.forward(g, x);
        const total_heads = w.heads + 2 * w.kv_heads;
        const qkv = try g.reshape(qkv_raw, &.{ 1, s, total_heads, w.head_dim });
        const q_raw = try g.sliceAxis(qkv, 2, 0, w.heads);
        const k_raw = try g.sliceAxis(qkv, 2, w.heads, w.heads + w.kv_heads);
        const v_raw = try g.sliceAxis(qkv, 2, w.heads + w.kv_heads, total_heads);

        // ErgoRMSNorm: compute in FP32 with FP32 norm weights, cast back to branch dtype.
        const q_normed = try g.astype(try g.rmsNorm(try g.astype(q_raw, .float32), w.q_norm, c.shared.eps), dt);
        const k_normed = try g.astype(try g.rmsNorm(try g.astype(k_raw, .float32), w.k_norm, c.shared.eps), dt);

        var q = try g.transpose(q_normed, &perm);
        var k = try g.transpose(k_normed, &perm);
        const v = try g.transpose(v_raw, &perm);

        if (!w.global) {
            q = try ropeTraditionalF32(g, q, w.head_dim, w.rope_base, offset, dt);
            k = try ropeTraditionalF32(g, k, w.head_dim, w.rope_base, offset, dt);
        } else if (w.global_qk_scale != 1.0) {
            q = try g.mulScalar(q, w.global_qk_scale);
            k = try g.mulScalar(k, w.global_qk_scale);
        }

        const total_kv = offset + s;
        const sv = sliding.view(w.window, w.head_dim, total_kv, s);
        var view = try kv.appendSliding(c, c.cache(), k, v, if (w.window > 0) sv.span else 0, w.window, w.ring);
        defer kv.release(c, &view);
        const dv = kv.dense(view);
        const kv_len: c_int = ops.shape(dv.k)[2];

        var mode: [:0]const u8 = if (c.wide()) "causal" else "";
        var mask: Array = .{};
        if (w.window > 0) {
            const sw: c_int = @intCast(w.window);
            if (c.wide()) {
                if (total_kv > sw) {
                    mode = "array";
                    mask = try sliding.bandOnce(c, s, kv_len, sw);
                }
            } else if (kv_len > sw) {
                mode = "array";
                mask = try sliding.decodeOnce(c, kv_len, sw);
            }
        }

        const extra = c.wide() and c.mask_add.ctx != null;
        if (extra) {
            mode = "array";
            mask = if (w.window > 0)
                try g.add(try sliding.bandOnce(c, s, kv_len, @intCast(w.window)), c.mask_add)
            else
                c.mask_add;
        }

        var out: ?Array = null;
        if (!extra and view.packed_reads and kvq.kvAttnFusedEligible(&dv, s)) {
            out = try da.own(g, try kvq.qkvAttnDecodeKernel(g.s, q, &dv, w.scale, mode, mask));
            if (out != null) kvq.logKvAttnFusedEngaged(&dv, q, s);
        } else if (!extra and view.packed_reads and kvq.kvAttnVerifyEligible(&dv, s)) {
            out = try da.own(g, try kvq.qkvAttnVerifyKernel(g.s, q, &dv, w.scale, mode));
        }
        if (out == null) {
            if (std.mem.eql(u8, mode, "causal")) {
                out = try da.own(g, try sdpa.splitCausalSdpa(g.s, q, dv.k, dv.v, w.scale));
                if (out == null) out = try da.sdpaRaw(g, q, dv.k, dv.v, w.scale, "causal", .{}, sdpa.sdpaForceFused(q, dv.k));
            } else if (std.mem.eql(u8, mode, "array")) {
                out = try da.sdpaRaw(g, q, dv.k, dv.v, w.scale, "array", mask, false);
            } else {
                out = try da.sdpaRaw(g, q, dv.k, dv.v, w.scale, "", .{}, false);
            }
        }
        return w.wo.forward(g, try g.mergeHeads(out.?));
    }
};

/// Interleaved GPT-J (`traditional=true`) RoPE computed in FP32 and cast back to `out_dt`.
fn ropeTraditionalF32(parent: *Graph, x: Array, dims: c_int, base: f32, offset: c_int, out_dt: ops.Dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const x32 = try t.astype(x, .float32);
    const r = try t.call(mlx.mlx_fast_rope, .{
        x32,
        dims,
        true,
        mlx.mlx_optional_float.some(base),
        @as(f32, 1.0),
        offset,
        Array{},
    });
    return parent.keep(try t.astype(r, out_dt));
}
