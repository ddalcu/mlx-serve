//! Synthetic 4-layer parity proofs for the Amazon Ergo plugin against an independent pure-Zig FP32 reference:
//! dense ReLU^2 layer 0, OCP MXFP4 (`u8 -> u32`) ReLU^2 MoE layers 1..3 with FP32 `sigmoid_topk` routing,
//! per-expert & shared-expert output RMSNorm, 3:1 SWA-4 interleaved (`traditional=true`) FP32 RoPE vs global NoPE
//! layer 3, and FP32 spherical gated residuals across whole prefill, chunked prefill, multi-step decode, and SWA
//! window rollover.

const std = @import("std");
const plugin = @import("plugin.zig");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const conformance = @import("../../sdk/testing/conformance.zig");
const test_cache = @import("../../sdk/testing/cache_ops.zig");
const fixture = @import("../../sdk/testing/fixture.zig");
const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;
const parity = @import("../../sdk/testing/parity.zig");

const testing = std.testing;

const V = 64;
const H = 64;
const DENSE_I = 96;
const MOE_I = 64;
const SHARED_I = 48;
const HEADS = 4;
const KV = 2;
const HD = 16;
const E = 4;
const TOP_K = 2;
const WINDOW = 4;
const EPS: f32 = 1e-12;
const ROPE_THETA: f64 = 1_000_000.0;
const ROUTE_SCALE: f32 = 2.8284271247461903;

const E2M1_MAG = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

const prompt10 = [_]u32{ 3, 17, 42, 5, 61, 11, 29, 8, 53, 21 };

/// Round-to-nearest-even FP32 -> BF16 -> FP32 (matching safetensors BF16 storage and hardware BF16 casts).
fn roundBf16(v: f32) f32 {
    const b: u32 = @bitCast(v);
    const rounded = (b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    return @bitCast(rounded);
}

fn ue8m0(s: u8) f32 {
    return @bitCast(if (s == 0) @as(u32, 0x0040_0000) else @as(u32, s) << 23);
}

fn dequantMxfp4Elem(q: []const u8, sc: []const u8, e: usize, row: usize, col: usize, out_dim: usize, in_dim: usize) f32 {
    const byte = q[(e * out_dim + row) * (in_dim / 2) + (col / 2)];
    const nib: u8 = if ((col & 1) == 0) byte & 0x0f else byte >> 4;
    const mag = E2M1_MAG[nib & 7];
    const val: f32 = if ((nib & 8) != 0) -mag else mag;
    const s = ue8m0(sc[(e * out_dim + row) * (in_dim / 32) + (col / 32)]);
    return val * s;
}

const RefLayer = struct {
    attention_norm: []f32,
    post_attention_norm: []f32,
    post_attention_scale: []f32,
    ffn_norm: []f32,
    post_ffn_norm: []f32,
    post_ffn_scale: []f32,
    wqkv: []f32, // BF16-rounded [(HEADS+2*KV)*HD, H]
    wo: []f32, // BF16-rounded [H, HEADS*HD]
    q_norm: []f32,
    k_norm: []f32,
    // Dense (layer 0)
    dense_up: []f32 = &.{}, // BF16-rounded [DENSE_I, H]
    dense_down: []f32 = &.{}, // BF16-rounded [H, DENSE_I]
    // MoE (layers 1..3)
    up_q: []u8 = &.{},
    up_sc: []u8 = &.{},
    dn_q: []u8 = &.{},
    dn_sc: []u8 = &.{},
    expert_norm: []f32 = &.{}, // F32 [E, H]
    gate_kernel: []f32 = &.{}, // BF16-rounded [H, E]
    router_bias: []f32 = &.{}, // F32 [E]
    shared_up: []f32 = &.{}, // BF16-rounded [H, SHARED_I]
    shared_down: []f32 = &.{}, // BF16-rounded [SHARED_I, H]
    shared_norm: []f32 = &.{}, // F32 [H]
};

const RefPack = struct {
    tok_embeddings: []f32, // F32 [V, H]
    norm_w: []f32, // F32 [H]
    output_w: []f32, // BF16-rounded [V, H]
    layers: []RefLayer,
    global_every: u32,
    global_attn_scale: ?f32,
    window: u32,
    safetensors: []u8,
    config_json: []u8,

    fn build(a: std.mem.Allocator, seed: u64, n_layers: usize, global_every: u32, window: u32, global_scale: ?f32) !RefPack {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        var t = Tensors.init(a, seed);

        const randF32 = struct {
            fn f(al: std.mem.Allocator, r: std.Random, n: usize, scale: f32, bf16_round: bool) ![]f32 {
                const out = try al.alloc(f32, n);
                for (out) |*x| {
                    const v = r.floatNorm(f32) * scale;
                    x.* = if (bf16_round) roundBf16(v) else v;
                }
                return out;
            }
        }.f;
        const randNorm = struct {
            fn f(al: std.mem.Allocator, r: std.Random, n: usize) ![]f32 {
                const out = try al.alloc(f32, n);
                for (out) |*x| x.* = 0.6 + r.float(f32) * 0.8;
                return out;
            }
        }.f;

        const tok_emb = try randF32(a, rnd, V * H, 0.5, false);
        const norm_w = try randNorm(a, rnd, H);
        const output_w = try randF32(a, rnd, V * H, 0.2, true);
        try t.values("tok_embeddings.weight", .{}, &.{ V, H }, .F32, tok_emb);
        try t.values("norm.weight", .{}, &.{H}, .F32, norm_w);
        try t.values("output.weight", .{}, &.{ V, H }, .BF16, output_w);

        const layers = try a.alloc(RefLayer, n_layers);
        for (layers, 0..) |*L, i| {
            L.* = .{
                .attention_norm = try randNorm(a, rnd, H),
                .post_attention_norm = try randNorm(a, rnd, H),
                .post_attention_scale = try randF32(a, rnd, H, 1.2, false),
                .ffn_norm = try randNorm(a, rnd, H),
                .post_ffn_norm = try randNorm(a, rnd, H),
                .post_ffn_scale = try randF32(a, rnd, H, 1.2, false),
                .wqkv = try randF32(a, rnd, (HEADS + 2 * KV) * HD * H, 0.15, true),
                .wo = try randF32(a, rnd, H * HEADS * HD, 0.15, true),
                .q_norm = try randNorm(a, rnd, HD),
                .k_norm = try randNorm(a, rnd, HD),
            };
            try t.values("layers.{d}.attention_norm.weight", .{i}, &.{H}, .F32, L.attention_norm);
            try t.values("layers.{d}.post_attention_norm.weight", .{i}, &.{H}, .F32, L.post_attention_norm);
            try t.values("layers.{d}.post_attention_residual.scale", .{i}, &.{H}, .F32, L.post_attention_scale);
            try t.values("layers.{d}.ffn_norm.weight", .{i}, &.{H}, .F32, L.ffn_norm);
            try t.values("layers.{d}.post_ffn_norm.weight", .{i}, &.{H}, .F32, L.post_ffn_norm);
            try t.values("layers.{d}.post_ffn_residual.scale", .{i}, &.{H}, .F32, L.post_ffn_scale);
            try t.values("layers.{d}.attention.wqkv.weight", .{i}, &.{ (HEADS + 2 * KV) * HD, H }, .BF16, L.wqkv);
            try t.values("layers.{d}.attention.wo.weight", .{i}, &.{ H, HEADS * HD }, .BF16, L.wo);
            try t.values("layers.{d}.attention.q_norm.weight", .{i}, &.{HD}, .F32, L.q_norm);
            try t.values("layers.{d}.attention.k_norm.weight", .{i}, &.{HD}, .F32, L.k_norm);

            if (i == 0) {
                L.dense_up = try randF32(a, rnd, DENSE_I * H, 0.15, true);
                L.dense_down = try randF32(a, rnd, H * DENSE_I, 0.15, true);
                try t.values("layers.{d}.feed_forward.up.weight", .{i}, &.{ DENSE_I, H }, .BF16, L.dense_up);
                try t.values("layers.{d}.feed_forward.down.weight", .{i}, &.{ H, DENSE_I }, .BF16, L.dense_down);
            } else {
                L.up_q = try a.alloc(u8, E * MOE_I * (H / 2));
                rnd.bytes(L.up_q);
                L.up_sc = try a.alloc(u8, E * MOE_I * (H / 32));
                for (L.up_sc) |*s| s.* = 120 + rnd.uintLessThan(u8, 4);
                try t.put("layers.{d}.feed_forward.up_proj", .{i}, .U8, &.{ E, MOE_I, H / 2 }, L.up_q);
                try t.put("layers.{d}.feed_forward.up_proj_scale", .{i}, .U8, &.{ E, MOE_I, H / 32 }, L.up_sc);

                L.dn_q = try a.alloc(u8, E * H * (MOE_I / 2));
                rnd.bytes(L.dn_q);
                L.dn_sc = try a.alloc(u8, E * H * (MOE_I / 32));
                for (L.dn_sc) |*s| s.* = 120 + rnd.uintLessThan(u8, 4);
                try t.put("layers.{d}.feed_forward.down_proj", .{i}, .U8, &.{ E, H, MOE_I / 2 }, L.dn_q);
                try t.put("layers.{d}.feed_forward.down_proj_scale", .{i}, .U8, &.{ E, H, MOE_I / 32 }, L.dn_sc);

                L.expert_norm = try randNorm(a, rnd, E * H);
                L.gate_kernel = try randF32(a, rnd, H * E, 0.4, true);
                L.router_bias = try randF32(a, rnd, E, 0.25, false);
                L.shared_up = try randF32(a, rnd, H * SHARED_I, 0.15, true);
                L.shared_down = try randF32(a, rnd, SHARED_I * H, 0.15, true);
                L.shared_norm = try randNorm(a, rnd, H);

                try t.values("layers.{d}.feed_forward.expert_output_norm.scale", .{i}, &.{ E, H }, .F32, L.expert_norm);
                try t.values("layers.{d}.feed_forward.gate_kernel", .{i}, &.{ H, E }, .BF16, L.gate_kernel);
                try t.values("layers.{d}.feed_forward.router_bias", .{i}, &.{E}, .F32, L.router_bias);
                try t.values("layers.{d}.feed_forward.shared_up_proj", .{i}, &.{ H, SHARED_I }, .BF16, L.shared_up);
                try t.values("layers.{d}.feed_forward.shared_down_proj", .{i}, &.{ SHARED_I, H }, .BF16, L.shared_down);
                try t.values("layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i}, &.{H}, .F32, L.shared_norm);
            }
        }

        const scale_str = if (global_scale) |gs|
            try std.fmt.allocPrint(a, "{d}", .{gs})
        else
            try a.dupe(u8, "null");
        const cfg_json = try std.fmt.allocPrint(a,
            \\{{"architectures":["ErgoForCausalLM"],"model_type":"ergo","bos_token_id":2,"eos_token_id":1,
            \\ "tie_word_embeddings":false,"vocab_size":{d},"max_position_embeddings":4096,"num_hidden_layers":{d},
            \\ "num_dense_blocks":1,"hidden_size":{d},"first_dense_intermediate_size":{d},"intermediate_size":{d},
            \\ "moe_intermediate_size":{d},"shared_intermediate_size":{d},"moe_latent_size":0,"num_attention_heads":{d},
            \\ "num_key_value_heads":{d},"head_dim":{d},"local_attention_window":{d},"global_attention_every_n_layers":{d},
            \\ "global_attention_scale":{s},"rope_theta":1000000.0,"rms_norm_eps":1e-12,"num_experts":{d},
            \\ "num_experts_per_tok":{d},"moe_expert_output_rms_norm":true,"moe_routed_scaling_factor":2.8284271247461903,
            \\ "moe_routing_method":"sigmoid_topk","quantization_config":{{"quant_method":"mxfp4"}}}}
        , .{ V, n_layers, H, DENSE_I, MOE_I, MOE_I, SHARED_I, HEADS, KV, HD, window, global_every, scale_str, E, TOP_K });

        return .{
            .tok_embeddings = tok_emb,
            .norm_w = norm_w,
            .output_w = output_w,
            .layers = layers,
            .global_every = global_every,
            .global_attn_scale = global_scale,
            .window = window,
            .safetensors = try t.bytes(),
            .config_json = cfg_json,
        };
    }

    fn asFixture(self: *const RefPack, a: std.mem.Allocator) !fixture.Fixture {
        return .{ .files = try a.dupe(fixture.File, &.{
            .{ .name = "config.json", .bytes = self.config_json },
            .{ .name = "model.safetensors", .bytes = self.safetensors },
        }) };
    }

    /// Independent pure-Zig forward over `tokens` (`[T]`): returns `[T * V]` FP32 logits.
    fn forwardRef(self: *const RefPack, a: std.mem.Allocator, tokens: []const u32) ![]f32 {
        const T = tokens.len;
        const h = try a.alloc(f32, T * H);
        for (tokens, 0..) |tok, ti| @memcpy(h[ti * H ..][0..H], self.tok_embeddings[tok * H ..][0..H]);

        const q_all = try a.alloc(f32, T * HEADS * HD);
        const k_all = try a.alloc(f32, T * KV * HD);
        const v_all = try a.alloc(f32, T * KV * HD);
        const scores_buf = try a.alloc(f64, T);

        for (self.layers, 0..) |L, li| {
            const is_global = self.global_every > 0 and ((li + 1) % self.global_every) == 0;
            // 1. Attention sublayer
            for (0..T) |ti| {
                var x_in: [H]f32 = undefined;
                rmsNormVec(h[ti * H ..][0..H], L.attention_norm, &x_in, true);
                const qkv_dim = (HEADS + 2 * KV) * HD;
                var qkv: [qkv_dim]f32 = undefined;
                for (0..qkv_dim) |o| {
                    var acc: f64 = 0;
                    for (0..H) |j| acc += @as(f64, x_in[j]) * @as(f64, L.wqkv[o * H + j]);
                    qkv[o] = roundBf16(@floatCast(acc));
                }
                for (0..HEADS) |qh| {
                    var qv: [HD]f32 = undefined;
                    rmsNormVec(qkv[qh * HD ..][0..HD], L.q_norm, &qv, true);
                    if (!is_global) applyTraditionalRope(&qv, ti) else if (self.global_attn_scale) |gs| {
                        const sc = roundBf16(@sqrt(gs));
                        for (&qv) |*e_val| e_val.* = roundBf16(e_val.* * sc);
                    }
                    @memcpy(q_all[(ti * HEADS + qh) * HD ..][0..HD], &qv);
                }
                for (0..KV) |kh| {
                    var kv_vec: [HD]f32 = undefined;
                    rmsNormVec(qkv[(HEADS + kh) * HD ..][0..HD], L.k_norm, &kv_vec, true);
                    if (!is_global) applyTraditionalRope(&kv_vec, ti) else if (self.global_attn_scale) |gs| {
                        const sc = roundBf16(@sqrt(gs));
                        for (&kv_vec) |*e_val| e_val.* = roundBf16(e_val.* * sc);
                    }
                    @memcpy(k_all[(ti * KV + kh) * HD ..][0..HD], &kv_vec);
                    @memcpy(v_all[(ti * KV + kh) * HD ..][0..HD], qkv[(HEADS + KV + kh) * HD ..][0..HD]);
                }
            }

            const attn_scale: f64 = 1.0 / @sqrt(@as(f64, HD));
            const group = HEADS / KV;
            for (0..T) |ti| {
                const start: usize = if (is_global or ti + 1 <= self.window) 0 else ti + 1 - self.window;
                var merged: [HEADS * HD]f32 = undefined;
                for (0..HEADS) |qh| {
                    const kh = qh / group;
                    const qv = q_all[(ti * HEADS + qh) * HD ..][0..HD];
                    var max_sc: f64 = -std.math.inf(f64);
                    for (start..ti + 1) |kj| {
                        const kv_vec = k_all[(kj * KV + kh) * HD ..][0..HD];
                        var dot: f64 = 0;
                        for (0..HD) |d| dot += @as(f64, qv[d]) * @as(f64, kv_vec[d]);
                        const sc = dot * attn_scale;
                        scores_buf[kj] = sc;
                        max_sc = @max(max_sc, sc);
                    }
                    var denom: f64 = 0;
                    for (start..ti + 1) |kj| {
                        scores_buf[kj] = @exp(scores_buf[kj] - max_sc);
                        denom += scores_buf[kj];
                    }
                    for (0..HD) |d| {
                        var acc: f64 = 0;
                        for (start..ti + 1) |kj| acc += (scores_buf[kj] / denom) * @as(f64, v_all[(kj * KV + kh) * HD + d]);
                        merged[qh * HD + d] = roundBf16(@floatCast(acc));
                    }
                }
                var attn_out: [H]f32 = undefined;
                for (0..H) |o| {
                    var acc: f64 = 0;
                    for (0..HEADS * HD) |j| acc += @as(f64, merged[j]) * @as(f64, L.wo[o * (HEADS * HD) + j]);
                    attn_out[o] = roundBf16(@floatCast(acc));
                }
                applySphericalResidual(h[ti * H ..][0..H], &attn_out, L.post_attention_norm, L.post_attention_scale);
            }

            // 2. FFN sublayer
            for (0..T) |ti| {
                var x_in: [H]f32 = undefined;
                rmsNormVec(h[ti * H ..][0..H], L.ffn_norm, &x_in, true);
                var ffn_out: [H]f32 = undefined;
                if (li == 0) {
                    var up_act: [DENSE_I]f32 = undefined;
                    for (0..DENSE_I) |o| {
                        var acc: f64 = 0;
                        for (0..H) |j| acc += @as(f64, x_in[j]) * @as(f64, L.dense_up[o * H + j]);
                        const r = @max(@as(f32, 0.0), roundBf16(@floatCast(acc)));
                        up_act[o] = roundBf16(r * r);
                    }
                    for (0..H) |o| {
                        var acc: f64 = 0;
                        for (0..DENSE_I) |j| acc += @as(f64, up_act[j]) * @as(f64, L.dense_down[o * DENSE_I + j]);
                        ffn_out[o] = roundBf16(@floatCast(acc));
                    }
                } else {
                    // Router in FP32
                    var sig: [E]f32 = undefined;
                    var sel_key: [E]f32 = undefined;
                    for (0..E) |e| {
                        var acc: f64 = 0;
                        for (0..H) |j| acc += @as(f64, x_in[j]) * @as(f64, L.gate_kernel[j * E + e]);
                        sig[e] = @floatCast(1.0 / (1.0 + @exp(-acc)));
                        sel_key[e] = sig[e] + L.router_bias[e];
                    }
                    var top_idx: [TOP_K]usize = undefined;
                    var used: [E]bool = @splat(false);
                    for (0..TOP_K) |k| {
                        var best: usize = 0;
                        var best_v: f32 = -std.math.inf(f32);
                        for (0..E) |e| if (!used[e] and sel_key[e] > best_v) {
                            best_v = sel_key[e];
                            best = e;
                        };
                        used[best] = true;
                        top_idx[k] = best;
                    }
                    var w_sum: f64 = 0;
                    for (top_idx) |e| w_sum += @as(f64, sig[e]);
                    var top_w: [TOP_K]f32 = undefined;
                    for (top_idx, 0..) |e, k| {
                        top_w[k] = roundBf16(@floatCast((@as(f64, sig[e]) / (w_sum + 1e-20)) * @as(f64, ROUTE_SCALE)));
                    }

                    var routed_acc: [H]f64 = @splat(0);
                    for (top_idx, 0..) |e, k| {
                        var act: [MOE_I]f32 = undefined;
                        for (0..MOE_I) |o| {
                            var acc: f64 = 0;
                            for (0..H) |j| acc += @as(f64, x_in[j]) * @as(f64, dequantMxfp4Elem(L.up_q, L.up_sc, e, o, j, MOE_I, H));
                            const r = @max(@as(f32, 0.0), roundBf16(@floatCast(acc)));
                            act[o] = roundBf16(r * r);
                        }
                        var dn_raw: [H]f32 = undefined;
                        for (0..H) |o| {
                            var acc: f64 = 0;
                            for (0..MOE_I) |j| acc += @as(f64, act[j]) * @as(f64, dequantMxfp4Elem(L.dn_q, L.dn_sc, e, o, j, H, MOE_I));
                            dn_raw[o] = roundBf16(@floatCast(acc));
                        }
                        var dn_norm: [H]f32 = undefined;
                        rmsNormVec(&dn_raw, L.expert_norm[e * H ..][0..H], &dn_norm, true);
                        for (0..H) |o| routed_acc[o] += @as(f64, dn_norm[o]) * @as(f64, top_w[k]);
                    }

                    var sh_act: [SHARED_I]f32 = undefined;
                    for (0..SHARED_I) |o| {
                        var acc: f64 = 0;
                        for (0..H) |j| acc += @as(f64, x_in[j]) * @as(f64, L.shared_up[j * SHARED_I + o]);
                        const r = @max(@as(f32, 0.0), roundBf16(@floatCast(acc)));
                        sh_act[o] = roundBf16(r * r);
                    }
                    var sh_dn: [H]f32 = undefined;
                    for (0..H) |o| {
                        var acc: f64 = 0;
                        for (0..SHARED_I) |j| acc += @as(f64, sh_act[j]) * @as(f64, L.shared_down[j * H + o]);
                        sh_dn[o] = roundBf16(@floatCast(acc));
                    }
                    var sh_normed: [H]f32 = undefined;
                    rmsNormVec(&sh_dn, L.shared_norm, &sh_normed, true);
                    for (0..H) |o| ffn_out[o] = roundBf16(roundBf16(@floatCast(routed_acc[o])) + sh_normed[o]);
                }
                applySphericalResidual(h[ti * H ..][0..H], &ffn_out, L.post_ffn_norm, L.post_ffn_scale);
            }
        }

        // Final norm + output head
        const logits = try a.alloc(f32, T * V);
        for (0..T) |ti| {
            var fin: [H]f32 = undefined;
            rmsNormVec(h[ti * H ..][0..H], self.norm_w, &fin, true);
            for (0..V) |v| {
                var acc: f64 = 0;
                for (0..H) |j| acc += @as(f64, fin[j]) * @as(f64, self.output_w[v * H + j]);
                logits[ti * V + v] = @floatCast(acc);
            }
        }
        return logits;
    }
};

fn rmsNormVec(x: []const f32, w: []const f32, out: []f32, cast_bf16: bool) void {
    var ss: f64 = 0;
    for (x) |v| ss += @as(f64, v) * @as(f64, v);
    const inv: f64 = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + @as(f64, EPS));
    for (x, w, out) |xv, wv, *o| {
        const y: f32 = @floatCast(@as(f64, xv) * inv * @as(f64, wv));
        o.* = if (cast_bf16) roundBf16(y) else y;
    }
}

fn applyTraditionalRope(vec: []f32, pos: usize) void {
    const d = vec.len;
    const p_f: f64 = @floatFromInt(pos);
    for (0..d / 2) |i| {
        const freq = 1.0 / std.math.pow(f64, ROPE_THETA, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(d)));
        const ang = p_f * freq;
        const c = @cos(ang);
        const s = @sin(ang);
        const x0: f64 = vec[2 * i];
        const x1: f64 = vec[2 * i + 1];
        vec[2 * i] = roundBf16(@floatCast(x0 * c - x1 * s));
        vec[2 * i + 1] = roundBf16(@floatCast(x0 * s + x1 * c));
    }
}

fn applySphericalResidual(res: []f32, branch: []const f32, post_norm_w: []const f32, scale: []const f32) void {
    var normed: [H]f32 = undefined;
    rmsNormVec(branch, post_norm_w, &normed, false);
    for (res, normed, scale) |*rv, nv, sv| {
        const w: f64 = sv;
        const b = 1.0 / (1.0 + @exp(-w));
        const sp = if (w > 0) w + @log(1.0 + @exp(-w)) else @log(1.0 + @exp(w));
        const r = @sqrt(1.0 + b) * @exp(-0.5 * sp);
        rv.* = @floatCast(b * @as(f64, nv) + r * @as(f64, rv.*));
    }
}

fn step(a: std.mem.Allocator, pack: *conformance.Loaded, cache: *test_cache.TestCache, tokens: []const u32, pos: usize, logits: abi.Logits) ![]f32 {
    var h = [_]abi.Handle{cache.handle()};
    const slot = [_]u32{0};
    const positions = [_]u32{@intCast(pos)};
    var out: abi.ForwardOut = .{};
    const mode: abi.Mode = if (tokens.len == 1) .decode else .prefill;
    const v = pack.table.forward(pack.model, &.{
        .mode = mode,
        .logits = logits,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .slots = .of(&slot),
        .positions = .of(&positions),
        .caches = .of(&h),
        .cache_ops = &test_cache.ops,
    }, &out);
    try testing.expect(v.isOk());
    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    return conformance.consumeF32(a, out.logits);
}

fn expectRowsClose(ours: []const f32, ref: []const f32, min_cos: f64) !void {
    try testing.expectEqual(ref.len, ours.len);
    const rows = ref.len / V;
    const cmp = parity.qwen4CompareRows(ours, ref, rows, V);
    const misses = parity.decidedMisses(ours, ref, rows, V);
    if (cmp.min_cos <= min_cos or misses > 0)
        std.debug.print("[ergo proof] {d} rows: min cos {d:.6}, decided misses {d}\n", .{ rows, cmp.min_cos, misses });
    try testing.expect(cmp.min_cos > min_cos and misses == 0);
}

fn runFourLayerParity(gpu: bool, global_scale: ?f32) !void {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    const ref_pack = try RefPack.build(ar, if (global_scale != null) 0xE262 else 0xE261, 4, 4, WINDOW, global_scale);
    const ref_logits = try ref_pack.forwardRef(ar, &prompt10);

    var pack = try conformance.Loaded.openWith(testing.io, ar, plugin.plugin.name, &plugin.table, try ref_pack.asFixture(ar), .{ .gpu = gpu });
    defer pack.close();

    // 1. Whole prefill (10 tokens, crossing SWA window=4).
    var whole_cache = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
    defer whole_cache.deinit();
    const whole = try step(a, &pack, &whole_cache, &prompt10, 0, .all_rows);
    defer a.free(whole);
    try expectRowsClose(whole, ref_logits, 0.999);

    // 2. Prefill 6 tokens (past window=4) + 4 decode steps (rolling SWA window forward 4 times).
    var dec_cache = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
    defer dec_cache.deinit();
    const pre6 = try step(a, &pack, &dec_cache, prompt10[0..6], 0, .all_rows);
    defer a.free(pre6);
    try expectRowsClose(pre6, ref_logits[0 .. 6 * V], 0.999);
    try expectRowsClose(pre6, whole[0 .. 6 * V], 0.9995);
    for (6..prompt10.len) |pos| {
        const row = try step(a, &pack, &dec_cache, prompt10[pos .. pos + 1], pos, .last_row);
        defer a.free(row);
        try expectRowsClose(row, ref_logits[pos * V ..][0..V], 0.999);
        try expectRowsClose(row, whole[pos * V ..][0..V], 0.9995);
    }

    // 3. Chunked prefill (3 + 4 + 3 across window=4 boundary).
    var chunk_cache = try test_cache.TestCache.init(a, pack.parsed.shell.num_hidden_layers);
    defer chunk_cache.deinit();
    var at: usize = 0;
    for ([_]usize{ 3, 4, 3 }) |n| {
        const rows = try step(a, &pack, &chunk_cache, prompt10[at .. at + n], at, .all_rows);
        defer a.free(rows);
        try expectRowsClose(rows, ref_logits[at * V .. (at + n) * V], 0.999);
        try expectRowsClose(rows, whole[at * V .. (at + n) * V], 0.9995);
        at += n;
    }
}

// ── tests ──

test "ergo proof: ErgoHead accumulates in FP32 and rounds input to weight dtype" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    var shared = bases.Shared.init(EPS, EPS);
    defer shared.deinit();
    var ctx: block.Ctx = .{ .g = &g, .mode = .decode, .rows = 1, .positions = &.{0}, .shared = &shared };

    // Exact BF16 inputs and weights whose true FP32 dot products are 128.125 and 128.25:
    // near 128.0, 1 BF16 ULP is 1.0, so a BF16-accumulating or BF16-output head collapses both to 128.0.
    const x_vals = [_]f32{ 1024.0, 1024.0, 128.0, 1.0 };
    const w_vals = [_]f32{
        1.0, -1.0, 1.0, 0.125,
        1.0, -1.0, 1.0, 0.25,
    };
    const x_bf16 = try g.astype(try g.fromSlice(f32, &x_vals, &.{ 1, 1, 4 }), .bfloat16);
    const w_bf16 = try g.astype(try g.fromSlice(f32, &w_vals, &.{ 2, 4 }), .bfloat16);
    const head: plugin.ErgoHead.Weights = .{ .w = w_bf16 };

    const logits = try plugin.ErgoHead.forward(&head, &ctx, x_bf16);
    try testing.expectEqual(ops.Dtype.float32, ops.dtype(logits));
    const got = try parity.evalToF32(testing.allocator, logits, 2, s);
    defer testing.allocator.free(got);
    try testing.expectApproxEqAbs(@as(f32, 128.125), got[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 128.25), got[1], 1e-4);
    try testing.expect(got[1] > got[0]);

    // cast_input_to_weight_dtype=True: an FP32 input perturbation smaller than 0.5 BF16 ULP rounds away.
    const x_f32_pert = [_]f32{ 1024.0, 1024.0, 128.0, 1.0 + 1e-4 };
    const x_f32 = try g.fromSlice(f32, &x_f32_pert, &.{ 1, 1, 4 });
    const logits_pert = try plugin.ErgoHead.forward(&head, &ctx, x_f32);
    const got_pert = try parity.evalToF32(testing.allocator, logits_pert, 2, s);
    defer testing.allocator.free(got_pert);
    try testing.expectEqualSlices(f32, got, got_pert);
}

test "ergo proof: sphericalGates preserves b^2 + r^2 == 1 without cancellation across extreme scales" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const scales = [_]f32{ -50.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 50.0 };
    const arr = mlx.mlx_array_new_data(&scales, &[_]c_int{scales.len}, 1, .float32);
    defer _ = mlx.mlx_array_free(arr);
    const gates = try plugin.sphericalGates(arr, s);
    defer {
        _ = mlx.mlx_array_free(gates[0]);
        _ = mlx.mlx_array_free(gates[1]);
    }
    const bs = try parity.evalToF32(testing.allocator, gates[0], scales.len, s);
    defer testing.allocator.free(bs);
    const rs = try parity.evalToF32(testing.allocator, gates[1], scales.len, s);
    defer testing.allocator.free(rs);

    for (scales, bs, rs) |w_f32, b_got, r_got| {
        try testing.expect(std.math.isFinite(b_got) and std.math.isFinite(r_got));
        const w: f64 = w_f32;
        const b_want = 1.0 / (1.0 + @exp(-w));
        const sp = if (w > 0) w + @log(1.0 + @exp(-w)) else @log(1.0 + @exp(w));
        const r_want = @sqrt(1.0 + b_want) * @exp(-0.5 * sp);
        try testing.expectApproxEqAbs(b_want, @as(f64, b_got), 1e-6);
        try testing.expectApproxEqAbs(r_want, @as(f64, r_got), 1e-6 + 1e-5 * r_want);
        const norm2 = @as(f64, b_got) * @as(f64, b_got) + @as(f64, r_got) * @as(f64, r_got);
        try testing.expectApproxEqAbs(@as(f64, 1.0), norm2, 1e-5);
    }
    // At s=+50, naive sqrt(1 - sigmoid(50)^2) collapses to 0 in f32; the softplus form stays strictly positive.
    try testing.expect(rs[scales.len - 1] > 1e-12);
}

test "ergo proof: synthetic 4-layer pack (dense L0, MXFP4 MoE L1-3, SWA-4 interleaved RoPE, global NoPE L3) matches independent FP32 reference across prefill, decode and SWA rollover" {
    try runFourLayerParity(false, null);
}

test "ergo proof: GPU stream synthetic 4-layer pack matches independent FP32 reference across prefill, decode and SWA rollover" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try runFourLayerParity(true, null);
}

test "ergo proof: global_attention_scale scales Q and K on global NoPE layers" {
    try runFourLayerParity(false, 2.25);
}

test "ergo proof: global NoPE ignores earlier token order and sees past the window; sliding RoPE depends on order and drops keys past the window" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    // 1-layer global NoPE (global_every=1): swapping tokens 0 and 1 leaves token 2's logits invariant,
    // and changing token 0 still moves token 6's logits (past window=4).
    {
        const gp = try RefPack.build(ar, 0xE263, 1, 1, WINDOW, null);
        var pack = try conformance.Loaded.openWith(testing.io, ar, plugin.plugin.name, &plugin.table, try gp.asFixture(ar), .{ .gpu = false });
        defer pack.close();

        const seq_a = [_]u32{ 5, 19, 31 };
        const seq_b = [_]u32{ 19, 5, 31 };
        var c1 = try test_cache.TestCache.init(a, 1);
        defer c1.deinit();
        var c2 = try test_cache.TestCache.init(a, 1);
        defer c2.deinit();
        const la = try step(a, &pack, &c1, &seq_a, 0, .last_row);
        defer a.free(la);
        const lb = try step(a, &pack, &c2, &seq_b, 0, .last_row);
        defer a.free(lb);
        try testing.expect(parity.maxAbsDiff(la, lb) < 5e-2);

        const long_a = [_]u32{ 5, 19, 31, 7, 13, 27, 41 };
        const long_b = [_]u32{ 44, 19, 31, 7, 13, 27, 41 };
        var c3 = try test_cache.TestCache.init(a, 1);
        defer c3.deinit();
        var c4 = try test_cache.TestCache.init(a, 1);
        defer c4.deinit();
        const llong_a = try step(a, &pack, &c3, &long_a, 0, .last_row);
        defer a.free(llong_a);
        const llong_b = try step(a, &pack, &c4, &long_b, 0, .last_row);
        defer a.free(llong_b);
        try testing.expect(parity.maxAbsDiff(llong_a, llong_b) > 1e-2);
    }

    // 1-layer sliding-4 with interleaved RoPE (global_every=4): swapping tokens 0 and 1 moves token 2's logits,
    // and changing token 0 leaves token 6's logits untouched (outside the 4-token window {3,4,5,6}).
    {
        const sp = try RefPack.build(ar, 0xE264, 1, 4, WINDOW, null);
        var pack = try conformance.Loaded.openWith(testing.io, ar, plugin.plugin.name, &plugin.table, try sp.asFixture(ar), .{ .gpu = false });
        defer pack.close();

        const seq_a = [_]u32{ 5, 19, 31 };
        const seq_b = [_]u32{ 19, 5, 31 };
        var c1 = try test_cache.TestCache.init(a, 1);
        defer c1.deinit();
        var c2 = try test_cache.TestCache.init(a, 1);
        defer c2.deinit();
        const la = try step(a, &pack, &c1, &seq_a, 0, .last_row);
        defer a.free(la);
        const lb = try step(a, &pack, &c2, &seq_b, 0, .last_row);
        defer a.free(lb);
        try testing.expect(parity.maxAbsDiff(la, lb) > 1e-3);

        // 7-token prefill: token 0 is outside window=4 for position 6 (attending {3, 4, 5, 6}).
        const long_a = [_]u32{ 5, 19, 31, 7, 13, 27, 41 };
        const long_b = [_]u32{ 44, 19, 31, 7, 13, 27, 41 };
        var c3 = try test_cache.TestCache.init(a, 1);
        defer c3.deinit();
        var c4 = try test_cache.TestCache.init(a, 1);
        defer c4.deinit();
        const llong_a = try step(a, &pack, &c3, &long_a, 0, .last_row);
        defer a.free(llong_a);
        const llong_b = try step(a, &pack, &c4, &long_b, 0, .last_row);
        defer a.free(llong_b);
        try testing.expect(parity.maxAbsDiff(llong_a, llong_b) < 1e-5);
    }
}
