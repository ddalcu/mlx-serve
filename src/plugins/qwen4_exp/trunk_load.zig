//! Builds the trunk from a pack's loaded map: the embedding and head, the layers (the engine's MoE layer binder),
//! the YaRN tables, the final mixer, an eval of every trunk weight, a layer at a time, then the n-gram state and
//! table and the MTP head. The map stays the caller's (the trunk borrows its arrays).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const model = @import("../../sdk/config/model.zig");
const qwen4_mod = @import("qwen4_exp.zig");
const ple_gpu = @import("ple_gpu.zig");
const distributed_mod = @import("../../engines/mlx/cluster/distributed.zig");
const fused_rows = @import("../../sdk/blocks/linear/fused_rows.zig");
const Trunk = @import("trunk.zig").Trunk;
const loadHcWeights = @import("load.zig").loadHcWeights;
const splitMergedInject = @import("load.zig").splitMergedInject;
const splitPackedExperts = @import("load.zig").splitPackedExperts;
const nameOqh = @import("load.zig").nameOqh;
const transposeTorchConvs = @import("load.zig").transposeTorchConvs;
const loadQwen4Mtp = @import("mtp.zig").loadQwen4Mtp;
const qsaNaxArm = @import("qsa/gather.zig").qsaNaxArm;
const qsaScoreFusedArm = @import("../../sdk/blocks/attention/sparse_block/score.zig").qsaScoreFusedArm;
const checkQsaCompressRatio = @import("qsa/history.zig").checkQsaCompressRatio;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const initMoeLayers = @import("../../engines/mlx/load/layers_layered.zig").initMoeLayers;
const weights_util = @import("../../engines/mlx/load/weights.zig");
const quantizeHeadMxfp8 = @import("../../sdk/quant/mxfp8.zig").quantizeHeadMxfp8;
const computeYarnFreqs = @import("../../sdk/blocks/rope/yarn.zig").computeYarnFreqs;
const yarnSpec = @import("../../engines/mlx/methods/yarn.zig").yarnSpec;
const gguf_kernels = @import("../../sdk/quant/gguf/root.zig").kernels;
const mtp_nax_profile = @import("../../engines/mlx/spec/mtp_nax_profile.zig");
const MoeLayerWeights = @import("../../engines/mlx/layer_weights.zig").MoeLayerWeights;
const ternaryKernelCandidate = @import("../../sdk/quant/ternary.zig").ternaryKernelCandidate;
const firstNonTernaryBias = @import("../../sdk/quant/ternary.zig").firstNonTernaryBias;
const plugin_abi = @import("../../abi/plugin.zig");
const outside_mod = @import("outside.zig");
const headPrefix = @import("mtp.zig").headPrefix;
const streamed = @import("../../sdk/weights/streamed.zig");
const Routed = @import("../../sdk/weights/routed.zig").Routed;
const moe_block = @import("../../sdk/bases/blocks/moe.zig");
const computeQuantParams = @import("../../sdk/quant/params.zig").computeQuantParams;

/// A config field or bound weight the trunk's forward never reads (its arms are another family's), named; null when
/// none. The plugin's config and the layer binder produce none of these for a qwen4_exp pack, so a hit is a layout
/// the trunk has to learn before it serves it.
pub fn unservedLayout(config: *const model.ModelConfig, layers: []const MoeLayerWeights) ?[]const u8 {
    if (config.hadamard_block != 0) return "Hadamard rotations";
    if (config.norm_groups > 1) return "grouped norms";
    if (config.moe_sigmoid_router or config.moe_logit_select) return "a sigmoid router";
    if (config.kda_vector_gate or config.kda_gate_lower_bound != 0) return "a KDA gate";
    if (!config.kda_sigmoid_out_gate) return "a swish output gate";
    if (config.swiglu_clamp or config.swiglu_limit != 0) return "a clamped SwiGLU";
    if (config.hidden_act != .silu) return "a non-SiLU activation";
    if (config.scale_embeddings) return "scaled embeddings";
    for (layers) |*lw| {
        if (lw.shared_mlp != null) return "another family's layer blocks";
        switch (lw.mlp) {
            .moe => |*mw| {
                if (mw.expert_bias != null) return "an expert selection bias";
                if (mw.router_scale != null) return "a router norm scale";
                if (mw.shared_ungated) return "an ungated shared expert";
            },
            .dense => {},
        }
    }
    return null;
}

pub const Options = struct {
    /// Quantize a dense bf16 head to MXFP8 at load (the lossy `lm_head_mxfp8` setting).
    head_mxfp8: bool = false,
    /// The plugin load an outside quant plugin's table opens for; null: none is asked.
    ctx: ?*const plugin_abi.LoadCtx = null,
    /// The pack names `trunk_quant` (`Config.trunk_quant`): only the outside plugin claiming it reads its linears.
    trunk_quant: bool = false,
    /// The pack names `expert_quant` (`Config.expert_quant`): only the outside plugin claiming it reads its experts.
    expert_quant: bool = false,
    /// Active KV bit width (`16` = dense bf16, `8`/`4` = affine quantized KV) for `ple_gpu.autoCtxRoom`.
    kv_bits: u64 = 16,
    /// Resident bytes reserved for opt-in W8A8 prefill copies built immediately after trunk load.
    w8a8_extra_bytes: u64 = 0,
    /// Routed experts streamed from the MLX pack (`stream_experts`); null when experts stay resident.
    experts: ?*streamed.Streamed = null,

    fn pleMode(opts: Options) ple_gpu.Mode {
        const mode = ple_gpu.pleGpu().mode;
        const ctx = opts.ctx orelse return mode;
        const settings = ctx.settings_json.slice();
        if (settings.len == 0) return mode;
        const parsed = std.json.parseFromSlice(struct { host_ple: bool = false }, std.heap.c_allocator, settings, .{ .ignore_unknown_fields = true }) catch return mode;
        defer parsed.deinit();
        return if (parsed.value.host_ple) .off else mode;
    }
};

/// Resident weight bytes billed to `ple_gpu.load`: include the opt-in W8A8 prefill bank on a
/// single Mac (`w8a8.Bank.init` refuses distributed ranks).
fn pleGpuModelBytes(config: *const model.ModelConfig, weights_bytes: usize, w8a8_extra_bytes: u64) u64 {
    const w8a8_extra = if (config.dist_span != null or config.dist_shard != null) 0 else w8a8_extra_bytes;
    return @as(u64, weights_bytes) +| w8a8_extra;
}

/// `config` is borrowed for the trunk's life; `weights` must outlive it.
pub fn load(io: std.Io, a: std.mem.Allocator, config: *const model.ModelConfig, weights: *model.Weights, opts: Options) !Trunk {
    const s = mlx.gpuStream();
    if (config.indexer_budget != 0) {
        qsaScoreFusedArm();
        qsaNaxArm();
    }
    if (config.hc_count != 0) try splitMergedInject(weights, config.hc_lowrank, config.hc_count, s);
    try splitPackedExperts(weights, s);
    try nameOqh(weights);
    try transposeTorchConvs(weights, s);
    const prefix = config.weight_prefix;
    var name_buf: [256]u8 = undefined;

    // The outside quant plugin claiming the pack: its linears now, its banks once the layers are bound. The table is
    // the load's; the weights it loaded stay the trunk's.
    const ext: ?*outside_mod.Outside = if (opts.ctx) |ctx| try outside_mod.Outside.open(a, ctx, weights, s) else null;
    errdefer if (ext) |o| o.destroy();
    defer if (ext) |o| o.load.close();
    try bindOutside(ext, config, weights, opts, s);

    // Dense tables (float dtype) carry no scales; bias-less quant modes carry no biases.
    const bias_mandatory = config.quant_bits > 0 and config.quant_mode.hasBiases();
    const emb_w = weights_util.getNamedWeight(weights, &name_buf, prefix, "embed_tokens", "weight") orelse {
        log.err("MISSING WEIGHT: {s}.embed_tokens.weight\n", .{prefix});
        return error.MissingWeight;
    };
    const emb_dense = weights_util.floatDtypeTable(mlx.mlx_array_dtype(emb_w));
    const emb_s = if (emb_dense) mlx.mlx_array_new() else weights_util.getNamedWeight(weights, &name_buf, prefix, "embed_tokens", "scales") orelse {
        log.err("MISSING WEIGHT: {s}.embed_tokens.scales\n", .{prefix});
        return error.MissingWeight;
    };
    const emb_b = if (emb_dense) mlx.mlx_array_new() else weights_util.getNamedWeight(weights, &name_buf, prefix, "embed_tokens", "biases") orelse blk: {
        if (biasesRequired(bias_mandatory, emb_w, emb_s)) {
            log.err("MISSING WEIGHT: {s}.embed_tokens.biases\n", .{prefix});
            return error.MissingWeight;
        }
        break :blk mlx.mlx_array_new();
    };

    // A nested decoder's head is a sibling of `model`.
    var head_key_buf: [160]u8 = undefined;
    var head_key: ?[]const u8 = null;
    var lm_head_w: mlx.mlx_array = undefined;
    var lm_head_s: mlx.mlx_array = undefined;
    var lm_head_b: mlx.mlx_array = undefined;
    {
        const lm_prefix = if (std.mem.eql(u8, prefix, "language_model.model")) "language_model" else prefix;
        if (weights_util.getWeightFmtOpt(weights, &name_buf, "{s}.lm_head.weight", lm_prefix)) |w| {
            lm_head_w = w;
            const head_dense = weights_util.floatDtypeTable(mlx.mlx_array_dtype(w));
            lm_head_s = if (head_dense) mlx.mlx_array_new() else try weights_util.getWeightFmt(weights, &name_buf, "{s}.lm_head.scales", lm_prefix);
            lm_head_b = if (head_dense)
                mlx.mlx_array_new()
            else if (biasesRequired(bias_mandatory, w, lm_head_s))
                try weights_util.getWeightFmt(weights, &name_buf, "{s}.lm_head.biases", lm_prefix)
            else
                weights_util.getWeightFmtOpt(weights, &name_buf, "{s}.lm_head.biases", lm_prefix) orelse mlx.mlx_array_new();
            head_key = std.fmt.bufPrint(&head_key_buf, "{s}.lm_head.weight", .{lm_prefix}) catch null;
        } else if (weights.get("lm_head.weight")) |w| {
            lm_head_w = w;
            head_key = "lm_head.weight";
            lm_head_s = weights.get("lm_head.scales") orelse emb_s;
            lm_head_b = weights.get("lm_head.biases") orelse emb_b;
        } else if (config.tie_word_embeddings) {
            lm_head_w = emb_w;
            lm_head_s = emb_s;
            lm_head_b = emb_b;
        } else {
            log.err("MISSING WEIGHT: lm_head.weight\n", .{});
            return error.MissingWeight;
        }
    }
    if (opts.head_mxfp8) {
        if (head_key != null and lm_head_s.ctx == null) {
            lm_head_s = try quantizeHeadMxfp8(weights, head_key.?, lm_head_w, s);
            lm_head_w = weights.get(head_key.?).?;
            const shape = mlx.getShape(lm_head_s);
            log.info("[lm-head] mxfp8 (lossy): the {d}x{d} bf16 head quantized at load\n", .{ shape[0], shape[1] * 32 });
        } else log.info("[lm-head] mxfp8 declined: the head is {s}\n", .{if (lm_head_s.ctx != null) "already quantized" else "the embedding"});
    }

    const ml = try initMoeLayers(a, config.*, weights, &name_buf, s);
    var owned: std.ArrayList(mlx.mlx_array) = .fromOwnedSlice(ml.owned_bf16);
    errdefer {
        for (owned.items) |arr| _ = mlx.mlx_array_free(arr);
        owned.deinit(a);
    }
    errdefer a.free(ml.moe_layers);
    if (unservedLayout(config, ml.moe_layers)) |what| {
        log.err("[qwen4] this pack carries {s}, which the trunk does not run\n", .{what});
        return error.Qwen4UnservedLayout;
    }
    // The layers' recurrent state lives on each slot; the binder's template entries are not kept.
    for (ml.ssm_entries) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
        ssmFreeQsaState(e);
    }
    a.free(ml.ssm_entries);
    if (ext) |o| for (ml.moe_layers, 0..) |*lw, li| if (lw.mlp == .moe) {
        var bb: [160]u8 = undefined;
        _ = try o.bindBanks(try std.fmt.bufPrint(&bb, "{s}.layers.{d}.mlp.switch_mlp", .{ prefix, li }), &lw.mlp.moe, config.hidden_size, config.moe_intermediate_size);
    };
    var streamed_moes: []?moe_block.Moe.Weights = &.{};
    errdefer if (streamed_moes.len > 0) a.free(streamed_moes);
    var streamed_routed: ?Routed = null;
    if (opts.experts) |ex| {
        streamed_moes = try a.alloc(?moe_block.Moe.Weights, ml.moe_layers.len);
        @memset(streamed_moes, null);
        streamed_routed = ex.routedSource();
        for (ml.moe_layers, 0..) |*lw, li| if (lw.mlp == .moe) {
            if (streamed_moes[li] != null) return error.StreamedLayerDuplicate;
            const mw = &lw.mlp.moe;
            const gate_qp = computeQuantParams(.of(config), mw.switch_gate_w, mw.switch_gate_s, config.hidden_size);
            const up_qp = computeQuantParams(.of(config), mw.switch_up_w, mw.switch_up_s, config.hidden_size);
            const gsh = mlx.getShape(mw.switch_gate_w);
            const inter: ?u32 = if (gsh.len == 3 and gsh[1] > 0) @intCast(gsh[1]) else if (config.moe_intermediate_size > 0) config.moe_intermediate_size else null;
            const down_qp = computeQuantParams(.of(config), mw.switch_down_w, mw.switch_down_s, inter);
            var sm: moe_block.Moe.Weights = .{
                .router = .{},
                .route = .softmax,
                .gate = .{ .w = .{ .ctx = null }, .qp = gate_qp, .expert_scale = mw.gate_expert_scale },
                .up = .{ .w = .{ .ctx = null }, .qp = up_qp, .expert_scale = mw.up_expert_scale },
                .down = .{ .w = .{ .ctx = null }, .qp = down_qp },
                .top_k = @intCast(config.num_experts_per_tok),
                .experts = @intCast(config.num_experts),
            };
            var sb: [160]u8 = undefined;
            const layer_prefix = try std.fmt.bufPrint(&sb, "{s}.layers.{d}.mlp", .{ prefix, li });
            try moe_block.bindStreamed(&sm, ex, layer_prefix);
            streamed_moes[li] = sm;
            mw.streamed_layer = @intCast(li);
            // Detach lazy routed expert arrays so the per-layer eval below never materializes them into RAM.
            inline for (.{ &mw.switch_gate_w, &mw.switch_gate_s, &mw.switch_gate_b, &mw.switch_up_w, &mw.switch_up_s, &mw.switch_up_b, &mw.switch_down_w, &mw.switch_down_s, &mw.switch_down_b }) |p_arr| {
                p_arr.* = .{ .ctx = null };
            }
        };
    }
    if (fused_rows.fused_row_groups > 0) log.info("[load] row-joined projection groups: {d}\n", .{fused_rows.fused_row_groups});
    fused_rows.fused_row_groups = 0;

    const ones_hidden = blk: {
        const one_val = weights_util.bf16Scalar(1.0, s);
        defer _ = mlx.mlx_array_free(one_val);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_full(&o, &[_]c_int{@intCast(config.hidden_size)}, 1, one_val, .bfloat16, s));
        break :blk o;
    };
    errdefer _ = mlx.mlx_array_free(ones_hidden);

    // YaRN: the mlx_fast_rope denominators, the [head_dim] mscale (attention_factor on the rotated dims) and the host
    // inverse frequencies the M-RoPE tables and the QSA pooled-key ladder are filled from.
    var rope_freqs_yarn: ?mlx.mlx_array = null;
    var yarn_mscale: ?mlx.mlx_array = null;
    var yarn_inv_freq: ?[]const f64 = null;
    errdefer if (yarn_inv_freq) |f| a.free(f);
    if (config.rope_yarn) {
        const spec = yarnSpec(config);
        const rotary_dim: u32 = config.yarnRotaryDim();
        const half: usize = rotary_dim / 2;
        const freqs_f64 = try a.alloc(f64, half);
        defer a.free(freqs_f64);
        computeYarnFreqs(freqs_f64, config.head_dim, config.yarnPartial(), config.rope_theta, config.yarn_factor, config.yarn_beta_fast, config.yarn_beta_slow, config.yarn_orig_max_pos, config.yarn_truncate);
        const inv_f64 = try a.alloc(f64, half);
        spec.invFreq(inv_f64);
        yarn_inv_freq = inv_f64;
        const freqs_f32 = try a.alloc(f32, half);
        defer a.free(freqs_f32);
        for (freqs_f64, 0..) |v, i| freqs_f32[i] = @floatCast(v);
        rope_freqs_yarn = mlx.mlx_array_new_data(freqs_f32.ptr, &[_]c_int{@intCast(half)}, 1, .float32);
        const mscale_f32 = try a.alloc(f32, config.head_dim);
        defer a.free(mscale_f32);
        for (mscale_f32, 0..) |*m, i| m.* = if (i < rotary_dim) config.yarn_attention_factor else 1.0;
        yarn_mscale = mlx.mlx_array_new_data(mscale_f32.ptr, &[_]c_int{@intCast(config.head_dim)}, 1, .float32);
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, rope_freqs_yarn.?);
        _ = mlx.mlx_vector_array_append_value(eval_vec, yarn_mscale.?);
        try mlx.check(mlx.mlx_eval(eval_vec));
        const cr = spec.correctionRange();
        log.info("[rope] YaRN: factor {d:.4} (window {d} -> {d}), rotary {d} dims, ramp [{d:.0}, {d:.0}], mscale {d:.6}\n", .{ config.yarn_factor, config.yarn_orig_max_pos, config.contextCap(), rotary_dim, cr.low, cr.high, config.yarn_attention_factor });
    }

    // The final hyper-connection read.
    var mb: [160]u8 = undefined;
    const mixer = try loadHcWeights(weights, std.fmt.bufPrint(&mb, "{s}.hyper_connection_mixer", .{prefix}) catch unreachable, false, config.hc_count, config.hidden_size, &owned, a, s);

    // Every weight the trunk reads, evaluated a layer at a time: one eval of all ~70 GB can outlast Metal's
    // GPU watchdog while macOS makes room for it. None may stay a lazy load: a load runs on the CPU stream, and
    // after a tensor split's in-graph sums MLX waits on that stream before committing the GPU work they wait
    // on, so the first step would hang.
    {
        const eval_start = std.Io.Timestamp.now(io, .awake);
        const head_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(head_vec);
        inline for (.{ emb_w, emb_s, emb_b, lm_head_w, lm_head_s, lm_head_b }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(head_vec, arr);
        }
        weights_util.appendStructArrays(head_vec, &mixer);
        try mlx.check(mlx.mlx_eval(head_vec));
        for (ml.moe_layers) |lw| {
            const layer_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(layer_vec);
            if (lw.hc_attn) |*hw| weights_util.appendStructArrays(layer_vec, hw);
            if (lw.hc_mlp) |*hw| weights_util.appendStructArrays(layer_vec, hw);
            if (lw.ple) |*pw| weights_util.appendStructArrays(layer_vec, pw);
            weights_util.appendHybridMlpWeights(layer_vec, &lw.mlp);
            switch (lw.attn) {
                .full => |fa| weights_util.appendFullAttnWeights(layer_vec, &fa),
                .linear => |la| weights_util.appendLinearAttnWeights(layer_vec, &la),
            }
            try mlx.check(mlx.mlx_eval(layer_vec));
        }
        const eval_ms: i64 = @intCast(@divTrunc(eval_start.untilNow(io, .awake).nanoseconds, std.time.ns_per_ms));
        log.info("Eval all weights, a layer at a time: {d}ms\n", .{eval_ms});
    }

    // The module-owned n-gram hash + mmapped table.
    // The `0` is the PLE's ordinal among the config's injection points, not `ple_layer_idx`.
    try checkQsaCompressRatio(config.indexer_compress_ratio);
    const st = try a.create(qwen4_mod.Qwen4State);
    errdefer a.destroy(st);
    st.* = .{
        .hash = try qwen4_mod.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, config.ngram_eos),
        .table = if (config.ple_layer_idx < 0) null else if (config.embedded_ple_payload_bytes != null)
            try qwen4_mod.NgramTable.openEmbedded(std.fs.path.dirname(config.ngram_table_path orelse return error.MissingNgramTable) orelse return error.MissingNgramTable, try model.qwen4EmbeddedSpec(config))
        else
            try qwen4_mod.NgramTable.open(config.ngram_table_path orelse return error.MissingNgramTable),
    };
    errdefer st.deinit();
    if (st.table) |*table| {
        if (config.embedded_ple_payload_bytes) |bytes| {
            if (table.embeddedPayloadBytes() != bytes) return error.EmbeddedNgramTableChanged;
        }
        if (!st.hash.fitsTableRows(table.rows) or table.dim * st.hash.n_heads != config.ple_embed_dim) {
            log.err("[qwen4] ngram_table.bin geometry {d}x{d} does not match the config ({d} rows, {d} heads x dim)\n", .{ table.rows, table.dim, st.hash.total_rows, st.hash.n_heads });
            return error.NgramTableMismatch;
        }
        if (table.fmt == .trellis) try trellisHeadBias(table, weights, st.hash.n_heads);
        var weights_bytes: usize = 0;
        _ = mlx.mlx_get_active_memory(&weights_bytes);
        // A pipeline rank without the PLE layer never reads the table; every tensor rank runs the whole trunk.
        if (config.pleLocalLayer() != null) {
            st.gpu = ple_gpu.load(table, opts.pleMode(), pleGpuModelBytes(config, weights_bytes, opts.w8a8_extra_bytes), ple_gpu.autoCtxRoom(config, opts.kv_bits));
            if (st.gpu == null) table.calibrateArm();
            // The weights load just evicted the table from page cache; an embedded pack's and the CUDA GPU arm hold their own copy.
            if (st.gpu == null or (table.embedded == null and st.gpu.?.pinned == null)) table.startWarm();
        }
    }
    // A pipeline split's head would read the last layer's stream, which lives on the worker; a tensor worker's
    // recurrent state follows rank 0 only forward, so a rejected draft would leave it past rank 0's.
    var head = if (config.mtp_override == false or config.dist_span != null or config.dist_shard != null) null else try loadQwen4Mtp(a, config.*, weights, &name_buf, s);
    errdefer if (head) |*h| h.deinit(a);
    if (ext) |o| {
        if (head) |*h| if (h.layer.mlp == .moe) {
            var bb: [160]u8 = undefined;
            _ = try o.bindBanks(try std.fmt.bufPrint(&bb, "{s}.layers.0.mlp.switch_mlp", .{headPrefix(weights).?}), &h.layer.mlp.moe, 0, 0);
        };
        try o.load.eval();
    }
    if (st.table) |t| {
        log.info("[qwen4] n-gram table {d} rows x {d} ({d}-bit, mmapped), PLE at layer {d}, QSA budget {d}/{d}\n", .{ t.rows, t.dim, t.bits, config.ple_layer_idx, config.indexer_budget, config.indexer_compress_ratio });
    } else log.info("[qwen4] no n-gram PLE, QSA budget {d}/{d}\n", .{ config.indexer_budget, config.indexer_compress_ratio });

    // Prism's ternary codec writes every affine bias as exactly -scale; only then do the 2-bit kernels serve.
    var ternary_2bit = false;
    if (opts.experts == null and ternaryKernelCandidate(config.hadamard_block, .of(config))) {
        // An embedding that is not also the lm_head is only ever gathered.
        const gather_only = if (lm_head_b.ctx == emb_b.ctx) mlx.mlx_array{ .ctx = null } else emb_b;
        if (try firstNonTernaryBias(weights, gather_only, s)) |key| {
            log.info("[qmv2] 2-bit pack is not ternary ({s}): stock qmm\n", .{key});
        } else {
            ternary_2bit = true;
            log.info("[qmv2] ternary 2-bit pack (bias == -scale): ternary kernels armed\n", .{});
        }
    }

    const head_n: c_int = blk: {
        const sh = mlx.getShape(lm_head_w);
        break :blk if (sh.len == 2) sh[0] else 0;
    };
    // An outside plugin's pack keeps only a nominal affine block: no affine cost profile is its.
    const calibrated = ext == null and opts.experts == null and mtp_nax_profile.mtpNaxCalibratedModelFrom(config, head_n) and config.quant_group_size == 64 and config.quant_mode == .affine;
    const uniform_bits = config.quant_bits == 4 or config.quant_bits == 6 or config.quant_bits == 8;
    return .{
        .config = config.*,
        .s = s,
        .allocator = a,
        .emb_w = emb_w,
        .emb_s = emb_s,
        .emb_b = emb_b,
        .lm_head_w = lm_head_w,
        .lm_head_s = lm_head_s,
        .lm_head_b = lm_head_b,
        .moe_layers = ml.moe_layers,
        .ternary_2bit = ternary_2bit,
        .moe_owned_bf16 = try owned.toOwnedSlice(a),
        .qwen4_mixer = mixer,
        .qwen4 = st,
        .qwen4_mtp = head,
        .ones_hidden = ones_hidden,
        .one = weights_util.bf16Scalar(1.0, s),
        .rms_eps_arr = mlx.mlx_array_new_float(config.rms_norm_eps),
        .rope_freqs_yarn = rope_freqs_yarn,
        .yarn_mscale = yarn_mscale,
        .yarn_inv_freq = yarn_inv_freq,
        .dist_peer = if (config.dist_span) |sp| if (sp.first()) distributed_mod.peer() else null else null,
        .tp = if (opts.ctx) |c| if (c.distOps()) |o| o.* else null else null,
        .mtp_uniform_affine_trunk = calibrated and uniform_bits and mtp_nax_profile.mtpNaxUniformAffineTrunkFrom(config, ml.moe_layers),
        .mtp_oqe_affine_trunk = calibrated and config.quant_bits == 4 and mtp_nax_profile.mtpNaxOqeAffineTrunkFrom(config, ml.moe_layers),
        .outside = ext,
        .streamed_moes = streamed_moes,
        .streamed_routed = streamed_routed,
    };
}

/// A pack only an outside quant plugin reads, refused by name when none claims it (its EXL3 weights would bind as
/// affine); a claimed pack's f16 tables narrowed and its linears loaded on the table.
fn bindOutside(ext: ?*outside_mod.Outside, config: *const model.ModelConfig, weights: *model.Weights, opts: Options, s: mlx.mlx_stream) !void {
    const o = ext orelse {
        if (opts.trunk_quant) {
            log.err("[qwen4] the pack's trunk_quant linears need the outside quant plugin that claims it, and none is loaded\n", .{});
            return error.Qwen4TrunkQuantUnclaimed;
        }
        if (opts.expert_quant) {
            log.err("[qwen4] the pack's expert_quant experts need the outside quant plugin that claims it, and none is loaded\n", .{});
            return error.Qwen4ExpertQuantUnclaimed;
        }
        if (outside_mod.firstUnencoded(weights)) |name| {
            log.err("[qwen4] {s} is in no MLX encoding, and no loaded quant plugin claims the pack\n", .{name});
            return error.Qwen4OutsideFormatUnclaimed;
        }
        return;
    };
    // The banks and the n-gram rows are read per slot of the whole model.
    if (config.dist_span != null or config.dist_shard != null) {
        log.err("[qwen4] a pack an outside quant plugin claims is not split across Macs\n", .{});
        return error.Qwen4OutsideDistributed;
    }
    try outside_mod.narrowTables(weights, s);
    const n = try o.bindLinears(weights);
    log.info("[qwen4] {s}: {d} trunk linears on the quant plugin\n", .{ o.load.format.?.name(), n });
}

/// A trellis n-gram table's per-head bias (`*.ple.ple_embedding.head_bias`, `[n_heads, dim]`), which the pack's shards
/// hold and every gathered row adds.
fn trellisHeadBias(table: *qwen4_mod.NgramTable, weights: *const model.Weights, n_heads: u32) !void {
    var it = weights.map.iterator();
    const hb = while (it.next()) |e| {
        if (std.mem.endsWith(u8, e.key_ptr.*, ".ple.ple_embedding.head_bias")) break e.value_ptr.*;
    } else {
        log.err("[qwen4] the trellis n-gram table needs its per-head bias (ple.ple_embedding.head_bias), which the pack does not hold\n", .{});
        return error.MissingWeight;
    };
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, hb, .float32, cpu));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n = mlx.mlx_array_size(wide);
    const data = (mlx.mlx_array_data_float32(wide) orelse return error.NgramTableMismatch)[0..n];
    try table.setHeadBias(data, n_heads);
}

/// A raw ggml table (its scales the GGUF type sentinel) carries no biases whatever the config's mode says.
fn biasesRequired(mandatory: bool, w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    return mandatory and gguf_kernels.infoOf(w, sc) == null;
}

test "qwen4_exp trunk: a layout the trunk does not run is refused by name, the plugin's own config is not" {
    const testing = std.testing;
    const toModelConfig = @import("model_config.zig").toModelConfig;
    const config = @import("config.zig");
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{} };
    const pd = mem.packDir();
    var p: @import("../../abi/plugin.zig").Parsed = .{};
    try testing.expect(config.parse(&pd, .of(config.tiny_text), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    var c = try toModelConfig(testing.allocator, config.of(&p), null);
    defer c.deinit(testing.allocator);
    try testing.expect(unservedLayout(&c, &.{}) == null);
    inline for (.{ .{ "hadamard_block", 512 }, .{ "norm_groups", 4 }, .{ "moe_sigmoid_router", true }, .{ "kda_vector_gate", true }, .{ "kda_sigmoid_out_gate", false }, .{ "swiglu_limit", 7.0 }, .{ "scale_embeddings", true } }) |m| {
        var bad = c;
        @field(bad, m[0]) = m[1];
        try testing.expect(unservedLayout(&bad, &.{}) != null);
    }
}

test "qwen4_exp trunk: a raw ggml table needs no biases, an affine one under an affine config does" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 8, 110 }, 2, .uint8, s));
    var sentinel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sentinel);
    try mlx.check(mlx.mlx_zeros(&sentinel, &[_]c_int{12}, 1, .bool_, s)); // Q3_K + 1
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_zeros(&sc, &[_]c_int{ 8, 4 }, 2, .bfloat16, s));
    try std.testing.expect(!biasesRequired(true, w, sentinel));
    try std.testing.expect(biasesRequired(true, w, sc));
    try std.testing.expect(!biasesRequired(false, w, sc));
}

test "qwen4_exp trunk: a pack in an outside plugin's format that no loaded plugin claims is refused by name" {
    const testing = std.testing;
    var w = model.Weights.init(testing.allocator);
    defer w.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const c: model.ModelConfig = .{};
    var plain = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&plain, &[_]c_int{ 4, 4 }, 2, .bfloat16, s));
    try w.put("m.layers.0.self_attn.q_proj.weight", plain);
    try bindOutside(null, &c, &w, .{}, s);
    try testing.expectError(error.Qwen4TrunkQuantUnclaimed, bindOutside(null, &c, &w, .{ .trunk_quant = true }, s));
    try testing.expectError(error.Qwen4ExpertQuantUnclaimed, bindOutside(null, &c, &w, .{ .expert_quant = true }, s));
    var trellis = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&trellis, &[_]c_int{ 4, 4, 32 }, 3, .uint16, s));
    try w.put("m.layers.0.self_attn.k_proj.weight", trellis);
    try testing.expectError(error.Qwen4OutsideFormatUnclaimed, bindOutside(null, &c, &w, .{}, s));
}

test "qwen4_exp trunk: an expert_quant pack binds its experts' trellis leaves, where the outside plugin keys its banks" {
    const testing = std.testing;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (try @import("fixture.zig").files(aa, 3, .bf16)) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    var c = try model.parseConfigLegacy(io, testing.allocator, path);
    defer c.deinit(testing.allocator);
    var w = try model.loadModelWeights(io, testing.allocator, path, &c, false);
    defer w.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // The pack stores its routed experts as EXL3 leaves: uint16 trellis codes and the f16 sign vectors.
    var experts: std.ArrayList([]const u8) = .empty;
    var it = w.map.keyIterator();
    while (it.next()) |k| if (std.mem.indexOf(u8, k.*, ".mlp.switch_mlp.") != null and std.mem.endsWith(u8, k.*, "_proj.weight"))
        try experts.append(aa, try aa.dupe(u8, k.*));
    try testing.expect(experts.items.len > 0);
    for (experts.items) |k| {
        const sh = mlx.getShape(w.get(k).?); // [experts, out, in]
        const base = k[0 .. k.len - "weight".len];
        var codes = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&codes, sh.ptr, sh.len, .uint16, s));
        var suh = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&suh, &[_]c_int{ sh[0], sh[2] }, 2, .float16, s));
        var svh = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&svh, &[_]c_int{ sh[0], sh[1] }, 2, .float16, s));
        w.remove(k);
        try w.put(try std.mem.concat(aa, u8, &.{ base, "trellis" }), codes);
        try w.put(try std.mem.concat(aa, u8, &.{ base, "suh" }), suh);
        try w.put(try std.mem.concat(aa, u8, &.{ base, "svh" }), svh);
    }
    var name_buf: [256]u8 = undefined;
    c.expert_quant = true;
    const ml = try initMoeLayers(testing.allocator, c, &w, &name_buf, s);
    defer {
        for (ml.owned_bf16) |arr| _ = mlx.mlx_array_free(arr);
        testing.allocator.free(ml.owned_bf16);
        for (ml.ssm_entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(ml.ssm_entries);
        testing.allocator.free(ml.moe_layers);
    }
    var bound: usize = 0;
    for (ml.moe_layers, 0..) |*lw, li| if (lw.mlp == .moe) {
        const key = try std.fmt.allocPrint(aa, "language_model.model.layers.{d}.mlp.switch_mlp.gate_proj.trellis", .{li});
        try testing.expectEqual(w.get(key).?.ctx, lw.mlp.moe.switch_gate_w.ctx);
        bound += 1;
    };
    try testing.expect(bound > 0);
}

test "qwen4_exp trunk: pleGpuModelBytes bills w8a8 bank on single Mac and zeroes it on distributed ranks" {
    const testing = std.testing;
    const w8 = @import("w8a8.zig");
    const gib: u64 = 1 << 30;
    const base_weights: usize = 20 * gib;
    const table_len: usize = 21 * gib;
    const base_cfg: model.ModelConfig = .{};

    const budget_linears: ple_gpu.Budget = .{
        .page = 16384,
        .max_buffer = 64 * gib,
        .working_set = 86 * gib,
        .model_bytes = pleGpuModelBytes(&base_cfg, base_weights, w8.resident(.linears)),
        .ram_total = 128 * gib,
        .ctx_room = 3 * gib,
    };
    try testing.expectEqual(ple_gpu.Arm.gpu, ple_gpu.chooseArm(.auto, 8, 16384, table_len, budget_linears));

    var budget_experts = budget_linears;
    budget_experts.model_bytes = pleGpuModelBytes(&base_cfg, base_weights, w8.resident(.experts));
    try testing.expectEqual(ple_gpu.Arm.low_memory, ple_gpu.chooseArm(.auto, 8, 16384, table_len, budget_experts));

    var span_cfg = base_cfg;
    span_cfg.dist_span = .{ .start = 0, .end = 20, .total = 40 };
    try testing.expectEqual(@as(u64, base_weights), pleGpuModelBytes(&span_cfg, base_weights, w8.resident(.experts)));

    var shard_cfg = base_cfg;
    shard_cfg.dist_shard = .{ .rank = 0, .size = 2 };
    try testing.expectEqual(@as(u64, base_weights), pleGpuModelBytes(&shard_cfg, base_weights, w8.resident(.experts)));
}

test "qwen4_exp outside trunk: host gather is local to the load even when the launch forces GPU gather" {
    const saved = ple_gpu.pleGpu().mode;
    defer ple_gpu.pleGpu().mode = saved;
    const parsed: plugin_abi.Parsed = .{};
    var ctx: plugin_abi.LoadCtx = .{ .dir = undefined, .model_dir = .{}, .parsed = &parsed };
    for ([_]ple_gpu.Mode{ .auto, .on, .off }) |mode| {
        ple_gpu.pleGpu().mode = mode;
        ctx.settings_json = .of("{\"host_ple\":true,\"int8_prefill\":false}");
        try std.testing.expectEqual(ple_gpu.Mode.off, (Options{ .ctx = &ctx }).pleMode());
        ctx.settings_json = .of("{}");
        try std.testing.expectEqual(mode, (Options{ .ctx = &ctx }).pleMode());
        try std.testing.expectEqual(mode, (Options{}).pleMode());
    }
}
