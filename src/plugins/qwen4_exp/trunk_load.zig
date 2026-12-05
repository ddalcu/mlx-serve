//! Builds the trunk from a pack's loaded map: the embedding and head, the layers (the engine's MoE layer binder),
//! the final mixer, the n-gram state and table, the MTP head, the YaRN tables, then an eval of every weight, a
//! layer at a time. The map stays the caller's (the trunk borrows its arrays).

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
const loop = @import("loop.zig");
const loop_ops = @import("loop_ops.zig");
const loop_launch = @import("../../sdk/weights/loop_launch.zig");
const loop_spec = @import("../../sdk/weights/loop_spec.zig");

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
};

/// `config` is borrowed for the trunk's life; `weights` must outlive it.
pub fn load(io: std.Io, a: std.mem.Allocator, config: *const model.ModelConfig, weights: *model.Weights, opts: Options) !Trunk {
    const s = mlx.gpuStream();
    if (config.indexer_budget != 0) {
        qsaScoreFusedArm();
        qsaNaxArm();
    }
    if (config.hc_count != 0) try splitMergedInject(weights, config.hc_lowrank, config.hc_count, s);
    try splitPackedExperts(weights, s);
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

    // Every weight the trunk reads, evaluated a layer at a time: one eval of all ~70 GB can outlast Metal's
    // GPU watchdog while macOS makes room for it.
    {
        const eval_start = std.Io.Timestamp.now(io, .awake);
        const head_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(head_vec);
        inline for (.{ emb_w, emb_s, emb_b, lm_head_w, lm_head_s, lm_head_b }) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_vector_array_append_value(head_vec, arr);
        }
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

    // The final hyper-connection read and the module-owned n-gram hash + mmapped table.
    var mb: [160]u8 = undefined;
    const mixer = try loadHcWeights(weights, std.fmt.bufPrint(&mb, "{s}.hyper_connection_mixer", .{prefix}) catch unreachable, false, config.hc_count, config.hidden_size, &owned, a, s);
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
        // A pipeline rank without the PLE layer, or a tensor worker, never reads the table.
        if (config.pleLocalLayer() != null and !(if (config.dist_shard) |sh| sh.rank != 0 else false)) {
            st.gpu = ple_gpu.load(table, ple_gpu.pleGpu().enabled, weights_bytes);
            if (st.gpu == null) table.calibrateArm();
            // The weights load just evicted the table from page cache; an embedded pack's GPU arm holds its own copy.
            if (st.gpu == null or table.embedded == null) table.startWarm();
        }
    }
    var loop_rt = try loadLoopRuntime(io, a, config, opts.ctx, s);
    errdefer if (loop_rt) |*lp| lp.deinit();
    const loop_active = if (loop_rt) |*lp| lp.isActive() else false;
    // A pipeline split's or active loop's head stays unloaded (MTP is disabled under depth looping).
    var head = if (config.dist_span != null or loop_active) null else try loadQwen4Mtp(a, config.*, weights, &name_buf, s);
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
    if (ternaryKernelCandidate(config.hadamard_block, .of(config))) {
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
    const calibrated = ext == null and mtp_nax_profile.mtpNaxCalibratedModelFrom(config, head_n) and config.quant_group_size == 64 and config.quant_mode == .affine;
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
        .dist_tp = if (config.dist_shard) |sh| if (sh.rank == 0) distributed_mod.peer() else null else null,
        .mtp_uniform_affine_trunk = calibrated and uniform_bits and mtp_nax_profile.mtpNaxUniformAffineTrunkFrom(config, ml.moe_layers),
        .mtp_oqe_affine_trunk = calibrated and config.quant_bits == 4 and mtp_nax_profile.mtpNaxOqeAffineTrunkFrom(config, ml.moe_layers),
        .outside = ext,
        .loop = loop_rt,
    };
}

fn loopSettingsJson(aa: std.mem.Allocator, config: *const model.ModelConfig, ctx: ?*const plugin_abi.LoadCtx) ![]const u8 {
    if (ctx) |c| {
        const s = c.settings_json.slice();
        if (s.len > 0) return s;
    }
    if (config.loop_override == null and config.loop_depth_override == null and config.loopcd_override == null) return "";
    const loopcd_val: ?std.json.Value = if (config.loopcd_override) |raw|
        std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch std.json.Value{ .string = raw }
    else
        null;
    const S = struct {
        loop: ?[]const u8 = null,
        loop_depth: ?u32 = null,
        loopcd: ?std.json.Value = null,
    };
    return try std.json.Stringify.valueAlloc(aa, S{
        .loop = config.loop_override,
        .loop_depth = config.loop_depth_override,
        .loopcd = loopcd_val,
    }, .{ .emit_null_optional_fields = false });
}

fn loadLoopRuntime(
    io: std.Io,
    a: std.mem.Allocator,
    config: *const model.ModelConfig,
    ctx: ?*const plugin_abi.LoadCtx,
    s: mlx.mlx_stream,
) !?loop_ops.LoopRuntime {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const settings_json = try loopSettingsJson(aa, config, ctx);
    const fwd = try loop_spec.parseForwarded(aa, settings_json);
    const model_dir = if (ctx) |c| (if (c.model_dir.len > 0) c.model_dir.slice() else fwd.model_dir) else (config.pack_dir orelse fwd.model_dir);

    var loop_buf: [4096]u8 = undefined;
    const cli = fwd.cli orelse if (model_dir.len > 0) loop_launch.launchFor(&loop_buf, model_dir) else null;
    const ov = try loop_spec.parseSettingsAndCli(aa, cli, settings_json);
    if (ov.off) return null;

    var maybe_spec = try loop_launch.resolveLoopSpec(a, cli, settings_json, model_dir);
    defer if (maybe_spec) |*sp| sp.deinit(a);

    const geom: loop.Geometry = .{ .layers = config.num_hidden_layers, .hc_count = config.hc_count, .hidden_size = config.hidden_size };
    var host: loop.LoadedHost = undefined;
    if (maybe_spec) |sp| {
        host = try loop.loadSidecarHost(io, a, sp.path, geom);
    } else if (cli == null or cli.?.path.len == 0) {
        const pdir = if (ctx) |c| c.dir else null;
        if (ov.settings_path == null and pdir != null and pdir.?.has("loop/" ++ loop.manifest_filename)) {
            host = try loop.loadSidecarFromPackDir(a, pdir.?, geom);
        } else {
            if (ov.depth != null or ov.cd_omega != null or ov.cd_ref != null) return error.LoopManifestInvalid;
            return null;
        }
    } else {
        if (ov.depth != null or ov.cd_omega != null or ov.cd_ref != null) return error.LoopManifestInvalid;
        return null;
    }
    defer host.deinit();

    const eff_depth = ov.depth orelse host.meta.num_passes;
    _ = try loop.totalVisits(host.meta, config.num_hidden_layers, eff_depth);
    const eff_omega = ov.cd_omega orelse host.meta.loop_cd_omega;
    if (!std.math.isFinite(eff_omega) or eff_omega < 0.0) return error.InvalidLoopCd;
    const eff_ref = ov.cd_ref orelse host.meta.loop_cd_ref;

    if (eff_depth <= 1) return null;
    if (config.dist_span != null or config.dist_shard != null) return error.LoopDistributedUnsupported;

    var rt = try loop_ops.LoopRuntime.loadFromHost(s, &host, eff_depth, eff_omega, eff_ref);
    errdefer rt.deinit();
    const sha_prefix = std.fmt.bytesToHex(host.meta.sha256[0..4], .lower);
    log.info(
        "[qwen4_exp] loop active: T={d} core={d}..{d} delta_rms_match={s} cd_omega={d:.3} sha256={s}\n",
        .{ eff_depth, host.meta.core_start, host.meta.core_end, if (host.meta.delta_rms_match) "true" else "false", eff_omega, sha_prefix },
    );
    return rt;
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

fn writeTestLoopSidecar(
    io: std.Io,
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_dir: []const u8,
    corrupt_sha: bool,
) !void {
    const hc: usize = 4;
    const dim: usize = 64;
    const rank: usize = 2;
    const hc_d = hc * dim;
    const f32_len = hc_d * 4;
    const a_len = 2 * hc_d * rank * 2;
    const b_len = rank * hc_d * 2;
    const payload_len = (2 + 2 * 3) * f32_len + a_len + b_len;
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    inline for (.{ "workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight" }) |name| {
        if (off > 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ name, hc, dim, off, off + f32_len });
        off += f32_len;
    }
    try hdr.print(a, ",\"workspace_entry.entry_a_t\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ 2 * hc_d, rank, off, off + a_len });
    off += a_len;
    try hdr.print(a, ",\"workspace_entry.entry_b_t\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ rank, hc_d, off, off + b_len });
    off += b_len;
    for ([_]u32{ 1, 2 }) |p| {
        inline for (.{ "gs_tanh", "gm", "gm_tanh" }) |sfx| {
            try hdr.print(a, ",\"pass.{d}.workspace_entry.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ p, sfx, hc, dim, off, off + f32_len });
            off += f32_len;
        }
    }
    try hdr.append(a, '}');
    const st = try a.alloc(u8, 8 + hdr.items.len + payload_len);
    defer a.free(st);
    @memset(st, 0);
    std.mem.writeInt(u64, st[0..8], @intCast(hdr.items.len), .little);
    @memcpy(st[8 .. 8 + hdr.items.len], hdr.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    if (corrupt_sha) sha[0] ^= 0xff;
    const sha_hex = std.fmt.bytesToHex(sha, .lower);
    const json = try std.fmt.allocPrint(a,
        \\{{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"{s}","num_passes":3,"core_start":1,"core_end":3,"hc_count":4,"hidden_size":64,"mixer_layers":[],"mixer_source":"core_exit","s_hat_mode":"rms_match","delta_rms_match":true,"coda_lora_layers":0,"loop_cd_omega":0.15,"loop_cd_ref":"first","loop_cd_rms_mode":"per_stream","dtype":"bfloat16","tensor_count":10}}
    , .{sha_hex});
    defer a.free(json);
    try dir.createDirPath(io, sub_dir);
    const jpath = try std.fs.path.join(a, &.{ sub_dir, loop.manifest_filename });
    defer a.free(jpath);
    const spath = try std.fs.path.join(a, &.{ sub_dir, loop.weights_filename });
    defer a.free(spath);
    try dir.writeFile(io, .{ .sub_path = jpath, .data = json });
    try dir.writeFile(io, .{ .sub_path = spath, .data = st });
}

test "qwen4_exp trunk_load: active loop uploads runtime and skips MTP; T=1 validates sidecar and keeps MTP" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const fixture_mod = @import("fixture.zig");
    const qconfig = @import("config.zig");
    const toModelConfig = @import("model_config.zig").toModelConfig;
    const FsPackDir = @import("../../host/registry/pack_dir.zig").FsPackDir;

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const pack_files = try fixture_mod.files(arena.allocator(), 7, .bf16);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (pack_files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    try writeTestLoopSidecar(io, a, tmp.dir, "loop", false);

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var fs = try FsPackDir.open(io, dir);
    defer fs.close();
    const pd = fs.packDir();

    // 1. Active T=3 loop: loop runtime uploaded, loopResidentBytes() > 0, MTP head skipped.
    const s_auto = try std.fmt.allocPrint(a, "{{\"model_dir\":\"{s}\"}}", .{dir});
    defer a.free(s_auto);
    var p_active: plugin_abi.Parsed = .{};
    try testing.expect(qconfig.parse(&pd, .of(pack_files[0].bytes), .of(s_auto), null, false, &p_active).isOk());
    defer qconfig.freeParsed(&p_active);
    var cfg_active = try toModelConfig(a, qconfig.of(&p_active), dir);
    defer cfg_active.deinit(a);
    var w_active = try model.loadModelWeights(io, a, dir, &cfg_active, false);
    defer w_active.deinit();
    model.resolveWeightPrefix(&cfg_active, &w_active);
    const ctx_active: plugin_abi.LoadCtx = .{
        .model_dir = .of(dir),
        .dir = &pd,
        .parsed = &p_active,
        .settings_json = .of("{}"),
    };
    var tr_active = try load(io, a, &cfg_active, &w_active, .{ .ctx = &ctx_active });
    defer tr_active.deinit();
    try testing.expect(tr_active.loop != null and tr_active.loop.?.isActive());
    try testing.expectEqual(@as(u32, 3), tr_active.loop.?.effective_depth);
    try testing.expect(tr_active.loopResidentBytes() > 0);
    try testing.expectEqual(qconfig.of(&p_active).loop_resident_bytes, tr_active.loopResidentBytes());
    try testing.expect(tr_active.qwen4_mtp == null);

    // 2. T=1 with valid sidecar: validates cleanly, leaves loop = null (loopResidentBytes == 0), keeps MTP head loaded.
    var cfg_t1 = try toModelConfig(a, qconfig.of(&p_active), dir);
    defer cfg_t1.deinit(a);
    var w_t1 = try model.loadModelWeights(io, a, dir, &cfg_t1, false);
    defer w_t1.deinit();
    model.resolveWeightPrefix(&cfg_t1, &w_t1);
    const ctx_t1: plugin_abi.LoadCtx = .{
        .model_dir = .of(dir),
        .dir = &pd,
        .parsed = &p_active,
        .settings_json = .of("{\"loop_depth\":1}"),
    };
    var tr_t1 = try load(io, a, &cfg_t1, &w_t1, .{ .ctx = &ctx_t1 });
    defer tr_t1.deinit();
    try testing.expect(tr_t1.loop == null);
    try testing.expectEqual(@as(u64, 0), tr_t1.loopResidentBytes());
    try testing.expect(tr_t1.qwen4_mtp != null);

    // 3. T=1 still rejects a corrupt sidecar.
    try writeTestLoopSidecar(io, a, tmp.dir, "loop", true);
    try testing.expectError(error.LoopSha256Mismatch, load(io, a, &cfg_t1, &w_t1, .{ .ctx = &ctx_t1 }));

    // 4. Explicit loop override without any sidecar fails with LoopManifestInvalid.
    var bare_tmp = testing.tmpDir(.{});
    defer bare_tmp.cleanup();
    for (pack_files) |f| try bare_tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var bare_buf: [std.fs.max_path_bytes]u8 = undefined;
    const bare_dir = bare_buf[0..try bare_tmp.dir.realPath(io, &bare_buf)];
    var bare_fs = try FsPackDir.open(io, bare_dir);
    defer bare_fs.close();
    const bare_pd = bare_fs.packDir();
    var p_bare: plugin_abi.Parsed = .{};
    try testing.expect(qconfig.parse(&bare_pd, .of(pack_files[0].bytes), .of("{}"), null, false, &p_bare).isOk());
    defer qconfig.freeParsed(&p_bare);
    var cfg_bare = try toModelConfig(a, qconfig.of(&p_bare), bare_dir);
    defer cfg_bare.deinit(a);
    var w_bare = try model.loadModelWeights(io, a, bare_dir, &cfg_bare, false);
    defer w_bare.deinit();
    model.resolveWeightPrefix(&cfg_bare, &w_bare);
    const ctx_bare: plugin_abi.LoadCtx = .{
        .model_dir = .of(bare_dir),
        .dir = &bare_pd,
        .parsed = &p_bare,
        .settings_json = .of("{\"loop_depth\":3}"),
    };
    try testing.expectError(error.LoopManifestInvalid, load(io, a, &cfg_bare, &w_bare, .{ .ctx = &ctx_bare }));
}
