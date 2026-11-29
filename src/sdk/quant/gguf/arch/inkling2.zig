//! Inkling 2 Mini (GGUF arch "inkling2_loop", llama.cpp's conversion/inkling2.py): mapped onto mlx-lm's layout
//! (`model.language_model.*`), which plugins/inkling2 reads. The converter flipped and transposed a global layer's
//! static conv taps, transposed the relative-bias table, and laid each expert's gate rows before its up rows; the
//! transforms below undo each. Every expert bank carries a per-expert multiplier on its output (`<bank>.scale`).
const std = @import("std");
const gguf = @import("../gguf.zig");
const arch = @import("../arch.zig");

pub const arch_name = "inkling2_loop";
const MAX_LAYERS = 64;
const prefix = "model.language_model.";
/// Each core layer's four cross-pass message queries (q, k, v, mlp), stacked over the core after the load.
pub const msg_query = "message_input.query";

pub const Hparams = struct {
    n_layers: u32,
    hidden: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    swa_heads: u32,
    swa_kv_heads: u32,
    swa_head_dim: u32,
    sliding: [MAX_LAYERS]bool,
    sliding_window: u32,
    n_experts: u32,
    n_experts_used: u32,
    expert_ffn: u32,
    rms_eps: f64,
    ctx_len: u32,
    vocab: u32,
    vocab_unpadded: u32,
    eos: u32,
    sconv_k: u32,
    route_scale: f64,
    gate_softcap: f64,
    up_softcap: f64,
    attn_res_block: u32,
    softcap: f64,
    d_rel: u32,
    rel_extent: u32,
    qk_clip: f64,
    rel_clip: f64,
    log_floor: u32,
    log_alpha: f64,
    core_start: u32,
    core_end: u32,
    passes: u32,
    gate_rank: u32,
    varying: bool,

    pub fn read(f: *const gguf.File) !Hparams {
        const n_layers = try arch.u32Key(f, "inkling2_loop.block_count");
        const pattern = f.getArray("inkling2_loop.attention.sliding_window_pattern") orelse return error.MissingMetadata;
        if (n_layers == 0 or n_layers > MAX_LAYERS or pattern.len != n_layers) return error.BadMetadata;
        var sliding: [MAX_LAYERS]bool = @splat(false);
        for (0..n_layers) |i| sliding[i] = pattern.boolean(i);
        const swa = std.mem.indexOfScalar(bool, sliding[0..n_layers], true) orelse return error.BadMetadata;
        const full = std.mem.indexOfScalar(bool, sliding[0..n_layers], false) orelse return error.BadMetadata;
        return .{
            .n_layers = n_layers,
            .hidden = try arch.u32Key(f, "inkling2_loop.embedding_length"),
            .n_heads = try perLayer(f, "inkling2_loop.attention.head_count", full),
            .n_kv_heads = try perLayer(f, "inkling2_loop.attention.head_count_kv", full),
            .head_dim = try arch.u32Key(f, "inkling2_loop.attention.key_length"),
            .swa_heads = try perLayer(f, "inkling2_loop.attention.head_count", swa),
            .swa_kv_heads = try perLayer(f, "inkling2_loop.attention.head_count_kv", swa),
            .swa_head_dim = try arch.u32Key(f, "inkling2_loop.attention.key_length_swa"),
            .sliding = sliding,
            .sliding_window = try arch.u32Key(f, "inkling2_loop.attention.sliding_window"),
            .n_experts = try arch.u32Key(f, "inkling2_loop.expert_count"),
            .n_experts_used = try arch.u32Key(f, "inkling2_loop.expert_used_count"),
            .expert_ffn = try arch.u32Key(f, "inkling2_loop.expert_feed_forward_length"),
            .rms_eps = try float(f, "inkling2_loop.attention.layer_norm_rms_epsilon"),
            .ctx_len = try arch.u32Key(f, "inkling2_loop.context_length"),
            .vocab = try arch.u32Key(f, "inkling2_loop.vocab_size"),
            .vocab_unpadded = try arch.u32Key(f, "inkling2_loop.vocab_size_unpadded"),
            .eos = try arch.u32Key(f, "tokenizer.ggml.eos_token_id"),
            .sconv_k = try arch.u32Key(f, "inkling2_loop.shortconv.l_cache"),
            .route_scale = try float(f, "inkling2_loop.expert_weights_scale"),
            .gate_softcap = try float(f, "inkling2_loop.activation.situ_beta"),
            .up_softcap = try float(f, "inkling2_loop.activation.situ_linear_beta"),
            .attn_res_block = try arch.u32Key(f, "inkling2_loop.attn_res.block_size"),
            .softcap = try float(f, "inkling2_loop.final_logit_softcapping"),
            .d_rel = try arch.u32Key(f, "inkling2_loop.attention.relative_length"),
            .rel_extent = try arch.u32Key(f, "inkling2_loop.attention.relative_extent"),
            .qk_clip = try float(f, "inkling2_loop.attention.qk_clip"),
            .rel_clip = try float(f, "inkling2_loop.attention.relative_clip"),
            .log_floor = try arch.u32Key(f, "inkling2_loop.attention.log_scale_floor"),
            .log_alpha = try float(f, "inkling2_loop.attention.log_scale_alpha"),
            .core_start = try arch.u32Key(f, "inkling2_loop.loop.start"),
            .core_end = try arch.u32Key(f, "inkling2_loop.loop.end"),
            .passes = try arch.u32Key(f, "inkling2_loop.loop.count"),
            .gate_rank = try arch.u32Key(f, "inkling2_loop.loop.gate_rank"),
            .varying = f.getBool("inkling2_loop.loop.varying") orelse false,
        };
    }

    fn float(f: *const gguf.File, key: []const u8) !f64 {
        return f.getFloat(key) orelse error.MissingMetadata;
    }

    /// A key that is one number for every layer or an array with one per layer.
    fn perLayer(f: *const gguf.File, key: []const u8, layer: usize) !u32 {
        if (f.getInt(key) != null) return arch.u32Key(f, key);
        const a = f.getArray(key) orelse return error.MissingMetadata;
        if (layer >= a.len) return error.BadMetadata;
        return std.math.cast(u32, a.int(layer)) orelse error.BadMetadata;
    }
};

/// The text_config mlx-lm's `Inkling-2-Mini` packs carry (no vision, no draft head: the GGUF holds neither).
pub fn configJson(allocator: std.mem.Allocator, hp: Hparams) ![]u8 {
    var local: std.ArrayList(u8) = .empty;
    defer local.deinit(allocator);
    for (hp.sliding[0..hp.n_layers], 0..) |swa, i| if (swa) {
        if (local.items.len > 0) try local.append(allocator, ',');
        try local.print(allocator, "{d}", .{i});
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":{[eos]d},
        \\"text_config":{{"model_max_length":{[ctx]d},"hidden_size":{[hidden]d},"num_hidden_layers":{[layers]d},
        \\"vocab_size":{[vocab]d},"num_attention_heads":{[heads]d},"num_key_value_heads":{[kv]d},"head_dim":{[hd]d},
        \\"d_rel":{[d_rel]d},"rel_extent":{[rel_extent]d},"q_bias":false,"o_bias":false,"log_scaling_n_floor":{[floor]d},
        \\"log_scaling_alpha":{[alpha]d},"rms_norm_eps":{[eps]e},"use_value_norm_no_gamma":true,
        \\"qk_l2_clip_threshold":{[qk_clip]d},"rel_l2_clip_threshold":{[rel_clip]d},"local_layer_ids":[{[local]s}],
        \\"sconv_kernel_size":{[sconv]d},"unpadded_vocab_size":{[unpadded]d},"final_logit_softcapping":{[softcap]d},
    , .{
        .eos = hp.eos,
        .ctx = hp.ctx_len,
        .hidden = hp.hidden,
        .layers = hp.n_layers,
        .vocab = hp.vocab,
        .heads = hp.n_heads,
        .kv = hp.n_kv_heads,
        .hd = hp.head_dim,
        .d_rel = hp.d_rel,
        .rel_extent = hp.rel_extent,
        .floor = hp.log_floor,
        .alpha = hp.log_alpha,
        .eps = hp.rms_eps,
        .qk_clip = hp.qk_clip,
        .rel_clip = hp.rel_clip,
        .local = local.items,
        .sconv = hp.sconv_k,
        .unpadded = hp.vocab_unpadded,
        .softcap = hp.softcap,
    });
    try out.print(allocator,
        \\"swa_head_dim":{[swa_hd]d},"swa_num_attention_heads":{[swa_heads]d},"swa_num_key_value_heads":{[swa_kv]d},
        \\"sliding_window_size":{[window]d},"n_layers_per_attn_res_block":{[block]d},"attn_res_normalize_values":true,
        \\"n_routed_experts":{[experts]d},"num_experts_per_tok":{[used]d},"n_shared_experts":0,"intermediate_size":{[ffn]d},
        \\"mlp_gate_softcap":{[gate_cap]d},"mlp_up_softcap":{[up_cap]d},"route_scale":{[route]d},"use_gate_bias":true,
        \\"loop_config":{{"core_start":{[core_start]d},"core_end":{[core_end]d},"num_passes":{[passes]d},
        \\"gate_rank":{[rank]d},"is_varloop":{[varying]}}}}},
        \\"quantization":{{"group_size":32,"bits":4,"mode":"gguf"}}}}
    , .{
        .swa_hd = hp.swa_head_dim,
        .swa_heads = hp.swa_heads,
        .swa_kv = hp.swa_kv_heads,
        .window = hp.sliding_window,
        .block = hp.attn_res_block,
        .experts = hp.n_experts,
        .used = hp.n_experts_used,
        .ffn = hp.expert_ffn,
        .gate_cap = hp.gate_softcap,
        .up_cap = hp.up_softcap,
        .route = hp.route_scale,
        .core_start = hp.core_start,
        .core_end = hp.core_end,
        .passes = hp.passes,
        .rank = hp.gate_rank,
        .varying = hp.varying,
    });
    return out.toOwnedSlice(allocator);
}

const Row = struct { []const u8, []const u8, arch.Transform };

const globals = [_]Row{
    .{ "token_embd.weight", prefix ++ "embed_tokens.weight", .none },
    .{ "token_embd_norm.weight", prefix ++ "embed_norm.weight", .none },
    .{ "output_norm.weight", prefix ++ "norm.weight", .none },
    .{ "output_res_query.weight", prefix ++ "final_input.query", .keep_f32 },
    .{ "output.weight", "lm_head.weight", .none },
};

const layer_rows = [_]Row{
    .{ "attn_q.weight", "self_attn.q_proj.weight", .none },
    .{ "attn_k.weight", "self_attn.k_proj.weight", .none },
    .{ "attn_v.weight", "self_attn.v_proj.weight", .none },
    .{ "attn_output.weight", "self_attn.o_proj.weight", .none },
    .{ "attn_gate.weight", "self_attn.gate_proj.weight", .none },
    .{ "attn_rel.weight", "self_attn.r_proj.weight", .none },
    .{ "attn_sink_proj.weight", "self_attn.sink_proj.weight", .none },
    .{ "attn_q_clip.weight", "self_attn.q_l2_clip.scale", .none },
    .{ "attn_rel_clip.weight", "self_attn.rel_l2_clip.scale", .none },
    .{ "attn_rel_bias.weight", "self_attn.rel_logits_proj.proj", .transpose },
    .{ "attn_k_conv_proj.weight", "self_attn.k_sconv.weight_proj.weight", .none },
    .{ "attn_v_conv_proj.weight", "self_attn.v_sconv.weight_proj.weight", .none },
    .{ "attn_post_conv.weight", "post_attention_convolution.conv1d.weight", .trailing_axis },
    .{ "ffn_post_conv.weight", "post_mlp_convolution.conv1d.weight", .trailing_axis },
    .{ "attn_norm.weight", "input_layernorm.weight", .none },
    .{ "attn_q_inp_norm.weight", "q_input_layernorm.weight", .none },
    .{ "attn_k_inp_norm.weight", "k_input_layernorm.weight", .none },
    .{ "attn_v_inp_norm.weight", "v_input_layernorm.weight", .none },
    .{ "attn_res_query.weight", "attention_input.query", .keep_f32 },
    .{ "ffn_res_query.weight", "mlp_input.query", .keep_f32 },
    .{ "ffn_norm.weight", "post_attention_layernorm.weight", .none },
    .{ "ffn_gate_inp.weight", "mlp.gate.weight", .keep_f32 },
    .{ "exp_probs_b.bias", "mlp.gate.e_score_correction_bias", .keep_f32 },
    .{ "ffn_gate_up_exps.weight", "mlp.experts.gate_up_proj.weight", .interleave_gate_up },
    .{ "ffn_gate_up_exps.scale", "mlp.experts.gate_up_proj.expert_scale", .keep_f32 },
    .{ "ffn_down_exps.weight", "mlp.experts.down_proj.weight", .none },
    .{ "ffn_down_exps.scale", "mlp.experts.down_proj.expert_scale", .keep_f32 },
    .{ "loop_msg_query.weight", msg_query, .keep_f32 },
};

/// The message gates of a core layer: llama.cpp's `loop_<ctrl>_ctrl_<part>`, mlx-lm's `<ctrl>_message_gate.<part>`.
const ctrls = [_]struct { []const u8, []const u8 }{ .{ "q", "q" }, .{ "k", "k" }, .{ "v", "v" }, .{ "ffn", "mlp" } };
const ctrl_parts = [_]Row{
    .{ "down", "down_proj.weight", .none },
    .{ "gain", "message_gate_proj.weight", .keep_f32 },
    .{ "forget", "forget_gate_proj.weight", .keep_f32 },
};

pub fn mapTensor(buf: []u8, name: []const u8, hp: Hparams) ?arch.Mapped {
    for (globals) |g| if (std.mem.eql(u8, name, g[0])) return .{ .name = g[1], .transform = g[2] };
    const blk = arch.splitLayer(name, hp.n_layers) orelse return null;
    for (layer_rows) |row| if (std.mem.eql(u8, blk.leaf, row[0])) {
        const full = std.fmt.bufPrint(buf, prefix ++ "layers.{d}.{s}", .{ blk.layer, row[1] }) catch return null;
        return .{ .name = full, .transform = row[2] };
    };
    // A sliding layer's k and v taps are a plain conv; a global layer's are its static taps (beside `weight_proj`).
    for ([_][]const u8{ "k", "v" }) |x| {
        var lb: [32]u8 = undefined;
        if (!std.mem.eql(u8, blk.leaf, std.fmt.bufPrint(&lb, "attn_{s}_conv.weight", .{x}) catch unreachable)) continue;
        const swa = hp.sliding[blk.layer];
        const full = std.fmt.bufPrint(buf, prefix ++ "layers.{d}.self_attn.{s}_sconv.{s}", .{ blk.layer, x, if (swa) "conv1d.weight" else "static_weight" }) catch return null;
        return .{ .name = full, .transform = if (swa) .trailing_axis else .static_conv };
    }
    for (ctrls) |c| for (ctrl_parts) |p| {
        var lb: [48]u8 = undefined;
        if (!std.mem.eql(u8, blk.leaf, std.fmt.bufPrint(&lb, "loop_{s}_ctrl_{s}.weight", .{ c[0], p[0] }) catch unreachable)) continue;
        const full = std.fmt.bufPrint(buf, prefix ++ "layers.{d}.{s}_message_gate.{s}", .{ blk.layer, c[1], p[1] }) catch return null;
        return .{ .name = full, .transform = p[2] };
    };
    return null;
}

/// The per-layer name a core layer's message queries load under before `msg_query` stacks them.
pub fn layerMsgQuery(buf: []u8, layer: usize) []const u8 {
    return std.fmt.bufPrint(buf, prefix ++ "layers.{d}." ++ msg_query, .{layer}) catch unreachable;
}

pub const stacked_msg_query = prefix ++ msg_query;

test "mapTensor: the attention, the convs by layer kind, the experts and their multipliers, the loop gates" {
    var hp = std.mem.zeroes(Hparams);
    hp.n_layers = 24;
    hp.sliding[0] = true;
    var buf: [160]u8 = undefined;
    const t = std.testing;
    try t.expectEqualStrings("model.language_model.layers.3.self_attn.r_proj.weight", mapTensor(&buf, "blk.3.attn_rel.weight", hp).?.name);
    const swa = mapTensor(&buf, "blk.0.attn_k_conv.weight", hp).?;
    try t.expectEqualStrings("model.language_model.layers.0.self_attn.k_sconv.conv1d.weight", swa.name);
    try t.expect(swa.transform == .trailing_axis);
    const glob = mapTensor(&buf, "blk.5.attn_v_conv.weight", hp).?;
    try t.expectEqualStrings("model.language_model.layers.5.self_attn.v_sconv.static_weight", glob.name);
    try t.expect(glob.transform == .static_conv);
    const gu = mapTensor(&buf, "blk.7.ffn_gate_up_exps.weight", hp).?;
    try t.expectEqualStrings("model.language_model.layers.7.mlp.experts.gate_up_proj.weight", gu.name);
    try t.expect(gu.transform == .interleave_gate_up);
    try t.expectEqualStrings("model.language_model.layers.7.mlp.experts.down_proj.expert_scale", mapTensor(&buf, "blk.7.ffn_down_exps.scale", hp).?.name);
    try t.expectEqualStrings("model.language_model.layers.9.mlp_message_gate.forget_gate_proj.weight", mapTensor(&buf, "blk.9.loop_ffn_ctrl_forget.weight", hp).?.name);
    try t.expectEqualStrings("model.language_model.layers.9.q_message_gate.message_gate_proj.weight", mapTensor(&buf, "blk.9.loop_q_ctrl_gain.weight", hp).?.name);
    try t.expectEqualStrings("lm_head.weight", mapTensor(&buf, "output.weight", hp).?.name);
    try t.expect(mapTensor(&buf, "blk.24.attn_q.weight", hp) == null);
    try t.expect(mapTensor(&buf, "blk.0.attn_bogus.weight", hp) == null);
}

test "configJson: the plugin's text_config, sliding layers as local_layer_ids, the loop and the gguf quant block" {
    var hp = std.mem.zeroes(Hparams);
    hp.n_layers = 4;
    hp.sliding[0] = true;
    hp.sliding[2] = true;
    hp.core_start = 1;
    hp.core_end = 3;
    hp.passes = 3;
    hp.rms_eps = 1e-6;
    hp.qk_clip = 22.627416610717773;
    const a = std.testing.allocator;
    const json = try configJson(a, hp);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const tc = parsed.value.object.get("text_config").?.object;
    const local = tc.get("local_layer_ids").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), local.len);
    try std.testing.expectEqual(@as(i64, 2), local[1].integer);
    try std.testing.expectEqual(@as(i64, 3), tc.get("loop_config").?.object.get("num_passes").?.integer);
    try std.testing.expectEqualStrings("gguf", parsed.value.object.get("quantization").?.object.get("mode").?.string);
}
