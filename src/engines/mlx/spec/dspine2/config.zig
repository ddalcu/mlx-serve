//! Qwen4 DSpine2 drafter config (`tencent/Qwen4-35B-A3B-DSpine2-b8`,
//! architecture `Qwen4DSpine2DraftModel`): CLSM + QSP bridge + causal tail
//! corrector over a 5-layer, block-8 draft model.
//!
//! Pure std (no MLX): parsed at drafter load; the weight loader and draft
//! graph read these fields. Discovery (`isDspine2ConfigJson`) stays in
//! `sdk/spec/dflash_contract.zig`; this module is the full schema.
//!
//! The reference implementation is `sglang_dspine/qwen4/config.py`
//! (`Qwen4DSpine2Config.from_hf_config`); the checkpoint ships the full
//! `dspine2_config` object and the DFlash contract triple inside
//! `dflash_config` (`block_size`, `mask_token_id`, `target_layer_ids`).

const std = @import("std");
const dflash_contract = @import("../../../../sdk/spec/dflash_contract.zig");

pub const NUM_LAYERS: usize = 5;
pub const MAX_QSA_LAYERS: usize = 5;
pub const MAX_GDN_LAYERS: usize = 2;

pub const GdnMode = enum {
    none,
    /// Draft layer reads the target's GDN temporal state at `gdn_layer_map[i]`.
    readonly,
    /// Draft layer also runs the in-block WY step (draft tokens advance it).
    inblock_wy,
};

pub const TailMode = enum {
    causal_dual,
};

pub const Config = struct {
    // ── geometry ──
    hidden_size: u32 = 2048,
    vocab_size: u32 = 248320,
    num_hidden_layers: u32 = NUM_LAYERS,
    intermediate_size: u32 = 6144,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 256,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000,
    partial_rotary_factor: f32 = 0.25,
    max_position_embeddings: u32 = 1048576,

    // ── block contract ──
    block_size: u32 = 8,
    num_proposals: u32 = 7,
    mask_token_id: u32 = 248077,
    is_causal: bool = true,
    zero_draft_kv: bool = true,

    // ── target layers the draft reads ──
    target_layer_ids: [NUM_LAYERS]u32 = .{ 19, 23, 27, 31, 35 },
    qsa_target_layers: [NUM_LAYERS]u32 = .{ 23, 27, 31, 35, 39 },

    // ── QSA reader (per draft layer, against one target QSA layer) ──
    qsa_head_dim: u32 = 256,
    qsa_rotary_dim: u32 = 64,
    qsa_num_heads: u32 = 16,
    qsa_num_kv_heads: u32 = 2,
    qsa_use_qo_adapter: bool = true,

    // ── sublayer grouped conv ──
    use_sublayer_conv: bool = true,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,

    // ── target-context fusion (aux hidden + context slot) ──
    aux_fusion_rank: u32 = 512,
    ctx_slot_rank: u32 = 512,

    // ── CLSM: target GDN linear states into draft layers 2..4 ──
    enable_clsm_gdn: bool = true,
    gdn_layer_map: [NUM_LAYERS]?u32 = .{ null, null, 34, 34, 38 },
    gdn_modes: [NUM_LAYERS]GdnMode = .{ .none, .none, .readonly, .inblock_wy, .inblock_wy },
    gdn_use_conv_silu: bool = true,
    clsm_use_sink_gate: bool = true,
    clsm_gate_base_init: f32 = 0.15,

    // ── QSP / SDCB bridge ──
    enable_qsp_bridge: bool = true,
    qsp_core_k: u32 = 8192,
    qsp_num_clusters: u32 = 1024,
    qsp_cluster_cap: u32 = 256,
    qsp_top_clusters: u32 = 2,
    qsp_translator_rank: u32 = 384,
    qsp_spine_dim: u32 = 512,
    qsp_num_heads: u32 = 8,
    qsp_enable_dynamic_clusters: bool = true,
    qsp_enable_query_steer: bool = true,
    qsp_enable_tail_innovation: bool = true,

    // ── causal tail corrector ──
    tail_mode: TailMode = .causal_dual,
    tail_intermediate_size: u32 = 2048,
    tail_num_heads: u32 = 16,

    // ── serving knobs (also tensor shapes) ──
    k_sel: u32 = 2048,
    w_loc: u32 = 512,
    pass1_topk_cand: u32 = 1024,
    /// The CUDA checkpoint declares FP8 execution; MLX loads the BF16 weights.
    use_fp8_weights: bool = true,

    pub fn captureIds(self: *const Config) [NUM_LAYERS]u32 {
        return self.target_layer_ids;
    }

    /// Distinct target GDN layer ids the draft reads (layers 34 and 38 for
    /// the shipped checkpoint), ascending. Zero count when CLSM is off.
    pub fn requiredGdnLayers(self: *const Config) [MAX_GDN_LAYERS]u32 {
        var out: [MAX_GDN_LAYERS]u32 = @splat(0);
        if (!self.enable_clsm_gdn) return out;
        var n: usize = 0;
        for (self.gdn_layer_map, self.gdn_modes) |maybe_id, mode| {
            if (mode == .none) continue;
            const id = maybe_id orelse continue;
            var seen = false;
            for (out[0..n]) |have| {
                if (have == id) seen = true;
            }
            if (seen or n == MAX_GDN_LAYERS) continue;
            out[n] = id;
            n += 1;
        }
        // Sort the (at most two) ids ascending so callers get a stable order.
        if (n == 2 and out[1] < out[0]) std.mem.swap(u32, &out[0], &out[1]);
        return out;
    }

    /// Every layer id the draft reads must exist in the trunk (the engine's
    /// capture seam keeps `hidden_states[i+1]`).
    pub fn validateAgainstTrunk(self: *const Config, trunk_layers: u32) !void {
        if (trunk_layers == 0) return error.Dspine2TargetLayerOutOfRange;
        for (self.target_layer_ids) |id| {
            if (id >= trunk_layers) return error.Dspine2TargetLayerOutOfRange;
        }
        for (self.qsa_target_layers) |id| {
            if (id >= trunk_layers) return error.Dspine2TargetLayerOutOfRange;
        }
        for (self.gdn_layer_map) |maybe_id| {
            const id = maybe_id orelse continue;
            if (id >= trunk_layers) return error.Dspine2TargetLayerOutOfRange;
        }
    }
};

pub fn parse(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Config {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    const content = try reader_state.interface.allocRemaining(allocator, .limited(1 << 20));
    defer allocator.free(content);
    return parseFromJson(allocator, content);
}

pub fn parseFromJson(allocator: std.mem.Allocator, content: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.NotDspine2Config;
    return parseRoot(parsed.value.object);
}

pub fn parseRoot(root: std.json.ObjectMap) !Config {
    if (!dflash_contract.isDspine2ConfigJson(root)) return error.NotDspine2Config;
    const dp_value = root.get("dspine2_config") orelse return error.IncompleteDspine2Config;
    if (dp_value != .object) return error.InvalidDspine2ConfigValue;
    const dp = dp_value.object;

    const dflash_obj: ?std.json.ObjectMap = blk: {
        if (root.get("dflash_config")) |v| {
            if (v == .object) break :blk v.object;
        }
        break :blk null;
    };

    var c = Config{};

    // Values live in `dspine2_config` first, then top-level (mirrors the
    // reference `_get`); `dflash_config` only carries the DFlash triple.
    const get = struct {
        fn f(d: std.json.ObjectMap, r: std.json.ObjectMap, key: []const u8) ?std.json.Value {
            if (d.get(key)) |v| if (v != .null) return v;
            if (r.get(key)) |v| if (v != .null) return v;
            return null;
        }
    }.f;

    c.hidden_size = try u32Or(get(dp, root, "hidden_size"), c.hidden_size);
    c.vocab_size = try u32Or(get(dp, root, "vocab_size"), c.vocab_size);
    c.num_hidden_layers = try u32Or(get(dp, root, "num_hidden_layers"), c.num_hidden_layers);
    c.intermediate_size = try u32Or(get(dp, root, "intermediate_size"), c.intermediate_size);
    c.num_attention_heads = try u32Or(get(dp, root, "num_attention_heads"), c.num_attention_heads);
    c.num_key_value_heads = try u32Or(get(dp, root, "num_key_value_heads"), c.num_key_value_heads);
    c.head_dim = try u32Or(get(dp, root, "head_dim"), c.head_dim);
    c.rms_norm_eps = try f32Or(get(dp, root, "rms_norm_eps"), c.rms_norm_eps);
    c.rope_theta = try f32Or(get(dp, root, "rope_theta"), c.rope_theta);
    c.partial_rotary_factor = try f32Or(get(dp, root, "partial_rotary_factor"), c.partial_rotary_factor);
    c.max_position_embeddings = try u32Or(get(dp, root, "max_position_embeddings"), c.max_position_embeddings);
    c.is_causal = try boolOr(get(dp, root, "is_causal"), c.is_causal);

    // DFlash triple: nested `dflash_config` first, then `dspine2_config` /
    // top level (the contract reader's own precedence).
    const triple = struct {
        fn f(d: std.json.ObjectMap, r: std.json.ObjectMap, dfo: ?std.json.ObjectMap, key: []const u8) ?std.json.Value {
            if (dfo) |n| if (n.get(key)) |v| if (v != .null) return v;
            if (d.get(key)) |v| if (v != .null) return v;
            if (r.get(key)) |v| if (v != .null) return v;
            return null;
        }
    }.f;
    const block_v = triple(dp, root, dflash_obj, "block_size") orelse return error.IncompleteDspine2Config;
    c.block_size = try u32Val(block_v);
    if (c.block_size < 2 or c.block_size > 64) return error.InvalidDspine2ConfigValue;
    // The reference normalizes a mismatched `num_proposals` to block_size - 1.
    c.num_proposals = if (get(dp, root, "num_proposals")) |v| try u32Val(v) else c.block_size - 1;
    if (c.num_proposals + 1 != c.block_size) c.num_proposals = c.block_size - 1;

    const mask_v = triple(dp, root, dflash_obj, "mask_token_id") orelse return error.IncompleteDspine2Config;
    c.mask_token_id = try u32Val(mask_v);
    c.zero_draft_kv = try boolOr(if (dflash_obj) |n| n.get("zero_draft_kv") else null, c.zero_draft_kv);

    if (get(dp, root, "target_layer_ids")) |v| {
        c.target_layer_ids = try u32ArrayN(NUM_LAYERS, v);
    } else if (dflash_obj) |n| {
        const v = n.get("target_layer_ids") orelse return error.IncompleteDspine2Config;
        c.target_layer_ids = try u32ArrayN(NUM_LAYERS, v);
    } else return error.IncompleteDspine2Config;

    if (get(dp, root, "qsa_target_layers")) |v| {
        c.qsa_target_layers = try u32ArrayN(NUM_LAYERS, v);
    }
    c.qsa_head_dim = try u32Or(get(dp, root, "qsa_head_dim"), c.qsa_head_dim);
    c.qsa_rotary_dim = try u32Or(get(dp, root, "qsa_rotary_dim"), c.qsa_rotary_dim);
    c.qsa_num_heads = try u32Or(get(dp, root, "qsa_num_heads"), c.qsa_num_heads);
    c.qsa_num_kv_heads = try u32Or(get(dp, root, "qsa_num_kv_heads"), c.qsa_num_kv_heads);
    c.qsa_use_qo_adapter = try boolOr(get(dp, root, "qsa_use_qo_adapter"), c.qsa_use_qo_adapter);

    if (get(dp, root, "use_sublayer_conv")) |v| c.use_sublayer_conv = try boolVal(v);
    c.conv_kernel_size = try u32Or(get(dp, root, "conv_kernel_size"), c.conv_kernel_size);
    c.conv_group_size = try u32Or(get(dp, root, "conv_group_size"), c.conv_group_size);
    c.aux_fusion_rank = try u32Or(get(dp, root, "aux_fusion_rank"), c.aux_fusion_rank);
    c.ctx_slot_rank = try u32Or(get(dp, root, "ctx_slot_rank"), c.ctx_slot_rank);

    c.enable_clsm_gdn = try boolOr(get(dp, root, "enable_clsm_gdn"), c.enable_clsm_gdn);
    if (get(dp, root, "gdn_layer_map")) |v| c.gdn_layer_map = try nullableU32ArrayN(NUM_LAYERS, v);
    if (get(dp, root, "gdn_modes")) |v| c.gdn_modes = try gdnModesN(NUM_LAYERS, v);
    c.gdn_use_conv_silu = try boolOr(get(dp, root, "gdn_use_conv_silu"), c.gdn_use_conv_silu);
    c.clsm_use_sink_gate = try boolOr(get(dp, root, "clsm_use_sink_gate"), c.clsm_use_sink_gate);
    c.clsm_gate_base_init = try f32Or(get(dp, root, "clsm_gate_base_init"), c.clsm_gate_base_init);

    c.enable_qsp_bridge = try boolOr(get(dp, root, "enable_qsp_bridge"), c.enable_qsp_bridge);
    c.qsp_core_k = try u32Or(get(dp, root, "qsp_core_k"), c.qsp_core_k);
    c.qsp_num_clusters = try u32Or(get(dp, root, "qsp_num_clusters"), c.qsp_num_clusters);
    c.qsp_cluster_cap = try u32Or(get(dp, root, "qsp_cluster_cap"), c.qsp_cluster_cap);
    c.qsp_top_clusters = try u32Or(get(dp, root, "qsp_top_clusters"), c.qsp_top_clusters);
    c.qsp_translator_rank = try u32Or(get(dp, root, "qsp_translator_rank"), c.qsp_translator_rank);
    c.qsp_spine_dim = try u32Or(get(dp, root, "qsp_spine_dim"), c.qsp_spine_dim);
    c.qsp_num_heads = try u32Or(get(dp, root, "qsp_num_heads"), c.qsp_num_heads);
    c.qsp_enable_dynamic_clusters = try boolOr(get(dp, root, "qsp_enable_dynamic_clusters"), c.qsp_enable_dynamic_clusters);
    c.qsp_enable_query_steer = try boolOr(get(dp, root, "qsp_enable_query_steer"), c.qsp_enable_query_steer);
    c.qsp_enable_tail_innovation = try boolOr(get(dp, root, "qsp_enable_tail_innovation"), c.qsp_enable_tail_innovation);

    if (get(dp, root, "tail_mode")) |v| {
        if (v != .string) return error.InvalidDspine2ConfigValue;
        c.tail_mode = std.meta.stringToEnum(TailMode, v.string) orelse return error.UnsupportedDspine2TailMode;
    }
    c.tail_intermediate_size = try u32Or(get(dp, root, "tail_intermediate_size"), c.tail_intermediate_size);
    c.tail_num_heads = try u32Or(get(dp, root, "tail_num_heads"), c.tail_num_heads);

    c.k_sel = try u32Or(get(dp, root, "k_sel"), c.k_sel);
    c.w_loc = try u32Or(get(dp, root, "w_loc"), c.w_loc);
    c.pass1_topk_cand = try u32Or(get(dp, root, "pass1_topk_cand"), c.pass1_topk_cand);
    c.use_fp8_weights = try boolOr(get(dp, root, "use_fp8_weights"), c.use_fp8_weights);

    try validate(&c);
    return c;
}

fn validate(c: *const Config) !void {
    if (c.num_hidden_layers != NUM_LAYERS) return error.UnsupportedDspine2Layers;
    if (c.hidden_size == 0 or c.vocab_size == 0 or c.intermediate_size == 0) return error.InvalidDspine2ConfigValue;
    if (c.num_attention_heads == 0 or c.num_key_value_heads == 0 or c.head_dim == 0) return error.InvalidDspine2ConfigValue;
    if (c.num_attention_heads % c.num_key_value_heads != 0) return error.InvalidDspine2ConfigValue;
    if (!std.math.isFinite(c.rms_norm_eps) or c.rms_norm_eps <= 0) return error.InvalidDspine2ConfigValue;
    if (!std.math.isFinite(c.rope_theta) or c.rope_theta <= 0) return error.InvalidDspine2ConfigValue;
    if (!(c.partial_rotary_factor > 0 and c.partial_rotary_factor <= 1)) return error.InvalidDspine2ConfigValue;
    if (c.mask_token_id >= c.vocab_size) return error.InvalidDspine2ConfigValue;
    if (c.block_size < 2 or c.block_size > 64) return error.InvalidDspine2ConfigValue;
    if (c.num_proposals + 1 != c.block_size) return error.InvalidDspine2ConfigValue;

    if (c.qsa_head_dim == 0 or c.qsa_rotary_dim == 0 or c.qsa_rotary_dim > c.qsa_head_dim or c.qsa_rotary_dim % 2 != 0)
        return error.InvalidDspine2ConfigValue;
    if (c.qsa_num_heads == 0 or c.qsa_num_kv_heads == 0 or c.qsa_num_heads % c.qsa_num_kv_heads != 0)
        return error.InvalidDspine2ConfigValue;
    if (c.qsa_rotary_dim + (c.qsa_rotary_dim / 2) > c.qsa_head_dim) return error.InvalidDspine2ConfigValue;

    if (c.conv_group_size == 0 or c.hidden_size % c.conv_group_size != 0) return error.InvalidDspine2ConfigValue;
    if (c.conv_kernel_size < 2 or c.conv_kernel_size > 4) return error.InvalidDspine2ConfigValue;

    if (!distinctAscending(&c.target_layer_ids)) return error.InvalidDspine2ConfigValue;
    if (!distinctAscending(&c.qsa_target_layers)) return error.InvalidDspine2ConfigValue;

    // The checkpoint exercises the full CLSM and QSP bridge; a config that
    // switches them off describes a graph this loader does not implement.
    if (!c.enable_clsm_gdn) return error.UnsupportedDspine2Config;
    if (!c.enable_qsp_bridge) return error.UnsupportedDspine2Config;
    if (!c.use_sublayer_conv) return error.UnsupportedDspine2Config;
    if (!c.qsp_enable_dynamic_clusters or !c.qsp_enable_query_steer or !c.qsp_enable_tail_innovation)
        return error.UnsupportedDspine2Config;

    for (c.gdn_layer_map, c.gdn_modes) |maybe_id, mode| {
        if (mode == .none and maybe_id != null) return error.InvalidDspine2ConfigValue;
        if (mode != .none and maybe_id == null) return error.InvalidDspine2ConfigValue;
    }

    if (c.qsp_core_k == 0 or c.qsp_num_clusters == 0 or c.qsp_cluster_cap == 0) return error.InvalidDspine2ConfigValue;
    if (c.qsp_top_clusters == 0 or c.qsp_top_clusters > c.qsp_num_clusters) return error.InvalidDspine2ConfigValue;
    if (c.qsp_translator_rank == 0 or c.qsp_spine_dim == 0 or c.qsp_num_heads == 0) return error.InvalidDspine2ConfigValue;
    if (c.qsp_core_k > c.qsp_num_clusters * c.qsp_cluster_cap) return error.InvalidDspine2ConfigValue;
    if (c.tail_intermediate_size == 0 or c.tail_num_heads == 0) return error.InvalidDspine2ConfigValue;
    if (c.k_sel == 0 or c.w_loc == 0 or c.pass1_topk_cand == 0) return error.InvalidDspine2ConfigValue;
}

fn distinctAscending(ids: []const u32) bool {
    for (ids, 0..) |id, i| {
        if (i > 0 and id <= ids[i - 1]) return false;
    }
    return true;
}

// ── JSON value readers ──

fn u32Val(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else error.InvalidDspine2ConfigValue,
        else => error.InvalidDspine2ConfigValue,
    };
}

fn u32Or(v: ?std.json.Value, default: u32) !u32 {
    return if (v) |x| u32Val(x) else default;
}

fn f32Val(v: std.json.Value) !f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => error.InvalidDspine2ConfigValue,
    };
}

fn f32Or(v: ?std.json.Value, default: f32) !f32 {
    return if (v) |x| f32Val(x) else default;
}

fn boolVal(v: std.json.Value) !bool {
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidDspine2ConfigValue,
    };
}

fn boolOr(v: ?std.json.Value, default: bool) !bool {
    return if (v) |x| boolVal(x) else default;
}

fn u32ArrayN(comptime n: usize, v: std.json.Value) ![n]u32 {
    if (v != .array or v.array.items.len != n) return error.InvalidDspine2ConfigValue;
    var out: [n]u32 = undefined;
    for (v.array.items, 0..) |item, i| out[i] = try u32Val(item);
    return out;
}

fn nullableU32ArrayN(comptime n: usize, v: std.json.Value) ![n]?u32 {
    if (v != .array or v.array.items.len != n) return error.InvalidDspine2ConfigValue;
    var out: [n]?u32 = undefined;
    for (v.array.items, 0..) |item, i| {
        out[i] = if (item == .null) null else try u32Val(item);
    }
    return out;
}

fn gdnModesN(comptime n: usize, v: std.json.Value) ![n]GdnMode {
    if (v != .array or v.array.items.len != n) return error.InvalidDspine2ConfigValue;
    var out: [n]GdnMode = undefined;
    for (v.array.items, 0..) |item, i| {
        if (item != .string) return error.InvalidDspine2ConfigValue;
        out[i] = std.meta.stringToEnum(GdnMode, item.string) orelse return error.UnsupportedDspine2GdnMode;
    }
    return out;
}

// ── tests ──

/// `config.json` of tencent/Qwen4-35B-A3B-DSpine2-b8 @ 52c91fbb (the fields
/// the draft graph reads; verbatim formatting trimmed).
pub const shipped_config_json =
    \\{
    \\  "architectures": ["Qwen4DSpine2DraftModel"],
    \\  "model_type": "qwen3",
    \\  "hidden_size": 2048,
    \\  "vocab_size": 248320,
    \\  "draft_vocab_size": 248320,
    \\  "max_position_embeddings": 1048576,
    \\  "num_hidden_layers": 5,
    \\  "intermediate_size": 6144,
    \\  "hidden_act": "silu",
    \\  "rms_norm_eps": 1e-06,
    \\  "tie_word_embeddings": false,
    \\  "has_embed_tokens": false,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "rope_theta": 10000000,
    \\  "partial_rotary_factor": 0.25,
    \\  "is_causal": true,
    \\  "block_size": 8,
    \\  "num_proposals": 7,
    \\  "dflash_config": {
    \\    "block_size": 8,
    \\    "target_layer_ids": [19, 23, 27, 31, 35],
    \\    "num_target_layers": 40,
    \\    "mask_token_id": 248077,
    \\    "attention_mode": "gqa",
    \\    "conv_kernel_size": 2,
    \\    "conv_group_size": 16,
    \\    "zero_draft_kv": true
    \\  },
    \\  "dspine2_config": {
    \\    "version": 2,
    \\    "block_size": 8,
    \\    "num_proposals": 7,
    \\    "target_layer_ids": [19, 23, 27, 31, 35],
    \\    "qsa_target_layers": [23, 27, 31, 35, 39],
    \\    "qsa_head_dim": 256,
    \\    "qsa_rotary_dim": 64,
    \\    "qsa_num_heads": 16,
    \\    "qsa_num_kv_heads": 2,
    \\    "qsa_use_qo_adapter": true,
    \\    "lexval_layers": [],
    \\    "use_sublayer_conv": true,
    \\    "conv_kernel_size": 2,
    \\    "conv_group_size": 16,
    \\    "aux_fusion_rank": 512,
    \\    "ctx_slot_rank": 512,
    \\    "enable_clsm_gdn": true,
    \\    "gdn_layer_map": [null, null, 34, 34, 38],
    \\    "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    \\    "gdn_use_conv_silu": true,
    \\    "clsm_use_sink_gate": true,
    \\    "clsm_gate_base_init": 0.15,
    \\    "enable_qsp_bridge": true,
    \\    "qsp_core_k": 8192,
    \\    "qsp_num_clusters": 1024,
    \\    "qsp_cluster_cap": 256,
    \\    "qsp_top_clusters": 2,
    \\    "qsp_translator_rank": 384,
    \\    "qsp_spine_dim": 512,
    \\    "qsp_num_heads": 8,
    \\    "qsp_enable_dynamic_clusters": true,
    \\    "qsp_enable_query_steer": true,
    \\    "qsp_enable_tail_innovation": true,
    \\    "tail_mode": "causal_dual",
    \\    "tail_intermediate_size": 2048,
    \\    "tail_num_heads": 16,
    \\    "k_sel": 2048,
    \\    "w_loc": 512,
    \\    "pass1_topk_cand": 1024,
    \\    "use_fp8_weights": true
    \\  }
    \\}
;

test "dspine2 config: parses the shipped Qwen4 DSpine2 checkpoint config" {
    const c = try parseFromJson(std.testing.allocator, shipped_config_json);
    try std.testing.expectEqual(@as(u32, 2048), c.hidden_size);
    try std.testing.expectEqual(@as(u32, 248320), c.vocab_size);
    try std.testing.expectEqual(@as(u32, 5), c.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 6144), c.intermediate_size);
    try std.testing.expectEqual(@as(u32, 16), c.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 2), c.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 256), c.head_dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-6), c.rms_norm_eps, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 10_000_000), c.rope_theta, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), c.partial_rotary_factor, 1e-6);
    try std.testing.expectEqual(@as(u32, 8), c.block_size);
    try std.testing.expectEqual(@as(u32, 7), c.num_proposals);
    try std.testing.expectEqual(@as(u32, 248077), c.mask_token_id);
    try std.testing.expectEqual([5]u32{ 19, 23, 27, 31, 35 }, c.target_layer_ids);
    try std.testing.expectEqual([5]u32{ 23, 27, 31, 35, 39 }, c.qsa_target_layers);
    try std.testing.expectEqual([5]?u32{ null, null, 34, 34, 38 }, c.gdn_layer_map);
    try std.testing.expectEqual([5]GdnMode{ .none, .none, .readonly, .inblock_wy, .inblock_wy }, c.gdn_modes);
    try std.testing.expectEqual([2]u32{ 34, 38 }, c.requiredGdnLayers());
    try std.testing.expectEqual(@as(u32, 8192), c.qsp_core_k);
    try std.testing.expectEqual(@as(u32, 1024), c.qsp_num_clusters);
    try std.testing.expectEqual(@as(u32, 256), c.qsp_cluster_cap);
    try std.testing.expectEqual(@as(u32, 384), c.qsp_translator_rank);
    try std.testing.expectEqual(@as(u32, 512), c.qsp_spine_dim);
    try std.testing.expectEqual(@as(u32, 8), c.qsp_num_heads);
    try std.testing.expectEqual(TailMode.causal_dual, c.tail_mode);
    try std.testing.expectEqual(@as(u32, 2048), c.k_sel);
    try std.testing.expectEqual(@as(u32, 512), c.w_loc);
    try std.testing.expectEqual(@as(u32, 1024), c.pass1_topk_cand);
    try std.testing.expect(c.use_fp8_weights);
    try std.testing.expect(c.zero_draft_kv);
    try std.testing.expect(c.is_causal);
    try c.validateAgainstTrunk(40);
}

test "dspine2 config: rejects a DFlash2 sidecar (no DSpine2 marker)" {
    try std.testing.expectError(error.NotDspine2Config, parseFromJson(std.testing.allocator,
        \\{"architectures":["DFlashDraftModel"],"dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}}
    ));
}

test "dspine2 config: target layer ids must exist in the trunk" {
    const c = try parseFromJson(std.testing.allocator, shipped_config_json);
    try std.testing.expectError(error.Dspine2TargetLayerOutOfRange, c.validateAgainstTrunk(39));
    try c.validateAgainstTrunk(40);
}

test "dspine2 config: a mismatched num_proposals follows block_size (reference normalization)" {
    const json =
        \\{"architectures":["Qwen4DSpine2DraftModel"],
        \\ "dspine2_config":{"block_size":4,"num_proposals":7,
        \\  "target_layer_ids":[19,23,27,31,35],"qsa_target_layers":[23,27,31,35,39],
        \\  "gdn_layer_map":[null,null,34,34,38],"gdn_modes":["none","none","readonly","inblock_wy","inblock_wy"]},
        \\ "dflash_config":{"block_size":4,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}}
    ;
    const c = try parseFromJson(std.testing.allocator, json);
    try std.testing.expectEqual(@as(u32, 4), c.block_size);
    try std.testing.expectEqual(@as(u32, 3), c.num_proposals);
}

test "dspine2 config: rejects inconsistent CLSM GDN map and unknown modes" {
    const bad_map =
        \\{"architectures":["Qwen4DSpine2DraftModel"],"dspine2_config":{"block_size":8,
        \\ "target_layer_ids":[19,23,27,31,35],"qsa_target_layers":[23,27,31,35,39],
        \\ "gdn_layer_map":[null,null,34,34,38],"gdn_modes":["none","none","inblock_wy","none","inblock_wy"]},
        \\ "dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}}
    ;
    try std.testing.expectError(error.InvalidDspine2ConfigValue, parseFromJson(std.testing.allocator, bad_map));
    const bad_mode =
        \\{"architectures":["Qwen4DSpine2DraftModel"],"dspine2_config":{"block_size":8,
        \\ "target_layer_ids":[19,23,27,31,35],"qsa_target_layers":[23,27,31,35,39],
        \\ "gdn_layer_map":[null,null,34,34,38],"gdn_modes":["none","none","bogus","inblock_wy","inblock_wy"]},
        \\ "dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}}
    ;
    try std.testing.expectError(error.UnsupportedDspine2GdnMode, parseFromJson(std.testing.allocator, bad_mode));
}

test "dspine2 config: rejects a layer count this graph does not implement and bad target order" {
    const four_layers =
        \\{"architectures":["Qwen4DSpine2DraftModel"],"dspine2_config":{"block_size":8,"num_hidden_layers":4,
        \\ "target_layer_ids":[19,23,27,31,35],"qsa_target_layers":[23,27,31,35,39],
        \\ "gdn_layer_map":[null,null,34,34,38],"gdn_modes":["none","none","readonly","inblock_wy","inblock_wy"]},
        \\ "dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}}
    ;
    try std.testing.expectError(error.UnsupportedDspine2Layers, parseFromJson(std.testing.allocator, four_layers));
    const unordered =
        \\{"architectures":["Qwen4DSpine2DraftModel"],"dspine2_config":{"block_size":8,
        \\ "target_layer_ids":[23,19,27,31,35],"qsa_target_layers":[23,27,31,35,39],
        \\ "gdn_layer_map":[null,null,34,34,38],"gdn_modes":["none","none","readonly","inblock_wy","inblock_wy"]},
        \\ "dflash_config":{"block_size":8,"mask_token_id":248077,"target_layer_ids":[23,19,27,31,35]}}
    ;
    try std.testing.expectError(error.InvalidDspine2ConfigValue, parseFromJson(std.testing.allocator, unordered));
}

test "dspine2 config: requiredGdnLayers is empty when CLSM is off" {
    var c = Config{};
    c.enable_clsm_gdn = false;
    try std.testing.expectEqual([2]u32{ 0, 0 }, c.requiredGdnLayers());
}
