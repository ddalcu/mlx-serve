//! Mistral 5 / NemoChonk (`mistral_large5`, Nano 95B-A7B and Flash 422B-A24B): MLX-free claims, config parsing
//! (raw Mistral consolidated `params.json` and adapted HF/MLX `config.json`), cache layout and memory bill.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const sdk_plugin = @import("../../sdk/plugin.zig");
const generation = @import("../../sdk/config/generation.zig");

pub const plugin = sdk_plugin.Plugin{
    .name = "nemochonk",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{},
};

pub const model_types = [_][]const u8{ "mistral_large5", "nemochonk" };

pub const max_blocks = 128;
pub const max_sublayers = 256;
pub const max_residual_streams = 16;

pub const MixerKind = enum(u8) { gdp, dsa };
pub const FfnKind = enum(u8) { none, dense, moe };
pub const DsaSharing = enum(u8) { off, full, shared };
pub const RouterBiasSpace = enum(u8) { score, logit };
pub const MtpNormStrategy = enum(u8) { megatron, eagle };

pub const MtpConfig = struct {
    n_layers: u32 = 1,
    depth: u32 = 3,
    norm_strategy: MtpNormStrategy = .eagle,
    is_moe: bool = false,
    shortcut_moe: bool = false,
    dsa_topk: u32 = 2048,
    dsa_index_heads: u32 = 4,
    dsa_index_head_dim: u32 = 128,
    dsa_norm_eps: f32 = 1e-6,
};

pub const BlockSpec = struct {
    mixer: MixerKind = .gdp,
    ffn: FfnKind = .none,
    mixer_sublayer: u32 = 0,
    ffn_sublayer: ?u32 = null,
    dsa_sharing: DsaSharing = .off,
};

pub const VisionConfig = struct {
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_hidden_layers: u32 = 30,
    num_attention_heads: u32 = 16,
    num_channels: u32 = 3,
    patch_size: u32 = 14,
    spatial_merge_size: u32 = 2,
    max_image_size: u32 = 1540,
    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-5,
    add_pre_mm_projector_layer_norm: bool = true,
    adapter_bias: bool = false,
    projector_gelu_tanh_approximate: bool = true,
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
    image_mean: [3]f32 = .{ 0.48145466, 0.4578275, 0.40821073 },
    image_std: [3]f32 = .{ 0.26862954, 0.26130258, 0.27577711 },
};

pub const Config = struct {
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    num_blocks: u32 = 0,
    num_sublayers: u32 = 0,
    blocks: [max_blocks]BlockSpec = @splat(.{}),

    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 1,
    head_dim: u32 = 256,

    rms_norm_eps: f32 = 1e-5,
    max_position_embeddings: u64 = 128_000,
    tie_word_embeddings: bool = false,
    residual_in_fp32: bool = false,
    unemb_logits_in_fp32: bool = false,

    num_residual_streams: u32 = 3,
    wide_residual_max_forget: f32 = 0.1,
    activation_tanh_clamp_scale: f32 = 16.0,

    // GDP linear attention (`M`)
    gdp_num_heads: u32 = 0,
    gdp_qk_head_dim: u32 = 128,
    gdp_v_head_dim: u32 = 64,
    gdp_conv_kernel: u32 = 4,
    gdp_num_householder: u32 = 3,
    gdp_decay_lower_bound: ?f32 = null,

    // DSA Sparse MQA + Lightning Indexer (`*`)
    dsa_topk: u32 = 2048,
    dsa_index_heads: u32 = 4,
    dsa_index_head_dim: u32 = 128,
    dsa_norm_eps: f32 = 1e-6,

    // Shortcut Latent MoE (`E`)
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    moe_latent_size: u32 = 0,
    num_shared_experts: u32 = 1,
    routed_scaling_factor: f32 = 1.0,
    router_bias_space: RouterBiasSpace = .score,
    use_load_balancing_bias: bool = true,
    n_group: u32 = 1,
    topk_group: u32 = 1,
    norm_topk_prob: bool = true,

    quant: abi.Quant = .{},
    is_raw_mistral: bool = false,
    vision: ?VisionConfig = null,
    mtp: ?MtpConfig = null,

    pub fn gdpLayerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.blocks[0..c.num_blocks]) |blk| if (blk.mixer == .gdp) {
            n += 1;
        };
        return n;
    }

    pub fn dsaLayerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.blocks[0..c.num_blocks]) |blk| if (blk.mixer == .dsa) {
            n += 1;
        };
        return n;
    }

    pub fn gdpConvDim(c: *const Config) u32 {
        const q_dim = c.gdp_num_heads * c.gdp_qk_head_dim;
        const k_dim = c.gdp_num_heads * c.gdp_num_householder * c.gdp_qk_head_dim;
        const v_dim = c.gdp_num_heads * c.gdp_num_householder * c.gdp_v_head_dim;
        return q_dim + k_dim + v_dim;
    }

    pub fn ssmCheckpointBytes(c: *const Config) u64 {
        const gdp_n: u64 = c.gdpLayerCount();
        const conv_bytes: u64 = @as(u64, c.gdpConvDim()) * (c.gdp_conv_kernel - 1) * 2;
        const ssm_bytes: u64 = @as(u64, c.gdp_num_heads) * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
        return gdp_n * (conv_bytes + ssm_bytes);
    }

    pub fn kvPerTokenBytes(c: *const Config) u64 {
        var elems: u64 = 0;
        for (c.blocks[0..c.num_blocks]) |blk| {
            if (blk.mixer != .dsa) continue;
            const k_dim: u64 = c.head_dim + if (blk.dsa_sharing == .full) c.dsa_index_head_dim else 0;
            const v_dim: u64 = c.head_dim;
            elems += @as(u64, c.num_key_value_heads) * (k_dim + v_dim);
        }
        return elems * 2;
    }
};

const gpa = std.heap.c_allocator;

/// Claim `mistral_large5` and mlx-lm's `nemochonk` by type, and `pixtral` wrappers or raw `params.json`
/// (`hybrid_layer_pattern` + `gdp`) by marker.
pub fn claims(model_type: abi.Str, config_json: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    const js = config_json.slice();
    for (model_types) |t| if (std.mem.eql(u8, mt, t)) return .by_type;
    const has_raw = std.mem.indexOf(u8, js, "\"hybrid_layer_pattern\"") != null and
        std.mem.indexOf(u8, js, "\"gdp\"") != null;
    if (std.mem.eql(u8, mt, "pixtral")) {
        if (std.mem.indexOf(u8, js, "\"mistral_large5\"") != null or has_raw) return .by_marker;
        return .no;
    }
    if (mt.len == 0 and has_raw) return .by_marker;
    return .no;
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn optObj(o: std.json.ObjectMap, key: []const u8) ?std.json.ObjectMap {
    const v = field(o, key) orelse return null;
    return if (v == .object) v.object else null;
}

fn intVal(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u32, x.integer);
}

fn u64Val(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u64, x.integer);
}

fn floatVal(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

fn strVal(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn boolVal(v: ?std.json.Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

fn quantMode(name: []const u8) ?abi.QuantMode {
    inline for (.{ .affine, .nvfp4, .mxfp4, .mxfp8 }) |m| if (std.mem.eql(u8, name, @tagName(m))) return m;
    return null;
}

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "nemochonk: " ++ why);
}

fn parseHybridPattern(c: *Config, pattern: []const u8) !void {
    if (pattern.len == 0 or pattern.len > max_sublayers) return error.BadPattern;
    var b: usize = 0;
    var have_block = false;
    for (pattern, 0..) |ch, s_idx| {
        switch (ch) {
            'M', '*' => {
                if (b >= max_blocks) return error.BadPattern;
                c.blocks[b] = .{
                    .mixer = if (ch == 'M') .gdp else .dsa,
                    .ffn = .none,
                    .mixer_sublayer = @intCast(s_idx),
                    .ffn_sublayer = null,
                    .dsa_sharing = if (ch == '*') .full else .off,
                };
                b += 1;
                have_block = true;
            },
            '-', 'E' => {
                if (!have_block) return error.BadPattern;
                const prev = &c.blocks[b - 1];
                if (prev.ffn != .none) return error.BadPattern;
                prev.ffn = if (ch == '-') .dense else .moe;
                prev.ffn_sublayer = @intCast(s_idx);
            },
            else => return error.BadPattern,
        }
    }
    if (b == 0) return error.BadPattern;
    c.num_blocks = @intCast(b);
    c.num_sublayers = @intCast(pattern.len);
}

fn parseLayerTypeArrays(c: *Config, cfg: std.json.ObjectMap) !void {
    const lt = field(cfg, "layer_types") orelse return error.MissingPattern;
    if (lt != .array or lt.array.items.len == 0 or lt.array.items.len > max_blocks) return error.BadPattern;
    const ffn_arr = field(cfg, "ffn_layer_types");
    if (ffn_arr) |fa| if (fa != .array or fa.array.items.len != lt.array.items.len) return error.BadPattern;
    var s_idx: u32 = 0;
    for (lt.array.items, 0..) |item, i| {
        const s = strVal(item) orelse return error.BadPattern;
        const mixer: MixerKind = if (std.mem.eql(u8, s, "linear_attention") or std.mem.eql(u8, s, "gdp"))
            .gdp
        else if (std.mem.eql(u8, s, "full_attention") or std.mem.eql(u8, s, "sparse_mqa") or std.mem.eql(u8, s, "dsa"))
            .dsa
        else
            return error.BadPattern;
        var ffn: FfnKind = .none;
        if (ffn_arr) |fa| {
            const fs = strVal(fa.array.items[i]) orelse return error.BadPattern;
            ffn = if (std.mem.eql(u8, fs, "none"))
                .none
            else if (std.mem.eql(u8, fs, "dense") or std.mem.eql(u8, fs, "mlp"))
                .dense
            else if (std.mem.eql(u8, fs, "moe"))
                .moe
            else
                return error.BadPattern;
        }
        const m_sub = s_idx;
        s_idx += 1;
        const f_sub: ?u32 = if (ffn != .none) blk: {
            const k = s_idx;
            s_idx += 1;
            break :blk k;
        } else null;
        c.blocks[i] = .{
            .mixer = mixer,
            .ffn = ffn,
            .mixer_sublayer = m_sub,
            .ffn_sublayer = f_sub,
            .dsa_sharing = if (mixer == .dsa) .full else .off,
        };
    }
    c.num_blocks = @intCast(lt.array.items.len);
    c.num_sublayers = s_idx;
}

fn applyDsaSharingCsv(c: *Config, csv: []const u8) !void {
    var entries: [max_sublayers]DsaSharing = @splat(.off);
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |raw| {
        if (count >= max_sublayers) return error.BadSharing;
        const tok = std.mem.trim(u8, raw, " \t\r\n");
        entries[count] = if (std.mem.eql(u8, tok, "off"))
            .off
        else if (std.mem.eql(u8, tok, "full"))
            .full
        else if (std.mem.eql(u8, tok, "shared"))
            .shared
        else
            return error.BadSharing;
        count += 1;
    }
    if (count != c.num_sublayers) return error.BadSharing;
    var seen_full = false;
    for (c.blocks[0..c.num_blocks]) |*blk| {
        if (blk.mixer != .dsa) continue;
        blk.dsa_sharing = entries[blk.mixer_sublayer];
        if (blk.dsa_sharing == .full) seen_full = true;
        if (blk.dsa_sharing == .shared and !seen_full) return error.BadSharing;
    }
}

fn applyTopkPattern(c: *Config, pat: []const u8) !void {
    if (pat.len != c.num_blocks) return error.BadSharing;
    var seen_full = false;
    for (c.blocks[0..c.num_blocks], pat) |*blk, ch| {
        if (blk.mixer != .dsa) continue;
        blk.dsa_sharing = switch (ch) {
            'F' => .full,
            'S' => .shared,
            'D' => .off,
            else => return error.BadSharing,
        };
        if (blk.dsa_sharing == .full) seen_full = true;
        if (blk.dsa_sharing == .shared and !seen_full) return error.BadSharing;
    }
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (cluster split)");

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "nemochonk: config JSON does not parse");
    if (doc != .object) return abi.Verdict.refuse(.failed, "nemochonk: config JSON is not an object");
    const root = doc.object;

    const mt_opt = strVal(field(root, "model_type"));
    const cfg = if (optObj(root, "text_config")) |tc| tc else root;
    const is_raw = mt_opt == null and field(cfg, "hybrid_layer_pattern") != null and optObj(cfg, "gdp") != null;
    if (!is_raw) {
        const mt = mt_opt orelse return unsupported("no model_type");
        if (!std.mem.eql(u8, mt, "mistral_large5") and !std.mem.eql(u8, mt, "nemochonk")) {
            const sub_mt = strVal(field(cfg, "model_type")) orelse "";
            if (!(std.mem.eql(u8, mt, "pixtral") and std.mem.eql(u8, sub_mt, "mistral_large5")))
                return unsupported("another model_type");
        }
    }

    // Required architectural invariants.
    if (strVal(field(cfg, "layer_naming_convention"))) |conv| {
        if (!std.mem.eql(u8, conv, "megatron")) return unsupported("layer_naming_convention other than megatron");
    }
    if (strVal(field(cfg, "ffn_type"))) |ft| {
        if (!std.mem.eql(u8, ft, "squared_relu")) return unsupported("ffn_type other than squared_relu");
    }
    if (strVal(field(cfg, "hidden_act"))) |ha| {
        if (!std.mem.eql(u8, ha, "clamped_relu2") and !std.mem.eql(u8, ha, "squared_relu"))
            return unsupported("hidden_act other than clamped_relu2");
    }
    if (field(cfg, "nope")) |nv| switch (nv) {
        .string => |s| if (!std.mem.eql(u8, s, "nope")) return unsupported("nope other than nope"),
        .bool => |b| if (!b) return unsupported("rope enabled on nope-only trunk"),
        else => return unsupported("nope"),
    };
    if (field(cfg, "softmax_tanh_gating") != null) return unsupported("softmax_tanh_gating");

    var c: Config = .{ .is_raw_mistral = is_raw };

    // Hybrid layer pattern -> blocks.
    if (strVal(field(cfg, "hybrid_layer_pattern"))) |pat| {
        parseHybridPattern(&c, pat) catch return unsupported("invalid hybrid_layer_pattern");
    } else {
        parseLayerTypeArrays(&c, cfg) catch return unsupported("missing or invalid hybrid_layer_pattern");
    }
    if (intVal(field(cfg, "n_layers"))) |nl| {
        if (nl != c.num_sublayers and nl != c.num_blocks) return unsupported("n_layers disagrees with hybrid_layer_pattern");
    }

    // Core trunk dimensions.
    c.vocab_size = intVal(field(cfg, "vocab_size")) orelse return unsupported("vocab_size");
    c.hidden_size = intVal(field(cfg, "hidden_size")) orelse intVal(field(cfg, "dim")) orelse return unsupported("hidden_size");
    c.intermediate_size = intVal(field(cfg, "intermediate_size")) orelse intVal(field(cfg, "hidden_dim")) orelse return unsupported("intermediate_size");
    c.num_attention_heads = intVal(field(cfg, "num_attention_heads")) orelse intVal(field(cfg, "n_heads")) orelse return unsupported("num_attention_heads");
    c.num_key_value_heads = intVal(field(cfg, "num_key_value_heads")) orelse intVal(field(cfg, "n_kv_heads")) orelse 1;
    c.head_dim = intVal(field(cfg, "head_dim")) orelse 256;
    if (floatVal(field(cfg, "rms_norm_eps") orelse field(cfg, "norm_eps"))) |e| c.rms_norm_eps = @floatCast(e);
    if (u64Val(field(cfg, "max_position_embeddings") orelse field(cfg, "max_seq_len") orelse field(root, "max_position_embeddings"))) |mp| {
        if (mp > 0) c.max_position_embeddings = mp;
    }
    if (boolVal(field(cfg, "tie_word_embeddings") orelse field(cfg, "tied_embeddings") orelse field(root, "tie_word_embeddings"))) |t| c.tie_word_embeddings = t;
    if (boolVal(field(cfg, "residual_in_fp32"))) |b| c.residual_in_fp32 = b;
    if (boolVal(field(cfg, "unemb_logits_in_fp32"))) |b| c.unemb_logits_in_fp32 = b;
    if (strVal(field(cfg, "head_dtype"))) |hd| {
        if (std.mem.eql(u8, hd, "float32") or std.mem.eql(u8, hd, "fp32")) c.unemb_logits_in_fp32 = true;
    }
    if (floatVal(field(cfg, "squared_relu_tanh_clamp_scale") orelse field(cfg, "activation_tanh_clamp_scale"))) |sc| {
        c.activation_tanh_clamp_scale = @floatCast(sc);
    }

    // Wide residual streams.
    if (optObj(cfg, "residual")) |res| {
        if (optObj(res, "wide_residual")) |wr| {
            if (intVal(field(wr, "num_residuals"))) |nr| c.num_residual_streams = nr;
            if (optObj(wr, "retention")) |ret| {
                if (floatVal(field(ret, "max_forget"))) |mf| c.wide_residual_max_forget = @floatCast(mf);
            }
        }
    }
    if (intVal(field(cfg, "num_residual_streams"))) |nr| c.num_residual_streams = nr;
    if (floatVal(field(cfg, "wide_residual_max_forget"))) |mf| c.wide_residual_max_forget = @floatCast(mf);

    // GDP linear attention.
    if (optObj(cfg, "gdp")) |gdp| {
        const qkh = intVal(field(gdp, "n_qk_heads")) orelse return unsupported("gdp.n_qk_heads");
        const vh = intVal(field(gdp, "n_v_heads")) orelse qkh;
        if (qkh != vh) return unsupported("gdp.n_qk_heads != gdp.n_v_heads");
        c.gdp_num_heads = qkh;
        if (intVal(field(gdp, "qk_head_dim"))) |d| c.gdp_qk_head_dim = d;
        if (intVal(field(gdp, "v_head_dim"))) |d| c.gdp_v_head_dim = d;
        if (intVal(field(gdp, "conv_kernel_size"))) |k| c.gdp_conv_kernel = k;
        if (intVal(field(gdp, "num_householder"))) |hh| c.gdp_num_householder = hh;
        if (strVal(field(gdp, "output_gate"))) |og| {
            if (!std.mem.eql(u8, og, "mamba2")) return unsupported("gdp.output_gate other than mamba2");
        }
        if (optObj(gdp, "decay")) |dec| {
            if (strVal(field(dec, "activation"))) |act| {
                if (!std.mem.eql(u8, act, "softplus")) return unsupported("gdp.decay.activation other than softplus");
            }
            if (floatVal(field(dec, "lower_bound"))) |lb| c.gdp_decay_lower_bound = @floatCast(lb);
        }
    } else if (c.gdpLayerCount() > 0) {
        const qkh = intVal(field(cfg, "linear_num_key_heads")) orelse return unsupported("linear_num_key_heads");
        const vh = intVal(field(cfg, "linear_num_value_heads")) orelse qkh;
        if (qkh != vh) return unsupported("linear_num_key_heads != linear_num_value_heads");
        c.gdp_num_heads = qkh;
        if (intVal(field(cfg, "linear_key_head_dim"))) |d| c.gdp_qk_head_dim = d;
        if (intVal(field(cfg, "linear_value_head_dim"))) |d| c.gdp_v_head_dim = d;
        if (intVal(field(cfg, "linear_conv_kernel_dim"))) |k| c.gdp_conv_kernel = k;
        if (intVal(field(cfg, "linear_num_householder"))) |hh| c.gdp_num_householder = hh;
        if (floatVal(field(cfg, "linear_decay_lower_bound"))) |lb| c.gdp_decay_lower_bound = @floatCast(lb);
    }

    // DSA Sparse MQA + Lightning Indexer.
    if (optObj(cfg, "dsa")) |dsa| {
        if (intVal(field(dsa, "topk"))) |k| c.dsa_topk = k;
        if (intVal(field(dsa, "n_heads"))) |h| c.dsa_index_heads = h;
        if (intVal(field(dsa, "head_dim"))) |d| c.dsa_index_head_dim = d;
        if (floatVal(field(dsa, "norm_eps"))) |e| c.dsa_norm_eps = @floatCast(e);
        if (strVal(field(dsa, "sharing"))) |csv| {
            applyDsaSharingCsv(&c, csv) catch return unsupported("invalid dsa.sharing");
        }
    } else {
        if (intVal(field(cfg, "index_topk"))) |k| c.dsa_topk = k;
        if (intVal(field(cfg, "index_n_heads"))) |h| c.dsa_index_heads = h;
        if (intVal(field(cfg, "index_head_dim"))) |d| c.dsa_index_head_dim = d;
        if (floatVal(field(cfg, "indexer_norm_eps"))) |e| c.dsa_norm_eps = @floatCast(e);
        if (strVal(field(cfg, "index_topk_pattern"))) |pat| {
            applyTopkPattern(&c, pat) catch return unsupported("invalid index_topk_pattern");
        }
    }

    // Shortcut Latent MoE.
    var has_moe = false;
    for (c.blocks[0..c.num_blocks]) |blk| if (blk.ffn == .moe) {
        has_moe = true;
    };
    if (optObj(cfg, "moe")) |moe| {
        if (boolVal(field(moe, "shortcut_moe_pos1"))) |b| if (!b) return unsupported("moe.shortcut_moe_pos1 false");
        if (boolVal(field(moe, "expert_latent_rms_norm"))) |b| if (!b) return unsupported("moe.expert_latent_rms_norm false");
        if (intVal(field(moe, "num_experts"))) |n| c.num_experts = n;
        if (intVal(field(moe, "num_experts_per_tok"))) |k| c.num_experts_per_tok = k;
        if (intVal(field(moe, "expert_hidden_dim"))) |d| c.moe_intermediate_size = d;
        if (intVal(field(moe, "expert_latent_dim"))) |d| c.moe_latent_size = d;
        if (intVal(field(moe, "num_shared_experts"))) |n| c.num_shared_experts = n;
        if (floatVal(field(moe, "routed_scale"))) |sc| c.routed_scaling_factor = @floatCast(sc);
        if (boolVal(field(moe, "use_load_balancing_bias"))) |b| c.use_load_balancing_bias = b;
        if (strVal(field(moe, "router_bias_space"))) |sp| {
            c.router_bias_space = if (std.mem.eql(u8, sp, "score"))
                .score
            else if (std.mem.eql(u8, sp, "logit"))
                .logit
            else
                return unsupported("moe.router_bias_space");
        }
        if (intVal(field(moe, "num_expert_groups"))) |g| c.n_group = g;
        if (intVal(field(moe, "num_expert_groups_per_tok"))) |g| c.topk_group = g;
        if (strVal(field(moe, "renorm_strategy"))) |rs| {
            if (!std.mem.eql(u8, rs, "NORMALIZED_SIGMOID")) return unsupported("moe.renorm_strategy other than NORMALIZED_SIGMOID");
            c.norm_topk_prob = true;
        }
    } else if (has_moe) {
        c.num_experts = intVal(field(cfg, "n_routed_experts")) orelse intVal(field(cfg, "num_experts")) orelse return unsupported("n_routed_experts");
        c.num_experts_per_tok = intVal(field(cfg, "num_experts_per_tok")) orelse return unsupported("num_experts_per_tok");
        c.moe_intermediate_size = intVal(field(cfg, "moe_intermediate_size")) orelse return unsupported("moe_intermediate_size");
        c.moe_latent_size = intVal(field(cfg, "moe_latent_size")) orelse return unsupported("moe_latent_size");
        if (intVal(field(cfg, "n_shared_experts"))) |n| c.num_shared_experts = n;
        if (floatVal(field(cfg, "routed_scaling_factor"))) |sc| c.routed_scaling_factor = @floatCast(sc);
        if (boolVal(field(cfg, "use_load_balancing_bias"))) |b| c.use_load_balancing_bias = b;
        if (boolVal(field(cfg, "norm_topk_prob"))) |b| c.norm_topk_prob = b;
        if (strVal(field(cfg, "router_bias_space"))) |sp| {
            c.router_bias_space = if (std.mem.eql(u8, sp, "score"))
                .score
            else if (std.mem.eql(u8, sp, "logit"))
                .logit
            else
                return unsupported("router_bias_space");
        }
        if (intVal(field(cfg, "n_group"))) |g| c.n_group = g;
        if (intVal(field(cfg, "topk_group"))) |g| c.topk_group = g;
    }

    // Bounds checks (config JSON is untrusted).
    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or
        c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.intermediate_size == 0 or c.intermediate_size > 1 << 18 or
        c.num_blocks == 0 or c.num_blocks > max_blocks or
        c.num_attention_heads == 0 or c.num_attention_heads > 512 or c.num_key_value_heads == 0 or
        c.num_attention_heads % c.num_key_value_heads != 0 or
        c.head_dim == 0 or c.head_dim > 512 or
        c.num_residual_streams == 0 or c.num_residual_streams > max_residual_streams or
        !(c.rms_norm_eps > 0) or !(c.dsa_norm_eps > 0) or
        !(c.activation_tanh_clamp_scale > 0) or
        c.wide_residual_max_forget < 0 or c.wide_residual_max_forget > 1)
        return unsupported("dimensions out of range");

    if (c.gdpLayerCount() > 0) {
        if (c.gdp_num_heads == 0 or c.gdp_num_heads > 512 or
            c.gdp_qk_head_dim == 0 or c.gdp_qk_head_dim > 512 or
            c.gdp_v_head_dim == 0 or c.gdp_v_head_dim > 512 or
            c.gdp_conv_kernel < 2 or c.gdp_conv_kernel > 16 or
            c.gdp_num_householder == 0 or c.gdp_num_householder > 8)
            return unsupported("GDP dimensions out of range");
    }
    if (c.dsaLayerCount() > 0) {
        if (c.dsa_topk == 0 or c.dsa_topk > 1 << 20 or c.dsa_index_heads == 0 or c.dsa_index_heads > 128 or
            c.dsa_index_head_dim == 0 or c.dsa_index_head_dim > 512)
            return unsupported("DSA dimensions out of range");
    }
    if (has_moe) {
        if (c.num_experts == 0 or c.num_experts > 4096 or
            c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts or
            c.moe_intermediate_size == 0 or c.moe_intermediate_size > 1 << 18 or
            c.moe_latent_size == 0 or c.moe_latent_size > 1 << 16 or c.num_shared_experts > 64 or
            c.n_group == 0 or c.topk_group == 0 or c.topk_group > c.n_group or
            c.num_experts % c.n_group != 0)
            return unsupported("MoE dimensions out of range");
    }

    // Optional MLX quantization block (for adapted MLX packs; raw Mistral params.json carries qformat_weight instead).
    if (optObj(root, "quantization")) |q| {
        if (intVal(field(q, "bits"))) |bits| if (bits > 0) {
            const mode_str = strVal(field(q, "mode")) orelse "affine";
            const mode = quantMode(mode_str) orelse return unsupported("quantization mode");
            c.quant = .{
                .bits = std.math.cast(u8, bits) orelse return unsupported("quantization bits"),
                .group_size = intVal(field(q, "group_size")) orelse 64,
                .mode = mode,
            };
        };
    }

    // Optional Pixtral vision tower (`vision_encoder`, `multimodal.vision_encoder_args`, or HF `vision_config`).
    const vis_obj: ?std.json.ObjectMap = optObj(root, "vision_encoder") orelse
        optObj(cfg, "vision_encoder") orelse
        (if (optObj(root, "multimodal")) |mm| optObj(mm, "vision_encoder_args") else null) orelse
        optObj(root, "vision_config");
    if (vis_obj) |vo| {
        var v: VisionConfig = .{};
        if (intVal(field(vo, "hidden_size"))) |x| v.hidden_size = x;
        if (intVal(field(vo, "intermediate_size"))) |x| v.intermediate_size = x;
        if (intVal(field(vo, "num_hidden_layers"))) |x| v.num_hidden_layers = x;
        if (intVal(field(vo, "num_attention_heads"))) |x| v.num_attention_heads = x;
        if (intVal(field(vo, "num_channels"))) |x| v.num_channels = x;
        if (intVal(field(vo, "patch_size"))) |x| v.patch_size = x;
        if (intVal(field(vo, "spatial_merge_size") orelse field(root, "spatial_merge_size"))) |x| v.spatial_merge_size = x;
        if (intVal(field(vo, "max_image_size") orelse field(vo, "image_size"))) |x| v.max_image_size = x;
        if (floatVal(field(vo, "rope_theta"))) |x| v.rope_theta = @floatCast(x);
        if (floatVal(field(vo, "rms_norm_eps") orelse field(vo, "norm_eps"))) |x| v.rms_norm_eps = @floatCast(x);
        if (boolVal(field(vo, "add_pre_mm_projector_layer_norm"))) |b| v.add_pre_mm_projector_layer_norm = b;
        if (boolVal(field(vo, "adapter_bias"))) |b| v.adapter_bias = b;
        if (boolVal(field(vo, "projector_gelu_tanh_approximate"))) |b| v.projector_gelu_tanh_approximate = b;
        if (intVal(field(vo, "image_token_id") orelse field(root, "image_token_index") orelse field(root, "image_token_id"))) |x| v.image_token_id = x;
        if (intVal(field(vo, "image_break_token_id") orelse field(root, "image_break_token_id"))) |x| v.image_break_token_id = x;
        if (intVal(field(vo, "image_end_token_id") orelse field(root, "image_end_token_id"))) |x| v.image_end_token_id = x;
        if (strVal(field(vo, "mm_projector_id"))) |pid| {
            if (!std.mem.eql(u8, pid, "patch_merge")) return unsupported("vision_encoder.mm_projector_id other than patch_merge");
        }
        const stride = @as(u64, v.patch_size) * v.spatial_merge_size;
        if (v.hidden_size == 0 or v.hidden_size > 1 << 15 or
            v.intermediate_size == 0 or v.intermediate_size > 1 << 17 or
            v.num_hidden_layers == 0 or v.num_hidden_layers > 128 or
            v.num_attention_heads == 0 or v.hidden_size % v.num_attention_heads != 0 or
            (v.hidden_size / v.num_attention_heads) % 4 != 0 or
            v.num_channels != 3 or v.patch_size == 0 or v.patch_size > 64 or
            v.spatial_merge_size == 0 or v.spatial_merge_size > 8 or
            stride == 0 or v.max_image_size < stride or v.max_image_size > 16384 or
            !(v.rope_theta > 0) or !(v.rms_norm_eps > 0) or
            v.image_token_id == 0 or v.image_token_id >= c.vocab_size or
            v.image_break_token_id >= c.vocab_size or v.image_end_token_id >= c.vocab_size)
            return unsupported("vision_encoder dimensions out of range");
        c.vision = v;
    }

    // Optional MTP (Multi-Token Prediction) speculative decoding head (`mtp` or HF `mtp_config`).
    const mtp_obj: ?std.json.ObjectMap = optObj(cfg, "mtp") orelse optObj(cfg, "mtp_config") orelse optObj(root, "mtp") orelse optObj(root, "mtp_config");
    if (mtp_obj) |mo| {
        var mc: MtpConfig = .{
            .dsa_topk = c.dsa_topk,
            .dsa_index_heads = c.dsa_index_heads,
            .dsa_index_head_dim = c.dsa_index_head_dim,
            .dsa_norm_eps = c.dsa_norm_eps,
        };
        if (intVal(field(mo, "n_layers") orelse field(mo, "num_hidden_layers"))) |nl| mc.n_layers = nl;
        if (intVal(field(mo, "depth") orelse field(mo, "mtp_depth"))) |dp| mc.depth = dp;
        if (strVal(field(mo, "norm_strategy") orelse field(mo, "mtp_norm_strategy"))) |ns| {
            mc.norm_strategy = if (std.mem.eql(u8, ns, "megatron"))
                .megatron
            else if (std.mem.eql(u8, ns, "eagle"))
                .eagle
            else
                return unsupported("mtp.norm_strategy");
        }
        if (boolVal(field(mo, "is_moe"))) |b| mc.is_moe = b;
        if (boolVal(field(mo, "shortcut_moe") orelse field(mo, "latent_moe_shortcut"))) |b| mc.shortcut_moe = b;
        if (optObj(mo, "dsa")) |md| {
            if (intVal(field(md, "topk"))) |k| mc.dsa_topk = k;
            if (intVal(field(md, "n_heads"))) |h| mc.dsa_index_heads = h;
            if (intVal(field(md, "head_dim"))) |d| mc.dsa_index_head_dim = d;
            if (floatVal(field(md, "norm_eps"))) |e| mc.dsa_norm_eps = @floatCast(e);
        }
        if (mc.n_layers != 1 or mc.depth == 0 or mc.depth > 16 or
            mc.dsa_topk == 0 or mc.dsa_index_heads == 0 or mc.dsa_index_heads > 128 or
            mc.dsa_index_head_dim == 0 or mc.dsa_index_head_dim > 512 or !(mc.dsa_norm_eps > 0) or
            (mc.is_moe and !has_moe))
            return unsupported("mtp dimensions out of range");
        c.mtp = mc;
    }

    var p: abi.Parsed = .{
        // Only the draft shortlist uses this width. The trunk re-scores the candidates.
        .mtp_coarse_bits = if (c.mtp != null and c.hidden_size == 3072 and c.vocab_size == 262144) 2 else 0,
        .caps = .{
            .batches_decode = true,
            .batch_pads_kv = false,
            .moe = has_moe,
            .prefix_cache = true,
            .dflash_capture = true,
            .dflash_policy = true,
            .dflash_flat_verify = true,
            .spec_tree = true,
            .head_spec_tree = c.mtp != null,
            .images = c.vision != null,
            .tensor_media = c.vision != null,
            .prompt_last_row = true,
            // Prompt lookup asks the first layer for its states. Without them it replays from before the verify, which
            // a worker cannot follow.
            .tensor_follows_verify = c.blocks[0].mixer == .gdp,
            .tensor_drafts = c.blocks[0].mixer == .gdp,
        },
        .placeholder_ids = .{
            .image = if (c.vision) |v| v.image_token_id else 0,
        },
        .spec = if (c.mtp) |mc| .{
            .mtp_default_depth = @intCast(mc.depth),
            .mtp_layout = .in_checkpoint,
            .head_reads_final_norm = true,
        } else .{},
        .chat = .{
            .thinking_default = .on,
            .reasoning_dialect = .mistral_think,
            .effort_vocab = .mistral,
            .tool_dialect = .mistral_args,
            .sampling_defaults = .{
                .top_p = 1.0,
            },
        },
        .cache = .{
            .ssm_state = .{
                .entries = c.gdpLayerCount(),
                .dtype = .f32,
                .snapshot_policy = .lagged,
                .checkpoint_bytes = c.ssmCheckpointBytes(),
            },
        },
    };

    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_blocks,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .quant = c.quant,
        .act_dtype = .bf16,
        .state_dtype = .f32,
        .model_type = abi.Str.of(model_types[0]),
    };

    // BOS/EOS: config keys if present, else Tekken v15 defaults (1 = <s>, 2 = </s>).
    if (field(cfg, "bos_token_id") orelse field(root, "bos_token_id")) |v| {
        if (intVal(v)) |b| s.bos = b;
    } else if (is_raw) {
        s.bos = 1;
    }
    if (field(cfg, "eos_token_id") orelse field(root, "eos_token_id")) |v| {
        switch (v) {
            .integer => if (intVal(v)) |e| generation.addEos(s, e),
            .array => |arr| for (arr.items) |item| if (intVal(item)) |e| generation.addEos(s, e),
            else => {},
        }
    } else if (is_raw) {
        generation.addEos(s, 2);
    }

    if (!stub) {
        generation.apply(dir, s);
        // Recommended NemoChonk sampling defaults when pack ships no generation_config.json.
        if (std.math.isNan(s.gen.temperature)) s.gen.temperature = 1.0;
        if (std.math.isNan(s.gen.top_p)) s.gen.top_p = 1.0;
        if (std.math.isNan(s.gen.min_p)) s.gen.min_p = 0.005;
    }

    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "nemochonk: out of memory");
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

pub fn checkTensor(c: *const Config, size: u32) !void {
    if (size < 2 or size > 8) return error.DistBadWorldSize;
    if (c.tie_word_embeddings) return error.DistTiedHeadUnsupported;
    if (c.quant.bits != 0) return error.DistQuantUnsupported;
    if (c.vocab_size % size != 0) return error.DistShardUneven;
    for (c.blocks[0..c.num_blocks]) |block| {
        if (block.mixer == .dsa and c.num_key_value_heads != 1) return error.DistNeedsMqa;
        const heads = if (block.mixer == .gdp) c.gdp_num_heads else c.num_attention_heads;
        if (heads % size != 0) return error.DistShardUneven;
        const width = switch (block.ffn) {
            .none => continue,
            .dense => c.intermediate_size,
            .moe => c.moe_intermediate_size,
        };
        if (width % size != 0) return error.DistShardUneven;
    }
}

/// A tensor rank loads its part of the MTP head. The host clears the layout where the group runs no head steps.
pub fn rankHead(p: *const abi.Parsed) bool {
    return p.caps.tensor_drafts and p.spec.mtp_layout != .none;
}

pub fn supportsTensor(p: *const abi.Parsed, size: u32) callconv(.c) bool {
    checkTensor(of(p), size) catch return false;
    return true;
}

/// Per-block cache layout: GDP layers keep recurrent state (`.linear`); DSA layers cache `[K, k_idx]` in `k`
/// (`k_dim = head_dim + index_head_dim` when `.full`, else `head_dim`) and `V` in `v` (`v_dim = head_dim`), NoPE.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_blocks, cap);
    for (out[0..n], first..) |*l, li| {
        const blk = c.blocks[li];
        l.* = switch (blk.mixer) {
            .gdp => .{ .kind = .linear },
            .dsa => .{
                .kind = .full,
                .nope = true,
                .kv_heads = c.num_key_value_heads,
                .k_dim = c.head_dim + if (blk.dsa_sharing == .full) c.dsa_index_head_dim else 0,
                .v_dim = c.head_dim,
            },
        };
    }
    return n;
}

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = of(p);
    out.* = .{
        .kv_per_token = c.kvPerTokenBytes(),
        .ssm_checkpoint = c.ssmCheckpointBytes(),
    };
}

// ── tests ──

const testing = std.testing;
const fixture = sdk.fixture;

fn parseJson(json: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "params.json", .bytes = json }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(json), .{}, null, stub, out);
}

test "nemochonk config: sizes past what the forward can cast to c_int are refused, not loaded" {
    const raw = @embedFile("../../fixtures/model-configs/nemochonk.json");
    for ([_][2][]const u8{
        .{ "\"topk\": 2048", "\"topk\": 3000000000" },
        .{ "\"expert_latent_dim\": 768", "\"expert_latent_dim\": 3000000000" },
        .{ "\"num_shared_experts\": 1", "\"num_shared_experts\": 3000000000" },
    }) |r| {
        const bad = try std.mem.replaceOwned(u8, testing.allocator, raw, r[0], r[1]);
        defer testing.allocator.free(bad);
        try testing.expect(!std.mem.eql(u8, bad, raw));
        var p: abi.Parsed = .{};
        try testing.expect(!parseJson(bad, false, &p).isOk());
    }
}

test "nemochonk config: a tensor group follows a verify only where the first layer files its states" {
    const raw = @embedFile("../../fixtures/model-configs/nemochonk.json");
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(raw, false, &p).isOk());
    try testing.expect(p.caps.tensor_follows_verify);
    const pattern = try std.mem.replaceOwned(u8, testing.allocator, raw, "\"M-M-M*EM", "\"*-M-M*EM");
    defer testing.allocator.free(pattern);
    const dsa_first = try std.mem.replaceOwned(u8, testing.allocator, pattern, "\"sharing\": \"off,", "\"sharing\": \"full,");
    defer testing.allocator.free(dsa_first);
    p = .{};
    try testing.expect(parseJson(dsa_first, false, &p).isOk());
    try testing.expect(of(&p).blocks[0].mixer == .dsa and !p.caps.tensor_follows_verify);
}

test "nemochonk config: real Nano 95B-A7B params.json parses all 72 sublayers into 40 blocks" {
    const raw = @embedFile("../../fixtures/model-configs/nemochonk.json");
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "params.json", .bytes = raw }} };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_type, claims(.of("mistral_large5"), .of(raw), &dir));
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(""), .of(raw), &dir));

    var p: abi.Parsed = .{};
    try testing.expect(parseJson(raw, false, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 40), c.num_blocks);
    try testing.expectEqual(@as(u32, 72), c.num_sublayers);
    try testing.expectEqual(@as(u32, 32), c.gdpLayerCount());
    try testing.expectEqual(@as(u32, 8), c.dsaLayerCount());
    try testing.expectEqual(@as(u32, 3072), c.hidden_size);
    try testing.expectEqual(@as(u32, 512), c.num_experts);
    try testing.expectEqual(@as(u32, 10), c.num_experts_per_tok);
    try testing.expectEqual(RouterBiasSpace.score, c.router_bias_space);
    try testing.expect(!c.residual_in_fp32);
    try testing.expect(c.unemb_logits_in_fp32);
    try testing.expectEqual(@as(?f32, null), c.gdp_decay_lower_bound);
    try testing.expectEqual(@as(i64, 1), p.shell.bos);
    try testing.expectEqualSlices(u32, &.{2}, p.shell.eos[0..p.shell.eos_count]);
    try testing.expectEqual(abi.ReasoningDialect.mistral_think, p.chat.reasoning_dialect);
    try testing.expectEqual(abi.ToolDialect.mistral_args, p.chat.tool_dialect);
    try testing.expectEqual(abi.EffortVocab.mistral, p.chat.effort_vocab);
    try testing.expectEqual(@as(f32, 0.005), p.shell.gen.min_p);

    try testing.expect(p.caps.images and p.caps.tensor_media);
    try testing.expect(p.caps.prompt_last_row);
    try testing.expectEqual(@as(u32, 10), p.placeholder_ids.image);
    const v = c.vision.?;
    try testing.expectEqual(@as(u32, 2048), v.hidden_size);
    try testing.expectEqual(@as(u32, 30), v.num_hidden_layers);
    try testing.expectEqual(@as(u32, 14), v.patch_size);
    try testing.expectEqual(@as(u32, 2), v.spatial_merge_size);
    try testing.expectEqual(@as(u32, 1540), v.max_image_size);
    try testing.expectEqual(@as(u32, 12), v.image_break_token_id);
    try testing.expectEqual(@as(u32, 13), v.image_end_token_id);
    try testing.expectEqual(abi.MtpLayout.in_checkpoint, p.spec.mtp_layout);
    try testing.expectEqual(@as(u8, 2), p.mtpCoarseBitsOf());
    try testing.expectEqual(@as(u8, 3), p.spec.mtp_default_depth);
    try testing.expect(p.spec.head_reads_final_norm);
    const mc = c.mtp.?;
    try testing.expectEqual(MtpNormStrategy.megatron, mc.norm_strategy);
    try testing.expect(mc.is_moe and mc.shortcut_moe);
    try testing.expectEqual(@as(u32, 2048), mc.dsa_topk);

    // Block 0: M- (sublayers 0, 1); Block 2: M (sublayer 4, ffn=none); Block 3: *E (sublayers 5, 6, dsa=full)
    try testing.expectEqual(MixerKind.gdp, c.blocks[0].mixer);
    try testing.expectEqual(FfnKind.dense, c.blocks[0].ffn);
    try testing.expectEqual(@as(?u32, 1), c.blocks[0].ffn_sublayer);
    try testing.expectEqual(MixerKind.gdp, c.blocks[2].mixer);
    try testing.expectEqual(FfnKind.none, c.blocks[2].ffn);
    try testing.expectEqual(MixerKind.dsa, c.blocks[3].mixer);
    try testing.expectEqual(FfnKind.moe, c.blocks[3].ffn);
    try testing.expectEqual(DsaSharing.full, c.blocks[3].dsa_sharing);

    var lay: [max_blocks]abi.LayerCache = undefined;
    const nl = layout(&p, null, &lay, max_blocks);
    try testing.expectEqual(@as(u32, 40), nl);
    try testing.expectEqual(abi.LayerKind.linear, lay[0].kind);
    try testing.expectEqual(abi.LayerKind.full, lay[3].kind);
    try testing.expect(lay[3].nope);
    try testing.expectEqual(@as(u32, 384), lay[3].k_dim);
    try testing.expectEqual(@as(u32, 256), lay[3].v_dim);
}

const flash_ok =
    \\{"model_type":"pixtral","text_config":{"model_type":"mistral_large5","hidden_size":5632,"intermediate_size":22528,
    \\"vocab_size":262144,"num_attention_heads":32,"num_key_value_heads":1,"head_dim":256,"rms_norm_eps":1e-5,
    \\"max_position_embeddings":1048576,"residual_in_fp32":true,"head_dtype":"float32","num_residual_streams":3,
    \\"wide_residual_max_forget":0.1,"activation_tanh_clamp_scale":16.0,"hybrid_layer_pattern":"M-M*E*E",
    \\"linear_num_key_heads":40,"linear_num_value_heads":40,"linear_key_head_dim":128,"linear_value_head_dim":64,
    \\"linear_conv_kernel_dim":4,"linear_num_householder":3,"linear_decay_lower_bound":-20.0,
    \\"index_topk":2048,"index_n_heads":8,"index_head_dim":128,"indexer_norm_eps":1e-6,"index_topk_pattern":"DDFS",
    \\"n_routed_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":7168,"moe_latent_size":1536,
    \\"n_shared_experts":1,"routed_scaling_factor":3.16,"router_bias_space":"logit","use_load_balancing_bias":true}}
;

test "nemochonk config: an oQ pack's mtp_config inside text_config declares its head" {
    const with_head = try std.mem.replaceOwned(u8, testing.allocator, flash_ok, "\"use_load_balancing_bias\":true}}", "\"use_load_balancing_bias\":true," ++
        "\"mtp_config\":{\"n_layers\":1,\"depth\":3,\"norm_strategy\":\"megatron\",\"is_moe\":true,\"dsa\":{\"topk\":2048,\"n_heads\":8,\"head_dim\":128}}}}");
    defer testing.allocator.free(with_head);
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(with_head, true, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).mtp != null);
    try testing.expectEqual(abi.MtpLayout.in_checkpoint, p.spec.mtp_layout);
    try testing.expectEqual(@as(u8, 3), p.spec.mtp_default_depth);
}

test "nemochonk config: Flash 422B-A24B options (residual_in_fp32, logit bias space, decay_lower_bound) and HF pixtral wrapper" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = flash_ok }} };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_marker, claims(.of("pixtral"), .of(flash_ok), &dir));

    var p: abi.Parsed = .{};
    try testing.expect(parseJson(flash_ok, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(!p.caps.images and !p.caps.tensor_media);
    try testing.expect(c.vision == null);
    try testing.expect(c.mtp == null);
    try testing.expectEqual(abi.MtpLayout.none, p.spec.mtp_layout);
    try testing.expect(c.residual_in_fp32);
    try testing.expect(c.unemb_logits_in_fp32);
    try testing.expectEqual(RouterBiasSpace.logit, c.router_bias_space);
    try testing.expectEqual(@as(?f32, -20.0), c.gdp_decay_lower_bound);
    try testing.expectEqual(DsaSharing.full, c.blocks[2].dsa_sharing);
    try testing.expectEqual(DsaSharing.shared, c.blocks[3].dsa_sharing);
    var lay: [max_blocks]abi.LayerCache = undefined;
    _ = layout(&p, null, &lay, max_blocks);
    try testing.expectEqual(@as(u32, 384), lay[2].k_dim);
    try testing.expectEqual(@as(u32, 256), lay[3].k_dim);
}
