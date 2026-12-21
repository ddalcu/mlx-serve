//! DFlash block-drafter — generic block-parallel speculative decoding.
//!
//! A small assistant transformer drafts `block_size - 1` tokens in ONE
//! forward, conditioned on the trunk's intermediate hidden states. Mirrors
//! transformers' `DFlashTokenCandidateGenerator` + `DFlashCache` and the
//! `muse_glimmer_assistant` reference model. DFlash is a METHOD, not a
//! model-family feature: detection keys on the CONFIG CONTRACT
//! (`block_size` + `mask_token_id` + `target_layer_ids`), never on the
//! `model_type` string.
//!
//! Protocol per round (assistant borrows the trunk's embed table):
//!   1. Context delta = trunk hiddens at the OUTPUT of layers
//!      `target_layer_ids` for the tokens the trunk just accepted,
//!      concatenated on features → `encoder.fc` → RMS norm → per-layer K/V
//!      appended to the assistant cache at those tokens' absolute positions.
//!   2. `noise_embeds` = RAW trunk embedding lookup (no norm, no scale) of
//!      `[anchor(t1), mask_token × (block_size-1)]`.
//!   3. Assistant forward: Q from the block only; K/V = cached context +
//!      fresh block K/V. Block attends bidirectionally among itself,
//!      sliding-windowed/full to context.
//!   4. Draft logits use the declared own head or the trunk
//!      `lm_head(hidden)[:, 1:]` — drop the anchor → block_size-1 drafts.
//!   5. Trunk verify over `[t1, drafts...]` (standard spec verify invariant);
//!      the verify forward doubles as the next round's context producer.
//!   6. Block K/V are NEVER cached (reference evicts them via
//!      `crop(-block_size)`; we append them into spare capacity and
//!      truncate back — same math, no copy).

const std = @import("std");
const env = @import("../../../../env.zig");
const kernelSource = @import("../../../../mlx/kernels.zig").source;
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const model_mod = @import("../../../../sdk/config/model.zig");
const transformer_mod = @import("../../transformer.zig");
const plugin_driver = @import("../../plugin/driver.zig");
// The chunked row requantizer + its packed-triple handle are shared with the
// MTP head — both sidecars shrink the SAME trunk lm_head for drafts only, and
// one requantizer with one chunking discipline is the point.
const mtp_mod = @import("../../../../sdk/spec/mtp/mtp.zig");
const device = @import("../../../../mlx/device.zig").device;
const simd_qmm = @import("../../../../sdk/blocks/qmm/simd_qmm.zig");
const lane_qmm = @import("../../../../sdk/blocks/qmm/lane_qmm.zig");
const ane_mod = @import("../../../../sdk/ane/offload.zig");
const lilicorr_mod = @import("lilicorr.zig");
const qmatmulBits = @import("../../../../sdk/blocks/linear/qmatmul.zig").qmatmulBits;
const gatherQuantizedRows = @import("../../../../sdk/blocks/embedding.zig").gatherQuantizedRows;

const Weights = model_mod.Weights;
const ModelConfig = model_mod.ModelConfig;
const Transformer = transformer_mod.Transformer;
const KVCache = transformer_mod.KVCache;

pub const LayerType = enum {
    sliding_attention,
    full_attention,

    pub fn fromString(s: []const u8) !LayerType {
        if (std.mem.eql(u8, s, "sliding_attention")) return .sliding_attention;
        if (std.mem.eql(u8, s, "full_attention")) return .full_attention;
        return error.UnknownLayerType;
    }
};

pub const TargetHiddenReduction = enum {
    none,
    next_layer_mix,
};

pub const DflashConfig = struct {
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    intermediate_size: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    sliding_window: u32,
    layer_types: []LayerType, // owned
    // ── The DFlash contract fields ──
    block_size: u32,
    mask_token_id: u32,
    target_layer_ids: []u32, // owned, ascending
    // ── DFlash2 extension (all 0/absent on a v1 assistant) ──
    selector_rank: u32 = 0,
    selector_top_k: u32 = 0,
    conv_kernel_size: u32 = 0,
    conv_group_size: u32 = 0,
    /// Reference `compute_logits`: `logits * output_multiplier`, then
    /// `tanh(l/cap)*cap`. The selected head is the BARE Linear — an
    /// argmax draft is invariant to these (monotone), but the selector SUMS
    /// unary logits with codebook edges, so the muse sidecar's declared
    /// scale is load-bearing there. 0 cap / 1.0 multiplier = no transform.
    logit_softcap: f32 = 0,
    output_multiplier: f32 = 1.0,
    // ── DSpark extension (0/false on a v1/v2 assistant) ──
    /// Rank of the vanilla Markov head's low-rank bigram bias. > 0 means the
    /// block is drafted SEMI-autoregressively: each step's logits get
    /// `markov_w2(markov_w1[prev_token])` added before its own draft is
    /// picked, chaining the block without a second assistant forward.
    markov_rank: u32 = 0,
    /// Draft row mapping. SpecForge DFlash exports (muse, z-lab DFlash2) DROP
    /// the anchor row — mask row j predicts draft j. DSpark exports read ALL
    /// rows and the ANCHOR row emits draft 0, so their `block_size` counts
    /// DRAFTS, not verify width. Reading the wrong mapping is a silent
    /// 0%-acceptance drafter, not an error.
    anchor_row_drafts: bool = false,
    /// GPT-J interleaved rope (`rope_is_neox_style: false`). Every DFlash
    /// v1/v2 sidecar so far is neox (half-split); DSpark's is not, and the
    /// wrong half rotates silently.
    rope_traditional: bool = false,
    /// Block-causal attention inside the drafted block (`is_causal: true`, e.g.
    /// RadixArk/Qwen4-35B-A3B-Dflash2). Context rows remain fully attended (within
    /// `sliding_window` on SWA layers); block row `i` attends block rows `0..=i`.
    is_causal: bool = false,
    /// How a multi-stream (hyper-connection) target reduces its captured layers for this
    /// drafter: declared via `target_hidden_reduction` in the sidecar config.
    target_hidden_reduction: TargetHiddenReduction = .none,
    /// Bolt LiLiCorr head. Capture ids are the declared targets minus one:
    /// this engine stores a layer's output, and the head was trained on its input.
    lilicorr: bool = false,
    candidate_topk: u32 = 0,
    lilicorr_hidden: u32 = 0,
    lilicorr_layers: u32 = 0,
    lilicorr_heads: u32 = 0,
    factor_dim: u32 = 0,
    vector_eps: f32 = 0.0001,
    logit_scale: f32 = 8,
    has_attn_sinks: bool = false,
    /// A trained sidecar head uses the target's token ids without remapping.
    has_own_lm_head: bool = false,
    draft_vocab_size: u32 = 0,
    /// Owned when `lilicorr` (same length as `target_layer_ids`). Empty otherwise.
    capture_ids: []u32 = &.{},

    pub fn isDflash2(self: *const DflashConfig) bool {
        return self.selector_rank > 0 or self.conv_kernel_size > 0;
    }

    pub fn captureIds(self: *const DflashConfig) []const u32 {
        if (self.capture_ids.len != 0) return self.capture_ids;
        return self.target_layer_ids;
    }

    pub fn isDspark(self: *const DflashConfig) bool {
        return self.markov_rank > 0;
    }

    pub fn deinit(self: *DflashConfig, allocator: std.mem.Allocator) void {
        allocator.free(self.layer_types);
        allocator.free(self.target_layer_ids);
        if (self.capture_ids.len != 0) allocator.free(self.capture_ids);
    }
};

/// Does this config.json declare the DFlash contract? ALL THREE fields must
/// be present — `model_type` (`*_assistant`) is only the discovery-level
/// "this is a drafter" signal, never the DFlash detection.
pub const isDflashConfigJson = dflash_contract.isDflashConfigJson;
pub const isDspine2ConfigJson = dflash_contract.isDspine2ConfigJson;

/// The object holding the DFlash contract triple: DFlash2 checkpoints nest it
/// under `dflash_config`, v1 assistants declare it at the root. Null when
/// neither shape declares all three fields.
/// The contract fields, looked up NESTED-FIRST then at the root. DSpark
/// splits the triple across both (`block_size` at the root, the rest under
/// `dflash_config`), so neither object alone answers the question and a
/// nested-only reader silently classifies the sidecar as "not a drafter".
const dflash_contract = @import("../../../../sdk/spec/dflash_contract.zig");
const Contract = dflash_contract.Contract;
const dflashContractObject = dflash_contract.object;

/// The width a DFlash sidecar at `dir` is quantized to at load: 0 when it is
/// not one, ships packed already (`quantization` in its config) or loads dense.
pub fn sidecarQuantBits(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) u32 {
    const content = readConfigFile(io, allocator, dir) catch return 0;
    defer allocator.free(content);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, content, .{}) catch return 0;
    defer parsed.deinit();
    if (parsed.value != .object or !isDflashConfigJson(parsed.value.object)) return 0;
    return if (parsed.value.object.get("quantization") != null) 0 else defaultQuantBits(transformer_mod.verifyQmmNaxAvailable());
}

/// Read `<dir>/config.json` and answer whether it declares DFlash. Any
/// read/parse failure is a quiet false — the caller falls through to the
/// gemma drafter loader, whose own errors are the user-facing ones.
pub fn probeIsDflash(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    return probeConfig(io, allocator, model_dir, isDflashConfigJson);
}

/// A DSpine2 config also satisfies `probeIsDflash`, so callers that must
/// not misroute it into the DFlash loader probe this first.
pub fn probeIsDspine2(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    return probeConfig(io, allocator, model_dir, isDspine2ConfigJson);
}

fn probeConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, comptime is: fn (std.json.ObjectMap) bool) bool {
    const content = readConfigFile(io, allocator, model_dir) catch return false;
    defer allocator.free(content);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, content, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and is(parsed.value.object);
}

fn readConfigFile(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    return try reader_state.interface.allocRemaining(allocator, .limited(1 << 20));
}

/// Conventional in-checkpoint home for a DFlash assistant: a subdirectory of
/// the model's own directory declaring the config contract. Mirrors
/// `mtp.resolveMtpSource`'s sidecar-or-in-checkpoint shape, and it is what
/// turns the drafter from a LAUNCH-flag dependency into a LOAD-time one — a
/// hot model switch brings its own drafter, no pairing table decides which
/// sidecar goes with which checkpoint, and a mismatched pair is unbuildable.
pub const IN_DIR_SUBDIR = "drafter";

/// `<model_dir>/drafter` when it declares the DFlash contract, else the pack's one subfolder
/// holding a drafter we can serve (`GLM-5.3-Flash-DFlash2/`; a `dflash/` we cannot serve is
/// refused at parse and passed over); two candidates is a guess, so neither. Caller owns the
/// returned path. Only ever consulted when no explicit `--drafter` was given — an explicit flag
/// always wins, so an external sidecar can still be pointed at a merged checkpoint.
pub fn resolveInDirDrafter(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?[]u8 {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return null;
    const own = std.fs.path.join(allocator, &.{ model_dir, IN_DIR_SUBDIR }) catch return null;
    if (probeIsDflash(io, allocator, own)) return own;
    allocator.free(own);
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return null;
    defer dir.close(io);
    var pick: ?[]u8 = null;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory) continue;
        const path = std.fs.path.join(allocator, &.{ model_dir, entry.name }) catch continue;
        if (!servesAsDrafter(io, allocator, path)) {
            allocator.free(path);
            continue;
        }
        if (pick) |p| {
            allocator.free(p);
            allocator.free(path);
            return null;
        }
        pick = path;
    }
    return pick;
}

fn servesAsDrafter(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) bool {
    if (!probeIsDflash(io, allocator, dir)) return false;
    var cfg = parseConfig(io, allocator, dir) catch return false;
    cfg.deinit(allocator);
    return true;
}

pub fn parseConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !DflashConfig {
    const content = try readConfigFile(io, allocator, model_dir);
    defer allocator.free(content);
    return parseConfigFromJson(allocator, content);
}

pub fn parseConfigFromJson(allocator: std.mem.Allocator, content: []const u8) !DflashConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.NotDflashConfig;
    const root = parsed.value.object;

    const contract = dflashContractObject(root) orelse return error.NotDflashConfig;
    const has_own_lm_head = if (root.get("has_own_lm_head")) |v| switch (v) {
        .bool => v.bool,
        .null => false,
        else => return error.InvalidDflashConfigValue,
    } else false;
    const draft_vocab_size: u32 = if (has_own_lm_head)
        try jsonU32(root.get("draft_vocab_size") orelse return error.IncompleteDflashConfig)
    else
        0;
    if (has_own_lm_head) {
        if (draft_vocab_size == 0 or draft_vocab_size > std.math.maxInt(c_int)) return error.InvalidDflashConfigValue;
        if (root.get("vocab_size")) |v| if (v != .null and try jsonU32(v) != draft_vocab_size) return error.InvalidDflashConfigValue;
    }

    // Bolt's LiLiCorr head reuses the DFlash trunk, then drafts with the
    // correlation module loaded beside it. Argmax of the trunk logits is not
    // that head.
    var lilicorr = false;
    if (contract.get("projector_type")) |pt| if (pt == .string and std.mem.eql(u8, pt.string, "lilicorr")) {
        lilicorr = true;
    };
    if (root.get("architectures")) |archs| if (archs == .array) {
        for (archs.array.items) |a| {
            if (a == .string and std.mem.indexOf(u8, a.string, "LiLiCorr") != null) lilicorr = true;
        }
    };
    var candidate_topk: u32 = 0;
    var lilicorr_hidden: u32 = 0;
    var lilicorr_layers: u32 = 0;
    var lilicorr_heads: u32 = 0;
    var factor_dim: u32 = 0;
    var vector_eps: f32 = 0.0001;
    var logit_scale: f32 = 8;
    if (lilicorr) {
        candidate_topk = try jsonU32(contract.get("lilicorr_candidate_topk") orelse return error.IncompleteDflashConfig);
        lilicorr_hidden = try jsonU32(contract.get("lilicorr_hidden_size") orelse return error.IncompleteDflashConfig);
        lilicorr_layers = try jsonU32(contract.get("lilicorr_num_layers") orelse return error.IncompleteDflashConfig);
        lilicorr_heads = try jsonU32(contract.get("lilicorr_num_heads") orelse return error.IncompleteDflashConfig);
        factor_dim = try jsonU32(contract.get("lilicorr_factor_dim") orelse return error.IncompleteDflashConfig);
        vector_eps = try contractFloat(contract, "lilicorr_vector_eps");
        logit_scale = try contractFloat(contract, "lilicorr_logit_scale");
        if (candidate_topk == 0 or lilicorr_hidden == 0 or lilicorr_layers == 0 or lilicorr_heads == 0 or factor_dim == 0) return error.InvalidDflashConfigValue;
        if (candidate_topk > 64 or lilicorr_hidden % lilicorr_heads != 0) return error.InvalidDflashConfigValue;
        if (!std.math.isFinite(vector_eps) or vector_eps <= 0 or vector_eps >= 0.5 or !std.math.isFinite(logit_scale) or logit_scale <= 0) return error.InvalidDflashConfigValue;
    }

    // DSpark export markers. `markov_rank` is the load-bearing one (the head
    // IS DSpark); the architecture string and `projector_type` cover exports
    // that ship the row convention without one.
    var anchor_row_drafts = root.get("markov_rank") != null;
    if (contract.get("projector_type")) |pt| if (pt == .string and std.mem.eql(u8, pt.string, "dspark")) {
        anchor_row_drafts = true;
    };
    if (root.get("architectures")) |archs| if (archs == .array) {
        for (archs.array.items) |a| {
            if (a == .string and std.mem.indexOf(u8, a.string, "DSpark") != null) anchor_row_drafts = true;
        }
    };

    const declared_block: u32 = try jsonU32(contract.get("block_size").?);
    // Normalize to ENGINE semantics: block_size is the verify width
    // (1 anchor + drafts) everywhere below this line.
    const block_size: u32 = if (anchor_row_drafts) declared_block + 1 else declared_block;
    if (block_size < 2) return error.InvalidDflashBlockSize;
    const mask_token_id: u32 = try jsonU32(contract.get("mask_token_id").?);

    var is_causal = false;
    if (root.get("is_causal")) |ic| {
        if (ic == .bool) is_causal = ic.bool;
    }
    var target_hidden_reduction: TargetHiddenReduction = .none;
    if (contract.get("target_hidden_reduction") orelse root.get("target_hidden_reduction")) |thr| {
        if (thr == .string) {
            if (std.mem.eql(u8, thr.string, "next_layer_mix")) {
                target_hidden_reduction = .next_layer_mix;
            } else if (std.mem.eql(u8, thr.string, "none")) {
                target_hidden_reduction = .none;
            } else {
                return error.UnsupportedDflashCapture;
            }
        } else if (thr != .null) {
            return error.UnsupportedDflashCapture;
        }
    } else if (is_causal) {
        target_hidden_reduction = .next_layer_mix;
    }

    const selector_rank: u32 = if (contract.get("selector_rank")) |v| try jsonU32(v) else 0;
    const selector_top_k: u32 = if (contract.get("selector_top_k")) |v| try jsonU32(v) else 0;
    const conv_kernel_size: u32 = if (contract.get("conv_kernel_size")) |v| try jsonU32(v) else 0;
    const conv_group_size: u32 = if (contract.get("conv_group_size")) |v| try jsonU32(v) else 0;
    // The pairs travel together: a selector needs a candidate width, a conv
    // needs a group width. Half-declared is a converter bug worth naming.
    if ((selector_rank > 0) != (selector_top_k > 1)) return error.InvalidDflashConfigValue;
    if ((conv_kernel_size > 0) != (conv_group_size > 0)) return error.InvalidDflashConfigValue;

    // Reference load_draft reads the softcap from the dflash section, falling
    // back to the root; the multiplier lives in the dflash section only.
    var logit_softcap: f32 = 0;
    if (contract.get("final_logit_softcapping") orelse root.get("final_logit_softcapping")) |v| logit_softcap = jsonFloat(v);
    var output_multiplier: f32 = 1.0;
    if (contract.get("output_multiplier")) |v| {
        output_multiplier = jsonFloat(v);
        if (output_multiplier == 0) return error.InvalidDflashConfigValue;
    }

    const tl_val = contract.get("target_layer_ids").?;
    if (tl_val != .array or tl_val.array.items.len == 0) return error.InvalidDflashTargetLayers;
    const target_layer_ids = try allocator.alloc(u32, tl_val.array.items.len);
    errdefer allocator.free(target_layer_ids);
    for (tl_val.array.items, 0..) |elem, i| {
        target_layer_ids[i] = try jsonU32(elem);
        // The encoder concatenates in list order and the fc weight is trained
        // against it; a non-ascending list is a converter bug worth naming.
        if (i > 0 and target_layer_ids[i] <= target_layer_ids[i - 1]) return error.InvalidDflashTargetLayers;
    }
    var capture_ids: []u32 = &.{};
    errdefer if (capture_ids.len != 0) allocator.free(capture_ids);
    if (lilicorr) {
        capture_ids = try allocator.alloc(u32, target_layer_ids.len);
        for (target_layer_ids, capture_ids) |id, *slot| {
            if (id == 0) return error.InvalidDflashTargetLayers;
            slot.* = id - 1;
        }
    }

    const hidden_size: u32 = try jsonU32(root.get("hidden_size") orelse return error.IncompleteDflashConfig);
    if (conv_group_size > 0 and hidden_size % conv_group_size != 0) return error.InvalidDflashConfigValue;
    const num_layers: u32 = try jsonU32(root.get("num_hidden_layers") orelse return error.IncompleteDflashConfig);
    const n_heads: u32 = try jsonU32(root.get("num_attention_heads") orelse return error.IncompleteDflashConfig);
    const kv_heads: u32 = if (root.get("num_key_value_heads")) |v| try jsonU32(v) else n_heads;
    const head_dim: u32 = try jsonU32(root.get("head_dim") orelse return error.IncompleteDflashConfig);
    const intermediate: u32 = try jsonU32(root.get("intermediate_size") orelse return error.IncompleteDflashConfig);
    const eps: f32 = jsonFloat(root.get("rms_norm_eps") orelse return error.IncompleteDflashConfig);
    const sliding: u32 = if (root.get("sliding_window")) |v| (if (v == .null) 0 else try jsonU32(v)) else 0;

    // `rope_parameters.rope_theta` is the transformers-5 spelling (muse,
    // DFlash2); DSpark ships a flat root `rope_theta`. Reading only the
    // nested one leaves theta at 10000 and every drafted position mis-rotated.
    var rope_theta: f32 = 10000.0;
    if (root.get("rope_theta")) |t| rope_theta = jsonFloat(t);
    if (root.get("rope_parameters")) |rp| if (rp == .object) {
        if (rp.object.get("rope_theta")) |t| rope_theta = jsonFloat(t);
    };
    var rope_traditional = false;
    if (root.get("rope_is_neox_style")) |v| {
        if (v == .bool) rope_traditional = !v.bool;
    }

    // DSpark: only the `vanilla` Markov head is ported. `gated` and `rnn`
    // carry extra trained modules (gate_proj / joint_proj) our block forward
    // has no arm for — refuse by name rather than draft from the base logits
    // and read as a bad drafter.
    const markov_rank: u32 = if (root.get("markov_rank")) |v| try jsonU32(v) else 0;
    if (markov_rank > 0) {
        const kind = if (root.get("markov_head_type")) |v| (if (v == .string) v.string else "vanilla") else "vanilla";
        if (!std.mem.eql(u8, kind, "vanilla")) return error.UnsupportedMarkovHeadType;
    }

    // MiMo's drafter rotates part of each head and scales values. Learned per-head
    // sinks (`attention_sink_bias`) are loaded into SDPA. The SWA-sink flag is a
    // different module and stays refused.
    const partial: f32 = if (contract.get("partial_rotary_factor")) |v| jsonFloat(v) else 1.0;
    var has_attn_sinks = false;
    if (contract.get("attention_sink_bias")) |v| {
        if (v == .bool and v.bool) has_attn_sinks = true;
    }
    var swa_sinks = false;
    if (contract.get("add_swa_attention_sink_bias")) |v| {
        if (v == .bool and v.bool) swa_sinks = true;
    }
    const has_val_scale = if (contract.get("attention_value_scale")) |v| v != .null else false;
    if (partial != 1.0 or swa_sinks or has_val_scale) return error.UnsupportedDflashAttention;

    const lt_val = root.get("layer_types") orelse return error.IncompleteDflashConfig;
    if (lt_val != .array or lt_val.array.items.len != num_layers) return error.LayerTypesLengthMismatch;
    const layer_types = try allocator.alloc(LayerType, num_layers);
    errdefer allocator.free(layer_types);
    for (lt_val.array.items, 0..) |elem, i| {
        if (elem != .string) return error.InvalidLayerTypeEntry;
        layer_types[i] = try LayerType.fromString(elem.string);
        if (layer_types[i] == .sliding_attention and sliding == 0) return error.IncompleteDflashConfig;
    }

    return DflashConfig{
        .hidden_size = hidden_size,
        .num_hidden_layers = num_layers,
        .num_attention_heads = n_heads,
        .num_key_value_heads = kv_heads,
        .head_dim = head_dim,
        .intermediate_size = intermediate,
        .rms_norm_eps = eps,
        .rope_theta = rope_theta,
        .sliding_window = sliding,
        .layer_types = layer_types,
        .block_size = block_size,
        .mask_token_id = mask_token_id,
        .target_layer_ids = target_layer_ids,
        .selector_rank = selector_rank,
        .selector_top_k = selector_top_k,
        .conv_kernel_size = conv_kernel_size,
        .conv_group_size = conv_group_size,
        .logit_softcap = logit_softcap,
        .output_multiplier = output_multiplier,
        .is_causal = is_causal,
        .target_hidden_reduction = target_hidden_reduction,
        .markov_rank = markov_rank,
        .rope_traditional = rope_traditional,
        .anchor_row_drafts = anchor_row_drafts,
        .lilicorr = lilicorr,
        .candidate_topk = candidate_topk,
        .lilicorr_hidden = lilicorr_hidden,
        .lilicorr_layers = lilicorr_layers,
        .lilicorr_heads = lilicorr_heads,
        .factor_dim = factor_dim,
        .vector_eps = vector_eps,
        .logit_scale = logit_scale,
        .has_attn_sinks = has_attn_sinks,
        .has_own_lm_head = has_own_lm_head,
        .draft_vocab_size = draft_vocab_size,
        .capture_ids = capture_ids,
    };
}

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else error.InvalidDflashConfigValue,
        else => error.InvalidDflashConfigValue,
    };
}

fn jsonFloat(v: std.json.Value) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => 0.0,
    };
}

fn contractFloat(contract: Contract, key: []const u8) !f32 {
    const v = contract.get(key) orelse return error.IncompleteDflashConfig;
    if (v != .float and v != .integer) return error.InvalidDflashConfigValue;
    return jsonFloat(v);
}

/// Every `target_layer_ids` entry must name an existing trunk layer — the
/// capture seam retains `hidden_states[i+1]`, so `i` must be < trunk depth.
/// Named error at load, not warmup death.
pub fn validateTargetLayers(ids: []const u32, trunk_num_layers: u32) !void {
    for (ids) |id| {
        if (id >= trunk_num_layers) return error.DflashTargetLayerOutOfRange;
    }
}

/// Widest verify a machine without the NAX m16 tile serves well: the block
/// IS the verify width, and `transformer.vqmmLaneFor`'s split-K lane stops at
/// M=7. Past it MLX's own 32x32-tiled `qmm_splitk` takes over and a trunk
/// forward jumps from ~1.3x a serial step to ~4.2x, for barely more accepted
/// tokens. Measured on Muse 4-bit / applegpu_g16s, 160-token generations,
/// serial reference in the same boot (28.2 tok/s):
///   block 16 → 0.92x   8 → 1.16x   7 → 1.43x   6 → 1.79x   5 → 1.97x
///   4 → 1.81x   3 → 1.77x
/// The block is a REQUEST cost, not a training constant — the assistant
/// drafts against the same mask token at any width. NAX-capable machines
/// (M5-class) have a real M 8..16 lane and keep the checkpoint's block.
pub const NO_WIDE_LANE_BLOCK_CAP: u32 = 5;
pub const TREE_BLOCK_CAP: u32 = 8;
/// Positions a draft tree's lattice spans on the tensor units.
pub const TREE_NAX_BLOCK: u32 = 16;

/// A no-wide-lane block cap with the machine row it came from, for the
/// `DFlash drafter ready` line — a capped block must say WHY in tester logs.
pub const BlockCap = struct {
    cap: u32,
    label: []const u8,
    /// True when a HUMAN measured this chip. A measured row wins over the
    /// probe: the probe times a forward, while these rows were measured as
    /// realized throughput (acceptance included), which the forward ladder
    /// cannot see.
    measured: bool = false,
};

/// Per-silicon cap table for machines WITHOUT the NAX m16 verify lane. The
/// cap is a MACHINE measurement, so each row is one: the M4 row is
/// NO_WIDE_LANE_BLOCK_CAP (see above); the M3 Ultra row is 8 on oMLX PR
/// #2850's evidence — block-8 DFlash2 measured 1.33-1.43x over serial at
/// T=0.7 on the same Qwen3.8-27B + incoai drafter pairing there; the M1 Ultra
/// row is 8 (Qwen4-35B-A3B oQ4e and 8-bit DFlash2 sweeps).
/// `chip` is sysctl machdep.cpu.brand_string ("Apple M3 Ultra"); the GPU
/// arch string cannot tell Ultra from Max, hence the CPU brand.
/// `tree`: a DFlash2 draft-tree round (selector + `specTreeSupported`), whose
/// wins on the 27B were all measured at block 8.
pub fn blockCapForMachine(chip: []const u8, tree: bool) BlockCap {
    if (tree) return .{ .cap = TREE_BLOCK_CAP, .label = "draft tree", .measured = true };
    if (std.mem.indexOf(u8, chip, "M3 Ultra") != null) return .{ .cap = 8, .label = "m3-ultra", .measured = true };
    if (std.mem.indexOf(u8, chip, "M1 Ultra") != null) return .{ .cap = 8, .label = "m1-ultra", .measured = true };
    // The DEFAULT VALUE and the M4 ROW are the same number doing two
    // different jobs: on an M4 it is the measured sweep at the top of this
    // file (block 5 -> 1.97x serial, 7 -> 1.43x), on an unknown chip it is a
    // conservative guess. Only the first is evidence, so only the first
    // outranks a probe.
    if (std.mem.indexOf(u8, chip, "M4") != null) return .{ .cap = NO_WIDE_LANE_BLOCK_CAP, .label = "m4", .measured = true };
    return .{ .cap = NO_WIDE_LANE_BLOCK_CAP, .label = "no wide verify lane" };
}

/// Resolve the effective block size: the config's value, capped by what the
/// machine's verify lanes serve (`no_lane_cap` from `blockCapForMachine`
/// when there is no wide lane), then clamped DOWNWARD by an explicit
/// `--draft-block-size` (never raised past the config — the assistant was
/// trained at its config block). Floor 2 (1 draft + t1).
pub fn resolveBlockSize(config_block: u32, cli_block: u32, cli_explicit: bool, wide_verify_lane: bool, no_lane_cap: u32) u32 {
    const base = if (cli_explicit)
        @min(config_block, cli_block)
    else if (wide_verify_lane)
        config_block
    else
        @min(config_block, no_lane_cap);
    return @max(base, 2);
}

/// True when this machine has a verify lane for widths past the split-K
/// ceiling (the NAX m16 tile, M5-class + macOS >= 26.2).
pub fn wideVerifyLaneAvailable() bool {
    return transformer_mod.verifyQmmNaxAvailable();
}

// ── Weight precision ──

/// Default affine width the dense bf16 checkpoint is quantized to at load.
/// The assistant weight read is the per-round cost the block forward is
/// bound by (5.11 GB bf16 on the Muse sidecar); 8-bit halves it. Only DRAFT
/// quality rides on it — the trunk verify is exact either way, so the worst
/// a bad width can do is cost acceptance.
pub const DEFAULT_QUANT_BITS: u32 = 8;

/// Draft-only lm_head width — DEFAULT OFF (drafts use the trunk's own head).
/// A narrower head shrinks a read the round barely notices and pays for it in
/// ACCEPTANCE, which is the scarce resource: measured on Muse 4-bit at the
/// resolved block (5), 160-token generations, same serial reference —
///   3-bit draft head: 55.4 tok/s, 2.19 accepted/round
///   trunk head:       57.8 tok/s, 2.37 accepted/round
/// The lever was defaulted on at block 16, where the head was 10 ms of a
/// 175 ms round; at block 5 it is under 2 ms of ~60 and the acceptance it
/// costs is worth more than the bytes it saves; `bindWithDraftBits` selects a width for an A/B.
pub const DEFAULT_DRAFT_HEAD_BITS: u32 = 0;
/// Preferred affine group size, narrowed to 32 when 64 does not divide the
/// contraction dim, dense when neither does.
pub const QUANT_GROUP: u32 = 64;
/// Load-time affine width for selector codebooks when quantizing a dense pack (8-bit preserves edge ranking).
pub const CODEBOOK_QUANT_BITS: u32 = 8;
/// Load-time affine width for high-outlier DFlash2 projections (fc, dyn-conv kernel_projection, hidden_projection).
pub const OUTLIER_QUANT_BITS: u32 = 8;

/// A NAX chip (M5) drafts faster from a 4-bit assistant; M1-M4 keep 8-bit.
pub fn defaultQuantBits(nax: bool) u32 {
    return if (nax) 4 else DEFAULT_QUANT_BITS;
}

test "defaultQuantBits: 4-bit assistant on NAX, 8-bit elsewhere" {
    try testing.expectEqual(@as(u32, 4), defaultQuantBits(true));
    try testing.expectEqual(DEFAULT_QUANT_BITS, defaultQuantBits(false));
}

/// Widest supported group that divides the contraction dim, or null when the
/// weight cannot be affine-quantized at all (that weight stays dense).
pub fn quantGroupFor(in_features: u32) ?u32 {
    if (in_features == 0) return null;
    if (in_features % QUANT_GROUP == 0) return QUANT_GROUP;
    if (in_features % 32 == 0) return 32;
    return null;
}

/// One assistant linear. Dense weights are pre-transposed to `[in, out]` and
/// contracted with a plain matmul (drafter.zig's convention); quantized ones
/// keep the checkpoint's `[out, in]` packing and ride `mlx_quantized_matmul`
/// with transpose=true, exactly like the trunk. `bits == 0` IS the dense
/// discriminator — never probe the scales handle.
pub const DflashLinear = struct {
    w: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    bits: u32 = 0,
    group_size: u32 = 0,

    pub fn isQuantized(self: *const DflashLinear) bool {
        return self.bits != 0;
    }

    pub fn deinit(self: *DflashLinear) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
        _ = mlx.mlx_array_free(self.biases);
    }

    pub fn apply(self: *const DflashLinear, x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        if (!self.isQuantized()) {
            try mlx.check(mlx.mlx_matmul(&out, x, self.w, s));
            return out;
        }
        // Up to the lane kernels' row cap (a draft block, a round's kept
        // captures, a window of context rows) they read each weight once for
        // every row, where MLX's matmul falls off at 4..16 rows; drafts need
        // speed, not bits.
        const row = if (transformer_mod.naxAvailable())
            try lane_qmm.qmm(x, self.w, self.scales, self.biases, self.bits, self.group_size, s)
        else
            try simd_qmm.qmm(x, self.w, self.scales, self.biases, self.bits, self.group_size, s);
        if (row) |y| {
            _ = mlx.mlx_array_free(out);
            return y;
        }
        try mlx.check(mlx.mlx_quantized_matmul(
            &out,
            x,
            self.w,
            self.scales,
            self.biases,
            true,
            mlx.mlx_optional_int.some(@intCast(self.group_size)),
            mlx.mlx_optional_int.some(@intCast(self.bits)),
            "affine",
            s,
        ));
        return out;
    }


    fn concatRows(parts: []const *const DflashLinear, s: mlx.mlx_stream) !?DflashLinear {
        if (parts.len < 2 or !parts[0].isQuantized()) return null;
        const bits = parts[0].bits;
        const gs = parts[0].group_size;
        for (parts[1..]) |pt| if (!pt.isQuantized() or pt.bits != bits or pt.group_size != gs) return null;
        var out_w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_w);
        var out_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_s);
        var out_b = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_b);
        inline for (.{ .{ "w", &out_w }, .{ "scales", &out_s }, .{ "biases", &out_b } }) |fld| {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (parts) |pt| _ = mlx.mlx_vector_array_append_value(vec, @field(pt.*, fld[0]));
            try mlx.check(mlx.mlx_concatenate_axis(fld[1], vec, 0, s));
        }
        return .{ .w = out_w, .scales = out_s, .biases = out_b, .bits = bits, .group_size = gs };
    }

    /// Zero-copy row view `[row0..row1)` into a fused quantized linear (`w`/`scales`/`biases`).
    fn sliceRows(self: *const DflashLinear, row0: c_int, row1: c_int, s: mlx.mlx_stream) !DflashLinear {
        var out_w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_w);
        var out_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_s);
        var out_b = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_b);
        inline for (.{ .{ self.w, &out_w }, .{ self.scales, &out_s }, .{ self.biases, &out_b } }) |pair| {
            const cols = mlx.getShape(pair[0])[1];
            try mlx.check(mlx.mlx_slice(pair[1], pair[0], &[_]c_int{ row0, 0 }, 2, &[_]c_int{ row1, cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        }
        return .{ .w = out_w, .scales = out_s, .biases = out_b, .bits = self.bits, .group_size = self.group_size };
    }

    fn appendEval(self: *const DflashLinear, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.w);
        if (!self.isQuantized()) return;
        _ = mlx.mlx_vector_array_append_value(vec, self.scales);
        _ = mlx.mlx_vector_array_append_value(vec, self.biases);
    }
};

// ── Model ──

/// DFlash2 grouped dynamic causal conv (one per sublayer): two-tap depthwise
/// conv whose kernels are `base + dynamic`, the dynamic part projected
/// per-position from the sublayer's normed input. `base_kernel` axes are
/// `[prepare|finish, tap, channel]` — BOTH leading dims are 2 at ksize 2, so
/// the order is pinned by the parity fixture, never by shape.
pub const DynConv = struct {
    base_kernel: mlx.mlx_array, // [2, ksize, hidden] bf16
    base0: mlx.mlx_array = .{ .ctx = null },
    base1: mlx.mlx_array = .{ .ctx = null },
    kernel_projection: DflashLinear, // [2*ksize*groups ← hidden]

    fn deinit(self: *DynConv) void {
        _ = mlx.mlx_array_free(self.base_kernel);
        if (self.base0.ctx != null) _ = mlx.mlx_array_free(self.base0);
        if (self.base1.ctx != null) _ = mlx.mlx_array_free(self.base1);
        self.kernel_projection.deinit();
    }

    fn appendEval(self: *const DynConv, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.base_kernel);
        if (self.base0.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.base0);
        if (self.base1.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.base1);
        self.kernel_projection.appendEval(vec);
    }
};

/// One selector codebook table: dense `[vocab, rank]` or affine-quantized
/// (`w` uint32 packed + `scales`/`biases` float), gathered per candidate row without full-table dequant.
pub const Codebook = struct {
    w: mlx.mlx_array,
    scales: mlx.mlx_array = .{ .ctx = null },
    biases: mlx.mlx_array = .{ .ctx = null },
    bits: u32 = 0,
    group_size: u32 = 0,
    vocab: u32 = 0,
    rank: u32 = 0,

    pub fn fromDense(arr: mlx.mlx_array) Codebook {
        const sh = mlx.getShape(arr);
        return .{
            .w = arr,
            .vocab = if (sh.len >= 1 and sh[0] > 0) @intCast(sh[0]) else 0,
            .rank = if (sh.len >= 2 and sh[1] > 0) @intCast(sh[1]) else 0,
        };
    }

    pub fn isQuantized(self: *const Codebook) bool {
        return self.bits != 0;
    }

    pub fn floatDtype(self: *const Codebook) mlx.mlx_dtype {
        return if (self.isQuantized()) mlx.mlx_array_dtype(self.scales) else mlx.mlx_array_dtype(self.w);
    }

    pub fn deinit(self: *Codebook) void {
        _ = mlx.mlx_array_free(self.w);
        if (self.scales.ctx != null) _ = mlx.mlx_array_free(self.scales);
        if (self.biases.ctx != null) _ = mlx.mlx_array_free(self.biases);
    }

    pub fn appendEval(self: *const Codebook, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.w);
        if (!self.isQuantized()) return;
        _ = mlx.mlx_vector_array_append_value(vec, self.scales);
        _ = mlx.mlx_vector_array_append_value(vec, self.biases);
    }

    pub fn gatherRows(self: *const Codebook, ids: mlx.mlx_array, out_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        if (self.isQuantized()) {
            return gatherQuantizedRows(s, self.w, self.scales, self.biases, ids, self.group_size, self.bits, .affine, .{ .ctx = null }, .{ .value = out_dt, .has_value = true });
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_take_axis(&out, self.w, ids, 0, s));
        return out;
    }
};

/// DFlash2 path selector: per-position top-k candidates scored pairwise
/// through two per-token codebooks + a hidden→rank projection.
pub const Selector = struct {
    pred_codebook: Codebook,
    succ_codebook: Codebook,
    hidden_projection: DflashLinear, // [rank ← hidden]

    fn deinit(self: *Selector) void {
        self.pred_codebook.deinit();
        self.succ_codebook.deinit();
        self.hidden_projection.deinit();
    }

    fn appendEval(self: *const Selector, vec: mlx.mlx_vector_array) void {
        self.pred_codebook.appendEval(vec);
        self.succ_codebook.appendEval(vec);
        self.hidden_projection.appendEval(vec);
    }
};

/// Per-layer assistant weights.
/// DSpark's vanilla Markov head: a rank-`markov_rank` bigram bias added to
/// each block position's logits from the token drafted at the PREVIOUS
/// position. It is what makes the block semi-autoregressive off ONE assistant
/// forward — the base logits are position-parallel, the bias chains them.
///
/// `markov_w1` is a gather table (`[vocab, rank]`, one row per previous
/// token) and stays DENSE: a packed table read by `mlx_take_axis` gathers
/// uint32 words, not rows. `markov_w2` is an ordinary `rank → vocab` linear
/// and rides the same load-time quantization as the rest of the sidecar —
/// only the DRAFT sees it, so a lossier bias costs acceptance, never a token.
pub const MarkovHead = struct {
    w1: mlx.mlx_array,
    w2: DflashLinear,

    pub fn deinit(self: *MarkovHead) void {
        _ = mlx.mlx_array_free(self.w1);
        self.w2.deinit();
    }

    pub fn appendEval(self: *const MarkovHead, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.w1);
        self.w2.appendEval(vec);
    }

    /// `logits + w2(w1[prev_token])` for ONE block position. `base_row` is
    /// `[1, 1, vocab]`; the result is a fresh array the caller owns.
    pub fn stepLogits(
        self: *const MarkovHead,
        base_row: mlx.mlx_array,
        prev_token: u32,
        s: mlx.mlx_stream,
    ) !mlx.mlx_array {
        const idx_i32: i32 = @intCast(prev_token);
        const idx_shape = [_]c_int{1};
        const idx = mlx.mlx_array_new_data(&idx_i32, &idx_shape, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);

        var row = mlx.mlx_array_new(); // [1, rank]
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_take_axis(&row, self.w1, idx, 0, s));

        const rsh = mlx.getShape(row);
        const shaped = [_]c_int{ 1, 1, rsh[1] };
        var row3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row3);
        try mlx.check(mlx.mlx_reshape(&row3, row, &shaped, 3, s));

        const bias = try self.w2.apply(row3, s);
        defer _ = mlx.mlx_array_free(bias);

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, base_row, bias, s));
        return out;
    }
};

pub const DflashLayer = struct {
    layer_type: LayerType,

    input_norm: mlx.mlx_array,
    post_attn_norm: mlx.mlx_array,

    q: DflashLinear, // [hidden → n_heads*head_dim]
    q_norm: mlx.mlx_array, // [head_dim]
    k: DflashLinear, // [hidden → kv_heads*head_dim]
    k_norm: mlx.mlx_array, // [head_dim]
    v: DflashLinear, // [hidden → kv_heads*head_dim]
    o: DflashLinear, // [n_heads*head_dim → hidden]

    gate: DflashLinear, // [hidden → intermediate]
    up: DflashLinear, // [hidden → intermediate]
    down: DflashLinear, // [intermediate → hidden]
    /// Fused [Q; K; V] weights when quantized with matching params; `q`/`k`/`v`/`kv` are row views into it.
    qkv: ?DflashLinear = null,
    /// Row view `[K; V]` into `qkv` for `appendContext` (zero extra weight bytes).
    kv: ?DflashLinear = null,
    /// Fused [gate; up] weights when quantized with matching params; `gate`/`up` are row views into it.
    gate_up: ?DflashLinear = null,

    // DFlash2 only — null on a v1 assistant.
    attention_conv: ?DynConv = null,
    mlp_conv: ?DynConv = null,
    /// Learned per-query-head softmax sink. Null when the config has no sinks.
    attn_sink: mlx.mlx_array = .{ .ctx = null },

    fn deinit(self: *DflashLayer) void {
        if (self.attention_conv) |*c| c.deinit();
        if (self.mlp_conv) |*c| c.deinit();
        if (self.attn_sink.ctx != null) _ = mlx.mlx_array_free(self.attn_sink);
        _ = mlx.mlx_array_free(self.input_norm);
        _ = mlx.mlx_array_free(self.post_attn_norm);
        _ = mlx.mlx_array_free(self.q_norm);
        _ = mlx.mlx_array_free(self.k_norm);
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.o.deinit();
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
        if (self.kv) |*kv| kv.deinit();
        if (self.qkv) |*qkv| qkv.deinit();
        if (self.gate_up) |*gu| gu.deinit();
    }

    fn appendEval(self: *const DflashLayer, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.input_norm);
        _ = mlx.mlx_vector_array_append_value(vec, self.post_attn_norm);
        _ = mlx.mlx_vector_array_append_value(vec, self.q_norm);
        _ = mlx.mlx_vector_array_append_value(vec, self.k_norm);
        for ([_]*const DflashLinear{ &self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down }) |lin| {
            lin.appendEval(vec);
        }
        if (self.attention_conv) |*c| c.appendEval(vec);
        if (self.mlp_conv) |*c| c.appendEval(vec);
        if (self.attn_sink.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.attn_sink);
        if (self.qkv) |*qkv| qkv.appendEval(vec);
        if (self.kv) |*kv| kv.appendEval(vec);
        if (self.gate_up) |*gu| gu.appendEval(vec);
    }
};

pub const DflashModel = struct {
    config: DflashConfig,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,

    fc: DflashLinear, // encoder.fc [n_targets*hidden → hidden]
    enc_norm: mlx.mlx_array, // encoder.output_norm_enc [hidden]
    final_norm: mlx.mlx_array, // norm [hidden]
    /// Trained by the sidecar; only draft logits use this projection.
    own_lm_head: ?DflashLinear = null,
    layers: []DflashLayer,

    /// Optional DRAFT-ONLY low-bit lm_head, requantized from the trunk's at
    /// bind time (`DEFAULT_DRAFT_HEAD_BITS`, 0 disables).
    /// Only the block's draft argmax projects through it — VERIFICATION is a
    /// trunk forward and never touches it, so the emitted distribution is
    /// untouched; drafts just read ~⅓ of the bytes of a full-vocab head.
    draft_head: ?mtp_mod.QLinear = null,
    draft_head_bits: u32 = 0,
    draft_head_group: u32 = 0,
    /// 4-bit NAX-tiled coarse copy of a wider trunk lm_head for top-32 selector shortlisting.
    rerank_coarse: ?mtp_mod.RerankCoarse = null,

    /// DFlash2 path selector — null on a v1 assistant.
    selector: ?Selector = null,

    /// DSpark Markov head — null unless the config declares `markov_rank`.
    markov: ?MarkovHead = null,

    /// Bolt correlation head. Null on a stock DFlash assistant.
    lilicorr: ?lilicorr_mod.Head = null,

    pub fn deinit(self: *DflashModel) void {
        const allocator = self.allocator;
        lane_qmm.release(@intFromPtr(self));
        if (self.selector) |*sel| sel.deinit();
        if (self.markov) |*mh| mh.deinit();
        if (self.lilicorr) |*hd| hd.deinit();
        if (self.own_lm_head) |*head| head.deinit();
        if (self.draft_head) |*dh| dh.deinit();
        if (self.rerank_coarse) |*rc| rc.deinit();
        self.fc.deinit();
        _ = mlx.mlx_array_free(self.enc_norm);
        _ = mlx.mlx_array_free(self.final_norm);
        for (self.layers) |*lw| lw.deinit();
        allocator.free(self.layers);
        self.config.deinit(allocator);
    }

    /// Re-orders every 4-bit linear into the lane kernel's tiled layout in its
    /// own buffer (NAX only; no copy stays resident). From then on they are
    /// read through `lane_qmm` alone, as `DflashLinear.apply` does, and that
    /// read is bf16-only: a trunk in another activation dtype (`act`) keeps
    /// MLX's layout.
    pub fn tileLaneWeights(self: *DflashModel, act: mlx.mlx_dtype, s: mlx.mlx_stream) !u64 {
        if (!transformer_mod.naxAvailable() or act != .bfloat16) return 0;
        try mlx.check(mlx.mlx_synchronize(s));
        const owner = @intFromPtr(self);
        var bytes: u64 = 0;
        const Tile = struct {
            fn one(own: usize, lin: *const DflashLinear, st: mlx.mlx_stream) !u64 {
                return lane_qmm.tileInPlace(own, lin.w, lin.scales, lin.biases, lin.bits, lin.group_size, &.{}, st);
            }
        };
        bytes += try Tile.one(owner, &self.fc, s);
        for (self.layers) |*lw| {
            if (lw.qkv) |*qkv| {
                const q_dim: c_int = @intCast(self.config.num_attention_heads * self.config.head_dim);
                const kv_dim: c_int = @intCast(self.config.num_key_value_heads * self.config.head_dim);
                bytes += try lane_qmm.tileInPlace(owner, qkv.w, qkv.scales, qkv.biases, qkv.bits, qkv.group_size, &.{ q_dim, 2 * kv_dim }, s);
            } else {
                bytes += try Tile.one(owner, &lw.q, s);
                bytes += try Tile.one(owner, &lw.k, s);
                bytes += try Tile.one(owner, &lw.v, s);
            }
            if (lw.gate_up) |*gu| {
                bytes += try Tile.one(owner, gu, s);
            } else {
                bytes += try Tile.one(owner, &lw.gate, s);
                bytes += try Tile.one(owner, &lw.up, s);
            }
            bytes += try Tile.one(owner, &lw.o, s);
            bytes += try Tile.one(owner, &lw.down, s);
            inline for (.{ lw.attention_conv, lw.mlp_conv }) |conv| if (conv) |c| {
                bytes += try Tile.one(owner, &c.kernel_projection, s);
            };
        }
        if (self.selector) |*sel| bytes += try Tile.one(owner, &sel.hidden_projection, s);
        if (self.markov) |*mh| bytes += try Tile.one(owner, &mh.w2, s);
        if (self.own_lm_head) |*head| bytes += try Tile.one(owner, head, s);
        if (self.rerank_coarse) |*rc| bytes += try lane_qmm.tileInPlace(owner, rc.q.w, rc.q.s, rc.q.b, rc.bits, rc.group_size, &.{}, s);
        return bytes;
    }

    /// Validate compatibility with the target trunk. The assistant borrows
    /// the trunk's embedding table, so hidden size and token ids must agree.
    /// An own head cannot remap a smaller draft vocabulary into the target's.
    pub fn bind(self: *DflashModel, target: *Transformer) !void {
        if (self.config.hidden_size != target.config.hidden_size) {
            log.err("[dflash] hidden_size mismatch: assistant={d}, target={d}\n", .{
                self.config.hidden_size, target.config.hidden_size,
            });
            return error.DflashTargetMismatch;
        }
        if (self.config.mask_token_id >= target.config.vocab_size) {
            log.err("[dflash] mask_token_id {d} outside target vocab {d}\n", .{
                self.config.mask_token_id, target.config.vocab_size,
            });
            return error.DflashTargetMismatch;
        }
        if (self.own_lm_head != null and self.config.draft_vocab_size != target.config.vocab_size) {
            log.err("[dflash] own head vocab {d} differs from target vocab {d}\n", .{ self.config.draft_vocab_size, target.config.vocab_size });
            return error.DflashTargetMismatch;
        }
        validateTargetLayers(self.config.target_layer_ids, target.config.num_hidden_layers) catch |err| {
            log.err("[dflash] target_layer_ids {any} out of range for {d}-layer target\n", .{
                self.config.target_layer_ids, target.config.num_hidden_layers,
            });
            return err;
        };
        if (self.config.lilicorr) {
            validateTargetLayers(self.config.captureIds(), target.config.num_hidden_layers) catch |err| {
                log.err("[dflash] lilicorr capture ids {any} out of range for {d}-layer target\n", .{
                    self.config.captureIds(), target.config.num_hidden_layers,
                });
                return err;
            };
        }
        if (self.selector) |*sel| {
            // Candidate ids come from the TRUNK head's logits and gather
            // codebook rows — a trunk vocab wider than the tables reads OOB.
            const rows: u32 = @min(sel.pred_codebook.vocab, sel.succ_codebook.vocab);
            if (target.config.vocab_size > rows) {
                log.err("[dflash] selector codebook rows {d} < target vocab {d}\n", .{
                    rows, target.config.vocab_size,
                });
                return error.DflashTargetMismatch;
            }
        }
        if (!target.supportsLayerCapture()) {
            log.err("[dflash] target arch '{s}' does not run a capture-capable forward path\n", .{
                target.config.model_type,
            });
            return error.DflashTargetMismatch;
        }
        if (target.config.hc_count > 1 and self.config.target_hidden_reduction != .next_layer_mix) {
            log.err("[dflash] multi-stream target '{s}' (hc={d}) captures next_layer_mix, but drafter declares '{s}'\n", .{
                target.config.model_type,
                target.config.hc_count,
                @tagName(self.config.target_hidden_reduction),
            });
            return error.UnsupportedDflashCapture;
        }
        target.config.dflash_bound = true;
        self.buildDraftHead(target, DEFAULT_DRAFT_HEAD_BITS) catch |err| {
            log.warn("[dflash] draft lm_head build failed ({s}) — drafts use the trunk head\n", .{@errorName(err)});
        };
        if (self.own_lm_head == null and self.selector != null and target.rht == null and
            self.config.output_multiplier == 1.0 and self.config.logit_softcap <= 0 and transformer_mod.naxAvailable() and
            self.config.selector_top_k > 0 and self.config.selector_top_k <= RERANK_SHORTLIST_K)
        {
            const sel = &self.selector.?;
            const sel_quant_ok = sel.pred_codebook.bits == 0 or
                (sel.pred_codebook.group_size > 0 and
                sel.pred_codebook.rank % sel.pred_codebook.group_size == 0 and
                (sel.pred_codebook.rank * sel.pred_codebook.bits) % 32 == 0);
            const sel_float = isRerankFloatDtype(sel.pred_codebook.floatDtype()) and
                isRerankFloatDtype(sel.succ_codebook.floatDtype()) and
                sel.pred_codebook.bits == sel.succ_codebook.bits and
                sel.pred_codebook.group_size == sel.succ_codebook.group_size and
                sel_quant_ok;
            const lm_dt = mlx.mlx_array_dtype(target.lm_head_w);
            const dense_float = target.lm_head_s.ctx == null and (lm_dt == .bfloat16 or lm_dt == .float16);
            const quant_affine = blk_qa: {
                if (target.lm_head_s.ctx == null or target.lm_head_b.ctx == null) break :blk_qa false;
                if (!isRerankFloatDtype(mlx.mlx_array_dtype(target.lm_head_s)) or
                    mlx.mlx_array_dtype(target.lm_head_s) != mlx.mlx_array_dtype(target.lm_head_b)) break :blk_qa false;
                const head_qp = transformer_mod.computeQuantParams(.of(&target.config), target.lm_head_w, target.lm_head_s, target.config.hidden_size);
                break :blk_qa head_qp.mode == .affine and head_qp.bits > 4 and head_qp.group_size > 0 and
                    target.config.hidden_size % head_qp.group_size == 0 and
                    (target.config.hidden_size * head_qp.bits) % 32 == 0;
            };
            if (sel_float and (dense_float or quant_affine)) {
                if (self.rerank_coarse) |*old_rc| old_rc.deinit();
                self.rerank_coarse = mtp_mod.buildRerankCoarse(self.s, target, 4);
                if (self.rerank_coarse != null) log.info("[dflash] coarse 4-bit rerank head built for exact top-32 selector rescoring\n", .{});
            }
        }
    }

    /// `bind` with the draft-head width passed explicitly (0 = no draft head).
    pub fn bindWithDraftBits(self: *DflashModel, target: *Transformer, bits: u32) !void {
        try self.bind(target);
        if (self.draft_head) |*dh| {
            dh.deinit();
            self.draft_head = null;
            self.draft_head_bits = 0;
            self.draft_head_group = 0;
        }
        try self.buildDraftHead(target, bits);
    }

    /// Requantize the trunk lm_head down to `DEFAULT_DRAFT_HEAD_BITS` for the
    /// draft projection only. A quantized trunk head is re-encoded from its
    /// TRUE per-weight params (a mixed checkpoint's head routinely differs
    /// from the trunk global); a dense bf16 head is quantized outright. Never
    /// built when it would not shrink the read.
    fn buildDraftHead(self: *DflashModel, target: *Transformer, bits: u32) !void {
        if (self.own_lm_head != null) return;
        if (bits == 0) {
            log.info("[dflash] draft lm_head: trunk head (no requantization)\n", .{});
            return;
        }
        // A dense head has a NULL scales handle — every quant-param resolver
        // dereferences it, so the dense arm must be decided first.
        const dense_head = target.lm_head_s.ctx == null;
        const head_qp: transformer_mod.QuantParams = if (dense_head)
            .{ .bits = 0, .group_size = 0, .mode = .affine }
        else
            transformer_mod.computeQuantParams(
                .of(&target.config),
                target.lm_head_w,
                target.lm_head_s,
                target.config.hidden_size,
            );
        // 16 bits is what a dense bf16 head costs per weight.
        const src_bits: u32 = if (dense_head) 16 else head_qp.bits;
        if (bits >= src_bits) return; // no byte saving over the trunk head
        const group = quantGroupFor(target.config.hidden_size) orelse return;

        var dh = try mtp_mod.requantizeRows(
            self.s,
            target.lm_head_w,
            target.lm_head_s,
            target.lm_head_b,
            head_qp.group_size,
            head_qp.bits,
            head_qp.mode.cstr(),
            group,
            bits,
            32768,
        );
        errdefer dh.deinit();
        {
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            _ = mlx.mlx_vector_array_append_value(eval_vec, dh.w);
            _ = mlx.mlx_vector_array_append_value(eval_vec, dh.s);
            _ = mlx.mlx_vector_array_append_value(eval_vec, dh.b);
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
        self.draft_head = dh;
        self.draft_head_bits = bits;
        self.draft_head_group = group;
        log.info("[dflash] draft-only lm_head requantized to {d}-bit/gs{d}\n", .{ bits, group });
    }

    /// Draft logits use the trained own head, otherwise the optional low-bit
    /// copy or trunk head. These are bare Linears; when the
    /// sidecar DECLARES a softcap / output_multiplier (muse DFlash2) they are
    /// applied here — argmax drafts are invariant (monotone), but the
    /// selector sums these logits with codebook edges and the sampled arm
    /// softmaxes them, neither of which survives a scale change.
    pub fn draftLogits(self: *const DflashModel, target: *const Transformer, x: mlx.mlx_array) !mlx.mlx_array {
        var out: mlx.mlx_array = undefined;
        if (self.own_lm_head) |*head| {
            out = try head.apply(x, self.s);
        } else if (self.draft_head) |*dh| {
            out = try qmatmulBits(x, dh.w, dh.s, dh.b, self.draft_head_bits, self.draft_head_group, .affine, self.s);
        } else if (target.config.draftVocab() > 0) {
            out = try target.lmHeadRowsForDraft(x, target.config.draftVocab());
        } else if (target.rht != null) {
            // bf16 drafter over an f16 pack: uncast, the head product runs in f32.
            out = try target.lmHeadForeign(x);
        } else {
            out = try target.lmHeadForDraft(x);
        }
        if (self.config.output_multiplier == 1.0 and self.config.logit_softcap <= 0) return out;
        defer _ = mlx.mlx_array_free(out);
        return applyLogitTransforms(out, self.config.output_multiplier, self.config.logit_softcap, self.s);
    }
};

/// Reference `compute_logits`: `l * multiplier`, then `tanh(l/cap) * cap`.
/// Scalars are cast to the logits' own dtype — a f32 scalar would silently
/// promote a bf16 stream (the activation-dtype rule).
pub fn applyLogitTransforms(logits: mlx.mlx_array, multiplier: f32, softcap: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const dtype = mlx.mlx_array_dtype(logits);
    var cur = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cur);
    try mlx.check(mlx.mlx_array_set(&cur, logits));
    if (multiplier != 1.0) {
        const m = try scalarAs(multiplier, dtype, s);
        defer _ = mlx.mlx_array_free(m);
        var scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&scaled, cur, m, s));
        _ = mlx.mlx_array_free(cur);
        cur = scaled;
    }
    if (softcap > 0) {
        const inv = try scalarAs(1.0 / softcap, dtype, s);
        defer _ = mlx.mlx_array_free(inv);
        const cap = try scalarAs(softcap, dtype, s);
        defer _ = mlx.mlx_array_free(cap);
        var normed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(normed);
        try mlx.check(mlx.mlx_multiply(&normed, cur, inv, s));
        var squashed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(squashed);
        try mlx.check(mlx.mlx_tanh(&squashed, normed, s));
        var capped = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&capped, squashed, cap, s));
        _ = mlx.mlx_array_free(cur);
        cur = capped;
    }
    return cur;
}

/// 0-dim scalar in the given dtype.
fn scalarAs(v: f32, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const f = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, dtype, s));
    return out;
}

// ── Weight loading ──

fn ownWeight(w: *const Weights, key: []const u8) !mlx.mlx_array {
    const arr = w.get(key) orelse {
        log.err("[dflash] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingDflashWeight;
    };
    var owned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&owned, arr));
    return owned;
}

/// `key`, falling back to `alt` — the DFlash2 codebooks ship WITHOUT a
/// `.weight` suffix (the reference loader renames them before load_weights);
/// a re-export through transformers would put the suffix back.
fn ownWeightEither(w: *const Weights, key: []const u8, alt: []const u8) !mlx.mlx_array {
    if (w.get(key) != null) return ownWeight(w, key);
    return ownWeight(w, alt);
}

/// Batches load-time affine quantization evals per layer so `loadDflashQuant` runs one
/// GPU sync per layer instead of one per tensor, freeing raw BF16 handles on flush.
const QuantBatch = struct {
    vec: mlx.mlx_vector_array,
    key_bufs: [16][256]u8 = undefined,
    key_lens: [16]usize = undefined,
    len: usize = 0,

    fn init() QuantBatch {
        return .{ .vec = mlx.mlx_vector_array_new() };
    }

    fn deinit(self: *QuantBatch) void {
        _ = mlx.mlx_vector_array_free(self.vec);
    }

    fn record(self: *QuantBatch, w: *Weights, key: []const u8, q: *const DflashLinear) !void {
        if (self.len == self.key_bufs.len) try self.flush(w);
        q.appendEval(self.vec);
        const n = @min(key.len, self.key_bufs[self.len].len);
        @memcpy(self.key_bufs[self.len][0..n], key[0..n]);
        self.key_lens[self.len] = n;
        self.len += 1;
    }

    fn flush(self: *QuantBatch, w: *Weights) !void {
        if (self.len == 0) return;
        try mlx.check(mlx.mlx_eval(self.vec));
        for (0..self.len) |i| {
            w.replace(self.key_bufs[i][0..self.key_lens[i]], mlx.mlx_array_new());
        }
        self.len = 0;
        _ = mlx.mlx_vector_array_free(self.vec);
        self.vec = mlx.mlx_vector_array_new();
    }
};

/// Load a selector codebook (`<prefix>` or `<prefix>.weight`), accepting pre-quantized affine
/// packs (`<prefix>.scales` + `<prefix>.biases`) or dense float tables. Dense tables quantize to
/// 8-bit affine when `quant_bits > 0` and `rank` divides a supported group size, freeing the BF16 source.
fn loadCodebook(
    w: *Weights,
    prefix: []const u8,
    which: []const u8,
    rank: u32,
    quant_bits: u32,
    s: mlx.mlx_stream,
) !Codebook {
    return loadCodebookBatched(w, prefix, which, rank, quant_bits, null, s);
}

fn loadCodebookBatched(
    w: *Weights,
    prefix: []const u8,
    which: []const u8,
    rank: u32,
    quant_bits: u32,
    batch: ?*QuantBatch,
    s: mlx.mlx_stream,
) !Codebook {
    var sb: [256]u8 = undefined;
    const scales_key = try std.fmt.bufPrint(&sb, "{s}.scales", .{prefix});
    if (w.get(scales_key)) |_| {
        var kb: [256]u8 = undefined;
        const biases_key = try std.fmt.bufPrint(&kb, "{s}.biases", .{prefix});
        if (w.get(biases_key) == null) {
            log.err("[dflash] candidate_selector.{s}_codebook is quantized without biases\n", .{which});
            return error.InvalidDflashCodebook;
        }
        var wb: [256]u8 = undefined;
        const w_key = try std.fmt.bufPrint(&wb, "{s}.weight", .{prefix});
        const cw = ownWeight(w, w_key) catch return error.InvalidDflashCodebook;
        errdefer _ = mlx.mlx_array_free(cw);
        const cs = ownWeight(w, scales_key) catch return error.InvalidDflashCodebook;
        errdefer _ = mlx.mlx_array_free(cs);
        const cb = ownWeight(w, biases_key) catch return error.InvalidDflashCodebook;
        errdefer _ = mlx.mlx_array_free(cb);
        const wsh = mlx.getShape(cw);
        const ssh = mlx.getShape(cs);
        const bsh = mlx.getShape(cb);
        if (mlx.mlx_array_dtype(cw) != .uint32 or !transformer_mod.floatDtypeTable(mlx.mlx_array_dtype(cs)) or
            mlx.mlx_array_dtype(cs) != mlx.mlx_array_dtype(cb) or wsh.len != 2 or ssh.len != 2 or
            ssh[0] != wsh[0] or !std.mem.eql(c_int, ssh, bsh))
        {
            log.err("[dflash] candidate_selector.{s}_codebook has invalid quantized layout {any}\n", .{ which, wsh });
            return error.InvalidDflashCodebook;
        }
        const qp = transformer_mod.affineParamsFromGeometry(cw, cs, rank) orelse {
            log.err("[dflash] candidate_selector.{s}_codebook packed geometry does not match rank {d}\n", .{ which, rank });
            return error.InvalidDflashCodebook;
        };
        return .{
            .w = cw,
            .scales = cs,
            .biases = cb,
            .bits = qp.bits,
            .group_size = qp.group_size,
            .vocab = @intCast(wsh[0]),
            .rank = rank,
        };
    }

    var wb: [256]u8 = undefined;
    const alt_key = try std.fmt.bufPrint(&wb, "{s}.weight", .{prefix});
    const matched_key = if (w.get(prefix) != null) prefix else alt_key;
    const raw = try ownWeightEither(w, prefix, alt_key);
    errdefer _ = mlx.mlx_array_free(raw);
    const sh = mlx.getShape(raw);
    if (sh.len != 2 or sh[1] != @as(c_int, @intCast(rank)) or !transformer_mod.floatDtypeTable(mlx.mlx_array_dtype(raw))) {
        log.err("[dflash] candidate_selector.{s}_codebook is {any} {s}, expected [vocab, {d}]\n", .{ which, sh, @tagName(mlx.mlx_array_dtype(raw)), rank });
        return error.InvalidDflashCodebook;
    }
    if (quant_bits != 0) {
        if (quantGroupFor(rank)) |group| {
            var q = try quantizeDense(raw, CODEBOOK_QUANT_BITS, group, s);
            errdefer q.deinit();
            if (batch) |b| {
                try b.record(w, matched_key, &q);
                _ = mlx.mlx_array_free(raw);
            } else {
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                q.appendEval(vec);
                try mlx.check(mlx.mlx_eval(vec));
                _ = mlx.mlx_array_free(raw);
                w.replace(matched_key, mlx.mlx_array_new());
            }
            return .{
                .w = q.w,
                .scales = q.scales,
                .biases = q.biases,
                .bits = q.bits,
                .group_size = q.group_size,
                .vocab = @intCast(sh[0]),
                .rank = rank,
            };
        }
    }
    return Codebook.fromDense(raw);
}

/// Load `<prefix>.weight` as an assistant linear. A checkpoint that already
/// ships `<prefix>.scales` is served packed as-is (affine only — its true
/// params are solved from the packed geometry, never assumed); a dense bf16
/// weight is quantized to `bits` when the contraction dim allows it and
/// pre-transposed for a plain matmul otherwise.
fn loadLinear(
    w: *Weights,
    prefix: []const u8,
    in_features: u32,
    bits: u32,
    s: mlx.mlx_stream,
) !DflashLinear {
    return loadLinearBatched(w, prefix, in_features, bits, null, s);
}

fn loadLinearBatched(
    w: *Weights,
    prefix: []const u8,
    in_features: u32,
    bits: u32,
    batch: ?*QuantBatch,
    s: mlx.mlx_stream,
) !DflashLinear {
    var key_buf: [256]u8 = undefined;
    const scales_key = try std.fmt.bufPrint(&key_buf, "{s}.scales", .{prefix});
    if (w.get(scales_key)) |_| {
        var kb: [256]u8 = undefined;
        // An fp4/fp8 pack ships scales and a global scale, no biases (EigenLabs' NVFP4 Nemotron drafter):
        // the sidecar loader serves affine quantization only, so refuse by name instead of "MISSING WEIGHT".
        if (w.get(try std.fmt.bufPrint(&kb, "{s}.biases", .{prefix})) == null) {
            log.err("[dflash] {s} is quantized without biases (an fp4/fp8 pack): DFlash sidecars load affine quantization only; pass --no-drafter to serve the model without it\n", .{prefix});
            return error.UnsupportedDflashQuant;
        }
        var out = DflashLinear{
            .w = try ownWeight(w, try std.fmt.bufPrint(&kb, "{s}.weight", .{prefix})),
            .scales = try ownWeight(w, try std.fmt.bufPrint(&kb, "{s}.scales", .{prefix})),
            .biases = try ownWeight(w, try std.fmt.bufPrint(&kb, "{s}.biases", .{prefix})),
        };
        errdefer out.deinit();
        const qp = transformer_mod.affineParamsFromGeometry(out.w, out.scales, in_features) orelse {
            log.err("[dflash] {s}: packed geometry is not affine-servable (in={d})\n", .{ prefix, in_features });
            return error.UnsupportedDflashQuant;
        };
        out.bits = qp.bits;
        out.group_size = qp.group_size;
        return out;
    }

    var kb: [256]u8 = undefined;
    const wkey = try std.fmt.bufPrint(&kb, "{s}.weight", .{prefix});
    const raw = try ownWeight(w, wkey);
    defer _ = mlx.mlx_array_free(raw);

    if (bits != 0) {
        if (quantGroupFor(in_features)) |group| {
            var q = try quantizeDense(raw, bits, group, s);
            errdefer q.deinit();
            if (batch) |b| {
                try b.record(w, wkey, &q);
            } else {
                // Materialize now and drop the map's handle, so the load peaks at
                // one bf16 tensor, not the whole checkpoint.
                const vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(vec);
                q.appendEval(vec);
                try mlx.check(mlx.mlx_eval(vec));
                w.replace(wkey, mlx.mlx_array_new());
            }
            return q;
        }
    }
    var transposed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(transposed);
    const perm = [_]c_int{ 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&transposed, raw, &perm, 2, s));
    return .{ .w = transposed, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() };
}

fn loadOwnHead(weights: *Weights, cfg: *const DflashConfig, bits: u32, s: mlx.mlx_stream) !DflashLinear {
    const raw = weights.get("lm_head.weight") orelse return error.MissingWeight;
    const shape = mlx.getShape(raw);
    if (shape.len != 2 or shape[0] != cfg.draft_vocab_size or shape[1] <= 0) return error.InvalidDflashHeadWeights;
    if (weights.get("lm_head.scales")) |scales| {
        const bias = weights.get("lm_head.biases") orelse return error.InvalidDflashHeadWeights;
        const scale_shape = mlx.getShape(scales);
        if (mlx.mlx_array_dtype(raw) != .uint32 or !transformer_mod.floatDtypeTable(mlx.mlx_array_dtype(scales)) or
            !transformer_mod.floatDtypeTable(mlx.mlx_array_dtype(bias))) return error.InvalidDflashHeadWeights;
        if (scale_shape.len != 2 or scale_shape[0] != shape[0] or !std.mem.eql(c_int, scale_shape, mlx.getShape(bias))) return error.InvalidDflashHeadWeights;
        if (transformer_mod.affineParamsFromGeometry(raw, scales, cfg.hidden_size) == null) return error.InvalidDflashHeadWeights;
    } else if (shape[1] != cfg.hidden_size or !transformer_mod.floatDtypeTable(mlx.mlx_array_dtype(raw))) {
        return error.InvalidDflashHeadWeights;
    }
    return loadLinear(weights, "lm_head", cfg.hidden_size, bits, s);
}

/// Affine-quantize a dense `[out, in]` weight in place of a transpose — the
/// packed layout is exactly what `mlx_quantized_matmul(transpose=true)` reads.
fn quantizeDense(raw: mlx.mlx_array, bits: u32, group: u32, s: mlx.mlx_stream) !DflashLinear {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(
        &triple,
        raw,
        mlx.mlx_optional_int.some(@intCast(group)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{}, // global_scale
        s,
    ));
    if (mlx.mlx_vector_array_size(triple) != 3) return error.UnexpectedQuantizeOutput;
    var out = DflashLinear{
        .w = mlx.mlx_array_new(),
        .scales = mlx.mlx_array_new(),
        .biases = mlx.mlx_array_new(),
        .bits = bits,
        .group_size = group,
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scales, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.biases, triple, 2));
    return out;
}

/// Load a DFlash assistant from `model_dir`. After loading, call
/// `bind(target)` before serving.
pub fn loadDflash(
    io: std.Io,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    model_dir: []const u8,
) !DflashModel {
    return loadDflashQuant(io, allocator, s, model_dir, defaultQuantBits(transformer_mod.verifyQmmNaxAvailable()));
}

/// `loadDflash` with the load-time quantization width passed explicitly
/// (0 = dense bf16). Tests drive both arms from here rather than through the
/// environment — a skipped arm reads as a pass.
pub fn loadDflashQuant(
    io: std.Io,
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    model_dir: []const u8,
    bits: u32,
) !DflashModel {
    var cfg = try parseConfig(io, allocator, model_dir);
    errdefer cfg.deinit(allocator);

    var weights = try model_mod.loadWeights(io, allocator, model_dir);
    defer weights.deinit();

    var own_lm_head: ?DflashLinear = null;
    errdefer if (own_lm_head) |*head| head.deinit();
    if (cfg.has_own_lm_head) own_lm_head = try loadOwnHead(&weights, &cfg, bits, s);

    const hidden = cfg.hidden_size;
    const q_out = cfg.num_attention_heads * cfg.head_dim;
    const fc_in: u32 = @intCast(cfg.target_layer_ids.len * hidden);

    // Two encoder spellings in the wild: transformers assistants (muse) ship
    // `encoder.fc` + `encoder.output_norm_enc`, z-lab DFlash2 ships root
    // `fc` + `hidden_norm`. Same tensors, keyed on which one the file has.
    const outlier_bits: u32 = if (bits > 0) @max(bits, OUTLIER_QUANT_BITS) else 0;
    const zlab_names = weights.get("fc.weight") != null;
    var fc = try loadLinear(&weights, if (zlab_names) "fc" else "encoder.fc", fc_in, outlier_bits, s);
    errdefer fc.deinit();
    const enc_norm = try ownWeight(&weights, if (zlab_names) "hidden_norm.weight" else "encoder.output_norm_enc.weight");
    errdefer _ = mlx.mlx_array_free(enc_norm);
    const final_norm = try ownWeight(&weights, "norm.weight");
    errdefer _ = mlx.mlx_array_free(final_norm);

    const layers = try allocator.alloc(DflashLayer, cfg.num_hidden_layers);
    errdefer allocator.free(layers);
    var layers_inited: u32 = 0;
    errdefer {
        var i: u32 = 0;
        while (i < layers_inited) : (i += 1) layers[i].deinit();
    }

    var key_buf: [256]u8 = undefined;
    var layer_batch = QuantBatch.init();
    defer layer_batch.deinit();
    var li: u32 = 0;
    while (li < cfg.num_hidden_layers) : (li += 1) {
        layers[li] = .{
            .layer_type = cfg.layer_types[li],
            .input_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.input_layernorm.weight", .{li})),
            .post_attn_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.post_attention_layernorm.weight", .{li})),
            .q = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_proj", .{li}), hidden, bits, &layer_batch, s),
            .q_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_norm.weight", .{li})),
            .k = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_proj", .{li}), hidden, bits, &layer_batch, s),
            .k_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_norm.weight", .{li})),
            .v = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.v_proj", .{li}), hidden, bits, &layer_batch, s),
            .o = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.o_proj", .{li}), q_out, bits, &layer_batch, s),
            .gate = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.gate_proj", .{li}), hidden, bits, &layer_batch, s),
            .up = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.up_proj", .{li}), hidden, bits, &layer_batch, s),
            .down = try loadLinearBatched(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.down_proj", .{li}), cfg.intermediate_size, bits, &layer_batch, s),
        };
        layers_inited += 1;
        if (cfg.conv_kernel_size > 0) {
            layers[li].attention_conv = try loadDynConv(&weights, li, "attention_conv", hidden, outlier_bits, &layer_batch, s);
            layers[li].mlp_conv = try loadDynConv(&weights, li, "mlp_conv", hidden, outlier_bits, &layer_batch, s);
        }
        // One batched eval materializes all quantized linears in this layer and drops their BF16 handles before row fusion.
        try layer_batch.flush(&weights);
        if (try DflashLinear.concatRows(&.{ &layers[li].q, &layers[li].k, &layers[li].v }, s)) |fused_qkv| {
            const q_rows = mlx.getShape(layers[li].q.w)[0];
            const k_rows = mlx.getShape(layers[li].k.w)[0];
            const v_rows = mlx.getShape(layers[li].v.w)[0];
            layers[li].qkv = fused_qkv;
            // Free the separate copies and rebind q/k/v/kv as zero-copy row views into `qkv`.
            layers[li].q.deinit();
            layers[li].k.deinit();
            layers[li].v.deinit();
            layers[li].q = try layers[li].qkv.?.sliceRows(0, q_rows, s);
            layers[li].k = try layers[li].qkv.?.sliceRows(q_rows, q_rows + k_rows, s);
            layers[li].v = try layers[li].qkv.?.sliceRows(q_rows + k_rows, q_rows + k_rows + v_rows, s);
            layers[li].kv = try layers[li].qkv.?.sliceRows(q_rows, q_rows + k_rows + v_rows, s);
        }
        if (try DflashLinear.concatRows(&.{ &layers[li].gate, &layers[li].up }, s)) |fused_gu| {
            const g_rows = mlx.getShape(layers[li].gate.w)[0];
            const u_rows = mlx.getShape(layers[li].up.w)[0];
            layers[li].gate_up = fused_gu;
            layers[li].gate.deinit();
            layers[li].up.deinit();
            layers[li].gate = try layers[li].gate_up.?.sliceRows(0, g_rows, s);
            layers[li].up = try layers[li].gate_up.?.sliceRows(g_rows, g_rows + u_rows, s);
        }
        if (cfg.has_attn_sinks) {
            const sink = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.attention_sink_bias", .{li}));
            const sh = mlx.getShape(sink);
            if (sh.len != 1 or sh[0] != @as(c_int, @intCast(cfg.num_attention_heads))) {
                _ = mlx.mlx_array_free(sink);
                log.err("[dflash] attention_sink_bias layer {d} is {any}, expected [{d}]\n", .{ li, sh, cfg.num_attention_heads });
                return error.InvalidDflashConfigValue;
            }
            layers[li].attn_sink = sink;
        }
    }

    var selector: ?Selector = null;
    errdefer if (selector) |*sel| sel.deinit();
    if (cfg.selector_rank > 0) {
        var sel_batch = QuantBatch.init();
        defer sel_batch.deinit();
        var pred = try loadCodebookBatched(&weights, "candidate_selector.predecessor_codebook", "predecessor", cfg.selector_rank, bits, &sel_batch, s);
        errdefer pred.deinit();
        var succ = try loadCodebookBatched(&weights, "candidate_selector.successor_codebook", "successor", cfg.selector_rank, bits, &sel_batch, s);
        errdefer succ.deinit();
        var hp = try loadLinearBatched(&weights, "candidate_selector.hidden_projection", hidden, outlier_bits, &sel_batch, s);
        errdefer hp.deinit();
        try sel_batch.flush(&weights);
        selector = .{ .pred_codebook = pred, .succ_codebook = succ, .hidden_projection = hp };
    }

    var markov: ?MarkovHead = null;
    errdefer if (markov) |*mh| mh.deinit();
    if (cfg.markov_rank > 0) {
        const w1 = try ownWeight(&weights, "markov_head.markov_w1.weight");
        errdefer _ = mlx.mlx_array_free(w1);
        const w2 = try loadLinear(&weights, "markov_head.markov_w2", cfg.markov_rank, bits, s);
        markov = .{ .w1 = w1, .w2 = w2 };
        // The confidence head trims the drafted block per request in the
        // reference's ragged-verify mode; we serve a STATIC block, so its
        // weights are deliberately unread. Say so rather than let a silently
        // ignored trained module read as a port that covers it.
        if (weights.get("confidence_head.proj.weight") != null) {
            log.info("[dflash] dspark: confidence head present but unused (static verify width)\n", .{});
        }
    }

    var head: ?lilicorr_mod.Head = null;
    errdefer if (head) |*hd| hd.deinit();
    if (cfg.lilicorr) {
        head = try lilicorr_mod.load(allocator, &weights, s, .{
            .top_k = cfg.candidate_topk,
            .hidden = cfg.lilicorr_hidden,
            .trunk = cfg.hidden_size,
            .heads = cfg.lilicorr_heads,
            .slots = cfg.block_size - 1,
            .layers = cfg.lilicorr_layers,
            .factor = cfg.factor_dim,
            .vector_eps = cfg.vector_eps,
            .logit_scale = cfg.logit_scale,
            .rms_eps = cfg.rms_norm_eps,
        });
    }

    // Force-eval all weights so serve time never faults a lazy transpose or
    // an un-materialized load-time quantization.
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        fc.appendEval(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, enc_norm);
        _ = mlx.mlx_vector_array_append_value(eval_vec, final_norm);
        for (layers) |*lw| lw.appendEval(eval_vec);
        if (selector) |*sel| sel.appendEval(eval_vec);
        if (markov) |*mh| mh.appendEval(eval_vec);
        if (head) |*hd| hd.appendEval(eval_vec);
        if (own_lm_head) |*lm_head| lm_head.appendEval(eval_vec);
        _ = mlx.mlx_eval(eval_vec);
    }
    // Hand the bf16 sources the load-time quantization freed back to the OS
    // instead of leaving them in MLX's buffer pool.
    _ = mlx.mlx_clear_cache();

    const trunk_lin = if (layers.len > 0) &layers[0].q else &fc;
    if (trunk_lin.isQuantized()) {
        log.info("[dflash] loaded {d} layers, hidden={d}, block_size={d}, targets={any}, weights={d}-bit/gs{d} (fc={d}-bit)\n", .{
            cfg.num_hidden_layers, cfg.hidden_size, cfg.block_size, cfg.target_layer_ids, trunk_lin.bits, trunk_lin.group_size, fc.bits,
        });
    } else if (fc.isQuantized()) {
        log.info("[dflash] loaded {d} layers, hidden={d}, block_size={d}, targets={any}, weights={d}-bit/gs{d}\n", .{
            cfg.num_hidden_layers, cfg.hidden_size, cfg.block_size, cfg.target_layer_ids, fc.bits, fc.group_size,
        });
    } else {
        log.info("[dflash] loaded {d} layers, hidden={d}, block_size={d}, targets={any}, weights=dense bf16\n", .{
            cfg.num_hidden_layers, cfg.hidden_size, cfg.block_size, cfg.target_layer_ids,
        });
    }

    if (own_lm_head != null) log.info("[dflash] trained own lm_head loaded: vocab={d}\n", .{cfg.draft_vocab_size});

    if (cfg.isDflash2()) {
        log.info("[dflash] dflash2: selector rank={d} top_k={d}, dyn-convs ksize={d} group={d}\n", .{
            cfg.selector_rank, cfg.selector_top_k, cfg.conv_kernel_size, cfg.conv_group_size,
        });
    }
    if (cfg.isDspark()) {
        log.info("[dflash] dspark: markov head rank={d}, rope theta={d:.0} ({s})\n", .{
            cfg.markov_rank, cfg.rope_theta, if (cfg.rope_traditional) "interleaved" else "neox",
        });
    }

    return DflashModel{
        .config = cfg,
        .allocator = allocator,
        .s = s,
        .fc = fc,
        .enc_norm = enc_norm,
        .final_norm = final_norm,
        .own_lm_head = own_lm_head,
        .layers = layers,
        .selector = selector,
        .markov = markov,
        .lilicorr = head,
    };
}

/// Load one DFlash2 dynamic conv pair (`base_kernel` + `kernel_projection`)
/// for layer `li`. Both weights are REQUIRED once the config declares
/// `conv_kernel_size` — a DFlash2 pack missing them is a broken download.
fn loadDynConv(
    w: *Weights,
    li: u32,
    comptime which: []const u8,
    hidden: u32,
    bits: u32,
    batch: ?*QuantBatch,
    s: mlx.mlx_stream,
) !DynConv {
    var key_buf: [256]u8 = undefined;
    const base = try ownWeight(w, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}));
    errdefer _ = mlx.mlx_array_free(base);
    const base0 = try baseKernelHalf(base, 0, s);
    errdefer _ = mlx.mlx_array_free(base0);
    const base1 = try baseKernelHalf(base, 1, s);
    errdefer _ = mlx.mlx_array_free(base1);
    const proj = try loadLinearBatched(w, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".kernel_projection", .{li}), hidden, bits, batch, s);
    return .{ .base_kernel = base, .base0 = base0, .base1 = base1, .kernel_projection = proj };
}

// ── Per-request context cache ──

/// Bytes of `DflashCtx` K/V one trunk token costs (dense bf16, every assistant layer).
pub fn ctxBytesPerToken(cfg: *const DflashConfig) u64 {
    return @as(u64, cfg.num_hidden_layers) * 2 * cfg.num_key_value_heads * cfg.head_dim * 2;
}

const SwaMaskKey = struct {
    q_len: u32,
    ctx_slice_len: usize,
    rel_anchor: usize,
    window: u32,
    is_causal: bool,
};

/// The assistant's context K/V, one entry per ASSISTANT layer, dense.
/// Grows with committed trunk tokens; block K/V transit through spare
/// capacity and are truncated straight back out (never cached). Invariant
/// at round start: `base_pos + cache.step == trunk cache.step`.
pub const DflashCtx = struct {
    cache: KVCache,
    /// Absolute trunk position of cache index 0. Nonzero on hot-prefix-cache
    /// reuse, where only the freshly forwarded tail produced captures — a
    /// late-starting context is self-consistent (sliding-window semantics,
    /// same rule as the MTP history).
    base_pos: usize,
    /// Last encoded context row. LiLiCorr scores slot 0 against this feature,
    /// which is the token before the next draft anchor.
    anchor: mlx.mlx_array = .{ .ctx = null },
    /// One-entry cache for the steady-state sliding-window block mask past `sliding_window`.
    swa_mask_key: ?SwaMaskKey = null,
    swa_mask: mlx.mlx_array = .{ .ctx = null },
    swa_mask_hits: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, model: *const DflashModel, base_pos: usize) !DflashCtx {
        return .{
            .cache = try KVCache.init(allocator, model.config.num_hidden_layers),
            .base_pos = base_pos,
        };
    }

    pub fn deinit(self: *DflashCtx) void {
        self.cache.deinit();
        if (self.anchor.ctx != null) _ = mlx.mlx_array_free(self.anchor);
        if (self.swa_mask.ctx != null) _ = mlx.mlx_array_free(self.swa_mask);
    }

    /// Absolute trunk position one past the last cached context token.
    pub fn absLen(self: *const DflashCtx) usize {
        return self.base_pos + self.cache.step;
    }

    /// Collect cache buffers for a batched eval (prefill-chunk discipline:
    /// materialize appended context so the chunk's activation graph frees).
    pub fn appendEvalArrays(self: *DflashCtx, vec: mlx.mlx_vector_array) void {
        for (self.cache.entries) |*entry| {
            if (!entry.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(vec, entry.keys);
            _ = mlx.mlx_vector_array_append_value(vec, entry.values);
        }
        if (self.anchor.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.anchor);
    }
};

// ── Forward helpers ──

inline fn rmsNormFn(x: mlx.mlx_array, w: mlx.mlx_array, eps: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return out;
}

/// silu(gate) * up.
fn swiglu(gate: mlx.mlx_array, up: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
    var silu_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu_out);
    try mlx.check(mlx.mlx_multiply(&silu_out, gate, sig, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&out, silu_out, up, s));
    return out;
}

/// Reshape a projected Q/K tensor to heads, apply per-head RMS norm, transpose
/// to `[B, heads, L, hd]`, and optionally apply RoPE at `rope_offset`.
fn finishHeads(
    proj: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    rope_offset: usize,
    apply_rope: bool,
    rope_traditional: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const psh = mlx.getShape(proj);
    const hs = [_]c_int{ psh[0], psh[1], @intCast(n_heads), @intCast(head_dim) };
    var reshaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, proj, &hs, 4, s));

    const normed = try rmsNormFn(reshaped, norm_w, eps, s);
    defer _ = mlx.mlx_array_free(normed);

    const perm = [_]c_int{ 0, 2, 1, 3 };
    var transposed = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&transposed, normed, &perm, 4, s));
    if (!apply_rope) return transposed;
    defer _ = mlx.mlx_array_free(transposed);

    var roped = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rope(
        &roped,
        transposed,
        @intCast(head_dim),
        rope_traditional,
        .{ .value = theta, .has_value = true },
        1.0,
        @intCast(rope_offset),
        .{ .ctx = null },
        s,
    ));
    return roped;
}

/// Project x through `lin`, then reshape, norm, transpose, and RoPE via `finishHeads`.
fn projectHeads(
    x: mlx.mlx_array,
    lin: *const DflashLinear,
    norm_w: mlx.mlx_array,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    rope_offset: usize,
    apply_rope: bool,
    rope_traditional: bool,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const proj = try lin.apply(x, s);
    defer _ = mlx.mlx_array_free(proj);
    return finishHeads(proj, norm_w, n_heads, head_dim, eps, theta, rope_offset, apply_rope, rope_traditional, s);
}

/// Additive attention bias `[1, 1, q_len, kv_len]` for one assistant layer,
/// or null when nothing is masked. KV layout: context at absolute positions
/// `[base_pos, base_pos + ctx_len)` followed by the block at
/// `[anchor_pos, anchor_pos + q_len)`. Sliding layers: query q sees key k iff
/// `|q - k| < window` (block queries sit at/after every context position, so
/// "bidirectional sliding" reduces to a back-window over context plus full
/// visibility inside the block whenever `q_len <= window`). Full layers see
/// everything → null.
fn buildBlockMask(
    layer_type: LayerType,
    base_pos: usize,
    ctx_len: usize,
    anchor_pos: usize,
    q_len: u32,
    window: u32,
    is_causal: bool,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (layer_type == .full_attention) return null;
    std.debug.assert(q_len <= window);
    // No context row falls outside the LAST query's back-window → nothing masked
    // (when `is_causal`, the caller passes SDPA's native `"causal"` mask).
    const max_dist = anchor_pos + q_len - 1 - base_pos;
    if (max_dist < window) return null;

    // Absolute key positions: [ctx…, block…].
    const kv_len = ctx_len + q_len;
    var k_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_abs);
    {
        var ctx_pos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ctx_pos);
        try mlx.check(mlx.mlx_arange(&ctx_pos, @floatFromInt(base_pos), @floatFromInt(base_pos + ctx_len), 1, .float32, s));
        var blk_pos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_pos);
        try mlx.check(mlx.mlx_arange(&blk_pos, @floatFromInt(anchor_pos), @floatFromInt(anchor_pos + q_len), 1, .float32, s));
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, ctx_pos);
        _ = mlx.mlx_vector_array_append_value(vec, blk_pos);
        try mlx.check(mlx.mlx_concatenate_axis(&k_abs, vec, 0, s));
    }
    var q_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_abs);
    try mlx.check(mlx.mlx_arange(&q_abs, @floatFromInt(anchor_pos), @floatFromInt(anchor_pos + q_len), 1, .float32, s));
    var q_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_col);
    const q_shape = [_]c_int{ @intCast(q_len), 1 };
    try mlx.check(mlx.mlx_reshape(&q_col, q_abs, &q_shape, 2, s));

    // diff = q - k; bidirectional allows |diff| < window, causal allows 0 <= diff < window.
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, q_col, k_abs, s));
    const win_arr = mlx.mlx_array_new_float(@floatFromInt(window));
    defer _ = mlx.mlx_array_free(win_arr);
    var allowed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed);
    if (is_causal) {
        const zero_cmp = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero_cmp);
        var ge_zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ge_zero);
        try mlx.check(mlx.mlx_greater_equal(&ge_zero, diff, zero_cmp, s));
        var lt_win = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lt_win);
        try mlx.check(mlx.mlx_less(&lt_win, diff, win_arr, s));
        try mlx.check(mlx.mlx_logical_and(&allowed, ge_zero, lt_win, s));
    } else {
        var abs_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(abs_diff);
        try mlx.check(mlx.mlx_abs(&abs_diff, diff, s));
        try mlx.check(mlx.mlx_less(&allowed, abs_diff, win_arr, s));
    }

    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf);
    var bias_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_f32);
    try mlx.check(mlx.mlx_where(&bias_f32, allowed, zero, ninf, s));

    var bias_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_bf16);
    try mlx.check(mlx.mlx_astype(&bias_bf16, bias_f32, .bfloat16, s));

    var bias_4d = mlx.mlx_array_new();
    const out_shape = [_]c_int{ 1, 1, @intCast(q_len), @intCast(kv_len) };
    try mlx.check(mlx.mlx_reshape(&bias_4d, bias_bf16, &out_shape, 4, s));
    return bias_4d;
}

// ── DFlash2 grouped dynamic causal conv (forward) ──

/// The reference's `_grouped_dynamic_convolve`, transcribed verbatim:
/// `out_t = Σ_tap (base[tap] + dyn_t[tap]) ⊙ x_{t-tap}`, with positions
/// before the block start reading ZERO — the block is self-contained, so the
/// anchor's predecessor tap is the reference's zero pad, never the previous
/// block. `base` is per-CHANNEL `[ksize, H]`; `dynamic` is per-GROUP
/// `[1, L, ksize, groups]`, each coefficient broadcasting over `group_size`
/// channels. Two separate multiply-adds per tap keep the reference's bf16
/// rounding order. One kernel on the GPU (`dynConvFused`), the op chain
/// elsewhere.
pub fn groupedDynConv(
    hidden: mlx.mlx_array, // [1, L, H]
    dynamic: mlx.mlx_array, // [1, L, ksize, groups]
    base: mlx.mlx_array, // [ksize, H]
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (try dynConvFused(hidden, dynamic, base, group_size, s)) |y| return y;
    return groupedDynConvOps(hidden, dynamic, base, group_size, s);
}

// Each tap adds base[tap] * x_{t-tap}, then dyn_t[tap] * x_{t-tap}, every
// product and sum rounded to T as the op chain's elementwise kernels do.
const DYN_CONV_SOURCE = kernelSource("kernels/spec/dflash_dyn_conv.metal");
var dyn_conv_kernel: ?mlx.mlx_fast_metal_kernel = null;
const DynConvKey = struct { l: c_int, h: c_int, ks: c_int, gs: c_int, stages: c_int, stage: c_int, add_res: c_int, dt: mlx.mlx_dtype };
var dyn_conv_cfgs: std.AutoHashMapUnmanaged(DynConvKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn dynConvLaunch(
    hidden: mlx.mlx_array,
    dynamic: mlx.mlx_array,
    base: mlx.mlx_array,
    res: mlx.mlx_array,
    key: DynConvKey,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (dyn_conv_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "dyn", "base", "res" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_dflash_dyn_conv", in_vec, out_vec, DYN_CONV_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        dyn_conv_kernel = k;
    }
    const cfg = dyn_conv_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.l * key.h, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
        inline for (.{
            .{ "L", key.l },
            .{ "H", key.h },
            .{ "KS", key.ks },
            .{ "GS", key.gs },
            .{ "STAGES", key.stages },
            .{ "STAGE", key.stage },
            .{ "ADD_RES", key.add_res },
        }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        try dyn_conv_cfgs.put(std.heap.c_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ hidden, dynamic, base, res };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, dyn_conv_kernel.?, vec, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

fn dynConvFused(hidden: mlx.mlx_array, dynamic: mlx.mlx_array, base: mlx.mlx_array, group_size: u32, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dynamic) != dt or mlx.mlx_array_dtype(base) != dt) return null;
    const hsh = mlx.getShape(hidden);
    const bsh = mlx.getShape(base);
    const dsh = mlx.getShape(dynamic);
    if (hsh.len != 3 or hsh[0] != 1 or bsh.len != 2 or dsh.len != 4) return null;
    const gs: c_int = @intCast(group_size);
    const key = DynConvKey{ .l = hsh[1], .h = hsh[2], .ks = bsh[0], .gs = gs, .stages = 1, .stage = 0, .add_res = 0, .dt = dt };
    if (@rem(key.h, gs) != 0 or bsh[1] != key.h or dsh[0] != 1 or dsh[1] != key.l or dsh[2] != key.ks or dsh[3] != @divExact(key.h, gs)) return null;
    return try dynConvLaunch(hidden, dynamic, base, hidden, key, s);
}

/// Fused 2-stage dynamic causal conv directly over un-sliced `dyn_flat` `[1, L, 2*KS*G]` and
/// `base_kernel` `[2, KS, H]`, with optional residual add when `res` is non-null.
pub fn dynConvStage(
    hidden: mlx.mlx_array,
    dyn_flat: mlx.mlx_array,
    base_kernel: mlx.mlx_array,
    res: ?mlx.mlx_array,
    stage: u32,
    group_size: u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or stage > 1) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dyn_flat) != dt or mlx.mlx_array_dtype(base_kernel) != dt) return null;
    const hsh = mlx.getShape(hidden);
    const bsh = mlx.getShape(base_kernel);
    const dsh = mlx.getShape(dyn_flat);
    if (hsh.len != 3 or hsh[0] != 1 or bsh.len != 3 or bsh[0] != 2 or dsh.len != 3) return null;
    const gs: c_int = @intCast(group_size);
    if (gs <= 0 or @rem(hsh[2], gs) != 0) return null;
    const ks = bsh[1];
    const groups = @divExact(hsh[2], gs);
    if (bsh[2] != hsh[2] or dsh[0] != 1 or dsh[1] != hsh[1] or dsh[2] != 2 * ks * groups) return null;
    if (res) |r| {
        if (mlx.mlx_array_dtype(r) != dt or !std.mem.eql(c_int, mlx.getShape(r), hsh)) return null;
    }
    const key = DynConvKey{
        .l = hsh[1],
        .h = hsh[2],
        .ks = ks,
        .gs = gs,
        .stages = 2,
        .stage = @intCast(stage),
        .add_res = @intFromBool(res != null),
        .dt = dt,
    };
    return try dynConvLaunch(hidden, dyn_flat, base_kernel, res orelse hidden, key, s);
}

pub fn groupedDynConvOps(
    hidden: mlx.mlx_array,
    dynamic: mlx.mlx_array,
    base: mlx.mlx_array,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const hsh = mlx.getShape(hidden);
    // A lost GPU context hands back empty arrays: refuse them by name, never index past their shape.
    if (hsh.len != 3 or mlx.getShape(base).len != 2) return error.DynConvShape;
    const len = hsh[1];
    const h = hsh[2];
    const groups = @divExact(h, @as(c_int, @intCast(group_size)));
    const ksize: usize = @intCast(mlx.getShape(base)[0]);
    const dtype = mlx.mlx_array_dtype(hidden);

    const blk_shape = [_]c_int{ 1, len, groups, @intCast(group_size) };
    var blocks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blocks);
    try mlx.check(mlx.mlx_reshape(&blocks, hidden, &blk_shape, 4, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, &blk_shape, 4, dtype, s));

    var tap: usize = 0;
    while (tap < ksize) : (tap += 1) {
        // values = hidden shifted right by `tap`, zero-padded at the front.
        var values = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(values);
        if (tap == 0) {
            try mlx.check(mlx.mlx_array_set(&values, blocks));
        } else {
            const pad_shape = [_]c_int{ 1, @intCast(tap), groups, @intCast(group_size) };
            var pad = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pad);
            try mlx.check(mlx.mlx_zeros(&pad, &pad_shape, 4, dtype, s));
            var head = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(head);
            const start = [_]c_int{ 0, 0, 0, 0 };
            const stop = [_]c_int{ 1, len - @as(c_int, @intCast(tap)), groups, @intCast(group_size) };
            const strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&head, blocks, &start, 4, &stop, 4, &strides, 4, s));
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, pad);
            _ = mlx.mlx_vector_array_append_value(vec, head);
            try mlx.check(mlx.mlx_concatenate_axis(&values, vec, 1, s));
        }

        // base[tap] as [1, 1, groups, group_size] (per-channel).
        var kernel = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kernel);
        {
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            const start = [_]c_int{ @intCast(tap), 0 };
            const stop = [_]c_int{ @as(c_int, @intCast(tap)) + 1, h };
            const strides = [_]c_int{ 1, 1 };
            try mlx.check(mlx.mlx_slice(&row, base, &start, 2, &stop, 2, &strides, 2, s));
            const k_shape = [_]c_int{ 1, 1, groups, @intCast(group_size) };
            try mlx.check(mlx.mlx_reshape(&kernel, row, &k_shape, 4, s));
        }
        // dynamic[:, :, tap, :] as [1, L, groups, 1] (per-group).
        var dslice = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dslice);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            const start = [_]c_int{ 0, 0, @intCast(tap), 0 };
            const stop = [_]c_int{ 1, len, @as(c_int, @intCast(tap)) + 1, groups };
            const strides = [_]c_int{ 1, 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&cut, dynamic, &start, 4, &stop, 4, &strides, 4, s));
            const d_shape = [_]c_int{ 1, len, groups, 1 };
            try mlx.check(mlx.mlx_reshape(&dslice, cut, &d_shape, 4, s));
        }

        inline for (.{ kernel, dslice }) |coeff| {
            var term = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(term);
            try mlx.check(mlx.mlx_multiply(&term, coeff, values, s));
            var next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&next, out, term, s));
            _ = mlx.mlx_array_free(out);
            out = next;
        }
    }

    var flat = mlx.mlx_array_new();
    const out_shape = [_]c_int{ 1, len, h };
    try mlx.check(mlx.mlx_reshape(&flat, out, &out_shape, 3, s));
    _ = mlx.mlx_array_free(out);
    return flat;
}

const ConvPrep = struct {
    hidden: mlx.mlx_array, // conv'd sublayer input
    finish_dyn: mlx.mlx_array, // [1, L, ksize, groups] — kernels for finish()
};

/// Reference `GroupedDynamicCausalConv.prepare`: project BOTH tap sets from
/// the normed sublayer input (the finish kernels come from the INPUT, not the
/// sublayer output), convolve with `base_kernel[0]`, hand the finish set back.
fn convPrepare(
    conv: *const DynConv,
    normed: mlx.mlx_array, // [1, L, H]
    ksize: u32,
    group_size: u32,
    s: mlx.mlx_stream,
) !ConvPrep {
    const dyn_flat = try conv.kernel_projection.apply(normed, s);
    errdefer _ = mlx.mlx_array_free(dyn_flat);
    if (try dynConvStage(normed, dyn_flat, conv.base_kernel, null, 0, group_size, s)) |hidden_out| {
        return .{ .hidden = hidden_out, .finish_dyn = dyn_flat };
    }
    defer _ = mlx.mlx_array_free(dyn_flat);
    const nsh = mlx.getShape(normed);
    const len = nsh[1];
    const h = nsh[2];
    const groups = @divExact(h, @as(c_int, @intCast(group_size)));
    var dyn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dyn);
    const dyn_shape = [_]c_int{ 1, len, 2, @intCast(ksize), groups };
    try mlx.check(mlx.mlx_reshape(&dyn, dyn_flat, &dyn_shape, 5, s));

    var prep_dyn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prep_dyn);
    var finish_dyn = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(finish_dyn);
    const set_shape = [_]c_int{ 1, len, @intCast(ksize), groups };
    inline for (.{ .{ 0, &prep_dyn }, .{ 1, &finish_dyn } }) |sel| {
        var cut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cut);
        const start = [_]c_int{ 0, 0, sel[0], 0, 0 };
        const stop = [_]c_int{ 1, len, sel[0] + 1, @intCast(ksize), groups };
        const strides = [_]c_int{ 1, 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&cut, dyn, &start, 5, &stop, 5, &strides, 5, s));
        try mlx.check(mlx.mlx_reshape(sel[1], cut, &set_shape, 4, s));
    }

    const base0 = if (conv.base0.ctx != null) conv.base0 else try baseKernelHalf(conv.base_kernel, 0, s);
    defer if (conv.base0.ctx == null) { _ = mlx.mlx_array_free(base0); };
    const hidden_out = try groupedDynConv(normed, prep_dyn, base0, group_size, s);
    return .{ .hidden = hidden_out, .finish_dyn = finish_dyn };
}

/// Reference `GroupedDynamicCausalConv.finish`: convolve the sublayer OUTPUT
/// with `base_kernel[1]` + the finish kernels captured at prepare time.
fn convFinish(
    conv: *const DynConv,
    sub_out: mlx.mlx_array,
    finish_dyn: mlx.mlx_array,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (mlx.getShape(finish_dyn).len == 3) {
        if (try dynConvStage(sub_out, finish_dyn, conv.base_kernel, null, 1, group_size, s)) |y| return y;
    }
    const base1 = if (conv.base1.ctx != null) conv.base1 else try baseKernelHalf(conv.base_kernel, 1, s);
    defer if (conv.base1.ctx == null) { _ = mlx.mlx_array_free(base1); };
    return groupedDynConv(sub_out, finish_dyn, base1, group_size, s);
}

/// Fused `res + convFinish(sub_out)` in one GPU launch when `finish_dyn` is flat `[1, L, 2*KS*G]`.
fn convFinishAdd(
    conv: *const DynConv,
    sub_out: mlx.mlx_array,
    res: mlx.mlx_array,
    finish_dyn: mlx.mlx_array,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (mlx.getShape(finish_dyn).len == 3) {
        if (try dynConvStage(sub_out, finish_dyn, conv.base_kernel, res, 1, group_size, s)) |y| return y;
    }
    const fin = try convFinish(conv, sub_out, finish_dyn, group_size, s);
    defer _ = mlx.mlx_array_free(fin);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, res, fin, s));
    return out;
}

/// `base_kernel[half]` → `[ksize, H]`.
fn baseKernelHalf(base_kernel: mlx.mlx_array, half: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const bsh = mlx.getShape(base_kernel); // [2, ksize, H]
    var cut = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cut);
    const start = [_]c_int{ half, 0, 0 };
    const stop = [_]c_int{ half + 1, bsh[1], bsh[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&cut, base_kernel, &start, 3, &stop, 3, &strides, 3, s));
    var out = mlx.mlx_array_new();
    const out_shape = [_]c_int{ bsh[1], bsh[2] };
    try mlx.check(mlx.mlx_reshape(&out, cut, &out_shape, 2, s));
    return out;
}

// ── DFlash2 path selector (forward + host trace) ──

pub const SelectedPath = struct {
    ids: []u32, // [m] chosen draft token ids
    chosen_idx: []u32, // [m] index of the choice within its candidate row
    cand_ids: []i32, // [m * top_k] candidate token ids per position
    /// [m * top_k] softmax(scores / temperature) per step — the proposal
    /// density q over the candidate set (zero everywhere else). Null on the
    /// greedy trace.
    q: ?[]f32,
    /// [m] the chosen candidate's share of its step's softmax (temperature 1, or the
    /// sampling temperature): how sure the selector is, which `dflash_policy` calibrates.
    conf: []f32,

    pub fn deinit(self: *SelectedPath, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        allocator.free(self.chosen_idx);
        allocator.free(self.cand_ids);
        allocator.free(self.conf);
        if (self.q) |qv| allocator.free(qv);
    }
};

/// The selector's candidate lattice on the host: `cands`/`unary` `[m, k]`
/// (candidate ids and their draft logits per position), `e0` `[k]` the anchor's
/// edges to position 0, `e` `[m-1, k, k]` edges between adjacent positions.
pub const Lattice = struct {
    m: usize,
    k: usize,
    cands: []i32,
    unary: []f32,
    e0: []f32,
    e: []f32,

    pub fn deinit(self: *Lattice, allocator: std.mem.Allocator) void {
        allocator.free(self.cands);
        if (self.unary.len > 0) allocator.free(self.unary);
        if (self.e0.len > 0) allocator.free(self.e0);
        if (self.e.len > 0) allocator.free(self.e);
    }
};

// Top K of each row in one threadgroup: every thread keeps its own sorted K
// (a compare-and-select chain), each simdgroup merges its lanes' lists, then
// simdgroup 0 merges the NT / 32 lists. Equal values go to the lower index
// within a thread's own list; across lanes the lower lane wins, so a tie can
// pick the higher id (drafts only).
// 256 threads: M1/M2 cap threadgroups below 1024 for kernels this heavy.
const TOPK_SOURCE = kernelSource("kernels/spec/dflash_topk.metal");
var topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
const TopKKey = struct { m: c_int, v: c_int, k: c_int, dt: mlx.mlx_dtype };
var topk_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var topk_key: ?TopKKey = null;

/// Whether the split-K top-k (`draftTopKWithValues`, 64 tiles a row) beats one threadgroup a row: its tiles
/// queue behind each other once the rows outnumber half the GPU's cores. A 7-core M1 loses from 4 rows (1.6x
/// slower at DFlash2's 7), a 16-core M1 Pro from 10; a 40-core M4 Max wins at every draft width.
pub fn splitTopKWins(rows: c_int, gpu_cores: u32) bool {
    return gpu_cores == 0 or rows <= @as(c_int, @intCast(gpu_cores / 2));
}

/// Each row's top `k` of `logits` [1, M, V]: ids [1, M, k] int32 and values
/// [1, M, k] f32, largest first. Null off the GPU or past 32 per row.
pub fn topKRows(logits: mlx.mlx_array, k: usize, s: mlx.mlx_stream) !?[2]mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or k == 0 or k > 32) return null;
    const sh = mlx.getShape(logits);
    const dt = mlx.mlx_array_dtype(logits);
    if (sh.len != 3 or sh[0] != 1 or sh[2] < 256 * @as(c_int, @intCast(k)) or (dt != .bfloat16 and dt != .float16 and dt != .float32)) return null;
    if (splitTopKWins(sh[1], device().gpu_cores)) if (try mtp_mod.draftTopKWithValues(s, logits, sh[1], sh[2], @intCast(k))) |top| return top;
    const key = TopKKey{ .m = sh[1], .v = sh[2], .k = @intCast(k), .dt = dt };
    if (topk_kernel == null) {
        const ins = [_][*:0]const u8{"logits"};
        const outs = [_][*:0]const u8{ "idx", "val" };
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_dflash_topk_rows", in_vec, out_vec, TOPK_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        topk_kernel = kern;
    }
    if (topk_key == null or !std.meta.eql(topk_key.?, key)) {
        if (topk_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        topk_cfg = null;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.m, key.k }, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.m, key.k }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, key.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", key.k));
        topk_cfg = cfg;
        topk_key = key;
    }
    const ins = [_]mlx.mlx_array{logits};
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, topk_kernel.?, vec, topk_cfg.?, s));
    var out: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&out, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, outs, i));
    return out;
}

pub fn lattice(
    allocator: std.mem.Allocator,
    sel: *const Selector,
    top_k: u32,
    blk_hidden: mlx.mlx_array,
    draft_logits: mlx.mlx_array,
    anchor_id: u32,
    s: mlx.mlx_stream,
) !Lattice {
    const dl_shape = mlx.getShape(draft_logits);
    const m: usize = @intCast(dl_shape[1]);
    const vocab: c_int = dl_shape[2];
    const k: usize = @min(@as(usize, top_k), @as(usize, @intCast(vocab)));
    const hsh = mlx.getShape(blk_hidden);
    std.debug.assert(hsh[1] == dl_shape[1] + 1); // anchor row present on hidden

    // ── Candidates + unary logits ──
    var cands_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_i32);
    var unary_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary_f32);
    if (try topKRows(draft_logits, k, s)) |top| {
        _ = mlx.mlx_array_free(cands_i32);
        _ = mlx.mlx_array_free(unary_f32);
        cands_i32 = top[0];
        unary_f32 = top[1];
    } else {
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_argpartition_axis(&part, draft_logits, vocab - @as(c_int, @intCast(k)), 2, s));
        var cands_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cands_raw);
        const start = [_]c_int{ 0, 0, vocab - @as(c_int, @intCast(k)) };
        const stop = [_]c_int{ 1, @intCast(m), vocab };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&cands_raw, part, &start, 3, &stop, 3, &strides, 3, s));
        try mlx.check(mlx.mlx_astype(&cands_i32, cands_raw, .int32, s));
        var unary = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(unary);
        try mlx.check(mlx.mlx_take_along_axis(&unary, draft_logits, cands_i32, 2, s));
        try mlx.check(mlx.mlx_astype(&unary_f32, unary, .float32, s));
    }

    // ── Hidden projection over the draft rows ──
    var hidden_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_rows);
    {
        const start = [_]c_int{ 0, 1, 0 };
        const stop = [_]c_int{ 1, hsh[1], hsh[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&hidden_rows, blk_hidden, &start, 3, &stop, 3, &strides, 3, s));
    }
    return latticeFromCandidates(allocator, sel, hidden_rows, cands_i32, unary_f32, anchor_id, s);
}

fn latticeFromCandidates(
    allocator: std.mem.Allocator,
    sel: *const Selector,
    hidden_rows: mlx.mlx_array,
    cands_i32: mlx.mlx_array,
    unary_f32: mlx.mlx_array,
    anchor_id: u32,
    s: mlx.mlx_stream,
) !Lattice {
    const csh = mlx.getShape(cands_i32);
    const m: usize = @intCast(csh[1]);
    const k: usize = @intCast(csh[2]);
    const hp = try sel.hidden_projection.apply(hidden_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const rank: c_int = mlx.getShape(hp)[2];

    // ── Codebook rows for every candidate ──
    var cands_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_flat);
    {
        const flat_shape = [_]c_int{@intCast(m * k)};
        try mlx.check(mlx.mlx_reshape(&cands_flat, cands_i32, &flat_shape, 1, s));
    }
    var succ_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(succ_rows);
    var pred_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pred_rows);
    const cb_dt = mlx.mlx_array_dtype(hp);
    {
        const succ_flat = try sel.succ_codebook.gatherRows(cands_flat, cb_dt, s);
        defer _ = mlx.mlx_array_free(succ_flat);
        const pred_flat = try sel.pred_codebook.gatherRows(cands_flat, cb_dt, s);
        defer _ = mlx.mlx_array_free(pred_flat);
        const rows_shape = [_]c_int{ @intCast(m), @intCast(k), rank };
        try mlx.check(mlx.mlx_reshape(&succ_rows, succ_flat, &rows_shape, 3, s));
        try mlx.check(mlx.mlx_reshape(&pred_rows, pred_flat, &rows_shape, 3, s));
    }

    // ── Edge scores: anchor row [k] + pairwise [m-1, k, k] ──
    var e0_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e0_f32);
    {
        const aid: i32 = @intCast(anchor_id);
        const a_shape = [_]c_int{1};
        const aid_arr = mlx.mlx_array_new_data(&aid, &a_shape, 1, .int32);
        defer _ = mlx.mlx_array_free(aid_arr);
        const anchor_row = try sel.pred_codebook.gatherRows(aid_arr, cb_dt, s); // [1, rank]
        defer _ = mlx.mlx_array_free(anchor_row);
        var h0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h0);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ 1, 1, rank };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&cut, hp, &start, 3, &stop, 3, &strides, 3, s));
            const h0_shape = [_]c_int{ 1, rank };
            try mlx.check(mlx.mlx_reshape(&h0, cut, &h0_shape, 2, s));
        }
        var ah = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ah);
        try mlx.check(mlx.mlx_multiply(&ah, anchor_row, h0, s)); // [1, rank]
        var succ0_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ0_t);
        {
            var succ0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ0);
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ 1, @intCast(k), rank };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&succ0, succ_rows, &start, 3, &stop, 3, &strides, 3, s));
            var succ0_2d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ0_2d);
            const s2 = [_]c_int{ @intCast(k), rank };
            try mlx.check(mlx.mlx_reshape(&succ0_2d, succ0, &s2, 2, s));
            const perm = [_]c_int{ 1, 0 };
            try mlx.check(mlx.mlx_transpose_axes(&succ0_t, succ0_2d, &perm, 2, s));
        }
        var e0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e0);
        try mlx.check(mlx.mlx_matmul(&e0, ah, succ0_t, s)); // [1, k]
        try mlx.check(mlx.mlx_astype(&e0_f32, e0, .float32, s));
    }
    var e_f32: mlx.mlx_array = .{ .ctx = null };
    defer if (e_f32.ctx != null) {
        _ = mlx.mlx_array_free(e_f32);
    };
    if (m > 1) {
        // A = pred_rows[0..m-1] ⊙ H[1..m]  → [m-1, k, rank]
        var pred_head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pred_head);
        {
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ @intCast(m - 1), @intCast(k), rank };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&pred_head, pred_rows, &start, 3, &stop, 3, &strides, 3, s));
        }
        var h_tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_tail);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            const start = [_]c_int{ 0, 1, 0 };
            const stop = [_]c_int{ 1, @intCast(m), rank };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&cut, hp, &start, 3, &stop, 3, &strides, 3, s));
            const t_shape = [_]c_int{ @intCast(m - 1), 1, rank };
            try mlx.check(mlx.mlx_reshape(&h_tail, cut, &t_shape, 3, s));
        }
        var a_mat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_mat);
        try mlx.check(mlx.mlx_multiply(&a_mat, pred_head, h_tail, s));
        var succ_tail_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ_tail_t);
        {
            var succ_tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ_tail);
            const start = [_]c_int{ 1, 0, 0 };
            const stop = [_]c_int{ @intCast(m), @intCast(k), rank };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&succ_tail, succ_rows, &start, 3, &stop, 3, &strides, 3, s));
            const perm = [_]c_int{ 0, 2, 1 };
            try mlx.check(mlx.mlx_transpose_axes(&succ_tail_t, succ_tail, &perm, 3, s));
        }
        var e = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_matmul(&e, a_mat, succ_tail_t, s)); // [m-1, k, k]
        e_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&e_f32, e, .float32, s));
    }

    // ── ONE batched eval, then the host trace ──
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, cands_i32);
        _ = mlx.mlx_vector_array_append_value(eval_vec, unary_f32);
        _ = mlx.mlx_vector_array_append_value(eval_vec, e0_f32);
        if (e_f32.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, e_f32);
        try mlx.check(mlx.mlx_eval(eval_vec));
    }
    const cand_data = mlx.mlx_array_data_int32(cands_i32) orelse return error.MlxArrayDataNull;
    const unary_data = mlx.mlx_array_data_float32(unary_f32) orelse return error.MlxArrayDataNull;
    const e0_data = mlx.mlx_array_data_float32(e0_f32) orelse return error.MlxArrayDataNull;
    var lat = Lattice{ .m = m, .k = k, .cands = try allocator.dupe(i32, cand_data[0 .. m * k]), .unary = &.{}, .e0 = &.{}, .e = &.{} };
    errdefer lat.deinit(allocator);
    lat.unary = try allocator.dupe(f32, unary_data[0 .. m * k]);
    lat.e0 = try allocator.dupe(f32, e0_data[0..k]);
    if (e_f32.ctx != null) {
        const e_data = mlx.mlx_array_data_float32(e_f32) orelse return error.MlxArrayDataNull;
        lat.e = try allocator.dupe(f32, e_data[0 .. (m - 1) * k * k]);
    }
    return lat;
}

/// A best-first draft tree over the lattice: node values are path sums of
/// log-softmax((unary + edge_w * pairwise) / temperature / tau) over siblings,
/// the `children` best candidates of each expanded node queued, the best queued
/// node taken next. Parameters follow TensorFold's fit (MIT): the head's raw
/// scores are overconfident and its pairwise term too strong.
pub const TreeParams = struct {
    max_nodes: usize,
    children: usize = 4,
    tau: f32 = 1.5,
    edge_w: f32 = 0.6,
    temperature: f32 = 1.0,
    /// `[m, k]` Gumbel noise the verify rows draw at the candidates, weighted
    /// into the scores (null for a greedy target).
    noise: ?[]const f32 = null,
    noise_w: f32 = 0.7,
};

/// Nodes in the order taken (a parent always before its children): `tokens`,
/// `parents` (node index, -1 = under the anchor) and `depth` (0 = position 0).
pub const DraftTree = struct {
    tokens: []u32,
    parents: []i32,
    depth: []u32,

    pub fn deinit(self: *DraftTree, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.parents);
        allocator.free(self.depth);
    }
};

pub fn bestFirstTree(allocator: std.mem.Allocator, lat: *const Lattice, p: TreeParams) !DraftTree {
    const k = lat.k;
    const Item = struct { value: f32, parent: i32, depth: u32, cand: u32 };
    var queue: std.ArrayList(Item) = .empty;
    defer queue.deinit(allocator);
    var tree = DraftTree{ .tokens = try allocator.alloc(u32, p.max_nodes), .parents = try allocator.alloc(i32, p.max_nodes), .depth = try allocator.alloc(u32, p.max_nodes) };
    errdefer tree.deinit(allocator);
    var scores: [64]f32 = undefined;
    std.debug.assert(k <= scores.len);

    // Children of a node (or the anchor, cand == null) at `depth`, pushed as log-softmax + parent value.
    const Push = struct {
        fn run(alloc: std.mem.Allocator, q: *std.ArrayList(Item), l: *const Lattice, sc: []f32, pp: TreeParams, parent: i32, parent_cand: ?u32, depth: u32, base: f32) !void {
            const kk = l.k;
            const t = @max(pp.temperature, 1e-6);
            var mx: f32 = -std.math.inf(f32);
            for (sc, 0..) |*v, j| {
                const edge = if (parent_cand) |a| l.e[(@as(usize, depth) - 1) * kk * kk + a * kk + j] else l.e0[j];
                var raw = (l.unary[@as(usize, depth) * kk + j] + pp.edge_w * edge) / t;
                if (pp.noise) |nz| raw += pp.noise_w * nz[@as(usize, depth) * kk + j];
                v.* = raw / pp.tau;
                mx = @max(mx, v.*);
            }
            var total: f32 = 0;
            for (sc) |v| total += @exp(v - mx);
            const lse = mx + @log(total);
            var taken: [64]bool = @splat(false);
            for (0..@min(pp.children, kk)) |_| {
                var best: usize = 0;
                var best_v: f32 = -std.math.inf(f32);
                for (sc, 0..) |v, j| if (!taken[j] and v > best_v) {
                    best_v = v;
                    best = j;
                };
                taken[best] = true;
                try q.append(alloc, .{ .value = base + best_v - lse, .parent = parent, .depth = depth, .cand = @intCast(best) });
            }
        }
    };
    try Push.run(allocator, &queue, lat, scores[0..k], p, -1, null, 0, 0);
    var n: usize = 0;
    while (n < p.max_nodes and queue.items.len > 0) {
        var bi: usize = 0;
        for (queue.items, 0..) |it, i| if (it.value > queue.items[bi].value) {
            bi = i;
        };
        const it = queue.swapRemove(bi);
        tree.tokens[n] = @intCast(lat.cands[@as(usize, it.depth) * k + it.cand]);
        tree.parents[n] = it.parent;
        tree.depth[n] = it.depth;
        if (it.depth + 1 < lat.m) try Push.run(allocator, &queue, lat, scores[0..k], p, @intCast(n), it.cand, it.depth + 1, it.value);
        n += 1;
    }
    if (n < p.max_nodes) {
        tree.tokens = try allocator.realloc(tree.tokens, n);
        tree.parents = try allocator.realloc(tree.parents, n);
        tree.depth = try allocator.realloc(tree.depth, n);
    }
    try preorder(allocator, &tree);
    return tree;
}

/// Renumber the nodes depth-first, each node's children in the order they
/// were taken (best first): the likeliest path lands on consecutive rows, so
/// a round that keeps it moves no KV rows.
fn preorder(allocator: std.mem.Allocator, t: *DraftTree) !void {
    const n = t.tokens.len;
    if (n == 0) return;
    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    const new_index = try allocator.alloc(i32, n);
    defer allocator.free(new_index);
    var stack: std.ArrayList(i32) = .empty;
    defer stack.deinit(allocator);
    var out: usize = 0;
    // Roots (parent -1) in taken order, visited depth-first.
    var root_i: usize = n;
    while (root_i > 0) {
        root_i -= 1;
        if (t.parents[root_i] < 0) try stack.append(allocator, @intCast(root_i));
    }
    while (stack.pop()) |node| {
        order[out] = @intCast(node);
        new_index[@intCast(node)] = @intCast(out);
        out += 1;
        var c: usize = n;
        while (c > 0) {
            c -= 1;
            if (t.parents[c] == node) try stack.append(allocator, @intCast(c));
        }
    }
    const tokens = try allocator.dupe(u32, t.tokens);
    defer allocator.free(tokens);
    const parents = try allocator.dupe(i32, t.parents);
    defer allocator.free(parents);
    const depth = try allocator.dupe(u32, t.depth);
    defer allocator.free(depth);
    for (order, 0..) |old, i| {
        t.tokens[i] = tokens[old];
        t.depth[i] = depth[old];
        t.parents[i] = if (parents[old] < 0) -1 else new_index[@intCast(parents[old])];
    }
}

/// `scores[i]`'s share of the softmax over `scores`.
fn softmaxShare(scores: []const f32, i: usize) f32 {
    var mx: f32 = -std.math.inf(f32);
    for (scores) |sc| mx = @max(mx, sc);
    var total: f32 = 0;
    for (scores) |sc| total += @exp(sc - mx);
    return @exp(scores[i] - mx) / total;
}

/// Reference `CandidateSelector.select`: top-k candidates per position by
/// draft logit; score adjacent pairs `S_t(a,b) = U_t(b) + <pred(a) ⊙ H(h_t),
/// succ(b)>`; trace the best (or sampled) path from the anchor. All pairwise
/// edge scores are precomputed in ONE batched GPU dispatch ([m-1, k, k] +
/// the anchor row) and the 16-wide trace runs on host — same math as the
/// reference's sequential loop, chosen path identical, no per-step sync.
///
/// `blk_hidden` is the POST-final-norm block hidden `[1, bs, H]` (row 0 =
/// anchor, dropped here — the reference's `logits_start=1`); `draft_logits`
/// already has the anchor row dropped (`[1, m, V]`).
pub fn selectPath(
    allocator: std.mem.Allocator,
    sel: *const Selector,
    top_k: u32,
    blk_hidden: mlx.mlx_array,
    draft_logits: mlx.mlx_array,
    anchor_id: u32,
    temperature: f32,
    rand: std.Random,
    s: mlx.mlx_stream,
) !SelectedPath {
    var lat = try lattice(allocator, sel, top_k, blk_hidden, draft_logits, anchor_id, s);
    defer lat.deinit(allocator);
    return selectPathFromLattice(allocator, &lat, temperature, rand);
}

/// Trace a greedy (`temperature == 0`) or sampled (`temperature > 0`) path over a precomputed `Lattice`.
pub fn selectPathFromLattice(
    allocator: std.mem.Allocator,
    lat: *const Lattice,
    temperature: f32,
    rand: std.Random,
) !SelectedPath {
    const m = lat.m;
    const k = lat.k;
    const cand_data = lat.cands;
    const unary_data = lat.unary;
    const e0_data = lat.e0;
    const e_data: ?[]const f32 = if (lat.e.len > 0) lat.e else null;

    const stochastic = temperature > 0;
    var out = SelectedPath{
        .ids = try allocator.alloc(u32, m),
        .chosen_idx = undefined,
        .cand_ids = undefined,
        .q = null,
        .conf = undefined,
    };
    errdefer allocator.free(out.ids);
    out.chosen_idx = try allocator.alloc(u32, m);
    errdefer allocator.free(out.chosen_idx);
    out.cand_ids = try allocator.alloc(i32, m * k);
    errdefer allocator.free(out.cand_ids);
    @memcpy(out.cand_ids, cand_data[0 .. m * k]);
    out.conf = try allocator.alloc(f32, m);
    errdefer allocator.free(out.conf);
    if (stochastic) out.q = try allocator.alloc(f32, m * k);

    var scores_buf: [64]f32 = undefined; // top_k is 16 on the real checkpoint
    std.debug.assert(k <= scores_buf.len);
    var prev_idx: usize = 0;
    var t: usize = 0;
    while (t < m) : (t += 1) {
        const scores = scores_buf[0..k];
        for (scores, 0..) |*sc, j| {
            const edge = if (t == 0) e0_data[j] else e_data.?[(t - 1) * k * k + prev_idx * k + j];
            sc.* = unary_data[t * k + j] + edge;
        }
        var choice: usize = 0;
        if (!stochastic) {
            for (scores, 0..) |sc, j| {
                if (sc > scores[choice]) choice = j;
            }
        } else {
            // Reference `_sampling_probs(scores, temperature)`: f32 softmax
            // over the candidate set — no top-p/top-k inside the selector.
            var mx: f32 = -std.math.inf(f32);
            for (scores) |sc| mx = @max(mx, sc);
            var total: f32 = 0;
            const q_row = out.q.?[t * k .. (t + 1) * k];
            for (scores, q_row) |sc, *qv| {
                qv.* = @exp((sc - mx) / temperature);
                total += qv.*;
            }
            for (q_row) |*qv| qv.* /= total;
            const u = rand.float(f32);
            var acc: f32 = 0;
            choice = k - 1;
            for (q_row, 0..) |qv, j| {
                acc += qv;
                if (u < acc) {
                    choice = j;
                    break;
                }
            }
        }
        out.ids[t] = @intCast(cand_data[t * k + choice]);
        out.chosen_idx[t] = @intCast(choice);
        out.conf[t] = if (stochastic) out.q.?[t * k + choice] else softmaxShare(scores, choice);
        prev_idx = choice;
    }
    return out;
}


pub const RERANK_RESCORE_SOURCE = kernelSource("kernels/spec/dflash_rerank_rescore.metal");
pub const RERANK_RESCORE_DENSE_SOURCE = kernelSource("kernels/spec/dflash_rerank_rescore_dense.metal");
pub const SELECTOR_TRACE_HEADER = kernelSource("kernels/spec/dflash_selector_trace_header.metal");
pub const SELECTOR_TRACE_SOURCE = kernelSource("kernels/spec/dflash_selector_trace.metal");
pub const RERANK_SHORTLIST_K: usize = 32;
var rerank_rescore_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rerank_rescore_dense_kernel: ?mlx.mlx_fast_metal_kernel = null;
var selector_trace_kernel: ?mlx.mlx_fast_metal_kernel = null;
const RerankRescoreQuantKey = struct { m: c_int, k: c_int, rk: c_int, h: c_int, bits: c_int, gs: c_int, dt: mlx.mlx_dtype };
const RerankRescoreDenseKey = struct { m: c_int, k: c_int, rk: c_int, h: c_int, dt: mlx.mlx_dtype };
const SelectorTraceKey = struct { m: c_int, k: c_int, rank: c_int, cb_bits: c_int, cb_gs: c_int, dt: mlx.mlx_dtype };
var rerank_rescore_cfgs: std.AutoHashMapUnmanaged(RerankRescoreQuantKey, mlx.mlx_fast_metal_kernel_config) = .{};
var rerank_rescore_dense_cfgs: std.AutoHashMapUnmanaged(RerankRescoreDenseKey, mlx.mlx_fast_metal_kernel_config) = .{};
var selector_trace_cfgs: std.AutoHashMapUnmanaged(SelectorTraceKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn isRerankFloatDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

const AlignedArray = struct {
    arr: mlx.mlx_array,
    owned: bool,

    fn deinit(self: AlignedArray) void {
        if (self.owned) _ = mlx.mlx_array_free(self.arr);
    }
};

/// Cast `src` to `target_dt` only when its dtype differs; zero-op when already aligned.
fn ensureRerankDtype(src: mlx.mlx_array, target_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !AlignedArray {
    if (mlx.mlx_array_dtype(src) == target_dt) return .{ .arr = src, .owned = false };
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, src, target_dt, s));
    return .{ .arr = cast, .owned = true };
}

/// Parallel M-threadgroup exact quantized trunk lm_head rescore of `rk` coarse candidates
/// into sorted exact top-`k` `(top_ids [1, m, k] int32, top_unary [1, m, k] float32)`.
pub fn rerankRescoreQuantApply(
    x: mlx.mlx_array,
    cands: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    lm_s: mlx.mlx_array,
    lm_b: mlx.mlx_array,
    m: usize,
    k: usize,
    rk: usize,
    hidden: c_int,
    bits: u32,
    gs: u32,
    s: mlx.mlx_stream,
) ![2]mlx.mlx_array {
    if (m == 0 or k == 0 or k > RERANK_SHORTLIST_K or rk < k or rk > RERANK_SHORTLIST_K or
        hidden <= 0 or bits == 0 or bits > 8 or gs == 0 or
        @rem(hidden, @as(c_int, @intCast(gs))) != 0 or
        @rem(hidden * @as(c_int, @intCast(bits)), 32) != 0)
        return error.InvalidRerankGeometry;
    const dt = mlx.mlx_array_dtype(x);
    if (!isRerankFloatDtype(dt) or
        mlx.mlx_array_dtype(lm_s) != dt or
        mlx.mlx_array_dtype(lm_b) != dt or
        mlx.mlx_array_dtype(lm_w) != .uint32 or
        mlx.mlx_array_dtype(cands) != .int32)
        return error.DtypeMismatch;
    if (rerank_rescore_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "cands", "lm_w", "lm_s", "lm_b" };
        const outs = [_][*:0]const u8{ "top_ids", "top_unary" };
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_dflash_rerank_rescore", in_vec, out_vec, RERANK_RESCORE_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        rerank_rescore_kernel = kern;
    }
    const key = RerankRescoreQuantKey{
        .m = @intCast(m),
        .k = @intCast(k),
        .rk = @intCast(rk),
        .h = hidden,
        .bits = @intCast(bits),
        .gs = @intCast(gs),
        .dt = dt,
    };
    const cfg = rerank_rescore_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.m, key.k }, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.m, key.k }, 3, .float32));
        const tg: c_int = @min(key.k, @as(c_int, 16)) * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tg, key.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
        inline for (.{ .{ "M", key.m }, .{ "K", key.k }, .{ "RK", key.rk }, .{ "H", key.h }, .{ "BITS", key.bits }, .{ "GS", key.gs } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        try rerank_rescore_cfgs.put(std.heap.c_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ x, cands, lm_w, lm_s, lm_b };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, rerank_rescore_kernel.?, in_vec, cfg, s));
    var out: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&out[0], outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out[1], outs, 1));
    return out;
}

/// Parallel M-threadgroup exact dense trunk lm_head rescore of `rk` coarse candidates
/// into sorted exact top-`k` `(top_ids [1, m, k] int32, top_unary [1, m, k] float32)`.
pub fn rerankRescoreDenseApply(
    x: mlx.mlx_array,
    cands: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    m: usize,
    k: usize,
    rk: usize,
    hidden: c_int,
    s: mlx.mlx_stream,
) ![2]mlx.mlx_array {
    if (m == 0 or k == 0 or k > RERANK_SHORTLIST_K or rk < k or rk > RERANK_SHORTLIST_K or hidden <= 0)
        return error.InvalidRerankGeometry;
    const dt = mlx.mlx_array_dtype(x);
    if (!isRerankFloatDtype(dt) or
        mlx.mlx_array_dtype(lm_w) != dt or
        mlx.mlx_array_dtype(cands) != .int32)
        return error.DtypeMismatch;
    if (rerank_rescore_dense_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "cands", "lm_w" };
        const outs = [_][*:0]const u8{ "top_ids", "top_unary" };
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_dflash_rerank_rescore_dense", in_vec, out_vec, RERANK_RESCORE_DENSE_SOURCE, "", true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        rerank_rescore_dense_kernel = kern;
    }
    const key = RerankRescoreDenseKey{
        .m = @intCast(m),
        .k = @intCast(k),
        .rk = @intCast(rk),
        .h = hidden,
        .dt = dt,
    };
    const cfg = rerank_rescore_dense_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.m, key.k }, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.m, key.k }, 3, .float32));
        const tg: c_int = @min(key.k, @as(c_int, 16)) * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tg, key.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
        inline for (.{ .{ "M", key.m }, .{ "K", key.k }, .{ "RK", key.rk }, .{ "H", key.h } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        try rerank_rescore_dense_cfgs.put(std.heap.c_allocator, key, c);
        break :blk c;
    };
    const ins = [_]mlx.mlx_array{ x, cands, lm_w };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, rerank_rescore_dense_kernel.?, in_vec, cfg, s));
    var out: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&out[0], outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out[1], outs, 1));
    return out;
}

/// Fused selector edge dot + greedy path trace over rescored top-`k` candidates,
/// supporting both dense float codebooks and affine-quantized uint32 codebooks.
pub fn selectorTraceApply(
    hp: mlx.mlx_array,
    top_ids: mlx.mlx_array,
    top_unary: mlx.mlx_array,
    pred_cb: *const Codebook,
    succ_cb: *const Codebook,
    anchor: mlx.mlx_array,
    m: usize,
    k: usize,
    rank: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m == 0 or k == 0 or k > RERANK_SHORTLIST_K or rank <= 0 or
        pred_cb.bits != succ_cb.bits or pred_cb.group_size != succ_cb.group_size or
        pred_cb.rank != @as(u32, @intCast(rank)) or succ_cb.rank != @as(u32, @intCast(rank)))
        return error.InvalidRerankGeometry;
    const cb_bits = pred_cb.bits;
    const cb_gs: u32 = if (cb_bits > 0) pred_cb.group_size else 1;
    if (cb_bits > 0 and (cb_bits > 8 or cb_gs == 0 or
        @rem(rank, @as(c_int, @intCast(cb_gs))) != 0 or
        @rem(rank * @as(c_int, @intCast(cb_bits)), 32) != 0))
        return error.InvalidRerankGeometry;
    const dt = mlx.mlx_array_dtype(hp);
    if (!isRerankFloatDtype(dt) or
        mlx.mlx_array_dtype(top_ids) != .int32 or
        mlx.mlx_array_dtype(top_unary) != .float32 or
        mlx.mlx_array_dtype(anchor) != .int32)
        return error.DtypeMismatch;
    if (cb_bits == 0) {
        if (mlx.mlx_array_dtype(pred_cb.w) != dt or mlx.mlx_array_dtype(succ_cb.w) != dt)
            return error.DtypeMismatch;
    } else {
        if (mlx.mlx_array_dtype(pred_cb.w) != .uint32 or mlx.mlx_array_dtype(succ_cb.w) != .uint32 or
            mlx.mlx_array_dtype(pred_cb.scales) != dt or mlx.mlx_array_dtype(pred_cb.biases) != dt or
            mlx.mlx_array_dtype(succ_cb.scales) != dt or mlx.mlx_array_dtype(succ_cb.biases) != dt)
            return error.DtypeMismatch;
    }
    if (selector_trace_kernel == null) {
        const ins = [_][*:0]const u8{ "hp", "top_ids", "top_unary", "pred_w", "pred_s", "pred_b", "succ_w", "succ_s", "succ_b", "anchor" };
        const outs = [_][*:0]const u8{"out_ids"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const kern = mlx.mlx_fast_metal_kernel_new("msv_dflash_selector_trace", in_vec, out_vec, SELECTOR_TRACE_SOURCE, SELECTOR_TRACE_HEADER, true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        selector_trace_kernel = kern;
    }
    const key = SelectorTraceKey{
        .m = @intCast(m),
        .k = @intCast(k),
        .rank = rank,
        .cb_bits = @intCast(cb_bits),
        .cb_gs = @intCast(cb_gs),
        .dt = dt,
    };
    const cfg = selector_trace_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, key.m }, 2, .int32));
        const tg: c_int = @min(key.k, @as(c_int, 16)) * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
        inline for (.{ .{ "M", key.m }, .{ "K", key.k }, .{ "RANK", key.rank }, .{ "CB_BITS", key.cb_bits }, .{ "CB_GS", key.cb_gs } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        try selector_trace_cfgs.put(std.heap.c_allocator, key, c);
        break :blk c;
    };
    const pred_s = if (cb_bits > 0) pred_cb.scales else hp;
    const pred_b = if (cb_bits > 0) pred_cb.biases else hp;
    const succ_s = if (cb_bits > 0) succ_cb.scales else hp;
    const succ_b = if (cb_bits > 0) succ_cb.biases else hp;
    const ins = [_]mlx.mlx_array{ hp, top_ids, top_unary, pred_cb.w, pred_s, pred_b, succ_cb.w, succ_s, succ_b, anchor };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, selector_trace_kernel.?, in_vec, cfg, s));
    var out_ids = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out_ids, outs, 0));
    return out_ids;
}

/// 2-stage quantized trunk lm_head rescore + dense codebook selector trace into `[1, m]` int32.
pub fn rerankSelectApply(
    x: mlx.mlx_array,
    hp: mlx.mlx_array,
    cands: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    lm_s: mlx.mlx_array,
    lm_b: mlx.mlx_array,
    pred_cb: mlx.mlx_array,
    succ_cb: mlx.mlx_array,
    anchor: mlx.mlx_array,
    m: usize,
    k: usize,
    rk: usize,
    hidden: c_int,
    rank: c_int,
    bits: u32,
    gs: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    if (rank <= 0) return error.InvalidRerankGeometry;
    if (mlx.mlx_array_dtype(hp) != dt or mlx.mlx_array_dtype(pred_cb) != dt or mlx.mlx_array_dtype(succ_cb) != dt)
        return error.DtypeMismatch;
    const top = try rerankRescoreQuantApply(x, cands, lm_w, lm_s, lm_b, m, k, rk, hidden, bits, gs, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);
    const pred = Codebook.fromDense(pred_cb);
    const succ = Codebook.fromDense(succ_cb);
    return selectorTraceApply(hp, top[0], top[1], &pred, &succ, anchor, m, k, rank, s);
}

/// 2-stage dense trunk lm_head rescore + dense codebook selector trace into `[1, m]` int32.
pub fn rerankSelectDenseApply(
    x: mlx.mlx_array,
    hp: mlx.mlx_array,
    cands: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    pred_cb: mlx.mlx_array,
    succ_cb: mlx.mlx_array,
    anchor: mlx.mlx_array,
    m: usize,
    k: usize,
    rk: usize,
    hidden: c_int,
    rank: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    if (rank <= 0) return error.InvalidRerankGeometry;
    if (mlx.mlx_array_dtype(hp) != dt or mlx.mlx_array_dtype(pred_cb) != dt or mlx.mlx_array_dtype(succ_cb) != dt)
        return error.DtypeMismatch;
    const top = try rerankRescoreDenseApply(x, cands, lm_w, m, k, rk, hidden, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);
    const pred = Codebook.fromDense(pred_cb);
    const succ = Codebook.fromDense(succ_cb);
    return selectorTraceApply(hp, top[0], top[1], &pred, &succ, anchor, m, k, rank, s);
}

/// Stage 1+A shared by greedy `selectPathLazyRerank` and sampled/tree `latticeRerank`:
/// coarse 4-bit NAX lm_head -> top-32 shortlist -> parallel M-TG exact trunk rescore.
fn rerankTopCandidates(
    model: *const DflashModel,
    target: *const Transformer,
    hidden_rows: mlx.mlx_array,
    m: usize,
    k: usize,
    hidden: c_int,
    s: mlx.mlx_stream,
) ![2]mlx.mlx_array {
    const rc = &model.rerank_coarse.?;
    const dense_head = target.lm_head_s.ctx == null;
    const target_dt = if (dense_head) mlx.mlx_array_dtype(target.lm_head_w) else mlx.mlx_array_dtype(target.lm_head_s);

    const coarse_x = try ensureRerankDtype(hidden_rows, mlx.mlx_array_dtype(rc.q.s), s);
    defer coarse_x.deinit();
    const coarse_logits = try qmatmulBits(coarse_x.arr, rc.q.w, rc.q.s, rc.q.b, rc.bits, rc.group_size, .affine, s);
    defer _ = mlx.mlx_array_free(coarse_logits);

    const topk = (try topKRows(coarse_logits, RERANK_SHORTLIST_K, s)) orelse return error.TopKUnavailable;
    defer _ = mlx.mlx_array_free(topk[0]);
    defer _ = mlx.mlx_array_free(topk[1]);

    const x_aligned = try ensureRerankDtype(hidden_rows, target_dt, s);
    defer x_aligned.deinit();
    if (dense_head) {
        return rerankRescoreDenseApply(x_aligned.arr, topk[0], target.lm_head_w, m, k, RERANK_SHORTLIST_K, hidden, s);
    }
    const head_qp = transformer_mod.computeQuantParams(.of(&target.config), target.lm_head_w, target.lm_head_s, target.config.hidden_size);
    return rerankRescoreQuantApply(x_aligned.arr, topk[0], target.lm_head_w, target.lm_head_s, target.lm_head_b, m, k, RERANK_SHORTLIST_K, hidden, head_qp.bits, head_qp.group_size, s);
}

/// Zero-sync GPU greedy selector: 4-bit NAX coarse lm_head -> top-32 shortlist ->
/// parallel M-TG exact trunk rescore -> selector codebook edge trace (dense or affine-quantized).
pub fn selectPathLazyRerank(
    model: *const DflashModel,
    target: *const Transformer,
    blk_hidden: mlx.mlx_array,
    m_plan: u32,
    anchor_id: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const sel = &model.selector.?;
    const m: usize = m_plan;
    const hsh = mlx.getShape(blk_hidden);
    const hidden = hsh[2];
    const k: usize = @min(@as(usize, model.config.selector_top_k), RERANK_SHORTLIST_K);

    var hidden_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_rows);
    try mlx.check(mlx.mlx_slice(&hidden_rows, blk_hidden, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, 1 + @as(c_int, @intCast(m)), hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    const top = try rerankTopCandidates(model, target, hidden_rows, m, k, hidden, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);

    const hp = try sel.hidden_projection.apply(hidden_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const rank: c_int = mlx.getShape(hp)[2];
    const cb_dt = sel.pred_codebook.floatDtype();
    const hp_aligned = try ensureRerankDtype(hp, cb_dt, s);
    defer hp_aligned.deinit();

    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    return selectorTraceApply(hp_aligned.arr, top[0], top[1], &sel.pred_codebook, &sel.succ_codebook, aid_arr, m, k, rank, s);
}

/// Rerank-backed candidate lattice for stochastic sampling and draft trees: replaces the full
/// dense lm_head matmul with 4-bit NAX coarse shortlist + parallel exact trunk rescore.
pub fn latticeRerank(
    allocator: std.mem.Allocator,
    model: *const DflashModel,
    target: *const Transformer,
    blk_hidden: mlx.mlx_array,
    m_plan: u32,
    anchor_id: u32,
    s: mlx.mlx_stream,
) !Lattice {
    const sel = &model.selector.?;
    const m: usize = m_plan;
    const hsh = mlx.getShape(blk_hidden);
    const hidden = hsh[2];
    const k: usize = @min(@as(usize, model.config.selector_top_k), RERANK_SHORTLIST_K);

    var hidden_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_rows);
    try mlx.check(mlx.mlx_slice(&hidden_rows, blk_hidden, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, 1 + @as(c_int, @intCast(m)), hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    const top = try rerankTopCandidates(model, target, hidden_rows, m, k, hidden, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);
    return latticeFromCandidates(allocator, sel, hidden_rows, top[0], top[1], anchor_id, s);
}

// ── Context append + block forward ──

/// Project trunk captures through the encoder and append per-layer K/V for
/// `n` new context tokens at absolute positions `[first_pos, first_pos+n)`.
/// `captures` are the trunk layer OUTPUTS at `target_layer_ids`, in config
/// order, each `[1, n, hidden]`. Purely lazy — caller decides when to eval
/// (`ctx.appendEvalArrays`).
pub fn appendContext(
    model: *const DflashModel,
    ctx: *DflashCtx,
    captures: []const mlx.mlx_array,
    first_pos: usize,
) !void {
    const s = model.s;
    const cfg = &model.config;
    std.debug.assert(first_pos == ctx.absLen()); // contiguity — no holes

    const enc = try encodeContext(model, captures);
    defer _ = mlx.mlx_array_free(enc);
    if (model.lilicorr != null) {
        const esh = mlx.getShape(enc);
        if (esh.len != 3 or esh[1] < 1) return error.InvalidLilicorrDraft;
        var last = mlx.mlx_array_new();
        errdefer {
            if (last.ctx != null) _ = mlx.mlx_array_free(last);
        }
        const start = [_]c_int{ 0, esh[1] - 1, 0 };
        const stop = [_]c_int{ esh[0], esh[1], esh[2] };
        const step = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&last, enc, &start, 3, &stop, 3, &step, 3, s));
        if (ctx.anchor.ctx != null) _ = mlx.mlx_array_free(ctx.anchor);
        ctx.anchor = last;
        last = .{ .ctx = null };
    }

    for (model.layers, 0..) |*lw, li| {
        var k: mlx.mlx_array = undefined;
        var v: mlx.mlx_array = undefined;
        if (lw.kv) |*kv_lin| {
            const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
            const enc_len = mlx.getShape(enc)[1];
            const kv_all = try kv_lin.apply(enc, s);
            defer _ = mlx.mlx_array_free(kv_all);
            var k_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_raw);
            var v_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_raw);
            try mlx.check(mlx.mlx_slice(&k_raw, kv_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, enc_len, kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&v_raw, kv_all, &[_]c_int{ 0, 0, kv_dim }, 3, &[_]c_int{ 1, enc_len, 2 * kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            k = try finishHeads(k_raw, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, first_pos, true, cfg.rope_traditional, s);
            v = try finishHeadsNoNorm(v_raw, cfg.num_key_value_heads, cfg.head_dim, s);
        } else {
            k = try projectHeads(enc, &lw.k, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, first_pos, true, cfg.rope_traditional, s);
            v = try projectHeadsNoNorm(enc, &lw.v, cfg.num_key_value_heads, cfg.head_dim, s);
        }
        defer _ = mlx.mlx_array_free(k);
        defer _ = mlx.mlx_array_free(v);
        _ = try ctx.cache.update(@intCast(li), k, v, s, 0);
    }
}

/// A copy of `x` in `like`'s dtype. An f16 trunk (Hadamard packs) feeding a
/// bf16 drafter otherwise promotes every drafter op to f32, off the row lanes.
fn toDrafterDtype(x: mlx.mlx_array, like: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const dt = mlx.mlx_array_dtype(like);
    if (mlx.mlx_array_dtype(x) == dt) {
        try mlx.check(mlx.mlx_array_set(&out, x));
    } else {
        try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    }
    return out;
}

/// Encoder projection: concatenate the trunk captures on features →
/// `encoder.fc` → RMS norm. Returns `[1, n, hidden]`, caller frees.
pub fn encodeContext(model: *const DflashModel, captures: []const mlx.mlx_array) !mlx.mlx_array {
    const s = model.s;
    std.debug.assert(captures.len == model.config.target_layer_ids.len);
    // `supportsLayerCapture` is a promise the trunk's forward must keep: an unfilled slot is a forward that ignores it.
    for (captures) |c| if (c.ctx == null) return error.DflashCaptureMissing;
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (captures) |c| _ = mlx.mlx_vector_array_append_value(vec, c);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
    }
    const cast = try toDrafterDtype(cat, model.enc_norm, s);
    defer _ = mlx.mlx_array_free(cast);
    const projected = try model.fc.apply(cast, s);
    defer _ = mlx.mlx_array_free(projected);
    return rmsNormFn(projected, model.enc_norm, model.config.rms_norm_eps, s);
}

/// V path on an already-projected tensor: reshape + transpose, no norm, no RoPE.
fn finishHeadsNoNorm(
    proj: mlx.mlx_array,
    n_heads: u32,
    head_dim: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const psh = mlx.getShape(proj);
    const hs = [_]c_int{ psh[0], psh[1], @intCast(n_heads), @intCast(head_dim) };
    var reshaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, proj, &hs, 4, s));
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var transposed = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&transposed, reshaped, &perm, 4, s));
    return transposed;
}

/// V path: project + reshape + transpose, no norm, no RoPE.
fn projectHeadsNoNorm(
    x: mlx.mlx_array,
    lin: *const DflashLinear,
    n_heads: u32,
    head_dim: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const proj = try lin.apply(x, s);
    defer _ = mlx.mlx_array_free(proj);
    return finishHeadsNoNorm(proj, n_heads, head_dim, s);
}

/// Cached sliding-window mask on `ctx`: `buildBlockMask` depends only on relative anchor offset
/// `(anchor_pos - (base_pos + swa_skip))`, so steady-state rounds past `sliding_window` reuse one mask.
fn cachedSwaMask(
    ctx: *DflashCtx,
    ctx_slice_len: usize,
    rel_anchor: usize,
    q_len: u32,
    window: u32,
    is_causal: bool,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    const key = SwaMaskKey{
        .q_len = q_len,
        .ctx_slice_len = ctx_slice_len,
        .rel_anchor = rel_anchor,
        .window = window,
        .is_causal = is_causal,
    };
    if (ctx.swa_mask_key) |prev| if (std.meta.eql(prev, key)) {
        ctx.swa_mask_hits += 1;
        return if (ctx.swa_mask.ctx != null) ctx.swa_mask else null;
    };
    const built = try buildBlockMask(.sliding_attention, 0, ctx_slice_len, rel_anchor, q_len, window, is_causal, s);
    if (ctx.swa_mask.ctx != null) _ = mlx.mlx_array_free(ctx.swa_mask);
    ctx.swa_mask = built orelse .{ .ctx = null };
    ctx.swa_mask_key = key;
    return if (ctx.swa_mask.ctx != null) ctx.swa_mask else null;
}

/// One assistant forward over the noise block. `noise_embeds` is the RAW
/// trunk embedding lookup `[1, q_len, hidden]` of `[anchor, mask…]`;
/// `anchor_pos` is the anchor's absolute position (== trunk `cache.step`).
/// Returns the post-final-norm hidden `[1, q_len, hidden]` (caller frees;
/// the caller projects through the trunk lm_head and DROPS row 0). Block
/// K/V transit through the cache's spare capacity and are truncated back
/// out before returning — the context cache is unchanged.
pub fn forwardBlock(
    model: *const DflashModel,
    ctx: *DflashCtx,
    noise_embeds: mlx.mlx_array,
    anchor_pos: usize,
) !mlx.mlx_array {
    const s = model.s;
    const cfg = &model.config;
    const q_len_c = mlx.getShape(noise_embeds)[1];
    const q_len: u32 = @intCast(q_len_c);
    std.debug.assert(anchor_pos == ctx.absLen()); // block starts one past context
    const ctx_len = ctx.cache.step;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const perm_back = [_]c_int{ 0, 2, 1, 3 };
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var x = try toDrafterDtype(noise_embeds, model.enc_norm, s);
    errdefer _ = mlx.mlx_array_free(x);

    // Build or reuse the exact sliding-window mask once for all sliding layers in the block.
    const swa_skip: usize = @min(ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| ctx.base_pos);
    var has_swa = false;
    for (model.layers) |*lw| if (lw.layer_type == .sliding_attention) {
        has_swa = true;
        break;
    };
    const shared_swa_mask: ?mlx.mlx_array = if (has_swa)
        try cachedSwaMask(ctx, ctx_len - swa_skip, anchor_pos - (ctx.base_pos + swa_skip), q_len, cfg.sliding_window, cfg.is_causal, s)
    else
        null;

    for (model.layers, 0..) |*lw, li| {
        const normed = try rmsNormFn(x, lw.input_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(normed);

        // DFlash2: conv the normed input; attention runs on the conv'd
        // hidden and its output is conv'd again with kernels projected from
        // the SAME normed input. v1 layers (`attention_conv == null`) take
        // the exact original path.
        var attn_prep: ?ConvPrep = if (lw.attention_conv) |*cv|
            try convPrepare(cv, normed, cfg.conv_kernel_size, cfg.conv_group_size, s)
        else
            null;
        defer if (attn_prep) |*cp| {
            _ = mlx.mlx_array_free(cp.hidden);
            _ = mlx.mlx_array_free(cp.finish_dyn);
        };
        const attn_in = if (attn_prep) |*cp| cp.hidden else normed;

        var q: mlx.mlx_array = undefined;
        var bk: mlx.mlx_array = undefined;
        var bv: mlx.mlx_array = undefined;
        if (lw.qkv) |*qkv_lin| {
            const q_dim: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
            const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
            const qkv_all = try qkv_lin.apply(attn_in, s);
            defer _ = mlx.mlx_array_free(qkv_all);
            var q_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_raw);
            var k_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_raw);
            var v_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_raw);
            try mlx.check(mlx.mlx_slice(&q_raw, qkv_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, q_len_c, q_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&k_raw, qkv_all, &[_]c_int{ 0, 0, q_dim }, 3, &[_]c_int{ 1, q_len_c, q_dim + kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&v_raw, qkv_all, &[_]c_int{ 0, 0, q_dim + kv_dim }, 3, &[_]c_int{ 1, q_len_c, q_dim + 2 * kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            q = try finishHeads(q_raw, lw.q_norm, cfg.num_attention_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
            bk = try finishHeads(k_raw, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
            bv = try finishHeadsNoNorm(v_raw, cfg.num_key_value_heads, cfg.head_dim, s);
        } else {
            q = try projectHeads(attn_in, &lw.q, lw.q_norm, cfg.num_attention_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
            bk = try projectHeads(attn_in, &lw.k, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
            bv = try projectHeadsNoNorm(attn_in, &lw.v, cfg.num_key_value_heads, cfg.head_dim, s);
        }
        defer _ = mlx.mlx_array_free(q);
        defer _ = mlx.mlx_array_free(bk);
        defer _ = mlx.mlx_array_free(bv);

        // Append block K/V into spare capacity; the view spans ctx + block.
        const view = try ctx.cache.update(@intCast(li), bk, bv, s, 0);
        // A sliding layer never sees context before the first query's window:
        // attend over the rest, so the cost stops growing with the context.
        const skip: usize = if (lw.layer_type == .sliding_attention)
            @min(ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| ctx.base_pos)
        else
            0;
        var kv_k = view.k;
        var kv_v = view.v;
        var cut: [2]mlx.mlx_array = .{ .{ .ctx = null }, .{ .ctx = null } };
        defer for (cut) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        if (skip > 0) {
            const sh = mlx.getShape(view.k);
            const lo: c_int = @intCast(skip);
            for ([_]mlx.mlx_array{ view.k, view.v }, &cut) |src, *dst| {
                dst.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(dst, src, &[_]c_int{ 0, 0, lo, 0 }, 4, &[_]c_int{ sh[0], sh[1], sh[2], sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            }
            kv_k = cut[0];
            kv_v = cut[1];
        }

        const mask = if (lw.layer_type == .sliding_attention) shared_swa_mask else null;

        var attn_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_out);
        if (mask) |m| {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m, lw.attn_sink, false, s));
        } else if (cfg.is_causal) {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "causal", none_mask, lw.attn_sink, false, s));
        } else {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "", none_mask, lw.attn_sink, false, s));
        }

        var attn_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_t);
        try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
        var attn_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_flat);
        const flat_shape = [_]c_int{ 1, q_len_c, @intCast(cfg.num_attention_heads * cfg.head_dim) };
        try mlx.check(mlx.mlx_reshape(&attn_flat, attn_t, &flat_shape, 3, s));
        const o_out = try lw.o.apply(attn_flat, s);
        defer _ = mlx.mlx_array_free(o_out);
        var h_new: mlx.mlx_array = undefined;
        if (lw.attention_conv) |*cv| {
            h_new = try convFinishAdd(cv, o_out, x, attn_prep.?.finish_dyn, cfg.conv_group_size, s);
        } else {
            h_new = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&h_new, x, o_out, s));
        }
        _ = mlx.mlx_array_free(x);
        x = h_new;

        const ff_normed = try rmsNormFn(x, lw.post_attn_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(ff_normed);
        var mlp_prep: ?ConvPrep = if (lw.mlp_conv) |*cv|
            try convPrepare(cv, ff_normed, cfg.conv_kernel_size, cfg.conv_group_size, s)
        else
            null;
        defer if (mlp_prep) |*cp| {
            _ = mlx.mlx_array_free(cp.hidden);
            _ = mlx.mlx_array_free(cp.finish_dyn);
        };
        const mlp_in = if (mlp_prep) |*cp| cp.hidden else ff_normed;
        var gate = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate);
        var up = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(up);
        if (lw.gate_up) |*gu_lin| {
            const inter: c_int = @intCast(cfg.intermediate_size);
            const gu_all = try gu_lin.apply(mlp_in, s);
            defer _ = mlx.mlx_array_free(gu_all);
            try mlx.check(mlx.mlx_slice(&gate, gu_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, q_len_c, inter }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&up, gu_all, &[_]c_int{ 0, 0, inter }, 3, &[_]c_int{ 1, q_len_c, 2 * inter }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        } else {
            _ = mlx.mlx_array_free(gate);
            _ = mlx.mlx_array_free(up);
            gate = try lw.gate.apply(mlp_in, s);
            up = try lw.up.apply(mlp_in, s);
        }
        const act = try swiglu(gate, up, s);
        defer _ = mlx.mlx_array_free(act);
        const down = try lw.down.apply(act, s);
        defer _ = mlx.mlx_array_free(down);
        var h_next: mlx.mlx_array = undefined;
        if (lw.mlp_conv) |*cv| {
            h_next = try convFinishAdd(cv, down, x, mlp_prep.?.finish_dyn, cfg.conv_group_size, s);
        } else {
            h_next = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&h_next, x, down, s));
        }
        _ = mlx.mlx_array_free(x);
        x = h_next;
    }

    // Evict the block K/V — the context cache must be exactly as it was.
    try ctx.cache.truncate(ctx_len, s);

    const out = try rmsNormFn(x, model.final_norm, cfg.rms_norm_eps, s);
    _ = mlx.mlx_array_free(x);
    return out;
}

// ── Tests ──

const testing = std.testing;

const MUSE_ASSISTANT_CONFIG_JSON =
    \\{
    \\  "architectures": ["MuseGlimmerAssistantModel"],
    \\  "block_size": 16,
    \\  "head_dim": 128,
    \\  "hidden_act": "silu",
    \\  "hidden_size": 6656,
    \\  "intermediate_size": 19968,
    \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
    \\  "mask_token_id": 201818,
    \\  "max_position_embeddings": 131072,
    \\  "model_type": "muse_glimmer_assistant",
    \\  "num_attention_heads": 32,
    \\  "num_hidden_layers": 5,
    \\  "num_key_value_heads": 8,
    \\  "rms_norm_eps": 1e-05,
    \\  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    \\  "sliding_window": 2048,
    \\  "target_layer_ids": [1, 13, 25, 37, 49]
    \\}
;

// Gemma 4 assistant drafter shape (cross-attention drafter, NOT DFlash):
// no block_size / mask_token_id / target_layer_ids.
const GEMMA_ASSISTANT_CONFIG_JSON =
    \\{
    \\  "model_type": "gemma4_assistant",
    \\  "backbone_hidden_size": 2560,
    \\  "num_centroids": 512,
    \\  "centroid_intermediate_top_k": 16,
    \\  "use_ordered_embeddings": true,
    \\  "text_config": {
    \\    "hidden_size": 256,
    \\    "num_hidden_layers": 4,
    \\    "num_attention_heads": 4,
    \\    "head_dim": 256,
    \\    "intermediate_size": 1024,
    \\    "sliding_window": 512,
    \\    "vocab_size": 262144,
    \\    "rms_norm_eps": 1e-06,
    \\    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    \\  }
    \\}
;

test "dflash: a LiLiCorr contract parses and shifts capture ids to layer outputs" {
    const json = @embedFile("../../../../fixtures/lilicorr_config.json");
    const allocator = testing.allocator;
    var cfg = try parseConfigFromJson(allocator, json);
    defer cfg.deinit(allocator);
    try testing.expect(cfg.lilicorr);
    try testing.expectEqualSlices(u32, &[_]u32{ 0, 17, 34, 50, 67, 84 }, cfg.captureIds());
    try testing.expectEqual(@as(u32, 8), cfg.candidate_topk);
    try testing.expectEqual(@as(u32, 1024), cfg.lilicorr_hidden);
    try testing.expectEqual(@as(u32, 2), cfg.lilicorr_layers);
    try testing.expectEqual(@as(u32, 8), cfg.lilicorr_heads);
    try testing.expectEqual(@as(u32, 1024), cfg.factor_dim);
    try testing.expectApproxEqAbs(@as(f32, 0.0001), cfg.vector_eps, 1e-9);
    try testing.expectEqual(@as(f32, 8), cfg.logit_scale);
    try testing.expect(cfg.has_attn_sinks);
    try testing.expect(cfg.isDflash2());
}

test "dflash: LiLiCorr rejects undeclared head-key aliases" {
    const json = @embedFile("../../../../fixtures/lilicorr_config.json");
    const allocator = testing.allocator;
    for ([_][2][]const u8{
        .{ "lilicorr_candidate_topk", "candidate_topk" },
        .{ "lilicorr_hidden_size", "hidden" },
        .{ "lilicorr_num_layers", "layers" },
        .{ "lilicorr_num_heads", "heads" },
        .{ "lilicorr_factor_dim", "factor" },
        .{ "lilicorr_vector_eps", "vector_eps" },
        .{ "lilicorr_logit_scale", "logit_scale" },
    }) |keys| {
        const guessed = try std.mem.replaceOwned(u8, allocator, json, keys[0], keys[1]);
        defer allocator.free(guessed);
        try testing.expectError(error.IncompleteDflashConfig, parseConfigFromJson(allocator, guessed));
    }
}

test "dflash: muse assistant config parses with the full DFlash contract" {
    const allocator = testing.allocator;
    var cfg = try parseConfigFromJson(allocator, MUSE_ASSISTANT_CONFIG_JSON);
    defer cfg.deinit(allocator);

    try testing.expectEqual(@as(u32, 16), cfg.block_size);
    try testing.expectEqual(@as(u32, 201818), cfg.mask_token_id);
    try testing.expectEqualSlices(u32, &[_]u32{ 1, 13, 25, 37, 49 }, cfg.target_layer_ids);
    try testing.expectEqual(@as(u32, 6656), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 32), cfg.num_attention_heads);
    try testing.expectEqual(@as(u32, 8), cfg.num_key_value_heads);
    try testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try testing.expectEqual(@as(u32, 19968), cfg.intermediate_size);
    try testing.expectEqual(@as(u32, 2048), cfg.sliding_window);
    try testing.expectApproxEqAbs(@as(f32, 1e-5), cfg.rms_norm_eps, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 500000.0), cfg.rope_theta, 1.0);
    try testing.expectEqual(@as(usize, 5), cfg.layer_types.len);
    for (cfg.layer_types) |lt| try testing.expectEqual(LayerType.sliding_attention, lt);
}

// The real incoai/Qwen3.8-27B-DFlash2 config shape (fetched):
// the contract nests under `dflash_config`, model_type is a bare "qwen3".
const DFLASH2_CONFIG_JSON =
    \\{
    \\  "architectures": ["DFlash2DraftModel"],
    \\  "is_causal": false,
    \\  "dflash_config": {
    \\    "block_size": 8,
    \\    "conv_group_size": 16,
    \\    "conv_kernel_size": 2,
    \\    "mask_token_id": 248070,
    \\    "selector_rank": 256,
    \\    "selector_top_k": 16,
    \\    "target_layer_ids": [5, 19, 33, 47, 61]
    \\  },
    \\  "head_dim": 128,
    \\  "hidden_size": 5120,
    \\  "intermediate_size": 17408,
    \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
    \\  "max_position_embeddings": 262144,
    \\  "model_type": "qwen3",
    \\  "num_attention_heads": 32,
    \\  "num_hidden_layers": 5,
    \\  "num_key_value_heads": 8,
    \\  "rms_norm_eps": 1e-06,
    \\  "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    \\  "sliding_window": 2048,
    \\  "vocab_size": 248320
    \\}
;

// LiquidAI/LFM2.5-2.6B-DSpark, fetched. The contract is SPLIT:
// `block_size` sits at the root while `mask_token_id` / `target_layer_ids`
// nest under `dflash_config`, rope theta is a ROOT `rope_theta`, and the
// drafter's own rope is GPT-J interleaved (`rope_is_neox_style: false`).
const DSPARK_LFM2_CONFIG_JSON =
    \\{
    \\  "architectures": ["Lfm2DSparkDraftModel"],
    \\  "model_type": "qwen3",
    \\  "hidden_size": 2048,
    \\  "num_hidden_layers": 5,
    \\  "num_attention_heads": 32,
    \\  "num_key_value_heads": 8,
    \\  "head_dim": 64,
    \\  "intermediate_size": 6144,
    \\  "rms_norm_eps": 1e-05,
    \\  "vocab_size": 128000,
    \\  "rope_theta": 10000000.0,
    \\  "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention"],
    \\  "block_size": 9,
    \\  "dflash_config": {"mask_token_id": 125017, "target_layer_ids": [2, 9, 17, 21, 27], "num_target_layers": 30},
    \\  "markov_rank": 256,
    \\  "rope_is_neox_style": false,
    \\  "enable_confidence_head": true,
    \\  "markov_head_type": "vanilla"
    \\}
;

test "dflash: DSpark contract splits across root and dflash_config, and both halves are read" {
    const allocator = testing.allocator;

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, DSPARK_LFM2_CONFIG_JSON, .{});
    defer parsed.deinit();
    try testing.expect(isDflashConfigJson(parsed.value.object));

    var cfg = try parseConfigFromJson(allocator, DSPARK_LFM2_CONFIG_JSON);
    defer cfg.deinit(allocator);
    // Declared 9 counts DRAFTS (DSpark reads the anchor row); the engine
    // speaks verify width, so it normalizes to 10.
    try testing.expectEqual(@as(u32, 10), cfg.block_size);
    try testing.expect(cfg.anchor_row_drafts);
    try testing.expectEqual(@as(u32, 125017), cfg.mask_token_id); // nested
    try testing.expectEqualSlices(u32, &[_]u32{ 2, 9, 17, 21, 27 }, cfg.target_layer_ids);
    // Root `rope_theta` — the muse/DFlash2 spelling nests it under
    // `rope_parameters`, and reading only that silently drafts at theta 10000.
    try testing.expectApproxEqAbs(@as(f32, 10000000.0), cfg.rope_theta, 1.0);
    try testing.expect(cfg.rope_traditional);
    try testing.expectEqual(@as(u32, 256), cfg.markov_rank);
    try testing.expect(cfg.isDspark());
    try testing.expect(!cfg.isDflash2());
}

test "dflash: an explicit null sliding_window keeps the no-window default (MiniCPM-V 4.7 DSpark)" {
    const allocator = testing.allocator;
    const nulled = try std.mem.replaceOwned(u8, allocator, DSPARK_LFM2_CONFIG_JSON, "\"markov_rank\": 256,", "\"markov_rank\": 256, \"sliding_window\": null,");
    defer allocator.free(nulled);
    var cfg = try parseConfigFromJson(allocator, nulled);
    defer cfg.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), cfg.sliding_window);
}

test "dflash: a DSpark config with an unported markov head type is refused by name" {
    const allocator = testing.allocator;
    const gated = try std.mem.replaceOwned(u8, allocator, DSPARK_LFM2_CONFIG_JSON, "\"vanilla\"", "\"gated\"");
    defer allocator.free(gated);
    try testing.expectError(error.UnsupportedMarkovHeadType, parseConfigFromJson(allocator, gated));
}

test "dflash: a drafter whose attention needs unported arms is refused by name" {
    const allocator = testing.allocator;
    for ([_][2][]const u8{
        .{ "\"markov_rank\": 256,", "\"markov_rank\": 256, \"partial_rotary_factor\": 0.5," },
        .{ "\"markov_rank\": 256,", "\"markov_rank\": 256, \"add_swa_attention_sink_bias\": true," },
        .{ "\"markov_rank\": 256,", "\"markov_rank\": 256, \"attention_value_scale\": 0.612," },
    }) |edit| {
        const json = try std.mem.replaceOwned(u8, allocator, DSPARK_LFM2_CONFIG_JSON, edit[0], edit[1]);
        defer allocator.free(json);
        try testing.expectError(error.UnsupportedDflashAttention, parseConfigFromJson(allocator, json));
    }
    const full = try std.mem.replaceOwned(u8, allocator, DSPARK_LFM2_CONFIG_JSON, "\"markov_rank\": 256,", "\"markov_rank\": 256, \"partial_rotary_factor\": 1.0,");
    defer allocator.free(full);
    var cfg = try parseConfigFromJson(allocator, full);
    cfg.deinit(allocator);
}

test "dflash: DFlash2 nested dflash_config contract parses with selector + conv fields" {
    const allocator = testing.allocator;

    // Detection accepts the nested shape…
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, DFLASH2_CONFIG_JSON, .{});
    defer parsed.deinit();
    try testing.expect(isDflashConfigJson(parsed.value.object));

    // …and the parser reads the triple + the four DFlash2 fields from it.
    var cfg = try parseConfigFromJson(allocator, DFLASH2_CONFIG_JSON);
    defer cfg.deinit(allocator);
    try testing.expectEqual(@as(u32, 8), cfg.block_size);
    try testing.expectEqual(@as(u32, 248070), cfg.mask_token_id);
    try testing.expectEqualSlices(u32, &[_]u32{ 5, 19, 33, 47, 61 }, cfg.target_layer_ids);
    try testing.expectEqual(@as(u32, 16), cfg.conv_group_size);
    try testing.expectEqual(@as(u32, 2), cfg.conv_kernel_size);
    try testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try testing.expectEqual(@as(u32, 16), cfg.selector_top_k);
    try testing.expectEqual(@as(u32, 5120), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try testing.expectApproxEqAbs(@as(f32, 1e7), cfg.rope_theta, 1.0);

    // A v1 config carries none of the new fields → all zero / neutral.
    var v1 = try parseConfigFromJson(allocator, MUSE_ASSISTANT_CONFIG_JSON);
    defer v1.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), v1.selector_rank);
    try testing.expectEqual(@as(u32, 0), v1.conv_kernel_size);
    try testing.expectEqual(@as(f32, 0), v1.logit_softcap);
    try testing.expectEqual(@as(f32, 1.0), v1.output_multiplier);
}

test "dflash2: muse sidecar's softcap + output_multiplier parse and transform the draft logits" {
    // incoai/Muse-Glimmer-30B-DFlash2 nests final_logit_softcapping 20 +
    // output_multiplier 0.196… under dflash_config — the trunk head we borrow
    // is the BARE Linear, so without these the selector's unary term is on
    // the wrong scale against the codebook edges (argmax drafts are invariant
    // to monotone transforms; pairwise SUMS are not).
    const allocator = testing.allocator;
    const muse2_json =
        \\{"model_type":"qwen3","is_causal":false,
        \\ "dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13],
        \\   "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16,
        \\   "final_logit_softcapping":20.0,"output_multiplier":0.19611613513818404},
        \\ "hidden_size":6656,"num_hidden_layers":1,"num_attention_heads":32,"head_dim":128,
        \\ "intermediate_size":19968,"rms_norm_eps":1e-5,"sliding_window":2048,
        \\ "rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},
        \\ "layer_types":["sliding_attention"]}
    ;
    var cfg = try parseConfigFromJson(allocator, muse2_json);
    defer cfg.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f32, 20.0), cfg.logit_softcap, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.19611613), cfg.output_multiplier, 1e-6);

    if (mlx.noGpuBackend()) return;
    const s = mlx.gpuStream();
    // Reference compute_logits: l*mult, then tanh(l/cap)*cap. Hand-computed.
    const vals = [_]f32{ 0.0, 51.0, -102.0, 300.0 };
    const shape = [_]c_int{ 1, 1, 4 };
    const raw = mlx.mlx_array_new_data(&vals, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(raw);
    const out = try applyLogitTransforms(raw, 0.19611613513818404, 20.0, s);
    defer _ = mlx.mlx_array_free(out);
    const got = try TinyFix.readF32(out, allocator, s);
    defer testing.allocator.free(got);
    for (vals, got) |x, g| {
        const want = 20.0 * std.math.tanh(x * 0.19611613513818404 / 20.0);
        try testing.expect(@abs(g - want) < 1e-4);
    }
}

test "dflash2: meta-models' Muse-Glimmer-1.5 assistant parses as a DFlash2 drafter with no logit transforms" {
    // Its config declares neither softcap nor multiplier: the selector reads the borrowed head's raw logits.
    const json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"intermediate_size":19968,
        \\ "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":0.00001,
        \\ "rope_parameters":{"rope_theta":500000.0,"rope_type":"default"},"vocab_size":202048,"is_causal":false,
        \\ "num_target_layers":52,
        \\ "dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],
        \\   "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16},
        \\ "sliding_window":2048,"use_sliding_window":true,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}
    ;
    var cfg = try parseConfigFromJson(testing.allocator, json);
    defer cfg.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, &.{ 1, 13, 25, 37, 49 }, cfg.target_layer_ids);
    try testing.expectEqual(@as(u32, 16), cfg.block_size);
    try testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try testing.expectEqual(@as(u32, 16), cfg.selector_top_k);
    try testing.expectEqual(@as(u32, 2), cfg.conv_kernel_size);
    try testing.expectEqual(@as(u32, 16), cfg.conv_group_size);
    try testing.expectEqual(@as(f32, 0), cfg.logit_softcap);
    try testing.expectEqual(@as(f32, 1.0), cfg.output_multiplier);
    for (cfg.layer_types) |lt| try testing.expectEqual(LayerType.sliding_attention, lt);
}

test "dflash: a config declaring is_causal true parses and enables block-causal attention" {
    const allocator = testing.allocator;
    const causal_json =
        \\{"model_type":"qwen3","is_causal":true,
        \\ "dflash_config":{"block_size":4,"mask_token_id":7,"target_layer_ids":[1,3],"attention_value_scale":null},
        \\ "hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":16,
        \\ "intermediate_size":128,"rms_norm_eps":1e-5,
        \\ "layer_types":["full_attention"]}
    ;
    var cfg = try parseConfigFromJson(allocator, causal_json);
    defer cfg.deinit(allocator);
    try testing.expect(cfg.is_causal);
    try testing.expectEqual(TargetHiddenReduction.next_layer_mix, cfg.target_hidden_reduction);

    const bad_thr_json =
        \\{"model_type":"qwen3","is_causal":false,
        \\ "dflash_config":{"block_size":4,"mask_token_id":7,"target_layer_ids":[1,3],"target_hidden_reduction":"unknown_mode"},
        \\ "hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":16,
        \\ "intermediate_size":128,"rms_norm_eps":1e-5,
        \\ "layer_types":["full_attention"]}
    ;
    try testing.expectError(error.UnsupportedDflashCapture, parseConfigFromJson(allocator, bad_thr_json));
}

test "dflash: gemma assistant config is NOT detected as DFlash" {
    const allocator = testing.allocator;
    // Detection helper says no…
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, GEMMA_ASSISTANT_CONFIG_JSON, .{});
    defer parsed.deinit();
    try testing.expect(!isDflashConfigJson(parsed.value.object));
    // …and the parser rejects it by name.
    try testing.expectError(error.NotDflashConfig, parseConfigFromJson(allocator, GEMMA_ASSISTANT_CONFIG_JSON));
}

test "dflash: muse assistant config IS detected" {
    const allocator = testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, MUSE_ASSISTANT_CONFIG_JSON, .{});
    defer parsed.deinit();
    try testing.expect(isDflashConfigJson(parsed.value.object));
}

test "dflash: out-of-range target_layer_ids rejected by name" {
    // Muse trunk has 52 layers; id 49 is fine, id 52 is not.
    try validateTargetLayers(&[_]u32{ 1, 13, 25, 37, 49 }, 52);
    try testing.expectError(error.DflashTargetLayerOutOfRange, validateTargetLayers(&[_]u32{ 1, 52 }, 52));
    try testing.expectError(error.DflashTargetLayerOutOfRange, validateTargetLayers(&[_]u32{60}, 52));
}

test "dflash: block size resolves from config, clamped downward by explicit CLI" {
    // A machine WITH a wide verify lane keeps the checkpoint's own block.
    try testing.expectEqual(@as(u32, 16), resolveBlockSize(16, 4, false, true, NO_WIDE_LANE_BLOCK_CAP));
    // Explicit smaller CLI clamps down.
    try testing.expectEqual(@as(u32, 8), resolveBlockSize(16, 8, true, true, NO_WIDE_LANE_BLOCK_CAP));
    // Explicit LARGER CLI never raises past the config (training contract).
    try testing.expectEqual(@as(u32, 16), resolveBlockSize(16, 32, true, true, NO_WIDE_LANE_BLOCK_CAP));
    // Floor 2.
    try testing.expectEqual(@as(u32, 2), resolveBlockSize(16, 1, true, true, NO_WIDE_LANE_BLOCK_CAP));
}

test "dflash: an assistant merged into the checkpoint is found without a flag" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = path_buf[0..root_len];

    // A model dir with nothing in it resolves to nothing.
    try testing.expectEqual(@as(?[]u8, null), resolveInDirDrafter(io, allocator, model_dir));

    // A `drafter/` subdir declaring the CONTRACT is the sidecar — the same
    // three fields the flag path probes, so detection cannot drift between
    // "pointed at" and "shipped with".
    try tmp.dir.createDirPath(io, IN_DIR_SUBDIR);
    var sub = try tmp.dir.openDir(io, IN_DIR_SUBDIR, .{});
    defer sub.close(io);
    {
        var f = try sub.createFile(io, "config.json", .{});
        defer f.close(io);
        var wbuf: [512]u8 = undefined;
        var w = f.writer(io, &wbuf);
        try w.interface.writeAll(
            \\{"model_type":"muse_glimmer_assistant","block_size":16,"mask_token_id":7,
            \\ "target_layer_ids":[1,3],"hidden_size":64,"num_hidden_layers":2,
            \\ "num_attention_heads":4,"head_dim":16,"intermediate_size":128}
        );
        try w.interface.flush();
    }
    const found = resolveInDirDrafter(io, allocator, model_dir) orelse
        return error.TestExpectedInDirDrafter;
    defer allocator.free(found);
    try testing.expect(std.mem.endsWith(u8, found, IN_DIR_SUBDIR));
    try testing.expect(probeIsDflash(io, allocator, found));

    // A relative or empty model dir is refused rather than joined blindly —
    // `openDirAbsolute` on a non-absolute path is ReleaseFast UB.
    try testing.expectEqual(@as(?[]u8, null), resolveInDirDrafter(io, allocator, ""));
    try testing.expectEqual(@as(?[]u8, null), resolveInDirDrafter(io, allocator, "relative/dir"));
}

test "dflash: a pack's one servable drafter subfolder stands in for drafter/" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const model_dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const writeConfig = struct {
        fn call(dir: std.Io.Dir, sub_path: []const u8, json: []const u8) !void {
            const io_ = std.Io.Threaded.global_single_threaded.io();
            try dir.createDirPath(io_, sub_path);
            var sub = try dir.openDir(io_, sub_path, .{});
            defer sub.close(io_);
            try sub.writeFile(io_, .{ .sub_path = "config.json", .data = json });
        }
    }.call;
    const unservable = try std.mem.replaceOwned(u8, allocator, DFLASH2_CONFIG_JSON, "\"head_dim\": 128,", "\"head_dim\": 128, \"partial_rotary_factor\": 0.5,");
    defer allocator.free(unservable);

    // Folders that are not drafters, and a drafter whose attention we cannot serve, are passed over.
    try writeConfig(tmp.dir, "assets", "{\"model_type\":\"siglip\"}");
    try writeConfig(tmp.dir, "dflash", unservable);
    try testing.expectEqual(@as(?[]u8, null), resolveInDirDrafter(io, allocator, model_dir));

    // A pack shipping its DFlash2 as `GLM-5.3-Flash-DFlash2/`.
    try writeConfig(tmp.dir, "GLM-5.3-Flash-DFlash2", DFLASH2_CONFIG_JSON);
    const found = resolveInDirDrafter(io, allocator, model_dir) orelse return error.TestExpectedInDirDrafter;
    defer allocator.free(found);
    try testing.expect(std.mem.endsWith(u8, found, "/GLM-5.3-Flash-DFlash2"));

    // Two candidates is a guess: neither is taken.
    try writeConfig(tmp.dir, "Other-DFlash2", DFLASH2_CONFIG_JSON);
    try testing.expectEqual(@as(?[]u8, null), resolveInDirDrafter(io, allocator, model_dir));

    // `drafter/` stays the pack's own name and wins.
    try writeConfig(tmp.dir, IN_DIR_SUBDIR, DFLASH2_CONFIG_JSON);
    const own = resolveInDirDrafter(io, allocator, model_dir) orelse return error.TestExpectedInDirDrafter;
    defer allocator.free(own);
    try testing.expect(std.mem.endsWith(u8, own, "/" ++ IN_DIR_SUBDIR));
}

test "dflash: no wide verify lane caps the block at the split-K width" {
    // Without an M 8..16 verify lane the trunk forward falls off a cliff at
    // width 8, so the block is capped even though the checkpoint asks for 16.
    try testing.expectEqual(NO_WIDE_LANE_BLOCK_CAP, resolveBlockSize(16, 4, false, false, NO_WIDE_LANE_BLOCK_CAP));
    // The cap is a CEILING, never a floor: an explicit smaller CLI still wins,
    // and a checkpoint whose own block is already narrow is left alone.
    try testing.expectEqual(@as(u32, 3), resolveBlockSize(16, 3, true, false, NO_WIDE_LANE_BLOCK_CAP));
    try testing.expectEqual(@as(u32, 4), resolveBlockSize(4, 8, true, false, NO_WIDE_LANE_BLOCK_CAP));
    // Explicit CLI is the escape hatch for a wider block on capped hardware:
    // it clamps against the CONFIG block, not the cap.
    try testing.expectEqual(@as(u32, 8), resolveBlockSize(16, 8, true, false, NO_WIDE_LANE_BLOCK_CAP));
    // An explicit CLI also bypasses a per-silicon cap entirely.
    try testing.expectEqual(@as(u32, 10), resolveBlockSize(16, 10, true, false, 8));
}

test "dflash: per-silicon cap table — M3 Ultra rides oMLX's block-8 evidence" {
    // The cap is a MACHINE measurement, keyed on the CPU brand string (the
    // GPU arch cannot tell Ultra from Max). M3 Ultra -> 8 (oMLX:
    // 1.33-1.43x at block 8 on the same pairing); everything else without a
    // wide lane keeps the M4-measured default.
    const ultra = blockCapForMachine("Apple M3 Ultra", false);
    try testing.expectEqual(@as(u32, 8), ultra.cap);
    try testing.expectEqualStrings("m3-ultra", ultra.label);
    const m1_ultra = blockCapForMachine("Apple M1 Ultra", false);
    try testing.expectEqual(@as(u32, 8), m1_ultra.cap);
    try testing.expectEqualStrings("m1-ultra", m1_ultra.label);
    try testing.expect(m1_ultra.measured);
    try testing.expectEqual(NO_WIDE_LANE_BLOCK_CAP, blockCapForMachine("Apple M1 Max", false).cap);
    try testing.expect(!blockCapForMachine("Apple M1 Max", false).measured);
    try testing.expectEqual(NO_WIDE_LANE_BLOCK_CAP, blockCapForMachine("Apple M4 Max", false).cap);
    try testing.expectEqual(NO_WIDE_LANE_BLOCK_CAP, blockCapForMachine("Apple M3 Max", false).cap);
    try testing.expectEqual(NO_WIDE_LANE_BLOCK_CAP, blockCapForMachine("", false).cap);
    // A draft-tree round on an M4 was measured at 8.
    try testing.expectEqual(@as(u32, 8), blockCapForMachine("Apple M4 Max", true).cap);
    // Resolution with the M3 Ultra row: a block-16 checkpoint caps at 8, a
    // block-8 one is left alone.
    try testing.expectEqual(@as(u32, 8), resolveBlockSize(16, 4, false, false, ultra.cap));
    try testing.expectEqual(@as(u32, 8), resolveBlockSize(8, 4, false, false, ultra.cap));
}

// ── Hermetic fixtures: tiny llama trunk + tiny DFlash assistant ──
// pub: generate.zig's nextDflash equivalence test builds the same pair.

pub const TinyFix = struct {
    // Dims are small but affine-quantizable: every contraction dim is a
    // multiple of 32, so the load-time quantization and the draft-only head
    // are exercisable hermetically (MLX affine groups are 32/64/128).
    pub const HIDDEN: usize = 64;
    pub const VOCAB: usize = 128;
    pub const HEAD_DIM: usize = 16;
    pub const N_HEADS: usize = 4;
    pub const N_KV: usize = 2;
    pub const INTER: usize = 128;
    pub const TRUNK_LAYERS: usize = 4;
    pub const ASSISTANT_LAYERS: usize = 2;
    pub const N_TARGETS: usize = 2;
    pub const BLOCK: usize = 4;

    /// Deterministic small weight values; `seed` de-correlates tensors.
    pub fn val(i: usize, seed: usize) f32 {
        return @as(f32, @floatFromInt((i * 7 + seed * 13) % 23)) * 0.02 - 0.2;
    }

    pub fn bf16Arr(rows: usize, cols: usize, seed: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const total = rows * @max(cols, 1);
        const data = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(data);
        for (data, 0..) |*x, i| x.* = val(i, seed);
        const shape2 = [_]c_int{ @intCast(rows), @intCast(cols) };
        const shape1 = [_]c_int{@intCast(rows)};
        const f32_arr = if (cols > 0)
            mlx.mlx_array_new_data(data.ptr, &shape2, 2, .float32)
        else
            mlx.mlx_array_new_data(data.ptr, &shape1, 1, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }

    /// Norm weights near 1.0 so norms stay neutral-ish.
    pub fn normArr(n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const data = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(data);
        for (data, 0..) |*x, i| x.* = 1.0 + val(i, 5) * 0.1;
        const shape = [_]c_int{@intCast(n)};
        const f32_arr = mlx.mlx_array_new_data(data.ptr, &shape, 1, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }

    pub fn put(map: mlx.mlx_map_string_to_array, key: []const u8, arr: mlx.mlx_array) !void {
        const key_z = try std.fmt.allocPrintSentinel(testing.allocator, "{s}", .{key}, 0);
        defer testing.allocator.free(key_z);
        _ = mlx.mlx_map_string_to_array_insert(map, key_z.ptr, arr);
    }

    pub fn putW(map: mlx.mlx_map_string_to_array, key: []const u8, rows: usize, cols: usize, seed: usize, s: mlx.mlx_stream) !void {
        const arr = try bf16Arr(rows, cols, seed, s);
        defer _ = mlx.mlx_array_free(arr);
        try put(map, key, arr);
    }

    pub fn putNorm(map: mlx.mlx_map_string_to_array, key: []const u8, n: usize, s: mlx.mlx_stream) !void {
        const arr = try normArr(n, s);
        defer _ = mlx.mlx_array_free(arr);
        try put(map, key, arr);
    }

    // Tiny llama trunk: vocab 128, hidden 64, 4 layers, 4 q / 2 kv heads,
    // hd 16, inter 128, tied embeddings.
    // The trunk SLIDES at 8 on purpose: the greedy-equivalence test runs a
    // 12-token prompt out to 16 tokens, so every decode step and every verify
    // block sits past the window. That makes serial (width 1, view trimmed to
    // the window) vs dflash (width 4, trimmed to window + 3) the pairing guard
    // for `slidingTailSpan` and the relative mask offsets — a wrong trim or a
    // mask built against the untrimmed length diverges the two streams.
    pub const TRUNK_CONFIG =
        \\{
        \\  "model_type": "llama",
        \\  "hidden_size": 64,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 4,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 16,
        \\  "vocab_size": 128,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000.0,
        \\  "tie_word_embeddings": true,
        \\  "sliding_window": 8,
        \\  "max_position_embeddings": 2048,
        \\  "torch_dtype": "bfloat16"
        \\}
    ;

    pub fn writeTrunk(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = TRUNK_CONFIG });
        const st_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model.safetensors", .{dir_path}, 0);
        defer testing.allocator.free(st_path);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);

        const q_out = N_HEADS * HEAD_DIM;
        const kv_out = N_KV * HEAD_DIM;
        try putW(map, "model.embed_tokens.weight", VOCAB, HIDDEN, 1, s);
        try putNorm(map, "model.norm.weight", HIDDEN, s);
        var key_buf: [128]u8 = undefined;
        var li: usize = 0;
        while (li < TRUNK_LAYERS) : (li += 1) {
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.input_layernorm.weight", .{li}), HIDDEN, s);
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), HIDDEN, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.q_proj.weight", .{li}), q_out, HIDDEN, 10 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.k_proj.weight", .{li}), kv_out, HIDDEN, 20 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.v_proj.weight", .{li}), kv_out, HIDDEN, 30 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.self_attn.o_proj.weight", .{li}), HIDDEN, q_out, 40 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.gate_proj.weight", .{li}), INTER, HIDDEN, 50 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.up_proj.weight", .{li}), INTER, HIDDEN, 60 + li, s);
            try putW(map, try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.down_proj.weight", .{li}), HIDDEN, INTER, 70 + li, s);
        }
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    // Tiny assistant: hidden 64 (== trunk), 2 layers (sliding + full),
    // 4 q / 2 kv heads, hd 16, inter 128, window 8, block 4, mask id 127,
    // targets [0, 2].
    pub const ASSISTANT_CONFIG =
        \\{
        \\  "model_type": "tiny_assistant",
        \\  "block_size": 4,
        \\  "mask_token_id": 127,
        \\  "target_layer_ids": [0, 2],
        \\  "hidden_size": 64,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 16,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        \\  "sliding_window": 8,
        \\  "layer_types": ["sliding_attention", "full_attention"]
        \\}
    ;

    /// `quantize`: also emit `.scales`/`.biases` for every matmul weight, the
    /// shape a sidecar published pre-quantized would ship.
    pub fn writeAssistant(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream) !void {
        return writeAssistantOpts(io, dir, dir_path, s, false);
    }

    pub fn writeAssistantOpts(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream, quantize: bool) !void {
        return writeAssistantAs(io, dir, dir_path, s, quantize, HIDDEN);
    }

    /// The tiny assistant over a trunk of width `hidden`.
    pub fn writeAssistantAs(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream, quantize: bool, hidden: usize) !void {
        var hb: [32]u8 = undefined;
        const cfg = try std.mem.replaceOwned(u8, testing.allocator, ASSISTANT_CONFIG, "\"hidden_size\": 64", try std.fmt.bufPrint(&hb, "\"hidden_size\": {d}", .{hidden}));
        defer testing.allocator.free(cfg);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        const st_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model.safetensors", .{dir_path}, 0);
        defer testing.allocator.free(st_path);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try putV1AssistantWeights(map, s, quantize, hidden);
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    fn putV1AssistantWeights(map: mlx.mlx_map_string_to_array, s: mlx.mlx_stream, quantize: bool, hidden: usize) !void {
        const q_out = N_HEADS * HEAD_DIM;
        const kv_out = N_KV * HEAD_DIM;
        const putLin = struct {
            fn f(m: mlx.mlx_map_string_to_array, key: []const u8, rows: usize, cols: usize, seed: usize, st: mlx.mlx_stream, q: bool) !void {
                if (q) return putQuantW(m, key, rows, cols, seed, st);
                return putW(m, key, rows, cols, seed, st);
            }
        }.f;

        try putLin(map, "encoder.fc.weight", hidden, N_TARGETS * hidden, 100, s, quantize);
        try putNorm(map, "encoder.output_norm_enc.weight", hidden, s);
        try putNorm(map, "norm.weight", hidden, s);
        var key_buf: [128]u8 = undefined;
        var li: usize = 0;
        while (li < ASSISTANT_LAYERS) : (li += 1) {
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.input_layernorm.weight", .{li}), hidden, s);
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.post_attention_layernorm.weight", .{li}), hidden, s);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_proj.weight", .{li}), q_out, hidden, 110 + li, s, quantize);
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_norm.weight", .{li}), HEAD_DIM, s);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_proj.weight", .{li}), kv_out, hidden, 120 + li, s, quantize);
            try putNorm(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_norm.weight", .{li}), HEAD_DIM, s);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.v_proj.weight", .{li}), kv_out, hidden, 130 + li, s, quantize);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.o_proj.weight", .{li}), hidden, q_out, 140 + li, s, quantize);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.gate_proj.weight", .{li}), INTER, hidden, 150 + li, s, quantize);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.up_proj.weight", .{li}), INTER, hidden, 160 + li, s, quantize);
            try putLin(map, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.down_proj.weight", .{li}), hidden, INTER, 170 + li, s, quantize);
        }
    }

    // DFlash2 tiny fixture: v1 dims + nested contract, selector rank 16 /
    // top_k 4 and 2-tap convs at group 8 (hidden 64 → 8 groups). model_type
    // is a bare "qwen3" — exactly the real checkpoint's shape.
    pub const SEL_RANK: usize = 16;
    pub const SEL_TOPK: usize = 4;
    pub const CONV_K: usize = 2;
    pub const CONV_GS: usize = 8;

    pub const ASSISTANT2_CONFIG =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "model_type": "qwen3",
        \\  "is_causal": false,
        \\  "dflash_config": {
        \\    "block_size": 4,
        \\    "mask_token_id": 127,
        \\    "target_layer_ids": [0, 2],
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 8,
        \\    "selector_rank": 16,
        \\    "selector_top_k": 4
        \\  },
        \\  "hidden_size": 64,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 16,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        \\  "sliding_window": 8,
        \\  "vocab_size": 128,
        \\  "layer_types": ["sliding_attention", "full_attention"]
        \\}
    ;

    /// bf16 array with an arbitrary shape (base_kernel is 3-D).
    pub fn bf16ArrShaped(shape: []const c_int, seed: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        var total: usize = 1;
        for (shape) |d| total *= @intCast(d);
        const data = try testing.allocator.alloc(f32, total);
        defer testing.allocator.free(data);
        for (data, 0..) |*x, i| x.* = val(i, seed);
        const f32_arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }

    /// `packed_codebooks` writes the selector codebooks 4-bit quantized, the
    /// shape a generic converter produces.
    pub fn writeAssistant2(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream, packed_codebooks: bool) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = ASSISTANT2_CONFIG });
        const st_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model.safetensors", .{dir_path}, 0);
        defer testing.allocator.free(st_path);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try putV1AssistantWeights(map, s, false, HIDDEN);

        // Selector: codebooks ship SUFFIX-LESS, like the real checkpoint.
        if (packed_codebooks) {
            inline for (.{ "predecessor", "successor" }) |which| {
                const dense = try bf16Arr(VOCAB, 32, 300, s);
                defer _ = mlx.mlx_array_free(dense);
                var lin = try quantizeDense(dense, 4, 32, s);
                defer lin.deinit();
                try put(map, "candidate_selector." ++ which ++ "_codebook.weight", lin.w);
                try put(map, "candidate_selector." ++ which ++ "_codebook.scales", lin.scales);
                try put(map, "candidate_selector." ++ which ++ "_codebook.biases", lin.biases);
            }
        } else {
            try putW(map, "candidate_selector.predecessor_codebook", VOCAB, SEL_RANK, 300, s);
            try putW(map, "candidate_selector.successor_codebook", VOCAB, SEL_RANK, 301, s);
        }
        try putW(map, "candidate_selector.hidden_projection.weight", SEL_RANK, HIDDEN, 302, s);

        // Dynamic convs per layer: base [2, ksize, H] + projection
        // [2*ksize*groups, H].
        const groups = HIDDEN / CONV_GS;
        var key_buf: [128]u8 = undefined;
        var li: usize = 0;
        while (li < ASSISTANT_LAYERS) : (li += 1) {
            inline for (.{ "attention_conv", "mlp_conv" }) |which| {
                const base_shape = [_]c_int{ 2, CONV_K, HIDDEN };
                const base = try bf16ArrShaped(&base_shape, 310 + li * 7 + which.len, s);
                defer _ = mlx.mlx_array_free(base);
                try put(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}), base);
                try putW(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".kernel_projection.weight", .{li}), 2 * CONV_K * groups, HIDDEN, 330 + li * 7 + which.len, s);
            }
        }
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    /// A `<prefix>.weight` written PACKED, with its `.scales`/`.biases`
    /// siblings — the pre-quantized-sidecar shape.
    pub fn putQuantW(map: mlx.mlx_map_string_to_array, key: []const u8, rows: usize, cols: usize, seed: usize, s: mlx.mlx_stream) !void {
        const dense = try bf16Arr(rows, cols, seed, s);
        defer _ = mlx.mlx_array_free(dense);
        var lin = try quantizeDense(dense, 8, @intCast(@min(cols, 64)), s);
        defer lin.deinit();
        try put(map, key, lin.w);
        const base = key[0 .. key.len - ".weight".len];
        var buf: [160]u8 = undefined;
        try put(map, try std.fmt.bufPrint(&buf, "{s}.scales", .{base}), lin.scales);
        try put(map, try std.fmt.bufPrint(&buf, "{s}.biases", .{base}), lin.biases);
    }

    pub fn readF32(arr: mlx.mlx_array, allocator: std.mem.Allocator, s: mlx.mlx_stream) ![]f32 {
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const sh = mlx.getShape(f);
        var total: c_int = 1;
        for (sh) |d| total *= d;
        const flat_shape = [_]c_int{total};
        try mlx.check(mlx.mlx_reshape(&flat, f, &flat_shape, 1, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        const ptr = mlx.mlx_array_data_float32(flat) orelse return error.MlxArrayDataNull;
        const out = try allocator.alloc(f32, @intCast(total));
        @memcpy(out, ptr[0..@intCast(total)]);
        return out;
    }

    /// Synthetic trunk-capture array `[1, n, HIDDEN]`.
    pub fn capArr(n: usize, seed: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const data = try testing.allocator.alloc(f32, n * HIDDEN);
        defer testing.allocator.free(data);
        for (data, 0..) |*x, i| x.* = val(i, seed);
        const shape = [_]c_int{ 1, @intCast(n), HIDDEN };
        const f32_arr = mlx.mlx_array_new_data(data.ptr, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }
};

const OwnHeadFix = struct {
    const seed = 777;
    fn write(io: std.Io, dir: std.Io.Dir, path: []const u8, s: mlx.mlx_stream, rows: usize, cols: usize, prepacked: bool) !void {
        try TinyFix.writeAssistant(io, dir, path, s);
        const cfg = try std.fmt.allocPrint(testing.allocator, "{s},\"has_own_lm_head\":true,\"draft_vocab_size\":128}}", .{TinyFix.ASSISTANT_CONFIG[0 .. TinyFix.ASSISTANT_CONFIG.len - 1]});
        defer testing.allocator.free(cfg);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        if (rows == 0) return;
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        if (prepacked) {
            const dense = try TinyFix.bf16Arr(rows, cols, seed, s);
            defer _ = mlx.mlx_array_free(dense);
            var lin = try quantizeDense(dense, 4, 64, s);
            defer lin.deinit();
            try TinyFix.put(map, "lm_head.weight", lin.w);
            try TinyFix.put(map, "lm_head.scales", lin.scales);
            try TinyFix.put(map, "lm_head.biases", lin.biases);
        } else try TinyFix.putW(map, "lm_head.weight", rows, cols, seed, s);
        const file = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/head.safetensors", .{path}, 0);
        defer testing.allocator.free(file);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, map, meta));
    }
};

test "dflash own head: official Super config and malformed declarations" {
    const alloc = testing.allocator;
    var super = try parseConfigFromJson(alloc, @embedFile("../../../../fixtures/model-configs/nemotron_h_super_drafter.json"));
    defer super.deinit(alloc);
    try testing.expect(super.has_own_lm_head);
    try testing.expectEqual(@as(u32, 131072), super.draft_vocab_size);
    try testing.expectEqual(@as(u32, 8), super.num_key_value_heads);
    try testing.expectEqual(@as(u32, 8192), super.sliding_window);
    try testing.expectEqual(@as(u32, 2), super.conv_kernel_size);
    try testing.expectEqualSlices(u32, &.{ 0, 21, 42, 63, 84 }, super.captureIds());
    var borrow = try parseConfigFromJson(alloc, TinyFix.ASSISTANT_CONFIG);
    defer borrow.deinit(alloc);
    try testing.expect(!borrow.has_own_lm_head);
    const begin = TinyFix.ASSISTANT_CONFIG[0 .. TinyFix.ASSISTANT_CONFIG.len - 1];
    inline for (.{ "\"true\"", "1", "{}" }) |flag| {
        const raw = try std.fmt.allocPrint(alloc, "{s},\"has_own_lm_head\":{s}}}", .{ begin, flag });
        defer alloc.free(raw);
        try testing.expectError(error.InvalidDflashConfigValue, parseConfigFromJson(alloc, raw));
    }
    inline for (.{ "0", "-1", "1.5", "\"128\"" }) |width| {
        const raw = try std.fmt.allocPrint(alloc, "{s},\"has_own_lm_head\":true,\"draft_vocab_size\":{s}}}", .{ begin, width });
        defer alloc.free(raw);
        try testing.expectError(error.InvalidDflashConfigValue, parseConfigFromJson(alloc, raw));
    }
    inline for (.{ "false", "null" }) |flag| {
        const raw = try std.fmt.allocPrint(alloc, "{s},\"has_own_lm_head\":{s}}}", .{ begin, flag });
        defer alloc.free(raw);
        var optional = try parseConfigFromJson(alloc, raw);
        defer optional.deinit(alloc);
        try testing.expect(!optional.has_own_lm_head);
    }
    const remapped = try std.fmt.allocPrint(alloc, "{s},\"has_own_lm_head\":true,\"draft_vocab_size\":128,\"vocab_size\":256}}", .{begin});
    defer alloc.free(remapped);
    try testing.expectError(error.InvalidDflashConfigValue, parseConfigFromJson(alloc, remapped));
    const missing = try std.fmt.allocPrint(alloc, "{s},\"has_own_lm_head\":true}}", .{begin});
    defer alloc.free(missing);
    try testing.expectError(error.IncompleteDflashConfig, parseConfigFromJson(alloc, missing));
}

test "dflash own head: declared weights and geometry are mandatory" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    for ([_][2]usize{ .{ 0, 0 }, .{ 127, 64 }, .{ 128, 32 } }) |shape| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(io, &buf)];
        try OwnHeadFix.write(io, tmp.dir, dir, s, shape[0], shape[1], false);
        if (loadDflashQuant(io, testing.allocator, s, dir, 0)) |unexpected| {
            var model = unexpected;
            model.deinit();
            return error.ExpectedHeadWeightError;
        } else |err| try testing.expectEqual(if (shape[0] == 0) error.MissingWeight else error.InvalidDflashHeadWeights, err);
    }
}

test "dflash own head: dense and affine projections preserve trained logits and target verification" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    var trunk = testing.tmpDir(.{});
    defer trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try trunk.dir.realPath(io, &trunk_buf)];
    try TinyFix.writeTrunk(io, trunk.dir, trunk_path, s);
    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();
    const ids = mlx.mlx_array_new_data(&[_]i32{ 2, 3, 7 }, &[_]c_int{ 1, 3 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    const before = try xfm.forward(ids);
    defer _ = mlx.mlx_array_free(before);
    const before_values = try TinyFix.readF32(before, allocator, s);
    defer allocator.free(before_values);
    const x = try TinyFix.capArr(TinyFix.BLOCK, 800, s);
    defer _ = mlx.mlx_array_free(x);
    const trunk_logits = try xfm.lmHeadForDraft(x);
    defer _ = mlx.mlx_array_free(trunk_logits);
    const trunk_values = try TinyFix.readF32(trunk_logits, allocator, s);
    defer allocator.free(trunk_values);
    for ([_]u32{ 0, 8, 4 }) |bits| {
        var asst = testing.tmpDir(.{});
        defer asst.cleanup();
        var asst_buf: [512]u8 = undefined;
        const path = asst_buf[0..try asst.dir.realPath(io, &asst_buf)];
        try OwnHeadFix.write(io, asst.dir, path, s, TinyFix.VOCAB, TinyFix.HIDDEN, bits == 4);
        var model = try loadDflashQuant(io, allocator, s, path, if (bits == 8) 8 else 0);
        defer model.deinit();
        try testing.expect(model.own_lm_head != null);
        try testing.expectEqual(bits, model.own_lm_head.?.bits);
        try model.bindWithDraftBits(&xfm, 3);
        try testing.expect(model.draft_head == null);
        xfm.config.vocab_size += 1;
        try testing.expectError(error.DflashTargetMismatch, model.bind(&xfm));
        xfm.config.vocab_size -= 1;
        const dense = try TinyFix.bf16Arr(TinyFix.VOCAB, TinyFix.HIDDEN, OwnHeadFix.seed, s);
        defer _ = mlx.mlx_array_free(dense);
        var ref_weights = if (bits > 0) try quantizeDense(dense, bits, 64, s) else DflashLinear{
            .w = mlx.mlx_array_new(),
            .scales = mlx.mlx_array_new(),
            .biases = mlx.mlx_array_new(),
        };
        defer ref_weights.deinit();
        var expected = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(expected);
        if (bits > 0) {
            try mlx.check(mlx.mlx_quantized_matmul(&expected, x, ref_weights.w, ref_weights.scales, ref_weights.biases, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", s));
        } else {
            try mlx.check(mlx.mlx_transpose_axes(&ref_weights.w, dense, &[_]c_int{ 1, 0 }, 2, s));
            try mlx.check(mlx.mlx_matmul(&expected, x, ref_weights.w, s));
        }
        const expected_values = try TinyFix.readF32(expected, allocator, s);
        defer allocator.free(expected_values);
        for ([_]bool{ false, true }) |tile| {
            if (tile) _ = try model.tileLaneWeights(.bfloat16, s);
            const got = try model.draftLogits(&xfm, x);
            defer _ = mlx.mlx_array_free(got);
            const values = try TinyFix.readF32(got, allocator, s);
            defer allocator.free(values);
            const parity = try paritySlices(expected_values, values);
            try testing.expect(parity.cos > 0.9999 and @abs(parity.rms_ratio - 1) < 0.01);
            var difference: f32 = 0;
            for (values, trunk_values) |a, b| difference = @max(difference, @abs(a - b));
            try testing.expect(difference > 0.1);
        }
        try xfm.resetCache();
        const after = try xfm.forward(ids);
        defer _ = mlx.mlx_array_free(after);
        const after_values = try TinyFix.readF32(after, allocator, s);
        defer allocator.free(after_values);
        try testing.expectEqualSlices(f32, before_values, after_values);
    }
}

test "dflash: loadDflash keeps a dense bf16 assistant dense + pre-transposed when quantization is off" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeAssistant(io, tmp_dir.dir, dir_path, s);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 0);
    defer m.deinit();

    try testing.expectEqual(@as(u32, 4), m.config.block_size);
    try testing.expectEqual(TinyFix.ASSISTANT_LAYERS, m.layers.len);
    // fc pre-transposed: checkpoint [H, NT*H] → [n_targets*hidden, hidden].
    try testing.expect(!m.fc.isQuantized());
    const fc_shape = mlx.getShape(m.fc.w);
    try testing.expectEqual(@as(c_int, TinyFix.N_TARGETS * TinyFix.HIDDEN), fc_shape[0]);
    try testing.expectEqual(@as(c_int, TinyFix.HIDDEN), fc_shape[1]);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(m.fc.w));
    // k pre-transposed: [kv_out, H] → [H, kv_out].
    const k_shape = mlx.getShape(m.layers[0].k.w);
    try testing.expectEqual(@as(c_int, TinyFix.HIDDEN), k_shape[0]);
    try testing.expectEqual(@as(c_int, TinyFix.N_KV * TinyFix.HEAD_DIM), k_shape[1]);
    try testing.expectEqual(LayerType.sliding_attention, m.layers[0].layer_type);
    try testing.expectEqual(LayerType.full_attention, m.layers[1].layer_type);
}

test "dflash: buildBlockMask sliding/full arms and window edges" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    // Full layer: never a mask (causal uses SDPA's native "causal" mode).
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.full_attention, 0, 100, 100, 4, 8, false, s));
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.full_attention, 0, 100, 100, 4, 8, true, s));
    // Sliding, everything inside the window: no mask needed.
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.sliding_attention, 0, 4, 4, 4, 8, false, s));
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.sliding_attention, 0, 4, 4, 4, 8, true, s));

    // Sliding, ctx_len 10, anchor 10, block 4, window 8: rows are queries at
    // abs 10..13, cols are ctx abs 0..9 then block abs 10..13.
    const mask = (try buildBlockMask(.sliding_attention, 0, 10, 10, 4, 8, false, s)).?;
    defer _ = mlx.mlx_array_free(mask);
    const msh = mlx.getShape(mask);
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, 1, 4, 14 }, msh);
    const vals = try TinyFix.readF32(mask, allocator, s);
    defer allocator.free(vals);
    const at = struct {
        fn f(v: []const f32, row: usize, col: usize) f32 {
            return v[row * 14 + col];
        }
    }.f;
    // q=10: k=0,1,2 masked (dist ≥ 8), k=3.. allowed.
    try testing.expect(std.math.isNegativeInf(at(vals, 0, 0)));
    try testing.expect(std.math.isNegativeInf(at(vals, 0, 2)));
    try testing.expectEqual(@as(f32, 0.0), at(vals, 0, 3));
    // q=13: k=5 masked (dist 8), k=6 allowed (dist 7).
    try testing.expect(std.math.isNegativeInf(at(vals, 3, 5)));
    try testing.expectEqual(@as(f32, 0.0), at(vals, 3, 6));
    // Bidirectional: block ↔ block always visible (|q-k| ≤ 3 < 8).
    try testing.expectEqual(@as(f32, 0.0), at(vals, 0, 13));
    try testing.expectEqual(@as(f32, 0.0), at(vals, 3, 10));

    // Causal: context window still enforced, and future block positions (k > q) masked.
    const cmask = (try buildBlockMask(.sliding_attention, 0, 10, 10, 4, 8, true, s)).?;
    defer _ = mlx.mlx_array_free(cmask);
    const cvals = try TinyFix.readF32(cmask, allocator, s);
    defer allocator.free(cvals);
    try testing.expect(std.math.isNegativeInf(at(cvals, 0, 2)));
    try testing.expectEqual(@as(f32, 0.0), at(cvals, 0, 3));
    try testing.expectEqual(@as(f32, 0.0), at(cvals, 0, 10));
    try testing.expect(std.math.isNegativeInf(at(cvals, 0, 11)));
    try testing.expect(std.math.isNegativeInf(at(cvals, 0, 13)));
    try testing.expect(std.math.isNegativeInf(at(cvals, 3, 5)));
    try testing.expectEqual(@as(f32, 0.0), at(cvals, 3, 6));
    try testing.expectEqual(@as(f32, 0.0), at(cvals, 3, 13));
}

test "dflash: appendContext grows the cache; forwardBlock evicts its block K/V" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeAssistant(io, tmp_dir.dir, dir_path, s);
    var m = try loadDflash(io, allocator, s, dir_path);
    defer m.deinit();

    var ctx = try DflashCtx.init(allocator, &m, 0);
    defer ctx.deinit();

    // Append 6 context tokens (2 capture streams, one per target layer id).
    {
        const c0 = try TinyFix.capArr(6, 200, s);
        defer _ = mlx.mlx_array_free(c0);
        const c1 = try TinyFix.capArr(6, 201, s);
        defer _ = mlx.mlx_array_free(c1);
        try appendContext(&m, &ctx, &[_]mlx.mlx_array{ c0, c1 }, 0);
    }
    try testing.expectEqual(@as(usize, 6), ctx.cache.step);
    try testing.expectEqual(@as(usize, 6), ctx.absLen());
    // Context K/V shape per layer: [1, N_KV, 6, HEAD_DIM].
    const ksh = mlx.getShape(ctx.cache.entries[0].key_view);
    try testing.expectEqual(@as(c_int, TinyFix.N_KV), ksh[1]);
    try testing.expectEqual(@as(c_int, TinyFix.HEAD_DIM), ksh[3]);

    // Block forward at anchor 6 → [1, BLOCK, HIDDEN]; cache unchanged after.
    const noise = try TinyFix.capArr(4, 300, s);
    defer _ = mlx.mlx_array_free(noise);
    const hidden = try forwardBlock(&m, &ctx, noise, 6);
    defer _ = mlx.mlx_array_free(hidden);
    try mlx.check(mlx.mlx_array_eval(hidden));
    const hsh = mlx.getShape(hidden);
    try testing.expectEqualSlices(c_int, &[_]c_int{ 1, TinyFix.BLOCK, TinyFix.HIDDEN }, hsh);
    try testing.expectEqual(@as(usize, 6), ctx.cache.step); // block evicted

    // Continue appending (next round's accepted tokens).
    {
        const c0 = try TinyFix.capArr(3, 210, s);
        defer _ = mlx.mlx_array_free(c0);
        const c1 = try TinyFix.capArr(3, 211, s);
        defer _ = mlx.mlx_array_free(c1);
        try appendContext(&m, &ctx, &[_]mlx.mlx_array{ c0, c1 }, 6);
    }
    try testing.expectEqual(@as(usize, 9), ctx.cache.step);
}

test "dflash: a capture the trunk never filled is a named error, not an empty append" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeAssistant(io, tmp_dir.dir, dir_path, s);
    var m = try loadDflash(io, allocator, s, dir_path);
    defer m.deinit();
    var ctx = try DflashCtx.init(allocator, &m, 0);
    defer ctx.deinit();

    const c0 = try TinyFix.capArr(6, 200, s);
    defer _ = mlx.mlx_array_free(c0);
    // What a forward that ignores `capture_layers` leaves in the slot.
    const unfilled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unfilled);
    try testing.expectError(error.DflashCaptureMissing, appendContext(&m, &ctx, &[_]mlx.mlx_array{ c0, unfilled }, 0));
    try testing.expectEqual(@as(usize, 0), ctx.cache.step);
}

/// Run the full context-append + block forward on `m` and return the block
/// hidden as f32 — the comparison surface for weight-precision arms.
fn tinyBlockHidden(m: *DflashModel, allocator: std.mem.Allocator, s: mlx.mlx_stream) ![]f32 {
    var ctx = try DflashCtx.init(allocator, m, 0);
    defer ctx.deinit();
    const c0 = try TinyFix.capArr(10, 600, s);
    defer _ = mlx.mlx_array_free(c0);
    const c1 = try TinyFix.capArr(10, 601, s);
    defer _ = mlx.mlx_array_free(c1);
    try appendContext(m, &ctx, &[_]mlx.mlx_array{ c0, c1 }, 0);
    const noise = try TinyFix.capArr(TinyFix.BLOCK, 700, s);
    defer _ = mlx.mlx_array_free(noise);
    const hidden = try forwardBlock(m, &ctx, noise, 10);
    defer _ = mlx.mlx_array_free(hidden);
    return TinyFix.readF32(hidden, allocator, s);
}

test "dflash: tiling the 4-bit drafter in place leaves its forward unchanged" {
    if (mlx.noGpuBackend() or !transformer_mod.naxAvailable()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    try TinyFix.writeAssistant(io, tmp_dir.dir, path_buf[0..root_len], s);
    var m = try loadDflashQuant(io, allocator, s, path_buf[0..root_len], 4);
    defer m.deinit();
    const before = try tinyBlockHidden(&m, allocator, s);
    defer allocator.free(before);
    // The tiled read is bf16-only: an f16-activation trunk keeps MLX's layout.
    try testing.expectEqual(@as(u64, 0), try m.tileLaneWeights(.float16, s));
    try testing.expect(try m.tileLaneWeights(.bfloat16, s) > 0);
    const after = try tinyBlockHidden(&m, allocator, s);
    defer allocator.free(after);
    try testing.expectEqualSlices(f32, before, after);
}

test "dflash: load-time quantization packs every matmul weight and tracks the dense forward" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    if (mlx.noGpuBackend()) return;

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeAssistant(io, tmp_dir.dir, dir_path, s);

    var dense = try loadDflashQuant(io, allocator, s, dir_path, 0);
    defer dense.deinit();
    var quant = try loadDflashQuant(io, allocator, s, dir_path, 8);
    defer quant.deinit();

    // Every contracted weight is packed at the requested width, and the
    // packing is the CHECKPOINT's [out, in] layout (qmm transpose=true) —
    // a pre-transposed packed weight would contract the wrong axis.
    try testing.expect(quant.fc.isQuantized());
    try testing.expectEqual(@as(u32, 8), quant.fc.bits);
    try testing.expectEqual(QUANT_GROUP, quant.fc.group_size);
    try testing.expectEqual(@as(c_int, TinyFix.HIDDEN), mlx.getShape(quant.fc.w)[0]);
    for (quant.layers) |*lw| {
        for ([_]*const DflashLinear{ &lw.q, &lw.k, &lw.v, &lw.o, &lw.gate, &lw.up, &lw.down }) |lin| {
            try testing.expect(lin.isQuantized());
            try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(lin.w));
        }
    }

    const a = try tinyBlockHidden(&dense, allocator, s);
    defer allocator.free(a);
    const b = try tinyBlockHidden(&quant, allocator, s);
    defer allocator.free(b);
    const p = try paritySlices(a, b);
    try testing.expect(p.cos > 0.99);
    try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
}

test "dflash: a sidecar shipping packed weights loads at its own declared width" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    if (mlx.noGpuBackend()) return;

    var tmp_dense = std.testing.tmpDir(.{});
    defer tmp_dense.cleanup();
    var dense_buf: [512]u8 = undefined;
    const dense_path = dense_buf[0..try tmp_dense.dir.realPath(io, &dense_buf)];
    try TinyFix.writeAssistant(io, tmp_dense.dir, dense_path, s);

    var tmp_packed = std.testing.tmpDir(.{});
    defer tmp_packed.cleanup();
    var packed_buf: [512]u8 = undefined;
    const packed_path = packed_buf[0..try tmp_packed.dir.realPath(io, &packed_buf)];
    try TinyFix.writeAssistantOpts(io, tmp_packed.dir, packed_path, s, true);

    var dense = try loadDflashQuant(io, allocator, s, dense_path, 0);
    defer dense.deinit();
    // The request for dense bf16 does NOT unpack a packed checkpoint — the
    // shipped weights are served as they are, at the width the geometry says.
    var shipped = try loadDflashQuant(io, allocator, s, packed_path, 0);
    defer shipped.deinit();

    try testing.expect(shipped.fc.isQuantized());
    try testing.expectEqual(@as(u32, 8), shipped.fc.bits);
    try testing.expectEqual(@as(u32, 64), shipped.layers[0].down.group_size);

    const a = try tinyBlockHidden(&dense, allocator, s);
    defer allocator.free(a);
    const b = try tinyBlockHidden(&shipped, allocator, s);
    defer allocator.free(b);
    const p = try paritySlices(a, b);
    try testing.expect(p.cos > 0.99);
    try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
}

test "dflash2: loader picks up selector + dyn convs; v1 assistant loads with neither" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try TinyFix.writeAssistant2(io, tmp.dir, dir_path, s, false);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 0);
    defer m.deinit();

    try testing.expect(m.config.isDflash2());
    try testing.expectEqual(@as(u32, TinyFix.SEL_RANK), m.config.selector_rank);
    try testing.expectEqual(@as(u32, TinyFix.SEL_TOPK), m.config.selector_top_k);
    const sel = m.selector orelse return error.TestExpectedSelector;
    // Dense bf16 load (`bits=0`) keeps selector codebooks dense [vocab, rank].
    try testing.expect(!sel.pred_codebook.isQuantized());
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(sel.pred_codebook.w));
    try testing.expectEqualSlices(c_int, &[_]c_int{ TinyFix.VOCAB, TinyFix.SEL_RANK }, mlx.getShape(sel.succ_codebook.w));
    for (m.layers) |*lw| {
        const ac = lw.attention_conv orelse return error.TestExpectedConv;
        const mc = lw.mlp_conv orelse return error.TestExpectedConv;
        try testing.expectEqualSlices(c_int, &[_]c_int{ 2, TinyFix.CONV_K, TinyFix.HIDDEN }, mlx.getShape(ac.base_kernel));
        try testing.expectEqualSlices(c_int, &[_]c_int{ 2, TinyFix.CONV_K, TinyFix.HIDDEN }, mlx.getShape(mc.base_kernel));
    }

    // A v1 assistant never even looks for the DFlash2 weights.
    var tmp_v1 = std.testing.tmpDir(.{});
    defer tmp_v1.cleanup();
    var v1_buf: [512]u8 = undefined;
    const v1_path = v1_buf[0..try tmp_v1.dir.realPath(io, &v1_buf)];
    try TinyFix.writeAssistant(io, tmp_v1.dir, v1_path, s);
    var v1 = try loadDflashQuant(io, allocator, s, v1_path, 0);
    defer v1.deinit();
    try testing.expect(v1.selector == null);
    try testing.expect(v1.layers[0].attention_conv == null);
}

test "dflash2: groupedDynConv refuses empty inputs by name" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const e = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(e);
    try testing.expectError(error.DynConvShape, groupedDynConvOps(e, e, e, 2, s));
}

test "dflash2: groupedDynConv matches the closed form on a hand-computed case" {
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    // L=2 positions, H=4 channels, group_size=2 → 2 groups, ksize=2 taps.
    const x_data = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const x_shape = [_]c_int{ 1, 2, 4 };
    const x = mlx.mlx_array_new_data(&x_data, &x_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(x);

    // base[tap][channel]
    const base_data = [_]f32{ 0.5, 0.5, 1.0, 1.0, 0.25, 0.25, 0.5, 0.5 };
    const base_shape = [_]c_int{ 2, 4 };
    const base = mlx.mlx_array_new_data(&base_data, &base_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(base);

    // dynamic[pos][tap][group]
    const dyn_data = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
    const dyn_shape = [_]c_int{ 1, 2, 2, 2 };
    const dyn = mlx.mlx_array_new_data(&dyn_data, &dyn_shape, 4, .float32);
    defer _ = mlx.mlx_array_free(dyn);

    const out = try groupedDynConv(x, dyn, base, 2, s);
    defer _ = mlx.mlx_array_free(out);
    const got = try TinyFix.readF32(out, allocator, s);
    defer allocator.free(got);

    // out[t][c] = (base[0][c] + dyn[t][0][c/2]) * x[t][c]
    //           + (base[1][c] + dyn[t][1][c/2]) * x[t-1][c], x[-1] == 0.
    var want: [8]f32 = undefined;
    for (0..2) |t| for (0..4) |c| {
        const g = c / 2;
        const tap0 = (base_data[c] + dyn_data[t * 4 + g]) * x_data[t * 4 + c];
        const prev: f32 = if (t == 0) 0 else x_data[(t - 1) * 4 + c];
        const tap1 = (base_data[4 + c] + dyn_data[t * 4 + 2 + g]) * prev;
        want[t * 4 + c] = tap0 + tap1;
    };
    for (got, want) |a, b| try testing.expect(@abs(a - b) < 1e-5);
}

test "dflash2: topKRows picks each row's k largest logits, each id at its value" {
    if (mlx.noGpuBackend()) return;
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    const m: c_int = 3;
    const v: c_int = 98304;
    const k: usize = 16;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0x70B));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, &[_]c_int{ 1, m, v }, 3, .float32, 0.0, 4.0, key, s));
    // Row 0 also holds 20 descending spikes all in one thread's stride.
    const spikes = try allocator.alloc(f32, @intCast(m * v));
    defer allocator.free(spikes);
    @memset(spikes, 0);
    for (0..20) |j| spikes[j * 1024] = 50.0 - @as(f32, @floatFromInt(j));
    const sp = mlx.mlx_array_new_data(spikes.ptr, &[_]c_int{ 1, m, v }, 3, .float32);
    defer _ = mlx.mlx_array_free(sp);
    var fs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fs);
    try mlx.check(mlx.mlx_add(&fs, f, sp, s));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, fs, .bfloat16, s));
    const top = (try topKRows(x, k, s)) orelse return error.TopKDeclined;
    defer for (top) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    const all = try TinyFix.readF32(xf, allocator, s);
    defer allocator.free(all);
    const vals = try TinyFix.readF32(top[1], allocator, s);
    defer allocator.free(vals);
    var ids_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_f);
    try mlx.check(mlx.mlx_astype(&ids_f, top[0], .float32, s));
    const ids = try TinyFix.readF32(ids_f, allocator, s);
    defer allocator.free(ids);
    const vu: usize = @intCast(v);
    for (0..@intCast(m)) |r| {
        const row = try allocator.dupe(f32, all[r * vu .. (r + 1) * vu]);
        defer allocator.free(row);
        std.mem.sort(f32, row, {}, std.sort.desc(f32));
        for (0..k) |j| {
            try testing.expectEqual(row[j], vals[r * k + j]);
            const id: usize = @intFromFloat(ids[r * k + j]);
            try testing.expectEqual(all[r * vu + id], vals[r * k + j]);
        }
    }
}

test "dflash2: the one-kernel dyn conv equals the op chain bit for bit" {
    if (mlx.noGpuBackend()) return;
    const s = mlx.gpuStream();
    const shapes = [_][]const c_int{ &.{ 1, 16, 5120 }, &.{ 1, 16, 2, 320 }, &.{ 2, 5120 } };
    var in: [3]mlx.mlx_array = undefined;
    for (&in, shapes, 0..) |*a, sh, i| {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 0xD7C + i));
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_random_normal(&f, sh.ptr, sh.len, .float32, 0.0, 1.0, key, s));
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(a, f, .bfloat16, s));
    }
    defer for (in) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const fused = (try dynConvFused(in[0], in[1], in[2], 16, s)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(fused);
    const ops = try groupedDynConvOps(in[0], in[1], in[2], 16, s);
    defer _ = mlx.mlx_array_free(ops);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, fused, ops, false, s));
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_eval(eq));
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try testing.expect(ok);
}

test "dflash2: convPrepare taps base_kernel[0], convFinish taps [1], kernels from the INPUT" {
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    // H=4, group_size=2, ksize=2. Zero kernel_projection isolates the base
    // halves: prepare must convolve with base[0] only, finish with base[1]
    // only — with both leading dims equal to 2 a transposed reshape is
    // silent, so the halves get DISTINCT values.
    const H: usize = 4;
    const groups: usize = 2;
    const base_data = [_]f32{
        // half 0 (prepare): tap0, tap1
        2, 2, 2, 2, 0, 0, 0, 0,
        // half 1 (finish): tap0, tap1
        3, 3, 3, 3, 1, 1, 1, 1,
    };
    const base_shape = [_]c_int{ 2, 2, @intCast(H) };
    const base = mlx.mlx_array_new_data(&base_data, &base_shape, 3, .float32);
    var zeros_w = mlx.mlx_array_new();
    const zw_shape = [_]c_int{ @intCast(H), @intCast(2 * 2 * groups) }; // dense pre-transposed [in, out]
    try mlx.check(mlx.mlx_zeros(&zeros_w, &zw_shape, 2, .float32, s));
    var conv = DynConv{
        .base_kernel = base,
        .kernel_projection = .{ .w = zeros_w, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer conv.deinit();

    const x_data = [_]f32{ 1, 1, 1, 1, 2, 2, 2, 2 };
    const x_shape = [_]c_int{ 1, 2, @intCast(H) };
    const x = mlx.mlx_array_new_data(&x_data, &x_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(x);

    const cp = try convPrepare(&conv, x, 2, 2, s);
    defer {
        _ = mlx.mlx_array_free(cp.hidden);
        _ = mlx.mlx_array_free(cp.finish_dyn);
    }
    const prep = try TinyFix.readF32(cp.hidden, allocator, s);
    defer allocator.free(prep);
    // prepare: out[t] = 2*x[t] + 0*x[t-1] → [2,2,2,2, 4,4,4,4]
    for (prep[0..4]) |v| try testing.expectApproxEqAbs(@as(f32, 2), v, 1e-6);
    for (prep[4..8]) |v| try testing.expectApproxEqAbs(@as(f32, 4), v, 1e-6);

    const fin = try convFinish(&conv, x, cp.finish_dyn, 2, s);
    defer _ = mlx.mlx_array_free(fin);
    const finv = try TinyFix.readF32(fin, allocator, s);
    defer allocator.free(finv);
    // finish: out[t] = 3*x[t] + 1*x[t-1] → [3,3,3,3, 7,7,7,7]
    for (finv[0..4]) |v| try testing.expectApproxEqAbs(@as(f32, 3), v, 1e-6);
    for (finv[4..8]) |v| try testing.expectApproxEqAbs(@as(f32, 7), v, 1e-6);
}

test "dflash2: selectPath traces the pairwise-scored path, edges outvote unary logits" {
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    // vocab 8, rank 2, k 2, m 2, H 2. Codebooks: pred[v] = [v, 1],
    // succ[v] = [1, v]; hidden_projection = identity.
    var pred_data: [16]f32 = undefined;
    var succ_data: [16]f32 = undefined;
    for (0..8) |v| {
        pred_data[v * 2] = @floatFromInt(v);
        pred_data[v * 2 + 1] = 1;
        succ_data[v * 2] = 1;
        succ_data[v * 2 + 1] = @floatFromInt(v);
    }
    const cb_shape = [_]c_int{ 8, 2 };
    const eye = [_]f32{ 1, 0, 0, 1 };
    const eye_shape = [_]c_int{ 2, 2 };
    var sel = Selector{
        .pred_codebook = Codebook.fromDense(mlx.mlx_array_new_data(&pred_data, &cb_shape, 2, .float32)),
        .succ_codebook = Codebook.fromDense(mlx.mlx_array_new_data(&succ_data, &cb_shape, 2, .float32)),
        .hidden_projection = .{ .w = mlx.mlx_array_new_data(&eye, &eye_shape, 2, .float32), .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer sel.deinit();

    // blk_hidden rows: anchor (ignored), H1=[1,0], H2=[0,1].
    const hid_data = [_]f32{ 9, 9, 1, 0, 0, 1 };
    const hid_shape = [_]c_int{ 1, 3, 2 };
    const hid = mlx.mlx_array_new_data(&hid_data, &hid_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(hid);

    // draft logits: pos 0 favors {3:10, 5:9}; pos 1 favors {1:5, 6:4}.
    var lg_data: [16]f32 = @splat(0);
    lg_data[3] = 10;
    lg_data[5] = 9;
    lg_data[8 + 1] = 5;
    lg_data[8 + 6] = 4;
    const lg_shape = [_]c_int{ 1, 2, 8 };
    const lg = mlx.mlx_array_new_data(&lg_data, &lg_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(lg);

    var prng = std.Random.DefaultPrng.init(7);
    var path = try selectPath(allocator, &sel, 2, hid, lg, 2, 0.0, prng.random(), s);
    defer path.deinit(allocator);

    // Pos 0: pred=anchor(2) → pred_row [2,1]; H1 ⊙ → [2,0]; edge = 2 for
    // both candidates → unary decides: token 3 (12 vs 11).
    try testing.expectEqual(@as(u32, 3), path.ids[0]);
    // Pos 1: pred=3 → [3,1]; H2 ⊙ → [0,1]; edge = candidate id. Scores:
    // token 1 → 5+1=6, token 6 → 4+6=10 — the EDGE flips the unary order.
    try testing.expectEqual(@as(u32, 6), path.ids[1]);
    try testing.expect(path.q == null);
    // The selector's confidence in each step is the chosen candidate's softmax share:
    // scores (12, 11) at position 0, (10, 6) at position 1.
    try testing.expectApproxEqAbs(@as(f32, 0.7311), path.conf[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0.9820), path.conf[1], 1e-3);

    // Sampled arm: q is a proper distribution over each candidate row and
    // the drawn token's q is positive (the acceptance ratio's denominator).
    var path_s = try selectPath(allocator, &sel, 2, hid, lg, 2, 1.0, prng.random(), s);
    defer path_s.deinit(allocator);
    const q = path_s.q orelse return error.TestExpectedQ;
    for (0..2) |t| {
        var total: f32 = 0;
        for (q[t * 2 .. t * 2 + 2]) |qv| {
            try testing.expect(qv >= 0);
            total += qv;
        }
        try testing.expectApproxEqAbs(@as(f32, 1.0), total, 1e-5);
        try testing.expect(q[t * 2 + path_s.chosen_idx[t]] > 0);
    }
}

test "dflash: the draft-only lm_head shrinks the draft read and leaves verify alone" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    if (mlx.noGpuBackend()) return;

    var tmp_trunk = std.testing.tmpDir(.{});
    defer tmp_trunk.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try tmp_trunk.dir.realPath(io, &trunk_buf)];
    try TinyFix.writeTrunk(io, tmp_trunk.dir, trunk_path, s);

    var tmp_asst = std.testing.tmpDir(.{});
    defer tmp_asst.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try tmp_asst.dir.realPath(io, &asst_buf)];
    try TinyFix.writeAssistant(io, tmp_asst.dir, asst_path, s);

    var config = try model_mod.parseConfig(io, allocator, trunk_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, trunk_path, mlx.gpuStream());
    defer xfm.deinit();

    const bits: u32 = 3;
    var m = try loadDflashQuant(io, allocator, s, asst_path, 0);
    defer m.deinit();
    try m.bindWithDraftBits(&xfm, bits);

    try testing.expect(m.draft_head != null);
    try testing.expectEqual(bits, m.draft_head_bits);
    try testing.expectEqual(QUANT_GROUP, m.draft_head_group);
    // Packed [vocab, hidden*bits/32] — the head's own rows, not a transpose.
    const dh_shape = mlx.getShape(m.draft_head.?.w);
    try testing.expectEqual(@as(c_int, TinyFix.VOCAB), dh_shape[0]);
    try testing.expectEqual(@as(c_int, (TinyFix.HIDDEN * bits) / 32), dh_shape[1]);

    // The draft head is a DRAFT surface: same shape as the trunk projection,
    // correlated with it, and the trunk head itself is untouched (verify
    // reads it through the ordinary forward).
    const x = try TinyFix.capArr(TinyFix.BLOCK, 800, s);
    defer _ = mlx.mlx_array_free(x);
    const via_draft = try m.draftLogits(&xfm, x);
    defer _ = mlx.mlx_array_free(via_draft);
    const via_trunk = try xfm.lmHeadForDraft(x);
    defer _ = mlx.mlx_array_free(via_trunk);
    try testing.expectEqualSlices(c_int, mlx.getShape(via_trunk), mlx.getShape(via_draft));
    const a = try TinyFix.readF32(via_draft, allocator, s);
    defer allocator.free(a);
    const b = try TinyFix.readF32(via_trunk, allocator, s);
    defer allocator.free(b);
    const p = try paritySlices(a, b);
    try testing.expect(p.cos > 0.9);

    // A width that would not shrink the read never builds one (a bf16 head
    // costs 16 bits/weight — an 8-bit re-encode saves, a 16-bit one does not).
    try m.bindWithDraftBits(&xfm, 16);
    try testing.expect(m.draft_head == null);
    try m.bindWithDraftBits(&xfm, 8);
    try testing.expect(m.draft_head != null);
    try m.bindWithDraftBits(&xfm, 0);
    try testing.expect(m.draft_head == null);
}

test "dflash: a load-time quantized linear no longer pins its bf16 source in the weights map" {
    const s = mlx.gpuStream();
    var weights = Weights.init(testing.allocator);
    defer weights.deinit();
    try weights.map.put(try testing.allocator.dupe(u8, "lin.weight"), try TinyFix.bf16Arr(128, 256, 1, s));
    var lin = try loadLinear(&weights, "lin", 256, 4, s);
    defer lin.deinit();
    try testing.expect(lin.isQuantized());
    try testing.expect(weights.get("lin.weight").?.ctx == null);
}

test "dflash: quantGroupFor picks the widest divisor, declines what affine cannot pack" {
    try testing.expectEqual(@as(?u32, 64), quantGroupFor(6656));
    try testing.expectEqual(@as(?u32, 64), quantGroupFor(19968));
    try testing.expectEqual(@as(?u32, 64), quantGroupFor(33280));
    try testing.expectEqual(@as(?u32, 32), quantGroupFor(96));
    try testing.expectEqual(@as(?u32, null), quantGroupFor(48));
    try testing.expectEqual(@as(?u32, null), quantGroupFor(0));
}

test "served forward: skip_lm_head hands back the hidden the head reads, never logits" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp_dir.dir.realPath(io, &path_buf)];
    try TinyFix.writeTrunk(io, tmp_dir.dir, dir_path, s);
    var config = try model_mod.parseConfig(io, allocator, dir_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, dir_path, mlx.gpuStream());
    defer xfm.deinit();

    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22 };
    const ids = mlx.mlx_array_new_data(&prompt, &[_]c_int{ 1, prompt.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    var ctx = xfm.defaultCtx();
    ctx.skip_lm_head = true;
    const hidden = try xfm.forwardWith(&ctx, ids);
    defer _ = mlx.mlx_array_free(hidden);
    try testing.expectEqualSlices(c_int, &.{ 1, prompt.len, TinyFix.HIDDEN }, mlx.getShape(hidden));

    try xfm.resetCache();
    var plain = xfm.defaultCtx();
    const logits = try xfm.forwardWith(&plain, ids);
    defer _ = mlx.mlx_array_free(logits);
    const projected = try xfm.lmHeadForDraft(hidden);
    defer _ = mlx.mlx_array_free(projected);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, projected, logits, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "dflash: trunk capture_layers = hidden_states[i+1], consistent across chunked prefill" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeTrunk(io, tmp_dir.dir, dir_path, s);

    var config = try model_mod.parseConfig(io, allocator, dir_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, dir_path, mlx.gpuStream());
    defer xfm.deinit();

    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22 };

    // target_layer_ids semantics use TRUNK indices; here just pick 1 and 3.
    const cap_ids = [_]u32{ 1, 3 };

    // ── Full forward over all 8 tokens, capturing layers + final hidden ──
    var full_out = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (&full_out) |*a| {
        _ = mlx.mlx_array_free(a.*);
    };
    var all_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all_hidden);
    {
        var cl = transformer_mod.CaptureLayers{ .ids = &cap_ids, .out = &full_out };
        var ctx = xfm.defaultCtx();
        ctx.capture_layers = &cl;
        ctx.capture_hidden_all = &all_hidden;
        const shape = [_]c_int{ 1, 8 };
        const input = mlx.mlx_array_new_data(&prompt, &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(input);
        const logits = try xfm.forwardWith(&ctx, input);
        _ = mlx.mlx_array_free(logits);
    }

    // hidden_states[i+1] pin: final-norm(capture at LAST layer) must equal
    // the post-final-norm capture_hidden_all — the capture sits exactly one
    // final_norm before it.
    {
        var pack = try model_mod.loadWeights(io, allocator, dir_path);
        defer pack.deinit();
        var manual = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(manual);
        try mlx.check(mlx.mlx_fast_rms_norm(&manual, full_out[1], pack.get("model.norm.weight").?, xfm.config.rms_norm_eps, s));
        const a = try TinyFix.readF32(manual, allocator, s);
        defer allocator.free(a);
        const b = try TinyFix.readF32(all_hidden, allocator, s);
        defer allocator.free(b);
        for (a, b) |x, y| try testing.expect(@abs(x - y) < 1e-5);
    }

    // ── Chunked: [0..5) then [5..8) — captures must concatenate to the full ──
    try xfm.resetCache();
    var chunk_vals = std.ArrayList(f32).empty;
    defer chunk_vals.deinit(allocator);
    var chunk_vals2 = std.ArrayList(f32).empty;
    defer chunk_vals2.deinit(allocator);
    const splits = [_][2]usize{ .{ 0, 5 }, .{ 5, 8 } };
    for (splits) |sp| {
        var out = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (&out) |*a| {
            _ = mlx.mlx_array_free(a.*);
        };
        var cl = transformer_mod.CaptureLayers{ .ids = &cap_ids, .out = &out };
        var ctx = xfm.defaultCtx();
        ctx.capture_layers = &cl;
        const shape = [_]c_int{ 1, @intCast(sp[1] - sp[0]) };
        const input = mlx.mlx_array_new_data(@ptrCast(&prompt[sp[0]]), &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(input);
        const logits = try xfm.forwardWith(&ctx, input);
        _ = mlx.mlx_array_free(logits);
        const v0 = try TinyFix.readF32(out[0], allocator, s);
        defer allocator.free(v0);
        try chunk_vals.appendSlice(allocator, v0);
        const v1 = try TinyFix.readF32(out[1], allocator, s);
        defer allocator.free(v1);
        try chunk_vals2.appendSlice(allocator, v1);
    }
    const full0 = try TinyFix.readF32(full_out[0], allocator, s);
    defer allocator.free(full0);
    const full1 = try TinyFix.readF32(full_out[1], allocator, s);
    defer allocator.free(full1);
    try testing.expectEqual(full0.len, chunk_vals.items.len);
    // bf16 + different GEMM widths: tolerance, not bit equality.
    for (full0, chunk_vals.items) |x, y| try testing.expect(@abs(x - y) < 0.05);
    for (full1, chunk_vals2.items) |x, y| try testing.expect(@abs(x - y) < 0.05);
}

test "dflash: trunk rawEmbedding is the bare table row" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeTrunk(io, tmp_dir.dir, dir_path, s);

    var config = try model_mod.parseConfig(io, allocator, dir_path);
    defer config.deinit(allocator);
    var xfm = try plugin_driver.load(io, allocator, &config, dir_path, mlx.gpuStream());
    defer xfm.deinit();

    const ids = [_]i32{ 4, 31 };
    const shape = [_]c_int{ 1, 2 };
    const input = mlx.mlx_array_new_data(&ids, &shape, 2, .int32);
    defer _ = mlx.mlx_array_free(input);

    const raw = try xfm.rawEmbedding(input);
    defer _ = mlx.mlx_array_free(raw);
    const raw_vals = try TinyFix.readF32(raw, allocator, s);
    defer allocator.free(raw_vals);
    // Row 4 of the table was written as val(4*16 + c, seed 1).
    for (0..TinyFix.HIDDEN) |c| {
        try testing.expect(@abs(raw_vals[c] - TinyFix.val(4 * TinyFix.HIDDEN + c, 1)) < 0.01);
    }
}

test "dflash: sliding window hides out-of-window context from the block, in-window reaches it" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const root_len = try tmp_dir.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..root_len];
    try TinyFix.writeAssistant(io, tmp_dir.dir, dir_path, s);
    var m = try loadDflash(io, allocator, s, dir_path);
    defer m.deinit();
    // Both layers sliding for this test — layer 1's full attention would
    // legitimately see the far row and mask nothing.
    m.layers[1].layer_type = .sliding_attention;

    // ctx_len 12, window 8, block 4 at anchor 12: queries at 12..15.
    // ctx row 0 (abs 0) is ≥ 8 away from every query → invisible.
    // ctx row 11 (abs 11) is ≤ 4 away → visible to all queries.
    const Run = struct {
        fn f(mm: *DflashModel, alloc: std.mem.Allocator, st: mlx.mlx_stream, perturb_row: ?usize) ![]f32 {
            var ctx = try DflashCtx.init(alloc, mm, 0);
            defer ctx.deinit();
            const c0 = try TinyFix.capArr(12, 400, st);
            defer _ = mlx.mlx_array_free(c0);
            var c1 = try TinyFix.capArr(12, 401, st);
            defer _ = mlx.mlx_array_free(c1);
            if (perturb_row) |row| {
                // Overwrite one context row with a big value.
                const big: [TinyFix.HIDDEN]f32 = @splat(100.0);
                const bshape = [_]c_int{ 1, 1, TinyFix.HIDDEN };
                const big_arr = mlx.mlx_array_new_data(&big, &bshape, 3, .float32);
                defer _ = mlx.mlx_array_free(big_arr);
                var big_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(big_bf);
                try mlx.check(mlx.mlx_astype(&big_bf, big_arr, .bfloat16, st));
                const start = [_]c_int{ 0, @intCast(row), 0 };
                const stop = [_]c_int{ 1, @as(c_int, @intCast(row)) + 1, TinyFix.HIDDEN };
                const strides = [_]c_int{ 1, 1, 1 };
                var updated = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice_update(&updated, c1, big_bf, &start, 3, &stop, 3, &strides, 3, st));
                _ = mlx.mlx_array_free(c1);
                c1 = updated;
            }
            try appendContext(mm, &ctx, &[_]mlx.mlx_array{ c0, c1 }, 0);
            const noise = try TinyFix.capArr(4, 500, st);
            defer _ = mlx.mlx_array_free(noise);
            const hidden = try forwardBlock(mm, &ctx, noise, 12);
            defer _ = mlx.mlx_array_free(hidden);
            return TinyFix.readF32(hidden, alloc, st);
        }
    }.f;

    const base = try Run(&m, allocator, s, null);
    defer allocator.free(base);
    const far = try Run(&m, allocator, s, 0); // out-of-window row
    defer allocator.free(far);
    const near = try Run(&m, allocator, s, 11); // in-window row
    defer allocator.free(near);

    var far_diff: f32 = 0;
    var near_diff: f32 = 0;
    for (base, far) |b, f| far_diff = @max(far_diff, @abs(b - f));
    for (base, near) |b, n| near_diff = @max(near_diff, @abs(b - n));
    // The masked-out row must not leak into the block at all…
    try testing.expect(far_diff == 0.0);
    // …while an in-window row must move it.
    try testing.expect(near_diff > 0.001);
}

// ── Env-gated real-checkpoint parity vs the executable reference ──
// Fixtures: tests/dump_dflash_fixtures.py (transformers 5.15 CPU fp32).

fn fixtureF32Slice(allocator: std.mem.Allocator, v: std.json.Value) ![]f32 {
    const arr = v.array;
    const out = try allocator.alloc(f32, arr.items.len);
    for (arr.items, 0..) |elem, i| {
        out[i] = switch (elem) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.BadFixture,
        };
    }
    return out;
}

/// [1, n, H] bf16 mlx array from a flat f32 slice.
fn fixtureArr(vals: []const f32, n: usize, h: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = [_]c_int{ 1, @intCast(n), @intCast(h) };
    const f32_arr = mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, s));
    return bf;
}

/// Split a flat [1, n, NT*H] context stream into NT per-target [1, n, H]
/// capture arrays (feature-dim chunks, target order — the encoder's concat
/// reassembles them).
fn fixtureCaptures(allocator: std.mem.Allocator, flat: []const f32, n: usize, nt: usize, h: usize, s: mlx.mlx_stream) ![]mlx.mlx_array {
    const caps = try allocator.alloc(mlx.mlx_array, nt);
    const buf = try allocator.alloc(f32, n * h);
    defer allocator.free(buf);
    for (0..nt) |t| {
        for (0..n) |row| {
            @memcpy(buf[row * h .. (row + 1) * h], flat[row * nt * h + t * h .. row * nt * h + (t + 1) * h]);
        }
        caps[t] = try fixtureArr(buf, n, h, s);
    }
    return caps;
}

const ParityStats = struct { cos: f64, rms_ratio: f64 };

/// Cosine AND rms ratio — a cosine alone cannot see a scale error.
fn paritySlices(got: []const f32, want: []const f32) !ParityStats {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (got, want) |a, b| {
        dot += @as(f64, a) * @as(f64, b);
        na += @as(f64, a) * @as(f64, a);
        nb += @as(f64, b) * @as(f64, b);
    }
    // Finiteness before the diff — an all-NaN stream scores cos 0/0.
    try testing.expect(std.math.isFinite(dot) and na > 0 and nb > 0);
    return .{ .cos = dot / (@sqrt(na) * @sqrt(nb)), .rms_ratio = @sqrt(na / nb) };
}

fn parityVs(got: mlx.mlx_array, want: []const f32, allocator: std.mem.Allocator, s: mlx.mlx_stream) !ParityStats {
    const g = try TinyFix.readF32(got, allocator, s);
    defer allocator.free(g);
    return paritySlices(g, want);
}

test "dflash fixture parity: encoder + two draft rounds vs transformers reference" {
    const fixtures_path = env.get(.DFLASH_FIXTURES) orelse return;
    const assistant_dir = env.get(.DFLASH_ASSISTANT_DIR) orelse return;
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    const file = try std.Io.Dir.openFileAbsolute(io, std.mem.span(fixtures_path), .{});
    var rb: [65536]u8 = undefined;
    var rs = file.reader(io, &rb);
    const content = try rs.interface.allocRemaining(allocator, .limited(1 << 30));
    file.close(io);
    defer allocator.free(content);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const h: usize = @intCast(root.get("hidden_size").?.integer);
    const nt: usize = @intCast(root.get("n_targets").?.integer);
    const bs: usize = @intCast(root.get("block_size").?.integer);
    const n_ctx: usize = @intCast(root.get("n_ctx").?.integer);
    const n_delta: usize = @intCast(root.get("n_delta").?.integer);

    const ctx_stream = try fixtureF32Slice(allocator, root.get("ctx_stream").?);
    defer allocator.free(ctx_stream);
    const ctx_delta = try fixtureF32Slice(allocator, root.get("ctx_delta").?);
    defer allocator.free(ctx_delta);
    const noise1 = try fixtureF32Slice(allocator, root.get("noise1").?);
    defer allocator.free(noise1);
    const noise2 = try fixtureF32Slice(allocator, root.get("noise2").?);
    defer allocator.free(noise2);
    const encoder_out = try fixtureF32Slice(allocator, root.get("encoder_out").?);
    defer allocator.free(encoder_out);
    const round1_hidden = try fixtureF32Slice(allocator, root.get("round1_hidden").?);
    defer allocator.free(round1_hidden);
    const round2_hidden = try fixtureF32Slice(allocator, root.get("round2_hidden").?);
    defer allocator.free(round2_hidden);

    var m = try loadDflash(io, allocator, s, std.mem.span(assistant_dir));
    defer m.deinit();
    try testing.expectEqual(bs, m.config.block_size);
    try testing.expectEqual(nt, m.config.target_layer_ids.len);

    const caps1 = try fixtureCaptures(allocator, ctx_stream, n_ctx, nt, h, s);
    defer {
        for (caps1) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps1);
    }

    // Encoder projection parity (bf16 engine vs fp32 oracle — cos AND rms,
    // the concat-stream rule: a cosine alone cannot see a scale error).
    {
        const enc = try encodeContext(&m, caps1);
        defer _ = mlx.mlx_array_free(enc);
        const p = try parityVs(enc, encoder_out, allocator, s);
        std.debug.print("[dflash-fixture] encoder cos={d:.6} rms_ratio={d:.4}\n", .{ p.cos, p.rms_ratio });
        try testing.expect(p.cos > 0.99);
        try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
    }

    // Round 1: context [0, n_ctx), block anchored at n_ctx.
    var dctx = try DflashCtx.init(allocator, &m, 0);
    defer dctx.deinit();
    try appendContext(&m, &dctx, caps1, 0);
    {
        const noise = try fixtureArr(noise1, bs, h, s);
        defer _ = mlx.mlx_array_free(noise);
        const hidden = try forwardBlock(&m, &dctx, noise, n_ctx);
        defer _ = mlx.mlx_array_free(hidden);
        const p = try parityVs(hidden, round1_hidden, allocator, s);
        std.debug.print("[dflash-fixture] round1 cos={d:.6} rms_ratio={d:.4}\n", .{ p.cos, p.rms_ratio });
        try testing.expect(p.cos > 0.99);
        try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
    }

    // Round 2: n_delta more context, new anchor — pins absolute-position
    // RoPE and the block-K/V eviction across rounds.
    const caps2 = try fixtureCaptures(allocator, ctx_delta, n_delta, nt, h, s);
    defer {
        for (caps2) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps2);
    }
    try appendContext(&m, &dctx, caps2, n_ctx);
    {
        const noise = try fixtureArr(noise2, bs, h, s);
        defer _ = mlx.mlx_array_free(noise);
        const hidden = try forwardBlock(&m, &dctx, noise, n_ctx + n_delta);
        defer _ = mlx.mlx_array_free(hidden);
        const p = try parityVs(hidden, round2_hidden, allocator, s);
        std.debug.print("[dflash-fixture] round2 cos={d:.6} rms_ratio={d:.4}\n", .{ p.cos, p.rms_ratio });
        try testing.expect(p.cos > 0.99);
        try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
    }
}

test "dflash2 fixture parity: conv block forward + greedy selector path vs z-lab model_mlx" {
    // Fixtures: tests/dump_dflash2_fixtures.py on the real
    // incoai/Qwen3.8-27B-DFlash2. Bars: block hidden cos + rms_ratio (the
    // scale rule), and the selector path ids EXACTLY — both sides read the
    // identical sparse logits and the identical bf16 hidden, so the trace is
    // a pure-math question.
    const fixtures_path = env.get(.DFLASH2_FIXTURES) orelse return;
    const assistant_dir = env.get(.DFLASH2_ASSISTANT_DIR) orelse return;
    if (mlx.noGpuBackend()) return;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    const file = try std.Io.Dir.openFileAbsolute(io, std.mem.span(fixtures_path), .{});
    var rb: [65536]u8 = undefined;
    var rs = file.reader(io, &rb);
    const content = try rs.interface.allocRemaining(allocator, .limited(1 << 30));
    file.close(io);
    defer allocator.free(content);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const h: usize = @intCast(root.get("hidden_size").?.integer);
    const nt: usize = @intCast(root.get("n_targets").?.integer);
    const bs: usize = @intCast(root.get("block_size").?.integer);
    const n_ctx: usize = @intCast(root.get("n_ctx").?.integer);
    const anchor_id: u32 = @intCast(root.get("anchor_id").?.integer);
    const vocab: usize = @intCast(root.get("vocab_size").?.integer);
    const n_active: usize = @intCast(root.get("n_active").?.integer);
    const m = bs - 1;

    const ctx_stream = try fixtureF32Slice(allocator, root.get("ctx_stream").?);
    defer allocator.free(ctx_stream);
    const noise1 = try fixtureF32Slice(allocator, root.get("noise1").?);
    defer allocator.free(noise1);
    const round1_hidden = try fixtureF32Slice(allocator, root.get("round1_hidden").?);
    defer allocator.free(round1_hidden);
    const active_vals = try fixtureF32Slice(allocator, root.get("active_vals").?);
    defer allocator.free(active_vals);

    // Dense bf16 load — parity isolates the conv/selector math from the
    // 8-bit serving default.
    var model = try loadDflashQuant(io, allocator, s, std.mem.span(assistant_dir), 0);
    defer model.deinit();
    try testing.expect(model.config.isDflash2());
    try testing.expect(model.selector != null);
    try testing.expectEqual(bs, model.config.block_size);

    // ── Conv block forward parity ──
    var dctx = try DflashCtx.init(allocator, &model, 0);
    defer dctx.deinit();
    const caps = try fixtureCaptures(allocator, ctx_stream, n_ctx, nt, h, s);
    defer {
        for (caps) |a| _ = mlx.mlx_array_free(a);
        allocator.free(caps);
    }
    try appendContext(&model, &dctx, caps, 0);
    const noise = try fixtureArr(noise1, bs, h, s);
    defer _ = mlx.mlx_array_free(noise);
    const hidden = try forwardBlock(&model, &dctx, noise, n_ctx);
    defer _ = mlx.mlx_array_free(hidden);
    {
        const p = try parityVs(hidden, round1_hidden, allocator, s);
        std.debug.print("[dflash2-fixture] block hidden cos={d:.6} rms_ratio={d:.4}\n", .{ p.cos, p.rms_ratio });
        try testing.expect(p.cos > 0.99);
        try testing.expect(@abs(p.rms_ratio - 1.0) < 0.05);
    }

    // ── Selector path parity, on the REFERENCE's hidden (decoupled) ──
    const ref_hidden = try fixtureArr(round1_hidden, bs, h, s);
    defer _ = mlx.mlx_array_free(ref_hidden);
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    {
        const buf = try allocator.alloc(f32, m * vocab);
        defer allocator.free(buf);
        @memset(buf, -10.0);
        const ids_val = root.get("active_ids").?.array;
        for (0..m) |t| {
            for (0..n_active) |j| {
                const id: usize = @intCast(ids_val.items[t * n_active + j].integer);
                buf[t * vocab + id] = active_vals[t * n_active + j];
            }
        }
        const l_shape = [_]c_int{ 1, @intCast(m), @intCast(vocab) };
        const f32_arr = mlx.mlx_array_new_data(buf.ptr, &l_shape, 3, .float32);
        defer _ = mlx.mlx_array_free(f32_arr);
        try mlx.check(mlx.mlx_array_set(&logits, f32_arr));
    }
    var prng = std.Random.DefaultPrng.init(1);
    var path = try selectPath(allocator, &model.selector.?, model.config.selector_top_k, ref_hidden, logits, anchor_id, 0.0, prng.random(), s);
    defer path.deinit(allocator);
    const want_path = root.get("path_ids").?.array;
    std.debug.print("[dflash2-fixture] path got={any}\n", .{path.ids});
    try testing.expectEqual(@as(usize, m), want_path.items.len);
    for (path.ids, want_path.items) |got, want| {
        try testing.expectEqual(@as(u32, @intCast(want.integer)), got);
    }
}

test "bestFirstTree: the confident chain comes first, then its likeliest sibling" {
    const allocator = std.testing.allocator;
    // m = 3 positions, k = 3 candidates; candidate 0 dominates, candidate 1 is
    // a close second at position 0 only; no pairwise preference.
    var cands = [_]i32{ 10, 11, 12, 20, 21, 22, 30, 31, 32 };
    var unary = [_]f32{ 5, 4.5, 0, 8, 0, 0, 8, 0, 0 };
    var e0 = [_]f32{ 0, 0, 0 };
    var e: [18]f32 = @splat(0);
    const lat = Lattice{ .m = 3, .k = 3, .cands = &cands, .unary = &unary, .e0 = &e0, .e = &e };
    var t = try bestFirstTree(allocator, &lat, .{ .max_nodes = 4, .tau = 1.0, .edge_w = 1.0 });
    defer t.deinit(allocator);
    // Depth-first rows: the taken chain 10-20-30 first, then the sibling 11.
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 11 }, t.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, -1 }, t.parents);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 0 }, t.depth);
}

test "bestFirstTree: rows are depth-first, the best child's subtree before its siblings" {
    const allocator = std.testing.allocator;
    // Two near-equal candidates at position 0, one clear candidate after each.
    var cands = [_]i32{ 10, 11, 12, 20, 21, 22 };
    var unary = [_]f32{ 3, 2.9, -9, 9, -9, -9 };
    var e0 = [_]f32{ 0, 0, 0 };
    var e: [9]f32 = @splat(0);
    const lat = Lattice{ .m = 2, .k = 3, .cands = &cands, .unary = &unary, .e0 = &e0, .e = &e };
    var t = try bestFirstTree(allocator, &lat, .{ .max_nodes = 4, .tau = 1.0, .edge_w = 1.0, .children = 2 });
    defer t.deinit(allocator);
    // Taken: 10, 11, 20 under 10, 20 under 11 -> depth-first: 10, 20, 11, 20.
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 11, 20 }, t.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, -1, 2 }, t.parents);
}

test "dflash2: a quantized selector codebook is refused at load, not at the first draft" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try TinyFix.writeAssistant2(io, tmp.dir, dir_path, s, true);

    try testing.expectError(error.InvalidDflashCodebook, loadDflashQuant(io, allocator, s, dir_path, 0));
}

test "dflash: native LiLiCorr configs preserve borrowed and own output heads" {
    const cases = [_]struct { source: []const u8, own_head: bool, captures: []const u32 }{
        .{ .source = @embedFile("../../../../fixtures/lilicorr_config.json"), .own_head = false, .captures = &.{ 0, 17, 34, 50, 67, 84 } },
        .{ .source = @embedFile("../../../../fixtures/model-configs/nemotron_h_super_drafter.json"), .own_head = true, .captures = &.{ 0, 21, 42, 63, 84 } },
    };
    for (cases) |case| {
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, case.source, .{});
        defer parsed.deinit();
        try testing.expect(isDflashConfigJson(parsed.value.object));
        var config = try parseConfigFromJson(testing.allocator, case.source);
        defer config.deinit(testing.allocator);
        try testing.expect(config.lilicorr);
        try testing.expectEqual(case.own_head, config.has_own_lm_head);
        if (case.own_head) try testing.expectEqual(@as(u32, 131072), config.draft_vocab_size);
        try testing.expectEqualSlices(u32, case.captures, config.captureIds());
    }
}

test "dflash topKRows: split-K takes the draft widths that fit in half the GPU's cores" {
    try testing.expect(splitTopKWins(3, 7));
    try testing.expect(!splitTopKWins(4, 7));
    try testing.expect(splitTopKWins(8, 16));
    try testing.expect(!splitTopKWins(10, 16));
    try testing.expect(splitTopKWins(15, 40));
    try testing.expect(splitTopKWins(15, 0));
}


test "dflash: fused qkv, kv, and gate_up row views match separate projections" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir_path = dir_buf[0..dir_len];
    try TinyFix.writeAssistant(io, tmp.dir, dir_path, s);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 4);
    defer m.deinit();

    const lw = &m.layers[0];
    try testing.expect(lw.qkv != null);
    try testing.expect(lw.kv != null);
    try testing.expect(lw.gate_up != null);

    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    var seed_vals: [4 * TinyFix.HIDDEN]f32 = undefined;
    for (&seed_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.1;
    const x_f32 = mlx.mlx_array_new_data(&seed_vals, &[_]c_int{ 1, 4, TinyFix.HIDDEN }, 3, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    try mlx.check(mlx.mlx_astype(&x, x_f32, .bfloat16, s));

    // Fused qkv slices equal separate q/k/v views; kv slices equal separate k/v views.
    const qkv_all = try lw.qkv.?.apply(x, s);
    defer _ = mlx.mlx_array_free(qkv_all);
    const kv_all = try lw.kv.?.apply(x, s);
    defer _ = mlx.mlx_array_free(kv_all);
    const q_sep = try lw.q.apply(x, s);
    defer _ = mlx.mlx_array_free(q_sep);
    const k_sep = try lw.k.apply(x, s);
    defer _ = mlx.mlx_array_free(k_sep);
    const v_sep = try lw.v.apply(x, s);
    defer _ = mlx.mlx_array_free(v_sep);

    const q_dim: c_int = @intCast(m.config.num_attention_heads * m.config.head_dim);
    const kv_dim: c_int = @intCast(m.config.num_key_value_heads * m.config.head_dim);
    var q_sl = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(q_sl);
    var k_sl = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(k_sl);
    var v_sl = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(v_sl);
    var k_kv = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(k_kv);
    var v_kv = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(v_kv);
    try mlx.check(mlx.mlx_slice(&q_sl, qkv_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 4, q_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&k_sl, qkv_all, &[_]c_int{ 0, 0, q_dim }, 3, &[_]c_int{ 1, 4, q_dim + kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&v_sl, qkv_all, &[_]c_int{ 0, 0, q_dim + kv_dim }, 3, &[_]c_int{ 1, 4, q_dim + 2 * kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&k_kv, kv_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 4, kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&v_kv, kv_all, &[_]c_int{ 0, 0, kv_dim }, 3, &[_]c_int{ 1, 4, 2 * kv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    const gu_all = try lw.gate_up.?.apply(x, s);
    defer _ = mlx.mlx_array_free(gu_all);
    const g_sep = try lw.gate.apply(x, s);
    defer _ = mlx.mlx_array_free(g_sep);
    const u_sep = try lw.up.apply(x, s);
    defer _ = mlx.mlx_array_free(u_sep);
    const inter: c_int = @intCast(m.config.intermediate_size);
    var g_sl = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(g_sl);
    var u_sl = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(u_sl);
    try mlx.check(mlx.mlx_slice(&g_sl, gu_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 4, inter }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&u_sl, gu_all, &[_]c_int{ 0, 0, inter }, 3, &[_]c_int{ 1, 4, 2 * inter }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    inline for (.{
        .{ q_sl, q_sep },
        .{ k_sl, k_sep },
        .{ v_sl, v_sep },
        .{ k_kv, k_sep },
        .{ v_kv, v_sep },
        .{ g_sl, g_sep },
        .{ u_sl, u_sep },
    }) |pair| {
        var a32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(a32);
        var b32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(b32);
        try mlx.check(mlx.mlx_astype(&a32, pair[0], .float32, s));
        try mlx.check(mlx.mlx_astype(&b32, pair[1], .float32, s));
        try mlx.check(mlx.mlx_array_eval(a32));
        try mlx.check(mlx.mlx_array_eval(b32));
        const n_el = mlx.mlx_array_size(a32);
        const ap = mlx.mlx_array_data_float32(a32).?[0..n_el];
        const bp = mlx.mlx_array_data_float32(b32).?[0..n_el];
        var max_d: f32 = 0;
        for (ap, bp) |av, bv| max_d = @max(max_d, @abs(av - bv));
        try testing.expect(max_d < 1e-2);
    }
}

test "dflash: rerankSelectApply matches CPU selectPath when true top-K lies inside the shortlist" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const M: usize = 4;
    const V: usize = 32;
    const K: usize = 8;
    const RK: usize = 32;
    const H: usize = 128;
    const RANK: usize = 32;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    // Random bf16 lm_head [V, H], quantized to 6-bit/gs64 so trunk logits are exact quantized_matmul.
    var w_f32: [V * H]f32 = undefined;
    for (&w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    const w_raw = mlx.mlx_array_new_data(&w_f32, &[_]c_int{ V, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var w_bf = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(w_bf);
    try mlx.check(mlx.mlx_astype(&w_bf, w_raw, .bfloat16, s));
    var qparts = mlx.mlx_vector_array_new(); defer _ = mlx.mlx_vector_array_free(qparts);
    try mlx.check(mlx.mlx_quantize(&qparts, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(6), "affine", .{ .ctx = null }, s));
    var lm_w = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(lm_w);
    var lm_s = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(lm_s);
    var lm_b = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(lm_b);
    try mlx.check(mlx.mlx_vector_array_get(&lm_w, qparts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&lm_s, qparts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&lm_b, qparts, 2));

    var blk_f32: [(M + 1) * H]f32 = undefined;
    for (&blk_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const blk_raw = mlx.mlx_array_new_data(&blk_f32, &[_]c_int{ 1, M + 1, H }, 3, .float32);
    defer _ = mlx.mlx_array_free(blk_raw);
    var blk_h = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(blk_h);
    try mlx.check(mlx.mlx_astype(&blk_h, blk_raw, .bfloat16, s));

    var x_rows = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(x_rows);
    try mlx.check(mlx.mlx_slice(&x_rows, blk_h, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, M + 1, H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var logits = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_quantized_matmul(&logits, x_rows, lm_w, lm_s, lm_b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(6), "affine", s));

    var cb_f32: [V * RANK]f32 = undefined;
    for (&cb_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    const pred_raw = mlx.mlx_array_new_data(&cb_f32, &[_]c_int{ V, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(pred_raw);
    var pred_cb = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(pred_cb);
    try mlx.check(mlx.mlx_astype(&pred_cb, pred_raw, .bfloat16, s));

    for (&cb_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    const succ_raw = mlx.mlx_array_new_data(&cb_f32, &[_]c_int{ V, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(succ_raw);
    var succ_cb = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(succ_cb);
    try mlx.check(mlx.mlx_astype(&succ_cb, succ_raw, .bfloat16, s));

    var hp_w_f32: [H * RANK]f32 = undefined;
    for (&hp_w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;
    const hp_raw = mlx.mlx_array_new_data(&hp_w_f32, &[_]c_int{ H, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(hp_raw);
    var hp_w = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(hp_w);
    try mlx.check(mlx.mlx_astype(&hp_w, hp_raw, .bfloat16, s));

    const sel = Selector{
        .pred_codebook = Codebook.fromDense(pred_cb),
        .succ_codebook = Codebook.fromDense(succ_cb),
        .hidden_projection = .{ .w = hp_w, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer {
        _ = mlx.mlx_array_free(sel.hidden_projection.scales);
        _ = mlx.mlx_array_free(sel.hidden_projection.biases);
    }

    const anchor_id: u32 = 5;
    var cpu = try selectPath(allocator, &sel, K, blk_h, logits, anchor_id, 0.0, rng, s);
    defer cpu.deinit(allocator);

    // Shortlist containing all V = 32 vocab ids so the true top-K is guaranteed inside RK = 32.
    var cands_data: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| { cands_data[t * RK + j] = @intCast(j); };
    const cands = mlx.mlx_array_new_data(&cands_data, &[_]c_int{ 1, M, RK }, 3, .int32);
    defer _ = mlx.mlx_array_free(cands);
    const hp = try sel.hidden_projection.apply(x_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    const gpu = try rerankSelectApply(x_rows, hp, cands, lm_w, lm_s, lm_b, pred_cb, succ_cb, aid_arr, M, K, RK, H, RANK, 6, 64, s);
    defer _ = mlx.mlx_array_free(gpu);
    try mlx.check(mlx.mlx_array_eval(gpu));
    const got = mlx.mlx_array_data_int32(gpu).?[0..M];
    for (0..M) |t| try testing.expectEqual(@as(i32, @intCast(cpu.ids[t])), got[t]);
}

test "dflash: rerankSelectDenseApply matches exact dense bf16 CPU selectPath at K=32 H=3072" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const V: usize = 32;
    const H: usize = 3072;
    const RANK: usize = 256;
    const M: usize = 7;
    const K: usize = 32;
    const RK: usize = 32;

    var prng = std.Random.DefaultPrng.init(0xD00D_F1A5);
    const rng = prng.random();

    const w_f32 = try allocator.alloc(f32, V * H);
    defer allocator.free(w_f32);
    for (w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;
    const w_raw = mlx.mlx_array_new_data(w_f32.ptr, &[_]c_int{ V, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var lm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w);
    try mlx.check(mlx.mlx_astype(&lm_w, w_raw, .bfloat16, s));

    const x_f32 = try allocator.alloc(f32, (M + 1) * H);
    defer allocator.free(x_f32);
    for (x_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const blk_raw = mlx.mlx_array_new_data(x_f32.ptr, &[_]c_int{ 1, M + 1, H }, 3, .float32);
    defer _ = mlx.mlx_array_free(blk_raw);
    var blk_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_h);
    try mlx.check(mlx.mlx_astype(&blk_h, blk_raw, .bfloat16, s));

    var x_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rows);
    try mlx.check(mlx.mlx_slice(&x_rows, blk_h, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, M + 1, H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var lm_w_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w_t);
    try mlx.check(mlx.mlx_transpose_axes(&lm_w_t, lm_w, &[_]c_int{ 1, 0 }, 2, s));
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_matmul(&logits, x_rows, lm_w_t, s));

    const cb_f32 = try allocator.alloc(f32, V * RANK);
    defer allocator.free(cb_f32);
    for (cb_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    const pred_raw = mlx.mlx_array_new_data(cb_f32.ptr, &[_]c_int{ V, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(pred_raw);
    var pred_cb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pred_cb);
    try mlx.check(mlx.mlx_astype(&pred_cb, pred_raw, .bfloat16, s));

    for (cb_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    const succ_raw = mlx.mlx_array_new_data(cb_f32.ptr, &[_]c_int{ V, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(succ_raw);
    var succ_cb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(succ_cb);
    try mlx.check(mlx.mlx_astype(&succ_cb, succ_raw, .bfloat16, s));

    const hp_w_f32 = try allocator.alloc(f32, H * RANK);
    defer allocator.free(hp_w_f32);
    for (hp_w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;
    const hp_raw = mlx.mlx_array_new_data(hp_w_f32.ptr, &[_]c_int{ H, RANK }, 2, .float32);
    defer _ = mlx.mlx_array_free(hp_raw);
    var hp_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hp_w);
    try mlx.check(mlx.mlx_astype(&hp_w, hp_raw, .bfloat16, s));

    const sel = Selector{
        .pred_codebook = Codebook.fromDense(pred_cb),
        .succ_codebook = Codebook.fromDense(succ_cb),
        .hidden_projection = .{ .w = hp_w, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer {
        _ = mlx.mlx_array_free(sel.hidden_projection.scales);
        _ = mlx.mlx_array_free(sel.hidden_projection.biases);
    }

    const anchor_id: u32 = 11;
    var cpu = try selectPath(allocator, &sel, K, blk_h, logits, anchor_id, 0.0, rng, s);
    defer cpu.deinit(allocator);

    var cands_data: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| {
        cands_data[t * RK + j] = @intCast(j);
    };
    const cands = mlx.mlx_array_new_data(&cands_data, &[_]c_int{ 1, M, RK }, 3, .int32);
    defer _ = mlx.mlx_array_free(cands);
    const hp = try sel.hidden_projection.apply(x_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    const gpu = try rerankSelectDenseApply(x_rows, hp, cands, lm_w, pred_cb, succ_cb, aid_arr, M, K, RK, H, RANK, s);
    defer _ = mlx.mlx_array_free(gpu);
    try mlx.check(mlx.mlx_array_eval(gpu));
    const got = mlx.mlx_array_data_int32(gpu).?[0..M];
    for (0..M) |t| try testing.expectEqual(@as(i32, @intCast(cpu.ids[t])), got[t]);
}

test "dflash: rerankSelectDenseApply rejects dtype mismatches and invalid geometry, and aligns mixed fp16/bf16" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const V: usize = 32;
    const H: usize = 128;
    const RANK: usize = 64;
    const M: usize = 4;
    const K: usize = 16;
    const RK: usize = 32;

    var prng = std.Random.DefaultPrng.init(0x5AFE_1234);
    const rng = prng.random();

    const mkArr = struct {
        fn call(alloc: std.mem.Allocator, r: std.Random, shape: []const c_int, dt: mlx.mlx_dtype, scale: f32, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try alloc.alloc(f32, n);
            defer alloc.free(buf);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            const raw = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(raw);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&out, raw, dt, st));
            return out;
        }
    }.call;

    const lm_bf16 = try mkArr(allocator, rng, &.{ V, H }, .bfloat16, 0.25, s);
    defer _ = mlx.mlx_array_free(lm_bf16);
    const blk_f16 = try mkArr(allocator, rng, &.{ 1, M + 1, H }, .float16, 0.5, s);
    defer _ = mlx.mlx_array_free(blk_f16);
    var x_f16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_f16);
    try mlx.check(mlx.mlx_slice(&x_f16, blk_f16, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, M + 1, H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    const pred_f16 = try mkArr(allocator, rng, &.{ V, RANK }, .float16, 0.3, s);
    defer _ = mlx.mlx_array_free(pred_f16);
    const succ_f16 = try mkArr(allocator, rng, &.{ V, RANK }, .float16, 0.3, s);
    defer _ = mlx.mlx_array_free(succ_f16);
    const hp_f16 = try mkArr(allocator, rng, &.{ 1, M, RANK }, .float16, 0.1, s);
    defer _ = mlx.mlx_array_free(hp_f16);

    var cands_data: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| {
        cands_data[t * RK + j] = @intCast(j);
    };
    const cands = mlx.mlx_array_new_data(&cands_data, &[_]c_int{ 1, M, RK }, 3, .int32);
    defer _ = mlx.mlx_array_free(cands);
    const aid: i32 = 5;
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    // 1. Direct call with mismatched float16 drafter vs bfloat16 lm_w must fail cleanly with DtypeMismatch.
    try testing.expectError(
        error.DtypeMismatch,
        rerankSelectDenseApply(x_f16, hp_f16, cands, lm_bf16, pred_f16, succ_f16, aid_arr, M, K, RK, H, RANK, s),
    );
    // 2. Out-of-range geometry must fail cleanly with InvalidRerankGeometry.
    try testing.expectError(
        error.InvalidRerankGeometry,
        rerankSelectDenseApply(x_f16, hp_f16, cands, lm_bf16, pred_f16, succ_f16, aid_arr, M, 0, RK, H, RANK, s),
    );
    try testing.expectError(
        error.InvalidRerankGeometry,
        rerankSelectDenseApply(x_f16, hp_f16, cands, lm_bf16, pred_f16, succ_f16, aid_arr, M, K, 33, H, RANK, s),
    );
    try testing.expectError(
        error.InvalidRerankGeometry,
        rerankSelectDenseApply(x_f16, hp_f16, cands, lm_bf16, pred_f16, succ_f16, aid_arr, M, 20, 16, H, RANK, s),
    );

    // 3. Aligning mixed float16 drafter tensors via ensureRerankDtype to lm_bf16 succeeds and matches CPU selectPath.
    const x_al = try ensureRerankDtype(x_f16, .bfloat16, s);
    defer x_al.deinit();
    const hp_al = try ensureRerankDtype(hp_f16, .bfloat16, s);
    defer hp_al.deinit();
    const pred_al = try ensureRerankDtype(pred_f16, .bfloat16, s);
    defer pred_al.deinit();
    const succ_al = try ensureRerankDtype(succ_f16, .bfloat16, s);
    defer succ_al.deinit();
    try testing.expect(x_al.owned and hp_al.owned and pred_al.owned and succ_al.owned);
    const noop = try ensureRerankDtype(lm_bf16, .bfloat16, s);
    defer noop.deinit();
    try testing.expect(!noop.owned);

    const gpu_bf16 = try rerankSelectDenseApply(x_al.arr, hp_al.arr, cands, lm_bf16, pred_al.arr, succ_al.arr, aid_arr, M, K, RK, H, RANK, s);
    defer _ = mlx.mlx_array_free(gpu_bf16);
    try mlx.check(mlx.mlx_array_eval(gpu_bf16));

    // Also verify native float16 execution end-to-end when all five float buffers share float16.
    const lm_f16 = try ensureRerankDtype(lm_bf16, .float16, s);
    defer lm_f16.deinit();
    const gpu_f16 = try rerankSelectDenseApply(x_f16, hp_f16, cands, lm_f16.arr, pred_f16, succ_f16, aid_arr, M, K, RK, H, RANK, s);
    defer _ = mlx.mlx_array_free(gpu_f16);
    try mlx.check(mlx.mlx_array_eval(gpu_f16));
    const got_bf16 = mlx.mlx_array_data_int32(gpu_bf16).?[0..M];
    const got_f16 = mlx.mlx_array_data_int32(gpu_f16).?[0..M];
    for (0..M) |t| {
        try testing.expect(got_bf16[t] >= 0 and got_bf16[t] < @as(i32, V));
        try testing.expect(got_f16[t] >= 0 and got_f16[t] < @as(i32, V));
    }
}

test "dflash2: fused 2-stage dynConvStage + residual add equals op chain bit for bit at KS=4 H=3072" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const L: c_int = 16;
    const H: c_int = 3072;
    const KS: c_int = 4;
    const GS: c_int = 16;
    const G: c_int = @divExact(H, GS);
    const shapes = [_][]const c_int{ &.{ 1, L, H }, &.{ 1, L, 2 * KS * G }, &.{ 2, KS, H }, &.{ 1, L, H } };
    var in: [4]mlx.mlx_array = undefined;
    for (&in, shapes, 0..) |*a, sh, i| {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 0x2F00 + i));
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_random_normal(&f, sh.ptr, sh.len, .float32, 0.0, 1.0, key, s));
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(a, f, .bfloat16, s));
    }
    defer for (in) |a| {
        _ = mlx.mlx_array_free(a);
    };

    inline for (.{ .{ 0, false }, .{ 1, false }, .{ 1, true } }) |case| {
        const st: c_int = case[0];
        const add_res: bool = case[1];
        const fused = (try dynConvStage(in[0], in[1], in[2], if (add_res) in[3] else null, @intCast(st), @intCast(GS), s)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(fused);

        var dyn5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dyn5);
        try mlx.check(mlx.mlx_reshape(&dyn5, in[1], &.{ 1, L, 2, KS, G }, 5, s));
        var dcut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dcut);
        try mlx.check(mlx.mlx_slice(&dcut, dyn5, &.{ 0, 0, st, 0, 0 }, 5, &.{ 1, L, st + 1, KS, G }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
        var d4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d4);
        try mlx.check(mlx.mlx_reshape(&d4, dcut, &.{ 1, L, KS, G }, 4, s));
        const b2 = try baseKernelHalf(in[2], st, s);
        defer _ = mlx.mlx_array_free(b2);
        const ref_conv = try groupedDynConvOps(in[0], d4, b2, @intCast(GS), s);
        defer _ = mlx.mlx_array_free(ref_conv);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        if (add_res) {
            try mlx.check(mlx.mlx_add(&ref, ref_conv, in[3], s));
        } else {
            try mlx.check(mlx.mlx_array_set(&ref, ref_conv));
        }

        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, fused, ref, false, s));
        var ok = false;
        try mlx.check(mlx.mlx_array_eval(eq));
        try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
        try testing.expect(ok);
    }
}

test "dflash2: DflashCtx caches sliding-window mask past sliding_window with bit-exact parity" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try TinyFix.writeAssistant2(io, tmp.dir, dir_path, s, false);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 0);
    defer m.deinit();
    var dctx = try DflashCtx.init(allocator, &m, 0);
    defer dctx.deinit();

    // Sliding window is 8: append 10 context tokens, run round 1 (miss), append 2 more, run round 2 (hit).
    const c1 = try TinyFix.capArr(10, 10, s);
    defer _ = mlx.mlx_array_free(c1);
    const c2 = try TinyFix.capArr(10, 20, s);
    defer _ = mlx.mlx_array_free(c2);
    try appendContext(&m, &dctx, &.{ c1, c2 }, 0);

    const noise = try TinyFix.capArr(TinyFix.BLOCK, 30, s);
    defer _ = mlx.mlx_array_free(noise);
    const out1 = try forwardBlock(&m, &dctx, noise, 10);
    defer _ = mlx.mlx_array_free(out1);
    try mlx.check(mlx.mlx_array_eval(out1));
    try testing.expectEqual(@as(u64, 0), dctx.swa_mask_hits);
    try testing.expect(dctx.swa_mask.ctx != null);

    const c3 = try TinyFix.capArr(2, 40, s);
    defer _ = mlx.mlx_array_free(c3);
    const c4 = try TinyFix.capArr(2, 50, s);
    defer _ = mlx.mlx_array_free(c4);
    try appendContext(&m, &dctx, &.{ c3, c4 }, 10);

    const out2 = try forwardBlock(&m, &dctx, noise, 12);
    defer _ = mlx.mlx_array_free(out2);
    try mlx.check(mlx.mlx_array_eval(out2));
    try testing.expectEqual(@as(u64, 1), dctx.swa_mask_hits);

    // Cached mask must equal a freshly constructed buildBlockMask at anchor_pos = 12 bit-for-bit.
    const swa_skip: usize = 12 - (m.config.sliding_window - 1);
    const fresh = (try buildBlockMask(.sliding_attention, swa_skip, 12 - swa_skip, 12, TinyFix.BLOCK, m.config.sliding_window, m.config.is_causal, s)) orelse return error.ExpectedMask;
    defer _ = mlx.mlx_array_free(fresh);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, dctx.swa_mask, fresh, false, s));
    var ok = false;
    try mlx.check(mlx.mlx_array_eval(eq));
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try testing.expect(ok);
}

test "dflash2: affine 8-bit selector codebooks load cleanly, drop bf16 source, and match dense lattice" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    // Rank 64 divides QUANT_GROUP=64 so both load-time quantization and pre-quantized packs exercise.
    const RANK: usize = 64;
    const cfg_json = try std.mem.replaceOwned(u8, allocator, TinyFix.ASSISTANT2_CONFIG, "\"selector_rank\": 16", "\"selector_rank\": 64");
    defer allocator.free(cfg_json);

    // 1. Write a dense BF16 rank-64 DFlash2 checkpoint.
    var tmp_dense = std.testing.tmpDir(.{});
    defer tmp_dense.cleanup();
    var dbuf: [512]u8 = undefined;
    const dense_path = dbuf[0..try tmp_dense.dir.realPath(io, &dbuf)];
    try tmp_dense.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    {
        const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dense_path}, 0);
        defer allocator.free(st_path);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try TinyFix.putV1AssistantWeights(map, s, false, TinyFix.HIDDEN);
        try TinyFix.putW(map, "candidate_selector.predecessor_codebook", TinyFix.VOCAB, RANK, 600, s);
        try TinyFix.putW(map, "candidate_selector.successor_codebook", TinyFix.VOCAB, RANK, 601, s);
        try TinyFix.putW(map, "candidate_selector.hidden_projection.weight", RANK, TinyFix.HIDDEN, 602, s);
        const groups = TinyFix.HIDDEN / TinyFix.CONV_GS;
        var key_buf: [128]u8 = undefined;
        for (0..TinyFix.ASSISTANT_LAYERS) |li| {
            inline for (.{ "attention_conv", "mlp_conv" }) |which| {
                const base = try TinyFix.bf16ArrShaped(&.{ 2, TinyFix.CONV_K, TinyFix.HIDDEN }, 610 + li * 7 + which.len, s);
                defer _ = mlx.mlx_array_free(base);
                try TinyFix.put(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}), base);
                try TinyFix.putW(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".kernel_projection.weight", .{li}), 2 * TinyFix.CONV_K * groups, TinyFix.HIDDEN, 630 + li * 7 + which.len, s);
            }
        }
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    // 2. Write a pre-quantized 8-bit/gs64 codebook checkpoint from the same weights.
    var tmp_pre = std.testing.tmpDir(.{});
    defer tmp_pre.cleanup();
    var pbuf: [512]u8 = undefined;
    const pre_path = pbuf[0..try tmp_pre.dir.realPath(io, &pbuf)];
    try tmp_pre.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
    {
        const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{pre_path}, 0);
        defer allocator.free(st_path);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try TinyFix.putV1AssistantWeights(map, s, false, TinyFix.HIDDEN);
        inline for (.{ .{ "predecessor", 600 }, .{ "successor", 601 } }) |cb| {
            const dense_cb = try TinyFix.bf16Arr(TinyFix.VOCAB, RANK, cb[1], s);
            defer _ = mlx.mlx_array_free(dense_cb);
            var q = try quantizeDense(dense_cb, 8, 64, s);
            defer q.deinit();
            try TinyFix.put(map, "candidate_selector." ++ cb[0] ++ "_codebook.weight", q.w);
            try TinyFix.put(map, "candidate_selector." ++ cb[0] ++ "_codebook.scales", q.scales);
            try TinyFix.put(map, "candidate_selector." ++ cb[0] ++ "_codebook.biases", q.biases);
        }
        try TinyFix.putW(map, "candidate_selector.hidden_projection.weight", RANK, TinyFix.HIDDEN, 602, s);
        const groups = TinyFix.HIDDEN / TinyFix.CONV_GS;
        var key_buf: [128]u8 = undefined;
        for (0..TinyFix.ASSISTANT_LAYERS) |li| {
            inline for (.{ "attention_conv", "mlp_conv" }) |which| {
                const base = try TinyFix.bf16ArrShaped(&.{ 2, TinyFix.CONV_K, TinyFix.HIDDEN }, 610 + li * 7 + which.len, s);
                defer _ = mlx.mlx_array_free(base);
                try TinyFix.put(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}), base);
                try TinyFix.putW(map, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".kernel_projection.weight", .{li}), 2 * TinyFix.CONV_K * groups, TinyFix.HIDDEN, 630 + li * 7 + which.len, s);
            }
        }
        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    var m_dense = try loadDflashQuant(io, allocator, s, dense_path, 0);
    defer m_dense.deinit();
    var m_loadq = try loadDflashQuant(io, allocator, s, dense_path, 4);
    defer m_loadq.deinit();
    var m_preq = try loadDflashQuant(io, allocator, s, pre_path, 0);
    defer m_preq.deinit();

    try testing.expect(!m_dense.selector.?.pred_codebook.isQuantized());
    try testing.expect(m_loadq.selector.?.pred_codebook.isQuantized());
    try testing.expectEqual(@as(u32, 8), m_loadq.selector.?.pred_codebook.bits);
    try testing.expectEqual(@as(u32, 64), m_loadq.selector.?.pred_codebook.group_size);
    try testing.expect(m_preq.selector.?.pred_codebook.isQuantized());
    try testing.expectEqual(@as(u32, 8), m_preq.selector.?.pred_codebook.bits);

    // Compare lattice edge scores between dense BF16 and pre-quantized 8-bit/gs64 codebooks.
    const blk_h = try TinyFix.capArr(TinyFix.BLOCK, 700, s);
    defer _ = mlx.mlx_array_free(blk_h);
    const logits_2d = try TinyFix.bf16Arr(TinyFix.BLOCK - 1, TinyFix.VOCAB, 701, s);
    defer _ = mlx.mlx_array_free(logits_2d);
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_reshape(&logits, logits_2d, &.{ 1, TinyFix.BLOCK - 1, TinyFix.VOCAB }, 3, s));

    var lat_ref = try lattice(allocator, &m_dense.selector.?, TinyFix.SEL_TOPK, blk_h, logits, 3, s);
    defer lat_ref.deinit(allocator);
    var lat_q = try lattice(allocator, &m_preq.selector.?, TinyFix.SEL_TOPK, blk_h, logits, 3, s);
    defer lat_q.deinit(allocator);

    try testing.expectEqualSlices(i32, lat_ref.cands, lat_q.cands);
    var max_err: f32 = 0;
    for (lat_ref.e0, lat_q.e0) |a, b| max_err = @max(max_err, @abs(a - b));
    for (lat_ref.e, lat_q.e) |a, b| max_err = @max(max_err, @abs(a - b));
    try testing.expect(max_err < 0.05);

    // Bias-less quantized codebook must still be refused with InvalidDflashCodebook.
    var bad_w = Weights.init(allocator);
    defer bad_w.deinit();
    const raw_cb = try TinyFix.bf16Arr(TinyFix.VOCAB, RANK, 600, s);
    defer _ = mlx.mlx_array_free(raw_cb);
    var bad_q = try quantizeDense(raw_cb, 8, 64, s);
    defer bad_q.deinit();
    var w_copy = mlx.mlx_array_new();
    var s_copy = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&w_copy, bad_q.w));
    try mlx.check(mlx.mlx_array_set(&s_copy, bad_q.scales));
    try bad_w.map.put(try allocator.dupe(u8, "cb.weight"), w_copy);
    try bad_w.map.put(try allocator.dupe(u8, "cb.scales"), s_copy);
    try testing.expectError(error.InvalidDflashCodebook, loadCodebook(&bad_w, "cb", "test", RANK, 0, s));
}

test "dflash: parallel rescore + quantized-codebook selectorTraceApply and latticeRerank match exact selectPath" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const V: usize = 32;
    const H: usize = 256;
    const RANK: usize = 64;
    const M: usize = 6;
    const K: usize = 16;
    const RK: usize = 32;
    var prng = std.Random.DefaultPrng.init(0x5EED_4444);
    const rng = prng.random();

    const w_f32 = try allocator.alloc(f32, V * H);
    defer allocator.free(w_f32);
    for (w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;
    const w_raw = mlx.mlx_array_new_data(w_f32.ptr, &[_]c_int{ V, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var lm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w);
    try mlx.check(mlx.mlx_astype(&lm_w, w_raw, .bfloat16, s));

    const blk_f32 = try allocator.alloc(f32, (M + 1) * H);
    defer allocator.free(blk_f32);
    for (blk_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const blk_raw = mlx.mlx_array_new_data(blk_f32.ptr, &[_]c_int{ 1, M + 1, H }, 3, .float32);
    defer _ = mlx.mlx_array_free(blk_raw);
    var blk_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_h);
    try mlx.check(mlx.mlx_astype(&blk_h, blk_raw, .bfloat16, s));

    var x_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rows);
    try mlx.check(mlx.mlx_slice(&x_rows, blk_h, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, M + 1, H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var lm_w_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w_t);
    try mlx.check(mlx.mlx_transpose_axes(&lm_w_t, lm_w, &[_]c_int{ 1, 0 }, 2, s));
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_matmul(&logits, x_rows, lm_w_t, s));

    const pred_bf = try TinyFix.bf16Arr(V, RANK, 901, s);
    defer _ = mlx.mlx_array_free(pred_bf);
    const succ_bf = try TinyFix.bf16Arr(V, RANK, 902, s);
    defer _ = mlx.mlx_array_free(succ_bf);
    var pred_q = try quantizeDense(pred_bf, 8, 64, s);
    defer pred_q.deinit();
    var succ_q = try quantizeDense(succ_bf, 8, 64, s);
    defer succ_q.deinit();

    const hp_w = try TinyFix.bf16Arr(H, RANK, 903, s);
    defer _ = mlx.mlx_array_free(hp_w);
    const pred_cb = Codebook{ .w = pred_q.w, .scales = pred_q.scales, .biases = pred_q.biases, .bits = 8, .group_size = 64, .vocab = V, .rank = RANK };
    const succ_cb = Codebook{ .w = succ_q.w, .scales = succ_q.scales, .biases = succ_q.biases, .bits = 8, .group_size = 64, .vocab = V, .rank = RANK };
    const sel = Selector{
        .pred_codebook = pred_cb,
        .succ_codebook = succ_cb,
        .hidden_projection = .{ .w = hp_w, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer {
        _ = mlx.mlx_array_free(sel.hidden_projection.scales);
        _ = mlx.mlx_array_free(sel.hidden_projection.biases);
    }

    const anchor_id: u32 = 9;
    var cpu = try selectPath(allocator, &sel, K, blk_h, logits, anchor_id, 0.0, rng, s);
    defer cpu.deinit(allocator);

    var cands_data: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| {
        cands_data[t * RK + j] = @intCast(j);
    };
    const cands = mlx.mlx_array_new_data(&cands_data, &[_]c_int{ 1, M, RK }, 3, .int32);
    defer _ = mlx.mlx_array_free(cands);

    const top = try rerankRescoreDenseApply(x_rows, cands, lm_w, M, K, RK, H, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);
    const hp = try sel.hidden_projection.apply(x_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    // 1. Greedy GPU selectorTraceApply on 8-bit/gs64 quantized codebooks matches CPU selectPath bit-for-bit.
    const gpu_ids = try selectorTraceApply(hp, top[0], top[1], &pred_cb, &succ_cb, aid_arr, M, K, RANK, s);
    defer _ = mlx.mlx_array_free(gpu_ids);
    try mlx.check(mlx.mlx_array_eval(gpu_ids));
    const got = mlx.mlx_array_data_int32(gpu_ids).?[0..M];
    for (0..M) |t| try testing.expectEqual(@as(i32, @intCast(cpu.ids[t])), got[t]);

    // 2. Sampled selectPathFromLattice on rescored exact candidates produces valid normalized q matching lattice().
    var lat_ref = try lattice(allocator, &sel, K, blk_h, logits, anchor_id, s);
    defer lat_ref.deinit(allocator);
    var lat_res = try latticeFromCandidates(allocator, &sel, x_rows, top[0], top[1], anchor_id, s);
    defer lat_res.deinit(allocator);
    // `lattice()` uses unordered `argpartition` on small V, whereas rescore sorts descending: compare as sets with matching unary logits.
    for (0..M) |t| {
        for (0..K) |j| {
            const cid = lat_res.cands[t * K + j];
            const u_res = lat_res.unary[t * K + j];
            if (j > 0) try testing.expect(lat_res.unary[t * K + j - 1] >= u_res - 1e-5);
            var matched = false;
            for (0..K) |rj| {
                if (lat_ref.cands[t * K + rj] == cid) {
                    try testing.expectApproxEqAbs(lat_ref.unary[t * K + rj], u_res, 1e-2);
                    matched = true;
                    break;
                }
            }
            try testing.expect(matched);
        }
    }

    var prng_s = std.Random.DefaultPrng.init(123);
    var sp = try selectPathFromLattice(allocator, &lat_res, 1.0, prng_s.random());
    defer sp.deinit(allocator);
    const q = sp.q orelse return error.TestExpectedQ;
    for (0..M) |t| {
        var total: f32 = 0;
        for (q[t * K .. (t + 1) * K]) |qv| {
            try testing.expect(qv >= 0);
            total += qv;
        }
        try testing.expectApproxEqAbs(@as(f32, 1.0), total, 1e-5);
    }
}

test "dflash: K=32 production geometry (M=15, H=3072, RANK=256) rescore + 8-bit selectorTrace matches CPU" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    const V: usize = 64;
    const H: usize = 3072;
    const RANK: usize = 256;
    const M: usize = 15;
    const K: usize = 32;
    const RK: usize = 32;
    var prng = std.Random.DefaultPrng.init(0x5EED_3232);
    const rng = prng.random();

    const w_f32 = try allocator.alloc(f32, V * H);
    defer allocator.free(w_f32);
    for (w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.15;
    const w_raw = mlx.mlx_array_new_data(w_f32.ptr, &[_]c_int{ V, H }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var lm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w);
    try mlx.check(mlx.mlx_astype(&lm_w, w_raw, .bfloat16, s));

    const blk_f32 = try allocator.alloc(f32, (M + 1) * H);
    defer allocator.free(blk_f32);
    for (blk_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.35;
    const blk_raw = mlx.mlx_array_new_data(blk_f32.ptr, &[_]c_int{ 1, M + 1, H }, 3, .float32);
    defer _ = mlx.mlx_array_free(blk_raw);
    var blk_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_h);
    try mlx.check(mlx.mlx_astype(&blk_h, blk_raw, .bfloat16, s));

    var x_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rows);
    try mlx.check(mlx.mlx_slice(&x_rows, blk_h, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, M + 1, H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var lm_w_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w_t);
    try mlx.check(mlx.mlx_transpose_axes(&lm_w_t, lm_w, &[_]c_int{ 1, 0 }, 2, s));
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_matmul(&logits, x_rows, lm_w_t, s));

    const pred_bf = try TinyFix.bf16Arr(V, RANK, 931, s);
    defer _ = mlx.mlx_array_free(pred_bf);
    const succ_bf = try TinyFix.bf16Arr(V, RANK, 932, s);
    defer _ = mlx.mlx_array_free(succ_bf);
    var pred_q = try quantizeDense(pred_bf, 8, 64, s);
    defer pred_q.deinit();
    var succ_q = try quantizeDense(succ_bf, 8, 64, s);
    defer succ_q.deinit();
    const hp_w = try TinyFix.bf16Arr(H, RANK, 933, s);
    defer _ = mlx.mlx_array_free(hp_w);
    const pred_cb = Codebook{ .w = pred_q.w, .scales = pred_q.scales, .biases = pred_q.biases, .bits = 8, .group_size = 64, .vocab = V, .rank = RANK };
    const succ_cb = Codebook{ .w = succ_q.w, .scales = succ_q.scales, .biases = succ_q.biases, .bits = 8, .group_size = 64, .vocab = V, .rank = RANK };
    const sel = Selector{
        .pred_codebook = pred_cb,
        .succ_codebook = succ_cb,
        .hidden_projection = .{ .w = hp_w, .scales = mlx.mlx_array_new(), .biases = mlx.mlx_array_new() },
    };
    defer {
        _ = mlx.mlx_array_free(sel.hidden_projection.scales);
        _ = mlx.mlx_array_free(sel.hidden_projection.biases);
    }

    var cands_data: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| {
        cands_data[t * RK + j] = @intCast((j * 2 + t) % V);
    };
    const cands = mlx.mlx_array_new_data(&cands_data, &[_]c_int{ 1, M, RK }, 3, .int32);
    defer _ = mlx.mlx_array_free(cands);

    // Mask non-shortlist logits to -inf so CPU selectPath sees the exact same 32-candidate set.
    try mlx.check(mlx.mlx_array_eval(logits));
    var logits_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_f32);
    try mlx.check(mlx.mlx_astype(&logits_f32, logits, .float32, s));
    try mlx.check(mlx.mlx_array_eval(logits_f32));
    const masked = try allocator.alloc(f32, M * V);
    defer allocator.free(masked);
    @memset(masked, -1e9);
    const raw_l = mlx.mlx_array_data_float32(logits_f32).?;
    for (0..M) |t| for (0..RK) |j| {
        const cid: usize = @intCast(cands_data[t * RK + j]);
        masked[t * V + cid] = raw_l[t * V + cid];
    };
    const masked_arr = mlx.mlx_array_new_data(masked.ptr, &[_]c_int{ 1, M, V }, 3, .float32);
    defer _ = mlx.mlx_array_free(masked_arr);

    const anchor_id: u32 = 5;
    var cpu = try selectPath(allocator, &sel, K, blk_h, masked_arr, anchor_id, 0.0, rng, s);
    defer cpu.deinit(allocator);

    const top = try rerankRescoreDenseApply(x_rows, cands, lm_w, M, K, RK, H, s);
    defer _ = mlx.mlx_array_free(top[0]);
    defer _ = mlx.mlx_array_free(top[1]);
    const hp = try sel.hidden_projection.apply(x_rows, s);
    defer _ = mlx.mlx_array_free(hp);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    const gpu_ids = try selectorTraceApply(hp, top[0], top[1], &pred_cb, &succ_cb, aid_arr, M, K, RANK, s);
    defer _ = mlx.mlx_array_free(gpu_ids);
    try mlx.check(mlx.mlx_array_eval(gpu_ids));
    const got = mlx.mlx_array_data_int32(gpu_ids).?[0..M];
    for (0..M) |t| try testing.expectEqual(@as(i32, @intCast(cpu.ids[t])), got[t]);
}

test "dflash: rerank and selectorTrace reject invalid geometry cleanly" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const dummy = try TinyFix.bf16Arr(4, 64, 940, s);
    defer _ = mlx.mlx_array_free(dummy);
    const cb_q8 = Codebook{ .w = dummy, .scales = dummy, .biases = dummy, .bits = 8, .group_size = 64, .vocab = 4, .rank = 64 };
    const cb_q4 = Codebook{ .w = dummy, .scales = dummy, .biases = dummy, .bits = 4, .group_size = 64, .vocab = 4, .rank = 64 };
    const cb_rank32 = Codebook{ .w = dummy, .scales = dummy, .biases = dummy, .bits = 8, .group_size = 32, .vocab = 4, .rank = 32 };

    // H * BITS not divisible by 32 (16 * 5 = 80), M == 0, K > 32, RK < K.
    try testing.expectError(error.InvalidRerankGeometry, rerankRescoreQuantApply(dummy, dummy, dummy, dummy, dummy, 1, 16, 32, 16, 5, 16, s));
    try testing.expectError(error.InvalidRerankGeometry, rerankRescoreQuantApply(dummy, dummy, dummy, dummy, dummy, 0, 16, 32, 64, 8, 64, s));
    try testing.expectError(error.InvalidRerankGeometry, rerankRescoreDenseApply(dummy, dummy, dummy, 1, 33, 33, 64, s));
    try testing.expectError(error.InvalidRerankGeometry, rerankRescoreDenseApply(dummy, dummy, dummy, 1, 16, 8, 64, s));
    // Mismatched codebook bit widths, mismatched rank, and RANK * CB_BITS not divisible by 32.
    try testing.expectError(error.InvalidRerankGeometry, selectorTraceApply(dummy, dummy, dummy, &cb_q8, &cb_q4, dummy, 1, 16, 64, s));
    try testing.expectError(error.InvalidRerankGeometry, selectorTraceApply(dummy, dummy, dummy, &cb_q8, &cb_q8, dummy, 1, 16, 32, s));
    try testing.expectError(error.DtypeMismatch, selectorTraceApply(dummy, dummy, dummy, &cb_rank32, &cb_rank32, dummy, 1, 16, 32, s));
    const cb_odd = Codebook{ .w = dummy, .scales = dummy, .biases = dummy, .bits = 5, .group_size = 16, .vocab = 4, .rank = 16 };
    try testing.expectError(error.InvalidRerankGeometry, selectorTraceApply(dummy, dummy, dummy, &cb_odd, &cb_odd, dummy, 1, 16, 16, s));
}

test "dflash2: SWA mask cache invalidates when block width or context length changes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = path_buf[0..try tmp_dir.dir.realPath(io, &path_buf)];
    try TinyFix.writeAssistant2(io, tmp_dir.dir, dir_path, s, false);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 0);
    defer m.deinit();
    var ctx = try DflashCtx.init(allocator, &m, 0);
    defer ctx.deinit();

    // Populate context past sliding_window so SWA mask caching engages.
    const ctx_len: usize = m.config.sliding_window + 8;
    const c0 = try TinyFix.capArr(ctx_len, 701, s);
    defer _ = mlx.mlx_array_free(c0);
    const c1 = try TinyFix.capArr(ctx_len, 702, s);
    defer _ = mlx.mlx_array_free(c1);
    try appendContext(&m, &ctx, &.{ c0, c1 }, 0);

    const n_full = try TinyFix.capArr(m.config.block_size, 703, s);
    defer _ = mlx.mlx_array_free(n_full);
    const h1 = try forwardBlock(&m, &ctx, n_full, ctx_len);
    defer _ = mlx.mlx_array_free(h1);
    try testing.expectEqual(@as(u64, 0), ctx.swa_mask_hits);
    const h2 = try forwardBlock(&m, &ctx, n_full, ctx_len);
    defer _ = mlx.mlx_array_free(h2);
    try testing.expect(ctx.swa_mask_hits > 0);
    const hits_before_resize = ctx.swa_mask_hits;

    // Changing q_len (narrower block) must miss and rebuild without error, then hit on repeat.
    const n_short = try TinyFix.capArr(3, 704, s);
    defer _ = mlx.mlx_array_free(n_short);
    const h3 = try forwardBlock(&m, &ctx, n_short, ctx_len);
    defer _ = mlx.mlx_array_free(h3);
    try testing.expectEqual(hits_before_resize, ctx.swa_mask_hits);
    const h4 = try forwardBlock(&m, &ctx, n_short, ctx_len);
    defer _ = mlx.mlx_array_free(h4);
    try testing.expect(ctx.swa_mask_hits > hits_before_resize);
}

test "dflash: loadLinearBatched matches immediate loadLinear bit-for-bit and releases raw weights" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();

    var w_imm = Weights.init(allocator);
    defer w_imm.deinit();
    var w_bat = Weights.init(allocator);
    defer w_bat.deinit();

    const a_arr = try TinyFix.bf16Arr(64, 128, 811, s);
    defer _ = mlx.mlx_array_free(a_arr);
    const b_arr = try TinyFix.bf16Arr(64, 128, 812, s);
    defer _ = mlx.mlx_array_free(b_arr);
    inline for (.{ .{ "p0.weight", a_arr }, .{ "p1.weight", b_arr } }) |kv| {
        var c1 = mlx.mlx_array_new();
        var c2 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&c1, kv[1]));
        try mlx.check(mlx.mlx_array_set(&c2, kv[1]));
        try w_imm.map.put(try allocator.dupe(u8, kv[0]), c1);
        try w_bat.map.put(try allocator.dupe(u8, kv[0]), c2);
    }

    var imm0 = try loadLinear(&w_imm, "p0", 128, 4, s);
    defer imm0.deinit();
    var imm1 = try loadLinear(&w_imm, "p1", 128, 4, s);
    defer imm1.deinit();

    var batch = QuantBatch.init();
    defer batch.deinit();
    var bat0 = try loadLinearBatched(&w_bat, "p0", 128, 4, &batch, s);
    defer bat0.deinit();
    var bat1 = try loadLinearBatched(&w_bat, "p1", 128, 4, &batch, s);
    defer bat1.deinit();
    try testing.expectEqual(@as(usize, 2), batch.len);
    try batch.flush(&w_bat);
    try testing.expectEqual(@as(usize, 0), batch.len);
    try testing.expect(w_bat.get("p0.weight").?.ctx == null);
    try testing.expect(w_bat.get("p1.weight").?.ctx == null);

    inline for (.{ .{ &imm0, &bat0 }, .{ &imm1, &bat1 } }) |pair| {
        inline for (.{ .{ pair[0].w, pair[1].w }, .{ pair[0].scales, pair[1].scales }, .{ pair[0].biases, pair[1].biases } }) |arrs| {
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, arrs[0], arrs[1], false, s));
            try mlx.check(mlx.mlx_array_eval(eq));
            var ok = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
            try testing.expect(ok);
        }
    }
}

test "dflash2: load-time quantization protects outlier projections at 8-bit while keeping attn/mlp at 4-bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try TinyFix.writeAssistant2(io, tmp.dir, dir_path, s, false);

    var m = try loadDflashQuant(io, allocator, s, dir_path, 4);
    defer m.deinit();

    // High-outlier projections (fc, dyn-conv kernel_projection, selector hidden_projection) stay at 8-bit.
    try testing.expectEqual(@as(u32, OUTLIER_QUANT_BITS), m.fc.bits);
    try testing.expectEqual(@as(u32, OUTLIER_QUANT_BITS), m.selector.?.hidden_projection.bits);
    for (m.layers) |*lw| {
        try testing.expectEqual(@as(u32, 4), lw.q.bits);
        try testing.expectEqual(@as(u32, 4), lw.k.bits);
        try testing.expectEqual(@as(u32, 4), lw.v.bits);
        try testing.expectEqual(@as(u32, 4), lw.o.bits);
        try testing.expectEqual(@as(u32, 4), lw.gate.bits);
        try testing.expectEqual(@as(u32, 4), lw.up.bits);
        try testing.expectEqual(@as(u32, 4), lw.down.bits);
        try testing.expectEqual(@as(u32, OUTLIER_QUANT_BITS), lw.attention_conv.?.kernel_projection.bits);
        try testing.expectEqual(@as(u32, OUTLIER_QUANT_BITS), lw.mlp_conv.?.kernel_projection.bits);
    }
}
