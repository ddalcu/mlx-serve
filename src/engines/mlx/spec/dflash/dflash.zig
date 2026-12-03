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
const simd_qmm = @import("../../../../sdk/blocks/qmm/simd_qmm.zig");
const lane_qmm = @import("../../../../sdk/blocks/qmm/lane_qmm.zig");
const ane_mod = @import("../../../../sdk/ane/offload.zig");
const lilicorr_mod = @import("lilicorr.zig");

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

/// UBTree parallel tree-drafting selector config (`ubtree_config` in `config.json`).
pub const UbtreeConfig = struct {
    rank: u32,
    candidate_k: u32,
    factorizer_hidden_width: u32,
    target_embedding_dim: u32,
    depth_condition_count: u32,
    adds_unary_logits: bool = true,
    tree_budget: u32 = 64,
    tree_supertree_width: u32 = 12,
    tree_depth_bonus: f32 = 0.0,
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
    /// UBTree deep-codebook bigram selector + pruned supertree config (null unless `ubtree_config` is present).
    ubtree: ?UbtreeConfig = null,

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

/// Extra resident bytes materialized at bind time that do not exist on disk
/// (UBTree's predecessor and successor bf16 codebooks: `2 * target_vocab * rank * 2`).
pub fn sidecarExtraResidentBytes(io: std.Io, allocator: std.mem.Allocator, dir: []const u8, target_vocab: u32) u64 {
    const content = readConfigFile(io, allocator, dir) catch return 0;
    defer allocator.free(content);
    var cfg = parseConfigFromJson(allocator, content) catch return 0;
    defer cfg.deinit(allocator);
    const ub = cfg.ubtree orelse return 0;
    return @as(u64, target_vocab) *| ub.rank *| 4;
}

/// Read `<dir>/config.json` and answer whether it declares DFlash. Any
/// read/parse failure is a quiet false — the caller falls through to the
/// gemma drafter loader, whose own errors are the user-facing ones.
pub fn probeIsDflash(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    const content = readConfigFile(io, allocator, model_dir) catch return false;
    defer allocator.free(content);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, content, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    return isDflashConfigJson(parsed.value.object);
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
/// holding a drafter we can serve (Sushi's GLM ships `GLM-5.3-Flash-DFlash2/`; MiMo's `dflash/`
/// is refused at parse and passed over); two candidates is a guess, so neither. Caller owns the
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

/// Standalone sushi writes a quantized copy of a pack's drafter beside it, marked by this manifest.
const SUSHI_RUNTIME_CACHE = "sushi-runtime-cache.json";

fn servesAsDrafter(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) bool {
    if (!probeIsDflash(io, allocator, dir)) return false;
    var sub = std.Io.Dir.openDirAbsolute(io, dir, .{}) catch return false;
    defer sub.close(io);
    if (sub.access(io, SUSHI_RUNTIME_CACHE, .{})) |_| return false else |_| {}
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

    // DSpark export markers. A positive `markov_rank` is the load-bearing one
    // (the head IS DSpark; a zero value is a disabled default, not DSpark); the
    // architecture string and `projector_type` cover exports without one.
    const markov_rank: u32 = if (root.get("markov_rank")) |v| try jsonU32(v) else 0;
    var anchor_row_drafts = markov_rank > 0;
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

    // Our block forward is bidirectional-only (v1 parity-pinned); the z-lab
    // reference defaults sliding layers CAUSAL inside the block. DFlash2
    // ships an explicit false — a true must refuse, not silently mis-attend.
    if (root.get("is_causal")) |ic| {
        if (ic == .bool and ic.bool) return error.DflashCausalBlockUnsupported;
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
    const ubtree = try parseUbtreeConfig(root, block_size, hidden_size);
    if (ubtree != null and (selector_rank > 0 or markov_rank > 0 or lilicorr)) return error.InvalidDflashConfigValue;
    const eff_selector_rank: u32 = if (ubtree) |u| u.rank else selector_rank;
    const eff_selector_top_k: u32 = if (ubtree) |u| u.candidate_k else selector_top_k;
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
    if (partial != 1.0 or swa_sinks or contract.get("attention_value_scale") != null) return error.UnsupportedDflashAttention;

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
        .selector_rank = eff_selector_rank,
        .selector_top_k = eff_selector_top_k,
        .conv_kernel_size = conv_kernel_size,
        .conv_group_size = conv_group_size,
        .logit_softcap = logit_softcap,
        .output_multiplier = output_multiplier,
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
        .ubtree = ubtree,
    };
}

fn jsonExpectStr(obj: std.json.ObjectMap, key: []const u8, want: []const u8) !void {
    const v = obj.get(key) orelse return error.UnsupportedUbtreeConfig;
    if (v != .string or !std.mem.eql(u8, v.string, want)) return error.UnsupportedUbtreeConfig;
}

fn parseUbtreeConfig(root: std.json.ObjectMap, block_size: u32, hidden_size: u32) !?UbtreeConfig {
    const val = root.get("ubtree_config") orelse return null;
    if (val == .null) return null;
    if (val != .object) return error.UnsupportedUbtreeConfig;
    const obj = val.object;
    if (obj.get("trained")) |tr| {
        if (tr != .bool or !tr.bool) return error.UnsupportedUbtreeConfig;
    }
    try jsonExpectStr(obj, "type", "residual_bigram");
    try jsonExpectStr(obj, "architecture", "cp");
    try jsonExpectStr(obj, "token_factorizer", "target_embedding_mlp");
    try jsonExpectStr(obj, "hidden_projection_type", "shared");
    try jsonExpectStr(obj, "depth_conditioning", "unary_correction_two_scale");
    try jsonExpectStr(obj, "depth_scale_parameterization", "exp_log_scale");
    if (obj.get("tree_builder")) |tb| {
        if (tb != .string or !std.mem.eql(u8, tb.string, "pruned")) return error.UnsupportedUbtreeConfig;
    }
    const rank = try jsonU32(obj.get("rank") orelse return error.IncompleteDflashConfig);
    const candidate_k = try jsonU32(obj.get("candidate_k") orelse return error.IncompleteDflashConfig);
    const factorizer_hidden_width = try jsonU32(obj.get("factorizer_hidden_width") orelse return error.IncompleteDflashConfig);
    const target_embedding_dim = try jsonU32(obj.get("target_embedding_dim") orelse return error.IncompleteDflashConfig);
    const depth_condition_count = try jsonU32(obj.get("depth_condition_count") orelse return error.IncompleteDflashConfig);
    if (rank == 0 or candidate_k < 2 or candidate_k > 64 or factorizer_hidden_width == 0) return error.InvalidDflashConfigValue;
    if (target_embedding_dim != hidden_size) return error.InvalidDflashConfigValue;
    if (depth_condition_count == 0 or depth_condition_count > MAX_UBTREE_DEPTHS or depth_condition_count != block_size - 1) return error.InvalidDflashConfigValue;
    const adds_unary = if (obj.get("adds_unary_logits")) |v| switch (v) {
        .bool => v.bool,
        else => return error.InvalidDflashConfigValue,
    } else true;
    const tree_budget = if (obj.get("tree_budget")) |v| try jsonU32(v) else 64;
    const tree_supertree_width = if (obj.get("tree_supertree_width")) |v| try jsonU32(v) else 12;
    const tree_depth_bonus: f32 = if (obj.get("tree_depth_bonus")) |v| switch (v) {
        .float, .integer => jsonFloat(v),
        else => return error.InvalidDflashConfigValue,
    } else 0.0;
    if (tree_budget == 0 or tree_supertree_width == 0 or !std.math.isFinite(tree_depth_bonus)) return error.InvalidDflashConfigValue;
    return .{
        .rank = rank,
        .candidate_k = candidate_k,
        .factorizer_hidden_width = factorizer_hidden_width,
        .target_embedding_dim = target_embedding_dim,
        .depth_condition_count = depth_condition_count,
        .adds_unary_logits = adds_unary,
        .tree_budget = tree_budget,
        .tree_supertree_width = tree_supertree_width,
        .tree_depth_bonus = tree_depth_bonus,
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
/// T=0.7 on the same Qwen3.8-27B + incoai drafter pairing there. New
/// silicon rows are one-liners (an M1 row lands when the user measures it).
/// `chip` is sysctl machdep.cpu.brand_string ("Apple M3 Ultra"); the GPU
/// arch string cannot tell Ultra from Max, hence the CPU brand.
/// `tree`: a DFlash2 draft-tree round (selector + `specTreeSupported`), whose
/// wins on the 27B were all measured at block 8.
pub fn blockCapForMachine(chip: []const u8, tree: bool) BlockCap {
    if (tree) return .{ .cap = TREE_BLOCK_CAP, .label = "draft tree", .measured = true };
    if (std.mem.indexOf(u8, chip, "M3 Ultra") != null) return .{ .cap = 8, .label = "m3-ultra", .measured = true };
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
    kernel_projection: DflashLinear, // [2*ksize*groups ← hidden]

    fn deinit(self: *DynConv) void {
        _ = mlx.mlx_array_free(self.base_kernel);
        self.kernel_projection.deinit();
    }

    fn appendEval(self: *const DynConv, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.base_kernel);
        self.kernel_projection.appendEval(vec);
    }
};

/// DFlash2 path selector: per-position top-k candidates scored pairwise
/// through two per-token codebooks + a hidden→rank projection. Codebooks are
/// GATHER-read tables — bf16, never quantized (the NEVER_QUANTIZE class).
pub const MAX_UBTREE_DEPTHS = 64;

/// UBTree deep codebook MLPs (`phi(v) = W_2 SiLU(W_1 e_v)`), held between `load` and `bind`,
/// then materialized once over the target's embedding table into `Selector.{pred,succ}_codebook`.
pub const UbtreeMlp = struct {
    pred_in_t: mlx.mlx_array, // [emb_dim, factorizer_width] bf16
    pred_out_t: mlx.mlx_array, // [factorizer_width, rank] bf16
    succ_in_t: mlx.mlx_array, // [emb_dim, factorizer_width] bf16
    succ_out_t: mlx.mlx_array, // [factorizer_width, rank] bf16

    fn deinit(self: *UbtreeMlp) void {
        _ = mlx.mlx_array_free(self.pred_in_t);
        _ = mlx.mlx_array_free(self.pred_out_t);
        _ = mlx.mlx_array_free(self.succ_in_t);
        _ = mlx.mlx_array_free(self.succ_out_t);
    }

    fn appendEval(self: *const UbtreeMlp, vec: mlx.mlx_vector_array) void {
        _ = mlx.mlx_vector_array_append_value(vec, self.pred_in_t);
        _ = mlx.mlx_vector_array_append_value(vec, self.pred_out_t);
        _ = mlx.mlx_vector_array_append_value(vec, self.succ_in_t);
        _ = mlx.mlx_vector_array_append_value(vec, self.succ_out_t);
    }
};

pub const Selector = struct {
    pred_codebook: mlx.mlx_array, // [vocab, rank] bf16 (empty until `bind()` for UBTree)
    succ_codebook: mlx.mlx_array, // [vocab, rank] bf16
    hidden_projection: DflashLinear, // [rank ← hidden]
    /// UBTree deep-codebook MLPs; freed once materialized in `bind()`.
    ubtree_mlp: ?UbtreeMlp = null,
    /// UBTree learned depth scales `exp(unary_log_scale)` and `exp(correction_log_scale)`.
    unary_scale: [MAX_UBTREE_DEPTHS]f32 = @splat(1.0),
    correction_scale: [MAX_UBTREE_DEPTHS]f32 = @splat(1.0),
    depth_count: u32 = 0,
    adds_unary: bool = true,

    pub fn isUbtree(self: *const Selector) bool {
        return self.depth_count > 0;
    }

    fn deinit(self: *Selector) void {
        if (self.pred_codebook.ctx != null) _ = mlx.mlx_array_free(self.pred_codebook);
        if (self.succ_codebook.ctx != null) _ = mlx.mlx_array_free(self.succ_codebook);
        self.hidden_projection.deinit();
        if (self.ubtree_mlp) |*mlp| mlp.deinit();
    }

    fn appendEval(self: *const Selector, vec: mlx.mlx_vector_array) void {
        if (self.pred_codebook.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.pred_codebook);
        if (self.succ_codebook.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, self.succ_codebook);
        self.hidden_projection.appendEval(vec);
        if (self.ubtree_mlp) |*mlp| mlp.appendEval(vec);
    }

    /// Materialize `[vocab, rank]` predecessor and successor codebooks from the target's frozen
    /// embedding table via the two bias-free SiLU MLPs, then drop the MLP weights.
    pub fn materializeCodebooks(self: *Selector, allocator: std.mem.Allocator, target: *const Transformer, s: mlx.mlx_stream) !void {
        const mlp = self.ubtree_mlp orelse return;
        const vocab: usize = target.config.vocab_size;
        const hidden: c_int = @intCast(target.config.hidden_size);
        const chunk_max: usize = 16384;
        const n_chunks = (vocab + chunk_max - 1) / chunk_max;
        const pred_parts = try allocator.alloc(mlx.mlx_array, n_chunks);
        defer {
            for (pred_parts) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            allocator.free(pred_parts);
        }
        const succ_parts = try allocator.alloc(mlx.mlx_array, n_chunks);
        defer {
            for (succ_parts) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            allocator.free(succ_parts);
        }
        @memset(pred_parts, mlx.mlx_array_new());
        @memset(succ_parts, mlx.mlx_array_new());

        const ids_buf = try allocator.alloc(i32, chunk_max);
        defer allocator.free(ids_buf);

        var ci: usize = 0;
        var lo: usize = 0;
        while (lo < vocab) : ({
            lo += chunk_max;
            ci += 1;
        }) {
            const n = @min(chunk_max, vocab - lo);
            for (0..n) |i| ids_buf[i] = @intCast(lo + i);
            const id_shape = [_]c_int{ 1, @intCast(n) };
            const ids_arr = mlx.mlx_array_new_data(ids_buf.ptr, &id_shape, 2, .int32);
            defer _ = mlx.mlx_array_free(ids_arr);

            const emb3 = try target.rawEmbedding(ids_arr);
            defer _ = mlx.mlx_array_free(emb3);
            var emb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb);
            const e2_shape = [_]c_int{ @intCast(n), hidden };
            try mlx.check(mlx.mlx_reshape(&emb, emb3, &e2_shape, 2, s));
            const emb_bf = try toDrafterDtype(emb, mlp.pred_in_t, s);
            defer _ = mlx.mlx_array_free(emb_bf);

            pred_parts[ci] = try runFactorizerMlp(emb_bf, mlp.pred_in_t, mlp.pred_out_t, s);
            succ_parts[ci] = try runFactorizerMlp(emb_bf, mlp.succ_in_t, mlp.succ_out_t, s);

            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            _ = mlx.mlx_vector_array_append_value(ev, pred_parts[ci]);
            _ = mlx.mlx_vector_array_append_value(ev, succ_parts[ci]);
            try mlx.check(mlx.mlx_eval(ev));
        }

        const pred_vec = mlx.mlx_vector_array_new_data(pred_parts.ptr, pred_parts.len);
        defer _ = mlx.mlx_vector_array_free(pred_vec);
        const succ_vec = mlx.mlx_vector_array_new_data(succ_parts.ptr, succ_parts.len);
        defer _ = mlx.mlx_vector_array_free(succ_vec);

        var pred_full = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pred_full);
        var succ_full = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(succ_full);
        try mlx.check(mlx.mlx_concatenate_axis(&pred_full, pred_vec, 0, s));
        try mlx.check(mlx.mlx_concatenate_axis(&succ_full, succ_vec, 0, s));
        const ev_full = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev_full);
        _ = mlx.mlx_vector_array_append_value(ev_full, pred_full);
        _ = mlx.mlx_vector_array_append_value(ev_full, succ_full);
        try mlx.check(mlx.mlx_eval(ev_full));

        if (self.pred_codebook.ctx != null) _ = mlx.mlx_array_free(self.pred_codebook);
        if (self.succ_codebook.ctx != null) _ = mlx.mlx_array_free(self.succ_codebook);
        self.pred_codebook = pred_full;
        self.succ_codebook = succ_full;
        self.ubtree_mlp.?.deinit();
        self.ubtree_mlp = null;
        _ = mlx.mlx_clear_cache();
    }
};

fn runFactorizerMlp(emb: mlx.mlx_array, in_t: mlx.mlx_array, out_t: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_matmul(&h, emb, in_t, s));
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, h, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, h, sig, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, act, out_t, s));
    return out;
}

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
            for ([_]*const DflashLinear{ &lw.q, &lw.k, &lw.v, &lw.o, &lw.gate, &lw.up, &lw.down }) |lin| bytes += try Tile.one(owner, lin, s);
            inline for (.{ lw.attention_conv, lw.mlp_conv }) |conv| if (conv) |c| {
                bytes += try Tile.one(owner, &c.kernel_projection, s);
            };
        }
        if (self.selector) |*sel| bytes += try Tile.one(owner, &sel.hidden_projection, s);
        if (self.markov) |*mh| bytes += try Tile.one(owner, &mh.w2, s);
        if (self.own_lm_head) |*head| bytes += try Tile.one(owner, head, s);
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
        if (!target.supportsLayerCapture()) {
            log.err("[dflash] target arch '{s}' does not run a capture-capable forward path\n", .{
                target.config.model_type,
            });
            return error.DflashTargetMismatch;
        }
        if (self.selector) |*sel| {
            if (sel.ubtree_mlp != null) {
                try sel.materializeCodebooks(self.allocator, target, self.s);
                const sh = mlx.getShape(sel.pred_codebook);
                log.info("[dflash] ubtree: materialized deep codebooks [{d} x {d}] (depths={d}, top_k={d}, supertree_width={d})\n", .{
                    sh[0], sh[1], sel.depth_count, self.config.selector_top_k, self.config.ubtree.?.tree_supertree_width,
                });
            }
            // Candidate ids come from the TRUNK head's logits and gather
            // codebook rows — a trunk vocab wider than the tables reads OOB.
            const rows: u32 = @intCast(mlx.getShape(sel.pred_codebook)[0]);
            if (target.config.vocab_size > rows) {
                log.err("[dflash] selector codebook rows {d} < target vocab {d}\n", .{
                    rows, target.config.vocab_size,
                });
                return error.DflashTargetMismatch;
            }
        }
        target.config.dflash_bound = true;
        self.buildDraftHead(target, DEFAULT_DRAFT_HEAD_BITS) catch |err| {
            log.warn("[dflash] draft lm_head build failed ({s}) — drafts use the trunk head\n", .{@errorName(err)});
        };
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
            out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_quantized_matmul(
                &out,
                x,
                dh.w,
                dh.s,
                dh.b,
                true,
                mlx.mlx_optional_int.some(@intCast(self.draft_head_group)),
                mlx.mlx_optional_int.some(@intCast(self.draft_head_bits)),
                "affine",
                self.s,
            ));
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

/// The selector gathers codebook rows with a dense take, so a table shipped
/// quantized (packed uint32 rows) is refused here instead of failing every draft.
fn checkCodebook(arr: mlx.mlx_array, which: []const u8, rank: u32) !void {
    const sh = mlx.getShape(arr);
    if (sh.len == 2 and sh[1] == @as(c_int, @intCast(rank))) return;
    log.err("[dflash] candidate_selector.{s}_codebook is {any} {s}, expected [vocab, {d}]: " ++
        "re-export the drafter with its codebooks left unquantized (bf16)\n", .{ which, sh, @tagName(mlx.mlx_array_dtype(arr)), rank });
    return error.InvalidDflashCodebook;
}

fn loadTransposed2d(w: *Weights, key: []const u8, rows: u32, cols: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const sh = mlx.getShape(raw);
    if (sh.len != 2 or sh[0] != @as(c_int, @intCast(rows)) or sh[1] != @as(c_int, @intCast(cols))) {
        log.err("[dflash] ubtree {s} is {any}, expected [{d}, {d}]\n", .{ key, sh, rows, cols });
        return error.InvalidDflashCodebook;
    }
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, raw, .bfloat16, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const perm = [_]c_int{ 1, 0 };
    try mlx.check(mlx.mlx_transpose_axes(&out, bf, &perm, 2, s));
    return out;
}

fn loadExpScales(w: *Weights, key: []const u8, count: u32, dst: *[MAX_UBTREE_DEPTHS]f32, s: mlx.mlx_stream) !void {
    const raw = try ownWeight(w, key);
    defer _ = mlx.mlx_array_free(raw);
    const sh = mlx.getShape(raw);
    if (sh.len != 1 or sh[0] != @as(c_int, @intCast(count))) {
        log.err("[dflash] ubtree {s} is {any}, expected [{d}]\n", .{ key, sh, count });
        return error.InvalidDflashConfigValue;
    }
    var f32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_arr);
    try mlx.check(mlx.mlx_astype(&f32_arr, raw, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32_arr));
    const ptr = mlx.mlx_array_data_float32(f32_arr) orelse return error.MlxArrayDataNull;
    for (0..count) |i| {
        const v = @exp(ptr[i]);
        if (!std.math.isFinite(v)) return error.InvalidDflashConfigValue;
        dst[i] = v;
    }
}

fn loadUbtreeSelector(w: *Weights, ub: UbtreeConfig, hidden: u32, bits: u32, s: mlx.mlx_stream) !Selector {
    var mlp = UbtreeMlp{
        .pred_in_t = try loadTransposed2d(w, "ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight", ub.factorizer_hidden_width, ub.target_embedding_dim, s),
        .pred_out_t = mlx.mlx_array_new(),
        .succ_in_t = mlx.mlx_array_new(),
        .succ_out_t = mlx.mlx_array_new(),
    };
    errdefer mlp.deinit();
    mlp.pred_out_t = try loadTransposed2d(w, "ubtree_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight", ub.rank, ub.factorizer_hidden_width, s);
    mlp.succ_in_t = try loadTransposed2d(w, "ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight", ub.factorizer_hidden_width, ub.target_embedding_dim, s);
    mlp.succ_out_t = try loadTransposed2d(w, "ubtree_selector.tied_token_factorizer.successor_mlp.output_projection.weight", ub.rank, ub.factorizer_hidden_width, s);
    var hp = try loadLinear(w, "ubtree_selector.hidden_projection", hidden, bits, s);
    errdefer hp.deinit();
    const hp_sh = mlx.getShape(hp.w);
    const hp_out = if (hp.isQuantized()) hp_sh[0] else hp_sh[1];
    if (hp_sh.len != 2 or hp_out != @as(c_int, @intCast(ub.rank))) {
        log.err("[dflash] ubtree hidden_projection out={d}, expected rank {d}\n", .{ hp_out, ub.rank });
        return error.InvalidDflashCodebook;
    }
    var sel = Selector{
        .pred_codebook = mlx.mlx_array_new(),
        .succ_codebook = mlx.mlx_array_new(),
        .hidden_projection = hp,
        .ubtree_mlp = mlp,
        .depth_count = ub.depth_condition_count,
        .adds_unary = ub.adds_unary_logits,
    };
    try loadExpScales(w, "ubtree_selector.depth_conditioner.unary_log_scale", ub.depth_condition_count, &sel.unary_scale, s);
    try loadExpScales(w, "ubtree_selector.depth_conditioner.correction_log_scale", ub.depth_condition_count, &sel.correction_scale, s);
    return sel;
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
            // Materialize now and drop the map's handle, so the load peaks at
            // one bf16 tensor, not the whole checkpoint.
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            q.appendEval(vec);
            try mlx.check(mlx.mlx_eval(vec));
            w.replace(wkey, mlx.mlx_array_new());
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
    const zlab_names = weights.get("fc.weight") != null;
    var fc = try loadLinear(&weights, if (zlab_names) "fc" else "encoder.fc", fc_in, bits, s);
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
    var li: u32 = 0;
    while (li < cfg.num_hidden_layers) : (li += 1) {
        layers[li] = .{
            .layer_type = cfg.layer_types[li],
            .input_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.input_layernorm.weight", .{li})),
            .post_attn_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.post_attention_layernorm.weight", .{li})),
            .q = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_proj", .{li}), hidden, bits, s),
            .q_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_norm.weight", .{li})),
            .k = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_proj", .{li}), hidden, bits, s),
            .k_norm = try ownWeight(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_norm.weight", .{li})),
            .v = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.v_proj", .{li}), hidden, bits, s),
            .o = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.o_proj", .{li}), q_out, bits, s),
            .gate = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.gate_proj", .{li}), hidden, bits, s),
            .up = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.up_proj", .{li}), hidden, bits, s),
            .down = try loadLinear(&weights, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.down_proj", .{li}), cfg.intermediate_size, bits, s),
        };
        layers_inited += 1;
        if (cfg.conv_kernel_size > 0) {
            layers[li].attention_conv = try loadDynConv(&weights, li, "attention_conv", hidden, bits, s);
            layers[li].mlp_conv = try loadDynConv(&weights, li, "mlp_conv", hidden, bits, s);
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
    if (cfg.ubtree) |ub| {
        selector = try loadUbtreeSelector(&weights, ub, hidden, bits, s);
    } else if (cfg.selector_rank > 0) {
        const pred = try ownWeightEither(&weights, "candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook.weight");
        errdefer _ = mlx.mlx_array_free(pred);
        const succ = try ownWeightEither(&weights, "candidate_selector.successor_codebook", "candidate_selector.successor_codebook.weight");
        errdefer _ = mlx.mlx_array_free(succ);
        try checkCodebook(pred, "predecessor", cfg.selector_rank);
        try checkCodebook(succ, "successor", cfg.selector_rank);
        const hp = try loadLinear(&weights, "candidate_selector.hidden_projection", hidden, bits, s);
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

    if (fc.isQuantized()) {
        log.info("[dflash] loaded {d} layers, hidden={d}, block_size={d}, targets={any}, weights={d}-bit/gs{d}\n", .{
            cfg.num_hidden_layers, cfg.hidden_size, cfg.block_size, cfg.target_layer_ids, fc.bits, fc.group_size,
        });
    } else {
        log.info("[dflash] loaded {d} layers, hidden={d}, block_size={d}, targets={any}, weights=dense bf16\n", .{
            cfg.num_hidden_layers, cfg.hidden_size, cfg.block_size, cfg.target_layer_ids,
        });
    }

    if (own_lm_head != null) log.info("[dflash] trained own lm_head loaded: vocab={d}\n", .{cfg.draft_vocab_size});

    if (cfg.ubtree) |ub| {
        log.info("[dflash] ubtree: rank={d} top_k={d} factorizer={d} depths={d} budget={d} supertree_width={d}\n", .{
            ub.rank, ub.candidate_k, ub.factorizer_hidden_width, ub.depth_condition_count, ub.tree_budget, ub.tree_supertree_width,
        });
    } else if (cfg.isDflash2()) {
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
    s: mlx.mlx_stream,
) !DynConv {
    var key_buf: [256]u8 = undefined;
    const base = try ownWeight(w, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}));
    errdefer _ = mlx.mlx_array_free(base);
    const proj = try loadLinear(w, try std.fmt.bufPrint(&key_buf, "layers.{d}." ++ which ++ ".kernel_projection", .{li}), hidden, bits, s);
    return .{ .base_kernel = base, .kernel_projection = proj };
}

// ── Per-request context cache ──

/// Bytes of `DflashCtx` K/V one trunk token costs (dense bf16, every assistant layer).
pub fn ctxBytesPerToken(cfg: *const DflashConfig) u64 {
    return @as(u64, cfg.num_hidden_layers) * 2 * cfg.num_key_value_heads * cfg.head_dim * 2;
}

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

    pub fn init(allocator: std.mem.Allocator, model: *const DflashModel, base_pos: usize) !DflashCtx {
        return .{
            .cache = try KVCache.init(allocator, model.config.num_hidden_layers),
            .base_pos = base_pos,
        };
    }

    pub fn deinit(self: *DflashCtx) void {
        self.cache.deinit();
        if (self.anchor.ctx != null) _ = mlx.mlx_array_free(self.anchor);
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

/// Project x through `w_t`, reshape to heads, apply optional per-head RMS
/// norm, transpose to `[B, heads, L, hd]`, RoPE at `offset`.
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
    const xsh = mlx.getShape(x);
    const hs = [_]c_int{ xsh[0], xsh[1], @intCast(n_heads), @intCast(head_dim) };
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
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (layer_type == .full_attention) return null;
    std.debug.assert(q_len <= window);
    // No context row falls outside the LAST query's back-window → nothing masked.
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

    // diff = q - k; allowed iff |diff| < window.
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, q_col, k_abs, s));
    var abs_diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_diff);
    try mlx.check(mlx.mlx_abs(&abs_diff, diff, s));
    const win_arr = mlx.mlx_array_new_float(@floatFromInt(window));
    defer _ = mlx.mlx_array_free(win_arr);
    var allowed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed);
    try mlx.check(mlx.mlx_less(&allowed, abs_diff, win_arr, s));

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
const DynConvKey = struct { l: c_int, h: c_int, ks: c_int, gs: c_int, dt: mlx.mlx_dtype };
var dyn_conv_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var dyn_conv_key: ?DynConvKey = null;

fn dynConvFused(hidden: mlx.mlx_array, dynamic: mlx.mlx_array, base: mlx.mlx_array, group_size: u32, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dynamic) != dt or mlx.mlx_array_dtype(base) != dt) return null;
    const hsh = mlx.getShape(hidden);
    const bsh = mlx.getShape(base);
    const dsh = mlx.getShape(dynamic);
    if (hsh.len != 3 or hsh[0] != 1 or bsh.len != 2 or dsh.len != 4) return null;
    const gs: c_int = @intCast(group_size);
    const key = DynConvKey{ .l = hsh[1], .h = hsh[2], .ks = bsh[0], .gs = gs, .dt = dt };
    if (@rem(key.h, gs) != 0 or bsh[1] != key.h or dsh[0] != 1 or dsh[1] != key.l or dsh[2] != key.ks or dsh[3] != @divExact(key.h, gs)) return null;
    if (dyn_conv_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "dyn", "base" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_dflash_dyn_conv", in_vec, out_vec, DYN_CONV_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        dyn_conv_kernel = k;
    }
    if (dyn_conv_key == null or !std.meta.eql(dyn_conv_key.?, key)) {
        if (dyn_conv_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        dyn_conv_cfg = null;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, key.l, key.h }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, key.l * key.h, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        inline for (.{ .{ "L", key.l }, .{ "H", key.h }, .{ "KS", key.ks }, .{ "GS", key.gs } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
        dyn_conv_cfg = cfg;
        dyn_conv_key = key;
    }
    const ins = [_]mlx.mlx_array{ hidden, dynamic, base };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, dyn_conv_kernel.?, vec, dyn_conv_cfg.?, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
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
    const nsh = mlx.getShape(normed);
    const len = nsh[1];
    const h = nsh[2];
    const groups = @divExact(h, @as(c_int, @intCast(group_size)));

    const dyn_flat = try conv.kernel_projection.apply(normed, s);
    defer _ = mlx.mlx_array_free(dyn_flat);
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

    const base0 = try baseKernelHalf(conv.base_kernel, 0, s);
    defer _ = mlx.mlx_array_free(base0);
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
    const base1 = try baseKernelHalf(conv.base_kernel, 1, s);
    defer _ = mlx.mlx_array_free(base1);
    return groupedDynConv(sub_out, finish_dyn, base1, group_size, s);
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

/// Each row's top `k` of `logits` [1, M, V]: ids [1, M, k] int32 and values
/// [1, M, k] f32, largest first. Null off the GPU or past 32 per row.
pub fn topKRows(logits: mlx.mlx_array, k: usize, s: mlx.mlx_stream) !?[2]mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or k == 0 or k > 32) return null;
    const sh = mlx.getShape(logits);
    const dt = mlx.mlx_array_dtype(logits);
    if (sh.len != 3 or sh[0] != 1 or sh[2] < 256 * @as(c_int, @intCast(k)) or (dt != .bfloat16 and dt != .float16 and dt != .float32)) return null;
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
    {
        var succ_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ_flat);
        try mlx.check(mlx.mlx_take_axis(&succ_flat, sel.succ_codebook, cands_flat, 0, s));
        var pred_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pred_flat);
        try mlx.check(mlx.mlx_take_axis(&pred_flat, sel.pred_codebook, cands_flat, 0, s));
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
        var anchor_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(anchor_row);
        try mlx.check(mlx.mlx_take_axis(&anchor_row, sel.pred_codebook, aid_arr, 0, s)); // [1, rank]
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
    if (sel.isUbtree()) {
        for (0..m) |d| {
            const di = @min(d, @as(usize, sel.depth_count - 1));
            const lambda = sel.correction_scale[di];
            if (sel.adds_unary) {
                const alpha = sel.unary_scale[di];
                for (0..k) |j| lat.unary[d * k + j] *= alpha;
            } else {
                // Zero explicitly instead of multiplying by 0.0 so -inf unary logits never turn into NaN.
                @memset(lat.unary[d * k .. (d + 1) * k], 0.0);
            }
            if (d == 0) {
                for (0..k) |j| lat.e0[j] *= lambda;
            } else {
                const base_e = (d - 1) * k * k;
                for (0..k * k) |idx| lat.e[base_e + idx] *= lambda;
            }
        }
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

/// Parameters for UBTree's pruned supertree builder (`tree_builder = "pruned"`).
pub const PrunedTreeParams = struct {
    max_nodes: usize,
    supertree_width: usize = 12,
    depth_bonus: f32 = 0.0,
    temperature: f32 = 1.0,
    noise: ?[]const f32 = null,
    noise_w: f32 = 0.7,
};

/// UBTree pruned supertree construction: expands a depth-wise beam of width `supertree_width`
/// using sibling log-softmax over the depth-calibrated `unary + edge` scores, then prunes to
/// the `max_nodes` highest-scoring prefix-closed nodes and preorders best-path first.
pub fn prunedTree(allocator: std.mem.Allocator, lat: *const Lattice, p: PrunedTreeParams) !DraftTree {
    const k = lat.k;
    if (lat.m == 0 or k == 0 or p.max_nodes == 0) {
        return .{ .tokens = &.{}, .parents = &.{}, .depth = &.{} };
    }
    const width = @max(@as(usize, 1), p.supertree_width);
    const t = @max(p.temperature, 1e-6);
    var scores: [64]f32 = undefined;
    std.debug.assert(k <= scores.len);

    const Node = struct { score: f32, parent: i32, depth: u32, cand: u32 };
    var super: std.ArrayList(Node) = .empty;
    defer super.deinit(allocator);
    try super.ensureTotalCapacity(allocator, lat.m * width);

    const logSoftmax = struct {
        fn run(l: *const Lattice, sc: []f32, pp: PrunedTreeParams, temp: f32, parent_cand: ?u32, depth: u32) void {
            const kk = l.k;
            var mx: f32 = -std.math.inf(f32);
            for (sc, 0..) |*v, j| {
                const edge = if (parent_cand) |a| l.e[(@as(usize, depth) - 1) * kk * kk + a * kk + j] else l.e0[j];
                var raw = (l.unary[@as(usize, depth) * kk + j] + edge) / temp;
                if (pp.noise) |nz| raw += pp.noise_w * nz[@as(usize, depth) * kk + j];
                v.* = raw;
                mx = @max(mx, raw);
            }
            if (!std.math.isFinite(mx)) {
                @memset(sc, -@log(@as(f32, @floatFromInt(kk))));
                return;
            }
            var total: f32 = 0;
            for (sc) |v| total += @exp(v - mx);
            const lse = mx + @log(total);
            for (sc) |*v| v.* -= lse;
        }
    }.run;

    // Depth 0 frontier under the anchor.
    logSoftmax(lat, scores[0..k], p, t, null, 0);
    const w0 = @min(width, k);
    var taken0: [64]bool = @splat(false);
    for (0..w0) |_| {
        var best: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        var found = false;
        for (scores[0..k], 0..) |v, j| if (!taken0[j] and (!found or v > best_v)) {
            best_v = v;
            best = j;
            found = true;
        };
        taken0[best] = true;
        try super.append(allocator, .{ .score = best_v + p.depth_bonus, .parent = -1, .depth = 0, .cand = @intCast(best) });
    }

    // Depths 1..m-1: expand previous frontier and keep top `width` nodes per depth.
    var cand_buf: std.ArrayList(Node) = .empty;
    defer cand_buf.deinit(allocator);
    var prev_start: usize = 0;
    var prev_end: usize = super.items.len;
    for (1..lat.m) |d| {
        cand_buf.clearRetainingCapacity();
        for (prev_start..prev_end) |pi| {
            const par = super.items[pi];
            logSoftmax(lat, scores[0..k], p, t, par.cand, @intCast(d));
            for (scores[0..k], 0..) |v, j| {
                try cand_buf.append(allocator, .{
                    .score = par.score + v + p.depth_bonus,
                    .parent = @intCast(pi),
                    .depth = @intCast(d),
                    .cand = @intCast(j),
                });
            }
        }
        const take_n = @min(width, cand_buf.items.len);
        for (0..take_n) |s_i| {
            var bi = s_i;
            for (s_i + 1..cand_buf.items.len) |j| {
                if (cand_buf.items[j].score > cand_buf.items[bi].score) bi = j;
            }
            std.mem.swap(Node, &cand_buf.items[s_i], &cand_buf.items[bi]);
            try super.append(allocator, cand_buf.items[s_i]);
        }
        prev_start = prev_end;
        prev_end = super.items.len;
    }

    // Prune to `max_nodes` highest-scoring prefix-closed nodes (identical to global top-B when
    // depth_bonus <= 0, and guaranteed parent-closed for any depth_bonus).
    const n_keep = @min(p.max_nodes, super.items.len);
    const out_tokens = try allocator.alloc(u32, n_keep);
    errdefer allocator.free(out_tokens);
    const out_parents = try allocator.alloc(i32, n_keep);
    errdefer allocator.free(out_parents);
    const out_depth = try allocator.alloc(u32, n_keep);
    errdefer allocator.free(out_depth);
    var tree = DraftTree{
        .tokens = out_tokens,
        .parents = out_parents,
        .depth = out_depth,
    };

    const remap = try allocator.alloc(i32, super.items.len);
    defer allocator.free(remap);
    @memset(remap, -1);

    for (0..n_keep) |out_i| {
        var best_i: usize = 0;
        var found = false;
        for (super.items, 0..) |nd, i| {
            if (remap[i] >= 0) continue;
            if (nd.parent >= 0 and remap[@intCast(nd.parent)] < 0) continue;
            if (!found or nd.score > super.items[best_i].score or (nd.score == super.items[best_i].score and nd.depth < super.items[best_i].depth)) {
                best_i = i;
                found = true;
            }
        }
        std.debug.assert(found);
        const nd = super.items[best_i];
        remap[best_i] = @intCast(out_i);
        tree.tokens[out_i] = @intCast(lat.cands[@as(usize, nd.depth) * k + nd.cand]);
        tree.parents[out_i] = if (nd.parent < 0) -1 else remap[@intCast(nd.parent)];
        tree.depth[out_i] = nd.depth;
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
        const k = try projectHeads(enc, &lw.k, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, first_pos, true, cfg.rope_traditional, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try projectHeadsNoNorm(enc, &lw.v, cfg.num_key_value_heads, cfg.head_dim, s);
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
    const xsh = mlx.getShape(x);
    const hs = [_]c_int{ xsh[0], xsh[1], @intCast(n_heads), @intCast(head_dim) };
    var reshaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, proj, &hs, 4, s));
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var transposed = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&transposed, reshaped, &perm, 4, s));
    return transposed;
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

        const q = try projectHeads(attn_in, &lw.q, lw.q_norm, cfg.num_attention_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
        defer _ = mlx.mlx_array_free(q);
        const bk = try projectHeads(attn_in, &lw.k, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos, true, cfg.rope_traditional, s);
        defer _ = mlx.mlx_array_free(bk);
        const bv = try projectHeadsNoNorm(attn_in, &lw.v, cfg.num_key_value_heads, cfg.head_dim, s);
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

        const mask = try buildBlockMask(lw.layer_type, ctx.base_pos + skip, ctx_len - skip, anchor_pos, q_len, cfg.sliding_window, s);
        defer if (mask) |m| {
            _ = mlx.mlx_array_free(m);
        };

        var attn_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_out);
        if (mask) |m| {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m, lw.attn_sink, false, s));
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
        var attn_fin: mlx.mlx_array = .{ .ctx = null };
        defer if (attn_fin.ctx != null) {
            _ = mlx.mlx_array_free(attn_fin);
        };
        var attn_add = o_out;
        if (lw.attention_conv) |*cv| {
            attn_fin = try convFinish(cv, o_out, attn_prep.?.finish_dyn, cfg.conv_group_size, s);
            attn_add = attn_fin;
        }

        var h_new = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&h_new, x, attn_add, s));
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
        const gate = try lw.gate.apply(mlp_in, s);
        defer _ = mlx.mlx_array_free(gate);
        const up = try lw.up.apply(mlp_in, s);
        defer _ = mlx.mlx_array_free(up);
        const act = try swiglu(gate, up, s);
        defer _ = mlx.mlx_array_free(act);
        const down = try lw.down.apply(act, s);
        defer _ = mlx.mlx_array_free(down);
        var mlp_fin: mlx.mlx_array = .{ .ctx = null };
        defer if (mlp_fin.ctx != null) {
            _ = mlx.mlx_array_free(mlp_fin);
        };
        var mlp_add = down;
        if (lw.mlp_conv) |*cv| {
            mlp_fin = try convFinish(cv, down, mlp_prep.?.finish_dyn, cfg.conv_group_size, s);
            mlp_add = mlp_fin;
        }

        var h_next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&h_next, x, mlp_add, s));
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

test "dflash: a config declaring is_causal true is refused by name" {
    // Our block forward is bidirectional-only (v1 parity-pinned); the z-lab
    // reference defaults sliding layers CAUSAL inside the block, so a future
    // checkpoint shipping is_causal:true must refuse rather than silently
    // draft against the wrong attention pattern. DFlash2 ships false.
    const allocator = testing.allocator;
    const causal_json =
        \\{"model_type":"qwen3","is_causal":true,
        \\ "dflash_config":{"block_size":4,"mask_token_id":7,"target_layer_ids":[1,3]},
        \\ "hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":16,
        \\ "intermediate_size":128,"rms_norm_eps":1e-5,
        \\ "layer_types":["full_attention"]}
    ;
    try testing.expectError(error.DflashCausalBlockUnsupported, parseConfigFromJson(allocator, causal_json));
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

    // Sushi's GLM ships its DFlash2 as `GLM-5.3-Flash-DFlash2/`.
    try writeConfig(tmp.dir, "GLM-5.3-Flash-DFlash2", DFLASH2_CONFIG_JSON);
    const found = resolveInDirDrafter(io, allocator, model_dir) orelse return error.TestExpectedInDirDrafter;
    defer allocator.free(found);
    try testing.expect(std.mem.endsWith(u8, found, "/GLM-5.3-Flash-DFlash2"));

    // Standalone sushi's derived 4-bit copy of that drafter is its own cache, not a second candidate.
    try writeConfig(tmp.dir, "dflash2", DFLASH2_CONFIG_JSON);
    try tmp.dir.writeFile(io, .{ .sub_path = "dflash2/" ++ SUSHI_RUNTIME_CACHE, .data = "{}" });
    const beside_cache = resolveInDirDrafter(io, allocator, model_dir) orelse return error.TestExpectedInDirDrafter;
    defer allocator.free(beside_cache);
    try testing.expect(std.mem.endsWith(u8, beside_cache, "/GLM-5.3-Flash-DFlash2"));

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

    // Full layer: never a mask.
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.full_attention, 0, 100, 100, 4, 8, s));
    // Sliding, everything inside the window: no mask needed.
    try testing.expectEqual(@as(?mlx.mlx_array, null), try buildBlockMask(.sliding_attention, 0, 4, 4, 4, 8, s));

    // Sliding, ctx_len 10, anchor 10, block 4, window 8: rows are queries at
    // abs 10..13, cols are ctx abs 0..9 then block abs 10..13.
    const mask = (try buildBlockMask(.sliding_attention, 0, 10, 10, 4, 8, s)).?;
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
    // Block ↔ block always visible (|q-k| ≤ 3 < 8).
    try testing.expectEqual(@as(f32, 0.0), at(vals, 0, 13));
    try testing.expectEqual(@as(f32, 0.0), at(vals, 3, 10));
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
    // Codebooks are gather tables: bf16, NEVER quantized, [vocab, rank].
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(sel.pred_codebook));
    try testing.expectEqualSlices(c_int, &[_]c_int{ TinyFix.VOCAB, TinyFix.SEL_RANK }, mlx.getShape(sel.succ_codebook));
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
        .pred_codebook = mlx.mlx_array_new_data(&pred_data, &cb_shape, 2, .float32),
        .succ_codebook = mlx.mlx_array_new_data(&succ_data, &cb_shape, 2, .float32),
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

test "ubtree: config parser accepts valid ubtree_config and refuses unsupported variants" {
    const valid =
        \\{
        \\  "architectures": ["Qwen3UBTreeModel"],
        \\  "model_type": "qwen3",
        \\  "markov_rank": 0,
        \\  "hidden_size": 5120,
        \\  "intermediate_size": 17408,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 24,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000000.0,
        \\  "vocab_size": 248320,
        \\  "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention"],
        \\  "dflash_config": {
        \\    "block_size": 16,
        \\    "mask_token_id": 248319,
        \\    "target_layer_ids": [5, 19, 33, 47, 61]
        \\  },
        \\  "ubtree_config": {
        \\    "version": 1,
        \\    "trained": true,
        \\    "type": "residual_bigram",
        \\    "architecture": "cp",
        \\    "rank": 256,
        \\    "candidate_k": 64,
        \\    "factorizer_hidden_width": 512,
        \\    "target_embedding_dim": 5120,
        \\    "depth_condition_count": 15,
        \\    "depth_conditioning": "unary_correction_two_scale",
        \\    "depth_scale_parameterization": "exp_log_scale",
        \\    "adds_unary_logits": true,
        \\    "hidden_projection_type": "shared",
        \\    "token_factorizer": "target_embedding_mlp",
        \\    "tree_budget": 64,
        \\    "tree_builder": "pruned",
        \\    "tree_supertree_width": 12,
        \\    "tree_depth_bonus": 0.0
        \\  }
        \\}
    ;
    var cfg = try parseConfigFromJson(testing.allocator, valid);
    defer cfg.deinit(testing.allocator);
    try testing.expect(cfg.ubtree != null);
    try testing.expect(!cfg.anchor_row_drafts);
    try testing.expect(!cfg.isDspark());
    try testing.expectEqual(@as(u32, 16), cfg.block_size);
    try testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try testing.expectEqual(@as(u32, 64), cfg.selector_top_k);
    const ub = cfg.ubtree.?;
    try testing.expectEqual(@as(u32, 512), ub.factorizer_hidden_width);
    try testing.expectEqual(@as(u32, 15), ub.depth_condition_count);
    try testing.expectEqual(@as(u32, 64), ub.tree_budget);
    try testing.expectEqual(@as(u32, 12), ub.tree_supertree_width);
    try testing.expect(ub.adds_unary_logits);

    // Preflight bills the two materialized bf16 codebooks (2 * vocab * rank * 2).
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const dir_path = buf[0..try tmp.dir.realPath(io, &buf)];
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = valid });
        try testing.expectEqual(@as(u64, 248320) * 256 * 4, sidecarExtraResidentBytes(io, testing.allocator, dir_path, 248320));
    }

    const unsupported_cases = [_][2][]const u8{
        .{ "\"trained\": true", "\"trained\": false" },
        .{ "\"type\": \"residual_bigram\"", "\"type\": \"trigram\"" },
        .{ "\"architecture\": \"cp\"", "\"architecture\": \"tucker\"" },
        .{ "\"token_factorizer\": \"target_embedding_mlp\"", "\"token_factorizer\": \"raw_table\"" },
        .{ "\"hidden_projection_type\": \"shared\"", "\"hidden_projection_type\": \"per_depth\"" },
        .{ "\"depth_conditioning\": \"unary_correction_two_scale\"", "\"depth_conditioning\": \"film\"" },
        .{ "\"depth_scale_parameterization\": \"exp_log_scale\"", "\"depth_scale_parameterization\": \"softplus\"" },
        .{ "\"tree_builder\": \"pruned\"", "\"tree_builder\": \"greedy\"" },
    };
    for (unsupported_cases) |bc| {
        const mutated = try std.mem.replaceOwned(u8, testing.allocator, valid, bc[0], bc[1]);
        defer testing.allocator.free(mutated);
        try testing.expectError(error.UnsupportedUbtreeConfig, parseConfigFromJson(testing.allocator, mutated));
    }

    const invalid_cases = [_][2][]const u8{
        .{ "\"target_embedding_dim\": 5120", "\"target_embedding_dim\": 4096" },
        .{ "\"depth_condition_count\": 15", "\"depth_condition_count\": 14" },
        .{ "\"candidate_k\": 64", "\"candidate_k\": 65" },
        .{ "\"candidate_k\": 64", "\"candidate_k\": 1" },
        .{ "\"tree_depth_bonus\": 0.0", "\"tree_depth_bonus\": \"bad\"" },
        .{ "\"markov_rank\": 0", "\"markov_rank\": 32" },
        .{ "\"markov_rank\": 0", "\"selector_rank\": 64, \"selector_top_k\": 16" },
    };
    for (invalid_cases) |bc| {
        const mutated = try std.mem.replaceOwned(u8, testing.allocator, valid, bc[0], bc[1]);
        defer testing.allocator.free(mutated);
        try testing.expectError(error.InvalidDflashConfigValue, parseConfigFromJson(testing.allocator, mutated));
    }
}

test "ubtree: prunedTree respects supertree width, prefix-closure, depth bonus, noise, and degenerate inputs" {
    const allocator = testing.allocator;
    // m = 3, k = 3: at depth 0, tokens 10 and 11 are close; edge from 11 -> 22 is huge.
    var cands = [_]i32{ 10, 11, 12, 20, 21, 22, 30, 31, 32 };
    var unary = [_]f32{ 5.0, 4.5, -5.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0 };
    var e0 = [_]f32{ 0, 0, 0 };
    var e = [_]f32{
        // depth 0 -> 1: pred 0 favors 20; pred 1 strongly favors 22
        2.0, 0.0, 0.0,
        0.0, 0.0, 8.0,
        0.0, 0.0, 0.0,
        // depth 1 -> 2: pred 0 (20) favors 30; pred 2 (22) favors 31
        3.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 9.0, 0.0,
    };
    const lat = Lattice{ .m = 3, .k = 3, .cands = &cands, .unary = &unary, .e0 = &e0, .e = &e };

    // Width 2 supertree, budget 5: both roots 10 and 11 survive and expand into their best chains.
    var t = try prunedTree(allocator, &lat, .{ .max_nodes = 5, .supertree_width = 2, .depth_bonus = 0.0 });
    defer t.deinit(allocator);
    try testing.expectEqual(@as(usize, 5), t.tokens.len);
    for (0..t.tokens.len) |i| {
        if (t.parents[i] < 0) {
            try testing.expectEqual(@as(u32, 0), t.depth[i]);
        } else {
            const p: usize = @intCast(t.parents[i]);
            try testing.expect(p < i);
            try testing.expectEqual(t.depth[p] + 1, t.depth[i]);
        }
    }
    try testing.expectEqualSlices(u32, &.{ 10, 20, 30, 11, 22 }, t.tokens);
    try testing.expectEqualSlices(i32, &.{ -1, 0, 1, -1, 3 }, t.parents);

    // Positive depth bonus shifts a 3-node budget from taking both roots to a deeper single chain.
    var t_flat = try prunedTree(allocator, &lat, .{ .max_nodes = 3, .supertree_width = 2, .depth_bonus = -5.0 });
    defer t_flat.deinit(allocator);
    var t_deep = try prunedTree(allocator, &lat, .{ .max_nodes = 3, .supertree_width = 2, .depth_bonus = 5.0 });
    defer t_deep.deinit(allocator);
    var max_d_flat: u32 = 0;
    var max_d_deep: u32 = 0;
    for (t_flat.depth) |d| max_d_flat = @max(max_d_flat, d);
    for (t_deep.depth) |d| max_d_deep = @max(max_d_deep, d);
    try testing.expect(max_d_deep > max_d_flat);
    try testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, t_deep.tokens);

    // Noise tilts root preference from 10 to 11; temperature 0 clamps safely without NaN.
    const noise = [_]f32{ -10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var t_noisy = try prunedTree(allocator, &lat, .{ .max_nodes = 3, .supertree_width = 2, .temperature = 1.0, .noise = &noise });
    defer t_noisy.deinit(allocator);
    try testing.expectEqual(@as(u32, 11), t_noisy.tokens[0]);

    var t_cold = try prunedTree(allocator, &lat, .{ .max_nodes = 3, .supertree_width = 2, .temperature = 0.0 });
    defer t_cold.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), t_cold.tokens.len);
    try testing.expectEqual(@as(u32, 10), t_cold.tokens[0]);

    // Degenerate inputs (m == 0, max_nodes == 0, all -inf scores) never panic or duplicate roots.
    const empty_lat = Lattice{ .m = 0, .k = 3, .cands = &.{}, .unary = &.{}, .e0 = &.{}, .e = &.{} };
    var t_empty = try prunedTree(allocator, &empty_lat, .{ .max_nodes = 4, .supertree_width = 2 });
    defer t_empty.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), t_empty.tokens.len);

    var t_zero = try prunedTree(allocator, &lat, .{ .max_nodes = 0, .supertree_width = 2 });
    defer t_zero.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), t_zero.tokens.len);

    var neg_inf_unary = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    const neg_inf_lat = Lattice{ .m = 1, .k = 3, .cands = cands[0..3], .unary = &neg_inf_unary, .e0 = &e0, .e = &.{} };
    var t_inf = try prunedTree(allocator, &neg_inf_lat, .{ .max_nodes = 2, .supertree_width = 2 });
    defer t_inf.deinit(allocator);
    try testing.expectEqual(@as(usize, 2), t_inf.tokens.len);
    try testing.expect(t_inf.tokens[0] != t_inf.tokens[1]);
}

test "ubtree: bind materializes deep codebooks and lattice applies depth-calibrated scales" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var trunk_dir = std.testing.tmpDir(.{});
    defer trunk_dir.cleanup();
    var trunk_buf: [512]u8 = undefined;
    const trunk_path = trunk_buf[0..try trunk_dir.dir.realPath(io, &trunk_buf)];
    try TinyFix.writeTrunk(io, trunk_dir.dir, trunk_path, s);

    var asst_dir = std.testing.tmpDir(.{});
    defer asst_dir.cleanup();
    var asst_buf: [512]u8 = undefined;
    const asst_path = asst_buf[0..try asst_dir.dir.realPath(io, &asst_buf)];

    const ubtree_cfg =
        \\{
        \\  "architectures": ["Qwen3UBTreeModel"],
        \\  "model_type": "qwen3",
        \\  "markov_rank": 0,
        \\  "dflash_config": {
        \\    "block_size": 4,
        \\    "mask_token_id": 127,
        \\    "target_layer_ids": [0, 2]
        \\  },
        \\  "ubtree_config": {
        \\    "version": 1,
        \\    "trained": true,
        \\    "type": "residual_bigram",
        \\    "architecture": "cp",
        \\    "rank": 16,
        \\    "candidate_k": 4,
        \\    "factorizer_hidden_width": 32,
        \\    "target_embedding_dim": 64,
        \\    "depth_condition_count": 3,
        \\    "depth_conditioning": "unary_correction_two_scale",
        \\    "depth_scale_parameterization": "exp_log_scale",
        \\    "adds_unary_logits": true,
        \\    "hidden_projection_type": "shared",
        \\    "token_factorizer": "target_embedding_mlp",
        \\    "tree_budget": 12,
        \\    "tree_builder": "pruned",
        \\    "tree_supertree_width": 4,
        \\    "tree_depth_bonus": 0.0
        \\  },
        \\  "hidden_size": 64,
        \\  "intermediate_size": 128,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 16,
        \\  "rms_norm_eps": 1e-5,
        \\  "rope_theta": 10000.0,
        \\  "vocab_size": 128,
        \\  "layer_types": ["full_attention", "full_attention"]
        \\}
    ;
    try asst_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = ubtree_cfg });
    const st_path = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{asst_path}, 0);
    defer allocator.free(st_path);

    const mlp_hidden: usize = 32;
    const rank: usize = TinyFix.SEL_RANK;
    const unary_log = [_]f32{ -0.2, -0.4, -0.6 };
    const corr_log = [_]f32{ -1.0, 0.25, 0.5 };
    {
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try TinyFix.putV1AssistantWeights(map, s, false, TinyFix.HIDDEN);
        try TinyFix.putW(map, "ubtree_selector.hidden_projection.weight", rank, TinyFix.HIDDEN, 401, s);
        try TinyFix.putW(map, "ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight", mlp_hidden, TinyFix.HIDDEN, 402, s);
        try TinyFix.putW(map, "ubtree_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight", rank, mlp_hidden, 403, s);
        try TinyFix.putW(map, "ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight", mlp_hidden, TinyFix.HIDDEN, 404, s);
        try TinyFix.putW(map, "ubtree_selector.tied_token_factorizer.successor_mlp.output_projection.weight", rank, mlp_hidden, 405, s);

        const shape1 = [_]c_int{3};
        const u_f32 = mlx.mlx_array_new_data(&unary_log, &shape1, 1, .float32);
        defer _ = mlx.mlx_array_free(u_f32);
        var u_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_bf);
        try mlx.check(mlx.mlx_astype(&u_bf, u_f32, .bfloat16, s));
        try TinyFix.put(map, "ubtree_selector.depth_conditioner.unary_log_scale", u_bf);

        const c_f32 = mlx.mlx_array_new_data(&corr_log, &shape1, 1, .float32);
        defer _ = mlx.mlx_array_free(c_f32);
        var c_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_bf);
        try mlx.check(mlx.mlx_astype(&c_bf, c_f32, .bfloat16, s));
        try TinyFix.put(map, "ubtree_selector.depth_conditioner.correction_log_scale", c_bf);

        try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
    }

    var trunk_cfg = try model_mod.parseConfig(io, allocator, trunk_path);
    defer trunk_cfg.deinit(allocator);
    var trunk = try plugin_driver.load(io, allocator, &trunk_cfg, trunk_path, s);
    defer trunk.deinit();

    var m = try loadDflashQuant(io, allocator, s, asst_path, 0);
    defer m.deinit();
    try testing.expect(m.config.ubtree != null);
    try testing.expect(m.selector != null);
    try testing.expect(m.selector.?.ubtree_mlp != null);
    try testing.expect(m.selector.?.pred_codebook.ctx == null);

    try m.bind(&trunk);
    const sel = &m.selector.?;
    try testing.expect(sel.ubtree_mlp == null);
    try testing.expect(sel.pred_codebook.ctx != null);
    try testing.expect(sel.succ_codebook.ctx != null);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(sel.pred_codebook));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(sel.succ_codebook));
    try testing.expectEqualSlices(c_int, &[_]c_int{ TinyFix.VOCAB, rank }, mlx.getShape(sel.pred_codebook));

    // Verify materialized predecessor codebook row 5 against manual W2 @ SiLU(W1 @ e_5).
    const pred_got = try TinyFix.readF32(sel.pred_codebook, allocator, s);
    defer allocator.free(pred_got);
    const tok: usize = 5;
    var h_mid: [mlp_hidden]f32 = undefined;
    for (0..mlp_hidden) |r| {
        var acc: f32 = 0;
        for (0..TinyFix.HIDDEN) |c| {
            const e_val = TinyFix.val(tok * TinyFix.HIDDEN + c, 1);
            const w1_val = TinyFix.val(r * TinyFix.HIDDEN + c, 402);
            acc += e_val * w1_val;
        }
        h_mid[r] = acc / (1.0 + @exp(-acc));
    }
    for (0..rank) |r| {
        var acc: f32 = 0;
        for (0..mlp_hidden) |c| acc += h_mid[c] * TinyFix.val(r * mlp_hidden + c, 403);
        try testing.expect(@abs(pred_got[tok * rank + r] - acc) < 0.02);
    }

    // Verify depth-calibrated lattice scaling: unary[d] scaled by exp(unary_log[d]),
    // edge[d] scaled by exp(corr_log[d]).
    const blk_hidden = try TinyFix.capArr(4, 510, s);
    defer _ = mlx.mlx_array_free(blk_hidden);
    const raw_logits = try TinyFix.bf16ArrShaped(&[_]c_int{ 1, 3, TinyFix.VOCAB }, 511, s);
    defer _ = mlx.mlx_array_free(raw_logits);
    var lat = try lattice(allocator, sel, 4, blk_hidden, raw_logits, 5, s);
    defer lat.deinit(allocator);

    // Compare against an unscaled copy of the same selector (non-UBTree path).
    var raw_sel = sel.*;
    raw_sel.depth_count = 0;
    var lat_raw = try lattice(allocator, &raw_sel, 4, blk_hidden, raw_logits, 5, s);
    defer lat_raw.deinit(allocator);

    try testing.expectEqualSlices(i32, lat_raw.cands, lat.cands);
    for (0..3) |d| {
        const alpha = @exp(unary_log[d]);
        const lambda = @exp(corr_log[d]);
        for (0..4) |j| {
            try testing.expect(@abs(lat.unary[d * 4 + j] - lat_raw.unary[d * 4 + j] * alpha) < 1e-3);
        }
        if (d == 0) {
            for (0..4) |j| try testing.expect(@abs(lat.e0[j] - lat_raw.e0[j] * lambda) < 1e-3);
        } else {
            const base = (d - 1) * 16;
            for (0..16) |idx| try testing.expect(@abs(lat.e[base + idx] - lat_raw.e[base + idx] * lambda) < 1e-3);
        }
    }

    // `adds_unary = false` zeroes unary logits explicitly even when logits contain -inf.
    var no_unary_sel = sel.*;
    no_unary_sel.adds_unary = false;
    var inf_buf: [3 * TinyFix.VOCAB]f32 = @splat(-std.math.inf(f32));
    const inf_f32 = mlx.mlx_array_new_data(&inf_buf, &[_]c_int{ 1, 3, TinyFix.VOCAB }, 3, .float32);
    defer _ = mlx.mlx_array_free(inf_f32);
    var inf_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inf_logits);
    try mlx.check(mlx.mlx_astype(&inf_logits, inf_f32, .bfloat16, s));
    var lat_no_unary = try lattice(allocator, &no_unary_sel, 4, blk_hidden, inf_logits, 5, s);
    defer lat_no_unary.deinit(allocator);
    for (lat_no_unary.unary) |u| try testing.expectEqual(@as(f32, 0.0), u);
}
