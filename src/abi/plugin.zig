//! The model plugin table (`ModelTable`) and every struct that crosses it. Extern layouts, C calling convention, no
//! globals. Every struct opens with `size`: one passed by pointer grows at its end; one held by value or as an array
//! element is frozen per `version` (its `size` is a check). Per-model values ride `Parsed`; hook tables hold functions.

const Host = @import("host.zig").Host;
const quant = @import("quant.zig");
const Source = quant.Source;
const std = @import("std");
const common = @import("common.zig");

pub const Span = common.Span;
pub const Str = common.Str;
pub const Verdict = common.Verdict;
pub const Array = common.Array;
pub const Stream = common.Stream;
pub const Claim = common.Claim;
pub const PackDir = common.PackDir;

/// Moves when a struct the plugin writes whole (`Parsed`, `Bill`) grows: an older host refuses the newer table, so a
/// plugin never writes past the host's shorter struct; this host takes every older table, whose structs it reads by size.
pub const version: u32 = 2;

const nan = std.math.nan(f32);

/// An object the engine owns and the plugin only passes back (a slot's KV cache): opaque until P3 types it.
pub const Handle = ?*anyopaque;

pub const AuxImportPlan = extern struct {
    size: u32 = @sizeOf(AuxImportPlan),
    peak: u64 = 0,
    loaded: u64 = 0,
    destination: u64 = 0,
};

/// The layers this process serves when a model is split across machines; null = all of them.
pub const LayerSpan = extern struct {
    size: u32 = @sizeOf(LayerSpan),
    first: u32 = 0,
    count: u32 = 0,
};

// ── Parsed: what `parse` fills ──

pub const DType = enum(u8) { unset, f16, bf16, f32 };
pub const Tri = enum(u8) { unset, off, on };
pub const QuantMode = enum(u8) { none, affine, nvfp4, mxfp4, mxfp8, gguf };

/// The config's `quantization` block.
pub const Quant = extern struct {
    size: u32 = @sizeOf(Quant),
    bits: u8 = 0,
    mode: QuantMode = .none,
    group_size: u32 = 0,
};

/// Sampling defaults from the pack (`generation_config.json`); NaN or -1 = unset.
pub const GenDefaults = extern struct {
    size: u32 = @sizeOf(GenDefaults),
    temperature: f32 = nan,
    top_p: f32 = nan,
    min_p: f32 = nan,
    top_k: i32 = -1,
    enable_thinking: Tri = .unset,
};

pub const max_eos = 16;

/// The generic shell: the only config the engine reads. Per-layer facts are `CacheHooks.layout`, not here.
pub const Shell = extern struct {
    size: u32 = @sizeOf(Shell),
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    /// Leaves once every plugin bills `Bill.prefill_streams`.
    intermediate_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    /// Temporary (decisions.md): both leave once every plugin's prefill bill lands.
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    max_position_embeddings: u64 = 0,
    /// The derived context the model serves.
    context_cap: u64 = 0,
    quant: Quant = .{},
    gen: GenDefaults = .{},
    bos: i64 = -1, // -1 = none
    eos: [max_eos]u32 = @splat(0),
    eos_count: u32 = 0,
    act_dtype: DType = .bf16,
    state_dtype: DType = .unset,
    /// For display only: the host never compares it (the plugin is the identity).
    model_type: Str = .{},
};

/// A server built from this kit keeps a tensor group's prompt whose tail is folded (`Caps.folds_prompt_tail`). Without
/// this declaration a plugin should leave the cap off there: the group then keeps no prompt.
pub const tensor_folds_prompt_tail = true;

/// Model facts the host keeps once at load. Defaults are the generic model's.
pub const Caps = packed struct(u64) {
    batches_decode: bool = false,
    batch_per_slot_attn: bool = true,
    batch_pads_kv: bool = true,
    /// Per-request decode state on the module, not the KV cache: single-flight, prefix cache through restore only.
    owns_decode_state: bool = false,
    shared_readonly_state: bool = false,
    long_ctx: bool = false,
    moe: bool = false,
    prefix_cache: bool = true,
    /// The exactness contracts (P2 step 7): drafted == plain, restored == cold, batched == solo.
    exact_drafted: bool = false,
    exact_resumed: bool = false,
    exact_concurrent: bool = false,
    /// The forward fills `Forward.capture_layers`.
    dflash_capture: bool = false,
    dflash_media: bool = false,
    spec_rollback: bool = false,
    spec_tree: bool = false,
    whole_prompt_prefill: bool = false,
    /// The forward honours `Forward.offload` and `WeightHooks.layer_weight` lends the offloaded projections.
    ane_prefill: bool = false,
    streamed_weights: bool = false,
    embed: bool = false,
    images: bool = false,
    video: bool = false,
    audio: bool = false,
    /// A pack another pack loads beside it (the ASR forced aligner).
    companion: bool = false,
    drafter: bool = false,
    /// The forward reads `Forward.mask_add`.
    prefill_mask: bool = false,
    /// The model reads a Thunderbolt cluster's plan itself (`distributed.planFor`); a planned pack whose plugin does
    /// not is loaded by the legacy path.
    cluster_plan: bool = false,
    /// DFlash rounds follow the round policy (`dflash_policy.zig`): drafting is skipped where it does not pay and probed
    /// back, and the verify rows are priced for a sparse target, where each one costs.
    dflash_policy: bool = false,
    /// A rejected draft rolls back by truncating the KV cache (an attention trunk): no snapshot, no re-forward.
    verify_truncates: bool = false,
    /// A batch's recurrent state is read and written only through `CacheOps.state_rows` / `set_state_rows`, so the
    /// engine may keep it merged across batched ticks instead of re-stacking every layer each tick.
    merged_state: bool = false,
    /// Module-owned state (`owns_decode_state`) kept per slot (`Forward.slots`, `release_slot`, `activate_slot`):
    /// requests interleave and batch instead of running single-flight.
    slot_state: bool = false,
    /// The forward honours `Forward.ablation` on every pass that writes the residual stream (a native drafter's
    /// rounds included). A plugin that resumes its own state across requests (`CacheHooks.resume_prompt`) resumes
    /// only under the same `Ablation.keys` entry, or plain state for a slot that is plain or `Ablation.shared`.
    ablation: bool = false,
    /// A prompt forward asked for `Logits.last_row` returns its last row's logits alone, bit-identical to that row of
    /// its `.all_rows` result, and still every hidden and captured row it is asked for. The host asks for it on the
    /// prefill's prompt forwards unless the request echoes prompt logprobs.
    prompt_last_row: bool = false,
    /// The load streams an MLX pack's routed experts on the `stream_experts` setting (`sdk/weights/streamed.zig`):
    /// the preflight bills their slot rows, not the experts. Without it the setting is refused by name.
    experts_stream: bool = false,
    /// The load reports the context it serves (`LoadCtx.reportGrant`), and the host holds it to that. A model that
    /// streams its weights should: one that does not serves the context it was asked for, and the host warns.
    served_context: bool = false,
    /// The load serves the launch's adapters for its model dir (`--lora` / `--lora-module`, `sdk/weights/lora.zig`
    /// `launchFor`) and fails when it cannot. Without it the host refuses a model the launch names adapters for, by
    /// name, before reading a weight: never served bare.
    lora: bool = false,
    /// The prefill's last chunk and its final span (the last token, and the snapshot backoff's rows) are one forward,
    /// which files the backoff checkpoint inside its rows (`Forward.ssm_checkpoints`, `CacheOps.checkpoint`): a prompt
    /// costs one forward fewer, and its rows then agree with a restore of it in the order class, not bit for bit. The
    /// host honors it only where the NAX verify kernels are available (M5 and later): a parse cannot ask the device.
    /// A tensor group folds where every rank has those kernels and the host keeps every rank's prompt states, which it
    /// takes at the same position. A model with a sliding layer or its own decode state reads its tail apart there.
    folds_prompt_tail: bool = false,
    /// Several slots' one-chunk prompts forward as one group (`ModelTable.forward_group`): the engine's batched
    /// prefill (`batched/prefill_rows.zig`) hands the plugin every member's prompt span in one call, and the plugin
    /// runs them as it likes (a batched trunk over the group). A prompt alone forwards as usual.
    batches_prefill: bool = false,
    /// The load applies its model dir's GLP control vector (`--glp` or the saved one, `sdk/weights/glp.zig` `launchFor`)
    /// at its hook site (`residual_stream_post_layer` or `hc_fold_pre_engram`) and fails when it does not fit, and
    /// steers only a forward that asks (`Forward.steered`). Without it the host refuses a model that has a vector
    /// armed, by name, before reading a weight.
    glp: bool = false,
    /// With `dflash_policy` and a DFlash2 assistant (a v1 block drafter keeps the fixed block): a round that drafts
    /// verifies the whole block (a dense target's rows cost next to nothing on a wide verify lane) and takes a context
    /// copy only as a quoted span, so the policy only decides whether to draft.
    dflash_whole_block: bool = false,
    /// On a tensor group, opt in alongside `batches_decode` to interleaved text requests and `Mode.batched_rows`.
    /// See `DistHooks` for the per-rank contract. Older plugins keep one live request.
    tensor_batched: bool = false,
    /// With `dflash_policy`: verify cost scales flatly with row count (~1.0x..1.7x across 1..16 rows for dense trunk +
    /// narrow MXFP4 MoE vs GLM's ~1.0x..3.9x), so EVICT prices rows with the flat verify ladder (`VerifyLadder.nemochonk`).
    dflash_flat_verify: bool = false,
    /// Take a prompt step's encoded media rows on every tensor rank (see `DistHooks`). Without it the host refuses media
    /// for a `ModelTable.dist` plugin on a tensor group.
    tensor_media: bool = false,
    /// Opts into double-buffered next-group SSD prefetch on `Streamed.openPack` / `packBytes` (used by `moe.zig`
    /// `sortedGroups`). Plugins with their own streamed loop leave this unset so they keep one transient window.
    experts_stream_prefetch: bool = false,
    /// On a tensor group with one live request, rank zero may check drafts with `Mode.verify`. Its next position tells
    /// each worker how many of the first rows stay, at least one: the host cuts the worker's KV and restores its
    /// recurrent state from `StateSlot.state_seq` and `.conv_input`, so every recurrent layer files both.
    tensor_follows_verify: bool = false,
    /// Every drafter this load can use runs on every rank of a tensor group: a rank loads its own part of it and takes
    /// rank zero's draft steps in order. The host binds no sidecar drafter there.
    tensor_drafts: bool = false,
    /// With `ablation`: the plugin reads `Ablation.rows`, `reads` and `sites`. Without it the host refuses a profile that
    /// has layers or names its writes.
    ablation_layers: bool = false,
    _: u18 = 0,
};

pub const ThinkingDefault = enum(u8) { unset, off, on, on_with_tools };
pub const ReasoningDialect = enum(u8) { unset, think_tags, gemma_channel, harmony, muse, inkling, content_thinking, ctrl_tags, mistral_think };
/// The effort words a template understands; the tables stay in the host.
pub const EffortVocab = enum(u8) { none, generic, qwen38, kolibri, dsv4, dsv41, glm5, k2, inkling, mistral };
pub const RoundTrip = enum(u8) { keep, drop_prior_turns, required_field };
/// The dialect `tool_choice` enforcement commits an opener in; parsing stays dialect-agnostic in the host.
pub const ToolDialect = enum(u8) { unset, qwen_xml, ctrl_json, mistral_args };

pub const NoThink = extern struct {
    size: u32 = @sizeOf(NoThink),
    template_refuses: bool = false,
    tail_suffix: Str = .{},
};

/// Family sampling defaults when the pack has no generation_config; NaN or -1 = none.
pub const SamplingDefaults = extern struct {
    size: u32 = @sizeOf(SamplingDefaults),
    top_k: i32 = -1,
    top_p: f32 = nan,
    wild_temp_override: f32 = nan,
};

/// Chat facts. A fact left `unset`/empty means the host falls back to its template probe.
pub const ChatFacts = extern struct {
    size: u32 = @sizeOf(ChatFacts),
    thinking_default: ThinkingDefault = .unset,
    reasoning_dialect: ReasoningDialect = .unset,
    effort_vocab: EffortVocab = .none,
    reasoning_round_trip: RoundTrip = .keep,
    tool_dialect: ToolDialect = .unset,
    nothink: NoThink = .{},
    template_family: Str = .{},
    sampling_defaults: SamplingDefaults = .{},
    video_placeholder: Str = .{},
};

pub const MarkerAlias = extern struct {
    size: u32 = @sizeOf(MarkerAlias),
    from: Str = .{},
    to: Str = .{},
};

pub const TokenizerFacts = extern struct {
    size: u32 = @sizeOf(TokenizerFacts),
    extra_eos: [max_eos]u32 = @splat(0),
    extra_eos_count: u32 = 0,
    /// The vocabulary rows that are real tokens; 0 = `vocab_size`.
    defined_vocab: u32 = 0,
    marker_aliases: Span(MarkerAlias) = .{},
};

/// How the engine keeps a recurrent layer's state across a pipelined step.
pub const SnapshotPolicy = enum(u8) { lagged, in_place };

pub const SsmState = extern struct {
    size: u32 = @sizeOf(SsmState),
    /// Per-request recurrent entries; 0 = none.
    entries: u32 = 0,
    dtype: DType = .unset,
    snapshot_policy: SnapshotPolicy = .lagged,
    checkpoint_bytes: u64 = 0,
};

/// `CacheHooks`' per-model values.
pub const CacheFacts = extern struct {
    size: u32 = @sizeOf(CacheFacts),
    /// A fresh SSD-cache root when stored K/V change meaning; empty = the default root.
    layout_namespace: Str = .{},
    /// Rows a sliding layer keeps (window + slack); 0 = the full buffer.
    sliding_ring: u32 = 0,
    ssm_state: SsmState = .{},
};

pub const MtpLayout = enum(u8) { none, sidecar, in_checkpoint, nemotron };

pub const SpecPolicy = extern struct {
    size: u32 = @sizeOf(SpecPolicy),
    drafter_ok: bool = true,
    mtp_group_solo: bool = false,
    seeded_sampling: bool = false,
    /// 0 = the machine's block.
    dflash_block: u32 = 0,
    /// The DFlash yield gate's floor in accepted tokens per round x10; 0 = the calibrated gate.
    dflash_floor_x10: u32 = 0,
    draft_temperature: f32 = nan,
};

/// `SpecHooks`' per-model values.
pub const SpecFacts = extern struct {
    size: u32 = @sizeOf(SpecFacts),
    mtp_default_depth: u8 = 0,
    mtp_layout: MtpLayout = .none,
    /// MTP heads, one per draft depth (MiMo: 3), each with its own history and each reading the trunk's hidden rows
    /// (`hidden_in` stays the trunk's along the round); 0 or 1 = one head chained on its own output. A round's draft k
    /// runs head k (`Forward.head`); a draft past the last head re-runs it and is never accepted.
    mtp_heads: u32 = 0,
    head_module_owned: bool = false,
    head_reads_final_norm: bool = false,
    draft_vocab: u32 = 0,
    /// An id into the engine's measured round-cost tables; 0 = generic.
    cost_profile: u32 = 0,
    native_stages: u32 = 0,
    native_block: u32 = 0,
    policy: SpecPolicy = .{},
    /// The trunk multiplies its embedding rows by this before the first layer (Gemma: sqrt(hidden)); 0 = unscaled.
    /// A drafter that embeds through the trunk's table (`trunk_weight`) applies it itself.
    embed_scale: f32 = 0,
};

/// Placeholder token ids a media item's rows replace; 0 = unset, never token 0.
pub const PlaceholderIds = extern struct {
    size: u32 = @sizeOf(PlaceholderIds),
    image: u32 = 0,
    video: u32 = 0,
    audio: u32 = 0,
    boi: u32 = 0,
    eoi: u32 = 0,
    boa: u32 = 0,
    eoa: u32 = 0,
    vision_start: u32 = 0,
    vision_end: u32 = 0,
    /// A spoken frame of the model's own (`SpeechFacts.frame_token`): a replayed turn's frame rows splice here.
    speech: u32 = 0,
};

/// Speech output: each `frame_token` slot is one frame of `codebooks` codes the model's `SpeechHooks.frame` draws from
/// the trunk's last hidden row; `codebooks` 0 = the model does not speak. A generation starts in text, or in speech
/// after `audio_start`, or interleaved after `mixed_start`: `interleave_text` text slots, then `interleave_audio`
/// frames, until `text_end` ends the block's text; a frame of `eos_code` ends the speech.
pub const SpeechFacts = extern struct {
    size: u32 = @sizeOf(SpeechFacts),
    codebooks: u32 = 0,
    codebook_size: u32 = 0,
    eos_code: u32 = 0,
    frame_token: u32 = 0,
    audio_start: u32 = 0,
    mixed_start: u32 = 0,
    text_end: u32 = 0,
    interleave_text: u32 = 0,
    interleave_audio: u32 = 0,
    /// The codec's output: mono samples per second, samples per frame.
    sample_rate: u32 = 0,
    frame_samples: u32 = 0,
    /// The speech sampling a request leaves unset (`top_k` 0 = every code); the penalty reads the last
    /// `repetition_window` frames.
    temperature: f32 = 1.0,
    top_k: u32 = 0,
    repetition_penalty: f32 = 1.0,
    repetition_window: u32 = 0,
    /// The model speaks its reply to a request with tools (its card's tools recipe: no prefill, a call or speech).
    /// false: such a request answers in text.
    tools: bool = false,
};

/// The model's interleaved M-RoPE spectrum, from which the engine builds a prompt chunk's angles off the prompt's
/// position table (`Forward.mrope`).
pub const MropeFacts = extern struct {
    size: u32 = @sizeOf(MropeFacts),
    /// The t/h/w frequency split; all zero = the model takes no M-RoPE table.
    sections: [3]u32 = .{ 0, 0, 0 },
    /// Rotated dims per head.
    rope_dims: u32 = 0,
    /// `rope_dims / 2` inverse frequencies (YaRN-scaled when the model scales), plugin-owned until `free_parsed`.
    inv_freq: Span(f64) = .{},
    /// YaRN's attention factor on the angles; 1 = none.
    mscale: f64 = 1,
};

pub const Pooling = enum(u8) { unset, mean, cls, last_token };

pub const EmbedFacts = extern struct {
    size: u32 = @sizeOf(EmbedFacts),
    pooling: Pooling = .unset,
    has_projection: bool = false,
};

pub const WeightFacts = extern struct {
    size: u32 = @sizeOf(WeightFacts),
    /// The weight-name prefix (probed for packs that differ); empty = none.
    prefix: Str = .{},
    /// The quant plugin that reads this pack's tensors (exl3, modelopt, hadamard, ...); empty = MLX's own.
    quant_layout: Str = .{},
};

/// Every `Str` here points at static text or at memory the plugin owns until `ModelTable.free_parsed`.
pub const Parsed = extern struct {
    size: u32 = @sizeOf(Parsed),
    caps: Caps = .{},
    shell: Shell = .{},
    chat: ChatFacts = .{},
    tokenizer: TokenizerFacts = .{},
    cache: CacheFacts = .{},
    spec: SpecFacts = .{},
    placeholder_ids: PlaceholderIds = .{},
    embed: EmbedFacts = .{},
    weights: WeightFacts = .{},
    mrope: MropeFacts = .{},
    /// The plugin's own parsed config, read by its `bill` and `load`.
    private: ?*anyopaque = null,
    speech: SpeechFacts = .{},
    /// Ends the struct at the size a plugin built before `engine_config` writes (728 bytes: `speech` ends at 724, the
    /// rest was padding it may have left unset), so `engine_config` lies past it and the size gate reads it unset.
    _pre_engine_config: u32 = 0,
    /// This plugin serves a `model_type` the engine parses and wants the engine's own config (family fields, weight
    /// renames, bills) with its binding attached, instead of the generic config of its facts alone. The engine then
    /// sizes and bills the pack as it does that type, so the plugin must match the engine's layout for that type.
    /// A pack the engine cannot parse keeps the generic config. Read through `wantsEngineConfig`.
    engine_config: bool = false,
    /// The rope scaling this pack can be booted into, for a client that offers it. Read through `scalingOf`.
    scaling: ScalingFacts = .{},
    /// Coarse readout width for MTP draft rerank (0 = engine default `DRAFT_HEAD_BITS`). Read through `mtpCoarseBitsOf`.
    mtp_coarse_bits: u8 = 0,

    /// `engine_config`; false for a plugin built before it (its `size` ends before the field).
    pub fn wantsEngineConfig(p: *const Parsed) bool {
        return p.size >= @offsetOf(Parsed, "engine_config") + @sizeOf(bool) and p.engine_config;
    }

    /// `scaling`; empty facts for a plugin built before it (its `size` ends before the field).
    pub fn scalingOf(p: *const Parsed) ScalingFacts {
        if (p.size < @offsetOf(Parsed, "scaling") + @sizeOf(ScalingFacts)) return .{};
        return p.scaling;
    }

    /// `mtp_coarse_bits`; 0 for a plugin built before it (its `size` ends before the field).
    pub fn mtpCoarseBitsOf(p: *const Parsed) u8 {
        if (p.size < @offsetOf(Parsed, "mtp_coarse_bits") + @sizeOf(u8)) return 0;
        return p.mtp_coarse_bits;
    }
};

/// A plugin's answer to "how is this pack's rope extended": the JSON object a client deep-merges as the model's
/// `config_overrides`, and the context that document resolves to. Which arch scales, how far, and where the block
/// sits in its config.json is the plugin's knowledge, so a client renders this and invents nothing. Both are empty
/// when the pack ships the rope it wants or the plugin offers no scaling. `overrides` is owned by the parse.
pub const ScalingFacts = extern struct {
    size: u32 = @sizeOf(ScalingFacts),
    overrides: Str = .{},
    /// The longest context `overrides` resolves to; 0 with no scaling.
    window: u32 = 0,
};

// ── Bill ──

/// The load-time shape `bill` prices.
pub const Shape = extern struct {
    size: u32 = @sizeOf(Shape),
    context: u64 = 0,
    slots: u32 = 1,
    /// KV precision: 0 = the activation dtype, else 8 or 4.
    kv_bits: u8 = 0,
};

/// The plugin's memory terms. A zero or null term is the engine's default arithmetic over the shell and layout.
/// `flags`, `state_per_token` and whether `prefill_bytes` is set hold at every shape: the host reads them once a load.
pub const Bill = extern struct {
    size: u32 = @sizeOf(Bill),
    kv_per_token: u64 = 0,
    fixed_slot_bytes: u64 = 0,
    state_per_token: u64 = 0,
    prefill_streams: u64 = 0,
    load_bytes: u64 = 0,
    ssm_checkpoint: u64 = 0,
    prefill_score_width: u32 = 0,
    prefill_attn_keys: ?*const fn (p: *const Parsed, seq: u64) callconv(.c) u64 = null,
    prefill_bytes: ?*const fn (p: *const Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 = null,
    batched_kv_len: ?*const fn (p: *const Parsed, kv: u32, gather_on: bool, min: u32) callconv(.c) u32 = null,
    /// A u32 at offset 88, read through `billFlags`. Zero keeps the host's rules from before it.
    flags: BillFlags = .{},

    /// `flags`, or null from a plugin whose Bill predates it.
    pub fn billFlags(b: *const Bill) ?BillFlags {
        if (b.size < @offsetOf(Bill, "flags") + @sizeOf(BillFlags)) return null;
        return b.flags;
    }
};

pub const BillFlags = packed struct(u32) {
    decode_room: DecodeRoom = .by_name,
    /// A decode-billed request reserves its whole KV (prompt, reply to the context, verify rows) at its prompt and
    /// its decode bill prices that KV once (`reservedPrefillTokens`, `glm5DecodeMemoryNeeded`).
    reserves_request: bool = false,
    _: u29 = 0,
};

/// Whether a streamed model's decode phase gets a room of its own (`LoadCtx.stream_room_decode`, `stream_grow_decode`).
/// `billed` prices it with the KDA-hybrid trunk's decode bill (`glm5DecodeMemoryNeeded`), so only a model on that trunk
/// (GLM-5, Ling) sets it: another streamed family (DeepSeek) must not, since that bill is not its own.
pub const DecodeRoom = enum(u2) {
    /// The host's rule: a GLM-5 whose plugin prices no prompt, and Ling. The unnamed values 2 and 3 read as this.
    by_name = 0,
    billed = 1,
    _,
};

// ── Load and forward ──

/// Valid during `load` only: the model keeps none of its pointers.
pub const LoadCtx = extern struct {
    size: u32 = @sizeOf(LoadCtx),
    model_dir: Str,
    dir: *const PackDir,
    parsed: *const Parsed,
    settings_json: Str = .{},
    span: ?*const LayerSpan = null,
    stream: Stream = .{},
    /// The process's host table (`sdk/host_process.zig`).
    host: ?*const Host = null,
    /// The pack's tensors as the engine loaded them (`sdk/weights/resident.zig`); null = the plugin reads its own.
    weights: ?*const Source = null,
    /// GPU bytes a streamed expert bank may fill (with what is resident): the GPU ceiling less one prompt's bill at
    /// 16K + 1K and the wired margin; 0 = none.
    stream_room: u64 = 0,
    /// A two-Mac pair's layers on the other Mac (DeepSeek-V4.1's worker run); `count` 0 = no pair.
    pair_remote: LayerSpan = .{},
    /// The host's wired-limit margin (`--wired-margin-gib`): the GPU ceiling's stop a streamed bank leaves unplanned.
    wired_margin_bytes: u64 = 8 << 30,
    /// Tensor parallel (DeepSeek-V4.1): this rank's slice of every expert and attention head, the weights already sliced;
    /// `tp_size` 0 = whole.
    tp_rank: u32 = 0,
    tp_size: u32 = 0,
    /// GPU bytes a streamed bank may fill in the decode phase: the GPU ceiling less the decode phase's bill at 16K + 1K
    /// and the wired margin; 0 = the host has none (`decodeRoom`).
    stream_room_decode: u64 = 0,
    /// The GPU ceiling both rooms were taken from (a bank calibration's key, a streamed bank's budget); 0 = unknown.
    gpu_ceiling_bytes: u64 = 0,
    /// Each phase's bill growth from the rooms' cell (`stream_room_cell`) to the server's context limit: what a bank
    /// calibrated at the cell gives up for a longer context; 0 = none or unknown.
    stream_grow_prompt: u64 = 0,
    stream_grow_decode: u64 = 0,
    /// The key a bank calibration must carry to apply on this server (`bank-fit.json` v3): the canonical key text
    /// (`sdk/quant/bank_fit_key.zig`), empty when the host has none.
    bank_fit_key: Str = .{},
    /// The context the host asks this load to serve, prompt + reply (`servedContext`); 0 with `.auto` = the largest
    /// the model serves.
    served_context: u64 = 0,
    served_ask: ContextAsk = .auto,
    /// Where the load reports what it serves (`reportGrant`); null = the host reads none.
    grant: ?*ContextGrant = null,
    /// The kind of `stream` (`StreamKind`): the host states it from the stream it hands this load, so a load never
    /// guesses its device from the process. Read through `streamKind`.
    stream_kind: StreamKind = .gpu,
    /// Tensor-parallel collectives for a `ModelTable.dist` plugin loaded on a `--dist tensor` group; null otherwise.
    /// Read through `distOps()` so older hosts that predate this field read null.
    dist: ?*const DistOps = null,
    /// The pack as it lies on disk leaves the served context bound by memory, under what the model is configured for:
    /// a load that can trade speed for resident bytes should. Read through `memoryBound()`.
    memory_bound: bool = false,
    /// The host can decline an optional head file before the plugin reads its weights. Relative to the pack root.
    head_ctx: ?*anyopaque = null,
    admit_head: ?*const fn (ctx: ?*anyopaque, rel: Str) callconv(.c) bool = null,
    /// DeepSeek-V4.1 host layers assigned to its second pipeline worker.
    pair_remote_second: LayerSpan = .{},

    pub fn admitHead(c: *const LoadCtx, rel: []const u8) bool {
        if (c.size < @offsetOf(LoadCtx, "admit_head") + @sizeOf(@TypeOf(c.admit_head))) return true;
        const admit = c.admit_head orelse return true;
        return admit(c.head_ctx, .of(rel));
    }

    pub fn secondRemote(c: *const LoadCtx) ?[2]usize {
        if (c.size < @offsetOf(LoadCtx, "pair_remote_second") + @sizeOf(LayerSpan)) return null;
        const span = c.pair_remote_second;
        return if (span.count > 0) .{ span.first, span.first + span.count } else null;
    }

    /// The decode phase's room: `stream_room_decode`, or `stream_room` from a host that sets none or predates it.
    pub fn decodeRoom(c: *const LoadCtx) u64 {
        if (c.size < @offsetOf(LoadCtx, "stream_room_decode") + @sizeOf(u64) or c.stream_room_decode == 0) return c.stream_room;
        return c.stream_room_decode;
    }
    /// `gpu_ceiling_bytes`, or 0 from a host that predates it.
    pub fn gpuCeiling(c: *const LoadCtx) u64 {
        if (c.size < @offsetOf(LoadCtx, "gpu_ceiling_bytes") + @sizeOf(u64)) return 0;
        return c.gpu_ceiling_bytes;
    }
    /// The bills' growth past the cell (`stream_grow_prompt`, `stream_grow_decode`), 0s from a host that predates it.
    pub fn streamGrowth(c: *const LoadCtx) struct { prompt: u64, decode: u64 } {
        if (c.size < @offsetOf(LoadCtx, "stream_grow_decode") + @sizeOf(u64)) return .{ .prompt = 0, .decode = 0 };
        return .{ .prompt = c.stream_grow_prompt, .decode = c.stream_grow_decode };
    }
    /// The host's ask (`served_context`, `served_ask`), or null from a host that predates it: the load then reads the
    /// `ctx_size` setting as before.
    pub fn servedContext(c: *const LoadCtx) ?struct { tokens: u64, ask: ContextAsk } {
        if (c.size < @offsetOf(LoadCtx, "grant") + @sizeOf(?*ContextGrant)) return null;
        return .{ .tokens = c.served_context, .ask = c.served_ask };
    }
    /// Reports the context this load serves (0 = no limit of its own) and one static sentence why; nothing to an
    /// older host.
    pub fn reportGrant(c: *const LoadCtx, granted: u64, why: []const u8) void {
        if (c.size < @offsetOf(LoadCtx, "grant") + @sizeOf(?*ContextGrant)) return;
        const g = c.grant orelse return;
        if (g.size < @offsetOf(ContextGrant, "why") + @sizeOf(Str)) return;
        g.granted = granted;
        g.why = .of(why);
    }
    /// `bank_fit_key`, or null from a host that sets none or predates it.
    pub fn fitKey(c: *const LoadCtx) ?[]const u8 {
        if (c.size < @offsetOf(LoadCtx, "bank_fit_key") + @sizeOf(Str)) return null;
        const k = c.bank_fit_key.slice();
        return if (k.len == 0) null else k;
    }
    /// `stream_kind`, or null from a host that predates it: such a host does not say which device the load runs on.
    pub fn streamKind(c: *const LoadCtx) ?StreamKind {
        if (c.size < @offsetOf(LoadCtx, "stream_kind") + @sizeOf(StreamKind)) return null;
        return c.stream_kind;
    }
    /// Tensor-parallel collective table (`dist`), or null when not loaded in tensor-parallel mode or on an older host.
    pub fn distOps(c: *const LoadCtx) ?*const DistOps {
        if (c.size < @offsetOf(LoadCtx, "dist") + @sizeOf(?*const DistOps)) return null;
        return c.dist;
    }
    /// `memory_bound`, or false from a host that predates it: such a host sizes nothing for the load to give back.
    pub fn memoryBound(c: *const LoadCtx) bool {
        if (c.size < @offsetOf(LoadCtx, "memory_bound") + @sizeOf(bool)) return false;
        return c.memory_bound;
    }
};

/// The device a load's stream runs on (`LoadCtx.stream_kind`). `gpu`: a GPU stream that runs Metal kernels
/// (`streamIsGpu`); `cpu`: any other stream, where a plugin takes the paths that launch no Metal kernel.
pub const StreamKind = enum(u8) {
    gpu,
    cpu,

    /// The kind of a stream, from whether it runs Metal kernels (`streamIsGpu`): the one rule every host that fills
    /// `LoadCtx.stream_kind` applies.
    pub fn of(runs_metal: bool) StreamKind {
        return if (runs_metal) .gpu else .cpu;
    }
};

/// How `LoadCtx.served_context` asks: `exact` serves it or refuses the load `.too_large`; `at_most` serves it, else
/// the largest under it; `auto` the largest the model serves up to it (0 = no bound).
pub const ContextAsk = enum(u8) { auto, at_most, exact };

/// What a load serves: `granted` prompt + reply (0 = no limit of its own), `why` one sentence the host logs.
pub const ContextGrant = extern struct {
    size: u32 = @sizeOf(ContextGrant),
    granted: u64 = 0,
    why: Str = .{},
};

/// The request the stream rooms are billed at (16K prompt + 1K reply): a bank calibration's evidence cell.
pub const stream_room_cell: u64 = 16_384 + 1_024;

test "abi plugin: LoadCtx's decode room and ceiling read past an older host's struct as its prompt room and 0" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .stream_room = 50, .stream_room_decode = 70, .gpu_ceiling_bytes = 110 };
    try std.testing.expectEqual(@as(u64, 70), c.decodeRoom());
    try std.testing.expectEqual(@as(u64, 110), c.gpuCeiling());
    c.stream_room_decode = 0;
    try std.testing.expectEqual(@as(u64, 50), c.decodeRoom());
    c.stream_room_decode = 70;
    c.stream_grow_prompt = 3;
    c.stream_grow_decode = 4;
    try std.testing.expectEqual(@as(u64, 4), c.streamGrowth().decode);
    c.size = @offsetOf(LoadCtx, "stream_grow_prompt");
    try std.testing.expectEqual(@as(u64, 0), c.streamGrowth().prompt);
    c.size = @offsetOf(LoadCtx, "stream_room_decode");
    try std.testing.expectEqual(@as(u64, 50), c.decodeRoom());
    try std.testing.expectEqual(@as(u64, 0), c.gpuCeiling());
}

test "abi plugin: the served context reads absent past an older host's LoadCtx, and a grant reaches only a host that asks" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var g: ContextGrant = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .served_context = 262_144, .served_ask = .exact, .grant = &g };
    try std.testing.expectEqual(@as(u64, 262_144), c.servedContext().?.tokens);
    try std.testing.expectEqual(ContextAsk.exact, c.servedContext().?.ask);
    c.reportGrant(131_072, "bank at the 131072 rung");
    try std.testing.expectEqual(@as(u64, 131_072), g.granted);
    try std.testing.expectEqualStrings("bank at the 131072 rung", g.why.slice());
    // A new plugin on an older host: its struct ends at the fit key; nothing is read or written past it.
    g = .{};
    c.size = @offsetOf(LoadCtx, "served_context");
    try std.testing.expect(c.servedContext() == null);
    c.reportGrant(65_536, "x");
    try std.testing.expectEqual(@as(u64, 0), g.granted);
    // An older plugin on this host leaves the grant as the host set it; the host reads it only under the cap.
    try std.testing.expect(!(Caps{}).served_context);
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(ContextGrant));
}

test "abi plugin: an MTP sidecar is admitted by default past an older LoadCtx" {
    const T = struct {
        fn admit(_: ?*anyopaque, rel: Str) callconv(.c) bool {
            return !std.mem.eql(u8, rel.slice(), "mtp.safetensors");
        }
    };
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed };
    try testing.expect(c.admitHead("mtp.safetensors"));
    c.admit_head = &T.admit;
    try testing.expect(!c.admitHead("mtp.safetensors"));
    c.size = @offsetOf(LoadCtx, "head_ctx");
    try testing.expect(c.admitHead("mtp.safetensors"));
}

test "abi plugin: only a host with a second worker supplies a second remote span" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed };
    try testing.expect(c.secondRemote() == null);
    c.pair_remote_second = .{ .first = 20, .count = 20 };
    try testing.expectEqual([2]usize{ 20, 40 }, c.secondRemote().?);
    // A host with the head admission hook can still predate the second worker.
    c.size = @offsetOf(LoadCtx, "admit_head") + @sizeOf(@TypeOf(c.admit_head));
    try testing.expect(c.secondRemote() == null);
    c.size = @offsetOf(LoadCtx, "pair_remote_second") + @sizeOf(LayerSpan) - 1;
    try testing.expect(c.secondRemote() == null);
}

test "abi plugin: memory_bound reads false past an older host's LoadCtx" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .memory_bound = true };
    try std.testing.expect(c.memoryBound());
    c.size = @offsetOf(LoadCtx, "memory_bound");
    try std.testing.expect(!c.memoryBound());
}

test "abi plugin: forward_group reads through forwardGroupOf, null past an older table's end" {
    const Fn = *const fn (m: *anyopaque, fs: [*]const Forward, outs: [*]ForwardOut, n: u32) callconv(.c) Verdict;
    const dummy: Fn = struct {
        fn f(_: *anyopaque, _: [*]const Forward, _: [*]ForwardOut, _: u32) callconv(.c) Verdict {
            return Verdict.refuse(.unsupported, "unused");
        }
    }.f;
    var t: ModelTable = undefined;
    t.size = @sizeOf(ModelTable);
    t.forward_group = dummy;
    try testing.expect(t.forwardGroupOf() != null);
    // A table built before the field existed ends at `ready`: the hook reads as absent.
    t.size = @offsetOf(ModelTable, "forward_group");
    try testing.expect(t.forwardGroupOf() == null);
    t.size = @sizeOf(ModelTable);
    t.forward_group = null;
    try testing.expect(t.forwardGroupOf() == null);
}

test "abi plugin: a Bill's flag word is one u32 at its offset, read past an older plugin's struct as absent" {
    try testing.expectEqual(@as(usize, 4), @sizeOf(BillFlags));
    try testing.expectEqual(@as(usize, 32), @bitSizeOf(BillFlags));
    try testing.expectEqual(@as(usize, 88), @offsetOf(Bill, "flags"));
    var b: Bill = .{ .flags = .{ .decode_room = .billed } };
    try testing.expect(b.billFlags().?.decode_room == .billed);
    b.size = @offsetOf(Bill, "flags");
    try testing.expect(b.billFlags() == null);
    try testing.expect((BillFlags{}).decode_room == .by_name and @as(u32, @bitCast(BillFlags{})) == 0);
}

test "abi plugin: a decode room is named by_name or billed; every other value is the host's rule" {
    try testing.expectEqual(@as(usize, 2), @typeInfo(DecodeRoom).@"enum".field_names.len);
}

test "abi plugin: LoadCtx's stream kind is one byte at the end, read past an older host's struct as absent" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    try testing.expectEqual(@as(usize, 1), @sizeOf(StreamKind));
    try testing.expectEqual(StreamKind.gpu, StreamKind.of(true));
    try testing.expectEqual(StreamKind.cpu, StreamKind.of(false));
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .stream_kind = .cpu };
    try testing.expectEqual(@as(?StreamKind, .cpu), c.streamKind());
    // Appended: every field before it keeps its offset, so an older plugin reads the same struct.
    try testing.expect(@offsetOf(LoadCtx, "stream_kind") >= @offsetOf(LoadCtx, "grant") + @sizeOf(?*ContextGrant));
    // A new plugin on an older host: its struct ends at the grant; the kind is not read.
    c.size = @offsetOf(LoadCtx, "stream_kind");
    try testing.expect(c.streamKind() == null);
    // A host that sets nothing says GPU, the kind the engine serves on wherever it has one.
    const d: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed };
    try testing.expectEqual(@as(?StreamKind, .gpu), d.streamKind());
}

test "abi plugin: LoadCtx's bank fit key reads null past an older host's struct and when empty" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .bank_fit_key = .of("build=x\n") };
    try std.testing.expectEqualStrings("build=x\n", c.fitKey().?);
    c.size = @offsetOf(LoadCtx, "bank_fit_key");
    try std.testing.expect(c.fitKey() == null);
    c.size = @sizeOf(LoadCtx);
    c.bank_fit_key = .{};
    try std.testing.expect(c.fitKey() == null);
}

test "abi plugin: LoadCtx.distOps and DistHooks.supportsTensor return null/false past older structs" {
    const dir: PackDir = undefined;
    const parsed: Parsed = .{};
    const ops: DistOps = .{ .rank = 1, .world_size = 4, .all_sum = undefined, .all_gather = undefined };
    var c: LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .dist = &ops };
    try std.testing.expectEqual(@as(?*const DistOps, &ops), c.distOps());
    c.size = @offsetOf(LoadCtx, "dist");
    try std.testing.expect(c.distOps() == null);

    const T = struct {
        fn plan(_: *const Parsed, _: u32, _: [*]LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn serve(_: *anyopaque, _: *const Forward, _: *ForwardOut) callconv(.c) Verdict {
            return .ok;
        }
        fn sup(_: *const Parsed, hosts: u32) callconv(.c) bool {
            return hosts == 4;
        }
    };
    var dh: DistHooks = .{ .plan = &T.plan, .serve = &T.serve, .supports_tensor = &T.sup };
    try std.testing.expect(dh.supportsTensor(&parsed, 4));
    try std.testing.expect(!dh.supportsTensor(&parsed, 3));
    try std.testing.expect(dh.supportsPipeline(&parsed, 4));
    dh.size = @offsetOf(DistHooks, "supports_tensor");
    try std.testing.expect(!dh.supportsTensor(&parsed, 4));
    try std.testing.expect(dh.supportsPipeline(&parsed, 4));
    try std.testing.expectEqual(@as(u32, @offsetOf(DistHooks, "serve") + @sizeOf(@FieldType(DistHooks, "serve"))), DistHooks.min_size);
    const noPipe = struct {
        fn f(_: *const Parsed, _: u32) callconv(.c) bool {
            return false;
        }
    }.f;
    dh.size = @sizeOf(DistHooks);
    dh.supports_pipeline = &noPipe;
    try std.testing.expect(!dh.supportsPipeline(&parsed, 2));
    dh.size = @offsetOf(DistHooks, "supports_pipeline");
    try std.testing.expect(dh.supportsPipeline(&parsed, 2));
}

test "abi plugin: dist rank_bytes follows supports_pipeline and requires the complete pointer" {
    const T = struct {
        fn bill(_: *const Parsed, _: Str, _: Str, _: u32, _: u32, _: *u64) callconv(.c) Verdict {
            return .ok;
        }
    };
    const old_size = @offsetOf(DistHooks, "supports_pipeline") + @sizeOf(@FieldType(DistHooks, "supports_pipeline"));
    try std.testing.expectEqual(old_size, @offsetOf(DistHooks, "rank_bytes"));
    var d: DistHooks = .{ .plan = undefined, .serve = undefined };
    try std.testing.expect(d.rankBytes() == null);
    d.rank_bytes = &T.bill;
    d.size = old_size;
    try std.testing.expect(d.rankBytes() == null);
    d.size += @sizeOf(@FieldType(DistHooks, "rank_bytes")) - 1;
    try std.testing.expect(d.rankBytes() == null);
    d.size += 1;
    try std.testing.expect(d.rankBytes() == &T.bill);
}

pub const Mode = enum(u8) { prefill, decode, verify, batched_rows };
pub const Logits = enum(u8) { last_row, all_rows, none };

/// One forward. `tokens` holds `rows` tokens per slot, slot after slot; `slots`, `positions` and `caches` hold one
/// entry per slot (its id, its first position, its KV cache).
pub const Forward = extern struct {
    size: u32 = @sizeOf(Forward),
    mode: Mode,
    logits: Logits = .last_row,
    want_hidden: bool = false,
    rows: u32,
    tokens: Span(u32),
    /// With `tensor_batched`, every rank gets the same ordered generations, including on interleaved singleton forwards.
    /// In `batched_rows` decode, `rows` is one. Process `tokens[i]` at `positions[i]` with `caches[i]` for `slots[i]`.
    /// Positions can differ. Keep that order through every collective and output row. Only rank zero samples.
    slots: Span(u32) = .{},
    positions: Span(u32) = .{},
    caches: Span(Handle) = .{},
    /// Layers whose hidden rows the forward publishes (DFlash); filled into `ForwardOut.captured`.
    capture_layers: Span(u32) = .{},
    /// Media rows `[1, n, hidden]` to splice at the placeholder ids (`Parsed.placeholder_ids`) in token order, from row
    /// `media_offset` on (a chunked prefill resumes there).
    media: Array = .{},
    media_offset: u32 = 0,
    /// A chunk's M-RoPE cos and sin stacked `[2, 1, 1, rows, rope_dims]`, or null for 1-D positions with the slot's delta.
    /// A trunk taking whole-prompt axes accepts contiguous host-readable int32 `[3, rows]` values in `[0, rows)` at
    /// offset zero (prefill only, release before reuse with `release_slot`).
    mrope: Array = .{},
    /// How the forward reads and writes `caches`; null = a forward that keeps no state (an encoder).
    cache_ops: ?*const CacheOps = null,
    /// The token ids as a device array `[slots, rows]` (a still-lazy sampled token); when set, `tokens` is empty.
    ids: Array = .{},
    /// A wide forward evaluates its residual after every this many layers and after the last (0 = never): the
    /// engine's bound on a prompt chunk's transient memory.
    eval_every: u32 = 0,
    /// An MTP head's input: the trunk's hidden rows `[1, rows, hidden]` beside its token rows.
    hidden_in: Array = .{},
    /// The engine reads nothing off the result before the next `forward_settle`: a host-side input the forward
    /// needs (an n-gram lookup of a still-lazy token) may be deferred to it rather than synced inside the forward.
    defer_host: bool = false,
    /// A padded encoder batch's additive key mask `[slots, rows]` (0 = a real token, a large negative = padding);
    /// empty = none. An encoder batch (`cache_ops` null) carries one `positions` entry per sequence.
    key_mask: Array = .{},
    /// An MTP head forward's head (`SpecFacts.mtp_heads`): its history is layer `head` of `caches[0]`. A history
    /// append (`.none` without `want_hidden`) appends to every head.
    head: u32 = 0,
    /// A DFlash drafter is bound: projections and attention read the row-exact kernels wherever the model's weights
    /// fit them, so a verify row reproduces serial decode bit for bit (`Caps.exact_drafted`).
    row_exact: bool = false,
    /// An engine unit computing a prompt chunk's projections beside the GPU (`Caps.ane_prefill`); null = none.
    offload: ?*const Offload = null,
    /// A verify whose rows form a draft tree (`Caps.spec_tree`); null `table` = a chain.
    tree: Tree = .{},
    /// A verify hands the residual built so far to the GPU every this many layers (0 = never), so the GPU runs while
    /// the rest of the graph is built.
    pipeline_every: u32 = 0,
    /// An additive attention mask `[1, 1, rows, rows]` over a prompt forwarded whole from position 0 (finite: a
    /// left-padded prompt's pads masked, or d1's set attention, not causal), summed into every layer's scores, or the
    /// full-attention layers' only (`mask_add_global_only`) (`Caps.prefill_mask`); empty = none.
    mask_add: Array = .{},
    /// A native drafter's round (`NativeDrafter.step`): the most drafts it may keep, the tokens still allowed less one.
    accept_cap: u32 = 0,
    /// The sampler's suppress mask `[vocab]` (true = never drawn), which a round's greedy accept applies; empty = none.
    suppress_mask: Array = .{},
    /// Input rows `[slots, rows, hidden]` in place of the ids' embedding (a spoken frame's `SpeechHooks.frame_rows`);
    /// empty = embed the ids.
    embeds: Array = .{},
    /// A prompt forward's live progress: a model that chunks the prompt itself (`Caps.whole_prompt_prefill`) stores
    /// the rows it has forwarded so far here (`@atomicStore`, monotonic) after each chunk; null = nobody is watching.
    progress: ?*u64 = null,
    /// Directional ablation for this forward's slots (`Caps.ablation`); null = none, the forward unchanged.
    ablation: ?*const Ablation = null,
    /// A prompt forward the engine does not chunk: a whole-prompt prefill (`Caps.whole_prompt_prefill`), or a hybrid's
    /// restored tail inside the snapshot backoff. The absolute positions where the engine's chunk loop would end its
    /// spans, ascending, the last `positions[0] + rows`; empty = the model chunks as it likes. Read it only when `size`
    /// reaches it: an older host's `Forward` ends before it.
    prompt_spans: Span(u64) = .{},
    /// The absolute positions after which the engine files recurrent-state checkpoints for its prefix cache, ascending,
    /// each one of `prompt_spans` (`CacheOps.checkpoint`); empty = none wanted. Read it only when `size` reaches it.
    ssm_checkpoints: Span(u64) = .{},
    /// The engine's prompt forwarding, whatever `mode` says: the split prefill's final-token span is one row and so
    /// arrives as `Mode.decode`. False on decode steps and verify blocks. Read it only when `size` reaches it: an older
    /// host's `Forward` ends before it.
    prefill: bool = false,
    /// A native drafter's round (`NativeDrafter.step`, `verify`): the request's stop ids. A round that commits one
    /// leaves the state past what the request commits, which the prefix cache cannot restore: `step` verifies none,
    /// and a block `verify` drew (`draft_probs`) ends on its stop, which the engine tests and never asks `finish` to
    /// keep. Read it only when `size` reaches it.
    stop_ids: Span(u32) = .{},
    /// A native drafter's round: the drafts to verify after `t1` (a copy of the context), in place of the drafter's.
    /// Empty = the drafter drafts. Read it only when `size` reaches it.
    draft_ids: Span(u32) = .{},
    /// A sampled native round (`NativeDrafter.verify`): the drafter draws its drafts from its own law at this
    /// temperature, keyed by `draft_seed`, and returns that law (`ForwardOut.draft_probs`); 0 = its argmax drafts.
    /// Read it only when `size` reaches it.
    draft_temperature: f32 = 0,
    draft_seed: u64 = 0,
    /// A request's first prompt forward: the slot (`slots`' id of an earlier request) whose sequence this one repeats for
    /// its first `adopt_len` positions, by the engine's record. State the model keeps per slot beside its caches (a
    /// native drafter's) may move to this slot, valid up to there. 0 = none. Read it only when `size` reaches it.
    adopt_slot: u32 = 0,
    adopt_len: u64 = 0,
    /// A native drafter's round: what the round costs on this machine by the drafts it verifies, in ms and timed at
    /// load (`[0]` = it drafted and verified none), for the drafter's choice of how many to verify. Empty = not timed:
    /// it verifies every draft. Read it only when `size` reaches it.
    round_ms: Span(f32) = .{},
    /// A native drafter's `step_group`: the request's sampling filter (`top_k` 0 = disabled, `top_p` 1 = off, `min_p`
    /// 0 = off). Read them only when `size` reaches them.
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    /// The request's LoRA adapter (`--lora-module` alias, hashed at launch): a plugin that loaded the launch's
    /// adapters (`sdk/weights/lora.zig` `launchFor`) installs that adapter's refs for this forward and none of the
    /// others'. 0 = the base model as loaded (`--lora` folded at load, or no adapter). Read it only when `size`
    /// reaches it.
    adapter_id: u64 = 0,
    /// A native drafter's round (`NativeDrafter.step`, `verify`, `step_group`, `verify_group`): the host settles the
    /// slot's caches after the round (`NativeDrafter`'s rows rule), so a verify may leave its rejected rows behind.
    /// Read it only when `size` reaches it: a host whose `Forward` ends before it does not settle, and a model that
    /// appends every verified row must not draft there.
    settles_round: bool = false,
    /// `mask_add` reaches the full-attention layers only; a sliding layer keeps its own causal band (d1's set
    /// attention). Read it through `maskAddGlobalOnly`: an older host's `Forward` ends before it.
    mask_add_global_only: bool = false,
    /// A whole prompt from position 0 whose full-attention layers read every row, not causally (a decision readout's
    /// bidirectional prompt); recurrent layers stay causal. Read it only when `size` reaches it. Aligned past the
    /// older struct's end: in `mask_add_global_only`'s padding an older host's `size` would already reach it.
    bidirectional: bool align(8) = false,
    /// The request named the model's `+glp` variant: steer with the GLP vector the load armed (`Caps.glp`); unset,
    /// the forward runs unsteered. Read it through `steered`: aligned past an older host's end, as `bidirectional` is.
    glp: bool align(8) = false,
    /// Cooperative cancel pointer for whole-prompt prefills (`Caps.whole_prompt_prefill`): the host sets it true
    /// when the client disconnects (`@atomicLoad(.acquire)`). Read it through `cancelFlag`: aligned past an older
    /// host's end, as `glp` is.
    cancel: ?*const u8 align(8) = null,

    pub fn maskAddGlobalOnly(f: *const Forward) bool {
        return f.size >= @offsetOf(Forward, "mask_add_global_only") + @sizeOf(bool) and f.mask_add_global_only;
    }

    pub fn steered(f: *const Forward) bool {
        return f.size >= @offsetOf(Forward, "glp") + @sizeOf(bool) and f.glp;
    }

    pub fn cancelFlag(f: *const Forward) ?*const std.atomic.Value(bool) {
        if (f.size < @offsetOf(Forward, "cancel") + @sizeOf(?*const u8)) return null;
        return if (f.cancel) |p| @ptrCast(p) else null;
    }
};

/// Directional ablation (Arditi et al. 2024): slot i's forward removes `strengths[i]` times the component along its
/// unit direction from everything it writes to the residual stream (the embedding and each sublayer's output), so
/// `y <- y - s (y . r) r`; a layered table gives each layer its own write `r` and read `q`. The arrays are the host's,
/// valid for the call.
pub const Ablation = extern struct {
    size: u32 = @sizeOf(Ablation),
    /// Unit directions `[slots, hidden]` f32, one row per `Forward.slots` entry, or `[slots, R, hidden]` as given with
    /// `rows`.
    directions: Array = .{},
    /// One per slot, in [0, 30]; 0 = that slot is not ablated.
    strengths: Span(f32) = .{},
    /// One per slot: the profile's identity with the strength folded in (equal keys ablate identically); 0 = none.
    keys: Span(u64) = .{},
    /// One per slot: 1 when it shares the unablated requests' cache. It continues plain rows, never an isolated slot's,
    /// and its own rows count as plain. Empty or 0 = isolated.
    shared: Span(u8) = .{},
    /// Layered tables: one per slot, the rows of `directions` (`[slots, R, hidden]`) it uses, row 0 the embedding and
    /// row `l + 1` layer `l`'s writes (a layer past them is not ablated); 0 = its row 0 for every write. A layered
    /// row is used as given (its norm scales that layer); empty = the `[slots, hidden]` table of unit rows.
    rows: Span(u32) = .{},
    /// With `rows`: the unit read directions, the shape of `directions`, so a write loses `s (y . q) r`.
    reads: Array = .{},
    /// One per slot: the writes it ablates (`ablation_site_*` bits); empty or 0 = every write.
    sites: Span(u8) = .{},
};

pub const ablation_site_embed: u8 = 1;
pub const ablation_site_attn: u8 = 2;
pub const ablation_site_ffn: u8 = 4;
pub const ablation_site_engram: u8 = 8;

/// The engine's calls a forward makes at a layer's projections: each returns true with new references in its outputs
/// when it computed them from input `x` (`[1, rows, hidden]`), false to leave them to the model.
pub const Offload = extern struct {
    size: u32 = @sizeOf(Offload),
    ctx: *anyopaque,
    /// The dense MLP's output.
    mlp: *const fn (ctx: *anyopaque, layer: u32, x: Array, out: *Array) callconv(.c) bool,
    /// A GatedDeltaNet layer's joined q|k|v and z projections.
    gdn_proj: *const fn (ctx: *anyopaque, layer: u32, x: Array, qkv: *Array, z: *Array) callconv(.c) bool,
};

/// Draft-tree verify rows: row w sits at its slot's position + `depth[w]`, its keys and recurrence follow its
/// ancestors. A recurrent layer leaves the round's input state and per-row prework (`StateSlot.state_in`..) for the
/// engine to replay the accepted path from.
pub const Tree = extern struct {
    /// `[6 W]` int32: each row's parent (-1 for row 0), then its conv-input sources (`gdn_decode.treeTable`).
    table: Array = .{},
    /// `[W]` int32 depths, and `[W, max_depth + 1]` int32: each row's ancestor at every depth.
    depth: Array = .{},
    path: Array = .{},
    max_depth: i32 = 0,
};

/// What a `defer_host` forward left owed (`ForwardOut.owed`), settled by `forward_settle`.
pub const Owed = enum(u8) {
    none,
    /// A host-filled input of this forward's graph: settled before anything of the forward is evaluated.
    input,
    /// Host bookkeeping off the forward's own tokens only: the engine may settle it later (with the tokens it read).
    history,
};

pub const Settle = enum(u8) { flush, discard };

// ── Cache access ──

/// One layer's keys and values as attention reads them: dense `[B, H, T, D]`, owned by the view only when `owned`
/// (`CacheOps.release` frees them), plus the stored quantized triples (borrowed) when the cache keeps them.
pub const KvView = extern struct {
    size: u32 = @sizeOf(KvView),
    k: Array = .{},
    v: Array = .{},
    owned: bool = false,
    /// The request reads the triples directly where a packed attention kernel serves the shape.
    packed_reads: bool = false,
    /// 0 = dense storage, else the quantized width of the triples below.
    bits: u8 = 0,
    group_size: u32 = 0,
    /// Axis-2 capacity of the backing KV buffers (dense or quant triples; packed kernels stride by it); 0 = unknown.
    capacity: u32 = 0,
    k_q: Array = .{},
    k_scales: Array = .{},
    k_biases: Array = .{},
    v_q: Array = .{},
    v_scales: Array = .{},
    v_biases: Array = .{},
    /// Packed reads on open draft verifies when `packed_reads` is false (auto mode below the host crossover on a
    /// plugin that declared a lower verify crossover). Read through `packedVerify`.
    packed_verify: bool = false,

    pub fn packedVerify(v: *const KvView) bool {
        if (v.packed_reads) return true;
        return v.size >= @offsetOf(KvView, "packed_verify") + @sizeOf(bool) and v.packed_verify;
    }
};

/// A recurrent layer's states: the convolution window and the scan state, and what a verify forward leaves for the
/// partial-accept rollback: the conv input behind the window (`conv_input` [B, K-1+S, C]) and the state after every
/// row (`state_seq` [S, B, Hv, Dv, Dk]); a tree verify leaves the round's input state (`state_in`) and its rows'
/// prework (`prework_k`, `prework_v`, `prework_gb`) in place of `state_seq`. Writing a null array clears a slot.
pub const StateSlot = enum(u8) { conv, ssm, conv_input, state_seq, state_in, prework_k, prework_v, prework_gb };

/// One recurrent layer's state after a checkpoint position (`CacheOps.checkpoint`): the convolution window
/// `[B, K-1, C]` and the scan state `[B, Hv, Dv, Dk]`, borrowed for the call. As an array element, this layout is
/// frozen for ABI version 1.
pub const LayerState = extern struct {
    size: u32 = @sizeOf(LayerState),
    layer: u32 = 0,
    conv: Array = .{},
    ssm: Array = .{},
};

/// The engine's calls on a slot's cache (`Handle`), handed in `Forward.cache_ops`: blocks append and read KV and
/// recurrent state through it and never see the engine's types. Every `Array` passed in stays the caller's.
pub const CacheOps = extern struct {
    size: u32 = @sizeOf(CacheOps),
    /// Rows `layer` holds, counted from position 0 (a ring counts the rows it dropped); 0 before its first append.
    len: *const fn (cache: Handle, layer: u32) callconv(.c) u64,
    /// Appends `k`/`v` `[1, H, T, D]` at `layer`, then writes the view attention reads: the newest `keep` rows, 0 = all.
    append: *const fn (cache: Handle, layer: u32, k: Array, v: Array, keep: u32, s: Stream, out: *KvView) callconv(.c) Verdict,
    /// `append` on a sliding layer whose buffer holds only its newest `ring` rows (`ring >= window`).
    append_ring: *const fn (cache: Handle, layer: u32, k: Array, v: Array, keep: u32, window: u32, ring: u32, s: Stream, out: *KvView) callconv(.c) Verdict,
    /// The rows `layer` already holds (a layer that reads another layer's KV).
    view: *const fn (cache: Handle, layer: u32, s: Stream, out: *KvView) callconv(.c) Verdict,
    /// Frees what `out` of `append`/`view` owns.
    release: *const fn (view: *KvView) callconv(.c) void,
    /// Appends row `i` of the stacked `k`/`v` `[N, H, T, D]` to `caches[i]` (batched rows).
    append_rows: *const fn (caches: [*]const Handle, n: u32, layer: u32, k: Array, v: Array, keep: u32, s: Stream) callconv(.c) Verdict,
    /// The state, borrowed; a null array before its first write.
    state: *const fn (cache: Handle, layer: u32, slot: StateSlot) callconv(.c) Array,
    /// Replaces the state with a new reference on `value`.
    set_state: *const fn (cache: Handle, layer: u32, slot: StateSlot, value: Array) callconv(.c) Verdict,
    /// Layer `layer`'s `slot` over `caches[0..n]`, stacked on the batch axis (axis 1 for `.state_seq`): a new
    /// reference the caller frees; a null array when any cache holds none yet. An engine that keeps a batch's
    /// states merged across ticks hands its group's array, with no concat.
    state_rows: *const fn (caches: [*]const Handle, n: u32, layer: u32, slot: StateSlot, s: Stream) callconv(.c) Array,
    /// Replaces layer `layer`'s `slot` of `caches[0..n]` with the rows of `value` (the engine takes its own
    /// reference). A merged group keeps `value` whole and splits a row out only when that cache is read alone or
    /// leaves the group.
    set_state_rows: *const fn (caches: [*]const Handle, n: u32, layer: u32, slot: StateSlot, value: Array, s: Stream) callconv(.c) Verdict,
    /// Each handle is an SDK `cache_ops.Slot` (`sdk/kv/cache_ops.zig`), which an in-tree model may read directly. A
    /// flag, not the table's address: every compile unit holds its own copy of the table.
    sdk_slots: bool = false,
    /// A whole-prompt prefill's checkpoint: the named layers' states after `pos` tokens, `pos` the next position of
    /// `Forward.ssm_checkpoints`. The engine files its own copies; a layer not named keeps none. Null = not served.
    checkpoint: ?*const fn (cache: Handle, pos: u64, states: Span(LayerState)) callconv(.c) Verdict = null,
    /// Appends variable-length slices of `k`/`v` `[1, H, T, D]` (`caches[i]` gets `lens[i]` rows from `starts[i]`) at
    /// `layer` (sliding ring when `ring > 0`): quantizes once across all lanes under affine KV. Null = not served.
    append_spans: ?*const fn (caches: [*]const Handle, n: u32, layer: u32, k: Array, v: Array, starts: [*]const u32, lens: [*]const u32, window: u32, ring: u32, s: Stream) callconv(.c) Verdict = null,

    pub fn sdkSlots(self: *const CacheOps) bool {
        return self.size >= @sizeOf(CacheOps) and self.sdk_slots;
    }

    /// `checkpoint`, or null from a host whose table ends before it.
    pub fn checkpointOp(self: *const CacheOps) @FieldType(CacheOps, "checkpoint") {
        return if (self.size >= @offsetOf(CacheOps, "checkpoint") + @sizeOf(@FieldType(CacheOps, "checkpoint"))) self.checkpoint else null;
    }

    /// `append_spans`, or null from a host whose table ends before it.
    pub fn appendSpansOp(self: *const CacheOps) @FieldType(CacheOps, "append_spans") {
        return if (self.size >= @offsetOf(CacheOps, "append_spans") + @sizeOf(@FieldType(CacheOps, "append_spans"))) self.append_spans else null;
    }
};

/// The most tokens a native drafter's round commits (`Round.tokens`).
pub const max_round_tokens = 32;

/// What a native drafter's round committed.
pub const Round = extern struct {
    /// Tokens committed, `t1` first: `tokens[0..n]`.
    n: u32 = 0,
    /// Drafts kept of those verified (`n - 1`).
    accepted: u32 = 0,
    /// The trunk's token after them, the next round's `t1`.
    next_token: u32 = 0,
    /// Verify rows run, `t1` included, for the engine's stats.
    rows: u32 = 0,
    /// The model's position after the round.
    position: u64 = 0,
    tokens: [max_round_tokens]u32 = @splat(0),
};

/// The forward's results: every array is a new reference the host owns. `logits` is [R, vocab] with R the number
/// of slots (`.last_row`) or of tokens (`.all_rows`).
pub const ForwardOut = extern struct {
    size: u32 = @sizeOf(ForwardOut),
    logits: Array = .{},
    hidden: Array = .{},
    /// Host-allocated, `capture_layers.len` entries.
    captured: ?[*]Array = null,
    /// What each slot of a `defer_host` forward left owed (one value for every slot of the forward).
    owed: Owed = .none,
    /// `NativeDrafter.step`'s result.
    round: Round = .{},
    /// A sampled native round's drafter law `[drafts, vocab]` f32, a row per verified draft (`Forward.draft_temperature`);
    /// null = the drafts are point masses. Read it only when `size` reaches it.
    draft_probs: Array = .{},
};

// ── Hooks ──

pub const LayerKind = enum(u8) { none, full, sliding, linear, conv, ssm };

pub const LayerCache = extern struct {
    size: u32 = @sizeOf(LayerCache),
    kind: LayerKind = .full,
    /// No rotary position on this layer.
    nope: bool = false,
    /// The layer whose KV this one reads; -1 = its own.
    kv_source: i16 = -1,
    window: u32 = 0,
    kv_heads: u32 = 0,
    k_dim: u32 = 0,
    v_dim: u32 = 0,
};

/// Snapshot metadata; `ids` is borrowed until the snapshot's `free`, and `n == ids.len`.
pub const AuxSnapshotInfo = extern struct {
    size: u32 = @sizeOf(AuxSnapshotInfo),
    n: u64 = 0,
    ids: Span(u32) = .{},
    prefix_key: u64 = 0,
    /// Tokens the snapshot's buffers hold before an append regrows them; 0 when the plugin does not say. A state
    /// restored from it and left the sole owner appends in place up to here.
    capacity: u64 = 0,
};

/// A named array reference. Export transfers the reference to the caller; import borrows it and the name.
/// As an array element, this layout is frozen for ABI version 1.
pub const AuxTensor = extern struct {
    size: u32 = @sizeOf(AuxTensor),
    name: Str = .{},
    array: Array = .{},
};

/// Caller-owned bounded storage. Names and header bytes live in the supplied buffers; each returned tensor owns
/// a new array reference. Failure releases partial references and leaves the output lengths zero.
pub const AuxExport = extern struct {
    size: u32 = @sizeOf(AuxExport),
    tensors: ?[*]AuxTensor = null,
    tensor_cap: usize = 0,
    tensor_len: usize = 0,
    names: ?[*]u8 = null,
    names_cap: usize = 0,
    names_len: usize = 0,
    header: ?[*]u8 = null,
    header_cap: usize = 0,
    header_len: usize = 0,
};

/// A plugin's opaque per-slot state beside the KV cache, under the RAM prefix cache, the SSD tier and restores.
/// Every call runs on the inference thread, except `free` at process teardown, which runs on the thread tearing the
/// model down after the inference thread has exited. A snapshot's caller owns it until `free`.
pub const AuxHooks = extern struct {
    /// The smallest table a host accepts: the required members. `import_plan_details` and `settings_key` are optional
    /// tails, absent from a table that ends before them.
    pub const min_size = @offsetOf(AuxHooks, "import_plan_details");

    size: u32 = @sizeOf(AuxHooks),
    reserve: *const fn (m: *anyopaque, slot: u32, tokens: u64) callconv(.c) Verdict,
    commit: *const fn (m: *anyopaque, slot: u32, len: u64) callconv(.c) Verdict,
    /// Transfers the slot's completed capture to the caller; a plugin that can also hands over the state where an
    /// armed prompt it never finished stopped (`describe` says where). Null means neither.
    snapshot: *const fn (m: *anyopaque, slot: u32, out: *Handle) callconv(.c) Verdict,
    /// Accepts only `pos == snap.n`; builds the replacement before installing it. The caller keeps the snapshot.
    restore_at: *const fn (m: *anyopaque, slot: u32, snap: Handle, pos: u64) callconv(.c) Verdict,
    /// A snapshot of the longest prefix of at most `len` tokens the plugin restores at (`describe` says where): a
    /// clone at `len == snap.n`, shorter where the plugin can cut its state; named `.unsupported` when it holds none.
    slice: *const fn (m: *anyopaque, snap: Handle, len: u64, out: *Handle) callconv(.c) Verdict,
    handoff: *const fn (m: *anyopaque, from_slot: u32, to_slot: u32) callconv(.c) Verdict,
    /// Releases the complete snapshot and its host allocations exactly once.
    free: *const fn (m: *anyopaque, snap: Handle) callconv(.c) void,
    /// Resident bytes, including retained buffer capacities; encoded size is a separate quantity.
    bytes: *const fn (m: *anyopaque, snap: Handle) callconv(.c) u64,
    /// Whether this loaded instance supports auxiliary caching, including its runtime configuration.
    enabled: *const fn (m: *anyopaque) callconv(.c) bool,
    /// Describes the snapshot's own boundary and identity; `ids` remains borrowed until its `free`.
    describe: *const fn (m: *anyopaque, snap: Handle, out: *AuxSnapshotInfo) callconv(.c) Verdict,
    /// Computes identity for `ids` and only the media rows belonging to that prefix.
    prefix_key: *const fn (m: *anyopaque, ids: Span(u32), media_rows: Array, out: *u64) callconv(.c) Verdict,
    /// Activates `slot`; zero `restored_at` resets it, otherwise verifies its position. Arms that slot's capture
    /// at `prompt.len - 1` only when `capture` is true; media rows are borrowed for this call.
    begin_prompt: *const fn (m: *anyopaque, slot: u32, prompt: Span(u32), media_rows: Array, restored_at: u64, capture: bool) callconv(.c) Verdict,
    /// Allocation-free validation of the complete header/inventory against the loaded instance. Reports the
    /// additional simultaneous load/construction/restore peak, including MLX copy scratch. Disk hooks may return
    /// named `.unsupported` while the instance retains its RAM snapshot capability.
    import_plan: *const fn (m: *anyopaque, header: Str, out_peak_bytes: *u64) callconv(.c) Verdict,
    /// Exports used rows, not spare capacity, into caller-owned storage; insufficient capacity is named.
    export_arrays: *const fn (m: *anyopaque, snap: Handle, out: *AuxExport) callconv(.c) Verdict,
    /// Borrows all inputs; validates every name/shape/dtype before allocating destination state. Success returns
    /// an evaluated, independent snapshot with growth headroom; failure frees partial state and leaves out null.
    import_arrays: *const fn (m: *anyopaque, ids: Span(u32), header: Str, arrays: Span(AuxTensor), out: *Handle) callconv(.c) Verdict,
    import_plan_details: ?*const fn (m: *anyopaque, header: Str, out: *AuxImportPlan) callconv(.c) Verdict = null,
    /// A hash of this loaded instance's settings that change the bytes it caches, beyond the engine's own (a numerics
    /// lever, the arm the load chose). Hosts refuse a peer's entry when it differs; null contributes nothing.
    settings_key: ?*const fn (m: *anyopaque) callconv(.c) u64 = null,
};

pub const CacheHooks = extern struct {
    size: u32 = @sizeOf(CacheHooks),
    /// Writes one entry per served layer into `out` (`cap` entries) and returns the count; null = every layer full
    /// attention at the shell's geometry.
    layout: ?*const fn (p: *const Parsed, span: ?*const LayerSpan, out: [*]LayerCache, cap: u32) callconv(.c) u32 = null,
    aux: ?*const AuxHooks = null,
    /// Module-owned conversation state (`Caps.owns_decode_state`): called before slot `slot`'s prefill with the whole
    /// prompt and its media rows (empty = none); returns the prompt tokens the slot's state already holds, from which
    /// the engine prefills and which it reports as cached. 0 = none held: the plugin has reset that state for a cold
    /// prefill. Not called for a request under a cache variant (an ablation, `+glp`, an adapter, a cache group): its
    /// forward at position 0 starts the state.
    resume_prompt: ?*const fn (m: *anyopaque, slot: u32, prompt: Span(u32), media_rows: Array) callconv(.c) u64 = null,
    /// Bytes that module-owned state holds now (the cache budget's resident figures).
    state_bytes: ?*const fn (m: *anyopaque) callconv(.c) u64 = null,
    /// Prompt length in tokens from which `--kv-attn-mode auto` engages packed KV reads on open draft verifies
    /// on this machine (`-1` = the host's default crossover). Plain decode and non-verify reads keep the host's
    /// default crossover. Called once at load on the inference thread. Null = host default. Read through
    /// `kvAttnAutoCrossover`.
    kv_attn_auto_crossover: ?*const fn (p: *const Parsed) callconv(.c) i32 = null,

    pub fn kvAttnAutoCrossover(c: *const CacheHooks, p: *const Parsed) ?usize {
        if (c.size < @offsetOf(CacheHooks, "kv_attn_auto_crossover") + @sizeOf(@FieldType(CacheHooks, "kv_attn_auto_crossover"))) return null;
        const f = c.kv_attn_auto_crossover orelse return null;
        const v = f(p);
        return if (v < 0) null else @intCast(v);
    }
};

/// An MTP head's calls. `forward` takes the head's token rows (`ids` or `tokens`), the trunk's hidden rows in
/// `hidden_in`, the head's own cache in `caches[0]` (through `cache_ops`) at `positions[0]`, and writes the head's
/// normed output for the LAST row (`[1, 1, hidden]`, the vector the trunk's head reads) to `out.hidden`; the engine
/// projects it. `logits = .last_row`: the engine reads that row (leading rows may append K/V only); `.none` with
/// `want_hidden`: every row runs, the last one's output is read; `.none` without it: history only (K/V, no output).
pub const HeadHooks = extern struct {
    size: u32 = @sizeOf(HeadHooks),
    load: *const fn (m: *anyopaque, ctx: *const LoadCtx) callconv(.c) Verdict,
    activate: *const fn (m: *anyopaque, slot: u32) callconv(.c) Verdict,
    release: *const fn (m: *anyopaque, slot: u32) callconv(.c) void,
    forward: *const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict,
    truncate: *const fn (m: *anyopaque, slot: u32, len: u64) callconv(.c) void,
    adopt: *const fn (m: *anyopaque, slot: u32, snap: Handle) callconv(.c) Verdict,
    mark: *const fn (m: *anyopaque, slot: u32) callconv(.c) void,
    draft_select: *const fn (m: *anyopaque, logits: Array, out: *Array) callconv(.c) Verdict,
    shortlist: ?*const fn (m: *anyopaque, hidden: Array, k: u32, out: *Array) callconv(.c) Verdict = null,
    rerank: ?*const fn (m: *anyopaque, hidden: Array, shortlist: Array, out: *Array) callconv(.c) Verdict = null,
    bill: *const fn (p: *const Parsed) callconv(.c) u64,
    /// One draft step for several requests as the rows of one head forward: row k of `ids` `[n, 1]` and of
    /// `hidden_in` `[1, n, hidden]` runs at `positions[k]` over `caches[k]`; `out.hidden` = the normed rows
    /// `[1, n, hidden]`. Null = the engine drafts each request alone.
    forward_lanes: ?*const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict = null,
    /// The head's half of the engine's measured cost fingerprint: `bits << 16 | group` when the loaded head is the
    /// measured dense layout (bf16 fc `[2H, H]` and norms, every projection affine at that one width); 0 = none.
    cost_fingerprint: ?*const fn (m: *anyopaque) callconv(.c) u32 = null,
};

/// A drafter the model carries in its own forward (DSpark); stages and block are `SpecFacts`.
/// The rows rule, on the engine's caches (`Forward.caches`), for each slot of a round: a round that starts at `p0` and
/// commits `n` tokens (`step`, `step_group`: `out.round.n`; `finish`, `finish_group`: `1 + accepted`) reports
/// `position == p0 + n`. Every cache layer that held `p0` rows when the round began must hold at least that many after
/// it; the host then drops the rows past it (a verify's rejected drafts) and moves its position to it. A model may
/// append every verified row or only the kept ones, never fewer. It rewinds only its own state (recurrent state,
/// histories, the drafter's source row). A round that breaks the rule fails the request.
/// A slot's rounds can resume after plain steps, batched ones too: the drafter's own state may then end before
/// `f.positions[0]`. That is no error: the model never drafts from such rows, it starts that state anew.
pub const NativeDrafter = extern struct {
    size: u32 = @sizeOf(NativeDrafter),
    /// One greedy round on the model's own state: `f.tokens` is the committed token `t1` (not yet in the state, which
    /// stands at `f.positions[0]`), `f.accept_cap` the most drafts to keep. The model drafts, verifies, keeps the
    /// drafts its own argmax agrees with (under `f.suppress_mask`), rewinds its state to them and writes `out.round`.
    step: *const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict,
    /// The first half of a round the engine accepts itself (a sampled request): the model drafts from `t1` and verifies
    /// the block, leaving the verify open. A `verify` while one is open discards the open one. `out.round.tokens[0..n]` are the verified rows' ids (`t1` first) and
    /// `out.logits` their logits `[n, vocab]` (f32). Needs `finish`.
    verify: ?*const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict = null,
    /// The second half: keeps `t1` and the first `accepted` drafts of the open verify, rewinds the state to them and
    /// writes the model's position into `out.round.position`.
    finish: ?*const fn (m: *anyopaque, accepted: u32, out: *ForwardOut) callconv(.c) Verdict = null,
    /// Whether this load drafts: a load may leave its drafter out (a GPU it loses on), and then the model has no
    /// stages. Null = always. Read it only when `size` reaches it.
    active: ?*const fn (m: *anyopaque) callconv(.c) bool = null,
    /// `verify` for `n` requests at once, one slot each (`fs[k]` is the one-slot `Forward` `verify` takes, `outs[k]` its
    /// out): their blocks are read as the rows of one forward and stay open together until `finish_group`. Null = one
    /// open verify at a time.
    verify_group: ?*const fn (m: *anyopaque, fs: [*]const Forward, outs: [*]ForwardOut, n: u32) callconv(.c) Verdict = null,
    /// `finish` for the group `verify_group` left open: `accepted[k]` drafts kept of the request of slot `slots[k]`, in
    /// the order the verify took them; `outs[k].round.position` the model's position after its round.
    finish_group: ?*const fn (m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]ForwardOut, n: u32) callconv(.c) Verdict = null,
    /// The most slots whose rounds verify as one forward to the benefit of each on this GPU (where more slots decode, they
    /// decode plain in the batched group). Null = no limit past the plugin's own.
    group_width: ?*const fn (m: *anyopaque) callconv(.c) u32 = null,
    /// One complete round (draft, verify, accept and commit) for `n` requests at once, greedy or sampled (each lane
    /// reads its own sampling params and seed from `fs[k]`), writing each lane's committed block into `outs[k].round`.
    /// Null = use `step` / `verify_group` + `finish_group`. Read only when `size` reaches it.
    step_group: ?*const fn (m: *anyopaque, fs: [*]const Forward, outs: [*]ForwardOut, n: u32) callconv(.c) Verdict = null,
    /// The model drafts every round: the engine gives it no round policy. Each round runs the drafter's block (cut to
    /// the token budget), with no plain ticks and no ladder (`Forward.round_ms` is empty). The load's timing request
    /// times no rounds for it, so the model's ladder stays unmeasured. Its requests never
    /// join a group round of several slots (`verify_group`, or `step_group` with `n` above 1): each runs its own round
    /// every tick. False = the rounds the load's ladder prices. Read it only when `size` reaches it.
    every_round: bool = false,
    /// The typical acceptance (`--mtp-typical`'s rule, LOSSY) a sampled round takes when the request, its model's settings
    /// and the launch set none: writes the pair (`delta`, `eps`) and answers true; false = the exact rule. A plugin answers
    /// true only under a lossy setting of its own. Null = exact. Read it only when `size` reaches it.
    default_typical: ?*const fn (m: *anyopaque, delta: *f32, eps: *f32) callconv(.c) bool = null,
};

/// A model that sizes and cuts its own prompt passes (`ModelTable.passes`) in place of the engine's chunk ladder and its
/// cap. The engine then bills every pass with the model's `Bill.prefill_bytes`, which such a model must set.
pub const PassHooks = extern struct {
    size: u32 = @sizeOf(PassHooks),
    /// At load: the widest prompt pass whose working set (`Bill.prefill_bytes` at that width) fits `budget` bytes, the
    /// share the engine sizes a chunk against, for a context of `context` tokens. `explicit` is the launch's
    /// `--prefill-chunk` (0 = none), `ladder` the chunk the engine's ladder pinned. 0 = no passes of its own on this load:
    /// the ladder's chunk stands.
    widest: *const fn (p: *const Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32,
    /// The chunk a prompt of `rows` rows runs at under the pinned pass `widest`; 0 = the engine's chunk.
    chunk: *const fn (p: *const Parsed, rows: u64, widest: u32) callconv(.c) u32,
};

/// A trunk tensor a drafter reads beside the trunk's forward.
pub const TrunkWeight = enum(u8) { embed, head };

pub const SpecHooks = extern struct {
    size: u32 = @sizeOf(SpecHooks),
    head: ?*const HeadHooks = null,
    /// The trunk's embedding table or LM head as loaded (borrowed until `unload`; a tied head is the table), for
    /// drafters that read them (DFlash, the Gemma assistant, MTP heads). Null = the model serves no drafter.
    trunk_weight: ?*const fn (m: *anyopaque, which: TrunkWeight, out: *quant.Weight) callconv(.c) Verdict = null,
    native_drafter: ?*const NativeDrafter = null,
    /// Writes the verify widths to warm into `out` (`cap` entries); returns the count.
    warmup_shapes: ?*const fn (p: *const Parsed, out: [*]u32, cap: u32) callconv(.c) u32 = null,
    /// Once a drafter binds, re-orders the trunk's projections in place for row-exact lane `lane` (the bases'
    /// `row_exact.Lane`), the GPU synchronized; the model releases them at `unload`.
    tile_lanes: ?*const fn (m: *anyopaque, lane: u32) callconv(.c) Verdict = null,
};

pub const MediaKind = enum(u8) { image, video, audio };

/// One request's media item as the host decoded it: RGB8 frames (an image is one frame) or mono f32 samples.
pub const MediaInput = extern struct {
    size: u32 = @sizeOf(MediaInput),
    kind: MediaKind = .image,
    /// Packed RGB8, `frames` frames of `width x height`, frame after frame.
    rgb: Span(u8) = .{},
    width: u32 = 0,
    height: u32 = 0,
    frames: u32 = 0,
    /// The rate a video's frames were sampled at; 0 = the client did not say.
    fps: f32 = 0,
    samples: Span(f32) = .{},
    sample_rate: u32 = 0,
    /// An image with transparency as decoded, RGBA8 with straight alpha (`rgb` is it composited onto white); empty for
    /// an opaque image. A processor that composites onto its own background reads it (check `size` first).
    rgba: Span(u8) = .{},
};

/// One prepared media item: its pixels (or samples) as a new reference the host owns, and its row plan.
pub const MediaItem = extern struct {
    size: u32 = @sizeOf(MediaItem),
    kind: MediaKind = .image,
    /// Rows the item adds to the prompt.
    rows: u32 = 0,
    /// Grid in patches: time, height, width.
    grid: [3]u32 = .{ 0, 0, 0 },
    /// Encoder calls the item takes (crops plus a thumbnail); 1 = a single pass.
    tiles: u32 = 1,
    pixels: Array = .{},
    /// The pixels as host memory instead of `pixels` (one or the other): float32 little-endian, `grid[1] * grid[2]`
    /// rows of equal width. Plugin-owned until the host has copied them into the array the tower reads and called
    /// `free`, once.
    bytes: Span(u8) = .{},
    free: ?*const fn (item: *MediaItem) callconv(.c) void = null,
    /// A video's frame rate as prepared and its frames before any padding (its run's timestamps); 0 elsewhere.
    fps: f32 = 0,
    frames: u32 = 0,
};

/// The model's tokenizer, for text inside a placeholder run (a video's timestamps): writes `text`'s ids into `out`
/// (`cap` entries) and returns their count.
pub const TextTokens = extern struct {
    ctx: ?*anyopaque,
    encode: *const fn (ctx: ?*anyopaque, text: Str, out: [*]u32, cap: u32) callconv(.c) u32,
};

/// Every hook runs on the inference thread, `tower` in the same encode as the `prepare` that made its item.
pub const MediaHooks = extern struct {
    size: u32 = @sizeOf(MediaHooks),
    /// The tower forward: the item's rows `[rows, hidden]` (or `[1, rows, hidden]`).
    tower: *const fn (m: *anyopaque, item: *const MediaItem, out: *Array) callconv(.c) Verdict,
    /// Resizes and lays out one decoded input as the model's processor does, within `budget` pixels a frame.
    prepare: *const fn (p: *const Parsed, in: *const MediaInput, budget: u64, out: *MediaItem) callconv(.c) Verdict,
    /// Writes the token run replacing the item's one placeholder into `out` (`cap` entries); returns its length,
    /// 0 when it does not fit. Null: `rows` of the kind's placeholder id.
    placeholder_rows: ?*const fn (p: *const Parsed, item: *const MediaItem, tok: *const TextTokens, out: [*]u32, cap: u32) callconv(.c) u32 = null,
    /// The M-RoPE table over the expanded prompt `ids`.
    positions: ?*const fn (p: *const Parsed, ids: Span(u32), items: Span(MediaItem), out: *Array) callconv(.c) Verdict = null,
    video_prune: ?*const fn (m: *anyopaque, item: *const MediaItem, rows: Array, out: *Array) callconv(.c) Verdict = null,
    /// Times a transcript over its clip (16 kHz mono f32 `pcm`): `units` are its words in spoken order (a `<spk:N>` turn
    /// tag is a unit of its own); `activity` is the clip's `[frames][speakers]` 10 ms speaker probabilities (empty = no
    /// speaker information). Writes 3 values per unit into `out`, plugin-owned until the next call: a start and an end in
    /// ms from the clip's start, and the speaker's column (`u32` max = none). An optional tail after all triples holds
    /// one acoustic confidence per unit in thousandths (0..1000).
    word_times: ?*const fn (m: *anyopaque, pcm: Span(f32), units: Span(Str), activity: Span(f32), speakers: u32, out: *Span(u32)) callconv(.c) Verdict = null,
    /// Speaker activity over the clip: `speakers` and f32 probabilities [frames][speakers], one row per 10 ms into `out`
    /// (plugin-owned until the next call).
    diarize: ?*const fn (m: *anyopaque, pcm: Span(f32), speakers: *u32, out: *Span(f32)) callconv(.c) Verdict = null,
};

/// How one frame samples (`SpeechFacts` holds the defaults). `order` empty = MaskGIT reveals codebooks in a random
/// order drawn from `key`; else the codebook permutation it reveals in.
pub const SpeechSampling = extern struct {
    size: u32 = @sizeOf(SpeechSampling),
    temperature: f32 = 1.0,
    top_k: u32 = 0,
    repetition_penalty: f32 = 1.0,
    key: u64 = 0,
    order: Span(u32) = .{},
};

/// Independent inputs and caller-owned code buffer for one speaker.
pub const SpeechFrame = extern struct {
    size: u32 = @sizeOf(SpeechFrame),
    hidden: Array,
    how: SpeechSampling,
    history: Span(u32),
    out: [*]u32,
};

/// Speech output (`Parsed.speech`); every hook runs on the inference thread.
pub const SpeechHooks = extern struct {
    size: u32 = @sizeOf(SpeechHooks),
    /// One frame's `codebooks` codes into `out` from the trunk's final-normed last row `hidden` `[1, hidden]`;
    /// `history` = earlier frames' codes, frame after frame, for the penalty. A frame holding `eos_code` is all of it.
    frame: *const fn (m: *anyopaque, hidden: Array, how: *const SpeechSampling, history: Span(u32), out: [*]u32) callconv(.c) Verdict,
    /// The input rows `[1, frames, hidden]` of whole frames of `codes` (`Forward.embeds`, a replayed turn's media).
    frame_rows: *const fn (m: *anyopaque, codes: Span(u32), out: *Array) callconv(.c) Verdict,
    /// A streaming decode of frames into samples: `push` appends whole frames and writes the samples now final into
    /// `out` (`cap` at least `frame_samples` per frame pushed, plus one frame), `finish` true also the tail.
    codec_open: *const fn (m: *anyopaque, out: *Handle) callconv(.c) Verdict,
    codec_push: *const fn (m: *anyopaque, h: Handle, codes: Span(u32), finish: bool, out: [*]f32, cap: usize, len: *usize) callconv(.c) Verdict,
    codec_close: *const fn (m: *anyopaque, h: Handle) callconv(.c) void,
    /// Like frame for up to max_frames speakers on this model, one row per speaker.
    frames: ?*const fn (m: *anyopaque, rows: Span(SpeechFrame)) callconv(.c) Verdict = null,

    pub const min_size = @offsetOf(SpeechHooks, "frames");
    pub const max_frames = 8;

    pub fn framesOf(h: *const SpeechHooks) @FieldType(SpeechHooks, "frames") {
        return if (h.size >= @sizeOf(SpeechHooks)) h.frames else null;
    }
};

pub const EmbedHooks = extern struct {
    size: u32 = @sizeOf(EmbedHooks),
    /// The projection head over pooled rows; pooling itself is `EmbedFacts.pooling`.
    project: ?*const fn (m: *anyopaque, pooled: Array, out: *Array) callconv(.c) Verdict = null,
};

/// Collective operations handed to a `ModelTable.dist` plugin loaded on a `--dist tensor` group (`LoadCtx.dist`).
/// The pointers inside remain valid until `ModelTable.unload` returns; plugins may copy this struct by value.
pub const DistOps = extern struct {
    size: u32 = @sizeOf(DistOps),
    ctx: ?*anyopaque = null,
    rank: u32 = 0,
    world_size: u32 = 1,
    /// Elementwise sum of `x` across every rank in the group; returns a new owned `Array` reference in `out`.
    all_sum: *const fn (ctx: ?*anyopaque, x: Array, out: *Array) callconv(.c) Verdict,
    /// Concatenates every rank's `x` on axis 0 in rank order; returns a new owned `Array` reference in `out`.
    all_gather: *const fn (ctx: ?*anyopaque, x: Array, out: *Array) callconv(.c) Verdict,
    /// Calls produce twice in row order, starting each sum immediately. On success out receives two owned
    /// references on stream. The producer lends each partial until the call returns.
    prefill_halves: ?*const fn (d: *const DistOps, stream: Stream, rows: u32, ctx: *anyopaque, produce: Producer, out: [*]Array) callconv(.c) Verdict = null,

    pub const Producer = *const fn (ctx: *anyopaque, lo: u32, hi: u32, partial: *Array) callconv(.c) Verdict;

    /// A table copied from an older host ends after all_gather.
    pub fn copy(d: *const DistOps) DistOps {
        if (d.size >= @sizeOf(DistOps)) return d.*;
        return .{ .ctx = d.ctx, .rank = d.rank, .world_size = d.world_size, .all_sum = d.all_sum, .all_gather = d.all_gather };
    }
};

/// For batched text decode under `--dist tensor`, supply `ModelTable.dist`, return true from `supports_tensor` for
/// the group size and set both `Caps.batches_decode` and `Caps.tensor_batched` on every rank. Streamed weights stay
/// single-flight. For plugin-owned decode state also declare `Caps.slot_state` and implement `ModelTable.release_slot`.
///
/// Rank zero admits up to `--max-concurrent` requests (one with `--no-batched-decode`). Each starts at position zero
/// unless every rank restored its prompt.
/// The host calls `ModelTable.forward` on every rank with the same mode, tokens, slots and positions. It can switch
/// between singletons and batches. Follow `Forward.slots` order and use `LoadCtx.dist` for matching collectives.
/// Return logits or a hidden result that depends on the last collective so the host can evaluate it before the next
/// step. This protocol covers plain text prefill and decode, and the draft rounds below. `resume_prompt` stays off.
///
/// Tensor ranks can cache complete text prompts in RAM when every rank sets `Caps.owns_decode_state` and
/// `Caps.prefix_cache`, provides `release_slot` and enables `CacheHooks.aux`, with or without `Caps.tensor_batched`.
/// Each rank keeps its snapshot at `prompt.len - 1` across slot releases. IDs and prefix keys must agree. Hooks run
/// locally without collectives and name one slot, by the same number on every rank: the other live slots keep their
/// state. A refused restore, or a refused prompt setup after one, restarts that slot at zero on every rank.
///
/// With `Caps.tensor_media`, a prompt step whose tokens hold `Parsed.placeholder_ids` brings `Forward.media` on every
/// rank: `[1, k, hidden]`, that step's k rows alone, with `media_offset` zero. Every other step's `media` is null.
/// `MediaHooks` run on rank zero alone. A model with M-RoPE axes (`Parsed.mrope`) is still refused media.
///
/// With `Caps.tensor_drafts` and `Caps.tensor_batched` the load's `NativeDrafter` (`SpecFacts.native_stages`) runs on every
/// rank: each gets the same `step_group`, or the same `verify_group` and then `finish_group` with the counts rank zero
/// accepted, for one request or several, and rewinds its own state. Every rank must return the same rounds, whose
/// collectives end inside `step_group` and `finish_group`; the host evaluates what a verify returns. `step_group` refuses
/// a round it does not serve with `.unsupported`, on every rank alike and before any collective. Any other failure ends the
/// group. A plugin without group hooks gets `step`, or `verify` and `finish`, while a request decodes alone, and
/// `Mode.batched_rows` beside others. The group decodes plain if a rank has no drafter, other stages, another block, other
/// hooks or another `group_width`.
pub const DistHooks = extern struct {
    /// The smallest table the loader admits: `size`, `plan`, and `serve`. Trailing capability predicates
    /// (`supports_tensor`, `supports_pipeline`) default to false / true respectively on older structs.
    pub const min_size: u32 = @offsetOf(DistHooks, "serve") + @sizeOf(@FieldType(DistHooks, "serve"));

    size: u32 = @sizeOf(DistHooks),
    /// Optional plugin-side split advisory into `out`; the host currently partitions by free memory (`chooseSplits`).
    plan: *const fn (p: *const Parsed, hosts: u32, out: [*]LayerSpan, cap: u32) callconv(.c) u32,
    /// This machine's part of a pipeline forward.
    serve: *const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict,
    /// Whether this parsed model can be tensor-sharded across `hosts` ranks (every sharded dim divides evenly).
    /// Null = pipeline-only plugin. Read through `supportsTensor`.
    supports_tensor: ?*const fn (p: *const Parsed, hosts: u32) callconv(.c) bool = null,
    /// Whether this parsed model supports pipeline parallelism across `hosts` ranks.
    /// Null or absent on older structs = true (legacy pipeline plugins). Read through `supportsPipeline`.
    supports_pipeline: ?*const fn (p: *const Parsed, hosts: u32) callconv(.c) bool = null,
    /// Weight bytes tensor rank `rank` of `size` holds after its load, without KV and transients, read from the pack at
    /// `model_dir`; `settings_json` is what this rank's load gets as `LoadCtx.settings_json`. Null = the host bills its
    /// share of the whole pack. Read through `rankBytes`.
    rank_bytes: ?*const fn (p: *const Parsed, model_dir: Str, settings_json: Str, rank: u32, size: u32, out: *u64) callconv(.c) Verdict = null,

    pub fn rankBytes(d: *const DistHooks) @FieldType(DistHooks, "rank_bytes") {
        if (d.size < @offsetOf(DistHooks, "rank_bytes") + @sizeOf(@FieldType(DistHooks, "rank_bytes"))) return null;
        return d.rank_bytes;
    }

    pub fn supportsTensor(d: *const DistHooks, p: *const Parsed, hosts: u32) bool {
        if (d.size < @offsetOf(DistHooks, "supports_tensor") + @sizeOf(?*const fn (*const Parsed, u32) callconv(.c) bool)) return false;
        const f = d.supports_tensor orelse return false;
        return f(p, hosts);
    }

    pub fn supportsPipeline(d: *const DistHooks, p: *const Parsed, hosts: u32) bool {
        if (d.size < @offsetOf(DistHooks, "supports_pipeline") + @sizeOf(?*const fn (*const Parsed, u32) callconv(.c) bool)) return true;
        const f = d.supports_pipeline orelse return true;
        return f(p, hosts);
    }
};

/// A layer projection the engine reads beside the forward (`WeightHooks.layer_weight`).
pub const LayerWeight = enum(u8) { mlp_gate, mlp_up, mlp_down, gdn_qkv, gdn_z };

pub const WeightHooks = extern struct {
    size: u32 = @sizeOf(WeightHooks),
    /// After the weights load: folds, narrows, residents.
    transform: ?*const fn (m: *anyopaque) callconv(.c) Verdict = null,
    /// Whether the loader keeps tensor `key` (null keeps all). A plugin that reads its own weights may return false for every key.
    keep_key: ?*const fn (p: *const Parsed, key: Str) callconv(.c) bool = null,
    /// Layer `layer`'s projection `which` as loaded (borrowed until `unload`); refused where the layer has none.
    layer_weight: ?*const fn (m: *anyopaque, layer: u32, which: LayerWeight, out: *quant.Weight) callconv(.c) Verdict = null,
    /// The bytes a load of the pack at `model_dir` holds resident, from `shards` (the safetensors bytes its index
    /// names) and the load's `settings_json` (`LoadCtx.settings_json`); null = `shards`.
    resident_bytes: ?*const fn (p: *const Parsed, model_dir: Str, settings_json: Str, shards: u64, out: *u64) callconv(.c) Verdict = null,
};

// ── The table ──

/// A model plugin's table, exported as `exportName(name, version)`. `claims` and `parse` never reach MLX.
pub const ModelTable = extern struct {
    size: u32 = @sizeOf(ModelTable),
    version: u32 = version,
    name: Str,
    claims: *const fn (model_type: Str, config_json: Str, dir: *const PackDir) callconv(.c) Claim,
    /// `stub`: discovery's parse (no sidecar beyond what the shell needs). A refusal leaves nothing to free.
    parse: *const fn (dir: *const PackDir, config_json: Str, settings_json: Str, span: ?*const LayerSpan, stub: bool, out: *Parsed) callconv(.c) Verdict,
    /// Frees what `parse` allocated (`Parsed.private` and the text it points at).
    free_parsed: *const fn (p: *Parsed) callconv(.c) void,
    bill: *const fn (p: *const Parsed, shape: *const Shape, out: *Bill) callconv(.c) void,
    load: *const fn (ctx: *const LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque,
    unload: *const fn (m: *anyopaque) callconv(.c) void,
    /// A mode the model does not declare is refused `unsupported`.
    forward: *const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict,
    /// Settles what `slots` were left owed: `.flush` reads the tokens off the device once for every slot, or takes
    /// `tokens` (one slot's rows, already read); `.discard` drops it (the forward is abandoned).
    /// `tokens` by pointer: a trailing by-value span past the argument registers miscompiles on x86_64 (LLVM byval).
    forward_settle: ?*const fn (m: *anyopaque, slots: Span(u32), how: Settle, tokens: *const Span(u32)) callconv(.c) Verdict = null,
    /// A slot id the engine handed in `Forward.slots` is gone: per-slot state the plugin keeps for it is freed.
    /// With `tensor_batched` the host owns a separate KV and recurrent cache per live generation on each rank.
    /// Key additional state by generation. The host calls this hook on every participating rank at completion or
    /// cancellation, before reusing capacity for a new generation.
    release_slot: ?*const fn (m: *anyopaque, slot: u32) callconv(.c) void = null,
    /// Engine code is about to drive the model's module directly for `slot` (a native draft round,
    /// `Caps.slot_state`): its state becomes the module's current one.
    activate_slot: ?*const fn (m: *anyopaque, slot: u32) callconv(.c) Verdict = null,
    cache: *const CacheHooks,
    spec: ?*const SpecHooks = null,
    media: ?*const MediaHooks = null,
    embed: ?*const EmbedHooks = null,
    dist: ?*const DistHooks = null,
    weights: *const WeightHooks,
    /// `slot`'s arm counters for its request's summary lines (each a full log line), in memory the plugin owns until
    /// the next call on `m`; the counters reset.
    meters: ?*const fn (m: *anyopaque, slot: u32, out: *Str) callconv(.c) void = null,
    speech: ?*const SpeechHooks = null,
    /// The model sizes and cuts its own prompt passes; null = the engine's chunk ladder. Read it only when `size` reaches
    /// it (`passHooks`).
    passes: ?*const PassHooks = null,

    /// The load's own warm-up has run and the model serves requests from now on: work the plugin does only while it
    /// warms stops here. Once per load, on the inference thread, after the load's own requests (`--warmup-full`) and
    /// before the first one it serves. Read it through `readyOf`.
    ready: ?*const fn (m: *anyopaque) callconv(.c) void = null,

    /// Several slots' prompt spans as one call (`Caps.batches_prefill`, the engine's batched prefill): `fs[k]` is slot
    /// k's forward exactly as a single-slot prefill would carry it, and `outs[k]` receives its result (logits and hidden
    /// rows over that slot's span). Every `fs[k]` names one slot and one position. The plugin may run them as one
    /// batched trunk; it writes every `outs[k]`. Null = the plugin prefills one slot at a time.
    /// One call can mix row kinds: a 1-token span rides as a single `.decode` row among
    /// `.prefill` rows, and rows may carry different `adapter_id`s.
    forward_group: ?*const fn (m: *anyopaque, fs: [*]const Forward, outs: [*]ForwardOut, n: u32) callconv(.c) Verdict = null,

    /// After the load: the bytes this model holds fewer than its pack's shards (a compacted bank, a dropped tensor).
    /// The engine sizes the chunk and the context from the shards less this, where it would floor at all of them.
    /// Null = none. Read it through `shedOf`.
    shed_bytes: ?*const fn (m: *anyopaque) callconv(.c) u64 = null,

    /// `passes`, or null from a plugin whose table ends before it.
    pub fn passHooks(t: *const ModelTable) ?*const PassHooks {
        if (t.size < @offsetOf(ModelTable, "passes") + @sizeOf(?*const PassHooks)) return null;
        const h = t.passes orelse return null;
        return if (h.size >= @sizeOf(PassHooks)) h else null;
    }

    /// `ready`, null on a table whose `size` ends before it.
    pub fn readyOf(t: *const ModelTable) ?*const fn (m: *anyopaque) callconv(.c) void {
        if (t.size < @offsetOf(ModelTable, "ready") + @sizeOf(@FieldType(ModelTable, "ready"))) return null;
        return t.ready;
    }

    /// `forward_group`, null on a table whose `size` ends before it.
    pub fn forwardGroupOf(t: *const ModelTable) @FieldType(ModelTable, "forward_group") {
        if (t.size < @offsetOf(ModelTable, "forward_group") + @sizeOf(@FieldType(ModelTable, "forward_group"))) return null;
        return t.forward_group;
    }

    /// `shed_bytes`, null on a table whose `size` ends before it.
    pub fn shedOf(t: *const ModelTable) @FieldType(ModelTable, "shed_bytes") {
        if (t.size < @offsetOf(ModelTable, "shed_bytes") + @sizeOf(@FieldType(ModelTable, "shed_bytes"))) return null;
        return t.shed_bytes;
    }

    /// The smallest table the loader admits: one built before `ready`, which reads as absent.
    pub const min_size: u32 = @offsetOf(ModelTable, "ready");
};

/// The modes a model serves: prefill, decode and verify always; the rest as its caps declare. An encoder (`embed`)
/// serves prefill only, its result the hidden rows.
pub fn declaresMode(caps: Caps, mode: Mode) bool {
    if (caps.embed) return mode == .prefill;
    return switch (mode) {
        .prefill, .decode, .verify => true,
        .batched_rows => caps.batches_decode,
    };
}

// ── tests ──

const testing = std.testing;

test "abi plugin: caps fit one word with the generic defaults" {
    try testing.expectEqual(@as(usize, 8), @sizeOf(Caps));
    const c: Caps = .{};
    try testing.expect(c.prefix_cache and c.batch_per_slot_attn and c.batch_pads_kv and !c.batches_decode);
}

// Bar: `folds_prompt_tail` follows `lora`, `batches_prefill` follows it, and `glp` follows both, so a caps word from a
// plugin built before them reads them unset.
test "abi plugin: an older plugin's caps word ends at lora, and reads folds_prompt_tail unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "lora") + 1, @bitOffsetOf(Caps, "folds_prompt_tail"));
    try testing.expectEqual(@bitOffsetOf(Caps, "folds_prompt_tail") + 1, @bitOffsetOf(Caps, "batches_prefill"));
    try testing.expectEqual(@bitOffsetOf(Caps, "batches_prefill") + 1, @bitOffsetOf(Caps, "glp"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "folds_prompt_tail")) - 1);
    try testing.expect(older.lora and !older.folds_prompt_tail and !older.batches_prefill and !older.glp);
}

test "abi plugin: an older plugin's caps word ends at glp, and reads dflash_whole_block unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "glp") + 1, @bitOffsetOf(Caps, "dflash_whole_block"));
    try testing.expectEqual(@bitOffsetOf(Caps, "dflash_whole_block") + 1, @bitOffsetOf(Caps, "tensor_batched"));
    const previous: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "tensor_batched")) - 1);
    try testing.expect(previous.dflash_whole_block and !previous.tensor_batched);
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "dflash_whole_block")) - 1);
    try testing.expect(older.glp and !older.dflash_whole_block);
}

test "abi plugin: an older plugin's caps word ends at tensor_batched, and reads dflash_flat_verify unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "tensor_batched") + 1, @bitOffsetOf(Caps, "dflash_flat_verify"));
    try testing.expectEqual(@bitOffsetOf(Caps, "dflash_flat_verify") + 1, @bitOffsetOf(Caps, "tensor_media"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "dflash_flat_verify")) - 1);
    try testing.expect(older.tensor_batched and !older.dflash_flat_verify);
}

test "abi plugin: an older plugin's caps word ends at dflash_flat_verify, and reads tensor_media unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "tensor_media") + 1, @bitOffsetOf(Caps, "experts_stream_prefetch"));
    try testing.expectEqual(@bitOffsetOf(Caps, "experts_stream_prefetch") + 1, @bitOffsetOf(Caps, "tensor_follows_verify"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "tensor_media")) - 1);
    try testing.expect(older.dflash_flat_verify and !older.tensor_media and !older.experts_stream_prefetch);
    const pre_prefetch: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "experts_stream_prefetch")) - 1);
    try testing.expect(pre_prefetch.tensor_media and !pre_prefetch.experts_stream_prefetch);
}

test "abi plugin: an older plugin's caps word ends at experts_stream_prefetch, and reads tensor_follows_verify unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "tensor_follows_verify") + 1, @bitOffsetOf(Caps, "tensor_drafts"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "tensor_follows_verify")) - 1);
    try testing.expect(older.experts_stream_prefetch and !older.tensor_follows_verify);
}

test "abi plugin: an older plugin's caps word ends at tensor_follows_verify, and reads tensor_drafts unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "tensor_drafts") + 1, @bitOffsetOf(Caps, "ablation_layers"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "tensor_drafts")) - 1);
    try testing.expect(older.tensor_follows_verify and !older.tensor_drafts);
}

test "abi plugin: an older plugin's caps word ends at tensor_drafts, and reads ablation_layers unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "ablation_layers") + 1, @bitOffsetOf(Caps, "_"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "ablation_layers")) - 1);
    try testing.expect(older.tensor_drafts and !older.ablation_layers);
}

test "abi plugin: an older plugin's caps word ends before prompt_last_row, which it reads unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "ablation") + 1, @bitOffsetOf(Caps, "prompt_last_row"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "prompt_last_row")) - 1);
    try testing.expect(older.ablation and !older.prompt_last_row);
}

test "abi plugin: a Forward of an older size ends before bidirectional, which it reads unset" {
    // An older host's Forward ends at mask_add_global_only's padded end; the new field must lie past it.
    const older = std.mem.alignForward(usize, @offsetOf(Forward, "mask_add_global_only") + 1, @alignOf(Forward));
    try testing.expect(@offsetOf(Forward, "bidirectional") >= older);
}

test "abi plugin: a Forward of an older size ends before glp, which it reads unsteered" {
    const older = std.mem.alignForward(usize, @offsetOf(Forward, "bidirectional") + 1, @alignOf(Forward));
    try testing.expect(@offsetOf(Forward, "glp") >= older);
    var f: Forward = .{ .mode = .decode, .rows = 1, .tokens = .{}, .glp = true };
    try testing.expect(f.steered());
    f.size = @intCast(older);
    try testing.expect(!f.steered());
}

test "abi plugin: a Forward of an older size ends before cancel, which it reads null" {
    const older = std.mem.alignForward(usize, @offsetOf(Forward, "glp") + 1, @alignOf(Forward));
    try testing.expect(@offsetOf(Forward, "cancel") >= older);
    var flag: std.atomic.Value(bool) = .init(true);
    var f: Forward = .{ .mode = .prefill, .rows = 1, .tokens = .{}, .cancel = @ptrCast(&flag.raw) };
    try testing.expect(f.cancelFlag() != null and f.cancelFlag().?.load(.acquire));
    f.size = @intCast(older);
    try testing.expect(f.cancelFlag() == null);
}

test "abi plugin: a Parsed of an older size ends before engine_config, which it reads unset" {
    // A plugin built before the field writes a 728-byte Parsed, its tail padding unset: the field lies past it.
    try testing.expectEqual(@as(usize, 728), @offsetOf(Parsed, "engine_config"));
    var p: Parsed = .{ .engine_config = true };
    try testing.expect(p.wantsEngineConfig());
    p.size = @offsetOf(Parsed, "engine_config");
    try testing.expect(!p.wantsEngineConfig());
    p = .{};
    try testing.expect(!p.wantsEngineConfig());
}

test "abi plugin: a Parsed of an older size ends before scaling, which it reads empty" {
    var p: Parsed = .{ .scaling = .{ .overrides = .of("{\"a\":1}"), .window = 1_048_576 } };
    try testing.expectEqual(@as(u32, 1_048_576), p.scalingOf().window);
    try testing.expectEqual(@as(usize, 7), p.scalingOf().overrides.len);
    p.size = @offsetOf(Parsed, "scaling"); // what a plugin built before the field writes
    try testing.expectEqual(@as(u32, 0), p.scalingOf().window);
    try testing.expectEqual(@as(usize, 0), p.scalingOf().overrides.len);
}

test "abi plugin: every struct opens with its size, set by default" {
    inline for (.{ Ablation, LayerSpan, Quant, GenDefaults, Shell, NoThink, SamplingDefaults, ChatFacts, MarkerAlias, TokenizerFacts, SsmState, CacheFacts, SpecPolicy, SpecFacts, PlaceholderIds, EmbedFacts, WeightFacts, MropeFacts, ScalingFacts, Parsed, Shape, Bill, ForwardOut, KvView, LayerCache, CacheHooks, SpecHooks, EmbedHooks, WeightHooks, MediaItem, MediaInput, SpeechFacts, SpeechSampling, ContextGrant }) |T| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
        const v: T = .{};
        try testing.expectEqual(@as(u32, @sizeOf(T)), v.size);
    }
    inline for (.{ LoadCtx, Forward, Offload, CacheOps, AuxHooks, HeadHooks, NativeDrafter, MediaHooks, DistHooks, ModelTable, SpeechHooks, PassHooks }) |T|
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
}

test "auxiliary tensor structures start with their size" {
    inline for (.{ AuxTensor, AuxExport }) |T| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
        const v: T = .{};
        try testing.expectEqual(@as(u32, @sizeOf(T)), v.size);
    }
}

test "abi plugin: auxiliary callbacks are function pointers, only the trailing extras optional" {
    const info = @typeInfo(AuxHooks).@"struct";
    inline for (info.field_names, info.field_types, info.field_attrs) |name, T, attrs| {
        if (comptime std.mem.eql(u8, name, "size")) continue;
        if (@typeInfo(T) == .optional) {
            try testing.expect(@typeInfo(@typeInfo(T).optional.child) == .pointer);
            try testing.expect(attrs.defaultValue(T).? == null);
        } else {
            try testing.expect(@typeInfo(T) == .pointer);
            try testing.expect(attrs.defaultValue(T) == null);
        }
    }
}

test "abi plugin: a table that ends before passes, or leaves it null, plans no passes" {
    const H = struct {
        fn widest(_: *const Parsed, _: u64, _: u64, _: u32, _: u32) callconv(.c) u32 {
            return 40_960;
        }
        fn chunk(_: *const Parsed, rows: u64, _: u32) callconv(.c) u32 {
            return @intCast(rows);
        }
    };
    const hooks: PassHooks = .{ .widest = &H.widest, .chunk = &H.chunk };
    var t: ModelTable = undefined;
    t.size = @sizeOf(ModelTable);
    t.passes = &hooks;
    try testing.expect(t.passHooks() == &hooks);
    t.size = @offsetOf(ModelTable, "passes");
    try testing.expect(t.passHooks() == null);
    t.size = @sizeOf(ModelTable);
    t.passes = null;
    try testing.expect(t.passHooks() == null);
}

test "abi plugin: a model table built before `ready` reads it as absent" {
    // Bar: a table whose size ends at `min_size` has no ready hook; a full one has the hook it set.
    var t: ModelTable = .{ .name = .of("toy"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined, .ready = &struct {
        fn f(_: *anyopaque) callconv(.c) void {}
    }.f };
    try testing.expect(t.readyOf() != null);
    t.size = ModelTable.min_size;
    try testing.expect(t.readyOf() == null);
}

test "abi plugin: unset generation defaults read as unset" {
    const g: GenDefaults = .{};
    try testing.expect(std.math.isNan(g.temperature) and std.math.isNan(g.top_p) and g.top_k == -1);
}

test "abi plugin: prefill, decode and verify are always declared; batched rows follow the caps" {
    try testing.expect(declaresMode(.{}, .verify) and !declaresMode(.{}, .batched_rows));
    try testing.expect(declaresMode(.{ .batches_decode = true }, .batched_rows));
    try testing.expect(declaresMode(.{ .embed = true }, .prefill) and !declaresMode(.{ .embed = true }, .decode));
}

test "abi plugin: CacheHooks.kvAttnAutoCrossover honours size gate, null, negative default, and non-negative value" {
    const H = struct {
        fn zero(_: *const Parsed) callconv(.c) i32 {
            return 0;
        }
        fn fallback(_: *const Parsed) callconv(.c) i32 {
            return -1;
        }
    };
    const p: Parsed = .{};
    var c: CacheHooks = .{ .kv_attn_auto_crossover = &H.zero };
    try testing.expectEqual(@as(?usize, 0), c.kvAttnAutoCrossover(&p));
    c.kv_attn_auto_crossover = &H.fallback;
    try testing.expectEqual(@as(?usize, null), c.kvAttnAutoCrossover(&p));
    c.kv_attn_auto_crossover = null;
    try testing.expectEqual(@as(?usize, null), c.kvAttnAutoCrossover(&p));
    c.kv_attn_auto_crossover = &H.zero;
    c.size = @offsetOf(CacheHooks, "kv_attn_auto_crossover");
    try testing.expectEqual(@as(?usize, null), c.kvAttnAutoCrossover(&p));
}

test "abi plugin: KvView.packedVerify honours packed_reads, packed_verify, and the size gate" {
    var v: KvView = .{};
    try testing.expect(!v.packedVerify());
    v.packed_verify = true;
    try testing.expect(v.packedVerify());
    v.size = @offsetOf(KvView, "packed_verify");
    try testing.expect(!v.packedVerify());
    v.packed_reads = true;
    try testing.expect(v.packedVerify());
}
