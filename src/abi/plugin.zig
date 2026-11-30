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
pub const version: u32 = 3;

const nan = std.math.nan(f32);

/// An object the engine owns and the plugin only passes back (a slot's KV cache): opaque until P3 types it.
pub const Handle = ?*anyopaque;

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
    /// DFlash rounds follow the round policy (`dflash_policy.zig`): a sparse target whose verify rows cost.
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
    /// only under the same `Ablation.keys` entry.
    ablation: bool = false,
    /// A prompt forward asked for `Logits.last_row` returns its last row's logits alone, bit-identical to that row of
    /// its `.all_rows` result, and still every hidden and captured row it is asked for. The host asks for it on the
    /// prefill's prompt forwards unless the request echoes prompt logprobs.
    prompt_last_row: bool = false,
    /// The load streams an MLX pack's routed experts on the `stream_experts` setting (`sdk/weights/streamed.zig`):
    /// the preflight bills their slot rows, not the experts. Without it the setting is refused by name.
    experts_stream: bool = false,
    _: u31 = 0,
};

pub const ThinkingDefault = enum(u8) { unset, off, on, on_with_tools };
pub const ReasoningDialect = enum(u8) { unset, think_tags, gemma_channel, harmony, muse, inkling, content_thinking };
/// The effort words a template understands; the tables stay in the host.
pub const EffortVocab = enum(u8) { none, generic, qwen38, kolibri, dsv4, dsv41, glm5, k2, inkling };
pub const RoundTrip = enum(u8) { keep, drop_prior_turns, required_field };
/// The dialect `tool_choice` enforcement commits an opener in; parsing stays dialect-agnostic in the host.
pub const ToolDialect = enum(u8) { unset, qwen_xml };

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
    /// Deprecated, must be 0: no engine reads it. A checkpoint's bytes are `Bill.ssm_checkpoint`.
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

    /// `engine_config`; false for a plugin built before it (its `size` ends before the field).
    pub fn wantsEngineConfig(p: *const Parsed) bool {
        return p.size >= @offsetOf(Parsed, "engine_config") + @sizeOf(bool) and p.engine_config;
    }
};

// ── Bill ──

/// The load-time shape `bill` prices.
pub const Shape = extern struct {
    size: u32 = @sizeOf(Shape),
    context: u64 = 0,
    slots: u32 = 1,
    /// KV precision: 0 = the activation dtype, 32 = f32, else 8 or 4. With `prices_request` it is one of the widths the
    /// Bill declares (`Bill.kv_widths`): the engine serves the nearest declared width.
    kv_bits: u8 = 0,
    /// The stream kind the engine serves the model on (`LoadCtx.stream_kind`): the plugin prices the options of that kind.
    stream_kind: StreamKind = .gpu,
    /// The KV rows the engine reserves for the request this Shape prices (`admission/price.zig` `reservedRows`); 0 = a
    /// load-time shape. A plugin that sizes a store of its own by the reservation reads it here.
    reserved_tokens: u64 = 0,
};

/// Whether a stream runs the engine's custom Metal kernels (`.gpu`, `mlx.streamIsGpu`) or not (`.cpu`: the CPU, or a
/// GPU backend without them). The engine decides it once a load and hands it to `bill`, `resident_bytes_on` and `load`; a
/// load handed a stream of the other kind refuses it.
pub const StreamKind = enum(u8) { gpu, cpu };

/// The KV widths a plugin's forward stores (`Bill.kv_widths`); none set = every width the engine serves.
pub const KvWidths = packed struct(u8) {
    /// The activation dtype (`Shape.kv_bits` 0).
    activation: bool = false,
    /// f32 rows (`Shape.kv_bits` 32).
    f32: bool = false,
    /// Affine 8-bit and 4-bit (`Shape.kv_bits` 8 and 4).
    q8: bool = false,
    q4: bool = false,
    _: u4 = 0,
};

/// The plugin's memory terms. Without `BillFlags.prices_request` the engine reads only `flags`, `state_per_token`, whether
/// `prefill_bytes` is set, and, for a streamed plugin's load-time room, `prefill_bytes` and `ssm_checkpoint`; it prices a
/// request with its own arithmetic over the shell and layout and leaves every other term unread. With the bit the engine
/// prices every request from these rates and its own counts (rows, positions, copies), as each field says, and calls
/// `bill` per request from any thread, so `bill` must be pure. `flags` and `state_per_token` hold at every shape.
pub const Bill = extern struct {
    size: u32 = @sizeOf(Bill),
    /// With `prices_request`: the bytes one token adds to the slot's KV buffers, every full-attention layer and served
    /// head included, at `Shape.kv_bits`; the same at every shape. The sum of the layout's rows (`LayerCache.kv_heads`):
    /// the engine rounds each buffer from the layout.
    kv_per_token: u64 = 0,
    /// With `prices_request`: the bytes one ring row adds over every sliding layer (`CacheFacts.sliding_ring` rows); 0
    /// without a ring.
    fixed_slot_bytes: u64 = 0,
    /// Without `prices_request`: per-token state beside the KV. With it: must be 0 (its bytes are in `ssm_checkpoint`).
    state_per_token: u64 = 0,
    /// Not a memory term; unread. Must be 0 with `prices_request`.
    prefill_streams: u64 = 0,
    /// Not a memory term; unread. Must be 0 with `prices_request`.
    load_bytes: u64 = 0,
    /// With `prices_request`, at `Shape.context` = p: the bytes of one copy of the slot's state at position p
    /// (recurrent state, conv windows, indexer keys and histories, fixed per-slot buffers), each buffer at MLX's
    /// allocation size (`kit.bill.mlxAllocBytes`). The engine counts the live copy and each checkpoint it files.
    ssm_checkpoint: u64 = 0,
    /// With `prices_request`: the width one prompt forward's score sheet contracts over; 0 = the forward forms no score
    /// sheet, so the engine never narrows its chunk for one.
    prefill_score_width: u32 = 0,
    /// Not a memory term; unread. Must be null with `prices_request`.
    prefill_attn_keys: ?*const fn (p: *const Parsed, seq: u64) callconv(.c) u64 = null,
    /// With `prices_request`: the working set of one prompt forward of `chunk` rows whose keys end at `seq`, at the
    /// options the load runs (`Shape.stream_kind`), its copies and any pool raise included, and no KV, ring, state,
    /// checkpoint, floor or margin. The engine passes `warm` = 0. A decode or verify forward is `decode_bytes`.
    prefill_bytes: ?*const fn (p: *const Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 = null,
    /// Not a memory term; unread. Must be null with `prices_request`.
    batched_kv_len: ?*const fn (p: *const Parsed, kv: u32, gather_on: bool, min: u32) callconv(.c) u32 = null,
    /// A u32 at offset 88, read through `billFlags`. Zero keeps the host's rules from before it.
    flags: BillFlags = .{},
    /// Ends the struct at the size a plugin built before `row_group_count` writes (96 bytes: `flags` ends at 92, the
    /// rest was padding it may have left unset), so the row groups lie past it and the size gate reads them absent.
    _pre_row_groups: u32 = 0,
    /// With `prices_request`, for a plugin that keeps its own compressed row stores (`Caps.owns_decode_state`): the
    /// first `row_group_count` of `row_groups`, read through `rowGroups`. The engine counts those stores' rows itself
    /// (`KVCache.capacityFor` of a row every `ratio` positions), so `kv_per_token` leaves them out.
    row_group_count: u32 = 0,
    row_groups: [max_row_groups]RowGroup = @splat(.{}),
    /// With `prices_request`: the working set of one decode or verify forward of `rows` rows whose keys end at `seq`
    /// (the decode-time copies, such as a verify's state capture, included), as `prefill_bytes` is for a prompt
    /// forward. The engine asks at the widest verify (or native drafter round) at the reply's last position. Required
    /// with `prices_request`: a priced Bill without it is refused at load by name.
    decode_bytes: ?*const fn (p: *const Parsed, seq: u64, rows: u32, kv_bits: u8) callconv(.c) u64 = null,
    /// With `prices_request`, for a plugin with its own media tower (`MediaHooks.tower`): the tower forward's working set
    /// for one item that yields `rows` rows, its output rows included. Null = the engine's estimate of its own towers.
    media_tower_bytes: ?*const fn (p: *const Parsed, rows: u64) callconv(.c) u64 = null,
    /// With `prices_request`: the KV widths the plugin's forward stores; none = every width. The engine serves the
    /// nearest declared width to the one asked (`--kv-quant`, a request's `kv_quant`) and logs it when they differ.
    kv_widths: KvWidths = .{},
    /// Ends the struct at the size a plugin built before `prefill_chunk` writes (`kv_widths` ends 8-aligned there), so
    /// the fields past it lie beyond that size and the size gate reads them absent.
    _pre_chunk: [7]u8 = @splat(0),
    /// With `prices_request`: the widest prompt chunk the plugin serves at, a ceiling. Under it the engine runs its own
    /// per-request width rule and its widening between chunks, with no quarter-of-remaining cap, and steps down only
    /// where the request's price does not fit; 0 = no ceiling. Read through `prefillChunk`.
    prefill_chunk: u32 = 0,
    /// Layers the cache layout names past `Shell.num_hidden_layers`: spec-head layers (an MTP head) the plugin keeps KV
    /// for. 0 = none. Read through `specLayers`.
    spec_layers: u32 = 0,

    /// `prefill_chunk` and `spec_layers`, or 0 from a Bill that predates them.
    pub fn prefillChunk(b: *const Bill) u32 {
        if (b.size < @offsetOf(Bill, "prefill_chunk") + @sizeOf(u32)) return 0;
        return b.prefill_chunk;
    }
    pub fn specLayers(b: *const Bill) u32 {
        if (b.size < @offsetOf(Bill, "spec_layers") + @sizeOf(u32)) return 0;
        return b.spec_layers;
    }

    /// `flags`, or null from a plugin whose Bill predates it.
    pub fn billFlags(b: *const Bill) ?BillFlags {
        if (b.size < @offsetOf(Bill, "flags") + @sizeOf(BillFlags)) return null;
        return b.flags;
    }

    /// The row groups a priced plugin declares; none from a plugin whose Bill predates them.
    pub fn rowGroups(b: *const Bill) []const RowGroup {
        if (b.size < @offsetOf(Bill, "row_groups") + @sizeOf([max_row_groups]RowGroup)) return &.{};
        return b.row_groups[0..@min(b.row_group_count, max_row_groups)];
    }

    /// `decode_bytes`, `media_tower_bytes` and `kv_widths`, or their defaults from a Bill that predates them.
    pub fn decodeBytes(b: *const Bill) @FieldType(Bill, "decode_bytes") {
        if (b.size < @offsetOf(Bill, "decode_bytes") + @sizeOf(usize)) return null;
        return b.decode_bytes;
    }
    pub fn mediaTowerBytes(b: *const Bill) @FieldType(Bill, "media_tower_bytes") {
        if (b.size < @offsetOf(Bill, "media_tower_bytes") + @sizeOf(usize)) return null;
        return b.media_tower_bytes;
    }
    pub fn kvWidths(b: *const Bill) KvWidths {
        if (b.size < @offsetOf(Bill, "kv_widths") + @sizeOf(KvWidths)) return .{};
        return b.kv_widths;
    }
};

pub const max_row_groups = 4;

/// One group of a plugin's own row stores at one ratio (`Bill.row_groups`): a row every `ratio` positions, `row_bytes`
/// a row summed over the group's `stores` (0 = one). The engine counts each store's rows as
/// `KVCache.capacityFor(ceil(tokens / ratio))` for the tokens it reserves, and a decode grow as the new rows times
/// `row_bytes` plus one store's old buffer. As an array element, this layout is frozen for ABI version 3.
pub const RowGroup = extern struct {
    size: u32 = @sizeOf(RowGroup),
    ratio: u32 = 0,
    stores: u32 = 0,
    row_bytes: u64 = 0,
};

pub const BillFlags = packed struct(u32) {
    decode_room: DecodeRoom = .by_name,
    /// A decode-billed request reserves its whole KV (prompt, reply to the context, verify rows) at its prompt and
    /// its decode bill prices that KV once (`reservedPrefillTokens`, `glm5DecodeMemoryNeeded`). Refused with
    /// `prices_request`.
    reserves_request: bool = false,
    /// The prompt's SSM checkpoint stride rounds up to a multiple of the chunk the prefill runs, so every checkpoint
    /// lands on a chunk end (`chunkAlignedSsmCheckpointStride`), as `MLX_SERVE_CP_STRIDE_ON_CHUNK=1` does for any model.
    cp_stride_on_chunk: bool = false,
    /// The prefill loop keeps MLX's buffer pool between two chunks of the same width while no other request runs
    /// (`ChunkPool`), as `MLX_SERVE_PREFILL_KEEP_CACHE=1` does for any model.
    prefill_keep_cache: bool = false,
    /// This Bill prices the whole request: every term means what its field says under `prices_request`, and the
    /// engine prices each request and each decode KV grow from them (`admission/price.zig`). `decode_room` must stay
    /// `.by_name` and `reserves_request` false: the load refuses the bit otherwise.
    prices_request: bool = false,
    _: u26 = 0,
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
    /// The process's host table (`host/plugin_host_impl.zig`); null outside a server.
    host: ?*const Host = null,
    /// The pack's tensors as the engine loaded them (`sdk/weights/resident.zig`); null = the plugin reads its own.
    weights: ?*const Source = null,
    /// GPU bytes a streamed expert bank may fill (with what is resident): the GPU ceiling less one prompt's bill at
    /// 16K + 1K (with `BillFlags.prices_request`, the engine's whole price of that request) and the wired margin; 0 =
    /// none. A priced plugin sizes its bank from it and prices no request term of its own.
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
    /// The GPU ceiling both rooms were taken from (a bank calibration's key); 0 = unknown.
    gpu_ceiling_bytes: u64 = 0,
    /// Each phase's bill growth from the rooms' cell (`stream_room_cell`) to the server's context limit: what a bank
    /// calibrated at the cell gives up for a longer context; 0 = none or unknown.
    stream_grow_prompt: u64 = 0,
    stream_grow_decode: u64 = 0,
    /// The key a bank calibration must carry to apply on this server (`bank-fit.json` v3): the canonical key text
    /// (`sdk/quant/bank_fit_key.zig`), empty when the host has none.
    bank_fit_key: Str = .{},
    /// The KV scheme the engine runs this model's caches at: 0 = the activation dtype, else affine at `kv_bits` with
    /// `kv_group_size`. The engine's alone (`--kv-quant`, the model's override): a plugin reads it here, never the flag.
    kv_bits: u8 = 0,
    kv_group_size: u32 = 0,
    /// The stream kind the engine serves the model on (`StreamKind`), as `stream` runs; the plugin's `bill`,
    /// `resident_bytes_on` and load options follow it, and a load whose options need the other kind refuses.
    stream_kind: StreamKind = .gpu,

    /// The engine's stream kind, or null from a host that predates it.
    pub fn streamKind(c: *const LoadCtx) ?StreamKind {
        if (c.size < @offsetOf(LoadCtx, "stream_kind") + @sizeOf(StreamKind)) return null;
        return c.stream_kind;
    }

    /// The engine's KV scheme (`kv_bits`, `kv_group_size`), or null from a host that predates it.
    pub fn kvQuant(c: *const LoadCtx) ?struct { bits: u8, group_size: u32 } {
        if (c.size < @offsetOf(LoadCtx, "kv_group_size") + @sizeOf(u32)) return null;
        return .{ .bits = c.kv_bits, .group_size = c.kv_group_size };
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
    /// `bank_fit_key`, or null from a host that sets none or predates it.
    pub fn fitKey(c: *const LoadCtx) ?[]const u8 {
        if (c.size < @offsetOf(LoadCtx, "bank_fit_key") + @sizeOf(Str)) return null;
        const k = c.bank_fit_key.slice();
        return if (k.len == 0) null else k;
    }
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

test "abi plugin: a Bill's flag word is one u32 at its offset, read past an older plugin's struct as absent" {
    try testing.expectEqual(@as(usize, 4), @sizeOf(BillFlags));
    try testing.expectEqual(@as(usize, 32), @bitSizeOf(BillFlags));
    try testing.expectEqual(@as(usize, 88), @offsetOf(Bill, "flags"));
    var b: Bill = .{ .flags = .{ .decode_room = .billed } };
    try testing.expect(b.billFlags().?.decode_room == .billed);
    b.size = @offsetOf(Bill, "flags");
    try testing.expect(b.billFlags() == null);
    try testing.expect((BillFlags{}).decode_room == .by_name and @as(u32, @bitCast(BillFlags{})) == 0);
    // The prefill switches are bits 3 and 4 of the word, after `decode_room` (0-1) and `reserves_request` (2).
    try testing.expectEqual(@as(u32, 1 << 3), @as(u32, @bitCast(BillFlags{ .cp_stride_on_chunk = true })));
    try testing.expectEqual(@as(u32, 1 << 4), @as(u32, @bitCast(BillFlags{ .prefill_keep_cache = true })));
    // The contract bit is bit 5: a host built before it reads the word with the bit in its padding.
    try testing.expectEqual(@as(u32, 1 << 5), @as(u32, @bitCast(BillFlags{ .prices_request = true })));
}

test "abi plugin: a layout from a plugin built before activation_width reads at its own entry size, the flag off" {
    // A plugin built before the flag writes 24-byte entries; it names its geometry and nothing more.
    const Old = extern struct { size: u32 = LayerCache.min_size, kind: LayerKind = .full, nope: bool = false, kv_source: i16 = -1, window: u32 = 0, kv_heads: u32 = 0, k_dim: u32 = 0, v_dim: u32 = 0 };
    comptime std.debug.assert(@sizeOf(Old) == LayerCache.min_size);
    const T = struct {
        fn old(_: *const Parsed, _: ?*const LayerSpan, out: [*]LayerCache, cap: u32) callconv(.c) u32 {
            const entries: [*]Old = @ptrCast(out);
            for (0..@min(cap, 3)) |i| entries[i] = .{ .kind = if (i == 1) .sliding else .full, .window = @intCast(8 * i), .kv_heads = 2, .k_dim = @intCast(64 + i), .v_dim = 64 };
            return 3;
        }
        fn new(_: *const Parsed, _: ?*const LayerSpan, out: [*]LayerCache, cap: u32) callconv(.c) u32 {
            for (out[0..@min(cap, 2)], 0..) |*o, i| o.* = .{ .kv_heads = 1, .k_dim = 16, .v_dim = 16, .activation_width = i == 1 };
            return 2;
        }
    };
    var out: [4]LayerCache = undefined;
    const p: Parsed = .{};
    const old: CacheHooks = .{ .layout = &T.old };
    try testing.expectEqual(@as(u32, 3), old.readLayout(&p, null, &out));
    for (out[0..3], 0..) |l, i| {
        try testing.expectEqual(if (i == 1) LayerKind.sliding else LayerKind.full, l.kind);
        try testing.expectEqual(@as(u32, @intCast(8 * i)), l.window);
        try testing.expectEqual(@as(u32, @intCast(64 + i)), l.k_dim);
        try testing.expect(!l.activation_width);
    }
    const new: CacheHooks = .{ .layout = &T.new };
    try testing.expectEqual(@as(u32, 2), new.readLayout(&p, null, &out));
    try testing.expect(!out[0].activation_width and out[1].activation_width);
    // No hook, or an entry size the host does not know: nothing read.
    try testing.expectEqual(@as(u32, 0), (CacheHooks{}).readLayout(&p, null, &out));
    const Bad = struct {
        fn bad(_: *const Parsed, _: ?*const LayerSpan, o: [*]LayerCache, _: u32) callconv(.c) u32 {
            o[0] = .{ .size = 8 };
            return 1;
        }
    };
    try testing.expectEqual(@as(u32, 0), (CacheHooks{ .layout = &Bad.bad }).readLayout(&p, null, &out));
}

test "abi plugin: a Bill from before prefill_chunk and spec_layers reads them as 0, past its old size" {
    // A Bill built before them ends 8 bytes past `kv_widths`: the new fields start there.
    try testing.expectEqual(@offsetOf(Bill, "kv_widths") + 8, @offsetOf(Bill, "prefill_chunk"));
    var b: Bill = .{ .prefill_chunk = 2048, .spec_layers = 1 };
    try testing.expectEqual(@as(u32, 2048), b.prefillChunk());
    try testing.expectEqual(@as(u32, 1), b.specLayers());
    b.size = @offsetOf(Bill, "prefill_chunk");
    try testing.expectEqual(@as(u32, 0), b.prefillChunk());
    try testing.expectEqual(@as(u32, 0), b.specLayers());
}

test "abi plugin: a hook table from before restore_peak and resident_bytes_on reads them as null" {
    var aux: AuxHooks = undefined;
    aux.size = @sizeOf(AuxHooks);
    aux.restore_peak = null;
    try testing.expect(aux.restorePeak() == null);
    aux.size = AuxHooks.min_size;
    try testing.expect(aux.restorePeak() == null);
    var w: WeightHooks = .{};
    try testing.expect(w.residentBytesOn() == null);
    w.size = WeightHooks.min_size;
    try testing.expect(w.residentBytesOn() == null);
    var b: Bill = .{ .kv_widths = .{ .f32 = true } };
    try testing.expect(b.kvWidths().f32);
    b.size = @offsetOf(Bill, "decode_bytes");
    try testing.expect(!b.kvWidths().f32 and b.decodeBytes() == null and b.mediaTowerBytes() == null);
}

test "abi plugin: a cache hook table from before slot_arrays reads it as null" {
    const S = struct {
        fn f(_: *anyopaque, _: u32, _: u32, _: [*]Array, _: u32) callconv(.c) u32 {
            return 0;
        }
    };
    var c: CacheHooks = .{ .slot_arrays = &S.f };
    try testing.expect(c.slotArrays() != null);
    c.size = @offsetOf(CacheHooks, "slot_arrays");
    try testing.expect(c.slotArrays() == null);
}

test "abi plugin: a Bill's row groups lie past an older plugin's struct and read as none from it" {
    try testing.expectEqual(@as(usize, 96), @offsetOf(Bill, "row_group_count"));
    var b: Bill = .{ .row_group_count = 2, .row_groups = .{ .{ .ratio = 1, .row_bytes = 704 }, .{ .ratio = 128, .row_bytes = 288 }, .{}, .{} } };
    try testing.expectEqual(@as(usize, 2), b.rowGroups().len);
    try testing.expectEqual(@as(u64, 288), b.rowGroups()[1].row_bytes);
    b.row_group_count = 9;
    try testing.expectEqual(@as(usize, max_row_groups), b.rowGroups().len);
    b.size = @offsetOf(Bill, "row_group_count");
    try testing.expectEqual(@as(usize, 0), b.rowGroups().len);
}

test "abi plugin: a decode room is named by_name or billed; every other value is the host's rule" {
    try testing.expectEqual(@as(usize, 2), @typeInfo(DecodeRoom).@"enum".field_names.len);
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
    slots: Span(u32) = .{},
    positions: Span(u32) = .{},
    caches: Span(Handle) = .{},
    /// Layers whose hidden rows the forward publishes (DFlash); filled into `ForwardOut.captured`.
    capture_layers: Span(u32) = .{},
    /// Media rows `[1, n, hidden]` to splice at the placeholder ids (`Parsed.placeholder_ids`) in token order, from row
    /// `media_offset` on (a chunked prefill resumes there).
    media: Array = .{},
    media_offset: u32 = 0,
    /// A prompt chunk's M-RoPE angles, cos and sin stacked `[2, 1, 1, rows, rope_dims]` (built from `Parsed.mrope`);
    /// null = 1-D positions, which then carry the slot's M-RoPE delta.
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
    /// An additive attention mask `[1, 1, rows, rows]` over a prompt forwarded whole from position 0 (causal itself,
    /// finite: a left-padded prompt's pads masked), summed into every layer's scores (`Caps.prefill_mask`); empty =
    /// none.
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
    /// A native drafter's round (`NativeDrafter.step`, `verify`, `step_group`, `verify_group`): the host settles the
    /// slot's caches after the round (`NativeDrafter`'s rows rule), so a verify may leave its rejected rows behind.
    /// Read it only when `size` reaches it: a host whose `Forward` ends before it does not settle, and a model that
    /// appends every verified row must not draft there.
    settles_round: bool = false,
};

/// Directional ablation (Arditi et al. 2024): slot i's forward removes `strengths[i]` times the component along its
/// unit direction from everything it writes to the residual stream (the embedding and each sublayer's output), so
/// `y <- y - s (y . r) r`. The arrays are the host's, valid for the call.
pub const Ablation = extern struct {
    size: u32 = @sizeOf(Ablation),
    /// Unit directions `[slots, hidden]` f32, one row per `Forward.slots` entry.
    directions: Array = .{},
    /// One per slot, in [0, 1]; 0 = that slot is not ablated.
    strengths: Span(f32) = .{},
    /// One per slot: the profile's identity with the strength folded in (equal keys ablate identically); 0 = none.
    keys: Span(u64) = .{},
};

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
    /// Axis-2 capacity of the triples' buffers (the packed kernels stride by it); 0 = unknown.
    capacity: u32 = 0,
    k_q: Array = .{},
    k_scales: Array = .{},
    k_biases: Array = .{},
    v_q: Array = .{},
    v_scales: Array = .{},
    v_biases: Array = .{},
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

    pub fn sdkSlots(self: *const CacheOps) bool {
        return self.size >= @sizeOf(CacheOps) and self.sdk_slots;
    }

    /// `checkpoint`, or null from a host whose table ends before it.
    pub fn checkpointOp(self: *const CacheOps) @FieldType(CacheOps, "checkpoint") {
        return if (self.size >= @offsetOf(CacheOps, "checkpoint") + @sizeOf(@FieldType(CacheOps, "checkpoint"))) self.checkpoint else null;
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
    /// The KV heads the layer stores. With `BillFlags.prices_request`, `kv_heads`, `k_dim` and `v_dim` of every layer
    /// that keeps its own KV are the memory facts of its K and V buffers: the engine sizes each buffer from them, its
    /// KV width and its affine scheme at the buffer's capacity, at MLX's allocation size (`kit.bill.kvLayerBytes`).
    /// Their rows (`kit.bill.kvLayerRowBytes`) must sum to `Bill.kv_per_token` over the full layers and to
    /// `Bill.fixed_slot_bytes` over the ring layers at every declared width; conformance checks it.
    kv_heads: u32 = 0,
    /// The layer's key and value widths (see `kv_heads`). A layer whose rows live in a row group (`Bill.row_groups`)
    /// names `kv_heads` 0: its bytes are the group's, and the layout's sum leaves it out.
    k_dim: u32 = 0,
    v_dim: u32 = 0,
    /// The layer's buffers hold the activation dtype at every KV width the engine serves (an MTP head kept at bf16
    /// beside an affine trunk): the price sizes them at the activation dtype, and its sum to `Bill.kv_per_token`
    /// counts them so at every width. Absent from a plugin built before it (`min_size`); read the layout through
    /// `CacheHooks.readLayout`.
    activation_width: bool = false,
    /// The dtype of an affine store's scales and biases in this layer's buffers: `unset` = the activation dtype. The
    /// price (`kit.bill.kvLayerBytes`) and conformance size the scales from it, never from an assumption. Absent from a
    /// plugin built before it; read the layout through `CacheHooks.readLayout`.
    scale_dtype: DType = .unset,

    /// The entry size before `activation_width`: a plugin built before it writes entries this long.
    pub const min_size: u32 = @offsetOf(LayerCache, "activation_width");
};

/// Snapshot metadata; `ids` is borrowed until the snapshot's `free`, and `n == ids.len`.
pub const AuxSnapshotInfo = extern struct {
    size: u32 = @sizeOf(AuxSnapshotInfo),
    n: u64 = 0,
    ids: Span(u32) = .{},
    prefix_key: u64 = 0,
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
    size: u32 = @sizeOf(AuxHooks),
    /// Holds KV capacity for `tokens` rows of `slot`. With `prices_request` the engine calls it before every forward that
    /// passes the slot's capacity, and nowhere inside one: the plugin grows each store to
    /// `KVCache.capacityFor(reserve, reserve, cap, needed)` (the kit's rule; a row group's store at `ceil(tokens / ratio)`
    /// rows), one store at a time, evaluating each new buffer before it grows the next, so only one old store stands
    /// beside the new ones.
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
    /// Allocation-free: the most bytes a restore of `snap` at `len` allocates at once, a cut's `slice` and `restore_at`
    /// together, before the old state is released. Null (or a table that predates it, read through `restorePeak`) = the
    /// engine claims `2 x bytes(snap)`.
    restore_peak: ?*const fn (m: *anyopaque, snap: Handle, len: u64) callconv(.c) u64 = null,
    /// `restore_peak`, or null from a table that predates it.
    pub fn restorePeak(h: *const AuxHooks) @FieldType(AuxHooks, "restore_peak") {
        if (h.size < @offsetOf(AuxHooks, "restore_peak") + @sizeOf(usize)) return null;
        return h.restore_peak;
    }

    /// The table size before `restore_peak`: the host takes a table of at least this size.
    pub const min_size: u32 = @offsetOf(AuxHooks, "restore_peak");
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
    /// prefill.
    resume_prompt: ?*const fn (m: *anyopaque, slot: u32, prompt: Span(u32), media_rows: Array) callconv(.c) u64 = null,
    /// Bytes that module-owned state holds now (the cache budget's resident figures).
    state_bytes: ?*const fn (m: *anyopaque) callconv(.c) u64 = null,
    /// Allocation-free: the arrays the model keeps for `slot` beside the engine's caches (its own KV, state, drafter
    /// state, live or parked for a later request to continue), from the `at`-th, at most `cap` into `out` (borrowed);
    /// returns how many it wrote (a list shorter than `cap` ends it). The engine moves their buffers into the slot's
    /// account after each forward, so a model that keeps per-slot memory lists every such array here. Read it through
    /// `slotArrays`, which answers null for a table that predates it. Null = none.
    slot_arrays: ?*const fn (m: *anyopaque, slot: u32, at: u32, out: [*]Array, cap: u32) callconv(.c) u32 = null,

    /// `slot_arrays`, or null from a table that predates it.
    pub fn slotArrays(h: *const CacheHooks) @FieldType(CacheHooks, "slot_arrays") {
        if (h.size < @offsetOf(CacheHooks, "slot_arrays") + @sizeOf(usize)) return null;
        return h.slot_arrays;
    }

    /// `layout` into `out`, whatever `LayerCache` size the plugin was built with: it writes entries at its own size,
    /// which its first entry names; an entry from before a field reads that field's default. Returns the count (at
    /// most `out.len`); 0 without the hook or with an entry size the host does not know.
    pub fn readLayout(h: *const CacheHooks, p: *const Parsed, span: ?*const LayerSpan, out: []LayerCache) u32 {
        const f = h.layout orelse return 0;
        @memset(out, .{});
        const n = @min(f(p, span, out.ptr, @intCast(out.len)), @as(u32, @intCast(out.len)));
        if (n == 0) return 0;
        const stride = out[0].size;
        if (stride == @sizeOf(LayerCache)) return n;
        if (stride < LayerCache.min_size or stride > @sizeOf(LayerCache)) return 0;
        // Spread the plugin's shorter entries back to front, so no entry is overwritten before it moves.
        const bytes = std.mem.sliceAsBytes(out);
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            var e: LayerCache = .{};
            @memcpy(std.mem.asBytes(&e)[0..stride], bytes[i * stride ..][0..stride]);
            out[i] = e;
        }
        return n;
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
    /// The pixels as host memory instead of `pixels`: float32 little-endian, `grid[1] * grid[2]` rows of equal width.
    /// Plugin-owned until the host has copied it and called `free`. `prepare` runs on a connection thread, which never
    /// calls MLX, so an outside plugin returns its pixels this way.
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
    /// The tower forward: the item's rows `[rows, hidden]`.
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
    /// ms from the clip's start, and the speaker's column (`u32` max = none).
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
};

pub const EmbedHooks = extern struct {
    size: u32 = @sizeOf(EmbedHooks),
    /// The projection head over pooled rows; pooling itself is `EmbedFacts.pooling`.
    project: ?*const fn (m: *anyopaque, pooled: Array, out: *Array) callconv(.c) Verdict = null,
};

pub const DistHooks = extern struct {
    size: u32 = @sizeOf(DistHooks),
    /// Splits the model across `hosts` machines: one span per host into `out`; returns the count.
    plan: *const fn (p: *const Parsed, hosts: u32, out: [*]LayerSpan, cap: u32) callconv(.c) u32,
    /// This machine's part of a forward.
    serve: *const fn (m: *anyopaque, f: *const Forward, out: *ForwardOut) callconv(.c) Verdict,
};

/// One tensor of a pack as the engine's `TensorVisitor` yields it; borrowed for the call.
pub const StoredTensor = extern struct {
    size: u32 = @sizeOf(StoredTensor),
    name: Str = .{},
    /// The safetensors dtype as stored: "F16", "BF16", "F32", "U32", "U8", "I8", ...
    dtype: Str = .{},
    elements: u64 = 0,
    /// Its bytes once loaded as one buffer, at MLX's allocation size (`kit.bill.mlxAllocBytes`).
    bytes: u64 = 0,
    /// The file under the pack it is stored in.
    file: Str = .{},
};

/// The engine's reader of a pack's tensors (`WeightHooks.resident_bytes_of`): the I/O and the header parse are the
/// engine's.
pub const TensorVisitor = extern struct {
    size: u32 = @sizeOf(TensorVisitor),
    ctx: ?*anyopaque = null,
    /// Calls `each(user, &t)` for every tensor the load keeps (`WeightHooks.keep_key`) of the shards the pack's index
    /// names and of the files `extra` names (paths under the pack, such as a drafter's own `.safetensors`), each in the
    /// file the index gives it; `each` returning false stops the walk. Refuses by name a file it cannot read.
    visit: *const fn (ctx: ?*anyopaque, extra: Span(Str), user: ?*anyopaque, each: *const fn (user: ?*anyopaque, t: *const StoredTensor) callconv(.c) bool) callconv(.c) Verdict,
};

/// A layer projection the engine reads beside the forward (`WeightHooks.layer_weight`).
pub const LayerWeight = enum(u8) { mlp_gate, mlp_up, mlp_down, gdn_qkv, gdn_z };

pub const WeightHooks = extern struct {
    size: u32 = @sizeOf(WeightHooks),
    /// After the weights load: folds, narrows, residents.
    transform: ?*const fn (m: *anyopaque) callconv(.c) Verdict = null,
    /// Whether the loader keeps tensor `key`; null = all.
    keep_key: ?*const fn (p: *const Parsed, key: Str) callconv(.c) bool = null,
    /// Layer `layer`'s projection `which` as loaded (borrowed until `unload`); refused where the layer has none.
    layer_weight: ?*const fn (m: *anyopaque, layer: u32, which: LayerWeight, out: *quant.Weight) callconv(.c) Verdict = null,
    /// The bytes a load of the pack at `model_dir` holds resident, each buffer at MLX's allocation size
    /// (`kit.bill.mlxAllocBytes`), from `shards` (the safetensors bytes its index names) and the load's `settings_json`
    /// (`LoadCtx.settings_json`); null = `shards`.
    resident_bytes: ?*const fn (p: *const Parsed, model_dir: Str, settings_json: Str, shards: u64, out: *u64) callconv(.c) Verdict = null,
    /// `resident_bytes` at the stream kind the engine loads on (`LoadCtx.stream_kind`); the engine calls it in place of
    /// `resident_bytes` when set. Read through `residentBytesOn`.
    resident_bytes_on: ?*const fn (p: *const Parsed, model_dir: Str, settings_json: Str, shards: u64, kind: StreamKind, out: *u64) callconv(.c) Verdict = null,
    /// `resident_bytes_on` over the pack's tensors as the engine reads them (`TensorVisitor`: each kept tensor's name,
    /// stored dtype, element count and bytes at MLX's allocation size), so the plugin parses no header and needs no
    /// I/O of its own. The engine calls it in place of `resident_bytes_on` and `resident_bytes` when set. Read through
    /// `residentBytesOf`.
    resident_bytes_of: ?*const fn (p: *const Parsed, settings_json: Str, kind: StreamKind, tensors: *const TensorVisitor, out: *u64) callconv(.c) Verdict = null,

    /// `resident_bytes_on`, or null from a table that predates it.
    pub fn residentBytesOn(h: *const WeightHooks) @FieldType(WeightHooks, "resident_bytes_on") {
        if (h.size < @offsetOf(WeightHooks, "resident_bytes_on") + @sizeOf(usize)) return null;
        return h.resident_bytes_on;
    }

    /// `resident_bytes_of`, or null from a table that predates it.
    pub fn residentBytesOf(h: *const WeightHooks) @FieldType(WeightHooks, "resident_bytes_of") {
        if (h.size < @offsetOf(WeightHooks, "resident_bytes_of") + @sizeOf(usize)) return null;
        return h.resident_bytes_of;
    }

    /// The table size before `resident_bytes_on`: the host takes a table of at least this size.
    pub const min_size: u32 = @offsetOf(WeightHooks, "resident_bytes_on");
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

test "abi plugin: an older plugin's caps word ends before prompt_last_row, which it reads unset" {
    try testing.expectEqual(@bitOffsetOf(Caps, "ablation") + 1, @bitOffsetOf(Caps, "prompt_last_row"));
    const older: Caps = @bitCast((@as(u64, 1) << @bitOffsetOf(Caps, "prompt_last_row")) - 1);
    try testing.expect(older.ablation and !older.prompt_last_row);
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

test "abi plugin: every struct opens with its size, set by default" {
    inline for (.{ Ablation, LayerSpan, Quant, GenDefaults, Shell, NoThink, SamplingDefaults, ChatFacts, MarkerAlias, TokenizerFacts, SsmState, CacheFacts, SpecPolicy, SpecFacts, PlaceholderIds, EmbedFacts, WeightFacts, MropeFacts, Parsed, Shape, Bill, RowGroup, ForwardOut, KvView, LayerCache, CacheHooks, SpecHooks, EmbedHooks, WeightHooks, MediaItem, MediaInput, SpeechFacts, SpeechSampling }) |T| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
        const v: T = .{};
        try testing.expectEqual(@as(u32, @sizeOf(T)), v.size);
    }
    inline for (.{ LoadCtx, Forward, Offload, CacheOps, AuxHooks, HeadHooks, NativeDrafter, MediaHooks, DistHooks, ModelTable, SpeechHooks }) |T|
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
}

test "auxiliary tensor structures start with their size" {
    inline for (.{ AuxTensor, AuxExport }) |T| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
        const v: T = .{};
        try testing.expectEqual(@as(u32, @sizeOf(T)), v.size);
    }
}

test "abi plugin: auxiliary callbacks are required function pointers" {
    const info = @typeInfo(AuxHooks).@"struct";
    inline for (info.field_names, info.field_types, info.field_attrs) |name, T, attrs| {
        if (comptime std.mem.eql(u8, name, "size")) continue;
        // The one optional hook, past the size an older table writes.
        if (comptime std.mem.eql(u8, name, "restore_peak")) continue;
        try testing.expect(@typeInfo(T) == .pointer);
        try testing.expect(attrs.defaultValue(T) == null);
    }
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
