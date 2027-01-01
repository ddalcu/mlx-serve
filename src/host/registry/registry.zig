//! Plan 05 — multi-model registry. Owns the discovery list and a set of
//! `LoadedModel` entries (loaded + unloaded). Provides refcounted access via
//! `ensureLoaded`/`release` so the per-request handler in `server.zig` can
//! route to the right model without globals, and so the inference thread
//! can swap which model's weights are "current" between scheduler ticks.
//!
//! Phase A scope: skeleton — types, bookkeeping (refcount, LRU clock,
//! summed-bytes accounting), snapshot for `/v1/models`. `ensureLoaded`
//! accepts already-`.ready` entries and waits on `.loading` ones; the
//! cold-load posting path that promotes `.unloaded` → `.loading` → `.ready`
//! lives in Phase D where the scheduler hook lands. Test helpers exercise
//! the bookkeeping without touching mlx.
//!
//! Threading model: connection threads call `ensureLoaded`/`release`. The
//! inference thread (Phase D) sees `.loading` work items via the same
//! `vision_queue`/`embed_queue`-shaped channel; cold-load completion
//! broadcasts on `state_cond` so blocked callers wake.

const std = @import("std");
const crt = @import("../../sdk/util/crt.zig");
const model_mod = @import("../../sdk/config/model.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const chat_mod = @import("../chat/chat.zig");
const tokenize_cache_mod = @import("../tokenizer/cache.zig");
const token_mask_mod = @import("../../sdk/grammar/token_mask.zig");
const rp_mod = @import("../../sdk/grammar/protocol.zig");
const model_discovery = @import("discovery.zig");
const gguf_files = @import("../../sdk/quant/gguf/files.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const load_progress = @import("load_progress.zig");
const Served = @import("../engines/served.zig").Served;
const EngineMemory = @import("../../abi/engine.zig").Memory;
const gen_mod = @import("../media_jobs/gen.zig");
const log = @import("../../sdk/util/log.zig");
const handles = @import("../../abi/mlx_handles.zig");
const mlx_engine = @import("../engines/mlx.zig");
const model_settings = @import("model_settings.zig");

/// Bumped every time a model becomes `.ready`; readers compare against the value they last acted on.
pub const Generations = struct { load: std.atomic.Value(u64) = .init(0), last_unload: UnloadMark = .{} };
/// Load bookkeeping one copy for every compile unit (`Shared`): the generation bumped every time a model becomes
/// `.ready`, and the last unload.
pub const generations_shared = @import("../../sdk/util/shared.zig").Shared(Generations, "registry_generations", .{}, @This());
pub inline fn generations() *Generations {
    return generations_shared.get();
}

/// How long after an unload its memory may still be reaching the OS.
pub const UNLOAD_SETTLE_MS: i64 = 10_000;

/// The last unload: when (monotonic ms) and how many resident bytes it freed. Inference thread only.
pub const UnloadMark = struct {
    at_ms: i64 = 0,
    bytes: u64 = 0,

    /// `bytes` were just freed. Models freed within one settle window are one release still reaching the OS.
    pub fn record(self: *UnloadMark, now_ms: i64, bytes: u64) void {
        self.bytes = if (now_ms - self.at_ms <= UNLOAD_SETTLE_MS) self.bytes +| bytes else bytes;
        self.at_ms = now_ms;
    }

    /// A load committed into the freed room: those bytes are no longer coming back.
    pub fn consume(self: *UnloadMark, bytes: u64) void {
        self.bytes -|= bytes;
    }
};

pub const monotonicMs = crt.monotonicMs;

const Transformer = handles.Transformer;
const Weights = model_mod.Weights;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const VisionEncoder = handles.VisionEncoder;
const DrafterModel = handles.DrafterModel;
const DflashModel = handles.DflashModel;
const mtp_mod = @import("../../sdk/spec/mtp/mtp.zig");
const HotPrefixCache = handles.HotPrefixCache;
const TokenizeCache = tokenize_cache_mod.TokenizeCache;

/// Lifecycle of an entry. State transitions are guarded by `ModelRegistry.mutex`;
/// the inference thread writes, connection threads read under the same lock and
/// wait on `state_cond` for transitions.
pub const LoadState = enum {
    /// Discovered but never loaded — no GPU memory committed. ensureLoaded
    /// promotes to `.loading` (Phase D).
    unloaded,
    /// Inference thread is faulting weights / building the Transformer.
    /// ensureLoaded callers block on `state_cond`.
    loading,
    /// Live in GPU memory. Refcounted; safe to use for inference.
    ready,
    /// Load failed. `error_name` is populated; ensureLoaded returns
    /// `error.LoadFailed` until the entry resets.
    error_state,
    /// LRU eviction in progress. Refcount must be 0 before the inference
    /// thread enters this state.
    evicting,
};

/// One discovered + possibly-loaded model. The mlx-allocating fields
/// (weights/transformer/vision_encoder/drafter) are optional so a stub
/// entry can exist for `unloaded`/`error_state`/`loading` without faking
/// half-built mlx state.
/// Immutable tokenizer-dependent data, owned by the loaded model. A marker
/// has one lifetime even when different rendered prompts select it.
pub const ReasoningMarker = struct {
    arena: std.heap.ArenaAllocator,
    text: []const u8,
    atomic: ?u32,
    open_candidates: []const u32,
    close_candidates: []const u32,
    suffix: []const rp_mod.SuffixRun,
    tokens: []const u32,

    fn init(gpa: std.mem.Allocator, tok: *const Tokenizer, tb: *const token_mask_mod.TokenBytes, marker: []const u8) !ReasoningMarker {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var open: std.ArrayList(u32) = .empty;
        var close: std.ArrayList(u32) = .empty;
        for (tb.bytes, 0..) |maybe, id| {
            const bytes = maybe orelse continue;
            if (tb.eos_id != null and id == tb.eos_id.?) continue;
            if (rp_mod.openerCandidateBytesMatch(marker, bytes)) try open.append(a, @intCast(id));
            if (std.mem.indexOf(u8, bytes, marker) != null) try close.append(a, @intCast(id));
        }
        const suffixes = try a.alloc(rp_mod.SuffixRun, marker.len);
        @memset(suffixes, .{ .offset = 0, .len = 0 });
        var tokens: std.ArrayList(u32) = .empty;
        for (0..marker.len) |k| {
            const ids = try tok.encode(gpa, marker[k..]);
            defer gpa.free(ids);
            if (ids.len == 0 or ids.len > rp_mod.MAX_FORCED_TOKENS) continue;
            const decoded = try tok.decode(gpa, ids, false);
            defer gpa.free(decoded);
            if (!std.mem.eql(u8, decoded, marker[k..])) continue;
            suffixes[k] = .{ .offset = @intCast(tokens.items.len), .len = @intCast(ids.len) };
            try tokens.appendSlice(a, ids);
        }
        const owned_text = try a.dupe(u8, marker);
        const open_ids = try open.toOwnedSlice(a);
        const close_ids = try close.toOwnedSlice(a);
        const owned_tokens = try tokens.toOwnedSlice(a);
        return .{
            .arena = arena,
            .text = owned_text,
            .atomic = tok.specialTokenId(marker),
            .open_candidates = open_ids,
            .close_candidates = close_ids,
            .suffix = suffixes,
            .tokens = owned_tokens,
        };
    }
};

pub const LoadedModel = struct {
    pub const RemoteCacheMeta = struct {
        layout_key: u64,
        settings_key: u64,
        module_owned: bool,
    };

    allocator: std.mem.Allocator,

    /// Identifier exposed via `/v1/models` and the request `model` field.
    /// Allocator-owned dupe of the discovery id (path basename, e.g.
    /// "gemma-4-e4b-it-4bit"). Also used as the StringHashMap key — the map
    /// stores this slice directly, so it must outlive the entry's presence
    /// in `ModelRegistry.entries`.
    id: []const u8,
    /// Full absolute path on disk. Allocator-owned dupe.
    path: []const u8,
    /// `path` with symlinks resolved, so a request naming the same directory
    /// another way finds this entry (`peekByPath`). Empty when it does not resolve.
    real_path: []const u8 = "",
    /// Hex sha256 of this load's `config.json` for the ablation profile check (`api/ablation.zig` `modelDigest`): taken
    /// once, by the first ablated request. `config_digest_state` 0 = not taken, 1 = being taken, 2 = ready.
    config_digest: [64]u8 = undefined,
    config_digest_state: std.atomic.Value(u8) = .init(0),
    /// This load's `cache/pack_identity.zig` job, started when the load completes (`doLoadOnInferenceThread`).
    pack_identity: ?*@import("../../engines/mlx/cache/pack_identity.zig").Job = null,
    /// Namespace keys for `valkey_tier`, captured at load before the entry is marked ready.
    remote_cache_meta: ?RemoteCacheMeta = null,
    /// Approximate weight bytes on disk (sum of *.safetensors). Used for
    /// pre-load eviction estimates so we don't oversubscribe wired memory.
    bytes_on_disk: ?u64,
    /// `model_type` peeked from config.json at discovery time (allocator-
    /// owned dupe; empty when unknown). Lets /v1/models advertise
    /// arch-derived capabilities — e.g. "bert" → embeddings — while the
    /// entry is still an `.unloaded` stub.
    arch_hint: []const u8,

    discovered: bool = false,
    retired_next: ?*LoadedModel = null,

    // ── Mlx-allocating state. Non-null iff state == .ready (or transitioning
    //    out of .ready via eviction). Owned by this entry; freed in deinit.

    /// Parsed `config.json`. Heap-allocated pointer so the address is stable
    /// across LoadedModel relocations (the registry stores `*LoadedModel`
    /// so the LoadedModel itself never moves, but downstream consumers
    /// borrow `*const ModelConfig` and we want one consistent ownership
    /// pattern across config/tokenizer/chat_config).
    config: ?*ModelConfig,
    weights: ?*Weights,
    transformer: ?*Transformer,
    /// Per-model tokenizer (different vocabularies across models). Phase 05
    /// moves ownership here from main.zig so the tokenizer's lifetime
    /// matches the model's residency.
    tokenizer: ?*Tokenizer,
    /// Per-model chat config — chat templates and EOS-token strings vary
    /// across model families.
    chat_config: ?*ChatConfig,
    vision_encoder: ?*VisionEncoder,
    drafter: ?*DrafterModel,
    /// DFlash block-drafter sidecar. Mutually exclusive with `drafter` by the
    /// loader's config-contract probe; `drafter_path`/`drafter_block_size`
    /// are shared between the two sidecar kinds.
    dflash: ?*DflashModel = null,
    /// Echoed in `/v1/models` so the Swift app can show the drafter checkpoint
    /// path; empty when no drafter is loaded. Allocator-owned dupe.
    drafter_path: []const u8,
    drafter_block_size: u32,
    /// The model's MTP head, when it has one: a Qwen sidecar / in-checkpoint
    /// head auto-loaded from the model dir, or an arch whose head is part of
    /// its own trunk. Null when neither is present.
    mtp: ?*handles.MtpHeadRef = null,
    /// Default draft depth for MTP rounds (CLI `--mtp-max-depth`).
    mtp_depth: u32 = mtp_mod.DEFAULT_DEPTH,
    /// Per-model hot prefix cache — plan 05 drops the module-global hot
    /// cache. `model_id`-keyed isolation falls out of "one cache per
    /// LoadedModel" by construction.
    prefix_cache: ?*HotPrefixCache,
    /// Phase 1 (perf-plan): SSM/conv state snapshot stride during prefill,
    /// in tokens. 0 = disabled (hybrid models bypass the hot prefix cache,
    /// preserving legacy behavior). Non-zero enables multi-turn warm reuse
    /// on hybrid SSM archs. Set by `doLoadOnInferenceThread` from
    /// `LoadParams.ssm_checkpoint_stride`.
    ssm_checkpoint_stride: u32 = 0,
    /// Phase 1: per-request cap on snapshots retained.
    ssm_checkpoint_max: u32 = 16,

    /// Iteration 2 (perf-plan Phase 4 #3): LRU cache of chat-template
    /// render+tokenize results, keyed by a digest of (messages, tools,
    /// flags). Targets the warm-reuse path where Jinja+BPE was
    /// observed at 240 ms on a 1813-tok Gemma prompt — 7× the actual
    /// Metal prefill on a KV-cache hit. Null when --tokenize-cache-entries
    /// is 0 (caller disables for tests / debugging).
    tokenize_cache: ?TokenizeCache = null,

    /// Grammar-mask token-byte table for this model's vocabulary, and the
    /// lock that serializes its lazy build. See `grammarTokenBytes`.
    token_bytes: ?token_mask_mod.TokenBytes = null,
    token_bytes_mutex: std.Io.Mutex = .init,

    /// Stable marker indexes and exact recovery encodings, built lazily under
    /// the token-byte lock and retained until model teardown.
    reasoning_markers: std.ArrayList(*ReasoningMarker) = .empty,

    /// An engine beside MLX serving this model (llama.cpp for a GGUF, the Neural Engine for an MLX pack;
    /// `host/engines/`): the MLX fields stay null. A GGUF's tokenizer and template are the engine's.
    engine: ?*Served = null,
    /// Whether src/sdk/quant/gguf would claim this (unloaded) entry; answered
    /// once, on the first `/v1/models` render.
    mlx_gguf_claim: ?bool = null,
    /// The startup MLX route for --model, including a GGUF folder registered outside discovery.
    launch_mlx_gguf: bool = false,
    /// The served context (`served_context.zig`, its one writer): decided at load, kept across eviction so a reload
    /// under the same key serves the same number.
    served: @import("../../sdk/config/served_context.zig").ServedContext = .{},
    /// The engines whose probe accepts this pack (`model_row_facts.Engines` bits), cached until the Splash pick changes.
    engines: ?u8 = null,
    /// Whether a load would take Splash at the last refresh, even if the draft lives outside this pack.
    splash_takes: bool = false,
    /// The DFlash2 draft that would move this pack to Splash (`models.refreshStubs`).
    splash_offer: ?@import("../engines/served.zig").DraftOffer = null,

    /// A media pack served through its plugin table (`media_jobs/plugin/served.zig`), whatever its modality. When
    /// non-null the MLX/llama fields stay null; freed FIRST in deinit/unloadResident (it owns the bulk of the GPU
    /// memory).
    media_plugin: ?*@import("../media_jobs/plugin/engine.zig").Engine = null,
    /// Model-wide serialization gate for media generation. A gen runs to completion on the inference thread
    /// (the sole mlx caller), so gen-vs-gen is already serial; this flag makes
    /// the in-flight state visible (set around the gen job).
    gen_busy: bool = false,

    /// Requests holding one of the engine's sessions (a llama.cpp sequence, a Neural Engine slot), taken
    /// in `Scheduler.submit`, released in `complete`, both under the scheduler's `queue_mu`. Bounded by
    /// `sessionCapacity`.
    session_claims: u32 = 0,

    // ── Bookkeeping. Updated under `ModelRegistry.mutex`. ──

    /// `keep_resident` in model-settings.json, set by the load that claims the entry and re-read for a resident model by
    /// `refreshKeepResident`: no automatic eviction (caps, idle sweep, RAM preflight) picks this model once `.ready`; an
    /// explicit unload still does.
    keep_resident: bool = false,
    /// The model-settings.json version the last load attempt started under: a failed load is tried again once the file
    /// changes, as the setting that refused it may be fixed.
    settings_seen: u32 = 0,
    /// `followCacheSettings`' place in the edits of `prefix_cache_mem`. Inference thread only.
    cache_mem_seen: u32 = 0,
    /// The `.gguf` its folder serves, the other name the settings file may have for it. Each load looks it up, so that
    /// following an edit resolves no path. Owned.
    gguf_file: ?model_settings.ModelPath = null,
    /// Number of in-flight callers holding a borrowed pointer. Incremented
    /// by `ensureLoaded`, decremented by `release`. Eviction is blocked
    /// while refcount > 0. Atomic so the inference thread can observe it
    /// without re-acquiring the registry mutex inside a tick.
    refcount: std.atomic.Value(u32),
    /// Monotonic clock — bumped on every `release`. Higher = more recent.
    /// LRU eviction picks the lowest among `.ready` entries with
    /// refcount == 0.
    last_used_ns: i64,
    /// `boot`-clock milliseconds at the last `release` (or `markReady` for an
    /// entry that has served nothing yet). `last_used_ns` is a bare ordering
    /// counter and cannot answer "how long has this been idle", which is what
    /// the idle sweep needs. The `boot` clock counts across pmset sleep, so a
    /// model idle when the lid closed is evictable on wake rather than starting
    /// its window over.
    last_used_ms: std.atomic.Value(i64) = std.atomic.Value(i64).init(0),
    /// Resident GPU bytes for this entry (weights + vision + drafter),
    /// summed at load time. Zero for non-`.ready` entries.
    bytes_resident: u64,
    /// MLX bytes the load added, measured at ready: above `bytes_resident` when the model fills its own cache
    /// at load (a plugin's streamed-expert cache), so eviction credits what unloading frees. A media model's are
    /// measured on CUDA only, and again after each job (`noteMediaBytes`).
    bytes_live: u64 = 0,
    /// Sushi's allocator snapshot, protected by the registry mutex.
    sushi_memory: EngineMemory = .{},
    /// Bytes of this model's old prompts that can leave for other work, as the inference thread last published them.
    cache_leaves: std.atomic.Value(u64) = .init(0),
    /// This load fits under the cap only once old prompts leave (`planEvictionsLocked`), which its own thread does.
    load_yields: bool = false,
    /// Set by the load gate for a second engine's pack bigger than the memory cap: the cap never refuses it.
    load_streams: bool = false,
    /// Estimated bytes reserved against `ModelRegistry.reserved_bytes` while
    /// this entry is mid-load (`.loading`). Lets concurrent loaders see this
    /// pending allocation in the budget gate so two loads can't both pass and
    /// oversubscribe GPU memory. Released (zeroed) at markReady/Error/Unloaded.
    load_estimate: u64 = 0,
    /// What the load is doing while `.loading` (`GET /v1/load-progress`).
    load_progress: load_progress.Progress = .{},
    state: LoadState,
    /// Allocator-owned error name when state == .error_state. Echoed in
    /// the `/v1/models` snapshot so clients can see why a load failed
    /// (e.g. "LoadFailed", "MissingVisionWeights"). Null otherwise.
    error_name: ?[]const u8,

    /// Token → bytes table backing the JSON grammar mask, built lazily on this
    /// entry's first schema-constrained request. Its lifetime matches
    /// `tokenizer` exactly: ids only mean bytes in the vocabulary they were
    /// decoded from, so a table borrowed from another resident model masks
    /// the wrong ids. Guarded by `token_bytes_mutex` — connection threads
    /// build it, not the inference thread.
    pub fn grammarTokenBytes(
        self: *LoadedModel,
        gpa: std.mem.Allocator,
        io: std.Io,
    ) !*const token_mask_mod.TokenBytes {
        self.token_bytes_mutex.lockUncancelable(io);
        defer self.token_bytes_mutex.unlock(io);
        return self.tokenBytesLocked(gpa);
    }

    fn tokenBytesLocked(self: *LoadedModel, gpa: std.mem.Allocator) !*const token_mask_mod.TokenBytes {
        if (self.token_bytes) |*tb| return tb;
        const tok = self.tokenizer orelse return error.NoTokenizer;
        log.info("[grammar] building token-byte table for {s} (one-time, ~50ms)\n", .{self.id});
        self.token_bytes = try token_mask_mod.build(gpa, tok);
        return &self.token_bytes.?;
    }

    /// Intern tokenizer-dependent marker data without invalidating references
    /// held by other requests. All entries share the loaded model's lifetime.
    pub fn reasoningMarker(self: *LoadedModel, gpa: std.mem.Allocator, io: std.Io, text: []const u8) !*const ReasoningMarker {
        if (text.len == 0 or text.len > rp_mod.MAX_MARKER_BYTES) return error.UnsupportedReasoningMarker;
        self.token_bytes_mutex.lockUncancelable(io);
        defer self.token_bytes_mutex.unlock(io);
        for (self.reasoning_markers.items) |marker| {
            if (std.mem.eql(u8, marker.text, text)) return marker;
        }
        const tok = self.tokenizer orelse return error.NoTokenizer;
        const tb = try self.tokenBytesLocked(gpa);
        const marker = try self.allocator.create(ReasoningMarker);
        errdefer self.allocator.destroy(marker);
        marker.* = try ReasoningMarker.init(self.allocator, tok, tb, text);
        errdefer marker.arena.deinit();
        try self.reasoning_markers.append(self.allocator, marker);
        return marker;
    }

    /// Requests the engine beside MLX runs at once (its sessions); null on MLX (no claim).
    pub fn sessionCapacity(self: *const LoadedModel) ?u32 {
        const e = self.engine orelse return null;
        return e.info.max_concurrent;
    }

    /// A drafter is loaded: the GPU's (Gemma assistant or DFlash), or the engine's (its dir in `drafter_path`).
    pub fn hasDrafter(self: *const LoadedModel) bool {
        return self.drafter != null or self.dflash != null or (self.engine != null and self.drafter_path.len > 0);
    }

    /// Served by an engine that is not MLX (no Transformer, no MLX memory).
    pub fn engineBacked(self: *const LoadedModel) bool {
        return self.engine != null;
    }

    /// The engine beside MLX serving it; null on MLX.
    pub fn engineKind(self: *const LoadedModel) ?@import("../engines/served.zig").Kind {
        return if (self.engine) |e| e.kind else null;
    }

    pub fn residentBytes(self: *const LoadedModel) u64 {
        return @max(self.bytes_resident, self.sushi_memory.active);
    }

    /// The Metal bill of an engine outside MLX's allocator. No engine callback under the registry lock.
    fn otherMetalBytes(self: *const LoadedModel) u64 {
        return switch (self.engineKind() orelse return 0) {
            .llama, .splash, .sushi => self.residentBytes(),
            .mlx, .ane, .plugin => 0,
        };
    }

    /// Its engine renders its own chat prompt (`Caps.owns_template`): a continuation has nowhere to go.
    pub fn engineOwnsTemplate(self: *const LoadedModel) bool {
        const e = self.engine orelse return false;
        return e.caps().owns_template;
    }

    /// Served by a GGUF engine (llama.cpp): it reads its mmapped file and allocates outside MLX.
    pub fn servesGguf(self: *const LoadedModel) bool {
        const e = self.engine orelse return false;
        return e.kind == .llama;
    }

    pub fn closeEngine(self: *LoadedModel) void {
        self.session_claims = 0;
        const e = self.engine orelse return;
        e.close();
        self.engine = null;
    }

    /// Free all owned state. Safe to call regardless of `state` — null
    /// model fields are skipped. Mlx-allocating fields are freed in
    /// drafter → vision → transformer → weights order to mirror the
    /// dependency chain in `Scheduler.deinit`. Note: mlx-allocating frees
    /// must run on the scheduler's inference thread (thread-local GPU
    /// stream); the caller arranges this via `unloadResident` invoked
    /// from the inference thread before registry teardown.
    pub fn deinit(self: *LoadedModel) void {
        self.closeEngine();
        if (self.media_plugin) |e| {
            e.deinit();
            self.media_plugin = null;
        }
        self.gen_busy = false;
        mlx_engine.api().free_model_state(self);
        self.releaseTokenizerState();
        if (self.chat_config) |cc| {
            cc.deinit();
            self.allocator.destroy(cc);
            self.chat_config = null;
        }
        if (self.config) |c| {
            c.deinit(self.allocator);
            self.allocator.destroy(c);
            self.config = null;
        }
        if (self.error_name) |n| self.allocator.free(n);
        if (self.drafter_path.len > 0) self.allocator.free(self.drafter_path);
        if (self.arch_hint.len > 0) self.allocator.free(self.arch_hint);
        self.allocator.free(self.id);
        self.allocator.free(self.path);
        if (self.real_path.len > 0) self.allocator.free(self.real_path);
        self.setGgufFile(null);
    }

    pub fn setGgufFile(self: *LoadedModel, file: ?model_settings.ModelPath) void {
        if (self.gguf_file) |f| f.deinit(self.allocator);
        self.gguf_file = file;
    }

    /// Free tokenizer-dependent CPU state (`token_bytes`, `reasoning_markers`,
    /// `tokenizer`, `tokenize_cache`). Called on unload (refcount == 0, no
    /// `.unloaded` reader touches these) as well as reload and teardown.
    pub fn releaseTokenizerState(self: *LoadedModel) void {
        if (self.token_bytes) |*tb| {
            // Decoded from `tokenizer`'s vocabulary — same lifetime, freed
            // first so the table never outlives the ids it describes.
            tb.deinit();
            self.token_bytes = null;
        }
        for (self.reasoning_markers.items) |marker| {
            marker.arena.deinit();
            self.allocator.destroy(marker);
        }
        self.reasoning_markers.clearAndFree(self.allocator);
        if (self.tokenizer) |tok| {
            tok.deinit();
            self.allocator.destroy(tok);
            self.tokenizer = null;
        }
        if (self.tokenize_cache) |*tc| {
            tc.deinit();
            self.tokenize_cache = null;
        }
    }

    /// Free the CPU-only state `unloadResident` retains (`chat_config`, `config`)
    /// plus any tokenizer state still attached. A reload installs a fresh set
    /// over the retained one, so every install site calls this first. Idempotent.
    ///
    /// READER CONTRACT: this runs on the inference thread, OFF the registry
    /// mutex, with the entry `.loading`. So the mutex alone does not make a
    /// read of `config`/`chat_config` safe — a reader holding no refcount must
    /// take the mutex AND skip them while `.loading`.
    /// Free MLX-allocating state plus tokenizer state, leaving `config`, `chat_config`, and the
    /// discovery stub intact: eviction keeps the entry `.unloaded` for later listing and reload. Inference thread.
    pub fn unloadResident(self: *LoadedModel) void {
        mlx_engine.api().unload_resident(self);
    }

    pub fn releaseRetainedCpuState(self: *LoadedModel) void {
        // The reader contract is only sound while one of these holds: the entry
        // is mid-reload, or it has never published CPU state at all (the boot
        // load installs into a fresh stub before the listener binds, where this
        // is a no-op). Anything that later reloads an entry without claiming
        // `.loading` would make every guarded reader a use-after-free, so fail
        // loudly here rather than silently there.
        std.debug.assert(self.state == .loading or self.config == null);
        self.releaseTokenizerState();
        if (self.chat_config) |cc| {
            cc.deinit();
            self.allocator.destroy(cc);
            self.chat_config = null;
        }
        if (self.config) |c| {
            c.deinit(self.allocator);
            self.allocator.destroy(c);
            self.config = null;
        }
    }
};

/// Snapshot of a single entry, returned by `ModelRegistry.snapshot` for
/// the `/v1/models` JSON listing. All slices are borrowed from the
/// underlying entry — caller must finish reading before the snapshot slice
/// is freed (registry mutex protects entry lifetime; snapshot is taken
/// under the lock so the data won't disappear under the caller).
pub const ModelStatus = struct {
    id: []const u8,
    loaded: bool,
    bytes_resident: u64,
    bytes_on_disk: ?u64,
    last_used_ns: i64,
    state: []const u8,
    error_name: ?[]const u8,

    pub fn stateName(s: LoadState) []const u8 {
        return switch (s) {
            .unloaded => "unloaded",
            .loading => "loading",
            .ready => "ready",
            .error_state => "error",
            .evicting => "evicting",
        };
    }
};

/// A cold load must fit both limits. File-backed GGUF pages already count as
/// reclaimable RAM, but unloading a GPU-backed GGUF still frees Metal space.
pub const LoadRoom = struct {
    ram: u64,
    metal: u64 = std.math.maxInt(u64),

    pub fn available(self: LoadRoom) u64 {
        return @min(self.ram, self.metal);
    }

    pub fn afterPrompts(self: LoadRoom, bytes: u64) LoadRoom {
        return .{ .ram = self.ram +| bytes, .metal = self.metal +| bytes };
    }

    pub fn afterUnload(self: LoadRoom, model: *const LoadedModel) LoadRoom {
        const gpu = if ((model.engineKind() orelse .mlx) == .mlx) model.bytes_resident else model.otherMetalBytes();
        return .{
            .ram = if (model.servesGguf()) self.ram else self.ram +| model.residentBytes(),
            .metal = self.metal +| gpu,
        };
    }
};

/// Registry of all discovered + loaded models. One instance per server.
///
/// Lifecycle:
///   1. `init` is called from `serve()`, given an owned `DiscoveryResult`
///      (or null for the legacy single-model case). Pre-populates `.unloaded`
///      stubs for every discovered id so `/v1/models` and `ensureLoaded`
///      can address them by name from t0.
///   2. `serve()` chooses a default model (from `--model` or the first
///      discovered) and (Phase B) hands its load spec to the scheduler.
///      On success the entry transitions `.unloaded` → `.loading` → `.ready`.
///   3. Per-request handlers (Phase C) call `ensureLoaded(scheduler, id)`
///      and `release`. The borrowed `*LoadedModel` is valid until `release`.
///   4. `deinit` tears down every entry; the discovery result is freed.
pub const ModelRegistry = struct {
    allocator: std.mem.Allocator,
    io: std.Io,

    /// Owned discovery (or null when `--model-dir` wasn't passed and the
    /// server was started with just `--model`). When null, `entries` still
    /// holds one synthetic entry for the loaded model so the rest of the
    /// API works uniformly.
    discovery: ?model_discovery.DiscoveryResult,

    /// Map of id → entry. Keys are borrowed from `LoadedModel.id`; entries
    /// are heap-allocated and owned by the registry. Iteration order isn't
    /// guaranteed; snapshot sorts by `last_used_ns` desc for stable output.
    entries: std.StringHashMap(*LoadedModel),

    // Requests can borrow entry pointers and ids until shutdown.
    retired: ?*LoadedModel = null,
    rescan_mutex: std.Io.Mutex = .init,

    /// Default model id used when a request doesn't specify `model` (or
    /// specifies the literal "mlx-serve"). Borrowed from the corresponding
    /// entry's `id`; valid for the registry's lifetime.
    default_id: []const u8,
    /// The default came from a headless load, not `--model` or an explicit
    /// `setDefault`, so it follows the latest chat-capable load.
    default_promoted: bool = false,

    /// Cap on `.ready` entries. ensureLoaded evicts before exceeding.
    max_resident_models: u32,
    /// Cap on summed bytes_resident across `.ready` entries.
    /// 0 disables the byte cap (count cap still applies).
    max_resident_mem: u64,
    /// When non-null, `server.idleEvictLoop` evicts `.ready` entries with
    /// refcount == 0 whose `last_used_ms` is older than this window. Read
    /// there, not here — the registry only carries the setting.
    idle_evict_secs: ?u32,
    /// The model-settings.json the request path keeps (`server.zig` sets it), for `refreshKeepResident` and to retry a
    /// failed load after an edit; null = a pin changes only at a load, a failure stays until a rescan.
    pin_settings: ?*model_settings.Cache = null,

    mutex: std.Io.Mutex,
    /// Broadcast whenever an entry's `state` changes. Connection threads
    /// blocked in `ensureLoaded` (on a `.loading`/`.evicting` entry) wake
    /// here. The mutex is the predicate; the cond-var is the wake signal.
    state_cond: std.Io.Condition,
    /// Bumped by every entry added and every state change (`/props`
    /// `registry_generation`): a client re-reads `/v1/models` only when it moved.
    generation: std.atomic.Value(u64) = .init(0),

    /// Running sum of `bytes_resident` across `.ready` entries. Updated
    /// under `mutex` on every state transition.
    current_resident_bytes: u64,
    /// Sum of `load_estimate` across entries that are mid-load (`.loading`).
    /// Counted alongside `current_resident_bytes` in the eviction gate so an
    /// in-flight load is visible to a concurrent loader — without this, two
    /// loads can both read a stale (pre-commit) resident total, both skip
    /// eviction, and oversubscribe GPU memory (→ Metal OOM crash).
    reserved_bytes: u64,
    /// Monotonic counter feeding `LoadedModel.last_used_ns`. We avoid
    /// reading the wall clock under the mutex; ordering is all the LRU
    /// pick needs.
    lru_clock: i64,

    /// Create the registry. Takes ownership of `discovery` (if non-null)
    /// and pre-populates entries from it.
    ///
    /// Caller responsibilities:
    ///   * Choose `default_id` so it matches either a discovered model id
    ///     or a freshly-registered synthetic entry (`registerEntry`).
    ///   * Call `registerEntry` for the loaded `--model` *before* using the
    ///     registry if it wasn't already in `discovery`.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        discovery: ?model_discovery.DiscoveryResult,
        max_resident_models: u32,
        max_resident_mem: u64,
        idle_evict_secs: ?u32,
    ) !*ModelRegistry {
        const self = try allocator.create(ModelRegistry);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .discovery = discovery,
            .entries = std.StringHashMap(*LoadedModel).init(allocator),
            .default_id = "",
            .max_resident_models = if (max_resident_models == 0) 1 else max_resident_models,
            .max_resident_mem = max_resident_mem,
            .idle_evict_secs = idle_evict_secs,
            .mutex = .init,
            .state_cond = .init,
            .current_resident_bytes = 0,
            .reserved_bytes = 0,
            .lru_clock = 0,
        };

        // Pre-populate `.unloaded` stubs for every discovered model. The
        // scheduler's load path (Phase B/D) will promote one of these to
        // `.ready` during startup, and `ensureLoaded` may promote others
        // on-demand. Allocation failures here roll back any partial
        // entries via errdefer so we don't leak strings on OOM.
        if (discovery) |d| {
            errdefer self.deinitInternal();
            for (d.models) |m| {
                const stub = try self.registerStubWithArch(m.id, m.path, m.bytes_on_disk, m.model_type);
                stub.discovered = true;
            }
        }

        return self;
    }

    /// Frees everything the registry owns. Safe regardless of `state` on
    /// each entry. Called once at server shutdown after the scheduler has
    /// joined (so the inference thread isn't mid-load).
    pub fn deinit(self: *ModelRegistry) void {
        self.deinitInternal();
        self.allocator.destroy(self);
    }

    fn deinitInternal(self: *ModelRegistry) void {
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            entry.deinit();
            self.allocator.destroy(entry);
        }
        self.entries.deinit();
        while (self.retired) |entry| {
            self.retired = entry.retired_next;
            entry.deinit();
            self.allocator.destroy(entry);
        }

        if (self.discovery) |*d| d.deinit();
    }

    /// Insert an `.unloaded` stub for a model. Returns the heap-allocated
    /// entry; ownership stays with the registry. id and path are duped so
    /// caller buffers can be transient.
    ///
    /// Used by `init` for discovery and by `serve()` to register the
    /// loaded `--model` when it wasn't in `--model-dir`.
    pub fn registerStub(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64) !*LoadedModel {
        return self.registerStubWithArch(id, path, bytes_on_disk, "");
    }

    /// `registerStub` variant carrying the discovery-peeked `model_type` so
    /// the stub can advertise arch-derived capabilities before loading.
    pub fn registerStubWithArch(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64, arch_hint: []const u8) !*LoadedModel {
        if (self.entries.get(id) != null) return error.DuplicateId;

        const stub = try self.allocator.create(LoadedModel);
        errdefer self.allocator.destroy(stub);
        const id_owned = try self.allocator.dupe(u8, id);
        errdefer self.allocator.free(id_owned);
        const path_owned = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(path_owned);
        const arch_owned: []const u8 = if (arch_hint.len > 0) try self.allocator.dupe(u8, arch_hint) else "";
        errdefer if (arch_owned.len > 0) self.allocator.free(arch_owned);
        const real_owned = model_discovery.realPathOrEmpty(self.io, self.allocator, path);
        errdefer if (real_owned.len > 0) self.allocator.free(real_owned);

        stub.* = .{
            .allocator = self.allocator,
            .id = id_owned,
            .path = path_owned,
            .real_path = real_owned,
            .bytes_on_disk = bytes_on_disk,
            .arch_hint = arch_owned,
            .config = null,
            .weights = null,
            .transformer = null,
            .tokenizer = null,
            .chat_config = null,
            .vision_encoder = null,
            .drafter = null,
            .drafter_path = "",
            .drafter_block_size = 0,
            .prefix_cache = null,
            .refcount = std.atomic.Value(u32).init(0),
            .last_used_ns = 0,
            .last_used_ms = std.atomic.Value(i64).init(0),
            .bytes_resident = 0,
            .state = .unloaded,
            .error_name = null,
        };

        // putNoClobber so we surface a stronger error than overwrite — the
        // earlier `entries.get` guard makes this defensive.
        try self.entries.putNoClobber(stub.id, stub);
        _ = self.generation.fetchAdd(1, .monotonic);
        return stub;
    }

    /// A direct --model launch should keep an existing discovery entry. When
    /// only an external engine knows the pack, the legacy config used by the
    /// host may say "unknown" even though discovery knows its architecture.
    pub fn entryForDir(self: *ModelRegistry, id: []const u8, path: []const u8, external_engine: bool) !*LoadedModel {
        if (self.peek(id)) |e| return e;
        if (self.peekByPath(path)) |e| return e;
        if (!external_engine) return self.registerStub(id, path, null);
        const probe = model_discovery.probeModelDir(self.io, self.allocator, path) catch
            return self.registerStub(id, path, null);
        defer self.allocator.free(probe.model_type);
        return self.registerStubWithArch(id, path, null, probe.model_type);
    }

    /// The entry a `--model` GGUF file boots as: the discovered entry that serves it (its folder, when the folder picks
    /// this file), else a new stub under `id`, or under the file's own name when `id` is another path's.
    pub fn entryForFile(self: *ModelRegistry, id: []const u8, path: []const u8, bytes_on_disk: ?u64) !*LoadedModel {
        if (self.peekByPath(path)) |e| return e;
        return self.registerStub(id, path, bytes_on_disk) catch |err| switch (err) {
            error.DuplicateId => self.registerStub(std.fs.path.basename(path), path, bytes_on_disk),
            else => err,
        };
    }

    /// Register-by-path (/v1/load-model with an absolute path): validate
    /// `abs_path` exactly like discovery would (config.json, supported
    /// model_type + quant mode) and insert an `.unloaded` stub keyed by the
    /// directory basename, carrying the arch hint and weight bytes. An
    /// existing entry with that id wins — same id means same model in the
    /// registry's world, and we never re-point a live entry's path. Returns
    /// the entry's stable id slice (owned by the registry).
    ///
    /// Exists for models OUTSIDE the --model-dir scan: the app auto-downloads
    /// a small embedding encoder and registers it here no matter which org
    /// dir the chat model (and thus --model-dir) points at. `id` null names
    /// the entry after the basename (a `.gguf` file without its extension, as
    /// `--model` names it).
    pub fn registerByPath(self: *ModelRegistry, io: std.Io, abs_path: []const u8, id: ?[]const u8) ![]const u8 {
        var trimmed = abs_path;
        while (trimmed.len > 0 and trimmed[trimmed.len - 1] == '/') trimmed = trimmed[0 .. trimmed.len - 1];
        const base = std.fs.path.basename(trimmed);
        if (base.len == 0) return error.InvalidModelPath;
        const stem = if (std.mem.endsWith(u8, base, ".gguf") and base.len > ".gguf".len) base[0 .. base.len - ".gguf".len] else base;
        var hub_buf: [256]u8 = undefined;
        const reg_id = id orelse model_mod.hubCacheRepoId(&hub_buf, trimmed) orelse stem;

        // Fast path: already registered (discovered, --model, or a previous
        // register-by-path). No filesystem touch.
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            if (self.entries.get(reg_id)) |existing| return existing.id;
        }

        // A discovery entry may hold this path under an org/name id whose
        // basename differs — resolve by path before probing the filesystem.
        if (self.peekByPath(trimmed)) |existing| return existing.id;

        const probe = try model_discovery.probeModelDir(io, self.allocator, trimmed);
        defer self.allocator.free(probe.model_type);

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // Re-check under the lock — another conn thread may have raced us.
        if (self.entries.get(reg_id)) |existing| return existing.id;
        const stub = try self.registerStubWithArch(reg_id, trimmed, probe.bytes_on_disk, probe.model_type);
        return stub.id;
    }

    /// Set the default model id used for requests that omit `model` or
    /// pass the literal "mlx-serve". The id must already exist (via
    /// `registerStub`); caller borrows the entry's own `id` slice so the
    /// pointer is stable for the registry's lifetime. Locked: besides the
    /// single-threaded boot callers, `/v1/load-model` `"default": true`
    /// re-points this from conn threads while others read it.
    pub fn setDefault(self: *ModelRegistry, id: []const u8) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const entry = self.entries.get(id) orelse return error.UnknownModelId;
        self.default_id = entry.id;
        self.default_promoted = false;
    }

    /// Look up an entry by its on-disk path (trailing slashes ignored).
    /// Same read-only contract as `peek`. Exists so the `--model` path and
    /// register-by-path flows reuse a discovery entry even when their
    /// basename-derived id differs from the discovered `org/name` id —
    /// two ids for one path would let the same weights load twice.
    pub fn peekByPath(self: *ModelRegistry, path: []const u8) ?*LoadedModel {
        {
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const real = model_discovery.realPathInto(self.io, path, &buf);
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.findDirLocked(path, real)) |e| return e;
        }
        // A GGUF pack is registered by its folder; a client (the app) names the `.gguf` inside it, or inside its
        // quant folder. Only the file the folder serves: another quant beside it is a model of its own.
        if (std.mem.endsWith(u8, path, ".gguf")) if (std.fs.path.dirname(path)) |dir| {
            if (self.peekByPath(dir)) |e| if (self.folderServes(e.path, path)) return e;
            if (std.fs.path.dirname(dir)) |repo| if (self.peekByPath(repo)) |e| if (self.folderServes(e.path, path)) return e;
        };
        return null;
    }

    fn folderServes(self: *ModelRegistry, folder: []const u8, file: []const u8) bool {
        const pick = gguf_files.resolveGgufFile(self.io, self.allocator, folder) catch return false;
        defer self.allocator.free(pick);
        var a: [std.fs.max_path_bytes]u8 = undefined;
        var b: [std.fs.max_path_bytes]u8 = undefined;
        const ra = a[0 .. std.Io.Dir.realPathFileAbsolute(self.io, pick, &a) catch return false];
        const rb = b[0 .. std.Io.Dir.realPathFileAbsolute(self.io, file, &b) catch return false];
        return std.mem.eql(u8, ra, rb);
    }

    /// The entry holding this folder under any spelling: the same path, or a symlink either way round
    /// (`real` from `realPathInto`). Caller holds `mutex`.
    fn findDirLocked(self: *ModelRegistry, path: []const u8, real: []const u8) ?*LoadedModel {
        if (std.mem.trimEnd(u8, path, "/").len == 0) return null;
        var it = self.entries.valueIterator();
        while (it.next()) |e| if (model_discovery.sameDir(e.*.path, e.*.real_path, path, real)) return e.*;
        return null;
    }

    fn canRetireLocked(self: *ModelRegistry, entry: *LoadedModel) bool {
        return entry.discovered and (entry.state == .unloaded or entry.state == .error_state) and
            entry.refcount.load(.acquire) == 0 and
            (self.default_promoted or !std.mem.eql(u8, self.default_id, entry.id));
    }

    /// Check paths outside the registry lock and keep entries on ambiguous filesystem errors.
    fn missingStubs(self: *ModelRegistry, candidates: *std.ArrayList(*LoadedModel)) !void {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            var it = self.entries.valueIterator();
            while (it.next()) |entry| {
                if (self.canRetireLocked(entry.*)) try candidates.append(self.allocator, entry.*);
            }
        }
        var missing: usize = 0;
        for (candidates.items) |entry| {
            std.Io.Dir.cwd().access(self.io, entry.path, .{}) catch |err| {
                if (err == error.FileNotFound) {
                    candidates.items[missing] = entry;
                    missing += 1;
                }
            };
        }
        candidates.shrinkRetainingCapacity(missing);
    }

    /// Refresh the discovery roots, retiring missing inactive stubs and adding new ones.
    /// The return value counts additions only.
    pub fn rescan(self: *ModelRegistry) !u32 {
        const roots = if (self.discovery) |d| d.roots else &.{};
        if (roots.len == 0) return 0;
        self.rescan_mutex.lockUncancelable(self.io);
        defer self.rescan_mutex.unlock(self.io);
        var missing: std.ArrayList(*LoadedModel) = .empty;
        defer missing.deinit(self.allocator);
        try self.missingStubs(&missing);
        var found = try model_discovery.discoverModelsMany(self.io, self.allocator, roots);
        defer found.deinit();
        // Resolved before the lock: a registered spelling of the folder may differ.
        const reals = try self.allocator.alloc([]const u8, found.models.len);
        defer {
            for (reals) |r| if (r.len > 0) self.allocator.free(r);
            self.allocator.free(reals);
        }
        for (found.models, reals) |m, *r| r.* = model_discovery.realPathOrEmpty(self.io, self.allocator, m.path);
        var added: u32 = 0;
        var cleared: u32 = 0;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (missing.items) |entry| {
            if (!self.canRetireLocked(entry)) continue;
            if (std.mem.eql(u8, self.default_id, entry.id)) {
                self.default_id = "";
                self.default_promoted = false;
            }
            _ = self.entries.remove(entry.id);
            entry.retired_next = self.retired;
            self.retired = entry;
            _ = self.generation.fetchAdd(1, .monotonic);
        }
        for (found.models, reals) |m, real| {
            if (self.entries.get(m.id)) |e| {
                if (e.state == .error_state and std.mem.eql(u8, e.path, m.path)) {
                    self.markUnloadedLocked(e);
                    e.bytes_on_disk = m.bytes_on_disk;
                    cleared += 1;
                }
                continue;
            }
            if (self.findDirLocked(m.path, real) != null) continue;
            const stub = try self.registerStubWithArch(m.id, m.path, m.bytes_on_disk, m.model_type);
            stub.discovered = true;
            added += 1;
        }
        if (cleared > 0) log.info("[registry] rescan cleared {d} failed load(s)\n", .{cleared});
        return added;
    }

    /// Look up an entry by id without taking a refcount. Returns null if
    /// the id is unknown. Callers that intend to use the entry for
    /// inference MUST go through `ensureLoaded` instead — this is for read-
    /// only paths (e.g. `/v1/models` listing, log lines).
    ///
    /// The lock is dropped before this returns, so the RESULT is only good
    /// for id/path identity. Reading the entry's retained CPU state needs
    /// `peekLocked` under one unbroken hold — see
    /// `LoadedModel.releaseRetainedCpuState`.
    pub fn peek(self: *ModelRegistry, id: []const u8) ?*LoadedModel {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.peekLocked(id);
    }

    /// `peek` for a caller that already holds `mutex` and must read the
    /// entry's `state` and its retained CPU state without the two drifting
    /// apart. Caller holds `mutex`.
    pub fn peekLocked(self: *ModelRegistry, id: []const u8) ?*LoadedModel {
        return self.entries.get(id);
    }

    /// Resolve `id_or_empty` ("" or "mlx-serve" → default) to the entry.
    /// Pure ID resolution; does not touch state or refcounts. Returns
    /// `error.UnknownModelId` if the id isn't registered or
    /// `error.NoDefaultModel` if `id_or_empty` is empty AND no default is
    /// set. The returned pointer is borrowed; valid for the registry's
    /// lifetime.
    pub fn resolveEntry(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.resolveEntryLocked(id_or_empty);
    }

    fn resolveEntryLocked(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        const id = if (id_or_empty.len == 0 or std.mem.eql(u8, id_or_empty, "mlx-serve"))
            self.default_id
        else
            id_or_empty;
        if (id.len == 0) return error.NoDefaultModel;
        return self.entries.get(id) orelse error.UnknownModelId;
    }

    /// Resolve `id` (or the default when `id` is null/empty/"mlx-serve")
    /// to a refcounted `*LoadedModel`. Phase A skeleton: succeeds only on
    /// already-`.ready` entries and waits out `.loading`/`.evicting`
    /// transitions; returns `error.NotLoaded` for `.unloaded` and
    /// `error.LoadFailed` for `.error_state`. Phase D's cold-load path
    /// lives on `Scheduler.ensureLoaded` (which calls into this fast-path
    /// first; on `error.NotLoaded` it triggers a load on the inference
    /// thread and re-enters here when the entry transitions to `.ready`).
    ///
    /// Caller MUST call `release(lm)` once done with the returned pointer.
    pub fn ensureLoaded(self: *ModelRegistry, id_or_empty: []const u8) !*LoadedModel {
        const settings: u32 = if (self.pin_settings) |s| blk: {
            s.refreshNow(io_util.local(self.io)); // outside `mutex`: it reads the file
            break :blk s.version();
        } else 0;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const entry = try self.resolveEntryLocked(id_or_empty);

        while (true) {
            switch (entry.state) {
                .ready => {
                    _ = entry.refcount.fetchAdd(1, .acq_rel);
                    return entry;
                },
                .loading, .evicting => {
                    self.state_cond.waitUncancelable(self.io, &self.mutex);
                    continue;
                },
                .error_state => {
                    if (entry.settings_seen == settings) return loadErrorFromName(entry.error_name);
                    self.markUnloadedLocked(entry);
                },
                .unloaded => {
                    entry.settings_seen = settings;
                    return error.NotLoaded;
                },
            }
        }
    }

    /// An entry's state changed: wake the waiters and move the generation.
    fn stateChanged(self: *ModelRegistry) void {
        _ = self.generation.fetchAdd(1, .monotonic);
        self.state_cond.broadcast(self.io);
    }

    /// Phase D: claim the right to perform a cold load for `entry`. Caller
    /// MUST already hold `mutex`. Transitions `.unloaded` → `.loading` and
    /// broadcasts so any other ensureLoaded callers join the wait. Returns
    /// false if the entry isn't in `.unloaded` state (someone else is
    /// already loading it, or it's already ready/error). On false, the
    /// caller should re-check state and wait or fast-path.
    pub fn tryBeginLoadLocked(self: *ModelRegistry, entry: *LoadedModel) bool {
        if (entry.state != .unloaded) return false;
        entry.state = .loading;
        self.stateChanged();
        return true;
    }

    /// Phase D: roll back a failed load attempt back to `.unloaded` so a
    /// later request can retry. Caller holds `mutex`. The entry's resident
    /// fields should already be cleaned up (or never installed) before
    /// calling.
    pub fn markUnloadedLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        self.releaseReservationLocked(entry);
        entry.state = .unloaded;
        entry.bytes_resident = 0;
        entry.bytes_live = 0;
        entry.sushi_memory = .{};
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = null;
        self.stateChanged();
    }

    /// Phase D: begin evicting `entry`. Caller holds `mutex`. Subsequent
    /// ensureLoaded callers wait on `.evicting`. Returns immediately;
    /// caller MUST call `waitForRefcountZeroLocked` to drain readers
    /// before freeing GPU memory.
    pub fn markEvictingLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        std.debug.assert(entry.state == .ready);
        entry.state = .evicting;
        self.stateChanged();
    }

    /// Phase D: block until `entry.refcount == 0`. Caller holds `mutex`.
    /// Wakes when any `release` lands on a zero refcount.
    pub fn waitForRefcountZeroLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        while (entry.refcount.load(.acquire) != 0) {
            self.state_cond.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// Phase D: finalize an eviction after `unloadResident()` has been
    /// called on the inference thread. Caller holds `mutex`. Updates the
    /// summed-bytes accounting and flips state to `.unloaded`.
    pub fn finalizeEvictionLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        // bytes_resident was zeroed by unloadResident already; we still
        // subtract its previous accounting here. Because we already
        // synced `current_resident_bytes` at markReady time, just clear.
        // Defensive: cap subtraction at zero in case of double-call.
        // (unloadResident sets bytes_resident=0 itself, so we tracked the
        // pre-eviction value externally — pass-through here is a no-op.)
        entry.state = .unloaded;
        entry.error_name = null;
        self.stateChanged();
    }

    /// Phase D: count of currently-loaded (`.ready` or `.evicting`) entries.
    /// Caller holds `mutex`. Used by the cap-check before starting a load.
    pub fn countLoadedLocked(self: *const ModelRegistry) u32 {
        var n: u32 = 0;
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state == .ready or entry.state == .evicting) n += 1;
        }
        return n;
    }

    /// A transcription's aligner and diarizer take no slot under
    /// `max_resident_models`: they serve no request of their own. Their memory
    /// is billed like any model's.
    fn takesSlot(entry: *const LoadedModel) bool {
        return !model_discovery.isTranscriptionCompanion(entry.arch_hint);
    }

    /// A ready companion nobody holds or pins, once no ready model that transcribes with one is left:
    /// taking no slot, nothing else would free it. Nemotron Transcribe times and diarizes itself. Caller holds `mutex`.
    pub fn pickOrphanCompanionLocked(self: *ModelRegistry) ?*LoadedModel {
        var orphan: ?*LoadedModel = null;
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            if (takesSlot(entry)) {
                const cfg = entry.config orelse continue;
                if (cfg.qwen_audio != null or cfg.speech() != null) return null;
            } else if (entry.refcount.load(.acquire) == 0 and !entry.keep_resident) orphan = entry;
        }
        return orphan;
    }

    /// Resident and loading entries that take a slot, `exclude_id` aside.
    /// Caller holds `mutex`.
    fn countSlotsLocked(self: *const ModelRegistry, exclude_id: []const u8) u32 {
        var n: u32 = 0;
        var it = self.entries.valueIterator();
        while (@constCast(&it).next()) |entry_ptr| {
            const entry = entry_ptr.*;
            const held = entry.state == .ready or entry.state == .evicting or
                (entry.state == .loading and !std.mem.eql(u8, entry.id, exclude_id));
            if (held and takesSlot(entry)) n += 1;
        }
        return n;
    }

    /// Phase D: subtract `bytes` from the resident accounting. Caller holds
    /// `mutex`. Used after `unloadResident()` to keep `current_resident_bytes`
    /// in sync with the actual GPU footprint.
    pub fn accountEvictedLocked(self: *ModelRegistry, bytes: u64) void {
        if (self.current_resident_bytes >= bytes) {
            self.current_resident_bytes -= bytes;
        } else {
            self.current_resident_bytes = 0;
        }
    }

    /// Release a borrowed pointer obtained from `ensureLoaded`. Decrements
    /// the refcount and bumps `last_used_ns` so LRU picks an older entry
    /// over this one next. Wakes anyone waiting on eviction.
    pub fn release(self: *ModelRegistry, lm: *LoadedModel) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.lru_clock += 1;
        lm.last_used_ns = self.lru_clock;
        lm.last_used_ms.store(io_util.nowMsMonotonic(self.io), .release);
        self.releaseRefLocked(lm);
    }

    /// Release a borrow taken for a STATUS read, leaving both recency stamps
    /// alone. A poll is not use: the app's tray polls `/props` every 3s, so
    /// stamping here pins every resident model against `--idle-evict-secs`
    /// forever and the sweep never fires. The refcount protocol is unchanged,
    /// so the pointer is still protected for as long as the caller holds it.
    pub fn releaseStatus(self: *ModelRegistry, lm: *LoadedModel) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.releaseRefLocked(lm);
    }

    /// Shared tail of `release` and `releaseStatus`. Caller holds `mutex`.
    fn releaseRefLocked(self: *ModelRegistry, lm: *LoadedModel) void {
        const prev = lm.refcount.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        // Broadcast so an evictor waiting for refcount == 0 wakes.
        if (prev == 1) self.state_cond.broadcast(self.io);
    }

    /// Pick the least-recently-used `.ready` entry whose refcount is 0,
    /// excluding `exclude_id` (typically the entry the caller is about to
    /// load — never evict ourselves). Returns null if no evictable entry
    /// exists. Caller holds `mutex`.
    pub fn pickLruEvictable(self: *ModelRegistry, exclude_id: []const u8, slot_only: bool) ?*LoadedModel {
        return self.pickLru(exclude_id, if (slot_only) .slot else .any);
    }

    /// `pickLruEvictable` over media packs only (`media_plugin`). Caller holds `mutex`.
    pub fn pickLruMedia(self: *ModelRegistry) ?*LoadedModel {
        return self.pickLru("", .media);
    }

    fn pickLru(self: *ModelRegistry, exclude_id: []const u8, which: enum { any, slot, media }) ?*LoadedModel {
        var best: ?*LoadedModel = null;
        var best_used: i64 = std.math.maxInt(i64);
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state != .ready) continue;
            if (entry.refcount.load(.acquire) != 0 or entry.keep_resident) continue;
            if (std.mem.eql(u8, entry.id, exclude_id)) continue;
            switch (which) {
                .any => {},
                .slot => if (!takesSlot(entry)) continue,
                .media => if (entry.media_plugin == null) continue,
            }
            if (mlx_engine.api().holds_pair(entry.path)) continue;
            if (entry.last_used_ns < best_used) {
                best_used = entry.last_used_ns;
                best = entry;
            }
        }
        return best;
    }

    /// Is this entry idle-evictable right now: resident, nobody holding it,
    /// and untouched for at least `window_ms`. The sweep's pick and its commit
    /// both ask THIS, so the two can never drift apart. Caller holds `mutex`.
    pub fn idleEvictable(entry: *LoadedModel, now_ms: i64, window_ms: i64) bool {
        if (entry.state != .ready or entry.keep_resident) return false;
        if (entry.refcount.load(.acquire) != 0) return false;
        if (mlx_engine.api().holds_pair(entry.path)) return false;
        // `now_ms - used` and not `used < deadline`: the boot clock's epoch
        // is arbitrary, so the subtraction is the only meaningful form.
        return now_ms - entry.last_used_ms.load(.acquire) >= window_ms;
    }

    /// Pick one idle-evictable entry, oldest first. Null when nothing
    /// qualifies. Caller holds `mutex`. One entry per call, so the caller can
    /// drop the mutex for the (slow, stream-bound) unload and re-ask.
    pub fn pickIdleEvictable(self: *ModelRegistry, now_ms: i64, window_ms: i64) ?*LoadedModel {
        var best: ?*LoadedModel = null;
        var best_used: i64 = std.math.maxInt(i64);
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (!idleEvictable(entry, now_ms, window_ms)) continue;
            const used = entry.last_used_ms.load(.acquire);
            if (used < best_used) {
                best_used = used;
                best = entry;
            }
        }
        return best;
    }

    /// Mark an entry as `.ready` after the inference thread finishes
    /// loading. Must be called under `mutex`; broadcasts on the cond-var
    /// so blocked `ensureLoaded` callers wake. Caller has already
    /// populated weights/transformer/etc on `entry`; this just updates
    /// the bookkeeping + state field.
    pub fn markReadyLocked(self: *ModelRegistry, entry: *LoadedModel, bytes_resident: u64) void {
        _ = generations().load.fetchAdd(1, .monotonic);
        self.releaseReservationLocked(entry); // pending estimate → actual residency
        entry.cache_leaves.store(0, .monotonic);
        entry.sushi_memory = .{};
        entry.bytes_resident = bytes_resident;
        generations().last_unload.consume(bytes_resident);
        entry.state = .ready;
        entry.error_name = null;
        self.lru_clock += 1;
        entry.last_used_ns = self.lru_clock;
        // A model loaded and never used still has an idle window: without this
        // it would carry last_used_ms == 0 and be evicted on the sweep's first
        // tick, undoing an explicit /v1/load-model the moment it finished.
        entry.last_used_ms.store(io_util.nowMsMonotonic(self.io), .release);
        self.current_resident_bytes += bytes_resident;
        // Headless default promotion: a server started without --model has no
        // default, so requests addressing the "mlx-serve" alias (the app's
        // chat/avatar surfaces, Claude Code) 503 with no_model even after the
        // user loads a chat model via /v1/load-model — the live gen-first→
        // chat-later hole. The LATEST chat-capable load is the
        // default, so a model-less request never swaps back to an older model;
        // media engines and embedding encoders never qualify, and an explicit
        // default (`--model`, `setDefault`) is never stolen.
        if ((self.default_id.len == 0 or self.default_promoted) and chatCapable(entry) and
            !std.mem.eql(u8, self.default_id, entry.id))
        {
            self.default_id = entry.id;
            self.default_promoted = true;
            log.info("[registry] default model -> {s} (latest chat-capable load on a headless server)\n", .{entry.id});
        }
        self.stateChanged();
    }

    /// Can this READY entry serve chat/completions? Media models (image/
    /// audio/video/mesh — identified by model_type, so no engine pointers
    /// are needed), embedding models and audio-tower trunks cannot.
    pub fn chatCapable(entry: *const LoadedModel) bool {
        const cfg = entry.config orelse return false;
        if (cfg.hasEmbeddingCapability() or cfg.qwen_audio != null) return false;
        if (model_discovery.isMediaModelType(cfg.model_type)) return false;
        return true;
    }

    /// Reserve `estimated` bytes against `reserved_bytes` for an entry that has
    /// just claimed `.loading`. Counted in the eviction gate so concurrent
    /// loads see this pending allocation. Released by markReady/Error/Unloaded.
    /// Caller holds `mutex`.
    pub fn reserveLoadLocked(self: *ModelRegistry, entry: *LoadedModel, estimated: u64) void {
        // Release any stale prior reservation first (defensive; should be 0).
        self.releaseReservationLocked(entry);
        entry.load_estimate = estimated;
        self.reserved_bytes += estimated;
    }

    /// Drop an entry's in-flight load reservation (no-op if it never reserved).
    /// Caller holds `mutex`.
    fn releaseReservationLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        if (entry.load_estimate == 0) return;
        if (self.reserved_bytes >= entry.load_estimate) {
            self.reserved_bytes -= entry.load_estimate;
        } else {
            self.reserved_bytes = 0;
        }
        entry.load_estimate = 0;
    }

    /// Undo a `markEvictingLocked` — return a victim that was selected for
    /// eviction back to `.ready` (used when an eviction PLAN can't be fully
    /// satisfied and must roll back). Caller holds `mutex`.
    pub fn unmarkEvictingLocked(self: *ModelRegistry, entry: *LoadedModel) void {
        std.debug.assert(entry.state == .evicting);
        entry.state = .ready;
        self.stateChanged();
    }

    /// `live_bytes` is what the allocator holds right now (weights + KV + caches + wired
    /// tables): the billed weights alone under-count a busy model, so the larger one gates.
    /// Select LRU victims to evict so that, once `entry` (already `.loading`,
    /// with its estimate reserved) becomes resident, both caps hold. Marks each
    /// chosen victim `.evicting` and writes it into `out`; returns the count,
    /// or null if the caps can't be met (no more evictable victims, or `out`
    /// too small) — in which case any victims marked here are rolled back so
    /// the registry is left untouched. Caller holds `mutex` and must drain each
    /// returned victim's refcount, then hand them to the load request to free.
    /// Old prompts of all models count as free and go before any model; the loading entry's `load_yields` says the
    /// plan needs them.
    pub fn planEvictionsLocked(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel, live_bytes: u64) ?usize {
        var n: usize = 0;
        var freed: u64 = 0;
        // Live bytes a victim gives back: its weights and its hot prefix cache.
        var freed_live: u64 = 0;
        var freed_slots: u32 = 0;
        const loading = self.entries.get(exclude_id);
        const loading_slot: u32 = if (loading) |e| @intFromBool(takesSlot(e)) else 1;
        const usage = self.residentUsageLocked();
        var prompts = usage.cache_leaves;
        while (true) {
            // Resident-after-plan = current minus what these victims free, plus
            // every in-flight reservation (including this load's own estimate).
            const kept_live = (live_bytes +| usage.sushi.active) -| freed_live;
            const projected_mem = @max(usage.total() -| freed, kept_live -| prompts) + self.reserved_bytes;
            // Slots: .ready+.evicting now and every other load in flight, minus the
            // victims we'll drop, plus this load (currently `.loading`, becomes resident).
            const projected_count = self.countSlotsLocked(exclude_id) - freed_slots + loading_slot;
            const mem_ok = self.max_resident_mem == 0 or projected_mem <= self.max_resident_mem;
            const count_ok = projected_count <= self.max_resident_models;
            if (mem_ok and count_ok) {
                if (loading) |e| e.load_yields = self.max_resident_mem != 0 and kept_live + self.reserved_bytes > self.max_resident_mem;
                return n;
            }

            // Over the model cap alone, only a model that takes a slot frees one.
            const victim = self.pickLruEvictable(exclude_id, mem_ok) orelse {
                if (count_ok) if (loading) |e| if (e.load_streams) {
                    e.load_yields = false;
                    return n; // every idle model is out, and a streaming load goes on
                };
                // Can't satisfy the caps — roll back every marking we made.
                for (out[0..n]) |v| self.unmarkEvictingLocked(v);
                return null;
            };
            if (n >= out.len) {
                for (out[0..n]) |v| self.unmarkEvictingLocked(v);
                return null;
            }
            self.markEvictingLocked(victim); // now `.evicting` → pickLru won't repick
            freed += victim.residentBytes();
            freed_live += liveBytesFreed(victim);
            prompts -|= victim.cache_leaves.load(.monotonic);
            freed_slots += @intFromBool(takesSlot(victim));
            out[n] = victim;
            n += 1;
        }
    }

    /// Bytes old prompts of all ready models give back. Caller holds `mutex`.
    pub fn cacheLeavesLocked(self: *ModelRegistry) u64 {
        return self.residentUsageLocked().cache_leaves;
    }

    /// `planEvictionsLocked`, but a plan that only fails for a model already on its way out waits for
    /// that unload to land and plans again, with `live_bytes` read afresh. An unload still draining a
    /// reader is not waited for: that reader may be the caller's own request.
    pub fn planEvictionsAfterUnloadsLocked(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel, live_bytes: *const fn () u64) ?usize {
        while (true) {
            if (self.planEvictionsLocked(exclude_id, out, live_bytes())) |n| return n;
            const leaving = self.unloadInFlightLocked() orelse return null;
            while (leaving.state == .evicting) self.state_cond.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// Re-reads `keep_resident` for every resident model, so pinning or unpinning a loaded model applies at the next
    /// eviction decision instead of its next load. The file is read outside `mutex`, the pins are set under it.
    /// The engine calls this too, so the host's `Io` is rebuilt here before the file's errors are compared.
    pub fn refreshKeepResident(self: *ModelRegistry) void {
        const cache = self.pin_settings orelse return;
        if (cache.alloc == null) return; // not read yet: an empty file would unpin every model
        var ready_buf: [64]*LoadedModel = undefined;
        var pins: [64]bool = undefined;
        const ready = self.readyModels(&ready_buf);
        for (ready, pins[0..ready.len]) |e, *pin| {
            var o = cache.overrideFor(io_util.local(self.io), self.allocator, e.path);
            defer o.deinit(self.allocator);
            pin.* = o.keep_resident orelse false;
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (ready, pins[0..ready.len]) |e, pin| if (e.state == .ready) {
            e.keep_resident = pin;
        };
    }

    /// The models that are `.ready` now, as many as `buf` holds. Takes `mutex`.
    pub fn readyModels(self: *ModelRegistry, buf: []*LoadedModel) []*LoadedModel {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var n: usize = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |e| if (e.*.state == .ready and n < buf.len) {
            buf[n] = e.*;
            n += 1;
        };
        return buf[0..n];
    }

    /// An idle model the caps' planner would have picked but `keep_resident` holds, for a refusal to name.
    /// Caller holds `mutex`.
    pub fn keptResidentLocked(self: *ModelRegistry) ?*LoadedModel {
        var it = self.entries.valueIterator();
        while (it.next()) |e| {
            const m = e.*;
            if (m.state != .ready or !m.keep_resident or m.refcount.load(.acquire) != 0) continue;
            if (!mlx_engine.api().holds_pair(m.path)) return m;
        }
        return null;
    }

    fn unloadInFlightLocked(self: *ModelRegistry) ?*LoadedModel {
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.state == .evicting and entry.refcount.load(.acquire) == 0) return entry;
        }
        return null;
    }

    /// Sushi serves one model per process. Its SSD writer can release buffers after the last event,
    /// so sample on reads with a status borrow. Engine callbacks must run outside the registry lock.
    pub fn refreshSushiMemory(self: *ModelRegistry) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var it = self.entries.valueIterator();
        while (it.next()) |ep| {
            const e = ep.*;
            if (e.state != .ready or e.engineKind() != .sushi) continue;
            _ = e.refcount.fetchAdd(1, .acq_rel);
            self.mutex.unlock(self.io);
            const memory = e.engine.?.memory();
            self.mutex.lockUncancelable(self.io);
            e.sushi_memory = memory;
            self.releaseRefLocked(e);
            return;
        }
    }

    pub const ResidentUsage = struct {
        weights: u64 = 0,
        weights_live: u64 = 0,
        sushi: EngineMemory = .{},
        sushi_extra: u64 = 0,
        cache_leaves: u64 = 0,

        pub fn total(self: ResidentUsage) u64 {
            return self.weights +| self.sushi_extra;
        }
    };

    pub fn residentUsage(self: *ModelRegistry, io: std.Io) ResidentUsage {
        self.refreshSushiMemory();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.residentUsageLocked();
    }

    fn residentUsageLocked(self: *ModelRegistry) ResidentUsage {
        var usage: ResidentUsage = .{ .weights = self.current_resident_bytes };
        var it = self.entries.valueIterator();
        while (it.next()) |ep| {
            const e = ep.*;
            if (e.state != .ready) continue;
            usage.cache_leaves +|= e.cache_leaves.load(.monotonic);
            if (e.engineKind() == .sushi) {
                usage.sushi = e.sushi_memory;
                usage.sushi.active = e.residentBytes();
                usage.sushi_extra = usage.sushi.active -| e.bytes_resident;
            } else {
                usage.weights_live +|= if (e.bytes_live != 0) e.bytes_live else e.bytes_resident;
            }
        }
        return usage;
    }

    /// Resident Metal engines outside MLX's allocator. Use their registered bills
    /// so no engine callback runs under the lock. ANE and unknown plugins do
    /// not establish a Metal allocation.
    pub fn otherMetalBytes(self: *ModelRegistry) u64 {
        self.refreshSushiMemory();
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var bytes: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |entry| {
            const model = entry.*;
            if (model.state == .ready) bytes +|= model.otherMetalBytes();
        }
        return bytes;
    }

    fn liveBytesFreed(v: *const LoadedModel) u64 {
        return @max(v.residentBytes(), v.bytes_live) +| mlx_engine.api().hot_cache_bytes(v);
    }

    /// `lm`'s media job, or its load, moved MLX's active memory from `before` to `after`.
    pub fn noteMediaBytes(self: *ModelRegistry, io: std.Io, lm: *LoadedModel, before: u64, after: u64) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        // The job may have released another model's set: never less than what this one keeps.
        lm.bytes_live = @max((lm.bytes_live +| after) -| before, keptSetBytes(lm) orelse 0);
        self.dropReleasedSetsLocked(lm);
    }

    /// Frees every media model's idle kept set but the one at plugin handle `keep`; returns the bytes released.
    pub fn releaseMediaSets(self: *ModelRegistry, io: std.Io, keep: ?*const anyopaque) u64 {
        const freed = gen_mod.releaseMediaResidency(keep);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.dropReleasedSetsLocked(null);
        return freed;
    }

    /// A set can go outside its own model's job, where no measure sees it. `measured` keeps its measure: a load that
    /// failed can leave bytes without a set.
    fn dropReleasedSetsLocked(self: *ModelRegistry, measured: ?*const LoadedModel) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| if (e.* != measured and keptSetBytes(e.*) == 0) {
            e.*.bytes_live = 0;
        };
    }

    /// Null for a model whose engine keeps no set. Inference thread only, like every change to a set.
    fn keptSetBytes(lm: *const LoadedModel) ?u64 {
        return gen_mod.residentSetBytes((lm.media_plugin orelse return null).handle);
    }

    /// MLX bytes reserved for the loaded models beside `job`. A lazy load's own measure can miss most of its weights.
    pub fn bytesBeside(self: *ModelRegistry, io: std.Io, job: *const LoadedModel) u64 {
        self.refreshSushiMemory();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var bytes: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |e| {
            if (e.* == job or e.*.servesGguf()) continue;
            if (e.*.state == .ready or e.*.state == .evicting) bytes +|= liveBytesFreed(e.*);
        }
        return bytes;
    }

    /// Pick idle models oldest first, skipping any that free no space where the load needs it.
    /// Mark them only when the whole plan fits. Caller holds `mutex`.
    pub fn planRamEvictionsLocked(self: *ModelRegistry, exclude_id: []const u8, out: []*LoadedModel, room: LoadRoom, need: u64) usize {
        if (need <= room.available()) return 0;
        var idle: [16]*LoadedModel = undefined;
        var n_idle: usize = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const e = entry_ptr.*;
            if (e.state != .ready or e.refcount.load(.acquire) != 0 or e.keep_resident or std.mem.eql(u8, e.id, exclude_id)) continue;
            if (n_idle == idle.len) break;
            if (e.servesGguf() and room.metal >= need) continue;
            if (mlx_engine.api().holds_pair(e.path)) continue;
            idle[n_idle] = e;
            n_idle += 1;
        }
        std.sort.pdq(*LoadedModel, idle[0..n_idle], {}, struct {
            fn older(_: void, a: *LoadedModel, b: *LoadedModel) bool {
                return a.last_used_ns < b.last_used_ns;
            }
        }.older);
        var free = room;
        var n: usize = 0;
        for (idle[0..n_idle]) |model| {
            const next = free.afterUnload(model);
            if ((free.ram >= need or next.ram == free.ram) and (free.metal >= need or next.metal == free.metal)) continue;
            if (n == out.len) return 0;
            out[n] = model;
            n += 1;
            free = next;
            if (free.available() >= need) {
                for (out[0..n]) |victim| self.markEvictingLocked(victim);
                return n;
            }
        }
        return 0;
    }

    /// Registry resident-memory cap: the explicit value, else Metal's whole working-set limit
    /// (the load preflight enforces it too, so a model that fits it must not be refused here).
    pub fn residentMemCap(explicit: bool, val: u64, gpu_limit: u64) u64 {
        return if (explicit) val else gpu_limit;
    }

    test "the auto resident-memory cap is the full GPU working-set limit" {
        const gib: u64 = 1 << 30;
        // A 190 GB model on a 223 GB limit loads; an explicit cap (or 0 = off) still wins.
        try std.testing.expect(190 * gib <= residentMemCap(false, 0, 223 * gib));
        try std.testing.expectEqual(@as(u64, 100 * gib), residentMemCap(true, 100 * gib, 223 * gib));
        try std.testing.expectEqual(@as(u64, 0), residentMemCap(true, 0, 223 * gib));
    }

    /// Map a stored load-failure name back to the typed error `ensureLoaded`
    /// surfaces. A memory-preflight refusal keeps its identity so the HTTP
    /// layer answers with a named 503 instead of the generic "Model load
    /// failed" 500 (#144); everything else is `LoadFailed` with the name
    /// readable via `loadErrorNameDupe`.
    /// `OutOfMemory` counts too: an allocator failure during a load is the same
    /// actionable thing to the user as the preflight's own refusal, and it
    /// reached the client as a generic "Model load failed" 500 before
    /// Merge note: this arm came from the branch's
    /// `scheduler.loadErrorFor`, which this function replaced — the name-based
    /// half survived the refactor, the second name did not.
    pub fn loadErrorFromName(name: ?[]const u8) error{ LoadFailed, InsufficientMemory, DistWorkerNotJoined, GpuTimeout, GpuContextLost, UnsupportedQuantMode, UnsupportedQuantBits } {
        if (name) |n| {
            if (std.mem.eql(u8, n, "GpuContextLost")) return error.GpuContextLost;
            if (std.mem.eql(u8, n, "GpuTimeout")) return error.GpuTimeout;
            if (std.mem.eql(u8, n, "InsufficientMemory")) return error.InsufficientMemory;
            if (std.mem.eql(u8, n, "OutOfMemory")) return error.InsufficientMemory;
            if (std.mem.eql(u8, n, "DistWorkerNotJoined")) return error.DistWorkerNotJoined;
            if (std.mem.eql(u8, n, "UnsupportedQuantMode")) return error.UnsupportedQuantMode;
            if (std.mem.eql(u8, n, "UnsupportedQuantBits")) return error.UnsupportedQuantBits;
        }
        return error.LoadFailed;
    }

    test "a memory refusal keeps its own error out to the client" {
        // The image engine refused for memory, the name was
        // freed, and the pane showed a generic "Model load failed" with an
        // empty log — the one failure the user could have fixed, rendered
        // unactionable. Both spellings of "out of memory" have to survive.
        try std.testing.expectEqual(error.InsufficientMemory, loadErrorFromName("InsufficientMemory"));
        try std.testing.expectEqual(error.InsufficientMemory, loadErrorFromName("OutOfMemory"));
        // So does a worker Mac that has not joined: the user starts it and retries.
        try std.testing.expectEqual(error.DistWorkerNotJoined, loadErrorFromName("DistWorkerNotJoined"));
        // So does a GPU timeout: the load is retried once memory settles.
        try std.testing.expectEqual(error.GpuTimeout, loadErrorFromName("GpuTimeout"));
        // And a lost GPU context surfaces its own 503 instead of a generic load failure.
        try std.testing.expectEqual(error.GpuContextLost, loadErrorFromName("GpuContextLost"));
        try std.testing.expectEqual(error.UnsupportedQuantMode, loadErrorFromName("UnsupportedQuantMode"));
        try std.testing.expectEqual(error.UnsupportedQuantBits, loadErrorFromName("UnsupportedQuantBits"));
        // Everything else stays a load failure — guessing a diagnosis is worse
        // than reporting the honest generic one.
        try std.testing.expectEqual(error.LoadFailed, loadErrorFromName("FileNotFound"));
        try std.testing.expectEqual(error.LoadFailed, loadErrorFromName(null));
    }

    test "a qwen4_exp config refusal keeps its own name in the 503 text" {
        // Load-time bound checks refuse by NAME; never rewrite them into a memory diagnosis.
        for ([_][]const u8{
            "InvalidQwen4ConfigField",
            "InvalidQwen4NgramSize",
            "InvalidQwen4NgramHeads",
            "InvalidQwen4NgramVocab",
            "InvalidQwen4Indexer",
            "InvalidQwen4PleLayer",
            "Qwen4PleNotInstalled",
            "NgramTableHeader",
            "NgramTableBits",
            "NgramTableRegion",
            "NgramTableTruncated",
        }) |name| {
            try std.testing.expectEqual(error.LoadFailed, loadErrorFromName(name));
        }
    }

    /// Mark an entry as `.error_state` and store `error_name` (duped).
    /// Future `ensureLoaded` calls fail with `error.LoadFailed` until the
    /// entry is reset to `.unloaded` (Phase D may add a retry path).
    pub fn markErrorLocked(self: *ModelRegistry, entry: *LoadedModel, error_name: []const u8) void {
        self.releaseReservationLocked(entry);
        if (entry.error_name) |old| self.allocator.free(old);
        entry.error_name = self.allocator.dupe(u8, error_name) catch null;
        entry.state = .error_state;
        self.stateChanged();
    }

    /// Duped copy of the stored load-failure name for `id` (empty/"mlx-serve"
    /// route to the default), or null when the entry isn't in `.error_state`.
    /// Caller frees. Feeds the HTTP "Model load failed: <name>" message (#144).
    pub fn loadErrorNameDupe(self: *ModelRegistry, alloc: std.mem.Allocator, id_or_empty: []const u8) ?[]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const entry = self.resolveEntryLocked(id_or_empty) catch return null;
        if (entry.state != .error_state) return null;
        const name = entry.error_name orelse return null;
        return alloc.dupe(u8, name) catch null;
    }

    /// Snapshot of every entry for `/v1/models`. Sort: default first
    /// (so single-model clients reading `data[0]` keep working), then by
    /// `last_used_ns` descending so the active model floats to the top of
    /// the rest. Slice memory is owned by `result_alloc`; the embedded
    /// string slices are borrowed from the registry (snapshot is taken
    /// under the lock, so caller must finish reading before any
    /// registry-mutating operation).
    pub fn snapshot(self: *ModelRegistry, result_alloc: std.mem.Allocator) ![]ModelStatus {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const out = try result_alloc.alloc(ModelStatus, self.entries.count());
        var idx: usize = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            out[idx] = .{
                .id = entry.id,
                .loaded = entry.state == .ready,
                .bytes_resident = entry.bytes_resident,
                .bytes_on_disk = entry.bytes_on_disk,
                .last_used_ns = entry.last_used_ns,
                .state = ModelStatus.stateName(entry.state),
                .error_name = entry.error_name,
            };
            idx += 1;
        }

        // Bring default to front; sort the rest by last_used_ns desc.
        const default_id = self.default_id;
        std.sort.pdq(ModelStatus, out, default_id, lessThanByDefaultThenRecent);
        return out;
    }

    fn lessThanByDefaultThenRecent(default_id: []const u8, a: ModelStatus, b: ModelStatus) bool {
        const a_def = std.mem.eql(u8, a.id, default_id);
        const b_def = std.mem.eql(u8, b.id, default_id);
        if (a_def != b_def) return a_def;
        return a.last_used_ns > b.last_used_ns;
    }
};

// ── Tests ─────────────────────────────────────────────────────────────────
//
// Phase A tests exercise the registry's bookkeeping (state transitions,
// refcount math, LRU pick, snapshot output) without invoking the real
// mlx-allocating load path. We synthesize `.ready` entries directly to
// keep tests fast and free of GPU dependencies; the real load path is
// covered by integration tests once Phase D lands.

const testing = std.testing;

fn makeReadyStub(reg: *ModelRegistry, id: []const u8, bytes: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, bytes);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    reg.markReadyLocked(stub, bytes);
    return stub;
}

test "ModelRegistry: init/deinit empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "ModelRegistry: generation moves with every entry added and every state change" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    var last = reg.generation.load(.monotonic);
    const e = try reg.registerStub("m", "/path/to/m", 64);
    try testing.expect(reg.generation.load(.monotonic) > last);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    last = reg.generation.load(.monotonic);
    try testing.expect(reg.tryBeginLoadLocked(e));
    try testing.expect(reg.generation.load(.monotonic) > last);
    last = reg.generation.load(.monotonic);
    reg.markErrorLocked(e, "LoadFailed");
    try testing.expect(reg.generation.load(.monotonic) > last);
    last = reg.generation.load(.monotonic);
    reg.markUnloadedLocked(e);
    try testing.expect(reg.generation.load(.monotonic) > last);
}

test "ModelRegistry: registerStub + setDefault" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try testing.expectEqualStrings("foo", reg.default_id);
    try testing.expectError(error.DuplicateId, reg.registerStub("foo", "/path/to/foo", 1024));
    try testing.expectError(error.UnknownModelId, reg.setDefault("bar"));
}

test "ModelRegistry: registerStubWithArch keeps the discovery arch hint" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const encoder = try reg.registerStubWithArch("bge", "/path/to/bge", 64, "bert");
    try testing.expectEqualStrings("bert", encoder.arch_hint);
    // Plain registerStub keeps an empty hint (no arch known).
    const plain = try reg.registerStub("foo", "/path/to/foo", 1024);
    try testing.expectEqualStrings("", plain.arch_hint);
}

test "ModelRegistry: direct engine launch preserves raw params architecture and reuses discovery" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = @embedFile("../../fixtures/model-configs/nemochonk.json") });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    const direct = try reg.entryForDir("nemo", path, true);
    try testing.expectEqualStrings("mistral_large5", direct.arch_hint);
    try testing.expectEqual(direct, try reg.entryForDir("org/nemo", path, true));
    try testing.expectEqual(direct, try reg.entryForDir("nemo", path, false));
    const fallback = try reg.entryForDir("unknown", "/nonexistent/engine-model", true);
    try testing.expectEqualStrings("", fallback.arch_hint);
}

test "ModelRegistry: registerByPath reuses an existing id without touching the filesystem" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("bge-x", "/models/bge-x", 64, "bert");
    // The path's parent doesn't exist — proves the fast path resolves by
    // basename before any probe.
    const id = try reg.registerByPath(io, "/nonexistent/parent/bge-x/", null);
    try testing.expectEqualStrings("bge-x", id);
    try testing.expectEqual(stub.id.ptr, id.ptr);
}

test "ModelRegistry: peekByPath dedupes org/name discovery ids against basename registration" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    // Discovery registered this model under its org/name id (two-level scan).
    const stub = try reg.registerStubWithArch("mlx-community/gemma-x", "/models/mlx-community/gemma-x", 64, "gemma4");
    // The --model path registration must find the SAME entry via its path
    // (basename "gemma-x" doesn't match the org/name id) — otherwise the
    // same weights end up registered twice and can double-load.
    const by_path = reg.peekByPath("/models/mlx-community/gemma-x");
    try testing.expect(by_path != null);
    try testing.expectEqual(stub, by_path.?);
    // Trailing slash normalizes.
    try testing.expectEqual(stub, reg.peekByPath("/models/mlx-community/gemma-x/").?);
    try testing.expect(reg.peekByPath("/models/elsewhere") == null);
    // registerByPath also resolves through the path before creating a stub
    // (basename fast path misses, path match hits, no filesystem probe).
    const id = try reg.registerByPath(io, "/models/mlx-community/gemma-x/", null);
    try testing.expectEqualStrings("mlx-community/gemma-x", id);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

test "ModelRegistry: peekByPath finds an entry through a symlinked path in either direction" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/m");
    try tmp.dir.createDirPath(io, "links");
    try tmp.dir.symLink(io, "../real/m", "links/m", .{ .is_directory = true });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const real = try std.fs.path.join(testing.allocator, &.{ root, "real", "m" });
    defer testing.allocator.free(real);
    const link = try std.fs.path.join(testing.allocator, &.{ root, "links", "m" });
    defer testing.allocator.free(link);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const via_link = try reg.registerStubWithArch("m", link, 64, "qwen3");
    try testing.expectEqual(via_link, reg.peekByPath(real) orelse return error.TestUnexpectedResult);
    try testing.expectEqual(via_link, reg.peekByPath(link) orelse return error.TestUnexpectedResult);

    var reg2 = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg2.deinit();
    const via_real = try reg2.registerStubWithArch("m", real, 64, "qwen3");
    try testing.expectEqual(via_real, reg2.peekByPath(link) orelse return error.TestUnexpectedResult);
}

test "ModelRegistry: peekByPath finds a GGUF pack by the .gguf file inside it, also through a symlink" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "real/pack/m.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "links");
    try tmp.dir.symLink(io, "../real/pack", "links/pack", .{ .is_directory = true });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const link = try std.fs.path.join(testing.allocator, &.{ root, "links", "pack" });
    defer testing.allocator.free(link);
    const real_file = try std.fs.path.join(testing.allocator, &.{ root, "real", "pack", "m.gguf" });
    defer testing.allocator.free(real_file);
    const link_file = try std.fs.path.join(testing.allocator, &.{ root, "links", "pack", "m.gguf" });
    defer testing.allocator.free(link_file);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("pack", link, 64, "gguf");
    try testing.expectEqual(e, reg.peekByPath(link_file) orelse return error.TestUnexpectedResult);
    try testing.expectEqual(e, reg.peekByPath(real_file) orelse return error.TestUnexpectedResult);
    // Another quant beside the one the folder serves is not that entry.
    try tmp.dir.writeFile(io, .{ .sub_path = "real/pack/z.gguf", .data = "GGUF" });
    const other = try std.fs.path.join(testing.allocator, &.{ root, "real", "pack", "z.gguf" });
    defer testing.allocator.free(other);
    try testing.expect(reg.peekByPath(other) == null);
    try testing.expectEqual(e, reg.peekByPath(real_file) orelse return error.TestUnexpectedResult);
    // Only a .gguf falls back to its folder.
    const readme = try std.fs.path.join(testing.allocator, &.{ link, "README.md" });
    defer testing.allocator.free(readme);
    try testing.expect(reg.peekByPath(readme) == null);
}

test "ModelRegistry: peekByPath finds a GGUF pack by the first shard in its quant folder, not another quant's" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pack/Q6");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/Q6/m-00001-of-00002.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/Q6/m-00002-of-00002.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "pack/Q8");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/Q8/m-00001-of-00002.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/Q8/m-00002-of-00002.gguf", .data = "GGUF" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const pack = try std.fs.path.join(testing.allocator, &.{ root, "pack" });
    defer testing.allocator.free(pack);
    const served = try std.fs.path.join(testing.allocator, &.{ pack, "Q6", "m-00001-of-00002.gguf" });
    defer testing.allocator.free(served);
    const other = try std.fs.path.join(testing.allocator, &.{ pack, "Q8", "m-00001-of-00002.gguf" });
    defer testing.allocator.free(other);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("pack", pack, 64, "gguf");
    try testing.expectEqual(e, reg.peekByPath(served) orelse return error.TestUnexpectedResult);
    try testing.expect(reg.peekByPath(other) == null);
}

test "ModelRegistry: registerByPath rejects a nonexistent directory" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    try testing.expectError(error.ModelDirNotFound, reg.registerByPath(io, "/nonexistent/parent/some-model", null));
    try testing.expectError(error.InvalidModelPath, reg.registerByPath(io, "/", null));
}

test "ModelRegistry: registerByPath takes a .gguf file, named by its stem as --model names it" {
    // The app picks GGUF quants one FILE at a time (per-quant subfolders, split
    // shards); a load that only took folders failed, and the first chat 404'd.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo/IQ3_S");
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/IQ3_S/Next-IQ3_S-00001-of-00002.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/IQ3_S/mmproj-F16.gguf", .data = "GGUF" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();

    const file = try std.fmt.allocPrint(testing.allocator, "{s}/repo/IQ3_S/Next-IQ3_S-00001-of-00002.gguf", .{root});
    defer testing.allocator.free(file);
    const id = try reg.registerByPath(io, file, null);
    try testing.expectEqualStrings("Next-IQ3_S-00001-of-00002", id);
    try testing.expectEqualStrings("gguf", reg.peek(id).?.arch_hint);
    try testing.expectEqual(reg.peek(id).?, reg.peekByPath(file).?);

    const sidecar = try std.fmt.allocPrint(testing.allocator, "{s}/repo/IQ3_S/mmproj-F16.gguf", .{root});
    defer testing.allocator.free(sidecar);
    try testing.expectError(error.UnsupportedArch, reg.registerByPath(io, sidecar, null));
}

test "ModelRegistry: a Hugging Face hub-cache snapshot registers under its repo id, not its commit" {
    // Bar: `/v1/models` names the repo; the snapshot folder's name is a commit hash no client can read.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const snap = "hub/models--OpensourceWTF--Next-EXL3/snapshots/ed79daeb7c1adab095e5079c4552ae678398eb8f";
    try tmp.dir.createDirPath(io, snap);
    try tmp.dir.writeFile(io, .{ .sub_path = snap ++ "/config.json", .data = "{\"model_type\":\"llama\"}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}/", .{ root, snap });
    defer testing.allocator.free(path);
    try testing.expectEqualStrings("OpensourceWTF/Next-EXL3", try reg.registerByPath(io, path, null));

    var id_buf: [256]u8 = undefined;
    // No org; a folder that is not a commit, or not under `snapshots`, keeps its own name.
    try testing.expectEqualStrings("gpt2", model_mod.hubCacheRepoId(&id_buf, "/c/hub/models--gpt2/snapshots/ed79daeb7c1adab095e5079c4552ae678398eb8f").?);
    try testing.expect(model_mod.hubCacheRepoId(&id_buf, "/c/hub/models--a--b/snapshots/main") == null);
    try testing.expect(model_mod.hubCacheRepoId(&id_buf, "/m/models--a--b/ed79daeb7c1adab095e5079c4552ae678398eb8f") == null);
    try testing.expect(model_mod.hubCacheRepoId(&id_buf, "/m/a/snapshots/ed79daeb7c1adab095e5079c4552ae678398eb8f") == null);
}

test "LoadedModel: a reload frees the CPU state the previous load left behind" {
    // Bar: a reload must not orphan the previous generation (testing.allocator fails on leak).
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);

    // First load installs CPU state. `ngram_table_path` is the one allocated
    // field on ModelConfig, so it is what proves the release frees the struct's
    // contents and not just the struct.
    try attachTestTokenizer(entry, &.{ .{ 0, "a" }, .{ 1, "b" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");

    // `token_bytes` is decoded from the tokenizer's vocabulary, so order matters.
    _ = try entry.grammarTokenBytes(testing.allocator, reg.io);
    entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(testing.allocator, 4);
    try testing.expect(entry.token_bytes != null);

    // Unload frees tokenizer-dependent CPU state immediately while retaining config for listing.
    entry.unloadResident();
    try testing.expect(entry.tokenizer == null);
    try testing.expect(entry.token_bytes == null);
    try testing.expect(entry.tokenize_cache == null);
    try testing.expect(entry.config != null);

    // Reload: `.loading` is the precondition the reader contract rests on, so
    // the test claims it the way `tryBeginLoadLocked` does.
    entry.state = .loading;
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
    try testing.expect(entry.config == null);
    try testing.expect(entry.token_bytes == null);
    try testing.expect(entry.tokenize_cache == null);
    try attachTestTokenizer(entry, &.{ .{ 0, "c" }, .{ 1, "d" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");
}

test "LoadedModel: releaseRetainedCpuState is safe on an entry that never loaded" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);
    // Bar: the first load calls this too, so a never-loaded entry is a no-op.
    entry.releaseRetainedCpuState();
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
}

test "ModelRegistry: pickIdleEvictable picks past the window, ignores inside it" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);

    // Bar: a model that just finished loading is not due. An UNSTAMPED entry
    // reads 0 and is instantly due against the real clock, so assert the stamp
    // itself before asking — reading the baseline off the stamp under test
    // would hold whether or not markReadyLocked ever wrote it.
    const now = a.last_used_ms.load(.acquire);
    try testing.expect(now > 0);
    try testing.expect(reg.pickIdleEvictable(io_util.nowMsMonotonic(reg.io), 900_000) == null);
    try testing.expect(reg.pickIdleEvictable(now + 899_999, 900_000) == null);

    // One millisecond past the window it is due.
    try testing.expect(reg.pickIdleEvictable(now + 900_000, 900_000).? == a);
}

test "ModelRegistry: idleEvictable refuses a borrowed or freshly-used entry" {
    // Bar: the sweep's commit re-check asks this after dropping the mutex, so
    // a request that landed in that gap must cancel the eviction.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const used = a.last_used_ms.load(.acquire);

    try testing.expect(ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    // Borrowed right now: age must never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 10_000_000, 900_000));
    _ = a.refcount.fetchSub(1, .acq_rel);
    // Inside the window.
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 899_999, 900_000));
    // Not resident: nothing to free.
    a.state = .unloaded;
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    a.state = .ready;
}

test "ModelRegistry: pickIdleEvictable never picks an entry with a live request" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const base = a.last_used_ms.load(.acquire);

    // A borrowed entry is being served right now. Unloading underneath it
    // frees weights an in-flight request is mid-forward through, so age must
    // never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(reg.pickIdleEvictable(base + 10_000_000, 900_000) == null);
    }

    // Released → due again, but `release` RESTAMPS: a model that just finished
    // serving is the newest, not the oldest. Backdate first so the restamp is
    // observable — without it `after` would equal `stale` and every assertion
    // below would hold anyway.
    const stale = a.last_used_ms.load(.acquire) - 10_000_000;
    a.last_used_ms.store(stale, .release);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const after = a.last_used_ms.load(.acquire);
        try testing.expect(after > stale);
        try testing.expect(reg.pickIdleEvictable(stale + 900_000, 900_000) == null);
        try testing.expect(reg.pickIdleEvictable(after + 900_000, 900_000).? == a);
    }
}

test "ModelRegistry: releaseStatus leaves the idle clock alone" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    // Backdate past the window so the entry is due, then borrow it the way a
    // status poll does. Absolute, not read off the stamp under test: a
    // baseline taken from `last_used_ms` makes every assertion below vacuous.
    const stale: i64 = 1_000;
    const now: i64 = stale + 1_000_000;
    a.last_used_ms.store(stale, .release);
    _ = a.refcount.fetchAdd(1, .acq_rel);

    reg.releaseStatus(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        // The refcount still came back, so the entry is releasable...
        try testing.expectEqual(@as(u32, 0), a.refcount.load(.acquire));
        // ...and the poll did not count as use, so it is still due.
        try testing.expectEqual(stale, a.last_used_ms.load(.acquire));
        try testing.expect(reg.pickIdleEvictable(now, 900_000).? == a);
    }

    // The contrast that makes the above mean something: a real release DOES
    // restamp, and that is what pins the entry.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(a.last_used_ms.load(.acquire) > stale);
    }
}

test "ModelRegistry: pickIdleEvictable skips non-ready and takes the oldest first" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const old_entry = try makeReadyStub(reg, "old", 1024);
    const new_entry = try makeReadyStub(reg, "new", 1024);
    // Registered but never loaded: no weights to free, must never be a victim.
    _ = try reg.registerStub("stub", "/path/to/stub", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    old_entry.last_used_ms.store(1_000, .release);
    new_entry.last_used_ms.store(5_000, .release);

    // Both are past the window; the older one goes first.
    try testing.expect(reg.pickIdleEvictable(1_000_000, 900_000).? == old_entry);
    // Only the older one is past it.
    try testing.expect(reg.pickIdleEvictable(901_000, 900_000).? == old_entry);
}

test "ModelRegistry: ensureLoaded fails on unloaded stub" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try testing.expectError(error.NotLoaded, reg.ensureLoaded("foo"));
    try testing.expectError(error.UnknownModelId, reg.ensureLoaded("bar"));
}

test "ModelRegistry: ensureLoaded + release refcount math" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    const a = try reg.ensureLoaded("foo");
    try testing.expectEqual(lm, a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    const b = try reg.ensureLoaded("foo");
    try testing.expectEqual(@as(u32, 2), lm.refcount.load(.acquire));

    reg.release(a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    reg.release(b);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
}

test "unloadResident keeps the served context: a reload under the same key serves the same number" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const cfg = try testing.allocator.create(ModelConfig);
    cfg.* = .{};
    lm.config = cfg;
    const served_context = @import("served_context.zig");
    const in: served_context.Inputs = .{ .model_max = 262_144, .memory_limit = 100_000, .key = 42 };
    lm.served = served_context.begin(&lm.served, in);
    cfg.served = &lm.served;
    lm.unloadResident();
    // Another model holds memory now; the reload's own reading is not an input the record takes.
    var busy = in;
    busy.memory_limit = 20_000;
    try testing.expectEqual(@as(u32, 100_000), served_context.begin(&lm.served, busy).tokens);
}

test "ModelRegistry: an unloading model stays evicting until finalizeEvictionLocked, so no load claims it early" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);

    reg.mutex.lockUncancelable(reg.io);
    reg.markEvictingLocked(lm);
    reg.mutex.unlock(reg.io);

    lm.unloadResident();

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    try testing.expectEqual(LoadState.evicting, lm.state);
    try testing.expect(!reg.tryBeginLoadLocked(lm));
    reg.finalizeEvictionLocked(lm);
    try testing.expectEqual(LoadState.unloaded, lm.state);
    try testing.expect(reg.tryBeginLoadLocked(lm));
}

test "ModelRegistry: default routing on empty / mlx-serve" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    const a = try reg.ensureLoaded("");
    try testing.expectEqual(lm, a);
    reg.release(a);

    const b = try reg.ensureLoaded("mlx-serve");
    try testing.expectEqual(lm, b);
    reg.release(b);
}

test "ModelRegistry: ensureLoaded fails when no default and id empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "foo", 1024);
    // default_id never set
    try testing.expectError(error.NoDefaultModel, reg.ensureLoaded(""));
}

test "ModelRegistry: ensureLoaded reports error_state" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("broken", "/path/to/broken", 1024);
    try reg.setDefault("broken");
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "MissingVisionWeights");
    reg.mutex.unlock(reg.io);
    try testing.expectError(error.LoadFailed, reg.ensureLoaded("broken"));
    try testing.expect(stub.error_name != null);
    try testing.expectEqualStrings("MissingVisionWeights", stub.error_name.?);
}

test "ModelRegistry: a failed load is tried again once model-settings.json changes" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fs.path.join(testing.allocator, &.{ buf[0..try tmp.dir.realPath(io, &buf)], "model-settings.json" });
    defer testing.allocator.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m\": {\"ctx_size\": 1000000}}" });
    var cache: model_settings.Cache = .{ .path = path, .alloc = testing.allocator, .recheck_ms = 0 };
    defer cache.deinit();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    reg.pin_settings = &cache;
    const stub = try reg.registerStub("m", "/m", 1024);
    try testing.expectError(error.NotLoaded, reg.ensureLoaded("m")); // the attempt the load below belongs to
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(stub, "ContextUnservable");
    reg.mutex.unlock(io);
    try testing.expectError(error.LoadFailed, reg.ensureLoaded("m"));
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m\": {\"ctx_size\": 4096}}" });
    try testing.expectError(error.NotLoaded, reg.ensureLoaded("m"));
    try testing.expectEqual(LoadState.unloaded, stub.state);
}

test "ModelRegistry: memory-refused loads keep their identity, other failures expose their name" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("krea", "/path/to/krea", 1024);

    // #144: a memory-preflight refusal must not collapse into the generic
    // "Model load failed" 500 — it maps back to the memory error so the HTTP
    // layer can answer with a named 503.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "InsufficientMemory");
    reg.mutex.unlock(reg.io);
    try testing.expectError(error.InsufficientMemory, reg.ensureLoaded("krea"));

    // Any other failure stays LoadFailed, with the stored name readable for
    // the "Model load failed: <name>" message.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "FileNotFound");
    reg.mutex.unlock(reg.io);
    try testing.expectError(error.LoadFailed, reg.ensureLoaded("krea"));
    const name = reg.loadErrorNameDupe(testing.allocator, "krea");
    defer if (name) |n| testing.allocator.free(n);
    try testing.expectEqualStrings("FileNotFound", name.?);
    // Non-error entries have no name to report.
    try testing.expectEqual(@as(?[]u8, null), reg.loadErrorNameDupe(testing.allocator, "missing"));
}

test "ModelRegistry: pickLruEvictable orders by last_used_ns, ignores refcounted" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    const a = try makeReadyStub(reg, "a", 100);
    const b = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);

    // Touch order: a (oldest via init), then b, then c (most recent).
    // markReadyLocked already bumped lru_clock in registration order, but
    // be explicit by re-releasing each so last_used_ns reflects test intent.
    _ = a;
    _ = b;
    _ = c;
    const aa = try reg.ensureLoaded("a");
    reg.release(aa); // a now newest
    const bb = try reg.ensureLoaded("b");
    reg.release(bb); // b now newest, a oldest
    const cc = try reg.ensureLoaded("c");
    reg.release(cc); // c now newest, a oldest

    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("", false).?;
        try testing.expectEqualStrings("a", lru.id);
    }

    // Hold a refcount on `a` — eviction should now skip it and pick `b`.
    const held = try reg.ensureLoaded("a");
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("", false).?;
        try testing.expectEqualStrings("b", lru.id);
    }
    reg.release(held);

    // Exclude `a` explicitly — pick `b` even with `a` released.
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("a", false).?;
        try testing.expectEqualStrings("b", lru.id);
    }
}

test "ModelRegistry: snapshot places default first then most-recent" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);
    try reg.setDefault("b");

    // Touch c last so it floats to the top of non-default entries.
    const cc = try reg.ensureLoaded("c");
    reg.release(cc);
    _ = c;

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 3), snap.len);
    try testing.expectEqualStrings("b", snap[0].id); // default first
    try testing.expectEqualStrings("c", snap[1].id); // most-recent of rest
    try testing.expectEqualStrings("a", snap[2].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqual(@as(u64, 200), snap[0].bytes_resident);
    try testing.expectEqualStrings("ready", snap[0].state);
}

test "ModelRegistry: snapshot reports unloaded entries" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try reg.registerStub("ghost", "/path/ghost", 4096);
    _ = try makeReadyStub(reg, "live", 1024);
    try reg.setDefault("live");

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 2), snap.len);
    try testing.expectEqualStrings("live", snap[0].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqualStrings("ghost", snap[1].id);
    try testing.expect(!snap[1].loaded);
    try testing.expectEqualStrings("unloaded", snap[1].state);
    try testing.expectEqual(@as(?u64, 4096), snap[1].bytes_on_disk);
}

test "ModelRegistry: markReadyLocked sums resident bytes" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 250);
    try testing.expectEqual(@as(u64, 350), reg.current_resident_bytes);
}

test "ModelRegistry: peek does not refcount" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const peeked = reg.peek("foo").?;
    try testing.expectEqual(lm, peeked);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    try testing.expectEqual(@as(?*LoadedModel, null), reg.peek("nope"));
}

/// Attach a decode-capable tokenizer whose vocabulary is `tokens` (id → piece)
/// to `lm`, the way the real loader hands ownership to the entry.
fn attachTestTokenizer(lm: *LoadedModel, tokens: []const struct { u32, []const u8 }) !void {
    const tok = try lm.allocator.create(Tokenizer);
    tok.* = Tokenizer.initEmptyForTests(lm.allocator, .byte_level_bpe);
    for (tokens) |t| try tok.id_to_token.put(t[0], t[1]);
    lm.tokenizer = tok;
}

test "grammar token-byte table is per MODEL, never a process-wide singleton" {
    // Two resident models, two vocabularies, the SAME ids meaning different
    // bytes. A table built for one and handed to the other maps every id to
    // the wrong bytes, so the JSON grammar mask allows tokens whose real
    // bytes are off-schema — live, muse served under LFM2.5's
    // table answered a `json_object` request with "## Attributes".
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();

    const a = try makeReadyStub(reg, "model-a", 1024);
    try attachTestTokenizer(a, &.{ .{ 0, "{" }, .{ 1, "##" } });
    const b = try makeReadyStub(reg, "model-b", 1024);
    try attachTestTokenizer(b, &.{ .{ 0, "##" }, .{ 1, "{" } });

    const tb_a = try a.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("{", tb_a.bytes[0].?);
    try testing.expectEqualStrings("##", tb_a.bytes[1].?);

    const tb_b = try b.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("##", tb_b.bytes[0].?);
    try testing.expectEqualStrings("{", tb_b.bytes[1].?);

    // Cached per entry: a second call hands back the same table, not a rebuild.
    try testing.expectEqual(tb_b, try b.grammarTokenBytes(testing.allocator, io));
}

// ── Eviction planner + reservation accounting (oversubscription fix) ──
//
// These pin the invariant that prevented the Metal-OOM crash: a cold load
// reserves its estimate so a concurrent load sees the pending allocation, and
// the planner evicts enough LRU victims to fit (multi-victim) or fails cleanly
// (→ 503) rather than loading anyway and oversubscribing GPU memory.

/// Claim `.loading` + reserve `estimate` for a fresh stub, the way the
/// scheduler's ensureLoaded slow path does. Returns the loading entry.
fn beginLoad(reg: *ModelRegistry, id: []const u8, estimate: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, estimate);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    reg.reserveLoadLocked(stub, estimate);
    return stub;
}

test "planEvictions: evicts one LRU victim to fit the memory budget" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40); // oldest
    _ = try makeReadyStub(reg, "b", 40);
    try testing.expectEqual(@as(u64, 80), reg.current_resident_bytes);

    const c = try beginLoad(reg, "c", 40); // 80 + 40 = 120 > 100 → must evict
    try testing.expectEqual(@as(u64, 40), reg.reserved_bytes);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(c.id, &buf, 0).?;
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqualStrings("a", buf[0].id); // LRU victim
    try testing.expectEqual(LoadState.evicting, buf[0].state);
}

test "Sushi's retained state counts toward Metal and the resident cap, outside MLX" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 100, null);
    defer reg.deinit();
    const sushi = try makeReadyStub(reg, "sushi", 40);
    var active: u64 = 65;
    var served: Served = undefined;
    served.kind = .sushi;
    served.table = &@import("../../testing/fake_engine.zig").memory_only;
    served.handle = &active;
    sushi.engine = &served;
    defer sushi.engine = null;
    _ = try makeReadyStub(reg, "mlx", 30);
    const next = try beginLoad(reg, "next", 20);
    const last_use = sushi.last_used_ns;
    try testing.expectEqual(65, reg.otherMetalBytes());
    const usage = reg.residentUsage(testing.io);
    try testing.expectEqual(last_use, sushi.last_used_ns);
    try testing.expectEqual(0, sushi.refcount.load(.acquire));
    try testing.expectEqual(70, usage.weights);
    try testing.expectEqual(30, usage.weights_live);
    try testing.expectEqual(65, usage.sushi.active);
    try testing.expectEqual(95, usage.total());
    reg.mutex.lockUncancelable(testing.io);
    var victims: [1]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(next.id, &victims, 30));
    try testing.expectEqual(sushi, victims[0]);
    reg.unmarkEvictingLocked(sushi);
    reg.mutex.unlock(testing.io);
    // The SSD writer can drop a snapshot after the request has finished.
    active = 40;
    try testing.expectEqual(40, reg.residentUsage(testing.io).sushi.active);
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(next.id, &victims, 30));
}

test "planEvictions: live memory above the billed weights forces an eviction" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40);
    _ = try makeReadyStub(reg, "b", 40);
    const c = try beginLoad(reg, "c", 10); // billed 80 + 10 = 90 <= 100

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(c.id, &buf, 0));
    // KV, caches and a wired table put 95 bytes live: 95 + 10 > 100.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(c.id, &buf, 95));
    try testing.expectEqualStrings("a", buf[0].id);
}

test "planEvictions: an idle victim's prefix cache counts as freed live memory (#927)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 100, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 40);
    const hc = try testing.allocator.create(HotPrefixCache);
    hc.* = HotPrefixCache.init(testing.allocator, 4);
    hc.current_kv_bytes = 50;
    a.prefix_cache = hc;
    const b = try beginLoad(reg, "b", 50);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    // 95 live = a's 40 weights + its 50-byte cache + 5: evicting a leaves 5 + 50 <= 100.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(b.id, &buf, 95));
    try testing.expectEqualStrings("a", buf[0].id);
}

test "bytesBeside counts every other loaded model at its bill or its measure, whichever is larger" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 4, 100, null);
    defer reg.deinit();
    const job = try makeReadyStub(reg, "job", 40);
    try testing.expectEqual(@as(u64, 0), reg.bytesBeside(io, job));
    const lazy = try makeReadyStub(reg, "lazy", 15);
    lazy.bytes_live = 7;
    const cache = try makeReadyStub(reg, "cache", 10);
    reg.noteMediaBytes(io, cache, 20, 40);
    reg.noteMediaBytes(io, cache, 60, 58);
    try testing.expectEqual(@as(u64, 15 + 18), reg.bytesBeside(io, job));
    // A model on its way out holds its memory until the inference thread unloads it.
    reg.mutex.lockUncancelable(io);
    reg.markEvictingLocked(lazy);
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 15 + 18), reg.bytesBeside(io, job));
}

test "planEvictions: a victim frees the live bytes its load measured, not just its bill (#1064)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 100, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 10);
    a.bytes_live = 80;
    const b = try beginLoad(reg, "b", 50);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    // 85 live, 80 of them a's: evicting a leaves 5 + 50 <= 100.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(b.id, &buf, 85));
    try testing.expectEqualStrings("a", buf[0].id);
}

test "planEvictions: multi-victim — evicts as many as needed to fit" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40);
    _ = try makeReadyStub(reg, "b", 40);
    _ = try makeReadyStub(reg, "c", 40); // current = 120 (budget shrank under us)

    const d = try beginLoad(reg, "d", 40); // need to free 2×40 to fit 40 in 100
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(d.id, &buf, 0).?;
    try testing.expectEqual(@as(usize, 2), n); // a and b (the two oldest)
}

test "planEvictions: returns null and rolls back when every victim is pinned" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 80);
    _ = a.refcount.fetchAdd(1, .acq_rel); // pinned by an in-flight request

    const b = try beginLoad(reg, "b", 80); // 80 + 80 = 160 > 100 → must evict a
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    const plan = reg.planEvictionsLocked(b.id, &buf, 0);
    try testing.expectEqual(@as(?usize, null), plan); // can't evict the pinned victim
    try testing.expectEqual(LoadState.ready, a.state); // rolled back, not left .evicting
    // Scheduler then rolls back the load → releases the reservation.
    reg.markUnloadedLocked(b);
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    a.refcount.store(0, .release);
}

test "RAM: idle models unload oldest first, as few as fit the load" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 1000, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 70); // oldest
    _ = try makeReadyStub(reg, "b", 10);
    const c = try beginLoad(reg, "c", 140); // far under the 1000 cap

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 140 }, 140));
    try testing.expectEqual(@as(usize, 1), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 80 }, 140));
    try testing.expectEqualStrings("a", buf[0].id);
    try testing.expectEqual(LoadState.evicting, buf[0].state);
    try testing.expectEqual(LoadState.ready, reg.entries.get("b").?.state);
}

test "RAM: evict only models that free the required resource and only with a complete plan" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const ane = try makeReadyStub(reg, "ane", 4);
    const gguf = try makeReadyStub(reg, "gguf", 8);
    var cpu: Served = undefined;
    cpu.kind = .ane;
    var gpu: Served = undefined;
    gpu.kind = .llama;
    ane.engine = &cpu;
    gguf.engine = &gpu;
    defer ane.engine = null;
    defer gguf.engine = null;
    const room: LoadRoom = .{ .ram = 4, .metal = 3 };
    try testing.expectEqual(@as(u64, 4), room.afterUnload(gguf).available());
    try testing.expectEqual(@as(u64, 3), room.afterUnload(ane).available());
    try testing.expectEqual(@as(u64, 7), room.afterUnload(gguf).afterPrompts(3).available());

    var buf: [2]*LoadedModel = undefined;
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked("new", buf[0..1], room, 7));
    try testing.expectEqual(LoadState.ready, ane.state);
    try testing.expectEqual(LoadState.ready, gguf.state);
    try testing.expectEqual(@as(usize, 1), reg.planRamEvictionsLocked("new", &buf, .{ .ram = 8, .metal = 3 }, 7));
    try testing.expect(buf[0] == gguf);
    reg.unmarkEvictingLocked(gguf);
    try testing.expectEqual(@as(usize, 1), reg.planRamEvictionsLocked("new", &buf, .{ .ram = 4 }, 7));
    try testing.expect(buf[0] == ane);
    reg.unmarkEvictingLocked(ane);
    try testing.expectEqual(@as(usize, 2), reg.planRamEvictionsLocked("new", &buf, room, 7));
}

test "RAM: nothing unloads when even every idle model cannot fit the load, and busy ones never" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 1000, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 40); // oldest, but serving a request
    _ = a.refcount.fetchAdd(1, .acq_rel);
    defer a.refcount.store(0, .release);
    const b = try makeReadyStub(reg, "b", 10);
    const c = try beginLoad(reg, "c", 100);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 20 }, 100));
    try testing.expectEqual(LoadState.ready, b.state);
    try testing.expectEqual(@as(usize, 1), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 20 }, 25));
    try testing.expectEqualStrings("b", buf[0].id);
    try testing.expectEqual(LoadState.ready, a.state);
}

test "reservation: concurrent in-flight load is visible in the budget gate" {
    // The crash's core: load #2's gate must SEE load #1's pending bytes, even
    // though #1 hasn't reached markReady. With both reserved, the gate trips.
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try beginLoad(reg, "a", 60); // in-flight, not yet ready: reserved=60
    _ = try beginLoad(reg, "b", 60); // in-flight too: reserved=120
    try testing.expectEqual(@as(u64, 120), reg.reserved_bytes);
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
    // A third load sees reserved=120 (+its own) → over the 100 budget, and with
    // no `.ready` victim to evict, the plan fails (→ 503) instead of loading.
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf, 0));
}

test "planEvictions: a transcription's aligner and diarizer take no model slot" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const aligner = try reg.registerStubWithArch("aligner", "aligner", 10, "qwen3_forced_aligner"); // the oldest
    const chat = try makeReadyStub(reg, "chat", 10);
    _ = try makeReadyStub(reg, "asr", 10);
    const diarizer = try reg.registerStubWithArch("diarizer", "diarizer", 10, "nemotron_diarization");
    const image = try reg.registerStub("image", "image", 10);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    reg.markReadyLocked(aligner, 10);
    try testing.expect(reg.tryBeginLoadLocked(diarizer));
    reg.reserveLoadLocked(diarizer, 10);
    var buf: [16]*LoadedModel = undefined;
    // chat and asr fill the two slots; the companions sit beside them.
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(diarizer.id, &buf, 0));
    reg.markReadyLocked(diarizer, 10);
    // A third model that takes a slot evicts the oldest that holds one, never a companion.
    try testing.expect(reg.tryBeginLoadLocked(image));
    reg.reserveLoadLocked(image, 10);
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(image.id, &buf, 0));
    try testing.expectEqual(chat, buf[0]);
}

test "planEvictions: another model still loading counts against the model cap" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 10);
    _ = try beginLoad(reg, "b", 10); // in flight: becomes the second resident model
    const c = try beginLoad(reg, "c", 10);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    // a + b + c would be three models under a cap of two: `a` has to go.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(c.id, &buf, 0));
    try testing.expectEqualStrings("a", buf[0].id);
}

fn noLiveBytes() u64 {
    return 0;
}

test "planEvictions: a load waits out an unload in flight instead of refusing" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 10);
    reg.mutex.lockUncancelable(io);
    reg.markEvictingLocked(a);
    reg.mutex.unlock(io);
    const b = try beginLoad(reg, "b", 10);
    const Unload = struct {
        fn finish(r: *ModelRegistry, e: *LoadedModel) void {
            testing.io.sleep(.fromMilliseconds(50), .awake) catch {};
            r.mutex.lockUncancelable(r.io);
            r.accountEvictedLocked(10);
            r.finalizeEvictionLocked(e);
            r.mutex.unlock(r.io);
        }
    };
    const unload = try std.Thread.spawn(.{}, Unload.finish, .{ reg, a });
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    const plan = reg.planEvictionsAfterUnloadsLocked(b.id, &buf, noLiveBytes);
    reg.mutex.unlock(io);
    unload.join();
    try testing.expectEqual(@as(?usize, 0), plan);
}

test "planEvictions: an unload still waiting on a reader is not waited for" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 10);
    _ = a.refcount.fetchAdd(1, .acq_rel);
    reg.mutex.lockUncancelable(io);
    reg.markEvictingLocked(a);
    reg.mutex.unlock(io);
    const b = try beginLoad(reg, "b", 10);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsAfterUnloadsLocked(b.id, &buf, noLiveBytes));
    a.refcount.store(0, .release);
}

test "reservation: released back to zero on markReady / markUnloaded" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 0, null);
    defer reg.deinit();
    const a = try beginLoad(reg, "a", 500);
    try testing.expectEqual(@as(u64, 500), reg.reserved_bytes);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(a, 480); // actual differs from estimate
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes); // reservation cleared
    try testing.expectEqual(@as(u64, 480), reg.current_resident_bytes); // actual counted
    try testing.expectEqual(@as(u64, 0), a.load_estimate);
}

test "ModelRegistry: first chat-capable ready load becomes the default on a headless server" {
    // gen-first→chat-later hole: a server started headless
    // (no --model) has no default, so requests addressing the "mlx-serve"
    // alias 503 with no_model even after the user loads a chat model via
    // /v1/load-model. The FIRST chat-capable load is promoted; media engines
    // and embedding encoders never qualify; an existing default is never
    // stolen.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();

    // A ready MEDIA model must not become the default.
    const mesh = try reg.registerStub("hy3d", "/m/hy3d", 64);
    var mesh_cfg = model_mod.ModelConfig{};
    mesh_cfg.model_type = "hunyuan3d_2_1";
    mesh.config = &mesh_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(mesh, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("", reg.default_id);

    // A ready embedding ENCODER must not become the default.
    const bge = try reg.registerStub("bge", "/m/bge", 64);
    var bge_cfg = model_mod.ModelConfig{};
    bge_cfg.model_type = "bert";
    bge_cfg.is_encoder_only = true;
    bge.config = &bge_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(bge, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("", reg.default_id);

    // Nor a decoder embedder (Qwen3-Embedding): its pooling contract says what it is for.
    const emb = try reg.registerStub("emb", "/m/emb", 64);
    var emb_cfg = model_mod.ModelConfig{};
    emb_cfg.model_type = "qwen3";
    emb_cfg.pooling_mode = .last_token;
    emb.config = &emb_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(emb, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("", reg.default_id);

    // Nor a qwen3 trunk behind an audio tower (Qwen3-ASR, its forced aligner).
    const asr = try reg.registerStub("asr", "/m/asr", 64);
    var asr_cfg = model_mod.ModelConfig{};
    asr_cfg.model_type = "qwen3";
    asr_cfg.qwen_audio = .{};
    asr.config = &asr_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(asr, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("", reg.default_id);

    // The first chat-capable load IS promoted...
    const chat = try reg.registerStub("gemma", "/m/gemma", 64);
    var chat_cfg = model_mod.ModelConfig{};
    chat_cfg.model_type = "gemma4";
    chat.config = &chat_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("gemma", reg.default_id);

    // ...and the alias resolves to it now.
    const via_alias = try reg.ensureLoaded("mlx-serve");
    try testing.expectEqual(chat, via_alias);
    reg.release(via_alias);

    // A promoted default follows the latest chat load...
    const chat2 = try reg.registerStub("qwen", "/m/qwen", 64);
    var chat2_cfg = model_mod.ModelConfig{};
    chat2_cfg.model_type = "qwen3";
    chat2.config = &chat2_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("qwen", reg.default_id);

    // ...but an explicit default is never stolen.
    try reg.setDefault("gemma");
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("gemma", reg.default_id);

    // The configs are STACK-allocated test doubles — detach them before
    // registry deinit tries to free entry-owned configs.
    mesh.config = null;
    bge.config = null;
    emb.config = null;
    asr.config = null;
    chat.config = null;
    chat2.config = null;
}

test "ModelRegistry: rescan adds new stubs and removes missing ones" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    // One model present at boot.
    try tmp.dir.createDirPath(io, "org/first");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const first = reg.peek("org/first") orelse return error.TestExpectedResult;

    try tmp.dir.deleteTree(io, "org/first");

    try tmp.dir.createDirPath(io, "org/second");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/config.json", .data = "{\"model_type\":\"minimax_h3\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/transformer.safetensors", .data = "0123" });

    try testing.expectEqual(@as(u32, 1), try reg.rescan());
    const stub = reg.peek("org/second") orelse return error.TestExpectedResult;
    try testing.expectEqualStrings("minimax_h3", stub.arch_hint);
    try testing.expectEqual(LoadState.unloaded, stub.state);
    try testing.expect(reg.peek("org/first") == null);
    try testing.expectEqualStrings("org/first", first.id);
    try testing.expectEqual(@as(u32, 0), try reg.rescan());
    try testing.expectEqual(stub, reg.peek("org/second").?);

    const manual = try reg.registerStub("manual", "/path/to/manual", null);
    try reg.setDefault(stub.id);
    try tmp.dir.deleteTree(io, "org/second");
    try testing.expectEqual(@as(u32, 0), try reg.rescan());
    try testing.expectEqual(stub, try reg.resolveEntry(""));
    try testing.expectEqual(manual, reg.peek("manual").?);

    try reg.setDefault(manual.id);
    const generation = reg.generation.load(.monotonic);
    try testing.expectEqual(@as(u32, 0), try reg.rescan());
    try testing.expect(reg.peek(stub.id) == null);
    try testing.expect(reg.generation.load(.monotonic) > generation);
    try testing.expectError(error.UnknownModelId, reg.resolveEntry(stub.id));
}

test "ModelRegistry: rescan adds no second entry for a folder registered through a symlink" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "lib");
    try tmp.dir.symLink(io, "lib", "link", .{ .is_directory = true });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const lib = try std.fs.path.join(testing.allocator, &.{ base, "lib" });
    defer testing.allocator.free(lib);
    const via_link = try std.fs.path.join(testing.allocator, &.{ base, "link", "org", "m" });
    defer testing.allocator.free(via_link);

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{lib});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    try tmp.dir.createDirPath(io, "lib/org/m");
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/org/m/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/org/m/model.safetensors", .data = "0123" });

    _ = try reg.registerByPath(io, via_link, null);
    try testing.expectEqual(@as(u32, 0), try reg.rescan());
    try testing.expectEqual(@as(u32, 1), reg.entries.count());
}

test "ModelRegistry: rescan clears a failed load so the completed dir can load again" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "org/broken");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "0123" });
    try tmp.dir.createDirPath(io, "org/fine");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const broken = reg.peek("org/broken") orelse return error.TestExpectedResult;
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(broken, "FileNotFound");
    reg.mutex.unlock(io);

    // The download finishes after the failed load.
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "01234567" });

    try testing.expectEqual(@as(u32, 0), try reg.rescan());
    try testing.expectEqual(LoadState.unloaded, broken.state);
    try testing.expectEqual(@as(?[]const u8, null), broken.error_name);
    try testing.expectEqual(@as(?u64, 8), broken.bytes_on_disk);
    const fine = reg.peek("org/fine") orelse return error.TestExpectedResult;
    try testing.expectEqual(LoadState.unloaded, fine.state);
    try testing.expectEqual(@as(?u64, 4), fine.bytes_on_disk);
}

test "ModelRegistry: a GGUF --model file joins the discovered catalog without a second row" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "org/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/pack/a.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/pack/b.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "org/sibling");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/sibling/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/sibling/model.safetensors", .data = "0123" });
    try tmp.dir.createDirPath(io, "b");
    try tmp.dir.writeFile(io, .{ .sub_path = "b/config.json", .data = "{\"model_type\":\"llama\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const listed = reg.entries.count();

    // The file its folder serves is that folder's entry.
    const picked = try std.fs.path.join(testing.allocator, &.{ root, "org", "pack", "a.gguf" });
    defer testing.allocator.free(picked);
    try testing.expectEqualStrings("org/pack", (try reg.entryForFile("a", picked, 4)).id);
    try testing.expectEqual(listed, reg.entries.count());
    try testing.expect(reg.peek("org/sibling") != null);

    // Another quant is a model of its own; its stem is taken by the dir `b`, so it keeps its file name.
    const other = try std.fs.path.join(testing.allocator, &.{ root, "org", "pack", "b.gguf" });
    defer testing.allocator.free(other);
    const e = try reg.entryForFile("b", other, 4);
    try testing.expectEqualStrings("b.gguf", e.id);
    try testing.expectEqualStrings(other, e.path);
    try testing.expectEqual(listed + 1, reg.entries.count());
}

test "ModelRegistry: registerByPath registers under the caller's org/name id" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    try tmp.dir.createDirPath(io, "org/name");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/name/config.json", .data = "{\"model_type\":\"llama\"}" });
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/org/name", .{root_buf[0..root_len]});
    defer testing.allocator.free(path);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const id = try reg.registerByPath(io, path, "org/name");
    try testing.expectEqualStrings("org/name", id);
    try testing.expect(reg.peek("org/name") != null);
    try testing.expectEqualStrings(id, try reg.registerByPath(io, path, "org/name"));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

test "UnloadMark: models unloaded together count as one pending release" {
    var m: UnloadMark = .{};
    m.record(1_000, 70);
    m.record(1_200, 17);
    try testing.expectEqual(@as(u64, 87), m.bytes);
    m.record(1_200 + UNLOAD_SETTLE_MS + 1, 5);
    try testing.expectEqual(@as(u64, 5), m.bytes);
}

test "keep_resident: no resident cap, idle sweep or RAM preflight unloads a pinned model" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const pinned = try makeReadyStub(reg, "pinned", 40); // oldest
    pinned.keep_resident = true;
    const b = try makeReadyStub(reg, "b", 40);
    const c = try beginLoad(reg, "c", 40);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    try testing.expectEqual(b, reg.pickLruEvictable(c.id, false).?);
    const far = b.last_used_ms.load(.acquire) + 900_000;
    try testing.expectEqual(b, reg.pickIdleEvictable(far, 900_000).?);
    try testing.expect(!ModelRegistry.idleEvictable(pinned, far, 900_000));
    var buf: [16]*LoadedModel = undefined;
    // RAM: only b's 40 bytes are reachable, so a load needing 80 unloads nothing.
    try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 0 }, 80));
    // Cap 1: c fits only by unloading the pinned model too, so the plan refuses and rolls back.
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf, 0));
    try testing.expectEqual(LoadState.ready, pinned.state);
    try testing.expectEqual(LoadState.ready, b.state);
    try testing.expectEqual(pinned, reg.keptResidentLocked().?);
    reg.markUnloadedLocked(c);
}

test "keep_resident: pinning and unpinning a resident model applies without a reload" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 40); // oldest
    const b = try makeReadyStub(reg, "b", 40);
    const c = try beginLoad(reg, "c", 40);
    defer {
        reg.mutex.lockUncancelable(io);
        reg.markUnloadedLocked(c);
        reg.mutex.unlock(io);
    }
    var cache: model_settings.Cache = .{ .path = "", .alloc = testing.allocator };
    defer cache.deinit();
    reg.pin_settings = &cache;
    a.last_used_ms.store(b.last_used_ms.load(.acquire) - 1_000, .release); // stubs made in one ms would tie
    var buf: [16]*LoadedModel = undefined;
    const far = b.last_used_ms.load(.acquire) + 900_000;

    // Pinned in the file while `.ready`: no reload, and every automatic picker passes it over.
    cache.settings = try model_settings.parse(testing.allocator, "{\"a\": {\"keep_resident\": true}}");
    reg.refreshKeepResident();
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expectEqual(LoadState.ready, a.state);
        try testing.expectEqual(b, reg.pickLruEvictable(c.id, false).?);
        try testing.expectEqual(b, reg.pickIdleEvictable(far, 900_000).?);
        try testing.expect(!ModelRegistry.idleEvictable(a, far, 900_000));
        try testing.expectEqual(@as(usize, 0), reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 0 }, 80));
    }

    // Unpinned the same way: it is the oldest idle model again.
    cache.settings.deinit();
    cache.settings = try model_settings.parse(testing.allocator, "{\"a\": {\"keep_resident\": false}}");
    reg.refreshKeepResident();
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expectEqual(a, reg.pickLruEvictable(c.id, false).?);
        try testing.expectEqual(a, reg.pickIdleEvictable(far, 900_000).?);
        try testing.expect(ModelRegistry.idleEvictable(a, far, 900_000));
        const n = reg.planRamEvictionsLocked(c.id, &buf, .{ .ram = 0 }, 80);
        for (buf[0..n]) |v| reg.markUnloadedLocked(v);
        try testing.expectEqual(@as(usize, 2), n);
    }
}

test "model queue: a default promoted during lock contention is visible to lookup and acquisition" {
    const Promote = struct {
        var registry: *ModelRegistry = undefined;

        fn onWait(_: ?*anyopaque, _: *const u32, _: u32) void {
            registry.default_id = registry.peekLocked("new").?.id;
            registry.mutex.unlock(testing.io);
        }
    };
    var io = testing.io;
    var vt = io.vtable.*;
    vt.futexWaitUncancelable = Promote.onWait;
    io.vtable = &vt;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    Promote.registry = reg;
    (try reg.registerStub("old", "/old", 1)).state = .ready;
    const new = try reg.registerStub("new", "/new", 1);
    new.state = .ready;
    try reg.setDefault("old");
    reg.mutex.lockUncancelable(io);
    try testing.expectEqual(new, try reg.resolveEntry(""));
    try reg.setDefault("old");
    reg.mutex.lockUncancelable(io);
    const held = try reg.ensureLoaded("mlx-serve");
    defer reg.release(held);
    try testing.expectEqual(new, held);
}
