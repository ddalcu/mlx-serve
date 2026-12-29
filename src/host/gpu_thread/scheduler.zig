//! The GPU thread's shared state: the queues connection threads post to, the slots in flight, the launch settings
//! that shape every load, and the numbers `/props` and `/metrics` read. The MLX engine runs the thread and owns the
//! work (`engines/mlx/scheduler.zig`); the host reaches it through `host/engines/mlx.zig`.

const std = @import("std");
const handles = @import("../../abi/mlx_handles.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const system = @import("../../sdk/util/system.zig");
const metrics_mod = @import("../metrics/metrics.zig");
const engines_served = @import("../engines/served.zig");
const model_registry_mod = @import("../registry/registry.zig");
const requests = @import("requests.zig");
const params = @import("params.zig");
const mlx = @import("../../mlx/ffi.zig");
const mlx_engine = @import("../engines/mlx.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const LlamaSettings = @import("../../sdk/quant/gguf/llama_settings.zig").Settings;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const Transformer = handles.Transformer;
const VisionEncoder = handles.VisionEncoder;
const DrafterModel = handles.DrafterModel;
const DflashModel = handles.DflashModel;
const Slot = handles.Slot;
const PromiseLedger = params.PromiseLedger;
const VisionEncodeRequest = requests.VisionEncodeRequest;
const EmbedRequest = requests.EmbedRequest;
const LoadRequest = requests.LoadRequest;
const GenRequest = requests.GenRequest;
const UnloadRequest = requests.UnloadRequest;
const CacheExportRequest = requests.CacheExportRequest;
const CacheExportOutcome = requests.CacheExportOutcome;
const CacheImportRequest = requests.CacheImportRequest;
const CacheImportOutcome = requests.CacheImportOutcome;

/// Most slots one batched decode tick advances.
pub const MAX_BATCH_GROUP = @import("../../sdk/bases/run.zig").MAX_BATCH_ROWS;

/// Why a slot decodes serially beside company (`decode_serial_total{reason}`).
pub const BatchVerdict = enum {
    ok,
    spec_active,
    head_release_pending,
    grammar,
    logprobs,
    penalty,
    embedded_engine,
    arch,
    pad_waste,
    /// A spoken reply: one row a slot, its frames drawn between forwards.
    speech,
    /// The request names a `--lora-module` adapter: one forward serves one adapter, so it decodes alone.
    adapter,
    /// The request names a `+glp` variant: steered and plain rows never share a forward.
    glp,
};

/// Options for re-clamping the hot-cache budgets after residency changed.
pub const BudgetRevise = struct { exclude_bytes: u64 = 0, quiet: bool = false };

/// The kernel's memory-pressure level, debounced: critical counts on its second reading in a row, warning once it has
/// held `WARNING_HOLD_MS` (a prefill's own transient must not shrink the cache), a better level after `BETTER_HOLD_MS`.
pub const PressureGauge = struct {
    /// False: the level is never read and no cache follows it.
    enabled: bool = true,
    /// 0 normal, 1 warning, 2 critical.
    level: u2 = 0,
    read_ms: ?i64 = null,
    pending: u2 = 0,
    since_ms: ?i64 = null,
    /// The kernel has answered: a platform with no level is never watched.
    readable: bool = false,

    pub const Move = enum { worse, eased };

    const READ_EVERY_MS: i64 = 1_000;
    const WARNING_HOLD_MS: i64 = 5_000;
    const BETTER_HOLD_MS: i64 = 30_000;

    /// Which way the level moved, or null when it did not or no reading is due: the caller then has nothing to do.
    pub fn sampleAt(self: *PressureGauge, now_ms: i64) ?Move {
        if (!self.enabled) return null;
        if (self.read_ms) |t| if (now_ms - t < READ_EVERY_MS) return null;
        self.read_ms = now_ms;
        const kernel = system.pressureOverrideLevel() orelse system.memoryPressureLevel();
        if (kernel == 0) return null;
        self.readable = true;
        return self.observe(kernel, now_ms);
    }

    /// One reading of the kernel's level (1 normal, 2 warning, 4 critical) taken at `now_ms`.
    fn observe(self: *PressureGauge, kernel: u32, now_ms: i64) ?Move {
        const step = stepOf(kernel);
        if (step == self.level) {
            self.since_ms = null;
            return null;
        }
        const worse = step > self.level;
        if (self.since_ms == null or worse != (self.pending > self.level) or (step == 2 and self.pending < 2)) {
            self.since_ms = now_ms;
            self.pending = step;
        }
        // Only what held for the whole window applies.
        self.pending = if (worse) @min(self.pending, step) else @max(self.pending, step);
        if (!self.due(worse, now_ms - self.since_ms.?)) return null;
        self.level = self.pending;
        self.since_ms = null;
        return if (worse) .worse else .eased;
    }

    pub fn levelName(self: *const PressureGauge) []const u8 {
        const names = [_][]const u8{ "normal", "warning", "critical" };
        return names[@min(self.level, 2)];
    }

    /// A level change is waiting out its window.
    pub fn settling(self: *const PressureGauge) bool {
        return self.since_ms != null;
    }

    fn due(self: *const PressureGauge, worse: bool, held_ms: i64) bool {
        if (self.pending == 2) return held_ms > 0;
        return held_ms >= if (worse) WARNING_HOLD_MS else BETTER_HOLD_MS;
    }

    fn stepOf(kernel: u32) u2 {
        if (kernel >= 4) return 2;
        return if (kernel >= 2) 1 else 0;
    }
};

/// One hot-cache entry as the connection-thread guard sees it (`Scheduler.hot_cache_digests`).
pub const HotCacheDigest = struct {
    fingerprint: u64,
    len: u32,
    kv_bytes: u64,
    restorable_len: u32 = 0,
    prefix_hash: u64 = 0,
    variant: u64 = 0,
    has_tools: bool = false,
    quant: KVQuantConfig = .dense,
    /// The cache the entry is in, compared only, never read.
    cache: ?*const handles.HotPrefixCache = null,
    /// When set, no entry: what this model's cache holds beyond what other models' work can count on.
    rest_of: ?u64 = null,
};

/// One per server. Created by the engine (`mlx.start`), which spawns the GPU thread that drains these queues.
pub const Scheduler = struct {
    allocator: std.mem.Allocator,
    io: std.Io,

    // ── Plan 05 — multi-model state. Source of truth for model fields is
    //    `current_model` (a borrowed *LoadedModel owned by the registry).
    //    The fields below (`xfm`, `weights`, …) are *borrowed views* into
    //    `current_model` set at load time so existing scheduler-internal
    //    code can keep reading them as fields. Phase D will refresh these
    //    views on every model swap inside `pickNextTickWork`.
    registry: *ModelRegistry,
    current_model: ?*LoadedModel,

    // ── Borrowed views (non-owning). Cleared on shutdown via
    //    `clearCurrentModelViews`. Null only before load completes or after
    //    an eviction in Phase D.
    xfm: ?*Transformer,
    weights: ?*Weights,
    vision_encoder: ?*VisionEncoder,
    drafter: ?*DrafterModel,
    dflash: ?*DflashModel = null,
    drafter_block_size: u32,
    kv_quant_config: KVQuantConfig,
    /// `LoadParams.ctx_size` — the --ctx-size launch flag, kept for sizing
    /// GGUF stub configs on cold loads (see preloadGgufCpuState).
    gguf_ctx_size: u32,
    /// `--no-warmup-eager` and `--warmup-full`, retained for cold loads.
    warmup_eager: bool,
    warmup_full: bool,
    /// Warm-ups ready models still owe, first in first served (`warm_requests.tick`). Inference thread only.
    warm_queue: std.ArrayList(*handles.WarmUp) = .empty,
    /// 1 while a warm request is in `in_flight`: it is nobody's company. Guarded by `queue_mu`.
    warm_in_flight: u32 = 0,
    /// Launch-flag prefix-cache settings, retained so COLD-LOADED models
    /// (`ensureLoaded` → /v1/load-model, model switches) get the same
    /// prefix-cache behavior as the `--model` primary. Pre-plumbing these
    /// were hardcoded to (1, 0, stride 0) on the cold path, which silently
    /// crippled warm reuse — and disabled it entirely on hybrids — after
    /// every model switch.
    prefix_cache_capacity: u32,
    prefix_cache_ram_enabled: bool,
    prefix_cache_mem_bytes: u64,
    prefix_cache_mem_resolver: ?*const fn (*ModelConfig, u64, BudgetRevise, *u64) u64,
    prefix_cache_disk_bytes: u64,
    ssm_checkpoint_stride: u32,
    ssm_checkpoint_max: u32,
    /// Launch-flag MTP + embedded-llama.cpp settings, retained (same rationale
    /// as the prefix-cache fields above) so COLD-LOADED models — on-demand
    /// `/v1/load-model`, model switches — honor `--no-mtp` / `--mtp-max-depth` /
    /// the `--llama-*` flags like the `--model` primary. Pre-plumbing, the
    /// cold-load `LoadRequest` used its struct defaults, silently ignoring
    /// these flags on every on-demand load and model switch.
    mtp_enabled: bool,
    mtp_head_kv_quant: bool,
    mtp_depth: u32,
    llama: LlamaSettings,
    /// `--ane-prefill`, retained for cold loads (same class as `mtp_enabled`).
    ane_prefill: bool,
    ane: bool,
    splash: bool = true,
    ane_slots: u32,
    ane_chunk_resolver: ?*const fn (*ModelConfig) u32,
    ane_headroom_resolver: ?*const fn (*const ModelConfig, u32) u64,
    /// Launch-flag drafter settings, retained for cold loads. `--no-drafter`
    /// became load-bearing on this path the moment `dflash.resolveInDirDrafter`
    /// started probing `<model_dir>/drafter` at load: without it here, a server
    /// launched with speculation off re-enabled it on every model switched to.
    /// `drafter_dir` is the launch `--drafter` path and `primary_model_dir` the
    /// `--model` (or headless `--dist-model`) it belongs to — see `coldLoadDrafterDir` for why it is not
    /// simply copied across.
    no_drafter: bool,
    drafter_dir: []const u8,
    primary_model_dir: []const u8,
    draft_block_size: u32,
    draft_block_size_explicit: bool,

    // ── Borrowed refs (CPU-only state owned by the LoadedModel). ──
    drafter_path: []const u8,

    /// Phase A6 → Plan 05: per-model hot prefix cache. Pre-Plan-05 this was
    /// a server-owned global; Plan 05 moves it onto `LoadedModel` so each
    /// model gets isolation by construction. Borrowed view here is the
    /// current model's cache (or null when the cache isn't applicable for
    /// the model, e.g. hybrid SSM archs).
    hot_prefix_cache: ?*handles.HotPrefixCache,
    valkey_tier: ?*handles.ValkeyTier = null,
    /// Resident hot-cache bytes, published for the connection thread: `hot_prefix_cache` is
    /// inference-thread state, freed on every model switch, so the guard reads this number
    /// and never the pointer.
    resident_hot_cache_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// KV + recurrent state the decoding slots own, published once per tick (`/props`).
    resident_live_kv_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Per-slot context snapshot for `/metrics.json`, published with the above under `queue_mu`.
    live_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    live_session_count: usize = 0,
    /// Every ready model's hot-cache entries for `/metrics.json`, under `digest_mu`.
    cached_sessions: [metrics_mod.MAX_SESSIONS]metrics_mod.Session = undefined,
    cached_session_count: usize = 0,

    /// Hot-cache probes, published with the residency: bytes its two SSD holders keep (in no other figure), bytes
    /// slots hold by checkout (billed above AND as live KV), and what every eviction since load was billed against
    /// what the allocator returned for it.
    hot_cache_parked_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    hot_cache_checked_out_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    hot_cache_evicted_billed_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    hot_cache_evicted_live_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    /// The part of the above an eviction can prove it will return (residency minus the largest entry).
    reclaimable_hot_cache_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Set on unload: the OS hands freed pages back lazily, so the budget revise repeats
    /// before each prefill batch while this is armed and settles as the ceiling recovers.
    budget_revise_sw: ?io_util.Stopwatch = null,
    /// Inference thread only. The running decode tick's clock: a slot that finishes inside the tick
    /// is charged its part before `finishSlot` records and publishes its decode time.
    decode_tick: ?io_util.Stopwatch = null,
    memory_pressure: PressureGauge = .{},
    /// When `followCacheSettings` last looked at model-settings.json.
    cache_settings_ms: i64 = 0,
    promise_ledger: PromiseLedger = .{},
    /// Inference thread only. Greater than 0 while a prefill started at a chunk boundary runs: it may
    /// tick decoders at its own boundaries but never admits.
    boundary_depth: u8 = 0,
    /// The prefill whose chunk boundary is hosting a nested admission; counted as company for memory.
    boundary_outer: ?*Slot = null,
    /// The request being prefilled at that boundary; in no queue, so `cancelAllInFlight` reads it here.
    /// Guarded by `queue_mu`.
    boundary_slot: ?*Slot = null,
    /// A running media job's estimated peak, kept off chat admitted between its steps.
    gen_reserve_bytes: u64 = 0,

    /// Per-entry digest snapshot the connection-thread guard reads instead of the cache.
    /// Replaced under `digest_mu` by the inference thread; readers copy under the lock.
    hot_cache_digests: []HotCacheDigest = &.{},
    /// The residency the digests describe, published in the same critical section.
    digest_residency: u64 = 0,
    digest_mu: std.Io.Mutex = .init,

    max_concurrent: u32,
    /// The launch's `--no-batched-decode` (`LoadParams`), read by admission.
    no_batched_decode: bool,
    /// The launch's cache transfer (`LoadParams.cache_transfer`): a load then hashes its pack for peers.
    cache_transfer: bool = false,
    /// Phase A7 test hook: when true, `runDecodeTick` forces the batched
    /// kernel even at `active.len == 1`. Set via the `MLX_SERVE_FORCE_BATCHED`
    /// environment variable (`=1` to enable). Test-only — production uses
    /// the auto-gate that drops to `runSingleDecodeTick` for single-slot
    /// requests because that path is bit-identical to legacy and supports
    /// speculative decoding (which the batched kernel doesn't).
    force_batched: bool,

    queue_mu: std.Io.Mutex,
    queue_cond: std.Io.Condition,
    pending: std.ArrayList(*Slot),
    decoding: std.ArrayList(*Slot),
    /// Slots an engine beside MLX runs on its own threads (`engines/mlx/runtime/offload.zig`), off the inference thread.
    offloaded: std.ArrayList(*Slot) = .empty,
    /// Cold Neural Engine builds running on their own threads (`aneBuildThread`).
    ane_builds: std.atomic.Value(u32) = .init(0),
    /// Those engines' live metrics; the sampler adds them to the GPU's.
    engine_gauges: engines_served.Gauges = .{},
    /// Phase A4: pending vision-encode requests. The inference thread drains
    /// these in the gap before/after each prefill+decode tick. Posting
    /// broadcasts on `queue_cond` to wake an idle inference thread.
    vision_queue: std.ArrayList(*VisionEncodeRequest),
    /// Pending embedding requests (encoder-only models). Same shape as
    /// vision_queue; serviced inline between decode ticks.
    embed_queue: std.ArrayList(*EmbedRequest),
    cache_export_queue: std.ArrayList(*CacheExportRequest) = .empty,
    cache_import_queue: std.ArrayList(*CacheImportRequest) = .empty,
    /// Phase D: pending cold-load requests. Conn threads post here via
    /// `scheduler.ensureLoaded`; the inference thread drains between ticks
    /// (load runs after cleanup + vision/embed, before prefill). Multiple
    /// concurrent requesters for the same id share one load via the
    /// `.loading` state on the entry — `ensureLoaded` only posts when it
    /// successfully flips the entry from `.unloaded` → `.loading`.
    load_queue: std.ArrayList(*LoadRequest),
    /// Pending media-generation jobs (image/audio/video). Conn threads post
    /// here via `runGeneration`; the inference thread runs each to completion
    /// between ticks (it owns the GPU stream — the sole mlx caller — so gen
    /// MLX ops + SSE writes to the parked connection are single-threaded).
    /// A long gen stalls chat decode for its duration; accepted tradeoff
    /// (single GPU, gen is the user's foreground action).
    gen_queue: std.ArrayList(*GenRequest),
    /// When a live job last ran (`io_util.nowMsMonotonic`): a prefill narrows while a live stream is active.
    live_gen_ms: i64 = 0,
    /// Pending model-unload jobs. Conn threads post here via `unloadModel`
    /// after marking the entry `.evicting` + draining its refcount; the
    /// inference thread frees the mlx state (stream-bound, like cleanup).
    unload_queue: std.ArrayList(*UnloadRequest),
    /// Slots awaiting cleanup. The conn thread queues a slot here in
    /// `complete()` instead of calling `slot.deinit()` directly — `deinit`
    /// frees mlx_arrays via refcount-decrement, and the underlying GPU
    /// memory release races against the inference thread's stream. The
    /// inference thread drains this queue between ticks where it owns the
    /// stream binding, so all mlx ops stay on one thread.
    cleanup_queue: std.ArrayList(*Slot),
    /// Metrics sink. Null when --metrics is off. Populated from LoadParams.
    /// Read once per REQUEST in `finishSlot` — never on the per-token path.
    metrics: ?*metrics_mod.Metrics,
    /// In-flight generated-token aggregate: the sum of `completion_tokens`
    /// over the slots still decoding, republished by the inference thread once
    /// per decode tick (O(1) at the tick boundary, NOT per token). The gauge
    /// sampler reads this race-free to derive a live tok/s — it never touches
    /// per-slot fields off-thread. Zero when nothing is decoding.
    inflight_generated_tokens: std.atomic.Value(u64),
    /// Tokens forwarded so far by the prefill currently running on the
    /// inference thread; 0 when no prefill is in flight. Mirror of
    /// `inflight_generated_tokens` for the OTHER phase — without it the metrics
    /// panel shows nothing while a multi-minute prefill pins the GPU, because
    /// prompt-token counters and prefill-time histograms only advance when the
    /// request finishes. Written per prefill CHUNK, read by the gauge sampler.
    inflight_prefill_tokens: std.atomic.Value(u64),
    /// Post-cache tail the in-flight prefill will forward, same scale as
    /// `inflight_prefill_tokens`; 0 when none is running.
    inflight_prefill_expected: std.atomic.Value(u64),
    /// Number of slots currently inside `runPrefill`. Set on entry, cleared on
    /// every exit — so the panel can say "prefilling" IMMEDIATELY, rather than
    /// waiting for the first 8192-token chunk to land (~40 s on a 27B).
    requests_prefilling: std.atomic.Value(u64),
    /// Counts `pending.len + decoding.len` for back-pressure.
    in_flight: u32,
    auxiliary_work_active: std.atomic.Value(bool) = .init(false),
    /// Callers blocked in `submit` for queue room or an engine session: waiting requests the pending list
    /// never held, so the queue gauges add them. Guarded by `queue_mu`.
    submit_waiting: u32 = 0,
    /// Capacity for back-pressure. `submit` waits when in_flight >= cap.
    /// `cap = max_concurrent + queue_depth`. queue_depth = 32 hardcoded
    /// (matches the legacy `max_queue_size`).
    queue_cap: u32,
    submit_cond: std.Io.Condition,
    /// Signaled when an engine session (beside MLX) is released in
    /// `complete()`, waking a `submit()` blocked waiting to claim it. Guarded by
    /// `queue_mu` together with `LoadedModel.session_claims`.
    session_cond: std.Io.Condition,

    inference_thread: ?std.Thread,
    /// Set as the inference thread returns: `deinit` joins only a thread that has.
    inference_done: std.atomic.Value(bool) = .init(false),
    shutdown: std.atomic.Value(bool),
    /// The shutdown flush's deadline on the `nowMsMonotonic` clock; 0 = off. Set before `shutdown`.
    shutdown_deadline_ms: std.atomic.Value(i64) = .init(0),
    /// The batch the inference thread took out of `pending` and is prefilling (`queue_mu`): in
    /// neither queue, so `cancelAllInFlight` reads it here or SIGTERM waits out the whole prefill.
    /// Live entries are `[prefilling_from, n_prefilling)`; each holds `in_pass` while listed.
    prefilling: [MAX_BATCH_GROUP]*Slot = undefined,
    prefilling_from: usize = 0,
    n_prefilling: usize = 0,
    started: std.atomic.Value(bool),
    started_mu: std.Io.Mutex,
    started_cond: std.Io.Condition,

    /// Set true by the inference thread if model load fails. Read by `init`
    /// after `started` is signaled to decide whether to surface a load error.
    load_failed: std.atomic.Value(bool),
    /// Owned, dupe'd error name (e.g. "MissingVisionWeights"). null on
    /// success. Freed in `deinit`.
    load_error_name: ?[]const u8,

    // ── calls into the engine (`host/engines/mlx.zig`)

    /// Stops the GPU thread and frees every request and model it holds.
    pub fn deinit(self: *Scheduler) void {
        mlx_engine.api().stop(self);
    }

    pub fn cancelAllInFlight(self: *Scheduler) void {
        mlx_engine.api().cancel_all(self);
    }

    /// Another request is queued, prefilling or decoding right now.
    pub fn hasCompany(self: *Scheduler) bool {
        return mlx_engine.api().has_company(self);
    }

    /// The model `id` (empty: the default), loaded and held for the caller until `release`.
    pub fn ensureLoaded(self: *Scheduler, id: []const u8) !*LoadedModel {
        return self.ensureLoadedWithPolicy(id, false);
    }

    pub fn ensureLoadedWithPolicy(self: *Scheduler, id: []const u8, no_eviction: bool) !*LoadedModel {
        return mlx_engine.ensureLoaded(self, id, no_eviction);
    }

    pub fn release(self: *Scheduler, lm: *LoadedModel) void {
        mlx_engine.api().release(self, lm);
    }

    /// Releases a hold taken only to read the model's status.
    pub fn releaseStatus(self: *Scheduler, lm: *LoadedModel) void {
        mlx_engine.api().release_status(self, lm);
    }

    pub fn loadErrorName(self: *Scheduler, alloc: std.mem.Allocator, id: []const u8) ?[]u8 {
        return mlx_engine.api().load_error_name(self, alloc, id);
    }

    pub fn unloadModel(self: *Scheduler, id: []const u8) !void {
        return mlx_engine.unloadModel(self, id);
    }

    pub fn unloadModelIfIdle(self: *Scheduler, id: []const u8, window_ms: ?i64) !void {
        return mlx_engine.unloadModelIfIdle(self, id, window_ms);
    }

    pub fn unloadModelOnlyIfIdle(self: *Scheduler, id: []const u8) !void {
        return mlx_engine.unloadModelOnlyIfIdle(self, id);
    }

    /// Runs a media job on the GPU thread; returns when it is done.
    pub fn runGeneration(self: *Scheduler, req: *GenRequest) !void {
        return mlx_engine.runGeneration(self, req);
    }

    pub fn computeEmbeddings(self: *Scheduler, req: *EmbedRequest) ![][]f32 {
        return mlx_engine.computeEmbeddings(self, req);
    }

    pub fn encodeVision(self: *Scheduler, req: *VisionEncodeRequest) !mlx.mlx_array {
        return mlx_engine.encodeVision(self, req);
    }

    pub fn exportCache(self: *Scheduler, req: *CacheExportRequest) !CacheExportOutcome {
        return mlx_engine.exportCache(self, req);
    }

    pub fn importCache(self: *Scheduler, req: *CacheImportRequest) !CacheImportOutcome {
        return mlx_engine.importCache(self, req);
    }
};

test "memory pressure gauge: critical applies on its second reading, warning and a better level once held, and a flap restarts the wait" {
    const expectEqual = std.testing.expectEqual;
    const Move = PressureGauge.Move;
    var g: PressureGauge = .{};
    try expectEqual(@as(?Move, null), g.observe(1, 0));
    // Warning has to hold.
    try expectEqual(@as(?Move, null), g.observe(2, 1_000));
    try expectEqual(@as(?Move, null), g.observe(2, 5_000));
    try expectEqual(@as(?Move, .worse), g.observe(2, 6_000));
    try expectEqual(@as(u2, 1), g.level);
    // Critical: the second reading.
    try expectEqual(@as(?Move, null), g.observe(4, 7_000));
    try expectEqual(@as(?Move, .worse), g.observe(4, 8_000));
    try expectEqual(@as(u2, 2), g.level);
    // A better level has to hold too, and one worse reading restarts its wait.
    try expectEqual(@as(?Move, null), g.observe(1, 9_000));
    try expectEqual(@as(?Move, null), g.observe(1, 30_000));
    try expectEqual(@as(?Move, null), g.observe(4, 31_000));
    try expectEqual(@as(?Move, null), g.observe(1, 32_000));
    try expectEqual(@as(?Move, null), g.observe(1, 61_000));
    try std.testing.expect(g.settling());
    try expectEqual(@as(?Move, .eased), g.observe(1, 62_000));
    try expectEqual(@as(u2, 0), g.level);
    try std.testing.expect(!g.settling());
}

test "unloading the last model that transcribes frees the idle aligner and diarizer it loaded" {
    const cpu_state = @import("../registry/cpu_state.zig");
    const t = std.testing;
    const io = t.io;
    var reg = try ModelRegistry.init(t.allocator, io, null, 4, 0, null);
    defer reg.deinit();
    var asr_cfg = ModelConfig{};
    asr_cfg.qwen_audio = .{};
    var chat_cfg = ModelConfig{};
    const ids = [_][]const u8{ "asr", "asr2", "chat", "aligner", "diarizer" };
    const archs = [_][]const u8{ "qwen3_asr", "qwen3_asr", "qwen3", "qwen3_forced_aligner", "nemotron_diarization" };
    var e: [ids.len]*LoadedModel = undefined;
    for (ids, archs, &e) |id, arch, *slot| {
        slot.* = try reg.registerStubWithArch(id, id, 10, arch);
        if (std.mem.eql(u8, arch, "qwen3_asr")) slot.*.config = &asr_cfg;
        if (std.mem.eql(u8, id, "chat")) slot.*.config = &chat_cfg;
        reg.mutex.lockUncancelable(io);
        reg.markReadyLocked(slot.*, 10);
        reg.mutex.unlock(io);
    }
    // Stack configs: detach before the registry frees what it owns.
    defer for (e) |m| {
        m.config = null;
    };
    const asr, const asr2, const chat, const aligner, const diarizer = e;

    var stub = try cpu_state.buildGgufStubCpuState(t.allocator, .llama, 0);
    defer cpu_state.freeCpuState(t.allocator, &stub);
    const sch = try mlx_engine.start(t.allocator, io, .{
        .registry = reg,
        .entry = chat,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .warmup_eager = false,
    }, 1);
    defer sch.deinit();

    // Another ASR model still resident keeps them.
    try sch.unloadModel(asr.id);
    try t.expectEqual(model_registry_mod.LoadState.ready, aligner.state);
    try t.expectEqual(model_registry_mod.LoadState.ready, diarizer.state);
    // The last one frees them, except one a request still holds; a chat model never keeps them.
    _ = diarizer.refcount.fetchAdd(1, .acq_rel);
    try sch.unloadModel(asr2.id);
    _ = diarizer.refcount.fetchSub(1, .acq_rel);
    try t.expectEqual(model_registry_mod.LoadState.unloaded, aligner.state);
    try t.expectEqual(model_registry_mod.LoadState.ready, diarizer.state);
    try t.expectEqual(model_registry_mod.LoadState.ready, chat.state);
}
