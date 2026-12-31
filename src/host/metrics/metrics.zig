//! Lock-free, zero-when-off instrumentation core for mlx-serve.
//!
//! Design contract (the whole point — mlx-serve's pitch is best-in-class
//! serving performance, so observability must never touch that):
//!
//!   * OFF  — metrics checks per request, never per token.
//!            No allocation, no atomics, no work. Unmeasurable.
//!   * ON   — relaxed atomic adds at request end and once per accepted token
//!            event at the stream sink. The inference thread never blocks on the
//!            metrics subsystem. Gauges are sampled on a separate thread;
//!            `/metrics` renders on the scrape connection thread.
//!
//! Thread-safety: every write is `std.atomic.Value(u64)` with `.monotonic`
//! (relaxed) ordering. Writers are N connection threads + the inference
//! thread; readers (render) tolerate a slightly inconsistent cross-counter
//! snapshot — fine for metrics. No mutex on the write path: the one lock is the
//! per-model table's CLAIM of a row, taken the first time a model id is seen.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");

// ---------------------------------------------------------------------------
// Histogram bounds (comptime constants shared by Metrics.init)
// ---------------------------------------------------------------------------

/// 15 latency buckets spanning 10 ms → 10 min, stored in nanoseconds: a long-context prefill runs for minutes, and
/// past the last finite bound a quantile is only "more than that".
/// The Prometheus renderer divides by 1e9 before emitting `le="X.XXX"`.
const LATENCY_BUCKETS = 15;
const LATENCY_BOUNDS_NS: [LATENCY_BUCKETS]u64 = .{
    10_000_000, // 10 ms
    25_000_000, // 25 ms
    50_000_000, // 50 ms
    100_000_000, // 100 ms
    250_000_000, // 250 ms
    500_000_000, // 500 ms
    1_000_000_000, // 1 s
    2_500_000_000, // 2.5 s
    5_000_000_000, // 5 s
    10_000_000_000, // 10 s
    30_000_000_000, // 30 s
    60_000_000_000, // 1 min
    120_000_000_000, // 2 min
    300_000_000_000, // 5 min
    600_000_000_000, // 10 min
};

/// 8 token-count buckets: 32 → 8 192 (raw integers, no scaling).
const TOKEN_BOUNDS: [8]u64 = .{ 32, 128, 256, 512, 1024, 2048, 4096, 8192 };

/// How a request that owned a slot ended.
pub const Outcome = enum { success, cancelled, failed };

/// Rows of the per-model table, the last one the shared `other` row.
pub const MAX_USAGE_MODELS: usize = 64;
const USAGE_NAME_MAX: usize = 160;

/// One model id's share of the success counters since the process started: what a usage dashboard sums per day.
pub const ModelUsage = struct {
    /// Written once, under `Metrics.usage_lock`, before `usage_count` publishes the row.
    name_len: u8,
    name: [USAGE_NAME_MAX]u8,
    requests: Counter,
    prompt_tokens: Counter,
    /// Prompt tokens restored from the hot prefix cache (`prompt_tokens` includes them).
    cached_tokens: Counter,
    generation_tokens: Counter,
    prefill_ns: Counter,
    decode_ns: Counter,
    /// Embedding requests, their input tokens and forward time: apart from the generation counters, whose prefill
    /// speed an encoder would skew.
    embedding_requests: Counter,
    embedding_tokens: Counter,
    embedding_ns: Counter,
    /// Media jobs (image, video, audio, 3D, decision) and their wall time.
    media_requests: Counter,
    media_ns: Counter,

    fn init(name: []const u8) ModelUsage {
        var u: ModelUsage = .{
            .name_len = @intCast(name.len),
            .name = @splat(0),
            .requests = Counter.init(),
            .prompt_tokens = Counter.init(),
            .cached_tokens = Counter.init(),
            .generation_tokens = Counter.init(),
            .prefill_ns = Counter.init(),
            .decode_ns = Counter.init(),
            .embedding_requests = Counter.init(),
            .embedding_tokens = Counter.init(),
            .embedding_ns = Counter.init(),
            .media_requests = Counter.init(),
            .media_ns = Counter.init(),
        };
        @memcpy(u.name[0..name.len], name);
        return u;
    }
};

// ---------------------------------------------------------------------------
// Metrics — the single global struct allocated when --metrics is on
// ---------------------------------------------------------------------------

/// All instrumented metrics for one mlx-serve instance.
/// Zero-allocation after init; every field is a lock-free primitive.
pub const Metrics = struct {
    // Latency histograms (observe in nanoseconds; rendered as seconds)
    ttft_ns: Histogram(LATENCY_BUCKETS), // time to first token
    e2e_latency_ns: Histogram(LATENCY_BUCKETS), // end-to-end request latency
    prefill_time_ns: Histogram(LATENCY_BUCKETS), // prefill phase
    decode_time_ns: Histogram(LATENCY_BUCKETS), // decode phase
    embedding_ns: Histogram(LATENCY_BUCKETS), // an embedding request's forward
    media_job_ns: Histogram(LATENCY_BUCKETS), // a media job, from its start to its response

    // Per-request token histograms (raw counts)
    prompt_tokens_hist: Histogram(8),
    output_tokens_hist: Histogram(8),

    // Counters
    prompt_tokens_total: Counter,
    /// Prompt tokens actually FORWARDED through the model during prefill, i.e.
    /// `prompt_tokens - cached_tokens`. Divide the prefill-time histogram by
    /// THIS, never by `prompt_tokens_total`: with the hot prefix cache warm, most
    /// billed prompt tokens are restored, not computed, and the ratio inflates
    /// prefill tok/s by `prompt/(prompt-cached)` (measured 10.6x on a warm
    /// multi-turn 35B MoE session). `vllm:prompt_tokens_total` keeps the vLLM
    /// meaning (all billed prompt tokens) for dashboard compatibility.
    prefill_tokens_total: Counter,
    /// Prompt tokens served straight from the hot prefix cache. Token-level
    /// companion to `prefix_cache_hits_total`, which counts REQUESTS that hit.
    /// Invariant: prefill_tokens_total + prefix_cache_tokens_total == prompt_tokens_total.
    prefix_cache_tokens_total: Counter,
    generation_tokens_total: Counter,
    generation_tokens_decoded_total: Counter,
    requests_success_total: Counter,
    requests_cancelled_total: Counter,
    requests_failed_total: Counter,
    requests_rejected_total: Counter,
    model_fallback_total: Counter,
    prefix_cache_queries_total: Counter,
    prefix_cache_hits_total: Counter,
    valkey_cache_hits_total: Counter,
    valkey_cache_misses_total: Counter,
    valkey_cache_stores_total: Counter,
    valkey_cache_tokens_restored_total: Counter,
    valkey_cache_bytes_restored_total: Counter,
    valkey_cache_bytes_stored_total: Counter,
    valkey_cache_errors_total: Counter,
    embedding_tokens_total: Counter,

    // Gauges (sampled by the background sampler thread; single writer)
    requests_running: Gauge,
    requests_waiting: Gauge,
    gpu_utilization_pct: Gauge, // 0–100
    memory_mb: Gauge, // megabytes (phys_footprint)
    process_start_time_seconds: Gauge, // unix seconds, set once at startup
    // Real-time throughput source: completed generation tokens PLUS tokens
    // generated so far by in-flight slots. The sampler thread sets this from
    // `generation_tokens_total` plus the scheduler's `inflight_generated_tokens`
    // aggregate (published race-free once per decode tick — no per-token write
    // on the inference path), so the dashboard can derive a live tok/s without
    // waiting for requests to complete. See server.zig sampleGauges +
    // liveGenerationTokens below.
    generation_tokens_live: Gauge,
    // Tokens forwarded so far by the prefill currently running, 0 when none is.
    // The OTHER half of the live picture: `generation_tokens_live` only moves
    // during decode, and the prompt-token counter / prefill-time histogram only
    // move when a request completes — so a long prefill was invisible. Set by
    // the sampler from `Scheduler.inflight_prefill_tokens` (published once per
    // prefill CHUNK, never per token).
    prefill_tokens_live: Gauge,
    /// Post-cache tail the in-flight prefill will forward, same scale as
    /// `prefill_tokens_live`; 0 when idle.
    prefill_tokens_expected: Gauge,
    /// Server monotonic ms when the sampler last set the live token gauges: a client divides their change by this
    /// clock's, not its own poll times, which alias against the 2 s sampler.
    live_sampled_ms: Gauge,
    // Slots currently in prefill. Flips as soon as prefill starts, so the panel
    // can name the phase without waiting for the first chunk's token count.
    requests_prefilling: Gauge,
    // MLX allocator split. `memory_mb` above is the whole process footprint;
    // these two say where it went. `mlx_active_bytes` is memory in USE,
    // `mlx_cache_bytes` is MLX's reclaimable buffer pool — memory the process
    // HOLDS but is not using, which MLX only returns to the OS on a
    // `mlx_clear_cache()` or when its own (enormous) GC limit trips.
    // `memory_mb - active` staying flat while `cache` climbs is the #110
    // signature; without these two the gap has no name on any surface.
    mlx_active_bytes: Gauge,
    mlx_cache_bytes: Gauge,
    // ANE prefill offload (`--ane-prefill`, A8): what the Neural Engine is
    // holding right now — int8 weight-copy bytes and covered layer count
    // (mlp + gdn) summed across resident engines. Zero whenever the offload
    // is off or no covered model is resident (zero-when-off invariant).
    ane_int8_bytes: Gauge,
    ane_layers: Gauge,
    // qwen4 background page-cache warm of `ngram_table.bin`: bytes read so far; zero when nothing is warming.
    ngram_warm_bytes: Gauge,
    // Who holds `mlx_active_bytes`: every billed owner, and the remainder none of them accounts for. A remainder
    // that climbs at idle is retained memory without an owner; the evicted pair says whether evictions return
    // what they were billed.
    weights_live_bytes: Gauge,
    hot_cache_bytes: Gauge,
    live_kv_bytes: Gauge,
    hot_cache_parked_bytes: Gauge,
    hot_cache_checked_out_bytes: Gauge,
    hot_cache_evicted_billed_bytes: Gauge,
    hot_cache_evicted_live_bytes: Gauge,
    mlx_unattributed_bytes: Gauge,
    mlx_overbilled_bytes: Gauge,
    // Slots in the last batched decode group (0 = the last tick batched nothing).
    batched_group_size: Gauge,
    valkey_cache_enabled: Gauge,
    valkey_cache_healthy: Gauge,
    valkey_cache_staged_bytes: Gauge,
    // Slot-ticks that decoded serial beside live company, per `BatchVerdict` reason.
    decode_serial_total: [SERIAL_REASONS.len]Counter,
    /// The success counters split by model id (`usageFor`): a row is claimed on a model's FIRST request and never moves,
    /// so every write after that is an atomic add. A model past the table folds into `usage_other`.
    usage: [MAX_USAGE_MODELS - 1]ModelUsage,
    usage_other: ModelUsage,
    usage_count: std.atomic.Value(u32),
    usage_lock: std.atomic.Mutex,
    /// Brackets of `finish.moveSlotTokens`; `liveGenerationTokens` retakes a sample that overlaps one.
    token_moves_begun: std.atomic.Value(u64) = .init(0),
    token_moves_done: std.atomic.Value(u64) = .init(0),

    pub fn init() Metrics {
        return .{
            .ttft_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .e2e_latency_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .prefill_time_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .decode_time_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .embedding_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .media_job_ns = Histogram(LATENCY_BUCKETS).init(LATENCY_BOUNDS_NS),
            .prompt_tokens_hist = Histogram(8).init(TOKEN_BOUNDS),
            .output_tokens_hist = Histogram(8).init(TOKEN_BOUNDS),
            .prompt_tokens_total = Counter.init(),
            .prefill_tokens_total = Counter.init(),
            .prefix_cache_tokens_total = Counter.init(),
            .generation_tokens_total = Counter.init(),
            .generation_tokens_decoded_total = Counter.init(),
            .requests_success_total = Counter.init(),
            .requests_cancelled_total = Counter.init(),
            .requests_failed_total = Counter.init(),
            .requests_rejected_total = Counter.init(),
            .model_fallback_total = Counter.init(),
            .prefix_cache_queries_total = Counter.init(),
            .prefix_cache_hits_total = Counter.init(),
            .valkey_cache_hits_total = Counter.init(),
            .valkey_cache_misses_total = Counter.init(),
            .valkey_cache_stores_total = Counter.init(),
            .valkey_cache_tokens_restored_total = Counter.init(),
            .valkey_cache_bytes_restored_total = Counter.init(),
            .valkey_cache_bytes_stored_total = Counter.init(),
            .valkey_cache_errors_total = Counter.init(),
            .embedding_tokens_total = Counter.init(),
            .requests_running = Gauge.init(),
            .requests_waiting = Gauge.init(),
            .gpu_utilization_pct = Gauge.init(),
            .memory_mb = Gauge.init(),
            .process_start_time_seconds = Gauge.init(),
            .generation_tokens_live = Gauge.init(),
            .prefill_tokens_live = Gauge.init(),
            .prefill_tokens_expected = Gauge.init(),
            .live_sampled_ms = Gauge.init(),
            .requests_prefilling = Gauge.init(),
            .mlx_active_bytes = Gauge.init(),
            .mlx_cache_bytes = Gauge.init(),
            .ane_int8_bytes = Gauge.init(),
            .ane_layers = Gauge.init(),
            .ngram_warm_bytes = Gauge.init(),
            .weights_live_bytes = Gauge.init(),
            .hot_cache_bytes = Gauge.init(),
            .live_kv_bytes = Gauge.init(),
            .hot_cache_parked_bytes = Gauge.init(),
            .hot_cache_checked_out_bytes = Gauge.init(),
            .hot_cache_evicted_billed_bytes = Gauge.init(),
            .hot_cache_evicted_live_bytes = Gauge.init(),
            .mlx_unattributed_bytes = Gauge.init(),
            .mlx_overbilled_bytes = Gauge.init(),
            .batched_group_size = Gauge.init(),
            .valkey_cache_enabled = Gauge.init(),
            .valkey_cache_healthy = Gauge.init(),
            .valkey_cache_staged_bytes = Gauge.init(),
            .decode_serial_total = @splat(Counter.init()),
            .usage = @splat(ModelUsage.init("")),
            .usage_other = ModelUsage.init("other"),
            .usage_count = std.atomic.Value(u32).init(0),
            .usage_lock = .unlocked,
        };
    }

    /// The row `model` accounts to. Found without a lock once it exists; claimed under `usage_lock` the first time only.
    fn usageFor(self: *Metrics, model: []const u8) *ModelUsage {
        const name = model[0..@min(model.len, USAGE_NAME_MAX)];
        if (self.findUsage(name)) |u| return u;
        while (!self.usage_lock.tryLock()) std.atomic.spinLoopHint();
        defer self.usage_lock.unlock();
        if (self.findUsage(name)) |u| return u; // another thread claimed it while this one waited
        const n = self.usage_count.load(.monotonic);
        if (n == self.usage.len) return &self.usage_other;
        const u = &self.usage[n];
        u.* = ModelUsage.init(name);
        self.usage_count.store(n + 1, .release);
        return u;
    }

    fn findUsage(self: *Metrics, name: []const u8) ?*ModelUsage {
        const n = self.usage_count.load(.acquire);
        for (self.usage[0..n]) |*u| if (std.mem.eql(u8, u.name[0..u.name_len], name)) return u;
        return null;
    }

    /// A request refused before it owned a slot (context overflow, memory preflight).
    pub const MemoryAttribution = struct { active: u64, weights_live: u64, hot_cache: u64, live_kv: u64, parked: u64, checked_out: u64, evicted_billed: u64, evicted_live: u64 };

    /// The owners of `active` and what none of them accounts for. A checked-out entry is billed by the cache AND
    /// as its slot's live KV, so it counts once.
    pub fn setMemoryAttribution(self: *Metrics, a: MemoryAttribution) void {
        self.weights_live_bytes.set(a.weights_live);
        self.hot_cache_bytes.set(a.hot_cache);
        self.live_kv_bytes.set(a.live_kv);
        self.hot_cache_parked_bytes.set(a.parked);
        self.hot_cache_checked_out_bytes.set(a.checked_out);
        self.hot_cache_evicted_billed_bytes.set(a.evicted_billed);
        self.hot_cache_evicted_live_bytes.set(a.evicted_live);
        const owned = a.weights_live +| (a.hot_cache -| a.checked_out) +| a.live_kv +| a.parked;
        self.mlx_unattributed_bytes.set(a.active -| owned);
        // The other side: entries that share buffers each bill them, so the owners can sum past what is in use,
        // and that excess hides the same amount of unattributed memory.
        self.mlx_overbilled_bytes.set(owned -| a.active);
    }

    pub fn recordRejected(self: *Metrics) void {
        self.requests_rejected_total.inc();
    }

    /// Record per-request metrics once per request that owned a slot.
    ///
    /// `.success`: updates all latency histograms, token histograms, and counters but `generation_tokens_total`,
    /// which the caller adds; returns true.
    ///
    /// `.cancelled`: only increments `requests_cancelled_total`. Latency
    /// histograms are NOT touched: a cancelled slot's decode_ns is zero or
    /// garbage and would poison the distribution.
    ///
    /// `.failed`: only increments `requests_failed_total`, histograms untouched.
    ///
    /// Parameters:
    ///   - `real_ttft_ns`: time from request arrival (Slot.init, pre-queue-wait)
    ///     to first token = queue_wait + prefill. Captured directly at prefill
    ///     completion (`Slot.first_token_ns`) — exact, never derived by
    ///     subtraction. For single-user servers queue wait ≈ 0, so this equals
    ///     `prefill_ns`; for concurrent servers it correctly includes queuing.
    ///   - `prefill_ns`: model prefill phase only (no queue wait).
    ///   - `decode_ns`: decode phase duration.
    ///   - e2e latency = real_ttft_ns + decode_ns (= queue_wait + prefill + decode).
    ///   - `model`: the id whose row of the per-model split a success adds to.
    pub fn recordRequest(
        self: *Metrics,
        outcome: Outcome,
        real_ttft_ns: u64,
        prefill_ns: u64,
        decode_ns: u64,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        model: []const u8,
    ) bool {
        // Wire prefix-cache stats unconditionally: every request queries the cache.
        self.prefix_cache_queries_total.inc();
        if (cached_tokens > 0) self.prefix_cache_hits_total.inc();

        switch (outcome) {
            .success => {},
            .cancelled => {
                self.requests_cancelled_total.inc();
                return false;
            },
            .failed => {
                self.requests_failed_total.inc();
                return false;
            },
        }

        // Success path — record all instrumented metrics.
        self.requests_success_total.inc();
        self.prompt_tokens_total.add(prompt_tokens);
        // Saturating: a restored prefix can never exceed the prompt, but never
        // let a bad accounting wrap the counter.
        const restored = @min(cached_tokens, prompt_tokens);
        self.prefill_tokens_total.add(prompt_tokens - restored);
        self.prefix_cache_tokens_total.add(restored);

        const u = self.usageFor(model);
        u.requests.inc();
        u.prompt_tokens.add(prompt_tokens);
        u.cached_tokens.add(restored);
        u.generation_tokens.add(completion_tokens);
        u.prefill_ns.add(prefill_ns);
        u.decode_ns.add(decode_ns);

        self.ttft_ns.observe(real_ttft_ns);
        self.prefill_time_ns.observe(prefill_ns);
        self.decode_time_ns.observe(decode_ns);
        // e2e = queue_wait + prefill + decode  (real_ttft_ns already includes queue)
        self.e2e_latency_ns.observe(real_ttft_ns + decode_ns);

        self.prompt_tokens_hist.observe(@as(u64, prompt_tokens));
        self.output_tokens_hist.observe(@as(u64, completion_tokens));
        return true;
    }

    /// An embedding request that answered: its tokens and forward time in the embedding counters and its model's row,
    /// never in the generation counters.
    pub fn recordEmbedding(self: *Metrics, model: []const u8, tokens: u64, forward_ns: u64) void {
        self.embedding_ns.observe(forward_ns);
        self.embedding_tokens_total.add(tokens);
        const u = self.usageFor(model);
        u.embedding_requests.inc();
        u.embedding_tokens.add(tokens);
        u.embedding_ns.add(forward_ns);
    }

    /// A media job that answered: its wall time in the media histogram and its model's row.
    pub fn recordMediaJob(self: *Metrics, model: []const u8, ns: u64) void {
        self.media_job_ns.observe(ns);
        const u = self.usageFor(model);
        u.media_requests.inc();
        u.media_ns.add(ns);
    }

    pub fn beginTokenMove(self: *Metrics) void {
        _ = self.token_moves_begun.fetchAdd(1, .seq_cst);
    }

    pub fn endTokenMove(self: *Metrics) void {
        _ = self.token_moves_done.fetchAdd(1, .seq_cst);
    }
};

/// The live-tokens gauge value = completed generation tokens PLUS the
/// tokens generated so far by still-decoding slots. The scheduler publishes the
/// in-flight aggregate (`inflight_generated_tokens`) once per decode tick; the
/// sampler thread calls this each tick to set `generation_tokens_live`. Kept
/// here (not inline in the sampler) so the arithmetic is unit-testable and the
/// "at rest ⇒ live == total" invariant is pinned without a running server.
/// A sample that overlaps a token move would count the moving request twice or not at all, so it is
/// retaken.
pub fn liveGenerationTokens(m: *const Metrics, inflight: []const *const std.atomic.Value(u64)) u64 {
    while (true) {
        const done = m.token_moves_done.load(.seq_cst);
        var sum = m.generation_tokens_total.value.load(.seq_cst);
        for (inflight) |src| sum += src.load(.seq_cst);
        if (m.token_moves_begun.load(.seq_cst) == done) return sum;
        std.Thread.yield() catch std.atomic.spinLoopHint();
    }
}

// ---------------------------------------------------------------------------
// renderPrometheus — Prometheus text exposition format (OpenMetrics-compat)
// ---------------------------------------------------------------------------

/// Write all metrics in Prometheus text format to `w`.
/// Called only on the scrape connection thread — never on the inference path.
pub fn renderPrometheus(m: *const Metrics, w: *std.Io.Writer) !void {
    const ns_to_s = 1.0 / 1_000_000_000.0;

    // --- Counters ---
    try writeCounter(w, "vllm:prompt_tokens_total", "Total prompt tokens processed", m.prompt_tokens_total.load());
    try writeCounter(w, "mlx_serve:prefill_tokens_total", "Prompt tokens actually forwarded through prefill (excludes prefix-cache restores) — the correct numerator for prefill tok/s", m.prefill_tokens_total.load());
    try writeCounter(w, "mlx_serve:prefix_cache_tokens_total", "Prompt tokens restored from the hot prefix cache instead of being computed", m.prefix_cache_tokens_total.load());
    try writeCounter(w, "mlx_serve:generation_tokens_decoded_total", "Accepted generation tokens, including in-flight, cancelled and failed requests", m.generation_tokens_decoded_total.load());
    try writeCounter(w, "vllm:generation_tokens_total", "Total generated tokens", m.generation_tokens_total.load());
    try writeCounter(w, "vllm:request_success_total", "Completed requests", m.requests_success_total.load());
    try writeCounter(w, "vllm:request_cancelled_total", "Requests cancelled by client disconnect", m.requests_cancelled_total.load());
    try writeCounter(w, "mlx_serve:request_failed_total", "Requests that ended in a generation error", m.requests_failed_total.load());
    try writeCounter(w, "mlx_serve:request_rejected_total", "Requests refused before a slot existed (context overflow, memory preflight)", m.requests_rejected_total.load());
    try writeCounter(w, "mlx_serve:model_fallback_total", "Requests naming an unknown model id, routed to the default model", m.model_fallback_total.load());
    try writeCounter(w, "vllm:prefix_cache_queries_total", "Prefix cache lookup count", m.prefix_cache_queries_total.load());
    try writeCounter(w, "vllm:prefix_cache_hits_total", "Prefix cache hit count", m.prefix_cache_hits_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_hits_total", "Remote Valkey prefix cache restores", m.valkey_cache_hits_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_misses_total", "Remote Valkey prefix cache lookups without a match", m.valkey_cache_misses_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_stores_total", "Prefix snapshots written to remote Valkey cache", m.valkey_cache_stores_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_tokens_restored_total", "Prompt tokens restored from remote Valkey cache", m.valkey_cache_tokens_restored_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_bytes_restored_total", "Snapshot bytes fetched from remote Valkey cache", m.valkey_cache_bytes_restored_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_bytes_stored_total", "Snapshot bytes written to remote Valkey cache", m.valkey_cache_bytes_stored_total.load());
    try writeCounter(w, "mlx_serve:valkey_cache_errors_total", "Remote Valkey prefix cache connection or protocol errors", m.valkey_cache_errors_total.load());
    try writeCounter(w, "mlx_serve:embedding_tokens_total", "Input tokens of the embedding requests answered", m.embedding_tokens_total.load());

    // --- Gauges ---
    try writeGauge(w, "vllm:num_requests_running", "Number of requests currently being processed", m.requests_running.load());
    try writeGauge(w, "vllm:num_requests_waiting", "Number of requests waiting in the queue", m.requests_waiting.load());
    try writeGauge(w, "mlx_serve:gpu_utilization_pct", "GPU utilization percentage (IOKit AGXAccelerator)", m.gpu_utilization_pct.load());
    try writeGauge(w, "mlx_serve:memory_mb", "Server physical memory footprint in megabytes (phys_footprint)", m.memory_mb.load());
    try writeGauge(w, "mlx_serve:process_start_time_seconds", "Unix time the server process started; a change means a restart", m.process_start_time_seconds.load());
    try writeGauge(w, "mlx_serve:generation_tokens_live", "Generation tokens completed plus generated-so-far by in-flight slots (real-time tok/s source)", m.generation_tokens_live.load());
    try writeGauge(w, "mlx_serve:prefill_tokens_live", "Prompt tokens forwarded so far by the in-flight prefill (0 when idle; real-time prefill tok/s source)", m.prefill_tokens_live.load());
    try writeGauge(w, "mlx_serve:prefill_tokens_expected", "Total tokens the in-flight prefill will forward, post-cache tail on the same scale as prefill_tokens_live (0 when idle; the bar's real target)", m.prefill_tokens_expected.load());
    try writeGauge(w, "mlx_serve:requests_prefilling", "Requests currently in the prefill phase", m.requests_prefilling.load());
    try writeGauge(w, "mlx_serve:mlx_active_bytes", "Bytes MLX's allocator currently has in use", m.mlx_active_bytes.load());
    try writeGauge(w, "mlx_serve:mlx_cache_bytes", "Bytes parked in MLX's reclaimable buffer pool (held by the process, not in use)", m.mlx_cache_bytes.load());
    try writeGauge(w, "mlx_serve:ane_int8_bytes", "Bytes of int8 weight copies held by the ANE prefill offload (0 when off)", m.ane_int8_bytes.load());
    try writeGauge(w, "mlx_serve:ane_layers", "Layers covered by compiled ANE prefill programs, mlp + gdn (0 when off)", m.ane_layers.load());
    try writeGauge(w, "mlx_serve:ngram_warm_bytes", "Bytes of the qwen4 n-gram table read so far by the background page-cache warm (0 when off or done with no table resident)", m.ngram_warm_bytes.load());
    try writeGauge(w, "mlx_serve:weights_live_bytes", "MLX bytes the ready models hold as loaded (each load's own measure)", m.weights_live_bytes.load());
    try writeGauge(w, "mlx_serve:hot_cache_bytes", "Bytes the prefix cache bills as resident", m.hot_cache_bytes.load());
    try writeGauge(w, "mlx_serve:live_kv_bytes", "KV and recurrent state the live requests own", m.live_kv_bytes.load());
    try writeGauge(w, "mlx_serve:hot_cache_parked_bytes", "KV bytes the prefix cache's SSD holders keep until their flush lands (in no other figure)", m.hot_cache_parked_bytes.load());
    try writeGauge(w, "mlx_serve:hot_cache_checked_out_bytes", "Prefix-cache bytes a live request took by move (billed as cache and as live KV)", m.hot_cache_checked_out_bytes.load());
    try writeGauge(w, "mlx_serve:hot_cache_evicted_billed_bytes", "Bytes every prefix-cache eviction since load was billed", m.hot_cache_evicted_billed_bytes.load());
    try writeGauge(w, "mlx_serve:hot_cache_evicted_live_bytes", "Bytes MLX's allocator returned for those evictions", m.hot_cache_evicted_live_bytes.load());
    try writeGauge(w, "mlx_serve:mlx_unattributed_bytes", "mlx_active_bytes less the loaded weights, the prefix cache, its SSD holders and the live requests' state: memory no figure owns", m.mlx_unattributed_bytes.load());
    try writeGauge(w, "mlx_serve:mlx_overbilled_bytes", "The owners' bills past mlx_active_bytes (buffers shared between cache entries are billed by each); hides as much unattributed memory", m.mlx_overbilled_bytes.load());
    try writeGauge(w, "mlx_serve:batched_group_size", "Slots in the last batched decode group (0 when the last tick batched nothing)", m.batched_group_size.load());
    try writeGauge(w, "mlx_serve:valkey_cache_enabled", "1 when the remote Valkey prefix-cache tier is armed, 0 otherwise", m.valkey_cache_enabled.load());
    try writeGauge(w, "mlx_serve:valkey_cache_healthy", "1 when the remote Valkey prefix-cache tier is armed and not in backoff cooldown, 0 otherwise", m.valkey_cache_healthy.load());
    try writeGauge(w, "mlx_serve:valkey_cache_staged_bytes", "Host bytes currently queued or in-flight for remote Valkey prefix transfers", m.valkey_cache_staged_bytes.load());
    try w.print("# HELP mlx_serve:decode_serial_total Slot-ticks that decoded serial beside other live slots, by reason\n# TYPE mlx_serve:decode_serial_total counter\n", .{});
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("mlx_serve:decode_serial_total{{reason=\"{s}\"}} {d}\n", .{ name, m.decode_serial_total[i].load() });
    }

    // --- Latency histograms (nanoseconds → seconds) ---
    try writeHistogram(w, "vllm:time_to_first_token_seconds", "Time to first token in seconds", &m.ttft_ns, ns_to_s);
    try writeHistogram(w, "vllm:e2e_request_latency_seconds", "End-to-end request latency in seconds", &m.e2e_latency_ns, ns_to_s);
    try writeHistogram(w, "vllm:request_prefill_time_seconds", "Prefill phase latency in seconds", &m.prefill_time_ns, ns_to_s);
    try writeHistogram(w, "vllm:request_decode_time_seconds", "Decode phase latency in seconds", &m.decode_time_ns, ns_to_s);
    try writeHistogram(w, "mlx_serve:embedding_seconds", "Embedding request forward latency in seconds", &m.embedding_ns, ns_to_s);
    try writeHistogram(w, "mlx_serve:media_job_seconds", "Media job (image, video, audio, 3D, decision) latency in seconds", &m.media_job_ns, ns_to_s);

    // --- Token-count histograms (raw counts, scale = 1.0) ---
    try writeHistogram(w, "vllm:request_prompt_tokens", "Per-request prompt token count distribution", &m.prompt_tokens_hist, 1.0);
    try writeHistogram(w, "vllm:request_generation_tokens", "Per-request output token count distribution", &m.output_tokens_hist, 1.0);
}

// ---------------------------------------------------------------------------
// renderJson — open JSON feed (drives the index-page live metrics panel)
// ---------------------------------------------------------------------------

pub const MAX_SESSIONS = 32;

/// Which agent sent a request; the only trace of the User-Agent that leaves the connection.
/// Each token is the product a real client sends (claude-cli, opencode, codex_exec, omp); a client
/// that sends a generic SDK header, such as pi's, is `other`.
pub const Client = enum {
    claude_code,
    opencode,
    codex,
    omp,
    other,

    const max_user_agent = 256;
    const products = [_]struct { []const u8, Client }{
        .{ "claude-cli", .claude_code },
        .{ "opencode", .opencode },
        .{ "codex_exec", .codex },
        .{ "omp", .omp },
    };

    /// Matches the product token before the first `/`, ignoring case.
    pub fn fromUserAgent(ua: ?[]const u8) Client {
        const text = ua orelse return .other;
        if (text.len > max_user_agent) return .other;
        const token = text[0 .. std.mem.indexOfScalar(u8, text, '/') orelse text.len];
        for (products) |p| if (std.ascii.eqlIgnoreCase(token, p[0])) return p[1];
        return .other;
    }

    pub fn label(self: Client) []const u8 {
        return switch (self) {
            .claude_code => "claude-code",
            .opencode => "opencode",
            .codex => "codex",
            .omp => "omp",
            .other => "other",
        };
    }
};


/// Process-wide request id: monotonic, never 0.
pub fn nextRequestId() u64 {
    return log.nextRequestId();
}

/// One live request's context occupancy, published by the inference thread.
/// `context_length` is the model's effective limit, filled at render time by the server.
pub const Session = struct {
    pub const Phase = enum { prefill, decode, cached };

    model_buf: [256]u8 = undefined,
    model_len: u16 = 0,
    phase: Phase,
    context_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    state_bytes: u64,
    context_length: u32 = 0,
    /// Hot-cache entry id: the entry a live row restored from, or a cached row's own; 0 = none.
    entry_id: u64 = 0,
    /// Id of the live request this row describes; 0 for a cached row.
    request_id: u64 = 0,
    client: Client = .other,

    pub fn init(model_id: []const u8, phase: Phase, context_tokens: u32, cached_tokens: u32, generated_tokens: u32, state_bytes: u64) Session {
        var s: Session = .{
            .phase = phase,
            .context_tokens = context_tokens,
            .cached_tokens = cached_tokens,
            .generated_tokens = generated_tokens,
            .state_bytes = state_bytes,
        };
        const n = @min(model_id.len, s.model_buf.len);
        @memcpy(s.model_buf[0..n], model_id[0..n]);
        s.model_len = @intCast(n);
        return s;
    }

    pub fn model(self: *const Session) []const u8 {
        return self.model_buf[0..self.model_len];
    }
};

/// Write all metrics as a JSON object to `w`.
/// Called only on the scrape connection thread.
pub fn renderJson(m: *const Metrics, sessions: []const Session, w: *std.Io.Writer) !void {
    const ns_to_s = 1.0 / 1_000_000_000.0;

    try w.print(
        "{{\"counters\":{{" ++
            "\"prompt_tokens_total\":{d}," ++
            "\"prefill_tokens_total\":{d}," ++
            "\"prefix_cache_tokens_total\":{d}," ++
            "\"generation_tokens_total\":{d}," ++
            "\"generation_tokens_decoded_total\":{d}," ++
            "\"requests_success_total\":{d}," ++
            "\"requests_cancelled_total\":{d}," ++
            "\"requests_failed_total\":{d}," ++
            "\"requests_rejected_total\":{d}," ++
            "\"model_fallback_total\":{d}," ++
            "\"prefix_cache_queries_total\":{d}," ++
            "\"prefix_cache_hits_total\":{d}," ++
            "\"valkey_cache_hits_total\":{d}," ++
            "\"valkey_cache_misses_total\":{d}," ++
            "\"valkey_cache_stores_total\":{d}," ++
            "\"valkey_cache_tokens_restored_total\":{d}," ++
            "\"valkey_cache_bytes_restored_total\":{d}," ++
            "\"valkey_cache_bytes_stored_total\":{d}," ++
            "\"valkey_cache_errors_total\":{d}," ++
            "\"embedding_tokens_total\":{d}" ++
            "}},\"gauges\":{{",
        .{
            m.prompt_tokens_total.load(),
            m.prefill_tokens_total.load(),
            m.prefix_cache_tokens_total.load(),
            m.generation_tokens_total.load(),
            m.generation_tokens_decoded_total.load(),
            m.requests_success_total.load(),
            m.requests_cancelled_total.load(),
            m.requests_failed_total.load(),
            m.requests_rejected_total.load(),
            m.model_fallback_total.load(),
            m.prefix_cache_queries_total.load(),
            m.prefix_cache_hits_total.load(),
            m.valkey_cache_hits_total.load(),
            m.valkey_cache_misses_total.load(),
            m.valkey_cache_stores_total.load(),
            m.valkey_cache_tokens_restored_total.load(),
            m.valkey_cache_bytes_restored_total.load(),
            m.valkey_cache_bytes_stored_total.load(),
            m.valkey_cache_errors_total.load(),
            m.embedding_tokens_total.load(),
        },
    );
    try w.print(
        "\"requests_running\":{d}," ++
            "\"requests_waiting\":{d}," ++
            "\"gpu_utilization_pct\":{d}," ++
            "\"memory_mb\":{d}," ++
            "\"process_start_time_seconds\":{d}," ++
            "\"live_sampled_ms\":{d}," ++
            "\"generation_tokens_live\":{d}," ++
            "\"prefill_tokens_live\":{d}," ++
            "\"prefill_tokens_expected\":{d}," ++
            "\"requests_prefilling\":{d}," ++
            "\"mlx_active_bytes\":{d}," ++
            "\"mlx_cache_bytes\":{d}," ++
            "\"ane_int8_bytes\":{d}," ++
            "\"ane_layers\":{d}," ++
            "\"ngram_warm_bytes\":{d}," ++
            "\"weights_live_bytes\":{d}," ++
            "\"hot_cache_bytes\":{d}," ++
            "\"live_kv_bytes\":{d}," ++
            "\"hot_cache_parked_bytes\":{d}," ++
            "\"hot_cache_checked_out_bytes\":{d}," ++
            "\"hot_cache_evicted_billed_bytes\":{d}," ++
            "\"hot_cache_evicted_live_bytes\":{d}," ++
            "\"mlx_unattributed_bytes\":{d}," ++
            "\"mlx_overbilled_bytes\":{d}," ++
            "\"batched_group_size\":{d}," ++
            "\"valkey_cache_enabled\":{d}," ++
            "\"valkey_cache_healthy\":{d}," ++
            "\"valkey_cache_staged_bytes\":{d}" ++
            "}},\"decode_serial\":{{",
        .{
            m.requests_running.load(),
            m.requests_waiting.load(),
            m.gpu_utilization_pct.load(),
            m.memory_mb.load(),
            m.process_start_time_seconds.load(),
            m.live_sampled_ms.load(),
            m.generation_tokens_live.load(),
            m.prefill_tokens_live.load(),
            m.prefill_tokens_expected.load(),
            m.requests_prefilling.load(),
            m.mlx_active_bytes.load(),
            m.mlx_cache_bytes.load(),
            m.ane_int8_bytes.load(),
            m.ane_layers.load(),
            m.ngram_warm_bytes.load(),
            m.weights_live_bytes.load(),
            m.hot_cache_bytes.load(),
            m.live_kv_bytes.load(),
            m.hot_cache_parked_bytes.load(),
            m.hot_cache_checked_out_bytes.load(),
            m.hot_cache_evicted_billed_bytes.load(),
            m.hot_cache_evicted_live_bytes.load(),
            m.mlx_unattributed_bytes.load(),
            m.mlx_overbilled_bytes.load(),
            m.batched_group_size.load(),
            m.valkey_cache_enabled.load(),
            m.valkey_cache_healthy.load(),
            m.valkey_cache_staged_bytes.load(),
        },
    );
    var first = true;
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("{s}\"{s}\":{d}", .{ if (first) "" else ",", name, m.decode_serial_total[i].load() });
        first = false;
    }
    try w.print("}},\"histograms\":{{", .{});

    try writeHistogramJson(w, "time_to_first_token_seconds", &m.ttft_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "e2e_request_latency_seconds", &m.e2e_latency_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "prefill_time_seconds", &m.prefill_time_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "decode_time_seconds", &m.decode_time_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "embedding_seconds", &m.embedding_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "media_job_seconds", &m.media_job_ns, ns_to_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "prompt_tokens", &m.prompt_tokens_hist, 1.0);
    try w.print(",", .{});
    try writeHistogramJson(w, "output_tokens", &m.output_tokens_hist, 1.0);

    try w.print("}},\"sessions\":[", .{});
    for (sessions, 0..) |*s, i| {
        if (i > 0) try w.print(",", .{});
        try w.print("{{\"model\":", .{});
        try std.json.Stringify.encodeJsonString(s.model(), .{}, w);
        try w.print(",\"phase\":\"{s}\",\"context_tokens\":{d},\"context_length\":{d},\"cached_tokens\":{d},\"generated_tokens\":{d},\"state_bytes\":{d},\"request_id\":{d},\"client\":\"{s}\"}}", .{
            @tagName(s.phase), s.context_tokens, s.context_length, s.cached_tokens, s.generated_tokens, s.state_bytes, s.request_id, s.client.label(),
        });
    }
    try w.print("],\"usage\":[", .{});
    var first_row = true;
    for (m.usage[0..m.usage_count.load(.acquire)]) |*u| try writeUsageRow(w, u, &first_row);
    const o = &m.usage_other;
    if (o.requests.load() > 0 or o.embedding_requests.load() > 0 or o.media_requests.load() > 0) try writeUsageRow(w, o, &first_row);
    try w.print("]}}", .{});
}

fn writeUsageRow(w: *std.Io.Writer, u: *const ModelUsage, first: *bool) !void {
    try w.print("{s}{{\"model\":", .{if (first.*) "" else ","});
    first.* = false;
    try std.json.Stringify.encodeJsonString(u.name[0..u.name_len], .{}, w);
    try w.print(",\"requests\":{d},\"prompt_tokens\":{d},\"cached_tokens\":{d},\"generation_tokens\":{d},\"prefill_ns\":{d},\"decode_ns\":{d},\"embedding_requests\":{d},\"embedding_tokens\":{d},\"embedding_ns\":{d},\"media_requests\":{d},\"media_ns\":{d}}}", .{
        u.requests.load(),
        u.prompt_tokens.load(),
        u.cached_tokens.load(),
        u.generation_tokens.load(),
        u.prefill_ns.load(),
        u.decode_ns.load(),
        u.embedding_requests.load(),
        u.embedding_tokens.load(),
        u.embedding_ns.load(),
        u.media_requests.load(),
        u.media_ns.load(),
    });
}

// ---------------------------------------------------------------------------
// Internal render helpers
// ---------------------------------------------------------------------------

fn writeCounter(w: *std.Io.Writer, name: []const u8, help: []const u8, value: u64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} counter\n", .{name});
    try w.print("{s} {d}\n\n", .{ name, value });
}

fn writeGauge(w: *std.Io.Writer, name: []const u8, help: []const u8, value: u64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} gauge\n", .{name});
    try w.print("{s} {d}\n\n", .{ name, value });
}

/// Render a Histogram(N) in Prometheus text format.
/// `hist` is `*const Histogram(N)` for any comptime N (accepted via anytype).
/// `scale` converts raw units to display units (e.g. 1e-9 for ns→s, 1.0 for counts).
fn writeHistogram(w: *std.Io.Writer, name: []const u8, help: []const u8, hist: anytype, scale: f64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} histogram\n", .{name});

    var cumulative: u64 = 0;
    for (hist.bounds, 0..) |bound, i| {
        cumulative += hist.buckets[i].load(.monotonic);
        const bound_f = @as(f64, @floatFromInt(bound)) * scale;
        try w.print("{s}_bucket{{le=\"{d}\"}} {d}\n", .{ name, bound_f, cumulative });
    }
    // +Inf bucket (index == bounds.len)
    cumulative += hist.buckets[hist.bounds.len].load(.monotonic);
    try w.print("{s}_bucket{{le=\"+Inf\"}} {d}\n", .{ name, cumulative });

    const sum_f = @as(f64, @floatFromInt(hist.sum.load(.monotonic))) * scale;
    try w.print("{s}_sum {d}\n", .{ name, sum_f });
    try w.print("{s}_count {d}\n\n", .{ name, hist.count.load(.monotonic) });
}

/// Render a Histogram(N) as a JSON object with cumulative bucket counts.
/// `scale` converts raw units to display units (1e-9 for ns→s, 1.0 for counts).
fn writeHistogramJson(w: *std.Io.Writer, name: []const u8, hist: anytype, scale: f64) !void {
    try w.print("\"{s}\":{{\"count\":{d},\"sum\":{d},\"bounds\":[", .{
        name,
        hist.count.load(.monotonic),
        @as(f64, @floatFromInt(hist.sum.load(.monotonic))) * scale,
    });

    for (hist.bounds, 0..) |bound, i| {
        if (i > 0) try w.print(",", .{});
        try w.print("{d}", .{@as(f64, @floatFromInt(bound)) * scale});
    }

    try w.print("],\"bucket_counts\":[", .{});
    var cumulative: u64 = 0;
    for (hist.bounds, 0..) |_, i| {
        if (i > 0) try w.print(",", .{});
        cumulative += hist.buckets[i].load(.monotonic);
        try w.print("{d}", .{cumulative});
    }
    // +Inf bucket (index == bounds.len)
    cumulative += hist.buckets[hist.bounds.len].load(.monotonic);
    try w.print(",{d}]}}", .{cumulative});
}

/// Monotonically increasing lock-free counter.
/// Safe to add from any thread; use load() to snapshot.
/// Label per `scheduler.BatchVerdict` tag; `.ok` is not a serial reason and renders nothing.
pub const SERIAL_REASONS = blk: {
    const V = @import("../gpu_thread/scheduler.zig").BatchVerdict;
    const fields = @typeInfo(V).@"enum".field_names;
    var names: [fields.len][]const u8 = undefined;
    for (fields, 0..) |f, i| names[i] = if (std.mem.eql(u8, f, "ok")) "" else f;
    break :blk names;
};

pub const Counter = struct {
    value: std.atomic.Value(u64),

    pub fn init() Counter {
        return .{ .value = std.atomic.Value(u64).init(0) };
    }

    /// Increment by n. Lock-free; safe from any thread.
    pub fn add(self: *Counter, n: u64) void {
        _ = self.value.fetchAdd(n, .monotonic);
    }

    /// Increment by 1. Convenience wrapper over add(1).
    pub fn inc(self: *Counter) void {
        self.add(1);
    }

    pub fn load(self: *const Counter) u64 {
        return self.value.load(.monotonic);
    }
};

/// Instantaneous gauge — can be set to any u64. Intended for a single
/// owner (sampler thread); multiple concurrent writers are unsound because
/// there is no CAS retry and the last store wins non-deterministically.
pub const Gauge = struct {
    value: std.atomic.Value(u64),

    pub fn init() Gauge {
        return .{ .value = std.atomic.Value(u64).init(0) };
    }

    /// Set to v. Single-owner assumption — see struct doc.
    pub fn set(self: *Gauge, v: u64) void {
        self.value.store(v, .monotonic);
    }

    pub fn load(self: *const Gauge) u64 {
        return self.value.load(.monotonic);
    }
};

/// Fixed-capacity, lock-free cumulative histogram. `N` is the number of finite
/// upper bounds; there is an implicit `+Inf` bucket, so `buckets.len == N + 1`.
/// Values are unsigned native units (nanoseconds for latencies, raw counts for
/// token tallies); the Prometheus renderer applies a scale factor for display.
pub fn Histogram(comptime N: usize) type {
    return struct {
        const Self = @This();

        /// Ascending finite upper bounds, in native units.
        bounds: [N]u64,
        /// Per-bucket observation counts. `buckets[i]` counts values in
        /// `(bounds[i-1], bounds[i]]`; `buckets[N]` is the `+Inf` overflow.
        buckets: [N + 1]std.atomic.Value(u64),
        /// Sum of all observed values, native units.
        sum: std.atomic.Value(u64),
        /// Total observation count (== sum of all buckets).
        count: std.atomic.Value(u64),

        pub fn init(bounds: [N]u64) Self {
            return .{
                .bounds = bounds,
                .buckets = @splat(std.atomic.Value(u64).init(0)),
                .sum = std.atomic.Value(u64).init(0),
                .count = std.atomic.Value(u64).init(0),
            };
        }

        /// Record one observation. Lock-free; safe from any thread.
        pub fn observe(self: *Self, v: u64) void {
            var i: usize = 0;
            while (i < N and v > self.bounds[i]) : (i += 1) {}
            _ = self.buckets[i].fetchAdd(1, .monotonic);
            _ = self.sum.fetchAdd(v, .monotonic);
            _ = self.count.fetchAdd(1, .monotonic);
        }
    };
}

test "Counter.add accumulates monotonically" {
    const testing = std.testing;
    var c = Counter.init();
    c.add(10);
    c.add(5);
    c.inc();
    try testing.expectEqual(@as(u64, 16), c.load());
}

test "Gauge.set and load" {
    const testing = std.testing;
    var g = Gauge.init();
    try testing.expectEqual(@as(u64, 0), g.load());
    g.set(75);
    try testing.expectEqual(@as(u64, 75), g.load());
    g.set(0);
    try testing.expectEqual(@as(u64, 0), g.load());
}

test "liveGenerationTokens = total + inflight aggregate" {
    const testing = std.testing;
    var m = Metrics.init();
    m.generation_tokens_total.add(100);
    var inflight = std.atomic.Value(u64).init(30);
    var engine = std.atomic.Value(u64).init(7);
    // Live gauge = completed (100) + in-flight aggregate (37) published by the
    // scheduler once per decode tick.
    try testing.expectEqual(@as(u64, 137), liveGenerationTokens(&m, &.{ &inflight, &engine }));
    // At rest (nothing decoding ⇒ inflight aggregate 0) the live gauge must
    // equal the completion counter — the invariant test_metrics.sh checks.
    inflight.store(0, .monotonic);
    engine.store(0, .monotonic);
    try testing.expectEqual(@as(u64, 100), liveGenerationTokens(&m, &.{ &inflight, &engine }));
}

test "prefill throughput must exclude cache-restored tokens" {
    const testing = std.testing;
    // `prompt_tokens_total` counts the FULL prompt, including tokens the hot
    // prefix cache restored without forwarding them. Dividing that by
    // `prefill_time_seconds` (which only ticks for work actually done) inflates
    // prefill tok/s by prompt/(prompt-cached). A 35B MoE with
    // a 91% token-level cache hit rate reported 9.8K tok/s where the server's
    // own log line said ~220-1100. The panel needs the FORWARDED token count.
    var m = Metrics.init();
    _ = m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 1000, 50, 900, "m");

    // vLLM semantics preserved: every prompt token is billed.
    try testing.expectEqual(@as(u64, 1000), m.prompt_tokens_total.load());
    // ...but only 100 tokens were actually pushed through the model.
    try testing.expectEqual(@as(u64, 100), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 900), m.prefix_cache_tokens_total.load());

    // Universal invariant: forwarded + restored == billed.
    try testing.expectEqual(
        m.prompt_tokens_total.load(),
        m.prefill_tokens_total.load() + m.prefix_cache_tokens_total.load(),
    );

    // A cold request (no cache hit) forwards everything.
    _ = m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 400, 10, 0, "m");
    try testing.expectEqual(@as(u64, 500), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 900), m.prefix_cache_tokens_total.load());

    // Degenerate: cached >= prompt must saturate (restore 10, not 99) and never wrap.
    _ = m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 10, 1, 99, "m");
    try testing.expectEqual(@as(u64, 500), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 910), m.prefix_cache_tokens_total.load());
    // Invariant survives the saturation.
    try testing.expectEqual(
        m.prompt_tokens_total.load(),
        m.prefill_tokens_total.load() + m.prefix_cache_tokens_total.load(),
    );

    var buf: [64 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "mlx_serve:prefill_tokens_total 500") != null);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "mlx_serve:prefix_cache_tokens_total 910") != null);

    // The index panel polls /metrics.json and divides by `prefill_tokens_total`.
    var jbuf: [64 * 1024]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const j = jw.buffered();
    try testing.expect(std.mem.indexOf(u8, j, "\"prefill_tokens_total\":500") != null);
    try testing.expect(std.mem.indexOf(u8, j, "\"prefix_cache_tokens_total\":910") != null);
}

test "prefill progress is exposed live, not only at request completion" {
    const testing = std.testing;
    // `prompt_tokens_total` and the prefill_time histogram only advance when a
    // request FINISHES, and generated tokens only accrue during decode. So a
    // multi-minute prefill pinned the GPU while the panel showed 0 / "—".
    // `prefill_tokens_live` is the missing signal: tokens forwarded so far by
    // the in-flight prefill, 0 when none is running.
    var m = Metrics.init();
    m.prefill_tokens_live.set(16384);
    m.prefill_tokens_expected.set(48000);

    var buf: [64 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = w.buffered();
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE mlx_serve:prefill_tokens_live gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:prefill_tokens_live 16384") != null);
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:prefill_tokens_expected 48000") != null);

    var jbuf: [64 * 1024]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    try testing.expect(std.mem.indexOf(u8, jw.buffered(), "\"prefill_tokens_live\":16384") != null);
    try testing.expect(std.mem.indexOf(u8, jw.buffered(), "\"prefill_tokens_expected\":48000") != null);

    // At rest both gauges are zero.
    m.prefill_tokens_live.set(0);
    m.prefill_tokens_expected.set(0);
    try testing.expectEqual(@as(u64, 0), m.prefill_tokens_live.load());
    try testing.expectEqual(@as(u64, 0), m.prefill_tokens_expected.load());

    // The phase flag is separate from the token count: it flips at prefill
    // START, so the panel isn't blind for the ~40 s a 27B takes to finish its
    // first 8192-token chunk (and it also covers llama.cpp, whose prefill never
    // reaches the MLX chunk loop and so never moves the token gauge).
    m.requests_prefilling.set(1);
    var b2: [64 * 1024]u8 = undefined;
    var w2 = std.Io.Writer.fixed(&b2);
    try renderPrometheus(&m, &w2);
    try testing.expect(std.mem.indexOf(u8, w2.buffered(), "mlx_serve:requests_prefilling 1") != null);

    var j2: [64 * 1024]u8 = undefined;
    var jw2 = std.Io.Writer.fixed(&j2);
    try renderJson(&m, &.{}, &jw2);
    try testing.expect(std.mem.indexOf(u8, jw2.buffered(), "\"requests_prefilling\":1") != null);
}

test "renderPrometheus emits well-formed Prometheus text" {
    const testing = std.testing;
    var m = Metrics.init();
    m.prompt_tokens_total.add(42);
    m.generation_tokens_total.add(100);
    m.requests_running.set(3);
    m.generation_tokens_live.set(137); // 100 completed + 37 in-flight
    // Observe one 50ms TTFT (50_000_000 ns) — lands in bucket for 50ms le bound
    m.ttft_ns.observe(50_000_000);

    var buf: [32 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];

    // Counter TYPE + value line present
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE mlx_serve:generation_tokens_decoded_total counter") != null);
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE vllm:prompt_tokens_total counter") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:prompt_tokens_total 42") != null);
    // Gauge TYPE + value line present
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE vllm:num_requests_running gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:num_requests_running 3") != null);
    // Real-time live-token gauge present (drives the panel's low-latency tok/s)
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE mlx_serve:generation_tokens_live gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:generation_tokens_live 137") != null);
    // Histogram has _bucket{le="+Inf"}, _sum, _count lines
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_bucket{le=\"+Inf\"}") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_sum ") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_count 1") != null);
}

test "Counter concurrent writes are not lost" {
    const testing = std.testing;
    const N_THREADS = 4;
    const N_ITERS = 10_000;
    var c = Counter.init();

    const Ctx = struct {
        counter: *Counter,
        fn run(ctx: *@This()) void {
            for (0..N_ITERS) |_| ctx.counter.inc();
        }
    };

    var ctxs: [N_THREADS]Ctx = undefined;
    var threads: [N_THREADS]std.Thread = undefined;
    for (&ctxs, &threads) |*ctx, *t| {
        ctx.* = .{ .counter = &c };
        t.* = try std.Thread.spawn(.{}, Ctx.run, .{ctx});
    }
    for (&threads) |*t| t.join();
    try testing.expectEqual(@as(u64, N_THREADS * N_ITERS), c.load());
}

test "Metrics.recordRequest increments correct fields on success" {
    const testing = std.testing;
    var m = Metrics.init();
    // real_ttft=60ms (includes 10ms queue wait + 50ms prefill), prefill=50ms, decode=200ms
    try testing.expect(m.recordRequest(.success, 60_000_000, 50_000_000, 200_000_000, 128, 64, 20, "m"));

    try testing.expectEqual(@as(u64, 1), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_cancelled_total.load());
    try testing.expectEqual(@as(u64, 128), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
    // TTFT histogram got one observation (60ms)
    try testing.expectEqual(@as(u64, 1), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 60_000_000), m.ttft_ns.sum.load(.monotonic));
    // Prefill histogram separately (50ms)
    try testing.expectEqual(@as(u64, 1), m.prefill_time_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 50_000_000), m.prefill_time_ns.sum.load(.monotonic));
    // Decode histogram (200ms)
    try testing.expectEqual(@as(u64, 1), m.decode_time_ns.count.load(.monotonic));
    // e2e = real_ttft + decode = 60ms + 200ms = 260ms
    try testing.expectEqual(@as(u64, 260_000_000), m.e2e_latency_ns.sum.load(.monotonic));
    // Token histograms
    try testing.expectEqual(@as(u64, 1), m.prompt_tokens_hist.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), m.output_tokens_hist.count.load(.monotonic));
    // Cache counters — called with cached_tokens=20, so query+hit both increment
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_queries_total.load());
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_hits_total.load());
}

test "Metrics.recordRequest skips histograms on cancelled request" {
    const testing = std.testing;
    var m = Metrics.init();
    try testing.expect(!m.recordRequest(.cancelled, 50_000_000, 50_000_000, 0, 128, 0, 0, "m"));

    try testing.expectEqual(@as(u64, 0), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 1), m.requests_cancelled_total.load());
    // Latency histograms must NOT be touched
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.decode_time_ns.count.load(.monotonic));
    // Token counters also NOT touched on cancel
    try testing.expectEqual(@as(u64, 0), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
    // Cache counters ARE touched even on cancel (the cache was still queried)
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_queries_total.load());
    // cached_tokens=0 → no hit
    try testing.expectEqual(@as(u64, 0), m.prefix_cache_hits_total.load());
}

test "Histogram.observe places values in the correct bucket" {
    const testing = std.testing;
    var h = Histogram(3).init(.{ 10, 100, 1000 });

    h.observe(5); // → bucket 0   (<= 10)
    h.observe(50); // → bucket 1  (<= 100)
    h.observe(500); // → bucket 2 (<= 1000)
    h.observe(5000); // → bucket 3 (+Inf overflow)
    h.observe(10); // → bucket 0  (boundary is inclusive upper)

    try testing.expectEqual(@as(u64, 2), h.buckets[0].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[1].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[2].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[3].load(.monotonic));
    try testing.expectEqual(@as(u64, 5), h.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 5565), h.sum.load(.monotonic));
}

test "a request that takes minutes lands in a finite latency bucket" {
    // Bar: a 90 s time to first token is counted under 2 min, not only under +Inf.
    const testing = std.testing;
    var m = Metrics.init();
    m.ttft_ns.observe(90 * std.time.ns_per_s);
    m.e2e_latency_ns.observe(400 * std.time.ns_per_s);
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.buckets[LATENCY_BUCKETS].load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.e2e_latency_ns.buckets[LATENCY_BUCKETS].load(.monotonic));
    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const text = w.buffered();
    try testing.expect(std.mem.indexOf(u8, text, "vllm:time_to_first_token_seconds_bucket{le=\"120") != null);
    try testing.expect(std.mem.indexOf(u8, text, "vllm:e2e_request_latency_seconds_bucket{le=\"600") != null);
}

test "renderJson emits valid JSON with correct structure" {
    const testing = std.testing;
    var m = Metrics.init();
    m.requests_success_total.inc();
    m.prompt_tokens_total.add(100);
    m.generation_tokens_live.set(55);
    m.live_sampled_ms.set(123_456);
    m.ttft_ns.observe(50_000_000); // 50ms

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const out = buf[0..w.end];

    // Must be valid-ish JSON (starts { ends })
    try testing.expect(out[0] == '{');
    try testing.expect(out[out.len - 1] == '}');
    // Must contain key structure fields
    try testing.expect(std.mem.indexOf(u8, out, "\"counters\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"gauges\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"histograms\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"requests_success_total\":1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"prompt_tokens_total\":100") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"generation_tokens_live\":55") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"live_sampled_ms\":123456") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"time_to_first_token_seconds\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"bucket_counts\"") != null);
}

test "renderJson output parses as valid JSON via stdlib parser" {
    const testing = std.testing;
    // Zero-state (first load): verify sum=0 doesn't produce invalid tokens like 0e0
    var m0 = Metrics.init();
    var buf0: [64 * 1024]u8 = undefined;
    var w0: std.Io.Writer = .fixed(&buf0);
    try renderJson(&m0, &.{}, &w0);
    const out0 = buf0[0..w0.end];

    const parsed0 = try std.json.parseFromSlice(std.json.Value, testing.allocator, out0, .{});
    defer parsed0.deinit();
    const obj0 = parsed0.value.object;
    try testing.expect(obj0.get("counters") != null);
    try testing.expect(obj0.get("gauges") != null);
    try testing.expect(obj0.get("histograms") != null);

    // Non-zero state: observe values and re-verify parseability
    var m1 = Metrics.init();
    m1.requests_success_total.inc();
    m1.prompt_tokens_total.add(512);
    m1.ttft_ns.observe(50_000_000); // 50ms
    m1.gpu_utilization_pct.set(42);

    var buf1: [64 * 1024]u8 = undefined;
    var w1: std.Io.Writer = .fixed(&buf1);
    try renderJson(&m1, &.{}, &w1);
    const out1 = buf1[0..w1.end];

    const parsed1 = try std.json.parseFromSlice(std.json.Value, testing.allocator, out1, .{});
    defer parsed1.deinit();
    const obj1 = parsed1.value.object;
    try testing.expect(obj1.get("counters") != null);
    // Verify counters sub-object has expected key
    const counters = obj1.get("counters").?.object;
    try testing.expectEqual(@as(i64, 1), counters.get("requests_success_total").?.integer);
}

test "memory attribution: the owners and the unattributed remainder ride both surfaces, and the remainder never goes negative" {
    const testing = std.testing;
    var m = Metrics.init();
    m.setMemoryAttribution(.{ .active = 100, .weights_live = 60, .hot_cache = 20, .live_kv = 10, .parked = 4, .checked_out = 5, .evicted_billed = 9, .evicted_live = 3 });
    // The checked-out bytes are in both the cache's bill and the live KV: counted once.
    try testing.expectEqual(@as(u64, 11), m.mlx_unattributed_bytes.load());
    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    for ([_][]const u8{ "\"mlx_unattributed_bytes\":11", "\"hot_cache_parked_bytes\":4", "\"hot_cache_evicted_billed_bytes\":9", "\"hot_cache_evicted_live_bytes\":3", "\"weights_live_bytes\":60" }) |needle|
        try testing.expect(std.mem.indexOf(u8, jbuf[0..jw.end], needle) != null);
    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:mlx_unattributed_bytes 11") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:hot_cache_checked_out_bytes 5") != null);

    m.setMemoryAttribution(.{ .active = 50, .weights_live = 60, .hot_cache = 20, .live_kv = 0, .parked = 0, .checked_out = 0, .evicted_billed = 0, .evicted_live = 0 });
    try testing.expectEqual(@as(u64, 0), m.mlx_unattributed_bytes.load());
    try testing.expectEqual(@as(u64, 30), m.mlx_overbilled_bytes.load());
}

test "ngram_warm_bytes is a zero-when-off gauge on both surfaces" {
    const testing = std.testing;
    var m = Metrics.init();
    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    try testing.expect(std.mem.indexOf(u8, jbuf[0..jw.end], "\"ngram_warm_bytes\":0") != null);

    m.ngram_warm_bytes.set(17_179_869_184);
    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:ngram_warm_bytes 17179869184") != null);
}

test "decode_serial_total carries one labelled series per serial reason, never ok" {
    const testing = std.testing;
    var m = Metrics.init();
    m.decode_serial_total[@intFromEnum(@import("../gpu_thread/scheduler.zig").BatchVerdict.spec_active)].add(3);
    m.batched_group_size.set(2);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:decode_serial_total{reason=\"spec_active\"} 3\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "reason=\"ok\"") == null);
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:batched_group_size 2\n") != null);

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const serial = parsed.value.object.get("decode_serial").?.object;
    try testing.expectEqual(@as(i64, 3), serial.get("spec_active").?.integer);
    try testing.expect(serial.get("ok") == null);
}

test "renderJson lists each live session's context against its model's limit" {
    const testing = std.testing;
    var m = Metrics.init();
    var s = Session.init("org/pack \"q\"", .decode, 1700, 1200, 200, 4096);
    s.context_length = 8192;

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{s}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("sessions").?.array.items[0].object;
    try testing.expectEqualStrings("org/pack \"q\"", row.get("model").?.string);
    try testing.expectEqualStrings("decode", row.get("phase").?.string);
    try testing.expectEqual(@as(i64, 1700), row.get("context_tokens").?.integer);
    try testing.expectEqual(@as(i64, 8192), row.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 1200), row.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 200), row.get("generated_tokens").?.integer);
    try testing.expectEqual(@as(i64, 4096), row.get("state_bytes").?.integer);
}

test "Client.fromUserAgent maps known agents and nothing else" {
    const C = Client;
    const t = std.testing;
    // Verbatim from the real clients' requests.
    try t.expectEqual(C.claude_code, C.fromUserAgent("claude-cli/2.1.287 (external, sdk-cli)"));
    try t.expectEqual(C.opencode, C.fromUserAgent("opencode/1.18.32 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14"));
    try t.expectEqual(C.codex, C.fromUserAgent("codex_exec/0.159.3 (Mac OS 27.0.1; arm64) unknown (codex_exec; 0.159.3)"));
    try t.expectEqual(C.omp, C.fromUserAgent("omp/18.4.9"));
    // pi sends the OpenAI SDK's default header, which names no agent.
    try t.expectEqual(C.other, C.fromUserAgent("OpenAI/JS 6.26.0"));
    try t.expectEqual(C.other, C.fromUserAgent("pi/0.7.1"));
    try t.expectEqual(C.claude_code, C.fromUserAgent("Claude-CLI/2.1.0"));
    try t.expectEqual(C.opencode, C.fromUserAgent("OpenCode/1"));
    try t.expectEqual(C.other, C.fromUserAgent(null));
    try t.expectEqual(C.other, C.fromUserAgent(""));
    try t.expectEqual(C.other, C.fromUserAgent("curl/8.7.1"));
    try t.expectEqual(C.other, C.fromUserAgent("pixel/1.0"));
    try t.expectEqual(C.other, C.fromUserAgent("Mozilla/5.0 claude-cli/2.1"));
}

test "Client.fromUserAgent rejects an oversized header" {
    var big: [4096]u8 = undefined;
    @memset(&big, 'a');
    @memcpy(big[0.."claude-cli/".len], "claude-cli/");
    try std.testing.expectEqual(Client.other, Client.fromUserAgent(&big));
}

test "renderJson sessions carry a distinct nonzero request_id and a fixed client label" {
    const testing = std.testing;
    var m = Metrics.init();
    var a = Session.init("m", .decode, 1, 0, 1, 0);
    a.request_id = nextRequestId();
    a.client = .claude_code;
    var b = Session.init("m", .prefill, 1, 0, 0, 0);
    b.request_id = nextRequestId();
    b.client = .other;

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{ a, b }, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("sessions").?.array.items;
    const ia = rows[0].object.get("request_id").?.integer;
    const ib = rows[1].object.get("request_id").?.integer;
    try testing.expect(ia != 0 and ib != 0 and ia != ib);
    try testing.expectEqualStrings("claude-code", rows[0].object.get("client").?.string);
    try testing.expectEqualStrings("other", rows[1].object.get("client").?.string);
}

test "the raw User-Agent text never reaches /metrics.json" {
    var m = Metrics.init();
    const ua = "claude-cli/9.9.9 (secret-host-marker)";
    var s = Session.init("m", .decode, 1, 0, 1, 0);
    s.client = .fromUserAgent(ua);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{s}, &w);
    const out = buf[0..w.end];
    try std.testing.expect(std.mem.indexOf(u8, out, "secret-host-marker") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "9.9.9") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"client\":\"claude-code\"") != null);
}

test "process_start_time_seconds is exposed as a gauge in both feeds" {
    const testing = std.testing;
    var m = Metrics.init();
    m.process_start_time_seconds.set(1_790_000_000);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const g = parsed.value.object.get("gauges").?.object;
    try testing.expectEqual(@as(i64, 1_790_000_000), g.get("process_start_time_seconds").?.integer);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:process_start_time_seconds 1790000000") != null);
}

test "Metrics.recordRequest counts a failed request and leaves histograms and token counters alone" {
    const testing = std.testing;
    var m = Metrics.init();
    try testing.expect(!m.recordRequest(.failed, 50_000_000, 50_000_000, 100_000_000, 128, 5, 0, "m"));

    try testing.expectEqual(@as(u64, 1), m.requests_failed_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_cancelled_total.load());
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "Metrics.recordRejected moves only the rejected counter" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordRejected();
    m.recordRejected();
    try testing.expectEqual(@as(u64, 2), m.requests_rejected_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_failed_total.load());
    try testing.expectEqual(@as(u64, 0), m.prefix_cache_queries_total.load());
}

test "failed and rejected counters render under their Prometheus and JSON names" {
    const testing = std.testing;
    var m = Metrics.init();
    _ = m.recordRequest(.failed, 0, 0, 0, 1, 0, 0, "m");
    m.recordRejected();
    m.recordRejected();

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:request_failed_total 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "mlx_serve:request_rejected_total 2\n") != null);

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(@as(i64, 1), counters.get("requests_failed_total").?.integer);
    try testing.expectEqual(@as(i64, 2), counters.get("requests_rejected_total").?.integer);
}

test "per-model usage rows carry each model's tokens and add up to the global counters" {
    const testing = std.testing;
    var m = Metrics.init();
    _ = m.recordRequest(.success, 60_000_000, 50_000_000, 200_000_000, 128, 64, 20, "org/a");
    _ = m.recordRequest(.success, 10_000_000, 5_000_000, 100_000_000, 40, 10, 0, "org/b \"q\"");
    _ = m.recordRequest(.success, 10_000_000, 5_000_000, 100_000_000, 10, 6, 10, "org/a");
    // A cancelled or failed request holds no tokens in the global counters, so it holds none in a model's row.
    _ = m.recordRequest(.cancelled, 1, 1, 1, 999, 999, 0, "org/a");
    _ = m.recordRequest(.failed, 1, 1, 1, 999, 999, 0, "org/c");
    m.generation_tokens_total.add(64 + 10 + 6);
    m.recordEmbedding("org/e", 25, 1_000_000);
    m.recordMediaJob("org/i", 2_000_000_000);
    m.recordMediaJob("org/i", 1_000_000_000);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("usage").?.array.items;
    try testing.expectEqual(@as(usize, 4), rows.len);
    const a = rows[0].object;
    try testing.expectEqualStrings("org/a", a.get("model").?.string);
    try testing.expectEqual(@as(i64, 2), a.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 138), a.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 30), a.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 70), a.get("generation_tokens").?.integer);
    try testing.expectEqual(@as(i64, 55_000_000), a.get("prefill_ns").?.integer);
    try testing.expectEqual(@as(i64, 300_000_000), a.get("decode_ns").?.integer);
    try testing.expectEqualStrings("org/b \"q\"", rows[1].object.get("model").?.string);

    // The rows split the global counters; they are never a second count.
    var prompt: i64 = 0;
    var generated: i64 = 0;
    var requests: i64 = 0;
    var media: i64 = 0;
    var embeds: i64 = 0;
    var embed_tokens: i64 = 0;
    for (rows) |r| {
        prompt += r.object.get("prompt_tokens").?.integer;
        generated += r.object.get("generation_tokens").?.integer;
        requests += r.object.get("requests").?.integer;
        media += r.object.get("media_requests").?.integer;
        embeds += r.object.get("embedding_requests").?.integer;
        embed_tokens += r.object.get("embedding_tokens").?.integer;
    }
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(counters.get("prompt_tokens_total").?.integer, prompt);
    try testing.expectEqual(counters.get("generation_tokens_total").?.integer, generated);
    try testing.expectEqual(counters.get("requests_success_total").?.integer, requests);
    const hists = parsed.value.object.get("histograms").?.object;
    try testing.expectEqual(hists.get("media_job_seconds").?.object.get("count").?.integer, media);
    try testing.expectEqual(hists.get("embedding_seconds").?.object.get("count").?.integer, embeds);
    try testing.expectEqual(counters.get("embedding_tokens_total").?.integer, embed_tokens);
}

test "an embedding counts in its model's row and the embedding counters, never in the generation counters" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordEmbedding("org/embed", 300, 40_000_000);
    m.recordEmbedding("org/embed", 100, 10_000_000);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("usage").?.array.items[0].object;
    try testing.expectEqualStrings("org/embed", row.get("model").?.string);
    try testing.expectEqual(@as(i64, 2), row.get("embedding_requests").?.integer);
    try testing.expectEqual(@as(i64, 400), row.get("embedding_tokens").?.integer);
    try testing.expectEqual(@as(i64, 50_000_000), row.get("embedding_ns").?.integer);
    try testing.expectEqual(@as(i64, 0), row.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 0), row.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 0), row.get("prefill_ns").?.integer);
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(@as(i64, 400), counters.get("embedding_tokens_total").?.integer);
    // An encoder's speed stays out of every prefill rate and request count a chat dashboard reads.
    for ([_][]const u8{ "requests_success_total", "prompt_tokens_total", "prefill_tokens_total", "prefix_cache_queries_total" }) |k|
        try testing.expectEqual(@as(i64, 0), counters.get(k).?.integer);
    const hists = parsed.value.object.get("histograms").?.object;
    try testing.expectEqual(@as(i64, 2), hists.get("embedding_seconds").?.object.get("count").?.integer);
    try testing.expectEqual(@as(i64, 0), hists.get("prefill_time_seconds").?.object.get("count").?.integer);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:embedding_tokens_total 400\n") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:embedding_seconds_count 2\n") != null);
}

test "a media job counts in its model's row and the media histogram, never in the token counters" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordMediaJob("org/image", 3_000_000_000);
    m.recordMediaJob("org/image", 5_000_000_000);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("usage").?.array.items[0].object;
    try testing.expectEqualStrings("org/image", row.get("model").?.string);
    try testing.expectEqual(@as(i64, 2), row.get("media_requests").?.integer);
    try testing.expectEqual(@as(i64, 8_000_000_000), row.get("media_ns").?.integer);
    try testing.expectEqual(@as(i64, 0), row.get("requests").?.integer);
    try testing.expectEqual(@as(i64, 0), row.get("embedding_requests").?.integer);
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(@as(i64, 0), counters.get("requests_success_total").?.integer);
    try testing.expectEqual(@as(i64, 0), counters.get("prompt_tokens_total").?.integer);
    const media = parsed.value.object.get("histograms").?.object.get("media_job_seconds").?.object;
    try testing.expectEqual(@as(i64, 2), media.get("count").?.integer);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:media_job_seconds_count 2\n") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:media_job_seconds_sum 8") != null);
}

test "a model past the table's capacity folds into an other row, so the split still adds up" {
    const testing = std.testing;
    var m = Metrics.init();
    var name: [16]u8 = undefined;
    const models = MAX_USAGE_MODELS + 5;
    for (0..models) |i| _ = m.recordRequest(.success, 1, 1, 1, 10, 5, 0, std.fmt.bufPrint(&name, "model-{d}", .{i}) catch unreachable);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("usage").?.array.items;
    try testing.expectEqual(MAX_USAGE_MODELS, rows.len);
    const other = rows[rows.len - 1].object;
    try testing.expectEqualStrings("other", other.get("model").?.string);
    try testing.expectEqual(@as(i64, 6), other.get("requests").?.integer);
    var generated: i64 = 0;
    for (rows) |r| generated += r.object.get("generation_tokens").?.integer;
    try testing.expectEqual(@as(i64, 5 * models), generated);
}

test "Valkey remote prefix-cache counters and gauges emit in JSON and Prometheus feeds" {
    const testing = std.testing;
    var m = Metrics.init();
    m.valkey_cache_enabled.set(1);
    m.valkey_cache_healthy.set(1);
    m.valkey_cache_staged_bytes.set(4096);
    m.valkey_cache_hits_total.add(3);
    m.valkey_cache_misses_total.add(1);
    m.valkey_cache_stores_total.add(2);
    m.valkey_cache_tokens_restored_total.add(12_288);
    m.valkey_cache_bytes_restored_total.add(52_428_800);
    m.valkey_cache_bytes_stored_total.add(33_554_432);
    m.valkey_cache_errors_total.add(0);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const counters = parsed.value.object.get("counters").?.object;
    const gauges = parsed.value.object.get("gauges").?.object;
    try testing.expectEqual(@as(i64, 1), gauges.get("valkey_cache_enabled").?.integer);
    try testing.expectEqual(@as(i64, 1), gauges.get("valkey_cache_healthy").?.integer);
    try testing.expectEqual(@as(i64, 4096), gauges.get("valkey_cache_staged_bytes").?.integer);
    try testing.expectEqual(@as(i64, 3), counters.get("valkey_cache_hits_total").?.integer);
    try testing.expectEqual(@as(i64, 1), counters.get("valkey_cache_misses_total").?.integer);
    try testing.expectEqual(@as(i64, 2), counters.get("valkey_cache_stores_total").?.integer);
    try testing.expectEqual(@as(i64, 12_288), counters.get("valkey_cache_tokens_restored_total").?.integer);
    try testing.expectEqual(@as(i64, 52_428_800), counters.get("valkey_cache_bytes_restored_total").?.integer);
    try testing.expectEqual(@as(i64, 33_554_432), counters.get("valkey_cache_bytes_stored_total").?.integer);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:valkey_cache_enabled 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:valkey_cache_hits_total 3\n") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "mlx_serve:valkey_cache_stores_total 2\n") != null);
}
