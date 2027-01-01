//! Finishing a slot: its terminator, outcome metrics and the short-generation log.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const pool = @import("../../mlx/pool.zig");
const prefix_cache_mod = @import("cache/prefix_cache.zig");
const metrics_mod = @import("../../host/metrics/metrics.zig");
const log = @import("../../sdk/util/log.zig");
const testing = std.testing;

const publishHotCacheResidency = @import("cache/budget.zig").publishHotCacheResidency;
const settleSlotCache = @import("commit.zig").settleSlotCache;
const liveDecodingCount = @import("batching/verdict.zig").liveDecodingCount;
const Scheduler = @import("scheduler.zig").Scheduler;
const Slot = @import("slot.zig").Slot;
const specTickMode = @import("spec/wiring.zig").specTickMode;
const plugin_settle = @import("plugin/settle.zig");
const plugin_driver = @import("plugin/driver.zig");
const Transformer = @import("transformer.zig").Transformer;

fn releasesPluginSlotAtFinish(xfm: *const Transformer) bool {
    return xfm.ownsModuleDecodeState() or plugin_driver.nativeDrafter(xfm) != null;
}

/// Both contexts name the same plugin slot. Clear them together before either can be destroyed.
pub fn releasePluginSlot(slot: *Slot) void {
    const xfm = slot.model.transformer orelse return;
    if (!releasesPluginSlotAtFinish(xfm)) return;
    if (slot.legacy_gen) |*g| {
        xfm.discardDeferredPle(&g.ctx);
        const id = g.ctx.plugin_slot;
        plugin_settle.release(xfm, &g.ctx);
        if (slot.ctx.plugin_slot == id) slot.ctx.plugin_slot = 0;
    }
    xfm.discardDeferredPle(&slot.ctx);
    plugin_settle.release(xfm, &slot.ctx);
    if (slot.prefix_cache) |hc| hc.rebill();
}

/// The terminator a finishing slot publishes, and the only caller of `Slot.markFinished`.
/// `latched` is a peek (`mlx.peekErrorName`): a decode forward that failed can still hand
/// back a plausible EOS, and the request must not finish 200 on it. The tick wrapper still
/// owns the latch and fails the rest of a batched group with it.
pub fn publishSlotTerminator(slot: anytype, reason: []const u8, latched: ?[]const u8) void {
    if (latched) |name| {
        slot.markError(name);
        return;
    }
    slot.markFinished(reason);
}

/// Decoded bytes of the answer that ride the `[short-gen]` line.
const SHORT_GEN_TEXT_CAP = 200;

/// `emitted` (what the client got) and `realized` (what the generator appended) diverge only on a block path.
fn formatShortGen(
    out: []u8,
    reason: []const u8,
    emitted: u32,
    ids: []const u32,
    text: []const u8,
    path: []const u8,
) []const u8 {
    var n: usize = 0;
    n += (std.fmt.bufPrint(out[n..], "[short-gen] reason={s} emitted={d} realized={d} ids=[", .{ reason, emitted, ids.len }) catch return out[0..n]).len;
    for (ids, 0..) |id, i| {
        const sep: []const u8 = if (i == 0) "" else ",";
        n += (std.fmt.bufPrint(out[n..], "{s}{d}", .{ sep, id }) catch break).len;
    }
    n += (std.fmt.bufPrint(out[n..], "] bytes=\"", .{}) catch return out[0..n]).len;
    var cap = @min(text.len, SHORT_GEN_TEXT_CAP);
    // A token is a BPE fragment: never cut inside a multi-byte sequence.
    while (cap > 0 and cap < text.len and (text[cap] & 0xC0) == 0x80) cap -= 1;
    for (text[0..cap]) |c| {
        var one = [_]u8{if (c < 0x20) ' ' else c};
        const esc: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => one[0..1],
        };
        if (n + esc.len > out.len) break;
        @memcpy(out[n..][0..esc.len], esc);
        n += esc.len;
    }
    n += (std.fmt.bufPrint(out[n..], "\" path={s}", .{path}) catch return out[0..n]).len;
    return out[0..n];
}

/// A one-word answer and a block-path handling bug look identical until the ids are named.
fn logShortGen(slot: *Slot, reason: []const u8) void {
    const gen = if (slot.legacy_gen) |*g| g else return;
    const mode = specTickMode(
        slot.enable_mtp,
        gen.mtp != null,
        slot.enable_drafter,
        gen.drafter != null,
        gen.dflash != null,
        slot.enable_pld,
        gen.pld_enabled,
        gen.dspark_enabled,
    );
    const ids = gen.generated_ids.items;
    const decoded: ?[]u8 = if (slot.model.tokenizer) |tok|
        (tok.decode(slot.allocator, ids, false) catch null)
    else
        null;
    defer if (decoded) |d| slot.allocator.free(d);
    var buf: [1024]u8 = undefined;
    log.info("{s}\n", .{formatShortGen(
        &buf,
        reason,
        slot.completion_tokens,
        ids,
        decoded orelse "",
        if (mode == .regular) "serial" else @tagName(mode),
    )});
}

/// Outcome of a slot that reached `finishSlot`. A latched MLX failure turns the finish into an error.
pub fn finishOutcome(reason: []const u8, latched: ?[]const u8) metrics_mod.Outcome {
    if (latched != null) return .failed;
    if (std.mem.eql(u8, reason, "cancelled")) return .cancelled;
    return .success;
}

/// Outcome of a slot seen by the cleanup drain without `finishSlot` having recorded it, read only
/// from state the inference thread set. `cancelled` is never consulted: `Scheduler.complete` sets it
/// on every completion, normal ones included.
fn cleanupOutcome(slot: anytype) metrics_mod.Outcome {
    if (slot.error_code != null) return .failed;
    if (slot.finished) return finishOutcome(slot.finish_reason, null);
    return .cancelled;
}

/// Count a slot's outcome once. The first path to reach a slot wins.
pub fn recordSlotEnd(metrics: ?*metrics_mod.Metrics, slot: anytype, outcome: metrics_mod.Outcome) void {
    const m = metrics orelse return;
    if (countSlot(m, slot, outcome)) m.generation_tokens_total.add(slot.completion_tokens);
}

/// `recordSlotEnd` short of `generation_tokens_total`; true when it counted a success.
fn countSlot(m: *metrics_mod.Metrics, slot: anytype, outcome: metrics_mod.Outcome) bool {
    if (slot.metrics_recorded) return false;
    slot.metrics_recorded = true;
    return m.recordRequest(
        if (outcome == .cancelled and slot.stop_matched.load(.acquire)) .success else outcome,
        slot.first_token_ns,
        slot.prefill_ns,
        slot.decode_ns,
        slot.prompt_tokens,
        slot.completion_tokens,
        slot.cached_tokens,
        slot.model.id,
    );
}

/// Both writes are `.seq_cst` inside the bracket, as are the sampler's loads: a sample that sees either one also
/// sees the bracket open and is retaken. Saturating: `completion_tokens` can be ahead of a per-tick aggregate.
pub fn moveSlotTokens(metrics: ?*metrics_mod.Metrics, inflight: *std.atomic.Value(u64), slot: anytype, outcome: metrics_mod.Outcome) void {
    if (metrics) |m| m.beginTokenMove();
    defer if (metrics) |m| m.endTokenMove();
    var left = inflight.load(.monotonic);
    while (inflight.cmpxchgWeak(left, left -| slot.completion_tokens, .seq_cst, .monotonic)) |seen| left = seen;
    const m = metrics orelse return;
    if (countSlot(m, slot, outcome)) _ = m.generation_tokens_total.value.fetchAdd(slot.completion_tokens, .seq_cst);
}

/// The cleanup drain's count: a slot refused before its first forward is a rejection, anything
/// `finishSlot` already counted is skipped.
pub fn recordSlotCleanup(metrics: ?*metrics_mod.Metrics, slot: anytype) void {
    const m = metrics orelse return;
    if (slot.metrics_recorded) return;
    if (slot.error_code) |name| if (std.mem.eql(u8, name, "PrefillDoesNotFit")) {
        slot.metrics_recorded = true;
        m.recordRejected();
        return;
    };
    recordSlotEnd(m, slot, cleanupOutcome(slot));
}

/// `finishSlot`'s count. The slot leaves the in-flight aggregate now, not at the tick-exit store: a gauge
/// sample in between would count its tokens twice.
fn recordSlotFinish(metrics: ?*metrics_mod.Metrics, inflight: *std.atomic.Value(u64), slot: anytype, outcome: metrics_mod.Outcome) void {
    if (metrics == null or slot.metrics_recorded) return;
    moveSlotTokens(metrics, inflight, slot, outcome);
}

pub fn finishSlot(sch: *Scheduler, slot: *Slot, reason: []const u8) void {
    finishSlotWithCommit(sch, slot, reason, true);
}

pub fn finishSlotWithCommit(sch: *Scheduler, slot: *Slot, reason: []const u8, commit_cache: bool) void {
    const scope = log.beginRequest(slot.request_id, false);
    defer log.endRequest(scope);
    // Emit the `[spec-stats]` summary (no-op for non-speculative slots).
    // The legacy generate() path logs this itself; scheduler-driven slots
    // finalize here instead.
    if (slot.legacy_gen) |*g| {
        if (!slot.warm) {
            g.logSpecStats();
            // `[qsa-arms]` rides the same seam: the SERVE path finalizes here, so
            // wiring it only beside generate.zig's own logSpecStats() calls (the
            // legacy/CLI path) makes it dead on every served request.
            g.logQsaArms();
        }
        g.persistRoundCost();
        // A request the server served itself is nobody's conversation. Greedy/seeded requests never adopt GPU state.
        if (!slot.warm) plugin_driver.noteSequenceWith(g.xfm, g.ctx.plugin_slot, slot.full_prompt, g.generated_ids.items, !g.sampling.repeats());
        g.keepLadder();
        // The cache commit below snapshots the n-gram history: settle the pipelined step's owed advance first.
        g.xfm.flushDeferredPle(&g.ctx) catch g.xfm.discardDeferredPle(&g.ctx);
    }
    const latched: ?[]const u8 = mlx.peekErrorName();
    if (latched) |name| {
        log.err("[scheduler] finish suppressed: the last forward failed ({s}) but produced a \"{s}\" — failing this request rather than answering 200 with what Metal never wrote\n", .{ name, reason });
    }
    if (slot.completion_tokens <= 2 and !slot.warm) logShortGen(slot, reason);
    settleSlotCache(sch, slot, commit_cache);
    if (slot.ssm_entries) |entries| {
        if (slot.model.transformer) |xfm| xfm.ssmGroupDrop(entries);
    }
    releasePluginSlot(slot);
    if (commit_cache) publishHotCacheResidency(sch);
    // Restore by move: a slot that ended without committing still holds its checkout, and
    // the record now describes bytes that die with `slot.cache`. Above every early return.
    if (slot.prefix_cache) |hc| hc.releaseCheckout(@intFromPtr(slot), reason);
    // SSD flush runs AFTER markFinished so the client never waits on the
    // chunk-append — but everything it needs must be captured BEFORE the
    // broadcast: the conn thread may complete()+free the slot immediately.
    // The prefix cache and stream live on the registry-owned LoadedModel,
    // which outlives the slot (unload also runs on this thread).
    const hc_opt: ?*prefix_cache_mod.HotPrefixCache =
        if (slot.prefix_cache) |p| p else null;
    const stream_opt: ?mlx.mlx_stream =
        if (slot.model.transformer) |x| x.s else null;
    // Record per-request metrics while slot fields are still live (before
    // markFinished broadcasts — the conn thread may complete()+free the slot
    // immediately after). Off the per-token path; a null sink (metrics off) is
    // a single per-request branch. real_ttft = first_token_ns (queue+prefill,
    // captured exactly at prefill completion); recordRequest derives
    // e2e = first_token_ns + decode_ns.
    if (sch.decode_tick) |tick| slot.decode_ns +|= tick.read();
    recordSlotFinish(sch.metrics, &sch.inflight_generated_tokens, slot, finishOutcome(reason, latched));
    publishSlotTerminator(slot, reason, latched);
    if (hc_opt) |hc| {
        if (stream_opt) |s| {
            hc.flushPendingDisk(s);
            // After the flush, so this turn's entry is the MRU one and any entry spilled
            // already has a complete copy to spill into.
            hc.spillIdleEntries(s);
            publishHotCacheResidency(sch);
        }
    }
    // Return this turn's transients to the OS. The per-`CACHE_CLEAR_INTERVAL`
    // clear inside `Generator.advanceStep` can't cover the tail of a turn, and
    // MLX parks freed buffers in a size-keyed pool rather than releasing them —
    // so without this a short turn hands everything it stranded to the next one
    // and the process footprint ratchets across a session (issue #110).
    if (returnsPool(sch, keepsWarmPool(slot.model.transformer))) _ = mlx.mlx_clear_cache();
}

/// Prompt-token ceiling below which a model holding a warm SSM pool skips per-chunk
/// and decode-handover pool clears so short-prompt waves reuse rotating buffers.
pub const SHORT_PREFILL_POOL_KEEP_TOKENS: usize = 4096;

/// Keep the MLX buffer pool warm across turns while an SSM group owns a bounded
/// persistent raise and no media job currently holds a lowered cap.
pub fn keepsWarmPool(xfm: ?*const Transformer) bool {
    const t = xfm orelse return false;
    return t.hasWarmSsmPool() and !pool.isLowered();
}

/// The last finisher returns the pool unless a bounded SSM pool stays warm.
pub fn returnsPool(sch: *Scheduler, warm_ssm_pool: bool) bool {
    return liveDecodingCount(sch) == 0 and !warm_ssm_pool;
}

/// Slot-cleanup drain returns the pool unconditionally unless a warm SSM pool is active,
/// preserving the #110 cancel-cleanup clear for all non-warm-SSM models.
pub fn returnsPoolOnCleanup(warm_ssm_pool: bool) bool {
    return !warm_ssm_pool;
}

/// Decode handover returns the prefill pool unconditionally for models without a warm SSM
/// pool; a warm SSM pool defers only short prompts (`< SHORT_PREFILL_POOL_KEEP_TOKENS`)
/// or handovers while another request is already decoding.
pub fn returnsPoolBeforeDecode(sch: *Scheduler, xfm: ?*const Transformer, prompt_tokens: usize) bool {
    if (!keepsWarmPool(xfm)) return true;
    return prompt_tokens >= SHORT_PREFILL_POOL_KEEP_TOKENS and liveDecodingCount(sch) == 0;
}

/// Per-chunk prefill clear: skipped on batched prefill rows and on short prompts when a
/// bounded SSM pool stays warm so fresh short-prompt waves do not flush the pool.
pub fn clearsPoolAfterPrefillChunk(from_prefill_rows: bool, xfm: *const Transformer, prompt_tokens: usize) bool {
    if (from_prefill_rows) return false;
    return !(keepsWarmPool(xfm) and prompt_tokens < SHORT_PREFILL_POOL_KEEP_TOKENS);
}

// ── tests ──

test "a finish over a latched MLX failure ends the request as an ERROR, never a 200" {
    const Stub = struct {
        finished: ?[]const u8 = null,
        errored: ?[]const u8 = null,
        fn markFinished(self: *@This(), reason: []const u8) void {
            self.finished = reason;
        }
        fn markError(self: *@This(), name: []const u8) void {
            self.errored = name;
        }
    };

    var clean = Stub{};
    publishSlotTerminator(&clean, "stop", null);
    try testing.expectEqualStrings("stop", clean.finished.?);
    try testing.expect(clean.errored == null);

    // Latched: no "stop" is published at all.
    var poisoned = Stub{};
    publishSlotTerminator(&poisoned, "stop", "OutOfMemory");
    try testing.expect(poisoned.finished == null);
    try testing.expectEqualStrings("OutOfMemory", poisoned.errored.?);
    try testing.expect(Slot.errorNameIsMemory(poisoned.errored.?));

    var shape = Stub{};
    publishSlotTerminator(&shape, "length", "MlxFailure");
    try testing.expect(shape.finished == null);
    try testing.expectEqualStrings("MlxFailure", shape.errored.?);
    try testing.expect(!Slot.errorNameIsMemory(shape.errored.?));
}

const OutcomeStub = struct {
    finished: bool = false,
    error_code: ?[]const u8 = null,
    finish_reason: []const u8 = "",
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stop_matched: std.atomic.Value(bool) = .init(false),
    metrics_recorded: bool = false,
    first_token_ns: u64 = 5_000_000,
    prefill_ns: u64 = 4_000_000,
    decode_ns: u64 = 20_000_000,
    prompt_tokens: u32 = 100,
    completion_tokens: u32 = 10,
    cached_tokens: u32 = 0,
    model: struct { id: []const u8 } = .{ .id = "org/m" },

    /// `finishSlot` on the inference thread: records, then publishes the terminator.
    fn finish(self: *OutcomeStub, m: ?*metrics_mod.Metrics, reason: []const u8) void {
        recordSlotEnd(m, self, finishOutcome(reason, null));
        self.finished = true;
        self.finish_reason = reason;
    }
    /// `Slot.markError` mid-decode: no finishSlot follows.
    fn fail(self: *OutcomeStub, name: []const u8) void {
        if (self.error_code != null or self.finished) return;
        self.error_code = name;
    }
    /// The connection thread's `Scheduler.complete`: sets `cancelled` on EVERY completion.
    fn complete(self: *OutcomeStub) void {
        self.cancelled.store(true, .release);
    }
};

fn expectOutcomes(m: *const metrics_mod.Metrics, success: u64, cancelled: u64, failed: u64, rejected: u64) !void {
    try testing.expectEqual(success, m.requests_success_total.load());
    try testing.expectEqual(cancelled, m.requests_cancelled_total.load());
    try testing.expectEqual(failed, m.requests_failed_total.load());
    try testing.expectEqual(rejected, m.requests_rejected_total.load());
}

test "outcome row 1: a disconnect while the request waits in pending counts cancelled once" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.complete();
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
}

test "outcome row 2: a disconnect during prefill is counted once, not again by the drain" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.complete();
    s.finish(&m, "cancelled");
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
}

test "outcome row 3: a disconnect during decode never reaches finishSlot and the drain counts it" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.completion_tokens = 7;
    s.complete();
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 1, 0, 0);
    // A cancelled request never feeds the success histograms.
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "outcome row 4: a normal completion is success once even though complete() sets cancelled" {
    var m = metrics_mod.Metrics.init();
    for ([_][]const u8{ "stop", "length" }) |reason| {
        var s = OutcomeStub{};
        s.finish(&m, reason);
        s.complete();
        recordSlotCleanup(&m, &s);
    }
    try expectOutcomes(&m, 2, 0, 0, 0);
    try testing.expectEqual(@as(u64, 20), m.generation_tokens_total.load());
}

test "outcome row 5: a mid-decode generation error counts failed and leaves the histograms alone" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("MlxFailure");
    s.complete();
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 1, 0);
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.e2e_latency_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "outcome row 5b: a finish over a latched MLX failure counts failed, not success" {
    try testing.expectEqual(metrics_mod.Outcome.failed, finishOutcome("stop", "OutOfMemory"));
    try testing.expectEqual(metrics_mod.Outcome.success, finishOutcome("stop", null));
    try testing.expectEqual(metrics_mod.Outcome.cancelled, finishOutcome("cancelled", null));
}

test "outcome row 6: an error followed by a client disconnect is one failure, never two outcomes" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("MlxFailure");
    recordSlotCleanup(&m, &s);
    s.complete();
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 1, 0);
}

test "outcome row 7: a slot refused before its first forward is a rejection, not a failure" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{};
    s.fail("PrefillDoesNotFit");
    s.complete();
    recordSlotCleanup(&m, &s);
    try expectOutcomes(&m, 0, 0, 0, 1);
}

// Bar: a request cancelled because its reply ends at a stop string is a completed one.
test "outcome row 8: a cancel at a matched stop string counts success" {
    var m = metrics_mod.Metrics.init();
    var s = OutcomeStub{ .stop_matched = .init(true) };
    s.finish(&m, "cancelled");
    try expectOutcomes(&m, 1, 0, 0, 0);
}

test "outcome row 9: metrics off does no work and leaves the slot untouched" {
    var s = OutcomeStub{};
    s.complete();
    recordSlotCleanup(null, &s);
    s.finish(null, "stop");
    try testing.expect(!s.metrics_recorded);
}

test "a finish moves its tokens from the in-flight aggregate to the counter, so live counts them once" {
    var m = metrics_mod.Metrics.init();
    // The last tick exit published this slot's 10 tokens beside another slot's 5.
    var inflight = std.atomic.Value(u64).init(15);
    var s = OutcomeStub{};
    recordSlotFinish(&m, &inflight, &s, .success);
    try testing.expectEqual(@as(u64, 15), metrics_mod.liveGenerationTokens(&m, &.{&inflight}));

    var ahead = OutcomeStub{};
    ahead.completion_tokens = 7;
    recordSlotFinish(&m, &inflight, &ahead, .success);
    try testing.expectEqual(@as(u64, 0), inflight.load(.monotonic));

    inflight.store(3, .monotonic);
    recordSlotFinish(&m, &inflight, &s, .success);
    try testing.expectEqual(@as(u64, 3), inflight.load(.monotonic));
}

test "a gauge sample taken while another thread finishes slots counts each slot's tokens exactly once" {
    const slots = 20_000;
    const tokens = 3;
    var m = metrics_mod.Metrics.init();
    var inflight = std.atomic.Value(u64).init(slots * tokens);
    var finished = std.atomic.Value(bool).init(false);
    const Finisher = struct {
        fn run(metrics: *metrics_mod.Metrics, agg: *std.atomic.Value(u64), done: *std.atomic.Value(bool)) void {
            for (0..slots) |_| {
                var s = OutcomeStub{ .completion_tokens = tokens };
                moveSlotTokens(metrics, agg, &s, .success);
            }
            done.store(true, .release);
        }
    };
    const t = try std.Thread.spawn(.{}, Finisher.run, .{ &m, &inflight, &finished });
    var off: u64 = 0;
    while (!finished.load(.acquire)) {
        if (metrics_mod.liveGenerationTokens(&m, &.{&inflight}) != slots * tokens) off += 1;
    }
    t.join();
    try testing.expectEqual(@as(u64, 0), off);
    try testing.expectEqual(@as(u64, slots * tokens), m.generation_tokens_total.load());
}

test "[short-gen] carries both token counts, the ids and what they decode to" {
    // Bar: the line carries emitted vs realized and survives quotes, newlines and a 300-byte answer.
    var buf: [1024]u8 = undefined;
    const ids = [_]u32{ 151645, 17 };
    try testing.expectEqualStrings(
        "[short-gen] reason=stop emitted=0 realized=2 ids=[151645,17] bytes=\"hi\" path=mtp",
        formatShortGen(&buf, "stop", 0, &ids, "hi", "mtp"),
    );

    const esc = formatShortGen(&buf, "length", 2, &.{}, "a\"b\nc", "serial");
    try testing.expectEqualStrings(
        "[short-gen] reason=length emitted=2 realized=0 ids=[] bytes=\"a\\\"b\\nc\" path=serial",
        esc,
    );

    var long: [300]u8 = undefined;
    @memset(&long, 'x');
    const capped = formatShortGen(&buf, "stop", 1, &.{}, &long, "pld");
    try testing.expectEqual(@as(usize, SHORT_GEN_TEXT_CAP), std.mem.count(u8, capped, "x"));
}

test "a finish returns the pool only once nobody else decodes" {
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    defer sch.decoding.deinit(testing.allocator);
    var slots: [2]Slot = undefined;
    for (&slots) |*s| {
        s.cancelled = .init(false);
        s.finished = false;
        s.error_code = null;
        try sch.decoding.append(testing.allocator, s);
    }
    slots[0].finished = true;
    try testing.expect(!returnsPool(&sch, false));
    slots[1].finished = true;
    try testing.expect(returnsPool(&sch, false));
    try testing.expect(!returnsPool(&sch, true));
}

test "warm SSM pool keeps short prefill chunks warm and yields to lowered media caps" {
    var cur: usize = 0;
    _ = mlx.mlx_set_cache_limit(&cur, 0);
    var tmp: usize = 0;
    _ = mlx.mlx_set_cache_limit(&tmp, cur);
    defer {
        var t: usize = 0;
        _ = mlx.mlx_set_cache_limit(&t, cur);
    }
    var xfm: Transformer = undefined;
    xfm.plugin = null;
    xfm.ssm_group = .{ .pool_cap_held = true };

    try testing.expect(keepsWarmPool(&xfm));
    try testing.expect(!returnsPoolOnCleanup(true));
    try testing.expect(!clearsPoolAfterPrefillChunk(false, &xfm, 256));
    try testing.expect(clearsPoolAfterPrefillChunk(false, &xfm, SHORT_PREFILL_POOL_KEEP_TOKENS));
    try testing.expect(!clearsPoolAfterPrefillChunk(true, &xfm, 8192));

    // Models without a warm SSM pool keep the unconditional #110 guards on cleanup, handover, and chunks.
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    defer sch.decoding.deinit(testing.allocator);
    var live_slot: Slot = undefined;
    live_slot.cancelled = .init(false);
    live_slot.finished = false;
    live_slot.error_code = null;
    try sch.decoding.append(testing.allocator, &live_slot);

    var plain_xfm: Transformer = undefined;
    plain_xfm.plugin = null;
    plain_xfm.ssm_group = .{ .pool_cap_held = false };
    try testing.expect(returnsPoolOnCleanup(false));
    try testing.expect(returnsPoolBeforeDecode(&sch, &plain_xfm, 256));
    try testing.expect(clearsPoolAfterPrefillChunk(false, &plain_xfm, 256));
    // Warm SSM pool defers handover for short prompts or with live company.
    try testing.expect(!returnsPoolBeforeDecode(&sch, &xfm, 256));
    try testing.expect(!returnsPoolBeforeDecode(&sch, &xfm, SHORT_PREFILL_POOL_KEEP_TOKENS));
    live_slot.finished = true;
    try testing.expect(!returnsPoolBeforeDecode(&sch, &xfm, 256));
    try testing.expect(returnsPoolBeforeDecode(&sch, &xfm, SHORT_PREFILL_POOL_KEEP_TOKENS));

    var set_prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&set_prev, 8 << 30);
    const media = pool.Cap.lower(2 << 30);
    defer media.restore();
    try testing.expect(!keepsWarmPool(&xfm));
    try testing.expect(returnsPoolBeforeDecode(&sch, &xfm, 256));
    try testing.expect(clearsPoolAfterPrefillChunk(false, &xfm, 256));
}

test "releasePluginSlot gates on module decode state or a native drafter, never plain release_slot plugins" {
    const abi = @import("../../abi/plugin.zig");
    const plugin_config = @import("plugin/config.zig");
    var nd: abi.NativeDrafter = undefined;
    const plain_spec: abi.SpecHooks = .{};
    const drafter_spec: abi.SpecHooks = .{ .native_drafter = &nd };
    var tbl: abi.ModelTable = undefined;
    tbl.spec = &plain_spec;
    var bind: plugin_config.Binding = .{ .table = &tbl };
    var bound: plugin_driver.Bound = .{ .table = &tbl, .model = undefined };
    var xfm: Transformer = undefined;
    xfm.config = .{};
    xfm.plugin = null;
    try testing.expect(!releasesPluginSlotAtFinish(&xfm));
    xfm.config.plugin = &bind;
    xfm.plugin = &bound;
    try testing.expect(!releasesPluginSlotAtFinish(&xfm));
    bind.parsed.caps.owns_decode_state = true;
    try testing.expect(releasesPluginSlotAtFinish(&xfm));
    bind.parsed.caps.owns_decode_state = false;
    tbl.spec = &drafter_spec;
    try testing.expect(releasesPluginSlotAtFinish(&xfm));
}
