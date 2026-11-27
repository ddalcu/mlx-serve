//! AdmissionBill; prefillAdmissionBill, verdict/log, the scheduler hooks, admitPrompt

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const generate_mod = @import("../generate.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const log = @import("../../../sdk/util/log.zig");
const scheduler_mod = @import("../scheduler.zig");
const model_registry_mod = @import("../../../host/registry/registry.zig");
const http_server = @import("../../../host/http/server.zig");

const configuredKvQuantFor = @import("../../../host/http/server.zig").configuredKvQuantFor;
const currentGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").currentGpuMemoryCeiling;
const explicitPrefillChunk = @import("prefill_chunk.zig").explicitPrefillChunk;
const qsaScoreFusedOffGuard = @import("bills_test.zig").qsaScoreFusedOffGuard;
const WarmPrefix = @import("bills.zig").WarmPrefix;
const Spec = @import("bills.zig").Spec;
const prefillNeededAtChunk = @import("prefill_chunk.zig").prefillNeededAtChunk;
const perRequestPrefillChunkEnabled = @import("prefill_chunk.zig").perRequestPrefillChunkEnabled;
const chooseRequestPrefillChunk = @import("prefill_chunk.zig").chooseRequestPrefillChunk;
const requestPrefillChunkNow = @import("prefill_chunk.zig").requestPrefillChunkNow;
const adaptivePrefillWidthNow = @import("prefill_chunk.zig").adaptivePrefillWidthNow;
const adaptivePrefillWidenStillFits = @import("prefill_chunk.zig").adaptivePrefillWidenStillFits;
const adaptivePrefillChunkEnabled = @import("prefill_chunk.zig").adaptivePrefillChunkEnabled;
const clearResolvedPrefixCacheMem = @import("hot_cache_plan.zig").clearResolvedPrefixCacheMem;
const qwen4ExpOomConfig = @import("bills_test.zig").qwen4ExpOomConfig;

/// The admission bill and the headroom it is compared against, so the connection thread's
/// guard and the inference thread's evict-or-refuse decision cannot compute them differently.
pub const AdmissionBill = @import("../../../abi/engine.zig").Bill;

pub fn prefillAdmissionBill(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_override: ?transformer_mod.KVQuantConfig, prompt_tokens: ?[]const u32, warm: WarmPrefix) AdmissionBill {
    // An unknown architecture skips the estimate; a priced one is priced whatever its shell says.
    if (config.num_attention_heads == 0 and !config.pricesRequest()) return .{ .needed = 0, .available = std.math.maxInt(u64) };
    const seq: u64 = @intCast(prompt_len);

    const kv_cfg: transformer_mod.KVQuantConfig = kv_override orelse configuredKvQuantFor(config);
    const kv_bits: u64 = if (kv_cfg.scheme == .off) 16 else kv_cfg.bits;
    // Available = the lesser of Metal's static working-set max and what is physically reachable
    // now (#64). Read before the width is chosen: on a per-request arch the width is a function of it.
    // The reserve's `aloneRoom` once it has read memory (D13): the room a request can have alone, the hot cache's
    // credit and the entries live records share already in it, so no eviction credit is added below. Before its first
    // reading (the first request after boot) the live ceiling stands in.
    const alone = @import("reserve_live.zig").aloneRoomNow();
    const available: u64 = alone orelse blk: {
        var active_mem: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_mem);
        const total_limit: u64 = currentGpuMemoryCeiling(config, active_mem);
        break :blk if (total_limit > active_mem) total_limit - active_mem else 0;
    };

    // A vision prefill chunks like text since issue #197 (the splice resumes its row index across
    // chunks). The width comes from `chooseRequestPrefillChunk`, the same rule the scheduler pins
    // with. An ungated arch (or an explicit `--prefill-chunk`) gets the load-time pin.
    const chosen: u32 = chooseRequestPrefillChunk(
        config,
        seq,
        max_tokens,
        kv_bits,
        available,
        config.pinned_prefill_chunk,
        explicitPrefillChunk(),
        warm,
    );
    const chunk: u64 = @intCast(@import("../generate/prefill_chunk.zig").servedPrefillChunk(config, prompt_len, chosen));
    // RAM hot-cache restores rebind MLX array handles by refcount; they do not
    // allocate another copy of the cached buffers. `active_mem` above already
    // includes the resident entry, while `prefillMemoryNeeded` bills the full
    // destination KV capacity that may be allocated when the restored cache
    // grows. Adding the resident entry here again would invent a third copy
    // and reject long warm prompts (and even cache misses) spuriously.
    const needed: u64 = prefillNeededAtChunk(config, seq, max_tokens, kv_bits, chunk, warm);
    // Published number, never the pointer: `hot_prefix_cache` is inference-thread state, freed
    // on every model switch. Stale by at most one entry, which is all a hint has to be.
    const evictable: u64 = if (alone != null) 0 else if (http_server.launch().global_scheduler) |sch|
        sch.resident_hot_cache_bytes.load(.monotonic)
    else
        0;
    // Prompt-aware when the caller has the ids: an entry this prompt could not restore from is
    // genuinely evictable. Still a published snapshot, never the cache pointer.
    const reclaimable: u64 = if (alone != null) 0 else if (http_server.launch().global_scheduler) |sch|
        if (prompt_tokens) |toks|
            scheduler_mod.reclaimableHotCacheBytesFor(sch, toks)
        else
            sch.reclaimable_hot_cache_bytes.load(.monotonic)
    else
        0;
    return .{ .needed = needed, .available = available, .evictable = evictable, .reclaimable = reclaimable, .chunk = chunk };
}

/// Bytes of the resident hot cache this prompt pins: residency less what an eviction can prove
/// it will return. Non-zero means an entry this prompt would restore from is holding memory
/// that neither goes back nor has to be allocated again; the connection thread cannot price
/// how much, so it defers to the inference thread's `WarmPrefix` bill.
pub fn pinnedResidentBytes(bill: AdmissionBill) u64 {
    return bill.evictable -| bill.evictionCredit();
}

/// What the admission guard decided, from one bill so the log line and the arm agree: fits
/// outright, fits once the hot cache gives back what it provably can, or does not fit.
pub const AdmissionVerdict = enum {
    admit,
    evict,
    refuse,

    pub fn name(self: AdmissionVerdict) []const u8 {
        return switch (self) {
            .admit => "admit",
            .evict => "evict",
            .refuse => "refuse",
        };
    }
};

pub fn admissionVerdict(bill: AdmissionBill) AdmissionVerdict {
    if (bill.fits()) return .admit;
    if (bill.fitsAfterEviction()) return .evict;
    return .refuse;
}

/// The generation of `markReadyLocked` the last info-level admission line was emitted for.
var admission_logged_generation = std.atomic.Value(u64).init(std.math.maxInt(u64));

/// Has a model become resident since the last time this returned true? Consuming, so N racing connection threads produce one line.
fn firstRequestAfterLoad() bool {
    const gen = model_registry_mod.generations().load.load(.monotonic);
    const last = admission_logged_generation.load(.monotonic);
    if (gen == last) return false;
    return admission_logged_generation.cmpxchgStrong(last, gen, .monotonic, .monotonic) == null;
}

/// The level one admission line is emitted at: info on the first request after a load and
/// whenever the bill is within 10% of what is available; debug otherwise.
pub fn admissionLogLevel(needed: u64, available: u64, first_after_load: bool) log.Level {
    if (first_after_load) return .info;
    // `needed > 0.9 * available` without floating point or overflow.
    if (needed *| 10 > available *| 9) return .info;
    return .debug;
}

/// One line per request at the admission decision, on admitted requests too. Every field comes
/// off the same `bill` the arms act on. The level check runs first.
fn logAdmissionDecision(bill: AdmissionBill) void {
    // `info` is the loudest level this line is emitted at, and `firstRequestAfterLoad` consumes its token.
    if (!log.enabled(.info)) return;
    const level = admissionLogLevel(bill.needed, bill.available, firstRequestAfterLoad());
    if (!log.enabled(level)) return;
    const mb = 1024 * 1024;
    log.atLevel(level, "[admission] needed={d} MB available={d} MB reclaimable={d} MB width={d} verdict={s}\n", .{
        bill.needed / mb,
        bill.available / mb,
        bill.evictionCredit() / mb,
        bill.chunk,
        admissionVerdict(bill).name(),
    });
}

/// The inference thread's one check prices a slot through this (`scheduler.prefill_admission_terms`): a priced model's
/// cold price in the reserve's classes, an unpriced model's estimate in its classes (`unpricedEstimate`: the kept part
/// estimated, the prompt's working set ending at decode start, a verify copy in the decode class), at the width the
/// engine runs for this prompt (the load-time pin is only its ceiling).
pub fn prefillTermsNow(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: transformer_mod.KVQuantConfig, spec: Spec) scheduler_mod.AdmitTerms {
    const price = @import("price.zig");
    return prefillTermsAt(config, prompt_len, max_tokens, kv_cfg, spec, price.promptChunkAt(config, prompt_len));
}

/// `prefillTermsNow` at prompt width `chunk` (the width the forward runs, through `servedPrefillChunk`).
pub fn prefillTermsAt(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: transformer_mod.KVQuantConfig, spec: Spec, chunk: u32) scheduler_mod.AdmitTerms {
    const price = @import("price.zig");
    const kv_bits = price.kvBitsOf(kv_cfg);
    if (config.pricesRequest()) {
        var in = price.priceInputs(config, .{ .seq = prompt_len, .max_tokens = max_tokens, .kv_bits = kv_bits, .chunk = chunk, .warm = .{ .mtp_on = spec.mtp, .verify_snapshot = spec.verify_snapshot } });
        in.spec = spec;
        return .{ .terms = @import("reserve_live.zig").termsOf(price.requestPrice(config, in)), .chunk = chunk };
    }
    const est = @import("prefill_chunk.zig").unpricedEstimate(config, prompt_len, max_tokens, kv_bits, chunk, .{ .mtp_on = spec.mtp, .verify_snapshot = spec.verify_snapshot });
    return .{ .terms = est.terms(), .chunk = chunk };
}

/// The one width function the inference thread's check walks (`scheduler.prefill_admission_ladder`): the terms at the
/// width the engine runs for this prompt (the pin as ceiling), then at every narrower rung of the ladder the forward
/// would run, widest first, down to the floor; the check starts the widest that fits (`steps.pickWidth`). An explicit
/// `--prefill-chunk` is the one width. Returns how many it wrote to `out`.
pub fn prefillTermsLadder(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: transformer_mod.KVQuantConfig, spec: Spec, out: []scheduler_mod.AdmitTerms) usize {
    if (out.len == 0) return 0;
    out[0] = prefillTermsNow(config, prompt_len, max_tokens, kv_cfg, spec);
    var n: usize = 1;
    if (explicitPrefillChunk() > 0) return n;
    const served = @import("../generate/prefill_chunk.zig").servedPrefillChunk;
    for (@import("prefill_chunk.zig").PREFILL_CHUNK_LADDER) |rung| {
        if (n == out.len) break;
        const w: u32 = @intCast(served(config, prompt_len, rung));
        if (w == 0 or w >= out[n - 1].chunk) continue;
        out[n] = prefillTermsAt(config, prompt_len, max_tokens, kv_cfg, spec, w);
        n += 1;
    }
    return n;
}

/// The inference thread's refusal, quoting the numbers it compared; returns {needed, available} for the client.
pub fn logPrefillRefusal(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_cfg: transformer_mod.KVQuantConfig, warm_matched: u64, warm_capacity: u64, warm_will_donate: bool, spec: Spec) [2]u64 {
    // The same warm inputs the probe was refused on, the checkout decision included.
    const bill = prefillAdmissionBill(config, prompt_len, max_tokens, kv_cfg, null, .{
        .matched_tokens = warm_matched,
        .capacity_tokens = warm_capacity,
        .will_donate = warm_will_donate,
        .mtp_on = spec.mtp,
        .verify_snapshot = spec.verify_snapshot,
    });
    const mb = 1024 * 1024;
    // "Narrowest width tried" is only true where the ladder was walked.
    const width_note: []const u8 = if (perRequestPrefillChunkEnabled(config)) "the narrowest width tried" else "the pinned width";
    // The comparison first (`fitsAfterEviction` spelled out), then the residency as context, with
    // the part eviction cannot take named.
    log.warn("  prompt {d} tokens needs ~{d}MB at prefill chunk {d} ({s}), ~{d}MB available + ~{d}MB the hot cache can give back (~{d}MB resident, ~{d}MB of it pinned by this request's own prefix) — refused before prefill\n", .{
        prompt_len,
        bill.needed / mb,
        bill.chunk,
        width_note,
        bill.available / mb,
        bill.evictionCredit() / mb,
        bill.evictable / mb,
        pinnedResidentBytes(bill) / mb,
    });
    return .{ bill.needed, bill.available };
}

/// The scheduler's admission and prefill-width hooks, live while the server runs (`on`); unit tests leave them null.
pub fn installSchedulerHooks(on: bool) void {
    scheduler_mod.prefill_admission_terms = if (on) &prefillTermsNow else null;
    scheduler_mod.prefill_admission_ladder = if (on) &prefillTermsLadder else null;
    scheduler_mod.prefill_request_chunk = if (on) &requestPrefillChunkNow else null;
    // The published budget is per model; retire it whenever the scheduler drops the cache.
    scheduler_mod.hot_cache_budget_invalidate = if (on) &clearResolvedPrefixCacheMem else null;
    scheduler_mod.prefill_admission_refused_log = if (on) &logPrefillRefusal else null;
    // Asked by the prefill loop: the width of the next chunk, re-priced at every boundary.
    scheduler_mod.prefill_chunk_adapt = if (on) &adaptivePrefillWidthNow else null;
    scheduler_mod.prefill_chunk_widen_ok = if (on) &adaptivePrefillWidenStillFits else null;
    // Whether the hook above can move anything for a given model (process-wide, so presence is not a gate).
    scheduler_mod.prefill_chunk_adaptive_enabled = if (on) &adaptivePrefillChunkEnabled else null;
}

/// The connection thread's guard (D7): true admits, false refuses with `out` holding what it compared. It asks the
/// reserve one question, by a reading taken now: does the prompt's claim fit even alone, with every record ended and
/// every hot-cache entry, pending flush and idle model given back? It frees nothing itself: the give-back (idle models
/// included) is the inference thread's, at the claim's check, least recently used first (A06, A30, LJ24). The claim is
/// the cold price, as the inference thread prices a prompt before its restore; a warm turn's checked-out rows are
/// part of what the alone room already gives back.
pub fn admitPrompt(config: *const model_mod.ModelConfig, keep: []const u8, prompt_ids: []const u32, max_tokens: u32, kv_override: ?transformer_mod.KVQuantConfig, switches: @import("bills.zig").SpecSwitches, media_bytes: u64, out: *AdmissionBill) bool {
    _ = keep;
    // The same spec path the inference thread prices, from the model's facts and the request's switches.
    const spec = @import("../spec/wiring.zig").specPath(config.spec_facts, switches);
    const prompt_len: usize = prompt_ids.len;
    if (config.num_attention_heads == 0 and !config.pricesRequest()) return true; // unknown architecture, skip check
    var bill = prefillAdmissionBill(config, prompt_len, max_tokens, kv_override, prompt_ids, .{ .mtp_on = spec.mtp, .verify_snapshot = spec.verify_snapshot });
    // The request's media rows are one more tensor the prefill allocates.
    bill.needed += media_bytes;
    const sch = http_server.launch().global_scheduler orelse return verdictOnBill(bill, prompt_len, out);
    const kv_cfg: transformer_mod.KVQuantConfig = kv_override orelse configuredKvQuantFor(config);
    var terms = prefillTermsNow(config, prompt_len, max_tokens, kv_cfg, spec).terms;
    terms.prompt +|= media_bytes;
    const answer = @import("models.zig").fitsAloneFresh(sch, terms) orelse return verdictOnBill(bill, prompt_len, out);
    bill.needed = answer.need;
    bill.available = answer.alone;
    bill.evictable = 0;
    bill.reclaimable = 0;
    logAdmissionDecision(bill);
    if (answer.fits) return true;
    log.warn("  prompt {d} tokens needs ~{d}MB at prefill chunk {d}, ~{d}MB even with every other request ended and every cache entry and idle model given back — rejecting\n", .{ prompt_len, bill.needed >> 20, bill.chunk, bill.available >> 20 });
    out.* = bill;
    return false;
}

/// Before the reserve exists (no scheduler yet): the bill against the live ceiling, as it stands.
fn verdictOnBill(bill: AdmissionBill, prompt_len: usize, out: *AdmissionBill) bool {
    logAdmissionDecision(bill);
    if (bill.fitsAfterEviction()) return true;
    log.warn("  prompt {d} tokens needs ~{d}MB at prefill chunk {d}, ~{d}MB available — rejecting\n", .{ prompt_len, bill.needed >> 20, bill.chunk, bill.available >> 20 });
    out.* = bill;
    return false;
}

// ── tests ──

test "a refusal names the credit it COMPARED, never the residency it cannot take" {
    const t = std.testing;
    const mb: u64 = 1024 * 1024;

    // The live shape: the whole residency is the checked-out entry.
    const pinned_only = AdmissionBill{
        .needed = 13_664 * mb,
        .available = 13_374 * mb,
        .evictable = 7_802 * mb,
        .reclaimable = 0,
        .chunk = 512,
    };
    try t.expectEqual(@as(u64, 0), pinned_only.evictionCredit());
    try t.expectEqual(7_802 * mb, pinnedResidentBytes(pinned_only));
    try t.expect(!pinned_only.fits());
    try t.expect(!pinned_only.fitsAfterEviction());
    try t.expectEqual(
        pinned_only.needed <= pinned_only.available +| pinned_only.evictionCredit(),
        pinned_only.fitsAfterEviction(),
    );

    // The same residency, genuinely reclaimable: the credit is real and the request is admitted to evict.
    var reclaimable = pinned_only;
    reclaimable.reclaimable = 7_802 * mb;
    try t.expectEqual(7_802 * mb, reclaimable.evictionCredit());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(reclaimable));
    try t.expect(reclaimable.fitsAfterEviction());
}

test "the guard credits only PROVABLY reclaimable cache bytes, never the entry a restore will pin" {
    const t = std.testing;
    // The guard admitted on `available + evictable >= needed`, but the evictable 1,564 MB was
    // the one entry this prompt then restored from; the provable credit is residency minus the largest entry.
    const MB: u64 = 1024 * 1024;
    var bill = AdmissionBill{ .needed = 37_394 * MB, .available = 37_130 * MB, .evictable = 1_564 * MB, .reclaimable = 0 };
    try t.expect(!bill.fits());
    try t.expect(!bill.fitsAfterEviction()); // it DID, before this fix
    bill.reclaimable = 1_564 * MB;
    try t.expect(bill.fitsAfterEviction());
}

test "the admission probe bills the request's OWN kv-quant and chunking, not the process defaults" {
    const qsa_fused_off = qsaScoreFusedOffGuard();
    defer qsa_fused_off.deinit();
    // The probe used to hardcode `kv_override = null`, pricing a `kv_quant: 4` request at fp16 on the inference thread.
    const t = std.testing;
    const cfg = qwen4ExpOomConfig();
    const seq: usize = 200_000;
    const q4 = transformer_mod.KVQuantConfig.affine(4);
    const q8 = transformer_mod.KVQuantConfig.affine(8);
    const bill4 = prefillAdmissionBill(&cfg, seq, 2048, q4, null, .{});
    const bill8 = prefillAdmissionBill(&cfg, seq, 2048, q8, null, .{});
    const bill16 = prefillAdmissionBill(&cfg, seq, 2048, transformer_mod.KVQuantConfig.dense, null, .{});
    try t.expect(bill4.needed < bill8.needed);
    try t.expect(bill8.needed < bill16.needed);
}

test "pinnedResidentBytes names the entry a restore would share, and only that" {
    const t = std.testing;
    // Residency the eviction pass cannot return: the connection thread's one signal that this prompt is warm.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 0, .reclaimable = 0 }));
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 4096, .reclaimable = 4096 }));
    // The live 768k reading: 24,826 MB resident, 10,294 MB reclaimable.
    const mb: u64 = 1024 * 1024;
    try t.expectEqual(@as(u64, 14_532 * mb), pinnedResidentBytes(.{ .evictable = 24_826 * mb, .reclaimable = 10_294 * mb }));
    // Saturating: the two numbers are published from different sites.
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(.{ .evictable = 1, .reclaimable = 2 }));
}

test "prefillAdmissionBill: both admit arms are driven by the two credits" {
    const t = std.testing;
    const MB: u64 = 1024 * 1024;

    const evict = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 15 * MB };
    try t.expect(!evict.fits());
    try t.expect(evict.fitsAfterEviction());
    try t.expectEqual(AdmissionVerdict.evict, admissionVerdict(evict));

    const deferral = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB, .evictable = 15 * MB, .reclaimable = 0 };
    try t.expect(!deferral.fitsAfterEviction());
    try t.expect(pinnedResidentBytes(deferral) > 0); // warm deferral

    // An empty cache carries neither credit, and both arms go dead.
    const empty = AdmissionBill{ .needed = 30 * MB, .available = 20 * MB };
    try t.expectEqual(empty.fits(), empty.fitsAfterEviction());
    try t.expectEqual(@as(u64, 0), pinnedResidentBytes(empty));
    try t.expectEqual(AdmissionVerdict.refuse, admissionVerdict(empty));
    // A bill that fits still admits on both arms.
    const roomy = AdmissionBill{ .needed = 10 * MB, .available = 20 * MB };
    try t.expectEqual(AdmissionVerdict.admit, admissionVerdict(roomy));
}
