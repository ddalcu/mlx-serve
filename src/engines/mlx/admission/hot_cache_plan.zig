//! prefix-cache and SSM checkpoint settings; hot-cache plan, SSD-first budgets, prefixCacheMemForLoad

const std = @import("std");
const system = @import("../../../sdk/util/system.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const log = @import("../../../sdk/util/log.zig");
const shared = @import("../../../sdk/util/shared.zig");
const prefix_cache_mod = @import("../cache/prefix_cache.zig");
const scheduler_mod = @import("../../../host/gpu_thread/scheduler.zig");
const testing = std.testing;
const http_server = @import("../../../host/http/server.zig");

const manualServed = @import("context.zig").manualServed;
const recordedContext = @import("context.zig").recordedContext;
const autoContextFrom = @import("context.zig").autoContextFrom;
const getEffectiveContextLength = @import("context.zig").getEffectiveContextLength;
const staticGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").staticGpuMemoryCeiling;
const currentGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").currentGpuMemoryCeiling;
const idleCacheGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").idleCacheGpuMemoryCeiling;
const safeContextForBudget = @import("context.zig").safeContextForBudget;
const defaultKvBits = @import("bills.zig").defaultKvBits;
const prefillTransientReserve = @import("bills.zig").prefillTransientReserve;
const PREFILL_CHUNK_LADDER = @import("prefill_chunk.zig").PREFILL_CHUNK_LADDER;
const explicitPrefillChunk = @import("prefill_chunk.zig").explicitPrefillChunk;
const billedPrefillChunk = @import("prefill_chunk.zig").billedPrefillChunk;
const sizerCtxKvBytes = @import("prefill_chunk.zig").sizerCtxKvBytes;
const pinPrefillChunk = @import("prefill_chunk.zig").pinPrefillChunk;
const longCtxTestConfig = @import("bills_test.zig").longCtxTestConfig;
const qwen4DeployedTestConfig = @import("bills_test.zig").qwen4DeployedTestConfig;
const glm5TestConfig = @import("bills_test.zig").glm5TestConfig;
const ctxSizingCacheReserve = @import("context.zig").ctxSizingCacheReserve;
const slotFixedKvBytes = @import("bills.zig").slotFixedKvBytes;
const kvBytesPerTokenAtBits = @import("bills.zig").kvBytesPerTokenAtBits;
const statePerTokenBilled = @import("bills.zig").statePerTokenBilled;
const retainedSsmCheckpointBytes = @import("bills.zig").retainedSsmCheckpointBytes;
const sessionBytesPerToken = @import("bills.zig").sessionBytesPerToken;
const perRequestPrefillChunkEnabled = @import("prefill_chunk.zig").perRequestPrefillChunkEnabled;
const streamedHotCacheCapped = @import("glm5_bill.zig").streamedHotCacheCapped;
const GLM5_HOT_CACHE_BYTES = @import("glm5_bill.zig").GLM5_HOT_CACHE_BYTES;

const PREFIX_CACHE_MEM_DEFAULT = http_server.PREFIX_CACHE_MEM_DEFAULT;

/// The hot-cache ask when nobody named one: one session at the working context, never under
/// 2 GB. Below one session the cache keeps only a prefix of the longest conversations, the
/// ones whose reuse saves the most prefill. Any other ask (an operator's, an embedder's) stands.
/// Bytes one cached session at `ctx_tokens` holds: its KV and state, plus the SSM checkpoints
/// a cold prefill of that length retains, which the commit path bills to the entry.
pub fn oneSessionEntryBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ctx_tokens: u64, chunk: u64) u64 {
    return sessionBytesPerToken(config, kv_bits) *| ctx_tokens +| slotFixedKvBytes(config, kv_bits, chunk) +|
        retainedSsmCheckpointBytes(config, ctx_tokens, 0, chunk);
}

pub fn defaultPrefixCacheAsk(requested: u64, explicit: bool, session_kv: u64) u64 {
    if (explicit or requested != PREFIX_CACHE_MEM_DEFAULT) return requested;
    return @max(requested, session_kv);
}

/// What the hot cache was actually given for the loaded model, after `clampedPrefixCacheMem`.
/// Every post-load reserve reads it through `resolvedPrefixCacheMem()`. Atomic: written on the
/// inference thread, read from connection threads. `maxInt(u64)` is the unresolved sentinel,
/// not 0 (`--prefix-cache-mem 0` under SSD-first publishes a real zero).
const HOT_CACHE_MEM_UNRESOLVED: u64 = std.math.maxInt(u64);

pub const hotCacheMem_shared = shared.Shared(std.atomic.Value(u64), "hot_cache_mem_resolved", std.atomic.Value(u64).init(HOT_CACHE_MEM_UNRESOLVED), @This());

/// The hot-cache byte budget every post-load reserve must bill: the clamp's answer once loaded, the raw ask before.
pub fn resolvedPrefixCacheMem() u64 {
    if (http_server.launch().prefix_cache_capacity == 0 or !http_server.launch().prefix_cache_ram_enabled) return 0;
    const v = hotCacheMem_shared.get().load(.monotonic);
    return if (v != HOT_CACHE_MEM_UNRESOLVED) v else http_server.launch().prefix_cache_mem_bytes;
}

/// Publish the clamp's answer (inference thread, end of a load); `clearResolvedPrefixCacheMem`
/// resets it on unload so the next model does not inherit this one's budget.
pub fn publishResolvedPrefixCacheMem(v: u64) void {
    hotCacheMem_shared.get().store(v, .monotonic);
}

pub fn clearResolvedPrefixCacheMem() void {
    hotCacheMem_shared.get().store(HOT_CACHE_MEM_UNRESOLVED, .monotonic);
}

/// SSM checkpoints feed reusable prefix tiers; zero capacity disables all reuse.
pub fn effectiveSsmCheckpointStride(stride: u32, cache_capacity: u32, ram_enabled: bool, disk_bytes: u64) u32 {
    if (cache_capacity == 0 or (!ram_enabled and disk_bytes == 0)) return 0;
    return stride;
}

/// The stride every load hands its model (`LoadParams.ssm_checkpoint_stride`) from the launch settings, and the one a
/// streamed bill counts checkpoints at.
pub fn launchSsmCheckpointStride() u32 {
    const l = http_server.launch();
    return effectiveSsmCheckpointStride(l.ssm_checkpoint_stride, l.prefix_cache_capacity, l.prefix_cache_ram_enabled, l.prefix_cache_disk_bytes);
}

/// PURE: clamp the hot prefix cache's byte budget to what the loaded weights
/// leave under the GPU ceiling after the serving context's KV and the prefill
/// transient reserve. A 40 GB `--prefix-cache-mem` beside a ~70 GB pack was
/// never validated against this headroom: the cache filled toward its cap and
/// a 143k prefill died in an uncatchable Metal OOM (Flash-Next on
/// 128 GB). `requested == 0` (byte cap disabled) is bounded too — an uncapped
/// cache beside a large model is exactly that crash. Never returns 0:
/// `initWithMem` reads 0 as "no byte cap", the opposite of no headroom.
pub fn clampedPrefixCacheMem(
    requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = @max(gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve), 1);
    if (requested == 0) return headroom;
    return @min(requested, headroom);
}

/// What the hot cache gets and what it was charged for getting it.
pub const HotCachePlan = struct {
    /// The width the sizer pinned.
    chunk: u32,
    /// The width the clamp reserved for; not `chunk` on an arch that re-bills per request (`clampReserveWidth`).
    reserve_chunk: u32,
    reserve: u64,
    ctx_kv: u64,
    /// The clamped byte budget handed to `initWithMem`.
    budget: u64,
};

/// The whole chain in the one order that is monotone in the ask: chunk first
/// (ask-independent), then the cache takes the residual.
/// The prefill width the load-time clamp reserves for: the ladder floor on an arch that
/// re-bills its width per request (the load-time reserve is a promise to the first request
/// only). Billing the sizer's rung made the clamp non-monotone in the ceiling (a bigger
/// ceiling bought a wider rung and a smaller cache: 3873 vs 1076 MB). An explicit
/// `--prefill-chunk` is billed as-is; ungated archs keep the sizer's rung.
pub fn clampReserveWidth(config: *const model_mod.ModelConfig, pinned_width: u32) u32 {
    if (explicitPrefillChunk() > 0) return pinned_width;
    if (!perRequestPrefillChunkEnabled(config)) return pinned_width;
    return PREFILL_CHUNK_LADDER[PREFILL_CHUNK_LADDER.len - 1];
}

pub fn planHotCache(
    config: *const model_mod.ModelConfig,
    kv_bits: u64,
    ceiling: u64,
    active_weights: u64,
    ctx_tokens: u64,
    sizer_ctx_kv: u64,
    requested: u64,
    chunk_override: u32,
) HotCachePlan {
    const chunk = billedPrefillChunk(config, kv_bits, ceiling, active_weights, sizer_ctx_kv, requested, chunk_override);
    const reserve_chunk = clampReserveWidth(config, chunk);
    const reserve = prefillTransientReserve(config, kv_bits, reserve_chunk);
    const ctx_kv: u64 = sessionBytesPerToken(config, kv_bits) *| ctx_tokens +| slotFixedKvBytes(config, kv_bits, chunk);
    return .{
        .chunk = chunk,
        .reserve_chunk = reserve_chunk,
        .reserve = reserve,
        .ctx_kv = ctx_kv,
        .budget = clampedPrefixCacheMem(requested, ceiling, active_weights, ctx_kv, reserve),
    };
}

/// SSD-first budget semantics. The RAM-first formula treats the hot cache as what is left
/// after the live session's reserve, which double-counts (the resident entry's arrays are
/// shared with the live KV). Here the budget floors at one entry at the working context and
/// `--prefix-cache-mem` is the RAM allowance for idle entries on top (0 = none idle).
pub fn ssdFirstPrefixCacheMem(
    idle_requested: u64,
    gpu_ceiling: u64,
    active_weights: u64,
    ctx_kv_bytes: u64,
    transient_reserve: u64,
) u64 {
    const headroom = gpu_ceiling -| (active_weights +| ctx_kv_bytes +| transient_reserve);
    const idle = @min(idle_requested, headroom);
    // Never 0: `initWithMem` reads 0 as "no byte cap".
    return @max(ctx_kv_bytes +| idle, 1);
}

/// The cache reserve the context sizer bills: at most half the room beside the weights and the
/// prefill, so a small Mac's context is not starved for a cache the load-time clamp shrinks anyway.
pub fn ctxCacheShare(cache_reserve: u64, ceiling: u64, active_mem: u64, transient_reserve: u64) u64 {
    return @min(cache_reserve, (ceiling -| (active_mem +| transient_reserve)) / 2);
}

/// The context a load-time bill must use, before the served context is decided: on an auto boot
/// `getEffectiveContextLength` re-derives through `computeMemoryContext`, which reserves the
/// very ask being resolved and answered a 1024-token placeholder. `cache_reserve` is
/// `CTX_SIZING_CACHE_RESERVE` on both arms so the billed session is the advertised one; it
/// must never be the ask or anything derived from it. Runs `autoContextFrom`, the same helper
/// `autoContextFor` runs.
pub fn resolvedContextForLoad(
    explicit_ctx: u32,
    pinned_ctx: u32,
    ceiling: u64,
    active_mem: u64,
    cache_reserve: u64,
    transient_reserve: u64,
    per_tok: u64,
    ctx_cap: u32,
) u32 {
    if (explicit_ctx > 0) return explicit_ctx;
    if (pinned_ctx > 0) return pinned_ctx;
    return autoContextFrom(safeContextForBudget(
        ceiling,
        active_mem,
        ctxCacheShare(cache_reserve, ceiling, active_mem, transient_reserve) +| transient_reserve,
        per_tok,
        0,
    ), ctx_cap);
}

/// The SSD-first call site. Takes the static ceiling (the budget is a property of the machine),
/// the same reserve constant the RAM arm and `computeMemoryContext` pass, and the boot's
/// configured KV width (billing at bf16 on a `--kv-quant 8` boot was the 22,464-vs-13,824 MB defect).
pub fn ssdFirstSessionTokensNow(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u32 {
    return resolvedContextForLoad(
        recordedContext(config),
        0,
        ceiling,
        active_mem,
        ctxSizingCacheReserve(config),
        prefillTransientReserve(config, kv_bits, chunk),
        sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
    );
}

/// The bytes the SSD-first budget floors at: one session at the working context, at the width the cache stores.
pub fn ssdFirstSessionKvBytes(config: *const model_mod.ModelConfig, kv_bits: u64, ceiling: u64, active_mem: u64, chunk: u32) u64 {
    return sessionBytesPerToken(config, kv_bits) *|
        ssdFirstSessionTokensNow(config, kv_bits, ceiling, active_mem, chunk) +| slotFixedKvBytes(config, kv_bits, chunk);
}

/// The SSD-first arm of `prefixCacheMemForLoad`, gate and log included. Null when the arch
/// gate is off; the caller falls through to `clampedPrefixCacheMem`.
fn ssdFirstBudgetForLoad(
    config: *model_mod.ModelConfig,
    requested: u64,
    ceiling: u64,
    active_mem: usize,
    ctx_kv: u64,
    transient_reserve: u64,
    idle_out: *u64,
    quiet: bool,
) ?u64 {
    // The predicate, shared with the spill site: without a disk tier the mode's floor would be RAM the server cannot use.
    if (http_server.launch().prefix_cache_capacity == 0 or !prefix_cache_mod.ssdFirstActive(config, http_server.launch().prefix_cache_disk_bytes > 0, http_server.launch().prefix_cache_ram_enabled)) return null;
    const budget = ssdFirstPrefixCacheMem(
        requested,
        ceiling,
        active_mem,
        ctx_kv,
        transient_reserve,
    );
    // Publish the cache's cost BEYOND the live session, not the whole budget: `budget` includes
    // `ctx_kv`, and `computeMemoryContext` subtracts the published figure, so publishing the
    // whole would bill the session twice and halve the auto-context.
    publishResolvedPrefixCacheMem(budget -| ctx_kv);
    // The idle allowance, handed to the cache for `spillIdleEntries` to enforce.
    idle_out.* = budget -| ctx_kv;
    // On this arch `--prefix-cache-mem` is the idle allowance, not the whole cache; say so once.
    if (quiet) return budget;
    log.info("[hot-cache] SSD-first budget {d} MB = one session at the working context ({d} MB) + {d} MB idle (--prefix-cache-mem {d} MB = the IDLE allowance on this arch; 0 = no idle entries)\n", .{
        budget >> 20,
        ctx_kv >> 20,
        (budget -| ctx_kv) >> 20,
        requested >> 20,
    });
    return budget;
}

/// Impure wrapper for the model-load site (`Scheduler.doLoadOnInferenceThread`,
/// reached through the LoadParams/LoadRequest resolver pointer — the scheduler
/// deliberately has no server.zig import): the weights are resident there, so
/// `mlx_get_active_memory` is honest. Logs one line when the clamp bites, and publishes the
/// answer so the auto-context sizer and the ANE gate stop reserving a budget the cache never got.
/// The hot-cache reserve the context is sized against at load time on the RAM-first arm: a
/// constant (the server's own `--prefix-cache-mem` default), never the ask. Reading the ask
/// let a 60GB ask collapse the advertised context to 870 tokens; context is the primary
/// claimant and the cache the residual.
pub const CTX_SIZING_CACHE_RESERVE: u64 = 2 * 1024 * 1024 * 1024;

/// The previous context-sizing cache reserve: the raw `--prefix-cache-mem` ask. Kept for
/// ungated archs so their advertised `context_length` does not move.
/// The ungated arm's ask. A sliding-ring entry cannot be trimmed below its ring (`ringFloor`) and a
/// hybrid entry restores only at a checkpoint, so a budget under one session keeps a stale prefix of
/// the longest conversations: those ask for one session at the working context.
/// A streamed bank's hot cache is held to `GLM5_HOT_CACHE_BYTES` (`streamedHotCacheCapped`) since no live read evicts
/// beside a streamed request: every ask there, an operator's and an uncapped 0 included.
fn ungatedHotCacheAsk(config: *const model_mod.ModelConfig, requested: u64, explicit: bool, kv_bits: u64, ctx_tokens: u64, chunk: u64) u64 {
    const ask = if (!config.slidingRing() and !config.hasSsmLayers())
        requested
    else
        defaultPrefixCacheAsk(requested, explicit, oneSessionEntryBytes(config, kv_bits, ctx_tokens, chunk));
    if (!streamedHotCacheCapped(config)) return ask;
    // Decode-billed is where the cap is safe: the host's decode room holds this term (`glm5DecodeMemoryNeeded`), and a
    // capped commit evicts before it copies (`evict_before_copy`), so the entry and its copy never both stand. A
    // streamed plugin that prices its own prompt (`Bill.prefill_bytes`) gets no such room: its own bill must hold it.
    return if (ask == 0) GLM5_HOT_CACHE_BYTES else @min(ask, GLM5_HOT_CACHE_BYTES);
}

pub fn legacyPrefixCacheAsk() u64 {
    if (http_server.launch().prefix_cache_capacity == 0 or !http_server.launch().prefix_cache_ram_enabled) return 0;
    return http_server.launch().prefix_cache_mem_bytes; // legacy_ask_read
}

/// The context the RAM-first clamp bills, through the one shared pure resolver.
fn ramFirstContextForLoad(config: *const model_mod.ModelConfig, kv_bits: u64, active_mem: u64, chunk: u32) u32 {
    return resolvedContextForLoad(
        recordedContext(config),
        0,
        currentGpuMemoryCeiling(config, active_mem),
        active_mem,
        ctxSizingCacheReserve(config),
        prefillTransientReserve(config, kv_bits, chunk),
        sessionBytesPerToken(config, kv_bits),
        config.contextCap(),
    );
}

/// Entries beside a chosen size when no count was given: the bytes decide there. Limited, because each entry
/// holds two or more buffers a layer of the 499,000 a process may have, and picking one to drop compares them all.
pub const ENTRIES_BESIDE_A_SIZE: u32 = 512;

/// `launched` entries, unless a byte budget was chosen for the model and no count.
pub fn entryLimit(config: *const model_mod.ModelConfig, launched: u32, launched_bytes: u64) u32 {
    const l = http_server.launch();
    const chosen = config.prefix_cache_mem_override orelse if (l.prefix_cache_mem_explicit) launched_bytes else 0;
    if (chosen == 0 or launched == 0 or l.prefix_cache_entries_explicit) return launched;
    return @max(launched, ENTRIES_BESIDE_A_SIZE);
}

/// `revise` marks a post-load re-clamp (#364): the cache's own resident bytes come off the
/// machine read so it never bills itself, and the budget lines stay quiet. The model's `prefix_cache_mem` setting
/// outranks `launched`, the launch flag's ask.
pub fn prefixCacheMemForLoad(config: *model_mod.ModelConfig, launched: u64, revise: scheduler_mod.BudgetRevise, idle_out: *u64) u64 {
    const requested = config.prefix_cache_mem_override orelse launched;
    const explicit = config.prefix_cache_mem_override != null or http_server.launch().prefix_cache_mem_explicit;
    // RAM-first default: no idle allowance. Written first so every early return carries it.
    idle_out.* = 0;
    var active_mem: usize = @intCast(system.memoryNow().active);
    active_mem -|= @as(usize, @intCast(@min(revise.exclude_bytes, std.math.maxInt(usize))));
    const kv_bits: u64 = defaultKvBits(config);
    // Arch gate: the budget resolver changed three inputs at once (static ceiling, the
    // load-time context resolver, the floor-width reserve), all measured on qwen4_exp alone.
    // Ungated is the previous `prefixCacheMemForLoad`.
    if (!config.longCtxGated()) {
        const chunk: u64 = pinPrefillChunk(config);
        // `statePerTokenBilled` is 0 off qwen4_exp and a plugin that bills its own state.
        const ctx_kv: u64 = (kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(config)) *|
            getEffectiveContextLength(config) +| slotFixedKvBytes(config, kv_bits, chunk);
        const ask = ungatedHotCacheAsk(config, requested, explicit, kv_bits, getEffectiveContextLength(config), chunk);
        // The free figure misses the cache's own bytes on a re-clamp, so the footprint beside it must count them.
        const idle_ceiling = if (explicit) staticGpuMemoryCeiling() else idleCacheGpuMemoryCeiling(config, active_mem +| revise.exclude_bytes);
        const transient = prefillTransientReserve(config, kv_bits, chunk);
        // An auto context was sized beside a cache share (`computeMemoryContext`): the cache keeps that share of what
        // nobody holds, though the context's KV, not yet allocated, takes every byte past it.
        const share: u64 = if (manualServed(config) > 0) 0 else ctxCacheShare(ctxSizingCacheReserve(config), idle_ceiling, active_mem, transient);
        const clamped = @max(
            clampedPrefixCacheMem(ask, idle_ceiling, active_mem, ctx_kv, transient),
            if (ask == 0) share else @min(ask, share),
        );
        // Publishing the resolved budget is kept on every arch: the ANE gate used to reserve the raw ask.
        publishResolvedPrefixCacheMem(clamped);
        if (revise.quiet) return clamped;
        if (ask > 0 and clamped < ask) {
            log.info("[hot-cache] budget clamped {d} -> {d} MB (weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{ ask >> 20, clamped >> 20 });
        } else if (streamedHotCacheCapped(config)) {
            log.info("[hot-cache] budget {d} MB (a streamed bank holds the hot cache at {d} MB)\n", .{ clamped >> 20, GLM5_HOT_CACHE_BYTES >> 20 });
        } else if (ask != requested) {
            log.info("[hot-cache] budget {d} MB (one session at the working context: a sliding-ring or hybrid entry restores whole or at a checkpoint)\n", .{clamped >> 20});
        } else if (requested == 0) {
            log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; weights + ctx KV + prefill reserve vs GPU ceiling)\n", .{clamped >> 20});
        }
        return clamped;
    }
    // SSD-first takes the budget before the RAM-first plan: its resident entry IS the live KV.
    const ssd_chunk: u64 = pinPrefillChunk(config);
    // Not `getEffectiveContextLength`: on an auto boot it is still unpinned here.
    const ssd_ctx_kv: u64 = ssdFirstSessionKvBytes(config, kv_bits, staticGpuMemoryCeiling(), active_mem, @intCast(ssd_chunk));
    // Static ceiling on both arms (the budget is a property of the machine), and the clamp
    // reserve at the same width `planHotCache` reserves for: the ladder floor on an arch that
    // re-bills per request. The session is billed at the pinned width, the budget at the floor.
    const ssd_clamp_reserve: u64 = prefillTransientReserve(config, kv_bits, clampReserveWidth(config, @intCast(ssd_chunk)));
    if (ssdFirstBudgetForLoad(config, requested, staticGpuMemoryCeiling(), active_mem, ssd_ctx_kv, ssd_clamp_reserve, idle_out, revise.quiet)) |b| return b;
    // Pin first, then hand the pinned width in as the override.
    const pinned: u32 = pinPrefillChunk(config);
    // Not `getEffectiveContextLength`: still a placeholder on an auto boot.
    const ctx_tokens = ramFirstContextForLoad(config, kv_bits, active_mem, pinned);
    const ask = defaultPrefixCacheAsk(requested, explicit, oneSessionEntryBytes(config, kv_bits, ctx_tokens, pinned));
    // Static ceiling, not the live one: the budget must be reproducible boot to boot.
    const plan = planHotCache(
        config,
        kv_bits,
        staticGpuMemoryCeiling(),
        active_mem,
        ctx_tokens,
        sizerCtxKvBytes(config, kv_bits),
        ask,
        pinned,
    );
    publishResolvedPrefixCacheMem(plan.budget);
    if (revise.quiet) return plan.budget;
    // Say so when the box is under external pressure right now, but do not shrink the budget for it.
    const live_ceiling: u64 = currentGpuMemoryCeiling(config, active_mem);
    if (live_ceiling < staticGpuMemoryCeiling()) {
        const free_gb = @as(f64, @floatFromInt(live_ceiling -| active_mem)) / (1024.0 * 1024.0 * 1024.0);
        log.info("[hot-cache] budget {d} MB (static ceiling); free at load {d:.1} GB — live admission will evict as needed\n", .{ plan.budget >> 20, free_gb });
    }
    if (ask != requested) {
        log.info("[hot-cache] budget {d} MB = one session at the working context (no --prefix-cache-mem)\n", .{ask >> 20});
    }
    if (ask > 0 and plan.budget < ask) {
        log.info("[hot-cache] budget clamped {d} -> {d} MB (chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ ask >> 20, plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    } else if (requested == 0) {
        log.info("[hot-cache] budget capped at {d} MB (no --prefix-cache-mem; chunk {d}, reserve at width {d} = {d} MB, ctx KV {d} MB)\n", .{ plan.budget >> 20, plan.chunk, plan.reserve_chunk, plan.reserve >> 20, plan.ctx_kv >> 20 });
    }
    return plan.budget;
}

// ── tests ──

test "effectiveSsmCheckpointStride: zero capacity disables both tiers, RAM-off preserves disk" {
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 0, true, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 0, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, 32, true, 0));
    try std.testing.expectEqual(@as(u32, 256), effectiveSsmCheckpointStride(256, 32, false, 4 << 30));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(256, 32, false, 0));
    try std.testing.expectEqual(@as(u32, 0), effectiveSsmCheckpointStride(0, 32, true, 0));
}

test "clampedPrefixCacheMem: the budget never exceeds what the weights leave under the ceiling" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The crash's numbers: 96 GB ceiling, ~70 GB weights, ~6.4 GB of 262k-ctx
    // KV, ~4 GB prefill reserve, --prefix-cache-mem 40 GB → ~15.6 GB budget.
    const crash = clampedPrefixCacheMem(40 * GB, 96 * GB, 70 * GB, 6 * GB + (400 << 20), 4 * GB);
    try t.expect(crash >= 10 * GB and crash < 16 * GB);
    // Small model with plenty of headroom: the request is untouched.
    try t.expectEqual(8 * GB, clampedPrefixCacheMem(8 * GB, 96 * GB, 20 * GB, 2 * GB, 2 * GB));
    // requested == 0 (byte cap disabled today): headroom still bounds it.
    try t.expectEqual(96 * GB - 80 * GB, clampedPrefixCacheMem(0, 96 * GB, 70 * GB, 6 * GB, 4 * GB));
    // No headroom at all: never 0 — initWithMem reads 0 as "no byte cap".
    try t.expectEqual(@as(u64, 1), clampedPrefixCacheMem(40 * GB, 64 * GB, 70 * GB, 6 * GB, 4 * GB));
}

test "prefix cache default capacity covers interleaved agent flows" {
    // Claude Code-style clients interleave several conversation roots (main
    // thread, subagents, title generation). With capacity 1, every
    // interleaved request evicted the long system-prompt prefix and forced a
    // full re-prefill per turn. The byte budget (prefix_cache_mem_bytes)
    // still bounds memory.
    try testing.expect(http_server.launch().prefix_cache_capacity >= 4);
    try testing.expect(resolvedPrefixCacheMem() > 0);
}

test "ungatedHotCacheAsk: a sliding-ring or hybrid arch asks for one whole session, every other arch keeps its ask" {
    const t = std.testing;
    // A sliding-ring entry restores only above its ring, so it asks for one whole session too.
    var ring = try @import("../plugin/both.zig").servedUnderOverrides(@embedFile("../plugin/fixtures/mlx_lm/mlx-community_gpt-oss-20b-MXFP4-Q8.json"));
    defer ring.deinit(t.allocator);
    try t.expect(ring.slidingRing());
    const ring_session = oneSessionEntryBytes(&ring, 16, 1_000_000, 8192);
    try t.expect(ring_session > PREFIX_CACHE_MEM_DEFAULT);
    try t.expectEqual(ring_session, ungatedHotCacheAsk(&ring, PREFIX_CACHE_MEM_DEFAULT, false, 16, 1_000_000, 8192));
    const llama: model_mod.ModelConfig = .{ .model_type = "llama" };
    try t.expectEqual(PREFIX_CACHE_MEM_DEFAULT, ungatedHotCacheAsk(&llama, PREFIX_CACHE_MEM_DEFAULT, false, 16, 100_000, 8192));
    // A hybrid entry restores only at a checkpoint, so a budget under one session keeps a stale prefix.
    const qwen: model_mod.ModelConfig = .{ .model_type = "qwen3_5", .num_hidden_layers = 64, .head_dim = 256, .num_attention_heads = 24, .num_key_value_heads = 4, .full_attention_interval = 4 };
    const qwen_session = oneSessionEntryBytes(&qwen, 16, 262_144, 8192);
    try t.expect(qwen_session > PREFIX_CACHE_MEM_DEFAULT);
    try t.expectEqual(qwen_session, ungatedHotCacheAsk(&qwen, PREFIX_CACHE_MEM_DEFAULT, false, 16, 262_144, 8192));
    // An operator's number stands.
    try t.expectEqual(@as(u64, 1 << 30), ungatedHotCacheAsk(&qwen, 1 << 30, true, 16, 100_000, 8192));
}

test "ssdFirstPrefixCacheMem: the active session's KV is billed ONCE and is the floor" {
    const t = std.testing;
    const GB: u64 = 1 << 30;
    // The 1M qwen4 case: 107.5 GB ceiling, ~70 GB weights, ~24 GB of 1M-ctx KV, ~3 GB reserve.
    const ceiling: u64 = 107 * GB;
    const weights: u64 = 70 * GB;
    const ctx_kv: u64 = 24 * GB;
    const transient: u64 = 3 * GB;

    // RAM-first clamps the cache to the leftover: less than half an entry.
    const ram_first = clampedPrefixCacheMem(0, ceiling, weights, ctx_kv, transient);
    try t.expect(ram_first < ctx_kv);

    // SSD-first floors at one entry and hands `--prefix-cache-mem` to idle entries on top.
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(0, ceiling, weights, ctx_kv, transient));
    try t.expectEqual(ctx_kv + 4 * GB, ssdFirstPrefixCacheMem(4 * GB, ceiling, weights, ctx_kv, transient));
    const huge = ssdFirstPrefixCacheMem(500 * GB, ceiling, weights, ctx_kv, transient);
    try t.expectEqual(ctx_kv + (ceiling - weights - ctx_kv - transient), huge);
    try t.expectEqual(ctx_kv, ssdFirstPrefixCacheMem(8 * GB, 80 * GB, weights, ctx_kv, transient));
    try t.expect(ssdFirstPrefixCacheMem(0, 0, 0, 0, 0) >= 1);
}

test "resolvedContextForLoad: an auto boot bills the session it will serve, not the placeholder" {
    // On an auto boot the effective-context accessor answered a 1024-token placeholder during the load.
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    // This box: ~28,909 MiB after the weights, 20,736 B/token at 1M/kv8, ~3 GiB transient.
    const per_tok: u64 = 20_736;
    const active: u64 = 70_000 * MiB;
    const ceiling: u64 = active + 28_909 * MiB;
    const transient: u64 = 3 * 1024 * MiB;
    const cap: u32 = 1_048_576;

    // Auto boot, nothing pinned: the session is what the machine can serve. `cache_reserve = 0`
    // is a test isolation.
    const auto = resolvedContextForLoad(0, 0, ceiling, active, 0, transient, per_tok, cap);
    try t.expect(auto > 100_000);
    try t.expect(auto <= cap);

    // The placeholder bills ~26 MB of session and hands the idle allowance almost the whole machine.
    const placeholder_kv: u64 = per_tok * 1024;
    const real_kv: u64 = per_tok * auto;
    try t.expect(placeholder_kv < 30 * MiB);
    try t.expect(real_kv > 100 * placeholder_kv);
    const ask: u64 = 24 * 1024 * MiB;
    const bogus = ssdFirstPrefixCacheMem(ask, ceiling, active, placeholder_kv, transient);
    const fixed = ssdFirstPrefixCacheMem(ask, ceiling, active, real_kv, transient);
    try t.expect(bogus -| placeholder_kv == ask);
    // Under the real session bill the same ask is clamped to what is left after the weights, one
    // session and the transient (the helper's own contract, not a hand-picked byte count).
    const idle_headroom: u64 = ceiling - (active + real_kv + transient);
    try t.expectEqual(real_kv + idle_headroom, fixed);
    try t.expect(fixed -| real_kv < ask);
    try t.expect(fixed -| real_kv < (bogus -| placeholder_kv) / 2);

    // An explicit --ctx-size wins outright, and a pinned context is used as-is.
    try t.expectEqual(@as(u32, 262_144), resolvedContextForLoad(262_144, 0, ceiling, active, 0, transient, per_tok, cap));
    try t.expectEqual(@as(u32, 131_072), resolvedContextForLoad(0, 131_072, ceiling, active, 0, transient, per_tok, cap));
    try t.expectEqual(cap, resolvedContextForLoad(0, 0, active + 900_000 * MiB, active, 0, transient, per_tok, cap));
}

test "the published hot-cache budget is retired when the cache is dropped" {
    // The budget is per model, the global is process-wide.
    const t = std.testing;
    publishResolvedPrefixCacheMem(4096);
    try t.expectEqual(@as(u64, 4096), resolvedPrefixCacheMem());
    clearResolvedPrefixCacheMem();
    // Back to the ask, the honest pre-load answer.
    try t.expectEqual(http_server.launch().prefix_cache_mem_bytes, resolvedPrefixCacheMem());

    // A resolved zero is a real budget (`--prefix-cache-mem 0` under SSD-first); the sentinel is maxInt.
    publishResolvedPrefixCacheMem(0);
    try t.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    clearResolvedPrefixCacheMem();
    try t.expectEqual(http_server.launch().prefix_cache_mem_bytes, resolvedPrefixCacheMem());
}

test "entryLimit: a chosen size raises the default count, a given count and no byte budget leave it" {
    const l = http_server.launch();
    const saved = l.*;
    defer l.* = saved;
    const Case = struct { size: ?u64 = null, key: ?u64 = null, count: ?u32 = null, want: u32 };
    for ([_]Case{
        .{ .want = 32 },
        .{ .size = 24 << 30, .want = 512 },
        .{ .key = 24 << 30, .want = 512 },
        .{ .size = 0, .want = 32 },
        .{ .size = 24 << 30, .key = 0, .want = 32 },
        .{ .size = 24 << 30, .count = 8, .want = 8 },
        .{ .key = 24 << 30, .count = 1000, .want = 1000 },
    }) |c| {
        l.prefix_cache_entries_explicit = c.count != null;
        l.prefix_cache_mem_explicit = c.size != null;
        const config: model_mod.ModelConfig = .{ .prefix_cache_mem_override = c.key };
        try testing.expectEqual(c.want, entryLimit(&config, c.count orelse 32, c.size orelse PREFIX_CACHE_MEM_DEFAULT));
    }
}

test "resolvedPrefixCacheMem: RAM-off bills zero despite a configured disk tier" {
    const capacity = http_server.launch().prefix_cache_capacity;
    const ram = http_server.launch().prefix_cache_ram_enabled;
    defer http_server.launch().prefix_cache_capacity = capacity;
    defer http_server.launch().prefix_cache_ram_enabled = ram;
    http_server.launch().prefix_cache_capacity = 8;
    http_server.launch().prefix_cache_ram_enabled = false;
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    http_server.launch().prefix_cache_ram_enabled = true;
    http_server.launch().prefix_cache_capacity = 0;
    try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
}

test "defaultPrefixCacheAsk: an unnamed budget holds one session at the working context, never under 2 GB" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576; // 262k-token qwen4_exp session, ~6 GB
    try t.expectEqual(session, defaultPrefixCacheAsk(PREFIX_CACHE_MEM_DEFAULT, false, session));
    // A short working context keeps the old floor.
    try t.expectEqual(PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(PREFIX_CACHE_MEM_DEFAULT, false, gb));
    // An operator's number stands, even one equal to the default.
    try t.expectEqual(PREFIX_CACHE_MEM_DEFAULT, defaultPrefixCacheAsk(PREFIX_CACHE_MEM_DEFAULT, true, session));
    try t.expectEqual(32 * gb, defaultPrefixCacheAsk(32 * gb, true, session));
    try t.expectEqual(@as(u64, 0), defaultPrefixCacheAsk(0, true, session));
    // An embedder's own ask (ios_lib passes 256 MB) is not the default and stands.
    try t.expectEqual(256 * 1024 * 1024, defaultPrefixCacheAsk(256 * 1024 * 1024, false, session));
}

test "defaultPrefixCacheAsk: the machine's headroom still caps the defaulted ask" {
    const t = std.testing;
    const gb: u64 = 1024 * 1024 * 1024;
    const session: u64 = 262144 * 24576;
    const ask = defaultPrefixCacheAsk(PREFIX_CACHE_MEM_DEFAULT, false, session);
    // 16 GB ceiling, 11 GB weights, 1 GB live context, 1.5 GB prefill reserve: 2.5 GB left.
    try t.expectEqual(gb * 5 / 2, clampedPrefixCacheMem(ask, 16 * gb, 11 * gb, gb, gb * 3 / 2));
    // A big machine gets the whole session.
    try t.expectEqual(session, clampedPrefixCacheMem(ask, 200 * gb, 80 * gb, gb, 2 * gb));
}

test "oneSessionEntryBytes: a cached session is billed with its SSM checkpoints" {
    const t = std.testing;
    var cfg = qwen4DeployedTestConfig();
    const ctx: u64 = 262_144;
    const chunk: u64 = 8192;
    const kv_only = sessionBytesPerToken(&cfg, 16) *| ctx +| cfg.qsaRingBytes();
    const entry = oneSessionEntryBytes(&cfg, 16, ctx, chunk);
    try t.expect(cfg.ssmCheckpointBytes() > 0);
    try t.expectEqual(kv_only + retainedSsmCheckpointBytes(&cfg, ctx, 0, chunk), entry);
    // The defaulted ask covers the whole entry, so the commit path never trims it.
    try t.expect(defaultPrefixCacheAsk(PREFIX_CACHE_MEM_DEFAULT, false, entry) >= entry);
}

test "disabled prefix cache: sizing releases the cache reserve on every arch" {
    const saved_capacity = http_server.launch().prefix_cache_capacity;
    const saved_ask = http_server.launch().prefix_cache_mem_bytes;
    defer http_server.launch().prefix_cache_capacity = saved_capacity;
    defer http_server.launch().prefix_cache_mem_bytes = saved_ask;

    var gated = longCtxTestConfig();
    var other = longCtxTestConfig();
    other.model_type = "qwen3_5_moe";
    other.legacy.caps.long_ctx = std.mem.eql(u8, other.model_type, "qwen4_exp");
    const configs = [_]*model_mod.ModelConfig{ &gated, &other };
    for ([_]u64{ 0, 2 << 30, 60 << 30 }) |ask| {
        http_server.launch().prefix_cache_mem_bytes = ask;
        http_server.launch().prefix_cache_capacity = 0;
        for (configs) |cfg| {
            try testing.expectEqual(@as(u64, 0), ctxSizingCacheReserve(cfg));
        }
        try testing.expectEqual(@as(u64, 0), legacyPrefixCacheAsk());
        try testing.expectEqual(@as(u64, 0), resolvedPrefixCacheMem());
    }
    http_server.launch().prefix_cache_capacity = 32;
    http_server.launch().prefix_cache_mem_bytes = 10 << 30;
    try testing.expectEqual(CTX_SIZING_CACHE_RESERVE, ctxSizingCacheReserve(&gated));
    try testing.expectEqual(http_server.launch().prefix_cache_mem_bytes, ctxSizingCacheReserve(&other));
    try testing.expectEqual(http_server.launch().prefix_cache_mem_bytes, legacyPrefixCacheAsk());
}

test "the hot cache is sized against memory nobody holds, while requests may count what macOS can move" {
    // Bar: the idle cache's budget follows the idle figure; admission's ceiling keeps the request figure.
    const t = std.testing;
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const GB: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "llama"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 8192;
    cfg.max_position_embeddings = 131072;
    try t.expect(!cfg.longCtxGated());

    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    const orig_ctx = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = orig_ctx;
    http_server.serverState().server_config.max_context_size = 8192;
    defer clearResolvedPrefixCacheMem();
    memory_ceiling.overrides().static_ceiling = 400 * GB;
    memory_ceiling.overrides().device_working_set = 400 * GB;
    memory_ceiling.overrides().mlx = .{ .active = 0, .pool = 0 };

    var idle: u64 = 0;
    memory_ceiling.overrides().machine_free = .{ .idle = 80 * GB, .request = 80 * GB };
    const unheld = prefixCacheMemForLoad(&cfg, 0, .{ .quiet = true }, &idle);
    memory_ceiling.overrides().machine_free = .{ .idle = 20 * GB, .request = 80 * GB };
    const held = prefixCacheMemForLoad(&cfg, 0, .{ .quiet = true }, &idle);
    try t.expect(unheld > 50 * GB);
    try t.expectEqual(unheld - 60 * GB, held);
    try t.expectEqual(
        memory_ceiling.idleCacheGpuMemoryCeiling(&cfg, 0) + 60 * GB,
        memory_ceiling.currentGpuMemoryCeiling(&cfg, 0),
    );
}

test "an auto context leaves its hot cache the share it was sized beside" {
    // Bar: a small idle figure still leaves the cache its sizing share, out of memory nobody holds, and that share
    // fits beside the context's KV under the request ceiling; an explicit context gets no share.
    const t = std.testing;
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const GB: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "llama"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 8192;
    cfg.max_position_embeddings = 131072;

    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    const orig_ctx = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = orig_ctx;
    defer clearResolvedPrefixCacheMem();
    // The context is sized under the static ceiling (no OS reserve here): the box the request ceiling describes.
    const orig_reserve = system.osReserveOverride().*;
    defer system.osReserveOverride().* = orig_reserve;
    system.osReserveOverride().* = 0;
    memory_ceiling.overrides().static_ceiling = 16 * GB;
    memory_ceiling.overrides().device_working_set = 16 * GB;
    memory_ceiling.overrides().wired_limit_mb = 0;
    memory_ceiling.overrides().machine_free = .{ .idle = 5 * GB, .request = 16 * GB };
    memory_ceiling.overrides().mlx = .{ .active = 0, .pool = 0 };

    var idle: u64 = 0;
    http_server.serverState().server_config.max_context_size = 0;
    const budget = prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true }, &idle);
    try t.expect(budget >= GB);
    try t.expect(budget <= 5 * GB);
    const kv_bits = defaultKvBits(&cfg);
    const ctx_kv = kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) * getEffectiveContextLength(&cfg);
    const transient = prefillTransientReserve(&cfg, kv_bits, pinPrefillChunk(&cfg));
    try t.expect(ctx_kv + budget + transient <= memory_ceiling.currentGpuMemoryCeiling(&cfg, 0));

    http_server.serverState().server_config.max_context_size = 65536;
    try t.expect(prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true }, &idle) < GB);
}

test "a re-clamp gives a filled default cache the budget its load gave it" {
    // Bar: Gemma 4 E4B (4.8 GB) on a 16 GB Mac: 1 GB of saved prompts moves from free to active and changes nothing else.
    const t = std.testing;
    const overrides = @import("../../../host/registry/memory_ceiling.zig").overrides();
    const GB: u64 = 1 << 30;
    var cfg = try @import("../plugin/both.zig").servedUnderOverrides(@embedFile("../../../fixtures/model-configs/gemma-4-e4b-it-4bit.json"));
    defer cfg.deinit(t.allocator);
    const saved = overrides.*;
    defer overrides.* = saved;
    const os_reserve = system.osReserveOverride().*;
    defer system.osReserveOverride().* = os_reserve;
    defer clearResolvedPrefixCacheMem();
    system.osReserveOverride().* = 2 * GB;
    overrides.static_ceiling = 11 * GB;
    overrides.device_working_set = 11 * GB;

    var idle: u64 = 0;
    overrides.mlx = .{ .active = 5 * GB, .pool = 0 };
    overrides.machine_free = .{ .idle = 4 * GB, .request = 6 * GB };
    const at_load = prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true }, &idle);
    try t.expect(at_load > GB and at_load < 2 * GB);
    overrides.mlx = .{ .active = 6 * GB, .pool = 0 };
    overrides.machine_free = .{ .idle = 3 * GB, .request = 5 * GB };
    try t.expectEqual(at_load, prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true, .exclude_bytes = GB }, &idle));
    // Another program that takes 1 GB still lowers it, and so does a working-set limit that leaves as little.
    overrides.machine_free = .{ .idle = 2 * GB, .request = 4 * GB };
    const crowded = prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true, .exclude_bytes = GB }, &idle);
    try t.expect(crowded < at_load);
    overrides.machine_free = .{ .idle = 3 * GB, .request = 5 * GB };
    overrides.device_working_set = 8 * GB;
    try t.expectEqual(crowded, prefixCacheMemForLoad(&cfg, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true, .exclude_bytes = GB }, &idle));
}

test "explicit --prefix-cache-mem on ungated arch clamps against static ceiling, not transient idle RAM" {
    // Bar: an explicit --prefix-cache-mem keeps its budget across low live idle readings (matching longCtxGated),
    // while still clamping safely below staticGpuMemoryCeiling - (active + ctx_kv + transient).
    const t = std.testing;
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const GB: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "llama"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 8192;
    cfg.max_position_embeddings = 131072;
    try t.expect(!cfg.longCtxGated());

    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    const orig_ctx = http_server.serverState().server_config.max_context_size;
    defer http_server.serverState().server_config.max_context_size = orig_ctx;
    const orig_explicit = http_server.launch().prefix_cache_mem_explicit;
    defer http_server.launch().prefix_cache_mem_explicit = orig_explicit;
    defer clearResolvedPrefixCacheMem();

    memory_ceiling.overrides().static_ceiling = 25 * GB;
    memory_ceiling.overrides().device_working_set = 25 * GB;
    memory_ceiling.overrides().wired_limit_mb = 0;
    memory_ceiling.overrides().machine_free = .{ .idle = 2 * GB, .request = 10 * GB };
    memory_ceiling.overrides().mlx = .{ .active = 11 * GB, .pool = 0 };
    http_server.serverState().server_config.max_context_size = 65536;

    var idle: u64 = 0;
    // Implicit ask still follows idleCacheGpuMemoryCeiling (clamped when idle RAM is low).
    http_server.launch().prefix_cache_mem_explicit = false;
    try t.expect(prefixCacheMemForLoad(&cfg, 2 * GB, .{ .quiet = true }, &idle) < GB);

    // A model's `prefix_cache_mem` is explicit without the flag, and outranks its number.
    // Above what an implicit ask gets here, and below the headroom on every machine.
    cfg.prefix_cache_mem_override = 3 * GB / 2;
    try t.expectEqual(3 * GB / 2, prefixCacheMemForLoad(&cfg, 2 * GB, .{ .quiet = true }, &idle));
    cfg.prefix_cache_mem_override = null;

    // Explicit --prefix-cache-mem 2GB survives low live idle RAM under a 25 GB static ceiling.
    http_server.launch().prefix_cache_mem_explicit = true;
    try t.expectEqual(2 * GB, prefixCacheMemForLoad(&cfg, 2 * GB, .{ .quiet = true }, &idle));

    // Oversized explicit ask is clamped to the exact static headroom: static - (active + ctx_kv + transient).
    const kv_bits: u64 = defaultKvBits(&cfg);
    const chunk: u64 = pinPrefillChunk(&cfg);
    const ctx_kv: u64 = (kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), kv_bits) +| statePerTokenBilled(&cfg)) *|
        getEffectiveContextLength(&cfg) +| slotFixedKvBytes(&cfg, kv_bits, chunk);
    const transient = prefillTransientReserve(&cfg, kv_bits, chunk);
    const expected_clamp = 25 * GB - (11 * GB + ctx_kv + transient);
    try t.expectEqual(expected_clamp, prefixCacheMemForLoad(&cfg, 40 * GB, .{ .quiet = true }, &idle));
}

/// A streamed plugin's bill whose prompt the engine prices (a built-in GLM's) or its plugin does (`Bill.prefill_bytes`).
const StreamedProbe = struct {
    const abi = @import("../../../abi/plugin.zig");
    fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{};
    }
    fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
        return 3 << 30;
    }
    fn priced(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .prefill_bytes = &prefill };
    }
};

const ling_streaming_json = @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json");

test "ungatedHotCacheAsk: a streamed bank's GLM or Ling asks no more than the hot-cache term its decode room holds" {
    const t = std.testing;
    const term = @import("glm5_bill.zig").GLM5_HOT_CACHE_BYTES;
    var table: StreamedProbe.abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &StreamedProbe.empty;
    table.cache = &.{};
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var glm = glm5TestConfig();
    glm.plugin = &binding;
    // GLM at 262144 tokens: one session is about 6.3 GiB.
    try t.expect(oneSessionEntryBytes(&glm, 16, 262_144, 16_384) > term);
    try t.expectEqual(term, ungatedHotCacheAsk(&glm, PREFIX_CACHE_MEM_DEFAULT, false, 16, 262_144, 16_384));
    // An operator's larger ask, and an uncapped one (0), are held to the term; a smaller one stands.
    try t.expectEqual(term, ungatedHotCacheAsk(&glm, 8 << 30, true, 16, 262_144, 16_384));
    try t.expectEqual(term, ungatedHotCacheAsk(&glm, 0, true, 16, 262_144, 16_384));
    try t.expectEqual(@as(u64, 1 << 30), ungatedHotCacheAsk(&glm, 1 << 30, true, 16, 262_144, 16_384));

    // Ling's own streaming parse and table: its plugin prices its prompt (`prefill_bytes`).
    const ling_plugin = @import("../../../plugins/bailing_hybrid/plugin.zig");
    const mem: @import("../../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = ling_streaming_json }, .{ .name = "experts.bin", .bytes = "" } } };
    const dir = mem.packDir();
    var ling_binding: @import("../plugin/config.zig").Binding = .{ .table = &ling_plugin.table };
    try t.expect(ling_plugin.config.parse(&dir, StreamedProbe.abi.Str.of(ling_streaming_json), .{}, null, true, &ling_binding.parsed).isOk());
    defer ling_plugin.config.freeParsed(&ling_binding.parsed);
    try t.expect(ling_binding.parsed.caps.streamed_weights);
    var ling = try model_mod.parseConfigFromJson(t.allocator, ling_streaming_json);
    const own = ling.plugin;
    defer {
        ling.plugin = own;
        ling.deinit(t.allocator);
    }
    ling.plugin = &ling_binding;
    try t.expect(@import("glm5_bill.zig").decodeBilled(&ling));
    try t.expectEqual(@as(u64, 368_640), ling.kvBytesPerToken());
    try t.expect(oneSessionEntryBytes(&ling, 16, 32_768, 1024) > term);
    try t.expectEqual(term, ungatedHotCacheAsk(&ling, PREFIX_CACHE_MEM_DEFAULT, false, 16, 32_768, 1024));
}

test "ungatedHotCacheAsk: a streamed plugin that prices its own prompt is held to the term; a module-path one keeps its own" {
    const t = std.testing;
    const term = @import("glm5_bill.zig").GLM5_HOT_CACHE_BYTES;
    var table: StreamedProbe.abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &StreamedProbe.priced;
    table.cache = &.{};
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    // A streamed GLM, and a streamed hybrid of no family the host bills, each pricing its prompt.
    var glm = glm5TestConfig();
    glm.plugin = &binding;
    try t.expect(oneSessionEntryBytes(&glm, 16, 262_144, 16_384) > term);
    try t.expectEqual(term, ungatedHotCacheAsk(&glm, PREFIX_CACHE_MEM_DEFAULT, false, 16, 262_144, 16_384));
    var other: model_mod.ModelConfig = .{ .model_type = "qwen3_5", .num_hidden_layers = 64, .head_dim = 256, .num_attention_heads = 24, .num_key_value_heads = 4, .full_attention_interval = 4 };
    other.plugin = &binding;
    try t.expect(oneSessionEntryBytes(&other, 16, 262_144, 8192) > term);
    try t.expectEqual(term, ungatedHotCacheAsk(&other, PREFIX_CACHE_MEM_DEFAULT, false, 16, 262_144, 8192));
    try t.expectEqual(term, ungatedHotCacheAsk(&other, 0, true, 16, 262_144, 8192));

    // DeepSeek-V4.1 streams too and prices its prompt, but commits through its module (`CacheHooks.aux`): it sizes its
    // own bank and makes its cache's room before it appends, so its ask stands. Its real table over its real parse (its
    // bill reads the parse), with a streamed pack's caps.
    var ds = try model_mod.parseConfigFromJson(t.allocator, model_mod.dsv41_release_config);
    const own = ds.plugin;
    defer {
        ds.plugin = own;
        ds.deinit(t.allocator);
    }
    const v41_config = @import("../../../plugins/deepseek_v41/config.zig");
    const ds_json = model_mod.dsv41_release_config;
    const ds_mem: @import("../../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = ds_json }} };
    const ds_dir = ds_mem.packDir();
    var streamed_ds: @import("../plugin/config.zig").Binding = .{ .table = &@import("../../../plugins/deepseek_v41/plugin.zig").table };
    try t.expect(v41_config.parse(&ds_dir, StreamedProbe.abi.Str.of(ds_json), .{}, null, true, &streamed_ds.parsed).isOk());
    defer v41_config.freeParsed(&streamed_ds.parsed);
    streamed_ds.parsed.caps.streamed_weights = true;
    streamed_ds.parsed.caps.owns_decode_state = true;
    ds.plugin = &streamed_ds;
    // Its bill leaves decode_room unset (by_name), so the host's rule gives it no decode room, as before the flag.
    try t.expect(!@import("glm5_bill.zig").decodeBilled(&ds));
    try t.expect(streamed_ds.table.cache.aux != null);
    try t.expectEqual(@as(u64, 8 << 30), ungatedHotCacheAsk(&ds, 8 << 30, true, 16, 262_144, 8192));
    try t.expectEqual(@as(u64, 0), ungatedHotCacheAsk(&ds, 0, true, 16, 262_144, 8192));
}

test "ungatedHotCacheAsk: an unstreamed GLM or Ling keeps one session" {
    const t = std.testing;
    var table: StreamedProbe.abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &StreamedProbe.empty;
    table.cache = &.{};
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table };
    var glm = glm5TestConfig();
    glm.plugin = &binding;
    try t.expectEqual(oneSessionEntryBytes(&glm, 16, 262_144, 16_384), ungatedHotCacheAsk(&glm, PREFIX_CACHE_MEM_DEFAULT, false, 16, 262_144, 16_384));
    try t.expectEqual(@as(u64, 8 << 30), ungatedHotCacheAsk(&glm, 8 << 30, true, 16, 262_144, 16_384));

    var ling = try model_mod.parseConfigFromJson(t.allocator, ling_streaming_json);
    const own = ling.plugin;
    defer {
        ling.plugin = own;
        ling.deinit(t.allocator);
    }
    table.bill = &StreamedProbe.priced;
    ling.plugin = &binding;
    try t.expectEqual(oneSessionEntryBytes(&ling, 16, 32_768, 1024), ungatedHotCacheAsk(&ling, PREFIX_CACHE_MEM_DEFAULT, false, 16, 32_768, 1024));
}

test "a streamed GLM's load-time hot-cache budget fits the bill's hot-cache term; an unstreamed one keeps one session" {
    // Bar: with entries at the budget, a second request's live set (its billed KV + the resident entry) stays in the decode room.
    const t = std.testing;
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const term = @import("glm5_bill.zig").GLM5_HOT_CACHE_BYTES;
    const GB: u64 = 1 << 30;
    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    defer clearResolvedPrefixCacheMem();
    memory_ceiling.overrides().static_ceiling = 400 * GB;
    memory_ceiling.overrides().device_working_set = 400 * GB;
    memory_ceiling.overrides().machine_free = .{ .idle = 300 * GB, .request = 300 * GB };

    var table: StreamedProbe.abi.ModelTable = undefined;

    table.passes = null;
    table.bill = &StreamedProbe.empty;
    table.cache = &.{};
    var binding: @import("../plugin/config.zig").Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var glm = glm5TestConfig();
    glm.ctx_override = 262_144;
    glm.plugin = &binding;
    const session = oneSessionEntryBytes(&glm, defaultKvBits(&glm), getEffectiveContextLength(&glm), pinPrefillChunk(&glm));
    try t.expect(session > term);
    var idle: u64 = 0;
    const streamed = prefixCacheMemForLoad(&glm, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true }, &idle);
    try t.expect(streamed <= term);
    try t.expectEqual(streamed, resolvedPrefixCacheMem());

    binding.parsed.caps.streamed_weights = false;
    try t.expectEqual(session, prefixCacheMemForLoad(&glm, PREFIX_CACHE_MEM_DEFAULT, .{ .quiet = true }, &idle));
}

test "hot-cache plan: outside plugin bill kv_per_token, fixed_slot_bytes, and prefill_attn_keys govern admission" {
    const t = std.testing;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    const Outside = struct {
        fn attnKeys(_: *const StreamedProbe.abi.Parsed, seq: u64) callconv(.c) u64 {
            return @min(seq, 512 + 128 + 1);
        }
        fn bill(_: *const StreamedProbe.abi.Parsed, _: *const StreamedProbe.abi.Shape, out: *StreamedProbe.abi.Bill) callconv(.c) void {
            out.* = .{
                .kv_per_token = 890,
                .fixed_slot_bytes = 24 * MiB,
                .prefill_attn_keys = &attnKeys,
                .prefill_bytes = &StreamedProbe.prefill,
            };
        }
    };
    var table: StreamedProbe.abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Outside.bill;
    table.cache = @import("../../../plugins/deepseek_v41/plugin.zig").table.cache;
    var binding: @import("../plugin/config.zig").Binding = .{
        .table = &table,
        .outside = true,
        .parsed = .{ .caps = .{ .streamed_weights = true, .owns_decode_state = true } },
    };
    binding.readBillTerms();

    var cfg: model_mod.ModelConfig = .{
        .model_type = "sushi_deepseek_v41",
        .num_hidden_layers = 40,
        .num_attention_heads = 64,
        .num_key_value_heads = 1,
        .head_dim = 512,
        .max_position_embeddings = 1_048_576,
    };
    cfg.plugin = &binding;

    try t.expectEqual(@as(u64, 890), cfg.kvBytesPerToken());
    try t.expectEqual(@as(u64, 641), cfg.prefillAttnKeys(262_144));
    try t.expectEqual(@as(u64, 24 * MiB), slotFixedKvBytes(&cfg, 16, 8192));
    try t.expectEqual(@as(u64, 890 * 262_144 + 24 * MiB), oneSessionEntryBytes(&cfg, 16, 262_144, 8192));

    // At 256k context on a 225 GiB ceiling with ~147 GiB resident, 890 B/tok (~246 MiB)
    // keeps the full 8 GiB hot-cache budget instead of clamping to 0 MB under the 81,920 B/tok fallback.
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const saved = memory_ceiling.overrides().*;
    defer memory_ceiling.overrides().* = saved;
    defer clearResolvedPrefixCacheMem();
    memory_ceiling.overrides().static_ceiling = 225 * GiB;
    memory_ceiling.overrides().device_working_set = 225 * GiB;
    memory_ceiling.overrides().machine_free = .{ .idle = 78 * GiB, .request = 78 * GiB };
    cfg.ctx_override = 262_144;
    var idle: u64 = 0;
    try t.expectEqual(8 * GiB, prefixCacheMemForLoad(&cfg, 8 * GiB, .{ .quiet = true }, &idle));
}
