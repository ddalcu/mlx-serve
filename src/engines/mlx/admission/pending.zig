//! Admission of pending requests: the live-memory hold and the single-flight pending tick.

const std = @import("std");
const system = @import("../../../sdk/util/system.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const holdsForMemory = @import("../batching/verdict.zig").holdsForMemory;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const liveDecodingCount = @import("../batching/verdict.zig").liveDecodingCount;
const prefix_cache_mod = @import("../cache/prefix_cache.zig");
const HotPrefixCache = prefix_cache_mod.HotPrefixCache;
const model_mod = @import("../../../sdk/config/model.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("../scheduler.zig");

const NumbersFn = @TypeOf(scheduler_mod.prefill_admission_numbers.?);

const HoldProbe = struct {
    sch: *Scheduler,
    slot: *const Slot,
    cfg: *const model_mod.ModelConfig,
    numbers_fn: NumbersFn,
    live: usize,
    last_need: u64 = 0,
    last_active: u64 = 0,
    last_evict_active: u64 = 0,

    /// `credit` stands in for memory an eviction could return: it only decides whether evicting is worth trying, never the verdict.
    fn fitsWithCredit(self: *HoldProbe, credit: u64) bool {
        const bill = self.numbers_fn(self.cfg, self.slot.full_prompt.len, self.slot.max_tokens, self.slot.cache.config, self.slot.enable_mtp);
        const active_now = system.memoryNow().active;
        self.last_need = bill[0];
        self.last_active = active_now;
        return admissionFits(bill[0], bill[1] +| credit, self.sch.promise_ledger.outstanding(active_now), self.sch.gen_reserve_bytes, self.live);
    }

    fn fitsNow(ctx: ?*anyopaque) bool {
        const self: *HoldProbe = @ptrCast(@alignCast(ctx.?));
        const active_now = system.memoryNow().active;
        if (active_now < self.last_evict_active) {
            self.sch.promise_ledger.base_active -|= self.last_evict_active - active_now;
            self.last_evict_active = active_now;
        }
        return self.fitsWithCredit(0);
    }
};

fn reclaimableFor(hc: *const HotPrefixCache, prompt_tokens: []const u32) struct { bytes: u64, pinned_used: ?u64 } {
    var pinned_bytes: u64 = 0;
    var pinned_used: ?u64 = null;
    var checked_out: u64 = 0;
    for (hc.entries.items) |*e| {
        if (e.checked_out_by != null) {
            checked_out += e.kv_bytes;
            continue;
        }
        const max_shared = @min(e.tokens.len, prompt_tokens.len);
        var shared: usize = 0;
        while (shared < max_shared and e.tokens[shared] == prompt_tokens[shared]) shared += 1;
        if (shared < prefix_cache_mod.MIN_CANCELLED_COMMIT_TOKENS) continue;
        if (pinned_used == null or e.kv_bytes > pinned_bytes) {
            pinned_bytes = e.kv_bytes;
            pinned_used = e.last_used;
        }
    }
    return .{ .bytes = hc.residentBytes() -| checked_out -| pinned_bytes, .pinned_used = pinned_used };
}

/// With company and no room, evict LRU entries from the requesting model's hot cache (protecting the warm match
/// `reclaimableFor` pins, never a stale `last_restored_used` from an earlier request) and decide on the memory
/// actually freed, never on credit.
fn holdsAfterEviction(cache: ?*HotPrefixCache, prompt: []const u32, probe: *HoldProbe, evicted: *bool) bool {
    evicted.* = false;
    const has_company = probe.live > 0 or probe.sch.gen_reserve_bytes > 0;
    if (!holdsForMemory(probe.fitsWithCredit(0), has_company)) return false;
    const hc = cache orelse return true;
    const rec = reclaimableFor(hc, prompt);
    if (!probe.fitsWithCredit(rec.bytes)) return true;
    const saved_restored = hc.last_restored_used;
    defer hc.last_restored_used = saved_restored;
    hc.last_restored_used = rec.pinned_used;
    probe.last_evict_active = system.memoryNow().active;
    const report = hc.evictLruToAdmit(prompt.len, probe, HoldProbe.fitsNow, rec.pinned_used != null);
    evicted.* = report.entries > 0;
    return !report.admitted;
}

/// Cold bill against live memory; the gated arch runs its own warm pass inside `runPrefill`.
pub fn slotHoldsForMemory(sch: *Scheduler, slot: *Slot) bool {
    const cfg = slot.model.config orelse return false;
    if (cfg.longCtxGated()) return false;
    if (slot.model.transformer == null) return false;
    const numbers_fn = scheduler_mod.prefill_admission_numbers orelse return false;
    // A prefill hosting a nested admission holds memory but is in no list: it is company too.
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null);
    if (live == 0) sch.promise_ledger = .{};
    var probe: HoldProbe = .{
        .sch = sch,
        .slot = slot,
        .cfg = cfg,
        .numbers_fn = numbers_fn,
        .live = live,
    };
    var evicted = false;
    const held = holdsAfterEviction(slot.model.prefix_cache, slot.full_prompt, &probe, &evicted);
    if (evicted) scheduler_mod.publishHotCacheResidency(sch);
    if (!held) {
        if (slot.memory_promised == 0) {
            slot.memory_promised = probe.last_need;
            sch.promise_ledger.admit(probe.last_need, probe.last_active);
        }
        return false;
    }
    if (!slot.memory_hold_logged) {
        slot.memory_hold_logged = true;
        log.info("[admission] held: {d} tokens do not fit beside {d} live request(s) and {d} MB of media job; waiting for one to finish\n", .{ slot.full_prompt.len, live, sch.gen_reserve_bytes >> 20 });
    }
    return true;
}

pub fn releasePromise(sch: *Scheduler, slot: *Slot) void {
    sch.promise_ledger.release(slot.memory_promised);
    slot.memory_promised = 0;
}

/// One pending-drain candidate (or live decoding slot), reduced to what
/// admission needs: an opaque model identity + the exclusive-decode bit.
pub const AdmitCand = struct { model: usize, exclusive: bool };

/// FIFO admission for one drain tick. An EXCLUSIVE candidate admits only if
/// no EXCLUSIVE `active` slot (live decoding) holds its model and no earlier
/// admitted exclusive candidate claimed it this tick
/// (a same-tick sibling is not in `decoding` yet — the claim covers the
/// window). Non-exclusive candidates always admit — no head-of-line
/// blocking behind a held exclusive request. Writes admitted candidate
/// indices to `out` (queue order preserved), returns the count. Held
/// candidates stay where they are and retry next tick; no release
/// bookkeeping exists — the busy signal IS presence in `decoding`.
pub fn admitPendingTick(cands: []const AdmitCand, active: []const AdmitCand, out: []usize) usize {
    var n: usize = 0;
    outer: for (cands, 0..) |c, i| {
        if (n >= out.len) break;
        if (c.exclusive) {
            for (active) |a| if (a.exclusive and a.model == c.model) continue :outer;
            for (out[0..n]) |j| {
                if (cands[j].exclusive and cands[j].model == c.model) continue :outer;
            }
        }
        out[n] = i;
        n += 1;
    }
    return n;
}

// ── tests ──

test "admitPendingTick: per-slot exclusivity (qwen4 MTP slot) blocks only its own class" {
    const A: usize = 0xA0;
    var out: [16]usize = undefined;
    // An MTP candidate beside a live PLAIN slot on the same model admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
    // An MTP candidate beside a live MTP slot holds.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // A plain candidate beside a live MTP slot admits.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = false }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
    }
}

test "admitPendingTick: exclusive single-flight FIFO contract" {
    const A: usize = 0xA0;
    const B: usize = 0xB0;
    var out: [16]usize = undefined;

    // Held while a live slot on the same exclusive model is decoding — the
    // dsv4 class: a second admitted slot deinit+rebuilds the module-owned
    // dec_state at cache.step==0 and both requests then interleave on it.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 0), admitPendingTick(&cands, &active, &out));
    }
    // Admits once no live slot holds the model.
    {
        const cands = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Two exclusive candidates on the SAME model in one tick: only the
    // first admits — the tick-claim covers slots not yet in `decoding`.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = A, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
    }
    // Distinct exclusive models admit independently.
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = B, .exclusive = true },
        };
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &out));
        try testing.expectEqual(@as(usize, 0), out[0]);
        try testing.expectEqual(@as(usize, 1), out[1]);
    }
}

test "admitPendingTick: non-exclusive concurrency and queue order preserved" {
    const A: usize = 0xA0;
    const L: usize = 0x10;
    var out: [16]usize = undefined;

    // Non-exclusive candidates (laguna/hy3: per-slot state) admit freely
    // even beside live slots — their serial-tick interleave is safe.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = L, .exclusive = false }};
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &active, &out));
    }
    // A held exclusive candidate must not head-of-line-block a later
    // candidate on another model (requests for OTHER models keep flowing).
    {
        const cands = [_]AdmitCand{
            .{ .model = A, .exclusive = true },
            .{ .model = L, .exclusive = false },
        };
        const active = [_]AdmitCand{.{ .model = A, .exclusive = true }};
        try testing.expectEqual(@as(usize, 1), admitPendingTick(&cands, &active, &out));
        try testing.expectEqual(@as(usize, 1), out[0]);
    }
    // `out` caps the admitted count (mirrors to_prefill's 16), in order.
    {
        const cands = [_]AdmitCand{
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
            .{ .model = L, .exclusive = false },
        };
        var small: [2]usize = undefined;
        try testing.expectEqual(@as(usize, 2), admitPendingTick(&cands, &.{}, &small));
        try testing.expectEqual(@as(usize, 0), small[0]);
        try testing.expectEqual(@as(usize, 1), small[1]);
    }
}

test "holdsAfterEviction: evicts reclaimable hot cache to admit beside live requests, holds without room" {
    const mlx = @import("../../../mlx/ffi.zig");
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const KVCache = @import("../transformer.zig").KVCache;
    const KVQuantConfig = @import("../transformer.zig").KVQuantConfig;
    const s = mlx.gpuStream();

    var sibling_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sibling_k);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0, 6144 * 512, 1.0, .float16, s));
        try mlx.check(mlx.mlx_reshape(&sibling_k, flat, &[_]c_int{ 1, 1, 6144, 512 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(sibling_k));
    }

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    {
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        const shape = [_]c_int{ 1, 1, 4096, 256 };
        var fk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fk);
        var fv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fv);
        try mlx.check(mlx.mlx_arange(&fk, 0, 4096 * 256, 1.0, .float16, s));
        try mlx.check(mlx.mlx_arange(&fv, 1, 4096 * 256 + 1, 1.0, .float16, s));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_reshape(&k, fk, &shape, 4, s));
        try mlx.check(mlx.mlx_reshape(&v, fv, &shape, 4, s));
        var view = try cache.update(0, k, v, s, 0);
        view.deinit();
        try mlx.check(mlx.mlx_array_eval(cache.entries[0].keys));
        try mlx.check(mlx.mlx_array_eval(cache.entries[0].values));
        var cached_toks: [256]u32 = undefined;
        for (&cached_toks, 0..) |*t, i| t.* = @intCast(i + 10);
        _ = try hc.commit(&cache, &cached_toks, false);
    }
    const reclaimable = hc.reclaimableBytesFor(&.{ 99, 98, 97, 96 });
    try testing.expect(reclaimable > 0);

    var sch: Scheduler = undefined;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    var slot: Slot = undefined;
    var prompt = [_]u32{ 99, 98, 97, 96 };
    slot.full_prompt = &prompt;
    slot.max_tokens = 16;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = KVQuantConfig.dense };
    slot.enable_mtp = true;

    const Fake = struct {
        var active_before: u64 = 0;
        fn numbers(_: *const model_mod.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: bool) [2]u64 {
            // `avail` rises only by the actual live MLX bytes freed from `active`.
            const freed = active_before -| system.memoryNow().active;
            return .{ 1 << 20, (1 << 20) + @import("../scheduler/params.zig").SIBLING_MARGIN_BYTES - 1 + freed };
        }
    };
    const active_before = system.memoryNow().active;
    Fake.active_before = active_before;
    const cfg: model_mod.ModelConfig = .{};
    var probe: HoldProbe = .{ .sch = &sch, .slot = &slot, .cfg = &cfg, .numbers_fn = &Fake.numbers, .live = 1 };

    // Stale `last_restored_used` from an earlier finished request must not block eviction, and a populated
    // `PromiseLedger` adjusts `base_active` downward as hot-cache bytes leave `active`.
    sch.promise_ledger = .{ .base_active = active_before -| reclaimable, .promised = reclaimable };
    const base_before = sch.promise_ledger.base_active;
    hc.last_restored_used = hc.entries.items[0].last_used;
    var evicted = false;
    try testing.expect(!holdsAfterEviction(&hc, slot.full_prompt, &probe, &evicted));
    try testing.expect(evicted);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expect(sch.promise_ledger.base_active < base_before);
    // With an empty cache and no reclaimable bytes, a tight request still holds.
    sch.promise_ledger = .{};
    const Tight = struct {
        fn numbers(_: *const model_mod.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: bool) [2]u64 {
            return .{ 1 << 20, 0 };
        }
    };
    probe.numbers_fn = &Tight.numbers;
    try testing.expect(holdsAfterEviction(&hc, slot.full_prompt, &probe, &evicted));
    try testing.expect(!evicted);
}

test "holdsAfterEviction: protects warm-match entry for prompt instead of stale last_restored_used" {
    const mlx = @import("../../../mlx/ffi.zig");
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const KVCache = @import("../transformer.zig").KVCache;
    const KVQuantConfig = @import("../transformer.zig").KVQuantConfig;
    const s = mlx.gpuStream();

    var sibling_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sibling_k);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_arange(&flat, 0, 6144 * 512, 1.0, .float16, s));
        try mlx.check(mlx.mlx_reshape(&sibling_k, flat, &[_]c_int{ 1, 1, 6144, 512 }, 4, s));
        try mlx.check(mlx.mlx_array_eval(sibling_k));
    }

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var match_toks: [256]u32 = undefined;
    var other_toks: [256]u32 = undefined;
    for (&match_toks, &other_toks, 0..) |*m, *o, i| {
        m.* = @intCast(i + 100);
        o.* = @intCast(i + 1000);
    }
    for ([_][]const u32{ &match_toks, &other_toks }) |toks| {
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        const shape = [_]c_int{ 1, 1, 256, 64 };
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_ones(&k, &shape, 4, .float16, s));
        var view = try cache.update(0, k, k, s, 0);
        view.deinit();
        try mlx.check(mlx.mlx_array_eval(cache.entries[0].keys));
        try mlx.check(mlx.mlx_array_eval(cache.entries[0].values));
        _ = try hc.commit(&cache, toks, false);
    }
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    // Stale `last_restored_used` points to `other_toks` (newer), while `prompt` matches `match_toks` (older).
    hc.last_restored_used = hc.entries.items[1].last_used;

    var sch: Scheduler = undefined;
    sch.promise_ledger = .{};
    sch.gen_reserve_bytes = 0;
    var slot: Slot = undefined;
    slot.full_prompt = &match_toks;
    slot.max_tokens = 16;
    slot.cache = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = KVQuantConfig.dense };
    slot.enable_mtp = true;

    const Fake = struct {
        var hc_ptr: *HotPrefixCache = undefined;
        fn numbers(_: *const model_mod.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: bool) [2]u64 {
            const freed: u64 = if (hc_ptr.entryCount() == 1) 1 << 30 else 0;
            return .{ 1 << 20, (1 << 20) + @import("../scheduler/params.zig").SIBLING_MARGIN_BYTES - 1 + freed };
        }
    };
    Fake.hc_ptr = &hc;
    const cfg: model_mod.ModelConfig = .{};
    var probe: HoldProbe = .{ .sch = &sch, .slot = &slot, .cfg = &cfg, .numbers_fn = &Fake.numbers, .live = 1 };
    var evicted = false;
    try testing.expect(!holdsAfterEviction(&hc, slot.full_prompt, &probe, &evicted));
    try testing.expect(evicted);
    // `other_toks` was evicted; `match_toks` survived.
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqualSlices(u32, &match_toks, hc.entries.items[0].tokens);
}
