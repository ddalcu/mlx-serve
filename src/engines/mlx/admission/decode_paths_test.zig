//! The decode area's paths of the claims map, on real MLX buffers and MLX's allocator accounts (Metal: these tests run
//! under the box's GPU lock, filter "decode path"). A rig builds a scheduler whose reserve reads a fixed ceiling and
//! records through the patched allocator, and slots over real KV buffers.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const mlx = @import("../../../mlx/ffi.zig");
const mlx_accounts = @import("../../../mlx/accounts.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const reserve_mod = @import("reserve.zig");
const reserve_live = @import("reserve_live.zig");
const recorder_mlx = @import("recorder_mlx.zig");
const steps = @import("steps.zig");
const pending = @import("pending.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const Transformer = @import("../transformer.zig").Transformer;
const KVCache = @import("../transformer.zig").KVCache;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const Generator = @import("../generate/generator.zig").Generator;

const metal = builtin.os.tag == .macos;
const mib: u64 = 1 << 20;
const gib: u64 = 1 << 30;

/// A scheduler with a reserve over MLX's allocator accounts and a fixed ceiling (no pool room), and one unpriced model.
const Rig = struct {
    ceiling: u64,
    bound: reserve_live.Bound,
    sch: Scheduler,
    cfg: model_mod.ModelConfig,
    xfm: Transformer,
    model: LoadedModel,

    fn readFn(ctx: ?*anyopaque, _: u64) reserve_mod.Live {
        const r: *Rig = @ptrCast(@alignCast(ctx.?));
        return .{ .ceiling = r.ceiling };
    }

    fn init(r: *Rig, ceiling: u64) void {
        r.ceiling = ceiling;
        r.bound = .{ .reserve = .init(.{ .ctx = r, .read = readFn, .recorder = recorder_mlx.recorder() }) };
        r.sch = undefined;
        r.sch.allocator = testing.allocator;
        r.sch.io = testing.io;
        r.sch.queue_mu = .init;
        r.sch.reserve = &r.bound;
        r.cfg = std.mem.zeroes(model_mod.ModelConfig);
        r.xfm = undefined;
        r.xfm.s = mlx.gpuStream();
        r.xfm.plugin = null;
        r.model = undefined;
        r.model.transformer = &r.xfm;
        r.model.config = &r.cfg;
        r.model.account = 0;
        r.model.step_account = 0;
    }

    fn deinit(r: *Rig) void {
        _ = mlx.mlx_stream_free(r.xfm.s);
    }

    fn rs(r: *Rig) *reserve_mod.Reserve {
        return &r.bound.reserve;
    }

    /// An account opened clean (the recorder's slot may hold an earlier test's figures).
    fn open(r: *Rig, kind: @import("accounts.zig").Kind) reserve_mod.Handle {
        const h = r.rs().open(kind).?;
        _ = mlx_accounts.close(h.index, @import("accounts.zig").unscoped);
        return h;
    }
};

/// A slot of the rig's model with a decoding record over its own keep account.
fn initSlot(r: *Rig, slot: *Slot, prompt: []u32) void {
    slot.* = undefined;
    slot.model = &r.model;
    slot.full_prompt = prompt;
    slot.completion_tokens = 0;
    slot.max_tokens = 1024;
    slot.module_kv_cap = 0;
    slot.legacy_gen = null;
    slot.ssm_entries = null;
    slot.state_shared_step = null;
    slot.memory_hold_logged = false;
    slot.enable_mtp = false;
    slot.enable_pld = false;
    slot.enable_drafter = false;
    slot.prefill_checkpoints = null;
    slot.checked_out_restore = false;
    slot.entry_loans = @splat(.none);
    slot.ctx = undefined;
    slot.ctx.plugin_slot = 0;
    slot.rec = .{ .keep = r.open(.keep) };
    r.rs().admit(&slot.rec, .{}, .decode);
}

/// A cache of `full` full-attention layers and `rings` sliding-ring layers, each [1, heads, cap, dim] f16 K and V,
/// written to capacity, its buffers allocated in account `h`.
fn fullCache(s: mlx.mlx_stream, h: reserve_mod.Handle, full: u32, rings: u32, cap: c_int, heads: c_int, dim: c_int) !KVCache {
    var c = try KVCache.init(testing.allocator, full + rings);
    errdefer c.deinit();
    const prev = mlx_accounts.enter(h.index);
    defer mlx_accounts.leave(prev);
    const shape = [_]c_int{ 1, heads, cap, dim };
    for (c.entries, 0..) |*e, i| {
        inline for (.{ &e.keys, &e.values }) |buf| {
            _ = mlx.mlx_array_free(buf.*);
            buf.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(buf, &shape, 4, .float16, s));
            try mlx.check(mlx.mlx_array_eval(buf.*));
        }
        e.initialized = true;
        e.offset = @intCast(cap);
        if (i >= full) {
            e.keep = @intCast(@divTrunc(cap, 2));
            e.window = e.keep;
        }
    }
    c.step = @intCast(cap);
    return c;
}

fn layerBytes(cap: u64, heads: u64, dim: u64) u64 {
    return 2 * heads * cap * dim * 2;
}

test "decode path A18: a sliding ring's regrow is a claim, made outside the step one layer at a time" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    var prompt: [512]u32 = @splat(0);
    var slot: Slot = undefined;
    initSlot(&r, &slot, &prompt);
    // Four sliding layers at their capacity: the next step regrows every ring.
    slot.cache = try fullCache(r.xfm.s, slot.rec.keep, 0, 4, 512, 8, 128);
    defer slot.cache.deinit();
    const one = layerBytes(512, 8, 128);

    const plan = steps.planSlotGrow(&slot, 0) orelse return error.NoGrowPlanned;
    // The claim: what the rings hold past their old buffers, and ONE old ring layer while it is copied.
    try testing.expectEqual(one, plan.grow.old);
    try testing.expectEqual(plan.grow.old + slot.cache.growPlan(plan.rows).delta(), plan.grow.bytes);

    _ = mlx.mlx_clear_cache();
    var active0: usize = 0;
    _ = mlx.mlx_get_active_memory(&active0);
    _ = mlx.mlx_reset_peak_memory();
    var out: [1]*Slot = undefined;
    var active = [_]*Slot{&slot};
    const run = pending.gateDecodeGrows(&r.sch, &active, &out);
    try testing.expectEqual(@as(usize, 1), run.len);
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    // The rings regrew before the step, one layer at a time: never more than one old layer beside the new rings.
    for (slot.cache.entries) |*e| try testing.expect(e.base > 0);
    const new_total = slot.cache.heldBytes().ring;
    // A grow inside the step keeps every old ring beside the new ones (active0 + new_total); outside it, what the
    // claim prices: one layer's old buffers beside the new rings.
    const bound = active0 - 4 * one + new_total + plan.grow.old + 64 * 1024;
    if (peak > bound) std.debug.print("decode path A18: peak {d} active0 {d} one layer {d} new rings {d} bound {d}\n", .{ peak, active0, one, new_total, bound });
    try testing.expect(peak <= bound);
    try testing.expect(peak < active0 + new_total);
    // The grow's layout bytes are the slot's record's, its old layer's claim ended, and the new rings are recorded
    // in the slot's keep account.
    try testing.expectEqual(plan.grow.bytes - plan.grow.old, slot.rec.terms.persistent);
    try testing.expectEqual(@as(u64, 0), slot.rec.terms.exact);
    try testing.expect(r.rs().heldNow(slot.rec.keep) >= new_total);
}

test "decode path A11: an unpriced model's decode grow is a claim in the grow queue and waits when it does not fit" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    var prompt: [1024]u32 = @splat(0);
    var slot: Slot = undefined;
    initSlot(&r, &slot, &prompt);
    slot.cache = try fullCache(r.xfm.s, slot.rec.keep, 2, 0, 1024, 8, 128);
    defer slot.cache.deinit();
    // The room ends just past what the slot holds: its grow cannot fit.
    _ = r.rs().read();
    r.ceiling = r.rs().recorded + 1 * mib;
    var out: [1]*Slot = undefined;
    var active = [_]*Slot{&slot};
    const run = pending.gateDecodeGrows(&r.sch, &active, &out);
    // The slot sits the tick out in the grow queue; its buffers did not grow.
    try testing.expectEqual(@as(usize, 0), run.len);
    try testing.expectEqual(reserve_mod.Queue.grow, slot.rec.queue);
    for (slot.cache.entries) |*e| try testing.expectEqual(@as(usize, 1024), KVCache.bufferCapacity(e.keys));
    r.rs().unqueue(&slot.rec);
}

test "decode path A19: the DFlash context grows outside the step, inside the slot's grow claim" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    var prompt: [256]u32 = @splat(0);
    var slot: Slot = undefined;
    initSlot(&r, &slot, &prompt);
    // The trunk has room; the DFlash context is at its capacity.
    slot.cache = try fullCache(r.xfm.s, slot.rec.keep, 1, 0, 4096, 1, 64);
    slot.cache.entries[0].offset = 256;
    defer slot.cache.deinit();
    var gen: Generator = undefined;
    gen.mtp_cache = null;
    gen.ring_tail = null;
    gen.dflash_ctx = .{ .cache = try fullCache(r.xfm.s, slot.rec.keep, 2, 0, 256, 4, 128), .base_pos = 0 };
    slot.legacy_gen = gen;
    defer slot.legacy_gen.?.dflash_ctx.?.cache.deinit();
    const ctx_plan = slot.legacy_gen.?.dflash_ctx.?.cache.growPlan(@intCast(@import("price.zig").verify_rows));
    try testing.expect(ctx_plan.layers == 2);
    const plan = steps.planSlotGrow(&slot, 0) orelse return error.NoGrowPlanned;
    try testing.expectEqual(ctx_plan.delta() + ctx_plan.largest_old, plan.grow.bytes);
    var out: [1]*Slot = undefined;
    var active = [_]*Slot{&slot};
    const run = pending.gateDecodeGrows(&r.sch, &active, &out);
    try testing.expectEqual(@as(usize, 1), run.len);
    for (slot.legacy_gen.?.dflash_ctx.?.cache.entries) |*e| try testing.expect(KVCache.bufferCapacity(e.keys) > 256);
    try testing.expectEqual(ctx_plan.delta(), slot.rec.terms.persistent);
}

test "decode path A29: every decoding slot past 256 is gated; none grows outside a claim" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    const n: usize = 300;
    var prompt: [512]u32 = @splat(0);
    // One cache's buffers, shared by every slot's cache (read only: no grow is made).
    var base = try fullCache(r.xfm.s, r.open(.keep), 1, 0, 512, 1, 64);
    defer base.deinit();
    const slots = try testing.allocator.alloc(Slot, n);
    defer testing.allocator.free(slots);
    const active = try testing.allocator.alloc(*Slot, n);
    defer testing.allocator.free(active);
    const out = try testing.allocator.alloc(*Slot, n);
    defer testing.allocator.free(out);
    for (slots, active) |*s, *a| {
        initSlot(&r, s, &prompt);
        s.cache = base;
        a.* = s;
    }
    _ = r.rs().read();
    // No room for any grow.
    r.ceiling = r.rs().recorded;
    const run = pending.gateDecodeGrows(&r.sch, active, out);
    try testing.expectEqual(@as(usize, 0), run.len);
    for (slots) |*s| {
        try testing.expectEqual(reserve_mod.Queue.grow, s.rec.queue);
        r.rs().unqueue(&s.rec);
    }
}

test "decode path A12: an unpriced slot's verify copy is claimed at the bytes of the buffers it copies, in its decode class" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    r.cfg.spec_facts.known = true;
    var prompt: [2048]u32 = @splat(0);
    var slot: Slot = undefined;
    initSlot(&r, &slot, &prompt);
    // PLD: every verify snapshots the KV.
    slot.enable_pld = true;
    try testing.expect(@import("../spec/wiring.zig").slotSpec(&slot).verify_snapshot);
    slot.cache = try fullCache(r.xfm.s, slot.rec.keep, 4, 0, 2048, 8, 128);
    defer slot.cache.deinit();
    steps.claimVerifyCopy(&r.sch, &slot);
    try testing.expectEqual(4 * layerBytes(2048, 8, 128), slot.rec.terms.decode);
    // A copy that does not fit is never made: the slot decodes without speculation.
    var gen: Generator = undefined;
    gen.spec_disabled_runtime = false;
    var other: Slot = undefined;
    initSlot(&r, &other, &prompt);
    other.enable_pld = true;
    other.cache = slot.cache;
    other.legacy_gen = gen;
    _ = r.rs().read();
    r.ceiling = r.rs().recorded + 1 * mib;
    steps.claimVerifyCopy(&r.sch, &other);
    try testing.expectEqual(@as(u64, 0), other.rec.terms.decode);
    try testing.expect(other.legacy_gen.?.spec_disabled_runtime);
}

test "decode path A20: a plugin hook for one slot allocates in that slot's keep account" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    var prompt: [16]u32 = @splat(0);
    var slot: Slot = undefined;
    initSlot(&r, &slot, &prompt);
    const work = r.open(.work);
    _ = mlx.mlx_clear_cache();
    // The hook is called from a prompt's work scope; what it allocates is still the slot's keep account's.
    const prev = mlx_accounts.enter(work.index);
    defer mlx_accounts.leave(prev);
    var a = mlx.mlx_array_new();
    {
        const ks = steps.enterKeepOf(&slot);
        defer ks.leave();
        const shape = [_]c_int{ 1024, 1024 };
        try mlx.check(mlx.mlx_zeros(&a, &shape, 2, .float32, r.xfm.s));
        try mlx.check(mlx.mlx_array_eval(a));
    }
    defer _ = mlx.mlx_array_free(a);
    // The array's buffer, and the scalar MLX builds for the fill.
    const held = r.rs().heldNow(slot.rec.keep);
    try testing.expect(held >= 4 * mib and held < 4 * mib + 16 * 1024);
    try testing.expectEqual(@as(u64, 0), r.rs().heldNow(work));
}

// ── the estimator, the classes and the widths ──

const prefill_chunk = @import("prefill_chunk.zig");
const admit = @import("admit.zig");
const context = @import("context.zig");
const Fixture = reserve_mod.Fixture;
const Terms = reserve_mod.Terms;

/// A dense 7B-class shell, unpriced (no plugin bill), not long-context gated.
fn denseCfg() model_mod.ModelConfig {
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "llama";
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 8192;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    return cfg;
}

test "decode path A03: a prompt that fits by less than 2 GiB beside a decoding slot starts" {
    var f = Fixture.init(40 * gib);
    defer f.deinit();
    var rs = f.reserve();
    // A decoding slot holding all it priced: 20 GiB.
    const ka = rs.open(.keep).?;
    var a: reserve_mod.Record = .{ .keep = ka };
    rs.admit(&a, .{ .persistent = 20 * gib }, .decode);
    _ = f.allocIn(ka, 20 * gib);
    // A prompt whose working set at 5/4 leaves 1.25 GiB of the room: no margin beside the slot is added.
    var p: reserve_mod.Record = .{};
    try testing.expectEqual(reserve_mod.Verdict.start, rs.check(&p, .{ .prompt = 15 * gib }, .prompt, .new_work).verdict);
    try testing.expectEqual(20 * gib + reserve_mod.withMargin(15 * gib), rs.need(&p, .{ .prompt = 15 * gib }, .prompt, .new_work));
    // The decode class of a priced slot carries no margin of its own beyond the one 5/4 (decode_held is one step's
    // working set, not a margin).
    try testing.expectEqual(reserve_mod.withMargin(2 * gib), (Terms{ .decode = 2 * gib }).reserved(.decode));
}

test "decode path A10: an unpriced slot's prompt working set is its prompt class and ends at decode start" {
    const cfg = denseCfg();
    const t = admit.prefillTermsAt(&cfg, 8192, 1024, .dense, .{}, 2048);
    // The estimate in classes: the kept part and the prompt's working set apart.
    try testing.expect(t.terms.estimate > 0);
    try testing.expect(t.terms.prompt > 0);
    try testing.expectEqual(@as(u64, 0), t.terms.persistent);
    var f = Fixture.init(100 * gib);
    defer f.deinit();
    var rs = f.reserve();
    var r: reserve_mod.Record = .{};
    rs.admit(&r, t.terms, .prompt);
    _ = rs.read();
    const in_prompt = rs.need(null, .{}, .prompt, .running);
    rs.enterDecode(&r);
    _ = rs.read();
    // At decode start the prompt's working set stops counting; the kept part stays.
    try testing.expectEqual(in_prompt - reserve_mod.withMargin(t.terms.estimate + t.terms.prompt) + reserve_mod.withMargin(t.terms.estimate), rs.need(null, .{}, .prompt, .running));
}

test "decode path A14: only an unpriced model whose estimate is empty is refused; no attention heads is not enough" {
    // No attention heads named, but KV and state a token: an estimate, served.
    var heads0 = denseCfg();
    heads0.num_attention_heads = 0;
    try testing.expect(!prefill_chunk.unpricedEstimateEmpty(&heads0));
    try testing.expect(admit.prefillTermsNow(&heads0, 4096, 256, .dense, .{}).terms.at(.prompt) > 0);
    // Nothing a token and nothing a slot: the estimate would reserve nothing its requests keep. Refused by name.
    var empty = denseCfg();
    empty.num_attention_heads = 0;
    empty.num_key_value_heads = 0;
    empty.head_dim = 0;
    try testing.expect(prefill_chunk.unpricedEstimateEmpty(&empty));
    const ok = denseCfg();
    try testing.expect(!prefill_chunk.unpricedEstimateEmpty(&ok));
}

test "decode path A16: a prompt whose tail merges into its last chunk is priced at that forward's rows" {
    const cfg = denseCfg();
    // 1,023 rows at width 512: the loop absorbs the 511-row tail, one forward of the whole prompt.
    const narrow = prefill_chunk.unpricedEstimate(&cfg, 1023, 64, 16, 512, .{});
    const whole = prefill_chunk.unpricedEstimate(&cfg, 1023, 64, 16, 1023, .{});
    try testing.expectEqual(whole.prompt, narrow.prompt);
    try testing.expectEqual(@as(u64, 1023), @import("../generate/prefill_chunk.zig").widestForward(512, 1023, false));
    // A tail of 512 rows or more runs as its own chunk: the width stands.
    try testing.expectEqual(@as(u64, 588), @import("../generate/prefill_chunk.zig").widestForward(512, 1100, false));
}

test "decode path A23: the unpriced context sizer advertises the longest prompt admission's estimate admits" {
    const cfg = denseCfg();
    const budget: u64 = 6 * gib;
    const ctx = context.estimateContextFor(&cfg, 16, 2048, budget, 0);
    try testing.expect(ctx > 1024);
    // The guard and the one check read the same estimate: the advertised length fits, one more token does not.
    try testing.expect(prefill_chunk.prefillNeededAtChunk(&cfg, ctx, 1, 16, 2048, .{}) <= budget);
    try testing.expect(prefill_chunk.prefillNeededAtChunk(&cfg, ctx + 1, 1, 16, 2048, .{}) > budget);
}

test "decode path A08: admission steps down to the widest width that fits, the pinned width only its ceiling" {
    var f = Fixture.init(20 * gib);
    defer f.deinit();
    var rs = f.reserve();
    const pr = rs.open(.process).?;
    _ = f.allocIn(pr, 12 * gib);
    var r: reserve_mod.Record = .{};
    // The pinned width's working set does not fit beside what is held; the next rung down does.
    const widths = [_]Terms{ .{ .persistent = 2 * gib, .prompt = 8 * gib }, .{ .persistent = 2 * gib, .prompt = 4 * gib }, .{ .persistent = 2 * gib, .prompt = 2 * gib } };
    try testing.expectEqual(@as(usize, 1), steps.pickWidth(&rs, &r, &widths));
    // Nothing fits: the narrowest waits.
    const none = [_]Terms{ .{ .persistent = 9 * gib, .prompt = 8 * gib }, .{ .persistent = 9 * gib, .prompt = 4 * gib } };
    try testing.expectEqual(@as(usize, 1), steps.pickWidth(&rs, &r, &none));
    // The ladder the one check walks starts at the width the engine runs and only narrows.
    const cfg = denseCfg();
    var ladder: [8]@import("../scheduler.zig").AdmitTerms = undefined;
    const n = admit.prefillTermsLadder(&cfg, 32768, 256, .dense, .{}, &ladder);
    try testing.expect(n >= 2);
    for (ladder[1..n], ladder[0 .. n - 1]) |narrower, wider| {
        try testing.expect(narrower.chunk < wider.chunk);
        try testing.expect(narrower.terms.prompt <= wider.terms.prompt);
    }
}

test "decode path A15: a widen at a chunk boundary is a claim: another record's unallocated claim is not room" {
    var f = Fixture.init(20 * gib);
    defer f.deinit();
    var rs = f.reserve();
    // A decoding slot's 6 GiB verify copy is claimed and not yet allocated: live memory would read it as free.
    var dec: reserve_mod.Record = .{};
    rs.admit(&dec, .{ .decode = 6 * gib }, .decode);
    var p: reserve_mod.Record = .{};
    rs.admit(&p, .{ .prompt = 2 * gib }, .prompt);
    // 2 + 6 = 8 GiB claimed at 5/4 is 10; a widen to 8 GiB (+6) would need 17.5 of 20... it fits:
    try testing.expect(steps.widenFits(&rs, &p, 8 * gib));
    try testing.expectEqual(8 * gib, p.terms.prompt);
    // ...a widen to 11 GiB would need 21.25: refused, though nothing is allocated yet.
    try testing.expect(!steps.widenFits(&rs, &p, 11 * gib));
    try testing.expectEqual(8 * gib, p.terms.prompt);
}

test "decode path A31: the pool room reads the one limit the engine set, a plugin's raise included" {
    const state = @import("../../../mlx/state.zig");
    const ceiling = @import("../../../host/registry/memory_ceiling.zig");
    const before = state.poolLimit();
    const base = state.setPoolLimit(2 * gib);
    defer _ = state.setPoolLimit(if (before != 0) before else base);
    try testing.expectEqual(2 * gib, ceiling.poolLimitNow());
    // A media plugin's raise for its job: the room reads the raised limit, then the one put back.
    const raise = state.raisePool(16 * gib);
    try testing.expectEqual(16 * gib, ceiling.poolLimitNow());
    raise.restore();
    try testing.expectEqual(2 * gib, ceiling.poolLimitNow());
}

test "decode path A07: every width's claim carries the request's media rows beside the chunk" {
    const cfg = denseCfg();
    var ladder: [8]@import("../scheduler.zig").AdmitTerms = undefined;
    const n = admit.prefillTermsLadder(&cfg, 8192, 256, .dense, .{}, &ladder);
    var widths: [8]Terms = undefined;
    const media: u64 = 20 * 1024 * 5120 * 2;
    steps.widthClaims(ladder[0..n], 0, media, widths[0..n]);
    for (ladder[0..n], widths[0..n]) |l, w| try testing.expectEqual(l.terms.prompt + media, w.prompt);
}

// ── the plugin's own state, the decode group, the model's lazy builds ──

const abi = @import("../../../abi/plugin.zig");
const plugin_driver = @import("../plugin/driver.zig");
const sweep_mod = @import("sweep.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;

fn zerosIn(s: mlx.mlx_stream, shape: []const c_int) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_zeros(&a, shape.ptr, shape.len, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a));
    return a;
}

/// A plugin whose one array is listed under the slot id `fake_owner` (`CacheHooks.slot_arrays`).
const Fake = struct {
    var owner: u32 = 0;
    var arr: mlx.mlx_array = .{ .ctx = null };

    fn slotArrays(_: *anyopaque, slot: u32, at: u32, out: [*]abi.Array, cap: u32) callconv(.c) u32 {
        if (slot != owner or at > 0 or cap == 0 or arr.ctx == null) return 0;
        out[0] = .{ .ctx = arr.ctx };
        return 1;
    }

    const cache: abi.CacheHooks = .{ .slot_arrays = &slotArrays };
    const table: abi.ModelTable = blk: {
        var t = @import("../../../plugins/llama/plugin.zig").table;
        t.cache = &cache;
        break :blk t;
    };
};

test "decode path continue: a slot's listed plugin state parks in its model's account at close; the slot that continues it takes it" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    const model = r.open(.model);
    r.model.account = @bitCast(model);
    var dummy: u8 = 0;
    var bound: plugin_driver.Bound = .{ .table = &Fake.table, .model = &dummy };
    r.xfm.plugin = &bound;
    var prompt: [16]u32 = @splat(0);
    var a: Slot = undefined;
    initSlot(&r, &a, &prompt);
    a.cache = try KVCache.init(testing.allocator, 0);
    defer a.cache.deinit();
    a.ctx.plugin_slot = 7;
    Fake.owner = 7;
    // The plugin's drafter ring for slot 7, built in a forward's step account.
    const step = r.open(.step);
    {
        const prev = mlx_accounts.enter(step.index);
        defer mlx_accounts.leave(prev);
        Fake.arr = try zerosIn(r.xfm.s, &.{ 1024, 1024 });
    }
    defer {
        _ = mlx.mlx_array_free(Fake.arr);
        Fake.arr = .{ .ctx = null };
    }
    // The sweep after the forward: the slot's.
    sweep_mod.sweepSlot(&r.sch, &a);
    try testing.expectEqual(a.rec.keep.index, recorder_mlx.ownerOf(Fake.arr).?);
    // The slot ends, the plugin keeps the ring parked: the model's, and its accounts close without taking it.
    steps.parkToModel(&r.sch, &a, 7);
    try testing.expectEqual(model.index, recorder_mlx.ownerOf(Fake.arr).?);
    reserve_live.closeAccounts(&r.sch, a.rec);
    try testing.expectEqual(model.index, recorder_mlx.ownerOf(Fake.arr).?);
    try testing.expect(r.rs().heldNow(model) >= 4 * mib);
    // A new request continues slot 7's ring (`Forward.adopt_slot`): the plugin lists it under slot 9 now, and the
    // new slot's first sweep takes it (continue, model to keep).
    var b: Slot = undefined;
    initSlot(&r, &b, &prompt);
    b.cache = try KVCache.init(testing.allocator, 0);
    defer b.cache.deinit();
    b.ctx.plugin_slot = 9;
    Fake.owner = 9;
    sweep_mod.sweepSlot(&r.sch, &b);
    try testing.expectEqual(b.rec.keep.index, recorder_mlx.ownerOf(Fake.arr).?);
    try testing.expectEqual(@as(u64, 0), r.rs().heldNow(model));
    // The id the park reads is the slot's before its release clears it.
    b.ctx.plugin_slot = 0;
    b.legacy_gen = null;
    try testing.expectEqual(@as(u32, 0), steps.pluginSlotOf(&b));
}

test "decode path D5: an unpriced plugin's observed claim is never 0 when its listed state is empty" {
    // A slot whose keep account holds nothing (state outside MLX, or not listed): the model's own rate a token still
    // claims the headroom's rows.
    try testing.expectEqual(@as(u64, 0), steps.observedBytes(0, 512, 256));
    try testing.expectEqual(@as(u64, 256 * 4096), steps.observedClaimBytes(0, 512, 256, 4096));
    // A recorded rate above the model's is kept.
    try testing.expectEqual(@as(u64, 256 * 8192), steps.observedClaimBytes(512 * 8192, 512, 256, 4096));
    // The engine's rate for an unpriced shell is not 0.
    const cfg = denseCfg();
    try testing.expect(@import("bills.zig").sessionBytesPerToken(&cfg, 16) > 0);
}

test "decode path GDN group: the merged state is an exact claim made before the merge, in the decode class, released at the split" {
    if (comptime !metal) return error.SkipZigTest;
    const group_mod = @import("../ssm/group.zig");
    const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    r.xfm.ssm_group = .{};
    defer r.xfm.ssm_group.deinit();
    const g = &r.xfm.ssm_group;
    var prompt: [64]u32 = @splat(0);
    var slots: [2]Slot = undefined;
    var ents: [2][1]SSMCacheEntry = undefined;
    var ctxs: [2]ForwardCtx = undefined;
    var cps: [2]*ForwardCtx = undefined;
    var active: [2]*Slot = undefined;
    for (&slots, &ents, &ctxs, &cps, &active) |*s, *e, *c, *cp, *a| {
        initSlot(&r, s, &prompt);
        s.cache = try KVCache.init(testing.allocator, 0);
        const prev = mlx_accounts.enter(s.rec.keep.index);
        defer mlx_accounts.leave(prev);
        e[0] = .{ .conv_state = try zerosIn(r.xfm.s, &.{ 1, 3, 4096 }), .ssm_state = try zerosIn(r.xfm.s, &.{ 1, 16, 128, 128 }), .initialized = true };
        s.ssm_entries = e[0..];
        c.* = undefined;
        c.ssm_entries = e[0..];
        c.ssm_member_gen = group_mod.nextSsmMemberGen();
        cp.* = c;
        a.* = s;
    }
    defer for (&slots, &ents) |*s, *e| {
        s.cache.deinit();
        for (e) |*x| {
            if (x.conv_state.ctx != null) _ = mlx.mlx_array_free(x.conv_state);
            if (x.ssm_state.ctx != null) _ = mlx.mlx_array_free(x.ssm_state);
        }
    };
    const one: u64 = (3 * 4096 + 16 * 128 * 128) * 4;
    try testing.expectEqual(2 * one, steps.groupMergeBytes(g, &active));
    // No room for the merge: no claim, and the step runs the slots one at a time (no merge made).
    _ = r.rs().read();
    const ceiling = r.ceiling;
    r.ceiling = r.rs().recorded + one;
    try testing.expect(!steps.claimGroup(&r.sch, &active));
    try testing.expectEqual(@as(u64, 0), g.rec.terms.exact);
    r.ceiling = ceiling;
    // Room: the merge's bytes are the group record's exact claim before it allocates, in the decode class.
    try testing.expect(steps.claimGroup(&r.sch, &active));
    try testing.expectEqual(2 * one, g.rec.terms.exact);
    try testing.expectEqual(reserve_mod.Phase.decode, g.rec.phase);
    // The merge, in the model's step account; the step's adoption moves the merged layers to the group account.
    const kinds = [_]group_mod.SsmMergeKind{.{ .linear = true }};
    {
        const sc = steps.enterStep(&r.sch, &r.model);
        defer sc.leave();
        const bound = try group_mod.ssmBindTickState(testing.allocator, r.xfm.s, g, &cps, &kinds, true);
        for (bound.merged) |*m| {
            try mlx.check(mlx.mlx_array_eval(m.conv_state));
            try mlx.check(mlx.mlx_array_eval(m.ssm_state));
        }
    }
    steps.adoptGroups(&r.sch, &r.model);
    const gh: reserve_mod.Handle = @bitCast(g.account);
    try testing.expectEqual(gh.index, g.rec.keep.index);
    const held = r.rs().heldNow(gh);
    try testing.expect(held >= 2 * one and held < 2 * one + 64 * 1024);
    // Held and claimed are the same bytes, counted once.
    steps.settleGroup(&r.sch, &r.model);
    try testing.expect(g.rec.terms.exact <= 2 * one);
    // The same members again: a stable group merges nothing and claims nothing more.
    try testing.expectEqual(@as(u64, 0), steps.groupMergeBytes(g, &active));
    try testing.expect(steps.claimGroup(&r.sch, &active));
    try testing.expect(g.rec.terms.exact <= 2 * one);
    // The split: each member takes its row back; the group is no longer live and its claim ends.
    for (&cps) |c| try group_mod.ssmGroupReleaseCtx(g, r.xfm.s, c);
    try testing.expect(!g.live);
    steps.settleGroup(&r.sch, &r.model);
    try testing.expectEqual(@as(u64, 0), g.rec.terms.exact);
}

test "decode path model_scope: a plugin's model-level build in the host's model scope is its model's, not the forward's" {
    if (comptime !metal) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init(64 * gib);
    defer r.deinit();
    const model = r.open(.model);
    r.model.account = @bitCast(model);
    var builtin_host: @import("../../../host/plugin_host_impl.zig").Builtin = undefined;
    builtin_host.init(.{ .allocator = testing.allocator });
    defer builtin_host.deinit();
    const host = try @import("../../../sdk/host.zig").Host.of(builtin_host.host());
    const ms = host.modelScope() orelse return error.NoModelScope;
    // A prompt forward of the model: its work account, the model marked.
    const work = r.open(.work);
    const prev = mlx_accounts.enter(work.index);
    defer mlx_accounts.leave(prev);
    const mark = steps.markModel(&r.sch, &r.model);
    // qwen4_exp's QSA block constants, a model-level cache built lazily inside the forward.
    const Trunk = @import("../../../plugins/qwen4_exp/trunk.zig").Trunk;
    var t: Trunk = undefined;
    t.qsa_consts = .{};
    defer t.qsa_consts.deinit();
    t.s = r.xfm.s;
    t.model_scope = ms;
    try t.ensureQsaConsts(65536, 4);
    try mlx.check(mlx.mlx_synchronize(r.xfm.s));
    try testing.expect(r.rs().heldNow(model) >= 2 * 65536 * 4);
    try testing.expectEqual(@as(u64, 0), r.rs().heldNow(work));
    // After the scope the forward's own allocations are the forward's again.
    const x = try zerosIn(r.xfm.s, &.{ 256, 1024 });
    defer _ = mlx.mlx_array_free(x);
    try testing.expect(r.rs().heldNow(work) >= 1 * mib);
    // No model marked: the scope keeps the thread's account.
    mark.leave();
    const tok = ms.enter();
    try testing.expectEqual(work.index, mlx_accounts.current());
    ms.leave(tok);
    try testing.expectEqual(work.index, mlx_accounts.current());
}
