//! The decode side's steps through the reserve (`reserve.zig`, `reserve_live.zig`): the account every forward kind runs
//! in, the sweep after it, the decode grows of every model (made outside the graph, one layer at a time, each a claim
//! in the grow queue), the verify copy's claim, and the width a prompt is admitted at.
//!
//! Scopes. A decode, verify, drafter or MTP step of a model runs in that model's step account (`enterStep`): one
//! ticket per model, so a tick that serves several models tags each model's forwards apart. A grow and a plugin hook
//! for one slot (`AuxHooks.reserve`) run in that slot's keep account (`enterKeep`): what they allocate is the slot's
//! for good, and its held bytes are recorded, not copied from a price. After the forwards, `sweep` moves every buffer
//! behind the slot's arrays to its keep account.
//!
//! Grows. Every engine buffer that grows with the context (the trunk's full-attention KV and sliding rings, the MTP
//! head's history, the DFlash context) grows through `KVCache.growAhead` before the step that needs it, priced from the
//! buffers' own shapes (`KVCache.growPlan`): the new layout bytes past the old ones, once more when the spec path
//! copies the KV at a verify, and the largest one old layer while it is copied. A priced plugin that keeps its own KV
//! grows through `AuxHooks.reserve` at its price; an unpriced plugin that keeps its own decode state claims its next
//! reply headroom at its slot's recorded bytes per token. No slot-count limit applies.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const accounts = @import("accounts.zig");
const reserve_mod = @import("reserve.zig");
const reserve_live = @import("reserve_live.zig");
const sweep_mod = @import("sweep.zig");
const recorder_mlx = @import("recorder_mlx.zig");
const price_mod = @import("price.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const KVCache = @import("../transformer.zig").KVCache;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;

const Terms = reserve_mod.Terms;
const Reserve = reserve_mod.Reserve;
const Record = reserve_mod.Record;

// ── scopes ──

/// A model's batched decode, verify, drafter and MTP steps run in its step account until the scope leaves, and the
/// model is marked as the one whose forward runs (`markModel`).
pub fn enterStep(sch: *Scheduler, m: *LoadedModel) StepScope {
    const mark = markModel(sch, m);
    return .{ .scope = reserve_live.scopeStep(sch, m), .mark = mark };
}

pub const StepScope = struct {
    scope: accounts.Scope,
    mark: ModelMark,

    pub fn leave(s: StepScope) void {
        s.scope.leave();
        s.mark.leave();
    }
};

/// Marks `m` as the model whose forward the thread runs, so a plugin's model-level build inside it (`Host.model_scope`)
/// allocates in `m`'s account. A model without an account (no reserve) marks none.
pub fn markModel(sch: *Scheduler, m: *LoadedModel) ModelMark {
    const ms = @import("../../../mlx/model_scope.zig");
    const id: u32 = blk: {
        const rs = reserve_live.of(sch) orelse break :blk 0;
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        break :blk rs.resolve(@bitCast(m.account)) orelse 0;
    };
    return .{ .prev = ms.mark(id) };
}

pub const ModelMark = struct {
    prev: u32,

    pub fn leave(m: ModelMark) void {
        _ = @import("../../../mlx/model_scope.zig").mark(m.prev);
    }
};

/// A grow, or a plugin hook for one slot, runs in the slot's keep account until the scope leaves.
pub fn enterKeep(sch: *Scheduler, slot: *Slot) accounts.Scope {
    return reserve_live.scope(sch, slot.rec.keep);
}

/// `enterKeep` where no scheduler is at hand: the recorder's scope is the slot's keep account. A slot with no keep
/// account (no reserve) leaves the scope as it is.
pub fn enterKeepOf(slot: *const Slot) accounts.Scope {
    if (slot.rec.keep.isNone()) return accounts.Scope.enterId(recorder_mlx.recorder(), recorder_mlx.recorder().scopeGet());
    return accounts.Scope.enter(recorder_mlx.recorder(), slot.rec.keep);
}

// ── the sweep ──

/// After a forward of `slot`: the core sweep (`sweep.sweepSlot`: KV, state, checkpoints, the MTP history and the
/// plugin's per-slot arrays), then what it does not walk: the recurrent entries' side arrays (the PLE window and the
/// QSA history, their spec captures), the DFlash context, and the ring rows the slot keeps for its commit
/// (`Generator.ring_tail`).
pub fn sweep(sch: *Scheduler, slot: *Slot) void {
    if (sch.reserve == null) return;
    sweep_mod.sweepSlot(sch, slot);
    var batch: Batch = .{ .sch = sch, .slot = slot };
    if (slot.ssm_entries) |ents| if (!slot.stateShared()) batch.stateSides(ents);
    if (slot.legacy_gen) |*gen| {
        if (gen.dflash_ctx) |*dc| batch.dflash(dc);
        if (gen.ring_tail) |*t| batch.kv(t.entries);
    }
    batch.flush();
}

/// The end of a prompt, inside its work scope: the slot's arrays are evaluated there, so a state its last forward
/// left lazy (the final span runs after the chunk loop's last synchronize point) frees the graph inputs it held in
/// the work account. True when they evaluated; the caller's sweep then leaves the work account empty, a synchronize
/// point. Nothing runs after a latched MLX error.
pub fn endPrompt(sch: *Scheduler, slot: *Slot) bool {
    if (sch.reserve == null) return false;
    if (mlx.peekErrorName() != null) return false;
    sweep_mod.evalSlot(sch, slot) catch return false;
    return true;
}

/// The spec caches a prompt's chunk loop builds before its Generator holds them (the MTP head's history, the DFlash
/// context), moved to `slot`'s keep account at a chunk boundary.
pub fn sweepPromptSpec(sch: *Scheduler, slot: *Slot, mtp: ?*const @import("../generate.zig").MtpCacheRef, dflash: ?*const @import("../spec/dflash/dflash.zig").DflashCtx) void {
    if (sch.reserve == null) return;
    var batch: Batch = .{ .sch = sch, .slot = slot };
    if (mtp) |mc| switch (mc.*) {
        .qwen => |*c| batch.kv(c.entries),
        .plugin => |*r| {
            batch.kv(r.kv.entries);
            for (r.ssm) |*e| inline for (.{ e.conv_state, e.ssm_state, e.spec_state_seq, e.spec_conv_input }) |a| batch.add(a);
        },
        .qwen4 => {},
    };
    if (dflash) |dc| batch.dflash(dc);
    batch.flush();
}

const Batch = struct {
    buf: [128]accounts.Recorder.Array = undefined,
    n: usize = 0,
    sch: *Scheduler,
    slot: *Slot,

    fn add(b: *Batch, a: mlx.mlx_array) void {
        if (a.ctx == null) return;
        if (b.n == b.buf.len) b.flush();
        b.buf[b.n] = recorder_mlx.arr(a);
        b.n += 1;
    }

    fn kv(b: *Batch, entries: anytype) void {
        for (entries) |*e| {
            if (!e.initialized) continue;
            inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |a| b.add(a);
        }
    }

    fn stateSides(b: *Batch, ents: anytype) void {
        for (ents) |*e| inline for (.{ e.aux_state, e.spec_state_in, e.spec_ple_input, e.qsa_pooled, e.qsa_key_buf, e.qsa_pooled_buf, e.qsa_score_bank, e.qsa_score_buf }) |a| b.add(a);
    }

    fn dflash(b: *Batch, dc: anytype) void {
        b.kv(dc.cache.entries);
        b.add(dc.anchor);
    }

    fn flush(b: *Batch) void {
        if (b.n == 0) return;
        reserve_live.adopt(b.sch, b.slot, b.buf[0..b.n]);
        b.n = 0;
    }
};

/// A synchronize point for a forward's account (the end of a prompt chunk, the periodic pool clear, idle): it must be
/// empty once the slots it served were swept; a leftover moves to unscoped, where it still counts, and is logged.
pub fn syncPoint(sch: *Scheduler, h: reserve_mod.Handle, what: []const u8) void {
    reserve_live.syncPoint(sch, h, what);
}

// ── group accounts ──

/// After a batched step of model `m`: the merged state buffers of its persistent decode groups (the engine's and a
/// plugin trunk's, `ssm/group.zig` `PersistentSsmGroup`) move to the model's group account (`merge`). A member that
/// leaves a group gets its row back as a fresh array of its own, which the next sweep moves to its keep account
/// (`split`); a cleared group frees its buffers from the group account.
pub fn adoptGroups(sch: *Scheduler, m: *LoadedModel) void {
    const rs = reserve_live.of(sch) orelse return;
    const xfm = m.transformer orelse return;
    var groups: [2]*PersistentSsmGroup = undefined;
    var n: usize = 0;
    groups[n] = &xfm.ssm_group;
    n += 1;
    if (xfm.qwen4Trunk()) |t| {
        groups[n] = &t.ssm_group;
        n += 1;
    }
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    for (groups[0..n]) |g| {
        if (!g.live) continue;
        var h: reserve_mod.Handle = @bitCast(g.account);
        if (rs.resolve(h) == null) {
            h = rs.open(.group) orelse continue;
            g.account = @bitCast(h);
        }
        var buf: [128]accounts.Recorder.Array = undefined;
        var k: usize = 0;
        for (g.layers) |*l| {
            inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.spec_state_seq, l.spec_conv_input }) |a| if (a.ctx != null) {
                if (k == buf.len) {
                    _ = rs.move(.merge, buf[0..k], h);
                    k = 0;
                }
                buf[k] = recorder_mlx.arr(a);
                k += 1;
            };
        }
        if (k > 0) _ = rs.move(.merge, buf[0..k], h);
    }
}

const PersistentSsmGroup = @import("../ssm/group.zig").PersistentSsmGroup;

/// The persistent decode group a batched step of model `m` merges into: a plugin trunk's own, else the engine's.
fn groupOf(m: *LoadedModel) ?*PersistentSsmGroup {
    const xfm = m.transformer orelse return null;
    if (xfm.qwen4Trunk()) |t| return &t.ssm_group;
    return &xfm.ssm_group;
}

/// The bytes a merge of `group`'s slots allocates: one copy of each slot's recurrent state (the merged layers are their
/// rows concatenated; the slots keep their own). 0 when the slots keep no recurrent state, or when the live group
/// already holds exactly these members (a stable group merges nothing).
pub fn groupMergeBytes(group: *const PersistentSsmGroup, slots: []const *Slot) u64 {
    var sum: u64 = 0;
    var same = group.live and group.n == slots.len;
    for (slots, 0..) |s, i| {
        const ents = s.ssm_entries orelse continue;
        if (same and (i >= group.keys.len or group.keys[i] != @intFromPtr(ents.ptr))) same = false;
        for (ents) |*e| sum +|= @import("../ssm/entry.zig").ssmEntryBytes(e);
    }
    return if (same) 0 else sum;
}

/// Before a batched step of `slots` (one model): the merge of their recurrent state into the model's group is an
/// exact claim on the group's record, whose account then holds the merged layers. False when it does not fit beside
/// the other records: the slots then step one at a time, merging nothing.
pub fn claimGroup(sch: *Scheduler, slots: []const *Slot) bool {
    if (slots.len == 0) return true;
    const rs = reserve_live.of(sch) orelse return true;
    const g = groupOf(slots[0].model) orelse return true;
    const want = groupMergeBytes(g, slots);
    {
        sch.queue_mu.lockUncancelable(sch.io);
        defer sch.queue_mu.unlock(sch.io);
        var h: reserve_mod.Handle = @bitCast(g.account);
        if (rs.resolve(h) == null) {
            h = rs.open(.group) orelse return true;
            g.account = @bitCast(h);
        }
        g.rec.keep = h;
        g.rec.phase = .decode;
    }
    if (want <= g.rec.terms.exact) return true;
    return reserve_live.claimExact(sch, &g.rec, want - g.rec.terms.exact, .running) == .started;
}

/// After a model's decode tick: a group that split releases its claim; a live one keeps what its account holds.
pub fn settleGroup(sch: *Scheduler, m: *LoadedModel) void {
    const rs = reserve_live.of(sch) orelse return;
    const g = groupOf(m) orelse return;
    if (g.rec.terms.exact == 0) return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    if (!g.live) {
        rs.endExact(&g.rec, g.rec.terms.exact);
        rs.release(&g.rec);
        return;
    }
    const held = rs.heldNow(g.rec.keep);
    if (held < g.rec.terms.exact) rs.endExact(&g.rec, g.rec.terms.exact - held);
}

/// Idle, `queue_mu` held: no request decodes or prefills, so every model's step account must be empty; a leftover (a
/// buffer no sweep reached) moves to unscoped, where it still counts, and is logged.
pub fn syncIdleLocked(sch: *Scheduler) void {
    const rs = reserve_live.of(sch) orelse return;
    var hs: [64]reserve_mod.Handle = undefined;
    const n = rs.lruOf(.step, &hs);
    for (hs[0..n]) |h| {
        const left = rs.checkEmpty(h);
        if (left > 0) log.warn("[admission] idle: {d} KB left in a model's step account (moved to unscoped)\n", .{left >> 10});
    }
}

/// The cleanup drain, before a slot's accounts close: what the model keeps of the slot's own arrays after it ends (a
/// native drafter's ring parked for a later request to continue, a module's state another request resumes) goes to
/// the model's account (close with an heir), so it neither dies with the slot nor counts as unscoped. A later request
/// that continues it takes it with its first sweep (the continue move, model to keep). `id` is the plugin slot the
/// slot had before its release (`pluginSlotOf`, read before `releasePluginSlot` clears it).
pub fn parkToModel(sch: *Scheduler, slot: *Slot, id: u32) void {
    const rs = reserve_live.of(sch) orelse return;
    const xfm = slot.model.transformer orelse return;
    if (xfm.plugin == null or id == 0) return;
    var arrays: [64]mlx.mlx_array = undefined;
    var buf: [64]accounts.Recorder.Array = undefined;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    const model: reserve_mod.Handle = @bitCast(slot.model.account);
    if (rs.resolve(model) == null) return;
    var at: u32 = 0;
    while (true) {
        const n = plugin_driver.auxSlotArrays(xfm, id, at, &arrays);
        for (arrays[0..n], buf[0..n]) |a, *b| b.* = recorder_mlx.arr(a);
        _ = rs.move(.close_with_heir, buf[0..n], model);
        if (n < arrays.len) break;
        at += @intCast(n);
    }
}

/// The plugin slot id `slot`'s arrays are listed under (its own context's, else its Generator's), 0 when none.
pub fn pluginSlotOf(slot: *const Slot) u32 {
    if (slot.ctx.plugin_slot != 0) return slot.ctx.plugin_slot;
    if (slot.legacy_gen) |*g| return g.ctx.plugin_slot;
    return 0;
}

// ── decode grows ──

/// What a slot's next decode step needs grown before it runs, and its claim.
pub const SlotGrow = struct {
    /// The claim: `bytes` the slot holds after the grow (its new layout bytes, and the largest old layer while it is
    /// copied, `old`). `cap` is the largest full-attention capacity grown to (for the log).
    grow: price_mod.Grow,
    /// The rows the next step writes at most.
    rows: usize,
    /// The engine's own caches grow (`KVCache.growAhead`).
    engine: bool = false,
    /// How the plugin's own per-slot memory grows, and the rows it is asked or claimed for.
    module: Module = .none,
    module_cap: u64 = 0,

    pub const Module = enum {
        none,
        /// A priced plugin that keeps the slot's KV: `AuxHooks.reserve(module_cap)` in the slot's keep account.
        priced,
        /// An unpriced plugin that keeps its own decode state: a claim at the slot's recorded bytes per token.
        observed,
    };
};

/// The engine caches the next decode step of `slot` writes: the trunk's, the MTP head's history and the DFlash context.
fn engineCaches(slot: *Slot, out: *[3]*KVCache) usize {
    var n: usize = 0;
    out[n] = &slot.cache;
    n += 1;
    if (slot.legacy_gen) |*g| {
        if (g.mtp_cache) |*mc| switch (mc.*) {
            .qwen => |*c| {
                out[n] = c;
                n += 1;
            },
            .plugin => |*r| {
                out[n] = &r.kv;
                n += 1;
            },
            .qwen4 => {},
        };
        if (g.dflash_ctx) |*dc| {
            out[n] = &dc.cache;
            n += 1;
        }
    }
    return n;
}

/// The reply rows an unpriced plugin that keeps its own state claims ahead at a time: the reservation's reply headroom
/// (`KVCache.RESERVE_GEN_HEADROOM`), held to what the request may still generate, and at least one step's rows.
pub fn observedHeadroom(max_tokens: u64, generated: u64, rows: u64) u64 {
    const left = max_tokens -| generated;
    return @max(@min(left, KVCache.RESERVE_GEN_HEADROOM), rows);
}

/// PURE: an observed claim of `headroom` rows at `held` bytes over `used` rows (bytes per token from what the slot's
/// keep account records).
pub fn observedBytes(held: u64, used: u64, headroom: u64) u64 {
    if (used == 0) return 0;
    return @intCast(@min(@as(u128, held) * headroom / used, std.math.maxInt(u64)));
}

/// Whether `slot`'s model is unpriced and keeps its own decode state, and its next step passes the rows its last
/// observed claim covered.
pub fn observedClaimDue(slot: *const Slot) bool {
    const cfg = slot.model.config orelse return false;
    if (cfg.pricesRequest()) return false;
    const b = cfg.plugin orelse return false;
    if (!b.parsed.caps.owns_decode_state) return false;
    const used: u64 = @as(u64, slot.full_prompt.len) + slot.completion_tokens;
    return used + price_mod.decodeRows(cfg) > slot.module_kv_cap;
}

/// PURE: the observed claim of `headroom` rows: the slot's recorded bytes per token over them, never below `rate` (the
/// model's own bytes a token) over them, so a plugin whose recorded state is empty still claims its growth.
pub fn observedClaimBytes(held: u64, used: u64, headroom: u64, rate: u64) u64 {
    return @max(observedBytes(held, used, headroom), headroom *| rate);
}

/// What `slot`'s next step needs grown, or null. Priced and unpriced models alike; allocation-free. `keep_held` is the
/// slot's keep account's bytes (read by `keepHeldNow` when the plugin keeps its own unpriced state).
pub fn planSlotGrow(slot: *Slot, keep_held: u64) ?SlotGrow {
    _ = slot.model.transformer orelse return null;
    const cfg = slot.model.config orelse return null;
    const rows: usize = @intCast(price_mod.decodeRows(cfg));
    var sg: SlotGrow = .{ .grow = .{ .cap = 0, .bytes = 0 }, .rows = rows };
    const owns = if (cfg.plugin) |b| b.parsed.caps.owns_decode_state else false;
    const used: u64 = @as(u64, slot.full_prompt.len) + slot.completion_tokens;

    // The plugin's own per-slot memory.
    if (owns and cfg.pricesRequest()) {
        const cap = slot.module_kv_cap;
        if (cap > 0) if (price_mod.growPrice(cfg, .{ .kv_bits = price_mod.kvBitsOf(slot.cache.config), .cap = cap, .used = used, .grow_limit = slot.cache.grow_limit, .rows = rows })) |g| {
            sg.module = .priced;
            sg.module_cap = g.cap;
            sg.grow = g;
        };
    } else if (owns) {
        if (used + rows > slot.module_kv_cap) {
            const headroom = observedHeadroom(slot.max_tokens, slot.completion_tokens, rows);
            sg.module = .observed;
            sg.module_cap = used + headroom;
            // The slot's recorded bytes per token, never below the model's own rate a token (a state the plugin does
            // not list, or host mirrors outside MLX's allocator, would otherwise claim nothing).
            const rate = @import("bills.zig").sessionBytesPerToken(cfg, price_mod.kvBitsOf(slot.cache.config));
            sg.grow.bytes = observedClaimBytes(keep_held, used, headroom, rate);
            sg.grow.cap = sg.module_cap;
        }
    }

    // The engine's own caches, priced from their shapes.
    var caches: [3]*KVCache = undefined;
    const n = engineCaches(slot, &caches);
    var plan: KVCache.GrowPlan = .{};
    var copied: u64 = 0;
    for (caches[0..n], 0..) |c, i| {
        const p = c.growPlan(rows);
        if (i == 0) copied = p.delta();
        plan = plan.plus(p);
    }
    if (plan.layers > 0) {
        sg.engine = true;
        // A spec path that snapshots the trunk's KV at a verify copies its grown buffers too.
        const snapshots = @import("../spec/wiring.zig").slotSpec(slot).verify_snapshot;
        const copies: u64 = if (snapshots) copied else 0;
        const groups = price_mod.groupGrowBytes(cfg, price_mod.kvBitsOf(slot.cache.config), slot.cache.fullFacts().cap, plan.cap);
        const old = @max(@max(plan.largest_old, sg.grow.old), groups.old);
        sg.grow.bytes = (sg.grow.bytes -| sg.grow.old) +| plan.delta() +| copies +| groups.bytes +| old;
        sg.grow.old = old;
        sg.grow.cap = @max(sg.grow.cap, plan.cap);
    }
    if (!sg.engine and sg.module == .none) return null;
    return sg;
}

/// The slot's keep account's bytes, read from the recorder now; 0 without a reserve.
pub fn keepHeldNow(sch: *Scheduler, slot: *Slot) u64 {
    const rs = reserve_live.of(sch) orelse return 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return rs.heldNow(slot.rec.keep);
}

/// Makes the grow the reserve granted, in the slot's keep account: each engine cache one layer at a time
/// (`growAhead`), the priced plugin's KV through `AuxHooks.reserve`.
pub fn growSlot(sch: *Scheduler, slot: *Slot, sg: SlotGrow) !void {
    const xfm = slot.model.transformer.?;
    const ks = enterKeep(sch, slot);
    defer ks.leave();
    switch (sg.module) {
        .none => {},
        .priced => {
            const id = plugin_settle.slotId(xfm.plugin.?, &slot.ctx);
            const v = plugin_driver.auxReserve(xfm, id, sg.module_cap);
            if (!v.isOk()) return error.PluginReserveFailed;
            slot.module_kv_cap = sg.module_cap;
        },
        .observed => slot.module_kv_cap = sg.module_cap,
    }
    if (sg.engine) {
        var caches: [3]*KVCache = undefined;
        const n = engineCaches(slot, &caches);
        for (caches[0..n]) |c| _ = try c.growAhead(sg.rows, xfm.s);
    }
}

// ── the verify copy ──

/// The bytes a verify's KV snapshot copies of `slot`'s trunk cache: the buffers it writes, read from the buffers
/// themselves (their bytes at MLX's allocation size), and one copy of the engine's recurrent state.
pub fn verifyCopyBytes(slot: *const Slot) u64 {
    const held = slot.cache.heldBytes();
    var state: u64 = 0;
    if (slot.ssm_entries) |ents| for (ents) |*e| {
        state +|= @import("../ssm/entry.zig").ssmEntryBytes(e);
    };
    return held.full +| held.ring +| state;
}

/// A slot of an unpriced model starts decoding on a spec path that copies its KV at every verify (PLD, a drafter
/// round, an engine MTP round): the copy becomes its decode class, at the recorded bytes of the buffers it will copy,
/// in its model's step account (the record's `step`). When the copy does not fit beside the other records, the slot
/// decodes without speculation, so the copy is never made. A priced model's price carries the copy already.
pub fn claimVerifyCopy(sch: *Scheduler, slot: *Slot) void {
    const cfg = slot.model.config orelse return;
    if (cfg.pricesRequest()) return;
    if (!@import("../spec/wiring.zig").slotSpec(slot).verify_snapshot) return;
    const bytes = verifyCopyBytes(slot);
    const rs = reserve_live.of(sch) orelse return;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    if (decodeClassFits(rs, &slot.rec, bytes)) return;
    if (slot.legacy_gen) |*g| {
        g.spec_disabled_runtime = true;
        log.info("[admission] verify copy of {d} MB does not fit beside the other records: decoding without speculation\n", .{bytes >> 20});
    }
}

/// Caller holds `queue_mu`. The record's decode class becomes `bytes` when that fits beside every record (a running
/// record's claim); false leaves it unchanged.
pub fn decodeClassFits(rs: *Reserve, r: *Record, bytes: u64) bool {
    const add: Terms = .{ .decode = bytes -| r.terms.decode };
    if (add.decode == 0) return true;
    const c = rs.check(r, add, .decode, .running);
    if (c.verdict != .start) return false;
    rs.admit(r, add, .decode);
    return true;
}

// ── widths ──

/// Caller holds `queue_mu`. The first of `candidates` (widest first) whose terms start beside every record now, or
/// that starts once the give-back frees what it can (`evict`); the last (the narrowest) when none does, which then
/// waits or is refused by the one check. The load-time pin is only the widest candidate (a ceiling), never the price.
pub fn pickWidth(rs: *Reserve, r: *const Record, candidates: []const Terms) usize {
    if (candidates.len == 0) return 0;
    var evict: ?usize = null;
    for (candidates, 0..) |t, i| {
        const c = rs.check(r, t, .prompt, .new_work);
        if (c.verdict == .start) return i;
        if (c.verdict == .evict and evict == null) evict = i;
    }
    return evict orelse candidates.len - 1;
}

/// The claim of each width of a prompt's ladder (`admit.prefillTermsLadder`): its terms, the restore's transient, and the
/// request's media rows (the splice's tensor beside the chunk), as the forward runs them.
pub fn widthClaims(ladder: []const @import("../scheduler.zig").AdmitTerms, restore: u64, media: u64, out: []Terms) void {
    for (ladder, out[0..ladder.len]) |l, *w| {
        w.* = l.terms;
        w.restore = restore;
        w.prompt +|= media;
    }
}

/// `pickWidth` under `queue_mu`; 0 without a reserve.
pub fn pickWidthNow(sch: *Scheduler, r: *const Record, candidates: []const Terms) usize {
    const rs = reserve_live.of(sch) orelse return 0;
    sch.queue_mu.lockUncancelable(sch.io);
    defer sch.queue_mu.unlock(sch.io);
    return pickWidth(rs, r, candidates);
}

/// A widen at a chunk boundary (adaptive width) is a claim: the record's prompt class grows to the wider chunk's
/// working set when that fits beside every record, never by reading live headroom. Caller holds `queue_mu`.
/// `prompt_bytes` is the wider chunk's prompt class, bare.
pub fn widenFits(rs: *Reserve, r: *Record, prompt_bytes: u64) bool {
    if (prompt_bytes <= r.terms.prompt) return true;
    const add: Terms = .{ .prompt = prompt_bytes - r.terms.prompt };
    const c = rs.check(r, add, .prompt, .running);
    if (c.verdict != .start) return false;
    rs.admit(r, add, .prompt);
    return true;
}

// ── tests ──

const testing = std.testing;
const gib: u64 = 1 << 30;

test "decode steps: observedBytes is the slot's recorded bytes per token over the headroom" {
    try testing.expectEqual(@as(u64, 4 * gib), observedBytes(8 * gib, 16384, 8192));
    try testing.expectEqual(@as(u64, 0), observedBytes(8 * gib, 0, 8192));
    try testing.expectEqual(@as(u64, 8192), observedHeadroom(1 << 20, 10, 33));
    try testing.expectEqual(@as(u64, 33), observedHeadroom(100, 99, 33));
}
