//! Admission of pending requests: the live-memory hold and the single-flight pending tick.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const holdsForMemory = @import("../batching/verdict.zig").holdsForMemory;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const liveDecodingCount = @import("../batching/verdict.zig").liveDecodingCount;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("../scheduler.zig");
const price_mod = @import("price.zig");
const held_mod = @import("held.zig");
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");
const finishSlot = @import("../finish.zig").finishSlot;
const currentGpuMemoryCeiling = @import("../../../host/registry/memory_ceiling.zig").currentGpuMemoryCeiling;

/// Cold bill against live memory; the gated arch runs its own warm pass inside `runPrefill`. A priced model's bill is
/// its price on either arm, and its promise stands beside its decode grows' (`gateDecodeGrows`).
pub fn slotHoldsForMemory(sch: *Scheduler, slot: *Slot) bool {
    const cfg = slot.model.config orelse return false;
    if (cfg.longCtxGated() and !cfg.pricesRequest()) return false;
    if (slot.model.transformer == null) return false;
    const numbers_fn = scheduler_mod.prefill_admission_numbers orelse return false;
    // A prefill hosting a nested admission holds memory but is in no list: it is company too.
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null);
    if (live == 0) sch.promise_ledger = .{};
    const bill = numbers_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, @import("../spec/wiring.zig").slotSpec(slot));
    var active_now: usize = 0;
    _ = mlx.mlx_get_active_memory(&active_now);
    const fits = admissionFits(bill[0], bill[1], sch.promise_ledger.outstanding(active_now), sch.gen_reserve_bytes, live);
    if (!holdsForMemory(fits, live > 0 or sch.gen_reserve_bytes > 0)) {
        if (slot.memory_promised == 0) {
            slot.memory_promised = bill[0];
            sch.promise_ledger.admit(bill[0], active_now);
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
/// A decode KV grow the next step of a priced slot needs: its price and where it grows to.
const SlotGrow = struct { grow: price_mod.Grow, module_owned: bool };

fn slotGrow(slot: *Slot) ?SlotGrow {
    // A model the engine does not serve here (no transformer) has no engine cache to grow.
    const xfm = slot.model.transformer orelse return null;
    const cfg = slot.model.config orelse return null;
    if (!cfg.pricesRequest()) return null;
    const bits = price_mod.kvBitsOf(slot.cache.config);
    const b = cfg.plugin orelse return null;
    if (xfm.plugin == null) return null;
    if (b.parsed.caps.owns_decode_state) {
        // The plugin keeps the slot's KV and grows it by the engine's rule (`KVCache.capacityFor`) when asked.
        const cap = slot.module_kv_cap;
        if (cap == 0) return null;
        const terms = b.billTerms();
        const layer = cap *| terms.kv_per_token / @max(terms.full_layers, 1);
        const used: u64 = @as(u64, slot.full_prompt.len) + slot.completion_tokens;
        const g = price_mod.growPrice(cfg, bits, cap, used, 0, slot.cache.grow_limit, layer, false) orelse return null;
        return .{ .grow = g, .module_owned = true };
    }
    const f = slot.cache.fullFacts();
    if (f.cap == 0) return null;
    const snapshots = @import("../spec/wiring.zig").slotSpec(slot).verify_snapshot;
    const g = price_mod.growPrice(cfg, bits, f.cap, f.used, slot.cache.reserve_tokens, slot.cache.grow_limit, f.layer_bytes, snapshots) orelse return null;
    return .{ .grow = g, .module_owned = false };
}

/// PURE: whether the newest of `waiting` slots ends its reply: no other slot decodes beside them (none ready and no
/// prefill hosting the tick), so none can finish and free memory for a grow.
pub fn growRefused(ready: usize, waiting: usize, prefill_hosting: bool) bool {
    return waiting > 0 and ready == 0 and !prefill_hosting;
}

/// The index of the slot that arrived last.
pub fn newestSlot(slots: []const *Slot) usize {
    var best: usize = 0;
    for (slots, 0..) |s, i| {
        if (s.request_start_ts.nanoseconds > slots[best].request_start_ts.nanoseconds) best = i;
    }
    return best;
}

/// Before a decode tick, for each slot of a priced model whose next step passes its KV capacity: prices the grow
/// (`price.growPrice`) and checks it with `admissionFits` beside the ledger's promises. A grow that fits is promised
/// until the tick ends (`releaseGrowPromises`) and is made one layer at a time (`KVCache.growAhead`). One that does not
/// waits while another slot decodes; when none does, or every other one waits on a grow too, the newest waiting slot
/// ends its reply with `finish_reason` `length`. Returns the slots that decode this tick, in `out`.
pub fn gateDecodeGrows(sch: *Scheduler, active: []*Slot, out: []*Slot) []*Slot {
    if (active.len > out.len) return active;
    var n: usize = 0;
    var waiting_buf: [256]*Slot = undefined;
    var waiting: usize = 0;
    for (active) |slot| {
        const sg = slotGrow(slot) orelse {
            out[n] = slot;
            n += 1;
            continue;
        };
        var active_now: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_now);
        const available = currentGpuMemoryCeiling(slot.model.config, active_now) -| active_now;
        const company = active.len - 1 + @intFromBool(sch.boundary_outer != null);
        if (!admissionFits(sg.grow.bytes, available, sch.promise_ledger.outstanding(active_now), sch.gen_reserve_bytes, company)) {
            waiting_buf[waiting] = slot;
            waiting += 1;
            if (!slot.grow_wait_logged) {
                slot.grow_wait_logged = true;
                log.info("[admission] decode grow held: {d} MB to grow to {d} rows does not fit {d} MB available beside {d} live request(s); waiting for one to finish\n", .{ sg.grow.bytes >> 20, sg.grow.cap, available >> 20, company });
            }
            continue;
        }
        slot.grow_wait_logged = false;
        sch.promise_ledger.admit(sg.grow.bytes, active_now);
        slot.grow_promised +|= sg.grow.bytes;
        growSlot(slot, sg) catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        held_mod.logHeld(slot, .grow, active_now, 0, available);
        out[n] = slot;
        n += 1;
    }
    if (growRefused(n, waiting, sch.boundary_outer != null)) {
        const newest = waiting_buf[newestSlot(waiting_buf[0..waiting])];
        log.info("[admission] decode grow refused: no other request can free memory; ending the reply at {d} tokens (finish_reason length)\n", .{newest.completion_tokens});
        finishSlot(sch, newest, "length");
    }
    return out[0..n];
}

fn growSlot(slot: *Slot, sg: SlotGrow) !void {
    const xfm = slot.model.transformer.?;
    if (sg.module_owned) {
        const id = plugin_settle.slotId(xfm.plugin.?, &slot.ctx);
        const v = plugin_driver.auxReserve(xfm, id, sg.grow.cap);
        if (!v.isOk()) return error.PluginReserveFailed;
        slot.module_kv_cap = sg.grow.cap;
        return;
    }
    _ = try slot.cache.growAhead(price_mod.verify_rows, xfm.s);
}

/// After a decode tick: its slots' grows have evaluated, so their promises leave the ledger.
pub fn releaseGrowPromises(sch: *Scheduler, active: []const *Slot) void {
    for (active) |slot| if (slot.grow_promised > 0) {
        sch.promise_ledger.release(slot.grow_promised);
        slot.grow_promised = 0;
    };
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

test "growRefused: a grow that does not fit waits while another request decodes, and the newest waiting one ends otherwise" {
    // Another slot decodes, or a prefill hosts the tick: it can finish and free memory.
    try testing.expect(!growRefused(1, 1, false));
    try testing.expect(!growRefused(0, 2, true));
    // Every slot waits on a grow, or the one slot does.
    try testing.expect(growRefused(0, 1, false));
    try testing.expect(growRefused(0, 3, false));
    try testing.expect(!growRefused(0, 0, false));
}

test "newestSlot: the slot whose request arrived last" {
    var slots: [3]Slot = undefined;
    for (&slots, [_]i96{ 30, 90, 60 }) |*s, ns| s.request_start_ts = .{ .nanoseconds = ns };
    const ptrs = [_]*Slot{ &slots[0], &slots[1], &slots[2] };
    try testing.expectEqual(@as(usize, 1), newestSlot(&ptrs));
    try testing.expectEqual(@as(usize, 0), newestSlot(ptrs[0..1]));
}
