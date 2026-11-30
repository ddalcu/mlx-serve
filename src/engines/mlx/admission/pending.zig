//! Admission of pending requests: the decode grow gate (through the reserve) and the single-flight pending tick.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const price_mod = @import("price.zig");
const held_mod = @import("held.zig");
const reserve_live = @import("reserve_live.zig");
const finishSlot = @import("../finish.zig").finishSlot;

const steps = @import("steps.zig");

/// Before a decode tick, for every slot whose next step grows a buffer (priced and unpriced models alike): the grow's
/// claim (`steps.planSlotGrow`, from the buffers' own shapes, or the plugin's price or recorded bytes per token for the
/// memory it keeps itself) goes to the reserve (`reserve_live.growOrWait`). A grow that fits joins the slot's record
/// and is made outside the step's graph, one layer at a time, in the slot's keep account (`steps.growSlot`). One that
/// does not waits in the grow queue, ahead of all new work (D15), and the slot sits the tick out. A grow the reserve
/// refused (no record will end on its own) ends its reply with `finish_reason` `length`. Returns the slots that decode
/// this tick, in `out` (at least `active.len` long: no slot is left ungated).
pub fn gateDecodeGrows(sch: *Scheduler, active: []*Slot, out: []*Slot) []*Slot {
    std.debug.assert(out.len >= active.len);
    // A scheduler without a reserve (a unit test's) checks nothing.
    if (reserve_live.of(sch) == null) {
        @memcpy(out[0..active.len], active);
        return out[0..active.len];
    }
    var n: usize = 0;
    for (active) |slot| {
        // The recorder is read only when a plugin that keeps its own unpriced state passes its claimed rows.
        const t_obs = @import("prof.zig").start();
        const keep_held: u64 = if (steps.observedClaimDue(slot)) steps.keepHeldNow(sch, slot) else 0;
        @import("prof.zig").stop(.observed, t_obs);
        const sg = steps.planSlotGrow(slot, keep_held) orelse {
            out[n] = slot;
            n += 1;
            continue;
        };
        switch (reserve_live.growOrWait(sch, &slot.rec, sg.grow)) {
            .grow => {},
            .waiting => {
                if (!slot.memory_hold_logged) {
                    slot.memory_hold_logged = true;
                    log.info("[admission] decode grow waits: {d} MB to grow to {d} rows does not fit beside the other records; waiting in the grow queue\n", .{ sg.grow.bytes >> 20, sg.grow.cap });
                }
                continue;
            },
            .refused => {
                log.info("[admission] decode grow refused: no other request can free memory; ending the reply at {d} tokens (finish_reason length)\n", .{slot.completion_tokens});
                finishSlot(sch, slot, "length");
                continue;
            },
        }
        slot.memory_hold_logged = false;
        var active_now: usize = 0;
        _ = mlx.mlx_get_active_memory(&active_now);
        const grown = steps.growSlot(sch, slot, sg);
        reserve_live.grew(sch, &slot.rec, sg.grow);
        grown catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        if (slot.model.config) |cfg| if (cfg.pricesRequest()) held_mod.logHeld(slot, .grow, active_now, 0, reserve_live.aloneRoom(sch) orelse std.math.maxInt(u64));
        out[n] = slot;
        n += 1;
    }
    return out[0..n];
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
