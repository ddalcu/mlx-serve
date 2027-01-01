//! Admission of pending requests: the live-memory hold and the single-flight pending tick.

const std = @import("std");
const system = @import("../../../sdk/util/system.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const testing = std.testing;

const holdsForMemory = @import("../batching/verdict.zig").holdsForMemory;
const admissionFits = @import("../batching/verdict.zig").admissionFits;
const liveDecodingCount = @import("../batching/verdict.zig").liveDecodingCount;
const promiseMaterialized = @import("../scheduler/params.zig").promiseMaterialized;
const SIBLING_MARGIN_BYTES = @import("../scheduler/params.zig").SIBLING_MARGIN_BYTES;
const slotStateBytes = @import("../step.zig").slotStateBytes;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("../scheduler.zig");
const ablation_req = @import("../../../sdk/request/ablation.zig");

/// Cold bill against live memory; the gated arch runs its own warm pass inside `runPrefill`.
pub fn slotHoldsForMemory(sch: *Scheduler, slot: *Slot) bool {
    const cfg = slot.model.config orelse return false;
    const xfm = slot.model.transformer orelse return false;
    // The submit queue has extra places. Count live generations even inside a chunk-boundary admission.
    if (xfm.plugin) |b| if (b.dist_peer) |p| {
        if (p.tensor_slots != 0 and b.tensor_live >= p.tensor_slots) return true;
    };
    if (cfg.longCtxGated()) return false;
    const numbers_fn = scheduler_mod.globals().prefill_admission_numbers orelse return false;
    // A prefill hosting a nested admission holds memory but is in no list: it is company too.
    const live = liveDecodingCount(sch) + @intFromBool(sch.boundary_outer != null);
    if (live == 0) sch.promise_ledger = .{ .epoch = sch.promise_ledger.epoch +% 1 };
    const bill = numbers_fn(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp);
    const need = bill[0] +| ablation_req.billBytes(slot.ctx.ablation);
    const active_now = system.memoryNow().active;
    // The ledger takes any growth for a promise kept. The prompt this boundary is in still needs its bill less its rows.
    var owed = sch.promise_ledger.outstanding(active_now);
    if (sch.boundary_outer) |outer| owed = @max(owed, outer.memory_promised -| slotStateBytes(outer));
    const fits = admissionFits(need, bill[1], owed, sch.gen_reserve_bytes, live);
    if (!holdsForMemory(fits, live > 0 or sch.gen_reserve_bytes > 0)) {
        if (slot.memory_promised == 0) {
            slot.memory_promised = need;
            slot.pass_promised = if (scheduler_mod.prefill_admission_kept) |kept| bill[0] -| kept(cfg, slot.full_prompt.len, slot.max_tokens, slot.cache.config, slot.enable_mtp) else 0;
            slot.promise_epoch = sch.promise_ledger.epoch;
            sch.promise_ledger.admit(need, active_now);
        }
        return false;
    }
    if (!slot.memory_hold_logged) {
        slot.memory_hold_logged = true;
        log.info("[admission] held: {d} tokens do not fit beside {d} live request(s) and {d} MB of media job; waiting for one to finish\n", .{ slot.full_prompt.len, live, sch.gen_reserve_bytes >> 20 });
    }
    return true;
}

/// Gives back what a decoding `slot`'s promise no longer stands for. The step after the prompt still copies the rows a
/// saved prompt shares, so the pass's part goes once that step has run, the rest at `promiseMaterialized`.
pub fn settlePromise(sch: *Scheduler, slot: *Slot) void {
    const tokens = if (slot.legacy_gen) |*g| g.completion_tokens else return;
    if (promiseMaterialized(tokens)) return releasePromise(sch, slot);
    if (tokens > 1) giveBack(sch, slot, slot.pass_promised);
}

pub fn releasePromise(sch: *Scheduler, slot: *Slot) void {
    giveBack(sch, slot, slot.memory_promised);
}

fn giveBack(sch: *Scheduler, slot: *Slot, bytes: u64) void {
    if (slot.promise_epoch == sch.promise_ledger.epoch) sch.promise_ledger.release(bytes);
    slot.memory_promised -= bytes;
    slot.pass_promised = 0;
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

test "the prompt whose chunk boundary admits keeps its bill, whatever else grew since" {
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    const admit = @import("admit.zig");
    admit.installSchedulerHooks(true);
    defer admit.installSchedulerHooks(false);
    var t: TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    var xfm = try @import("../modules/shell.zig").moduleShell(testing.allocator, t.cfg[0], @import("../../../mlx/ffi.zig").mlx_default_cpu_stream_new());
    defer xfm.deinit();
    t.model[0].transformer = &xfm;
    defer t.model[0].transformer = null;
    const ids = TwoModels.prompt(4096, 1);
    const outer = try t.request(0, &ids);
    defer outer.deinit();
    const guest = try t.request(0, &ids);
    defer guest.deinit();
    t.leaveFree(1 << 40);
    try testing.expect(!slotHoldsForMemory(&t.sch, outer));
    t.sch.boundary_outer = outer;
    // The hot cache grew by a whole bill, and what is left misses two bills by a MiB.
    const bill = outer.memory_promised;
    const over = system.memoryOverrides();
    over.mlx = .{ .active = system.memoryNow().active + bill, .pool = 0 };
    over.static_ceiling = over.mlx.?.active + 2 * bill + SIBLING_MARGIN_BYTES - TwoModels.MIB;
    try testing.expect(slotHoldsForMemory(&t.sch, guest));
    // Rows it holds are allocated already.
    const kv = &outer.cache.entries[0];
    for ([_]*@TypeOf(kv.keys){ &kv.keys, &kv.values }) |x| try TwoModels.ones(x, &.{ 1, 1, 512, 1024 }, .bfloat16);
    kv.initialized = true;
    try testing.expect(!slotHoldsForMemory(&t.sch, guest));
}
