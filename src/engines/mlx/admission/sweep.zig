//! The adoption sweep (design section 3): after each forward, every buffer behind a slot's arrays moves to the slot's
//! keep account. It walks what `slotHeld` summed before: the KV (keys, values and their affine scales and biases), the
//! recurrent state and its spec captures, the prefill's checkpoints, the Generator's checkpoints and MTP head history,
//! and the plugin's per-slot arrays (`CacheHooks.slot_arrays`, D10). A buffer the hot cache's RAM restore shared stays the
//! entry's (a loan) until the first write copies it; the sweep skips it. A buffer the sweep misses stays in the work or
//! step account, where it still counts, until the next synchronize point raises the alarm.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const accounts = @import("accounts.zig");
const recorder_mlx = @import("recorder_mlx.zig");
const reserve_live = @import("reserve_live.zig");
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const SSMCheckpoint = @import("../ssm/checkpoint.zig").SSMCheckpoint;
const KVCache = @import("../transformer.zig").KVCache;
const plugin_driver = @import("../plugin/driver.zig");
const plugin_settle = @import("../plugin/settle.zig");

/// The arrays a walk collects, in batches the recorder moves at once.
pub const Walk = struct {
    buf: [256]accounts.Recorder.Array = undefined,
    n: usize = 0,
    sch: *Scheduler,
    slot: *Slot,
    moved: u64 = 0,
    /// The slot's loans on hot-cache entries, and whether the walk still found one of each entry's buffers.
    loans: []const accounts.Handle = &.{},
    still: [4]bool = @splat(false),
    /// A row or the state a RAM restore shares stayed the entry's (skipped): no loan ends this time.
    saw_shared: bool = false,
    /// Set by `evalSlot`: the walk collects the arrays to evaluate them, and moves nothing.
    eval_vec: ?mlx.mlx_vector_array = null,

    pub fn add(w: *Walk, a: mlx.mlx_array) void {
        if (a.ctx == null) return;
        if (w.eval_vec) |v| {
            _ = mlx.mlx_vector_array_append_value(v, a);
            return;
        }
        // A buffer still tagged with a loaned entry's account is still that entry's (a plugin's restored state the
        // first write has not copied yet): it stays there, and the loan stands.
        if (w.loans.len > 0) if (recorder_mlx.ownerOf(a)) |o| for (w.loans, 0..) |h, k| {
            if (!h.isNone() and h.index == o) {
                w.still[k] = true;
                return;
            }
        };
        if (w.n == w.buf.len) w.flush();
        w.buf[w.n] = recorder_mlx.arr(a);
        w.n += 1;
    }

    fn flush(w: *Walk) void {
        if (w.n == 0) return;
        reserve_live.adopt(w.sch, w.slot, w.buf[0..w.n]);
        w.n = 0;
    }
};

fn addKv(w: *Walk, cache: *const KVCache, shared_too: bool) void {
    for (cache.entries) |*e| {
        if (!e.initialized) continue;
        // A RAM share's rows are the entry's until the first write copies them.
        if (e.shared_view and !shared_too) {
            w.saw_shared = true;
            continue;
        }
        w.add(e.keys);
        w.add(e.values);
        w.add(e.keys_scales);
        w.add(e.keys_biases);
        w.add(e.values_scales);
        w.add(e.values_biases);
    }
}

fn addState(w: *Walk, ents: []const SSMCacheEntry) void {
    for (ents) |*e| {
        w.add(e.conv_state);
        w.add(e.ssm_state);
        w.add(e.spec_state_seq);
        w.add(e.spec_conv_input);
    }
}

fn addCheckpoints(w: *Walk, cps: []const SSMCheckpoint) void {
    for (cps) |*cp| for (cp.layers) |*l| {
        w.add(l.conv_state);
        w.add(l.ssm_state);
        w.add(l.aux_state);
        w.add(l.qsa_pooled);
    };
}

/// After a forward of `slot` (a prefill chunk, a restore, a decode or verify step, a drafter or MTP round): its arrays'
/// buffers move to its keep account. Returns nothing; the move's bytes are the recorder's.
pub fn sweepSlot(sch: *Scheduler, slot: *Slot) void {
    if (sch.reserve == null) return;
    var loans: [4]accounts.Handle = slot.entry_loans;
    var n_loans: usize = 0;
    for (slot.entry_loans) |h| if (!h.isNone()) {
        n_loans += 1;
    };
    var w: Walk = .{ .sch = sch, .slot = slot, .loans = if (n_loans > 0) &loans else &.{} };
    collect(&w, slot);
    w.flush();
    // A loan ends once the slot holds none of its entry's buffers: no shared row or state left, and no buffer of the
    // entry's account among the slot's arrays.
    if (n_loans > 0 and !w.saw_shared) for (loans, 0..) |h, k| {
        if (!h.isNone() and !w.still[k]) @import("entries.zig").unloanFromSlot(sch, slot, h);
    };
}

/// Evaluates every array the sweep of `slot` reaches, in the calling thread's account: an array still lazy holds its
/// graph's inputs (a forward's temporaries) until it evaluates. The end of a prompt calls it before its last sweep, so
/// its work account is then empty (`steps.endPrompt`).
pub fn evalSlot(sch: *Scheduler, slot: *Slot) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var w: Walk = .{ .sch = sch, .slot = slot, .eval_vec = vec };
    collect(&w, slot);
    if (mlx.mlx_vector_array_size(vec) > 0) try mlx.check(mlx.mlx_eval(vec));
}

fn collect(w: *Walk, slot: *Slot) void {
    addKv(w, &slot.cache, slot.checked_out_restore);
    if (slot.ssm_entries) |ents| {
        if (!slot.stateShared()) addState(w, ents) else w.saw_shared = true;
    }
    if (slot.prefill_checkpoints) |cps| addCheckpoints(w, cps.items);
    if (slot.legacy_gen) |*g| {
        addCheckpoints(w, g.ssm_checkpoints.items);
        if (g.mtp_cache) |*mc| switch (mc.*) {
            .qwen => |*c| addKv(w, c, true),
            .plugin => |*r| {
                addKv(w, &r.kv, true);
                addState(w, r.ssm);
            },
            .qwen4 => {},
        };
        if (g.has_pending_logits) w.add(g.pending_logits);
        if (g.has_pending_token) w.add(g.pending_token);
    }
    // The plugin's own per-slot arrays (its KV, state and drafter state), listed by the plugin (D10).
    if (slot.model.transformer) |xfm| if (xfm.plugin != null) {
        const id = plugin_settle.slotId(xfm.plugin.?, &slot.ctx);
        var arrays: [64]mlx.mlx_array = undefined;
        var at: u32 = 0;
        while (true) {
            const n = plugin_driver.auxSlotArrays(xfm, id, at, &arrays);
            for (arrays[0..n]) |a| w.add(a);
            if (n < arrays.len) break;
            at += @intCast(n);
        }
    };
}
