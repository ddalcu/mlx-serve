//! The `[held]` line: a priced request's held bytes beside its price (`price.zig`), term by term, at its prompt's end
//! and at each decode grow, at the `[admission]` line's level rule (`admissionLogLevel`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const price_mod = @import("price.zig");
const Slot = @import("../slot.zig").Slot;
const admissionLogLevel = @import("admit.zig").admissionLogLevel;
const ssmEntryBytes = @import("../ssm/entry.zig").ssmEntryBytes;
const ssmCheckpointBytes = @import("../ssm/checkpoint.zig").ssmCheckpointBytes;

pub const Phase = enum { prompt, grow };

/// What a slot holds now, by the price's terms; `peak` is MLX's peak above `active_before`, 0 when the process peak
/// was set before this phase (so this phase's own peak is not known).
pub const Held = struct { kv: u64 = 0, rings: u64 = 0, state: u64 = 0, checkpoints: u64 = 0, peak: u64 = 0, pool: u64 = 0 };

fn heldOf(slot: *const Slot, active_before: u64, peak_before: u64) Held {
    const kv = slot.cache.heldBytes();
    var h: Held = .{ .kv = kv.full, .rings = kv.ring };
    if (slot.ssm_entries) |ents| for (ents) |*e| {
        h.state += ssmEntryBytes(e);
    };
    // Report only: the plugin's model-wide state. A record's held bytes come from the ownership rule
    // (`reserve_live.slotHeld`), never from this.
    if (slot.model.transformer) |xfm| h.state += @import("../plugin/driver.zig").stateBytes(xfm);
    if (slot.legacy_gen) |*g| for (g.ssm_checkpoints.items) |*cp| {
        h.checkpoints += ssmCheckpointBytes(cp);
    };
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    if (peak_before > 0 and peak > peak_before) h.peak = peak -| active_before;
    var pool: usize = 0;
    _ = mlx.mlx_get_cache_memory(&pool);
    h.pool = pool;
    return h;
}

/// One `[held]` line for `slot` at `phase`. `peak_before` is MLX's peak when the phase began (0 = not measured).
pub fn logHeld(slot: *const Slot, phase: Phase, active_before: u64, peak_before: u64, available: u64) void {
    if (!log.enabled(.info)) return;
    const cfg = slot.model.config orelse return;
    if (!cfg.pricesRequest()) return;
    const seq: u64 = slot.full_prompt.len;
    const sp = @import("../spec/wiring.zig").slotSpec(slot);
    const p = price_mod.requestPrice(cfg, price_mod.priceInputs(cfg, .{
        .seq = seq,
        .max_tokens = slot.max_tokens,
        .kv_bits = price_mod.kvBitsOf(slot.cache.config),
        .warm = .{ .verify_snapshot = sp.verify_snapshot, .mtp_on = sp.mtp },
    }));
    const level = admissionLogLevel(p.total(), available, false);
    if (!log.enabled(level)) return;
    const h = heldOf(slot, active_before, peak_before);
    const persistent = h.kv +| h.rings +| h.state +| h.checkpoints;
    const mb = 1 << 20;
    log.atLevel(level, "[held] {s} at {d} tokens, MB held/priced: kv={d}/{d} rings={d}/{d} state={d}/{d} checkpoints={d}/{d} snapshot=-/{d} prompt_ws={d}/{d} decode_ws=-/{d} verify=-/{d} pool={d} record: held={d} unreserved={d}\n", .{
        @tagName(phase),
        seq + slot.completion_tokens,
        h.kv / mb,
        p.kv / mb,
        h.rings / mb,
        p.rings / mb,
        h.state / mb,
        p.state / mb,
        h.checkpoints / mb,
        p.checkpoints / mb,
        p.snapshot / mb,
        (if (h.peak > 0) h.peak -| persistent else 0) / mb,
        p.prompt_ws / mb,
        p.decode_ws / mb,
        p.verify_snapshot / mb,
        h.pool / mb,
        @import("reserve_live.zig").slotHeldLast(slot) / mb,
        slot.rec.unreserved() / mb,
    });
}
