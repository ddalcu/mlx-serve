//! Forced-token ticks: the thinking budget, tool_choice and committed forced tokens.

const std = @import("std");
const generate_mod = @import("generate.zig");
const log = @import("../../sdk/util/log.zig");
const mlx = @import("../../mlx/ffi.zig");
const applyGrammarMask = @import("sampling/sampler.zig").applyGrammarMask;
const Generator = generate_mod.Generator;

const finishSlot = @import("finish.zig").finishSlot;
const Scheduler = @import("scheduler.zig").Scheduler;
const Slot = @import("slot.zig").Slot;

fn thinkBoundShouldFire(tb: *const generate_mod.ThinkBound, pending: ?u32) bool {
    return tb.due() and tb.inThinkAfter(pending);
}

/// A thinking budget at its limit: commit the early-stop line and the closer
/// through the model this tick; an MTP slot ramps back to speculating, any other
/// spec mode decodes regular (`spec_disable_reason = .think_bound`). True = the slot's tick is spent.
pub fn thinkBoundTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    const tb = gen.sampling.think_bound orelse return false;
    tb.observe(gen.generated_ids.items);
    gen.syncThinkingTemperature();
    if (!tb.due()) return false;
    if (!thinkBoundShouldFire(tb, try gen.upcomingToken())) {
        gen.syncThinkingTemperature();
        return false;
    }
    tb.fired = true;
    if (!generate_mod.forcedBoundaryCanContinue(gen.completion_tokens, gen.max_tokens, tb.forced.len + 1)) {
        log.warn("[think-bound] budget {d} reached with no room to close the thought (max_tokens {d})\n", .{ tb.budget, gen.max_tokens });
        return false;
    }
    if (try commitForcedTick(sch, slot, gen, tb.forced, .think_bound)) {
        log.info("[think-bound] reasoning budget {d} reached at {d} generated tokens; thought closed\n", .{ tb.budget, gen.generated_ids.items.len });
    }
    return true;
}

/// `tool_choice` that obliges a call: once the thought closes, commit the
/// tool-call opener through the model, which writes the call from there.
pub fn toolForceTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    const tf = gen.sampling.tool_force orelse return false;
    const d = tf.due(gen.generated_ids.items, gen.completion_tokens, gen.max_tokens) orelse return false;
    tf.fired = true;
    // The model's own next token is published first: a call it already opened is not opened twice.
    const tokens = if (try gen.upcomingToken() == d.tokens[0]) d.tokens[1..] else d.tokens;
    if (tokens.len == 0) return false;
    if (!generate_mod.forcedBoundaryCanContinue(gen.completion_tokens, gen.max_tokens, tokens.len + 1)) {
        log.warn("[tool-choice] no room to force the call (max_tokens {d})\n", .{gen.max_tokens});
        return false;
    }
    if (try commitForcedTick(sch, slot, gen, tokens, .tool_choice)) {
        log.info("[tool-choice] call opener forced at {d} generated tokens{s}\n", .{ gen.generated_ids.items.len, if (d.closes_thought) " (thought closed for it)" else "" });
    }
    return true;
}

/// A tool call's name window (`NameWindow`): from the token after the atomic opener to the name's `>`, each tick
/// samples one token under the declared-name trie and commits it. Outside the window it reads ids the host already
/// holds and changes nothing. A pipelined step has drawn the opener's successor before the window sees the opener:
/// that token is checked against the trie, not masked. A logprobs request is not held. True = the slot's tick is spent.
pub fn toolNameTick(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    const w = gen.sampling.tool_window orelse return false;
    // A logprobs request samples on its own synchronous path, which carries each token's entry.
    if (gen.logprobs_n > 0) return false;
    w.observe(gen.generated_ids.items);
    // A pipelined token is read only inside the window: there it costs the sync the masked step pays anyway.
    // The model's own plain step (`heldPlain`) stands where the pipeline does, so the window opens at the same token.
    if ((gen.has_pending_token or gen.heldPlain()) and w.at == null) return releaseNameWindow(sch, slot, gen, w);
    const node = w.after(w.at, try gen.upcomingToken()) orelse return releaseNameWindow(sch, slot, gen, w);
    if (!generate_mod.forcedBoundaryCanContinue(gen.completion_tokens, gen.max_tokens, 2)) return releaseNameWindow(sch, slot, gen, w);
    const allowed = w.buildMask(node);
    if (allowed == 0) return releaseNameWindow(sch, slot, gen, w);
    if (!gen.has_pending_logits) {
        w.owed = true;
        if (!try gen.seedPendingLogits(slot.allocator)) w.unseen = true;
    }
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try applyGrammarMask(slot.allocator, &masked, gen.pending_logits, w.mask, gen.xfm.s);
    const lazy = gen.sampleLazy(masked);
    defer _ = mlx.mlx_array_free(lazy);
    try mlx.check(mlx.mlx_array_eval(lazy));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, lazy));
    const r = try gen.commitForcedTokens(slot.allocator, &.{@intCast(v)});
    defer slot.allocator.free(r.emitted);
    w.owed = true;
    if (!r.synced) w.unseen = true;
    log.debug("[tool-name] window token {d} of {d} allowed\n", .{ v, allowed });
    publishForced(slot, gen, r.emitted);
    if (r.stopped) finishSlot(sch, slot, gen.finish_reason);
    return true;
}

/// Leave the window. After forwards the drafter saw, it drafts on (`resumeSynced`); after others an MTP head
/// re-seeds (`commitForcedTick`'s rule), one that cannot and a draft model decode regular, and a model-free mode (PLD)
/// keeps running. True = the slot's tick is spent.
fn releaseNameWindow(sch: *Scheduler, slot: *Slot, gen: *Generator, w: *generate_mod.NameWindow) !bool {
    if (!w.owed) return false;
    w.owed = false;
    if (!w.unseen) {
        log.debug("[tool-name] released: the drafter saw the window\n", .{});
        return resumeSynced(sch, slot, gen);
    }
    w.unseen = false;
    if (try gen.mtpResumeAfterForced(slot.allocator)) {
        log.debug("[tool-name] released: the MTP head re-seeds\n", .{});
        return false;
    }
    // A sticky-serial head was serial before the window: its reason stays.
    if ((gen.mtp != null or gen.drafter != null) and !gen.spec_disabled_runtime) {
        log.debug("[tool-name] released: spec decode off for the turn\n", .{});
        gen.spec_disabled_runtime = true;
        gen.spec_disable_reason = .tool_choice;
    }
    return false;
}

/// After forced forwards the drafter saw (`ForcedCommit.synced`): back to its entry state, `t1` decided and not in
/// the cache. DFlash drains on its own. True = the drain spent the slot's tick.
fn resumeSynced(sch: *Scheduler, slot: *Slot, gen: *Generator) !bool {
    if (gen.dflash != null or (gen.drafter == null and gen.mtp == null)) return false;
    switch (try gen.drainPipelineForSpec(slot.allocator)) {
        .drained => |t| publishForced(slot, gen, &.{t}),
        .stopped => finishSlot(sch, slot, gen.finish_reason),
        .already_clean, .stay_disabled => return false,
    }
    return true;
}

fn publishForced(slot: *Slot, gen: *const Generator, emitted: []const u32) void {
    for (emitted) |t| {
        slot.pushToken(t);
        slot.completion_tokens += 1;
        if (t != 0) slot.was_pad_only = false;
    }
    std.debug.assert(slot.completion_tokens == gen.completion_tokens);
}

/// Commit `forced` through the model and publish it; an MTP or DFlash slot keeps
/// speculating, any other decodes regular. False = the pending token stopped the slot first.
pub fn commitForcedTick(sch: *Scheduler, slot: *Slot, gen: *Generator, forced: []const u32, reason: generate_mod.SpecDisableReason) !bool {
    const r = try gen.commitForcedTokens(slot.allocator, forced);
    defer slot.allocator.free(r.emitted);
    publishForced(slot, gen, r.emitted);
    if (r.stopped) {
        finishSlot(sch, slot, gen.finish_reason);
        return false;
    }
    if (r.synced) {
        _ = try resumeSynced(sch, slot, gen);
    } else if (!try gen.mtpResumeAfterForced(slot.allocator)) {
        gen.spec_disabled_runtime = true;
        gen.spec_disable_reason = reason;
    }
    return true;
}

// ── tests ──

test "thinkBoundShouldFire: skips forced closure when the pending token already closes the thought" {
    // A pending natural closer must publish cleanly instead of putting the early-stop line into visible content.
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, CLOSE, 32 };
    var tb = generate_mod.ThinkBound{ .budget = 2, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = false };
    tb.observe(&.{ OPEN, 1, 2 });
    try std.testing.expect(thinkBoundShouldFire(&tb, 3));
    try std.testing.expect(!thinkBoundShouldFire(&tb, CLOSE));
}

test "toolNameTick: with no call opened it reads only host-held ids and leaves the generator as it was" {
    // Bar: an armed window on a turn that never opens a call spends no tick, draws nothing, syncs nothing.
    const testing = std.testing;
    const OPENER: u32 = 50;
    var w: generate_mod.NameWindow = .{ .opener_id = OPENER, .nodes = &.{}, .token_bytes = undefined, .mask = &.{} };
    var gen: Generator = undefined;
    gen.sampling = .{ .seed = 7, .tool_window = &w };
    gen.logprobs_n = 0;
    gen.generated_ids = .empty;
    defer gen.generated_ids.deinit(testing.allocator);
    try gen.generated_ids.appendSlice(testing.allocator, &.{ 3, 4, 5 });
    gen.has_pending_logits = true;
    gen.spec_disabled_runtime = false;
    var slot: Slot = undefined;
    slot.allocator = testing.allocator;
    var sch: Scheduler = undefined;

    // Pipelined: the lazy token stays unresolved.
    gen.has_pending_token = true;
    const lazy_val: u32 = OPENER;
    gen.pending_token = mlx.mlx_array_new_data(&lazy_val, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(gen.pending_token);
    try testing.expect(!try toolNameTick(&sch, &slot, &gen));
    try testing.expect(gen.has_pending_token);

    // Host-held next token that does not open a call.
    gen.has_pending_token = false;
    gen.next_token_id = 6;
    try testing.expect(!try toolNameTick(&sch, &slot, &gen));
    try testing.expectEqual(@as(u64, 0), gen.sampling.draw);
    try testing.expectEqual(@as(usize, 3), gen.generated_ids.items.len);
    try testing.expectEqual(@as(?u32, null), w.at);
    try testing.expect(gen.has_pending_logits and !gen.spec_disabled_runtime);
}
