//! The batched decode tick.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const generate_mod = @import("../generate.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const qsa_ssd_offload = @import("../../../sdk/kv/qsa_ssd_offload.zig");
const Transformer = transformer_mod.Transformer;
const ForwardCtx = transformer_mod.ForwardCtx;
const group_cost_mod = @import("../spec/mtp_group_cost.zig");

const MAX_BATCH_GROUP = @import("verdict.zig").MAX_BATCH_GROUP;
const runSingleDecodeTick = @import("../decode.zig").runSingleDecodeTick;
const publishDecoded = @import("../decode.zig").publishDecoded;
const filterSlotSpillFloor = @import("../decode.zig").filterSlotSpillFloor;
const finishSlot = @import("../finish.zig").finishSlot;
const finishSlotWithCommit = @import("../finish.zig").finishSlotWithCommit;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const batchedTickAction = @import("../spec/mtp_groups.zig").batchedTickAction;
const Planner = @import("../spec/mtp_groups.zig").Planner;
const plannerShape = @import("../spec/mtp_groups.zig").plannerShape;
const tickPriceable = @import("../spec/mtp_groups.zig").tickPriceable;
const plannerOutputClock = @import("../spec/wiring.zig").plannerOutputClock;

pub fn runBatchedDecodeTick(sch: *Scheduler, active: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runBatchedDecodeTickInner(sch, active) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] batched decode aborted: MLX failure ({s}) — failing all {d} slots in the group\n", .{ @errorName(mlx_err), active.len });
        for (active) |s| s.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runBatchedDecodeTickInner(sch: *Scheduler, active: []*Slot) !void {
    return runBatchedDecodeTickInnerWithFloor(sch, active, qsa_ssd_offload.MIN_FREE_DISK_BYTES);
}

fn runBatchedDecodeTickInnerWithFloor(
    sch: *Scheduler,
    active: []*Slot,
    floor_bytes: u64,
) !void {
    const N = active.len;
    if (N == 0) return;
    const allocator = sch.allocator;

    // Phase D: all batched slots must share the same model — the caller
    // (`runDecodeTick`) partitions by `slot.model` before dispatching here.
    // The first slot's transformer is authoritative; debug-assert the rest
    // match to surface partitioning bugs early.
    const xfm_ptr: *Transformer = active[0].model.transformer.?;
    if (std.debug.runtime_safety) {
        for (active) |s| std.debug.assert(s.model.transformer.? == xfm_ptr);
    }

    // The forward records its attention and MoE arms on qwen4_exp's trunk.
    const plain_trunk = xfm_ptr.qwen4Trunk();
    const observe_plain = Planner.enabled() and plain_trunk != null and N <= Planner.MAX_ROWS;
    var price_watch = io_util.Stopwatch.init(if (active[0].legacy_gen) |*g| g.timer.io else active[0].io);
    var price_key: group_cost_mod.GroupShape = .{};
    var price_clean = observe_plain;
    if (observe_plain) {
        const zeros: [Planner.MAX_ROWS]u8 = @splat(0);
        price_key = plannerShape(active, zeros[0..N]);
        plain_trunk.?.cost_trace_active = true;
        plain_trunk.?.cost_attention = 0;
        plain_trunk.?.cost_moe = 0;
        for (active) |slot| {
            const gen = &slot.legacy_gen.?;
            if (gen.has_pending_logits or gen.has_pending_token or slot.planner_plain_transition or slot.mtp_plain_tick) price_clean = false;
        }
        price_clean = price_clean and tickPriceable(active);
    }
    defer if (observe_plain) {
        plain_trunk.?.cost_trace_active = false;
    };

    // Legacy→batched transition: a slot arriving from a legacy single-slot
    // tick (or fresh from prefill) carries lazy pipeline state — a lookahead
    // token ALREADY FORWARDED into its KV cache plus `pending_logits` for
    // the position after it. Consume that state via `drainPipelineForBatch`
    // (emit the lookahead, sample the new next_token_id from the pending
    // logits). Dropping it and re-forwarding `next_token_id` — the pre-fix
    // behavior — appended a duplicate cache position and re-emitted an
    // already-emitted token, corrupting any stream whose slot joined a
    // batch mid-generation (tests/test_batched_transition.sh). Slots that
    // finish during the drain are excluded from the batch.
    const live = try allocator.alloc(*Slot, N);
    defer allocator.free(live);
    var live_n: usize = 0;
    var batch_spill_reserved: u64 = 0;
    for (active) |slot| {
        const gen = if (slot.legacy_gen) |*g| g else {
            slot.markError("no_generator");
            continue;
        };
        if (gen.done or gen.step >= gen.max_tokens) {
            finishSlot(sch, slot, if (gen.done) gen.finish_reason else "length");
            continue;
        }
        if (gen.sampling.constraint != null and gen.has_pending_logits) {
            // A constrained slot from the serial step: the token its pending logits hold is sampled and emitted now.
            const emitted = gen.drainConstrainedForBatch(slot.allocator) catch |err| {
                slot.markError(@errorName(err));
                continue;
            };
            const tok = emitted orelse {
                slot.completion_tokens = gen.completion_tokens;
                finishSlot(sch, slot, gen.finish_reason);
                continue;
            };
            publishDecoded(slot, gen, tok, null);
            if (gen.done) {
                finishSlot(sch, slot, gen.finish_reason);
                continue;
            }
        } else if (gen.has_pending_logits or gen.has_pending_token) {
            const emitted = gen.drainPipelineForBatch(slot.allocator) catch |err| {
                slot.markError(@errorName(err));
                continue;
            };
            if (emitted) |tok| {
                slot.pushToken(tok);
                if (Planner.enabled() and gen.mtp_planner_owned) {
                    gen.mtp_planner_plain_ticks += 1;
                    plannerOutputClock(slot, gen);
                }
                if (tok != 0) slot.was_pad_only = false;
                slot.completion_tokens = gen.completion_tokens;
            } else {
                // checkStop fired on the pipelined lookahead (EOS / pad-run
                // / max_tokens / timeout); nothing to emit.
                slot.completion_tokens = gen.completion_tokens;
                finishSlot(sch, slot, gen.finish_reason);
                continue;
            }
        }
        // A speculative decoder can hand off a bare lookahead with no pipeline to drain.
        // Constrained rows forward an already committed token instead.
        if (gen.sampling.constraint == null) {
            if (generate_mod.isEosId(gen.next_token_id, slot.eos_token_ids)) {
                finishSlot(sch, slot, "stop");
                continue;
            }
            if (slot.completion_tokens >= slot.max_tokens) {
                finishSlot(sch, slot, "length");
                continue;
            }
        }
        if (!filterSlotSpillFloor(slot, 1, &batch_spill_reserved, floor_bytes)) continue;
        live[live_n] = slot;
        live_n += 1;
    }
    if (live_n == 0) return;
    const batch = live[0..live_n];

    // Build inputs.
    const next_tokens = try allocator.alloc(u32, live_n);
    defer allocator.free(next_tokens);
    const ctxs = try allocator.alloc(*ForwardCtx, live_n);
    defer allocator.free(ctxs);
    const rope_offsets = try allocator.alloc(u32, live_n);
    defer allocator.free(rope_offsets);

    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        next_tokens[i] = gen.next_token_id;
        ctxs[i] = &gen.ctx;
    }

    // Two batched kernels: the standard one, and the GatedDeltaNet twin for
    // hybrid trunks (qwen3_5 family). `batchedGdnReady` is the runtime half of
    // the gate — a slot that has not prefilled yet carries no recurrent state
    // to merge, so that tick stays serial rather than merging a wrong width.
    const use_gdn = xfm_ptr.supportsBatchedGdnDecode() and xfm_ptr.batchedGdnReady(ctxs);
    // Position source is per PATH: a GDN trunk positions from the slot's
    // `moe_seq_offset` — `KVCache.step` only advances on layer 0, which is a
    // linear layer there, so it reads 0 forever and every batched token was
    // roped at position 0 (qwen3_5 batched diverged from serial at token 14).
    for (batch, 0..) |slot, i| rope_offsets[i] = @intCast(if (use_gdn) slot.moe_seq_offset else slot.cache.step);
    if (xfm_ptr.supportsBatchedGdnDecode() and !use_gdn) {
        // A slot with no recurrent state yet cannot join the merge. Decode the
        // group serially this tick instead of skipping it — skipping advances
        // nothing, so a group that never becomes ready would spin forever.
        for (batch) |s| try runSingleDecodeTick(sch, s);
        return;
    }
    var want_hidden = false;
    for (batch) |slot| {
        want_hidden = want_hidden or slot.mtp_plain_tick;
        if (Planner.enabled() and slot.legacy_gen.?.mtp_planner_owned) {
            const gen = &slot.legacy_gen.?;
            if (slot.mtp_plain_tick) gen.mtp_planner_prime_ticks += 1 else {
                gen.mtp_hidden_stale = true;
                gen.mtp_planner_plain_ticks += 1;
            }
        }
    }
    var hidden_rows: ?[]mlx.mlx_array = null;
    defer if (hidden_rows) |rows| {
        for (rows) |a| _ = mlx.mlx_array_free(a);
        allocator.free(rows);
    };
    const logits_arr = if (use_gdn)
        try xfm_ptr.forwardMoeBatchedDecode(next_tokens, ctxs, rope_offsets, if (want_hidden) &hidden_rows else null)
    else
        try xfm_ptr.forwardBatchedDecode(next_tokens, ctxs, rope_offsets);
    defer {
        for (logits_arr) |a| _ = mlx.mlx_array_free(a);
        allocator.free(logits_arr);
    }
    if (hidden_rows) |rows| {
        for (batch, 0..) |slot, i| {
            if (!slot.mtp_plain_tick) continue;
            slot.mtp_plain_tick = false;
            const gen = &slot.legacy_gen.?;
            if (gen.has_last_hidden) _ = mlx.mlx_array_free(gen.last_hidden);
            gen.last_hidden = rows[i];
            rows[i] = mlx.mlx_array_new();
            gen.has_last_hidden = true;
            if (Planner.enabled()) gen.mtp_hidden_stale = false;
        }
    }
    for (batch) |slot| slot.mtp_plain_tick = false;
    // The batched forward advances only its scratch offset; each slot's own
    // position moves here so a slot leaving the batch resumes serial from
    // the right place (qwen4's QSA reads it for kv length + tail rule).
    for (batch) |slot| slot.moe_seq_offset += 1;

    // `gen.sampling`, not `slot.sampling`: the Generator's copy passed
    // the initWithOptions chokepoint and carries the model's
    // reserved-token suppression mask; the slot's copy is the raw
    // request params.
    var sample_params: [MAX_BATCH_GROUP]generate_mod.SamplingParams = undefined;
    var sample_rows: [MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var sample_ids: [MAX_BATCH_GROUP]i32 = undefined;
    std.debug.assert(live_n == logits_arr.len);
    std.debug.assert(live_n <= sample_params.len);
    // The fed token joins the history before its successor's draw, as in serial `next()` and
    // `drainPipelineForBatch`: a penalty counts it, so a penalized row draws its solo token.
    var committed: [MAX_BATCH_GROUP]bool = @splat(false);
    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        if (gen.sampling.constraint != null) {
            // Its fed token went out, and into the history, when it was sampled.
            gen.unforwarded_tail = 0;
        } else gen.generated_ids.append(slot.allocator, gen.next_token_id) catch |err| {
            slot.markError(@errorName(err));
            continue;
        };
        committed[i] = true;
    }
    // A penalized row samples its own penalized copy (float32 once presence/frequency apply); the
    // copies live until the draw is evaluated.
    var pen_rows: [MAX_BATCH_GROUP]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (pen_rows[0..live_n]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    var masked: [MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    var masked_n: usize = 0;
    defer for (masked[0..masked_n]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    // The forward runs while the masks are built, as on the serial step.
    for (batch) |slot| if (slot.legacy_gen.?.sampling.constraint != null) {
        const vec = mlx.mlx_vector_array_new_data(logits_arr.ptr, logits_arr.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_async_eval(vec);
        break;
    };
    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        sample_params[i] = gen.sampling;
        var row = logits_arr[i];
        if (gen.sampling.constraint != null) {
            row = try gen.constrainedRowLogits(allocator, row);
            masked[masked_n] = row;
            masked_n += 1;
        }
        sample_rows[i] = if (committed[i]) gen.penalizedLogits(&pen_rows[i], row) else row;
    }
    if (live_n > 0) {
        try generate_mod.sampleRows(sample_ids[0..live_n], sample_rows[0..live_n], sample_params[0..live_n], xfm_ptr.s);
        for (batch, 0..) |slot, i| slot.legacy_gen.?.sampling.draw = sample_params[i].draw;
    }

    // Sample per slot, emit prev id, set new next_token_id.
    var finishers: [MAX_BATCH_GROUP]struct { slot: *Slot, reason: []const u8 } = undefined;
    var n_fin: usize = 0;
    for (batch, 0..) |slot, i| {
        const gen = &slot.legacy_gen.?;
        const act = batchedTickAction(slot.cancelled.load(.acquire));
        const sampled: ?i32 = if (act.publish) sample_ids[i] else null;
        if (gen.sampling.constraint != null) {
            // A constrained row emits what it sampled at once, as its serial step does; this tick forwarded the token
            // it emitted last.
            const val = sampled orelse continue;
            const taken = gen.commitConstrainedRow(slot.allocator, @intCast(val)) catch |err| {
                slot.markError(@errorName(err));
                continue;
            };
            if (Planner.enabled()) plannerOutputClock(slot, gen);
            const tok = taken orelse {
                slot.completion_tokens = gen.completion_tokens;
                finishers[n_fin] = .{ .slot = slot, .reason = gen.finish_reason };
                n_fin += 1;
                continue;
            };
            publishDecoded(slot, gen, tok, null);
            if (gen.done or slot.completion_tokens >= slot.max_tokens) {
                finishers[n_fin] = .{ .slot = slot, .reason = "length" };
                n_fin += 1;
            }
            continue;
        }

        // Already in `generated_ids` (committed above, before the draw).
        if (!committed[i]) continue;
        const emit = gen.next_token_id;
        gen.advanceStep(1);
        if (emit != 0) slot.was_pad_only = false;
        const val = sampled orelse continue;
        gen.next_token_id = @intCast(val);
        if (Planner.enabled()) plannerOutputClock(slot, gen);

        slot.pushToken(emit);
        slot.completion_tokens = gen.completion_tokens;

        if (generate_mod.isEosId(gen.next_token_id, slot.eos_token_ids)) {
            finishers[n_fin] = .{ .slot = slot, .reason = "stop" };
            n_fin += 1;
            continue;
        }
        if (gen.next_token_id == 0) {
            gen.consecutive_pad += 1;
            if (gen.consecutive_pad >= 3) {
                finishers[n_fin] = .{ .slot = slot, .reason = "stop" };
                n_fin += 1;
                continue;
            }
        } else {
            gen.consecutive_pad = 0;
        }
        if (slot.completion_tokens >= slot.max_tokens) {
            finishers[n_fin] = .{ .slot = slot, .reason = "length" };
            n_fin += 1;
            continue;
        }
    }
    if (n_fin > 0) {
        // When many slots finish on the same tick against a RAM-only hot cache, earlier commits
        // past the cache's entry or byte capacity would be evicted before any later request can
        // observe them. Size each eligible finisher individually from newest to oldest so a large
        // final slot never drops smaller entries that still fit beside it.
        var do_commit: [MAX_BATCH_GROUP]bool = @splat(true);
        if (n_fin > 1) {
            if (finishers[0].slot.prefix_cache) |hc| {
                if (hc.disk == null) {
                    const commitSlotEligible = @import("../commit.zig").commitSlotEligible;
                    var slot_bytes: [MAX_BATCH_GROUP]u64 = @splat(0);
                    var eligible: [MAX_BATCH_GROUP]bool = @splat(false);
                    for (finishers[0..n_fin], 0..) |f, idx| {
                        eligible[idx] = commitSlotEligible(f.slot);
                        if (!eligible[idx]) continue;
                        var b = f.slot.cache.residentBytes();
                        if (f.slot.ssm_entries) |ents| for (ents) |*e| {
                            b += transformer_mod.ssmEntryBytes(e);
                        };
                        slot_bytes[idx] = b;
                    }
                    selectSameTickCommits(hc.max_entries, hc.max_kv_bytes, slot_bytes[0..n_fin], eligible[0..n_fin], do_commit[0..n_fin]);
                }
            }
        }
        for (finishers[0..n_fin], 0..) |f, idx| {
            finishSlotWithCommit(sch, f.slot, f.reason, do_commit[idx]);
        }
    }
    if (price_clean and live_n == N) {
        var gaps: [Planner.MAX_ROWS]f32 = undefined;
        for (batch, 0..) |slot, i| {
            if (slot.state != .decoding or slot.cancelled.load(.acquire)) return;
            gaps[i] = slot.mtp_publish_gap_ms;
        }
        price_key.attention = plain_trunk.?.cost_attention;
        price_key.moe = plain_trunk.?.cost_moe;
        const emitted: [Planner.MAX_ROWS]u32 = @splat(1);
        const ms = @as(f32, @floatFromInt(price_watch.read())) / std.time.ns_per_ms;
        _ = xfm_ptr.mtp_group_cost.observeShape(price_key, ms, emitted[0..N], gaps[0..N], .round);
    }
}

/// Select which same-tick finishers survive in a RAM-only hot cache without immediately evicting
/// each other, sizing each eligible slot individually from newest to oldest.
pub fn selectSameTickCommits(max_entries: u32, max_kv_bytes: u64, slot_bytes: []const u64, eligible: []const bool, out: []bool) void {
    @memset(out, false);
    if (max_entries == 0) return;
    var kept: usize = 0;
    var used_bytes: u64 = 0;
    var idx = slot_bytes.len;
    while (idx > 0 and kept < max_entries) {
        idx -= 1;
        if (!eligible[idx]) continue;
        const b = slot_bytes[idx];
        if (max_kv_bytes > 0 and kept > 0 and used_bytes +| b > max_kv_bytes) continue;
        out[idx] = true;
        kept += 1;
        used_bytes +|= b;
    }
}

test "selectSameTickCommits: sizes each slot individually so a large final finisher keeps smaller entries that fit" {
    // 3 slots of different sizes [100, 100, 900] in a 1000-byte cache: newest (900) + middle (100) fit; oldest (100) exceeds 1000.
    var out3: [3]bool = undefined;
    selectSameTickCommits(4, 1000, &.{ 100, 100, 900 }, &.{ true, true, true }, &out3);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true }, &out3);

    // Entry-count cap respected even when byte budget is unlimited (0).
    var out4: [4]bool = undefined;
    selectSameTickCommits(2, 0, &.{ 100, 100, 100, 100 }, &.{ true, true, true, true }, &out4);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, true }, &out4);

    // Ineligible final slot does not consume budget; a single entry larger than budget still commits.
    var out_inel: [3]bool = undefined;
    selectSameTickCommits(2, 500, &.{ 200, 900, 100 }, &.{ true, true, false }, &out_inel);
    try std.testing.expectEqualSlices(bool, &.{ false, true, false }, &out_inel);
}

// Bar: json-schema rows of a batched tick keep what the prefix cache keys on (prompt + emitted - unforwarded) level with
// their KV rows, also on a cancel and at the token limit, and draw their solo tokens (one row under a penalty).
test "batched tick: constrained rows stay level with their KV and draw their solo tokens" {
    const a = std.testing.allocator;
    const proof = @import("../plugin/proof.zig");
    const Generator = generate_mod.Generator;
    const SchemaConstraint = @import("../../../sdk/grammar/constraint.zig").SchemaConstraint;
    const token_mask = @import("../../../sdk/grammar/token_mask.zig");
    var sv: proof.Served = undefined;
    try sv.open(.{}, 0x5c4e);
    defer sv.close();

    // A string's opening quote, then any of eight letters: the string never closes, so only `max_tokens` ends it.
    var bytes: [256]?[]const u8 = @splat(null);
    bytes[10] = "\"";
    for ("abcdefgh", 20..) |*c, id| bytes[id] = c[0..1];
    var tb = try token_mask.TokenBytes.init(.init(a), &bytes, 2);
    defer tb.deinit();
    var schema = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"string\"}", .{});
    defer schema.deinit();

    const io = std.Io.Threaded.global_single_threaded.io();
    var fixture: TickFixture = undefined;
    try fixture.init(&sv, io);
    defer fixture.deinit();

    const prompts = [2][]const u32{ &.{ 3, 7, 1, 12, 30, 5 }, &.{ 9, 4, 44, 8 } };
    const max_tokens = 10;
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined; // never read by the Generator
    var alone: [2][max_tokens]u32 = undefined;
    // Alone, then together for five ticks, then together with a cancel in the sixth.
    for ([_]usize{ 0, 5, 6 }) |ticks| {
        var scs: [2]SchemaConstraint = undefined;
        var slots: [2]*Slot = undefined;
        var made: usize = 0;
        defer for (slots[0..made], scs[0..made]) |slot, *sc| {
            slot.deinit();
            sc.deinit();
        };
        for (&slots, &scs, prompts, [2]f32{ 0, 50 }) |*slot, *sc, prompt, penalty| {
            try sc.initFromValue(a, schema.value, &tb);
            errdefer sc.deinit();
            const law: generate_mod.SamplingParams = .{ .temperature = 0, .presence_penalty = penalty, .constraint = &sc.constraint };
            slot.* = try Slot.init(a, io, &sv.cfg, .{ .model = fixture.entry, .prompt_ids = prompt, .sampling = law, .eos_token_ids = &.{2}, .max_tokens = max_tokens }, .dense);
            errdefer slot.*.deinit();
            slot.*.legacy_gen = try Generator.initWithOptions(io, a, &sv.xfm, &tok, prompt, max_tokens, law, &.{2}, .{ .ctx = slot.*.ctx });
            made += 1;
        }
        for (0..ticks) |t| {
            if (t == 5) for (slots) |slot| slot.cancelled.store(true, .release);
            try runBatchedDecodeTickInner(&fixture.sch, &slots);
            for (slots) |slot| {
                try std.testing.expect(slot.error_code == null and !slot.finished);
                try expectKeyLevel(slot);
            }
        }
        if (ticks == 6) break;
        for (slots, &alone) |slot, *want| {
            const gen = &slot.legacy_gen.?;
            while (try gen.next(a)) |_| try expectKeyLevel(slot);
            try expectKeyLevel(slot);
            try std.testing.expectEqualStrings("length", gen.finish_reason);
            if (ticks > 0) try std.testing.expectEqualSlices(u32, want, gen.generated_ids.items) else want.* = gen.generated_ids.items[0..max_tokens].*;
        }
    }
    // The penalty reaches the draw: after the quote, each of the eight letters comes once.
    for (alone[1][1..9], 1..) |id, i| try std.testing.expect(std.mem.findScalar(u32, alone[1][1..i], id) == null);
}

/// The tokens a commit of `slot` would name are the ones its KV rows hold.
fn expectKeyLevel(slot: *const Slot) !void {
    const gen = &slot.legacy_gen.?;
    try std.testing.expectEqual(slot.cache.step, slot.prompt_ids.len + gen.generated_ids.items.len - gen.unforwarded_tail);
}

test "batched tick stops a speculative lookahead before forwarding, committing or emitting it" {
    const t = std.testing;
    const a = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var sv: @import("../plugin/proof.zig").Served = undefined;
    try sv.open(.{}, 0x5c4e);
    defer sv.close();
    var fixture: TickFixture = undefined;
    try fixture.init(&sv, io);
    defer fixture.deinit();

    const prompt = &[_]u32{ 3, 7, 1, 12, 30, 5 };
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined;
    const law = generate_mod.SamplingParams{ .temperature = 0 };
    var slots: [2]*Slot = undefined;
    var made: usize = 0;
    defer for (slots[0..made]) |s| s.deinit();
    for (&slots, 0..) |*ptr, i| {
        const eos: []const u32 = if (i == 0) &.{ 1, 106, 50 } else &.{};
        const s = try Slot.init(a, io, &sv.cfg, .{ .model = fixture.entry, .prompt_ids = prompt, .sampling = law, .eos_token_ids = eos, .max_tokens = 8 }, .dense);
        ptr.* = s;
        made += 1;
        s.legacy_gen = try generate_mod.Generator.initWithOptions(io, a, &sv.xfm, &tok, prompt, 8, law, eos, .{ .ctx = s.ctx, .skip_lazy_preforward = true });
        // A speculative round leaves the next token sampled, outside KV and without pending logits.
        s.legacy_gen.?.next_token_id = 106;
    }
    try runBatchedDecodeTickInner(&fixture.sch, &slots);
    const ended = slots[0];
    try t.expectEqual(@as(usize, 0), ended.out_buf.items.len);
    try t.expect(ended.finished);
    try t.expectEqualStrings("stop", ended.finish_reason);
    try t.expectEqual(0, ended.completion_tokens);
    try t.expectEqual(0, ended.legacy_gen.?.generated_ids.items.len);
    try expectKeyLevel(ended);
    try t.expectEqualSlices(u32, &.{106}, slots[1].out_buf.items);
    try expectKeyLevel(slots[1]);
}

test "batched tick isolates a slot whose +1 spill breaches the disk floor" {
    const builtin = @import("builtin");
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or
        comptime builtin.os.tag == .windows)
    {
        return error.SkipZigTest;
    }
    const t = std.testing;
    const a = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const saved = qsa_ssd_offload.cli().*;
    qsa_ssd_offload.cli().* = .{ .enabled = true, .tail_window = 128, .spill_min = 64 };
    defer {
        qsa_ssd_offload.cli().releaseCache();
        qsa_ssd_offload.cli().* = saved;
    }
    var sv: @import("../plugin/proof.zig").Served = undefined;
    try sv.open(.{}, 0x5c4e);
    defer sv.close();
    sv.cfg.indexer_compress_ratio = 4;
    var fixture: TickFixture = undefined;
    try fixture.init(&sv, io);
    defer fixture.deinit();

    // Prompt lengths: 190 (+1 = 191 < 192 -> no spill) vs 191 (+1 = 192 -> crosses spill floor).
    var p0: [190]u32 = @splat(5);
    var p1: [191]u32 = @splat(7);
    p0[0] = 3;
    p1[0] = 9;
    const prompts = [2][]const u32{ &p0, &p1 };
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined;
    const law = generate_mod.SamplingParams{ .temperature = 0 };
    var slots: [2]*Slot = undefined;
    var made: usize = 0;
    defer for (slots[0..made]) |s| s.deinit();
    for (&slots, prompts) |*ptr, prompt| {
        const s = try Slot.init(
            a,
            io,
            &sv.cfg,
            .{
                .model = fixture.entry,
                .prompt_ids = prompt,
                .sampling = law,
                .eos_token_ids = &.{},
                .max_tokens = 8,
            },
            .dense,
        );
        ptr.* = s;
        made += 1;
        s.cache.ssd_offload_enabled = true;
        s.legacy_gen = try generate_mod.Generator.initWithOptions(
            io,
            a,
            &sv.xfm,
            &tok,
            prompt,
            8,
            law,
            &.{},
            .{ .ctx = s.ctx, .skip_lazy_preforward = true },
        );
    }
    try runBatchedDecodeTickInnerWithFloor(&fixture.sch, &slots, std.math.maxInt(u64));
    try t.expect(slots[0].error_code == null);
    try t.expectEqual(@as(usize, 1), slots[0].out_buf.items.len);
    try t.expectEqual(.errored, slots[1].state);
    try t.expectEqualStrings("SsdOffloadLowDiskSpace", slots[1].error_code.?);
    try t.expectEqual(@as(usize, 0), slots[1].out_buf.items.len);
}

const TickFixture = struct {
    const registry = @import("../../../host/registry/registry.zig");

    reg: *registry.ModelRegistry,
    entry: *registry.LoadedModel,
    sch: Scheduler,

    fn init(f: *TickFixture, sv: *@import("../plugin/proof.zig").Served, io: std.Io) !void {
        const a = std.testing.allocator;
        f.reg = try registry.ModelRegistry.init(a, io, null, 1, 0, null);
        errdefer f.reg.deinit();
        f.entry = try f.reg.registerStub("fixture", "/fixture", 1);
        f.entry.config = &sv.cfg;
        f.entry.transformer = &sv.xfm;
        f.sch.allocator = a;
        f.sch.io = io;
        f.sch.metrics = null;
        f.sch.queue_mu = .init;
        f.sch.decoding = .empty;
        f.sch.hot_prefix_cache = null;
        f.sch.hot_cache_digests = &.{};
        f.sch.digest_mu = .init;
        f.sch.decode_tick = null;
    }

    fn deinit(f: *TickFixture) void {
        f.entry.config = null;
        f.entry.transformer = null;
        f.reg.deinit();
    }
};
