//! DeepSeek-V4.1 DSpark rounds for several slots of one model at once: each slot drafts (its context's continuation,
//! or the stages, every slot's block in one pass), the group's verify rows are priced together
//! (`dflash_policy.chooseGroupRows`), one batched verify runs them, and each slot accepts under its own sampling and
//! keeps its accepted prefix. A slot alone ticks its solo round (`nextDspark`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dsv41_mod = @import("../../../plugins/deepseek_v41/deepseek_v41.zig");
const dflash_policy = @import("dflash/policy.zig");
const intree = @import("../plugin/intree.zig");
const modules = @import("../modules/call.zig");
const mtp_lookup = @import("mtp_lookup.zig");
const dspark = @import("dspark.zig");
const Generator = @import("../generate/generator.zig").Generator;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const Transformer = @import("../transformer.zig").Transformer;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Scheduler = @import("../../../host/gpu_thread/scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const scheduler_mod = @import("server_root").mlx_scheduler;
const finishSlot = scheduler_mod.finish.finishSlot;
const runSingleDecodeTick = scheduler_mod.decode.runSingleDecodeTick;
const loopGuardTick = scheduler_mod.loop_stop.loopGuardTick;
const publishSpeculativeBlock = @import("wiring.zig").publishSpeculativeBlock;
const slotDraftsDspark = @import("wiring.zig").slotDraftsDspark;
const capAcceptedForTokenBudget = @import("verify.zig").capAcceptedForTokenBudget;
const dsparkCopyLen = @import("verify.zig").dsparkCopyLen;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const drawRows = @import("../sampling/lazy.zig").drawRows;
const readRows = @import("../sampling/lazy.zig").readRows;

/// Slots one group round carries.
pub const MAX_SLOTS: usize = dflash_policy.MAX_GROUP_ROWS;

/// Whether `xfm` runs DSpark group rounds: a DeepSeek-V4.1 module with its stages that batches its states (resident,
/// unpaired). Its DSpark slots keep drafting beside company instead of yielding to the plain batch.
pub fn groupable(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    // An exact model's DSpark slots join no group round, whose verify and accept run the batched kernels. With company
    // they yield to the plain batch after `COMPANY_YIELD_TICKS` (prefill_interleave), as any slot that does not group:
    // exact covers one request at a time.
    return m.dspark != null and m.pair == null and m.streamed == null and !dsv41_mod.exactServes(m);
}

/// Whether `xfm` keeps every request solo under exact (`MLX_SERVE_DSV41_EXACT=solo`, `dsv41.exactSolo`): the scheduler
/// batches none of its decode and its DSpark slots keep drafting beside company.
pub fn exactSolo(xfm: *const Transformer) bool {
    const m = intree.dsv41(xfm) orelse return false;
    return dsv41_mod.exactSolo(m);
}

/// Whether `slot` ticks DSpark rounds on a groupable model, or would without its company (`slotDraftsDspark`).
pub fn slotGroupable(slot: *const Slot) bool {
    const gen = if (slot.legacy_gen) |*g| g else return false;
    if (!slotDraftsDspark(slot, gen)) return false;
    return groupable(slot.model.transformer orelse return false);
}

/// The decode tick's DSpark slots on groupable models: one group round per model, `MAX_SLOTS` slots at a time; a slot
/// alone ticks solo.
pub fn runDsparkGroups(sch: *Scheduler, slots: []*Slot) !void {
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        var g0 = start;
        while (g0 < end) {
            const sub = slots[g0..@min(end, g0 + MAX_SLOTS)];
            if (sub.len == 1) try runSingleDecodeTick(sch, sub[0]) else try runGroupTick(sch, sub);
            g0 += sub.len;
        }
        start = end;
    }
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !void {
    var inner_err: ?anyerror = null;
    runGroupTickInner(sch, group) catch |e| {
        inner_err = e;
    };
    mlx.checkErrorDecode() catch |mlx_err| {
        log.err("[scheduler] DSpark group round aborted: MLX failure mid-generation ({s}) — failing these requests, the server keeps serving\n", .{@errorName(mlx_err)});
        for (group) |slot| slot.markError(@errorName(mlx_err));
        return;
    };
    if (inner_err) |e| return e;
}

fn runGroupTickInner(sch: *Scheduler, group: []*Slot) !void {
    var live: [MAX_SLOTS]*Slot = undefined;
    var gens: [MAX_SLOTS]*Generator = undefined;
    var allocs: [MAX_SLOTS]std.mem.Allocator = undefined;
    var n: usize = 0;
    for (group) |slot| {
        const gen = &slot.legacy_gen.?;
        if (try loopGuardTick(sch, slot, gen)) continue;
        const entry = enter(gen, slot.allocator) catch |e| {
            slot.markError(@errorName(e));
            continue;
        };
        switch (entry) {
            .ready => {
                live[n] = slot;
                gens[n] = gen;
                allocs[n] = slot.allocator;
                n += 1;
            },
            .emitted => |tok| publishSpeculativeBlock(sch, slot, gen, &.{tok}),
            .done => finishSlot(sch, slot, gen.finish_reason),
        }
    }
    if (n == 0) return;
    if (n == 1) return runSingleDecodeTick(sch, live[0]);
    var results: [MAX_SLOTS]DrafterStepResult = undefined;
    try modules.call("dspark_group_round", .{ gens[0..n], allocs[0..n], results[0..n] });
    for (live[0..n], gens[0..n], results[0..n]) |slot, gen, r| {
        defer slot.allocator.free(r.tokens);
        publishSpeculativeBlock(sch, slot, gen, r.tokens);
    }
}

const Entry = union(enum) { ready, emitted: u32, done };

/// `nextDspark`'s way in: a pipelined token still in flight is published first (the slot joins the next round), a
/// stopped request ends; else the slot stands at the spec invariant.
fn enter(gen: *Generator, allocator: std.mem.Allocator) !Entry {
    if (gen.done) return .done;
    if (specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return error.SpecDecodeUnsupported;
    if (gen.has_pending_logits or gen.has_pending_token) switch (try gen.drainPipelineForSpec(allocator)) {
        .drained => |tok| return .{ .emitted = tok },
        .stopped => {
            if (gen.ssmWrittenInPlace() or gen.xfm.ownsModuleDecodeState()) {
                gen.forwarded_stop = .{ gen.next_token_id, 0 };
                gen.forwarded_stop_len = 1;
            }
            return .done;
        },
        .already_clean, .stay_disabled => return error.PipelineHalfState,
    };
    if (try gen.checkStop()) return .done;
    return .ready;
}

const Kind = enum { plain, copy, stage };

/// One DSpark round for each of `gens` (slots of one DeepSeek-V4.1 model, each at the spec invariant): its drafts, the
/// verify rows the group's pricing buys, one batched verify, its accept under its own sampling, its kept prefix.
/// `out[k]` is `gens[k]`'s committed block, its tokens owned through `allocs[k]`.
pub fn moduleGroupRound(gens: []const *Generator, allocs: []const std.mem.Allocator, out: []DrafterStepResult) !void {
    const n = gens.len;
    const xfm = gens[0].xfm;
    const mdl = intree.dsv41(xfm).?;
    const gpa = allocs[0];
    var ctxs: [MAX_SLOTS]*ForwardCtx = undefined;
    for (gens, ctxs[0..n]) |g, *c| c.* = &g.ctx;
    var states: [MAX_SLOTS]*dsv41_mod.State = undefined;
    var ids: [MAX_SLOTS]u64 = undefined;
    if (!intree.dsv41States(xfm, ctxs[0..n], states[0..n], ids[0..n])) return error.Dsv41BatchUnsupported;

    // Drafts: the context's continuation where it holds one, else the stages for every slot that drafts, in one pass.
    var kinds: [MAX_SLOTS]Kind = undefined;
    var drafts: [MAX_SLOTS]dsv41_mod.DsparkDraft = undefined;
    var caps: [MAX_SLOTS]u32 = undefined;
    var suffix: [MAX_SLOTS]u32 = @splat(0);
    var made: usize = 0;
    defer for (drafts[0..made]) |*d| d.deinit(gpa);
    var eligible: [MAX_SLOTS]bool = undefined;
    var own: [MAX_SLOTS]?*dflash_policy.Drafting = undefined;
    for (gens, 0..) |gen, k| {
        const t1 = gen.next_token_id;
        caps[k] = capAcceptedForTokenBudget(std.math.maxInt(u32), gen.completion_tokens, gen.max_tokens);
        const idx = try gen.mtpLookupIndex(allocs[k]);
        const found = idx.copyAfter(t1, @intCast(dsv41_mod.maxVerifyDrafts(mdl)), mtp_lookup.STRONG_SUFFIX);
        const copy = dsparkCopyLen(found, gen.max_tokens -| gen.completion_tokens -| 1, mdl.ds_block);
        // A group with no row to spare verifies no stage draft: it drafts none.
        eligible[k] = copy == 0 and n < dflash_policy.MAX_GROUP_ROWS;
        own[k] = if (gen.dspark_pol) |*pol| &pol.drafting else null;
        kinds[k] = if (copy > 0) .copy else .plain;
        const ids_k = try gpa.alloc(u32, copy + 1);
        ids_k[0] = t1;
        if (copy > 0) {
            @memcpy(ids_k[1..], found.?.draft[0..copy]);
            suffix[k] = found.?.suffix;
        }
        drafts[k] = .{ .ids = ids_k, .len = copy, .logits = &.{}, .confidence = &.{} };
        made += 1;
    }
    var stage: [MAX_SLOTS]bool = undefined;
    xfm.dspark_group_drafting.chooseGroup(own[0..n], eligible[0..n], stage[0..n]);
    var staged: [MAX_SLOTS]usize = undefined;
    var n_stage: usize = 0;
    for (stage[0..n], 0..) |s, k| if (s) {
        kinds[k] = .stage;
        staged[n_stage] = k;
        n_stage += 1;
    };
    var draft_ms: f32 = 0;
    if (n_stage > 0) {
        const draft_watch = io_util.Stopwatch.init(gens[0].timer.io);
        defer draft_ms = msOf(draft_watch.read());
        var sts: [MAX_SLOTS]*dsv41_mod.State = undefined;
        var t1s: [MAX_SLOTS]u32 = undefined;
        var sids: [MAX_SLOTS]u64 = undefined;
        for (staged[0..n_stage], 0..) |k, i| {
            sts[i] = states[k];
            sids[i] = ids[k];
            t1s[i] = gens[k].next_token_id;
        }
        var blocks: [MAX_SLOTS]dsv41_mod.DsparkDraft = undefined;
        try dsv41_mod.dsparkDraftBatched(mdl, gpa, sts[0..n_stage], sids[0..n_stage], t1s[0..n_stage], false, blocks[0..n_stage]);
        for (staged[0..n_stage], blocks[0..n_stage]) |k, b| {
            drafts[k].deinit(gpa);
            drafts[k] = b;
        }
    }

    // The rows the group buys: each slot's drafts priced by its acceptance (the confidence head's through the slot's
    // calibration, a copy's survival), never past its token budget.
    var probs: [MAX_SLOTS][dflash_policy.MAX_DRAFTS]f32 = undefined;
    var p: [MAX_SLOTS][]const f32 = undefined;
    for (gens, drafts[0..n], kinds[0..n], 0..) |gen, d, kind, k| {
        const avail = @min(d.len, caps[k], dflash_policy.MAX_DRAFTS);
        for (probs[k][0..avail], 0..) |*o, j| o.* = switch (kind) {
            .stage => if (gen.dspark_pol) |*pol| pol.calib.probability(dspark.sigmoid(d.confidence[j])) else 1,
            .copy => if (gen.dspark_pol) |*pol| pol.copy.probability(suffix[k]) else 1,
            .plain => unreachable,
        };
        p[k] = probs[k][0..avail];
    }
    const cost = &xfm.dspark_group_cost;
    const costs = cost.costs(n);
    var rows_k: [MAX_SLOTS]u32 = undefined;
    _ = dflash_policy.chooseGroupRows(p[0..n], &costs, rows_k[0..n]);
    var chunks: [MAX_SLOTS][]const u32 = undefined;
    var rows: usize = 0;
    for (drafts[0..n], rows_k[0..n], chunks[0..n]) |*d, b, *ch| {
        d.len = b;
        ch.* = d.ids[0 .. b + 1];
        rows += b + 1;
    }

    // One verify: a round that verifies no draft is the group's plain step, with nothing to roll back.
    const verify_watch = io_util.Stopwatch.init(gens[0].timer.io);
    const drafted = rows > n;
    const logits = try dsv41_mod.extendBatched(mdl, gpa, states[0..n], ids[0..n], chunks[0..n], drafted);
    defer _ = mlx.mlx_array_free(logits);
    // Each slot's accept on its own rows. A slot's `t1` alone draws its next token with the others' in one batch, as the
    // plain batched tick does.
    var greedy = false;
    for (gens, rows_k[0..n]) |g, b| greedy = greedy or (b > 0 and !g.dspark_stochastic);
    const best: []const i32 = if (greedy) try argmaxRows(gpa, logits, mdl.s) else &.{};
    defer gpa.free(best);
    var accepted: [MAX_SLOTS]u32 = @splat(0);
    var next: [MAX_SLOTS]u32 = undefined;
    try groupAcceptAndCap(gens, logits, chunks[0..n], best, kinds[0..n], caps[0..n], mdl.vocab, mdl.s, accepted[0..n], next[0..n]);
    cost.sample(n, rows, msOf(verify_watch.read()));

    // Each slot keeps its prefix; the drafting backoff learns what drafting cost the round against its kept drafts.
    var done: usize = 0;
    errdefer for (out[0..done], allocs[0..done]) |r, a| a.free(r.tokens);
    for (gens, states[0..n], drafts[0..n], kinds[0..n], 0..) |gen, st, d, kind, k| {
        if (drafted) try dsv41_mod.finishVerify(mdl, gpa, st, accepted[k] + 1);
        const tokens = try allocs[k].dupe(u32, d.ids[0 .. accepted[k] + 1]);
        out[k] = (try gen.commitDsparkRound(allocs[k], .{ .tokens = tokens, .accepted = accepted[k], .next_token = next[k] }, st.n)).?;
        done += 1;
        switch (kind) {
            .stage => {
                if (gen.dspark_pol) |*pol| for (d.confidence[0..d.len], 0..) |c, j| {
                    if (j > accepted[k]) break;
                    pol.calib.observe(dspark.sigmoid(c), j < accepted[k]);
                };
                gen.dspark_stats.record(@intCast(d.len), accepted[k]);
            },
            .copy => {
                gen.dspark_copies += 1;
                gen.dspark_copy_drafted += d.len;
                gen.dspark_copy_accepted += accepted[k];
                if (gen.dspark_pol) |*pol| pol.copy.observe(suffix[k], @intCast(d.len), accepted[k]);
            },
            .plain => {
                gen.dspark_plain += 1;
                gen.dspark_group_plain += 1;
            },
        }
        gen.dspark_group_rounds += 1;
    }
    const token_ms = cost.ms(n, n) / @as(f32, @floatFromInt(n));
    var learn: [MAX_SLOTS]bool = undefined;
    for (stage[0..n], rows_k[0..n], learn[0..n]) |s, b, *l| l.* = s and (b > 0 or rows < dflash_policy.MAX_GROUP_ROWS);
    xfm.dspark_group_drafting.recordGroup(own[0..n], learn[0..n], rows_k[0..n], accepted[0..n], token_ms, cost.rowMs(), draft_ms);
}

/// Rows [lo, lo + n) of `logits` `[R, V]` (caller frees).
fn rowsOf(logits: mlx.mlx_array, lo: usize, n: usize, vocab: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, logits, &[_]c_int{ @intCast(lo), 0 }, 2, &[_]c_int{ @intCast(lo + n), @intCast(vocab) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return o;
}

/// Every row's argmax of `logits` `[R, V]` on the host (caller frees).
fn argmaxRows(gpa: std.mem.Allocator, logits: mlx.mlx_array, s: mlx.mlx_stream) ![]i32 {
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, logits, -1, false, s));
    var am32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am32);
    try mlx.check(mlx.mlx_astype(&am32, am, .int32, s));
    try mlx.check(mlx.mlx_array_eval(am32));
    const data = mlx.mlx_array_data_int32(am32) orelse return error.NoData;
    return gpa.dupe(i32, data[0..mlx.mlx_array_size(am32)]);
}

fn groupAcceptAndCap(
    gens: []const *Generator,
    logits: mlx.mlx_array,
    chunks: []const []const u32,
    best: []const i32,
    kinds: []const Kind,
    caps: []const u32,
    vocab: usize,
    s: mlx.mlx_stream,
    accepted: []u32,
    next: []u32,
) !void {
    var draw_rows: [MAX_SLOTS]mlx.mlx_array = undefined;
    var draw_params: [MAX_SLOTS]SamplingParams = undefined;
    var draw_slot: [MAX_SLOTS]usize = undefined;
    var n_draw: usize = 0;
    defer for (draw_rows[0..n_draw]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var off: usize = 0;
    var pend: [MAX_SLOTS]?dspark.PendingVerdict = @splat(null);
    defer for (pend[0..gens.len]) |*p| if (p.*) |*x| x.deinit();
    for (gens, chunks, 0..) |gen, ch, k| {
        defer off += ch.len;
        if (ch.len == 1) {
            const row = try rowsOf(logits, off, 1, vocab, s);
            defer _ = mlx.mlx_array_free(row);
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, row, &[_]c_int{ 1, 1, @intCast(vocab) }, 3, s));
            draw_rows[n_draw] = r;
            draw_params[n_draw] = gen.sampling;
            draw_slot[n_draw] = k;
            n_draw += 1;
        } else if (gen.dspark_stochastic) {
            const rows_l = try rowsOf(logits, off, ch.len, vocab, s);
            defer _ = mlx.mlx_array_free(rows_l);
            pend[k] = try dspark.verdictStart(gen, rows_l, ch, vocab, null, dspark.draftRule(gen.dspark_typical, kinds[k] == .copy));
        } else {
            const v = greedySlotVerdict(ch, best[off..], caps[k], gen.eos_token_ids);
            accepted[k] = v.accepted;
            next[k] = v.next_token;
        }
    }
    // The slots' verdicts and the lone rows' draws in one evaluation.
    const draws: ?mlx.mlx_array = if (n_draw > 0) try drawRows(draw_rows[0..n_draw], draw_params[0..n_draw], s) else null;
    defer if (draws) |d| {
        _ = mlx.mlx_array_free(d);
    };
    try dspark.verdictKick(pend[0..gens.len], draws);
    for (gens, chunks, pend[0..gens.len], 0..) |gen, ch, *p, k| if (p.*) |*x| {
        const v = dspark.stopPending(try dspark.verdictRead(gen, x, ch, caps[k]), ch, gen.eos_token_ids);
        accepted[k] = v.accepted;
        next[k] = v.next_token;
    };
    if (draws) |d| {
        var drawn: [MAX_SLOTS]i32 = undefined;
        try readRows(drawn[0..n_draw], d);
        for (draw_slot[0..n_draw], drawn[0..n_draw], draw_params[0..n_draw]) |k, t, sp| {
            next[k] = @intCast(t);
            gens[k].sampling.draw = sp.draw;
        }
    }
}

fn greedySlotVerdict(ch: []const u32, best: []const i32, cap: u32, stops: []const u32) dspark.Verdict {
    const cap_len = @min(ch.len, @as(usize, cap) +| 1);
    return dspark.stopPending(dspark.greedyVerdict(ch[0..cap_len], best[0..cap_len]), ch, stops);
}

fn msOf(ns: u64) f32 {
    return @as(f32, @floatFromInt(ns)) / std.time.ns_per_ms;
}

test "dspark_group: groupAcceptAndCap caps both stochastic and greedy slots before EOS" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const eos = [_]u32{2};

    var xfm: @import("../transformer.zig").Transformer = undefined;
    xfm.s = s;
    xfm.plugin = null;
    var g0: Generator = undefined;
    g0.penalty_counts = .{};
    g0.xfm = &xfm;
    g0.eos_token_ids = &eos;
    g0.dspark_stochastic = true;
    g0.dspark_typical = null;
    g0.dspark_typical_rounds = 0;
    g0.sampling = .{ .temperature = 0.7, .seed = 11, .draw = 0 };
    g0.prng = std.Random.DefaultPrng.init(11);

    var g1: Generator = undefined;
    g1.penalty_counts = .{};
    g1.xfm = &xfm;
    g1.eos_token_ids = &eos;
    g1.dspark_stochastic = false;
    g1.dspark_typical = null;
    g1.sampling = .{ .temperature = 0 };

    // 7 rows x 8 vocab: slot 0 [1, 5, 2(EOS), 7] (stochastic), slot 1 [3, 2(EOS), 4] (greedy).
    var logits_buf: [7 * 8]f32 = @splat(0);
    logits_buf[0 * 8 + 5] = 100;
    logits_buf[1 * 8 + 2] = 100;
    logits_buf[2 * 8 + 7] = 100;
    logits_buf[3 * 8 + 6] = 100;
    logits_buf[4 * 8 + 2] = 100;
    logits_buf[5 * 8 + 4] = 100;
    logits_buf[6 * 8 + 9 % 8] = 100;
    const shape = [_]c_int{ 7, 8 };
    const arr = mlx.mlx_array_new_data(&logits_buf, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(arr);

    const ch0 = [_]u32{ 1, 5, 2, 7 };
    const ch1 = [_]u32{ 3, 2, 4 };
    const best = [_]i32{ 5, 2, 7, 6, 2, 4, 1 };
    var accepted: [2]u32 = undefined;
    var next: [2]u32 = undefined;
    try groupAcceptAndCap(&.{ &g0, &g1 }, arr, &.{ &ch0, &ch1 }, &best, &.{ .stage, .stage }, &.{ 4, 4 }, 8, s, &accepted, &next);
    try testing.expectEqual(@as(u32, 1), accepted[0]);
    try testing.expectEqual(@as(u32, 2), next[0]);
    try testing.expectEqual(@as(u32, 0), accepted[1]);
    try testing.expectEqual(@as(u32, 2), next[1]);
}

test "dspark_group: a group's sampled slots take one evaluation, and each keeps what it would alone" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var xfm: Transformer = undefined;
    xfm.s = s;
    xfm.plugin = null;
    const V = 8;
    const asks = [_]SamplingParams{ .{ .temperature = 0.7, .top_p = 0.9 }, .{ .temperature = 1.3 }, .{ .temperature = 0.9, .top_k = 4 }, .{ .temperature = 0 }, .{ .temperature = 0 } };
    const chunks = [_][]const u32{ &.{ 1, 5, 6 }, &.{ 3, 6, 4, 2 }, &.{7}, &.{ 2, 3 }, &.{4} };
    const n = asks.len;
    const caps: [n]u32 = @splat(4);
    const kinds: [n]Kind = @splat(.stage);
    var rng = std.Random.DefaultPrng.init(3);
    for (0..8) |trial| {
        var rows: [11][V]f32 = undefined;
        var best: [11]i32 = undefined;
        for (&rows, &best) |*r, *b| {
            for (r) |*x| x.* = rng.random().floatNorm(f32);
            b.* = @intCast(std.mem.findMax(f32, r));
        }
        var gens: [2][n]Generator = undefined;
        for (&gens) |*set| for (set, asks, 0..) |*g, ask, k| {
            g.penalty_counts = .{};
            g.xfm = &xfm;
            g.eos_token_ids = &.{};
            g.dspark_stochastic = ask.temperature > 0;
            g.dspark_typical = null;
            g.sampling = ask;
            g.sampling.seed = trial * n + k;
            g.prng = std.Random.DefaultPrng.init(trial * n + k);
        };
        var want: [2][n]u32 = @splat(@splat(0));
        var at: usize = 0;
        for (&gens[0], chunks, 0..) |*g, ch, k| {
            const own = mlx.mlx_array_new_data(&rows[at], &.{ @intCast(ch.len), V }, 2, .float32);
            defer _ = mlx.mlx_array_free(own);
            try groupAcceptAndCap(&.{g}, own, &.{ch}, best[at..], &.{.stage}, &.{4}, V, s, want[0][k..][0..1], want[1][k..][0..1]);
            at += ch.len;
        }
        const all = mlx.mlx_array_new_data(&rows, &.{ rows.len, V }, 2, .float32);
        defer _ = mlx.mlx_array_free(all);
        var got: [2][n]u32 = @splat(@splat(0));
        var ptrs: [n]*Generator = undefined;
        for (&ptrs, &gens[1]) |*x, *g| x.* = g;
        const before = dspark.verdict_evals;
        try groupAcceptAndCap(&ptrs, all, &chunks, &best, &kinds, &caps, V, s, &got[0], &got[1]);
        try testing.expectEqual(1, dspark.verdict_evals - before);
        try testing.expectEqualDeep(want, got);
        for (&gens[0], &gens[1]) |*a, *b| try testing.expectEqual(a.sampling.draw, b.sampling.draw);
    }
}

test "dspark_group: two-slot greedySlotVerdict caps slot with [EOS, next] before EOS while keeping other slot" {
    const testing = std.testing;
    const eos = [_]u32{2};
    const ch0 = [_]u32{ 10, 2, 7 }; // t1=10, drafts=[EOS=2, 7]
    const best0 = [_]i32{ 2, 7, 9 };
    const ch1 = [_]u32{ 20, 31, 32 }; // t1=20, drafts=[31, 32]
    const best1 = [_]i32{ 31, 32, 33 };

    const v0 = greedySlotVerdict(&ch0, &best0, 4, &eos);
    const v1 = greedySlotVerdict(&ch1, &best1, 4, &eos);
    try testing.expectEqual(dspark.Verdict{ .accepted = 0, .next_token = 2 }, v0);
    try testing.expectEqual(dspark.Verdict{ .accepted = 2, .next_token = 33 }, v1);
}

test "dspark_group: enter() drain on pending EOS records forwarded_stop_len=1" {
    const testing = std.testing;
    const plugin_cfg = @import("../plugin/config.zig");
    const plugin_drv = @import("../plugin/driver.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var binding = plugin_cfg.Binding{ .table = undefined, .parsed = .{ .caps = .{ .owns_decode_state = true } } };
    var bound: plugin_drv.Bound = .{ .table = undefined, .model = undefined };
    var xfm: @import("../transformer.zig").Transformer = undefined;
    xfm.s = s;
    xfm.plugin = &bound;
    xfm.config = .{ .plugin = &binding };
    xfm.ssm_entries = null;
    xfm.moe_seq_offset = 0;
    xfm.vision_embeddings = null;

    const eos = [_]u32{2};
    const tok_i32: i32 = 2;
    const shape = [_]c_int{1};
    const logits_shape = [_]c_int{ 1, 1, 4 };
    var logits_buf = [_]f32{ 0, 0, 1, 0 };
    var gen: Generator = undefined;
    gen.penalty_counts = .{};
    gen.xfm = &xfm;
    gen.ctx = xfm.defaultCtx();
    gen.done = false;
    gen.sampling = .{};
    gen.logprobs_n = 0;
    gen.step = 1;
    gen.max_tokens = 10;
    gen.timeout_ns = 0;
    gen.stall = .{};
    const clock = @import("../../../sdk/testing/clock.zig");
    var clk = clock.Frozen.init(std.testing.io);
    gen.timer = io_util.Stopwatch.init(clk.io());
    gen.generated_ids = .empty;
    gen.eos_token_ids = &eos;
    gen.consecutive_pad = 0;
    gen.has_pending_token = true;
    gen.pending_token = mlx.mlx_array_new_data(&tok_i32, &shape, 1, .int32);
    gen.has_pending_logits = true;
    gen.pending_logits = mlx.mlx_array_new_data(&logits_buf, &logits_shape, 3, .float32);
    defer if (gen.has_pending_logits) {
        _ = mlx.mlx_array_free(gen.pending_logits);
    };
    gen.forwarded_stop = .{ 0, 0 };
    gen.forwarded_stop_len = 0;

    try testing.expectEqual(Entry.done, try enter(&gen, testing.allocator));
    try testing.expect(gen.done);
    try testing.expectEqual(@as(u32, 1), gen.forwarded_stop_len);
    try testing.expectEqual(@as(u32, 2), gen.forwarded_stop[0]);
}
