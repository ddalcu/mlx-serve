//! The served model's own block drafter (`SpecHooks.native_drafter`) on the generator's DSpark rounds, against a
//! test drafter over the llama plugin that never drafts: each round forwards `t1` through the served trunk and hands
//! its argmax back, so the rounds decode the plain served stream. A forced commit (the reasoning budget's closer)
//! leaves its last token in the model's state: the next round publishes it and never feeds it to the drafter again.
//! A second test drafter verifies several rows on the slot's own cache (`Forward.caches`) and leaves the rejected ones
//! there: the engine's settle drops them (`NativeDrafter`'s rows rule), so every layer holds the committed positions
//! after each round, on every tick, and in what the request leaves for the prefix cache; a group round of two slots
//! settles each the same way. A third breaks the rule.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const env = @import("../../../env.zig");
const driver = @import("driver.zig");
const distributed = @import("../cluster/distributed.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fixture = @import("../../../sdk/bases/proof/fixture.zig");
const llama = @import("../../../plugins/llama/plugin.zig");
const proof = @import("proof.zig");
const rounds = @import("../../../sdk/spec/rounds.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Generator = @import("../generate/generator.zig").Generator;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const Slot = @import("../slot.zig").Slot;
const Scheduler = @import("../scheduler.zig").Scheduler;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const interleave = @import("../prefill_interleave.zig");
const runDecodeTick = @import("../decode.zig").runDecodeTick;
const releasePluginSlot = @import("../finish.zig").releasePluginSlot;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../transformer.zig").Transformer;

const testing = std.testing;

/// The served trunk the test drafter forwards on, and the request's context.
var trunk: struct { x: *Transformer = undefined, ctx: *ForwardCtx = undefined } = .{};

/// The stop ids the test drafter's last round was handed, and the rounds it has run.
var seen_stops: [8]u32 = undefined;
var seen_stop_count: usize = 0;
var rounds_run: usize = 0;

/// A ladder on which a block that lands pays: a round costs little over a plain step.
fn cheapLadder() rounds.Ladder {
    var l: rounds.Ladder = .{ .plain = 10, .copies = undefined, .drafts = undefined, .block = 7 };
    for (&l.copies, &l.drafts, 0..) |*c, *d, k| {
        c.* = 11 + @as(f32, @floatFromInt(k));
        d.* = 12 + @as(f32, @floatFromInt(k));
    }
    return l;
}

fn nStep(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const stops = f.stop_ids.slice();
    seen_stop_count = @min(stops.len, seen_stops.len);
    @memcpy(seen_stops[0..seen_stop_count], stops[0..seen_stop_count]);
    rounds_run += 1;
    plainRound(f, out) catch return abi.Verdict.refuse(.failed, "test native round");
    return .ok;
}

/// `t1` alone, verified by the trunk: no drafts, and the trunk's argmax after it is the next round's `t1`.
fn plainRound(f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const t1 = f.tokens.slice()[0];
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const ids = [_]i32{@intCast(t1)};
    const logits = try g.adopt(try trunk.x.forwardWith(trunk.ctx, try fixture.tokens(&g, &ids)));
    const id = try g.argmax(logits, -1, false);
    try mlx.check(mlx.mlx_array_eval(id));
    var next: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next, id));
    out.round = .{ .n = 1, .next_token = @intCast(next), .rows = 1, .position = f.positions.slice()[0] + 1 };
    out.round.tokens[0] = t1;
}

const drafter: abi.NativeDrafter = .{ .step = &nStep };
const spec_hooks: abi.SpecHooks = .{ .native_drafter = &drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
const test_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &spec_hooks;
    break :blk t;
};

/// A greedy request of `out.len` tokens on the model's own cache, `forced` committed after the first `at` the way the
/// reasoning budget commits its closer: plain steps, or the test drafter's rounds (every tick one, or under the
/// draft backoff `paced`, whose plain ticks ride the serial pipeline a token ahead).
fn decode(x: *Transformer, native: bool, paced: bool, at: usize, forced: []const u32, out: []u32) !void {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, x, &tok, &prompt, @intCast(out.len), .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = native });
    defer gen.deinit(a);
    try testing.expectEqual(native, gen.dspark_enabled);
    try testing.expectEqual(native, gen.dspark_pol != null);
    if (!paced) gen.dspark_pol = null;
    trunk = .{ .x = x, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < out.len) {
        if (n == at) {
            const r = try gen.commitForcedTokens(a, forced);
            defer a.free(r.emitted);
            try testing.expect(!r.stopped);
            @memcpy(out[n..][0..r.emitted.len], r.emitted);
            n += r.emitted.len;
        } else if (native) {
            const res = (try gen.nextDspark(a)) orelse break;
            defer a.free(res.tokens);
            @memcpy(out[n..][0..res.tokens.len], res.tokens);
            n += res.tokens.len;
            // The state holds the prompt and each published token once; `t1` waits outside it.
            if (!paced) try testing.expectEqual(prompt.len + gen.generated_ids.items.len, gen.ctx.cache.step);
            // Every layer holds exactly the committed positions (`NativeDrafter`'s rows rule).
            try expectSettled(&gen.ctx);
        } else {
            out[n] = (try gen.next(a)) orelse break;
            n += 1;
        }
    }
    try testing.expectEqual(out.len, n);
}

/// Every written layer holds `cache.step` rows, and a recurrent model's forward position is the same.
fn expectSettled(ctx: *const ForwardCtx) !void {
    for (ctx.cache.entries) |e| if (e.initialized) try testing.expectEqual(ctx.cache.step, e.offset);
    try testing.expectEqual(ctx.cache.step, ctx.moe_seq_offset.*);
}

/// The plain stream the drafting test drafters copy their drafts from, after the prompt.
var oracle: struct { want: []const u32 = &.{}, prompt_len: u32 = 0 } = .{};

/// Up to three drafts after `t1` at `pos`, copied from the plain stream, the second one wrong on every other position.
fn oracleDrafts(t1: u32, pos: u64, ids: *[4]u32) u32 {
    const idx = pos - oracle.prompt_len;
    const k: u32 = @intCast(@min(3, oracle.want.len -| (idx + 1)));
    ids[0] = t1;
    for (0..k) |i| ids[1 + i] = oracle.want[idx + 1 + i];
    if (k > 1 and idx % 2 == 0) ids[2] = (ids[2] + 1) % 64;
    return k;
}

/// `ids` verified as one forward of the served llama plugin on the slot's own cache (`f.caches`): every row appended,
/// the logits `[rows, vocab]`.
fn verifyRows(m: *anyopaque, f: *const abi.Forward, ids: []const u32) !abi.Array {
    if (f.caches.len != 1 or f.cache_ops == null) return error.NoEngineCache;
    const f2: abi.Forward = .{ .mode = .verify, .logits = .all_rows, .rows = @intCast(ids.len), .tokens = .of(ids), .slots = f.slots, .positions = f.positions, .caches = f.caches, .cache_ops = f.cache_ops };
    var o2: abi.ForwardOut = .{};
    if (!llama.table.forward(m, &f2, &o2).isOk()) return error.VerifyRefused;
    return o2.logits;
}

fn dStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    draftingRound(m, f, out) catch return abi.Verdict.refuse(.failed, "test drafting round");
    return .ok;
}

/// A greedy round that keeps the drafts the verify rows' argmax agrees with and leaves every verified row in the cache.
fn draftingRound(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const pos = f.positions.slice()[0];
    var ids: [4]u32 = undefined;
    const k = oracleDrafts(f.tokens.slice()[0], pos, &ids);
    var g = ops.Graph.init(testing.allocator, trunk.x.s);
    defer g.deinit();
    const logits = try g.adopt(.{ .ctx = (try verifyRows(m, f, ids[0 .. k + 1])).ctx });
    const arg = try g.astype(try g.argmax(try g.reshape(logits, &.{ @intCast(k + 1), -1 }), -1, false), .int32);
    try mlx.check(mlx.mlx_array_eval(arg));
    const best = mlx.mlx_array_data_int32(arg) orelse return error.NoData;
    var a: u32 = 0;
    while (a < k and a < f.accept_cap and ids[1 + a] == @as(u32, @intCast(best[a]))) a += 1;
    out.round = .{ .n = 1 + a, .accepted = a, .next_token = @intCast(best[a]), .rows = k + 1, .position = pos + 1 + a };
    @memcpy(out.round.tokens[0 .. 1 + a], ids[0 .. 1 + a]);
}

const drafting: abi.NativeDrafter = .{ .step = &dStep };
const drafting_hooks: abi.SpecHooks = .{ .native_drafter = &drafting, .trunk_weight = llama.table.spec.?.trunk_weight };
const drafting_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &drafting_hooks;
    break :blk t;
};

const every_round: abi.NativeDrafter = .{ .step = &dStep, .every_round = true };
const every_round_hooks: abi.SpecHooks = .{ .native_drafter = &every_round, .trunk_weight = llama.table.spec.?.trunk_weight };
const every_round_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &every_round_hooks;
    break :blk t;
};

/// A sampled drafter's open verify: where it started and how many drafts it verified.
var open_verify: struct { p0: u64 = 0, drafts: u32 = 0 } = .{};

fn sVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const pos = f.positions.slice()[0];
    var ids: [4]u32 = undefined;
    const k = @min(open_verify.drafts, oracleDrafts(f.tokens.slice()[0], pos, &ids));
    out.logits = verifyRows(m, f, ids[0 .. k + 1]) catch return abi.Verdict.refuse(.failed, "test verify");
    open_verify.p0 = pos;
    out.round = .{ .n = k + 1, .rows = k + 1, .position = pos };
    @memcpy(out.round.tokens[0 .. k + 1], ids[0 .. k + 1]);
    return .ok;
}

fn sFinish(_: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    out.round = .{ .position = open_verify.p0 + 1 + accepted };
    return .ok;
}

const sampled: abi.NativeDrafter = .{ .step = &dStep, .verify = &sVerify, .finish = &sFinish };
const sampled_hooks: abi.SpecHooks = .{ .native_drafter = &sampled, .trunk_weight = llama.table.spec.?.trunk_weight };
const sampled_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &sampled_hooks;
    break :blk t;
};

/// What a group drafter saw and left open: whether the host settles its rounds, and where each slot's verify started.
var group_seen: struct { settles: bool = false, p0: [2]u64 = .{ 0, 0 } } = .{};

/// `step_group`: each lane's greedy round as `dStep` runs it, every verified row left in that slot's cache.
fn gStepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    group_seen.settles = true;
    for (fs[0..n], outs[0..n]) |*f, *out| {
        group_seen.settles = group_seen.settles and f.settles_round;
        draftingRound(m, f, out) catch return abi.Verdict.refuse(.failed, "test group round");
    }
    return .ok;
}

/// `verify_group`: each lane's block verified as `sVerify` does, every row appended to that slot's cache.
fn gVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    group_seen.settles = true;
    for (fs[0..n], outs[0..n], 0..) |*f, *out, k| {
        group_seen.settles = group_seen.settles and f.settles_round;
        const v = sVerify(m, f, out);
        if (!v.isOk()) return v;
        group_seen.p0[k] = open_verify.p0;
    }
    return .ok;
}

fn gFinishGroup(_: *anyopaque, _: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    for (accepted[0..n], outs[0..n], group_seen.p0[0..n]) |a, *out, p0| out.round = .{ .position = p0 + 1 + a };
    return .ok;
}

const grouped: abi.NativeDrafter = .{ .step = &dStep, .verify = &sVerify, .finish = &sFinish, .verify_group = &gVerifyGroup, .finish_group = &gFinishGroup, .step_group = &gStepGroup };
const grouped_hooks: abi.SpecHooks = .{ .native_drafter = &grouped, .trunk_weight = llama.table.spec.?.trunk_weight };
const grouped_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &grouped_hooks;
    break :blk t;
};

fn sixteen(_: *anyopaque) callconv(.c) u32 {
    return 16;
}

/// `grouped`, whose group carries at most 16 slots.
const by16: abi.NativeDrafter = blk: {
    var d = grouped;
    d.group_width = &sixteen;
    break :blk d;
};
const by16_hooks: abi.SpecHooks = .{ .native_drafter = &by16, .trunk_weight = llama.table.spec.?.trunk_weight };
const by16_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &by16_hooks;
    break :blk t;
};

/// A round that reports `t1` committed but appends nothing: it breaks the rows rule.
fn shortStep(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    out.round = .{ .n = 1, .rows = 1, .next_token = 1, .position = f.positions.slice()[0] + 1 };
    out.round.tokens[0] = f.tokens.slice()[0];
    return .ok;
}

const short: abi.NativeDrafter = .{ .step = &shortStep };
const short_hooks: abi.SpecHooks = .{ .native_drafter = &short, .trunk_weight = llama.table.spec.?.trunk_weight };
const short_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &short_hooks;
    break :blk t;
};

const Kind = enum { forward, batched, step, verify, finish, release };

/// A tensor pair on one thread: `b[0]` is rank zero, `b[1]` the worker. The worker runs a step when rank zero sends
/// it, so a call rank zero makes first, or with other inputs, is one whose collectives would not have met.
const Pair = struct {
    b: [2]proof.Served = undefined,
    opened: usize = 0,
    loop: distributed.TensorLoopback = undefined,
    peer: distributed.Peer = undefined,
    calls: [2]std.ArrayList(struct { kind: Kind, asked: u64 }) = @splat(.empty),
    /// What a verify returned, until its finish: every rank must have evaluated it by then.
    logits: [2]mlx.mlx_array = @splat(.{ .ctx = null }),
    /// The rank whose next round fails, and the one whose next round keeps nothing.
    fails: ?usize = null,
    strays: ?usize = null,
    model: LoadedModel = undefined,
    sch: Scheduler = undefined,

    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();

    /// `stages`: what each rank's load drafts with; 0 = its plugin has none.
    fn open(p: *Pair, stages: [2]u32) !void {
        p.* = .{};
        errdefer p.close();
        for (&p.b, stages) |*b, n| {
            try b.open(.{ .quantized = true }, 0x9a7e);
            p.opened += 1;
            const parsed = &b.xfm.config.plugin.?.parsed;
            parsed.caps.tensor_batched = true;
            parsed.caps.batches_decode = true;
            parsed.caps.tensor_drafts = n != 0;
            parsed.spec.native_stages = n;
            parsed.spec.native_block = 4;
            b.xfm.plugin.?.table = &paired_table;
            b.xfm.plugin.?.ladder = cheapLadder();
        }
        const x = &p.b[0].xfm;
        const slots = distributed.liveSlots(&x.config, 4);
        x.config.dist_tensor_slots = slots;
        p.peer = p.loop.open(&p.b[1].xfm, slots);
        driver.joinGroup(x, &p.peer);
        p.model.engine = null;
        p.model.prefix_cache = null;
        p.model.mtp = null;
        p.model.transformer = x;
        p.model.config = &x.config;
        p.sch.io = io;
        p.sch.allocator = testing.allocator;
        p.sch.metrics = null;
        p.sch.force_batched = false;
        p.sch.queue_mu = .init;
        p.sch.decoding = .empty;
        p.sch.decode_tick = null;
        p.sch.inflight_generated_tokens = .init(0);
        pair = p;
        trunk = .{ .x = x };
        open_verify = .{ .drafts = 3 };
    }

    fn close(p: *Pair) void {
        if (p.opened == 2) {
            p.loop.close();
            p.sch.decoding.deinit(testing.allocator);
        }
        for (&p.calls, p.logits) |*c, l| {
            c.deinit(testing.allocator);
            if (l.ctx != null) _ = mlx.mlx_array_free(l);
        }
        for (p.b[0..p.opened]) |*b| b.close();
        oracle = .{};
    }

    fn rankOf(p: *const Pair, m: *anyopaque) usize {
        return @intFromBool(m == p.b[1].xfm.plugin.?.model);
    }

    fn note(p: *Pair, m: *anyopaque, kind: Kind, f: *const abi.Forward, arg: u32) !usize {
        const rank = p.rankOf(m);
        var h = std.hash.Wyhash.init(arg);
        inline for (.{ f.tokens, f.slots, f.positions, f.stop_ids, f.draft_ids, f.round_ms }) |s| h.update(std.mem.sliceAsBytes(s.slice()));
        inline for (.{ f.accept_cap, f.draft_temperature, f.draft_seed }) |v| h.update(std.mem.asBytes(&v));
        if (f.suppress_mask.ctx != null) h.update(std.mem.sliceAsBytes(mlx.mlx_array_data_bool(.{ .ctx = f.suppress_mask.ctx }).?[0..256]));
        const at = p.calls[rank].items.len;
        try p.calls[rank].append(testing.allocator, .{ .kind = kind, .asked = h.final() });
        if (rank == 0 and (p.calls[1].items.len <= at or !std.meta.eql(p.calls[0].items[at], p.calls[1].items[at]))) return error.RanksDiffer;
        return rank;
    }

    fn count(p: *const Pair, kind: Kind) usize {
        var n: usize = 0;
        for (p.calls[0].items) |c| n += @intFromBool(c.kind == kind);
        return n;
    }

    fn start(p: *Pair, native: bool, sampling: SamplingParams, stops: []const u32) !*Slot {
        const a = testing.allocator;
        const s = try Slot.init(a, io, &p.b[0].cfg, .{ .model = &p.model, .prompt_ids = &prompt, .sampling = sampling, .eos_token_ids = stops, .max_tokens = 64, .enable_mtp = native }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined; // never read by the Generator
        s.legacy_gen = try Generator.initWithOptions(io, a, &p.b[0].xfm, &tok, &prompt, 64, sampling, stops, .{ .mtp_enabled = native, .ctx = s.ctx });
        s.legacy_gen.?.dspark_pol = null;
        s.state = .decoding;
        try p.sch.decoding.append(a, s);
        return s;
    }

    /// The request leaves on both ranks, as `finishSlot` ends it.
    fn end(p: *Pair, s: *Slot) !void {
        const id = s.legacy_gen.?.ctx.plugin_slot;
        _ = p.sch.decoding.orderedRemove(std.mem.indexOfScalar(*Slot, p.sch.decoding.items, s).?);
        driver.noteSequenceWith(&p.b[0].xfm, id, &prompt, s.legacy_gen.?.generated_ids.items, true);
        releasePluginSlot(s);
        s.deinit();
        try testing.expect(!p.loop.worker.states.contains(id));
        try testing.expectEqualSlices(@TypeOf(p.calls[0].items[0]), p.calls[0].items, p.calls[1].items);
    }

    fn tick(p: *Pair, kind: enum { main, interleaved }) !void {
        switch (kind) {
            .main => {
                interleave.specYieldTick(p.sch.decoding.items, .main);
                try runDecodeTick(&p.sch, p.sch.decoding.items);
            },
            .interleaved => _ = interleave.interleaveDecodeTick(&p.sch),
        }
        for (p.sch.decoding.items) |s| {
            if (s.error_code) |e| {
                std.debug.print("request failed: {s}\n", .{e});
                return error.RequestFailed;
            }
            try p.expectInStep(&s.legacy_gen.?.ctx);
        }
    }

    /// Both ranks hold the request's committed positions and no more.
    fn expectInStep(p: *Pair, ctx: *const ForwardCtx) !void {
        try expectSettled(ctx);
        const st = p.loop.worker.states.getPtr(ctx.plugin_slot).?;
        try testing.expectEqual(ctx.cache.step, st.pos);
        for (st.kv.entries) |e| try testing.expectEqual(ctx.cache.step, e.offset);
    }

    /// The direct decode's tokens, which the test drafters copy from.
    fn direct(p: *Pair, want: []u32) !void {
        const s = try p.start(false, .{ .temperature = 0 }, &.{});
        while (s.legacy_gen.?.generated_ids.items.len < want.len) try p.tick(.main);
        @memcpy(want, s.legacy_gen.?.generated_ids.items[0..want.len]);
        try p.end(s);
        oracle = .{ .want = want, .prompt_len = prompt.len };
    }

    fn expectTokens(want: []const u32, s: *const Slot) !void {
        const got = s.legacy_gen.?.generated_ids.items;
        try testing.expectEqualSlices(u32, want[0..got.len], got);
    }
};

var pair: *Pair = undefined;

fn pForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    _ = pair.note(m, if (f.mode == .batched_rows) .batched else .forward, f, @backingInt(f.logits)) catch return .refuse(.failed, "the ranks' calls differ");
    return llama.table.forward(m, f, out);
}

fn pStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = pair.note(m, .step, f, 0) catch return .refuse(.failed, "the ranks' calls differ");
    if (pair.fails == rank) return .refuse(.failed, "test round");
    var asked = f.*;
    if (pair.strays == rank) asked.accept_cap = 0;
    return dStep(m, &asked, out);
}

fn pVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = pair.note(m, .verify, f, 0) catch return .refuse(.failed, "the ranks' calls differ");
    if (pair.fails == rank) return .refuse(.failed, "test verify");
    const v = sVerify(m, f, out);
    if (pair.logits[rank].ctx == null) pair.logits[rank] = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&pair.logits[rank], .{ .ctx = out.logits.ctx });
    return v;
}

fn pFinish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = pair.note(m, .finish, &.{ .mode = .verify, .rows = 0, .tokens = .{} }, accepted) catch return .refuse(.failed, "the ranks' calls differ");
    if (!mlx.arrayIsAvailable(pair.logits[rank])) return .refuse(.failed, "a verify's collectives are still open");
    return sFinish(m, accepted, out);
}

fn pRelease(m: *anyopaque, slot: u32) callconv(.c) void {
    _ = pair.note(m, .release, &.{ .mode = .decode, .rows = 0, .tokens = .{} }, slot) catch {};
}

/// The group hooks run on rank zero alone: a call of one is a round the worker never sees.
const paired: abi.NativeDrafter = .{ .step = &pStep, .verify = &pVerify, .finish = &pFinish, .verify_group = &gVerifyGroup, .finish_group = &gFinishGroup, .step_group = &gStepGroup };
const paired_hooks: abi.SpecHooks = .{ .native_drafter = &paired, .trunk_weight = llama.table.spec.?.trunk_weight };
const paired_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &paired_hooks;
    t.forward = &pForward;
    t.release_slot = &pRelease;
    break :blk t;
};

// ── tests ──

test "plugin native drafter: the next round publishes a forced commit's last token, never feeds it to the drafter" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    const forced = [_]u32{ 40, 41 };
    var want: [10]u32 = undefined;
    try decode(&b.xfm, false, false, 3, &forced, &want);
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    b.xfm.plugin.?.ladder = cheapLadder();
    // Every tick a round; then under the request's controller, whose rounds give way to plain ticks as the test
    // drafter's blocks keep verifying nothing, the commit landing among them.
    for ([_]bool{ false, true }) |paced| {
        var got: [10]u32 = undefined;
        rounds_run = 0;
        try decode(&b.xfm, true, paced, 3, &forced, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        try testing.expect(rounds_run > 0 and (!paced or rounds_run < got.len - forced.len));
    }
}

// Bar: a model whose rounds are not timed yet runs none; the request its load times them with runs every cell of the
// ladder, ends by itself and leaves the ladder with the model, and the next request's controller reads it.
test "plugin native drafter: no rounds before the load's timing request, whose ladder the next request reads" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 6, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.dspark_pol.?.rounds == null);
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        rounds_run = 0;
        while (try gen.nextDspark(a)) |res| a.free(res.tokens);
        try testing.expectEqual(@as(usize, 0), rounds_run);
    }
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        var ticks: usize = 0;
        while (try gen.nextDspark(a)) |res| : (ticks += 1) a.free(res.tokens);
        // Every cell for `REPS + 1` ticks (the first round's untimed one drains the plain steps' pipeline).
        try testing.expectEqual((rounds.Timing.PLAIN_CELLS + rounds.MAX_ROWS + 7) * (rounds.Timing.REPS + 1), ticks);
        try testing.expect(gen.done and gen.completion_tokens < 2048);
        gen.keepLadder();
    }
    const l = b.xfm.plugin.?.ladder.?;
    try testing.expectEqual(@as(u32, 7), l.block);
    for ([_]f32{l.plain} ++ l.copies ++ l.drafts[0..8].*) |ms| try testing.expect(std.math.isFinite(ms) and ms > 0);
    try b.xfm.resetCache();
    var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 6, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expectEqual(l.plain, gen.dspark_pol.?.rounds.?.ladder.plain);
}

// Bar: a timing request that ends partway keeps the cells it priced on the model, and the next request resumes the
// sweep where it stopped — so a drafter too slow to time inside one request still gets its ladder (#1583). A resume
// that moves nothing marks the drafter off instead of asking forever.
test "plugin native drafter: a cut-short timing request resumes its cells on the next one" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();
    const total = rounds.Timing.PLAIN_CELLS + rounds.MAX_ROWS + 7;
    var cut: u32 = 0;
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        // Cut the request a few cells into the sweep and read the boundary off the
        // timing state: how many cells price in 31 ticks is the runner's cadence
        // (the untimed drain and proof-tape timing differ per device), so the cut
        // cell is observed, not assumed.
        var ticks: usize = 0;
        while (ticks <= 6 * (rounds.Timing.REPS + 1)) : (ticks += 1)
            if (try gen.nextDspark(a)) |res| a.free(res.tokens) else break;
        // A runner whose greedy numerics finish this fixture inside the window
        // cannot hold a mid-sweep cut; the bar is exercised on the others.
        if (gen.done) return error.SkipZigTest;
        gen.keepLadder();
        try testing.expect(b.xfm.plugin.?.ladder == null);
        cut = b.xfm.plugin.?.timing.?.cell;
        try testing.expect(cut >= 1 and cut < total);
    }
    {
        // A request can end before the sweep does — the fixture's stream stops on
        // a pad run, an idle window's timeout does it on a server. Each request the
        // sweep outlives saves its cells on the plugin and the next one resumes
        // from them; that is the resume the fix exists for, so the test drives it.
        var attempts: u32 = 0;
        while (b.xfm.plugin.?.ladder == null and b.xfm.plugin.?.timing != null and attempts < 2 * total) : (attempts += 1) {
            try b.xfm.resetCache();
            var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
            defer gen.deinit(a);
            gen.timeRounds();
            trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
            while (try gen.nextDspark(a)) |res| a.free(res.tokens);
            gen.keepLadder();
            // The first resume picked the sweep up at or past the cut cell —
            // it did not start over.
            if (attempts == 0) {
                if (b.xfm.plugin.?.timing) |t| try testing.expect(t.cell >= cut);
            }
        }
        // The resumed sweep finished: every cell priced, the ladder kept, the
        // timing state gone. A fixture that cannot finish fails here, not skips.
        try testing.expect(b.xfm.plugin.?.timing == null);
        try testing.expect(b.xfm.plugin.?.ladder != null);
        const l = b.xfm.plugin.?.ladder.?;
        try testing.expectEqual(@as(u32, 7), l.block);
        for ([_]f32{l.plain} ++ l.copies ++ l.drafts[0..8].*) |ms| try testing.expect(std.math.isFinite(ms) and ms > 0);
    }
    {
        // A resume that priced nothing: off for good, not asked on every idle window.
        b.xfm.plugin.?.ladder = null;
        b.xfm.plugin.?.timing = .{ .block = 7, .cell = 3, .rep = 2 };
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        gen.keepLadder();
        try testing.expect(b.xfm.plugin.?.ladder == null);
        try testing.expect(b.xfm.plugin.?.timing == null);
        try testing.expect(b.xfm.plugin.?.ladder_asked);
    }
}

// Bar: a round is handed the request's stop ids, so the drafter never keeps a row past the end of the turn.
test "plugin native drafter: a round is handed the request's stop ids" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &test_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const stops = [_]u32{ 61, 62 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &stops, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    seen_stop_count = 0;
    const res = (try gen.nextDspark(a)) orelse return error.TestUnexpectedStop;
    a.free(res.tokens);
    try testing.expect(gen.eos_token_ids.len > 0);
    try testing.expectEqualSlices(u32, gen.eos_token_ids, seen_stops[0..seen_stop_count]);
}

fn nInactive(_: *anyopaque) callconv(.c) bool {
    return false;
}
const inactive_drafter: abi.NativeDrafter = .{ .step = &nStep, .active = &nInactive };
const inactive_hooks: abi.SpecHooks = .{ .native_drafter = &inactive_drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
const inactive_table: abi.ModelTable = blk: {
    var t = llama.table;
    t.spec = &inactive_hooks;
    break :blk t;
};

// Bar: a drafter its load left out (an M1, the model's kernels off) is no drafter: no stages, so no DSpark arm.
test "plugin native drafter: a load that left its drafter out arms no rounds" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.plugin.?.table = &test_table;
    try testing.expectEqual(@as(u32, 1), driver.nativeStages(&b.xfm));
    b.xfm.plugin.?.table = &inactive_table;
    try testing.expectEqual(@as(u32, 0), driver.nativeStages(&b.xfm));
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(!gen.dspark_enabled);
}

/// The slot the model's forwards were asked to continue (`Forward.adopt_slot`), 0 when none was.
var seen_adopt: u32 = 0;
fn adoptSeeingForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    if (f.adopt_slot != 0) seen_adopt = f.adopt_slot;
    return llama.table.forward(m, f, out);
}
const adopt_table: abi.ModelTable = blk: {
    var t = test_table;
    t.forward = &adoptSeeingForward;
    break :blk t;
};

// Bar: a request that must answer the same twice (greedy, or sampled with a seed) takes neither the drafter state nor
// the answer of the request it repeats; an unseeded sampled one continues both.
test "plugin native drafter: only an unseeded sampled request continues an earlier one" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &adopt_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const answer = [_]u32{ 9, 9, 4, 2 };
    driver.noteSequence(&b.xfm, 7, &prompt, &answer);
    const Case = struct { temperature: f32, seed: ?u64, slot: u32, indexed: usize };
    for ([_]Case{
        .{ .temperature = 0.0, .seed = null, .slot = 0, .indexed = prompt.len },
        .{ .temperature = 1.0, .seed = 42, .slot = 0, .indexed = prompt.len },
        .{ .temperature = 1.0, .seed = null, .slot = 7, .indexed = prompt.len + answer.len },
    }) |case| {
        try b.xfm.resetCache();
        seen_adopt = 0;
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = case.temperature, .seed = case.seed }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expectEqual(case.slot, seen_adopt);
        try testing.expectEqual(case.indexed, (try gen.mtpLookupIndex(a)).toks.items.len);
    }
}

// Bar: a drafter that leaves its rejected rows in the engine's cache decodes the plain stream, every round and every
// plain tick of the backoff after it reading only committed rows.
test "plugin native drafter: a drafter on the engine's cache verifies several rows and the rejected ones leave the cache" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &drafting_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]bool{ false, true }) |paced| {
        var got: [12]u32 = undefined;
        try decode(&b.xfm, true, paced, got.len, &.{}, &got);
        try testing.expectEqualSlices(u32, &want, &got);
    }
}

// Bar: what a request leaves after drafted rounds (the prefix cache's snapshot) holds the committed rows only: restored
// into a fresh slot, it continues the plain stream.
test "plugin native drafter: the cache a drafted request leaves restores to the plain stream" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [10]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &drafting_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 8, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < 7) {
        const res = (try gen.nextDspark(a)) orelse break;
        defer a.free(res.tokens);
        try testing.expectEqualSlices(u32, want[n..][0..res.tokens.len], res.tokens);
        n += res.tokens.len;
    }
    try testing.expectEqual(prompt.len + n, gen.ctx.cache.step);
    var snap = try gen.ctx.cache.snapshot();
    defer snap.deinit();
    var s: proof.Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    try s.kv.restore(&snap);
    s.off = s.kv.step;
    var g = ops.Graph.init(a, b.xfm.s);
    defer g.deinit();
    const ids = [_]i32{@intCast(want[n])};
    const id = try g.argmax(try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &ids))), -1, false);
    try mlx.check(mlx.mlx_array_eval(id));
    var next: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&next, id));
    try testing.expectEqual(want[n + 1], @as(u32, @intCast(next)));
}

// Bar: a sampled round settles at its finish from where its verify started, whether the verify appended drafts the
// finish rejects or only `t1` (the verify's own appends moved `cache.step` before the finish).
test "plugin native drafter: a sampled round's finish leaves the committed rows only" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    const a = testing.allocator;
    var want: [8]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.plugin.?.table = &sampled_table;
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5 };
    for ([_][2]u32{ .{ 3, 1 }, .{ 0, 0 } }) |c| {
        var s: proof.Slot = undefined;
        try s.init(b.layers);
        defer s.deinit();
        trunk = .{ .x = &b.xfm, .ctx = &s.ctx };
        var g = ops.Graph.init(a, b.xfm.s);
        defer g.deinit();
        _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &prompt)));
        open_verify = .{ .drafts = c[0] };
        // `t1` at the prompt's end; positions past the oracle's start draft from the plain stream.
        const v = try driver.nativeVerify(&b.xfm, &s.ctx, want[0], .{ .cap = 4 });
        _ = mlx.mlx_array_free(v.logits);
        try testing.expectEqual(@as(usize, prompt.len + 1 + c[0]), s.kv.step);
        try testing.expectEqual(@as(u64, prompt.len + 1 + c[1]), try driver.nativeFinish(&b.xfm, &s.ctx, c[1]));
        try testing.expectEqual(@as(usize, prompt.len + 1 + c[1]), s.kv.step);
        try expectSettled(&s.ctx);
    }
}

// Bar: a round that commits more than it left in the cache fails the request instead of reading a short history.
test "plugin native drafter: a round that appends less than it commits fails" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &short_table;
    var s: proof.Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    var g = ops.Graph.init(testing.allocator, b.xfm.s);
    defer g.deinit();
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 3, 7, 1 })));
    try testing.expectError(error.PluginForwardFailed, driver.nativeRound(&b.xfm, &s.ctx, 12, .{ .cap = 4 }));
    try testing.expectEqual(@as(usize, 3), s.kv.step);
}

/// Two slots of `b`'s model at the end of the same prompt, for a group round.
fn groupSlots(b: *proof.Served, s: *[2]proof.Slot) !void {
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5 };
    var g = ops.Graph.init(testing.allocator, b.xfm.s);
    defer g.deinit();
    for (s) |*x| _ = try g.adopt(try b.xfm.forwardWith(&x.ctx, try fixture.tokens(&g, &prompt)));
}

/// The plain stream after the prompt, and `b`'s model served by the group drafter.
fn groupModel(b: *proof.Served, want: []u32) !void {
    try decode(&b.xfm, false, false, want.len, &.{}, want);
    oracle = .{ .want = want, .prompt_len = 6 };
    b.xfm.plugin.?.table = &grouped_table;
}

// Bar: a fused group round (`step_group`), one greedy slot and one sampled, settles each slot as a one-slot round does:
// the drafter leaves every verified row in each slot's cache, and after the round each slot's layers hold its round's
// position and both counters equal it.
test "plugin native drafter: a fused group round leaves each slot's layers and counters at its round's position" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [8]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    var s: [2]proof.Slot = undefined;
    try s[0].init(b.layers);
    defer s[0].deinit();
    try s[1].init(b.layers);
    defer s[1].deinit();
    try groupSlots(&b, &s);
    const ctxs = [_]*ForwardCtx{ &s[0].ctx, &s[1].ctx };
    // Three drafts each, the second wrong: the greedy slot keeps one, the sampled one (cap 0) none.
    const asks = [_]driver.RoundAsk{ .{ .cap = 4 }, .{ .cap = 0, .law = .{ .temperature = 1.0, .seed = 7 } } };
    var out: [2]abi.Round = undefined;
    try driver.nativeStepGroup(&b.xfm, &ctxs, &.{ want[0], want[0] }, &asks, &out);
    for (&s, out, [_]u64{ 6 + 2, 6 + 1 }) |*x, r, at| {
        try testing.expectEqual(@as(u32, 4), r.rows);
        try testing.expectEqual(at, r.position);
        try expectSettled(&x.ctx);
        try testing.expectEqual(@as(usize, at), x.kv.step);
    }
    try testing.expect(group_seen.settles);
}

// Bar: a split group round (`verify_group`, the engine's accepts, `finish_group`), one greedy slot and one sampled,
// settles each slot from where its verify started: each slot's layers hold its round's position and both counters
// equal it, though the verify appended every row.
test "plugin native drafter: a split group round leaves each slot's layers and counters at its round's position" {
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [8]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    var s: [2]proof.Slot = undefined;
    try s[0].init(b.layers);
    defer s[0].deinit();
    try s[1].init(b.layers);
    defer s[1].deinit();
    try groupSlots(&b, &s);
    const ctxs = [_]*ForwardCtx{ &s[0].ctx, &s[1].ctx };
    open_verify = .{ .drafts = 3 };
    const asks = [_]driver.RoundAsk{ .{ .cap = 4 }, .{ .cap = 4, .law = .{ .temperature = 1.0, .seed = 7 } } };
    var v: [2]driver.Verified = undefined;
    try driver.nativeVerifyGroup(&b.xfm, &ctxs, &.{ want[0], want[0] }, &asks, &v);
    for (v) |x| _ = mlx.mlx_array_free(x.logits);
    // The verify appended `t1` and three drafts to each slot.
    for (&s) |*x| try testing.expectEqual(@as(usize, 6 + 4), x.kv.step);
    try driver.nativeFinishGroup(&b.xfm, &ctxs, &.{ 1, 0 });
    for (&s, [_]usize{ 6 + 2, 6 + 1 }) |*x, at| {
        try expectSettled(&x.ctx);
        try testing.expectEqual(at, x.kv.step);
    }
    try testing.expect(group_seen.settles);
}

/// A greedy request of `out.len` tokens of DSpark rounds under the policy init gives `x`'s drafter; the plain ticks it ran.
fn decodeRounds(x: *Transformer, out: []u32) !u64 {
    const a = testing.allocator;
    try x.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, x, &tok, &prompt, @intCast(out.len), .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_enabled);
    trunk = .{ .x = x, .ctx = &gen.ctx };
    var n: usize = 0;
    while (n < out.len) {
        const res = (try gen.nextDspark(a)) orelse break;
        defer a.free(res.tokens);
        @memcpy(out[n..][0..res.tokens.len], res.tokens);
        n += res.tokens.len;
        try expectSettled(&gen.ctx);
    }
    try testing.expectEqual(out.len, n);
    return gen.dspark_plain;
}

// Bar: a drafter that declares every round (`NativeDrafter.every_round`) gets no drafting backoff, one that does not
// gets the engine's: init's policy is null for the first, the backoff for the second.
test "plugin native drafter: a drafter that drafts every round gets no backoff, another gets the engine's" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1 };
    for ([_]bool{ true, false }) |every| {
        b.xfm.plugin.?.table = if (every) &every_round_table else &drafting_table;
        try testing.expectEqual(every, driver.nativeEveryRound(&b.xfm));
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 4, .{ .temperature = 0.0 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expect(gen.dspark_enabled);
        try testing.expectEqual(every, gen.dspark_pol == null);
    }
}

// Bar: an every-round drafter's request runs only rounds (no plain tick) and decodes the plain stream; the same drafter
// without the declaration runs the backoff's plain ticks (the red check) and decodes the same stream.
test "plugin native drafter: an every-round drafter runs no plain tick and decodes the plain stream" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]bool{ true, false }) |every| {
        b.xfm.plugin.?.table = if (every) &every_round_table else &drafting_table;
        var got: [12]u32 = undefined;
        const plain = try decodeRounds(&b.xfm, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        if (every) try testing.expectEqual(@as(u64, 0), plain) else try testing.expect(plain > 0);
    }
}

// Bar: a request alone on a tensor pair drafts on both ranks and decodes the direct decode's tokens; a wrong draft leaves
// both ranks' caches, and plain steps between two rounds keep the ranks at one position.
test "plugin native drafter: a tensor pair's drafted tokens are the direct decode's" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Pair = undefined;
    try p.open(.{ 1, 1 });
    defer p.close();
    var want: [28]u32 = undefined;
    try p.direct(&want);
    try testing.expectEqual(0, p.count(.step));
    for ([_]bool{ false, true }) |forced| {
        const s = try p.start(true, .{ .temperature = 0 }, &.{});
        const gen = &s.legacy_gen.?;
        const plain = p.count(.forward);
        try p.tick(.main);
        // A forced commit runs plain, and leaves its last token for the next round to publish.
        if (forced) {
            testing.allocator.free((try gen.commitForcedTokens(testing.allocator, want[gen.generated_ids.items.len..][0..2])).emitted);
            s.completion_tokens = gen.completion_tokens;
        }
        while (gen.generated_ids.items.len < 16) try p.tick(.main);
        // A model that owns its state leaves the worker's cache counter where the request began.
        p.loop.worker.states.getPtr(gen.ctx.plugin_slot).?.kv.step = 0;
        try p.tick(.main);
        try Pair.expectTokens(&want, s);
        const st = gen.dspark_stats;
        try testing.expect(st.accepted[0] > 0 and st.accepted[1] < st.reached[1]);
        try testing.expectEqual(forced, p.count(.forward) > plain);
        try p.end(s);
    }
}

// Bar: a sampled round is drafted by both ranks from one seed and settled by rank zero's count, also where a stop id cuts
// the block or the accept gives up; whatever way a request ends, both ranks free it and the next one starts clean.
test "plugin native drafter: a tensor pair's sampled rounds end at rank zero's count on both ranks" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Pair = undefined;
    try p.open(.{ 1, 1 });
    defer p.close();
    var want: [28]u32 = undefined;
    try p.direct(&want);
    // Sampled, but from the likeliest token alone: the stream is the direct one.
    const top: SamplingParams = .{ .temperature = 1, .top_p = 1e-6, .seed = 5 };
    {
        const s = try p.start(true, top, &.{});
        while (s.legacy_gen.?.generated_ids.items.len < 16) try p.tick(.main);
        try Pair.expectTokens(&want, s);
        try testing.expect(p.count(.finish) > 0 and p.count(.finish) == p.count(.verify) and p.count(.step) == 0);
        try p.end(s);
    }
    {
        // A round's first draft is right wherever it starts: the stop id is one, past the first round.
        const at = for (3..want.len) |i| {
            if (i % 2 == 1 and std.mem.indexOfScalar(u32, want[0..i], want[i]) == null) break i;
        } else return error.NoStopInStream;
        const s = try p.start(true, top, &.{want[at]});
        const gen = &s.legacy_gen.?;
        while (try gen.nextDspark(testing.allocator)) |r| {
            testing.allocator.free(r.tokens);
            try p.expectInStep(&gen.ctx);
        }
        try testing.expectEqualStrings("stop", gen.finish_reason);
        try testing.expectEqualSlices(u32, want[0..at], gen.generated_ids.items);
        try p.end(s);
    }
    {
        const s = try p.start(true, top, &.{});
        const ctx = &s.legacy_gen.?.ctx;
        // Nothing of rank zero's verify is left to run: the finish below meets no unread collective.
        (try driver.nativeVerify(&p.b[0].xfm, ctx, want[0], .{ .cap = 3 })).free();
        try testing.expectEqual(Pair.prompt.len + 1, try driver.nativeFinish(&p.b[0].xfm, ctx, 0));
        try p.expectInStep(ctx);
        try p.end(s);
        try testing.expect(p.peer.ready);
    }
    const next = try p.start(true, .{ .temperature = 0 }, &.{});
    while (next.legacy_gen.?.generated_ids.items.len < 8) try p.tick(.main);
    try Pair.expectTokens(&want, next);
    try p.end(next);
}

// Bar: a request drafts alone, joins the batched decode on its first tick beside another, in the main loop and between
// another prompt's chunks, and drafts again once alone; one that starts beside another drafts no round before it joins.
// Both streams stay the direct decode's across the switches. A drafter on one device keeps its rounds between chunks.
test "plugin native drafter: a tensor pair's drafter yields to batched decode and comes back" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Pair = undefined;
    try p.open(.{ 1, 1 });
    defer p.close();
    var want: [40]u32 = undefined;
    try p.direct(&want);
    const x = &p.b[0].xfm;
    inline for (.{ .main, .interleaved }) |kind| {
        const first = try p.start(true, .{ .temperature = 0 }, &.{});
        for (0..2) |_| try p.tick(.main);
        const second = try p.start(true, .{ .temperature = 0 }, &.{});
        x.plugin.?.dist_peer = null;
        x.plugin.?.table = &sampled_table;
        for (0..3) |_| interleave.specYieldTick(p.sch.decoding.items, .interleaved);
        try testing.expect(!first.legacy_gen.?.spec_disabled_runtime);
        x.plugin.?.table = &paired_table;
        x.plugin.?.dist_peer = &p.peer;
        const steps = p.count(.step);
        const batched = p.count(.batched);
        for (0..5) |_| try p.tick(kind);
        try testing.expectEqual(steps, p.count(.step));
        try testing.expectEqual(batched + 5, p.count(.batched));
        try Pair.expectTokens(&want, second);
        try p.end(second);
        for (0..3) |_| try p.tick(kind);
        try testing.expectEqual(steps + 3, p.count(.step));
        try Pair.expectTokens(&want, first);
        try p.end(first);
    }
}

// Bar: four drafting requests decode plain together while two or more are left; the last one drafts again on every tick
// and is no longer marked as yielded. Every stream is the direct decode's.
test "plugin native drafter: a tensor pair's drafter comes back after a crowd" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Pair = undefined;
    try p.open(.{ 1, 1 });
    defer p.close();
    var want: [40]u32 = undefined;
    try p.direct(&want);
    inline for (.{ .main, .interleaved }) |kind| {
        const last = try p.start(true, .{ .temperature = 0 }, &.{});
        var crowd: [3]*Slot = undefined;
        for (&crowd) |*s| s.* = try p.start(true, .{ .temperature = 0 }, &.{});
        const steps = p.count(.step);
        for (crowd) |s| {
            for (0..2) |_| try p.tick(kind);
            try testing.expect(last.legacy_gen.?.spec_disabled_runtime);
            try Pair.expectTokens(&want, s);
            try p.end(s);
        }
        try testing.expectEqual(steps, p.count(.step));
        for (0..3) |_| try p.tick(kind);
        try testing.expectEqual(steps + 3, p.count(.step));
        try testing.expect(!last.legacy_gen.?.spec_disabled_runtime);
        try Pair.expectTokens(&want, last);
        try p.end(last);
    }
}

// Bar: a rank whose load does not draft, or drafts otherwise, leaves the whole group on plain decode.
test "plugin native drafter: a tensor pair whose ranks do not draft alike decodes plain" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    for ([_][2]u32{ .{ 1, 0 }, .{ 0, 1 }, .{ 1, 2 } }) |stages| {
        var p: Pair = undefined;
        try p.open(stages);
        defer p.close();
        try testing.expect(driver.nativeDrafter(&p.b[0].xfm) == null);
        // Another block with the same stages is another drafter too.
        const word = distributed.draftWord(&p.b[1].xfm);
        const block = &p.b[1].xfm.config.plugin.?.parsed.spec.native_block;
        block.* += 1;
        try testing.expect((stages[1] == 0) == (word == distributed.draftWord(&p.b[1].xfm)));
        block.* -= 1;
        const s = try p.start(true, .{ .temperature = 0 }, &.{});
        try testing.expect(!s.legacy_gen.?.dspark_enabled);
        while (s.legacy_gen.?.generated_ids.items.len < 6) try p.tick(.main);
        try testing.expectEqual(0, p.count(.step));
        try p.end(s);
    }
}

// Bar: a rank that fails a round, keeps another count, stands elsewhere or loses the request mid-round ends the group: no
// later step is sent to a worker that would pair it with the wrong collectives.
test "plugin native drafter: a tensor pair whose ranks part in a round takes no further step" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const Case = struct { fails: ?usize = null, strays: ?usize = null, split: bool = false, ahead: bool = false };
    for ([_]Case{ .{ .fails = 0 }, .{ .fails = 1 }, .{ .strays = 1 }, .{ .ahead = true }, .{ .fails = 0, .split = true }, .{ .split = true } }) |c| {
        var p: Pair = undefined;
        try p.open(.{ 1, 1 });
        defer p.close();
        var want: [8]u32 = undefined;
        try p.direct(&want);
        const s = try p.start(true, .{ .temperature = 0 }, &.{});
        const x = &p.b[0].xfm;
        const ctx = &s.legacy_gen.?.ctx;
        const before = p.calls[1].items.len;
        p.fails = c.fails;
        p.strays = c.strays;
        if (c.ahead) p.loop.worker.states.getPtr(ctx.plugin_slot).?.pos += 1;
        if (c.split) {
            if (driver.nativeVerify(x, ctx, want[0], .{ .cap = 3 })) |v| {
                v.free();
                distributed.broadcastPluginTpFree(&p.peer, ctx.plugin_slot);
            } else |_| {}
        } else if (driver.nativeRound(x, ctx, want[0], .{ .cap = 3 })) |_| return error.TestExpectedError else |_| {}
        if (c.ahead) try testing.expectEqual(before, p.calls[1].items.len);
        try testing.expect(p.peer.failed and !p.peer.ready);
        const sent = p.calls[1].items.len;
        try testing.expectError(error.DistWorkerLoadFailed, driver.nativeRound(x, ctx, want[0], .{ .cap = 3 }));
        try testing.expectEqual(sent, p.calls[1].items.len);
        _ = p.sch.decoding.pop();
        releasePluginSlot(s);
        s.deinit();
    }
}

// Bar: the worker has no tokenizer: rank zero's suppress mask reaches its drafter with the first round.
test "plugin native drafter: a tensor pair's worker drafts under rank zero's suppress mask" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Pair = undefined;
    try p.open(.{ 1, 1 });
    defer p.close();
    var want: [8]u32 = undefined;
    try p.direct(&want);
    var masked: [256]bool = @splat(false);
    masked[7] = true;
    masked[255] = true;
    const x = &p.b[0].xfm;
    x.suppress_mask = mlx.mlx_array_new_data(&masked, &.{masked.len}, 1, .bool_);
    const s = try p.start(true, .{ .temperature = 0 }, &.{});
    for (0..2) |_| try p.tick(.main);
    try testing.expectEqualSlices(bool, &masked, mlx.mlx_array_data_bool(p.b[1].xfm.suppress_mask.?).?[0..masked.len]);
    try p.end(s);
}

// Bar: requests that gave up drafting for the batched group, being more than a group round carries (17 for 16) or beside
// one that never drafts, stay plain while that company lasts and draft again once it has left. Every answer is the plain
// stream.
test "plugin native drafter: requests draft again once the company they decoded plain with has left" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    var want: [40]u32 = undefined;
    try groupModel(&b, &want);
    defer oracle = .{};
    b.xfm.plugin.?.table = &by16_table;
    b.xfm.plugin.?.ladder = cheapLadder();
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    trunk = .{ .x = &b.xfm };
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const greedy: @FieldType(Generator, "sampling") = .{ .temperature = 0.0 };
    var tok: Tokenizer = undefined; // never read by the Generator
    var model: LoadedModel = undefined;
    model.engine = null;
    model.prefix_cache = null;
    model.mtp = null;
    model.transformer = &b.xfm;
    model.config = &b.xfm.config;
    var sch: Scheduler = undefined;
    sch.io = io;
    sch.allocator = a;
    sch.metrics = null;
    sch.force_batched = false;
    sch.no_batched_decode = false;
    sch.decode_tick = null;
    sch.inflight_generated_tokens = .init(0);
    // `stay` of the `drafting` requests outlast the others.
    for ([_]struct { drafting: usize, plain: usize, stay: usize }{ .{ .drafting = 17, .plain = 0, .stay = 8 }, .{ .drafting = 1, .plain = 1, .stay = 1 } }) |c| {
        var buf: [17]*Slot = undefined;
        var n: usize = 0;
        defer for (buf[0..n]) |s| s.deinit();
        while (n < c.drafting + c.plain) {
            const native = n < c.drafting;
            const s = try Slot.init(a, io, &b.cfg, .{ .model = &model, .prompt_ids = &prompt, .sampling = greedy, .eos_token_ids = &.{}, .max_tokens = want.len, .enable_mtp = native }, .dense);
            buf[n] = s;
            n += 1;
            s.legacy_gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, want.len, greedy, &.{}, .{ .mtp_enabled = native, .ctx = s.ctx });
            s.state = .decoding;
        }
        const stayed = buf[0..c.stay];
        var rounds_at: [17]u64 = undefined;
        for (0..12) |tick| {
            const active = if (tick < 6) buf[0..n] else stayed;
            interleave.specYieldTick(active, .main);
            try runDecodeTick(&sch, active);
            for (active) |s| {
                const gen = &s.legacy_gen.?;
                try testing.expect(s.error_code == null);
                try testing.expectEqualSlices(u32, want[0..gen.generated_ids.items.len], gen.generated_ids.items);
            }
            if (tick >= 1) for (stayed, rounds_at[0..c.stay]) |s, *at| {
                const now = s.legacy_gen.?.dspark_attempted;
                if (tick > 1 and tick < 6) try testing.expectEqual(at.*, now);
                if (tick < 6) at.* = now;
            };
        }
        for (stayed, rounds_at[0..c.stay]) |s, at| try testing.expect(s.legacy_gen.?.dspark_attempted > at);
    }
}
