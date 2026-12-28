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
const CaptureLayers = @import("../forward_ctx.zig").CaptureLayers;
const plain_step = @import("../generate/plain_step.zig");
const HotPrefixCache = @import("../cache/prefix_cache.zig").HotPrefixCache;
const Generator = @import("../generate/generator.zig").Generator;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../transformer.zig").Transformer;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const runDecodeTick = @import("../decode.zig").runDecodeTick;
const specYieldTick = @import("../prefill_interleave.zig").specYieldTick;
const releasePluginSlot = @import("../finish.zig").releasePluginSlot;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;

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
    var k = oracleDrafts(f.tokens.slice()[0], pos, &ids);
    // A whole round verifies no stop id (`Forward.stop_ids`).
    k = @intCast(std.mem.indexOfAny(u32, ids[1 .. 1 + k], f.stop_ids.slice()) orelse k);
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

/// The rounds without drafts `plainStep` ran.
var plain_rounds_run: u64 = 0;

/// `dStep`, which runs the engine's plain steps too.
fn plainStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    if (f.accept_cap > 0 or f.draft_ids.len > 0) return dStep(m, f, out);
    const drafts = oracle;
    defer oracle = drafts;
    oracle.want = &.{};
    plain_rounds_run += 1;
    return dStep(m, f, out);
}

fn yes(_: *anyopaque) callconv(.c) bool {
    return true;
}

fn no(_: *anyopaque) callconv(.c) bool {
    return false;
}

fn plainTable(comptime runs: *const fn (*anyopaque) callconv(.c) bool, comptime size: u32) abi.ModelTable {
    const T = struct {
        const nd: abi.NativeDrafter = .{ .size = size, .step = &plainStep, .verify = &sVerify, .finish = &sFinish, .plain_rounds = runs };
        const hooks: abi.SpecHooks = .{ .native_drafter = &nd, .trunk_weight = llama.table.spec.?.trunk_weight };
    };
    var t = llama.table;
    t.spec = &T.hooks;
    t.forward = &widthForward;
    return t;
}

/// The most rows one of the engine's own forwards had.
var widest: u32 = 0;

fn widthForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    widest = @max(widest, f.rows);
    return llama.table.forward(m, f, out);
}

const plain_rounds_table = plainTable(&yes, @sizeOf(abi.NativeDrafter));
const no_plain_rounds_table = plainTable(&no, @sizeOf(abi.NativeDrafter));
/// Built before the field: the engine reads nothing past the table's size.
const older_table = plainTable(&yes, @offsetOf(abi.NativeDrafter, "plain_rounds"));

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
var group_seen: struct { settles: bool = false, p0: [4]u64 = @splat(0) } = .{};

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

const Kind = enum { forward, batched, step, verify, finish, step_group, verify_group, finish_group, release };

/// A tensor group on one thread: `b[0]` is rank zero, the others its workers. A worker runs a step when rank zero sends
/// it, so a call rank zero makes first, or with other inputs, is one whose collectives would not have met.
const Ranks = struct {
    size: usize,
    b: [4]proof.Served = undefined,
    opened: usize = 0,
    hooks: [4]abi.SpecHooks = undefined,
    tables: [4]abi.ModelTable = undefined,
    loop: distributed.TensorLoopback = undefined,
    peer: distributed.Peer = undefined,
    calls: [4]std.ArrayList(struct { kind: Kind, asked: u64 }) = @splat(.empty),
    /// What a verify returned for each request, until its finish: every rank must have evaluated it by then.
    logits: [4][4]mlx.mlx_array = @splat(@splat(.{ .ctx = null })),
    /// Rank zero's call that fails, and the worker whose next group round keeps less for its last request.
    fails: ?Kind = null,
    strays: ?usize = null,
    /// `step_group` refuses every round.
    declines: bool = false,
    model: LoadedModel = undefined,
    sch: Scheduler = undefined,

    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    /// An id no stream here holds.
    const masked = 200;

    /// What a rank's load drafts with; `stages` 0 = its plugin has no drafter.
    const Load = struct { drafter: *const abi.NativeDrafter = &group_drafter, stages: u32 = 1, block: u32 = 4 };

    fn open(p: *Ranks, loads: []const Load) !void {
        p.* = .{ .size = loads.len };
        errdefer p.close();
        var xfms: [4]*Transformer = undefined;
        for (loads, 0..) |load, k| {
            const b = &p.b[k];
            try b.open(.{ .quantized = true }, 0x9a7e);
            p.opened += 1;
            xfms[k] = &b.xfm;
            const parsed = &b.xfm.config.plugin.?.parsed;
            parsed.caps.tensor_batched = true;
            parsed.caps.batches_decode = true;
            parsed.caps.tensor_drafts = load.stages != 0;
            parsed.spec.native_stages = load.stages;
            parsed.spec.native_block = load.block;
            p.hooks[k] = .{ .native_drafter = load.drafter, .trunk_weight = llama.table.spec.?.trunk_weight };
            p.tables[k] = llama.table;
            p.tables[k].spec = &p.hooks[k];
            p.tables[k].forward = &rForward;
            p.tables[k].release_slot = &rRelease;
            b.xfm.plugin.?.table = &p.tables[k];
            // Every tick is a round, never the plain pipeline.
            b.xfm.plugin.?.ladder = .{ .plain = 1000, .copies = @splat(std.math.inf(f32)), .drafts = @splat(1), .block = 7 };
        }
        const x = xfms[0];
        var mask: [256]bool = @splat(false);
        mask[masked] = true;
        x.suppress_mask = mlx.mlx_array_new_data(&mask, &.{mask.len}, 1, .bool_);
        const slots = distributed.tensorSlots(x.config.caps(), 4);
        x.config.dist_tensor_slots = slots;
        p.peer = p.loop.open(xfms[0..p.size], slots);
        driver.joinGroup(x, &p.peer);
        p.model.engine = null;
        p.model.prefix_cache = null;
        p.model.mtp = null;
        p.model.transformer = x;
        p.model.config = &x.config;
        p.sch.io = std.Io.Threaded.global_single_threaded.io();
        p.sch.allocator = testing.allocator;
        p.sch.metrics = null;
        p.sch.force_batched = false;
        p.sch.decoding = .empty;
        p.sch.inflight_generated_tokens = .init(0);
        ranks = p;
        trunk = .{ .x = x };
        open_verify = .{ .drafts = 3 };
    }

    /// Requests a failed group left behind end here.
    fn close(p: *Ranks) void {
        if (p.opened == p.size) {
            while (p.sch.decoding.pop()) |s| {
                releasePluginSlot(s);
                s.deinit();
            }
            p.loop.close();
            p.sch.decoding.deinit(testing.allocator);
        }
        for (&p.calls, p.logits) |*c, rows| {
            c.deinit(testing.allocator);
            for (rows) |l| if (l.ctx != null) {
                _ = mlx.mlx_array_free(l);
            };
        }
        for (p.b[0..p.opened]) |*b| b.close();
        oracle = .{};
    }

    /// Notes one call; rank zero's must be the one every worker has already made.
    fn note(p: *Ranks, m: *anyopaque, kind: Kind, fs: []const abi.Forward, arg: u32) !usize {
        const rank = for (p.b[0..p.size], 0..) |*b, k| {
            if (m == b.xfm.plugin.?.model) break k;
        } else unreachable;
        if (rank == 0 and p.fails == kind) return error.TestFails;
        var h = std.hash.Wyhash.init(arg);
        for (fs) |*f| {
            inline for (.{ f.tokens, f.slots, f.positions, f.stop_ids, f.draft_ids, f.round_ms }) |x| h.update(std.mem.sliceAsBytes(x.slice()));
            inline for (.{ f.accept_cap, f.draft_temperature, f.draft_seed, f.top_k, f.top_p, f.min_p }) |v| h.update(std.mem.asBytes(&v));
            if (f.suppress_mask.ctx != null) h.update(std.mem.sliceAsBytes(mlx.mlx_array_data_bool(.{ .ctx = f.suppress_mask.ctx }).?[0..256]));
        }
        const at = p.calls[rank].items.len;
        try p.calls[rank].append(testing.allocator, .{ .kind = kind, .asked = h.final() });
        if (rank == 0) for (p.calls[1..p.size]) |c| {
            if (c.items.len <= at or !std.meta.eql(p.calls[0].items[at], c.items[at])) return error.RanksDiffer;
        };
        return rank;
    }

    fn keep(p: *Ranks, rank: usize, outs: []const abi.ForwardOut) void {
        for (outs, p.logits[rank][0..outs.len]) |o, *l| {
            if (l.ctx == null) l.* = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(l, .{ .ctx = o.logits.ctx });
        }
    }

    fn count(p: *const Ranks, kind: Kind) usize {
        var n: usize = 0;
        for (p.calls[0].items) |c| n += @intFromBool(c.kind == kind);
        return n;
    }

    fn start(p: *Ranks, native: bool, sampling: SamplingParams) !*Slot {
        const a = testing.allocator;
        const s = try Slot.init(a, p.sch.io, &p.b[0].cfg, .{ .model = &p.model, .prompt_ids = &prompt, .sampling = sampling, .eos_token_ids = &.{masked}, .max_tokens = 64, .enable_mtp = native }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined; // never read by the Generator
        s.legacy_gen = try Generator.initWithOptions(p.sch.io, a, &p.b[0].xfm, &tok, &prompt, 64, sampling, &.{masked}, .{ .mtp_enabled = native, .ctx = s.ctx });
        s.state = .decoding;
        try p.sch.decoding.append(a, s);
        return s;
    }

    /// The request leaves on every rank, as `finishSlot` ends it.
    fn end(p: *Ranks, s: *Slot) !void {
        const id = s.legacy_gen.?.ctx.plugin_slot;
        _ = p.sch.decoding.orderedRemove(std.mem.indexOfScalar(*Slot, p.sch.decoding.items, s).?);
        driver.noteSequenceWith(&p.b[0].xfm, id, &prompt, s.legacy_gen.?.generated_ids.items, true);
        releasePluginSlot(s);
        s.deinit();
        for (p.loop.workers[1..p.size], p.calls[1..p.size]) |*w, c| {
            try testing.expect(!w.states.contains(id));
            try testing.expectEqualSlices(@TypeOf(c.items[0]), p.calls[0].items, c.items);
        }
    }

    /// One decode tick; every rank then holds each request's committed positions and no more.
    fn tick(p: *Ranks) !void {
        const live = p.sch.decoding.items;
        // A model whose layer 0 is recurrent never moves this counter, and no model that owns its state does on a worker.
        if (p.b[0].xfm.plugin.?.positions != .kv_step) for (live) |s| {
            s.legacy_gen.?.ctx.cache.step = 0;
        };
        for (p.loop.workers[1..p.size]) |*w| for (live) |s| {
            if (w.states.getPtr(s.legacy_gen.?.ctx.plugin_slot)) |st| st.kv.step = 0;
        };
        specYieldTick(live);
        try runDecodeTick(&p.sch, live);
        for (live) |s| {
            try testing.expect(s.error_code == null);
            try p.expectInStep(&s.legacy_gen.?.ctx);
        }
    }

    fn expectInStep(p: *Ranks, ctx: *const ForwardCtx) !void {
        try expectSettled(ctx);
        for (p.loop.workers[1..p.size]) |*w| {
            const st = w.states.getPtr(ctx.plugin_slot).?;
            try testing.expectEqual(ctx.moe_seq_offset.*, st.pos);
            for (st.kv.entries) |e| try testing.expectEqual(st.pos, e.offset);
        }
    }

    /// The tokens a request alone decodes in `ids.len` or a few more.
    fn alone(p: *Ranks, native: bool, sampling: SamplingParams, ids: []u32) !void {
        const s = try p.start(native, sampling);
        const got = &s.legacy_gen.?.generated_ids;
        while (got.items.len < ids.len) try p.tick();
        @memcpy(ids, got.items[0..ids.len]);
        try p.end(s);
    }
};

var ranks: *Ranks = undefined;
const calls_differ: abi.Verdict = .refuse(.failed, "the ranks' calls differ");

fn rForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    _ = ranks.note(m, if (f.mode == .batched_rows) .batched else .forward, f[0..1], @backingInt(f.logits)) catch return calls_differ;
    return llama.table.forward(m, f, out);
}

fn rRelease(m: *anyopaque, slot: u32) callconv(.c) void {
    _ = ranks.note(m, .release, &.{}, slot) catch {};
}

fn rStep(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    _ = ranks.note(m, .step, f[0..1], 0) catch return calls_differ;
    return dStep(m, f, out);
}

/// The law of the drafts, all of it on the ones made. A round with a law takes one sampler on every backend, alone and in
/// a group; without it a lone round on Metal draws through `gumbel_reject`, whose draws are others for the same seed.
fn pointLaw(f: *const abi.Forward, out: *abi.ForwardOut) void {
    const k = out.round.n -| 1;
    if (k == 0 or f.draft_temperature == 0) return;
    const shape = mlx.getShape(.{ .ctx = out.logits.ctx });
    const vocab: usize = @intCast(shape[shape.len - 1]);
    var law: [3 * 256]f32 = @splat(0);
    for (out.round.tokens[1..][0..k], 0..) |id, i| law[i * vocab + id] = 1;
    out.draft_probs = .{ .ctx = mlx.mlx_array_new_data(&law, &.{ @intCast(k), @intCast(vocab) }, 2, .float32).ctx };
}

fn rVerify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .verify, f[0..1], 0) catch return calls_differ;
    const v = sVerify(m, f, out);
    if (v.isOk()) pointLaw(f, out);
    ranks.keep(rank, out[0..1]);
    return v;
}

fn rFinish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .finish, &.{}, accepted) catch return calls_differ;
    if (!mlx.arrayIsAvailable(ranks.logits[rank][0])) return .refuse(.failed, "a verify's collectives are still open");
    return sFinish(m, accepted, out);
}

fn rStepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .step_group, fs[0..n], n) catch return calls_differ;
    if (ranks.declines) return .refuse(.unsupported, "test filter");
    var asked: [4]abi.Forward = undefined;
    @memcpy(asked[0..n], fs[0..n]);
    if (ranks.strays == rank) asked[n - 1].accept_cap = 0;
    return gStepGroup(m, &asked, outs, n);
}

fn rVerifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .verify_group, fs[0..n], n) catch return calls_differ;
    const v = gVerifyGroup(m, fs, outs, n);
    if (v.isOk()) for (fs[0..n], outs[0..n]) |*f, *o| pointLaw(f, o);
    ranks.keep(rank, outs[0..n]);
    return v;
}

fn rFinishGroup(m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const rank = ranks.note(m, .finish_group, &.{.{ .mode = .verify, .rows = 0, .tokens = .of(accepted[0..n]), .slots = .of(slots[0..n]) }}, n) catch return calls_differ;
    for (ranks.logits[rank][0..n]) |l| if (!mlx.arrayIsAvailable(l)) return .refuse(.failed, "a verify's collectives are still open");
    return gFinishGroup(m, slots, accepted, outs, n);
}

fn twoWide(_: *anyopaque) callconv(.c) u32 {
    return 2;
}

const single_drafter: abi.NativeDrafter = .{ .step = &rStep, .verify = &rVerify, .finish = &rFinish };
const split_drafter: abi.NativeDrafter = .{ .step = &rStep, .verify = &rVerify, .finish = &rFinish, .verify_group = &rVerifyGroup, .finish_group = &rFinishGroup };
const group_drafter: abi.NativeDrafter = blk: {
    var nd = split_drafter;
    nd.step_group = &rStepGroup;
    break :blk nd;
};
const plain_drafter: abi.NativeDrafter = blk: {
    var nd = group_drafter;
    nd.plain_rounds = &yes;
    break :blk nd;
};
const narrow_drafter: abi.NativeDrafter = blk: {
    var nd = group_drafter;
    nd.group_width = &twoWide;
    break :blk nd;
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

// Bar: the load's timing request is sampled (`warm_requests.ROUNDS`). For a model with a plain step of its own its last cells
// run on that step, and a greedy request is priced on it; a sampled one keeps the serial pipeline's price.
test "plugin native drafter: the load times the model's own plain step, which prices a greedy request" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 0x9a7e);
    defer b.close();
    b.xfm.plugin.?.table = &plain_rounds_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 8;
    const a = testing.allocator;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 2048, .{ .temperature = 1.0, .seed = 1 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        gen.timeRounds();
        trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
        open_verify.drafts = 3;
        var own: [2]u64 = @splat(0);
        while (true) {
            const before = plain_rounds_run;
            const res = (try gen.nextDspark(a)) orelse break;
            a.free(res.tokens);
            // A step is priced at the start of the next one, so its cell is still the current one.
            const t = &gen.dspark_pol.?.timing.?;
            if (t.next().?.kind == .plain) own[@intFromBool(t.greedyPart())] += plain_rounds_run - before;
        }
        // The first step of the greedy cells publishes what the round before it left in flight.
        try testing.expectEqual(@as(u64, 0), own[0]);
        try testing.expect(own[1] >= rounds.Timing.PLAIN_CELLS * (rounds.Timing.REPS + 1) - 1);
        gen.keepLadder();
    }
    var l = &b.xfm.plugin.?.ladder.?;
    try testing.expect(std.math.isFinite(l.plain_greedy.?) and l.plain_greedy.? > 0);
    l.plain = 10;
    l.plain_greedy = 6;
    for ([_]f32{ 0, 1 }, [_]f32{ 6, 10 }) |temperature, price| {
        try b.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, &prompt, 6, .{ .temperature = temperature, .seed = 1 }, &.{}, .{ .mtp_enabled = true });
        defer gen.deinit(a);
        try testing.expectEqual(price, gen.dspark_pol.?.rounds.?.ladder.plain);
    }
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

// Bar: a sampled round keeps nothing past the thinking closer under a split thinking temperature.
test "plugin native drafter: a sampled round stops at the thinking closer under a split thinking temperature" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    // A seed whose greedy stream does not repeat.
    try b.open(.{ .quantized = true }, 0x9a87);
    defer b.close();
    const a = testing.allocator;
    var want: [8]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    open_verify = .{ .drafts = 3 };
    b.xfm.plugin.?.table = &sampled_table;
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    b.xfm.config.plugin.?.parsed.spec.native_block = 4;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    const closer = want[1];
    var bound: @import("../../../sdk/request/forced.zig").ThinkBound = .{ .budget = std.math.maxInt(u32), .opener_id = null, .closer_id = closer, .forced = &.{}, .in_think = true };
    // Sampled, but min_p 1 leaves only the argmax, so a right draft is always kept.
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), a, &b.xfm, &tok, &prompt, 16, .{ .temperature = 0.6, .thinking_temperature = 0.9, .min_p = 1.0, .think_bound = &bound, .seed = 3 }, &.{}, .{ .mtp_enabled = true });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_stochastic);
    try testing.expectEqual(want[0], gen.next_token_id);
    gen.dspark_pol = null;
    trunk = .{ .x = &b.xfm, .ctx = &gen.ctx };
    const res = (try gen.nextDspark(a)) orelse return error.TestUnexpectedStop;
    defer a.free(res.tokens);
    try testing.expectEqualSlices(u32, want[0..1], res.tokens);
    try testing.expectEqual(closer, gen.next_token_id);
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

// Bar: a drafter that runs plain steps itself (`NativeDrafter.plain_rounds`) gets each of a greedy request's plain ticks as
// a `step` without drafts, one that says no or was built before the field gets none, and all decode the plain stream.
test "plugin native drafter: a drafter that runs plain steps gets the plain ticks as rounds without drafts" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var b: proof.Served = undefined;
    try b.open(.{ .quantized = true }, 14);
    defer b.close();
    var want: [12]u32 = undefined;
    try decode(&b.xfm, false, false, want.len, &.{}, &want);
    oracle = .{ .want = &want, .prompt_len = 6 };
    defer oracle = .{};
    b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
    for ([_]*const abi.ModelTable{ &plain_rounds_table, &no_plain_rounds_table, &older_table }) |table| {
        const runs = table == &plain_rounds_table;
        b.xfm.plugin.?.table = table;
        plain_rounds_run = 0;
        var got: [12]u32 = undefined;
        const plain = try decodeRounds(&b.xfm, &got);
        try testing.expectEqualSlices(u32, &want, &got);
        try testing.expect(plain > 0);
        // The budget's last token is a round of its own; the serial pipeline has it in flight already.
        try testing.expectEqual(if (runs) plain + 1 else 0, plain_rounds_run);
    }
}

/// Requests with drafts off on one served model, ticked as the scheduler ticks them.
const Off = struct {
    b: proof.Served = undefined,
    model: LoadedModel = undefined,
    sch: Scheduler = undefined,
    const seed = 14; // a reply of ten different tokens in twelve
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };

    fn open(o: *Off) !void {
        try o.b.open(.{ .quantized = true }, seed);
        o.b.xfm.config.plugin.?.parsed.spec.native_stages = 1;
        o.model.engine = null;
        o.model.prefix_cache = null;
        o.model.mtp = null;
        o.model.tokenizer = null;
        o.model.transformer = &o.b.xfm;
        o.model.config = &o.b.xfm.config;
        o.sch = @import("../commit.zig").cacheScheduler(testing.allocator);
        o.sch.decoding = .empty;
        o.sch.force_batched = false;
        o.sch.no_batched_decode = false;
        o.sch.decode_tick = null;
        o.sch.inflight_generated_tokens = .init(0);
        oracle = .{};
        plain_rounds_run = 0;
    }

    fn tick(o: *Off, slots: []const *Slot) !void {
        var live: [2]*Slot = undefined;
        @memcpy(live[0..slots.len], slots);
        try runDecodeTick(&o.sch, live[0..slots.len]);
    }

    /// Where the reply first says its last new token: a stop that ends it there and no sooner.
    fn stopAt(want: []const u32) !usize {
        var at: usize = 0;
        for (want[0 .. want.len - 6], 0..) |t, i| if (std.mem.indexOfScalar(u32, want[0..i], t) == null) {
            at = i;
        };
        errdefer std.debug.print("reply {any}\n", .{want});
        try testing.expect(at > 1);
        return at;
    }

    fn start(o: *Off, sampling: SamplingParams, logprobs_n: u32, eos: []const u32) !*Slot {
        const a = testing.allocator;
        const s = try Slot.init(a, o.sch.io, &o.b.cfg, .{ .model = &o.model, .prompt_ids = &prompt, .sampling = sampling, .eos_token_ids = eos, .max_tokens = 12, .logprobs_n = logprobs_n, .enable_mtp = false }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined; // never read by the Generator
        s.legacy_gen = try Generator.initWithOptions(o.sch.io, a, &o.b.xfm, &tok, &prompt, 12, sampling, eos, .{ .mtp_enabled = false, .logprobs_n = logprobs_n, .ctx = s.ctx });
        s.legacy_gen.?.logprobs_n = logprobs_n;
        s.state = .decoding;
        trunk = .{ .x = &o.b.xfm, .ctx = &s.legacy_gen.?.ctx };
        return s;
    }
};

// Bar: a greedy request with drafts off runs its plain steps as the model's own and drafts nothing; one that asks for
// more than the model's pick stays serial. Either way it says, ends and keeps what it did before, also where the host
// forces tokens or holds a tool's name.
test "plugin native drafter: a request with drafts off takes the model's own plain steps, word for word" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    const x = &o.b.xfm;
    var want: [12]u32 = undefined;
    try decode(x, false, false, want.len, &.{}, &want);
    const at_stop = try Off.stopAt(&want);
    const arena = std.heap.ArenaAllocator.init(testing.allocator);
    var bytes: [256]?[]const u8 = @splat(null);
    bytes[want[5] ^ 1] = "a";
    var tb = try @import("../../../sdk/grammar/token_mask.zig").TokenBytes.init(arena, &bytes, 2);
    defer tb.deinit();
    var cjk: [256]bool = @splat(false);
    cjk[want[3]] = true;
    x.suppress_mask_cjk = mlx.mlx_array_new_data(&cjk, &.{cjk.len}, 1, .bool_);
    const greedy: SamplingParams = .{ .temperature = 0 };
    const Case = struct { sampling: SamplingParams = greedy, logprobs: u32 = 0, stop: bool = false, think: bool = false, name: bool = false, delta: i32 = 0, runs: u64 = 0 };
    for ([_]Case{
        // The first tick publishes what the prompt's pass left, the last token needs no step.
        .{ .runs = 10 },
        .{ .stop = true, .runs = at_stop - 1 },
        .{ .think = true, .runs = 7 },
        .{ .name = true, .runs = 10 },
        .{ .logprobs = 2 },
        .{ .sampling = .{ .temperature = 0, .repeat_penalty = 1.5 } },
        .{ .sampling = .{ .temperature = 0.8, .seed = 7 } },
        .{ .sampling = .{ .temperature = 0.8, .top_k = 1, .seed = 7 } },
        .{ .sampling = .{ .temperature = 0, .suppress_cjk = true } },
        .{ .delta = 3 },
    }, 0..) |c, at| {
        errdefer std.debug.print("case {d}\n", .{at});
        var said: [2][12]u32 = undefined;
        var n: [2]usize = undefined;
        var wide: [2]u32 = undefined;
        for ([_]*const abi.ModelTable{ &no_plain_rounds_table, &plain_rounds_table }, 0..) |table, k| {
            x.plugin.?.table = table;
            plain_rounds_run = 0;
            var ask = c.sampling;
            var bound: @typeInfo(@TypeOf(ask.think_bound.?)).pointer.child = .{ .budget = 3, .opener_id = 250, .closer_id = 41, .forced = &.{ 40, 41 }, .in_think = true };
            if (c.think) ask.think_bound = &bound;
            var window = try @typeInfo(@TypeOf(ask.tool_window.?)).pointer.child.init(tb.arena.allocator(), want[4], &.{"a"}, &tb);
            if (c.name) ask.tool_window = &window;
            var kept = HotPrefixCache.init(testing.allocator, 2);
            defer kept.deinit();
            const s = try o.start(ask, c.logprobs, if (c.stop) want[at_stop..][0..1] else &.{});
            defer s.deinit();
            const gen = &s.legacy_gen.?;
            if (c.delta != 0) {
                gen.ctx.mrope_pos = &.{};
                gen.ctx.mrope_delta = c.delta;
            } else s.prefix_cache = &kept;
            widest = 1;
            while (s.state == .decoding) try o.tick(&.{s});
            try testing.expect(s.error_code == null);
            n[k] = gen.generated_ids.items.len;
            @memcpy(said[k][0..n[k]], gen.generated_ids.items);
            try testing.expectEqualStrings(if (c.stop) "stop" else "length", s.finish_reason);
            try testing.expectEqual(n[k], s.completion_tokens);
            try testing.expectEqual(if (k == 1) c.runs else 0, plain_rounds_run);
            try testing.expectEqual(@as(u64, 0), gen.dspark_attempted);
            wide[k] = widest;
            // The next turn goes on from the whole reply; one cut at its limit on the model's own steps, from all but its last.
            if (c.runs > 0) try testing.expectEqual(k == 1 and !c.stop, gen.unforwarded_tail == 1);
            const held = Off.prompt.len + n[k] - gen.unforwarded_tail;
            const next_turn = try std.mem.concat(testing.allocator, u32, &.{ &Off.prompt, said[k][0..n[k]], &.{ want[at_stop], 9, 9 } });
            defer testing.allocator.free(next_turn);
            if (c.delta == 0) try testing.expectEqual(held, kept.peekMatchedTokens(next_turn, false, s.cache.config, false));
            if (k == 1 and c.runs > 0) try testing.expectEqual(held, gen.ctx.cache.step);
        }
        try testing.expectEqualSlices(u32, said[0][0..n[0]], said[1][0..n[1]]);
        // Forced tokens go through in the rows they always had, for the same rounding.
        try testing.expectEqual(wide[0], wide[1]);
        if (c.name) try testing.expectEqualSlices(u32, &want, &said[1]);
    }
}

// Bar: a second request joins one that runs the model's own plain steps: both share the group's steps and the first goes
// back to its own, word for word; one whose last pick was its stop ends there instead of saying it.
test "plugin native drafter: a request on the model's own plain steps joins a group and leaves it" {
    var o: Off = .{};
    try o.open();
    defer o.b.close();
    var want: [12]u32 = undefined;
    try decode(&o.b.xfm, false, false, want.len, &.{}, &want);
    o.b.xfm.plugin.?.table = &plain_rounds_table;
    const at = try Off.stopAt(&want);
    for ([_]bool{ false, true }) |stops| {
        const eos: []const u32 = if (stops) want[at..][0..1] else &.{};
        const s = try o.start(.{ .temperature = 0 }, 0, eos);
        defer s.deinit();
        for (0..at) |_| try o.tick(&.{s});
        const gen = &s.legacy_gen.?;
        try testing.expect(gen.heldPlain() and plain_step.serves(gen));
        // A reply sampled once its thinking ends, under a grammar or for a draft model that reads the trunk's layers is not
        // the model's to pick.
        gen.answer_temperature = 0.6;
        try testing.expect(!plain_step.serves(gen));
        // With drafts on, what the request was armed as decides.
        gen.dspark_enabled = true;
        try testing.expect(plain_step.serves(gen));
        gen.dspark_stochastic = true;
        try testing.expect(!plain_step.serves(gen));
        gen.dspark_stochastic = false;
        gen.dspark_enabled = false;
        gen.answer_temperature = 0;
        gen.sampling.constraint = @ptrFromInt(8);
        try testing.expect(!plain_step.serves(gen));
        gen.sampling.constraint = null;
        var taps: CaptureLayers = .{ .ids = &.{}, .out = &.{} };
        gen.ctx.capture_layers = &taps;
        try testing.expect(!plain_step.serves(gen));
        gen.ctx.capture_layers = null;
        const t = try o.start(.{ .temperature = 0 }, 0, eos);
        defer t.deinit();
        const alone = plain_rounds_run;
        for (0..3) |_| if (s.state == .decoding) try o.tick(&.{ s, t });
        try testing.expectEqual(alone, plain_rounds_run);
        try testing.expectEqual(!stops, s.state == .decoding);
        for ([_]*Slot{ s, t }) |x| while (x.state == .decoding) try o.tick(&.{x});
        for ([_]*Slot{ s, t }) |x| try testing.expectEqualSlices(u32, want[0..if (stops) at else want.len], x.legacy_gen.?.generated_ids.items);
        if (!stops) try testing.expect(plain_rounds_run > alone);
    }
}

// Bar: on a pair both ranks run a drafts-off request's plain steps as rounds, and share a group's steps while another
// request is there: the same words as on the serial path.
test "plugin native drafter: a pair runs a drafts-off request's plain steps on both ranks" {
    var want: [20]u32 = undefined;
    for ([_]*const abi.NativeDrafter{ &group_drafter, &plain_drafter }) |nd| {
        var p: Ranks = undefined;
        try p.open(&@as([2]Ranks.Load, @splat(.{ .drafter = nd })));
        defer p.close();
        const own = nd == &plain_drafter;
        if (!own) try p.alone(false, .{ .temperature = 0 }, &want);
        const s = try p.start(false, .{ .temperature = 0 });
        for (0..5) |_| try p.tick();
        const t = try p.start(false, .{ .temperature = 0 });
        for (0..5) |_| try p.tick();
        try p.end(t);
        for (0..5) |_| try p.tick();
        const got = s.legacy_gen.?.generated_ids.items;
        try testing.expectEqualSlices(u32, want[0..got.len], got);
        try testing.expectEqual(own, p.count(.step) > 0);
        try testing.expect(p.count(.batched) > 0);
        try p.end(s);
    }
}

// Bar: on two ranks and on four, one request and several draft on every rank through each pair of hooks, and every
// request decodes what it decodes alone, a greedy one the plain stream, while others join and end beside it. Without
// group hooks the requests share plain batched steps instead. A recurrent model's rounds start where its caches end.
test "plugin native drafter: every rank of a tensor group drafts for one request and for several" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    // Sampled from the likeliest token alone: the plain stream, whatever draws it.
    const likeliest: SamplingParams = .{ .temperature = 1, .top_p = 1e-6, .seed = 5 };
    const Draws = enum { likeliest, unlike, alike };
    for ([_]struct { size: usize = 4, drafter: *const abi.NativeDrafter = &group_drafter, declines: bool = false, recurrent: bool = false, draws: Draws = .likeliest }{
        .{ .recurrent = true },
        .{ .declines = true },
        .{ .drafter = &single_drafter },
        .{ .size = 2, .drafter = &split_drafter, .recurrent = true, .draws = .unlike },
        .{ .drafter = &split_drafter, .draws = .alike },
    }) |c| {
        var p: Ranks = undefined;
        try p.open(@as([4]Ranks.Load, @splat(.{ .drafter = c.drafter }))[0..c.size]);
        defer p.close();
        p.declines = c.declines;
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        // Past these the drafter has nothing to offer, and a round is one row.
        oracle = .{ .want = want[0..5], .prompt_len = Ranks.prompt.len };
        if (c.recurrent) for (p.b[0..p.size]) |*b| {
            b.xfm.plugin.?.positions = .gdn;
        };
        var asks: [4]SamplingParams = .{ .{ .temperature = 0.7, .top_p = 0.9, .seed = 11 }, .{ .temperature = 1.3, .top_p = 0.6, .seed = 12 }, .{ .temperature = 1, .top_k = 9, .seed = 13 }, .{ .temperature = 0 } };
        if (c.draws != .unlike) for (asks[0..3], 11..) |*x, seed| {
            x.* = if (c.draws == .alike) asks[0] else likeliest;
            x.seed = seed;
        };
        var alone: [asks.len][24]u32 = undefined;
        for (asks, &alone, 0..) |ask, *ids, k| {
            try p.alone(true, ask, ids);
            if (k == 3 or c.draws == .likeliest) try testing.expectEqualSlices(u32, &want, ids);
        }
        // The third joins after two rounds, the first ends after four.
        var s: [asks.len]?*Slot = @splat(null);
        for (0..8) |t| {
            for (asks, &s, 0..) |ask, *x, k| if (t == @as(usize, if (k == 2) 2 else 0)) {
                x.* = try p.start(true, ask);
            };
            try p.tick();
            for (&s, &alone, 0..) |*slot, *ids, k| if (slot.*) |x| if (t == @as(usize, if (k == 0) 3 else 7)) {
                const got = x.legacy_gen.?.generated_ids.items;
                try testing.expectEqualSlices(u32, ids[0..got.len], got);
                if (c.drafter != &single_drafter) try testing.expect(x.legacy_gen.?.dspark_group_rounds > 3);
                try p.end(x);
                slot.* = null;
            };
        }
        try testing.expectEqual(c.drafter == &single_drafter, p.count(.batched) > 0);
        if (c.declines) {
            // An accept that gives up reads none of a verify's rows: the finish still meets no open collective.
            const x = &p.b[0].xfm;
            var ctxs: [2]*ForwardCtx = undefined;
            for (&ctxs) |*ctx| ctx.* = &(try p.start(true, likeliest)).legacy_gen.?.ctx;
            var vs: [2]driver.Verified = undefined;
            try driver.nativeVerifyGroup(x, &ctxs, &.{ want[0], want[0] }, &.{ .{ .cap = 3 }, .{ .cap = 3 } }, &vs);
            for (vs) |v| v.free();
            try driver.nativeFinishGroup(x, &ctxs, &.{ 0, 0 });
            (try driver.nativeVerify(x, ctxs[0], want[0], .{ .cap = 1 })).free();
            _ = try driver.nativeFinish(x, ctxs[0], 0);
            for (ctxs) |ctx| try p.expectInStep(ctx);
        }
    }
}

// Bar: a request is priced as one of several while it has company, and as a lone one from its next tick on.
test "plugin native drafter: a request whose company has left weighs its rounds alone" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{})));
    defer p.close();
    const s = try p.start(true, .{ .temperature = 0 });
    const t = try p.start(true, .{ .temperature = 0 });
    const ctl = &s.legacy_gen.?.dspark_pol.?.rounds.?;
    for (0..2) |_| try p.tick();
    try testing.expect(ctl.shared);
    try p.end(t);
    try p.tick();
    try testing.expect(!ctl.shared);
}

// Bar: one worker of three whose load does not draft, or drafts otherwise, leaves the whole group on plain decode.
test "plugin native drafter: a tensor group whose ranks do not draft alike decodes plain" {
    for ([_]Ranks.Load{ .{ .stages = 0 }, .{ .stages = 2 }, .{ .block = 5 }, .{ .drafter = &single_drafter }, .{ .drafter = &split_drafter }, .{ .drafter = &narrow_drafter }, .{} }, 0..) |other, k| {
        var p: Ranks = undefined;
        try p.open(&.{ .{}, .{}, other, .{} });
        defer p.close();
        try testing.expectEqual(k == 6, driver.nativeDrafter(&p.b[0].xfm) != null);
    }
}

// Bar: a round that fails on rank zero, ends otherwise on a worker, or cannot reach one ends the group: rank zero sends
// no worker a further step, which it would pair with the wrong collectives.
test "plugin native drafter: a tensor group whose ranks part in a round takes no further step" {
    const saved = env.override(.MLX_SERVE_DSV4_DSPARK, null);
    defer saved.restore();
    const Case = struct { requests: usize = 2, declines: bool = false, sampled: bool = false, fails: ?Kind = null, lost: ?i32 = null, strays: bool = false, ahead: bool = false };
    for ([_]Case{
        .{ .fails = .step_group },
        .{ .declines = true, .fails = .verify_group },
        .{ .declines = true, .fails = .finish_group },
        .{ .declines = true, .requests = 1, .fails = .step },
        .{ .declines = true, .requests = 1, .sampled = true, .fails = .verify },
        .{ .declines = true, .requests = 1, .sampled = true, .fails = .finish },
        .{ .lost = distributed.OP_PLUGIN_TP_DRAFT },
        .{ .lost = distributed.OP_PLUGIN_TP_COMMIT },
        .{ .declines = true, .lost = distributed.OP_PLUGIN_TP_COMMIT },
        .{ .strays = true },
        .{ .ahead = true },
    }) |c| {
        var p: Ranks = undefined;
        try p.open(&@as([4]Ranks.Load, @splat(.{})));
        defer p.close();
        p.declines = c.declines;
        var want: [24]u32 = undefined;
        try p.alone(false, .{ .temperature = 0 }, &want);
        oracle = .{ .want = &want, .prompt_len = Ranks.prompt.len };
        for (0..c.requests) |_| _ = try p.start(true, .{ .temperature = if (c.sampled) 1 else 0, .top_p = 1e-6, .seed = 5 });
        const live = p.sch.decoding.items;
        p.fails = c.fails;
        if (c.lost) |op| p.loop.lost = .{ .rank = 2, .op = op };
        if (c.strays) p.strays = 2;
        if (c.ahead) p.loop.workers[2].states.getPtr(live[1].legacy_gen.?.ctx.plugin_slot).?.pos += 1;
        // A worker that stops by itself tells rank zero nothing: the next round fails there.
        const alone = c.strays or c.ahead;
        if (runDecodeTick(&p.sch, live)) |_| try testing.expect(alone) else |_| try testing.expect(!alone or c.ahead);
        if (alone) {
            try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[2]);
            continue;
        }
        try testing.expect(p.peer.failed and !p.peer.ready);
        const sent = p.calls[1].items.len;
        try testing.expectError(error.DistWorkerLoadFailed, runDecodeTick(&p.sch, live));
        try testing.expectEqual(sent, p.calls[1].items.len);
    }
}

// Bar: a worker stops on a round for no request, for too many or with a cut body, on another step while a
// verify is open, and on a count its verify did not reach though the digest agrees. A round that carries what no worker
// is told about is not sent at all.
test "plugin native drafter: a tensor group's worker refuses a malformed round and a message out of turn" {
    const op = distributed.OP_PLUGIN_TP_DRAFT;
    const whole = @backingInt(distributed.DraftKind.group);
    var p: Ranks = undefined;
    try p.open(&@as([2]Ranks.Load, @splat(.{})));
    defer p.close();
    const ctx = &(try p.start(true, .{ .temperature = 0 })).legacy_gen.?.ctx;
    const x = &p.b[0].xfm;
    const f: abi.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{9}), .slots = .of((&ctx.plugin_slot)[0..1]), .positions = .of(&.{Ranks.prompt.len}), .glp = true };
    try testing.expectError(error.PluginForwardUnsupported, distributed.broadcastPluginTpDraft(&p.peer, .group, &.{f}));
    try testing.expect(p.peer.ready);
    const calls = p.calls[1].items.len;
    for ([_][8]i32{ .{ op, 0, 1, whole, 0, 0, 0, 0 }, .{ op, driver.max_native_group + 1, 1, whole, 0, 0, 0, 0 }, .{ op, 1, 1, whole, 0, 0, 0, 0 } }) |m| {
        try distributed.sendPluginStep(p.peer.split_link, m, &.{7}, .{});
        try testing.expectEqual(@as(?anyerror, error.DistBadMessage), p.loop.ended[1]);
        p.loop.ended[1] = null;
    }
    try testing.expectEqual(calls, p.calls[1].items.len);
    oracle = .{ .want = &@as([8]u32, @splat(9)), .prompt_len = Ranks.prompt.len };
    (try driver.nativeVerify(x, ctx, 9, .{ .cap = 3 })).free();
    try distributed.broadcastPluginTpFinish(&p.peer, &.{p.peer.open_rounds[0].n});
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
    p.loop.ended[1] = null;
    distributed.broadcastPluginTpFree(&p.peer, ctx.plugin_slot);
    try testing.expectEqual(@as(?anyerror, error.DistPeerDiverged), p.loop.ended[1]);
    try testing.expectEqual(calls + 1, p.calls[1].items.len);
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
            specYieldTick(active);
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
