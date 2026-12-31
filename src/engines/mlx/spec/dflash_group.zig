//! DFlash rounds for 2..MAX_LANES requests of one dense model: one assistant forward, one merged target verify, and an
//! accept, a rollback and a commit of each lane's own.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dflash_mod = @import("dflash/dflash.zig");
const lanes = @import("dflash/lanes.zig");
const plan = @import("dflash_group_plan.zig");
const plugin_driver = @import("../plugin/driver.zig");
const Accept = @import("dflash.zig").Accept;
const Decision = @import("dflash.zig").Decision;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Generator = @import("../generate/generator.zig").Generator;
const Scheduler = @import("../scheduler.zig").Scheduler;
const Slot = @import("../slot.zig").Slot;
const Transformer = @import("../transformer.zig").Transformer;
const finishSlot = @import("../finish.zig").finishSlot;
const loopGuardTick = @import("../loop_stop.zig").loopGuardTick;
const modelBatchable = @import("../batching/verdict.zig").modelBatchable;
const publishSpeculativeBlock = @import("wiring.zig").publishSpeculativeBlock;
const runSingleDecodeTick = @import("../decode.zig").runSingleDecodeTick;
const slotSpecMode = @import("wiring.zig").slotSpecMode;
const specDecodeUnsupported = @import("verify.zig").specDecodeUnsupported;

pub const MAX_LANES = plan.MAX_LANES;

pub fn groupable(xfm: *const Transformer, model: *const dflash_mod.DflashModel) bool {
    if (xfm.moe_layers != null or xfm.config.isMoe() or !modelBatchable(&xfm.config)) return false;
    return plugin_driver.capturesBatchedVerify(xfm) and lanes.supported(model);
}

pub fn slotGroupable(slot: *const Slot) bool {
    const xfm = slot.model.transformer orelse return false;
    const gen = if (slot.legacy_gen) |*g| g else return false;
    const model = gen.dflash orelse return false;
    if (gen.dflash_ctx == null or gen.dflash_group.refused or slotSpecMode(slot, gen) != .dflash) return false;
    if (gen.spec_disabled_runtime and gen.spec_disable_reason != .company) return false;
    if (gen.ctx.glp or gen.ctx.adapter_id != 0 or specDecodeUnsupported(gen.sampling, gen.logprobs_n)) return false;
    return groupable(xfm, model);
}

pub fn keepsCompany(active: []const *Slot, slot: *const Slot) bool {
    return allJoin(active, slot, slotShares);
}

fn slotShares(slot: *const Slot, n: usize) bool {
    return slotGroupable(slot) and slot.legacy_gen.?.dflash_group.sharesAt(n);
}

fn allJoin(active: anytype, slot: anytype, joins: anytype) bool {
    var n: usize = 0;
    for (active) |o| n += @intFromBool(o.model == slot.model);
    if (n < 2 or n > MAX_LANES) return false;
    for (active) |o| if (o.model == slot.model and !joins(o, n)) return false;
    return true;
}

/// Returns the widest round's lanes, 0 when no slot shared one.
pub fn runDflashGroups(sch: *Scheduler, slots: []*Slot) !usize {
    std.sort.pdq(*Slot, slots, {}, struct {
        fn lt(_: void, a: *Slot, b: *Slot) bool {
            return @intFromPtr(a.model) < @intFromPtr(b.model);
        }
    }.lt);
    var widest: usize = 0;
    var start: usize = 0;
    while (start < slots.len) {
        var end = start + 1;
        while (end < slots.len and slots[end].model == slots[start].model) end += 1;
        while (start < end) {
            const n = plan.nextGroup(end - start);
            const group = slots[start..][0..n];
            if (n == 1) try runSingleDecodeTick(sch, group[0]) else widest = @max(widest, try runGroupTick(sch, group));
            start += n;
        }
    }
    return widest;
}

fn runGroupTick(sch: *Scheduler, group: []*Slot) !usize {
    var seated = Seated{};
    for (group) |slot| {
        if (slot.cancelled.load(.acquire)) continue;
        const gen = &slot.legacy_gen.?;
        if (ticksAlone(gen)) {
            try runSingleDecodeTick(sch, slot);
            continue;
        }
        seat(sch, slot, gen, &seated) catch |e| {
            mlx.checkErrorDecode() catch {};
            log.err("[dflash] a lane could not join its group ({s}); failing this request only\n", .{@errorName(e)});
            slot.markError(@errorName(e));
        };
    }
    const n = seated.n;
    if (n == 0) return 0;
    const width = plan.widthFor(n, seated.block(), seated.gens[0].dflash.?.config.is_causal) orelse {
        try seated.tickAlone(sch);
        return 0;
    };

    const watch = io_util.Stopwatch.init(sch.io);
    var drafts: [MAX_LANES]lanes.Draft = undefined;
    propose(seated.gens[0..n], seated.allocs[0..n], width, drafts[0..n]) catch |e| {
        if (!refused(e)) {
            seated.fail(e);
            return 0;
        }
        log.warn("[dflash] grouped draft refused ({s}); these requests leave the group\n", .{@errorName(e)});
        for (seated.gens[0..n]) |g| g.dflash_group.refused = true;
        try seated.tickAlone(sch);
        return 0;
    };
    const draft_ns = watch.read();
    defer for (drafts[0..n]) |*d| d.deinit(seated.allocs[0]);

    var results: [MAX_LANES]DrafterStepResult = undefined;
    verifyAndCommit(seated.gens[0..n], seated.allocs[0..n], drafts[0..n], results[0..n]) catch |e| {
        seated.fail(e);
        return 0;
    };
    defer for (results[0..n], seated.allocs[0..n]) |r, a| a.free(r.tokens);
    mlx.checkErrorDecode() catch |e| {
        seated.fail(e);
        return 0;
    };
    const spent = plan.Spent{ .draft_ns = draft_ns, .round_ns = watch.read() };
    settleStats(seated.gens[0..n], width.drafts, results[0..n], spent);
    logRound(width.drafts + 1, results[0..n], spent);
    for (seated.slots[0..n], seated.gens[0..n], results[0..n]) |slot, gen, r| publishSpeculativeBlock(sch, slot, gen, r.tokens);
    return n;
}

const Seated = struct {
    n: usize = 0,
    slots: [MAX_LANES]*Slot = undefined,
    gens: [MAX_LANES]*Generator = undefined,
    allocs: [MAX_LANES]std.mem.Allocator = undefined,
    pads: [MAX_LANES]u32 = undefined,

    fn block(self: *const Seated) u32 {
        var b: u32 = std.math.maxInt(u32);
        for (self.gens[0..self.n]) |g| b = @min(b, g.dflash_block_size);
        return b;
    }

    fn tickAlone(self: *Seated, sch: *Scheduler) !void {
        for (self.slots[0..self.n], self.gens[0..self.n], self.pads[0..self.n]) |slot, gen, pads| {
            gen.consecutive_pad = pads;
            try runSingleDecodeTick(sch, slot);
        }
    }

    fn fail(self: *Seated, e: anyerror) void {
        var name = e;
        mlx.checkErrorDecode() catch |latched| {
            name = latched;
        };
        log.err("[dflash] grouped round failed ({s}); failing its {d} requests, the server keeps serving\n", .{ @errorName(name), self.n });
        for (self.slots[0..self.n]) |slot| slot.markError(@errorName(name));
    }
};

fn seat(sch: *Scheduler, slot: *Slot, gen: *Generator, seated: *Seated) !void {
    if (try loopGuardTick(sch, slot, gen)) return;
    const pads = gen.consecutive_pad;
    switch (try enter(gen, slot.allocator)) {
        .ready => {
            seated.slots[seated.n] = slot;
            seated.gens[seated.n] = gen;
            seated.allocs[seated.n] = slot.allocator;
            seated.pads[seated.n] = pads;
            seated.n += 1;
        },
        .block => |r| {
            defer slot.allocator.free(r.tokens);
            publishSpeculativeBlock(sch, slot, gen, r.tokens);
        },
        .done => finishSlot(sch, slot, gen.finish_reason),
    }
}

fn ticksAlone(gen: *const Generator) bool {
    if (gen.done or gen.max_tokens -| gen.completion_tokens <= 1) return true;
    if (gen.has_pending_logits or gen.has_pending_token) return false;
    const ctx = &gen.dflash_ctx.?;
    return ctx.absLen() == ctx.base_pos and gen.dflash_pending_rows == 0;
}

const Entry = union(enum) { ready, block: DrafterStepResult, done };

fn enter(gen: *Generator, allocator: std.mem.Allocator) !Entry {
    if (gen.mtp != null and gen.has_last_hidden) try gen.dflashDrainMtpToDflash(allocator);
    if (gen.has_pending_logits or gen.has_pending_token) {
        return .{ .block = (try gen.dflashLeavePipeline(allocator)) orelse return .done };
    }
    if (try gen.checkStop()) return .done;
    try gen.dflashFlushPending(allocator);
    if (gen.dflash_ctx.?.absLen() != gen.ctx.cache.step) return error.DflashContextOutOfStep;
    return .ready;
}

fn refused(e: anyerror) bool {
    return switch (e) {
        error.DflashLanesUnsupported, error.DflashLaneCount, error.DflashLaneWidth, error.DflashLaneContext => true,
        else => false,
    };
}

fn propose(gens: []const *Generator, allocs: []const std.mem.Allocator, width: plan.Width, out: []lanes.Draft) !void {
    var seats: [MAX_LANES]lanes.Lane = undefined;
    for (gens, seats[0..gens.len]) |gen, *l| l.* = .{
        .ctx = &gen.dflash_ctx.?,
        .anchor_id = gen.next_token_id,
        .temperature = if (gen.dflashSamplingMode().stochastic) gen.sampling.temperature else 0,
        .rand = gen.prng.random(),
    };
    try lanes.draft(allocs[0], gens[0].dflash.?, gens[0].xfm, seats[0..gens.len], width.block, width.drafts, out);
}

fn verifyAndCommit(gens: []const *Generator, allocs: []const std.mem.Allocator, drafts: []const lanes.Draft, out: []DrafterStepResult) !void {
    const n = gens.len;
    const xfm = gens[0].xfm;
    const model = gens[0].dflash.?;
    const s = xfm.s;
    const gpa = allocs[0];
    const m: u32 = @intCast(drafts[0].ids.len);
    const rows = m + 1;

    var ids: [MAX_LANES * plan.VERIFY_ROWS]i32 = undefined;
    var ctxs: [MAX_LANES]*ForwardCtx = undefined;
    var dctxs: [MAX_LANES]*dflash_mod.DflashCtx = undefined;
    var anchors: [MAX_LANES]u32 = undefined;
    for (gens, drafts, 0..) |gen, d, i| {
        const row = ids[i * rows ..][0..rows];
        row[0] = @intCast(gen.next_token_id);
        for (d.ids, row[1..]) |id, *r| r.* = @intCast(id);
        ctxs[i] = &gen.ctx;
        dctxs[i] = &gen.dflash_ctx.?;
        anchors[i] = @intCast(gen.ctx.cache.step);
    }
    const tokens = mlx.mlx_array_new_data(&ids, &[_]c_int{ @intCast(n), @intCast(rows) }, 2, .int32);
    defer _ = mlx.mlx_array_free(tokens);

    const captures = try gpa.alloc(mlx.mlx_array, model.config.target_layer_ids.len);
    defer {
        for (captures) |a| _ = mlx.mlx_array_free(a);
        gpa.free(captures);
    }
    for (captures) |*a| a.* = mlx.mlx_array_new();
    const logits = try xfm.forwardBatchedCapture(tokens, ctxs[0..n], anchors[0..n], .{ .ids = model.config.captureIds(), .out = captures });
    defer _ = mlx.mlx_array_free(logits);

    var accepts: [MAX_LANES]Accept = undefined;
    var opened: usize = 0;
    defer for (accepts[0..opened]) |*a| a.deinit();
    const pending = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pending);
    for (gens, drafts, 0..) |gen, *d, i| {
        const lane_logits = try Transformer.axisView(s, logits, 0, i);
        defer _ = mlx.mlx_array_free(lane_logits);
        const draft_ids = mlx.mlx_array_new_data(ids[i * rows + 1 ..].ptr, &[_]c_int{ 1, @intCast(m) }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids);
        const mode = gen.dflashSamplingMode();
        accepts[i] = try gen.dflashAcceptGraph(allocs[i], .{
            .logits = lane_logits,
            .draft_ids = draft_ids,
            .sel_path = if (d.path) |*p| p else null,
            .m = m,
            .m_draft = m,
            .serial = mode.serial,
            .stochastic = mode.stochastic,
        });
        opened += 1;
        accepts[i].appendEvalArrays(pending);
    }
    try mlx.check(mlx.mlx_async_eval(pending));

    var decisions: [MAX_LANES]Decision = undefined;
    var commits: [MAX_LANES]u32 = undefined;
    for (gens, drafts, 0..) |gen, d, i| {
        decisions[i] = try gen.dflashDecide(&accepts[i], gen.next_token_id, d.ids, gen.dflashSamplingMode().serial);
        commits[i] = 1 + decisions[i].accepted;
        if (commits[i] < rows) try gen.ctx.cache.truncate(anchors[i] + commits[i], s);
    }
    try lanes.appendContext(gpa, model, dctxs[0..n], captures, commits[0..n]);
    const appended = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(appended);
    for (dctxs[0..n]) |c| c.appendEvalArrays(appended);
    try mlx.check(mlx.mlx_async_eval(appended));

    var done: usize = 0;
    errdefer for (out[0..done], allocs[0..done]) |r, a| a.free(r.tokens);
    for (gens, drafts, 0..) |gen, d, i| {
        const kept = try gen.dflashCommitTokens(allocs[i], gen.next_token_id, d.ids, decisions[i]);
        out[i] = .{ .tokens = kept, .accepted_tokens = decisions[i].accepted };
        done += 1;
        if (gen.completion_tokens >= gen.max_tokens) {
            gen.done = true;
            gen.finish_reason = "length";
        }
        if (gen.dflash_pol) |*pol| {
            pol.plain_watch = null;
            if (d.path) |p| for (p.conf, 0..) |c, k| {
                if (k > decisions[i].accepted) break;
                pol.calib.observe(c, k < decisions[i].accepted);
            };
        }
        if (gen.recall) |*rd| rd.noteHead(kept.len);
    }
}

fn settleStats(gens: []const *Generator, drafted: u32, results: []const DrafterStepResult, spent: plan.Spent) void {
    var stats: [MAX_LANES]*const plan.Stats = undefined;
    for (gens, results, stats[0..gens.len]) |gen, r, *st| {
        gen.dflash_attempted += 1;
        gen.dflash_group.record(gens.len, drafted, r.accepted_tokens, spent);
        gen.mtp_regime_clock = null;
        gen.spec_round_prev_width = null;
        gen.spec_round_prev_width2 = null;
        st.* = &gen.dflash_group;
    }
    if (!plan.loses(stats[0..gens.len])) return;
    log.info("  dflash=group left (lanes={d}: under {d:.2} tokens a lane per round)\n", .{ gens.len, plan.breakEven(gens.len) });
    for (gens) |gen| gen.dflash_group.lost = true;
}

var engaged: [MAX_LANES + 1]bool = @splat(false);

fn logRound(rows: u32, results: []const DrafterStepResult, spent: plan.Spent) void {
    const n = results.len;
    if (log.enabled(.debug)) {
        var buf: [32]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        for (results, 0..) |r, i| w.print("{s}{d}", .{ if (i == 0) "" else "/", r.tokens.len }) catch break;
        log.debug("  [dflash-group] lanes={d} rows={d} committed={s} draft_us={d} round_us={d}\n", .{ n, rows, w.buffered(), spent.draft_ns / std.time.ns_per_us, spent.round_ns / std.time.ns_per_us });
    }
    if (engaged[n]) return;
    engaged[n] = true;
    log.info("[dflash] grouped round engaged (lanes={d}, verify={d}x{d})\n", .{ n, n, rows });
}

const testing = std.testing;
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const TinyFix = dflash_mod.TinyFix;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const parseConfig = @import("../../../sdk/config/model.zig").parseConfig;
const runDecodeTick = @import("../decode.zig").runDecodeTick;
const specYieldTick = @import("../prefill_interleave.zig").specYieldTick;

pub const Kind = struct { selector: bool, block: u32 };
const KINDS = [_]Kind{ .{ .selector = true, .block = 8 }, .{ .selector = false, .block = 8 }, .{ .selector = true, .block = 4 } };
pub const WIDE = KINDS[0];

const PROMPTS = [_][]const u32{
    &.{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 },
    &.{ 3, 7, 1, 12, 30, 5 },
    &.{ 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59 },
    &.{ 9, 22, 4, 17, 2, 28, 3, 7, 1 },
    &.{ 64, 11, 90, 23, 71 },
    &.{ 7, 19 },
};
const REPLY = 24;
const LONG = 64;
const GREEDY = SamplingParams{ .temperature = 0 };

pub const Bench = struct {
    trunk_dir: testing.TmpDir,
    drafter_dir: testing.TmpDir,
    cfg: ModelConfig,
    xfm: Transformer,
    dm: dflash_mod.DflashModel,
    model: LoadedModel,
    sch: Scheduler,
    slots: std.ArrayList(*Slot),
    serial: [PROMPTS.len][LONG]u32,

    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;

    fn open(b: *Bench, kind: Kind) !void {
        return b.openOn(kind, TinyFix.writeTrunk);
    }

    pub fn openOn(b: *Bench, kind: Kind, writeTrunk: anytype) !void {
        if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
        const s = mlx.gpuStream();
        b.trunk_dir = testing.tmpDir(.{});
        errdefer b.trunk_dir.cleanup();
        var trunk_buf: [512]u8 = undefined;
        const trunk = trunk_buf[0..try b.trunk_dir.dir.realPath(io, &trunk_buf)];
        try writeTrunk(io, b.trunk_dir.dir, trunk, s);
        b.drafter_dir = testing.tmpDir(.{});
        errdefer b.drafter_dir.cleanup();
        var drafter_buf: [512]u8 = undefined;
        const drafter = drafter_buf[0..try b.drafter_dir.dir.realPath(io, &drafter_buf)];
        if (kind.selector) try TinyFix.writeAssistant2(io, b.drafter_dir.dir, drafter, s, false) else try TinyFix.writeAssistant(io, b.drafter_dir.dir, drafter, s);
        var block_buf: [32]u8 = undefined;
        const json = try std.mem.replaceOwned(u8, a, if (kind.selector) TinyFix.ASSISTANT2_CONFIG else TinyFix.ASSISTANT_CONFIG, "\"block_size\": 4", try std.fmt.bufPrint(&block_buf, "\"block_size\": {d}", .{kind.block}));
        defer a.free(json);
        try b.drafter_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });

        b.cfg = try parseConfig(io, a, trunk);
        errdefer b.cfg.deinit(a);
        b.xfm = try plugin_driver.load(io, a, &b.cfg, trunk, s);
        errdefer b.xfm.deinit();
        b.dm = try dflash_mod.loadDflash(io, a, s, drafter);
        errdefer b.dm.deinit();
        try b.dm.bind(&b.xfm);
        for (PROMPTS, &b.serial) |prompt, *want| {
            try b.xfm.resetCache();
            var tok: Tokenizer = undefined;
            var gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, prompt, LONG, GREEDY, &.{}, .{ .skip_lazy_preforward = true });
            defer gen.deinit(a);
            try testing.expectEqual(prompt.len, gen.ctx.cache.step);
            for (want) |*t| t.* = (try gen.next(a)).?;
        }

        b.model = undefined;
        b.model.engine = null;
        b.model.prefix_cache = null;
        b.model.mtp = null;
        b.model.tokenizer = null;
        b.model.transformer = &b.xfm;
        b.model.config = &b.xfm.config;
        b.sch = undefined;
        b.sch.io = io;
        b.sch.allocator = a;
        b.sch.metrics = null;
        b.sch.force_batched = false;
        b.sch.no_batched_decode = false;
        b.sch.decode_tick = null;
        b.sch.inflight_generated_tokens = .init(0);
        b.sch.queue_mu = .init;
        b.sch.digest_mu = .init;
        b.sch.decoding = .empty;
        b.sch.pending = .empty;
        b.sch.hot_prefix_cache = null;
        b.sch.hot_cache_digests = &.{};
        b.slots = .empty;
    }

    pub fn close(b: *Bench) void {
        b.clear();
        b.slots.deinit(a);
        b.sch.decoding.deinit(a);
        b.dm.deinit();
        b.xfm.deinit();
        b.cfg.deinit(a);
        b.drafter_dir.cleanup();
        b.trunk_dir.cleanup();
    }

    fn clear(b: *Bench) void {
        for (b.slots.items) |s| s.deinit();
        b.slots.clearRetainingCapacity();
        b.sch.decoding.clearRetainingCapacity();
    }

    const Ask = struct { prompt: usize, sampling: SamplingParams = GREEDY, eos: []const u32 = &.{}, max_tokens: u32 = REPLY };

    fn join(b: *Bench, ask: Ask) !*Slot {
        const prompt = PROMPTS[ask.prompt];
        const s = try Slot.init(a, io, &b.xfm.config, .{ .model = &b.model, .prompt_ids = prompt, .sampling = ask.sampling, .eos_token_ids = ask.eos, .max_tokens = ask.max_tokens, .enable_drafter = true, .dflash = &b.dm }, .dense);
        errdefer s.deinit();
        var tok: Tokenizer = undefined;
        s.legacy_gen = try Generator.initWithOptions(io, a, &b.xfm, &tok, prompt, ask.max_tokens, ask.sampling, s.eos_token_ids, .{ .dflash_enabled = true, .dflash = &b.dm, .dflash_policy = Generator.dflashPolicyFor(&b.xfm.config, b.dm.config.isDflash2()), .dflash_min_accepted_per_round = 0, .ctx = s.ctx });
        s.state = .decoding;
        try b.slots.append(a, s);
        errdefer _ = b.slots.pop();
        try b.sch.decoding.append(a, s);
        return s;
    }

    fn leave(b: *Bench, s: *Slot) void {
        _ = b.sch.decoding.orderedRemove(std.mem.indexOfScalar(*Slot, b.sch.decoding.items, s).?);
    }

    fn tick(b: *Bench) !void {
        var i: usize = 0;
        while (i < b.sch.decoding.items.len) {
            if (b.sch.decoding.items[i].finished) _ = b.sch.decoding.orderedRemove(i) else i += 1;
        }
        const live = b.sch.decoding.items;
        specYieldTick(live);
        var order: [PROMPTS.len]*Slot = undefined;
        @memcpy(order[0..live.len], live);
        try runDecodeTick(&b.sch, order[0..live.len]);
        for (live) |s| {
            try testing.expect(s.error_code == null);
            if (!s.finished) try expectCursorsAgree(&s.legacy_gen.?);
        }
    }

    fn run(b: *Bench) !void {
        for (0..4 * LONG) |_| {
            try b.tick();
            for (b.sch.decoding.items) |s| {
                if (!s.finished) break;
            } else return;
        }
        return error.TestNeverFinished;
    }
};

fn expectCursorsAgree(gen: *const Generator) !void {
    if (gen.spec_disabled_runtime) return;
    const lookahead: usize = @intFromBool(gen.has_pending_logits or gen.has_pending_token);
    try testing.expectEqual(gen.prompt_ids_owned.len + gen.generated_ids.items.len - gen.unforwarded_tail + lookahead, gen.ctx.cache.step);
    try testing.expectEqual(gen.ctx.cache.step, gen.dflashContextLen());
}

fn groupRounds(s: *const Slot, n: usize) u64 {
    return s.legacy_gen.?.dflash_group.by_lanes[n].rounds;
}

test "allJoin: two to four requests of one model share rounds, and one that cannot join sends all to plain company" {
    const Req = struct { model: u8, joins: bool = true, most: usize = MAX_LANES };
    const joins = struct {
        fn f(r: *const Req, n: usize) bool {
            return r.joins and n <= r.most;
        }
    }.f;
    const one = Req{ .model = 1 };
    const other = Req{ .model = 2 };
    const plain = Req{ .model = 1, .joins = false };
    const foreign = Req{ .model = 2, .joins = false };
    try testing.expect(!allJoin(&[_]*const Req{&one}, &one, joins));
    try testing.expect(!allJoin(&[_]*const Req{ &one, &other }, &one, joins));
    try testing.expect(allJoin(&[_]*const Req{ &one, &one, &foreign }, &one, joins));
    try testing.expect(allJoin(&[_]*const Req{ &one, &one, &one, &one }, &one, joins));
    try testing.expect(!allJoin(&[_]*const Req{ &one, &one, &one, &one, &one }, &one, joins));
    try testing.expect(!allJoin(&[_]*const Req{ &one, &one, &plain }, &one, joins));
    const pair_only = Req{ .model = 1, .most = 2 };
    try testing.expect(allJoin(&[_]*const Req{ &one, &pair_only, &foreign }, &one, joins));
    try testing.expect(!allJoin(&[_]*const Req{ &one, &pair_only, &one }, &one, joins));
}

pub fn expectGroupedIsSerial(b: *Bench, prompts: []const usize) !void {
    const n = prompts.len;
    defer b.clear();
    for (prompts) |p| _ = try b.join(.{ .prompt = p });
    try b.run();
    const drafts = plan.widthFor(n, b.dm.config.block_size, b.dm.config.is_causal).?.drafts;
    for (b.slots.items, prompts) |s, p| {
        try testing.expectEqualSlices(u32, b.serial[p][0..REPLY], s.out_buf.items);
        try testing.expectEqualStrings("length", s.finish_reason);
        const w = s.legacy_gen.?.dflash_group.by_lanes[n];
        try testing.expect(w.rounds > 0);
        try testing.expectEqual(w.rounds * drafts, w.drafted);
        try testing.expect(w.round_ns >= w.draft_ns and w.draft_ns > 0);
    }
}

pub const COMPANIES = [_][]const usize{ &.{ 0, 1 }, &.{ 5, 2 }, &.{ 0, 1, 2 }, &.{ 5, 0, 1, 2 }, &.{ 0, 0 }, &.{ 5, 5, 5 }, &.{ 2, 2, 2, 2 } };

test "dflash group: 2, 3 and 4 greedy requests, prompts equal or of unequal lengths, each answer their serial stream" {
    for (KINDS) |kind| {
        var b: Bench = undefined;
        try b.open(kind);
        defer b.close();
        for (COMPANIES) |prompts| try expectGroupedIsSerial(&b, prompts);
    }
}

fn laneDraft(want: []const u32, right: usize) !lanes.Draft {
    const ids = try testing.allocator.dupe(u32, want);
    if (right < ids.len) ids[right] ^= 1;
    return .{ .ids = ids };
}

pub fn expectOwnPrefixes(b: *Bench, prompts: [MAX_LANES]usize) !void {
    defer b.clear();
    const right = [_]usize{ 3, 1, 0, 2 };
    const kept = [_]u32{ 3, 1, 0, 1 };
    var gens: [MAX_LANES]*Generator = undefined;
    var allocs: [MAX_LANES]std.mem.Allocator = @splat(testing.allocator);
    var drafts: [MAX_LANES]lanes.Draft = undefined;
    var drafted: usize = 0;
    defer for (drafts[0..drafted]) |*d| d.deinit(testing.allocator);
    for (&gens, &drafts, right, 0..) |*g, *d, r, i| {
        const s = try b.join(.{ .prompt = prompts[i] });
        const gen = &s.legacy_gen.?;
        while (gen.has_pending_logits or gen.has_pending_token) {
            const res = (try gen.dflashLeavePipeline(testing.allocator)).?;
            defer testing.allocator.free(res.tokens);
            for (res.tokens) |t| s.pushToken(t);
            s.completion_tokens += @intCast(res.tokens.len);
        }
        if (i == 3) gen.max_tokens = gen.completion_tokens + 2;
        try testing.expect(try enter(gen, testing.allocator) == .ready);
        const at = gen.generated_ids.items.len;
        try testing.expectEqual(b.serial[prompts[i]][at], gen.next_token_id);
        d.* = try laneDraft(b.serial[prompts[i]][at + 1 ..][0..3], r);
        drafted += 1;
        g.* = gen;
    }
    var out: [MAX_LANES]DrafterStepResult = undefined;
    try verifyAndCommit(&gens, &allocs, &drafts, &out);
    defer for (out) |r| testing.allocator.free(r.tokens);
    for (gens, out, kept, 0..) |gen, r, k, i| {
        try testing.expectEqual(k, r.accepted_tokens);
        try testing.expectEqualSlices(u32, b.serial[prompts[i]][0..gen.generated_ids.items.len], gen.generated_ids.items);
        try testing.expectEqual(b.serial[prompts[i]][gen.generated_ids.items.len], gen.next_token_id);
        try expectCursorsAgree(gen);
        try testing.expectEqual(gen.ctx.cache.step, gen.dflash_ctx.?.absLen());
        try testing.expectEqual(i == 3, gen.done);
    }
    try testing.expectEqualStrings("length", gens[3].finish_reason);
    b.leave(b.slots.items[3]);
    for (b.slots.items[0..3], out[0..3]) |s, r| {
        for (r.tokens) |t| s.pushToken(t);
        s.completion_tokens += @intCast(r.tokens.len);
    }
    try b.run();
    for (b.slots.items[0..3], prompts[0..3]) |s, p| try testing.expectEqualSlices(u32, b.serial[p][0..REPLY], s.out_buf.items);
}

test "dflash group: one verify keeps each lane's own prefix, rolls the rest back and leaves every lane able to go on" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    try expectOwnPrefixes(&b, .{ 0, 1, 2, 3 });
    try expectOwnPrefixes(&b, .{ 1, 1, 1, 1 });
}

fn lastNewToken(stream: []const u32) usize {
    var last: usize = 0;
    for (stream, 0..) |t, i| {
        if (std.mem.indexOfScalar(u32, stream[0..i], t) == null) last = i;
    }
    return last;
}

test "dflash group: a stop token and a spent budget end their own lanes at the exact token while the others go on" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    const stop_at = lastNewToken(b.serial[0][0..REPLY]);
    const stopped = try b.join(.{ .prompt = 0, .eos = b.serial[0][stop_at..][0..1] });
    const spent = try b.join(.{ .prompt = 1, .max_tokens = 5 });
    const whole = try b.join(.{ .prompt = 2 });
    try b.run();
    try testing.expectEqualSlices(u32, b.serial[0][0..stop_at], stopped.out_buf.items);
    try testing.expectEqualStrings("stop", stopped.finish_reason);
    try testing.expectEqualSlices(u32, b.serial[1][0..5], spent.out_buf.items);
    try testing.expectEqualStrings("length", spent.finish_reason);
    try testing.expectEqualSlices(u32, b.serial[2][0..REPLY], whole.out_buf.items);
    try testing.expect(whole.legacy_gen.?.dflash_group.total().rounds > 0);
}

test "dflash group: requests join a running one round by round, and a cancelled lane stops where it was" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    const first = try b.join(.{ .prompt = 0, .max_tokens = LONG });
    for (0..2) |_| try b.tick();
    try testing.expectEqual(@as(u64, 0), first.legacy_gen.?.dflash_group.total().rounds);
    const second = try b.join(.{ .prompt = 1, .max_tokens = LONG });
    for (0..2) |_| try b.tick();
    try testing.expect(groupRounds(first, 2) > 0 and groupRounds(first, 2) == groupRounds(second, 2));
    const third = try b.join(.{ .prompt = 2, .max_tokens = LONG });
    for (0..2) |_| try b.tick();
    try testing.expect(groupRounds(third, 3) > 0);

    second.cancelled.store(true, .release);
    const published = second.out_buf.items.len;
    const at = second.legacy_gen.?.ctx.cache.step;
    const pairs = groupRounds(first, 2);
    try b.tick();
    try testing.expectEqual(pairs + 1, groupRounds(first, 2));
    try testing.expectEqual(published, second.out_buf.items.len);
    try testing.expectEqual(at, second.legacy_gen.?.ctx.cache.step);
    b.leave(second);
    try b.run();
    try testing.expectEqualSlices(u32, b.serial[1][0..published], second.out_buf.items);
    try testing.expectEqualSlices(u32, &b.serial[0], first.out_buf.items);
    try testing.expectEqualSlices(u32, &b.serial[2], third.out_buf.items);
}

test "dflash group: more requests than a round carries decode plain, and those left behind group again" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    for (0..MAX_LANES + 1) |i| _ = try b.join(.{ .prompt = i });
    for (0..4) |_| try b.tick();
    const kept = b.slots.items[0..2];
    var before: [2]u64 = undefined;
    for (kept, &before) |s, *n| {
        const gen = &s.legacy_gen.?;
        try testing.expect(gen.spec_disabled_runtime and gen.spec_disable_reason == .company);
        n.* = gen.dflash_group.total().rounds;
    }
    for (b.slots.items[2..]) |s| b.leave(s);
    try b.run();
    for (kept, before, b.serial[0..2]) |s, n, *want| {
        try testing.expect(s.legacy_gen.?.dflash_group.total().rounds > n);
        try testing.expectEqualSlices(u32, want[0..REPLY], s.out_buf.items);
    }
}

test "dflash group: a refused lane keeps every round solo, and a sparse target never groups" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    const s = try b.join(.{ .prompt = 0 });
    const o = try b.join(.{ .prompt = 1 });
    try testing.expect(slotGroupable(s) and slotGroupable(o));
    b.xfm.config.num_experts = 4;
    try testing.expect(!slotGroupable(s));
    b.xfm.config.num_experts = 0;
    s.legacy_gen.?.dflash_group.refused = true;
    try b.run();
    for ([_]*Slot{ s, o }, b.serial[0..2]) |x, *want| {
        try testing.expectEqual(@as(u64, 0), x.legacy_gen.?.dflash_group.total().rounds);
        try testing.expect(x.legacy_gen.?.dflash_attempted > 0);
        try testing.expectEqualSlices(u32, want[0..REPLY], x.out_buf.items);
    }
}

test "dflash group: a lane that lost at a wider group sends three to plain decode, and still pairs up after" {
    var b: Bench = undefined;
    try b.open(WIDE);
    defer b.close();
    for (0..3) |i| _ = try b.join(.{ .prompt = i });
    const pair = b.slots.items[0..2];
    pair[0].legacy_gen.?.dflash_group.lost = true;
    for (0..4) |_| try b.tick();
    for (b.slots.items) |s| {
        const gen = &s.legacy_gen.?;
        try testing.expect(gen.spec_disabled_runtime and gen.spec_disable_reason == .company);
        try testing.expectEqual(@as(u64, 0), groupRounds(s, 2));
    }
    b.leave(b.slots.items[2]);
    try b.run();
    for (pair, b.serial[0..2]) |s, *want| {
        try testing.expect(groupRounds(s, 2) > 0);
        try testing.expectEqualSlices(u32, want[0..REPLY], s.out_buf.items);
    }
}

test "dflash group: a sampled lane draws its own numbers whoever it shares the round with, and a greedy lane stays serial" {
    const hot = SamplingParams{ .temperature = 1, .seed = 7 };
    const ROUNDS = 6;
    for (KINDS) |kind| {
        var b: Bench = undefined;
        try b.open(kind);
        defer b.close();
        var first: std.ArrayList(u32) = .empty;
        defer first.deinit(testing.allocator);
        for ([_]Bench.Ask{ .{ .prompt = 1 }, .{ .prompt = 2, .sampling = .{ .temperature = 0.7, .seed = 99 } } }, 0..) |company, i| {
            defer b.clear();
            const s = try b.join(.{ .prompt = 0, .sampling = hot, .max_tokens = LONG });
            const c = try b.join(.{ .prompt = company.prompt, .sampling = company.sampling, .max_tokens = LONG });
            for (0..ROUNDS) |_| try b.tick();
            try testing.expect(groupRounds(s, 2) > 0);
            if (i == 0) {
                try first.appendSlice(testing.allocator, s.out_buf.items);
                try testing.expectEqualSlices(u32, b.serial[company.prompt][0..c.out_buf.items.len], c.out_buf.items);
            } else try testing.expectEqualSlices(u32, first.items, s.out_buf.items);
        }
    }
}
