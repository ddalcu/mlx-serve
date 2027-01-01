//! Prompt lookup and the MTP head on a NemoChonk tensor group: rank zero's generator against the workers' own step
//! handler, every rank a thread of this process over `MockGroup` sums.

const std = @import("std");
const testing = std.testing;
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const dist = @import("../cluster/distributed.zig");
const tensor_head = @import("../cluster/tensor_head.zig");
const tensor_prefix = @import("../cluster/tensor_prefix.zig");
const wire = @import("../../../sdk/util/wire.zig");
const parity = @import("../../../sdk/testing/parity.zig");
const MockGroup = @import("../../../sdk/bases/tp_test.zig").MockGroup;
const plugin = @import("../../../plugins/nemochonk/plugin.zig");
const KVCache = @import("../kv/cache.zig").KVCache;
const entry = @import("../ssm/entry.zig");
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const Transformer = @import("../transformer.zig").Transformer;
const ModelConfig = @import("../../../sdk/config/model.zig").ModelConfig;
const Generator = @import("../generate/generator.zig").Generator;
const driver = @import("driver.zig");
const settle = @import("settle.zig");
const head = @import("head.zig");
const depth_bounds = @import("../spec/mtp_depth_bounds.zig");
const trace = @import("../spec/mtp/trace.zig");

const vocab = 64;
const max_ranks = 4;

fn stream(gpu: bool) mlx.mlx_stream {
    return if (gpu) mlx.mlx_default_gpu_stream_new() else mlx.mlx_default_cpu_stream_new();
}

const Cluster = struct {
    const Step = struct { msg: wire.Msg, body: []const i32 = &.{} };
    /// Owns its stream: `Transformer.deinit` frees it.
    const Rank = struct { cfg: ModelConfig, xfm: Transformer };

    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    dir: []const u8,
    /// The pack has an MTP head and every rank loads its part of it.
    heads: bool,
    /// Every rank keeps prompts for later requests.
    prompts: bool = false,
    s: mlx.mlx_stream,
    gpu: bool,
    n: u32,
    group: MockGroup,
    ranks: [max_ranks]Rank,
    loaded: usize = 0,
    peer: dist.Peer,
    /// Rank zero's messages to every worker. `MockGroup` runs one rank at a time, so no worker outruns them.
    steps: std.ArrayList(Step),
    failure: ?anyerror,
    /// Each worker's answer to the last prompt cache message.
    acks: [max_ranks]wire.Msg,
    /// Rows a worker's head history held at the end of the last run.
    head_rows: usize,

    /// `n` ranks, or for 1 the whole model without a group.
    fn open(self: *Cluster, n: u32, comptime format: plugin.FixtureFormat, gpu: bool, heads: bool) !void {
        self.arena = .init(testing.allocator);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        const fx = if (heads) try plugin.fixtureMtp(a, format, .hits) else try plugin.fixtureWith(a, 1, format);
        for (fx.files) |f| try self.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        const dir = try self.tmp.dir.realPathFileAlloc(testing.io, ".", a);
        self.dir = dir;
        self.heads = heads;
        self.prompts = false;
        self.s = stream(gpu);
        self.gpu = gpu;
        self.n = n;
        self.group.init(n, self.s);
        self.loaded = 0;
        errdefer self.closeRanks();
        for (self.ranks[0..n], 0..) |*r, i| {
            r.cfg = try @import("both.zig").parse(&plugin.table, dir, fx.files[0].bytes);
            errdefer r.cfg.deinit(testing.allocator);
            if (n > 1) r.cfg.dist_shard = .{ .rank = @intCast(i), .size = n };
            r.xfm = try driver.loadWithDist(testing.io, testing.allocator, &r.cfg, dir, stream(gpu), if (n > 1) &self.group.distOps(@intCast(i)) else null);
            self.loaded += 1;
        }
    }

    fn closeRanks(self: *Cluster) void {
        for (self.ranks[0..self.loaded]) |*r| {
            r.xfm.plugin.?.dist_peer = null;
            r.xfm.deinit();
            r.cfg.deinit(testing.allocator);
        }
    }

    fn close(self: *Cluster) void {
        self.closeRanks();
        self.group.deinit();
        _ = mlx.mlx_stream_free(self.s);
        self.tmp.cleanup();
        self.arena.deinit();
    }

    fn send(ctx: *const anyopaque, m: wire.Msg, dst: u32) !void {
        const self: *Cluster = @ptrCast(@alignCast(@constCast(ctx)));
        if (dst == 1) try self.steps.append(self.arena.allocator(), .{ .msg = m });
    }

    fn put(ctx: *const anyopaque, x: mlx.mlx_array, dst: u32) !void {
        const self: *Cluster = @ptrCast(@alignCast(@constCast(ctx)));
        if (dst == 1) self.steps.items[self.steps.items.len - 1].body = try self.arena.allocator().dupe(i32, mlx.mlx_array_data_int32(x).?[0..mlx.mlx_array_size(x)]);
    }

    fn recv(ctx: *const anyopaque, src: u32) !wire.Msg {
        const self: *Cluster = @ptrCast(@alignCast(@constCast(ctx)));
        if (src == 1) try self.meet(0);
        return self.acks[src];
    }

    /// Returns once every worker has answered the last prompt cache message.
    fn meet(self: *Cluster, rank: u32) !void {
        const x = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(x);
        const ops = self.group.distOps(rank);
        var out: abi.Array = .{};
        if (!ops.all_sum(ops.ctx, .{ .ctx = x.ctx }, &out).isOk()) return error.DistPeerGone;
        _ = mlx.mlx_array_free(.{ .ctx = out.ctx });
    }

    fn worker(self: *Cluster, rank: u32) void {
        if (!self.group.enter(rank)) return;
        defer self.group.leave(rank);
        self.serve(rank) catch |err| {
            self.failure = err;
            self.group.abort();
        };
    }

    fn serve(self: *Cluster, rank: u32) !void {
        const r = &self.ranks[rank];
        const m: *plugin.Model = @ptrCast(@alignCast(r.xfm.plugin.?.model));
        const saved = m.s;
        m.s = stream(self.gpu);
        defer {
            _ = mlx.mlx_stream_free(m.s);
            m.s = saved;
        }
        var h = try tensor_head.Worker.load(testing.io, testing.allocator, r.xfm.plugin.?, &r.cfg.plugin.?.parsed, self.dir, m.s);
        defer if (h) |*x| x.deinit();
        if ((h != null) != self.heads) return error.TestUnexpectedHead;
        r.xfm.plugin.?.host_prefix.?.s = m.s;
        var prefix: tensor_prefix.Worker = .{ .allocator = testing.allocator, .xfm = &r.xfm };
        defer prefix.deinit();
        var w: dist.TensorWorker = .{
            .allocator = testing.allocator,
            .config = &r.cfg,
            .bound = r.xfm.plugin.?,
            .s = m.s,
            .base = .{ .kv = &r.xfm.cache, .ssm = r.xfm.ssm_entries orelse &.{} },
            .limit = 0,
            .prefix = if (self.prompts) &prefix else null,
            .head = if (h) |*x| x else null,
        };
        defer w.deinit();
        var at: usize = 0;
        while (self.steps.items[at].msg[0] != wire.OP_RELEASE) : (at += 1) {
            const st = self.steps.items[at];
            if (st.msg[0] == dist.OP_PLUGIN_PREFIX) {
                self.acks[rank] = try prefix.accept(&w, st.msg, st.body, std.math.maxInt(u64));
                try self.meet(rank);
            } else try w.handle(st.msg, st.body);
        }
        if (h) |*x| _ = @atomicRmw(usize, &self.head_rows, .Max, x.ref.kv.seqLen(0), .monotonic);
    }

    /// Runs `ctx.play(rank zero)` with every worker serving its steps.
    fn run(self: *Cluster, ctx: anytype) !void {
        self.steps = .empty;
        self.failure = null;
        self.head_rows = 0;
        self.group.resetStep();
        self.peer = .{
            .link = .{ .group = undefined, .rank = 0, .size = self.n },
            .mode = .tensor,
            .model = "test",
            .split = null,
            .ready = true,
            .head_steps = self.heads,
            .mirror_prefix = self.prompts,
            .split_link = .{ .ctx = self, .rank = 0, .size = self.n, .vt = &.{ .send_op = send, .send_now = put, .recv_op = recv, .recv_now = undefined } },
        };
        const xfm = &self.ranks[0].xfm;
        if (self.n == 1) return ctx.play(xfm);
        xfm.plugin.?.dist_peer = &self.peer;
        var threads: [max_ranks]std.Thread = undefined;
        for (threads[1..self.n], 1..) |*t, r| t.* = try std.Thread.spawn(.{}, worker, .{ self, @as(u32, @intCast(r)) });
        const result = ctx.play(xfm);
        if (result) |_| {
            try self.steps.append(self.arena.allocator(), .{ .msg = .{ wire.OP_RELEASE, 0, 0, 0, 0, 0, 0, 0 } });
            self.group.leave(0);
        } else |_| self.group.abort();
        for (threads[1..self.n]) |t| t.join();
        if (self.failure) |err| return err;
        return result;
    }

    /// Whether the last run took the workers back over rows they had run.
    fn wentBack(self: *const Cluster) bool {
        var end: i32 = 0;
        for (self.steps.items) |st| {
            if (st.msg[0] != dist.OP_PLUGIN_TP) continue;
            const pos = st.msg[2];
            if (pos > 0 and pos < end) return true;
            end = pos + st.msg[1];
        }
        return false;
    }
};

/// One request's caches on rank zero.
const Live = struct {
    xfm: *Transformer,
    kv: KVCache,
    entries: []entry.SSMCacheEntry,
    pos: usize = 0,
    ctx: ForwardCtx = undefined,

    fn open(self: *Live, xfm: *Transformer) !void {
        const n = xfm.cache.entries.len;
        self.* = .{ .xfm = xfm, .kv = try KVCache.init(testing.allocator, @intCast(n)), .entries = try testing.allocator.alloc(entry.SSMCacheEntry, n) };
        @memset(self.entries, .{ .conv_state = .{}, .ssm_state = .{}, .initialized = false });
        self.ctx = .{ .cache = &self.kv, .moe_seq_offset = &self.pos, .ssm_entries = self.entries, .capture_hidden = null, .vision_embeddings = null };
    }

    fn close(self: *Live) void {
        settle.release(self.xfm, &self.ctx);
        for (self.entries) |*e| {
            entry.ssmFreeSpecCapture(e);
            for ([_]mlx.mlx_array{ e.conv_state, e.ssm_state }) |x| if (x.ctx != null) {
                _ = mlx.mlx_array_free(x);
            };
        }
        testing.allocator.free(self.entries);
        self.kv.deinit();
    }

    /// Every row's logits; `verify` as prompt lookup asks for them.
    fn forward(self: *Live, a: std.mem.Allocator, ids: []const u32, verify: bool) ![]const f32 {
        const x = mlx.mlx_array_new_data(ids.ptr, &.{ 1, @intCast(ids.len) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(x);
        self.ctx.capture_ssm_seq = verify;
        self.ctx.spec_verify = verify;
        const y = try self.xfm.forwardWith(&self.ctx, x);
        defer _ = mlx.mlx_array_free(y);
        const out = try a.alloc(f32, mlx.mlx_array_size(y));
        try parity.testReadF32(y, out, self.xfm.s);
        return out;
    }

    /// Keeps the first `kept` of the verify's `rows`, as `spec/pld.zig` does.
    fn keep(self: *Live, kept: usize, rows: usize) !void {
        self.pos = self.pos - rows + kept;
        try self.kv.truncate(self.pos, self.xfm.s);
        for (self.entries) |*e| {
            if (kept < rows) try entry.ssmRollbackFromCapture(e, @intCast(kept - 1), @intCast(rows), self.xfm.s);
            entry.ssmFreeSpecCapture(e);
        }
    }
};

/// A prompt, then `kept` draft tokens (verified with the ones after them, or decoded one by one), then two more tokens.
const Accept = struct {
    a: std.mem.Allocator,
    kept: usize,
    verify: bool,
    logits: []const f32 = &.{},

    const draft = [_]u32{ 12, 7, 28, 33 };

    fn play(self: *Accept, xfm: *Transformer) !void {
        var live: Live = undefined;
        try live.open(xfm);
        defer live.close();
        _ = try live.forward(self.a, &.{ 3, 17, 5, 42, 9 }, false);
        if (self.verify) {
            self.logits = (try live.forward(self.a, &draft, true))[0 .. self.kept * vocab];
            try live.keep(self.kept, draft.len);
        } else for (draft[0..self.kept]) |id| try self.decode(&live, id);
        for ([_]u32{ 25, 40 }) |id| try self.decode(&live, id);
    }

    fn decode(self: *Accept, live: *Live, id: u32) !void {
        self.logits = try std.mem.concat(self.a, f32, &.{ self.logits, try live.forward(self.a, &.{id}, false) });
    }
};

/// The worst relative error of a verify's kept rows and the two tokens after them against plain decode, on `n` ranks.
fn worstError(n: u32, comptime format: plugin.FixtureFormat, gpu: bool) !f64 {
    var c: Cluster = undefined;
    try c.open(n, format, gpu, false);
    defer c.close();
    var worst: f64 = 0;
    for (1..Accept.draft.len + 1) |kept| {
        var plain: Accept = .{ .a = c.arena.allocator(), .kept = kept, .verify = false };
        try c.run(&plain);
        var drafted: Accept = .{ .a = c.arena.allocator(), .kept = kept, .verify = true };
        try c.run(&drafted);
        try testing.expectEqual((kept + 2) * vocab, drafted.logits.len);
        var err: f64 = 0;
        var norm: f64 = 0;
        for (drafted.logits, plain.logits) |x, y| {
            err += @as(f64, x - y) * (x - y);
            norm += @as(f64, y) * y;
        }
        try testing.expect(norm > 0);
        worst = @max(worst, @sqrt(err / norm));
    }
    return worst;
}

test "nemochonk tensor: every accept count leaves the ranks where plain decode does" {
    for ([_]u32{ 2, 4 }) |n| try testing.expect(try worstError(n, .mxfp4, false) <= 1e-6);
}

test "nemochonk tensor: Metal, every accept count leaves the ranks as near plain decode as one Mac" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    inline for (.{ plugin.FixtureFormat.mxfp4, .bf16_mxfp4 }) |format| {
        const alone = try worstError(1, format, true);
        for ([_]u32{ 2, 4 }) |n| {
            const ranks = try worstError(n, format, true);
            errdefer std.debug.print("{t}, {d} ranks: relative error {e}, one Mac {e}\n", .{ format, n, ranks, alone });
            try testing.expect(ranks <= 2 * alone);
        }
    }
}

const Greedy = struct {
    a: std.mem.Allocator,
    /// The text prompt lookup copies from; null decodes plainly.
    copy: ?[]const u32 = null,
    out: [32]u32 = undefined,
    accepted: u64 = 0,

    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22 };

    fn play(self: *Greedy, xfm: *Transformer) !void {
        var live: Live = undefined;
        try live.open(xfm);
        defer live.close();
        var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined; // only token ids enter the generator
        var gen = try Generator.initWithOptions(testing.io, self.a, xfm, &tok, &prompt, self.out.len, .{ .temperature = 0 }, &.{}, .{ .ctx = live.ctx, .pld_enabled = self.copy != null, .lookup_prompt = self.copy });
        defer gen.deinit(self.a);
        var n: usize = 0;
        while (n < self.out.len) {
            if (self.copy == null) {
                self.out[n] = (try gen.next(self.a)) orelse break;
                n += 1;
                continue;
            }
            const r = (try gen.nextPld(self.a, 5, 2)) orelse break;
            @memcpy(self.out[n..][0..r.tokens.len], r.tokens);
            n += r.tokens.len;
        }
        try testing.expectEqual(self.out.len, n);
        self.accepted = gen.pld_accepted_tokens;
    }
};

/// Two requests in turn on the same workers.
const Twice = struct {
    first: Greedy,
    second: Greedy,

    fn play(self: *Twice, xfm: *Transformer) !void {
        try self.first.play(xfm);
        try self.second.play(xfm);
    }
};

test "nemochonk tensor: greedy tokens copied from the prompt equal plain decode" {
    for ([_]u32{ 2, 4 }) |n| {
        var c: Cluster = undefined;
        try c.open(n, .mxfp4, false, false);
        defer c.close();
        const a = c.arena.allocator();
        var plain: Greedy = .{ .a = a };
        try c.run(&plain);
        // The text repeats the reply with every seventh token wrong, so drafts land whole and in part.
        var seen = plain.out;
        for (&seen, 1..) |*id, i| if (i % 7 == 0) {
            id.* = (id.* + 1) % vocab;
        };
        var both: Twice = .{ .first = .{ .a = a, .copy = try std.mem.concat(a, u32, &.{ &seen, &Greedy.prompt }) }, .second = .{ .a = a } };
        try c.run(&both);
        try testing.expectEqualSlices(u32, &plain.out, &both.first.out);
        try testing.expect(both.first.accepted > 0 and c.wentBack());
        // The next request on the same workers starts clean.
        try testing.expectEqualSlices(u32, &plain.out, &both.second.out);
    }
}

/// Goes back `dropped` rows after a step of `rows`, which no worker can follow.
const BadRewind = struct {
    a: std.mem.Allocator,
    rows: usize,
    verify: bool,
    dropped: usize,

    fn play(self: *BadRewind, xfm: *Transformer) !void {
        var live: Live = undefined;
        try live.open(xfm);
        defer live.close();
        _ = try live.forward(self.a, &.{ 3, 17, 5, 42, 9 }, false);
        _ = try live.forward(self.a, Accept.draft[0..self.rows], self.verify);
        live.pos -= self.dropped;
        try live.kv.truncate(live.pos, xfm.s);
        _ = try live.forward(self.a, &.{25}, false);
    }
};

test "nemochonk tensor: a worker refuses to go back over a plain step or a whole verify" {
    var c: Cluster = undefined;
    try c.open(2, .mxfp4, false, false);
    defer c.close();
    for ([_]BadRewind{
        .{ .a = c.arena.allocator(), .rows = 1, .verify = false, .dropped = 1 },
        .{ .a = c.arena.allocator(), .rows = 4, .verify = true, .dropped = 4 },
    }) |bad| {
        var ctx = bad;
        try testing.expectError(error.DistPeerDiverged, c.run(&ctx));
    }
}

/// What rank zero's generator asks the model to check, in order: each round's pending token and its drafts.
const checked = struct {
    var rows: [512]i32 = undefined;
    var len: usize = 0;

    const table = blk: {
        var t = plugin.table;
        t.forward = forward;
        break :blk t;
    };

    fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        if (f.mode == .verify) note(f) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        return plugin.table.forward(m, f, out);
    }

    fn note(f: *const abi.Forward) !void {
        if (f.ids.ctx == null) {
            for (f.tokens.slice(), rows[len..][0..f.tokens.len]) |id, *r| r.* = @intCast(id);
            len += f.tokens.len;
            return;
        }
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, .{ .ctx = f.ids.ctx }, .int32, s));
        try mlx.check(mlx.mlx_array_eval(x));
        const n = mlx.mlx_array_size(x);
        @memcpy(rows[len..][0..n], mlx.mlx_array_data_int32(x).?[0..n]);
        len += n;
    }
};

const MtpGreedy = struct {
    /// What the trunk runs without the head in the middle of the reply.
    const Gap = enum { none, plain, forced };

    a: std.mem.Allocator,
    dir: []const u8,
    prompt: []const u32 = &Greedy.prompt,
    /// The chat this request is a turn of.
    chat: ?*Chat = null,
    mtp: bool = true,
    gap: Gap = .none,
    /// Drafts built at a round's end take the pending history with them. Without them a gap finds it pending.
    early: bool = true,
    out: []u32,
    accepted: std.ArrayList(u32) = .empty,
    /// Drafts kept after the gap.
    resumed: u32 = 0,
    checks: []const i32 = &.{},

    fn play(self: *MtpGreedy, xfm: *Transformer) !void {
        checked.len = 0;
        xfm.plugin.?.table = &checked.table;
        defer xfm.plugin.?.table = &plugin.table;
        defer self.checks = self.a.dupe(i32, checked.rows[0..checked.len]) catch &.{};
        const h = if (self.mtp) head.load(testing.io, testing.allocator, xfm, self.dir) orelse return error.TestHeadNotLoaded else null;
        defer if (h) |x| head.destroy(x, testing.allocator);
        var live: Live = undefined;
        try live.open(xfm);
        defer live.close();
        const from = if (self.chat) |c| try c.start(self.a, &live, self.prompt) else 0;
        var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined; // only token ids enter the generator
        var gen = try Generator.initWithOptions(testing.io, self.a, xfm, &tok, self.prompt[from..], @intCast(self.out.len), .{ .temperature = 0 }, &.{}, .{
            .ssm_checkpoint_stride = if (self.chat != null) 4096 else 0,
            .ssm_checkpoint_pos_offset = from,
            .ctx = live.ctx,
            .mtp_enabled = self.mtp,
            .mtp = if (h) |x| .{ .plugin = x } else null,
            .model_has_mtp = self.mtp,
            .mtp_depth = 3,
        });
        defer gen.deinit(self.a);
        // An older request's release can arrive this late.
        if (self.chat != null) if (xfm.plugin.?.dist_peer) |p| dist.broadcastPluginTpFree(p, live.ctx.plugin_slot + 100);
        trace.mtp_predraft_override = self.early;
        defer trace.mtp_predraft_override = null;
        var n: usize = 0;
        var gap = self.gap;
        while (n < self.out.len) {
            if (gap != .none and n >= 12) {
                if (gap == .plain) gen.mtp_serial_left = 4 else {
                    const r = try gen.commitForcedTokens(self.a, &.{ 62, 12, 28 });
                    @memcpy(self.out[n..][0..r.emitted.len], r.emitted);
                    n += r.emitted.len;
                    try testing.expect(try gen.mtpResumeAfterForced(self.a));
                }
                gap = .none;
            }
            if (!self.mtp) {
                self.out[n] = (try gen.next(self.a)) orelse break;
                n += 1;
                continue;
            }
            const r = (try gen.nextMtp(self.a)) orelse break;
            @memcpy(self.out[n..][0..r.tokens.len], r.tokens);
            n += r.tokens.len;
            try self.accepted.append(self.a, r.accepted_tokens);
            if (gap != self.gap) self.resumed += r.accepted_tokens;
        }
        try testing.expectEqual(self.out.len, n);
        if (self.chat) |c| try c.keep(&live, self.prompt);
    }
};

/// Requests one after the other on the same workers.
const InTurn = struct {
    requests: [7]MtpGreedy,

    fn init(a: std.mem.Allocator, dir: []const u8, tokens: usize) !InTurn {
        const drafted: MtpGreedy = .{ .a = a, .dir = dir, .out = &.{} };
        var t: InTurn = .{ .requests = @splat(drafted) };
        for (&t.requests) |*r| r.out = try a.alloc(u32, tokens);
        for (t.requests[1..5], 0..) |*r, i| {
            r.gap = if (i < 2) .plain else .forced;
            r.early = i % 2 == 0;
        }
        t.requests[6].mtp = false;
        return t;
    }

    fn play(self: *InTurn, xfm: *Transformer) !void {
        for (&self.requests) |*r| try r.play(xfm);
    }
};

fn mtpGreedy(comptime format: plugin.FixtureFormat, gpu: bool) !void {
    // Without a pinned depth a round drafts as many as the measured times favour.
    depth_bounds.active = .{ .min = 3, .max = 3 };
    defer depth_bounds.active = .{};
    // On Metal a verify rounds unlike single steps, on one Mac too, and the pack's 29th token is a near tie.
    const tokens: usize = if (gpu) 28 else 48;
    var one: Cluster = undefined;
    try one.open(1, format, gpu, true);
    defer one.close();
    var alone: InTurn = try .init(one.arena.allocator(), one.dir, tokens);
    try one.run(&alone);
    // Some rounds keep a draft, so the head's history grows by one row and by more.
    for (alone.requests[0..6]) |r| try testing.expect(std.mem.findNone(u32, r.accepted.items, &.{0}) != null);
    for ([_]u32{ 2, 4 }) |n| {
        var c: Cluster = undefined;
        try c.open(n, format, gpu, true);
        defer c.close();
        var ranks: InTurn = try .init(c.arena.allocator(), c.dir, tokens);
        try c.run(&ranks);
        const plain = ranks.requests[6];
        for (&ranks.requests, &alone.requests, 0..) |*r, *whole, i| {
            errdefer std.debug.print("{d} ranks, request {d}: gap {t}, early drafts {}\n", .{ n, i, r.gap, r.early });
            try testing.expectEqualSlices(u32, if (r.gap == .forced) whole.out else plain.out, r.out);
            if (r.gap != .none) try testing.expect(r.resumed > 0);
            // A rank that read other hidden rows would still emit the right tokens, from other drafts. A group drops the
            // history pending at forced tokens, so its drafts after them differ.
            if (r.gap != .forced or r.early) try testing.expectEqualSlices(i32, whole.checks, r.checks);
        }
        // The last request drafts nothing, and the workers hold none of the earlier ones' history.
        try testing.expectEqual(0, c.head_rows);
    }
}

/// The state of a chat's last prompt, where its next turn starts: kept on every rank of a group, read again on one Mac.
const Chat = struct {
    n: usize = 0,
    id: u64 = 0,
    snap: abi.Handle = null,

    /// The rows of `prompt` that `live` then holds.
    fn start(c: *const Chat, a: std.mem.Allocator, live: *Live, prompt: []const u32) !usize {
        const b = live.xfm.plugin.?;
        const peer = b.dist_peer orelse {
            if (c.n != 0) _ = try live.forward(a, prompt[0..c.n], false);
            return c.n;
        };
        const slot = settle.slotId(b, &live.ctx);
        try driver.bindHostPrefix(live.xfm, &live.ctx);
        if (c.n != 0) try testing.expect(driver.auxRestoreAt(live.xfm, slot, c.snap, c.n).isOk() and tensor_prefix.restore(peer, slot, c.id, c.n));
        try testing.expect(driver.auxBeginPrompt(live.xfm, slot, prompt, null, c.n, true).isOk() and try tensor_prefix.begin(peer, slot, prompt, c.n, prompt.len - 1));
        live.pos = c.n;
        return c.n;
    }

    fn keep(c: *Chat, live: *Live, prompt: []const u32) !void {
        // Where the generator cuts a recurrent model's prompt. The same short one again then has one token left to read.
        c.n = prompt.len - @as(usize, if (prompt.len > 31) 31 else 1);
        const peer = live.xfm.plugin.?.dist_peer orelse return;
        driver.auxFree(live.xfm, c.snap);
        c.snap = driver.auxSnapshot(live.xfm, live.ctx.plugin_slot);
        var info: abi.AuxSnapshotInfo = .{};
        try testing.expect(driver.auxDescribe(live.xfm, c.snap, &info).isOk() and info.n == c.n);
        var bytes = driver.auxBytes(live.xfm, c.snap);
        c.id = (try tensor_prefix.store(peer, live.ctx.plugin_slot, c.n, info.prefix_key, &bytes)) orelse return error.TestPromptNotKept;
    }
};

/// Two chats take turns on the same workers. The last turn of each repeats the one before without the head.
const Chats = struct {
    chats: [2]Chat = .{ .{}, .{} },
    turns: [8]MtpGreedy = undefined,

    fn run(self: *Chats, c: *Cluster) !void {
        const a = c.arena.allocator();
        for (&self.turns, [_]usize{ 50, 20, 50, 20, 90, 20, 90, 20 }, 0..) |*t, len, i| {
            const prompt = try a.alloc(u32, len);
            for (prompt, 0..) |*id, at| id.* = @intCast(3 + (at * 5 + at / 11 + i % 2 * 7) % 57);
            t.* = .{ .a = a, .dir = c.dir, .prompt = prompt, .chat = &self.chats[i % 2], .out = try a.alloc(u32, 32), .mtp = i < 6 };
        }
        try c.run(self);
    }

    fn play(self: *Chats, xfm: *Transformer) !void {
        defer for (self.chats) |c| driver.auxFree(xfm, c.snap);
        for (&self.turns) |*t| try t.play(xfm);
    }
};

/// A prompt, then a step that fails on rank zero after the workers entered it.
const Failing = struct {
    a: std.mem.Allocator,

    const table = blk: {
        var t = plugin.table;
        t.forward = refuse;
        break :blk t;
    };

    fn refuse(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
        return .refuse(.failed, "a planted failure");
    }

    fn play(self: *Failing, xfm: *Transformer) !void {
        var live: Live = undefined;
        try live.open(xfm);
        defer live.close();
        _ = try live.forward(self.a, &.{ 3, 17, 5 }, false);
        xfm.plugin.?.table = &table;
        defer xfm.plugin.?.table = &plugin.table;
        _ = try live.forward(self.a, &.{25}, false);
    }
};

/// Loads the head of a pack that ships none, on rank zero of a group planned to draft.
const Headless = struct {
    c: *Cluster,

    fn play(self: *Headless, xfm: *Transformer) !void {
        self.c.peer.head_steps = true;
        if (head.load(testing.io, testing.allocator, xfm, self.c.dir)) |h| {
            head.destroy(h, testing.allocator);
            return error.TestUnexpectedHead;
        }
        try testing.expect(!self.c.peer.head_steps);
    }
};

test "nemochonk tensor: a group whose pack ships no head drafts nothing" {
    var c: Cluster = undefined;
    try c.open(2, .mxfp4, false, false);
    defer c.close();
    var ctx: Headless = .{ .c = &c };
    try c.run(&ctx);
}

test "nemochonk tensor: a step that fails on rank zero ends a group that drafts" {
    for ([_]bool{ true, false }) |drafts| {
        var c: Cluster = undefined;
        try c.open(2, .mxfp4, false, drafts);
        defer c.close();
        var bad: Failing = .{ .a = c.arena.allocator() };
        if (c.run(&bad)) |_| return error.TestStepDidNotFail else |_| {}
        try testing.expectEqual(drafts, c.peer.failed);
    }
}

test "nemochonk tensor: the split MTP head drafts what the whole one drafts, and the reply equals plain decode" {
    try mtpGreedy(.mxfp4, false);
}

test "nemochonk tensor: Metal, the split MTP head drafts what the whole one drafts, and the reply equals plain decode" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    try mtpGreedy(.mxfp4, true);
}

test "nemochonk tensor: two chats in turn draft from their kept prompts as one Mac does, and answer as plain decode" {
    depth_bounds.active = .{ .min = 3, .max = 3 };
    defer depth_bounds.active = .{};
    var one: Cluster = undefined;
    try one.open(1, .mxfp4, false, true);
    defer one.close();
    var alone: Chats = .{};
    try alone.run(&one);
    for ([_]u32{ 2, 4 }) |n| {
        var c: Cluster = undefined;
        try c.open(n, .mxfp4, false, true);
        defer c.close();
        c.prompts = true;
        var ranks: Chats = .{};
        try ranks.run(&c);
        for (&ranks.turns, &alone.turns) |*r, *whole| {
            try testing.expectEqualSlices(u32, whole.out, r.out);
            try testing.expectEqualSlices(i32, whole.checks, r.checks);
            if (r.mtp) try testing.expect(std.mem.findNone(u32, r.accepted.items, &.{0}) != null);
        }
        for (ranks.turns[4..6], ranks.turns[6..8]) |drafted, plain| try testing.expectEqualSlices(u32, plain.out, drafted.out);
        // No worker holds an ended request's history, also where the next one starts from a kept prompt.
        try testing.expectEqual(0, c.head_rows);
    }
}
