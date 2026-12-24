//! Prompt lookup on a NemoChonk tensor group: rank zero's generator against the workers' own step handler, every rank a
//! thread of this process over `MockGroup` sums.

const std = @import("std");
const testing = std.testing;
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const dist = @import("../cluster/distributed.zig");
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

    /// `n` ranks, or for 1 the whole model without a group.
    fn open(self: *Cluster, n: u32, comptime format: plugin.FixtureFormat, gpu: bool) !void {
        self.arena = .init(testing.allocator);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        const fx = try plugin.fixtureWith(a, 1, format);
        for (fx.files) |f| try self.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        const dir = try self.tmp.dir.realPathFileAlloc(testing.io, ".", a);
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
        var w: dist.TensorWorker = .{
            .allocator = testing.allocator,
            .config = &r.cfg,
            .bound = r.xfm.plugin.?,
            .s = m.s,
            .base = .{ .kv = &r.xfm.cache, .ssm = r.xfm.ssm_entries orelse &.{} },
            .limit = 0,
        };
        defer w.deinit();
        var at: usize = 0;
        while (self.steps.items[at].msg[0] != wire.OP_RELEASE) : (at += 1) try w.handle(self.steps.items[at].msg, self.steps.items[at].body);
    }

    /// Runs `ctx.play(rank zero)` with every worker serving its steps.
    fn run(self: *Cluster, ctx: anytype) !void {
        self.steps = .empty;
        self.failure = null;
        self.group.resetStep();
        self.peer = .{
            .link = .{ .group = undefined, .rank = 0, .size = self.n },
            .mode = .tensor,
            .model = "test",
            .split = null,
            .ready = true,
            .split_link = .{ .ctx = self, .rank = 0, .size = self.n, .vt = &.{ .send_op = send, .send_now = put, .recv_op = undefined, .recv_now = undefined } },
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
    try c.open(n, format, gpu);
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
        try c.open(n, .mxfp4, false);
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
    try c.open(2, .mxfp4, false);
    defer c.close();
    for ([_]BadRewind{
        .{ .a = c.arena.allocator(), .rows = 1, .verify = false, .dropped = 1 },
        .{ .a = c.arena.allocator(), .rows = 4, .verify = true, .dropped = 4 },
    }) |bad| {
        var ctx = bad;
        try testing.expectError(error.DistPeerDiverged, c.run(&ctx));
    }
}
