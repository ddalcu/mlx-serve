//! The flip proof for both DeepSeek plugins: a tiny pack served by the plugin behind the driver's shell (the engine's
//! parse of a served type, the driver's map taken through the in-tree hatch), driven through `forwardWith` and the
//! generator as the scheduler drives them: chunked prefill, host and pipelined device decodes, a resumed prompt, image
//! rows at a chunk boundary, DSpark rounds. Every value is checked against the deleted legacy forward's, recorded in
//! the tapes in `fixtures/` (`engines/mlx/plugin/tape.zig`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const lazyForward = @import("../../engines/mlx/generate/step.zig").lazyForward;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const KVQuantConfig = @import("../../engines/mlx/cache/kv_quant.zig").KVQuantConfig;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const sdk = @import("../../sdk/root.zig");
const fixture = @import("fixture.zig");
const intree = @import("../../engines/mlx/plugin/intree.zig");
const prefix_cache = @import("../../engines/mlx/cache/prefix_cache.zig");
const verdict = @import("../../engines/mlx/batching/verdict.zig");
const env = @import("../../env.zig");
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const dspark_spec = @import("../../engines/mlx/spec/dspark.zig");
const SamplingParams = @import("../../engines/mlx/sampling/params.zig").SamplingParams;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Tape = @import("../../engines/mlx/plugin/tape.zig").Tape;
const prefill_request = @import("../../engines/mlx/prefill.zig");
const commit_request = @import("../../engines/mlx/commit.zig");
const finish_request = @import("../../engines/mlx/finish.zig");
const scheduler = @import("../../engines/mlx/scheduler.zig");
const RequestSlot = @import("../../engines/mlx/slot.zig").Slot;
const registry = @import("../../host/registry/registry.zig");
/// DeepSeek-V4.1 is in macOS builds only: its tests skip elsewhere.
const plugin_registry = @import("../registry.zig");
const metrics_mod = @import("../../host/metrics/metrics.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

/// One request's cache and context.
const Slot = struct {
    kv: KVCache,
    off: usize = 0,
    ctx: ForwardCtx = undefined,

    fn init(s: *Slot) !void {
        s.* = .{ .kv = try KVCache.init(testing.allocator, 1) };
        s.ctx = .{ .cache = &s.kv, .moe_seq_offset = &s.off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    }
};

/// The pack served by its plugin, its expected values played back from a tape.
const Served = struct {
    tmp: testing.TmpDir,
    cfg: model.ModelConfig,
    xfm: Transformer,
    slot: Slot,
    tape: Tape,
    /// The values since the last greedy run depend on its tokens: compared only on the recording's device.
    after_greedy: bool = false,

    fn open(table: *const abi.ModelTable, files: []const sdk.fixture.File, tape: []const u8) !*Served {
        mlx.installErrorHandler(); // the model's threadgroup probes raise on M1/M2: latch it, never exit
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        const p = try a.create(Served);
        errdefer a.destroy(p);
        p.after_greedy = false;
        p.tape = if (tape.len > 0) try Tape.player(tape) else .{};
        p.tmp = testing.tmpDir(.{});
        errdefer p.tmp.cleanup();
        for (files) |f| try p.tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        var buf: [512]u8 = undefined;
        const dir = buf[0..try p.tmp.dir.realPath(io, &buf)];
        // The engine's parse of a served type: the legacy parse with the plugin's binding attached.
        p.cfg = try model.parseConfig(io, a, dir);
        errdefer p.cfg.deinit(a);
        if (p.cfg.plugin == null or p.cfg.plugin.?.table != table) return error.NotServed;
        p.xfm = try driver.load(io, a, &p.cfg, dir, mlx.gpuStream());
        try p.slot.init();
        return p;
    }

    fn close(p: *Served) void {
        p.slot.kv.deinit();
        p.xfm.deinit();
        p.cfg.deinit(testing.allocator);
        p.tmp.cleanup();
        testing.allocator.destroy(p);
    }

    /// Host integers, checked like an output.
    fn checkInts(p: *Served, g: *ops.Graph, got: []const u32, tokens: bool) !void {
        try p.tape.expectNext(try g.fromSlice(u32, got, &.{@intCast(got.len)}), tokens);
    }

    /// One chunk; its logits (owned by `g`), checked.
    fn step(p: *Served, g: *ops.Graph, ids: []const i32) !Array {
        const out = try g.adopt(try p.xfm.forwardWith(&p.slot.ctx, try g.fromSlice(i32, ids, &.{ 1, @intCast(ids.len) })));
        try p.tape.expectNext(out, p.after_greedy);
        return out;
    }

    /// Greedy decodes through the pipelined step (the token stays a lazy argmax on the GPU): tokens and logits.
    fn greedy(p: *Served, g: *ops.Graph, from: Array, n: usize) !void {
        p.after_greedy = true;
        var last = from;
        for (0..n) |_| {
            const sh = ops.shape(last);
            const next = try g.argmax(try g.reshape(try g.sliceAxis(last, 1, sh[1] - 1, sh[1]), &.{ 1, sh[2] }), -1, false);
            last = try g.adopt(try lazyForward(&p.xfm, &p.slot.ctx, next));
            const host = try g.astype(next, .uint32);
            try mlx.check(mlx.mlx_array_eval(host));
            try p.checkInts(g, mlx.mlx_array_data_uint32(host).?[0..1], true);
            try p.tape.expectNext(last, true);
        }
    }

    /// A new request: position 0, and the values no longer follow the greedy run.
    fn restart(p: *Served) void {
        p.slot.kv.step = 0;
        p.after_greedy = false;
    }
};

fn expectServed(comptime P: type, files: []const sdk.fixture.File, tape: []const u8) !void {
    const p = try Served.open(&P.table, files, tape);
    defer p.close();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    // The checks the scheduler reads: module-owned state and the module's own drafter; V4 runs serial,
    // V4.1 batches its slots (`Caps.slot_state`).
    const sx = &p.xfm;
    try testing.expect(sx.ownsModuleDecodeState() and sx.moduleSpecWiring() and !sx.moduleStateSpecRollback() and !sx.supportsLayerCapture());
    try testing.expectEqual(p.cfg.plugin.?.parsed.caps.slot_state, prefix_cache.HotPrefixCache.shouldUseInstance(&p.cfg, true, sx));
    try testing.expectEqual(p.cfg.plugin.?.parsed.caps.slot_state, verdict.modelBatchable(&p.cfg));
    try testing.expectEqual(@as(usize, 0), sx.dsparkStages());
    // The hatch hands engine code the plugin's own module.
    const mod: ?*anyopaque = if (intree.dsv4(sx)) |x| x else if (intree.dsv41(sx)) |x| x else null;
    try testing.expectEqual(@as(?*anyopaque, P.moduleOf(intree.module(sx).?)), mod);
    _ = try p.step(&g, &.{ 3, 17, 42, 9, 7, 25, 1 });
    _ = try p.step(&g, &.{8});
    const l = try p.step(&g, &.{ 4, 33, 7, 40 });
    try p.greedy(&g, l, 5);
    _ = try p.step(&g, &.{2});
    // A new request at position 0 starts a fresh state.
    p.restart();
    _ = try p.step(&g, &.{ 9, 8, 7 });
    try p.tape.expectDone();
}

test "deepseek_v4 served: chunked prefill, host and pipelined decodes and a new request equal the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectServed(@import("plugin.zig"), try fixture.v4Files(arena.allocator(), 11), @embedFile("fixtures/served.tape"));
}

test "deepseek_v41 served: chunked prefill, host and pipelined decodes and a new request equal the legacy forward bit for bit" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectServed(@import("../deepseek_v41/plugin.zig"), try fixture.v41Files(arena.allocator(), 7), @embedFile("../deepseek_v41/fixtures/served.tape"));
}

test "deepseek_v41 served: two slots decode in one batched tick through the driver, each slot's step following its state" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var other: Slot = undefined;
    try other.init();
    defer other.kv.deinit();
    const ctxs = [_]*ForwardCtx{ &p.slot.ctx, &other.ctx };
    const prompts = [_][]const i32{ &.{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 90 }, &.{ 5, 8, 13, 21, 34, 55, 89, 4, 6, 10, 12, 14, 16, 18 } };
    for (ctxs, prompts) |c, ids| _ = try g.adopt(try p.xfm.forwardWith(c, try g.fromSlice(i32, ids, &.{ 1, @intCast(ids.len) })));
    for (0..3) |i| {
        const rows = try driver.forwardBatched(&p.xfm, p.xfm.plugin.?, &.{ 44, 9 }, &ctxs, &.{ @intCast(ctxs[0].cache.step), @intCast(ctxs[1].cache.step) }, null);
        defer {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            p.xfm.allocator.free(rows);
        }
        for (ctxs, prompts) |c, ids| try testing.expectEqual(ids.len + i + 1, c.cache.step);
    }
}

test "deepseek_v41 served: disk-disabled requests retain alternating RAM conversations after slot release" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try testing.expect(h.entry.prefix_cache.?.disk == null);
    const a = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    const b = [_]u32{ 5, 8, 13, 21, 34, 55, 89, 4 };
    for ([_][]const u32{ &a, &b, &a, &b, &a, &b }, 0..) |prompt, i| {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const s = try h.prefill(prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, if (i < 2) 0 else 7), s.cached_tokens);
        try testing.expectEqual(@as(usize, prompt.len), s.cache.step);
        const probe = try g.fromSlice(i32, &.{44}, &.{ 1, 1 });
        const warm_logits = try g.adopt(try p.xfm.forwardWith(&s.legacy_gen.?.ctx, probe));
        try ops.eval(warm_logits);
        finish_request.finishSlot(&h.sch, s, "length");
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(@as(u32, 0), s.ctx.plugin_slot);
        try testing.expectEqual(@as(u32, 0), s.legacy_gen.?.ctx.plugin_slot);
        try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
        try testing.expectEqual(@as(u64, 0), h.sch.resident_live_kv_bytes.load(.monotonic));
        try testing.expectEqual(@as(usize, @min(i + 1, 2)), h.entry.prefix_cache.?.entries.items.len);
        // A separately initialized cold slot must choose the same first token.
        const warm_token = s.legacy_gen.?.next_token_id;
        const cold = try h.newSlot(prompt);
        defer cold.deinit();
        cold.skip_prefix_cache = true;
        try prefill_request.runPrefill(&h.sch, cold);
        try testing.expectEqual(@as(u32, 0), cold.cached_tokens);
        try testing.expectEqual(warm_token, cold.legacy_gen.?.next_token_id);
        const cold_logits = try g.adopt(try p.xfm.forwardWith(&cold.legacy_gen.?.ctx, probe));
        try testing.expect(try sameValues(&g, warm_logits, cold_logits));
        finish_request.releasePluginSlot(cold);
    }
}

test "deepseek_v41 served: a prefill admitted at a chunk boundary leaves the outer prefill's progress gauges alone" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    var m = metrics_mod.Metrics.init();
    h.sch.metrics = &m;
    h.sch.requests_prefilling = .init(1);
    h.sch.inflight_prefill_tokens = .init(4096);
    h.sch.inflight_prefill_expected = .init(8192);
    h.sch.boundary_depth = 1;
    const guest = try h.prefill(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    defer guest.deinit();
    finish_request.releasePluginSlot(guest);
    try testing.expectEqual(@as(u64, 1), h.sch.requests_prefilling.load(.monotonic));
    try testing.expectEqual(@as(u64, 4096), h.sch.inflight_prefill_tokens.load(.monotonic));
    try testing.expectEqual(@as(u64, 8192), h.sch.inflight_prefill_expected.load(.monotonic));
}

test "deepseek_v41 served: an ablated request restores and commits only entries of its own profile and strength" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    // The cache rules are the host's; the in-tree forward ignores the direction it is handed.
    p.cfg.plugin.?.parsed.caps.ablation = true;
    const a = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    const b = [_]u32{ 5, 8, 13, 21, 34, 55, 89, 4 };
    const hidden: usize = @intCast(p.cfg.hidden_size);
    const dir = try arena.allocator().alloc(f32, hidden);
    @memset(dir, 0);
    dir[1] = 1;
    const Run = struct { prompt: []const u32, key: u64, cached: u32, entries: usize };
    // standard a; ablated a misses it; ablated b commits; the same ablation of b restores it; a standard b misses it;
    // standard a still restores its own entry; another strength of b misses (its commit evicts the oldest).
    const runs = [_]Run{
        .{ .prompt = &a, .key = 0, .cached = 0, .entries = 1 },
        .{ .prompt = &a, .key = 7, .cached = 0, .entries = 2 },
        .{ .prompt = &b, .key = 7, .cached = 0, .entries = 3 },
        .{ .prompt = &b, .key = 7, .cached = 7, .entries = 3 },
        .{ .prompt = &b, .key = 0, .cached = 0, .entries = 4 },
        .{ .prompt = &a, .key = 0, .cached = 7, .entries = 4 },
        .{ .prompt = &b, .key = 8, .cached = 0, .entries = 4 },
    };
    for (runs) |r| {
        const s = try RequestSlot.init(testing.allocator, h.sch.io, h.entry.config.?, .{
            .model = h.entry,
            .prompt_ids = r.prompt,
            .sampling = .{ .temperature = 0 },
            .eos_token_ids = &.{},
            .max_tokens = 2,
            .ablation = if (r.key == 0) null else .{ .direction = dir, .strength = 1, .key = r.key },
        }, KVQuantConfig.dense);
        defer s.deinit();
        try prefill_request.runPrefill(&h.sch, s);
        try testing.expectEqual(r.cached, s.cached_tokens);
        commit_request.commitSlotIfApplicable(&h.sch, s);
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(r.entries, h.entry.prefix_cache.?.entries.items.len);
    }
}

/// Real request functions over a tiny plugin and a registry; no inference worker is started.
const Requests = struct {
    sch: scheduler.Scheduler = undefined,
    entry: *registry.LoadedModel,
    tok: Tokenizer,

    fn open(p: *Served) !*Requests {
        const a = testing.allocator;
        const h = try a.create(Requests);
        errdefer a.destroy(h);
        const io = std.Io.Threaded.global_single_threaded.io();
        h.sch.registry = try registry.ModelRegistry.init(a, io, null, 4, 0, null);
        h.entry = try h.sch.registry.registerStub("fixture", "/fixture", 1);
        h.tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
        h.entry.config = &p.cfg;
        h.entry.transformer = &p.xfm;
        h.entry.tokenizer = &h.tok;
        h.entry.state = .ready;
        h.entry.prefix_cache = try a.create(prefix_cache.HotPrefixCache);
        h.entry.prefix_cache.?.* = prefix_cache.HotPrefixCache.init(a, 4);
        h.sch.allocator = a;
        h.sch.io = io;
        h.sch.metrics = null;
        h.sch.queue_mu = .init;
        h.sch.decoding = .empty;
        h.sch.pending = .empty;
        h.sch.cleanup_queue = .empty;
        h.sch.offloaded = .empty;
        h.sch.vision_queue = .empty;
        h.sch.embed_queue = .empty;
        h.sch.max_concurrent = 4;
        h.sch.boundary_depth = 0;
        h.sch.boundary_outer = null;
        h.sch.decode_tick = null;
        h.sch.hot_prefix_cache = h.entry.prefix_cache;
        h.sch.digest_mu = .init;
        h.sch.hot_cache_digests = &.{};
        h.sch.digest_residency = 0;
        h.sch.resident_hot_cache_bytes = .init(0);
        h.sch.reclaimable_hot_cache_bytes = .init(0);
        h.sch.resident_live_kv_bytes = .init(0);
        return h;
    }

    fn close(h: *Requests) void {
        h.entry.transformer = null;
        h.entry.config = null;
        h.entry.tokenizer = null;
        h.sch.registry.deinit();
        h.sch.cleanup_queue.deinit(testing.allocator);
        testing.allocator.free(h.sch.hot_cache_digests);
        h.tok.deinit();
        testing.allocator.destroy(h);
    }

    fn newSlot(h: *Requests, prompt: []const u32) !*RequestSlot {
        return RequestSlot.init(testing.allocator, h.sch.io, h.entry.config.?, .{
            .model = h.entry,
            .prompt_ids = prompt,
            .sampling = .{ .temperature = 0 },
            .eos_token_ids = &.{},
            .max_tokens = 2,
        }, KVQuantConfig.dense);
    }

    fn prefill(h: *Requests, prompt: []const u32) !*RequestSlot {
        const s = try h.newSlot(prompt);
        errdefer s.deinit();
        try prefill_request.runPrefill(&h.sch, s);
        return s;
    }

    fn attachDisk(h: *Requests, p: *Served) !void {
        var buf: [512]u8 = undefined;
        const path = buf[0..try p.tmp.dir.realPath(h.sch.io, &buf)];
        const hc = h.entry.prefix_cache.?;
        hc.disk = try @import("../../engines/mlx/load.zig").initPrefixDisk(testing.allocator, h.sch.io, path, "module-requests", 0, 512, prefix_cache.ModuleBinding.init(&p.xfm).?, path);
        hc.disk.?.armTestSpace(1 << 40, 2 << 40);
        hc.armDiskTier(&p.cfg);
        // These tests exercise the write path, not the wait before it.
        hc.module_quiet_ms = 0;
        try testing.expect(!hc.ssd_first);
        try testing.expect(hc.disk.?.writer != null);
    }

    fn finishDisk(h: *Requests) !void {
        const hc = h.entry.prefix_cache.?;
        for (0..32) |_| {
            const result = hc.flushOwedSlice(h.entry.transformer.?.s);
            hc.disk.?.drainWriter();
            hc.disk.?.pollModuleWrites();
            if (result == .done) return;
        }
        return error.ModuleFlushDidNotFinish;
    }

    fn seedDisk(h: *Requests, prompt: []const u32) !u64 {
        const s = try h.prefill(prompt);
        defer s.deinit();
        return h.commitDisk(s);
    }

    fn commitDisk(h: *Requests, s: *RequestSlot) !u64 {
        commit_request.commitSlotIfApplicable(&h.sch, s);
        finish_request.releasePluginSlot(s);
        const hc = h.entry.prefix_cache.?;
        const id = hc.entries.items[0].module.?.disk_id.?;
        try h.finishDisk();
        try testing.expect(hc.disk.?.entryWholeOnDisk(id));
        hc.setBudget(1);
        hc.setBudget(0);
        try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
        return id;
    }

    fn mediaSlot(h: *Requests, prompt: []const u32, rows: Array, media: []const prefix_cache.MediaSpan) !*RequestSlot {
        var owned = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(owned);
        try mlx.check(mlx.mlx_array_set(&owned, rows));
        return RequestSlot.init(testing.allocator, h.sch.io, h.entry.config.?, .{
            .model = h.entry,
            .prompt_ids = prompt,
            .vision_embeddings = owned,
            .media = media,
            .sampling = .{ .temperature = 0 },
            .eos_token_ids = &.{},
            .max_tokens = 2,
        }, KVQuantConfig.dense);
    }
};

fn diskPrompt() [513]u32 {
    var prompt: [513]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(3 + i % 80);
    return prompt;
}

test "deepseek_v41 served: disk import restores exact counters and cold-reference logits" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_]bool{ false, true }) |dspark| {
        const files = if (dspark) try fixture.v41DsparkFiles(arena.allocator(), 7) else try fixture.v41Files(arena.allocator(), 7);
        const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
        defer p.close();
        const h = try Requests.open(p);
        defer h.close();
        try h.attachDisk(p);
        const prompt = diskPrompt();
        const id = try h.seedDisk(&prompt);
        const warm = try h.prefill(&prompt);
        defer warm.deinit();
        try testing.expectEqual(@as(u32, 512), warm.cached_tokens);
        try testing.expectEqual(@as(usize, 513), warm.cache.step);
        try testing.expect(h.entry.prefix_cache.?.disk.?.entryWholeOnDisk(id));
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const probe = try g.fromSlice(i32, &.{44}, &.{ 1, 1 });
        const logits = try g.adopt(try p.xfm.forwardWith(&warm.legacy_gen.?.ctx, probe));
        try ops.eval(logits);
        const token = warm.legacy_gen.?.next_token_id;
        finish_request.releasePluginSlot(warm);
        const cold = try h.newSlot(&prompt);
        defer cold.deinit();
        cold.skip_prefix_cache = true;
        try prefill_request.runPrefill(&h.sch, cold);
        try testing.expectEqual(@as(u32, 0), cold.cached_tokens);
        try testing.expectEqual(token, cold.legacy_gen.?.next_token_id);
        const reference = try g.adopt(try p.xfm.forwardWith(&cold.legacy_gen.?.ctx, probe));
        try testing.expect(try sameValues(&g, logits, reference));
        finish_request.releasePluginSlot(cold);
    }
}

test "deepseek_v41 served: entries zero and RAM disabled bypass a valid disk history" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const prompt = diskPrompt();
    const id = try h.seedDisk(&prompt);
    const hc = h.entry.prefix_cache.?;
    for ([_]bool{ false, true }) |ram| {
        hc.ram_enabled = ram;
        hc.max_entries = if (ram) 0 else 4;
        const s = try h.prefill(&prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, 0), s.cached_tokens);
        commit_request.commitSlotIfApplicable(&h.sch, s);
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
        try testing.expect(hc.disk.?.entryWholeOnDisk(id));
    }
}

test "deepseek_v41 served: peak refusal precedes tensor loading and preserves the disk record" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const old_fits = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old_fits;
    scheduler.prefill_admission_fits = null;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const prompt = diskPrompt();
    const id = try h.seedDisk(&prompt);
    const part = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/m000.safetensors", .{ h.entry.prefix_cache.?.disk.?.root, id });
    defer testing.allocator.free(part);
    const original = try std.Io.Dir.cwd().readFileAlloc(h.sch.io, part, testing.allocator, .limited(64 << 20));
    defer testing.allocator.free(original);
    try std.Io.Dir.cwd().writeFile(h.sch.io, .{ .sub_path = part, .data = "temporarily unavailable tensor file" });
    const limits = @import("../../host/registry/memory_ceiling.zig").overrides();
    const old = limits.*;
    defer limits.* = old;
    limits.* = .{ .static_ceiling = 1, .wired_limit_mb = 0 };
    const s = try h.prefill(&prompt);
    defer s.deinit();
    try testing.expectEqual(@as(u32, 0), s.cached_tokens);
    finish_request.releasePluginSlot(s);
    try std.Io.Dir.cwd().writeFile(h.sch.io, .{ .sub_path = part, .data = original });
    try testing.expect(h.entry.prefix_cache.?.disk.?.entryWholeOnDisk(id));
    limits.* = old;
    const warm = try h.prefill(&prompt);
    defer warm.deinit();
    try testing.expectEqual(@as(u32, 512), warm.cached_tokens);
    finish_request.releasePluginSlot(warm);
}

test "deepseek_v41 served: idle staging pressure cancels its source before materialization" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const prompt = diskPrompt();
    const s = try h.prefill(&prompt);
    defer s.deinit();
    commit_request.commitSlotIfApplicable(&h.sch, s);
    finish_request.releasePluginSlot(s);
    const hc = h.entry.prefix_cache.?;
    try testing.expect(hc.nextModuleStagingBytes() > 0);
    const limits = @import("../../host/registry/memory_ceiling.zig").overrides();
    const old = limits.*;
    defer limits.* = old;
    limits.* = .{ .static_ceiling = 1, .wired_limit_mb = 0 };
    try testing.expectEqual(.done, @import("../../engines/mlx/cache/budget.zig").flushOwedDiskSlices(&h.sch));
    try testing.expectEqual(@as(u64, 0), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
}

test "deepseek_v41 served: unsupported disk hooks preserve RAM reuse" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const Refuse = struct {
        var calls: usize = 0;
        fn plan(_: *anyopaque, _: abi.Str, out: *u64) callconv(.c) abi.Verdict {
            calls += 1;
            out.* = 0;
            return abi.Verdict.refuse(.unsupported, "fixture has RAM snapshots only");
        }
    };
    const bound = p.xfm.plugin.?;
    const old = bound.table;
    defer bound.table = old;
    var hooks = old.cache.aux.?.*;
    hooks.import_plan = &Refuse.plan;
    var cache_hooks = old.cache.*;
    cache_hooks.aux = &hooks;
    var table = old.*;
    table.cache = &cache_hooks;
    bound.table = &table;
    Refuse.calls = 0;
    const prompt = diskPrompt();
    for (0..2) |i| {
        const s = try h.prefill(&prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, if (i == 0) 0 else 512), s.cached_tokens);
        commit_request.commitSlotIfApplicable(&h.sch, s);
        finish_request.releasePluginSlot(s);
    }
    try testing.expect(Refuse.calls > 0);
    try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.disk.?.entries.items.len);
    try testing.expectEqual(@as(u64, 0), h.entry.prefix_cache.?.disk.?.bytes_persisted);
}

fn expectDiskMedia(appended: bool) !void {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41Files(arena.allocator(), 7);
    const json = try std.mem.replaceOwned(u8, arena.allocator(), files[0].bytes, "\"eos_token_id\": 1,", "\"eos_token_id\": 1, \"image_token_id\": 5,");
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, &.{ .{ .name = "config.json", .bytes = json }, files[1] }, "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    var prompt = @as([515]u32, @splat(3));
    prompt[64] = 5;
    prompt[513] = 5;
    const spans = [_]prefix_cache.MediaSpan{ .{ .start = 64, .key = 42 }, .{ .start = 513, .key = 99 } };
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const original = try g.astype(try g.fromSlice(f32, &@as([128]f32, @splat(0.25)), &.{ 1, 1, 128 }), .bfloat16);
    const seed = try h.mediaSlot(prompt[0..513], original, spans[0..1]);
    defer seed.deinit();
    try prefill_request.runPrefill(&h.sch, seed);
    const id = try h.commitDisk(seed);
    var values = @as([256]f32, @splat(0.75));
    if (appended) @memset(values[0..128], 0.25);
    const changed = try g.astype(try g.fromSlice(f32, &values, &.{ 1, 2, 128 }), .bfloat16);
    const next = try h.mediaSlot(&prompt, changed, &spans);
    defer next.deinit();
    try prefill_request.runPrefill(&h.sch, next);
    try testing.expectEqual(@as(u32, if (appended) 512 else 0), next.cached_tokens);
    finish_request.releasePluginSlot(next);
    try testing.expect(h.entry.prefix_cache.?.disk.?.entryWholeOnDisk(id));
    const again = try h.mediaSlot(prompt[0..513], original, spans[0..1]);
    defer again.deinit();
    try prefill_request.runPrefill(&h.sch, again);
    try testing.expectEqual(@as(u32, 512), again.cached_tokens);
    finish_request.releasePluginSlot(again);
}

test "deepseek_v41 served: changed covered media rows miss without poisoning disk history" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectDiskMedia(false);
}

test "deepseek_v41 served: appended media leaves an exact disk checkpoint eligible" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectDiskMedia(true);
}

test "deepseek_v41 served: disk imports use their owning model with a foreign cache view" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41Files(arena.allocator(), 7);
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer p.close();
    const q = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer q.close();
    const a = try Requests.open(p);
    defer a.close();
    const b = try Requests.open(q);
    defer b.close();
    try a.attachDisk(p);
    try b.attachDisk(q);
    const prompt = diskPrompt();
    _ = try a.seedDisk(&prompt);
    _ = try b.seedDisk(&prompt);
    a.sch.hot_prefix_cache = b.entry.prefix_cache;
    b.sch.hot_prefix_cache = a.entry.prefix_cache;
    for ([_]*Requests{ a, b }) |h| {
        const s = try h.prefill(&prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, 512), s.cached_tokens);
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(@as(u64, 0), driver.stateBytes(h.entry.transformer.?));
    }
}

test "deepseek_v41 served: failed imported restore resets the prompt and retires only its record" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectImportFallback(.restore);
}

test "deepseek_v41 served: failed restored prompt setup retries cold with zero cached tokens" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectImportFallback(.prompt);
}

test "deepseek_v41 served: failed tensor import releases its inputs and prefills cold" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectImportFallback(.arrays);
}

fn expectImportFallback(comptime failure: enum { arrays, restore, prompt }) !void {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const prompt = diskPrompt();
    const id = try h.seedDisk(&prompt);
    const Refuse = struct {
        var calls: usize = 0;
        var original: *const abi.AuxHooks = undefined;
        fn arrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) abi.Verdict {
            calls += 1;
            out.* = null;
            return abi.Verdict.refuse(.failed, "injected import failure");
        }
        fn restore(_: *anyopaque, _: u32, _: abi.Handle, _: u64) callconv(.c) abi.Verdict {
            calls += 1;
            return abi.Verdict.refuse(.failed, "injected restore failure");
        }
        fn beginPrompt(mp: *anyopaque, slot: u32, ids: abi.Span(u32), rows: abi.Array, n: u64, capture: bool) callconv(.c) abi.Verdict {
            if (n == 0) return original.begin_prompt(mp, slot, ids, rows, n, capture);
            calls += 1;
            return abi.Verdict.refuse(.failed, "injected prompt setup failure");
        }
    };
    const bound = p.xfm.plugin.?;
    const old = bound.table;
    defer bound.table = old;
    var hooks = old.cache.aux.?.*;
    switch (failure) {
        .arrays => hooks.import_arrays = &Refuse.arrays,
        .restore => hooks.restore_at = &Refuse.restore,
        .prompt => hooks.begin_prompt = &Refuse.beginPrompt,
    }
    Refuse.original = old.cache.aux.?;
    var cache_hooks = old.cache.*;
    cache_hooks.aux = &hooks;
    var table = old.*;
    table.cache = &cache_hooks;
    bound.table = &table;
    Refuse.calls = 0;
    const s = try h.prefill(&prompt);
    defer s.deinit();
    try testing.expectEqual(@as(usize, 1), Refuse.calls);
    try testing.expectEqual(@as(u32, 0), s.cached_tokens);
    try testing.expectEqual(@as(usize, 513), s.cache.step);
    try testing.expect(h.entry.prefix_cache.?.disk.?.entryPoisoned(id));
    finish_request.releasePluginSlot(s);
    try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
}

test "deepseek_v41 served: cancel, pad-only, failed forward and mismatched snapshot IDs commit nothing" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    for (0..5) |mode| {
        const s = try h.prefill(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
        defer s.deinit();
        switch (mode) {
            0 => s.cancelled.store(true, .release),
            1 => mlx.latchErrorForTest("failed module forward"),
            2 => s.error_code = try testing.allocator.dupe(u8, "PluginForwardFailed"),
            3 => try s.legacy_gen.?.generated_ids.append(testing.allocator, 0),
            4 => intree.dsv41(&p.xfm).?.dec_state.?.snap.?.ids[0] = 99,
            else => unreachable,
        }
        defer mlx.dropLatchedErrorUnless(false);
        commit_request.commitSlotIfApplicable(&h.sch, s);
        try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.entries.items.len);
        finish_request.releasePluginSlot(s);
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
    }
    const abandoned = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    const id = @import("../../engines/mlx/plugin/settle.zig").slotId(p.xfm.plugin.?, &abandoned.ctx);
    try testing.expect(driver.auxBeginPrompt(&p.xfm, id, abandoned.full_prompt, null, 0, true).isOk());
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    try ops.eval(try g.adopt(try p.xfm.forwardWith(&abandoned.ctx, try g.fromSlice(i32, &.{ 3, 17, 42, 9, 7, 25, 1 }, &.{ 1, 7 }))));
    abandoned.cancelled.store(true, .release);
    try h.sch.cleanup_queue.append(testing.allocator, abandoned);
    try testing.expect(@import("../../engines/mlx/runtime/loop.zig").drainSideQueues(&h.sch));
    try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
}

test "deepseek_v41 served: a cancelled slot drained from the cleanup queue returns its buffers to the OS" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    const abandoned = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    const id = @import("../../engines/mlx/plugin/settle.zig").slotId(p.xfm.plugin.?, &abandoned.ctx);
    try testing.expect(driver.auxBeginPrompt(&p.xfm, id, abandoned.full_prompt, null, 0, true).isOk());
    {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();
        try ops.eval(try g.adopt(try p.xfm.forwardWith(&abandoned.ctx, try g.fromSlice(i32, &.{ 3, 17, 42, 9, 7, 25, 1 }, &.{ 1, 7 }))));
    }
    abandoned.cancelled.store(true, .release);
    try h.sch.cleanup_queue.append(testing.allocator, abandoned);
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    var held: usize = 0;
    _ = mlx.mlx_get_active_memory(&held);
    try testing.expect(@import("../../engines/mlx/runtime/loop.zig").drainSideQueues(&h.sch));
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try testing.expect(active < held);
    var pooled: usize = 0;
    _ = mlx.mlx_get_cache_memory(&pooled);
    try testing.expectEqual(@as(usize, 0), pooled);
}

test "deepseek_v41 served: a prefill cancelled past the commit floor is committed where it stopped, and the same prompt resumes there" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    var prompt: [900]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % 90 + 2);
    p.cfg.pinned_prefill_chunk = 128;
    // The client leaves after `leave_at` rows: the scheduler sees it at the next chunk.
    const Leave = struct {
        var original: *const fn (*anyopaque, *const abi.Forward, *abi.ForwardOut) callconv(.c) abi.Verdict = undefined;
        var slot: ?*RequestSlot = null;
        var rows: usize = 0;
        var leave_at: usize = 0;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const v = original(m, f, out);
            const s = slot orelse return v;
            rows += f.rows;
            if (rows >= leave_at) s.cancelled.store(true, .release);
            return v;
        }
    };
    const bound = p.xfm.plugin.?;
    const old = bound.table;
    defer bound.table = old;
    var table = old.*;
    Leave.original = old.forward;
    table.forward = &Leave.forward;
    bound.table = &table;
    // Two abandoned tries in a row: the second resumes where the first stopped and moves the committed point on.
    var stop: usize = 0;
    for ([_]usize{ prefix_cache.MIN_CANCELLED_COMMIT_TOKENS, 128 }) |leave_at| {
        const abandoned = try h.newSlot(&prompt);
        Leave.leave_at = leave_at;
        Leave.rows = 0;
        Leave.slot = abandoned;
        const outcome = @import("../../engines/mlx/step.zig").prefillAdmitted(&h.sch, abandoned);
        Leave.slot = null;
        try testing.expectEqual(.finished, outcome);
        try testing.expectEqual(@as(u32, @intCast(stop)), abandoned.cached_tokens);
        stop += Leave.rows;
        try testing.expect(Leave.rows >= leave_at and stop < prompt.len - 1);
        abandoned.deinit();
        try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
        const hit = h.entry.prefix_cache.?.findModuleMatch(prefix_cache.ModuleBinding.init(&p.xfm).?, &prompt, false, &.{}, null, KVQuantConfig.dense).?;
        try testing.expectEqual(stop, hit.n);
    }
    bound.table = old;

    // The retry prefills only what the abandoned request had not forwarded.
    const s = try h.prefill(&prompt);
    defer s.deinit();
    try testing.expectEqual(@as(u32, @intCast(stop)), s.cached_tokens);
    finish_request.releasePluginSlot(s);
}

test "deepseek_v41 served: a request that ends inside a decode tick is charged that tick's decode time" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    var m = @import("../../host/metrics/metrics.zig").Metrics.init();
    h.sch.metrics = &m;
    h.sch.force_batched = false;
    h.sch.inflight_generated_tokens = .init(0);
    defer h.sch.decoding.deinit(testing.allocator);
    const s = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    defer s.deinit();
    try testing.expectEqual(.decoding, @import("../../engines/mlx/step.zig").prefillAdmitted(&h.sch, s));
    var before_last: u64 = 0;
    var total: u64 = 0;
    for (0..8) |_| {
        if (s.finished) break;
        try testing.expect(s.error_code == null);
        before_last = total;
        total += @import("../../engines/mlx/prefill_interleave.zig").interleaveDecodeTick(&h.sch);
    }
    try testing.expect(s.finished);
    try testing.expectEqual(@as(u64, 1), m.requests_success_total.load());
    const charged = m.decode_time_ns.sum.load(.monotonic);
    try testing.expect(charged > before_last);
    try testing.expect(charged <= total);
}

test "deepseek_v41 served: restored state is discarded once when only cold prefill fits" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    const first = try h.prefill(&prompt);
    defer first.deinit();
    commit_request.commitSlotIfApplicable(&h.sch, first);
    finish_request.releasePluginSlot(first);
    const idle = try h.prefill(&.{ 5, 8, 13, 21, 34, 55, 89, 4 });
    defer idle.deinit();
    commit_request.commitSlotIfApplicable(&h.sch, idle);
    finish_request.releasePluginSlot(idle);
    const Guard = struct {
        var calls: usize = 0;
        var refuse_cold = false;
        var mdl: *@import("../deepseek_v41/deepseek_v41.zig").Dsv41Model = undefined;
        var cache: *prefix_cache.HotPrefixCache = undefined;
        fn fits(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, n: u64, _: u64, _: bool, _: bool) bool {
            calls += 1;
            return n == 0 and mdl.dec_state.?.n == 0 and cache.entries.items.len == 0 and !refuse_cold;
        }
    };
    const old = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old;
    scheduler.prefill_admission_fits = &Guard.fits;
    Guard.calls = 0;
    Guard.refuse_cold = false;
    Guard.mdl = intree.dsv41(&p.xfm).?;
    Guard.cache = h.entry.prefix_cache.?;
    const next = try h.prefill(&prompt);
    defer next.deinit();
    try testing.expectEqual(@as(u32, 0), next.cached_tokens);
    try testing.expectEqual(@as(usize, prompt.len), next.cache.step);
    try testing.expect(Guard.calls <= 7);
    try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.entries.items.len);
    commit_request.commitSlotIfApplicable(&h.sch, next);
    finish_request.releasePluginSlot(next);
    Guard.calls = 0;
    Guard.refuse_cold = true;
    const refused = try h.newSlot(&prompt);
    defer refused.deinit();
    try testing.expectError(error.PrefillDoesNotFit, prefill_request.runPrefill(&h.sch, refused));
    try testing.expect(Guard.calls <= 6);
    try testing.expectEqual(@as(usize, 0), refused.cache.step);
    finish_request.releasePluginSlot(refused);
}

test "deepseek_v41 served: two models retain separate histories even with a foreign current-cache view" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41Files(arena.allocator(), 7);
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer p.close();
    const q = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer q.close();
    const a = try Requests.open(p);
    defer a.close();
    const b = try Requests.open(q);
    defer b.close();
    a.sch.hot_prefix_cache = b.entry.prefix_cache;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    for ([_]*Requests{ a, b, a, b }, 0..) |h, i| {
        const s = try h.prefill(&prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, if (i < 2) 0 else 7), s.cached_tokens);
        commit_request.commitSlotIfApplicable(&h.sch, s);
        finish_request.releasePluginSlot(s);
    }
    try testing.expectEqual(@as(usize, 1), a.entry.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(usize, 1), b.entry.prefix_cache.?.entries.items.len);
}

test "deepseek_v41 served: ordinary unload frees retained module entries before their plugin binding" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer {
        p.slot.kv.deinit();
        p.cfg.deinit(testing.allocator);
        p.tmp.cleanup();
        testing.allocator.destroy(p);
    }
    const h = try Requests.open(p);
    defer h.close();
    const xfm = try testing.allocator.create(Transformer);
    xfm.* = p.xfm;
    h.entry.transformer = xfm;
    const s = try h.prefill(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    commit_request.commitSlotIfApplicable(&h.sch, s);
    finish_request.releasePluginSlot(s);
    s.deinit();
    try testing.expect(h.entry.prefix_cache.?.residentBytes() > 0);
    h.sch.hot_prefix_cache = null;
    @import("../../engines/mlx/runtime/model_state.zig").freeMlx(h.entry);
    try testing.expect(h.entry.prefix_cache == null);
    try testing.expect(h.entry.transformer == null);
}

test "deepseek_v41 served: an excluded instance keeps legacy resume through request prefill" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const P = @import("../deepseek_v41/plugin.zig");
    const p = try Served.open(&P.table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const m: *P.Model = @ptrCast(@alignCast(p.xfm.plugin.?.model));
    m.bank_streams = true;
    defer m.bank_streams = false;
    try testing.expect(!prefix_cache.HotPrefixCache.shouldUseInstance(&p.cfg, true, &p.xfm));
    const h = try Requests.open(p);
    defer h.close();
    h.entry.prefix_cache.?.deinit();
    testing.allocator.destroy(h.entry.prefix_cache.?);
    h.entry.prefix_cache = null;
    h.sch.hot_prefix_cache = null;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    for (0..2) |i| {
        const s = try h.prefill(&prompt);
        defer s.deinit();
        try testing.expectEqual(@as(u32, if (i == 0) 0 else 7), s.cached_tokens);
        finish_request.releasePluginSlot(s);
    }
}

test "deepseek_v41 served: image rows from Forward.media splice as the legacy seam splices them, across a chunk boundary" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const files = try fixture.v41Files(aa, 7);
    const json = try std.mem.replaceOwned(u8, aa, files[0].bytes, "\"eos_token_id\": 1,", "\"eos_token_id\": 1, \"image_token_id\": 5,");
    try testing.expect(!std.mem.eql(u8, json, files[0].bytes));
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, &.{ .{ .name = "config.json", .bytes = json }, files[1] }, @embedFile("../deepseek_v41/fixtures/image.tape"));
    defer p.close();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0xd541);
    var buf: [5 * 128]f32 = undefined;
    for (&buf) |*x| x.* = prng.random().floatNorm(f32) * 0.5;
    const rows = try g.astype(try g.adopt(mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, 5, 128 }, 3, .float32)), .bfloat16);
    const chunks = [_]struct { ids: []const i32, offset: usize }{
        .{ .ids = &.{ 3, 17, 5, 5, 5 }, .offset = 0 },
        .{ .ids = &.{ 5, 5, 7, 8 }, .offset = 3 },
        .{ .ids = &.{9}, .offset = 5 },
    };
    // Without rows the image token is text: the same first chunk, to show the rows move the logits.
    const text = try p.step(&g, chunks[0].ids);
    p.restart();
    p.slot.ctx.vision_embeddings = rows;
    for (chunks, 0..) |ch, i| {
        p.slot.ctx.vision_splice_offset = ch.offset;
        const got = try p.step(&g, ch.ids);
        if (i == 0) try testing.expect(!try sameValues(&g, got, text));
    }
    try p.tape.expectDone();
}

fn sameValues(g: *ops.Graph, x: Array, y: Array) !bool {
    const fx = try g.contiguous(try g.astype(x, .float32));
    const fy = try g.contiguous(try g.astype(y, .float32));
    try ops.eval(fx);
    try ops.eval(fy);
    const n = mlx.mlx_array_size(fx);
    try testing.expectEqual(n, mlx.mlx_array_size(fy));
    const xs = mlx.mlx_array_data_float32(fx).?[0..n];
    const ys = mlx.mlx_array_data_float32(fy).?[0..n];
    for (xs, ys) |a, b| {
        try testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
    }
    return std.mem.eql(f32, xs, ys);
}

/// DSpark rounds through the generator (the fixture's peaked head makes drafts agree: rounds accept none, some and
/// all): each round's tokens, accepted drafts, next token and position equal the legacy shell's (the tape); at least
/// `min_accepted` drafts accepted over the run.
fn expectDspark(comptime P: type, files: []const sdk.fixture.File, sampling: SamplingParams, min_accepted: u64, tape: []const u8) !void {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    const p = try Served.open(&P.table, files, tape);
    defer p.close();
    // The tapes' rounds ran the MoE through the generic gather; the fused mxfp4 kernels have proofs of their own.
    if (intree.dsv41(&p.xfm)) |m| if (m.dec.moe_fp4) |k| {
        k.deinit();
        m.dec.moe_fp4 = null;
    };
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    try testing.expectEqual(@as(usize, 2), p.xfm.dsparkStages());
    // ... and were sized on the plain-step prior: a step this machine times would move the rows with its clock.
    p.xfm.dspark_plain = .{};
    var tok: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 30, 31 };
    var gen = try Generator.initWithOptions(io, a, &p.xfm, &tok, &prompt, 48, sampling, &.{}, .{
        .pld_enabled = true,
        .mtp_enabled = true,
        .skip_lazy_preforward = true,
        .lookup_prompt = &prompt,
    });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_enabled);
    // The tapes' rounds were recorded under the GLM-5.3-priced policy and its logistic calibration prior.
    if (gen.dspark_pol) |*pol| {
        pol.calib.head = false;
        pol.p2 = null;
    }
    // Each round as `[tokens..., accepted drafts, next token, position]`.
    var rec: [16]u32 = undefined;
    for (0..16) |_| {
        const r = (try gen.nextDspark(a)) orelse return error.RoundsEnded;
        defer a.free(r.tokens);
        @memcpy(rec[0..r.tokens.len], r.tokens);
        rec[r.tokens.len..][0..3].* = .{ r.accepted_tokens, gen.next_token_id, @intCast(gen.ctx.cache.step) };
        try p.checkInts(&g, rec[0 .. r.tokens.len + 3], true);
    }
    // How many drafts the random pack accepts is a property of the recording GPU's numerics.
    if (p.tape.same_device) try testing.expect(gen.dspark_attempted >= 4 and gen.dspark_accepted_tokens >= min_accepted);
    try p.tape.expectDone();
}

test "deepseek_v4 served: DSpark rounds (greedy, then seeded sampling) equal the legacy shell's" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v4DsparkFiles(arena.allocator(), 11);
    try expectDspark(@import("plugin.zig"), files, .{ .temperature = 0 }, 4, @embedFile("fixtures/dspark-greedy.tape"));
    try expectDspark(@import("plugin.zig"), files, .{ .temperature = 0.8, .top_p = 0.95, .seed = 0xd5 }, 4, @embedFile("fixtures/dspark-sampled.tape"));
}

test "deepseek_v41 served: DSpark rounds (greedy, then seeded sampling) equal the legacy shell's" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41DsparkFiles(arena.allocator(), 7);
    // Every round verifies 3 rows (t1 and 2 drafts): the adaptive widths follow measured round times.
    dspark_spec.test_pin_rows = 3;
    defer dspark_spec.test_pin_rows = 0;
    try expectDspark(@import("../deepseek_v41/plugin.zig"), files, .{ .temperature = 0 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-greedy.tape"));
    // The sampled tape records the legacy shell's one-hot acceptance of argmax drafts (DRAFT_SAMPLE=0).
    const one_hot = env.override(.MLX_SERVE_DSV41_DRAFT_SAMPLE, "0");
    defer one_hot.restore();
    try expectDspark(@import("../deepseek_v41/plugin.zig"), files, .{ .temperature = 0.8, .top_p = 0.95, .seed = 4 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-sampled.tape"));
}

test "deepseek_v41 served: a pack that quantized its DSpark heads drafts from them dequantized" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dsv41 = @import("../deepseek_v41/deepseek_v41.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41DsparkQuantHeadFiles(arena.allocator(), 7), "");
    defer p.close();
    const a = testing.allocator;
    const m = intree.dsv41(&p.xfm).?;
    // hidden 128, vocab 96, rank 64: the weights' own shapes, not their packed words'.
    const heads = m.dspark.?;
    try testing.expectEqualSlices(c_int, &.{ 1, 128 + 64 }, mlx.getShape(heads.conf));
    try testing.expectEqualSlices(c_int, &.{ 96, 64 }, mlx.getShape(heads.markov_embed));
    try testing.expectEqualSlices(c_int, &.{ 96, 64 }, mlx.getShape(heads.markov_head));
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    var st = try dsv41.initState(m, a);
    defer st.deinit();
    _ = try g.adopt(try dsv41.extend(m, a, &st, &.{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 90 }, .last));
    var d = try dsv41.dsparkDraft(m, a, &st, 5);
    defer d.deinit(a);
    try testing.expectEqual(@as(usize, 4), d.ids.len);
    try testing.expectEqual(@as(u32, 5), d.ids[0]);
    for (d.ids) |id| try testing.expect(id < 96);
}

/// The largest gap between two `[rows, V]` logit sets, against the reference's largest magnitude.
fn relGap(g: *ops.Graph, got: Array, want: Array) !f32 {
    const x = try g.contiguous(try g.astype(got, .float32));
    const y = try g.contiguous(try g.astype(want, .float32));
    try ops.eval(x);
    try ops.eval(y);
    const n = mlx.mlx_array_size(y);
    try testing.expectEqual(n, mlx.mlx_array_size(x));
    var gap: f32 = 0;
    var big: f32 = 0;
    for (mlx.mlx_array_data_float32(x).?[0..n], mlx.mlx_array_data_float32(y).?[0..n]) |a, b| {
        try testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
        gap = @max(gap, @abs(a - b));
        big = @max(big, @abs(b));
    }
    return gap / big;
}

test "deepseek_v41 served: a batched verify gives each state its solo verify's rows, and its kept prefix the state a solo round leaves" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dsv41 = @import("../deepseek_v41/deepseek_v41.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41DsparkFiles(arena.allocator(), 7), "");
    defer p.close();
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const a = testing.allocator;
    const m = intree.dsv41(&p.xfm).?;
    const prompts = [_][]const u32{ &.{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 90 }, &.{ 5, 8, 13, 21, 34, 55, 89, 4, 6, 10, 12, 14, 16, 18 } };
    var batched: [2]dsv41.State = undefined;
    var solo: [2]dsv41.State = undefined;
    for (0..2) |k| {
        batched[k] = try dsv41.initState(m, a);
        solo[k] = try dsv41.initState(m, a);
        for ([_]*dsv41.State{ &batched[k], &solo[k] }) |st| _ = try g.adopt(try dsv41.extend(m, a, st, prompts[k], .last));
    }
    defer for (&batched, &solo) |*x, *y| {
        x.deinit();
        y.deinit();
    };
    const ptrs = [_]*dsv41.State{ &batched[0], &batched[1] };
    const gens = [_]u64{ 0, 0 };
    try testing.expectError(error.Dsv41BatchUnsupported, dsv41.extendBatched(m, a, &.{ &batched[0], &batched[0] }, &gens, &.{ &.{1}, &.{2} }, false));
    // Two rounds: one keeps a prefix and one everything, then each keeps a prefix. Rows of two or more take the same
    // kernels batched or alone, so each state's rows are its solo verify's, bit for bit, while the states stay equal.
    const rounds = [_][2][]const u32{ .{ &.{ 44, 9, 31 }, &.{ 7, 70, 3, 3, 12 } }, .{ &.{ 50, 51, 52 }, &.{ 53, 54 } } };
    const keeps = [_][2]usize{ .{ 2, 5 }, .{ 1, 1 } };
    for (rounds, keeps) |chunks, keep| {
        const rows = try g.adopt(try dsv41.extendBatched(m, a, &ptrs, &gens, &chunks, true));
        var off: usize = 0;
        for (0..2) |k| {
            var d: dsv41.DsparkDraft = .{ .ids = try a.dupe(u32, chunks[k]), .len = chunks[k].len - 1, .logits = &.{}, .confidence = &.{} };
            defer d.deinit(a);
            var pending = try dsv41.dsparkBeginWith(m, a, &solo[k], chunks[k][0], &d);
            defer pending.deinit();
            try testing.expectEqual(@as(f32, 0), try relGap(&g, try g.sliceAxis(rows, 0, @intCast(off), @intCast(off + chunks[k].len)), pending.vl_g));
            var r = try dsv41.dsparkFinish(m, a, &solo[k], &pending, keep[k] - 1, 0);
            r.deinit(a);
            try dsv41.finishVerify(m, a, &batched[k], keep[k]);
            try testing.expectEqual(solo[k].n, batched[k].n);
            try testing.expectEqualSlices(u32, solo[k].hist.items, batched[k].hist.items);
            off += chunks[k].len;
        }
    }
    // The next draft reads the main rows each finish committed: the batched draft drafts what each state drafts alone.
    var drafts: [2]dsv41.DsparkDraft = undefined;
    try dsv41.dsparkDraftBatched(m, a, &ptrs, &gens, &.{ 60, 61 }, true, &drafts);
    defer for (&drafts) |*d| d.deinit(a);
    for (0..2) |k| {
        var alone = try dsv41.dsparkDraft(m, a, &solo[k], drafts[k].ids[0]);
        defer alone.deinit(a);
        try testing.expectEqualSlices(u32, alone.ids, drafts[k].ids);
    }
}

/// Greedy DSpark group rounds for `prompts`, one slot each on one model, until each slot has `out[k].len` tokens.
fn groupRounds(files: []const sdk.fixture.File, prompts: []const []const u32, out: [][24]u32) !void {
    const dspark_group = @import("../../engines/mlx/spec/dspark_group.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok: Tokenizer = undefined;
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer p.close();
    try testing.expect(dspark_group.groupable(&p.xfm));
    var slots: [2]Slot = undefined;
    var gens: [2]Generator = undefined;
    var made: usize = 0;
    defer for (slots[0..made], gens[0..made]) |*s, *gen| {
        gen.deinit(a);
        s.kv.deinit();
    };
    for (prompts, slots[0..prompts.len], gens[0..prompts.len]) |prompt, *s, *gen| {
        try s.init();
        gen.* = Generator.initWithOptions(io, a, &p.xfm, &tok, prompt, 64, .{ .temperature = 0 }, &.{}, .{ .ctx = s.ctx, .mtp_enabled = true, .skip_lazy_preforward = true, .lookup_prompt = prompt }) catch |e| {
            s.kv.deinit();
            return e;
        };
        made += 1;
        try testing.expect(gen.dspark_enabled and gen.dspark_pol.?.calib.head);
    }
    const ptrs = [_]*Generator{ &gens[0], &gens[1] };
    const allocs = [_]std.mem.Allocator{ a, a };
    var n: [2]usize = .{ 0, 0 };
    while (n[0] < out[0].len or n[1] < out[1].len) {
        var res: [2]@import("../../engines/mlx/spec/drafter.zig").DrafterStepResult = undefined;
        try dspark_group.moduleGroupRound(&ptrs, &allocs, &res);
        for (res, 0..) |r, k| {
            defer a.free(r.tokens);
            for (r.tokens) |t| if (n[k] < out[k].len) {
                out[k][n[k]] = t;
                n[k] += 1;
            };
            try testing.expectEqual(prompts[k].len + gens[k].generated_ids.items.len, gens[k].ctx.cache.step);
        }
    }
    // ENGAGEMENT: every round a group round, and some verified drafts.
    var drafted: u64 = 0;
    for (gens) |gen| {
        try testing.expect(gen.dspark_group_rounds >= 4 and gen.dspark_group_rounds == gen.dspark_attempted);
        drafted += gen.dspark_group_rounds - gen.dspark_stats.rows[1];
    }
    try testing.expect(drafted > 0);
}

test "deepseek_v41 served: a slot's greedy DSpark group rounds emit the same tokens whichever slot shares them" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41DsparkFiles(arena.allocator(), 7);
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    const a_ids = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 30, 31 };
    const b_ids = [_]u32{ 5, 8, 13, 21, 34, 55, 89, 4, 6, 10, 12, 14, 16, 18 };
    const c_ids = [_]u32{ 40, 41, 2, 2, 9, 77, 13 };
    // A batch's rows never read each other (the module's verify is per state, its row-wise kernels per row): the
    // partner changes which drafts are verified, never the greedy tokens.
    var x: [2][24]u32 = undefined;
    var y: [2][24]u32 = undefined;
    try groupRounds(files, &.{ &a_ids, &b_ids }, &x);
    try groupRounds(files, &.{ &c_ids, &a_ids }, &y);
    try testing.expectEqualSlices(u32, &x[0], &y[1]);
}

/// The tokens a request's DSpark rounds emit (up to `out.len`) on a fresh load of `files`, with the draft-only head the
/// environment asks for at that load, and the drafts it accepted.
fn dsparkTokens(files: []const sdk.fixture.File, sampling: SamplingParams, out: []u32) !struct { n: usize, accepted: u64, rounds: u64 } {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer p.close();
    var tok: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 30, 31 };
    var gen = try Generator.initWithOptions(io, a, &p.xfm, &tok, &prompt, @intCast(out.len), sampling, &.{}, .{
        .pld_enabled = true,
        .mtp_enabled = true,
        .skip_lazy_preforward = true,
        .lookup_prompt = &prompt,
    });
    defer gen.deinit(a);
    try testing.expect(gen.dspark_enabled);
    var n: usize = 0;
    while (n < out.len) {
        const r = (try gen.nextDspark(a)) orelse break;
        defer a.free(r.tokens);
        const k = @min(r.tokens.len, out.len - n);
        @memcpy(out[n..][0..k], r.tokens[0..k]);
        n += k;
    }
    return .{ .n = n, .accepted = gen.dspark_accepted_tokens, .rounds = gen.dspark_attempted };
}

test "deepseek_v41 served: a draft-only head (DRAFT_VOCAB) changes the drafts, never the tokens, greedy and seeded" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dsv41 = @import("../deepseek_v41/deepseek_v41.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const files = try fixture.v41DsparkFiles(arena.allocator(), 7);
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    // A vocabulary of 64 of the fixture's 96 ids: every id but those one past a multiple of 3, so the peaked head's 7
    // is never drafted while its 5 is.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (0..96) |v| if (v % 3 != 1) try text.print(a, "{d}\n", .{v});
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "vocab.txt", .data = text.items });
    var dbuf: [512]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];
    var pbuf: [600]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/vocab.txt", .{dir}, 0);
    const arms = [_]?[*:0]const u8{ null, path.ptr };
    // A seeded request on the keyed sampler (MLX_SERVE_KEYED_SAMPLING: the draw at each generated index is fixed by the
    // seed) emits serial decoding's tokens whatever the drafts; the one-hot acceptance gives the trunk's distribution
    // either way (`dsparkStochasticRound`).
    const keyed = env.override(.MLX_SERVE_KEYED_SAMPLING, "1");
    defer keyed.restore();
    const samplings = [_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.8, .top_p = 0.95, .seed = 4 } };
    for (samplings) |sampling| {
        var want: [48]u32 = undefined;
        var want_n: usize = 0;
        var want_acc: u64 = 0;
        var want_rounds: u64 = 0;
        for (arms, 0..) |vocab, i| {
            const arm_dv = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB, vocab);
            defer arm_dv.restore();
            var got: [48]u32 = undefined;
            const r = try dsparkTokens(files, sampling, &got);
            std.debug.print("[draft head] temperature {d}: vocab {any}: {d} tokens, {d} drafts accepted\n", .{ sampling.temperature, vocab != null, r.n, r.accepted });
            if (i == 0) {
                want = got;
                want_n = r.n;
                want_acc = r.accepted;
                want_rounds = r.rounds;
                continue;
            }
            // The verify decides every kept token (greedy) and the request's keyed draws every sampled one.
            try testing.expectEqualSlices(u32, want[0..want_n], got[0..r.n]);
            // A sampled request drafts every id under DRAFT_VOCAB: its rounds are control's.
            if (sampling.temperature > 0) {
                try testing.expectEqual(want_acc, r.accepted);
                try testing.expectEqual(want_rounds, r.rounds);
            }
        }
    }
    // The drafts themselves: a vocabulary's ids only, a batched draft each state's solo one, rows -inf past it.
    const dv = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB, path.ptr);
    defer dv.restore();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
    defer p.close();
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const m = intree.dsv41(&p.xfm).?;
    const draft = m.dspark.?.draft.?;
    try testing.expectEqual(@as(usize, 64), draft.k);
    try testing.expectEqual(@as(u32, 8), draft.head.qp.bits);
    try testing.expectEqual(@as(u32, 8), m.head.qp.bits);
    const prompts = [_][]const u32{ &.{ 3, 17, 42, 9, 7, 25, 1, 60, 11, 2, 90 }, &.{ 5, 8, 13, 21, 34, 55, 89, 4, 6, 10, 12, 14, 16, 18 } };
    var sts: [2]dsv41.State = undefined;
    for (&sts, prompts) |*st, pr| {
        st.* = try dsv41.initState(m, a);
        _ = try g.adopt(try dsv41.extend(m, a, st, pr, .last));
    }
    defer for (&sts) |*st| st.deinit();
    var drafts: [2]dsv41.DsparkDraft = undefined;
    // t1 = 7, outside the vocabulary: it enters the chain all the same.
    try dsv41.dsparkDraftBatched(m, a, &.{ &sts[0], &sts[1] }, &.{ 0, 1 }, &.{ 7, 5 }, true, &drafts);
    defer for (&drafts) |*d| d.deinit(a);
    for (&sts, &drafts) |*st, *d| {
        for (d.ids[1..]) |id| try testing.expect(id < 96 and id % 3 != 1);
        for (0..d.ids.len - 1) |k| for (d.logits[k * 96 ..][0..96], 0..) |x, id| try testing.expectEqual(id % 3 == 1, std.math.isNegativeInf(x));
        var alone = try dsv41.dsparkDraft(m, a, st, d.ids[0]);
        defer alone.deinit(a);
        try testing.expectEqualSlices(u32, alone.ids, d.ids);
    }
    // A sampled draft (`MLX_SERVE_DSV41_DRAFT_SAMPLE`) over the vocabulary: its tokens are the vocabulary's, and its q, the
    // proposal the verdict's min(1, p / q) and max(0, p - q) read, is 0 past it and sums to 1 over it.
    {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 5));
        const lo = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(1);
        defer _ = mlx.mlx_array_free(hi);
        var u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u);
        try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, &[_]c_int{ @intCast(m.ds_block), 96 }, 2, .float32, key, mlx.gpuStream()));
        var sd = try dsv41.dsparkDraftSampled(m, a, &sts[1], 7, u, 1.25);
        defer sd.d.deinit(a);
        defer _ = mlx.mlx_array_free(sd.q);
        for (sd.d.ids[1..]) |id| try testing.expect(id % 3 != 1);
        const qd = mlx.mlx_array_data_float32(sd.q) orelse return error.NoData;
        for (0..m.ds_block) |k| {
            var sum: f64 = 0;
            for (qd[k * 96 ..][0..96], 0..) |x, id| {
                if (id % 3 == 1) try testing.expectEqual(@as(f32, 0), x);
                sum += x;
            }
            try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-4);
        }
    }
    // A sampled request's state (`draftPromptVocab` with greedy false) drafts as without the vocabulary at all: the same
    // tokens and the same whole-row q, bit for bit, as the model with its draft head taken away.
    {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 9));
        const lo = mlx.mlx_array_new_float(0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_float(1);
        defer _ = mlx.mlx_array_free(hi);
        var u = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u);
        try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, &[_]c_int{ @intCast(m.ds_block), 96 }, 2, .float32, key, mlx.gpuStream()));
        try dsv41.draftPromptVocab(m, &sts[1], &.{ 7, 31 }, false);
        try testing.expect(sts[1].draft_whole and sts[1].draft_extra == null);
        var whole = try dsv41.dsparkDraftSampled(m, a, &sts[1], 7, u, 1.25);
        defer whole.d.deinit(a);
        defer _ = mlx.mlx_array_free(whole.q);
        const kept = m.dspark.?.draft;
        m.dspark.?.draft = null;
        const plain = dsv41.dsparkDraftSampled(m, a, &sts[1], 7, u, 1.25);
        m.dspark.?.draft = kept;
        var ctl = try plain;
        defer ctl.d.deinit(a);
        defer _ = mlx.mlx_array_free(ctl.q);
        try testing.expectEqualSlices(u32, ctl.d.ids, whole.d.ids);
        const nq = @as(usize, m.ds_block) * 96 * 4;
        try testing.expectEqualSlices(u8, (mlx.mlx_array_data_uint8(ctl.q) orelse return error.NoData)[0..nq], (mlx.mlx_array_data_uint8(whole.q) orelse return error.NoData)[0..nq]);
        // A batch holding that state drafts every id for both states, as the model without the vocabulary does.
        var bw: [2]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(m, a, &.{ &sts[0], &sts[1] }, &.{ 0, 1 }, &.{ 7, 5 }, true, &bw);
        defer for (&bw) |*d| d.deinit(a);
        m.dspark.?.draft = null;
        var bc: [2]dsv41.DsparkDraft = undefined;
        const plain_b = dsv41.dsparkDraftBatched(m, a, &.{ &sts[0], &sts[1] }, &.{ 0, 1 }, &.{ 7, 5 }, true, &bc);
        m.dspark.?.draft = kept;
        try plain_b;
        defer for (&bc) |*d| d.deinit(a);
        for (bw, bc) |w, cd| {
            try testing.expectEqualSlices(u32, cd.ids, w.ids);
            try testing.expectEqualSlices(f32, cd.logits, w.logits);
        }
        try dsv41.draftPromptVocab(m, &sts[1], &.{}, true);
        try testing.expect(!sts[1].draft_whole);
        // A group round's mode alone: no prompt-id gather, an earlier request's set dropped, the mode set.
        try dsv41.draftPromptVocab(m, &sts[1], &.{ 7, 31 }, true);
        try testing.expect(sts[1].draft_extra != null);
        dsv41.draftVocabMode(m, &sts[1], true);
        try testing.expect(sts[1].draft_extra == null and !sts[1].draft_whole);
        dsv41.draftVocabMode(m, &sts[1], false);
        try testing.expect(sts[1].draft_extra == null and sts[1].draft_whole);
        dsv41.draftVocabMode(m, &sts[1], true);
    }
    // A request's prompt ids join its state's vocabulary: 7 and 31 (outside the file) become draftable; 5 (inside)
    // adds nothing; an id the prompt repeats counts once; the bucket fills with the lowest ids outside (1 and 4 here,
    // to the fixture's 96 ids). Off (MLX_SERVE_DSV41_DRAFT_VOCAB_PROMPT=0): the file's alone.
    try dsv41.draftPromptVocab(m, &sts[0], &.{ 7, 5, 31, 7, 5 }, true);
    const ex = sts[0].draft_extra.?;
    try testing.expectEqual(@as(usize, 32), ex.e);
    try testing.expectEqual(@as(usize, 96), ex.k);
    const xids = (mlx.mlx_array_data_int32(ex.ids) orelse return error.NoData)[0..ex.k];
    for ([_]i32{ 7, 31 }) |id| try testing.expect(std.mem.indexOfScalar(i32, xids, id) != null);
    for ([_]u32{ 7, 31 }) |t1| {
        var d = try dsv41.dsparkDraft(m, a, &sts[0], t1);
        defer d.deinit(a);
        for (d.ids[1..]) |id| try testing.expect(id < 96);
    }
    {
        const off = env.override(.MLX_SERVE_DSV41_DRAFT_VOCAB_PROMPT, "0");
        defer off.restore();
        try dsv41.draftPromptVocab(m, &sts[0], &.{ 7, 31 }, true);
        try testing.expect(sts[0].draft_extra == null);
    }
}

test "deepseek_v4 served: mlx-community's withdrawn preview pack is refused by the legacy parse and, at load, by name" {
    const preview = @embedFile("fixtures/real/mlx-community_DeepSeek-V4-Flash-4bit.json");
    try testing.expectError(error.UnsupportedDsv4Config, model.parseConfigFromJson(testing.allocator, preview));
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = preview });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try testing.expectError(error.PluginDeclinedNoLegacy, model.parseConfig(io, testing.allocator, dir));
}


test "deepseek_v41 served: a prefill that fails after admission gives its memory promise back" {
    if (!plugin_registry.has("deepseek_v41")) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    h.sch.promise_ledger = .{};
    h.sch.gen_reserve_bytes = 0;
    const Bill = struct {
        fn numbers(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: bool) [2]u64 {
            return .{ 1 << 30, 1 << 40 };
        }
        fn refuse(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: u64, _: u64, _: bool, _: bool) bool {
            return false;
        }
    };
    const old_numbers = scheduler.prefill_admission_numbers;
    defer scheduler.prefill_admission_numbers = old_numbers;
    const old_fits = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old_fits;
    scheduler.prefill_admission_numbers = &Bill.numbers;
    scheduler.prefill_admission_fits = &Bill.refuse;
    const s = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    defer s.deinit();
    try testing.expectEqual(.errored, @import("../../engines/mlx/step.zig").prefillAdmitted(&h.sch, s));
    try testing.expectEqual(@as(u64, 0), h.sch.promise_ledger.promised);
    try testing.expectEqual(@as(u64, 0), s.memory_promised);
    finish_request.releasePluginSlot(s);
}
