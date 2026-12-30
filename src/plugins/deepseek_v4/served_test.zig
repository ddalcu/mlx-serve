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
const test_clock = @import("../../sdk/testing/clock.zig");
const SamplingParams = @import("../../engines/mlx/sampling/params.zig").SamplingParams;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Tape = @import("../../engines/mlx/plugin/tape.zig").Tape;
const prefill_request = @import("../../engines/mlx/prefill.zig");
const commit_request = @import("../../engines/mlx/commit.zig");
const finish_request = @import("../../engines/mlx/finish.zig");
const scheduler = @import("../../engines/mlx/scheduler.zig");
const RequestSlot = @import("../../engines/mlx/slot.zig").Slot;
const registry = @import("../../host/registry/registry.zig");
const metrics_mod = @import("../../host/metrics/metrics.zig");
const log = @import("../../sdk/util/log.zig");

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
    // Both carry an auxiliary snapshot table now, so the hot cache engages for
    // either; only V4.1 batches its slots.
    try testing.expect(prefix_cache.HotPrefixCache.shouldUseInstance(&p.cfg, true, sx));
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
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectServed(@import("../deepseek_v41/plugin.zig"), try fixture.v41Files(arena.allocator(), 7), @embedFile("../deepseek_v41/fixtures/served.tape"));
}

test "deepseek_v41 served: two slots decode in one batched tick through the driver, each slot's step following its state" {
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

test "deepseek_v4 served: the auxiliary table restores a repeated prompt serially (#1845)" {
    // V4 is single-flight (no slot_state), but the auxiliary snapshot table is
    // what the hot prefix cache needs: each finished request commits its armed
    // boundary and the next identical prompt restores there instead of
    // prefilling cold — the issue #1845 "disabled by scheduler" path.
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("plugin.zig").table, try fixture.v4Files(arena.allocator(), 11), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try testing.expect(h.entry.prefix_cache.?.disk == null);
    const a = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    const b = [_]u32{ 5, 8, 13, 21, 34, 55, 6, 4 };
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
        const warm_token = s.legacy_gen.?.next_token_id;
        finish_request.finishSlot(&h.sch, s, "length");
        finish_request.releasePluginSlot(s);
        try testing.expectEqual(@as(u32, 0), s.ctx.plugin_slot);
        try testing.expectEqual(@as(u32, 0), s.legacy_gen.?.ctx.plugin_slot);
        try testing.expectEqual(@as(u64, 0), driver.stateBytes(&p.xfm));
        try testing.expectEqual(@as(usize, @min(i + 1, 2)), h.entry.prefix_cache.?.entries.items.len);
        // A separately initialized cold slot must choose the same first token.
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
    // What the guest read is counted beside the outer prefill's progress.
    try testing.expectEqual(@as(u64, 4096 + 8), metrics_mod.forwardedPrefillTokens(&m, &h.sch.inflight_prefill_tokens));
}

test "deepseek_v41 served: an ablated request restores and commits only entries of its own profile and strength" {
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
        h.sch.prefilling_from = 0;
        h.sch.n_prefilling = 0;
        h.sch.cleanup_queue = .empty;
        h.sch.offloaded = .empty;
        h.sch.gen_queue = .empty;
        h.sch.vision_queue = .empty;
        h.sch.embed_queue = .empty;
        h.sch.cache_export_queue = .empty;
        h.sch.cache_import_queue = .empty;
        h.sch.max_concurrent = 4;
        h.sch.boundary_depth = 0;
        h.sch.boundary_outer = null;
        @import("../../engines/mlx/cache/budget.zig").emptyQueues(&h.sch);
        h.sch.decode_tick = null;
        h.sch.hot_prefix_cache = h.entry.prefix_cache;
        h.sch.valkey_tier = null;
        h.sch.digest_mu = .init;
        h.sch.hot_cache_digests = &.{};
        h.sch.digest_residency = 0;
        h.sch.resident_hot_cache_bytes = .init(0);
        h.sch.reclaimable_hot_cache_bytes = .init(0);
        h.sch.resident_live_kv_bytes = .init(0);
        h.sch.shutdown = .init(false);
        h.sch.budget_revise_sw = null;
        h.sch.no_batched_decode = false;
        h.sch.force_batched = false;
        h.sch.gen_reserve_bytes = 0;
        h.sch.inflight_generated_tokens = .init(0);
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
    limits.* = .{ .static_ceiling = 1, .device_working_set = 1, .wired_limit_mb = 0 };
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
    limits.* = .{ .static_ceiling = 1, .device_working_set = 1, .wired_limit_mb = 0 };
    try testing.expectEqual(.done, @import("../../engines/mlx/cache/budget.zig").flushOwedDiskSlices(&h.sch));
    try testing.expectEqual(@as(u64, 0), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
}

test "deepseek_v41 served: unsupported disk hooks preserve RAM reuse" {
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
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectDiskMedia(false);
}

test "deepseek_v41 served: appended media leaves an exact disk checkpoint eligible" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectDiskMedia(true);
}

test "deepseek_v41 served: disk imports use their owning model with a foreign cache view" {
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
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectImportFallback(.restore);
}

test "deepseek_v41 served: failed restored prompt setup retries cold with zero cached tokens" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    try expectImportFallback(.prompt);
}

test "deepseek_v41 served: failed tensor import releases its inputs and prefills cold" {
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

/// A dense pack and its requests, for whole passes of the scheduler.
fn expectLlamaPass(comptime check: fn (*Requests) anyerror!void) !void {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const llama = @import("../llama/plugin.zig");
    const p = try Served.open(&llama.table, (try llama.conformanceFixture(arena.allocator())).files, "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    defer h.sch.decoding.deinit(testing.allocator);
    defer h.sch.pending.deinit(testing.allocator);
    try check(h);
}

test "llama served: a decode cancelled between ticks leaves its prompt and answer in the cache" {
    try expectLlamaPass(struct {
        fn check(h: *Requests) !void {
            const step = @import("../../engines/mlx/step.zig");
            const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
            const s = try h.newSlot(&prompt);
            defer s.deinit();
            try testing.expectEqual(.decoding, step.prefillAdmitted(&h.sch, s));
            s.cancel();
            _ = step.chatPass(&h.sch, .yield);
            const entries = h.entry.prefix_cache.?.entries.items;
            try testing.expectEqual(@as(usize, 1), entries.len);
            try testing.expectEqualSlices(u32, &prompt, entries[0].tokens[0..prompt.len]);
        }
    }.check);
}

test "llama served: a pass admits nothing newer than a request held beyond the bound" {
    try expectLlamaPass(struct {
        fn check(h: *Requests) !void {
            const held = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
            defer held.deinit();
            const newer = try h.newSlot(&.{ 5, 8 });
            defer newer.deinit();
            held.held_sw = @import("../../sdk/util/io_util.zig").Stopwatch.init(h.sch.io);
            held.held_sw.?.started_at.nanoseconds -= 60 * std.time.ns_per_s;
            try h.sch.pending.appendSlice(testing.allocator, &.{ held, newer });
            _ = @import("../../engines/mlx/step.zig").chatPass(&h.sch, .yield);
            try testing.expectEqual(@as(usize, 1), h.sch.pending.items.len);
            try testing.expect(h.sch.pending.items[0] == newer);
            try testing.expect(held.completion_tokens > 0);
        }
    }.check);
}

test "deepseek_v41 served: a request that ends inside a decode tick is charged that tick's decode time" {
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

/// Byte forms for a few of the V4.1 fixture's 96 ids: every character of either answer of `answer_schema` and pieces of
/// several lengths, so any prefix can go on; id 1 is the stop.
fn answerBytes() [96]?[]const u8 {
    var bytes: [96]?[]const u8 = @splat(null);
    for ([_]struct { u32, []const u8 }{ .{ 10, "{\"a\":\"" }, .{ 11, "{" }, .{ 12, "\"a\"" }, .{ 13, ":" }, .{ 14, "\"" }, .{ 15, "yes" }, .{ 16, "no" }, .{ 17, "\"}" }, .{ 18, "}" }, .{ 19, "y" }, .{ 20, "es" }, .{ 21, "a" }, .{ 22, "e" }, .{ 23, "s" }, .{ 24, "n" }, .{ 25, "o" } }) |e| bytes[e[0]] = e[1];
    return bytes;
}

const answer_schema = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"yes\",\"no\"]}},\"required\":[\"a\"],\"additionalProperties\":false}";

/// The json-schema requests `prompts` (max tokens `caps`), each decoding alone or all together; their tokens into
/// `out` (caller frees), and the widest batched group a tick ran.
fn schemaRequests(h: *Requests, m: *metrics_mod.Metrics, prompts: []const []const u32, caps: []const u32, together: bool, out: [][]u32) !u64 {
    const a = testing.allocator;
    const SchemaConstraint = @import("../../sdk/grammar/constraint.zig").SchemaConstraint;
    const bytes = answerBytes();
    var tb = try @import("../../sdk/grammar/token_mask.zig").TokenBytes.init(.init(a), &bytes, 1);
    defer tb.deinit();
    var schema = try std.json.parseFromSlice(std.json.Value, a, answer_schema, .{});
    defer schema.deinit();
    // A reasoning-capable model with thinking off: the protocol starts in the JSON body, so the payload span is armed at
    // token 0 and the response cuts the content by it (the server's `deferWithProtocol`).
    const proto: @import("../../sdk/grammar/protocol.zig").Protocol = .{ .kind = .bare_think, .initial_phase = .json_body };
    var scs: [4]SchemaConstraint = undefined;
    var slots: [4]*RequestSlot = undefined;
    var made: usize = 0;
    defer for (slots[0..made], scs[0..made]) |sl, *sc| {
        sl.deinit();
        sc.deinit();
    };
    var widest: u64 = 0;
    var start: usize = 0;
    while (start < prompts.len) {
        const end = if (together) prompts.len else start + 1;
        for (start..end) |i| {
            try scs[i].initFromValue(a, schema.value, &tb);
            scs[i].deferWithProtocol(&proto);
            slots[i] = RequestSlot.init(a, h.sch.io, h.entry.config.?, .{
                .model = h.entry,
                .prompt_ids = prompts[i],
                .sampling = .{ .temperature = 0, .constraint = &scs[i].constraint },
                .eos_token_ids = &.{1},
                .max_tokens = caps[i],
            }, KVQuantConfig.dense) catch |e| {
                scs[i].deinit();
                return e;
            };
            made = i + 1;
            try testing.expectEqual(.decoding, @import("../../engines/mlx/step.zig").prefillAdmitted(&h.sch, slots[i]));
        }
        for (0..64) |_| {
            if (for (slots[start..end]) |sl| {
                if (!sl.finished) break false;
            } else true) break;
            _ = @import("../../engines/mlx/prefill_interleave.zig").interleaveDecodeTick(&h.sch);
            widest = @max(widest, m.batched_group_size.load());
        }
        for (slots[start..end], start..) |sl, i| {
            try testing.expect(sl.finished and sl.error_code == null);
            // The payload starts at the first token: without it the response cuts the content to nothing.
            const span = sl.constraintPayloadStart() orelse return error.TestExpectedPayloadStart;
            try testing.expectEqual(@as(u32, 0), span.token_index);
            out[i] = try a.dupe(u32, sl.out_buf.items);
        }
        // Finished slots leave the decoding list before they are freed.
        h.sch.decoding.clearRetainingCapacity();
        start = end;
    }
    return widest;
}

test "deepseek_v41 served: json-schema requests decode batched together, each to its schema and token for token as alone" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    var m = metrics_mod.Metrics.init();
    h.sch.metrics = &m;
    h.sch.force_batched = false;
    h.sch.inflight_generated_tokens = .init(0);
    defer h.sch.decoding.deinit(testing.allocator);
    const prompts = [_][]const u32{ &.{ 3, 17, 42, 9, 7, 25, 1, 60 }, &.{ 5, 8, 13, 21, 34, 55, 89, 4 }, &.{ 2, 4, 6, 8, 10, 12, 14, 16 } };
    // The first two stop early, so the last leaves the batch and finishes on the serial step.
    const caps = [_]u32{ 2, 3, 16 };
    var alone: [3][]u32 = undefined;
    _ = try schemaRequests(h, &m, &prompts, &caps, false, &alone);
    defer for (alone) |o| testing.allocator.free(o);
    const grammar_serial = verdict.BatchVerdict.grammar;
    const serial_before = m.decode_serial_total[@backingInt(grammar_serial)].load();
    var together: [3][]u32 = undefined;
    const widest = try schemaRequests(h, &m, &prompts, &caps, true, &together);
    defer for (together) |o| testing.allocator.free(o);
    try testing.expect(widest >= 2);
    try testing.expectEqual(serial_before, m.decode_serial_total[@backingInt(grammar_serial)].load());
    const bytes = answerBytes();
    for (alone, together, caps) |a, t, cap| {
        try testing.expectEqualSlices(u32, a, t);
        if (cap < 16) continue;
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(testing.allocator);
        for (t) |id| try text.appendSlice(testing.allocator, bytes[id].?);
        try testing.expect(std.mem.eql(u8, text.items, "{\"a\":\"yes\"}") or std.mem.eql(u8, text.items, "{\"a\":\"no\"}"));
    }
}

test "deepseek_v41 served: restored state is discarded once when only cold prefill fits" {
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
    var root_buf: [512]u8 = undefined;
    var log_buf: [600]u8 = undefined;
    const root = root_buf[0..try p.tmp.dir.realPath(h.sch.io, &root_buf)];
    try log.openFile(try std.fmt.bufPrint(&log_buf, "{s}/drop.log", .{root}), 0);
    defer log.closeFile();
    const next = try h.prefill(&prompt);
    defer next.deinit();
    const text = try p.tmp.dir.readFileAlloc(testing.io, "drop.log", testing.allocator, .limited(1 << 16));
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "dropped for admission; prefilling 8 tokens cold") != null);
    try testing.expectEqual(@as(u32, 0), next.cached_tokens);
    try testing.expectEqual(@as(usize, prompt.len), next.cache.step);
    // Billing the move is one more ask before the cold one.
    try testing.expect(std.mem.indexOf(u8, text, "took its entry over") == null);
    try testing.expect(Guard.calls <= 8);
    try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.entries.items.len);
    commit_request.commitSlotIfApplicable(&h.sch, next);
    finish_request.releasePluginSlot(next);
    Guard.calls = 0;
    Guard.refuse_cold = true;
    const refused = try h.newSlot(&prompt);
    defer refused.deinit();
    try testing.expectError(error.PrefillDoesNotFit, prefill_request.runPrefill(&h.sch, refused));
    try testing.expect(Guard.calls <= 7);
    try testing.expectEqual(@as(usize, 0), refused.cache.step);
    finish_request.releasePluginSlot(refused);
}

test "deepseek_v41 served: a restore that fits only by taking its entry over is served warm" {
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
    const cold_step = first.cache.step;
    const Guard = struct {
        /// Admits only a warm bill whose rows the slot owns and whose prompt fits the buffers they hold.
        fn fits(_: *const model.ModelConfig, seq: usize, _: u32, _: KVQuantConfig, n: u64, cap: u64, donate: bool, _: bool) bool {
            return n > 0 and donate and seq <= cap;
        }
    };
    const old = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old;
    scheduler.prefill_admission_fits = &Guard.fits;
    const next = try h.prefill(&prompt);
    defer next.deinit();
    try testing.expectEqual(@as(u32, prompt.len - 1), next.cached_tokens);
    try testing.expectEqual(cold_step, next.cache.step);
    // The entry it moved is gone, so its bytes are billed once, to the slot.
    try testing.expectEqual(@as(usize, 0), h.entry.prefix_cache.?.entries.items.len);
    try testing.expectEqual(@as(u64, 0), h.entry.prefix_cache.?.current_kv_bytes);
    commit_request.commitSlotIfApplicable(&h.sch, next);
    finish_request.releasePluginSlot(next);
}

test "deepseek_v41 served: a disk restore refused for admission never takes another request's entry over" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, try fixture.v41Files(arena.allocator(), 7), "");
    defer p.close();
    const h = try Requests.open(p);
    defer h.close();
    try h.attachDisk(p);
    const prompt = diskPrompt();
    _ = try h.seedDisk(&prompt);
    const hc = h.entry.prefix_cache.?;
    // Another conversation of the same length, written to disk and still in RAM.
    var other: [513]u32 = undefined;
    for (&other, 0..) |*id, i| id.* = @intCast(5 + i % 70);
    // Extended by a few rows from a shorter turn, so its buffers hold room past the prompt.
    for ([_][]const u32{ other[0..505], &other }) |turn| {
        const seed = try h.prefill(turn);
        defer seed.deinit();
        commit_request.commitSlotIfApplicable(&h.sch, seed);
        finish_request.releasePluginSlot(seed);
        try h.finishDisk();
    }
    // A RAM restore of it that never commits leaves its restore marker behind.
    const visit = try h.prefill(&other);
    defer visit.deinit();
    try testing.expectEqual(@as(u32, 512), visit.cached_tokens);
    finish_request.releasePluginSlot(visit);
    try testing.expect(hc.restoredModuleCapacity(prefix_cache.ModuleBinding.init(&p.xfm).?, 512) != null);
    const Guard = struct {
        /// Refuses only a shared warm bill, as the reported turn's was.
        fn fits(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, n: u64, _: u64, donate: bool, _: bool) bool {
            return n == 0 or donate;
        }
    };
    const old = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old;
    scheduler.prefill_admission_fits = &Guard.fits;
    var root_buf: [512]u8 = undefined;
    var log_buf: [600]u8 = undefined;
    const root = root_buf[0..try p.tmp.dir.realPath(h.sch.io, &root_buf)];
    try log.openFile(try std.fmt.bufPrint(&log_buf, "{s}/move.log", .{root}), 0);
    defer log.closeFile();
    const next = try h.prefill(&prompt);
    defer next.deinit();
    const text = try p.tmp.dir.readFileAlloc(testing.io, "move.log", testing.allocator, .limited(1 << 16));
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "source=disk") != null);
    try testing.expect(std.mem.indexOf(u8, text, "took its entry over") == null);
    try testing.expectEqual(@as(u32, 0), next.cached_tokens);
    finish_request.releasePluginSlot(next);
}

test "deepseek_v41 served: two models retain separate histories even with a foreign current-cache view" {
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
    // Under a cache variant a request neither resumes the plain state nor leaves one for the plain request after it.
    for ([_]u64{ 0, 0, 77, 0 }, [_]u32{ 0, 7, 0, 0 }) |variant, resumed| {
        const s = try h.newSlot(&prompt);
        defer s.deinit();
        s.cache_variant = variant;
        try prefill_request.runPrefill(&h.sch, s);
        try testing.expectEqual(resumed, s.cached_tokens);
        finish_request.releasePluginSlot(s);
    }
}

test "deepseek_v41 served: image rows from Forward.media splice as the legacy seam splices them, across a chunk boundary" {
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
/// all) on `machine`: each round's tokens, accepted drafts, next token and position equal the legacy shell's (the
/// tape); at least `min_accepted` drafts accepted over the run. Seeded DeepSeek rounds keep the legacy categorical
/// draw chain (`stochasticVerdict` skips the Gumbel-Max kernel for them), so the seeded tapes are the legacy shell's too.
fn expectDspark(comptime P: type, machine: std.Io, files: []const sdk.fixture.File, sampling: SamplingParams, min_accepted: u64, tape: []const u8) !void {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const clock = test_clock.Frozen.init(machine);
    const io = clock.io();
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
    // The tapes' rounds were recorded under the logistic calibration prior.
    if (gen.dspark_pol) |*pol| {
        pol.calib.head = false;
        pol.calib_tail.head = false;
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
    const io = std.Io.Threaded.global_single_threaded.io();
    try expectDspark(@import("plugin.zig"), io, files, .{ .temperature = 0 }, 4, @embedFile("fixtures/dspark-greedy.tape"));
    try expectDspark(@import("plugin.zig"), io, files, .{ .temperature = 0.8, .top_p = 0.95, .seed = 0xd5 }, 4, @embedFile("fixtures/dspark-sampled.tape"));
}

test "deepseek_v41 served: DSpark rounds (greedy, then seeded sampling) equal the legacy shell's" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41DsparkFiles(arena.allocator(), 7);
    const io = std.Io.Threaded.global_single_threaded.io();
    try expectDspark(@import("../deepseek_v41/plugin.zig"), io, files, .{ .temperature = 0 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-greedy.tape"));
    try expectDspark(@import("../deepseek_v41/plugin.zig"), io, files, .{ .temperature = 0.8, .top_p = 0.95, .seed = 4 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-sampled.tape"));
}

test "deepseek_v41 served: DSpark rounds equal the legacy shell's on a machine a thousand times slower" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41DsparkFiles(arena.allocator(), 7);
    const slow = test_clock.Scaled(1000).init(std.Io.Threaded.global_single_threaded.io());
    try expectDspark(@import("../deepseek_v41/plugin.zig"), slow.io(), files, .{ .temperature = 0 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-greedy.tape"));
    try expectDspark(@import("../deepseek_v41/plugin.zig"), slow.io(), files, .{ .temperature = 0.8, .top_p = 0.95, .seed = 4 }, 4, @embedFile("../deepseek_v41/fixtures/dspark-sampled.tape"));
}

test "deepseek_v41 served: a pack that quantized its DSpark heads drafts from them dequantized" {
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

/// Two DSpark slots on one served DeepSeek-V4.1 model, ready for `moduleGroupRound`.
const Group2 = struct {
    p: *Served,
    tok: Tokenizer = undefined,
    slots: [2]Slot = undefined,
    gens: [2]Generator = undefined,
    made: usize = 0,

    fn open(g: *Group2, io: std.Io, files: []const sdk.fixture.File, prompts: []const []const u32) !void {
        std.debug.assert(prompts.len == 2);
        const a = testing.allocator;
        g.tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
        errdefer g.tok.deinit();
        g.p = try Served.open(&@import("../deepseek_v41/plugin.zig").table, files, "");
        errdefer g.p.close();
        const dspark_group = @import("../../engines/mlx/spec/dspark_group.zig");
        try testing.expect(dspark_group.groupable(&g.p.xfm));
        g.made = 0;
        errdefer for (g.slots[0..g.made], g.gens[0..g.made]) |*s, *gen| {
            gen.deinit(a);
            s.kv.deinit();
        };
        for (prompts, &g.slots, &g.gens) |prompt, *s, *gen| {
            try s.init();
            gen.* = Generator.initWithOptions(io, a, &g.p.xfm, &g.tok, prompt, 64, .{ .temperature = 0 }, &.{}, .{ .ctx = s.ctx, .mtp_enabled = true, .skip_lazy_preforward = true, .lookup_prompt = prompt }) catch |e| {
                s.kv.deinit();
                return e;
            };
            g.made += 1;
            try testing.expect(gen.dspark_enabled and gen.dspark_pol.?.calib.head);
        }
    }

    fn close(g: *Group2) void {
        for (g.slots[0..g.made], g.gens[0..g.made]) |*s, *gen| {
            gen.deinit(testing.allocator);
            s.kv.deinit();
        }
        g.p.close();
        g.tok.deinit();
    }

    fn step(g: *Group2) ![2]@import("../../engines/mlx/spec/drafter.zig").DrafterStepResult {
        const dspark_group = @import("../../engines/mlx/spec/dspark_group.zig");
        const ptrs = [_]*Generator{ &g.gens[0], &g.gens[1] };
        const allocs = [_]std.mem.Allocator{ testing.allocator, testing.allocator };
        var res: [2]@import("../../engines/mlx/spec/drafter.zig").DrafterStepResult = undefined;
        try dspark_group.moduleGroupRound(&ptrs, &allocs, &res);
        return res;
    }
};

/// Greedy DSpark group rounds for `prompts` on `machine`, one slot each on one model, until each slot has `out[k].len`
/// tokens. Returns the rounds that verified drafts.
fn groupRounds(machine: std.Io, files: []const sdk.fixture.File, prompts: []const []const u32, out: [][24]u32) !u64 {
    const clock = test_clock.Frozen.init(machine);
    var g: Group2 = undefined;
    try g.open(clock.io(), files, prompts);
    defer g.close();
    var n: [2]usize = .{ 0, 0 };
    while (n[0] < out[0].len or n[1] < out[1].len) {
        const res = try g.step();
        for (res, 0..) |r, k| {
            defer testing.allocator.free(r.tokens);
            for (r.tokens) |t| if (n[k] < out[k].len) {
                out[k][n[k]] = t;
                n[k] += 1;
            };
            try testing.expectEqual(prompts[k].len + g.gens[k].generated_ids.items.len, g.gens[k].ctx.cache.step);
        }
    }
    var drafted: u64 = 0;
    for (g.gens) |gen| {
        try testing.expect(gen.dspark_group_rounds >= 4 and gen.dspark_group_rounds == gen.dspark_attempted);
        drafted += gen.dspark_group_rounds - gen.dspark_stats.rows[1];
    }
    try testing.expect(drafted > 0);
    return drafted;
}

test "deepseek_v41 served: under the group backoff, priced-out drafts teach the group's backoff and leave each slot's own debt" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ds = env.override(.MLX_SERVE_DSV4_DSPARK, "1");
    defer ds.restore();
    var g: Group2 = undefined;
    try g.open(std.Io.Threaded.global_single_threaded.io(), try fixture.v41DsparkFiles(arena.allocator(), 7), &.{ &.{ 3, 17, 42, 9, 7, 25, 1, 60 }, &.{ 5, 8, 13, 21, 34, 55, 89, 4, 6 } });
    defer g.close();
    for (&g.gens) |*gen| {
        gen.dspark_pol.?.calib.seen = @splat(1e6);
        gen.dspark_pol.?.calib.hit = @splat(0);
    }
    for (try g.step()) |r| testing.allocator.free(r.tokens);
    var staged: usize = 0;
    for (g.gens) |gen| {
        if (gen.dspark_copies > 0) continue;
        staged += 1;
        try testing.expect(gen.dspark_pol.?.drafting.owed == 0 and gen.dspark_pol.?.drafting.wall == 0);
    }
    try testing.expect(staged > 0);
    try testing.expect(g.p.xfm.dspark_group_drafting.owed >= 1);
}

test "deepseek_v41 served: a slot's greedy DSpark group rounds emit the same tokens whichever slot shares them" {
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
    const io = std.Io.Threaded.global_single_threaded.io();
    const drafted = try groupRounds(io, files, &.{ &a_ids, &b_ids }, &x);
    _ = try groupRounds(io, files, &.{ &c_ids, &a_ids }, &y);
    try testing.expectEqualSlices(u32, &x[0], &y[1]);
    // On a machine a thousand times slower the same rounds verify drafts.
    const slow = test_clock.Scaled(1000).init(io);
    try testing.expectEqual(drafted, try groupRounds(slow.io(), files, &.{ &a_ids, &b_ids }, &y));
    try testing.expectEqualSlices(u32, &x[0], &y[0]);
}

test "deepseek_v4 served: mlx-community's withdrawn preview pack is refused by the legacy parse and, at load, by name" {
    const preview = @embedFile("fixtures/real/mlx-community_DeepSeek-V4-Flash-4bit.json");
    try @import("../../sdk/testing/expect.zig").expectError(error.UnsupportedDsv4Config, model.parseConfigFromJson(testing.allocator, preview));
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = preview });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try @import("../../sdk/testing/expect.zig").expectError(error.PluginDeclinedNoLegacy, model.parseConfig(io, testing.allocator, dir));
}


test "deepseek_v41 served: a prefill that fails after admission gives its memory promise back" {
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
    const old_numbers = scheduler.globals().prefill_admission_numbers;
    defer scheduler.globals().prefill_admission_numbers = old_numbers;
    const old_fits = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old_fits;
    scheduler.globals().prefill_admission_numbers = &Bill.numbers;
    scheduler.prefill_admission_fits = &Bill.refuse;
    const s = try h.newSlot(&.{ 3, 17, 42, 9, 7, 25, 1, 60 });
    defer s.deinit();
    try testing.expectEqual(.errored, @import("../../engines/mlx/step.zig").prefillAdmitted(&h.sch, s));
    try testing.expectEqual(@as(u64, 0), h.sch.promise_ledger.promised);
    try testing.expectEqual(@as(u64, 0), s.memory_promised);
    finish_request.releasePluginSlot(s);
}

test "deepseek_v41 served: an ablated slot's admission promise carries its write and read tables" {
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
    };
    const old_numbers = scheduler.globals().prefill_admission_numbers;
    defer scheduler.globals().prefill_admission_numbers = old_numbers;
    scheduler.globals().prefill_admission_numbers = &Bill.numbers;
    const pending = @import("../../engines/mlx/admission/pending.zig");
    const s = try h.newSlot(&.{ 3, 17, 42, 9 });
    defer s.deinit();
    const rows: [3 * 64]f32 = @splat(0.125);
    s.ctx.ablation = .{ .direction = &rows, .strength = 1, .key = 5, .rows = 3, .read = &rows };
    try testing.expect(!pending.slotHoldsForMemory(&h.sch, s));
    try testing.expectEqual(@as(u64, (1 << 30) + 2 * 2 * rows.len * @sizeOf(f32)), s.memory_promised);
    pending.releasePromise(&h.sch, s);
}
