//! The one proof that every path Inkling 2 serves other than main's runs only where its gate (`kernels.takes`) takes
//! it. It sweeps `kernels.Path` (`std.meta.tags`), so a new tag is covered the day it is added. The off-NAX tests run
//! on a GPU without NAX (M1-M4), or on an M5 in a process of their own under the GPU-family fallback, which every NAX
//! check reads:
//!   MLX_SERVE_DIAG=force-gpu-family-fallback=1 zig build test -Dtest-filter="inkling2 nax proof"
//! The on-NAX twins run in a plain process on an M5. The release request needs `INKLING2_DFLASH2_PACK` (the release
//! with its DFlash2 `drafter/`); the accelerator's sites run under the test accelerator (`test_accel.zig`). Out of
//! reach: MLX's own NAX kernels and its TF32 rounding, and speed, which only a real M1-M4 shows.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");
const env = @import("../../env.zig");
const abi = @import("../../abi/plugin.zig");
const conformance = @import("../../sdk/testing/conformance.zig");
const test_cache = @import("../../sdk/testing/cache_ops.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const plugin = @import("plugin.zig");
const kernels = @import("kernels.zig");
const test_loads = @import("test_loads.zig");
const test_accel = @import("test_accel.zig");
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;

const testing = std.testing;
const Path = kernels.Path;
const n_paths = std.meta.tags(Path).len;

/// A GPU without NAX, or an M5 under the forced fallback; an M5 without it skips, naming the switch.
fn offNax() !void {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (device.naxAvailable()) {
        std.debug.print("[inkling2 nax proof] skipped: NAX GPU (set MLX_SERVE_DIAG=force-gpu-family-fallback=1)\n", .{});
        return error.SkipZigTest;
    }
    try testing.expect(!verifyQmmNaxAvailable());
}

/// The paths that served since the last `kernels.resetEngagedAll`, in tag order.
fn engagedPaths(buf: *[n_paths]Path) []const Path {
    var n: usize = 0;
    inline for (comptime std.meta.tags(Path)) |p| if (kernels.wasEngaged(p)) {
        buf[n] = p;
        n += 1;
    };
    return buf[0..n];
}

fn argmaxOf(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |x, i| if (x > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A pack loaded through the plugin's table (its parse, then its load) under the environment the test set.
const Served = struct {
    weights: @import("../../sdk/weights/resident.zig").Resident,
    parsed: abi.Parsed = .{},
    m: *plugin.Loaded,
    s: mlx.mlx_stream,

    fn open(a: std.mem.Allocator, pack_dir: []const u8) !Served {
        const FsPackDir = @import("../../sdk/util/pack_dir.zig").FsPackDir;
        const Resident = @import("../../sdk/weights/resident.zig").Resident;
        const loadWeightsOpt = @import("../../sdk/weights/load.zig").loadWeightsOpt;
        const io = std.Io.Threaded.global_single_threaded.io();
        var fs = try FsPackDir.open(io, pack_dir);
        defer fs.close();
        const pd = fs.packDir();
        const cfg_json = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/config.json", .{pack_dir}), a, .limited(1 << 20));
        var r: Served = .{ .weights = Resident.adopt(try loadWeightsOpt(io, std.heap.c_allocator, pack_dir, .{})), .m = undefined, .s = mlx.mlx_default_gpu_stream_new() };
        const t = &plugin.table;
        if (!t.parse(&pd, .of(cfg_json), .{}, null, false, &r.parsed).isOk()) return error.ParseRefused;
        const src = r.weights.source();
        var why: abi.Verdict = .{};
        const mp = t.load(&.{ .model_dir = .of(pack_dir), .dir = &pd, .parsed = &r.parsed, .stream = .{ .ctx = r.s.ctx }, .weights = &src }, &why) orelse return error.LoadRefused;
        r.m = @ptrCast(@alignCast(mp));
        return r;
    }

    fn close(r: *Served) void {
        _ = mlx.mlx_synchronize(r.s);
        plugin.table.unload(r.m);
        plugin.table.free_parsed(&r.parsed);
        r.weights.deinit();
        _ = mlx.mlx_stream_free(r.s);
    }
};

/// A fresh folder for the first-launch record (`MLX_SERVE_INKLING2_PIPELINES_AT_LOAD`; a test build keeps none unless
/// the variable names one). `close` ends the record and puts the process's back.
const Lever = struct {
    tmp: testing.TmpDir,
    ov: env.Override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD),
    pipes: @TypeOf(kernels.pipes),

    fn open(l: *Lever, a: std.mem.Allocator) !void {
        l.pipes = kernels.pipes;
        l.tmp = testing.tmpDir(.{});
        var buf: [512]u8 = undefined;
        const dir = buf[0..try l.tmp.dir.realPath(testing.io, &buf)];
        l.ov = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, (try a.dupeSentinel(u8, dir, 0)).ptr);
    }

    fn close(l: *Lever) void {
        kernels.pipes.ready();
        kernels.pipes = l.pipes;
        l.ov.restore();
        l.tmp.cleanup();
    }
};

/// The release request every arm serves, on slots from `slot0`: a cold prompt chunk of 2,048 rows with eval points
/// (past `moe_wide_min_rows`), the prompt's last 512 rows behind it in the cache, two draft rounds (two plain steps
/// where no drafter loads), and two slots' batched step. Every logit and drafted token, as bytes.
fn serve(a: std.mem.Allocator, s: *Served, slot0: u32) ![]u8 {
    const m = s.m;
    const t = &plugin.table;
    const n_layers = s.parsed.shell.num_hidden_layers;
    var got: std.ArrayList(u8) = .empty;
    const ids = try a.alloc(u32, 2560);
    for (ids, 0..) |*x, i| x.* = @intCast((i * 7919 + 13) % 50000);
    var cache = try test_cache.TestCache.init(std.heap.c_allocator, n_layers);
    defer cache.deinit();
    var h = [_]abi.Handle{cache.handle()};
    var t1: u32 = 0;
    for ([_][2]u32{ .{ 0, 2048 }, .{ 2048, 2560 } }) |span| {
        var chunk_out: abi.ForwardOut = .{};
        try testing.expect(t.forward(m, &.{ .mode = .prefill, .logits = .last_row, .rows = span[1] - span[0], .tokens = .of(ids[span[0]..span[1]]), .slots = .of(&[_]u32{slot0}), .positions = .of(&[_]u32{span[0]}), .caches = .of(&h), .cache_ops = &test_cache.ops, .eval_every = 2 }, &chunk_out).isOk());
        const lg = try conformance.consumeF32(a, chunk_out.logits);
        try got.appendSlice(a, std.mem.sliceAsBytes(lg));
        t1 = argmaxOf(lg);
    }

    const nd = t.spec.?.native_drafter.?;
    const drafts = m.drafter2 != null or m.drafter != null;
    var pos: u32 = 2560;
    for (0..2) |_| {
        if (!drafts) {
            var step_out: abi.ForwardOut = .{};
            try testing.expect(t.forward(m, &.{ .mode = .decode, .logits = .last_row, .rows = 1, .tokens = .of(&[_]u32{t1}), .slots = .of(&[_]u32{slot0}), .positions = .of(&[_]u32{pos}), .caches = .of(&h), .cache_ops = &test_cache.ops }, &step_out).isOk());
            const lg = try conformance.consumeF32(a, step_out.logits);
            try got.appendSlice(a, std.mem.sliceAsBytes(lg));
            t1 = argmaxOf(lg);
            pos += 1;
            continue;
        }
        var round_out: abi.ForwardOut = .{};
        try testing.expect(nd.verify.?(m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&[_]u32{t1}), .slots = .of(&[_]u32{slot0}), .positions = .of(&[_]u32{pos}), .caches = .of(&h), .cache_ops = &test_cache.ops, .accept_cap = 7 }, &round_out).isOk());
        const rows: usize = round_out.round.n;
        const lg = try conformance.consumeF32(a, round_out.logits);
        const vocab = lg.len / rows;
        var accepted: usize = 0;
        while (accepted + 1 < rows and argmaxOf(lg[accepted * vocab ..][0..vocab]) == round_out.round.tokens[accepted + 1]) accepted += 1;
        try got.appendSlice(a, std.mem.sliceAsBytes(lg));
        try got.appendSlice(a, std.mem.sliceAsBytes(round_out.round.tokens[0..rows]));
        t1 = argmaxOf(lg[accepted * vocab ..][0..vocab]);
        var fin: abi.ForwardOut = .{};
        try testing.expect(nd.finish.?(m, @intCast(accepted), &fin).isOk());
        pos = @intCast(fin.round.position);
    }

    var pair: [2]test_cache.TestCache = undefined;
    var made: usize = 0;
    defer for (pair[0..made]) |*c| c.deinit();
    var handles: [2]abi.Handle = undefined;
    var slots: [2]u32 = undefined;
    var next: [2]u32 = undefined;
    var at: [2]u32 = undefined;
    for (&pair, 0..) |*c, i| {
        c.* = try test_cache.TestCache.init(std.heap.c_allocator, n_layers);
        made = i + 1;
        handles[i] = c.handle();
        slots[i] = slot0 + 1 + @as(u32, @intCast(i));
        const n = 40 + i;
        var prompt_out: abi.ForwardOut = .{};
        try testing.expect(t.forward(m, &.{ .mode = .prefill, .logits = .last_row, .rows = @intCast(n), .tokens = .of(ids[0..n]), .slots = .of(slots[i .. i + 1]), .positions = .of(&[_]u32{0}), .caches = .of(handles[i .. i + 1]), .cache_ops = &test_cache.ops }, &prompt_out).isOk());
        const lg = try conformance.consumeF32(a, prompt_out.logits);
        try got.appendSlice(a, std.mem.sliceAsBytes(lg));
        next[i] = argmaxOf(lg);
        at[i] = @intCast(n);
    }
    var batched_out: abi.ForwardOut = .{};
    try testing.expect(t.forward(m, &.{ .mode = .batched_rows, .logits = .last_row, .rows = 1, .tokens = .of(&next), .slots = .of(&slots), .positions = .of(&at), .caches = .of(&handles), .cache_ops = &test_cache.ops }, &batched_out).isOk());
    if (batched_out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = batched_out.hidden.ctx });
    try got.appendSlice(a, std.mem.sliceAsBytes(try conformance.consumeF32(a, batched_out.logits)));
    return got.items;
}

/// Fails, naming each, when any path served since the last reset.
fn expectNoneEngaged(what: []const u8) !void {
    var buf: [n_paths]Path = undefined;
    const on = engagedPaths(&buf);
    for (on) |p| std.debug.print("[inkling2 nax proof] {s}: {s} engaged\n", .{ what, @tagName(p) });
    try testing.expectEqual(@as(usize, 0), on.len);
}

// Bar: off NAX, the release beside its DFlash2 draft, loaded with a lever folder, serves the request (a cold chunk past
// 1,536 rows with eval points, the rest behind it, draft rounds, a batched step) engaging no `kernels.Path` tag, and the
// bytes of the same request with every tag sent down main's code. Control: the same request with one tag's gate forced
// open (`kernels.test_forced`, the async eval points) is caught by the same sweep.
test "inkling2 nax proof: off NAX a served release request engages no path and serves main's bytes" {
    const pack_dir = std.mem.span(env.get(.INKLING2_DFLASH2_PACK) orelse return error.SkipZigTest);
    try offNax();
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var lever: Lever = undefined;
    try lever.open(a);
    defer lever.close();
    test_loads.drop();
    defer kernels.resetEngagedAll();
    kernels.resetEngagedAll();
    var s = try Served.open(a, pack_dir);
    defer s.close();
    const served = try serve(a, &s, 100);
    try expectNoneEngaged("off NAX, as served");

    const saved = kernels.test_main;
    defer kernels.test_main = saved;
    kernels.test_main = .initFill(true);
    const main = try serve(a, &s, 200);
    kernels.test_main = saved;
    try testing.expectEqualSlices(u8, main, served);

    kernels.resetEngagedAll();
    kernels.test_forced = .prefill_async;
    defer kernels.test_forced = null;
    _ = try serve(a, &s, 300);
    var buf: [n_paths]Path = undefined;
    try testing.expectEqualSlices(Path, &.{.prefill_async}, engagedPaths(&buf));
}

// Bar: on NAX, the same load and request engage every `.nax` tag that applies at the release's shapes
// (`Path.facts().at_release`), so the off-NAX sweep sees each path it holds back; and at the defaults (no
// accelerator) the request writes the bytes of the same request with every tag sent down main's code.
test "inkling2 nax proof: on NAX at the defaults a served release request writes main's bytes" {
    const pack_dir = std.mem.span(env.get(.INKLING2_DFLASH2_PACK) orelse return error.SkipZigTest);
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var lever: Lever = undefined;
    try lever.open(a);
    defer lever.close();
    test_loads.drop();
    defer kernels.resetEngagedAll();
    kernels.resetEngagedAll();
    var s = try Served.open(a, pack_dir);
    defer s.close();
    const served = try serve(a, &s, 100);
    var missed: usize = 0;
    inline for (comptime std.meta.tags(Path)) |p| {
        const f = comptime Path.facts(p);
        if (f.class == .nax and f.at_release and !kernels.wasEngaged(p)) {
            std.debug.print("[inkling2 nax proof] on NAX: {s} did not engage\n", .{@tagName(p)});
            missed += 1;
        }
        if (f.class == .accel and kernels.wasEngaged(p)) {
            std.debug.print("[inkling2 nax proof] on NAX with no accelerator: {s} engaged\n", .{@tagName(p)});
            missed += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), missed);
    const saved = kernels.test_main;
    defer kernels.test_main = saved;
    kernels.test_main = .initFill(true);
    const main = try serve(a, &s, 200);
    kernels.test_main = saved;
    if (!std.mem.eql(u8, main, served)) {
        var off: usize = 0;
        for (main, served) |x, y| off += @intFromBool(x != y);
        std.debug.print("[inkling2 nax proof] on NAX: {d} of {d} bytes differ from main's paths\n", .{ off, main.len });
    }
    try testing.expectEqualSlices(u8, main, served);
}

// Bar: off NAX, the release beside its DFlash2 draft, loaded with an accelerator that serves every site and asks for
// the prompt-tail schedule (`test_accel.zig`), serves the request calling no site and engaging no tag, and the bytes of
// the same request with every tag sent down main's code.
test "inkling2 nax proof: off NAX an accelerator's sites engage no path" {
    const pack_dir = std.mem.span(env.get(.INKLING2_DFLASH2_PACK) orelse return error.SkipZigTest);
    try offNax();
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const use = test_accel.use(true);
    defer use.restore();
    test_loads.drop();
    defer kernels.resetEngagedAll();
    kernels.resetEngagedAll();
    var s = try Served.open(a, pack_dir);
    defer s.close();
    try testing.expect(s.m.accel != null);
    const served = try serve(a, &s, 100);
    try expectNoneEngaged("off NAX, with an accelerator");
    for (std.enums.values(@import("../../abi/accel.zig").Site)) |site| try testing.expectEqual(@as(u32, 0), test_accel.calls.get(site));
    const saved = kernels.test_main;
    defer kernels.test_main = saved;
    kernels.test_main = .initFill(true);
    try testing.expectEqualSlices(u8, try serve(a, &s, 200), served);
}

// Bar: on NAX, with an accelerator that answers the attention read and the message gates with main's own path and
// declines every other site (`test_accel.zig`), the release request calls the sites, engages the two it answered and
// no other site's tag, and writes the bytes it writes with no accelerator: an answer reaches the forward in main's
// place, and a decline serves main's code.
test "inkling2 nax proof: on NAX an accelerator's answers and declines keep main's bytes" {
    const pack_dir = std.mem.span(env.get(.INKLING2_DFLASH2_PACK) orelse return error.SkipZigTest);
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!verifyQmmNaxAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    test_loads.drop();
    defer kernels.resetEngagedAll();
    const plain = blk: {
        var s = try Served.open(a, pack_dir);
        defer s.close();
        break :blk try serve(a, &s, 100);
    };
    kernels.resetEngagedAll();
    const use = test_accel.use(false);
    defer use.restore();
    var s = try Served.open(a, pack_dir);
    defer s.close();
    try testing.expect(s.m.accel != null);
    const accelerated = try serve(a, &s, 100);
    inline for (.{ .attn_read, .gates, .project, .experts }) |site| try testing.expect(test_accel.calls.get(site) > 0);
    try testing.expect(kernels.wasEngaged(.accel_attn_read) and kernels.wasEngaged(.accel_gates));
    inline for (.{ Path.accel_project, Path.accel_experts, Path.accel_dense, Path.accel_markov, Path.accel_prompt_tail }) |p| try testing.expect(!kernels.wasEngaged(p));
    try testing.expectEqualSlices(u8, plain, accelerated);
}

// Bar: off NAX at an M1/M2's GPU generation (13: no drafter loads, `moeWide` stays off), the DFlash2 pair loads no
// drafter, serves the request engaging no tag, and the bytes of the same request with every tag sent down main's code.
test "inkling2 nax proof: off NAX at an M1/M2's generation the request engages no path" {
    const pack_dir = std.mem.span(env.get(.INKLING2_DFLASH2_PACK) orelse return error.SkipZigTest);
    try offNax();
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const saved_gen = device.device_gen_override;
    defer device.device_gen_override = saved_gen;
    device.device_gen_override = .{ .gen = 13, .phone = false };
    test_loads.drop();
    defer kernels.resetEngagedAll();
    kernels.resetEngagedAll();
    var s = try Served.open(a, pack_dir);
    defer s.close();
    try testing.expect(s.m.drafter2 == null and s.m.drafter == null);
    const served = try serve(a, &s, 100);
    try expectNoneEngaged("off NAX at generation 13");
    const saved = kernels.test_main;
    defer kernels.test_main = saved;
    kernels.test_main = .initFill(true);
    try testing.expectEqualSlices(u8, try serve(a, &s, 200), served);
}

/// The tiny looped fixture (`plugin.conformanceFixture`) served through `parseConfig` and `driver.load` on the CPU's
/// stream, which the Transformer owns from the load on.
const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    dir: []u8,
    cfg: model.ModelConfig,
    xfm: Transformer,

    fn open(t: *Tiny) !void {
        const a = testing.allocator;
        t.arena = .init(a);
        errdefer t.arena.deinit();
        const fx = try plugin.conformanceFixture(t.arena.allocator());
        t.tmp = testing.tmpDir(.{});
        errdefer t.tmp.cleanup();
        for (fx.files) |f| try t.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        var buf: [512]u8 = undefined;
        t.dir = try a.dupe(u8, buf[0..try t.tmp.dir.realPath(testing.io, &buf)]);
        errdefer a.free(t.dir);
        t.cfg = try model.parseConfig(testing.io, a, t.dir);
        errdefer t.cfg.deinit(a);
        const st = mlx.mlx_default_cpu_stream_new();
        t.xfm = driver.load(testing.io, a, &t.cfg, t.dir, st) catch |e| {
            _ = mlx.mlx_stream_free(st);
            return e;
        };
    }

    fn close(t: *Tiny) void {
        t.xfm.deinit();
        t.cfg.deinit(testing.allocator);
        testing.allocator.free(t.dir);
        t.tmp.cleanup();
        t.arena.deinit();
    }
};

// Bar: Inkling 2 declares the early pool clear (`Caps.clears_pool_early`), and the engine honours it only on NAX
// (`clearsPoolEarly`): off NAX a prompt chunk's boundary waits, then clears, as main's does.
test "inkling2 nax proof: the engine honours the early pool clear on NAX only" {
    const ov = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, "0");
    defer ov.restore();
    var t: Tiny = undefined;
    try t.open();
    defer t.close();
    try testing.expect(t.xfm.config.plugin.?.parsed.caps.clears_pool_early);
    try testing.expectEqual(verifyQmmNaxAvailable(), t.xfm.clearsPoolEarly());
}

// Bar: with an accelerator that asks for the prompt-tail schedule the engine folds the prompt's tail only on NAX; off
// NAX it runs its chunks and the tail span (main's path).
test "inkling2 nax proof: the engine folds the prompt tail on NAX only" {
    const ov = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, "0");
    defer ov.restore();
    const use = test_accel.use(true);
    defer use.restore();
    var t: Tiny = undefined;
    try t.open();
    defer t.close();
    try testing.expect(t.xfm.config.plugin.?.parsed.caps.folds_prompt_tail);
    try testing.expectEqual(verifyQmmNaxAvailable(), t.xfm.foldsPromptTail());
}
