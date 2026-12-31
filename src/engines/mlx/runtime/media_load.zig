//! Media-gen model load on the inference thread.

const mlx = @import("../../../mlx/ffi.zig");
const gen_mod = @import("../../../host/media_jobs/gen.zig");
const log = @import("../../../sdk/util/log.zig");
const system = @import("../../../sdk/util/system.zig");
const served = @import("../../../host/media_jobs/plugin/served.zig");
const plugin_engine = @import("../../../host/media_jobs/plugin/engine.zig");

const publishHotCacheResidency = scheduler_mod.publishHotCacheResidency;
const Scheduler = @import("../scheduler.zig").Scheduler;
const mediaBill = @import("preflight.zig").mediaBill;
const genLoadResidentBytes = @import("preflight.zig").genLoadResidentBytes;
const tryAvailForLoad = @import("preflight.zig").tryAvailForLoad;
const yieldForLoad = @import("../cache/budget.zig").yieldForLoad;
const memInsufficientForRoom = @import("preflight.zig").memInsufficientForRoom;
const loadRequirementBytes = @import("preflight.zig").loadRequirementBytes;
const makeRoomInRam = @import("load_requests.zig").makeRoomInRam;
const makeRoomOnGpu = @import("load_requests.zig").makeRoomOnGpu;
const scheduler_mod = @import("../scheduler.zig");

/// Media-gen load on the inference thread:
/// build the modality engine (its mlx ops bind to this thread's GPU stream from
/// t0), install it on the entry, move the stub config/tok/chat_config over, and
/// mark ready. The MLX/llama fields stay null; request handlers route
/// through `media_plugin`.
pub fn doLoadGenOnInferenceThread(sch: *Scheduler, params: anytype, modality: gen_mod.Modality) !void {
    log.info("[gen] loading {s} engine: {s}\n", .{ @tagName(modality), params.model_dir });
    const entry = params.entry;

    // The stub config's model_type is a MODALITY static ("AudioVideo" for
    // every video backend — the per-modality-vs-per-backend class), so the
    // per-BACKEND residency estimate must re-peek the dir's actual type,
    // the same authority the engine dispatch itself uses. Caught live:
    // the H3 boot billed the 64.5 GB sum while claiming "staged".
    const bill_peeked = gen_mod.peekModelType(sch.io, sch.allocator, params.model_dir);
    defer if (bill_peeked) |p| sch.allocator.free(p);
    const backend_type = bill_peeked orelse params.config.model_type;
    const peak = gen_mod.estimatePeakResidentBytes(sch.io, params.model_dir, backend_type);
    const page = mlx.weightsPage();
    const bill = mediaBill(peak, if (page) gen_mod.sumSafetensorsAt(sch.io, params.model_dir) else 0, page);
    makeRoomInRam(sch, entry.id, bill.ram);

    // Media preflight, mirroring the MLX path's — a Metal OOM during engine
    // build or the first generation is uncatchable, so refuse up front. The
    // bill is per-BACKEND: a staged-residency model (minimax_h3 frees its text
    // encoder before the DiT loads) is billed its true peak, not the sum of
    // every safetensors in the dir, which refused loads that would have worked.
    if (!scheduler_mod.globals().skip_mem_preflight) {
        const room = tryAvailForLoad(sch.registry, sch.io, bill.ram);
        const avail = room orelse 0;
        const gb = 1024.0 * 1024.0 * 1024.0;
        log.info("[preflight] media peak ~{d:.2} GB (staged residency), available {d:.2} GB\n", .{
            @as(f64, @floatFromInt(peak)) / gb,
            @as(f64, @floatFromInt(avail)) / gb,
        });
        if (memInsufficientForRoom(bill.ram, room)) {
            log.err("Insufficient memory for this media model: needs ~{d:.1} GB free ({d:.1} GB for the model plus headroom for warmup buffers) but only {d:.1} GB is available. Unload the chat model or close other apps and retry; pass --skip-mem-preflight to override.\n", .{
                @as(f64, @floatFromInt(loadRequirementBytes(bill.ram))) / gb,
                @as(f64, @floatFromInt(bill.ram)) / gb,
                @as(f64, @floatFromInt(avail)) / gb,
            });
            return error.InsufficientMemory;
        }
    }
    if (bill.gpu > 0) try fitMediaGpuWorkingSet(sch, entry.id, bill.gpu);

    // Build the engine FIRST. On failure the engine's own errdefer cleans up
    // its partial state, the slot stays null, and the stub config (still owned
    // by the caller, not yet installed below) is freed by the caller's
    // error path — so we must not touch `entry.config` before this succeeds.
    // Every media backend is a plugin: a pack none of them wins (two claim it at one rank) is refused by name.
    const t = served.claimPath(sch.io, params.model_dir) orelse {
        log.err("[gen] no media plugin claims the {s} pack at {s}\n", .{ @tagName(modality), params.model_dir });
        return error.UnsupportedMediaPack;
    };
    const active_before = system.memoryNow().active;
    entry.media_plugin = try plugin_engine.Engine.load(sch.io, sch.allocator, params.model_dir, t, mlx.gpuStream());

    // Install stub CPU state (infallible from here).
    entry.releaseRetainedCpuState();
    entry.config = params.config;
    entry.tokenizer = params.tok;
    entry.chat_config = params.chat_config;
    entry.weights = null;
    entry.transformer = null;
    entry.vision_encoder = null;
    entry.drafter = null;
    entry.dflash = null;
    entry.drafter_block_size = 0;
    entry.drafter_path = "";
    entry.prefix_cache = null;

    const media_peak: u64 = if (bill_peeked != null) peak else 0;
    const on_disk: u64 = if (entry.bytes_on_disk) |b|
        (if (b > 0) b else gen_mod.estimateResidentBytes(sch.io, params.model_dir))
    else
        gen_mod.estimateResidentBytes(sch.io, params.model_dir);
    const bytes_resident = genLoadResidentBytes(media_peak, on_disk);

    sch.registry.mutex.lockUncancelable(sch.io);
    sch.registry.markReadyLocked(entry, bytes_resident);
    sch.registry.mutex.unlock(sch.io);
    sch.registry.noteMediaBytes(sch.io, entry, active_before, system.memoryNow().active);

    sch.current_model = entry;
    sch.xfm = null;
    sch.weights = null;
    sch.vision_encoder = null;
    sch.drafter = null;
    sch.dflash = null;
    publishHotCacheResidency(sch);
    if (scheduler_mod.hot_cache_budget_invalidate) |f| f();
}

fn fitMediaGpuWorkingSet(sch: *Scheduler, keep_id: []const u8, gpu_bill: u64) !void {
    makeRoomOnGpu(sch, keep_id, gpu_bill);
    if (!scheduler_mod.globals().skip_mem_preflight) try checkMediaGpuWorkingSet(sch, gpu_bill);
}

fn checkMediaGpuWorkingSet(sch: *Scheduler, gpu_bill: u64) !void {
    const gb = 1024.0 * 1024.0 * 1024.0;
    const ws = system.deviceWorkingSet();
    var active = system.memoryNow().active;
    if (ws > 0 and gpu_bill > ws -| active) {
        if (sch.registry.releaseMediaSets(sch.io, null) > 0) active = system.memoryNow().active;
        if (gpu_bill > ws -| active and yieldForLoad(sch, active +| gpu_bill -| ws) > 0) active = system.memoryNow().active;
    }
    const gpu_free = ws -| active;
    log.info("[preflight] media working set ~{d:.2} GB on the GPU, {d:.2} GB free\n", .{
        @as(f64, @floatFromInt(gpu_bill)) / gb,
        @as(f64, @floatFromInt(gpu_free)) / gb,
    });
    if (ws > 0 and gpu_bill > gpu_free) {
        log.err("Insufficient GPU memory for this media model: its working set needs ~{d:.1} GB but only {d:.1} GB of GPU memory is free. Unload other models and retry; pass --skip-mem-preflight to override.\n", .{
            @as(f64, @floatFromInt(gpu_bill)) / gb,
            @as(f64, @floatFromInt(gpu_free)) / gb,
        });
        return error.InsufficientMemory;
    }
}

const std = @import("std");
const testing = std.testing;

// Bar: a 3D cold load beside two residents unloads the idle one when the GPU working set is tight, or refuses at 503.
test "3D load gate: a third model beside two GPU residents evicts an idle resident or refuses" {
    if (mlx.cudaAvailable()) return;
    const GiB: u64 = 1 << 30;
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    const saved_skip = scheduler_mod.globals().skip_mem_preflight;
    defer scheduler_mod.globals().skip_mem_preflight = saved_skip;
    scheduler_mod.globals().skip_mem_preflight = false;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "pipeline.json", .data = "{\"name\":\"Trellis2ImageTo3DPipeline\",\"args\":{}}" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];

    // Both residents busy (247 GiB active on a 257 GiB working set, 30 GiB host RAM free) -> refused up front.
    for ([_]u64{ 247 * GiB, 257 * GiB }) |active| {
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        for (t.model) |m| m.refcount.store(1, .release);
        system.memoryOverrides().* = .{
            .device_working_set = 257 * GiB,
            .mlx = .{ .active = active, .pool = 0 },
            .load_available = 30 * GiB,
        };
        const mesh = try t.sch.registry.registerStubWithArch("mesh", dir, null, "trellis2");
        var stub = try gen_mod.buildStubCpuState(testing.allocator, .mesh);
        defer gen_mod.freeStubCpuState(testing.allocator, &stub);
        const params = .{ .entry = mesh, .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config, .model_dir = dir };
        try testing.expectError(error.InsufficientMemory, doLoadGenOnInferenceThread(&t.sch, &params, .mesh));
    }

    // One busy chat resident + one idle 20 GiB image resident -> the 3D load evicts the idle resident and clears preflight.
    const reg_mod = @import("../../../host/registry/registry.zig");
    const saved_unload = reg_mod.generations().last_unload;
    defer reg_mod.generations().last_unload = saved_unload;
    var t: TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    t.model[0].refcount.store(1, .release);
    t.model[1].bytes_resident = 20 * GiB;
    t.model[1].bytes_live = 20 * GiB;
    t.model[1].last_used_ns = 1;
    t.sch.registry.current_resident_bytes = 20 * GiB;
    const FakeMedia = struct {
        var handle: u8 = 0;
        fn unload(_: *anyopaque) callconv(.c) void {
            system.memoryOverrides().mlx.?.active -= 20 * (1 << 30);
        }
        const table: @import("../../../abi/media.zig").MediaTable = .{
            .name = .of("fake"),
            .claims = undefined,
            .required_file = .{},
            .modality = .image,
            .caps = undefined,
            .bill_load = undefined,
            .bill_request = undefined,
            .load = undefined,
            .unload = &unload,
            .step = undefined,
            .encode = undefined,
        };
    };
    const fake_eng = try testing.allocator.create(plugin_engine.Engine);
    var fake_dir = try std.Io.Dir.openDirAbsolute(testing.io, dir, .{});
    fake_eng.* = .{
        .allocator = testing.allocator,
        .io = testing.io,
        .table = &FakeMedia.table,
        .handle = &FakeMedia.handle,
        .dir = fake_dir,
        .fs = .{ .io = testing.io, .root = fake_dir },
        .pack = undefined,
    };
    t.model[1].media_plugin = fake_eng;
    errdefer if (t.model[1].media_plugin != null) {
        fake_dir.close(testing.io);
        testing.allocator.destroy(fake_eng);
        t.model[1].media_plugin = null;
    };
    system.memoryOverrides().* = .{
        .device_working_set = 257 * GiB,
        .mlx = .{ .active = 247 * GiB, .pool = 0 },
        .load_available = 30 * GiB,
    };
    const mesh = try t.sch.registry.registerStubWithArch("mesh", dir, null, "trellis2");
    var stub = try gen_mod.buildStubCpuState(testing.allocator, .mesh);
    defer gen_mod.freeStubCpuState(testing.allocator, &stub);
    const params = .{ .entry = mesh, .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config, .model_dir = dir };
    try testing.expectError(error.MediaPluginLoadFailed, doLoadGenOnInferenceThread(&t.sch, &params, .mesh));
    try testing.expectEqual(reg_mod.LoadState.unloaded, t.model[1].state);
    try testing.expectEqual(reg_mod.LoadState.ready, t.model[0].state);
}

// Bar: the GPU working-set preflight refuses when 0 GPU headroom remains and honors forced ceilings.
test "3D load gate: media GPU working-set check refuses at zero free headroom and honors forced ceilings" {
    const GiB: u64 = 1 << 30;
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    var t: TwoModels = .{};
    try t.init(0);
    defer t.deinit();

    // 0 bytes free on a 24 GiB working set must refuse, not wave through on `gpu_free == 0`.
    system.memoryOverrides().* = .{
        .device_working_set = 24 * GiB,
        .mlx = .{ .active = 24 * GiB, .pool = 0 },
    };
    try testing.expectError(error.InsufficientMemory, checkMediaGpuWorkingSet(&t.sch, 6 * GiB));

    // A forced 20 GiB ceiling on a 24 GiB GPU leaves 4 GiB beside 16 GiB active -> 6 GiB bill refused.
    system.memoryOverrides().* = .{
        .static_ceiling = 20 * GiB,
        .device_working_set = 24 * GiB,
        .mlx = .{ .active = 16 * GiB, .pool = 0 },
    };
    try testing.expectError(error.InsufficientMemory, checkMediaGpuWorkingSet(&t.sch, 6 * GiB));

    // 18 GiB active under a 24 GiB working set leaves 6 GiB -> 6 GiB bill fits; unknown working set (0) never blocks.
    system.memoryOverrides().* = .{
        .device_working_set = 24 * GiB,
        .mlx = .{ .active = 18 * GiB, .pool = 0 },
    };
    try checkMediaGpuWorkingSet(&t.sch, 6 * GiB);
    system.memoryOverrides().* = .{
        .device_working_set = 0,
        .mlx = .{ .active = 18 * GiB, .pool = 0 },
    };
    try checkMediaGpuWorkingSet(&t.sch, 6 * GiB);
}

// Bar: discrete-GPU media preflight unloads idle GPU residents to fit bill.gpu even when host RAM is ample.
test "3D load gate: media GPU working-set preflight evicts idle GPU residents before refusing" {
    const GiB: u64 = 1 << 30;
    const TwoModels = @import("../cache/budget.zig").TwoModels;
    const reg_mod = @import("../../../host/registry/registry.zig");
    const saved_skip = scheduler_mod.globals().skip_mem_preflight;
    defer scheduler_mod.globals().skip_mem_preflight = saved_skip;
    scheduler_mod.globals().skip_mem_preflight = false;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];

    // An idle 18 GiB GPU resident is unloaded to fit the 8 GiB GPU working set on a 24 GiB discrete GPU, even when host RAM has 80 GiB free.
    {
        const saved_unload = reg_mod.generations().last_unload;
        defer reg_mod.generations().last_unload = saved_unload;
        var t: TwoModels = .{};
        try t.init(0);
        defer t.deinit();
        t.model[0].refcount.store(1, .release);
        t.model[1].bytes_resident = 18 * GiB;
        t.model[1].bytes_live = 18 * GiB;
        t.model[1].last_used_ns = 1;
        t.sch.registry.current_resident_bytes = 18 * GiB;
        const FakeMedia = struct {
            var handle: u8 = 0;
            fn unload(_: *anyopaque) callconv(.c) void {
                system.memoryOverrides().mlx.?.active -= 18 * (1 << 30);
            }
            const table: @import("../../../abi/media.zig").MediaTable = .{
                .name = .of("fake"),
                .claims = undefined,
                .required_file = .{},
                .modality = .image,
                .caps = undefined,
                .bill_load = undefined,
                .bill_request = undefined,
                .load = undefined,
                .unload = &unload,
                .step = undefined,
                .encode = undefined,
            };
        };
        const fake_eng = try testing.allocator.create(plugin_engine.Engine);
        var fake_dir = try std.Io.Dir.openDirAbsolute(testing.io, dir, .{});
        fake_eng.* = .{
            .allocator = testing.allocator,
            .io = testing.io,
            .table = &FakeMedia.table,
            .handle = &FakeMedia.handle,
            .dir = fake_dir,
            .fs = .{ .io = testing.io, .root = fake_dir },
            .pack = undefined,
        };
        t.model[1].media_plugin = fake_eng;
        errdefer if (t.model[1].media_plugin != null) {
            fake_dir.close(testing.io);
            testing.allocator.destroy(fake_eng);
            t.model[1].media_plugin = null;
        };
        system.memoryOverrides().* = .{
            .device_working_set = 24 * GiB,
            .mlx = .{ .active = 18 * GiB, .pool = 0 },
            .load_available = 80 * GiB,
        };
        try fitMediaGpuWorkingSet(&t.sch, "music", 8 * GiB);
        try testing.expectEqual(reg_mod.LoadState.unloaded, t.model[1].state);
    }
}
