//! CPU and GPU unit tests for `qsa_ssd_offload.zig` (dense packed extents & free-space floor).

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const cache_mod = @import("cache.zig");
const io = @import("qsa_ssd_io.zig");
const offload = @import("qsa_ssd_offload.zig");
const parity = @import("../testing/parity.zig");

const KVCache = cache_mod.KVCache;

test "qsa_ssd_offload (CPU): kv-quant guard, auto cache_mb, free-space floor & startup probe" {
    try offload.validateKvQuantCompat(false, false);
    try offload.validateKvQuantCompat(false, true);
    try offload.validateKvQuantCompat(true, false);
    try testing.expectError(
        error.KvOffloadIncompatibleWithQuant,
        offload.validateKvQuantCompat(true, true),
    );
    try testing.expectEqual(@as(u32, 128), offload.defaultCacheMb(0));
    try testing.expectEqual(@as(u32, 128), offload.defaultCacheMb(8 << 30));
    try testing.expectEqual(@as(u32, 256), offload.defaultCacheMb(16 << 30));
    try testing.expectEqual(@as(u32, 512), offload.defaultCacheMb(32 << 30));
    try testing.expectEqual(@as(u32, 1024), offload.defaultCacheMb(64 << 30));
    try testing.expectEqual(@as(u32, 1024), offload.defaultCacheMb(128 << 30));
    try testing.expectEqual(@as(u32, 8), offload.readCoalesceMaxGap(8 * 1024));
    try testing.expectEqual(@as(u32, 2), offload.readCoalesceMaxGap(32 * 1024));
    try testing.expectEqual(@as(u32, 2), offload.readCoalesceMaxGap(128 * 1024));
    const c: offload.CliConfig = .{};
    try testing.expect(c.effectiveCacheMb() >= 128 and c.effectiveCacheMb() <= 1024);
    try testing.expectEqual(@as(usize, 0), offload.CliConfig.cacheCapacityFor(0, 1024));
    try testing.expectEqual(@as(usize, 1024), offload.CliConfig.cacheCapacityFor(1, 1024));

    // Free-space floor boundary and overflow checks.
    const floor = io.MIN_FREE_DISK_BYTES;
    try testing.expect(!io.freeSpaceSufficient(floor, 1, floor));
    try testing.expect(!io.freeSpaceSufficient(floor - 1, 0, floor));
    try testing.expect(io.freeSpaceSufficient(floor + 65536, 65536, floor));
    try testing.expect(io.freeSpaceSufficient(floor + 131072, 65536, floor));
    try testing.expect(!io.freeSpaceSufficient(std.math.maxInt(u64), std.math.maxInt(u64), floor));
    try testing.expectEqual(@as(?u64, null), io.availDiskBytes(-1));
    try testing.expectEqual(@as(?u64, null), io.fileSizeBytes(-1));

    const saved = offload.cli().*;
    defer offload.cli().* = saved;
    offload.cli().enabled = false;
    try offload.validateStartup();
    if (comptime builtin.os.tag == .windows) {
        try testing.expectError(
            error.SsdOffloadUnsupported,
            offload.probeSpillDir("/nonexistent/qsa_offload_dir"),
        );
    } else {
        try testing.expectError(
            error.SsdOffloadOpenFailed,
            offload.probeSpillDir("/nonexistent/qsa_offload_dir"),
        );
        try offload.probeSpillDir(offload.cli().dir());
        try testing.expect(io.availDiskBytesPath(offload.cli().dir()) != null);
        try testing.expectEqual(
            @as(?u64, null),
            io.availDiskBytesPath("/nonexistent/qsa_offload_dir"),
        );
        const fd = try io.openSpillFile(offload.cli().dir(), &offload.cli().temp_seq);
        defer io.closeFd(fd);
        try testing.expect(io.availDiskBytes(fd) != null);
        try testing.expectEqual(@as(?u64, 0), io.fileSizeBytes(fd));
        offload.cli().enabled = true;
        try offload.validateStartup();
    }
}

fn pushLayer(
    layer: u32,
    ram: ?*KVCache,
    ssd: *KVCache,
    rng: std.Random,
    do_spill: bool,
    s: mlx.mlx_stream,
) !void {
    const k = try parity.testRandWeightBf16(rng, &[_]c_int{ 1, 2, 256, 256 }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try parity.testRandWeightBf16(rng, &[_]c_int{ 1, 2, 256, 256 }, s);
    defer _ = mlx.mlx_array_free(v);
    if (ram) |r| {
        var dv = try r.update(layer, k, v, s, 0);
        dv.deinit();
    }
    var dv_ssd = try ssd.update(layer, k, v, s, 0);
    dv_ssd.deinit();
    if (do_spill) _ = try offload.maybeSpillLayer(ssd, layer, 4, s, null);
}

test "qsa_ssd_offload (GPU): dense multi-layer packing, 3-gen SsdPrefix, 0-ULP parity & flatten" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or
        comptime builtin.os.tag == .windows)
    {
        return error.SkipZigTest;
    }
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const saved = offload.cli().*;
    offload.cli().* = .{ .enabled = true, .tail_window = 128, .spill_min = 64 };
    defer {
        offload.cli().releaseCache();
        offload.cli().* = saved;
    }

    var prng = std.Random.DefaultPrng.init(0x55d0ff10ad);
    var ram = try KVCache.init(ta, 2);
    defer ram.deinit();
    var ssd = try KVCache.init(ta, 2);
    defer ssd.deinit();
    ssd.ssd_offload_enabled = true;

    for (0..3) |gen| {
        try pushLayer(0, &ram, &ssd, prng.random(), true, s);
        try pushLayer(1, &ram, &ssd, prng.random(), true, s);
        // Assert logical file size matches exact dense bytes (<= 2 MiB, never multi-GiB sparse).
        const sz = io.fileSizeBytes(ssd.ssd_offload.?.fd) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(ssd.ssd_offload.?.file_end, sz);
        try testing.expect(sz > 0 and sz <= (2 << 20));

        var snap = try ssd.snapshot();
        defer snap.deinit();
        try testing.expectEqual(@as(u32, @intCast(gen + 1)), snap.ssd_prefix.?.chain_depth);
        if (gen == 0) {
            var trim = try snap.trimmedCopy(192, s);
            defer trim.deinit();
            try testing.expect(trim.ssd_prefix != null);
        }
        if (gen < 2) {
            var child = try KVCache.init(ta, 2);
            child.ssd_offload_enabled = true;
            try child.restore(&snap);
            ssd.deinit();
            ssd = child;
        }
    }

    try testing.expectError(error.SlidingRowsDropped, ssd.truncate(64, s));
    try testing.expectError(
        error.SsdOffloadMissingBlocks,
        ssd.ssd_offload.?.gatherCompact(&ssd.entries[0], 0, .{ .ctx = null }, 4, s),
    );

    const q = try parity.testRandWeightBf16(prng.random(), &[_]c_int{ 1, 16, 1, 256 }, s);
    defer _ = mlx.mlx_array_free(q);
    const blk_ids = [_]i32{ 0, 15, 63, 95, 96, 127, 159, 160, 191 };
    const blk = mlx.mlx_array_new_data(&blk_ids, &[_]c_int{ 1, 1, 9 }, 3, .int32);
    defer _ = mlx.mlx_array_free(blk);
    const qd = @import("../blocks/attention/sparse_block/decode.zig");

    // Verify 0-ULP parity across BOTH densely packed layers (0 & 1) and host-cache hits on pass 1.
    for ([_]u32{ 0, 1 }) |li| {
        var ram_view = try ram.denseView(li, s);
        defer ram_view.deinit();
        const ref_opt = try qd.attend(s, q, ram_view.k, ram_view.v, blk, 4, 1.0 / 16.0);
        const ref = ref_opt orelse return error.AttendDeclined;
        defer _ = mlx.mlx_array_free(ref);

        const saved_fd = ssd.ssd_offload.?.fd;
        const saved_parent = ssd.ssd_offload.?.parent;
        defer {
            ssd.ssd_offload.?.fd = saved_fd;
            ssd.ssd_offload.?.parent = saved_parent;
        }
        for (0..2) |pass| {
            if (pass == 1) {
                ssd.ssd_offload.?.fd = -1;
                ssd.ssd_offload.?.parent = null;
            }
            var cv = try ssd.ssd_offload.?.gatherCompact(&ssd.entries[li], li, blk, 4, s);
            defer cv.deinit();
            const got_opt = try qd.attend(s, q, cv.view.k, cv.view.v, cv.blocks, 4, 1.0 / 16.0);
            const got = got_opt orelse return error.AttendDeclined;
            defer _ = mlx.mlx_array_free(got);
            try testing.expect(try parity.qsaArraysAllEqual(ref, got, s));
        }
    }

    // Verify dense flattening when chain_depth > MAX_PREFIX_CHAIN + duplicate-layer rejection.
    ssd.ssd_offload.?.parent.?.chain_depth = 16;
    try pushLayer(0, &ram, &ssd, prng.random(), false, s);
    try pushLayer(1, &ram, &ssd, prng.random(), false, s);
    try testing.expectError(
        error.SsdOffloadDuplicateLayer,
        offload.spillReadyLayers(&ssd, &.{ 0, 0 }, 4, s, null),
    );
    try testing.expect(try offload.spillReadyLayers(&ssd, &.{ 0, 1 }, 4, s, null));
    var flat_snap = try ssd.snapshot();
    defer flat_snap.deinit();
    try testing.expectEqual(@as(u32, 1), flat_snap.ssd_prefix.?.chain_depth);
    try testing.expect(flat_snap.ssd_prefix.?.parent == null);
    try testing.expectEqual(@as(usize, 2), flat_snap.ssd_prefix.?.extents.len);
    const flat_sz = io.fileSizeBytes(flat_snap.ssd_prefix.?.fd) orelse {
        return error.TestUnexpectedResult;
    };
    try testing.expect(flat_sz > 0 and flat_sz < (4 << 20));

    // Verify restored flattened snapshot matches full-RAM KV at 0-ULP on both layers.
    var post_flat = try KVCache.init(ta, 2);
    defer post_flat.deinit();
    post_flat.ssd_offload_enabled = true;
    try post_flat.restore(&flat_snap);
    for ([_]u32{ 0, 1 }) |li| {
        try pushLayer(li, &ram, &post_flat, prng.random(), false, s);
        var ram_view = try ram.denseView(li, s);
        defer ram_view.deinit();
        const ref = (try qd.attend(s, q, ram_view.k, ram_view.v, blk, 4, 1.0 / 16.0)) orelse {
            return error.AttendDeclined;
        };
        defer _ = mlx.mlx_array_free(ref);
        var cv = try post_flat.ssd_offload.?.gatherCompact(&post_flat.entries[li], li, blk, 4, s);
        defer cv.deinit();
        const got = (try qd.attend(s, q, cv.view.k, cv.view.v, cv.blocks, 4, 1.0 / 16.0)) orelse {
            return error.AttendDeclined;
        };
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(try parity.qsaArraysAllEqual(ref, got, s));
    }

    // Verify `pendingSpillBytes` exact `+1` boundary, multi-layer sum, and non-offload/quant 0.
    {
        var non_off = try KVCache.init(ta, 2);
        defer non_off.deinit();
        try pushLayer(0, null, &non_off, prng.random(), false, s);
        try testing.expectEqual(@as(u64, 0), offload.pendingSpillBytes(&non_off, 4, 1));
        non_off.ssd_offload_enabled = true;
        non_off.config.scheme = .affine;
        try testing.expectEqual(@as(u64, 0), offload.pendingSpillBytes(&non_off, 4, 1));
        non_off.config.scheme = .off;
        try testing.expectEqual(@as(u64, 0), offload.pendingSpillBytes(&non_off, 0, 1));

        // tail_window=128, spill_min=64 => threshold=192 tokens.
        // At 191 resident tokens: +0 -> 0 bytes, +1 -> 16 blocks * 8 KiB = 128 KiB per layer.
        var bnd = try KVCache.init(ta, 2);
        defer bnd.deinit();
        bnd.ssd_offload_enabled = true;
        const sh191 = [_]c_int{ 1, 2, 191, 256 };
        const n191: usize = 2 * 191 * 256;
        const k191 = try ta.alloc(u16, n191);
        defer ta.free(k191);
        @memset(k191, 0);
        for ([_]u32{ 0, 1 }) |li| {
            const ka = mlx.mlx_array_new_data(k191.ptr, &sh191, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(ka);
            const va = mlx.mlx_array_new_data(k191.ptr, &sh191, 4, .bfloat16);
            defer _ = mlx.mlx_array_free(va);
            var vw = try bnd.update(li, ka, va, s, 0);
            vw.deinit();
        }
        try testing.expectEqual(@as(u64, 0), offload.pendingSpillBytes(&bnd, 4, 0));
        const expected_two_layers: u64 = 2 * 16 * (2 * 2 * 4 * 256 * 2);
        try testing.expectEqual(expected_two_layers, offload.pendingSpillBytes(&bnd, 4, 1));

        // Cumulative `batch_spill_reserved` admits slot A while rejecting slot B without
        // mutating slot A (16 MiB slack avoids flakiness from concurrent background disk writes).
        const avail_now = io.availDiskBytesPath(offload.cli().dir()).?;
        const slack: u64 = 16 << 20;
        const tight_floor = if (avail_now > expected_two_layers + slack)
            avail_now - expected_two_layers - slack
        else
            0;
        const slot_b_total = expected_two_layers +| (slack * 4);
        try testing.expect(
            offload.hasSpillDiskRoomWithFloor(&bnd, expected_two_layers, tight_floor),
        );
        try testing.expect(
            !offload.hasSpillDiskRoomWithFloor(&bnd, slot_b_total, tight_floor),
        );
        try testing.expectEqual(@as(usize, 0), bnd.entries[0].base);
        try testing.expectEqual(@as(usize, 191), bnd.entries[0].offset);
    }

    // Verify floor failure aborts loudly BEFORE opening an fd or mutating KV.
    var low_disk = try KVCache.init(ta, 1);
    defer low_disk.deinit();
    low_disk.ssd_offload_enabled = true;
    try pushLayer(0, null, &low_disk, prng.random(), false, s);
    const keys_before = low_disk.entries[0].keys.ctx;
    try testing.expectError(
        error.SsdOffloadLowDiskSpace,
        offload.maybeSpillLayerWithFloor(&low_disk, 0, 4, s, null, std.math.maxInt(u64)),
    );
    try testing.expect(low_disk.ssd_offload == null);
    try testing.expectEqual(@as(usize, 0), low_disk.entries[0].base);
    try testing.expectEqual(@as(usize, 256), low_disk.entries[0].offset);
    try testing.expectEqual(keys_before, low_disk.entries[0].keys.ctx);

    // A non-BF16 layer past the threshold is refused by name, never left to grow in RAM.
    var half = try KVCache.init(ta, 1);
    defer half.deinit();
    half.ssd_offload_enabled = true;
    const sh_half = [_]c_int{ 1, 2, 256, 256 };
    const raw_half = try ta.alloc(u16, 2 * 256 * 256);
    defer ta.free(raw_half);
    @memset(raw_half, 0);
    const kv_half = mlx.mlx_array_new_data(raw_half.ptr, &sh_half, 4, .float16);
    defer _ = mlx.mlx_array_free(kv_half);
    var half_view = try half.update(0, kv_half, kv_half, s, 0);
    half_view.deinit();
    try testing.expect(offload.willSpillLayer(&half, 0, 4));
    try testing.expectError(
        error.SsdOffloadUnsupportedDtype,
        offload.maybeSpillLayer(&half, 0, 4, s, null),
    );

    // Verify empty file (`file_end == 0`) never creates a new SsdPrefix generation or flattens.
    var empty_gen = try KVCache.init(ta, 2);
    defer empty_gen.deinit();
    empty_gen.ssd_offload_enabled = true;
    try empty_gen.restore(&flat_snap);
    const base_parent = empty_gen.ssd_offload.?.parent.?;
    for (0..20) |_| {
        empty_gen.ssd_offload.?.fd = try io.openSpillFile(
            offload.cli().dir(),
            &offload.cli().temp_seq,
        );
        empty_gen.ssd_offload.?.file_end = 0;
        const reused = try empty_gen.ssd_offload.?.createPrefixSnapshot();
        defer reused.release();
        try testing.expectEqual(base_parent, reused);
        try testing.expectEqual(@as(u32, 1), reused.chain_depth);
        try testing.expectEqual(@as(c_int, -1), empty_gen.ssd_offload.?.fd);
    }

    // Verify `truncate(0)` closes spill fd and subsequent spill reopens cleanly.
    try ssd.truncate(0, s);
    try testing.expectEqual(@as(c_int, -1), ssd.ssd_offload.?.fd);
    try pushLayer(0, null, &ssd, prng.random(), true, s);
    try testing.expect(ssd.ssd_offload.?.fd >= 0);
    try testing.expect(ssd.hasSsdLayerSpill(0));
}
