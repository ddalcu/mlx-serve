//! Unit and exact-parity tests for `MFlashKvPager` (slab, eviction, rollback, async guards,
//! multi-row verify, and per-model scope isolation).

const std = @import("std");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const env = @import("../../env.zig");
const ops = @import("../../mlx/ops.zig");
const parity = @import("../testing/parity.zig");
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
const mflash_slab = @import("mflash_slab.zig");
const pager_mod = @import("mflash_pager.zig");
const KVCache = @import("cache.zig").KVCache;

const MFlashKvPager = pager_mod.MFlashKvPager;
const BlockGeometry = pager_mod.BlockGeometry;
const PagerStats = pager_mod.PagerStats;
const GatheredKV = pager_mod.GatheredKV;
const LayerKey = pager_mod.LayerKey;
const BlockKey = mflash_planner.BlockKey;
const BLOCK_BYTES = mflash_io.BLOCK_BYTES;
const parseSizeBytes = pager_mod.parseSizeBytes;
const configuredRamBytes = pager_mod.configuredRamBytes;
const globalPager = pager_mod.globalPager;
const globalPagerFor = pager_mod.globalPagerFor;
const releaseGlobalScope = pager_mod.releaseGlobalScope;
const shutdownGlobal = pager_mod.shutdownGlobal;
const attendCompact = pager_mod.attendCompact;
const attendPagedSelection = pager_mod.attendPagedSelection;
const attendPagedSelectionWithFastLut = pager_mod.attendPagedSelectionWithFastLut;
const preparePagedVerify = pager_mod.preparePagedVerify;
const qsaPagedDecode = pager_mod.qsaPagedDecode;
const noteWarmupSync = pager_mod.noteWarmupSync;
const takeWarmupSync = pager_mod.takeWarmupSync;

fn fillDeterministic(rnd: std.Random, out: []f32) void {
    for (out) |*x| {
        x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -32, 32))) / 32.0;
    }
}

fn readF32Host(allocator: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    if (mlx.mlx_array_dtype(arr) == .float32) {
        try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    } else {
        try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    }
    try mlx.check(mlx.mlx_array_eval(c));
    const ptr = mlx.mlx_array_data_float32(c) orelse return error.UnreadableArray;
    return allocator.dupe(f32, ptr[0..mlx.mlx_array_size(c)]);
}


test "MFlashKvPager: Qwen 4 QSA native geometry (H_q=16, H_kv=2, D=256, ratio=4, bf16) exact parity + real NVMe evictions & LRU hits" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64; // 64 blocks = 256 complete tokens
    const tail_len: usize = 3; // incomplete tail -> total kv = 259
    const kv_len: usize = nb_total * ratio + tail_len;
    const kb: usize = 16; // 16 selected blocks = 64 + 3 = 67 attended tokens
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    // Verify exact Qwen 4 QSA 2-page block geometry: 2 * 2 * 4 * 256 * 2 B = 8,192 B = 2 * 4 KiB.
    const geom: BlockGeometry = .{ .h_kv = h_kv, .block_tokens = ratio, .head_dim = d, .v_head_dim = d, .dtype = .bfloat16 };
    try testing.expectEqual(@as(usize, 8192), try geom.totalBytes());
    try testing.expectEqual(@as(u32, 2), try geom.pagesPerBlock());

    // Tight 20-block RAM slab (40 x 4 KiB = 160 KiB) backing 64 blocks across 2 full-attn layers
    // (128 blocks total -> forces real NVMe evictions, cold misses, and LRU reuse!).
    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 40 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x94A0_F1A5);
        const rnd = rng.random();

        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Different active block sets across steps to force evictions and then repeat for LRU hits.
        const step_sets = [_][kb]i32{
            .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
            .{ 0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            // Repeat set 2 on layer 3 after cross-layer eviction: step 3 re-warms, steps 4 & 5 hit 100%!
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
        };

        var max_diff_all: f32 = 0;
        for (step_sets, 0..) |sel, step_idx| {
            const misses_before_step = pager.stats().misses;
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            // Reference: full in-RAM native QSA decode kernel (`sparse_decode.attend`).
            const ref_raw = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref_raw);

            // Paged Qwen 4 QSA decode on layer 3 (with speculative prefetch for layer 7 on steps > 0).
            const got_l3 = (try qsaPagedDecode(
                &pager,
                hist,
                3,
                if (step_idx == 1) 7 else null,
                q_arr,
                k_arr,
                v_arr,
                b_arr,
                @intCast(ratio),
                scale,
                0,
                &spilled_l3,
                &bt,
                s,
            )) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got_l3);

            const ref_f = try readF32Host(a, s, ref_raw);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got_l3);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| {
                const diff = @abs(rv - gv);
                if (diff > max_diff_all) max_diff_all = diff;
                try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
            if (step_idx >= 4) {
                try testing.expectEqual(misses_before_step, pager.stats().misses);
            }

            // Exercise layer 7 on steps 0..2 to increase cross-layer pressure & evictions.
            if (step_idx <= 2) {
                const got_l7 = (try qsaPagedDecode(
                    &pager,
                    hist,
                    7,
                    null,
                    q_arr,
                    k_arr,
                    v_arr,
                    b_arr,
                    @intCast(ratio),
                    scale,
                    0,
                    &spilled_l7,
                    &bt,
                    s,
                )) orelse return error.PagedDecodeDeclined;
                defer _ = mlx.mlx_array_free(got_l7);
                const got7_f = try readF32Host(a, s, got_l7);
                defer a.free(got7_f);
                for (ref_f, got7_f) |rv, gv| try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager qwen4] max_diff={e:.3} hits={d} misses={d} hit_rate={d:.2}% ssd_reads={d} evictions={d} spilled={d}\n", .{
            max_diff_all, st.hits, st.misses, st.hitRate() * 100.0, st.ssd_reads, st.evictions, st.blocks_spilled,
        });
        try testing.expectEqual(@as(f32, 0.0), max_diff_all);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.hits >= 32); // 2 repeated full 16-block hits + sink hits
        try testing.expectEqual(@as(u64, nb_total * 2), st.blocks_spilled);
        pager.invalidateHistory(hist);
    }

    // Confirm backing temp file was unlinked cleanly on deinit.
    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: speculative prefetch turns cold misses into hits and wrong hints stay 100% bit-exact" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 48;
    const kv_len: usize = nb_total * ratio + 2;
    const kb: usize = 8;
    const scale: f32 = 1.0 / 16.0;

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 32 * BLOCK_BYTES, 4); // 16-block RAM slab
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x5BEC_9EEF);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = try pager.allocHistory();
        _ = try pager.spillCompletedBlocks(hist, 7, k_arr, v_arr, ratio, 0, nb_total, 0, false, s);

        // 1. WRONG speculative hint: prefetch blocks [0..7], then native QSA selects [20..27].
        const wrong_hint = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const actual_a = [_]i32{ 20, 21, 22, 23, 24, 25, 26, 27 };
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &wrong_hint));

        const b_a = mlx.mlx_array_new_data(&actual_a, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_a);
        const ref_a = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_a);

        var spilled_l7: u32 = nb_total;
        var bt: u32 = ratio;
        const got_a = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a);

        const ref_af = try readF32Host(a, s, ref_a);
        defer a.free(ref_af);
        const got_af = try readF32Host(a, s, got_a);
        defer a.free(got_af);
        for (ref_af, got_af) |rv, gv| try testing.expectEqual(rv, gv);
        // Wrong hint produced 0 speculative hits.
        try testing.expectEqual(@as(u64, 0), pager.stats().spec_prefetch_hits);

        // 2. ACCURATE speculative hint for cold blocks [32..39]: turns all 8 cold misses into RAM hits!
        const actual_b = [_]i32{ 32, 33, 34, 35, 36, 37, 38, 39 };
        const misses_before = pager.stats().misses;
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &actual_b));

        const b_b = mlx.mlx_array_new_data(&actual_b, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_b);
        const ref_b = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_b);

        const got_b = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_b);

        const ref_bf = try readF32Host(a, s, ref_b);
        defer a.free(ref_bf);
        const got_bf = try readF32Host(a, s, got_b);
        defer a.free(got_bf);
        for (ref_bf, got_bf) |rv, gv| try testing.expectEqual(rv, gv);

        const st = pager.stats();
        try testing.expectEqual(misses_before, st.misses); // 0 demand misses!
        try testing.expectEqual(@as(u64, kb), st.spec_prefetch_hits); // all 8 cold blocks became spec hits!
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: zero-overhead off path allocates no pager and leaves KVCache untouched" {
    pager_mod.setConfiguredRamBytes(0);
    defer pager_mod.setConfiguredRamBytes(null);

    try testing.expectEqual(@as(u64, 0), configuredRamBytes());
    try testing.expect(globalPager() == null);
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("0"));
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("off"));
    try testing.expectEqual(@as(u64, 512 * 1024 * 1024), try parseSizeBytes("512MB"));
    try testing.expectEqual(@as(u64, 2 * 1024 * 1024 * 1024), try parseSizeBytes("2GB"));

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testing.expect(cache.activeMFlashPager() == null);
    try testing.expect(cache.mflash_pager == null);
    try testing.expectEqual(@as(u32, 0), cache.mflash_history_id);
}


test "MFlashKvPager: zero-sync GPU-LUT resident fast path + seamless eviction transition into miss-delta GPU slab" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_l3: usize = 32; // 32 blocks = 128 tokens
    const nb_l7: usize = 32; // 32 blocks -> combined 64 > 48 cap forces evictions!
    const kb: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        // 48-block GPU slab (96 x 4 KiB = 384 KiB): fits layer 3 (32 blocks + incremental decode growth)
        // 100% resident with ZERO evictions, then flips seamlessly when layer 7 + layer 11 overflow 48 blocks!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 96 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x9012_A5F1);
        const rnd = rng.random();

        const max_kv: usize = (nb_l3 + 2) * ratio + 3;
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(k3_buf);
        const v3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(v3_buf);
        const k7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(k7_buf);
        const v7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(v7_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k3_buf);
        fillDeterministic(rnd, v3_buf);
        fillDeterministic(rnd, k7_buf);
        fillDeterministic(rnd, v7_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k3_full = try g.astype(try g.fromSlice(f32, k3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const v3_full = try g.astype(try g.fromSlice(f32, v3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const k7_arr = try g.astype(try g.fromSlice(f32, k7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);
        const v7_arr = try g.astype(try g.fromSlice(f32, v7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Phase 1: Resident Zero-Sync GPU-LUT path across zero tail, non-zero tails, and incremental 1-block spill!
        const resident_lens = [_]c_int{
            @intCast(nb_l3 * ratio), // 128 (tail = 0, bulk hot install)
            @intCast(nb_l3 * ratio + 1), // 129 (tail = 1, 0 spills)
            @intCast(nb_l3 * ratio + 2), // 130 (tail = 2, 0 spills)
            @intCast(nb_l3 * ratio + 3), // 131 (tail = 3, 0 spills)
            @intCast((nb_l3 + 1) * ratio), // 132 (tail = 0, +1 decode block async spill!)
            @intCast((nb_l3 + 1) * ratio + 2), // 134 (tail = 2, 0 spills)
        };
        const sel_resident = [_]i32{ 0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 29, 31 };
        const b_res = mlx.mlx_array_new_data(&sel_resident, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_res);

        for (resident_lens) |cur_len| {
            const k_cur = try g.sliceAxis(k3_full, 2, 0, cur_len);
            const v_cur = try g.sliceAxis(v3_full, 2, 0, cur_len);
            const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref);

            const got = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got);

            const ref_f = try readF32Host(a, s, ref);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        const st_res = pager.stats();
        try testing.expectEqual(@as(u64, resident_lens.len), st_res.gpu_lut_steps);
        try testing.expectEqual(@as(u64, 0), st_res.evictions);
        try testing.expectEqual(@as(u64, 0), st_res.ssd_reads);
        try testing.expectEqual(@as(u64, 0), st_res.misses);

        // Phase 2: Overflow the 48-block GPU slab via layer 7 (32 blocks -> total 65 > 48)
        // forcing real LRU evictions out of layer 3 and verifying seamless flip to miss-delta GPU slab!
        const sel_l7_a = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const sel_l7_b = [_]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
        for ([_][kb]i32{ sel_l7_a, sel_l7_b }) |sel7| {
            const b7 = mlx.mlx_array_new_data(&sel7, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b7);
            const ref7 = (try sparse_decode.attend(s, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref7);
            const got7 = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got7);
            const ref7_f = try readF32Host(a, s, ref7);
            defer a.free(ref7_f);
            const got7_f = try readF32Host(a, s, got7);
            defer a.free(got7_f);
            for (ref7_f, got7_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        // Re-query layer 3 after its cold blocks were evicted by layer 7: must seamlessly refetch
        // ONLY the evicted misses from NVMe into gpu_slab and match bit-for-bit!
        const k3_cur = try g.sliceAxis(k3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const v3_cur = try g.sliceAxis(v3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const ref3_post = (try sparse_decode.attend(s, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref3_post);
        const got3_post = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got3_post);
        const ref3_f = try readF32Host(a, s, ref3_post);
        defer a.free(ref3_f);
        const got3_f = try readF32Host(a, s, got3_post);
        defer a.free(got3_f);
        for (ref3_f, got3_f) |rv, gv| try testing.expectEqual(rv, gv);

        const st_post = pager.stats();
        std.debug.print("[mflash-pager gpu-lut+evict] lut_steps={d} evictions={d} hits={d} misses={d} ssd_reads={d}\n", .{
            st_post.gpu_lut_steps, st_post.evictions, st_post.hits, st_post.misses, st_post.ssd_reads,
        });
        try testing.expect(st_post.evictions > 0);
        try testing.expect(st_post.ssd_reads > 0);
        try testing.expect(st_post.misses > 0);
        try testing.expectEqual(@as(u64, resident_lens.len), st_post.gpu_lut_steps);
        pager.invalidateHistory(hist);
    }

    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: 10-layer lazy decode pipeline under 64MB-ratio pressure (evictions + spec prefetch + async 4-tok spills) matches full attend bit-for-bit" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const n_layers: usize = 10;
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 64; // 64 blocks/layer * 10 = 640 total blocks
    const n_steps: usize = 16; // 4 full ratio cycles (4 decode spills/layer)
    const max_kv: usize = init_nb * ratio + n_steps + 2;
    const kb: usize = 16; // 16 * 10 = 160 active blocks
    const scale: f32 = 1.0 / 16.0;

    // 90-block slab (180 * 4 KiB < 160 active blocks across 10 layers): forces heavy cross-layer
    // evictions, cold speculative prefetch reads (spec_hits > 0), and async 4-tok decode spills!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 180 * BLOCK_BYTES, 8);
        defer pager.deinit();
        pager.decode_spill_batch_tokens = 8; // Exercise both deferred unspilled blocks and batched decode spills across 16 steps

        var rng = std.Random.DefaultPrng.init(0x64BB_1A2E);
        const rnd = rng.random();

        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [n_layers]mlx.mlx_array = undefined;
        var v_full: [n_layers]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..n_layers) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_base = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: [n_layers]u32 = @splat(0);
        var bt: [n_layers]u32 = @splat(0);

        for (0..n_steps) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            var paged_outs: [n_layers]mlx.mlx_array = undefined;
            var ref_outs: [n_layers]mlx.mlx_array = undefined;
            var prev_q_paged = q_base;
            var prev_q_ref = q_base;

            // Run all 10 layers lazily (mimicking live transformer forward pass, NO eval between layers!)
            for (0..n_layers) |l| {
                var sel: [kb]i32 = undefined;
                // Shift 25% of blocks each step so speculative prefetch has both hits and misses!
                const base_off = (step * 4 + l * 7) % (cur_nb - kb);
                for (0..kb) |i| sel[i] = @intCast(base_off + i);
                const b_const = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
                defer _ = mlx.mlx_array_free(b_const);

                // Make b_dep depend lazily on prev_q_paged (just like Qwen4 indexer depends on previous layer!)
                var zero_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(zero_dep);
                var q_sum = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sum);
                var q_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_i32);
                const z_s = mlx.mlx_array_new_int(0);
                defer _ = mlx.mlx_array_free(z_s);
                try mlx.check(mlx.mlx_sum(&q_sum, prev_q_paged, false, s));
                try mlx.check(mlx.mlx_astype(&q_i32, q_sum, .int32, s));
                try mlx.check(mlx.mlx_multiply(&zero_dep, q_i32, z_s, s));
                var b_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b_dep);
                try mlx.check(mlx.mlx_add(&b_dep, b_const, zero_dep, s));

                const k_cur = try g.sliceAxis(k_full[l], 2, 0, cur_len);
                const v_cur = try g.sliceAxis(v_full[l], 2, 0, cur_len);
                ref_outs[l] = (try sparse_decode.attend(s, prev_q_ref, k_cur, v_cur, b_const, @intCast(ratio), scale)) orelse return error.KernelDeclined;
                const next_l: ?u16 = if (l + 1 < n_layers) @intCast(l + 1) else null;
                paged_outs[l] = (try qsaPagedDecode(&pager, hist, @intCast(l), next_l, prev_q_paged, k_cur, v_cur, b_dep, @intCast(ratio), scale, 0, &spilled[l], &bt[l], s)) orelse return error.PagedDecodeDeclined;
                prev_q_paged = paged_outs[l];
                prev_q_ref = ref_outs[l];
            }

            // Evaluate ONLY at the end of the 10-layer token!
            defer for (0..n_layers) |l| {
                _ = mlx.mlx_array_free(paged_outs[l]);
                _ = mlx.mlx_array_free(ref_outs[l]);
            };
            for (0..n_layers) |l| {
                const rf = try readF32Host(a, s, ref_outs[l]);
                defer a.free(rf);
                const pf = try readF32Host(a, s, paged_outs[l]);
                defer a.free(pf);
                for (rf, pf) |rv, pv| {
                    try testing.expectApproxEqAbs(rv, pv, 1e-5);
                }
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager 10L-lazy] hits={d} misses={d} ssd_reads={d} ssd_writes={d} lazy_wb={d} evictions={d} spec_sub={d} spec_hits={d}\n", .{
            st.hits, st.misses, st.ssd_reads, st.ssd_writes, st.lazy_writebacks, st.evictions, st.spec_prefetch_submitted, st.spec_prefetch_hits,
        });
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.lazy_writebacks > 0);
        try testing.expect(st.spec_prefetch_hits > 0);
        try testing.expectEqual(@as(u64, 0), st.fallback_gather_steps);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: deferred hot-block install, residency growth across 64-tok boundary, lazy eviction writeback, and two-tier 256MB-ratio residency" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 32; // 128 tokens
    const grow_tokens: usize = 70; // Crosses DEFAULT_DECODE_SPILL_BATCH_TOKENS (64) -> +16 blocks spilled once!
    const max_kv: usize = init_nb * ratio + grow_tokens;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    // Part 1: 4 layers x 32 init blocks = 128 blocks; 104-block slab (208 pages) mimics 256MB ratio:
    //   - Layers 0 & 1 (64 blocks + decode growth -> ~96 blocks? No, 32*2=64 blocks, leaving 40 slack slots!)
    //   - Layers 2 & 3 (64 blocks) spill cold to NVMe and page inside the 40-slot slack pool!
    //   - Layers 0 & 1 MUST stay `all_resident == true` with ZERO `ssd_writes` during resident growth,
    //     and two-tier LRU must evict Layers 2 & 3's cold slots instead of breaking Layers 0 & 1!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 224 * BLOCK_BYTES, 4); // 112-block slab
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xD3F3_88ED);
        const rnd = rng.random();
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [4]mlx.mlx_array = undefined;
        var v_full: [4]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..4) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: [4]u32 = @splat(0);
        var bt: [4]u32 = @splat(0);

        // Phase A: Grow Layer 0 across 70 decode tokens (0 -> 63 unspilled recent blocks, 64 -> batch spill!).
        // Select BOTH spilled blocks (<32) AND unspilled recent blocks (>=32) every step!
        for (0..grow_tokens) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            var sel: [kb]i32 = undefined;
            for (0..kb - 2) |i| sel[i] = @intCast(i * 2);
            sel[kb - 2] = @intCast(cur_nb - 2);
            sel[kb - 1] = @intCast(cur_nb - 1);
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            const k_cur = try g.sliceAxis(k_full[0], 2, 0, cur_len);
            const v_cur = try g.sliceAxis(v_full[0], 2, 0, cur_len);
            const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref);
            const got = (try attendPagedSelection(&pager, hist, 0, null, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale, 0, &spilled[0], &bt[0], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got);

            const rf = try readF32Host(a, s, ref);
            defer a.free(rf);
            const gf = try readF32Host(a, s, got);
            defer a.free(gf);
            for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);

            // Before crossing 64 new tokens, LUT was built ONCE and ZERO NVMe writes occurred!
            if (step == 60) {
                const st_mid = pager.stats();
                try testing.expectEqual(@as(u64, 1), st_mid.lut_rebuilds);
                try testing.expectEqual(@as(u64, 0), st_mid.ssd_writes);
                try testing.expectEqual(@as(u32, init_nb), spilled[0]);
            }
        }
        const st_a = pager.stats();
        // After crossing 64 new tokens, batch spill fired ONCE (lut_rebuilds == 2), still ZERO NVMe writes!
        try testing.expectEqual(@as(u64, 2), st_a.lut_rebuilds);
        try testing.expectEqual(@as(u64, 0), st_a.ssd_writes);
        try testing.expectEqual(@as(u64, grow_tokens), st_a.gpu_lut_steps);
        try testing.expectEqual(@as(u32, init_nb + 16), spilled[0]);

        // Phase B: Add Layer 1 (32 blocks -> 48+32=80 resident slots out of 112, leaving 32 slack slots)
        // and Layer 2 (48 blocks -> does NOT fit without eviction -> spills cold to NVMe, pages in 32 slack slots).
        // Repeatedly shift Layer 2 across different 16-block windows: two-tier LRU must keep Layers 0 & 1 resident!
        const l1_len: c_int = @intCast(init_nb * ratio + 2);
        const l2_len: c_int = @intCast(48 * ratio + 3);
        const k1 = try g.sliceAxis(k_full[1], 2, 0, l1_len);
        const v1 = try g.sliceAxis(v_full[1], 2, 0, l1_len);
        const k2 = try g.sliceAxis(k_full[2], 2, 0, l2_len);
        const v2 = try g.sliceAxis(v_full[2], 2, 0, l2_len);

        const sel1 = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const b1 = mlx.mlx_array_new_data(&sel1, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b1);
        const g1 = (try attendPagedSelection(&pager, hist, 1, null, q_arr, k1, v1, b1, @intCast(ratio), scale, 0, &spilled[1], &bt[1], s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(g1);

        // Run 8 steps on Layer 2 cycling over 3 disjoint 16-block windows (48 > 32 slack slots -> forces evictions!).
        for (0..8) |step| {
            const off: usize = (step % 3) * 16;
            var sel2: [kb]i32 = undefined;
            for (0..kb) |i| sel2[i] = @intCast(off + i);
            const b2 = mlx.mlx_array_new_data(&sel2, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b2);

            const ref2 = (try sparse_decode.attend(s, q_arr, k2, v2, b2, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref2);
            const got2 = (try attendPagedSelection(&pager, hist, 2, null, q_arr, k2, v2, b2, @intCast(ratio), scale, 0, &spilled[2], &bt[2], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got2);

            const rf2 = try readF32Host(a, s, ref2);
            defer a.free(rf2);
            const gf2 = try readF32Host(a, s, got2);
            defer a.free(gf2);
            for (rf2, gf2) |rv, gv| try testing.expectEqual(rv, gv);
        }
        const st_b = pager.stats();
        // Layers 0 & 1 stayed 100% resident while Layer 2 genuinely paged & evicted against NVMe!
        try testing.expectEqual(@as(u64, 2), st_b.resident_layers);
        try testing.expectEqual(@as(u64, 1), st_b.paged_layers);
        try testing.expect(st_b.evictions > 0);
        try testing.expect(st_b.ssd_reads > 0);
        try testing.expectEqual(@as(u64, 0), st_b.lazy_writebacks);

        // Phase C: Now force heavy pressure (Layer 3 demands 48 hot blocks > 32 slack slots) so dirty
        // resident blocks of Layer 0 ARE evicted -> lazy writeback MUST persist them cleanly to NVMe,
        // and re-attending Layer 0's evicted blocks MUST match full attend bit-for-bit!
        const l3_len: c_int = @intCast(48 * ratio + 1);
        const k3 = try g.sliceAxis(k_full[3], 2, 0, l3_len);
        const v3 = try g.sliceAxis(v_full[3], 2, 0, l3_len);
        // Demand 24 blocks from Layer 3 + 24 blocks from Layer 2 (48 > 32 slack)
        // so two-tier LRU MUST evict dirty resident slots from Layer 0!
        const kb_heavy: usize = 24;
        for (0..2) |w| {
            var sel_w: [kb_heavy]i32 = undefined;
            for (0..kb_heavy) |i| sel_w[i] = @intCast(w * kb_heavy + i);
            const bw = mlx.mlx_array_new_data(&sel_w, &[_]c_int{ 1, 1, kb_heavy }, 3, .int32);
            defer _ = mlx.mlx_array_free(bw);
            const g3 = (try attendPagedSelection(&pager, hist, 3, null, q_arr, k3, v3, bw, @intCast(ratio), scale, 0, &spilled[3], &bt[3], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(g3);
            const g2 = (try attendPagedSelection(&pager, hist, 2, null, q_arr, k2, v2, bw, @intCast(ratio), scale, 0, &spilled[2], &bt[2], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(g2);
        }

        // Re-attend Layer 0's earliest blocks [0..15] (which were NEVER eagerly written to NVMe — ONLY
        // saved via lazy writeback on eviction!) and confirm 0.000e0 bit-exact parity!
        const k0_end = try g.sliceAxis(k_full[0], 2, 0, @intCast(max_kv));
        const v0_end = try g.sliceAxis(v_full[0], 2, 0, @intCast(max_kv));
        const sel0_old = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const b0_old = mlx.mlx_array_new_data(&sel0_old, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b0_old);
        const ref0 = (try sparse_decode.attend(s, q_arr, k0_end, v0_end, b0_old, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref0);
        const got0 = (try attendPagedSelection(&pager, hist, 0, null, q_arr, k0_end, v0_end, b0_old, @intCast(ratio), scale, 0, &spilled[0], &bt[0], s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got0);
        const rf0 = try readF32Host(a, s, ref0);
        defer a.free(rf0);
        const gf0 = try readF32Host(a, s, got0);
        defer a.free(gf0);
        for (rf0, gf0) |rv, gv| try testing.expectEqual(rv, gv);

        const st_c = pager.stats();
        std.debug.print("[mflash-pager deferred+lazy-wb] lut_steps={d} slab_steps={d} lut_rebuilds={d} lazy_wb={d} ssd_writes={d} ssd_reads={d} evictions={d}\n", .{
            st_c.gpu_lut_steps, st_c.direct_slab_steps, st_c.lut_rebuilds, st_c.lazy_writebacks, st_c.ssd_writes, st_c.ssd_reads, st_c.evictions,
        });
        try testing.expect(st_c.lazy_writebacks > 0);
        try testing.expect(st_c.direct_slab_steps > 0);
        try testing.expectEqual(@as(u64, 0), st_c.fallback_gather_steps);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}


test "MFlashKvPager: all-paged 10-layer 200-step changing-picks parity + scan-resistant protected hits + LBA co-location + zero Graph leak" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const n_layers: usize = 4;
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 160; // 160 blocks/layer * 4 = 640 total blocks
    const n_steps: usize = 200;
    const max_kv: usize = init_nb * ratio + n_steps + 2;
    const kb: usize = 48; // 48 * 4 = 192 active blocks > 140-slot slab -> all 4 layers genuinely paged!
    const scale: f32 = 1.0 / 16.0;

    {
        // 140-slot slab (280 * 4 KiB) < 192 active blocks (4 * 48) and < 160 blocks/layer ->
        // zero resident layers, every layer paged, scan-resistant protected tier + LBA co-location engaged!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 280 * BLOCK_BYTES, 8);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x2005_7E95);
        const rnd = rng.random();

        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [n_layers]mlx.mlx_array = undefined;
        var v_full: [n_layers]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..n_layers) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: [n_layers]u32 = @splat(0);
        var bt: [n_layers]u32 = @splat(0);

        for (0..n_steps) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            for (0..n_layers) |l| {
                var sel: [kb]i32 = undefined;
                // First 16 blocks: persistent recurring hot anchors (scattered by 3 for fragmentation!).
                for (0..16) |i| sel[i] = @intCast(i * 3);
                // Next 24 blocks: recurring scattered working set (triggers LBA co-location).
                for (0..24) |i| sel[16 + i] = @intCast(50 + i * 3);
                // Last 8 blocks: changing picks every step across the tail of KV history.
                const dyn_base = 124 + ((step * 3 + l * 5) % (cur_nb - 132));
                for (0..8) |i| sel[40 + i] = @intCast(dyn_base + i);

                const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
                defer _ = mlx.mlx_array_free(b_arr);

                const k_cur = try g.sliceAxis(k_full[l], 2, 0, cur_len);
                const v_cur = try g.sliceAxis(v_full[l], 2, 0, cur_len);
                const next_l: ?u16 = @intCast((l + 1) % n_layers);

                const got = (try qsaPagedDecode(&pager, hist, @intCast(l), next_l, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale, 0, &spilled[l], &bt[l], s)) orelse return error.PagedDecodeDeclined;
                defer _ = mlx.mlx_array_free(got);

                // Verify exact bf16 parity every 10th step and on final steps (full 200-step drift check).
                if (step < 5 or step % 10 == 0 or step >= n_steps - 3) {
                    const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
                    defer _ = mlx.mlx_array_free(ref);
                    const rf = try readF32Host(a, s, ref);
                    defer a.free(rf);
                    const gf = try readF32Host(a, s, got);
                    defer a.free(gf);
                    for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);
                }
            }
        }

        const st = pager.stats();
        try testing.expectEqual(@as(u64, 0), st.resident_layers);
        try testing.expectEqual(@as(u64, n_layers), st.paged_layers);
        try testing.expectEqual(@as(u64, 0), st.gpu_lut_steps);
        try testing.expectEqual(@as(u64, n_steps * n_layers), st.direct_slab_steps);
        try testing.expectEqual(@as(u64, 0), st.fallback_gather_steps);
        try testing.expect(st.misses > 0);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.protected_hits > 0);
        try testing.expect(st.bytes_read > 0);
        try testing.expect(st.bytes_written > 0);
        try testing.expect(st.slab_fetch_bytes > 0);
        try testing.expect(st.coalesced_runs > 0);
        try testing.expect(st.batch_count > 0);
        try testing.expect(st.lba_relocations > 0);
        pager.invalidateHistory(hist);
        // Post-invalidation stats preserve last_paged_layers for /props visibility.
        try testing.expectEqual(@as(u64, n_layers), pager.stats().paged_layers);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: failed NVMe read rolls back planner atomically and leaves previous resident data unchanged" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 48;
    const kv_len: usize = nb_total * ratio + 1;
    const kb: usize = 8;
    const scale: f32 = 1.0 / 16.0;

    {
        // 12-block slab (24 * 4 KiB) < 48 spilled blocks -> forces real evictions on demand miss.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 24 * BLOCK_BYTES, 4);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xFA11_5AFE);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        // Step 1: Warm blocks [0..7] into the 12-slot slab and capture golden output.
        const sel_a = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const b_a = mlx.mlx_array_new_data(&sel_a, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_a);
        const ref_a = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_a);
        const got_a1 = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a1);
        const ref_af = try readF32Host(a, s, ref_a);
        defer a.free(ref_af);
        const got_a1f = try readF32Host(a, s, got_a1);
        defer a.free(got_a1f);
        for (ref_af, got_a1f) |rv, gv| try testing.expectEqual(rv, gv);

        // Step 2: Inject NVMe read failure when demanding cold blocks [24..31] (which would evict [0..3]).
        const sel_b = [_]i32{ 24, 25, 26, 27, 28, 29, 30, 31 };
        const b_b = mlx.mlx_array_new_data(&sel_b, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_b);
        pager.fault_inject_read_failures = 1;
        try testing.expectError(
            error.NvmeReadFailed,
            qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled, &bt, s),
        );

        // Step 3: Verify previously resident blocks [0..7] were NOT corrupted or falsely evicted (0 misses, bit-exact!).
        const misses_before_a2 = pager.stats().misses;
        const got_a2 = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a2);
        const got_a2f = try readF32Host(a, s, got_a2);
        defer a.free(got_a2f);
        for (ref_af, got_a2f) |rv, gv| try testing.expectEqual(rv, gv);
        try testing.expectEqual(misses_before_a2, pager.stats().misses);

        // Step 4: Now retry cold blocks [24..31] without fault injection — must fetch cleanly (NOT false-hit!) and match bit-exact!
        const ref_b = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_b);
        const got_b = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_b);
        const ref_bf = try readF32Host(a, s, ref_b);
        defer a.free(ref_bf);
        const got_bf = try readF32Host(a, s, got_b);
        defer a.free(got_bf);
        for (ref_bf, got_bf) |rv, gv| try testing.expectEqual(rv, gv);

        // Step 5: Verify rewindLayer + invalidateHistory cleanly reset state for a fresh history.
        pager.rewindLayer(hist, 3, 16);
        try testing.expectEqual(@as(u32, 16), pager.spilledBlocks(hist, 3));
        pager.invalidateHistory(hist);
        try testing.expectEqual(@as(u32, 0), pager.spilledBlocks(hist, 3));
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: queued back-to-back async issues never overwrite ready slab slots before GPU attention finishes" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64;
    const kv_len: usize = nb_total * ratio + 3;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    {
        // Tight 16-slot slab (exact 1 wave) forces EVERY wave to reuse ALL 16 slots immediately!
        // Evaluating all 8 queued outputs ONLY at the end proves GPU readers never race with slot overwrites.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 32 * BLOCK_BYTES, 8);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xACED_0001);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        var paged_outs: [8]mlx.mlx_array = undefined;
        var ref_outs: [8]mlx.mlx_array = undefined;
        var built: usize = 0;
        defer for (0..built) |i| {
            _ = mlx.mlx_array_free(paged_outs[i]);
            _ = mlx.mlx_array_free(ref_outs[i]);
        };

        for (0..8) |w| {
            var sel: [kb]i32 = undefined;
            const off = (w * 7) % (nb_total - kb);
            for (0..kb) |i| sel[i] = @intCast(off + i);
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            ref_outs[w] = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            paged_outs[w] = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
            built = w + 1;
        }

        for (0..8) |w| {
            const rf = try readF32Host(a, s, ref_outs[w]);
            defer a.free(rf);
            const gf = try readF32Host(a, s, paged_outs[w]);
            defer a.free(gf);
            for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);
        }
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: preparePagedVerify (S=4) produces exact virtual K/V and remapped ascending blocks under eviction" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64;
    const kv_len: usize = nb_total * ratio + 3; // 259 tokens, p0=255 -> safe_spill_nb=63
    const seq_len: usize = 4;
    const kb: usize = 8;

    {
        // 32-block slab (< 63 spilled blocks) forces NVMe misses and evictions.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 64 * BLOCK_BYTES, 4);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xBEEF_4321);
        const rnd = rng.random();
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        const kv_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(kv_buf);
        fillDeterministic(rnd, kv_buf);
        const k_arr = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        fillDeterministic(rnd, kv_buf);
        const v_arr = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = try pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        // 4 verify rows picking overlapping & distinct blocks spanning spilled (<63) and recent (63).
        const sel = [seq_len * kb]i32{
            0, 2, 5, 10, 20, 30, 40, 62,
            0, 3, 5, 11, 20, 31, 41, 62,
            0, 2, 6, 12, 21, 32, 42, 63,
            1, 2, 6, 13, 22, 33, 43, 63,
        };
        const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, seq_len, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_arr);

        var pv = (try preparePagedVerify(&pager, hist, 3, null, k_arr, v_arr, b_arr, seq_len, @intCast(ratio), 0, &spilled, &bt, s)) orelse return error.PagedVerifyDeclined;
        defer pv.deinit();
        try testing.expectEqual(@as(u32, 63), spilled);

        const k_full_f = try readF32Host(a, s, k_arr);
        defer a.free(k_full_f);
        const v_full_f = try readF32Host(a, s, v_arr);
        defer a.free(v_full_f);
        const k_virt_f = try readF32Host(a, s, pv.k);
        defer a.free(k_virt_f);
        const v_virt_f = try readF32Host(a, s, pv.v);
        defer a.free(v_virt_f);
        const k_virt_len: usize = @intCast(mlx.getShape(pv.k)[2]);

        var bv_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bv_c);
        try mlx.check(mlx.mlx_contiguous(&bv_c, pv.blocks, false, s));
        try mlx.check(mlx.mlx_array_eval(bv_c));
        const bv_ptr = mlx.mlx_array_data_int32(bv_c).?;

        for (0..seq_len) |r| {
            var prev_vb: i32 = -1;
            for (0..kb) |j| {
                const orig_b: usize = @intCast(sel[r * kb + j]);
                const virt_b_i = bv_ptr[r * kb + j];
                try testing.expect(virt_b_i > prev_vb);
                prev_vb = virt_b_i;
                const virt_b: usize = @intCast(virt_b_i);
                for (0..h_kv) |h| {
                    for (0..ratio) |dtok| {
                        const orig_off = (h * kv_len + orig_b * ratio + dtok) * d;
                        const virt_off = (h * k_virt_len + virt_b * ratio + dtok) * d;
                        try testing.expectEqual(k_full_f[orig_off], k_virt_f[virt_off]);
                        try testing.expectEqual(v_full_f[orig_off], v_virt_f[virt_off]);
                    }
                }
            }
            const orig_p = (kv_len - seq_len) + r;
            const virt_p = (k_virt_len - seq_len) + r;
            const orig_tail_start = ((orig_p + 1) / ratio) * ratio;
            const virt_tail_start = ((virt_p + 1) / ratio) * ratio;
            try testing.expectEqual(orig_p + 1 - orig_tail_start, virt_p + 1 - virt_tail_start);
            for (0..(orig_p + 1 - orig_tail_start)) |dtok| {
                for (0..h_kv) |h| {
                    try testing.expectEqual(
                        k_full_f[(h * kv_len + orig_tail_start + dtok) * d],
                        k_virt_f[(h * k_virt_len + virt_tail_start + dtok) * d],
                    );
                }
            }
        }

        const st = pager.stats();
        try testing.expect(st.direct_slab_steps >= 1);
        try testing.expect(st.ssd_reads > 0);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: two concurrent model scopes own isolated slabs, backing files, and warmup flags" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);
    dir_buf[dir_len] = 0;
    const dir_z: [:0]const u8 = dir_buf[0..dir_len :0];

    shutdownGlobal();
    defer shutdownGlobal();
    const ov_dir = env.override(.MLX_SERVE_MFLASH_KV_DIR, dir_z.ptr);
    defer ov_dir.restore();
    const ov_ram = env.override(.MLX_SERVE_MFLASH_KV_RAM, "4MB");
    defer ov_ram.restore();
    pager_mod.setConfiguredRamBytes(null);
    defer pager_mod.setConfiguredRamBytes(null);

    const p_a = globalPagerFor(0x1001) orelse return error.PagerInitFailed;
    const p_b = globalPagerFor(0x2002) orelse return error.PagerInitFailed;
    try testing.expect(p_a != p_b);
    try testing.expectEqual(p_a, globalPagerFor(0x1001).?);
    try testing.expectEqual(p_b, globalPagerFor(0x2002).?);

    // Distinct model geometries (e.g. Qwen4 H_kv=2 D=256 vs Llama H_kv=4 D=128) coexist concurrently!
    const s = mlx.gpuStream();
    const h_a = try p_a.allocHistory();
    const h_b = try p_b.allocHistory();
    try testing.expect(h_a != h_b);
    var k_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_a);
    var v_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_a);
    var k_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_b);
    var v_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_b);
    try mlx.check(mlx.mlx_zeros(&k_a, &[_]c_int{ 1, 2, 64, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v_a, &[_]c_int{ 1, 2, 64, 256 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&k_b, &[_]c_int{ 1, 4, 64, 128 }, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_zeros(&v_b, &[_]c_int{ 1, 4, 64, 128 }, 4, .bfloat16, s));

    try testing.expectEqual(@as(u32, 16), try p_a.spillCompletedBlocks(h_a, 0, k_a, v_a, 4, 0, 16, 0, false, s));
    try testing.expectEqual(@as(u32, 4), try p_b.spillCompletedBlocks(h_b, 0, k_b, v_b, 16, 0, 4, 0, false, s));

    // Per-history warmup-sync flag never collides across two models' histories.
    noteWarmupSync(h_a);
    try testing.expect(!takeWarmupSync(h_b));
    try testing.expect(takeWarmupSync(h_a));
    try testing.expect(!takeWarmupSync(h_a));

    // Releasing scope A unlinks its backing file, leaves scope B intact, and a reload at the same
    // scope address starts with a fresh pager instead of reusing stale state.
    const old_path_a = try testing.allocator.dupe(u8, p_a.backing_path);
    defer testing.allocator.free(old_path_a);
    releaseGlobalScope(0x1001);
    try testing.expectEqual(@as(u32, 4), p_b.spilledBlocks(h_b, 0));
    try testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(testing.io, old_path_a, .{}));
    const p_a2 = globalPagerFor(0x1001) orelse return error.PagerInitFailed;
    try testing.expect(!std.mem.eql(u8, old_path_a, p_a2.backing_path));
}

test "MFlashKvPager: backing files use 0o600 O_EXCL O_NOFOLLOW and refuse empty /tmp fallback" {
    const builtin = @import("builtin");
    try testing.expectError(error.NoPrivateBackingDir, MFlashKvPager.init(testing.allocator, testing.io, "", 1024 * 1024, 1));

    if (builtin.os.tag == .windows) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    var pager = try MFlashKvPager.init(testing.allocator, testing.io, dir, 1024 * 1024, 1);
    defer pager.deinit();

    // Backing file must exist with owner-only 0o600 permissions.
    const st = try std.Io.Dir.statFile(.cwd(), testing.io, pager.backing_path, .{});
    try testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.permissions.toMode())) & 0o777);

    // O_EXCL refuses opening an existing backing file again.
    try testing.expectEqual(@as(c_int, -1), crt.openPrivateExclusive(pager.backing_path.ptr));

    // O_NOFOLLOW refuses a pre-placed symlink.
    const link_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/symlink-trap.bin", .{dir}, 0);
    defer testing.allocator.free(link_path);
    const target_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/target-dummy.bin", .{dir}, 0);
    defer testing.allocator.free(target_path);
    try std.Io.Dir.symLink(.cwd(), testing.io, target_path, link_path, .{});
    try testing.expectEqual(@as(c_int, -1), crt.openPrivateExclusive(link_path.ptr));
    try testing.expectEqual(@as(c_int, -1), crt.openReadWriteNoFollow(link_path.ptr));
}

test "MFlashKvPager: truncated shared history reads updated recent tail instead of stale spilled blocks" {
    if (!parity.mlxDeviceUsable() or mlx.virtualGpu()) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);

    var pager = try MFlashKvPager.init(testing.allocator, testing.io, dir_buf[0..dir_len], 4 * 1024 * 1024, 1);
    defer pager.deinit();
    const s = mlx.gpuStream();
    const hist = try pager.allocHistory();
    // Spill 12 blocks (48 tokens) with distinct Turn-1 values in blocks 8..11 (value = 5.0).
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    var v1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v1);
    try mlx.check(mlx.mlx_full(&k1, &[_]c_int{ 1, 2, 48, 256 }, 4, mlx.mlx_array_new_float(1.0), .bfloat16, s));
    try mlx.check(mlx.mlx_full(&v1, &[_]c_int{ 1, 2, 48, 256 }, 4, mlx.mlx_array_new_float(5.0), .bfloat16, s));
    try testing.expectEqual(@as(u32, 12), try pager.spillCompletedBlocks(hist, 0, k1, v1, 4, 0, 12, 0, false, s));

    // Warm Turn-2 truncates shared history back to 8 spilled blocks (32 tokens) and writes
    // fresh Turn-2 values (value = -3.0) into recent tail covering blocks 8..11.
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_full(&q, &[_]c_int{ 1, 16, 1, 256 }, 4, mlx.mlx_array_new_float(0.1), .bfloat16, s));
    var rk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk);
    var rv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rv);
    try mlx.check(mlx.mlx_full(&rk, &[_]c_int{ 1, 2, 16, 256 }, 4, mlx.mlx_array_new_float(1.0), .bfloat16, s));
    try mlx.check(mlx.mlx_full(&rv, &[_]c_int{ 1, 2, 16, 256 }, 4, mlx.mlx_array_new_float(-3.0), .bfloat16, s));

    // Select ONLY blocks 8..11 (which exist in meta.spilled_blocks=12 from Turn 1, but exceed spilled_now=8).
    const sel = [_]i32{ 8, 9, 10, 11, -1, -1, -1, -1 };
    const geom: BlockGeometry = .{ .h_kv = 2, .block_tokens = 4, .head_dim = 256, .v_head_dim = 256, .dtype = .bfloat16 };
    const out = (try pager.tryAttendDirectSlab(hist, 0, null, q, &sel, 1, 8, 12, 8, geom, rk, rv, 4, 1.0 / @sqrt(256.0), s)) orelse return error.DirectSlabDeclined;
    defer _ = mlx.mlx_array_free(out);
    var out_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const vals = mlx.mlx_array_data_float32(out_f32).?;
    // Must match Turn-2 recent_v (-3.0), never stale Turn-1 spilled slab (+5.0)!
    try testing.expectApproxEqAbs(@as(f32, -3.0), vals[0], 0.05);
}

test "MFlashKvPager: requireUnShedForStockFallback refuses shed cache fallback loudly" {
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try cache.requireUnShedForStockFallback(0);
    cache.entries[0].base = 128;
    cache.entries[0].mflash_spilled_blocks = 32;
    try testing.expectError(error.MFlashShedFallbackUnsupported, cache.requireUnShedForStockFallback(0));
    try cache.requireUnShedForStockFallback(1);
}
