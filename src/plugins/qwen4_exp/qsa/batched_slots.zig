//! Packed multi-slot QSA indexer decode kernels (`msv_qsa_ring_slots`, `msv_qsa_score_slots`):
//! packs decode slots (S=1, D=128, bf16) into single Metal launches for raw-key ring shifts
//! (up to 24 slots) and pure-SIMD block scoring (up to 12 slots, keeping `qsaSelectTopBlocks`
//! on its 8-bit digit kernel and score sheets L2-resident).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const log = @import("../../../sdk/util/log.zig");
const QsaCfgCache = @import("../../../mlx/kernel_cache.zig").QsaCfgCache;
const QSA_RING_ROWS = @import("history.zig").QSA_RING_ROWS;
const attn256MaxDiff = @import("../../../sdk/blocks/attention/attn256.zig").attn256MaxDiff;
const attn256RandBf16 = @import("../../../sdk/blocks/attention/attn256.zig").attn256RandBf16;
const qsaScoreK32tFromPooled = @import("../../../sdk/blocks/attention/sparse_block/score.zig").qsaScoreK32tFromPooled;
const qsaScoreSheetComposed = @import("../../../sdk/blocks/attention/sparse_block/score.zig").qsaScoreSheetComposed;
const qsaSelectTopBlocks = @import("../../../sdk/blocks/attention/sparse_block/select.zig").qsaSelectTopBlocks;
const qsaArraysAllEqual = @import("../../../sdk/testing/parity.zig").qsaArraysAllEqual;

pub const QSA_RING_SLOTS_MAX: usize = 24;
pub const QSA_RING_SLOTS_MAX_S: c_int = 8;
pub const QSA_SCORE_SLOTS_MAX: usize = 12;
pub const QSA_SCORE_SLOTS_MAX_S: c_int = 4;
pub const QSA_SCORE_SLOTS_NSG: c_int = 4;
pub const QSA_SCORE_SLOTS_BPS: c_int = 8;

pub const QSA_RING_SLOTS_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_ring_slots.metal");
pub const QSA_SCORE_SLOTS_SOURCE = kernelSource("plugins/qwen4_exp/kernels/qsa_score_slots.metal");

pub const QSA_RING_SLOTS_INPUTS = [_][*:0]const u8{
    "KNEW",
    "R0",
    "R1",
    "R2",
    "R3",
    "R4_in",
    "R5",
    "R6",
    "R7",
    "R8",
    "R9",
    "R10",
    "R11",
    "R12",
    "R13",
    "R14",
    "R15",
    "R16",
    "R17",
    "R18",
    "R19",
    "R20",
    "R21",
    "R22",
    "R23",
};

pub const QSA_SCORE_SLOTS_INPUTS = [_][*:0]const u8{
    "Q",      "meta",
    "POOL0",  "POOL1",
    "POOL2",  "POOL3",
    "POOL4",  "POOL5",
    "POOL6",  "POOL7",
    "POOL8",  "POOL9",
    "POOL10", "POOL11",
};

pub var qsa_batched_indexer_slots_override: ?bool = null;

pub fn qsaBatchedIndexerSlotsEnabled() bool {
    return qsa_batched_indexer_slots_override orelse true;
}

/// Balanced chunk size for splitting `remaining` slots across `ceil(remaining / max_slots)` launches.
pub fn balancedSlotChunk(remaining: usize, max_slots: usize) usize {
    if (remaining <= max_slots) return remaining;
    const chunks = (remaining + max_slots - 1) / max_slots;
    return (remaining + chunks - 1) / chunks;
}

const Shared = @import("../../../sdk/util/shared.zig").Shared;
const ProbeState = enum { unprobed, ready, failed };
const ProbeStates = struct {
    ring: ProbeState = .unprobed,
    score: ProbeState = .unprobed,
};
pub const probe_shared = Shared(ProbeStates, "qsa_batched_slots_probe", .{}, @This());
var ring_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var score_kernel_cached: ?mlx.mlx_fast_metal_kernel = null;
var ring_logged: bool = false;
var score_logged: bool = false;

const RingCfgKey = [2]c_int;
var ring_cfgs = QsaCfgCache(RingCfgKey, 1){};
const ScoreCfgKey = [3]c_int;
var score_cfgs = QsaCfgCache(ScoreCfgKey, 1){};

fn ringSlotsReady(s: mlx.mlx_stream) bool {
    const st = probe_shared.get();
    switch (st.ring) {
        .ready => return true,
        .failed => return false,
        .unprobed => {},
    }
    const had_err = mlx.errorPending();
    const ok = probeRingSlots(s) catch blk: {
        mlx.dropLatchedErrorUnless(had_err);
        break :blk false;
    };
    st.ring = if (ok) .ready else .failed;
    if (!ok) log.warn("[qsa-ring-slots] probe failed; falling back to per-slot ring append\n", .{});
    return ok;
}

fn probeRingSlots(s: mlx.mlx_stream) !bool {
    const kernel = try getRingSlotsKernel();
    var k_new = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_new);
    try mlx.check(mlx.mlx_zeros(&k_new, &[_]c_int{ 1, 1, 128 }, 3, .bfloat16, s));
    var ring = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ring);
    try mlx.check(mlx.mlx_zeros(&ring, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, 3, .bfloat16, s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", 1));
    var inputs_arr: [1 + QSA_RING_SLOTS_MAX]mlx.mlx_array = undefined;
    inputs_arr[0] = k_new;
    @memset(inputs_arr[1..], ring);
    const in_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kernel, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return false;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    try mlx.check(mlx.mlx_array_eval(out));
    return true;
}

fn scoreSlotsReady(s: mlx.mlx_stream) bool {
    const st = probe_shared.get();
    switch (st.score) {
        .ready => return true,
        .failed => return false,
        .unprobed => {},
    }
    const had_err = mlx.errorPending();
    const ok = probeScoreSlots(s) catch blk: {
        mlx.dropLatchedErrorUnless(had_err);
        break :blk false;
    };
    st.score = if (ok) .ready else .failed;
    if (!ok) log.warn("[qsa-score-slots] probe failed; falling back to per-slot scoring\n", .{});
    return ok;
}

fn probeScoreSlots(s: mlx.mlx_stream) !bool {
    const kernel = try getScoreSlotsKernel();
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_zeros(&q, &[_]c_int{ 1, 4, 1, 128 }, 4, .bfloat16, s));
    var pool = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pool);
    try mlx.check(mlx.mlx_zeros(&pool, &[_]c_int{ 1, 8, 128 }, 3, .bfloat16, s));
    var meta_host: [1 + QSA_SCORE_SLOTS_MAX]i32 = @splat(8);
    const meta = mlx.mlx_array_new_data(&meta_host, &[_]c_int{@intCast(meta_host.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 1, 8 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, QSA_SCORE_SLOTS_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, QSA_SCORE_SLOTS_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", QSA_SCORE_SLOTS_NSG));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BPS", QSA_SCORE_SLOTS_BPS));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SVAL", 1));
    var inputs_arr: [2 + QSA_SCORE_SLOTS_MAX]mlx.mlx_array = undefined;
    inputs_arr[0] = q;
    inputs_arr[1] = meta;
    @memset(inputs_arr[2..], pool);
    const in_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kernel, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return false;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    try mlx.check(mlx.mlx_array_eval(out));
    return true;
}

fn getRingSlotsKernel() !mlx.mlx_fast_metal_kernel {
    if (ring_kernel_cached) |kk| return kk;
    const output_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&QSA_RING_SLOTS_INPUTS, QSA_RING_SLOTS_INPUTS.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_qsa_ring_slots",
        in_vec,
        out_vec,
        QSA_RING_SLOTS_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    ring_kernel_cached = kernel;
    return kernel;
}

fn getScoreSlotsKernel() !mlx.mlx_fast_metal_kernel {
    if (score_kernel_cached) |kk| return kk;
    const output_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&QSA_SCORE_SLOTS_INPUTS, QSA_SCORE_SLOTS_INPUTS.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "msv_qsa_score_slots",
        in_vec,
        out_vec,
        QSA_SCORE_SLOTS_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    score_kernel_cached = kernel;
    return kernel;
}

/// Shift `k` full rings (`rings[0..k]`, each `[1, 32, 128]` bf16) left by `S` (1..8) and append
/// `k_new [k, S, 128]` bf16. Returns `[k, 32, 128]` bf16; null when declined.
pub fn qsaRingAppendSlots(s: mlx.mlx_stream, k_new: mlx.mlx_array, rings: []const mlx.mlx_array) !?mlx.mlx_array {
    if (!qsaBatchedIndexerSlotsEnabled() or !mlx.streamIsGpu(s)) return null;
    if (rings.len == 0 or rings.len > QSA_RING_SLOTS_MAX) return null;
    if (QSA_RING_ROWS != 32) return null;
    if (k_new.ctx == null or mlx.mlx_array_dtype(k_new) != .bfloat16) return null;
    const ksh = mlx.getShape(k_new);
    if (ksh.len != 3 or ksh[0] != @as(c_int, @intCast(rings.len)) or ksh[1] < 1 or ksh[1] > QSA_RING_SLOTS_MAX_S or ksh[1] >= QSA_RING_ROWS or ksh[2] != 128) return null;
    const seq_len = ksh[1];
    for (rings) |r| {
        if (r.ctx == null or mlx.mlx_array_dtype(r) != .bfloat16) return null;
        const rsh = mlx.getShape(r);
        if (rsh.len != 3 or rsh[0] != 1 or rsh[1] != QSA_RING_ROWS or rsh[2] != 128) return null;
    }

    if (!ringSlotsReady(s)) return null;
    const kernel = getRingSlotsKernel() catch return null;
    const k_c: c_int = @intCast(rings.len);
    const cfg_key: RingCfgKey = .{ k_c, seq_len };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = ring_cfgs.get(cfg_key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const o_shape = [_]c_int{ k_c, QSA_RING_ROWS, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, k_c));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", seq_len));
        ring_cfgs.put(cfg_key, .{cfg});
        break :blk .{cfg};
    };

    var inputs_arr: [1 + QSA_RING_SLOTS_MAX]mlx.mlx_array = undefined;
    inputs_arr[0] = k_new;
    for (0..QSA_RING_SLOTS_MAX) |j| {
        inputs_arr[1 + j] = if (j < rings.len) rings[j] else rings[0];
    }
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (!ring_logged) {
        ring_logged = true;
        log.info("[qsa-ring-slots] engaged (slots={d} S={d} ring={d})\n", .{ rings.len, seq_len, QSA_RING_ROWS });
    }
    return out;
}

/// Score `k` slots (`q [k, 4, seq_len, 128]` bf16, `seq_len` in 1..4) against per-slot pooled banks
/// (`pooled[0..k]`, each `[1, nbs[j], 128]` bf16). Returns `[1, k * seq_len, nb_max]` f32 (entries
/// `>= nbs[j]` are unreferenced by `qsaSelectTopBlocks`, which clamps each row at `bounds[r] <= nbs[j]`).
/// Null when declined.
pub fn qsaScoreSlots(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    pooled: []const mlx.mlx_array,
    nbs: []const c_int,
    nb_max: c_int,
    seq_len: c_int,
) !?mlx.mlx_array {
    if (!qsaBatchedIndexerSlotsEnabled() or !mlx.streamIsGpu(s)) return null;
    if (pooled.len == 0 or pooled.len > QSA_SCORE_SLOTS_MAX or pooled.len != nbs.len or nb_max <= 0) return null;
    if (seq_len < 1 or seq_len > QSA_SCORE_SLOTS_MAX_S) return null;
    if (q.ctx == null or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const qsh = mlx.getShape(q);
    if (qsh.len != 4 or qsh[0] != @as(c_int, @intCast(pooled.len)) or qsh[1] != 4 or qsh[2] != seq_len or qsh[3] != 128) return null;
    for (pooled, nbs) |p, nb| {
        if (p.ctx == null or mlx.mlx_array_dtype(p) != .bfloat16 or nb <= 0 or nb > nb_max) return null;
        const psh = mlx.getShape(p);
        if (psh.len != 3 or psh[0] != 1 or psh[1] != nb or psh[2] != 128) return null;
    }

    if (!scoreSlotsReady(s)) return null;
    const kernel = getScoreSlotsKernel() catch return null;
    const k_c: c_int = @intCast(pooled.len);
    const bptg: c_int = QSA_SCORE_SLOTS_NSG * 2 * QSA_SCORE_SLOTS_BPS;
    const ntg: c_int = @divTrunc(nb_max + bptg - 1, bptg);

    var meta_host: [1 + QSA_SCORE_SLOTS_MAX]i32 = undefined;
    meta_host[0] = nb_max;
    for (nbs, 0..) |nb, j| meta_host[1 + j] = nb;
    const meta_arr = mlx.mlx_array_new_data(&meta_host, &[_]c_int{1 + k_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const cfg_key: ScoreCfgKey = .{ k_c, nb_max, seq_len };
    const cfgs: [1]mlx.mlx_fast_metal_kernel_config = score_cfgs.get(cfg_key) orelse blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const o_shape = [_]c_int{ 1, k_c * seq_len, nb_max };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_shape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ntg * QSA_SCORE_SLOTS_NSG * 32, 1, k_c));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, QSA_SCORE_SLOTS_NSG * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", QSA_SCORE_SLOTS_NSG));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BPS", QSA_SCORE_SLOTS_BPS));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SVAL", seq_len));
        score_cfgs.put(cfg_key, .{cfg});
        break :blk .{cfg};
    };

    var inputs_arr: [2 + QSA_SCORE_SLOTS_MAX]mlx.mlx_array = undefined;
    inputs_arr[0] = q;
    inputs_arr[1] = meta_arr;
    for (0..QSA_SCORE_SLOTS_MAX) |j| {
        inputs_arr[2 + j] = if (j < pooled.len) pooled[j] else pooled[0];
    }
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfgs[0], s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (!score_logged) {
        score_logged = true;
        log.info("[qsa-score-slots] engaged (slots={d} S={d} nb_max={d} nsg={d} bps={d})\n", .{ pooled.len, seq_len, nb_max, QSA_SCORE_SLOTS_NSG, QSA_SCORE_SLOTS_BPS });
    }
    return out;
}

// ── tests ──

test "balancedSlotChunk splits evenly within max_slots" {
    try std.testing.expectEqual(@as(usize, 8), balancedSlotChunk(16, 12));
    try std.testing.expectEqual(@as(usize, 12), balancedSlotChunk(12, 12));
    try std.testing.expectEqual(@as(usize, 11), balancedSlotChunk(32, 12));
    try std.testing.expectEqual(@as(usize, 11), balancedSlotChunk(64, 12));
    try std.testing.expectEqual(@as(usize, 5), balancedSlotChunk(5, 12));
}

test "qsaRingAppendSlots matches per-slot slice+concat bit-for-bit across 1..24 slots" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const prev = qsa_batched_indexer_slots_override;
    defer qsa_batched_indexer_slots_override = prev;

    // Kill switch disables both kernels.
    qsa_batched_indexer_slots_override = false;
    var prng = std.Random.DefaultPrng.init(0x51A0_7119);
    const rnd = prng.random();
    const k1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 1, 128 }, s);
    defer _ = mlx.mlx_array_free(k1);
    const r1 = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, s);
    defer _ = mlx.mlx_array_free(r1);
    try t.expect((try qsaRingAppendSlots(s, k1, &[_]mlx.mlx_array{r1})) == null);

    qsa_batched_indexer_slots_override = true;
    const strides3 = [_]c_int{ 1, 1, 1 };
    for ([_]c_int{ 1, 2, 4 }) |seq_len| {
        for ([_]usize{ 1, 5, 12, 24 }) |n_slots| {
            var rings: [QSA_RING_SLOTS_MAX]mlx.mlx_array = undefined;
            var built: usize = 0;
            defer for (rings[0..built]) |r| {
                _ = mlx.mlx_array_free(r);
            };
            for (0..n_slots) |j| {
                rings[j] = try attn256RandBf16(rnd, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, s);
                built = j + 1;
            }
            const k_new = try attn256RandBf16(rnd, &[_]c_int{ @intCast(n_slots), seq_len, 128 }, s);
            defer _ = mlx.mlx_array_free(k_new);
            const packed_out = (try qsaRingAppendSlots(s, k_new, rings[0..n_slots])) orelse return error.RingSlotsDeclined;
            defer _ = mlx.mlx_array_free(packed_out);

            for (0..n_slots) |j| {
                const j_c: c_int = @intCast(j);
                var got = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got);
                try mlx.check(mlx.mlx_slice(&got, packed_out, &[_]c_int{ j_c, 0, 0 }, 3, &[_]c_int{ j_c + 1, QSA_RING_ROWS, 128 }, 3, &strides3, 3, s));

                var old_tail = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(old_tail);
                try mlx.check(mlx.mlx_slice(&old_tail, rings[j], &[_]c_int{ 0, seq_len, 0 }, 3, &[_]c_int{ 1, QSA_RING_ROWS, 128 }, 3, &strides3, 3, s));
                var k_j = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k_j);
                try mlx.check(mlx.mlx_slice(&k_j, k_new, &[_]c_int{ j_c, 0, 0 }, 3, &[_]c_int{ j_c + 1, seq_len, 128 }, 3, &strides3, 3, s));
                const parts = [_]mlx.mlx_array{ old_tail, k_j };
                const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                var want = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(want);
                try mlx.check(mlx.mlx_concatenate_axis(&want, vec, 1, s));

                try t.expectEqual(@as(f32, 0.0), try attn256MaxDiff(got, want, s));
            }
        }
    }
}

test "qsaScoreSlots + qsaSelectTopBlocks matches per-slot composed scores across seeds and shapes" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const prev = qsa_batched_indexer_slots_override;
    defer qsa_batched_indexer_slots_override = prev;
    qsa_batched_indexer_slots_override = true;

    const Case = struct { seed: u64, seq_len: c_int, nbs: []const c_int, nb_max: c_int };
    const cases = [_]Case{
        .{ .seed = 0x51A0_5C02, .seq_len = 1, .nbs = &.{ 520, 613, 700, 577, 640 }, .nb_max = 700 },
        .{ .seed = 0xCAFE_1234, .seq_len = 2, .nbs = &.{ 520, 613, 700, 577, 640 }, .nb_max = 700 },
        .{ .seed = 0xBEEF_9999, .seq_len = 4, .nbs = &.{ 2048, 2500, 3100, 4096 }, .nb_max = 4096 },
    };
    const kb: c_int = 512;
    const strides3 = [_]c_int{ 1, 1, 1 };
    const strides4 = [_]c_int{ 1, 1, 1, 1 };

    for (cases) |tc| {
        var prng = std.Random.DefaultPrng.init(tc.seed);
        const rnd = prng.random();
        const k_slots = tc.nbs.len;
        const sl_u: usize = @intCast(tc.seq_len);

        const q_all = try attn256RandBf16(rnd, &[_]c_int{ @intCast(k_slots), 4, tc.seq_len, 128 }, s);
        defer _ = mlx.mlx_array_free(q_all);
        var pooled: [QSA_SCORE_SLOTS_MAX]mlx.mlx_array = undefined;
        var built: usize = 0;
        defer for (pooled[0..built]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        for (tc.nbs, 0..) |nb, j| {
            pooled[j] = try attn256RandBf16(rnd, &[_]c_int{ 1, nb, 128 }, s);
            built = j + 1;
        }

        const batched_scores = (try qsaScoreSlots(s, q_all, pooled[0..k_slots], tc.nbs, tc.nb_max, tc.seq_len)) orelse return error.ScoreSlotsDeclined;
        defer _ = mlx.mlx_array_free(batched_scores);

        var bounds_host: [QSA_SCORE_SLOTS_MAX * QSA_SCORE_SLOTS_MAX_S]i32 = undefined;
        for (tc.nbs, 0..) |nb, j| {
            for (0..sl_u) |r| bounds_host[j * sl_u + r] = nb - 1;
        }
        const bounds_all = mlx.mlx_array_new_data(&bounds_host, &[_]c_int{@intCast(k_slots * sl_u)}, 1, .int32);
        defer _ = mlx.mlx_array_free(bounds_all);
        const batched_picks = (try qsaSelectTopBlocks(s, batched_scores, bounds_all, kb)) orelse return error.SelectDeclined;
        defer _ = mlx.mlx_array_free(batched_picks);

        for (tc.nbs, 0..) |nb, j| {
            const j_c: c_int = @intCast(j);
            const row0: c_int = @intCast(j * sl_u);
            var q_j = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_j);
            try mlx.check(mlx.mlx_slice(&q_j, q_all, &[_]c_int{ j_c, 0, 0, 0 }, 4, &[_]c_int{ j_c + 1, 4, tc.seq_len, 128 }, 4, &strides4, 4, s));
            const k32t = try qsaScoreK32tFromPooled(s, pooled[j]);
            defer _ = mlx.mlx_array_free(k32t);
            const want_scores = try qsaScoreSheetComposed(s, q_j, k32t);
            defer _ = mlx.mlx_array_free(want_scores);

            var got_scores = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_scores);
            try mlx.check(mlx.mlx_slice(&got_scores, batched_scores, &[_]c_int{ 0, row0, 0 }, 3, &[_]c_int{ 1, row0 + tc.seq_len, nb }, 3, &strides3, 3, s));
            // 4-step butterfly FP32 reduction order differs from sequential matmul by <= 2e-4.
            const diff = try attn256MaxDiff(got_scores, want_scores, s);
            try t.expect(diff < 2e-4);

            const b_one = mlx.mlx_array_new_data(bounds_host[j * sl_u ..].ptr, &[_]c_int{tc.seq_len}, 1, .int32);
            defer _ = mlx.mlx_array_free(b_one);
            const want_picks = (try qsaSelectTopBlocks(s, want_scores, b_one, kb)) orelse return error.SelectDeclined;
            defer _ = mlx.mlx_array_free(want_picks);
            var got_picks = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_picks);
            try mlx.check(mlx.mlx_slice(&got_picks, batched_picks, &[_]c_int{ 0, row0, 0 }, 3, &[_]c_int{ 1, row0 + tc.seq_len, kb }, 3, &strides3, 3, s));
            try t.expect(try qsaArraysAllEqual(got_picks, want_picks, s));
        }
    }
}
