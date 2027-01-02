//! qwen4_exp's memory terms: the QSA indexer's per-slot ring, per-token history and score bank, the prefill's QSA
//! transient, the batched tick's effective KV and the SSM checkpoint, each the engine's own arithmetic.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const gather_mod = @import("qsa/gather.zig");
const score_mod = @import("../../sdk/blocks/attention/sparse_block/score.zig");
const attn256 = @import("../../sdk/blocks/attention/attn256.zig");
const model_mod = @import("../../sdk/config/model.zig");
const directRows = @import("../../sdk/quant/oqh/codes.zig").directRows;
const device = @import("../../mlx/device.zig");
const qconfig = @import("config.zig");
const toModelConfig = @import("model_config.zig").toModelConfig;

const bills = @import("../../engines/mlx/admission/bills.zig");
const prefillTransientReserve = bills.prefillTransientReserve;
const resolvePrefillChunk = @import("../../engines/mlx/admission/prefill_chunk.zig").resolvePrefillChunk;
const verify_qmm_nax = @import("../../sdk/blocks/linear/verify_qmm_nax.zig");

/// Bytes per (query, key) the QSA prefill holds for ONE live layer past the
/// indexer budget: the `[S, kv]` bool mask, its additive copy for the sdpa
/// arm, and the f32 indexer scores over kv/4 blocks (4 bytes/block = 1/key).
const QSA_MASK_BYTES_PER_KEY: u64 = 4;

/// qwen4_exp sparse attention materializes a `[S, kv]` mask per layer that
/// no envelope term models: 4096 x 25k keys = 410 MB, and a tight box met it
/// as a Metal OOM at 25k+. Zero for every arch without an indexer. The sizer
/// bills it at kv = chunk (no prompt yet); the admission guard at the real
/// prompt length.
pub fn qsaMaskBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) u64 {
    if (config.indexer_budget == 0) return 0;
    // Prefill widths gather by block index (row-chunked score sheet, no
    // [S, kv] mask); decode/verify widths still build the dense mask.
    if (fwd >= attn256.FUSED256_MIN_Q_LEN and gather_mod.qsaGatherEnabled()) {
        const gqa: c_int = if (config.num_key_value_heads > 0) @intCast(@divTrunc(config.num_attention_heads, config.num_key_value_heads)) else 0;
        return score_mod.qsaPrefillTransientBytes(config.indexer_n_heads, fwd, kv, config.indexer_compress_ratio, config.indexer_head_dim) +
            gather_mod.qsaNaxRangeTransientBytes(fwd, kv, config.num_attention_heads, gqa);
    }
    return QSA_MASK_BYTES_PER_KEY * fwd * kv * 5 / 4;
}

/// One layer's oQh experts (gate, up, down) written out in f16, as a pass of `fwd` rows past their codes' own reach has
/// them; the layers before it are released by then.
pub fn oqhMatrixBytes(config: *const model_mod.ModelConfig, fwd: u64) u64 {
    const experts: u64 = config.num_experts;
    const written = 3 * experts * config.moe_intermediate_size * config.hidden_size * 2;
    if (config.oqh == 0 or fwd * config.num_experts_per_tok <= directRows(config.oqh, written, device.device().nax) * experts) return 0;
    return written;
}

/// Layers between a prefill's evals: every one where oQh experts are written out, or the next layers' matrices are
/// allocated before the first ones are free.
pub fn evalCadence(config: *const model_mod.ModelConfig, fwd: u64, other: u32) u32 {
    return if (oqhMatrixBytes(config, fwd) > 0) 1 else other;
}

/// The QSA and oQh transients a prefill chunk of `fwd` rows adds beside the dense terms, at `kv` keys.
pub fn chunkBytes(config: *const model_mod.ModelConfig, fwd: u64, kv: u64) u64 {
    return qsaMaskBytes(config, fwd, kv) + oqhMatrixBytes(config, fwd);
}

/// The engine's config of a parsed pack (no folder: nothing allocated).
fn engineConfig(p: *const abi.Parsed) model_mod.ModelConfig {
    return toModelConfig(std.heap.c_allocator, qconfig.of(p), null) catch unreachable;
}

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const cfg = engineConfig(p);
    out.* = .{
        .fixed_slot_bytes = cfg.qsaRingBytes(),
        .state_per_token = bills.statePerTokenBilled(&cfg),
        .ssm_checkpoint = cfg.ssmCheckpointBytes(),
        .prefill_bytes = &prefillBytes,
        .batched_kv_len = &batchedKvLen,
    };
}

/// `chunkBytes` at the real prompt length.
fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const cfg = engineConfig(p);
    return chunkBytes(&cfg, @min(chunk, @max(seq, 1)), seq);
}

fn batchedKvLen(p: *const abi.Parsed, kv: u32, gather_on: bool, min: u32) callconv(.c) u32 {
    const cfg = engineConfig(p);
    return cfg.batchedEffectiveKvLen(kv, gather_on, min);
}

// ── tests ──

test "qwen4_exp bill: every term is the engine's arithmetic on the shipped pack" {
    const t = std.testing;
    const fixture = @import("../../sdk/testing/fixture.zig");
    const json = @embedFile("../../fixtures/model-configs/qwen4_exp-iq-mlx-4.7bpw.json");
    var want = try model_mod.parseConfigFromJson(t.allocator, json);
    defer want.deinit(t.allocator);
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try t.expect(qconfig.parse(&dir, .of(json), .{}, null, true, &p).isOk());
    defer qconfig.freeParsed(&p);
    var b: abi.Bill = .{};
    bill(&p, &.{ .context = 65536 }, &b);
    try t.expectEqual(want.qsaRingBytes(), b.fixed_slot_bytes);
    try t.expect(b.fixed_slot_bytes > 0);
    try t.expectEqual(bills.statePerTokenBilled(&want), b.state_per_token);
    try t.expectEqual(want.ssmCheckpointBytes(), b.ssm_checkpoint);
    try t.expectEqual(qsaMaskBytes(&want, 4096, 100_000), b.prefill_bytes.?(&p, 100_000, 4096, 0, 0));
    try t.expectEqual(want.batchedEffectiveKvLen(50_000, true, 4096), b.batched_kv_len.?(&p, 50_000, true, 4096));
    try t.expectEqual(@as(u32, 2048 + 4), b.batched_kv_len.?(&p, 50_000, true, 4096));
}

test "qwen4_exp bill: a wide pass bills one layer of oQh experts written out, at the sizer, the admission and the plugin" {
    const t = std.testing;
    const needed = @import("../../engines/mlx/admission/prefill_chunk.zig").prefillNeededAtChunk;
    const json = @embedFile("../../fixtures/model-configs/qwen4_exp-iq-mlx-4.7bpw.json");
    const marked = try std.mem.concat(t.allocator, u8, &.{ "{\"omlx_oqh\":{\"version\":2,\"tensors\":{\"l.0.mlp.switch_mlp.down_proj\":{\"code\":\"t3\"},\"l.1.mlp.switch_mlp.down_proj\":{\"code\":\"t4\"}}},", json[std.mem.indexOfScalar(u8, json, '{').? + 1 ..] });
    defer t.allocator.free(marked);
    const saved = device.device_override;
    defer device.device_override = saved;
    var d = device.device();
    // Experts of 2560 x 640, 10 a token, the heaviest t4. Flash-Next has 512; 218 are the most within the buffer pool.
    const Case = struct { experts: u32, nax: bool, last: u32, written: u64 };
    for ([_]Case{
        .{ .experts = 512, .nax = true, .last = 819, .written = 5_033_164_800 },
        .{ .experts = 512, .nax = false, .last = 819, .written = 5_033_164_800 },
        .{ .experts = 219, .nax = false, .last = 350, .written = 2_152_857_600 },
        .{ .experts = 218, .nax = true, .last = 348, .written = 2_143_027_200 },
        .{ .experts = 218, .nax = false, .last = 174, .written = 2_143_027_200 },
    }) |case| {
        errdefer std.debug.print("{d} experts, nax {}\n", .{ case.experts, case.nax });
        d.nax = case.nax;
        device.device_override = d;
        var nb: [32]u8 = undefined;
        const sized = try std.mem.replaceOwned(u8, t.allocator, marked, "\"num_experts\": 512", try std.fmt.bufPrint(&nb, "\"num_experts\": {d}", .{case.experts}));
        defer t.allocator.free(sized);
        var c = try model_mod.parseConfigFromJson(t.allocator, sized);
        defer c.deinit(t.allocator);
        var plain = c;
        plain.oqh = 0;
        var p: abi.Parsed = .{};
        const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = sized }} };
        try t.expect(qconfig.parse(&mem.packDir(), .of(sized), .{}, null, true, &p).isOk());
        defer qconfig.freeParsed(&p);
        for ([_]u32{ case.last, case.last + 1 }, [_]u64{ 0, case.written }, [_]u32{ 4, 1 }) |chunk, written, cadence| {
            try t.expectEqual(cadence, evalCadence(&c, chunk, 4));
            try t.expectEqual(written, prefillTransientReserve(&c, 16, chunk) - prefillTransientReserve(&plain, 16, chunk));
            try t.expectEqual(written, needed(&c, 8192, 1, 16, chunk, .{}) - needed(&plain, 8192, 1, 16, chunk, .{}));
            try t.expectEqual(written, prefillBytes(&p, 8192, chunk, 16, 0) - qsaMaskBytes(&c, chunk, 8192));
        }
    }
}

test "qwen4_exp oqh: a pass writes its experts out from the row its bill counts them, on NAX and off it" {
    const t = std.testing;
    const quant = @import("../../abi/quant.zig");
    const mlx = @import("../../mlx/ffi.zig");
    const codes = @import("../../sdk/quant/oqh/codes.zig").codes;
    const wide = @import("../../sdk/quant/oqh/format.zig").wide;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const saved = device.device_override;
    defer device.device_override = saved;
    var d = device.device();
    const Case = struct { experts: u32, top: u32, hidden: u32, inter: u32, off_nax: [7]u32 };
    for ([_]Case{
        // Flash-Next, 5 GB a bank: 16 rows a matrix everywhere.
        .{ .experts = 512, .top = 10, .hidden = 2560, .inter = 640, .off_nax = @splat(819) },
        // Qwen4-35B-A3B, 1.6 GB: t2 to t6 at 16, 16, 16, 12, 8, 10 and 8 off NAX.
        .{ .experts = 256, .top = 8, .hidden = 2048, .inter = 512, .off_nax = .{ 512, 512, 512, 384, 256, 320, 256 } },
    }) |case| for (codes, case.off_nax, 0..) |code, off_nax, bits| for ([_]bool{ true, false }) |nax| {
        errdefer std.debug.print("{d} experts of {s}, nax {}\n", .{ case.experts, code.name, nax });
        d.nax = nax;
        device.device_override = d;
        var bank: [2]quant.Weight = @splat(.{ .bits = @intCast(bits) });
        defer for (&bank) |w| {
            _ = mlx.mlx_array_free(.{ .ctx = w.w.ctx });
        };
        // Never evaluated: only their shapes are read.
        for (&bank, [_]u32{ 2 * case.inter, case.hidden }, [_]u32{ case.hidden, case.inter }) |*w, n, k| {
            var words = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&words, &[_]c_int{ @intCast(case.experts), @intCast(n), @intCast(k * code.words / 256) }, 3, .uint32, s));
            w.w = .{ .ctx = words.ctx };
        }
        const config: model_mod.ModelConfig = .{ .oqh = code.off_nax, .num_experts = case.experts, .num_experts_per_tok = case.top, .hidden_size = case.hidden, .moe_intermediate_size = case.inter };
        const last = if (nax) 16 * case.experts / case.top else off_nax;
        for ([_]u32{ last, last + 1 }, [_]bool{ false, true }) |rows, written| {
            try t.expectEqual(written, wide(&.{ &bank[0], &bank[1] }, @intCast(rows * case.top)));
            try t.expectEqual(written, oqhMatrixBytes(&config, rows) > 0);
        }
    };
}

test "qsaMaskBytes: a qwen4_exp twin bills the QSA mask and steps a rung the qwen3_5 twin keeps" {
    const transformer_mod = @import("../../engines/mlx/transformer.zig");
    const t = std.testing;
    var twin = model_mod.ModelConfig{};
    twin.num_hidden_layers = 40;
    twin.num_attention_heads = 24;
    twin.num_key_value_heads = 2;
    twin.head_dim = 256;
    twin.hidden_size = 2560;
    twin.intermediate_size = 9216;
    twin.intermediate_size_declared = true;
    twin.quant_bits = 4;
    twin.max_position_embeddings = 262144;
    var q4 = twin;
    q4.indexer_budget = 2048;
    q4.indexer_n_heads = 4;
    q4.indexer_head_dim = 128;
    q4.indexer_compress_ratio = 4;
    try t.expectEqual(@as(u64, 0), qsaMaskBytes(&twin, 4096, 25000));
    // Decode/verify widths build the dense mask; prefill widths gather by
    // block and bill the bounded score sheet instead of 4 B x rows x keys.
    try t.expectEqual(@as(u64, 4 * 8 * 25000 * 5 / 4), qsaMaskBytes(&q4, 8, 25000));
    transformer_mod.qsa_gather_override = true;
    defer transformer_mod.qsa_gather_override = null;
    const saved_fused = score_mod.qsa_score_fused_override;
    const saved_nax = verify_qmm_nax.vqmm_nax_probe_override;
    defer {
        score_mod.qsa_score_fused_override = saved_fused;
        verify_qmm_nax.vqmm_nax_probe_override = saved_nax;
    }
    verify_qmm_nax.vqmm_nax_probe_override = false;
    score_mod.qsa_score_fused_override = true;
    const gathered_composed = qsaMaskBytes(&q4, 4096, 250_000);
    try t.expect(gathered_composed > 0);
    try t.expect(gathered_composed < 4 * 4096 * 250_000);
    try t.expectEqual(score_mod.qsaPrefillTransientBytes(4, 4096, 250_000, 4, 128), gathered_composed);
    verify_qmm_nax.vqmm_nax_probe_override = null;
    score_mod.qsa_score_fused_override = true;
    const gathered_fused = qsaMaskBytes(&q4, 4096, 250_000);
    try t.expectEqual(score_mod.qsaPrefillTransientBytes(4, 4096, 250_000, 4, 128), gathered_fused);
    if (score_mod.qsaScoreFusedActive()) {
        try t.expect(gathered_fused < gathered_composed);
    }
    score_mod.qsa_score_fused_override = false;
    verify_qmm_nax.vqmm_nax_probe_override = false;
    const gathered = qsaMaskBytes(&q4, 4096, 250_000);
    try t.expectEqual(gathered_composed, gathered);
    const twin_bill = prefillTransientReserve(&twin, 16, 8192);
    const q4_bill = prefillTransientReserve(&q4, 16, 8192);
    try t.expectEqual(twin_bill + qsaMaskBytes(&q4, 8192, 8192) + q4.qsaRingBytes() * 5 / 4, q4_bill);
    // A ceiling whose quarter-share sits between the two bills at 8192.
    const weights: u64 = 70_000_000_000;
    const ceiling = weights + (twin_bill + q4_bill) / 2 * 4;
    try t.expectEqual(@as(u32, 8192), resolvePrefillChunk(&twin, 16, ceiling, weights, 0, 0));
    try t.expectEqual(@as(u32, 4096), resolvePrefillChunk(&q4, 16, ceiling, weights, 0, 0));

    // Paired gqa=8 Qwen4 geometry adds the range-split accumulator transient without arming probes.
    var q4_g8 = q4;
    q4_g8.num_attention_heads = 16;
    q4_g8.num_key_value_heads = 2;
    verify_qmm_nax.vqmm_nax_probe_override = true;
    const base_g8 = score_mod.qsaPrefillTransientBytes(4, 8192, 65536, 4, 128);
    const range_g8 = gather_mod.qsaNaxRangeTransientBytes(8192, 65536, 16, 8);
    try t.expectEqual(base_g8 + range_g8, qsaMaskBytes(&q4_g8, 8192, 65536));
}
