//! Parity and behavioral tests for the NemoChonk (`mistral_large5`) plugin.
//! Hermetic tests run on the synthetic conformance pack; env/disk-gated parity tests compare against
//! the PyTorch vLLM goldens from `tests/dump_nemochonk_fixtures.py` (`/tmp/nemochonk-fixtures/{nano,flash}`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const sdk_fixture = @import("../../sdk/testing/fixture.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const conformance = @import("../../sdk/testing/conformance.zig");
const test_cache = @import("../../sdk/testing/cache_ops.zig");
const Resident = @import("../../sdk/weights/resident.zig").Resident;
const loadWeightsOpt = @import("../../sdk/weights/load.zig").loadWeightsOpt;
const loadWeightsSingleFile = @import("../../sdk/weights/load.zig").loadWeightsSingleFile;
const FsPackDir = @import("../../sdk/util/pack_dir.zig").FsPackDir;
const plugin_mod = @import("plugin.zig");
const config = @import("config.zig");
const weights_mod = @import("weights.zig");
const vision_mod = @import("vision.zig");
const mtp_mod = @import("mtp.zig");
const moe_mod = @import("moe.zig");
const kernels = @import("kernels.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

test "nemochonk weights: keepKey gates vision by caps.images and mtp by spec.mtp_layout, always drops fake-quant and qscale_act" {
    const p_text: abi.Parsed = .{};
    try testing.expect(weights_mod.keepKey(&p_text, .of("tok_embeddings.weight")));
    try testing.expect(weights_mod.keepKey(&p_text, .of("mm_embeddings.tok_embeddings.weight")));
    try testing.expect(weights_mod.keepKey(&p_text, .of("layers.5.experts.0.w1.weight")));
    try testing.expect(weights_mod.keepKey(&p_text, .of("layers.5.attention.wq.qscale_weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("vision_encoder.ln_pre.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("mm_embeddings.vision_encoder.patch_conv.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("pre_mm_projector_norm.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("patch_merger.merging_layer.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("vision_language_adapter.w_in.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("mtp_norm.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("mtp_layers.0.attention.wq.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("mtp.layer.self_attn.q_proj.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("language_model.mtp.layers.0.self_attn.qkv_proj.weight")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("layers.0.attention.wq.qscale_act")));
    try testing.expect(!weights_mod.keepKey(&p_text, .of("layers.0.image_tokens_fake_quantizer.scale")));

    const p_vis: abi.Parsed = .{ .caps = .{ .images = true } };
    try testing.expect(weights_mod.keepKey(&p_vis, .of("vision_encoder.patch_conv.weight")));
    try testing.expect(weights_mod.keepKey(&p_vis, .of("vision_encoder.ln_pre.weight")));
    try testing.expect(weights_mod.keepKey(&p_vis, .of("pre_mm_projector_norm.weight")));
    try testing.expect(weights_mod.keepKey(&p_vis, .of("patch_merger.merging_layer.weight")));
    try testing.expect(weights_mod.keepKey(&p_vis, .of("vision_language_adapter.w_in.weight")));
    try testing.expect(weights_mod.keepKey(&p_vis, .of("mm_embeddings.vision_encoder.patch_conv.weight")));
    try testing.expect(!weights_mod.keepKey(&p_vis, .of("mtp_norm.weight")));
    try testing.expect(!weights_mod.keepKey(&p_vis, .of("layers.0.attention.wq.qscale_act")));
    try testing.expect(!weights_mod.keepKey(&p_vis, .of("layers.0.image_tokens_fake_quantizer.scale")));

    const p_mtp: abi.Parsed = .{ .spec = .{ .mtp_layout = .in_checkpoint } };
    try testing.expect(weights_mod.keepKey(&p_mtp, .of("mtp_linear.weight")));
    try testing.expect(weights_mod.keepKey(&p_mtp, .of("mtp_norm.weight")));
    try testing.expect(weights_mod.keepKey(&p_mtp, .of("mtp_layers.0.experts.0.w1.weight")));
    try testing.expect(weights_mod.keepKey(&p_mtp, .of("mtp.layer.mlp.switch_mlp.w1.weight")));
    try testing.expect(weights_mod.keepKey(&p_mtp, .of("language_model.mtp.layers.0.self_attn.qkv_proj.weight")));
    try testing.expect(!weights_mod.keepKey(&p_mtp, .of("mtp_layers.0.attention.wq.qscale_act")));
    try testing.expect(!weights_mod.keepKey(&p_mtp, .of("vision_encoder.ln_pre.weight")));
}

test "nemochonk vision: computeGrid and placeholderRows follow Pixtral stride=28 and [IMG]/[IMG_BREAK]/[IMG_END] layout" {
    const v: config.VisionConfig = .{};
    const g0 = vision_mod.computeGrid(56, 84, v, 0);
    try testing.expectEqual(@as(u32, 2), g0.nrows);
    try testing.expectEqual(@as(u32, 3), g0.ncols);
    try testing.expectEqual(@as(u32, 4), g0.h_p);
    try testing.expectEqual(@as(u32, 6), g0.w_p);
    try testing.expectEqual(@as(u32, 56), g0.h_out);
    try testing.expectEqual(@as(u32, 84), g0.w_out);

    const g1 = vision_mod.computeGrid(84, 28, v, 0);
    try testing.expectEqual(@as(u32, 3), g1.nrows);
    try testing.expectEqual(@as(u32, 1), g1.ncols);

    // Oversized 3080x1540 -> scaled by 2x to 1540x770 -> nrows=55, ncols=28 (h_out=1540, w_out=784).
    const g_big = vision_mod.computeGrid(3080, 1540, v, 0);
    try testing.expectEqual(@as(u32, 55), g_big.nrows);
    try testing.expectEqual(@as(u32, 28), g_big.ncols);
    try testing.expectEqual(@as(u32, 1540), g_big.h_out);
    try testing.expectEqual(@as(u32, 784), g_big.w_out);

    // Tiny 10x10 -> 1x1 merged cell (28x28).
    const g_small = vision_mod.computeGrid(10, 10, v, 0);
    try testing.expectEqual(@as(u32, 1), g_small.nrows);
    try testing.expectEqual(@as(u32, 1), g_small.ncols);

    var cfg: config.Config = .{ .vision = v };
    const parsed: abi.Parsed = .{ .private = &cfg, .caps = .{ .images = true }, .placeholder_ids = .{ .image = 10 } };
    const dummy_tok: abi.TextTokens = .{ .ctx = null, .encode = struct {
        fn f(_: ?*anyopaque, _: abi.Str, _: [*]u32, _: u32) callconv(.c) u32 {
            return 0;
        }
    }.f };
    var buf: [32]u32 = undefined;

    const item0: abi.MediaItem = .{ .kind = .image, .rows = 6, .grid = .{ 1, 4, 6 } };
    const n0 = vision_mod.placeholderRows(&parsed, &item0, &dummy_tok, &buf, buf.len);
    try testing.expectEqualSlices(u32, &.{ 10, 10, 10, 12, 10, 10, 10, 13 }, buf[0..n0]);

    const item1: abi.MediaItem = .{ .kind = .image, .rows = 3, .grid = .{ 1, 6, 2 } };
    const n1 = vision_mod.placeholderRows(&parsed, &item1, &dummy_tok, &buf, buf.len);
    try testing.expectEqualSlices(u32, &.{ 10, 12, 10, 12, 10, 13 }, buf[0..n1]);

    // Too small capacity returns 0.
    try testing.expectEqual(@as(u32, 0), vision_mod.placeholderRows(&parsed, &item0, &dummy_tok, &buf, 7));
}

test "nemochonk forward: full prefill equals split prefill+decode past dsa.topk, and batched decode equals serial" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));

    // 7 tokens > fixture's dsa.topk (4), exercising both dense and sparse causal DSA paths!
    const tokens = [_]u32{ 3, 17, 5, 42, 9, 61, 12 };
    const ops = &test_cache.ops;

    // Arm 1: full prompt prefill.
    var c_full = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_full.deinit();
    var out_full: abi.ForwardOut = .{};
    const v1 = plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = tokens.len,
        .tokens = .of(&tokens),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_full.handle()}),
        .cache_ops = ops,
    }, &out_full);
    try testing.expect(v1.isOk());
    const full_logits = try conformance.consumeF32(a, out_full.logits);

    // Arm 2: prefill first 4 tokens, then decode 3 tokens one by one (crosses topk=4 boundary!).
    var c_step = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_step.deinit();
    var out_pre: abi.ForwardOut = .{};
    const v2 = plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = 4,
        .tokens = .of(tokens[0..4]),
        .slots = .of(&.{2}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_step.handle()}),
        .cache_ops = ops,
    }, &out_pre);
    try testing.expect(v2.isOk());
    const pre_logits = try conformance.consumeF32(a, out_pre.logits);

    const V: usize = m.cfg.vocab_size;
    for (0..4 * V) |idx| try testing.expectApproxEqAbs(full_logits[idx], pre_logits[idx], 1e-4);

    for (4..tokens.len) |pos| {
        var out_dec: abi.ForwardOut = .{};
        const vd = plugin_mod.table.forward(pack.model, &.{
            .mode = .decode,
            .logits = .last_row,
            .rows = 1,
            .tokens = .of(tokens[pos .. pos + 1]),
            .slots = .of(&.{2}),
            .positions = .of(&.{@intCast(pos)}),
            .caches = .of(&.{c_step.handle()}),
            .cache_ops = ops,
        }, &out_dec);
        try testing.expect(vd.isOk());
        const dec_logits = try conformance.consumeF32(a, out_dec.logits);
        for (0..V) |j| try testing.expectApproxEqAbs(full_logits[pos * V + j], dec_logits[j], 1e-4);
    }

    // Arm 3: batched decode across 2 slots matches serial decode.
    var c_b0 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_b0.deinit();
    var c_b1 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_b1.deinit();
    var c_s1 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_s1.deinit();

    const p0 = [_]u32{ 3, 17, 5, 42, 9, 61 };
    const p1 = [_]u32{ 8, 22, 33 };
    for ([_]*test_cache.TestCache{ &c_b0, &c_b1, &c_s1 }, [_][]const u32{ &p0, &p1, &p1 }, [_]u32{ 10, 11, 12 }) |cc, pr, sid| {
        var tmp_out: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .prefill,
            .logits = .none,
            .rows = @intCast(pr.len),
            .tokens = .of(pr),
            .slots = .of(&.{sid}),
            .positions = .of(&.{0}),
            .caches = .of(&.{cc.handle()}),
            .cache_ops = ops,
        }, &tmp_out).isOk());
    }

    var out_s1: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .decode,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&.{55}),
        .slots = .of(&.{12}),
        .positions = .of(&.{3}),
        .caches = .of(&.{c_s1.handle()}),
        .cache_ops = ops,
    }, &out_s1).isOk());
    const serial1 = try conformance.consumeF32(a, out_s1.logits);

    // Both GDP updates must precede the first DSA append in a layer-major batch.
    const Order = struct {
        threadlocal var updated: usize = 0;
        threadlocal var first_append: ?usize = null;

        fn set(cache: abi.Handle, layer: u32, slot: abi.StateSlot, value: abi.Array) callconv(.c) abi.Verdict {
            if (slot == .ssm) updated += 1;
            return test_cache.ops.set_state(cache, layer, slot, value);
        }

        fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, stream: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
            if (first_append == null) first_append = updated;
            return test_cache.ops.append(cache, layer, k, v, keep, stream, out);
        }
    };
    Order.updated = 0;
    Order.first_append = null;
    var observed = ops.*;
    observed.set_state = Order.set;
    observed.append = Order.append;
    var out_batch: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&.{ 12, 55 }),
        .slots = .of(&.{ 10, 11 }),
        .positions = .of(&.{ 6, 3 }),
        .caches = .of(&.{ c_b0.handle(), c_b1.handle() }),
        .cache_ops = &observed,
    }, &out_batch).isOk());
    const batch_logits = try conformance.consumeF32(a, out_batch.logits);
    try testing.expectEqual(@as(?usize, 2), Order.first_append);
    for (0..V) |j| {
        try testing.expectApproxEqAbs(full_logits[6 * V + j], batch_logits[j], 1e-4);
        try testing.expectApproxEqAbs(serial1[j], batch_logits[V + j], 1e-4);
    }

    // Reverse slot order as the shorter history crosses the sparse threshold.
    var next: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&.{ 44, 23 }),
        .slots = .of(&.{ 11, 10 }),
        .positions = .of(&.{ 4, 7 }),
        .caches = .of(&.{ c_b1.handle(), c_b0.handle() }),
        .cache_ops = ops,
    }, &next).isOk());
    const joined = try conformance.consumeF32(a, next.logits);
    for ([_]abi.Handle{ c_s1.handle(), c_full.handle() }, [_]u32{ 44, 23 }, [_]u32{ 4, 7 }, 0..) |cache, token, pos, i| {
        var single: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .decode,
            .logits = .last_row,
            .rows = 1,
            .tokens = .of(&.{token}),
            .slots = .of(&.{@intCast(i + 12)}),
            .positions = .of(&.{pos}),
            .caches = .of(&.{cache}),
            .cache_ops = ops,
        }, &single).isOk());
        const expected = try conformance.consumeF32(a, single.logits);
        for (0..V) |j| try testing.expectApproxEqAbs(expected[j], joined[i * V + j], 1e-4);
    }
}

test "nemochonk forward: prompt_last_row emits [1, V] logits and full [1, T, H] hidden for MTP" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    try testing.expect(m.caps.prompt_last_row);

    const tokens = [_]u32{ 3, 17, 5, 42, 9, 61, 12 };
    const ops = &test_cache.ops;
    const V: usize = m.cfg.vocab_size;
    const H: usize = m.cfg.hidden_size;

    var c_all = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_all.deinit();
    var out_all: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .want_hidden = true,
        .rows = tokens.len,
        .tokens = .of(&tokens),
        .slots = .of(&.{20}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_all.handle()}),
        .cache_ops = ops,
    }, &out_all).isOk());
    const all_logits = try conformance.consumeF32(a, out_all.logits);
    const all_hidden = try conformance.consumeF32(a, out_all.hidden);

    var c_last = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_last.deinit();
    var out_last: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .want_hidden = true,
        .rows = tokens.len,
        .tokens = .of(&tokens),
        .slots = .of(&.{21}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_last.handle()}),
        .cache_ops = ops,
    }, &out_last).isOk());
    try testing.expectEqualSlices(c_int, &.{ 1, @intCast(V) }, mlx.getShape(.{ .ctx = out_last.logits.ctx }));
    try testing.expectEqualSlices(c_int, &.{ 1, tokens.len, @intCast(H) }, mlx.getShape(.{ .ctx = out_last.hidden.ctx }));
    const last_logits = try conformance.consumeF32(a, out_last.logits);
    const last_hidden = try conformance.consumeF32(a, out_last.hidden);

    for (0..V) |j| try testing.expectApproxEqAbs(all_logits[(tokens.len - 1) * V + j], last_logits[j], 1e-4);
    for (0..tokens.len * H) |idx| try testing.expectApproxEqAbs(all_hidden[idx], last_hidden[idx], 1e-4);
}

test "nemochonk forward: tiled indexer (T=530 > 512) full prefill equals two-chunk prefill (520+10)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const ops = &test_cache.ops;
    const V: usize = m.cfg.vocab_size;

    var tokens: [530]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast((i * 17 + 3) % V);

    var c_full = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_full.deinit();
    var out_full: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .rows = tokens.len,
        .tokens = .of(&tokens),
        .slots = .of(&.{30}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_full.handle()}),
        .cache_ops = ops,
    }, &out_full).isOk());
    const full_last = try conformance.consumeF32(a, out_full.logits);

    var c_chk = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_chk.deinit();
    var out_c0: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .none,
        .rows = 520,
        .tokens = .of(tokens[0..520]),
        .slots = .of(&.{31}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_chk.handle()}),
        .cache_ops = ops,
    }, &out_c0).isOk());
    var out_c1: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .rows = 10,
        .tokens = .of(tokens[520..530]),
        .slots = .of(&.{31}),
        .positions = .of(&.{520}),
        .caches = .of(&.{c_chk.handle()}),
        .cache_ops = ops,
    }, &out_c1).isOk());
    const chk_last = try conformance.consumeF32(a, out_c1.logits);

    for (0..V) |j| try testing.expectApproxEqAbs(full_last[j], chk_last[j], 2e-3);
}

test "nemochonk forward: an eval boundary releases earlier blocks' activations" {
    // On CUDA the never-releasing arm does not pin per block either (its peak stays flat from 16 to 64 blocks),
    // so there is no pinned excess for the boundaries to halve.
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Loaded.openWith(
        testing.io,
        a,
        plugin_mod.plugin.name,
        &plugin_mod.table,
        // 16 blocks: enough that the pins between eval boundaries, not the one-group working
        // set, decide the peak.
        try plugin_mod.fixtureReps(a, 8),
        .{ .gpu = true },
    );
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const V: usize = m.cfg.vocab_size;

    const T: u32 = 1024;
    var tokens: [T]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast((i * 17 + 3) % V);

    // Pass 0 warms (kernels compile, pages land); passes 1-3 measure each arm's peak live bytes
    // over the whole prefill and keep the largest. With nothing evaluated mid-forward, MLX frees
    // intermediates as command buffers finish while it still encodes the rest, so that arm's peak
    // falls when encoding is slow (a busy CPU): one sample read 37 MiB where a quiet run reads 100+. A forward that keeps every activation of a chunk pinned by a live
    // handle peaks at the sum over its blocks however often it evaluates; one that releases at
    // each boundary peaks at the working set it has not yet handed on.
    // Freed-but-cached buffers still count as active, so the allocator cache stays off while
    // measuring: the peaks then differ only by what each forward keeps pinned.
    var prev_cache: usize = 0;
    try testing.expectEqual(@as(c_int, 0), mlx.mlx_set_cache_limit(&prev_cache, 0));
    defer _ = mlx.mlx_set_cache_limit(&prev_cache, prev_cache);
    var peaks: [2]usize = .{ 0, 0 };
    var base: usize = 0;
    for ([_]u32{ 0, 1, 2, 3 }) |pass| {
        for ([_]u32{ 0, 1 }) |ai| {
            if (pass > 0) _ = mlx.mlx_reset_peak_memory();
            const slot: u32 = 40 + ai * 4 + pass;
            var c = try test_cache.TestCache.init(a, m.cfg.num_blocks);
            defer c.deinit();
            var out: abi.ForwardOut = .{};
            try testing.expect(plugin_mod.table.forward(pack.model, &.{
                .mode = .prefill,
                .logits = .last_row,
                .rows = T,
                .tokens = .of(&tokens),
                .slots = .of(&.{slot}),
                .positions = .of(&.{0}),
                .caches = .of(&.{c.handle()}),
                .cache_ops = &test_cache.ops,
                .eval_every = @as(u32, @intCast(ai)),
            }, &out).isOk());
            _ = try conformance.consumeF32(a, out.logits);
            if (pass == 0 and ai == 1) {
                _ = mlx.mlx_synchronize(mlx.gpuStream());
                _ = mlx.mlx_clear_cache();
                _ = mlx.mlx_get_active_memory(&base);
            }
            if (pass > 0) {
                _ = mlx.mlx_synchronize(mlx.gpuStream());
                var peak: usize = 0;
                _ = mlx.mlx_get_peak_memory(&peak);
                peaks[ai] = @max(peaks[ai], peak);
                _ = mlx.mlx_clear_cache();
            }
        }
    }
    const all_pinned = peaks[0] -| base;
    const group_pinned = peaks[1] -| base;
    std.debug.print("[nemochonk] {d}-row prefill pins: eval_every=0 {d} MiB, eval_every=1 {d} MiB\n", .{ T, all_pinned >> 20, group_pinned >> 20 });
    // The bar: releasing every block keeps under half of what pinning to the end keeps.
    try testing.expect(group_pinned * 2 < all_pinned);
}

test "nemochonk prefill kernels: gdpConvSiluL2 + gdpHouseholderPrefill + rmsNormGatedPostStrided match exact reference across T=1,4,64,256" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();

    const H: c_int = 4;
    const Dk: c_int = 128;
    const Dv: c_int = 64;
    const Khh: c_int = 3;
    const W: c_int = 4;
    const q_dim = H * Dk;
    const k_dim = H * Khh * Dk;
    const v_dim = H * Khh * Dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const gate_dim = H * Dv;
    const all_dim = conv_dim + gate_dim + H + H * Khh;

    var prng = std.Random.DefaultPrng.init(0x5EED_6D9);
    const rnd = prng.random();
    const mkRand = struct {
        fn f(al: std.mem.Allocator, r: std.Random, n: usize, sc_v: f32) ![]f32 {
            const buf = try al.alloc(f32, n);
            for (buf) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * sc_v;
            return buf;
        }
    }.f;

    for ([_]c_int{ 1, 4, 64, 256 }) |T| {
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();

        const prev_f32 = try mkRand(a, rnd, @intCast((W - 1) * conv_dim), 0.4);
        const all_f32 = try mkRand(a, rnd, @intCast(T * all_dim), 0.4);
        const cw_f32 = try mkRand(a, rnd, @intCast(conv_dim * W), 0.25);
        const g_f32 = try mkRand(a, rnd, @intCast(T * H), 0.15);
        const b_f32 = try mkRand(a, rnd, @intCast(T * H * Khh), 0.4);
        const st_f32 = try mkRand(a, rnd, @intCast(H * Dv * Dk), 0.3);
        const nw_f32 = try mkRand(a, rnd, @intCast(H * Dv), 0.8);
        for (g_f32) |*gv| gv.* = @exp(-@abs(gv.*));
        for (b_f32) |*bv| bv.* = 1.0 / (1.0 + @exp(-bv.*));

        const prev_conv = try sc.astype(try sc.keep(mlx.mlx_array_new_data(prev_f32.ptr, &[_]c_int{ 1, W - 1, conv_dim }, 3, .float32)), .bfloat16);
        const all_proj = try sc.astype(try sc.keep(mlx.mlx_array_new_data(all_f32.ptr, &[_]c_int{ 1, T, all_dim }, 3, .float32)), .bfloat16);
        const conv_w = try sc.keep(mlx.mlx_array_new_data(cw_f32.ptr, &[_]c_int{ conv_dim, W, 1 }, 3, .float32));
        const g_dec = try sc.keep(mlx.mlx_array_new_data(g_f32.ptr, &[_]c_int{ 1, T, H }, 3, .float32));
        const beta = try sc.keep(mlx.mlx_array_new_data(b_f32.ptr, &[_]c_int{ 1, T, H, Khh }, 4, .float32));
        const state_in = try sc.keep(mlx.mlx_array_new_data(st_f32.ptr, &[_]c_int{ 1, H, Dv, Dk }, 4, .float32));
        const o_norm = try sc.keep(mlx.mlx_array_new_data(nw_f32.ptr, &[_]c_int{ 1, 1, H, Dv }, 4, .float32));

        // Fast prefill/decode fused path.
        const conv = try kernels.gdpConvSiluL2(&sc, prev_conv, all_proj, conv_w, H, Dk, Dv, Khh);
        const fast_rec = try kernels.gdpHouseholderPrefill(&sc, conv.q_hat, conv.k_hat, conv.v_act, g_dec, beta, state_in);
        const fast_out = try kernels.rmsNormGatedPostStrided(&sc, fast_rec.y, all_proj, conv_dim, o_norm, 1e-5, .bfloat16);

        // Exact reference path (concat -> mlx_conv1d -> silu -> gdpHouseholder -> rmsNormGatedPost).
        const qkv = try sc.slice(all_proj, 2, 0, conv_dim);
        const gate_raw = try sc.slice(all_proj, 2, conv_dim, conv_dim + gate_dim);
        const conv_in = try sc.concat(&.{ prev_conv, qkv }, 1);
        const ref_new_conv = try sc.slice(conv_in, 1, T, T + W - 1);
        const conv_in_f32 = try sc.astype(conv_in, .float32);
        var cr = mlx.mlx_array_new();
        const conv_y = try sc.res(mlx.mlx_conv1d(&cr, conv_in_f32, conv_w, 1, 0, 1, conv_dim, s), &cr);
        const conv_act = try sc.silu(conv_y);
        const q_c = try sc.reshape(try sc.slice(conv_act, 2, 0, q_dim), &.{ 1, T, H, Dk });
        const k_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim, q_dim + k_dim), &.{ 1, T, H, Khh, Dk });
        const v_c = try sc.reshape(try sc.slice(conv_act, 2, q_dim + k_dim, conv_dim), &.{ 1, T, H, Khh, Dv });
        const ref_rec = try kernels.gdpHouseholder(&sc, q_c, k_c, v_c, g_dec, beta, state_in, false);
        const ref_out = try kernels.rmsNormGatedPost(&sc, ref_rec.y, gate_raw, o_norm, 1e-5, .bfloat16);

        const c_st = try cosineAndMaxDiff(try readF32Slice(a, conv.new_conv, s), try readF32Slice(a, ref_new_conv, s));
        const y_st = try cosineAndMaxDiff(try readF32Slice(a, fast_rec.y, s), try readF32Slice(a, ref_rec.y, s));
        const s_st = try cosineAndMaxDiff(try readF32Slice(a, fast_rec.state, s), try readF32Slice(a, ref_rec.state, s));
        const o_st = try cosineAndMaxDiff(try readF32Slice(a, fast_out, s), try readF32Slice(a, ref_out, s));
        try testing.expect(c_st.max_diff == 0.0);
        try testing.expect(y_st.max_diff < 2e-3 and y_st.cos > 0.99999);
        try testing.expect(s_st.max_diff < 2e-3 and s_st.cos > 0.99999);
        try testing.expect(o_st.cos > 0.9999 and o_st.rel_l2 < 0.02);
    }
}

test "nemochonk prefill kernels: dsaSparseMqaPrefill and tiled dsaIndexerScores match exact FP32 reference past topk=2048" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    // Exact Nano 95B DSA geometry past `dsa_topk = 2048`: T_chunk=64, T_all=2100, offset=2036 (early rows also test causal guard!).
    const T: c_int = 64;
    const T_all: c_int = 2100;
    const offset: c_int = T_all - T;
    const H_q: c_int = 16;
    const D: c_int = 256;
    const H_idx: c_int = 4;
    const D_idx: c_int = 128;
    const K_top: c_int = 2048;
    const D_k_total: c_int = D + D_idx;
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_idx * H_idx)));

    var prng = std.Random.DefaultPrng.init(0xD5A_2048);
    const rnd = prng.random();
    const mkRand = struct {
        fn f(al: std.mem.Allocator, r: std.Random, n: usize, sc_v: f32) ![]f32 {
            const buf = try al.alloc(f32, n);
            for (buf) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * sc_v;
            return buf;
        }
    }.f;

    const q_f32 = try mkRand(a, rnd, @intCast(T * H_q * D), 0.3);
    const kf_f32 = try mkRand(a, rnd, @intCast(T_all * D_k_total), 0.3);
    const v_f32 = try mkRand(a, rnd, @intCast(T_all * D), 0.3);
    const qi_f32 = try mkRand(a, rnd, @intCast(T * H_idx * D_idx), 0.3);
    const wi_f32 = try mkRand(a, rnd, @intCast(T * H_idx), 0.5);

    const q_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(q_f32.ptr, &[_]c_int{ 1, T, H_q, D }, 4, .float32)), .bfloat16);
    const kf_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(kf_f32.ptr, &[_]c_int{ 1, 1, T_all, D_k_total }, 4, .float32)), .bfloat16);
    const v_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(v_f32.ptr, &[_]c_int{ 1, 1, T_all, D }, 4, .float32)), .bfloat16);
    const qi_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(qi_f32.ptr, &[_]c_int{ T, H_idx, D_idx }, 3, .float32)), .bfloat16);
    const wi_bf = try sc.astype(try sc.keep(mlx.mlx_array_new_data(wi_f32.ptr, &[_]c_int{ 1, T, H_idx }, 3, .float32)), .bfloat16);

    // 1. Verify `dsaIndexerScores` against exact FP32 matmul + ReLU + weighted sum + causal mask.
    const idx_scores = try kernels.dsaIndexerScores(&sc, qi_bf, kf_bf, D, wi_bf, w_scale, offset);
    const k_idx_ref = try sc.reshape(try sc.astype(try sc.slice(kf_bf, 3, D, D_k_total), .float32), &.{ T_all, D_idx });
    const q_idx_ref = try sc.reshape(try sc.astype(qi_bf, .float32), &.{ T * H_idx, D_idx });
    const w_idx_ref = try sc.reshape(try sc.mulS(try sc.astype(wi_bf, .float32), w_scale), &.{ T, H_idx, 1 });
    const dots = try sc.reshape(try sc.matmul(q_idx_ref, try sc.transpose(k_idx_ref, &.{ 1, 0 })), &.{ T, H_idx, T_all });
    var sr = mlx.mlx_array_new();
    const ref_raw_sc = try sc.res(mlx.mlx_sum_axis(&sr, try sc.mul(w_idx_ref, try sc.relu(dots)), 1, false, s), &sr);
    var qpr = mlx.mlx_array_new();
    const qp = try sc.reshape(try sc.res(mlx.mlx_arange(&qpr, @floatFromInt(offset), @floatFromInt(offset + T), 1.0, .int32, s), &qpr), &.{ T, 1 });
    var kpr = mlx.mlx_array_new();
    const kp = try sc.reshape(try sc.res(mlx.mlx_arange(&kpr, 0.0, @floatFromInt(T_all), 1.0, .int32, s), &kpr), &.{ 1, T_all });
    var mr = mlx.mlx_array_new();
    const cm = try sc.res(mlx.mlx_less_equal(&mr, kp, qp, s), &mr);
    const ninf = try sc.scalar(-std.math.inf(f32));
    var wr = mlx.mlx_array_new();
    const ref_idx_sc = try sc.res(mlx.mlx_where(&wr, cm, ref_raw_sc, ninf, s), &wr);

    const got_sc = try readF32Slice(a, idx_scores, s);
    const want_sc = try readF32Slice(a, ref_idx_sc, s);
    for (got_sc, want_sc) |g, w_v| {
        if (std.math.isInf(w_v)) {
            try testing.expect(std.math.isInf(g) and g < 0);
        } else {
            try testing.expectApproxEqAbs(w_v, g, 1e-3);
        }
    }

    // 2. Select top-2048 indices and compare `dsaSparseMqaPrefill` against exact FP32 gathered reference!
    var pr = mlx.mlx_array_new();
    const part = try sc.res(mlx.mlx_argpartition_axis(&pr, try sc.neg(idx_scores), K_top - 1, -1, s), &pr);
    const sel = try sc.slice(part, 1, 0, K_top); // [T, 2048]

    const fast_attn = try kernels.dsaSparseMqaPrefill(&sc, q_bf, kf_bf, v_bf, sel, offset, sm_scale);

    // Exact FP32 gathered reference.
    const sel_flat = try sc.reshape(sel, &.{T * K_top});
    const k_2d = try sc.reshape(try sc.slice(kf_bf, 3, 0, D), &.{ T_all, D });
    const v_2d = try sc.reshape(v_bf, &.{ T_all, D });
    var ksr = mlx.mlx_array_new();
    const k_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&ksr, k_2d, sel_flat, 0, s), &ksr), &.{ T, 1, K_top, D }), .float32);
    var vsr = mlx.mlx_array_new();
    const v_sel = try sc.astype(try sc.reshape(try sc.res(mlx.mlx_take_axis(&vsr, v_2d, sel_flat, 0, s), &vsr), &.{ T, 1, K_top, D }), .float32);
    const q_t = try sc.astype(try sc.reshape(q_bf, &.{ T, H_q, 1, D }), .float32);
    const logits = try sc.mulS(try sc.matmul(q_t, try sc.transpose(k_sel, &.{ 0, 1, 3, 2 })), sm_scale);
    const sel_i32 = try sc.reshape(try sc.astype(sel, .int32), &.{ T, 1, 1, K_top });
    const qp4 = try sc.reshape(qp, &.{ T, 1, 1, 1 });
    var okr = mlx.mlx_array_new();
    const ok = try sc.res(mlx.mlx_less_equal(&okr, sel_i32, qp4, s), &okr);
    var lmr = mlx.mlx_array_new();
    const lm = try sc.res(mlx.mlx_where(&lmr, ok, logits, ninf, s), &lmr);
    var smr = mlx.mlx_array_new();
    const probs = try sc.res(mlx.mlx_softmax_axis(&smr, lm, -1, true, s), &smr);
    const ref_attn = try sc.astype(try sc.reshape(try sc.matmul(probs, v_sel), &.{ 1, T, H_q, D }), .bfloat16);

    const a_st = try cosineAndMaxDiff(try readF32Slice(a, fast_attn, s), try readF32Slice(a, ref_attn, s));
    try testing.expect(a_st.cos > 0.9999 and a_st.max_diff < 5e-3 and a_st.rel_l2 < 0.02);
}

test "nemochonk weights: partial MoE/GDP/DSA load failure unwinds cleanly without double-free" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const fx = try plugin_mod.conformanceFixture(a);
    const mem: sdk_fixture.MemDir = .{ .files = fx.files };
    const pd = mem.packDir();
    var cfg_bytes: []const u8 = "";
    var sf_bytes: []const u8 = "";
    for (fx.files) |f| {
        if (std.mem.eql(u8, f.name, "config.json")) cfg_bytes = f.bytes;
        if (std.mem.eql(u8, f.name, "model.safetensors")) sf_bytes = f.bytes;
    }

    var parsed: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(cfg_bytes), .{}, null, false, &parsed).isOk());
    defer config.freeParsed(&parsed);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = sf_bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const sf_len = try tmp.dir.realPathFile(testing.io, "model.safetensors", &path_buf);
    const sf_path = path_buf[0..sf_len];

    var wmap = try loadWeightsSingleFile(testing.allocator, sf_path);
    var res = Resident.adopt(wmap);
    defer res.deinit();
    _ = &wmap;
    const inner = res.source();

    const DropCtx = struct {
        inner: quant_abi.Source,
        drop_key: []const u8,

        fn get(ctx_p: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
            const self: *@This() = @ptrCast(@alignCast(ctx_p.?));
            if (std.mem.eql(u8, name.slice(), self.drop_key)) return .{};
            return self.inner.tensor(name.slice());
        }
    };

    const s = if (mlx.noGpuBackend() or mlx.virtualGpu()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
    defer if (mlx.noGpuBackend() or mlx.virtualGpu()) {
        _ = mlx.mlx_stream_free(s);
    };

    inline for (.{
        "layers.2.router_biases",
        "layers.2.experts.3.w2.weight",
        "layers.0.attention.o_norm.weight",
        "layers.2.attention.indexer.weights_proj.weight",
    }) |drop_key| {
        var dctx: DropCtx = .{ .inner = inner, .drop_key = drop_key };
        const filtered: quant_abi.Source = .{
            .ctx = &dctx,
            .get = &DropCtx.get,
        };
        const load_ctx: abi.LoadCtx = .{
            .model_dir = .of("."),
            .dir = &pd,
            .parsed = &parsed,
            .stream = .{ .ctx = s.ctx },
            .weights = &filtered,
            .stream_kind = abi.StreamKind.of(mlx.streamIsGpu(s)),
        };
        try testing.expectError(error.MissingWeight, plugin_mod.loadModel(&load_ctx));
    }
}

test "nemochonk parity helper: rejects one-sided zeros, length mismatch, and non-finite values" {
    const z = [_]f32{ 0.0, 0.0 };
    const nz = [_]f32{ 1.0, 2.0 };

    // Both zero: exact match.
    const zz = try cosineAndMaxDiff(&z, &z);
    try testing.expectEqual(@as(f64, 1.0), zz.cos);
    try testing.expectEqual(@as(f64, 0.0), zz.rel_l2);
    try testing.expectEqual(@as(f32, 0.0), zz.max_diff);

    // One side all-zero: cos MUST be 0.0 so any cosine threshold fails loudly.
    const z_nz = try cosineAndMaxDiff(&z, &nz);
    try testing.expectEqual(@as(f64, 0.0), z_nz.cos);
    try testing.expectApproxEqAbs(@as(f64, 1.0), z_nz.rel_l2, 1e-12);

    const nz_z = try cosineAndMaxDiff(&nz, &z);
    try testing.expectEqual(@as(f64, 0.0), nz_z.cos);
    try testing.expect(std.math.isInf(nz_z.rel_l2) and nz_z.rel_l2 > 0);

    // Non-finite values in either slice must error.
    const has_nan = [_]f32{ 1.0, std.math.nan(f32) };
    const has_inf = [_]f32{ 1.0, std.math.inf(f32) };
    const has_ninf = [_]f32{ -std.math.inf(f32), 2.0 };
    try testing.expectError(error.NonFiniteParityValue, cosineAndMaxDiff(&has_nan, &nz));
    try testing.expectError(error.NonFiniteParityValue, cosineAndMaxDiff(&nz, &has_nan));
    try testing.expectError(error.NonFiniteParityValue, cosineAndMaxDiff(&has_inf, &nz));
    try testing.expectError(error.NonFiniteParityValue, cosineAndMaxDiff(&nz, &has_ninf));

    // Length mismatch must error.
    const short = [_]f32{1.0};
    try testing.expectError(error.LengthMismatch, cosineAndMaxDiff(&short, &nz));
}

fn readF32Slice(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n: usize = mlx.mlx_array_size(c);
    const src = mlx.mlx_array_data_float32(c) orelse return error.NoData;
    return a.dupe(f32, src[0..n]);
}

fn readI32Slice(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]i32 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n: usize = mlx.mlx_array_size(c);
    const src = mlx.mlx_array_data_int32(c) orelse return error.NoData;
    return a.dupe(i32, src[0..n]);
}

const ParityStats = struct { cos: f64, max_diff: f32, rel_l2: f64 };

fn cosineAndMaxDiff(got: []const f32, want: []const f32) !ParityStats {
    if (got.len != want.len) return error.LengthMismatch;
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    var sq_err: f64 = 0;
    var md: f32 = 0;
    for (got, want) |g, w| {
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) return error.NonFiniteParityValue;
        dot += @as(f64, g) * @as(f64, w);
        ng += @as(f64, g) * @as(f64, g);
        nw += @as(f64, w) * @as(f64, w);
        const d = g - w;
        sq_err += @as(f64, d) * @as(f64, d);
        md = @max(md, @abs(d));
    }
    const cos: f64 = if (ng > 0 and nw > 0)
        dot / (@sqrt(ng) * @sqrt(nw))
    else if (ng == 0 and nw == 0)
        1.0
    else
        0.0;
    const rel: f64 = if (nw > 0)
        @sqrt(sq_err / nw)
    else if (ng == 0)
        0.0
    else
        std.math.inf(f64);
    return .{ .cos = cos, .max_diff = md, .rel_l2 = rel };
}

fn verifyParityFixture(dir_path: []const u8, label: []const u8) !void {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const pack_dir = try std.fmt.allocPrint(a, "{s}/pack", .{dir_path});
    const fix_file = try std.fmt.allocPrint(a, "{s}/fixture.safetensors", .{dir_path});
    const params_path = try std.fmt.allocPrint(a, "{s}/params.json", .{pack_dir});

    const params_bytes = std.Io.Dir.cwd().readFileAlloc(io, params_path, a, .limited(4 << 20)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };

    var root_dir = try std.Io.Dir.openDirAbsolute(io, pack_dir, .{ .iterate = true });
    defer root_dir.close(io);
    var fs_pd: FsPackDir = .{ .io = io, .root = root_dir };
    const pd = fs_pd.packDir();

    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of(""), .of(params_bytes), &pd));
    var parsed: abi.Parsed = .{};
    const pv = config.parse(&pd, .of(params_bytes), .{}, null, false, &parsed);
    if (!pv.isOk()) {
        std.debug.print("{s}: parse refused: {s}\n", .{ label, pv.why.slice() });
        return error.ParseFailed;
    }
    defer config.freeParsed(&parsed);

    // Load weights with `keepKey` filtering (verifies vision/MTP/qscale_act are dropped cleanly).
    const kk: @import("../../sdk/weights/load.zig").KeepKey = .{
        .ctx = &parsed,
        .keep = struct {
            fn f(ctx_p: *const anyopaque, key: []const u8) bool {
                return weights_mod.keepKey(@ptrCast(@alignCast(ctx_p)), .of(key));
            }
        }.f,
    };
    var wmap = try loadWeightsOpt(io, testing.allocator, pack_dir, .{ .vision = true, .keep_key = kk });
    var res = Resident.adopt(wmap);
    defer res.deinit();
    _ = &wmap;
    const src = res.source();

    const s = if (mlx.noGpuBackend() or mlx.virtualGpu()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
    defer if (mlx.noGpuBackend() or mlx.virtualGpu()) {
        _ = mlx.mlx_stream_free(s);
    };

    var load_v: abi.Verdict = .{};
    const mp = plugin_mod.table.load(&.{
        .model_dir = .of(pack_dir),
        .dir = &pd,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .weights = &src,
        .stream_kind = abi.StreamKind.of(mlx.streamIsGpu(s)),
    }, &load_v) orelse {
        std.debug.print("{s}: load failed: {s}\n", .{ label, load_v.why.slice() });
        return error.LoadFailed;
    };
    defer plugin_mod.table.unload(mp);
    const m: *plugin_mod.Model = @ptrCast(@alignCast(mp));

    var goldens = try loadWeightsSingleFile(testing.allocator, fix_file);
    defer goldens.deinit();

    const ids_i32 = try readI32Slice(a, goldens.get("input_ids").?, s);
    const prefill_len: usize = @intCast((try readI32Slice(a, goldens.get("prefill_len").?, s))[0]);
    const want_full = try readF32Slice(a, goldens.get("logits_full").?, s);
    const want_step = try readF32Slice(a, goldens.get("logits_step").?, s);
    const want_hidden = try readF32Slice(a, goldens.get("final_hidden").?, s);

    const tokens = try a.alloc(u32, ids_i32.len);
    for (ids_i32, tokens) |v, *o| o.* = @intCast(v);
    const ops = &test_cache.ops;

    // 1. Full prompt forward + per-block intermediate verification.
    var c_full = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_full.deinit();
    const nb = m.cfg.num_blocks;
    const mix_tr = try a.alloc(Array, nb);
    const ffn_tr = try a.alloc(Array, nb);
    const str_tr = try a.alloc(Array, nb);
    @memset(mix_tr, .{});
    @memset(ffn_tr, .{});
    @memset(str_tr, .{});
    defer {
        for (mix_tr) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (ffn_tr) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (str_tr) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
    }
    var trace: plugin_mod.DebugTrace = .{ .mixer_outs = mix_tr, .ffn_outs = ffn_tr, .streams = str_tr };
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const ids_arr = try sc.keep(mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{ 1, @intCast(tokens.len) }, 2, .uint32));
    const h_full = try plugin_mod.forwardRows(&sc, m, ids_arr, ops, &.{c_full.handle()}, &.{0}, 0, .{}, 0, false, .{}, &trace);
    const got_hidden = try readF32Slice(a, h_full, s);

    for (0..nb) |bi| {
        var kb: [64]u8 = undefined;
        if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_mixer_out", .{bi}))) |ref_m| {
            const m_got = try readF32Slice(a, mix_tr[bi], s);
            const m_ref = try readF32Slice(a, ref_m, s);
            const st = try cosineAndMaxDiff(m_got, m_ref);
            if (st.cos < 0.999) std.debug.print("{s} block {d} mixer: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.999 and st.rel_l2 < 0.05);
        }
        if (ffn_tr[bi].ctx != null) if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_ffn_out", .{bi}))) |ref_f| {
            const f_got = try readF32Slice(a, ffn_tr[bi], s);
            const f_ref = try readF32Slice(a, ref_f, s);
            const st = try cosineAndMaxDiff(f_got, f_ref);
            if (st.cos < 0.999) std.debug.print("{s} block {d} ffn: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.999 and st.rel_l2 < 0.05);
        };
        if (str_tr[bi].ctx != null) if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_streams", .{bi}))) |ref_s| {
            const s_got = try readF32Slice(a, str_tr[bi], s);
            const s_ref = try readF32Slice(a, ref_s, s);
            const st = try cosineAndMaxDiff(s_got, s_ref);
            if (st.cos < 0.9995) std.debug.print("{s} block {d} streams: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.9995 and st.rel_l2 < 0.05);
        };
    }

    const h_stat = try cosineAndMaxDiff(got_hidden, want_hidden);
    std.debug.print("[nemochonk parity {s}] final_hidden: cos={d:.6} rel_l2={d:.6} max_diff={d:.5}\n", .{ label, h_stat.cos, h_stat.rel_l2, h_stat.max_diff });
    try testing.expect(h_stat.cos > 0.9995 and h_stat.rel_l2 < 0.05);

    // 2. Table forward: full prefill logits.
    var c_full2 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_full2.deinit();
    var out_full: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_full2.handle()}),
        .cache_ops = ops,
    }, &out_full).isOk());
    const got_full = try conformance.consumeF32(a, out_full.logits);
    const full_stat = try cosineAndMaxDiff(got_full, want_full);
    std.debug.print("[nemochonk parity {s}] logits_full:  cos={d:.6} rel_l2={d:.6} max_diff={d:.5}\n", .{ label, full_stat.cos, full_stat.rel_l2, full_stat.max_diff });
    try testing.expect(full_stat.cos > 0.9995 and full_stat.rel_l2 < 0.05);

    // 3. Table forward: split prefill + multi-step decode vs `logits_step`.
    var c_step = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_step.deinit();
    const V: usize = m.cfg.vocab_size;
    var step_logits = try a.alloc(f32, tokens.len * V);

    var out_pre: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = @intCast(prefill_len),
        .tokens = .of(tokens[0..prefill_len]),
        .slots = .of(&.{2}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_step.handle()}),
        .cache_ops = ops,
    }, &out_pre).isOk());
    const pre_l = try conformance.consumeF32(a, out_pre.logits);
    @memcpy(step_logits[0 .. prefill_len * V], pre_l);

    for (prefill_len..tokens.len) |pos| {
        var out_d: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(mp, &.{
            .mode = .decode,
            .logits = .last_row,
            .rows = 1,
            .tokens = .of(tokens[pos .. pos + 1]),
            .slots = .of(&.{2}),
            .positions = .of(&.{@intCast(pos)}),
            .caches = .of(&.{c_step.handle()}),
            .cache_ops = ops,
        }, &out_d).isOk());
        const dl = try conformance.consumeF32(a, out_d.logits);
        @memcpy(step_logits[pos * V ..][0..V], dl);
    }

    const step_stat = try cosineAndMaxDiff(step_logits, want_step);
    const self_stat = try cosineAndMaxDiff(step_logits, got_full);
    std.debug.print("[nemochonk parity {s}] logits_step:  cos={d:.6} rel_l2={d:.6} max_diff={d:.5} (self full-vs-step max={d:.5})\n", .{ label, step_stat.cos, step_stat.rel_l2, step_stat.max_diff, self_stat.max_diff });
    try testing.expect(step_stat.cos > 0.9995 and step_stat.rel_l2 < 0.05);
    try testing.expect(self_stat.max_diff < 5e-2);

    // Verify top-1 argmax at every position with margin > 0.01 (and within golden top-2 on near-ties).
    for (0..tokens.len) |pos| {
        const g_row = step_logits[pos * V ..][0..V];
        const w_row = want_step[pos * V ..][0..V];
        var g_best: usize = 0;
        var w_best: usize = 0;
        for (1..V) |j| {
            if (g_row[j] > g_row[g_best]) g_best = j;
            if (w_row[j] > w_row[w_best]) w_best = j;
        }
        var w_second: usize = if (w_best == 0) 1 else 0;
        for (0..V) |j| {
            if (j != w_best and w_row[j] > w_row[w_second]) w_second = j;
        }
        if (w_row[w_best] - w_row[w_second] > 0.01) {
            try testing.expectEqual(w_best, g_best);
        } else {
            try testing.expect(g_best == w_best or g_best == w_second);
        }
    }
}

test "nemochonk parity: Nano 95B-A7B synthetic consolidated pack matches vLLM PyTorch golden" {
    try verifyParityFixture("/tmp/nemochonk-fixtures/nano", "nano");
}

test "nemochonk parity: Flash 422B-A24B synthetic consolidated pack (FP32 residual, logit bias, sparse topk, shared indexer) matches vLLM PyTorch golden" {
    try verifyParityFixture("/tmp/nemochonk-fixtures/flash", "flash");
}

fn readU8Slice(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]u8 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n: usize = mlx.mlx_array_size(c);
    const src = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
    return a.dupe(u8, src[0..n]);
}

test "nemochonk parity: Pixtral Vision multi-image (56x84 + 84x28) end-to-end matches vLLM PyTorch golden" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const dir_path = "/tmp/nemochonk-fixtures/vision";
    const pack_dir = try std.fmt.allocPrint(a, "{s}/pack", .{dir_path});
    const fix_file = try std.fmt.allocPrint(a, "{s}/fixture.safetensors", .{dir_path});
    const params_path = try std.fmt.allocPrint(a, "{s}/params.json", .{pack_dir});

    const params_bytes = std.Io.Dir.cwd().readFileAlloc(io, params_path, a, .limited(4 << 20)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };

    var root_dir = try std.Io.Dir.openDirAbsolute(io, pack_dir, .{ .iterate = true });
    defer root_dir.close(io);
    var fs_pd: FsPackDir = .{ .io = io, .root = root_dir };
    const pd = fs_pd.packDir();

    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of(""), .of(params_bytes), &pd));
    var parsed: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(params_bytes), .{}, null, false, &parsed).isOk());
    defer config.freeParsed(&parsed);
    try testing.expect(parsed.caps.images);
    try testing.expectEqual(@as(u32, 10), parsed.placeholder_ids.image);

    const kk: @import("../../sdk/weights/load.zig").KeepKey = .{
        .ctx = &parsed,
        .keep = struct {
            fn f(ctx_p: *const anyopaque, key: []const u8) bool {
                return weights_mod.keepKey(@ptrCast(@alignCast(ctx_p)), .of(key));
            }
        }.f,
    };
    var wmap = try loadWeightsOpt(io, testing.allocator, pack_dir, .{ .vision = true, .keep_key = kk });
    var res = Resident.adopt(wmap);
    defer res.deinit();
    _ = &wmap;
    const src = res.source();

    const s = if (mlx.noGpuBackend() or mlx.virtualGpu()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
    defer if (mlx.noGpuBackend() or mlx.virtualGpu()) {
        _ = mlx.mlx_stream_free(s);
    };

    var load_v: abi.Verdict = .{};
    const mp = plugin_mod.table.load(&.{
        .model_dir = .of(pack_dir),
        .dir = &pd,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .weights = &src,
        .stream_kind = abi.StreamKind.of(mlx.streamIsGpu(s)),
    }, &load_v) orelse {
        std.debug.print("vision: load failed: {s}\n", .{load_v.why.slice()});
        return error.LoadFailed;
    };
    defer plugin_mod.table.unload(mp);
    const m: *plugin_mod.Model = @ptrCast(@alignCast(mp));
    try testing.expect(m.vision != null);

    var goldens = try loadWeightsSingleFile(testing.allocator, fix_file);
    defer goldens.deinit();

    const dummy_tok: abi.TextTokens = .{ .ctx = null, .encode = struct {
        fn f(_: ?*anyopaque, _: abi.Str, _: [*]u32, _: u32) callconv(.c) u32 {
            return 0;
        }
    }.f };

    // 1. Prepare + placeholder_rows + tower for both non-square images.
    var proj_arrs: [2]Array = .{ .{}, .{} };
    defer for (proj_arrs) |arr| if (arr.ctx != null) {
        _ = mlx.mlx_array_free(arr);
    };

    for (0..2) |img_i| {
        var kb: [64]u8 = undefined;
        const rgb_arr = goldens.get(try std.fmt.bufPrint(&kb, "image_{d}_rgb_u8", .{img_i})).?;
        const rgb_sh = mlx.getShape(rgb_arr);
        const rgb_u8 = try readU8Slice(a, rgb_arr, s);

        var item: abi.MediaItem = .{};
        const pv = plugin_mod.table.media.?.prepare(&parsed, &.{
            .kind = .image,
            .rgb = .of(rgb_u8),
            .width = @intCast(rgb_sh[1]),
            .height = @intCast(rgb_sh[0]),
            .frames = 1,
        }, 0, &item);
        try testing.expect(pv.isOk());
        defer if (item.pixels.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = item.pixels.ctx });
        };

        // Verify normalized pixels match golden HWC.
        const got_px = try readF32Slice(a, .{ .ctx = item.pixels.ctx }, s);
        const want_px = try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "image_{d}_pixels_hwc", .{img_i})).?, s);
        const px_st = try cosineAndMaxDiff(got_px, want_px);
        try testing.expect(px_st.max_diff < 1e-5);

        // Verify grid & placeholder_rows match golden tokens.
        const want_grid = try readI32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "image_{d}_grid", .{img_i})).?, s);
        const want_toks = try readI32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "image_{d}_tokens", .{img_i})).?, s);
        try testing.expectEqual(@as(u32, @intCast(want_grid[0] * want_grid[1])), item.rows);
        var tok_buf: [64]u32 = undefined;
        const n_tok = plugin_mod.table.media.?.placeholder_rows.?(&parsed, &item, &dummy_tok, &tok_buf, tok_buf.len);
        try testing.expectEqual(want_toks.len, n_tok);
        for (want_toks, 0..) |wt, j| try testing.expectEqual(@as(u32, @intCast(wt)), tok_buf[j]);

        // Verify ViT intermediate, patch_merger intermediate, and projected image embeds.
        var vtr: vision_mod.DebugTrace = .{};
        defer vtr.deinit();
        const proj_dbg = try m.vision.?.forwardWithDebug(.{ .ctx = item.pixels.ctx }, item.grid[1], item.grid[2], &vtr);
        defer _ = mlx.mlx_array_free(proj_dbg);

        const vit_st = try cosineAndMaxDiff(try readF32Slice(a, vtr.vit_out, s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "vision_encoder_out_{d}", .{img_i})).?, s));
        const mrg_st = try cosineAndMaxDiff(try readF32Slice(a, vtr.merged_out, s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "patch_merger_out_{d}", .{img_i})).?, s));
        try testing.expect(vit_st.cos > 0.999 and vit_st.rel_l2 < 0.05);
        try testing.expect(mrg_st.cos > 0.999 and mrg_st.rel_l2 < 0.05);

        // Also exercise the C-ABI `MediaHooks.tower` entrypoint directly.
        var out_arr: abi.Array = .{};
        try testing.expect(plugin_mod.table.media.?.tower(mp, &item, &out_arr).isOk());
        proj_arrs[img_i] = .{ .ctx = out_arr.ctx };

        const proj_st = try cosineAndMaxDiff(try readF32Slice(a, proj_arrs[img_i], s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "projected_image_embeds_{d}", .{img_i})).?, s));
        std.debug.print("[nemochonk vision img {d}] vit cos={d:.6} merger cos={d:.6} proj cos={d:.6} rel_l2={d:.6}\n", .{ img_i, vit_st.cos, mrg_st.cos, proj_st.cos, proj_st.rel_l2 });
        try testing.expect(proj_st.cos > 0.999 and proj_st.rel_l2 < 0.05);
    }

    // 2. Concatenate both images' projected rows into `[1, 9, H]` and run full + chunked multimodal prefill + decode!
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const media_cat = try sc.concat(&proj_arrs, 0);
    const msh = mlx.getShape(media_cat);
    const media_3d = try sc.reshape(media_cat, &.{ 1, msh[0], msh[1] });
    try mlx.check(mlx.mlx_array_eval(media_3d));

    const ids_i32 = try readI32Slice(a, goldens.get("input_ids").?, s);
    const prefill_len: usize = @intCast((try readI32Slice(a, goldens.get("prefill_len").?, s))[0]);
    const want_full = try readF32Slice(a, goldens.get("logits_full").?, s);
    const want_step = try readF32Slice(a, goldens.get("logits_step").?, s);
    const want_hidden = try readF32Slice(a, goldens.get("final_hidden").?, s);
    const tokens = try a.alloc(u32, ids_i32.len);
    for (ids_i32, tokens) |v_id, *o| o.* = @intCast(v_id);
    const ops = &test_cache.ops;
    const V: usize = m.cfg.vocab_size;

    // Arm A: full 26-token multimodal prefill.
    var c_full = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_full.deinit();
    var out_full: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .want_hidden = true,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_full.handle()}),
        .cache_ops = ops,
        .media = .{ .ctx = media_3d.ctx },
        .media_offset = 0,
    }, &out_full).isOk());
    const got_hidden = try conformance.consumeF32(a, out_full.hidden);
    const got_full = try conformance.consumeF32(a, out_full.logits);
    const h_st = try cosineAndMaxDiff(got_hidden, want_hidden);
    const full_st = try cosineAndMaxDiff(got_full, want_full);
    std.debug.print("[nemochonk vision] final_hidden: cos={d:.6} rel_l2={d:.6}\n", .{ h_st.cos, h_st.rel_l2 });
    std.debug.print("[nemochonk vision] logits_full:  cos={d:.6} rel_l2={d:.6}\n", .{ full_st.cos, full_st.rel_l2 });
    try testing.expect(h_st.cos > 0.999 and h_st.rel_l2 < 0.05);
    try testing.expect(full_st.cos > 0.999 and full_st.rel_l2 < 0.05);

    // Arm B: chunked multimodal prefill (splitting INSIDE the multi-image span to test `media_offset`!) + 3 text decode steps.
    var c_step = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_step.deinit();
    var step_logits = try a.alloc(f32, tokens.len * V);
    const split_at: usize = 12;
    var chunk0_imgs: u32 = 0;
    for (tokens[0..split_at]) |tid| if (tid == parsed.placeholder_ids.image) {
        chunk0_imgs += 1;
    };

    var out_c0: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = @intCast(split_at),
        .tokens = .of(tokens[0..split_at]),
        .slots = .of(&.{2}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_step.handle()}),
        .cache_ops = ops,
        .media = .{ .ctx = media_3d.ctx },
        .media_offset = 0,
    }, &out_c0).isOk());
    @memcpy(step_logits[0 .. split_at * V], try conformance.consumeF32(a, out_c0.logits));

    var out_c1: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = @intCast(prefill_len - split_at),
        .tokens = .of(tokens[split_at..prefill_len]),
        .slots = .of(&.{2}),
        .positions = .of(&.{@intCast(split_at)}),
        .caches = .of(&.{c_step.handle()}),
        .cache_ops = ops,
        .media = .{ .ctx = media_3d.ctx },
        .media_offset = chunk0_imgs,
    }, &out_c1).isOk());
    @memcpy(step_logits[split_at * V .. prefill_len * V], try conformance.consumeF32(a, out_c1.logits));

    for (prefill_len..tokens.len) |pos| {
        var out_d: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(mp, &.{
            .mode = .decode,
            .logits = .last_row,
            .rows = 1,
            .tokens = .of(tokens[pos .. pos + 1]),
            .slots = .of(&.{2}),
            .positions = .of(&.{@intCast(pos)}),
            .caches = .of(&.{c_step.handle()}),
            .cache_ops = ops,
        }, &out_d).isOk());
        @memcpy(step_logits[pos * V ..][0..V], try conformance.consumeF32(a, out_d.logits));
    }

    const step_st = try cosineAndMaxDiff(step_logits, want_step);
    const self_st = try cosineAndMaxDiff(step_logits, got_full);
    std.debug.print("[nemochonk vision] logits_step:  cos={d:.6} rel_l2={d:.6} (chunked+decode vs full max={d:.5})\n", .{ step_st.cos, step_st.rel_l2, self_st.max_diff });
    try testing.expect(step_st.cos > 0.999 and step_st.rel_l2 < 0.05);
    try testing.expect(self_st.max_diff < 5e-2);

    for (0..tokens.len) |pos| {
        const g_row = step_logits[pos * V ..][0..V];
        const w_row = want_step[pos * V ..][0..V];
        var g_best: usize = 0;
        var w_best: usize = 0;
        for (1..V) |j| {
            if (g_row[j] > g_row[g_best]) g_best = j;
            if (w_row[j] > w_row[w_best]) w_best = j;
        }
        var w_second: usize = if (w_best == 0) 1 else 0;
        for (0..V) |j| {
            if (j != w_best and w_row[j] > w_row[w_second]) w_second = j;
        }
        if (w_row[w_best] - w_row[w_second] > 0.01) {
            try testing.expectEqual(w_best, g_best);
        } else {
            try testing.expect(g_best == w_best or g_best == w_second);
        }
    }
}

/// Truncate KV layers of a `TestCache` to `keep_kv` rows, and (when `accept_idx` is set) roll back
/// GDP `.conv` and `.ssm` states from `.conv_input` and `.state_seq` exactly as the engine does on partial accept.
fn rollbackTestCache(c: *test_cache.TestCache, keep_kv: u64, accept_idx: ?u32, conv_w: u32, s: mlx.mlx_stream) !void {
    for (c.layers) |*l| {
        if (l.k.ctx != null and l.rows > keep_kv) {
            const ksh = mlx.getShape(l.k);
            const vsh = mlx.getShape(l.v);
            var nk = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&nk, l.k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ksh[0], ksh[1], @intCast(keep_kv), ksh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            _ = mlx.mlx_array_free(l.k);
            l.k = nk;
            var nv = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&nv, l.v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ vsh[0], vsh[1], @intCast(keep_kv), vsh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            _ = mlx.mlx_array_free(l.v);
            l.v = nv;
            l.rows = keep_kv;
        }
        if (accept_idx) |a| {
            if (l.conv_input.ctx != null) {
                const csh = mlx.getShape(l.conv_input);
                const lo: c_int = @intCast(a + 1);
                const hi: c_int = lo + @as(c_int, @intCast(conv_w - 1));
                var nc = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&nc, l.conv_input, &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ csh[0], hi, csh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                if (l.conv.ctx != null) _ = mlx.mlx_array_free(l.conv);
                l.conv = nc;
            }
            if (l.state_seq.ctx != null) {
                const ssh = mlx.getShape(l.state_seq);
                const ai: c_int = @intCast(a);
                var sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, l.state_seq, &[_]c_int{ ai, 0, 0, 0, 0 }, 5, &[_]c_int{ ai + 1, ssh[1], ssh[2], ssh[3], ssh[4] }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
                var ns = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&ns, sl, &[_]c_int{ ssh[1], ssh[2], ssh[3], ssh[4] }, 4, s));
                if (l.ssm.ctx != null) _ = mlx.mlx_array_free(l.ssm);
                l.ssm = ns;
            }
        }
    }
}

fn argmaxSlice(xs: []const f32) u32 {
    var best: usize = 0;
    for (1..xs.len) |i| if (xs[i] > xs[best]) {
        best = i;
    };
    return @intCast(best);
}

test "nemochonk mtp: HeadHooks.load declines MissingMtpWeight on non-MTP pack, and verify capture-rollback matches serial decode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));

    // Non-MTP pack: HeadHooks.load MUST return .unsupported with exact sentinel "MissingMtpWeight".
    const lv = plugin_mod.table.spec.?.head.?.load(pack.model, &.{
        .model_dir = .{},
        .dir = undefined,
        .parsed = &pack.parsed,
        .stream = .{ .ctx = m.s.ctx },
    });
    try testing.expectEqual(abi.Verdict.Code.unsupported, lv.code);
    try testing.expectEqualStrings("MissingMtpWeight", lv.why.slice());

    // Hermetic verify + partial-accept rollback on GDP+DSA hybrid trunk matches serial decode.
    const prompt = [_]u32{ 3, 17, 5, 42 };
    const verify_toks = [_]u32{ 9, 61, 12, 7 }; // verify 4 tokens, accept a=1 (keep 9, 61), drop (12, 7)
    const next_tok = [_]u32{25};
    const ops = &test_cache.ops;

    // Arm A: prefill -> verify(4) -> rollback(a=1) -> decode(25)
    var c_spec = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_spec.deinit();
    var out_p: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .want_hidden = true,
        .rows = prompt.len,
        .tokens = .of(&prompt),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_spec.handle()}),
        .cache_ops = ops,
    }, &out_p).isOk());
    // Verify `out.hidden` is 3-D `[1, prompt.len, H]` even when `logits == .last_row`!
    const hsh = mlx.getShape(.{ .ctx = out_p.hidden.ctx });
    try testing.expectEqual(@as(usize, 3), hsh.len);
    try testing.expectEqual(@as(c_int, 1), hsh[0]);
    try testing.expectEqual(@as(c_int, prompt.len), hsh[1]);
    try testing.expectEqual(@as(c_int, @intCast(m.cfg.hidden_size)), hsh[2]);
    _ = mlx.mlx_array_free(.{ .ctx = out_p.logits.ctx });
    _ = mlx.mlx_array_free(.{ .ctx = out_p.hidden.ctx });

    var out_v: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .verify,
        .logits = .all_rows,
        .want_hidden = true,
        .rows = verify_toks.len,
        .tokens = .of(&verify_toks),
        .slots = .of(&.{1}),
        .positions = .of(&.{prompt.len}),
        .caches = .of(&.{c_spec.handle()}),
        .cache_ops = ops,
    }, &out_v).isOk());
    _ = mlx.mlx_array_free(.{ .ctx = out_v.logits.ctx });
    _ = mlx.mlx_array_free(.{ .ctx = out_v.hidden.ctx });
    // Verify GDP layer 0 wrote `.conv_input` and `.state_seq` `[4, 1, H, Dv, Dk]`.
    try testing.expect(c_spec.layers[0].conv_input.ctx != null);
    try testing.expect(c_spec.layers[0].state_seq.ctx != null);
    try testing.expectEqual(@as(c_int, 4), mlx.getShape(c_spec.layers[0].state_seq)[0]);

    try rollbackTestCache(&c_spec, prompt.len + 2, 1, m.cfg.gdp_conv_kernel, m.s);

    var out_after: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .decode,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&next_tok),
        .slots = .of(&.{1}),
        .positions = .of(&.{prompt.len + 2}),
        .caches = .of(&.{c_spec.handle()}),
        .cache_ops = ops,
    }, &out_after).isOk());
    const got_after = try conformance.consumeF32(a, out_after.logits);

    // Arm B: clean serial prefill(prompt) + decode(9) + decode(61) + decode(25)
    var c_ref = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_ref.deinit();
    var out_rp: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .none,
        .rows = prompt.len,
        .tokens = .of(&prompt),
        .slots = .of(&.{2}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_ref.handle()}),
        .cache_ops = ops,
    }, &out_rp).isOk());
    for ([_]u32{ 9, 61 }, 0..) |tok, i| {
        var tmp: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .decode,
            .logits = .none,
            .rows = 1,
            .tokens = .of(&.{tok}),
            .slots = .of(&.{2}),
            .positions = .of(&.{@intCast(prompt.len + i)}),
            .caches = .of(&.{c_ref.handle()}),
            .cache_ops = ops,
        }, &tmp).isOk());
    }
    var out_ref: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .decode,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&next_tok),
        .slots = .of(&.{2}),
        .positions = .of(&.{prompt.len + 2}),
        .caches = .of(&.{c_ref.handle()}),
        .cache_ops = ops,
    }, &out_ref).isOk());
    const want_after = try conformance.consumeF32(a, out_ref.logits);
    for (got_after, want_after) |g, w| try testing.expectApproxEqAbs(w, g, 1e-4);
}

test "nemochonk parity: MTP depth=3 drafting, verify rollback, and speculative vs greedy decode match vLLM PyTorch golden" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const dir_path = "/tmp/nemochonk-fixtures/mtp";
    const pack_dir = try std.fmt.allocPrint(a, "{s}/pack", .{dir_path});
    const fix_file = try std.fmt.allocPrint(a, "{s}/fixture.safetensors", .{dir_path});
    const params_path = try std.fmt.allocPrint(a, "{s}/params.json", .{pack_dir});

    const params_bytes = std.Io.Dir.cwd().readFileAlloc(io, params_path, a, .limited(4 << 20)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };

    var root_dir = try std.Io.Dir.openDirAbsolute(io, pack_dir, .{ .iterate = true });
    defer root_dir.close(io);
    var fs_pd: FsPackDir = .{ .io = io, .root = root_dir };
    const pd = fs_pd.packDir();

    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of(""), .of(params_bytes), &pd));
    var parsed: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(params_bytes), .{}, null, false, &parsed).isOk());
    defer config.freeParsed(&parsed);
    try testing.expectEqual(abi.MtpLayout.in_checkpoint, parsed.spec.mtp_layout);
    try testing.expectEqual(@as(u8, 3), parsed.spec.mtp_default_depth);
    try testing.expect(parsed.spec.head_reads_final_norm);

    const kk: @import("../../sdk/weights/load.zig").KeepKey = .{
        .ctx = &parsed,
        .keep = struct {
            fn f(ctx_p: *const anyopaque, key: []const u8) bool {
                return weights_mod.keepKey(@ptrCast(@alignCast(ctx_p)), .of(key));
            }
        }.f,
    };
    var wmap = try loadWeightsOpt(io, testing.allocator, pack_dir, .{ .keep_key = kk });
    var res = Resident.adopt(wmap);
    defer res.deinit();
    _ = &wmap;
    const src = res.source();

    const s = if (mlx.noGpuBackend() or mlx.virtualGpu()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
    defer if (mlx.noGpuBackend() or mlx.virtualGpu()) {
        _ = mlx.mlx_stream_free(s);
    };

    const load_ctx: abi.LoadCtx = .{
        .model_dir = .of(pack_dir),
        .dir = &pd,
        .parsed = &parsed,
        .stream = .{ .ctx = s.ctx },
        .weights = &src,
        .stream_kind = abi.StreamKind.of(mlx.streamIsGpu(s)),
    };
    var load_v: abi.Verdict = .{};
    const mp = plugin_mod.table.load(&load_ctx, &load_v) orelse {
        std.debug.print("mtp: load failed: {s}\n", .{load_v.why.slice()});
        return error.LoadFailed;
    };
    defer plugin_mod.table.unload(mp);
    const m: *plugin_mod.Model = @ptrCast(@alignCast(mp));
    const head_hooks = plugin_mod.table.spec.?.head.?;
    try testing.expect(head_hooks.load(mp, &load_ctx).isOk());

    var goldens = try loadWeightsSingleFile(testing.allocator, fix_file);
    defer goldens.deinit();

    const prompt_i32 = try readI32Slice(a, goldens.get("prompt_ids").?, s);
    const prompt = try a.alloc(u32, prompt_i32.len);
    for (prompt_i32, prompt) |v, *o| o.* = @intCast(v);
    const ops = &test_cache.ops;
    const V: usize = m.cfg.vocab_size;
    const H: c_int = @intCast(m.cfg.hidden_size);

    // ── Round 0: Target prefill + MTP prefill sub-stage check + depth=3 sequential draft ──
    var c_tgt = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_tgt.deinit();
    var out_tp: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .want_hidden = true,
        .rows = @intCast(prompt.len),
        .tokens = .of(prompt),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_tgt.handle()}),
        .cache_ops = ops,
    }, &out_tp).isOk());
    const tp_hidden_arr: Array = .{ .ctx = out_tp.hidden.ctx };
    defer _ = mlx.mlx_array_free(tp_hidden_arr);
    const got_tp_logits = try conformance.consumeF32(a, out_tp.logits);
    const got_tp_hidden = try readF32Slice(a, tp_hidden_arr, s);

    const tp_h_st = try cosineAndMaxDiff(got_tp_hidden, try readF32Slice(a, goldens.get("target_prefill_hidden").?, s));
    const tp_l_st = try cosineAndMaxDiff(got_tp_logits, try readF32Slice(a, goldens.get("target_prefill_logits").?, s));
    try testing.expect(tp_h_st.cos > 0.9995 and tp_h_st.rel_l2 < 0.05);
    try testing.expect(tp_l_st.cos > 0.9995 and tp_l_st.rel_l2 < 0.05);
    const y0 = argmaxSlice(got_tp_logits[(prompt.len - 1) * V ..][0..V]);
    try testing.expectEqual(@as(u32, @intCast((try readI32Slice(a, goldens.get("target_first_token").?, s))[0])), y0);

    // MTP prefill sub-stage verification (proj_out, attn_out, ffn_out, all-rows hidden).
    var mtp_pre_ids = try a.alloc(u32, prompt.len);
    @memcpy(mtp_pre_ids[0 .. prompt.len - 1], prompt[1..]);
    mtp_pre_ids[prompt.len - 1] = y0;
    {
        var c_dbg = try test_cache.TestCache.init(a, 1);
        defer c_dbg.deinit();
        var mtr: mtp_mod.DebugTrace = .{};
        defer mtr.deinit();
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const ids_arr = try sc.keep(mlx.mlx_array_new_data(mtp_pre_ids.ptr, &[_]c_int{ 1, @intCast(mtp_pre_ids.len) }, 2, .uint32));
        const mh_all = try mtp_mod.forwardRows(&sc, m, &m.mtp.?, ids_arr, tp_hidden_arr, .{}, 0, ops, &.{c_dbg.handle()}, false, &mtr);
        const mp_st = try cosineAndMaxDiff(try readF32Slice(a, mtr.proj_out, s), try readF32Slice(a, goldens.get("mtp_step0_proj_out").?, s));
        const ma_st = try cosineAndMaxDiff(try readF32Slice(a, mtr.attn_out, s), try readF32Slice(a, goldens.get("mtp_step0_attn_out").?, s));
        const mf_st = try cosineAndMaxDiff(try readF32Slice(a, mtr.ffn_out, s), try readF32Slice(a, goldens.get("mtp_step0_ffn_out").?, s));
        const mh_st = try cosineAndMaxDiff(try readF32Slice(a, mh_all, s), try readF32Slice(a, goldens.get("mtp_prefill_hidden").?, s));
        try testing.expect(mp_st.cos > 0.999 and mp_st.rel_l2 < 0.05);
        try testing.expect(ma_st.cos > 0.999 and ma_st.rel_l2 < 0.05);
        try testing.expect(mf_st.cos > 0.999 and mf_st.rel_l2 < 0.05);
        try testing.expect(mh_st.cos > 0.999 and mh_st.rel_l2 < 0.05);
    }

    // Exercise C-ABI `HeadHooks.forward` for Round 0 prefill + depth=3 sequential drafting.
    var c_mtp = try test_cache.TestCache.init(a, 1);
    defer c_mtp.deinit();
    const want_r0_drafts = try readI32Slice(a, goldens.get("mtp_draft_tokens").?, s);
    var r0_drafts: [3]u32 = undefined;
    var cur_h: Array = .{};
    defer if (cur_h.ctx != null) {
        _ = mlx.mlx_array_free(cur_h);
    };

    for (0..3) |step_k| {
        var out_mh: abi.ForwardOut = .{};
        const step_toks: []const u32 = if (step_k == 0) mtp_pre_ids else r0_drafts[step_k - 1 .. step_k];
        const step_hin: abi.Array = if (step_k == 0) .{ .ctx = tp_hidden_arr.ctx } else .{ .ctx = cur_h.ctx };
        try testing.expect(head_hooks.forward(mp, &.{
            .mode = if (step_k == 0) .prefill else .decode,
            .logits = .last_row,
            .want_hidden = true,
            .rows = @intCast(step_toks.len),
            .tokens = .of(step_toks),
            .slots = .of(&.{1}),
            .positions = .of(&.{0}),
            .caches = .of(&.{c_mtp.handle()}),
            .cache_ops = ops,
            .hidden_in = step_hin,
            .head = 0,
        }, &out_mh).isOk());
        if (cur_h.ctx != null) _ = mlx.mlx_array_free(cur_h);
        cur_h = .{ .ctx = out_mh.hidden.ctx };

        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const l_arr = try plugin_mod.projectLmHead(&sc, m, try sc.reshape(cur_h, &.{ 1, H }));
        const got_h = try readF32Slice(a, cur_h, s);
        const got_l = try readF32Slice(a, l_arr, s);
        var kb: [64]u8 = undefined;
        const h_st = try cosineAndMaxDiff(got_h, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "mtp_draft_step{d}_hidden", .{step_k})).?, s));
        const l_st = try cosineAndMaxDiff(got_l, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "mtp_draft_step{d}_logits", .{step_k})).?, s));
        std.debug.print("[nemochonk mtp R0 step {d}] hidden cos={d:.6} logits cos={d:.6}\n", .{ step_k, h_st.cos, l_st.cos });
        try testing.expect(h_st.cos > 0.999 and h_st.rel_l2 < 0.05);
        try testing.expect(l_st.cos > 0.999 and l_st.rel_l2 < 0.05);
        r0_drafts[step_k] = argmaxSlice(got_l);
        try testing.expectEqual(@as(u32, @intCast(want_r0_drafts[step_k])), r0_drafts[step_k]);
    }

    // ── Round 1: 4-token verify + partial accept rollback + target-grounded MTP sync + depth=3 draft ──
    const verify_ids = [_]u32{ y0, r0_drafts[0], r0_drafts[1], r0_drafts[2] };
    var out_v: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .verify,
        .logits = .all_rows,
        .want_hidden = true,
        .rows = verify_ids.len,
        .tokens = .of(&verify_ids),
        .slots = .of(&.{1}),
        .positions = .of(&.{@intCast(prompt.len)}),
        .caches = .of(&.{c_tgt.handle()}),
        .cache_ops = ops,
    }, &out_v).isOk());
    const v_hid_arr: Array = .{ .ctx = out_v.hidden.ctx };
    defer _ = mlx.mlx_array_free(v_hid_arr);
    const got_v_logits = try conformance.consumeF32(a, out_v.logits);
    const vl_st = try cosineAndMaxDiff(got_v_logits, try readF32Slice(a, goldens.get("target_verify_logits").?, s));
    const vh_st = try cosineAndMaxDiff(try readF32Slice(a, v_hid_arr, s), try readF32Slice(a, goldens.get("target_verify_hidden").?, s));
    try testing.expect(vl_st.cos > 0.9995 and vl_st.rel_l2 < 0.05);
    try testing.expect(vh_st.cos > 0.9995 and vh_st.rel_l2 < 0.05);

    const accept_count: u32 = @intCast((try readI32Slice(a, goldens.get("round1_accept_count").?, s))[0]);
    const bonus_tok: u32 = @intCast((try readI32Slice(a, goldens.get("round1_bonus_token").?, s))[0]);
    // Roll back target (GDP via .conv_input/.state_seq, DSA via KV truncate) and MTP head KV to committed length `prompt.len`.
    try rollbackTestCache(&c_tgt, prompt.len + accept_count + 1, accept_count, m.cfg.gdp_conv_kernel, s);
    try rollbackTestCache(&c_mtp, prompt.len, null, 0, s);

    // Target-grounded MTP sync on `accept_count + 1` committed rows + next depth=3 draft.
    const r1_sync_i32 = try readI32Slice(a, goldens.get("round1_sync_ids").?, s);
    const r1_sync_ids = try a.alloc(u32, r1_sync_i32.len);
    for (r1_sync_i32, r1_sync_ids) |v, *o| o.* = @intCast(v);
    try testing.expectEqual(bonus_tok, r1_sync_ids[r1_sync_ids.len - 1]);

    var v_hid_kept = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_hid_kept);
    try mlx.check(mlx.mlx_slice(&v_hid_kept, v_hid_arr, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(accept_count + 1), H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    const want_r1_drafts = try readI32Slice(a, goldens.get("round1_draft_tokens").?, s);
    var r1_drafts: [3]u32 = undefined;
    for (0..3) |step_k| {
        var out_mh: abi.ForwardOut = .{};
        const step_toks: []const u32 = if (step_k == 0) r1_sync_ids else r1_drafts[step_k - 1 .. step_k];
        const step_hin: abi.Array = if (step_k == 0) .{ .ctx = v_hid_kept.ctx } else .{ .ctx = cur_h.ctx };
        try testing.expect(head_hooks.forward(mp, &.{
            .mode = if (step_k == 0) .prefill else .decode,
            .logits = .last_row,
            .want_hidden = true,
            .rows = @intCast(step_toks.len),
            .tokens = .of(step_toks),
            .slots = .of(&.{1}),
            .positions = .of(&.{0}),
            .caches = .of(&.{c_mtp.handle()}),
            .cache_ops = ops,
            .hidden_in = step_hin,
            .head = 0,
        }, &out_mh).isOk());
        if (cur_h.ctx != null) _ = mlx.mlx_array_free(cur_h);
        cur_h = .{ .ctx = out_mh.hidden.ctx };

        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const l_arr = try plugin_mod.projectLmHead(&sc, m, try sc.reshape(cur_h, &.{ 1, H }));
        const got_h = try readF32Slice(a, cur_h, s);
        const got_l = try readF32Slice(a, l_arr, s);
        var kb: [64]u8 = undefined;
        const h_st = try cosineAndMaxDiff(got_h, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "round1_draft_step{d}_hidden", .{step_k})).?, s));
        const l_st = try cosineAndMaxDiff(got_l, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "round1_draft_step{d}_logits", .{step_k})).?, s));
        std.debug.print("[nemochonk mtp R1 step {d}] hidden cos={d:.6} logits cos={d:.6}\n", .{ step_k, h_st.cos, l_st.cos });
        try testing.expect(h_st.cos > 0.999 and h_st.rel_l2 < 0.05);
        try testing.expect(l_st.cos > 0.999 and l_st.rel_l2 < 0.05);
        r1_drafts[step_k] = argmaxSlice(got_l);
        try testing.expectEqual(@as(u32, @intCast(want_r1_drafts[step_k])), r1_drafts[step_k]);
    }

    // ── End-to-end speculative greedy loop vs non-speculative serial greedy decode (5 generated tokens) ──
    const want_greedy_i32 = try readI32Slice(a, goldens.get("greedy_ref_ids").?, s);
    var serial_ids = try a.alloc(u32, want_greedy_i32.len);
    @memcpy(serial_ids[0..prompt.len], prompt);
    {
        var c_ser = try test_cache.TestCache.init(a, m.cfg.num_blocks);
        defer c_ser.deinit();
        var op: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(mp, &.{
            .mode = .prefill,
            .logits = .last_row,
            .rows = @intCast(prompt.len),
            .tokens = .of(prompt),
            .slots = .of(&.{3}),
            .positions = .of(&.{0}),
            .caches = .of(&.{c_ser.handle()}),
            .cache_ops = ops,
        }, &op).isOk());
        serial_ids[prompt.len] = argmaxSlice(try conformance.consumeF32(a, op.logits));
        for (prompt.len + 1..serial_ids.len) |pos| {
            var od: abi.ForwardOut = .{};
            try testing.expect(plugin_mod.table.forward(mp, &.{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = .of(serial_ids[pos - 1 .. pos]),
                .slots = .of(&.{3}),
                .positions = .of(&.{@intCast(pos - 1)}),
                .caches = .of(&.{c_ser.handle()}),
                .cache_ops = ops,
            }, &od).isOk());
            serial_ids[pos] = argmaxSlice(try conformance.consumeF32(a, od.logits));
        }
    }

    // Speculative rollout with real accept/reject + rollback matches serial greedy decode token-for-token!
    var spec_ids: std.ArrayList(u32) = .empty;
    try spec_ids.appendSlice(a, prompt);
    var c_stgt = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c_stgt.deinit();
    var c_smtp = try test_cache.TestCache.init(a, 1);
    defer c_smtp.deinit();
    var sp0: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(mp, &.{
        .mode = .prefill,
        .logits = .last_row,
        .want_hidden = true,
        .rows = @intCast(prompt.len),
        .tokens = .of(prompt),
        .slots = .of(&.{4}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c_stgt.handle()}),
        .cache_ops = ops,
    }, &sp0).isOk());
    var sync_h: Array = .{ .ctx = sp0.hidden.ctx };
    defer if (sync_h.ctx != null) {
        _ = mlx.mlx_array_free(sync_h);
    };
    var pending_y = argmaxSlice(try conformance.consumeF32(a, sp0.logits));
    try spec_ids.append(a, pending_y);

    var sync_ids_buf: std.ArrayList(u32) = .empty;
    try sync_ids_buf.appendSlice(a, prompt[1..]);
    try sync_ids_buf.append(a, pending_y);
    var committed_kv: u64 = prompt.len;

    while (spec_ids.items.len < serial_ids.len) {
        // Draft 3 tokens sequentially via `HeadHooks.forward`.
        var drafts: [3]u32 = undefined;
        var dh: Array = .{};
        defer if (dh.ctx != null) {
            _ = mlx.mlx_array_free(dh);
        };
        for (0..3) |dk| {
            var mh: abi.ForwardOut = .{};
            const dt_toks: []const u32 = if (dk == 0) sync_ids_buf.items else drafts[dk - 1 .. dk];
            const dt_hin: abi.Array = if (dk == 0) .{ .ctx = sync_h.ctx } else .{ .ctx = dh.ctx };
            try testing.expect(head_hooks.forward(mp, &.{
                .mode = if (dk == 0) .prefill else .decode,
                .logits = .last_row,
                .want_hidden = true,
                .rows = @intCast(dt_toks.len),
                .tokens = .of(dt_toks),
                .slots = .of(&.{4}),
                .positions = .of(&.{0}),
                .caches = .of(&.{c_smtp.handle()}),
                .cache_ops = ops,
                .hidden_in = dt_hin,
                .head = 0,
            }, &mh).isOk());
            if (dh.ctx != null) _ = mlx.mlx_array_free(dh);
            dh = .{ .ctx = mh.hidden.ctx };
            var sc = Scope.init(testing.allocator, s);
            defer sc.deinit();
            const dl = try readF32Slice(a, try plugin_mod.projectLmHead(&sc, m, try sc.reshape(dh, &.{ 1, H })), s);
            drafts[dk] = argmaxSlice(dl);
        }

        // Target verify `[pending_y, d0, d1, d2]`.
        const v_in = [_]u32{ pending_y, drafts[0], drafts[1], drafts[2] };
        var ov: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(mp, &.{
            .mode = .verify,
            .logits = .all_rows,
            .want_hidden = true,
            .rows = 4,
            .tokens = .of(&v_in),
            .slots = .of(&.{4}),
            .positions = .of(&.{@intCast(committed_kv)}),
            .caches = .of(&.{c_stgt.handle()}),
            .cache_ops = ops,
        }, &ov).isOk());
        const vh: Array = .{ .ctx = ov.hidden.ctx };
        defer _ = mlx.mlx_array_free(vh);
        const vl = try conformance.consumeF32(a, ov.logits);

        var accepted: u32 = 0;
        while (accepted < 3) : (accepted += 1) {
            if (argmaxSlice(vl[accepted * V ..][0..V]) != drafts[accepted]) break;
        }
        const bonus = argmaxSlice(vl[accepted * V ..][0..V]);
        for (0..accepted) |k| if (spec_ids.items.len < serial_ids.len) try spec_ids.append(a, drafts[k]);
        if (spec_ids.items.len < serial_ids.len) try spec_ids.append(a, bonus);

        // Roll back target to `committed_kv + accepted + 1` and MTP head KV to `committed_kv + sync_ids_buf.items.len`?
        // Wait: before drafting, `c_smtp` had `committed_kv` rows; `dk=0` appended `sync_ids_buf.len`, `dk=1,2` appended 2 temp rows.
        // Keeping the committed MTP entries (length `committed_kv` before this round's `dk=0` sync, plus `sync_ids_buf.len` from `dk=0`!).
        // Specifically: after `dk=0`, MTP cache held `committed_kv` committed entries (from `prompt` or previous syncs);
        // the `dk=1,2` temp entries sit past `committed_kv`, so truncate MTP back to `committed_kv`!
        const mtp_committed = ops.len(c_smtp.handle(), 0) - 2;
        try rollbackTestCache(&c_smtp, mtp_committed, null, 0, s);
        if (accepted < 3) {
            try rollbackTestCache(&c_stgt, committed_kv + accepted + 1, accepted, m.cfg.gdp_conv_kernel, s);
        }
        committed_kv += accepted + 1;

        // Prepare next round's target-grounded MTP sync inputs.
        sync_ids_buf.clearRetainingCapacity();
        for (0..accepted) |k| try sync_ids_buf.append(a, drafts[k]);
        try sync_ids_buf.append(a, bonus);
        var next_sync_h = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&next_sync_h, vh, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(accepted + 1), H }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        _ = mlx.mlx_array_free(sync_h);
        sync_h = next_sync_h;
        pending_y = bonus;
    }

    try testing.expectEqualSlices(u32, serial_ids, spec_ids.items);
    for (want_greedy_i32, 0..) |w, i| try testing.expectEqual(@as(u32, @intCast(w)), spec_ids.items[i]);
}

const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;

fn rawF32(t: *const Tensors, name: []const u8) ![]const u8 {
    for (t.list.items) |e| if (std.mem.eql(u8, e.name, name)) {
        try testing.expect(e.dtype == .F32);
        return e.bytes;
    };
    return error.NoSuchTensor;
}

fn shapeOf(t: *const Tensors, name: []const u8) ![]const u64 {
    for (t.list.items) |e| if (std.mem.eql(u8, e.name, name)) return e.shape;
    return error.NoSuchTensor;
}

fn f32At(b: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, b[i * 4 ..][0..4], .little));
}

/// `out = f(x)` per element: mlx-lm stores the wide-residual factors already resolved from their logits.
fn putMapped(a: std.mem.Allocator, out: *Tensors, raw: *const Tensors, src: []const u8, dst: []const u8, comptime f: fn (f32) f32) !void {
    const b = try rawF32(raw, src);
    const vs = try a.alloc(f32, b.len / 4);
    for (vs, 0..) |*v, i| v.* = f(f32At(b, i));
    try out.values("{s}", .{dst}, try shapeOf(raw, src), .F32, vs);
}

fn sig(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}
fn readW(x: f32) f32 {
    return sig(x);
}
fn writeW(x: f32) f32 {
    return 2.0 * sig(x);
}
fn retainW(x: f32) f32 {
    return 1.0 - 0.1 * sig(-x);
}

/// Rows `(head, householder, d)` -> `(householder, head, d)`, as mlx-lm's `_reorder_gdp_updates` stores them.
fn reorderGdp(a: std.mem.Allocator, b: []const u8, rows: usize, heads: usize, khh: usize) ![]u8 {
    const row_bytes = b.len / rows;
    const d = rows / (heads * khh);
    const out = try a.alloc(u8, b.len);
    for (0..heads) |h| for (0..khh) |k| for (0..d) |i| {
        const from = (h * khh + k) * d + i;
        const to = (k * heads + h) * d + i;
        @memcpy(out[to * row_bytes ..][0..row_bytes], b[from * row_bytes ..][0..row_bytes]);
    };
    return out;
}

/// The conformance pack as mlx-lm's `nemochonk` sanitize (ml-explore/mlx-lm#2203) writes it; with `mtp`, plus an
/// MTP head named as the mlx-lm packs on Hugging Face name it (`mtp.layer.*`).
fn mlxLmFixture(a: std.mem.Allocator, mtp: bool) !sdk_fixture.Fixture {
    var raw = try plugin_mod.fixtureTensors(a);
    if (mtp) try addRawMtp(&raw);
    var t = Tensors.init(a, 0);
    const H = 2;
    const KHH = 3;
    const E = 4;
    const ren = struct {
        fn put(out: *Tensors, r: *const Tensors, src: []const u8, dst: []const u8) !void {
            try out.put("{s}", .{dst}, .F32, try shapeOf(r, src), try rawF32(r, src));
        }
    }.put;

    try ren(&t, &raw, "tok_embeddings.weight", "model.embed_tokens.weight");
    try ren(&t, &raw, "output.weight", "lm_head.weight");
    try ren(&t, &raw, "norm.weight", "model.norm.weight");
    try putMapped(a, &t, &raw, "wide_residual_readout.read_logit", "model.head_read_weight", readW);

    // Block 0 = sublayers 0 (GDP) + 1 (dense FFN); block 1 = sublayer 2 (DSA + MoE).
    inline for (.{ .{ "layers.0", "model.layers.0", "attention", "attn_conn" }, .{ "layers.1", "model.layers.0", "ffn", "ffn_conn" }, .{ "layers.2", "model.layers.1", "attention", "attn_conn" }, .{ "layers.2", "model.layers.1", "ffn", "ffn_conn" } }) |c| {
        try putMapped(a, &t, &raw, c[0] ++ "." ++ c[2] ++ "_connection.reader.read_logit", c[1] ++ "." ++ c[3] ++ ".read_weight", readW);
        try putMapped(a, &t, &raw, c[0] ++ "." ++ c[2] ++ "_connection.writer.write_logit", c[1] ++ "." ++ c[3] ++ ".write_weight", writeW);
        try putMapped(a, &t, &raw, c[0] ++ "." ++ c[2] ++ "_connection.writer.discount.retention_logit", c[1] ++ "." ++ c[3] ++ ".retain_weight", retainW);
    }

    try ren(&t, &raw, "layers.0.attention_norm.weight", "model.layers.0.input_layernorm.weight");
    try ren(&t, &raw, "layers.0.attention.wq.weight", "model.layers.0.linear_attn.q_proj.weight");
    try ren(&t, &raw, "layers.0.attention.w_decay.weight", "model.layers.0.linear_attn.decay_proj.weight");
    try ren(&t, &raw, "layers.0.attention.wo_gate.weight", "model.layers.0.linear_attn.o_gate.weight");
    try ren(&t, &raw, "layers.0.attention.wo.weight", "model.layers.0.linear_attn.o_proj.weight");
    try ren(&t, &raw, "layers.0.attention.decay.A_log", "model.layers.0.linear_attn.A_log");
    try ren(&t, &raw, "layers.0.attention.decay.dt_bias", "model.layers.0.linear_attn.dt_bias");
    try ren(&t, &raw, "layers.0.attention.o_norm.weight", "model.layers.0.linear_attn.o_norm");
    inline for (.{ .{ "wk", "k_proj" }, .{ "wv", "v_proj" }, .{ "w_beta", "beta_proj" } }) |p| {
        const src = "layers.0.attention." ++ p[0] ++ ".weight";
        const sh = try shapeOf(&raw, src);
        try t.put("model.layers.0.linear_attn." ++ p[1] ++ ".weight", .{}, .F32, sh, try reorderGdp(a, try rawF32(&raw, src), sh[0], H, KHH));
    }
    {
        const q = try rawF32(&raw, "layers.0.attention.q_conv1d.weight");
        const ksh = try shapeOf(&raw, "layers.0.attention.k_conv1d.weight");
        const vsh = try shapeOf(&raw, "layers.0.attention.v_conv1d.weight");
        const k = try reorderGdp(a, try rawF32(&raw, "layers.0.attention.k_conv1d.weight"), ksh[0], H, KHH);
        const v = try reorderGdp(a, try rawF32(&raw, "layers.0.attention.v_conv1d.weight"), vsh[0], H, KHH);
        const qsh = try shapeOf(&raw, "layers.0.attention.q_conv1d.weight");
        try t.put("model.layers.0.linear_attn.conv1d.weight", .{}, .F32, &.{ qsh[0] + ksh[0] + vsh[0], qsh[1], 1 }, try std.mem.concat(a, u8, &.{ q, k, v }));
    }

    try ren(&t, &raw, "layers.1.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight");
    try ren(&t, &raw, "layers.1.ffn.ffn.w1.weight", "model.layers.0.mlp.w1.weight");
    try ren(&t, &raw, "layers.1.ffn.ffn.w2.weight", "model.layers.0.mlp.w2.weight");

    try ren(&t, &raw, "layers.2.attention_norm.weight", "model.layers.1.input_layernorm.weight");
    inline for (.{ .{ "wq", "q_proj" }, .{ "wk", "k_proj" }, .{ "wv", "v_proj" }, .{ "wo", "o_proj" } }) |p|
        try ren(&t, &raw, "layers.2.attention." ++ p[0] ++ ".weight", "model.layers.1.self_attn." ++ p[1] ++ ".weight");
    inline for (.{ "q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias", "wq_b.weight", "wk.weight", "weights_proj.weight" }) |sub|
        try ren(&t, &raw, "layers.2.attention.indexer." ++ sub, "model.layers.1.self_attn.indexer." ++ sub);
    try ren(&t, &raw, "layers.2.ffn_norm.weight", "model.layers.1.post_attention_layernorm.weight");
    try putMapped(a, &t, &raw, "layers.2.shortcut_moe_reader.read_logit", "model.layers.1.shortcut_read_weight", readW);
    try ren(&t, &raw, "layers.2.shortcut_moe_pre_norm.weight", "model.layers.1.shortcut_pre_norm.weight");
    inline for (.{ "gate.weight", "router_biases", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight", "routed_expert_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight" }) |n|
        try ren(&t, &raw, "layers.2." ++ n, "model.layers.1.mlp." ++ n);
    inline for (.{ "w1", "w2" }) |p| {
        var parts: [E][]const u8 = undefined;
        for (&parts, 0..) |*part, e| part.* = try rawF32(&raw, try std.fmt.allocPrint(a, "layers.2.experts.{d}." ++ p ++ ".weight", .{e}));
        const sh = try shapeOf(&raw, "layers.2.experts.0." ++ p ++ ".weight");
        try t.put("model.layers.1.mlp.switch_mlp." ++ p ++ ".weight", .{}, .F32, &.{ E, sh[0], sh[1] }, try std.mem.concat(a, u8, &parts));
    }

    if (mtp) {
        inline for (.{ .{ "mtp_linear.weight", "mtp.linear.weight" }, .{ "mtp_norm_e.weight", "mtp.norm_e.weight" }, .{ "mtp_norm_h.weight", "mtp.norm_h.weight" }, .{ "mtp_norm.weight", "mtp.out_norm.weight" } }) |n|
            try ren(&t, &raw, n[0], n[1]);
        inline for (mtp_layer_names) |n| try ren(&t, &raw, "mtp_layers.0." ++ n[0], "mtp.layer." ++ n[1]);
        inline for (.{ "w1", "w2" }) |p| {
            var parts: [E][]const u8 = undefined;
            for (&parts, 0..) |*part, e| part.* = try rawF32(&raw, try std.fmt.allocPrint(a, "mtp_layers.0.experts.{d}." ++ p ++ ".weight", .{e}));
            const sh = try shapeOf(&raw, "mtp_layers.0.experts.0." ++ p ++ ".weight");
            try t.put("mtp.layer.mlp.switch_mlp." ++ p ++ ".weight", .{}, .F32, &.{ E, sh[0], sh[1] }, try std.mem.concat(a, u8, &parts));
        }
    }

    return .{ .files = try a.dupe(sdk_fixture.File, &.{
        .{ .name = "config.json", .bytes = if (mtp) mtp_config ++ layout_cfg[1..] else layout_cfg },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}

/// The conformance pack's config as an adapted (mlx-lm / oQ) `config.json` states it.
const layout_cfg =
    \\{"model_type":"nemochonk","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"vocab_size":64,
    \\"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"rms_norm_eps":1e-5,"max_position_embeddings":4096,
    \\"tie_word_embeddings":false,"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"hybrid_layer_pattern":"M-*E",
    \\"gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":32,"v_head_dim":16,"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
    \\"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":"off,off,full,off"},
    \\"moe":{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":32,"expert_latent_dim":32,"num_shared_experts":1,"routed_scale":3.16,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score","shortcut_moe_pos1":true,"expert_latent_rms_norm":true},
    \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}
;

/// `src` as `dst` in an adapted pack.
fn oqPut(out: *Tensors, r: *const Tensors, src: []const u8, dst: []const u8) !void {
    try out.put("{s}", .{dst}, .F32, try shapeOf(r, src), try rawF32(r, src));
}

/// `srcs` stacked along rows (each `[rows, rest...]`), `tail` appended to the shape.
fn oqCat(al: std.mem.Allocator, out: *Tensors, r: *const Tensors, srcs: []const []const u8, dst: []const u8, tail: []const u64) !void {
    var rows: u64 = 0;
    const parts = try al.alloc([]const u8, srcs.len);
    for (srcs, parts) |src, *part| {
        rows += (try shapeOf(r, src))[0];
        part.* = try rawF32(r, src);
    }
    const shape = try std.mem.concat(al, u64, &[_][]const u64{ &[_]u64{rows}, (try shapeOf(r, srcs[0]))[1..], tail });
    try out.put("{s}", .{dst}, .F32, shape, try std.mem.concat(al, u8, parts));
}

/// One DSA + MoE layer (consolidated prefix `src`) as oQ stores it: `qkv_proj` concatenated, the experts stacked.
fn putOqDsaMoe(a: std.mem.Allocator, t: *Tensors, raw: *const Tensors, comptime src: []const u8, comptime dst: []const u8) !void {
    const attn = src ++ "attention.";
    try oqPut(t, raw, src ++ "attention_norm.weight", dst ++ "input_layernorm.weight");
    try oqCat(a, t, raw, &.{ attn ++ "wq.weight", attn ++ "wk.weight", attn ++ "wv.weight" }, dst ++ "self_attn.qkv_proj.weight", &.{});
    try oqPut(t, raw, attn ++ "wo.weight", dst ++ "self_attn.o_proj.weight");
    inline for (.{ "q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias", "wq_b.weight", "wk.weight", "weights_proj.weight" }) |sub|
        try oqPut(t, raw, attn ++ "indexer." ++ sub, dst ++ "self_attn.indexer." ++ sub);
    try oqPut(t, raw, src ++ "ffn_norm.weight", dst ++ "post_attention_layernorm.weight");
    inline for (.{ "gate.weight", "router_biases", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight", "routed_expert_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight" }) |n|
        try oqPut(t, raw, src ++ n, dst ++ "mlp." ++ n);
    inline for (.{ "w1", "w2" }) |p| {
        var parts: [4][]const u8 = undefined;
        for (&parts, 0..) |*part, e| part.* = try rawF32(raw, try std.fmt.allocPrint(a, src ++ "experts.{d}." ++ p ++ ".weight", .{e}));
        const sh = try shapeOf(raw, src ++ "experts.0." ++ p ++ ".weight");
        try t.put(dst ++ "mlp.switch_mlp." ++ p ++ ".weight", .{}, .F32, &.{ parts.len, sh[0], sh[1] }, try std.mem.concat(a, u8, &parts));
    }
}

/// `mtp_config` for the head an oQ pack stores: no shortcut pre-norm tensor.
fn mtpConfigNoShortcut(a: std.mem.Allocator) ![]u8 {
    return std.mem.replaceOwned(u8, a, mtp_config, "\"shortcut_moe\":true", "\"shortcut_moe\":false");
}

/// The conformance pack as oMLX's oQ export (`omlx/patches/mistral_large5/oq.py`) writes it: `language_model.` names,
/// wide-residual logits as stored, and GDP `wqkv_gate` / `w_decay_beta` / `conv1d` and DSA `qkv_proj` concatenated
/// in release order; with `mtp`, plus the head as `language_model.mtp.*`.
fn oqFixture(a: std.mem.Allocator, mtp: bool) !sdk_fixture.Fixture {
    var raw = try plugin_mod.fixtureTensors(a);
    if (mtp) try addRawMtp(&raw);
    var t = Tensors.init(a, 0);
    const put = oqPut;
    const b0 = "language_model.model.layers.0.";
    const b1 = "language_model.model.layers.1.";

    try put(&t, &raw, "tok_embeddings.weight", "language_model.model.embed_tokens.weight");
    try put(&t, &raw, "output.weight", "language_model.lm_head.weight");
    try put(&t, &raw, "norm.weight", "language_model.model.norm.weight");
    try put(&t, &raw, "wide_residual_readout.read_logit", "language_model.model.wide_residual_readout.read_logit");
    inline for (.{ .{ "layers.0.attention", b0 ++ "attention" }, .{ "layers.1.ffn", b0 ++ "ffn" }, .{ "layers.2.attention", b1 ++ "attention" }, .{ "layers.2.ffn", b1 ++ "ffn" } }) |c| {
        try put(&t, &raw, c[0] ++ "_connection.reader.read_logit", c[1] ++ "_wide_residual.read_logit");
        try put(&t, &raw, c[0] ++ "_connection.writer.write_logit", c[1] ++ "_wide_residual.write_logit");
        try put(&t, &raw, c[0] ++ "_connection.writer.discount.retention_logit", c[1] ++ "_wide_residual.retention_logit");
    }

    // Block 0 = sublayers 0 (GDP) + 1 (dense FFN); block 1 = sublayer 2 (DSA + MoE).
    const gdp = "layers.0.attention.";
    try put(&t, &raw, "layers.0.attention_norm.weight", b0 ++ "input_layernorm.weight");
    try oqCat(a, &t, &raw, &.{ gdp ++ "wq.weight", gdp ++ "wk.weight", gdp ++ "wv.weight", gdp ++ "wo_gate.weight" }, b0 ++ "self_attn.wqkv_gate.weight", &.{});
    try oqCat(a, &t, &raw, &.{ gdp ++ "w_decay.weight", gdp ++ "w_beta.weight" }, b0 ++ "self_attn.w_decay_beta.weight", &.{});
    try oqCat(a, &t, &raw, &.{ gdp ++ "q_conv1d.weight", gdp ++ "k_conv1d.weight", gdp ++ "v_conv1d.weight" }, b0 ++ "self_attn.conv1d.weight", &.{1});
    try put(&t, &raw, gdp ++ "wo.weight", b0 ++ "self_attn.o_proj.weight");
    try put(&t, &raw, gdp ++ "decay.A_log", b0 ++ "self_attn.A_log");
    try put(&t, &raw, gdp ++ "decay.dt_bias", b0 ++ "self_attn.dt_bias");
    try put(&t, &raw, gdp ++ "o_norm.weight", b0 ++ "self_attn.o_norm.weight");
    try put(&t, &raw, "layers.1.ffn_norm.weight", b0 ++ "post_attention_layernorm.weight");
    try put(&t, &raw, "layers.1.ffn.ffn.w1.weight", b0 ++ "mlp.w1.weight");
    try put(&t, &raw, "layers.1.ffn.ffn.w2.weight", b0 ++ "mlp.w2.weight");

    try putOqDsaMoe(a, &t, &raw, "layers.2.", b1);
    try put(&t, &raw, "layers.2.shortcut_moe_reader.read_logit", b1 ++ "mlp.shortcut_wide_residual.read_logit");
    try put(&t, &raw, "layers.2.shortcut_moe_pre_norm.weight", b1 ++ "mlp.shortcut_norm.weight");

    if (mtp) {
        const h = "language_model.mtp.";
        inline for (.{ .{ "mtp_linear", "eagle_linear" }, .{ "mtp_norm_e", "norm_e" }, .{ "mtp_norm_h", "norm_h" }, .{ "mtp_norm", "norm" } }) |n|
            try put(&t, &raw, n[0] ++ ".weight", h ++ n[1] ++ ".weight");
        try putOqDsaMoe(a, &t, &raw, "mtp_layers.0.", h ++ "layers.0.");
    }

    return .{ .files = try a.dupe(sdk_fixture.File, &.{
        .{ .name = "config.json", .bytes = if (mtp) try std.mem.concat(a, u8, &.{ try mtpConfigNoShortcut(a), layout_cfg[1..] }) else layout_cfg },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}

const mtp_config =
    \\{"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
    \\"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":null}},
;

/// The MTP layer's tensors, consolidated name -> mlx-lm name (experts aside).
const mtp_layer_names = .{
    .{ "attention_norm.weight", "input_layernorm.weight" },
    .{ "attention.wq.weight", "self_attn.q_proj.weight" },
    .{ "attention.wk.weight", "self_attn.k_proj.weight" },
    .{ "attention.wv.weight", "self_attn.v_proj.weight" },
    .{ "attention.wo.weight", "self_attn.o_proj.weight" },
    .{ "attention.indexer.q_input_norm.weight", "self_attn.indexer.q_input_norm.weight" },
    .{ "attention.indexer.q_input_norm.bias", "self_attn.indexer.q_input_norm.bias" },
    .{ "attention.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight" },
    .{ "attention.indexer.k_norm.bias", "self_attn.indexer.k_norm.bias" },
    .{ "attention.indexer.wq_b.weight", "self_attn.indexer.wq_b.weight" },
    .{ "attention.indexer.wk.weight", "self_attn.indexer.wk.weight" },
    .{ "attention.indexer.weights_proj.weight", "self_attn.indexer.weights_proj.weight" },
    .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
    .{ "shortcut_moe_pre_norm.weight", "shortcut_pre_norm.weight" },
    .{ "gate.weight", "mlp.gate.weight" },
    .{ "router_biases", "mlp.router_biases" },
    .{ "routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight" },
    .{ "routed_expert_norm.weight", "mlp.routed_expert_norm.weight" },
    .{ "routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight" },
    .{ "shared_experts.w1.weight", "mlp.shared_experts.w1.weight" },
    .{ "shared_experts.w2.weight", "mlp.shared_experts.w2.weight" },
};

/// A consolidated MTP head on the fixture: its layer reuses block 1's weights, its projection and norms are its own.
fn addRawMtp(t: *Tensors) !void {
    try t.rand("mtp_linear.weight", .{}, &.{ 64, 128 }, .F32, 0.1);
    try t.rand("mtp_norm_e.weight", .{}, &.{64}, .F32, 0.3);
    try t.rand("mtp_norm_h.weight", .{}, &.{64}, .F32, 0.3);
    try t.rand("mtp_norm.weight", .{}, &.{64}, .F32, 0.3);
    inline for (mtp_layer_names) |n| try t.alias("mtp_layers.0." ++ n[0], .{}, "layers.2." ++ n[0]);
    for (0..4) |e| inline for (.{ "w1", "w2" }) |p| {
        var src_buf: [64]u8 = undefined;
        try t.alias("mtp_layers.0.experts.{d}." ++ p ++ ".weight", .{e}, try std.fmt.bufPrint(&src_buf, "layers.2.experts.{d}." ++ p ++ ".weight", .{e}));
    };
}

/// The MTP head's normed output for `ids` over a fixed `hidden_in`, from a pack opened with its weights.
fn mtpHeadOut(a: std.mem.Allocator, loaded: *conformance.Loaded, ids: []const u32) ![]f32 {
    const io = testing.io;
    const kk: @import("../../sdk/weights/load.zig").KeepKey = .{
        .ctx = &loaded.parsed,
        .keep = struct {
            fn f(ctx_p: *const anyopaque, key: []const u8) bool {
                return weights_mod.keepKey(@ptrCast(@alignCast(ctx_p)), .of(key));
            }
        }.f,
    };
    var res = Resident.adopt(try loadWeightsOpt(io, testing.allocator, loaded.staged.path, .{ .keep_key = kk }));
    defer res.deinit();
    const src = res.source();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(loaded.model));
    const head = plugin_mod.table.spec.?.head.?;
    const lv = head.load(loaded.model, &.{ .model_dir = .{}, .dir = &loaded.staged.dir, .parsed = &loaded.parsed, .stream = .{ .ctx = m.s.ctx }, .weights = &src });
    if (!lv.isOk()) std.debug.print("mtp head load: {s}\n", .{lv.why.slice()});
    try testing.expect(lv.isOk());

    var sc = Scope.init(a, m.s);
    defer sc.deinit();
    const hv = try a.alloc(f32, ids.len * 64);
    for (hv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    const hidden = try sc.keep(mlx.mlx_array_new_data(hv.ptr, &[_]c_int{ 1, @intCast(ids.len), 64 }, 3, .float32));
    var c = try test_cache.TestCache.init(a, 1);
    defer c.deinit();
    var out: abi.ForwardOut = .{};
    try testing.expect(head.forward(loaded.model, &.{
        .mode = .prefill,
        .rows = @intCast(ids.len),
        .tokens = .of(ids),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c.handle()}),
        .cache_ops = &test_cache.ops,
        .hidden_in = .{ .ctx = hidden.ctx },
        .want_hidden = true,
    }, &out).isOk());
    return conformance.consumeF32(a, out.hidden);
}

test "nemochonk mlx-lm layout: an MTP head named `mtp.layer.*` drafts as the consolidated `mtp_*` head" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var raw = try plugin_mod.fixtureTensors(a);
    try addRawMtp(&raw);
    const ref_fx: sdk_fixture.Fixture = .{ .files = try a.dupe(sdk_fixture.File, &.{
        .{ .name = "config.json", .bytes = try std.mem.concat(a, u8, &.{ mtp_config, (try plugin_mod.fixtureConfig(a, 1))[1..] }) },
        .{ .name = "model.safetensors", .bytes = try raw.bytes() },
    }) };
    var ref = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, ref_fx);
    defer ref.close();
    var mlx_lm = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, try mlxLmFixture(a, true));
    defer mlx_lm.close();

    const ids = [_]u32{ 17, 5, 42 };
    const want = try mtpHeadOut(a, &ref, &ids);
    const got = try mtpHeadOut(a, &mlx_lm, &ids);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
}

fn prefillLogits(a: std.mem.Allocator, model: *anyopaque, nblocks: u32, tokens: []const u32) ![]f32 {
    return stepOutputs(a, model, nblocks, .prefill, tokens, null);
}

fn stepOutputs(a: std.mem.Allocator, model: *anyopaque, nblocks: u32, mode: abi.Mode, tokens: []const u32, hidden: ?*[]f32) ![]f32 {
    return stepOutputsWith(a, model, nblocks, mode, tokens, .{}, hidden);
}

fn stepOutputsWith(a: std.mem.Allocator, model: *anyopaque, nblocks: u32, mode: abi.Mode, tokens: []const u32, media: Array, hidden: ?*[]f32) ![]f32 {
    var c = try test_cache.TestCache.init(a, nblocks);
    defer c.deinit();
    var out: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(model, &.{
        .mode = mode,
        .logits = .all_rows,
        .want_hidden = hidden != null,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c.handle()}),
        .media = .{ .ctx = media.ctx },
        .cache_ops = &test_cache.ops,
    }, &out).isOk());
    if (hidden) |dst| dst.* = try conformance.consumeF32(a, out.hidden);
    return conformance.consumeF32(a, out.logits);
}

/// The pack `fx` serves the consolidated conformance pack's prefill logits.
fn expectConsolidatedLogits(a: std.mem.Allocator, fx: sdk_fixture.Fixture) !void {
    var ref = try conformance.Pack(plugin_mod).open(a);
    defer ref.close();
    var other = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, fx);
    defer other.close();

    const nblocks = @as(*plugin_mod.Model, @ptrCast(@alignCast(ref.model))).cfg.num_blocks;
    const tokens = [_]u32{ 3, 17, 5, 42, 9, 61, 12 };
    const want = try prefillLogits(a, ref.model, nblocks, &tokens);
    const got = try prefillLogits(a, other.model, nblocks, &tokens);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
}

test "nemochonk mlx-lm layout: a pack as mlx-lm's nemochonk sanitize writes it serves the consolidated pack's logits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectConsolidatedLogits(arena.allocator(), try mlxLmFixture(arena.allocator(), false));
}

test "nemochonk oQ layout: a pack as oMLX's oQ export writes it serves the consolidated pack's logits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try expectConsolidatedLogits(arena.allocator(), try oqFixture(arena.allocator(), false));
}

test "nemochonk oQ layout: an MTP head named `language_model.mtp.*` drafts as the consolidated `mtp_*` head" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var raw = try plugin_mod.fixtureTensors(a);
    try addRawMtp(&raw);
    const ref_fx: sdk_fixture.Fixture = .{ .files = try a.dupe(sdk_fixture.File, &.{
        .{ .name = "config.json", .bytes = try std.mem.concat(a, u8, &.{ try mtpConfigNoShortcut(a), (try plugin_mod.fixtureConfig(a, 1))[1..] }) },
        .{ .name = "model.safetensors", .bytes = try raw.bytes() },
    }) };
    var ref = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, ref_fx);
    defer ref.close();
    var oq = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, try oqFixture(a, true));
    defer oq.close();

    const ids = [_]u32{ 17, 5, 42 };
    const want = try mtpHeadOut(a, &ref, &ids);
    const got = try mtpHeadOut(a, &oq, &ids);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
}

fn q8Linear(s: mlx.mlx_stream, out: c_int, in: c_int, phase: f32) !weights_mod.Linear {
    const n: usize = @intCast(out * in);
    const vals = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(vals);
    for (vals, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.61 + phase) * 0.1;
    const w32 = mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ out, in }, 2, .float32);
    defer _ = mlx.mlx_array_free(w32);
    // bf16 like the packs, so scales and biases come out bf16.
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_astype(&w, w32, .bfloat16, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    var lin: weights_mod.Linear = .{ .bits = 8, .group_size = 64, .mode = .affine };
    inline for (.{ &lin.w, &lin.s, &lin.b }, 0..) |p, i| {
        p.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(p, triple, i));
    }
    return lin;
}

test "nemochonk weights: quantized projections sharing one layout fuse into one with the same outputs" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var parts = [_]weights_mod.Linear{ try q8Linear(s, 96, 128, 0.0), try q8Linear(s, 32, 128, 1.0), try q8Linear(s, 8, 128, 2.0) };
    defer for (&parts) |*p| p.deinit();

    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const xv = try testing.allocator.alloc(f32, 2 * 128);
    defer testing.allocator.free(xv);
    for (xv, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.13);
    const x = try sc.keep(mlx.mlx_array_new_data(xv.ptr, &[_]c_int{ 1, 2, 128 }, 3, .float32));
    var outs: [3]Array = undefined;
    for (&parts, &outs) |*p, *o| o.* = try p.forward(&sc, x);
    const want = try readF32Slice(testing.allocator, try sc.concat(&outs, 2), s);
    defer testing.allocator.free(want);

    var fused = (try weights_mod.tryFuseLinears(s, &.{ &parts[0], &parts[1], &parts[2] })) orelse return error.NotFused;
    defer fused.deinit();
    const got = try readF32Slice(testing.allocator, try fused.forward(&sc, x), s);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(f32, want, got);
}

test "nemochonk head: a quantized head computes f32 logits from a bf16 hidden, as `unemb_logits_in_fp32` asks" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: plugin_mod.Model = .{ .cfg = .{ .unemb_logits_in_fp32 = true }, .caps = .{}, .s = s, .w = .{ .lm_head = try q8Linear(s, 64, 128, 0.5) } };
    defer m.w.lm_head.deinit();

    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    try plugin_mod.f32HeadScales(&m.w, s);
    // The reference decodes in f32 from the stored values (dequantizing bf16 scales rounds through bf16).
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    const lh = m.w.lm_head;
    try mlx.check(mlx.mlx_dequantize(&dq, lh.w, lh.s, lh.b, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    const hv = try testing.allocator.alloc(f32, 2 * 128);
    defer testing.allocator.free(hv);
    for (hv, 0..) |*v, i| v.* = 3.0 * @cos(@as(f32, @floatFromInt(i)) * 0.29);
    const hidden = try sc.astype(try sc.keep(mlx.mlx_array_new_data(hv.ptr, &[_]c_int{ 2, 128 }, 2, .float32)), .bfloat16);

    const want = try readF32Slice(testing.allocator, try sc.matmul(try sc.astype(hidden, .float32), try sc.transpose(dq, &.{ 1, 0 })), s);
    defer testing.allocator.free(want);
    const logits = try plugin_mod.projectLmHead(&sc, &m, hidden);
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(logits));
    const got = try readF32Slice(testing.allocator, logits, s);
    defer testing.allocator.free(got);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
}

test "nemochonk batched device ids preserve hidden row order across a partial group" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const tokens = [_]u32{ 3, 17, 5, 42, 9, 61, 12, 55, 23 };
    const n = tokens.len;
    var caches: [n]test_cache.TestCache = undefined;
    var handles: [n]abi.Handle = undefined;
    const positions: [n]u32 = @splat(0);
    var slots: [n]u32 = undefined;
    var ready: usize = 0;
    defer for (caches[0..ready]) |*cache| cache.deinit();
    for (0..n) |i| {
        caches[i] = try test_cache.TestCache.init(a, m.cfg.num_blocks);
        ready += 1;
        handles[i] = caches[i].handle();
        slots[i] = @intCast(i);
    }
    const ids = mlx.mlx_array_new_data(&tokens, &.{ n, 1 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    var out: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .logits = .none,
        .want_hidden = true,
        .rows = 1,
        .tokens = .of(&.{}),
        .ids = .{ .ctx = ids.ctx },
        .slots = .of(&slots),
        .positions = .of(&positions),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &out).isOk());
    const joined = try conformance.consumeF32(a, out.hidden);
    for (tokens, 0..) |token, i| {
        var cache = try test_cache.TestCache.init(a, m.cfg.num_blocks);
        defer cache.deinit();
        var single: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .decode,
            .logits = .none,
            .want_hidden = true,
            .rows = 1,
            .tokens = .of(&.{token}),
            .slots = .of(&.{slots[i]}),
            .positions = .of(&.{0}),
            .caches = .of(&.{cache.handle()}),
            .cache_ops = &test_cache.ops,
        }, &single).isOk());
        const expected = try conformance.consumeF32(a, single.hidden);
        for (expected, 0..) |v, j| try testing.expectApproxEqAbs(v, joined[i * expected.len + j], 1e-4);
    }
}

test "nemochonk MTP lanes match two independent drafts through the sparse attention boundary" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, try mlxLmFixture(a, true));
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const head = plugin_mod.table.spec.?.head.?;
    try testing.expect(!pack.parsed.spec.policy.mtp_group_solo);
    try testing.expect(head.forward_lanes != null);
    const seqs = [_][]const u32{ &.{ 3, 17, 5, 42, 9, 61 }, &.{ 12, 8, 22, 33, 44, 55, 18 } };
    const want = [_][]const f32{ try mtpHeadOut(a, &pack, seqs[0]), try mtpHeadOut(a, &pack, seqs[1]) };
    var left = try test_cache.TestCache.init(a, 1);
    defer left.deinit();
    var right = try test_cache.TestCache.init(a, 1);
    defer right.deinit();
    var sc = Scope.init(a, m.s);
    defer sc.deinit();
    var hv: [128]f32 = undefined;
    for (hv[0..64], 0..) |*v, j| v.* = @sin(@as(f32, @floatFromInt(j)) * 0.37);
    const seed = try sc.keep(mlx.mlx_array_new_data(&hv, &[_]c_int{ 1, 1, 64 }, 3, .float32));
    var seeded: abi.ForwardOut = .{};
    try testing.expect(head.forward(pack.model, &.{
        .mode = .prefill,
        .rows = 1,
        .tokens = .of(seqs[1][0..1]),
        .positions = .of(&.{0}),
        .caches = .of(&.{right.handle()}),
        .cache_ops = &test_cache.ops,
        .hidden_in = .{ .ctx = seed.ctx },
    }, &seeded).isOk());
    for (0..seqs[0].len) |i| {
        const ids = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ seqs[0][i], seqs[1][i + 1] }, &[_]c_int{ 2, 1 }, 2, .uint32));
        for (&hv, 0..) |*v, j| v.* = @sin(@as(f32, @floatFromInt(i * 64 + j)) * 0.37);
        const hidden = try sc.keep(mlx.mlx_array_new_data(&hv, &[_]c_int{ 1, 2, 64 }, 3, .float32));
        var out: abi.ForwardOut = .{};
        try testing.expect(head.forward_lanes.?(pack.model, &.{
            .mode = .batched_rows,
            .rows = 1,
            .logits = .none,
            .want_hidden = true,
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .hidden_in = .{ .ctx = hidden.ctx },
            .positions = .of(&.{ @intCast(i), @intCast(i + 1) }),
            .caches = .of(&.{ left.handle(), right.handle() }),
            .cache_ops = &test_cache.ops,
        }, &out).isOk());
        try testing.expectEqualSlices(c_int, &.{ 1, 2, 64 }, mlx.getShape(.{ .ctx = out.hidden.ctx }));
        const got = try conformance.consumeF32(a, out.hidden);
        if (i + 1 == seqs[0].len) {
            for (want, 0..) |row, k| for (row, got[k * 64 ..][0..64]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
        }
    }
}

test "nemochonk batched verify: ragged histories roll back independently before the next decode" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    var left = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer left.deinit();
    var right = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer right.deinit();
    const caches = [_]*test_cache.TestCache{ &left, &right };
    const prompts = [_][]const u32{ &.{ 3, 17, 5, 42, 9 }, &.{8} };
    const draft = [_]u32{ 12, 7, 28, 33, 55, 24 };
    const next = [_]u32{ 23, 18 };
    var want: [2][]const f32 = undefined;
    var verified: [2][]const f32 = undefined;
    var offsets: [2]u32 = undefined;
    for (caches, prompts, 0..) |cache, prompt, i| {
        const all = try std.mem.concat(a, u32, &.{ prompt, draft[i * 3 ..][0..3] });
        const full = try prefillLogits(a, pack.model, m.cfg.num_blocks, all);
        verified[i] = full[prompt.len * m.cfg.vocab_size ..];
        const seq = try std.mem.concat(a, u32, &.{ prompt, draft[i * 3 ..][0 .. i + 1], next[i..][0..1] });
        const logits = try prefillLogits(a, pack.model, m.cfg.num_blocks, seq);
        want[i] = logits[logits.len - m.cfg.vocab_size ..];
        offsets[i] = @intCast(prompt.len);
        var out: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .prefill,
            .logits = .none,
            .rows = offsets[i],
            .tokens = .of(prompt),
            .positions = .of(&.{0}),
            .caches = .of(&.{cache.handle()}),
            .cache_ops = &test_cache.ops,
        }, &out).isOk());
    }
    const handles = [_]abi.Handle{ left.handle(), right.handle() };
    var out: abi.ForwardOut = .{};
    const ids = mlx.mlx_array_new_data(&draft, &[_]c_int{ 2, 3 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    var req: abi.Forward = .{
        .mode = .batched_rows,
        .rows = 3,
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .logits = .all_rows,
        .want_hidden = true,
        .positions = .of(&offsets),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
        .eval_every = 1,
    };
    try testing.expect(plugin_mod.table.forward(pack.model, &req, &out).isOk());
    const rows = try conformance.consumeF32(a, out.logits);
    defer _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    try testing.expectEqualSlices(c_int, &.{ 2, 3, 64 }, mlx.getShape(.{ .ctx = out.hidden.ctx }));
    for (caches, 0..) |cache, i| {
        const expected = verified[i];
        for (expected, rows[i * expected.len ..][0..expected.len]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
        try testing.expect(cache.layers[0].state_seq.ctx != null);
        offsets[i] += @intCast(i + 1);
        try rollbackTestCache(cache, offsets[i], @intCast(i), m.cfg.gdp_conv_kernel, m.s);
    }
    req.rows = 1;
    req.ids = .{};
    req.tokens = .of(&next);
    req.want_hidden = false;
    req.logits = .last_row;
    var decoded: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &req, &decoded).isOk());
    const got = try conformance.consumeF32(a, decoded.logits);
    for (want, 0..) |row, i| {
        for (row, got[i * row.len ..][0..row.len]) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
    }
}

fn batchedDecodeMatchesSerial(comptime slots: usize) !void {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));

    var caches: [slots]test_cache.TestCache = undefined;
    var handles: [slots]abi.Handle = undefined;
    var positions: [slots]u32 = undefined;
    var slot_ids: [slots]u32 = undefined;
    var ready: usize = 0;
    defer for (caches[0..ready]) |*c| c.deinit();

    var step0: [slots]u32 = undefined;
    var step1: [slots]u32 = undefined;
    for (0..slots) |i| {
        caches[i] = try test_cache.TestCache.init(a, m.cfg.num_blocks);
        ready += 1;
        handles[i] = caches[i].handle();
        positions[i] = 0;
        slot_ids[i] = @intCast(i);
        step0[i] = @intCast((i * 7 + 3) % m.cfg.vocab_size);
        step1[i] = @intCast((i * 11 + 5) % m.cfg.vocab_size);
    }

    // Two batched decode ticks exercise both fresh-state and cached GDP/DSA state at 24 slots.
    for ([_][]const u32{ &step0, &step1 }, 0..) |toks, step| {
        @memset(&positions, @intCast(step));
        const ids = mlx.mlx_array_new_data(toks.ptr, &.{ slots, 1 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        var out: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .batched_rows,
            .logits = if (step == 1) .last_row else .none,
            .want_hidden = step == 1,
            .rows = 1,
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .slots = .of(&slot_ids),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .cache_ops = &test_cache.ops,
        }, &out).isOk());
        if (step == 0) continue;
        const got_logits = try conformance.consumeF32(a, out.logits);
        const got_hidden = try conformance.consumeF32(a, out.hidden);
        for (0..slots) |i| {
            var scache = try test_cache.TestCache.init(a, m.cfg.num_blocks);
            defer scache.deinit();
            var o0: abi.ForwardOut = .{};
            try testing.expect(plugin_mod.table.forward(pack.model, &.{
                .mode = .decode,
                .logits = .none,
                .rows = 1,
                .tokens = .of(step0[i..][0..1]),
                .positions = .of(&.{0}),
                .caches = .of(&.{scache.handle()}),
                .cache_ops = &test_cache.ops,
            }, &o0).isOk());
            var o1: abi.ForwardOut = .{};
            try testing.expect(plugin_mod.table.forward(pack.model, &.{
                .mode = .decode,
                .logits = .last_row,
                .want_hidden = true,
                .rows = 1,
                .tokens = .of(step1[i..][0..1]),
                .positions = .of(&.{1}),
                .caches = .of(&.{scache.handle()}),
                .cache_ops = &test_cache.ops,
            }, &o1).isOk());
            const want_logits = try conformance.consumeF32(a, o1.logits);
            const want_hidden = try conformance.consumeF32(a, o1.hidden);
            for (want_logits, got_logits[i * want_logits.len ..][0..want_logits.len]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
            for (want_hidden, got_hidden[i * want_hidden.len ..][0..want_hidden.len]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
        }
    }
}

test "nemochonk unified 24-slot batched decode matches serial decode across GDP, DSA, and MoE" {
    try batchedDecodeMatchesSerial(24);
}

test "nemochonk unified 48-slot batched decode matches serial past 32 rows" {
    try batchedDecodeMatchesSerial(48);
}

test "nemochonk MTP lanes past 8 (n=9) match independent drafts and validate lane contracts" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Loaded.open(testing.io, a, plugin_mod.plugin.name, &plugin_mod.table, try mlxLmFixture(a, true));
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const head = plugin_mod.table.spec.?.head.?;
    try testing.expect(head.load(pack.model, &.{
        .model_dir = .{},
        .dir = &pack.staged.dir,
        .parsed = &pack.parsed,
        .stream = .{ .ctx = m.s.ctx },
    }).isOk());
    const lanes = 9;

    var caches: [lanes]test_cache.TestCache = undefined;
    var handles: [lanes]abi.Handle = undefined;
    var positions: [lanes]u32 = @splat(0);
    var ready: usize = 0;
    defer for (caches[0..ready]) |*c| c.deinit();
    for (0..lanes) |i| {
        caches[i] = try test_cache.TestCache.init(a, 1);
        ready += 1;
        handles[i] = caches[i].handle();
    }

    var sc = Scope.init(a, m.s);
    defer sc.deinit();

    var toks: [lanes]u32 = undefined;
    var hv: [lanes * 64]f32 = undefined;
    for (0..lanes) |i| {
        toks[i] = @intCast((i * 5 + 3) % m.cfg.vocab_size);
        for (0..64) |j| hv[i * 64 + j] = @sin(@as(f32, @floatFromInt(i * 64 + j)) * 0.37);
    }
    const ids = try sc.keep(mlx.mlx_array_new_data(&toks, &.{ lanes, 1 }, 2, .uint32));
    const hidden = try sc.keep(mlx.mlx_array_new_data(&hv, &.{ 1, lanes, 64 }, 3, .float32));

    var out: abi.ForwardOut = .{};
    try testing.expect(head.forward_lanes.?(pack.model, &.{
        .mode = .batched_rows,
        .rows = 1,
        .logits = .none,
        .want_hidden = true,
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .hidden_in = .{ .ctx = hidden.ctx },
        .positions = .of(&positions),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &out).isOk());
    try testing.expectEqualSlices(c_int, &.{ 1, lanes, 64 }, mlx.getShape(.{ .ctx = out.hidden.ctx }));
    const got = try conformance.consumeF32(a, out.hidden);

    for (0..lanes) |i| {
        var solo_cache = try test_cache.TestCache.init(a, 1);
        defer solo_cache.deinit();
        const solo_h = try sc.keep(mlx.mlx_array_new_data(hv[i * 64 ..][0..64].ptr, &.{ 1, 1, 64 }, 3, .float32));
        var solo_out: abi.ForwardOut = .{};
        try testing.expect(head.forward(pack.model, &.{
            .mode = .decode,
            .rows = 1,
            .want_hidden = true,
            .tokens = .of(toks[i..][0..1]),
            .positions = .of(&.{0}),
            .caches = .of(&.{solo_cache.handle()}),
            .cache_ops = &test_cache.ops,
            .hidden_in = .{ .ctx = solo_h.ctx },
        }, &solo_out).isOk());
        const want = try conformance.consumeF32(a, solo_out.hidden);
        for (want, got[i * 64 ..][0..64]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
    }

    // Reject transposed hidden_in `[lanes, 1, H]` and lane count > MAX_LANES (32).
    const bad_hidden = try sc.keep(mlx.mlx_array_new_data(&hv, &.{ lanes, 1, 64 }, 3, .float32));
    var bad_out: abi.ForwardOut = .{};
    try testing.expect(!head.forward_lanes.?(pack.model, &.{
        .mode = .batched_rows,
        .rows = 1,
        .want_hidden = true,
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .hidden_in = .{ .ctx = bad_hidden.ctx },
        .positions = .of(&positions),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &bad_out).isOk());
    var too_many_handles: [33]abi.Handle = @splat(handles[0]);
    var too_many_pos: [33]u32 = @splat(0);
    try testing.expect(!head.forward_lanes.?(pack.model, &.{
        .mode = .batched_rows,
        .rows = 1,
        .want_hidden = true,
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .hidden_in = .{ .ctx = hidden.ctx },
        .positions = .of(&too_many_pos),
        .caches = .of(&too_many_handles),
        .cache_ops = &test_cache.ops,
    }, &bad_out).isOk());
}

test "nemochonk batched verify at sorted-MoE width (3x3=9): all-reject, partial-accept, and all-accept match serial" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));

    var c0 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c0.deinit();
    var c1 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c1.deinit();
    var c2 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c2.deinit();
    const caches = [_]*test_cache.TestCache{ &c0, &c1, &c2 };
    const prompts = [_][]const u32{ &.{ 3, 17, 5, 42 }, &.{ 8, 19 }, &.{ 11, 2, 31 } };
    const draft = [_]u32{ 12, 7, 28, 33, 55, 24, 9, 41, 6 };
    // Accepted counts: 1 (all-reject draft), 2 (partial), 3 (all-accept, no rollback).
    const accepted = [_]usize{ 1, 2, 3 };
    const next = [_]u32{ 23, 18, 51 };
    var want: [3][]const f32 = undefined;
    var offsets: [3]u32 = undefined;

    for (caches, prompts, 0..) |cache, prompt, i| {
        const seq = try std.mem.concat(a, u32, &.{ prompt, draft[i * 3 ..][0..accepted[i]], next[i..][0..1] });
        const logits = try prefillLogits(a, pack.model, m.cfg.num_blocks, seq);
        want[i] = logits[logits.len - m.cfg.vocab_size ..];
        offsets[i] = @intCast(prompt.len);
        var out: abi.ForwardOut = .{};
        try testing.expect(plugin_mod.table.forward(pack.model, &.{
            .mode = .prefill,
            .logits = .none,
            .rows = offsets[i],
            .tokens = .of(prompt),
            .positions = .of(&.{0}),
            .caches = .of(&.{cache.handle()}),
            .cache_ops = &test_cache.ops,
        }, &out).isOk());
    }

    const handles = [_]abi.Handle{ c0.handle(), c1.handle(), c2.handle() };
    const ids = mlx.mlx_array_new_data(&draft, &.{ 3, 3 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    var verify_out: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .rows = 3,
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .logits = .all_rows,
        .want_hidden = true,
        .positions = .of(&offsets),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &verify_out).isOk());
    _ = mlx.mlx_array_free(.{ .ctx = verify_out.logits.ctx });
    _ = mlx.mlx_array_free(.{ .ctx = verify_out.hidden.ctx });

    for (caches, 0..) |cache, i| {
        offsets[i] += @intCast(accepted[i]);
        if (accepted[i] < 3) try rollbackTestCache(cache, offsets[i], @intCast(accepted[i] - 1), m.cfg.gdp_conv_kernel, m.s);
    }

    var dec_out: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .rows = 1,
        .tokens = .of(&next),
        .logits = .last_row,
        .positions = .of(&offsets),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &dec_out).isOk());
    const got = try conformance.consumeF32(a, dec_out.logits);
    for (want, 0..) |row, i| {
        for (row, got[i * row.len ..][0..row.len]) |expected, actual| try testing.expectApproxEqAbs(expected, actual, 1e-4);
    }
}

test "nemochonk Shortcut Latent MoE MXFP4 sorted NAX path matches serial across B=9 and B=24" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    var sc = Scope.init(a, s);
    defer sc.deinit();

    const H: c_int = 128;
    const LATENT: c_int = 768;
    const INTER: c_int = 256;
    // E=32 covers both per_expert < 4 (B=9 -> 90/32 = 2, bm=32 prompt path) and >= 4 (B=24 -> 240/32 = 7, bm=64).
    const E: c_int = 32;
    const K: c_int = 10;
    const cfg: config.Config = .{
        .hidden_size = H,
        .moe_latent_size = LATENT,
        .moe_intermediate_size = INTER,
        .num_experts = E,
        .num_experts_per_tok = K,
        .num_shared_experts = 0,
        .routed_scaling_factor = 3.16,
        .norm_topk_prob = true,
        .use_load_balancing_bias = true,
        .router_bias_space = .score,
        .n_group = 1,
        .topk_group = 1,
        .activation_tanh_clamp_scale = 16.0,
        .rms_norm_eps = 1e-5,
    };

    var prng = std.Random.DefaultPrng.init(0x5A17_95B0);
    const rng = prng.random();
    const mkRandBf16 = struct {
        fn f(alloc: std.mem.Allocator, r: std.Random, scope: *Scope, shape: []const c_int, scale: f32) !Array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try alloc.alloc(f32, n);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return scope.astype(try scope.keep(mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32)), .bfloat16);
        }
    }.f;
    const mkMxBank = struct {
        fn f(alloc: std.mem.Allocator, r: std.Random, scope: *Scope, shape: []const c_int) !weights_mod.ExpertBank {
            const wf = try mkRandBf16(alloc, r, scope, shape, 0.25);
            var q = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(q);
            try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", .{}, scope.s));
            var qw = mlx.mlx_array_new();
            var qs = mlx.mlx_array_new();
            const w_kept = try scope.res(mlx.mlx_vector_array_get(&qw, q, 0), &qw);
            const s_kept = try scope.res(mlx.mlx_vector_array_get(&qs, q, 1), &qs);
            return .{ .w = w_kept, .s = s_kept, .bits = 4, .group_size = 32, .mode = .mxfp4 };
        }
    }.f;

    const gate_buf = try a.alloc(f32, @intCast(H * E));
    for (gate_buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;
    const bias_buf = try a.alloc(f32, @intCast(E));
    for (bias_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01 - 0.08;
    const norm_buf = try a.alloc(f32, @intCast(LATENT));
    @memset(norm_buf, 1.0);

    const mw: weights_mod.MoeWeights = .{
        .gate_f32_t = try sc.keep(mlx.mlx_array_new_data(gate_buf.ptr, &.{ H, E }, 2, .float32)),
        .router_biases = try sc.keep(mlx.mlx_array_new_data(bias_buf.ptr, &.{E}, 1, .float32)),
        .down_proj = .{ .w = try mkRandBf16(a, rng, &sc, &.{ H, LATENT }, 0.15) },
        .expert_norm = try sc.astype(try sc.keep(mlx.mlx_array_new_data(norm_buf.ptr, &.{LATENT}, 1, .float32)), .bfloat16),
        .up_proj = .{ .w = try mkRandBf16(a, rng, &sc, &.{ LATENT, H }, 0.15) },
        .w1 = try mkMxBank(a, rng, &sc, &.{ E, INTER, LATENT }),
        .w2 = try mkMxBank(a, rng, &sc, &.{ E, LATENT, INTER }),
    };

    for ([_]c_int{ 9, 24 }) |b| {
        const x = try mkRandBf16(a, rng, &sc, &.{ b, 1, H }, 1.0);
        const batched = try moe_mod.forwardMoe(&sc, &cfg, &mw, x, x);
        const got = try readF32Slice(a, batched, s);
        for (0..@intCast(b)) |i| {
            const xi = try sc.slice(x, 0, @intCast(i), @intCast(i + 1));
            const serial = try moe_mod.forwardMoe(&sc, &cfg, &mw, xi, xi);
            const want = try readF32Slice(a, serial, s);
            const st = try cosineAndMaxDiff(got[i * @as(usize, @intCast(H)) ..][0..@intCast(H)], want);
            try testing.expect(st.cos > 0.999);
            try testing.expect(st.max_diff < 5e-2);
        }
    }

    // At 40 rows even non-NAX GPUs use the packed prefill route. Fail scope growth after each retained array.
    const prefill = try mkRandBf16(a, rng, &sc, &.{ 1, 40, H }, 1.0);
    var capacity: usize = 1;
    while (true) : (capacity += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 1, .resize_fail_index = 0 });
        var limited = Scope.init(failing.allocator(), s);
        defer limited.deinit();
        try limited.items.ensureTotalCapacityPrecise(limited.a, capacity);
        _ = moe_mod.forwardMoe(&limited, &cfg, &mw, prefill, prefill) catch |err| {
            if (err == error.OutOfMemory and failing.has_induced_failure) continue;
            return err;
        };
        break;
    }
}

test "nemochonk vision: Pixtral peak memory stays bounded as layers repeat" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();

    // Share weights so only the number of intermediate activations changes.
    const d = 128;
    const norm = try sc.zeros(&.{d}, .bfloat16);
    const proj: weights_mod.Linear = .{ .w = try sc.zeros(&.{ d, d }, .bfloat16) };
    var layers: [24]vision_mod.VitLayer = @splat(.{
        .attn_norm = norm,
        .wq = proj,
        .wk = proj,
        .wv = proj,
        .wo = proj,
        .ffn_norm = norm,
        .w1 = proj,
        .w2 = proj,
        .w3 = proj,
    });
    var tower: vision_mod.VisionTower = .{
        .vcfg = .{ .patch_size = 1, .hidden_size = d, .num_attention_heads = 1 },
        .text_hidden = d,
        .text_rms_norm_eps = 1e-5,
        .s = s,
        .patch_conv_ohwi = try sc.zeros(&.{ d, 1, 1, 3 }, .bfloat16),
        .ln_pre = norm,
        .merger = .{ .w = try sc.zeros(&.{ 4 * d, d }, .bfloat16) },
        .adapter_in = proj,
        .adapter_out = proj,
    };
    const pixels = try sc.zeros(&.{ 1, 32, 32, 3 }, .bfloat16);
    var prev_cache: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&prev_cache, 0));
    defer _ = mlx.mlx_set_cache_limit(&prev_cache, prev_cache);
    // Over its memory limit MLX waits for the GPU after each command buffer. Under it, up to ten run behind the encoder
    // and hold their buffers, and the peak follows the GPU's pace.
    var prev_limit: usize = 0;
    try mlx.check(mlx.mlx_set_memory_limit(&prev_limit, 0));
    defer _ = mlx.mlx_set_memory_limit(&prev_limit, prev_limit);
    var peaks: [2]usize = undefined;
    for ([_]usize{ 4, layers.len }, &peaks) |depth, *peak| {
        tower.layers = layers[0..depth];
        _ = mlx.mlx_array_free(try tower.forward(pixels, 32, 32));
        _ = mlx.mlx_synchronize(s);
        _ = mlx.mlx_clear_cache();
        var base: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&base));
        try mlx.check(mlx.mlx_reset_peak_memory());
        const out = try tower.forward(pixels, 32, 32);
        defer _ = mlx.mlx_array_free(out);
        _ = mlx.mlx_synchronize(s);
        try mlx.check(mlx.mlx_get_peak_memory(peak));
        peak.* -|= base;
    }
    std.debug.print("[pixtral] peak bytes: 4 layers {d}, 24 layers {d}\n", .{ peaks[0], peaks[1] });
    try testing.expect(peaks[0] > 0);
    try testing.expect(peaks[1] < 3 * peaks[0]);
}

test "nemochonk CUDA: dense SDPA rows stay aligned after a five-way DSA projection" {
    if (!mlx.cudaAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 2, 4, 8, 16, 32 }) |heads| {
        var sc = Scope.init(a, s);
        defer sc.deinit();
        var left = try test_cache.TestCache.init(a, 1);
        defer left.deinit();
        var right = try test_cache.TestCache.init(a, 1);
        defer right.deinit();
        const idx: c_int = if (heads == 32) 8 else 4;
        const w: weights_mod.DsaWeights = .{
            .qkv_proj = .{ .w = try sc.zeros(&.{ 32, (heads + 2) * 256 + 128 + idx }, .bfloat16) },
            .qkv_includes_idx = true,
            .indexer = .{},
            .wo = .{ .w = try sc.zeros(&.{ heads * 256, 32 }, .bfloat16) },
        };
        const x = try sc.zeros(&.{ 2, 26, 32 }, .bfloat16);
        const cfg: config.Config = .{ .num_attention_heads = @intCast(heads), .dsa_index_heads = @intCast(idx) };
        var picks = [_]?Array{ null, null };
        var parts: [2]Array = undefined;
        const out = try @import("dsa.zig").forward(&sc, &cfg, .{ .mixer = .dsa, .dsa_sharing = .full }, &w, x, &test_cache.ops, &.{ left.handle(), right.handle() }, 0, &.{ 0, 0 }, &picks, &parts, false);
        for ([_]Array{ left.layers[0].v, right.layers[0].v }) |v| {
            try mlx.check(mlx.mlx_array_eval(v));
            try testing.expectEqual(0, (mlx.mlx_array_strides(v)[2] * mlx.mlx_array_itemsize(v)) % 16);
        }
        try mlx.check(mlx.mlx_array_eval(out));
    }
}

const MockGroup = @import("../../sdk/bases/tp_test.zig").MockGroup;

fn tensorPack(a: std.mem.Allocator, comptime format: plugin_mod.FixtureFormat) !conformance.Loaded {
    return conformance.Loaded.open(testing.io, a, "nemochonk", &plugin_mod.table, try plugin_mod.fixtureWith(a, 1, format));
}

fn tensorLoad(pack: *const conformance.Loaded, ops: *const abi.DistOps, fused: ?[]const u8) !*plugin_mod.Model {
    var res = Resident.adopt(try loadWeightsOpt(testing.io, testing.allocator, pack.staged.path, .{}));
    defer res.deinit();
    if (fused) |key| try res.weights.put(key, mlx.mlx_array_new_int(1));
    if (config.of(&pack.parsed).vision) |v| {
        const d: c_int = @intCast(v.hidden_size);
        const h: c_int = @intCast(config.of(&pack.parsed).hidden_size);
        const Key = struct { []const u8, []const c_int };
        for ([_]Key{
            .{ "vision_encoder.patch_conv.weight", &.{ d, 3, 1, 1 } },
            .{ "vision_encoder.ln_pre.weight", &.{d} },
            .{ "pre_mm_projector_norm.weight", &.{d} },
            .{ "patch_merger.merging_layer.weight", &.{ d, 4 * d } },
            .{ "vision_language_adapter.w_in.weight", &.{ h, d } },
            .{ "vision_language_adapter.w_out.weight", &.{ h, h } },
        }) |key| {
            var x = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_ones(&x, key[1].ptr, key[1].len, .float32, pack.stream));
            try res.weights.put(key[0], x);
        }
    }
    var ctx: abi.LoadCtx = .{ .model_dir = .of(pack.staged.path), .dir = &pack.staged.dir, .parsed = &pack.parsed, .stream_kind = .cpu };
    ctx.stream.ctx = pack.stream.ctx;
    ctx.weights = &res.source();
    ctx.dist = ops;
    return plugin_mod.loadModel(&ctx);
}

fn expectContiguousRows(a: Array, s: mlx.mlx_stream) !void {
    try mlx.check(mlx.mlx_array_eval(a));
    const shape = mlx.getShape(a);
    const strides = mlx.mlx_array_strides(a);
    var stride: usize = 1;
    var i = shape.len;
    while (i > 0) {
        i -= 1;
        if (shape[i] > 1) try testing.expectEqual(stride, strides[i]);
        stride *= @intCast(shape[i]);
    }

    // A row-contiguous read must reuse the cut's buffer.
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_contiguous(&rows, a, false, s));
    try mlx.check(mlx.mlx_array_eval(rows));
    const data = mlx.mlx_array_data_uint8(a) orelse return error.NoData;
    try testing.expectEqual(data, mlx.mlx_array_data_uint8(rows) orelse return error.NoData);
}

test "nemochonk tensor: every weight slice matches the whole pack bit for bit at 2 and 4 ranks" {
    try expectTensorSlices(.mxfp4);
    try expectTensorSlices(.bf16_mxfp4);
}

fn expectTensorSlices(comptime format: plugin_mod.FixtureFormat) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try tensorPack(arena.allocator(), format);
    defer pack.close();
    const ref: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const a = ref.w.blocks[0];
    const b = ref.w.blocks[1];
    const g = a.mixer.gdp;
    const e = b.ffn.moe;
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, pack.stream);
        defer group.deinit();
        for (0..n) |r| {
            const m = try tensorLoad(&pack, &group.distOps(@intCast(r)), null);
            defer plugin_mod.table.unload(m);
            var sc = Scope.init(testing.allocator, pack.stream);
            defer sc.deinit();
            const x = m.w.blocks[0];
            const y = m.w.blocks[1];
            const h = x.mixer.gdp;
            const f = y.ffn.moe;
            for ([_]Array{ f.w1.w, f.w1.s, f.w2.w, f.w2.s }) |bank|
                try expectContiguousRows(bank, pack.stream);
            // Linear.partial reads the stored [out, in] rows through the transpose.
            for ([_]Array{ h.wo.w, y.mixer.dsa.wo.w, x.ffn.dense.w2.w, f.shared.?.w2.w }) |w|
                try expectContiguousRows(try sc.transpose(w, &.{ 1, 0 }), pack.stream);
            const widths = [_]c_int{ 128, 384, 192, 64, 4, 12 }; // q, k, v, gate, decay, beta
            const Cut = struct { Array, Array, usize, []const c_int };
            for ([_]Cut{
                .{ a.ffn.dense.w1.w, x.ffn.dense.w1.w, 1, &.{} },                .{ a.ffn.dense.w2.w, x.ffn.dense.w2.w, 0, &.{} },
                .{ e.shared.?.w1.w, f.shared.?.w1.w, 1, &.{} },                  .{ e.shared.?.w2.w, f.shared.?.w2.w, 0, &.{} },
                .{ e.w1.w, f.w1.w, 1, &.{} },                                    .{ e.w1.s, f.w1.s, 1, &.{} },
                .{ e.w2.w, f.w2.w, 2, &.{} },                                    .{ e.w2.s, f.w2.s, 2, &.{} },
                .{ g.in_proj.w, h.in_proj.w, 1, &widths },                       .{ g.conv_w_f32, h.conv_w_f32, 0, widths[0..3] },
                .{ g.exp_a, h.exp_a, 0, &.{} },                                  .{ g.dt_bias, h.dt_bias, 0, &.{} },
                .{ g.o_norm_f32, h.o_norm_f32, 2, &.{} },                        .{ g.wo.w, h.wo.w, 0, &.{} },
                .{ b.mixer.dsa.qkv_proj.w, y.mixer.dsa.qkv_proj.w, 1, &.{128} }, .{ b.mixer.dsa.wo.w, y.mixer.dsa.wo.w, 0, &.{} },
                .{ ref.w.lm_head.w, m.w.lm_head.w, 0, &.{} },
            }) |cut| {
                const whole, const local, const axis, const parts = cut;
                const end = mlx.getShape(whole)[axis];
                var start: c_int = 0;
                var slices: [7]Array = undefined;
                const spans: []const c_int = if (parts.len == 0) &.{end} else parts;
                for (spans, 0..) |width, i| {
                    const len = @divExact(width, @as(c_int, @intCast(n)));
                    const lo = start + len * @as(c_int, @intCast(r));
                    slices[i] = try sc.slice(whole, axis, lo, lo + len);
                    start += width;
                }
                if (start < end) slices[spans.len] = try sc.slice(whole, axis, start, end);
                try @import("../../mlx/ops.zig").expectBitEqual(local, try sc.concat(slices[0 .. spans.len + @intFromBool(start < end)], @intCast(axis)));
            }
            try testing.expect((plugin_mod.table.dist orelse return error.MissingTensorSupport).supportsTensor(&pack.parsed, n));
        }
    }
}

fn tensorStep(a: std.mem.Allocator, pack: *const conformance.Loaded, comptime n: u32, comptime ids: []const u32) ![2][]f32 {
    return tensorStepWith(a, pack, n, ids, .{});
}

fn tensorStepWith(a: std.mem.Allocator, pack: *const conformance.Loaded, comptime n: u32, comptime ids: []const u32, media: Array) ![2][]f32 {
    try testing.expect(plugin_mod.table.dist != null);
    const Step = struct {
        fn run(group: *MockGroup, rank: u32, model: *plugin_mod.Model, alloc: std.mem.Allocator, rows: Array, result: *[2][]f32) void {
            if (!group.enter(rank)) return;
            defer group.leave(rank);
            const saved = model.s;
            model.s = mlx.mlx_default_cpu_stream_new();
            defer model.s = saved;
            defer _ = mlx.mlx_stream_free(model.s);
            result[0] = stepOutputsWith(alloc, model, model.cfg.num_blocks, if (ids.len == 1) .decode else .prefill, ids, rows, &result[1]) catch return group.abort();
        }
    };
    var group: MockGroup = undefined;
    group.init(n, pack.stream);
    defer group.deinit();
    var models: [n]?*plugin_mod.Model = @splat(null);
    defer for (models) |m| {
        if (m) |ptr| plugin_mod.table.unload(ptr);
    };
    for (&models, 0..) |*m, r| m.* = try tensorLoad(pack, &group.distOps(@intCast(r)), null);
    var outputs: [n][2][]f32 = undefined;
    var threads: [n]std.Thread = undefined;
    for (models, 0..) |m, r| {
        threads[r] = std.Thread.spawn(.{}, Step.run, .{ &group, @as(u32, @intCast(r)), m.?, a, media, &outputs[r] }) catch |err| {
            group.abort();
            for (threads[0..r]) |th| th.join();
            return err;
        };
    }
    for (threads) |th| th.join();
    try testing.expect(!group.aborted.load(.acquire));
    try testing.expectEqual(5, group.collectives.load(.acquire));
    for (outputs[0], 0..) |first, i| {
        for (outputs[1..]) |out| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(first), std.mem.sliceAsBytes(out[i]));
    }
    return outputs[0];
}

test "nemochonk tensor: four ranks agree bit for bit and match one device" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try tensorPack(a, .mxfp4);
    defer pack.close();
    const ids = &[_]u32{ 3, 17, 5, 42, 9 };
    var want: [2][]f32 = undefined;
    want[0] = try stepOutputs(a, pack.model, config.of(&pack.parsed).num_blocks, .prefill, ids, &want[1]);
    for (try tensorStep(a, &pack, 4, ids), want) |first, whole| {
        const stats = try cosineAndMaxDiff(first, whole);
        try testing.expect(stats.max_diff <= 1e-4 and stats.rel_l2 <= 1e-6);
    }
}

test "nemochonk tensor: rank zero alone loads the image tower, and image rows give every rank one device's output" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try tensorPack(a, .mxfp4);
    defer pack.close();
    const ids = &[_]u32{ 3, 10, 10, 42, 9 };
    const vision: config.VisionConfig = .{ .hidden_size = 4, .num_hidden_layers = 0, .num_attention_heads = 1, .patch_size = 1 };
    const whole: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    whole.cfg.vision = vision;
    @constCast(config.of(&pack.parsed)).vision = vision;

    var group: MockGroup = undefined;
    group.init(2, pack.stream);
    defer group.deinit();
    for (0..2) |r| {
        const m = try tensorLoad(&pack, &group.distOps(@intCast(r)), null);
        defer plugin_mod.table.unload(m);
        try testing.expectEqual(r == 0, m.vision != null);
    }

    var values: [2 * 64]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.2 - 0.5;
    const rows = mlx.mlx_array_new_data(&values, &.{ 1, 2, 64 }, 3, .float32);
    defer _ = mlx.mlx_array_free(rows);
    var want: [2][]f32 = undefined;
    want[0] = try stepOutputsWith(a, whole, whole.cfg.num_blocks, .prefill, ids, rows, &want[1]);
    inline for (.{ 2, 4 }) |n| for (try tensorStepWith(a, &pack, n, ids, rows), want) |first, one| {
        const stats = try cosineAndMaxDiff(first, one);
        try testing.expect(stats.max_diff <= 1e-4 and stats.rel_l2 <= 1e-6);
    };
    const text = try stepOutputs(a, whole, whole.cfg.num_blocks, .prefill, ids, null);
    try testing.expect((try cosineAndMaxDiff(text, want[0])).max_diff > 1e-2);
}

test "nemochonk tensor: BF16 decode rounds after summing 2 and 4 ranks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try tensorPack(a, .bf16_mxfp4);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    try testing.expectEqual(.bfloat16, m.w.act_dtype);
    const ids = &@as([17]u32, @splat(3));
    var want: []f32 = undefined;
    _ = try stepOutputs(a, pack.model, m.cfg.num_blocks, .decode, ids[0..1], &want);
    // The first causal row of a wide prompt keeps the single-device projection bytes.
    var prompt: []f32 = undefined;
    _ = try stepOutputs(a, pack.model, m.cfg.num_blocks, .prefill, ids, &prompt);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(prompt[0..want.len]), std.mem.sliceAsBytes(want));

    inline for (.{ 1, 16 }) |rows| {
        const pair = (try tensorStep(a, &pack, 2, ids[0..rows]))[1];
        const quad = (try tensorStep(a, &pack, 4, ids[0..rows]))[1];
        inline for (.{ pair, quad }, .{ 2, 4 }) |hidden, n| {
            var equal: usize = 0;
            var max_ulp: u32 = 0;
            for (hidden[0..want.len], want) |x, y| {
                const xb: i32 = @bitCast(x);
                const yb: i32 = @bitCast(y);
                try testing.expect((xb ^ yb) >= 0);
                equal += @intFromBool(xb == yb);
                max_ulp = @max(max_ulp, @abs((xb >> 16) - (yb >> 16)));
            }
            errdefer std.debug.print("{d} rows, {d} ranks: {d}/{d} equal, max {d} BF16 ulp\n", .{ rows, n, equal, want.len, max_ulp });
            try testing.expect(equal * 4 >= want.len * 3);
            try testing.expect(max_ulp <= 8);
        }
        // Changing only the rank count reorders F32 sums, including the routed experts.
        var same: usize = 0;
        for (pair, quad) |x, y| same += @intFromBool(x == y);
        try testing.expect(same * 10 >= pair.len * 9);
    }
}

test "nemochonk tensor: refuse uneven and fused cuts and keep experts dense under memory pressure" {
    const dist = plugin_mod.table.dist orelse return error.MissingTensorSupport;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try tensorPack(arena.allocator(), .mxfp4);
    defer pack.close();
    for ([_]u32{ 1, 3, 9 }) |n| try testing.expect(!dist.supportsTensor(&pack.parsed, n));
    try testing.expect(!dist.supportsPipeline(&pack.parsed, 2));
    var group: MockGroup = undefined;
    group.init(4, pack.stream);
    defer group.deinit();
    var ops = group.distOps(0);
    ops.world_size = 3;
    try testing.expectError(error.DistShardUneven, tensorLoad(&pack, &ops, null));
    ops.world_size = 4;
    for ([_][]const u8{ "layers.0.self_attn.wqkv_gate.weight", "layers.2.self_attn.qkv_proj.weight" }) |key|
        try testing.expectError(error.DistFusedPackUnsupported, tensorLoad(&pack, &ops, key));
    var ctx: abi.LoadCtx = .{ .model_dir = .{}, .dir = &pack.staged.dir, .parsed = &pack.parsed, .memory_bound = true };
    try testing.expect(weights_mod.shouldCompact(&ctx, .bfloat16));
    ctx.dist = &ops;
    try testing.expect(!weights_mod.shouldCompact(&ctx, .bfloat16));
}

test "nemochonk CUDA: direct BF16 head matches F32 logits and declines matrix products" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const project = @import("../../sdk/blocks/linear/bf16_head_cuda.zig").project;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 731));

    for ([_][2]c_int{ .{ 517, 1152 }, .{ 262144, 3072 }, .{ 262144, 5632 } }) |shape| {
        const vocab, const width = shape;
        // The two full heads need room for both BF16 and F32 weights.
        if (vocab == 262144 and !@import("build_options").slow_tests) continue;
        var sc = Scope.init(a, s);
        defer sc.deinit();
        var raw = mlx.mlx_array_new();
        const w = try sc.res(mlx.mlx_random_normal(&raw, &shape, 2, .bfloat16, 0, 0.02, key, s), &raw);
        const wt = try sc.astype(try sc.transpose(w, &.{ 1, 0 }), .float32);
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dtype| {
            // A flat F32 slice can reach GEMV at one- or two-float alignment.
            const padding: c_int = if (dtype == .float32 and vocab == 517) 2 else 0;
            var raw_row = mlx.mlx_array_new();
            const row = try sc.res(mlx.mlx_random_normal(&raw_row, &.{width + padding}, 1, dtype, 0, 1, key, s), &raw_row);
            var offset: c_int = 0;
            while (offset <= padding) : (offset += 1) {
                const x = try sc.reshape(try sc.slice(row, 0, offset, offset + width), &.{ 1, width });
                const logits = try project(&sc, x, w) orelse return error.KernelDeclined;
                try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(logits));
                try testing.expectEqualSlices(c_int, &.{ 1, vocab }, mlx.getShape(logits));
                const want = try readF32Slice(a, try sc.matmul(try sc.astype(x, .float32), wt), s);
                defer a.free(want);
                const got = try readF32Slice(a, logits, s);
                defer a.free(got);
                try testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));

                try testing.expect(try project(&sc, try sc.broadcast(x, &.{ 2, width }), w) == null);
                const narrow = try sc.slice(w, 1, 0, width - 1);
                try testing.expect(try project(&sc, x, narrow) == null);
                try testing.expect(try project(&sc, try sc.slice(x, 1, 0, width - 1), narrow) == null);
                try testing.expect(try project(&sc, x, try sc.transpose(wt, &.{ 1, 0 })) == null);
            }
        }
    }
}

test "nemochonk capture_layers: returns post-block wide-residual readouts across eval boundaries" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));

    try testing.expect(pack.parsed.caps.dflash_capture);
    try testing.expect(pack.parsed.caps.dflash_policy);
    try testing.expect(pack.parsed.caps.dflash_flat_verify);

    const last_block: u32 = @intCast(m.cfg.num_blocks - 1);
    const mid_block: u32 = last_block / 2;
    const cap_ids = [_]u32{ 0, mid_block, last_block };
    const toks = [_]u32{ 1, 5, 9, 12 };

    // Run 1: eval_every = 2 (crosses eval boundaries while preserving captured tensors).
    var cap_out = [_]abi.Array{ .{}, .{}, .{} };
    var c1 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c1.deinit();
    var out1: abi.ForwardOut = .{ .captured = &cap_out };
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .rows = toks.len,
        .tokens = .of(&toks),
        .slots = .of(&.{1}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c1.handle()}),
        .capture_layers = .of(&cap_ids),
        .cache_ops = &test_cache.ops,
        .eval_every = 2,
    }, &out1).isOk());
    defer {
        if (out1.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out1.logits.ctx });
    }

    // Run 2: eval_every = 0 (single graph) must match Run 1 on both logits and captures.
    var cap_ref = [_]abi.Array{ .{}, .{}, .{} };
    var c2 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c2.deinit();
    var out2: abi.ForwardOut = .{ .captured = &cap_ref };
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .last_row,
        .rows = toks.len,
        .tokens = .of(&toks),
        .slots = .of(&.{2}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c2.handle()}),
        .capture_layers = .of(&cap_ids),
        .cache_ops = &test_cache.ops,
        .eval_every = 0,
    }, &out2).isOk());
    defer {
        if (out2.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out2.logits.ctx });
    }

    for (cap_out, cap_ref) |got, ref| {
        try testing.expect(got.ctx != null);
        try testing.expect(ref.ctx != null);
        const got_arr: Array = .{ .ctx = got.ctx };
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(toks.len), @intCast(m.cfg.hidden_size) }, mlx.getShape(got_arr));
        const got_f = try conformance.consumeF32(a, got);
        const ref_f = try conformance.consumeF32(a, ref);
        try testing.expectEqual(ref_f.len, got_f.len);
        for (got_f, ref_f) |g, r| try testing.expectApproxEqAbs(r, g, 1e-4);
    }

    // Verify prompt_drops_logits (.none) skips logits allocation while still capturing layers.
    var cap_none = [_]abi.Array{ .{}, .{}, .{} };
    var c3 = try test_cache.TestCache.init(a, m.cfg.num_blocks);
    defer c3.deinit();
    var out3: abi.ForwardOut = .{ .captured = &cap_none };
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .none,
        .rows = toks.len,
        .tokens = .of(&toks),
        .slots = .of(&.{3}),
        .positions = .of(&.{0}),
        .caches = .of(&.{c3.handle()}),
        .capture_layers = .of(&cap_ids),
        .cache_ops = &test_cache.ops,
    }, &out3).isOk());
    try testing.expect(out3.logits.ctx == null);
    for (cap_none) |c| {
        try testing.expect(c.ctx != null);
        _ = mlx.mlx_array_free(.{ .ctx = c.ctx });
    }
}

test "nemochonk glp: alpha 0 and plain requests equal stock bit for bit; +glp steers rank-3 post-write readouts without altering hyperstreams" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const glp_stack = @import("../../sdk/weights/glp.zig");
    const glp_file = @import("../../sdk/testing/glp_file.zig");
    const wide = @import("wide_residual.zig");

    var pack = try conformance.Pack(plugin_mod).open(a);
    defer pack.close();
    const m: *plugin_mod.Model = @ptrCast(@alignCast(pack.model));
    const h: usize = m.cfg.hidden_size;
    const n_blocks = m.cfg.num_blocks;
    try testing.expectEqual(@as(u32, 2), n_blocks);

    // Build a rank-3 orthonormal basis steering both blocks (0 -> block 1 attn + shortcut_read, 1 -> final_read)
    // and parse it through the real GGUF reader (`glp_stack.parse`).
    var b_raw: [2 * 3 * 64]f32 = @splat(0);
    for (0..2) |li| {
        for (0..3) |r_i| {
            const dst = b_raw[(li * 3 + r_i) * h ..][0..h];
            dst[r_i] = 0.6;
            dst[r_i + 3] = 0.8;
        }
    }
    const g_dirs = [_]glp_file.Dir{
        .{ .name = "direction.0", .data = b_raw[0..h] },
        .{ .name = "direction.0.1", .data = b_raw[h .. 2 * h] },
        .{ .name = "direction.0.2", .data = b_raw[2 * h .. 3 * h] },
        .{ .name = "direction.1", .data = b_raw[3 * h .. 4 * h] },
        .{ .name = "direction.1.1", .data = b_raw[4 * h .. 5 * h] },
        .{ .name = "direction.1.2", .data = b_raw[5 * h .. 6 * h] },
    };
    const kvs = [_]glp_file.Kv{
        .{ .key = "general.name", .value = .{ .str = "nemochonk-rank3-test" } },
        .{ .key = "glp.spec_version", .value = .{ .uint = 3 } },
        .{ .key = "glp.mode", .value = .{ .str = "project" } },
        .{ .key = "glp.alpha_default", .value = .{ .float = 1.5 } },
        .{ .key = "glp.rank", .value = .{ .uint = 3 } },
        .{ .key = "glp.orthonormal", .value = .{ .boolean = true } },
        .{ .key = "glp.dir_scales", .value = .{ .str = "1,0.5,2" } },
        .{ .key = "glp.layer_scales", .value = .{ .str = "1:0.5" } },
        .{ .key = "glp.hook_point", .value = .{ .str = glp_stack.hook } },
        .{ .key = "glp.layer_ids_zero_based", .value = .{ .str = "0,1" } },
        .{ .key = "glp.content_sha256", .value = .{ .str = &try glp_file.contentHash(&g_dirs) } },
    };
    var why: [512]u8 = undefined;
    var vec = try glp_stack.parse(a, try glp_file.bytes(a, &kvs, &g_dirs, 3), "nemo-r3.gguf", &why);
    defer vec.deinit(a);

    // Incompatible vectors are refused by name.
    var bad_w = vec;
    bad_w.width = h * 3;
    try testing.expectError(error.GlpWidth, plugin_mod.glp_mod.validate(&m.cfg, .{ .vector = &bad_w, .alpha = 1 }));
    var bad_h = vec;
    bad_h.hook = .hc_fold_pre_engram;
    try testing.expectError(error.GlpHook, plugin_mod.glp_mod.validate(&m.cfg, .{ .vector = &bad_h, .alpha = 1 }));
    const over_layers = [_]u32{ 0, n_blocks };
    var bad_l = vec;
    bad_l.layers = &over_layers;
    try testing.expectError(error.GlpLayerRange, plugin_mod.glp_mod.validate(&m.cfg, .{ .vector = &bad_l, .alpha = 1 }));

    const toks = [_]u32{ 3, 17, 5, 42 };
    const runFwd = struct {
        fn call(a_in: std.mem.Allocator, mdl: *plugin_mod.Model, slot: u32, glp_flag: bool) ![]f32 {
            var c = try test_cache.TestCache.init(a_in, mdl.cfg.num_blocks);
            defer c.deinit();
            var out: abi.ForwardOut = .{};
            const v = plugin_mod.table.forward(mdl, &.{
                .mode = .prefill,
                .logits = .all_rows,
                .rows = toks.len,
                .tokens = .of(&toks),
                .slots = .of(&.{slot}),
                .positions = .of(&.{0}),
                .caches = .of(&.{c.handle()}),
                .cache_ops = &test_cache.ops,
                .glp = glp_flag,
            }, &out);
            try testing.expect(v.isOk());
            return conformance.consumeF32(a_in, out.logits);
        }
    }.call;

    const stock_logits = try runFwd(a, m, 1, false);

    // Alpha 0: +glp forward is bit-identical to stock.
    m.glp = try plugin_mod.glp_mod.initArmed(std.heap.c_allocator, &m.cfg, .{ .vector = &vec, .alpha = 0 });
    const zero_logits = try runFwd(a, m, 2, true);
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(stock_logits)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(zero_logits)));
    m.glp.?.deinit();
    m.glp = null;

    // Non-zero alpha: plain request stays bit-identical to stock, +glp steers logits, and block 0's hyperstream
    // stays untouched while final_read's pre-norm readout loses the steered basis components.
    m.glp = try plugin_mod.glp_mod.initArmed(std.heap.c_allocator, &m.cfg, .{ .vector = &vec, .alpha = vec.alpha_default });
    const plain_logits = try runFwd(a, m, 3, false);
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(stock_logits)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(plain_logits)));

    const steered_logits = try runFwd(a, m, 4, true);
    var max_diff: f32 = 0;
    for (stock_logits, steered_logits) |s, g| max_diff = @max(max_diff, @abs(s - g));
    try testing.expect(max_diff > 1e-2);

    // Trace block 0 hyperstream on stock vs +glp: block 0's input and hyperstream buffer are unsteered.
    var sc = Scope.init(a, m.s);
    defer sc.deinit();
    const ids_arr = try sc.keep(mlx.mlx_array_new_data(&toks, &[_]c_int{ 1, toks.len }, 2, .uint32));
    var c_s = try test_cache.TestCache.init(a, n_blocks);
    defer c_s.deinit();
    var s_streams = [_]Array{ .{}, .{} };
    var tr_s: plugin_mod.DebugTrace = .{ .streams = &s_streams };
    m.glp_on = false;
    _ = try plugin_mod.forwardRows(&sc, m, ids_arr, &test_cache.ops, &.{c_s.handle()}, &.{0}, 0, .{}, 0, false, .{}, &tr_s);

    var c_g = try test_cache.TestCache.init(a, n_blocks);
    defer c_g.deinit();
    var g_streams = [_]Array{ .{}, .{} };
    var tr_g: plugin_mod.DebugTrace = .{ .streams = &g_streams };
    m.glp_on = true;
    defer m.glp_on = false;
    const final_g = try plugin_mod.forwardRows(&sc, m, ids_arr, &test_cache.ops, &.{c_g.handle()}, &.{0}, 0, .{}, 0, false, .{}, &tr_g);

    const s0 = try conformance.consumeF32(a, .{ .ctx = s_streams[0].ctx });
    const g0 = try conformance.consumeF32(a, .{ .ctx = g_streams[0].ctx });
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(s0)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(g0)));

    // Verify block 1's final readout matches readMix -> projectOutBasis -> rmsNorm against stock r_streams[1].
    // (Note: r_streams[1] differs between stock and steered because block 1's inputs were steered by direction.0,
    // so verify final_g matches readMix(g_streams[1]) -> projectOutBasis(layer 1) -> rmsNorm(final_norm)!)
    const g_mix = try wide.readMix(&sc, g_streams[1], &m.w.final_read, mlx.mlx_array_dtype(m.w.final_norm));
    defer _ = mlx.mlx_array_free(g_streams[1]);
    defer _ = mlx.mlx_array_free(s_streams[1]);
    const g_proj = try sc.keep(try m.glp.?.at(1).?.project(g_mix, 3, m.s));
    const want_final = try sc.rms(g_proj, m.w.final_norm, m.cfg.rms_norm_eps);
    const got_f = try conformance.consumeF32(a, .{ .ctx = sc.out(final_g).ctx });
    const want_f = try conformance.consumeF32(a, .{ .ctx = sc.out(want_final).ctx });
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want_f)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got_f)));
}
