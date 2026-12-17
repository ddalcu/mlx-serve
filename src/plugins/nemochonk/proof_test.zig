//! Parity and behavioral tests for the NemoChonk (`mistral_large5`) plugin.
//! Hermetic tests run on the synthetic conformance pack; env/disk-gated parity tests compare against
//! the PyTorch vLLM goldens from `tests/dump_nemochonk_fixtures.py` (`/tmp/nemochonk-fixtures/{nano,flash}`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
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
    const p1 = [_]u32{ 8, 22, 33, 44 };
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
        .positions = .of(&.{4}),
        .caches = .of(&.{c_s1.handle()}),
        .cache_ops = ops,
    }, &out_s1).isOk());
    const serial1 = try conformance.consumeF32(a, out_s1.logits);

    var out_batch: abi.ForwardOut = .{};
    try testing.expect(plugin_mod.table.forward(pack.model, &.{
        .mode = .batched_rows,
        .logits = .last_row,
        .rows = 1,
        .tokens = .of(&.{ 12, 55 }),
        .slots = .of(&.{ 10, 11 }),
        .positions = .of(&.{ 6, 4 }),
        .caches = .of(&.{ c_b0.handle(), c_b1.handle() }),
        .cache_ops = ops,
    }, &out_batch).isOk());
    const batch_logits = try conformance.consumeF32(a, out_batch.logits);
    for (0..V) |j| {
        try testing.expectApproxEqAbs(full_logits[6 * V + j], batch_logits[j], 1e-4);
        try testing.expectApproxEqAbs(serial1[j], batch_logits[V + j], 1e-4);
    }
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

fn cosineAndMaxDiff(got: []const f32, want: []const f32) struct { cos: f64, max_diff: f32, rel_l2: f64 } {
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    var sq_err: f64 = 0;
    var md: f32 = 0;
    for (got, want) |g, w| {
        dot += @as(f64, g) * @as(f64, w);
        ng += @as(f64, g) * @as(f64, g);
        nw += @as(f64, w) * @as(f64, w);
        const d = g - w;
        sq_err += @as(f64, d) * @as(f64, d);
        md = @max(md, @abs(d));
    }
    const cos = if (ng > 0 and nw > 0) dot / (@sqrt(ng) * @sqrt(nw)) else 1.0;
    const rel = if (nw > 0) @sqrt(sq_err / nw) else @sqrt(sq_err);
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
    const h_full = try plugin_mod.forwardSlot(&sc, m, ids_arr, ops, c_full.handle(), 0, 0, .{}, 0, false, &trace);
    const got_hidden = try readF32Slice(a, h_full, s);

    for (0..nb) |bi| {
        var kb: [64]u8 = undefined;
        if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_mixer_out", .{bi}))) |ref_m| {
            const m_got = try readF32Slice(a, mix_tr[bi], s);
            const m_ref = try readF32Slice(a, ref_m, s);
            const st = cosineAndMaxDiff(m_got, m_ref);
            if (st.cos < 0.999) std.debug.print("{s} block {d} mixer: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.999);
        }
        if (ffn_tr[bi].ctx != null) if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_ffn_out", .{bi}))) |ref_f| {
            const f_got = try readF32Slice(a, ffn_tr[bi], s);
            const f_ref = try readF32Slice(a, ref_f, s);
            const st = cosineAndMaxDiff(f_got, f_ref);
            if (st.cos < 0.999) std.debug.print("{s} block {d} ffn: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.999);
        };
        if (str_tr[bi].ctx != null) if (goldens.get(try std.fmt.bufPrint(&kb, "block_{d}_streams", .{bi}))) |ref_s| {
            const s_got = try readF32Slice(a, str_tr[bi], s);
            const s_ref = try readF32Slice(a, ref_s, s);
            const st = cosineAndMaxDiff(s_got, s_ref);
            if (st.cos < 0.9995) std.debug.print("{s} block {d} streams: cos={d:.6} rel_l2={d:.6} max={d:.6}\n", .{ label, bi, st.cos, st.rel_l2, st.max_diff });
            try testing.expect(st.cos > 0.9995);
        };
    }

    const h_stat = cosineAndMaxDiff(got_hidden, want_hidden);
    std.debug.print("[nemochonk parity {s}] final_hidden: cos={d:.6} rel_l2={d:.6} max_diff={d:.5}\n", .{ label, h_stat.cos, h_stat.rel_l2, h_stat.max_diff });
    try testing.expect(h_stat.cos > 0.9995);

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
    const full_stat = cosineAndMaxDiff(got_full, want_full);
    std.debug.print("[nemochonk parity {s}] logits_full:  cos={d:.6} rel_l2={d:.6} max_diff={d:.5}\n", .{ label, full_stat.cos, full_stat.rel_l2, full_stat.max_diff });
    try testing.expect(full_stat.cos > 0.9995);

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

    const step_stat = cosineAndMaxDiff(step_logits, want_step);
    const self_stat = cosineAndMaxDiff(step_logits, got_full);
    std.debug.print("[nemochonk parity {s}] logits_step:  cos={d:.6} rel_l2={d:.6} max_diff={d:.5} (self full-vs-step max={d:.5})\n", .{ label, step_stat.cos, step_stat.rel_l2, step_stat.max_diff, self_stat.max_diff });
    try testing.expect(step_stat.cos > 0.9995);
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
        const px_st = cosineAndMaxDiff(got_px, want_px);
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

        const vit_st = cosineAndMaxDiff(try readF32Slice(a, vtr.vit_out, s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "vision_encoder_out_{d}", .{img_i})).?, s));
        const mrg_st = cosineAndMaxDiff(try readF32Slice(a, vtr.merged_out, s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "patch_merger_out_{d}", .{img_i})).?, s));
        try testing.expect(vit_st.cos > 0.999);
        try testing.expect(mrg_st.cos > 0.999);

        // Also exercise the C-ABI `MediaHooks.tower` entrypoint directly.
        var out_arr: abi.Array = .{};
        try testing.expect(plugin_mod.table.media.?.tower(mp, &item, &out_arr).isOk());
        proj_arrs[img_i] = .{ .ctx = out_arr.ctx };

        const proj_st = cosineAndMaxDiff(try readF32Slice(a, proj_arrs[img_i], s), try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "projected_image_embeds_{d}", .{img_i})).?, s));
        std.debug.print("[nemochonk vision img {d}] vit cos={d:.6} merger cos={d:.6} proj cos={d:.6} rel_l2={d:.6}\n", .{ img_i, vit_st.cos, mrg_st.cos, proj_st.cos, proj_st.rel_l2 });
        try testing.expect(proj_st.cos > 0.999);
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
    const h_st = cosineAndMaxDiff(got_hidden, want_hidden);
    const full_st = cosineAndMaxDiff(got_full, want_full);
    std.debug.print("[nemochonk vision] final_hidden: cos={d:.6} rel_l2={d:.6}\n", .{ h_st.cos, h_st.rel_l2 });
    std.debug.print("[nemochonk vision] logits_full:  cos={d:.6} rel_l2={d:.6}\n", .{ full_st.cos, full_st.rel_l2 });
    try testing.expect(h_st.cos > 0.999);
    try testing.expect(full_st.cos > 0.999);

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

    const step_st = cosineAndMaxDiff(step_logits, want_step);
    const self_st = cosineAndMaxDiff(step_logits, got_full);
    std.debug.print("[nemochonk vision] logits_step:  cos={d:.6} rel_l2={d:.6} (chunked+decode vs full max={d:.5})\n", .{ step_st.cos, step_st.rel_l2, self_st.max_diff });
    try testing.expect(step_st.cos > 0.999);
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

    const tp_h_st = cosineAndMaxDiff(got_tp_hidden, try readF32Slice(a, goldens.get("target_prefill_hidden").?, s));
    const tp_l_st = cosineAndMaxDiff(got_tp_logits, try readF32Slice(a, goldens.get("target_prefill_logits").?, s));
    try testing.expect(tp_h_st.cos > 0.9995);
    try testing.expect(tp_l_st.cos > 0.9995);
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
        const mh_all = try mtp_mod.forwardRows(&sc, m, &m.mtp.?, ids_arr, tp_hidden_arr, .{}, 0, ops, c_dbg.handle(), false, &mtr);
        try testing.expect(cosineAndMaxDiff(try readF32Slice(a, mtr.proj_out, s), try readF32Slice(a, goldens.get("mtp_step0_proj_out").?, s)).cos > 0.999);
        try testing.expect(cosineAndMaxDiff(try readF32Slice(a, mtr.attn_out, s), try readF32Slice(a, goldens.get("mtp_step0_attn_out").?, s)).cos > 0.999);
        try testing.expect(cosineAndMaxDiff(try readF32Slice(a, mtr.ffn_out, s), try readF32Slice(a, goldens.get("mtp_step0_ffn_out").?, s)).cos > 0.999);
        try testing.expect(cosineAndMaxDiff(try readF32Slice(a, mh_all, s), try readF32Slice(a, goldens.get("mtp_prefill_hidden").?, s)).cos > 0.999);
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
        const h_st = cosineAndMaxDiff(got_h, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "mtp_draft_step{d}_hidden", .{step_k})).?, s));
        const l_st = cosineAndMaxDiff(got_l, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "mtp_draft_step{d}_logits", .{step_k})).?, s));
        std.debug.print("[nemochonk mtp R0 step {d}] hidden cos={d:.6} logits cos={d:.6}\n", .{ step_k, h_st.cos, l_st.cos });
        try testing.expect(h_st.cos > 0.999);
        try testing.expect(l_st.cos > 0.999);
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
    try testing.expect(cosineAndMaxDiff(got_v_logits, try readF32Slice(a, goldens.get("target_verify_logits").?, s)).cos > 0.9995);
    try testing.expect(cosineAndMaxDiff(try readF32Slice(a, v_hid_arr, s), try readF32Slice(a, goldens.get("target_verify_hidden").?, s)).cos > 0.9995);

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
        const h_st = cosineAndMaxDiff(got_h, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "round1_draft_step{d}_hidden", .{step_k})).?, s));
        const l_st = cosineAndMaxDiff(got_l, try readF32Slice(a, goldens.get(try std.fmt.bufPrint(&kb, "round1_draft_step{d}_logits", .{step_k})).?, s));
        std.debug.print("[nemochonk mtp R1 step {d}] hidden cos={d:.6} logits cos={d:.6}\n", .{ step_k, h_st.cos, l_st.cos });
        try testing.expect(h_st.cos > 0.999);
        try testing.expect(l_st.cos > 0.999);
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
