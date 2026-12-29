//! `audio_tower.zig` against the reference, on a whole Qwen3-ASR pack: these read the pack's config, which the tower
//! itself must not (a plugin that only listens takes it without the model shell).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const model_mod = @import("../../sdk/config/model.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const tower = @import("audio_tower.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const QwenAudio = tower.QwenAudio;
const tokenCount = tower.tokenCount;

const testing = std.testing;

test "tokenCount equals the reference's _get_feat_extract_output_lengths" {
    const cases = [_][2]usize{
        .{ 1, 1 },   .{ 2, 1 },   .{ 3, 1 },   .{ 7, 1 },    .{ 8, 1 },     .{ 9, 2 },        .{ 99, 13 },
        .{ 100, 13 }, .{ 101, 14 }, .{ 180, 23 }, .{ 199, 26 }, .{ 200, 26 }, .{ 680, 88 }, .{ 2113, 275 },
        .{ 120000, 15600 },
    };
    for (cases) |c| try testing.expectEqual(c[1], tokenCount(c[0], 100));
    // A clip under a second is padded to one first, as mlx-audio does.
    try testing.expectEqual(@as(usize, 13), tower.tokensForSamples(800, .{}));
}

// Parity vs the EXECUTED reference: mlx-audio's qwen3_asr on the pack's own
// weights (tests/dump_qwen3_asr_fixtures.py), so a diff is a layout/math bug.
//
//   QWEN3_ASR_MODEL=~/.mlx-serve/models/mlx-community/Qwen3-ASR-0.6B-8bit \
//   QWEN3_ASR_FIXTURE=~/claude-tmp/qwen3-asr/speech_fixture.safetensors \
//   zig build test -Doptimize=ReleaseFast -Dtest-filter="qwen3-asr"
fn envPath(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const p = std.mem.sliceTo(raw, 0);
    return if (p.len == 0) null else p;
}

test "qwen3-asr: single-window scheduling preserves every audio embedding bit" {
    const model_dir = envPath("QWEN3_ASR_MODEL") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var config = try model_mod.parseConfig(testing.io, a, model_dir);
    defer config.deinit(a);
    var weights = try model_mod.loadModelWeights(testing.io, a, model_dir, &config, true);
    defer weights.deinit();
    const cfg = config.qwen_audio.?;
    var qa = try QwenAudio.init(a, cfg, &weights);
    defer qa.deinit();

    var rng = std.Random.DefaultPrng.init(42);
    // Cover every width from the minimum clip through a full window,
    // then cross the boundary where the final window needs a mask.
    const chunk: usize = 2 * cfg.n_window;
    var previous: usize = 0;
    for (tower.MIN_SAMPLES / tower.HOP..cfg.n_window_infer + 2) |frames| {
        const tokens = tokenCount(frames, chunk);
        if (tokens == previous and frames != cfg.n_window_infer) continue;
        previous = tokens;
        const data = try a.alloc(f32, cfg.mel_bins * frames);
        defer a.free(data);
        for (data) |*v| v.* = rng.random().float(f32) * 2 - 1;
        const feats = mlx.mlx_array_new_data(data.ptr, &[_]c_int{ @intCast(cfg.mel_bins), @intCast(frames) }, 2, .float32);
        defer _ = mlx.mlx_array_free(feats);
        const baseline = try qa.encodeImpl(feats, true);
        defer _ = mlx.mlx_array_free(baseline);
        const actual = try qa.encode(feats);
        defer _ = mlx.mlx_array_free(actual);
        try testing.expectEqualSlices(c_int, mlx.getShape(baseline), mlx.getShape(actual));
        const n = mlx.mlx_array_size(baseline);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(baseline).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float32(actual).?[0..n]));
    }
}

test "qwen3-asr: features and audio tower match the reference" {
    const fix_path = envPath("QWEN3_ASR_FIXTURE") orelse return error.SkipZigTest;
    const model_dir = envPath("QWEN3_ASR_MODEL") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var config = try model_mod.parseConfig(testing.io, a, model_dir);
    defer config.deinit(a);
    var weights = try model_mod.loadModelWeights(testing.io, a, model_dir, &config, true);
    defer weights.deinit();
    var fx = try model_mod.loadWeightsSingleFile(a, fix_path);
    defer fx.deinit();
    var qa = try QwenAudio.init(a, config.qwen_audio.?, &weights);
    defer qa.deinit();

    const pcm_arr = fx.get("pcm") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(pcm_arr));
    const pcm = mlx.mlx_array_data_float32(pcm_arr).?[0..mlx.mlx_array_size(pcm_arr)];
    const feats = try qa.features(pcm);
    defer _ = mlx.mlx_array_free(feats);
    const want_f = fx.get("features") orelse return error.MissingFixtureTensor;
    try testing.expectEqualSlices(c_int, mlx.getShape(want_f), mlx.getShape(feats));
    const fd = try maxAbsDiff(feats, want_f, qa.s);
    std.debug.print("[qwen3-asr] features {any} max|diff|={e}\n", .{ mlx.getShape(feats), fd });
    // f32 GPU FFT against numpy's f64 one, after a log and a /4.
    try testing.expect(fd < 1e-3);

    // The tower on the reference's own features, so its diff is the tower's alone.
    const rows = try qa.encode(want_f);
    defer _ = mlx.mlx_array_free(rows);
    const want = fx.get("audio_embeds") orelse return error.MissingFixtureTensor;
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(rows));
    const c = try cosine(rows, want, qa.s);
    const r = try rmsRatio(rows, want, qa.s);
    std.debug.print("[qwen3-asr] audio_embeds {any} cos={d:.6} rms_ratio={d:.5}\n", .{ mlx.getShape(rows), c, r });
    // Same weights, same f32 math, a different op order: near-identical.
    try testing.expect(c > 0.9999 and r > 0.999 and r < 1.001);
}

fn reduceSum(x: A, s: S) !f32 {
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var o = mlx.mlx_array_new();
    const t = try sc.res(mlx.mlx_sum(&o, try sc.astype(x, .float32), false, s), &o);
    try mlx.check(mlx.mlx_array_eval(t));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, t));
    return v;
}

fn maxAbsDiff(x: A, y: A, s: S) !f32 {
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var ab = mlx.mlx_array_new();
    const d = try sc.res(mlx.mlx_abs(&ab, try sc.sub(try sc.astype(x, .float32), try sc.astype(y, .float32)), s), &ab);
    var m = mlx.mlx_array_new();
    const t = try sc.res(mlx.mlx_max(&m, d, false, s), &m);
    try mlx.check(mlx.mlx_array_eval(t));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, t));
    return v;
}

fn cosine(x: A, y: A, s: S) !f32 {
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const xf = try sc.astype(x, .float32);
    const yf = try sc.astype(y, .float32);
    const dot = try reduceSum(try sc.mul(xf, yf), s);
    return dot / @sqrt(try reduceSum(try sc.mul(xf, xf), s) * try reduceSum(try sc.mul(yf, yf), s));
}

fn rmsRatio(x: A, y: A, s: S) !f32 {
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const xf = try sc.astype(x, .float32);
    const yf = try sc.astype(y, .float32);
    return @sqrt(try reduceSum(try sc.mul(xf, xf), s) / try reduceSum(try sc.mul(yf, yf), s));
}
