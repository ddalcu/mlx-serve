//! Tiny CPU packs and an opt-in checkpoint comparison with mlx-audio.
const std = @import("std");
const t = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const media_pack = @import("../../sdk/testing/media_pack.zig");
const weights = @import("../../sdk/weights/resident.zig");
const wav = @import("../../sdk/media/wav.zig");
const plugin = @import("plugin.zig");
const model = @import("model.zig");

test "voxcpm2: one acoustic patch is 160 ms of mono audio, repeatable and cancellable" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try media_pack.MediaPack(plugin).open(a);
    defer pack.close();
    const body =
        \\{"input":"hello","instructions":"happy","max_tokens":1,"steps":2,"seed":9}
    ;
    const first = try a.dupe(u8, (try pack.run(body)).ok);
    try t.expectEqualSlices(u8, first, (try pack.run(body)).ok);
    const clip = try wav.decode(a, first);
    try t.expectEqual(48000, clip.sample_rate);
    try t.expectEqual(1, clip.channels);
    try t.expectEqual(7688, clip.pcm.len);
    try pack.expectLeaves(body, &.{}, "Generating", 0);
}

test "voxcpm2: interruption inside encoder, solver and decoder releases the next request" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try media_pack.MediaPack(plugin).open(a);
    defer pack.close();
    const samples = try a.alloc(f32, 3 * 16000);
    @memset(samples, 0.1);
    const bytes = try wav.encodePcm16Mono(a, samples, 16000);
    const b64 = std.base64.standard.Encoder;
    const ref = b64.encode(try a.alloc(u8, b64.calcSize(bytes.len)), bytes);
    const clone = try std.json.Stringify.valueAlloc(a, .{ .input = "hello", .ref_audio = ref, .max_tokens = 1 }, .{});
    const short_ref = b64.encode(try a.alloc(u8, b64.calcSize(bytes.len - 2)), bytes[0 .. bytes.len - 2]);
    const clipped = try std.json.Stringify.valueAlloc(a, .{ .input = "hello", .ref_audio = short_ref, .max_tokens = 1 }, .{});
    try t.expect((try pack.run(clipped)) == .refused);
    // One initial poll and two encoder windows precede the LM prefill.
    try pack.expectLeaves(clone, &.{}, "Encoding", 1);
    try pack.expectLeaves(clone, &.{}, "Encoding", 2);
    const body =
        \\{"input":"hello","max_tokens":1,"steps":10,"seed":7}
    ;
    try pack.expectLeaves(body, &.{}, "Generating", 1);
    try pack.expectLeaves(body, &.{}, "Decoding", 0);
    try t.expect((try pack.run(body)) == .ok);
}

test "voxcpm2: never substitute an unconditioned voice on bad requests" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var pack = try media_pack.MediaPack(plugin).open(arena.allocator());
    defer pack.close();
    for ([_][]const u8{
        \\{"input":"  "}
        ,
        \\{"input":"Hello","voice":"alloy"}
        ,
        \\{"input":"Hello","instructions":2}
        ,
        \\{"input":"Hello","ref_audio":"UklG"}
        ,
        \\{"input":"Hello","ref_text":"hi"}
        ,
        \\{"input":"Hello","max_tokens":0}
        ,
        \\{"input":"Hello","steps":1}
        ,
        \\{"input":"Hello","seed":-1}
    }) |body| try t.expect((try pack.run(body)) == .refused);
}

fn floats(g: *ops.Graph, x: ops.Array) ![]const f32 {
    const y = try g.call(mlx.mlx_contiguous, .{ try g.astype(x, .float32), false });
    try ops.eval(y);
    return mlx.mlx_array_data_float32(y).?[0..mlx.mlx_array_size(y)];
}

fn compare(g: *ops.Graph, w: *const weights.Weights, name: []const u8, got: ops.Array, bar: f64) !void {
    const actual = try floats(g, got);
    const expected = try floats(g, w.get(name) orelse return error.RegenerateVoxOracle);
    try t.expectEqual(expected.len, actual.len);
    var dot: f64 = 0;
    var xx: f64 = 0;
    var yy: f64 = 0;
    for (expected, actual) |x, y| {
        xx += x * x;
        yy += y * y;
        dot += x * y;
    }
    const cos = dot / @sqrt(xx * yy);
    const rms = @sqrt(yy / xx);
    std.debug.print("voxcpm2 {s}: cos {d:.9} RMS ratio {d:.9}\n", .{ name, cos, rms });
    try t.expect(cos >= bar);
    try t.expectApproxEqAbs(1.0, rms, 0.02);
}

test "voxcpm2: mlx-audio reference, directed cloning and seeded autoregressive patches" {
    const dir = std.mem.span(std.c.getenv("VOXCPM2_MODEL") orelse return error.SkipZigTest);
    const root = std.mem.span(std.c.getenv("VOXCPM2_ORACLE_DIR") orelse return error.SkipZigTest);
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var oracle = try weights.loadWeightsFile(t.allocator, root, "vox-oracle.safetensors");
    defer oracle.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var m = try model.Model.init(t.io, t.allocator, dir, s);
    defer m.deinit();
    var g = ops.Graph.init(t.allocator, s);
    defer g.deinit();
    const ids = try m.tokenize(a, "Hello, can you hear me?", "quiet, thoughtful");
    const correct = oracle.get("ids").?;
    try ops.eval(correct);
    try t.expectEqualSlices(u32, mlx.mlx_array_data_uint32(correct).?[0..mlx.mlx_array_size(correct)], ids);
    const pcm = try @import("resample.zig").resample(a, try floats(&g, oracle.get("samples").?), 24000);
    const reference = try m.net.vae.encode(&g, pcm, null);
    try compare(&g, &oracle, "reference", reference, 0.99999);
    const seq = try m.generate(&g, ids, reference, .{ .seed = 73, .max_tokens = 3 }, null);
    try t.expect(seq.truncated);
    try compare(&g, &oracle, "mu", seq.mu, 0.999);
    try compare(&g, &oracle, "patches", seq.patches, 0.999);
    try compare(&g, &oracle, "audio", try m.net.vae.decode(&g, seq.patches, null), 0.995);
    const repeated = try g.concat(&(@as([6]ops.Array, @splat(seq.patches))), 0);
    try compare(&g, &oracle, "long_audio", try m.net.vae.decode(&g, repeated, null), 0.995);
    for ([_]i32{ 1, 15, 16, 17 }) |length| {
        var scope = g.scope();
        defer scope.deinit();
        const patches = try scope.sliceAxis(repeated, 0, 0, length);
        const audio = try m.net.vae.decode(&scope, patches, null);
        const actual = try floats(&scope, audio);
        try t.expectEqual(@as(usize, @intCast(length * 7680 + 8)), actual.len);
        const name = try std.fmt.allocPrint(a, "tail_{d}", .{length});
        try compare(&scope, &oracle, name, audio, 0.995);
    }

    const long_pcm = try @import("resample.zig").resample(a, try floats(&g, oracle.get("long_samples").?), 24000);
    try t.expect(long_pcm.len > 16 * 2560);
    const long_ref = try m.net.vae.encode(&g, long_pcm, null);
    try compare(&g, &oracle, "long_reference", long_ref, 0.99999);
    const full = try m.generate(&g, ids, long_ref, .{ .seed = 73 }, null);
    const count = ops.shape(full.patches)[0];
    try t.expect(count >= 4 and count < 600);
    try t.expect(!full.truncated);
    try t.expectEqual(ops.shape(oracle.get("natural_patches").?)[0], count);
    try compare(&g, &oracle, "natural_patches", full.patches, 0.999);
    try compare(&g, &oracle, "natural_audio", try m.net.vae.decode(&g, full.patches, null), 0.995);
}

test "voxcpm2: reject incompatible model layouts before accessing tensors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json = (try plugin.conformanceFixture(a)).files[0].bytes;
    const cfg = @import("config.zig");
    try t.expectError(error.InvalidConfig, cfg.parse(a, try std.mem.replaceOwned(u8, a, json, "\"patch_size\":4", "\"patch_size\":0")));
    try t.expectError(error.UnservedQuantMode, cfg.parse(a, try std.mem.concat(a, u8, &.{ "{\"quantization\":{\"mode\":\"mxfp4\",\"bits\":4,\"group_size\":32},", json[1..] })));
}

test "voxcpm2: an affine pack with a quantized text embedding runs end-to-end" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        var pack = try media_pack.MediaPack(plugin).openFixture(arena.allocator(), try @import("fixture.zig").tiny(arena.allocator(), bits));
        defer pack.close();
        const clip = try wav.decode(arena.allocator(), (try pack.run(pack.fx.body)).ok);
        try t.expectEqual(7688, clip.pcm.len);
    }
}
