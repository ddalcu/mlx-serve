//! One pack, one clip, one JSON result on /v1/audio/assessments.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const offload = @import("../../sdk/media/progress.zig").offload;
const job = @import("../../sdk/media/job.zig");
const wav = @import("../../sdk/media/wav.zig");
const campplus = @import("../../sdk/media/campplus.zig");
const weights = @import("../../sdk/weights/resident.zig");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const wav2vec = @import("wav2vec.zig");
pub const config = @import("config.zig");
pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = .of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Engine = struct {
    kind: config.Kind,
    tensors: weights.Weights,
    stream: mlx.mlx_stream,
    owns_stream: bool,
    result: []u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const kind = config.identify(ctx.dir) orelse {
        out.* = Verdict.refuse(.unsupported, "unknown speech-mlx assessment pack");
        return null;
    };
    const e = gpa.create(Engine) catch {
        out.* = Verdict.refuse(.failed, "out of memory");
        return null;
    };
    const w = weights.loadWeightsFile(gpa, ctx.model_dir.slice(), kind.file()) catch |err| {
        gpa.destroy(e);
        out.* = Verdict.named(.failed, @errorName(err));
        return null;
    };
    const owns = ctx.stream.ctx == null;
    e.* = .{ .kind = kind, .tensors = w, .stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx }, .owns_stream = owns };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.tensors.deinit();
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.stream);
    gpa.free(e.result);
    gpa.destroy(e);
}

const Mono = struct { samples: []const f32, rate: u32 };

/// Arena-backed. Downmix before computing a new sampling grid.
fn downmix(a: std.mem.Allocator, bytes: []const u8) !Mono {
    const audio = try wav.decodeComplete(a, bytes);
    const n = audio.pcm.len / audio.channels;
    if (n > config.max_seconds * audio.sample_rate or n * 16000 < 720 * audio.sample_rate) return error.InvalidDuration;
    const mono = audio.pcm[0..n];
    for (mono, 0..) |*v, i| {
        var sum: f64 = 0;
        for (audio.pcm[i * audio.channels ..][0..audio.channels]) |x| {
            if (!std.math.isFinite(x)) return error.BadWav;
            sum += x;
        }
        v.* = @floatCast(sum / @as(f64, @floatFromInt(audio.channels)));
    }
    return .{ .samples = mono, .rate = audio.sample_rate };
}

fn prepare(a: std.mem.Allocator, bytes: []const u8, progress: ?*const abi.Progress) ![]const f32 {
    const mono = try offload(downmix, .{ a, bytes });
    if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
    if (mono.rate == 16000) return mono.samples;
    return @import("resample.zig").mono16k(a, mono.samples, mono.rate, progress);
}

fn resultJson(a: std.mem.Allocator, kind: config.Kind, values: []const f32) ![]u8 {
    const count: usize = switch (kind) {
        .campplus => 192,
        .utmos => 1,
        .emotion2vec => config.labels.len,
    };
    if (values.len != count) return error.InvalidOutput;
    for (values) |v| if (!std.math.isFinite(v)) return error.InvalidOutput;
    switch (kind) {
        .campplus => return std.json.Stringify.valueAlloc(a, .{ .embedding = values }, .{}),
        .utmos => return std.json.Stringify.valueAlloc(a, .{ .mos = values[0] }, .{}),
        .emotion2vec => {
            var scores: std.json.ObjectMap = .empty;
            defer scores.deinit(a);
            for (config.labels, values) |name, v| try scores.put(a, name, .{ .float = v });
            return std.json.Stringify.valueAlloc(a, .{ .scores = std.json.Value{ .object = scores } }, .{});
        },
    }
}

fn run(e: *Engine, pcm: []const f32, progress: *const abi.Progress) ![]u8 {
    var g = ops.Graph.init(gpa, e.stream);
    defer g.deinit();
    const y = switch (e.kind) {
        .campplus => try campplus.embedWithProgress(&g, &e.tensors, pcm, .funasr, progress),
        .emotion2vec => try wav2vec.assess(&g, &e.tensors, pcm, .emotion, progress),
        .utmos => try wav2vec.assess(&g, &e.tensors, pcm, .quality, progress),
    };
    try ops.eval(y);
    const data = mlx.mlx_array_data_float32(y) orelse return error.InvalidOutput;
    return resultJson(gpa, e.kind, data[0..mlx.mlx_array_size(y)]);
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    gpa.free(e.result);
    e.result = &.{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    progress.report(progress.ctx, .of("prepare"), 0, 1);
    if (progress.boundary(progress.ctx)) return job.client_left;
    const body = offload(job.Body.parse, .{ a, req.body.slice() }) orelse return Verdict.refuse(.unsupported, "expected a JSON object");
    if (@import("../../sdk/media/assessment_request.zig").reject(body.parsed.value.object)) |why| return Verdict.named(.unsupported, why);
    const bytes = offload(job.base64Decode, .{ a, body.str("audio").? }) catch |err| return if (err == error.OutOfMemory) job.failure(err, "audio allocation failed") else Verdict.refuse(.unsupported, "invalid base64 'audio'");
    if (progress.boundary(progress.ctx)) return job.client_left;
    const pcm = prepare(a, bytes, progress) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.OutOfMemory => job.failure(err, "audio allocation failed"),
        error.InvalidDuration => Verdict.refuse(.unsupported, "assessment audio must be 45 ms to 30 s"),
        else => Verdict.refuse(.unsupported, "invalid WAV in 'audio' (expected 16/24-bit PCM or float32)"),
    };
    progress.report(progress.ctx, .of("assess"), 0, 1);
    if (progress.boundary(progress.ctx)) return job.client_left;
    e.result = run(e, pcm, progress) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.InvalidCampplusWeight, error.InvalidSpeechWeight, error.MissingCampplusWeight, error.MissingSpeechWeight => Verdict.refuse(.unsupported, "expected the FP32 speech-mlx format 1 weights for this assessment model"),
        else => job.failure(err, "audio assessment failed"),
    };
    if (job.latched()) |v| return v;
    progress.report(progress.ctx, .of("assess"), 1, 1);
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.result.len == 0) return Verdict.refuse(.failed, "no completed assessment");
    out.* = .of(e.result);
    return .ok;
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const Tiny = struct {
        t: sdk.tensors.Tensors,
        pub fn add(self: *@This(), name: []const u8, shape: []const i32) !void {
            var sh: [4]u64 = undefined;
            for (shape, 0..) |n, i| sh[i] = @intCast(n);
            try self.t.rand("{s}", .{name}, sh[0..shape.len], .F32, 0.2);
        }
    };
    var tiny = Tiny{ .t = sdk.tensors.Tensors.init(a, 113) };
    try campplus.fixturePack(&tiny, .funasr);
    var samples: [1600]f32 = undefined;
    for (&samples, 0..) |*s, i| s.* = 0.3 * @sin(0.15 * @as(f32, @floatFromInt(i)));
    const bytes = try wav.encodePcm16Mono(a, &samples, 16000);
    const encoder = std.base64.standard.Encoder;
    const audio = encoder.encode(try a.alloc(u8, encoder.calcSize(bytes.len)), bytes);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = "{\"format\":1,\"source\":{\"repo\":\"funasr/campplus\"}}" },
            .{ .name = "campplus.safetensors", .bytes = try tiny.t.bytes() },
        }),
        .body = try std.json.Stringify.valueAlloc(a, .{ .audio = audio }, .{}),
    };
}

// ── tests ──

const testing = std.testing;
const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

test "voice_assessment: CAM++ runs the tiny pack, refuses missing WAV and stops between dense blocks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    const output = try a.dupe(u8, (try pack.run(pack.fx.body)).ok);
    const record = try std.json.parseFromSliceLeaky(struct { embedding: [192]f32 }, a, output, .{});
    for (record.embedding) |v| try testing.expect(std.math.isFinite(v));
    try testing.expectEqualSlices(u8, output, (try pack.run(pack.fx.body)).ok);
    for ([_][]const u8{ "{}", "{\"audio\":\"#\"}", "{\"audio\":\"YQ==\"}" }) |bad|
        try testing.expectEqual(abi.Verdict.refuse(.unsupported, "").code, (try pack.run(bad)).refused.code);
    try pack.expectLeaves(pack.fx.body, &.{}, "assess", 2);
}

test "voice_assessment: stereo is averaged before resampling, and clips outside the duration bound are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var samples: [4800]f32 = undefined;
    for (&samples, 0..) |*s, i| s.* = if (i % 2 == 0) 0.75 else -0.25;
    const mono = try prepare(a, try wav.encodePcm16(a, &samples, 24000, 2), null);
    try testing.expectEqual(@as(usize, 1600), mono.len);
    try testing.expectApproxEqAbs(@as(f32, 0.25), mono[800], 0.001);
    try testing.expectError(error.InvalidDuration, prepare(a, try wav.encodePcm16Mono(a, samples[0..719], 16000), null));
    const too_long = try a.alloc(f32, config.max_seconds * 16000 + 1);
    @memset(too_long, 0);
    try testing.expectError(error.InvalidDuration, prepare(a, try wav.encodePcm16Mono(a, too_long, 16000), null));
}

test "voice_assessment: stereo downmix and conversion preserve phase across worker blocks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]u32{ 16000, 24000, 32000, 44100, 48000 }) |rate| {
        const stereo = try a.alloc(f32, 2 * (rate / 5));
        for (0..stereo.len / 2) |i| {
            const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rate));
            const tone: f32 = @floatCast(0.5 * @sin(2 * std.math.pi * 440 * t));
            stereo[2 * i] = tone;
            stereo[2 * i + 1] = if (i < rate / 10) -tone else 0;
        }
        const bytes = try wav.encodePcm16(a, stereo, rate, 2);
        try testing.expectError(error.BadWav, prepare(a, bytes[0 .. bytes.len - 4], null));
        const mono = try prepare(a, bytes, null);
        try testing.expectEqual(3200, mono.len);
        for (mono[100..1500]) |x| try testing.expectApproxEqAbs(@as(f32, 0), x, 1e-4);
        for (mono[1700..3100], 1700..) |x, i| {
            const expected = 0.25 * @sin(2 * std.math.pi * 440 * @as(f64, @floatFromInt(i)) / 16000);
            try testing.expectApproxEqAbs(expected, @as(f64, x), 1e-4);
        }
    }
}

test "voice_assessment: finite scores keep model order, invalid network output never serializes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const scores = try resultJson(a, .emotion2vec, &.{ 0, 0, 0, 0, 0.75, 0, 0, 0, 0.25 });
    const value = try std.json.parseFromSliceLeaky(std.json.Value, a, scores, .{});
    try testing.expectEqual(@as(f64, 0.75), value.object.get("scores").?.object.get("中立/neutral").?.float);
    try testing.expectError(error.InvalidOutput, resultJson(a, .utmos, &.{std.math.nan(f32)}));
}

test "voice_assessment: a missing or extra output is rejected before serialization" {
    const a = std.testing.allocator;
    try testing.expectError(error.InvalidOutput, resultJson(a, .campplus, &.{0}));
    try testing.expectError(error.InvalidOutput, resultJson(a, .utmos, &.{}));
    try testing.expectError(error.InvalidOutput, resultJson(a, .emotion2vec, &.{ 1, 2 }));
}

test "voice_assessment: cancellation before work and during preparation skips inference" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    try pack.expectLeaves(pack.fx.body, &.{}, "prepare", 0);
    const x = try a.alloc(f32, 24000);
    @memset(x, 0.5);
    const bytes = try wav.encodePcm16Mono(a, x, 24000);
    const encoder = std.base64.standard.Encoder;
    const audio = encoder.encode(try a.alloc(u8, encoder.calcSize(bytes.len)), bytes);
    const body = try std.json.Stringify.valueAlloc(a, .{ .audio = audio }, .{});
    try pack.expectLeaves(body, &.{}, "prepare", 4);
}

test "voice_assessment: real transformer and recurrent passes stop after evaluated work" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const root = std.mem.span(std.c.getenv("VOICE_ASSESSMENT_MODELS") orelse return error.SkipZigTest);
    const Client = struct {
        stage: []const u8,
        seen: bool = false,
        fn report(ctx: ?*anyopaque, name: abi.Str, _: u32, _: u32) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.seen = std.mem.eql(u8, self.stage, name.slice());
        }
        fn poll(ctx: ?*anyopaque) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return self.seen;
        }
    };
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var x: [48000]f32 = undefined;
    for (&x, 0..) |*s, i| s.* = 0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.15);
    for ([_]config.Kind{ .emotion2vec, .utmos }, [_][]const u8{ "emotion2vec_plus_large-mlx", "UTMOS22-strong-mlx" }) |kind, name| {
        const path = try std.fs.path.join(gpa, &.{ root, "zealerx", name });
        defer gpa.free(path);
        var e = Engine{ .kind = kind, .tensors = try weights.loadWeightsFile(gpa, path, kind.file()), .stream = stream, .owns_stream = false };
        defer e.tensors.deinit();
        for ([_][]const u8{ "transformer", "recurrent" }) |stage| {
            if (kind == .emotion2vec and std.mem.eql(u8, stage, "recurrent")) continue;
            var client = Client{ .stage = stage };
            const p = abi.Progress{ .ctx = &client, .report = Client.report, .boundary = Client.poll };
            try testing.expectError(error.Cancelled, run(&e, &x, &p));
            try testing.expect(client.seen);
        }
    }
}
