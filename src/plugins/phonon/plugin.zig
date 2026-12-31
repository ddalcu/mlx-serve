//! Phonon on /v1/audio/speech, including raw streamed PCM and SSE with audio events.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const wav = @import("../../sdk/media/wav.zig");
const Model = @import("model.zig").Model;
pub const config = @import("config.zig");
pub const plugin = config.plugin;
pub const table = abi.MediaTable{
    .name = .of(plugin.name),
    .claims = config.claims,
    .required_file = .of(config.required_file),
    .modality = config.modality,
    .caps = config.caps,
    .bill_load = config.billLoad,
    .bill_request = config.billRequest,
    .load = load,
    .unload = unload,
    .step = step,
    .encode = encode,
    .beside = beside,
    .speech_info = config.speechInfo,
};
const a = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Engine = struct { model: Model, bytes: []u8 = &.{} };

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = a.create(Engine) catch {
        out.* = .refuse(.failed, "phonon: out of memory");
        return null;
    };
    e.bytes = &.{};
    e.model.init(ctx.model_dir.slice()) catch |err| {
        a.destroy(e);
        out.* = job.failureBeside(err, "phonon: model load failed");
        return null;
    };
    return e;
}
fn unload(ptr: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    e.model.deinit();
    a.free(e.bytes);
    a.destroy(e);
}
const Output = struct {
    p: *const abi.Progress,
    raw: bool,
    samples: std.ArrayList(f32) = .empty,
    pub fn cancelled(o: *Output) bool {
        return o.p.boundary(o.p.ctx);
    }
    pub fn send(o: *Output, s: []const f32) !void {
        if (o.p.size >= @sizeOf(abi.Progress)) if (o.p.pcm) |emit| {
            var buf: [1920 * 2]u8 = undefined;
            wav.writePcm16(&buf, s);
            if (!emit(o.p.ctx, .of(&buf))) return error.Cancelled;
        };
        if (!o.raw) try o.samples.appendSlice(a, s);
    }
};
fn step(ptr: *anyopaque, r: *const abi.Request, p: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    a.free(e.bytes);
    e.bytes = &.{};
    return speak(&e.model, r, p, &e.bytes);
}
fn beside(ptr: *anyopaque, r: *const abi.Request, p: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
    const e: *const Engine = @ptrCast(@alignCast(ptr));
    var bytes: []u8 = &.{};
    defer a.free(bytes);
    const v = speak(&e.model, r, p, &bytes);
    finish(ctx, v, .of(bytes));
    return true;
}

/// One utterance; `out` stays empty when its samples went out as raw PCM.
fn speak(m: *const Model, r: *const abi.Request, p: *const abi.Progress, out: *[]u8) Verdict {
    var raw = false;
    var stream: Model.Stream = undefined;
    const v = begin(m, r, &stream, &raw);
    if (!v.isOk()) return v;
    defer stream.deinit();
    var output = Output{ .p = p, .raw = raw and p.size >= @sizeOf(abi.Progress) and p.pcm != null };
    defer output.samples.deinit(a);
    p.report(p.ctx, .{}, 0, 0);
    while (stream.tick(m, &output) catch |err| return failure(err)) {}
    if (!output.raw) out.* = wav.encodePcm16Mono(a, output.samples.items, 24000) catch |err| return job.failureBeside(err, "WAV encoding failed");
    return .ok;
}

fn begin(m: *const Model, r: *const abi.Request, stream: *Model.Stream, raw: *bool) Verdict {
    var b = job.Body.parse(a, r.body.slice()) orelse return .refuse(.unsupported, "invalid JSON");
    defer b.deinit();
    const text = b.str("input") orelse b.str("text") orelse return .refuse(.unsupported, "missing 'input'");
    if ((std.unicode.utf8CountCodepoints(text) catch 4097) > 4096) return .refuse(.unsupported, "invalid input or text longer than 4096 characters");
    if (b.get("ref_audio") != null or b.flag("warm_only")) return .refuse(.unsupported, "Phonon takes precomputed voice embeddings, not reference audio");
    if (b.str("language")) |lang| {
        for (m.cfg.languages) |supported| {
            if (std.ascii.eqlIgnoreCase(lang, supported)) break;
        } else return .refuse(.unsupported, "language not supported by this Phonon checkpoint");
    }
    if ((b.float("speed") orelse 1) != 1) return .refuse(.unsupported, "Phonon speaks at one speed: 'speed' must be 1");
    if (b.str("instructions")) |s| if (s.len != 0) return .refuse(.unsupported, "Phonon takes no 'instructions': pick a 'voice'");
    const temp: f32 = @floatCast(b.float("temperature") orelse 0.3);
    if (!(temp >= 0 and temp <= 2)) return .refuse(.unsupported, "invalid temperature");
    const fmt = b.str("response_format") orelse "wav";
    if (!std.mem.eql(u8, fmt, "wav") and !std.mem.eql(u8, fmt, "pcm")) return .refuse(.unsupported, "Phonon supports wav and pcm");
    raw.* = b.flag("stream") and std.mem.eql(u8, fmt, "pcm");
    stream.init(m, text, b.str("voice") orelse "default", temp, b.uint("seed") orelse 4242424242424242) catch |err| return failure(err);
    return .ok;
}

fn failure(err: anyerror) Verdict {
    return switch (err) {
        error.Cancelled => job.client_left,
        error.EmptyText => .refuse(.unsupported, "empty input"),
        error.InvalidVoice => .refuse(.unsupported, "unknown Phonon voice"),
        else => job.failureBeside(err, "phonon: synthesis failed"),
    };
}

fn encode(ptr: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    if (e.bytes.len == 0) return .refuse(.failed, "no buffered audio");
    out.* = .of(e.bytes);
    return .ok;
}

pub fn conformanceFixture(alloc: std.mem.Allocator) !sdk.fixture.Fixture {
    var t = sdk.tensors.Tensors.init(alloc, 41);
    inline for (.{ "flow_lm.transformer.layers.0.", "mimi.decoder_transformer.transformer.layers.0." }) |prefix| {
        inline for (.{ "norm1", "norm2" }) |n| {
            try t.fill(prefix ++ n ++ ".weight", .{}, &.{16}, .F32, 1);
            try t.fill(prefix ++ n ++ ".bias", .{}, &.{16}, .F32, 0);
        }
        const rows = if (prefix[0] == 'f') 32 else 48;
        try t.rand(prefix ++ "self_attn.in_proj.weight", .{}, &.{ rows, 16 }, .F32, 0.2);
        try t.rand(prefix ++ "self_attn.out_proj.weight", .{}, &.{ 16, 16 }, .F32, 0.2);
        try t.rand(prefix ++ "linear1.weight", .{}, &.{ 32, 16 }, .F32, 0.2);
        try t.rand(prefix ++ "linear2.weight", .{}, &.{ 16, 32 }, .F32, 0.2);
    }
    for (1..3) |i| try t.fill("mimi.decoder_transformer.transformer.layers.0.layer_scale_{d}.scale", .{i}, &.{16}, .F32, 0.1);
    try t.rand("flow_lm.condition_provider.conditioners.voice_name.embed.weight", .{}, &.{ 3, 16 }, .F32, 0.3);
    try t.rand("flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight", .{}, &.{ 3, 16 }, .F32, 0.2);
    inline for (.{ "bos_emb", "emb_mean", "emb_std" }) |s| try t.rand("flow_lm." ++ s, .{}, &.{4}, .F32, 0.3);
    try t.rand("flow_lm.input_linear.weight", .{}, &.{ 16, 4 }, .F32, 0.2);
    try t.fill("flow_lm.out_norm.weight", .{}, &.{16}, .F32, 1);
    try t.fill("flow_lm.out_norm.bias", .{}, &.{16}, .F32, 0);
    try t.fill("flow_lm.out_eos.weight", .{}, &.{ 1, 16 }, .F32, 0);
    try t.fill("flow_lm.out_eos.bias", .{}, &.{1}, .F32, 10);
    inline for (.{ "input_proj", "cond_embed", "final_layer.adaLN_modulation.1", "final_layer.linear" }, .{ 16, 16, 32, 4 }, .{ 4, 16, 16, 16 }) |part, o, i| {
        try t.rand("flow_lm.flow_net." ++ part ++ ".weight", .{}, &.{ o, i }, .F32, 0.1);
        try t.rand("flow_lm.flow_net." ++ part ++ ".bias", .{}, &.{o}, .F32, 0.01);
    }
    try t.rand("mimi.quantizer.output_proj.weight", .{}, &.{ 16, 4, 1 }, .F32, 0.1);
    try t.rand("mimi.upsample.convtr.convtr.weight", .{}, &.{ 16, 1, 32 }, .F32, 0.1);
    inline for (.{ "0.conv", "2.convtr", "3.block.1.conv", "3.block.3.conv", "5.conv" }, .{ 16, 16, 4, 8, 1 }, .{ 16, 8, 8, 4, 8 }, .{ 7, 240, 3, 1, 3 }) |part, o, i, k| {
        try t.rand("mimi.decoder.model." ++ part ++ ".weight", .{}, &.{ o, i, k }, .F32, 0.1);
        try t.rand("mimi.decoder.model." ++ part ++ ".bias", .{}, &.{if (k == 240) i else o}, .F32, 0.01);
    }
    return .{ .files = try alloc.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"gradium_phonon_tts","languages":["en"],"flow_lm":{"d_model":16,"num_layers":1,"num_heads":2,"num_kv_heads":1,"n_bins":3,"ldim":4,"flow_type":"drifting","flow_depth":0},
        \\ "conditioners":[{"name":"voice_name","lut":{"possible_values":["amy","ben"],"default_value":""}}],
        \\ "mimi":{"ratios":[120],"dimension":16,"transformer_num_layers":1,"transformer_num_heads":1,"transformer_context":250,"sample_rate":24000,"frame_rate":12.5}}
        },
        .{ .name = "tokenizer.json", .bytes =
        \\{"model":{"type":"Unigram","vocab":[["▁",-1],["Hello",-2],[".",-1]]}}
        },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }), .body = "{\"input\":\"hello\"}" };
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());
test "phonon: the tiny decoder produces four frames through EOS and resets" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var pack = try MediaPack.open(alloc);
    defer pack.close();
    const input = "{\"input\":\"hello\",\"temperature\":0}";
    const first = try alloc.dupe(u8, (try pack.run(input)).ok);
    try std.testing.expectEqual(@as(usize, 44 + 4 * 3840), first.len);
    try std.testing.expectEqualSlices(u8, first, (try pack.run(input)).ok);
    const other = (try pack.run("{\"input\":\"hello\",\"temperature\":0,\"voice\":\"ben\"}")).ok;
    try std.testing.expect(!std.mem.eql(u8, first, other));
    try std.testing.expect((try pack.run("{\"input\":\"hello\",\"voice\":\"missing\"}")) == .refused);
    try std.testing.expect((try pack.run("{\"input\":\"hi\",\"language\":\"de\"}")) == .refused);
    try std.testing.expect((try pack.run("{\"input\":\"hi\",\"speed\":1.5}")) == .refused);
    try std.testing.expect((try pack.run("{\"input\":\"hi\",\"instructions\":\"whisper\"}")) == .refused);
}

test "phonon: speakers on their own threads match serial speech, and one who leaves stops alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var pack = try MediaPack.open(alloc);
    defer pack.close();
    const Speaker = struct {
        engine: *anyopaque,
        body: []const u8,
        leaves: bool = false,
        bytes: [3840 * 4]u8 = undefined,
        len: usize = 0,
        finished: usize = 0,
        verdict: Verdict = .{},
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return self.leaves and self.len > 0;
        }
        fn emit(ctx: ?*anyopaque, data: abi.Str) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (self.len + data.len > self.bytes.len) return false;
            @memcpy(self.bytes[self.len..][0..data.len], data.slice());
            self.len += data.len;
            return true;
        }
        fn finish(ctx: *anyopaque, v: Verdict, wave: abi.Str) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.finished += 1;
            self.verdict = v;
            if (wave.len != 0) self.len = 0;
        }
        fn run(self: *@This()) void {
            _ = table.beside.?(self.engine, &.{ .body = .of(self.body) }, &.{ .ctx = self, .boundary = boundary, .report = report, .pcm = emit }, self, finish);
        }
    };
    const bodies = [_][]const u8{
        "{\"input\":\"hello\",\"voice\":\"amy\",\"stream\":true,\"response_format\":\"pcm\"}",
        "{\"input\":\"hello\",\"voice\":\"ben\",\"seed\":3,\"stream\":true,\"response_format\":\"pcm\"}",
    };
    var expected: [2][]const u8 = undefined;
    for (bodies, &expected) |body, *bytes| bytes.* = try alloc.dupe(u8, (try pack.run(try std.mem.replaceOwned(u8, alloc, body, ",\"stream\":true,\"response_format\":\"pcm\"", ""))).ok[44..]);
    var speakers: [8]Speaker = undefined;
    var threads: [8]std.Thread = undefined;
    for (&speakers, 0..) |*s, i| s.* = .{ .engine = pack.engine, .body = bodies[i % 2], .leaves = i == 5 };
    for (&threads, &speakers) |*t, *s| t.* = try std.Thread.spawn(.{}, Speaker.run, .{s});
    for (threads) |t| t.join();
    for (&speakers, 0..) |*s, i| {
        try std.testing.expectEqual(1, s.finished);
        try std.testing.expectEqual(i != 5, s.verdict.isOk());
        try std.testing.expectEqualSlices(u8, expected[i % 2][0..if (i == 5) 3840 else 3840 * 4], s.bytes[0..s.len]);
    }
}

test "phonon: a failure is its own, whatever MLX error another job latched" {
    const mlx = @import("../../mlx/ffi.zig");
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory. at array.cpp:352");
    defer _ = mlx.takeError(&stale);
    try std.testing.expectEqual(Verdict.Code.failed, failure(error.Unexpected).code);
    try std.testing.expectEqual(Verdict.Code.busy, failure(error.OutOfMemory).code);
}

test "phonon: speech matches the reference on the tiny pack, with and without a full attention window" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // Every 487th sample from 500, recorded from the MLX model that `ptts` was compared with.
    const cases = [_]struct { context: []const u8, temperature: []const u8, want: [15]i16 }{
        .{ .context = "250", .temperature = "0", .want = .{ 141, -755, -558, 164, -675, -836, -1136, -918, 155, 1188, -407, -389, -1854, -123, 17 } },
        .{ .context = "250", .temperature = "0.3", .want = .{ 367, -250, -75, 337, -400, -593, -924, -889, 254, 1196, -356, -412, -1737, 145, 105 } },
        .{ .context = "20", .temperature = "0", .want = .{ 141, -755, -558, 164, -674, -902, -1167, -1015, -182, 645, -470, -101, -1524, -6, 49 } },
        .{ .context = "20", .temperature = "0.3", .want = .{ 367, -250, -75, 337, -428, -639, -985, -872, 0, 1099, -519, -333, -1597, 366, 715 } },
    };
    for (cases) |c| {
        var fx = try conformanceFixture(alloc);
        const files = try alloc.dupe(sdk.fixture.File, fx.files);
        files[0].bytes = try std.mem.replaceOwned(u8, alloc, files[0].bytes, "_context\":250", try std.fmt.allocPrint(alloc, "_context\":{s}", .{c.context}));
        fx.files = files;
        var pack = try MediaPack.openFixture(alloc, fx);
        defer pack.close();
        const out = (try pack.run(try std.fmt.allocPrint(alloc, "{{\"input\":\"hello\",\"temperature\":{s}}}", .{c.temperature}))).ok;
        for (c.want, 0..) |want, i| try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(want)), @as(f32, @floatFromInt(std.mem.readInt(i16, out[44 + 2 * (500 + 487 * i) ..][0..2], .little))), 2);
    }
}
