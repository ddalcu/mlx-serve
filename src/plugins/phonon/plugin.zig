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
    .pcm_tick = pcmTick,
    .encode = encode,
};
const a = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Engine = struct { model: Model, bytes: []u8 = &.{} };

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = a.create(Engine) catch {
        out.* = .refuse(.failed, "phonon: out of memory");
        return null;
    };
    e.* = .{ .model = Model.init(ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch |err| {
        a.destroy(e);
        out.* = job.failure(err, "phonon: model load failed");
        return null;
    } };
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
    var raw = false;
    var stream: Model.Stream = undefined;
    const v = begin(e, r, &stream, &raw);
    if (!v.isOk()) return v;
    defer stream.deinit();
    var output = Output{ .p = p, .raw = raw and p.size >= @sizeOf(abi.Progress) and p.pcm != null };
    defer output.samples.deinit(a);
    a.free(e.bytes);
    e.bytes = &.{};
    p.report(p.ctx, .{}, 0, 0);
    while (stream.tick(&e.model, &output) catch |err| return failure(err)) {}
    if (!output.raw) e.bytes = wav.encodePcm16Mono(a, output.samples.items, 24000) catch |err| return job.failure(err, "WAV encoding failed");
    return .ok;
}

fn begin(e: *Engine, r: *const abi.Request, stream: *Model.Stream, raw: ?*bool) Verdict {
    var b = job.Body.parse(a, r.body.slice()) orelse return .refuse(.unsupported, "invalid JSON");
    defer b.deinit();
    const text = b.str("input") orelse b.str("text") orelse return .refuse(.unsupported, "missing 'input'");
    if ((std.unicode.utf8CountCodepoints(text) catch 4097) > 4096) return .refuse(.unsupported, "invalid input or text longer than 4096 characters");
    if (b.get("ref_audio") != null or b.flag("warm_only")) return .refuse(.unsupported, "Phonon takes precomputed voice embeddings, not reference audio");
    if (b.str("language")) |lang| {
        for (e.model.cfg.languages) |supported| {
            if (std.ascii.eqlIgnoreCase(lang, supported)) break;
        } else return .refuse(.unsupported, "language not supported by this Phonon checkpoint");
    }
    if ((b.float("speed") orelse 1) != 1) return .refuse(.unsupported, "Phonon speaks at one speed: 'speed' must be 1");
    if (b.str("instructions")) |s| if (s.len != 0) return .refuse(.unsupported, "Phonon takes no 'instructions': pick a 'voice'");
    const temp: f32 = @floatCast(b.float("temperature") orelse 0.3);
    if (!(temp >= 0 and temp <= 2)) return .refuse(.unsupported, "invalid temperature");
    const fmt = b.str("response_format") orelse "wav";
    if (!std.mem.eql(u8, fmt, "wav") and !std.mem.eql(u8, fmt, "pcm")) return .refuse(.unsupported, "Phonon supports wav and pcm");
    if (raw) |out| out.* = b.flag("stream") and std.mem.eql(u8, fmt, "pcm");
    stream.init(&e.model, text, b.str("voice") orelse "default", temp, b.uint("seed") orelse 4242424242424242) catch |err| return failure(err);
    return .ok;
}

fn failure(err: anyerror) Verdict {
    return switch (err) {
        error.Cancelled => job.client_left,
        error.EmptyText => .refuse(.unsupported, "empty input"),
        error.InvalidVoice => .refuse(.unsupported, "unknown Phonon voice"),
        else => job.failure(err, "phonon: synthesis failed"),
    };
}

fn pcmTick(ptr: *anyopaque, r: *const abi.Request, p: *const abi.Progress, slot: *?*anyopaque) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    const stream: *Model.Stream = if (slot.*) |s| @ptrCast(@alignCast(s)) else blk: {
        const s = a.create(Model.Stream) catch return failure(error.OutOfMemory);
        const v = begin(e, r, s, null);
        if (!v.isOk()) {
            a.destroy(s);
            return v;
        }
        break :blk s;
    };
    slot.* = null;
    defer if (slot.* == null) {
        stream.deinit();
        a.destroy(stream);
    };
    var output = Output{ .p = p, .raw = true };
    if (stream.tick(&e.model, &output) catch |err| return failure(err)) slot.* = stream;
    return .ok;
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

test "phonon: interleaved PCM streams match serial voices, cancellation only releases its stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var pack = try MediaPack.open(alloc);
    defer pack.close();
    const Capture = struct {
        state: ?*anyopaque = null,
        frames: usize = 0,
        bytes: [3840 * 4]u8 = undefined,
        cancel: bool = false,
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return self.cancel;
        }
        fn emit(ctx: ?*anyopaque, data: abi.Str) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (self.frames >= 4 or data.len != 3840) return false;
            @memcpy(self.bytes[self.frames * 3840 ..][0..3840], data.slice());
            self.frames += 1;
            return true;
        }
        fn tick(self: *@This(), ptr: *anyopaque, body: []const u8) bool {
            return table.pcm_tick.?(ptr, &.{ .body = .of(body) }, &.{ .ctx = self, .boundary = boundary, .report = report, .pcm = emit }, &self.state).isOk();
        }
    };
    const bodies = [_][]const u8{ "{\"input\":\"hello\",\"voice\":\"amy\"}", "{\"input\":\"hello\",\"voice\":\"ben\",\"seed\":3}" };
    var expected: [2][]const u8 = undefined;
    for (bodies, &expected) |body, *bytes| bytes.* = try alloc.dupe(u8, (try pack.run(body)).ok[44..]);
    var streams = [_]Capture{ .{}, .{} };
    var dropped: Capture = .{};
    try std.testing.expect(dropped.tick(pack.engine, bodies[0]));
    dropped.cancel = true;
    for (1..5) |n| {
        for (&streams, bodies) |*s, body| {
            try std.testing.expect(s.tick(pack.engine, body));
            try std.testing.expectEqual(n, s.frames);
            try std.testing.expectEqual(n < 4, s.state != null);
        }
        if (n == 1) {
            try std.testing.expect(!dropped.tick(pack.engine, bodies[0]));
            try std.testing.expect(dropped.state == null);
        }
    }
    for (&streams, expected) |*s, bytes| try std.testing.expectEqualSlices(u8, bytes, &s.bytes);
}
