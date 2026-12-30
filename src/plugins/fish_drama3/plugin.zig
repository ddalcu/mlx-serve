//! Native Fish Audio Drama 3 speech, following mlx-audio fish_drama3.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const mlx = @import("../../mlx/ffi.zig");
const job = @import("../../sdk/media/job.zig");
const media_progress = @import("../../sdk/media/progress.zig");
const wav = @import("../../sdk/media/wav.zig");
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
};
const codec = @import("codec.zig");
const prompt = @import("prompt.zig");
const model = @import("model.zig");
const tokenizer = @import("../../sdk/tokenizer/tokenizer.zig");
const log = @import("../../sdk/util/log.zig");
const a = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Text = []const u8;
const Allocator = std.mem.Allocator;

const Engine = struct {
    tok: tokenizer.Tokenizer,
    lm: model.Model,
    dac: codec.Codec,
    bytes: []u8 = &.{},

    fn init(ctx: *const abi.LoadCtx) !Engine {
        const io = std.Io.Threaded.global_single_threaded.io();
        const dir = ctx.model_dir.slice();
        var pool = std.heap.ArenaAllocator.init(a);
        defer pool.deinit();
        const temp = pool.allocator();
        var why: Verdict = .{};
        const json = ctx.dir.readFile("config.json", try temp.alloc(u8, 1 << 20), &why) orelse return error.MissingConfig;
        const c = try config.Config.parse(temp, json);
        var tok = try tokenizer.loadTokenizerAny(io, a, dir);
        errdefer tok.deinit();
        try prompt.checkTokenizer(&tok, c.semantic_start_token_id, c.semantic_end_token_id, c.eos_token_id);
        var lm = try model.Model.init(io, a, dir, .{ .ctx = ctx.stream.ctx }, c);
        errdefer lm.deinit();
        const dac = try codec.Codec.init(io, a, dir, .{ .ctx = ctx.stream.ctx });
        return .{ .tok = tok, .lm = lm, .dac = dac };
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const e = a.create(Engine) catch {
        out.* = .refuse(.failed, "fish_drama3: out of memory");
        return null;
    };
    e.* = Engine.init(ctx) catch |err| {
        log.err("[fish_drama3] load: {s}\n", .{@errorName(err)});
        a.destroy(e);
        out.* = switch (err) {
            error.InvalidDramaConfig, error.InvalidDramaWeight, error.InvalidDramaQuant, error.TokenizerMismatch => .refuse(.unsupported, "fish_drama3: unsupported layout, use an mlx-audio BF16 or affine Drama 3 pack"),
            else => job.failure(err, "fish_drama3: cannot load the tokenizer, model or codec"),
        };
        return null;
    };
    return e;
}

fn unload(ptr: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    e.tok.deinit();
    e.lm.deinit();
    e.dac.deinit();
    a.free(e.bytes);
    a.destroy(e);
}

const Reference = struct { audio: Text, text: Text };
const Request = struct {
    model: ?Text = null,
    input: ?Text = null,
    text: ?Text = null,
    voice: Text = "default",
    response_format: Text = "wav",
    stream: bool = false,
    speed: f32 = 1,
    seed: u64 = 0,
    temperature: f32 = 1,
    top_k: i32 = 4097,
    top_p: f32 = 0.9,
    max_frames: usize = 1024,
    ref_audio: ?Text = null,
    ref_text: ?Text = null,
    references: []const Reference = &.{},

    // Typed decoding coerces byte arrays to strings and quoted numbers to integers.
    fn parse(temp: Allocator, bytes: Text) !Request {
        const root = try std.json.parseFromSliceLeaky(std.json.Value, temp, bytes, .{ .parse_numbers = false });
        if (root != .object) return error.UnexpectedToken;
        const fields = @typeInfo(Request).@"struct";
        inline for (fields.field_names, fields.field_types) |name, T| {
            if (root.object.get(name)) |value| {
                const valid = switch (T) {
                    Text, ?Text => value == .string,
                    bool => value == .bool,
                    f32 => value == .number_string,
                    u64, usize, i32 => value == .number_string and std.json.isNumberFormattedLikeAnInteger(value.number_string),
                    []const Reference => blk: {
                        if (value != .array) return error.UnexpectedToken;
                        for (value.array.items) |item| {
                            if (item != .object) return error.UnexpectedToken;
                            for (item.object.values()) |field| if (field != .string) return error.UnexpectedToken;
                        }
                        break :blk true;
                    },
                    else => @compileError("unhandled Drama request field"),
                };
                if (!valid) return error.UnexpectedToken;
            }
        }
        return std.json.parseFromValueLeaky(Request, temp, root, .{});
    }

    fn validate(r: Request) !void {
        if (r.input != null and r.text != null) return error.DuplicateInput;
        const input = r.input orelse r.text orelse return error.EmptyText;
        if (input.len > 50000) return error.InputTooLong;
        try prompt.validate(input);
        if (r.voice.len != 0 and !std.mem.eql(u8, r.voice, "default")) return error.InvalidVoice;
        if (r.speed != 1) return error.InvalidSpeed;
        if (!std.mem.eql(u8, r.response_format, "wav") and !std.mem.eql(u8, r.response_format, "pcm")) return error.InvalidFormat;
        if (r.max_frames < 1 or r.max_frames > 1024) return error.InvalidFrameLimit;
        if (!(r.temperature >= 0 and r.temperature <= 2 and r.top_p > 0 and r.top_p <= 1 and r.top_k > 0 and r.top_k <= 4097)) return error.InvalidSampling;
        if (r.references.len > 16 or (r.ref_audio != null) != (r.ref_text != null) or (r.ref_audio != null and r.references.len > 0)) return error.InvalidReferences;
    }
};

fn poll(p: ?*const abi.Progress) !void {
    if (p) |cb| if (cb.boundary(cb.ctx)) return error.Cancelled;
}

fn downmix(clip: wav.Decoded) ![]const f32 {
    const mono = clip.pcm[0 .. clip.pcm.len / clip.channels];
    for (mono, 0..) |*y, i| {
        var sum: f32 = 0;
        for (clip.pcm[i * clip.channels ..][0..clip.channels]) |v| sum += v;
        if (!std.math.isFinite(sum)) return error.InvalidAudio;
        y.* = sum / @as(f32, @floatFromInt(clip.channels));
    }
    return mono;
}

// Align each block to a whole filter period. The widest supported 384 kHz input needs 53 taps on either side.
fn resample(temp: Allocator, mono: []const f32, rate: u32, p: ?*const abi.Progress) ![]f32 {
    const period = rate / std.math.gcd(rate, 44100);
    const overlap = ((64 + period - 1) / period) * period;
    const out = try temp.alloc(f32, (mono.len * 44100 + rate - 1) / rate);
    errdefer temp.free(out);
    var start: usize = 0;
    while (start < mono.len) : (start += rate) {
        const from = start -| overlap;
        const to = @min(start + rate + overlap, mono.len);
        const block = try media_progress.offload(wav.resampleSinc, .{ a, mono[from..to], rate, 44100 });
        defer a.free(block);
        const skip = (start - from) * 44100 / rate;
        const at = start / rate * 44100;
        const n = @min(44100, out.len - at);
        @memcpy(out[at..][0..n], block[skip..][0..n]);
        try poll(p);
    }
    return out;
}

fn reference(temp: Allocator, ref: Reference, remaining: usize, p: ?*const abi.Progress) ![]f32 {
    if (ref.text.len > 4096) return error.TranscriptTooLong;
    if (ref.audio.len == 0) return error.InvalidReferences;
    try prompt.validate(ref.text);
    const bytes = media_progress.offload(job.base64Decode, .{ a, ref.audio }) catch return error.InvalidAudio;
    defer a.free(bytes);
    try poll(p);
    const clip = media_progress.offload(wav.decodeComplete, .{ a, bytes }) catch return error.InvalidAudio;
    defer a.free(clip.pcm);
    try poll(p);
    const n = clip.pcm.len / clip.channels;
    if (n == 0 or n > 30 * clip.sample_rate or n * 44100 > remaining * clip.sample_rate) return error.InvalidAudio;
    const mono = try media_progress.offload(downmix, .{clip});
    try poll(p);
    return resample(temp, mono, clip.sample_rate, p);
}

const Output = struct {
    p: *const abi.Progress,
    dac: *codec.Codec,
    stream: codec.Stream = .{},
    samples: std.ArrayList(f32) = .empty,
    frames: u32 = 0,
    emitted: usize = 0,
    raw: bool = false,

    fn live(o: *Output) bool {
        return o.p.size >= @sizeOf(abi.Progress) and o.p.pcm != null;
    }
    pub fn interval(o: *Output) usize {
        return if (!o.live()) 32 else if (o.emitted == 0) 4 else 12;
    }
    pub fn progress(o: *Output) void {
        o.frames += 1;
        o.p.report(o.p.ctx, .of("speech"), o.frames, 0);
    }
    pub fn send(o: *Output, frames: []const [10]i32) !void {
        const samples = try o.stream.decode(o.dac, a, frames, o.p);
        defer a.free(samples);
        for (samples) |v| if (!std.math.isFinite(v)) return error.NonfiniteAudio;
        try o.samples.appendSlice(a, samples);
        if (o.live()) try o.emit(false);
    }

    // Anchor each sinc window to the 147:80 rate ratio, with overlap for both sides of the filter.
    fn emit(o: *Output, final: bool) !void {
        const base = (o.emitted / 80) -| 1;
        const pcm = try wav.resampleSinc(a, o.samples.items[base * 147 ..], 44100, 24000);
        defer a.free(pcm);
        const end = if (final) pcm.len else pcm.len -| 80;
        const chunk = pcm[o.emitted - base * 80 .. end];
        if (chunk.len == 0) return;
        const bytes = try a.alloc(u8, chunk.len * 2);
        defer a.free(bytes);
        wav.writePcm16(bytes, chunk);
        if (!o.p.pcm.?(o.p.ctx, .of(bytes))) return error.Cancelled;
        o.emitted += chunk.len;
        if (o.raw and !final) {
            const trim = (o.emitted / 80) -| 1;
            const keep = o.samples.items[trim * 147 ..];
            std.mem.copyForwards(f32, o.samples.items[0..keep.len], keep);
            o.samples.shrinkRetainingCapacity(keep.len);
            o.emitted -= trim * 80;
        }
    }
};

fn speak(e: *Engine, temp: Allocator, r: Request, p: *const abi.Progress) ![]u8 {
    try r.validate();
    const chunks = try prompt.split(temp, r.input orelse r.text.?);
    if (chunks.len == 0) return error.EmptyText;
    if (chunks.len > 256) return error.InputTooLong;
    const one = [_]Reference{.{ .audio = r.ref_audio orelse "", .text = r.ref_text orelse "" }};
    const refs = if (r.ref_audio != null) &one else r.references;
    if (refs.len != 0) for (chunks) |chunk| try prompt.requireContent(chunk);
    var voices: [16]prompt.Turn = undefined;
    var clips: [16][]f32 = undefined;
    var total: usize = 0;
    for (refs, 0..) |ref, i| {
        clips[i] = try reference(temp, ref, 120 * 44100 - total, p);
        total += clips[i].len;
    }
    for (refs, 0..) |ref, i| voices[i] = .{ .text = ref.text, .codes = try e.dac.encode(temp, clips[i], p) };
    var sink = Output{ .p = p, .dac = &e.dac, .raw = std.mem.eql(u8, r.response_format, "pcm") };
    defer sink.stream.deinit();
    defer sink.samples.deinit(a);
    const plan = try prompt.prepare(temp, &e.tok, voices[0..refs.len], chunks, r.max_frames, p);
    var history: [2]prompt.Completed = undefined;
    var turns: usize = 0;
    var prefix: model.Prefix = .{};
    defer prefix.deinit();
    var rng = model.Sampler{ .seed = r.seed, .temperature = r.temperature, .top_p = r.top_p, .top_k = r.top_k };
    for (0..chunks.len) |i| {
        var pool = std.heap.ArenaAllocator.init(a);
        defer pool.deinit();
        const built = try plan.assemble(pool.allocator(), history[0..turns], i);
        if (i == 0) p.report(p.ctx, .{}, 0, 0);
        const codes = try e.lm.generate(temp, built, &rng, r.max_frames, &sink, if (chunks.len > 1) &prefix else null);
        if (codes.len > 0) {
            history[@min(turns, 1)] = .{ .index = i, .codes = codes };
            turns = @min(turns + 1, 2);
        }
    }
    if (sink.samples.items.len == 0) return error.EmptyAudio;
    if (sink.live()) try sink.emit(true);
    if (sink.raw) {
        if (sink.live()) return &.{};
        const pcm = try wav.resampleSinc(a, sink.samples.items, 44100, 24000);
        defer a.free(pcm);
        return wav.encodePcm16Mono(a, pcm, 24000);
    }
    return wav.encodePcm16Mono(a, sink.samples.items, 44100);
}

fn step(ptr: *anyopaque, req: *const abi.Request, p: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    a.free(e.bytes);
    e.bytes = &.{};
    var pool = std.heap.ArenaAllocator.init(a);
    defer pool.deinit();
    const temp = pool.allocator();
    const r = media_progress.offload(Request.parse, .{ temp, req.body.slice() }) catch return .refuse(.unsupported, "fish_drama3: unknown field or invalid field type");
    e.bytes = speak(e, temp, r, p) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.InvalidVoice => .refuse(.unsupported, "voice must be default, use speaker tags or reference clips"),
        error.InvalidSpeed => .refuse(.unsupported, "speed must be 1"),
        error.InvalidFormat => .refuse(.unsupported, "response_format must be wav or pcm"),
        error.InvalidFrameLimit => .refuse(.unsupported, "max_frames must be 1 to 1024"),
        error.InvalidSampling => .refuse(.unsupported, "temperature must be 0 to 2, top_k 1 to 4097, top_p above 0 and at most 1"),
        error.TranscriptTooLong => .refuse(.unsupported, "reference transcript exceeds 4096 bytes"),
        error.InvalidReferences => .refuse(.unsupported, "pair ref_audio with ref_text or supply up to 16 references with audio and text"),
        error.InvalidAudio => .refuse(.unsupported, "ref_audio must be base64 WAV, up to 30 seconds each and 120 seconds total"),
        error.InvalidSpeaker => .refuse(.unsupported, "speaker number must be 0 to 15"),
        error.PromptTooLong => .refuse(.unsupported, "Drama 3 prompt exceeds 16384 rows, shorten references or input"),
        error.InputTooLong => .refuse(.unsupported, "input exceeds 50000 bytes or 256 chunks"),
        error.StructuralToken, error.EmptyText, error.InvalidUtf8, error.DuplicateInput => .refuse(.unsupported, "provide nonempty input or text and plain reference transcripts without control tokens"),
        else => blk: {
            log.err("[fish_drama3] synthesis: {s}\n", .{@errorName(err)});
            break :blk job.failure(err, "fish_drama3: speech generation failed");
        },
    };
    return .ok;
}

fn encode(ptr: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    if (e.bytes.len == 0) return .refuse(.failed, "no buffered audio");
    out.* = .of(e.bytes);
    return .ok;
}

pub const conformanceFixture = @import("fixture.zig").make;

test "fish_drama3 serves a mono WAV and refuses unpaired references" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const temp = pool.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(@This()).open(temp);
    defer pack.close();
    const reply = try pack.run("{\"input\":\"Hi\",\"max_frames\":1,\"seed\":1}");
    const audio = try wav.decode(temp, reply.ok);
    try std.testing.expectEqual(@as(u32, 44100), audio.sample_rate);
    try std.testing.expectEqual(@as(usize, 2048), audio.pcm.len);
    try std.testing.expectEqual(@as(u16, 1), audio.channels);
    try std.testing.expect((try pack.run("{\"input\":\"Hi\",\"ref_audio\":\"bad\"}")) == .refused);
    try pack.expectLeaves("{\"input\":\"Hi\",\"max_frames\":2}", &.{}, "speech", 0);
}

test "fish_drama3 names an oversized reference transcript before reading the clip" {
    const text: [4097]u8 = @splat(97);
    try std.testing.expectError(error.TranscriptTooLong, reference(std.testing.allocator, .{ .audio = "bad", .text = &text }, 120 * 44100, null));
}

test "fish_drama3 rejects JSON coercion and preserves every seed bit" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const temp = pool.allocator();
    const valid = try Request.parse(temp,
        \\{"input":"Hi","seed":18446744073709551615,"temperature":1.25,"stream":false,"references":[{"audio":"a","text":"t"}]}
    );
    try std.testing.expectEqual(std.math.maxInt(u64), valid.seed);
    try std.testing.expectEqualStrings("t", valid.references[0].text);
    for ([_]Text{
        \\{"input":[65]}
        ,
        \\{"response_format":[112,99,109],"stream":true}
        ,
        \\{"seed":"4"}
        ,
        \\{"top_p":"0.8"}
        ,
        \\{"max_frames":1.0}
        ,
        \\{"stream":"true"}
        ,
        \\{"references":[{"text":[65],"audio":"a"}]}
        ,
        \\{"references":[{"text":"t","audio":[65]}]}
        ,
    }) |body| try std.testing.expectError(error.UnexpectedToken, Request.parse(temp, body));
}

test "fish_drama3 reference resampling matches one pass across boundaries and polls before completion" {
    const Leave = struct {
        fn ignore(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn cancel(_: ?*anyopaque) callconv(.c) bool {
            return true;
        }
    };
    const temp = std.testing.allocator;
    const samples = try temp.alloc(f32, 96005);
    defer temp.free(samples);
    for (samples, 0..) |*sample, i| sample.* = @as(f32, @floatFromInt(i % 37)) / 37;
    const expected = try wav.resampleSinc(temp, samples, 48000, 44100);
    defer temp.free(expected);
    const converted = try resample(temp, samples, 48000, null);
    defer temp.free(converted);
    try std.testing.expectEqualSlices(f32, expected, converted);
    const p = abi.Progress{ .ctx = null, .report = Leave.ignore, .boundary = Leave.cancel };
    try std.testing.expectError(error.Cancelled, resample(temp, samples, 48000, &p));
}

test "fish_drama3 restoring a voice prefix leaves codes and random draws unchanged" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const Sink = struct {
        p: *const abi.Progress,
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
        pub fn interval(_: *@This()) usize {
            return 32;
        }
        pub fn progress(_: *@This()) void {}
        pub fn send(_: *@This(), _: []const [10]i32) !void {}
    };
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const temp = pool.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(@This()).open(temp);
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    var prefix: model.Prefix = .{};
    defer prefix.deinit();
    var sink: Sink = .{ .p = &.{ .ctx = null, .report = Sink.report, .boundary = Sink.boundary } };
    var cached: model.Sampler = .{ .seed = 1 };
    var cold = cached;
    const refs = [_]prompt.Turn{.{ .text = "Hi", .codes = &.{.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }} }};
    const plan = try prompt.prepare(temp, &e.tok, &refs, &.{ "Hello", "Goodbye" }, 2, null);
    for (0..2) |i| {
        const built = try plan.assemble(temp, &.{}, i);
        const baseline = try e.lm.generate(temp, built, &cold, 2, &sink, null);
        const reused = try e.lm.generate(temp, built, &cached, 2, &sink, &prefix);
        try std.testing.expect(prefix.base != null);
        try std.testing.expect(baseline.len != 0);
        try std.testing.expectEqualSlices([10]i32, baseline, reused);
        try std.testing.expectEqual(cold.seed, cached.seed);
    }
}
