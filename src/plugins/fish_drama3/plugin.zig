//! Native Fish Audio Drama 3 speech, following mlx-audio fish_drama3.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const mlx = @import("../../mlx/ffi.zig");
const job = @import("../../sdk/media/job.zig");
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

fn reference(temp: Allocator, ref: Reference) ![]f32 {
    if (ref.text.len > 4096) return error.TranscriptTooLong;
    if (ref.audio.len == 0) return error.InvalidReferences;
    try prompt.validate(ref.text);
    const bytes = job.base64Decode(temp, ref.audio) catch return error.InvalidAudio;
    const clip = wav.decode(temp, bytes) catch return error.InvalidAudio;
    const n = clip.pcm.len / clip.channels;
    if (n == 0 or n > 30 * clip.sample_rate or clip.pcm.len % clip.channels != 0) return error.InvalidAudio;
    const mono = try temp.alloc(f32, n);
    for (mono, 0..) |*y, i| {
        var sum: f32 = 0;
        for (clip.pcm[i * clip.channels ..][0..clip.channels]) |v| sum += v;
        if (!std.math.isFinite(sum)) return error.InvalidAudio;
        y.* = sum / @as(f32, @floatFromInt(clip.channels));
    }
    return wav.resampleSinc(temp, mono, clip.sample_rate, 44100);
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
    var voices: [16]prompt.Turn = undefined;
    var clips: [16][]f32 = undefined;
    var total: usize = 0;
    for (refs, 0..) |ref, i| {
        clips[i] = try reference(temp, ref);
        total += clips[i].len;
        if (total > 120 * 44100) return error.InvalidAudio;
    }
    for (refs, 0..) |ref, i| voices[i] = .{ .text = ref.text, .codes = try e.dac.encode(temp, clips[i], p) };
    var sink = Output{ .p = p, .dac = &e.dac, .raw = std.mem.eql(u8, r.response_format, "pcm") };
    defer sink.stream.deinit();
    defer sink.samples.deinit(a);
    var history: [2]prompt.Turn = undefined;
    var turns: usize = 0;
    var rng = model.Sampler{ .seed = r.seed, .temperature = r.temperature, .top_p = r.top_p, .top_k = r.top_k };
    for (chunks, 0..) |chunk, i| {
        var pool = std.heap.ArenaAllocator.init(a);
        defer pool.deinit();
        const built = try prompt.build(pool.allocator(), &e.tok, voices[0..refs.len], history[0..turns], chunk);
        if (built.frames.len > 16384) return error.PromptTooLong;
        if (i == 0) p.report(p.ctx, .{}, 0, 0);
        const codes = try e.lm.generate(temp, built, &rng, r.max_frames, &sink);
        if (codes.len > 0) {
            history[@min(turns, 1)] = .{ .text = chunk, .codes = codes };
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
    const r = std.json.parseFromSliceLeaky(Request, temp, req.body.slice(), .{}) catch return .refuse(.unsupported, "fish_drama3: unknown field or invalid field type");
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
    try std.testing.expectError(error.TranscriptTooLong, reference(std.testing.allocator, .{ .audio = "bad", .text = &text }));
}
