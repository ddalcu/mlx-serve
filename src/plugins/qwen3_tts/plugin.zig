//! Qwen3-TTS on the media table: `/v1/audio/speech` from text, with zero-shot cloning on the `-Base` checkpoints from a
//! reference WAV (its voice) or the WAV and its transcript (its delivery too), and a `warm_only` that readies a clip.
//! The result is a 24 kHz mono WAV, or the warm-up's JSON.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const log = @import("../../sdk/util/log.zig");
const wav = @import("../../sdk/media/wav.zig");
const mlx = @import("../../mlx/ffi.zig");
const tts = @import("tts.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
    .speech_batch = speechBatch,
    .speech_join_bytes = joinBytes,
    .speech_info = config.speechInfo,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

/// Frames one request may generate (12.5 per second: ~164 s).
const max_frames = 2048;

const Engine = struct {
    synth: tts.Synthesizer,
    grouped: bool,
    batch: ?tts.TtsModel.VoiceBatch = null,
    /// The last job's result: a WAV, or the warm-up's JSON (static).
    out: []const u8 = &.{},
    owned: bool = false,

    fn setOut(e: *Engine, bytes: []const u8, owned: bool) void {
        if (e.owned) gpa.free(e.out);
        e.out = bytes;
        e.owned = owned;
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    var synth = tts.Synthesizer.load(io, gpa, .{ .ctx = ctx.stream.ctx }, ctx.model_dir.slice()) catch {
        out.* = Verdict.refuse(.failed, "qwen3_tts: the pack does not load");
        return null;
    };
    const e = gpa.create(Engine) catch {
        synth.deinit();
        out.* = Verdict.refuse(.failed, "qwen3_tts: out of memory");
        return null;
    };
    e.* = .{ .synth = synth, .grouped = synth.model.canGroup() };
    return e;
}

/// A speaker more in a batch: its talker KV (K and V, f32) at the frame cap, and its clip's encode.
fn joinBytes(ep: *const anyopaque, body: abi.Str) callconv(.c) u64 {
    const e: *const Engine = @ptrCast(@alignCast(ep));
    if (!e.grouped) return 0;
    const c = &e.synth.model.cfg;
    return @as(u64, 2 * @sizeOf(f32) * max_frames) * c.t_layers * c.t_kv * c.t_head_dim + config.clipPeak(body.slice());
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.setOut(&.{}, false);
    e.synth.deinit();
    gpa.destroy(e);
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

/// A text field is tokenized and prefilled in one pass: the cap the sibling speech plugins put on 'input'.
fn tooLong(comptime field: []const u8, text: []const u8) ?Verdict {
    if ((std.unicode.utf8CountCodepoints(text) catch text.len) <= 4096) return null;
    return bad("'" ++ field ++ "' is longer than 4096 characters");
}

const no_voices = "this model has no built-in voices: leave 'voice' out (a Base pack clones 'ref_audio', a VoiceDesign pack takes 'instructions')";
const unknown_voice = "'voice' must be one of this model's voices";
const no_instructions = "this model takes no 'instructions' (VoiceDesign and 1.7B CustomVoice checkpoints do)";
const needs_instructions = "a VoiceDesign model needs 'instructions' describing the voice";

const no_encoder = "this pack has no speech tokenizer encoder: leave 'ref_text' out to clone from 'ref_audio' alone";

/// Samples: 0.1 s, clear of the 5 mel frames the speaker encoder's widest reflect pad reads.
const min_clip = 2400;
/// The most a clone reads: its mel, speaker embedding and codes are each made whole, on the inference thread.
const max_clip_s = 30;

/// The voice to clone: samples (owned) and, when the request sends it, what they say.
const Clip = struct { samples: []f32, text: ?[]const u8 };

/// `ref_audio` (a base64 24 kHz mono PCM16 WAV; the app normalizes it) and its transcript `ref_text`. An absent or
/// empty field is not sent; a reference that cannot be used is refused, never answered in a different voice.
fn clipOf(e: *const Engine, b: *const job.Body) union(enum) { none, clip: Clip, bad: Verdict } {
    const text = optText(b, "ref_text") catch return .{ .bad = bad("'ref_text' must be a string") };
    if (text) |t| if (tooLong("ref_text", t)) |v| return .{ .bad = v };
    const b64 = b.str("ref_audio") orelse "";
    if (b64.len == 0) return if (text == null) .none else .{ .bad = bad("'ref_text' is what 'ref_audio' says: send both") };
    const bytes = job.base64Decode(gpa, b64) catch return .{ .bad = bad("ref_audio is not valid base64") };
    defer gpa.free(bytes);
    var samples = wav.decodePcm16Mono(gpa, bytes) catch return .{ .bad = bad("ref_audio is not a decodable WAV") };
    const most = max_clip_s * 24000;
    const why: ?Verdict = if (!e.synth.supportsCloning())
        bad("ref_audio requires a model with a speaker encoder")
    else if (samples.len < min_clip)
        bad("ref_audio is too short to hold a voice")
    else if (text != null and samples.len > most)
        bad(std.fmt.comptimePrint("ref_audio with 'ref_text' is longer than the {d} s limit", .{max_clip_s}))
    else if (text != null and !e.synth.codec.has_encoder)
        bad(no_encoder)
    else
        null;
    if (why) |v| {
        gpa.free(samples);
        return .{ .bad = v };
    }
    // A voice without a transcript is taken from the clip's start; a transcript says all of it, so that is never cut.
    if (samples.len > most) samples = gpa.realloc(samples, most) catch |err| {
        gpa.free(samples);
        return .{ .bad = job.failure(err, "out of memory reading ref_audio") };
    };
    return .{ .clip = .{ .samples = samples, .text = text } };
}

/// A string field; null when absent, null or empty.
fn optText(b: *const job.Body, key: []const u8) error{NotText}!?[]const u8 {
    return switch (b.get(key) orelse return null) {
        .null => null,
        .string => |s| if (s.len == 0) null else s,
        else => error.NotText,
    };
}

/// `language`: absent or `auto` (null) lets the model infer it from the text; otherwise a name the checkpoint declares.
fn languageOf(e: *const Engine, b: *const job.Body) error{UnsupportedLanguage}!?i32 {
    const v = b.get("language") orelse return null;
    if (v == .null) return null;
    if (v != .string) return error.UnsupportedLanguage;
    const name = v.string;
    if (std.ascii.eqlIgnoreCase(name, "auto")) return null;
    return e.synth.model.cfg.languageId(name) orelse error.UnsupportedLanguage;
}

/// `voice` (or `speaker`): a CustomVoice checkpoint's built-in voice, required there; elsewhere only absent, empty or
/// `default`, since no other pack has voices to pick.
fn voiceOf(cfg: *const tts.TtsConfig, b: *const job.Body) union(enum) { voice: ?*const tts.TtsConfig.Speaker, no_voices, unknown: []const u8 } {
    const v = b.get("voice") orelse b.get("speaker") orelse std.json.Value{ .null = {} };
    const name: []const u8 = switch (v) {
        .null => "",
        .string => |n| n,
        else => "?",
    };
    if (cfg.kind == .custom_voice) return if (cfg.speaker(name)) |sp| .{ .voice = sp } else .{ .unknown = name };
    return if (name.len == 0 or std.mem.eql(u8, name, "default")) .{ .voice = null } else .no_voices;
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    return prepare(@ptrCast(@alignCast(ep)), req, progress, null);
}

const Lane = tts.TtsModel.VoiceLane;

fn finishVoice(r: *const abi.SpeechJob, v: Verdict, result: abi.Str) void {
    if (r.state.*) |ptr| {
        const l: *Lane = @ptrCast(@alignCast(ptr));
        l.deinit(gpa);
        gpa.destroy(l);
        r.state.* = null;
    }
    r.finish(r.ctx, v, result);
}

/// One frame per caller. The host may refill vacant slots before the next
/// step. Offset, progress, cancellation and the frame limit belong to a voice.
fn speechBatch(ep: *anyopaque, group: abi.Span(abi.SpeechJob)) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const m = &e.synth.model;
    const requests = group.slice();
    if (e.batch == null) {
        e.batch = tts.TtsModel.VoiceBatch.init(m) catch |err| {
            for (requests) |*r| finishVoice(r, job.failure(err, "predictor setup failed"), .{});
            return;
        };
    }
    defer {
        for (requests) |*r| {
            if (r.state.* != null) break;
        } else {
            e.batch.?.deinit(gpa);
            e.batch = null;
        }
    }
    var lanes: [abi.max_speakers]*Lane = undefined;
    var owners: [abi.max_speakers]*const abi.SpeechJob = undefined;
    var n: usize = 0;
    var joined: usize = 0;
    for (requests) |*r| {
        const lane: *Lane = if (r.state.*) |p| @ptrCast(@alignCast(p)) else blk: {
            const l = gpa.create(Lane) catch {
                r.finish(r.ctx, .refuse(.busy, "out of memory"), .{});
                continue;
            };
            const v = prepare(e, r.request, &r.progress, l);
            if (!v.isOk()) {
                gpa.destroy(l);
                r.finish(r.ctx, v, .{});
                continue;
            }
            r.state.* = l;
            joined += 1;
            break :blk l;
        };
        const frame: u32 = @intCast(lane.frames.items.len + @as(usize, @intFromBool(lane.pending != null)));
        if (frame % 4 == 0) {
            const progress = job.progressOf(&r.progress);
            if (frame % 8 == 0) progress.emit("Generating audio", frame, 0);
            if (progress.boundary()) {
                log.info("[tts] grouped speaker cancelled at frame {d}\n", .{frame});
                finishVoice(r, job.client_left, .{});
                continue;
            }
        }
        lanes[n] = lane;
        owners[n] = r;
        n += 1;
    }
    if (n == 0) return;
    if (joined > 0 and n > 1) log.info("[tts] grouped {d} speakers ({d} joined)\n", .{ n, joined });
    _ = e.batch.?.step(m, lanes[0..n]) catch |err| {
        for (owners[0..n]) |r| finishVoice(r, job.failure(err, "speech prediction failed"), .{});
        return;
    };
    for (lanes[0..n], owners[0..n]) |l, r| {
        if (!l.done and l.frames.items.len + 1 < max_frames) continue;
        if (!l.done) l.accept(m) catch |err| {
            finishVoice(r, job.failure(err, "speech read failed"), .{});
            continue;
        };
        const progress = job.progressOf(&r.progress);
        if (progress.boundary()) {
            finishVoice(r, job.client_left, .{});
            continue;
        }
        progress.emit("Decoding audio", 0, 0);
        const out = e.synth.finishVoice(l) catch |err| {
            finishVoice(r, job.failure(err, "speech decode failed"), .{});
            continue;
        };
        defer gpa.free(out);
        finishVoice(r, .ok, .of(out));
    }
}

fn prepare(e: *Engine, req: *const abi.Request, progress: *const abi.Progress, lane: ?*tts.TtsModel.VoiceLane) Verdict {
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    if (body.flag("warm_only")) return if (lane == null) warm(e, &body) else bad("warm-up is a separate job");

    const text = body.str("input") orelse body.str("text") orelse return bad("missing 'input'");
    if (text.len == 0) return bad("empty 'input'");
    if (tooLong("input", text)) |v| return v;
    const clip: ?Clip = switch (clipOf(e, &body)) {
        .none => null,
        .clip => |c| c,
        .bad => |v| return v,
    };
    defer if (clip) |c| gpa.free(c.samples);
    const language = languageOf(e, &body) catch return bad("language is not one this model supports (auto, or a name in its codec_language_id)");
    const cfg = &e.synth.model.cfg;
    const speaker = switch (voiceOf(cfg, &body)) {
        .voice => |sp| sp,
        .no_voices => return bad(no_voices),
        .unknown => |name| {
            var names: [tts.TtsConfig.max_speakers * 26]u8 = undefined;
            var w = std.Io.Writer.fixed(&names);
            for (cfg.speakers[0..cfg.n_speakers], 0..) |*sp, i| w.print("{s}{s}", .{ if (i == 0) "" else ", ", sp.name[0..sp.len] }) catch break;
            return req.refuseFmt(.unsupported, unknown_voice, "'voice' must be one of this model's voices ({s}), got '{s}'", .{ w.buffered(), name });
        },
    };
    const instruct = optText(&body, "instructions") catch return bad("'instructions' must be a string");
    if (instruct) |s| if (tooLong("instructions", s)) |v| return v;
    if (instruct != null and !cfg.takesInstruct()) return bad(no_instructions);
    if (instruct == null and cfg.kind == .voice_design) return bad(needs_instructions);
    const voice: tts.Synthesizer.Request = .{
        .ref_audio = if (clip) |c| c.samples else null,
        .ref_text = if (clip) |c| c.text else null,
        .speaker = speaker,
        .instruct = instruct,
        .language = language,
        .seed = body.uint("seed") orelse 0,
    };
    if (lane) |l| {
        l.* = e.synth.startVoice(text, job.progressOf(progress), voice) catch |err| return job.failure(err, "voice setup failed");
        return .ok;
    }
    const out = e.synth.synthesizeWav(text, max_frames, job.progressOf(progress), voice) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        else => job.failure(err, "synthesis failed"),
    };
    e.setOut(out, true);
    return .ok;
}

const hit = "{\"warmed\":true,\"cache\":\"hit\"}";
const miss = "{\"warmed\":true,\"cache\":\"miss\"}";

/// Embeds and caches the clone voice without synthesizing (and its codes, with `ref_text`), so the first sentence in
/// it skips the encoders. Misuse is refused by name, never a silent no-op.
fn warm(e: *Engine, body: *const job.Body) Verdict {
    if (!e.synth.supportsCloning()) return bad("this model has no speaker encoder; nothing to warm");
    const clip = switch (clipOf(e, body)) {
        .none => return bad("warm_only requires ref_audio"),
        .clip => |c| c,
        .bad => |v| return v,
    };
    defer gpa.free(clip.samples);
    const was_cached = e.synth.warmSpeaker(clip.samples, clip.text != null) catch |err| return job.failure(err, "speaker embedding failed");
    e.setOut(if (was_cached) hit else miss, false);
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.out.len == 0) return Verdict.refuse(.failed, "qwen3_tts: no finished job to encode");
    out.* = .of(e.out);
    return .ok;
}

/// A tiny random Qwen3-TTS: one talker layer and one predictor layer at hidden 32, a byte-level tokenizer, and a
/// speech-tokenizer decoder at latent 16 / decoder 32 with the published upsampling (1920 samples a frame). The
/// codec head's bias makes EOS likely within a few frames, so a seeded job stays short.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return tinyPack(a, .{});
}

/// `speaker` adds the ECAPA encoder, `codes` the speech tokenizer's: a Base checkpoint has both.
fn tinyPack(a: std.mem.Allocator, with: struct { speaker: bool = false, codes: bool = false }) !sdk.fixture.Fixture {
    const T = sdk.tensors.Tensors;
    var t = T.init(a, 21);
    const h = 32; // talker = predictor hidden (no small_to_mtp projection)
    const th = 16; // text hidden
    const codec_vocab = 3072;
    try t.rand("talker.model.text_embedding.weight", .{}, &.{ 151936, th }, .BF16, 0.5);
    try t.rand("talker.model.codec_embedding.weight", .{}, &.{ codec_vocab, h }, .BF16, 0.5);
    try lin(&t, "talker.text_projection.linear_fc1", th, th, true);
    try lin(&t, "talker.text_projection.linear_fc2", h, th, true);
    try t.fill("talker.model.norm.weight", .{}, &.{h}, .BF16, 1);
    try t.rand("talker.codec_head.weight", .{}, &.{ codec_vocab, h }, .BF16, 0.02);
    var bias: [codec_vocab]f32 = @splat(0);
    bias[2150] = 2.5; // codec_eos
    try t.values("talker.codec_head.bias", .{}, &.{codec_vocab}, .BF16, &bias);
    try qwenLayer(&t, "talker.model.layers.0", h);
    try t.fill("talker.code_predictor.model.norm.weight", .{}, &.{h}, .BF16, 1);
    try qwenLayer(&t, "talker.code_predictor.model.layers.0", h);
    for (0..15) |i| {
        try t.rand("talker.code_predictor.model.codec_embedding.{d}.weight", .{i}, &.{ 2048, h }, .BF16, 0.5);
        try t.rand("talker.code_predictor.lm_head.{d}.weight", .{i}, &.{ 2048, h }, .BF16, 0.1);
    }

    // Speech tokenizer: latent 16, codebook 16 (RVQ dim 8), decoder 32 → 16 → 8 → 4 → 2.
    var c = T.init(a, 22);
    const lat = 16;
    const cbd = 16;
    const hd = 16; // pre-transformer hidden
    const dd = 32;
    inline for (.{ "rvq_first", "rvq_rest" }, .{ 1, 15 }) |q, n| {
        for (0..n) |i| {
            try c.rand("decoder.quantizer." ++ q ++ ".vq.layers.{d}._codebook.embedding_sum", .{i}, &.{ 2048, cbd / 2 }, .F32, 1);
            try c.fill("decoder.quantizer." ++ q ++ ".vq.layers.{d}._codebook.cluster_usage", .{i}, &.{2048}, .F32, 1);
        }
        try c.rand("decoder.quantizer." ++ q ++ ".output_proj.weight", .{}, &.{ cbd, cbd / 2, 1 }, .F32, 0.3);
    }
    try conv(&c, "decoder.pre_conv.conv", lat, cbd, 3);
    try lin(&c, "decoder.pre_transformer.input_proj", hd, lat, true);
    try lin(&c, "decoder.pre_transformer.output_proj", lat, hd, true);
    try c.fill("decoder.pre_transformer.norm.weight", .{}, &.{hd}, .F32, 1);
    {
        const p = "decoder.pre_transformer.layers.0.";
        try c.fill(p ++ "input_layernorm.weight", .{}, &.{hd}, .F32, 1);
        try c.fill(p ++ "post_attention_layernorm.weight", .{}, &.{hd}, .F32, 1);
        inline for (.{ "q", "k", "v" }) |n| try c.rand(p ++ "self_attn." ++ n ++ "_proj.weight", .{}, &.{ 16, hd }, .F32, 0.2);
        try c.rand(p ++ "self_attn.o_proj.weight", .{}, &.{ hd, 16 }, .F32, 0.2);
        try c.fill(p ++ "self_attn_layer_scale.scale", .{}, &.{hd}, .F32, 0.01);
        try c.fill(p ++ "mlp_layer_scale.scale", .{}, &.{hd}, .F32, 0.01);
        try c.rand(p ++ "mlp.gate_proj.weight", .{}, &.{ 32, hd }, .F32, 0.2);
        try c.rand(p ++ "mlp.up_proj.weight", .{}, &.{ 32, hd }, .F32, 0.2);
        try c.rand(p ++ "mlp.down_proj.weight", .{}, &.{ hd, 32 }, .F32, 0.2);
    }
    for (0..2) |i| {
        try c.rand("decoder.upsample.{d}.0.conv.weight", .{i}, &.{ lat, lat, 2 }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.0.conv.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.rand("decoder.upsample.{d}.1.dwconv.conv.weight", .{i}, &.{ lat, 1, 7 }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.dwconv.conv.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.fill("decoder.upsample.{d}.1.norm.weight", .{i}, &.{lat}, .F32, 1);
        try c.fill("decoder.upsample.{d}.1.norm.bias", .{i}, &.{lat}, .F32, 0);
        try c.rand("decoder.upsample.{d}.1.pwconv1.weight", .{i}, &.{ 4 * lat, lat }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.pwconv1.bias", .{i}, &.{4 * lat}, .F32, 0.1);
        try c.rand("decoder.upsample.{d}.1.pwconv2.weight", .{i}, &.{ lat, 4 * lat }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.pwconv2.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.fill("decoder.upsample.{d}.1.gamma", .{i}, &.{lat}, .F32, 0.1);
    }
    try conv(&c, "decoder.decoder.0.conv", dd, lat, 7);
    const rates = [_]u64{ 8, 5, 4, 3 };
    for (rates, 1..) |r, bi| {
        const in = @as(u64, dd) >> @intCast(bi - 1);
        const out = @as(u64, dd) >> @intCast(bi);
        try snake(&c, "decoder.decoder.{d}.block.0", .{bi}, in);
        try c.rand("decoder.decoder.{d}.block.1.conv.weight", .{bi}, &.{ in, out, 2 * r }, .F32, 0.2);
        try c.rand("decoder.decoder.{d}.block.1.conv.bias", .{bi}, &.{out}, .F32, 0.1);
        for (2..5) |u| {
            try snake(&c, "decoder.decoder.{d}.block.{d}.act1", .{ bi, u }, out);
            try c.rand("decoder.decoder.{d}.block.{d}.conv1.conv.weight", .{ bi, u }, &.{ out, out, 7 }, .F32, 0.2);
            try c.rand("decoder.decoder.{d}.block.{d}.conv1.conv.bias", .{ bi, u }, &.{out}, .F32, 0.1);
            try snake(&c, "decoder.decoder.{d}.block.{d}.act2", .{ bi, u }, out);
            try c.rand("decoder.decoder.{d}.block.{d}.conv2.conv.weight", .{ bi, u }, &.{ out, out, 1 }, .F32, 0.2);
            try c.rand("decoder.decoder.{d}.block.{d}.conv2.conv.bias", .{ bi, u }, &.{out}, .F32, 0.1);
        }
    }
    try snake(&c, "decoder.decoder.5", .{}, dd >> 4);
    try conv(&c, "decoder.decoder.6.conv", 1, dd >> 4, 7);
    if (with.speaker) try speakerEncoder(&t, h);
    if (with.codes) try codecEncoder(&c);

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes =
            \\{"model_type":"qwen3_tts","talker_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,
            \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"vocab_size":3072,"text_vocab_size":151936,
            \\ "code_predictor_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,
            \\ "num_key_value_heads":1,"head_dim":16,"num_code_groups":16},
            \\ "codec_think_id":2154,"codec_language_id":{"english":2050,"portuguese":2071,"beijing_dialect":2074}}}
            },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "speech_tokenizer/config.json", .bytes =
            \\{"decoder_config":{"latent_dim":16,"codebook_dim":16,"decoder_dim":32,"hidden_size":16,"num_hidden_layers":1,
            \\ "num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"num_quantizers":16,
            \\ "num_semantic_quantizers":1,"upsample_rates":[8,5,4,3]}}
            },
            .{ .name = "speech_tokenizer/model.safetensors", .bytes = try c.bytes() },
        }),
        .body = "{\"input\":\"hi there\"}",
    };
}

fn lin(t: *sdk.tensors.Tensors, comptime p: []const u8, out: u64, in: u64, bias: bool) !void {
    try t.rand(p ++ ".weight", .{}, &.{ out, in }, .BF16, 0.2);
    if (bias) try t.rand(p ++ ".bias", .{}, &.{out}, .BF16, 0.1);
}

fn conv(t: *sdk.tensors.Tensors, comptime p: []const u8, out: u64, in: u64, k: u64) !void {
    try t.rand(p ++ ".weight", .{}, &.{ out, in, k }, .F32, 0.2);
    try t.rand(p ++ ".bias", .{}, &.{out}, .F32, 0.1);
}

fn snake(t: *sdk.tensors.Tensors, comptime p: []const u8, args: anytype, ch: u64) !void {
    try t.rand(p ++ ".alpha", args, &.{ch}, .F32, 0.3);
    try t.rand(p ++ ".beta", args, &.{ch}, .F32, 0.3);
}

/// The ECAPA speaker encoder at 8 channels (MLX conv layout), its embedding `h` wide.
fn speakerEncoder(t: *sdk.tensors.Tensors, h: u64) !void {
    const Conv = struct { []const u8, u64, u64, u64 };
    for ([_]Conv{ .{ "blocks.0", 8, 5, 128 }, .{ "mfa", 8, 1, 24 }, .{ "asp.tdnn", 4, 1, 24 }, .{ "asp", 8, 1, 4 } }) |c| try spkConv(t, "{s}.conv", .{c[0]}, c[1], c[2], c[3]);
    try spkConv(t, "fc", .{}, h, 1, 16);
    for (1..4) |b| {
        try spkConv(t, "blocks.{d}.tdnn1.conv", .{b}, 8, 1, 8);
        for (0..7) |i| try spkConv(t, "blocks.{d}.res2net_block.blocks.{d}.conv", .{ b, i }, 1, 3, 1);
        try spkConv(t, "blocks.{d}.tdnn2.conv", .{b}, 8, 1, 8);
        try spkConv(t, "blocks.{d}.se_block.conv1", .{b}, 4, 1, 8);
        try spkConv(t, "blocks.{d}.se_block.conv2", .{b}, 8, 1, 4);
    }
}

fn spkConv(t: *sdk.tensors.Tensors, comptime p: []const u8, args: anytype, out: u64, k: u64, in: u64) !void {
    try t.rand("speaker_encoder." ++ p ++ ".weight", args, &.{ out, k, in }, .F32, 0.3);
    try t.rand("speaker_encoder." ++ p ++ ".bias", args, &.{out}, .F32, 0.1);
}

/// The speech tokenizer's encoder: 2 channels doubling to 32, one 64-wide transformer layer, codebooks of 8.
fn codecEncoder(t: *sdk.tensors.Tensors) !void {
    try conv(t, "encoder.encoder.layers.0.conv", 2, 1, 7);
    inline for (.{ 4, 5, 6, 8 }, 0..) |ratio, i| {
        const ch = 2 << i;
        const layer = std.fmt.comptimePrint("encoder.encoder.layers.{d}", .{3 * i + 1});
        try conv(t, layer ++ ".block.1.conv", ch / 2, ch, 3);
        try conv(t, layer ++ ".block.3.conv", ch, ch / 2, 1);
        try conv(t, std.fmt.comptimePrint("encoder.encoder.layers.{d}.conv", .{3 * i + 3}), 2 * ch, ch, 2 * ratio);
    }
    try conv(t, "encoder.encoder.layers.14.conv", 64, 32, 3);
    const p = "encoder.encoder_transformer.layers.0.";
    inline for (.{ "input_layernorm", "post_attention_layernorm" }) |n| {
        try t.fill(p ++ n ++ ".weight", .{}, &.{64}, .F32, 1);
        try t.fill(p ++ n ++ ".bias", .{}, &.{64}, .F32, 0);
    }
    inline for (.{ "q", "k", "v", "o" }) |n| try t.rand(p ++ "self_attn." ++ n ++ "_proj.weight", .{}, &.{ 64, 64 }, .F32, 0.1);
    inline for (.{ "self_attn", "mlp" }) |n| try t.fill(p ++ n ++ "_layer_scale.scale", .{}, &.{64}, .F32, 0.5);
    try t.rand(p ++ "mlp.fc1.weight", .{}, &.{ 128, 64 }, .F32, 0.1);
    try t.rand(p ++ "mlp.fc2.weight", .{}, &.{ 64, 128 }, .F32, 0.1);
    try t.rand("encoder.downsample.conv.weight", .{}, &.{ 64, 64, 4 }, .F32, 0.1);
    inline for (.{ "semantic", "acoustic" }, .{ 1, 15 }) |group, n| {
        const q = "encoder.quantizer." ++ group ++ "_residual_vector_quantizer.";
        try t.rand(q ++ "input_proj.weight", .{}, &.{ 8, 64, 1 }, .F32, 0.2);
        for (0..n) |i| {
            try t.rand(q ++ "layers.{d}.codebook.embed_sum", .{i}, &.{ 2048, 8 }, .F32, 1);
            try t.fill(q ++ "layers.{d}.codebook.cluster_usage", .{i}, &.{2048}, .F32, 1);
        }
    }
}

/// A Qwen3 decoder layer at hidden `h` (2 heads x 16, 1 KV head, MLP 64), bf16.
fn qwenLayer(t: *sdk.tensors.Tensors, comptime p: []const u8, h: u64) !void {
    try t.fill(p ++ ".input_layernorm.weight", .{}, &.{h}, .BF16, 1);
    try t.fill(p ++ ".post_attention_layernorm.weight", .{}, &.{h}, .BF16, 1);
    try lin(t, p ++ ".self_attn.q_proj", 32, h, false);
    try lin(t, p ++ ".self_attn.k_proj", 16, h, false);
    try lin(t, p ++ ".self_attn.v_proj", 16, h, false);
    try lin(t, p ++ ".self_attn.o_proj", h, 32, false);
    try t.fill(p ++ ".self_attn.q_norm.weight", .{}, &.{16}, .BF16, 1);
    try t.fill(p ++ ".self_attn.k_norm.weight", .{}, &.{16}, .BF16, 1);
    try lin(t, p ++ ".mlp.gate_proj", 64, h, false);
    try lin(t, p ++ ".mlp.up_proj", 64, h, false);
    try lin(t, p ++ ".mlp.down_proj", h, 64, false);
}

// ── tests ──

const testing = std.testing;

test "qwen3_tts plugin: a seeded job on the tiny pack is a deterministic WAV; misuse is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("RIFF", first[0..4]);
    try testing.expect(first.len > 44);
    try testing.expectEqualSlices(u8, first, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("this model has no speaker encoder; nothing to warm", (try pack.run("{\"warm_only\":true}")).refused.why.slice());
    try testing.expectEqualStrings("missing 'input'", (try pack.run("{}")).refused.why.slice());
}

test "qwen3_tts plugin: an unusable ref_audio is refused by name, not synthesized in the plain voice" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const std_b64 = std.base64.standard.Encoder;
    const tone = try wav.encodePcm16Mono(al, &[_]f32{ 0, 0.25, -0.25, 0 }, 24000);
    const good = try al.alloc(u8, std_b64.calcSize(tone.len));
    _ = std_b64.encode(good, tone);
    const junk = try al.alloc(u8, std_b64.calcSize(8));
    _ = std_b64.encode(junk, "notawave");
    const cases = [_]struct { ref: []const u8, why: []const u8 }{
        .{ .ref = "%%%", .why = "ref_audio is not valid base64" },
        .{ .ref = junk, .why = "ref_audio is not a decodable WAV" },
        .{ .ref = good, .why = "ref_audio requires a model with a speaker encoder" },
    };
    for (cases) |c| {
        const body = try std.fmt.allocPrint(al, "{{\"input\":\"hi\",\"ref_audio\":\"{s}\"}}", .{c.ref});
        try testing.expectEqualStrings(c.why, (try pack.run(body)).refused.why.slice());
    }
    try testing.expectEqualStrings("RIFF", (try pack.run("{\"input\":\"hi\",\"ref_audio\":\"\"}")).ok[0..4]);
}

test "qwen3_tts plugin: a named language conditions the codec prefix; auto is the plain path; others are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const plain = try al.dupe(u8, (try pack.run("{\"input\":\"hi there\"}")).ok);
    try testing.expectEqualSlices(u8, plain, (try pack.run("{\"input\":\"hi there\",\"language\":\"Auto\"}")).ok);
    const pt = (try pack.run("{\"input\":\"hi there\",\"language\":\"Portuguese\"}")).ok;
    try testing.expectEqualStrings("RIFF", pt[0..4]);
    try testing.expect(!std.mem.eql(u8, plain, pt));
    const why = "language is not one this model supports (auto, or a name in its codec_language_id)";
    try testing.expectEqualStrings(why, (try pack.run("{\"input\":\"hi\",\"language\":\"klingon\"}")).refused.why.slice());
    try testing.expectEqualStrings(why, (try pack.run("{\"input\":\"hi\",\"language\":\"beijing_dialect\"}")).refused.why.slice());
    try testing.expectEqualStrings(why, (try pack.run("{\"input\":\"hi\",\"language\":2071}")).refused.why.slice());
}

/// The tiny pack as another checkpoint kind: `top` joins the config's root keys, `talker` its `talker_config`.
fn openAs(a: std.mem.Allocator, comptime top: []const u8, comptime talker: []const u8) !MediaPack {
    var fx = try conformanceFixture(a);
    const files = try a.dupe(sdk.fixture.File, fx.files);
    for (files) |*f| if (std.mem.eql(u8, f.name, "config.json")) {
        const rooted = try std.mem.replaceOwned(u8, a, f.bytes, "{\"model_type\":\"qwen3_tts\",", "{\"model_type\":\"qwen3_tts\"," ++ top);
        f.bytes = try std.mem.replaceOwned(u8, a, rooted, "\"talker_config\":{", "\"talker_config\":{" ++ talker);
    };
    fx.files = files;
    return MediaPack.openFixture(a, fx);
}

const custom_voice_talker = "\"spk_id\":{\"ryan\":2861,\"dylan\":2878},\"spk_is_dialect\":{\"ryan\":false,\"dylan\":\"beijing_dialect\"},";

fn wavOf(a: std.mem.Allocator, pack: *MediaPack, body: []const u8) ![]const u8 {
    const out = try pack.run(body);
    if (out == .refused) {
        std.debug.print("refused: {s} ({s})\n", .{ out.refused.why.slice(), body });
        return error.Refused;
    }
    try testing.expectEqualStrings("RIFF", out.ok[0..4]);
    return a.dupe(u8, out.ok);
}

/// A job's refusal, made before any progress: the first event commits a streamed reply to a 200.
fn whyOf(pack: *MediaPack, body: []const u8) ![]const u8 {
    const Events = struct {
        fn report(ctx: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {
            @as(*u32, @ptrCast(@alignCast(ctx.?))).* += 1;
        }
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    var events: u32 = 0;
    const out = try pack.runWithProgress(body, &.{}, &.{ .ctx = &events, .report = Events.report, .boundary = Events.boundary });
    try testing.expect(out == .refused);
    try testing.expectEqual(0, events);
    return out.refused.why.slice();
}

test "qwen3_tts plugin: immediate EOS cannot return a header-only WAV" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    // Greedy sampling on this fixture prefers EOS over every acoustic code.
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    e.synth.model.cfg.temperature = 0;
    const bytes = try wavOf(al, &pack, "{\"input\":\"Hi.\"}");
    try testing.expectEqual(@as(usize, 44 + 1920 * 2), bytes.len);
}

test "qwen3_tts plugin: a seed picks the draw" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const zero = try wavOf(al, &pack, "{\"input\":\"hi there\"}");
    try testing.expectEqualSlices(u8, zero, try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":0}"));
    const seeded = try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":7}");
    try testing.expect(!std.mem.eql(u8, zero, seeded));
    try testing.expectEqualSlices(u8, seeded, try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":7}"));
}

test "qwen3_tts plugin: a Base pack refuses a voice name and instructions by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const plain = try wavOf(al, &pack, "{\"input\":\"hi there\"}");
    try testing.expectEqualSlices(u8, plain, try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"default\"}"));
    try testing.expectEqualSlices(u8, plain, try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"\",\"instructions\":\"\"}"));
    for ([_][]const u8{ "{\"input\":\"hi\",\"voice\":\"ryan\"}", "{\"input\":\"hi\",\"speaker\":\"ryan\"}", "{\"input\":\"hi\",\"voice\":7}" }) |body|
        try testing.expectEqualStrings(no_voices, try whyOf(&pack, body));
    try testing.expectEqualStrings(no_instructions, try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":\"Speak slowly.\"}"));
}

test "qwen3_tts plugin: a CustomVoice pack speaks in the named voice, styled by instructions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try openAs(al, "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"1b7\",", custom_voice_talker);
    defer pack.close();
    const ryan = try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"Ryan\"}");
    try testing.expectEqualSlices(u8, ryan, try wavOf(al, &pack, "{\"input\":\"hi there\",\"speaker\":\"ryan\"}"));
    const dylan = try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"dylan\"}");
    try testing.expect(!std.mem.eql(u8, ryan, dylan));
    const angry = try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"ryan\",\"instructions\":\"Speak very angrily and loudly.\"}");
    try testing.expect(!std.mem.eql(u8, ryan, angry));
    // A dialect voice speaks its dialect under auto; a named language is kept.
    try testing.expect(!std.mem.eql(u8, dylan, try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"dylan\",\"language\":\"english\"}")));

    try testing.expectEqualStrings(unknown_voice, try whyOf(&pack, "{\"input\":\"hi\"}"));
    try testing.expectEqualStrings(unknown_voice, try whyOf(&pack, "{\"input\":\"hi\",\"voice\":\"alloy\"}"));
    try testing.expectEqualStrings("'instructions' must be a string", try whyOf(&pack, "{\"input\":\"hi\",\"voice\":\"ryan\",\"instructions\":3}"));
}

test "qwen3_tts plugin: a 0.6B CustomVoice pack refuses instructions" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try openAs(al, "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"0b6\",", custom_voice_talker);
    defer pack.close();
    _ = try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"ryan\"}");
    try testing.expectEqualStrings(no_instructions, try whyOf(&pack, "{\"input\":\"hi\",\"voice\":\"ryan\",\"instructions\":\"Speak slowly.\"}"));
}

test "qwen3_tts plugin: a VoiceDesign pack speaks in the described voice and needs the description" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try openAs(al, "\"tts_model_type\":\"voice_design\",\"tts_model_size\":\"1b7\",", "\"spk_id\":{},\"spk_is_dialect\":{},");
    defer pack.close();
    const old = try wavOf(al, &pack, "{\"input\":\"hi there\",\"instructions\":\"A deep, gravelly voice of an elderly man.\"}");
    const young = try wavOf(al, &pack, "{\"input\":\"hi there\",\"instructions\":\"A bright, energetic young woman.\"}");
    try testing.expect(!std.mem.eql(u8, old, young));
    try testing.expectEqualStrings(needs_instructions, try whyOf(&pack, "{\"input\":\"hi\"}"));
    try testing.expectEqualStrings(needs_instructions, try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":\"\"}"));
    try testing.expectEqualStrings(no_voices, try whyOf(&pack, "{\"input\":\"hi\",\"voice\":\"ryan\",\"instructions\":\"A calm man.\"}"));
}

/// `n` samples of a tone at `hz` under a slow swell, as a request's base64 WAV.
fn clipB64(a: std.mem.Allocator, hz: f32, n: usize) ![]const u8 {
    const x = try a.alloc(f32, n);
    for (x, 0..) |*v, i| {
        const at = 2 * std.math.pi * @as(f32, @floatFromInt(i)) / 24000.0;
        v.* = 0.4 * @sin(hz * at) * (0.6 + 0.4 * @sin(3 * at));
    }
    const bytes = try wav.encodePcm16Mono(a, x, 24000);
    const out = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    return std.base64.standard.Encoder.encode(out, bytes);
}

/// `{` + the clip + `rest` + `}`.
fn clipBody(a: std.mem.Allocator, b64: []const u8, rest: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"ref_audio\":\"{s}\"{s}}}", .{ b64, rest });
}

test "qwen3_tts plugin: a transcript conditions the clone; warming the clip changes no byte" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    const clip = try clipB64(al, 160, 12000);
    const said = try clipBody(al, clip, ",\"input\":\"hi there\",\"ref_text\":\"good morning\"");
    var cold = try MediaPack.openFixture(al, try tinyPack(al, .{ .speaker = true, .codes = true }));
    defer cold.close();
    const first = try wavOf(al, &cold, said);
    try testing.expect(first.len > 44);
    try testing.expectEqualSlices(u8, first, try wavOf(al, &cold, said));
    const voice_only = try clipBody(al, clip, ",\"input\":\"hi there\"");
    try testing.expect(!std.mem.eql(u8, first, try wavOf(al, &cold, voice_only)));
    try testing.expectEqualSlices(u8, try wavOf(al, &cold, voice_only), try wavOf(al, &cold, try clipBody(al, clip, ",\"input\":\"hi there\",\"ref_text\":\"\"")));
    try testing.expect(!std.mem.eql(u8, first, try wavOf(al, &cold, try clipBody(al, clip, ",\"input\":\"hi there\",\"ref_text\":\"go away\""))));

    var warmed = try MediaPack.openFixture(al, cold.fx);
    defer warmed.close();
    try testing.expectEqualStrings(miss, (try warmed.run(try clipBody(al, clip, ",\"warm_only\":true"))).ok);
    // The voice alone was warm: the transcript still needs the clip's codes.
    const warm_said = try clipBody(al, clip, ",\"warm_only\":true,\"ref_text\":\"good morning\"");
    try testing.expectEqualStrings(miss, (try warmed.run(warm_said)).ok);
    try testing.expectEqualStrings(hit, (try warmed.run(warm_said)).ok);
    try testing.expectEqualSlices(u8, first, try wavOf(al, &warmed, said));
}

test "qwen3_tts plugin: eight warmed clips all stay warm" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.openFixture(al, try tinyPack(al, .{ .speaker = true, .codes = true }));
    defer pack.close();
    var bodies: [8][]const u8 = undefined;
    for (&bodies, 1..) |*b, i| b.* = try clipBody(al, try clipB64(al, 100 * @as(f32, @floatFromInt(i)), 4000), ",\"warm_only\":true,\"ref_text\":\"so\"");
    for ([_][]const u8{ miss, hit }) |want| for (bodies) |b| try testing.expectEqualStrings(want, (try pack.run(b)).ok);
}

test "qwen3_tts plugin: a transcript or clip that cannot clone is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    const clip = try clipB64(al, 160, 12000);
    var pack = try MediaPack.openFixture(al, try tinyPack(al, .{ .speaker = true }));
    defer pack.close();
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "", ",\"ref_text\":\"so\"", "'ref_text' is what 'ref_audio' says: send both" },
        .{ clip, ",\"ref_text\":7", "'ref_text' must be a string" },
        .{ clip, ",\"ref_text\":\"so\"", no_encoder },
        .{ try clipB64(al, 160, min_clip - 1), "", "ref_audio is too short to hold a voice" },
        .{ try clipB64(al, 160, max_clip_s * 24000 + 1), ",\"ref_text\":\"so\"", "ref_audio with 'ref_text' is longer than the 30 s limit" },
    };
    for (cases) |c| for ([_][]const u8{ ",\"input\":\"hi\"", ",\"warm_only\":true" }) |job_kind|
        try testing.expectEqualStrings(c[2], try whyOf(&pack, try clipBody(al, c[0], try std.mem.concat(al, u8, &.{ c[1], job_kind }))));
    _ = try wavOf(al, &pack, try clipBody(al, try clipB64(al, 160, min_clip), ",\"input\":\"hi\""));
}

test "qwen3_tts plugin: without a transcript a clip past 30 s clones from its first 30 s" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.openFixture(al, try tinyPack(al, .{ .speaker = true }));
    defer pack.close();
    // The app sends a chosen clip whole. The cache keys the samples read, so a hit is the same voice.
    const long = try clipBody(al, try clipB64(al, 160, max_clip_s * 24000 + 24000), ",\"warm_only\":true");
    try testing.expectEqualStrings(miss, (try pack.run(long)).ok);
    const cut = try clipBody(al, try clipB64(al, 160, max_clip_s * 24000), ",\"warm_only\":true");
    try testing.expectEqualStrings(hit, (try pack.run(cut)).ok);
}

test "qwen3_tts plugin: a text field past 4096 characters is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.openFixture(al, try tinyPack(al, .{ .speaker = true }));
    defer pack.close();
    const most = try al.alloc(u8, 4096 * 2); // 4096 characters, two bytes each
    for (0..4096) |i| most[2 * i ..][0..2].* = "\u{e9}".*;
    const past = try std.mem.concat(al, u8, &.{ most, "a" });
    const speak = "{{\"input\":\"{s}\"}}";
    try testing.expectEqualStrings("RIFF", (try pack.run(try std.fmt.allocPrint(al, speak, .{most}))).ok[0..4]);
    try testing.expectEqualStrings("'input' is longer than 4096 characters", try whyOf(&pack, try std.fmt.allocPrint(al, speak, .{past})));
    try testing.expectEqualStrings("'instructions' is longer than 4096 characters", try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi\",\"instructions\":\"{s}\"}}", .{past})));
    const clip = try clipB64(al, 160, min_clip);
    for ([_][]const u8{ "\"input\":\"hi\"", "\"warm_only\":true" }) |job_kind| {
        const extra = try std.fmt.allocPrint(al, ",\"ref_text\":\"{s}\",{s}", .{ past, job_kind });
        try testing.expectEqualStrings("'ref_text' is longer than 4096 characters", try whyOf(&pack, try clipBody(al, clip, extra)));
    }
}

test "qwen3_tts encoder: a frame per 1920 samples begun, each blind to what follows it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.openFixture(al, try tinyPack(al, .{ .codes = true }));
    defer pack.close();
    const synth = &@as(*Engine, @ptrCast(@alignCast(pack.engine))).synth;
    var samples: [4 * 1920 + 1]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&samples) |*x| x.* = prng.random().floatNorm(f32) * 0.2;
    var codes: [2][]const u32 = undefined;
    for (&codes, [_]usize{ 3 * 1920, samples.len }, [_]usize{ 3, 5 }) |*out, n, frames| {
        const arr = try @import("encoder.zig").encode(testing.io, testing.allocator, synth.model.s, synth.model_dir, samples[0..n]);
        defer _ = mlx.mlx_array_free(arr);
        try testing.expectEqualSlices(c_int, &.{ @intCast(frames), 16 }, mlx.getShape(arr));
        out.* = try al.dupe(u32, mlx.mlx_array_data_uint32(arr).?[0 .. frames * 16]);
    }
    try testing.expectEqualSlices(u32, codes[0], codes[1][0 .. 3 * 16]);
    try testing.expect(!std.mem.eql(u32, codes[0][0..16], codes[0][16..32]));
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());
