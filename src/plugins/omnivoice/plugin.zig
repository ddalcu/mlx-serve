//! OmniVoice on the media table: `/v1/audio/speech` in any of 646 languages (`language`), the voice described by
//! voice-design `instructions` or left to the model. The result is a 24 kHz mono WAV.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const model = @import("model.zig");
const text = @import("text.zig");
const languages = @import("languages.zig");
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
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

/// Speech one request may ask for: 300 s.
const max_frames = 300 * text.frame_rate;

pub const Engine = struct {
    synth: *model.Synth,
    /// The last job's WAV.
    out: []u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const synth = model.Synth.load(io, gpa, .{ .ctx = ctx.stream.ctx }, ctx.model_dir.slice()) catch {
        out.* = Verdict.refuse(.failed, "omnivoice: the pack does not load (the server log names the part)");
        return null;
    };
    const e = gpa.create(Engine) catch {
        synth.destroy();
        out.* = Verdict.refuse(.failed, "omnivoice: out of memory");
        return null;
    };
    e.* = .{ .synth = synth };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    gpa.free(e.out);
    e.synth.destroy();
    gpa.destroy(e);
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

const bad_language = "'language' must be one of OmniVoice's 646 language ids or names (e.g. en, English, zh, Chinese), or auto";
const no_voices = "OmniVoice has no built-in voices: leave 'voice' out and describe the voice in 'instructions'";
const no_cloning = "voice cloning ('ref_audio') is not supported for OmniVoice yet: describe the voice in 'instructions'";
const unknown_item = "'instructions' must be comma-separated voice-design items: male, female, child, teenager, young adult, middle-aged, elderly, very low/low/moderate/high/very high pitch, whisper, an English accent (american, british, australian, chinese, canadian, indian, korean, portuguese, russian, japanese) or a Chinese dialect (e.g. 四川话)";
const same_category = "'instructions' names two items of one kind (two genders, ages, pitches or accents)";
const dialect_and_accent = "'instructions' cannot name both a Chinese dialect and an English accent";
const bad_speed = "'speed' must be a number from 0.25 to 4";
const bad_duration = "'duration' must be seconds from 0.04 to 300";
const too_long = "the input is too long: OmniVoice speaks at most 300 s a request";

/// `language`: absent, null, empty, `auto` or `none` lets the model infer it; else an id or a name (any case).
fn languageOf(b: *const job.Body) error{Unknown}!?[]const u8 {
    const v = b.get("language") orelse return null;
    if (v == .null) return null;
    if (v != .string) return error.Unknown;
    const s = v.string;
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "auto") or std.ascii.eqlIgnoreCase(s, "none")) return null;
    return languages.resolve(s) orelse error.Unknown;
}

/// A number field in [lo, hi]; null when absent.
fn rangeOf(b: *const job.Body, key: []const u8, lo: f64, hi: f64) error{OutOfRange}!?f64 {
    const v = b.get(key) orelse return null;
    if (v == .null) return null;
    const x = b.float(key) orelse return error.OutOfRange;
    return if (x >= lo and x <= hi) x else error.OutOfRange;
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();

    const input = body.str("input") orelse body.str("text") orelse return bad("missing 'input'");
    if (std.mem.trim(u8, input, " \t\r\n").len == 0) return bad("empty 'input'");
    if (body.str("ref_audio")) |r| if (r.len > 0) return bad(no_cloning);
    const voice = body.get("voice") orelse body.get("speaker") orelse std.json.Value{ .null = {} };
    switch (voice) {
        .null => {},
        .string => |n| if (n.len > 0 and !std.mem.eql(u8, n, "default")) return bad(no_voices),
        else => return bad(no_voices),
    }
    const language = languageOf(&body) catch return bad(bad_language);
    const speed = (rangeOf(&body, "speed", 0.25, 4) catch return bad(bad_speed)) orelse 1.0;
    const duration = rangeOf(&body, "duration", 0.04, 300) catch return bad(bad_duration);

    var instruct: ?[]u8 = null;
    defer if (instruct) |s| gpa.free(s);
    if (body.get("instructions")) |v| switch (v) {
        .null => {},
        .string => |raw| switch (text.resolveInstruct(gpa, raw, text.hasCjk(input)) catch |err| return job.failure(err, "instructions")) {
            .ok => |s| instruct = s,
            .unknown => |item| return req.refuseFmt(.unsupported, unknown_item, "unknown voice-design item '{s}': " ++ unknown_item, .{item}),
            .same_category => return bad(same_category),
            .dialect_and_accent => return bad(dialect_and_accent),
        },
        else => return bad("'instructions' must be a string"),
    };

    const r: model.Request = .{ .text = input, .language = language, .instruct = instruct, .speed = speed, .duration = duration, .seed = body.uint("seed") orelse 0 };
    if (model.plan(r).frames > max_frames) return bad(too_long);
    const out = e.synth.synthesizeWav(gpa, r, job.progressOf(progress)) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        else => job.failure(err, "synthesis failed"),
    };
    gpa.free(e.out);
    e.out = out;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.out.len == 0) return Verdict.refuse(.failed, "omnivoice: no finished job to encode");
    out.* = .of(e.out);
    return .ok;
}

/// A tiny random OmniVoice: one Qwen3 layer at hidden 32 (2 heads x 16, 1 KV head), a byte-level tokenizer with the
/// seven prompt specials, 8 codebooks of 1025, and a codec decoder at latent 8 / width 32 with the published strides
/// (960 samples a frame).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return fixtureOf(a, .{});
}

/// The packs' layouts: mlx-community's (`backbone.`, a table per codebook) or k2-fsa's (`llm.`, one table), in a
/// dtype, or affine-quantized at `bits` (group 32); `twin` = that quantized pack decoded to the bf16 it stands for.
pub const Variant = struct { k2: bool = false, dtype: sdk.tensors.Dtype = .BF16, bits: u32 = 0, twin: bool = false };

pub fn fixtureOf(a: std.mem.Allocator, comptime v: Variant) !sdk.fixture.Fixture {
    const T = sdk.tensors.Tensors;
    const pre = if (v.k2) "llm." else "backbone.";
    var t = T.init(a, 31);
    const h = 32;
    const vocab = 256 + 7;
    try lin(&t, v, pre ++ "embed_tokens", .{}, vocab, h);
    {
        const p = pre ++ "layers.0.";
        try t.fill(p ++ "input_layernorm.weight", .{}, &.{h}, v.dtype, 1);
        try t.fill(p ++ "post_attention_layernorm.weight", .{}, &.{h}, v.dtype, 1);
        try t.fill(p ++ "self_attn.q_norm.weight", .{}, &.{16}, v.dtype, 1);
        try t.fill(p ++ "self_attn.k_norm.weight", .{}, &.{16}, v.dtype, 1);
        try lin(&t, v, p ++ "self_attn.q_proj", .{}, 32, h);
        try lin(&t, v, p ++ "self_attn.k_proj", .{}, 16, h);
        try lin(&t, v, p ++ "self_attn.v_proj", .{}, 16, h);
        try lin(&t, v, p ++ "self_attn.o_proj", .{}, h, 32);
        try lin(&t, v, p ++ "mlp.gate_proj", .{}, 64, h);
        try lin(&t, v, p ++ "mlp.up_proj", .{}, 64, h);
        try lin(&t, v, p ++ "mlp.down_proj", .{}, h, 64);
    }
    try t.fill(pre ++ "norm.weight", .{}, &.{h}, v.dtype, 1);
    // One table drawn whole is the eight drawn in turn, so both layouts hold the same values.
    if (v.k2) {
        try lin(&t, v, "audio_embeddings", .{}, 8 * 1025, h);
        try lin(&t, v, "audio_heads", .{}, 8 * 1025, h);
    } else {
        for (0..8) |q| try lin(&t, v, "audio_embeddings.{d}", .{q}, 1025, h);
        for (0..8) |q| try lin(&t, v, "audio_heads.{d}", .{q}, 1025, h);
    }
    if (v.twin) try t.affineToDense(v.bits, 32);

    // Codec: codebook dim 4, width 16, latent 8; decoder 32 -> 16 -> 8 -> 4 -> 2 -> 1 at strides 8, 5, 4, 2, 3.
    var c = T.init(a, 32);
    for (0..8) |q| {
        try c.rand("quantizer.quantizers.{d}.codebook.embed", .{q}, &.{ 1024, 4 }, .F32, 1);
        try c.rand("quantizer.quantizers.{d}.project_out.weight", .{q}, &.{ 16, 4 }, .F32, 0.3);
        try c.rand("quantizer.quantizers.{d}.project_out.bias", .{q}, &.{16}, .F32, 0.1);
    }
    try c.rand("fc2.weight", .{}, &.{ 8, 16 }, .F32, 0.3);
    try c.rand("fc2.bias", .{}, &.{8}, .F32, 0.1);
    try conv(&c, "acoustic_decoder.conv1", .{}, 32, 8, 7);
    const strides = [_]u64{ 8, 5, 4, 2, 3 };
    for (strides, 0..) |s, i| {
        const in = @as(u64, 32) >> @intCast(i);
        const out = in / 2;
        try c.fill("acoustic_decoder.block.{d}.snake1.alpha", .{i}, &.{ 1, in, 1 }, .F32, 1);
        // ConvTranspose1d: weight [in, out, k], bias [out].
        try c.rand("acoustic_decoder.block.{d}.conv_t1.weight", .{i}, &.{ in, out, 2 * s }, .F32, 0.3);
        try c.rand("acoustic_decoder.block.{d}.conv_t1.bias", .{i}, &.{out}, .F32, 0.1);
        for (1..4) |u| {
            try c.fill("acoustic_decoder.block.{d}.res_unit{d}.snake1.alpha", .{ i, u }, &.{ 1, out, 1 }, .F32, 1);
            try conv(&c, "acoustic_decoder.block.{d}.res_unit{d}.conv1", .{ i, u }, out, out, 7);
            try c.fill("acoustic_decoder.block.{d}.res_unit{d}.snake2.alpha", .{ i, u }, &.{ 1, out, 1 }, .F32, 1);
            try conv(&c, "acoustic_decoder.block.{d}.res_unit{d}.conv2", .{ i, u }, out, out, 1);
        }
    }
    try c.fill("acoustic_decoder.snake1.alpha", .{}, &.{ 1, 1, 1 }, .F32, 1);
    try conv(&c, "acoustic_decoder.conv2", .{}, 1, 1, 7);

    var specials: [7]sdk.byte_tokenizer.Special = undefined;
    for (&specials, [_][]const u8{ "<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>" }, 0..) |*sp, s, i|
        sp.* = .{ .id = @intCast(256 + i), .content = s };
    const quant = if (v.bits == 0 or v.twin) "" else std.fmt.comptimePrint(",\"quantization\":{{\"group_size\":32,\"bits\":{d}}}", .{v.bits});
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes =
            \\{"model_type":"omnivoice","num_audio_codebook":8,"audio_vocab_size":1025,"audio_mask_id":1024,
            \\ "llm_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,
            \\ "num_key_value_heads":1,"head_dim":16,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":1000000},
            \\ "vocab_size":263}
            ++ quant ++ "}" },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &specials) },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "audio_tokenizer/config.json", .bytes = "{\"sample_rate\":24000}" },
            .{ .name = "audio_tokenizer/model.safetensors", .bytes = try c.bytes() },
        }),
        .body = "{\"input\":\"hi there\"}",
    };
}

fn lin(t: *sdk.tensors.Tensors, comptime v: Variant, comptime fmt: []const u8, args: anytype, out: u64, in: u64) !void {
    if (v.bits == 0) return t.rand(fmt ++ ".weight", args, &.{ out, in }, v.dtype, 0.3);
    try t.words(fmt ++ ".weight", args, &.{ out, in * v.bits / 32 });
    try t.rand(fmt ++ ".scales", args, &.{ out, in / 32 }, .BF16, 0.002);
    try t.rand(fmt ++ ".biases", args, &.{ out, in / 32 }, .BF16, 0.05);
}

fn conv(t: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, out: u64, in: u64, k: u64) !void {
    try t.rand(fmt ++ ".weight", args, &.{ out, in, k }, .F32, 0.3);
    try t.rand(fmt ++ ".bias", args, &.{out}, .F32, 0.1);
}

// ── tests ──

const testing = std.testing;
const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

fn wavOf(a: std.mem.Allocator, pack: *MediaPack, body: []const u8) ![]const u8 {
    const out = try pack.run(body);
    if (out == .refused) {
        std.debug.print("refused: {s} ({s})\n", .{ out.refused.why.slice(), body });
        return error.Refused;
    }
    try testing.expectEqualStrings("RIFF", out.ok[0..4]);
    return a.dupe(u8, out.ok);
}

fn whyOf(pack: *MediaPack, body: []const u8) ![]const u8 {
    const out = try pack.run(body);
    try testing.expect(out == .refused);
    return out.refused.why.slice();
}

test "omnivoice plugin: a seeded job on the tiny pack is a deterministic WAV; a seed picks the draw" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const first = try wavOf(al, &pack, pack.fx.body);
    try testing.expect(first.len > 44);
    try testing.expectEqualSlices(u8, first, try wavOf(al, &pack, pack.fx.body));
    try testing.expectEqualSlices(u8, first, try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":0}"));
    const seeded = try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":7}");
    try testing.expect(!std.mem.eql(u8, first, seeded));
    try testing.expectEqualSlices(u8, seeded, try wavOf(al, &pack, "{\"input\":\"hi there\",\"seed\":7}"));
    try testing.expectEqualStrings("missing 'input'", try whyOf(&pack, "{}"));
    try testing.expectEqualStrings("empty 'input'", try whyOf(&pack, "{\"input\":\" \\n\"}"));
}

test "omnivoice plugin: a language id or name conditions the prompt; auto is the plain path; others are refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const plain = try wavOf(al, &pack, "{\"input\":\"hi there\"}");
    for ([_][]const u8{ "\"auto\"", "\"Auto\"", "\"none\"", "\"\"", "null" }) |l|
        try testing.expectEqualSlices(u8, plain, try wavOf(al, &pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi there\",\"language\":{s}}}", .{l})));
    const en = try wavOf(al, &pack, "{\"input\":\"hi there\",\"language\":\"en\"}");
    try testing.expect(!std.mem.eql(u8, plain, en));
    try testing.expectEqualSlices(u8, en, try wavOf(al, &pack, "{\"input\":\"hi there\",\"language\":\"English\"}"));
    try testing.expect(!std.mem.eql(u8, en, try wavOf(al, &pack, "{\"input\":\"hi there\",\"language\":\"pl\"}")));
    for ([_][]const u8{ "\"klingon\"", "\"EN\"", "7" }) |l|
        try testing.expectEqualStrings(bad_language, try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi\",\"language\":{s}}}", .{l})));
}

test "omnivoice plugin: voice-design instructions condition the prompt; unknown or clashing items are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const plain = try wavOf(al, &pack, "{\"input\":\"hi there\"}");
    try testing.expectEqualSlices(u8, plain, try wavOf(al, &pack, "{\"input\":\"hi there\",\"instructions\":\" , \"}"));
    const designed = try wavOf(al, &pack, "{\"input\":\"hi there\",\"instructions\":\"female, low pitch\"}");
    try testing.expect(!std.mem.eql(u8, plain, designed));
    try testing.expectEqualSlices(u8, designed, try wavOf(al, &pack, "{\"input\":\"hi there\",\"instructions\":\"Female,  Low Pitch\"}"));
    try testing.expectEqualStrings(unknown_item, try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":\"male, robot\"}"));
    try testing.expectEqualStrings(same_category, try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":\"male, female\"}"));
    try testing.expectEqualStrings(dialect_and_accent, try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":\"四川话, british accent\"}"));
    try testing.expectEqualStrings("'instructions' must be a string", try whyOf(&pack, "{\"input\":\"hi\",\"instructions\":3}"));
}

test "omnivoice plugin: cloning, voice names and out-of-range pacing are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const plain = try wavOf(al, &pack, "{\"input\":\"hi there\"}");
    try testing.expectEqualSlices(u8, plain, try wavOf(al, &pack, "{\"input\":\"hi there\",\"voice\":\"default\",\"ref_audio\":\"\"}"));
    try testing.expectEqualStrings(no_cloning, try whyOf(&pack, "{\"input\":\"hi\",\"ref_audio\":\"UklGRg==\"}"));
    for ([_][]const u8{ "\"voice\":\"alloy\"", "\"speaker\":\"ryan\"", "\"voice\":7" }) |f|
        try testing.expectEqualStrings(no_voices, try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi\",{s}}}", .{f})));
    for ([_][]const u8{ "0.1", "5", "\"fast\"" }) |s|
        try testing.expectEqualStrings(bad_speed, try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi\",\"speed\":{s}}}", .{s})));
    for ([_][]const u8{ "0", "301", "\"2s\"" }) |d|
        try testing.expectEqualStrings(bad_duration, try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"hi\",\"duration\":{s}}}", .{d})));
    const long = try al.alloc(u8, 6000);
    @memset(long, 'a');
    try testing.expectEqualStrings(too_long, try whyOf(&pack, try std.fmt.allocPrint(al, "{{\"input\":\"{s}\"}}", .{long})));
}

test "omnivoice plugin: speed and duration size the speech" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    const slow = try wavOf(al, &pack, "{\"input\":\"hi there\",\"speed\":0.5}");
    const fast = try wavOf(al, &pack, "{\"input\":\"hi there\",\"speed\":2}");
    try testing.expect(fast.len < slow.len);
    const one = try wavOf(al, &pack, "{\"input\":\"hi there\",\"duration\":1}");
    const three = try wavOf(al, &pack, "{\"input\":\"hi there\",\"duration\":3}");
    try testing.expect(one.len < three.len);
    // 3 s of codes plus 0.1 s of padding each side, at most (silence removal only shortens).
    try testing.expect(three.len <= 44 + 2 * (3 * 24000 + 4800));
}

test "omnivoice plugin: speech past 30 s is generated in chunks after the first" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const al = arena.allocator();
    var pack = try MediaPack.open(al);
    defer pack.close();
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(al, "{\"input\":\"");
    for (0..40) |i| try body.print(al, "Sentence number {d} is here. ", .{i});
    try body.appendSlice(al, "\"}");
    try testing.expect(model.plan(.{ .text = body.items[10 .. body.items.len - 2] }).frames > 30 * text.frame_rate);
    const long = try wavOf(al, &pack, body.items);
    try testing.expect(long.len > 2 * 30 * 24000);
}
