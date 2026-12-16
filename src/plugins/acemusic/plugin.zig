//! ACE-Music-V1-Flash on the media table: `/v1/audio/music-generations` text-to-song and symbolic-score cover
//! (caption + lyrics or instrumental; optional `use_abc` score planning or `abc` score conditioning),
//! 48 kHz stereo 24-bit WAV, up to 10 minutes.
//!
//! Model by ACE Music (acemusic.ai), Apache-2.0: huggingface.co/ACE-Music/ACE-Music-V1-Flash.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const json_str = @import("../../sdk/util/json_text.zig");
const engine = @import("engine.zig");
const stages = @import("stages.zig");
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
    .extras = &extras,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

const Engine = struct {
    e: *engine.Engine,
    wav: []u8 = &.{},
    /// `,"abc":"…"` for the song's score, or empty.
    members: std.ArrayList(u8) = .empty,

    fn dropSong(self: *Engine) void {
        self.members.clearRetainingCapacity();
        gpa.free(self.wav);
        self.wav = &.{};
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const e = engine.Engine.load(io, gpa, ctx.model_dir.slice()) catch |err| {
        log.info("[acemusic] load failed: {s}\n", .{@errorName(err)});
        out.* = Verdict.refuse(.failed, "acemusic: the pack does not load");
        return null;
    };
    const self = gpa.create(Engine) catch {
        e.deinit();
        out.* = Verdict.refuse(.failed, "acemusic: out of memory");
        return null;
    };
    self.* = .{ .e = e };
    return self;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const self: *Engine = @ptrCast(@alignCast(ep));
    self.dropSong();
    self.members.deinit(gpa);
    self.e.deinit();
    gpa.destroy(self);
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

/// A request's fields, validated before any forward (strings borrow the body).
fn parse(b: *const job.Body) union(enum) { ok: engine.MusicRequest, bad: Verdict } {
    const none: []const u8 = "";
    if ((b.str("ref_audio") orelse none).len > 0)
        return .{ .bad = bad("'ref_audio' is not supported by ACE-Music-V1-Flash — it is an ACE-Step timbre field") };
    if ((b.str("src_audio") orelse none).len > 0)
        return .{ .bad = bad("'src_audio' is not supported by ACE-Music-V1-Flash — covers take an ABC score in 'abc'") };
    inline for (.{ "cover_strength", "cover_noise_strength", "track_classes" }) |f| if (b.get(f) != null)
        return .{ .bad = bad("'" ++ f ++ "' is an ACE-Step field; ACE-Music-V1-Flash covers use symbolic ABC scores ('abc')") };

    var task: engine.Task = .text2music;
    if (b.get("task") != null) {
        const t = b.str("task") orelse return .{ .bad = bad("'task' must be \"text2music\" or \"cover\" on ACE-Music-V1-Flash") };
        if (std.mem.eql(u8, t, "text2music")) {
            task = .text2music;
        } else if (std.mem.eql(u8, t, "cover")) {
            task = .cover;
        } else {
            return .{ .bad = bad("'task' must be \"text2music\" or \"cover\" on ACE-Music-V1-Flash") };
        }
    }

    var use_abc = false;
    if (b.get("use_abc")) |v| {
        if (v != .bool) return .{ .bad = bad("'use_abc' must be a boolean") };
        use_abc = v.bool;
    }

    const prompt = b.str("prompt") orelse return .{ .bad = bad("missing 'prompt' (style/genre/mood description)") };
    if (std.mem.trim(u8, prompt, " \t\r\n").len == 0) return .{ .bad = bad("empty 'prompt'") };
    const lyrics = b.str("lyrics") orelse "";
    const instrumental = b.flag("instrumental");
    if (job.instrumentalConflicts(instrumental, lyrics)) return .{ .bad = bad("'instrumental' is true but 'lyrics' is non-empty — send one or the other") };

    var abc_opt: ?[]const u8 = null;
    if (b.get("abc") != null) {
        const s = b.str("abc") orelse return .{ .bad = bad("'abc' must be a string") };
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len > 0) {
            if (task != .cover)
                return .{ .bad = bad("'abc' requires task \"cover\" on ACE-Music-V1-Flash") };
            if (trimmed.len > stages.MAX_ABC_BYTES)
                return .{ .bad = bad("'abc' exceeds the 32 KiB / 8192-token score limit") };
            if (std.mem.indexOf(u8, trimmed, "</abc>") != null)
                return .{ .bad = bad("'abc' must not contain '</abc>'") };
            if (std.mem.indexOf(u8, trimmed, "<|im_end|>") != null)
                return .{ .bad = bad("'abc' must not contain '<|im_end|>'") };
            if (stages.completedAbcPrefix(trimmed).len == 0)
                return .{ .bad = bad("'abc' needs a K: header and at least one complete bar") };
            abc_opt = trimmed;
        }
    }

    if (task == .cover and abc_opt == null)
        return .{ .bad = bad("task \"cover\" needs an ABC score in 'abc'") };

    var req: engine.MusicRequest = .{
        .caption = prompt,
        .lyrics = if (instrumental) "" else lyrics,
        .seed = b.uint("seed") orelse 42,
        .vocal_language = b.str("vocal_language") orelse "en",
        .steps = config.DEFAULT_STEPS,
        .task = task,
        .use_abc = use_abc or task == .cover,
        .abc = abc_opt,
    };
    if (b.get("duration_seconds") != null) {
        const d = b.float("duration_seconds") orelse return .{ .bad = bad("'duration_seconds' must be a number in [5,600]") };
        if (!(d >= config.MIN_SECONDS and d <= config.MAX_SECONDS)) return .{ .bad = bad("'duration_seconds' must be a number in [5,600]") };
        req.duration_seconds = d;
    }
    if (b.get("bpm") != null) {
        const v = b.whole("bpm") catch return .{ .bad = bad("'bpm' must be a whole number in [30,300]") };
        if (v.? < 30 or v.? > 300) return .{ .bad = bad("'bpm' must be a whole number in [30,300]") };
        req.bpm = @intCast(v.?);
    }
    inline for (.{ "keyscale", "timesignature" }) |f| if (b.get(f) != null) {
        const s = b.str(f) orelse return .{ .bad = bad("'" ++ f ++ "' must be a string") };
        const t = std.mem.trim(u8, s, " \t");
        if (t.len > 0) {
            if (std.mem.indexOfAny(u8, t, "\r\n") != null) return .{ .bad = bad("'" ++ f ++ "' must be one line") };
            @field(req, f) = t;
        }
    };
    if (b.get("steps") != null) {
        const v = b.whole("steps") catch return .{ .bad = bad("'steps' must be a whole number in [1,100]") };
        if (v.? < 1 or v.? > config.MAX_STEPS) return .{ .bad = bad("'steps' must be a whole number in [1,100]") };
        req.steps = @intCast(v.?);
    }
    return .{ .ok = req };
}

fn step(ep: *anyopaque, r: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const self: *Engine = @ptrCast(@alignCast(ep));
    var body = job.Body.parse(gpa, r.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    const req = switch (parse(&body)) {
        .ok => |q| q,
        .bad => |v| return v,
    };
    log.info("[acemusic] generating task={s} seed={d} steps={d} duration={?d} lyrics={d}ch use_abc={}\n", .{
        @tagName(req.task), req.seed, req.steps, req.duration_seconds, req.lyrics.len, req.use_abc,
    });
    const out = self.e.generate(gpa, req, job.progressOf(progress)) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.BadScore => bad("'abc' needs a K: header and at least one complete bar"),
        error.ScoreTooLong => bad("'abc' exceeds the 32 KiB / 8192-token score limit"),
        error.NoPlan => Verdict.refuse(.failed, "the model did not write a usable song plan in 5 tries (try another seed)"),
        error.NoMusic => Verdict.refuse(.failed, "the model wrote no music tokens (try another seed)"),
        else => job.failure(err, "music generation failed"),
    };
    defer if (out.abc) |t| gpa.free(t);
    if (job.latched()) |v| {
        gpa.free(out.wav);
        return v;
    }
    self.dropSong();
    self.wav = out.wav;
    if (out.abc) |score| {
        self.members.appendSlice(gpa, ",\"abc\":") catch {
            self.dropSong();
            return job.failure(error.OutOfMemory, "music generation failed");
        };
        json_str.appendJsonString(gpa, &self.members, score) catch {
            self.dropSong();
            return job.failure(error.OutOfMemory, "music generation failed");
        };
    }
    return .ok;
}

/// The ABC score the song was rendered from, beside the WAV in a streamed result.
fn extras(ep: *anyopaque, out: *abi.Str) callconv(.c) void {
    const self: *Engine = @ptrCast(@alignCast(ep));
    out.* = .of(self.members.items);
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const self: *Engine = @ptrCast(@alignCast(ep));
    if (self.wav.len == 0) return Verdict.refuse(.failed, "acemusic: no finished job to encode");
    out.* = .of(self.wav);
    return .ok;
}

// ── the tiny pack ──

/// Text-tower geometry of the tiny pack: 64 wide, 2 layers (a GDN layer, then attention), 32-wide heads (the GDN
/// kernel's minimum).
const TINY_TOWER =
    \\"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "full_attention_interval": 2,
    \\"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_value_heads": 2,
    \\"linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
    \\"rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
;

const T = sdk.tensors.Tensors;
const H = 64;

/// A Qwen3.5 layer's widths.
const Dims = struct {
    h: u64 = H,
    inter: u64 = 128,
    heads: u64 = 2,
    kv: u64 = 1,
    hd: u64 = 32,
    k_heads: u64 = 2,
    v_heads: u64 = 2,
    dk: u64 = 32,
    dv: u64 = 32,
};

/// One Qwen3.5 layer (the tiny geometry unless `d` says otherwise). `quiet` makes the residual-writing projections
/// (o_proj, out_proj, down_proj) near zero, so the layer passes its input through.
fn towerLayer(t: *T, comptime p: []const u8, i: usize, attention: bool, norm: f32, quiet: bool) !void {
    return layerAt(t, p, i, attention, norm, quiet, .{});
}

fn layerAt(t: *T, comptime p: []const u8, i: usize, attention: bool, norm: f32, quiet: bool, d: Dims) !void {
    const out_scale: f32 = if (quiet) 1e-3 else 0.1;
    try t.fill(p ++ "{d}.input_layernorm.weight", .{i}, &.{d.h}, .BF16, norm);
    try t.fill(p ++ "{d}.post_attention_layernorm.weight", .{i}, &.{d.h}, .BF16, norm);
    try t.rand(p ++ "{d}.mlp.gate_proj.weight", .{i}, &.{ d.inter, d.h }, .BF16, 0.1);
    try t.rand(p ++ "{d}.mlp.up_proj.weight", .{i}, &.{ d.inter, d.h }, .BF16, 0.1);
    try t.rand(p ++ "{d}.mlp.down_proj.weight", .{i}, &.{ d.h, d.inter }, .BF16, out_scale);
    if (attention) {
        try t.rand(p ++ "{d}.self_attn.q_proj.weight", .{i}, &.{ 2 * d.heads * d.hd, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.self_attn.k_proj.weight", .{i}, &.{ d.kv * d.hd, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.self_attn.v_proj.weight", .{i}, &.{ d.kv * d.hd, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.self_attn.o_proj.weight", .{i}, &.{ d.h, d.heads * d.hd }, .BF16, out_scale);
        try t.fill(p ++ "{d}.self_attn.q_norm.weight", .{i}, &.{d.hd}, .BF16, norm);
        try t.fill(p ++ "{d}.self_attn.k_norm.weight", .{i}, &.{d.hd}, .BF16, norm);
    } else {
        const conv = 2 * d.k_heads * d.dk + d.v_heads * d.dv;
        try t.rand(p ++ "{d}.linear_attn.in_proj_qkv.weight", .{i}, &.{ conv, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.linear_attn.in_proj_z.weight", .{i}, &.{ d.v_heads * d.dv, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.linear_attn.in_proj_a.weight", .{i}, &.{ d.v_heads, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.linear_attn.in_proj_b.weight", .{i}, &.{ d.v_heads, d.h }, .BF16, 0.1);
        try t.rand(p ++ "{d}.linear_attn.out_proj.weight", .{i}, &.{ d.h, d.v_heads * d.dv }, .BF16, out_scale);
        try t.rand(p ++ "{d}.linear_attn.conv1d.weight", .{i}, &.{ conv, 1, 4 }, .BF16, 0.3);
        try t.rand(p ++ "{d}.linear_attn.A_log", .{i}, &.{d.v_heads}, .BF16, 0.5);
        try t.rand(p ++ "{d}.linear_attn.dt_bias", .{i}, &.{d.v_heads}, .BF16, 0.5);
        try t.fill(p ++ "{d}.linear_attn.norm.weight", .{i}, &.{d.dv}, .BF16, 1);
    }
}

fn affine(t: *T, comptime p: []const u8, out: u64, in: u64) !void {
    try t.rand(p ++ ".weight", .{}, &.{ out, in }, .BF16, 0.1);
    try t.rand(p ++ ".bias", .{}, &.{out}, .BF16, 0.1);
}

/// A tiny random ACE-Music-V1-Flash, laid out as the published repo.
///
/// - The LM: three 64-wide layers (prelude, core, coda; the core is attention) at loop depth 2, over a byte
///   tokenizer with 16 music tokens. Its layers pass the residual through and its tied table is built so that
///   after a line break the plan closes at once (`</think>`; the request's duration is then written into it) and
///   the music stage writes music tokens, never a stop: the stages run end to end on random layers.
/// - The DiT: 64 wide, two layers with a refiner on the first, two-layer text towers over a byte tokenizer.
/// - The decoder at width 8 (the published one is 128).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const music = 16;
    const first_music = 261;
    const vocab = first_music + music;

    var lm = T.init(a, 51);
    const lp = "model.language_model.layers.";
    for (0..3) |i| try towerLayer(&lm, lp, i, i == 1, 0, true);
    try lm.fill("model.language_model.norm.weight", .{}, &.{H}, .BF16, 0);
    {
        // The tied table: "\n" points along channel 0, "</think>" far along it; music rows lean on channel 1.
        const rows = try a.alloc(f32, vocab * H);
        @memset(rows, 0);
        rows['\n' * H] = 1;
        rows[260 * H] = 10;
        var prng = std.Random.DefaultPrng.init(52);
        for (first_music..vocab) |r| {
            rows[r * H] = 0.5;
            rows[r * H + 1] = 1 + 0.2 * prng.random().float(f32);
        }
        try lm.values("model.language_model.embed_tokens.weight", .{}, &.{ vocab, H }, .BF16, rows);
    }
    var loop = T.init(a, 53);
    {
        const eye = try a.alloc(f32, H * H);
        @memset(eye, 0);
        for (0..H) |i| eye[i * H + i] = 1;
        try loop.values("projection.weight", .{}, &.{ H, H }, .BF16, eye);
        // softplus(0.5413) = 1: the write passes the hidden state; exp(-exp(5)) = 0: nothing is retained.
        try loop.fill("dt_bias", .{}, &.{H}, .BF16, 0.5413);
        try loop.fill("log_a", .{}, &.{H}, .BF16, 5);
    }

    var dit = T.init(a, 54);
    inline for (.{ "prompt_encoder", "lyrics_encoder" }) |enc| {
        try dit.rand(enc ++ ".embed_tokens.weight", .{}, &.{ 257, H }, .BF16, 0.5);
        try dit.fill(enc ++ ".norm.weight", .{}, &.{H}, .BF16, 1);
        for (0..2) |i| try towerLayer(&dit, enc ++ ".transformer.layers.", i, i == 1, 1, false);
    }
    try dit.rand("prompt_null_emb", .{}, &.{ 1, H }, .BF16, 0.5);
    try dit.rand("lyrics_null_emb", .{}, &.{ 1, H }, .BF16, 0.5);
    for (0..2) |i| try towerLayer(&dit, "model.transformer.layers.", i, i == 1, 1, false);
    try dit.rand("model.transformer.layers.0.refiner_key", .{}, &.{ 16, H }, .BF16, 0.5);
    try dit.rand("model.transformer.layers.0.refiner_value", .{}, &.{ 16, H }, .BF16, 0.5);
    try dit.values("model.transformer.layers.0.refiner_scale", .{}, &.{}, .F32, &.{0.5});
    try dit.fill("model.final_norm.weight", .{}, &.{H}, .BF16, 1);
    try dit.rand("model.embeddings.ace_music_token_embed.weight", .{}, &.{ music, 32 }, .BF16, 0.5);
    try dit.rand("model.embeddings.ace_music_token_proj.weight", .{}, &.{ H, 32 }, .BF16, 0.1);
    try dit.rand("model.embeddings.mask_embed.weight", .{}, &.{ 2, H }, .BF16, 0.5);
    try dit.rand("model.embeddings.time_embed.weight", .{}, &.{ 64, H }, .BF16, 0.5);
    try affine(&dit, "model.flow_head", 128, H);
    try affine(&dit, "model.lyric_proj", H, H);
    try affine(&dit, "model.prompt_proj", H, H);
    try affine(&dit, "model.src_proj", H, 128);
    try affine(&dit, "model.target_proj", H, 128);
    try affine(&dit, "model.t_embed.mlp.0", H, 256);
    try affine(&dit, "model.t_embed.mlp.2", H, H);
    try dit.rand("model.proj_in.weight", .{}, &.{ H, 4 * H, 1 }, .BF16, 0.1);
    try dit.rand("model.proj_in.bias", .{}, &.{H}, .BF16, 0.1);
    try dit.rand("model.proj_out.weight", .{}, &.{ H, H, 1 }, .BF16, 0.1);
    try dit.rand("model.proj_out.bias", .{}, &.{H}, .BF16, 0.1);
    try dit.rand("model.vocal_ref_encoder.null_token", .{}, &.{ 1, 1, H }, .BF16, 0.5);
    try dit.rand("silence_latents", .{}, &.{ 1, 64, 128 }, .F32, 0.5);

    // The decoder at width 8: channels 8w, 4w, 2w, w through the seven streams, the frequency bins as published.
    var dec = T.init(a, 55);
    const w: u64 = 8;
    try snake(&dec, "bottleneck_block.act", 128);
    try snake(&dec, "bottleneck_block.act2", 64 * w);
    try dec.rand("bottleneck_block.conv1.weight", .{}, &.{ 64 * w, 128 }, .F32, 0.05);
    try dec.rand("bottleneck_block.conv1.bias", .{}, &.{64 * w}, .F32, 0.05);
    try dec.rand("bottleneck_block.conv2.weight", .{}, &.{ 64 * w, 64 * w }, .F32, 0.05);
    try dec.rand("bottleneck_block.conv2.bias", .{}, &.{64 * w}, .F32, 0.05);
    try dec.rand("bottleneck_block.shortcut.weight", .{}, &.{ 64 * w, 128 }, .F32, 0.05);
    try dec.rand("bottleneck_block.shortcut.bias", .{}, &.{64 * w}, .F32, 0.05);
    try upBlock(&dec, "pre_split_block", 8, 8 * w, 16 * w, .{ 3, 3 });
    const streams = [_]struct { bins: u64, in: u64, out: u64, k: [2]u64 }{
        .{ .bins = 8, .in = 8, .out = 8, .k = .{ 4, 4 } },    .{ .bins = 16, .in = 8, .out = 4, .k = .{ 4, 4 } },
        .{ .bins = 32, .in = 4, .out = 4, .k = .{ 3, 4 } },   .{ .bins = 64, .in = 4, .out = 4, .k = .{ 3, 4 } },
        .{ .bins = 128, .in = 4, .out = 2, .k = .{ 3, 8 } },  .{ .bins = 512, .in = 2, .out = 2, .k = .{ 3, 4 } },
        .{ .bins = 1024, .in = 2, .out = 1, .k = .{ 3, 4 } },
    };
    inline for (streams, 0..) |st, i| try upBlock(&dec, std.fmt.comptimePrint("decoder_stream.{d}", .{i}), st.bins, st.in * w, st.out * w, st.k);
    try dec.rand("output_conv.weight", .{}, &.{ 2, 7, 7, w }, .F32, 0.05);
    try dec.rand("output_conv.bias", .{}, &.{2}, .F32, 0.01);

    var lm_specials: std.ArrayList(sdk.byte_tokenizer.Special) = .empty;
    try lm_specials.appendSlice(a, &.{
        .{ .id = 256, .content = "<|endoftext|>" }, .{ .id = 257, .content = "<|im_start|>" },
        .{ .id = 258, .content = "<|im_end|>" },    .{ .id = 259, .content = "<think>" },
        .{ .id = 260, .content = "</think>" },
    });
    for (0..music) |i| try lm_specials.append(a, .{ .id = @intCast(first_music + i), .content = try std.fmt.allocPrint(a, "<|{d:0>5}|>", .{i}) });

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = "{\"model\": \"ace-music-v1-flash\", \"components\": {}}" },
            .{ .name = "lm/config.json", .bytes = "{\"text_config\": {" ++ TINY_TOWER_LM ++ "}}" },
            .{ .name = "lm/tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, lm_specials.items) },
            .{ .name = "lm/model.safetensors", .bytes = try lm.bytes() },
            .{ .name = "lm/loop/config.json", .bytes = "{\"layout\": [1, 1, 1], \"depth\": 2, \"injection\": \"orthoinj\", \"ortho_eps\": 1e-06}" },
            .{ .name = "lm/loop/weights.safetensors", .bytes = try loop.bytes() },
            .{ .name = "dit/config.json", .bytes = "{\"patch_size\": 1, \"tower\": {" ++ TINY_TOWER ++ "}, \"text_tower\": {" ++ TINY_TOWER ++
                "}, \"sampler\": {\"cfg_scale\": 1.0, \"shift\": 1.0}}" },
            .{ .name = "dit/tokenizer/tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{.{ .id = 256, .content = "<|endoftext|>" }}) },
            .{ .name = "dit/weights.safetensors", .bytes = try dit.bytes() },
            .{ .name = "decoder/config.json", .bytes = "{\"width\": 8, \"latent_channels\": 128, \"fft_size\": 4096, \"hop_size\": 480, \"samples_per_latent\": 1920, \"chunk_frames\": 128, \"chunk_overlap\": 32}" },
            .{ .name = "decoder/weights.safetensors", .bytes = try dec.bytes() },
        }),
        .body = "{\"prompt\":\"lofi piano\",\"instrumental\":true,\"duration_seconds\":5,\"steps\":2,\"seed\":3}",
    };
}

/// For tests: the tiny pack written into `tmp`; its absolute root (owned by `a`).
pub fn stageTinyPack(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]const u8 {
    const fx = try conformanceFixture(a);
    for (fx.files) |f| {
        if (std.fs.path.dirname(f.name)) |d| try tmp.dir.createDirPath(std.testing.io, d);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = f.name, .data = f.bytes });
    }
    const buf = try a.alloc(u8, std.fs.max_path_bytes);
    return buf[0..try tmp.dir.realPath(std.testing.io, buf)];
}

/// For tests: the tiny pack with its LM at the fused GDN kernels' geometry (256 wide; GDN 8 heads of 128, the
/// published head width; the core, layer 1, is attention) and live (not pass-through) layers; its root.
pub fn stageKernelLmPack(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]const u8 {
    const root = try stageTinyPack(a, tmp);
    const d: Dims = .{ .h = 256, .inter = 512, .hd = 128, .k_heads = 8, .v_heads = 8, .dk = 128, .dv = 128 };
    var lm = T.init(a, 61);
    for (0..3) |i| try layerAt(&lm, "model.language_model.layers.", i, i == 1, 0, false, d);
    try lm.fill("model.language_model.norm.weight", .{}, &.{d.h}, .BF16, 0);
    try lm.rand("model.language_model.embed_tokens.weight", .{}, &.{ 277, d.h }, .BF16, 0.5);
    var loop = T.init(a, 62);
    try loop.rand("projection.weight", .{}, &.{ d.h, d.h }, .BF16, 0.05);
    try loop.fill("dt_bias", .{}, &.{d.h}, .BF16, 0.5413);
    try loop.fill("log_a", .{}, &.{d.h}, .BF16, -1);
    const cfg = "{\"text_config\": {" ++
        \\"hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 3, "full_attention_interval": 2,
        \\"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "linear_num_value_heads": 8,
        \\"linear_num_key_heads": 8, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        \\"rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        \\"vocab_size": 277, "eos_token_id": 256, "tie_word_embeddings": true
    ++ "}}";
    for ([_]struct { []const u8, []const u8 }{
        .{ "lm/config.json", cfg },
        .{ "lm/model.safetensors", try lm.bytes() },
        .{ "lm/loop/weights.safetensors", try loop.bytes() },
    }) |f| try tmp.dir.writeFile(std.testing.io, .{ .sub_path = f[0], .data = f[1] });
    return root;
}

/// For tests: a drafter for `stageKernelLmPack`'s LM in `drafter/` under `root` (two layers at width 128, taps over
/// the LM's four visits).
pub fn stageDrafter(a: std.mem.Allocator, tmp: *std.testing.TmpDir) !void {
    const h: u64 = 128;
    const hd: u64 = 64;
    var t = T.init(a, 71);
    inline for (0..2) |i| {
        const p = std.fmt.comptimePrint("layers.{d}.", .{i});
        try t.fill(p ++ "input_layernorm.weight", .{}, &.{h}, .BF16, 1);
        try t.fill(p ++ "post_attention_layernorm.weight", .{}, &.{h}, .BF16, 1);
        try t.rand(p ++ "self_attn.q_proj.weight", .{}, &.{ 2 * hd, h }, .BF16, 0.1);
        try t.rand(p ++ "self_attn.k_proj.weight", .{}, &.{ hd, h }, .BF16, 0.1);
        try t.rand(p ++ "self_attn.v_proj.weight", .{}, &.{ hd, h }, .BF16, 0.1);
        try t.rand(p ++ "self_attn.o_proj.weight", .{}, &.{ h, 2 * hd }, .BF16, 0.1);
        try t.fill(p ++ "self_attn.q_norm.weight", .{}, &.{hd}, .BF16, 1);
        try t.fill(p ++ "self_attn.k_norm.weight", .{}, &.{hd}, .BF16, 1);
        try t.rand(p ++ "mlp.gate_proj.weight", .{}, &.{ 256, h }, .BF16, 0.1);
        try t.rand(p ++ "mlp.up_proj.weight", .{}, &.{ 256, h }, .BF16, 0.1);
        try t.rand(p ++ "mlp.down_proj.weight", .{}, &.{ h, 256 }, .BF16, 0.1);
    }
    try t.rand("embed_tokens.weight", .{}, &.{ 277, h }, .BF16, 0.5);
    try t.rand("fc.weight", .{}, &.{ h, 5 * 256 }, .BF16, 0.05);
    try t.fill("hidden_norm.weight", .{}, &.{h}, .BF16, 1);
    try t.fill("norm.weight", .{}, &.{h}, .BF16, 1);
    try t.rand("lm_head.weight", .{}, &.{ 277, h }, .BF16, 0.5);
    try t.rand("markov_head.markov_w1.weight", .{}, &.{ 277, 64 }, .BF16, 0.5);
    try t.rand("markov_head.markov_w2.weight", .{}, &.{ 277, 64 }, .BF16, 0.5);
    const cfg =
        \\{"model_type": "qwen3", "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
        \\"num_key_value_heads": 1, "head_dim": 64, "rms_norm_eps": 1e-06, "block_size": 8, "mask_token_id": 270,
        \\"markov_rank": 64, "markov_head_type": "vanilla", "hidden_act": "silu", "target_layer_ids": [0, 1, 2, 3, 3],
        \\"target_layer_ids_by_depth": {"2": [0, 1, 2, 3, 3]}, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}}
    ;
    try tmp.dir.createDirPath(std.testing.io, "drafter");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "drafter/config.json", .data = cfg });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "drafter/model.safetensors", .data = try t.bytes() });
}

/// The LM's text config: the tiny tower over 3 layers (the core, layer 1, is attention).
const TINY_TOWER_LM =
    \\"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3, "full_attention_interval": 2,
    \\"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "linear_num_value_heads": 2,
    \\"linear_num_key_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
    \\"rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    \\"vocab_size": 277, "eos_token_id": 256, "tie_word_embeddings": true
;

fn snake(t: *T, comptime p: []const u8, n: u64) !void {
    try t.fill(p ++ ".alpha", .{}, &.{n}, .F32, 1);
    try t.fill(p ++ ".inverse_beta", .{}, &.{n}, .F32, 1);
}

/// A residual upsampling block (`act` per frequency bin, `conv1` 3x3, `projection` 1x1, `transposed_conv`).
fn upBlock(t: *T, comptime p: []const u8, bins: u64, in: u64, out: u64, k: [2]u64) !void {
    try snake(t, p ++ ".act", bins);
    try t.rand(p ++ ".conv1.weight", .{}, &.{ out, 3, 3, in }, .F32, 0.05);
    try t.rand(p ++ ".conv1.bias", .{}, &.{out}, .F32, 0.01);
    try t.rand(p ++ ".projection.weight", .{}, &.{ out, in }, .F32, 0.05);
    try t.rand(p ++ ".projection.bias", .{}, &.{out}, .F32, 0.01);
    try t.rand(p ++ ".transposed_conv.weight", .{}, &.{ out, k[0], k[1], out }, .F32, 0.05);
    try t.rand(p ++ ".transposed_conv.bias", .{}, &.{out}, .F32, 0.01);
}

// ── tests ──

const testing = std.testing;

test "acemusic plugin: a request is validated before any forward, by name" {
    inline for (.{
        .{ "{\"prompt\":\"p\",\"ref_audio\":\"AAAA\"}", "'ref_audio' is not supported by ACE-Music-V1-Flash — it is an ACE-Step timbre field" },
        .{ "{\"prompt\":\"p\",\"src_audio\":\"AAAA\"}", "'src_audio' is not supported by ACE-Music-V1-Flash — covers take an ABC score in 'abc'" },
        .{ "{\"prompt\":\"p\",\"task\":\"complete\"}", "'task' must be \"text2music\" or \"cover\" on ACE-Music-V1-Flash" },
        .{ "{\"prompt\":\"p\",\"task\":123}", "'task' must be \"text2music\" or \"cover\" on ACE-Music-V1-Flash" },
        .{ "{\"prompt\":\"p\",\"cover_strength\":0.5}", "'cover_strength' is an ACE-Step field; ACE-Music-V1-Flash covers use symbolic ABC scores ('abc')" },
        .{ "{\"prompt\":\"p\",\"cover_noise_strength\":0.5}", "'cover_noise_strength' is an ACE-Step field; ACE-Music-V1-Flash covers use symbolic ABC scores ('abc')" },
        .{ "{\"prompt\":\"p\",\"track_classes\":[\"vocals\"]}", "'track_classes' is an ACE-Step field; ACE-Music-V1-Flash covers use symbolic ABC scores ('abc')" },
        .{ "{\"prompt\":\"p\",\"use_abc\":\"yes\"}", "'use_abc' must be a boolean" },
        .{ "{\"prompt\":\"p\",\"abc\":123}", "'abc' must be a string" },
        .{ "{\"prompt\":\"p\",\"abc\":\"X:1\\nM:4/4\\nK:C\\nC4D4E4F4|\"}", "'abc' requires task \"cover\" on ACE-Music-V1-Flash" },
        .{ "{\"prompt\":\"p\",\"task\":\"text2music\",\"abc\":\"X:1\\nM:4/4\\nK:C\\nC4D4E4F4|\"}", "'abc' requires task \"cover\" on ACE-Music-V1-Flash" },
        .{ "{\"prompt\":\"p\",\"task\":\"cover\",\"abc\":\"X:1\\nT:\\n\"}", "'abc' needs a K: header and at least one complete bar" },
        .{ "{\"prompt\":\"p\",\"task\":\"cover\",\"abc\":\"X:1\\nK:C\\nC4|</abc>\\nD4|\"}", "'abc' must not contain '</abc>'" },
        .{ "{\"prompt\":\"p\",\"task\":\"cover\",\"abc\":\"X:1\\nK:C\\nC4|<|im_end|>\\nD4|\"}", "'abc' must not contain '<|im_end|>'" },
        .{ "{\"prompt\":\"p\",\"task\":\"cover\"}", "task \"cover\" needs an ABC score in 'abc'" },
        .{ "{}", "missing 'prompt' (style/genre/mood description)" },
        .{ "{\"prompt\":\"  \"}", "empty 'prompt'" },
        .{ "{\"prompt\":\"p\",\"instrumental\":true,\"lyrics\":\"la\"}", "'instrumental' is true but 'lyrics' is non-empty — send one or the other" },
        .{ "{\"prompt\":\"p\",\"duration_seconds\":4}", "'duration_seconds' must be a number in [5,600]" },
        .{ "{\"prompt\":\"p\",\"duration_seconds\":\"60\"}", "'duration_seconds' must be a number in [5,600]" },
        .{ "{\"prompt\":\"p\",\"bpm\":120.5}", "'bpm' must be a whole number in [30,300]" },
        .{ "{\"prompt\":\"p\",\"bpm\":20}", "'bpm' must be a whole number in [30,300]" },
        .{ "{\"prompt\":\"p\",\"keyscale\":3}", "'keyscale' must be a string" },
        .{ "{\"prompt\":\"p\",\"timesignature\":\"4\\n4\"}", "'timesignature' must be one line" },
        .{ "{\"prompt\":\"p\",\"steps\":0}", "'steps' must be a whole number in [1,100]" },
    }) |c| {
        var b = job.Body.parse(testing.allocator, c[0]).?;
        defer b.deinit();
        try testing.expectEqualStrings(c[1], parse(&b).bad.why.slice());
    }
    var b = job.Body.parse(testing.allocator, "{\"prompt\":\"p\",\"bpm\":96,\"keyscale\":\" A minor \",\"duration_seconds\":61.5}").?;
    defer b.deinit();
    const r = parse(&b).ok;
    try testing.expectEqual(@as(?u32, 96), r.bpm);
    try testing.expectEqualStrings("A minor", r.keyscale.?);
    try testing.expectEqual(@as(?f64, 61.5), r.duration_seconds);
    try testing.expectEqual(@as(u32, config.DEFAULT_STEPS), r.steps);
    try testing.expect(!r.use_abc);

    var cov = job.Body.parse(testing.allocator, "{\"prompt\":\"jazz\",\"task\":\"cover\",\"abc\":\"X:1\\nM:4/4\\nK:C\\nC<D E>F|\"}").?;
    defer cov.deinit();
    const cr = parse(&cov).ok;
    try testing.expectEqual(engine.Task.cover, cr.task);
    try testing.expect(cr.use_abc);
    try testing.expectEqualStrings("X:1\nM:4/4\nK:C\nC<D E>F|", cr.abc.?);

    var big_json: std.ArrayList(u8) = .empty;
    defer big_json.deinit(testing.allocator);
    try big_json.appendSlice(testing.allocator, "{\"prompt\":\"jazz\",\"task\":\"cover\",\"abc\":\"X:1\\nK:C\\n");
    for (0..(stages.MAX_ABC_BYTES / 3) + 2) |_| try big_json.appendSlice(testing.allocator, "C4|");
    try big_json.appendSlice(testing.allocator, "\"}");
    var big = job.Body.parse(testing.allocator, big_json.items).?;
    defer big.deinit();
    try testing.expectEqualStrings("'abc' exceeds the 32 KiB / 8192-token score limit", parse(&big).bad.why.slice());
}

test "acemusic plugin: a seeded song on the tiny pack is a deterministic 24-bit stereo WAV of the asked length" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("RIFF", first[0..4]);
    // 5 s at 25 Hz = 125 latents x 1920 samples, 6 bytes a stereo frame.
    try testing.expectEqual(@as(usize, 44 + 125 * 1920 * 6), first.len);
    try testing.expectEqualSlices(u8, first, (try pack.run(pack.fx.body)).ok);

    // Symbolic ABC cover returns a deterministic WAV and exposes the score on MediaTable.extras.
    const cover_body = "{\"prompt\":\"jazz\",\"task\":\"cover\",\"instrumental\":true,\"duration_seconds\":5,\"steps\":2,\"seed\":3,\"abc\":\"X:1\\nM:4/4\\nK:C\\nC4D4E4F4|\"}";
    const cover_wav = try arena.allocator().dupe(u8, (try pack.run(cover_body)).ok);
    try testing.expectEqualStrings("RIFF", cover_wav[0..4]);
    try testing.expectEqual(@as(usize, 44 + 125 * 1920 * 6), cover_wav.len);
    var ext: abi.Str = .{};
    table.extras.?(pack.engine, &ext);
    try testing.expectEqualStrings(",\"abc\":\"X:1\\nM:4/4\\nK:C\\nC4D4E4F4|\\n\"", ext.slice());
    try testing.expectEqualSlices(u8, cover_wav, (try pack.run(cover_body)).ok);
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());
