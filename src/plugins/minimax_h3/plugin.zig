//! MiniMax-H3 text-to-audio-video on the media table (`/v1/video/generations`): FL2VA keyframes, REF2VA references,
//! the Turbo LoRA, chained windows and FastH3 Omni's PDD student. The request surface is NARROWER than LTX's: no CFG
//! scale and no pipeline mode, frames on a 17k+5 ladder; anything this backend cannot honor is a named refusal. The
//! result is the response's JSON members (24 fps RGB, 32 kHz stereo PCM16).

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const ops = @import("../../mlx/ops.zig");
const lora = @import("../../sdk/weights/lora.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");
const video_out = @import("../../sdk/media/video_out.zig");
const frame_in = @import("../../sdk/media/frame_in.zig");
const wav = @import("../../sdk/media/wav.zig");
const h3 = @import("h3.zig");
const vsa = @import("vsa.zig");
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
    .set_loras = &setLoras,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const A = mlx.mlx_array;

const Engine = struct {
    model_dir: []u8,
    stream: mlx.mlx_stream,
    owns_stream: bool,
    machine: abi.Machine,
    geometry: h3.Geometry,
    /// The REF2VA partition (the pack's declared tasks; its files are the FL2VA ones).
    supports_refs: bool,
    supports_fl2va: bool,
    realita: bool,
    /// A pack declaring ref2va without t2va (FastH3 Omni) needs an image or video reference on every request.
    supports_t2va: bool,
    pdd: ?h3.Pdd,
    vsa: ?vsa.Contract,
    /// The text encoder and DiT kept loaded between requests while memory allows.
    resident: h3.Resident,
    /// The request's style LoRAs (`set_loras`), stacked with Turbo inside `generate`.
    lora_paths: [lora.MAX_LORAS][]u8 = undefined,
    lora_scales: [lora.MAX_LORAS]f32 = undefined,
    lora_n: usize = 0,
    result: []u8 = &.{},

    fn freeLoras(e: *Engine) void {
        for (e.lora_paths[0..e.lora_n]) |p| gpa.free(p);
        e.lora_n = 0;
    }

    fn path(e: *const Engine, comptime name: []const u8) ![]u8 {
        return std.fmt.allocPrint(gpa, "{s}/" ++ name, .{e.model_dir});
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    var buf: [1 << 20]u8 = undefined;
    var why: Verdict = .{};
    const cfg = ctx.dir.readFile("config.json", &buf, &why) orelse "{}";
    const fail = struct {
        fn named(o: *Verdict, err: anyerror) ?*anyopaque {
            o.* = Verdict.named(.failed, @errorName(err));
            return null;
        }
    }.named;
    const geometry = config.geometry(gpa, cfg) catch |err| return fail(out, err);
    const pdd = h3.Pdd.fromConfig(gpa, cfg) catch |err| return fail(out, err);
    const contract = vsa.Contract.fromConfig(gpa, cfg) catch |err| return fail(out, err);
    const realita = config.declaresTask(gpa, cfg, "refa2v");
    if (realita and (pdd != null or contract != null or geometry.two_time != null)) return fail(out, error.InvalidRealitaConfig);
    const e = gpa.create(Engine) catch return fail(out, error.OutOfMemory);
    const owns = ctx.stream.ctx == null;
    e.* = .{
        .model_dir = gpa.dupe(u8, ctx.model_dir.slice()) catch {
            gpa.destroy(e);
            return fail(out, error.OutOfMemory);
        },
        .stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx },
        .owns_stream = owns,
        .machine = if (ctx.machine) |m| m.* else .{},
        .geometry = geometry,
        .realita = realita,
        .supports_fl2va = config.declaresTask(gpa, cfg, "fl2va"),
        .supports_refs = realita or config.declaresTask(gpa, cfg, "ref2va"),
        .supports_t2va = config.declaresTask(gpa, cfg, "t2va"),
        .pdd = pdd,
        .vsa = contract,
        .resident = h3.Resident.init(gpa),
    };
    e.resident.owner = e;
    h3.registerResident(&e.resident);
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    h3.unregisterResident(&e.resident);
    _ = e.resident.release();
    e.freeLoras();
    gpa.free(e.result);
    gpa.free(e.model_dir);
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.stream);
    gpa.destroy(e);
}

/// The request's adapters, proven HERE: the DiT loads per request, so `loadFile`'s own check would be reached minutes
/// into a generation. They stack with Turbo, which `generate` puts first.
fn setLoras(ep: *anyopaque, loras: abi.Span(abi.Lora)) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.freeLoras();
    for (loras.slice()) |l| {
        lora.validatePath(l.path.slice()) catch return Verdict.refuse(.unsupported, "'lora_paths' must be absolute paths to readable .safetensors files");
        e.lora_paths[e.lora_n] = gpa.dupe(u8, l.path.slice()) catch return Verdict.refuse(.busy, "out of memory");
        e.lora_scales[e.lora_n] = l.scale;
        e.lora_n += 1;
    }
    return .ok;
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

/// `default` when omitted, else held to [lo, hi] before any cast.
fn stepsIn(b: *const job.Body, default: u32, lo: u32, hi: u32) ?u32 {
    const v = b.get("steps") orelse return default;
    const n: i64 = switch (v) {
        .integer => |i| i,
        .null => return default,
        else => return null,
    };
    return if (n < lo or n > hi) null else @intCast(n);
}

fn validDimension(b: *const job.Body, key: []const u8) bool {
    if (b.get(key) == null) return true;
    const value = b.uint(key) orelse return false;
    return value != 0 and value <= std.math.maxInt(u32);
}

fn u32Field(b: *const job.Body, key: []const u8, default: u32) u32 {
    return @intCast(@min(b.uint(key) orelse default, std.math.maxInt(u32)));
}

/// `key` holds a value (absent and null are unset).
fn fieldSet(b: *const job.Body, key: []const u8) bool {
    const v = b.get(key) orelse return false;
    return v != .null;
}

fn pm1Frame(bytes: []const u8, h: u32, w: u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) ?A {
    return frame_in.pm1(gpa, bytes, h, w, dt, s);
}

const Keyframes = struct {
    buf: [2]h3.Keyframe = undefined,
    n: usize = 0,

    fn deinit(k: *Keyframes) void {
        for (k.buf[0..k.n]) |kf| {
            _ = mlx.mlx_array_free(kf.pixels);
        }
    }
};

/// FL2VA keyframes: first = the geometry anchor (bf16), last = f32, both cover-cropped to the canvas. NOT graceful:
/// the user asked for THIS frame.
fn keyframes(b: *const job.Body, width: u32, height: u32, s: mlx.mlx_stream, out: *Keyframes) ?Verdict {
    inline for (.{ .{ "first_frame_image", h3.KeyframeAnchor.first, mlx.mlx_dtype.bfloat16 }, .{ "last_frame_image", h3.KeyframeAnchor.last, mlx.mlx_dtype.float32 } }) |k| {
        if (b.str(k[0])) |b64| if (b64.len > 0) {
            const bytes = job.imageUpload(gpa, b64) catch return bad("keyframe image is not valid base64");
            defer gpa.free(bytes);
            const undecodable = bad("keyframe image could not be decoded (PNG/JPEG expected)");
            const pixels = pm1Frame(bytes, height, width, k[2], s) orelse return undecodable;
            out.buf[out.n] = .{ .anchor = k[1], .pixels = pixels };
            out.n += 1;
            log.info("[video] minimax-h3 {s} keyframe conditioning engaged ({d}x{d})\n", .{ @tagName(k[1]), width, height });
        };
    }
    return null;
}

/// A reference WAV as the audio VAE reads it: 32 kHz stereo interleaved.
fn wav32kStereo(b64: []const u8) ![]f32 {
    const bytes = try job.base64Decode(gpa, b64);
    defer gpa.free(bytes);
    const dec = try wav.decode(gpa, bytes);
    defer gpa.free(dec.pcm);
    const stereo = try wav.toStereoInterleaved(gpa, dec.pcm, dec.channels);
    defer gpa.free(stereo);
    return wav.resampleLinear(gpa, stereo, 2, dec.sample_rate, @import("audio.zig").SAMPLE_RATE);
}

const Drive = struct {
    stereo: []f32,
    pcm: []u8,

    // The overlap belongs to both encodes. Round the absolute position once, never accumulate hop lengths.
    fn window(self: Drive, index: u32, shape: h3.TemporalShape) !A {
        const start = frameSamples(index * (shape.frame_count - 1));
        const end = @min(self.stereo.len / 2, start + frameSamples(shape.frame_count), self.pcm.len / 4);
        return planarStereo(self.stereo[@min(start, end) * 2 .. end * 2], h3.audio_mod.outputSamples(shape.audio_t), false);
    }

    fn history(self: Drive, index: u32, shape: h3.TemporalShape) !A {
        const start = frameSamples(index * (shape.frame_count - 1) - h3.geometry.VAE_CLIP);
        const count = h3.audio_mod.outputSamples(h3.geometry.HISTORY_AUDIO_T);
        const end = @min(self.stereo.len / 2, start + count, self.pcm.len / 4);
        return planarStereo(self.stereo[@min(start, end) * 2 .. end * 2], count, false);
    }

    fn deinit(self: Drive) void {
        gpa.free(self.stereo);
        gpa.free(self.pcm);
    }
};

fn frameSamples(frames: u32) usize {
    return (@as(usize, frames) * h3.audio_mod.SAMPLE_RATE + h3.FPS / 2) / h3.FPS;
}

/// Filter the complete track before selecting VAE windows so every overlap shares the same filter phase.
fn sincStereo(input: []const f32, channels: u16, rate: u32) ![]f32 {
    const plane = try gpa.alloc(f32, input.len / channels);
    defer gpa.free(plane);
    const target = h3.audio_mod.SAMPLE_RATE;
    const n = (plane.len * target + rate - 1) / rate;
    const result = try gpa.alloc(f32, 2 * n);
    errdefer gpa.free(result);
    for (0..channels) |ch| {
        for (plane, 0..) |*v, i| v.* = input[i * channels + ch];
        const filtered = try wav.resampleSinc(gpa, plane, rate, target);
        defer gpa.free(filtered);
        for (filtered, 0..) |v, i| {
            result[i * 2 + ch] = v;
            if (channels == 1) result[i * 2 + 1] = v;
        }
    }
    return result;
}

fn drivingTrack(b64: []const u8, requested: u32, delivered: u32, sinc: bool) !Drive {
    const rate = h3.audio_mod.SAMPLE_RATE;
    const hop = h3.audio_mod.HOP_LENGTH;
    const want = frameSamples(delivered);
    const minimum = frameSamples(requested);
    const bytes = try job.base64Decode(gpa, b64);
    defer gpa.free(bytes);
    const dec = try wav.decodeComplete(gpa, bytes);
    defer gpa.free(dec.pcm);
    if (dec.channels > 2 or dec.pcm.len == 0) return error.BadWav;
    const have = dec.pcm.len / dec.channels * rate / dec.sample_rate;
    if (have + hop < minimum or have > want + hop) return error.Duration;
    for (dec.pcm) |*sample| {
        if (!std.math.isFinite(sample.*)) return error.BadWav;
        sample.* = std.math.clamp(sample.*, -1, 1);
    }
    const pcm = blk: {
        const stereo = try wav.toStereoInterleaved(gpa, dec.pcm, dec.channels);
        defer gpa.free(stereo);
        break :blk try wav.resampleLinear(gpa, stereo, 2, dec.sample_rate, rate);
    };
    errdefer gpa.free(pcm);

    // Mux to picture duration. Only the encoder input ends on a whole 25 ms hop.
    const out = try gpa.alloc(u8, want * 4);
    errdefer gpa.free(out);
    @memset(out, 0);
    const samples = pcm[0..@min(pcm.len, want * 2)];
    for (samples, 0..) |x, i| std.mem.writeInt(i16, out[2 * i ..][0..2], @intFromFloat(@min(32767, @round(x * 32768))), .little);
    if (!sinc or dec.sample_rate == rate) return .{ .pcm = out, .stereo = pcm };
    const filtered = try sincStereo(dec.pcm, dec.channels, dec.sample_rate);
    gpa.free(pcm);
    return .{ .pcm = out, .stereo = filtered };
}

/// `[2, L]` f32 from interleaved stereo: the channels ride the batch axis.
fn planar(pcm: []const f32) !A {
    return planarSized(pcm, null);
}

fn planarSized(pcm: []const f32, driving_frames: ?usize) !A {
    return planarStereo(pcm, driving_frames orelse pcm.len / 2, driving_frames != null);
}

fn planarStereo(pcm: []const f32, frames: usize, collapse: bool) !A {
    const p = try gpa.alloc(f32, frames * 2);
    defer gpa.free(p);
    const n = @min(frames, pcm.len / 2);
    @memset(p[n..frames], 0);
    @memset(p[frames + n ..], 0);
    for (0..n) |i| {
        p[i] = pcm[i * 2];
        p[frames + i] = pcm[i * 2 + 1];
    }
    // Realita expands mono *after* encoding. Reference tracks always need two channels.
    const mono = collapse and std.mem.eql(f32, p[0..n], p[frames..][0..n]);
    return mlx.mlx_array_new_data(p.ptr, &[_]c_int{ if (mono) 1 else 2, @intCast(frames) }, 2, .float32);
}

/// Every `stride`-th frame at `th`x`tw`: `[1,3,T,H,W]` for the VAE (`cat_axis` 2) or `[n,3,H,W]` for the tower (0).
fn videoFrames(frames: []const []u8, th: u32, tw: u32, stride: u32, cat_axis: c_int, s: mlx.mlx_stream) !?A {
    var g = ops.Graph.init(gpa, s);
    defer g.deinit();
    var parts: std.ArrayList(A) = .empty;
    defer parts.deinit(gpa);
    var i: usize = 0;
    while (i < frames.len) : (i += stride) {
        const f = g.adopt(pm1Frame(frames[i], th, tw, .bfloat16, s) orelse return null) catch return null;
        try parts.append(gpa, if (cat_axis == 2) f else try g.reshape(f, &.{ 1, 3, @intCast(th), @intCast(tw) }));
    }
    if (parts.items.len == 0) return null;
    return g.escape(try g.concat(parts.items, cat_axis));
}

fn badRefImage(req: *const abi.Request, index: usize) Verdict {
    return req.refuseFmt(.unsupported, "a 'ref_images' entry could not be decoded (PNG/JPEG expected)", "could not decode 'ref_images'[{d}] (PNG/JPEG expected)", .{index});
}

fn badRefVideo(req: *const abi.Request, index: usize) Verdict {
    return req.refuseFmt(.unsupported, "a 'ref_videos' frame could not be decoded (PNG/JPEG expected)", "could not decode a 'ref_videos'[{d}] frame (PNG/JPEG expected)", .{index});
}

fn listLen(b: *const job.Body, key: []const u8) usize {
    const v = b.get(key) orelse return 0;
    return if (v == .array) v.array.items.len else 0;
}

/// The REF2VA references decoded into `out` in `resolveRefs` order; a reference the server cannot use is a named
/// refusal, never dropped (the generation would succeed and ignore what the user asked it to follow).
fn references(req: *const abi.Request, b: *const job.Body, gen_w: u32, gen_h: u32, gen_frames: u32, chained: bool, voice_ref: bool, s: mlx.mlx_stream, out: *std.ArrayList(h3.RefMedia)) !?Verdict {
    const mode: h3.RefImageSizing = blk: {
        const raw = b.str("ref_image_size") orelse break :blk .match;
        if (std.mem.eql(u8, raw, "match")) break :blk .match;
        if (std.mem.eql(u8, raw, "max")) break :blk .max;
        return bad("'ref_image_size' must be \"match\" or \"max\"");
    };
    if (h3.refCountReject(listLen(b, "ref_images"), listLen(b, "ref_videos"), listLen(b, "ref_audios"), chained)) |why|
        return Verdict.named(.unsupported, why.message());
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var images: std.ArrayList([]u8) = .empty;
    var videos: std.ArrayList([][]u8) = .empty;
    var tracks: std.ArrayList(?[]f32) = .empty;
    var audios: std.ArrayList([]f32) = .empty;
    defer for (tracks.items) |t| if (t) |x| gpa.free(x);
    defer for (audios.items) |x| gpa.free(x);

    if (b.get("ref_images")) |v| if (v == .array) for (v.array.items, 0..) |item, i| {
        if (item != .string) return bad("'ref_images' must be an array of base64 PNG/JPEG strings");
        const bytes = job.imageUpload(a, item.string) catch return req.refuseFmt(.unsupported, "a 'ref_images' entry is not valid base64", "'ref_images'[{d}] is not valid base64", .{i});
        try images.append(a, bytes);
    };
    if (b.get("ref_videos")) |v| if (v == .array) for (v.array.items, 0..) |item, vi| {
        if (item != .object) return bad("'ref_videos' must be an array of {\"frames\":[…],\"audio\":\"…\"} objects");
        const fr = item.object.get("frames") orelse return req.refuseFmt(.unsupported, "a 'ref_videos' entry needs a 'frames' array", "'ref_videos'[{d}] needs a 'frames' array of base64 PNG/JPEG strings", .{vi});
        if (fr != .array) return req.refuseFmt(.unsupported, "a 'ref_videos' entry needs a 'frames' array", "'ref_videos'[{d}] needs a 'frames' array of base64 PNG/JPEG strings", .{vi});
        // The output cannot reach past its own length: later frames are never decoded.
        const frames = try a.alloc([]u8, @min(fr.array.items.len, gen_frames));
        for (fr.array.items, 0..) |f, fi| {
            if (f != .string) return req.refuseFmt(.unsupported, "a 'ref_videos' frames array is malformed", "'ref_videos'[{d}].frames must be an array of base64 PNG/JPEG strings", .{vi});
            if (fi < frames.len) frames[fi] = job.imageUpload(a, f.string) catch return req.refuseFmt(.unsupported, "a 'ref_videos' frame is not valid base64", "'ref_videos'[{d}].frames[{d}] is not valid base64", .{ vi, fi });
        }
        try videos.append(a, frames);
        var track: ?[]f32 = null;
        if (item.object.get("audio")) |au| if (au == .string and au.string.len > 0) {
            track = wav32kStereo(au.string) catch return req.refuseFmt(.unsupported, "a 'ref_videos' soundtrack could not be decoded", "'ref_videos'[{d}].audio must be a PCM16/PCM24/float32 WAV", .{vi});
        };
        try tracks.append(a, track);
    };
    if (b.get("ref_audios")) |v| if (v == .array) for (v.array.items, 0..) |item, i| {
        if (item != .string) return bad("'ref_audios' must be an array of base64 WAV strings");
        const pcm = wav32kStereo(item.string) catch return req.refuseFmt(.unsupported, "a 'ref_audios' entry could not be decoded", "'ref_audios'[{d}] must be a PCM16/PCM24/float32 WAV", .{i});
        errdefer gpa.free(pcm);
        if (voice_ref and (pcm.len == 0 or pcm.len / 2 > 15 * @import("audio.zig").SAMPLE_RATE)) {
            gpa.free(pcm);
            return bad("Realita 'ref_audios' must contain a nonempty voice sample up to 15 seconds");
        }
        try audios.append(a, pcm);
    };
    if (images.items.len + videos.items.len + audios.items.len == 0) return null;

    // Source dimensions are all `resolveRefs` sizes from: an unmeasurable reference is refused here, by field.
    const in_i = try a.alloc(h3.RefInput, images.items.len);
    for (images.items, in_i, 0..) |bytes, *r, i| {
        const sz = image_pixels.nativeSize(bytes) orelse return badRefImage(req, i);
        r.* = .{ .kind = .image, .w = sz.w, .h = sz.h };
    }
    const in_v = try a.alloc(h3.RefInput, videos.items.len);
    for (videos.items, tracks.items, in_v, 0..) |fr, track, *r, i| {
        if (fr.len == 0) return req.refuseFmt(.unsupported, "a 'ref_videos' entry has no frames", "'ref_videos'[{d}] has no frames", .{i});
        const sz = image_pixels.nativeSize(fr[0]) orelse return req.refuseFmt(.unsupported, "a 'ref_videos' frame could not be decoded (PNG/JPEG expected)", "could not decode 'ref_videos'[{d}].frames[0] (PNG/JPEG expected)", .{i});
        r.* = .{ .kind = .video, .w = sz.w, .h = sz.h, .frames = @intCast(fr.len), .soundtrack_samples = if (track) |p| @intCast(p.len / 2) else null };
    }
    const in_a = try a.alloc(h3.RefInput, audios.items.len);
    for (audios.items, in_a) |pcm, *r| r.* = .{ .kind = .audio, .audio_samples = @intCast(pcm.len / 2) };

    var res = switch (try h3.resolveRefsChained(gpa, in_i, in_v, in_a, gen_w, gen_h, mode, chained)) {
        .ok => |r| r,
        .reject => |why| return Verdict.named(.unsupported, why.message()),
    };
    defer res.deinit();
    // Decoded at the canvases the resolver picked: the VAE canvas for the DiT, the Qwen canvas for the tower.
    for (res.refs) |r| {
        try out.append(gpa, .{ .ref = r });
        const media = &out.items[out.items.len - 1];
        switch (r.kind) {
            .image => {
                const bytes = images.items[r.src_index];
                const vfit = h3.h3v.fitCanvas(r.canvas.h, r.canvas.w);
                media.pixels = pm1Frame(bytes, r.canvas.h, r.canvas.w, .bfloat16, s) orelse return badRefImage(req, r.src_index);
                media.vision = pm1Frame(bytes, vfit.h, vfit.w, .bfloat16, s) orelse return badRefImage(req, r.src_index);
            },
            .video => {
                const fr = videos.items[r.src_index];
                const vfit = h3.h3v.fitCanvas(r.canvas.h, r.canvas.w);
                media.pixels = try videoFrames(fr[0..r.frames], r.canvas.h, r.canvas.w, 1, 2, s) orelse return badRefVideo(req, r.src_index);
                media.vision = try videoFrames(fr[0..r.frames], vfit.h, vfit.w, h3.qwenFrameStride(), 0, s) orelse return badRefVideo(req, r.src_index);
                if (tracks.items[r.src_index]) |pcm| media.waveform = try planar(pcm);
            },
            .audio => media.waveform = try planar(audios.items[r.src_index]),
        }
        log.info("[video] minimax-h3 reference {s} #{d}: {d}x{d} {d}f, latent {d}x{d}x{d}, audio_t {d}\n", .{
            @tagName(r.kind), r.ordinal,  r.canvas.w, r.canvas.h,
            r.frames,         r.latent_t, r.latent_h, r.latent_w,
            r.audio_t,
        });
    }
    return null;
}

/// What `init_video` must match, from the request and the pack.
const InitNeeds = struct {
    width: u32,
    height: u32,
    /// The snapped frame count (17k+5) and what the request asked for.
    frame_count: u32,
    requested_frames: u32,
    audio_t: u32,
    steps: u32,
    pdd: bool,
    chain_windows: u32,
    audio_vae: bool,
};

/// The decoded `init_video`, owned until `deinit`.
const InitMedia = struct {
    pixels: ?A = null,
    waveform: ?A = null,
    silent: bool = false,
    step: u32 = 0,

    fn deinit(m: *InitMedia) void {
        if (m.pixels) |x| _ = mlx.mlx_array_free(x);
        if (m.waveform) |x| _ = mlx.mlx_array_free(x);
    }

    fn clip(m: *const InitMedia) ?h3.InitClip {
        const px = m.pixels orelse return null;
        return .{ .pixels = px, .waveform = m.waveform, .silent = m.silent, .step = m.step };
    }
};

/// A soundtrack trimmed or zero-padded to `want` stereo frames, when it is within one audio latent frame (25 ms) of
/// it; null otherwise. Caller owns.
fn fitSoundtrack(pcm: []const f32, want: usize) !?[]f32 {
    const have = pcm.len / 2;
    const slack = @import("audio.zig").HOP_LENGTH;
    if (@max(have, want) - @min(have, want) > slack) return null;
    const out = try gpa.alloc(f32, want * 2);
    @memset(out, 0);
    const n = @min(have, want) * 2;
    @memcpy(out[0..n], pcm[0..n]);
    return out;
}

/// `init_video` + `init_step` (video-to-video) decoded into `out`; a clip the run cannot start from is a named
/// refusal. Neither field set leaves `out` empty.
fn initClip(req: *const abi.Request, b: *const job.Body, need: InitNeeds, s: mlx.mlx_stream, out: *InitMedia) !?Verdict {
    const has_clip = fieldSet(b, "init_video");
    const has_step = fieldSet(b, "init_step");
    if (!has_clip and !has_step) return null;
    if (!has_step) return bad("'init_video' needs 'init_step': the step of the schedule to start from (1 to steps-1; lower keeps less of the clip)");
    if (!has_clip) return bad("'init_step' needs 'init_video': the clip to start from ({\"frames\":[…],\"audio\":\"…\"})");
    if (need.pdd) return bad("'init_video' is not supported on a PDD student pack (FastH3 Omni): its fused heads run a fixed schedule from pure noise — load a REF2VA, FL2VA or Flash pack");
    if (need.chain_windows > 1) return bad("'init_video' cannot ride chained windows: send it with 'chain_windows' 1");

    const sv = b.get("init_step").?;
    if (need.steps < 2) return req.refuseFmt(.unsupported, "'init_step' needs a run of at least 2 steps", "'init_step' needs a run of at least 2 steps; this run has {d}", .{need.steps});
    const k: i64 = if (sv == .integer) sv.integer else return req.refuseFmt(.unsupported, "'init_step' must be an integer", "'init_step' must be an integer in [1, {d}] for this {d}-step run", .{ need.steps - 1, need.steps });
    if (k < 1 or k >= need.steps) return req.refuseFmt(.unsupported, "'init_step' is outside [1, steps-1]", "'init_step' must be in [1, {d}] for this {d}-step run; got {d}", .{ need.steps - 1, need.steps, k });

    const v = b.get("init_video").?;
    if (v != .object) return bad("'init_video' must be an object {\"frames\":[base64 PNG/JPEG…],\"audio\":\"<base64 WAV>\"}");
    const fr = v.object.get("frames") orelse return bad("'init_video' needs a 'frames' array of base64 PNG/JPEG strings");
    if (fr != .array) return bad("'init_video' needs a 'frames' array of base64 PNG/JPEG strings");
    if (fr.array.items.len != need.frame_count)
        return req.refuseFmt(.unsupported, "'init_video' has the wrong number of frames", "'init_video' has {d} frames; this request needs exactly {d} ('num_frames' {d} on the 17k+5 ladder)", .{ fr.array.items.len, need.frame_count, need.requested_frames });

    // The soundtrack first: a bad one is refused before any frame is decoded. Without one, a pack with an audio VAE
    // starts from silence, so the audio rows are noised on the same clock as the video's. What lands in `out` is
    // owned by it: the caller's `deinit` frees whatever a refusal below leaves in it.
    const want: usize = @as(usize, need.audio_t) * @import("audio.zig").HOP_LENGTH;
    const au: std.json.Value = v.object.get("audio") orelse .null;
    if (au != .null) {
        if (au != .string) return bad("'init_video'.audio must be a base64 WAV string");
        if (!need.audio_vae) return bad("'init_video'.audio needs the pack's audio VAE (audio_vae.safetensors), which this pack does not ship");
        const pcm = wav32kStereo(au.string) catch return bad("'init_video'.audio must be a PCM16/PCM24/float32 WAV");
        defer gpa.free(pcm);
        const fitted = try fitSoundtrack(pcm, want) orelse
            return req.refuseFmt(.unsupported, "'init_video'.audio is not the clip's length", "'init_video'.audio is {d} samples at 32 kHz; this clip's soundtrack is {d} (within 800)", .{ pcm.len / 2, want });
        defer gpa.free(fitted);
        if (pcm.len / 2 != want) log.info("[video] minimax-h3 init_video soundtrack fitted from {d} to {d} samples\n", .{ pcm.len / 2, want });
        out.waveform = try planar(fitted);
    } else if (need.audio_vae) {
        const silence = try gpa.alloc(f32, want * 2);
        defer gpa.free(silence);
        @memset(silence, 0);
        log.info("[video] minimax-h3 init_video: no soundtrack, treated as silence\n", .{});
        out.waveform = try planar(silence);
        out.silent = true;
    }

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const frames = try a.alloc([]u8, fr.array.items.len);
    for (fr.array.items, frames, 0..) |f, *dst, i| {
        if (f != .string) return bad("'init_video'.frames must be an array of base64 PNG/JPEG strings");
        dst.* = job.imageUpload(a, f.string) catch return req.refuseFmt(.unsupported, "an 'init_video' frame is not valid base64", "'init_video'.frames[{d}] is not valid base64", .{i});
        const sz = image_pixels.nativeSize(dst.*) orelse return req.refuseFmt(.unsupported, "an 'init_video' frame could not be decoded (PNG/JPEG expected)", "could not decode 'init_video'.frames[{d}] (PNG/JPEG expected)", .{i});
        if (sz.w != need.width or sz.h != need.height)
            return req.refuseFmt(.unsupported, "an 'init_video' frame is not the request's width x height", "'init_video'.frames[{d}] is {d}x{d}; every frame must be exactly {d}x{d} (the request's width x height)", .{ i, sz.w, sz.h, need.width, need.height });
    }

    out.pixels = try videoFrames(frames, need.height, need.width, 1, 2, s) orelse
        return bad("an 'init_video' frame could not be decoded (PNG/JPEG expected)");
    out.step = @intCast(k);
    return null;
}

/// Live memory: host RAM (what the OS will grant, and the total) from the request's machine, and the GPU's
/// working-set room. Unknown host RAM keeps nothing resident.
pub const Mem = struct { host_avail: u64 = 0, total: u64 = 0, gpu_limit: u64, gpu_active: u64 };

pub fn memNow(req: *const abi.Request) Mem {
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    const m = req.machine orelse &abi.Machine{};
    return .{ .host_avail = m.ram_available, .total = m.ram_total, .gpu_limit = mlx.maxRecommendedWorkingSet(), .gpu_active = active };
}

const RealitaTask = enum { refa2v, ref2va, refa2va };
const Motions = std.MultiArrayList(struct { start: u32, text: []const u8 });

// Realita's manifest uses inclusive end frames. Each segment occupies
// whole 17-frame chunks, with five extra decoder frames at the very end.
fn parseSegments(value: std.json.Value, out: *Motions, frames: *u32) ?Verdict {
    if (value != .array or value.array.items.len == 0) return bad("'segments' must be a nonempty list");
    var last: i64 = -1;
    var chunks: u32 = 0;
    for (value.array.items, 0..) |item, i| {
        if (item != .object) return bad("Realita 'segments' must contain objects");
        const text = item.object.get("motion_text") orelse return bad("each segment needs 'motion_text'");
        if (text != .string or std.mem.trim(u8, text.string, " \t\r\n").len == 0) return bad("'motion_text' must be a nonempty string");
        const end = item.object.get("end_frame") orelse return bad("each segment needs an inclusive 'end_frame'");
        if (end != .integer or end.integer <= last or end.integer >= 1 << 24) return bad("'end_frame' must be an increasing frame index");
        const tail: u32 = if (i + 1 == value.array.items.len) 5 else 0;
        const length: u32 = @intCast(end.integer - last);
        if (length < 17 + tail) return bad("'end_frame' must allow 17 frames per segment and 22 for the last");
        if ((length - tail) % 17 != 0) return bad("'end_frame' must align to 17-frame chunks with five extra frames at the end");
        out.append(gpa, .{ .start = chunks, .text = text.string }) catch return Verdict.refuse(.busy, "out of memory");
        chunks += (length - tail) / 17;
        last = end.integer;
    }
    frames.* = 17 * chunks + 5;
    return null;
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const dir = req.dir orelse return Verdict.refuse(.failed, "minimax_h3: the host gave no pack dir");
    var b = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer b.deinit();
    const prompt = b.str("prompt") orelse return bad("missing 'prompt'");
    if (prompt.len == 0) return bad("empty 'prompt'");
    // `cfg_scale` / `stg_scale` / `pipeline` are ignored, not refused: the app sends them for every video backend and
    // H3 is CFG-distilled and single-pipeline, so there is nothing they could have selected.

    const turbo = b.flag("turbo");
    const motion = b.str("motion_prompt");
    var segments: Motions = .empty;
    defer segments.deinit(gpa);
    var segment_frames: u32 = 0;
    if (fieldSet(&b, "segments")) {
        if (!e.realita) return bad("'segments' requires a Realita pack");
        if (fieldSet(&b, "motion_prompt")) return bad("use 'segments' or 'motion_prompt', not both");
        if (parseSegments(b.get("segments").?, &segments, &segment_frames)) |v| return v;
        if (fieldSet(&b, "num_frames") and b.uint("num_frames") != segment_frames)
            return bad("'num_frames' must match the aligned segment duration or be omitted");
    }
    const preview_only = b.flag("preview_only");
    if (preview_only and (!e.realita or !job.progressOf(progress).wantsPreview()))
        return bad("'preview_only' requires a Realita pack with 'stream' and 'preview' enabled");
    const task = if (e.realita and fieldSet(&b, "task"))
        std.meta.stringToEnum(RealitaTask, b.str("task") orelse "") orelse return bad("Realita 'task' must be refa2v, ref2va or refa2va")
    else
        .refa2v;
    if (e.realita) {
        if (turbo or e.lora_n > 0) return bad("Realita does not support turbo or LoRAs");
        if (b.get("fast")) |v| if (v != .bool) return bad("Realita 'fast' must be a boolean");
        if (task != .refa2v and fieldSet(&b, "driving_audio"))
            return bad("'driving_audio' is only used with task refa2v");
        if (task == .refa2va) {
            const voices = b.get("ref_audios") orelse return bad("refa2va requires one WAV in 'ref_audios'");
            if (voices != .array or voices.array.items.len != 1 or voices.array.items[0] != .string or voices.array.items[0].string.len == 0)
                return bad("refa2va requires one WAV in 'ref_audios'");
        } else if (fieldSet(&b, "ref_audios")) return bad("'ref_audios' requires task refa2va");
        if (task != .refa2v and segments.len == 0) {
            if (motion == null) return bad("Native speech needs 'motion_prompt' containing the dialogue");
            if (!fieldSet(&b, "num_frames")) return bad("Native speech needs 'num_frames' to set the clip duration");
        }
        inline for (.{ "ref_videos", "first_frame_image", "last_frame_image", "init_video", "init_step" }) |key| {
            if (fieldSet(&b, key)) return bad("Realita does not support '" ++ key ++ "'");
        }
        inline for (.{ "width", "height", "num_frames", "chain_windows" }) |key| {
            if (fieldSet(&b, key) and (b.uint(key) orelse 0) == 0) return bad("'" ++ key ++ "' must be a positive integer");
        }
        if (fieldSet(&b, "motion_prompt") and (motion == null or std.mem.trim(u8, motion.?, " \t\n\r").len == 0)) return bad("'motion_prompt' must be a nonempty string");
    } else if (fieldSet(&b, "motion_prompt")) return bad("'motion_prompt' requires a Realita pack");
    const driven = !e.realita and fieldSet(&b, "driving_audio");
    inline for (.{ "driving_audio_sinc", "driving_mlx_noise" }) |key| {
        if (b.get(key)) |v| {
            if (!driven) return bad("'" ++ key ++ "' requires FL2VA driving_audio");
            if (v != .bool) return bad("'" ++ key ++ "' must be a boolean");
        }
    }
    if (driven) {
        if (!e.supports_fl2va or e.supports_refs or e.geometry.two_time != null or e.pdd != null) return bad("'driving_audio' requires standard FL2VA or Realita");
        if (turbo or e.lora_n != 0) return bad("'driving_audio' does not support turbo or LoRAs");
        if (fieldSet(&b, "init_video") or fieldSet(&b, "init_step")) return bad("'driving_audio' cannot be combined with init_video or init_step");
        if (fieldSet(&b, "chain_windows")) {
            const windows = b.uint("chain_windows") orelse 0;
            if (windows < 1 or windows > 3) return bad("'driving_audio' requires chain_windows 1-3");
        }
        if (dir.fileBytes("audio_vae.safetensors") == 0) return bad("'driving_audio' requires audio_vae.safetensors");
        if (@import("cluster.zig").hooks().serves) |serves| if (serves(e.model_dir)) return bad("'driving_audio' does not support distributed generation");
        inline for (.{ "width", "height", "num_frames" }) |key| {
            if (!validDimension(&b, key)) return bad("'driving_audio' requires a positive integer for '" ++ key ++ "'");
        }
        inline for (.{ "fast", "turbo" }) |key| {
            if (b.get(key)) |v| if (v != .bool) return bad("'driving_audio' requires a boolean for '" ++ key ++ "'");
        }
    }
    const student = e.realita or e.pdd != null;
    const two_time = if (e.geometry.two_time) |*tt| tt else null;
    if (turbo and (student or two_time != null)) return bad("'turbo' is the base model's few-step adapter — this pack is already a distilled student and runs its own trained steps");
    if (two_time != null and e.lora_n > 0) return bad("'lora_paths' targets the base model's blocks — a two-time pack has dropped and factored some of them");
    if (turbo and dir.fileBytes("turbo_lora.safetensors") == 0) return bad("this pack has no turbo_lora.safetensors — download minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora (Apache-2.0) into the model folder as turbo_lora.safetensors");

    const width = u32Field(&b, "width", h3.geometry.DEFAULT_CANVAS.w);
    const height = u32Field(&b, "height", h3.geometry.DEFAULT_CANVAS.h);
    const steps = if (e.realita)
        stepsIn(&b, 4, 2, 4) orelse return bad("Realita supports 2, 3 or 4 steps (default 4)")
    else if (e.pdd) |p| blk: {
        const n = p.steps();
        break :blk stepsIn(&b, n, n, n) orelse return req.refuseFmt(.unsupported, "this pack runs a fixed step count — omit 'steps'", "this pack is a distilled student that runs exactly {d} steps — omit 'steps' or send {d}", .{ n, n });
    } else if (two_time) |tt| tts: {
        const n = stepsIn(&b, tt.default_steps, 1, h3.TwoTime.MAX_STEPS) orelse 0;
        if (tt.grid(n) == null) return req.refuseFmt(.unsupported, "this pack samples only the step counts it was trained for", "this pack samples only the step counts it was trained for ({any}) — omit 'steps' for {d}", .{ tt.steps[0..tt.n_grids], tt.default_steps });
        break :tts n;
    } else stepsIn(&b, if (turbo) 4 else 30, 1, 100) orelse return bad("'steps' must be in [1,100]");
    const seed = b.uint("seed") orelse 0;
    var requested_frames = u32Field(&b, "num_frames", if (segments.len > 0) segment_frames else h3.geometry.DEFAULT_FRAMES);
    if (width % 32 != 0 or height % 32 != 0) return bad("width and height must be multiples of 32");
    if (turbo and steps < 4) return bad("turbo needs at least 4 steps (the distillation's own floor, and its default)");

    // Chained windows: FL2VA carries `.first` keyframes, REF2VA appends the previous window's tail; `num_frames` is per window.
    const chain_windows = u32Field(&b, "chain_windows", 1);
    if (chain_windows < 1 or chain_windows > 6) return bad("chain_windows must be 1-6");

    var driving: ?A = null;
    defer if (driving) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    if (e.realita) {
        if (chain_windows != 1) return bad("Realita does not support 'chain_windows' > 1");
        const explicit = segments.len > 0 or fieldSet(&b, "num_frames");
        if (explicit and requested_frames < 22) return bad("Realita needs at least 22 frames — omit 'num_frames' to fit the WAV");
        const minimum = if (explicit) h3.temporalShape(requested_frames).frame_count else 22;
        if (@as(u64, width) * height > video_out.MAX_RGB_BYTES / (3 * minimum)) return bad(video_out.TOO_LARGE);
        const portraits = b.get("ref_images") orelse return bad("Realita requires exactly one portrait in 'ref_images'");
        if (portraits != .array or portraits.array.items.len != 1 or portraits.array.items[0] != .string or portraits.array.items[0].string.len == 0) return bad("Realita requires exactly one portrait in 'ref_images'");
        if (task == .refa2v and b.str("driving_audio") == null) return bad("Realita requires 'driving_audio' (base64 WAV)");
        if (dir.fileBytes("audio_vae.safetensors") == 0) return bad("Realita requires audio_vae.safetensors");
    }
    if (e.realita and task == .refa2v) {
        const explicit = segments.len > 0 or fieldSet(&b, "num_frames");
        const wav_b64 = b.str("driving_audio").?;
        const pcm = wav32kStereo(wav_b64) catch return bad("'driving_audio' must be a PCM16/PCM24/float32 WAV");
        defer gpa.free(pcm);
        if (pcm.len == 0) return bad("'driving_audio' cannot be empty");
        const rate = @import("audio.zig").SAMPLE_RATE;
        const have = pcm.len / 2;
        if (!explicit) requested_frames = @intCast(@max(22, (have * h3.FPS + rate - 1) / rate));
        const hop = @import("audio.zig").HOP_LENGTH;
        const want = @as(usize, h3.temporalShape(requested_frames).audio_t) * hop;
        // The last video chunk is padded to a full rung. An explicit frame count describes the unpadded clip.
        const requested_samples = @as(u64, requested_frames) * rate / h3.FPS;
        if (explicit and (@max(have, requested_samples) - @min(have, requested_samples) > hop))
            return bad("'driving_audio' duration does not match 'num_frames' — omit 'num_frames' to fit the WAV");
        driving = planarSized(pcm, want) catch |err| return job.failure(err, "Realita audio preparation failed");
    }

    // Snapped to the model's own ladder, and said so: a silently different length drifts the client's audio mux.
    const shape = h3.temporalShape(requested_frames);
    const capacity = h3.chainDeliveredFrames(chain_windows, shape.frame_count);
    const chained = driven and chain_windows > 1;
    const history_rows = if (chained) config.historyRows(width, height, shape.frame_count, chain_windows) else 0;
    if (!chained and (fieldSet(&b, "chain_total_frames") or fieldSet(&b, "chain_prompts")))
        return bad("'chain_total_frames' and 'chain_prompts' require 'driving_audio' and multiple windows");
    var delivered = capacity;
    var prompts: [3][]const u8 = undefined;
    var prompt_count: usize = 0;
    if (chained) {
        if (shape.frame_count > 124) return bad("'driving_audio' supports at most 124 frames per chained window");
        const total = b.uint("chain_total_frames") orelse return bad("'driving_audio' with chain_windows > 1 requires 'chain_total_frames'");
        if (total <= h3.chainDeliveredFrames(chain_windows - 1, shape.frame_count) or total > capacity)
            return bad("'chain_total_frames' must reach the final window and fit the chain");
        delivered = @intCast(total);
        if (delivered != capacity and fieldSet(&b, "last_frame_image"))
            return bad("'last_frame_image' would be trimmed by 'chain_total_frames'");
        if (fieldSet(&b, "chain_prompts")) {
            const list = b.get("chain_prompts").?;
            if (list != .array or list.array.items.len != chain_windows) return bad("'chain_prompts' needs one prompt per window");
            for (list.array.items) |item| {
                if (item != .string or std.mem.trim(u8, item.string, " \r\n\t").len == 0) return bad("'chain_prompts' needs nonempty strings");
                prompts[prompt_count] = item.string;
                prompt_count += 1;
            }
        }
    }
    const rgb = video_out.rgbBytes(delivered, width, height);
    if (rgb > video_out.MAX_RGB_BYTES) return req.refuseFmt(.unsupported, video_out.TOO_LARGE, video_out.TOO_LARGE_FMT, .{ delivered, width, height, rgb / (1024 * 1024), video_out.MAX_RGB_BYTES / (1024 * 1024) });

    var drive: ?Drive = null;
    defer if (drive) |d| d.deinit();
    if (driven) {
        const encoded = b.str("driving_audio") orelse return bad("'driving_audio' must be a base64 WAV");
        if (encoded.len > 32 << 20 or delivered > 15 * h3.FPS) return bad("'driving_audio' exceeds 32 MiB base64 or 15 seconds of video");
        drive = @import("../../sdk/media/progress.zig").offload(drivingTrack, .{ encoded, if (chained) delivered else requested_frames, delivered, b.flag("driving_audio_sinc") }) catch |err| return switch (err) {
            error.Duration => bad("'driving_audio' duration must match num_frames or chain_total_frames at 24 fps (within 25 ms, allowing frame ladder padding)"),
            error.OutOfMemory => job.failure(err, "out of memory"),
            else => bad("'driving_audio' must be a nonempty mono or stereo PCM16/PCM24/float32 base64 WAV"),
        };
        if (job.progressOf(progress).boundary()) return job.client_left;
    }
    if (driven) {
        if ((b.str("first_frame_image") orelse @as([]const u8, "")).len == 0) return bad("'driving_audio' requires first_frame_image on FL2VA");
        if (fieldSet(&b, "last_frame_image") and (b.str("last_frame_image") orelse @as([]const u8, "")).len == 0) return bad("'driving_audio' requires a nonempty last_frame_image when supplied");
    }
    const s = e.stream;
    var kfs: Keyframes = .{};
    defer kfs.deinit();
    if (keyframes(&b, width, height, s, &kfs)) |v| return v;

    var refs: std.ArrayList(h3.RefMedia) = .empty;
    defer {
        for (refs.items) |*m| m.deinit();
        refs.deinit(gpa);
    }
    const has_refs = fieldSet(&b, "ref_images") or fieldSet(&b, "ref_videos") or fieldSet(&b, "ref_audios");
    if (has_refs and !e.supports_refs) return bad("this MiniMax-H3 pack does not support references (it declares no 'ref2va' task) — load a REF2VA checkpoint");
    if (has_refs) if (references(req, &b, width, height, shape.frame_count, chain_windows > 1, task == .refa2va, s, &refs) catch |err| return job.failure(err, "MiniMax-H3 generation failed")) |v| return v;
    if (e.supports_refs and !e.supports_t2va) {
        const visual = for (refs.items) |m| {
            if (m.ref.kind != .audio) break true;
        } else false;
        if (!visual) return bad("this pack generates from references — attach at least one image or video ('ref_images' / 'ref_videos')");
    }

    var init: InitMedia = .{};
    defer init.deinit();
    const init_t0 = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .boot);
    if (initClip(req, &b, .{
        .width = width,
        .height = height,
        .frame_count = shape.frame_count,
        .requested_frames = requested_frames,
        .audio_t = shape.audio_t,
        .steps = steps,
        .pdd = student,
        .chain_windows = chain_windows,
        .audio_vae = dir.fileBytes("audio_vae.safetensors") > 0,
    }, s, &init) catch |err| return job.failure(err, "MiniMax-H3 generation failed")) |v| return v;
    if (init.pixels != null) log.info("[video] minimax-h3 init_video decoded from the request in {d} ms (base64 + image decode)\n", .{
        @as(u64, @intCast(init_t0.untilNow(std.Io.Threaded.global_single_threaded.io(), .boot).nanoseconds)) / 1_000_000,
    });

    // The request's own activations price the resident plan; when it does not fit, the staged DiT stage is checked
    // here, before any stage loads, since a Metal OOM mid-step is uncatchable.
    const distilled = turbo or student or two_time != null;
    const fast: ?bool = if (b.get("fast")) |v| (if (v == .bool) v.bool else null) else null;
    const speed = h3.resolveSpeed(fast, distilled);
    const bcast_row: u64 = if (speed.bcast_k > 0) @as(u64, e.geometry.dit.num_layers) * e.geometry.dit.hidden_size * 2 else 0;
    var ref_rows_buf: [h3.MAX_REF_TOTAL]config.RefRowItem = undefined;
    for (refs.items, 0..) |m, ri| ref_rows_buf[ri] = .{
        .is_image = m.ref.kind == .image,
        .width = m.ref.canvas.w,
        .height = m.ref.canvas.h,
        .frames = if (m.ref.kind == .image) 1 else m.ref.frames,
        .latent_t = m.ref.latent_t,
        .audio_t = m.ref.audio_t,
    };
    const has_last_kf = for (kfs.buf[0..kfs.n]) |kf| {
        if (kf.anchor == .last) break true;
    } else false;
    const has_audio_vae = dir.fileBytes("audio_vae.safetensors") > 0;
    const ref_rows = ref_rows_buf[0..refs.items.len];
    const motions: []const []const u8 = if (!e.realita) &.{} else if (segments.len > 0) segments.items(.text) else &.{motion orelse "The person speaks naturally."};
    const starts: []const u32 = if (segments.len > 0) segments.items(.start) else &.{0};
    const rows, const activations = if (e.realita) blk: {
        const image = refs.items[0].ref.canvas;
        const vision = @import("vision.zig").gridFor(image.h, image.w).mergedTokens();
        var motion_bytes: usize = 0;
        for (motions) |line| motion_bytes += line.len;
        const input = config.StreamingInputs{
            .width = width,
            .height = height,
            .conditions = config.refRows(ref_rows) + vision + prompt.len + motion_bytes + 128,
            .starts = starts,
        };
        const budget = input.cost(shape.frame_count, preview_only, e.geometry.dit);
        break :blk .{ budget.rows, budget.bytes };
    } else blk: {
        var n = config.worstChainRows(width, height, shape.frame_count, @intCast(kfs.n), has_last_kf, chain_windows, e.supports_refs, ref_rows, has_audio_vae);
        if (driven) {
            var longest: usize = if (prompt_count == 0) prompt.len else 0;
            for (prompts[0..prompt_count]) |text| longest = @max(longest, text.len);
            n += longest + history_rows;
        }
        break :blk .{ n, config.activationBytes(n, bcast_row) + if (driven) config.drivingBytes(shape.frame_count, chain_windows, width, height) else 0 };
    };
    const mem = memNow(req);
    const vae_file = dir.fileBytes("video_vae.safetensors");
    const encode_held = if (history_rows != 0)
        config.historyHeldBytes(width, height, shape.frame_count, chain_windows)
    else
        config.requestEncodeHeld(width, height, shape.frame_count, init.pixels != null, chain_windows, e.supports_refs, ref_rows);
    const plan = e.resident.plan(.{
        .streaming = e.realita,
        .sizes = .{
            .te = dir.fileBytes("text_encoder.safetensors"),
            .dit_file = config.ditFileBytes(dir, &e.machine),
            .video_vae = vae_file,
            .audio_vae = dir.fileBytes("audio_vae.safetensors"),
            .turbo_lora = dir.fileBytes("turbo_lora.safetensors"),
        },
        // A two-time DiT's AdaLN takes a 16-wide embedding: precompute frees next to nothing of it.
        .precompute = two_time == null,
        .turbo = turbo,
        .may_keep = config.residentEnabled() and !e.machine.ane_video,
        .cache_now = e.resident.bytes,
        .host_avail = mem.host_avail,
        .total_ram = mem.total,
        .gpu_limit = mem.gpu_limit,
        .gpu_active = mem.gpu_active,
        .weights_page = mlx.weightsPage(),
        .activations = activations,
        .encode_held = encode_held,
        .init = init.pixels != null or history_rows != 0,
        .billed_lift = config.billedEncodeLift(vae_file, encode_held, &e.machine),
    });
    if (plan.refused) |r| {
        const gb = 1024.0 * 1024.0 * 1024.0;
        return switch (r.what) {
            .encode => if (history_rows != 0)
                Verdict.refuse(.too_large, "the 'driving_audio' chain history encode does not fit in memory")
            else
                req.refuseFmt(.too_large, "the 'init_video' encode does not fit in memory", "the 'init_video' encode needs ~{d:.1} GB (the video VAE and its 256-px tile passes) but {d:.1} GB is available", .{ @as(f64, @floatFromInt(r.need)) / gb, @as(f64, @floatFromInt(r.avail)) / gb }),
            .canvas => canvas: {
                if (e.realita) break :canvas req.refuseFmt(.too_large, "Realita needs more memory", "Realita {d}x{d} x {d} frames needs ~{d:.1} GB but {d:.1} GB is available. Streaming keeps both video and audio codecs loaded. Use a smaller canvas or free memory.", .{
                    width, height, shape.frame_count, @as(f64, @floatFromInt(r.need)) / gb, @as(f64, @floatFromInt(r.avail)) / gb,
                });
                const cache = bcast_row > 0;
                break :canvas req.refuseFmt(.too_large, "the canvas does not fit in memory: use a smaller canvas or fewer frames", "{d}x{d} x {d} frames needs ~{d:.1} GB ({d:.1} GB DiT{s} + {d:.1} GB for {d} sequence rows{s}) but {d:.1} GB is available: use a smaller canvas or fewer frames{s}", .{
                    width,                                     height,                                                                          shape.frame_count,
                    @as(f64, @floatFromInt(r.need)) / gb,      @as(f64, @floatFromInt(r.dit)) / gb,                                             if (mlx.weightsPage()) " paged to RAM" else "",
                    @as(f64, @floatFromInt(activations)) / gb, rows,                                                                            if (cache) " with the fast recipe's attention cache" else "",
                    @as(f64, @floatFromInt(r.avail)) / gb,     if (cache and !driven) ", or \"turbo\", which keeps no attention cache" else "",
                });
            },
        };
    }
    if (init.pixels != null) log.info("[minimax-h3] init_video encode: pool lift {d:.1} GB beside one tile pass and the clip ({d:.1} GB)\n", .{ @as(f64, @floatFromInt(plan.lift)) / (1024.0 * 1024.0 * 1024.0), @as(f64, @floatFromInt(encode_held)) / (1024.0 * 1024.0 * 1024.0) });

    const paths: h3.GenPaths = .{
        .tokenizer_dir = e.model_dir,
        .text_encoder = e.path("text_encoder.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .dit = e.path("transformer.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .vae = e.path("video_vae.safetensors") catch return job.failure(error.OutOfMemory, "out of memory"),
        .audio_vae = if (has_audio_vae) e.path("audio_vae.safetensors") catch null else null,
        .turbo_lora = e.path("turbo_lora.safetensors") catch null,
    };
    defer for ([_]?[]const u8{ paths.text_encoder, paths.dit, paths.vae, paths.audio_vae, paths.turbo_lora }) |p| if (p) |x| gpa.free(x);

    var paths_c: [lora.MAX_LORAS][]const u8 = undefined;
    for (e.lora_paths[0..e.lora_n], 0..) |p, i| paths_c[i] = p;
    const limit = e.resident.liftLimit(plan);
    defer limit.restore();
    const io = std.Io.Threaded.global_single_threaded.io();
    var fixed: [3]A = undefined;
    var history: [2]A = undefined;
    var history_count: usize = 0;
    defer for (history[0..history_count]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    var encoded_count: usize = 0;
    defer for (fixed[0..encoded_count]) |x| {
        _ = mlx.mlx_array_free(x);
    };
    if (drive) |d| {
        const p = job.progressOf(progress);
        p.emit("Encoding audio", 0, steps * chain_windows);
        const path = paths.audio_vae orelse return bad("'driving_audio' requires audio_vae.safetensors");
        for (0..chain_windows) |i| {
            if (p.boundary()) return job.client_left;
            const wave = d.window(@intCast(i), shape) catch |err| return job.failure(err, "MiniMax-H3 audio preparation failed");
            defer _ = mlx.mlx_array_free(wave);
            const warm = if (plan.resident != null and e.resident.audio_vae != null) &e.resident else null;
            fixed[i] = h3.encodeTargetAudio(gpa, path, warm, wave, shape.audio_t, e.geometry.dit.audio_latents_dim, s) catch |err| switch (err) {
                error.MissingMiniMaxH3AudioWeight => return bad("'driving_audio' needs a complete audio_vae.safetensors with encoder weights"),
                else => return job.failure(err, "MiniMax-H3 driving_audio encode failed"),
            };
            encoded_count += 1;
            _ = mlx.mlx_clear_cache();
            if (i > 0 and history_rows != 0) {
                if (p.boundary()) return job.client_left;
                const tail = d.history(@intCast(i), shape) catch |err| return job.failure(err, "MiniMax-H3 audio history preparation failed");
                defer _ = mlx.mlx_array_free(tail);
                history[history_count] = h3.encodeTargetAudio(gpa, path, warm, tail, h3.geometry.HISTORY_AUDIO_T, e.geometry.dit.audio_latents_dim, s) catch |err| return job.failure(err, "MiniMax-H3 audio history encode failed");
                history_count += 1;
                _ = mlx.mlx_clear_cache();
            }
        }
        if (p.boundary()) return job.client_left;
    }
    var res = h3.generate(gpa, io, paths, .{
        .fixed_audio_rows = fixed[0..encoded_count],
        .history_audio_rows = history[0..history_count],
        .chain_prompts = prompts[0..prompt_count],
        .chain_total_frames = if (chained) delivered else null,
        .condition_key = if (e.realita and plan.resident != null) @import("realita_cache.zig").conditionKey(
            b.get("ref_images").?.array.items[0].string,
            if (task == .refa2va) b.get("ref_audios").?.array.items[0].string else "",
            prompt,
            seed,
            width,
            height,
            refs.items[0].ref.canvas.w,
            refs.items[0].ref.canvas.h,
        ) else null,
        .geometry = e.geometry,
        .resident = if (plan.resident != null) &e.resident else null,
        .resident_bytes = plan.resident orelse 0,
        .encode_lift = plan.lift,
        .prompt = prompt,
        .driving_audio = driving,
        .staged_noise = b.flag("driving_mlx_noise"),
        .preview_only = preview_only,
        .fast_decode = if (e.realita) fast orelse true else speed.bcast_k != 0,
        .motions = motions,
        .motion_starts = starts,
        .shift_video = if (e.realita) h3.realitaShift(steps, @max(width, height), fast orelse true) else h3.SIGMA_SHIFT_VIDEO,
        .width = width,
        .height = height,
        .frames = requested_frames,
        .steps = steps,
        .seed = seed,
        .speed = speed,
        .turbo = turbo,
        .pdd = e.pdd,
        .vsa = e.vsa,
        .lora_paths = paths_c[0..e.lora_n],
        .lora_scales = e.lora_scales[0..e.lora_n],
        .chain_windows = chain_windows,
        .supports_refs = e.supports_refs,
        .keyframes = kfs.buf[0..kfs.n],
        .refs = refs.items,
        .init = init.clip(),
    }, job.progressOf(progress), s) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.MissingMiniMaxH3AudioWeight => Verdict.refuse(.failed, "MiniMax-H3 audio_vae.safetensors is missing required weights. Use a complete audio VAE for this pack."),
        // The LoRA failures are the user's to fix, each with its own remedy.
        error.LoraNoMatch => bad("a LoRA has no modules matching MiniMax-H3's DiT — wrong architecture for this adapter?"),
        error.BadLoraPath => bad("'lora_paths' must be absolute paths to .safetensors files"),
        error.TooManyLoras => bad("too many LoRA adapters (max 8, and turbo takes one of the slots)"),
        error.TurboLoraIncomplete => bad("turbo_lora.safetensors ships modules MiniMax-H3's DiT does not have — replace it with minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora"),
        else => if (lora.lokrRefusal(err)) |why| Verdict.named(.unsupported, why) else job.failure(err, "MiniMax-H3 generation failed"),
    };
    defer res.deinit();
    const members = if (preview_only)
        std.fmt.allocPrint(gpa, "\"frames\":{d},\"height\":{d},\"width\":{d},\"fps\":{d},\"format\":\"jpeg\"", .{ res.frame_count, height, width, h3.FPS }) catch return job.failure(error.OutOfMemory, "out of memory")
    else
        encodeResult(&res, if (drive) |d| d.pcm else null, s, progress) catch |err| return if (err == error.Cancelled) job.client_left else job.failure(err, "MiniMax-H3 generation failed");
    gpa.free(e.result);
    e.result = members;
    return .ok;
}

/// [1,3,F,H,W] in [-1,1] as RGB8 frames, and the soundtrack as PCM16 when the pack has an audio VAE.
fn encodeResult(res: *const h3.GenResult, soundtrack: ?[]const u8, s: mlx.mlx_stream, progress: *const abi.Progress) ![]u8 {
    const rgb = try h3.pixelsToRgb8Progress(gpa, res, s, job.progressOf(progress));
    defer gpa.free(rgb);
    var pcm: ?[]u8 = null;
    defer if (pcm) |p| gpa.free(p);
    if (res.audio) |wave| pcm = try h3.audioToPcm16(gpa, wave, s);
    const audio: ?video_out.Audio = if (soundtrack orelse pcm) |p| .{ .sample_rate = @import("audio.zig").SAMPLE_RATE, .channels = 2, .pcm16 = p } else null;
    return video_out.members(gpa, res.frame_count, res.height, res.width, h3.FPS, rgb, audio);
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.result.len == 0) return Verdict.refuse(.failed, "minimax_h3: no finished job to encode");
    out.* = .of(e.result);
    return .ok;
}

/// The tiny DiT the conformance packs share: 64 wide (two 32-wide heads, one block + one refiner), `out_heads`
/// stacked video output heads, and the audio stream unless `audio` is false.
pub fn fixtureDit(a: std.mem.Allocator, audio: bool, out_heads: u64) !sdk.tensors.Tensors {
    const H = 64;
    const heads = 2;
    const hd = 32;
    const ffn = 64;
    const ted = 32; // time_embed_dim
    var dit = sdk.tensors.Tensors.init(a, 101);
    try dit.rand("video_patch_proj.weight", .{}, &.{ H, 96 }, .F32, 0.1);
    try dit.rand("video_patch_proj.bias", .{}, &.{H}, .F32, 0.1);
    if (audio) {
        try dit.rand("audio_patch_proj.weight", .{}, &.{ H, 32 }, .F32, 0.1);
        try dit.rand("audio_patch_proj.bias", .{}, &.{H}, .F32, 0.1);
    }
    try dit.rand("condition_proj.weight", .{}, &.{ H, H }, .BF16, 0.1);
    try dit.rand("condition_proj.bias", .{}, &.{H}, .BF16, 0.1);
    try dit.rand("time_embedder.proj_in.weight", .{}, &.{ H, 32 }, .F32, 0.1);
    try dit.rand("time_embedder.proj_in.bias", .{}, &.{H}, .F32, 0.1);
    try dit.rand("time_embedder.proj_out.weight", .{}, &.{ ted, H }, .F32, 0.1);
    try dit.rand("time_embedder.proj_out.bias", .{}, &.{ted}, .F32, 0.1);
    try dit.values("rope.inv_freq", .{}, &.{4}, .F32, &.{ 1.0, 0.3, 0.1, 0.03 });
    inline for (.{ "blocks.0", "token_refiner.blocks.0" }) |p| {
        try dit.rand(p ++ ".attn.qkv_proj.weight", .{}, &.{ 3 * heads * hd, H }, .BF16, 0.1);
        try dit.rand(p ++ ".attn.out_proj.weight", .{}, &.{ H, heads * hd }, .BF16, 0.1);
        try dit.fill(p ++ ".attn.q_norm.weight", .{}, &.{hd}, .BF16, 1);
        try dit.fill(p ++ ".attn.k_norm.weight", .{}, &.{hd}, .BF16, 1);
        try dit.rand(p ++ ".mlp.fc1.weight", .{}, &.{ 2 * ffn, H }, .BF16, 0.1);
        try dit.rand(p ++ ".mlp.fc2.weight", .{}, &.{ H, ffn }, .BF16, 0.1);
        try dit.fill(p ++ ".norm1.weight", .{}, &.{H}, .BF16, 1);
        try dit.fill(p ++ ".norm2.weight", .{}, &.{H}, .BF16, 1);
    }
    try dit.rand("blocks.0.adaln_proj.linear.weight", .{}, &.{ 18 * H, ted }, .BF16, 0.05);
    try dit.rand("blocks.0.adaln_proj.linear.bias", .{}, &.{18 * H}, .BF16, 0.05);
    try dit.fill("token_refiner.final_norm.weight", .{}, &.{H}, .BF16, 1);
    try dit.rand("final_layer.adaln_proj.linear.weight", .{}, &.{ 2 * H, ted }, .BF16, 0.05);
    try dit.rand("final_layer.adaln_proj.linear.bias", .{}, &.{2 * H}, .BF16, 0.05);
    try dit.fill("final_layer.norm.weight", .{}, &.{H}, .BF16, 1);
    try dit.rand("final_layer.video_out.weight", .{}, &.{ 96 * out_heads, H }, .F32, 0.1);
    try dit.rand("final_layer.video_out.bias", .{}, &.{96 * out_heads}, .F32, 0.1);
    if (audio) {
        try dit.rand("final_layer.audio_out.weight", .{}, &.{ 32, H }, .F32, 0.1);
        try dit.rand("final_layer.audio_out.bias", .{}, &.{32}, .F32, 0.1);
    }
    return dit;
}

/// The tiny text encoder the conformance packs share: one Qwen3 layer at 64 over a byte tokenizer.
pub fn fixtureTextEncoder(a: std.mem.Allocator) !sdk.tensors.Tensors {
    const H = 64;
    const hd = 32;
    const vocab = 260;
    var te = sdk.tensors.Tensors.init(a, 102);
    try te.rand("model.embed_tokens.weight", .{}, &.{ vocab, H }, .BF16, 0.5);
    const tp = "model.layers.0.";
    try te.fill(tp ++ "input_layernorm.weight", .{}, &.{H}, .BF16, 1);
    try te.fill(tp ++ "post_attention_layernorm.weight", .{}, &.{H}, .BF16, 1);
    inline for (.{ .{ "self_attn.q_proj", 2 * hd, H }, .{ "self_attn.k_proj", hd, H }, .{ "self_attn.v_proj", hd, H }, .{ "self_attn.o_proj", H, 2 * hd }, .{ "mlp.gate_proj", 128, H }, .{ "mlp.up_proj", 128, H }, .{ "mlp.down_proj", H, 128 } }) |l|
        try te.rand(tp ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .BF16, 0.1);
    try te.fill(tp ++ "self_attn.q_norm.weight", .{}, &.{hd}, .BF16, 1);
    try te.fill(tp ++ "self_attn.k_norm.weight", .{}, &.{hd}, .BF16, 1);
    return te;
}

/// A tiny random H3: a one-layer DiT at 64 (two 32-wide heads, one refiner block), a one-layer text encoder at 64
/// over a byte tokenizer, a one-block video VAE decoder at 32 and no audio VAE (the clip comes back silent).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var dit = try fixtureDit(a, true, 1);
    var te = try fixtureTextEncoder(a);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes =
            \\{"model_type":"minimax_h3","partition":"fl2va","tasks":["t2va","fl2va"],
            \\ "transformer":{"hidden_size":64,"num_layers":1,"token_refiner_num_layers":1,"num_attention_heads":2,
            \\  "attention_head_dim":32,"ffn_hidden_size":64,"text_dim":64,"timestep_input_dim":32,
            \\  "time_embed_hidden_size":64,"time_embed_dim":32,"rope_inv_freq_len":4},
            \\ "text_encoder":{"hidden":64,"layers":1,"heads":2,"kv_heads":1,"head_dim":32,"intermediate":128},
            \\ "video_vae":{"layers":1,"heads":2,"head_dim":16}}
            },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "transformer.safetensors", .bytes = try dit.bytes() },
            .{ .name = "text_encoder.safetensors", .bytes = try te.bytes() },
            .{ .name = "video_vae.safetensors", .bytes = try fixtureVae(a, false) },
        }),
        .body = "{\"prompt\":\"a red ball rolls\",\"width\":64,\"height\":64,\"num_frames\":5,\"steps\":2,\"seed\":3,\"fast\":false}",
    };
}

/// The fixture's video VAE: a one-block decoder at 32 and, with `encoder`, the checkpoint's own encoder (its widths are
/// fixed, so it is full size) appended after it, every same-shaped weight sharing one random draw.
fn fixtureVae(a: std.mem.Allocator, encoder: bool) ![]u8 {
    const vd = 32; // decoder width: 2 heads x 16
    var vae = sdk.tensors.Tensors.init(a, 103);
    try vae.rand("decoder.x_embedder.weight", .{}, &.{ vd, 24 }, .BF16, 0.2);
    try vae.rand("decoder.x_embedder.bias", .{}, &.{vd}, .BF16, 0.1);
    try vae.rand("decoder.register_tokens", .{}, &.{ 1, 4, vd }, .BF16, 0.2);
    try vae.fill("decoder.norm_out.weight", .{}, &.{vd}, .BF16, 1);
    try vae.fill("decoder.norm_out.bias", .{}, &.{vd}, .BF16, 0);
    try vae.rand("decoder.proj_out.weight", .{}, &.{ 3072, vd }, .BF16, 0.2);
    try vae.rand("decoder.proj_out.bias", .{}, &.{3072}, .BF16, 0.1);
    try vae.rand("decoder.mask_token", .{}, &.{ 1, 1, vd }, .BF16, 0.2);
    try vae.rand("post_quant_conv.weight", .{}, &.{ 24, 24, 1, 1, 1 }, .BF16, 0.2);
    try vae.rand("post_quant_conv.bias", .{}, &.{24}, .BF16, 0.1);
    try vae.fill("latents_mean", .{}, &.{24}, .BF16, 0);
    try vae.fill("latents_std", .{}, &.{24}, .BF16, 1);
    const vp = "decoder.transformer_blocks.0.";
    inline for (.{ .{ "attn.to_qkv", 3 * vd, vd }, .{ "attn.to_out", vd, vd }, .{ "ff.w1", 8 * vd, vd }, .{ "ff.w2", vd, 4 * vd } }) |l| {
        try vae.rand(vp ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .BF16, 0.2);
        try vae.rand(vp ++ l[0] ++ ".bias", .{}, &.{l[1]}, .BF16, 0.1);
    }
    inline for (.{ "norm1.weight", "norm2.weight", "scale1", "scale2" }) |n| try vae.fill(vp ++ n, .{}, &.{vd}, .BF16, 1);
    if (encoder) try fixtureVaeEncoder(&vae);
    return vae.bytes();
}

fn fixtureVaeEncoder(vae: *sdk.tensors.Tensors) !void {
    const V = @import("vae.zig");
    var drawn: std.ArrayList(struct { o: u64, i: u64, k: u64, name: []const u8 }) = .empty;
    const conv = struct {
        fn f(t: *sdk.tensors.Tensors, seen: anytype, name: []const u8, o: u64, i: u64, k: u64) !void {
            for (seen.items) |d| if (d.o == o and d.i == i and d.k == k) return t.alias("{s}", .{name}, d.name);
            const kd: []const u64 = if (k == 3) &.{ o, i, 3, 3, 3 } else &.{ o, i, 1, 1, 1 };
            try t.rand("{s}", .{name}, kd, .BF16, 0.02);
            try seen.append(t.a, .{ .o = o, .i = i, .k = k, .name = name });
        }
    }.f;
    const vec = struct {
        fn f(t: *sdk.tensors.Tensors, name: []const u8, n: u64, v: f32) !void {
            try t.fill("{s}", .{name}, &.{n}, .BF16, v);
        }
    }.f;
    const a = vae.a;
    try conv(vae, &drawn, "encoder.conv_in.weight", V.ENC_CH, 3, 3);
    try vec(vae, "encoder.conv_in.bias", V.ENC_CH, 0);
    for (0..V.ENC_LEVELS) |lv| {
        for (0..V.ENC_RES_BLOCKS) |bi| {
            const in_ch: u64 = if (bi == 0) V.encBlockIn(lv) else V.encBlockMid(lv);
            const mid: u64 = V.encBlockMid(lv);
            const p = try std.fmt.allocPrint(a, "encoder.down.{d}.block.{d}.", .{ lv, bi });
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm1.weight" }), in_ch, 1);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm1.bias" }), in_ch, 0);
            try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "conv1.weight" }), mid, in_ch, 3);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "conv1.bias" }), mid, 0);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm2.weight" }), mid, 1);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "norm2.bias" }), mid, 0);
            try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "conv2.weight" }), mid, mid, 3);
            try vec(vae, try std.mem.concat(a, u8, &.{ p, "conv2.bias" }), mid, 0);
            if (in_ch != mid) {
                try conv(vae, &drawn, try std.mem.concat(a, u8, &.{ p, "nin_shortcut.weight" }), mid, in_ch, 1);
                try vec(vae, try std.mem.concat(a, u8, &.{ p, "nin_shortcut.bias" }), mid, 0);
            }
        }
        if (V.encHasDown(lv)) {
            const mid: u64 = V.encBlockMid(lv);
            try conv(vae, &drawn, try std.fmt.allocPrint(a, "encoder.down.{d}.downsample.conv.weight", .{lv}), mid, mid, 3);
            try vec(vae, try std.fmt.allocPrint(a, "encoder.down.{d}.downsample.conv.bias", .{lv}), mid, 0);
        }
    }
    const top: u64 = V.encBlockMid(V.ENC_LEVELS - 1);
    try vec(vae, "encoder.norm_out.weight", top, 1);
    try vec(vae, "encoder.norm_out.bias", top, 0);
    try conv(vae, &drawn, "encoder.conv_out.weight", 48, top, 3);
    try vec(vae, "encoder.conv_out.bias", 48, 0);
    try conv(vae, &drawn, "quant_conv.weight", 48, 48, 1);
    try vec(vae, "quant_conv.bias", 48, 0);
}

// ── tests ──

const testing = std.testing;

/// Free RAM the tiny pack's request cannot fit: room for the weights but not the request in one memory, too little for
/// the weights alone on a discrete CUDA card.
pub fn noRoom() u64 {
    return if (mlx.cudaAvailable() and !mlx.cudaIntegrated()) 1024 else 1 << 20;
}

test "minimax_h3 plugin: a request that names no canvas runs the pack's trained canvas, not a toy one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const got = (try pack.run("{\"prompt\":\"a red ball rolls\",\"num_frames\":5,\"steps\":2,\"seed\":3,\"fast\":false}")).ok;
    try testing.expect(std.mem.startsWith(u8, got, "\"frames\":5,\"height\":768,\"width\":1344,"));
}

test "minimax_h3 plugin: a seeded clip on the tiny pack is deterministic JSON members; bad fields are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expect(std.mem.startsWith(u8, first, "\"frames\":5,\"height\":64,\"width\":64,\"fps\":24,\"format\":\"rgb8\",\"data\":\""));
    try testing.expectEqualStrings(first, (try pack.run(pack.fx.body)).ok);
    inline for (.{
        .{ "{}", "missing 'prompt'" },
        .{ "{\"prompt\":\"x\",\"driving_audio\":\"AAAA\"}", "'driving_audio' requires audio_vae.safetensors" },
        .{ "{\"prompt\":\"x\",\"driving_audio_sinc\":true}", "'driving_audio_sinc' requires FL2VA driving_audio" },
        .{ "{\"prompt\":\"x\",\"driving_mlx_noise\":false}", "'driving_mlx_noise' requires FL2VA driving_audio" },
        .{ "{\"prompt\":\"x\",\"driving_audio\":\"AAAA\",\"driving_audio_sinc\":1}", "'driving_audio_sinc' must be a boolean" },
        .{ "{\"prompt\":\"x\",\"driving_audio\":\"AAAA\",\"driving_mlx_noise\":\"true\"}", "'driving_mlx_noise' must be a boolean" },
        .{ "{\"prompt\":\"x\",\"width\":70}", "width and height must be multiples of 32" },
        .{ "{\"prompt\":\"x\",\"steps\":0}", "'steps' must be in [1,100]" },
        .{ "{\"prompt\":\"x\",\"chain_windows\":7}", "chain_windows must be 1-6" },
        .{ "{\"prompt\":\"x\",\"ref_images\":[\"AAAA\"]}", "this MiniMax-H3 pack does not support references (it declares no 'ref2va' task) — load a REF2VA checkpoint" },
        .{ "{\"prompt\":\"x\",\"turbo\":true}", "this pack has no turbo_lora.safetensors — download minimax_h3_turbo_4step_ema_ckpt850.safetensors from hf.co/larryvrh/MiniMax-H3-Turbo-Lora (Apache-2.0) into the model folder as turbo_lora.safetensors" },
        .{ "{\"prompt\":\"x\",\"first_frame_image\":\"!!\"}", "keyframe image is not valid base64" },
    }) |c| try testing.expectEqualStrings(c[1], (try pack.run(c[0])).refused.why.slice());
}

test "minimax_h3 plugin: a canvas past the live memory is refused before any stage loads, naming its numbers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = noRoom() };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(pack.fx.body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.startsWith(u8, buf[0..len], "64x64 x 5 frames needs ~"));
    try testing.expect(std.mem.endsWith(u8, buf[0..len], "GB is available: use a smaller canvas or fewer frames"));

    const a = arena.allocator();
    var fx = try refTasksFixture(a, false, "\"tasks\":[\"refa2v\"]");
    fx.files = try std.mem.concat(a, sdk.fixture.File, &.{ fx.files, &.{.{ .name = "audio_vae.safetensors", .bytes = "unused" }} });
    var avatar = try MediaPack.openFixture(a, fx);
    defer avatar.close();
    const avatar_dir = avatar.mem.packDir();
    var joint = req;
    joint.dir = &avatar_dir;
    joint.body = .of(try std.fmt.allocPrint(a, "{{\"task\":\"ref2va\",\"prompt\":\"A speaker\",\"motion_prompt\":\"Hello\",\"steps\":2,\"width\":672,\"height\":672,\"num_frames\":56,\"ref_images\":{s}}}", .{try testFrames(a, 1, 64, 64)}));
    const refusal = table.step(avatar.engine, &joint, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expectEqual(@TypeOf(refusal.code).too_large, refusal.code);
    try testing.expect(std.mem.indexOf(u8, buf[0..len], "video and audio codecs") != null);
    const engine: *Engine = @ptrCast(@alignCast(avatar.engine));
    try testing.expect(!engine.resident.held());
}

test "minimax_h3 plugin: a reference the server cannot use is refused by name, never dropped" {
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    const m: abi.Machine = .{};
    const req: abi.Request = .{ .body = .of("{}"), .machine = &m, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const cases = [_]struct { body: []const u8, needle: []const u8 }{
        .{ .body = "{\"ref_images\":[\"QUJD\",\"!!!!\"]}", .needle = "'ref_images'[1]" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\",\"QUJD\",\"!!!!\"]}]}", .needle = "frames[2]" },
        .{ .body = "{\"ref_audios\":[\"!!!!\"]}", .needle = "'ref_audios'[0]" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\"],\"audio\":\"QUJD\"}]}", .needle = "'ref_videos'[0].audio" },
        .{ .body = "{\"ref_videos\":[{\"frames\":[\"QUJD\",1]}]}", .needle = "'ref_videos'[0].frames" },
        .{ .body = "{\"ref_images\":[\"QUJD\"],\"ref_image_size\":\"huge\"}", .needle = "ref_image_size" },
        .{ .body = "{\"ref_images\":[\"QUJDRA==\"]}", .needle = "could not decode 'ref_images'[0]" },
    };
    for (cases) |c| {
        var b = job.Body.parse(testing.allocator, c.body).?;
        defer b.deinit();
        var out: std.ArrayList(h3.RefMedia) = .empty;
        defer {
            for (out.items) |*r| r.deinit();
            out.deinit(gpa);
        }
        len = 0;
        const v = (try references(&req, &b, 864, 480, 124, false, false, s, &out)) orelse return error.ExpectedRejection;
        const msg = if (len > 0) buf[0..len] else v.why.slice();
        testing.expect(std.mem.indexOf(u8, msg, c.needle) != null) catch |e| {
            std.debug.print("{s}: {s}\n", .{ c.body, msg });
            return e;
        };
    }
    // No reference fields at all is not a rejection: the feature is simply off.
    var none_b = job.Body.parse(testing.allocator, "{\"prompt\":\"x\"}").?;
    defer none_b.deinit();
    var none: std.ArrayList(h3.RefMedia) = .empty;
    defer none.deinit(gpa);
    try testing.expect((try references(&req, &none_b, 864, 480, 124, false, false, s, &none)) == null);
    try testing.expectEqual(@as(usize, 0), none.items.len);
}

test "minimax_h3 plugin: too many references are refused before any is decoded" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const cases = [_]struct { body: []const u8, chained: bool = false, needle: []const u8 }{
        .{ .body = "{\"ref_images\":[\"!\",\"!\",\"!\",\"!\",\"!\",\"!\",\"!\",\"!\",\"!\",\"!\"]}", .needle = "'ref_images' takes at most 9" },
        .{ .body = "{\"ref_videos\":[{},{},{}]}", .chained = true, .needle = "at most 2 with" },
        .{ .body = "{\"ref_audios\":[\"!\",\"!\",\"!\",\"!\"]}", .needle = "'ref_audios' takes at most 3" },
    };
    for (cases) |c| {
        var buf: [256]u8 = undefined;
        var len: usize = 0;
        const req: abi.Request = .{ .body = .of(c.body), .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
        var b = job.Body.parse(testing.allocator, c.body).?;
        defer b.deinit();
        var out: std.ArrayList(h3.RefMedia) = .empty;
        defer out.deinit(gpa);
        const v = (try references(&req, &b, 64, 64, 5, c.chained, false, s, &out)) orelse return error.ExpectedRejection;
        const msg = if (len > 0) buf[0..len] else v.why.slice();
        testing.expect(std.mem.indexOf(u8, msg, c.needle) != null) catch |e| {
            std.debug.print("{s}: {s}\n", .{ c.body, msg });
            return e;
        };
    }
    // Frames past the generation's length are never used, so they are never decoded.
    const video = try testFrames(a, 5, 64, 64);
    const body = try std.fmt.allocPrint(a, "{{\"ref_videos\":[{{\"frames\":{s},\"!\"]}}]}}", .{video[0 .. video.len - 1]});
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    const req: abi.Request = .{ .body = .of(body), .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    var b = job.Body.parse(testing.allocator, body).?;
    defer b.deinit();
    var out: std.ArrayList(h3.RefMedia) = .empty;
    defer {
        for (out.items) |*ref| ref.deinit();
        out.deinit(gpa);
    }
    testing.expect(try references(&req, &b, 64, 64, 5, false, false, s, &out) == null) catch |e| {
        std.debug.print("{s}\n", .{buf[0..len]});
        return e;
    };
}

test "minimax_h3 plugin: valid references leave no refusal to mask a later failure" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const image = try testFrames(a, 1, 64, 64);
    const video = try testFrames(a, 5, 64, 64);
    for ([_][]const u8{
        try std.fmt.allocPrint(a, "{{\"ref_images\":{s}}}", .{image}),
        try std.fmt.allocPrint(a, "{{\"ref_videos\":[{{\"frames\":{s}}}]}}", .{video}),
    }) |body| {
        var buf: [256]u8 = undefined;
        var len: usize = 0;
        const req: abi.Request = .{ .body = .of(body), .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
        var b = job.Body.parse(testing.allocator, body).?;
        defer b.deinit();
        var out: std.ArrayList(h3.RefMedia) = .empty;
        defer {
            for (out.items) |*ref| ref.deinit();
            out.deinit(gpa);
        }
        try testing.expect(try references(&req, &b, 64, 64, 5, false, false, s, &out) == null);
        try testing.expectEqual(@as(usize, 1), out.items.len);
        try testing.expectEqualStrings("", buf[0..len]);
    }
}

test "minimax_h3 plugin: reference audio arrives as 32 kHz stereo in the encoder's planar shape" {
    // The audio VAE is mono and takes the stereo channels on the batch axis, so interleaved -> [2, L] is a
    // de-interleave, not a reshape (a reshape runs and encodes a channel-swapped chirp).
    const inter = [_]f32{ 0.0, 0.5, 0.1, 0.6, 0.2, 0.7 };
    const arr = try planar(&inter);
    defer _ = mlx.mlx_array_free(arr);
    try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(arr));
    try mlx.check(mlx.mlx_array_eval(arr));
    const d = mlx.mlx_array_data_float32(arr).?;
    for ([_]f32{ 0.0, 0.1, 0.2, 0.5, 0.6, 0.7 }, 0..) |v, i| try testing.expectApproxEqAbs(v, d[i], 1e-6);
    // A 16 kHz mono clip comes back at the VAE's 32 kHz in stereo: the latent-frame count is computed from the
    // rate, so a clip left at its own rate halves the reference's length.
    var mono: [1600]f32 = undefined;
    for (&mono, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 100)) / 100.0;
    const wav_bytes = try wav.encodePcm16(testing.allocator, &mono, 16000, 1);
    defer testing.allocator.free(wav_bytes);
    const b64 = try testing.allocator.alloc(u8, std.base64.standard.Encoder.calcSize(wav_bytes.len));
    defer testing.allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, wav_bytes);
    const pcm = try wav32kStereo(b64);
    defer gpa.free(pcm);
    try testing.expectEqual(@as(usize, 3200 * 2), pcm.len);
    // Duplicated, not summed: both channels carry the mono signal.
    try testing.expectApproxEqAbs(pcm[0], pcm[1], 1e-6);
    try testing.expectApproxEqAbs(pcm[200], pcm[201], 1e-6);
}

/// `n` base64 PNG frames at `w`x`h`, each a different gradient, as a JSON array.
fn testFrames(a: std.mem.Allocator, n: usize, w: u32, h: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, '[');
    const rgb = try a.alloc(u8, @as(usize, w) * h * 3);
    for (0..n) |f| {
        for (0..h) |y| for (0..w) |x| {
            const p = (y * w + x) * 3;
            rgb[p] = @intCast((x * 4 + f * 40) % 256);
            rgb[p + 1] = @intCast((y * 4) % 256);
            rgb[p + 2] = @intCast((x + y + f * 17) % 256);
        };
        const png = try @import("../../sdk/media/png.zig").encodeRgb(a, rgb, w, h);
        const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(png.len));
        _ = std.base64.standard.Encoder.encode(b64, png);
        try out.print(a, "{s}\"{s}\"", .{ if (f == 0) "" else ",", b64 });
    }
    try out.append(a, ']');
    return out.items;
}

fn testWav(a: std.mem.Allocator, samples: usize) ![]u8 {
    const pcm = try a.alloc(f32, samples * 2);
    for (pcm, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.01) * 0.3;
    const bytes = try wav.encodePcm16(a, pcm, 32000, 2);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    _ = std.base64.standard.Encoder.encode(b64, bytes);
    return b64;
}

test "minimax_h3 plugin: init_video and init_step are refused by name unless the clip matches the run" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const m: abi.Machine = .{};
    const req: abi.Request = .{ .body = .of("{}"), .machine = &m, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const five = try testFrames(a, 5, 64, 64);
    const four = try testFrames(a, 4, 64, 64);
    const narrow = try testFrames(a, 5, 32, 64);
    const audio_t = h3.temporalShape(5).audio_t;
    const want_samples = audio_t * @import("audio.zig").HOP_LENGTH;
    const base: InitNeeds = .{ .width = 64, .height = 64, .frame_count = 5, .requested_frames = 5, .audio_t = audio_t, .steps = 2, .pdd = false, .chain_windows = 1, .audio_vae = true };
    var pdd = base;
    pdd.pdd = true;
    var chained = base;
    chained.chain_windows = 2;
    var one_step = base;
    one_step.steps = 1;
    var silent_pack = base;
    silent_pack.audio_vae = false;
    const cases = [_]struct { body: []const u8, need: InitNeeds, needle: []const u8 }{
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "'init_video' needs 'init_step'" },
        .{ .body = "{\"init_step\":1}", .need = base, .needle = "'init_step' needs 'init_video'" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = pdd, .needle = "PDD student" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = chained, .needle = "chained windows" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = one_step, .needle = "at least 2 steps; this run has 1" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":0,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "must be in [1, 1] for this 2-step run; got 0" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":2,\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "got 2" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":\"1\",\"init_video\":{{\"frames\":{s}}}}}", .{five}), .need = base, .needle = "'init_step' must be an integer" },
        .{ .body = "{\"init_step\":1,\"init_video\":[\"QUJD\"]}", .need = base, .needle = "'init_video' must be an object" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{four}), .need = base, .needle = "has 4 frames; this request needs exactly 5" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{narrow}), .need = base, .needle = "'init_video'.frames[0] is 32x64; every frame must be exactly 64x64" },
        .{ .body = "{\"init_step\":1,\"init_video\":{\"frames\":[\"QUJD\",\"!!!!\",\"QUJD\",\"QUJD\",\"QUJD\"]}}", .need = base, .needle = "could not decode 'init_video'.frames[0]" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples) }), .need = silent_pack, .needle = "needs the pack's audio VAE" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"QUJD\"}}}}", .{five}), .need = base, .needle = "'init_video'.audio must be a PCM16" },
        .{ .body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples / 2) }), .need = base, .needle = "this clip's soundtrack is" },
        // A bad soundtrack is refused before a bad frame is decoded.
        .{ .body = "{\"init_step\":1,\"init_video\":{\"frames\":[\"QUJD\",\"!!!!\",\"QUJD\",\"QUJD\",\"QUJD\"],\"audio\":\"QUJD\"}}", .need = base, .needle = "'init_video'.audio must be a PCM16" },
    };
    for (cases) |c| {
        var b = job.Body.parse(testing.allocator, c.body).?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        len = 0;
        const v = (try initClip(&req, &b, c.need, s, &out)) orelse {
            std.debug.print("accepted: {s}\n", .{c.needle});
            return error.ExpectedRejection;
        };
        const msg = if (len > 0) buf[0..len] else v.why.slice();
        testing.expect(std.mem.indexOf(u8, msg, c.needle) != null) catch |e| {
            std.debug.print("want '{s}', got '{s}'\n", .{ c.needle, msg });
            return e;
        };
    }
    // Neither field: the feature is off.
    {
        var b = job.Body.parse(testing.allocator, "{\"prompt\":\"x\"}").?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        try testing.expect((try initClip(&req, &b, base, s, &out)) == null);
        try testing.expect(out.clip() == null);
    }
    // A matching clip, its soundtrack 10 samples long: decoded at the canvas, the track fitted to the clip's length.
    {
        const body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s},\"audio\":\"{s}\"}}}}", .{ five, try testWav(a, want_samples + 10) });
        var b = job.Body.parse(testing.allocator, body).?;
        defer b.deinit();
        var out: InitMedia = .{};
        defer out.deinit();
        try testing.expect((try initClip(&req, &b, base, s, &out)) == null);
        const clip = out.clip().?;
        try testing.expectEqual(@as(u32, 1), clip.step);
        try testing.expectEqualSlices(c_int, &.{ 1, 3, 5, 64, 64 }, mlx.getShape(clip.pixels));
        try testing.expectEqualSlices(c_int, &.{ 2, @intCast(want_samples) }, mlx.getShape(clip.waveform.?));
        try testing.expect(clip.soundtrackSource() == .sent);
    }
    // No soundtrack: silence of the clip's length on a pack with an audio VAE, none on a pack without one.
    {
        const body = try std.fmt.allocPrint(a, "{{\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{five});
        for ([_]InitNeeds{ base, silent_pack }) |need| {
            var b = job.Body.parse(testing.allocator, body).?;
            defer b.deinit();
            var out: InitMedia = .{};
            defer out.deinit();
            try testing.expect((try initClip(&req, &b, need, s, &out)) == null);
            const clip = out.clip().?;
            if (!need.audio_vae) {
                try testing.expect(clip.waveform == null);
                try testing.expect(clip.soundtrackSource() == .none);
                continue;
            }
            try testing.expect(clip.soundtrackSource() == .silence);
            const track = clip.waveform orelse return error.NoSilence;
            try testing.expectEqualSlices(c_int, &.{ 2, @intCast(want_samples) }, mlx.getShape(track));
            try mlx.check(mlx.mlx_array_eval(track));
            const data = mlx.mlx_array_data_float32(track).?[0 .. 2 * want_samples];
            for (data) |x| try testing.expectEqual(@as(f32, 0), x);
        }
    }
}

test "minimax_h3 plugin: init_step without init_video is refused through the step" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    try testing.expect(std.mem.startsWith(u8, (try pack.run("{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"steps\":2,\"init_step\":1}")).refused.why.slice(), "'init_step' needs 'init_video'"));
}

test "minimax_h3 plugin: a soundtrack within one latent frame is fitted to the clip, a longer miss is not" {
    const pcm = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }; // 3 stereo frames
    const longer = (try fitSoundtrack(&pcm, 5)).?;
    defer gpa.free(longer);
    try testing.expectEqualSlices(f32, &.{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0, 0, 0, 0 }, longer);
    const shorter = (try fitSoundtrack(&pcm, 2)).?;
    defer gpa.free(shorter);
    try testing.expectEqualSlices(f32, &.{ 0.1, 0.2, 0.3, 0.4 }, shorter);
    try testing.expect((try fitSoundtrack(&pcm, 3 + @import("audio.zig").HOP_LENGTH + 1)) == null);
}

/// The conformance pack with the video VAE's encoder: what an `init_video` run needs.
const EncoderPackRoot = struct {
    pub const plugin = config.plugin;
    pub const table = @import("plugin.zig").table;
    pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
        var fx = try @import("plugin.zig").conformanceFixture(a);
        const files = try a.dupe(sdk.fixture.File, fx.files);
        for (files) |*f| if (std.mem.eql(u8, f.name, "video_vae.safetensors")) {
            f.bytes = try fixtureVae(a, true);
        };
        fx.files = files;
        return fx;
    }
};

test "minimax_h3 plugin: an init_video encode that cannot fit even unlifted is refused by name before any stage loads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(EncoderPackRoot).open(a);
    defer pack.close();
    const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{try testFrames(a, 5, 32, 32)});
    // 4 GB free holds the tiny DiT stage but not one 256-px tile pass.
    const m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 4 << 30 };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.startsWith(u8, buf[0..len], "the 'init_video' encode needs ~"));
    try testing.expect(std.mem.endsWith(u8, buf[0..len], "4.0 GB is available"));
}

test "minimax_h3 plugin: an init_video run starts from the clip at init_step; a run without one is unchanged" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var plain = try MediaPack.open(a);
    defer plain.close();
    const no_init = try a.dupe(u8, (try plain.run(plain.fx.body)).ok);

    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(EncoderPackRoot).open(a);
    defer pack.close();
    // The encoder's weights change nothing for a run that does not ask for it.
    try testing.expectEqualStrings(no_init, (try pack.run(pack.fx.body)).ok);

    // 32x32: the encoder is the checkpoint's full width, and its CPU convs at 64x64 cost gigabytes.
    const plain_32 = "{\"prompt\":\"a red ball rolls\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"seed\":3,\"fast\":false";
    const no_init_32 = try a.dupe(u8, (try pack.run(plain_32 ++ "}")).ok);
    const body = try std.fmt.allocPrint(a, "{s},\"init_step\":1,\"init_video\":{{\"frames\":{s}}}}}", .{ plain_32, try testFrames(a, 5, 32, 32) });
    const first = switch (try pack.run(body)) {
        .ok => |o| try a.dupe(u8, o),
        .refused => |v| {
            std.debug.print("init run refused: {s}\n", .{v.why.slice()});
            return error.InitRunRefused;
        },
    };
    try testing.expect(std.mem.startsWith(u8, first, "\"frames\":5,\"height\":32,\"width\":32,\"fps\":24,\"format\":\"rgb8\",\"data\":\""));
    try testing.expectEqual(no_init_32.len, first.len);
    try testing.expect(!std.mem.eql(u8, no_init_32, first));
    try testing.expectEqualStrings(first, (try pack.run(body)).ok);
}

fn refTasksFixture(a: std.mem.Allocator, with_encoder: bool, tasks: []const u8) !sdk.fixture.Fixture {
    var fx = if (with_encoder) try EncoderPackRoot.conformanceFixture(a) else try conformanceFixture(a);
    const files = try a.dupe(sdk.fixture.File, fx.files);
    for (files) |*f| if (std.mem.eql(u8, f.name, "config.json")) {
        const s1 = try std.mem.replaceOwned(u8, a, f.bytes, "\"partition\":\"fl2va\"", "\"partition\":\"ref2va\"");
        f.bytes = try std.mem.replaceOwned(u8, a, s1, "\"tasks\":[\"t2va\",\"fl2va\"]", tasks);
    };
    fx.files = files;
    return fx;
}

const RefChainPackRoot = struct {
    pub const plugin = config.plugin;
    pub const table = @import("plugin.zig").table;
    pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
        return refTasksFixture(a, false, "\"tasks\":[\"t2va\",\"ref2va\"]");
    }
};

const OmniChainPackRoot = struct {
    pub const plugin = config.plugin;
    pub const table = @import("plugin.zig").table;
    pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
        return refTasksFixture(a, true, "\"tasks\":[\"ref2va\"]");
    }
};

test "minimax_h3 plugin: REF2VA pack admits chain_windows and bills continuation rows before loading" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(RefChainPackRoot).open(arena.allocator());
    defer pack.close();

    // Verify REF2VA chain_windows: 2 clears pre-load gating and bills target (2*4 + 2*8 = 24) + continuation (2*4 = 8) = 32 rows.
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = noRoom() };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of("{\"prompt\":\"x\",\"width\":64,\"height\":64,\"num_frames\":5,\"steps\":2,\"chain_windows\":2}"), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.indexOf(u8, buf[0..len], "for 32 sequence rows") != null);
}

test "minimax_h3 plugin: ref-only Omni pack enforces chained ref caps and bills user refs + continuation" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(OmniChainPackRoot).open(a);
    defer pack.close();
    const five_fr = try testFrames(a, 5, 32, 32);
    // Missing visual ref is still refused on a ref-only pack even when chaining.
    const no_ref = try pack.run("{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"chain_windows\":2}");
    try testing.expect(std.mem.indexOf(u8, no_ref.refused.why.slice(), "attach at least one image or video") != null);
    // 3 ref_videos or 12 combined refs are refused with chain_windows > 1 because the continuation slot needs 1 video/total slot.
    const three_vid_body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"chain_windows\":2,\"ref_videos\":[{{\"frames\":{s}}},{{\"frames\":{s}}},{{\"frames\":{s}}}]}}", .{ five_fr, five_fr, five_fr });
    const rv3 = try pack.run(three_vid_body);
    try testing.expect(std.mem.indexOf(u8, rv3.refused.why.slice(), "at most 2") != null);
    const wav_b64 = try testWav(a, 1600);
    const nine_imgs = try testFrames(a, 9, 32, 32);
    const twelve_total_body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"chain_windows\":2,\"ref_images\":{s},\"ref_videos\":[{{\"frames\":{s}}},{{\"frames\":{s}}}],\"ref_audios\":[\"{s}\"]}}", .{ nine_imgs, five_fr, five_fr, wav_b64 });
    const tot12 = try pack.run(twelve_total_body);
    try testing.expect(std.mem.indexOf(u8, tot12.refused.why.slice(), "at most 11") != null);

    // 2 ref_videos + chain_windows: 2 clears cap and ref decoding, billing target (2*1 + 2*8 = 18) + 2 ref_videos (4) + continuation (2) = 24 rows.
    const two_vid_body = try std.fmt.allocPrint(a, "{{\"prompt\":\"<Video 1> moves\",\"width\":32,\"height\":32,\"num_frames\":5,\"steps\":2,\"chain_windows\":2,\"ref_videos\":[{{\"frames\":{s}}},{{\"frames\":{s}}}]}}", .{ five_fr, five_fr });
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = noRoom() };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(two_vid_body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.indexOf(u8, buf[0..len], "for 24 sequence rows") != null);
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

test "minimax_h3 resident video: keep the decoder for a second regular H3 clip and release it with the model" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!config.residentEnabled()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const dir = pack.mem.packDir();
    const memory = abi.Machine{ .ram_total = 64 << 30, .ram_available = 60 << 30 };
    const req = abi.Request{ .body = .of(pack.fx.body), .machine = &memory, .dir = &dir };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const progress = abi.Progress{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary };
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    try testing.expect(table.step(pack.engine, &req, &progress).code == .ok);
    try testing.expect(e.resident.dit != null);
    try testing.expect(e.resident.video_decoder != null);
    try testing.expect(e.resident.tokenizer != null);
    const vocabulary = e.resident.tokenizer.?.id_to_token.get(0).?.ptr;
    const first = e.resident.video_decoder.?.blocks.ptr;
    try testing.expect(table.step(pack.engine, &req, &progress).code == .ok);
    try testing.expect(first == e.resident.video_decoder.?.blocks.ptr);
    try testing.expectEqual(vocabulary, e.resident.tokenizer.?.id_to_token.get(0).?.ptr);
    _ = e.resident.release();
    try testing.expect(e.resident.tokenizer == null);
    try testing.expect(!e.resident.held());
}

test "minimax_h3 realita driving audio collapses identical channels only" {
    const same = [_]f32{ 1, 1, -0.5, -0.5 };
    const mono = try planarSized(&same, 3);
    defer _ = mlx.mlx_array_free(mono);
    try testing.expectEqualSlices(c_int, &.{ 1, 3 }, mlx.getShape(mono));
    try testing.expectEqualSlices(f32, &.{ 1, -0.5, 0 }, mlx.mlx_array_data_float32(mono).?[0..3]);
    const stereo = try planarSized(&.{ 1, 1, -0.5, -0.4 }, 3);
    defer _ = mlx.mlx_array_free(stereo);
    try testing.expectEqualSlices(c_int, &.{ 2, 3 }, mlx.getShape(stereo));
    const reference = try planar(&same);
    defer _ = mlx.mlx_array_free(reference);
    try testing.expectEqualSlices(c_int, &.{ 2, 2 }, mlx.getShape(reference));
}

test "minimax_h3 plugin: Realita requires a portrait, driving WAV and a supported step count" {
    const RealitaPack = struct {
        pub const plugin = config.plugin;
        pub const table = @import("plugin.zig").table;
        pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
            return refTasksFixture(a, false, "\"tasks\":[\"refa2v\"]");
        }
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(RealitaPack).open(arena.allocator());
    defer pack.close();
    inline for (.{
        .{ "{\"prompt\":\"x\"}", "ref_images" },
        .{ "{\"prompt\":\"x\",\"ref_images\":[\"AAAA\"]}", "driving_audio" },
        .{ "{\"prompt\":\"x\",\"steps\":3}", "ref_images" },
        .{ "{\"prompt\":\"x\",\"steps\":2}", "ref_images" },
        .{ "{\"prompt\":\"x\",\"steps\":5}", "2, 3 or 4 steps" },
        .{ "{\"prompt\":\"x\",\"steps\":1}", "2, 3 or 4 steps" },
        .{ "{\"prompt\":\"x\",\"num_frames\":5}", "22" },
        .{ "{\"prompt\":\"x\",\"height\":0}", "height" },
        .{ "{\"prompt\":\"x\",\"chain_windows\":2}", "chain_windows" },
        .{ "{\"prompt\":\"x\",\"motion_prompt\":1}", "motion_prompt" },
        .{ "{\"prompt\":\"x\",\"task\":\"other\"}", "task" },
        .{ "{\"prompt\":\"x\",\"preview_only\":true}", "preview_only" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"driving_audio\":\"AAA\"}", "driving_audio" },
        .{ "{\"prompt\":\"x\",\"task\":\"refa2va\"}", "ref_audios" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"ref_audios\":[\"bad\"]}", "ref_audios" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\"}", "motion_prompt" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"motion_prompt\":\"hi\"}", "num_frames" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"segments\":[]}", "segments" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"segments\":[{\"end_frame\":21,\"motion_text\":\"hello\"}]}", "ref_images" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"segments\":[{\"end_frame\":20,\"motion_text\":\"hello\"}]}", "end_frame" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"segments\":[{\"end_frame\":22,\"motion_text\":\"hello\"}]}", "end_frame" },
        .{ "{\"prompt\":\"x\",\"task\":\"ref2va\",\"segments\":[{\"end_frame\":17,\"motion_text\":\"a\"},{\"end_frame\":39,\"motion_text\":\"b\"}]}", "end_frame" },
    }) |c| {
        const outcome = try pack.run(c[0]);
        try testing.expect(outcome == .refused);
        try testing.expect(std.mem.indexOf(u8, outcome.refused.why.slice(), c[1]) != null);
    }
}

test "minimax_h3 driving_audio: FL2VA validates before encoding and releases both keyframes on cancellation" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try EncoderPackRoot.conformanceFixture(a);
    fx.files = try std.mem.concat(a, sdk.fixture.File, &.{ fx.files, &.{.{ .name = "audio_vae.safetensors", .bytes = "unused" }} });
    var pack = try MediaPack.openFixture(a, fx);
    defer pack.close();
    const frames = try testFrames(a, 1, 32, 32);
    const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":32,\"height\":32,\"num_frames\":5,\"first_frame_image\":{s},\"last_frame_image\":{s},\"driving_audio\":\"{s}\"}}", .{ frames[1 .. frames.len - 1], frames[1 .. frames.len - 1], try testWav(a, 6667) });
    const long_body = try std.mem.replaceOwned(u8, a, body, "\"x\"", "\"" ++ @as([32768]u8, @splat('a')) ++ "\"");
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = noRoom() };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(long_body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.indexOf(u8, buf[0..len], try std.fmt.allocPrint(a, "for {d} sequence rows", .{config.requestRows(32, 32, 5, 2) + 32768})) != null);
    try pack.expectLeaves(body, &.{}, "Encoding audio", 0);
    inline for (.{
        .{ "!!!!", "WAV" }, .{ "QUJD", "WAV" }, .{ try testWav(a, 0), "WAV" }, .{ try testWav(a, 7468), "duration" },
    }) |case| {
        const bad_body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"num_frames\":5,\"first_frame_image\":{s},\"driving_audio\":\"{s}\"}}", .{ frames[1 .. frames.len - 1], case[0] });
        const reason = (try pack.run(bad_body)).refused.why.slice();
        try testing.expect(std.mem.startsWith(u8, reason, "'driving_audio'") and std.mem.indexOf(u8, reason, case[1]) != null);
    }
    for ([_][]const u8{ "\"chain_windows\":2", "\"init_step\":1", "\"turbo\":true" }) |extra| {
        const bad_body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"driving_audio\":\"AAAA\",{s}}}", .{extra});
        try testing.expect(std.mem.indexOf(u8, (try pack.run(bad_body)).refused.why.slice(), extra[1..std.mem.indexOfScalarPos(u8, extra, 1, '"').?]) != null);
    }
    const missing = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"num_frames\":5,\"driving_audio\":\"{s}\"}}", .{try testWav(a, 6667)});
    try testing.expect(std.mem.indexOf(u8, (try pack.run(missing)).refused.why.slice(), "first_frame_image") != null);
    var other = try MediaPack.openFixture(a, try refTasksFixture(a, false, "\"tasks\":[\"t2va\",\"ref2va\"]"));
    defer other.close();
    try testing.expect(std.mem.indexOf(u8, (try other.run("{\"prompt\":\"x\",\"driving_audio\":\"AAAA\"}")).refused.why.slice(), "FL2VA") != null);
}

test "minimax_h3 driving_audio: fixed rows survive full and cached steps independently of seed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    const paths: h3.GenPaths = .{
        .tokenizer_dir = e.model_dir,
        .text_encoder = try e.path("text_encoder.safetensors"),
        .dit = try e.path("transformer.safetensors"),
        .vae = try e.path("video_vae.safetensors"),
    };
    defer for ([_][]const u8{ paths.text_encoder, paths.dit, paths.vae }) |p| gpa.free(p);
    var data: [32 * 2 * 8]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / data.len;
    const z = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 32, 2, 8 }, 4, .float32);
    defer _ = mlx.mlx_array_free(z);
    const rows = try h3.audioLatentToRows(z, pack.stream);
    defer _ = mlx.mlx_array_free(rows);
    const Gone = struct {
        fn report(_: *anyopaque, _: []const u8, _: u32, _: u32) void {}
        fn cancelled(_: *anyopaque) bool {
            return true;
        }
    };
    var chain: h3.GenRequest = .{ .geometry = e.geometry, .prompt = "x", .width = 64, .height = 64, .frames = 5, .steps = 4, .fixed_audio_rows = &.{ rows, rows }, .chain_windows = 2, .chain_total_frames = 10 };
    const stop: @import("../../sdk/media/progress.zig").Progress = .{ .ctx = e, .cb = Gone.report, .cancelled_cb = Gone.cancelled, .yields = false };
    try testing.expectError(error.UnsupportedDrivingAudio, h3.generate(a, testing.io, paths, chain, stop, pack.stream));
    chain.chain_total_frames = 9;
    chain.chain_prompts = &.{"first"};
    try testing.expectError(error.UnsupportedDrivingAudio, h3.generate(a, testing.io, paths, chain, stop, pack.stream));
    chain.chain_prompts = &.{};
    chain.frames = 22;
    chain.chain_total_frames = 42;
    try testing.expectError(error.UnsupportedDrivingAudio, h3.generate(a, testing.io, paths, chain, stop, pack.stream));
    chain.history_audio_rows = &.{rows};
    try testing.expectError(error.BadAudioShape, h3.generate(a, testing.io, paths, chain, stop, pack.stream));
    try testing.expectError(error.Cancelled, h3.generate(a, testing.io, paths, .{
        .geometry = e.geometry,
        .prompt = "x",
        .width = 64,
        .height = 64,
        .frames = 5,
        .steps = 4,
        .fixed_audio_rows = &.{rows},
        .resident = &e.resident,
    }, .{ .ctx = e, .cb = Gone.report, .cancelled_cb = Gone.cancelled, .yields = false }, pack.stream));
    try testing.expect(e.resident.dit == null and e.resident.te == null);
    for ([_]u64{ 1, 2 }) |seed| {
        var res = try h3.generate(a, testing.io, paths, .{
            .geometry = e.geometry,
            .prompt = "x",
            .steps = 4,
            .width = 64,
            .height = 64,
            .frames = 5,
            .seed = seed,
            .fixed_audio_rows = &.{rows},
            .speed = .{ .step_cache = if (seed == 1) 0 else 1e9, .bcast_k = 0 },
        }, null, pack.stream);
        defer res.deinit();
        try testing.expect(res.audio == null);
        const back = res.audio_latent;
        try mlx.check(mlx.mlx_array_eval(back));
        try testing.expectEqualSlices(f32, &data, mlx.mlx_array_data_float32(back).?[0..data.len]);
    }
}

test "minimax_h3 driving_audio: mono to stereo, picture length vs latent hops and invalid samples" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const samples = try a.alloc(f32, 120000);
    @memset(samples, 0.5);
    const bytes = try wav.encodePcm16Mono(a, samples, 24000);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(bytes.len));
    const enc = std.base64.standard.Encoder;
    const shape = h3.temporalShape(120);
    const drive = try drivingTrack(enc.encode(b64, bytes), 120, shape.frame_count, false);
    defer drive.deinit();
    const wave = try drive.window(0, shape);
    defer _ = mlx.mlx_array_free(wave);
    try testing.expectEqualSlices(c_int, &.{ 2, 165600 }, mlx.getShape(wave));
    try testing.expectEqual(165333 * 4, drive.pcm.len);
    try testing.expectEqualSlices(u8, &.{ 0, 64, 0, 64 }, drive.pcm[0..4]);
    try testing.expect(std.mem.allEqual(u8, drive.pcm[160000 * 4 ..], 0));
    std.mem.writeInt(u16, bytes[22..24], 3, .little);
    try testing.expectError(error.BadWav, drivingTrack(enc.encode(b64, bytes), 120, shape.frame_count, true));
    std.mem.writeInt(u16, bytes[22..24], 1, .little);
    std.mem.writeInt(u16, bytes[20..22], 3, .little);
    std.mem.writeInt(u16, bytes[34..36], 32, .little);
    std.mem.writeInt(u32, bytes[24..28], 12000, .little);
    std.mem.writeInt(u32, bytes[44..48], 0x7fc00000, .little);
    try testing.expectError(error.BadWav, drivingTrack(enc.encode(b64, bytes), 120, shape.frame_count, true));
}

test "minimax_h3 driving_audio: two and three windows accept exact shot lengths before loading" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try EncoderPackRoot.conformanceFixture(a);
    fx.files = try std.mem.concat(a, sdk.fixture.File, &.{ fx.files, &.{.{ .name = "audio_vae.safetensors", .bytes = "unused" }} });
    var pack = try MediaPack.openFixture(a, fx);
    defer pack.close();
    const frames = try testFrames(a, 1, 32, 32);
    for ([_]u32{ 2, 3 }) |n| {
        const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"width\":1024,\"height\":576,\"num_frames\":124,\"chain_windows\":{d},\"chain_total_frames\":{d},\"first_frame_image\":{s},\"driving_audio\":\"{s}\"}}", .{ n, n * 120, frames[1 .. frames.len - 1], try testWav(a, n * 160000) });
        try pack.expectLeaves(body, &.{}, "Encoding audio", 0);
    }
}

test "minimax_h3 driving_audio: shared-frame offsets and padding use the master clock" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const shape = h3.temporalShape(124);
    const drive = try drivingTrack(try testWav(arena.allocator(), 480000), 360, 360, false);
    defer drive.deinit();
    try testing.expectEqual(480000 * 4, drive.pcm.len);
    for ([_]usize{ 0, 164000, 328000 }, 0..) |start, i| {
        if (i > 0) {
            const history = try drive.history(@intCast(i), shape);
            defer _ = mlx.mlx_array_free(history);
            try testing.expectEqualSlices(c_int, &.{ 2, 24000 }, mlx.getShape(history));
            const samples = mlx.mlx_array_data_float32(history).?[0..48000];
            const first = start - 22667;
            for (0..2) |ch| for (0..24000) |j| {
                try testing.expectEqual(drive.stereo[2 * (first + j) + ch], samples[ch * 24000 + j]);
            };
        }
        const wave = try drive.window(@intCast(i), shape);
        defer _ = mlx.mlx_array_free(wave);
        const data = mlx.mlx_array_data_float32(wave).?[0 .. 2 * 165600];
        const count = @min(165333, 480000 - start);
        for (0..2) |ch| {
            const plane = data[ch * 165600 ..][0..165600];
            for (0..count) |j| if (plane[j] != drive.stereo[2 * (start + j) + ch]) return error.BadWindow;
            try testing.expect(std.mem.allEqual(f32, plane[count..], 0));
        }
    }
}

test "minimax_h3 driving_audio: sinc attenuates aliases without changing the mux track" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]u32{ 24000, 44100, 48000, 96000 }) |rate| {
        const frames: usize = rate / 5;
        const x = try a.alloc(f32, 2 * frames);
        for (0..frames) |i| {
            const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rate));
            x[2 * i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 20000 * t));
            x[2 * i + 1] = 0.25;
        }
        const bytes = try wav.encodePcm16(a, x, rate, 2);
        const enc = std.base64.standard.Encoder;
        const data = enc.encode(try a.alloc(u8, enc.calcSize(bytes.len)), bytes);
        const plain = try drivingTrack(data, 5, 5, false);
        defer plain.deinit();
        const filtered = try drivingTrack(data, 5, 5, true);
        defer filtered.deinit();
        try testing.expectEqualSlices(u8, plain.pcm, filtered.pcm);
        try testing.expectEqual(2 * 6400, filtered.stereo.len);
        for (64..6336) |i| {
            try testing.expectApproxEqAbs(@as(f32, 0.25), filtered.stereo[2 * i + 1], 0.001);
            if (rate >= 44100) try testing.expect(@abs(filtered.stereo[2 * i]) < 0.04);
        }
    }
}

test "minimax_h3 driving_audio: sinc impulses land in both overlapping windows and the carried history" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shape = h3.temporalShape(124);
    for ([_]u32{ 2, 3 }) |n| {
        const samples = try a.alloc(f32, n * 240000);
        @memset(samples, 0);
        for (1..n) |i| samples[i * 246000] = 1;
        const bytes = try wav.encodePcm16Mono(a, samples, 48000);
        const enc = std.base64.standard.Encoder;
        const data = enc.encode(try a.alloc(u8, enc.calcSize(bytes.len)), bytes);
        const drive = try drivingTrack(data, n * 120, n * 120, true);
        defer drive.deinit();
        try testing.expectEqual(n * 160000 * 4, drive.pcm.len);
        for (1..n) |i| {
            const prev = try drive.window(@intCast(i - 1), shape);
            defer _ = mlx.mlx_array_free(prev);
            const next = try drive.window(@intCast(i), shape);
            defer _ = mlx.mlx_array_free(next);
            const history = try drive.history(@intCast(i), shape);
            defer _ = mlx.mlx_array_free(history);
            for (0..2) |ch| {
                const x = mlx.mlx_array_data_float32(next).?[ch * 165600];
                try testing.expect(x > 0.6);
                try testing.expectEqual(x, mlx.mlx_array_data_float32(prev).?[ch * 165600 + 164000]);
                try testing.expectEqual(x, mlx.mlx_array_data_float32(history).?[ch * 24000 + 22667]);
            }
        }
    }
}

test "minimax_h3 explicit media dimensions must fit a positive u32" {
    var b = job.Body.parse(testing.allocator, "{\"n\":null,\"f\":2.5,\"v\":5,\"z\":0,\"large\":4294967296}").?;
    defer b.deinit();
    try testing.expect(validDimension(&b, "v") and validDimension(&b, "omitted"));
    for ([_][]const u8{ "n", "f", "z", "large" }) |key| try testing.expect(!validDimension(&b, key));
}
