//! VoxCPM2 on /v1/audio/speech. The same request may carry voice direction
//! and an independent reference recording, with no transcript.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const job = @import("../../sdk/media/job.zig");
const offload = @import("../../sdk/media/progress.zig").offload;
const wav = @import("../../sdk/media/wav.zig");
const log = @import("../../sdk/util/log.zig");
const model = @import("model.zig");
pub const config = @import("config.zig");
pub const plugin = config.plugin;
pub const table = abi.MediaTable{
    .name = .of(plugin.name),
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

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;
const Plugin = struct {
    engine: model.Model,
    out: []const u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const p = gpa.create(Plugin) catch {
        out.* = Verdict.refuse(.failed, "voxcpm2: out of memory");
        return null;
    };
    p.* = .{ .engine = model.Model.init(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch |err| {
        gpa.destroy(p);
        log.err("[voxcpm2] load: {s}\n", .{@errorName(err)});
        out.* = switch (err) {
            error.InvalidConfig => bad("voxcpm2: unsupported model geometry"),
            error.UnservedQuantMode, error.UnservedTensorDtype => bad("voxcpm2: expected BF16 or affine projections and an F32 audio VAE"),
            error.MissingWeight, error.InvalidTensorShape => bad("voxcpm2: missing or incompatible tensors"),
            else => job.failure(err, "voxcpm2: model load failed"),
        };
        return null;
    } };
    return p;
}

fn unload(ptr: *anyopaque) callconv(.c) void {
    const p: *Plugin = @ptrCast(@alignCast(ptr));
    gpa.free(p.out);
    p.engine.deinit();
    gpa.destroy(p);
}

fn bad(comptime msg: []const u8) Verdict {
    return Verdict.refuse(.unsupported, msg);
}

fn step(ptr: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const p: *Plugin = @ptrCast(@alignCast(ptr));
    gpa.free(p.out);
    p.out = &.{};
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const known = [_][]const u8{ "model", "input", "instructions", "ref_audio", "response_format", "seed", "max_tokens", "steps", "stream", "speed" };
    var fields = body.parsed.value.object.iterator();
    while (fields.next()) |kv| {
        for (known) |k| {
            if (std.mem.eql(u8, k, kv.key_ptr.*)) break;
        } else return req.refuseFmt(.unsupported, "unsupported voxcpm2 field", "VoxCPM2 does not support '{s}'", .{kv.key_ptr.*});
    }
    const text = body.str("input") orelse return bad("missing 'input'");
    if (std.mem.trim(u8, text, " \n\r\t").len == 0) return bad("empty 'input'");
    const instruction = if (body.get("instructions") != null) body.str("instructions") orelse return bad("'instructions' must be a string") else "";
    if (text.len + instruction.len > 8192) return bad("combined 'input' and 'instructions' exceed 8192 bytes");
    if (body.get("response_format")) |f| if (f != .string or (!std.mem.eql(u8, f.string, "wav") and !std.mem.eql(u8, f.string, "pcm"))) return bad("'response_format' must be wav or pcm");
    if (body.get("speed") != null and (body.float("speed") orelse 0) != 1) return bad("'speed' must be 1");
    if (body.get("stream")) |v| if (v != .bool) return bad("'stream' must be a boolean");
    const seed = (body.whole("seed") catch return bad("'seed' must be a nonnegative integer")) orelse 0;
    const max_tokens = (body.whole("max_tokens") catch return bad("'max_tokens' must be a positive integer")) orelse 600;
    if (max_tokens == 0 or max_tokens > 600) return bad("'max_tokens' must be between 1 and 600");
    const steps = (body.whole("steps") catch return bad("'steps' must be a positive integer")) orelse 10;
    if (steps < 2 or steps > @import("flow.zig").max_steps) return bad("'steps' must be between 2 and 32");
    const samples = if (body.get("ref_audio") != null) blk: {
        const raw = body.str("ref_audio") orelse return bad("'ref_audio' must be a base64 WAV");
        if (raw.len > 32 << 20) return bad("'ref_audio' exceeds 32 MiB of base64");
        const bytes = job.base64Decode(a, raw) catch return bad("'ref_audio' is not valid base64");
        break :blk offload(reference, .{ a, bytes }) catch return bad("'ref_audio' must be a finite mono or stereo WAV of up to 30 s");
    } else null;
    const ids = p.engine.tokenize(a, text, instruction) catch return bad("invalid or overlong 'input' or 'instructions'");
    if (ids.len + 1 + (if (samples) |x| (x.len + 2559) / 2560 + 2 else 0) > 1024) return bad("combined 'input', 'instructions' and 'ref_audio' exceed 1024 tokens");
    p.out = synthesize(&p.engine, ids, samples, .{ .seed = seed, .max_tokens = @intCast(max_tokens), .steps = @intCast(steps) }, progress) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        else => job.failure(err, "voxcpm2: synthesis failed"),
    };
    return .ok;
}

fn reference(a: std.mem.Allocator, bytes: []const u8) ![]const f32 {
    const clip = try wav.decodeComplete(a, bytes);
    if ((clip.channels != 1 and clip.channels != 2) or clip.sample_rate < 8000 or clip.sample_rate > 192000) return error.BadWav;
    const n = clip.pcm.len / clip.channels;
    if (n == 0 or n > clip.sample_rate * 30) return error.BadWav;
    for (clip.pcm) |v| if (!std.math.isFinite(v) or @abs(v) > 16) return error.BadWav;
    if (clip.channels == 2) for (0..n) |i| {
        clip.pcm[i] = (clip.pcm[2 * i] + clip.pcm[2 * i + 1]) * 0.5;
    };
    return @import("resample.zig").resample(a, clip.pcm[0..n], clip.sample_rate);
}

fn synthesize(m: *const model.Model, ids: []const u32, samples: ?[]const f32, opt: model.Options, progress: *const abi.Progress) ![]const u8 {
    var g = ops.Graph.init(gpa, m.stream);
    defer g.deinit();
    progress.report(progress.ctx, .of("Encoding"), 0, 1);
    if (progress.boundary(progress.ctx)) return error.Cancelled;
    const ref = if (samples) |pcm| try m.net.vae.encode(&g, pcm, progress) else null;
    const seq = try m.generate(&g, ids, ref, opt, progress);
    progress.report(progress.ctx, .of("Decoding"), 0, 1);
    const audio = try m.net.vae.decode(&g, seq.patches, progress);
    try ops.eval(audio);
    const data = mlx.mlx_array_data_float32(audio) orelse return error.MissingAudio;
    const pcm = data[0..mlx.mlx_array_size(audio)];
    for (pcm) |x| if (!std.math.isFinite(x)) return error.NonFiniteAudio;
    const bytes = try wav.encodePcm16Mono(gpa, pcm, 48000);
    if (seq.truncated) @import("../../sdk/media/progress.zig").markTruncated(progress);
    return bytes;
}

fn encode(ptr: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const p: *Plugin = @ptrCast(@alignCast(ptr));
    if (p.out.len == 0) return Verdict.refuse(.failed, "voxcpm2: no completed synthesis");
    out.* = .of(p.out);
    return .ok;
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return @import("fixture.zig").tiny(a, 0);
}

test {
    _ = @import("test.zig");
}
