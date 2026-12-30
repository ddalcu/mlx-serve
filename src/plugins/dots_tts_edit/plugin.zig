//! dots.tts.edit editing schedule and solver following speech-mlx and dots-tts-mlx.
const std = @import("std");
pub const config = @import("config.zig");
pub const plugin = config.plugin;
const abi = @import("../../abi/media.zig");
const wav = @import("../../sdk/media/wav.zig");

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

const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const resident = @import("../../sdk/weights/resident.zig");
const job = @import("../../sdk/media/job.zig");
const tokenizer = @import("../../sdk/tokenizer/tokenizer.zig");
const camp = @import("../../sdk/media/campplus.zig");
const log = @import("../../sdk/util/log.zig");
const input = @import("input.zig");
const offload = @import("../../sdk/media/progress.zig").offload;
const weights = @import("weights.zig");
const model = @import("model.zig");
const Codec = @import("vae.zig").Codec;
const Stats = @import("stats.zig").Stats;
const Text = []const u8;
const Allocator = std.mem.Allocator;
const G = ops.Graph;
const A = ops.Array;
const heap = std.heap.c_allocator;

const Request = struct {
    model: ?Text = null,
    input: Text,
    instructions: Text,
    source_audio: Text,
    ref_audio: Text,
    seed: u64 = 0,
    response_format: Text = "wav",
    voice: Text = "default",
    stream: bool = false,
    max_frames: u32 = 500,
    steps: i32 = 32,

    // Typed JSON decoding also accepts byte arrays as strings and quoted integers.
    // Read only scalar tokens, preserving the seed's full unsigned range.
    fn parse(a: Allocator, bytes: Text) !Request {
        var sc = std.json.Scanner.initCompleteInput(a, bytes);
        defer sc.deinit();
        if (try sc.next() != .object_begin) return error.UnexpectedToken;
        var fields: std.json.ObjectMap = .empty;
        while (true) {
            const name = switch (try sc.nextAlloc(a, .alloc_always)) {
                .object_end => break,
                .allocated_string => |s| s,
                else => return error.UnexpectedToken,
            };
            if (fields.contains(name)) return error.DuplicateField;
            const numeric = std.mem.eql(u8, name, "steps") or std.mem.eql(u8, name, "max_frames") or std.mem.eql(u8, name, "seed");
            const value: std.json.Value = switch (try sc.nextAllocMax(a, .alloc_always, bytes.len)) {
                .allocated_number => |s| if (numeric and std.json.isNumberFormattedLikeAnInteger(s)) .{ .number_string = s } else return error.UnexpectedToken,
                .allocated_string => |s| if (!numeric) .{ .string = s } else return error.UnexpectedToken,
                .true => .{ .bool = true },
                .false => .{ .bool = false },
                else => return error.UnexpectedToken,
            };
            try fields.put(a, name, value);
        }
        if (try sc.next() != .end_of_document) return error.UnexpectedToken;
        return std.json.parseFromValueLeaky(Request, a, .{ .object = fields }, .{});
    }

    fn validate(r: Request, a: Allocator) !Text {
        if (!std.mem.eql(u8, r.response_format, "wav") and !std.mem.eql(u8, r.response_format, "pcm")) return error.InvalidFormat;
        if (!std.mem.eql(u8, r.voice, "default")) return error.InvalidVoice;
        if (r.max_frames == 0 or r.max_frames > 500 or r.steps < 1 or r.steps > 64) return error.InvalidSettings;
        if (r.input.len > 3200 or r.instructions.len > 4096 or input.trim(r.input).len == 0 or
            std.mem.find(u8, r.input, "<|") != null or std.mem.find(u8, r.instructions, "<|") != null) return error.InvalidInstruction;
        return input.target(a, r.instructions);
    }
};

fn recording(a: Allocator, encoded: Text) !wav.Decoded {
    if (encoded.len > 11000000) return error.InvalidAudio;
    const bytes = job.base64Decode(a, encoded) catch return error.InvalidAudio;
    const clip = wav.decodeComplete(a, bytes) catch return error.InvalidAudio;
    if (clip.channels != 1 or (clip.sample_rate != 24000 and clip.sample_rate != 48000) or
        clip.pcm.len < clip.sample_rate / 10 or clip.pcm.len > clip.sample_rate * 40) return error.InvalidAudio;
    for (clip.pcm) |v| if (!std.math.isFinite(v) or @abs(v) > 8) return error.InvalidAudio;
    return clip;
}

const EditBudget = struct {
    limit: usize,

    fn init(max_frames: u32, source_samples: usize) EditBudget {
        return .{ .limit = @min(max_frames, 500 - source_samples / input.samples_per_patch) };
    }

    fn after(self: EditBudget, count: usize, stop: bool) enum { more, complete, truncated } {
        if (stop) return .complete;
        return if (count == self.limit) .truncated else .more;
    }
};

const Engine = struct {
    arena: std.heap.ArenaAllocator,
    graph: G,
    core: model.Model,
    codec: Codec,
    tok: tokenizer.Tokenizer,
    speaker: resident.Weights,
    stats: Stats,
    bytes: []u8 = &.{},

    fn init(e: *Engine, dir: Text, d: *const abi.PackDir, s: mlx.mlx_stream) !void {
        e.arena = .init(heap);
        errdefer e.arena.deinit();
        const a = e.arena.allocator();
        const cfg = try config.Config.read(a, d);
        e.graph = G.init(heap, s);
        errdefer e.graph.deinit();
        e.stats = try Stats.load(&e.graph, d);
        const io = std.Io.Threaded.global_single_threaded.io();
        e.tok = try tokenizer.loadTokenizerAny(io, heap, try std.fs.path.join(a, &.{ dir, "tokenizer" }));
        errdefer e.tok.deinit();
        for ([_]Text{ "<|audio_gen_start|>", "<|audio_gen_end|>", "<|audio_gen_span|>" }) |name| {
            const id = e.tok.specialTokenId(name) orelse return error.TokenizerMismatch;
            if (id >= cfg.lm.vocab_size) return error.TokenizerMismatch;
        }
        e.speaker = try resident.loadWeightsFile(heap, dir, "speaker.safetensors");
        errdefer e.speaker.deinit();
        {
            var voc = try resident.loadWeightsFile(heap, dir, "vocoder.safetensors");
            defer voc.deinit();
            e.codec = try Codec.load(.{ .a = a, .g = &e.graph, .map = &voc }, cfg);
        }
        var core = try resident.loadWeightsFile(heap, dir, "core.safetensors");
        defer core.deinit();
        e.core = try model.Model.load(.{ .a = a, .g = &e.graph, .map = &core }, cfg);
        e.bytes = &.{};
    }

    fn close(e: *Engine) void {
        e.speaker.deinit();
        e.tok.deinit();
        e.graph.deinit();
        e.arena.deinit();
        heap.free(e.bytes);
    }

    fn text(e: *const Engine, a: Allocator, g: *G, segments: []const Text) !A {
        var ids: std.ArrayList(u32) = .empty;
        for (segments) |segment| try ids.appendSlice(a, try e.tok.encode(a, segment));
        for (ids.items) |id| if (id >= ops.shape(e.core.table)[0]) return error.TokenizerMismatch;
        return g.astype(try g.take(e.core.table, try g.fromSlice(u32, ids.items, &.{ 1, @intCast(ids.items.len) }), 0), .float32);
    }

    fn run(e: *Engine, a: Allocator, r: Request, p: *const abi.Progress, oracle: ?*const resident.Weights) ![]u8 {
        const target = try r.validate(a);
        const src = try offload(recording, .{ a, r.source_audio });
        const ref = try offload(recording, .{ a, r.ref_audio });
        const m = &e.core;
        var root = e.graph.scope();
        defer root.deinit();
        const g = &root;
        p.report(p.ctx, .of("speaker"), 0, 0);
        const speaker = try input.speaker(a, try offload(input.prepare, .{ a, ref.pcm, ref.sample_rate, false }));
        const xv = try camp.embedWithProgress(g, &e.speaker, speaker, .dots, p);
        try weights.poll(p, xv);
        try check(g, oracle, "xvector", xv);
        const cond = try m.condition(g, xv, r.steps);

        p.report(p.ctx, .of("source"), 0, 0);
        const pcm = try offload(input.prepare, .{ a, src.pcm, src.sample_rate, true });
        if (oracle != null) try check(g, oracle, "prepared", try g.fromSlice(f32, pcm, &.{@intCast(pcm.len)}));
        const dist = try e.codec.encode(g, pcm, p);
        const length = ops.shape(dist)[1];
        if (length != pcm.len / 1920) return error.InvalidEditLength;
        if (oracle != null) try check(g, oracle, "dist", try g.transpose(dist, &.{ 0, 2, 1 }));
        var key = try g.call(mlx.mlx_random_key, .{r.seed});
        const z = try g.transpose(try normal(g, &key, &.{ 1, 128, length }), &.{ 0, 2, 1 });
        const lat = try g.add(try g.sliceAxis(dist, 2, 0, 128), try g.mul(z, try g.exp(try g.sliceAxis(dist, 2, 128, 256))));
        try check(g, oracle, "latents", lat);
        var state: model.State = .{};
        defer state.close();
        const emb = try m.patch(g, &state, lat, p);
        try check(g, oracle, "patch_emb", emb);
        // Only source spans enter the prompt. The LM consumes one re-encoded patch per target span.
        const before = try e.text(a, g, &.{ "[原文本]", input.trim(r.input), "[原语音]", "<|audio_gen_start|>" });
        const after = try e.text(a, g, &.{ "<|audio_gen_end|>", "[编辑指令]", r.instructions, "[编辑文本]", target, "[编辑后语音]", "<|audio_gen_start|>" });
        const hidden = try m.language(g, &state, try g.concat(&.{ before, emb, after }, 1), p);
        try weights.poll(p, hidden);
        try check(g, oracle, "prefill_hiddens", hidden);
        const n = ops.shape(hidden)[1];
        var h = try g.sliceAxis(hidden, 1, n - 1, n);
        var history = try m.history(g, null, null, h);
        const budget = EditBudget.init(r.max_frames, pcm.len);
        const patches = try a.alloc(A, budget.limit);
        var count: usize = 0;
        var truncated = false;
        while (count < budget.limit) {
            p.report(p.ctx, .of("edit"), @intCast(count), @intCast(budget.limit));
            var step_graph = g.scope();
            defer step_graph.deinit();
            const stop = try m.stop(&step_graph, h);
            const start = try normal(g, &key, &.{ 1, 4, 128 });
            const patch = try m.solve(&step_graph, start, history, &cond, p);
            const denorm = try g.add(try step_graph.mul(patch, e.stats.stddev), e.stats.mean);
            patches[count] = denorm;
            count += 1;
            switch (budget.after(count, stop)) {
                .more => {},
                .complete => break,
                .truncated => {
                    truncated = true;
                    break;
                },
            }
            const next = try m.language(&step_graph, &state, try m.patch(&step_graph, &state, denorm, p), p);
            const next_history = try m.history(&step_graph, history, patch, next);
            try weights.poll(p, next_history);
            g.drop(h);
            g.drop(history);
            h = try g.keep(next);
            history = try g.keep(next_history);
        }
        p.report(p.ctx, .of("decode"), @intCast(count), @intCast(count));
        const gen = try g.concat(patches[0..count], 1);
        try check(g, oracle, "gen", gen);
        // Decode the reference latents separately to distinguish decoder drift from upstream sampling differences.
        if (oracle) |ref_weights| try check(g, oracle, "waveform", try e.codec.decode(g, ref_weights.get("gen").?, p));
        const result = try e.codec.decode(g, gen, p);
        try weights.poll(p, result);
        try check(g, oracle, "waveform", result);
        const out = (mlx.mlx_array_data_float32(result) orelse return error.NoData)[0..mlx.mlx_array_size(result)];
        if (out.len != count * input.samples_per_patch) return error.InvalidEditLength;
        for (out) |v| if (!std.math.isFinite(v)) return error.NonfiniteAudio;
        const bytes = if (std.mem.eql(u8, r.response_format, "pcm"))
            try wav.encodePcm16Mono(heap, try wav.resampleSinc(a, out, 48000, 24000), 24000)
        else
            try wav.encodePcm16Mono(heap, out, 48000);
        if (truncated) @import("../../sdk/media/progress.zig").markTruncated(p);
        return bytes;
    }
};

fn normal(g: *G, key: *A, shape: []const i32) !A {
    const pair = try g.splitKey(key.*);
    key.* = pair[0];
    return g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, .float32, 0, 1, pair[1] });
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const e = heap.create(Engine) catch {
        out.* = .refuse(.busy, "dots_tts_edit: out of memory");
        return null;
    };
    e.init(ctx.model_dir.slice(), ctx.dir, .{ .ctx = ctx.stream.ctx }) catch |err| {
        heap.destroy(e);
        log.err("[dots_tts_edit] load: {s}\n", .{@errorName(err)});
        out.* = switch (err) {
            error.TokenizerMismatch, error.InvalidEditQuant, error.InvalidLatentStats, error.InvalidEditWeight, error.UnsupportedEditLayout => .refuse(.unsupported, "dots_tts_edit: expected converted dots.tts.edit core, speaker, vocoder, tokenizer and stats"),
            else => job.failure(err, "dots_tts_edit: cannot load checkpoint"),
        };
        return null;
    };
    return e;
}

fn unload(ptr: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    e.close();
    heap.destroy(e);
}

fn step(ptr: *anyopaque, req: *const abi.Request, p: *const abi.Progress) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    heap.free(e.bytes);
    e.bytes = &.{};
    var pool = std.heap.ArenaAllocator.init(heap);
    defer pool.deinit();
    const a = pool.allocator();
    const r = offload(Request.parse, .{ a, req.body.slice() }) catch
        return .refuse(.unsupported, "dots_tts_edit requires input, instructions, source_audio and ref_audio; check field names and types");
    e.bytes = e.run(a, r, p, null) catch |err| return switch (err) {
        error.InvalidAudio => .refuse(.unsupported, "source_audio and ref_audio must be base64 mono WAVs, 24 or 48 kHz, 0.1 to 40 seconds"),
        error.InvalidInstruction => .refuse(.unsupported, "input must be a plain transcript up to 3200 bytes and instructions a valid nonempty edit up to 4096 bytes"),
        error.InvalidSettings => .refuse(.unsupported, "steps must be 1 to 64 and max_frames 1 to 500"),
        error.InvalidVoice => .refuse(.unsupported, "use ref_audio to supply the speaker instead of a named voice"),
        error.InvalidFormat => .refuse(.unsupported, "response_format must be wav or pcm"),
        error.Cancelled => job.client_left,
        else => blk: {
            log.err("[dots_tts_edit] job: {s}\n", .{@errorName(err)});
            break :blk job.failure(err, "dots_tts_edit: speech edit failed");
        },
    };
    return .ok;
}

fn encode(ptr: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(ptr));
    if (e.bytes.len == 0) return .refuse(.failed, "dots_tts_edit: no output");
    out.* = .of(e.bytes);
    return .ok;
}

pub const conformanceFixture = @import("fixture.zig").make;

fn check(g: *G, oracle: ?*const resident.Weights, name: Text, x: A) !void {
    if (!@import("builtin").is_test) return;
    const ref = oracle orelse return;
    const want = ref.get(name) orelse return error.MissingOracle;
    const y = try g.contiguous(x);
    try ops.evalMany(&.{ y, want });
    const n = mlx.mlx_array_size(y);
    try std.testing.expectEqual(mlx.mlx_array_size(want), n);
    const l = mlx.mlx_array_data_float32(y).?;
    const r = mlx.mlx_array_data_float32(want).?;
    var ll: f64 = 0;
    var rr: f64 = 0;
    var lr: f64 = 0;
    for (0..n) |i| {
        ll += l[i] * l[i];
        rr += r[i] * r[i];
        lr += l[i] * r[i];
    }
    try std.testing.expect(std.math.isFinite(ll) and std.math.isFinite(rr) and ll > 0 and rr > 0);
    const cos = lr / @sqrt(ll * rr);
    const rms = @sqrt(ll / rr);
    std.debug.print("dots_tts_edit {s}: cosine={d:.7}, rms={d:.6}\n", .{ name, cos, rms });
    try std.testing.expect(cos > 0.999 and @abs(rms - 1) < 0.01);
}

test "dots_tts_edit serves the source and reference through a 48 kHz edit and polls each stage" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var pack = try @import("../../sdk/testing/media_pack.zig").MediaPack(@This()).open(a);
    defer pack.close();
    const first = try pack.run(pack.fx.body);
    try std.testing.expect(first == .ok);
    const clip = try wav.decode(a, first.ok);
    try std.testing.expectEqual(48000, clip.sample_rate);
    try std.testing.expectEqual(1, clip.channels);
    try std.testing.expectEqual(7680, clip.pcm.len);
    try std.testing.expect((try pack.run("{\"input\":\"Hello\"}")) == .refused);
    for ([_][]const u8{ "speaker", "source", "edit", "decode" }) |stage| try pack.expectLeaves(pack.fx.body, &.{}, stage, 0);
}

test "dots_tts_edit two seeded patches and waveform match speech-mlx" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DOTS_EDIT_MODEL") orelse return error.SkipZigTest);
    const fx = std.mem.span(std.c.getenv("DOTS_EDIT_FIXTURE") orelse return error.SkipZigTest);
    var fs = try @import("../../sdk/util/pack_dir.zig").FsPackDir.open(std.testing.io, dir);
    defer fs.close();
    var e: Engine = undefined;
    try e.init(dir, &fs.packDir(), mlx.gpuStream());
    defer e.close();
    try expectEdit(&e, fx, "oracle.safetensors", "Hello!", "happy", 2);
}

test "dots_tts_edit matches speech-mlx through natural stopping in English and Russian" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DOTS_EDIT_MODEL") orelse return error.SkipZigTest);
    const fx = std.mem.span(std.c.getenv("DOTS_EDIT_NATURAL") orelse return error.SkipZigTest);
    var fs = try @import("../../sdk/util/pack_dir.zig").FsPackDir.open(std.testing.io, dir);
    defer fs.close();
    var e: Engine = undefined;
    try e.init(dir, &fs.packDir(), mlx.gpuStream());
    defer e.close();
    try expectEdit(&e, fx, "english.safetensors", "Hello!", "happy", 500);
    try expectEdit(&e, fx, "russian.safetensors", "Привет!", "sad", 500);
}

fn expectEdit(e: *Engine, fx: Text, file: Text, transcript: Text, mood: Text, limit: u32) !void {
    var ref = try resident.loadWeightsFile(heap, fx, file);
    defer ref.deinit();
    var pool = std.heap.ArenaAllocator.init(heap);
    defer pool.deinit();
    const a = pool.allocator();
    const Test = struct {
        fn clip(tmp: Allocator, arr: A) !Text {
            try ops.eval(arr);
            const bytes = mlx.mlx_array_data_uint8(arr).?[0..mlx.mlx_array_size(arr)];
            const enc = std.base64.standard.Encoder;
            return enc.encode(try tmp.alloc(u8, enc.calcSize(bytes.len)), bytes);
        }
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
        fn report(ctx: ?*anyopaque, stage: abi.Str, _: u32, _: u32) callconv(.c) void {
            const capped: *bool = @ptrCast(@alignCast(ctx.?));
            if (std.mem.eql(u8, stage.slice(), @import("../../sdk/media/progress.zig").truncated_stage)) capped.* = true;
        }
    };
    var truncated = false;
    const out = try e.run(a, .{
        .input = transcript,
        .instructions = try std.fmt.allocPrint(a, "<emo type=\"{s}\" level=\"2\">{s}</emo>", .{ mood, transcript }),
        .seed = 123,
        .max_frames = limit,
        .source_audio = try Test.clip(a, ref.get("source").?),
        .ref_audio = try Test.clip(a, ref.get("speaker").?),
    }, &.{ .ctx = &truncated, .boundary = Test.boundary, .report = Test.report }, &ref);
    defer heap.free(out);
    try std.testing.expectEqual(limit == 2, truncated);
    const rendered = try wav.decode(a, out);
    try std.testing.expectEqual(mlx.mlx_array_size(ref.get("waveform").?), rendered.pcm.len);
    if (limit == 500) {
        const source = mlx.mlx_array_size(ref.get("prepared").?) / input.samples_per_patch;
        const generated = rendered.pcm.len / input.samples_per_patch;
        try std.testing.expect(generated > 2 and generated + source < 500);
    }
}

test "dots_tts_edit rejects control tokens in markup attributes" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const r = Request{ .input = "hi", .instructions = "<del <|audio_gen_span|>hi</del>ok", .ref_audio = "x", .source_audio = "x" };
    try std.testing.expectError(error.InvalidInstruction, r.validate(pool.allocator()));
}

test "dots_tts_edit enforces JSON types before synthesis without narrowing u64 seeds" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    const prefix =
        \\{"input":"hi","instructions":"hey","source_audio":"x","ref_audio":"x",
    ;
    const good = try Request.parse(a, prefix ++ "\"seed\":18446744073709551615}");
    try std.testing.expectEqual(std.math.maxInt(u64), good.seed);
    for ([_]Text{
        prefix ++ "\"response_format\":[112,99,109]}",
        prefix ++ "\"voice\":[100,101,102,97,117,108,116]}",
        prefix ++ "\"steps\":\"32\"}",
        prefix ++ "\"max_frames\":\"1\"}",
        prefix ++ "\"seed\":\"123\"}",
        prefix ++ "\"stream\":1}",
        prefix ++ "\"model\":null}",
        \\{"input":[65],"instructions":"hey","source_audio":"x","ref_audio":"x"}
        ,
    }) |bad| try std.testing.expectError(error.UnexpectedToken, Request.parse(a, bad));
}

test "dots_tts_edit requires complete source and speaker WAVs" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    const pcm: [4800]f32 = @splat(0.125);
    const bytes = try wav.encodePcm16Mono(a, &pcm, 24000);
    const enc = std.base64.standard.Encoder;
    const short = bytes[0 .. bytes.len - 2];
    const b64 = enc.encode(try a.alloc(u8, enc.calcSize(short.len)), short);
    try std.testing.expectError(error.InvalidAudio, recording(a, b64));
}

test "dots_tts_edit distinguishes a learned stop on the last patch from either frame cap" {
    const user = EditBudget.init(2, 3 * input.samples_per_patch);
    try std.testing.expectEqual(2, user.limit);
    try std.testing.expectEqual(.more, user.after(1, false));
    try std.testing.expectEqual(.complete, user.after(1, true));
    try std.testing.expectEqual(.complete, user.after(2, true));
    try std.testing.expectEqual(.truncated, user.after(2, false));
    const context = EditBudget.init(500, 123 * input.samples_per_patch);
    try std.testing.expectEqual(377, context.limit);
    try std.testing.expectEqual(.truncated, context.after(377, false));
    try std.testing.expectEqual(.complete, context.after(377, true));
}

test "dots_tts_edit preserves surrounding words and raw instructions for local edits" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    for ([_][2]Text{
        .{ "Please close the <sub targ='red'>blue</sub> door quietly.", "Please close the red door quietly." },
        .{ "Please close the <del>blue</del> door quietly.", "Please close the door quietly." },
        .{ "Please close the <emo type='happy'>blue</emo> door quietly.", "Please close the blue door quietly." },
        .{ "Please close the <bg>blue</bg> door quietly.", "Please close the blue door quietly." },
    }) |case| {
        const req = Request{ .input = "Please close the blue door quietly.", .instructions = case[0], .source_audio = "src", .ref_audio = "speaker" };
        try std.testing.expectEqualStrings(case[1], try req.validate(pool.allocator()));
        try std.testing.expectEqualStrings(case[0], req.instructions);
    }
}
