//! Stella GNM motion on the media table: speech in, facial and head motion at the pack's rate (15 or 30 Hz) out.
//! `inputs[0]` is the speaker's mono f32 PCM, `inputs[1]` (optional) the partner's, either possibly empty; the body is
//! `config.Params` as JSON. The result is the rate, the first frame's index and the frame count (u32 little-endian),
//! then f32 [frames][motion_dim].

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const mlx = @import("../../mlx/ffi.zig");
const resident = @import("../../sdk/weights/resident.zig");
const ops = @import("../../mlx/ops.zig");
const env = @import("../../env.zig");
const frontend = @import("frontend.zig");
const stream = @import("stream.zig");
const Ears = @import("ears.zig").Ears;
const ane = @import("ane.zig");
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
    .beside = &beside,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
/// Recover abandoned streams under pressure, never evict a recent speaker.
const max_sessions = 64;
const idle_ms = 30_000;

/// A live session's place, free while `id_len` is 0.
const Slot = struct {
    id_buf: [config.max_session_id]u8 = undefined,
    id_len: u8 = 0,
    used: i64 = 0,
    /// A chunk is running on it; its next one waits.
    busy: bool = false,
    session: stream.Session = .{},

    fn id(s: *const Slot) []const u8 {
        return s.id_buf[0..s.id_len];
    }
};

const Engine = struct {
    flow: resident.Weights,
    gates: @import("flow.zig").Gates = .{},
    ears_w: resident.Weights,
    pack: config.Pack,
    front: frontend.Frontend = undefined,
    ears: Ears = undefined,
    s: mlx.mlx_stream,
    owns_stream: bool,
    /// Live chunks run here when the machine and the pack allow it, any number at once; MLX serves the rest.
    ane: ?*ane.Ane = null,
    lock: std.Io.Mutex = .init,
    released: std.Io.Condition = .init,
    sessions: [max_sessions]Slot = @splat(.{}),
    result: []u8 = &.{},

    fn model(e: *Engine) stream.Model {
        return .{
            .pack = e.pack,
            .front = &e.front,
            .ears = &e.ears,
            .flow = .{
                .w = &e.flow,
                .gates = &e.gates,
                .heads = @intCast(e.pack.heads),
                .dilations = e.pack.dilations[0..e.pack.layers],
                .window = e.pack.attn_window,
                .subframes = config.mel_hz / e.pack.fps,
                .lookahead = @intCast(e.pack.lookahead),
            },
            .s = e.s,
        };
    }

    /// The session `params` names, for this caller alone until `release`. A final chunk takes ownership of its history in
    /// `once` and never displaces another live call.
    fn acquire(e: *Engine, params: *const config.Params, once: *stream.Session) error{SessionsBusy}!*stream.Session {
        const id = params.session();
        const io = std.Io.Threaded.global_single_threaded.io();
        const now = std.Io.Timestamp.now(io, .boot).toMilliseconds();
        e.lock.lockUncancelable(io);
        defer e.lock.unlock(io);
        const slot = while (e.find(id)) |s| {
            if (!s.busy) break s;
            e.released.waitUncancelable(io, &e.lock);
        } else blk: {
            if (params.final) return once;
            const s = e.find("") orelse try e.idlest(now);
            s.session.deinit(gpa);
            s.* = .{ .id_len = @intCast(id.len) };
            @memcpy(s.id_buf[0..id.len], id);
            break :blk s;
        };
        if (params.reset) {
            slot.session.deinit(gpa);
            slot.session = .{};
        }
        if (params.final) {
            once.* = slot.session;
            slot.* = .{};
            return once;
        }
        slot.used = now;
        slot.busy = true;
        return &slot.session;
    }

    fn release(e: *Engine, session: *stream.Session) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        e.lock.lockUncancelable(io);
        defer e.lock.unlock(io);
        @as(*Slot, @fieldParentPtr("session", session)).busy = false;
        e.released.broadcast(io);
    }

    fn find(e: *Engine, id: []const u8) ?*Slot {
        for (&e.sessions) |*s| if (std.mem.eql(u8, s.id(), id)) return s;
        return null;
    }

    fn idlest(e: *Engine, now: i64) error{SessionsBusy}!*Slot {
        var slot: ?*Slot = null;
        for (&e.sessions) |*s| if (!s.busy and (slot == null or s.used < slot.?.used)) {
            slot = s;
        };
        const s = slot orelse return error.SessionsBusy;
        return if (now - s.used < idle_ms) error.SessionsBusy else s;
    }
};

fn residentFile(dir: []const u8, name: []const u8) !resident.Weights {
    var w = try resident.loadWeightsFile(gpa, dir, name);
    errdefer w.deinit();
    var it = w.map.valueIterator();
    while (it.next()) |v| try mlx.check(mlx.mlx_array_eval(v.*));
    return w;
}

/// The config's widths against the tensors': a chunk indexes one by the other.
fn checkFlow(w: *const resident.Weights, p: config.Pack) !void {
    const get = @import("wavlm.zig").get;
    const x_in = ops.shape(try get(w, "x_in.weight"));
    const audio = ops.shape(try get(w, "audio_proj.layers.0.weight"));
    const features = 2 * 128 + 8 + 2 * p.wavlm_dim + p.affect_dim;
    if (x_in.len != 2 or x_in[1] != p.motion_dim or @mod(x_in[0], @as(c_int, @intCast(p.heads))) != 0) return error.BadPackConfig;
    if (audio.len != 2 or audio[1] != features) return error.BadPackConfig;
}

fn open(dir: []const u8, s: mlx.mlx_stream, owns: bool, host: ?*const anyopaque) !*Engine {
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
    defer gpa.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(json);
    const pack = try config.parsePack(gpa, json);
    errdefer pack.deinit(gpa);
    var flow = try residentFile(dir, "model.safetensors");
    errdefer flow.deinit();
    var ears_w = try residentFile(dir, pack.ears.file());
    errdefer ears_w.deinit();
    const pca = ops.shape(try @import("wavlm.zig").get(&flow, "wavlm_pca.w_mean"));
    if (pca.len != 1 or pca[0] != pack.wavlm_dim) return error.BadPackConfig;
    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    e.* = .{ .flow = flow, .ears_w = ears_w, .pack = pack, .s = s, .owns_stream = owns };
    e.gates = .init(s);
    errdefer e.gates.deinit();
    try checkFlow(&e.flow, pack);
    if (pack.onNeuralEngine()) if (neuralEngine(host)) |engine| {
        e.ane = try ane.Ane.start(gpa, engine, &e.pack, &e.flow, &e.ears_w, s);
    };
    errdefer if (e.ane) |x| x.deinit();
    try @import("flow.zig").prepareDepthwise(&e.flow, pack.dilations[0..pack.layers], s);
    e.front.init();
    e.ears = try .init(gpa, pack.ears, &e.ears_w, s);
    return e;
}

fn neuralEngine(host: ?*const anyopaque) ?*const @import("../../abi/host.zig").HostAne {
    return (@import("../../sdk/host.zig").Host.of(host) catch return null).ane();
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const owns = ctx.stream.ctx == null;
    const s: mlx.mlx_stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx };
    return open(ctx.model_dir.slice(), s, owns, ctx.host) catch |err| {
        if (owns) _ = mlx.mlx_stream_free(s);
        out.* = Verdict.named(.failed, @errorName(err));
        return null;
    };
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    for (&e.sessions) |*s| s.session.deinit(gpa);
    if (e.ane) |x| x.deinit();
    e.gates.deinit();
    e.ears.deinit();
    e.ears_w.deinit();
    e.flow.deinit();
    e.pack.deinit(gpa);
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.s);
    gpa.free(e.result);
    gpa.destroy(e);
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const params = switch (config.parseParams(req.body.slice(), e.pack.affect_dim)) {
        .ok => |p| p,
        .bad => |why| return Verdict.named(.unsupported, why),
    };
    const result = switch (run(e, e.model(), &params, req, progress)) {
        .ok => |r| r,
        .refused => |v| return v,
        .failed => |err| return if (err == error.ClientLeft) job.client_left else job.failure(err, failed),
    };
    if (job.latched()) |v| {
        gpa.free(result);
        return v;
    }
    progress.report(progress.ctx, .of("motion"), 1, 1);
    gpa.free(e.result);
    e.result = result;
    return .ok;
}

/// A session's chunk on the caller's thread, by the Neural Engine and the CPU.
fn beside(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (!(e.ane orelse return false).ready()) return false;
    const params = switch (config.parseParams(req.body.slice(), e.pack.affect_dim)) {
        .ok => |p| p,
        .bad => return false,
    };
    if (params.session_len == 0 or params.steps != ane.steps) return false;
    var m = e.model();
    m.ane = e.ane;
    switch (run(e, m, &params, req, progress)) {
        .ok => |result| {
            finish(ctx, .ok, .of(result));
            gpa.free(result);
        },
        .refused => |v| finish(ctx, v, .{}),
        .failed => |err| finish(ctx, job.failureBeside(err, failed), .{}),
    }
    return true;
}

const failed = "motion generation failed";

const Outcome = union(enum) {
    /// Owned by the caller.
    ok: []u8,
    refused: Verdict,
    failed: anyerror,
};

fn run(e: *Engine, m: stream.Model, params: *const config.Params, req: *const abi.Request, progress: *const abi.Progress) Outcome {
    const inputs = req.inputs.slice();
    const refusal = "motion takes the speaker's mono f32 PCM and optionally the partner's";
    if (inputs.len < 1 or inputs.len > 2) return .{ .refused = .refuse(.unsupported, refusal) };
    var pcm: [2][]f32 = .{ &.{}, &.{} };
    defer for (pcm) |p| gpa.free(p);
    for (inputs, pcm[0..inputs.len]) |in, *p| {
        if (in.len % @sizeOf(f32) != 0) return .{ .refused = .refuse(.unsupported, refusal) };
        if (in.len / @sizeOf(f32) > @as(u64, stream.max_samples) * params.sample_rate / frontend.sample_rate) return .{ .refused = .refuse(.too_large, "motion takes at most five minutes of audio a request") };
        // The upload's bytes carry no alignment promise.
        p.* = gpa.alloc(f32, in.len / @sizeOf(f32)) catch |err| return .{ .failed = err };
        @memcpy(std.mem.sliceAsBytes(p.*), in.slice());
        for (p.*) |v| if (!std.math.isFinite(v)) return .{ .refused = .refuse(.unsupported, "motion: the audio holds samples that are not finite numbers") };
    }
    const live = params.session_len > 0;
    if (!live and pcm[0].len == 0 and pcm[1].len == 0) return .{ .refused = .refuse(.unsupported, "motion: no audio") };
    if (progress.boundary(progress.ctx)) return .{ .refused = job.client_left };

    var once: stream.Session = .{};
    defer once.deinit(gpa);
    const session = if (live) e.acquire(params, &once) catch return .{ .refused = .refuse(.busy, "All motion sessions are busy. Try again shortly.") } else &once;
    defer if (session != &once) e.release(session);
    const in: stream.Input = .{ .params = params.*, .self = pcm[0], .partner = pcm[1], .live = live, .turn = if (live) null else progress };
    const out = stream.chunk(gpa, m, session, in) catch |err| return .{ .failed = err };
    defer gpa.free(out.motion);

    const result = gpa.alloc(u8, 12 + out.motion.len * @sizeOf(f32)) catch |err| return .{ .failed = err };
    std.mem.writeInt(u32, result[0..4], e.pack.fps, .little);
    std.mem.writeInt(u32, result[4..8], @truncate(out.start), .little);
    std.mem.writeInt(u32, result[8..12], @intCast(out.motion.len / e.pack.motion_dim), .little);
    @memcpy(result[12..], std.mem.sliceAsBytes(out.motion));
    return .{ .ok = result };
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.result.len == 0) return Verdict.refuse(.failed, "stella_gnm_motion: no finished job to encode");
    out.* = .of(e.result);
    return .ok;
}

/// A tiny random pack: a flow of two 16-wide blocks over an 11-layer 32-wide WavLM, six motion dimensions, and 200 ms
/// of audio.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return tinyPack(a, .wavlm);
}

/// The tiny pack as the Neural Engine takes them: 30 fps, hearing with Qwen (`host/plugin_ane_motion_test.zig`).
pub fn aneFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var fx = try tinyPack(a, .qwen);
    const files = try a.dupe(sdk.fixture.File, fx.files);
    files[0].bytes =
        \\{"model_type":"stella_gnm_motion","ears":"qwen","fps":30,"subframes":2,"n_mels":64,"lookahead":4,"attn_window":6,
        \\"dilations":[4,8],"width":16,"layers":2,"heads":2,"motion_dim":6,"wavlm_dim":8,"affect_dim":6,"exp_indices":[0],
        \\"y_mean":[0,0,0,0,0,0],"y_std":[1,1,1,1,1,1],"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1],"rho_head":0.5}
    ;
    fx.files = files;
    return fx;
}

/// `conformanceFixture`, or the same flow hearing with a two-layer 64-wide Qwen encoder.
fn tinyPack(a: std.mem.Allocator, comptime ears: config.Ears) !sdk.fixture.Fixture {
    const width = 16;
    const motion = 6;
    const wavlm = 8;
    const affect = 6;
    const hidden = if (ears == .qwen) 64 else 32;
    const heads = 2;
    const feat = 2 * 128 + 8 + 2 * wavlm + affect;

    var t = sdk.tensors.Tensors.init(a, 73);
    const linear = struct {
        fn add(tt: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, out: u64, in: u64) !void {
            try tt.rand(fmt ++ ".weight", args, &.{ out, in }, .F32, 0.2);
            try tt.rand(fmt ++ ".bias", args, &.{out}, .F32, 0.05);
        }
    }.add;
    const norm = struct {
        fn add(tt: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, n: u64) !void {
            try tt.fill(fmt ++ ".weight", args, &.{n}, .F32, 1);
            try tt.fill(fmt ++ ".bias", args, &.{n}, .F32, 0);
        }
    }.add;

    try t.rand("audio_stem.conv1.weight", .{}, &.{ 8, 5, 64 }, .F32, 0.1);
    try t.rand("audio_stem.conv1.bias", .{}, &.{8}, .F32, 0.05);
    try norm(&t, "audio_stem.norm1", .{}, 8);
    try t.rand("audio_stem.conv2.weight", .{}, &.{ 128, 5, 8 }, .F32, 0.1);
    try t.rand("audio_stem.conv2.bias", .{}, &.{128}, .F32, 0.05);
    try norm(&t, "audio_stem.norm2", .{}, 128);
    try linear(&t, "audio_proj.layers.0", .{}, width, feat);
    try linear(&t, "audio_proj.layers.3", .{}, width, width);
    try linear(&t, "time_mlp.layers.0", .{}, width, 64);
    try linear(&t, "time_mlp.layers.2", .{}, width, width);
    try linear(&t, "x_in", .{}, width, motion);
    for (0..2) |i| {
        try linear(&t, "blocks.{d}.ada", .{i}, 9 * width, width);
        try t.rand("blocks.{d}.dwconv.weight", .{i}, &.{ width, 3, 1 }, .F32, 0.3);
        try t.rand("blocks.{d}.dwconv.bias", .{i}, &.{width}, .F32, 0.05);
        try linear(&t, "blocks.{d}.pw", .{i}, width, width);
        try linear(&t, "blocks.{d}.qkv", .{i}, 3 * width, width);
        try linear(&t, "blocks.{d}.proj", .{i}, width, width);
        try linear(&t, "blocks.{d}.gate_up", .{i}, 4 * width, width);
        try linear(&t, "blocks.{d}.down", .{i}, width, 2 * width);
    }
    try norm(&t, "out_norm", .{}, width);
    try linear(&t, "out_proj", .{}, motion, width);
    try t.fill("wavlm_pca.ph_mean", .{}, &.{hidden}, .F32, 0);
    try t.rand("wavlm_pca.ph_basis", .{}, &.{ hidden, wavlm / 2 }, .F32, 0.2);
    try t.fill("wavlm_pca.em_mean", .{}, &.{hidden}, .F32, 0);
    try t.rand("wavlm_pca.em_basis", .{}, &.{ hidden, wavlm / 2 }, .F32, 0.2);
    try t.fill("wavlm_pca.w_mean", .{}, &.{wavlm}, .F32, 0);
    try t.fill("wavlm_pca.w_std", .{}, &.{wavlm}, .F32, 1);

    var v = sdk.tensors.Tensors.init(a, 74);
    if (ears == .qwen) {
        const at = "audio_tower.";
        for (1..4) |i| {
            try v.rand(at ++ "conv2d{d}.weight", .{i}, &.{ 8, 3, 3, if (i == 1) 1 else 8 }, .F32, 0.2);
            try v.rand(at ++ "conv2d{d}.bias", .{i}, &.{8}, .F32, 0.05);
        }
        try v.rand(at ++ "conv_out.weight", .{}, &.{ hidden, 8 * 16 }, .F32, 0.2);
        for (0..2) |i| {
            inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |p| try linear(&v, at ++ "layers.{d}.self_attn." ++ p, .{i}, hidden, hidden);
            try norm(&v, at ++ "layers.{d}.self_attn_layer_norm", .{i}, hidden);
            try norm(&v, at ++ "layers.{d}.final_layer_norm", .{i}, hidden);
            try linear(&v, at ++ "layers.{d}.fc1", .{i}, 2 * hidden, hidden);
            try linear(&v, at ++ "layers.{d}.fc2", .{i}, hidden, 2 * hidden);
        }
        try norm(&v, at ++ "ln_post", .{}, hidden);
        try linear(&v, at ++ "proj1", .{}, hidden, hidden);
        try linear(&v, at ++ "proj2", .{}, hidden, hidden);
    } else {
        const strides = [_]u64{ 5, 2, 2, 2, 2, 2, 2 };
        for (strides, 0..) |_, i| {
            const kernel: u64 = if (i == 0) 10 else if (i < 5) 3 else 2;
            const in: u64 = if (i == 0) 1 else hidden;
            try v.rand("feature_extractor.conv_layers.{d}.conv.weight", .{i}, &.{ hidden, in, kernel }, .F32, 0.2);
        }
        try norm(&v, "feature_extractor.conv_layers.0.layer_norm", .{}, hidden);
        try norm(&v, "feature_projection.layer_norm", .{}, hidden);
        try linear(&v, "feature_projection.projection", .{}, hidden, hidden);
        try v.rand("encoder.pos_conv_embed.conv.weight_v", .{}, &.{ hidden, hidden / 16, 4 }, .F32, 0.2);
        try v.fill("encoder.pos_conv_embed.conv.weight_g", .{}, &.{ hidden, 1, 1 }, .F32, 0.5);
        try v.fill("encoder.pos_conv_embed.conv.bias", .{}, &.{hidden}, .F32, 0);
        try norm(&v, "encoder.layer_norm", .{}, hidden);
        try v.rand("encoder.layers.0.attention.rel_attn_embed.weight", .{}, &.{ 320, heads }, .F32, 0.2);
        for (0..11) |i| {
            const at = "encoder.layers.{d}.attention.";
            inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |p| try linear(&v, at ++ p, .{i}, hidden, hidden);
            try linear(&v, at ++ "gru_rel_pos_linear", .{i}, 8, hidden / heads);
            try v.fill(at ++ "gru_rel_pos_const", .{i}, &.{ 1, heads, 1, 1 }, .F32, 1);
            try norm(&v, "encoder.layers.{d}.layer_norm", .{i}, hidden);
            try linear(&v, "encoder.layers.{d}.feed_forward.intermediate_dense", .{i}, 2 * hidden, hidden);
            try linear(&v, "encoder.layers.{d}.feed_forward.output_dense", .{i}, hidden, 2 * hidden);
            try norm(&v, "encoder.layers.{d}.final_layer_norm", .{i}, hidden);
        }
    }

    const pcm = try a.alloc(f32, 3200);
    for (pcm, 0..) |*x, i| x.* = 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.17);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = "{\"ears\":\"" ++ @tagName(ears) ++ "\"," ++
                \\"model_type":"stella_gnm_motion","fps":15,"subframes":4,"n_mels":64,"lookahead":2,"width":16,"layers":2,
                \\"heads":2,"motion_dim":6,"wavlm_dim":8,"affect_dim":6,"exp_indices":[0],"y_mean":[0,0,0,0,0,0],
                \\"y_std":[1,1,1,1,1,1],"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1]}
            },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = ears.file(), .bytes = try v.bytes() },
        }),
        .body = "{\"steps\":2}",
        .inputs = try a.dupe([]const u8, &.{std.mem.sliceAsBytes(pcm)}),
    };
}

// ── tests ──

const testing = std.testing;
const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

fn frames(result: []const u8) struct { fps: u32, start: u32, count: u32, motion: []align(1) const f32 } {
    return .{
        .fps = std.mem.readInt(u32, result[0..4], .little),
        .start = std.mem.readInt(u32, result[4..8], .little),
        .count = std.mem.readInt(u32, result[8..12], .little),
        .motion = std.mem.bytesAsSlice(f32, result[12..]),
    };
}

test "stella plugin: a clip is its frames at 15 Hz, the same again, and bad input is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const clip = [_]abi.Str{.of(pack.fx.inputs[0])};
    const first = try arena.allocator().dupe(u8, (try pack.runInputs("{\"steps\":2}", &clip)).ok);
    const f = frames(first);
    try testing.expectEqual(@as(u32, 0), f.start);
    try testing.expectEqual(@as(u32, 3), f.count);
    try testing.expectEqual(@as(usize, 3 * 6), f.motion.len);
    for (f.motion) |v| try testing.expect(std.math.isFinite(v));
    try testing.expectEqualSlices(u8, first, (try pack.runInputs("{\"steps\":2}", &clip)).ok);
    try testing.expectEqualStrings("motion: 'steps' is a whole number from 1 to 32", (try pack.runInputs("{\"steps\":99}", &clip)).refused.why.slice());
    try testing.expect((try pack.run("{}")) == .refused);
}

test "stella plugin: a session's chunks continue one timeline, and reset starts it over" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const clip = [_]abi.Str{.of(pack.fx.inputs[0])};
    // 200 ms is three frames; the two the lookahead still needs wait for more audio.
    const a = frames((try pack.runInputs("{\"session\":\"s\",\"steps\":2}", &clip)).ok);
    try testing.expectEqual(@as(u32, 1), a.count);
    const b = frames((try pack.runInputs("{\"session\":\"s\",\"steps\":2}", &clip)).ok);
    try testing.expectEqual(@as(u32, 1), b.start);
    try testing.expectEqual(@as(u32, 3), b.count);
    const c = frames((try pack.runInputs("{\"session\":\"s\",\"steps\":2,\"final\":true}", &clip)).ok);
    try testing.expectEqual(@as(u32, 4), c.start);
    try testing.expectEqual(@as(u32, 5), c.count);
    const d = frames((try pack.runInputs("{\"session\":\"s\",\"steps\":2,\"reset\":true}", &clip)).ok);
    try testing.expectEqual(@as(u32, 0), d.start);
}

test "stella plugin: a pack may hear with Qwen's encoder, a whisper too" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try tinyPack(a, .qwen);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const e = try open(dir, s, false, null);
    defer unload(e);
    const m = e.model();
    var g = ops.Graph.init(a, s);
    defer g.deinit();

    // The Neural Engine's path computes the encoder's mel on the CPU.
    const noise = try a.alloc(f32, 5 * 16000);
    @import("noise.zig").normal(3, noise);
    for (noise, 0..) |*x, i| x.* *= 0.1 * @sin(@as(f32, @floatFromInt(i)) * 1e-4);
    const mel = try values(&g, try g.transpose(try g.adopt(try e.ears.qwen.tower.features(noise)), &.{ 1, 0 }));
    const whisper = try a.create(frontend.Whisper);
    whisper.init();
    const rows = try a.alloc([frontend.Whisper.mels]f32, 500);
    whisper.rows(noise, rows);
    try expectClose("whisper mel", mel, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(rows)), 1e-3);

    // Nine seconds take two pieces of the encoder's eight; blended over the two seconds they share.
    var track: stream.Track = .{};
    defer track.deinit(gpa);
    const pcm = try a.alloc(f32, 9 * 16000);
    for (pcm, 0..) |*x, i| x.* = 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.17);
    try track.push(gpa, pcm, 16000, true);
    var words: [9 * 15 * 8]f32 = undefined;
    try stream.wordFeatures(&g, a, m, &track, false, 0, &words, null);
    for (words) |v| try testing.expect(std.math.isFinite(v));

    // WavLM's live floor would mute this one.
    for (pcm) |*x| x.* *= 0.005;
    var hush: stream.Track = .{};
    defer hush.deinit(gpa);
    try hush.push(gpa, pcm, 16000, true);
    var live: [15 * 8]f32 = undefined;
    try stream.wordFeatures(&g, a, m, &hush, true, 8 * 15, &live, null);
    for (live) |v| try testing.expect(std.math.isFinite(v) and v != 0);
}

test "stella sessions: a full house refuses a new timeline, final frees its slot and an idle one is recycled" {
    var e: Engine = .{ .flow = undefined, .ears_w = undefined, .pack = undefined, .s = undefined, .owns_stream = false };
    defer for (&e.sessions) |*slot| slot.session.deinit(gpa);
    var once: stream.Session = .{};
    const ask = struct {
        fn ask(engine: *Engine, spare: *stream.Session, id: usize, extra: []const u8) !*stream.Session {
            var buf: [96]u8 = undefined;
            const json = try std.fmt.bufPrint(&buf, "{{\"session\":\"s{d}\"{s}}}", .{ id, extra });
            const params = config.parseParams(json, 6).ok;
            const got = try engine.acquire(&params, spare);
            if (got != spare) engine.release(got);
            return got;
        }
    }.ask;
    for (0..max_sessions) |i| _ = try ask(&e, &once, i, "");
    try testing.expectError(error.SessionsBusy, ask(&e, &once, max_sessions, ""));

    // A closing socket's `reset` and `final` give the slot back without taking another.
    try testing.expectEqual(&once, try ask(&e, &once, 3, ",\"reset\":true,\"final\":true"));
    try testing.expectEqual(&e.sessions[3], e.find("").?);
    try testing.expectEqual(&once, try ask(&e, &once, 99, ",\"final\":true"));
    _ = try ask(&e, &once, max_sessions, "");

    for (&e.sessions) |*slot| slot.used += idle_ms;
    const idle = &e.sessions[5];
    idle.used -= 2 * idle_ms;
    idle.busy = true;
    try testing.expectError(error.SessionsBusy, ask(&e, &once, 100, ""));
    idle.busy = false;
    try testing.expectEqual(&idle.session, try ask(&e, &once, 100, ""));
    try testing.expectEqualStrings("s100", idle.id());
    try testing.expectError(error.SessionsBusy, ask(&e, &once, 101, ""));
}

test "stella plugin: a whole clip yields between its stages, also to its own engine, and stops when the client leaves" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const clip = [_]abi.Str{.of(pack.fx.inputs[0])};
    const Turn = struct {
        pack: *MediaPack,
        polls: u32 = 0,
        leave_at: u32 = std.math.maxInt(u32),
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
            const t: *@This() = @ptrCast(@alignCast(ctx.?));
            t.polls += 1;
            // What a live chunk of another client does here: a new session on this engine.
            var body: [48]u8 = undefined;
            const id = std.fmt.bufPrint(&body, "{{\"session\":\"n{d}\",\"steps\":1}}", .{t.polls}) catch unreachable;
            _ = t.pack.runInputs(id, &.{.of(t.pack.fx.inputs[0])}) catch unreachable;
            return t.polls >= t.leave_at;
        }
    };
    const alone = try arena.allocator().dupe(u8, (try pack.runInputs("{\"steps\":2}", &clip)).ok);
    var t: Turn = .{ .pack = &pack };
    const progress: abi.Progress = .{ .ctx = &t, .report = Turn.report, .boundary = Turn.boundary };
    try testing.expectEqualSlices(u8, alone, (try pack.runWithProgress("{\"steps\":2}", &clip, &progress)).ok);
    // Before the work, after the ears' one piece, after each of two steps.
    try testing.expectEqual(@as(u32, 4), t.polls);

    t = .{ .pack = &pack, .leave_at = 3 };
    try testing.expectEqualStrings("the client left", (try pack.runWithProgress("{\"steps\":2}", &clip, &progress)).refused.why.slice());
    try testing.expectEqual(@as(u32, 3), t.polls);

    // A session's chunk polls before it takes its session and never while it holds it.
    t = .{ .pack = &pack };
    _ = (try pack.runWithProgress("{\"session\":\"s\",\"steps\":2}", &clip, &progress)).ok;
    try testing.expectEqual(@as(u32, 1), t.polls);
}

test "stella plugin: a config that disagrees with its tensors is refused at load" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][2][]const u8{ .{ "\"wavlm_dim\":8", "\"wavlm_dim\":16" }, .{ "\"width\":16", "\"width\":15" } }) |swap| {
        var fx = try conformanceFixture(a);
        const files = try a.dupe(sdk.fixture.File, fx.files);
        files[0].bytes = try std.mem.replaceOwned(u8, a, files[0].bytes, swap[0], swap[1]);
        if (std.mem.eql(u8, swap[0], "\"width\":16")) files[0].bytes = try std.mem.replaceOwned(u8, a, files[0].bytes, "\"heads\":2", "\"heads\":3");
        fx.files = files;
        try testing.expectError(error.LoadFailed, MediaPack.openFixture(a, fx));
    }
}

/// The conformance pack at 30 fps: two mel rows a frame, a lookahead of four, a four-frame attention window, and the
/// output filter's cutoffs at `fc` Hz.
fn fixture30(a: std.mem.Allocator, fc: ?f32) !sdk.fixture.Fixture {
    var fx = try conformanceFixture(a);
    const files = try a.dupe(sdk.fixture.File, fx.files);
    const euro = if (fc) |c| try std.fmt.allocPrint(a, ",\"one_euro\":{{\"head_fc\":{[c]d},\"head_beta\":0,\"gaze_fc\":{[c]d}," ++
        "\"gaze_beta\":0,\"eye_fc\":{[c]d},\"eye_beta\":0,\"lower_fc\":{[c]d},\"lower_beta\":0,\"d_cutoff\":1}}", .{ .c = c }) else "";
    files[0].bytes = try std.fmt.allocPrint(a,
        \\{{"model_type":"stella_gnm_motion","fps":30,"subframes":2,"n_mels":64,"lookahead":4,"attn_window":4,
        \\"dilations":[4,8],"width":16,"layers":2,"heads":2,"motion_dim":6,"wavlm_dim":8,"affect_dim":6,"exp_indices":[0],
        \\"y_mean":[0,0,0,0,0,0],"y_std":[1,1,1,1,1,1],"p_mean":[0,0,0,0,0,0,0,0],"p_std":[1,1,1,1,1,1,1,1],
        \\"temp_head":0.7,"temp_expr":0.9{s}}}
    , .{euro});
    fx.files = files;
    return fx;
}

/// The furthest any channel of any frame sits from the timeline's first frame.
fn drift(first: *[6]f32, started: *bool, motion: []align(1) const f32) f32 {
    var worst: f32 = 0;
    for (motion, 0..) |v, i| {
        if (!started.* and i < 6) {
            first[i] = v;
            continue;
        }
        worst = @max(worst, @abs(v - first[i % 6]));
    }
    started.* = started.* or motion.len >= 6;
    return worst;
}

test "stella plugin: a 30 fps pack paces frames at its rate, and its filter carries across chunks" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var seen: [2]f32 = .{ 0, 0 };
    // Unfiltered, then a filter so slow the output can barely leave the first frame.
    for ([_]?f32{ null, 1e-5 }, &seen) |fc, *worst| {
        var pack = try MediaPack.openFixture(a, try fixture30(a, fc));
        defer pack.close();
        const clip = [_]abi.Str{.of(pack.fx.inputs[0])};
        const all = frames((try pack.runInputs("{\"steps\":2}", &clip)).ok);
        try testing.expect(all.fps == 30 and all.count == 6);
        var first: [6]f32 = undefined;
        var started = false;
        var next: u32 = 0;
        // 200 ms is six frames, four of them held for the lookahead.
        for ([_]u32{ 2, 6, 6 }) |want| {
            const f = frames((try pack.runInputs("{\"session\":\"s\",\"steps\":2}", &clip)).ok);
            try testing.expectEqual(next, f.start);
            try testing.expectEqual(want, f.count);
            next += f.count;
            worst.* = @max(worst.*, drift(&first, &started, f.motion));
        }
    }
    try testing.expect(seen[0] > 0.02);
    try testing.expect(seen[1] < 1e-3);
}

/// A fixture tensor's values on the host, alive as long as `g`.
fn values(g: *ops.Graph, a: ops.Array) ![]const f32 {
    const c = try g.contiguous(try g.astype(a, .float32));
    try ops.eval(c);
    const data = mlx.mlx_array_data_float32(c) orelse return error.MlxFailure;
    return data[0..mlx.mlx_array_size(c)];
}

fn expectClose(what: []const u8, want: []const f32, got: []const f32, tolerance: f32) !void {
    try testing.expectEqual(want.len, got.len);
    var worst: f32 = 0;
    for (want, got) |w, g| worst = @max(worst, @abs(w - g));
    std.debug.print("  stella parity {s}: max diff {d}\n", .{ what, worst });
    try testing.expect(worst <= tolerance);
}

// The packs' fixtures ran MLX's TF32 matmuls (~1e-3 relative), so each bar past the frontend covers a run without
// them. A fixture with `x0_scaled` also carries the filtered output and sampled six steps; the older one eight.
test "stella parity: the frontend, the ears, the flow and the sampler match the reference on 2 s of speech" {
    const dir = std.mem.span(env.get(.STELLA_GNM_PACK) orelse return error.SkipZigTest);
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const e = try open(dir, s, false, null);
    defer unload(e);
    var fx = try resident.loadWeightsFile(a, dir, "parity_fixture.safetensors");
    defer fx.deinit();
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const get = @import("wavlm.zig").get;
    const m = e.model();
    const newer = fx.map.contains("x0_scaled");
    const steps: u32 = if (newer) 6 else 8;
    const n: usize = 2 * e.pack.fps;
    const frames_i: c_int = @intCast(n);
    std.debug.print("  stella parity at {d} fps\n", .{e.pack.fps});

    // Mel and prosody, from the WAV the reference read.
    const wav_path = try std.fmt.allocPrint(a, "{s}/fixture_2s.wav", .{dir});
    defer a.free(wav_path);
    const wav = try std.Io.Dir.cwd().readFileAlloc(testing.io, wav_path, a, .limited(1 << 20));
    defer a.free(wav);
    const data = try @import("../../sdk/media/wav.zig").dataChunk(wav);
    var speech: [32000]f32 = undefined;
    for (&speech, 0..) |*x, i| x.* = @as(f32, @floatFromInt(std.mem.readInt(i16, data[2 * i ..][0..2], .little))) / 32768;
    var track: stream.Track = .{};
    defer track.deinit(gpa);
    try track.push(gpa, &speech, 16000, true);
    try track.finalize(gpa, &e.front, e.pack.fps);
    var rows: [120][64]f32 = undefined;
    var prosody: [60][4]f32 = undefined;
    try stream.frontendFeatures(a, m, &track, false, 0, &rows, prosody[0..n]);
    try expectClose("mel", try values(&g, try get(&fx, "self_mel")), std.mem.bytesAsSlice(f32, std.mem.asBytes(&rows)), 1e-4);
    try expectClose("prosody", try values(&g, try get(&fx, "self_prosody")), std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(prosody[0..n])), 1e-5);

    // The ears, from the samples the reference gave them.
    const pcm = try values(&g, try get(&fx, "pcm16"));
    var heard: stream.Track = .{};
    defer heard.deinit(gpa);
    try heard.push(gpa, pcm, 16000, true);
    const wdim: usize = e.pack.wavlm_dim;
    const wavlm = try a.alloc(f32, n * wdim);
    defer a.free(wavlm);
    try stream.wordFeatures(&g, a, m, &heard, false, 0, wavlm, null);
    try expectClose("wavlm", try values(&g, try get(&fx, "wavlm_proj")), wavlm, 2e-2);

    // The velocity at t = 0.5, conditional and unconditional.
    const mel = try get(&fx, "self_mel");
    const self_stem = try m.flow.stem(&g, try g.expandDims(mel, 0));
    const silent = try g.full(&.{ 1, 120, 64 }, try g.scalar(-2.5, .float32), .float32);
    const partner_stem = try m.flow.stem(&g, silent);
    const features = try g.concat(&.{
        self_stem,
        partner_stem,
        try g.expandDims(try get(&fx, "prosody_norm"), 0),
        try g.expandDims(try get(&fx, "wavlm_proj"), 0),
        try g.zeros(&.{ 1, frames_i, @intCast(wdim + e.pack.affect_dim) }, .float32),
    }, 2);
    const cond = try m.flow.condition(&g, features);
    const uncond = try m.flow.condition(&g, try g.zeros(&.{ 1, frames_i, ops.shape(features)[2] }, .float32));
    const x_t = try get(&fx, "x_t");
    try expectClose("v_cond", try values(&g, try get(&fx, "v_cond")), try values(&g, try m.flow.velocity(&g, x_t, cond, 0.5)), 2e-2);
    try expectClose("v_uncond", try values(&g, try get(&fx, "v_uncond")), try values(&g, try m.flow.velocity(&g, x_t, uncond, 0.5)), 2.5e-2);

    // Midpoint steps at guidance 2 from the reference's seeded, tempered noise.
    const dim: usize = e.pack.motion_dim;
    const dim_i: c_int = @intCast(dim);
    const unit = try a.alloc(f32, n * dim);
    defer a.free(unit);
    const noise = try a.alloc(f32, n * dim);
    defer a.free(noise);
    stream.drawNoise(e.pack, 0, &.{}, unit);
    stream.temper(e.pack, unit, noise);
    if (newer) {
        // Only this format's velocity input is the sampler's starting noise.
        try expectClose("noise", try values(&g, x_t), unit, 1e-6);
        try expectClose("tempered noise", try values(&g, try get(&fx, "x0_scaled")), noise, 1e-6);
    }
    const y = try m.flow.sample(&g, cond, uncond, try g.fromSlice(f32, noise, &.{ 1, frames_i, dim_i }), null, steps, 2, null);
    const y_norm = try values(&g, try get(&fx, "y_out_norm"));
    try expectClose("sample", y_norm, try values(&g, y), 3e-2);

    // What the reference would hand a client: denormalized, and filtered when the pack asks.
    const want = try a.alloc(f32, n * dim);
    defer a.free(want);
    if (newer) {
        @memcpy(want, try values(&g, try get(&fx, "y_out_raw")));
        const state = try a.alloc(f32, 2 * dim);
        defer a.free(state);
        stream.oneEuro(e.pack.one_euro.?, e.pack.extraDims(), e.pack.fps, state, true, want);
        try expectClose("one-euro", try values(&g, try get(&fx, "y_out_filtered")), want, 1e-6);
    } else {
        for (want, y_norm, 0..) |*w, v, i| w.* = v * e.pack.y_std[i % dim] + e.pack.y_mean[i % dim];
    }
    var once: stream.Session = .{};
    defer once.deinit(gpa);
    const out = try stream.chunk(gpa, m, &once, .{ .params = .{ .steps = steps }, .self = pcm, .partner = &.{}, .live = false });
    defer gpa.free(out.motion);
    try expectClose("end to end", want, out.motion, 3e-2);
}
