//! Media requests served through a plugin's table, on the inference thread: the route check, the LoRA stack, the
//! uploads, the request bill against live GPU headroom, the job with chat interleaved at its boundaries (previews
//! included), the failure arm and the modality's response; decision requests queued together run as one batch.
//! No backend logic: the plugin validates its own fields.

const std = @import("std");
const abi = @import("../../../abi/media.zig");
const mlx = @import("../../../mlx/ffi.zig");
const lora_mod = @import("../../../sdk/weights/lora.zig");
const gen = @import("../gen.zig");
const sse = @import("../sse.zig");
const media_progress = @import("../../../sdk/media/progress.zig");
const log = @import("../../../sdk/util/log.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const wav_mod = @import("../../../sdk/media/wav.zig");
const server_mod = @import("../../http/server.zig");
const engine = @import("engine.zig");
const Engine = engine.Engine;

const Conn = server_mod.Conn;

/// Serves `route` on `e`'s table; the response (or nothing, when the client left) is written to `conn`.
pub fn handle(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, e: *Engine, route: gen.GenRoute, model_id: []const u8) !void {
    return advance(allocator, conn, body, e, route, model_id, null);
}

pub const Live = struct {
    state: ?*anyopaque = null,
    job: Job = undefined,
};

pub fn canTick(a: std.mem.Allocator, body: []const u8, e: *Engine) bool {
    const t = e.table;
    // CUDA fixes the memory limit for one request before the first tick.
    return e.caps.pcm_stream and !mlx.cudaAvailable() and hookOf(t, "pcm_tick") != null and
        t.set_loras == null and sse.bodyWantsTrue(body, "stream") and wantsPcm(a, body);
}

/// How the client takes the audio: raw samples, and frame by frame.
const Shape = struct { pcm: bool, live: bool };

/// The checks every job passes first, its LoRA stack installed; null = the request has its answer.
fn admitted(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, e: *Engine, route: gen.GenRoute) !?Shape {
    const t = e.table;
    // A job that waited in the queue may have lost its client already: it never reaches the GPU.
    if (conn.peerClosed()) {
        logLeft(t, " before the job started");
        return null;
    }
    if (routeHint(e, route)) |hint| return refuse(conn, 400, hint);
    const pcm = route == .speech and wantsPcm(allocator, body);
    const live = route == .speech and e.caps.pcm_stream and sse.bodyWantsTrue(body, "stream");
    if (pcm and !live and sse.bodyWantsTrue(body, "stream")) return refuse(conn, 400, "a streamed answer is WAV: 'response_format' must be \"wav\"");

    var path_bufs: [lora_mod.MAX_LORAS][]u8 = undefined;
    var scales: [lora_mod.MAX_LORAS]f32 = undefined;
    const n = gen.parseLoraFields(allocator, body, &path_bufs, &scales, server_mod.peerIsThisMachine(conn)) catch |err| switch (err) {
        error.TooManyLoraPaths => return refuse(conn, 400, "too many 'lora_paths' (max 8)"),
        error.BadLoraPathsJson => return refuse(conn, 400, "invalid 'lora_paths' (must be a JSON array of strings)"),
        error.BadLoraScalesJson => return refuse(conn, 400, "invalid 'lora_scales' (numbers, comma/space separated, or a JSON array)"),
        error.LoraPathsLocalOnly => return refuse(conn, 403, gen.LORA_LOCAL_ONLY_MSG),
        error.OutOfMemory => return err,
    };
    defer for (path_bufs[0..n]) |p| allocator.free(p);
    if (t.set_loras == null and n > 0) return refuse(conn, 400, "this model does not take LoRA adapters ('lora_path' / 'lora_paths')");
    if (t.set_loras) |set| {
        var loras: [lora_mod.MAX_LORAS]abi.Lora = undefined;
        for (path_bufs[0..n], scales[0..n], loras[0..n]) |p, s, *l| l.* = .{ .path = .of(p), .scale = s };
        const v = set(e.handle, .of(loras[0..n]));
        if (!v.isOk()) {
            if (v.code == .busy) {
                try gen.sendTypedError(conn, 503, if (mlx.gpuContextLost()) null else "out_of_memory", v.why.slice());
                return null;
            }
            return refuse(conn, 400, v.why.slice());
        }
    }
    return .{ .pcm = pcm, .live = live };
}

fn refuse(conn: *Conn, status: u16, msg: []const u8) !?Shape {
    try gen.sendError(conn, status, msg);
    return null;
}

pub fn advance(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, e: *Engine, route: gen.GenRoute, model_id: []const u8, stream: ?*Live) !void {
    const t = e.table;
    // Even a disconnected stream must resume once for the plugin to free its state.
    if (stream) |s| if (s.state != null) return tick(s, e, conn, model_id);
    const shape = try admitted(allocator, conn, body, e, route) orelse return;
    if (stream) |s| {
        s.job = Job.init(allocator, conn, body, model_id, false);
        s.job.sink.live = true;
        s.job.wire(engine.machine());
        s.job.req.dir = &e.pack;
        s.job.pcm = true;
        return tick(s, e, conn, model_id);
    }
    var inputs: std.ArrayList([]u8) = .empty;
    defer {
        for (inputs.items) |b| allocator.free(b);
        inputs.deinit(allocator);
    }
    try collectInputs(allocator, body, t.modality, e.caps.edit_ref_cap, &inputs);
    const spans = try allocator.alloc(abi.Str, inputs.items.len);
    defer allocator.free(spans);
    for (inputs.items, spans) |b, *s| s.* = .of(b);

    var job = Job.init(allocator, conn, body, model_id, t.modality != .decision and !(shape.live and shape.pcm));
    job.sink.live = shape.live;
    job.wire(engine.machine());
    job.req.inputs = .of(spans);
    job.req.dir = &e.pack;
    job.pcm = shape.pcm;
    const had_error = mlx.errorPending();
    const v = t.step(e.handle, &job.req, &job.sink.progress());
    if (!v.isOk() and job.sink.left) return logLeft(t, "");
    if (!v.isOk()) return job.fail(v);
    // The plugin's last poll ran before its decode: a client gone since then gets no encode and no response.
    if (job.sink.prog.cancelled()) return logLeft(t, " after the last step");
    // A failure latched during the job is the job's, even when the plugin answered ok: never a 200 over it.
    if (!had_error and mlx.errorPending()) return job.fail(abi.Verdict.refuse(.failed, "generation failed"));
    if (shape.live and shape.pcm) return finishPcm(&job, conn, model_id);
    var out: abi.Str = .{};
    const ev = t.encode(e.handle, &out);
    if (!ev.isOk()) return job.fail(ev);
    log.info("[gen] {s} -> {d} bytes\n", .{ t.name.slice(), out.len });
    var extra: abi.Str = .{};
    if (t.extras) |x| x(e.handle, &extra);
    return job.send(t.modality, out.slice(), extra.slice());
}

fn tick(stream: *Live, e: *Engine, conn: *Conn, model_id: []const u8) !void {
    const job = &stream.job;
    const had_error = mlx.errorPending();
    const v = e.table.pcm_tick.?(e.handle, &job.req, &job.sink.progress(), &stream.state);
    if (stream.state != null) {
        if (had_error or !mlx.errorPending()) return;
        // A frame latched a device failure. Drain the plugin through its
        // cancellation path before another stream can consume this error.
        job.sink.left = true;
        _ = e.table.pcm_tick.?(e.handle, &job.req, &job.sink.progress(), &stream.state);
        return job.fail(.refuse(.failed, "generation failed"));
    }
    if (job.sink.left) return logLeft(e.table, "");
    if (!v.isOk()) return job.fail(v);
    if (!had_error and mlx.errorPending()) return job.fail(.refuse(.failed, "generation failed"));
    return finishPcm(job, conn, model_id);
}

/// Logs a job whose response was not sent; out of memory is still answered: an SSE error once the stream began, else a 503.
pub fn jobFailed(conn: *Conn, route: gen.GenRoute, err: anyerror) void {
    if (err == error.OutOfMemory) {
        if (conn.sse_headers_sent) {
            sse.sendTypedError(conn, "out_of_memory", "out of memory");
        } else {
            gen.sendTypedError(conn, 503, "out_of_memory", "out of memory") catch {};
        }
    }
    log.warn("[gen] {s} job failed: {s}\n", .{ @tagName(route), @errorName(err) });
}

/// Speech the plugin makes without MLX, on the calling thread: it never waits for the GPU's work, nor holds it up.
/// False = the job belongs on the inference thread.
pub fn speakBeside(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, e: *Engine, model_id: []const u8) !bool {
    return speakHere(allocator, conn, body, e, model_id) catch |err| {
        if (err != error.OutOfMemory) return err;
        jobFailed(conn, .speech, err);
        return true;
    };
}

fn speakHere(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, e: *Engine, model_id: []const u8) !bool {
    const run = hookOf(e.table, "beside") orelse return false;
    if (e.table.set_loras != null) return false;
    const shape = try admitted(allocator, conn, body, e, .speech) orelse return true;
    var spoken = Spoken{ .job = Job.init(allocator, conn, body, model_id, !(shape.live and shape.pcm)) };
    const job = &spoken.job;
    defer media_progress.streamKeepalive().* = null; // `wire` points it at this connection
    job.beside = true;
    job.sink.live = shape.live;
    job.wire(e.machine);
    job.req.dir = &e.pack;
    job.pcm = shape.pcm;
    if (!run(e.handle, &job.req, &job.sink.progress(), &spoken, Spoken.finish)) return false;
    try spoken.sent;
    return true;
}

const Spoken = struct {
    job: Job,
    sent: anyerror!void = {},

    fn finish(ctx: *anyopaque, v: abi.Verdict, wav: abi.Str) callconv(.c) void {
        const self: *Spoken = @ptrCast(@alignCast(ctx));
        self.sent = self.answer(v, wav.slice());
    }
    fn answer(self: *Spoken, v: abi.Verdict, wav: []const u8) !void {
        const job = &self.job;
        if (job.sink.left or job.sink.prog.cancelled()) return log.info("[gen] speech job cancelled: the client left\n", .{});
        if (!v.isOk()) return job.fail(v);
        if (job.sink.live and job.pcm) return finishPcm(job, job.sink.sctx.conn, job.req.model_id.slice());
        return job.send(.audio, wav, "");
    }
};

/// The table's optional hook `name`; null too when the table was built before that field.
fn hookOf(t: *const abi.MediaTable, comptime name: []const u8) @FieldType(abi.MediaTable, name) {
    const T = abi.MediaTable;
    return if (t.size < @offsetOf(T, name) + @sizeOf(@FieldType(T, name))) null else @field(t, name);
}

fn finishPcm(job: *Job, conn: *Conn, model_id: []const u8) !void {
    if (!job.sink.began) return job.fail(.refuse(.failed, "no audio frames"));
    // Live PCM headers already went out. Preserve chunk framing and the audio bytes.
    if (job.sink.truncated) log.warn("[gen] {s} reached its speech limit during live PCM", .{model_id});
    try conn.writeAll("0\r\n\r\n");
    conn.length_framed = true;
    if (server_mod.g_metrics) |metrics| metrics.recordMediaJob(model_id, job.started.read());
}

fn logLeft(t: *const abi.MediaTable, comptime when: []const u8) void {
    log.info("[gen] {s} job cancelled: the client left" ++ when ++ "\n", .{t.name.slice()});
}

/// `response_format: "pcm"`, which a speech job answers as its WAV's samples with no header.
fn wantsPcm(a: std.mem.Allocator, body: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const f = parsed.value.object.get("response_format") orelse return false;
    return f == .string and std.mem.eql(u8, f.string, "pcm");
}

/// Streamed WAVs keep their own progress channel. Requests needing the
/// normal PCM, adapter or warm-up handling stay on the single-job path.
pub fn speechJoinBytes(a: std.mem.Allocator, body: []const u8, e: *Engine) u64 {
    const t = e.table;
    if (hookOf(t, "speech_batch") == null or t.set_loras != null or t.extras != null or
        e.caps.pcm_stream or !e.caps.routes.speech or !mlx.metalKernelsAvailable()) return 0;
    const join = hookOf(t, "speech_join_bytes") orelse return 0;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return 0;
    defer parsed.deinit();
    if (parsed.value != .object) return 0;
    const obj = parsed.value.object;
    for (obj.keys()) |k| if (std.mem.startsWith(u8, k, "lora_") or std.mem.eql(u8, k, "warm_only")) return 0;
    if (obj.get("response_format")) |format| if (format != .string or !std.mem.eql(u8, format.string, "wav")) return 0;
    return join(e.handle, .of(body));
}

fn speechDone(ctx: *anyopaque, verdict: abi.Verdict, wav: abi.Str) callconv(.c) void {
    const j: *Job = @ptrCast(@alignCast(ctx));
    if (j.sink.left or j.sink.prog.cancelled()) return log.info("[gen] {s} job cancelled: the client left\n", .{j.name.slice()});
    const v = if (verdict.isOk() and mlx.errorPending()) abi.Verdict.refuse(.failed, "generation failed") else verdict;
    (if (v.isOk()) j.send(.audio, wav.slice(), "") else j.fail(v)) catch |err|
        log.warn("[gen] speech response not sent: {s}\n", .{@errorName(err)});
}

pub fn handleSpeakers(e: *Engine, model_id: []const u8, queued: []const Queued) void {
    var speakers: [abi.max_speakers]abi.SpeechJob = undefined;
    var n: usize = 0;
    for (queued) |q| {
        const live = q.live.?;
        const j = &live.job;
        // Even a disconnected owner must resume for its lane to be released.
        if (live.state == null) {
            if (q.conn.peerClosed()) {
                logLeft(e.table, " before the job started");
                continue;
            }
            j.* = Job.init(q.allocator, q.conn, q.body, model_id, true);
            j.name = e.table.name;
            j.wire(engine.machine());
            j.req.dir = &e.pack;
        }
        speakers[n] = .{ .request = &j.req, .state = &live.state, .progress = j.sink.progress(), .ctx = j, .finish = speechDone };
        n += 1;
    }
    if (n != 0) e.table.speech_batch.?(e.handle, .of(speakers[0..n]));
}

/// One queued request of a merged pass.
pub const Queued = struct { allocator: std.mem.Allocator, conn: *Conn, body: []const u8, live: ?*Live = null };

/// Decision requests queued together, answered in one `step_batch` pass (one verdict and result each); a table
/// without `step_batch` answers them one by one.
pub fn handleMany(e: *Engine, model_id: []const u8, queued: []const Queued) void {
    const t = e.table;
    const batch = t.step_batch orelse {
        for (queued) |q| handle(q.allocator, q.conn, q.body, e, .decisions, model_id) catch |err|
            log.warn("[gen] {s} job failed: {s}\n", .{ t.name.slice(), @errorName(err) });
        return;
    };
    const a = std.heap.c_allocator;
    const jobs = a.alloc(Job, queued.len) catch return failAll(queued);
    defer a.free(jobs);
    const reqs = a.alloc(abi.Request, queued.len) catch return failAll(queued);
    defer a.free(reqs);
    const out = a.alloc(abi.Verdict, queued.len) catch return failAll(queued);
    defer a.free(out);
    const results = a.alloc(abi.Str, queued.len) catch return failAll(queued);
    defer a.free(results);
    for (queued, jobs, reqs) |q, *j, *r| {
        j.* = Job.init(q.allocator, q.conn, q.body, model_id, false);
        j.wire(engine.machine());
        j.req.dir = &e.pack;
        r.* = j.req;
    }
    const t0 = std.Io.Timestamp.now(queued[0].conn.io, .boot);
    const turn: abi.Progress = .{ .ctx = null, .report = quietReport, .boundary = chatTurn };
    batch(e.handle, .of(reqs), out.ptr, results.ptr, &turn);
    const ms = @as(f64, @floatFromInt(t0.untilNow(queued[0].conn.io, .boot).nanoseconds)) / 1e6;
    if (queued.len > 1)
        log.info("[decision] {s}: {d} requests merged in one pass, {d:.1} ms\n", .{ t.name.slice(), queued.len, ms })
    else
        log.info("[decision] {s}: 1 request in {d:.1} ms\n", .{ t.name.slice(), ms });
    for (jobs, out, results) |*j, v, r| {
        (if (v.isOk()) j.send(t.modality, r.slice(), "") else j.fail(v)) catch |err|
            log.warn("[gen] response not sent: {s}\n", .{@errorName(err)});
    }
}

fn failAll(queued: []const Queued) void {
    for (queued) |q| gen.sendTypedError(q.conn, 503, "out_of_memory", "out of memory") catch {};
}

fn quietReport(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}

/// A merged pass belongs to no one client: its boundary gives chat its turn and never stops the pass.
pub fn chatTurn(_: ?*anyopaque) callconv(.c) bool {
    if (media_progress.genYield().*) |y| y.step(y.ctx);
    return false;
}

/// The merge weight of a queued decision request: its question count (1 for a body the plugin will refuse).
pub fn questionCount(body: []const u8) u32 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return 1;
    if (v != .object) return 1;
    const q = v.object.get("questions") orelse return 1;
    return if (q == .object) @intCast(@max(1, q.object.count())) else 1;
}

/// One job straight through the table, with no generation response around it: the encoded result (owned by `a`) or
/// the plugin's refusal, whose text is static or in `msg`.
pub const Direct = union(enum) {
    ok: []u8,
    refused: struct { code: abi.Verdict.Code, why: []const u8 },
};

pub fn direct(e: *Engine, a: std.mem.Allocator, body: []const u8, inputs: []const abi.Str, progress: *const abi.Progress, msg: []u8) error{OutOfMemory}!Direct {
    var msg_len: usize = 0;
    const mach = engine.machine();
    const req: abi.Request = .{ .body = .of(body), .inputs = .of(inputs), .message = .{ .ptr = msg.ptr, .cap = msg.len, .len = &msg_len }, .machine = &mach, .dir = &e.pack };
    const v = e.table.step(e.handle, &req, progress);
    var out: abi.Str = .{};
    return answer(a, if (v.isOk()) e.table.encode(e.handle, &out) else v, out, msg[0..msg_len]);
}

fn answer(a: std.mem.Allocator, v: abi.Verdict, result: abi.Str, text: []const u8) error{OutOfMemory}!Direct {
    if (!v.isOk()) return .{ .refused = .{ .code = v.code, .why = if (text.len > 0) text else v.why.slice() } };
    return .{ .ok = try a.dupe(u8, result.slice()) };
}

/// `direct` on the calling thread, for a job the plugin runs without MLX (`MediaTable.beside`); null = the job needs
/// the inference thread. Asks MLX nothing: the machine is the load's copy and the error latch is another job's.
pub fn beside(e: *Engine, a: std.mem.Allocator, body: []const u8, inputs: []const abi.Str, progress: *const abi.Progress, msg: []u8) error{OutOfMemory}!?Direct {
    const run = hookOf(e.table, "beside") orelse return null;
    const Finish = struct {
        a: std.mem.Allocator,
        msg: []const u8,
        msg_len: usize = 0,
        out: error{OutOfMemory}!Direct = undefined,

        fn take(ctx: *anyopaque, v: abi.Verdict, result: abi.Str) callconv(.c) void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.out = answer(f.a, v, result, f.msg[0..f.msg_len]);
        }
    };
    var f: Finish = .{ .a = a, .msg = msg };
    const req: abi.Request = .{ .body = .of(body), .inputs = .of(inputs), .message = .{ .ptr = msg.ptr, .cap = msg.len, .len = &f.msg_len }, .machine = &e.machine, .dir = &e.pack };
    if (!run(e.handle, &req, progress, &f, Finish.take)) return null;
    return try f.out;
}

/// A job's progress when nothing may run between its steps (a live job can itself be a guest of another job).
pub const no_yield: abi.Progress = .{ .ctx = null, .report = quietReport, .boundary = stay };

fn stay(_: ?*anyopaque) callconv(.c) bool {
    return false;
}

/// Speaker activity over `pcm` (f32 mono, 16 kHz) through a diarization plugin: one probability per speaker per frame
/// (owned by `a`) and the speaker count; null after logging a failure.
pub fn diarize(e: *Engine, a: std.mem.Allocator, pcm: []const f32) ?struct { probs: []f32, speakers: u32 } {
    const inputs = [_]abi.Str{.of(std.mem.sliceAsBytes(pcm))};
    var msg: [512]u8 = undefined;
    const turn: abi.Progress = .{ .ctx = null, .report = quietReport, .boundary = chatTurn };
    const bytes = switch (direct(e, a, "{}", &inputs, &turn, &msg) catch return null) {
        .ok => |b| b,
        .refused => |r| {
            log.err("  diarization failed: {s}\n", .{r.why});
            return null;
        },
    };
    defer a.free(bytes);
    if (bytes.len < 4 or (bytes.len - 4) % 4 != 0) {
        log.err("  diarization failed: {s} returned {d} bytes\n", .{ e.table.name.slice(), bytes.len });
        return null;
    }
    const probs = a.alloc(f32, (bytes.len - 4) / 4) catch return null;
    @memcpy(std.mem.sliceAsBytes(probs), bytes[4..]);
    return .{ .probs = probs, .speakers = std.mem.readInt(u32, bytes[0..4], .little) };
}

/// The 400 for an audio route the pack does not serve, naming the route it does; null when it serves `route`.
fn routeHint(e: *const Engine, route: gen.GenRoute) ?[]const u8 {
    if (e.table.modality != .audio) return null;
    const r = e.caps.routes;
    const served = switch (route) {
        .speech => r.speech,
        .music => r.music,
        .sound => r.sound,
        else => true,
    };
    if (served) return null;
    return if (r.music) gen.MUSIC_ROUTE_HINT else if (r.sound) gen.SOUND_ROUTE_HINT else gen.TTS_ROUTE_HINT;
}

/// The uploads in body order, base64-decoded (a WebP arrives as a PNG of the same pixels): image = `image` then each
/// `ref_images` entry, mesh = `image` then each `images` entry. An entry that is not a base64 string arrives empty:
/// the plugin names it, in its own order of checks. So does one past `cap` uploads (16 when the pack names none):
/// the plugin counts it in its own refusal, and it is never decoded.
fn collectInputs(a: std.mem.Allocator, body: []const u8, modality: abi.Modality, cap: u32, out: *std.ArrayList([]u8)) !void {
    if (modality != .image and modality != .mesh) return;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return; // the plugin names a bad body
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const o = parsed.value.object;
    if (o.get("image")) |v| try out.append(a, try decoded(a, v));
    const list = o.get(if (modality == .image) "ref_images" else "images") orelse return;
    if (list != .array) return;
    const limit: usize = if (cap > 0) cap else 16;
    for (list.array.items) |v| try out.append(a, if (out.items.len < limit) try decoded(a, v) else try a.alloc(u8, 0));
}

fn decoded(a: std.mem.Allocator, v: std.json.Value) ![]u8 {
    if (v != .string) return a.alloc(u8, 0);
    return gen.imageB64Alloc(a, v.string) catch |err| if (err == error.OutOfMemory) err else a.alloc(u8, 0);
}

/// One request's state through its job: the table `Request` (with the host's message buffer), the progress sink and
/// the response. `wire` must run once the job sits at its final address (the request points into it).
const Job = struct {
    allocator: std.mem.Allocator,
    req: abi.Request,
    sink: Sink,
    msg_buf: [512]u8 = undefined,
    msg_len: usize = 0,
    mach: abi.Machine = .{},
    started: io_util.Stopwatch,
    pcm: bool = false,
    /// Runs off the inference thread, where a latched MLX error is another job's.
    beside: bool = false,
    /// The table's name, for a job whose `finish` callback sees only the job.
    name: abi.Str = .{},

    /// `streams`: the modality answers `"stream": true` with SSE (decisions never do).
    fn init(allocator: std.mem.Allocator, conn: *Conn, body: []const u8, model_id: []const u8, streams: bool) Job {
        return .{
            .allocator = allocator,
            .req = .{ .body = .of(body), .model_id = .of(model_id) },
            .sink = .{ .sctx = gen.videoStreamCtx(conn, allocator, body, streams and sse.bodyWantsTrue(body, "stream")) },
            .started = io_util.Stopwatch.init(conn.io),
        };
    }

    fn wire(self: *Job, mach: abi.Machine) void {
        self.req.message = .{ .ptr = &self.msg_buf, .cap = self.msg_buf.len, .len = &self.msg_len };
        self.mach = mach;
        self.req.machine = &self.mach;
        self.sink.prog = self.sink.sctx.progress();
    }

    /// The refusal's text: what the plugin composed, else its static reason.
    fn text(self: *const Job, v: abi.Verdict) []const u8 {
        return if (self.msg_len > 0) self.msg_buf[0..self.msg_len] else v.why.slice();
    }

    /// Whether `v` is a memory refusal or runtime OOM (never a lost GPU context, which only a restart clears).
    fn isOutOfMemory(self: *const Job, v: abi.Verdict) bool {
        if (self.beside) return v.code == .too_large or v.code == .busy;
        if (mlx.gpuContextLost()) return false;
        if (v.code == .too_large or v.code == .busy) return true;
        const latched = mlx.peekErrorName() orelse return false;
        return std.mem.eql(u8, latched, "OutOfMemory");
    }

    /// The failure arm: a refusal of the request is a 400, the machine's capacity a 503, anything else a 500 (or a
    /// 503 when the latched MLX failure says memory); once the stream began, an SSE `error` event.
    fn fail(self: *Job, v: abi.Verdict) !void {
        const conn = self.sink.sctx.conn;
        const msg = self.text(v);
        log.err("[gen] job failed: {s}\n", .{msg});
        // No final zero chunk on failure so a reader detects a truncated PCM stream.
        if (self.sink.live and self.sink.began and !self.sink.sctx.stream) return;
        const refusal = v.code == .unsupported or v.code == .too_large;
        const err_type: ?[]const u8 = if (self.isOutOfMemory(v)) "out_of_memory" else null;
        if (self.sink.sctx.stream and (self.sink.began or !refusal)) {
            try self.sink.begin();
            sse.sendTypedError(conn, err_type, msg);
            return;
        }
        const status: u16 = if (refusal) 400 else if (v.code == .busy) 503 else if (self.beside) 500 else gen.jobFailureStatus(error.MediaJobFailed);
        return gen.sendTypedError(conn, status, err_type, msg);
    }

    /// The modality's response for `bytes` (as `encode` defines them); `extra` = the table's `extras`. A job that
    /// answered counts in its model's usage row.
    fn send(self: *Job, modality: abi.Modality, bytes: []const u8, extra: []const u8) !void {
        try self.sink.begin();
        const conn = self.sink.sctx.conn;
        const stream = self.sink.sctx.stream;
        // Taken before the switch: a result that is not a WAV is a 500, never a served job.
        const samples = if (self.pcm) wav_mod.dataChunk(bytes) catch return gen.sendError(conn, 500, "the model's audio is not a WAV") else null;
        try switch (modality) {
            .audio => gen.sendAudioResult(self.allocator, conn, samples orelse bytes, samples != null, stream, extra, self.sink.truncated),
            .image => gen.sendPngResult(self.allocator, conn, bytes, stream),
            .mesh => gen.sendGlbResult(self.allocator, conn, bytes, stream),
            .video => gen.sendJsonMembers(self.allocator, conn, bytes, stream),
            .decision => gen.sendBytesJson(conn, self.allocator, bytes),
            // Neither runs as a generation job: `diarize` serves the transcription companion, `api/audio/motion.zig` motion.
            .diarization, .motion => unreachable,
        };
        if (server_mod.g_metrics) |m| m.recordMediaJob(self.req.model_id.slice(), self.started.read());
    }
};

/// The job's progress sink: SSE headers go out with the first event (a request the plugin refuses before any
/// progress is a plain 400), chat runs at each boundary, previews ride the stream, a client that left is remembered.
const Sink = struct {
    sctx: sse.StreamCtx,
    prog: sse.Progress = undefined,
    began: bool = false,
    left: bool = false,
    live: bool = false,
    truncated: bool = false,

    fn progress(self: *Sink) abi.Progress {
        const o = self.prog.preview_opts;
        return .{
            .ctx = self,
            .report = report,
            .pcm = if (self.live) emitPcm else null,
            .boundary = boundary,
            .preview_opts = .{ .enabled = self.prog.wantsPreview(), .frames = o.frames, .max_side = o.max_side },
            .preview = if (self.prog.wantsPreview()) preview else null,
        };
    }

    fn emitPcm(ctx: ?*anyopaque, bytes: abi.Str) callconv(.c) bool {
        const self: *Sink = @ptrCast(@alignCast(ctx.?));
        self.writePcm(bytes.slice()) catch {
            self.left = true;
            return false;
        };
        return true;
    }

    fn writePcm(self: *Sink, pcm: []const u8) !void {
        if (pcm.len == 0) return;
        try self.begin();
        try gen.sendAudioFrame(std.heap.c_allocator, self.sctx.conn, self.sctx.stream, 24000, pcm);
    }

    fn begin(self: *Sink) !void {
        if (self.began) return;
        self.began = true;
        if (self.sctx.stream) {
            try self.sctx.conn.writeAll(sse.headers);
            self.sctx.conn.sse_headers_sent = true;
        } else if (self.live) {
            try self.sctx.conn.writeAll(gen.PCM_STREAM_HEAD);
        }
    }

    /// An empty `stage` begins the response (SSE headers) without an event: a job that answered a streamed request
    /// from its first step reports its failures as SSE events from there on.
    fn report(ctx: ?*anyopaque, stage: abi.Str, n: u32, total: u32) callconv(.c) void {
        const self: *Sink = @ptrCast(@alignCast(ctx.?));
        if (std.mem.eql(u8, stage.slice(), media_progress.truncated_stage)) {
            self.truncated = true;
            return;
        }
        self.begin() catch {
            self.sctx.cancelled = true;
            return;
        };
        if (stage.len > 0) self.prog.emit(stage.slice(), n, total);
    }

    fn preview(ctx: ?*anyopaque, stage: abi.Str, n: u32, total: u32, frame: *const abi.PreviewFrame) callconv(.c) void {
        const self: *Sink = @ptrCast(@alignCast(ctx.?));
        self.begin() catch {
            self.sctx.cancelled = true;
            return;
        };
        self.prog.emitPreview(stage.slice(), n, total, .{ .jpeg = @constCast(frame.bytes.slice()), .w = frame.w, .h = frame.h, .mime = frame.mime.slice() });
    }

    fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
        const self: *Sink = @ptrCast(@alignCast(ctx.?));
        if (!self.left and self.prog.boundary()) self.left = true;
        return self.left;
    }
};

// ── tests ──

const testing = std.testing;
const test_conn = @import("test_conn.zig");
const metrics_mod = @import("../../metrics/metrics.zig");

const capture = test_conn.capture;
const captureMany = test_conn.captureMany;

test "plugin arm: chat gets one turn per step boundary, from the driver, through a backend's progress" {
    var sv: [2]std.posix.fd_t = undefined;
    try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    defer _ = std.c.close(sv[0]);
    var conn: Conn = undefined;
    conn.init(.{ .socket = .{ .handle = sv[0], .address = @import("test_conn.zig").loopback } }, testing.io);
    const Count = struct {
        var turns: u32 = 0;
        fn step(_: *anyopaque) void {
            turns += 1;
        }
        fn serve(_: *anyopaque, _: *const std.atomic.Value(bool)) void {}
        fn wake(_: *anyopaque) void {}
    };
    var dummy: u8 = 0;
    const hook = sse.Yield{ .ctx = &dummy, .step = Count.step, .serve_until = Count.serve, .wake = Count.wake };
    media_progress.genYield().* = &hook;
    defer media_progress.genYield().* = null;
    var sink = Sink{ .sctx = .{ .conn = &conn, .stream = false } };
    sink.prog = sink.sctx.progress();
    const p = sink.progress();
    const backend = @import("../../../sdk/media/job.zig").progressOf(&p);
    try testing.expect(!backend.boundary());
    try testing.expectEqual(@as(u32, 1), Count.turns);
}

/// A table whose behaviour each test sets: decision, video or diarization jobs over no weights.
const Fake = struct {
    var result: []const u8 = "";
    var request_peak: u64 = 0;
    var refused_load: ?[]const u8 = null;
    var handle_byte: u8 = 0;
    var steps: u32 = 0;
    var encodes: u32 = 0;
    /// "leaves_late" in the body: `step` closes this peer and answers ok without polling (a decode past its last check).
    var hang_up: ?std.posix.fd_t = null;
    const jpeg = "\xff\xd8not-a-real-jpeg";

    fn table(m: abi.Modality, batch: bool) abi.MediaTable {
        return .{
            .name = .of("fake"),
            .claims = claims,
            .required_file = .of("x"),
            .modality = m,
            .caps = caps,
            .bill_load = billLoad,
            .bill_request = billRequest,
            .load = load,
            .unload = unload,
            .step = step,
            .encode = encode,
            .step_batch = if (batch) stepBatch else null,
        };
    }
    fn claims(_: abi.Str, _: *const abi.PackDir) callconv(.c) abi.Claim {
        return .no;
    }
    fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
        out.* = .{};
    }
    fn billLoad(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
        return 1;
    }
    fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
        return request_peak;
    }
    fn load(_: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
        if (refused_load) |n| {
            out.* = abi.Verdict.named(.failed, n);
            return null;
        }
        return &handle_byte;
    }
    fn unload(_: *anyopaque) callconv(.c) void {}
    /// "bad" in the body is refused with a composed text naming the model; otherwise one step with a preview. Every
    /// request carries the engine's pack.
    fn one(req: *const abi.Request) abi.Verdict {
        if (req.dir == null) return abi.Verdict.refuse(.failed, "no pack dir on the request");
        if (std.mem.indexOf(u8, req.body.slice(), "too_large") != null)
            return req.refuseFmt(.too_large, "canvas does not fit", "canvas does not fit for {s}", .{req.model_id.slice()});
        if (std.mem.indexOf(u8, req.body.slice(), "oom") != null)
            return abi.Verdict.refuse(.busy, "out of memory");
        if (std.mem.indexOf(u8, req.body.slice(), "bad") != null)
            return req.refuseFmt(.unsupported, "bad request", "bad request for {s}", .{req.model_id.slice()});
        return .ok;
    }
    fn step(_: *anyopaque, req: *const abi.Request, p: *const abi.Progress) callconv(.c) abi.Verdict {
        steps += 1;
        const v = one(req);
        if (!v.isOk()) return v;
        if (std.mem.indexOf(u8, req.body.slice(), "leaves_late") != null) {
            if (hang_up) |fd| _ = std.c.close(fd);
            return .ok;
        }
        if (std.mem.indexOf(u8, req.body.slice(), "cap_hit") != null) {
            media_progress.markTruncated(p);
            media_progress.markTruncated(p);
        }
        p.report(p.ctx, .of("denoise"), 0, 2);
        if (p.preview) |f| f(p.ctx, .of("denoise"), 1, 2, &.{ .bytes = .of(jpeg), .w = 4, .h = 2 });
        if (p.boundary(p.ctx)) return abi.Verdict.refuse(.failed, "the client left");
        return .ok;
    }
    fn encode(_: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
        encodes += 1;
        out.* = .of(result);
        return .ok;
    }
    /// Each merged request answers its own body back.
    fn stepBatch(_: *anyopaque, reqs: abi.Span(abi.Request), out: [*]abi.Verdict, results: [*]abi.Str, _: *const abi.Progress) callconv(.c) void {
        for (reqs.slice(), 0..) |*r, i| {
            out[i] = one(r);
            results[i] = r.body;
        }
    }
};

/// A fake engine over an empty folder; `deinit` it.
fn fakeEngine(dir: *testing.TmpDir, t: *const abi.MediaTable) !*Engine {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = pbuf[0..try dir.dir.realPath(testing.io, &pbuf)];
    return Engine.load(testing.io, testing.allocator, path, t, mlx.mlx_default_cpu_stream_new());
}

fn sendJsonBody(conn: *Conn, a: std.mem.Allocator, json: []const u8) !void {
    return gen.sendBytesJson(conn, a, json);
}
fn sendErr(conn: *Conn, code: u16, msg: []const u8) !void {
    return gen.sendError(conn, code, msg);
}

test "plugin arm: the reserve is the table's request bill as is, below the load bill too; 0 leaves the load bill" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.mesh, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    defer Fake.request_peak = 0;
    for ([_]u64{ 0, 7 << 30 }) |peak| {
        Fake.request_peak = peak;
        try testing.expectEqual(peak, e.requestPeak("{}"));
    }
}

test "plugin arm: a job runs beside the inference thread with the load's machine, or is left to it" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const Run = struct {
        fn beside(_: *anyopaque, req: *const abi.Request, _: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, abi.Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
            const body = req.body.slice();
            if (std.mem.eql(u8, body, "long")) return false;
            var said = [_]u8{ 'm', 'o', 'v', 'e' };
            if (std.mem.eql(u8, body, "bad")) finish(ctx, req.refuseFmt(.unsupported, "bad", "bad {d}", .{req.machine.?.ram_total}), .{}) else finish(ctx, .ok, .of(&said));
            // The result is only this call's: a caller that kept the slice would read this.
            @memset(&said, 'x');
            return true;
        }
    };
    var t = Fake.table(.motion, false);
    t.beside = Run.beside;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.machine.ram_total = 7;
    var msg: [32]u8 = undefined;
    const got = (try beside(e, testing.allocator, "live", &.{}, &no_yield, &msg)).?;
    defer testing.allocator.free(got.ok);
    try testing.expectEqualStrings("move", got.ok);
    try testing.expectEqualStrings("bad 7", (try beside(e, testing.allocator, "bad", &.{}, &no_yield, &msg)).?.refused.why);
    try testing.expect(try beside(e, testing.allocator, "long", &.{}, &no_yield, &msg) == null);
    t.size = @offsetOf(abi.MediaTable, "beside");
    try testing.expect(try beside(e, testing.allocator, "live", &.{}, &no_yield, &msg) == null);
}

test "plugin arm: a table that ends with speech_join_bytes joins, one that ends before it does not" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const Run = struct {
        fn joinBytes(_: *const anyopaque, _: abi.Str) callconv(.c) u64 {
            return 7;
        }
        fn batch(_: *anyopaque, _: abi.Span(abi.SpeechJob)) callconv(.c) void {}
    };
    var t = Fake.table(.audio, false);
    t.speech_batch = Run.batch;
    t.speech_join_bytes = Run.joinBytes;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    t.size = @offsetOf(abi.MediaTable, "speech_join_bytes") + @sizeOf(@FieldType(abi.MediaTable, "speech_join_bytes"));
    try testing.expectEqual(if (mlx.metalKernelsAvailable()) @as(u64, 7) else 0, speechJoinBytes(testing.allocator, "{}", e));
    t.size = @offsetOf(abi.MediaTable, "speech_join_bytes");
    try testing.expectEqual(0, speechJoinBytes(testing.allocator, "{}", e));
}

test "plugin arm: grouped speech keeps progress, WAVs and refusals with their owners" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const Run = struct {
        fn joinBytes(_: *const anyopaque, _: abi.Str) callconv(.c) u64 {
            return 7;
        }
        fn batch(_: *anyopaque, items: abi.Span(abi.SpeechJob)) callconv(.c) void {
            const callers = items.slice();
            const p = callers[0].progress;
            p.report(p.ctx, .of("Generating audio"), 8, 0);
            const rejected = callers[1];
            rejected.finish(rejected.ctx, .refuse(.unsupported, "invalid reference"), .{});
            callers[0].finish(callers[0].ctx, .ok, .of("WAVE"));
        }

        fn run(conns: *[2]Conn, eng: *Engine, al: std.mem.Allocator) void {
            var live: [2]Live = @splat(.{});
            handleSpeakers(eng, "voices", &.{
                .{ .allocator = al, .conn = &conns[0], .live = &live[0], .body = "{\"stream\":true}" },
                .{ .allocator = al, .conn = &conns[1], .live = &live[1], .body = "{}" },
            });
        }
    };
    var t = Fake.table(.audio, false);
    t.speech_batch = Run.batch;
    t.speech_join_bytes = Run.joinBytes;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    try testing.expectEqual(if (mlx.metalKernelsAvailable()) @as(u64, 7) else 0, speechJoinBytes(a, "{}", e));
    t.speech_join_bytes = null;
    try testing.expectEqual(0, speechJoinBytes(a, "{}", e));
    t.speech_join_bytes = Run.joinBytes;
    var metrics = metrics_mod.Metrics.init();
    server_mod.g_metrics = &metrics;
    defer server_mod.g_metrics = null;
    try testing.expectEqual(0, speechJoinBytes(a, "{\"response_format\":\"pcm\"}", e));
    try testing.expectEqual(0, speechJoinBytes(a, "{\"lora_path\":\"test\"}", e));
    try testing.expectEqual(0, speechJoinBytes(a, "{\"warm_only\":true}", e));
    const got = try captureMany(a, 2, Run.run, .{ e, a });
    defer for (got) |g| a.free(g);
    try testing.expect(std.mem.indexOf(u8, got[0], "Generating audio") != null);
    try testing.expect(std.mem.indexOf(u8, got[0], "V0FWRQ==") != null);
    try testing.expect(std.mem.indexOf(u8, got[0], "invalid reference") == null);
    const bad = try capture(a, sendErr, .{ 400, "invalid reference" });
    defer a.free(bad);
    try testing.expectEqualStrings(bad, got[1]);
}

test "plugin arm: merged decision requests run as one batch, each answered with its own body or composed refusal" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.decision, true);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    var m = metrics_mod.Metrics.init();
    server_mod.g_metrics = &m;
    defer server_mod.g_metrics = null;
    const bodies = [_][]const u8{ "{\"questions\":{\"a\":{},\"b\":{}}}", "{\"bad\":1}" };
    const Run = struct {
        fn f(conns: *[2]Conn, eng: *Engine, al: std.mem.Allocator, bs: []const []const u8) void {
            var q: [2]Queued = undefined;
            for (&q, conns, bs) |*x, *c, b| x.* = .{ .allocator = al, .conn = c, .body = b };
            handleMany(eng, "laya-x", &q);
        }
    };
    const got = try captureMany(a, 2, Run.f, .{ e, a, &bodies });
    defer for (got) |g| a.free(g);
    const ok = try capture(a, sendJsonBody, .{ a, bodies[0] });
    defer a.free(ok);
    const bad = try capture(a, sendErr, .{ 400, "bad request for laya-x" });
    defer a.free(bad);
    try testing.expectEqualStrings(ok, got[0]);
    try testing.expectEqualStrings(bad, got[1]);
    // The pass answered one of its two requests: one media job on the model's row.
    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try metrics_mod.renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, buf[0..w.end], .{});
    defer parsed.deinit();
    const row = parsed.value.object.get("usage").?.array.items[0].object;
    try testing.expectEqualStrings("laya-x", row.get("model").?.string);
    try testing.expectEqual(@as(i64, 1), row.get("media_requests").?.integer);
    try testing.expectEqual(@as(u32, 2), questionCount(bodies[0]));
    try testing.expectEqual(@as(u32, 1), questionCount("{\"questions\":[]}"));
}

fn videoRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    return handle(a, conn, body, e, .video, "v");
}
/// What the legacy video handlers wrote for the same job: SSE headers, a progress event, a preview event, the result.
fn legacyVideo(conn: *Conn, a: std.mem.Allocator, body: []const u8, members: []const u8) !void {
    const stream = sse.bodyWantsTrue(body, "stream");
    var sctx = gen.videoStreamCtx(conn, a, body, stream);
    const p = sctx.progress();
    if (stream) try conn.writeAll(sse.headers);
    p.emit("denoise", 0, 2);
    if (p.wantsPreview()) p.emitPreview("denoise", 1, 2, .{ .jpeg = @constCast(Fake.jpeg), .w = 4, .h = 2 });
    return gen.sendJsonMembers(a, conn, members, stream);
}

test "plugin arm: a video job writes the legacy bytes, previews and JSON members included" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.video, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    Fake.result = "\"frames\":1,\"height\":2,\"width\":4,\"fps\":24,\"format\":\"rgb8\",\"data\":\"AAAA\"";
    for ([_][]const u8{ "{}", "{\"stream\":true}", "{\"stream\":true,\"preview\":true}", "{\"bad\":1,\"stream\":true}" }) |body| {
        const got = try capture(a, videoRoute, .{ a, body, e });
        defer a.free(got);
        const want = if (std.mem.indexOf(u8, body, "bad") != null)
            try capture(a, sendErr, .{ 400, "bad request for v" })
        else
            try capture(a, legacyVideo, .{ a, body, Fake.result });
        defer a.free(want);
        try testing.expectEqualStrings(want, got);
    }
    // The members writer is the legacy body: `{"created":0,` + members + `}` as one JSON response.
    const whole = try std.fmt.allocPrint(a, "{{\"created\":0,{s}}}", .{Fake.result});
    defer a.free(whole);
    const one = try capture(a, sendJsonBody, .{ a, whole });
    defer a.free(one);
    const parts = try capture(a, legacyVideo, .{ a, "{}", Fake.result });
    defer a.free(parts);
    try testing.expectEqualStrings(one, parts);
}

test "plugin arm: a served job counts once in its model's usage row and the media histogram; a refused one does not" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.video, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    Fake.result = "\"frames\":1,\"height\":2,\"width\":4,\"fps\":24,\"format\":\"rgb8\",\"data\":\"AAAA\"";
    var m = metrics_mod.Metrics.init();
    server_mod.g_metrics = &m;
    defer server_mod.g_metrics = null;
    for ([_][]const u8{ "{}", "{\"bad\":1}" }) |body| a.free(try capture(a, videoRoute, .{ a, body, e }));

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try metrics_mod.renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, buf[0..w.end], .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("usage").?.array.items;
    try testing.expectEqual(@as(usize, 1), rows.len);
    try testing.expectEqualStrings("v", rows[0].object.get("model").?.string);
    try testing.expectEqual(@as(i64, 1), rows[0].object.get("media_requests").?.integer);
    try testing.expect(rows[0].object.get("media_ns").?.integer > 0);
    const media = parsed.value.object.get("histograms").?.object.get("media_job_seconds").?.object;
    try testing.expectEqual(@as(i64, 1), media.get("count").?.integer);
}

test "plugin arm: a job whose client left never runs from the queue, and past its last check is neither encoded nor counted" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.video, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    var m = metrics_mod.Metrics.init();
    server_mod.g_metrics = &m;
    defer server_mod.g_metrics = null;
    Fake.steps = 0;
    Fake.encodes = 0;
    defer Fake.hang_up = null;
    for ([_]bool{ true, false }) |queued| {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        if (queued) _ = std.c.close(sv[1]) else Fake.hang_up = sv[1];
        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = sv[0], .address = test_conn.loopback } }, testing.io);
        handle(a, &conn, "{\"leaves_late\":1}", e, .video, "v") catch {};
        media_progress.streamKeepalive().* = null;
    }
    try testing.expectEqual(@as(u32, 1), Fake.steps);
    try testing.expectEqual(@as(u32, 0), Fake.encodes);
    try testing.expectEqual(@as(u64, 0), m.media_job_ns.count.load(.monotonic));
}

fn imageRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    return handle(a, conn, body, e, .image, "img");
}

test "plugin arm: an image job forwards SSE preview frames when preview:true and omits them otherwise" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.image, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    Fake.result = "png-bytes";

    const enc = std.base64.standard.Encoder;
    const b64_jpg = try a.alloc(u8, enc.calcSize(Fake.jpeg.len));
    defer a.free(b64_jpg);
    _ = enc.encode(b64_jpg, Fake.jpeg);
    const preview_needle = try std.fmt.allocPrint(a, "\"preview\":\"{s}\"", .{b64_jpg});
    defer a.free(preview_needle);

    const with_prev = try capture(a, imageRoute, .{ a, "{\"stream\":true,\"preview\":true,\"preview_max_side\":256}", e });
    defer a.free(with_prev);
    try testing.expect(std.mem.indexOf(u8, with_prev, preview_needle) != null);
    try testing.expect(std.mem.indexOf(u8, with_prev, "\"mime\":\"image/jpeg\"") != null);

    const no_prev = try capture(a, imageRoute, .{ a, "{\"stream\":true}", e });
    defer a.free(no_prev);
    try testing.expect(std.mem.indexOf(u8, no_prev, "\"preview\":") == null);
    try testing.expect(std.mem.indexOf(u8, no_prev, "\"stage\":\"denoise\"") != null);
}

fn audioRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    return handle(a, conn, body, e, .speech, "w");
}
fn musicRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    return handle(a, conn, body, e, .music, "w");
}
fn legacyWav(conn: *Conn, a: std.mem.Allocator, body: []const u8, wav: []const u8, extra: []const u8) !void {
    const stream = sse.bodyWantsTrue(body, "stream");
    var sctx = gen.videoStreamCtx(conn, a, body, stream);
    const p = sctx.progress();
    if (stream) try conn.writeAll(sse.headers);
    p.emit("denoise", 0, 2);
    return gen.sendWavWith(a, conn, wav, stream, extra);
}

test "plugin arm: an audio result's extras ride the streamed complete event beside the WAV, never the plain body" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const Extras = struct {
        fn f(_: *anyopaque, out: *abi.Str) callconv(.c) void {
            out.* = .of(",\"abc\":\"X:1\"");
        }
    };
    var t = Fake.table(.audio, false);
    t.extras = Extras.f;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    Fake.result = "RIFFwav";
    for ([_][]const u8{ "{}", "{\"stream\":true}" }) |body| {
        const got = try capture(a, audioRoute, .{ a, body, e });
        defer a.free(got);
        const want = try capture(a, legacyWav, .{ a, body, Fake.result, ",\"abc\":\"X:1\"" });
        defer a.free(want);
        try testing.expectEqualStrings(want, got);
    }
}

test "phonon: a streaming speech backend writes raw PCM chunks during step and can still refuse before audio" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = Fake.table(.audio, false);
    t.step = struct {
        fn run(_: *anyopaque, req: *const abi.Request, p: *const abi.Progress) callconv(.c) abi.Verdict {
            const v = Fake.one(req);
            if (!v.isOk()) return v;
            const send = p.pcm orelse return .refuse(.failed, "no sink");
            if (!send(p.ctx, .of("abcd")) or !send(p.ctx, .of("ef"))) return .refuse(.failed, "write");
            return .ok;
        }
    }.run;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    e.caps.pcm_stream = true;
    const got = try capture(a, audioRoute, .{ a, "{\"stream\":true,\"response_format\":\"pcm\"}", e });
    defer a.free(got);
    try testing.expect(std.mem.endsWith(u8, got, "\r\n\r\n4\r\nabcd\r\n2\r\nef\r\n0\r\n\r\n"));
    const bad = try capture(a, audioRoute, .{ a, "{\"stream\":true,\"response_format\":\"pcm\",\"input\":\"bad\"}", e });
    defer a.free(bad);
    try testing.expect(std.mem.startsWith(u8, bad, "HTTP/1.1 400"));
}

fn besideRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    try testing.expect(try speakBeside(a, conn, body, e, "w"));
}

fn queuedRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    try testing.expect(!try speakBeside(a, conn, body, e, "w"));
}

test "plugin arm: speech beside the inference thread answers as the queued job does, whatever MLX error another job latched" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    var t = Fake.table(.audio, false);
    t.beside = struct {
        fn run(_: *anyopaque, req: *const abi.Request, p: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, abi.Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
            if (std.mem.indexOf(u8, req.body.slice(), "queue") != null) return false;
            const v = Fake.one(req);
            const raw = p.pcm != null and std.mem.indexOf(u8, req.body.slice(), "pcm") != null;
            if (v.isOk() and raw) _ = p.pcm.?(p.ctx, .of("abcd"));
            finish(ctx, v, .of(if (raw) "" else "RIFFwav"));
            return true;
        }
    }.run;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    e.caps.pcm_stream = true;
    mlx.latchErrorForTest("[metal::malloc] Attempting to allocate too much, insufficient memory");
    defer _ = mlx.takeError(&stale);
    const cases = [_]struct { body: []const u8, starts: []const u8, ends: []const u8 }{
        .{ .body = "{\"stream\":true,\"response_format\":\"pcm\"}", .starts = "HTTP/1.1 200", .ends = "\r\n\r\n4\r\nabcd\r\n0\r\n\r\n" },
        .{ .body = "{}", .starts = "HTTP/1.1 200", .ends = "RIFFwav" },
        .{ .body = "{\"input\":\"bad\"}", .starts = "HTTP/1.1 400", .ends = "" },
        .{ .body = "{\"lora_path\":\"/tmp/a.safetensors\"}", .starts = "HTTP/1.1 400", .ends = "" },
    };
    for (cases) |c| {
        const got = try capture(a, besideRoute, .{ a, c.body, e });
        defer a.free(got);
        try testing.expect(std.mem.startsWith(u8, got, c.starts) and std.mem.endsWith(u8, got, c.ends));
        try testing.expect(std.mem.indexOf(u8, got, "out_of_memory") == null);
    }
    try testing.expect(mlx.errorPending());
    // Left to the queue: nothing is written.
    const left = try capture(a, queuedRoute, .{ a, "{\"input\":\"queue\"}", e });
    defer a.free(left);
    try testing.expectEqualStrings("", left);
}

test "plugin arm: speech beside the inference thread answers an out-of-memory, as a 503 or in its stream" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = Fake.table(.audio, false);
    t.beside = struct {
        fn run(_: *anyopaque, _: *const abi.Request, _: *const abi.Progress, ctx: *anyopaque, finish: *const fn (*anyopaque, abi.Verdict, abi.Str) callconv(.c) void) callconv(.c) bool {
            finish(ctx, .ok, .of("RIFFwav"));
            return true;
        }
    }.run;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    const plain = try capture(a, besideRoute, .{ testing.failing_allocator, "{}", e });
    defer a.free(plain);
    try testing.expect(std.mem.startsWith(u8, plain, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, plain, "\"type\":\"out_of_memory\"") != null);
    const streamed = try capture(a, besideRoute, .{ testing.failing_allocator, "{\"stream\":true}", e });
    defer a.free(streamed);
    try testing.expect(std.mem.startsWith(u8, streamed, "HTTP/1.1 200 "));
    try testing.expect(std.mem.indexOf(u8, streamed, "HTTP/1.1 503") == null);
    try testing.expect(std.mem.indexOf(u8, streamed, "\"type\":\"error\",\"code\":\"out_of_memory\"") != null);
}

test "plugin arm: response_format pcm answers the WAV's samples with no header on speech only; a pcm stream is a named 400" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.audio, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    const wav = try wav_mod.encodePcm16Mono(a, &.{ 0, 0.5, -0.5 }, 24000);
    defer a.free(wav);
    Fake.result = wav;

    const pcm = try capture(a, audioRoute, .{ a, "{\"response_format\":\"pcm\"}", e });
    defer a.free(pcm);
    try testing.expect(std.mem.indexOf(u8, pcm, "Content-Type: audio/pcm\r\n") != null);
    try testing.expect(std.mem.endsWith(u8, pcm, "\r\n\r\n" ++ "\x00\x00\x00\x40\x00\xc0"));

    const streamed = try capture(a, audioRoute, .{ a, "{\"response_format\":\"pcm\",\"stream\":true}", e });
    defer a.free(streamed);
    const refused = try capture(a, sendErr, .{ 400, "a streamed answer is WAV: 'response_format' must be \"wav\"" });
    defer a.free(refused);
    try testing.expectEqualStrings(refused, streamed);

    const body = "{\"response_format\":\"wav\"}";
    const got = try capture(a, audioRoute, .{ a, body, e });
    defer a.free(got);
    const want = try capture(a, legacyWav, .{ a, body, wav, "" });
    defer a.free(want);
    try testing.expectEqualStrings(want, got);

    e.caps.routes.music = true;
    const music_body = "{\"response_format\":\"pcm\",\"stream\":true}";
    const music = try capture(a, musicRoute, .{ a, music_body, e });
    defer a.free(music);
    const music_want = try capture(a, legacyWav, .{ a, music_body, wav, "" });
    defer a.free(music_want);
    try testing.expectEqualStrings(music_want, music);
}

test "plugin arm: a pcm answer from a result that is not a WAV is a named 500 and counts as no served job" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.audio, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    e.caps.routes.speech = true;
    Fake.result = "not a wav";
    var m = metrics_mod.Metrics.init();
    server_mod.g_metrics = &m;
    defer server_mod.g_metrics = null;

    const got = try capture(a, audioRoute, .{ a, "{\"response_format\":\"pcm\"}", e });
    defer a.free(got);
    const want = try capture(a, sendErr, .{ 500, "the model's audio is not a WAV" });
    defer a.free(want);
    try testing.expectEqualStrings(want, got);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try metrics_mod.renderJson(&m, &.{}, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, buf[0..w.end], .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(usize, 0), parsed.value.object.get("usage").?.array.items.len);
}

test "plugin arm: a refused load keeps the plugin's own error name; a diarizer returns its speakers and probabilities" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.diarization, false);
    Fake.refused_load = "MissingWeight";
    try testing.expectError(error.MediaPluginLoadFailed, fakeEngine(&tmp, &t));
    try testing.expectEqualStrings("MissingWeight", @import("engine.zig").loadErrorName(error.MediaPluginLoadFailed));
    try testing.expectEqualStrings("FileNotFound", @import("engine.zig").loadErrorName(error.FileNotFound));
    Fake.refused_load = null;
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    var res: [4 + 4 * 4]u8 = undefined;
    std.mem.writeInt(u32, res[0..4], 2, .little);
    const probs = [_]f32{ 0.25, 0.75, 1, 0 };
    @memcpy(res[4..], std.mem.sliceAsBytes(&probs));
    Fake.result = &res;
    const r = diarize(e, testing.allocator, &.{ 0, 0.5 }).?;
    defer testing.allocator.free(r.probs);
    try testing.expectEqual(@as(u32, 2), r.speakers);
    try testing.expectEqualSlices(f32, &probs, r.probs);
}

test "plugin arm: memory refusals and OOMs emit typed out_of_memory on HTTP and SSE, while unsupported and lost GPU do not; only a 503 asks for a retry" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.image, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();

    // Pre-step too_large stays HTTP 400 (even with stream:true) and carries type: out_of_memory.
    const too_large = try capture(a, imageRoute, .{ a, "{\"too_large\":1,\"stream\":true}", e });
    defer a.free(too_large);
    try testing.expect(std.mem.startsWith(u8, too_large, "HTTP/1.1 400 "));
    try testing.expect(std.mem.indexOf(u8, too_large, "\"type\":\"out_of_memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, too_large, "\r\nRetry-After: 1\r\n") == null);

    // Unsupported stays untyped HTTP 400.
    const unsupported = try capture(a, imageRoute, .{ a, "{\"bad\":1,\"stream\":true}", e });
    defer a.free(unsupported);
    try testing.expect(std.mem.startsWith(u8, unsupported, "HTTP/1.1 400 "));
    try testing.expect(std.mem.indexOf(u8, unsupported, "out_of_memory") == null);

    // Runtime OOM (.busy): 503 JSON with type: out_of_memory when non-streaming, SSE code: out_of_memory when streaming.
    const oom_http = try capture(a, imageRoute, .{ a, "{\"oom\":1}", e });
    defer a.free(oom_http);
    try testing.expect(std.mem.startsWith(u8, oom_http, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, oom_http, "\"type\":\"out_of_memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, oom_http, "\r\nRetry-After: 1\r\n") != null);

    const oom_sse = try capture(a, imageRoute, .{ a, "{\"oom\":1,\"stream\":true}", e });
    defer a.free(oom_sse);
    try testing.expect(std.mem.indexOf(u8, oom_sse, "Content-Type: text/event-stream") != null);
    try testing.expect(std.mem.indexOf(u8, oom_sse, "\"type\":\"error\",\"code\":\"out_of_memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, oom_sse, "\r\nRetry-After: 1\r\n") == null);

    // A lost GPU context is never classified as out_of_memory (unloading models cannot fix it).
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale);
    defer mlx.resetGpuContextLostForTest();
    mlx.latchErrorForTest("cudaGraphLaunch(graph_exec, stream_) failed: an illegal memory access was encountered");
    _ = mlx.takeError(&stale);
    const lost = try capture(a, imageRoute, .{ a, "{\"oom\":1}", e });
    defer a.free(lost);
    try testing.expect(std.mem.startsWith(u8, lost, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, lost, "out_of_memory") == null);
    try testing.expect(std.mem.indexOf(u8, lost, "\r\nRetry-After: 1\r\n") == null);

    // Busy LoRA set_loras answers 503 out_of_memory (untyped 503 when GPU is lost); other errors stay 400.
    const LoraHook = struct {
        var code: abi.Verdict.Code = .busy;
        fn set(_: *anyopaque, _: abi.Span(abi.Lora)) callconv(.c) abi.Verdict {
            return abi.Verdict.refuse(code, "lora failure");
        }
    };
    var lt = Fake.table(.image, false);
    lt.set_loras = LoraHook.set;
    const le = try fakeEngine(&tmp, &lt);
    defer le.deinit();

    // Still under gpuContextLost from above -> untyped 503.
    LoraHook.code = .busy;
    const lora_lost = try capture(a, imageRoute, .{ a, "{\"lora_path\":\"/tmp/a.safetensors\"}", le });
    defer a.free(lora_lost);
    try testing.expect(std.mem.startsWith(u8, lora_lost, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, lora_lost, "out_of_memory") == null);
    try testing.expect(std.mem.indexOf(u8, lora_lost, "\r\nRetry-After: 1\r\n") == null);

    mlx.resetGpuContextLostForTest();
    const lora_busy = try capture(a, imageRoute, .{ a, "{\"lora_path\":\"/tmp/a.safetensors\"}", le });
    defer a.free(lora_busy);
    try testing.expect(std.mem.startsWith(u8, lora_busy, "HTTP/1.1 503 "));
    try testing.expect(std.mem.indexOf(u8, lora_busy, "\"type\":\"out_of_memory\"") != null);
    try testing.expect(std.mem.indexOf(u8, lora_busy, "\r\nRetry-After: 1\r\n") != null);

    LoraHook.code = .unsupported;
    const lora_bad = try capture(a, imageRoute, .{ a, "{\"lora_path\":\"/tmp/a.safetensors\"}", le });
    defer a.free(lora_bad);
    try testing.expect(std.mem.startsWith(u8, lora_bad, "HTTP/1.1 400 "));
    try testing.expect(std.mem.indexOf(u8, lora_bad, "out_of_memory") == null);
}

fn proxiedImageRoute(conn: *Conn, a: std.mem.Allocator, body: []const u8, e: *Engine) !void {
    conn.forwarded = true;
    return imageRoute(conn, a, body, e);
}

test "plugin arm: 'lora_path' is refused for a client behind a same-host proxy" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const t = Fake.table(.image, false);
    const e = try fakeEngine(&tmp, &t);
    defer e.deinit();
    const reply = try capture(a, proxiedImageRoute, .{ a, "{\"lora_path\":\"/tmp/a.safetensors\"}", e });
    defer a.free(reply);
    try testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 403 "));
}

// Uploads past what the model takes are counted, so its own refusal names them, and never decoded.
test "plugin arm: reference images past the pack's count arrive empty" {
    const a = testing.allocator;
    const body = "{\"image\":\"aGk=\",\"ref_images\":[\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\",\"aGk=\"]}";
    var inputs: std.ArrayList([]u8) = .empty;
    defer {
        for (inputs.items) |b| a.free(b);
        inputs.deinit(a);
    }
    try collectInputs(a, body, .image, 0, &inputs);
    try testing.expectEqual(@as(usize, 21), inputs.items.len);
    for (inputs.items[0..16]) |b| try testing.expectEqualStrings("hi", b);
    for (inputs.items[16..]) |b| try testing.expectEqual(@as(usize, 0), b.len);
}

test "speech frame limits survive later chunks and never change buffered samples" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const table = Fake.table(.audio, false);
    const e = try fakeEngine(&tmp, &table);
    defer e.deinit();
    e.caps.routes.speech = true;
    const wav = try wav_mod.encodePcm16Mono(a, &.{ 0, 0.5 }, 24000);
    defer a.free(wav);
    Fake.result = wav;
    defer Fake.result = "";
    for ([_][]const u8{ "{\"cap_hit\":true}", "{\"cap_hit\":true,\"response_format\":\"pcm\"}" }, 0..) |body, i| {
        const got = try capture(a, audioRoute, .{ a, body, e });
        defer a.free(got);
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, got, "\r\nX-Audio-Truncated: true\r\n"));
        try testing.expect(std.mem.endsWith(u8, got, if (i == 0) wav else wav[44..]));
    }
    const sse_bytes = try capture(a, audioRoute, .{ a, "{\"cap_hit\":true,\"stream\":true}", e });
    defer a.free(sse_bytes);
    try testing.expect(std.mem.indexOf(u8, sse_bytes, "\"type\":\"complete\",\"format\":\"wav\",\"truncated\":true,") != null);
    try testing.expect(std.mem.indexOf(u8, sse_bytes, "audio_truncated") == null);
    const next = try capture(a, audioRoute, .{ a, "{}", e });
    defer a.free(next);
    try testing.expect(std.mem.indexOf(u8, next, "X-Audio-Truncated") == null);
}
