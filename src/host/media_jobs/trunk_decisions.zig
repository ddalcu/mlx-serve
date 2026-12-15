//! Decision requests a chat model answers on its own trunk (`mlx.Facts.decisions`). The connection thread parses and
//! tokenizes a request and decodes its images (`prepare`, its refusals answered there); on the inference thread the
//! requests merged into one pass score in groups that share a prefix, one engine call each, and every request is
//! answered on its own.

const std = @import("std");
const env = @import("../../env.zig");
const log = @import("../../sdk/util/log.zig");
const mrope = @import("../../sdk/vision/mrope.zig");
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const contract = @import("../api/decisions.zig");
const chat_mod = @import("../chat/chat.zig");
const mlx_engine = @import("../engines/mlx.zig");
const gen = @import("gen.zig");
const prepare_mod = @import("../media/prepare.zig");
const decode_mod = @import("../media/decode.zig");
const request_media = @import("../media/request_media.zig");
const pieceKey = @import("../media/encode.zig").pieceKey;
const requests = @import("../gpu_thread/requests.zig");
const Conn = @import("../http/conn.zig").Conn;
const LoadedModel = @import("../registry/registry.zig").LoadedModel;

/// How long the inference thread waits for more decision requests to join a pass (`MLX_SERVE_DECISION_BATCH_WINDOW_US`).
pub fn batchWindowUs() u32 {
    return env.int(.MLX_SERVE_DECISION_BATCH_WINDOW_US, u32, 3000);
}

/// The working set a text pass bills to admission.
const PEAK_BYTES: u64 = 256 << 20;

pub const Job = struct {
    allocator: std.mem.Allocator,
    conn: *Conn,
    lm: *LoadedModel,
    req: contract.Request,
    labels: contract.Labels = undefined,
    /// The header and state every prompt of the request begins with, the images between them.
    prefix: []const u32 = &.{},
    /// Each prompt past the prefix, question by question, in request order then reversed (`Request.orders`).
    suffixes: [][]const u32 = &.{},
    /// The prefix's images in order (each `pixels` owned), their encoder inputs and cache keys.
    images: []chat_mod.ImageData = &.{},
    vision_items: []requests.VisionItem = &.{},
    vision_keys: []u64 = &.{},
    /// Names the prefix's images (0: a text prefix); the prefix's M-RoPE table `[3 × prefix.len]` and decode delta.
    media_hash: u64 = 0,
    mrope_pos: []i32 = &.{},
    mrope_delta: i32 = 0,
    /// Each question's option probabilities (views of `flat`), filled by the pass.
    flat: []f64 = &.{},
    probs: [][]const f64 = &.{},
    cached: u64 = 0,
    failed: ?anyerror = null,

    pub fn deinit(self: *Job) void {
        const a = self.allocator;
        for (self.suffixes) |s| a.free(s);
        a.free(self.suffixes);
        a.free(self.prefix);
        for (self.images) |im| a.free(im.pixels);
        a.free(self.images);
        a.free(self.vision_items);
        a.free(self.vision_keys);
        a.free(self.mrope_pos);
        a.free(self.probs);
        a.free(self.flat);
        self.req.deinit();
    }

    /// What its pass bills to admission (`GenRequest.peak_bytes`): a text pass's working set, plus each image's
    /// pixel values, the tower's input on the GPU.
    pub fn peakBytes(self: *const Job) u64 {
        var n = PEAK_BYTES;
        for (self.images) |im| n += im.pixels.len;
        return n;
    }

    /// The tokens the request's prompts hold, its shared prefix counted once.
    fn inputTokens(self: *const Job) u64 {
        var n: u64 = self.prefix.len;
        for (self.suffixes) |s| n += s.len;
        return n;
    }

    /// The prefix's images as the engine reads them; null for a text prefix.
    fn vision(self: *const Job) ?mlx_engine.DecisionVision {
        if (self.media_hash == 0) return null;
        return .{ .items = self.vision_items, .item_keys = self.vision_keys, .mrope_pos = self.mrope_pos, .mrope_delta = self.mrope_delta, .media_hash = self.media_hash };
    }
};

/// The job for a decision body and a form's image files (`extra_images`, laid out after the body's own `images`, so
/// the transcript's `[image N]` count them right), or null once a refusal was sent (a malformed body, an image that
/// does not decode, a prompt past the context).
pub fn prepare(a: std.mem.Allocator, conn: *Conn, lm: *LoadedModel, body: []const u8, route: contract.Route, extra_images: []const []const u8, ctx_limit: usize) !?Job {
    const req = switch (try contract.parse(a, body, route)) {
        .ok => |r| r,
        .bad => |b| {
            try gen.sendTypedError(conn, b.status, "invalid_request_error", b.message());
            return null;
        },
    };
    var job: Job = .{ .allocator = a, .conn = conn, .lm = lm, .req = req };
    build(&job, if (route == .predict) 422 else 400, extra_images, ctx_limit) catch |e| {
        job.deinit();
        return if (e == error.Responded) null else e;
    };
    return job;
}

fn build(job: *Job, status: u16, extra_images: []const []const u8, ctx_limit: usize) !void {
    const a = job.allocator;
    const req = &job.req;
    const tok = job.lm.tokenizer orelse return respond(job.conn, 500, null, "this model has no tokenizer");
    const max_options = req.maxOptions();
    job.labels = contract.Labels.resolve(tok, a, max_options) catch |e| switch (e) {
        error.LabelNotOneToken => return respond(job.conn, 500, null, "this model's tokenizer spells an option letter in more than one token"),
        else => return e,
    };
    if (max_options > job.labels.count)
        return refuse(job.conn, status, "this model's tokenizer spells one-token codes for at most {d} options per choice; a question has {d}", .{ job.labels.count, max_options });
    const n_img = req.images.len + extra_images.len;
    if (n_img > contract.MAX_IMAGES) return refuse(job.conn, status, "a request takes at most {d} images, got {d}", .{ contract.MAX_IMAGES, n_img });
    if (n_img > 0) {
        try buildVisionPrefix(job, tok, status, extra_images, ctx_limit);
    } else {
        const prefix_text = try contract.renderPrefix(a, req.header(), req.state);
        defer a.free(prefix_text);
        job.prefix = try tok.encode(a, prefix_text);
    }
    job.suffixes = try a.alloc([]const u32, req.weight());
    @memset(job.suffixes, &.{});
    const orders = req.orders();
    for (req.questions, 0..) |*q, qi| for (0..orders) |o| {
        const text = try contract.renderSuffix(a, q, o == 1, &job.labels);
        defer a.free(text);
        const ids = try tok.encode(a, text);
        job.suffixes[qi * orders + o] = ids;
        if (job.prefix.len + ids.len > ctx_limit)
            return refuse(job.conn, status, "the prompt for question {d} is {d} tokens, past the model's {d}-token context (token budget)", .{ qi, job.prefix.len + ids.len, ctx_limit });
    };
    var options: usize = 0;
    for (req.questions) |q| options += q.options.len;
    job.flat = try a.alloc(f64, options);
    job.probs = try a.alloc([]const f64, req.questions.len);
    var off: usize = 0;
    for (req.questions, job.probs) |q, *p| {
        p.* = job.flat[off..][0..q.options.len];
        off += q.options.len;
    }
}

/// The prefix with images: the header, each image as `vision_start, image × its rows, vision_end`, then a newline
/// and the state; the images decoded here and the prefix's M-RoPE table built over it.
fn buildVisionPrefix(job: *Job, tok: *const Tokenizer, status: u16, extra_images: []const []const u8, ctx_limit: usize) !void {
    const a = job.allocator;
    const req = &job.req;
    const cfg = job.lm.config.?;
    if (!mlx_engine.facts(job.lm).images or !cfg.qwen_vision or cfg.image_token_id == 0 or cfg.vision_start_token_id == 0 or cfg.vision_end_token_id == 0)
        return refuse(job.conn, status, "this model has no vision encoder loaded", .{});
    const n = req.images.len + extra_images.len;
    const vp = prepare_mod.visionPreprocFromConfig(cfg);
    var images: std.ArrayList(chat_mod.ImageData) = .empty;
    errdefer {
        for (images.items) |im| a.free(im.pixels);
        images.deinit(a);
    }
    try images.ensureTotalCapacityPrecise(a, n);
    for (0..n) |i| {
        const decoded = if (i < req.images.len) try decodeText(a, req.images[i], vp) else decode_mod.decodeImageToPixels(a, extra_images[i - req.images.len], vp);
        // Numbered from 1, as the transcript's `[image N]`.
        const im = decoded orelse
            return refuse(job.conn, status, "image {d} could not be decoded: send a PNG, JPEG, WebP, GIF or BMP as base64 or a data:image/...;base64, URL", .{i + 1});
        if (im.grid_h == 0 or im.grid_w == 0) {
            a.free(im.pixels);
            return refuse(job.conn, status, "image {d} decoded to no patch grid", .{i + 1});
        }
        images.appendAssumeCapacity(im);
    }
    job.images = try images.toOwnedSlice(a);
    job.vision_items = try a.alloc(requests.VisionItem, n);
    job.vision_keys = try a.alloc(u64, n);
    for (job.images, job.vision_items, job.vision_keys) |im, *item, *key| {
        item.* = .{ .image = .{ .pixels = im.pixels, .width = im.width, .height = im.height, .grid_h = im.grid_h, .grid_w = im.grid_w } };
        key.* = pieceKey(item.*);
    }
    job.media_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(job.vision_keys)) | 1;

    const header_ids = try tok.encode(a, req.header());
    defer a.free(header_ids);
    const state_ids: []const u32 = if (req.state.len == 0) &.{} else blk: {
        const text = try std.mem.concat(a, u8, &.{ "\n", req.state });
        defer a.free(text);
        break :blk try tok.encode(a, text);
    };
    defer a.free(state_ids);
    // The splice fills every media placeholder with an image row, and the M-RoPE table reads the vision markers.
    for ([_]u32{ cfg.image_token_id, cfg.video_token_id, cfg.audio_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id }) |id| {
        if (id != 0 and std.mem.indexOfScalar(u32, state_ids, id) != null)
            return refuse(job.conn, status, "the state holds a vision or media placeholder token, which only an image may carry", .{});
    }
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    try ids.appendSlice(a, header_ids);
    for (job.images) |im| {
        try ids.append(a, cfg.vision_start_token_id);
        try ids.appendNTimes(a, cfg.image_token_id, (im.grid_h * im.grid_w) / (cfg.qv_merge * cfg.qv_merge));
        try ids.append(a, cfg.vision_end_token_id);
    }
    try ids.appendSlice(a, state_ids);
    job.prefix = try ids.toOwnedSlice(a);
    if (job.prefix.len > ctx_limit)
        return refuse(job.conn, status, "the state and its images are {d} tokens, past the model's {d}-token context (token budget)", .{ job.prefix.len, ctx_limit });

    var grids: [contract.MAX_IMAGES]mrope.ImageGrid = undefined;
    for (job.images, grids[0..n]) |im, *g| g.* = .{ .t = 1, .h = im.grid_h, .w = im.grid_w };
    var ri = try mrope.getRopeIndex(a, job.prefix, grids[0..n], &.{}, cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id, cfg.qv_merge);
    defer ri.deinit();
    const total = job.prefix.len;
    job.mrope_pos = try a.alloc(i32, 3 * total);
    for (ri.pos, 0..) |axis, k| @memcpy(job.mrope_pos[k * total ..][0..total], axis);
    job.mrope_delta = ri.delta;
}

/// A body image: a `data:` URL, else plain base64; null when it does not decode.
fn decodeText(a: std.mem.Allocator, s: []const u8, vp: chat_mod.VisionPreproc) !?chat_mod.ImageData {
    if (std.mem.startsWith(u8, s, "data:")) return request_media.parseImageUrlContent(a, s, vp);
    const dec = std.base64.standard.Decoder;
    const bytes = try a.alloc(u8, dec.calcSizeForSlice(s) catch return null);
    defer a.free(bytes);
    dec.decode(bytes, s) catch return null;
    return decode_mod.decodeImageToPixels(a, bytes, vp);
}

fn refuse(conn: *Conn, status: u16, comptime fmt: []const u8, args: anytype) error{Responded} {
    const r = contract.Refusal.of(status, fmt, args);
    return respond(conn, status, "invalid_request_error", r.message());
}

fn respond(conn: *Conn, status: u16, err_type: ?[]const u8, msg: []const u8) error{Responded} {
    gen.sendTypedError(conn, status, err_type, msg) catch {};
    return error.Responded;
}

/// One request's pass (`GenRequest.run`).
pub fn run(ctx: *anyopaque) void {
    runMany(&.{ctx});
}

/// The requests merged into one pass (`GenRequest.merge.run_many`): a request with several questions or with images
/// scores from its own prefix's snapshot; text single-question requests score together, from the prefix they all
/// share when it is long enough to keep.
pub fn runMany(ctxs: []const *anyopaque) void {
    var live: [requests.MAX_MERGED_WEIGHT]*Job = undefined;
    var n: usize = 0;
    for (ctxs) |c| {
        const job: *Job = @ptrCast(@alignCast(c));
        // A request whose client left while it waited is not scored.
        if (job.conn.peerClosed()) continue;
        live[n] = job;
        n += 1;
    }
    if (n == 0) return;
    const io = live[0].conn.io;
    const t0 = std.Io.Timestamp.now(io, .boot);
    var pooled: [requests.MAX_MERGED_WEIGHT]*Job = undefined;
    var np: usize = 0;
    var prompts: usize = 0;
    for (live[0..n]) |job| {
        prompts += job.suffixes.len;
        // Images splice only into a prefix prefilled alone (`forwardAlone`), never into a pooled row.
        if (job.req.questions.len > 1 or job.media_hash != 0) {
            const v = job.vision();
            score(&.{job}, job.prefix, job.suffixes, if (v) |*x| x else null);
        } else {
            pooled[np] = job;
            np += 1;
        }
    }
    if (np > 0) scorePooled(pooled[0..np]);
    for (live[0..n]) |job| send(job);
    const ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;
    log.info("[decision] trunk: {d} request(s), {d} prompt(s) in {d:.1} ms\n", .{ n, prompts, ms });
}

/// Single-question requests as one group: their whole prompts, from the prefix they share when two or more
/// requests share at least `MIN_SHARED_PREFIX` tokens (kept), else from any kept prefix they begin with.
fn scorePooled(jobs: []const *Job) void {
    const a = std.heap.c_allocator;
    var count: usize = 0;
    for (jobs) |j| count += j.suffixes.len;
    const full = a.alloc([]const u32, count) catch return failAll(jobs, error.OutOfMemory);
    defer a.free(full);
    var made: usize = 0;
    defer for (full[0..made]) |f| a.free(f);
    for (jobs) |j| for (j.suffixes) |s| {
        full[made] = std.mem.concat(a, u32, &.{ j.prefix, s }) catch return failAll(jobs, error.OutOfMemory);
        made += 1;
    };
    const shared = if (jobs.len >= 2) contract.commonPrefix(full) else 0;
    if (shared < contract.MIN_SHARED_PREFIX) return score(jobs, &.{}, full, null);
    const tails = a.alloc([]const u32, count) catch return failAll(jobs, error.OutOfMemory);
    defer a.free(tails);
    for (full, tails) |f, *t| t.* = f[shared..];
    score(jobs, full[0][0..shared], tails, null);
}

/// One engine call over `jobs`' prompts (`prefix ++ suffixes[i]`, in job and prompt order), each question's
/// probabilities read off its prompts' rows; `vision` carries the prefix's images.
fn score(jobs: []const *Job, prefix: []const u32, suffixes: []const []const u32, vision: ?*const mlx_engine.DecisionVision) void {
    const a = std.heap.c_allocator;
    // The codes come from the job with the most options: only it has resolved that many.
    var m: usize = 2;
    var src = jobs[0];
    for (jobs) |j| for (j.req.questions) |q| if (q.options.len > m) {
        m = q.options.len;
        src = j;
    };
    var cand_buf: [2 * contract.MAX_OPTIONS]u32 = undefined;
    const cand = src.labels.candidates(m, &cand_buf);
    const k = cand.len;
    const out = a.alloc(f32, suffixes.len * k) catch return failAll(jobs, error.OutOfMemory);
    defer a.free(out);
    const cached = mlx_engine.decisionScore(jobs[0].lm, prefix, suffixes, cand, out, vision) catch |e| return failAll(jobs, e);
    for (0..suffixes.len) |r| src.labels.maskUnspaced(m, out[r * k ..][0..k]);
    var row: usize = 0;
    for (jobs) |job| {
        job.cached = @min(cached, job.inputTokens());
        const orders = job.req.orders();
        var off: usize = 0;
        for (job.req.questions) |q| {
            var rows: [2][]const f32 = undefined;
            for (rows[0..orders], 0..) |*r, o| r.* = out[(row + o) * k ..][0..k];
            contract.questionProbs(rows[0..orders], m, q.options.len, job.req.temperature, job.flat[off..][0..q.options.len]);
            off += q.options.len;
            row += orders;
        }
    }
}

fn failAll(jobs: []const *Job, e: anyerror) void {
    log.warn("[decision] trunk pass failed: {s}\n", .{@errorName(e)});
    for (jobs) |j| j.failed = e;
}

fn send(job: *Job) void {
    const a = job.allocator;
    if (job.failed) |e| {
        const status = gen.jobFailureStatus(e);
        var buf: [160]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "the decision pass failed: {s}", .{@errorName(e)}) catch "the decision pass failed";
        gen.sendTypedError(job.conn, status, if (status == 503) "out_of_memory" else null, msg) catch {};
        return;
    }
    var rnd: [12]u8 = undefined;
    job.conn.io.random(&rnd);
    var id_buf: [32]u8 = undefined;
    const hex = std.fmt.bytesToHex(rnd, .lower);
    const id = std.fmt.bufPrint(&id_buf, "dec_{s}", .{&hex}) catch unreachable;
    const body = contract.formatResponse(a, &job.req, job.probs, job.lm.id, id, .{ .input_tokens = job.inputTokens(), .cached_tokens = job.cached }) catch |e| {
        gen.sendTypedError(job.conn, gen.jobFailureStatus(e), null, "the decision answer could not be written") catch {};
        return;
    };
    defer a.free(body);
    gen.sendBytesJson(job.conn, a, body) catch |e| log.warn("[decision] response not sent: {s}\n", .{@errorName(e)});
}
