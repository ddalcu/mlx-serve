//! Vision and embedding work items, encoded on the inference thread.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const generate_mod = @import("generate.zig");
const model_mod = @import("../../sdk/config/model.zig");
const vision_mod = @import("vision_encoder.zig");
const radio_vision = @import("../../plugins/nemotron_h/radio_vision.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const plugin_media = @import("plugin/media.zig");
const abi = @import("../../abi/plugin.zig");
const model_registry_mod = @import("../../host/registry/registry.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const embed_pooling = @import("embed/pooling.zig");
const embed_device = @import("../../sdk/blocks/embed_device.zig");
const VisionEncoder = vision_mod.VisionEncoder;

const Scheduler = @import("scheduler.zig").Scheduler;

pub const VisionImagePixels = @import("../../host/gpu_thread/requests.zig").VisionImagePixels;
pub const VisionVideoPixels = @import("../../host/gpu_thread/requests.zig").VisionVideoPixels;
pub const VisionItem = @import("../../host/gpu_thread/requests.zig").VisionItem;
pub const VisionEncodeRequest = @import("../../host/gpu_thread/requests.zig").VisionEncodeRequest;
pub const EmbedRequest = @import("../../host/gpu_thread/requests.zig").EmbedRequest;

/// Phase A4: encode one or more images on the inference thread. Mirrors the
/// existing `processVisionImages` shape but writes the result into a request
/// struct + signals done, so the conn thread (blocked in `encodeVision`)
/// gets the output. On error, sets `req.error_name` and still signals done.
/// Plan 05 Phase D: routes the encode through `req.model.vision_encoder`,
/// not the scheduler's borrowed-view singleton — each LoadedModel has its
/// own vision encoder when applicable.
pub fn runVisionEncode(sch: *Scheduler, req: *VisionEncodeRequest) void {
    const vision_enc = req.model.vision_encoder orelse {
        finishVisionRequest(sch, req, "VisionEncoderNotLoaded");
        return;
    };
    if (req.items.len == 0) {
        finishVisionRequest(sch, req, "EmptyImages");
        return;
    }

    var emb_parts = std.ArrayList(mlx.mlx_array).empty;
    defer emb_parts.deinit(req.allocator);
    var cached: usize = 0;
    const epoch = vision_enc.emb_cache.beginRequest();
    for (req.items, req.item_keys, 0..) |item, key, i| {
        var emb: mlx.mlx_array = undefined;
        var hit = vision_enc.emb_cache.get(key);
        // A plugin's cached rows expand only beside the run kept for them.
        if (hit != null and vision_enc.plugin_media != null and vision_enc.plugin_media.?.run(key) == null) {
            _ = mlx.mlx_array_free(hit.?);
            hit = null;
        }
        if (hit) |h| {
            emb = h;
            cached += 1;
        } else {
            emb = encodePiece(req, vision_enc, item, key) catch |err| {
                for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
                finishVisionRequest(sch, req, @errorName(err));
                return;
            };
            vision_enc.emb_cache.put(vision_enc.allocator, key, emb, vision_mod.EmbeddingCache.CAP_BYTES, epoch);
        }
        req.item_tokens[i] = @intCast(mlx.getShape(emb)[1]);
        if (vision_enc.plugin_media) |*pm| keepRun(req, pm, key, i) catch |err| {
            _ = mlx.mlx_array_free(emb);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, @errorName(err));
            return;
        };
        emb_parts.append(req.allocator, emb) catch |err| {
            _ = mlx.mlx_array_free(emb);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, @errorName(err));
            return;
        };
    }
    if (cached > 0) log.info("  [vision-cache] {d}/{d} encoder pieces reused\n", .{ cached, req.items.len });
    var combined: mlx.mlx_array = undefined;
    if (emb_parts.items.len == 1) {
        combined = emb_parts.items[0];
        emb_parts.items[0] = mlx.mlx_array_new(); // sentinel so the free below is a no-op
    } else {
        const cat_vec = mlx.mlx_vector_array_new_data(emb_parts.items.ptr, emb_parts.items.len);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        combined = mlx.mlx_array_new();
        if (mlx.mlx_concatenate_axis(&combined, cat_vec, 1, vision_enc.s) != 0) {
            _ = mlx.mlx_array_free(combined);
            for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);
            finishVisionRequest(sch, req, "ConcatenateFailed");
            return;
        }
    }
    for (emb_parts.items) |e| _ = mlx.mlx_array_free(e);

    applyRadioVideoEvs(req, vision_enc, &combined) catch |err| {
        _ = mlx.mlx_array_free(combined);
        finishVisionRequest(sch, req, @errorName(err));
        return;
    };

    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.result = combined;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Drop RADIO video rows that EVS rejects, and record the keep-mask so the
/// prompt can delete the same `<image>` positions. Runs on the inference
/// thread. The encoder cache keeps the unpruned rows; this replaces `combined`.
fn applyRadioVideoEvs(req: *VisionEncodeRequest, vision_enc: *VisionEncoder, combined: *mlx.mlx_array) !void {
    const rv = if (vision_enc.radio) |*r| r else return;
    var videos: usize = 0;
    for (req.items) |item| videos += @intFromBool(item == .video);
    if (videos == 0) return;

    const rate: f64 = if (req.model.config) |c| c.video_pruning_rate else model_mod.RADIO_VIDEO_PRUNING_RATE_DEFAULT;
    const keeps = try req.allocator.alloc(?[]bool, req.items.len);
    errdefer req.allocator.free(keeps);
    @memset(keeps, null);
    var masks_live = true;
    errdefer if (masks_live) {
        for (keeps) |m| if (m) |s| req.allocator.free(s);
    };

    var any_drop = false;
    var offset: usize = 0;
    var kept_total: usize = 0;
    for (req.items, req.item_tokens, keeps) |item, *ntok, *slot| {
        const full = ntok.*;
        if (item == .video) {
            const g = radio_vision.videoGeometry(item.video.grid_t, item.video.grid_h, item.video.grid_w) orelse return error.InvalidVisionInput;
            const expect: usize = @as(usize, g.groups) * g.spatial;
            if (full != expect) return error.InvalidVisionInput;
            const mask = try rv.videoKeepMask(req.allocator, combined.*, offset, g.groups, g.spatial, rate);
            var kept: usize = 0;
            for (mask) |b| kept += @intFromBool(b);
            if (kept != full) any_drop = true;
            ntok.* = kept;
            slot.* = mask;
            log.info("  RADIO video EVS: {d} frames, {d} tubelets x {d} tokens, kept {d}\n", .{ g.frames, g.groups, g.spatial, kept });
            kept_total += kept;
        } else kept_total += full;
        offset += full;
    }

    if (any_drop) {
        if (kept_total == 0) return error.InvalidVisionInput;
        const indices = try req.allocator.alloc(i32, kept_total);
        defer req.allocator.free(indices);
        var row: i32 = 0;
        var dst: usize = 0;
        for (req.item_tokens, keeps) |ntok, slot| {
            if (slot) |mask| {
                for (mask) |keep| {
                    if (keep) {
                        indices[dst] = row;
                        dst += 1;
                    }
                    row += 1;
                }
            } else {
                var i: usize = 0;
                while (i < ntok) : (i += 1) {
                    indices[dst] = row;
                    dst += 1;
                    row += 1;
                }
            }
        }
        if (dst != kept_total) return error.InvalidVisionInput;
        const ishape = [_]c_int{@intCast(indices.len)};
        const ix = mlx.mlx_array_new_data(indices.ptr, &ishape, 1, .int32);
        defer _ = mlx.mlx_array_free(ix);
        var taken = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_axis(&taken, combined.*, ix, 1, rv.s));
        _ = mlx.mlx_array_free(combined.*);
        combined.* = taken;
    }

    req.item_keep = keeps;
    masks_live = false;
}

/// One piece's rows: the plugin's towers where it declares them, else the encoder's own.
fn encodePiece(req: *VisionEncodeRequest, vision_enc: *VisionEncoder, item: VisionItem, key: u64) !mlx.mlx_array {
    if (vision_enc.plugin_media) |*pm| return pm.encode(pluginInput(item), key, qwen_vision.ENGINE_MAX_PIXELS, req.model.tokenizer);
    return encodeVisionItem(req, vision_enc, item);
}

/// The plugin's decoded input for one piece: RGB8 frames (an image is one) or 16 kHz f32 samples.
fn pluginInput(item: VisionItem) abi.MediaInput {
    return switch (item) {
        .image => |img| blk: {
            // RGB8, then the RGBA8 of an image with transparency (`decodeImageToPixels`, `.plugin_rgb`).
            const n = @as(usize, img.width) * img.height * 3;
            const has_alpha = img.pixels.len == n / 3 * 7;
            break :blk .{ .kind = .image, .rgb = .of(img.pixels[0..if (has_alpha) n else img.pixels.len]), .rgba = if (has_alpha) .of(img.pixels[n..]) else .{}, .width = img.width, .height = img.height, .frames = 1 };
        },
        .video => |v| .{ .kind = .video, .rgb = .of(v.pixels), .width = v.grid_w, .height = v.grid_h, .frames = v.grid_t, .fps = v.fps },
        .audio => |pcm| .{ .kind = .audio, .samples = .of(@as([*]const f32, @ptrCast(@alignCast(pcm.ptr)))[0 .. pcm.len / 4]), .sample_rate = 16000 },
    };
}

/// Copies item `i`'s run into the request (`item_runs`, the caller's to free).
fn keepRun(req: *VisionEncodeRequest, pm: *const plugin_media.PluginMedia, key: u64, i: usize) !void {
    if (i >= req.item_runs.len) return error.MediaPlaceholderMismatch;
    req.item_runs[i] = try req.allocator.dupe(u32, pm.run(key) orelse return error.MediaPlaceholderMismatch);
}

/// `[1, n, hidden]` soft tokens for one item.
fn encodeVisionItem(req: *VisionEncodeRequest, vision_enc: anytype, item: VisionItem) !mlx.mlx_array {
    switch (item) {
        .image => |img| {
            if (img.grid_h > 0) {
                // Patch-grid ViT: pixels hold pixel_values [N, feat]; the tower
                // produces [1, N/merge², out_hidden].
                const n: usize = @as(usize, img.grid_h) * img.grid_w;
                const feat: usize = (img.pixels.len / 4) / n;
                const shape = [_]c_int{ @intCast(n), @intCast(feat) };
                const pixel_arr = mlx.mlx_array_new_data(img.pixels.ptr, &shape, 2, .float32);
                defer _ = mlx.mlx_array_free(pixel_arr);
                return vision_enc.forwardPatches(pixel_arr, img.grid_h, img.grid_w);
            }
            const shape = [_]c_int{ 1, 3, @intCast(img.height), @intCast(img.width) };
            const pixel_arr = mlx.mlx_array_new_data(img.pixels.ptr, &shape, 4, .float32);
            defer _ = mlx.mlx_array_free(pixel_arr);
            return vision_enc.forward(pixel_arr);
        },
        .video => |vid| {
            if (vision_enc.radio != null) {
                // RADIO stores raw CHW frames. grid_h/grid_w are the shared pixel size.
                if (vid.grid_t == 0 or vid.grid_h == 0 or vid.grid_w == 0) return error.InvalidVisionInput;
                const bytes: usize = @as(usize, vid.grid_t) * 3 * vid.grid_h * vid.grid_w * 4;
                if (vid.pixels.len != bytes) return error.InvalidVisionInput;
                const shape = [_]c_int{ @intCast(vid.grid_t), 3, @intCast(vid.grid_h), @intCast(vid.grid_w) };
                const pixel_arr = mlx.mlx_array_new_data(vid.pixels.ptr, &shape, 4, .float32);
                defer _ = mlx.mlx_array_free(pixel_arr);
                return vision_enc.forwardRadioVideo(pixel_arr);
            }
            const n: usize = @as(usize, vid.grid_t) * vid.grid_h * vid.grid_w;
            const feat: usize = (vid.pixels.len / 4) / n;
            const shape = [_]c_int{ @intCast(n), @intCast(feat) };
            const pixel_arr = mlx.mlx_array_new_data(vid.pixels.ptr, &shape, 2, .float32);
            defer _ = mlx.mlx_array_free(pixel_arr);
            return vision_enc.forwardVideoPatches(pixel_arr, vid.grid_t, vid.grid_h, vid.grid_w);
        },
        .audio => |clip| {
            if (vision_enc.qwen_audio) |*qa| return qa.forward(clip);
            const cfg = req.model.config orelse return error.NoConfig;
            const spt: usize = if (cfg.audio_samples_per_token > 0) cfg.audio_samples_per_token else 640;
            const n_frames = (clip.len / 4 + spt - 1) / spt;
            if (n_frames == 0) return error.EmptyAudio;
            const buf = try req.allocator.alloc(f32, n_frames * spt);
            defer req.allocator.free(buf); // mlx_array_new_data copies
            @memset(buf, 0);
            @memcpy(std.mem.sliceAsBytes(buf)[0..clip.len], clip);
            const shape = [_]c_int{ 1, @intCast(n_frames), @intCast(spt) };
            const frames_arr = mlx.mlx_array_new_data(buf.ptr, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(frames_arr);
            return vision_enc.forwardAudio(frames_arr);
        },
    }
}

fn finishVisionRequest(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

/// Service one embedding request on the inference thread. Runs the batched
/// forward pass via `generate.computeEmbeddingsBatch(xfm, ...)`, which resets
/// the global xfm.cache before every sub-batch, and wakes the conn thread.
pub fn runEmbedRequest(sch: *Scheduler, req: *EmbedRequest) void {
    runEmbedRequestWith(sch.io, req, null, deviceOf(req.model), modelForward);
}

const LoadedModel = @FieldType(EmbedRequest, "model");

/// Where an embedding attempt's latch scope is on (`LatchScope`): the measured GPU, as its forward's plan decides from
/// the same stream, which the scope settles first.
const Device = struct { on: bool, settle: embed_pooling.LatchScope.Settle = .none };

fn deviceOf(model: LoadedModel) Device {
    const s = model.transformer.?.s;
    return .{ .on = embed_device.measured(s), .settle = .{ .stream = s } };
}

/// The forward an embedding attempt runs: rows for `seqs` (and the one prompt's media rows), owned by the allocator.
const EmbedForward = fn (std.mem.Allocator, LoadedModel, []const []const u32, ?mlx.mlx_array) anyerror![][]f32;

fn modelForward(a: std.mem.Allocator, model: LoadedModel, seqs: []const []const u32, vision: ?mlx.mlx_array) anyerror![][]f32 {
    return generate_mod.computeEmbeddingsBatchWith(a, model.transformer.?, seqs, vision);
}

/// `runEmbedRequest`, its wait counted from `since` when set (a failed shared forward's start, for a request run
/// again alone). On the measured GPU (`LatchScope`) an MLX error it latches is its own and fails it even after its
/// rows were read, and one latched before it is held aside while it runs and put back; elsewhere the latch is main's.
fn runEmbedRequestWith(io: std.Io, req: *EmbedRequest, since: ?io_util.Stopwatch, dev: Device, comptime forward: EmbedForward) void {
    // The wait includes the scope's settle on the measured GPU; the forward time starts after it.
    const waited = io_util.Stopwatch.init(io);
    const scope = embed_pooling.LatchScope.begin(dev.on, dev.settle);
    defer _ = scope.end(null);
    // Held in a local: the request lives on the waiting thread's stack and is gone once `done` is observed.
    const vision = req.vision_embeddings;
    defer if (vision) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const sw = io_util.Stopwatch.init(io);
    const results = forward(req.allocator, req.model, req.token_seqs, vision) catch |err| {
        finishEmbedRequest(io, req, @errorName(err));
        return;
    };
    if (scope.latched()) {
        freeRows(req.allocator, results);
        finishEmbedRequest(io, req, mlx.peekErrorName() orelse "MlxFailure");
        return;
    }
    const fwd = sw.read();
    deliverEmbedRows(io, req, results, fwd, if (since) |w| w.read() else if (dev.on) waited.read() else fwd);
}

fn deliverEmbedRows(io: std.Io, req: *EmbedRequest, results: [][]f32, forward_ns: u64, elapsed_ns: u64) void {
    req.done_mu.lockUncancelable(io);
    defer req.done_mu.unlock(io);
    req.forward_ns = forward_ns;
    req.elapsed_ns = elapsed_ns;
    req.results = results;
    req.done = true;
    req.done_cond.broadcast(io);
}

fn freeRows(a: std.mem.Allocator, rows: [][]f32) void {
    for (rows) |r| a.free(r);
    a.free(rows);
}

/// The most queued embedding requests one drain pass takes (and may merge).
pub const EMBED_DRAIN_MAX: usize = 16;

/// The padded rows (texts x longest text) one drain pass takes, each shared forward's budget: 32,768, measured on GB10.
pub const EMBED_PASS_ROWS: usize = embed_pooling.EMBED_TOKEN_BUDGET;

/// A drain pass prices each request by the plan its forward will use.
pub const PassItem = struct {
    model: usize,
    alone: bool,
    max_items: usize,
    seqs: []const []const u32,
    mode: embed_pooling.Plan.Mode = .shared,
};

/// How many of `items` (queue order) one drain pass takes: the first always, then each next one while the forwards
/// the pass runs stay within `budget` padded rows, at most `EMBED_DRAIN_MAX`. Priced as `runEmbedRequests` runs
/// them: one text list per model, a media request alone, each cut at its model's texts per forward. Chat waits for
/// one budget of embedding work per turn, or one request's when that alone is larger.
pub fn passTake(items: []const PassItem, budget: usize) usize {
    var n: usize = 1;
    while (n < items.len and n < EMBED_DRAIN_MAX) : (n += 1) {
        const cost = passCost(items[0 .. n + 1], budget) catch return n;
        if (cost > budget) break;
    }
    return @min(n, items.len);
}

/// The padded rows of `items`' forwards, grouped as `runEmbedRequests` groups them.
fn passCost(items: []const PassItem, budget: usize) !usize {
    const a = std.heap.c_allocator;
    var taken: [EMBED_DRAIN_MAX]bool = @splat(false);
    var lens: std.ArrayList(u32) = .empty;
    defer lens.deinit(a);
    var rows: usize = 0;
    for (items, 0..) |lead, i| {
        if (taken[i]) continue;
        lens.clearRetainingCapacity();
        for (items[i..], i..) |it, j| {
            if (taken[j] or it.model != lead.model) continue;
            if (it.alone and j != i) continue;
            for (it.seqs) |q| try lens.append(a, @intCast(q.len));
            taken[j] = true;
            if (lead.alone) break;
        }
        rows += embed_pooling.paddedRows(lens.items, budget, lead.max_items);
    }
    return rows;
}

/// `passTake` over queued requests (at most `EMBED_DRAIN_MAX`), each priced by its model.
pub fn embedPassTake(queue: []const *EmbedRequest, budget: usize) usize {
    var items: [EMBED_DRAIN_MAX]PassItem = undefined;
    const n = @min(queue.len, EMBED_DRAIN_MAX);
    for (queue[0..n], items[0..n]) |r, *it| {
        const plan: embed_pooling.Plan = if (r.model.transformer) |x| embed_pooling.planFor(embed_device.measured(x.s), &x.config) else .{};
        it.* = .{
            .model = @intFromPtr(r.model),
            .alone = r.vision_embeddings != null,
            .max_items = plan.max_items,
            .seqs = r.token_seqs,
            .mode = plan.mode,
        };
    }
    return drainTake(items[0..n], budget);
}

/// A measured pass stops at a change of plan. Encoders keep the four-request drain limit.
pub fn drainTake(items: []const PassItem, budget: usize) usize {
    if (items.len == 0) return 0;
    const mode = items[0].mode;
    if (mode == .local) return mainPassTake(items.len);
    var n: usize = 1;
    while (n < items.len and items[n].mode == mode) n += 1;
    if (mode == .shared) return passTake(items[0..n], budget);

    // Price each encoder request in input order, using the same cuts as the forward.
    // `budget` is both the forward's cut and the pass total: the caller passes
    // `EMBED_PASS_ROWS`, which is `EMBED_TOKEN_BUDGET`, the forward's own limit.
    var rows: usize = 0;
    const take = mainPassTake(n);
    for (items[0..take], 0..) |it, i| {
        var start: usize = 0;
        while (start < it.seqs.len) {
            const batch = embed_pooling.subBatch(it.seqs, start, it.max_items, budget);
            rows += batch.rows;
            if (rows > budget) return @max(i, 1);
            start = batch.end;
        }
    }
    return take;
}

/// The requests main's drain pass takes from the queue's front (off the measured GPU): up to `MAIN_DRAIN`.
pub fn mainPassTake(queued: usize) usize {
    return @min(queued, MAIN_DRAIN);
}

/// Main's drain pass: up to 4 requests, each served alone.
pub const MAIN_DRAIN: usize = 4;

/// Only text requests on the shared plan can be combined into one length-sorted list per model.
pub fn runEmbedRequests(sch: *Scheduler, reqs: []const *EmbedRequest) void {
    std.debug.assert(reqs.len <= EMBED_DRAIN_MAX);
    if (!embed_device.defaultMeasured()) {
        for (reqs) |req| runEmbedRequest(sch, req);
        return;
    }
    var taken: [EMBED_DRAIN_MAX]bool = @splat(false);
    for (reqs, 0..) |lead, i| {
        if (taken[i]) continue;
        const dev = deviceOf(lead.model);
        const plan = embed_pooling.planFor(dev.on, &lead.model.transformer.?.config);
        if (lead.vision_embeddings != null or plan.mode != .shared) {
            runEmbedRequestWith(sch.io, lead, null, dev, modelForward);
            continue;
        }
        var group: [EMBED_DRAIN_MAX]*EmbedRequest = undefined;
        var n: usize = 0;
        for (reqs[i..], i..) |r, j| {
            if (taken[j] or r.model != lead.model or r.vision_embeddings != null) continue;
            group[n] = r;
            n += 1;
            taken[j] = true;
        }
        if (n > 1) runEmbedGroupWith(sch.io, group[0..n], dev, modelForward) else runEmbedRequestWith(sch.io, lead, null, dev, modelForward);
    }
}

/// `group`'s texts in shared forwards, each request's rows copied into its own allocator.
fn runEmbedGroupWith(io: std.Io, group: []const *EmbedRequest, dev: Device, comptime forward: EmbedForward) void {
    const a = std.heap.c_allocator;
    var total: usize = 0;
    for (group) |req| total += req.token_seqs.len;
    const seqs = a.alloc([]const u32, total) catch {
        for (group) |req| finishEmbedRequest(io, req, "OutOfMemory");
        return;
    };
    defer a.free(seqs);
    var off: usize = 0;
    for (group) |req| {
        @memcpy(seqs[off .. off + req.token_seqs.len], req.token_seqs);
        off += req.token_seqs.len;
    }
    log.debug("[embed] {d} requests, {d} texts in shared forwards\n", .{ group.len, total });
    const sw = io_util.Stopwatch.init(io);
    const scope = embed_pooling.LatchScope.begin(dev.on, dev.settle);
    // The forward's own time, after the scope's settle (which counts in the wait only).
    const fsw = io_util.Stopwatch.init(io);
    const rows = forward(a, group[0].model, seqs, null) catch |err| {
        runAlone(io, group, sw, scope, dev, @errorName(err), forward);
        return;
    };
    if (scope.latched()) {
        freeRows(a, rows);
        runAlone(io, group, sw, scope, dev, mlx.peekErrorName() orelse "MlxFailure", forward);
        return;
    }
    defer _ = scope.end(null);
    defer freeRows(a, rows);
    // Each request waited the whole time; its compute is the token share, so the metrics' tokens per second stay right.
    const group_ns = fsw.read();
    const waited_ns = sw.read();
    var group_tokens: u64 = 0;
    for (seqs) |q| group_tokens += q.len;
    off = 0;
    for (group) |req| {
        var mine_tokens: u64 = 0;
        for (req.token_seqs) |q| mine_tokens += q.len;
        const share: u64 = if (group_tokens == 0) 0 else @intCast(@as(u128, group_ns) * mine_tokens / group_tokens);
        const mine = rows[off .. off + req.token_seqs.len];
        off += mine.len;
        const out = copyRows(req.allocator, mine) catch |err| {
            finishEmbedRequest(io, req, @errorName(err));
            continue;
        };
        deliverEmbedRows(io, req, out, share, waited_ns);
    }
}

/// After a failed shared forward each request runs again alone, so one request's failure (an input too long for
/// memory) stays its own. The failed attempt's cleanup and its latched error end inside its own scope.
fn runAlone(io: std.Io, group: []const *EmbedRequest, sw: io_util.Stopwatch, scope: embed_pooling.LatchScope, dev: Device, why: []const u8, comptime forward: EmbedForward) void {
    log.warn("[embed] shared forward failed ({s}); running its {d} requests alone\n", .{ why, group.len });
    _ = mlx.mlx_clear_cache();
    _ = scope.end(null);
    for (group) |req| runEmbedRequestWith(io, req, sw, dev, forward);
}

fn copyRows(allocator: std.mem.Allocator, rows: []const []f32) ![][]f32 {
    const out = try allocator.alloc([]f32, rows.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |r| allocator.free(r);
        allocator.free(out);
    }
    for (rows, out) |src, *dst| {
        dst.* = try allocator.dupe(f32, src);
        done += 1;
    }
    return out;
}

fn finishEmbedRequest(io: std.Io, req: *EmbedRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(io);
    defer req.done_mu.unlock(io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    req.done = true;
    req.done_cond.broadcast(io);
}

test "mainPassTake: off the measured GPU a pass drains up to four requests" {
    const testing = std.testing;
    try testing.expectEqual(MAIN_DRAIN, mainPassTake(6));
    try testing.expectEqual(@as(usize, 2), mainPassTake(2));
}

test "encoder batching: admission prices separate forwards of at most 64 texts" {
    if (!embed_device.defaultMeasured()) return error.SkipZigTest;
    const testing = std.testing;
    var xfm: @import("transformer.zig").Transformer = undefined;
    xfm.s = mlx.gpuStream();
    xfm.config = .{ .is_encoder_only = true };
    var model: model_registry_mod.LoadedModel = undefined;
    model.transformer = &xfm;
    var texts: [65][]const u32 = @splat(&.{ 2, 1 });
    texts[0] = &.{ 2, 3, 4, 1 };
    var first: EmbedRequest = .{ .model = &model, .token_seqs = &texts, .allocator = testing.allocator };
    var next: EmbedRequest = .{ .model = &model, .token_seqs = &.{&.{ 2, 5, 1 }}, .allocator = testing.allocator };
    // 64 x 4 + 1 x 2 for the first request, then 1 x 3 for its neighbour.
    try testing.expectEqual(2, embedPassTake(&.{ &first, &next }, 261));
    try testing.expectEqual(1, embedPassTake(&.{ &first, &next }, 260));
    std.mem.swap([]const u32, &texts[0], &texts[64]);
    try testing.expectEqual(2, embedPassTake(&.{ &first, &next }, 64 * 2 + 4 + 3));
}

test "passTake: an embedding drain pass prices the forwards it runs and stays within the budget, at least one request" {
    const testing = std.testing;
    const long: [20_000]u32 = @splat(0);
    const short: [100]u32 = @splat(0);
    const long_seqs = [_][]const u32{&long};
    const short_seqs = [_][]const u32{&short};
    const B = embed_pooling.EMBED_MAX_BATCH;
    var items: [EMBED_DRAIN_MAX + 2]PassItem = @splat(.{ .model = 1, .alone = false, .max_items = B, .seqs = &short_seqs });
    try testing.expectEqual(EMBED_DRAIN_MAX, passTake(&items, 32_768));
    // Two long ones are a pass of one; a short one then a long one fit together.
    items[1].seqs = &long_seqs;
    items[2].seqs = &long_seqs;
    try testing.expectEqual(@as(usize, 1), passTake(items[1..], 32_768));
    try testing.expectEqual(@as(usize, 2), passTake(&items, 32_768));
    // Padded rows: one 4,096-token text and 224 texts of 128 pad to 8 x 4,096 + 217 x 128 together.
    const t4k: [4096]u32 = @splat(0);
    const t128: [128]u32 = @splat(0);
    const one_long = [_][]const u32{&t4k};
    const many_short: [224][]const u32 = @splat(&t128);
    items[0].seqs = &one_long;
    items[1].seqs = &many_short;
    try testing.expectEqual(@as(usize, 1), passTake(&items, 32_768));
    // Two models run apart: texts of 384 and 128 tokens each pad to 2 x 384 per model, 1,536 rows past 1,024.
    const t384: [384]u32 = @splat(0);
    const mixed = [_][]const u32{ &t384, &t128 };
    const two = [_]PassItem{ .{ .model = 1, .alone = false, .max_items = B, .seqs = &mixed }, .{ .model = 2, .alone = false, .max_items = B, .seqs = &mixed } };
    try testing.expectEqual(@as(usize, 1), passTake(&two, 1024));
    // One model, the same texts: one list sorted together, 2 x 384 + 2 x 128 = 1,024 rows.
    const one = [_]PassItem{ two[0], .{ .model = 1, .alone = false, .max_items = B, .seqs = &mixed } };
    try testing.expectEqual(@as(usize, 2), passTake(&one, 1024));
    // A media request runs alone, and a model batching one text per forward pays every text whole.
    const media = [_]PassItem{ two[0], .{ .model = 1, .alone = true, .max_items = B, .seqs = &mixed } };
    try testing.expectEqual(@as(usize, 1), passTake(&media, 1024));
    const solo = [_]PassItem{ .{ .model = 1, .alone = false, .max_items = 1, .seqs = &short_seqs }, .{ .model = 1, .alone = false, .max_items = 1, .seqs = &mixed } };
    try testing.expectEqual(@as(usize, 2), passTake(&solo, 624)); // 100 + 384 + 128; batched they would pad to 3 x 384
    try testing.expectEqual(@as(usize, 1), passTake(&solo, 611));
    try testing.expectEqual(@as(usize, 1), passTake(items[0..1], 1));
}

test "runEmbedGroup: a failed or error-latching shared forward runs each request alone on a clean latch; rows read under a new MLX error are not answered; a media job's error latched before runs past them untouched; off the measured GPU the latch is main's" {
    const testing = std.testing;
    const Fake = struct {
        var calls: usize = 0;
        var shared: usize = 0;
        /// The shared forward returns rows (100 + length) with an error latched, rather than failing.
        var shared_rows = false;
        /// A request run alone found an MLX error latched as it started.
        var dirty_entry = false;
        fn latch() void {
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            const one = mlx.mlx_array_new_float(1.0);
            defer _ = mlx.mlx_array_free(one);
            var out = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(out);
            _ = mlx.mlx_reshape(&out, one, &[_]c_int{ 2, 3 }, 2, s); // one element into six: MLX latches an error
        }
        fn rows(a: std.mem.Allocator, seqs: []const []const u32, base: f32) ![][]f32 {
            const out = try a.alloc([]f32, seqs.len);
            for (out, seqs) |*r, q| {
                r.* = try a.alloc(f32, 1);
                r.*[0] = base + @as(f32, @floatFromInt(q.len));
            }
            return out;
        }
        // Several texts: the shared forward. One text of 3 tokens: its rows are read, then an error latches.
        fn forward(a: std.mem.Allocator, _: LoadedModel, seqs: []const []const u32, _: ?mlx.mlx_array) anyerror![][]f32 {
            calls += 1;
            if (seqs.len > 1) {
                shared += 1;
                latch();
                if (!shared_rows) return error.OutOfMemory;
                return rows(a, seqs, 100);
            }
            if (mlx.errorPending()) dirty_entry = true;
            if (seqs[0].len == 3) latch();
            return rows(a, seqs, 0);
        }
    };
    mlx.dropLatchedErrorUnless(false);
    Fake.latch();
    if (!mlx.errorPending()) return error.SkipZigTest; // no latching handler in this process
    mlx.dropLatchedErrorUnless(false);
    const model: LoadedModel = @ptrFromInt(@alignOf(@typeInfo(LoadedModel).pointer.child)); // never read by the fake
    const t1 = [_]u32{0};
    const t2 = [_]u32{ 0, 0 };
    const t3 = [_]u32{ 0, 0, 0 };
    for ([_]bool{ false, true }) |shared_rows| {
        Fake.shared_rows = shared_rows;
        Fake.shared = 0;
        Fake.dirty_entry = false;
        var reqs = [_]EmbedRequest{
            .{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator },
            .{ .model = model, .token_seqs = &.{&t2}, .allocator = testing.allocator },
        };
        runEmbedGroupWith(testing.io, &.{ &reqs[0], &reqs[1] }, .{ .on = true }, Fake.forward);
        try testing.expectEqual(@as(usize, 1), Fake.shared);
        try testing.expect(!Fake.dirty_entry and !mlx.errorPending());
        // Each request holds its own run's row (its length), never the shared forward's (100 + length).
        for (&reqs, 1..) |*r, n| {
            try testing.expect(r.done and r.error_name == null);
            try testing.expectEqual(@as(f32, @floatFromInt(n)), r.results.?[0][0]);
            freeRows(testing.allocator, r.results.?);
        }
    }
    var late = EmbedRequest{ .model = model, .token_seqs = &.{&t3}, .allocator = testing.allocator };
    runEmbedRequestWith(testing.io, &late, null, .{ .on = true }, Fake.forward);
    try testing.expect(late.done and late.results == null);
    try testing.expectEqualStrings("MlxFailure", late.error_name.?);
    testing.allocator.free(late.error_name.?);
    try testing.expect(!mlx.errorPending());
    // A media job's error, latched before the attempts (its step failed, then it yielded to chat): solo and grouped
    // attempts run as if it were not there, an attempt's own error still fails it by its own name, and the job's
    // check then finds its error exactly as latched.
    const job_error = "[METAL] Command buffer execution failed: Insufficient Memory (the media job's step)";
    const job_had = mlx.errorPending();
    mlx.latchErrorForTest(job_error);
    defer mlx.dropLatchedErrorUnless(false);
    var solo = EmbedRequest{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator };
    runEmbedRequestWith(testing.io, &solo, null, .{ .on = true }, Fake.forward);
    try testing.expect(solo.done and solo.error_name == null);
    try testing.expectEqual(@as(f32, 1), solo.results.?[0][0]);
    freeRows(testing.allocator, solo.results.?);
    Fake.shared_rows = true;
    Fake.dirty_entry = false;
    var pair = [_]EmbedRequest{
        .{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator },
        .{ .model = model, .token_seqs = &.{&t2}, .allocator = testing.allocator },
    };
    runEmbedGroupWith(testing.io, &.{ &pair[0], &pair[1] }, .{ .on = true }, Fake.forward);
    try testing.expect(!Fake.dirty_entry);
    for (&pair, 1..) |*r, n| {
        try testing.expect(r.done and r.error_name == null);
        try testing.expectEqual(@as(f32, @floatFromInt(n)), r.results.?[0][0]);
        freeRows(testing.allocator, r.results.?);
    }
    var own = EmbedRequest{ .model = model, .token_seqs = &.{&t3}, .allocator = testing.allocator };
    runEmbedRequestWith(testing.io, &own, null, .{ .on = true }, Fake.forward);
    try testing.expectEqualStrings("MlxFailure", own.error_name.?);
    testing.allocator.free(own.error_name.?);
    try testing.expect(!job_had and mlx.errorPending());
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings(job_error, mlx.takeError(&buf).?);
    // Off the measured GPU, main's behaviour: with the job's error pending, a request's rows are delivered, its own
    // error (3 tokens) included, and the latch is neither taken nor dropped: the job's error is still the one latched.
    mlx.latchErrorForTest(job_error);
    var off = [_]EmbedRequest{
        .{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator },
        .{ .model = model, .token_seqs = &.{&t3}, .allocator = testing.allocator },
    };
    for (&off, [_]f32{ 1, 3 }) |*r, want| {
        runEmbedRequestWith(testing.io, r, null, .{ .on = false }, Fake.forward);
        try testing.expect(r.done and r.error_name == null);
        try testing.expectEqual(want, r.results.?[0][0]);
        freeRows(testing.allocator, r.results.?);
    }
    try testing.expectEqualStrings(job_error, mlx.takeError(&buf).?);
}

test "drainTake: encoder and off-device requests end a shared pass and drain at most four requests" {
    const testing = std.testing;
    const short: [100]u32 = @splat(0);
    const seqs = [_][]const u32{&short};
    const B = embed_pooling.EMBED_MAX_BATCH;
    var items: [EMBED_DRAIN_MAX]PassItem = @splat(.{ .model = 1, .alone = false, .max_items = B, .seqs = &seqs });
    try testing.expectEqual(EMBED_DRAIN_MAX, drainTake(&items, 32_768));
    items[3].mode = .local;
    try testing.expectEqual(@as(usize, 3), drainTake(&items, 32_768));
    try testing.expectEqual(MAIN_DRAIN, drainTake(items[3..], 32_768));
    try testing.expectEqual(@as(usize, 0), drainTake(items[0..0], 32_768));
    for (items[3..]) |*it| it.mode = .encoder;
    try testing.expectEqual(@as(usize, 3), drainTake(&items, 32_768));
    try testing.expectEqual(MAIN_DRAIN, drainTake(items[3..], 32_768));
}

test "runEmbedRequestWith and runEmbedGroupWith: on the measured GPU the settle counts in the wait, not the forward time" {
    const testing = std.testing;
    const pause_ns = 5 * std.time.ns_per_ms;
    const Fake = struct {
        fn forward(a: std.mem.Allocator, _: LoadedModel, seqs: []const []const u32, _: ?mlx.mlx_array) anyerror![][]f32 {
            const out = try a.alloc([]f32, seqs.len);
            for (out) |*r| {
                r.* = try a.alloc(f32, 1);
                r.*[0] = 1;
            }
            return out;
        }
        // A settle that takes at least `pause_ns`, on the test's own clock.
        fn wait() void {
            const sw = io_util.Stopwatch.init(testing.io);
            while (sw.read() < pause_ns) {}
        }
    };
    const model: LoadedModel = @ptrFromInt(@alignOf(@typeInfo(LoadedModel).pointer.child)); // never read by the fake
    const t1 = [_]u32{0};
    const dev: Device = .{ .on = true, .settle = .{ .wait = Fake.wait } };
    var solo = EmbedRequest{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator };
    runEmbedRequestWith(testing.io, &solo, null, dev, Fake.forward);
    try testing.expect(solo.done and solo.error_name == null);
    try testing.expect(solo.elapsed_ns >= solo.forward_ns + pause_ns);
    freeRows(testing.allocator, solo.results.?);
    // A group: each request waited the group's settle and its whole forward; their forward shares sum to that forward.
    var reqs = [_]EmbedRequest{
        .{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator },
        .{ .model = model, .token_seqs = &.{&t1}, .allocator = testing.allocator },
    };
    runEmbedGroupWith(testing.io, &.{ &reqs[0], &reqs[1] }, dev, Fake.forward);
    const group_forward = reqs[0].forward_ns + reqs[1].forward_ns;
    for (&reqs) |*r| {
        try testing.expect(r.done and r.error_name == null);
        try testing.expect(r.elapsed_ns >= group_forward + pause_ns);
        freeRows(testing.allocator, r.results.?);
    }
}

// Bar: a transparent image's RGBA, carried behind its RGB, reaches the plugin as `rgba`; an opaque one as RGB only.
test "pluginInput: an image's RGBA behind its RGB reaches the plugin as rgba" {
    var both: [2 * 3 * 7]u8 = undefined;
    for (&both, 0..) |*b, i| b.* = @intCast(i);
    const in = pluginInput(.{ .image = .{ .pixels = &both, .width = 2, .height = 3 } });
    try std.testing.expectEqualSlices(u8, both[0 .. 2 * 3 * 3], in.rgb.slice());
    try std.testing.expectEqualSlices(u8, both[2 * 3 * 3 ..], in.rgba.slice());
    const plain = pluginInput(.{ .image = .{ .pixels = both[0 .. 2 * 3 * 3], .width = 2, .height = 3 } });
    try std.testing.expectEqual(@as(usize, 2 * 3 * 3), plain.rgb.len);
    try std.testing.expectEqual(@as(usize, 0), plain.rgba.len);
}
