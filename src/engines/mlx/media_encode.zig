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
const VisionEncoder = vision_mod.VisionEncoder;

const Scheduler = @import("scheduler.zig").Scheduler;

pub const VisionImagePixels = @import("../../host/gpu_thread/requests.zig").VisionImagePixels;
pub const VisionVideoPixels = @import("../../host/gpu_thread/requests.zig").VisionVideoPixels;
pub const VisionItem = @import("../../host/gpu_thread/requests.zig").VisionItem;
pub const VisionEncodeRequest = @import("../../host/gpu_thread/requests.zig").VisionEncodeRequest;
pub const EmbedRequest = @import("../../host/gpu_thread/requests.zig").EmbedRequest;

/// Move up to `batch.len` requests off `queue`, oldest first; returns how many. Caller holds `queue_mu`.
pub fn takeOldestLocked(comptime T: type, queue: *std.ArrayList(*T), batch: []*T) usize {
    var n: usize = 0;
    while (n < batch.len and queue.items.len > 0) : (n += 1) batch[n] = queue.orderedRemove(0);
    return n;
}

/// Phase A4: encode one or more images on the inference thread. Mirrors the
/// existing `processVisionImages` shape but writes the result into a request
/// struct + signals done, so the conn thread (blocked in `encodeVision`)
/// gets the output. On error, sets `req.error_name` and still signals done.
/// Plan 05 Phase D: routes the encode through `req.model.vision_encoder`,
/// not the scheduler's borrowed-view singleton — each LoadedModel has its
/// own vision encoder when applicable.
pub fn runVisionEncode(sch: *Scheduler, req: *VisionEncodeRequest) void {
    // A failure answers through `req`: its latched MLX error must not fail the next chat step.
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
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
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error); // as `runVisionEncode`
    const xfm_ptr = req.model.transformer.?;
    // Held in a local: the request lives on the waiting thread's stack and is gone once `done` is observed.
    const vision = req.vision_embeddings;
    defer if (vision) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const sw = io_util.Stopwatch.init(sch.io);
    const results = generate_mod.computeEmbeddingsBatchWith(req.allocator, xfm_ptr, req.token_seqs, vision) catch |err| {
        finishEmbedRequest(sch, req, @errorName(err));
        return;
    };
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.forward_ns = sw.read();
    req.results = results;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

fn finishEmbedRequest(sch: *Scheduler, req: *EmbedRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

test "a failed embedding or vision encode drops the MLX error it latched" {
    const testing = std.testing;
    const a = testing.allocator;
    const transformer_mod = @import("transformer.zig");
    const oom = "[metal::malloc] Unable to allocate 8589934592 bytes.";
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var xfm: transformer_mod.Transformer = undefined;
    xfm.config = .{ .model_type = "bert", .num_hidden_layers = 0 };
    xfm.plugin = null;
    xfm.cache = try transformer_mod.KVCache.init(a, 0);
    defer xfm.cache.deinit();
    xfm.ssm_entries = null;
    xfm.moe_seq_offset = 0;
    xfm.s = s;
    var enc: VisionEncoder = undefined;
    enc.s = s;
    enc.emb_cache = .{};
    enc.plugin_media = null;
    enc.qwen_audio = null;
    var unified: std.meta.Child(@TypeOf(enc.unified)) = undefined;
    unified.ea_w = mlx.mlx_array_new();
    enc.unified = unified;
    var cfg: model_mod.ModelConfig = .{ .model_type = "gemma4" };
    var lm: model_registry_mod.LoadedModel = undefined;
    lm.transformer = &xfm;
    lm.vision_encoder = &enc;
    lm.config = &cfg;
    var sch: Scheduler = undefined;
    sch.io = testing.io;
    try testing.expect(!mlx.errorPending());

    var embed: EmbedRequest = .{ .model = &lm, .token_seqs = &.{ &.{1}, &.{ 2, 3 } }, .allocator = a };
    mlx.armLatchingFaultWithForTest(1, oom);
    runEmbedRequest(&sch, &embed);
    defer if (embed.error_name) |n| a.free(n);
    try testing.expect(mlx.latchingFaultFiredForTest() and embed.error_name != null);
    try testing.expect(!mlx.errorPending());

    var tokens = [_]usize{0};
    const pcm: [640]u8 align(4) = @splat(0);
    var encode: VisionEncodeRequest = .{ .model = &lm, .items = &.{.{ .audio = &pcm }}, .item_keys = &.{7}, .item_tokens = &tokens, .allocator = a };
    mlx.armLatchingFaultWithForTest(1, oom);
    runVisionEncode(&sch, &encode);
    defer if (encode.error_name) |n| a.free(n);
    try testing.expect(mlx.latchingFaultFiredForTest() and encode.error_name != null);
    try testing.expect(!mlx.errorPending());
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
