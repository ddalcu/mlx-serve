//! image decode, budgets; decodeVideoUrlContent; appendVideoUrlContent + tests

const std = @import("std");
const chat_mod = @import("../chat/chat.zig");
const model_mod = @import("../../sdk/config/model.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const muse_vision = @import("../../plugins/muse_glimmer/vision.zig");
const lfm2_vision = @import("../../plugins/lfm2/vision.zig");
const glm_vision = @import("../../plugins/glm5_next/vision.zig");
const dsv41_vision = @import("../../plugins/deepseek_v41/vision.zig");
const radio_vision = @import("../../plugins/nemotron_h/radio_vision.zig");
const log = @import("../../sdk/util/log.zig");
const stb = @import("stb");
const webp = @import("webp");
const testing = std.testing;

const visionPreprocFromConfig = @import("prepare.zig").visionPreprocFromConfig;
const videoPreprocFromConfig = @import("prepare.zig").videoPreprocFromConfig;
const logVisionPixelClamp = @import("prepare.zig").logVisionPixelClamp;
const RequestMedia = @import("request_media.zig").RequestMedia;
const MediaBudget = @import("request_media.zig").MediaBudget;
const decodeRadioVideo = @import("../../plugins/nemotron_h/media.zig").decodeRadioVideo;
const solidPngUrl = @import("request_media.zig").solidPngUrl;
const appendImageUrlContent = @import("request_media.zig").appendImageUrlContent;
const eg2ProcessorConfig = @import("prepare.zig").eg2ProcessorConfig;

/// Resize `src` onto a `canvas_h` x `canvas_w` normalized CHW buffer, owned by
/// the caller. One resample serves every tile cut from it.
/// The resample filter belongs to the ARCH's reference processor, not to the
/// resampler it shares: muse smart-resizes with Lanczos, LFM2-VL with PIL
/// BILINEAR (`Lfm2VlImageProcessor` uses it at all three sites — tile canvas,
/// thumbnail, single view), Qwen with bicubic. Reusing a neighbouring tower's
/// filter is silent: the geometry and token counts still match, the pixels do
/// not (bicubic loses 3 of 144 ScreenSpot-v2 items on
/// LFM2.5-VL and never wins one).
pub fn resampleFilterFor(vp: chat_mod.VisionPreproc) qwen_vision.Filter {
    return switch (vp.mode) {
        .muse => .lanczos,
        .lfm2 => .bilinear,
        else => .bicubic,
    };
}

/// A decoded source image as packed RGB8, owned by `allocator`. One owner and
/// one free path — stb and WebP buffers are copied out and released here, so
/// callers that need the pixels for more than one pass (LFM2-VL's tiles) do not
/// juggle three different deallocators.
pub const DecodedRgb = struct {
    rgb: []u8,
    w: u32,
    h: u32,
    /// The image as decoded, RGBA8 with straight alpha, when it has transparency; empty when opaque.
    rgba: []u8 = &.{},

    pub fn deinit(self: DecodedRgb, allocator: std.mem.Allocator) void {
        allocator.free(self.rgb);
        if (self.rgba.len > 0) allocator.free(self.rgba);
    }
};

pub fn decodeRgbOwned(allocator: std.mem.Allocator, encoded: []const u8, composite_alpha: bool) ?DecodedRgb {
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    // stb first (JPEG/PNG/GIF first frame/BMP), then WebP, both as RGBA so transparency is read one way.
    if (stb.stbi_load_from_memory(encoded.ptr, @intCast(encoded.len), &w, &h, &channels, 4)) |rgba| {
        defer stb.stbi_image_free(rgba);
        return fromRgba(allocator, rgba[0 .. @as(usize, @intCast(w)) * @as(usize, @intCast(h)) * 4], @intCast(w), @intCast(h), composite_alpha);
    }
    const decoded = webp.decodeRgbaAlloc(allocator, encoded) catch return null;
    defer allocator.free(decoded.rgba);
    return fromRgba(allocator, decoded.rgba, decoded.width, decoded.height, composite_alpha);
}

const media_lanes = 16;

/// Exact u16 `/ 255` by shift-add for `x` in `[0, 65025]`, covering the
/// composite numerator `a * c + (255 - a) * 255 <= 255 * 255`.
inline fn div255(x: u16) u16 {
    return (x + 1 + (x >> 8)) >> 8;
}

inline fn div255v(x: @Vector(media_lanes, u16)) @Vector(media_lanes, u16) {
    const one: @Vector(media_lanes, u16) = @splat(1);
    const eight: @Vector(media_lanes, u4) = @splat(8);
    return (x + one + (x >> eight)) >> eight;
}

// Deinterleave masks over one 64-byte block of 16 RGBA pixels.
const rgba_r: [media_lanes]i32 = .{ 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60 };
const rgba_g: [media_lanes]i32 = .{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
const rgba_b: [media_lanes]i32 = .{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
const rgba_a: [media_lanes]i32 = .{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63 };

const rgba_rg: [2 * media_lanes]i32 = blk: {
    var m: [2 * media_lanes]i32 = undefined;
    for (0..media_lanes) |i| {
        m[2 * i] = @intCast(i);
        m[2 * i + 1] = ~@as(i32, @intCast(i));
    }
    break :blk m;
};

const rgba_out: [3 * media_lanes]i32 = blk: {
    var m: [3 * media_lanes]i32 = undefined;
    for (0..media_lanes) |i| {
        m[3 * i] = @intCast(2 * i);
        m[3 * i + 1] = @intCast(2 * i + 1);
        m[3 * i + 2] = ~@as(i32, @intCast(i));
    }
    break :blk m;
};

const rgba_drop_a: [3 * media_lanes]i32 = blk: {
    var m: [3 * media_lanes]i32 = undefined;
    for (0..media_lanes) |i| {
        m[3 * i] = @intCast(4 * i);
        m[3 * i + 1] = @intCast(4 * i + 1);
        m[3 * i + 2] = @intCast(4 * i + 2);
    }
    break :blk m;
};

/// Convert `total_px` RGBA8 pixels into packed RGB8 (composited onto white when
/// `composite_alpha` is true, or alpha-dropped otherwise) and return whether
/// every pixel had alpha == 255.
fn rgbaToRgb(rgb: []u8, rgba: []const u8, total_px: usize, composite_alpha: bool) bool {
    const V16u8 = @Vector(media_lanes, u8);
    const V16u16 = @Vector(media_lanes, u16);
    const V32u8 = @Vector(2 * media_lanes, u8);
    const V48u8 = @Vector(3 * media_lanes, u8);
    var alpha_and: V16u8 = @splat(255);
    var i: usize = 0;
    if (composite_alpha) {
        const c255: V16u16 = @splat(255);
        while (i + media_lanes <= total_px) : (i += media_lanes) {
            const block: @Vector(4 * media_lanes, u8) = rgba[i * 4 ..][0 .. 4 * media_lanes].*;
            const r: V16u16 = @shuffle(u8, block, undefined, rgba_r);
            const g: V16u16 = @shuffle(u8, block, undefined, rgba_g);
            const b: V16u16 = @shuffle(u8, block, undefined, rgba_b);
            const a_u8: V16u8 = @shuffle(u8, block, undefined, rgba_a);
            alpha_and &= a_u8;
            const a: V16u16 = a_u8;
            const white = (c255 - a) * c255;
            const ro: V16u8 = @intCast(div255v(a * r + white));
            const go: V16u8 = @intCast(div255v(a * g + white));
            const bo: V16u8 = @intCast(div255v(a * b + white));
            const rg: V32u8 = @shuffle(u8, ro, go, rgba_rg);
            const out: V48u8 = @shuffle(u8, rg, bo, rgba_out);
            rgb[i * 3 ..][0 .. 3 * media_lanes].* = out;
        }
        var opaque_all = @reduce(.And, alpha_and) == 255;
        while (i < total_px) : (i += 1) {
            const a_byte = rgba[i * 4 + 3];
            opaque_all = opaque_all and a_byte == 255;
            const a: u16 = a_byte;
            const inv_a = 255 - a;
            rgb[i * 3 + 0] = @intCast(div255(a * @as(u16, rgba[i * 4 + 0]) + inv_a * 255));
            rgb[i * 3 + 1] = @intCast(div255(a * @as(u16, rgba[i * 4 + 1]) + inv_a * 255));
            rgb[i * 3 + 2] = @intCast(div255(a * @as(u16, rgba[i * 4 + 2]) + inv_a * 255));
        }
        return opaque_all;
    } else {
        while (i + media_lanes <= total_px) : (i += media_lanes) {
            const block: @Vector(4 * media_lanes, u8) = rgba[i * 4 ..][0 .. 4 * media_lanes].*;
            const a_u8: V16u8 = @shuffle(u8, block, undefined, rgba_a);
            alpha_and &= a_u8;
            const out: V48u8 = @shuffle(u8, block, undefined, rgba_drop_a);
            rgb[i * 3 ..][0 .. 3 * media_lanes].* = out;
        }
        var opaque_all = @reduce(.And, alpha_and) == 255;
        while (i < total_px) : (i += 1) {
            opaque_all = opaque_all and rgba[i * 4 + 3] == 255;
            rgb[i * 3 + 0] = rgba[i * 4 + 0];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        return opaque_all;
    }
}

/// RGB composited onto white (or alpha dropped), keeping the RGBA when any pixel is not opaque.
fn fromRgba(allocator: std.mem.Allocator, rgba: []const u8, w: u32, h: u32, composite_alpha: bool) ?DecodedRgb {
    const total_px = @as(usize, w) * h;
    const rgb = allocator.alloc(u8, total_px * 3) catch return null;
    const opaque_all = rgbaToRgb(rgb, rgba, total_px, composite_alpha);
    if (opaque_all) return .{ .rgb = rgb, .w = w, .h = h };
    const kept = allocator.dupe(u8, rgba) catch {
        allocator.free(rgb);
        return null;
    };
    return .{ .rgb = rgb, .w = w, .h = h, .rgba = kept };
}

pub fn decodeImageToPixels(allocator: std.mem.Allocator, encoded: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    const target: u32 = 768; // Gemma 4 default for square images

    const src = decodeRgbOwned(allocator, encoded, vp.composite_alpha) orelse return null;
    if (vp.mode == .plugin_rgb) {
        // An image with transparency carries its RGBA behind its RGB, one buffer: the plugin composites its own way.
        if (src.rgba.len == 0) return .{ .pixels = src.rgb, .width = src.w, .height = src.h };
        defer src.deinit(allocator);
        const both = allocator.alloc(u8, src.rgb.len + src.rgba.len) catch return null;
        @memcpy(both[0..src.rgb.len], src.rgb);
        @memcpy(both[src.rgb.len..], src.rgba);
        return .{ .pixels = both, .width = src.w, .height = src.h };
    }
    defer src.deinit(allocator);
    const px = src.rgb.ptr;
    const src_w: u32 = src.w;
    const src_h: u32 = src.h;

    if (vp.mode == .radio) {
        const img = radio_vision.prepareImage(allocator, src.rgb, src_h, src_w) catch return null;
        log.info("  Decoded {d}x{d} image → RADIO {d}x{d} float32 CHW ({d} tokens, PIL bicubic)\n", .{ src_w, src_h, img.w, img.h, img.tokens });
        return .{ .pixels = img.pixels, .width = img.w, .height = img.h };
    }

    if (vp.mode == .gemma_budget) {
        const img = qwen_vision.budgetPixels(allocator, src.rgb, src_h, src_w, vp.patch, vp.merge, vp.max_tokens) catch return null;
        log.info("  Decoded {d}x{d} image → {d}x{d} float32 CHW ({d} soft tokens)\n", .{ src_w, src_h, img.w, img.h, (img.h / vp.patch / vp.merge) * (img.w / vp.patch / vp.merge) });
        return .{ .pixels = img.pixels, .width = img.w, .height = img.h };
    }

    // MiniCPM-V images are several pieces: `appendImageUrlContent` makes them.
    if (vp.mode == .minicpm) return null;

    if (vp.mode == .dsv41) {
        const pv = dsv41_vision.preprocess(allocator, src.rgb, src_h, src_w, vp.patch, vp.merge, vp.max_tokens, vp.min_pixels, vp.max_wh_ratio) catch return null;
        log.info("  Decoded {d}x{d} image → deepseek grid {d}x{d} ({d} tokens, canvas {d}x{d})\n", .{ src_w, src_h, pv.grid_h, pv.grid_w, dsv41_vision.spanTokens((pv.grid_h + vp.merge - 1) / vp.merge, (pv.grid_w + vp.merge - 1) / vp.merge), pv.w, pv.h });
        return .{ .pixels = pv.bytes, .width = pv.w, .height = pv.h, .grid_h = pv.grid_h, .grid_w = pv.grid_w };
    }

    if (vp.mode == .glm) {
        const pv = glm_vision.preprocess(allocator, src.rgb, src_h, src_w, vp.patch, vp.tps, vp.merge, vp.min_tokens, vp.max_tokens) catch return null;
        log.info("  Decoded {d}x{d} image → glm grid {d}x{d} ({d} tokens, canvas {d}x{d})\n", .{ src_w, src_h, pv.grid_h, pv.grid_w, (pv.grid_h / vp.merge) * (pv.grid_w / vp.merge), pv.w, pv.h });
        return .{ .pixels = pv.bytes, .width = pv.w, .height = pv.h, .grid_h = pv.grid_h, .grid_w = pv.grid_w };
    }

    // Patch-grid towers: smart-resize to a multiple of patch·merge, normalize
    // (x/255−0.5)/0.5 (both processors use mean/std 0.5), then emit that
    // processor's pixel_values. `grid_h/grid_w` carry the full patch grid;
    // token count = (gh/merge)·(gw/merge). Qwen bounds the PIXEL area, muse the
    // merged-token count, and their patch orders differ — see muse_vision.zig.
    if (vp.mode != .gemma) {
        const factor = std.math.mul(u32, vp.patch, vp.merge) catch return null;
        if (factor == 0 or vp.tps == 0) return null;
        const bounds = qwen_vision.effectivePixelBounds(vp.min_pixels, vp.max_pixels);
        const min_pixels = bounds.min;
        const max_pixels = bounds.max;
        if (bounds.clamped and vp.mode == .qwen) logVisionPixelClamp(vp.max_pixels);
        const rs = switch (vp.mode) {
            .muse => muse_vision.smartResize(src_h, src_w, factor, if (vp.max_tokens > 0) vp.max_tokens else model_mod.MUSE_MAX_IMAGE_TOKENS),
            .lfm2 => lfm2_vision.smartResize(src_h, src_w, vp.patch, vp.merge, vp.min_tokens, vp.max_tokens),
            else => if (qwen_vision.tooThin(src_h, src_w)) return null else qwen_vision.smartResizeImage(src_h, src_w, factor, min_pixels, max_pixels),
        };
        const rh = rs.h;
        const rw = rs.w;
        const C: u32 = 3;
        const gh = rh / vp.patch;
        const gw = rw / vp.patch;
        const n: usize = @as(usize, gh) * gw;
        const feat: usize = @as(usize, C) * vp.tps * vp.patch * vp.patch;
        const plane: usize = @as(usize, rh) * rw;

        const chw = allocator.alloc(f32, @as(usize, C) * plane) catch return null;
        defer allocator.free(chw);
        const source_len: usize = @as(usize, src_h) * src_w * C;
        qwen_vision.resizeRgbNormalizedChw(
            allocator,
            chw,
            px[0..source_len],
            src_h,
            src_w,
            rh,
            rw,
            resampleFilterFor(vp),
        ) catch return null;

        const pv_bytes = allocator.alloc(u8, n * feat * 4) catch return null;
        const pv_f32 = @as([*]f32, @ptrCast(@alignCast(pv_bytes.ptr)))[0 .. n * feat];
        switch (vp.mode) {
            .muse => muse_vision.buildPixelValues(pv_f32, chw, C, rh, rw, vp.patch, vp.tps),
            .lfm2 => lfm2_vision.buildPixelValues(pv_f32, chw, C, rh, rw, vp.patch),
            else => qwen_vision.buildPixelValues(pv_f32, chw, C, rh, rw, vp.patch, vp.tps, vp.merge),
        }
        log.info("  Decoded {d}x{d} image → {s} grid {d}x{d} ({d} tokens, resized {d}x{d})\n", .{ src_w, src_h, @tagName(vp.mode), gh, gw, n / (@as(usize, vp.merge) * vp.merge), rw, rh });
        return .{ .pixels = pv_bytes, .width = rw, .height = rh, .grid_h = gh, .grid_w = gw };
    }

    // Allocate float32 CHW output: [3, target, target]
    const out_size = 3 * target * target;
    const out_buf = allocator.alloc(u8, out_size * 4) catch return null;
    const float_buf: [*]f32 = @ptrCast(@alignCast(out_buf.ptr));

    // Bilinear resize + HWC→CHW + rescale to [0,1]
    for (0..target) |ty| {
        for (0..target) |tx| {
            // Map target pixel to source coordinates
            const sx_f: f32 = @as(f32, @floatFromInt(tx)) * @as(f32, @floatFromInt(src_w)) / @as(f32, @floatFromInt(target));
            const sy_f: f32 = @as(f32, @floatFromInt(ty)) * @as(f32, @floatFromInt(src_h)) / @as(f32, @floatFromInt(target));

            // Nearest-neighbor for simplicity (bilinear adds complexity for marginal benefit here)
            const sx: u32 = @min(@as(u32, @intFromFloat(sx_f)), src_w - 1);
            const sy: u32 = @min(@as(u32, @intFromFloat(sy_f)), src_h - 1);

            const src_idx = (sy * src_w + sx) * 3;
            const dst_idx = ty * target + tx;

            // CHW: channel 0 (R), channel 1 (G), channel 2 (B)
            float_buf[0 * target * target + dst_idx] = @as(f32, @floatFromInt(px[src_idx + 0])) / 255.0;
            float_buf[1 * target * target + dst_idx] = @as(f32, @floatFromInt(px[src_idx + 1])) / 255.0;
            float_buf[2 * target * target + dst_idx] = @as(f32, @floatFromInt(px[src_idx + 2])) / 255.0;
        }
    }

    log.info("  Decoded {d}x{d} image → {d}x{d} float32 CHW\n", .{ src_w, src_h, target, target });
    return .{ .pixels = out_buf, .width = target, .height = target };
}

/// Qwen3-VL's video processor takes at most this many frames, and a tower upscales even a tiny one, so bytes alone
/// do not bound a clip.
const MAX_VIDEO_FRAMES = 768;

/// One frame of a client's `frames` array: a base64 image data URL.
pub fn decodeFrameUrl(allocator: std.mem.Allocator, url: []const u8, composite_alpha: bool) ?DecodedRgb {
    const sep = std.mem.indexOf(u8, url, ";base64,") orelse return null;
    const b64 = url[sep + 8 ..];
    const decoded_size = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    const raw = allocator.alloc(u8, decoded_size) catch return null;
    defer allocator.free(raw);
    std.base64.standard.Decoder.decode(raw, b64) catch return null;
    return decodeRgbOwned(allocator, raw, composite_alpha);
}

/// EmbeddingGemma 2's video processor on a client's frames: at most `vp.max_frames` of them, an even spread
/// that keeps the first and last, each fitted to the frame budget at the size the first kept frame decides
/// (a clip is one tensor in the reference). `grid_t` is the frame count and `pixels` the frames' float32 CHW
/// back to back. Null when any kept frame is not a decodable image.
fn decodeBudgetVideo(allocator: std.mem.Allocator, frame_urls: []const []const u8, vp: chat_mod.VisionPreproc, budget: *MediaBudget) ?chat_mod.VideoData {
    if (frame_urls.len == 0 or vp.max_frames == 0) return null;
    const kept = @min(frame_urls.len, vp.max_frames);
    var bytes: []u8 = &.{};
    var size: qwen_vision.Resized = undefined;
    var frame_bytes: usize = 0;
    var done = false;
    defer if (!done and bytes.len > 0) allocator.free(bytes);
    for (0..kept) |k| {
        const rgb = decodeFrameUrl(allocator, frame_urls[qwen_vision.sampledFrame(k, frame_urls.len, vp.max_frames)], vp.composite_alpha) orelse return null;
        defer rgb.deinit(allocator);
        if (k == 0) {
            size = qwen_vision.budgetSize(rgb.h, rgb.w, vp.patch, vp.merge, vp.max_tokens) orelse return null;
            frame_bytes = 3 * @as(usize, size.h) * size.w * @sizeOf(f32);
            if (!budget.take(kept * frame_bytes)) return null;
            bytes = allocator.alloc(u8, kept * frame_bytes) catch return null;
        }
        const frame = qwen_vision.resizeToUnitChw(allocator, rgb.rgb, rgb.h, rgb.w, size.h, size.w) catch return null;
        defer allocator.free(frame.pixels);
        @memcpy(bytes[k * frame_bytes ..][0..frame_bytes], frame.pixels);
    }
    log.info("  Decoded {d} frames → {d} kept, {d}x{d} float32 CHW each ({d} soft tokens per frame)\n", .{
        frame_urls.len, kept, size.w, size.h, (size.h / vp.patch / vp.merge) * (size.w / vp.patch / vp.merge),
    });
    done = true;
    return .{ .pixels = bytes, .grid_t = @intCast(kept), .grid_h = size.h / vp.patch, .grid_w = size.w / vp.patch };
}

/// Decode a `video_url` block's `frames` array — already-decoded-by-the-client
/// JPEG/PNG data URLs, one per sampled frame; no video codec exists anywhere in
/// this codebase, so frame extraction is the client's job — into ONE
/// `chat_mod.VideoData`. All frames share ONE smart-resize target, computed
/// from the FIRST frame and applied to every frame (a video's whole patch grid
/// must be identical across frames), then grouped into `vp.tps`-sized temporal-
/// patch groups — the last group pads by repeating its final frame, matching
/// HF's video processor. Qwen's clips; EmbeddingGemma 2's (`.gemma_budget`) are `decodeBudgetVideo`'s.
fn decodeVideoUrlContent(allocator: std.mem.Allocator, frame_urls: []const []const u8, vp: chat_mod.VisionPreproc, budget: *MediaBudget) ?chat_mod.VideoData {
    if (vp.mode == .gemma_budget) return decodeBudgetVideo(allocator, frame_urls, vp, budget);
    if (vp.mode == .radio) return decodeRadioVideo(allocator, frame_urls, budget);
    if (vp.mode == .plugin_rgb) return decodePluginVideo(allocator, frame_urls, budget);
    if (vp.mode != .qwen or frame_urls.len == 0) return null;
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return null;
    if (factor == 0 or vp.tps == 0 or vp.tps > 8) return null;

    const bounds = qwen_vision.effectivePixelBounds(vp.min_pixels, vp.max_pixels);
    if (bounds.clamped) logVisionPixelClamp(vp.max_pixels);
    const C: u32 = 3;
    const grid_t: usize = (frame_urls.len + vp.tps - 1) / vp.tps;
    var rh: u32 = 0;
    var rw: u32 = 0;
    var group_values: usize = 0;
    var pv_bytes: []u8 = &.{};
    var pv_f32: []f32 = &.{};
    // Only the frames of one temporal patch are alive at a time.
    var group: [8][]f32 = undefined;
    var allocated: usize = 0;
    var done = false;
    defer {
        for (group[0..allocated]) |f| allocator.free(f);
        if (!done and pv_bytes.len > 0) allocator.free(pv_bytes);
    }
    for (frame_urls, 0..) |url, k| {
        const rgb = decodeFrameUrl(allocator, url, true) orelse return null;
        defer rgb.deinit(allocator);
        // Frame 0's natural size decides every frame's resize target.
        if (k == 0) {
            if (qwen_vision.tooThin(rgb.h, rgb.w)) {
                budget.refusal = "a video frame is more than 200 times longer than it is wide";
                return null;
            }
            const rs = qwen_vision.smartResizeImage(rgb.h, rgb.w, factor, bounds.min, bounds.max);
            rh = rs.h;
            rw = rs.w;
            group_values = @as(usize, rh / vp.patch) * (rw / vp.patch) * C * vp.tps * vp.patch * vp.patch;
            if (!budget.take(grid_t * group_values * 4)) return null;
            pv_bytes = allocator.alloc(u8, grid_t * group_values * 4) catch return null;
            pv_f32 = @as([*]f32, @ptrCast(@alignCast(pv_bytes.ptr)))[0 .. grid_t * group_values];
            while (allocated < vp.tps) : (allocated += 1) group[allocated] = allocator.alloc(f32, @as(usize, C) * rh * rw) catch return null;
        }
        const slot = k % vp.tps;
        const source_len: usize = @as(usize, rgb.h) * rgb.w * C;
        qwen_vision.resizeRgbNormalizedChw(allocator, group[slot], rgb.rgb[0..source_len], rgb.h, rgb.w, rh, rw, resampleFilterFor(vp)) catch return null;
        if (slot + 1 < vp.tps and k + 1 < frame_urls.len) continue;
        // The last group pads by repeating its final frame.
        var frames: [8][]const f32 = undefined;
        for (0..vp.tps) |i| frames[i] = group[@min(i, slot)];
        qwen_vision.buildPixelValuesVideo(pv_f32[k / vp.tps * group_values ..][0..group_values], frames[0..vp.tps], C, rh, rw, vp.patch, vp.merge);
    }

    const gh = rh / vp.patch;
    const gw = rw / vp.patch;
    log.info("  Decoded {d} frames → qwen video grid_t={d} grid {d}x{d} ({d} tokens, resized {d}x{d})\n", .{
        frame_urls.len, grid_t, gh, gw, grid_t * gh * gw / (@as(usize, vp.merge) * vp.merge), rw, rh,
    });
    done = true;
    return .{ .pixels = pv_bytes, .grid_t = @intCast(grid_t), .grid_h = gh, .grid_w = gw };
}

/// A plugin tower's clip: every frame decoded to RGB8 back to back, all at the first frame's size (the plugin
/// resizes; frames of a clip share one size). Null for an undecodable frame or one of another size.
fn decodePluginVideo(allocator: std.mem.Allocator, frame_urls: []const []const u8, budget: *MediaBudget) ?chat_mod.VideoData {
    if (frame_urls.len == 0) return null;
    var bytes: []u8 = &.{};
    var w: u32 = 0;
    var h: u32 = 0;
    var done = false;
    defer if (!done and bytes.len > 0) allocator.free(bytes);
    for (frame_urls, 0..) |url, k| {
        const rgb = decodeFrameUrl(allocator, url, true) orelse return null;
        defer rgb.deinit(allocator);
        if (k == 0) {
            w = rgb.w;
            h = rgb.h;
            if (!budget.take(frame_urls.len * rgb.rgb.len)) return null;
            bytes = allocator.alloc(u8, frame_urls.len * rgb.rgb.len) catch return null;
        }
        if (rgb.w != w or rgb.h != h) return null;
        @memcpy(bytes[k * rgb.rgb.len ..][0..rgb.rgb.len], rgb.rgb);
    }
    done = true;
    return .{ .pixels = bytes, .grid_t = @intCast(frame_urls.len), .grid_h = h, .grid_w = w };
}

/// Decode a `video_url` block's `frames` array into `list`, mirroring
/// `appendImageUrlContent`'s append-or-drop shape.
pub fn appendVideoUrlContent(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.VideoData),
    frame_urls: []const []const u8,
    vp: chat_mod.VisionPreproc,
    budget: *MediaBudget,
) void {
    if (budget.refusal != null) return;
    // `.gemma_budget` keeps an even spread of its own cap instead.
    if (vp.mode != .gemma_budget and frame_urls.len > MAX_VIDEO_FRAMES) {
        budget.refusal = std.fmt.comptimePrint("a video takes at most {d} frames: sample fewer", .{MAX_VIDEO_FRAMES});
        return;
    }
    if (decodeVideoUrlContent(allocator, frame_urls, vp, budget)) |vid| {
        list.append(allocator, vid) catch allocator.free(vid.pixels);
    }
}

// ── Anthropic Messages API ──

// ── tests ──

test "decodeRgbOwned reads a GIF's first frame and a BMP, the formats the Anthropic and OpenAI image blocks allow beside JPEG/PNG/WebP" {
    // 2x2: red, green / blue, white (Pillow-written).
    const gif = "\x47\x49\x46\x38\x37\x61\x02\x00\x02\x00\x81\x00\x00\xff\xff\xff\x00\xff\x00\xff\x00\x00\x00\x00\xff\x2c\x00\x00\x00\x00\x02\x00\x02\x00\x00\x08\x07\x00\x05\x04\x18\x00\x20\x20\x00\x3b";
    const bmp = "\x42\x4d\x46\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00\x02\x00\x00\x00\x02\x00\x00\x00\x01\x00\x18\x00\x00\x00\x00\x00\x10\x00\x00\x00\xc4\x0e\x00\x00\xc4\x0e\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\x00\x00\xff\xff\xff\x00\x00\x00\x00\xff\x00\xff\x00\x00\x00";
    for ([_][]const u8{ gif, bmp }) |bytes| {
        const d = decodeRgbOwned(std.testing.allocator, bytes, true) orelse return error.TestUnexpectedResult;
        defer d.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 2), d.w);
        try std.testing.expectEqual(@as(u32, 2), d.h);
        try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 }, d.rgb);
    }
    try std.testing.expect(decodeRgbOwned(std.testing.allocator, "II*\x00not a tiff we read", true) == null);
}

test "decode: a header asking for more than 64 MP of pixels is refused before they are allocated" {
    // 54 bytes: a BMP header alone, one pixel row past 8192 x 8192. stb reads the missing pixels as zeros.
    var bmp: [54]u8 = @splat(0);
    bmp[0..2].* = "BM".*;
    std.mem.writeInt(u32, bmp[10..14], 54, .little); // pixel data offset
    std.mem.writeInt(u32, bmp[14..18], 40, .little); // BITMAPINFOHEADER
    std.mem.writeInt(u32, bmp[18..22], 8193, .little);
    std.mem.writeInt(u32, bmp[22..26], 8192, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little); // planes
    std.mem.writeInt(u16, bmp[28..30], 24, .little); // bits per pixel
    try testing.expect(decodeRgbOwned(testing.allocator, &bmp, true) == null);
}

test "decode: a top-down BMP (negative height) decodes, its first row on top" {
    // 2 x 2 at 24 bits: each row is two BGR pixels and 2 bytes of padding.
    var bmp: [54 + 16]u8 = @splat(0);
    bmp[0..2].* = "BM".*;
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 2, .little);
    std.mem.writeInt(i32, bmp[22..26], -2, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    bmp[54..57].* = .{ 0, 0, 255 }; // red
    const img = decodeRgbOwned(testing.allocator, &bmp, true) orelse return error.BadImage;
    defer img.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, img.rgb[0..3]);
    const size = @import("../../sdk/media/image_pixels.zig").nativeSize(&bmp) orelse return error.BadImage;
    try testing.expectEqual(@as(u32, 2), size.h);
}

test "clef: transparent image RGB follows the checkpoint processor" {
    const a = std.testing.allocator;
    const bytes = try @import("../../plugins/clef/http_test.zig").readFile(std.testing.io, "tests/fixtures/robot.png");
    defer a.free(bytes);
    const composited = decodeRgbOwned(a, bytes, true) orelse return error.BadImage;
    defer composited.deinit(a);
    const rgb = decodeRgbOwned(a, bytes, false) orelse return error.BadImage;
    defer rgb.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, composited.rgb[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0 }, rgb.rgb[0..3]);
}

// Bar: a PNG and a WebP with transparency composite onto white alike, and both keep their RGBA; an opaque image none.
test "decode: transparency composites onto white from a PNG and a WebP alike, and the RGBA is kept" {
    const a = std.testing.allocator;
    const readFile = @import("../../plugins/clef/http_test.zig").readFile;
    const png = try readFile(std.testing.io, "tests/fixtures/robot.png");
    defer a.free(png);
    const p = decodeRgbOwned(a, png, true) orelse return error.BadImage;
    defer p.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, p.rgb[0..3]);
    try std.testing.expectEqual(@as(usize, p.w) * p.h * 4, p.rgba.len);
    try std.testing.expectEqual(@as(u8, 0), p.rgba[3]);
    // 4 x 4: pixel 0 clear (10, 20, 30 under it), pixel 1 (200, 100, 50) at alpha 128, the rest opaque.
    const webp_bytes = try readFile(std.testing.io, "tests/fixtures/alpha_4x4.webp");
    defer a.free(webp_bytes);
    const w = decodeRgbOwned(a, webp_bytes, true) orelse return error.BadImage;
    defer w.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 227, 177, 152, 40, 80, 120 }, w.rgb[0..9]);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 0, 200, 100, 50, 128 }, w.rgba[0..8]);
    const jpeg = try readFile(std.testing.io, "tests/fixtures/house.jpeg");
    defer a.free(jpeg);
    const j = decodeRgbOwned(a, jpeg, true) orelse return error.BadImage;
    defer j.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), j.rgba.len);
}

// Bar: an in-tree plugin's image (`.plugin_rgb`) carries its RGBA behind its RGB in the one `pixels` buffer.
test "decode: a plugin's transparent image carries its RGBA behind its RGB, an opaque one RGB only" {
    const a = std.testing.allocator;
    const readFile = @import("../../plugins/clef/http_test.zig").readFile;
    const png = try readFile(std.testing.io, "tests/fixtures/robot.png");
    defer a.free(png);
    const img = decodeImageToPixels(a, png, .{ .mode = .plugin_rgb }) orelse return error.BadImage;
    defer a.free(img.pixels);
    const n = @as(usize, img.width) * img.height;
    try std.testing.expectEqual(n * 7, img.pixels.len);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255 }, img.pixels[0..3]);
    try std.testing.expectEqual(@as(u8, 0), img.pixels[n * 3 + 3]);
    const jpeg = try readFile(std.testing.io, "tests/fixtures/house.jpeg");
    defer a.free(jpeg);
    const opaque_img = decodeImageToPixels(a, jpeg, .{ .mode = .plugin_rgb }) orelse return error.BadImage;
    defer a.free(opaque_img.pixels);
    try std.testing.expectEqual(@as(usize, opaque_img.width) * opaque_img.height * 3, opaque_img.pixels.len);
}

test "RequestMedia frees every decoded buffer it was handed" {
    // std.testing.allocator fails this test on a leak, which is the whole
    // point: the owner is the only thing that frees `pixels`/`samples`, so a
    // gutted `deinit` is caught here rather than in a week of RSS growth.
    const a = std.testing.allocator;
    var media = RequestMedia.init(a);

    const img_slot = try media.openImages();
    try media.images(img_slot).append(a, .{
        .pixels = try a.alloc(u8, 4096),
        .width = 32,
        .height = 32,
    });
    try media.images(img_slot).append(a, .{
        .pixels = try a.alloc(u8, 2048),
        .width = 16,
        .height = 32,
    });

    const vid_slot = try media.openVideos();
    try media.videos(vid_slot).append(a, .{
        .pixels = try a.alloc(u8, 1024),
        .grid_t = 1,
        .grid_h = 2,
        .grid_w = 2,
    });

    const aud_slot = try media.openAudio();
    try media.audio(aud_slot).append(a, .{ .samples = try a.alloc(u8, 512) });

    // A borrowed slice for `Message.images`; empty slots read back as null so a
    // message with no media keeps a null field rather than an empty slice.
    try std.testing.expectEqual(@as(usize, 2), (media.imagesSlice(img_slot) orelse return error.NoImages).len);
    try std.testing.expectEqual(@as(usize, 1), (media.videosSlice(vid_slot) orelse return error.NoVideos).len);
    try std.testing.expectEqual(@as(usize, 1), (media.audioSlice(aud_slot) orelse return error.NoAudio).len);
    const empty = try media.openImages();
    try std.testing.expect(media.imagesSlice(empty) == null);

    media.deinit();
}

test "EmbeddingGemma 2 video: client frames become one clip, cut to the cap with an even spread" {
    const a = testing.allocator;
    var config = eg2ProcessorConfig();
    config.gv_video_frames = 4;
    const vp = videoPreprocFromConfig(&config);

    // Ten frames whose red level is their index: the four kept are 0, 3, 6, 9 (np.linspace(0, 9, 4, dtype=int)).
    var urls: [10][]u8 = undefined;
    for (&urls, 0..) |*u, i| u.* = try solidPngUrl(a, 6, 4, .{ @intCast(i * 20), 0, 0, 255 });
    defer for (urls) |u| a.free(u);
    var frames: [10][]const u8 = undefined;
    for (urls, 0..) |u, i| frames[i] = u;

    var media = RequestMedia.init(a);
    defer media.deinit();
    const cut = try media.openVideos();
    appendVideoUrlContent(a, media.videos(cut), &frames, vp, &media.budget);
    const vid = (media.videosSlice(cut) orelse return error.Undecoded)[0];
    try testing.expectEqual(@as(u32, 4), vid.grid_t);
    try testing.expectEqual(@as(u32, 288 / 16), vid.grid_h);
    try testing.expectEqual(@as(u32, 480 / 16), vid.grid_w);
    const frame_floats: usize = 3 * 288 * 480;
    try testing.expectEqual(@as(usize, 4 * frame_floats * 4), vid.pixels.len);
    const px: []const f32 = @as([*]const f32, @ptrCast(@alignCast(vid.pixels.ptr)))[0 .. 4 * frame_floats];
    for ([_]usize{ 0, 3, 6, 9 }, 0..) |source, k| {
        const want = @as(f32, @floatFromInt(source * 20)) * (1.0 / 255.0);
        try testing.expectApproxEqAbs(want, px[k * frame_floats], 1e-6);
    }

    // Fewer frames than the cap are all kept; a frame that is not an image fails the clip, never silently thins it.
    const few = try media.openVideos();
    appendVideoUrlContent(a, media.videos(few), frames[0..3], vp, &media.budget);
    try testing.expectEqual(@as(u32, 3), (media.videosSlice(few) orelse return error.Undecoded)[0].grid_t);
    const bad = try media.openVideos();
    const broken = [_][]const u8{ frames[0], "data:image/png;base64,AAAA" };
    appendVideoUrlContent(a, media.videos(bad), &broken, vp, &media.budget);
    try testing.expect(media.videosSlice(bad) == null);
}

// The reference processor refuses a picture past 200:1: the min-pixel upscale of a thinner one outgrows any pixel cap.
test "decode: a picture past 200 to 1 is refused, one at 200 to 1 is not" {
    const a = testing.allocator;
    const vp: chat_mod.VisionPreproc = .{ .mode = .qwen };
    const at = try solidPngUrl(a, 200, 1, .{ 9, 9, 9, 255 });
    defer a.free(at);
    const past = try solidPngUrl(a, 1, 201, .{ 9, 9, 9, 255 });
    defer a.free(past);
    var media = RequestMedia.init(a);
    defer media.deinit();
    const images = try media.openImages();
    try testing.expect(appendImageUrlContent(a, media.images(images), at, vp, &media.budget));
    try testing.expect(!appendImageUrlContent(a, media.images(images), past, vp, &media.budget));
    const video = try media.openVideos();
    appendVideoUrlContent(a, media.videos(video), &.{past}, vp, &media.budget);
    try testing.expect(media.videosSlice(video) == null);
    try testing.expect(media.budget.refusal != null);
}

// A clip takes at most 768 frames (Qwen3-VL's own cap): a tower upscales even a tiny frame.
test "decode: a clip past 768 frames is refused, one of 768 is not" {
    const a = testing.allocator;
    const url = try solidPngUrl(a, 2, 2, .{ 1, 2, 3, 255 });
    defer a.free(url);
    const frames = try a.alloc([]const u8, 769);
    defer a.free(frames);
    @memset(frames, url);
    var media = RequestMedia.init(a);
    defer media.deinit();
    const slot = try media.openVideos();
    appendVideoUrlContent(a, media.videos(slot), frames, .{ .mode = .plugin_rgb }, &media.budget);
    try testing.expect(media.videosSlice(slot) == null);
    try testing.expect(std.mem.indexOf(u8, media.budget.refusal.?, "768 frames") != null);
    media.budget = .init();
    appendVideoUrlContent(a, media.videos(slot), frames[0..768], .{ .mode = .plugin_rgb }, &media.budget);
    try testing.expectEqual(@as(u32, 768), (media.videosSlice(slot) orelse return error.Undecoded)[0].grid_t);
}

// A Qwen clip is decoded one temporal patch at a time: host memory is the result plus that patch.
test "decode: a Qwen clip does not hold every decoded frame" {
    var limited: std.heap.DebugAllocator(.{ .enable_memory_limit = true }) = .init;
    defer std.debug.assert(limited.deinit() == .ok);
    const a = limited.allocator();
    const url = try solidPngUrl(testing.allocator, 256, 256, .{ 40, 50, 60, 255 });
    defer testing.allocator.free(url);
    const frames: [32][]const u8 = @splat(url);
    // The result is 16 groups of 1.5 MiB; all 32 frames held as RGB and f32 would add 31 MiB.
    limited.requested_memory_limit = 36 << 20;
    var list: std.ArrayList(chat_mod.VideoData) = .empty;
    defer {
        for (list.items) |v| a.free(v.pixels);
        list.deinit(a);
    }
    var budget: MediaBudget = .init();
    appendVideoUrlContent(a, &list, &frames, .{ .mode = .qwen }, &budget);
    try testing.expectEqual(@as(usize, 1), list.items.len);
    try testing.expectEqual(@as(u32, 16), list.items[0].grid_t);
}

// Images and clips past the request's budget are refused by name, a clip before its second frame is decoded.
test "decode: media past the request's budget is refused" {
    const a = testing.allocator;
    const url = try solidPngUrl(a, 64, 64, .{ 1, 2, 3, 255 });
    defer a.free(url);
    const vp: chat_mod.VisionPreproc = .{ .mode = .plugin_rgb };
    var media = RequestMedia.init(a);
    defer media.deinit();
    media.budget.left = 20_000; // one 64x64 RGB picture, not two
    const images = try media.openImages();
    try testing.expect(appendImageUrlContent(a, media.images(images), url, vp, &media.budget));
    try testing.expect(!appendImageUrlContent(a, media.images(images), url, vp, &media.budget));
    try testing.expectEqualStrings(MediaBudget.OVER, media.budget.refusal.?);
    try testing.expectEqual(@as(usize, 1), media.imagesSlice(images).?.len);
    var clip: MediaBudget = .{ .left = 20_000 };
    const video = try media.openVideos();
    appendVideoUrlContent(a, media.videos(video), &.{ url, "data:image/png;base64,AAAA" }, vp, &clip);
    try testing.expectEqualStrings(MediaBudget.OVER, clip.refusal.?);
}

test "radio video frames share frame 0's patch grid" {
    const a = testing.allocator;
    var config = model_mod.ModelConfig{};
    config.radio_vision = true;
    const vp = visionPreprocFromConfig(&config);
    try testing.expectEqual(.radio, vp.mode);
    // 32×24 is the same 4:3 as a 640×480 frame, so the grid is the clip's grid.
    const url = try solidPngUrl(a, 32, 24, .{ 10, 20, 30, 255 });
    defer a.free(url);
    const frames = [_][]const u8{ url, url };
    var budget: MediaBudget = .init();
    const vid = decodeVideoUrlContent(a, &frames, vp, &budget) orelse return error.Undecoded;
    defer a.free(vid.pixels);
    try testing.expectEqual(@as(u32, 2), vid.grid_t);
    try testing.expectEqual(@as(u32, 576), vid.grid_w);
    try testing.expectEqual(@as(u32, 448), vid.grid_h);
    try testing.expectEqual(@as(usize, 2 * 3 * 576 * 448 * 4), vid.pixels.len);
    const broken = [_][]const u8{ url, "data:image/png;base64,AAAA" };
    try testing.expect(decodeVideoUrlContent(a, &broken, vp, &budget) == null);
}

test "rgbaToRgb and div255 match scalar across 0..65025, edge lengths, and per-lane non-opaque" {
    const a = testing.allocator;
    for (0..65026) |x| try testing.expectEqual(@as(u16, @intCast(x / 255)), div255(@intCast(x)));

    for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 65 }) |n| {
        const rgba = try a.alloc(u8, n * 4);
        defer a.free(rgba);
        const want = try a.alloc(u8, n * 3);
        defer a.free(want);
        const got = try a.alloc(u8, n * 3);
        defer a.free(got);
        for (rgba, 0..) |*p, idx| p.* = @truncate(idx *% 37 +% (idx % 5) *% 63);
        for ([_]bool{ true, false }) |composite| {
            var want_opaque = true;
            for (0..n) |i| {
                want_opaque = want_opaque and rgba[i * 4 + 3] == 255;
                const al: u16 = if (composite) rgba[i * 4 + 3] else 255;
                for (0..3) |c| want[i * 3 + c] = @intCast((al * rgba[i * 4 + c] + (255 - al) * 255) / 255);
            }
            try testing.expectEqual(want_opaque, rgbaToRgb(got, rgba, n, composite));
            try testing.expectEqualSlices(u8, want, got);
        }
    }

    // Per-lane non-opaque detection across 2 full 16-px blocks + 3-px tail.
    var rgba: [35 * 4]u8 = @splat(255);
    const all_op = fromRgba(a, &rgba, 35, 1, true) orelse return error.TestUnexpectedResult;
    defer all_op.deinit(a);
    try testing.expectEqual(@as(usize, 0), all_op.rgba.len);
    for (0..35) |pos| {
        rgba[pos * 4 + 3] = 254;
        defer rgba[pos * 4 + 3] = 255;
        const d = fromRgba(a, &rgba, 35, 1, true) orelse return error.TestUnexpectedResult;
        defer d.deinit(a);
        try testing.expectEqualSlices(u8, &rgba, d.rgba);
    }
}
