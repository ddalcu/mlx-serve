//! FLiTo image preprocessing (pure Zig, MLX-free):
//! 1. `determineCropAndPad` (fill_ratio=0.8, keep_optical_axis=true, th_alpha=0.8, pad_x_ratio=0.5, pad_y_ratio=0.5)
//! 2. Exact alpha-weighted `INTER_AREA` box downsampler to 518x518, returning premultiplied RGB float32 + alpha float32.

const std = @import("std");
const image_pixels = @import("../../sdk/media/image_pixels.zig");

pub const IMAGE_SIZE: u32 = 518;

pub const CropParams = struct {
    fill_ratio: f64 = 0.8,
    keep_optical_axis: bool = true,
    th_alpha: f64 = 0.8,
    pad_x_ratio: f64 = 0.5,
    pad_y_ratio: f64 = 0.5,
};

pub const CropBox = struct {
    x1: i32,
    y1: i32,
    size: u32,
};

pub const PreparedImage = struct {
    /// Premultiplied linear-scaled RGB in [0, 1], HWC layout (`size * size * 3`).
    premul_rgb: []f32,
    /// Alpha in [0, 1], HW layout (`size * size`).
    alpha: []f32,
    size: u32,

    pub fn deinit(self: *PreparedImage, a: std.mem.Allocator) void {
        a.free(self.premul_rgb);
        a.free(self.alpha);
    }
};

/// Returns true if any pixel has alpha < 255.
pub const hasRealAlpha = image_pixels.hasRealAlpha;

/// FLiTo's `determine_crop_and_pad` over straight-alpha RGBA8 pixels (`w * h * 4`).
pub fn determineCropAndPad(rgba: []const u8, w: u32, h: u32, params: CropParams) CropBox {
    var x_min: u32 = w;
    var x_max: u32 = 0;
    var y_min: u32 = h;
    var y_max: u32 = 0;
    var found = false;

    const th = params.th_alpha;
    for (0..h) |y| {
        const row = y * w;
        for (0..w) |x| {
            const a = @as(f64, @floatFromInt(rgba[(row + x) * 4 + 3])) / 255.0;
            if (a > th) {
                const ux: u32 = @intCast(x);
                const uy: u32 = @intCast(y);
                x_min = @min(x_min, ux);
                x_max = @max(x_max, ux);
                y_min = @min(y_min, uy);
                y_max = @max(y_max, uy);
                found = true;
            }
        }
    }

    if (!found) {
        const side = @max(w, h);
        const x1: i32 = @divTrunc(@as(i32, @intCast(w)) - @as(i32, @intCast(side)), 2);
        const y1: i32 = @divTrunc(@as(i32, @intCast(h)) - @as(i32, @intCast(side)), 2);
        return .{ .x1 = x1, .y1 = y1, .size = @max(side, 1) };
    }

    const wf: f64 = @floatFromInt(w);
    const hf: f64 = @floatFromInt(h);
    const x_min_f: f64 = @floatFromInt(x_min);
    const x_max_f: f64 = @floatFromInt(x_max);
    const y_min_f: f64 = @floatFromInt(y_min);
    const y_max_f: f64 = @floatFromInt(y_max);

    const cx: f64 = if (params.keep_optical_axis) wf / 2.0 else (x_min_f + x_max_f) / 2.0;
    const cy: f64 = if (params.keep_optical_axis) hf / 2.0 else (y_min_f + y_max_f) / 2.0;
    const bbox_size: f64 = if (params.keep_optical_axis)
        2.0 * @max(@max(@abs(x_max_f - cx), @abs(x_min_f - cx)), @max(@abs(y_max_f - cy), @abs(y_min_f - cy)))
    else
        @max(x_max_f - x_min_f, y_max_f - y_min_f);

    const fill: f64 = @max(params.fill_ratio, 1e-6);
    const crop_size_f = @max(bbox_size / fill, 1.0);
    const crop_size: u32 = @intFromFloat(crop_size_f);
    const pad = @as(f64, @floatFromInt(crop_size)) - bbox_size;
    const x1: i32 = @intFromFloat(cx - bbox_size / 2.0 - pad * params.pad_x_ratio);
    const y1: i32 = @intFromFloat(cy - bbox_size / 2.0 - pad * params.pad_y_ratio);
    return .{ .x1 = x1, .y1 = y1, .size = @max(crop_size, 1) };
}

/// Crop/zero-pad `rgba` (`w x h`) according to `box`, then alpha-weighted area-downsample
/// (or bilinearly upsample when `box.size < dst_size`) to `dst_size x dst_size`.
pub fn cropAndResize(
    gpa: std.mem.Allocator,
    rgba: []const u8,
    w: u32,
    h: u32,
    box: CropBox,
    dst_size: u32,
) !PreparedImage {
    const out_px: usize = @as(usize, dst_size) * @as(usize, dst_size);
    const premul = try gpa.alloc(f32, out_px * 3);
    errdefer gpa.free(premul);
    const alpha = try gpa.alloc(f32, out_px);
    errdefer gpa.free(alpha);

    if (box.size >= dst_size) {
        // Exact box/area integration over [sy0, sy1) x [sx0, sx1) in crop coordinates.
        const scale: f64 = @as(f64, @floatFromInt(box.size)) / @as(f64, @floatFromInt(dst_size));
        const inv_area: f64 = 1.0 / (scale * scale);
        for (0..dst_size) |oy| {
            const sy0 = @as(f64, @floatFromInt(oy)) * scale;
            const sy1 = sy0 + scale;
            const iy0: i32 = @intFromFloat(@floor(sy0));
            const iy1: i32 = @intFromFloat(@ceil(sy1));
            for (0..dst_size) |ox| {
                const sx0 = @as(f64, @floatFromInt(ox)) * scale;
                const sx1 = sx0 + scale;
                const ix0: i32 = @intFromFloat(@floor(sx0));
                const ix1: i32 = @intFromFloat(@ceil(sx1));

                var sum_r: f64 = 0;
                var sum_g: f64 = 0;
                var sum_b: f64 = 0;
                var sum_a: f64 = 0;

                var cy: i32 = iy0;
                while (cy < iy1) : (cy += 1) {
                    const src_y = box.y1 + cy;
                    if (src_y < 0 or src_y >= @as(i32, @intCast(h))) continue;
                    const cy_f: f64 = @floatFromInt(cy);
                    const wy = @min(sy1, cy_f + 1.0) - @max(sy0, cy_f);
                    if (wy <= 0) continue;

                    const row = @as(usize, @intCast(src_y)) * @as(usize, w);
                    var cx: i32 = ix0;
                    while (cx < ix1) : (cx += 1) {
                        const src_x = box.x1 + cx;
                        if (src_x < 0 or src_x >= @as(i32, @intCast(w))) continue;
                        const cx_f: f64 = @floatFromInt(cx);
                        const wx = @min(sx1, cx_f + 1.0) - @max(sx0, cx_f);
                        if (wx <= 0) continue;

                        const wt = wy * wx;
                        const idx = (row + @as(usize, @intCast(src_x))) * 4;
                        const a = @as(f64, @floatFromInt(rgba[idx + 3])) / 255.0;
                        const wa = wt * a;
                        sum_r += wa * (@as(f64, @floatFromInt(rgba[idx + 0])) / 255.0);
                        sum_g += wa * (@as(f64, @floatFromInt(rgba[idx + 1])) / 255.0);
                        sum_b += wa * (@as(f64, @floatFromInt(rgba[idx + 2])) / 255.0);
                        sum_a += wa;
                    }
                }

                const oidx = oy * @as(usize, dst_size) + ox;
                const a_ds = std.math.clamp(sum_a * inv_area, 0.0, 1.0);
                alpha[oidx] = @floatCast(a_ds);
                premul[oidx * 3 + 0] = @floatCast(std.math.clamp(sum_r * inv_area, 0.0, 1.0));
                premul[oidx * 3 + 1] = @floatCast(std.math.clamp(sum_g * inv_area, 0.0, 1.0));
                premul[oidx * 3 + 2] = @floatCast(std.math.clamp(sum_b * inv_area, 0.0, 1.0));
            }
        }
    } else {
        // Bilinear upsampling on premultiplied RGBA when crop is smaller than dst_size.
        const scale: f64 = @as(f64, @floatFromInt(box.size)) / @as(f64, @floatFromInt(dst_size));
        for (0..dst_size) |oy| {
            const fy = (@as(f64, @floatFromInt(oy)) + 0.5) * scale - 0.5;
            const y0: i32 = @intFromFloat(@floor(fy));
            const ty = fy - @floor(fy);
            for (0..dst_size) |ox| {
                const fx = (@as(f64, @floatFromInt(ox)) + 0.5) * scale - 0.5;
                const x0: i32 = @intFromFloat(@floor(fx));
                const tx = fx - @floor(fx);

                const max_c: i32 = @as(i32, @intCast(box.size)) - 1;
                var acc = [4]f64{ 0, 0, 0, 0 };
                for (0..2) |dy| {
                    const wy = if (dy == 0) 1.0 - ty else ty;
                    const cy = std.math.clamp(y0 + @as(i32, @intCast(dy)), 0, max_c);
                    const sy = box.y1 + cy;
                    if (sy < 0 or sy >= @as(i32, @intCast(h))) continue;
                    const row = @as(usize, @intCast(sy)) * @as(usize, w);
                    for (0..2) |dx| {
                        const wx = if (dx == 0) 1.0 - tx else tx;
                        const cx = std.math.clamp(x0 + @as(i32, @intCast(dx)), 0, max_c);
                        const sx = box.x1 + cx;
                        if (sx < 0 or sx >= @as(i32, @intCast(w))) continue;
                        const wt = wy * wx;
                        const idx = (row + @as(usize, @intCast(sx))) * 4;
                        const a = @as(f64, @floatFromInt(rgba[idx + 3])) / 255.0;
                        acc[0] += wt * a * (@as(f64, @floatFromInt(rgba[idx + 0])) / 255.0);
                        acc[1] += wt * a * (@as(f64, @floatFromInt(rgba[idx + 1])) / 255.0);
                        acc[2] += wt * a * (@as(f64, @floatFromInt(rgba[idx + 2])) / 255.0);
                        acc[3] += wt * a;
                    }
                }
                const oidx = oy * @as(usize, dst_size) + ox;
                alpha[oidx] = @floatCast(std.math.clamp(acc[3], 0.0, 1.0));
                premul[oidx * 3 + 0] = @floatCast(std.math.clamp(acc[0], 0.0, 1.0));
                premul[oidx * 3 + 1] = @floatCast(std.math.clamp(acc[1], 0.0, 1.0));
                premul[oidx * 3 + 2] = @floatCast(std.math.clamp(acc[2], 0.0, 1.0));
            }
        }
    }

    return .{ .premul_rgb = premul, .alpha = alpha, .size = dst_size };
}

/// Full FLiTo preprocessing convenience: `determineCropAndPad` + `cropAndResize` to `IMAGE_SIZE` (518).
pub fn preprocess(gpa: std.mem.Allocator, rgba: []const u8, w: u32, h: u32, params: CropParams) !PreparedImage {
    const box = determineCropAndPad(rgba, w, h, params);
    return cropAndResize(gpa, rgba, w, h, box, IMAGE_SIZE);
}

// ── tests ──

const testing = std.testing;

test "flito image: determineCropAndPad respects keep_optical_axis and fill_ratio" {
    const w: u32 = 100;
    const h: u32 = 100;
    const rgba = try testing.allocator.alloc(u8, w * h * 4);
    defer testing.allocator.free(rgba);
    @memset(rgba, 0);

    // Subject off-center in [60..80, 40..60]: max dist from optical axis (50, 50) is 30 -> bbox_size = 60.
    for (40..61) |y| {
        for (60..81) |x| {
            const idx = (y * w + x) * 4;
            rgba[idx + 0] = 255;
            rgba[idx + 3] = 255;
        }
    }

    const opt = determineCropAndPad(rgba, w, h, .{});
    try testing.expectEqual(@as(u32, 75), opt.size); // 60 / 0.8 = 75
    try testing.expectEqual(@as(i32, 12), opt.x1); // int(50 - 30 - 15*0.5) = 12
    try testing.expectEqual(@as(i32, 12), opt.y1);

    const tight = determineCropAndPad(rgba, w, h, .{ .keep_optical_axis = false });
    try testing.expectEqual(@as(u32, 25), tight.size); // 20 / 0.8 = 25
    try testing.expectEqual(@as(i32, 57), tight.x1); // int(70 - 10 - 5*0.5) = 57
    try testing.expectEqual(@as(i32, 37), tight.y1);
}

test "flito image: alpha-weighted INTER_AREA downsample preserves premultiplied RGB and handles out-of-bounds" {
    // 4x4 image where left half is opaque red, right half is transparent white (must NOT bleed white!).
    var rgba: [4 * 4 * 4]u8 = undefined;
    for (0..4) |y| {
        for (0..4) |x| {
            const idx = (y * 4 + x) * 4;
            if (x < 2) {
                rgba[idx + 0] = 255;
                rgba[idx + 1] = 0;
                rgba[idx + 2] = 0;
                rgba[idx + 3] = 255;
            } else {
                rgba[idx + 0] = 255;
                rgba[idx + 1] = 255;
                rgba[idx + 2] = 255;
                rgba[idx + 3] = 0;
            }
        }
    }

    var img = try cropAndResize(testing.allocator, &rgba, 4, 4, .{ .x1 = 0, .y1 = 0, .size = 4 }, 1);
    defer img.deinit(testing.allocator);
    try testing.expectApproxEqAbs(@as(f32, 0.5), img.alpha[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5), img.premul_rgb[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), img.premul_rgb[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), img.premul_rgb[2], 1e-6);
}

test "flito image: upsampling clamps to crop box (1x1 opaque and tight sub-crop)" {
    // 1x1 opaque cyan upsampled to 4x4 must stay fully opaque with no border fade.
    const px1 = [_]u8{ 0, 255, 128, 255 };
    var up1 = try cropAndResize(testing.allocator, &px1, 1, 1, .{ .x1 = 0, .y1 = 0, .size = 1 }, 4);
    defer up1.deinit(testing.allocator);
    for (0..16) |i| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), up1.alpha[i], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.0), up1.premul_rgb[i * 3 + 0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.0), up1.premul_rgb[i * 3 + 1], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 128.0 / 255.0), up1.premul_rgb[i * 3 + 2], 1e-6);
    }

    // 4x4 image: outer border opaque green, inner 2x2 opaque red. Tight crop of inner 2x2 upsampled to 4x4
    // must not bleed any green from outside the crop box.
    var rgba: [4 * 4 * 4]u8 = undefined;
    for (0..4) |y| {
        for (0..4) |x| {
            const idx = (y * 4 + x) * 4;
            const inner = (y == 1 or y == 2) and (x == 1 or x == 2);
            rgba[idx + 0] = if (inner) 255 else 0;
            rgba[idx + 1] = if (inner) 0 else 255;
            rgba[idx + 2] = 0;
            rgba[idx + 3] = 255;
        }
    }
    var sub = try cropAndResize(testing.allocator, &rgba, 4, 4, .{ .x1 = 1, .y1 = 1, .size = 2 }, 4);
    defer sub.deinit(testing.allocator);
    for (0..16) |i| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), sub.alpha[i], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.0), sub.premul_rgb[i * 3 + 0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.0), sub.premul_rgb[i * 3 + 1], 1e-6);
    }
}
