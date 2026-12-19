//! YUV420 -> RGB / RGBA conversion with libwebp-exact bilinear (9:3:3:1) fancy chroma upsampling
//! and ITU-R BT.601 integer coefficients. Pure-Zig, zero mutable globals.
const std = @import("std");
const limits = @import("limits.zig");

inline fn clamp255(v: i32) u8 {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return @intCast(v);
}

inline fn yuvToRgbPixel(y: u8, u: u8, v: u8) [3]u8 {
    // libwebp src/dsp/yuv.h exact integer formula (YUV_FIX2 = 6, MultHi = >> 8):
    const yy: i32 = (@as(i32, y) * 19077) >> 8;
    const r = (yy + ((@as(i32, v) * 26149) >> 8) - 14234) >> 6;
    const g = (yy - ((@as(i32, u) * 6419) >> 8) - ((@as(i32, v) * 13320) >> 8) + 8708) >> 6;
    const b = (yy + ((@as(i32, u) * 33050) >> 8) - 17685) >> 6;
    return .{ clamp255(r), clamp255(g), clamp255(b) };
}

/// Convert YUV420 planes to packed RGB or RGBA using libwebp-exact 9:3:3:1 fancy chroma upsampling.
/// Handles arbitrary width/height >= 1 (including 1x1 and odd dimensions).
pub fn yuv420ToRgb(
    y_plane: []const u8,
    y_stride: usize,
    u_plane: []const u8,
    v_plane: []const u8,
    uv_stride: usize,
    width: u32,
    height: u32,
    alpha: ?[]const u8,
    out: []u8,
    fmt: limits.PixelFormat,
) void {
    const w: usize = width;
    const h: usize = height;
    const uv_w: usize = (w + 1) >> 1;
    const uv_h: usize = (h + 1) >> 1;
    const channels = fmt.channels();

    for (0..h) |y| {
        const cy0: usize = y >> 1;
        const cy1: usize = if ((y & 1) == 0)
            (if (cy0 > 0) cy0 - 1 else 0)
        else
            (if (cy0 + 1 < uv_h) cy0 + 1 else uv_h - 1);

        const y_row = y_plane[y * y_stride ..][0..w];
        const u_row0 = u_plane[cy0 * uv_stride ..][0..uv_w];
        const u_row1 = u_plane[cy1 * uv_stride ..][0..uv_w];
        const v_row0 = v_plane[cy0 * uv_stride ..][0..uv_w];
        const v_row1 = v_plane[cy1 * uv_stride ..][0..uv_w];

        const out_row = out[y * w * channels ..][0 .. w * channels];
        const alpha_row: ?[]const u8 = if (alpha) |a| a[y * w ..][0..w] else null;

        var dst_i: usize = 0;
        for (0..w) |x| {
            const cx0: usize = x >> 1;
            const cx1: usize = if ((x & 1) == 0)
                (if (cx0 > 0) cx0 - 1 else 0)
            else
                (if (cx0 + 1 < uv_w) cx0 + 1 else uv_w - 1);

            const u_val: u8 = @intCast((9 * @as(u32, u_row0[cx0]) +
                3 * @as(u32, u_row0[cx1]) +
                3 * @as(u32, u_row1[cx0]) +
                @as(u32, u_row1[cx1]) + 8) >> 4);
            const v_val: u8 = @intCast((9 * @as(u32, v_row0[cx0]) +
                3 * @as(u32, v_row0[cx1]) +
                3 * @as(u32, v_row1[cx0]) +
                @as(u32, v_row1[cx1]) + 8) >> 4);

            const rgb = yuvToRgbPixel(y_row[x], u_val, v_val);
            out_row[dst_i] = rgb[0];
            out_row[dst_i + 1] = rgb[1];
            out_row[dst_i + 2] = rgb[2];
            if (fmt == .rgba) {
                out_row[dst_i + 3] = if (alpha_row) |ar| ar[x] else 255;
            }
            dst_i += channels;
        }
    }
}

test "yuv420ToRgb neutral gray and 1x1 odd-dim handling" {
    const y = [_]u8{ 16, 235 };
    const u = [_]u8{128};
    const v = [_]u8{128};
    var out_rgb: [6]u8 = undefined;
    yuv420ToRgb(&y, 2, &u, &v, 1, 2, 1, null, &out_rgb, .rgb);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 255, 255, 255 }, &out_rgb);

    var out_rgba: [4]u8 = undefined;
    const alpha = [_]u8{77};
    yuv420ToRgb(y[1..2], 1, &u, &v, 1, 1, 1, &alpha, &out_rgba, .rgba);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 77 }, &out_rgba);
}
