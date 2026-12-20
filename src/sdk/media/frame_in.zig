//! One picture as the video backends condition on it (keyframes, references): PNG/JPEG bytes cover-cropped to the
//! canvas (`image_pixels.decodeCover`), mapped to [-1, 1] as `x*2 - 1`, shaped [1, 3, 1, H, W] in `dt`, evaluated.

const mlx = @import("../../mlx/ffi.zig");
const std = @import("std");
const image_pixels = @import("image_pixels.zig");

/// Null when the bytes do not decode. Caller frees.
pub fn pm1(a: std.mem.Allocator, bytes: []const u8, h: u32, w: u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) ?mlx.mlx_array {
    const unit = image_pixels.decodeCover(a, bytes, h, w) orelse return null;
    defer _ = mlx.mlx_array_free(unit);
    return scaled(unit, h, w, dt, s) catch null;
}

/// Cover-crop bilinear resize of `[N, 3, H, W]` frames in `[-1, 1]` through the same
/// `image_pixels.coverResample` filter as `pm1`. Evaluated in `dt`; caller frees.
pub fn resizePm1(a: std.mem.Allocator, x: mlx.mlx_array, target_h: u32, target_w: u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const shp = mlx.getShape(x);
    if (shp.len != 4 or shp[1] != 3) return error.InvalidFrameShape;
    const n: usize = @intCast(shp[0]);
    const sh: usize = @intCast(shp[2]);
    const sw: usize = @intCast(shp[3]);
    if (n == 0 or sh == 0 or sw == 0 or target_h == 0 or target_w == 0) return error.InvalidFrameShape;
    if (sh == target_h and sw == target_w) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, x, dt, s));
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, xf, false, s));
    try mlx.check(mlx.mlx_array_eval(xc));
    const src = mlx.mlx_array_data_float32(xc) orelse return error.NoData;

    const th: usize = target_h;
    const tw: usize = target_w;
    const in_stride = 3 * sh * sw;
    const out_stride = 3 * th * tw;
    const out_buf = try a.alloc(f32, n * out_stride);
    defer a.free(out_buf);
    for (0..n) |i| {
        image_pixels.coverResample(.chw_f32, src[i * in_stride ..][0..in_stride], sw, sh, tw, th, out_buf[i * out_stride ..][0..out_stride]);
    }
    const f_arr = mlx.mlx_array_new_data(out_buf.ptr, &[_]c_int{ @intCast(n), 3, @intCast(th), @intCast(tw) }, 4, .float32);
    defer _ = mlx.mlx_array_free(f_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f_arr, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn scaled(unit: mlx.mlx_array, h: u32, w: u32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const two = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(two);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_multiply(&x2, unit, two, s));
    var m1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m1);
    try mlx.check(mlx.mlx_subtract(&m1, x2, one, s));
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, m1, &[_]c_int{ 1, 3, 1, @intCast(h), @intCast(w) }, 5, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, r, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

test "pm1 crops a first frame of another shape instead of stretching it" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // 100x50 source, white only in its centered square: a 50x50 frame covers it in white.
    const W = 100;
    const H = 50;
    var rgb: [W * H * 3]u8 = undefined;
    for (0..H) |y| for (0..W) |x| {
        const v: u8 = if (x >= 25 and x < 75) 255 else 0;
        @memset(rgb[(y * W + x) * 3 ..][0..3], v);
    };
    const png_bytes = try @import("png.zig").encodeRgb(a, &rgb, W, H);
    defer a.free(png_bytes);
    const arr = pm1(a, png_bytes, 50, 50, .bfloat16, s) orelse return error.DecodeFailed;
    defer _ = mlx.mlx_array_free(arr);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 3, 1, 50, 50 }, mlx.getShape(arr));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    _ = mlx.mlx_array_eval(f);
    const d = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    var mean: f64 = 0;
    for (0..3 * 50 * 50) |i| mean += d[i];
    mean /= 3 * 50 * 50;
    try std.testing.expect(mean > 0.9); // a stretch gives ~0
}

test "resizePm1 matches pm1 cover-crop filtering on non-square frames" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const W = 100;
    const H = 50;
    var rgb: [W * H * 3]u8 = undefined;
    for (0..H) |y| for (0..W) |x| {
        const idx = (y * W + x) * 3;
        rgb[idx] = @intCast((x * 2 + y) % 256);
        rgb[idx + 1] = @intCast((x + y * 3) % 256);
        rgb[idx + 2] = @intCast((x * 3 + y * 2) % 256);
    };
    const png_bytes = try @import("png.zig").encodeRgb(a, &rgb, W, H);
    defer a.free(png_bytes);

    const direct = pm1(a, png_bytes, 40, 40, .float32, s) orelse return error.DecodeFailed;
    defer _ = mlx.mlx_array_free(direct);
    const native5 = pm1(a, png_bytes, H, W, .float32, s) orelse return error.DecodeFailed;
    defer _ = mlx.mlx_array_free(native5);
    var native4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(native4);
    try mlx.check(mlx.mlx_reshape(&native4, native5, &[_]c_int{ 1, 3, H, W }, 4, s));
    const resized = try resizePm1(a, native4, 40, 40, .float32, s);
    defer _ = mlx.mlx_array_free(resized);

    try std.testing.expectEqualSlices(c_int, &.{ 1, 3, 40, 40 }, mlx.getShape(resized));
    const d1 = mlx.mlx_array_data_float32(direct) orelse return error.NoData;
    const d2 = mlx.mlx_array_data_float32(resized) orelse return error.NoData;
    for (0 .. 3 * 40 * 40) |i| {
        try std.testing.expectApproxEqAbs(d1[i], d2[i], 1e-5);
    }
}
