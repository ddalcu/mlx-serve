//! Static C extern bindings matching `lib/stb_image.h` (stb_image v2.30).
//! Re-verify signatures against `lib/stb_image.h` on upstream bumps.

const std = @import("std");

/// The WebP decoder's ceiling (`webp/limits.zig`). stb bounds each side, not the product, so a few bytes of header
/// could ask for gigabytes.
const max_decode_pixels: u64 = 64 * 1024 * 1024;

const c = struct {
    extern "c" fn stbi_load_from_memory(
        buffer: [*]const u8,
        len: c_int,
        x: ?*c_int,
        y: ?*c_int,
        channels_in_file: ?*c_int,
        desired_channels: c_int,
    ) ?[*]u8;

    extern "c" fn stbi_info_from_memory(
        buffer: [*]const u8,
        len: c_int,
        x: ?*c_int,
        y: ?*c_int,
        comp: ?*c_int,
    ) c_int;
};

/// Null for an image stb cannot read or one past `max_decode_pixels`.
pub fn stbi_load_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    channels_in_file: ?*c_int,
    desired_channels: c_int,
) ?[*]u8 {
    var w: c_int = 0;
    var h: c_int = 0;
    var comp: c_int = 0;
    if (stbi_info_from_memory(buffer, len, &w, &h, &comp) == 0) return null;
    if (@as(u64, @intCast(w)) * @as(u64, @intCast(h)) > max_decode_pixels) return null;
    return c.stbi_load_from_memory(buffer, len, x, y, channels_in_file, desired_channels);
}

/// stb's, but never a negative size: a top-down BMP reports its height negated (the decoder drops the sign), and a
/// negative width is no image.
pub fn stbi_info_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    comp: ?*c_int,
) c_int {
    var w: c_int = 0;
    var h: c_int = 0;
    if (c.stbi_info_from_memory(buffer, len, &w, &h, comp) == 0 or w < 0) return 0;
    if (x) |p| p.* = w;
    if (y) |p| p.* = std.math.cast(c_int, @abs(h)) orelse return 0;
    return 1;
}

pub extern "c" fn stbi_image_free(retval_from_stbi_load: ?*anyopaque) void;
