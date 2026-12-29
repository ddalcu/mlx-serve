//! Shared limits, error set, and header metadata for the pure-Zig WebP decoder.
const std = @import("std");

pub const max_decode_edge: u32 = 16384;
pub const max_decode_pixels: u64 = 64 * 1024 * 1024;

pub const Error = error{
    InvalidHeader,
    UnsupportedFormat,
    Truncated,
    CorruptBitstream,
    DimensionsTooLarge,
    BufferTooSmall,
    OutOfMemory,
};

pub const Format = enum {
    vp8,
    vp8l,
    vp8x,
};

pub const ImageInfo = struct {
    width: u32,
    height: u32,
    has_alpha: bool,
    is_animated: bool,
    format: Format,
};

pub const Dims = struct {
    width: u32,
    height: u32,
};

pub const Vp8lHeader = struct {
    width: u32,
    height: u32,
    has_alpha: bool,
};

pub const PixelFormat = enum {
    rgb,
    rgba,

    pub fn channels(self: PixelFormat) usize {
        return switch (self) {
            .rgb => 3,
            .rgba => 4,
        };
    }
};

pub fn checkedPixelCount(width: u32, height: u32) Error!usize {
    if (width == 0 or height == 0) return error.InvalidHeader;
    if (width > max_decode_edge or height > max_decode_edge) return error.DimensionsTooLarge;
    const pixels: u64 = @as(u64, width) * @as(u64, height);
    if (pixels > max_decode_pixels) return error.DimensionsTooLarge;
    return std.math.cast(usize, pixels) orelse error.DimensionsTooLarge;
}

pub fn checkedOutBytes(width: u32, height: u32, fmt: PixelFormat) Error!usize {
    const pixels = try checkedPixelCount(width, height);
    return std.math.mul(usize, pixels, fmt.channels()) catch error.DimensionsTooLarge;
}

pub fn readU16LE(bytes: []const u8) u16 {
    return @as(u16, bytes[0]) | (@as(u16, bytes[1]) << 8);
}

pub fn readU24LE(bytes: []const u8) u32 {
    return @as(u32, bytes[0]) | (@as(u32, bytes[1]) << 8) | (@as(u32, bytes[2]) << 16);
}

pub fn readU32LE(bytes: []const u8) u32 {
    return @as(u32, bytes[0]) |
        (@as(u32, bytes[1]) << 8) |
        (@as(u32, bytes[2]) << 16) |
        (@as(u32, bytes[3]) << 24);
}
