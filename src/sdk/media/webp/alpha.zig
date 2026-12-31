//! WebP `ALPH` chunk decoder (RFC 9649 §2.7.2).
//! Supports raw and VP8L-compressed alpha planes with none, horizontal, vertical, and gradient filters.
//! Zero mutable globals.
const std = @import("std");
const limits = @import("limits.zig");
const vp8l = @import("vp8l.zig");
const expectError = @import("test_expect.zig").expectError;

/// Decodes an `ALPH` chunk payload into a newly allocated `width * height` alpha plane.
/// Caller owns the returned slice and frees it with `allocator.free`.
pub fn decode(
    allocator: std.mem.Allocator,
    chunk: []const u8,
    width: u32,
    height: u32,
) limits.Error![]u8 {
    const total_pixels = try limits.checkedPixelCount(width, height);
    if (chunk.len < 1) return error.Truncated;

    const hdr = chunk[0];
    const compression: u2 = @truncate(hdr & 0x3);
    const filter: u2 = @truncate((hdr >> 2) & 0x3);
    const preproc: u2 = @truncate((hdr >> 4) & 0x3);
    const reserved: u2 = @truncate((hdr >> 6) & 0x3);

    if (reserved != 0 or preproc > 1) return error.InvalidHeader;

    const out = try allocator.alloc(u8, total_pixels);
    errdefer allocator.free(out);

    switch (compression) {
        0 => {
            // Uncompressed raw alpha bytes.
            const payload = chunk[1..];
            if (payload.len < total_pixels) return error.Truncated;
            @memcpy(out, payload[0..total_pixels]);
        },
        1 => {
            // Headerless VP8L lossless bitstream; alpha stored in the green channel.
            const argb = try vp8l.decodeRawArgb(allocator, chunk[1..], width, height);
            defer allocator.free(argb);
            for (argb, 0..) |px, i| {
                out[i] = @truncate(px >> 8);
            }
        },
        2, 3 => return error.UnsupportedFormat,
    }

    unfilterInPlace(out, width, height, filter);
    return out;
}

fn unfilterInPlace(out: []u8, width: u32, height: u32, filter: u2) void {
    const w: usize = width;
    const h: usize = height;

    switch (filter) {
        0 => {}, // None
        1 => {
            // Horizontal filter (RFC 9649 §2.7.2 / libwebp HorizontalUnfilter_C):
            // Row 0 starts with pred = 0; row y > 0 starts with pred = prev_row[0].
            for (1..w) |x| {
                out[x] +%= out[x - 1];
            }
            for (1..h) |y| {
                const row = y * w;
                const prev = (y - 1) * w;
                out[row] +%= out[prev];
                for (1..w) |x| {
                    out[row + x] +%= out[row + x - 1];
                }
            }
        },
        2 => {
            // Vertical filter (RFC 9649 §2.7.2 / libwebp VerticalUnfilter_C):
            // Row 0 uses left neighbor; row y > 0 uses top neighbor.
            for (1..w) |x| {
                out[x] +%= out[x - 1];
            }
            for (1..h) |y| {
                const row = y * w;
                const prev = (y - 1) * w;
                for (0..w) |x| {
                    out[row + x] +%= out[prev + x];
                }
            }
        },
        3 => {
            // Gradient filter: clamp(L + T - TL, 0, 255).
            for (1..w) |x| {
                out[x] +%= out[x - 1];
            }
            for (1..h) |y| {
                const row = y * w;
                const prev = (y - 1) * w;
                out[row] +%= out[prev];
                for (1..w) |x| {
                    const a: i32 = out[row + x - 1];
                    const b: i32 = out[prev + x];
                    const c: i32 = out[prev + x - 1];
                    const pred: u8 = @intCast(std.math.clamp(a + b - c, 0, 255));
                    out[row + x] +%= pred;
                }
            }
        },
    }
}

test "ALPH raw decode with none, horizontal, vertical, and gradient filters" {
    const a = std.testing.allocator;

    // 2x2 expected alpha plane: [10, 20; 30, 50]
    const expected = [_]u8{ 10, 20, 30, 50 };

    // Filter 0 (none): raw bytes match expected
    const raw_none = [_]u8{ 0x00, 10, 20, 30, 50 };
    const d0 = try decode(a, &raw_none, 2, 2);
    defer a.free(d0);
    try std.testing.expectEqualSlices(u8, &expected, d0);

    // Filter 1 (horizontal): row0=[10, 20-10=10], row1=[30-10=20, 50-30=20]
    const raw_h = [_]u8{ 0x04, 10, 10, 20, 20 };
    const d1 = try decode(a, &raw_h, 2, 2);
    defer a.free(d1);
    try std.testing.expectEqualSlices(u8, &expected, d1);

    // Filter 2 (vertical): row0=[10, 20-10=10], row1=[30-10=20, 50-20=30]
    const raw_v = [_]u8{ 0x08, 10, 10, 20, 30 };
    const d2 = try decode(a, &raw_v, 2, 2);
    defer a.free(d2);
    try std.testing.expectEqualSlices(u8, &expected, d2);

    // Filter 3 (gradient): row0=[10, 10], row1=[30-10=20, 50-clamp(30+20-10)=10]
    const raw_g = [_]u8{ 0x0c, 10, 10, 20, 10 };
    const d3 = try decode(a, &raw_g, 2, 2);
    defer a.free(d3);
    try std.testing.expectEqualSlices(u8, &expected, d3);

    // Reject invalid compression, reserved bits, and truncated payload.
    try expectError(error.UnsupportedFormat, decode(a, &[_]u8{ 0x02, 0, 0, 0, 0 }, 2, 2));
    try expectError(error.InvalidHeader, decode(a, &[_]u8{ 0x40, 0, 0, 0, 0 }, 2, 2));
    try expectError(error.Truncated, decode(a, &[_]u8{ 0x00, 1, 2 }, 2, 2));
}
