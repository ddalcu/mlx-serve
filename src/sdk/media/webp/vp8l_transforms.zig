//! VP8L inverse image transforms (RFC 9649 §3.3):
//! Predictor (modes 0–13), Cross-Color, Subtract-Green, and Color-Indexing (1/2/4/8-bit).
//! Zero mutable globals.
const std = @import("std");
const limits = @import("limits.zig");

pub const Transform = union(enum) {
    predictor: Predictor,
    cross_color: CrossColor,
    subtract_green: SubtractGreen,
    color_indexing: ColorIndexing,

    pub const Predictor = struct {
        bits: u4,
        width: u32,
        height: u32,
        data: []u32,
    };

    pub const CrossColor = struct {
        bits: u4,
        width: u32,
        height: u32,
        data: []u32,
    };

    pub const SubtractGreen = struct {
        width: u32,
        height: u32,
    };

    pub const ColorIndexing = struct {
        width_bits: u2,
        orig_width: u32,
        packed_width: u32,
        height: u32,
        palette: []u32,
    };

    pub fn deinit(self: *Transform, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .predictor => |p| allocator.free(p.data),
            .cross_color => |c| allocator.free(c.data),
            .subtract_green => {},
            .color_indexing => |ci| allocator.free(ci.palette),
        }
    }

    pub fn applyInverse(self: *const Transform, pixels: []u32) limits.Error!void {
        switch (self.*) {
            .predictor => |p| try applyPredictorInverse(pixels, p),
            .cross_color => |c| applyCrossColorInverse(pixels, c),
            .subtract_green => |s| applySubtractGreenInverse(pixels, s),
            .color_indexing => |ci| applyColorIndexingInverse(pixels, ci),
        }
    }
};

/// Ceiling division by `1 << bits` (exact VP8L `VP8LSubSampleSize`).
pub inline fn subSampleSize(size: u32, bits: u4) u32 {
    if (bits == 0) return size;
    const add: u64 = (@as(u64, 1) << bits) - 1;
    return @intCast((@as(u64, size) + add) >> bits);
}

/// Per-channel mod-256 addition of two ARGB `u32` words (no cross-channel carry).
pub inline fn addPixels(a: u32, b: u32) u32 {
    const a_and_g = (a & 0xff00ff00) +% (b & 0xff00ff00);
    const r_and_b = (a & 0x00ff00ff) +% (b & 0x00ff00ff);
    return (a_and_g & 0xff00ff00) | (r_and_b & 0x00ff00ff);
}

inline fn average2(a: u32, b: u32) u32 {
    return (((a ^ b) & 0xfefefefe) >> 1) +% (a & b);
}

inline fn sub3(a: i32, b: i32, c: i32) i32 {
    const pa: i32 = @intCast(@abs(b - c));
    const pb: i32 = @intCast(@abs(a - c));
    return pa - pb;
}

inline fn selectPredictor(left: u32, top: u32, top_left: u32) u32 {
    const pa_minus_pb =
        sub3(@intCast((left >> 24) & 0xff), @intCast((top >> 24) & 0xff), @intCast((top_left >> 24) & 0xff)) +
        sub3(@intCast((left >> 16) & 0xff), @intCast((top >> 16) & 0xff), @intCast((top_left >> 16) & 0xff)) +
        sub3(@intCast((left >> 8) & 0xff), @intCast((top >> 8) & 0xff), @intCast((top_left >> 8) & 0xff)) +
        sub3(@intCast(left & 0xff), @intCast(top & 0xff), @intCast(top_left & 0xff));
    return if (pa_minus_pb < 0) left else top;
}

inline fn clampByte(v: i32) u32 {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return @intCast(v);
}

inline fn clampAddSubtractFull(a: u32, b: u32, c: u32) u32 {
    const ch3 = clampByte(@as(i32, @intCast((a >> 24) & 0xff)) + @as(i32, @intCast((b >> 24) & 0xff)) - @as(i32, @intCast((c >> 24) & 0xff)));
    const ch2 = clampByte(@as(i32, @intCast((a >> 16) & 0xff)) + @as(i32, @intCast((b >> 16) & 0xff)) - @as(i32, @intCast((c >> 16) & 0xff)));
    const ch1 = clampByte(@as(i32, @intCast((a >> 8) & 0xff)) + @as(i32, @intCast((b >> 8) & 0xff)) - @as(i32, @intCast((c >> 8) & 0xff)));
    const ch0 = clampByte(@as(i32, @intCast(a & 0xff)) + @as(i32, @intCast(b & 0xff)) - @as(i32, @intCast(c & 0xff)));
    return (ch3 << 24) | (ch2 << 16) | (ch1 << 8) | ch0;
}

inline fn clampAddSubtractHalfChan(a: i32, b: i32) u32 {
    // Matches C `(a - b) / 2` (truncation toward zero) in libwebp.
    return clampByte(a + @divTrunc(a - b, 2));
}

inline fn clampAddSubtractHalf(a: u32, b: u32) u32 {
    const ch3 = clampAddSubtractHalfChan(@intCast((a >> 24) & 0xff), @intCast((b >> 24) & 0xff));
    const ch2 = clampAddSubtractHalfChan(@intCast((a >> 16) & 0xff), @intCast((b >> 16) & 0xff));
    const ch1 = clampAddSubtractHalfChan(@intCast((a >> 8) & 0xff), @intCast((b >> 8) & 0xff));
    const ch0 = clampAddSubtractHalfChan(@intCast(a & 0xff), @intCast(b & 0xff));
    return (ch3 << 24) | (ch2 << 16) | (ch1 << 8) | ch0;
}

fn applyPredictorInverse(pixels: []u32, p: Transform.Predictor) limits.Error!void {
    const w: usize = p.width;
    const h: usize = p.height;
    if (w == 0 or h == 0) return;

    // Validate all tile modes upfront.
    for (p.data) |tile_px| {
        if (((tile_px >> 8) & 0xff) > 13) return error.CorruptBitstream;
    }

    // (0, 0) uses opaque black 0xff000000.
    pixels[0] = addPixels(pixels[0], 0xff000000);

    // Top row (y == 0, x > 0) uses Left.
    for (1..w) |x| {
        pixels[x] = addPixels(pixels[x], pixels[x - 1]);
    }

    const block_w: usize = subSampleSize(p.width, p.bits);
    const shift: u4 = p.bits;

    for (1..h) |y| {
        const row = y * w;
        const upper = (y - 1) * w;

        // Left column (x == 0, y > 0) uses Top.
        pixels[row] = addPixels(pixels[row], pixels[upper]);

        const tile_row = (y >> shift) * block_w;
        for (1..w) |x| {
            const mode: u8 = @truncate(p.data[tile_row + (x >> shift)] >> 8);
            const left = pixels[row + x - 1];
            const top = pixels[upper + x];
            const top_left = pixels[upper + x - 1];
            // RFC 9649 §3.3.1: when x == w - 1, TR wraps to pixels[row + 0] (which is upper + w).
            const top_right = pixels[upper + x + 1];

            const pred: u32 = switch (mode) {
                0 => 0xff000000,
                1 => left,
                2 => top,
                3 => top_right,
                4 => top_left,
                5 => average2(average2(left, top_right), top),
                6 => average2(left, top_left),
                7 => average2(left, top),
                8 => average2(top_left, top),
                9 => average2(top, top_right),
                10 => average2(average2(left, top_left), average2(top, top_right)),
                11 => selectPredictor(left, top, top_left),
                12 => clampAddSubtractFull(left, top, top_left),
                13 => clampAddSubtractHalf(average2(left, top), top_left),
                else => return error.CorruptBitstream,
            };
            pixels[row + x] = addPixels(pixels[row + x], pred);
        }
    }
}

inline fn colorTransformDelta(color_pred: i8, color: u8) i32 {
    const signed_color: i8 = @bitCast(color);
    return (@as(i32, color_pred) * @as(i32, signed_color)) >> 5;
}

fn applyCrossColorInverse(pixels: []u32, c: Transform.CrossColor) void {
    const w: usize = c.width;
    const h: usize = c.height;
    const block_w: usize = subSampleSize(c.width, c.bits);
    const shift: u4 = c.bits;

    for (0..h) |y| {
        const row = y * w;
        const tile_row = (y >> shift) * block_w;
        for (0..w) |x| {
            const tile = c.data[tile_row + (x >> shift)];
            const green_to_red: i8 = @bitCast(@as(u8, @truncate(tile)));
            const green_to_blue: i8 = @bitCast(@as(u8, @truncate(tile >> 8)));
            const red_to_blue: i8 = @bitCast(@as(u8, @truncate(tile >> 16)));

            const argb = pixels[row + x];
            const r: u8 = @truncate(argb >> 16);
            const g: u8 = @truncate(argb >> 8);
            const b: u8 = @truncate(argb);

            const d_gr = colorTransformDelta(green_to_red, g);
            const new_r: u8 = @truncate(@as(u32, @bitCast(@as(i32, r) + d_gr)));
            const d_gb = colorTransformDelta(green_to_blue, g);
            const d_rb = colorTransformDelta(red_to_blue, new_r);
            const new_b: u8 = @truncate(@as(u32, @bitCast(@as(i32, b) + d_gb + d_rb)));

            pixels[row + x] = (argb & 0xff00ff00) | (@as(u32, new_r) << 16) | @as(u32, new_b);
        }
    }
}

fn applySubtractGreenInverse(pixels: []u32, s: Transform.SubtractGreen) void {
    const count = @as(usize, s.width) * @as(usize, s.height);
    for (pixels[0..count]) |*px| {
        const argb = px.*;
        const g: u8 = @truncate(argb >> 8);
        const r: u8 = @as(u8, @truncate(argb >> 16)) +% g;
        const b: u8 = @as(u8, @truncate(argb)) +% g;
        px.* = (argb & 0xff00ff00) | (@as(u32, r) << 16) | @as(u32, b);
    }
}

fn applyColorIndexingInverse(pixels: []u32, ci: Transform.ColorIndexing) void {
    const orig_w: usize = ci.orig_width;
    const packed_w: usize = ci.packed_width;
    const h: usize = ci.height;
    const wbits: u4 = ci.width_bits;
    const bpi: u4 = @as(u4, 8) >> @as(u2, @intCast(wbits));
    const mask: u32 = (@as(u32, 1) << bpi) - 1;
    const sub_mask: usize = (@as(usize, 1) << wbits) - 1;
    const palette = ci.palette;

    // Expand bottom-right to top-left so dst_idx >= src_idx always holds in-place.
    var y: usize = h;
    while (y > 0) {
        y -= 1;
        const dst_row = y * orig_w;
        const src_row = y * packed_w;
        var x: usize = orig_w;
        while (x > 0) {
            x -= 1;
            const packed_px = pixels[src_row + (x >> wbits)];
            const g: u32 = (packed_px >> 8) & 0xff;
            const sub: usize = x & sub_mask;
            const shift: u5 = @intCast(sub * @as(usize, bpi));
            const idx: usize = (g >> shift) & mask;
            pixels[dst_row + x] = if (idx < palette.len) palette[idx] else 0x00000000;
        }
    }
}

test "ColorIndexing inverse handles 1/2/4/8-bit packing and out-of-range indices" {
    // 2-color palette (width_bits = 3 -> 8 pixels/word), width = 10 -> packed_width = 2.
    var palette = [_]u32{ 0xff112233, 0xff445566 };
    // Packed green channels: word0 = 0b10101010 (x=0..7: 0,1,0,1,0,1,0,1), word1 = 0b00000010 (x=8:0, x=9:1)
    var pixels: [10]u32 = @splat(0);
    pixels[0] = 0b10101010 << 8;
    pixels[1] = 0b00000010 << 8;

    const t = Transform{ .color_indexing = .{
        .width_bits = 3,
        .orig_width = 10,
        .packed_width = 2,
        .height = 1,
        .palette = &palette,
    } };
    try t.applyInverse(&pixels);
    for (0..10) |x| {
        try std.testing.expectEqual(palette[x & 1], pixels[x]);
    }

    // Out-of-range index (palette len 3, width_bits = 2, index 3 -> 0x00000000).
    var pal3 = [_]u32{ 0xff010203, 0xff040506, 0xff070809 };
    var px4: [4]u32 = @splat(0);
    px4[0] = ((0) | (1 << 2) | (2 << 4) | (3 << 6)) << 8;
    const t3 = Transform{ .color_indexing = .{
        .width_bits = 2,
        .orig_width = 4,
        .packed_width = 1,
        .height = 1,
        .palette = &pal3,
    } };
    try t3.applyInverse(&px4);
    try std.testing.expectEqual(pal3[0], px4[0]);
    try std.testing.expectEqual(pal3[1], px4[1]);
    try std.testing.expectEqual(pal3[2], px4[2]);
    try std.testing.expectEqual(@as(u32, 0x00000000), px4[3]);
}

test "Predictor mode 13 truncates toward zero and mode 11 breaks ties to Top" {
    // clampAddSubtractHalf: a=10, b=11 -> 10 + trunc(-1/2) = 10 (not 9).
    try std.testing.expectEqual(@as(u32, 10), clampAddSubtractHalfChan(10, 11));
    // selectPredictor tie: L=0xff101010, T=0xff202020, TL=0xff181818 -> pL == pT -> selects Top (RFC 9649 §3.3.1).
    try std.testing.expectEqual(@as(u32, 0xff202020), selectPredictor(0xff101010, 0xff202020, 0xff181818));
}
