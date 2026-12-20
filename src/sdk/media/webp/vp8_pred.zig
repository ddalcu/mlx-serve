//! RFC 6386 §12 VP8 intra predictors (16x16 luma, 8x8 chroma, and 4x4 subblock).
//! Pure-Zig, zero mutable globals, exact RFC 6386 §12.3 B_PRED above-right rule.
const std = @import("std");
const tables = @import("vp8_tables.zig");

pub const YMode = tables.YMode;
pub const UvMode = tables.UvMode;
pub const BMode = tables.BMode;

pub inline fn clamp255(v: i32) u8 {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return @intCast(v);
}

inline fn avg2(a: u8, b: u8) u8 {
    return @intCast((@as(u32, a) + @as(u32, b) + 1) >> 1);
}

inline fn avg3(a: u8, b: u8, c: u8) u8 {
    return @intCast((@as(u32, a) + 2 * @as(u32, b) + @as(u32, c) + 2) >> 2);
}

/// Predict a 16x16 luma macroblock (for `mode != .b_pred`).
pub fn predict16x16(dst: []u8, stride: usize, mb_x: usize, mb_y: usize, mode: YMode) void {
    const x0 = mb_x * 16;
    const y0 = mb_y * 16;
    switch (mode) {
        .dc_pred => predictDcNxN(16, dst, stride, x0, y0),
        .v_pred => predictVNxN(16, dst, stride, x0, y0),
        .h_pred => predictHNxN(16, dst, stride, x0, y0),
        .tm_pred => predictTmNxN(16, dst, stride, x0, y0),
        .b_pred => unreachable,
    }
}

/// Predict an 8x8 chroma macroblock (U or V).
pub fn predict8x8(dst: []u8, stride: usize, mb_x: usize, mb_y: usize, mode: UvMode) void {
    const x0 = mb_x * 8;
    const y0 = mb_y * 8;
    switch (mode) {
        .dc_pred => predictDcNxN(8, dst, stride, x0, y0),
        .v_pred => predictVNxN(8, dst, stride, x0, y0),
        .h_pred => predictHNxN(8, dst, stride, x0, y0),
        .tm_pred => predictTmNxN(8, dst, stride, x0, y0),
    }
}

fn predictDcNxN(comptime n: usize, dst: []u8, stride: usize, x0: usize, y0: usize) void {
    const shift_one: u5 = if (n == 16) 4 else 3;
    const shift_both: u5 = shift_one + 1;

    const dc: u8 = blk: {
        if (x0 == 0 and y0 == 0) break :blk 128;
        if (y0 == 0) {
            var sum: u32 = n >> 1;
            for (0..n) |r| sum += dst[(y0 + r) * stride + x0 - 1];
            break :blk @intCast(sum >> shift_one);
        }
        if (x0 == 0) {
            var sum: u32 = n >> 1;
            const above_row = (y0 - 1) * stride + x0;
            for (0..n) |c| sum += dst[above_row + c];
            break :blk @intCast(sum >> shift_one);
        }
        var sum: u32 = n;
        const above_row = (y0 - 1) * stride + x0;
        for (0..n) |i| {
            sum += dst[above_row + i];
            sum += dst[(y0 + i) * stride + x0 - 1];
        }
        break :blk @intCast(sum >> shift_both);
    };

    for (0..n) |r| {
        const row_off = (y0 + r) * stride + x0;
        @memset(dst[row_off .. row_off + n], dc);
    }
}

fn predictVNxN(comptime n: usize, dst: []u8, stride: usize, x0: usize, y0: usize) void {
    if (y0 == 0) {
        for (0..n) |r| {
            const row_off = (y0 + r) * stride + x0;
            @memset(dst[row_off .. row_off + n], 127);
        }
        return;
    }
    const above = dst[(y0 - 1) * stride + x0 .. (y0 - 1) * stride + x0 + n];
    for (0..n) |r| {
        const row_off = (y0 + r) * stride + x0;
        @memcpy(dst[row_off .. row_off + n], above);
    }
}

fn predictHNxN(comptime n: usize, dst: []u8, stride: usize, x0: usize, y0: usize) void {
    if (x0 == 0) {
        for (0..n) |r| {
            const row_off = (y0 + r) * stride + x0;
            @memset(dst[row_off .. row_off + n], 129);
        }
        return;
    }
    for (0..n) |r| {
        const row_off = (y0 + r) * stride + x0;
        const left_val = dst[row_off - 1];
        @memset(dst[row_off .. row_off + n], left_val);
    }
}

fn predictTmNxN(comptime n: usize, dst: []u8, stride: usize, x0: usize, y0: usize) void {
    const tl: i32 = if (y0 == 0) 127 else if (x0 == 0) 129 else dst[(y0 - 1) * stride + x0 - 1];
    var top: [n]i32 = undefined;
    if (y0 == 0) {
        @memset(&top, 127);
    } else {
        const above_off = (y0 - 1) * stride + x0;
        for (0..n) |c| top[c] = dst[above_off + c];
    }

    for (0..n) |r| {
        const row_off = (y0 + r) * stride + x0;
        const left_val: i32 = if (x0 == 0) 129 else dst[row_off - 1];
        const base = left_val - tl;
        for (0..n) |c| {
            dst[row_off + c] = clamp255(base + top[c]);
        }
    }
}

/// Predict a 4x4 luma subblock `(bx, by)` inside macroblock `(mb_x, mb_y)`.
/// Implements the exact RFC 6386 §12.3 above-right `A[4..7]` rule for `bx == 3`.
pub fn predict4x4(
    dst: []u8,
    stride: usize,
    mb_w: usize,
    mb_x: usize,
    mb_y: usize,
    bx: usize,
    by: usize,
    mode: BMode,
) void {
    const x = mb_x * 16 + bx * 4;
    const y = mb_y * 16 + by * 4;

    const p: u8 = if (y == 0) 127 else if (x == 0) 129 else dst[(y - 1) * stride + x - 1];

    var a: [8]u8 = undefined;
    if (y == 0) {
        a[0..4].* = .{ 127, 127, 127, 127 };
    } else {
        const above_off = (y - 1) * stride + x;
        a[0..4].* = dst[above_off..][0..4].*;
    }

    if (bx < 3) {
        if (y == 0) {
            a[4..8].* = .{ 127, 127, 127, 127 };
        } else {
            const above_right_off = (y - 1) * stride + x + 4;
            a[4..8].* = dst[above_right_off..][0..4].*;
        }
    } else {
        // RFC 6386 §12.3: right-edge subblocks (3, 7, 11, 15) all take A[4..7]
        // from the macroblock's above-right row (-1, 16..19), replicated from
        // (-1, 15) for the rightmost macroblock, or 127 on the top MB row.
        if (mb_y == 0) {
            a[4..8].* = .{ 127, 127, 127, 127 };
        } else {
            const mb_above_row = (mb_y * 16 - 1) * stride;
            if (mb_x + 1 < mb_w) {
                const ar_off = mb_above_row + (mb_x + 1) * 16;
                a[4..8].* = dst[ar_off..][0..4].*;
            } else {
                const edge = dst[mb_above_row + mb_x * 16 + 15];
                a[4..8].* = .{ edge, edge, edge, edge };
            }
        }
    }

    var l: [4]u8 = undefined;
    if (x == 0) {
        l = .{ 129, 129, 129, 129 };
    } else {
        for (0..4) |r| l[r] = dst[(y + r) * stride + x - 1];
    }

    const e = [9]u8{ l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3] };
    var b: [4][4]u8 = undefined;

    switch (mode) {
        .b_dc_pred => {
            var sum: u32 = 4;
            for (0..4) |i| sum += @as(u32, a[i]) + @as(u32, l[i]);
            const v: u8 = @intCast(sum >> 3);
            for (0..4) |r| b[r] = .{ v, v, v, v };
        },
        .b_tm_pred => {
            const pi: i32 = p;
            for (0..4) |r| {
                const base: i32 = @as(i32, l[r]) - pi;
                for (0..4) |c| {
                    b[r][c] = clamp255(base + @as(i32, a[c]));
                }
            }
        },
        .b_ve_pred => {
            const row = [4]u8{
                avg3(p, a[0], a[1]),
                avg3(a[0], a[1], a[2]),
                avg3(a[1], a[2], a[3]),
                avg3(a[2], a[3], a[4]),
            };
            for (0..4) |r| b[r] = row;
        },
        .b_he_pred => {
            const r0 = avg3(p, l[0], l[1]);
            const r1 = avg3(l[0], l[1], l[2]);
            const r2 = avg3(l[1], l[2], l[3]);
            const r3 = avg3(l[2], l[3], l[3]);
            b[0] = .{ r0, r0, r0, r0 };
            b[1] = .{ r1, r1, r1, r1 };
            b[2] = .{ r2, r2, r2, r2 };
            b[3] = .{ r3, r3, r3, r3 };
        },
        .b_ld_pred => {
            const d0 = avg3(a[0], a[1], a[2]);
            const d1 = avg3(a[1], a[2], a[3]);
            const d2 = avg3(a[2], a[3], a[4]);
            const d3 = avg3(a[3], a[4], a[5]);
            const d4 = avg3(a[4], a[5], a[6]);
            const d5 = avg3(a[5], a[6], a[7]);
            const d6 = avg3(a[6], a[7], a[7]);
            b[0] = .{ d0, d1, d2, d3 };
            b[1] = .{ d1, d2, d3, d4 };
            b[2] = .{ d2, d3, d4, d5 };
            b[3] = .{ d3, d4, d5, d6 };
        },
        .b_rd_pred => {
            const d0 = avg3(e[0], e[1], e[2]);
            const d1 = avg3(e[1], e[2], e[3]);
            const d2 = avg3(e[2], e[3], e[4]);
            const d3 = avg3(e[3], e[4], e[5]);
            const d4 = avg3(e[4], e[5], e[6]);
            const d5 = avg3(e[5], e[6], e[7]);
            const d6 = avg3(e[6], e[7], e[8]);
            b[0] = .{ d3, d4, d5, d6 };
            b[1] = .{ d2, d3, d4, d5 };
            b[2] = .{ d1, d2, d3, d4 };
            b[3] = .{ d0, d1, d2, d3 };
        },
        .b_vr_pred => {
            const p0 = avg2(e[4], e[5]);
            const p1 = avg2(e[5], e[6]);
            const p2 = avg2(e[6], e[7]);
            const p3 = avg2(e[7], e[8]);
            const p4 = avg3(e[3], e[4], e[5]);
            const p5 = avg3(e[4], e[5], e[6]);
            const p6 = avg3(e[5], e[6], e[7]);
            const p7 = avg3(e[6], e[7], e[8]);
            const p8 = avg3(e[2], e[3], e[4]);
            const p9 = avg3(e[1], e[2], e[3]);
            b[0] = .{ p0, p1, p2, p3 };
            b[1] = .{ p4, p5, p6, p7 };
            b[2] = .{ p8, p0, p1, p2 };
            b[3] = .{ p9, p4, p5, p6 };
        },
        .b_vl_pred => {
            const p0 = avg2(a[0], a[1]);
            const p1 = avg2(a[1], a[2]);
            const p2 = avg2(a[2], a[3]);
            const p3 = avg2(a[3], a[4]);
            const p4 = avg3(a[0], a[1], a[2]);
            const p5 = avg3(a[1], a[2], a[3]);
            const p6 = avg3(a[2], a[3], a[4]);
            const p7 = avg3(a[3], a[4], a[5]);
            const p8 = avg3(a[4], a[5], a[6]);
            const p9 = avg3(a[5], a[6], a[7]);
            b[0] = .{ p0, p1, p2, p3 };
            b[1] = .{ p4, p5, p6, p7 };
            b[2] = .{ p1, p2, p3, p8 };
            b[3] = .{ p5, p6, p7, p9 };
        },
        .b_hd_pred => {
            const p0 = avg2(e[3], e[4]);
            const p1 = avg3(e[3], e[4], e[5]);
            const p2 = avg3(e[4], e[5], e[6]);
            const p3 = avg3(e[5], e[6], e[7]);
            const p4 = avg2(e[2], e[3]);
            const p5 = avg3(e[2], e[3], e[4]);
            const p6 = avg2(e[1], e[2]);
            const p7 = avg3(e[1], e[2], e[3]);
            const p8 = avg2(e[0], e[1]);
            const p9 = avg3(e[0], e[1], e[2]);
            b[0] = .{ p0, p1, p2, p3 };
            b[1] = .{ p4, p5, p0, p1 };
            b[2] = .{ p6, p7, p4, p5 };
            b[3] = .{ p8, p9, p6, p7 };
        },
        .b_hu_pred => {
            const p0 = avg2(l[0], l[1]);
            const p1 = avg3(l[0], l[1], l[2]);
            const p2 = avg2(l[1], l[2]);
            const p3 = avg3(l[1], l[2], l[3]);
            const p4 = avg2(l[2], l[3]);
            const p5 = avg3(l[2], l[3], l[3]);
            const p6 = l[3];
            b[0] = .{ p0, p1, p2, p3 };
            b[1] = .{ p2, p3, p4, p5 };
            b[2] = .{ p4, p5, p6, p6 };
            b[3] = .{ p6, p6, p6, p6 };
        },
    }

    for (0..4) |r| {
        const row_off = (y + r) * stride + x;
        dst[row_off..][0..4].* = b[r];
    }
}

test "B_PRED above-right rule for bx == 3, by > 0 uses macroblock above-right row" {
    const stride: usize = 32;
    var plane: [32 * 32]u8 = @splat(10);
    // Set row 15 cols 16..19 (macroblock (0,1)'s above-right pixels) to 200
    plane[15 * stride + 16] = 200;
    plane[15 * stride + 17] = 200;
    plane[15 * stride + 18] = 200;
    plane[15 * stride + 19] = 200;
    // Set row 19 cols 16..19 (NOT yet reconstructed in scan order) to 50 as poison
    plane[19 * stride + 16] = 50;
    plane[19 * stride + 17] = 50;
    plane[19 * stride + 18] = 50;
    plane[19 * stride + 19] = 50;
    // Set above row of subblock (bx=3, by=1) inside MB (0,1) to 100
    for (12..16) |c| plane[19 * stride + c] = 100;

    predict4x4(&plane, stride, 2, 0, 1, 3, 1, .b_ld_pred);
    // Bottom-right pixel B[3][3] = avg3(A[6], A[7], A[7]) must come from 200, not 50!
    try std.testing.expectEqual(@as(u8, 200), plane[23 * stride + 15]);
}
