//! RFC 6386 §7 VP8 boolean arithmetic decoder.
//! Pure-Zig, bounds-checked, zero mutable globals, zero-UB EOF handling.
const std = @import("std");
const limits = @import("limits.zig");
const expectError = @import("test_expect.zig").expectError;

pub const BoolDecoder = struct {
    buf: []const u8,
    pos: usize,
    range: u32,
    value: u32,
    bit_count: u8,
    overread_bytes: u32,
    eof: bool = false,

    pub fn init(data: []const u8) BoolDecoder {
        if (data.len >= 2) {
            return .{
                .buf = data,
                .pos = 2,
                .range = 255,
                .value = (@as(u32, data[0]) << 8) | @as(u32, data[1]),
                .bit_count = 0,
                .overread_bytes = 0,
            };
        } else if (data.len == 1) {
            return .{
                .buf = data,
                .pos = 1,
                .range = 255,
                .value = @as(u32, data[0]) << 8,
                .bit_count = 0,
                .overread_bytes = 1,
            };
        } else {
            return .{
                .buf = data,
                .pos = 0,
                .range = 255,
                .value = 0,
                .bit_count = 0,
                .overread_bytes = 2,
            };
        }
    }

    pub inline fn isTruncated(self: *const BoolDecoder) bool {
        return self.eof;
    }

    pub inline fn checkOk(self: *const BoolDecoder) limits.Error!void {
        if (self.eof) return error.Truncated;
    }

    /// Decode a single boolean with probability `prob / 256` of being `false` (0).
    pub inline fn readBool(self: *BoolDecoder, prob: u8) bool {
        // Exact libwebp VP8BitReader EOF semantics: the 8-bit comparison window
        // (top byte of `value`) must consist entirely of real bytes from `buf`.
        if (self.overread_bytes > 1 or (self.overread_bytes == 1 and self.bit_count > 0)) {
            self.eof = true;
        }

        const split: u32 = 1 + (((self.range - 1) * @as(u32, prob)) >> 8);
        const big_split: u32 = split << 8;

        const bit: bool = self.value >= big_split;
        if (bit) {
            self.range -= split;
            self.value -= big_split;
        } else {
            self.range = split;
        }

        // Renormalize so `range` stays in [128, 255].
        // Since range is in [1, 254], shift is in [0, 7].
        if (self.range < 128) {
            const shift: u4 = @intCast(@clz(@as(u8, @intCast(self.range))));
            self.range <<= shift;
            const remaining: u4 = @intCast(8 - self.bit_count);
            if (shift >= remaining) {
                self.value <<= remaining;
                if (self.pos < self.buf.len) {
                    self.value |= self.buf[self.pos];
                    self.pos += 1;
                } else {
                    self.overread_bytes +|= 1;
                }
                const extra: u4 = shift - remaining;
                self.value <<= extra;
                self.bit_count = extra;
            } else {
                self.value <<= shift;
                self.bit_count += shift;
            }
        }

        return bit;
    }

    /// Decode an equiprobable bit (`prob == 128`).
    pub inline fn readBit(self: *BoolDecoder) bool {
        return self.readBool(128);
    }

    /// Read an unsigned `n`-bit literal MSB-first (`n` in `0..=31`).
    pub fn readLiteral(self: *BoolDecoder, n: u5) u32 {
        var v: u32 = 0;
        var i: u5 = n;
        while (i > 0) : (i -= 1) {
            v = (v << 1) | @intFromBool(self.readBit());
        }
        return v;
    }

    /// Read a VP8 signed magnitude integer: `n`-bit magnitude followed by 1 sign bit (1 = negative).
    pub fn readSigned(self: *BoolDecoder, n: u5) i32 {
        const mag: i32 = @intCast(self.readLiteral(n));
        return if (self.readBit()) -mag else mag;
    }

    /// Read an optional signed magnitude integer (1-bit present flag, then `readSigned(n)`).
    pub fn readMaybeSigned(self: *BoolDecoder, n: u5) i32 {
        return if (self.readBit()) self.readSigned(n) else 0;
    }

    /// Traverse an RFC 6386 static binary probability tree.
    pub inline fn readTree(self: *BoolDecoder, tree: []const i8, probs: []const u8) u8 {
        var idx: i8 = 0;
        while (true) {
            const node: usize = @intCast(idx);
            const bit: usize = @intFromBool(self.readBool(probs[node >> 1]));
            idx = tree[node + bit];
            if (idx <= 0) return @intCast(-idx);
        }
    }
};

test "BoolDecoder matches bit-by-bit reference renormalization" {
    const sample = [_]u8{ 0x80, 0x55, 0xaa, 0x13, 0xf0, 0x0f, 0x77, 0xc3 };
    const probs = [_]u8{ 128, 1, 255, 64, 192, 128, 17, 240, 128, 128, 33, 211, 128, 99, 155, 2 };

    // Reference byte-by-byte RFC 6386 §7.3 decoder
    var ref_range: u32 = 255;
    var ref_value: u32 = (@as(u32, sample[0]) << 8) | sample[1];
    var ref_pos: usize = 2;
    var ref_bit_count: u8 = 0;

    var dec = BoolDecoder.init(&sample);
    for (probs) |p| {
        const split = 1 + (((ref_range - 1) * @as(u32, p)) >> 8);
        const big_split = split << 8;
        const expected = ref_value >= big_split;
        if (expected) {
            ref_range -= split;
            ref_value -= big_split;
        } else {
            ref_range = split;
        }
        while (ref_range < 128) {
            ref_value <<= 1;
            ref_range <<= 1;
            ref_bit_count += 1;
            if (ref_bit_count == 8) {
                ref_bit_count = 0;
                if (ref_pos < sample.len) {
                    ref_value |= sample[ref_pos];
                    ref_pos += 1;
                }
            }
        }

        const actual = dec.readBool(p);
        try std.testing.expectEqual(expected, actual);
        try std.testing.expectEqual(ref_range, dec.range);
        try std.testing.expectEqual(ref_value, dec.value);
        try std.testing.expectEqual(ref_bit_count, dec.bit_count);
    }
    try dec.checkOk();
}

test "BoolDecoder empty and 1-byte inputs do not panic and report truncation on overrun" {
    var empty = BoolDecoder.init(&.{});
    for (0..64) |_| {
        _ = empty.readBit();
    }
    try std.testing.expect(empty.isTruncated());
    try expectError(error.Truncated, empty.checkOk());

    var one = BoolDecoder.init(&.{0xff});
    try std.testing.expect(one.readBit());
    try one.checkOk();
}
