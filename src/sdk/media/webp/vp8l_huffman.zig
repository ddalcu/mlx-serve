//! VP8L LSB-first bit reader and canonical prefix-code (Huffman) decoder (RFC 9649 §3).
//! Zero mutable globals; all tables are `const` or allocator-owned per decode.
const std = @import("std");
const limits = @import("limits.zig");
const expectError = @import("test_expect.zig").expectError;

pub const max_code_length: u8 = 15;
pub const max_code_length_code_bits: u8 = 7;
pub const root_table_bits: u4 = 8;

/// Order in which code-length-code lengths appear in the VP8L bitstream (RFC 9649 §3.5.2.2).
pub const code_length_code_order = [19]u8{
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

/// Bounds-checked LSB-first bit reader backed by a 64-bit accumulator.
/// Peeking past the last byte sees zero-padded upper bits; consuming bits
/// strictly past `data.len * 8` returns `error.Truncated`.
pub const BitReader = struct {
    data: []const u8,
    pos: usize = 0,
    buf: u64 = 0,
    bits: u7 = 0,

    pub fn init(data: []const u8) BitReader {
        var br = BitReader{ .data = data };
        br.fill();
        return br;
    }

    pub inline fn fill(self: *BitReader) void {
        while (self.bits <= 56 and self.pos < self.data.len) {
            self.buf |= @as(u64, self.data[self.pos]) << @as(u6, @intCast(self.bits));
            self.bits += 8;
            self.pos += 1;
        }
    }

    /// Number of unread real bits remaining in the underlying slice.
    pub fn remainingBits(self: *const BitReader) u64 {
        const unread_bytes: u64 = self.data.len - self.pos;
        return unread_bytes * 8 + @as(u64, self.bits);
    }

    /// Reads `n` bits (0..32) LSB-first, returning `error.Truncated` on EOF.
    pub inline fn readBits(self: *BitReader, n: u6) limits.Error!u32 {
        if (n == 0) return 0;
        if (self.bits < n) self.fill();
        if (self.bits < n) return error.Truncated;
        const mask: u64 = (@as(u64, 1) << n) - 1;
        const val: u32 = @intCast(self.buf & mask);
        self.buf >>= n;
        self.bits -= n;
        return val;
    }

    /// Consumes `n` bits (0..32) already peeked from `self.buf`.
    pub inline fn dropBits(self: *BitReader, n: u6) limits.Error!void {
        if (n == 0) return;
        if (self.bits < n) self.fill();
        if (self.bits < n) return error.Truncated;
        self.buf >>= n;
        self.bits -= n;
    }
};

pub const TableEntry = struct {
    /// Decoded symbol (when `is_subtable == false`) or index into `table` (when `true`).
    value: u16,
    /// Code length in bits (when `is_subtable == false`) or subtable width in bits (when `true`).
    bits: u8,
    is_subtable: bool,
};

pub const HuffmanTree = struct {
    table: []TableEntry = &.{},
    root_bits: u4 = 0,
    single_sym: u16 = 0,
    is_single: bool = false,

    pub fn deinit(self: *HuffmanTree, allocator: std.mem.Allocator) void {
        if (self.table.len > 0) {
            allocator.free(self.table);
        }
        self.* = .{};
    }

    pub inline fn readSymbol(self: *const HuffmanTree, br: *BitReader) limits.Error!u16 {
        if (self.is_single) return self.single_sym;
        if (br.bits < max_code_length) br.fill();
        const root_mask: u64 = (@as(u64, 1) << self.root_bits) - 1;
        const entry = self.table[@intCast(br.buf & root_mask)];
        if (!entry.is_subtable) {
            try br.dropBits(@intCast(entry.bits));
            return entry.value;
        }
        try br.dropBits(@as(u6, self.root_bits));
        const sub_mask: u64 = (@as(u64, 1) << @as(u6, @intCast(entry.bits))) - 1;
        const sub_idx: usize = @as(usize, entry.value) + @as(usize, @intCast(br.buf & sub_mask));
        const sub_entry = self.table[sub_idx];
        try br.dropBits(@intCast(sub_entry.bits));
        return sub_entry.value;
    }
};

inline fn bitReverse(code: u32, nbits: u5) u32 {
    const rev16: u16 = @bitReverse(@as(u16, @intCast(code)));
    return @as(u32, rev16 >> @as(u4, @intCast(16 - @as(u5, nbits))));
}

/// Builds a 2-level canonical prefix-code lookup table from `code_lengths`.
/// - Rejects empty trees (0 non-zero symbols), code lengths > `max_bits`,
///   over-subscribed trees, and incomplete trees (when >= 2 symbols).
/// - Single-symbol trees allocate 0 bytes and decode consuming 0 bits (per RFC 9649 / libwebp).
pub fn buildTree(
    allocator: std.mem.Allocator,
    code_lengths: []const u8,
    max_bits: u8,
) limits.Error!HuffmanTree {
    std.debug.assert(max_bits <= max_code_length);
    if (code_lengths.len == 0 or code_lengths.len > 65535) return error.CorruptBitstream;

    var counts: [16]u32 = @splat(0);
    var max_len: u8 = 0;
    var total_syms: u32 = 0;
    var last_sym: u16 = 0;

    for (code_lengths, 0..) |len, sym| {
        if (len == 0) continue;
        if (len > max_bits) return error.CorruptBitstream;
        counts[len] += 1;
        if (len > max_len) max_len = len;
        total_syms += 1;
        last_sym = @intCast(sym);
    }

    if (total_syms == 0) return error.CorruptBitstream;
    if (total_syms == 1) {
        return .{
            .table = &.{},
            .root_bits = 0,
            .single_sym = last_sym,
            .is_single = true,
        };
    }

    // Validate exact Kraft sum for complete prefix code (u64 avoids shift overflow for any alphabet).
    var space: u64 = @as(u64, 1) << @as(u6, @intCast(max_len));
    for (1..@as(usize, max_len) + 1) |len| {
        const shift: u6 = @intCast(max_len - @as(u8, @intCast(len)));
        const needed: u64 = @as(u64, counts[len]) << shift;
        if (needed > space) return error.CorruptBitstream;
        space -= needed;
    }
    if (space != 0) return error.CorruptBitstream;

    // Assign canonical MSB-first starting code per length.
    var next_code: [16]u32 = @splat(0);
    var running_code: u32 = 0;
    for (1..@as(usize, max_len) + 1) |len| {
        next_code[len] = running_code;
        running_code = (running_code + counts[len]) << 1;
    }

    const rbits: u4 = @intCast(@min(max_len, @as(u8, root_table_bits)));
    const root_size: usize = @as(usize, 1) << rbits;

    // Determine secondary subtable widths (only needed when max_len > root_table_bits).
    var sub_widths: [256]u8 = @splat(0);
    if (max_len > root_table_bits) {
        var tmp_code = next_code;
        for (code_lengths) |len| {
            if (len <= root_table_bits) continue;
            const c = tmp_code[len];
            tmp_code[len] += 1;
            const sub_len: u8 = len - root_table_bits;
            const prefix = c >> @as(u5, @intCast(sub_len));
            const rev_prefix = bitReverse(prefix, root_table_bits);
            if (sub_len > sub_widths[rev_prefix]) {
                sub_widths[rev_prefix] = sub_len;
            }
        }
    }

    var total_size: usize = root_size;
    if (max_len > root_table_bits) {
        for (sub_widths[0..root_size]) |w| {
            if (w > 0) {
                total_size += @as(usize, 1) << @as(u4, @intCast(w));
            }
        }
    }
    if (total_size > 65535) return error.CorruptBitstream;

    const table = try allocator.alloc(TableEntry, total_size);
    errdefer allocator.free(table);
    @memset(table, .{ .value = 0, .bits = 0, .is_subtable = false });

    // Place subtable pointers in primary table.
    if (max_len > root_table_bits) {
        var next_sub: usize = root_size;
        for (0..root_size) |p| {
            const w = sub_widths[p];
            if (w > 0) {
                table[p] = .{
                    .value = @intCast(next_sub),
                    .bits = w,
                    .is_subtable = true,
                };
                next_sub += @as(usize, 1) << @as(u4, @intCast(w));
            }
        }
    }

    // Populate primary and secondary entries.
    for (code_lengths, 0..) |len, sym| {
        if (len == 0) continue;
        const c = next_code[len];
        next_code[len] += 1;
        if (len <= rbits) {
            const rev = bitReverse(c, @intCast(len));
            const step: usize = @as(usize, 1) << @as(u4, @intCast(len));
            var idx: usize = rev;
            while (idx < root_size) : (idx += step) {
                table[idx] = .{
                    .value = @intCast(sym),
                    .bits = len,
                    .is_subtable = false,
                };
            }
        } else {
            const sub_len: u8 = len - root_table_bits;
            const prefix = c >> @as(u5, @intCast(sub_len));
            const rev_prefix = bitReverse(prefix, root_table_bits);
            const suffix = c & ((@as(u32, 1) << @as(u5, @intCast(sub_len))) - 1);
            const rev_suffix = bitReverse(suffix, @intCast(sub_len));

            const root_entry = table[rev_prefix];
            const sub_base: usize = root_entry.value;
            const sub_size: usize = @as(usize, 1) << @as(u4, @intCast(root_entry.bits));
            const step: usize = @as(usize, 1) << @as(u4, @intCast(sub_len));
            var idx: usize = rev_suffix;
            while (idx < sub_size) : (idx += step) {
                table[sub_base + idx] = .{
                    .value = @intCast(sym),
                    .bits = sub_len,
                    .is_subtable = false,
                };
            }
        }
    }

    return .{
        .table = table,
        .root_bits = rbits,
        .single_sym = 0,
        .is_single = false,
    };
}

/// Reads one VP8L Huffman tree (simple or normal) from `br` for `alphabet_size` symbols.
pub fn readTree(
    allocator: std.mem.Allocator,
    br: *BitReader,
    alphabet_size: usize,
) limits.Error!HuffmanTree {
    if (alphabet_size == 0 or alphabet_size > 2328) return error.CorruptBitstream;

    const is_simple = try br.readBits(1);
    if (is_simple == 1) {
        const num_symbols = (try br.readBits(1)) + 1;
        const is_first_8bits = try br.readBits(1);
        const sym0 = try br.readBits(if (is_first_8bits == 1) 8 else 1);
        if (sym0 >= alphabet_size) return error.CorruptBitstream;

        if (num_symbols == 1) {
            return .{
                .table = &.{},
                .root_bits = 0,
                .single_sym = @intCast(sym0),
                .is_single = true,
            };
        }

        const sym1 = try br.readBits(8);
        if (sym1 >= alphabet_size) return error.CorruptBitstream;

        // RFC 9649 §3.7.2.1.1 & libwebp: duplicate symbol collapses to a 0-bit tree;
        // distinct symbols follow canonical order (bit 0 -> min, bit 1 -> max).
        if (sym0 == sym1) {
            return .{
                .table = &.{},
                .root_bits = 0,
                .single_sym = @intCast(sym0),
                .is_single = true,
            };
        }

        const lo: u16 = @intCast(@min(sym0, sym1));
        const hi: u16 = @intCast(@max(sym0, sym1));
        const table = try allocator.alloc(TableEntry, 2);
        table[0] = .{ .value = lo, .bits = 1, .is_subtable = false };
        table[1] = .{ .value = hi, .bits = 1, .is_subtable = false };
        return .{
            .table = table,
            .root_bits = 1,
            .single_sym = 0,
            .is_single = false,
        };
    }

    // Normal prefix code: first decode code-length-code tree.
    const num_code_lengths: usize = (try br.readBits(4)) + 4;
    if (num_code_lengths > code_length_code_order.len) return error.CorruptBitstream;

    var cl_code_lengths: [19]u8 = @splat(0);
    for (0..num_code_lengths) |i| {
        cl_code_lengths[code_length_code_order[i]] = @intCast(try br.readBits(3));
    }

    var cl_tree = try buildTree(allocator, &cl_code_lengths, max_code_length_code_bits);
    defer cl_tree.deinit(allocator);

    var max_symbol: usize = alphabet_size;
    if ((try br.readBits(1)) == 1) {
        const length_nbits: u6 = @intCast(2 + 2 * (try br.readBits(3)));
        max_symbol = 2 + @as(usize, try br.readBits(length_nbits));
        if (max_symbol > alphabet_size) return error.CorruptBitstream;
    }

    var code_lengths_buf: [2328]u8 = @splat(0);
    const code_lengths = code_lengths_buf[0..alphabet_size];

    var prev_code_len: u8 = 8; // kDefaultCodeLength per RFC 9649 §3.5.2.2
    var symbol: usize = 0;
    while (symbol < alphabet_size) {
        if (max_symbol == 0) break;
        max_symbol -= 1;

        const code_len = try cl_tree.readSymbol(br);
        if (code_len < 16) {
            code_lengths[symbol] = @intCast(code_len);
            symbol += 1;
            if (code_len != 0) prev_code_len = @intCast(code_len);
        } else {
            const use_prev = (code_len == 16);
            const slot: usize = code_len - 16;
            const k_extra_bits = [3]u6{ 2, 3, 7 };
            const k_repeat_offset = [3]usize{ 3, 3, 11 };
            const extra_bits = k_extra_bits[slot];
            const repeat_offset = k_repeat_offset[slot];
            const repeat = @as(usize, try br.readBits(extra_bits)) + repeat_offset;
            if (repeat > alphabet_size - symbol) return error.CorruptBitstream;
            const fill_len: u8 = if (use_prev) prev_code_len else 0;
            @memset(code_lengths[symbol .. symbol + repeat], fill_len);
            symbol += repeat;
        }
    }

    return buildTree(allocator, code_lengths, max_code_length);
}

test "BitReader LSB ordering and strict EOF detection" {
    const data = [_]u8{ 0b10110100, 0b01011001 };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 0b100), try br.readBits(3));
    try std.testing.expectEqual(@as(u32, 0b10110), try br.readBits(5));
    try std.testing.expectEqual(@as(u32, 0b01011001), try br.readBits(8));
    try expectError(error.Truncated, br.readBits(1));
}

test "HuffmanTree canonical 2-level decode and Kraft validation" {
    const a = std.testing.allocator;

    // Valid deep tree (lengths up to 10 bits -> exercises secondary subtable).
    // Kraft sum: 1/2 + 1/4 + 1/8 + 1/16 + 1/32 + 1/64 + 1/128 + 1/256 + 1/512 + 2/1024 = 1.
    const lens = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10 };
    var tree = try buildTree(a, &lens, max_code_length);
    defer tree.deinit(a);

    // Sym 0 -> 0 (1b); Sym 9 -> 1111111110 (10b, LSB-first: bits 0..8 = 1, bit 9 = 0);
    // Sym 10 -> 1111111111 (10b).
    // Pack: sym0(0), sym9(0b0_111111111), sym10(0b1_111111111) = 21 bits:
    // bit0=0, bits1..9=1, bit10=0, bits11..20=1 -> 0b1111111111_0_111111111_0 = 0x1ffbf_e
    const stream = [_]u8{ 0xfe, 0xfb, 0x1f };
    var br = BitReader.init(&stream);
    try std.testing.expectEqual(@as(u16, 0), try tree.readSymbol(&br));
    try std.testing.expectEqual(@as(u16, 9), try tree.readSymbol(&br));
    try std.testing.expectEqual(@as(u16, 10), try tree.readSymbol(&br));

    // Reject empty, incomplete, over-subscribed, and >max_bits trees.
    try expectError(error.CorruptBitstream, buildTree(a, &[_]u8{ 0, 0, 0 }, 15));
    try expectError(error.CorruptBitstream, buildTree(a, &[_]u8{ 2, 2, 0 }, 15));
    try expectError(error.CorruptBitstream, buildTree(a, &[_]u8{ 1, 1, 1 }, 15));
    try expectError(error.CorruptBitstream, buildTree(a, &[_]u8{ 16, 1 }, 15));
}

test "readTree simple 2-symbol canonical sorting (sym0 > sym1) and duplicate collapse (sym0 == sym1)" {
    const a = std.testing.allocator;

    // Simple 2-symbol code: is_simple(1)=1, num_syms-1(1)=1, is_first_8bits(1)=1,
    // sym0=200 (0xc8), sym1=50 (0x32), followed by payload bits 0 then 1.
    // Total 3 + 8 + 8 + 2 = 21 bits LSB-first:
    // bits 0..2 = 0b111, bits 3..10 = 200, bits 11..18 = 50, bit 19 = 0, bit 20 = 1.
    const val1: u32 = 0b111 | (@as(u32, 200) << 3) | (@as(u32, 50) << 11) | (0 << 19) | (1 << 20);
    const bytes1 = [_]u8{ @truncate(val1), @truncate(val1 >> 8), @truncate(val1 >> 16) };
    var br1 = BitReader.init(&bytes1);
    var t1 = try readTree(a, &br1, 256);
    defer t1.deinit(a);
    try std.testing.expect(!t1.is_single);
    try std.testing.expectEqual(@as(u16, 50), try t1.readSymbol(&br1)); // bit 0 -> min(200, 50)
    try std.testing.expectEqual(@as(u16, 200), try t1.readSymbol(&br1)); // bit 1 -> max(200, 50)

    // Duplicate simple 2-symbol code: sym0=42, sym1=42 -> must collapse to 0-bit single-symbol tree.
    const val2: u32 = 0b111 | (@as(u32, 42) << 3) | (@as(u32, 42) << 11) | (1 << 19);
    const bytes2 = [_]u8{ @truncate(val2), @truncate(val2 >> 8), @truncate(val2 >> 16) };
    var br2 = BitReader.init(&bytes2);
    var t2 = try readTree(a, &br2, 256);
    defer t2.deinit(a);
    try std.testing.expect(t2.is_single);
    const before_bits = br2.remainingBits();
    try std.testing.expectEqual(@as(u16, 42), try t2.readSymbol(&br2));
    try std.testing.expectEqual(before_bits, br2.remainingBits());
}
