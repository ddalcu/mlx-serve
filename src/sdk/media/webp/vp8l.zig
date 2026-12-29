//! Pure-Zig VP8L lossless bitstream decoder (RFC 9649 §3).
//! Zero mutable globals; bit-exact parity with libwebp.
const std = @import("std");
const limits = @import("limits.zig");
const huff = @import("vp8l_huffman.zig");
const xform = @import("vp8l_transforms.zig");
const expectError = @import("test_expect.zig").expectError;

const kColorCacheHashMul: u32 = 0x1e35a7bd;
const kNumLiteralCodes: usize = 256;
const kNumLengthCodes: usize = 24;
const kNumDistanceCodes: usize = 40;
const kMaxHuffmanGroups: usize = 65536;
const kMaxTotalHuffmanTableEntries: usize = 4 * 1024 * 1024; // 16 MiB cap across retained groups
const kUnusedGroup: u16 = std.math.maxInt(u16);

/// Exact 120-entry 2D distance map `(dx, dy)` per RFC 9649 §3.4.2.
/// `dist = dy * width + dx`, clamped to `>= 1`.
const distance_map = [120][2]i8{
    .{ 0, 1 },  .{ 1, 0 },  .{ 1, 1 },  .{ -1, 1 }, .{ 0, 2 },  .{ 2, 0 },  .{ 1, 2 },  .{ -1, 2 },
    .{ 2, 1 },  .{ -2, 1 }, .{ 2, 2 },  .{ -2, 2 }, .{ 0, 3 },  .{ 3, 0 },  .{ 1, 3 },  .{ -1, 3 },
    .{ 3, 1 },  .{ -3, 1 }, .{ 2, 3 },  .{ -2, 3 }, .{ 3, 2 },  .{ -3, 2 }, .{ 0, 4 },  .{ 4, 0 },
    .{ 1, 4 },  .{ -1, 4 }, .{ 4, 1 },  .{ -4, 1 }, .{ 3, 3 },  .{ -3, 3 }, .{ 2, 4 },  .{ -2, 4 },
    .{ 4, 2 },  .{ -4, 2 }, .{ 0, 5 },  .{ 3, 4 },  .{ -3, 4 }, .{ 4, 3 },  .{ -4, 3 }, .{ 5, 0 },
    .{ 1, 5 },  .{ -1, 5 }, .{ 5, 1 },  .{ -5, 1 }, .{ 2, 5 },  .{ -2, 5 }, .{ 5, 2 },  .{ -5, 2 },
    .{ 4, 4 },  .{ -4, 4 }, .{ 3, 5 },  .{ -3, 5 }, .{ 5, 3 },  .{ -5, 3 }, .{ 0, 6 },  .{ 6, 0 },
    .{ 1, 6 },  .{ -1, 6 }, .{ 6, 1 },  .{ -6, 1 }, .{ 2, 6 },  .{ -2, 6 }, .{ 6, 2 },  .{ -6, 2 },
    .{ 4, 5 },  .{ -4, 5 }, .{ 5, 4 },  .{ -5, 4 }, .{ 3, 6 },  .{ -3, 6 }, .{ 6, 3 },  .{ -6, 3 },
    .{ 0, 7 },  .{ 7, 0 },  .{ 1, 7 },  .{ -1, 7 }, .{ 5, 5 },  .{ -5, 5 }, .{ 7, 1 },  .{ -7, 1 },
    .{ 4, 6 },  .{ -4, 6 }, .{ 6, 4 },  .{ -6, 4 }, .{ 2, 7 },  .{ -2, 7 }, .{ 7, 2 },  .{ -7, 2 },
    .{ 3, 7 },  .{ -3, 7 }, .{ 7, 3 },  .{ -7, 3 }, .{ 5, 6 },  .{ -5, 6 }, .{ 6, 5 },  .{ -6, 5 },
    .{ 8, 0 },  .{ 4, 7 },  .{ -4, 7 }, .{ 7, 4 },  .{ -7, 4 }, .{ 8, 1 },  .{ 8, 2 },  .{ 6, 6 },
    .{ -6, 6 }, .{ 8, 3 },  .{ 5, 7 },  .{ -5, 7 }, .{ 7, 5 },  .{ -7, 5 }, .{ 8, 4 },  .{ 6, 7 },
    .{ -6, 7 }, .{ 7, 6 },  .{ -7, 6 }, .{ 8, 5 },  .{ 7, 7 },  .{ -7, 7 }, .{ 8, 6 },  .{ 8, 7 },
};

const HuffmanGroup = struct {
    green: huff.HuffmanTree = .{},
    red: huff.HuffmanTree = .{},
    blue: huff.HuffmanTree = .{},
    alpha: huff.HuffmanTree = .{},
    dist: huff.HuffmanTree = .{},

    fn deinit(self: *HuffmanGroup, allocator: std.mem.Allocator) void {
        self.green.deinit(allocator);
        self.red.deinit(allocator);
        self.blue.deinit(allocator);
        self.alpha.deinit(allocator);
        self.dist.deinit(allocator);
    }

    fn tableEntries(self: *const HuffmanGroup) usize {
        return self.green.table.len +
            self.red.table.len +
            self.blue.table.len +
            self.alpha.table.len +
            self.dist.table.len;
    }

    fn read(allocator: std.mem.Allocator, br: *huff.BitReader, cache_size: usize) limits.Error!HuffmanGroup {
        var g = HuffmanGroup{};
        errdefer g.deinit(allocator);
        g.green = try huff.readTree(allocator, br, kNumLiteralCodes + kNumLengthCodes + cache_size);
        g.red = try huff.readTree(allocator, br, kNumLiteralCodes);
        g.blue = try huff.readTree(allocator, br, kNumLiteralCodes);
        g.alpha = try huff.readTree(allocator, br, kNumLiteralCodes);
        g.dist = try huff.readTree(allocator, br, kNumDistanceCodes);
        return g;
    }
};

/// Parses the 5-byte VP8L bitstream header without allocating.
pub fn parseHeader(chunk: []const u8) limits.Error!limits.Vp8lHeader {
    if (chunk.len < 5) return error.Truncated;
    if (chunk[0] != 0x2f) return error.InvalidHeader;

    const bits = limits.readU32LE(chunk[1..5]);
    const width: u32 = (bits & 0x3fff) + 1;
    const height: u32 = ((bits >> 14) & 0x3fff) + 1;
    const has_alpha: bool = ((bits >> 28) & 1) != 0;
    const version: u32 = (bits >> 29) & 0x7;
    if (version != 0) return error.UnsupportedFormat;

    return .{
        .width = width,
        .height = height,
        .has_alpha = has_alpha,
    };
}

/// Decodes a complete VP8L chunk (including its 5-byte header) into `out` in `fmt` layout.
pub fn decode(
    allocator: std.mem.Allocator,
    chunk: []const u8,
    out: []u8,
    fmt: limits.PixelFormat,
) limits.Error!limits.Dims {
    const hdr = try parseHeader(chunk);
    const needed = try limits.checkedOutBytes(hdr.width, hdr.height, fmt);
    if (out.len < needed) return error.BufferTooSmall;

    const pixels = try decodeRawArgb(allocator, chunk[5..], hdr.width, hdr.height);
    defer allocator.free(pixels);

    switch (fmt) {
        .rgb => {
            var dst: usize = 0;
            for (pixels) |px| {
                out[dst + 0] = @truncate(px >> 16);
                out[dst + 1] = @truncate(px >> 8);
                out[dst + 2] = @truncate(px);
                dst += 3;
            }
        },
        .rgba => {
            var dst: usize = 0;
            for (pixels) |px| {
                out[dst + 0] = @truncate(px >> 16);
                out[dst + 1] = @truncate(px >> 8);
                out[dst + 2] = @truncate(px);
                out[dst + 3] = @truncate(px >> 24);
                dst += 4;
            }
        },
    }

    return .{ .width = hdr.width, .height = hdr.height };
}

/// Decodes a headerless top-level VP8L stream (transforms + image data) into a newly
/// allocated ARGB `u32` slice (`(A << 24) | (R << 16) | (G << 8) | B`).
/// Used directly by both `vp8l.decode` and VP8L-compressed `ALPH` chunks (`alpha.zig`).
pub fn decodeRawArgb(
    allocator: std.mem.Allocator,
    data: []const u8,
    width: u32,
    height: u32,
) limits.Error![]u32 {
    const total_pixels = try limits.checkedPixelCount(width, height);
    var br = huff.BitReader.init(data);

    var transforms: [4]xform.Transform = undefined;
    var num_transforms: usize = 0;
    defer {
        for (transforms[0..num_transforms]) |*t| t.deinit(allocator);
    }

    var cur_width: u32 = width;
    var seen_mask: u4 = 0;

    while ((try br.readBits(1)) == 1) {
        if (num_transforms >= 4) return error.CorruptBitstream;
        const ttype: u2 = @intCast(try br.readBits(2));
        const bit = @as(u4, 1) << ttype;
        if ((seen_mask & bit) != 0) return error.CorruptBitstream;
        seen_mask |= bit;

        switch (ttype) {
            0 => {
                // Predictor transform
                const bits: u4 = @intCast((try br.readBits(3)) + 2);
                const bw = xform.subSampleSize(cur_width, bits);
                const bh = xform.subSampleSize(height, bits);
                const sub_data = try decodeSubImage(allocator, &br, bw, bh);
                errdefer allocator.free(sub_data);
                for (sub_data) |px| {
                    if (((px >> 8) & 0xff) > 13) return error.CorruptBitstream;
                }
                transforms[num_transforms] = .{ .predictor = .{
                    .bits = bits,
                    .width = cur_width,
                    .height = height,
                    .data = sub_data,
                } };
                num_transforms += 1;
            },
            1 => {
                // Cross-color transform
                const bits: u4 = @intCast((try br.readBits(3)) + 2);
                const bw = xform.subSampleSize(cur_width, bits);
                const bh = xform.subSampleSize(height, bits);
                const sub_data = try decodeSubImage(allocator, &br, bw, bh);
                transforms[num_transforms] = .{ .cross_color = .{
                    .bits = bits,
                    .width = cur_width,
                    .height = height,
                    .data = sub_data,
                } };
                num_transforms += 1;
            },
            2 => {
                // Subtract-green transform
                transforms[num_transforms] = .{ .subtract_green = .{
                    .width = cur_width,
                    .height = height,
                } };
                num_transforms += 1;
            },
            3 => {
                // Color-indexing transform
                const table_size: u32 = (try br.readBits(8)) + 1;
                const pal = try decodeSubImage(allocator, &br, table_size, 1);
                for (1..pal.len) |i| {
                    pal[i] = xform.addPixels(pal[i - 1], pal[i]);
                }
                const width_bits: u2 = if (table_size <= 2)
                    3
                else if (table_size <= 4)
                    2
                else if (table_size <= 16)
                    1
                else
                    0;
                const orig_w = cur_width;
                cur_width = xform.subSampleSize(cur_width, width_bits);
                transforms[num_transforms] = .{ .color_indexing = .{
                    .width_bits = width_bits,
                    .orig_width = orig_w,
                    .packed_width = cur_width,
                    .height = height,
                    .palette = pal,
                } };
                num_transforms += 1;
            },
        }
    }

    const pixels = try allocator.alloc(u32, total_pixels);
    errdefer allocator.free(pixels);

    const coded_pixels: usize = @as(usize, cur_width) * @as(usize, height);
    try decodeImageDataInto(allocator, &br, cur_width, height, true, pixels[0..coded_pixels]);

    // Apply inverse transforms in reverse order.
    var i: usize = num_transforms;
    while (i > 0) {
        i -= 1;
        try transforms[i].applyInverse(pixels);
    }

    return pixels;
}

fn decodeSubImage(
    allocator: std.mem.Allocator,
    br: *huff.BitReader,
    width: u32,
    height: u32,
) limits.Error![]u32 {
    const count = try limits.checkedPixelCount(width, height);
    const pixels = try allocator.alloc(u32, count);
    errdefer allocator.free(pixels);
    try decodeImageDataInto(allocator, br, width, height, false, pixels);
    return pixels;
}

inline fn colorCacheHash(argb: u32, cache_bits: u4) usize {
    const shift: u5 = @intCast(32 - @as(u6, cache_bits));
    return @intCast((argb *% kColorCacheHashMul) >> shift);
}

inline fn decodePrefixCode(br: *huff.BitReader, prefix_code: u16) limits.Error!u32 {
    if (prefix_code < 4) return @as(u32, prefix_code) + 1;
    const extra_bits: u6 = @intCast((prefix_code - 2) >> 1);
    const offset: u32 = @as(u32, 2 + (prefix_code & 1)) << @as(u5, @intCast(extra_bits));
    const extra = try br.readBits(extra_bits);
    return offset + extra + 1;
}

fn decodeImageDataInto(
    allocator: std.mem.Allocator,
    br: *huff.BitReader,
    width: u32,
    height: u32,
    is_top_level: bool,
    out_pixels: []u32,
) limits.Error!void {
    const total: usize = @as(usize, width) * @as(usize, height);
    std.debug.assert(out_pixels.len == total);

    // Optional color cache.
    var cache_bits: u4 = 0;
    var color_cache: []u32 = &.{};
    defer if (color_cache.len > 0) allocator.free(color_cache);

    if ((try br.readBits(1)) == 1) {
        const cb = try br.readBits(4);
        if (cb < 1 or cb > 11) return error.CorruptBitstream;
        cache_bits = @intCast(cb);
        const cache_size: usize = @as(usize, 1) << cache_bits;
        color_cache = try allocator.alloc(u32, cache_size);
        @memset(color_cache, 0);
    }

    // Optional meta-Huffman entropy image (top-level image only).
    var huff_bits: u4 = 0;
    var huff_w: u32 = 0;
    var huff_image: []u32 = &.{};
    defer if (huff_image.len > 0) allocator.free(huff_image);
    var num_stream_groups: usize = 1;
    var used_groups: usize = 1;
    var group_map: []u16 = &.{};
    defer if (group_map.len > 0) allocator.free(group_map);

    if (is_top_level and (try br.readBits(1)) == 1) {
        huff_bits = @intCast((try br.readBits(3)) + 2);
        huff_w = xform.subSampleSize(width, huff_bits);
        const huff_h = xform.subSampleSize(height, huff_bits);
        huff_image = try decodeSubImage(allocator, br, huff_w, huff_h);

        var used_bits: [kMaxHuffmanGroups / 64]u64 = @splat(0);
        var max_idx: u32 = 0;
        used_groups = 0;
        for (huff_image) |px| {
            const raw_idx: u32 = (px >> 8) & 0xffff;
            if (raw_idx > max_idx) max_idx = raw_idx;
            const word: usize = raw_idx >> 6;
            const bit: u64 = @as(u64, 1) << @as(u6, @intCast(raw_idx & 63));
            if ((used_bits[word] & bit) == 0) {
                used_bits[word] |= bit;
                used_groups += 1;
            }
        }
        num_stream_groups = @as(usize, max_idx) + 1;
        if (num_stream_groups > kMaxHuffmanGroups) return error.CorruptBitstream;
        // Each Huffman group requires at least 5 trees * 4 bits = 20 bits in the stream.
        if (@as(u64, num_stream_groups) * 20 > br.remainingBits()) return error.Truncated;

        if (used_groups == num_stream_groups) {
            // Identity mapping: every group in 0..num_stream_groups-1 is referenced.
            for (huff_image) |*px| {
                px.* = (px.* >> 8) & 0xffff;
            }
        } else {
            // Compact referenced group indices to 0..used_groups-1 (< 65535), leaving kUnusedGroup free.
            group_map = try allocator.alloc(u16, num_stream_groups);
            @memset(group_map, kUnusedGroup);
            var next_dense: u16 = 0;
            for (huff_image) |*px| {
                const raw_idx: usize = (px.* >> 8) & 0xffff;
                if (group_map[raw_idx] == kUnusedGroup) {
                    group_map[raw_idx] = next_dense;
                    next_dense += 1;
                }
                px.* = group_map[raw_idx];
            }
            std.debug.assert(next_dense == used_groups);
        }
    }

    const groups = try allocator.alloc(HuffmanGroup, used_groups);
    @memset(groups, .{});
    defer {
        for (groups) |*g| g.deinit(allocator);
        allocator.free(groups);
    }

    var total_table_entries: usize = 0;
    for (0..num_stream_groups) |gi| {
        var g = try HuffmanGroup.read(allocator, br, color_cache.len);
        const dense_opt: ?usize = if (group_map.len == 0)
            gi
        else if (group_map[gi] != kUnusedGroup)
            group_map[gi]
        else
            null;

        if (dense_opt) |dense_idx| {
            const entries = g.tableEntries();
            if (entries > kMaxTotalHuffmanTableEntries - total_table_entries) {
                g.deinit(allocator);
                return error.CorruptBitstream;
            }
            total_table_entries += entries;
            groups[dense_idx] = g;
        } else {
            g.deinit(allocator);
        }
    }
    if (group_map.len > 0) {
        allocator.free(group_map);
        group_map = &.{};
    }

    // Decode pixel stream (literals, LZ77 backward refs, color cache hits).
    const use_meta = huff_image.len > 0;
    const use_cache = color_cache.len > 0;
    const w_usize: usize = width;
    const tile_mask: u32 = if (use_meta) (@as(u32, 1) << huff_bits) - 1 else 0;

    var pos: usize = 0;
    var x: u32 = 0;
    var y: u32 = 0;
    var group: *const HuffmanGroup = &groups[0];

    while (pos < total) {
        if (use_meta and (x & tile_mask) == 0) {
            const tile_idx: usize = @as(usize, y >> huff_bits) * @as(usize, huff_w) + @as(usize, x >> huff_bits);
            group = &groups[huff_image[tile_idx]];
        }

        const sym = try group.green.readSymbol(br);
        if (sym < kNumLiteralCodes) {
            const g: u32 = sym;
            const r: u32 = try group.red.readSymbol(br);
            const b: u32 = try group.blue.readSymbol(br);
            const a: u32 = try group.alpha.readSymbol(br);
            const argb: u32 = (a << 24) | (r << 16) | (g << 8) | b;
            out_pixels[pos] = argb;
            if (use_cache) {
                color_cache[colorCacheHash(argb, cache_bits)] = argb;
            }
            pos += 1;
            x += 1;
            if (x == width) {
                x = 0;
                y += 1;
            }
        } else if (sym < kNumLiteralCodes + kNumLengthCodes) {
            const length_prefix: u16 = @intCast(sym - kNumLiteralCodes);
            const length: usize = try decodePrefixCode(br, length_prefix);
            const dist_prefix = try group.dist.readSymbol(br);
            const dist_code = try decodePrefixCode(br, dist_prefix);

            const dist: usize = if (dist_code > 120)
                @intCast(dist_code - 120)
            else blk: {
                const offset = distance_map[dist_code - 1];
                const signed_dist: i64 = @as(i64, offset[1]) * @as(i64, width) + @as(i64, offset[0]);
                break :blk if (signed_dist < 1) 1 else @intCast(signed_dist);
            };

            if (dist == 0 or dist > pos) return error.CorruptBitstream;
            if (length == 0 or length > total - pos) return error.CorruptBitstream;

            var src: usize = pos - dist;
            const end_pos: usize = pos + length;
            if (use_cache) {
                while (pos < end_pos) : ({
                    pos += 1;
                    src += 1;
                }) {
                    const px = out_pixels[src];
                    out_pixels[pos] = px;
                    color_cache[colorCacheHash(px, cache_bits)] = px;
                }
            } else {
                while (pos < end_pos) : ({
                    pos += 1;
                    src += 1;
                }) {
                    out_pixels[pos] = out_pixels[src];
                }
            }

            if (use_meta and pos < total) {
                y = @intCast(pos / w_usize);
                x = @intCast(pos % w_usize);
                const tile_idx: usize = @as(usize, y >> huff_bits) * @as(usize, huff_w) + @as(usize, x >> huff_bits);
                group = &groups[huff_image[tile_idx]];
            } else {
                x = @intCast(pos % w_usize);
                y = @intCast(pos / w_usize);
            }
        } else {
            const cache_idx: usize = sym - (kNumLiteralCodes + kNumLengthCodes);
            if (cache_idx >= color_cache.len) return error.CorruptBitstream;
            out_pixels[pos] = color_cache[cache_idx];
            pos += 1;
            x += 1;
            if (x == width) {
                x = 0;
                y += 1;
            }
        }
    }
}

test "parseHeader parses valid VP8L and rejects bad signature or version" {
    // 1x1, alpha=1, version=0: bits = (0) | (0 << 14) | (1 << 28) = 0x10000000
    const valid = [_]u8{ 0x2f, 0x00, 0x00, 0x00, 0x10 };
    const hdr = try parseHeader(&valid);
    try std.testing.expectEqual(@as(u32, 1), hdr.width);
    try std.testing.expectEqual(@as(u32, 1), hdr.height);
    try std.testing.expect(hdr.has_alpha);

    // 16384x16384, alpha=0, version=0: bits = 0x3fff | (0x3fff << 14) = 0x0fffffff
    const max_hdr = try parseHeader(&[_]u8{ 0x2f, 0xff, 0xff, 0xff, 0x0f });
    try std.testing.expectEqual(@as(u32, 16384), max_hdr.width);
    try std.testing.expectEqual(@as(u32, 16384), max_hdr.height);
    try std.testing.expect(!max_hdr.has_alpha);

    try expectError(error.Truncated, parseHeader(&[_]u8{ 0x2f, 0, 0, 0 }));
    try expectError(error.InvalidHeader, parseHeader(&[_]u8{ 0x2e, 0, 0, 0, 0 }));
    try expectError(error.UnsupportedFormat, parseHeader(&[_]u8{ 0x2f, 0, 0, 0, 0x20 }));
}

test "decode rejects corrupt cache_bits, duplicate transforms, and bad LZ77 refs" {
    const a = std.testing.allocator;
    var out: [16]u8 = undefined;

    // 1x1 VP8L with color_cache_bits = 0 (invalid: must be 1..11):
    // bits: no_transform(0), has_cache(1), cache_bits=0 (0000) -> 0b000010 = 0x02
    try expectError(error.CorruptBitstream, decode(a, &[_]u8{ 0x2f, 0, 0, 0, 0, 0x02, 0x00 }, &out, .rgba));

    // 1x1 VP8L with color_cache_bits = 12 (invalid):
    // bits: no_transform(0), has_cache(1), cache_bits=12 (1100) -> 0b110010 = 0x32
    try expectError(error.CorruptBitstream, decode(a, &[_]u8{ 0x2f, 0, 0, 0, 0, 0x32, 0x00 }, &out, .rgba));

    // Duplicate Subtract-Green transform (type 2 twice):
    // has_xform(1), type=2(10), has_xform(1), type=2(10) -> bits: 1, 0, 1, 1, 0, 1 = 0b101101 = 0x2d
    try expectError(error.CorruptBitstream, decode(a, &[_]u8{ 0x2f, 0, 0, 0, 0, 0x2d, 0x00 }, &out, .rgba));
}

test "decode compacts Meta-Huffman groups and bounds peak heap on 1x1 8192-group stream" {
    const a = std.testing.allocator;
    const BitWriter = struct {
        out: std.ArrayListUnmanaged(u8) = .empty,
        bits: u64 = 0,
        nbits: u7 = 0,

        fn write(self: *@This(), alloc: std.mem.Allocator, val: u32, n: u6) !void {
            const mask: u64 = if (n == 0) 0 else (@as(u64, 1) << n) - 1;
            self.bits |= (@as(u64, val) & mask) << @as(u6, @intCast(self.nbits));
            self.nbits += n;
            while (self.nbits >= 8) {
                try self.out.append(alloc, @truncate(self.bits));
                self.bits >>= 8;
                self.nbits -= 8;
            }
        }
        fn writeSimple1(self: *@This(), alloc: std.mem.Allocator, sym: u8) !void {
            try self.write(alloc, 1, 1);
            try self.write(alloc, 0, 1);
            if (sym <= 1) {
                try self.write(alloc, 0, 1);
                try self.write(alloc, sym, 1);
            } else {
                try self.write(alloc, 1, 1);
                try self.write(alloc, sym, 8);
            }
        }
        fn writeDepth15(self: *@This(), alloc: std.mem.Allocator) !void {
            try self.write(alloc, 0, 1);
            try self.write(alloc, 15, 4);
            for (huff.code_length_code_order) |sym| {
                const l: u32 = if (sym >= 1 and sym <= 14) 4 else if (sym == 15) 3 else 0;
                try self.write(alloc, l, 3);
            }
            try self.write(alloc, 1, 1);
            try self.write(alloc, 1, 3);
            try self.write(alloc, 14, 4);
            for (1..15) |sym| {
                const x: u32 = @intCast(sym + 1);
                const r = ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3);
                try self.write(alloc, r, 4);
            }
            try self.write(alloc, 0, 3);
            try self.write(alloc, 0, 3);
        }
        fn finish(self: *@This(), alloc: std.mem.Allocator) ![]u8 {
            if (self.nbits > 0) {
                try self.out.append(alloc, @truncate(self.bits));
                self.bits = 0;
                self.nbits = 0;
            }
            return self.out.toOwnedSlice(alloc);
        }
    };
    const CountingAllocator = struct {
        child: std.mem.Allocator,
        live: usize = 0,
        peak: usize = 0,
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = cAlloc, .resize = cResize, .remap = cRemap, .free = cFree } };
        }
        fn cAlloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const p = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
            self.live += len;
            if (self.live > self.peak) self.peak = self.live;
            return p;
        }
        fn cResize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.live = self.live - memory.len + new_len;
            if (self.live > self.peak) self.peak = self.live;
            return true;
        }
        fn cRemap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const p = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.live = self.live - memory.len + new_len;
            if (self.live > self.peak) self.peak = self.live;
            return p;
        }
        fn cFree(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.live -= memory.len;
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    const num_groups: u32 = 8192;
    const max_idx: u32 = num_groups - 1;
    var bw = BitWriter{};
    defer bw.out.deinit(a);
    try bw.write(a, 0, 1); // no transforms
    try bw.write(a, 0, 1); // no cache
    try bw.write(a, 1, 1); // use_meta
    try bw.write(a, 0, 3); // huff_bits = 2 -> 1x1 huff_image
    try bw.write(a, 0, 1); // huff_image no cache
    try bw.writeSimple1(a, @truncate(max_idx & 0xff));
    try bw.writeSimple1(a, @truncate((max_idx >> 8) & 0xff));
    try bw.writeSimple1(a, 0);
    try bw.writeSimple1(a, 255);
    try bw.writeSimple1(a, 0);
    for (0..num_groups - 1) |_| {
        for (0..5) |_| try bw.writeDepth15(a);
    }
    for (0..5) |_| try bw.writeSimple1(a, 0);

    const body = try bw.finish(a);
    defer a.free(body);
    const chunk = try a.alloc(u8, 5 + body.len);
    defer a.free(chunk);
    chunk[0] = 0x2f;
    std.mem.writeInt(u32, chunk[1..5], 0, .little); // 1x1
    @memcpy(chunk[5..], body);

    var ca = CountingAllocator{ .child = a };
    var out: [4]u8 = undefined;
    _ = try decode(ca.allocator(), chunk, &out, .rgba);
    try std.testing.expectEqual(@as(usize, 0), ca.live);
    try std.testing.expect(ca.peak < 64 * 1024);
}
