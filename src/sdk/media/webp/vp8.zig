//! RFC 6386 pure-Zig VP8 lossy keyframe decoder.
//! Supports 1/2/4/8 token partitions, segmentation (abs/delta quant & LF),
//! coeff probability differential updates, skip-coeff, WHT + IDCT4x4,
//! all 16x16/8x8/4x4 intra modes, normal & simple loop filters, and fancy 9:3:3:1 YUV->RGB/RGBA.
//! Zero mutable globals, strict bounds checking, zero leaks.
const std = @import("std");
const limits = @import("limits.zig");
const vp8_bool = @import("vp8_bool.zig");
const tables = @import("vp8_tables.zig");
const pred = @import("vp8_pred.zig");
const filter = @import("vp8_filter.zig");
const yuv = @import("vp8_yuv.zig");
const expectError = @import("test_expect.zig").expectError;

const BoolDecoder = vp8_bool.BoolDecoder;
const YMode = tables.YMode;
const UvMode = tables.UvMode;
const BMode = tables.BMode;

const SegmentHeader = struct {
    enabled: bool = false,
    update_map: bool = false,
    update_data: bool = false,
    abs_mode: bool = false,
    quant_idx: [4]i8 = .{ 0, 0, 0, 0 },
    lf_levels: [4]i8 = .{ 0, 0, 0, 0 },
    tree_probs: [3]u8 = .{ 255, 255, 255 },
};

const DequantFactors = struct {
    y1_dc: i16,
    y1_ac: i16,
    y2_dc: i16,
    y2_ac: i16,
    uv_dc: i16,
    uv_ac: i16,
};

fn clampQ(q: i32) usize {
    return @intCast(std.math.clamp(q, 0, 127));
}

fn buildDequantFactors(
    seg: SegmentHeader,
    base_q: i32,
    y1_dc_delta: i32,
    y2_dc_delta: i32,
    y2_ac_delta: i32,
    uv_dc_delta: i32,
    uv_ac_delta: i32,
) [4]DequantFactors {
    var out: [4]DequantFactors = undefined;
    for (0..4) |i| {
        const q: i32 = if (seg.enabled)
            (if (seg.abs_mode) @as(i32, seg.quant_idx[i]) else base_q + @as(i32, seg.quant_idx[i]))
        else
            base_q;

        const y1_dc = tables.dc_qlookup[clampQ(q + y1_dc_delta)];
        const y1_ac = tables.ac_qlookup[clampQ(q)];
        const y2_dc = tables.dc_qlookup[clampQ(q + y2_dc_delta)] * 2;
        var y2_ac: i32 = @divTrunc(@as(i32, tables.ac_qlookup[clampQ(q + y2_ac_delta)]) * 155, 100);
        if (y2_ac < 8) y2_ac = 8;
        var uv_dc = tables.dc_qlookup[clampQ(q + uv_dc_delta)];
        if (uv_dc > 132) uv_dc = 132;
        const uv_ac = tables.ac_qlookup[clampQ(q + uv_ac_delta)];

        out[i] = .{
            .y1_dc = y1_dc,
            .y1_ac = y1_ac,
            .y2_dc = y2_dc,
            .y2_ac = @intCast(y2_ac),
            .uv_dc = uv_dc,
            .uv_ac = uv_ac,
        };
    }
    return out;
}

/// Parse a VP8 keyframe chunk header and return image dimensions (zero allocations).
pub fn parseHeader(chunk: []const u8) limits.Error!limits.Dims {
    if (chunk.len < 10) return error.Truncated;

    const tag = limits.readU24LE(chunk[0..3]);
    const is_keyframe = (tag & 1) == 0;
    if (!is_keyframe) return error.UnsupportedFormat;

    const version = (tag >> 1) & 7;
    if (version > 3) return error.UnsupportedFormat;

    // RFC 9649 §3.1 / libwebp: WebP requires show_frame == 1 (displayable frame).
    if ((tag & 0x10) == 0) return error.UnsupportedFormat;

    // RFC 6386 §9.1 keyframe sync code
    if (chunk[3] != 0x9d or chunk[4] != 0x01 or chunk[5] != 0x2a) {
        return error.InvalidHeader;
    }

    const width: u32 = limits.readU16LE(chunk[6..8]) & 0x3fff;
    const height: u32 = limits.readU16LE(chunk[8..10]) & 0x3fff;
    if (width == 0 or height == 0) return error.InvalidHeader;

    return .{ .width = width, .height = height };
}

inline fn readExtraBits(dec: *BoolDecoder, probs: []const u8) u16 {
    var v: u16 = 0;
    for (probs) |p| {
        v = (v << 1) | @intFromBool(dec.readBool(p));
    }
    return v;
}

/// Decode a single 4x4 coefficient block in zigzag order and dequantize it.
/// Returns `true` if at least one non-zero coefficient was decoded.
fn decodeBlock(
    dec: *BoolDecoder,
    coeff_probs: *const [4][8][3][11]u8,
    block_type: usize,
    init_ctx: usize,
    dq_dc: i16,
    dq_ac: i16,
    out_block: *[16]i16,
) bool {
    var c: usize = if (block_type == 0) 1 else 0;
    var ctx: usize = init_ctx;
    var skip_eob = false;
    var has_nz = false;
    const type_probs = &coeff_probs[block_type];

    while (c < 16) : (c += 1) {
        const probs = &type_probs[tables.coeff_bands[c]][ctx];

        if (!skip_eob) {
            if (!dec.readBool(probs[0])) break; // EOB
        }

        if (!dec.readBool(probs[1])) {
            // DCT_0: next token cannot be EOB
            ctx = 0;
            skip_eob = true;
            continue;
        }

        skip_eob = false;
        var abs_val: u16 = undefined;
        if (!dec.readBool(probs[2])) {
            abs_val = 1;
            ctx = 1;
        } else {
            ctx = 2;
            if (!dec.readBool(probs[3])) {
                if (!dec.readBool(probs[4])) {
                    abs_val = 2;
                } else if (!dec.readBool(probs[5])) {
                    abs_val = 3;
                } else {
                    abs_val = 4;
                }
            } else if (!dec.readBool(probs[6])) {
                if (!dec.readBool(probs[7])) {
                    abs_val = 5 + readExtraBits(dec, &tables.pcat1);
                } else {
                    abs_val = 7 + readExtraBits(dec, &tables.pcat2);
                }
            } else if (!dec.readBool(probs[8])) {
                if (!dec.readBool(probs[9])) {
                    abs_val = 11 + readExtraBits(dec, &tables.pcat3);
                } else {
                    abs_val = 19 + readExtraBits(dec, &tables.pcat4);
                }
            } else if (!dec.readBool(probs[10])) {
                abs_val = 35 + readExtraBits(dec, &tables.pcat5);
            } else {
                abs_val = 67 + readExtraBits(dec, &tables.pcat6);
            }
        }

        const signed_val: i32 = if (dec.readBit()) -@as(i32, abs_val) else @as(i32, abs_val);
        const dq: i32 = if (c == 0) dq_dc else dq_ac;
        out_block[tables.zigzag[c]] = @truncate(signed_val * dq);
        has_nz = true;
    }

    return has_nz;
}

/// RFC 6386 §14.3 exact 4x4 inverse Walsh-Hadamard transform (Y2 block).
fn iwht4x4(input: *const [16]i16, output: *[16]i16) void {
    var tmp: [16]i32 = undefined;
    for (0..4) |i| {
        const a1 = @as(i32, input[i + 0]) + @as(i32, input[i + 12]);
        const b1 = @as(i32, input[i + 4]) + @as(i32, input[i + 8]);
        const c1 = @as(i32, input[i + 4]) - @as(i32, input[i + 8]);
        const d1 = @as(i32, input[i + 0]) - @as(i32, input[i + 12]);
        tmp[i + 0] = a1 + b1;
        tmp[i + 4] = c1 + d1;
        tmp[i + 8] = a1 - b1;
        tmp[i + 12] = d1 - c1;
    }
    for (0..4) |i| {
        const row = i * 4;
        const a1 = tmp[row + 0] + tmp[row + 3];
        const b1 = tmp[row + 1] + tmp[row + 2];
        const c1 = tmp[row + 1] - tmp[row + 2];
        const d1 = tmp[row + 0] - tmp[row + 3];
        output[row + 0] = @truncate((a1 + b1 + 3) >> 3);
        output[row + 1] = @truncate((c1 + d1 + 3) >> 3);
        output[row + 2] = @truncate((a1 - b1 + 3) >> 3);
        output[row + 3] = @truncate((d1 - c1 + 3) >> 3);
    }
}

/// RFC 6386 §14.4 exact 4x4 inverse DCT + saturated add onto prediction block.
fn idct4x4Add(dst: []u8, stride: usize, x: usize, y: usize, coeffs: *const [16]i16) void {
    const cospi8sqrt2minus1: i32 = 20091;
    const sinpi8sqrt2: i32 = 35468;

    var tmp: [16]i16 = undefined;
    for (0..4) |i| {
        const c0: i32 = coeffs[i + 0];
        const c4: i32 = coeffs[i + 4];
        const c8: i32 = coeffs[i + 8];
        const c12: i32 = coeffs[i + 12];

        const a1 = c0 + c8;
        const b1 = c0 - c8;
        const t1 = (c4 * sinpi8sqrt2) >> 16;
        const t2 = c12 + ((c12 * cospi8sqrt2minus1) >> 16);
        const c1 = t1 - t2;
        const t3 = c4 + ((c4 * cospi8sqrt2minus1) >> 16);
        const t4 = (c12 * sinpi8sqrt2) >> 16;
        const d1 = t3 + t4;

        tmp[i + 0] = @truncate(a1 + d1);
        tmp[i + 12] = @truncate(a1 - d1);
        tmp[i + 4] = @truncate(b1 + c1);
        tmp[i + 8] = @truncate(b1 - c1);
    }

    for (0..4) |r| {
        const row = r * 4;
        const c0: i32 = tmp[row + 0];
        const c1_in: i32 = tmp[row + 1];
        const c2: i32 = tmp[row + 2];
        const c3: i32 = tmp[row + 3];

        const a1 = c0 + c2;
        const b1 = c0 - c2;
        const t1 = (c1_in * sinpi8sqrt2) >> 16;
        const t2 = c3 + ((c3 * cospi8sqrt2minus1) >> 16);
        const c1 = t1 - t2;
        const t3 = c1_in + ((c1_in * cospi8sqrt2minus1) >> 16);
        const t4 = (c3 * sinpi8sqrt2) >> 16;
        const d1 = t3 + t4;

        const off = (y + r) * stride + x;
        dst[off + 0] = pred.clamp255(@as(i32, dst[off + 0]) + ((a1 + d1 + 4) >> 3));
        dst[off + 1] = pred.clamp255(@as(i32, dst[off + 1]) + ((b1 + c1 + 4) >> 3));
        dst[off + 2] = pred.clamp255(@as(i32, dst[off + 2]) + ((b1 - c1 + 4) >> 3));
        dst[off + 3] = pred.clamp255(@as(i32, dst[off + 3]) + ((a1 - d1 + 4) >> 3));
    }
}

/// Decode a VP8 keyframe chunk into caller-provided `out` (`rgb` or `rgba`),
/// optionally merging an external `alpha` plane (`width * height` bytes).
pub fn decode(
    allocator: std.mem.Allocator,
    chunk: []const u8,
    alpha: ?[]const u8,
    out: []u8,
    fmt: limits.PixelFormat,
) limits.Error!limits.Dims {
    const dims = try parseHeader(chunk);
    const needed = try limits.checkedOutBytes(dims.width, dims.height, fmt);
    if (out.len < needed) return error.BufferTooSmall;

    const pixel_count = try limits.checkedPixelCount(dims.width, dims.height);
    if (alpha) |a| {
        if (a.len < pixel_count) return error.BufferTooSmall;
    }

    const tag = limits.readU24LE(chunk[0..3]);
    const first_part_size: usize = @intCast(tag >> 5);
    if (first_part_size == 0) return error.CorruptBitstream;
    if (chunk.len - 10 < first_part_size) return error.Truncated;

    var part0 = BoolDecoder.init(chunk[10 .. 10 + first_part_size]);
    const rest = chunk[10 + first_part_size ..];

    // RFC 6386 §9.2: color space (must be 0 = BT.601 YUV) and clamping bit
    const color_space = part0.readBit();
    if (color_space) return error.UnsupportedFormat;
    _ = part0.readBit(); // clamping_type: we always clamp [0, 255]

    // RFC 6386 §9.3: segmentation header
    var seg = SegmentHeader{};
    seg.enabled = part0.readBit();
    if (seg.enabled) {
        seg.update_map = part0.readBit();
        seg.update_data = part0.readBit();
        if (seg.update_data) {
            seg.abs_mode = part0.readBit();
            for (0..4) |i| seg.quant_idx[i] = @intCast(part0.readMaybeSigned(7));
            for (0..4) |i| seg.lf_levels[i] = @intCast(part0.readMaybeSigned(6));
        }
        if (seg.update_map) {
            for (0..3) |i| {
                seg.tree_probs[i] = if (part0.readBit()) @intCast(part0.readLiteral(8)) else 255;
            }
        }
    }

    // RFC 6386 §9.4: loop filter header
    var lf = filter.LoopFilterConfig{};
    lf.use_simple = part0.readBit();
    lf.level = @intCast(part0.readLiteral(6));
    lf.sharpness = @intCast(part0.readLiteral(3));
    lf.delta_enabled = part0.readBit();
    if (lf.delta_enabled) {
        if (part0.readBit()) {
            for (0..4) |i| lf.ref_deltas[i] = @intCast(part0.readMaybeSigned(6));
            for (0..4) |i| lf.mode_deltas[i] = @intCast(part0.readMaybeSigned(6));
        }
    }

    // RFC 6386 §9.5: token partitions (1, 2, 4, or 8)
    const num_part_log2: u3 = @intCast(part0.readLiteral(2));
    const num_partitions: usize = @as(usize, 1) << num_part_log2;
    const part_len_bytes: usize = 3 * (num_partitions - 1);
    if (rest.len < part_len_bytes) return error.Truncated;

    var token_decoders: [8]BoolDecoder = undefined;
    {
        var part_data = rest[part_len_bytes..];
        for (0..num_partitions) |p| {
            const p_sz: usize = if (p + 1 < num_partitions)
                @intCast(limits.readU24LE(rest[p * 3 .. p * 3 + 3]))
            else
                part_data.len;
            if (p_sz == 0 or p_sz > part_data.len) return error.Truncated;
            token_decoders[p] = BoolDecoder.init(part_data[0..p_sz]);
            part_data = part_data[p_sz..];
        }
    }

    // RFC 6386 §9.6: dequantization indices
    const base_q: i32 = @intCast(part0.readLiteral(7));
    const y1_dc_delta = part0.readMaybeSigned(4);
    const y2_dc_delta = part0.readMaybeSigned(4);
    const y2_ac_delta = part0.readMaybeSigned(4);
    const uv_dc_delta = part0.readMaybeSigned(4);
    const uv_ac_delta = part0.readMaybeSigned(4);
    const dequants = buildDequantFactors(
        seg,
        base_q,
        y1_dc_delta,
        y2_dc_delta,
        y2_ac_delta,
        uv_dc_delta,
        uv_ac_delta,
    );

    // RFC 6386 §9.7-9.8: keyframe only reads refresh_entropy_probs
    _ = part0.readBit();

    // RFC 6386 §9.9 / §13.4: differential DCT coeff probability updates
    var coeff_probs = tables.default_coeff_probs;
    for (0..4) |t| {
        for (0..8) |b| {
            for (0..3) |c| {
                for (0..11) |n| {
                    if (part0.readBool(tables.coeff_update_probs[t][b][c][n])) {
                        coeff_probs[t][b][c][n] = @intCast(part0.readLiteral(8));
                    }
                }
            }
        }
    }

    const mb_no_skip_coeff = part0.readBit();
    const prob_skip_false: u8 = if (mb_no_skip_coeff) @intCast(part0.readLiteral(8)) else 0;
    try part0.checkOk();

    // Allocate macroblock-aligned Y, U, V planes and row/MB context arrays.
    const mb_w: usize = (@as(usize, dims.width) + 15) >> 4;
    const mb_h: usize = (@as(usize, dims.height) + 15) >> 4;
    const y_stride: usize = mb_w * 16;
    const y_height: usize = mb_h * 16;
    const uv_stride: usize = mb_w * 8;
    const uv_height: usize = mb_h * 8;

    const y_plane = try allocator.alloc(u8, y_stride * y_height);
    defer allocator.free(y_plane);
    const u_plane = try allocator.alloc(u8, uv_stride * uv_height);
    defer allocator.free(u_plane);
    const v_plane = try allocator.alloc(u8, uv_stride * uv_height);
    defer allocator.free(v_plane);

    const mb_infos = try allocator.alloc(filter.MbFilterInfo, mb_w * mb_h);
    defer allocator.free(mb_infos);

    const above_bmode = try allocator.alloc(BMode, mb_w * 4);
    defer allocator.free(above_bmode);
    @memset(above_bmode, .b_dc_pred);

    const above_nz = try allocator.alloc([9]u8, mb_w);
    defer allocator.free(above_nz);
    @memset(above_nz, .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 });

    // Decode macroblocks in raster-scan order.
    for (0..mb_h) |mb_y| {
        const tok_dec = &token_decoders[mb_y & (num_partitions - 1)];
        var left_bmode: [4]BMode = @splat(.b_dc_pred);
        var left_nz: [9]u8 = @splat(0);

        for (0..mb_w) |mb_x| {
            // 1. Segment ID
            const seg_id: u2 = if (seg.enabled and seg.update_map) blk: {
                if (part0.readBool(seg.tree_probs[0])) {
                    break :blk @as(u2, 2) + @intFromBool(part0.readBool(seg.tree_probs[2]));
                } else {
                    break :blk @intFromBool(part0.readBool(seg.tree_probs[1]));
                }
            } else 0;

            // 2. Skip-coeff flag
            const skip_coeff = if (mb_no_skip_coeff) part0.readBool(prob_skip_false) else false;

            // 3. Intra prediction modes
            const y_mode: YMode = @fromBackingInt(@intCast(part0.readTree(&tables.kf_ymode_tree, &tables.kf_ymode_probs)));
            var sub_modes: [16]BMode = undefined;
            if (y_mode == .b_pred) {
                for (0..4) |by| {
                    for (0..4) |bx| {
                        const above_m = if (by == 0) above_bmode[mb_x * 4 + bx] else sub_modes[(by - 1) * 4 + bx];
                        const left_m = if (bx == 0) left_bmode[by] else sub_modes[by * 4 + (bx - 1)];
                        const m: BMode = @fromBackingInt(@intCast(part0.readTree(
                            &tables.b_mode_tree,
                            &tables.kf_b_mode_probs[@backingInt(above_m)][@backingInt(left_m)],
                        )));
                        sub_modes[by * 4 + bx] = m;
                    }
                }
                above_bmode[mb_x * 4 ..][0..4].* = sub_modes[12..16].*;
                left_bmode = .{ sub_modes[3], sub_modes[7], sub_modes[11], sub_modes[15] };
            } else {
                const bm = tables.yModeToBMode(y_mode);
                @memset(above_bmode[mb_x * 4 ..][0..4], bm);
                left_bmode = @splat(bm);
            }
            const uv_mode: UvMode = @fromBackingInt(@intCast(part0.readTree(&tables.uv_mode_tree, &tables.kf_uv_mode_probs)));

            // 4. Residual DCT / WHT token decoding
            var coeffs: [25][16]i16 = @splat(@splat(0));
            var has_nz = false;
            var y2_nz = false;
            var block_nz: [24]bool = @splat(false);

            if (skip_coeff) {
                @memset(left_nz[0..8], 0);
                @memset(above_nz[mb_x][0..8], 0);
                if (y_mode != .b_pred) {
                    left_nz[8] = 0;
                    above_nz[mb_x][8] = 0;
                }
            } else {
                const dq = &dequants[seg_id];
                if (y_mode != .b_pred) {
                    const y2_ctx: usize = @as(usize, left_nz[8]) + @as(usize, above_nz[mb_x][8]);
                    y2_nz = decodeBlock(tok_dec, &coeff_probs, 1, y2_ctx, dq.y2_dc, dq.y2_ac, &coeffs[24]);
                    const y2_bit: u8 = @intFromBool(y2_nz);
                    left_nz[8] = y2_bit;
                    above_nz[mb_x][8] = y2_bit;
                    if (y2_nz) has_nz = true;

                    for (0..4) |by| {
                        for (0..4) |bx| {
                            const idx = by * 4 + bx;
                            const ctx: usize = @as(usize, left_nz[by]) + @as(usize, above_nz[mb_x][bx]);
                            const nz = decodeBlock(tok_dec, &coeff_probs, 0, ctx, dq.y1_dc, dq.y1_ac, &coeffs[idx]);
                            const bit: u8 = @intFromBool(nz);
                            left_nz[by] = bit;
                            above_nz[mb_x][bx] = bit;
                            block_nz[idx] = nz;
                            if (nz) has_nz = true;
                        }
                    }
                } else {
                    for (0..4) |by| {
                        for (0..4) |bx| {
                            const idx = by * 4 + bx;
                            const ctx: usize = @as(usize, left_nz[by]) + @as(usize, above_nz[mb_x][bx]);
                            const nz = decodeBlock(tok_dec, &coeff_probs, 3, ctx, dq.y1_dc, dq.y1_ac, &coeffs[idx]);
                            const bit: u8 = @intFromBool(nz);
                            left_nz[by] = bit;
                            above_nz[mb_x][bx] = bit;
                            block_nz[idx] = nz;
                            if (nz) has_nz = true;
                        }
                    }
                }

                // U blocks (16..20)
                for (0..2) |by| {
                    for (0..2) |bx| {
                        const idx = 16 + by * 2 + bx;
                        const ctx: usize = @as(usize, left_nz[4 + by]) + @as(usize, above_nz[mb_x][4 + bx]);
                        const nz = decodeBlock(tok_dec, &coeff_probs, 2, ctx, dq.uv_dc, dq.uv_ac, &coeffs[idx]);
                        const bit: u8 = @intFromBool(nz);
                        left_nz[4 + by] = bit;
                        above_nz[mb_x][4 + bx] = bit;
                        block_nz[idx] = nz;
                        if (nz) has_nz = true;
                    }
                }
                // V blocks (20..24)
                for (0..2) |by| {
                    for (0..2) |bx| {
                        const idx = 20 + by * 2 + bx;
                        const ctx: usize = @as(usize, left_nz[6 + by]) + @as(usize, above_nz[mb_x][6 + bx]);
                        const nz = decodeBlock(tok_dec, &coeff_probs, 2, ctx, dq.uv_dc, dq.uv_ac, &coeffs[idx]);
                        const bit: u8 = @intFromBool(nz);
                        left_nz[6 + by] = bit;
                        above_nz[mb_x][6 + bx] = bit;
                        block_nz[idx] = nz;
                        if (nz) has_nz = true;
                    }
                }
            }

            mb_infos[mb_y * mb_w + mb_x] = .{
                .segment_id = seg_id,
                .y_mode = y_mode,
                .has_nz = has_nz,
            };

            // 5. Intra prediction + inverse transforms + reconstruction
            if (y_mode == .b_pred) {
                for (0..4) |by| {
                    for (0..4) |bx| {
                        const idx = by * 4 + bx;
                        pred.predict4x4(y_plane, y_stride, mb_w, mb_x, mb_y, bx, by, sub_modes[idx]);
                        if (block_nz[idx]) {
                            idct4x4Add(y_plane, y_stride, mb_x * 16 + bx * 4, mb_y * 16 + by * 4, &coeffs[idx]);
                        }
                    }
                }
            } else {
                pred.predict16x16(y_plane, y_stride, mb_x, mb_y, y_mode);
                if (y2_nz) {
                    var y2_dc: [16]i16 = undefined;
                    iwht4x4(&coeffs[24], &y2_dc);
                    for (0..16) |i| {
                        coeffs[i][0] = y2_dc[i];
                        if (y2_dc[i] != 0) block_nz[i] = true;
                    }
                }
                for (0..4) |by| {
                    for (0..4) |bx| {
                        const idx = by * 4 + bx;
                        if (block_nz[idx]) {
                            idct4x4Add(y_plane, y_stride, mb_x * 16 + bx * 4, mb_y * 16 + by * 4, &coeffs[idx]);
                        }
                    }
                }
            }

            pred.predict8x8(u_plane, uv_stride, mb_x, mb_y, uv_mode);
            pred.predict8x8(v_plane, uv_stride, mb_x, mb_y, uv_mode);
            if (!skip_coeff) {
                for (0..2) |by| {
                    for (0..2) |bx| {
                        const u_idx = 16 + by * 2 + bx;
                        if (block_nz[u_idx]) {
                            idct4x4Add(u_plane, uv_stride, mb_x * 8 + bx * 4, mb_y * 8 + by * 4, &coeffs[u_idx]);
                        }
                        const v_idx = 20 + by * 2 + bx;
                        if (block_nz[v_idx]) {
                            idct4x4Add(v_plane, uv_stride, mb_x * 8 + bx * 4, mb_y * 8 + by * 4, &coeffs[v_idx]);
                        }
                    }
                }
            }
        }

        try part0.checkOk();
        try tok_dec.checkOk();
    }

    // 6. RFC 6386 §15 in-loop deblocking filter (runs after full frame reconstruction)
    filter.filterFrame(
        y_plane,
        y_stride,
        u_plane,
        v_plane,
        uv_stride,
        mb_w,
        mb_h,
        mb_infos,
        lf,
        .{
            .enabled = seg.enabled,
            .abs_mode = seg.abs_mode,
            .lf_levels = seg.lf_levels,
        },
    );

    // 7. Fancy 9:3:3:1 YUV420 -> RGB/RGBA
    yuv.yuv420ToRgb(
        y_plane,
        y_stride,
        u_plane,
        v_plane,
        uv_stride,
        dims.width,
        dims.height,
        alpha,
        out,
        fmt,
    );

    return dims;
}

test {
    _ = vp8_bool;
    _ = tables;
    _ = pred;
    _ = filter;
    _ = yuv;
}

test "parseHeader rejects truncated, interframe, bad sync, and zero dimensions" {
    try expectError(error.Truncated, parseHeader(&.{ 0, 0, 0 }));
    // Interframe bit set (bit 0 = 1)
    try expectError(error.UnsupportedFormat, parseHeader(&.{ 0x01, 0, 0, 0x9d, 0x01, 0x2a, 16, 0, 16, 0 }));
    // show_frame == 0 (non-displayable frame)
    try expectError(error.UnsupportedFormat, parseHeader(&.{ 0x00, 0, 0, 0x9d, 0x01, 0x2a, 16, 0, 16, 0 }));
    // Bad sync code
    try expectError(error.InvalidHeader, parseHeader(&.{ 0x10, 0, 0, 0x9d, 0x01, 0x2b, 16, 0, 16, 0 }));
    // Zero width
    try expectError(error.InvalidHeader, parseHeader(&.{ 0x10, 0, 0, 0x9d, 0x01, 0x2a, 0, 0, 16, 0 }));
    // Valid 640x480 keyframe header
    const hdr = [_]u8{ 0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x80, 0x02, 0xe0, 0x01 };
    const dims = try parseHeader(&hdr);
    try std.testing.expectEqual(@as(u32, 640), dims.width);
    try std.testing.expectEqual(@as(u32, 480), dims.height);
}

test "iwht4x4 DC-only matches RFC 6386 (dc + 3) >> 3 rounding" {
    var in: [16]i16 = @splat(0);
    in[0] = 5;
    var out: [16]i16 = undefined;
    iwht4x4(&in, &out);
    for (out) |v| try std.testing.expectEqual(@as(i16, 1), v);

    in[0] = -4;
    iwht4x4(&in, &out);
    for (out) |v| try std.testing.expectEqual(@as(i16, -1), v);
}

test "idct4x4Add DC-only matches (dc + 4) >> 3 and clamps to [0, 255]" {
    var block: [16]u8 = @splat(100);
    var coeffs: [16]i16 = @splat(0);
    coeffs[0] = 80; // (80 + 4) >> 3 = 10
    idct4x4Add(&block, 4, 0, 0, &coeffs);
    for (block) |px| try std.testing.expectEqual(@as(u8, 110), px);
}

test "decode 4x4 VP8 fixture matches dwebp bit-exact, merges alpha, and survives truncation/fuzz with zero leaks" {
    const chunk = [_]u8{
        0xb0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x04, 0x00, 0x04, 0x00, 0x02, 0x00, 0x34, 0x25, 0x98, 0x02,
        0x74, 0x01, 0x0e, 0xfe, 0x02, 0xec, 0x00, 0xfd, 0xc7, 0x11, 0xec, 0xfe, 0x08, 0x02, 0x60, 0xca,
        0x2e, 0x09, 0xc2, 0x85, 0x90, 0xff, 0xb5, 0x8b, 0x7f, 0x50, 0x1f, 0x7f, 0xfe, 0x57, 0x6a, 0x8f,
        0x68, 0x3e, 0x7d, 0xfd, 0x8e, 0x4c, 0x54, 0x7d, 0x3f, 0x7b, 0x17, 0xdf, 0xff, 0x90, 0x00, 0x00,
    };
    const expected_rgb = [_]u8{
        3,  3,   3,   52,  13,  33,  136, 17,  76,  186, 27,  106,
        29, 69,  49,  78,  78,  78,  163, 84,  122, 212, 93,  151,
        28, 147, 87,  77,  156, 116, 162, 162, 162, 211, 171, 191,
        55, 214, 133, 104, 223, 162, 188, 227, 207, 236, 236, 236,
    };

    var out_rgb: [48]u8 = undefined;
    const dims = try decode(std.testing.allocator, &chunk, null, &out_rgb, .rgb);
    try std.testing.expectEqual(@as(u32, 4), dims.width);
    try std.testing.expectEqual(@as(u32, 4), dims.height);
    try std.testing.expectEqualSlices(u8, &expected_rgb, &out_rgb);

    // BufferTooSmall checks
    try expectError(error.BufferTooSmall, decode(std.testing.allocator, &chunk, null, out_rgb[0..47], .rgb));
    var out_rgba: [64]u8 = undefined;
    var short_alpha: [15]u8 = @splat(128);
    try expectError(error.BufferTooSmall, decode(std.testing.allocator, &chunk, &short_alpha, &out_rgba, .rgba));

    // RGBA with explicit alpha and with null alpha (opaque 255)
    const alpha = [_]u8{ 0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255 };
    _ = try decode(std.testing.allocator, &chunk, &alpha, &out_rgba, .rgba);
    for (0..16) |i| {
        try std.testing.expectEqual(expected_rgb[i * 3 + 0], out_rgba[i * 4 + 0]);
        try std.testing.expectEqual(expected_rgb[i * 3 + 1], out_rgba[i * 4 + 1]);
        try std.testing.expectEqual(expected_rgb[i * 3 + 2], out_rgba[i * 4 + 2]);
        try std.testing.expectEqual(alpha[i], out_rgba[i * 4 + 3]);
    }
    _ = try decode(std.testing.allocator, &chunk, null, &out_rgba, .rgba);
    for (0..16) |i| {
        try std.testing.expectEqual(@as(u8, 255), out_rgba[i * 4 + 3]);
    }

    // Prefix truncations and single-byte bit flips must never panic or leak
    var scratch: [48]u8 = undefined;
    for (0..chunk.len) |cut| {
        _ = decode(std.testing.allocator, chunk[0..cut], null, &scratch, .rgb) catch {};
    }
    var mutated = chunk;
    for (0..chunk.len) |i| {
        mutated[i] ^= 0xff;
        _ = decode(std.testing.allocator, &mutated, null, &scratch, .rgb) catch {};
        mutated[i] = chunk[i];
    }
}

test "VP8 loop filter: lf.level == 0 disables filtering and deltas clamp once after summing" {
    // lf.level == 0 with segment LF delta +40 or ref_delta[0] +40 must NOT filter (RFC 6386 §9.4/§15.1).
    const vp8_lf0_seg_delta_40 = [_]u8{
        0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x28, 0x34, 0x34, 0x34, 0x34, 0x00,
        0x00, 0xa0, 0x00, 0x00, 0x1e, 0x4a, 0xb0, 0x00, 0xfe, 0xdd, 0x3e, 0x77, 0xc9, 0x76, 0x41, 0x51,
        0x80,
    };
    const vp8_lf0_ref_delta_40 = [_]u8{
        0x70, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x00, 0x07, 0xa0, 0x00, 0x50, 0x00,
        0x00, 0x0f, 0x25, 0x58, 0x00, 0xfe, 0xdd, 0x3e, 0x77, 0xc9, 0x76, 0x41, 0x51, 0x80,
    };
    // Case A: lf_level=20, seg_delta=-30, ref_delta[0]=+15 -> level=5 (unfiltered 150/130).
    const vp8_lf20_seg_m30_ref_p15 = [_]u8{
        0x10, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x28, 0x2f, 0x6f, 0x6f, 0x6f, 0x4a,
        0x0e, 0x78, 0x00, 0xa0, 0x00, 0x00, 0x1e, 0x4a, 0xb0, 0x00, 0xfe, 0xdd, 0x3e, 0x77, 0xc9, 0x76,
        0x41, 0x51, 0x80,
    };
    // Case B: lf_level=50, seg_delta=+30, ref_delta[0]=-55 -> level=25 (filtered 142/139).
    const vp8_lf50_seg_p30_ref_m55 = [_]u8{
        0x10, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x28, 0x2f, 0x2f, 0x2f, 0x2f, 0x19,
        0x0f, 0xbc, 0x00, 0xa0, 0x00, 0x00, 0x1e, 0x4a, 0xb0, 0x00, 0xfe, 0xdd, 0x3e, 0x77, 0xc9, 0x76,
        0x41, 0x51, 0x80,
    };

    var out: [32 * 32 * 3]u8 = undefined;
    _ = try decode(std.testing.allocator, &vp8_lf0_seg_delta_40, null, &out, .rgb);
    try std.testing.expectEqual(@as(u8, 150), out[15 * 3]);
    try std.testing.expectEqual(@as(u8, 130), out[16 * 3]);

    _ = try decode(std.testing.allocator, &vp8_lf0_ref_delta_40, null, &out, .rgb);
    try std.testing.expectEqual(@as(u8, 150), out[15 * 3]);
    try std.testing.expectEqual(@as(u8, 130), out[16 * 3]);

    _ = try decode(std.testing.allocator, &vp8_lf20_seg_m30_ref_p15, null, &out, .rgb);
    try std.testing.expectEqual(@as(u8, 150), out[15 * 3]);
    try std.testing.expectEqual(@as(u8, 130), out[16 * 3]);

    _ = try decode(std.testing.allocator, &vp8_lf50_seg_p30_ref_m55, null, &out, .rgb);
    try std.testing.expectEqual(@as(u8, 142), out[15 * 3]);
    try std.testing.expectEqual(@as(u8, 139), out[16 * 3]);
}

test "VP8 rejects 0-byte token partition, truncated part0, and show_frame == 0" {
    const vp8_32x32_empty_tok_part = [_]u8{
        0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x00, 0x00, 0x50, 0x00, 0x00, 0x0f,
        0x25, 0x58, 0x00,
    };
    const vp8_real_cwebp_part0_trunc = [_]u8{
        0x30, 0x08, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x3e, 0xd1, 0x5e, 0xa5, 0x4c, 0xa8,
        0x25, 0xa3, 0xa2, 0x30, 0x18, 0x08, 0x01, 0x00, 0x1a, 0x09, 0x69, 0x00, 0x13, 0xcf, 0xbf, 0x50,
        0x80, 0x01, 0x8c, 0x03, 0x10, 0x0f, 0xe4, 0xba, 0x9c, 0x7f, 0xd5, 0x7d, 0xa0, 0x7b, 0x02, 0xf9,
        0xa7, 0xd8, 0x03, 0xc9, 0x03, 0xd4, 0x02, 0xb5, 0x2c, 0xfb, 0x61, 0x71, 0xac, 0x83, 0x1c, 0xd0,
        0x83, 0x8c, 0x30, 0xb6, 0x0c, 0x9c, 0x4a, 0x39, 0x7b, 0x33, 0x20, 0xfe, 0xfd, 0x74, 0x0c, 0xdd,
        0x62, 0x29, 0x58, 0x1b, 0xcc, 0x9a, 0x3a, 0x64, 0xd6, 0xfc, 0x5f, 0x31, 0x72, 0xad, 0x07, 0xd1,
        0x7c, 0xc6, 0x21, 0xd7, 0xeb, 0xbb, 0xc8, 0xb3, 0xf8, 0xca, 0x8b, 0x6c, 0xdf, 0xbb, 0x75, 0x67,
        0x53, 0x49, 0xc7, 0xf9, 0xa6, 0xb7, 0x31, 0x61, 0x45, 0x04, 0x46, 0x21, 0x94, 0x4e, 0xcb, 0x0b,
        0x3d, 0xa9, 0xa7, 0x76, 0x1f, 0x6b, 0x48, 0x73, 0xbf, 0x57, 0x7f, 0x2d, 0x7e, 0x2b, 0xc6, 0xbb,
        0xc3, 0xcf, 0x2b, 0x9e, 0xdf, 0x5e, 0x27, 0x62, 0xf2, 0xbe, 0x75, 0xfe, 0xb3, 0x6f, 0xa1, 0xa6,
        0xca, 0x86, 0xee, 0x93, 0x8c, 0x6c, 0xe7, 0x77, 0x18, 0x4b, 0x31, 0xfc, 0xa0, 0xb7, 0x23, 0xf0,
        0x1a, 0xbd, 0x46, 0x93, 0x43, 0xed, 0x47, 0xaf, 0x97, 0x15, 0xb8, 0x59, 0x35, 0x0e, 0xed, 0x1f,
        0x74, 0x66, 0x19, 0x80, 0xdf, 0xe0, 0xbf, 0x11, 0x1d, 0x1d, 0x61, 0xa2, 0xb5, 0x5b, 0x40, 0x81,
        0x92, 0x7f, 0xea, 0xb0, 0x82, 0x0d, 0xb7, 0xdb, 0x7a, 0x1a, 0xc6, 0xff, 0xc7, 0x0a, 0x3c, 0x2a,
        0x66, 0x28, 0xb7, 0x63, 0xe9, 0x64, 0xd9, 0xd7, 0x78, 0x4e, 0xbf, 0x52, 0x51, 0xb4, 0xc6, 0x15,
        0xe3, 0x07, 0x31, 0xa4, 0x70, 0x9c, 0x14, 0xd3, 0x24, 0x98, 0xc0, 0x00,
    };
    const vp8_show_frame_0 = [_]u8{
        0xe0, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00, 0x50, 0x00, 0x00, 0x0d,
        0xc0, 0xfe, 0xdd, 0x10, 0x00,
    };

    var out: [32 * 32 * 3]u8 = undefined;
    try expectError(error.Truncated, decode(std.testing.allocator, &vp8_32x32_empty_tok_part, null, &out, .rgb));
    try expectError(error.Truncated, decode(std.testing.allocator, &vp8_real_cwebp_part0_trunc, null, &out, .rgb));
    try expectError(error.UnsupportedFormat, parseHeader(&vp8_show_frame_0));
}
