//! RFC 6386 §15 VP8 in-loop deblocking filters (normal 6-tap/4-tap and simple 4-tap).
//! Pure-Zig, zero mutable globals.
const std = @import("std");
const tables = @import("vp8_tables.zig");

pub const LoopFilterConfig = struct {
    use_simple: bool = false,
    level: u8 = 0,
    sharpness: u3 = 0,
    delta_enabled: bool = false,
    ref_deltas: [4]i8 = .{ 0, 0, 0, 0 },
    mode_deltas: [4]i8 = .{ 0, 0, 0, 0 },
};

pub const SegmentFilterConfig = struct {
    enabled: bool = false,
    abs_mode: bool = false,
    lf_levels: [4]i8 = .{ 0, 0, 0, 0 },
};

pub const MbFilterInfo = struct {
    segment_id: u2,
    y_mode: tables.YMode,
    has_nz: bool,
};

inline fn clampI8(v: i32) i8 {
    if (v < -128) return -128;
    if (v > 127) return 127;
    return @intCast(v);
}

inline fn u2s(v: u8) i32 {
    return @as(i32, v) - 128;
}

inline fn s2u(v: i32) u8 {
    return @intCast(@as(i32, clampI8(v)) + 128);
}

inline fn absDiff(a: i32, b: i32) i32 {
    const d = a - b;
    return if (d < 0) -d else d;
}

inline fn filterYes(
    interior_limit: i32,
    edge_limit: i32,
    p3: i32,
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
) bool {
    return (absDiff(p0, q0) * 2 + (absDiff(p1, q1) >> 1)) <= edge_limit and
        absDiff(p3, p2) <= interior_limit and
        absDiff(p2, p1) <= interior_limit and
        absDiff(p1, p0) <= interior_limit and
        absDiff(q3, q2) <= interior_limit and
        absDiff(q2, q1) <= interior_limit and
        absDiff(q1, q0) <= interior_limit;
}

inline fn isHev(threshold: i32, p1: i32, p0: i32, q0: i32, q1: i32) bool {
    return absDiff(p1, p0) > threshold or absDiff(q1, q0) > threshold;
}

inline fn commonAdjust(
    use_outer_taps: bool,
    p1_ptr: *const u8,
    p0_ptr: *u8,
    q0_ptr: *u8,
    q1_ptr: *const u8,
) i32 {
    const p1 = u2s(p1_ptr.*);
    const p0 = u2s(p0_ptr.*);
    const q0 = u2s(q0_ptr.*);
    const q1 = u2s(q1_ptr.*);

    const outer: i32 = if (use_outer_taps) @as(i32, clampI8(p1 - q1)) else 0;
    const a_clamped: i32 = clampI8(outer + 3 * (q0 - p0));
    const b: i32 = @as(i32, clampI8(a_clamped + 3)) >> 3;
    const a: i32 = @as(i32, clampI8(a_clamped + 4)) >> 3;

    q0_ptr.* = s2u(q0 - a);
    p0_ptr.* = s2u(p0 + b);
    return a;
}

inline fn simpleSegment(edge_limit: i32, p1: *const u8, p0: *u8, q0: *u8, q1: *const u8) void {
    const d0 = absDiff(@as(i32, p0.*), @as(i32, q0.*));
    const d1 = absDiff(@as(i32, p1.*), @as(i32, q1.*));
    if (d0 * 2 + (d1 >> 1) <= edge_limit) {
        _ = commonAdjust(true, p1, p0, q0, q1);
    }
}

inline fn subblockSegment(
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
    p3_ptr: *const u8,
    p2_ptr: *const u8,
    p1_ptr: *u8,
    p0_ptr: *u8,
    q0_ptr: *u8,
    q1_ptr: *u8,
    q2_ptr: *const u8,
    q3_ptr: *const u8,
) void {
    const p3 = u2s(p3_ptr.*);
    const p2 = u2s(p2_ptr.*);
    const p1 = u2s(p1_ptr.*);
    const p0 = u2s(p0_ptr.*);
    const q0 = u2s(q0_ptr.*);
    const q1 = u2s(q1_ptr.*);
    const q2 = u2s(q2_ptr.*);
    const q3 = u2s(q3_ptr.*);

    if (filterYes(interior_limit, edge_limit, p3, p2, p1, p0, q0, q1, q2, q3)) {
        const hv = isHev(hev_threshold, p1, p0, q0, q1);
        const a = (commonAdjust(hv, p1_ptr, p0_ptr, q0_ptr, q1_ptr) + 1) >> 1;
        if (!hv) {
            q1_ptr.* = s2u(q1 - a);
            p1_ptr.* = s2u(p1 + a);
        }
    }
}

inline fn mbSegment(
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
    p3_ptr: *const u8,
    p2_ptr: *u8,
    p1_ptr: *u8,
    p0_ptr: *u8,
    q0_ptr: *u8,
    q1_ptr: *u8,
    q2_ptr: *u8,
    q3_ptr: *const u8,
) void {
    const p3 = u2s(p3_ptr.*);
    const p2 = u2s(p2_ptr.*);
    const p1 = u2s(p1_ptr.*);
    const p0 = u2s(p0_ptr.*);
    const q0 = u2s(q0_ptr.*);
    const q1 = u2s(q1_ptr.*);
    const q2 = u2s(q2_ptr.*);
    const q3 = u2s(q3_ptr.*);

    if (filterYes(interior_limit, edge_limit, p3, p2, p1, p0, q0, q1, q2, q3)) {
        if (!isHev(hev_threshold, p1, p0, q0, q1)) {
            const w: i32 = clampI8(@as(i32, clampI8(p1 - q1)) + 3 * (q0 - p0));
            const a0: i32 = clampI8((27 * w + 63) >> 7);
            q0_ptr.* = s2u(q0 - a0);
            p0_ptr.* = s2u(p0 + a0);

            const a1: i32 = clampI8((18 * w + 63) >> 7);
            q1_ptr.* = s2u(q1 - a1);
            p1_ptr.* = s2u(p1 + a1);

            const a2: i32 = clampI8((9 * w + 63) >> 7);
            q2_ptr.* = s2u(q2 - a2);
            p2_ptr.* = s2u(p2 + a2);
        } else {
            _ = commonAdjust(true, p1_ptr, p0_ptr, q0_ptr, q1_ptr);
        }
    }
}

fn filterSimpleVEdge(plane: []u8, stride: usize, x: usize, y: usize, len: usize, edge_limit: i32) void {
    for (0..len) |r| {
        const base = (y + r) * stride + x;
        simpleSegment(edge_limit, &plane[base - 2], &plane[base - 1], &plane[base], &plane[base + 1]);
    }
}

fn filterSimpleHEdge(plane: []u8, stride: usize, x: usize, y: usize, len: usize, edge_limit: i32) void {
    for (0..len) |c| {
        const base = y * stride + x + c;
        simpleSegment(
            edge_limit,
            &plane[base - 2 * stride],
            &plane[base - stride],
            &plane[base],
            &plane[base + stride],
        );
    }
}

fn filterMbVEdge(
    plane: []u8,
    stride: usize,
    x: usize,
    y: usize,
    len: usize,
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
) void {
    for (0..len) |r| {
        const base = (y + r) * stride + x;
        mbSegment(
            hev_threshold,
            interior_limit,
            edge_limit,
            &plane[base - 4],
            &plane[base - 3],
            &plane[base - 2],
            &plane[base - 1],
            &plane[base],
            &plane[base + 1],
            &plane[base + 2],
            &plane[base + 3],
        );
    }
}

fn filterMbHEdge(
    plane: []u8,
    stride: usize,
    x: usize,
    y: usize,
    len: usize,
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
) void {
    for (0..len) |c| {
        const base = y * stride + x + c;
        mbSegment(
            hev_threshold,
            interior_limit,
            edge_limit,
            &plane[base - 4 * stride],
            &plane[base - 3 * stride],
            &plane[base - 2 * stride],
            &plane[base - stride],
            &plane[base],
            &plane[base + stride],
            &plane[base + 2 * stride],
            &plane[base + 3 * stride],
        );
    }
}

fn filterSubblockVEdge(
    plane: []u8,
    stride: usize,
    x: usize,
    y: usize,
    len: usize,
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
) void {
    for (0..len) |r| {
        const base = (y + r) * stride + x;
        subblockSegment(
            hev_threshold,
            interior_limit,
            edge_limit,
            &plane[base - 4],
            &plane[base - 3],
            &plane[base - 2],
            &plane[base - 1],
            &plane[base],
            &plane[base + 1],
            &plane[base + 2],
            &plane[base + 3],
        );
    }
}

fn filterSubblockHEdge(
    plane: []u8,
    stride: usize,
    x: usize,
    y: usize,
    len: usize,
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
) void {
    for (0..len) |c| {
        const base = y * stride + x + c;
        subblockSegment(
            hev_threshold,
            interior_limit,
            edge_limit,
            &plane[base - 4 * stride],
            &plane[base - 3 * stride],
            &plane[base - 2 * stride],
            &plane[base - stride],
            &plane[base],
            &plane[base + stride],
            &plane[base + 2 * stride],
            &plane[base + 3 * stride],
        );
    }
}

const FilterParams = struct {
    filter_level: i32,
    interior_limit: i32,
    hev_threshold: i32,
    mb_edge_limit: i32,
    sub_edge_limit: i32,
};

fn computeKeyframeParams(
    lf: LoopFilterConfig,
    seg: SegmentFilterConfig,
    mb: MbFilterInfo,
) FilterParams {
    var level: i32 = lf.level;
    if (seg.enabled) {
        if (seg.abs_mode) {
            level = seg.lf_levels[mb.segment_id];
        } else {
            level += seg.lf_levels[mb.segment_id];
        }
    }

    if (lf.delta_enabled) {
        // Keyframes always use reference frame 0 (INTRA / CURRENT_FRAME).
        level += lf.ref_deltas[0];
        if (mb.y_mode == .b_pred) {
            level += lf.mode_deltas[0];
        }
    }
    level = std.math.clamp(level, 0, 63);

    var interior: i32 = level;
    if (lf.sharpness > 0) {
        interior >>= if (lf.sharpness > 4) 2 else 1;
        const cap: i32 = 9 - @as(i32, lf.sharpness);
        if (interior > cap) interior = cap;
    }
    if (interior < 1) interior = 1;

    var hev: i32 = 0;
    if (level >= 40) {
        hev = 2;
    } else if (level >= 15) {
        hev = 1;
    }

    return .{
        .filter_level = level,
        .interior_limit = interior,
        .hev_threshold = hev,
        .mb_edge_limit = (level + 2) * 2 + interior,
        .sub_edge_limit = level * 2 + interior,
    };
}

/// Apply the RFC 6386 §15 in-loop deblocking filter to a reconstructed keyframe.
pub fn filterFrame(
    y_plane: []u8,
    y_stride: usize,
    u_plane: []u8,
    v_plane: []u8,
    uv_stride: usize,
    mb_w: usize,
    mb_h: usize,
    mb_infos: []const MbFilterInfo,
    lf: LoopFilterConfig,
    seg: SegmentFilterConfig,
) void {
    // RFC 6386 §9.4/§15.1: frame-level filter_level == 0 unconditionally disables loop filtering.
    if (lf.level == 0) return;

    for (0..mb_h) |mb_y| {
        const y0 = mb_y * 16;
        const uv_y0 = mb_y * 8;
        for (0..mb_w) |mb_x| {
            const mb = mb_infos[mb_y * mb_w + mb_x];
            const p = computeKeyframeParams(lf, seg, mb);
            if (p.filter_level == 0) continue;

            const x0 = mb_x * 16;
            const uv_x0 = mb_x * 8;
            const filter_internal = mb.has_nz or mb.y_mode == .b_pred;

            if (lf.use_simple) {
                // RFC 6386 §15.2: simple filter applies to luma only.
                if (mb_x > 0) {
                    filterSimpleVEdge(y_plane, y_stride, x0, y0, 16, p.mb_edge_limit);
                }
                if (filter_internal) {
                    filterSimpleVEdge(y_plane, y_stride, x0 + 4, y0, 16, p.sub_edge_limit);
                    filterSimpleVEdge(y_plane, y_stride, x0 + 8, y0, 16, p.sub_edge_limit);
                    filterSimpleVEdge(y_plane, y_stride, x0 + 12, y0, 16, p.sub_edge_limit);
                }
                if (mb_y > 0) {
                    filterSimpleHEdge(y_plane, y_stride, x0, y0, 16, p.mb_edge_limit);
                }
                if (filter_internal) {
                    filterSimpleHEdge(y_plane, y_stride, x0, y0 + 4, 16, p.sub_edge_limit);
                    filterSimpleHEdge(y_plane, y_stride, x0, y0 + 8, 16, p.sub_edge_limit);
                    filterSimpleHEdge(y_plane, y_stride, x0, y0 + 12, 16, p.sub_edge_limit);
                }
            } else {
                // RFC 6386 §15.3: normal filter applies to Y, U, and V in strict order.
                if (mb_x > 0) {
                    filterMbVEdge(y_plane, y_stride, x0, y0, 16, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                    filterMbVEdge(u_plane, uv_stride, uv_x0, uv_y0, 8, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                    filterMbVEdge(v_plane, uv_stride, uv_x0, uv_y0, 8, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                }
                if (filter_internal) {
                    filterSubblockVEdge(y_plane, y_stride, x0 + 4, y0, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockVEdge(y_plane, y_stride, x0 + 8, y0, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockVEdge(y_plane, y_stride, x0 + 12, y0, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockVEdge(u_plane, uv_stride, uv_x0 + 4, uv_y0, 8, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockVEdge(v_plane, uv_stride, uv_x0 + 4, uv_y0, 8, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                }
                if (mb_y > 0) {
                    filterMbHEdge(y_plane, y_stride, x0, y0, 16, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                    filterMbHEdge(u_plane, uv_stride, uv_x0, uv_y0, 8, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                    filterMbHEdge(v_plane, uv_stride, uv_x0, uv_y0, 8, p.hev_threshold, p.interior_limit, p.mb_edge_limit);
                }
                if (filter_internal) {
                    filterSubblockHEdge(y_plane, y_stride, x0, y0 + 4, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockHEdge(y_plane, y_stride, x0, y0 + 8, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockHEdge(y_plane, y_stride, x0, y0 + 12, 16, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockHEdge(u_plane, uv_stride, uv_x0, uv_y0 + 4, 8, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                    filterSubblockHEdge(v_plane, uv_stride, uv_x0, uv_y0 + 4, 8, p.hev_threshold, p.interior_limit, p.sub_edge_limit);
                }
            }
        }
    }
}

test "loop filter smooths gentle step edge and skips internal edges when empty non-B_PRED" {
    var y: [16 * 32]u8 = @splat(100);
    var u: [8 * 16]u8 = @splat(128);
    var v: [8 * 16]u8 = @splat(128);
    // Right MB starts at x = 16 with value 116 (gentle 16-level step across MB edge)
    for (0..16) |r| {
        @memset(y[r * 32 + 16 .. r * 32 + 32], 116);
    }
    const infos = [_]MbFilterInfo{
        .{ .segment_id = 0, .y_mode = .dc_pred, .has_nz = false },
        .{ .segment_id = 0, .y_mode = .dc_pred, .has_nz = false },
    };
    filterFrame(&y, 32, &u, &v, 16, 2, 1, &infos, .{ .level = 40, .sharpness = 0 }, .{});
    // Edge pixels 15 and 16 should have moved closer together
    try std.testing.expect(y[15] > 100);
    try std.testing.expect(y[16] < 116);
}
