//! A prompt chunk's plan (`MLX_SERVE_DSV41_PLAN`): a chunk whose Engram rows the page cache holds runs whole (`warm`),
//! with nothing to read behind a lead, and a chunk's halves are cut where they pad the fewest expert rows (`cut`),
//! each rank on its regular router GEMM. Wide halves take up to 32768 rows (`cutMax`), each one expert call.

const std = @import("std");
const seq_split = @import("seq_split.zig");

/// Token positions of a chunk the lead decision samples.
pub const probe_tokens: usize = 128;

/// The `i`-th of `n` evenly spaced positions of a chunk of `rows` rows.
pub fn position(rows: usize, n: usize, i: usize) usize {
    return (2 * i + 1) * rows / (2 * n);
}

/// Whether a chunk whose sample found `cached` of `sampled` Engram rows in the page cache runs whole: at 7/8 of them.
/// A repeated text finds all of them and a first-seen one about half (the n-grams other prompts share).
pub fn warm(cached: usize, sampled: usize) bool {
    return sampled > 0 and cached * 8 >= sampled * 7;
}

/// Added expert rows. The last `tail` rows of half B keep their original call width.
pub fn padded(rows: usize, at: usize, tail: usize, shape: anytype) usize {
    const b = rows - at - tail;
    return (shape.expertRows(at) - at) + (shape.expertRows(b) - b);
}

/// Minimize padding over cuts that preserve complete output runs and both ranks' GEMM class.
/// On equal padding balance the halves, rounding a tied middle span into half A.
pub fn cut(rows: usize, span: usize, out_run: usize, tail: usize, shape: anytype) ?usize {
    return cutMax(rows, span, out_run, tail, shape, seq_split.moe_rows);
}

/// `cut` with halves of up to `half_max` rows (`seq_split.halfMax`).
pub fn cutMax(rows: usize, span: usize, out_run: usize, tail: usize, shape: anytype, half_max: usize) ?usize {
    if (rows < 6144 or rows > 2 * half_max) return null;
    var best: ?usize = null;
    var best_pad: usize = std.math.maxInt(usize);
    var longest: usize = rows;
    var at = span;
    while (at < rows and at <= half_max) : (at += span) {
        if (!seq_split.validCutMax(rows, span, out_run, at, half_max) or !shape.fits(at)) continue;
        // Half B holds the retained tail whole; wide halves let the cut pass its start.
        if (tail > rows - at) continue;
        const pad = padded(rows, at, tail, shape);
        const length = @max(at, rows - at);
        if (pad < best_pad or (pad == best_pad and length <= longest)) {
            best = at;
            best_pad = pad;
            longest = length;
        }
    }
    return best;
}

// Release geometry for the pure cut tests. The model tests use the kernel's tile selector.
const ReleaseShape = struct {
    rows: usize,
    span: usize = 256,

    pub fn expertRows(s: ReleaseShape, n: usize) usize {
        if (n == 0 or (n >= 3072 and n % s.span == 0)) return n;
        return if (n <= 4096) 4096 else if (n <= 8192) 8192 else (n + s.span - 1) / s.span * s.span;
    }

    pub fn fits(s: ReleaseShape, at: usize) bool {
        return seq_split.Rows.init(@min(at, s.rows - at), s.span, 0).width >= 1707;
    }
};

test "dsv41 plan: the cut minimizes padded expert rows across admissible output runs" {
    // Chunk rows, spans per output run, retained expert rows, cut, padding.
    for ([_][5]usize{
        .{ 10718, 1, 0, 6656, 34 }, .{ 11351, 1, 0, 7424, 169 }, .{ 11351, 2, 0, 7680, 425 },
        .{ 8960, 4, 768, 4096, 0 }, .{ 6656, 1, 0, 3328, 0 }, .{ 6417, 1, 0, 3328, 1007 },
        .{ 13000, 1, 0, 4864, 56 }, .{ 8192, 3, 0, 3840, 0 },
    }) |case| {
        const rows, const run, const tail, const at, const pad = case;
        const shape: ReleaseShape = .{ .rows = rows };
        try std.testing.expectEqual(@as(?usize, at), cut(rows, shape.span, run, tail, shape));
        try std.testing.expectEqual(pad, padded(rows, at, tail, shape));
    }
    for ([_]usize{ 6144, 6400, 16385 }) |rows|
        try std.testing.expectEqual(null, cut(rows, 256, 1, 0, ReleaseShape{ .rows = rows }));
    try std.testing.expectEqual(null, cut(8192, 256, 32, 0, ReleaseShape{ .rows = 8192 }));
}

test "dsv41 half wide: a chunk past 16384 rows cuts into halves of up to 32768 rows with the least padding" {
    const wide = seq_split.wide_half_rows;
    // Chunk rows, retained expert rows, cut, padding. Whole spans halve in the middle. A ragged chunk does too, and
    // the half with its short last span pads to whole spans: the 44k prompt as one chunk runs 22016 + 22103 rows.
    // 16895 rows (a merged short tail) keep the plain split's last 511-row call: half B runs 7936 rows, then those.
    for ([_][4]usize{
        .{ 32768, 0, 16384, 0 }, .{ 27735, 0, 13824, 169 }, .{ 27103, 0, 13568, 33 }, .{ 16895, 511, 8448, 0 },
        .{ 24576, 0, 12288, 0 }, .{ 30000, 0, 15104, 208 }, .{ 44119, 0, 22016, 169 }, .{ 65536, 0, 32768, 0 },
    }) |case| {
        const rows, const tail, const at, const pad = case;
        const shape: ReleaseShape = .{ .rows = rows };
        try std.testing.expectEqual(@as(?usize, at), cutMax(rows, shape.span, 1, tail, shape, wide));
        try std.testing.expectEqual(pad, padded(rows, at, tail, shape));
        // The default bound leaves these chunks to the plain split.
        try std.testing.expectEqual(null, cut(rows, shape.span, 1, tail, shape));
    }
    try std.testing.expectEqual(null, cutMax(65537, 256, 1, 0, ReleaseShape{ .rows = 65537 }, wide));
    // Every chunk the default bound cuts gets the same cut from `seq_split.halfMax`'s bound with the switch on.
    var rows: usize = 6144;
    while (rows <= 2 * seq_split.moe_rows) : (rows += 1) {
        const shape: ReleaseShape = .{ .rows = rows };
        try std.testing.expectEqual(cut(rows, 256, 1, 0, shape), cutMax(rows, 256, 1, 0, shape, seq_split.halfMax(rows, true)));
    }
    // Both halves of every wide cut fit, and one of them takes the ragged rows into a call it nearly fills.
    rows = 2 * seq_split.moe_rows + 1;
    while (rows <= 2 * wide) : (rows += 1) {
        const shape: ReleaseShape = .{ .rows = rows };
        const at = cutMax(rows, 256, 1, 0, shape, wide) orelse continue;
        try std.testing.expect(at % 256 == 0 and at <= wide and rows - at <= wide);
        try std.testing.expect(padded(rows, at, 0, shape) < 256);
    }
}

test "dsv41 half wide: a cut keeps the retained expert rows whole in half B" {
    const wide = seq_split.wide_half_rows;
    var rows: usize = 2 * seq_split.moe_rows + 1;
    while (rows <= wide) : (rows += 1) {
        const tail = (rows - 1) % seq_split.moe_rows + 1;
        const at = cutMax(rows, 256, 1, tail, ReleaseShape{ .rows = rows }, wide) orelse continue;
        try std.testing.expect(rows - at >= tail);
    }
}

test "dsv41 plan: a cheaper cut cannot override the model's shape guard" {
    const Fixed = struct {
        pub fn expertRows(_: @This(), n: usize) usize {
            return (ReleaseShape{ .rows = 11351 }).expertRows(n);
        }
        pub fn fits(_: @This(), at: usize) bool {
            return at == 5632;
        }
    };
    try std.testing.expectEqual(@as(?usize, 5632), cut(11351, 256, 1, 0, Fixed{}));
}

test "dsv41 plan: the sample spreads over the chunk, and the lead goes at seven cached rows in eight" {
    for ([_]usize{ 4096, 11351, 16384 }) |rows| {
        var last: usize = 0;
        for (0..probe_tokens) |i| {
            const p = position(rows, probe_tokens, i);
            try std.testing.expect(p < rows and (i == 0 or p > last));
            last = p;
        }
        try std.testing.expect(position(rows, probe_tokens, 0) < rows / probe_tokens);
        try std.testing.expect(last >= rows - rows / probe_tokens);
    }
    try std.testing.expect(warm(8, 8));
    try std.testing.expect(warm(7, 8));
    try std.testing.expect(!warm(6, 8));
    try std.testing.expect(!warm(0, 0));
}
