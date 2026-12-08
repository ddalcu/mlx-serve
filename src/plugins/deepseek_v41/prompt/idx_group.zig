//! A wide prompt layer's indexer spans in groups, MLX-free (the MLX side is a few lines in deepseek_v41.zig's
//! `wideLayer`). Std only, tested by `zig build test`. The bank's bill is as before (: "Group only, keep
//! the bill").
//!
//! An index layer (`ly.idx`) runs its indexer once a 256-row attention span (`attention` -> `indexer`), and a span holds
//! `[span, nb]` cells of scratch until its picks are made: the f32 scores, and in the layers after the candidate source
//! the candidate mask (bool) and the masked scores (f32), 9 bytes a cell at most (`cell_bytes`). The layer's spans are
//! built before the layer is evaluated, and MLX frees a span's scratch only once the GPU has run its picks, so a layer
//! can hold every span's scratch at once: 64 spans x 256 rows x nb cells, about 38 GB at nb 262144 (a 256K prompt).
//! `groupSpans` is how many spans the layer builds before it evaluates their picks: all of them
//! while the whole layer's scratch fits in `bound_bytes`, so short prompts run exactly as before, else the most spans
//! whose scratch fits, at least one. Each span's own graph is untouched (the same kernels over the same inputs), so its
//! bytes are; only where the layer's evaluation is cut moves.
//!
//! The split: a tensor group's ranks hold the same index queries and keys, so each scores only its own rows of a span
//! and one all-gather a group hands every rank all the picks (`partRows`, deepseek_v41.zig's `idxSplitGroup`). A rank's
//! rows are whole score tiles of the span, so its launch runs the threadgroups the span's own launch runs over those
//! rows (the wide NAX scorers: a simdgroup a row), on the same inputs: the picks are the same int32 words. A span that
//! does not divide so is scored whole by every rank, as without the split.

const std = @import("std");

/// The most indexer scratch a wide layer holds at once (2.5 GiB).
pub const bound_bytes: u64 = 5 << 29;
/// A cell's most scratch bytes: the f32 scores, the bool candidate mask and the f32 masked scores.
pub const cell_bytes: u64 = 9;
/// Chunk start from which a tensor-parallel wide index layer row-shards spans across ranks:
/// past 64k the wide scan outweighs the grouped `all_gather` + eval sync on 2-rank TB5 TP.
pub const sp_auto_p0: usize = 65536;

/// Keep the 5120 × 1024 pool projection on the Ultra's split-K path and its reduction order.
pub fn compressSpans(span: usize, rows: usize, p0: usize, ratio: usize) usize {
    return if (span == 256 and rows >= 1024 and rows % 1024 == 0 and p0 % 2 == 0 and ratio == 2) 4 else 1;
}

/// The 3328-row lead has three full groups and one original span. Clip the final run at the chunk end.
pub fn compressRun(span: usize, rows: usize, p0: usize, ratio: usize) usize {
    return compressSpans(span, if (rows == 3328) 3072 else rows, p0, ratio);
}

/// The spans of `n_spans` (each `span` rows, `nb` compressed positions their indexer scores) a wide layer builds before it
/// evaluates their picks.
pub fn groupSpans(n_spans: usize, span: usize, nb: usize) usize {
    const per: u64 = @as(u64, span) * nb * cell_bytes;
    if (per == 0 or @as(u64, n_spans) * per <= bound_bytes) return n_spans;
    return @intCast(@max(1, bound_bytes / per));
}

/// Whether span `k` (0-based) of `n_spans` ends a group of `g` before the layer's own evaluation: its picks and the ones
/// before it in the group are evaluated there (the last group is the layer's own evaluation).
pub fn endsGroup(k: usize, g: usize, n_spans: usize) bool {
    return g < n_spans and (k + 1) % g == 0 and k + 1 < n_spans;
}

/// Padded row height each rank produces for a span of `rows` rows across `size` TP ranks so `all_gather`
/// always receives identical shapes on every rank.
pub fn shardRows(rows: usize, size: usize) usize {
    return (rows + size - 1) / size;
}

/// Row slice `[lo, hi)` owned by TP `rank` of `size` inside a `rows`-row span, padded to `padded` rows for `all_gather`.
pub const ShardRange = struct { lo: usize, hi: usize, padded: usize };

pub fn shardRange(rows: usize, rank: usize, size: usize) ShardRange {
    const padded = shardRows(rows, size);
    return .{
        .lo = @min(rows, rank * padded),
        .hi = @min(rows, (rank + 1) * padded),
        .padded = padded,
    };
}

/// Whether auto TP row-sharded indexing activates for a wide chunk at `p0` (NAX GPUs only).
pub fn spAutoActive(nax: bool, tp_size: usize, p0: usize, span: usize, region_rows: usize, L: usize) bool {
    return nax and tp_size >= 2 and p0 >= sp_auto_p0 and span > region_rows and L > 0;
}

/// Whether wide prefill emits compact int32 candidate block IDs so later index layers score only the `kb * bs`
/// candidate keys instead of all `nb` keys.
pub fn gatherWideOn(nb: usize, bs: usize, kb: usize, topk: usize) bool {
    if (bs == 0 or kb == 0) return false;
    return @as(u128, nb) * 2 > @as(u128, 3) * kb * bs and @as(u128, kb - 1) * bs >= topk;
}
/// The query rows of one tile of the matrix-unit scorer (`idx_nax.metal`'s BM past 16 rows, `idxNaxGeom`). The wide NAX
/// scorers run a simdgroup a row, the tiled and scalar scorers and the top-k one threadgroup a row.
pub const tile_rows: usize = 32;

/// The rows each of `ranks` tensor ranks scores of a span of `rows` rows whose last row sees `nb` groups, 0 where every
/// rank scores the whole span: rank `i` takes rows [i * part, (i + 1) * part), whole tiles, so the picks are the span's
/// own. A span keeping fewer than `topk` picks a row (fewer groups seen) is scored whole.
pub fn partRows(rows: usize, nb: usize, topk: usize, ranks: usize) usize {
    if (ranks < 2 or nb < topk or rows % (ranks * tile_rows) != 0) return 0;
    return rows / ranks;
}

// ── tests ──
const testing = std.testing;

test "idx_group: a short prompt's layer runs as one group, a long one's in groups under the bound" {
    // 16K: 64 spans x 256 rows x 16384 cells x 9 B = 2.42 GB, under 2.5 GiB: one group, no cut
    try testing.expectEqual(@as(usize, 64), groupSpans(64, 256, 16384));
    try testing.expectEqual(@as(usize, 64), groupSpans(64, 256, 8192));
    try testing.expectEqual(@as(usize, 1), groupSpans(1, 256, 1)); // one span alone: its own group
    // 64K's last chunk (nb 65536): 17 spans a group; 256K's (262144): 4; 278528: 4
    try testing.expectEqual(@as(usize, 17), groupSpans(64, 256, 65536));
    try testing.expectEqual(@as(usize, 4), groupSpans(64, 256, 262144));
    try testing.expectEqual(@as(usize, 4), groupSpans(64, 256, 278528));
    // a group's scratch is under the bound wherever the layer's is cut
    for ([_]usize{ 16385, 32768, 65536, 131072, 262144, 278528, 1047488 }) |nb| {
        const g = groupSpans(64, 256, nb);
        try testing.expect(g >= 1 and g <= 64);
        if (g < 64) try testing.expect(@as(u64, g) * 256 * nb * cell_bytes <= bound_bytes or g == 1);
    }
}

test "idx_group: the cuts cover every span once, in order" {
    for ([_]usize{ 1, 2, 3, 4, 17, 35, 63, 64 }) |g| {
        var groups: usize = 0;
        var start: usize = 0;
        var seen: usize = 0;
        for (0..64) |k| {
            seen += 1;
            if (endsGroup(k, g, 64)) {
                try testing.expect(k + 1 - start <= g);
                start = k + 1;
                groups += 1;
            }
        }
        try testing.expectEqual(@as(usize, 64), seen);
        try testing.expect(64 - start <= g); // the layer's own evaluation takes the last group
        try testing.expectEqual(if (g >= 64) @as(usize, 0) else (64 + g - 1) / g - 1, groups);
    }
}

// The selection, grouped and ungrouped, on a synthetic case: a CPU model of one index layer's per-span selection as
// `attention` -> `indexerQ` makes it (each span at its own p0, its rows' scores over the groups they see, the candidate
// source's top blocks with a row's newest block pinned, the later layer's scores inside them, top-k in a fixed order
// (larger first, then the lower index), -1 for a pick past what the row sees), over a chunk's spans with the layer's
// evaluation cut every g spans (`endsGroup`) and uncut. A span's picks are a function of its own inputs alone, so every
// cut gives the same picks; on the GPU the same holds for MLX's evaluation (the same kernels over the same inputs), which
// the box's byte gate checks.
const Sel = struct {
    const L = 64;
    const span = 8;
    const ratio = 1;
    const bs = 4; // candidate block size
    const kb = 2; // candidate blocks kept (the newest pinned, one by score)
    const topk = 5;

    fn score(layer: usize, pos: usize, col: usize) f32 {
        // deterministic, with ties: a hash folded to 7 levels
        const h = (layer *% 2654435761 +% pos *% 40503 +% col *% 2246822519) % 7;
        return @floatFromInt(h);
    }
    /// One row's top-k over the first `n` of `s`: larger first, the lower index on ties.
    fn topK(s: []const f32, n: usize, out: []i32) void {
        var used: [256]bool = @splat(false);
        for (out) |*o| {
            var best: ?usize = null;
            for (0..n) |cix| {
                if (used[cix]) continue;
                if (best == null or s[cix] > s[best.?]) best = cix;
            }
            used[best.?] = true;
            o.* = @intCast(best.?);
        }
    }
    /// One span: rows [r0, r0 + span) of a chunk at `p0`, at the span's own position (`attention`'s p0 + lo): the
    /// candidate source's blocks into `cand`, then the later layer's picks into `picks` (`topk` a row, row-major).
    fn spanRows(p0: usize, r0: usize, cand: [][32]bool, picks: []i32) void {
        const sp0 = p0 + r0;
        const nb = (sp0 + span) / ratio;
        const n_blocks = (nb + bs - 1) / bs;
        const k = @min(topk, nb);
        var s: [256]f32 = undefined;
        for (0..span) |l| {
            const row = r0 + l;
            const lens = (sp0 + l + 1) / ratio;
            var blocks: [32]f32 = undefined;
            for (0..n_blocks) |b| {
                var mx: f32 = -std.math.inf(f32);
                for (b * bs..@min(nb, b * bs + bs)) |cix| {
                    if (cix < lens) mx = @max(mx, score(0, sp0 + l, cix));
                }
                blocks[b] = mx;
            }
            blocks[(lens - 1) / bs] = std.math.inf(f32);
            var chosen: [kb]i32 = undefined;
            topK(blocks[0..n_blocks], n_blocks, &chosen);
            cand[row] = @splat(false);
            for (chosen) |b| {
                if (blocks[@intCast(b)] > -std.math.inf(f32)) cand[row][@intCast(b)] = true;
            }
            for (0..nb) |cix| s[cix] = if (cix < lens and cand[row][cix / bs]) score(1, sp0 + l, cix) else -std.math.inf(f32);
            var idx: [topk]i32 = @splat(0);
            topK(s[0..nb], nb, idx[0..k]);
            for (0..topk) |j| picks[row * topk + j] = if (j >= k) -2 else if (idx[j] < @as(i32, @intCast(lens))) idx[j] else -1;
        }
    }
};

test "idx_group: grouped and ungrouped selections are identical on a synthetic case" {
    const n_spans = Sel.L / Sel.span;
    for ([_]usize{ 0, 40 }) |p0| {
        // uncut: the layer's spans in one evaluation
        var cand_all: [Sel.L][32]bool = undefined;
        var picks_all: [Sel.L * Sel.topk]i32 = undefined;
        for (0..n_spans) |k| Sel.spanRows(p0, k * Sel.span, &cand_all, &picks_all);
        for ([_]usize{ 1, 2, 3, 5, n_spans }) |g| {
            var cand: [Sel.L][32]bool = undefined;
            var picks: [Sel.L * Sel.topk]i32 = undefined;
            @memset(&picks, -7);
            // cut every g spans, as wideLayer cuts its evaluation
            var start: usize = 0;
            for (0..n_spans) |k| {
                if (endsGroup(k, g, n_spans) or k + 1 == n_spans) {
                    for (start..k + 1) |j| Sel.spanRows(p0, j * Sel.span, &cand, &picks);
                    start = k + 1;
                }
            }
            try testing.expectEqual(@as(usize, n_spans), start);
            try testing.expectEqualSlices(i32, &picks_all, &picks);
            for (0..Sel.L) |row| try testing.expectEqualSlices(bool, &cand_all[row], &cand[row]);
        }
        // the case has picks a row does not see (-1) at the context's start, and real picks everywhere
        var unseen: usize = 0;
        var real: usize = 0;
        for (picks_all) |v| {
            unseen += @intFromBool(v == -1);
            real += @intFromBool(v >= 0);
        }
        if (p0 == 0) try testing.expect(unseen > 0);
        try testing.expect(real > Sel.L);
    }
}

test "idx_group: TP row shards partition every row once with identical padded shapes across tp sizes and odd L" {
    for ([_]usize{ 2, 3, 4, 8 }) |size| {
        for ([_]usize{ 1, 2, 3, 5, 17, 137, 255, 256, 257 }) |rows| {
            const sr = shardRows(rows, size);
            try testing.expect(sr >= 1);
            try testing.expect(sr * size >= rows);
            try testing.expect((sr - 1) * size < rows);
            var covered: usize = 0;
            for (0..size) |rank| {
                const r = shardRange(rows, rank, size);
                try testing.expectEqual(sr, r.padded);
                try testing.expectEqual(covered, r.lo);
                try testing.expect(r.hi >= r.lo and r.hi <= rows);
                try testing.expect(r.hi - r.lo <= sr);
                covered = r.hi;
            }
            try testing.expectEqual(rows, covered);
        }
    }
    try testing.expect(!spAutoActive(false, 2, sp_auto_p0, 256, 16, 512));
    try testing.expect(!spAutoActive(false, 4, sp_auto_p0 + 8192, 256, 16, 8192));
    try testing.expect(!spAutoActive(true, 1, sp_auto_p0, 256, 16, 512));
    try testing.expect(!spAutoActive(true, 2, sp_auto_p0 - 1, 256, 16, 512));
    try testing.expect(!spAutoActive(true, 4, 16384, 256, 16, 8192));
    try testing.expect(!spAutoActive(true, 2, sp_auto_p0, 16, 16, 512));
    try testing.expect(!spAutoActive(true, 2, sp_auto_p0, 256, 16, 0));
    try testing.expect(spAutoActive(true, 2, sp_auto_p0, 256, 16, 512));
    try testing.expect(spAutoActive(true, 3, sp_auto_p0 + 1, 256, 16, 59));
    try testing.expect(spAutoActive(true, 4, sp_auto_p0 + 8192, 256, 16, 8192));

    // Release candidate-block gather gate: nb > 1.5 * kb * bs = 24576 and (kb - 1) * bs >= topk.
    try testing.expect(!gatherWideOn(24576, 8, 2048, 512));
    try testing.expect(gatherWideOn(24577, 8, 2048, 512));
    try testing.expect(gatherWideOn(65536, 8, 2048, 512));
    try testing.expect(gatherWideOn(65536, 8, 65, 512));
    try testing.expect(!gatherWideOn(65536, 8, 64, 512));
    try testing.expect(!gatherWideOn(65536, 0, 2048, 512));
    try testing.expect(!gatherWideOn(65536, 0, 2048, 0));
    try testing.expect(!gatherWideOn(100, std.math.maxInt(u32), std.math.maxInt(u32), 512));
}

test "idx_group: group complete ratio-two compression spans without crossing a partial group" {
    const expect = std.testing.expectEqual;
    try expect(@as(usize, 4), compressSpans(256, 8192, 0, 2));
    try expect(@as(usize, 4), compressSpans(256, 4096, 2048, 2));
    try expect(@as(usize, 1), compressSpans(256, 3328, 0, 2));
    try expect(@as(usize, 4), compressRun(256, 3328, 0, 2));
    try expect(@as(usize, 4), compressRun(256, 3328, 3328, 2));
    try expect(@as(usize, 1), compressRun(256, 3328, 1, 2));
    try expect(@as(usize, 1), compressRun(256, 3327, 0, 2));
    try expect(@as(usize, 1), compressSpans(256, 8191, 0, 2));
    try expect(@as(usize, 1), compressSpans(256, 8192, 1, 2));
    try expect(@as(usize, 1), compressSpans(128, 8192, 0, 2));
    try expect(@as(usize, 1), compressSpans(256, 8192, 0, 1));
}

test "idx_group: a span splits into whole score tiles, one part a rank, or not at all" {
    try testing.expectEqual(@as(usize, 128), partRows(256, 4096, 512, 2));
    try testing.expectEqual(@as(usize, 64), partRows(256, 4096, 512, 4));
    try testing.expectEqual(@as(usize, 96), partRows(192, 512, 512, 2));
    try testing.expectEqual(@as(usize, 32), partRows(64, 600, 512, 2));
    try testing.expectEqual(@as(usize, 32), partRows(96, 4096, 512, 3));
    // a part that is not whole tiles: an odd span, a short one, three ranks of 256 rows
    for ([_]usize{ 0, 1, 8, 40, 100, 127, 160, 255 }) |rows| try testing.expectEqual(@as(usize, 0), partRows(rows, 4096, 512, 2));
    try testing.expectEqual(@as(usize, 0), partRows(256, 4096, 512, 3));
    // fewer groups than picks; no group to split with
    try testing.expectEqual(@as(usize, 0), partRows(256, 511, 512, 2));
    try testing.expectEqual(@as(usize, 0), partRows(256, 4096, 512, 1));
    try testing.expectEqual(@as(usize, 0), partRows(256, 4096, 512, 0));
}

// The split on a synthetic case: a CPU model of an index layer without candidate blocks (an encoder source), each row's
// top-k of the groups it sees, over a chunk's spans in groups of g. In a group each rank makes its rows of the spans that
// split, in span order; the ranks' rows stack in rank order, as the all-gather stacks them; each span reads its rows back
// as deepseek_v41.zig's `idxSplitGroup` does (rank-major `[ranks, total, topk]`, the span's rows from its offset). A span
// that does not split is made whole. The picks must be the unsplit layer's.
const Split = struct {
    const span = 128;
    const ratio = 2;
    const topk = 80;
    const L = 3 * span + 40; // a short last span
    const n_spans = (L + span - 1) / span;

    fn bounds(k: usize) [2]usize {
        return .{ k * span, @min(L, (k + 1) * span) };
    }
    /// The picks of the row at `pos` in a span whose last row sees `nb` groups: larger first, the lower index on ties, -1
    /// for a pick past what the row sees; `out.len` is the span's picks a row.
    fn rowPicks(pos: usize, nb: usize, out: []i32) void {
        const lens = (pos + 1) / ratio;
        var s: [512]f32 = undefined;
        for (0..nb) |c| s[c] = if (c < lens) @floatFromInt((pos *% 40503 +% c *% 2246822519) % 7) else -std.math.inf(f32);
        var used: [512]bool = @splat(false);
        for (out) |*o| {
            var best: ?usize = null;
            for (0..nb) |c| {
                if (!used[c] and (best == null or s[c] > s[best.?])) best = c;
            }
            used[best.?] = true;
            o.* = if (best.? < lens) @intCast(best.?) else -1;
        }
    }
    /// The chunk's picks at `p0` (`topk` slots a row, -2 past a span's own picks a row), split over `ranks` in groups of
    /// `g` spans (`ranks` 1: unsplit); the spans that split are counted in `split`.
    fn picks(p0: usize, ranks: usize, g: usize, out: *[L * topk]i32, split: *usize) void {
        @memset(out, -2);
        var all: [L * topk]i32 = undefined;
        var part: [n_spans]usize = undefined;
        var start: usize = 0;
        for (0..n_spans) |k| {
            if (!endsGroup(k, g, n_spans) and k + 1 != n_spans) continue;
            // each rank's rows of the group's spans that split, stacked in rank order
            var total: usize = 0;
            for (start..k + 1) |j| {
                const lo, const hi = bounds(j);
                part[j] = partRows(hi - lo, (p0 + hi) / ratio, topk, ranks);
                total += part[j];
            }
            for (0..ranks) |i| {
                var off: usize = 0;
                for (start..k + 1) |j| {
                    const lo, const hi = bounds(j);
                    for (0..part[j]) |l| rowPicks(p0 + lo + i * part[j] + l, (p0 + hi) / ratio, all[(i * total + off + l) * topk ..][0..topk]);
                    off += part[j];
                }
            }
            // each span's rows read back, or made whole
            var off: usize = 0;
            for (start..k + 1) |j| {
                const lo, const hi = bounds(j);
                const nb = (p0 + hi) / ratio;
                if (part[j] == 0) {
                    for (lo..hi) |row| rowPicks(p0 + row, nb, out[row * topk ..][0..@min(topk, nb)]);
                    continue;
                }
                for (0..ranks) |i| for (0..part[j]) |l| {
                    @memcpy(out[(lo + i * part[j] + l) * topk ..][0..topk], all[(i * total + off + l) * topk ..][0..topk]);
                };
                off += part[j];
                split.* += 1;
            }
            start = k + 1;
        }
    }
};

test "idx_group: the ranks' rows of a group, stacked and read back, are the unsplit picks on a synthetic case" {
    // p0 0: the first span sees fewer groups than it keeps picks, and some rows see fewer still (-1)
    for ([_]usize{ 0, 37, 500 }) |p0| {
        var whole: [Split.L * Split.topk]i32 = undefined;
        var none_split: usize = 0;
        Split.picks(p0, 1, Split.n_spans, &whole, &none_split);
        try testing.expectEqual(@as(usize, 0), none_split);
        for ([_]usize{ 2, 4 }) |ranks| for ([_]usize{ 1, 2, 3, Split.n_spans }) |g| {
            var got: [Split.L * Split.topk]i32 = undefined;
            var split: usize = 0;
            Split.picks(p0, ranks, g, &got, &split);
            try testing.expectEqualSlices(i32, &whole, &got);
            // the whole spans split but the first at p0 0; the short last span never does
            try testing.expectEqual(@as(usize, if (p0 == 0) 2 else 3), split);
        };
        var unseen: usize = 0;
        for (whole) |v| unseen += @intFromBool(v == -1);
        if (p0 == 0) try testing.expect(unseen > 0);
    }
}
