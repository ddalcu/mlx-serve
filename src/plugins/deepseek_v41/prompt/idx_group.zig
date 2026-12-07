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

const std = @import("std");

/// The most indexer scratch a wide layer holds at once (2.5 GiB).
pub const bound_bytes: u64 = 5 << 29;
/// A cell's most scratch bytes: the f32 scores, the bool candidate mask and the f32 masked scores.
pub const cell_bytes: u64 = 9;
/// Chunk start from which a tensor-parallel wide index layer row-shards spans across ranks:
/// past it one wide scan costs more than gathering the compact int32 picks.
pub const sp_auto_p0: usize = 8192;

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

/// Whether auto TP row-sharded indexing activates for a wide chunk at `p0`.
pub fn spAutoActive(tp_size: usize, p0: usize, span: usize, region_rows: usize, L: usize) bool {
    return tp_size >= 2 and p0 >= sp_auto_p0 and span > region_rows and L > 0;
}

/// Whether wide prefill emits compact int32 candidate block IDs so later index layers score only the `kb * bs`
/// candidate keys instead of all `nb` keys.
pub fn gatherWideOn(nb: usize, bs: usize, kb: usize, topk: usize) bool {
    if (bs == 0 or kb == 0) return false;
    return nb > (3 * kb * bs) / 2 and (kb -| 1) * bs >= topk;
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
    try testing.expect(!spAutoActive(1, sp_auto_p0, 256, 16, 512));
    try testing.expect(!spAutoActive(2, sp_auto_p0 - 1, 256, 16, 512));
    try testing.expect(!spAutoActive(2, sp_auto_p0, 16, 16, 512));
    try testing.expect(!spAutoActive(2, sp_auto_p0, 256, 16, 0));
    try testing.expect(spAutoActive(2, sp_auto_p0, 256, 16, 512));
    try testing.expect(spAutoActive(3, sp_auto_p0 + 1, 256, 16, 59));
    try testing.expect(spAutoActive(4, 16384, 256, 16, 8192));

    // Release candidate-block gather gate: nb > 1.5 * kb * bs = 24576 and (kb - 1) * bs >= topk.
    try testing.expect(!gatherWideOn(24576, 8, 2048, 512));
    try testing.expect(gatherWideOn(24577, 8, 2048, 512));
    try testing.expect(gatherWideOn(65536, 8, 2048, 512));
    try testing.expect(!gatherWideOn(65536, 8, 64, 512));
    try testing.expect(!gatherWideOn(65536, 0, 2048, 512));
}

test "idx_group: TP row-sharded selection with padding and local cand propagation matches unsharded picks" {
    const k_top = Sel.topk;
    for ([_]usize{ 9, 59, 61, 64 }) |L| {
        const n_spans = (L + Sel.span - 1) / Sel.span;
        for ([_]usize{ 0, 40 }) |p0| {
            // Unsharded reference over every span (including a partial trailing span for odd L).
            var ref_cand: [64][32]bool = undefined;
            var ref_picks: [64 * k_top]i32 = @splat(-7);
            for (0..n_spans) |si| {
                const lo = si * Sel.span;
                const hi = @min(L, lo + Sel.span);
                const nb = (p0 + hi) / Sel.ratio;
                const n_blocks = (nb + Sel.bs - 1) / Sel.bs;
                const kk = @min(k_top, nb);
                var s: [256]f32 = undefined;
                for (lo..hi) |row| {
                    const lens = (p0 + row + 1) / Sel.ratio;
                    var blocks: [32]f32 = undefined;
                    for (0..n_blocks) |b| {
                        var mx: f32 = -std.math.inf(f32);
                        for (b * Sel.bs..@min(nb, b * Sel.bs + Sel.bs)) |cix| {
                            if (cix < lens) mx = @max(mx, Sel.score(0, p0 + row, cix));
                        }
                        blocks[b] = mx;
                    }
                    blocks[(lens - 1) / Sel.bs] = std.math.inf(f32);
                    var chosen: [Sel.kb]i32 = undefined;
                    Sel.topK(blocks[0..n_blocks], n_blocks, &chosen);
                    ref_cand[row] = @splat(false);
                    for (chosen) |b| if (blocks[@intCast(b)] > -std.math.inf(f32)) {
                        ref_cand[row][@intCast(b)] = true;
                    };
                    for (0..nb) |cix| s[cix] = if (cix < lens and ref_cand[row][cix / Sel.bs]) Sel.score(1, p0 + row, cix) else -std.math.inf(f32);
                    var idx: [k_top]i32 = @splat(0);
                    Sel.topK(s[0..nb], nb, idx[0..kk]);
                    for (0..k_top) |j| ref_picks[row * k_top + j] = if (j >= kk) -2 else if (idx[j] < @as(i32, @intCast(lens))) idx[j] else -1;
                }
            }

            // Sharded across tp.size = 2, 3, 4: each rank computes its shard, pads to identical [sum_sr, k_top],
            // gathers in rank order, strips padding, and keeps only its own shard of cand for layer 1.
            for ([_]usize{ 2, 3, 4 }) |tp_size| {
                var sum_sr: usize = 0;
                for (0..n_spans) |si| {
                    const lo = si * Sel.span;
                    const hi = @min(L, lo + Sel.span);
                    sum_sr += shardRows(hi - lo, tp_size);
                }
                var gathered: [4 * 64 * k_top]i32 = @splat(-9);
                for (0..tp_size) |rank| {
                    var off: usize = 0;
                    for (0..n_spans) |si| {
                        const lo = si * Sel.span;
                        const hi = @min(L, lo + Sel.span);
                        const rows_k = hi - lo;
                        const sr = shardRange(rows_k, rank, tp_size);
                        const nb = (p0 + hi) / Sel.ratio;
                        const n_blocks = (nb + Sel.bs - 1) / Sel.bs;
                        const kk = @min(k_top, nb);
                        var s: [256]f32 = undefined;
                        for (0..sr.padded) |j| {
                            const dst = ((rank * sum_sr) + off + j) * k_top;
                            if (sr.lo + j >= sr.hi) {
                                @memset(gathered[dst..][0..k_top], -1);
                                continue;
                            }
                            const row = lo + sr.lo + j;
                            const lens = (p0 + row + 1) / Sel.ratio;
                            var blocks: [32]f32 = undefined;
                            for (0..n_blocks) |b| {
                                var mx: f32 = -std.math.inf(f32);
                                for (b * Sel.bs..@min(nb, b * Sel.bs + Sel.bs)) |cix| {
                                    if (cix < lens) mx = @max(mx, Sel.score(0, p0 + row, cix));
                                }
                                blocks[b] = mx;
                            }
                            blocks[(lens - 1) / Sel.bs] = std.math.inf(f32);
                            var chosen: [Sel.kb]i32 = undefined;
                            Sel.topK(blocks[0..n_blocks], n_blocks, &chosen);
                            var local_cand: [32]bool = @splat(false);
                            for (chosen) |b| if (blocks[@intCast(b)] > -std.math.inf(f32)) {
                                local_cand[@intCast(b)] = true;
                            };
                            for (0..nb) |cix| s[cix] = if (cix < lens and local_cand[cix / Sel.bs]) Sel.score(1, p0 + row, cix) else -std.math.inf(f32);
                            var idx: [k_top]i32 = @splat(0);
                            Sel.topK(s[0..nb], nb, idx[0..kk]);
                            for (0..k_top) |c| gathered[dst + c] = if (c >= kk) -2 else if (idx[c] < @as(i32, @intCast(lens))) idx[c] else -1;
                        }
                        off += sr.padded;
                    }
                    try testing.expectEqual(sum_sr, off);
                }

                // Unpack gathered [tp_size, sum_sr, k_top] back into [L, k_top] by stripping padding per span.
                var unpacked: [64 * k_top]i32 = @splat(-7);
                var off: usize = 0;
                for (0..n_spans) |si| {
                    const lo = si * Sel.span;
                    const hi = @min(L, lo + Sel.span);
                    const rows_k = hi - lo;
                    const sr = shardRows(rows_k, tp_size);
                    var written: usize = 0;
                    for (0..tp_size) |rank| {
                        for (0..sr) |j| {
                            if (written >= rows_k) break;
                            const src = ((rank * sum_sr) + off + j) * k_top;
                            @memcpy(unpacked[(lo + written) * k_top ..][0..k_top], gathered[src..][0..k_top]);
                            written += 1;
                        }
                    }
                    try testing.expectEqual(rows_k, written);
                    off += sr;
                }
                try testing.expectEqualSlices(i32, ref_picks[0 .. L * k_top], unpacked[0 .. L * k_top]);
            }
        }
    }
}
