//! Target tap helpers for the DSpine2 drafter.
//!
//! The QSA reader of every DSpine2 layer attends to a normalized view of the target's
//! sparse-attention cache (`spec/dspine2/spec §2.2`, reference `tail_and_commit.py:1025-1103`):
//! at committed length `L_c <= 2048` that is the dense prefix (positions `0..L_c-1`); past
//! the budget it is up to 1536 sparse target-selected positions followed by the trailing
//! 512-token window (`[L_c-512, L_c-1]`). The MLX-Serve target publishes QSA picks as
//! compressed block ids (`qwen4_exp/qsa/indexer.zig`, `block_topk = budget / ratio = 512`),
//! which expand to 4 token positions per block.
//!
//! This file is pure host code (no MLX): it turns the latest committed row's raw block picks
//! into the `[2048] i32` slot list the draft graph consumes (`Inputs.qsa_sel`). In v1 the
//! target KV pool is a dense logical-order view, so the slot index *is* the token position
//! (`req_to_token` is the identity).

const std = @import("std");

/// Number of KV slots the draft graph reads per QSA layer (`K_SEL`).
pub const MAX_SEL: usize = 2048;
/// Number of trailing contiguous tokens always attended to past the budget (`W_LOC`).
pub const TAIL_WIN: usize = 512;
/// Sparse candidates kept past the budget (`K_SEL - W_LOC`).
pub const SPARSE_CAP: usize = MAX_SEL - TAIL_WIN;
/// Compressed block width of QSA block picks (`COMPRESS_RATIO`).
pub const COMPRESS_RATIO: u32 = 4;
/// Number of raw block columns the target may publish (`K_SEL / COMPRESS_RATIO`, `K_RAW`).
pub const K_RAW_BLOCKS: usize = MAX_SEL / COMPRESS_RATIO;

/// Normalize the QSA slot list for committed length `committed_len`, filling `out_sel`
/// (`[2048] i32`, `-1` padded) and returning the count (`cnt`).
///
/// * `raw_picks == null`: the target did not publish a sparse block selection (it was in
///   the dense all-visible regime, `complete_blocks <= 512`); every complete block is
///   treated as selected (`raw[i] = i`).
/// * `raw_picks` is a slice of block ids (first `min(len, 512)` columns; `< 0` = padding,
///   `INT_MAX` = padding); block `b` expands to positions `b*4 .. b*4+3`.
///
/// The block path has no sink de-duplication in the reference kernel
/// (`dup_sink = false` when `IS_BLOCK_IDX`), hence none here.
///
/// `has_prefix_split` is reserved for a future split-KV dense view; v1 always passes `false`
/// (the dense logical-order view makes the slot index equal the token position).
pub fn normalizeQsaSlots(
    out_sel: *[MAX_SEL]i32,
    raw_picks: ?[]const i32,
    complete_blocks: usize,
    committed_len: usize,
    ratio: u32,
    has_prefix_split: bool,
) i32 {
    _ = has_prefix_split;
    const ratio_u: usize = if (ratio == 0) COMPRESS_RATIO else ratio;
    @memset(out_sel[0..], -1);

    const l_c = committed_len;
    if (l_c == 0) return 0;

    // Dense regime: slots are the identity map over the first `L_c` positions.
    if (l_c <= MAX_SEL) {
        for (0..l_c) |i| out_sel[i] = @intCast(i);
        return @intCast(l_c);
    }

    // Sparse regime: at most 1536 selected positions below `tail_start`, then the trailing
    // 512-token window in ascending order.
    const tail_start: i64 = @intCast(l_c - TAIL_WIN);
    const ratio_i: i64 = @intCast(ratio_u);
    const k_raw_sel: usize = MAX_SEL / ratio_u; // 512 block columns for ratio 4

    var n_sp: usize = 0;
    var o: usize = 0;
    while (o < MAX_SEL and n_sp < SPARSE_CAP) : (o += 1) {
        const blk_col = o / ratio_u;
        var blk: i64 = -1;
        if (raw_picks) |picks| {
            if (blk_col < picks.len and blk_col < k_raw_sel) blk = picks[blk_col];
        } else if (blk_col < complete_blocks and blk_col < k_raw_sel) {
            blk = @intCast(blk_col);
        }
        if (blk < 0) continue;
        const cand = blk * ratio_i + @as(i64, @intCast(o % ratio_u));
        if (cand >= tail_start) continue;
        out_sel[n_sp] = @intCast(cand);
        n_sp += 1;
    }

    for (0..TAIL_WIN) |w| out_sel[n_sp + w] = @intCast(tail_start + @as(i64, @intCast(w)));
    return @intCast(n_sp + TAIL_WIN);
}

// ── tests ──────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn expectSelPrefix(out: *const [MAX_SEL]i32, want: []const i32) !void {
    try testing.expectEqualSlices(i32, want, out[0..want.len]);
}

test "dspine2 taps: dense slot list is the identity up to the budget" {
    var out: [MAX_SEL]i32 = undefined;
    const cases = [_]usize{ 0, 1, 100, MAX_SEL };
    for (cases) |lc| {
        const cnt = normalizeQsaSlots(&out, null, 0, lc, COMPRESS_RATIO, false);
        try testing.expectEqual(@as(i32, @intCast(lc)), cnt);
        for (0..MAX_SEL) |i| {
            const want: i32 = if (i < lc) @intCast(i) else -1;
            try testing.expectEqual(want, out[i]);
        }
    }
}

test "dspine2 taps: past the budget, sorted block picks + trailing window" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 4096: tail_start = 3584, complete_blocks = 1024, 512 block picks.
    var picks: [512]i32 = undefined;
    for (&picks, 0..) |*p, i| p.* = @intCast(i);

    const cnt = normalizeQsaSlots(&out, &picks, 1024, 4096, COMPRESS_RATIO, false);
    // Candidates from blocks 0..511 are positions 0..2047, all < tail_start (3584).
    // Only 1536 fit; blocks 0..383 fill all 1536 sparse slots (positions 0..1535).
    try testing.expectEqual(@as(i32, 2048), cnt);
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(3584 + w)), out[SPARSE_CAP + w]);
}

test "dspine2 taps: padded picks and out-of-tail candidates are dropped" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2049: tail_start = 1537.
    // Picks: block 400 (pos 1600..1603, all >= tail_start -> dropped); block 10 (40..43 kept);
    // block -1 padding; block INT_MAX padding.
    var picks: [K_RAW_BLOCKS]i32 = @splat(-1);
    picks[0] = 400;
    picks[1] = 10;
    picks[2] = std.math.maxInt(i32);
    picks[3] = 300; // 1200..1203 kept
    picks[4] = -1;
    picks[5] = 384; // 1536 < 1537 kept

    const cnt = normalizeQsaSlots(&out, &picks, 512, 2049, COMPRESS_RATIO, false);
    // kept sparse: 40,41,42,43 (block 10); 1200..1203 (block 300); 1536 (block 384) => 9
    try expectSelPrefix(&out, &.{ 40, 41, 42, 43, 1200, 1201, 1202, 1203, 1536, 1537, 1538, 1539 });
    try testing.expectEqual(@as(i32, 9 + 512), cnt);
    try testing.expectEqual(@as(i32, 1537), out[9]);
    try testing.expectEqual(@as(i32, 2048), out[@as(usize, @intCast(cnt)) - 1]);
    try testing.expectEqual(@as(i32, -1), out[@intCast(cnt)]);
}

test "dspine2 taps: all-visible synthesis (raw == null) at the 2049 boundary" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2049, complete_blocks = 512, no sparse picks published: blocks 0..511 all visible.
    const cnt = normalizeQsaSlots(&out, null, 512, 2049, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    // Candidates are positions 0..2047, all < 1537; the 1536 cap keeps 0..1535, then the
    // tail 1537..2048 fills the rest (the gap at 1536 is never emitted).
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(1537 + w)), out[SPARSE_CAP + w]);
    try testing.expectEqual(@as(i32, 2048), cnt);
}

test "dspine2 taps: raw == null only covers complete blocks below the cap" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 4096 but a target that did not publish picks: only 512 raw block columns exist,
    // so candidates are positions 0..2047 -> 1536 kept + tail 3584..4095.
    const cnt = normalizeQsaSlots(&out, null, 1024, 4096, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    try testing.expectEqual(@as(i32, 0), out[0]);
    try testing.expectEqual(@as(i32, 1535), out[1535]);
    try testing.expectEqual(@as(i32, 3584), out[1536]);
    try testing.expectEqual(@as(i32, 4095), out[2047]);
}

test "dspine2 taps: sparse cap is exactly 1536 then the 512 tail" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 100000, tail_start = 99488. Picks are blocks 100..611 (positions 400..2447),
    // all below tail_start; the first 384 blocks fill the sparse cap.
    var picks: [512]i32 = undefined;
    for (&picks, 0..) |*p, i| p.* = @intCast(100 + i);
    const cnt = normalizeQsaSlots(&out, &picks, 25000, 100000, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(400 + i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(99488 + w)), out[SPARSE_CAP + w]);
    try testing.expectEqual(@as(i32, 99999), out[2047]);
}

test "dspine2 taps: sparse candidates stop before the trailing window overlap" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2560: tail_start = 2048. Block 512 would be position 2048..2051 (not < tail_start).
    // With picks = blocks 500..511, only blocks 500..511 (positions 2000..2047) are kept.
    var picks: [K_RAW_BLOCKS]i32 = @splat(-1);
    for (0..12) |i| picks[i] = @intCast(500 + i);
    const cnt = normalizeQsaSlots(&out, &picks, 640, 2560, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 48 + 512), cnt);
    for (0..48) |i| try testing.expectEqual(@as(i32, @intCast(2000 + i)), out[i]);
    for (0..512) |w| try testing.expectEqual(@as(i32, @intCast(2048 + w)), out[48 + w]);
    try testing.expectEqual(@as(i32, -1), out[@intCast(cnt)]);
}
