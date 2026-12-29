//! The rows a sliding layer's ring cache keeps (`abi.CacheFacts.sliding_ring`). MLX-free: plugin configs read it.

/// Rows past the window: spec rollback plus the prefix-cache matches that land near an entry's end.
pub const slack: u32 = 2048;

/// The ring a layer attending its last `window` keys keeps; 0 (no window) = the full buffer.
pub fn rows(window: u32) u32 {
    return if (window > 0) window + slack else 0;
}

/// A ring drops rows in whole blocks of this many (`KVCache.ring_drop_align`).
pub const drop_align: u32 = 32;

/// Rows a ring's copy at the prompt's end holds (`KVCache.ringTail`): the window, `tail_slack` more (a next prompt
/// matches a few tokens short of the last one's end) and up to one drop block, where the copy starts.
pub const tail_slack: u32 = 32;

pub fn tailRows(window: u32) u32 {
    return if (window > 0) window + tail_slack + drop_align else 0;
}

/// The fewest tokens between two marks, the copies of a prompt's rings the host of a tensor group keeps along it
/// (`HostPrefix`). A prompt that leaves a saved one starts at the last mark before that place.
pub const mark_spacing: usize = 2048;

/// Tokens from a mark at `n` to the next. A mark costs the same wherever it stands and each token before it adds to the
/// prompt's own rows, so the marks stand further apart as the prompt grows: an eighth of it at most is read again.
pub fn markGap(spacing: usize, n: usize) usize {
    return @max(spacing, n / 8);
}

/// The marks a prompt of `n` tokens has when it is read from its start.
pub fn marks(n: usize) usize {
    var at: usize = mark_spacing;
    var count: usize = 0;
    while (at <= n) : (at += markGap(mark_spacing, at)) count += 1;
    return count;
}

test "sliding_ring marks: evenly at first, then an eighth of the prompt apart" {
    const t = @import("std").testing;
    try t.expectEqual(0, marks(2047));
    try t.expectEqual(1, marks(2048));
    try t.expectEqual(8, marks(16_384));
    try t.expectEqual(9, marks(19_682));
    try t.expectEqual(23, marks(100_000));
    try t.expectEqual(32, marks(307_200));
}
