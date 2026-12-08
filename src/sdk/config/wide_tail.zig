//! A prompt's last chunk that absorbs a wide tail (`MLX_SERVE_DSV41_TAIL_WIDE`). The engine's chunk loop and a model
//! that reads ahead for its next chunk both ask here, so they agree on that chunk's width.

const std = @import("std");
const env = @import("../../env.zig");

pub const Mode = enum {
    off,
    /// Only a prompt that then runs as one chunk.
    first,
    /// Any prompt's last chunk.
    all,

    pub fn of(value: []const u8) Mode {
        return std.meta.stringToEnum(Mode, value) orelse if (std.mem.eql(u8, value, "1")) .all else .off;
    }

    /// `pair`: a DeepSeek-V4.1 tensor pair's, which absorbs the tail of a prompt that then runs as one chunk unless
    /// the switch says otherwise.
    pub fn fromEnv(pair: bool) Mode {
        return of(env.span(.MLX_SERVE_DSV41_TAIL_WIDE) orelse if (pair) @as([]const u8, "first") else "");
    }

    /// The tail the chunk at `pos` absorbs as a prompt's last `chunk`-row one, where a chunk runs up to `max` rows:
    /// half a chunk, while the two stay one chunk.
    pub fn bound(mode: Mode, pos: usize, chunk: usize, max: usize) usize {
        if (mode == .off or (mode == .first and pos != 0)) return 0;
        return @min(chunk / 2, max -| chunk);
    }
};

/// Where the chunk that starts at `pos` ends when its last chunk absorbs a tail of up to `tail` rows (0: none): the
/// prompt's end where a full `chunk` would leave such a tail, else `own_end`, the engine's own choice.
pub fn end(pos: usize, prefix_len: usize, chunk: usize, own_end: usize, tail: usize) usize {
    return if (tail != 0 and own_end == pos + chunk and own_end < prefix_len and prefix_len - own_end <= tail) prefix_len else own_end;
}

/// A prompt's tail that runs as a chunk of its own under a wider chunk (`alone`): `min` to `max - 1` rows past the
/// prompt's last multiple of `grid` rows, as at `grid`-row chunks, where a model can run so short a chunk on other
/// kernels than a wider chunk's rows.
pub const Alone = struct {
    grid: usize,
    min: usize,
    max: usize,

    /// A DeepSeek-V4.1 tensor pair's under `MLX_SERVE_DSV41_TAIL_RIDE`, for `grid`-row chunks whose last one merges a
    /// tail under `merge` rows: up to the rows from which a GEMM over the `hidden` channels is MLX's regular kernel
    /// (K < 3 M). A chunk under them runs its router on MLX's split-K kernel.
    pub fn of(grid: usize, merge: usize, hidden: usize) Alone {
        return .{ .grid = grid, .min = merge, .max = hidden / 3 + 1 };
    }
};

/// Where the chunk that starts at `pos` ends: `own_end`, or where that is the prompt's and the chunk holds such a
/// tail after other rows, the prompt's last multiple of `a.grid` rows, so the tail is the next chunk. The grid counts
/// from the prompt's first row, as the `a.grid`-row chunks do, whatever the chunk's own start.
pub fn alone(a: ?Alone, pos: usize, prefix_len: usize, own_end: usize) usize {
    const r = a orelse return own_end;
    if (r.grid == 0 or own_end != prefix_len) return own_end;
    const cut = prefix_len / r.grid * r.grid;
    const tail = prefix_len - cut;
    return if (cut > pos and tail >= r.min and tail < r.max) cut else own_end;
}

test "wide tail: a tail the narrow chunks run alone is cut off a wide chunk, and no other" {
    const t = std.testing;
    const a: Alone = .of(8192, 512, 5120);
    try t.expectEqual(Alone{ .grid = 8192, .min = 512, .max = 1707 }, a);
    // 32768 + 1000 rows at 32768-row chunks with the tail merged into the first chunk: the chunk ends at 32768.
    try t.expectEqual(@as(usize, 32768), alone(a, 0, 33768, 33768));
    try t.expectEqual(@as(usize, 33768), alone(a, 32768, 33768, 33768));
    // The cut is the prompt's last multiple of 8192, not the chunk's width.
    try t.expectEqual(@as(usize, 49152), alone(a, 32768, 50152, 50152));
    try t.expectEqual(@as(usize, 8192), alone(a, 0, 9192, 9192));
    // Counted from the prompt's first row: a chunk that starts off the grid ends on it.
    try t.expectEqual(@as(usize, 40960), alone(a, 36352, 41960, 41960));
    try t.expectEqual(@as(usize, 41960), alone(a, 40961, 41960, 41960));
    // A tail under 512 rows (the engine merges it) and one of 1707 rows or more stay in the chunk.
    for ([_]usize{ 0, 1, 50, 511, 1707, 3158, 8191 }) |tail| try t.expectEqual(@as(usize, 32768 + tail), alone(a, 0, 32768 + tail, 32768 + tail));
    for ([_]usize{ 512, 600, 1023, 1024, 1706 }) |tail| try t.expectEqual(@as(usize, 32768), alone(a, 0, 32768 + tail, 32768 + tail));
    // A chunk that does not end the prompt, a prompt under one grid step, and no rule.
    try t.expectEqual(@as(usize, 32768), alone(a, 0, 33768, 32768));
    try t.expectEqual(@as(usize, 1000), alone(a, 0, 1000, 1000));
    try t.expectEqual(@as(usize, 33768), alone(null, 0, 33768, 33768));
    // Every prompt, with a first chunk that absorbs a wide tail: the chunks cover it in order, and a tail in the
    // range is always the last chunk, alone, after a chunk that ends on the grid.
    var prefix: usize = 1;
    while (prefix < 150000) : (prefix += 97) {
        var pos: usize = 0;
        var last: usize = 0;
        while (pos < prefix) {
            const stop = alone(a, pos, prefix, end(pos, prefix, 32768, @min(pos + 32768, prefix), Mode.first.bound(pos, 32768, 65536)));
            try t.expect(stop > pos and stop <= prefix);
            last = pos;
            pos = stop;
        }
        const tail = prefix % 8192;
        if (tail >= a.min and tail < a.max and prefix > tail) try t.expectEqual(prefix - tail, last);
    }
}

test "wide tail: only a full chunk absorbs the tail, and only within the bound" {
    const t = std.testing;
    // A 44119-row prompt at 32768-row chunks: the 11351-row tail joins the first chunk.
    try t.expectEqual(@as(usize, 44119), end(0, 44119, 32768, 32768, 16384));
    // A 109022-row prompt: 32768, 32768, then 32768 and the 10718-row tail as one chunk.
    try t.expectEqual(@as(usize, 32768), end(0, 109022, 32768, 32768, 16384));
    try t.expectEqual(@as(usize, 65536), end(32768, 109022, 32768, 65536, 16384));
    try t.expectEqual(@as(usize, 109022), end(65536, 109022, 32768, 98304, 16384));
    // A tail past the bound stays its own chunk; no bound, a cut chunk and the prompt's own end change nothing.
    try t.expectEqual(@as(usize, 32768), end(0, 32768 + 16385, 32768, 32768, 16384));
    try t.expectEqual(@as(usize, 32768), end(0, 44119, 32768, 32768, 0));
    try t.expectEqual(@as(usize, 30000), end(0, 44119, 32768, 30000, 16384));
    try t.expectEqual(@as(usize, 20000), end(0, 20000, 32768, 20000, 16384));
}

test "wide tail: the switch names which chunk absorbs, and the merged chunk stays within the widest one" {
    const t = std.testing;
    for ([_][]const u8{ "", "0", "off", "no", "First" }) |v| try t.expectEqual(Mode.off, Mode.of(v));
    try t.expectEqual(Mode.first, Mode.of("first"));
    for ([_][]const u8{ "all", "1" }) |v| try t.expectEqual(Mode.all, Mode.of(v));
    // Half a chunk, while the two stay within 65536 rows.
    for ([_]usize{ 32768, 40960, 49152, 65536 }, [_]usize{ 16384, 20480, 16384, 0 }) |chunk, want| {
        try t.expectEqual(want, Mode.all.bound(0, chunk, 65536));
        try t.expectEqual(want, Mode.all.bound(chunk, chunk, 65536));
        try t.expectEqual(want, Mode.first.bound(0, chunk, 65536));
        try t.expectEqual(@as(usize, 0), Mode.first.bound(chunk, chunk, 65536));
        try t.expectEqual(@as(usize, 0), Mode.off.bound(0, chunk, 65536));
    }
}
