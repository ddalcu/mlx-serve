//! A CPU loop split across threads for the mesh stages: `body(ctx, lo, hi)` over `[0, n)` in contiguous parts.

const std = @import("std");

pub const MAX_THREADS = 8;
/// Below this many rows per part a thread costs more than it saves.
pub const MIN_ROWS_PER_THREAD = 16384;

/// Runs `body` over `[0, n)` in up to `MAX_THREADS` contiguous parts, the first on the calling thread; a part whose
/// thread fails to spawn runs here too.
pub fn parallelRange(comptime Ctx: type, ctx: Ctx, n: usize, comptime body: fn (Ctx, usize, usize) void) void {
    const parts = std.math.clamp(n / MIN_ROWS_PER_THREAD, 1, MAX_THREADS);
    if (parts == 1) return body(ctx, 0, n);
    const Run = struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            body(c, lo, hi);
        }
    };
    var threads: [MAX_THREADS]?std.Thread = @splat(null);
    for (1..parts) |k| {
        threads[k] = std.Thread.spawn(.{}, Run.run, .{ ctx, n * k / parts, n * (k + 1) / parts }) catch null;
    }
    body(ctx, 0, n / parts);
    for (1..parts) |k| {
        if (threads[k]) |t| t.join() else body(ctx, n * k / parts, n * (k + 1) / parts);
    }
}
