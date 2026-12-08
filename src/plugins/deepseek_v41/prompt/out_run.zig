//! A tensor rank's output projections over runs of a wide prompt layer's spans, MLX-free (the MLX side is `wideOut`,
//! `joinHeads` and a few lines of `wideLayer` in deepseek_v41.zig). Std only, tested by `zig build test`.
//!
//! Span by span, a tensor rank's `wideLayer` runs `wo_a`, `wo_b` and the sum over the ranks once a 256-row attention
//! span: 32 GEMMs of each at 256 rows and 32 sums a layer of an 8192-row chunk, `wo_b` on MLX's quantized matmul (a
//! span is under `DENSE_ROWS`).
//!
//! Here the grouped heads of `spans` whole spans in a row are joined on their rows and the run takes one `wo_a`, one
//! `wo_b` and one sum. The GEMMs see `spans` times the rows, a run of `DENSE_ROWS` rows or more reads `wo_b`
//! dequantized once a layer, and the layer issues one sum a run. The join is a copy of the run's heads that the
//! span-by-span path does not make. Each span's attention is untouched, and the spans after the last whole run (a
//! prompt's last chunk) go span by span, so their words are the span-by-span path's by construction. A whole run hands
//! MLX's GEMMs another row count and `wo_b` the dense kernel in place of the quantized one: the `dsv41 out run` tests
//! hold the run's words to the span-by-span path's, bit for bit.
//!
//! Every rank of a group must hold the same run length: the ranks pair their sums by order and shape. Rank 0 decides
//! it and its load plan carries it to the workers (deepseek_v41.zig's `TpPlan`).

const std = @import("std");

/// Spans a run joins unless `MLX_SERVE_DSV41_OUT_RUN` says otherwise: one, whose sums overlap the next span's work.
pub const default_spans: usize = 1;
/// The longest run the setting takes.
pub const max_spans: usize = 64;

/// The run length for the setting's value: 0 and 1 are the span-by-span path, a value past `max_spans` is `max_spans`.
pub fn spansOf(setting: usize) usize {
    return std.math.clamp(setting, 1, max_spans);
}

/// Whether the `run` spans from span `k` join as one run: each of them whole (`span` rows) inside a chunk of `L` rows.
pub fn joins(k: usize, run: usize, span: usize, L: usize) bool {
    return run > 1 and (k + run) * span <= L;
}

/// The attention sums a layer issues over a chunk of `L` rows in spans of `span`: one a whole run, one a span after
/// the last whole run.
pub fn sums(run: usize, span: usize, L: usize) usize {
    const n_spans = (L + span - 1) / span;
    if (run <= 1) return n_spans;
    const whole = L / (run * span);
    return whole + n_spans - whole * run;
}

/// How many bf16 steps apart two bf16 values (widened to f32) are; +0 and -0 are 0 apart.
pub fn bf16Ulps(a: f32, b: f32) u32 {
    return @abs(bf16Rank(a) - bf16Rank(b));
}

/// A bf16 value's place among the bf16 values in order.
fn bf16Rank(v: f32) i32 {
    const word: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
    const mag: i32 = word & 0x7fff;
    return if (word & 0x8000 != 0) -mag else mag;
}

// ── tests ──
const testing = std.testing;

test "out_run setting: 0 and 1 are span by span, a longer run is capped" {
    try testing.expectEqual(@as(usize, 1), spansOf(0));
    try testing.expectEqual(@as(usize, 1), spansOf(1));
    try testing.expectEqual(default_spans, spansOf(default_spans));
    try testing.expectEqual(max_spans, spansOf(max_spans + 1));
    try testing.expectEqual(max_spans, spansOf(std.math.maxInt(usize)));
}

test "out_run runs: whole runs first, the spans after them one by one, every span once and in order" {
    const span = 256;
    for ([_]usize{ 1, 100, 256, 257, 768, 2048, 2148, 4096, 8192, 8192 + 255, 16384 }) |L| {
        const n_spans = (L + span - 1) / span;
        for ([_]usize{ 1, 2, 3, 4, 8, 32, 64 }) |run| {
            // `wideLayer`'s bookkeeping: a run is decided at its first span and ends `run` spans on.
            var in_run: usize = 0;
            var joined = false;
            var issued: usize = 0;
            var rows: usize = 0;
            var alone_seen = false;
            for (0..n_spans) |k| {
                const lo = k * span;
                const hi = @min(L, lo + span);
                if (in_run == 0) joined = joins(k, run, span, L);
                if (joined) {
                    // A run never follows a span that went alone, and its spans are whole.
                    try testing.expect(!alone_seen);
                    try testing.expectEqual(@as(usize, span), hi - lo);
                    in_run += 1;
                    if (in_run == run) {
                        issued += 1;
                        rows += run * span;
                        in_run = 0;
                    }
                } else {
                    alone_seen = true;
                    issued += 1;
                    rows += hi - lo;
                }
            }
            try testing.expectEqual(@as(usize, 0), in_run);
            try testing.expectEqual(L, rows);
            try testing.expectEqual(sums(run, span, L), issued);
        }
    }
    // An 8192-row chunk: 32 sums a layer span by span, 8 at four spans a run, 4 at eight.
    try testing.expectEqual(@as(usize, 32), sums(1, span, 8192));
    try testing.expectEqual(@as(usize, 8), sums(4, span, 8192));
    try testing.expectEqual(@as(usize, 4), sums(8, span, 8192));
    // A last chunk of 9 spans, the ninth short: one run of eight and the short span.
    try testing.expectEqual(@as(usize, 2), sums(8, span, 2148));
    try testing.expectEqual(@as(usize, 5), sums(3, span, 2148));
}

test "out_run bf16 steps: neighbours are one apart, across an exponent and across zero" {
    const f = struct {
        fn of(word: u16) f32 {
            return @bitCast(@as(u32, word) << 16);
        }
    }.of;
    try testing.expectEqual(@as(u32, 0), bf16Ulps(1.0, 1.0));
    try testing.expectEqual(@as(u32, 1), bf16Ulps(f(0x3f80), f(0x3f81)));
    try testing.expectEqual(@as(u32, 1), bf16Ulps(f(0x3fff), f(0x4000)));
    try testing.expectEqual(@as(u32, 0), bf16Ulps(f(0x0000), f(0x8000)));
    try testing.expectEqual(@as(u32, 2), bf16Ulps(f(0x0001), f(0x8001)));
    try testing.expectEqual(@as(u32, 3), bf16Ulps(f(0xbf82), f(0xbf7f)));
}
