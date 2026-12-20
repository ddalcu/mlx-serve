//! A wide prompt layer's grouped `wo_a` (an EXL3 pack's, turboexl3's `linearGrouped`) over runs of its attention spans'
//! rows, not span by span.
//!
//! Span by span, the model's `wideLayer` would run `wo_a` on each 256-row span's grouped heads as the span's
//! attention ends. At prefill rows turboexl3's grouped linear runs `linear` on each of the 8 slices, and `linear` decodes the slice's whole
//! trellis to W_hat and multiplies at M = the span's rows. A 16K-row layer so decodes every slice 64 times and runs 512
//! GEMMs at M = 256, each slice's prepare and finish on its own launches.
//!
//! Here the spans' grouped heads are joined in runs of `rows` rows (`spansPer` spans), one grouped linear a run: each slice
//! decoded once a run, its GEMM at M = the run's rows. The prepare (row by row), the decode (the same trellis) and the
//! finish (row by row) give the same words; only MLX's GEMM is handed another M, which rounds a row's sums in another
//! order: on the full pack every layer's runs differ from the span-by-span words in about 2% of them, by at most one bf16
//! ulp (7.8e-3; w-pio-20261101-0624), a reorder-level change.
//!
//! A run holds its spans' grouped heads, their join and the grouped linear's copy of them (about 0.8 GB at 4096 rows),
//! within the prompt bill's term for the chunk's grouped heads (`prefillBytes`: the heads for every row of the chunk).

const std = @import("std");

/// A full resident chunk or its cold lead can run grouped QMM on the packed weight per span.
pub fn directMxfp8(span: usize, total: usize, shape: []const c_int) bool {
    return span == 256 and (total == 8192 or total == 3328) and std.mem.eql(c_int, shape, &.{ 8, 1024, 1024 });
}

/// Rows a run joins: a machine constant (where the M5 Max's matrix units run the slices' GEMMs at full rate), never a
/// prompt's length.
pub const rows: usize = 4096;

/// Spans a run joins at `span` rows a span: `rows` over it, at least one.
pub fn spansPer(span: usize) usize {
    return @max(1, rows / @max(span, 1));
}

/// Packed MXFP8 shapes of the Flash attention and shared projections.
pub fn directLinear(rows_in: usize, weight: []const c_int) bool {
    if (rows_in != 3328 or weight.len != 2) return false;
    return switch (weight[0]) {
        1792, 4608 => weight[1] == 1280,
        32768 => weight[1] == 320,
        5120 => weight[1] == 2048 or weight[1] == 576,
        else => false,
    };
}

test "woa_rows: direct cold lead is limited to measured projection shapes" {
    for ([_][2]c_int{ .{ 1792, 1280 }, .{ 32768, 320 }, .{ 5120, 2048 }, .{ 4608, 1280 }, .{ 5120, 576 } }) |w| {
        try std.testing.expect(directLinear(3328, &w));
        try std.testing.expect(!directLinear(8192, &w));
    }
    try std.testing.expect(!directLinear(3328, &.{ 4096, 320 }));
    try std.testing.expect(!directLinear(3328, &.{ 8, 1024, 1024 }));
}

test "woa_rows: cold MXFP8 projections preserve the dense words and f32 error" {
    const mlx = @import("../../../mlx/ffi.zig");
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dev = @import("../../../mlx/device.zig").device();
    if (!dev.nax or dev.gen != 17 or dev.dies != 2) return error.SkipZigTest;
    const d = @import("../deepseek_v41.zig");
    const a = std.testing.allocator;
    const fx = try @import("../decode/fixture.zig").Fixture.init(a, .{ .lo = 2, .hi = 3, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(2);
    for ([_]d.Lin{ ly.q_kv.?, ly.wq_b, ly.wo_b, ly.shared_gu.?, ly.shared[2] }) |lin| {
        var sc = d.Scope.init(a, fx.m.s);
        defer sc.deinit();
        const w = mlx.getShape(lin.w);
        try std.testing.expect(directLinear(3328, w));
        const x = try sc.keep(try fx.normal(&.{ 3328, w[1] * 4 }, .bfloat16, 0, 1));
        const weight = try sc.t2(try lin.dense(&sc, .bfloat16));
        const ref = try sc.matmul(x, weight);
        const got = try lin.apply(&sc, x);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, ref, got, false, sc.s));
        try mlx.check(mlx.mlx_array_eval(eq));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try std.testing.expect(same);
        const tail = try sc.astype(try sc.slice(x, 0, 3325, 3328), .float32);
        const truth = try d.hostF32(try sc.matmul(tail, try sc.astype(weight, .float32)));
        defer a.free(truth);
        const chain = try d.hostF32(try sc.slice(ref, 0, 3325, 3328));
        defer a.free(chain);
        const candidate = try d.hostF32(try sc.slice(got, 0, 3325, 3328));
        defer a.free(candidate);
        try @import("../decode/decode.zig").expectNoWorse("cold projection", candidate, chain, truth);
    }
}

test "woa_rows runs: 16 spans of 256 rows, one span past the run's rows, never zero" {
    try std.testing.expectEqual(@as(usize, 16), spansPer(256));
    try std.testing.expectEqual(@as(usize, 32), spansPer(128));
    try std.testing.expectEqual(@as(usize, 1), spansPer(rows));
    try std.testing.expectEqual(@as(usize, 1), spansPer(2 * rows));
    try std.testing.expectEqual(rows, spansPer(1));
    try std.testing.expectEqual(rows, spansPer(0));
}

test "woa_rows: direct MXFP8 needs full spans and the packed Flash groups" {
    const w = [_]c_int{ 8, 1024, 1024 };
    try std.testing.expect(directMxfp8(256, 8192, &w));
    try std.testing.expect(directMxfp8(256, 3328, &w));
    try std.testing.expect(!directMxfp8(256, 3327, &w));
    try std.testing.expect(!directMxfp8(256, 8191, &w));
    try std.testing.expect(!directMxfp8(1024, 8192, &w));
    try std.testing.expect(!directMxfp8(256, 8192, &.{ 4, 1024, 1024 }));
}
