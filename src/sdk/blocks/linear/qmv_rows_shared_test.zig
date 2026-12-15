//! `qmv_rows_shared.zig`'s tests, out of its import graph.

const qmv_rows_shared = @import("qmv_rows_shared.zig");
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const testing = std.testing;
const testRandWeightBf16 = @import("../../testing/parity.zig").testRandWeightBf16;
const attn256MaxDiff = @import("../attention/attn256.zig").attn256MaxDiff;
const attn256RandBf16 = @import("../attention/attn256.zig").attn256RandBf16;
const moeRowsSliceRow = @import("../moe/gather_qmv_rows.zig").moeRowsSliceRow;
const msvQmvShared = qmv_rows_shared.msvQmvShared;

test "msv_qmv_shr is mlx_equal per row to stock M=1 qmv across widths, shapes and row counts" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x5150A311);
    const rnd = prng.random();
    const shapes = [_][2]c_int{
        .{ 2048, 2048 },
        .{ 2048, 512 },
        .{ 512, 2048 },
        .{ 2560, 2560 },
    };
    const bitss = [_]u32{ 3, 4, 5, 6, 8 };
    const ns = [_]c_int{ 2, 3, 5, 6 };
    for ([_]u32{ 64, 128 }) |gs| for (bitss) |bits| {
        for (shapes) |kn| {
            const K = kn[0];
            const Nout = kn[1];
            const w_bf = try testRandWeightBf16(rnd, &[_]c_int{ Nout, K }, s);
            defer _ = mlx.mlx_array_free(w_bf);
            var qvec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qvec);
            try mlx.check(mlx.mlx_quantize(&qvec, w_bf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, s));
            var w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w);
            var sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc);
            var bi = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bi);
            try mlx.check(mlx.mlx_vector_array_get(&w, qvec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, qvec, 1));
            try mlx.check(mlx.mlx_vector_array_get(&bi, qvec, 2));
            for (ns) |nrows| {
                const x = try attn256RandBf16(rnd, &[_]c_int{ nrows, K }, s);
                defer _ = mlx.mlx_array_free(x);
                const got = (try msvQmvShared(s, x, w, sc, bi, bits, gs)) orelse {
                    // The engage gate mirrors this machine's stock dispatch:
                    // where qmv_mma or the real GEMM already owns the shape,
                    // declining is correct — every row still has to match
                    // stock wherever the kernel did run.
                    std.debug.print("[msv_qmv_shr] declined bits={d} K={d} N={d} rows={d}\n", .{ bits, K, Nout, nrows });
                    continue;
                };
                defer _ = mlx.mlx_array_free(got);
                var r: c_int = 0;
                while (r < nrows) : (r += 1) {
                    const xr = try moeRowsSliceRow(s, x, r);
                    defer _ = mlx.mlx_array_free(xr);
                    var xr2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(xr2);
                    try mlx.check(mlx.mlx_reshape(&xr2, xr, &[_]c_int{ 1, K }, 2, s));
                    var want = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(want);
                    try mlx.check(mlx.mlx_quantized_matmul(
                        &want,
                        xr2,
                        w,
                        sc,
                        bi,
                        true,
                        mlx.mlx_optional_int.some(@intCast(gs)),
                        mlx.mlx_optional_int.some(@intCast(bits)),
                        "affine",
                        s,
                    ));
                    const gr = try moeRowsSliceRow(s, got, r);
                    defer _ = mlx.mlx_array_free(gr);
                    const diff = try attn256MaxDiff(gr, want, s);
                    if (diff != 0) {
                        std.debug.print("[msv_qmv_shr] NE bits={d} K={d} N={d} rows={d} row={d} maxdiff={d}\n", .{ bits, K, Nout, nrows, r, diff });
                    }
                    try testing.expectEqual(@as(f32, 0.0), diff);
                }
                std.debug.print("[msv_qmv_shr] eq bits={d} gs={d} K={d} N={d} rows={d}\n", .{ bits, gs, K, Nout, nrows });
            }
        }
    };
}

test "shared row kernel declines a CPU stream and a solo row" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const w_bf = try testRandWeightBf16(rnd, &[_]c_int{ 2048, 2048 }, s);
    defer _ = mlx.mlx_array_free(w_bf);
    var qvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_quantize(&qvec, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(3), "affine", .{ .ctx = null }, s));
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&w, qvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, qvec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, qvec, 2));
    const x1 = try attn256RandBf16(rnd, &[_]c_int{ 1, 2048 }, s);
    defer _ = mlx.mlx_array_free(x1);
    try testing.expect((try msvQmvShared(s, x1, w, sc, bi, 3, 64)) == null);
    const x2 = try attn256RandBf16(rnd, &[_]c_int{ 2, 2048 }, s);
    defer _ = mlx.mlx_array_free(x2);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const got = try msvQmvShared(cpu, x2, w, sc, bi, 3, 64);
    defer if (got) |y| {
        _ = mlx.mlx_array_free(y);
    };
    try testing.expect(got == null);
}
