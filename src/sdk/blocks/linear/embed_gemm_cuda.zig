//! Which GEMM path an embedding pack's prompt-width projections take on CUDA, decided once at load.
//!
//! With MLX's row-stride patch (`patches/mlx-cuda-matmul-row-stride.patch`: a padded view reaches cuBLAS without a
//! copy) the faster split is cuBLAS on padded weights for the plain projections and the CUDA GEMM (`gemm_bf16_cuda`)
//! only where its epilogue removes a pass. Without the patch every padded operand would be copied per matmul, so every
//! projection takes that GEMM, unpadded.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");

var takes_padded: ?bool = null;

fn free(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// Whether MLX's matmul takes a row-padded operand as it is: a [16, 4096] x [4096, 8192] product whose weight is a
/// view of a [8192, 4160] buffer, timed by MLX's peak memory. Unpatched MLX copies the 64 MiB weight first; patched,
/// the product allocates its 256 KiB output (and at most cuBLAS's 32 MiB workspace). Probed once; false off CUDA.
/// A failed measurement reads as false and is not kept, so a later load probes again.
pub fn mlxTakesPaddedViews(s: mlx.mlx_stream) bool {
    if (takes_padded) |v| return v;
    const had = mlx.errorPending();
    const v = probe(s) catch |e| {
        mlx.dropLatchedErrorUnless(had);
        log.warn("[embed] padded-view probe failed ({s}): no row padding\n", .{@errorName(e)});
        return false;
    };
    takes_padded = v;
    log.info("[embed] MLX matmul takes padded views: {} ({s})\n", .{ v, if (v) "row-stride patch present" else "no row-stride patch" });
    return v;
}

/// The probe's answer if it ran; false before.
pub fn known() bool {
    return takes_padded orelse false;
}

fn probe(s: mlx.mlx_stream) !bool {
    if (!mlx.cudaAvailable() or !mlx.streamOnGpuDevice(s)) return false;
    const n: c_int = 8192;
    const k: c_int = 4096;
    var buf = mlx.mlx_array_new();
    defer free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ n, k + 64 }, 2, .bfloat16, s));
    var x = mlx.mlx_array_new();
    defer free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 16, k }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(buf));
    try mlx.check(mlx.mlx_array_eval(x));
    var view = mlx.mlx_array_new();
    defer free(view);
    try mlx.check(mlx.mlx_slice(&view, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ n, k }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var wt = mlx.mlx_array_new();
    defer free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, view, s));
    try mlx.check(mlx.mlx_synchronize(s));
    var active: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&active));
    try mlx.check(mlx.mlx_reset_peak_memory());
    var y = mlx.mlx_array_new();
    defer free(y);
    try mlx.check(mlx.mlx_matmul(&y, x, wt, s));
    try mlx.check(mlx.mlx_array_eval(y));
    try mlx.check(mlx.mlx_synchronize(s));
    var peak: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak));
    // The peak holds at least what was active: below that the counters are not measuring.
    if (peak < active) return error.PeakMemoryUnread;
    const copy_bytes: usize = @as(usize, @intCast(n)) * @as(usize, @intCast(k)) * 2;
    return peak - active < copy_bytes * 3 / 4;
}

/// Pad elements per projection weight row and per padded activation row: 64 where MLX takes padded views, else 0.
pub fn rowPad() c_int {
    return if (known()) 64 else 0;
}

/// The K + 64 row padding of an embedding pack's dense bf16 projections, in bytes: 64 bf16 more per output row of q, k,
/// v, o, gate, up and down in every layer.
pub fn padBytes(layers: u64, hidden: u64, q_rows: u64, kv_rows: u64, inter: u64) u64 {
    return layers * (q_rows + 2 * kv_rows + hidden + 2 * inter + hidden) * 64 * 2;
}

test "embed_gemm_cuda: the K+64 padding of Qwen3-Embedding-8B's projections is 171 MiB" {
    try std.testing.expectEqual(@as(u64, 179_306_496), padBytes(36, 4096, 32 * 128, 8 * 128, 12_288));
}

test "embed_gemm_cuda: a batched padded view whose batch stride breaks 16-byte alignment multiplies as its copy" {
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!@import("../embed_device.zig").measured(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(13);
    const r = prng.random();
    // [2, 16, 128] bf16 at strides [3073, 192, 1]: rows padded (192 > 128), the second matrix 6,146 bytes in. The
    // right side is batched too ([2, 128, 64]), so MLX keeps the batch and the row-stride check sees its stride.
    const buf = b.keep(try hc.randArr(r, &.{3073 + 16 * 192}, 1.0, 0.0, .bfloat16, s));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_as_strided(&x, buf, &[_]c_int{ 2, 16, 128 }, 3, &[_]i64{ 3073, 192, 1 }, 3, 0, s));
    _ = b.keep(x);
    const w = b.keep(try hc.randArr(r, &.{ 2, 128, 64 }, 0.1, 0.0, .bfloat16, s));
    var xc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&xc, x, false, s));
    _ = b.keep(xc);
    var got = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&got, x, w, s));
    _ = b.keep(got);
    var want = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&want, xc, w, s));
    _ = b.keep(want);
    try std.testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, got, want));
}
