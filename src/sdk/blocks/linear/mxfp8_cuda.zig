//! W8A8 in FP8 for DiT linears (music, FLUX.2) on CUDA (LOSSY; on by default, `--no-w8a8` off, the int8 NAX route's switch).
//! The weight is requantized at load to MXFP8 (e4m3, one e8m0 scale per 32 along K) and each call quantizes x
//! the same way, so the GEMM runs on the FP8 tensor cores through MLX's cuBLASLt `qqmm`: ~2.8x the bf16 rate on
//! an RTX 5060 Ti at DiT shapes (750..1500 rows), at ~3.8% relative rms error per linear against bf16.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const w8a8 = @import("../dit/w8a8.zig");
const log = @import("../../util/log.zig");

pub const GROUP: c_int = 32;

/// The switch is on and this is a CUDA GPU with block-scaled FP8 tensor cores (sm_100 and later).
pub fn enabled() bool {
    if (!w8a8.w8a8State().cuda_fp8) return false;
    if (mlx.metalKernelsAvailable() or !mlx.cudaAvailable()) return false;
    return mlx.cudaComputeCapability(.major) >= 10;
}

/// Whether an [N, K] linear takes the route.
pub fn eligible(n: u32, k: u32) bool {
    return enabled() and @import("../dit/w8a8_bill.zig").mxfp8Eligible(k, n);
}

pub const Weight = struct {
    w: mlx.mlx_array,
    scales: mlx.mlx_array,

    pub fn deinit(self: *const Weight) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.scales);
    }

    /// From an affine-quantized `[N, K * bits / 32]` weight: dequantized once to bf16, then requantized.
    pub fn fromAffine(w: mlx.mlx_array, scales: mlx.mlx_array, biases: mlx.mlx_array, bits: u32, group_size: u32, s: mlx.mlx_stream) !Weight {
        var dq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dq);
        try mlx.check(mlx.mlx_dequantize(&dq, w, scales, biases, mlx.mlx_optional_int.some(@intCast(group_size)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, s));
        return fromDense(dq, s);
    }

    /// From a dense `[N, K]` weight.
    pub fn fromDense(w: mlx.mlx_array, s: mlx.mlx_stream) !Weight {
        // MLX's quantizer for a transposed view leaves its outputs unwritten on CUDA: always hand it rows.
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_contiguous(&rows, w, false, s));
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, rows, mlx.mlx_optional_int.some(GROUP), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, s));
        var out = Weight{ .w = mlx.mlx_array_new(), .scales = mlx.mlx_array_new() };
        errdefer out.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&out.w, qv, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.scales, qv, 1));
        try mlx.check(mlx.mlx_array_eval(out.w));
        try mlx.check(mlx.mlx_array_eval(out.scales));
        return out;
    }

    /// `a`'s rows, then `b`'s, in one weight; `a` and `b` become views of their rows, so nothing is held twice.
    pub fn stack(a: *Weight, b: *Weight, s: mlx.mlx_stream) !Weight {
        var g = ops.Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const n = mlx.getShape(a.w)[0];
        const end = n + mlx.getShape(b.w)[0];
        const w = try g.concat(&.{ a.w, b.w }, 0);
        const sc = try g.concat(&.{ a.scales, b.scales }, 0);
        const all = [_]ops.Array{ w, sc, try g.sliceAxis(w, 0, 0, n), try g.sliceAxis(sc, 0, 0, n), try g.sliceAxis(w, 0, n, end), try g.sliceAxis(sc, 0, n, end) };
        try ops.evalMany(&all);
        a.deinit();
        b.deinit();
        a.* = .{ .w = g.escape(all[2]), .scales = g.escape(all[3]) };
        b.* = .{ .w = g.escape(all[4]), .scales = g.escape(all[5]) };
        return .{ .w = g.escape(w), .scales = g.escape(sc) };
    }
};

/// `w8a8.takeLinear` for the MXFP8 copy.
pub fn takeLinear(w: *mlx.mlx_array, scales: *mlx.mlx_array, biases: *mlx.mlx_array, bits: u32, group_size: u32, s: mlx.mlx_stream) !?Weight {
    const takes = struct {
        fn f(k: u32, n: u32) bool {
            return eligible(n, k);
        }
    }.f;
    return w8a8.takeLinearAs(Weight, takes, w, scales, biases, bits, group_size, s);
}

var engaged_logged = false;

/// `x @ W^T` on the FP8 tensor cores. An f32 x is multiplied as bf16; the result comes back in x's dtype.
pub fn forward(x: mlx.mlx_array, w: *const Weight, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    var xb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xb);
    if (dt == .float32) try mlx.check(mlx.mlx_astype(&xb, x, .bfloat16, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_qqmm(&y, if (dt == .float32) xb else x, w.w, w.scales, mlx.mlx_optional_int.some(GROUP), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, .{ .ctx = null }, s));
    if (!engaged_logged) {
        engaged_logged = true;
        log.info("[w8a8] CUDA MXFP8 route engaged (LOSSY; --no-w8a8 keeps the packed weights)\n", .{});
    }
    if (dt != .float32) return y;
    var yf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    _ = mlx.mlx_array_free(y);
    return yf;
}

test "mxfp8_cuda: within its error bar of the bf16 product at a DiT shape" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) < 10) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 3));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 96, 512 }, 2, .bfloat16, 0, 1, key, s));
    var wd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wd);
    try mlx.check(mlx.mlx_random_normal(&wd, &[_]c_int{ 256, 512 }, 2, .bfloat16, 0, 0.05, key, s));
    var w = try Weight.fromDense(wd, s);
    defer w.deinit();
    const y = try forward(x, &w, s);
    defer _ = mlx.mlx_array_free(y);
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, wd, s));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_matmul(&ref, x, wt, s));
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_subtract(&d, y, ref, s));
    var num = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(num);
    var den = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(den);
    var df = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(df);
    var rf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rf);
    try mlx.check(mlx.mlx_astype(&df, d, .float32, s));
    try mlx.check(mlx.mlx_astype(&rf, ref, .float32, s));
    const d2 = try sq(df, s);
    defer _ = mlx.mlx_array_free(d2);
    const r2 = try sq(rf, s);
    defer _ = mlx.mlx_array_free(r2);
    try mlx.check(mlx.mlx_sum(&num, d2, false, s));
    try mlx.check(mlx.mlx_sum(&den, r2, false, s));
    try mlx.check(mlx.mlx_array_eval(num));
    try mlx.check(mlx.mlx_array_eval(den));
    var a: f32 = 0;
    var b: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&a, num));
    try mlx.check(mlx.mlx_array_item_float32(&b, den));
    // MXFP8 on both operands: a few percent of the signal, never a broken GEMM.
    try std.testing.expect(@sqrt(a / b) < 0.06);
}

test "mxfp8_cuda: a transposed view quantizes to its row-major copy's bytes" {
    if (!mlx.cudaAvailable() or mlx.cudaComputeCapability(.major) < 10) return error.SkipZigTest;
    var g = ops.Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const view = try g.transpose(try @import("../dit/testkit.zig").randn(&g, &.{ 512, 256 }, 5, .bfloat16, 0.05), &.{ 1, 0 });
    var got = try Weight.fromDense(view, g.s);
    defer got.deinit();
    var want = try Weight.fromDense(try g.contiguous(view), g.s);
    defer want.deinit();
    try ops.expectBitEqual(got.w, want.w);
    try ops.expectBitEqual(got.scales, want.scales);
}

fn sq(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_square(&o, x, s));
    return o;
}
