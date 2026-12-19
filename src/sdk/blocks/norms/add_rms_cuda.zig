//! A prompt-width residual seam on CUDA in one kernel: `s = h + d` and `y = rms_norm(s) * w` (MLX's add, then its
//! rms_norm, bit for bit: the same reduction order as MLX's rms_norm_small), `y`'s rows optionally padded
//! (the model's `Shared.row_pad`) so the projection that reads it sees a non-power-of-two stride. On the measured GPU
//! only (`embed_device`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const embed_device = @import("../embed_device.zig");

const SOURCE = kernelSource("kernels/norms/add_rms.cu");

var kernel: ?mlx.mlx_fast_cuda_kernel = null;
var logged = false;

pub const Out = struct { sum: mlx.mlx_array, normed: mlx.mlx_array };

fn free(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// `h`, `d` `[..., H]` of one dtype (bf16/f16, no broadcasting), `w` `[H]`, `eps` a 0-d f32 array. Both results
/// owned by the caller; null off CUDA or for a shape the kernel does not take.
pub fn addRms(s: mlx.mlx_stream, h: mlx.mlx_array, d: mlx.mlx_array, w: mlx.mlx_array, eps: mlx.mlx_array, pad: c_int) !?Out {
    if (!embed_device.measured(s)) return null;
    const dt = mlx.mlx_array_dtype(h);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(d) != dt or mlx.mlx_array_dtype(w) != dt) return null;
    if (eps.ctx == null or mlx.mlx_array_dtype(eps) != .float32) return null;
    const sh = mlx.getShape(h);
    const dsh = mlx.getShape(d);
    if (sh.len == 0 or sh.len > 4 or dsh.len != sh.len) return null;
    for (sh, dsh) |a, b| if (a != b) return null;
    const hid = sh[sh.len - 1];
    // MLX's rms_norm_small with 128 threads and H / 1024 chunks of 8 (its dispatch for these widths).
    if (@rem(hid, 1024) != 0 or hid > 8192 or pad < 0 or @rem(pad, 8) != 0) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 1 or wsh[0] != hid) return null;
    var rows: i64 = 1;
    for (sh[0 .. sh.len - 1]) |x| rows *= x;
    const nt: c_int = 128;
    if (rows <= 0 or rows * nt > std.math.maxInt(c_int)) return null;
    const m: c_int = @intCast(rows);

    if (kernel == null) {
        const in_names = [_][*:0]const u8{ "h", "d", "w", "eps" };
        const out_names = [_][*:0]const u8{ "s", "y" };
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_cuda_kernel_new("msv_add_rms", in_vec, out_vec, SOURCE, "#include <cooperative_groups/reduce.h>\n", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
    }

    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ m, hid + pad }, 2, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, m * nt, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, nt, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "H", hid));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "PAD", pad));
    const ins = [_]mlx.mlx_array{ h, d, w, eps };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, kernel.?, in_vec, config, s));
    var sum = mlx.mlx_array_new();
    errdefer free(sum);
    try mlx.check(mlx.mlx_vector_array_get(&sum, outs, 0));
    if (!logged) {
        logged = true;
        log.info("[embed] add+RMSNorm CUDA kernel engaged: rows={d} H={d} pad={d}\n", .{ m, hid, pad });
    }
    var y = mlx.mlx_array_new();
    defer free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 1));

    var cols = mlx.mlx_array_new();
    defer free(cols);
    if (pad > 0) {
        const lo = [_]c_int{ 0, 0 };
        const hi = [_]c_int{ m, hid };
        const st = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&cols, y, &lo, 2, &hi, 2, &st, 2, s));
    } else try mlx.check(mlx.mlx_array_set(&cols, y));
    var normed = mlx.mlx_array_new();
    errdefer free(normed);
    try mlx.check(mlx.mlx_reshape(&normed, cols, sh.ptr, sh.len, s));
    return .{ .sum = sum, .normed = normed };
}

const testing = std.testing;

test "add_rms_cuda: a padded output keeps its padded row stride through the batch's reshape (no copy)" {
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!embed_device.measured(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    const h = b.keep(try hc.randArr(r, &.{ 2, 300, 4096 }, 8.0, 0.0, .bfloat16, s));
    const d = b.keep(try hc.randArr(r, &.{ 2, 300, 4096 }, 2.0, 0.0, .bfloat16, s));
    const w = b.keep(try hc.randArr(r, &.{4096}, 1.0, 1.0, .bfloat16, s));
    const eps = b.keep(mlx.mlx_array_new_float(1e-6));
    const got = (try addRms(s, h, d, w, eps, 64)) orelse return error.AddRmsDeclined;
    _ = b.keep(got.sum);
    _ = b.keep(got.normed);
    try mlx.check(mlx.mlx_array_eval(got.normed));
    const st = mlx.arrayStridesIfAvailable(got.normed) orelse return error.TestLazyView;
    std.debug.print("add_rms_cuda: padded normed [2, 300, 4096] strides {d} {d} {d}\n", .{ st[0], st[1], st[2] });
    try testing.expectEqual(@as(usize, 4096 + 64), st[1]);
}

test "add_rms_cuda: inputs one element into their buffers (off 16-byte alignment) give MLX's add and rms_norm too" {
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    if (!embed_device.measured(s)) return error.SkipZigTest;
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    const n: c_int = 37 * 1024;
    const hbuf = b.keep(try hc.randArr(r, &.{n + 1}, 8.0, 0.0, .bfloat16, s));
    const wbuf = b.keep(try hc.randArr(r, &.{1025}, 1.0, 1.0, .bfloat16, s));
    const d = b.keep(try hc.randArr(r, &.{ 37, 1024 }, 2.0, 0.0, .bfloat16, s));
    var hs = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&hs, hbuf, &[_]c_int{1}, 1, &[_]c_int{n + 1}, 1, &[_]c_int{1}, 1, s));
    var h = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&h, b.keep(hs), &[_]c_int{ 37, 1024 }, 2, s));
    _ = b.keep(h);
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&w, wbuf, &[_]c_int{1}, 1, &[_]c_int{1025}, 1, &[_]c_int{1}, 1, s));
    _ = b.keep(w);
    const eps = b.keep(mlx.mlx_array_new_float(1e-6));
    var sum = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&sum, h, d, s));
    _ = b.keep(sum);
    var nrm = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&nrm, sum, w, 1e-6, s));
    _ = b.keep(nrm);
    const got = (try addRms(s, h, d, w, eps, 0)) orelse return error.AddRmsDeclined;
    _ = b.keep(got.sum);
    _ = b.keep(got.normed);
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, got.sum, sum));
    try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, got.normed, nrm));
}

test "add_rms_cuda: sum and norm equal MLX's add and rms_norm bit for bit, padded or not" {
    const ops = @import("../../../mlx/ops.zig");
    const randn = @import("../dit/testkit.zig").randn;
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    for ([_]c_int{ 232, 1024, 3712 }) |rows| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const h = try randn(&g, &.{ rows, 4096 }, 7, .bfloat16, 8);
        const d = try randn(&g, &.{ rows, 4096 }, 8, .bfloat16, 2);
        const w = try randn(&g, &.{4096}, 9, .bfloat16, 1);
        const eps = try g.scalar(1e-6, .float32);
        const sum = try g.add(h, d);
        const nrm = try g.rmsNorm(sum, w, 1e-6);
        for ([_]c_int{ 0, 64 }) |pad| {
            const got = (try addRms(s, h, d, w, eps, pad)) orelse return error.AddRmsDeclined;
            _ = try g.adopt(got.sum);
            _ = try g.adopt(got.normed);
            try testing.expect(try bf16BitEqual(got.sum, sum, s));
            try testing.expect(try bf16BitEqual(got.normed, nrm, s));
        }
    }
}
