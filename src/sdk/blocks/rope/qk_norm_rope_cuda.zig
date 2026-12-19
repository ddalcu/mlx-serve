//! A prompt-width joined q|k|v projection into the attention's head-major q, k, v on CUDA in one kernel: q and k
//! RMS-normed per head and roped from position 0 (MLX's rms_norm and rope bit for bit: the same reduction order), v
//! transposed.
//! MLX runs these as two norms, two ropes and the transposes' copies.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const embed_device = @import("../embed_device.zig");
const log = @import("../../util/log.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;

const SOURCE = kernelSource("kernels/rope/qk_norm_rope_heads.cu");

var kernel: ?mlx.mlx_fast_cuda_kernel = null;
var logged = false;

fn free(a: mlx.mlx_array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

pub const Heads = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

/// `qkv` `[B, S, (hq + 2 hk) * 128]` (contiguous), `qw`/`kw` `[128]`: q `[B, hq, S, 128]`, k and v
/// `[B, hk, S, 128]`, owned by the caller: views of `[B, S, heads, 128]` buffers, so the attention's output comes
/// back in that order and `mergeHeads` is a view. Null off the measured GPU (`embed_device`) or for a shape the kernel
/// does not take.
pub fn heads(s: mlx.mlx_stream, qkv: mlx.mlx_array, qw: mlx.mlx_array, kw: mlx.mlx_array, hq: c_int, hk: c_int, eps: f32, rope_base: f32, rope_scale: f32) !?Heads {
    if (!embed_device.measured(s)) return null;
    const dt = mlx.mlx_array_dtype(qkv);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(qw) != dt or mlx.mlx_array_dtype(kw) != dt) return null;
    const sh = mlx.getShape(qkv);
    if (sh.len != 3 or sh[2] != (hq + 2 * hk) * 128) return null;
    for ([_]mlx.mlx_array{ qw, kw }) |w| {
        const wsh = mlx.getShape(w);
        if (wsh.len != 1 or wsh[0] != 128) return null;
        const st = mlx.arrayStridesIfAvailable(w) orelse return null;
        if (st[0] != 1) return null;
    }
    const warps: i64 = @as(i64, sh[0]) * sh[1] * (hq + 2 * hk);
    if (warps <= 0 or warps * 32 > std.math.maxInt(c_int)) return null;

    if (kernel == null) {
        const in_names = [_][*:0]const u8{ "qkv", "qw", "kw", "prm" };
        const out_names = [_][*:0]const u8{ "q", "k", "v" };
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_cuda_kernel_new("msv_qk_norm_rope_heads", in_vec, out_vec, SOURCE, "#include <cooperative_groups/reduce.h>\n", true, 0);
        if (k.ctx == null) return error.CudaKernelCreateFailed;
        kernel = k;
    }
    const pv = [_]f32{ eps, std.math.log2(rope_base), rope_scale };
    const prm = mlx.mlx_array_new_data(&pv, &[_]c_int{3}, 1, .float32);
    defer free(prm);

    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ sh[0], sh[1], hq, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ sh[0], sh[1], hk, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ sh[0], sh[1], hk, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, @intCast(warps * 32), 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(config, "T", dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "HQ", hq));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "HK", hk));
    const ins = [_]mlx.mlx_array{ qkv, qw, kw, prm };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, kernel.?, in_vec, config, s));
    var r: Heads = .{ .q = mlx.mlx_array_new(), .k = mlx.mlx_array_new(), .v = mlx.mlx_array_new() };
    errdefer {
        free(r.q);
        free(r.k);
        free(r.v);
    }
    const perm = [_]c_int{ 0, 2, 1, 3 };
    if (!logged) {
        logged = true;
        log.info("[embed] q/k norm+rope CUDA kernel engaged: B={d} S={d} heads={d}/{d}\n", .{ sh[0], sh[1], hq, hk });
    }
    for ([_]*mlx.mlx_array{ &r.q, &r.k, &r.v }, 0..) |dst, i| {
        var bshd = mlx.mlx_array_new();
        defer free(bshd);
        try mlx.check(mlx.mlx_vector_array_get(&bshd, outs, i));
        try mlx.check(mlx.mlx_transpose_axes(dst, bshd, &perm, 4, s));
    }
    return r;
}

const testing = std.testing;

test "qk_norm_rope_cuda: heads declines a stepped query or key norm weight" {
    const ops = @import("../../../mlx/ops.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const qkv = try g.zeros(&.{ 1, 1, 6144 }, .bfloat16);
    const buf = try g.arange(0, 256, 1, .bfloat16);
    const tight = try g.sliceAxis(buf, 0, 0, 128);
    const step = try g.reshape(try g.sliceAxis(try g.reshape(buf, &.{ 128, 2 }), 1, 0, 1), &.{128});
    try ops.eval(tight);
    try ops.eval(step);
    try testing.expectEqual(2, mlx.arrayStridesIfAvailable(step).?[0]);
    try testing.expect(try heads(s, qkv, step, tight, 32, 8, 1e-6, 1000000, 1) == null);
    try testing.expect(try heads(s, qkv, tight, step, 32, 8, 1e-6, 1000000, 1) == null);
}

test "qk_norm_rope_cuda: q, k and v equal MLX per-head RMSNorm, transpose and RoPE" {
    const ops = @import("../../../mlx/ops.zig");
    const randn = @import("../dit/testkit.zig").randn;
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.measured(s)) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 1, 232 }, .{ 4, 256 }, .{ 16, 232 } }) |bs| {
        const batch, const seq = bs;
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const qkv = try randn(&g, &.{ batch, seq, 6144 }, 11, .bfloat16, 1);
        const qw = try randn(&g, &.{128}, 12, .bfloat16, 1);
        const kw = try randn(&g, &.{128}, 13, .bfloat16, 1);
        const got = (try heads(s, qkv, qw, kw, 32, 8, 1e-6, 1000000, 1)) orelse return error.HeadsDeclined;
        const out = [_]ops.Array{ try g.adopt(got.q), try g.adopt(got.k), try g.adopt(got.v) };
        const offsets = [_]c_int{ 0, 4096, 5120, 6144 };
        for (out, 0..) |actual, i| {
            const part = try g.sliceAxis(qkv, 2, offsets[i], offsets[i + 1]);
            const h = try g.reshape(part, &.{ batch, seq, -1, 128 });
            const norm = if (i == 2) h else try g.rmsNorm(h, if (i == 0) qw else kw, 1e-6);
            const t = try g.transpose(norm, &.{ 0, 2, 1, 3 });
            const want = if (i == 2) t else try g.rope(t, 128, 1000000, 0);
            try testing.expect(try bf16BitEqual(actual, want, s));
        }
    }
}

test "qk_norm_rope_cuda: an unaligned input matches its aligned copy and other GPUs decline" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const hc = @import("../hc/hc_cuda.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var b: hc.Bag = .{};
    defer b.free();
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const hq: c_int = 32;
    const hk: c_int = 8;
    const qkv = b.keep(try hc.randArr(r, &.{ 2, 37, (hq + 2 * hk) * 128 }, 6.0, 0.0, .bfloat16, s));
    const qw = b.keep(try hc.randArr(r, &.{128}, 1.0, 1.0, .bfloat16, s));
    const kw = b.keep(try hc.randArr(r, &.{128}, 1.0, 1.0, .bfloat16, s));
    // Inputs the kernel takes: off the measured GPU only the device declines them.
    if (!embed_device.measured(s)) return testing.expect((try heads(s, qkv, qw, kw, hq, hk, 1e-6, 1000000.0, 1.0)) == null);
    try mlx.check(mlx.mlx_array_eval(qw));
    try mlx.check(mlx.mlx_array_eval(kw));
    // qkv one element into its buffer (off 16-byte alignment) gives what its aligned copy gives.
    const n: c_int = 2 * 37 * (hq + 2 * hk) * 128;
    const flat = b.keep(try hc.randArr(r, &.{n + 1}, 6.0, 0.0, .bfloat16, s));
    var tail = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&tail, flat, &[_]c_int{1}, 1, &[_]c_int{n + 1}, 1, &[_]c_int{1}, 1, s));
    var off = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&off, b.keep(tail), &[_]c_int{ 2, 37, (hq + 2 * hk) * 128 }, 3, s));
    _ = b.keep(off);
    // `x * 1` in bf16: the same values in a fresh (aligned) buffer.
    const one_f = b.keep(mlx.mlx_array_new_float(1.0));
    var one = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&one, one_f, .bfloat16, s));
    var aligned = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&aligned, off, b.keep(one), s));
    _ = b.keep(aligned);
    const from_off = (try heads(s, off, qw, kw, hq, hk, 1e-6, 1000000.0, 1.0)) orelse return error.HeadsDeclined;
    const from_aligned = (try heads(s, aligned, qw, kw, hq, hk, 1e-6, 1000000.0, 1.0)) orelse return error.HeadsDeclined;
    for ([_]mlx.mlx_array{ from_off.q, from_off.k, from_off.v }, [_]mlx.mlx_array{ from_aligned.q, from_aligned.k, from_aligned.v }) |x, y| {
        try testing.expectEqual(@as(f32, 0), try hc.rmsDiff(&b, s, b.keep(x), b.keep(y)));
    }
}
