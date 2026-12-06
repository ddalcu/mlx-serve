//! sdk/blocks/moe/expert_sum.
//! Owns `weightedSum`: the MoE tail (score-weighted sum over the top-K experts, plus the sigmoid-gated shared expert) as one CUDA launch.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const router_kernel = @import("router_kernel.zig");
const sigmoidTableFor = @import("../mlp/fused_activations.zig").sigmoidTableFor;
const testing = std.testing;

const SOURCE = kernelSource("kernels/moe/expert_sum.cu");
var kernel: ?mlx.mlx_fast_cuda_kernel = null;
const Key = struct { shape: router_kernel.ShapeKey, dtype: mlx.mlx_dtype, shared: bool };
var cfg: [2]?mlx.mlx_fast_cuda_kernel_config = .{ null, null };
var cfg_key: [2]Key = undefined;

pub const Shared = struct { down: mlx.mlx_array, logit: mlx.mlx_array };

/// `down` [.., K, D] weighted by `scores` [.., K], summed over K, plus `shared.down` [.., D] gated by
/// sigmoid(`shared.logit`) when given: bit for bit the op chain. Null off CUDA or for a dtype/shape it does not serve.
pub fn weightedSum(s: mlx.mlx_stream, down: mlx.mlx_array, scores: mlx.mlx_array, shared: ?Shared) !?mlx.mlx_array {
    if (!mlx.cudaAvailable() or !mlx.streamOnGpuDevice(s)) return null;
    const dt = mlx.mlx_array_dtype(down);
    if ((dt != .bfloat16 and dt != .float16) or mlx.mlx_array_dtype(scores) != dt) return null;
    // `down` is [.., K, D] or, with unit batch dims squeezed away, [K, D]; the output takes `scores`' leading dims.
    const sh = mlx.getShape(scores);
    if (sh.len < 1 or sh.len > 4) return null;
    const nk = sh[sh.len - 1];
    const d = mlx.getShape(down)[mlx.getShape(down).len - 1];
    var rows: c_int = 1;
    for (sh[0 .. sh.len - 1]) |x| rows *= x;
    if (mlx.mlx_array_size(down) != @as(usize, @intCast(rows * nk * d))) return null;
    if (shared) |sd| {
        if (mlx.mlx_array_dtype(sd.down) != dt or mlx.mlx_array_dtype(sd.logit) != dt) return null;
        if (mlx.mlx_array_size(sd.down) != @as(usize, @intCast(rows * d)) or mlx.mlx_array_size(sd.logit) != @as(usize, @intCast(rows))) return null;
    }
    if (kernel == null) {
        const in_names = [_][*:0]const u8{ "down", "scores", "shared", "glogit", "sigtab" };
        const out_names = [_][*:0]const u8{"out"};
        const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_cuda_kernel_new("mlxserve_expert_sum", in_vec, out_vec, SOURCE, "", true, 0);
        if (k.ctx == null) return null;
        kernel = k;
    }
    const slot: usize = @intFromBool(shared != null);
    const key = Key{ .shape = router_kernel.ShapeKey.from(sh), .dtype = dt, .shared = shared != null };
    if (cfg[slot] == null or !std.meta.eql(cfg_key[slot], key)) {
        if (cfg[slot]) |c| _ = mlx.mlx_fast_cuda_kernel_config_free(c);
        var out_shape: [4]c_int = undefined;
        @memcpy(out_shape[0 .. sh.len - 1], sh[0 .. sh.len - 1]);
        out_shape[sh.len - 1] = d;
        const c2 = mlx.mlx_fast_cuda_kernel_config_new();
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c2, &out_shape, sh.len, dt));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c2, "T", dt));
        const n = rows * d;
        const ints = .{ .{ "NR", rows }, .{ "D", d }, .{ "NK", nk }, .{ "SHARED", @as(c_int, @intFromBool(shared != null)) } };
        inline for (ints) |kv| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c2, kv[0], kv[1]));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c2, @divTrunc(n + 255, 256) * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c2, 256, 1, 1));
        cfg[slot] = c2;
        cfg_key[slot] = key;
    }
    const sigtab = try sigmoidTableFor(s, dt);
    const ins = [_]mlx.mlx_array{ down, scores, if (shared) |x| x.down else down, if (shared) |x| x.logit else scores, sigtab };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, kernel.?, in_vec, cfg[slot].?, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

test "weightedSum equals multiply + sum + the sigmoid-gated shared add, bit for bit" {
    if (!mlx.cudaAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const parity = @import("../../testing/parity.zig");
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xE59);
    const rnd = prng.random();
    for ([_]bool{ false, true }) |gated| {
        const down = try parity.testRandUniformBf16(rnd, &.{ 3, 1, 8, 512 }, -2, 2, s);
        defer _ = mlx.mlx_array_free(down);
        const scores = try parity.testRandUniformBf16(rnd, &.{ 3, 1, 8 }, 0, 1, s);
        defer _ = mlx.mlx_array_free(scores);
        const sd = try parity.testRandUniformBf16(rnd, &.{ 3, 1, 512 }, -2, 2, s);
        defer _ = mlx.mlx_array_free(sd);
        const logit = try parity.testRandUniformBf16(rnd, &.{ 3, 1, 1 }, -4, 4, s);
        defer _ = mlx.mlx_array_free(logit);

        var se = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(se);
        try mlx.check(mlx.mlx_expand_dims(&se, scores, -1, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_multiply(&w, down, se, s));
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_sum_axis(&sum, w, -2, false, s));
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        if (gated) {
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, logit, s));
            var sg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sg);
            try mlx.check(mlx.mlx_multiply(&sg, sig, sd, s));
            try mlx.check(mlx.mlx_add(&want, sum, sg, s));
        } else try mlx.check(mlx.mlx_array_set(&want, sum));

        const got = (try weightedSum(s, down, scores, if (gated) .{ .down = sd, .logit = logit } else null)).?;
        defer _ = mlx.mlx_array_free(got);
        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
        var gf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gf);
        try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
        var a: [3 * 512]f32 = undefined;
        var b: [3 * 512]f32 = undefined;
        try parity.testReadF32(wf, &a, s);
        try parity.testReadF32(gf, &b, s);
        try testing.expectEqualSlices(f32, &a, &b);
    }
}
