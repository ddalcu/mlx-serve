//! sdk/blocks/moe/topk_remap.
//! Owns moeTopkRemap, moeTopkTau, DEAD_ID, and their tests.

const std = @import("std");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");

/// The dead-slot expert id the decode gather kernels skip. A slot remapped to
/// it carries weight 0 by construction, so a kernel that still reads it would
/// add nothing — but only sentinel-aware kernels may ever see it.
pub const DEAD_ID: u32 = 0xffffffff;

pub const REMAP_SOURCE = kernelSource("kernels/moe/topk_remap.metal");
var remap_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getRemapKernel() !mlx.mlx_fast_metal_kernel {
    if (remap_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "inds", "scores", "tau_v" };
    const output_names = [_][*:0]const u8{ "rinds", "rscores" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("mlxserve_moe_topk_remap", in_vec, out_vec, REMAP_SOURCE, "", true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    remap_kernel = kernel;
    return kernel;
}

/// The opt-in adaptive top-k floor: a routed slot whose normalized weight is
/// under tau x the token's top slot weight is dropped before the expert
/// gathers (survivors rescaled to the row's mass). 0 — the default — never
/// launches the remap, so routing is bit-exact to today. 1 is refused: the
/// kernel's floor is strict, so a tau of 1 kills the argmax too.
pub fn moeTopkTau() f32 {
    const tau = env.float(.MLX_SERVE_MOE_TOPK_TAU, 0);
    return if (tau > 0 and tau < 1) tau else 0;
}

/// Everything the cached kernel config bakes in: the slot count and the scores
/// dtype. Rows ride the grid, not the key, but still key it — a cached config
/// pins the output shapes it was armed with.
const CfgKey = struct { rows: c_int, topk: c_int, dtype: mlx.mlx_dtype };
var cfg_slot: struct { cfg: ?mlx.mlx_fast_metal_kernel_config = null, key: CfgKey = undefined } = .{};
var tau_arr: mlx.mlx_array = .{ .ctx = null };
var engaged = false;

pub const Remapped = struct {
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
};

/// `inds`, `scores`: [.., K] routing output (K <= 32, one lane a slot; leading
/// dims flatten to rows). Returns `rinds`/`rscores` ([rows, K]: dead slots
/// DEAD_ID / weight 0, survivors rescaled to the row's mass), or null when the
/// feature is off, off-GPU, or the geometry/dtypes miss — callers then keep
/// the originals. `rinds` is only safe for kernels that skip DEAD_ID; the
/// sorted/composed and CUDA paths keep `inds` (a dead score sums to 0 there).
pub fn moeTopkRemap(s: mlx.mlx_stream, inds: mlx.mlx_array, scores: mlx.mlx_array) !?Remapped {
    const tau = moeTopkTau();
    if (tau == 0) return null;
    if (!mlx.streamIsGpu(s)) return null;
    const ish = mlx.getShape(inds);
    const ssh = mlx.getShape(scores);
    if (ish.len < 1 or ssh.len < 1) return null;
    const topk = ish[ish.len - 1];
    if (ssh[ssh.len - 1] != topk or topk < 1 or topk > 32) return null;
    if (mlx.mlx_array_size(inds) != mlx.mlx_array_size(scores)) return null;
    const sd = mlx.mlx_array_dtype(scores);
    if (sd != .float32 and sd != .bfloat16 and sd != .float16) return null;
    const rows: c_int = @intCast(@divExact(mlx.mlx_array_size(scores), @as(usize, @intCast(topk))));

    var ind2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ind2);
    try mlx.check(mlx.mlx_reshape(&ind2, inds, &.{ rows, topk }, 2, s));
    var sc2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc2);
    try mlx.check(mlx.mlx_reshape(&sc2, scores, &.{ rows, topk }, 2, s));

    var inds_u32 = ind2;
    var inds_owned = false;
    if (mlx.mlx_array_dtype(ind2) != .uint32) {
        inds_u32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&inds_u32, ind2, .uint32, s));
        inds_owned = true;
    }
    defer if (inds_owned) {
        _ = mlx.mlx_array_free(inds_u32);
    };

    const key = CfgKey{ .rows = rows, .topk = topk, .dtype = sd };
    if (cfg_slot.cfg == null or !std.meta.eql(cfg_slot.key, key)) {
        if (cfg_slot.cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const config = mlx.mlx_fast_metal_kernel_config_new();
        const out_shape = [_]c_int{ rows, topk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 2, sd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", sd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "NK", topk));
        cfg_slot = .{ .cfg = config, .key = key };
    }
    // tau is read per call: a cached f32 scalar would pin the first value.
    if (tau_arr.ctx != null) _ = mlx.mlx_array_free(tau_arr);
    tau_arr = mlx.mlx_array_new_float(tau);
    const inputs_arr = [_]mlx.mlx_array{ inds_u32, sc2, tau_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);

    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, try getRemapKernel(), inputs_vec, cfg_slot.cfg.?, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var rinds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rinds);
    var rscores = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rscores);
    try mlx.check(mlx.mlx_vector_array_get(&rinds, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&rscores, outputs_vec, 1));

    if (!engaged) {
        engaged = true;
        log.info("[moe] adaptive top-k remap engaged: tau={d} rows={d} K={d}\n", .{ tau, rows, topk });
    }
    return .{ .inds = rinds, .scores = rscores };
}

test "moeTopkTau: unset and out-of-range values are off, (0,1] engages" {
    const t = struct { v: ?[*:0]const u8, want: f32 };
    const cases = [_]t{
        .{ .v = null, .want = 0 },
        .{ .v = "0", .want = 0 },
        .{ .v = "0.3", .want = 0.3 },
        .{ .v = "0.999", .want = 0.999 },
        .{ .v = "1", .want = 0 },
        .{ .v = "1.0001", .want = 0 },
        .{ .v = "-0.5", .want = 0 },
        .{ .v = "abc", .want = 0 },
        .{ .v = "nan", .want = 0 },
    };
    for (cases) |c| {
        const guard = env.override(.MLX_SERVE_MOE_TOPK_TAU, c.v);
        defer guard.restore();
        try std.testing.expectEqual(c.want, moeTopkTau());
    }
}

test "moeTopkRemap: off tau passes the routing through untouched" {
    const guard = env.override(.MLX_SERVE_MOE_TOPK_TAU, "0");
    defer guard.restore();
    try std.testing.expect(try moeTopkRemap(.{}, .{}, .{}) == null);
}
