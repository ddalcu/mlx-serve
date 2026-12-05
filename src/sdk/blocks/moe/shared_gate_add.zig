//! Fused `expert_sum + sigmoid(gate_logit) * down` in a single Metal launch, bit-exact with MLX.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;

pub const SOURCE: [:0]const u8 = kernelSource("kernels/moe/shared_gate_add.metal");

var kernel: ?mlx.mlx_fast_metal_kernel = null;
const CfgKey = struct { rows: c_int, dim: c_int, dt: mlx.mlx_dtype };
var cfg_cache: KernelCfgCache(CfgKey, 1, 32) = .{};

fn ensureContiguous(out: *mlx.mlx_array, arr: mlx.mlx_array, s: mlx.mlx_stream) !void {
    try mlx.check(mlx.mlx_contiguous(out, arr, false, s));
}

fn supportedDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Returns `expert_sum + sigmoid(gate_logit) * down` with shape `mlx.getShape(expert_sum)`.
/// Requires `gate_logit` dtype == `expert_sum` dtype so no implicit promotion occurs; returns `null` otherwise.
pub fn moeSharedGateAdd(
    expert_sum: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    down: mlx.mlx_array,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !mlx.metalKernelsAvailable()) return null;
    if (expert_sum.ctx == null or gate_logit.ctx == null or down.ctx == null) return null;
    const dt = mlx.mlx_array_dtype(expert_sum);
    if (!supportedDtype(dt) or mlx.mlx_array_dtype(down) != dt or mlx.mlx_array_dtype(gate_logit) != dt) return null;

    const es_sh = mlx.getShape(expert_sum);
    const dn_sh = mlx.getShape(down);
    if (es_sh.len == 0 or es_sh.len != dn_sh.len) return null;
    for (es_sh, dn_sh) |a, b| {
        if (a != b) return null;
    }
    const dim = es_sh[es_sh.len - 1];
    if (dim <= 0) return null;
    const total = mlx.mlx_array_size(expert_sum);
    if (total < 8) return null;
    const rows_sz = total / @as(usize, @intCast(dim));
    const rows: c_int = @intCast(rows_sz);
    if (mlx.mlx_array_size(gate_logit) != rows_sz) return null;

    var es_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(es_contig);
    try ensureContiguous(&es_contig, expert_sum, s);
    var es_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(es_2d);
    const sh2 = [_]c_int{ rows, dim };
    try mlx.check(mlx.mlx_reshape(&es_2d, es_contig, &sh2, 2, s));

    var dn_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_contig);
    try ensureContiguous(&dn_contig, down, s);
    var dn_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_2d);
    try mlx.check(mlx.mlx_reshape(&dn_2d, dn_contig, &sh2, 2, s));

    var gl_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gl_contig);
    try ensureContiguous(&gl_contig, gate_logit, s);
    var gl_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gl_1d);
    const sh1 = [_]c_int{rows};
    try mlx.check(mlx.mlx_reshape(&gl_1d, gl_contig, &sh1, 1, s));

    if (kernel == null) {
        const names_in = [_][*:0]const u8{ "ES", "GL", "DN" };
        const names_out = [_][*:0]const u8{"OUT"};
        const in_vec = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_shared_gate_add", in_vec, out_vec, SOURCE, "", false, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
    }

    const key = CfgKey{ .rows = rows, .dim = dim, .dt = dt };
    const cfg = if (cfg_cache.get(key)) |hit| hit[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ rows, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", dim));
        cfg_cache.put(key, .{c});
        break :blk c;
    };

    const ins = [_]mlx.mlx_array{ es_2d, gl_1d, dn_2d };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel.?, in_vec, cfg, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_vector_array_get(&flat, outs, 0));

    if (es_sh.len == 2) {
        var res = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(res);
        try mlx.check(mlx.mlx_array_set(&res, flat));
        return res;
    }
    var reshaped = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, flat, es_sh.ptr, es_sh.len, s));
    return reshaped;
}

const testing = std.testing;

fn refGateAdd(es: mlx.mlx_array, gl: mlx.mlx_array, dn: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(es);
    var gl_shaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gl_shaped);
    if (sh.len == 3) {
        const gsh = [_]c_int{ sh[0], sh[1], 1 };
        try mlx.check(mlx.mlx_reshape(&gl_shaped, gl, &gsh, 3, s));
    } else {
        const gsh = [_]c_int{ sh[0], 1 };
        try mlx.check(mlx.mlx_reshape(&gl_shaped, gl, &gsh, 2, s));
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gl_shaped, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, sig, dn, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, es, prod, s));
    return out;
}

fn checkBitExact(comptime rank: usize, shape: [rank]c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    const rows: usize = if (rank == 3) @intCast(shape[0] * shape[1]) else @intCast(shape[0]);
    const dim: usize = @intCast(shape[rank - 1]);
    const total = rows * dim;
    const alloc = std.heap.page_allocator;
    const es_f = try alloc.alloc(f32, total);
    defer alloc.free(es_f);
    const dn_f = try alloc.alloc(f32, total);
    defer alloc.free(dn_f);
    const gl_f = try alloc.alloc(f32, rows);
    defer alloc.free(gl_f);
    for (0..total) |i| {
        const fi: f32 = @floatFromInt(i % 97);
        es_f[i] = 0.03 * fi - 1.4;
        dn_f[i] = -0.02 * @as(f32, @floatFromInt(i % 53)) + 0.5;
    }
    for (0..rows) |r| gl_f[r] = 0.7 * @as(f32, @floatFromInt(r)) - 2.5;

    const es_raw = mlx.mlx_array_new_data(es_f.ptr, &shape, rank, .float32);
    defer _ = mlx.mlx_array_free(es_raw);
    const dn_raw = mlx.mlx_array_new_data(dn_f.ptr, &shape, rank, .float32);
    defer _ = mlx.mlx_array_free(dn_raw);
    const gl_sh = [_]c_int{@intCast(rows)};
    const gl_raw = mlx.mlx_array_new_data(gl_f.ptr, &gl_sh, 1, .float32);
    defer _ = mlx.mlx_array_free(gl_raw);

    var es = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(es);
    try mlx.check(mlx.mlx_astype(&es, es_raw, dt, s));
    var dn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn);
    try mlx.check(mlx.mlx_astype(&dn, dn_raw, dt, s));
    var gl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gl);
    try mlx.check(mlx.mlx_astype(&gl, gl_raw, dt, s));

    const got = (try moeSharedGateAdd(es, gl, dn, s)).?;
    defer _ = mlx.mlx_array_free(got);
    const ref = try refGateAdd(es, gl, dn, s);
    defer _ = mlx.mlx_array_free(ref);

    var got_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_f);
    try mlx.check(mlx.mlx_astype(&got_f, got, .float32, s));
    var ref_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f);
    try mlx.check(mlx.mlx_astype(&ref_f, ref, .float32, s));
    try mlx.check(mlx.mlx_array_eval(got_f));
    try mlx.check(mlx.mlx_array_eval(ref_f));

    const gp = mlx.mlx_array_data_float32(got_f).?;
    const rp = mlx.mlx_array_data_float32(ref_f).?;
    var max_abs: f32 = 0;
    for (0..total) |i| {
        const d = @abs(gp[i] - rp[i]);
        if (d > max_abs) max_abs = d;
    }
    if (max_abs > 0.0) {
        std.debug.print("max_abs={d} (dt={s})\n", .{ max_abs, @tagName(dt) });
    }
    try testing.expectEqual(@as(f32, 0.0), max_abs);
}

test "shared_gate_add: matches sigmoid*down+expert_sum bit-exact for bf16/f16/f32 and declines mixed dtypes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    try checkBitExact(2, .{ 12, 2048 }, .bfloat16, s);
    try checkBitExact(3, .{ 4, 3, 2048 }, .bfloat16, s);
    try checkBitExact(2, .{ 5, 13 }, .float16, s);
    try checkBitExact(2, .{ 5, 2048 }, .float32, s);

    // Mixed dtype (bf16 activations + f32 gate_logit) declines so MLX promotes normally.
    const z_sh = [_]c_int{ 2, 16 };
    const g_sh = [_]c_int{2};
    var es = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(es);
    try mlx.check(mlx.mlx_zeros(&es, &z_sh, 2, .bfloat16, s));
    var dn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn);
    try mlx.check(mlx.mlx_zeros(&dn, &z_sh, 2, .bfloat16, s));
    var gl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gl);
    try mlx.check(mlx.mlx_zeros(&gl, &g_sh, 1, .float32, s));
    try testing.expect((try moeSharedGateAdd(es, gl, dn, s)) == null);
}
