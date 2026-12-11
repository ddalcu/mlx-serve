//! Two-pass chunked WY-form Gated DeltaNet prefill on NAX tensor units (`gdnWyNax`).
//! Pass 1 (`gdn_wy_nax_prep`) computes per-chunk `M = (I + A)^{-1}`, `P`, and cumulative log-decay `G`
//! once per key head in parallel across all chunks; Pass 2 (`gdn_wy_nax_scan`) walks chunks with each
//! value-column slice's FP32 state resident in NAX cooperative-tensor registers.

const std = @import("std");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const naxAvailable = @import("../../../mlx/device.zig").naxAvailable;
const kernels = @import("kernels.zig");
const attn256MaxDiff = @import("../attention/attn256.zig").attn256MaxDiff;
const attn256RandBf16 = @import("../attention/attn256.zig").attn256RandBf16;
const testing = std.testing;

pub const GDN_WY_NAX_HEADER = kernelSource("kernels/gdn/gdn_wy_nax_header.metal");
pub const GDN_WY_NAX_PREP_SOURCE = kernelSource("kernels/gdn/gdn_wy_nax_prep.metal");
pub const GDN_WY_NAX_SCAN_SOURCE = kernelSource("kernels/gdn/gdn_wy_nax_scan.metal");

pub const GDN_WY_CHUNK: c_int = 64;
pub const GDN_WY_NS: c_int = 4;
pub const GDN_WY_PREP_NSG: c_int = 4;
pub const GDN_WY_SCAN_NSG: c_int = 8;
/// Minimum sequence length for WY-NAX prefill: below 1024 tokens (16 chunks of C=64), single-dispatch
/// `gdn_pipelined` avoids the two-pass launch and M/P/G staging overhead on short / late-join prefills.
pub const GDN_WY_MIN_SEQ: c_int = 1024;

/// Threadgroup SRAM footprints for Gate 5 chip-limit checking.
pub const GDN_WY_PREP_TG_BYTES: usize = 2 * 64 * 4 + 2 * 64 * 4 + 64 * 64 * 4 + 64 * 64 * 2;
pub const GDN_WY_SCAN_TG_BYTES: usize = 32 * 128 * 2 + 64 * 32 * 4 + 64 * 32 * 2 + 3 * 64 * 4;

pub const WyResult = struct { y: mlx.mlx_array, state: mlx.mlx_array };

var wy_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_engaged_logged: bool = false;

/// Peak transient bytes held by `gdnWyNax` between Pass 1 and Pass 2 for one live layer:
/// `M` and `P` (`2 * [B, Hv, nc, C*C]` bf16) plus `G_out` (`[B, Hv, nc, C]` f32).
pub fn gdnWyNaxTransientBytes(batch: u64, hv: u64, seq_len: u64) u64 {
    if (seq_len < @as(u64, @intCast(GDN_WY_MIN_SEQ)) or batch == 0 or hv == 0) return 0;
    const c: u64 = @intCast(GDN_WY_CHUNK);
    const nc = (seq_len + c - 1) / c;
    return batch * hv * nc * (2 * c * c * 2 + c * 4);
}

pub fn gdnWyNaxEligible(
    seq_len: c_int,
    batch: c_int,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    in_dtype: mlx.mlx_dtype,
    state_dtype: mlx.mlx_dtype,
    out_dtype: mlx.mlx_dtype,
    nax: bool,
) bool {
    if (!nax) return false;
    if (seq_len < GDN_WY_MIN_SEQ or batch < 1) return false;
    if (dk != 128 or dv != 128) return false;
    if (hk < 1 or hv != hk * 2) return false;
    return in_dtype == .bfloat16 and state_dtype == .float32 and out_dtype == .bfloat16;
}

pub fn gdnWyNaxEnabled() bool {
    if (!naxAvailable()) return false;
    return env.on(.MLX_SERVE_GDN_WY_NAX);
}

fn getPrepKernel() !mlx.mlx_fast_metal_kernel {
    if (wy_prep_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "k", "g", "beta", "T_arr" };
    const outs = [_][*:0]const u8{ "M", "P", "G_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(
        "msv_gdn_wy_nax_prep",
        in_vec,
        out_vec,
        GDN_WY_NAX_PREP_SOURCE,
        GDN_WY_NAX_HEADER,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    wy_prep_kernel = k;
    return k;
}

fn getScanKernel() !mlx.mlx_fast_metal_kernel {
    if (wy_scan_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "k", "v", "beta", "M", "P", "G_in", "state_in", "T_arr" };
    const outs = [_][*:0]const u8{ "y", "state_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(
        "msv_gdn_wy_nax_scan",
        in_vec,
        out_vec,
        GDN_WY_NAX_SCAN_SOURCE,
        GDN_WY_NAX_HEADER,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    wy_scan_kernel = k;
    return k;
}

/// Run the two-pass chunked WY NAX Gated DeltaNet prefill recurrence. Returns null when the
/// call is outside the eligible NAX bf16/f32-state geometry, leaving callers on `gdn_pipelined`.
pub fn gdnWyNax(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    g: mlx.mlx_array,
    beta: mlx.mlx_array,
    state_in: mlx.mlx_array,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    seq_len: c_int,
    out_dtype: mlx.mlx_dtype,
) !?WyResult {
    if (!mlx.streamIsGpu(s)) return null;
    if (!gdnWyNaxEligible(seq_len, batch, hk, hv, dk, dv, mlx.mlx_array_dtype(q), mlx.mlx_array_dtype(state_in), out_dtype, gdnWyNaxEnabled())) {
        return null;
    }

    const nc: c_int = @divTrunc(seq_len + GDN_WY_CHUNK - 1, GDN_WY_CHUNK);
    const one = [_]c_int{1};
    const t_data = [_]i32{seq_len};
    const t_arr = mlx.mlx_array_new_data(&t_data, &one, 1, .int32);
    defer _ = mlx.mlx_array_free(t_arr);

    const prep_k = try getPrepKernel();
    const prep_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(prep_cfg);
    const mp_shape = [_]c_int{ batch, hv, nc, GDN_WY_CHUNK * GDN_WY_CHUNK };
    const g_shape = [_]c_int{ batch, hv, nc, GDN_WY_CHUNK };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(prep_cfg, &mp_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(prep_cfg, &mp_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(prep_cfg, &g_shape, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(prep_cfg, nc * GDN_WY_PREP_NSG * 32, hk, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(prep_cfg, GDN_WY_PREP_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(prep_cfg, "Hk", hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(prep_cfg, "Hv", hv));

    const prep_ins = [_]mlx.mlx_array{ q, k, g, beta, t_arr };
    const prep_in_vec = mlx.mlx_vector_array_new_data(&prep_ins, prep_ins.len);
    defer _ = mlx.mlx_vector_array_free(prep_in_vec);
    var prep_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(prep_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&prep_outs, prep_k, prep_in_vec, prep_cfg, s));
    if (mlx.mlx_vector_array_size(prep_outs) != 3) return error.MetalKernelBadOutputCount;

    var m_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m_arr);
    var p_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p_arr);
    var g_cum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_cum);
    try mlx.check(mlx.mlx_vector_array_get(&m_arr, prep_outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&p_arr, prep_outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&g_cum, prep_outs, 2));

    const scan_k = try getScanKernel();
    const scan_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(scan_cfg);
    const y_shape = [_]c_int{ batch, seq_len, hv, dv };
    const st_shape = [_]c_int{ batch, hv, dv, dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(scan_cfg, &y_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(scan_cfg, &st_shape, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(scan_cfg, GDN_WY_NS * GDN_WY_SCAN_NSG * 32, hv, batch));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(scan_cfg, GDN_WY_SCAN_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(scan_cfg, "Hk", hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(scan_cfg, "Hv", hv));

    const scan_ins = [_]mlx.mlx_array{ q, k, v, beta, m_arr, p_arr, g_cum, state_in, t_arr };
    const scan_in_vec = mlx.mlx_vector_array_new_data(&scan_ins, scan_ins.len);
    defer _ = mlx.mlx_vector_array_free(scan_in_vec);
    var scan_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(scan_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&scan_outs, scan_k, scan_in_vec, scan_cfg, s));
    if (mlx.mlx_vector_array_size(scan_outs) != 2) return error.MetalKernelBadOutputCount;

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    var st_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(st_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, scan_outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&st_out, scan_outs, 1));

    if (!wy_engaged_logged) {
        wy_engaged_logged = true;
        log.info("[gdn-wy-nax] engaged (S={d} B={d} Hk={d} Hv={d} C={d})\n", .{ seq_len, batch, hk, hv, GDN_WY_CHUNK });
    }
    return .{ .y = y_out, .state = st_out };
}

test "gdnWyNaxEligible gates on NAX and geometry" {
    try testing.expect(!gdnWyNaxEligible(8192, 1, 16, 32, 128, 128, .bfloat16, .float32, .bfloat16, false));
    try testing.expect(!gdnWyNaxEligible(512, 1, 16, 32, 128, 128, .bfloat16, .float32, .bfloat16, true));
    try testing.expect(!gdnWyNaxEligible(8192, 1, 16, 48, 128, 128, .bfloat16, .float32, .bfloat16, true));
    try testing.expect(gdnWyNaxEligible(1024, 1, 16, 32, 128, 128, .bfloat16, .float32, .bfloat16, true));
    try testing.expect(gdnWyNaxEligible(8192, 1, 16, 32, 128, 128, .bfloat16, .float32, .bfloat16, true));
    // Default-off opt-in lever: disabled when unset, enabled when MLX_SERVE_GDN_WY_NAX=1 on NAX.
    {
        const off_ov = env.override(.MLX_SERVE_GDN_WY_NAX, null);
        defer off_ov.restore();
        try testing.expect(!gdnWyNaxEnabled());
    }
    {
        const on_ov = env.override(.MLX_SERVE_GDN_WY_NAX, "1");
        defer on_ov.restore();
        try testing.expectEqual(naxAvailable(), gdnWyNaxEnabled());
    }
}

test "gdnWyNax matches gdn_pipelined across aligned, odd-tail, and non-zero state inputs" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!naxAvailable()) return error.SkipZigTest;
    const wy_ov = env.override(.MLX_SERVE_GDN_WY_NAX, "1");
    defer wy_ov.restore();
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6D4_0123);
    const rnd = prng.random();

    for ([_]c_int{ 1024, 1085 }) |t_len| {
        const hk: c_int = 16;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const dv: c_int = 128;
        const q = try attn256RandBf16(rnd, &[_]c_int{ 1, t_len, hk, dk }, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try attn256RandBf16(rnd, &[_]c_int{ 1, t_len, hk, dk }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try attn256RandBf16(rnd, &[_]c_int{ 1, t_len, hv, dv }, s);
        defer _ = mlx.mlx_array_free(v);
        // Scale q, k to unit-ish norm like Qwen4 GDN prework outputs.
        const q_sc = mlx.mlx_array_new_float(0.02);
        defer _ = mlx.mlx_array_free(q_sc);
        const k_sc = mlx.mlx_array_new_float(0.08);
        defer _ = mlx.mlx_array_free(k_sc);
        var qs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qs);
        var ks = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ks);
        try mlx.check(mlx.mlx_multiply(&qs, q, q_sc, s));
        try mlx.check(mlx.mlx_multiply(&ks, k, k_sc, s));
        var qs_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qs_bf);
        var ks_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ks_bf);
        try mlx.check(mlx.mlx_astype(&qs_bf, qs, .bfloat16, s));
        try mlx.check(mlx.mlx_astype(&ks_bf, ks, .bfloat16, s));

        const g_vals = try testing.allocator.alloc(f32, @intCast(t_len * hv));
        defer testing.allocator.free(g_vals);
        const b_vals = try testing.allocator.alloc(f32, @intCast(t_len * hv));
        defer testing.allocator.free(b_vals);
        for (g_vals, b_vals) |*gv, *bv| {
            gv.* = @exp(-rnd.float(f32) * 0.25);
            bv.* = 0.1 + rnd.float(f32) * 0.8;
        }
        const gb_shape = [_]c_int{ 1, t_len, hv };
        const g_arr = mlx.mlx_array_new_data(g_vals.ptr, &gb_shape, 3, .float32);
        defer _ = mlx.mlx_array_free(g_arr);
        const b_arr = mlx.mlx_array_new_data(b_vals.ptr, &gb_shape, 3, .float32);
        defer _ = mlx.mlx_array_free(b_arr);

        const st_vals = try testing.allocator.alloc(f32, @intCast(hv * dv * dk));
        defer testing.allocator.free(st_vals);
        for (st_vals) |*sv| sv.* = (rnd.float(f32) - 0.5) * 0.1;
        const st_shape = [_]c_int{ 1, hv, dv, dk };
        const st0 = mlx.mlx_array_new_data(st_vals.ptr, &st_shape, 4, .float32);
        defer _ = mlx.mlx_array_free(st0);

        const got = (try gdnWyNax(s, qs_bf, ks_bf, v, g_arr, b_arr, st0, hk, hv, dk, dv, 1, t_len, .bfloat16)) orelse return error.WyDeclined;
        defer _ = mlx.mlx_array_free(got.y);
        defer _ = mlx.mlx_array_free(got.state);

        // Reference: shipped gdn_pipelined kernel
        const t_sc = mlx.mlx_array_new_int(t_len);
        defer _ = mlx.mlx_array_free(t_sc);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const y_shape = [_]c_int{ 1, t_len, hv, dv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &st_shape, 4, .float32));
        try kernels.gdnSetGrid(cfg, .pipelined, dv, hv, 1);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "InT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OutT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Dk", dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Dv", dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Hk", hk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Hv", hv));
        const ref_ins = [_]mlx.mlx_array{ qs_bf, ks_bf, v, g_arr, b_arr, st0, t_sc };
        const ref_in_vec = mlx.mlx_vector_array_new_data(&ref_ins, ref_ins.len);
        defer _ = mlx.mlx_vector_array_free(ref_in_vec);
        var ref_outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ref_outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ref_outs, try kernels.gdnRouteKernel(.pipelined, 0, false), ref_in_vec, cfg, s));
        var ref_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_y);
        var ref_st = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_st);
        try mlx.check(mlx.mlx_vector_array_get(&ref_y, ref_outs, 0));
        try mlx.check(mlx.mlx_vector_array_get(&ref_st, ref_outs, 1));

        const dy = try attn256MaxDiff(got.y, ref_y, s);
        const ds = try attn256MaxDiff(got.state, ref_st, s);
        try testing.expect(dy <= 5e-3);
        try testing.expect(ds <= 5e-3);
    }
}
