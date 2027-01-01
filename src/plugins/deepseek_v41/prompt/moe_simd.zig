//! M3+ (`gen >= 15`, `!nax`) `simdgroup_matrix` sorted-gather MXFP4 MoE prompt kernels with
//! asynchronous Apple AMX (`moe_amx.zig`) hot-expert co-execution and redirected 2-source combine.

const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const fp4 = @import("../../../sdk/quant/fp4.zig");
const gather_nax = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
const hc_prefill = @import("../../../sdk/blocks/hc/hc_prefill.zig");
const moe_amx = @import("moe_amx.zig");

const A = mlx.mlx_array;

pub const unpack_fp4_header =
    \\static inline void mlxserve_unpack_fp4_x8(uint q, thread half2& v0, thread half2& v1, thread half2& v2, thread half2& v3) {
    \\  v0 = as_type<half2>(((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12)) * half2(16384.0h);
    \\  v1 = as_type<half2>(((q & 0x00700070u) << 5) | ((q & 0x00800080u) << 8)) * half2(16384.0h);
    \\  v2 = as_type<half2>(((q & 0x07000700u) << 1) | ((q & 0x08000800u) << 4)) * half2(16384.0h);
    \\  v3 = as_type<half2>(((q & 0x70007000u) >> 3) | (q & 0x80008000u)) * half2(16384.0h);
    \\}
    \\
;

pub const header = "#include <metal_simdgroup_matrix>\n" ++ unpack_fp4_header ++ fp4.SCALE_HEADER;
pub const gu_source = kernelSource("plugins/deepseek_v41/kernels/moe_prefill_gu_simd.metal");
pub const dn_source = kernelSource("plugins/deepseek_v41/kernels/moe_prefill_dn_simd.metal");
pub const combine_split_source = kernelSource("plugins/deepseek_v41/kernels/moe_combine_split_simd.metal");

pub const gu_ins = [_][*:0]const u8{ "x", "rmap", "w", "scales", "tiles", "tile_count", "params", "sigtab", "row_wt" };
pub const dn_ins = [_][*:0]const u8{ "x", "w", "scales", "tiles", "tile_count", "params" };
pub const combine_split_ins = [_][*:0]const u8{ "dn_gpu", "dn_tail", "inv", "redirect", "sh", "params" };

pub const Kernels = struct {
    gu: mlx.mlx_fast_metal_kernel,
    dn: mlx.mlx_fast_metal_kernel,
    combine_split: mlx.mlx_fast_metal_kernel,

    pub fn init() !Kernels {
        const gu = try d.buildKernel("dsv41_moe_prefill_gu_simd", &gu_ins, &.{"y"}, gu_source, header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(gu);
        const dn = try d.buildKernel("dsv41_moe_prefill_dn_simd", &dn_ins, &.{"y"}, dn_source, header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(dn);
        const cs = try d.buildKernel("dsv41_moe_combine_split_simd", &combine_split_ins, &.{"y"}, combine_split_source, "");
        return .{ .gu = gu, .dn = dn, .combine_split = cs };
    }

    pub fn deinit(self: Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.gu);
        _ = mlx.mlx_fast_metal_kernel_free(self.dn);
        _ = mlx.mlx_fast_metal_kernel_free(self.combine_split);
    }
};

pub const AsyncJob = struct {
    dn_gpu: A,
    out_arr: A,
    redirect_arr: A = .{ .ctx = null },
    x_ptr: ?[*]const u16 = null,
    split_pairs: usize,
    tail_pairs: usize,
    total_pairs: usize,
    amx_exps: u32 = 0,
    used_amx: bool,
};

pub fn available() bool {
    return !device.naxAvailable() and device.deviceGeneration().gen >= 15;
}

pub fn chooseBm(n_pairs: c_int, n_exp: c_int) c_int {
    return moe_amx.MoeAmx.chooseBmGpu(n_pairs, n_exp);
}

fn isRowContig1D(arr: A, d0: c_int) bool {
    const sh = mlx.getShape(arr);
    if (sh.len != 1 or sh[0] != d0) return false;
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    return st[0] == 1;
}

fn isRowContig2D(arr: A, d0: c_int, d1: c_int) bool {
    const sh = mlx.getShape(arr);
    if (sh.len != 2 or sh[0] != d0 or sh[1] != d1) return false;
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    return st[1] == 1 and st[0] == @as(usize, @intCast(d1));
}

fn isRowContig3D(arr: A, d0: c_int, d1: c_int, d2: c_int) bool {
    const sh = mlx.getShape(arr);
    if (sh.len != 3 or sh[0] != d0 or sh[1] != d1 or sh[2] != d2) return false;
    const st = mlx.arrayStridesIfAvailable(arr) orelse return false;
    return st[2] == 1 and st[1] == @as(usize, @intCast(d2)) and st[0] == @as(usize, @intCast(d1)) * @as(usize, @intCast(d2));
}

fn launchGpuWithTiles(
    sc: *d.Scope,
    kernels: Kernels,
    gu_w: A,
    gu_s: A,
    dn_w: A,
    dn_s: A,
    x3: A,
    rows: A,
    w_sub: A,
    tiles_buf: A,
    tcnt_buf: A,
    grid_tiles: c_int,
    n_sub: c_int,
    inter: c_int,
    k_in: c_int,
    n_out: c_int,
    l_tokens: c_int,
    bm: c_int,
    limit_int: c_int,
) !A {
    const sigtab = try hc_prefill.sigmoidTable(sc.s);
    const gu_params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ inter, k_in, l_tokens }, &[_]c_int{3}, 1, .int32));
    const gu_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(gu_cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(gu_cfg, &[_]c_int{ n_sub, 1, inter }, 3, .bfloat16));
    const gu_ncols = @divTrunc(inter + 31, 32);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(gu_cfg, gu_ncols * 128, grid_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(gu_cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(gu_cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(gu_cfg, "LIMIT", limit_int));

    const gu_iv = mlx.mlx_vector_array_new_data(&[_]A{ x3, rows, gu_w, gu_s, tiles_buf, tcnt_buf, gu_params, sigtab, w_sub }, 9);
    defer _ = mlx.mlx_vector_array_free(gu_iv);
    var gu_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&gu_ov, kernels.gu, gu_iv, gu_cfg, sc.s));
    var act = mlx.mlx_array_new();
    act = try sc.res(mlx.mlx_vector_array_get(&act, gu_ov, 0), &act);

    const dn_params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ n_out, inter }, &[_]c_int{2}, 1, .int32));
    const dn_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(dn_cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(dn_cfg, &[_]c_int{ n_sub, 1, n_out }, 3, .bfloat16));
    const dn_ncols = @divTrunc(n_out + 63, 64);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(dn_cfg, dn_ncols * 128, grid_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(dn_cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(dn_cfg, "BM", bm));

    const dn_iv = mlx.mlx_vector_array_new_data(&[_]A{ act, dn_w, dn_s, tiles_buf, tcnt_buf, dn_params }, 6);
    defer _ = mlx.mlx_vector_array_free(dn_iv);
    var dn_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&dn_ov, kernels.dn, dn_iv, dn_cfg, sc.s));
    var dn = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&dn, dn_ov, 0), &dn);
}

fn launchGpuRange(
    sc: *d.Scope,
    kernels: Kernels,
    gu_w: A,
    gu_s: A,
    dn_w: A,
    dn_s: A,
    x3: A,
    rows: A,
    sidx_sub: A,
    w_sub: A,
    n_sub: c_int,
    n_exp_sub: c_int,
    inter: c_int,
    k_in: c_int,
    n_out: c_int,
    l_tokens: c_int,
    bm: c_int,
    limit_int: c_int,
) !A {
    var tiles = try gather_nax.scanTiles(sidx_sub, n_sub, n_exp_sub, bm, sc.s);
    defer tiles.deinit();
    return launchGpuWithTiles(
        sc,
        kernels,
        gu_w,
        gu_s,
        dn_w,
        dn_s,
        x3,
        rows,
        w_sub,
        tiles.tiles,
        tiles.count,
        tiles.max_tiles,
        n_sub,
        inter,
        k_in,
        n_out,
        l_tokens,
        bm,
        limit_int,
    );
}

pub fn startAsync(
    sc: *d.Scope,
    kernels: Kernels,
    amx_opt: ?*moe_amx.MoeAmx,
    e: *const d.Experts,
    x3: A,
    rows: A,
    sidx: A,
    w_sorted: A,
    swiglu_limit: f32,
    bm_override: ?c_int,
) !?AsyncJob {
    const gu = e.gu orelse return null;
    if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32 or gu.s.ctx == null) return null;
    if (e.down.qp.mode != .mxfp4 or e.down.qp.bits != 4 or e.down.qp.group_size != 32 or e.down.s.ctx == null) return null;
    if (swiglu_limit < 0 or swiglu_limit != @floor(swiglu_limit)) return null;
    if (mlx.mlx_array_dtype(x3) != .bfloat16 or mlx.mlx_array_dtype(rows) != .uint32 or
        mlx.mlx_array_dtype(sidx) != .uint32 or mlx.mlx_array_dtype(w_sorted) != .float32) return null;

    const xs = mlx.getShape(x3);
    const gus = mlx.getShape(gu.w);
    const dns = mlx.getShape(e.down.w);
    if (xs.len != 3 or xs[1] != 1 or gus.len != 3 or dns.len != 3) return null;
    const l_tokens = xs[0];
    const k_in = xs[2];
    const n_exp = gus[0];
    const two_inter = gus[1];
    if (@rem(two_inter, 2) != 0) return null;
    const inter = @divExact(two_inter, 2);
    const n_out = dns[1];
    if (@rem(k_in, 32) != 0 or @rem(inter, 32) != 0 or @rem(n_out, 64) != 0) return null;
    if (gus[2] * 8 != k_in or dns[2] * 8 != inter or dns[0] != n_exp) return null;
    if (!isRowContig3D(gu.w, n_exp, two_inter, gus[2]) or
        !isRowContig3D(gu.s, n_exp, two_inter, @divExact(k_in, 32)) or
        !isRowContig3D(e.down.w, n_exp, n_out, dns[2]) or
        !isRowContig3D(e.down.s, n_exp, n_out, @divExact(inter, 32))) return null;

    const n_pairs = mlx.getShape(sidx)[0];
    if (n_pairs < 1536) return null;

    const x3_in = if (isRowContig3D(x3, l_tokens, 1, k_in)) x3 else blk: {
        var xc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&xc, x3, false, sc.s), &xc);
    };
    const rows_in = if (isRowContig1D(rows, n_pairs)) rows else blk: {
        var rc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&rc, rows, false, sc.s), &rc);
    };
    const sidx_in = if (isRowContig1D(sidx, n_pairs)) sidx else blk: {
        var sc_arr = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&sc_arr, sidx, false, sc.s), &sc_arr);
    };
    const w_in = if (isRowContig1D(w_sorted, n_pairs)) w_sorted else blk: {
        var wc = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&wc, w_sorted, false, sc.s), &wc);
    };

    const limit_int: c_int = @intFromFloat(swiglu_limit);
    const total_p: usize = @intCast(n_pairs);

    // Co-execute Hottest-Experts-First L2-tiled NEON+AMX workers alongside exact-tile BM=48/32 Metal GPU.
    if (amx_opt) |amx| if (@as(usize, @intCast(k_in)) <= moe_amx.MAX_K and
        @as(usize, @intCast(inter)) <= moe_amx.MAX_INTER and
        @as(usize, @intCast(n_out)) == amx.n_out_alloc)
    {
        try d.evalAll(&.{ x3_in, rows_in, sidx_in, w_in });
        const total_e: u32 = @intCast(n_exp);
        const sidx_ptr = mlx.mlx_array_data_uint32(sidx_in).?;
        const x_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(x3_in).?);
        const slot = amx.nextSlot();
        const want_amx = (bm_override == null and n_pairs >= n_exp * 24 and n_exp >= 8);
        const plan = amx.planHotSplitAndTiles(slot, sidx_ptr, total_p, total_e, want_amx, bm_override);

        if (plan.ok_tiles) {
            const cap_76 = total_p - (total_p * 24) / 100;
            const gpu_alloc_rows: c_int = if (plan.amx_pairs > 0 and plan.gpu_pairs <= cap_76)
                @intCast(@max(@as(usize, 1), cap_76))
            else
                n_pairs;
            const dn_gpu = try launchGpuWithTiles(
                sc,
                kernels,
                gu.w,
                gu.s,
                e.down.w,
                e.down.s,
                x3_in,
                rows_in,
                w_in,
                amx.tiles_arr[slot],
                amx.tcnt_arr[slot],
                plan.n_tiles,
                gpu_alloc_rows,
                inter,
                k_in,
                n_out,
                l_tokens,
                plan.bm_gpu,
                limit_int,
            );
            const ev = mlx.mlx_vector_array_new_data(&[_]A{dn_gpu}, 1);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_async_eval(ev));

            if (plan.amx_pairs > 0 and plan.n_items > 0) {
                const out_arr = amx.dn_tail_arr[slot];
                const started = amx.startPreparedTail(plan.n_items, .{
                    .x_ptr = x_ptr,
                    .rows_ptr = mlx.mlx_array_data_uint32(rows_in).?,
                    .wt_ptr = mlx.mlx_array_data_float32(w_in).?,
                    .gu_w = @ptrCast(mlx.mlx_array_data_uint32(gu.w).?),
                    .gu_s = mlx.mlx_array_data_uint8(gu.s).?,
                    .dn_w = @ptrCast(mlx.mlx_array_data_uint32(e.down.w).?),
                    .dn_s = mlx.mlx_array_data_uint8(e.down.s).?,
                    .out_ptr = @ptrCast(@constCast(mlx.mlx_array_data_bfloat16(out_arr).?)),
                    .k_in = @intCast(k_in),
                    .inter = @intCast(inter),
                    .n_out = @intCast(n_out),
                    .limit = swiglu_limit,
                });
                if (started) {
                    return .{
                        .dn_gpu = dn_gpu,
                        .out_arr = out_arr,
                        .redirect_arr = amx.redirect_arr[slot],
                        .x_ptr = x_ptr,
                        .split_pairs = total_p - plan.amx_pairs,
                        .tail_pairs = plan.amx_pairs,
                        .total_pairs = total_p,
                        .amx_exps = plan.amx_exps,
                        .used_amx = true,
                    };
                }
            } else {
                return .{
                    .dn_gpu = dn_gpu,
                    .out_arr = .{ .ctx = null },
                    .redirect_arr = .{ .ctx = null },
                    .x_ptr = x_ptr,
                    .split_pairs = total_p,
                    .tail_pairs = 0,
                    .total_pairs = total_p,
                    .amx_exps = 0,
                    .used_amx = false,
                };
            }
        }
    };

    try d.evalAll(&.{x3_in});
    const x_ptr_fallback: ?[*]const u16 = if (mlx.mlx_array_data_bfloat16(x3_in)) |p| @ptrCast(p) else null;
    const bm: c_int = bm_override orelse chooseBm(n_pairs, n_exp);
    const dn_all = try launchGpuRange(
        sc,
        kernels,
        gu.w,
        gu.s,
        e.down.w,
        e.down.s,
        x3_in,
        rows_in,
        sidx_in,
        w_in,
        n_pairs,
        n_exp,
        inter,
        k_in,
        n_out,
        l_tokens,
        bm,
        limit_int,
    );
    const ev_all = mlx.mlx_vector_array_new_data(&[_]A{dn_all}, 1);
    defer _ = mlx.mlx_vector_array_free(ev_all);
    try mlx.check(mlx.mlx_async_eval(ev_all));
    return .{
        .dn_gpu = dn_all,
        .out_arr = .{ .ctx = null },
        .redirect_arr = .{ .ctx = null },
        .x_ptr = x_ptr_fallback,
        .split_pairs = total_p,
        .tail_pairs = 0,
        .total_pairs = total_p,
        .amx_exps = 0,
        .used_amx = false,
    };
}

pub fn waitAsync(amx_opt: ?*moe_amx.MoeAmx, job: AsyncJob) !void {
    if (job.used_amx) try amx_opt.?.waitTail();
}

pub fn combineSplit(
    sc: *d.Scope,
    kernels: Kernels,
    job: AsyncJob,
    inv: A,
    sh: A,
    rows: c_int,
    d_cols: c_int,
    k_top: c_int,
) !?A {
    if (@rem(d_cols, 4) != 0 or rows <= 0 or k_top <= 0) return null;
    if (mlx.mlx_array_dtype(sh) != .bfloat16) return null;
    const inv_dt = mlx.mlx_array_dtype(inv);
    if (inv_dt != .uint32 and inv_dt != .int32) return null;
    const sh_s = mlx.getShape(sh);
    const inv_s = mlx.getShape(inv);
    if (sh_s.len != 2 or sh_s[0] != rows or sh_s[1] != d_cols) return null;
    if (inv_s.len != 1 or inv_s[0] != rows * k_top) return null;
    const sh_in = if (isRowContig2D(sh, rows, d_cols)) sh else blk: {
        var sc_sh = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&sc_sh, sh, false, sc.s), &sc_sh);
    };
    const inv_in = if (isRowContig1D(inv, rows * k_top)) inv else blk: {
        var sc_inv = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&sc_inv, inv, false, sc.s), &sc_inv);
    };

    const use_redir: c_int = if (job.used_amx and job.redirect_arr.ctx != null) 1 else 0;
    const dn_tail = if (use_redir != 0) job.out_arr else job.dn_gpu;
    const redir = if (use_redir != 0) job.redirect_arr else inv_in;
    const params = try sc.keep(mlx.mlx_array_new_data(&[_]c_int{ rows, use_redir, d_cols, k_top }, &[_]c_int{4}, 1, .int32));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, d_cols }, 2, .bfloat16));
    const n_vec = rows * @divExact(d_cols, 4);
    const grid_x = @divTrunc(n_vec + 255, 256) * 256;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const iv = mlx.mlx_vector_array_new_data(&[_]A{ job.dn_gpu, dn_tail, inv_in, redir, sh_in, params }, 6);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernels.combine_split, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}

pub fn finishAsync(sc: *d.Scope, amx_opt: ?*moe_amx.MoeAmx, job: AsyncJob) !A {
    try waitAsync(amx_opt, job);
    if (job.used_amx and job.redirect_arr.ctx != null) {
        const r_sub = try sc.slice(job.redirect_arr, 0, 0, job.total_pairs);
        const hi_c = try sc.keep(mlx.mlx_array_new_data(&[_]u32{0x80000000}, &[_]c_int{1}, 1, .uint32));
        const lo_c = try sc.keep(mlx.mlx_array_new_data(&[_]u32{0x7FFFFFFF}, &[_]c_int{1}, 1, .uint32));
        const z_c = try sc.keep(mlx.mlx_array_new_data(&[_]u32{0}, &[_]c_int{1}, 1, .uint32));
        var is_tail = mlx.mlx_array_new();
        is_tail = try sc.res(mlx.mlx_greater_equal(&is_tail, r_sub, hi_c, sc.s), &is_tail);
        var raw_idx = mlx.mlx_array_new();
        raw_idx = try sc.res(mlx.mlx_bitwise_and(&raw_idx, r_sub, lo_c, sc.s), &raw_idx);
        var safe_tail_idx = mlx.mlx_array_new();
        safe_tail_idx = try sc.res(mlx.mlx_where(&safe_tail_idx, is_tail, raw_idx, z_c, sc.s), &safe_tail_idx);
        var tail_g = mlx.mlx_array_new();
        tail_g = try sc.res(mlx.mlx_take_axis(&tail_g, job.out_arr, safe_tail_idx, 0, sc.s), &tail_g);
        var safe_gpu_idx = mlx.mlx_array_new();
        safe_gpu_idx = try sc.res(mlx.mlx_where(&safe_gpu_idx, is_tail, z_c, raw_idx, sc.s), &safe_gpu_idx);
        var gpu_g = mlx.mlx_array_new();
        gpu_g = try sc.res(mlx.mlx_take_axis(&gpu_g, job.dn_gpu, safe_gpu_idx, 0, sc.s), &gpu_g);
        var mask3 = mlx.mlx_array_new();
        const msh = [_]c_int{ @intCast(job.total_pairs), 1, 1 };
        mask3 = try sc.res(mlx.mlx_reshape(&mask3, is_tail, &msh, 3, sc.s), &mask3);
        var merged = mlx.mlx_array_new();
        return try sc.res(mlx.mlx_where(&merged, mask3, tail_g, gpu_g, sc.s), &merged);
    }
    if (mlx.getShape(job.dn_gpu)[0] != @as(c_int, @intCast(job.total_pairs))) {
        return try sc.slice(job.dn_gpu, 0, 0, job.total_pairs);
    }
    return job.dn_gpu;
}

pub fn runWithBm(
    sc: *d.Scope,
    kernels: Kernels,
    amx_opt: ?*moe_amx.MoeAmx,
    e: *const d.Experts,
    x3: A,
    rows: A,
    sidx: A,
    w_sorted: A,
    swiglu_limit: f32,
    bm_override: ?c_int,
) !?A {
    const job = (try startAsync(sc, kernels, amx_opt, e, x3, rows, sidx, w_sorted, swiglu_limit, bm_override)) orelse return null;
    return try finishAsync(sc, amx_opt, job);
}

// ── kernel contract ──

const kcontract = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const cx = @import("../contract.zig");

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn depthK(s: Shape) usize {
    return s.k;
}

fn depthK1(s: Shape) usize {
    return s.k + 1;
}

const gu_l = metal.Launch{
    .name = "dsv41_moe_prefill_gu_simd",
    .inputs = &gu_ins,
    .outputs = &.{"y"},
    .source = gu_source,
    .header = header,
    .tg_bytes = (64 + 64) * 40 * 2,
    .offline = false,
    .min_gen = 15,
};

const dn_l = metal.Launch{
    .name = "dsv41_moe_prefill_dn_simd",
    .inputs = &dn_ins,
    .outputs = &.{"y"},
    .source = dn_source,
    .header = header,
    .tg_bytes = (64 + 64) * 40 * 2,
    .offline = false,
    .min_gen = 15,
};

const combine_split_l = metal.Launch{
    .name = "dsv41_moe_combine_split_simd",
    .inputs = &combine_split_ins,
    .outputs = &.{"y"},
    .source = combine_split_source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

fn intCode(c: u32) u32 {
    return switch (c) {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 6,
        else => 7,
    };
}

const Fp4 = struct {
    w: []f64,
    s: []f64,
    k: usize,

    fn add(c: anytype, lead: []const usize, K: usize) !Fp4 {
        var wd: [3]usize = undefined;
        @memcpy(wd[0..lead.len], lead);
        var sd = wd;
        wd[lead.len] = K / 8;
        sd[lead.len] = K / 32;
        return .{ .w = try c.add(.uint32, wd[0 .. lead.len + 1]), .s = try c.add(.uint8, sd[0 .. lead.len + 1]), .k = K };
    }

    fn rows(self: Fp4) usize {
        return self.s.len / (self.k / 32);
    }

    fn pack(self: Fp4, row: usize, codes: []const u32) void {
        for (0..self.k / 8) |j| {
            var word: u32 = 0;
            for (0..8) |b| word |= codes[8 * j + b] << @intCast(4 * b);
            self.w[row * (self.k / 8) + j] = @floatFromInt(word);
        }
    }

    fn weight(self: Fp4, row: usize, i: usize) f64 {
        const word: u32 = @intFromFloat(self.w[row * (self.k / 8) + i / 8]);
        const c = (word >> @intCast(4 * (i % 8))) & 15;
        const v = e2m1[c & 7];
        return cx.bf((if (c & 8 != 0) -v else v) * std.math.pow(f64, 2, self.s[row * (self.k / 32) + i / 32] - 127));
    }

    fn random(self: Fp4, rng: std.Random, nonzero: bool, scratch: std.mem.Allocator) !void {
        const codes = try scratch.alloc(u32, self.k);
        defer scratch.free(codes);
        for (0..self.rows()) |r| {
            for (codes) |*c| {
                if (nonzero) {
                    const mag = 1 + rng.uintLessThan(u32, 7);
                    c.* = mag | (rng.uintLessThan(u32, 2) << 3);
                } else {
                    c.* = rng.uintLessThan(u32, 16);
                }
            }
            self.pack(r, codes);
        }
        for (self.s) |*e| e.* = @floatFromInt(119 + rng.uintLessThan(u32, 5));
    }

    fn mirrored(self: Fp4, rng: std.Random, perm: []const usize, scratch: std.mem.Allocator) !void {
        const codes = try scratch.alloc(u32, self.k);
        defer scratch.free(codes);
        const h = self.k / 2;
        const mags = [_]u32{ 1, 2, 3, 4, 6 };
        for (0..self.rows()) |r| {
            for (0..h) |i| {
                const c = if (i < 8) intCode(1) else intCode(mags[rng.uintLessThan(usize, mags.len)]);
                codes[i] = c;
                codes[h + perm[i]] = c | 8;
            }
            self.pack(r, codes);
        }
        @memset(self.s, 127);
    }

    fn dot(self: Fp4, r: usize, x: []const f64, sum: Sum, t: []f64) [2]f64 {
        var mag: f64 = 0;
        for (0..self.k) |i| {
            const term = x[i] * self.weight(r, i);
            t[i] = term;
            mag += @abs(term);
        }
        return .{ sum.of(t[0..self.k]), mag };
    }
};

fn mirrorRow(rng: std.Random, x: []f64, perm: []const usize) void {
    const h = x.len / 2;
    for (0..h) |i| {
        x[i] = @floatFromInt(rng.intRangeAtMost(i32, 1, 64));
        x[h + perm[i]] = x[i] + @as(f64, if (i < 8) 1 else 0);
    }
}

fn raggedIds(ids: []f64, ne: usize) void {
    var pos: usize = 0;
    for (0..ne) |e| {
        const w: usize = if (e % 4 == 2) 0 else if (e % 3 == 0) 3 else 1;
        const take = @min((ids.len * w) / (ne * 2), ids.len - pos);
        for (0..take) |_| {
            ids[pos] = @floatFromInt(e);
            pos += 1;
        }
    }
    while (pos < ids.len) : (pos += 1) ids[pos] = @floatFromInt(ne - 1);
}

fn maxTiles(rows: usize, ne: usize, bm: usize) usize {
    return (rows + bm - 1) / bm + @min(ne, rows);
}

fn hostTiles(ids: []const f64, ne: usize, bm: usize, mt: usize, tiles: []u32) u32 {
    @memset(tiles, 0);
    var t: usize = 0;
    for (0..ne) |e| {
        var start: usize = 0;
        var end: usize = 0;
        for (ids, 0..) |v, i| if (@as(usize, @intFromFloat(v)) == e) {
            if (end == 0) start = i;
            end = i + 1;
        };
        const cnt = end - start;
        for (0..(cnt + bm - 1) / bm) |j| {
            if (t < mt) {
                const r = start + j * bm;
                tiles[4 * t ..][0..4].* = .{ @intCast(r), @intCast(e), @intCast(@min(bm, start + cnt - r)), 0 };
            }
            t += 1;
        }
    }
    return @intCast(@min(t, mt));
}

const MoePrefillGuSimd = struct {
    pub const Params = struct { bm: usize = 48, limit: usize = 7, ne: usize = 8, topk: usize = 4 };

    fn routed(p: Params, s: Shape) usize {
        return p.topk * s.rows;
    }

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n < 32 or s.k < 32 or s.n % 32 != 0 or s.k % 32 != 0) return null;
        const m = routed(p, s);
        const mt = maxTiles(m, p.ne, p.bm);
        const ncols = (s.n + 31) / 32;
        var g = metal.Geometry{ .grid = .{ ci(ncols * 128), ci(mt), 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ ci(m), 1, ci(s.n) }, .bfloat16);
        g.int("BM", p.bm);
        g.int("LIMIT", p.limit);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const L = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const M = routed(p, k.shape);
        const mt = maxTiles(M, p.ne, p.bm);
        const a = k.scratch();

        const x = try k.add(.bfloat16, &.{ L, 1, K });
        const rmap = try k.add(.uint32, &.{M});
        const bank = try Fp4.add(k, &.{ p.ne, 2 * N }, K);
        const tiles_f = try k.add(.uint32, &.{4 * mt});
        const tcnt_f = try k.add(.uint32, &.{1});
        const params = try k.add(.int32, &.{3});
        const sigtab = try k.add(.bfloat16, &.{65536});
        const row_wt = try k.add(.float32, &.{M});

        for (rmap, 0..) |*r, i| r.* = @floatFromInt(i % L);
        const ids = try a.alloc(f64, M);
        defer a.free(ids);
        raggedIds(ids, p.ne);
        const tiles_u = try a.alloc(u32, 4 * mt);
        defer a.free(tiles_u);
        const tc = hostTiles(ids, p.ne, p.bm, mt, tiles_u);
        for (tiles_f, tiles_u) |*dst, src| dst.* = @floatFromInt(src);
        tcnt_f[0] = @floatFromInt(tc);
        params[0] = @floatFromInt(N);
        params[1] = @floatFromInt(K);
        params[2] = @floatFromInt(L);

        const tab = try kcontract.host.read(a, try hc_prefill.sigmoidTable(k.rig.stream()), k.rig.stream());
        defer a.free(tab);
        @memcpy(sigtab, tab);

        const perm = try a.alloc(usize, K / 2);
        defer a.free(perm);
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, x, -1.5, 1.5);
                kit.uniform(rng, row_wt, 0.05, 0.5);
                try bank.random(rng, f == .nonfinite, a);
                if (f == .nonfinite) kit.plantRows(x, L, K);
            },
            .stress => {
                cx.mirroredX(rng, x[0..K], perm);
                for (1..L) |r| mirrorRow(rng, x[r * K ..][0..K], perm);
                try bank.mirrored(rng, perm, a);
                @memset(row_wt, 0.5);
            },
        }
    }

    pub fn count(p: Params, s: Shape) usize {
        return routed(p, s) * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const p = k.p;
        const N = k.shape.n;
        const K = k.shape.k;
        const M = routed(p, k.shape);
        const a = k.scratch();
        const bank: Fp4 = .{ .w = k.in(2), .s = k.in(3), .k = K };
        const pair_exp = try a.alloc(usize, M);
        defer a.free(pair_exp);
        @memset(pair_exp, 0);
        const tc: usize = @intFromFloat(k.in(5)[0]);
        for (0..tc) |ti| {
            const rs: usize = @intFromFloat(k.in(4)[4 * ti + 0]);
            const exp: usize = @intFromFloat(k.in(4)[4 * ti + 1]);
            const tr: usize = @intFromFloat(k.in(4)[4 * ti + 2]);
            for (rs..rs + tr) |r| pair_exp[r] = exp;
        }
        const t = try a.alloc(f64, K);
        defer a.free(t);
        const lim: f64 = @floatFromInt(p.limit);
        const flip = 0x1p-7 / spec.gamma(@floatFromInt(K), cx.u);
        for (0..M) |r| {
            const tok: usize = @intFromFloat(k.in(1)[r]);
            const xr = k.in(0)[tok * K ..][0..K];
            const exp = pair_exp[r];
            const wt = k.in(8)[r];
            for (0..N) |c| {
                const g = bank.dot(exp * 2 * N + c, xr, sum, t);
                const up = bank.dot(exp * 2 * N + N + c, xr, sum, t);
                var gv = cx.bf(g[0]);
                var uv = cx.bf(up[0]);
                if (p.limit > 0 and !std.math.isNan(gv)) gv = @min(gv, lim);
                if (p.limit > 0 and !std.math.isNan(uv)) uv = std.math.clamp(uv, -lim, lim);
                const sig = k.in(7)[spec.toBf16(@floatCast(gv))];
                const act = cx.bf(gv * sig);
                const prod = cx.bf(act * uv);
                const o = r * N + c;
                out[o] = prod * wt;
                const sig_f = if (std.math.isNan(gv)) 0 else 1.0 / (1.0 + @exp(-gv));
                const gv_fin = if (std.math.isFinite(gv)) gv else 0.0;
                const slope_g = @abs(sig_f * (1.0 + gv_fin * (1.0 - sig_f)) * uv * wt);
                mag[o] = (g[1] + @abs(g[0]) * flip) * slope_g * 2 + (up[1] + @abs(up[0]) * flip) * @abs(act * wt) * 2;
            }
        }
    }
};

const MoePrefillDnSimd = struct {
    pub const Params = struct { bm: usize = 48, ne: usize = 8 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n < 64 or s.k < 32 or s.n % 64 != 0 or s.k % 32 != 0) return null;
        const mt = maxTiles(s.rows, p.ne, p.bm);
        const ncols = (s.n + 63) / 64;
        var g = metal.Geometry{ .grid = .{ ci(ncols * 128), ci(mt), 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ ci(s.rows), 1, ci(s.n) }, .bfloat16);
        g.int("BM", p.bm);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const M = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const mt = maxTiles(M, p.ne, p.bm);
        const a = k.scratch();

        const x = try k.add(.bfloat16, &.{ M, 1, K });
        const bank = try Fp4.add(k, &.{ p.ne, N }, K);
        const tiles_f = try k.add(.uint32, &.{4 * mt});
        const tcnt_f = try k.add(.uint32, &.{1});
        const params = try k.add(.int32, &.{2});

        const ids = try a.alloc(f64, M);
        defer a.free(ids);
        raggedIds(ids, p.ne);
        const tiles_u = try a.alloc(u32, 4 * mt);
        defer a.free(tiles_u);
        const tc = hostTiles(ids, p.ne, p.bm, mt, tiles_u);
        for (tiles_f, tiles_u) |*dst, src| dst.* = @floatFromInt(src);
        tcnt_f[0] = @floatFromInt(tc);
        params[0] = @floatFromInt(N);
        params[1] = @floatFromInt(K);

        const perm = try a.alloc(usize, K / 2);
        defer a.free(perm);
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, x, -1.5, 1.5);
                try bank.random(rng, f == .nonfinite, a);
                if (f == .nonfinite) kit.plantRows(x, M, K);
            },
            .stress => {
                cx.mirroredX(rng, x[0..K], perm);
                for (1..M) |r| mirrorRow(rng, x[r * K ..][0..K], perm);
                try bank.mirrored(rng, perm, a);
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const M = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const a = k.scratch();
        const bank: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = K };
        const pair_exp = try a.alloc(usize, M);
        defer a.free(pair_exp);
        @memset(pair_exp, 0);
        const tc: usize = @intFromFloat(k.in(4)[0]);
        for (0..tc) |ti| {
            const rs: usize = @intFromFloat(k.in(3)[4 * ti + 0]);
            const exp: usize = @intFromFloat(k.in(3)[4 * ti + 1]);
            const tr: usize = @intFromFloat(k.in(3)[4 * ti + 2]);
            for (rs..rs + tr) |r| pair_exp[r] = exp;
        }
        const t = try a.alloc(f64, K);
        defer a.free(t);
        for (0..M) |r| {
            const xr = k.in(0)[r * K ..][0..K];
            const exp = pair_exp[r];
            for (0..N) |c| {
                const dv = bank.dot(exp * N + c, xr, sum, t);
                out[r * N + c] = dv[0];
                mag[r * N + c] = dv[1];
            }
        }
    }
};

const MoeCombineSplitSimd = struct {
    pub const Params = struct { k: usize = 6, redir: bool = true };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n % 4 != 0 or s.k != p.k) return null;
        const n_vec = s.rows * (s.n / 4);
        const grid_x = ((n_vec + 255) / 256) * 256;
        var g = metal.Geometry{ .grid = .{ ci(grid_x), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(s.rows), ci(s.n) }, .bfloat16);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const L = k.shape.rows;
        const D = k.shape.n;
        const K = k.p.k;
        const P = L * K;
        const n_tail: usize = if (k.p.redir and P >= 2) @max(@as(usize, 1), P / 3) else 0;
        const n_gpu: usize = P - n_tail;

        const dn_gpu = try k.add(.bfloat16, &.{ @max(n_gpu, 1), D });
        const dn_tail = try k.add(.bfloat16, &.{ @max(n_tail, 1), D });
        const inv = try k.add(.uint32, &.{P});
        const redirect = try k.add(.uint32, &.{P});
        const sh = try k.add(.bfloat16, &.{ L, D });
        const params = try k.add(.int32, &.{4});

        kit.uniform(rng, dn_gpu, -2, 2);
        kit.uniform(rng, dn_tail, -2, 2);
        kit.uniform(rng, sh, -2, 2);

        for (inv, 0..) |*v, i| v.* = @floatFromInt(i);
        rng.shuffle(f64, inv);

        if (k.p.redir and n_tail > 0) {
            var gi: usize = 0;
            var ti: usize = 0;
            for (0..P) |i| {
                if ((i % 3 == 1 and ti < n_tail) or gi >= n_gpu) {
                    redirect[i] = @floatFromInt(@as(u32, 0x8000_0000) | @as(u32, @intCast(ti)));
                    ti += 1;
                } else {
                    redirect[i] = @floatFromInt(@as(u32, @intCast(gi)));
                    gi += 1;
                }
            }
        } else {
            @memcpy(redirect, inv);
        }

        params[0] = @floatFromInt(L);
        params[1] = if (k.p.redir and n_tail > 0) 1 else 0;
        params[2] = @floatFromInt(D);
        params[3] = @floatFromInt(K);

        const putSlot = struct {
            fn set(use_r: bool, gpu_b: []f64, tail_b: []f64, inv_b: []const f64, red_b: []const f64, cols: usize, pair: usize, col: usize, val: f64) void {
                const p_idx: usize = @intFromFloat(inv_b[pair]);
                if (use_r) {
                    const r: u32 = @intFromFloat(red_b[p_idx]);
                    if ((r & 0x8000_0000) != 0) {
                        tail_b[@as(usize, r & 0x7fff_ffff) * cols + col] = val;
                    } else {
                        gpu_b[@as(usize, r) * cols + col] = val;
                    }
                } else {
                    gpu_b[p_idx * cols + col] = val;
                }
            }
        }.set;

        const use_r = k.p.redir and n_tail > 0;
        switch (f) {
            .random => {},
            .nonfinite => {
                const put = [_][3]f64{ .{ 0, 0, kit.nan }, .{ 1, 1, kit.inf }, .{ 2, 0, -kit.inf }, .{ 3, 0, kit.inf } };
                for (put) |q| {
                    const l: usize = @intFromFloat(q[0]);
                    if (l >= L) continue;
                    putSlot(use_r, dn_gpu, dn_tail, inv, redirect, D, l * K + @as(usize, @intFromFloat(q[1])), l % D, q[2]);
                }
                if (L > 3) putSlot(use_r, dn_gpu, dn_tail, inv, redirect, D, 3 * K + 1, 3 % D, -kit.inf);
            },
            .stress => {
                const B = 0x1p16;
                for (0..L) |l| for (0..D) |c| {
                    const seq = [_]f64{ B, @floatFromInt(rng.intRangeAtMost(i32, 1, 8)), -B, @floatFromInt(rng.intRangeAtMost(i32, 1, 8)), B, -B };
                    for (0..K) |j| {
                        putSlot(use_r, dn_gpu, dn_tail, inv, redirect, D, l * K + j, c, if (j < seq.len) seq[j] else 0);
                    }
                    sh[l * D + c] = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                };
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const L = k.shape.rows;
        const D = k.shape.n;
        const K = k.p.k;
        const use_redir = k.in(5)[1] != 0;
        var terms: [16]f64 = undefined;
        for (0..L) |l| for (0..D) |c| {
            var m: f64 = 0;
            for (0..K) |j| {
                const p_idx: usize = @intFromFloat(k.in(2)[l * K + j]);
                const v = if (use_redir) blk: {
                    const r: u32 = @intFromFloat(k.in(3)[p_idx]);
                    break :blk if ((r & 0x8000_0000) != 0)
                        k.in(1)[@as(usize, r & 0x7fff_ffff) * D + c]
                    else
                        k.in(0)[@as(usize, r) * D + c];
                } else k.in(0)[p_idx * D + c];
                terms[j] = v;
                m += @abs(v);
            }
            const sv = k.in(4)[l * D + c];
            terms[K] = sv;
            m += @abs(sv);
            out[l * D + c] = sum.of(terms[0 .. K + 1]);
            mag[l * D + c] = m;
        };
    }
};

pub fn register(set: *kcontract.Set) !void {
    try kit.add(set, MoePrefillGuSimd, &gu_l, .{}, .{
        .name = "dsv41 moe_prefill_gu_simd (M3+ simdgroup_matrix mxfp4 gate+up+SwiGLU, BM=48)",
        .accum = .f32,
        .depth = depthK,
        .ops = 8,
        .mids = 2,
        .out = .bf16,
        .tiles = .{ .{ .size = 12 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 16, .n = 64, .k = 2048 }, .{ .rows = 25, .n = 96, .k = 256 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, MoePrefillDnSimd, &dn_l, .{}, .{
        .name = "dsv41 moe_prefill_dn_simd (M3+ simdgroup_matrix mxfp4 down, BM=48)",
        .accum = .f32,
        .depth = depthK,
        .out = .bf16,
        .tiles = .{ .{ .size = 48 }, .{ .size = 64, .step = 64, .min = 64 }, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 64, .n = 128, .k = 1152 }, .{ .rows = 97, .n = 64, .k = 256 } },
    });
    inline for (.{ false, true }) |redir| try kit.add(set, MoeCombineSplitSimd, &combine_split_l, .{ .redir = redir }, .{
        .name = if (redir) "dsv41 moe_combine_split_simd (vectorized combine + shared, redirected)" else "dsv41 moe_combine_split_simd (vectorized combine + shared, direct)",
        .accum = .f32,
        .depth = depthK1,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 64, .step = 4, .min = 4 }, .{} },
        .served = &.{ .{ .rows = 17, .n = 256, .k = 6 }, .{ .rows = 64, .n = 128, .k = 6 } },
    });
}

// ── tests ──

const testing = std.testing;

test "kernel contract dsv41 moe_simd: registered launches pass gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kcontract.Set.init(testing.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kcontract.gates.Tally = .{};
    try kcontract.gates.runAll(testing.allocator, set.kernels.items, 0xc0de, &tally);
    try testing.expectEqual(@as(usize, 0), tally.problems());
}

test "kernel contract dsv41 moe_simd: declared launches match shipped wrappers byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (device.deviceGeneration().gen < 15) return error.SkipZigTest;
    const a = testing.allocator;
    const kern = try Kernels.init();
    defer kern.deinit();

    inline for (.{ false, true }) |redir| {
        var c = kit.Case(MoeCombineSplitSimd).init(a, &combine_split_l, .{ .redir = redir });
        defer c.deinit();
        try testing.expect(try c.prepare(.{ .rows = 17, .n = 128, .k = 6 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        var sc = d.Scope.init(a, c.rig.stream());
        defer sc.deinit();
        const job: AsyncJob = .{
            .dn_gpu = c.args[0],
            .out_arr = if (redir) c.args[1] else .{ .ctx = null },
            .redirect_arr = if (redir) c.args[3] else .{ .ctx = null },
            .split_pairs = 0,
            .tail_pairs = 0,
            .total_pairs = 17 * 6,
            .used_amx = redir,
        };
        if (!redir) {
            // In direct mode combineSplit binds dn_tail = job.dn_gpu and redirect = inv, matching those args in c.
            try c.rig.launch(&combine_split_l, MoeCombineSplitSimd.geometry(.{ .redir = false }, .{ .rows = 17, .n = 128, .k = 6 }).?, &.{ c.args[0], c.args[0], c.args[2], c.args[2], c.args[4], c.args[5] });
            @memcpy(mine, c.rig.outputBytes());
        }
        const theirs = (try combineSplit(&sc, kern, job, c.args[2], c.args[4], 17, 128, 6)) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
    }

    // Chained scanTiles -> gu_l -> dn_l matches runWithBm(..., null, ..., 7.0, 48) byte for byte at n_pairs >= 2048.
    {
        const n_tok = 384;
        const n_pairs = n_tok * 6;
        var gu_c = kit.Case(MoePrefillGuSimd).init(a, &gu_l, .{ .bm = 48, .limit = 7, .ne = 8, .topk = 6 });
        defer gu_c.deinit();
        try testing.expect(try gu_c.prepare(.{ .rows = n_tok, .n = 64, .k = 128 }, .random, 19));
        var dn_c = kit.Case(MoePrefillDnSimd).init(a, &dn_l, .{ .bm = 48, .ne = 8 });
        defer dn_c.deinit();
        try testing.expect(try dn_c.prepare(.{ .rows = n_pairs, .n = 128, .k = 64 }, .random, 23));

        const ids_f = try a.alloc(f64, n_pairs);
        defer a.free(ids_f);
        raggedIds(ids_f, 8);
        const sidx = try gu_c.rig.input(.uint32, &.{n_pairs}, ids_f);
        var tiles = try gather_nax.scanTiles(sidx, n_pairs, 8, 48, gu_c.rig.stream());
        defer tiles.deinit();

        const gu_geo = MoePrefillGuSimd.geometry(.{ .bm = 48, .limit = 7, .ne = 8, .topk = 6 }, .{ .rows = n_tok, .n = 64, .k = 128 }).?;
        try gu_c.rig.launch(&gu_l, gu_geo, &.{ gu_c.args[0], gu_c.args[1], gu_c.args[2], gu_c.args[3], tiles.tiles, tiles.count, gu_c.args[6], gu_c.args[7], gu_c.args[8] });
        var act_mid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(act_mid);
        try mlx.check(mlx.mlx_array_set(&act_mid, gu_c.rig.output(0)));

        const dn_geo = MoePrefillDnSimd.geometry(.{ .bm = 48, .ne = 8 }, .{ .rows = n_pairs, .n = 128, .k = 64 }).?;
        try dn_c.rig.launch(&dn_l, dn_geo, &.{ act_mid, dn_c.args[1], dn_c.args[2], tiles.tiles, tiles.count, dn_c.args[5] });
        const mine = try a.dupe(u8, dn_c.rig.outputBytes());
        defer a.free(mine);

        var sc = d.Scope.init(a, dn_c.rig.stream());
        defer sc.deinit();
        const none: A = .{ .ctx = null };
        const exp: d.Experts = .{
            .gate = .{ .w = none },
            .up = .{ .w = none },
            .gu = .{ .w = gu_c.args[2], .s = gu_c.args[3], .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } },
            .down = .{ .w = dn_c.args[1], .s = dn_c.args[2], .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } },
        };
        const theirs = (try runWithBm(&sc, kern, null, &exp, gu_c.args[0], gu_c.args[1], sidx, gu_c.args[8], 7.0, 48)) orelse return error.Declined;
        try testing.expectEqualSlices(u8, try dn_c.rig.bytesOf(&.{theirs}), mine);

        // Co-executed MoeAmx + MoeSimd + combineSplit matches the pure-GPU path within bf16 rounding.
        if (try moe_amx.MoeAmx.init(a, sc.s, 128, 128, 128)) |amx| {
            defer amx.deinit();
            const inv_u = try a.alloc(u32, n_pairs);
            defer a.free(inv_u);
            for (inv_u, 0..) |*v, i| v.* = @intCast(i);
            const inv_arr = try sc.keep(mlx.mlx_array_new_data(inv_u.ptr, &[_]c_int{n_pairs}, 1, .uint32));
            const sh_z = try sc.zeros(&.{ n_tok, 128 }, .bfloat16);

            const job_gpu = (try startAsync(&sc, kern, null, &exp, gu_c.args[0], gu_c.args[1], sidx, gu_c.args[8], 7.0, null)) orelse return error.Declined;
            const out_gpu = (try combineSplit(&sc, kern, job_gpu, inv_arr, sh_z, n_tok, 128, 6)) orelse return error.Declined;

            const job_amx = (try startAsync(&sc, kern, amx, &exp, gu_c.args[0], gu_c.args[1], sidx, gu_c.args[8], 7.0, null)) orelse return error.Declined;
            errdefer waitAsync(amx, job_amx) catch {};
            try testing.expect(job_amx.used_amx);
            try waitAsync(amx, job_amx);
            const out_amx = (try combineSplit(&sc, kern, job_amx, inv_arr, sh_z, n_tok, 128, 6)) orelse return error.Declined;

            const gf = try d.hostF32(out_gpu);
            defer a.free(gf);
            const af = try d.hostF32(out_amx);
            defer a.free(af);
            for (gf, af) |gv_f, av_f| try testing.expectApproxEqAbs(gv_f, av_f, 4e-2 * @max(1.0, @abs(gv_f)));
        }
    }
}

test {
    _ = @import("moe_prefill_bench.zig");
}
