//! Expert-grouped affine MoE decode kernels (`B = MIN_ROWS..MAX_SLOTS` batched-decode dispatch for 4-bit affine; kernel accepts `2..64`, `2/3/4/5/6/8`-bit at `g32/g64/g128`):
//! 1. `grouped_route`: histogram + prefix scan + scatter `(eid, start, count <= 4)` tiles.
//! 2. `grouped_gateup`: fused gate+up+SwiGLU sharing weight loads across `1..4` slots per tile.
//! 3. `grouped_down`: down-projection over grouped activations sharing weight loads across `1..4` slots per tile.
//! 4. `verify_kernels.groupedExpertReduce`: unsort, score-weight, and reduce `[B*K, H]` -> `[B, 1, H]`.

const std = @import("std");
const builtin = @import("builtin");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const log = @import("../../util/log.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const moe_affine4 = @import("moe_affine4.zig");
const testing = std.testing;
const swigluSigTable = @import("../mlp/fused_activations.zig").swigluSigTable;
const groupedExpertReduce = @import("verify_kernels.zig").groupedExpertReduce;
const gatherExpertMm = @import("experts.zig").gatherExpertMm;
const moeRowsFusedEnabled = @import("gather_qmv_rows.zig").moeRowsFusedEnabled;
const testRandUniformBf16 = @import("../../testing/parity.zig").testRandUniformBf16;
const testRandWeightBf16 = @import("../../testing/parity.zig").testRandWeightBf16;
const maxAbsDiffF32 = @import("../../testing/parity.zig").maxAbsDiffF32;

/// Token-row floor for 4-bit affine batched decode: `rows <= 8` stays on `gatherQmv*Rows`.
pub const MIN_ROWS: c_int = 9;
pub const MAX_TILE: c_int = 4;
pub const MAX_SLOTS: c_int = 64;
pub const MAX_INDICES: c_int = 512;

pub const GROUPED_ROUTE_SOURCE = kernelSource("kernels/moe/grouped_route.metal");
pub const GROUPED_GATEUP_SOURCE = kernelSource("kernels/moe/grouped_gateup.metal");
pub const GROUPED_DOWN_SOURCE = kernelSource("kernels/moe/grouped_down.metal");
pub const GROUPED_DOT16_SOURCE = kernelSource("kernels/moe/grouped_dot16.metal");

var route_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RouteCfgKey = struct { m: c_int, topk: c_int, e: c_int, e_max: c_int };
var route_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var route_cfg_key: RouteCfgKey = undefined;

const ProjCfgKey = struct { m: c_int, k: c_int, n: c_int, bits: u32, gs: u32, rows_per_sg: c_int, sgs_per_tg: c_int };
var gateup_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var gateup_cfg_key: ProjCfgKey = undefined;
var down_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var down_cfg_key: ProjCfgKey = undefined;

var grouped_engaged_logged: bool = false;
var grouped_override: ?bool = null;

pub fn setGroupedOverride(v: ?bool) void {
    if (builtin.is_test) grouped_override = v;
}

pub fn groupedEnabled() bool {
    if (builtin.is_test) {
        if (grouped_override) |v| return v;
    }
    return moeRowsFusedEnabled();
}

/// Affine layouts served by `grouped_gateup` and `grouped_down`: 2..8-bit codes at group size 32, 64, or 128.
pub fn servesQuant(mode: QuantMode, bits: u32, group_size: u32) bool {
    return mode == .affine and
        bits <= 8 and
        moe_affine4.servesBits(@intCast(bits)) and
        (group_size == 32 or group_size == 64 or group_size == 128);
}

/// Dispatch eligibility checked by callers before invoking `moeGrouped` (NAX Macs only).
pub fn eligible(rows: c_int, topk: c_int, hidden: c_int, inter: c_int, gate_qp: anytype, up_qp: anytype, down_qp: anytype, has_expert_scale: bool) bool {
    if (!groupedEnabled() or !device.device().nax or has_expert_scale) return false;
    if (topk != 8 or (hidden != 2048 and hidden != 4096) or inter < 512 or @rem(inter, 512) != 0) return false;
    if (gate_qp.mode != up_qp.mode or gate_qp.bits != up_qp.bits or gate_qp.group_size != up_qp.group_size) return false;
    if (!servesQuant(gate_qp.mode, gate_qp.bits, gate_qp.group_size) or
        !servesQuant(down_qp.mode, down_qp.bits, down_qp.group_size)) return false;
    // Dispatch is limited to 4-bit affine where M5 NAX microbench and E2E wins are measured.
    if (gate_qp.bits != 4 or down_qp.bits != 4) return false;
    return rows >= MIN_ROWS and rows <= MAX_SLOTS;
}

/// Tile geometry for `grouped_gateup` and `grouped_down`.
pub const gateup_rows_per_sg: c_int = 2;
pub const gateup_sgs_per_tg: c_int = 4;
pub const down_rows_per_sg: c_int = 2;
pub const down_sgs_per_tg: c_int = 8;

fn getKernel(cache: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (cache.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    cache.* = k;
    return k;
}

fn getOut(ov: mlx.mlx_vector_array, idx: usize) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, idx));
    return a;
}

/// Expert-grouped affine MoE decode (`B = 2..MAX_SLOTS`; production callers gate via `eligible` at `MIN_ROWS..MAX_SLOTS`).
/// `x` may be `[B, H]` or `[B, 1, H]` bf16; returns `[B, 1, H]` bf16, or `null` if ineligible.
pub fn moeGrouped(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    gw: mlx.mlx_array,
    gs: mlx.mlx_array,
    gb: mlx.mlx_array,
    uw: mlx.mlx_array,
    us: mlx.mlx_array,
    ub: mlx.mlx_array,
    dw: mlx.mlx_array,
    ds: mlx.mlx_array,
    db: mlx.mlx_array,
    gu_bits: u32,
    gu_gs: u32,
    gu_mode: QuantMode,
    dn_bits: u32,
    dn_gs: u32,
    dn_mode: QuantMode,
) !?mlx.mlx_array {
    if (!groupedEnabled() or !mlx.streamIsGpu(s)) return null;
    if (!servesQuant(gu_mode, gu_bits, gu_gs) or !servesQuant(dn_mode, dn_bits, dn_gs)) return null;
    if (x.ctx == null or inds.ctx == null or scores.ctx == null) return null;
    if (gw.ctx == null or gs.ctx == null or gb.ctx == null or uw.ctx == null or us.ctx == null or ub.ctx == null or dw.ctx == null or ds.ctx == null or db.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(scores) != .bfloat16 or mlx.mlx_array_dtype(inds) != .uint32) return null;
    inline for (.{ gw, uw, dw }) |w| if (mlx.mlx_array_dtype(w) != .uint32) return null;
    inline for (.{ gs, gb, us, ub, ds, db }) |sb| if (mlx.mlx_array_dtype(sb) != .bfloat16) return null;

    const xsh = mlx.getShape(x);
    if (!(xsh.len == 2 or (xsh.len == 3 and xsh[1] == 1))) return null;
    const B: c_int = xsh[0];
    const H: c_int = if (xsh.len == 2) xsh[1] else xsh[2];
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != B) return null;
    const topk: c_int = ish[1];
    if (B < 2 or B > MAX_SLOTS or topk != 8) return null;
    const M: c_int = B * topk;
    if (M > MAX_INDICES) return null;

    const gwsh = mlx.getShape(gw);
    const uwsh = mlx.getShape(uw);
    const dwsh = mlx.getShape(dw);
    if (gwsh.len != 3 or uwsh.len != 3 or dwsh.len != 3) return null;
    for (gwsh, uwsh) |a, b| if (a != b) return null;
    const E: c_int = gwsh[0];
    const I: c_int = gwsh[1];
    if (E < 1 or E > 512 or I < 512) return null;
    if (dwsh[0] != E or dwsh[1] != H) return null;
    // `groupedExpertReduce` supports `topk == 8` with `hidden in {2048, 4096}` only.
    if (H != 2048 and H != 4096) return null;
    if (@rem(H, 512) != 0 or @rem(I, 512) != 0) return null;
    const gw_words: c_int = @intCast(@divExact(@as(u64, @intCast(H)) * @as(u64, gu_bits), 32));
    const dw_words: c_int = @intCast(@divExact(@as(u64, @intCast(I)) * @as(u64, dn_bits), 32));
    if (gwsh[2] != gw_words or dwsh[2] != dw_words) return null;
    const gu_grps: c_int = @divExact(H, @as(c_int, @intCast(gu_gs)));
    const dn_grps: c_int = @divExact(I, @as(c_int, @intCast(dn_gs)));
    const gssh = mlx.getShape(gs);
    const gbsh = mlx.getShape(gb);
    const ussh = mlx.getShape(us);
    const ubsh = mlx.getShape(ub);
    const dssh = mlx.getShape(ds);
    const dbsh = mlx.getShape(db);
    inline for (.{ gssh, gbsh, ussh, ubsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != I or sh[2] != gu_grps) return null;
    }
    inline for (.{ dssh, dbsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != H or sh[2] != dn_grps) return null;
    }

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x, false, s));

    var inds_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_flat);
    try mlx.check(mlx.mlx_reshape(&inds_flat, inds, &[_]c_int{M}, 1, s));
    var inds_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_c);
    try mlx.check(mlx.mlx_contiguous(&inds_c, inds_flat, false, s));

    const ssh = mlx.getShape(scores);
    var scores_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_c);
    var scores_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_3d);
    if (ssh.len == 2) {
        if (ssh[0] != B or ssh[1] != topk) return null;
        try mlx.check(mlx.mlx_contiguous(&scores_c, scores, false, s));
        try mlx.check(mlx.mlx_reshape(&scores_3d, scores_c, &[_]c_int{ B, 1, topk }, 3, s));
    } else if (ssh.len == 3) {
        if (ssh[0] != B or ssh[1] != 1 or ssh[2] != topk) return null;
        try mlx.check(mlx.mlx_contiguous(&scores_3d, scores, false, s));
    } else return null;

    // 1. Histogram + prefix scan + scatter tiles
    const e_max: c_int = if (E <= 256) 256 else 512;
    const rkey = RouteCfgKey{ .m = M, .topk = topk, .e = E, .e_max = e_max };
    if (route_cfg == null or !std.meta.eql(route_cfg_key, rkey)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M * 3}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", E));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_MAX", e_max));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (route_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        route_cfg = cfg;
        route_cfg_key = rkey;
    }
    const rk = try getKernel(&route_kernel, "grouped_route", &.{"inds"}, &.{ "inverse", "sorted_rows", "tiles", "tile_count" }, GROUPED_ROUTE_SOURCE, "");
    const r_in = mlx.mlx_vector_array_new_data(&.{inds_c}, 1);
    defer _ = mlx.mlx_vector_array_free(r_in);
    var r_out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(r_out);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&r_out, rk, r_in, route_cfg.?, s));
    const inverse = try getOut(r_out, 0);
    defer _ = mlx.mlx_array_free(inverse);
    const sorted_rows = try getOut(r_out, 1);
    defer _ = mlx.mlx_array_free(sorted_rows);
    const tiles = try getOut(r_out, 2);
    defer _ = mlx.mlx_array_free(tiles);
    const tile_count = try getOut(r_out, 3);
    defer _ = mlx.mlx_array_free(tile_count);

    // 2. Expert-grouped gate+up+SwiGLU: [B, H] -> [M, I]
    const gu_rps = gateup_rows_per_sg;
    const gu_spt = gateup_sgs_per_tg;
    const gu_key = ProjCfgKey{ .m = M, .k = H, .n = I, .bits = gu_bits, .gs = gu_gs, .rows_per_sg = gu_rps, .sgs_per_tg = gu_spt };
    if (gateup_cfg == null or !std.meta.eql(gateup_cfg_key, gu_key)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const rows_per_tg = gu_rps * gu_spt;
        const grid_y = @divTrunc(I + rows_per_tg - 1, rows_per_tg) * gu_spt;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ M, I }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, grid_y, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, gu_spt, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(gu_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(gu_gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", gu_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", gu_spt));
        if (gateup_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        gateup_cfg = cfg;
        gateup_cfg_key = gu_key;
    }
    const sigtab = try swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const gk = try getKernel(
        &gateup_kernel,
        "grouped_gateup",
        &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "tiles", "tile_count", "sorted_rows", "sigtab" },
        &.{"y"},
        GROUPED_GATEUP_SOURCE,
        GROUPED_DOT16_SOURCE,
    );
    const gu_ins = [_]mlx.mlx_array{ x_c, gw, gs, gb, uw, us, ub, tiles, tile_count, sorted_rows, sigtab };
    const gu_iv = mlx.mlx_vector_array_new_data(&gu_ins, gu_ins.len);
    defer _ = mlx.mlx_vector_array_free(gu_iv);
    var gu_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&gu_ov, gk, gu_iv, gateup_cfg.?, s));
    const act_grouped = try getOut(gu_ov, 0);
    defer _ = mlx.mlx_array_free(act_grouped);

    // 3. Expert-grouped down projection: [M, I] -> [M, H]
    const dn_rps = down_rows_per_sg;
    const dn_spt = down_sgs_per_tg;
    const dn_key = ProjCfgKey{ .m = M, .k = I, .n = H, .bits = dn_bits, .gs = dn_gs, .rows_per_sg = dn_rps, .sgs_per_tg = dn_spt };
    if (down_cfg == null or !std.meta.eql(down_cfg_key, dn_key)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const rows_per_tg = dn_rps * dn_spt;
        const grid_y = @divTrunc(H + rows_per_tg - 1, rows_per_tg) * dn_spt;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ M, H }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(cfg, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, grid_y, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, dn_spt, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(dn_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(dn_gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", dn_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", dn_spt));
        if (down_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        down_cfg = cfg;
        down_cfg_key = dn_key;
    }
    const dk = try getKernel(
        &down_kernel,
        "grouped_down",
        &.{ "x", "w_q", "scales", "biases", "tiles", "tile_count" },
        &.{"y"},
        GROUPED_DOWN_SOURCE,
        GROUPED_DOT16_SOURCE,
    );
    const dn_ins = [_]mlx.mlx_array{ act_grouped, dw, ds, db, tiles, tile_count };
    const dn_iv = mlx.mlx_vector_array_new_data(&dn_ins, dn_ins.len);
    defer _ = mlx.mlx_vector_array_free(dn_iv);
    var dn_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&dn_ov, dk, dn_iv, down_cfg.?, s));
    const down_grouped = try getOut(dn_ov, 0);
    defer _ = mlx.mlx_array_free(down_grouped);

    // 4. Unsort, score-weight, and reduce [M, H] -> [B, 1, H]
    const out = (try groupedExpertReduce(s, down_grouped, inverse, scores_3d)) orelse return null;
    if (!grouped_engaged_logged) {
        grouped_engaged_logged = true;
        log.info("[moe] expert-grouped kernel engaged: B={d} E={d} topk={d} hidden={d} inter={d} gu={d}b/g{d} dn={d}b/g{d}\n", .{ B, E, topk, H, I, gu_bits, gu_gs, dn_bits, dn_gs });
    }
    return out;
}

// ── tests ──

const QuantBank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    deq_t: mlx.mlx_array,
    bits: u32,
    gs: u32,

    fn deinit(self: QuantBank) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        _ = mlx.mlx_array_free(self.bi);
        _ = mlx.mlx_array_free(self.deq_t);
    }
};

fn quantizedBank(rnd: std.Random, e: c_int, n: c_int, k: c_int, bits: u32, gs: u32, s: mlx.mlx_stream) !QuantBank {
    const wf = try testRandWeightBf16(rnd, &[_]c_int{ e, n, k }, s);
    defer _ = mlx.mlx_array_free(wf);
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, wf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));

    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));

    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));

    var bi = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));

    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(&deq, w, sc, bi, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));

    var deq_t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(deq_t);
    const tax = [_]c_int{ 0, 2, 1 };
    try mlx.check(mlx.mlx_transpose_axes(&deq_t, deq, &tax, 3, s));
    return .{ .w = w, .sc = sc, .bi = bi, .deq_t = deq_t, .bits = bits, .gs = gs };
}

fn fp32Truth(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    g: QuantBank,
    u: QuantBank,
    d: QuantBank,
    b: c_int,
    h: c_int,
) !mlx.mlx_array {
    const topk: c_int = 8;
    const m: c_int = b * topk;
    const no_idx = mlx.mlx_array{ .ctx = null };

    const lhs_host = try testing.allocator.alloc(u32, @intCast(m));
    defer testing.allocator.free(lhs_host);
    for (lhs_host, 0..) |*v, idx| v.* = @intCast(idx / @as(usize, @intCast(topk)));
    const lhs_idx = mlx.mlx_array_new_data(lhs_host.ptr, &[_]c_int{m}, 1, .uint32);
    defer _ = mlx.mlx_array_free(lhs_idx);

    var flat_inds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_inds);
    try mlx.check(mlx.mlx_reshape(&flat_inds, inds, &[_]c_int{m}, 1, s));

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ b, h }, 2, s));

    var x32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32);
    try mlx.check(mlx.mlx_astype(&x32, x2, .float32, s));
    var x32_taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32_taken);
    try mlx.check(mlx.mlx_take_axis(&x32_taken, x32, lhs_idx, 0, s));
    var x32_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32_rep);
    try mlx.check(mlx.mlx_reshape(&x32_rep, x32_taken, &[_]c_int{ m, 1, h }, 3, s));

    var g32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g32);
    try mlx.check(mlx.mlx_gather_mm(&g32, x32_rep, g.deq_t, no_idx, flat_inds, false, s));
    var u32_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u32_out);
    try mlx.check(mlx.mlx_gather_mm(&u32_out, x32_rep, u.deq_t, no_idx, flat_inds, false, s));

    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g32, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g32, sig, s));
    var act32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act32);
    try mlx.check(mlx.mlx_multiply(&act32, silu, u32_out, s));

    var dn32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn32);
    try mlx.check(mlx.mlx_gather_mm(&dn32, act32, d.deq_t, no_idx, flat_inds, false, s));

    var dn_bkd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_bkd);
    try mlx.check(mlx.mlx_reshape(&dn_bkd, dn32, &[_]c_int{ b, topk, h }, 3, s));

    var sc32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc32);
    try mlx.check(mlx.mlx_astype(&sc32, scores, .float32, s));
    var sc_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_exp);
    try mlx.check(mlx.mlx_reshape(&sc_exp, sc32, &[_]c_int{ b, topk, 1 }, 3, s));
    var wprod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wprod);
    try mlx.check(mlx.mlx_multiply(&wprod, dn_bkd, sc_exp, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, wprod, 1, false, s));
    return out;
}

fn stockGatherRef(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    g: QuantBank,
    u: QuantBank,
    d: QuantBank,
    b: c_int,
    h: c_int,
) !mlx.mlx_array {
    const topk: c_int = 8;
    const m: c_int = b * topk;
    const no_idx = mlx.mlx_array{ .ctx = null };

    const lhs_host = try testing.allocator.alloc(u32, @intCast(m));
    defer testing.allocator.free(lhs_host);
    for (lhs_host, 0..) |*v, idx| v.* = @intCast(idx / @as(usize, @intCast(topk)));
    const lhs_idx = mlx.mlx_array_new_data(lhs_host.ptr, &[_]c_int{m}, 1, .uint32);
    defer _ = mlx.mlx_array_free(lhs_idx);

    var flat_inds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_inds);
    try mlx.check(mlx.mlx_reshape(&flat_inds, inds, &[_]c_int{m}, 1, s));

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ b, h }, 2, s));

    var x_taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_taken);
    try mlx.check(mlx.mlx_take_axis(&x_taken, x2, lhs_idx, 0, s));
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_reshape(&x_rep, x_taken, &[_]c_int{ m, 1, h }, 3, s));

    var rg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rg);
    try gatherExpertMm(&rg, x_rep, g.w, g.sc, g.bi, no_idx, flat_inds, g.bits, g.gs, .affine, false, s);
    var ru = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ru);
    try gatherExpertMm(&ru, x_rep, u.w, u.sc, u.bi, no_idx, flat_inds, u.bits, u.gs, .affine, false, s);

    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, rg, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, rg, sig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, ru, s));

    var rdn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rdn);
    try gatherExpertMm(&rdn, act, d.w, d.sc, d.bi, no_idx, flat_inds, d.bits, d.gs, .affine, false, s);

    var dn_bkd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_bkd);
    try mlx.check(mlx.mlx_reshape(&dn_bkd, rdn, &[_]c_int{ b, topk, h }, 3, s));

    var sc_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_exp);
    try mlx.check(mlx.mlx_reshape(&sc_exp, scores, &[_]c_int{ b, topk, 1 }, 3, s));
    var wprod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wprod);
    try mlx.check(mlx.mlx_multiply(&wprod, dn_bkd, sc_exp, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, wprod, 1, false, s));
    return out;
}

const IndPattern = enum { shared, disjoint, random, duplicate };

fn verifyTruthCase(s: mlx.mlx_stream, rnd: std.Random, g: QuantBank, u: QuantBank, d: QuantBank, e_cnt: u32, b: c_int, h: c_int, pattern: IndPattern, use_3d: bool) !void {
    const topk: c_int = 8;
    const x_shape: []const c_int = if (use_3d) &.{ b, 1, h } else &.{ b, h };
    const x = try testRandUniformBf16(rnd, x_shape, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(x);
    const sc_shape: []const c_int = if (use_3d) &.{ b, 1, topk } else &.{ b, topk };
    const scores = try testRandUniformBf16(rnd, sc_shape, 0.05, 0.3, s);
    defer _ = mlx.mlx_array_free(scores);

    const m: usize = @intCast(b * topk);
    const host_inds = try testing.allocator.alloc(u32, m);
    defer testing.allocator.free(host_inds);
    for (0..@intCast(b)) |row| {
        for (0..@intCast(topk)) |k| {
            host_inds[row * @as(usize, @intCast(topk)) + k] = switch (pattern) {
                .shared => @intCast((k * 3) % e_cnt),
                .disjoint => @intCast((row * @as(usize, @intCast(topk)) + k) % e_cnt),
                .random => rnd.uintLessThan(u32, e_cnt),
                // Duplicate experts inside the same token row exercise atomic hist + distinct pos slots.
                .duplicate => @intCast((row * 2 + (k / 4)) % e_cnt),
            };
        }
    }
    const inds = mlx.mlx_array_new_data(host_inds.ptr, &[_]c_int{ b, topk }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds);

    const got3 = (try moeGrouped(s, x, inds, scores, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, g.bits, g.gs, .affine, d.bits, d.gs, .affine)) orelse return error.GroupedDeclined;
    defer _ = mlx.mlx_array_free(got3);
    var got2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got2);
    try mlx.check(mlx.mlx_reshape(&got2, got3, &[_]c_int{ b, h }, 2, s));

    const truth = try fp32Truth(s, x, inds, scores, g, u, d, b, h);
    defer _ = mlx.mlx_array_free(truth);
    const ref2 = try stockGatherRef(s, x, inds, scores, g, u, d, b, h);
    defer _ = mlx.mlx_array_free(ref2);

    const got_err = try maxAbsDiffF32(got2, truth, s);
    const ref_err = try maxAbsDiffF32(ref2, truth, s);

    var t_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t_abs);
    try mlx.check(mlx.mlx_abs(&t_abs, truth, s));
    var t_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t_max);
    try mlx.check(mlx.mlx_max(&t_max, t_abs, false, s));
    try mlx.check(mlx.mlx_array_eval(t_max));
    const max_mag = mlx.mlx_array_data_float32(t_max).?[0];

    if (max_mag <= 0.1 or std.math.isNan(got_err) or got_err > ref_err * 1.15 + 1e-3) {
        std.debug.print("TRUTH FAIL gu={d}b/g{d} dn={d}b/g{d} H={d} b={d} pat={s} got_err={d:.5} ref_err={d:.5} max_mag={d:.3}\n", .{
            g.bits, g.gs, d.bits, d.gs, h, b, @tagName(pattern), got_err, ref_err, max_mag,
        });
    }
    try testing.expect(max_mag > 0.1 and !std.math.isNan(got_err) and got_err <= ref_err * 1.15 + 1e-3);
}

test "grouped_qmv: servesQuant gates affine 2-8b and eligible gates affine 4b g32/64/128 on NAX" {
    const saved = device.device_override;
    defer device.device_override = saved;
    device.device_override = device.deviceFrom(.{ .arch = "applegpu_g17d", .os_ver = "26.2", .nax = true });

    const qp = struct {
        mode: QuantMode,
        bits: u32,
        group_size: u32,
    };
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        for ([_]u32{ 32, 64, 128 }) |gs| {
            try testing.expect(servesQuant(.affine, bits, gs));
            const q = qp{ .mode = .affine, .bits = bits, .group_size = gs };
            if (bits == 4) {
                try testing.expect(eligible(MIN_ROWS, 8, 2048, 512, q, q, q, false));
                try testing.expect(eligible(MAX_SLOTS, 8, 4096, 1024, q, q, q, false));
                try testing.expect(!eligible(MIN_ROWS - 1, 8, 2048, 512, q, q, q, false));
                try testing.expect(!eligible(MAX_SLOTS + 1, 8, 2048, 512, q, q, q, false));
                try testing.expect(!eligible(MIN_ROWS, 8, 2048, 512, q, q, q, true));
            } else {
                try testing.expect(!eligible(MIN_ROWS, 8, 2048, 512, q, q, q, false));
                try testing.expect(!eligible(MAX_SLOTS, 8, 2048, 512, q, q, q, false));
            }
        }
        try testing.expect(!servesQuant(.affine, bits, 16));
    }
    const q4 = qp{ .mode = .affine, .bits = 4, .group_size = 64 };
    const q6 = qp{ .mode = .affine, .bits = 6, .group_size = 64 };
    const q8 = qp{ .mode = .affine, .bits = 8, .group_size = 64 };
    try testing.expect(!eligible(MIN_ROWS, 8, 2048, 512, q4, q4, q6, false));
    try testing.expect(!eligible(MIN_ROWS, 8, 2048, 512, q6, q6, q4, false));
    try testing.expect(!eligible(MIN_ROWS, 8, 2048, 512, q4, q4, q8, false));
    try testing.expect(!eligible(MAX_SLOTS, 8, 2048, 512, q4, q4, q8, false));
    try testing.expect(!eligible(MAX_SLOTS, 8, 2048, 512, q8, q8, q4, false));
    try testing.expect(!eligible(MIN_ROWS, 10, 2560, 640, q4, q4, q4, false));
    try testing.expect(!eligible(MIN_ROWS, 8, 1024, 512, q4, q4, q4, false));
    try testing.expect(!eligible(MIN_ROWS, 8, 2048, 256, q4, q4, q4, false));
    try testing.expect(!eligible(MIN_ROWS, 8, 2048, 640, q4, q4, q4, false));
    try testing.expect(!servesQuant(.affine, 7, 64));
    try testing.expect(!servesQuant(.affine, 0x8000_0000, 64));
    try testing.expect(!servesQuant(.nvfp4, 4, 16));

    // Non-NAX GPUs (M1-M4 and unknown/VM) must decline grouped dispatch across all rows and widths.
    for ([_]device.Device{
        device.deviceFrom(.{ .arch = "applegpu_g16s", .os_ver = "26.2", .nax = false }),
        device.deviceFrom(.{ .arch = "applegpu_g15d", .os_ver = "26.2", .nax = false }),
        device.deviceFrom(.{ .arch = "", .os_ver = "26.2", .nax = false }),
    }) |non_nax| {
        device.device_override = non_nax;
        for ([_]c_int{ MIN_ROWS, 16, MAX_SLOTS }) |rows| {
            try testing.expect(!eligible(rows, 8, 2048, 512, q4, q4, q4, false));
        }
    }
}

test "grouped_qmv: expert-grouped matches fp32 dequant truth across affine 2-8b, E=512, H=4096, and OOB inds" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    setGroupedOverride(true);
    defer setGroupedOverride(null);
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6808ED8);
    const rnd = prng.random();

    // 1. All served quant widths & group sizes (incl. g32 GGUF layouts) at H=2048, I=512.
    for ([_]struct { u32, u32 }{
        .{ 4, 64 },
        .{ 4, 32 },
        .{ 8, 64 },
        .{ 8, 32 },
        .{ 3, 64 },
        .{ 5, 32 },
        .{ 6, 64 },
        .{ 2, 128 },
    }) |bg| {
        const g = try quantizedBank(rnd, 32, 512, 2048, bg[0], bg[1], s);
        defer g.deinit();
        const u = try quantizedBank(rnd, 32, 512, 2048, bg[0], bg[1], s);
        defer u.deinit();
        const d = try quantizedBank(rnd, 32, 2048, 512, bg[0], bg[1], s);
        defer d.deinit();

        const batches: []const c_int = if (bg[0] == 4 or bg[0] == 8)
            &.{ 2, 9, 16, 32, 64 }
        else
            &.{ 9, 16, 64 };
        for (batches) |b| {
            try verifyTruthCase(s, rnd, g, u, d, 32, b, 2048, .shared, false);
            try verifyTruthCase(s, rnd, g, u, d, 32, b, 2048, .disjoint, false);
            try verifyTruthCase(s, rnd, g, u, d, 32, b, 2048, .random, false);
        }
        try verifyTruthCase(s, rnd, g, u, d, 32, 9, 2048, .duplicate, true);
    }

    // 2. H=4096, I=1024 (exercises multi-iteration k_base in grouped_down and H=4096 in reduce) + mixed precision.
    {
        const g = try quantizedBank(rnd, 16, 1024, 4096, 4, 64, s);
        defer g.deinit();
        const u = try quantizedBank(rnd, 16, 1024, 4096, 4, 64, s);
        defer u.deinit();
        const d = try quantizedBank(rnd, 16, 4096, 1024, 6, 64, s);
        defer d.deinit();
        try verifyTruthCase(s, rnd, g, u, d, 16, 9, 4096, .random, false);
        try verifyTruthCase(s, rnd, g, u, d, 16, 16, 4096, .duplicate, true);
    }

    // 3. E=384 & E=512 (e_max=512 route table) + OOB expert IDs ([E, E_MAX) and >= E_MAX) + all-OOB zero sentinel.
    for ([_]c_int{ 384, 512 }) |ecnt| {
        const g = try quantizedBank(rnd, ecnt, 512, 2048, 4, 64, s);
        defer g.deinit();
        const u = try quantizedBank(rnd, ecnt, 512, 2048, 4, 64, s);
        defer u.deinit();
        const d = try quantizedBank(rnd, ecnt, 2048, 512, 4, 32, s);
        defer d.deinit();
        try verifyTruthCase(s, rnd, g, u, d, @intCast(ecnt), 16, 2048, .random, false);

        if (ecnt == 384) {
            const b: c_int = 4;
            const topk: c_int = 8;
            const x = try testRandUniformBf16(rnd, &.{ b, 2048 }, -0.5, 0.5, s);
            defer _ = mlx.mlx_array_free(x);
            const scores = try testRandUniformBf16(rnd, &.{ b, topk }, 0.05, 0.3, s);
            defer _ = mlx.mlx_array_free(scores);

            // Mixed in-range + [E, E_MAX) + >= E_MAX must match a valid-only call with zero scores on dropped slots.
            var mix_inds: [b * topk]u32 = undefined;
            var ref_inds: [b * topk]u32 = undefined;
            var mix_sc_h: [b * topk]f32 = undefined;
            var zero_sc_h: [b * topk]f32 = undefined;
            for (0..@intCast(b * topk)) |i| {
                if (i % 3 == 0) {
                    mix_inds[i] = if (i % 6 == 0) 400 else 0xffffffff;
                    ref_inds[i] = 0;
                    mix_sc_h[i] = 0.25;
                    zero_sc_h[i] = 0.0;
                } else {
                    const eid: u32 = @intCast((i * 17) % 384);
                    mix_inds[i] = eid;
                    ref_inds[i] = eid;
                    mix_sc_h[i] = 0.2;
                    zero_sc_h[i] = 0.2;
                }
            }
            const mi = mlx.mlx_array_new_data(&mix_inds, &.{ b, topk }, 2, .uint32);
            defer _ = mlx.mlx_array_free(mi);
            const ri = mlx.mlx_array_new_data(&ref_inds, &.{ b, topk }, 2, .uint32);
            defer _ = mlx.mlx_array_free(ri);
            const ms_f = mlx.mlx_array_new_data(&mix_sc_h, &.{ b, topk }, 2, .float32);
            defer _ = mlx.mlx_array_free(ms_f);
            const zs_f = mlx.mlx_array_new_data(&zero_sc_h, &.{ b, topk }, 2, .float32);
            defer _ = mlx.mlx_array_free(zs_f);
            var ms = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ms);
            var zs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zs);
            try mlx.check(mlx.mlx_astype(&ms, ms_f, .bfloat16, s));
            try mlx.check(mlx.mlx_astype(&zs, zs_f, .bfloat16, s));

            const got_oob = (try moeGrouped(s, x, mi, ms, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 32, .affine)).?;
            defer _ = mlx.mlx_array_free(got_oob);
            const want_zeroed = (try moeGrouped(s, x, ri, zs, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 32, .affine)).?;
            defer _ = mlx.mlx_array_free(want_zeroed);
            try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffF32(got_oob, want_zeroed, s));

            // All OOB (tile_count == 0) must return exact zeros without reading uninitialized memory.
            var all_oob_inds: [b * topk]u32 = @splat(450);
            const aoi = mlx.mlx_array_new_data(&all_oob_inds, &.{ b, topk }, 2, .uint32);
            defer _ = mlx.mlx_array_free(aoi);
            const got_zero = (try moeGrouped(s, x, aoi, scores, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 32, .affine)).?;
            defer _ = mlx.mlx_array_free(got_zero);
            var zeros_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zeros_ref);
            try mlx.check(mlx.mlx_zeros(&zeros_ref, &.{ b, 1, 2048 }, 3, .bfloat16, s));
            try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffF32(got_zero, zeros_ref, s));
        }
    }

    // 4. Decline paths return null cleanly without panicking.
    {
        const g = try quantizedBank(rnd, 8, 512, 2048, 4, 64, s);
        defer g.deinit();
        const u = try quantizedBank(rnd, 8, 512, 2048, 4, 64, s);
        defer u.deinit();
        const d = try quantizedBank(rnd, 8, 2048, 512, 4, 64, s);
        defer d.deinit();

        const x1 = try testRandUniformBf16(rnd, &.{ 1, 2048 }, -0.5, 0.5, s);
        defer _ = mlx.mlx_array_free(x1);
        const inds1_h = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const inds1 = mlx.mlx_array_new_data(&inds1_h, &.{ 1, 8 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds1);
        const sc1 = try testRandUniformBf16(rnd, &.{ 1, 8 }, 0.1, 0.2, s);
        defer _ = mlx.mlx_array_free(sc1);
        try testing.expect((try moeGrouped(s, x1, inds1, sc1, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 64, .affine)) == null);

        const x65 = try testRandUniformBf16(rnd, &.{ 65, 2048 }, -0.5, 0.5, s);
        defer _ = mlx.mlx_array_free(x65);
        var inds65_h: [65 * 8]u32 = @splat(0);
        const inds65 = mlx.mlx_array_new_data(&inds65_h, &.{ 65, 8 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds65);
        const sc65 = try testRandUniformBf16(rnd, &.{ 65, 8 }, 0.1, 0.2, s);
        defer _ = mlx.mlx_array_free(sc65);
        try testing.expect((try moeGrouped(s, x65, inds65, sc65, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 64, .affine)) == null);

        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        const x4 = try testRandUniformBf16(rnd, &.{ 4, 2048 }, -0.5, 0.5, s);
        defer _ = mlx.mlx_array_free(x4);
        var inds4_h: [4 * 8]u32 = @splat(0);
        const inds4 = mlx.mlx_array_new_data(&inds4_h, &.{ 4, 8 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds4);
        const sc4 = try testRandUniformBf16(rnd, &.{ 4, 8 }, 0.1, 0.2, s);
        defer _ = mlx.mlx_array_free(sc4);
        try mlx.check(mlx.mlx_astype(&xb, x4, .float32, s));
        try testing.expect((try moeGrouped(s, xb, inds4, sc4, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 4, 64, .affine, 4, 64, .affine)) == null);
    }
}
