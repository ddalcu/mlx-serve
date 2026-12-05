//! Expert-grouped 8-bit affine g64 MoE decode kernel (`B = 2..64`, `S = 1`):
//! 1. `grouped_route8`: histogram + prefix scan + scatter `(eid, start, count <= 4)` tiles.
//! 2. `grouped_gateup8`: fused gate+up+SwiGLU sharing 8-bit weight loads across `1..4` slots per tile.
//! 3. `grouped_down8`: down-projection over grouped activations sharing 8-bit weight loads across `1..4` slots per tile.
//! 4. `verify_kernels.groupedExpertReduce`: unsort, score-weight, and reduce `[B*K, H]` -> `[B, 1, H]`.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const testing = std.testing;
const swigluSigTable = @import("../mlp/fused_activations.zig").swigluSigTable;
const groupedExpertReduce = @import("verify_kernels.zig").groupedExpertReduce;
const attn256MaxDiff = @import("../attention/attn256.zig").attn256MaxDiff;
const gatherQmvGateUpRows = @import("gather_qmv_rows.zig").gatherQmvGateUpRows;
const gatherQmvDownReduceRows = @import("down_reduce.zig").gatherQmvDownReduceRows;
const moeRowsFusedEnabled = @import("gather_qmv_rows.zig").moeRowsFusedEnabled;
const testRandUniformBf16 = @import("../../testing/parity.zig").testRandUniformBf16;

pub const MAX_TILE: c_int = 4;
pub const MAX_SLOTS: c_int = 64;
pub const MAX_INDICES: c_int = 512;

pub const GROUPED_ROUTE8_SOURCE = kernelSource("kernels/moe/grouped_route8.metal");
pub const GROUPED_GATEUP8_SOURCE = kernelSource("kernels/moe/grouped_gateup8.metal");
pub const GROUPED_DOWN8_SOURCE = kernelSource("kernels/moe/grouped_down8.metal");

var route_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RouteCfgKey = struct { m: c_int, topk: c_int, e_max: c_int };
var route_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var route_cfg_key: RouteCfgKey = undefined;

const ProjCfgKey = struct { m: c_int, k: c_int, n: c_int, gs: u32, rows_per_sg: c_int, sgs_per_tg: c_int };
var gateup_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var gateup_cfg_key: ProjCfgKey = undefined;
var down_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var down_cfg_key: ProjCfgKey = undefined;

var grouped8_engaged_logged: bool = false;
var grouped8_override: ?bool = null;

pub fn setGrouped8Override(v: ?bool) void {
    grouped8_override = v;
}

pub fn grouped8Enabled() bool {
    return grouped8_override orelse moeRowsFusedEnabled();
}

/// Tile geometry for `grouped_gateup8` and `grouped_down8`.
pub const gateup_rows_per_sg: c_int = 2;
pub const gateup_sgs_per_tg: c_int = 4;
pub const down_rows_per_sg: c_int = 2;
pub const down_sgs_per_tg: c_int = 8;

fn getKernel(cache: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (cache.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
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

/// Expert-grouped 8-bit affine g64 MoE decode (`B = 2..64`, `S = 1`).
/// `x` may be `[B, H]` or `[B, 1, H]` bf16; returns `[B, 1, H]` bf16, or `null` if ineligible.
pub fn moeGrouped8bit(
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
    bits: u32,
    group_size: u32,
    mode: QuantMode,
) !?mlx.mlx_array {
    if (!grouped8Enabled() or !mlx.streamIsGpu(s)) return null;
    if (mode != .affine or bits != 8 or group_size != 64) return null;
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
    if (@rem(H, 512) != 0 or @rem(I, 512) != 0) return null;
    if (gwsh[2] != @divExact(H, 4) or dwsh[2] != @divExact(I, 4)) return null;
    if (H != 2048 and H != 4096) return null;
    const gssh = mlx.getShape(gs);
    const gbsh = mlx.getShape(gb);
    const ussh = mlx.getShape(us);
    const ubsh = mlx.getShape(ub);
    const dssh = mlx.getShape(ds);
    const dbsh = mlx.getShape(db);
    inline for (.{ gssh, gbsh, ussh, ubsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != I or sh[2] != @divExact(H, 64)) return null;
    }
    inline for (.{ dssh, dbsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != H or sh[2] != @divExact(I, 64)) return null;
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
    const rkey = RouteCfgKey{ .m = M, .topk = topk, .e_max = e_max };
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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_MAX", e_max));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (route_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        route_cfg = cfg;
        route_cfg_key = rkey;
    }
    const rk = try getKernel(&route_kernel, "grouped_route8", &.{"inds"}, &.{ "inverse", "sorted_rows", "tiles", "tile_count" }, GROUPED_ROUTE8_SOURCE);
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
    const gu_key = ProjCfgKey{ .m = M, .k = H, .n = I, .gs = group_size, .rows_per_sg = gu_rps, .sgs_per_tg = gu_spt };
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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", gu_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", gu_spt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (gateup_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        gateup_cfg = cfg;
        gateup_cfg_key = gu_key;
    }
    const sigtab = try swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const gk = try getKernel(
        &gateup_kernel,
        "grouped_gateup8",
        &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "tiles", "tile_count", "sorted_rows", "sigtab" },
        &.{"y"},
        GROUPED_GATEUP8_SOURCE,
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
    const dn_key = ProjCfgKey{ .m = M, .k = I, .n = H, .gs = group_size, .rows_per_sg = dn_rps, .sgs_per_tg = dn_spt };
    if (down_cfg == null or !std.meta.eql(down_cfg_key, dn_key)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const rows_per_tg = dn_rps * dn_spt;
        const grid_y = @divTrunc(H + rows_per_tg - 1, rows_per_tg) * dn_spt;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ M, H }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, grid_y, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, dn_spt, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", dn_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", dn_spt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (down_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        down_cfg = cfg;
        down_cfg_key = dn_key;
    }
    const dk = try getKernel(
        &down_kernel,
        "grouped_down8",
        &.{ "x", "w_q", "scales", "biases", "tiles", "tile_count" },
        &.{"y"},
        GROUPED_DOWN8_SOURCE,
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
    if (!grouped8_engaged_logged) {
        grouped8_engaged_logged = true;
        log.info("[moe] expert-grouped 8-bit kernel engaged: B={d} E={d} topk={d} hidden={d} inter={d}\n", .{ B, E, topk, H, I });
    }
    return out;
}

// ── tests ──

const Bank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,

    fn deinit(self: Bank) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        _ = mlx.mlx_array_free(self.bi);
    }
};

fn randBank8(rnd: std.Random, e: c_int, n: c_int, k: c_int, s: mlx.mlx_stream) !Bank {
    const words = @divExact(k, 4);
    const groups = @divExact(k, 64);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_bits(&w, &[_]c_int{ e, n, words }, 3, 4, key, s));
    const sc = try testRandUniformBf16(rnd, &[_]c_int{ e, n, groups }, 0.0005, 0.002, s);
    const bi = try testRandUniformBf16(rnd, &[_]c_int{ e, n, groups }, -0.2, 0.0, s);
    return .{ .w = w, .sc = sc, .bi = bi };
}

fn verifyParityCase(s: mlx.mlx_stream, rnd: std.Random, g: Bank, u: Bank, d: Bank, b: c_int, pattern: enum { shared, disjoint, random }) !void {
    const e_cnt: u32 = 256;
    const topk: c_int = 8;
    const h: c_int = 2048;
    const x = try testRandUniformBf16(rnd, &[_]c_int{ b, h }, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const scores = try testRandUniformBf16(rnd, &[_]c_int{ b, topk }, 0.05, 0.3, s);
    defer _ = mlx.mlx_array_free(scores);

    const m: usize = @intCast(b * topk);
    const host_inds = try testing.allocator.alloc(u32, m);
    defer testing.allocator.free(host_inds);
    for (0..@intCast(b)) |row| {
        for (0..@intCast(topk)) |k| {
            host_inds[row * @as(usize, @intCast(topk)) + k] = switch (pattern) {
                .shared => @intCast(k * 7),
                .disjoint => @intCast((row * @as(usize, @intCast(topk)) + k) % e_cnt),
                .random => rnd.uintLessThan(u32, e_cnt),
            };
        }
    }
    const inds = mlx.mlx_array_new_data(host_inds.ptr, &[_]c_int{ b, topk }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds);

    const got3 = (try moeGrouped8bit(s, x, inds, scores, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, 8, 64, .affine)) orelse return error.Grouped8Declined;
    defer _ = mlx.mlx_array_free(got3);
    var got2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got2);
    try mlx.check(mlx.mlx_reshape(&got2, got3, &[_]c_int{ b, h }, 2, s));

    const ref_gu = (try gatherQmvGateUpRows(s, x, g.w, g.sc, g.bi, u.w, u.sc, u.bi, inds, 8, 64, .affine, null)) orelse return error.RowsGuDeclined;
    defer _ = mlx.mlx_array_free(ref_gu);
    const ref_dn = (try gatherQmvDownReduceRows(s, ref_gu, d.w, d.sc, d.bi, inds, scores, 8, 64, .affine)) orelse return error.RowsDnDeclined;
    defer _ = mlx.mlx_array_free(ref_dn);

    const diff = try attn256MaxDiff(got2, ref_dn, s);
    var ref_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_abs);
    var r_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r_f32);
    try mlx.check(mlx.mlx_astype(&r_f32, ref_dn, .float32, s));
    try mlx.check(mlx.mlx_abs(&ref_abs, r_f32, s));
    var r_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r_max);
    try mlx.check(mlx.mlx_max(&r_max, ref_abs, false, s));
    try mlx.check(mlx.mlx_array_eval(r_max));
    const max_mag = mlx.mlx_array_data_float32(r_max).?[0];
    if (std.math.isNan(diff) or diff / @max(max_mag, 1.0) >= 0.02) {
        std.debug.print("PARITY FAIL b={d} pat={s} diff={d:.4} max_mag={d:.4}\n", .{ b, @tagName(pattern), diff, max_mag });
    }
    try testing.expect(max_mag > 1e-3 and !std.math.isNan(diff) and diff / @max(max_mag, 1.0) < 0.02);
}

test "grouped_qmv8: expert-grouped 8-bit g64 matches gatherQmvRows across B=2..64" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6808ED8);
    const rnd = prng.random();
    const g = try randBank8(rnd, 256, 512, 2048, s);
    defer g.deinit();
    const u = try randBank8(rnd, 256, 512, 2048, s);
    defer u.deinit();
    const d = try randBank8(rnd, 256, 2048, 512, s);
    defer d.deinit();

    for ([_]c_int{ 2, 4, 8, 12, 16, 24, 32, 36, 48, 64 }) |b| {
        try verifyParityCase(s, rnd, g, u, d, b, .shared);
        try verifyParityCase(s, rnd, g, u, d, b, .disjoint);
        try verifyParityCase(s, rnd, g, u, d, b, .random);
    }
}
