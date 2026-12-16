//! The MoE for decode rows (R = 1..`max_rows`) over mxfp4 routed experts, in two launches: gate/up with the clamped
//! SwiGLU and the shared expert's, then the down projections, the combine and the hc expand. `moe_up.zig` and
//! `moe_down.zig` serve the affine 2- and 3-bit packs; this serves the pack that keeps the release's experts as shipped.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const moe_up = @import("moe_up.zig");
const params = @import("../../../sdk/quant/params.zig");

const A = mlx.mlx_array;

pub const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_up.metal");
pub const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down.metal");
pub const UP_PACKED_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_up_packed.metal");
pub const DOWN_PACKED_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_down_packed.metal");
pub const HEADER = moe_up.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_header.metal");
pub const PACKED_HEADER = HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_fp4_packed_header.metal");
/// Rows the two launches take: a tensor rank's whole decode batch (`region_rows`, `moeFused`, its group's cap); one Mac
/// stops at a verify block (`decode.max_rows`, `ffnDecode`), where its chain runs compiled.
pub const max_rows = dsv41.region_rows;

pub const UP_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "wts", "lim" };
pub const DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "sw", "sscales", "inds", "res", "post", "comb" };
pub const UP_PACKED_INS = [_][*:0]const u8{ "x", "w", "codes", "lut", "offsets", "escapes", "sw", "sscales", "inds", "wts", "lim" };
pub const DOWN_PACKED_INS = [_][*:0]const u8{ "x", "w", "codes", "lut", "offsets", "escapes", "sw", "sscales", "inds", "res", "post", "comb" };

/// Threads a threadgroup of the gate/up launch: two simdgroups.
const up_threads = 64;

/// The pipelines and the swiglu clamp they read (`dsv4_swiglu_limit`).
pub const Kernels = struct {
    up: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,
    up_packed: mlx.mlx_fast_metal_kernel,
    down_packed: mlx.mlx_fast_metal_kernel,
    lim: A,

    pub fn deinit(self: Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.up);
        _ = mlx.mlx_fast_metal_kernel_free(self.down);
        _ = mlx.mlx_fast_metal_kernel_free(self.up_packed);
        _ = mlx.mlx_fast_metal_kernel_free(self.down_packed);
        _ = mlx.mlx_array_free(self.lim);
    }
};

pub fn build(limit: f32) !Kernels {
    const up = try dsv41.buildKernel("dsv41_dec_moe_fp4_up", &UP_INS, &.{"out"}, UP_SOURCE, HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(up);
    const down = try dsv41.buildKernel("dsv41_dec_moe_fp4_down", &DOWN_INS, &.{"out"}, DOWN_SOURCE, HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(down);
    const up_packed = try dsv41.buildKernel("dsv41_dec_moe_fp4_up_packed", &UP_PACKED_INS, &.{"out"}, UP_PACKED_SOURCE, PACKED_HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(up_packed);
    const down_packed = try dsv41.buildKernel("dsv41_dec_moe_fp4_down_packed", &DOWN_PACKED_INS, &.{"out"}, DOWN_PACKED_SOURCE, PACKED_HEADER);
    return .{ .up = up, .down = down, .up_packed = up_packed, .down_packed = down_packed, .lim = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32) };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dims(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

/// The gate/up half of `h2`'s MoE (`h2` `[R, K]`, `idx` `[R, k]` u32, `wts` `[R, k]` f32; R <= `max_rows`) as
/// `[R, k + 1, N]`: slot j < k the clamped SwiGLU of row r's j-th expert times its weight, slot k the shared expert's.
/// Null where the layer's formats are not the served ones (routed mxfp4 group 32 with no biases, shared mxfp8, a bf16
/// stream) or the shape is not.
pub fn moeUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: Kernels, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !?A {
    const gu = ly.experts.gu orelse return null;
    const sgu = ly.shared_gu orelse return null;
    const has_packed = gu.packed_s != null;
    if (!mlx.streamIsGpu(sc.s) or (!has_packed and gu.s.ctx == null) or gu.b.ctx != null or sgu.s.ctx == null) return null;
    if (mlx.getShape(h2).len != 2 or mlx.getShape(idx).len != 2 or mlx.getShape(gu.w).len != 3) return null;
    const rows = dims(h2, 0);
    const k = dims(h2, 1);
    const topk = dims(idx, 1);
    const n2 = dims(gu.w, 1);
    if (rows < 1 or rows > max_rows or topk < 1 or topk > 16 or k == 0 or k % 1024 != 0 or n2 % 2 != 0) return null;
    if (dims(idx, 0) != rows or !std.mem.eql(c_int, mlx.getShape(idx), mlx.getShape(wts))) return null;
    if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32 or dims(gu.w, 2) != k / 8) return null;
    if (gu.packed_s) |ps| {
        if (ps.n_experts != dims(gu.w, 0) or ps.rows != n2 or ps.groups != k / 32) return null;
    } else {
        if (dims(gu.s, 1) != n2 or dims(gu.s, 2) != k / 32 or mlx.mlx_array_dtype(gu.s) != .uint8) return null;
    }
    if (sgu.qp.mode != .mxfp8 or sgu.qp.bits != 8 or sgu.qp.group_size != 32) return null;
    const n = n2 / 2;
    if (mlx.mlx_array_dtype(h2) != .bfloat16 or h2.ctx == null or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(gu.w) != .uint32) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const sw = mlx.getShape(sgu.w);
    const ss = mlx.getShape(sgu.s);
    if (sw.len != 2 or ss.len != 2 or sw[0] != ci(n2) or sw[1] != ci(k / 4) or ss[0] != ci(n2) or ss[1] != ci(k / 32)) return null;
    if (mlx.mlx_array_dtype(sgu.w) != .uint32 or mlx.mlx_array_dtype(sgu.s) != .uint8) return null;
    const vgu = if (ly.experts.views) |v| v[0] else gu;
    if (gu.packed_s) |ps| {
        const vps = vgu.packed_s orelse ps;
        return try runUpPacked(sc, kern, rows, k, n, topk, h2, vgu.w, vps, sgu.w, sgu.s, idx, wts);
    }
    return try runUp(sc, kern, rows, k, n, topk, h2, vgu.w, vgu.s, sgu.w, sgu.s, idx, wts);
}

/// The gate/up launch over arrays already checked.
pub fn runUp(sc: *dsv41.Scope, kern: Kernels, rows: usize, k: usize, n: usize, topk: usize, x: A, w: A, scales: A, sw: A, sscales: A, idx: A, wts: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, up_threads, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ x, w, scales, sw, sscales, idx, wts, kern.lim };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.up, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The packed-scale gate/up launch over arrays already checked.
pub fn runUpPacked(sc: *dsv41.Scope, kern: Kernels, rows: usize, k: usize, n: usize, topk: usize, x: A, w: A, ps: dsv41.e8m0_pack.PackedScales, sw: A, sscales: A, idx: A, wts: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, up_threads, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk }, .{ "EXPERT_CODE_BYTES", ps.expert_code_bytes }, .{ "BLOCKS_PER_EXPERT", ps.blocks_per_expert } }) |t|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ x, w, ps.codes, ps.lut, ps.offsets, ps.escapes, sw, sscales, idx, wts, kern.lim };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.up_packed, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Output columns a down threadgroup takes: the fewest whose lanes split a row's K / 32 units evenly (32 / NC lanes a
/// column), else 8; null where N or the combine's lanes (NC x hc) do not fit.
pub fn downCols(k: usize, n: usize, hc: usize) ?usize {
    const units = k / 32;
    const nc: usize = for ([_]usize{ 1, 2, 4, 8 }) |c| {
        if (units % (32 / c) == 0) break c;
    } else 8;
    if (n % nc != 0 or nc * hc > 32) return null;
    return nc;
}

/// x' `[R, hc, N]` = `hcExpand(x1, y, sp)` for y = the `idx` `[R, k]` experts' down rows plus the shared expert's over
/// `act` `[R, k + 1, K]` (what `moeUp` makes). Null where the kernel does not serve the call: the down bank is not
/// mxfp4 group 32, the shared is not mxfp8, the stream is not bf16, or K is not a multiple of 32.
pub fn moeDown(sc: *dsv41.Scope, kern: Kernels, ly: *const dsv41.Layer, act: A, idx: A, x1: A, sp: *const dsv41.Split) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    const full = &ly.experts.down;
    const down = if (ly.experts.views) |v| &v[1] else full;
    const shared = &ly.shared[2];
    if (mlx.getShape(act).len != 3 or mlx.getShape(x1).len != 3 or mlx.getShape(idx).len != 2 or full.w.ctx == null or shared.w.ctx == null) return null;
    const R = dims(act, 0);
    const K = dims(act, 2);
    const N = dims(x1, 2);
    const hc = dims(x1, 1);
    const topk = dims(idx, 1);
    if (R < 1 or R > max_rows or dims(act, 1) != topk + 1 or dims(x1, 0) != R or dims(idx, 0) != R or topk < 1 or topk > 16 or hc < 1 or hc > 32) return null;
    if (K == 0 or K % 32 != 0 or sp.post.ctx == null or sp.comb.ctx == null) return null;
    const has_packed = full.packed_s != null;
    if (full.qp.mode != .mxfp4 or full.qp.bits != 4 or full.qp.group_size != 32 or (!has_packed and full.s.ctx == null) or full.b.ctx != null) return null;
    if (shared.qp.mode != .mxfp8 or shared.qp.bits != 8 or shared.qp.group_size != 32 or shared.s.ctx == null) return null;
    if (mlx.mlx_array_dtype(act) != .bfloat16 or mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(idx) != .uint32) return null;
    if (mlx.mlx_array_dtype(full.w) != .uint32 or mlx.mlx_array_dtype(shared.w) != .uint32 or mlx.mlx_array_dtype(shared.s) != .uint8) return null;
    if (mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32 or mlx.mlx_array_size(sp.post) != R * hc or mlx.mlx_array_size(sp.comb) != R * hc * hc) return null;
    if (mlx.getShape(full.w).len != 3 or dims(full.w, 1) != N or dims(full.w, 2) != K / 8) return null;
    if (full.packed_s) |ps| {
        if (ps.n_experts != dims(full.w, 0) or ps.rows != N or ps.groups != K / 32) return null;
    } else {
        if (mlx.mlx_array_dtype(full.s) != .uint8 or mlx.getShape(full.s).len != 3 or dims(full.s, 1) != N or dims(full.s, 2) != K / 32) return null;
    }
    if (mlx.getShape(shared.w).len != 2 or mlx.getShape(shared.s).len != 2 or dims(shared.w, 0) != N or dims(shared.w, 1) != K / 4 or dims(shared.s, 0) != N or dims(shared.s, 1) != K / 32) return null;
    const nc = downCols(K, N, hc) orelse return null;
    if (full.packed_s) |ps| {
        const vps = down.packed_s orelse ps;
        return try runDownPacked(sc, kern, R, K, N, hc, nc, topk, act, down.w, vps, shared.w, shared.s, idx, x1, sp.post, sp.comb);
    }
    return try runDown(sc, kern, R, K, N, hc, nc, topk, act, down.w, down.s, shared.w, shared.s, idx, x1, sp.post, sp.comb);
}

/// The down launch over arrays already checked, `nc` from `downCols`.
pub fn runDown(sc: *dsv41.Scope, kern: Kernels, R: usize, K: usize, N: usize, hc: usize, nc: usize, topk: usize, act: A, w: A, scales: A, sw: A, sscales: A, idx: A, x1: A, post: A, comb: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .bfloat16));
    const tg = 32 * (topk + 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "K", K }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ act, w, scales, sw, sscales, idx, x1, post, comb };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.down, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The packed-scale down launch over arrays already checked, `nc` from `downCols`.
pub fn runDownPacked(sc: *dsv41.Scope, kern: Kernels, R: usize, K: usize, N: usize, hc: usize, nc: usize, topk: usize, act: A, w: A, ps: dsv41.e8m0_pack.PackedScales, sw: A, sscales: A, idx: A, x1: A, post: A, comb: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .bfloat16));
    const tg = 32 * (topk + 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "K", K }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc }, .{ "EXPERT_CODE_BYTES", ps.expert_code_bytes }, .{ "BLOCKS_PER_EXPERT", ps.blocks_per_expert } }) |t|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ act, w, ps.codes, ps.lut, ps.offsets, ps.escapes, sw, sscales, idx, x1, post, comb };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.down_packed, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

// ── the kernel contract ──

const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const cv = @import("../contract.zig");

const spec = kit.spec;
const metal = kit.metal;
const Shape = kit.Shape;
const Fill = kit.Fill;
const Sum = kit.Sum;

const adt: mlx.mlx_dtype = .bfloat16;
const TOPK = 6;
const HC = 4;
/// fp32's unit roundoff.
const u = 0x1p-24;

fn bf(v: f64) f64 {
    return spec.roundTo(.bf16, v);
}

fn depth(s: Shape) usize {
    return s.k;
}

const up_l = cv.launch("dsv41_dec_moe_fp4_up", &UP_INS, &.{"out"}, UP_SOURCE, HEADER, 0, up_threads, false);
const down_l = cv.launch("dsv41_dec_moe_fp4_down", &DOWN_INS, &.{"out"}, DOWN_SOURCE, HEADER, 4 * (TOPK + 1), 32 * (TOPK + 1), false);
const up_packed_l = cv.launch("dsv41_dec_moe_fp4_up_packed", &UP_PACKED_INS, &.{"out"}, UP_PACKED_SOURCE, PACKED_HEADER, 0, up_threads, false);
const down_packed_l = cv.launch("dsv41_dec_moe_fp4_down_packed", &DOWN_PACKED_INS, &.{"out"}, DOWN_PACKED_SOURCE, PACKED_HEADER, 4 * (TOPK + 1), 32 * (TOPK + 1), false);
const unpack_l = cv.launch("dsv41_e8m0_unpack", &dsv41.e8m0_pack.UNPACK_INS, &.{"out"}, dsv41.e8m0_pack.UNPACK_SOURCE, "", 0, 256, false);

fn depthOne(_: Shape) usize {
    return 1;
}

/// Independent host lookup of one scale from packed contract inputs (no Metal code shared).
fn packedScaleAt(
    codes: []const f64,
    lut: []const f64,
    offsets: []const f64,
    escapes: []const f64,
    expert: usize,
    p: usize,
    expert_code_bytes: usize,
    blocks_per_expert: usize,
) u8 {
    const lv: u32 = @intFromFloat(lut[expert]);
    if ((lv & dsv41.e8m0_pack.lut_flag_raw) != 0) {
        const raw_base: usize = @intFromFloat(offsets[expert * blocks_per_expert]);
        const word: u32 = @intFromFloat(escapes[raw_base + (p >> 2)]);
        return @intCast((word >> @as(u5, @intCast((p & 3) * 8))) & 0xFF);
    }
    const byte: u8 = @intFromFloat(codes[expert * expert_code_bytes + (p >> 2)]);
    const code: u5 = @intCast((byte >> @as(u3, @intCast((p & 3) * 2))) & 3);
    if (code < 3) return @intCast((lv >> (code * 8)) & 0xFF);
    const blk = expert * blocks_per_expert + (p >> dsv41.e8m0_pack.block_shift);
    var lo: usize = @intFromFloat(offsets[blk]);
    var hi: usize = @intFromFloat(offsets[blk + 1]);
    const want: u32 = @intCast(p & dsv41.e8m0_pack.block_mask);
    while (lo < hi) {
        const mid = lo + ((hi - lo) >> 1);
        const entry: u32 = @intFromFloat(escapes[mid]);
        const pos = entry >> 8;
        if (pos == want) return @intCast(entry & 0xFF);
        if (pos < want) lo = mid + 1 else hi = mid;
    }
    return 0;
}

/// Fill packed scale inputs (`codes`, `lut`, `offsets`, `escapes`) from raw `uint8` scales.
fn addPackedScaleInputs(k: anytype, raw: []const u8, experts: usize, rows: usize, groups: usize) !void {
    const a = k.scratch();
    var enc = try dsv41.e8m0_pack.encodeHost(a, raw, @intCast(experts), @intCast(rows), @intCast(groups));
    defer enc.deinit(a);
    const codes = try k.add(.uint8, &.{ experts, enc.expert_code_bytes });
    const lut = try k.add(.uint32, &.{experts});
    const offsets = try k.add(.uint32, &.{enc.offsets.len});
    const escapes = try k.add(.uint32, &.{@max(1, enc.escapes.len)});
    for (codes, enc.codes) |*d, v| d.* = @floatFromInt(v);
    for (lut, enc.lut) |*d, v| d.* = @floatFromInt(v);
    for (offsets, enc.offsets) |*d, v| d.* = @floatFromInt(v);
    if (enc.escapes.len == 0) {
        escapes[0] = 0;
    } else {
        for (escapes, enc.escapes) |*d, v| d.* = @floatFromInt(v);
    }
}

/// Pack `w` words and synthesize E8M0 bytes (dominant top-3 + escapes on `.random`/`.nonfinite`, unit 127 on `.stress`).
fn fillRoutedPacked(k: anytype, f: Fill, rng: std.Random, experts: usize, rows: usize, K: usize, perm: []const usize) !void {
    const scratch = k.scratch();
    const w = try k.add(.uint32, &.{ experts, rows, K / 8 });
    const groups = K / 32;
    const raw_s = try scratch.alloc(u8, experts * rows * groups);
    defer scratch.free(raw_s);
    const dummy_s = try scratch.alloc(f64, raw_s.len);
    defer scratch.free(dummy_s);
    const fp4: Fp4 = .{ .w = w, .s = dummy_s, .k = K };
    switch (f) {
        .random, .nonfinite => {
            try fp4.random(rng, scratch);
            for (raw_s, 0..) |*e, i| {
                // Realistic dominant 3 exponents + ~1% escapes spanning 0x00 and higher exponents.
                e.* = if (i % 97 == 0)
                    @intCast(117 + rng.uintLessThan(u32, 9))
                else
                    @intCast(120 + rng.uintLessThan(u32, 3));
            }
        },
        .stress => {
            try fp4.mirrored(rng, perm, scratch);
            @memset(raw_s, 127);
        },
    }
    try addPackedScaleInputs(k, raw_s, experts, rows, groups);
}

/// e2m1 magnitudes by code bits 0..2; bit 3 is the sign.
const e2m1 = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// The code of the integer magnitude `c` (1, 2, 3, 4 or 6: the e2m1 values that are integers).
fn intCode(c: u32) u32 {
    return switch (c) {
        1 => 2,
        2 => 4,
        3 => 5,
        4 => 6,
        else => 7,
    };
}

/// An mxfp4 operand of rows `lead..` x K as the kernel binds it: words (eight 4-bit codes, the first in the low nibble)
/// and e8m0 scales, both held as integer-valued float64.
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

    fn code(self: Fp4, row: usize, i: usize) u32 {
        const word: u32 = @intFromFloat(self.w[row * (self.k / 8) + i / 8]);
        return (word >> @intCast(4 * (i % 8))) & 15;
    }

    /// Row `row`'s codes written from `codes`.
    fn pack(self: Fp4, row: usize, codes: []const u32) void {
        for (0..self.k / 8) |j| {
            var word: u32 = 0;
            for (0..8) |b| word |= codes[8 * j + b] << @intCast(4 * b);
            self.w[row * (self.k / 8) + j] = @floatFromInt(word);
        }
    }

    fn weight(self: Fp4, row: usize, i: usize) f64 {
        const c = self.code(row, i);
        const v = e2m1[c & 7];
        return (if (c & 8 != 0) -v else v) * std.math.pow(f64, 2, self.s[row * (self.k / 32) + i / 32] - 127);
    }

    /// Random codes under scales near 2^-6.
    fn random(self: Fp4, rng: std.Random, scratch: std.mem.Allocator) !void {
        const codes = try scratch.alloc(u32, self.k);
        defer scratch.free(codes);
        for (0..self.rows()) |r| {
            for (codes) |*c| c.* = rng.uintLessThan(u32, 16);
            self.pack(r, codes);
        }
        for (self.s) |*e| e.* = @floatFromInt(119 + rng.uintLessThan(u32, 5));
    }

    /// Every row the same mirrored halves: integer magnitudes on the first half (1 on the first 8 entries, up to 6
    /// elsewhere), their negatives on the shuffled second (`perm`), unit scales.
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

    /// Row `r` against `x` [K]: the sum (`sum`'s accumulator) and its terms' magnitude.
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

/// Integers 0..8 as e4m3 codes (all exact).
const int_codes = [_]u8{ 0x00, 0x38, 0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58 };

fn packBytes(words: []f64, bytes: []const u8) void {
    for (words, 0..) |*w, i| w.* = @floatFromInt(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

/// Row `r` input i of an mxfp8 operand (`words` of e4m3 bytes, e8m0 `exps`) as float64.
fn sharedAt(words: []const f64, exps: []const f64, r: usize, i: usize, k: usize) f64 {
    const word: u32 = @intFromFloat(words[r * (k / 4) + i / 4]);
    const byte: u8 = @truncate(word >> @intCast(8 * (i % 4)));
    return kc.host.e4m3(byte) * std.math.pow(f64, 2, exps[r * (k / 32) + i / 32] - 127);
}

/// Fills an mxfp8 operand `[rows, k]` with random bytes (the NaN code excluded) or, for `.stress`, mirrored integers.
fn fillShared(rng: std.Random, words: []f64, exps: []f64, rows: usize, K: usize, f: Fill, perm: []const usize, scratch: std.mem.Allocator) !void {
    const bytes = try scratch.alloc(u8, rows * K);
    defer scratch.free(bytes);
    switch (f) {
        .random, .nonfinite => {
            // e4m3 codes of exponent 5..9 (never the NaN code) under scales near 2^-6: weights near 0.02.
            for (bytes) |*b| b.* = @as(u8, @intCast(rng.uintLessThan(u32, 2))) << 7 | @as(u8, @intCast(5 + rng.uintLessThan(u32, 5))) << 3 | @as(u8, @intCast(rng.uintLessThan(u32, 8)));
            for (exps) |*e| e.* = @floatFromInt(120 + rng.uintLessThan(u32, 3));
        },
        .stress => {
            for (0..rows) |r| {
                const h = K / 2;
                for (0..h) |i| {
                    const c: u8 = if (i < 8) 1 else @intCast(rng.intRangeAtMost(u32, 1, 8));
                    bytes[r * K + i] = int_codes[c];
                    bytes[r * K + h + perm[i]] = int_codes[c] | 0x80;
                }
            }
            @memset(exps, 127);
        },
    }
    packBytes(words, bytes);
}

/// The block's gate/up half: `rows` decode rows over `Params.experts` routed mxfp4 experts plus the shared mxfp8 expert.
const UpK = struct {
    pub const Params = struct { experts: usize = 8, lim: f64 = 10 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.rows > max_rows or s.n == 0 or s.k == 0 or s.k % 1024 != 0 or p.experts < TOPK or p.experts > 64) return null;
        var g = metal.Geometry{ .grid = .{ ci(32 * s.n * (TOPK * s.rows + 1)), 1, 1 }, .tg = .{ up_threads, 1, 1 } };
        g.out(&.{ ci(s.rows), TOPK + 1, ci(s.n) }, adt);
        g.int("R", s.rows);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const x = try k.add(adt, &.{ R, K });
        const routed = try Fp4.add(k, &.{ p.experts, 2 * N }, K);
        const sw = try k.add(.uint32, &.{ 2 * N, K / 4 });
        const ss = try k.add(.uint8, &.{ 2 * N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        const wts = try k.add(.float32, &.{ R, TOPK });
        const lim = try k.add(.float32, &.{1});
        kit.uniform(rng, x, -2, 2);
        kit.uniform(rng, wts, 0.05, 0.5);
        lim[0] = p.lim;
        for (0..R) |row| {
            var pool: [64]usize = undefined;
            for (pool[0..p.experts], 0..) |*e, i| e.* = i;
            rng.shuffle(usize, pool[0..p.experts]);
            for (0..TOPK) |j| inds[row * TOPK + j] = @floatFromInt(pool[j]);
        }
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        switch (f) {
            .random, .nonfinite => {
                try routed.random(rng, k.scratch());
                try fillShared(rng, sw, ss, 2 * N, K, f, perm, k.scratch());
                if (f == .nonfinite) kit.plantRows(x, R, K);
            },
            .stress => {
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R) |row| mirrorRow(rng, x[row * K ..][0..K], perm);
                try routed.mirrored(rng, perm, k.scratch());
                try fillShared(rng, sw, ss, 2 * N, K, f, perm, k.scratch());
            },
        }
    }

    /// The mirrored x row for the same `perm` as the banks (x[h + perm[i]] = x[i] + 1 on the first 8, else x[i]).
    fn mirrorRow(rng: std.Random, x: []f64, perm: []const usize) void {
        const h = x.len / 2;
        for (0..h) |i| {
            x[i] = @floatFromInt(rng.intRangeAtMost(i32, 1, 64));
            x[h + perm[i]] = x[i] + @as(f64, if (i < 8) 1 else 0);
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * (TOPK + 1) * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const routed: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = K };
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        const lim = k.in(7)[0];
        for (0..R) |row| for (0..TOPK + 1) |j| for (0..N) |c| {
            const x = k.in(0)[row * K ..][0..K];
            var g: [2]f64 = undefined;
            var up: [2]f64 = undefined;
            var wt: f64 = 1;
            if (j < TOPK) {
                const e: usize = @intFromFloat(k.in(5)[row * TOPK + j]);
                g = routed.dot(e * 2 * N + c, x, sum, t);
                up = routed.dot(e * 2 * N + N + c, x, sum, t);
                wt = k.in(6)[row * TOPK + j];
            } else {
                g = sharedDot(k, c, x, sum, t);
                up = sharedDot(k, N + c, x, sum, t);
            }
            const gt = bf(g[0]);
            const ut = bf(up[0]);
            const gc = kit.minN(gt, lim);
            const uc = if (std.math.isNan(ut)) kit.nan else std.math.clamp(ut, -lim, lim);
            const sig = 1 / (1 + @exp(-gc));
            const o = (row * (TOPK + 1) + j) * N + c;
            out[o] = gc * sig * uc * wt;
            // Each sum's error (and its bf16 rounding) reaches y scaled by y's slope in it.
            const slope_g = @abs(sig * (1 + gc * (1 - sig)) * uc * wt);
            mag[o] = (g[1] + @abs(g[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * slope_g * 2 + (up[1] + @abs(up[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * @abs(gc * sig * wt) * 2;
        };
    }

    /// Row `r` of the shared bank against `x`: the sum and its terms' magnitude.
    fn sharedDot(k: anytype, r: usize, x: []const f64, sum: Sum, t: []f64) [2]f64 {
        var mag: f64 = 0;
        for (0..k.shape.k) |i| {
            const w = sharedAt(k.in(3), k.in(4), r, i, k.shape.k);
            t[i] = x[i] * w;
            mag += @abs(x[i] * w);
        }
        return .{ sum.of(t[0..k.shape.k]), mag };
    }
};

/// The block's down half: `rows` decode rows over `Params.experts` routed mxfp4 experts plus the shared mxfp8 expert, y
/// rounded to bf16 once, then the hc expand.
const DownK = struct {
    pub const Params = struct { experts: usize = 8 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows < 1 or s.rows > max_rows or s.n == 0 or s.k == 0 or s.k % 32 != 0 or p.experts < TOPK or p.experts > 64) return null;
        const nc = downCols(s.k, s.n, HC) orelse return null;
        const tg = 32 * (TOPK + 1);
        var g = metal.Geometry{ .grid = .{ ci(s.n / nc * tg), ci(s.rows), 1 }, .tg = .{ tg, 1, 1 } };
        g.out(&.{ ci(s.rows), HC, ci(s.n) }, adt);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("HC", HC);
        g.int("NC", nc);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const x = try k.add(adt, &.{ R, TOPK + 1, K });
        const routed = try Fp4.add(k, &.{ p.experts, N }, K);
        const sw = try k.add(.uint32, &.{ N, K / 4 });
        const ss = try k.add(.uint8, &.{ N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        const res = try k.add(adt, &.{ R, HC, N });
        const post = try k.add(.float32, &.{ R, HC });
        const comb = try k.add(.float32, &.{ R, HC, HC });
        kit.uniform(rng, x, -2, 2);
        kit.uniform(rng, res, -3, 3);
        kit.uniform(rng, post, 0, 2);
        kit.uniform(rng, comb, 0, 0.5);
        // Distinct experts in a row; rows may share them.
        for (0..R) |r| {
            var used: [64]bool = @splat(false);
            for (inds[r * TOPK ..][0..TOPK]) |*v| {
                var e = rng.uintLessThan(usize, p.experts);
                while (used[e]) e = (e + 1) % p.experts;
                used[e] = true;
                v.* = @floatFromInt(e);
            }
        }
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        switch (f) {
            .random, .nonfinite => {
                try routed.random(rng, k.scratch());
                try fillShared(rng, sw, ss, N, K, f, perm, k.scratch());
                if (f == .nonfinite) kit.plantRows(x, R * (TOPK + 1), K);
            },
            .stress => {
                // Every slot's activations the same mirrored halves; post 1, comb 0: the output is the summed dots, exact.
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R * (TOPK + 1)) |i| @memcpy(x[i * K ..][0..K], x[0..K]);
                try routed.mirrored(rng, perm, k.scratch());
                try fillShared(rng, sw, ss, N, K, f, perm, k.scratch());
                @memset(post, 1);
                @memset(comb, 0);
            },
        }
    }

    pub fn count(_: Params, s: Shape) usize {
        return s.rows * HC * s.n;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const routed: Fp4 = .{ .w = k.in(1), .s = k.in(2), .k = K };
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        // y's one bf16 rounding, as a sum error: gamma(K) of the terms' magnitude covers an eighth-bit of the sum.
        const flip = 0x1p-8 / spec.gamma(@floatFromInt(K), u);
        var parts: [TOPK + 1]f64 = undefined;
        for (0..R) |r| for (0..N) |d| {
            var m: f64 = 0;
            for (0..TOPK) |s| {
                const e: usize = @intFromFloat(k.in(5)[r * TOPK + s]);
                const q = routed.dot(e * N + d, k.in(0)[(r * (TOPK + 1) + s) * K ..][0..K], sum, t);
                parts[s] = q[0];
                m += q[1];
            }
            const xs = k.in(0)[(r * (TOPK + 1) + TOPK) * K ..][0..K];
            var sm: f64 = 0;
            for (0..K) |i| {
                const term = xs[i] * sharedAt(k.in(3), k.in(4), d, i, K);
                t[i] = term;
                sm += @abs(term);
            }
            parts[TOPK] = sum.of(t[0..K]);
            m += sm;
            const tot = sum.of(&parts);
            const y = bf(tot);
            m += (@abs(tot) + @abs(y)) * flip;
            for (0..HC) |i| {
                const po = k.in(7)[r * HC + i];
                var acc = po * y;
                var cm: f64 = 0;
                for (0..HC) |j| {
                    const term = k.in(8)[(r * HC + j) * HC + i] * k.in(6)[(r * HC + j) * N + d];
                    acc += term;
                    cm += @abs(term);
                }
                out[(r * HC + i) * N + d] = acc;
                mag[(r * HC + i) * N + d] = @abs(po) * m + cm;
            }
        };
    }
};

/// Served shapes cut the output width to a few columns: each runs the same code at its own index; the reduction length
/// and the rows (R = 1..`max_rows`, over 8 experts so the rows share most of them) are the release's.
pub fn register(set: *kc.Set) !void {
    try kit.add(set, UpK, &up_l, .{}, .{
        .name = "dsv41 dec moe_fp4 up (mxfp4 routed + mxfp8 shared)",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = 3, .n = 17, .k = 5120 }, .{ .rows = max_rows, .n = 64, .k = 5120 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, DownK, &down_l, .{}, .{
        .name = "dsv41 dec moe_fp4 down (mxfp4 routed + mxfp8 shared, hc expand)",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 2304 }, .{ .rows = max_rows, .n = 64, .k = 2304 }, .{ .rows = 2, .n = 32, .k = 32 } },
    });
    try kit.add(set, UpPackedK, &up_packed_l, .{}, .{
        .name = "dsv41 dec moe_fp4 up packed (2-bit+escape e8m0 scales)",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = 3, .n = 17, .k = 5120 }, .{ .rows = max_rows, .n = 64, .k = 5120 } },
        .sums = .{ .f16 = 30, .bf16 = 30, .why = "a wrong sum's activation tends to 0, so a miss tops out near 1 / the bound" },
    });
    try kit.add(set, DownPackedK, &down_packed_l, .{}, .{
        .name = "dsv41 dec moe_fp4 down packed (2-bit+escape e8m0 scales, hc expand)",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 2304 }, .{ .rows = max_rows, .n = 64, .k = 2304 }, .{ .rows = 2, .n = 32, .k = 32 } },
    });
    try kit.add(set, UnpackK, &unpack_l, .{}, .{
        .name = "dsv41 e8m0 unpack (2-bit+escape scales -> uint8)",
        .accum = .none,
        .depth = depthOne,
        .out = .i8,
        .nan = .{ .stated = "integer E8M0 bytes in, integer E8M0 bytes out: no non-finite value exists; extreme bytes (0x00, 0xFF, dense escapes) unpack byte-exact" },
        .served = &.{ .{ .rows = 17, .n = 1, .k = 9 }, .{ .rows = 128, .n = 1, .k = 72 }, .{ .rows = 64, .n = 1, .k = 160 } },
    });
}

const UpPackedK = struct {
    pub const Params = UpK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        var g = UpK.geometry(p, s) orelse return null;
        const expert_scales = 2 * s.n * (s.k / 32);
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        // Re-order template args to match runUpPacked: R, K, N, TOPK, EXPERT_CODE_BYTES, BLOCKS_PER_EXPERT, T.
        g = .{ .grid = g.grid, .tg = g.tg };
        g.out(&.{ ci(s.rows), TOPK + 1, ci(s.n) }, adt);
        g.int("R", s.rows);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
        g.int("BLOCKS_PER_EXPERT", blocks_per_expert);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        const x = try k.add(adt, &.{ R, K });
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, x, -2, 2);
                if (f == .nonfinite) kit.plantRows(x, R, K);
            },
            .stress => {
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R) |row| UpK.mirrorRow(rng, x[row * K ..][0..K], perm);
            },
        }
        try fillRoutedPacked(k, f, rng, p.experts, 2 * N, K, perm);
        const sw = try k.add(.uint32, &.{ 2 * N, K / 4 });
        const ss = try k.add(.uint8, &.{ 2 * N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        const wts = try k.add(.float32, &.{ R, TOPK });
        const lim = try k.add(.float32, &.{1});
        kit.uniform(rng, wts, 0.05, 0.5);
        lim[0] = p.lim;
        for (0..R) |row| {
            var pool: [64]usize = undefined;
            for (pool[0..p.experts], 0..) |*e, i| e.* = i;
            rng.shuffle(usize, pool[0..p.experts]);
            for (0..TOPK) |j| inds[row * TOPK + j] = @floatFromInt(pool[j]);
        }
        try fillShared(rng, sw, ss, 2 * N, K, f, perm, k.scratch());
    }

    pub fn count(p: Params, s: Shape) usize {
        return UpK.count(p, s);
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const groups = K / 32;
        const expert_scales = 2 * N * groups;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        const scratch = k.scratch();
        const raw_s = try scratch.alloc(f64, p.experts * expert_scales);
        defer scratch.free(raw_s);
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            raw_s[e * expert_scales + pos] = @floatFromInt(packedScaleAt(k.in(2), k.in(3), k.in(4), k.in(5), e, pos, expert_code_bytes, blocks_per_expert));
        };
        const routed: Fp4 = .{ .w = k.in(1), .s = raw_s, .k = K };
        const t = try scratch.alloc(f64, K);
        defer scratch.free(t);
        const lim = k.in(10)[0];
        for (0..R) |row| for (0..TOPK + 1) |j| for (0..N) |c| {
            const x = k.in(0)[row * K ..][0..K];
            var g: [2]f64 = undefined;
            var up: [2]f64 = undefined;
            var wt: f64 = 1;
            if (j < TOPK) {
                const e: usize = @intFromFloat(k.in(8)[row * TOPK + j]);
                g = routed.dot(e * 2 * N + c, x, sum, t);
                up = routed.dot(e * 2 * N + N + c, x, sum, t);
                wt = k.in(9)[row * TOPK + j];
            } else {
                var sm0: f64 = 0;
                for (0..K) |i| {
                    const w = sharedAt(k.in(6), k.in(7), c, i, K);
                    t[i] = x[i] * w;
                    sm0 += @abs(t[i]);
                }
                g = .{ sum.of(t[0..K]), sm0 };
                var sm1: f64 = 0;
                for (0..K) |i| {
                    const w = sharedAt(k.in(6), k.in(7), N + c, i, K);
                    t[i] = x[i] * w;
                    sm1 += @abs(t[i]);
                }
                up = .{ sum.of(t[0..K]), sm1 };
            }
            const gt = bf(g[0]);
            const ut = bf(up[0]);
            const gc = kit.minN(gt, lim);
            const uc = if (std.math.isNan(ut)) kit.nan else std.math.clamp(ut, -lim, lim);
            const sig = 1 / (1 + @exp(-gc));
            const o = (row * (TOPK + 1) + j) * N + c;
            out[o] = gc * sig * uc * wt;
            const slope_g = @abs(sig * (1 + gc * (1 - sig)) * uc * wt);
            mag[o] = (g[1] + @abs(g[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * slope_g * 2 + (up[1] + @abs(up[0]) * 0x1p-8 / spec.gamma(@floatFromInt(K), u)) * @abs(gc * sig * wt) * 2;
        };
    }
};

const DownPackedK = struct {
    pub const Params = DownK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        const base = DownK.geometry(p, s) orelse return null;
        const nc = downCols(s.k, s.n, HC) orelse return null;
        const expert_scales = s.n * (s.k / 32);
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        var g = metal.Geometry{ .grid = base.grid, .tg = base.tg };
        g.out(&.{ ci(s.rows), HC, ci(s.n) }, adt);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("HC", HC);
        g.int("NC", nc);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
        g.int("BLOCKS_PER_EXPERT", blocks_per_expert);
        g.dtype("T", adt);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const perm = try k.scratch().alloc(usize, K / 2);
        defer k.scratch().free(perm);
        const x = try k.add(adt, &.{ R, TOPK + 1, K });
        switch (f) {
            .random, .nonfinite => {
                kit.uniform(rng, x, -2, 2);
                if (f == .nonfinite) kit.plantRows(x, R * (TOPK + 1), K);
            },
            .stress => {
                cv.mirroredX(rng, x[0..K], perm);
                for (1..R * (TOPK + 1)) |i| @memcpy(x[i * K ..][0..K], x[0..K]);
            },
        }
        try fillRoutedPacked(k, f, rng, p.experts, N, K, perm);
        const sw = try k.add(.uint32, &.{ N, K / 4 });
        const ss = try k.add(.uint8, &.{ N, K / 32 });
        const inds = try k.add(.uint32, &.{ R, TOPK });
        const res = try k.add(adt, &.{ R, HC, N });
        const post = try k.add(.float32, &.{ R, HC });
        const comb = try k.add(.float32, &.{ R, HC, HC });
        kit.uniform(rng, res, -3, 3);
        if (f == .stress) {
            @memset(post, 1);
            @memset(comb, 0);
        } else {
            kit.uniform(rng, post, 0, 2);
            kit.uniform(rng, comb, 0, 0.5);
        }
        for (0..R) |r| {
            var used: [64]bool = @splat(false);
            for (inds[r * TOPK ..][0..TOPK]) |*v| {
                var e = rng.uintLessThan(usize, p.experts);
                while (used[e]) e = (e + 1) % p.experts;
                used[e] = true;
                v.* = @floatFromInt(e);
            }
        }
        try fillShared(rng, sw, ss, N, K, f, perm, k.scratch());
    }

    pub fn count(p: Params, s: Shape) usize {
        return DownK.count(p, s);
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, sum: Sum) !void {
        const p = k.p;
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const groups = K / 32;
        const expert_scales = N * groups;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        const scratch = k.scratch();
        const raw_s = try scratch.alloc(f64, p.experts * expert_scales);
        defer scratch.free(raw_s);
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            raw_s[e * expert_scales + pos] = @floatFromInt(packedScaleAt(k.in(2), k.in(3), k.in(4), k.in(5), e, pos, expert_code_bytes, blocks_per_expert));
        };
        const routed: Fp4 = .{ .w = k.in(1), .s = raw_s, .k = K };
        const t = try scratch.alloc(f64, K);
        defer scratch.free(t);
        const flip = 0x1p-8 / spec.gamma(@floatFromInt(K), u);
        var parts: [TOPK + 1]f64 = undefined;
        for (0..R) |r| for (0..N) |d| {
            var m: f64 = 0;
            for (0..TOPK) |s| {
                const e: usize = @intFromFloat(k.in(8)[r * TOPK + s]);
                const q = routed.dot(e * N + d, k.in(0)[(r * (TOPK + 1) + s) * K ..][0..K], sum, t);
                parts[s] = q[0];
                m += q[1];
            }
            const xs = k.in(0)[(r * (TOPK + 1) + TOPK) * K ..][0..K];
            var sm: f64 = 0;
            for (0..K) |i| {
                const term = xs[i] * sharedAt(k.in(6), k.in(7), d, i, K);
                t[i] = term;
                sm += @abs(term);
            }
            parts[TOPK] = sum.of(t[0..K]);
            m += sm;
            const tot = sum.of(&parts);
            const y = bf(tot);
            m += (@abs(tot) + @abs(y)) * flip;
            for (0..HC) |i| {
                const po = k.in(10)[r * HC + i];
                var acc = po * y;
                var cm: f64 = 0;
                for (0..HC) |j| {
                    const term = k.in(11)[(r * HC + j) * HC + i] * k.in(9)[(r * HC + j) * N + d];
                    acc += term;
                    cm += @abs(term);
                }
                out[(r * HC + i) * N + d] = acc;
                mag[(r * HC + i) * N + d] = @abs(po) * m + cm;
            }
        };
    }
};

const UnpackK = struct {
    pub const Params = struct { experts: usize = 4 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.k == 0 or p.experts == 0) return null;
        const expert_scales = s.rows * s.k;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        const grid_x = (expert_code_bytes + 255) / 256 * 256;
        var g = metal.Geometry{ .grid = .{ ci(grid_x), ci(p.experts), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(p.experts), ci(s.rows), ci(s.k) }, .uint8);
        g.int("E", p.experts);
        g.int("EXPERT_SCALES", expert_scales);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
        g.int("BLOCKS_PER_EXPERT", blocks_per_expert);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const raw = try k.scratch().alloc(u8, p.experts * k.shape.rows * k.shape.k);
        defer k.scratch().free(raw);
        for (raw, 0..) |*b, i| {
            b.* = switch (f) {
                .stress => @as(u8, switch (i % 3) {
                    0 => 0x00,
                    1 => 127,
                    else => 0xFF,
                }),
                .nonfinite => if (i % 5 == 0)
                    @intCast(rng.uintLessThan(u32, 256))
                else
                    @as(u8, switch (i % 3) {
                        0 => 0x00,
                        1 => 127,
                        else => 0xFF,
                    }),
                .random => if (i % 17 == 0)
                    @intCast(rng.uintLessThan(u32, 256))
                else
                    @intCast(120 + rng.uintLessThan(u32, 3)),
            };
        }
        try addPackedScaleInputs(k, raw, p.experts, k.shape.rows, k.shape.k);
    }

    pub fn count(p: Params, s: Shape) usize {
        return p.experts * s.rows * s.k;
    }

    pub fn compute(k: anytype, out: []f64, mag: []f64, _: Sum) !void {
        const p = k.p;
        const expert_scales = k.shape.rows * k.shape.k;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            const v = packedScaleAt(k.in(0), k.in(1), k.in(2), k.in(3), e, pos, expert_code_bytes, blocks_per_expert);
            const idx = e * expert_scales + pos;
            out[idx] = @floatFromInt(@as(i8, @bitCast(v)));
            mag[idx] = 0;
        };
    }

    pub fn check(k: anytype, _: spec.Gate) !?[]const u8 {
        const p = k.p;
        const expert_scales = k.shape.rows * k.shape.k;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales;
        const out = k.outBytes();
        if (out.len != p.experts * expert_scales) return "output byte length mismatch";
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            const want = packedScaleAt(k.in(0), k.in(1), k.in(2), k.in(3), e, pos, expert_code_bytes, blocks_per_expert);
            if (out[e * expert_scales + pos] != want) return "unpacked E8M0 byte differs from host reference";
        };
        return null;
    }
};

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");
const device = @import("../../../mlx/device.zig");
const none: A = .{ .ctx = null };

/// A fixture layer whose routed experts are mxfp4, at the release's widths.
fn fp4Fixture(gpa: std.mem.Allocator) !*fixture.Fixture {
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true });
    const ly = fx.layer(20);
    try testing.expectEqual(params.QuantMode.mxfp4, ly.experts.gu.?.qp.mode);
    try testing.expectEqual(params.QuantMode.mxfp4, ly.experts.down.qp.mode);
    return fx;
}

/// Today's gate/up half: `routed`'s gather, clamped SwiGLU and weight, then the shared expert's quantized matmul and
/// SwiGLU: `[R, k + 1, N]`.
fn todaysUp(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, idx: A, wts: A) !A {
    const sgu = ly.shared_gu.?;
    const rows = dims(h2, 0);
    const topk = dims(idx, 1);
    const k = dims(h2, 1);
    const n = dims(ly.experts.gu.?.w, 1) / 2;
    const xe = try moe_up.reshape(sc, h2, &.{ ci(rows), 1, 1, ci(k) });
    var mat = ly.experts;
    if (mat.gu) |*gu| gu.* = try dsv41.materializeScales(sc, m, gu);
    const gt, const up = try dsv41.gateUp(sc, &mat, xe, none, idx, false);
    const routed = try moe_up.astype(sc, try moe_up.mul(sc, try dsv41.clampedSwiglu(sc, gt, up, m.cfg.dsv4_swiglu_limit), try moe_up.reshape(sc, wts, &.{ ci(rows), ci(topk), 1, 1 })), m.act);
    var y = mlx.mlx_array_new();
    const sy = try moe_up.own(sc, mlx.mlx_quantized_matmul(&y, h2, sgu.w, sgu.s, none, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", sc.s), y);
    const sh = try moe_up.astype(sc, try dsv41.clampedSwiglu(sc, try moe_up.sliceLast(sc, sy, 0, n), try moe_up.sliceLast(sc, sy, n, 2 * n), m.cfg.dsv4_swiglu_limit), m.act);
    return moe_up.concat(sc, &.{ try moe_up.reshape(sc, routed, &.{ ci(rows), ci(topk), ci(n) }), try moe_up.reshape(sc, sh, &.{ ci(rows), 1, ci(n) }) }, 1);
}

/// `bank` dequantized to f32 (`mode` with `bits`).
fn dequantF32(sc: *dsv41.Scope, w: A, s: A, bits: usize, mode: [*:0]const u8) !A {
    var d = mlx.mlx_array_new();
    return moe_up.own(sc, mlx.mlx_dequantize(&d, w, s, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(@intCast(bits)), mode, none, .{ .value = .float32, .has_value = true }, sc.s), d);
}

/// The gate/up activations from the dequantized banks (each expert against every row in f32, the picks and the SwiGLU
/// after): `[R, k + 1, N]`.
fn truthUp(gpa: std.mem.Allocator, sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, h2: A, ids: []const u32, wts: []const f32) ![]f32 {
    const gu = try dsv41.materializeScales(sc, m, &ly.experts.gu.?);
    const sgu = ly.shared_gu.?;
    const rows = dims(h2, 0);
    const topk = ids.len / rows;
    const n = dims(gu.w, 1) / 2;
    var xt = mlx.mlx_array_new();
    const x32 = try moe_up.own(sc, mlx.mlx_transpose(&xt, try moe_up.astype(sc, h2, .float32), sc.s), xt);
    var y = mlx.mlx_array_new();
    const yb = try dsv41.hostF32(try moe_up.own(sc, mlx.mlx_matmul(&y, try dequantF32(sc, gu.w, gu.s, 4, "mxfp4"), x32, sc.s), y)); // [E, 2N, R]
    defer gpa.free(yb);
    var ys = mlx.mlx_array_new();
    const yh = try dsv41.hostF32(try moe_up.own(sc, mlx.mlx_matmul(&ys, try dequantF32(sc, sgu.w, sgu.s, 8, "mxfp8"), x32, sc.s), ys)); // [2N, R]
    defer gpa.free(yh);
    const lim: f64 = m.cfg.dsv4_swiglu_limit;
    const out = try gpa.alloc(f32, rows * (topk + 1) * n);
    for (0..rows) |row| for (0..topk + 1) |j| for (0..n) |c| {
        const g: f64, const up: f64, const wt: f64 = if (j < topk) blk: {
            const e: usize = ids[row * topk + j];
            break :blk .{ yb[(e * 2 * n + c) * rows + row], yb[(e * 2 * n + n + c) * rows + row], wts[row * topk + j] };
        } else .{ yh[c * rows + row], yh[(n + c) * rows + row], 1 };
        const gc = @min(g, lim);
        const uc = std.math.clamp(up, -lim, lim);
        out[(row * (topk + 1) + j) * n + c] = @floatCast(gc / (1 + @exp(-gc)) * uc * wt);
    };
    return out;
}

test "dsv41 dec moe_fp4: gate/up over mxfp4 experts, rows 1 to a decode batch, against today's path and f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var prng = std.Random.DefaultPrng.init(0xf04);
    const topk = ly.top_k;
    const k = m.cfg.hidden_size;
    for ([_]usize{ 1, 2, 4, 6, 7, 12, 16 }) |rows| for ([_]moe_up.Routing{ .random, .shared_all, .disjoint }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h2 = try sc.keep(try fx.normal(&.{ ci(rows), ci(k) }, .bfloat16, 0, 1));
        var ids: [16 * 16]u32 = undefined;
        var ws: [16 * 16]f32 = undefined;
        moe_up.route(prng.random(), how, rows, topk, 16, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), ci(topk) }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), ci(topk) }, 2, .float32));
        const got = (try moeUp(&sc, m, kern, ly, h2, idx, wts)).?;
        const want = try todaysUp(&sc, m, ly, h2, idx, wts);
        const tr = try truthUp(gpa, &sc, m, ly, h2, ids[0 .. rows * topk], ws[0 .. rows * topk]);
        defer gpa.free(tr);
        const g = try dsv41.hostF32(got);
        defer gpa.free(g);
        const w = try dsv41.hostF32(want);
        defer gpa.free(w);
        var label: [64]u8 = undefined;
        try decode.expectNoWorse(try std.fmt.bufPrint(&label, "moe_fp4 up R={d} {s}", .{ rows, @tagName(how) }), g, w, tr);
        // A row of a launch equals its own one-row launch, bit for bit: a slot's greedy rounds never depend on its company.
        const gb = try moe_up.bitsOf(got);
        defer gpa.free(gb);
        const per = (topk + 1) * dims(got, 2);
        for (0..rows) |row| {
            var rs = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer rs.deinit();
            const one = (try moeUp(&rs, m, kern, ly, try moe_up.sliceRow(&rs, h2, row), try moe_up.sliceRow(&rs, idx, row), try moe_up.sliceRow(&rs, wts, row))).?;
            const ob = try moe_up.bitsOf(one);
            defer gpa.free(ob);
            try testing.expectEqualSlices(u16, ob, gb[row * per ..][0..per]);
        }
    };
}

/// Row `row` of `a` (`[R, ...]`) as `[1, ...]`.
fn rowOf(sc: *dsv41.Scope, a: A, row: usize) !A {
    const sh = mlx.getShape(a);
    var flat: usize = 1;
    for (sh[1..]) |d| flat *= @intCast(d);
    var shape: [4]c_int = undefined;
    shape[0] = 1;
    @memcpy(shape[1..sh.len], sh[1..]);
    return moe_up.reshape(sc, try moe_up.sliceRow(sc, try moe_up.reshape(sc, a, &.{ sh[0], ci(flat) }), row), shape[0..sh.len]);
}

/// Today's down half: the routed gather over the weighted activations, the shared down, `addShared` and `hcExpand`.
fn todaysDown(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, act: A, idx: A, x1: A, sp: *const dsv41.Split) !A {
    const rows = dims(act, 0);
    const topk = dims(idx, 1);
    const k = dims(act, 2);
    const d = dims(x1, 2);
    var rt = mlx.mlx_array_new();
    const routed_act = try moe_up.reshape(sc, try moe_up.own(sc, mlx.mlx_slice(&rt, act, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ ci(rows), ci(topk), ci(k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s), rt), &.{ ci(rows), ci(topk), 1, ci(k) });
    const dn_bank = try dsv41.materializeScales(sc, m, &ly.experts.down);
    const dn = try dsv41.gatherMm(sc, routed_act, &dn_bank, none, try moe_up.astype(sc, idx, .uint32), false);
    const routed_sum = try sc.sum(try moe_up.astype(sc, try moe_up.reshape(sc, dn, &.{ ci(rows), ci(topk), ci(d) }), .float32), 1, false);
    var st = mlx.mlx_array_new();
    const shared_act = try moe_up.reshape(sc, try moe_up.own(sc, mlx.mlx_slice(&st, act, &[_]c_int{ 0, ci(topk), 0 }, 3, &[_]c_int{ ci(rows), ci(topk + 1), ci(k) }, 3, &[_]c_int{ 1, 1, 1 }, 3, sc.s), st), &.{ ci(rows), ci(k) });
    const y = try dsv41.addShared(sc, m, routed_sum, try ly.shared[2].apply(sc, shared_act));
    return dsv41.hcExpand(sc, x1, y, sp);
}

/// The stream the down half makes from the dequantized banks, summed in float64: `[R, hc, N]`.
fn truthDown(gpa: std.mem.Allocator, sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, act: A, ids: []const u32, x1: A, sp: *const dsv41.Split) ![]f32 {
    const rows = dims(act, 0);
    const topk = dims(act, 1) - 1;
    const k = dims(act, 2);
    const n = dims(x1, 2);
    const hc = dims(x1, 1);
    const a = try dsv41.hostF32(act);
    defer gpa.free(a);
    const xs = try dsv41.hostF32(x1);
    defer gpa.free(xs);
    const post = try dsv41.hostF32(sp.post);
    defer gpa.free(post);
    const comb = try dsv41.hostF32(sp.comb);
    defer gpa.free(comb);
    const dn_bank = try dsv41.materializeScales(sc, m, &ly.experts.down);
    const bank = try dsv41.hostF32(try dequantF32(sc, dn_bank.w, dn_bank.s, 4, "mxfp4")); // [E, N, K]
    defer gpa.free(bank);
    const sbank = try dsv41.hostF32(try dequantF32(sc, ly.shared[2].w, ly.shared[2].s, 8, "mxfp8")); // [N, K]
    defer gpa.free(sbank);
    const out = try gpa.alloc(f32, rows * hc * n);
    const y = try gpa.alloc(f64, n);
    defer gpa.free(y);
    for (0..rows) |r| {
        for (y, 0..) |*v, c| {
            var s: f64 = 0;
            for (0..topk) |j| {
                const w = bank[(@as(usize, ids[r * topk + j]) * n + c) * k ..][0..k];
                const x = a[(r * (topk + 1) + j) * k ..][0..k];
                for (w, x) |wv, xv| s += @as(f64, wv) * xv;
            }
            const w = sbank[c * k ..][0..k];
            const x = a[(r * (topk + 1) + topk) * k ..][0..k];
            for (w, x) |wv, xv| s += @as(f64, wv) * xv;
            v.* = s;
        }
        for (0..hc) |h| for (0..n) |c| {
            var acc: f64 = 0;
            for (0..hc) |j| acc += @as(f64, comb[(r * hc + j) * hc + h]) * xs[(r * hc + j) * n + c];
            out[(r * hc + h) * n + c] = @floatCast(@as(f64, post[r * hc + h]) * y[c] + acc);
        };
    }
    return out;
}

test "dsv41 dec moe_fp4: down over mxfp4 experts, rows 1 to a decode batch, against today's path and f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var prng = std.Random.DefaultPrng.init(0xd04);
    const topk = ly.top_k;
    const inter = m.cfg.moe_intermediate_size;
    const hc = m.cfg.dsv4_hc_mult;
    for ([_]usize{ 1, 2, 4, 6, 7, 12, 16 }) |rows| for ([_]moe_up.Routing{ .random, .shared_all, .disjoint }) |how| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const act = try sc.keep(try fx.normal(&.{ ci(rows), ci(topk + 1), ci(inter) }, .bfloat16, 0, 0.5));
        var ids: [16 * 16]u32 = undefined;
        var ws: [16 * 16]f32 = undefined;
        moe_up.route(prng.random(), how, rows, topk, 16, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), ci(topk) }, 2, .uint32));
        const x1 = try sc.keep(try fx.stream(rows));
        const sp: dsv41.Split = .{ .pre = none, .post = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc) }, 0.05, 1.5)), .comb = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc), ci(hc) }, -0.5, 0.5)) };
        const got = (try moeDown(&sc, kern, ly, act, idx, x1, &sp)).?;
        const want = try todaysDown(&sc, m, ly, act, idx, x1, &sp);
        const tr = try truthDown(gpa, &sc, m, ly, act, ids[0 .. rows * topk], x1, &sp);
        defer gpa.free(tr);
        const g = try dsv41.hostF32(got);
        defer gpa.free(g);
        const w = try dsv41.hostF32(want);
        defer gpa.free(w);
        var label: [64]u8 = undefined;
        try decode.expectNoWorse(try std.fmt.bufPrint(&label, "moe_fp4 down R={d} {s}", .{ rows, @tagName(how) }), g, w, tr);
        const gb = try moe_up.bitsOf(got);
        defer gpa.free(gb);
        const per = hc * dims(got, 2);
        for (0..rows) |row| {
            var rs = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer rs.deinit();
            const sp1: dsv41.Split = .{ .pre = none, .post = try rowOf(&rs, sp.post, row), .comb = try rowOf(&rs, sp.comb, row) };
            const one = (try moeDown(&rs, kern, ly, try rowOf(&rs, act, row), try rowOf(&rs, idx, row), try rowOf(&rs, x1, row), &sp1)).?;
            const ob = try moe_up.bitsOf(one);
            defer gpa.free(ob);
            try testing.expectEqualSlices(u16, ob, gb[row * per ..][0..per]);
        }
    };
}

test "dsv41 dec moe_fp4: one Mac takes the launches up to a verify block, its compiled chain past it" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    const hc = m.cfg.dsv4_hc_mult;
    var ids: [16 * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [16 * 6]f32 = @splat(0.1);
    for ([_]usize{ decode.max_rows, decode.max_rows + 1 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
        const x1 = try sc.keep(try fx.stream(rows));
        const sp: dsv41.Split = .{ .pre = none, .post = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc) }, 0.05, 1.5)), .comb = try sc.keep(try fx.uniform(&.{ ci(rows), ci(hc), ci(hc) }, -0.5, 0.5)) };
        const y = try dsv41.ffnDecode(&sc, m, ly, h, idx, wts, x1, &sp);
        try testing.expectEqual(rows <= decode.max_rows, y != null);
    }
}

test "dsv41 dec moe_fp4: a tensor rank takes the launches up to the cap its group's plan carries, the chain past it" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 } });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    try testing.expectEqual(dsv41.tpMoeRowsWanted(), m.tp_moe_rows);
    var ids: [max_rows * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [max_rows * 6]f32 = @splat(0.1);
    for ([_]usize{ decode.max_rows, max_rows }) |cap| {
        m.tp_moe_rows = cap;
        for ([_]usize{ decode.max_rows, decode.max_rows + 1, max_rows }) |rows| {
            var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
            defer sc.deinit();
            const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
            const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
            const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
            const y = try dsv41.moeFused(&sc, m, ly, h, idx, wts);
            try testing.expectEqual(rows <= cap, y != null);
        }
    }
}

test "dsv41 dec moe_fp4: formats and shapes it does not serve are declined" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const k = m.cfg.hidden_size;
    var ids: [17 * 6]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i % 6);
    const ws: [17 * 6]f32 = @splat(0.1);
    var served: ?A = null;
    for ([_]usize{ 2, 17 }) |rows| {
        const h2 = try sc.keep(try fx.normal(&.{ ci(rows), ci(k) }, .bfloat16, 0, 1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), 6 }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), 6 }, 2, .float32));
        var ly = fx.layer(20).*;
        const out = try moeUp(&sc, m, kern, &ly, h2, idx, wts);
        if (rows == 2) served = out else try testing.expect(out == null); // more rows than a decode batch
        if (rows != 2) continue;
        ly.experts.gu.?.qp.mode = .affine;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        ly.experts.gu.?.qp.group_size = 64;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        ly.shared_gu.?.qp.mode = .affine;
        try testing.expect(try moeUp(&sc, m, kern, &ly, h2, idx, wts) == null);
        ly = fx.layer(20).*;
        try testing.expect(try moeUp(&sc, m, kern, &ly, try moe_up.astype(&sc, h2, .float32), idx, wts) == null); // an f32 stream
    }
    try testing.expect(served != null); // the unchanged layer is served: the declines above are the changes
}

test "dsv41 dec moe_fp4: the declared launches are the wrappers', byte for byte" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const kern = try build(10);
    defer kern.deinit();
    for ([_]usize{ 1, 2, decode.max_rows, max_rows }) |rows| {
        {
            const c = try a.create(kit.Case(UpK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &up_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 9, .k = 2048 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            const theirs = try runUp(&sc, .{ .up = kern.up, .down = kern.down, .up_packed = kern.up_packed, .down_packed = kern.down_packed, .lim = c.args[7] }, rows, 2048, 9, TOPK, c.args[0], c.args[1], c.args[2], c.args[3], c.args[4], c.args[5], c.args[6]);
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
        }
        {
            const c = try a.create(kit.Case(DownK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &down_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 64, .k = 256 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            var ly: dsv41.Layer = undefined;
            ly.experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = c.args[1], .s = c.args[2], .b = none, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } } };
            ly.shared[2] = .{ .w = c.args[3], .s = c.args[4], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
            const got = (try moeDown(&sc, kern, &ly, c.args[0], c.args[5], c.args[6], &.{ .pre = none, .post = c.args[7], .comb = c.args[8] })) orelse return error.Declined;
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), mine);
        }
        {
            const c = try a.create(kit.Case(UpPackedK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &up_packed_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 9, .k = 2048 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            const expert_scales: u32 = 2 * 9 * (2048 / 32);
            const ps: dsv41.e8m0_pack.PackedScales = .{
                .codes = c.args[2],
                .lut = c.args[3],
                .offsets = c.args[4],
                .escapes = c.args[5],
                .n_experts = 8,
                .rows = 18,
                .groups = 2048 / 32,
                .expert_scales = expert_scales,
                .expert_code_bytes = (expert_scales + 3) / 4,
                .blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales,
                .total_escapes = @intCast(mlx.mlx_array_size(c.args[5])),
            };
            const theirs = try runUpPacked(&sc, .{ .up = kern.up, .down = kern.down, .up_packed = kern.up_packed, .down_packed = kern.down_packed, .lim = c.args[10] }, rows, 2048, 9, TOPK, c.args[0], c.args[1], ps, c.args[6], c.args[7], c.args[8], c.args[9]);
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{theirs}), mine);
        }
        {
            const c = try a.create(kit.Case(DownPackedK));
            defer {
                c.deinit();
                a.destroy(c);
            }
            c.* = .init(a, &down_packed_l, .{});
            try testing.expect(try c.prepare(.{ .rows = rows, .n = 64, .k = 256 }, .random, 7));
            try c.run();
            const mine = try a.dupe(u8, c.rig.outputBytes());
            defer a.free(mine);
            var sc = dsv41.Scope.init(a, c.rig.stream());
            defer sc.deinit();
            const expert_scales: u32 = 64 * (256 / 32);
            const ps: dsv41.e8m0_pack.PackedScales = .{
                .codes = c.args[2],
                .lut = c.args[3],
                .offsets = c.args[4],
                .escapes = c.args[5],
                .n_experts = 8,
                .rows = 64,
                .groups = 256 / 32,
                .expert_scales = expert_scales,
                .expert_code_bytes = (expert_scales + 3) / 4,
                .blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales,
                .total_escapes = @intCast(mlx.mlx_array_size(c.args[5])),
            };
            var ly: dsv41.Layer = undefined;
            ly.experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = c.args[1], .s = none, .b = none, .packed_s = ps, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } } };
            ly.shared[2] = .{ .w = c.args[6], .s = c.args[7], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
            const got = (try moeDown(&sc, kern, &ly, c.args[0], c.args[8], c.args[9], &.{ .pre = none, .post = c.args[10], .comb = c.args[11] })) orelse return error.Declined;
            try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), mine);
        }
    }
    {
        const ukern = try dsv41.e8m0_pack.buildUnpack();
        defer _ = mlx.mlx_fast_metal_kernel_free(ukern);
        const c = try a.create(kit.Case(UnpackK));
        defer {
            c.deinit();
            a.destroy(c);
        }
        c.* = .init(a, &unpack_l, .{});
        try testing.expect(try c.prepare(.{ .rows = 128, .n = 1, .k = 72 }, .random, 7));
        try c.run();
        const mine = try a.dupe(u8, c.rig.outputBytes());
        defer a.free(mine);
        const expert_scales: u32 = 128 * 72;
        const ps: dsv41.e8m0_pack.PackedScales = .{
            .codes = c.args[0],
            .lut = c.args[1],
            .offsets = c.args[2],
            .escapes = c.args[3],
            .n_experts = 4,
            .rows = 128,
            .groups = 72,
            .expert_scales = expert_scales,
            .expert_code_bytes = (expert_scales + 3) / 4,
            .blocks_per_expert = (expert_scales + dsv41.e8m0_pack.block_scales - 1) / dsv41.e8m0_pack.block_scales,
            .total_escapes = @intCast(mlx.mlx_array_size(c.args[3])),
        };
        const got = try dsv41.e8m0_pack.unpackToArray(ukern, ps, c.rig.stream());
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqualSlices(u8, try c.rig.bytesOf(&.{got}), mine);
    }
}

test "dsv41 dec moe_fp4: the registered kernels pass the contract's gates 1-4" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(testing.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(testing.allocator, set.kernels.items, 0xc0de, &tally);
    try testing.expectEqual(@as(usize, 0), tally.problems());
}

// ── the ubench ──

/// The stream's width and the routed picks a row: the release's.
const bench_hidden = 4096;
/// Experts a bank holds and shared copies the steps rotate through: at a quarter width a bank is still 302 MB, past
/// the system cache, so every step reads its weights from DRAM.
const bench_experts = 128;
const bench_copies = 24;
const bench_steps = 64;

/// e8m0 bytes 120..127 (weights near 2^-4) of `shape`.
fn benchScales(shape: []const c_int, seed: u64) !A {
    const eb = try moe_up.randomBits(shape, 1, seed);
    defer _ = mlx.mlx_array_free(eb);
    const eight = mlx.mlx_array_new_data(&[_]u8{8}, &[_]c_int{1}, 1, .uint8);
    defer _ = mlx.mlx_array_free(eight);
    const base = mlx.mlx_array_new_data(&[_]u8{120}, &[_]c_int{1}, 1, .uint8);
    defer _ = mlx.mlx_array_free(base);
    var rem = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rem);
    try mlx.check(mlx.mlx_remainder(&rem, eb, eight, mlx.gpuStream()));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&o, rem, base, mlx.gpuStream()));
    return o;
}

/// e4m3 words with no NaN code (bit 6 of each byte clear) of `shape`.
fn benchE4m3(shape: []const c_int, seed: u64) !A {
    const raw = try moe_up.randomBits(shape, 4, seed);
    defer _ = mlx.mlx_array_free(raw);
    const mask = mlx.mlx_array_new_data(&[_]u32{0xBFBFBFBF}, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(mask);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_bitwise_and(&o, raw, mask, mlx.gpuStream()));
    return o;
}

/// One rank's MoE at the intermediate width `w` (2304 whole, 1152 at two ranks, 576 at four), one decode row: the two
/// launches over random banks, each step fed by the one before through a one-scalar add.
const FpBench = struct {
    gpa: std.mem.Allocator,
    w: usize,
    hc: usize,
    kern: Kernels,
    held: std.ArrayList(A) = .empty,
    gu: A = none,
    gs: A = none,
    dw: A = none,
    ds: A = none,
    sgu: [bench_copies][2]A = undefined,
    sdn: [bench_copies][2]A = undefined,
    ids: [bench_steps]A = undefined,
    wts: [bench_steps]A = undefined,
    x0: A = none,
    act0: A = none,
    x1: A = none,
    post: A = none,
    comb: A = none,
    zero: A = none,

    fn hold(b: *FpBench, a: A) !A {
        try b.held.append(b.gpa, a);
        return a;
    }

    fn init(gpa: std.mem.Allocator, w: usize, hc: usize) !*FpBench {
        const b = try gpa.create(FpBench);
        errdefer gpa.destroy(b);
        b.* = .{ .gpa = gpa, .w = w, .hc = hc, .kern = try build(10) };
        const H: c_int = bench_hidden;
        const W: c_int = @intCast(w);
        const E: c_int = bench_experts;
        b.gu = try b.hold(try moe_up.randomBits(&.{ E, 2 * W, @divExact(H, 8) }, 4, 1));
        b.gs = try b.hold(try benchScales(&.{ E, 2 * W, @divExact(H, 32) }, 2));
        b.dw = try b.hold(try moe_up.randomBits(&.{ E, H, @divExact(W, 8) }, 4, 3));
        b.ds = try b.hold(try benchScales(&.{ E, H, @divExact(W, 32) }, 4));
        for (&b.sgu, &b.sdn, 0..) |*g, *d, i| {
            g.* = .{ try b.hold(try benchE4m3(&.{ 2 * W, @divExact(H, 4) }, 100 + i)), try b.hold(try benchScales(&.{ 2 * W, @divExact(H, 32) }, 200 + i)) };
            d.* = .{ try b.hold(try benchE4m3(&.{ H, @divExact(W, 4) }, 300 + i)), try b.hold(try benchScales(&.{ H, @divExact(W, 32) }, 400 + i)) };
        }
        var prng = std.Random.DefaultPrng.init(42);
        const rnd = prng.random();
        for (&b.ids, &b.wts) |*idx, *wt| {
            var ids: [TOPK]u32 = undefined;
            var ws: [TOPK]f32 = undefined;
            for (0..TOPK) |j| {
                ids[j] = while (true) {
                    const e = rnd.uintLessThan(u32, bench_experts);
                    if (std.mem.indexOfScalar(u32, ids[0..j], e) == null) break e;
                };
                ws[j] = 0.05 + 0.3 * rnd.float(f32);
            }
            idx.* = try b.hold(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, TOPK }, 2, .uint32));
            wt.* = try b.hold(mlx.mlx_array_new_data(&ws, &[_]c_int{ 1, TOPK }, 2, .float32));
        }
        b.x0 = try b.hold(try normal(&.{ 1, H }, 0));
        b.act0 = try b.hold(try normal(&.{ 1, TOPK + 1, W }, 1));
        b.x1 = try b.hold(try normal(&.{ 1, @intCast(hc), H }, 2));
        var post: [32]f32 = undefined;
        var comb: [32 * 32]f32 = undefined;
        for (post[0..hc], 0..) |*p, i| p.* = 0.5 + 0.1 * @as(f32, @floatFromInt(i));
        for (comb[0 .. hc * hc], 0..) |*c, i| c.* = 1.0 / @as(f32, @floatFromInt(hc + i % 3));
        b.post = try b.hold(mlx.mlx_array_new_data(&post, &[_]c_int{ 1, @intCast(hc) }, 2, .float32));
        b.comb = try b.hold(mlx.mlx_array_new_data(&comb, &[_]c_int{ 1, @intCast(hc), @intCast(hc) }, 3, .float32));
        b.zero = try b.hold(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
        try moe_up.evalAll(b.held.items);
        return b;
    }

    fn normal(shape: []const c_int, seed: u64) !A {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 500 + seed));
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .bfloat16, 0, 1, key, mlx.gpuStream()));
        return o;
    }

    fn deinit(b: *FpBench) void {
        b.kern.deinit();
        for (b.held.items) |a| _ = mlx.mlx_array_free(a);
        b.held.deinit(b.gpa);
        b.gpa.destroy(b);
    }

    /// `base` plus zero times `prev`'s first value: the next step waits on the last without changing its input.
    fn dep(sc: *dsv41.Scope, base: A, prev: A, zero: A) !A {
        const first = try sc.slice(try sc.reshape(prev, &.{-1}), 0, 0, 1);
        return sc.astype(try sc.add(base, try sc.mul(try sc.astype(first, .float32), zero)), .bfloat16);
    }

    /// Bytes the gate/up launch's weights read: six experts' 2w rows and the shared expert's, codes and scales. The
    /// down launch reads half that (`hidden` rows of w inputs).
    fn upBytes(b: *const FpBench) f64 {
        const fp4: f64 = @floatFromInt(2 * b.w * bench_hidden / 2 + 2 * b.w * bench_hidden / 32);
        const fp8: f64 = @floatFromInt(2 * b.w * bench_hidden + 2 * b.w * bench_hidden / 32);
        return TOPK * fp4 + fp8;
    }
};

const UpCtx = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *UpCtx, i: usize) !A {
        const b = c.b;
        const s = b.sgu[i % bench_copies];
        c.prev = try runUp(c.sc, b.kern, 1, bench_hidden, b.w, TOPK, try FpBench.dep(c.sc, b.x0, c.prev, b.zero), b.gu, b.gs, s[0], s[1], b.ids[i % bench_steps], b.wts[i % bench_steps]);
        return c.prev;
    }
};

const DownCtx = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *DownCtx, i: usize) !A {
        const b = c.b;
        const s = b.sdn[i % bench_copies];
        const nc = downCols(b.w, bench_hidden, b.hc).?;
        c.prev = try runDown(c.sc, b.kern, 1, b.w, bench_hidden, b.hc, nc, TOPK, try FpBench.dep(c.sc, b.act0, c.prev, b.zero), b.dw, b.ds, s[0], s[1], b.ids[i % bench_steps], b.x1, b.post, b.comb);
        return c.prev;
    }
};

/// The dependency op alone, which both launches' chains carry.
const DepOnly = struct {
    b: *FpBench,
    sc: *dsv41.Scope,
    prev: A,
    pub fn step(c: *DepOnly, _: usize) !A {
        c.prev = try FpBench.dep(c.sc, c.b.x0, c.prev, c.b.zero);
        return c.prev;
    }
};

test "dsv41 dec moe_fp4: ubench, one row at widths 2304 1152 576, hc 4 and 1 (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]usize{ 2304, 1152, 576 }) |w| for ([_]usize{ 4, 1 }) |hc| {
        const b = try FpBench.init(gpa, w, hc);
        defer b.deinit();
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var dep: DepOnly = .{ .b = b, .sc = &sc, .prev = b.x0 };
        var up: UpCtx = .{ .b = b, .sc = &sc, .prev = b.x0 };
        var down: DownCtx = .{ .b = b, .sc = &sc, .prev = b.x0 };
        const first_ms = try moe_up.firstCallMs(&up) + try moe_up.firstCallMs(&down);
        const dep_us = try moe_up.deviceUs(&dep, bench_steps);
        var up_us: f64 = std.math.inf(f64);
        var down_us: f64 = std.math.inf(f64);
        for (0..3) |_| {
            up_us = @min(up_us, try moe_up.deviceUs(&up, bench_steps) - dep_us);
            down_us = @min(down_us, try moe_up.deviceUs(&down, bench_steps) - dep_us);
        }
        const up_floor = b.upBytes() / decode.stream_bytes_per_us;
        std.debug.print("[dec-ubench] moe_fp4 w={d} hc={d} R=1 (dependency op {d:.1} us taken off, first calls {d:.0} ms): up {d:.1} us ({d:.0}% of floor {d:.1}), down {d:.1} us ({d:.0}% of floor {d:.1})\n", .{ w, hc, dep_us, first_ms, up_us, 100 * up_floor / up_us, up_floor, down_us, 50 * up_floor / down_us, up_floor / 2 });
    };
}

test "dsv41 dec moe_fp4: a load takes the plan's row cap over this GPU's own, NAX or not, and 9 rows follow it" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    // The other kind of GPU's cap must win over this one's (9 rows straddle the two), or the ranks sum two dtypes.
    const cap = dsv41.tpMoeRowsFor(!device.naxAvailable());
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 }, .tp_moe_rows = cap });
    defer fx.deinit();
    try testing.expectEqual(cap, fx.m.tp_moe_rows);
    var prng = std.Random.DefaultPrng.init(3);
    for ([_]usize{ 8, 9 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var ids: [max_rows * TOPK]u32 = undefined;
        var ws: [max_rows * TOPK]f32 = undefined;
        moe_up.route(prng.random(), .random, rows, TOPK, 8, &ids, &ws);
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(fx.m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const y = try dsv41.moeFused(&sc, fx.m, fx.layer(20), h, idx, wts);
        try testing.expectEqual(rows <= cap, y != null);
    }
}

/// One rank's MoE over `rows` rows as `tpFfn` runs it: the launches (`moeFused`), the routed and shared chain
/// (`moePartial`), or the dependency op alone; each step fed by the one before.
const RowsCtx = struct {
    sc: *dsv41.Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    what: enum { launches, chain, dependency },
    h: A,
    zero: A,
    idx: []const A,
    wts: []const A,
    prev: A,

    pub fn step(c: *RowsCtx, i: usize) !A {
        const h = try FpBench.dep(c.sc, c.h, c.prev, c.zero);
        const idx = c.idx[i % c.idx.len];
        const wts = c.wts[i % c.wts.len];
        c.prev = switch (c.what) {
            .dependency => h,
            .launches => (try dsv41.moeFused(c.sc, c.m, c.ly, h, idx, wts)).?,
            .chain => try dsv41.moePartial(c.sc, c.m, c.ly, h, idx, wts),
        };
        return c.prev;
    }
};

test "dsv41 dec moe_fp4: ubench, rows 1 to a decode batch on one rank of two, the launches against the routed chain (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    // Every row count the launches take, past the 8 a non-NAX rank keeps: the comparison that sets that cap.
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 384, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 }, .tp_moe_rows = max_rows });
    defer fx.deinit();
    const m = fx.m;
    const ly = fx.layer(20);
    var prng = std.Random.DefaultPrng.init(7);
    for ([_]usize{ 1, 4, 6, 7, 8, 12, 16 }) |rows| {
        var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        var idx: [bench_steps]A = undefined;
        var wts: [bench_steps]A = undefined;
        for (&idx, &wts) |*i, *w| {
            var ids: [max_rows * TOPK]u32 = undefined;
            var ws: [max_rows * TOPK]f32 = undefined;
            moe_up.route(prng.random(), .random, rows, TOPK, 384, &ids, &ws);
            i.* = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
            w.* = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        }
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const zero = try sc.keep(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
        var ctx: [3]RowsCtx = undefined;
        for (&ctx, [_]@FieldType(RowsCtx, "what"){ .launches, .chain, .dependency }) |*c, what|
            c.* = .{ .sc = &sc, .m = m, .ly = ly, .what = what, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        const first_ms = try moe_up.firstCallMs(&ctx[0]);
        _ = try moe_up.firstCallMs(&ctx[1]);
        const dep_us = try moe_up.deviceUs(&ctx[2], bench_steps);
        var f_us: f64 = std.math.inf(f64);
        var c_us: f64 = std.math.inf(f64);
        for (0..3) |_| {
            f_us = @min(f_us, try moe_up.deviceUs(&ctx[0], bench_steps) - dep_us);
            c_us = @min(c_us, try moe_up.deviceUs(&ctx[1], bench_steps) - dep_us);
        }
        std.debug.print("[dec-ubench] moe_fp4 rows R={d} (rank 0 of 2, 384 experts; dependency op {d:.1} us taken off, first launches {d:.0} ms): launches {d:.1} us, routed chain {d:.1} us ({d:.2}x)\n", .{ rows, dep_us, first_ms, f_us, c_us, c_us / f_us });
    }
}

test "dsv41 dec moe_fp4: packed scales match raw scales bit for bit across R=1..max_rows, routed, and prefill" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fp4Fixture(gpa);
    defer fx.deinit();
    const m = fx.m;
    const base_ly = fx.layer(20).*;
    const kern = try build(m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();

    var mat_sc = dsv41.Scope.init(gpa, m.s);
    defer mat_sc.deinit();

    // Build explicit raw and packed views of the same weights (independent of whether fuseExperts auto-packed them).
    var ly_raw = base_ly;
    ly_raw.experts.gu = try dsv41.materializeScales(&mat_sc, m, &base_ly.experts.gu.?);
    ly_raw.experts.down = try dsv41.materializeScales(&mat_sc, m, &base_ly.experts.down);
    ly_raw.experts.views = null;

    var ly_packed = ly_raw;
    const gu_ps = (try dsv41.e8m0_pack.packArray(gpa, ly_raw.experts.gu.?.s, m.s, false)) orelse return error.ExpectedPacked;
    defer gu_ps.free();
    const dn_ps = (try dsv41.e8m0_pack.packArray(gpa, ly_raw.experts.down.s, m.s, false)) orelse return error.ExpectedPacked;
    defer dn_ps.free();
    ly_packed.experts.gu.?.s = none;
    ly_packed.experts.gu.?.packed_s = gu_ps;
    ly_packed.experts.down.s = none;
    ly_packed.experts.down.packed_s = dn_ps;
    const gu_view = try gu_ps.oneExpertView(m.s);
    defer gu_view.free();
    const dn_view = try dn_ps.oneExpertView(m.s);
    defer dn_view.free();
    if (base_ly.experts.views) |v| {
        var pv = v;
        pv[0].s = none;
        pv[0].packed_s = gu_view;
        pv[1].s = none;
        pv[1].packed_s = dn_view;
        ly_packed.experts.views = pv;
    }

    // Bar: unmaterialized packed bank must fail closed in gatherMm rather than treating null scales as dense.
    {
        var gsc = dsv41.Scope.init(gpa, m.s);
        defer gsc.deinit();
        const x1 = try gsc.keep(try fx.normal(&.{ 1, 1, 1, ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const id1 = try gsc.keep(mlx.mlx_array_new_data(&[_]u32{0}, &[_]c_int{ 1, 1 }, 2, .uint32));
        try testing.expectError(error.PackedScalesUnmaterialized, dsv41.gatherMm(&gsc, x1, &ly_packed.experts.gu.?, none, id1, false));
    }

    var prng = std.Random.DefaultPrng.init(42);
    // Bar: packed decode up, down, and routed fallback must be bit-identical to raw uint8 across single-row, verify, and max_rows batches.
    for ([_]usize{ 1, 2, decode.max_rows, max_rows }) |rows| {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        var ids: [max_rows * TOPK]u32 = undefined;
        var ws: [max_rows * TOPK]f32 = undefined;
        moe_up.route(prng.random(), .random, rows, TOPK, 16, &ids, &ws);
        const h = try sc.keep(try fx.normal(&.{ ci(rows), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const x1 = try sc.keep(try fx.normal(&.{ ci(rows), ci(HC), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const post = try sc.keep(try fx.normal(&.{ ci(rows), ci(HC) }, .float32, 0.5, 0.2));
        const comb = try sc.keep(try fx.normal(&.{ ci(rows), ci(HC), ci(HC) }, .float32, 0.25, 0.1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        const sp: dsv41.Split = .{ .pre = none, .post = post, .comb = comb };

        const act_raw = (try moeUp(&sc, m, kern, &ly_raw, h, idx, wts)) orelse return error.Declined;
        const act_pk = (try moeUp(&sc, m, kern, &ly_packed, h, idx, wts)) orelse return error.Declined;
        const y_raw = (try moeDown(&sc, kern, &ly_raw, act_raw, idx, x1, &sp)) orelse return error.Declined;
        const y_pk = (try moeDown(&sc, kern, &ly_packed, act_pk, idx, x1, &sp)) orelse return error.Declined;
        const r_raw = try dsv41.routed(&sc, m, &ly_raw, h, idx, wts);
        const r_pk = try dsv41.routed(&sc, m, &ly_packed, h, idx, wts);

        try mlx.check(mlx.mlx_array_eval(act_raw));
        try mlx.check(mlx.mlx_array_eval(act_pk));
        try mlx.check(mlx.mlx_array_eval(y_raw));
        try mlx.check(mlx.mlx_array_eval(y_pk));
        try mlx.check(mlx.mlx_array_eval(r_raw));
        try mlx.check(mlx.mlx_array_eval(r_pk));

        const act_n = mlx.mlx_array_size(act_raw);
        const y_n = mlx.mlx_array_size(y_raw);
        const r_n = mlx.mlx_array_size(r_raw);
        try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(act_raw).?[0..act_n], mlx.mlx_array_data_bfloat16(act_pk).?[0..act_n]);
        try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(y_raw).?[0..y_n], mlx.mlx_array_data_bfloat16(y_pk).?[0..y_n]);
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(r_raw).?[0..r_n], mlx.mlx_array_data_float32(r_pk).?[0..r_n]);
    }

    // Bar: wide prefill (R > region_rows -> moePrefill) must be bit-identical between raw and packed scales.
    {
        defer m.layers[20] = base_ly;
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        const h_wide = try sc.keep(try fx.normal(&.{ ci(max_rows + 1), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        m.layers[20] = ly_raw;
        const p_raw = try dsv41.moe(&sc, m, 20, h_wide, none);
        try mlx.check(mlx.mlx_array_eval(p_raw));
        m.layers[20] = ly_packed;
        const p_pk = try dsv41.moe(&sc, m, 20, h_wide, none);
        try mlx.check(mlx.mlx_array_eval(p_pk));
        const p_n = mlx.mlx_array_size(p_raw);
        try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(p_raw).?[0..p_n], mlx.mlx_array_data_bfloat16(p_pk).?[0..p_n]);
    }

    // Bar: mixed banks (only GU packed or only Down packed) and non-4-divisible TP down tails (g=18, 9) match raw bit-for-bit.
    {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        var ids: [TOPK]u32 = .{ 0, 1, 2, 3, 4, 5 };
        var ws: [TOPK]f32 = @splat(1.0 / 6.0);
        const h = try sc.keep(try fx.normal(&.{ 1, ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const x1 = try sc.keep(try fx.normal(&.{ 1, ci(HC), ci(m.cfg.hidden_size) }, .bfloat16, 0, 1));
        const post = try sc.keep(try fx.normal(&.{ 1, ci(HC) }, .float32, 0.5, 0.2));
        const comb = try sc.keep(try fx.normal(&.{ 1, ci(HC), ci(HC) }, .float32, 0.25, 0.1));
        const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, TOPK }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ 1, TOPK }, 2, .float32));
        const sp: dsv41.Split = .{ .pre = none, .post = post, .comb = comb };

        var ly_mix_gu = ly_raw;
        ly_mix_gu.experts.gu = ly_packed.experts.gu;
        var ly_mix_dn = ly_raw;
        ly_mix_dn.experts.down = ly_packed.experts.down;
        const a_ref = (try moeUp(&sc, m, kern, &ly_raw, h, idx, wts)) orelse return error.Declined;
        const y_ref = (try moeDown(&sc, kern, &ly_raw, a_ref, idx, x1, &sp)) orelse return error.Declined;
        const a_m1 = (try moeUp(&sc, m, kern, &ly_mix_gu, h, idx, wts)) orelse return error.Declined;
        const y_m1 = (try moeDown(&sc, kern, &ly_mix_gu, a_m1, idx, x1, &sp)) orelse return error.Declined;
        const a_m2 = (try moeUp(&sc, m, kern, &ly_mix_dn, h, idx, wts)) orelse return error.Declined;
        const y_m2 = (try moeDown(&sc, kern, &ly_mix_dn, a_m2, idx, x1, &sp)) orelse return error.Declined;
        try dsv41.evalAll(&.{ y_ref, y_m1, y_m2 });
        const yn = mlx.mlx_array_size(y_ref);
        try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(y_ref).?[0..yn], mlx.mlx_array_data_bfloat16(y_m1).?[0..yn]);
        try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(y_ref).?[0..yn], mlx.mlx_array_data_bfloat16(y_m2).?[0..yn]);

        for ([_]usize{ 18, 9 }) |groups| {
            const k_tp = groups * 32;
            const n_tp: usize = 64;
            const nc_tp = downCols(k_tp, n_tp, HC) orelse return error.Declined;
            const w_tp = try sc.keep(try moe_up.randomBits(&.{ 8, ci(n_tp), ci(k_tp / 8) }, 4, 700 + groups));
            const s_tp = try sc.keep(try benchScales(&.{ 8, ci(n_tp), ci(groups) }, 800 + groups));
            const sw_tp = try sc.keep(try benchE4m3(&.{ ci(n_tp), ci(k_tp / 4) }, 900 + groups));
            const ss_tp = try sc.keep(try benchScales(&.{ ci(n_tp), ci(groups) }, 950 + groups));
            const act_tp = try sc.keep(try fx.normal(&.{ 1, TOPK + 1, ci(k_tp) }, .bfloat16, 0, 1));
            const x1_tp = try sc.keep(try fx.normal(&.{ 1, ci(HC), ci(n_tp) }, .bfloat16, 0, 1));
            const ps_tp = (try dsv41.e8m0_pack.packArray(gpa, s_tp, m.s, false)) orelse return error.ExpectedPacked;
            defer ps_tp.free();
            const yr = try runDown(&sc, kern, 1, k_tp, n_tp, HC, nc_tp, TOPK, act_tp, w_tp, s_tp, sw_tp, ss_tp, idx, x1_tp, post, comb);
            const yp = try runDownPacked(&sc, kern, 1, k_tp, n_tp, HC, nc_tp, TOPK, act_tp, w_tp, ps_tp, sw_tp, ss_tp, idx, x1_tp, post, comb);
            try dsv41.evalAll(&.{ yr, yp });
            const n_out = mlx.mlx_array_size(yr);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(yr).?[0..n_out], mlx.mlx_array_data_bfloat16(yp).?[0..n_out]);
        }
    }
}

test "dsv41 dec moe_fp4: ubench packed vs raw scales on release shape (DSV41_DEC_UBENCH)" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const s = mlx.gpuStream();
    const d: usize = 5120;
    const inter: usize = 2304;
    const n_exp: usize = 384;
    const steps: usize = 32;
    const kern = try build(10);
    defer kern.deinit();
    const ukern = try dsv41.e8m0_pack.buildUnpack();
    defer _ = mlx.mlx_fast_metal_kernel_free(ukern);

    // Release-shape MXFP4 routed banks (5120 x 2304 x 384) + MXFP8 shared expert.
    const gu_w = try moe_up.randomBits(&.{ ci(n_exp), ci(2 * inter), ci(d / 8) }, 4, 101);
    defer _ = mlx.mlx_array_free(gu_w);
    const dn_w = try moe_up.randomBits(&.{ ci(n_exp), ci(d), ci(inter / 8) }, 4, 102);
    defer _ = mlx.mlx_array_free(dn_w);
    const sgu_w = try moe_up.randomBits(&.{ ci(2 * inter), ci(d / 4) }, 4, 103);
    defer _ = mlx.mlx_array_free(sgu_w);
    const sgu_s = try benchScales(&.{ ci(2 * inter), ci(d / 32) }, 104);
    defer _ = mlx.mlx_array_free(sgu_s);
    const sdn_w = try moe_up.randomBits(&.{ ci(d), ci(inter / 4) }, 4, 105);
    defer _ = mlx.mlx_array_free(sdn_w);
    const sdn_s = try benchScales(&.{ ci(d), ci(inter / 32) }, 106);
    defer _ = mlx.mlx_array_free(sdn_s);

    // Dominant-3 E8M0 distribution on experts 0..382 and a high-escape outlier on expert 383.
    const gu_sc_len = n_exp * 2 * inter * (d / 32);
    const dn_sc_len = n_exp * d * (inter / 32);
    const gu_raw_buf = try gpa.alloc(u8, gu_sc_len);
    defer gpa.free(gu_raw_buf);
    const dn_raw_buf = try gpa.alloc(u8, dn_sc_len);
    defer gpa.free(dn_raw_buf);
    var prng = std.Random.DefaultPrng.init(2026);
    const rng = prng.random();
    const gu_per = 2 * inter * (d / 32);
    const dn_per = d * (inter / 32);
    for (0..n_exp) |e| {
        const is_outlier = (e == n_exp - 1);
        const gu_esc_mod: usize = if (is_outlier) 24 else 4300;
        const dn_esc_mod: usize = if (is_outlier) 9 else 4300;
        for (gu_raw_buf[e * gu_per ..][0..gu_per], 0..) |*b, i| {
            b.* = if (i % gu_esc_mod == 0) @intCast(114 + rng.uintLessThan(u32, 16)) else @intCast(120 + rng.uintLessThan(u32, 3));
        }
        for (dn_raw_buf[e * dn_per ..][0..dn_per], 0..) |*b, i| {
            b.* = if (i % dn_esc_mod == 0) @intCast(114 + rng.uintLessThan(u32, 16)) else @intCast(120 + rng.uintLessThan(u32, 3));
        }
    }
    const gu_s_raw = mlx.mlx_array_new_data(gu_raw_buf.ptr, &[_]c_int{ ci(n_exp), ci(2 * inter), ci(d / 32) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(gu_s_raw);
    const dn_s_raw = mlx.mlx_array_new_data(dn_raw_buf.ptr, &[_]c_int{ ci(n_exp), ci(d), ci(inter / 32) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(dn_s_raw);
    const gu_ps = (try dsv41.e8m0_pack.packArray(gpa, gu_s_raw, s, true)) orelse return error.ExpectedPacked;
    defer gu_ps.free();
    const dn_ps = (try dsv41.e8m0_pack.packArray(gpa, dn_s_raw, s, true)) orelse return error.ExpectedPacked;
    defer dn_ps.free();
    const gu_pv = try gu_ps.oneExpertView(s);
    defer gu_pv.free();
    const dn_pv = try dn_ps.oneExpertView(s);
    defer dn_pv.free();
    var gu_w_v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&gu_w_v, gu_w, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(2 * inter), ci(d / 8) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    defer _ = mlx.mlx_array_free(gu_w_v);
    var dn_w_v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&dn_w_v, dn_w, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(d), ci(inter / 8) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    defer _ = mlx.mlx_array_free(dn_w_v);
    var gu_s_v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&gu_s_v, gu_s_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(2 * inter), ci(d / 32) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    defer _ = mlx.mlx_array_free(gu_s_v);
    var dn_s_v = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&dn_s_v, dn_s_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(d), ci(inter / 32) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    defer _ = mlx.mlx_array_free(dn_s_v);
    try dsv41.evalAll(&.{ gu_w, dn_w, sgu_w, sgu_s, sdn_w, sdn_s, gu_s_raw, dn_s_raw, gu_ps.codes, gu_ps.lut, gu_ps.offsets, gu_ps.escapes, dn_ps.codes, dn_ps.lut, dn_ps.offsets, dn_ps.escapes });

    const nc = downCols(inter, d, HC).?;
    const raw_mib = (@as(f64, @floatFromInt(gu_sc_len + dn_sc_len))) / (1024.0 * 1024.0);
    const pk_mib = (@as(f64, @floatFromInt(gu_ps.packedBytes() + dn_ps.packedBytes()))) / (1024.0 * 1024.0);
    std.debug.print("[e8m0-ubench] 1 full layer scales: raw {d:.2} MiB -> packed {d:.2} MiB (-{d:.2} MiB, -{d:.2}%)\n", .{
        raw_mib,
        pk_mib,
        raw_mib - pk_mib,
        100.0 * (raw_mib - pk_mib) / raw_mib,
    });

    // Measure warm unpack latency for full layer (405 MiB raw).
    {
        const w_gu = try dsv41.e8m0_pack.unpackToArray(ukern, gu_ps, s);
        const w_dn = try dsv41.e8m0_pack.unpackToArray(ukern, dn_ps, s);
        try dsv41.evalAll(&.{ w_gu, w_dn });
        _ = mlx.mlx_array_free(w_gu);
        _ = mlx.mlx_array_free(w_dn);
        const t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..6) |_| {
            const unp_gu = try dsv41.e8m0_pack.unpackToArray(ukern, gu_ps, s);
            const unp_dn = try dsv41.e8m0_pack.unpackToArray(ukern, dn_ps, s);
            try dsv41.evalAll(&.{ unp_gu, unp_dn });
            _ = mlx.mlx_array_free(unp_gu);
            _ = mlx.mlx_array_free(unp_dn);
        }
        const dt_ms = @as(f64, @floatFromInt(t0.untilNow(std.Io.Threaded.global_single_threaded.io(), .awake).toNanoseconds())) / 6e6;
        std.debug.print("[e8m0-ubench] full-layer Metal unpack (GU+Down 405 MiB): {d:.2} ms/layer\n", .{dt_ms});
    }

    const Mode = enum { typical, outlier };
    for ([_]Mode{ .typical, .outlier }) |mode| for ([_]usize{ 1, 6 }) |rows| {
        var sc = dsv41.Scope.init(gpa, s);
        defer sc.deinit();
        var idx: [steps]A = undefined;
        var wts: [steps]A = undefined;
        for (&idx, &wts) |*ia, *wa| {
            var ids: [6 * TOPK]u32 = undefined;
            var ws: [6 * TOPK]f32 = undefined;
            if (mode == .outlier) {
                @memset(ids[0 .. rows * TOPK], @intCast(n_exp - 1));
                @memset(ws[0 .. rows * TOPK], 1.0 / @as(f32, @floatFromInt(TOPK)));
            } else {
                moe_up.route(rng, .random, rows, TOPK, n_exp - 1, &ids, &ws);
            }
            ia.* = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ ci(rows), TOPK }, 2, .uint32));
            wa.* = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), TOPK }, 2, .float32));
        }
        var x_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&x_arr, &[_]c_int{ ci(rows), ci(d) }, 2, .bfloat16, 0.0, 0.5, none, s));
        const x = try sc.keep(x_arr);
        var x1_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&x1_arr, &[_]c_int{ ci(rows), ci(HC), ci(d) }, 3, .bfloat16, 0.0, 0.5, none, s));
        const x1 = try sc.keep(x1_arr);
        var post_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&post_arr, &[_]c_int{ ci(rows), ci(HC) }, 2, .float32, s));
        const post = try sc.keep(post_arr);
        var comb_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&comb_arr, &[_]c_int{ ci(rows), ci(HC), ci(HC) }, 3, .float32, s));
        const comb = try sc.keep(comb_arr);
        try dsv41.evalAll(&.{ x, x1, post, comb });

        // Warmup + verify bit-exact parity before timing.
        {
            const a0 = try runUp(&sc, kern, rows, d, inter, TOPK, x, gu_w_v, gu_s_v, sgu_w, sgu_s, idx[0], wts[0]);
            const a1 = try runUpPacked(&sc, kern, rows, d, inter, TOPK, x, gu_w_v, gu_pv, sgu_w, sgu_s, idx[0], wts[0]);
            const y0 = try runDown(&sc, kern, rows, inter, d, HC, nc, TOPK, a0, dn_w_v, dn_s_v, sdn_w, sdn_s, idx[0], x1, post, comb);
            const y1 = try runDownPacked(&sc, kern, rows, inter, d, HC, nc, TOPK, a1, dn_w_v, dn_pv, sdn_w, sdn_s, idx[0], x1, post, comb);
            try dsv41.evalAll(&.{ a0, a1, y0, y1 });
            const n_y = mlx.mlx_array_size(y0);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(y0).?[0..n_y], mlx.mlx_array_data_bfloat16(y1).?[0..n_y]);
        }

        // Interleaved A/B/B/A/A/B timing (3 replicates per arm).
        const order = [_]u8{ 0, 1, 1, 0, 0, 1 };
        var raw_us: [3]f64 = undefined;
        var pk_us: [3]f64 = undefined;
        var ri: usize = 0;
        var pi: usize = 0;
        for (order) |arm| {
            var tsc = dsv41.Scope.init(gpa, s);
            defer tsc.deinit();
            const t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
            var last: A = x1;
            for (0..steps) |st| {
                const a = if (arm == 0)
                    try runUp(&tsc, kern, rows, d, inter, TOPK, x, gu_w_v, gu_s_v, sgu_w, sgu_s, idx[st], wts[st])
                else
                    try runUpPacked(&tsc, kern, rows, d, inter, TOPK, x, gu_w_v, gu_pv, sgu_w, sgu_s, idx[st], wts[st]);
                last = if (arm == 0)
                    try runDown(&tsc, kern, rows, inter, d, HC, nc, TOPK, a, dn_w_v, dn_s_v, sdn_w, sdn_s, idx[st], last, post, comb)
                else
                    try runDownPacked(&tsc, kern, rows, inter, d, HC, nc, TOPK, a, dn_w_v, dn_pv, sdn_w, sdn_s, idx[st], last, post, comb);
            }
            try mlx.check(mlx.mlx_array_eval(last));
            const us = @as(f64, @floatFromInt(t0.untilNow(std.Io.Threaded.global_single_threaded.io(), .awake).toNanoseconds())) / @as(f64, @floatFromInt(steps)) / 1000.0;
            if (arm == 0) {
                raw_us[ri] = us;
                ri += 1;
            } else {
                pk_us[pi] = us;
                pi += 1;
            }
        }
        std.mem.sort(f64, &raw_us, {}, std.sort.asc(f64));
        std.mem.sort(f64, &pk_us, {}, std.sort.asc(f64));
        const delta_pct = (pk_us[1] - raw_us[1]) / raw_us[1] * 100.0;
        const sign: []const u8 = if (delta_pct >= 0.0) "+" else "";
        std.debug.print("[e8m0-ubench] {s} R={d}: raw med={d:.1} us (min {d:.1}), packed med={d:.1} us (min {d:.1}), delta={s}{d:.2}%\n", .{
            @tagName(mode),
            rows,
            raw_us[1],
            raw_us[0],
            pk_us[1],
            pk_us[0],
            sign,
            delta_pct,
        });
    };
}
