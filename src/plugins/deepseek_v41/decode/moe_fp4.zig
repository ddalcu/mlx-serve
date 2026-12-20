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
pub const UP_PACKED_INS = [_][*:0]const u8{ "x", "w", "codes", "raw", "meta", "sw", "sscales", "inds", "wts", "lim" };
pub const DOWN_PACKED_INS = [_][*:0]const u8{ "x", "w", "codes", "raw", "meta", "sw", "sscales", "inds", "res", "post", "comb" };

/// Routed MXFP4 expert scales bound to `runUp` / `runDown`: uncompressed `uint8` or 2-mode `PackedScales`.
pub const Scales = union(enum) {
    raw: A,
    packed_s: dsv41.e8m0_pack.PackedScales,
};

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
    errdefer _ = mlx.mlx_fast_metal_kernel_free(down_packed);
    const lim = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32);
    if (lim.ctx == null) return error.OutOfMemory;
    return .{ .up = up, .down = down, .up_packed = up_packed, .down_packed = down_packed, .lim = lim };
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
    const scales: Scales = if (gu.packed_s) |ps| .{ .packed_s = vgu.packed_s orelse ps } else .{ .raw = vgu.s };
    return try runUp(sc, kern, rows, k, n, topk, h2, vgu.w, scales, sgu.w, sgu.s, idx, wts);
}

/// The gate/up launch over arrays already checked (raw `uint8` or 2-mode packed scales).
pub fn runUp(sc: *dsv41.Scope, kern: Kernels, rows: usize, k: usize, n: usize, topk: usize, x: A, w: A, scales: Scales, sw: A, sscales: A, idx: A, wts: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(topk + 1), ci(n) }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * n * (topk * rows + 1)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, up_threads, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "TOPK", topk } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    if (scales == .packed_s) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERT_CODE_BYTES", ci(scales.packed_s.expert_code_bytes)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = switch (scales) {
        .raw => |s| mlx.mlx_vector_array_new_data(&[_]A{ x, w, s, sw, sscales, idx, wts, kern.lim }, 8),
        .packed_s => |ps| mlx.mlx_vector_array_new_data(&[_]A{ x, w, ps.codes, ps.raw, ps.meta, sw, sscales, idx, wts, kern.lim }, 10),
    };
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    const kfn = if (scales == .packed_s) kern.up_packed else kern.up;
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kfn, iv, cfg, sc.s));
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
    const scales: Scales = if (full.packed_s) |ps| .{ .packed_s = down.packed_s orelse ps } else .{ .raw = down.s };
    return try runDown(sc, kern, R, K, N, hc, nc, topk, act, down.w, scales, shared.w, shared.s, idx, x1, sp.post, sp.comb);
}

/// The down launch over arrays already checked, `nc` from `downCols` (raw `uint8` or 2-mode packed scales).
pub fn runDown(sc: *dsv41.Scope, kern: Kernels, R: usize, K: usize, N: usize, hc: usize, nc: usize, topk: usize, act: A, w: A, scales: Scales, sw: A, sscales: A, idx: A, x1: A, post: A, comb: A) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ ci(R), ci(hc), ci(N) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, shape.len, .bfloat16));
    const tg = 32 * (topk + 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(N / nc * tg), ci(R), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "K", K }, .{ "N", N }, .{ "TOPK", topk }, .{ "HC", hc }, .{ "NC", nc } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    if (scales == .packed_s) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EXPERT_CODE_BYTES", ci(scales.packed_s.expert_code_bytes)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = switch (scales) {
        .raw => |s| mlx.mlx_vector_array_new_data(&[_]A{ act, w, s, sw, sscales, idx, x1, post, comb }, 9),
        .packed_s => |ps| mlx.mlx_vector_array_new_data(&[_]A{ act, w, ps.codes, ps.raw, ps.meta, sw, sscales, idx, x1, post, comb }, 11),
    };
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    const kfn = if (scales == .packed_s) kern.down_packed else kern.down;
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kfn, iv, cfg, sc.s));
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
    raw: []const f64,
    meta: []const f64,
    expert: usize,
    p: usize,
    expert_scales: usize,
    expert_code_bytes: usize,
) u8 {
    const mv: u32 = @intFromFloat(meta[expert]);
    if ((mv & dsv41.e8m0_pack.meta_flag_raw) != 0) {
        return @intFromFloat(raw[@as(usize, mv & 0x7FFF_FFFF) * expert_scales + p]);
    }
    const byte: u8 = @intFromFloat(codes[@as(usize, mv >> 8) * expert_code_bytes + (p >> 2)]);
    const code: u8 = (byte >> @as(u3, @intCast((p & 3) * 2))) & 3;
    return @intCast((mv & 0xFF) + code);
}

/// Expand packed contract scale inputs (`in(2..4)`) into a flat float64 E8M0 slice for `UpK`/`DownK` reference math.
fn expandPackedScales(k: anytype, expert_scales: usize) ![]f64 {
    const expert_code_bytes = (expert_scales + 3) / 4;
    const raw_s = try k.scratch().alloc(f64, k.p.experts * expert_scales);
    for (0..k.p.experts) |e| for (0..expert_scales) |pos| {
        raw_s[e * expert_scales + pos] = @floatFromInt(packedScaleAt(k.in(2), k.in(3), k.in(4), e, pos, expert_scales, expert_code_bytes));
    };
    return raw_s;
}

/// Fill packed scale inputs (`codes`, `raw`, `meta`) from raw `uint8` scales.
fn addPackedScaleInputs(k: anytype, raw: []const u8, experts: usize, rows: usize, groups: usize) !void {
    const a = k.scratch();
    var enc = try dsv41.e8m0_pack.encodeHost(a, raw, @intCast(experts), @intCast(rows), @intCast(groups));
    defer enc.deinit(a);
    const codes = try k.add(.uint8, &.{@max(1, enc.codes.len)});
    const raw_out = try k.add(.uint8, &.{@max(1, enc.raw.len)});
    const meta = try k.add(.uint32, &.{experts});
    if (enc.codes.len == 0) codes[0] = 0 else for (codes, enc.codes) |*d, v| d.* = @floatFromInt(v);
    if (enc.raw.len == 0) raw_out[0] = 0 else for (raw_out, enc.raw) |*d, v| d.* = @floatFromInt(v);
    for (meta, enc.meta) |*d, v| d.* = @floatFromInt(v);
}

/// Pack `w` words and synthesize E8M0 bytes (half direct-4, half raw fallback on `.random`/`.nonfinite`; unit 127 on `.stress`).
fn fillRoutedPacked(k: anytype, f: Fill, rng: std.Random, experts: usize, rows: usize, K: usize, perm: []const usize) !void {
    const scratch = k.scratch();
    const w = try k.add(.uint32, &.{ experts, rows, K / 8 });
    const groups = K / 32;
    const per = rows * groups;
    const raw_s = try scratch.alloc(u8, experts * per);
    defer scratch.free(raw_s);
    const dummy_s = try scratch.alloc(f64, raw_s.len);
    defer scratch.free(dummy_s);
    const fp4: Fp4 = .{ .w = w, .s = dummy_s, .k = K };
    switch (f) {
        .random, .nonfinite => {
            try fp4.random(rng, scratch);
            for (0..experts) |e| {
                const dst = raw_s[e * per ..][0..per];
                for (dst, 0..) |*v, i| v.* = if ((e & 1) == 0)
                    @intCast(119 + rng.uintLessThan(u32, 4)) // direct-4
                else if (i % 64 == 0)
                    0 // raw fallback (min=0)
                else
                    @intCast(117 + rng.uintLessThan(u32, 9)); // raw fallback (span>3)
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
        try computeWith(k, .{ .w = k.in(1), .s = k.in(2), .k = k.shape.k }, 3, 4, 5, 6, 7, out, mag, sum);
    }

    fn computeWith(k: anytype, routed: Fp4, sw_i: usize, ss_i: usize, inds_i: usize, wts_i: usize, lim_i: usize, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        const lim = k.in(lim_i)[0];
        for (0..R) |row| for (0..TOPK + 1) |j| for (0..N) |c| {
            const x = k.in(0)[row * K ..][0..K];
            var g: [2]f64 = undefined;
            var up: [2]f64 = undefined;
            var wt: f64 = 1;
            if (j < TOPK) {
                const e: usize = @intFromFloat(k.in(inds_i)[row * TOPK + j]);
                g = routed.dot(e * 2 * N + c, x, sum, t);
                up = routed.dot(e * 2 * N + N + c, x, sum, t);
                wt = k.in(wts_i)[row * TOPK + j];
            } else {
                g = sharedDot(k.in(sw_i), k.in(ss_i), K, c, x, sum, t);
                up = sharedDot(k.in(sw_i), k.in(ss_i), K, N + c, x, sum, t);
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
    fn sharedDot(sw: []const f64, ss: []const f64, K: usize, r: usize, x: []const f64, sum: Sum, t: []f64) [2]f64 {
        var mag: f64 = 0;
        for (0..K) |i| {
            const w = sharedAt(sw, ss, r, i, K);
            t[i] = x[i] * w;
            mag += @abs(x[i] * w);
        }
        return .{ sum.of(t[0..K]), mag };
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
        try computeWith(k, .{ .w = k.in(1), .s = k.in(2), .k = k.shape.k }, 3, 4, 5, 6, 7, 8, out, mag, sum);
    }

    fn computeWith(k: anytype, routed: Fp4, sw_i: usize, ss_i: usize, inds_i: usize, res_i: usize, post_i: usize, comb_i: usize, out: []f64, mag: []f64, sum: Sum) !void {
        const R = k.shape.rows;
        const N = k.shape.n;
        const K = k.shape.k;
        const t = try k.scratch().alloc(f64, K);
        defer k.scratch().free(t);
        // y's one bf16 rounding, as a sum error: gamma(K) of the terms' magnitude covers an eighth-bit of the sum.
        const flip = 0x1p-8 / spec.gamma(@floatFromInt(K), u);
        var parts: [TOPK + 1]f64 = undefined;
        for (0..R) |r| for (0..N) |d| {
            var m: f64 = 0;
            for (0..TOPK) |s| {
                const e: usize = @intFromFloat(k.in(inds_i)[r * TOPK + s]);
                const q = routed.dot(e * N + d, k.in(0)[(r * (TOPK + 1) + s) * K ..][0..K], sum, t);
                parts[s] = q[0];
                m += q[1];
            }
            const xs = k.in(0)[(r * (TOPK + 1) + TOPK) * K ..][0..K];
            var sm: f64 = 0;
            for (0..K) |i| {
                const term = xs[i] * sharedAt(k.in(sw_i), k.in(ss_i), d, i, K);
                t[i] = term;
                sm += @abs(term);
            }
            parts[TOPK] = sum.of(t[0..K]);
            m += sm;
            const tot = sum.of(&parts);
            const y = bf(tot);
            m += (@abs(tot) + @abs(y)) * flip;
            for (0..HC) |i| {
                const po = k.in(post_i)[r * HC + i];
                var acc = po * y;
                var cm: f64 = 0;
                for (0..HC) |j| {
                    const term = k.in(comb_i)[(r * HC + j) * HC + i] * k.in(res_i)[(r * HC + j) * N + d];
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
        .name = "dsv41 dec moe_fp4 up packed (2-mode e8m0 scales)",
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
        .name = "dsv41 dec moe_fp4 down packed (2-mode e8m0 scales, hc expand)",
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .mids = 1,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 32, .step = 32, .min = 32 } },
        .served = &.{ .{ .rows = 1, .n = 64, .k = 2304 }, .{ .rows = max_rows, .n = 64, .k = 2304 }, .{ .rows = 2, .n = 32, .k = 32 } },
    });
    try kit.add(set, UnpackK, &unpack_l, .{}, .{
        .name = "dsv41 e8m0 unpack (2-mode scales -> uint8)",
        .accum = .none,
        .depth = depthOne,
        .out = .i8,
        .nan = .{ .stated = "integer E8M0 bytes in, integer E8M0 bytes out: no non-finite value exists; extreme bytes (0x00, 0xFF) unpack byte-exact" },
        .served = &.{ .{ .rows = 17, .n = 1, .k = 9 }, .{ .rows = 128, .n = 1, .k = 72 }, .{ .rows = 64, .n = 1, .k = 160 } },
    });
}

const UpPackedK = struct {
    pub const Params = UpK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        var g = UpK.geometry(p, s) orelse return null;
        const expert_scales = 2 * s.n * (s.k / 32);
        const expert_code_bytes = (expert_scales + 3) / 4;
        g = .{ .grid = g.grid, .tg = g.tg };
        g.out(&.{ ci(s.rows), TOPK + 1, ci(s.n) }, adt);
        g.int("R", s.rows);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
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
        const raw_s = try expandPackedScales(k, 2 * k.shape.n * (k.shape.k / 32));
        defer k.scratch().free(raw_s);
        try UpK.computeWith(k, .{ .w = k.in(1), .s = raw_s, .k = k.shape.k }, 5, 6, 7, 8, 9, out, mag, sum);
    }
};

const DownPackedK = struct {
    pub const Params = DownK.Params;

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        const base = DownK.geometry(p, s) orelse return null;
        const nc = downCols(s.k, s.n, HC) orelse return null;
        const expert_scales = s.n * (s.k / 32);
        const expert_code_bytes = (expert_scales + 3) / 4;
        var g = metal.Geometry{ .grid = base.grid, .tg = base.tg };
        g.out(&.{ ci(s.rows), HC, ci(s.n) }, adt);
        g.int("K", s.k);
        g.int("N", s.n);
        g.int("TOPK", TOPK);
        g.int("HC", HC);
        g.int("NC", nc);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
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
        const raw_s = try expandPackedScales(k, k.shape.n * (k.shape.k / 32));
        defer k.scratch().free(raw_s);
        try DownK.computeWith(k, .{ .w = k.in(1), .s = raw_s, .k = k.shape.k }, 5, 6, 7, 8, 9, 10, out, mag, sum);
    }
};

const UnpackK = struct {
    pub const Params = struct { experts: usize = 4 };

    pub fn geometry(p: Params, s: Shape) ?metal.Geometry {
        if (s.rows == 0 or s.k == 0 or p.experts == 0) return null;
        const expert_scales = s.rows * s.k;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const grid_x = (expert_code_bytes + 255) / 256 * 256;
        var g = metal.Geometry{ .grid = .{ ci(grid_x), ci(p.experts), 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ ci(p.experts), ci(s.rows), ci(s.k) }, .uint8);
        g.int("E", p.experts);
        g.int("EXPERT_SCALES", expert_scales);
        g.int("EXPERT_CODE_BYTES", expert_code_bytes);
        return g;
    }

    pub fn fill(k: anytype, f: Fill, rng: std.Random) !void {
        const p = k.p;
        const per = k.shape.rows * k.shape.k;
        const raw = try k.scratch().alloc(u8, p.experts * per);
        defer k.scratch().free(raw);
        for (0..p.experts) |e| {
            const dst = raw[e * per ..][0..per];
            for (dst, 0..) |*b, i| {
                b.* = switch (f) {
                    .stress => if ((e & 1) == 0) @intCast(1 + (i % 4)) else @as(u8, switch (i % 3) {
                        0 => 0x00,
                        1 => 127,
                        else => 0xFF,
                    }),
                    .nonfinite => if ((e & 1) == 0) @intCast(237 + (i % 4)) else @intCast(rng.uintLessThan(u32, 256)),
                    .random => if ((e & 1) == 0) @intCast(119 + rng.uintLessThan(u32, 4)) else @intCast(rng.uintLessThan(u32, 256)),
                };
            }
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
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            const v = packedScaleAt(k.in(0), k.in(1), k.in(2), e, pos, expert_scales, expert_code_bytes);
            const idx = e * expert_scales + pos;
            out[idx] = @floatFromInt(@as(i8, @bitCast(v)));
            mag[idx] = 0;
        };
    }

    pub fn check(k: anytype, _: spec.Gate) !?[]const u8 {
        const p = k.p;
        const expert_scales = k.shape.rows * k.shape.k;
        const expert_code_bytes = (expert_scales + 3) / 4;
        const out = k.outBytes();
        if (out.len != p.experts * expert_scales) return "output byte length mismatch";
        for (0..p.experts) |e| for (0..expert_scales) |pos| {
            const want = packedScaleAt(k.in(0), k.in(1), k.in(2), e, pos, expert_scales, expert_code_bytes);
            if (out[e * expert_scales + pos] != want) return "unpacked E8M0 byte differs from host reference";
        };
        return null;
    }
};

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");
const device = @import("../../../mlx/device.zig");
const env = @import("../../../env.zig");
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
            const theirs = try runUp(&sc, .{ .up = kern.up, .down = kern.down, .up_packed = kern.up_packed, .down_packed = kern.down_packed, .lim = c.args[7] }, rows, 2048, 9, TOPK, c.args[0], c.args[1], .{ .raw = c.args[2] }, c.args[3], c.args[4], c.args[5], c.args[6]);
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
                .raw = c.args[3],
                .meta = c.args[4],
                .n_experts = 8,
                .rows = 18,
                .groups = 2048 / 32,
                .expert_scales = expert_scales,
                .expert_code_bytes = (expert_scales + 3) / 4,
                .n_direct = 0,
                .n_raw = 0,
            };
            const theirs = try runUp(&sc, .{ .up = kern.up, .down = kern.down, .up_packed = kern.up_packed, .down_packed = kern.down_packed, .lim = c.args[9] }, rows, 2048, 9, TOPK, c.args[0], c.args[1], .{ .packed_s = ps }, c.args[5], c.args[6], c.args[7], c.args[8]);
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
                .raw = c.args[3],
                .meta = c.args[4],
                .n_experts = 8,
                .rows = 64,
                .groups = 256 / 32,
                .expert_scales = expert_scales,
                .expert_code_bytes = (expert_scales + 3) / 4,
                .n_direct = 0,
                .n_raw = 0,
            };
            var ly: dsv41.Layer = undefined;
            ly.experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = c.args[1], .s = none, .b = none, .packed_s = ps, .qp = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 } } };
            ly.shared[2] = .{ .w = c.args[5], .s = c.args[6], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
            const got = (try moeDown(&sc, kern, &ly, c.args[0], c.args[7], c.args[8], &.{ .pre = none, .post = c.args[9], .comb = c.args[10] })) orelse return error.Declined;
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
            .raw = c.args[1],
            .meta = c.args[2],
            .n_experts = 4,
            .rows = 128,
            .groups = 72,
            .expert_scales = expert_scales,
            .expert_code_bytes = (expert_scales + 3) / 4,
            .n_direct = 0,
            .n_raw = 0,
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
        c.prev = try runUp(c.sc, b.kern, 1, bench_hidden, b.w, TOPK, try FpBench.dep(c.sc, b.x0, c.prev, b.zero), b.gu, .{ .raw = b.gs }, s[0], s[1], b.ids[i % bench_steps], b.wts[i % bench_steps]);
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
        c.prev = try runDown(c.sc, b.kern, 1, b.w, bench_hidden, b.hc, nc, TOPK, try FpBench.dep(c.sc, b.act0, c.prev, b.zero), b.dw, .{ .raw = b.ds }, s[0], s[1], b.ids[i % bench_steps], b.x1, b.post, b.comb);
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
    const off = env.override(.MLX_SERVE_DSV41_PACK_SCALES, "0");
    defer off.restore();
    // Every row count the launches take, past the 8 a non-NAX rank keeps: the comparison that sets that cap.
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 384, .ctx = 0, .experts_fp4 = true, .fused = true, .tp = .{ .rank = 0, .size = 2 }, .tp_moe_rows = max_rows });
    defer fx.deinit();
    const m = fx.m;
    const ly_raw = fx.layer(20).*;
    const gu_ps = (try dsv41.e8m0_pack.packArray(gpa, ly_raw.experts.gu.?.s, m.s, false)) orelse return error.ExpectedPacked;
    defer gu_ps.free();
    const dn_ps = (try dsv41.e8m0_pack.packArray(gpa, ly_raw.experts.down.s, m.s, false)) orelse return error.ExpectedPacked;
    defer dn_ps.free();
    const gu_pv = try gu_ps.oneExpertView(m.s);
    defer gu_pv.free();
    const dn_pv = try dn_ps.oneExpertView(m.s);
    defer dn_pv.free();
    var ly_packed = ly_raw;
    ly_packed.experts.gu.?.s = none;
    ly_packed.experts.gu.?.packed_s = gu_ps;
    ly_packed.experts.down.s = none;
    ly_packed.experts.down.packed_s = dn_ps;
    if (ly_raw.experts.views) |v| {
        var pv = v;
        pv[0].s = none;
        pv[0].packed_s = gu_pv;
        pv[1].s = none;
        pv[1].packed_s = dn_pv;
        ly_packed.experts.views = pv;
    }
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
        var ctx: [4]RowsCtx = undefined;
        ctx[0] = .{ .sc = &sc, .m = m, .ly = &ly_raw, .what = .launches, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        ctx[1] = .{ .sc = &sc, .m = m, .ly = &ly_packed, .what = .launches, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        ctx[2] = .{ .sc = &sc, .m = m, .ly = &ly_raw, .what = .chain, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        ctx[3] = .{ .sc = &sc, .m = m, .ly = &ly_raw, .what = .dependency, .h = h, .zero = zero, .idx = &idx, .wts = &wts, .prev = h };
        const first_ms = try moe_up.firstCallMs(&ctx[0]);
        _ = try moe_up.firstCallMs(&ctx[1]);
        _ = try moe_up.firstCallMs(&ctx[2]);
        const dep_us = try moe_up.deviceUs(&ctx[3], bench_steps);
        var raw_s: [3]f64 = undefined;
        var pk_s: [3]f64 = undefined;
        var c_us: f64 = std.math.inf(f64);
        for (0..3) |rep| {
            raw_s[rep] = try moe_up.deviceUs(&ctx[0], bench_steps) - dep_us;
            pk_s[rep] = try moe_up.deviceUs(&ctx[1], bench_steps) - dep_us;
            c_us = @min(c_us, try moe_up.deviceUs(&ctx[2], bench_steps) - dep_us);
        }
        std.mem.sort(f64, &raw_s, {}, std.sort.asc(f64));
        std.mem.sort(f64, &pk_s, {}, std.sort.asc(f64));
        const delta = (pk_s[1] - raw_s[1]) / raw_s[1] * 100.0;
        const sign: []const u8 = if (delta >= 0.0) "+" else "";
        std.debug.print("[dec-ubench] moe_fp4 rows R={d} (rank 0 of 2, 384 experts; dependency op {d:.1} us taken off, first launches {d:.0} ms): raw med={d:.1} (min {d:.1}) us, packed med={d:.1} (min {d:.1}) us ({s}{d:.1}%), routed chain {d:.1} us ({d:.2}x)\n", .{ rows, dep_us, first_ms, raw_s[1], raw_s[0], pk_s[1], pk_s[0], sign, delta, c_us, c_us / raw_s[0] });
    }
}

test "dsv41 dec moe_fp4: packed scales match raw scales bit for bit across R={1,2,6,16}, routed, and prefill" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const on = env.override(.MLX_SERVE_DSV41_PACK_SCALES, null);
    defer on.restore();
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

        try testing.expect(try fixture.sameWords(act_raw, act_pk));
        try testing.expect(try fixture.sameWords(y_raw, y_pk));
        try testing.expect(try fixture.sameWords(r_raw, r_pk));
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
            const per_tp = n_tp * groups;
            const s_tp_buf = try gpa.alloc(u8, 8 * per_tp);
            defer gpa.free(s_tp_buf);
            for (0..8) |e| {
                const dst = s_tp_buf[e * per_tp ..][0..per_tp];
                for (dst, 0..) |*b, i| b.* = if (e < 4) @intCast(119 + (i % 4)) else @intCast(116 + (i % 9));
            }
            const s_tp = try sc.keep(mlx.mlx_array_new_data(s_tp_buf.ptr, &[_]c_int{ 8, ci(n_tp), ci(groups) }, 3, .uint8));
            const sw_tp = try sc.keep(try benchE4m3(&.{ ci(n_tp), ci(k_tp / 4) }, 900 + groups));
            const ss_tp = try sc.keep(try benchScales(&.{ ci(n_tp), ci(groups) }, 950 + groups));
            const act_tp = try sc.keep(try fx.normal(&.{ 1, TOPK + 1, ci(k_tp) }, .bfloat16, 0, 1));
            const x1_tp = try sc.keep(try fx.normal(&.{ 1, ci(HC), ci(n_tp) }, .bfloat16, 0, 1));
            const ps_tp = (try dsv41.e8m0_pack.packArray(gpa, s_tp, m.s, false)) orelse return error.ExpectedPacked;
            defer ps_tp.free();
            try testing.expect(ps_tp.n_direct == 4 and ps_tp.n_raw == 4);
            const yr = try runDown(&sc, kern, 1, k_tp, n_tp, HC, nc_tp, TOPK, act_tp, w_tp, .{ .raw = s_tp }, sw_tp, ss_tp, idx, x1_tp, post, comb);
            const yp = try runDown(&sc, kern, 1, k_tp, n_tp, HC, nc_tp, TOPK, act_tp, w_tp, .{ .packed_s = ps_tp }, sw_tp, ss_tp, idx, x1_tp, post, comb);
            try dsv41.evalAll(&.{ yr, yp });
            try testing.expect(try fixture.sameWords(yr, yp));
        }

        // Bar: direct-4 and raw-fallback experts in one bank match raw bit-for-bit in both up and down launches.
        {
            const k_m: usize = 1024;
            const n_m: usize = 128;
            const g_m: usize = k_m / 32;
            const fillModes = struct {
                fn make(a: std.mem.Allocator, rows_m: usize) ![]u8 {
                    const per = rows_m * g_m;
                    const buf = try a.alloc(u8, TOPK * per);
                    for (0..TOPK) |e| {
                        const dst = buf[e * per ..][0..per];
                        for (dst, 0..) |*b, i| b.* = switch (e) {
                            0, 1, 2 => @intCast(119 + (i % 4)), // direct-4
                            3 => if (i % 64 == 0) 0 else @intCast(120 + (i % 3)), // raw (min=0)
                            else => @intCast(114 + (i % 12)), // raw (span>3)
                        };
                    }
                    return buf;
                }
            };
            const gu_raw_s = try fillModes.make(gpa, 2 * n_m);
            defer gpa.free(gu_raw_s);
            const dn_raw_s = try fillModes.make(gpa, n_m);
            defer gpa.free(dn_raw_s);

            const gu_s = try sc.keep(mlx.mlx_array_new_data(gu_raw_s.ptr, &[_]c_int{ TOPK, ci(2 * n_m), ci(g_m) }, 3, .uint8));
            const dn_s = try sc.keep(mlx.mlx_array_new_data(dn_raw_s.ptr, &[_]c_int{ TOPK, ci(n_m), ci(g_m) }, 3, .uint8));
            const gu_ps_m = (try dsv41.e8m0_pack.packArray(gpa, gu_s, m.s, false)) orelse return error.ExpectedPacked;
            defer gu_ps_m.free();
            const dn_ps_m = (try dsv41.e8m0_pack.packArray(gpa, dn_s, m.s, false)) orelse return error.ExpectedPacked;
            defer dn_ps_m.free();
            for ([_]dsv41.e8m0_pack.PackedScales{ gu_ps_m, dn_ps_m }) |ps_m| {
                try testing.expectEqual(@as(u32, 3), ps_m.n_direct);
                try testing.expectEqual(@as(u32, 3), ps_m.n_raw);
                try mlx.check(mlx.mlx_array_eval(ps_m.meta));
                const mv = mlx.mlx_array_data_uint32(ps_m.meta).?[0..TOPK];
                for (0..3) |e| try testing.expectEqual(@as(u32, 0), mv[e] & dsv41.e8m0_pack.meta_flag_raw);
                for (3..TOPK) |e| try testing.expect((mv[e] & dsv41.e8m0_pack.meta_flag_raw) != 0);
            }

            const w_gu_m = try sc.keep(try moe_up.randomBits(&.{ TOPK, ci(2 * n_m), ci(k_m / 8) }, 4, 1201));
            const sw_gu_m = try sc.keep(try benchE4m3(&.{ ci(2 * n_m), ci(k_m / 4) }, 1202));
            const ss_gu_m = try sc.keep(try benchScales(&.{ ci(2 * n_m), ci(g_m) }, 1203));
            const x_m = try sc.keep(try fx.normal(&.{ 1, ci(k_m) }, .bfloat16, 0, 1));
            const ur = try runUp(&sc, kern, 1, k_m, n_m, TOPK, x_m, w_gu_m, .{ .raw = gu_s }, sw_gu_m, ss_gu_m, idx, wts);
            const up = try runUp(&sc, kern, 1, k_m, n_m, TOPK, x_m, w_gu_m, .{ .packed_s = gu_ps_m }, sw_gu_m, ss_gu_m, idx, wts);
            try dsv41.evalAll(&.{ ur, up });
            const un = mlx.mlx_array_size(ur);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(ur).?[0..un], mlx.mlx_array_data_bfloat16(up).?[0..un]);

            const nc_m = downCols(k_m, n_m, HC) orelse return error.Declined;
            const w_dn_m = try sc.keep(try moe_up.randomBits(&.{ TOPK, ci(n_m), ci(k_m / 8) }, 4, 1204));
            const sw_dn_m = try sc.keep(try benchE4m3(&.{ ci(n_m), ci(k_m / 4) }, 1205));
            const ss_dn_m = try sc.keep(try benchScales(&.{ ci(n_m), ci(g_m) }, 1206));
            const act_m = try sc.keep(try fx.normal(&.{ 1, TOPK + 1, ci(k_m) }, .bfloat16, 0, 1));
            const x1_m = try sc.keep(try fx.normal(&.{ 1, ci(HC), ci(n_m) }, .bfloat16, 0, 1));
            const dr = try runDown(&sc, kern, 1, k_m, n_m, HC, nc_m, TOPK, act_m, w_dn_m, .{ .raw = dn_s }, sw_dn_m, ss_dn_m, idx, x1_m, post, comb);
            const dp = try runDown(&sc, kern, 1, k_m, n_m, HC, nc_m, TOPK, act_m, w_dn_m, .{ .packed_s = dn_ps_m }, sw_dn_m, ss_dn_m, idx, x1_m, post, comb);
            try dsv41.evalAll(&.{ dr, dp });
            const dn = mlx.mlx_array_size(dr);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(dr).?[0..dn], mlx.mlx_array_data_bfloat16(dp).?[0..dn]);
        }
    }
}

test "dsv41 dec moe_fp4: MLX_SERVE_DSV41_PACK_SCALES=0 keeps raw uint8 scales and matches default packed inference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const opts: fixture.Opts = .{ .lo = 20, .hi = 21, .experts = 16, .ctx = 0, .seed = 1, .experts_fp4 = true, .fused = true };
    const fx_on = blk: {
        const on = env.override(.MLX_SERVE_DSV41_PACK_SCALES, null);
        defer on.restore();
        break :blk try fixture.Fixture.init(gpa, opts);
    };
    defer fx_on.deinit();
    const fx_off = blk: {
        const off = env.override(.MLX_SERVE_DSV41_PACK_SCALES, "0");
        defer off.restore();
        break :blk try fixture.Fixture.init(gpa, opts);
    };
    defer fx_off.deinit();

    const ly_on = fx_on.layer(20);
    const ly_off = fx_off.layer(20);
    // Bar: default load packs resident MXFP4 trunk scales; MLX_SERVE_DSV41_PACK_SCALES=0 keeps raw uint8 scales and skips unpack kernel build.
    try testing.expect(ly_on.experts.gu.?.packed_s != null and ly_on.experts.gu.?.s.ctx == null);
    try testing.expect(ly_on.experts.down.packed_s != null and ly_on.experts.down.s.ctx == null);
    try testing.expect(fx_on.m.packedScaleSavedBytes() > 0 and fx_on.m.e8m0_unpack_kernel.ctx != null);

    try testing.expect(ly_off.experts.gu.?.packed_s == null and ly_off.experts.gu.?.s.ctx != null);
    try testing.expect(ly_off.experts.down.packed_s == null and ly_off.experts.down.s.ctx != null);
    try testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(ly_off.experts.gu.?.s));
    try testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(ly_off.experts.down.s));
    try testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(ly_off.experts.views.?[0].s));
    try testing.expectEqual(mlx.mlx_dtype.uint8, mlx.mlx_array_dtype(ly_off.experts.views.?[1].s));
    try testing.expectEqual(@as(u64, 0), fx_off.m.packedScaleSavedBytes());
    try testing.expect(fx_off.m.e8m0_unpack_kernel.ctx == null);

    // Bar: independently loaded packed and raw production fixtures match bit-for-bit through fused decode, routed fallback, and wide prefill.
    const kern = try build(fx_on.m.cfg.dsv4_swiglu_limit);
    defer kern.deinit();
    var sc = dsv41.Scope.init(gpa, fx_on.m.s);
    defer sc.deinit();
    var ids: [TOPK]u32 = .{ 0, 1, 2, 3, 4, 5 };
    var ws: [TOPK]f32 = @splat(1.0 / 6.0);
    const h = try sc.keep(try fx_on.normal(&.{ 1, ci(fx_on.m.cfg.hidden_size) }, .bfloat16, 0, 1));
    const x1 = try sc.keep(try fx_on.normal(&.{ 1, ci(HC), ci(fx_on.m.cfg.hidden_size) }, .bfloat16, 0, 1));
    const post = try sc.keep(try fx_on.normal(&.{ 1, ci(HC) }, .float32, 0.5, 0.2));
    const comb = try sc.keep(try fx_on.normal(&.{ 1, ci(HC), ci(HC) }, .float32, 0.25, 0.1));
    const idx = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, TOPK }, 2, .uint32));
    const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ 1, TOPK }, 2, .float32));
    const sp: dsv41.Split = .{ .pre = none, .post = post, .comb = comb };

    const a_on = (try moeUp(&sc, fx_on.m, kern, ly_on, h, idx, wts)) orelse return error.Declined;
    const a_off = (try moeUp(&sc, fx_off.m, kern, ly_off, h, idx, wts)) orelse return error.Declined;
    const y_on = (try moeDown(&sc, kern, ly_on, a_on, idx, x1, &sp)) orelse return error.Declined;
    const y_off = (try moeDown(&sc, kern, ly_off, a_off, idx, x1, &sp)) orelse return error.Declined;
    const r_on = try dsv41.routed(&sc, fx_on.m, ly_on, h, idx, wts);
    const r_off = try dsv41.routed(&sc, fx_off.m, ly_off, h, idx, wts);
    const h_wide = try sc.keep(try fx_on.normal(&.{ ci(max_rows + 1), ci(fx_on.m.cfg.hidden_size) }, .bfloat16, 0, 1));
    const p_on = try dsv41.moe(&sc, fx_on.m, 20, h_wide, none);
    const p_off = try dsv41.moe(&sc, fx_off.m, 20, h_wide, none);
    try dsv41.evalAll(&.{ y_on, y_off, r_on, r_off, p_on, p_off });
    try testing.expect(try fixture.sameWords(y_on, y_off));
    try testing.expect(try fixture.sameWords(r_on, r_off));
    try testing.expect(try fixture.sameWords(p_on, p_off));
}
