//! MoE decode over 4-bit AFFINE expert banks (Qwen3.8-Flash-Next's routed experts), read in
//! place: one dispatch for gate+up+SwiGLU across the top-k experts, one for down and the
//! score-weighted sum. The shape is `moe_fp4`'s: a simdgroup owns ROWS output rows and keeps
//! its 16 values of x in registers across them, loads are 8 bytes a lane, no threadgroup
//! memory, and the down kernel accumulates every expert of a token in registers. The affine
//! bias rides a per-group sum of x: `sum((s*q + b) * x) = s * dot(q, x) + b * sum(x)`.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");

/// One output row a simdgroup: more rows share the x registers but their live state cuts occupancy.
const ROWS: c_int = 1;
const SGS: c_int = 2;
/// Caller multi-row MoE cap (`rows <= 8`, matching `gather_qmv_rows` / `down_reduce`) and the
/// tuned `grid.z = rows * topk` ceiling before sorted-GEMM prefill takes over.
pub const GATEUP_ROWS_MAX: c_int = 8;

pub const DOT16 = kernelSource("kernels/moe/moe_affine4_dot16.metal");

// grid (32, N/ROWS, TOPK + SE), threadgroup (32, SGS, 1): one token, slot e = its e-th expert;
// slots past TOPK are N-row slices of the ungated shared expert (`sg_*`/`su_*`, SE = its rows / N).
// GS >= 16 and 16 | GS, so a lane's 16 values share one scale and bias.
pub const GATEUP_SOURCE = kernelSource("kernels/moe/moe_affine4_gateup.metal");

// grid (32, H/ROWS, 1), threadgroup (32, SGS, 1): every expert's down row, weighted by its
// routing score, accumulated in the same registers. SHARED: the gated shared expert's output
// (`sdown`, gate logit `glog`) is added in the epilogue. SI > 0: the ungated shared expert's
// down row (`sd_*`, SI inputs after the routed activations) joins the sum at weight 1.
pub const DOWNRED_SOURCE = kernelSource("kernels/moe/moe_affine4_downred.metal");

var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var downred_kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged = false;
fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn apply(kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, out_shape: []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, row_tile: c_int, tmpl: []const struct { [*:0]const u8, c_int }, s: mlx.mlx_stream) !mlx.mlx_array {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, out_shape.ptr, out_shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, SGS, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", row_tile));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t[0], t[1]));
    const v = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, kernel, v, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    return y;
}

pub const Bank = struct { w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array };

/// The affine widths the kernels read: a lane's 16 codes are whole words (2/4/8) or BITS ushorts (3/5/6).
pub fn servesBits(bits: c_int) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

/// One-expert views of a layer's banks, bound in place of them: MLX bills a command buffer for the
/// `data_size` of every array a kernel binds, and a whole bank (419 MB) forced a commit per kernel.
/// The kernels address experts from the buffer pointer, so the view only changes the billing.
pub const Views = struct { gate: Bank, up: Bank, down: Bank };

fn oneExpert(a: mlx.mlx_array, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    if (sh.len != 3) return a;
    var v = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try owned.append(allocator, v);
    return v;
}

/// Views for quantized banks (null for dense ones); fp banks carry no biases and their views none.
/// The caller keeps `owned` alive as long as the banks.
pub fn bindViews(gate: Bank, up: Bank, down: Bank, owned: *std.ArrayList(mlx.mlx_array), allocator: std.mem.Allocator, s: mlx.mlx_stream) !?Views {
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null) return null;
    }
    var out: Views = undefined;
    inline for (.{ "gate", "up", "down" }, .{ gate, up, down }) |name, bk| {
        @field(out, name) = .{ .w = try oneExpert(bk.w, owned, allocator, s), .s = try oneExpert(bk.s, owned, allocator, s), .b = if (bk.b.ctx == null) bk.b else try oneExpert(bk.b, owned, allocator, s) };
    }
    return out;
}

/// The shared expert's down output [hidden] and its gate logit [1], both in x's dtype: the down
/// kernel adds `sigmoid(logit) * down` to the routed sum.
pub const Shared = struct { down: mlx.mlx_array, logit: mlx.mlx_array };

/// A GATED shared expert run inside the two dispatches: its gate+up banks ride
/// the gateup kernel's shared slots (the same dot+swiglu the routed rows get,
/// so act[TOPK] is the ungated path's row) and its down bank joins the downred
/// sum's own accumulator, so `sigmoid(logit)` lands at the chain's rounding
/// point — the precomputed-`sdown` arm never leaves the kernel.
pub const SharedFold = struct { gate: Bank, up: Bank, down: Bank, logit: mlx.mlx_array };

/// The width and group size a shared expert's banks encode, read off their shapes: the fold
/// serves whatever quant the shared expert STORES, so a pack holding it at another width than
/// the routed banks (oQ4e: 8-bit g128 beside routed 4-bit g64) still folds.
const FoldGeom = struct { bits: c_int, gs: c_int, si: c_int };

/// The bank contract a shared-expert fold must satisfy, checked once here for
/// `sharedFold` and again inside `decode` (a SharedFold built by hand still has
/// to prove it): 2-D [si, hidden*B/32] gate/up and [hidden, si*B/32] down
/// affine banks, `si` a multiple of `inter` and of the banks' OWN group size —
/// the routed bits/gs never enter it, the kernels get the shared banks' own
/// constants. The optional gate logit is one element in x's dtype.
fn foldBanks(gate: Bank, up: Bank, down: Bank, logit: ?mlx.mlx_array, hidden: c_int, inter: c_int, dt: mlx.mlx_dtype) ?FoldGeom {
    if (inter <= 0 or hidden <= 0) return null;
    if (dt != .bfloat16 and dt != .float16) return null;
    if (logit) |lg| {
        if (lg.ctx == null or mlx.mlx_array_dtype(lg) != dt or mlx.mlx_array_size(lg) != 1) return null;
    }
    inline for (.{ gate, up, down }) |bk| {
        if (bk.w.ctx == null or bk.s.ctx == null or bk.b.ctx == null) return null;
        if (mlx.mlx_array_dtype(bk.w) != .uint32 or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt) return null;
    }
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    const gss = mlx.getShape(gate.s);
    const dss = mlx.getShape(down.s);
    if (gsh.len != 2 or dsh.len != 2 or gss.len != 2 or dss.len != 2 or !std.mem.eql(c_int, gsh, mlx.getShape(up.w)) or !std.mem.eql(c_int, gss, mlx.getShape(up.s))) return null;
    const si = gsh[0];
    if (si <= 0 or @rem(si, inter) != 0 or gss[0] != si or dss[0] != hidden or dsh[0] != hidden) return null;
    // The bank's own width and group, off the shapes: w holds hidden*B/32 words and the scales
    // hidden/G columns a row; down mirrors them across si.
    if (@rem(gsh[1] * 32, hidden) != 0 or @rem(hidden, gss[1]) != 0) return null;
    const bits: c_int = @divExact(gsh[1] * 32, hidden);
    const gs: c_int = @divExact(hidden, gss[1]);
    if (!servesBits(bits) or gs < 16 or @rem(gs, 16) != 0 or @rem(si, gs) != 0) return null;
    if (@rem(dsh[1] * 32, si) != 0 or @divExact(dsh[1] * 32, si) != bits or dss[1] * gs != si) return null;
    return .{ .bits = bits, .gs = gs, .si = si };
}

/// Banks for a gated shared expert folded into the two dispatches: gate/up as
/// 2-D [si, hidden*B/32] affine banks (si a multiple of the expert inter), down
/// [hidden, si*B/32], the gate logit one element in x's dtype. The banks' own
/// bits/gs are read off their shapes — a shared expert stored at another width
/// than the routed banks folds too. Null on a mismatch — the caller then keeps
/// the precomputed-shared arm.
pub fn sharedFold(gate: Bank, up: Bank, down: Bank, logit: mlx.mlx_array, hidden: c_int, inter: c_int, dt: mlx.mlx_dtype) ?SharedFold {
    if (foldBanks(gate, up, down, logit, hidden, inter, dt) == null) return null;
    return .{ .gate = gate, .up = up, .down = down, .logit = logit };
}

/// An UNGATED shared expert (Flint): 2-D affine-4 weights at the routed banks' group size, run
/// as extra gate+up slices and joined to the down sum at weight 1. Its rows are a multiple of N.
pub const Ungated = struct { gate: Bank, up: Bank, down: Bank };

/// y [hidden] = sum_k scores[k] * down_k(silu(gate_k(x)) * up_k(x)) for ONE token. `x` [hidden]
/// bf16/f16, banks [E, out, in/8] u32 with scales and biases [E, out, in/GS] in x's dtype,
/// `inds` [TOPK] u32, `scores` [TOPK] in x's dtype, `sigtab` the SwiGLU table. Null outside
/// the kernels' set (caller keeps its path). `views` (of the same banks) are what the kernels bind.
pub fn decode(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, views: ?Views, shared: ?Shared, shared_fold: ?SharedFold, ungated: ?Ungated, inds: mlx.mlx_array, scores: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (group_size < 16 or group_size % 16 != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(inds) != .uint32 or mlx.mlx_array_dtype(scores) != dt) return null;
    inline for (.{ gate, up, down }) |bk| {
        if (bk.s.ctx == null or bk.b.ctx == null or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
    }
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    if (gsh.len != 3 or dsh.len != 3 or !std.mem.eql(c_int, gsh, mlx.getShape(up.w))) return null;
    const inter = gsh[1];
    const hidden = dsh[1];
    const gs: c_int = @intCast(group_size);
    if (hidden <= 0 or inter <= 0 or @rem(gsh[2] * 32, hidden) != 0) return null;
    const bits: c_int = @divExact(gsh[2] * 32, hidden);
    if (!servesBits(bits) or dsh[2] * 32 != inter * bits) return null;
    if (@rem(hidden, gs) != 0 or @rem(inter, gs) != 0 or @rem(inter, ROWS * SGS) != 0 or @rem(hidden, ROWS * SGS) != 0) return null;
    if (@rem(hidden, 16) != 0 or @rem(inter, 16) != 0) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len != 1 or xsh[0] != hidden) return null;
    const ish = mlx.getShape(inds);
    if (ish.len != 1 or !std.mem.eql(c_int, ish, mlx.getShape(scores))) return null;
    const topk: c_int = ish[0];
    if (shared) |sh| {
        if (mlx.mlx_array_dtype(sh.down) != dt or mlx.mlx_array_dtype(sh.logit) != dt or mlx.mlx_array_size(sh.logit) != 1) return null;
        if (mlx.mlx_array_size(sh.down) != @as(usize, @intCast(hidden))) return null;
    }
    var si: c_int = 0;
    var sbits: c_int = bits;
    var sgs: c_int = gs;
    if (shared_fold) |sf| {
        if (shared != null or ungated != null) return null;
        const geo = foldBanks(sf.gate, sf.up, sf.down, sf.logit, hidden, inter, dt) orelse return null;
        si = geo.si;
        sbits = geo.bits;
        sgs = geo.gs;
    }
    if (ungated) |u| {
        if (shared != null or shared_fold != null) return null;
        // One group size for the whole layer: the scales' width says it.
        const geo = foldBanks(u.gate, u.up, u.down, null, hidden, inter, dt) orelse return null;
        if (geo.bits != bits or geo.gs != gs) return null;
        si = geo.si;
    }

    if (gateup_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" };
        gateup_kernel = try makeKernel("mlxserve_moe_a4_gateup", &ins, GATEUP_SOURCE, DOT16);
    }
    if (downred_kernel == null) {
        const ins = [_][*:0]const u8{ "act", "wd_q", "d_scales", "d_biases", "inds", "scores", "sdown", "glog", "sd_q", "sd_scales", "sd_biases" };
        downred_kernel = try makeKernel("mlxserve_moe_a4_downred", &ins, DOWNRED_SOURCE, DOT16);
    }
    const bound = views orelse Views{ .gate = gate, .up = up, .down = down };
    // Without a shared expert its operands are never read; any array of the right type binds.
    const ug = ungated orelse Ungated{ .gate = bound.gate, .up = bound.up, .down = bound.down };
    const sg = if (shared_fold) |sf| sf.gate else ug.gate;
    const su = if (shared_fold) |sf| sf.up else ug.up;
    const sd_b = if (shared_fold) |sf| sf.down else ug.down;
    const se = @divExact(si, inter);
    const act = try apply(gateup_kernel.?, &.{ x, bound.gate.w, bound.gate.s, bound.gate.b, bound.up.w, bound.up.s, bound.up.b, inds, sigtab, sg.w, sg.s, sg.b, su.w, su.s, su.b }, &.{ topk + se, inter }, dt, .{ 32, @divExact(inter, ROWS), topk + se }, ROWS, &.{ .{ "K", hidden }, .{ "N", inter }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "SE", se }, .{ "BITS", bits }, .{ "SBITS", sbits }, .{ "SGS", sgs } }, s);
    defer _ = mlx.mlx_array_free(act);
    const sh = shared orelse Shared{ .down = scores, .logit = scores };
    const glog = if (shared_fold) |sf| sf.logit else sh.logit;
    const y = try apply(downred_kernel.?, &.{ act, bound.down.w, bound.down.s, bound.down.b, inds, scores, sh.down, glog, sd_b.w, sd_b.s, sd_b.b }, &.{hidden}, dt, .{ 32, @divExact(hidden, ROWS), 1 }, ROWS, &.{ .{ "I", inter }, .{ "H", hidden }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "SHARED", @intFromBool(shared != null or shared_fold != null) }, .{ "SI", si }, .{ "BITS", bits }, .{ "SBITS", sbits }, .{ "SGS", sgs } }, s);
    if (!engaged) {
        engaged = true;
        log.info("[moe] affine-{d} decode kernels engaged: topk={d} inter={d} hidden={d} gs={d} shared_rows={d}\n", .{ bits, topk, inter, hidden, gs, si });
    }
    return y;
}

/// Multi-row gate+up+SwiGLU over affine expert banks (`1 <= B <= 8` tokens, `[B, hidden]` -> `[B, topk, inter]`):
/// reuses `moe_affine4_gateup.metal`'s 8-byte coalesced dot16 loads while pairing with `down_reduce`'s parallel
/// multi-simdgroup reduction for verify and batched-decode widths. Null outside the kernel's set.
pub fn gateupRows(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, views: ?Views, inds: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32) !?mlx.mlx_array {
    return gateupRowsForDecode(s, x, gate, up, views, inds, sigtab, group_size, false);
}

pub fn gateupRowsForDecode(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, views: ?Views, inds: mlx.mlx_array, sigtab: mlx.mlx_array, group_size: u32, solo_verify: bool) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return null;
    if (group_size < 16 or group_size % 16 != 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(inds) != .uint32) return null;
    inline for (.{ gate, up }) |bk| {
        if (bk.s.ctx == null or bk.b.ctx == null or mlx.mlx_array_dtype(bk.s) != dt or mlx.mlx_array_dtype(bk.b) != dt or mlx.mlx_array_dtype(bk.w) != .uint32) return null;
    }
    const gsh = mlx.getShape(gate.w);
    if (gsh.len != 3 or !std.mem.eql(c_int, gsh, mlx.getShape(up.w))) return null;
    const inter = gsh[1];
    const xsh = mlx.getShape(x);
    if (xsh.len != 2) return null;
    const rows = xsh[0];
    const hidden = xsh[1];
    const gs: c_int = @intCast(group_size);
    if (rows <= 0 or rows > GATEUP_ROWS_MAX or hidden <= 0 or inter <= 0 or @rem(gsh[2] * 32, hidden) != 0) return null;
    const bits: c_int = @divExact(gsh[2] * 32, hidden);
    const row_tile = gateUpTile(rows, inter, bits, solo_verify);
    if (!servesBits(bits) or @rem(hidden, gs) != 0 or @rem(inter, row_tile * SGS) != 0 or @rem(hidden, 16) != 0) return null;
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != rows or ish[1] <= 0) return null;
    const topk = ish[1];
    if (gateup_kernel == null) {
        const ins = [_][*:0]const u8{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" };
        gateup_kernel = try makeKernel("mlxserve_moe_a4_gateup", &ins, GATEUP_SOURCE, DOT16);
    }
    const gbind = if (views) |v| v.gate else gate;
    const ubind = if (views) |v| v.up else up;
    return try apply(gateup_kernel.?, &.{ x, gbind.w, gbind.s, gbind.b, ubind.w, ubind.s, ubind.b, inds, sigtab, gbind.w, gbind.s, gbind.b, ubind.w, ubind.s, ubind.b }, &.{ rows, topk, inter }, dt, .{ 32, @divExact(inter, row_tile), rows * topk }, row_tile, &.{ .{ "K", hidden }, .{ "N", inter }, .{ "GS", gs }, .{ "TOPK", topk }, .{ "SE", 0 }, .{ "BITS", bits }, .{ "SBITS", bits }, .{ "SGS", gs } }, s);
}

pub fn pairRoutes(batch: c_int, seq: c_int, bits: u32, gs: u32) bool {
    return batch == 8 and seq == 1 and bits == 4 and gs == 64 and @import("../../../mlx/device.zig").device().isG16s();
}

fn matches(x: mlx.mlx_array, dtype: mlx.mlx_dtype, shape: []const c_int) bool {
    return x.ctx != null and mlx.mlx_array_dtype(x) == dtype and std.mem.eql(c_int, mlx.getShape(x), shape);
}

fn pairedBank(bank: Bank, n: c_int, k: c_int) bool {
    const groups = [_]c_int{ 256, n, @divExact(k, 64) };
    return matches(bank.w, .uint32, &.{ 256, n, @divExact(k, 8) }) and
        matches(bank.s, .bfloat16, &groups) and matches(bank.b, .bfloat16, &groups);
}

pub const PAIRED_HEADER = kernelSource("kernels/moe/moe_affine4_paired_header.metal");
pub const PAIRED_GATEUP = kernelSource("kernels/moe/moe_affine4_paired_gateup.metal");
var paired_gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const PAIRED_DOWN = kernelSource("kernels/moe/moe_affine4_paired_down.metal");
pub const PAIRED_SUM = kernelSource("kernels/moe/moe_affine4_paired_sum.metal");
var paired_down_kernel: ?mlx.mlx_fast_metal_kernel = null;
var paired_sum_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub fn pairedGateUp(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, views: ?Views, inds: mlx.mlx_array, sigtab: mlx.mlx_array) !?mlx.mlx_array {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or !@import("../../../mlx/device.zig").device().isG16s()) return null;
    if (!matches(x, .bfloat16, &.{ 8, 2048 }) or !matches(inds, .uint32, &.{ 8, 8 }) or !matches(sigtab, .bfloat16, &.{65536})) return null;
    if (!pairedBank(gate, 512, 2048) or !pairedBank(up, 512, 2048)) return null;
    if (paired_gateup_kernel == null) {
        paired_gateup_kernel = try makeKernel("mlxserve_moe_a4_paired_gateup", &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "inds", "sigtab" }, PAIRED_GATEUP, PAIRED_HEADER);
        log.info("[moe] paired gate/up engaged: rows=8 topk=8\n", .{});
    }
    const g = if (views) |v| v.gate else gate;
    const u = if (views) |v| v.up else up;
    return try apply(paired_gateup_kernel.?, &.{ x, g.w, g.s, g.b, u.w, u.s, u.b, inds, sigtab }, &.{ 8, 8, 512 }, .bfloat16, .{ 32, 256, 64 }, 2, &.{}, s);
}

/// The two routes can belong to different rows. Write each slot before summing in router order.
pub fn pairedReduce(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, shared: ?Shared) !?mlx.mlx_array {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or !@import("../../../mlx/device.zig").device().isG16s()) return null;
    if (!matches(x, .bfloat16, &.{ 8, 8, 512 }) or !matches(inds, .uint32, &.{ 8, 8 }) or !matches(scores, .bfloat16, &.{ 8, 8 })) return null;
    if (!pairedBank(bank, 2048, 512)) return null;
    if (shared) |sh| {
        if (mlx.mlx_array_dtype(sh.down) != .bfloat16 or mlx.mlx_array_size(sh.down) != 8 * 2048) return null;
        if (mlx.mlx_array_dtype(sh.logit) != .bfloat16 or mlx.mlx_array_size(sh.logit) != 8) return null;
    }
    if (paired_down_kernel == null) {
        paired_down_kernel = try makeKernel("mlxserve_moe_a4_paired_down", &.{ "x", "w_q", "scales", "biases", "inds" }, PAIRED_DOWN, PAIRED_HEADER);
        log.info("[moe] paired down engaged: rows=8 topk=8\n", .{});
    }
    if (paired_sum_kernel == null) paired_sum_kernel = try makeKernel("mlxserve_moe_a4_paired_sum", &.{ "act", "scores", "sdown", "glog" }, PAIRED_SUM, PAIRED_HEADER);
    const act = try apply(paired_down_kernel.?, &.{ x, bank.w, bank.s, bank.b, inds }, &.{ 8, 8, 2048 }, .bfloat16, .{ 32, 128, 64 }, 4, &.{}, s);
    defer _ = mlx.mlx_array_free(act);
    const sh = shared orelse Shared{ .down = act, .logit = scores };
    return try apply(paired_sum_kernel.?, &.{ act, scores, sh.down, sh.logit }, &.{ 8, 2048 }, .bfloat16, .{ 32, 64, 8 }, 1, &.{.{ "SHARED", @intFromBool(shared != null) }}, s);
}

fn gateUpTile(rows: c_int, inter: c_int, bits: c_int, solo_dual_nax: bool) c_int {
    if (solo_dual_nax and bits == 8) return ROWS;
    return if (rows >= 3 and @rem(inter, 2 * SGS) == 0) 2 else ROWS;
}

const testing = std.testing;

test "gateUpTile: only solo 8-bit verify narrows on dual NAX" {
    try testing.expectEqual(1, gateUpTile(5, 512, 8, true));
    try testing.expectEqual(2, gateUpTile(5, 512, 8, false));
    try testing.expectEqual(2, gateUpTile(5, 512, 4, true));
    try testing.expectEqual(1, gateUpTile(3, 514, 4, true));
}

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0 * scale;
    const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

const QuantResult = struct { b: Bank, deq: mlx.mlx_array };

fn quantGs(w: mlx.mlx_array, bits: c_int, gs: c_int, s: mlx.mlx_stream) !QuantResult {
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, w, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var b: Bank = .{ .w = mlx.mlx_array_new(), .s = mlx.mlx_array_new(), .b = mlx.mlx_array_new() };
    try mlx.check(mlx.mlx_vector_array_get(&b.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b.s, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&b.b, triple, 2));
    var deq = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(&deq, b.w, b.s, b.b, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, .{ .value = .float32, .has_value = true }, s));
    return .{ .b = b, .deq = deq };
}

fn quant(w: mlx.mlx_array, bits: c_int, s: mlx.mlx_stream) !QuantResult {
    return quantGs(w, bits, 64, s);
}

fn freeBank(b: Bank) void {
    _ = mlx.mlx_array_free(b.w);
    _ = mlx.mlx_array_free(b.s);
    _ = mlx.mlx_array_free(b.b);
}

fn readF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try testing.allocator.alloc(f32, n);
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.Unreadable)[0..n]);
    return out;
}

test "moe affine-4 decode: no worse than the per-slot gather kernels against the f32 truth (Flash Next geometry, K not a whole block)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try routedDecodeCase(4, 64, 2560, 640, 10);
    try routedDecodeCase(3, 64, 2048, 768, 8);
    try routedDecodeCase(3, 32, 2048, 768, 8);
}

test "moe affine decode: 2/5/6/8-bit banks are no worse than the per-slot gather kernels against the f32 truth" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try routedDecodeCase(8, 64, 2048, 512, 8);
    try routedDecodeCase(8, 32, 2048, 512, 8);
    try routedDecodeCase(6, 64, 2048, 512, 8);
    try routedDecodeCase(5, 64, 2048, 512, 8);
    try routedDecodeCase(2, 64, 2048, 512, 8);
}

fn routedDecodeCase(comptime bits: u32, comptime group_size: u32, comptime H: c_int, comptime I: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const gather_qmv_vars = @import("gather_qmv.zig");
    const down_reduce_vars = @import("down_reduce.zig");
    var prng = std.Random.DefaultPrng.init(0xA4E0 + bits + group_size);
    const rnd = prng.random();
    gather_qmv_vars.gqmv_gateup_override = true;
    defer gather_qmv_vars.gqmv_gateup_override = null;
    down_reduce_vars.downred_override = true;
    defer down_reduce_vars.downred_override = null;

    const E: c_int = 16;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const uw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(uw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const g = try quantGs(gw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(g.b);
        _ = mlx.mlx_array_free(g.deq);
    }
    const u = try quantGs(uw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(u.b);
        _ = mlx.mlx_array_free(u.deq);
    }
    const d = try quantGs(dw, @intCast(bits), @intCast(group_size), s);
    defer {
        freeBank(d.b);
        _ = mlx.mlx_array_free(d.deq);
    }
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const all_idx = [10]u32{ 3, 15, 0, 7, 9, 1, 12, 5, 14, 2 };
    const all_scf = [10]f32{ 0.3, 0.2, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.03, 0.02 };
    const idx = all_idx[0..@intCast(TOPK)].*;
    const scf = all_scf[0..@intCast(TOPK)].*;
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const ours = (try decode(s, x, g.b, u.b, d.b, null, null, null, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(ours);
    // The shipped per-slot kernels on the same inputs.
    const act = (try gather_qmv_vars.gatherQmvGateUp(s, x, g.b.w, g.b.s, g.b.b, u.b.w, u.b.s, u.b.b, inds, bits, group_size, .affine, 0)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(act);
    const stock = (try down_reduce_vars.gatherQmvDownReduce(s, act, d.b.w, d.b.s, d.b.b, inds, scores, bits, group_size, .affine)) orelse return error.GatherDeclined;
    defer _ = mlx.mlx_array_free(stock);

    // f32 truth over the dequantized experts.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const gd = try readF32(g.deq, s);
    defer testing.allocator.free(gd);
    const ud = try readF32(u.deq, s);
    defer testing.allocator.free(ud);
    const dd = try readF32(d.deq, s);
    defer testing.allocator.free(dd);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const act_e = try testing.allocator.alloc(f64, @intCast(I));
    defer testing.allocator.free(act_e);
    for (idx, scf) |e, w| {
        for (0..@intCast(I)) |n| {
            var gs: f64 = 0;
            var us: f64 = 0;
            for (0..@intCast(H)) |k| {
                const base = (e * @as(usize, @intCast(I)) + n) * @as(usize, @intCast(H)) + k;
                gs += @as(f64, gd[base]) * xh[k];
                us += @as(f64, ud[base]) * xh[k];
            }
            act_e[n] = gs / (1.0 + @exp(-gs)) * us;
        }
        for (0..@intCast(H)) |h| {
            var acc: f64 = 0;
            for (0..@intCast(I)) |n| acc += @as(f64, dd[(e * @as(usize, @intCast(H)) + h) * @as(usize, @intCast(I)) + n]) * act_e[n];
            truth[h] += w * acc;
        }
    }
    const ho = try readF32(ours, s);
    defer testing.allocator.free(ho);
    const hs = try readF32(stock, s);
    defer testing.allocator.free(hs);
    var se_o: f64 = 0;
    var se_s: f64 = 0;
    for (ho, hs, truth) |o, st, tr| {
        try testing.expect(std.math.isFinite(o));
        se_o += (o - tr) * (o - tr);
        se_s += (st - tr) * (st - tr);
    }
    const rms_o = @sqrt(se_o / @as(f64, @floatFromInt(H)));
    const rms_s = @sqrt(se_s / @as(f64, @floatFromInt(H)));
    testing.expect(rms_o <= rms_s * 1.15 + 1e-6) catch |e| {
        std.debug.print("\n[moe-a4] ours_rms={e:.4} per-slot_rms={e:.4}\n", .{ rms_o, rms_s });
        return e;
    };

    // The shared-expert epilogue is the chain's own rounding: sigmoid, product and sum each in bf16.
    const sd = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(sd);
    const logit = try randBf16(rnd, &.{1}, 4.0, s);
    defer _ = mlx.mlx_array_free(logit);
    const joined = (try decode(s, x, g.b, u.b, d.b, null, .{ .down = sd, .logit = logit }, null, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(joined);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, logit, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, sig, sd, s));
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_add(&want, ours, gated, s));
    const hj = try readF32(joined, s);
    defer testing.allocator.free(hj);
    const hw = try readF32(want, s);
    defer testing.allocator.free(hw);
    try testing.expectEqualSlices(f32, hw, hj);

    // The views production binds: one expert wide, the banks' own buffers, the same bits out.
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(testing.allocator);
    }
    const views = (try bindViews(g.b, u.b, d.b, &owned, testing.allocator, s)) orelse return error.NoViews;
    for (owned.items) |a| try mlx.check(mlx.mlx_array_eval(a));
    inline for (.{ .{ views.gate, g.b }, .{ views.up, u.b }, .{ views.down, d.b } }) |pair| {
        inline for (.{ "w", "s", "b" }) |f| {
            const v = @field(pair[0], f);
            const bank = @field(pair[1], f);
            try testing.expectEqual(mlx.mlx_array_size(bank) / @as(usize, @intCast(E)), mlx.mlx_array_size(v));
            try testing.expectEqual(@intFromPtr(mlx.mlx_array_data_uint32(bank)), @intFromPtr(mlx.mlx_array_data_uint32(v)));
        }
    }
    const viewed = (try decode(s, x, g.b, u.b, d.b, views, null, null, null, inds, scores, sigtab, group_size)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(viewed);
    const hv = try readF32(viewed, s);
    defer testing.allocator.free(hv);
    try testing.expectEqualSlices(f32, ho, hv);
}

test "moe affine-4 decode: an ungated shared expert folded into both kernels is no worse than the separate chain against the f32 truth (Flint, Kolibri-1, Hunyuan 3 geometries)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try ungatedFoldCase(4, 2048, 512, 1024, 6);
    try ungatedFoldCase(4, 2560, 512, 512, 6);
    try ungatedFoldCase(4, 4096, 1536, 1536, 8);
    try ungatedFoldCase(3, 2048, 512, 1024, 6);
}

fn ungatedFoldCase(comptime bits: c_int, comptime H: c_int, comptime I: c_int, comptime SI: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const xfm = @import("../mlp/fused_activations.zig");
    var prng = std.Random.DefaultPrng.init(0xF117 + @as(u64, @intCast(H + bits)));
    const rnd = prng.random();
    const E: c_int = TOPK + 2;
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var banks: [3]Q = undefined;
    var shared: [3]Q = undefined;
    for (&banks, [_][3]c_int{ .{ E, I, H }, .{ E, I, H }, .{ E, H, I } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, bits, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    for (&shared, [_][2]c_int{ .{ SI, H }, .{ SI, H }, .{ H, SI } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, bits, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    defer for (banks ++ shared) |bk| {
        freeBank(bk.b);
        _ = mlx.mlx_array_free(bk.deq);
    };
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    // The top-k experts, out of order, and scores summing to 1.
    var idx: [TOPK]u32 = undefined;
    var scf: [TOPK]f32 = undefined;
    for (&idx, &scf, 0..) |*e, *w, i| {
        e.* = @intCast((i * 3 + 1) % @as(usize, @intCast(E)));
        w.* = @as(f32, @floatFromInt(TOPK - i)) / @as(f32, @floatFromInt(TOPK * (TOPK + 1) / 2));
    }
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    const folded = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, .{ .gate = shared[0].b, .up = shared[1].b, .down = shared[2].b }, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(folded);
    // Today's arm: the routed kernels, then the shared expert as MLX's quantized matmuls in bf16.
    const routed = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(routed);
    var gu: [2]mlx.mlx_array = undefined;
    for (&gu, shared[0..2]) |*o, bk| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(o, x, bk.b.w, bk.b.s, bk.b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(bits), "affine", s));
    }
    defer for (gu) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gu[0], s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, gu[0], sig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, gu[1], s));
    var sdown = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sdown);
    try mlx.check(mlx.mlx_quantized_matmul(&sdown, act, shared[2].b.w, shared[2].b.s, shared[2].b.b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(bits), "affine", s));
    var chain = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_add(&chain, routed, sdown, s));

    // f32 truth over the dequantized weights: routed experts weighted by score, plus the shared one.
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const Mlp = struct {
        fn add(out: []f64, xv: []const f32, g: []const f32, u: []const f32, d: []const f32, e: usize, n_in: usize, n_mid: usize, w: f64) !void {
            const a = try testing.allocator.alloc(f64, n_mid);
            defer testing.allocator.free(a);
            for (0..n_mid) |n| {
                var gs: f64 = 0;
                var us: f64 = 0;
                const base = (e * n_mid + n) * n_in;
                for (0..n_in) |k| {
                    gs += @as(f64, g[base + k]) * xv[k];
                    us += @as(f64, u[base + k]) * xv[k];
                }
                a[n] = gs / (1.0 + @exp(-gs)) * us;
            }
            for (0..n_in) |h| {
                var acc: f64 = 0;
                for (0..n_mid) |n| acc += @as(f64, d[(e * n_in + h) * n_mid + n]) * a[n];
                out[h] += w * acc;
            }
        }
    };
    var deq: [6][]f32 = undefined;
    for (&deq, banks ++ shared) |*o, bk| o.* = try readF32(bk.deq, s);
    defer for (deq) |d| testing.allocator.free(d);
    for (idx, scf) |e, w| try Mlp.add(truth, xh, deq[0], deq[1], deq[2], e, @intCast(H), @intCast(I), w);
    try Mlp.add(truth, xh, deq[3], deq[4], deq[5], 0, @intCast(H), @intCast(SI), 1.0);

    const hf = try readF32(folded, s);
    defer testing.allocator.free(hf);
    const hc = try readF32(chain, s);
    defer testing.allocator.free(hc);
    var se_f: f64 = 0;
    var se_c: f64 = 0;
    for (hf, hc, truth) |f, c, t| {
        try testing.expect(std.math.isFinite(f));
        se_f += (f - t) * (f - t);
        se_c += (c - t) * (c - t);
    }
    const rms_f = @sqrt(se_f / @as(f64, @floatFromInt(H)));
    const rms_c = @sqrt(se_c / @as(f64, @floatFromInt(H)));
    std.debug.print("\n[moe-a4 ungated shared] H={d} I={d} SI={d}: folded_rms={e:.4} chain_rms={e:.4}\n", .{ H, I, SI, rms_f, rms_c });
    try testing.expect(rms_f <= rms_c * 1.15 + 1e-6);
}

test "moe affine-4 decode: a gated shared expert folded into both kernels is no worse than the separate chain against the f32 truth (Qwen4-A3B geometry)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try gatedFoldCase(4, 4, 64, 2048, 512, 1024, 6);
    try gatedFoldCase(4, 4, 64, 2560, 512, 512, 8);
    try gatedFoldCase(3, 3, 64, 2048, 512, 1024, 6);
}

test "moe affine decode: a shared expert stored at another width still folds — 8-bit g128 beside routed 4-bit g64 (oQ4e)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try gatedFoldCase(4, 8, 128, 2048, 512, 1024, 6);
    try gatedFoldCase(4, 8, 128, 2560, 512, 512, 8);
    try gatedFoldCase(4, 6, 128, 2048, 512, 1024, 6);
}

fn gatedFoldCase(comptime bits: c_int, comptime sbits: c_int, comptime sgs: c_int, comptime H: c_int, comptime I: c_int, comptime SI: c_int, comptime TOPK: c_int) !void {
    const s = mlx.gpuStream();
    const xfm = @import("../mlp/fused_activations.zig");
    var prng = std.Random.DefaultPrng.init(0x6A7E + @as(u64, @intCast(H + bits)));
    const rnd = prng.random();
    const E: c_int = TOPK + 2;
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var banks: [3]Q = undefined;
    var shared: [3]Q = undefined;
    for (&banks, [_][3]c_int{ .{ E, I, H }, .{ E, I, H }, .{ E, H, I } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quant(w, bits, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    for (&shared, [_][2]c_int{ .{ SI, H }, .{ SI, H }, .{ H, SI } }) |*bk, sh| {
        const w = try randBf16(rnd, &sh, 0.05, s);
        defer _ = mlx.mlx_array_free(w);
        const q = try quantGs(w, sbits, sgs, s);
        bk.* = .{ .b = q.b, .deq = q.deq };
    }
    defer for (banks ++ shared) |bk| {
        freeBank(bk.b);
        _ = mlx.mlx_array_free(bk.deq);
    };
    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    var idx: [TOPK]u32 = undefined;
    var scf: [TOPK]f32 = undefined;
    for (&idx, &scf, 0..) |*e, *w, i| {
        e.* = @intCast((i * 3 + 1) % @as(usize, @intCast(E)));
        w.* = @as(f32, @floatFromInt(TOPK - i)) / @as(f32, @floatFromInt(TOPK * (TOPK + 1) / 2));
    }
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{TOPK}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{TOPK}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try xfm.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const logit = try randBf16(rnd, &.{1}, 4.0, s);
    defer _ = mlx.mlx_array_free(logit);

    const fold = sharedFold(shared[0].b, shared[1].b, shared[2].b, logit, H, I, .bfloat16) orelse return error.FoldDeclined;
    const folded = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, fold, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(folded);
    // The unfused arm: the routed kernels, then the shared expert's gu→swiglu→down chain,
    // then sigmoid(gate logit) times it, added to the routed sum.
    const routed = (try decode(s, x, banks[0].b, banks[1].b, banks[2].b, null, null, null, null, inds, scores, sigtab, 64)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(routed);
    var gu: [2]mlx.mlx_array = undefined;
    for (&gu, shared[0..2]) |*o, bk| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_quantized_matmul(o, x, bk.b.w, bk.b.s, bk.b.b, true, mlx.mlx_optional_int.some(sgs), mlx.mlx_optional_int.some(sbits), "affine", s));
    }
    defer for (gu) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gu[0], s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, gu[0], sig, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, silu, gu[1], s));
    var sdown = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sdown);
    try mlx.check(mlx.mlx_quantized_matmul(&sdown, act, shared[2].b.w, shared[2].b.s, shared[2].b.b, true, mlx.mlx_optional_int.some(sgs), mlx.mlx_optional_int.some(sbits), "affine", s));
    var lsig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lsig);
    try mlx.check(mlx.mlx_sigmoid(&lsig, logit, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, lsig, sdown, s));
    var chain = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chain);
    try mlx.check(mlx.mlx_add(&chain, routed, gated, s));

    // f32 truth: routed experts weighted by score, plus sigmoid(logit) times the shared one.
    const lh = try readF32(logit, s);
    defer testing.allocator.free(lh);
    const gate_w: f64 = 1.0 / (1.0 + @exp(-@as(f64, lh[0])));
    const xh = try readF32(x, s);
    defer testing.allocator.free(xh);
    const truth = try testing.allocator.alloc(f64, @intCast(H));
    defer testing.allocator.free(truth);
    @memset(truth, 0);
    const Mlp = struct {
        fn add(out: []f64, xv: []const f32, g: []const f32, u: []const f32, d: []const f32, e: usize, n_in: usize, n_mid: usize, w: f64) !void {
            const a = try testing.allocator.alloc(f64, n_mid);
            defer testing.allocator.free(a);
            for (0..n_mid) |n| {
                var gs: f64 = 0;
                var us: f64 = 0;
                const base = (e * n_mid + n) * n_in;
                for (0..n_in) |k| {
                    gs += @as(f64, g[base + k]) * xv[k];
                    us += @as(f64, u[base + k]) * xv[k];
                }
                a[n] = gs / (1.0 + @exp(-gs)) * us;
            }
            for (0..n_in) |h| {
                var acc: f64 = 0;
                for (0..n_mid) |n| acc += @as(f64, d[(e * n_in + h) * n_mid + n]) * a[n];
                out[h] += w * acc;
            }
        }
    };
    var deq: [6][]f32 = undefined;
    for (&deq, banks ++ shared) |*o, bk| o.* = try readF32(bk.deq, s);
    defer for (deq) |d| testing.allocator.free(d);
    for (idx, scf) |e, w| try Mlp.add(truth, xh, deq[0], deq[1], deq[2], e, @intCast(H), @intCast(I), w);
    try Mlp.add(truth, xh, deq[3], deq[4], deq[5], 0, @intCast(H), @intCast(SI), gate_w);

    const hf = try readF32(folded, s);
    defer testing.allocator.free(hf);
    const hc = try readF32(chain, s);
    defer testing.allocator.free(hc);
    var se_f: f64 = 0;
    var se_c: f64 = 0;
    for (hf, hc, truth) |f, c, t| {
        try testing.expect(std.math.isFinite(f));
        se_f += (f - t) * (f - t);
        se_c += (c - t) * (c - t);
    }
    const rms_f = @sqrt(se_f / @as(f64, @floatFromInt(H)));
    const rms_c = @sqrt(se_c / @as(f64, @floatFromInt(H)));
    std.debug.print("\n[moe-a4 gated shared] H={d} I={d} SI={d}: folded_rms={e:.4} chain_rms={e:.4}\n", .{ H, I, SI, rms_f, rms_c });
    try testing.expect(rms_f <= rms_c * 1.15 + 1e-6);
}

test "moe affine-4 decode: declines mismatched bit-widths" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0xA4DC);
    const rnd = prng.random();
    const H: c_int = 128;
    const I: c_int = 64;
    const E: c_int = 4;
    const gw = try randBf16(rnd, &.{ E, I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(gw);
    const dw = try randBf16(rnd, &.{ E, H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(dw);
    const swg = try randBf16(rnd, &.{ I, H }, 0.05, s);
    defer _ = mlx.mlx_array_free(swg);
    const swd = try randBf16(rnd, &.{ H, I }, 0.05, s);
    defer _ = mlx.mlx_array_free(swd);

    const specs = [9]struct { w: mlx.mlx_array, bits: c_int }{
        .{ .w = gw, .bits = 2 },
        .{ .w = dw, .bits = 2 },
        .{ .w = gw, .bits = 8 },
        .{ .w = dw, .bits = 8 },
        .{ .w = gw, .bits = 3 },
        .{ .w = dw, .bits = 3 },
        .{ .w = dw, .bits = 4 },
        .{ .w = swg, .bits = 4 },
        .{ .w = swd, .bits = 4 },
    };
    const Q = struct { b: Bank, deq: mlx.mlx_array };
    var qb: [9]Q = undefined;
    for (&qb, specs) |*q, sp| {
        const r = try quant(sp.w, sp.bits, s);
        q.* = .{ .b = r.b, .deq = r.deq };
    }
    defer for (qb) |q| {
        freeBank(q.b);
        _ = mlx.mlx_array_free(q.deq);
    };

    const x = try randBf16(rnd, &.{H}, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const idx = [2]u32{ 0, 2 };
    const scf = [2]f32{ 0.6, 0.4 };
    const inds = mlx.mlx_array_new_data(&idx, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc32 = mlx.mlx_array_new_data(&scf, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc32);
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));
    const sigtab = try @import("../mlp/fused_activations.zig").swigluSigTable(s, .bfloat16, std.heap.c_allocator);

    // Positive control: 3/3/3 at the same geometry succeeds.
    const ok3 = (try decode(s, x, qb[4].b, qb[4].b, qb[5].b, null, null, null, null, inds, scores, sigtab, 64)) orelse return error.DecodeDeclined;
    defer _ = mlx.mlx_array_free(ok3);
    // 2-bit gate+up with an 8-bit down declines.
    try testing.expect((try decode(s, x, qb[0].b, qb[0].b, qb[3].b, null, null, null, null, inds, scores, sigtab, 64)) == null);
    // Mismatched gate/up (3-bit) vs down (4-bit) declines.
    try testing.expect((try decode(s, x, qb[4].b, qb[4].b, qb[6].b, null, null, null, null, inds, scores, sigtab, 64)) == null);
    // 3-bit routed with 4-bit ungated shared declines.
    try testing.expect((try decode(s, x, qb[4].b, qb[4].b, qb[5].b, null, null, null, .{ .gate = qb[7].b, .up = qb[7].b, .down = qb[8].b }, inds, scores, sigtab, 64)) == null);
}

test "paired projections select only measured eight-row G16S geometry" {
    const device = @import("../../../mlx/device.zig");
    const prev = device.device_override;
    defer device.device_override = prev;
    device.device_override = .{ .gen = 16, .apple_suffix = 's' };
    try testing.expect(pairRoutes(8, 1, 4, 64));
    try testing.expect(!pairRoutes(1, 8, 4, 64));
    try testing.expect(!pairRoutes(2, 4, 4, 64));
    try testing.expect(!pairRoutes(4, 2, 4, 64));
    try testing.expect(!pairRoutes(8, 1, 8, 64));
    try testing.expect(!pairRoutes(8, 1, 4, 32));
    device.device_override = .{ .gen = 16, .apple_suffix = 'g' };
    try testing.expect(!pairRoutes(8, 1, 4, 64));
    device.device_override = .{ .gen = 17, .nax = true };
    try testing.expect(!pairRoutes(8, 1, 4, 64));
}
