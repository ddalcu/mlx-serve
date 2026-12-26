//! MXFP8 products of our own on CUDA: the bits of `mxfp8_cuda.forward`, but x is quantized once for every weight it
//! meets, and an MLP's activation leaves the GEMM as the next one's FP8 input.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const cuda = @import("../cuda_launch.zig");
const embed_device = @import("../embed_device.zig");
const mxfp8 = @import("mxfp8_cuda.zig");
const fused_act = @import("../mlp/fused_activations.zig");
const Array = ops.Array;
const Graph = ops.Graph;
const Weight = mxfp8.Weight;
const HEADER = kernelSource("kernels/linear/gemm_mxfp8_cuda_header.cu");

/// Rows as MXFP8: e4m3 [L, K] and one ue8m0 scale per 32 columns, [L, K / 32]. Made only on compute capability 12,
/// the one whose tensor cores take the GEMM: elsewhere the caller keeps its op chain.
pub const Rows = struct { q: Array, scales: Array };

const BM = 128;
const BN = 256;
const STAGES = 3;
const shared_bytes = (BM + BN) * (STAGES * 64 + 2 * 16);

pub const add_kernel: cuda.Kernel = .{
    .name = "msv_gemm_mxfp8_add",
    .inputs = &.{ "x", "xs", "x2", "xs2", "w", "ws", "res", "gate", "mod" },
    .outputs = &.{"y"},
    .body = kernelSource("kernels/linear/gemm_mxfp8_cuda_add.cu"),
    .header = HEADER,
    .shared_bytes = shared_bytes,
};
pub const swiglu_kernel: cuda.Kernel = .{
    .name = "msv_gemm_mxfp8_swiglu",
    .inputs = &.{ "x", "xs", "w", "ws", "sigtab" },
    .outputs = &.{ "q", "qs" },
    .body = kernelSource("kernels/linear/gemm_mxfp8_cuda_swiglu.cu"),
    .header = HEADER,
    .shared_bytes = shared_bytes,
};
pub const heads_kernel: cuda.Kernel = .{
    .name = "msv_gemm_mxfp8_heads",
    .inputs = &.{ "x", "xs", "w", "ws", "sigtab", "qn", "kn", "cs", "sn", "eps" },
    .outputs = &.{ "y", "q", "qs" },
    .body = kernelSource("kernels/linear/gemm_mxfp8_cuda_heads.cu"),
    .header = HEADER ++ kernelSource("kernels/dit/dit_qkv_header.cu"),
    .shared_bytes = shared_bytes,
};
pub const quantize_kernel: cuda.Kernel = .{
    .name = "msv_mxfp8_quantize",
    .inputs = &.{ "x", "rows", "gate" },
    .outputs = &.{ "q", "qs" },
    .body = kernelSource("kernels/linear/mxfp8_quantize.cu"),
    .header = HEADER,
};
pub const ada_norm_kernel: cuda.Kernel = .{
    .name = "msv_dit_ada_norm_mxfp8",
    .inputs = &.{ "x", "w", "b", "mod" },
    .outputs = &.{ "q", "qs" },
    .body = kernelSource("kernels/dit/ada_norm_mxfp8.cu"),
    .header = HEADER,
};

fn bytes(g: *Graph, a: Array) !Array {
    return g.call(mlx.mlx_view, .{ a, .uint8 });
}

/// Rows lo..hi of SDPA's bf16 output [1, H, L, 128], its heads merged, times sigmoid(`gate`) of the same shape and
/// dtype; null off the route.
pub fn quantizeHeads(g: *Graph, at: Array, gate: ?Array, lo: c_int, hi: c_int) !?Rows {
    const sh = ops.shape(at);
    if (!embed_device.enabled(g.s) or ops.dtype(at) != .bfloat16 or sh.len != 4 or sh[0] != 1 or @rem(sh[1], 4) != 0 or sh[3] != 128) return null;
    if (gate) |t| if (ops.dtype(t) != .bfloat16 or !std.mem.eql(c_int, ops.shape(t), sh)) return null;
    const l, const k = .{ hi - lo, sh[1] * 128 };
    const blocks = @divTrunc(@as(i64, l) * @divExact(k, 32) + 255, 256) * 256;
    if (blocks > std.math.maxInt(c_int)) return null;
    // Without a gate the slot takes a value of its own: `at` bound twice costs 7 ms a FLUX.2 step on an RTX 5060 Ti.
    const t = gate orelse try g.zeros(&.{1}, .bfloat16);
    const o = try cuda.launchGraph(g, quantize_kernel, .{ at, try g.fromSlice(i32, &.{ lo, hi }, &.{2}), t }, .{
        .{ .shape = &.{ l, k }, .dtype = .uint8 }, .{ .shape = &.{ l, @divExact(k, 32) }, .dtype = .uint8 },
    }, .{ @intCast(blocks), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ "K_", k }, .{ "GATED_", @intFromBool(gate != null) } }, "[w8a8] FP8 rows engaged: K={d}\n", .{k});
    return .{ .q = o[0], .scales = o[1] };
}

/// The residual stream's dtypes.
fn streams(x: Array) bool {
    return ops.dtype(x) == .float32 or ops.dtype(x) == .bfloat16;
}

pub const Norm = union(enum) {
    /// LayerNorm without affine, eps 1e-6.
    layer,
    /// RMSNorm by `w`; `eps` in whole millionths, one at least.
    rms: struct { w: Array, eps: f32 },
};

/// Whether `a` holds N values for every row, or with `mod` (i32 [L]) rows of N of which row r takes `mod[r]`.
fn modulates(a: Array, mod: ?Array, l: c_int, n: c_int) bool {
    const sh = ops.shape(a);
    if (sh.len == 0 or sh[sh.len - 1] != n) return false;
    const m = mod orelse return mlx.mlx_array_size(a) == @as(usize, @intCast(n));
    return ops.dtype(m) == .int32 and mlx.mlx_array_size(m) == @as(usize, @intCast(l));
}

/// norm(x) * (scale + 1) + shift of f32 or bf16 x [1, L, K], scale and shift as `modulates` has them. Rounds once, where the
/// op chain passes through bf16 first.
pub fn adaNorm(g: *Graph, x: Array, norm: Norm, scale: Array, shift: Array, mod: ?Array) !?Rows {
    const sh = ops.shape(x);
    const millionths = if (norm == .rms) norm.rms.eps * 1e6 else 0;
    const eps = @round(millionths);
    if (norm == .rms and (eps < 1 or @abs(millionths - eps) > 0.01)) return null;
    if (!embed_device.enabled(g.s) or sh.len != 3 or sh[0] != 1 or @rem(sh[2], 256) != 0 or !streams(x)) return null;
    if (!modulates(scale, mod, sh[1], sh[2]) or !modulates(shift, mod, sh[1], sh[2])) return null;
    var w = try g.add(scale, try g.scalar(1.0, .float32));
    if (norm == .rms) w = try g.mul(w, norm.rms.w);
    const b = try g.astype(shift, .float32);
    const o = try cuda.launchGraph(g, ada_norm_kernel, .{ x, w, b, mod orelse w }, .{
        .{ .shape = &.{ sh[1], sh[2] }, .dtype = .uint8 }, .{ .shape = &.{ sh[1], @divExact(sh[2], 32) }, .dtype = .uint8 },
    }, .{ sh[1] * 128, 1, 1 }, .{ 128, 1, 1 }, &.{ .{ "K_", sh[2] }, .{ "RMS_", @intFromFloat(eps) }, .{ "MODS_", @intFromBool(mod != null) } }, "[w8a8] adaLN to FP8 rows engaged: K={d}\n", .{sh[2]});
    return .{ .q = o[0], .scales = o[1] };
}

fn args(k: c_int) [6]cuda.Arg {
    // x is read once per group, a group's weights stay in L2: three quarters of a GB10's 24 MB.
    const group: c_int = std.math.clamp(@divTrunc(18 << 20, k * BN), 1, 6);
    return .{ .{ "BM_", BM }, .{ "BN_", BN }, .{ "WARPS_M_", BM / 64 }, .{ "WARPS_N_", BN / 64 }, .{ "STAGES_", STAGES }, .{ "GROUP_N_", group } };
}

fn grid(l: c_int, n: c_int) [3]c_int {
    return .{ @divTrunc(l + BM - 1, BM) * @divExact(n, BN) * 256, 1, 1 };
}

/// The kernel loads 16 scales at a time, or twice 8: x is a multiple of 256 wide, the first piece of two one of 512.
fn rowsMatch(w: *const Weight, k: c_int, k0: c_int) bool {
    const sh = mlx.getShape(w.scales);
    return sh.len == 2 and sh[1] * 32 == k and @rem(k, 256) == 0 and (k0 == k or @rem(k0, 512) == 0) and @rem(sh[0], BN) == 0;
}

/// `res` + `gate` * ([x | x2] @ W^T) in the dtype of `res`, the multiply bf16 as the op chain has it: `res` f32 or bf16
/// [1, L, N], `gate` bf16 as `modulates` has it. Null when a shape or dtype is not the kernel's.
pub fn matmulAdd(g: *Graph, x: Rows, x2: ?Rows, w: *const Weight, res: Array, gate: Array, mod: ?Array) !?Array {
    const sh = ops.shape(x.q);
    const k = sh[1] + if (x2) |b| ops.shape(b.q)[1] else 0;
    const n = mlx.getShape(w.scales)[0];
    const b = x2 orelse x;
    if (!rowsMatch(w, k, sh[1]) or ops.shape(b.q)[0] != sh[0] or !streams(res) or ops.dtype(gate) != .bfloat16) return null;
    if (!std.mem.eql(c_int, ops.shape(res), &.{ 1, sh[0], n }) or !modulates(gate, mod, sh[0], n)) return null;
    const a = args(k) ++ [_]cuda.Arg{ .{ "N_", n }, .{ "K_", k }, .{ "K0_", sh[1] }, .{ "MODS_", @intFromBool(mod != null) } };
    return (try cuda.launchGraph(g, add_kernel, .{ x.q, x.scales, b.q, b.scales, try bytes(g, w.w), w.scales, res, gate, mod orelse x.q }, .{
        .{ .shape = &.{ 1, sh[0], n }, .dtype = ops.dtype(res) },
    }, grid(sh[0], n), .{ 256, 1, 1 }, &a, "[w8a8] FP8 GEMM + residual engaged: rows={d} N={d} K={d}\n", .{ sh[0], n, k }))[0];
}

pub const Act = enum {
    /// silu(gate) * up, W's rows F gates, then F ups.
    silu,
    /// (4 tanh(gate / 4) sigmoid(gate)) * (25 tanh(up / 25)), W's rows F ups, then F gates.
    situ,
};

/// The gated activation of x @ W^T in FP8.
pub fn glu(g: *Graph, x: Rows, w: *const Weight, act: Act) !?Rows {
    const sh = ops.shape(x.q);
    const l, const k = .{ sh[0], sh[1] };
    if (!rowsMatch(w, k, k)) return null;
    const f = @divExact(mlx.getShape(w.scales)[0], 2);
    const o = try cuda.launchGraph(g, swiglu_kernel, .{ x.q, x.scales, try bytes(g, w.w), w.scales, try fused_act.sigmoidTableFor(g.s, .bfloat16) }, .{
        .{ .shape = &.{ l, f }, .dtype = .uint8 }, .{ .shape = &.{ l, @divExact(f, 32) }, .dtype = .uint8 },
    }, grid(l, 2 * f), .{ 256, 1, 1 }, &(args(k) ++ [_]cuda.Arg{ .{ "F_", f }, .{ "K_", k }, .{ "SITU_", @intFromBool(act == .situ) } }), "[w8a8] FP8 GEMM + GLU engaged: rows={d} F={d} K={d}\n", .{ l, f, k });
    return .{ .q = o[0], .scales = o[1] };
}

/// What a projection's leading rows are: `q` 128-wide heads under RMS norm `qn`, `k` under `kn` (bf16 [128] each), both
/// with RoPE by the f32 [L, 64] angles on neighbouring columns, or by [L, `half`] on columns `half` apart (those past
/// 2 * `half` stay), then `v` plain ones.
pub const Heads = struct { q: c_int = 0, k: c_int = 0, v: c_int = 0, qn: Array, kn: Array, cos: Array, sin: Array, eps: f32, half: c_int = 0 };
pub const Split = struct { y: Array, act: Rows };

/// x @ W^T: `h`'s heads in bf16, heads-major [heads, L, 128], and silu(gate) * up of W's other rows (F gates, then F
/// ups; an empty stub when there are none) in FP8.
pub fn matmulHeads(g: *Graph, x: Rows, w: *const Weight, h: Heads) !?Split {
    const sh = ops.shape(x.q);
    const l, const k = .{ sh[0], sh[1] };
    if (!rowsMatch(w, k, k)) return null;
    const n = mlx.getShape(w.scales)[0];
    const count = h.q + h.k + h.v;
    const f = @divTrunc(n - count * 128, 2);
    if (f < 0 or @rem(count * 128, BN) != 0) return null;
    for ([_]Array{ h.qn, h.kn }) |a| if (ops.dtype(a) != .bfloat16 or mlx.mlx_array_size(a) != 128) return null;
    if (h.half < 0 or h.half > 64 or @rem(h.half, 4) != 0) return null;
    const angles: usize = @intCast(if (h.half > 0) h.half else 64);
    for ([_]Array{ h.cos, h.sin }) |a| if (ops.dtype(a) != .float32 or mlx.mlx_array_size(a) != @as(usize, @intCast(l)) * angles) return null;
    const o = try cuda.launchGraph(g, heads_kernel, .{ x.q, x.scales, try bytes(g, w.w), w.scales, try fused_act.sigmoidTableFor(g.s, .bfloat16), h.qn, h.kn, h.cos, h.sin, try g.scalar(h.eps, .float32) }, .{
        .{ .shape = &.{ count, l, 128 }, .dtype = .bfloat16 }, .{ .shape = &.{ l, @max(f, 1) }, .dtype = .uint8 }, .{ .shape = &.{ l, @max(@divTrunc(f, 32), 1) }, .dtype = .uint8 },
    }, grid(l, n), .{ 256, 1, 1 }, &(args(k) ++ [_]cuda.Arg{ .{ "HEADS_", count }, .{ "QN_", h.q }, .{ "KN_", h.k }, .{ "F_", f }, .{ "K_", k }, .{ "HALF_", h.half } }), "[w8a8] FP8 GEMM + heads engaged: rows={d} heads={d} F={d} K={d}\n", .{ l, count, f, k });
    return .{ .y = o[0], .act = .{ .q = o[1], .scales = o[2] } };
}

/// A pre-norm adaLN block, attention then a gated MLP, in FP8 end to end: every GEMM reads the FP8 rows the step before
/// it wrote.
pub const Block = struct {
    norms: [2]Norm,
    /// Scale (without its 1), shift and output gate of the attention, then of the MLP, as `modulates` has them with `mod`.
    mods: [6]Array,
    mod: ?Array = null,
    /// q, k, v, attention out, the MLP's gate and up in one, MLP out.
    w: [6]*const Weight,
    /// The first weight holds q's rows, then k's, then v's; the next two are not read.
    joined: bool = false,
    /// Its sigmoid scales the attention's heads.
    gate: ?*const Weight = null,
    act: Act = .silu,
    /// Heads of q and of k and v, 128 wide.
    heads: [2]c_int,
    /// The heads' norms and RoPE table; the counts are filled in here.
    pos: Heads,
    /// Keys and values [1, heads[1], P, 128] in front of the block's own.
    prefix: ?[2]Array = null,

    /// Null when a shape or dtype is not the kernels'.
    pub fn forward(b: *const Block, parent: *Graph, x: Array) !?Array {
        var g = parent.scope();
        defer g.deinit();
        const rows = (try adaNorm(&g, x, b.norms[0], b.mods[0], b.mods[1], b.mod)) orelse return null;
        // All heads-major: the output gate meets SDPA's output as it lies.
        var h: [4]?Array = @splat(null);
        if (b.joined) {
            var p = b.pos;
            p.q, p.k, p.v = .{ b.heads[0], b.heads[1], b.heads[1] };
            const y = try g.expandDims(((try matmulHeads(&g, rows, b.w[0], p)) orelse return null).y, 0);
            for (h[0..3], [_]c_int{ 0, p.q, p.q + p.k }, [_]c_int{ p.q, p.k, p.v }) |*out, at, n| out.* = try g.sliceAxis(y, 1, at, at + n);
        }
        for (&h, [_]?*const Weight{ b.w[0], b.w[1], b.w[2], b.gate }, 0..) |*out, w, i| {
            if (out.* != null) continue;
            var p = b.pos;
            p.q, p.k, p.v = .{ if (i == 0) b.heads[0] else 0, if (i == 1) b.heads[1] else 0, if (i > 1) b.heads[3 - i] else 0 };
            out.* = try g.expandDims(((try matmulHeads(&g, rows, w orelse continue, p)) orelse return null).y, 0);
        }
        if (b.prefix) |p| for (h[1..3], p) |*own, before| {
            own.* = try g.concat(&.{ before, own.*.? }, 2);
        };
        const attn = try g.sdpa(h[0].?, h[1].?, h[2].?, 1.0 / @sqrt(128.0), .none);
        const attn_rows = (try quantizeHeads(&g, attn, h[3], 0, ops.shape(x)[1])) orelse return null;
        const x1 = (try matmulAdd(&g, attn_rows, null, b.w[3], x, b.mods[2], b.mod)) orelse return null;
        const act = (try glu(&g, (try adaNorm(&g, x1, b.norms[1], b.mods[3], b.mods[4], b.mod)) orelse return null, b.w[4], b.act)) orelse return null;
        return try parent.keep((try matmulAdd(&g, act, null, b.w[5], x1, b.mods[5], b.mod)) orelse return null);
    }
};

// ── tests ──

const randn = @import("../dit/testkit.zig").randn;
const parity = @import("../../testing/parity.zig");
const dit_kernels = @import("../dit/dit_kernels.zig");
const rope = @import("../dit/rope.zig");

fn dense(g: *Graph, q: Array, scales: Array) !Array {
    return g.call(mlx.mlx_dequantize, .{ try g.call(mlx.mlx_view, .{ q, .uint32 }), scales, Array{ .ctx = null }, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", Array{ .ctx = null }, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
}

/// Row r's modulation row out of three, i32 [L].
fn rowsOf3(g: *Graph, l: c_int) !Array {
    var rows: [512]i32 = undefined;
    for (rows[0..@intCast(l)], 0..) |*r, i| r.* = @intCast(i * 5 % 7 % 3);
    return g.fromSlice(i32, rows[0..@intCast(l)], &.{l});
}

/// `got` is as close to the f32 `truth` as `ref`, to 2%.
fn expectNoWorse(g: *Graph, got: Array, ref: Array, truth: Array) !void {
    const t = try g.contiguous(truth);
    const ours = try parity.testErrVsTruth(try g.astype(got, .float32), t, g.s);
    const theirs = try parity.testErrVsTruth(try g.astype(ref, .float32), t, g.s);
    try std.testing.expect(theirs.rms > 0 and ours.rms <= theirs.rms * 1.02);
}

/// MLX's own MXFP8 of bf16 `x`, K columns.
fn mlxRows(g: *Graph, x: Array, k: c_int) !Rows {
    const w = try Weight.fromDense(try g.reshape(x, &.{ -1, k }), g.s);
    return .{ .q = try bytes(g, try g.adopt(w.w)), .scales = try g.adopt(w.scales) };
}

/// [x | x2] @ W^T alone, bf16.
fn product(g: *Graph, x: Rows, x2: ?Rows, w: *const Weight) !Array {
    const n = mlx.getShape(w.scales)[0];
    const zero = try g.zeros(&.{ 1, ops.shape(x.q)[0], n }, .float32);
    return g.astype((try matmulAdd(g, x, x2, w, zero, try g.ones(&.{n}, .bfloat16), null)).?, .bfloat16);
}

fn expectRows(got: Rows, want: Rows) !void {
    try ops.expectBitEqual(got.q, want.q);
    try ops.expectBitEqual(got.scales, want.scales);
}

test "mxfp8 gemm: no worse than MLX's qqmm, and each fused step is its op chain bit for bit" {
    const state = @import("../dit/w8a8.zig").w8a8State();
    const prev = state.cuda_fp8;
    defer state.cuda_fp8 = prev;
    state.cuda_fp8 = true;
    const s = mlx.gpuStream();
    if (!mxfp8.enabled() or !embed_device.enabled(s)) return error.SkipZigTest;
    // 77 rows end inside a tile; with p = 0 the split product is an MLP's own; 768 columns end inside a load of scales.
    for ([_][4]c_int{ .{ 300, 1024, 1536, 512 }, .{ 77, 1024, 0, 1024 }, .{ 130, 768, 1536, 768 } }) |d| {
        const l, const k, const p, const f = d;
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const x = try randn(&g, &.{ 1, l, k }, 1, .bfloat16, 1);
        // Rows of very different size: a scale read for the wrong row or block shows.
        const spread = try g.exp(try randn(&g, &.{ p + 2 * f, 1 }, 5, .float32, 1));
        var w = try Weight.fromDense(try g.astype(try g.mul(try randn(&g, &.{ p + 2 * f, k }, 3, .float32, 0.03), spread), .bfloat16), s);
        defer w.deinit();
        const xq = try mlxRows(&g, x, k);
        const y = try product(&g, xq, null, &w);
        const truth = try g.matmul(try dense(&g, xq.q, xq.scales), try g.transpose(try dense(&g, w.w, w.scales), &.{ 1, 0 }));
        try expectNoWorse(&g, y, try g.adopt(try mxfp8.forward(x, &w, s)), truth);

        const angle = try randn(&g, &.{ 1, 1, l, 64 }, 8, .float32, 1);
        const n = @divExact(p, 384);
        const h: Heads = .{ .q = n, .k = n, .v = n, .qn = try randn(&g, &.{128}, 9, .bfloat16, 1), .kn = try randn(&g, &.{128}, 10, .bfloat16, 1), .cos = try g.cos(angle), .sin = try g.sin(angle), .eps = 1e-5 };
        const got = if (p > 0) (try matmulHeads(&g, xq, &w, h)).?.act else (try glu(&g, xq, &w, .silu)).?;
        if (p > 0) {
            const lay: dit_kernels.QkvLayout = .{ .heads = n, .kv_heads = n, .q_off = 0, .k_off = n * 128, .v_off = n * 256 };
            const want = (try dit_kernels.qkvHeadsCuda(&g, @splat(y), lay, h.qn, h.kn, h.cos, h.sin, h.eps)).?;
            const all = (try matmulHeads(&g, xq, &w, h)).?.y;
            for ([_]Array{ want.q, want.k, want.v }, 0..) |part, i| {
                const at0: c_int = n * @as(c_int, @intCast(i));
                try ops.expectBitEqual(try g.contiguous(try g.sliceAxis(all, 0, at0, at0 + n)), try g.reshape(part, &.{ n, l, 128 }));
            }
        }
        const chains = struct {
            /// RoPE on columns `hd.half` apart of n RMS-normed heads, [n, L, 128].
            fn half(c: *Graph, a: Array, hd: Heads, dt: mlx.mlx_dtype) !Array {
                const rows4 = try c.reshape(try c.astype(a, dt), &.{ 1, ops.shape(a)[1], hd.q, 128 });
                const ang = [_]c_int{ 1, ops.shape(a)[1], 1, hd.half };
                const r = try rope.ropeSplitHalf(c, try c.astype(try c.rmsNorm(rows4, hd.qn, hd.eps), .float32), try c.reshape(hd.cos, &ang), try c.reshape(hd.sin, &ang), hd.half);
                return c.contiguous(try c.reshape(try c.transpose(r, &.{ 0, 2, 1, 3 }), &.{ hd.q, -1, 128 }));
            }
            fn situ(c: *Graph, ab: Array, width: c_int) !Array {
                const up, const b = .{ try c.sliceAxis(ab, 1, 0, width), try c.sliceAxis(ab, 1, width, 2 * width) };
                const t = try c.mulScalar(try c.mul(try c.tanh(try c.mulScalar(b, 0.25)), try c.sigmoid(b)), 4);
                return c.contiguous(try c.mul(t, try c.mulScalar(try c.tanh(try c.mulScalar(up, 1.0 / 25.0)), 25)));
            }
        };
        if (p > 0) {
            // Over the whole head, and with its last 32 columns unrotated.
            for ([_]c_int{ 64, 48 }) |half| {
                var h2 = h;
                h2.half = half;
                h2.cos, h2.sin = .{ try g.contiguous(try g.sliceAxis(h.cos, 3, 0, half)), try g.contiguous(try g.sliceAxis(h.sin, 3, 0, half)) };
                const q = try g.contiguous(try g.sliceAxis((try matmulHeads(&g, xq, &w, h2)).?.y, 0, 0, n));
                try expectNoWorse(&g, q, try g.astype(try chains.half(&g, try g.sliceAxis(y, 2, 0, n * 128), h2, .bfloat16), .bfloat16), try chains.half(&g, try g.sliceAxis(try g.reshape(truth, &.{ 1, l, -1 }), 2, 0, n * 128), h2, .float32));
            }
        } else {
            const s8 = (try glu(&g, xq, &w, .situ)).?;
            const c8 = try mlxRows(&g, try chains.situ(&g, try g.reshape(y, &.{ l, -1 }), f), f);
            try expectNoWorse(&g, try dense(&g, s8.q, s8.scales), try dense(&g, c8.q, c8.scales), try chains.situ(&g, truth, f));
        }

        const gate = try g.sliceAxis(y, 2, p, p + f);
        const act = try g.mul(try g.mul(gate, try g.sigmoid(gate)), try g.sliceAxis(y, 2, p + f, p + 2 * f));
        try expectRows(got, try mlxRows(&g, act, f));

        const at = try randn(&g, &.{ 1, 4, l, 128 }, 2, .bfloat16, 1);
        const merged = try g.contiguous(try g.reshape(try g.transpose(at, &.{ 0, 2, 1, 3 }), &.{ 1, l, 512 }));
        const hq = (try quantizeHeads(&g, at, null, 0, l)).?;
        try expectRows(hq, try mlxRows(&g, merged, 512));
        try expectRows((try quantizeHeads(&g, at, null, 20, 60)).?, try mlxRows(&g, try g.sliceAxis(merged, 1, 20, 60), 512));
        const open = try randn(&g, &.{ 1, 4, l, 128 }, 11, .bfloat16, 1);
        const gated = struct {
            fn of(c: *Graph, a: Array, t: Array, dt: mlx.mlx_dtype) !Array {
                const y2 = try c.mul(try c.astype(a, dt), try c.sigmoid(try c.astype(t, dt)));
                return c.contiguous(try c.reshape(try c.transpose(y2, &.{ 0, 2, 1, 3 }), &.{ -1, 512 }));
            }
        };
        const gq = (try quantizeHeads(&g, at, open, 0, l)).?;
        const gc = try mlxRows(&g, try gated.of(&g, at, open, .bfloat16), 512);
        try expectNoWorse(&g, try dense(&g, gq.q, gq.scales), try dense(&g, gc.q, gc.scales), try gated.of(&g, at, open, .float32));

        var w2 = try Weight.fromDense(try randn(&g, &.{ 512, 512 + f }, 4, .bfloat16, 0.03), s);
        defer w2.deinit();
        const o = try product(&g, hq, got, &w2);
        try ops.expectBitEqual(o, try product(&g, try mlxRows(&g, try g.concat(&.{ merged, act }, 2), 512 + f), null, &w2));
        const res = try randn(&g, &.{ 1, l, 512 }, 6, .float32, 1);
        const t = try randn(&g, &.{512}, 7, .bfloat16, 1);
        try ops.expectBitEqual((try matmulAdd(&g, hq, got, &w2, res, t, null)).?, try g.add(res, try g.mul(t, o)));
        const res16 = try g.astype(res, .bfloat16);
        try ops.expectBitEqual((try matmulAdd(&g, hq, got, &w2, res16, t, null)).?, try g.astype(try g.add(try g.astype(res16, .float32), try g.mul(t, o)), .bfloat16));
        // Three gates, each row under its own.
        const mod = try rowsOf3(&g, l);
        const t3 = try randn(&g, &.{ 3, 512 }, 12, .bfloat16, 1);
        try ops.expectBitEqual((try matmulAdd(&g, hq, got, &w2, res, t3, mod)).?, try g.add(res, try g.mul(try g.take(t3, mod, 0), o)));
        // 544 columns end inside half a load of scales.
        var odd = try Weight.fromDense(try randn(&g, &.{ 512, 544 }, 4, .bfloat16, 0.03), s);
        defer odd.deinit();
        try std.testing.expect(try glu(&g, try mlxRows(&g, try g.sliceAxis(x, 2, 0, 544), 544), &odd, .silu) == null);
    }
}

test "mxfp8 ada norm: no worse than the modulated LayerNorm and RMSNorm chains" {
    if (!embed_device.enabled(mlx.gpuStream())) return error.SkipZigTest;
    // 4096 columns are one scale a thread, 1536 leave threads idle, 5376 and 6144 give some two.
    for ([_]c_int{ 1536, 4096, 5376, 6144 }) |k| {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const x = try g.add(try randn(&g, &.{ 1, 9, k }, 1, .float32, 3), try g.scalar(0.7, .float32));
        const scale = try randn(&g, &.{ 1, 1, k }, 2, .bfloat16, 1);
        const shift = try randn(&g, &.{ 1, 1, k }, 3, .bfloat16, 0.5);
        const weight = try randn(&g, &.{k}, 4, .bfloat16, 1);
        const w = try g.reshape(try g.add(scale, try g.scalar(1.0, .float32)), &.{k});
        const b = try g.reshape(try g.astype(shift, .float32), &.{k});
        for ([_]f32{ 1e-7, 7.5e-7, 1.5e-6 }) |eps| try std.testing.expect(try adaNorm(&g, x, .{ .rms = .{ .w = weight, .eps = eps } }, scale, shift, null) == null);
        for ([_]Norm{ .layer, .{ .rms = .{ .w = weight, .eps = 1e-5 } } }) |norm| {
            const got = (try adaNorm(&g, x, norm, scale, shift, null)).?;
            const truth = switch (norm) {
                .layer => try g.layerNorm(x, w, b, 1e-6),
                .rms => |r| try g.add(try g.rmsNorm(x, try g.mul(w, r.w), r.eps), b),
            };
            const chain = try mlxRows(&g, try g.astype(truth, .bfloat16), k);
            try expectNoWorse(&g, try dense(&g, got.q, got.scales), try dense(&g, chain.q, chain.scales), truth);
            // A bf16 stream of the same width, after the f32 one.
            const x16 = try g.astype(x, .bfloat16);
            try expectRows((try adaNorm(&g, x16, norm, scale, shift, null)).?, (try adaNorm(&g, try g.astype(x16, .float32), norm, scale, shift, null)).?);
        }
        // A row of three modulations each: its row alone under that modulation.
        const mod = try rowsOf3(&g, 9);
        const scales, const shifts = .{ try randn(&g, &.{ 3, k }, 5, .bfloat16, 1), try randn(&g, &.{ 3, k }, 6, .bfloat16, 0.5) };
        const all = (try adaNorm(&g, x, .layer, scales, shifts, mod)).?;
        for ([_]c_int{ 0, 1, 2 }) |at| {
            const one = (try adaNorm(&g, x, .layer, try g.sliceAxis(scales, 0, at, at + 1), try g.sliceAxis(shifts, 0, at, at + 1), null)).?;
            const own = try g.reshape(try g.equal(mod, try g.scalar(@floatFromInt(at), .int32)), &.{ 9, 1 });
            inline for (.{ "q", "scales" }) |f| {
                const none = try g.scalar(0, ops.dtype(@field(all, f)));
                try ops.expectBitEqual(try g.where(own, @field(all, f), none), try g.where(own, @field(one, f), none));
            }
        }
    }
}
