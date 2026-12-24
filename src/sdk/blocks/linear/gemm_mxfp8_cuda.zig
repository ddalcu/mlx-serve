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
    .inputs = &.{ "x", "xs", "x2", "xs2", "w", "ws", "res", "gate" },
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
    .inputs = &.{ "x", "rows" },
    .outputs = &.{ "q", "qs" },
    .body = kernelSource("kernels/linear/mxfp8_quantize.cu"),
    .header = HEADER,
};
pub const ada_norm_kernel: cuda.Kernel = .{
    .name = "msv_dit_ada_norm_mxfp8",
    .inputs = &.{ "x", "w", "b" },
    .outputs = &.{ "q", "qs" },
    .body = kernelSource("kernels/dit/ada_norm_mxfp8.cu"),
    .header = HEADER,
};

fn bytes(g: *Graph, a: Array) !Array {
    return g.call(mlx.mlx_view, .{ a, .uint8 });
}

/// Rows lo..hi of SDPA's bf16 output [1, H, L, 128], its heads merged; null off the route.
pub fn quantizeHeads(g: *Graph, at: Array, lo: c_int, hi: c_int) !?Rows {
    const sh = ops.shape(at);
    if (!embed_device.enabled(g.s) or ops.dtype(at) != .bfloat16 or sh.len != 4 or sh[0] != 1 or @rem(sh[1], 4) != 0 or sh[3] != 128) return null;
    const l, const k = .{ hi - lo, sh[1] * 128 };
    const blocks = @divTrunc(@as(i64, l) * @divExact(k, 32) + 255, 256) * 256;
    if (blocks > std.math.maxInt(c_int)) return null;
    const o = try cuda.launchGraph(g, quantize_kernel, .{ at, try g.fromSlice(i32, &.{ lo, hi }, &.{2}) }, .{
        .{ .shape = &.{ l, k }, .dtype = .uint8 }, .{ .shape = &.{ l, @divExact(k, 32) }, .dtype = .uint8 },
    }, .{ @intCast(blocks), 1, 1 }, .{ 256, 1, 1 }, &.{.{ "K_", k }}, "[w8a8] FP8 rows engaged: K={d}\n", .{k});
    return .{ .q = o[0], .scales = o[1] };
}

/// scale * LayerNorm(x, eps 1e-6) + shift of f32 x [1, L, K], f32 [K] each. Rounds once, where the op chain passes
/// through bf16 first.
pub fn adaNorm(g: *Graph, x: Array, scale: Array, shift: Array) !?Rows {
    const sh = ops.shape(x);
    if (!embed_device.enabled(g.s) or sh.len != 3 or sh[0] != 1 or @rem(sh[2], 512) != 0) return null;
    if (ops.dtype(x) != .float32 or ops.dtype(scale) != .float32 or ops.dtype(shift) != .float32) return null;
    const o = try cuda.launchGraph(g, ada_norm_kernel, .{ x, scale, shift }, .{
        .{ .shape = &.{ sh[1], sh[2] }, .dtype = .uint8 }, .{ .shape = &.{ sh[1], @divExact(sh[2], 32) }, .dtype = .uint8 },
    }, .{ sh[1] * 128, 1, 1 }, .{ 128, 1, 1 }, &.{.{ "K_", sh[2] }}, "[w8a8] adaLN to FP8 rows engaged: K={d}\n", .{sh[2]});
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

/// Each piece of x is a multiple of 512 wide: the kernel loads 16 scales at a time.
fn rowsMatch(w: *const Weight, k: c_int, k0: c_int) bool {
    const sh = mlx.getShape(w.scales);
    return sh.len == 2 and sh[1] * 32 == k and @rem(k, 512) == 0 and @rem(k0, 512) == 0 and @rem(sh[0], BN) == 0;
}

/// `res` + `gate` * ([x | x2] @ W^T), the add f32 and the multiply bf16 as the op chain has them: `res` f32 [1, L, N],
/// `gate` bf16 [N]. Null when a shape or dtype is not the kernel's.
pub fn matmulAdd(g: *Graph, x: Rows, x2: ?Rows, w: *const Weight, res: Array, gate: Array) !?Array {
    const sh = ops.shape(x.q);
    const k = sh[1] + if (x2) |b| ops.shape(b.q)[1] else 0;
    const n = mlx.getShape(w.scales)[0];
    const b = x2 orelse x;
    if (!rowsMatch(w, k, sh[1]) or ops.shape(b.q)[0] != sh[0] or ops.dtype(res) != .float32 or ops.dtype(gate) != .bfloat16) return null;
    if (!std.mem.eql(c_int, ops.shape(res), &.{ 1, sh[0], n }) or !std.mem.eql(c_int, ops.shape(gate), &.{n})) return null;
    const a = args(k) ++ [_]cuda.Arg{ .{ "N_", n }, .{ "K_", k }, .{ "K0_", sh[1] } };
    return (try cuda.launchGraph(g, add_kernel, .{ x.q, x.scales, b.q, b.scales, try bytes(g, w.w), w.scales, res, gate }, .{
        .{ .shape = &.{ 1, sh[0], n }, .dtype = .float32 },
    }, grid(sh[0], n), .{ 256, 1, 1 }, &a, "[w8a8] FP8 GEMM + residual engaged: rows={d} N={d} K={d}\n", .{ sh[0], n, k }))[0];
}

/// silu(gate) * up of x @ W^T in FP8, W's rows F gates, then F ups.
pub fn swiglu(g: *Graph, x: Rows, w: *const Weight) !?Rows {
    const sh = ops.shape(x.q);
    const l, const k = .{ sh[0], sh[1] };
    if (!rowsMatch(w, k, k)) return null;
    const f = @divExact(mlx.getShape(w.scales)[0], 2);
    const o = try cuda.launchGraph(g, swiglu_kernel, .{ x.q, x.scales, try bytes(g, w.w), w.scales, try fused_act.sigmoidTableFor(g.s, .bfloat16) }, .{
        .{ .shape = &.{ l, f }, .dtype = .uint8 }, .{ .shape = &.{ l, @divExact(f, 32) }, .dtype = .uint8 },
    }, grid(l, 2 * f), .{ 256, 1, 1 }, &(args(k) ++ [_]cuda.Arg{ .{ "F_", f }, .{ "K_", k } }), "[w8a8] FP8 GEMM + SwiGLU engaged: rows={d} F={d} K={d}\n", .{ l, f, k });
    return .{ .q = o[0], .scales = o[1] };
}

/// What a projection's leading rows are: `q` 128-wide heads under RMS norm `qn`, `k` under `kn` (bf16 [128] each), both
/// with RoPE by the f32 [L, 64] angles, then `v` plain ones.
pub const Heads = struct { q: c_int, k: c_int, v: c_int, qn: Array, kn: Array, cos: Array, sin: Array, eps: f32 };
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
    for ([_]Array{ h.cos, h.sin }) |a| if (ops.dtype(a) != .float32 or mlx.mlx_array_size(a) != @as(usize, @intCast(l)) * 64) return null;
    const o = try cuda.launchGraph(g, heads_kernel, .{ x.q, x.scales, try bytes(g, w.w), w.scales, try fused_act.sigmoidTableFor(g.s, .bfloat16), h.qn, h.kn, h.cos, h.sin, try g.scalar(h.eps, .float32) }, .{
        .{ .shape = &.{ count, l, 128 }, .dtype = .bfloat16 }, .{ .shape = &.{ l, @max(f, 1) }, .dtype = .uint8 }, .{ .shape = &.{ l, @max(@divTrunc(f, 32), 1) }, .dtype = .uint8 },
    }, grid(l, n), .{ 256, 1, 1 }, &(args(k) ++ [_]cuda.Arg{ .{ "HEADS_", count }, .{ "QN_", h.q }, .{ "KN_", h.k }, .{ "F_", f }, .{ "K_", k } }), "[w8a8] FP8 GEMM + heads engaged: rows={d} heads={d} F={d} K={d}\n", .{ l, count, f, k });
    return .{ .y = o[0], .act = .{ .q = o[1], .scales = o[2] } };
}

// ── tests ──

const randn = @import("../dit/testkit.zig").randn;
const parity = @import("../../testing/parity.zig");
const dit_kernels = @import("../dit/dit_kernels.zig");

fn dense(g: *Graph, q: Array, scales: Array) !Array {
    return g.call(mlx.mlx_dequantize, .{ try g.call(mlx.mlx_view, .{ q, .uint32 }), scales, Array{ .ctx = null }, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", Array{ .ctx = null }, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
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
    return g.astype((try matmulAdd(g, x, x2, w, zero, try g.ones(&.{n}, .bfloat16))).?, .bfloat16);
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
    // 77 rows end inside a tile; with p = 0 the split product is an MLP's own.
    for ([_][4]c_int{ .{ 300, 1024, 1536, 512 }, .{ 77, 1024, 0, 1024 } }) |d| {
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
        const got = if (p > 0) (try matmulHeads(&g, xq, &w, h)).?.act else (try swiglu(&g, xq, &w)).?;
        if (p > 0) {
            const lay: dit_kernels.QkvLayout = .{ .heads = n, .kv_heads = n, .q_off = 0, .k_off = n * 128, .v_off = n * 256 };
            const want = (try dit_kernels.qkvHeadsCuda(&g, @splat(y), lay, h.qn, h.kn, h.cos, h.sin, h.eps)).?;
            const all = (try matmulHeads(&g, xq, &w, h)).?.y;
            for ([_]Array{ want.q, want.k, want.v }, 0..) |part, i| {
                const at0: c_int = n * @as(c_int, @intCast(i));
                try ops.expectBitEqual(try g.contiguous(try g.sliceAxis(all, 0, at0, at0 + n)), try g.reshape(part, &.{ n, l, 128 }));
            }
        }
        const gate = try g.sliceAxis(y, 2, p, p + f);
        const act = try g.mul(try g.mul(gate, try g.sigmoid(gate)), try g.sliceAxis(y, 2, p + f, p + 2 * f));
        try expectRows(got, try mlxRows(&g, act, f));

        const at = try randn(&g, &.{ 1, 4, l, 128 }, 2, .bfloat16, 1);
        const merged = try g.contiguous(try g.reshape(try g.transpose(at, &.{ 0, 2, 1, 3 }), &.{ 1, l, 512 }));
        const hq = (try quantizeHeads(&g, at, 0, l)).?;
        try expectRows(hq, try mlxRows(&g, merged, 512));
        try expectRows((try quantizeHeads(&g, at, 20, 60)).?, try mlxRows(&g, try g.sliceAxis(merged, 1, 20, 60), 512));

        var w2 = try Weight.fromDense(try randn(&g, &.{ 512, 512 + f }, 4, .bfloat16, 0.03), s);
        defer w2.deinit();
        const o = try product(&g, hq, got, &w2);
        try ops.expectBitEqual(o, try product(&g, try mlxRows(&g, try g.concat(&.{ merged, act }, 2), 512 + f), null, &w2));
        const res = try randn(&g, &.{ 1, l, 512 }, 6, .float32, 1);
        const t = try randn(&g, &.{512}, 7, .bfloat16, 1);
        try ops.expectBitEqual((try matmulAdd(&g, hq, got, &w2, res, t)).?, try g.add(res, try g.mul(t, o)));
        // 544 columns end inside a load of scales.
        var odd = try Weight.fromDense(try randn(&g, &.{ 512, 544 }, 4, .bfloat16, 0.03), s);
        defer odd.deinit();
        try std.testing.expect(try swiglu(&g, try mlxRows(&g, try g.sliceAxis(x, 2, 0, 544), 544), &odd) == null);
    }
}

test "mxfp8 ada norm: no worse than the modulated LayerNorm chain" {
    if (!embed_device.enabled(mlx.gpuStream())) return error.SkipZigTest;
    // 4096 columns are one scale a thread, 1536 leave threads idle, 6144 give some two.
    for ([_]c_int{ 1536, 4096, 6144 }) |k| {
        var g = Graph.init(std.testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const x = try g.add(try randn(&g, &.{ 1, 9, k }, 1, .float32, 3), try g.scalar(0.7, .float32));
        const w = try randn(&g, &.{k}, 2, .float32, 1);
        const b = try randn(&g, &.{k}, 3, .float32, 0.5);
        const got = (try adaNorm(&g, x, w, b)).?;
        const truth = try g.layerNorm(x, w, b, 1e-6);
        const chain = try mlxRows(&g, try g.astype(truth, .bfloat16), k);
        try expectNoWorse(&g, try dense(&g, got.q, got.scales), try dense(&g, chain.q, chain.scales), truth);
    }
}
