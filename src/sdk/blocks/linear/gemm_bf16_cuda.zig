//! GB10 bf16 GEMM with fp32 accumulation. Padded weight views keep their real row stride.
//! The fused epilogues preserve MLX's intermediate rounding for SwiGLU and per-head RMSNorm followed by RoPE.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const embed_device = @import("../embed_device.zig");

const HEADER = kernelSource("kernels/linear/gemm_bf16_cuda_header.cu");
const SOURCE = kernelSource("kernels/linear/gemm_bf16_cuda.cu");
const SOURCE_SWIGLU = kernelSource("kernels/linear/gemm_bf16_cuda_swiglu.cu");
const SOURCE_QKROPE = kernelSource("kernels/linear/gemm_bf16_cuda_qkrope.cu");
const SOURCE_ROPE_CS = kernelSource("kernels/linear/gemm_bf16_cuda_rope_cs.cu");
const siluTable = @import("../mlp/swiglu_cuda.zig").siluTable;

pub const Epilogue = enum { store, swiglu };

/// One CTA tile shape. Shared memory = stages * (bm + bn) * 32 * 2 bytes. raster 0 walks groups of group_n column
/// tiles (a weight panel stays in L2 while x streams); raster 1 walks groups of group_n row tiles across all N, with x
/// loaded evict_last and the weights evict_first (a block of x stays in L2 while the weights stream through once).
const Tile = struct { bm: c_int, bn: c_int, warps_m: c_int, warps_n: c_int, stages: c_int, group_n: c_int, raster: c_int };

/// 256x128 with four stages; the row-block raster for the wide K = 4,096 projections, the column-group raster for
/// narrow outputs and K = 12,288; SwiGLU takes 128x256 where 256-row tiles would pad more than 2 % of the rows.
const tiles = [_]Tile{
    .{ .bm = 256, .bn = 128, .warps_m = 4, .warps_n = 2, .stages = 4, .group_n = 8, .raster = 0 },
    .{ .bm = 256, .bn = 128, .warps_m = 4, .warps_n = 2, .stages = 4, .group_n = 8, .raster = 1 },
    .{ .bm = 128, .bn = 256, .warps_m = 2, .warps_n = 4, .stages = 4, .group_n = 16, .raster = 1 },
};

fn pick(epi: Epilogue, n: c_int, k: c_int, rows: c_int) usize {
    if (k > 4096 or n < 6144) return 0;
    const pad256 = @divFloor(rows + 255, 256) * 256 - rows;
    if (epi == .swiglu and pad256 * 50 > rows) return 2;
    return 1;
}

fn smemBytes(t: Tile) c_int {
    return t.stages * (t.bm + t.bn) * 32 * 2;
}

fn configureTile(config: mlx.mlx_fast_cuda_kernel_config, t: Tile, rows: c_int, n: c_int, k: c_int) !void {
    const ntiles = @divFloor(rows + t.bm - 1, t.bm) * @divExact(n, t.bn);
    const threads = t.warps_m * t.warps_n * 32;
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, ntiles * threads, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, threads, 1, 1));
    const tmpl = [_]struct { [*:0]const u8, c_int }{
        .{ "N_", n },               .{ "K_", k },
        .{ "BM_", t.bm },           .{ "BN_", t.bn },
        .{ "WARPS_M_", t.warps_m }, .{ "WARPS_N_", t.warps_n },
        .{ "STAGES_", t.stages },   .{ "GROUP_N_", t.group_n },
        .{ "RASTER_", t.raster },
    };
    for (tmpl) |a| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, a[0], a[1]));
}

var kernels: [2][tiles.len]?mlx.mlx_fast_cuda_kernel = @splat(@splat(null));

fn kernel(epi: Epilogue, ti: usize) !mlx.mlx_fast_cuda_kernel {
    const slot = &kernels[@backingInt(epi)][ti];
    if (slot.*) |k| return k;
    const k = switch (epi) {
        .store => try makeKernel("msv_gemm_bf16_tn", &.{ "x", "w" }, &.{"y"}, SOURCE, smemBytes(tiles[ti])),
        .swiglu => try makeKernel("msv_gemm_bf16_tn_swiglu", &.{ "x", "w", "silu" }, &.{"y"}, SOURCE_SWIGLU, smemBytes(tiles[ti])),
    };
    slot.* = k;
    return k;
}

/// Fewer rows than this leave most SMs idle; MLX's own GEMM keeps those.
pub const MIN_ROWS = 1024;

/// The GPU the kernels were measured on (GB10, sm_121); elsewhere MLX's own GEMM serves.
pub fn deviceOk(s: mlx.mlx_stream) bool {
    return embed_device.measured(s);
}

/// The callers apply MIN_ROWS. Only evaluated weights have reliable strides, including padded K.
/// The activation layout and both alignments are known only at eval, where `rows_ok` guards the vector loads.
pub fn eligible(x: mlx.mlx_array, w: mlx.mlx_array, wst: [2]usize) bool {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len < 2 or ws.len != 2) return false;
    const k = ws[1];
    if (k <= 0 or ws[0] <= 0 or xs[xs.len - 1] != k or @rem(k, 32) != 0 or @rem(ws[0], 256) != 0) return false;
    if (wst[1] != 1 or wst[0] % 8 != 0 or wst[0] < @as(usize, @intCast(k))) return false;
    for (xs[0 .. xs.len - 1]) |d| if (d <= 0) return false;
    return true;
}

/// `w`'s real strides: an evaluated array's; null (not taken) for a lazy one.
pub fn realStrides(w: mlx.mlx_array) ?[2]usize {
    if (mlx.getShape(w).len != 2) return null;
    const st = mlx.arrayStridesIfAvailable(w) orelse return null;
    return .{ st[0], st[1] };
}

/// x . w^T as [.., N] (`.store`) or silu(gate) * up as [.., N/2] (`.swiglu`, w from `interleaveGateUp`);
/// null when not `eligible` or not on the measured GPU. `wst`: w's real strides (`realStrides`).
pub fn matmulT(x: mlx.mlx_array, w: mlx.mlx_array, wst: [2]usize, epi: Epilogue, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!deviceOk(s)) return null;
    if (!eligible(x, w, wst)) return null;
    const xs = mlx.getShape(x);
    const n = mlx.getShape(w)[0];
    const k = mlx.getShape(w)[1];
    var rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    const out_n = if (epi == .swiglu) @divExact(n, 2) else n;

    var out_shape: [8]c_int = undefined;
    if (xs.len > out_shape.len) return null;
    @memcpy(out_shape[0..xs.len], xs);
    out_shape[xs.len - 1] = out_n;

    const ti = pick(epi, n, k, rows);
    const t = tiles[ti];
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &out_shape, xs.len, .bfloat16));
    try configureTile(config, t, rows, n, k);

    const third = switch (epi) {
        .store => x,
        .swiglu => try siluTable(s, .bfloat16),
    };
    const ins = [_]mlx.mlx_array{ x, w, third };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, if (epi == .store) 2 else 3);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try kernel(epi, ti), in_vec, config, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    if (!engaged_logged[@backingInt(epi)]) {
        engaged_logged[@backingInt(epi)] = true;
        log.info("[gemm-bf16-cuda] GEMM engaged: first call rows={d} N={d} K={d} epilogue={s} tile={d}x{d}\n", .{ rows, n, k, @tagName(epi), t.bm, t.bn });
    }
    return y;
}

var engaged_logged: [2]bool = @splat(false);

/// The SwiGLU epilogue's weight: gate [I, K] and up [I, K] as [2I, K] with rows 16i..16i+7 = gate 8i..8i+7 and
/// 16i+8..16i+15 = up 8i..8i+7 (so one thread holds gate and up of the same output column). I % 128 == 0.
/// Pad the result's rows afterwards if wanted; the kernel reads w's row stride.
pub fn interleaveGateUp(gate: mlx.mlx_array, up: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const gs = mlx.getShape(gate);
    if (gs.len != 2 or !std.mem.eql(c_int, gs, mlx.getShape(up)) or @rem(gs[0], 128) != 0) return error.BadGateUpShape;
    const shape3 = [_]c_int{ @divExact(gs[0], 8), 8, gs[1] };
    var gate3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate3);
    var up3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up3);
    try mlx.check(mlx.mlx_reshape(&gate3, gate, &shape3, 3, s));
    try mlx.check(mlx.mlx_reshape(&up3, up, &shape3, 3, s));
    const parts = [_]mlx.mlx_array{ gate3, up3 };
    const v = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(v);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, v, 1, s)); // [I/8, 16, K]
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, cat, &[_]c_int{ gs[0] * 2, gs[1] }, 2, s));
    return out;
}

/// The outputs of `qkvNormRope`, each [B, S, heads, 128] (the caller views them head-major).
pub const QkvHeads = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

var qkrope_kernel: ?mlx.mlx_fast_cuda_kernel = null;
var rope_cs_kernel: ?mlx.mlx_fast_cuda_kernel = null;

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, smem: c_int) !mlx.mlx_fast_cuda_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_cuda_kernel_new(name, in_vec, out_vec, source, HEADER, false, smem);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    return k;
}

/// q, k, v from x [B, S, K] and the joined weight wqkv [(hq + 2 hk) * 128, K] (q rows, then k, then v): q and k
/// RMS-normed per 128-wide head with qw / kw [128] and `eps`, then roped (non-traditional, positions 0..S-1 per
/// text, `base`, `scale`), v as projected.
pub fn qkvNormRope(x: mlx.mlx_array, wqkv: mlx.mlx_array, wst: [2]usize, qw: mlx.mlx_array, kw: mlx.mlx_array, eps: f32, base: f32, scale: f32, hq: c_int, hk: c_int, s: mlx.mlx_stream) !?QkvHeads {
    if (!deviceOk(s)) return null;
    const xs = mlx.getShape(x);
    if (xs.len != 3 or hq < 1 or hk < 1) return null;
    if (!eligible(x, wqkv, wst)) return null;
    const n = mlx.getShape(wqkv)[0];
    if (n != (hq + 2 * hk) * 128) return null;
    // The epilogue reads adjacent pairs of norm weights and checks their alignment at eval.
    for ([_]mlx.mlx_array{ qw, kw }) |a| {
        const sh = mlx.getShape(a);
        if (sh.len != 1 or sh[0] != 128 or mlx.mlx_array_dtype(a) != .bfloat16) return null;
        const st = mlx.arrayStridesIfAvailable(a) orelse return null;
        if (st[0] != 1) return null;
    }
    const b = xs[0];
    const seq = xs[1];
    const k = xs[2];
    const t = tiles[1]; // 256x128 row-block raster: a 128-column tile is one head

    const prm_host = [3]f32{ eps, std.math.log2(base), scale };
    const prm = mlx.mlx_array_new_data(&prm_host, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(prm);

    // (cos, sin) [S, 64]
    if (rope_cs_kernel == null) rope_cs_kernel = try makeKernel("msv_rope_cs", &.{ "x", "prm" }, &.{"cs"}, SOURCE_ROPE_CS, 0);
    const cs = blk: {
        const config = mlx.mlx_fast_cuda_kernel_config_new();
        defer mlx.mlx_fast_cuda_kernel_config_free(config);
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ seq, 64, 2 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(config, seq * 64, 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(config, 256, 1, 1));
        const ins = [_]mlx.mlx_array{ x, prm };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, rope_cs_kernel.?, in_vec, config, s));
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&c, outs, 0));
        break :blk c;
    };
    defer _ = mlx.mlx_array_free(cs);

    if (qkrope_kernel == null) qkrope_kernel = try makeKernel("msv_gemm_bf16_tn_qkrope", &.{ "x", "w", "qw", "kw", "prm", "cs" }, &.{ "q", "k", "v" }, SOURCE_QKROPE, smemBytes(t));
    const config = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hq, 128 }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hk, 128 }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(config, &[_]c_int{ b, seq, hk, 128 }, 4, .bfloat16));
    try configureTile(config, t, b * seq, n, k);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "HQ_", hq));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(config, "HK_", hk));
    const ins = [_]mlx.mlx_array{ x, wqkv, qw, kw, prm, cs };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, qkrope_kernel.?, in_vec, config, s));
    var res: QkvHeads = .{ .q = mlx.mlx_array_new(), .k = mlx.mlx_array_new(), .v = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(res.q);
        _ = mlx.mlx_array_free(res.k);
        _ = mlx.mlx_array_free(res.v);
    }
    try mlx.check(mlx.mlx_vector_array_get(&res.q, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&res.k, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&res.v, outs, 2));
    if (!qkrope_logged) {
        qkrope_logged = true;
        log.info("[gemm-bf16-cuda] qkv + q/k norm + rope engaged: first call B={d} S={d} heads={d}/{d}\n", .{ b, seq, hq, hk });
    }
    return res;
}

var qkrope_logged = false;

/// `qkvNormRope` shaped as a drop-in for `qk_norm_rope_cuda.heads`: takes x [B, S, K] and the pre-transposed
/// dense join `w_in_out` [K, (hq + 2 hk) * 128] (a `Linear.w`), and returns q, k, v viewed head-major
/// [B, heads, S, 128]. Null when the kernel does not serve (then run the GEMM and `heads`).
pub fn qkvNormRopeHeads(s: mlx.mlx_stream, x: mlx.mlx_array, w_in_out: mlx.mlx_array, qw: mlx.mlx_array, kw: mlx.mlx_array, hq: c_int, hk: c_int, eps: f32, rope_base: f32, rope_scale: f32) !?QkvHeads {
    if (mlx.mlx_array_dtype(w_in_out) != .bfloat16) return null;
    const st = realStrides(w_in_out) orelse return null;
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w_in_out, s));
    var r = (try qkvNormRope(x, wt, .{ st[1], st[0] }, qw, kw, eps, rope_base, rope_scale, hq, hk, s)) orelse return null;
    errdefer {
        _ = mlx.mlx_array_free(r.q);
        _ = mlx.mlx_array_free(r.k);
        _ = mlx.mlx_array_free(r.v);
    }
    const perm = [_]c_int{ 0, 2, 1, 3 };
    inline for (.{ &r.q, &r.k, &r.v }) |p| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose_axes(&t, p.*, &perm, 4, s));
        _ = mlx.mlx_array_free(p.*);
        p.* = t;
    }
    return r;
}

test "gemm_bf16_cuda: the gate decides on real strides only; a lazy, stepped, unaligned-stride or empty operand declines" {
    const testing = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 2, 600, 1024 }, 3, .bfloat16, s));
    var empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    try mlx.check(mlx.mlx_zeros(&empty, &[_]c_int{ 2, 0, 1024 }, 3, .bfloat16, s));
    var buf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(buf);
    try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ 512, 2048 }, 2, .bfloat16, s));
    var stepped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stepped);
    try mlx.check(mlx.mlx_slice(&stepped, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 512, 2048 }, 2, &[_]c_int{ 1, 2 }, 2, s));
    try testing.expect(realStrides(stepped) == null); // lazy: provisional strides never decide
    try mlx.check(mlx.mlx_array_eval(stepped));
    const st = realStrides(stepped).?;
    try testing.expectEqual([2]usize{ 2048, 2 }, st);
    try testing.expect(!eligible(x, stepped, st));
    try testing.expect(eligible(x, stepped, .{ 1088, 1 }));
    try testing.expect(!eligible(x, stepped, .{ 1027, 1 }));
    try testing.expect(!eligible(empty, stepped, .{ 1088, 1 }));
}

const ops = @import("../../../mlx/ops.zig");
const randn = @import("../dit/testkit.zig").randn;
const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;

fn paddedWeight(g: *ops.Graph, w: ops.Array) !ops.Array {
    const k = ops.shape(w)[1];
    const view = try g.sliceAxis(try g.padAxis(w, 1, 0, 64), 1, 0, k);
    try ops.eval(view);
    try std.testing.expectEqual(@as(usize, @intCast(k + 64)), realStrides(view).?[0]);
    return view;
}

// cuBLAS may change its reduction at a different row count, including just past a tile boundary.
const test_batches = [_][2]c_int{
    .{ 1, 232 },  .{ 4, 256 },  .{ 5, 205 },  .{ 23, 89 },  .{ 8, 256 },   .{ 16, 232 },
    .{ 17, 241 }, .{ 32, 256 }, .{ 5, 2469 }, .{ 64, 250 }, .{ 128, 256 },
};

test "gemm_bf16_cuda: store equals MLX matmul for all four embedding projections with tight and padded weights" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!deviceOk(s)) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 4096, 6144 }, .{ 4096, 24576 }, .{ 4096, 4096 }, .{ 12288, 4096 } }) |kn| {
        const k, const n = kn;
        var weights = ops.Graph.init(std.testing.allocator, s);
        defer weights.deinit();
        const w = try randn(&weights, &.{ n, k }, 21, .bfloat16, 0.02);
        const padded = try paddedWeight(&weights, w);
        for (test_batches) |bs| {
            const rows = bs[0] * bs[1];
            var g = weights.scope();
            defer g.deinit();
            const x = try randn(&g, &.{ rows, k }, 22, .bfloat16, 1);
            const want = try g.matmul(x, try g.transpose(w, &.{ 1, 0 }));
            for ([_]ops.Array{ w, padded }) |weight| {
                const got = try g.adopt((try matmulT(x, weight, realStrides(weight).?, .store, s)) orelse return error.GemmDeclined);
                try std.testing.expect(try bf16BitEqual(got, want, s));
            }
        }
    }
}

test "gemm_bf16_cuda: SwiGLU equals separate gate and up matmuls followed by MLX sigmoid and both multiplies" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!deviceOk(s)) return error.SkipZigTest;
    var weights = ops.Graph.init(std.testing.allocator, s);
    defer weights.deinit();
    const gate = try randn(&weights, &.{ 12288, 4096 }, 31, .bfloat16, 0.02);
    const up = try randn(&weights, &.{ 12288, 4096 }, 32, .bfloat16, 0.02);
    const gu = try weights.adopt(try interleaveGateUp(gate, up, s));
    const padded = try paddedWeight(&weights, gu);
    for (test_batches) |bs| {
        const rows = bs[0] * bs[1];
        var g = weights.scope();
        defer g.deinit();
        const x = try randn(&g, &.{ rows, 4096 }, 33, .bfloat16, 1);
        const a = try g.matmul(x, try g.transpose(gate, &.{ 1, 0 }));
        const b = try g.matmul(x, try g.transpose(up, &.{ 1, 0 }));
        const want = try g.mul(try g.mul(a, try g.sigmoid(a)), b);
        for ([_]ops.Array{ gu, padded }) |weight| {
            const got = try g.adopt((try matmulT(x, weight, realStrides(weight).?, .swiglu, s)) orelse return error.GemmDeclined);
            try std.testing.expect(try bf16BitEqual(got, want, s));
        }
    }
}

test "gemm_bf16_cuda: qkvNormRopeHeads equals separate MLX matmuls, per-head RMSNorm, transpose and RoPE" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!deviceOk(s)) return error.SkipZigTest;
    var weights = ops.Graph.init(std.testing.allocator, s);
    defer weights.deinit();
    const parts = [_]ops.Array{
        try randn(&weights, &.{ 4096, 4096 }, 41, .bfloat16, 0.02),
        try randn(&weights, &.{ 1024, 4096 }, 42, .bfloat16, 0.02),
        try randn(&weights, &.{ 1024, 4096 }, 43, .bfloat16, 0.02),
    };
    const qkv = try weights.concat(&parts, 0);
    const padded = try paddedWeight(&weights, qkv);
    const qw = try randn(&weights, &.{128}, 44, .bfloat16, 1);
    const kw = try randn(&weights, &.{128}, 45, .bfloat16, 1);
    for ([_]ops.Array{ qkv, padded }) |weight| {
        const w = try weights.transpose(weight, &.{ 1, 0 });
        try ops.eval(w);
        for (test_batches) |bs| {
            const batch, const seq = bs;
            var g = weights.scope();
            defer g.deinit();
            const x = try randn(&g, &.{ batch, seq, 4096 }, 46, .bfloat16, 1);
            const got = (try qkvNormRopeHeads(s, x, w, qw, kw, 32, 8, 1e-6, 1000000, 1)) orelse return error.GemmDeclined;
            const out = [_]ops.Array{ try g.adopt(got.q), try g.adopt(got.k), try g.adopt(got.v) };
            for (parts, out, 0..) |part, actual, i| {
                const mm = try g.matmul(x, try g.transpose(part, &.{ 1, 0 }));
                const heads = try g.reshape(mm, &.{ batch, seq, -1, 128 });
                const norm = if (i == 2) heads else try g.rmsNorm(heads, if (i == 0) qw else kw, 1e-6);
                const t = try g.transpose(norm, &.{ 0, 2, 1, 3 });
                const want = if (i == 2) t else try g.rope(t, 128, 1000000, 0);
                try std.testing.expect(try bf16BitEqual(actual, want, s));
            }
        }
    }
}
