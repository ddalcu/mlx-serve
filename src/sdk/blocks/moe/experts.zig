//! sdk/blocks/moe/experts.
//! Owns gatherExpertMm.

const std = @import("std");
const env = @import("../../../env.zig");
const device = @import("../../../mlx/device.zig");
const mlx = @import("../../../mlx/ffi.zig");
const foreign = @import("../../quant/foreign.zig");
const gather_qmm_nax = @import("gather_qmm_nax.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const testing = std.testing;
const splitPackedGateUp = @import("../../../mlx/array.zig").splitPackedGateUp;
const transposeBf16Weight = @import("../../../mlx/array.zig").transposeBf16Weight;
const testRandWeightBf16 = @import("../../testing/parity.zig").testRandWeightBf16;
const testReadF32 = @import("../../testing/parity.zig").testReadF32;
const TruthErr = @import("../../testing/parity.zig").TruthErr;
const testErrVsTruth = @import("../../testing/parity.zig").testErrVsTruth;
const verifyQmmNaxAvailable = @import("../linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const prefillComputeDtype = @import("../linear/prefill_dq_gemm.zig").prefillComputeDtype;
const pdg = @import("../linear/prefill_dq_gemm.zig");
const vqmm = @import("../linear/verify_qmm_nax.zig");
const Scope = @import("../../../mlx/scope.zig").Scope;
const maxAbsDiffF32 = @import("../../testing/parity.zig").maxAbsDiffF32;
const bf16BitsEqual = @import("../../testing/parity.zig").bf16BitsEqual;

var grouped_bf16_env_cached: ?bool = null;

// MLX gates even the BF16 tensor-op tile on TF32.
fn groupedBf16Device(cc: [2]u8, tf32: ?[]const u8) bool {
    return cc[0] == 12 and device.tf32ValueOn(tf32 orelse "1");
}

fn groupedBf16Stride(rows: c_int, ws: []const c_int) ?usize {
    // MLX's prepare_grouped_mm_data assigns one thread per expert in a single CUDA block.
    if (ws.len != 3 or ws[0] <= 0 or ws[0] > 1024) return null;
    const min_rows_per_expert = 10;
    if (rows < min_rows_per_expert * ws[0]) return null;
    // MLX passes K*N as a signed int.
    const stride = @as(usize, @intCast(ws[1])) * @as(usize, @intCast(ws[2]));
    return if (stride <= std.math.maxInt(c_int)) stride else null;
}

fn cudaGroupedBf16(x: mlx.mlx_array, w: mlx.mlx_array, rhs: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    if (!mlx.cudaAvailable() or rhs.ctx == null) return false;
    const xs = mlx.getShape(x);
    if (xs.len != 3 or xs[1] != 1) return false;
    const expert_size = groupedBf16Stride(xs[0], mlx.getShape(w)) orelse return false;
    if (!std.mem.eql(c_int, mlx.getShape(rhs), xs[0..1])) return false;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    if (grouped_bf16_env_cached == null)
        grouped_bf16_env_cached = groupedBf16Device(device.device().cuda_cc, env.span(.MLX_ENABLE_TF32));
    if (!grouped_bf16_env_cached.? or !mlx.streamOnGpuDevice(s)) return false;
    // A lazy transpose only exposes its real stride after evaluation. Sliced banks can have gaps.
    if (!mlx.arrayIsAvailable(w)) try mlx.check(mlx.mlx_array_eval(w));
    return mlx.mlx_array_strides(w)[0] == expert_size;
}

/// Gathered matmul for MoE expert dispatch — handles both quantized and dense bf16.
/// Quantized (sc.ctx != null): mlx_gather_qmm with transpose_w=true, w stored [E,out,in].
/// Dense bf16 (sc.ctx == null): mlx_gather_mm; w was pre-transposed to [E,in,out] at load
/// (maybeTransposeForBf16 + generalized transposeBf16Weight), so x @ w is correct with no
/// transpose flag — mirrors mlx-lm's `gather_mm(x, weight.swapaxes(-1,-2))`.
pub fn gatherExpertMm(res: *mlx.mlx_array, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, lhs_idx: mlx.mlx_array, rhs_idx: mlx.mlx_array, bits: u32, group_size: u32, mode: QuantMode, sorted: bool, s: mlx.mlx_stream) !void {
    if (try foreign.gather(x, w, sc, lhs_idx, rhs_idx, sorted, s)) |y| {
        _ = mlx.mlx_array_free(res.*);
        res.* = y;
        return;
    }
    if (sc.ctx == null) {
        const grouped = sorted and lhs_idx.ctx == null and try cudaGroupedBf16(x, w, rhs_idx, s);
        if (grouped) {
            // The grouped kernel also assumes consecutive activation rows.
            var packed_x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(packed_x);
            try mlx.check(mlx.mlx_contiguous(&packed_x, x, false, s));
            return mlx.check(mlx.mlx_gather_mm(res, packed_x, w, lhs_idx, rhs_idx, true, s));
        }
        // The sorted hint changes reduction order. Keep Metal on its validated path.
        try mlx.check(mlx.mlx_gather_mm(res, x, w, lhs_idx, rhs_idx, false, s));
    } else {
        if (sorted and lhs_idx.ctx == null and (mode == .affine or mode.isFp4())) {
            if (try gather_qmm_nax.sortedGather(x, w, sc, bi, rhs_idx, bits, group_size, mode.isFp4(), verifyQmmNaxAvailable(), s)) |out| {
                _ = mlx.mlx_array_free(res.*);
                res.* = out;
                return;
            }
        }
        const prefill_cuda = @import("moe_prefill_cuda.zig");
        const cuda_fmt: ?prefill_cuda.Format = switch (mode) {
            .nvfp4 => .nvfp4,
            .mxfp4 => .mxfp4,
            .mxfp8 => .mxfp8,
            else => null,
        };
        if (sorted and lhs_idx.ctx == null and bi.ctx == null) if (cuda_fmt) |fmt| {
            if (try prefill_cuda.sortedGather(s, x, w, sc, rhs_idx, fmt)) |out| {
                _ = mlx.mlx_array_free(res.*);
                res.* = out;
                return;
            }
        };
        if (sorted and lhs_idx.ctx == null and mode == .affine and bi.ctx != null) {
            if (try prefill_cuda.sortedGatherAffine(s, x, w, sc, bi, rhs_idx, bits, group_size)) |out| {
                _ = mlx.mlx_array_free(res.*);
                res.* = out;
                return;
            }
        }
        // MLX_SERVE_F16_PREFILL (see prefill_dq_gemm.zig): a sorted affine gather of a bf16 activation
        // multiplies in fp16 and casts back.
        const xd = mlx.mlx_array_dtype(x);
        const cd = if (sorted) prefillComputeDtype(xd, mode, bi.ctx != null) else xd;
        const cast = cd != xd;
        var xc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xc);
        var scc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scc);
        var bic = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bic);
        if (cast) {
            try mlx.check(mlx.mlx_astype(&xc, x, cd, s));
            try mlx.check(mlx.mlx_astype(&scc, sc, cd, s));
            try mlx.check(mlx.mlx_astype(&bic, bi, cd, s));
            pdg.f16_prefill_engaged += 1;
        }
        try mlx.check(mlx.mlx_gather_qmm(res, if (cast) xc else x, w, if (cast) scc else sc, if (cast) bic else bi, lhs_idx, rhs_idx, true, mlx.mlx_optional_int.some(@intCast(group_size)), mlx.mlx_optional_int.some(@intCast(bits)), mode.cstr(), .{ .ctx = null }, sorted, s));
        if (cast) {
            var back = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(back);
            try mlx.check(mlx.mlx_astype(&back, res.*, xd, s));
            _ = mlx.mlx_array_free(res.*);
            res.* = back;
        }
    }
}

// ── tests ──

test "gatherExpertMm: a sorted nvfp4 gather past 65,535 rows matches the dequantized experts" {
    // A Flash Next chunk of 8192 rows routes 81,920 rows; MLX's CUDA gather put one block per row on
    // grid z (at most 65,535) and the launch failed. Bar: bf16 rounding of an fp32 dequant reference.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sc = @import("../../../mlx/scope.zig").Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x65536);
    const E: c_int = 4;
    const N: c_int = 128; // qmm_sm80's tile: narrower falls to MLX's naive gather, same limit
    const K: c_int = 64;
    const R: c_int = 65_600;
    const wb = try testRandWeightBf16(prng.random(), &[_]c_int{ E, N, K }, s);
    defer _ = mlx.mlx_array_free(wb);
    var pair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pair);
    try mlx.check(mlx.mlx_quantize(&pair, wb, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, s));
    var wq = mlx.mlx_array_new();
    var wsc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wq);
    defer _ = mlx.mlx_array_free(wsc);
    try mlx.check(mlx.mlx_vector_array_get(&wq, pair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&wsc, pair, 1));
    var deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(deq);
    try mlx.check(mlx.mlx_dequantize(&deq, wq, wsc, .{ .ctx = null }, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));

    const xs = try testRandWeightBf16(prng.random(), &[_]c_int{ R, 1, K }, s);
    defer _ = mlx.mlx_array_free(xs);
    const ids = try testing.allocator.alloc(i32, @intCast(R));
    defer testing.allocator.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(i * @as(usize, @intCast(E)) / @as(usize, @intCast(R)));
    const rhs = try sc.astype(try sc.fromI32(ids, &.{R}), .uint32);

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try gatherExpertMm(&out, xs, wq, wsc, .{ .ctx = null }, .{ .ctx = null }, rhs, 4, 16, .nvfp4, true, s);

    // Reference: each expert's contiguous rows against its fp32 weights.
    const x2 = try sc.astype(try sc.reshape(xs, &.{ R, K }), .float32);
    var parts: [4]mlx.mlx_array = undefined;
    for (0..4) |e| {
        const lo: c_int = @intCast(e * @as(usize, @intCast(R)) / 4);
        const hi: c_int = @intCast((e + 1) * @as(usize, @intCast(R)) / 4);
        const w_e = try sc.reshape(try sc.slice(deq, 0, @intCast(e), @intCast(e + 1)), &.{ N, K });
        parts[e] = try sc.matmul(try sc.slice(x2, 0, lo, hi), try sc.transpose(w_e, &.{ 1, 0 }));
    }
    const ref = try sc.concat(&parts, 0);
    const got = try sc.astype(try sc.reshape(out, &.{ R, N }), .float32);
    const d = try sc.sub(got, ref);
    const err = try sc.sumAxis(try sc.sumAxis(try sc.mul(d, d), 1), 0);
    const nrm = try sc.sumAxis(try sc.sumAxis(try sc.mul(ref, ref), 1), 0);
    const both = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ err, nrm }, 2);
    defer _ = mlx.mlx_vector_array_free(both);
    try mlx.check(mlx.mlx_eval(both));
    var e2: f32 = 0;
    var n2: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&e2, err));
    try mlx.check(mlx.mlx_array_item_float32(&n2, nrm));
    try testing.expect(n2 > 0 and @sqrt(e2 / n2) < 0.01);
}

/// A sorted prefill gather's inputs: R rows of x [R,1,K] split evenly over E experts (rhs sorted),
/// and the f32 truth from each expert's contiguous rows against `w32` [E,N,K].
fn testSortedRows(sc: *Scope, rnd: std.Random, w32: mlx.mlx_array, R: c_int, scale: f32) !struct { x: mlx.mlx_array, rhs: mlx.mlx_array, truth: mlx.mlx_array } {
    const ws = mlx.getShape(w32);
    const E: usize = @intCast(ws[0]);
    const K = ws[2];
    const xr = try sc.keep(try testRandWeightBf16(rnd, &.{ R, 1, K }, sc.s));
    const x = try sc.astype(try sc.mulS(try sc.astype(xr, .float32), scale), .bfloat16);
    const ids = try testing.allocator.alloc(i32, @intCast(R));
    defer testing.allocator.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(i * E / @as(usize, @intCast(R)));
    const rhs = try sc.astype(try sc.fromI32(ids, &.{R}), .uint32);
    const x2 = try sc.astype(try sc.reshape(x, &.{ R, K }), .float32);
    const parts = try testing.allocator.alloc(mlx.mlx_array, E);
    defer testing.allocator.free(parts);
    for (parts, 0..) |*p, e| {
        const lo: c_int = @intCast(e * @as(usize, @intCast(R)) / E);
        const hi: c_int = @intCast((e + 1) * @as(usize, @intCast(R)) / E);
        const w_e = try sc.reshape(try sc.slice(w32, 0, @intCast(e), @intCast(e + 1)), &.{ ws[1], K });
        p.* = try sc.matmul(try sc.slice(x2, 0, lo, hi), try sc.transpose(w_e, &.{ 1, 0 }));
    }
    return .{ .x = x, .rhs = rhs, .truth = try sc.reshape(try sc.concat(parts, 0), &.{ R, 1, ws[1] }) };
}

test "gatherExpertMm: the fp16 lever on a sorted affine bf16 gather is no worse than the bf16 arm against f32 truth" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    // The plain gather_qmm, as on M1-M4: on NAX the sorted kernel claims the gather first, on CUDA ours does.
    const saved_nax = vqmm.vqmm_nax_probe_override;
    defer vqmm.vqmm_nax_probe_override = saved_nax;
    vqmm.vqmm_nax_probe_override = false;
    const saved_lever = pdg.f16_prefill_override;
    defer pdg.f16_prefill_override = saved_lever;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const s = sc.s;
    var prng = std.Random.DefaultPrng.init(0xF18);
    // A 2048-token prefill chunk, top-2 over 4 experts.
    const pack = try pdg.testAffinePack(&sc, prng.random(), &.{ 4, 128, 256 });
    const in = try testSortedRows(&sc, prng.random(), pack.w32, 4096, 16);

    var errs: [2]TruthErr = undefined;
    for ([_]bool{ false, true }, 0..) |lever, i| {
        pdg.f16_prefill_override = lever;
        const before = pdg.f16_prefill_engaged;
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try gatherExpertMm(&out, in.x, pack.q, pack.scales, pack.biases, .{ .ctx = null }, in.rhs, 4, 64, .affine, true, s);
        try testing.expectEqual(before + @intFromBool(lever and mlx.metalKernelsAvailable()), pdg.f16_prefill_engaged);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out));
        try testing.expectEqualSlices(c_int, mlx.getShape(in.truth), mlx.getShape(out));
        errs[i] = try testErrVsTruth(out, in.truth, s);
    }
    try testing.expect(errs[1].rms <= 1.05 * errs[0].rms);
    try testing.expect(errs[1].max <= 1.05 * errs[0].max);
}

test "gatherExpertMm: the fp16 lever leaves an unsorted (decode) gather and a non-affine pack alone" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const saved_nax = vqmm.vqmm_nax_probe_override;
    defer vqmm.vqmm_nax_probe_override = saved_nax;
    vqmm.vqmm_nax_probe_override = false;
    const saved_lever = pdg.f16_prefill_override;
    defer pdg.f16_prefill_override = saved_lever;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const s = sc.s;
    var prng = std.Random.DefaultPrng.init(0xF19);
    const pack = try pdg.testAffinePack(&sc, prng.random(), &.{ 4, 128, 256 });
    const wb = try sc.keep(try testRandWeightBf16(prng.random(), &.{ 4, 128, 256 }, s));
    var pair = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pair);
    try mlx.check(mlx.mlx_quantize(&pair, wb, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, s));
    var wq = mlx.mlx_array_new();
    var wsc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&wq, pair, 0));
    try mlx.check(mlx.mlx_vector_array_get(&wsc, pair, 1));
    _ = try sc.keep(wq);
    _ = try sc.keep(wsc);
    const in = try testSortedRows(&sc, prng.random(), pack.w32, 4096, 1);

    const cases = [_]struct { q: mlx.mlx_array, scales: mlx.mlx_array, biases: mlx.mlx_array, gs: u32, mode: QuantMode, sorted: bool }{
        .{ .q = pack.q, .scales = pack.scales, .biases = pack.biases, .gs = 64, .mode = .affine, .sorted = false },
        .{ .q = wq, .scales = wsc, .biases = .{ .ctx = null }, .gs = 16, .mode = .nvfp4, .sorted = true },
    };
    for (cases) |c| {
        var ys = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        defer for (ys) |y| {
            _ = mlx.mlx_array_free(y);
        };
        for ([_]bool{ false, true }, 0..) |lever, i| {
            pdg.f16_prefill_override = lever;
            const before = pdg.f16_prefill_engaged;
            try gatherExpertMm(&ys[i], in.x, c.q, c.scales, c.biases, .{ .ctx = null }, in.rhs, 4, c.gs, c.mode, c.sorted, s);
            try testing.expectEqual(before, pdg.f16_prefill_engaged);
        }
        try testing.expectEqual(@as(f32, 0), try maxAbsDiffF32(ys[0], ys[1], s));
    }
}

test "splitPackedGateUp slices a packed experts.gate_up_proj into gate/up halves" {
    // A packed bank holds each expert's gate and up projections in one
    // tensor [E, 2*M, X] with gate rows first (HF chunks the gate_up output
    // in halves: gate = [..., :M], up = [..., M:]). The split must slice
    // axis 1 so the same code serves the packed quantized weight, its
    // scales, and its biases (all share the [E, rows, X] layout).
    const s = mlx.gpuStream();
    const E = 2;
    const M = 2; // moe_intermediate rows per half
    const X = 3;

    var host: [E * 2 * M * X]f32 = undefined;
    for (&host, 0..) |*v, i| v.* = @floatFromInt(i);
    const sh = [_]c_int{ E, 2 * M, X };
    const packed_arr = mlx.mlx_array_new_data(&host, &sh, 3, .float32);
    defer _ = mlx.mlx_array_free(packed_arr);

    const pair = try splitPackedGateUp(packed_arr, s);
    defer _ = mlx.mlx_array_free(pair.gate);
    defer _ = mlx.mlx_array_free(pair.up);

    const gshape = mlx.getShape(pair.gate);
    const ushape = mlx.getShape(pair.up);
    try testing.expectEqualSlices(c_int, &[_]c_int{ E, M, X }, gshape);
    try testing.expectEqualSlices(c_int, &[_]c_int{ E, M, X }, ushape);

    // Expert e's gate = rows [0, M) of its 2M block; up = rows [M, 2M).
    var gate_host: [E * M * X]f32 = undefined;
    var up_host: [E * M * X]f32 = undefined;
    try testReadF32(pair.gate, &gate_host, s);
    try testReadF32(pair.up, &up_host, s);
    for (0..E) |e| {
        for (0..M) |r| {
            for (0..X) |c| {
                const out_idx = (e * M + r) * X + c;
                const gate_src: f32 = @floatFromInt((e * 2 * M + r) * X + c);
                const up_src: f32 = @floatFromInt((e * 2 * M + M + r) * X + c);
                try testing.expectApproxEqAbs(gate_src, gate_host[out_idx], 0.001);
                try testing.expectApproxEqAbs(up_src, up_host[out_idx], 0.001);
            }
        }
    }
}

test "splitPackedGateUp halves feed gather_qmm correctly (lazy-slice zeros regression)" {
    // CLASS-BUG regression: mlx_slice produces a lazy VIEW with parent
    // strides; feeding such a view to mlx_gather_qmm silently produced
    // all-ZERO expert outputs (gather_qmm assumes row-contiguous weight
    // buffers). Reading the slice via data pointers materializes it
    // correctly, so a value-equality test on the split alone cannot catch
    // this — the assertion must go THROUGH gather_qmm. splitPackedGateUp
    // now materializes contiguous halves; this test pins that by comparing
    // gather_qmm on the split gate half against gather_qmm on an
    // independently-built contiguous copy of the same rows.
    const s = mlx.gpuStream();
    // Geometry matters: small/toy shapes take a strided-tolerant kernel path
    // and do NOT reproduce the zeros — keep dims near the real checkpoint's
    // 4-bit/gs64 layout (full scale is E=128, M=704, IN=2816).
    const E = 16;
    const M = 128; // rows per half
    const IN = 512;
    const gs = 64;
    const bits = 4;

    // Dense [E, 2M, IN] bf16 source, then quantize.
    const w_host = try std.testing.allocator.alloc(f32, E * 2 * M * IN);
    defer std.testing.allocator.free(w_host);
    for (w_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8))) * 0.07;
    const wsh = [_]c_int{ E, 2 * M, IN };
    const w_f32 = mlx.mlx_array_new_data(w_host.ptr, &wsh, 3, .float32);
    defer _ = mlx.mlx_array_free(w_f32);
    var w_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf16);
    try mlx.check(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, s));

    var qvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_quantize(&qvec, w_bf16, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    var bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi);
    try mlx.check(mlx.mlx_vector_array_get(&q, qvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, qvec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, qvec, 2));

    const q_pair = try splitPackedGateUp(q, s);
    defer _ = mlx.mlx_array_free(q_pair.gate);
    defer _ = mlx.mlx_array_free(q_pair.up);
    const s_pair = try splitPackedGateUp(sc, s);
    defer _ = mlx.mlx_array_free(s_pair.gate);
    defer _ = mlx.mlx_array_free(s_pair.up);
    const b_pair = try splitPackedGateUp(bi, s);
    defer _ = mlx.mlx_array_free(b_pair.gate);
    defer _ = mlx.mlx_array_free(b_pair.up);

    // Independent contiguous ground truth: quantize the gate rows directly.
    const g_host = try std.testing.allocator.alloc(f32, E * M * IN);
    defer std.testing.allocator.free(g_host);
    for (0..E) |e| {
        for (0..M) |r| {
            for (0..IN) |c| {
                g_host[(e * M + r) * IN + c] = w_host[(e * 2 * M + r) * IN + c];
            }
        }
    }
    const gsh = [_]c_int{ E, M, IN };
    const g_f32 = mlx.mlx_array_new_data(g_host.ptr, &gsh, 3, .float32);
    defer _ = mlx.mlx_array_free(g_f32);
    var g_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_bf16);
    try mlx.check(mlx.mlx_astype(&g_bf16, g_f32, .bfloat16, s));
    var gvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gvec);
    try mlx.check(mlx.mlx_quantize(&gvec, g_bf16, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var gq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gq);
    var gsc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gsc);
    var gbi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gbi);
    try mlx.check(mlx.mlx_vector_array_get(&gq, gvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&gsc, gvec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&gbi, gvec, 2));

    // gather_qmm through both, on BOTH dispatch shapes moeMLP2 uses:
    //   decode:  x [1,1,1,1,IN], inds [1,1,1], sorted=false
    //   prefill: x [N,1,IN], sorted rhs inds [N], sorted=true  ← the shape
    //            the live zeros bug fired on
    var x_host: [IN]f32 = undefined;
    for (&x_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.11 - 0.3;

    // decode shape
    {
        const xsh = [_]c_int{ 1, 1, 1, 1, IN };
        const x_f32 = mlx.mlx_array_new_data(&x_host, &xsh, 5, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

        for (0..E) |e| {
            var inds_host = [_]u32{@intCast(e)};
            const ish = [_]c_int{ 1, 1, 1 };
            const inds = mlx.mlx_array_new_data(&inds_host, &ish, 3, .uint32);
            defer _ = mlx.mlx_array_free(inds);
            const no_idx = mlx.mlx_array{ .ctx = null };

            var out_split = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(out_split);
            try gatherExpertMm(&out_split, x_bf16, q_pair.gate, s_pair.gate, b_pair.gate, no_idx, inds, bits, gs, .affine, false, s);
            var out_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(out_ref);
            try gatherExpertMm(&out_ref, x_bf16, gq, gsc, gbi, no_idx, inds, bits, gs, .affine, false, s);

            var split_host: [M]f32 = undefined;
            var ref_host: [M]f32 = undefined;
            try testReadF32(out_split, &split_host, s);
            try testReadF32(out_ref, &ref_host, s);
            var nonzero = false;
            for (split_host, ref_host) |a, b| {
                try testing.expectApproxEqAbs(b, a, 0.02);
                if (@abs(a) > 0.001) nonzero = true;
            }
            // The original bug produced exact zeros — make that explicit.
            try testing.expect(nonzero);
        }
    }

    // sorted prefill shape: N=E rows, one per expert, sorted inds [0..E)
    {
        const xr_host = try std.testing.allocator.alloc(f32, E * IN);
        defer std.testing.allocator.free(xr_host);
        for (xr_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) * 0.05 - 0.2;
        const xsh = [_]c_int{ E, 1, IN };
        const x_f32 = mlx.mlx_array_new_data(xr_host.ptr, &xsh, 3, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

        var inds_host: [E]u32 = undefined;
        for (&inds_host, 0..) |*v, i| v.* = @intCast(i);
        const ish = [_]c_int{E};
        const inds = mlx.mlx_array_new_data(&inds_host, &ish, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const no_idx = mlx.mlx_array{ .ctx = null };

        var out_split = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_split);
        try gatherExpertMm(&out_split, x_bf16, q_pair.gate, s_pair.gate, b_pair.gate, no_idx, inds, bits, gs, .affine, true, s);
        var out_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_ref);
        try gatherExpertMm(&out_ref, x_bf16, gq, gsc, gbi, no_idx, inds, bits, gs, .affine, true, s);

        const split_host = try std.testing.allocator.alloc(f32, E * M);
        defer std.testing.allocator.free(split_host);
        const ref_host = try std.testing.allocator.alloc(f32, E * M);
        defer std.testing.allocator.free(ref_host);
        try testReadF32(out_split, split_host, s);
        try testReadF32(out_ref, ref_host, s);
        var nonzero = false;
        for (split_host, ref_host) |a, b| {
            try testing.expectApproxEqAbs(b, a, 0.02);
            if (@abs(a) > 0.001) nonzero = true;
        }
        try testing.expect(nonzero);
    }
}

test "gatherExpertMm dense bf16 matches per-expert ground truth (decode + prefill shapes)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest; // MLX's CPU backend has no bf16 gather_mm
    // Centerpiece TDD gate for fully-dense bf16 MoE. Proves the dense gather_mm
    // path (gatherExpertMm with null scales + generalized transposeBf16Weight)
    // computes the same per-expert matmul as (a) an independent fp32 ground truth
    // and (b) the established quantized gather_qmm path — for BOTH the decode
    // (S=1, unsorted, 5D x) and prefill ([N,1,in], sorted) call shapes used by
    // moeMLP2. If the historical Qwen3.6-A3B-bf16 generation bug lived in the
    // expert gather, this test fails for the right reason.
    const s = mlx.gpuStream();
    const alloc = testing.allocator;

    const E = 4;
    const IN = 32; // must be a multiple of gs
    const OUT = 8;
    const gs = 32; // mlx_quantize supports group sizes 32, 64, 128
    const bits = 8; // near-lossless quant for a tight cross-check

    // Build w_orig [E, OUT, IN] bf16 from a deterministic small-valued buffer.
    var w_host: [E * OUT * IN]f32 = undefined;
    for (&w_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6))) * 0.05;
    var w_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_f32);
    {
        const sh = [_]c_int{ E, OUT, IN };
        w_f32 = mlx.mlx_array_new_data(&w_host, &sh, 3, .float32);
    }
    var w_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf16);
    try mlx.check(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, s));

    // Quantize → [q, sc, bi]; dequantize back so the dense path consumes the
    // exact numbers gather_qmm sees internally (cancels quant error in the
    // dense-vs-quant comparison).
    var qvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_quantize(&qvec, w_bf16, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, s));
    var q_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_w);
    var q_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_sc);
    var q_bi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_bi);
    try mlx.check(mlx.mlx_vector_array_get(&q_w, qvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q_sc, qvec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q_bi, qvec, 2));

    var w_deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_deq);
    try mlx.check(mlx.mlx_dequantize(&w_deq, q_w, q_sc, q_bi, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, .{ .value = .bfloat16, .has_value = true }, s));
    // w_deq_t [E, IN, OUT] — the dense weight layout the loader produces.
    const w_deq_t = try transposeBf16Weight(w_deq, s);
    defer _ = mlx.mlx_array_free(w_deq_t);

    // Read dequantized weights to host for ground truth: w_deq_host[e*OUT*IN + o*IN + k].
    var w_deq_host: [E * OUT * IN]f32 = undefined;
    try testReadF32(w_deq, &w_deq_host, s);

    const null_sc = mlx.mlx_array{ .ctx = null };
    const null_bi = mlx.mlx_array{ .ctx = null };
    const no_idx = mlx.mlx_array{ .ctx = null };

    // ── Decode shape: x_exp [1,1,1,1,IN], inds [1,1,K], sorted=false ──
    {
        const K = 2;
        var x_host: [IN]f32 = undefined;
        for (&x_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2))) * 0.1;
        var x_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_f32);
        {
            const sh = [_]c_int{IN};
            x_f32 = mlx.mlx_array_new_data(&x_host, &sh, 1, .float32);
        }
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));
        var x_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_exp);
        {
            const sh = [_]c_int{ 1, 1, 1, 1, IN };
            try mlx.check(mlx.mlx_reshape(&x_exp, x_bf, &sh, 5, s));
        }
        var x_bf_host: [IN]f32 = undefined;
        try testReadF32(x_bf, &x_bf_host, s);

        const inds_host = [_]u32{ 1, 3 };
        var inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds);
        {
            const sh = [_]c_int{ 1, 1, K };
            inds = mlx.mlx_array_new_data(&inds_host, &sh, 3, .uint32);
        }

        // Ground truth: gt[k*OUT + o] = sum_in x[in] * w_deq[inds[k]][o][in].
        var gt: [K * OUT]f32 = undefined;
        for (0..K) |k| {
            const e = inds_host[k];
            for (0..OUT) |o| {
                var acc: f32 = 0;
                for (0..IN) |in| acc += x_bf_host[in] * w_deq_host[e * OUT * IN + o * IN + in];
                gt[k * OUT + o] = acc;
            }
        }

        // Dense path.
        var dense5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense5);
        try gatherExpertMm(&dense5, x_exp, w_deq_t, null_sc, null_bi, no_idx, inds, bits, gs, .affine, false, s);
        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_squeeze(&dense, dense5, s)); // [K, OUT]
        const dense_host = try alloc.alloc(f32, K * OUT);
        defer alloc.free(dense_host);
        try testReadF32(dense, dense_host, s);

        // Quantized path (cross-check).
        var quant5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant5);
        try gatherExpertMm(&quant5, x_exp, q_w, q_sc, q_bi, no_idx, inds, bits, gs, .affine, false, s);
        var quant = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant);
        try mlx.check(mlx.mlx_squeeze(&quant, quant5, s));
        const quant_host = try alloc.alloc(f32, K * OUT);
        defer alloc.free(quant_host);
        try testReadF32(quant, quant_host, s);

        for (0..K * OUT) |i| {
            try testing.expectApproxEqAbs(gt[i], dense_host[i], 2e-2); // dense == ground truth
            try testing.expectApproxEqAbs(gt[i], quant_host[i], 2e-2); // quant agrees too
        }
    }

    // ── Prefill/sorted shape: x_rep [N,1,IN], sorted_inds [N], sorted=true ──
    {
        const N = 5;
        var x_host: [N * IN]f32 = undefined;
        for (&x_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.07;
        var x_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_f32);
        {
            const sh = [_]c_int{ N, 1, IN };
            x_f32 = mlx.mlx_array_new_data(&x_host, &sh, 3, .float32);
        }
        var x_rep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_rep);
        try mlx.check(mlx.mlx_astype(&x_rep, x_f32, .bfloat16, s));
        var x_bf_host: [N * IN]f32 = undefined;
        try testReadF32(x_rep, &x_bf_host, s);

        const sorted_host = [_]u32{ 0, 0, 1, 2, 3 }; // sorted experts
        var sorted_inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted_inds);
        {
            const sh = [_]c_int{N};
            sorted_inds = mlx.mlx_array_new_data(&sorted_host, &sh, 1, .uint32);
        }

        // Ground truth: gt[i*OUT + o] = sum_in x[i][in] * w_deq[sorted[i]][o][in].
        var gt: [N * OUT]f32 = undefined;
        for (0..N) |i| {
            const e = sorted_host[i];
            for (0..OUT) |o| {
                var acc: f32 = 0;
                for (0..IN) |in| acc += x_bf_host[i * IN + in] * w_deq_host[e * OUT * IN + o * IN + in];
                gt[i * OUT + o] = acc;
            }
        }

        var dense3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense3);
        try gatherExpertMm(&dense3, x_rep, w_deq_t, null_sc, null_bi, no_idx, sorted_inds, bits, gs, .affine, true, s);
        var dense = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_squeeze(&dense, dense3, s)); // [N, OUT]
        const dense_host = try alloc.alloc(f32, N * OUT);
        defer alloc.free(dense_host);
        try testReadF32(dense, dense_host, s);

        var quant3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant3);
        try gatherExpertMm(&quant3, x_rep, q_w, q_sc, q_bi, no_idx, sorted_inds, bits, gs, .affine, true, s);
        var quant = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant);
        try mlx.check(mlx.mlx_squeeze(&quant, quant3, s));
        const quant_host = try alloc.alloc(f32, N * OUT);
        defer alloc.free(quant_host);
        try testReadF32(quant, quant_host, s);

        for (0..N * OUT) |i| {
            try testing.expectApproxEqAbs(gt[i], dense_host[i], 2e-2);
            try testing.expectApproxEqAbs(gt[i], quant_host[i], 2e-2);
        }
    }
}

test "gatherExpertMm nvfp4 matches per-expert dequantized reference" {
    // MoE expert dispatch on an nvfp4 checkpoint: gather_qmm must receive
    // mode="nvfp4" + null biases (decode AND prefill shapes, same calling
    // convention as moeMLP2).
    const s = mlx.gpuStream();

    const E = 4;
    const IN = 32;
    const OUT = 8;

    var w_host: [E * OUT * IN]f32 = undefined;
    for (&w_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6))) * 0.05;
    var w_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_f32);
    {
        const sh = [_]c_int{ E, OUT, IN };
        w_f32 = mlx.mlx_array_new_data(&w_host, &sh, 3, .float32);
    }
    var w_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf16);
    try mlx.check(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, s));

    var qvec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qvec);
    try mlx.check(mlx.mlx_quantize(&qvec, w_bf16, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, s));
    var q_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_w);
    var q_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_sc);
    try mlx.check(mlx.mlx_vector_array_get(&q_w, qvec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q_sc, qvec, 1));

    const null_bi = mlx.mlx_array{ .ctx = null };
    const no_idx = mlx.mlx_array{ .ctx = null };

    var w_deq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_deq);
    try mlx.check(mlx.mlx_dequantize(&w_deq, q_w, q_sc, null_bi, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, s));
    var w_deq_host: [E * OUT * IN]f32 = undefined;
    try testReadF32(w_deq, &w_deq_host, s);

    // ── Decode shape: x_exp [1,1,1,1,IN], inds [1,1,K], sorted=false ──
    {
        const K = 2;
        var x_host: [IN]f32 = undefined;
        for (&x_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2))) * 0.1;
        var x_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_f32);
        {
            const sh = [_]c_int{IN};
            x_f32 = mlx.mlx_array_new_data(&x_host, &sh, 1, .float32);
        }
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));
        var x_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_exp);
        {
            const sh = [_]c_int{ 1, 1, 1, 1, IN };
            try mlx.check(mlx.mlx_reshape(&x_exp, x_bf, &sh, 5, s));
        }
        var x_bf_host: [IN]f32 = undefined;
        try testReadF32(x_bf, &x_bf_host, s);

        const inds_host = [_]u32{ 1, 3 };
        var inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds);
        {
            const sh = [_]c_int{ 1, 1, K };
            inds = mlx.mlx_array_new_data(&inds_host, &sh, 3, .uint32);
        }

        var gt: [K * OUT]f32 = undefined;
        for (0..K) |k| {
            const e = inds_host[k];
            for (0..OUT) |o| {
                var acc: f32 = 0;
                for (0..IN) |in| acc += x_bf_host[in] * w_deq_host[e * OUT * IN + o * IN + in];
                gt[k * OUT + o] = acc;
            }
        }

        var quant5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant5);
        try gatherExpertMm(&quant5, x_exp, q_w, q_sc, null_bi, no_idx, inds, 4, 16, .nvfp4, false, s);
        var quant = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant);
        try mlx.check(mlx.mlx_squeeze(&quant, quant5, s)); // [K, OUT]
        var quant_host: [K * OUT]f32 = undefined;
        try testReadF32(quant, &quant_host, s);

        for (0..K * OUT) |i| try testing.expectApproxEqAbs(gt[i], quant_host[i], 5e-2);
    }

    // ── Prefill/sorted shape: x_rep [N,1,IN], sorted_inds [N], sorted=true ──
    {
        const N = 5;
        var x_host: [N * IN]f32 = undefined;
        for (&x_host, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.07;
        var x_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_f32);
        {
            const sh = [_]c_int{ N, 1, IN };
            x_f32 = mlx.mlx_array_new_data(&x_host, &sh, 3, .float32);
        }
        var x_rep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_rep);
        try mlx.check(mlx.mlx_astype(&x_rep, x_f32, .bfloat16, s));
        var x_bf_host: [N * IN]f32 = undefined;
        try testReadF32(x_rep, &x_bf_host, s);

        const sorted_host = [_]u32{ 0, 0, 1, 2, 3 };
        var sorted_inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted_inds);
        {
            const sh = [_]c_int{N};
            sorted_inds = mlx.mlx_array_new_data(&sorted_host, &sh, 1, .uint32);
        }

        var gt: [N * OUT]f32 = undefined;
        for (0..N) |i| {
            const e = sorted_host[i];
            for (0..OUT) |o| {
                var acc: f32 = 0;
                for (0..IN) |in| acc += x_bf_host[i * IN + in] * w_deq_host[e * OUT * IN + o * IN + in];
                gt[i * OUT + o] = acc;
            }
        }

        var quant3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant3);
        try gatherExpertMm(&quant3, x_rep, q_w, q_sc, null_bi, no_idx, sorted_inds, 4, 16, .nvfp4, true, s);
        var quant = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quant);
        try mlx.check(mlx.mlx_squeeze(&quant, quant3, s));
        var quant_host: [N * OUT]f32 = undefined;
        try testReadF32(quant, &quant_host, s);

        for (0..N * OUT) |i| try testing.expectApproxEqAbs(gt[i], quant_host[i], 5e-2);
    }
}

test "moe_cuda: gatherExpertMm requires Blackwell and TF32 for grouped bf16" {
    try testing.expect(groupedBf16Device(.{ 12, 1 }, null));
    try testing.expect(groupedBf16Device(.{ 12, 1 }, "1"));
    try testing.expect(!groupedBf16Device(.{ 12, 1 }, "0"));
    try testing.expect(groupedBf16Device(.{ 12, 0 }, "1"));
    try testing.expect(!groupedBf16Device(.{ 6, 1 }, null));
}

test "moe_cuda: gatherExpertMm grouped bf16 row, expert and signed stride limits" {
    try testing.expect(groupedBf16Stride(2559, &.{ 256, 512, 2048 }) == null);
    try testing.expectEqual(512 * 2048, groupedBf16Stride(2560, &.{ 256, 512, 2048 }).?);
    try testing.expect(groupedBf16Stride(10250, &.{ 1025, 1, 1 }) == null);
    try testing.expectEqual((1 << 31) - 1, groupedBf16Stride(10240, &.{ 1024, 1, std.math.maxInt(c_int) }).?);
    try testing.expect(groupedBf16Stride(10240, &.{ 1024, 32768, 65536 }) == null);
}

test "moe_cuda: gatherExpertMm groups sorted bf16 rows with a singleton axis and empty experts" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(4771);
    const rows = try sc.keep(try testRandWeightBf16(prng.random(), &.{ 256, 512 }, s));
    var x = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_expand_dims(&x, rows, -2, s), &x);
    var ids: [256]i32 = undefined;
    @memset(ids[0..193], 1);
    @memset(ids[193..255], 4);
    ids[255] = 6;
    const rhs = try sc.astype(try sc.fromI32(&ids, &.{ids.len}), .uint32);
    const bank = try sc.keep(try testRandWeightBf16(prng.random(), &.{ 8, 128, 512 }, s));
    for ([_]mlx.mlx_array{ bank, try sc.slice(bank, 1, 64, 128) }, 0..) |weights, i| {
        const w = try sc.keep(try transposeBf16Weight(weights, s));
        try testing.expect(!mlx.arrayIsAvailable(w));
        var first = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(first);
        try gatherExpertMm(&first, x, w, .{}, .{}, .{}, rhs, 0, 0, .affine, true, s);
        try mlx.check(mlx.mlx_array_eval(first));
        var scalar = mlx.mlx_array_new();
        _ = try sc.res(mlx.mlx_gather_mm(&scalar, x, w, .{}, rhs, false, s), &scalar);
        const truth = try sc.matmul(try sc.astype(x, .float32), try sc.astype(try sc.take(w, rhs), .float32));
        const baseline = try testErrVsTruth(scalar, truth, s);
        // Only a packed bank has the expert stride assumed by CUDA's grouped GEMM.
        var expected = mlx.mlx_array_new();
        const cc = device.device().cuda_cc;
        const grouped = i == 0 and groupedBf16Device(cc, env.span(.MLX_ENABLE_TF32));
        _ = try sc.res(mlx.mlx_gather_mm(&expected, x, w, .{}, rhs, grouped, s), &expected);
        const strided = try sc.slice(try sc.concat(&.{ x, x }, 1), 1, 0, 1);
        for ([_]mlx.mlx_array{ x, strided }) |input| {
            var got = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got);
            try gatherExpertMm(&got, input, w, .{}, .{}, .{}, rhs, 0, 0, .affine, true, s);
            const err = try testErrVsTruth(got, truth, s);
            try testing.expect(err.rms <= 1.001 * baseline.rms and err.max < 0.04);
            try testing.expect(try bf16BitsEqual(first, got));
            try testing.expect(try bf16BitsEqual(got, expected));
        }
    }
}
