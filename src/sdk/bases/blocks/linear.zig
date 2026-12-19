//! copied_from: sdk/blocks/linear/qmatmul.zig (`qmatmul`, `qmatmulMaybeBias` without the row-exact arm).
//! A projection over its own quant geometry, and a row-joined group of them.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const lora_stack = @import("../../weights/lora.zig");
const qmatmulBits = @import("../../blocks/linear/qmatmul.zig").qmatmulBits;
const sliceQkvPart = @import("../../blocks/linear/fused_rows.zig").sliceQkvPart;
const qmv2 = @import("../../blocks/qmm/qmv2.zig");
const qmv_nax2 = @import("../../blocks/qmm/qmv_nax2.zig");
const qmm_int8 = @import("../../blocks/qmm/qmm_int8.zig");
const rht = @import("../../quant/hadamard/rht.zig");
const outside = @import("../../quant/outside.zig");
const gemm_cuda = @import("../../blocks/linear/gemm_bf16_cuda.zig");

const Array = ops.Array;
const Graph = ops.Graph;

/// The CUDA GEMM over a dense pre-transposed `w` `[in, out]` at prompt width (`gemm_cuda.MIN_ROWS`), for projections
/// marked `cuda_gemm`, whose `w` the load evaluated (its strides are real); null where it does not serve. A SwiGLU
/// epilogue reads an 8-row interleaved gate|up.
pub fn cudaGemm(x: Array, w: Array, epi: gemm_cuda.Epilogue, s: ops.Stream) !?Array {
    if (mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const xs = ops.shape(x);
    if (xs.len < 2) return null;
    var rows: i64 = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    if (rows < gemm_rows_min) return null;
    const st = gemm_cuda.realStrides(w) orelse return null;
    // A padded plain projection (the load found MLX taking padded views) stays on cuBLAS; an unpadded one takes this
    // GEMM. Decided by the weight itself, so a later load's probe never moves this model's route.
    if (epi == .store and st[1] != @as(usize, @intCast(xs[xs.len - 1]))) return null;
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, w, s));
    return gemm_cuda.matmulT(x, wt, .{ st[1], st[0] }, epi, s);
}

pub const gemm_rows_min: i64 = gemm_cuda.MIN_ROWS;
pub const CudaGemmEpilogue = gemm_cuda.Epilogue;

// MLX flattens the leading axes before choosing GEMV or GEMM.
fn atMostRows(x: Array, rows: usize) bool {
    const sh = ops.shape(x);
    return mlx.mlx_array_size(x) <= rows * @as(usize, @intCast(sh[sh.len - 1]));
}

/// `x @ w^T` (+ an additive `bias`). A dense `w` is stored pre-transposed `[in, out]` with null scales.
pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    /// The additive projection bias (Qwen2's q/k/v, BERT); null = none.
    bias: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,
    /// A ternary 2-bit pack (every bias exactly -scale): decode and verify rows take qmv2's kernels, as the engine's.
    ternary: bool = false,
    /// A Hadamard (Prism) pack's registry: every projection of the pack takes the rotated arm, reading its input as
    /// `H_block(signs * x)` through the registry's memo (`signs` pooled there; null = an unrotated weight).
    rht: ?*rht.Registry = null,
    signs: Array = .{},
    /// A projection an outside quant plugin loaded (`sdk/quant/outside_model.zig`): its table runs the matmul. `w` is
    /// then the plugin's first array, so a presence check holds; `s` stays unset.
    ext: ?outside.Weight = null,
    /// Runtime (unfused) LoRA refs (`sdk/weights/lora.zig`, pre-transposed `at` `[in, r]` and `bt` `[r, out]`):
    /// applied as `y += scale·(x@at)@bt` on the base projection, whose weights — dense or quantized — are never
    /// touched; `x` is the input in the weight's basis (`project`). Empty (count 0) = none. The arrays belong to the
    /// loaded adapter that installed them and must outlive every forward until it clears the field.
    lora_refs: [lora_stack.MAX_LORAS]lora_stack.Ref = @splat(lora_stack.no_ref),
    lora_count: u8 = 0,
    /// A dense projection that takes the CUDA GEMM at prompt width (`cudaGemm`; an embedding pack's, set at load).
    cuda_gemm: bool = false,
    /// The same weights as tight [out, K + pad] rows, including the zero columns, for one-row GEMV.
    cuda_rows: Array = .{},

    fn gemvOperands(l: *const Linear, g: *Graph, x: Array) !struct { Array, Array } {
        const k = ops.shape(l.w)[0];
        // At 256 or more 8-element chunks, MLX's row_dot_tpr cannot widen further with padding.
        // Appending zero chunks then preserves every lane's sum and the reduction tree.
        if (l.cuda_rows.ctx != null and k >= 2048 and @rem(k, 8) == 0) {
            const pad = ops.shape(l.cuda_rows)[1] - k;
            const input = if (pad == 0) try g.contiguous(x) else try g.padAxis(x, @intCast(ops.shape(x).len - 1), 0, pad);
            return .{ input, try g.transpose(l.cuda_rows, &.{ 1, 0 }) };
        }
        const rows = try g.contiguous(try g.transpose(l.w, &.{ 1, 0 }));
        return .{ try g.contiguous(x), try g.transpose(rows, &.{ 1, 0 }) };
    }

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.bias.ctx == null) return g.adopt(try l.project(g, x));
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.add(try t.adopt(try l.project(g, x)), l.bias));
    }

    /// The projection plus its adapters' `Σ scale·(x_in@at)@bt` — one `addmm` over the concatenated ranks, so `y`
    /// rounds once — unowned. `x_in` is the input in the weight's basis: a projection that rotates its input holds
    /// its A rotated too (`lora_stack.textRef`), since a fused seam hands it only the rotation. That arm skips the
    /// int8 rotated route, which never writes the rotation the delta reads.
    fn project(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.lora_count == 0) return l.matmul(g, x);
        const refs = l.lora_refs[0..l.lora_count];
        if (!l.rotatesInput()) {
            const y = try l.matmul(g, x);
            defer _ = mlx.mlx_array_free(y);
            return lora_stack.addTo(y, x, refs, g.s);
        }
        const reg = l.rht.?;
        const xr = try reg.applyIn(x, l.signs, g.s);
        defer _ = mlx.mlx_array_free(xr);
        const y = try l.onRotated(reg, xr, g.s);
        defer _ = mlx.mlx_array_free(y);
        return lora_stack.addTo(y, xr, refs, g.s);
    }

    /// Does the projection read its input rotated (`H(signs·x)`)? An adapter's A must be built in that basis.
    pub fn rotatesInput(l: *const Linear) bool {
        return l.ext == null and l.rht != null and l.signs.ctx != null;
    }

    /// Rows one call takes with each row given its one-row call's bytes: the outside table's declared width for a
    /// projection it runs (`QuantTable.exact_rows`), else one (MLX picks a matmul kernel by the row count).
    pub fn exactRows(l: *const Linear) c_int {
        const n: u32 = if (l.ext) |*e| e.exactRows() else 1;
        return @intCast(@min(n, 1 << 16));
    }

    /// `forward` with each row of one sequence's `x` `[1, S, in]` given its own one-row call's bytes: calls of
    /// `exactRows` rows.
    pub fn forwardRows(l: *const Linear, g: *Graph, x: Array) !Array {
        const Call = struct {
            l: *const Linear,
            g: *Graph,
            fn run(c: @This(), part: Array) anyerror!Array {
                return c.l.project(c.g, part);
            }
        };
        const y = try g.adopt(try eachRows(x, l.exactRows(), g.s, Call{ .l = l, .g = g }, Call.run));
        return if (l.bias.ctx == null) y else g.add(y, l.bias);
    }

    fn matmul(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.cuda_gemm and l.s.ctx == null and l.ext == null and l.rht == null and !l.ternary) {
            // A padded weight would bypass the tight one-row GEMV.
            if (atMostRows(x, 1)) {
                var t = g.scope();
                defer t.deinit();
                const input, const w = try l.gemvOperands(&t, x);
                return t.escape(try t.matmul(input, w));
            }
            if (try cudaGemm(x, l.w, .store, g.s)) |y| return y;
        }
        if (l.ext) |*e| return e.matmul(x, g.s);
        if (l.rht) |reg| return l.rotated(reg, x, g.s);
        if (l.ternary) {
            if (try qmv_nax2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, g.s)) |y| return y;
            if (try qmv2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, true, false, g.s)) |y| return y;
        }
        return qmatmulBits(x, l.w, l.s, l.b, l.bits, l.group_size, l.mode, g.s);
    }

    /// The engine's rotated arm: the 2-bit kernels first (each declines what it does not serve), then the opt-in int8
    /// prompt route, then stock qmm.
    fn rotated(l: *const Linear, reg: *rht.Registry, x: Array, s: ops.Stream) !Array {
        // With int8 on, a prompt-width rotation rides the quantizer: the rotated activation is never written.
        if (reg.int8) |ic| if (l.signs.ctx != null) if (try qmm_int8.qmmRotated(ic, x, l.signs, reg.block, l.w, l.s, l.b, l.bits, l.group_size, reg.bias_is_neg_scale, s)) |y| return y;
        const xr = if (l.signs.ctx != null) try reg.applyIn(x, l.signs, s) else x;
        defer if (l.signs.ctx != null) {
            _ = mlx.mlx_array_free(xr);
        };
        return l.onRotated(reg, xr, s);
    }

    /// The rotated arm over an input already in the weight's basis.
    fn onRotated(l: *const Linear, reg: *rht.Registry, xr: Array, s: ops.Stream) !Array {
        if (try qmv_nax2.qmm(xr, l.w, l.s, l.b, l.bits, l.group_size, s)) |y| return y;
        if (try qmv2.qmm(xr, l.w, l.s, l.b, l.bits, l.group_size, l.signs.ctx != null and reg.bias_is_neg_scale, true, s)) |y| return y;
        if (reg.int8) |ic| if (try qmm_int8.qmm(ic, xr, l.w, l.s, l.b, l.bits, l.group_size, l.signs.ctx != null and reg.bias_is_neg_scale, s)) |y| return y;
        return qmatmulBits(xr, l.w, l.s, l.b, l.bits, l.group_size, l.mode, s);
    }
};

/// `f(ctx, part)` over the rows of `x` (axis -2) in parts of at most `width` rows, joined on that axis: a new array.
pub fn eachRows(x: Array, width: c_int, s: ops.Stream, ctx: anytype, comptime f: fn (@TypeOf(ctx), Array) anyerror!Array) !Array {
    const sh = mlx.getShape(x);
    const nd = sh.len;
    const rows = sh[nd - 2];
    if (rows <= width) return f(ctx, x);
    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    var lo: [8]c_int = @splat(0);
    var hi: [8]c_int = undefined;
    const ones: [8]c_int = @splat(1);
    @memcpy(hi[0..nd], sh);
    var at: c_int = 0;
    while (at < rows) : (at += width) {
        lo[nd - 2] = at;
        hi[nd - 2] = @min(rows, at + width);
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, x, &lo, nd, &hi, nd, &ones, nd, s));
        const y = try f(ctx, part);
        defer _ = mlx.mlx_array_free(y);
        _ = mlx.mlx_vector_array_append_value(parts, y);
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, parts, @intCast(nd - 2), s));
    return out;
}

/// Projections that read one input joined along their output rows (one matmul at decode width); null `lin.w` =
/// not built.
pub const Joined = struct {
    lin: Linear = .{},
    widths: [4]c_int = @splat(0),
    /// Two equal parts in blocks of 8 rows (part 0's, then part 1's: `gemm_bf16_cuda.interleaveGateUp`), dense: the
    /// parts have no weights of their own, and `part` takes the blocks apart.
    interleave8: bool = false,

    pub fn built(j: *const Joined) bool {
        return j.lin.w.ctx != null;
    }

    /// Project [B, S, K]. On GB10, cuBLAS can change reduction with output width through 96 rows.
    pub fn forward(j: *const Joined, g: *Graph, x: Array, views: []const Array) !Array {
        if (!j.lin.cuda_gemm or !atMostRows(x, 96)) return j.lin.forward(g, x);
        const one = atMostRows(x, 1);
        if (j.interleave8 and !one and atMostRows(x, 64)) return j.lin.forward(g, x);
        var t = g.scope();
        defer t.deinit();
        const input, const w = if (one) try j.lin.gemvOperands(&t, x) else .{ x, j.lin.w };
        var parts: [4]Array = undefined;
        var start: c_int = 0;
        for (views, 0..) |view, i| {
            const end = start + j.widths[i];
            // Two equal spans of the physical interleave give each call the original width. Concatenating
            // their outputs leaves the 8-row blocks in place for SwiGLU.
            const part_w = if (one or j.interleave8) try t.sliceAxis(w, 1, start, end) else view;
            parts[i] = try t.matmul(input, part_w);
            start = end;
        }
        return g.concat(parts[0..views.len], -1);
    }

    /// Columns of part `i` of a joined matmul result `y`.
    pub fn part(j: *const Joined, g: *Graph, y: Array, i: usize) !Array {
        if (j.interleave8) {
            const sh = ops.shape(y);
            var blocks: [8]c_int = undefined;
            @memcpy(blocks[0 .. sh.len - 1], sh[0 .. sh.len - 1]);
            blocks[sh.len - 1] = @divExact(sh[sh.len - 1], 16);
            blocks[sh.len] = 2;
            blocks[sh.len + 1] = 8;
            const b4 = try g.reshape(y, blocks[0 .. sh.len + 2]);
            const half = try g.sliceAxis(b4, @intCast(sh.len), @intCast(i), @intCast(i + 1));
            var out_shape: [8]c_int = undefined;
            @memcpy(out_shape[0..sh.len], sh);
            out_shape[sh.len - 1] = @divExact(sh[sh.len - 1], 2);
            return g.reshape(half, out_shape[0..sh.len]);
        }
        var start: c_int = 0;
        for (j.widths[0..i]) |w| start += w;
        var out = mlx.mlx_array_new();
        sliceQkvPart(&out, y, start, j.widths[i], g.s) catch |e| {
            _ = mlx.mlx_array_free(out);
            return e;
        };
        return g.adopt(out);
    }
};

// ── tests ──

test "linear: forwardRows gives each row of an affine projection its own one-row forward's bytes" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const in: usize = 512;
    const rows = 6;
    var prng = std.Random.DefaultPrng.init(11);
    const wbuf = try testing.allocator.alloc(f32, 256 * in);
    defer testing.allocator.free(wbuf);
    for (wbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    const dense = try g.astype(try g.adopt(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ 256, @intCast(in) }, 2, .float32)), .bfloat16);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{ .ctx = null }, s));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, q, i));
        p.* = try g.adopt(t);
    }
    const l: Linear = .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 4, .group_size = 64 };
    try testing.expectEqual(@as(c_int, 1), l.exactRows());
    const xbuf = try testing.allocator.alloc(f32, rows * in);
    defer testing.allocator.free(xbuf);
    for (xbuf) |*v| v.* = prng.random().floatNorm(f32);
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(xbuf.ptr, &[_]c_int{ 1, rows, @intCast(in) }, 3, .float32)), .bfloat16);
    // Each row from a buffer of its own, as a serial decode step hands it over.
    var want: [rows]Array = undefined;
    for (&want, 0..) |*w, r| {
        const one = try g.astype(try g.adopt(mlx.mlx_array_new_data(xbuf[r * in ..].ptr, &[_]c_int{ 1, 1, @intCast(in) }, 3, .float32)), .bfloat16);
        w.* = try l.forward(&g, one);
    }
    try ops.expectBitEqual(try l.forwardRows(&g, x), try g.concat(&want, 1));
}

test "linear: runtime lora refs equal the folded weight's output" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var stale: [512]u8 = undefined;
    _ = mlx.takeError(&stale); // a shard neighbour's latch would fail our first matmul
    const testing = std.testing;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const in: usize = 32;
    const out: usize = 24;
    const r: usize = 4;
    var prng = std.Random.DefaultPrng.init(7);
    var wbuf: [out * in]f32 = undefined;
    for (&wbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    var abuf: [in * r]f32 = undefined; // at [in, r]
    var bbuf: [r * out]f32 = undefined; // bt [r, out]
    for (&abuf) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    for (&bbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    var l: Linear = .{ .w = try g.astype(try g.adopt(mlx.mlx_array_new_data(&wbuf, &[_]c_int{ @intCast(in), @intCast(out) }, 2, .float32)), .bfloat16) };
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(&abuf, &[_]c_int{ 1, 1, @intCast(in) }, 3, .float32)), .bfloat16);
    // Attach one ref (scale 1.5) and forward through the runtime arm.
    l.lora_refs[0] = .{ .at = try g.adopt(mlx.mlx_array_new_data(&abuf, &[_]c_int{ @intCast(in), @intCast(r) }, 2, .float32)), .bt = try g.adopt(mlx.mlx_array_new_data(&bbuf, &[_]c_int{ @intCast(r), @intCast(out) }, 2, .float32)), .scale = 1.5 };
    l.lora_count = 1;
    defer l.lora_count = 0;
    const with = try l.forward(&g, x);
    // The load-time fold arm on the same weight and ref: y' = x @ (W + scale·B@A)^T.
    var folded: Linear = .{ .w = try g.adopt(try lora_stack.foldDense(l.w, l.lora_refs[0], .in_out, s)) };
    // The two arms round in different orders (bf16 matmuls vs one f32 fold), so the bar is bf16's
    // tolerance, not bit equality.
    const got = try g.astype(with, .float32);
    const want = try g.astype(try folded.forward(&g, x), .float32);
    _ = mlx.mlx_array_eval(got);
    _ = mlx.mlx_array_eval(want);
    const gd = mlx.mlx_array_data_float32(got) orelse return error.NoData;
    const wd = mlx.mlx_array_data_float32(want) orelse return error.NoData;
    var max_abs: f32 = 0;
    for (0..out) |i| max_abs = @max(max_abs, @abs(gd[i] - wd[i]));
    try testing.expect(max_abs <= 1e-2);
}

test "linear: an adapted rotated projection adds scale*(x.A).B to its base, read from x or from a seeded rotation" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const in: usize = 2048;
    const out: usize = 128;
    const r: usize = 8;
    const rows = 5;
    const scale: f32 = 20.0;
    var prng = std.Random.DefaultPrng.init(29);
    const rnd = prng.random();
    const wbuf = try testing.allocator.alloc(f32, out * in);
    defer testing.allocator.free(wbuf);
    for (wbuf) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const dense = try g.astype(try g.adopt(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ out, in }, 2, .float32)), .float16);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{ .ctx = null }, s));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, q, i));
        p.* = try g.adopt(t);
    }
    var sb: [in]f32 = undefined;
    for (&sb) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
    const signs = try g.adopt(mlx.mlx_array_new_data(&sb, &[_]c_int{in}, 1, .float32));
    var reg = rht.Registry.init(testing.allocator, 1024);
    defer reg.deinit();
    reg.bias_is_neg_scale = false;
    const sf = try rht.signsF32(signs, s);
    defer _ = mlx.mlx_array_free(sf);
    try mlx.check(mlx.mlx_array_eval(sf));
    try reg.register(parts[0], signs, sf);
    const bare: Linear = .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 4, .group_size = 64, .rht = &reg, .signs = reg.get(parts[0]).? };
    const abuf = try testing.allocator.alloc(f32, in * r);
    defer testing.allocator.free(abuf);
    for (abuf) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    var bbuf: [r * out]f32 = undefined;
    for (&bbuf) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const a_raw = try g.adopt(mlx.mlx_array_new_data(abuf.ptr, &[_]c_int{ in, r }, 2, .float32));
    const b_raw = try g.adopt(mlx.mlx_array_new_data(&bbuf, &[_]c_int{ r, out }, 2, .float32));
    const xbuf = try testing.allocator.alloc(f32, rows * in);
    defer testing.allocator.free(xbuf);
    for (xbuf) |*v| v.* = rnd.floatNorm(f32);
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(xbuf.ptr, &[_]c_int{ 1, rows, in }, 3, .float32)), .float16);
    // The dense reference on the host, from the f16 x the projection reads: scale * (x.A).B.
    var xh: [rows * in]f32 = undefined;
    {
        const x32 = try g.astype(x, .float32);
        try mlx.check(mlx.mlx_array_eval(x32));
        @memcpy(&xh, mlx.mlx_array_data_float32(x32).?[0 .. rows * in]);
    }
    var want: [rows * out]f32 = @splat(0);
    for (0..rows) |i| {
        var h: [r]f32 = @splat(0);
        for (0..r) |k| for (0..in) |j| {
            h[k] += xh[i * in + j] * abuf[j * r + k];
        };
        for (0..out) |o| for (0..r) |k| {
            want[i * out + o] += scale * h[k] * bbuf[k * out + o];
        };
    }
    const base = try bare.forward(&g, x);
    {
        const pair = try lora_stack.textRef(a_raw, b_raw, bare.signs, 1024, scale, .float16, s);
        defer {
            _ = mlx.mlx_array_free(pair.at);
            _ = mlx.mlx_array_free(pair.bt);
        }
        var l = bare;
        l.lora_refs[0] = pair;
        l.lora_count = 1;
        reg.dropMemo();
        const from_x = try l.forward(&g, x);
        // A fused seam hands the projection only the rotation, seeded under itself (`want_normed = false`).
        const xr = try g.adopt(try rht.transform(x, bare.signs, 1024, false, s));
        try reg.seed(xr, bare.signs, xr);
        const from_rot = try l.forward(&g, xr);
        reg.dropMemo();
        try ops.expectBitEqual(from_rot, from_x);
        const d = try g.astype(try g.sub(from_x, base), .float32);
        try mlx.check(mlx.mlx_array_eval(d));
        const got = mlx.mlx_array_data_float32(d).?[0 .. rows * out];
        // f16 output rounding of the base and of the sum dominate the tolerance.
        for (got, want) |gv, wv| try testing.expectApproxEqAbs(wv, gv, 2e-2 + 2e-2 * @abs(wv));
    }
    // And forwardRows takes the delta per part, as forward does.
    const pair = try lora_stack.textRef(a_raw, b_raw, bare.signs, 1024, scale, .float16, s);
    defer {
        _ = mlx.mlx_array_free(pair.at);
        _ = mlx.mlx_array_free(pair.bt);
    }
    var l = bare;
    l.lora_refs[0] = pair;
    l.lora_count = 1;
    var one_rows: [rows]Array = undefined;
    for (&one_rows, 0..) |*o, i| {
        reg.dropMemo();
        o.* = try l.forward(&g, try g.slice(x, &.{ 0, @intCast(i), 0 }, &.{ 1, @intCast(i + 1), @intCast(in) }));
    }
    reg.dropMemo();
    try ops.expectBitEqual(try l.forwardRows(&g, x), try g.concat(&one_rows, 1));
}

test "bases linear: an 8-row interleaved join's parts are its gate and up columns, in order" {
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer g.deinit();
    var vals: [2][128 * 2]f32 = undefined;
    for (&vals, 0..) |*v, which| for (v, 0..) |*e, i| {
        e.* = @floatFromInt(which * 1000 + i);
    };
    const gate = try g.fromSlice(f32, &vals[0], &.{ 128, 2 });
    const up = try g.fromSlice(f32, &vals[1], &.{ 128, 2 });
    const il = try g.adopt(try gemm_cuda.interleaveGateUp(gate, up, g.s));
    const y = try g.transpose(il, &.{ 1, 0 }); // [2, 256]: a joined matmul's output columns
    const j: Joined = .{ .interleave8 = true, .widths = .{ 128, 128, 0, 0 } };
    for ([_]Array{ gate, up }, 0..) |want_rows, i| {
        const got = try g.call(mlx.mlx_contiguous, .{ try j.part(&g, y, i), false });
        const want = try g.call(mlx.mlx_contiguous, .{ try g.transpose(want_rows, &.{ 1, 0 }), false });
        try ops.eval(got);
        try ops.eval(want);
        try testing.expectEqualSlices(c_int, &.{ 2, 128 }, ops.shape(got));
        const a = mlx.mlx_array_data_float32(got) orelse return error.TestUnexpectedNullData;
        const b = mlx.mlx_array_data_float32(want) orelse return error.TestUnexpectedNullData;
        try testing.expectEqualSlices(f32, b[0..256], a[0..256]);
    }
}

test "linear_cuda: joined QKV and interleaved gate and up equal separate MLX matmuls" {
    const randn = @import("../../blocks/dit/testkit.zig").randn;
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!gemm_cuda.deviceOk(s)) return error.SkipZigTest;
    const takes_padded = @import("../../blocks/linear/embed_gemm_cuda.zig").mlxTakesPaddedViews(s);
    for ([_]Joined{
        .{ .widths = .{ 4096, 1024, 1024, 0 } },
        .{ .widths = .{ 12288, 12288, 0, 0 }, .interleave8 = true },
    }) |join| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        // The middle term survives a 64-thread row reduction but cancels with 32 threads.
        var row: [4096]f32 = @splat(0);
        row[0] = 1;
        row[256] = 0x1p-25;
        row[512] = -1;
        const cancel = try g.astype(try g.fromSlice(f32, &row, &.{ 1, 4096 }), .bfloat16);
        var parts: [3]Array = undefined;
        const count: usize = if (join.interleave8) 2 else 3;
        const ws = parts[0..count];
        for (ws, 0..) |*w, i| {
            const base = try randn(&g, &.{ join.widths[i], 4096 }, 61 + i, .bfloat16, 0.02);
            w.* = try g.sliceUpdate(base, cancel, &.{ 0, 0 }, &.{ 1, 4096 });
        }
        const all = if (join.interleave8) try g.adopt(try gemm_cuda.interleaveGateUp(ws[0], ws[1], s)) else try g.concat(ws, 0);
        const buf = try g.padAxis(all, 1, 0, 64);
        const padded = try g.sliceAxis(buf, 1, 0, 4096);
        for ([_]Array{ all, padded }, [_]usize{ 4096, 4160 }) |weight, stride| {
            // Without the row-stride patch MLX copies the transposed view, so the load only builds tight joins.
            if (stride != 4096 and !takes_padded) continue;
            var j = join;
            j.lin = .{ .w = try g.transpose(weight, &.{ 1, 0 }), .cuda_gemm = true, .cuda_rows = if (stride == 4096) all else buf };
            var views: [3]Array = @splat(.{});
            var start: c_int = 0;
            if (!j.interleave8) for (views[0..count], 0..) |*v, i| {
                v.* = try g.sliceAxis(j.lin.w, 1, start, start + j.widths[i]);
                try ops.eval(v.*);
                start += j.widths[i];
            };
            try ops.eval(j.lin.w);
            try std.testing.expectEqual(stride, gemm_cuda.realStrides(j.lin.w).?[1]);
            const small = comptime blk: {
                var sizes: [128][2]c_int = undefined;
                for (&sizes, 1..) |*bs, m| bs.* = .{ 1, m };
                break :blk sizes;
            };
            for (small ++ [_][2]c_int{
                .{ 16, 1 },  .{ 16, 5 },  .{ 3, 50 },  .{ 1, 160 },  .{ 1, 232 },  .{ 1, 255 }, .{ 1, 257 },
                .{ 1, 384 }, .{ 1, 512 }, .{ 1, 700 }, .{ 1, 1022 }, .{ 1, 1023 }, .{ 4, 256 }, .{ 16, 232 },
            }) |bs| {
                var t = g.scope();
                defer t.deinit();
                const shape = [_]c_int{ bs[0], bs[1], 4096 };
                const x = if (bs[0] * bs[1] <= 9) try t.ones(&shape, .bfloat16) else try randn(&t, &shape, 54, .bfloat16, 1);
                if (join.interleave8 and bs[0] == 1) try std.testing.expect(try cudaGemm(x, j.lin.w, .swiglu, s) == null);
                const input = if (stride == 4096) x else try t.sliceAxis(try t.padAxis(x, 2, 0, 64), 2, 0, 4096);
                const y = try j.forward(&t, input, views[0..count]);
                for (ws, 0..) |w, i| {
                    const want = try t.matmul(x, try t.transpose(w, &.{ 1, 0 }));
                    try std.testing.expect(try bf16BitEqual(try j.part(&t, y, i), want, s));
                }
            }
        }
    }
}

test "linear_cuda: small padded output and down projections match tight MLX matmuls" {
    const randn = @import("../../blocks/dit/testkit.zig").randn;
    const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!gemm_cuda.deviceOk(s)) return error.SkipZigTest;
    for ([_]c_int{ 4096, 12288 }) |k| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const w = try randn(&g, &.{ 4096, k }, 64, .bfloat16, 0.02);
        const buf = try g.padAxis(w, 1, 0, 64);
        const padded = try g.sliceAxis(buf, 1, 0, k);
        const l: Linear = .{ .w = try g.transpose(padded, &.{ 1, 0 }), .cuda_gemm = true, .cuda_rows = buf };
        try ops.eval(l.w);
        for (1..10) |rows| {
            const x = try randn(&g, &.{ @intCast(rows), 1, k }, 65, .bfloat16, 1);
            const input = try g.sliceAxis(try g.padAxis(x, 2, 0, 64), 2, 0, k);
            const want = try g.matmul(x, try g.transpose(w, &.{ 1, 0 }));
            try std.testing.expect(try bf16BitEqual(try l.forward(&g, input), want, s));
        }
    }
}
