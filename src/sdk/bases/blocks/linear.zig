//! copied_from: sdk/blocks/linear/qmatmul.zig (`qmatmul`, `qmatmulMaybeBias` without the row-exact arm).
//! A projection over its own quant geometry, and a row-joined group of them.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const qmatmulBits = @import("../../blocks/linear/qmatmul.zig").qmatmulBits;
const sliceQkvPart = @import("../../blocks/linear/fused_rows.zig").sliceQkvPart;
const qmv2 = @import("../../blocks/qmm/qmv2.zig");
const qmv_nax2 = @import("../../blocks/qmm/qmv_nax2.zig");
const qmm_int8 = @import("../../blocks/qmm/qmm_int8.zig");
const rht = @import("../../quant/hadamard/rht.zig");
const outside = @import("../../quant/outside.zig");
const text_lora = @import("../../weights/text_lora.zig");

const Array = ops.Array;
const Graph = ops.Graph;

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
    /// The server's one text adapter on this projection (`--text-lora`), its A in this projection's input basis;
    /// null = none, and the projection keeps its exact base bytes.
    lora: ?*const text_lora.Pair = null,

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.bias.ctx == null) return g.adopt(try l.matmul(g, x));
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.add(try t.adopt(try l.matmul(g, x)), l.bias));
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
                return c.l.matmul(c.g, part);
            }
        };
        const y = try g.adopt(try eachRows(x, l.exactRows(), g.s, Call{ .l = l, .g = g }, Call.run));
        return if (l.bias.ctx == null) y else g.add(y, l.bias);
    }

    fn matmul(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.lora) |p| return l.adapted(p, x, g.s);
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

    /// `base(x) + scale·(x_in·A)·B`, `x_in` the input in the weight's basis (the rotation the base reads, through the
    /// registry's memo, so a seeded seam's rotation is read as-is). The int8 rotated route is skipped: it never
    /// writes the rotated activation the delta reads (the int8 route over `x_in` still serves). An outside table reads
    /// `x` unrotated, as `matmul` hands it, so its A is unrotated too (`rotatesInput`).
    fn adapted(l: *const Linear, p: *const text_lora.Pair, x: Array, s: ops.Stream) !Array {
        const reg = l.rht;
        const rot = l.rotatesInput();
        const xr = if (rot) try reg.?.applyIn(x, l.signs, s) else x;
        defer if (rot) {
            _ = mlx.mlx_array_free(xr);
        };
        const y = if (l.ext) |*e| try e.matmul(xr, s) else if (reg) |r| try l.onRotated(r, xr, s) else try l.matmulBare(xr, s);
        defer _ = mlx.mlx_array_free(y);
        return text_lora.apply(y, xr, p, s);
    }

    /// Does the projection read its input rotated (`H(signs·x)`)? An adapter's A must be built in that basis.
    pub fn rotatesInput(l: *const Linear) bool {
        return l.ext == null and l.rht != null and l.signs.ctx != null;
    }

    fn matmulBare(l: *const Linear, x: Array, s: ops.Stream) !Array {
        if (l.ternary) {
            if (try qmv_nax2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, s)) |y| return y;
            if (try qmv2.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, true, false, s)) |y| return y;
        }
        return qmatmulBits(x, l.w, l.s, l.b, l.bits, l.group_size, l.mode, s);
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

    pub fn built(j: *const Joined) bool {
        return j.lin.w.ctx != null;
    }

    /// Columns of part `i` of a joined matmul result `y`.
    pub fn part(j: *const Joined, g: *Graph, y: Array, i: usize) !Array {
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
    inline for (.{ text_lora.Math.f32, text_lora.Math.act }) |math| {
        const pair = try text_lora.build(a_raw, b_raw, bare.signs, 1024, scale, math, .float16, s);
        defer {
            _ = mlx.mlx_array_free(pair.a);
            _ = mlx.mlx_array_free(pair.b);
        }
        var l = bare;
        l.lora = &pair;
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
    const pair = try text_lora.build(a_raw, b_raw, bare.signs, 1024, scale, .act, .float16, s);
    defer {
        _ = mlx.mlx_array_free(pair.a);
        _ = mlx.mlx_array_free(pair.b);
    }
    var l = bare;
    l.lora = &pair;
    var one_rows: [rows]Array = undefined;
    for (&one_rows, 0..) |*o, i| {
        reg.dropMemo();
        o.* = try l.forward(&g, try g.slice(x, &.{ 0, @intCast(i), 0 }, &.{ 1, @intCast(i + 1), @intCast(in) }));
    }
    reg.dropMemo();
    try ops.expectBitEqual(try l.forwardRows(&g, x), try g.concat(&one_rows, 1));
}
