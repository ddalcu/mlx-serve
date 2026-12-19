//! An embedding pack's dense bf16 projections at load on CUDA: q|k|v and gate|up joined into one buffer each, rows
//! padded to a stride of `in + pad` where MLX takes padded views (docs/CUDA.md: row-stride aliasing).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ld = @import("load.zig");
const embed_gemm_cuda = @import("../../sdk/blocks/linear/embed_gemm_cuda.zig");
const gemm_cuda = @import("../../sdk/blocks/linear/gemm_bf16_cuda.zig");

const quant_abi = @import("../../abi/quant.zig");
const log = @import("../../sdk/util/log.zig");

const Array = mlx.mlx_array;
const Linear = ld.Linear;

/// The joins serve the CUDA encoder path on the GPU it was measured on (`gemm_bf16_cuda.deviceOk`, GB10); Metal and
/// other GPUs keep their separate projections.
pub fn joinEnabled(s: mlx.mlx_stream) bool {
    return gemm_cuda.deviceOk(s);
}

/// Pad elements per weight row: 64 where MLX takes padded views, else 0. Probes MLX on the first call.
pub fn rowPad(s: mlx.mlx_stream) c_int {
    _ = embed_gemm_cuda.mlxTakesPaddedViews(s);
    return embed_gemm_cuda.rowPad();
}

/// The bf16 bytes `pad` columns add to rows of the given widths (a join's `widths`, zero past its parts).
pub fn padBytes(widths: []const c_int, pad: c_int) u64 {
    var rows: u64 = 0;
    for (widths) |w| rows += @intCast(w);
    return rows * @as(u64, @intCast(pad)) * 2;
}

/// Every part is a dense bf16 projection (`w` the pre-transposed `[in, out]` view, no scales).
pub fn eligible(parts: []const *const Linear) bool {
    if (parts.len == 0) return false;
    for (parts) |p| {
        if (p.w.ctx == null or p.s.ctx != null or p.bias.ctx != null) return false;
        if (mlx.getShape(p.w).len != 2) return false;
        if (mlx.mlx_array_dtype(p.w) != .bfloat16) return false;
    }
    return true;
}

/// A bf16 scalar 1 (a new reference): `x * 1` copies x exactly into a fresh buffer.
pub fn bf16One(s: mlx.mlx_stream) !Array {
    const f = mlx.mlx_array_new_float(1.0);
    defer free(f);
    var one = mlx.mlx_array_new();
    errdefer free(one);
    try mlx.check(mlx.mlx_astype(&one, f, .bfloat16, s));
    return one;
}

fn free(a: Array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// Rows `r0..r1` of the padded `[rows, in + pad]` buffer without the pad: the slice `[r0:r1, :in]`.
fn rowsOf(buf: Array, r0: c_int, r1: c_int, in: c_int, s: mlx.mlx_stream) !Array {
    var rows = mlx.mlx_array_new();
    errdefer free(rows);
    const lo = [_]c_int{ r0, 0 };
    const hi = [_]c_int{ r1, in };
    const st = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&rows, buf, &lo, 2, &hi, 2, &st, 2, s));
    return rows;
}

/// `[in, cols]` view of rows `r0..r1` of the padded `[rows, in + pad]` buffer: `rowsOf`, transposed.
fn view(buf: Array, r0: c_int, r1: c_int, in: c_int, s: mlx.mlx_stream) !Array {
    const rows = try rowsOf(buf, r0, r1, in, s);
    defer free(rows);
    var t = mlx.mlx_array_new();
    errdefer free(t);
    try mlx.check(mlx.mlx_transpose(&t, rows, s));
    return t;
}

/// The source tensor `<name>.weight` each part was read from, borrowed; empty where the source has none.
pub fn sourceOf(src: *const quant_abi.Source, names: []const []const u8, out: []Array) void {
    for (names, out) |n, *o| {
        var nb: [320]u8 = undefined;
        const full = std.fmt.bufPrint(&nb, "{s}.weight", .{n}) catch {
            o.* = .{ .ctx = null };
            continue;
        };
        o.* = .{ .ctx = src.tensor(full).ctx };
    }
}

/// After a join: each part's source tensor (`[out_i, in]`, the same values) becomes a row view of `buf`, or is
/// released where no view holds the part alone (interleaved), so the load holds one copy of the joined weights.
fn releaseSources(src: *const quant_abi.Source, held: []const Array, widths: []const c_int, buf: Array, in: c_int, interleave: bool, s: mlx.mlx_stream) !void {
    var r0: c_int = 0;
    for (held, widths) |h, w| {
        defer r0 += w;
        if (h.ctx == null) continue;
        if (interleave) {
            if (!src.releaseTensor(.{ .ctx = h.ctx }))
                log.warn("[qwen3] a joined source tensor stays resident beside its join (the source keeps it)\n", .{});
            continue;
        }
        const rows = try rowsOf(buf, r0, r0 + w, in, s);
        const fits = mlx.mlx_array_dtype(rows) == mlx.mlx_array_dtype(h) and std.mem.eql(c_int, mlx.getShape(rows), mlx.getShape(h));
        if (!(fits and src.replaceTensor(.{ .ctx = h.ctx }, .{ .ctx = rows.ctx }))) {
            free(rows);
            log.warn("[qwen3] a joined source tensor stays resident beside its join (shape or source declined)\n", .{});
        }
    }
}

/// The parts' rows (out-features) stacked in ONE buffer `[Σ out, in + pad]` (pad columns zero), evaluated. Each
/// part's `w` becomes its own `[in, out_i]` view of that buffer (its old handle freed); the returned Linear's `w`
/// is the whole `[in, Σ out]` view (caller owns both it and `cuda_rows`, its backing buffer). `widths` gets each part's out-features.
/// `interleave` (two parts of equal width, a multiple of 128): rows in blocks of 8, part 0's then part 1's
/// (`gemm_bf16_cuda.interleaveGateUp`); the parts' own `w` then become empty, since no view holds a part alone.
/// `held` (`sourceOf`, one per part): the source tensors the join takes over (`releaseSources`).
pub fn join(parts: []const *Linear, pad: c_int, widths: *[4]c_int, interleave: bool, src: *const quant_abi.Source, held: []const Array, s: mlx.mlx_stream) !Linear {
    std.debug.assert(held.len == parts.len);
    std.debug.assert(parts.len >= 1 and parts.len <= 4);
    const in = mlx.getShape(parts[0].w)[0];
    for (parts) |p| if (mlx.getShape(p.w)[0] != in) return error.JoinWidthsDiffer;
    var rows: [4]Array = undefined;
    var n: usize = 0;
    defer for (rows[0..n]) |a| free(a);
    for (parts, 0..) |p, i| {
        rows[i] = mlx.mlx_array_new();
        n += 1;
        try mlx.check(mlx.mlx_transpose(&rows[i], p.w, s)); // [out_i, in]
        widths[i] = mlx.getShape(p.w)[1];
    }
    var cat = mlx.mlx_array_new();
    defer free(cat);
    if (interleave) {
        if (parts.len != 2 or widths[0] != widths[1]) return error.BadGateUpShape;
        const il = try gemm_cuda.interleaveGateUp(rows[0], rows[1], s);
        defer free(il);
        try mlx.check(mlx.mlx_array_set(&cat, il));
    } else if (parts.len == 1) {
        try mlx.check(mlx.mlx_array_set(&cat, rows[0]));
    } else {
        const vec = mlx.mlx_vector_array_new_data(&rows, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
    }
    var padded = mlx.mlx_array_new();
    defer free(padded);
    if (pad > 0) {
        const zero = mlx.mlx_array_new_float(0.0);
        defer free(zero);
        const axes = [_]c_int{1};
        const low = [_]c_int{0};
        const high = [_]c_int{pad};
        try mlx.check(mlx.mlx_pad(&padded, cat, &axes, 1, &low, 1, &high, 1, zero, "constant", s));
    } else try mlx.check(mlx.mlx_array_set(&padded, cat));
    var buf = mlx.mlx_array_new();
    errdefer free(buf);
    try mlx.check(mlx.mlx_contiguous(&buf, padded, false, s));
    try mlx.check(mlx.mlx_array_eval(buf));
    try releaseSources(src, held, widths[0..parts.len], buf, in, interleave, s);

    var total: c_int = 0;
    for (widths[0..parts.len]) |w| total += w;
    // The views are evaluated (no copy: views of an evaluated buffer), so their strides are real (`gemm_bf16_cuda`).
    const whole = try view(buf, 0, total, in, s);
    errdefer free(whole);
    try mlx.check(mlx.mlx_array_eval(whole));
    var r0: c_int = 0;
    for (parts, 0..) |p, i| {
        const v: Array = if (interleave) .{ .ctx = null } else try view(buf, r0, r0 + widths[i], in, s);
        if (v.ctx != null) mlx.check(mlx.mlx_array_eval(v)) catch |e| {
            free(v);
            return e;
        };
        free(p.w);
        p.w = v;
        r0 += widths[i];
    }
    return .{ .w = whole, .cuda_rows = buf, .bits = parts[0].bits, .group_size = parts[0].group_size, .mode = parts[0].mode };
}

const testing = std.testing;
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const Resident = @import("../../sdk/weights/resident.zig").Resident;

fn testWeight(w: *Weights, name: []const u8, rows: c_int, cols: c_int, seed: u64, s: mlx.mlx_stream) !Array {
    var key = mlx.mlx_array_new();
    defer free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var r = mlx.mlx_array_new();
    defer free(r);
    try mlx.check(mlx.mlx_random_normal(&r, &[_]c_int{ rows, cols }, 2, .float32, 0, 1, key, s));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&x, r, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(x));
    try w.put(name, x);
    return x;
}

test "qwen3 padded: a join leaves the source one copy of the joined weights, plain and interleaved" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    inline for (.{ false, true }) |il| {
        var w = Weights.init(testing.allocator);
        const a = try testWeight(&w, "a.weight", 256, 512, 1, s);
        const b = try testWeight(&w, "b.weight", 256, 512, 2, s);
        var r = Resident.adopt(w);
        defer r.deinit();
        const src = r.source();
        var parts: [2]Linear = undefined;
        for (&parts, [_]Array{ a, b }) |*p, t| {
            p.* = .{ .w = mlx.mlx_array_new() };
            try mlx.check(mlx.mlx_transpose(&p.w, t, s));
        }
        var held: [2]Array = undefined;
        sourceOf(&src, &.{ "a", "b" }, &held);
        const weight_bytes = (mlx.mlx_array_size(a) + mlx.mlx_array_size(b)) * @sizeOf(u16);
        var widths: [4]c_int = @splat(0);
        const whole = try join(&.{ &parts[0], &parts[1] }, 64, &widths, il, &src, &held, s);
        defer free(whole.w);
        defer free(whole.cuda_rows);
        defer for (parts) |p| free(p.w);
        try testing.expectEqualSlices(c_int, &.{ 512, 576 }, mlx.getShape(whole.cuda_rows));
        // MLX can reuse a larger cached allocation. Check the buffer and every view that must share it.
        const bytes = mlx.mlx_array_size(whole.cuda_rows) * mlx.mlx_array_itemsize(whole.cuda_rows);
        try testing.expectEqual(@as(u64, 64 << 10), padBytes(&widths, 64));
        try testing.expectEqual(weight_bytes + padBytes(&widths, 64), bytes);
        const base = mlx.mlx_array_data_bfloat16(whole.cuda_rows) orelse return error.NoData;
        const st = mlx.arrayStridesIfAvailable(whole.w) orelse return error.TestLazyView;
        try testing.expectEqual(@as(usize, 512 + 64), st[1]);
        try testing.expectEqual(base, mlx.mlx_array_data_bfloat16(whole.w));
        for ([_][]const u8{ "a.weight", "b.weight" }, parts, 0..) |name, part, i| {
            const rows: Array = .{ .ctx = src.tensor(name).ctx };
            if (il) {
                try testing.expect(rows.ctx == null and part.w.ctx == null);
                continue;
            }
            try testing.expect(rows.ctx != null and part.w.ctx != null);
            try testing.expectEqualSlices(c_int, &.{ 256, 512 }, mlx.getShape(rows));
            try mlx.check(mlx.mlx_array_eval(rows));
            const start = base + i * 256 * st[1];
            try testing.expectEqual(start, mlx.mlx_array_data_bfloat16(rows));
            try testing.expectEqual(start, mlx.mlx_array_data_bfloat16(part.w));
        }
    }
}
