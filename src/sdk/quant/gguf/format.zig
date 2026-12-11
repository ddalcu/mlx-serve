//! The GGUF quant format: a GGUF file's tensors as stored, raw ggml blocks in a uint8 weight beside a `scales`
//! sentinel naming the block type (`kernels.Info`), multiplied by our own Metal kernels (`kernels.zig`). The file's
//! rebuilt config carries `quantization.mode: gguf`; its tensor types were vetted when the file was found servable.

const std = @import("std");
const abi = @import("../../../abi/quant.zig");
const mlx = @import("../../../mlx/ffi.zig");
const block = @import("../block.zig");
const kernels = @import("kernels.zig");
const native = @import("../native.zig");
const params = @import("../params.zig");
const transposeBf16Weight = @import("../../../mlx/array.zig").transposeBf16Weight;

const Str = abi.Str;
const Verdict = abi.Verdict;

fn arr(a: abi.Array) mlx.mlx_array {
    return .{ .ctx = a.ctx };
}
fn wrap(a: mlx.mlx_array) abi.Array {
    return .{ .ctx = a.ctx };
}

fn failed(e: anyerror) Verdict {
    return Verdict.named(.failed, @errorName(e));
}

fn open(_: *abi.LoadCtx) callconv(.c) Verdict {
    return .ok;
}

fn close(_: *abi.LoadCtx) callconv(.c) void {}

fn loadTensor(ctx: *const abi.LoadCtx, name: Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    loadInto(ctx, name.slice(), in_dim, out) catch |e| return failed(e);
    return .ok;
}

/// `<base>.weight` (uint8 [rows, row bytes], or [experts, rows, row bytes] for a bank) and its `<base>.scales`
/// sentinel; `in_dim` must match the weight's own input width. A float tensor of the file (no sentinel: loaded bf16,
/// a router or ISTA's GDN a/b) is a dense weight, transposed as the native formats hand one over; an affine-coded one
/// (bf16 scales and biases) is MLX affine, an MXFP4 one (E8M0 scales) MLX mxfp4.
fn loadInto(ctx: *const abi.LoadCtx, base: []const u8, in_dim: u32, out: *abi.Weight) !void {
    const w = tensor(ctx, base, "weight");
    if (w.ctx == null) return error.MissingWeight;
    const sc = tensor(ctx, base, "scales");
    if (sc.ctx == null) {
        if (mlx.getShape(w).len < 2) return error.NotAProjection;
        out.* = .{ .w = wrap(try transposeBf16Weight(w, .{ .ctx = ctx.stream.ctx })), .layout = @intFromEnum(native.Layout.dense) };
        return;
    }
    // MXFP4 or NVFP4 the loader moved into MLX's layout (E8M0 scales per 32, E4M3 per 16): MLX's kernels read it.
    if (mlx.mlx_array_dtype(sc) == .uint8) {
        const ws = mlx.getShape(w);
        if (in_dim != @as(u32, @intCast(ws[ws.len - 1])) * 8) return error.BadShape;
        const ss = mlx.getShape(sc);
        const nv = in_dim == @as(u32, @intCast(ss[ss.len - 1])) * 16;
        out.* = .{ .bits = 4, .group_size = if (nv) 16 else 32, .layout = @intFromEnum(if (nv) native.Layout.nvfp4 else native.Layout.mxfp4) };
        errdefer release(out);
        out.w = wrap(try share(w));
        out.scales = wrap(try share(sc));
        return;
    }
    // An affine-coded block type the loader moved into MLX's layout (`affine.zig`): the native affine kernels read it.
    if (mlx.mlx_array_dtype(sc) != .bool_) {
        const bi = tensor(ctx, base, "biases");
        // The input width decides the layout: 4-bit g32 and 2-bit g64 (Q2_0) share their shapes.
        const qp = params.affineParamsFromGeometry(w, sc, in_dim) orelse return error.BadShape;
        out.* = .{ .bits = @intCast(qp.bits), .group_size = qp.group_size, .layout = @intFromEnum(native.Layout.affine) };
        errdefer release(out);
        out.w = wrap(try share(w));
        out.scales = wrap(try share(sc));
        out.biases = wrap(try share(bi));
        return;
    }
    const info = kernels.infoOf(w, sc) orelse return error.NotAGgufWeight;
    const ws = mlx.getShape(w);
    const in = @as(usize, @intCast(ws[ws.len - 1])) / info.ty.blockBytes() * info.ty.blockElems();
    if (in_dim != 0 and in_dim != in) return error.BadShape;
    out.* = .{};
    errdefer release(out);
    out.w = wrap(try share(w));
    out.scales = wrap(try share(sc));
    out.layout = @intCast(@backingInt(info.ty));
}

fn tensor(ctx: *const abi.LoadCtx, base: []const u8, leaf: []const u8) mlx.mlx_array {
    var nb: [320]u8 = undefined;
    const name = std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf }) catch return .{};
    return arr(ctx.source.tensor(name));
}

fn share(a: mlx.mlx_array) !mlx.mlx_array {
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_set(&h, a));
    return h;
}

fn release(w: *abi.Weight) callconv(.c) void {
    for ([_]abi.Array{ w.w, w.scales, w.biases, w.side }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(arr(a));
    };
    w.* = .{};
}

fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const info = kernels.infoOf(arr(w.w), arr(w.scales)) orelse return Verdict.refuse(.failed, "gguf: not a GGUF weight");
    out.* = wrap(kernels.linear(info, arr(x), arr(w.w), .{ .ctx = s.ctx }) catch |e| return failed(e));
    return .ok;
}

/// Each kernel arm is picked by the row count; `sorted` reaches the materialized bank's gather_mm.
fn moe(bank: *const abi.Weight, x: abi.Array, lhs: abi.Array, rhs: abi.Array, sorted: bool, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const info = kernels.infoOf(arr(bank.w), arr(bank.scales)) orelse return Verdict.refuse(.failed, "gguf: not a GGUF bank");
    out.* = wrap(kernels.gatherLinear(info, arr(x), arr(bank.w), arr(lhs), arr(rhs), sorted, .{ .ctx = s.ctx }) catch |e| return failed(e));
    return .ok;
}

/// Tensors load as stored.
fn bill(_: Str, _: Str, stored: u64) callconv(.c) u64 {
    return stored;
}

fn builtin() block.Builtin {
    for (block.builtins) |b| if (std.mem.eql(u8, b.name, "gguf")) return b;
    unreachable;
}

pub const table: abi.QuantTable = .{
    .name = Str.of("gguf"),
    .claims = builtin().claims,
    .validate = builtin().validate,
    .bill = &bill,
    .open = &open,
    .close = &close,
    .load_tensor = &loadTensor,
    .load_bank = &loadTensor,
    .release = &release,
    .matmul = &matmul,
    .moe = &moe,
};

// ── tests ──

const testing = std.testing;
const ops = @import("../../../mlx/ops.zig");
const quants = @import("quants.zig");
const resident = @import("../../weights/resident.zig");
const parity = @import("../../testing/parity.zig");

/// The ggml fixture's 4 blocks as a [2 rows x 2 blocks] weight in the kernels' layout, and as a bank of 2 experts.
fn putFixture(w: *resident.Weights, comptime ty: quants.GgmlType, s: mlx.mlx_stream) !void {
    const data = @embedFile("fixtures/" ++ @tagName(ty) ++ ".bin");
    const bytes = data[0 .. 4 * ty.blockBytes()];
    const in = 2 * ty.blockElems();
    const rb = kernels.rowBytes(ty, in);
    var rows: [4 * 256]u8 = undefined;
    if (kernels.isSplit(ty, in)) kernels.packRows(ty, in, rows[0 .. 2 * rb], bytes) else @memcpy(rows[0..bytes.len], bytes);
    for ([_][]const c_int{ &.{ 2, @intCast(rb) }, &.{ 2, 1, @intCast(rb) } }, [_][]const u8{ "l", "e" }) |shape, base| {
        var nb: [64]u8 = undefined;
        try w.put(try std.fmt.bufPrint(&nb, "{s}.{s}.weight", .{ base, @tagName(ty) }), mlx.mlx_array_new_data(&rows, shape.ptr, @intCast(shape.len), .uint8));
        try w.put(try std.fmt.bufPrint(&nb, "{s}.{s}.scales", .{ base, @tagName(ty) }), try kernels.sentinel(.{ .ty = ty }, s));
    }
}

// Bar: every block type loads through the table and multiplies bit-equal to the kernels the engine calls directly,
// on the matvec, tile and dequant arms, and through an expert bank at decode and prefill widths.
test "quant gguf: every block type multiplies through the table bit-equal to the direct kernels" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var w = resident.Weights.init(testing.allocator);
    inline for (kernels.all_types) |ty| try putFixture(&w, ty, s);
    const ones: [32]u16 = @splat(0x3f80);
    try w.put("f.weight", mlx.mlx_array_new_data(&ones, &[_]c_int{ 4, 8 }, 2, .bfloat16));
    var r = resident.Resident.adopt(w);
    defer r.deinit();
    const src = r.source();
    var ctx: abi.LoadCtx = .{ .block_json = .of("{\"group_size\":32,\"bits\":4,\"mode\":\"gguf\"}"), .source = &src, .stream = .{ .ctx = s.ctx } };
    try testing.expect(table.open(&ctx).isOk());
    defer table.close(&ctx);
    var prng = std.Random.DefaultPrng.init(0x66);
    inline for (kernels.all_types) |ty| {
        const in: c_int = @intCast(2 * ty.blockElems());
        var lin: abi.Weight = .{};
        try testing.expect(table.load_tensor(&ctx, .of("l." ++ @tagName(ty)), @intCast(in), &lin).isOk());
        defer table.release(&lin);
        try testing.expectEqualStrings("BadShape", table.load_tensor(&ctx, .of("l." ++ @tagName(ty)), @intCast(in + 1), &lin).why.slice());
        const wl = src.tensor("l." ++ @tagName(ty) ++ ".weight");
        for ([_]c_int{ 1, 3, kernels.MATVEC_MAX_ROWS + 3, 32 }) |m| {
            const x = try parity.testRandWeightBf16(prng.random(), &.{ 1, m, in }, s);
            defer _ = mlx.mlx_array_free(x);
            var got: abi.Array = .{};
            try testing.expect(table.matmul(&lin, wrap(x), .{ .ctx = s.ctx }, &got).isOk());
            defer _ = mlx.mlx_array_free(arr(got));
            const want = try kernels.linear(.{ .ty = ty }, x, arr(wl), s);
            defer _ = mlx.mlx_array_free(want);
            try ops.expectBitEqual(arr(got), want);
        }
        var bank: abi.Weight = .{};
        try testing.expect(table.load_bank(&ctx, .of("e." ++ @tagName(ty)), @intCast(in), &bank).isOk());
        defer table.release(&bank);
        const wb = src.tensor("e." ++ @tagName(ty) ++ ".weight");
        for ([_]c_int{ 1, 16 }) |m| {
            const x = try parity.testRandWeightBf16(prng.random(), &.{ m, 1, in }, s);
            defer _ = mlx.mlx_array_free(x);
            const ids = [_]u32{ 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0 };
            const experts = mlx.mlx_array_new_data(&ids, &[_]c_int{m}, 1, .uint32);
            defer _ = mlx.mlx_array_free(experts);
            var got: abi.Array = .{};
            try testing.expect(table.moe(&bank, wrap(x), .{}, wrap(experts), true, .{ .ctx = s.ctx }, &got).isOk());
            defer _ = mlx.mlx_array_free(arr(got));
            const want = try kernels.gatherLinear(.{ .ty = ty }, x, arr(wb), .{ .ctx = null }, experts, true, s);
            defer _ = mlx.mlx_array_free(want);
            try ops.expectBitEqual(arr(got), want);
        }
    }
    var dense: abi.Weight = .{};
    try testing.expectEqualStrings("MissingWeight", table.load_tensor(&ctx, .of("missing"), 0, &dense).why.slice());
    try testing.expect(table.load_tensor(&ctx, .of("f"), 0, &dense).isOk());
    defer table.release(&dense);
    try testing.expect(dense.scales.ctx == null and dense.layout == @intFromEnum(native.Layout.dense));
    try testing.expectEqualSlices(c_int, &.{ 8, 4 }, mlx.getShape(arr(dense.w)));
}
