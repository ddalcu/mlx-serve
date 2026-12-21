//! BF16 projections with MLX rounding at the SwiGLU boundary.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const cuda = @import("../cuda_launch.zig");
const embed_device = @import("../embed_device.zig");
const Array = ops.Array;
const Graph = ops.Graph;
const HEADER = kernelSource("kernels/linear/gemm_bf16_cuda_header.cu");

// Eight warps cover 64x64 fragments. Both tile orientations stage four K=32 panels.
const shared_bytes = 4 * (256 + 128) * 32 * 2;
const Tile = struct {
    bm: c_int = 256,
    bn: c_int = 128,
    raster: c_int = 1,

    fn grid(t: Tile, rows: c_int, n: c_int) ?[3]c_int {
        const tiles = @divFloor(@as(i64, rows) + t.bm - 1, t.bm) * @divExact(n, t.bn);
        if (tiles > std.math.maxInt(c_int) / threads) return null;
        return .{ @intCast(tiles * threads), 1, 1 };
    }

    fn args(t: Tile, n: c_int, k: c_int) [9]cuda.Arg {
        return .{
            .{ "N_", n },                         .{ "K_", k },                         .{ "BM_", t.bm },  .{ "BN_", t.bn },
            .{ "WARPS_M_", @divExact(t.bm, 64) }, .{ "WARPS_N_", @divExact(t.bn, 64) }, .{ "STAGES_", 4 }, .{ "GROUP_N_", @divExact(2048, t.bm) },
            .{ "RASTER_", t.raster },
        };
    }
};

/// Fewer rows leave most SMs idle.
pub const MIN_ROWS = 1024;

pub const threads = 256;
pub const kernel = cuda.Kernel{
    .name = "msv_gemm_bf16_tn_swiglu",
    .inputs = &.{ "x", "w", "sigtab" },
    .outputs = &.{"y"},
    .body = kernelSource("kernels/linear/gemm_bf16_cuda_swiglu.cu"),
    .header = HEADER,
    .contiguous = false,
    .shared_bytes = shared_bytes,
};

/// Only evaluated [K, 2F] weights have reliable strides. An offset is handled on device.
fn tight(w: Array) bool {
    const sh = ops.shape(w);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @rem(sh[0], 32) != 0 or @rem(sh[1], 256) != 0) return false;
    const st = mlx.arrayStridesIfAvailable(w) orelse return false;
    return st[0] == 1 and st[1] == sh[0];
}

/// The joined weight alternates eight gate and eight up columns.
pub fn swiglu(g: *Graph, x: Array, w: Array) !?Array {
    if (!embed_device.enabled(g.s)) return null;
    if (ops.dtype(x) != .bfloat16 or ops.dtype(w) != .bfloat16 or !tight(w)) return null;
    const sh = ops.shape(x);
    if (sh.len < 2 or sh.len > 4) return null;
    const k = sh[sh.len - 1];
    if (k != ops.shape(w)[0]) return null;
    const n = ops.shape(w)[1];
    const m = mlx.mlx_array_size(x) / @as(usize, @intCast(k));
    if (m < MIN_ROWS or m > std.math.maxInt(c_int) - 255) return null;
    const rows: c_int = @intCast(m);
    var shape: [4]c_int = undefined;
    @memcpy(shape[0..sh.len], sh);
    shape[sh.len - 1] = @divExact(n, 2);
    // Keep a narrow weight panel in cache, or reuse activations on wide projections.
    // Halve the row tile when rounding up to 256 would waste more than 2%.
    const extra = @divFloor(rows + 255, 256) * 256 - rows;
    const tile: Tile = if (k > 4096 or n < 6144) .{ .raster = 0 } else if (extra * 50 > rows) .{ .bm = 128, .bn = 256 } else .{};
    const grid = tile.grid(rows, n) orelse return null;
    const table = try @import("../mlp/fused_activations.zig").sigmoidTableFor(g.s, .bfloat16);
    const out = try cuda.launchGraph(g, kernel, .{
        try g.reshape(x, &.{ rows, k }), try g.transpose(w, &.{ 1, 0 }), table,
    }, .{.{ .shape = shape[0..sh.len], .dtype = .bfloat16 }}, grid, .{ threads, 1, 1 }, &tile.args(n, k), "[embed] fused SwiGLU projection engaged: rows={d} N={d} K={d}\n", .{ rows, n, k });
    return out[0];
}

/// Alternate eight gate and eight up rows so each MMA lane owns both operands.
pub fn interleaveGateUp(g: *ops.Graph, gate: ops.Array, up: ops.Array) !ops.Array {
    const sh = ops.shape(gate);
    if (sh.len != 2 or !std.mem.eql(c_int, sh, ops.shape(up)) or @rem(sh[0], 128) != 0) return error.BadGateUpShape;
    const blocks = [_]c_int{ @divExact(sh[0], 8), 8, sh[1] };
    const cat = try g.concat(&.{ try g.reshape(gate, &blocks), try g.reshape(up, &blocks) }, 1);
    return g.reshape(cat, &.{ sh[0] * 2, sh[1] });
}

test "gemm_bf16_cuda: only evaluated transposes of tight rows qualify" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const buf = try g.zeros(&.{ 256, 256 }, .bfloat16);
    const w = try g.transpose(buf, &.{ 1, 0 });
    try std.testing.expect(!tight(w));
    try ops.eval(w);
    try std.testing.expect(tight(w) and !tight(buf));
    const stepped = try g.call(mlx.mlx_slice, .{ w, &[_]c_int{ 0, 0 }, @as(usize, 2), &[_]c_int{ 256, 256 }, @as(usize, 2), &[_]c_int{ 2, 1 }, @as(usize, 2) });
    try ops.eval(stepped);
    try std.testing.expect(!tight(stepped));
}

const randn = @import("../dit/testkit.zig").randn;
const bf16BitEqual = @import("../../testing/parity.zig").bf16BitEqual;

test "gemm_bf16_cuda: SwiGLU equals two MLX matmuls, sigmoid and both multiplies" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    if (!embed_device.enabled(s)) return error.SkipZigTest;
    for ([_][2]c_int{ .{ 128, 256 }, .{ 1024, 3072 }, .{ 4096, 12288 } }) |dims| {
        const k, const f = dims;
        var weights = Graph.init(std.testing.allocator, s);
        defer weights.deinit();
        const gate = try randn(&weights, &.{ f, k }, 31, .bfloat16, 0.02);
        const up = try randn(&weights, &.{ f, k }, 32, .bfloat16, 0.02);
        const gu = try interleaveGateUp(&weights, gate, up);
        const w = try weights.transpose(gu, &.{ 1, 0 });
        try ops.eval(w);
        for ([_][2]c_int{ .{ 3, 341 }, .{ 4, 256 }, .{ 5, 205 }, .{ 16, 232 }, .{ 64, 232 } }) |batch| {
            var g = weights.scope();
            defer g.deinit();
            const rows = batch[0] * batch[1];
            const x = try randn(&g, &.{ batch[0], batch[1], k }, 33, .bfloat16, 1);
            if (rows < MIN_ROWS) {
                try std.testing.expect(try swiglu(&g, x, w) == null);
                continue;
            }
            const a = try g.matmul(x, try g.transpose(gate, &.{ 1, 0 }));
            const b = try g.matmul(x, try g.transpose(up, &.{ 1, 0 }));
            const want = try g.mul(try g.mul(a, try g.sigmoid(a)), b);
            const weight = if (rows == MIN_ROWS) blk: {
                const flat = try g.reshape(gu, &.{-1});
                const shift = try g.sliceAxis(try g.padAxis(flat, 0, 1, 0), 0, 1, 2 * f * k + 1);
                const view = try g.transpose(try g.reshape(shift, &.{ 2 * f, k }), &.{ 1, 0 });
                try ops.eval(view);
                break :blk view;
            } else w;
            const got = (try swiglu(&g, x, weight)) orelse return error.GemmDeclined;
            try std.testing.expect(try bf16BitEqual(got, want, s));
        }
    }
}
