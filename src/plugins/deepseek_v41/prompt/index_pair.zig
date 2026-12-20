//! Two adjacent spans share their index projections. RoPE, causal scores and picks stay per span.

const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const A = mlx.mlx_array;

pub fn fits(iw: *const d.Idx, width: usize, rows: usize) bool {
    const q = &iw.wq_b;
    const w = &iw.weights_proj;
    return width == 256 and (rows == 8192 or rows == 3328) and q.ext == null and q.s.ctx != null and
        q.qp.mode == .mxfp8 and q.qp.bits == 8 and q.qp.group_size == 32 and
        w.ext == null and w.s.ctx == null and mlx.mlx_array_dtype(w.w) == .bfloat16 and
        std.mem.eql(c_int, mlx.getShape(w.w), &.{ 32, 5120 }) and
        std.mem.eql(c_int, mlx.getShape(q.w), &.{ 4096, 320 });
}

pub const Pair = struct {
    w: A,
    q: A,

    /// Called in span order from row zero. Only the two linear maps see 512 rows.
    pub fn span(pair: *Pair, sc: *d.Scope, iw: *const d.Idx, x: A, qr: A, lo: usize) !Pair {
        const off = lo % 512;
        if (off == 0) {
            const end = @min(lo + 512, @as(usize, @intCast(mlx.getShape(x)[0])));
            pair.w = try iw.weights_proj.apply(sc, try sc.slice(x, 0, lo, end));
            pair.q = try iw.wq_b.apply(sc, try sc.slice(qr, 0, lo, end));
            if (end - lo == 256) return pair.*;
        }
        return .{ .w = try sc.slice(pair.w, 0, off, off + 256), .q = try sc.slice(pair.q, 0, off, off + 256) };
    }
};

test "dsv41 index pairs preserve both projections for each causal span" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dev = @import("../../../mlx/device.zig").device();
    if (!dev.nax or dev.gen != 17 or dev.dies != 2) return error.SkipZigTest;
    const a = std.testing.allocator;
    const fx = try @import("../decode/fixture.zig").Fixture.init(a, .{ .lo = 2, .hi = 3, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const iw = &fx.layer(2).idx.?;
    try std.testing.expect(fits(iw, 256, 8192));
    try std.testing.expect(fits(iw, 256, 3328));
    try std.testing.expect(!fits(iw, 256, 3327));
    try std.testing.expect(!fits(iw, 256, 8191));
    try std.testing.expect(!fits(iw, 512, 8192));
    var sc = d.Scope.init(a, fx.m.s);
    defer sc.deinit();
    const x = try sc.keep(try fx.normal(&.{ 3328, 5120 }, .bfloat16, 0, 1));
    const qr = try sc.keep(try fx.normal(&.{ 3328, 1280 }, .bfloat16, 0, 1));
    var pair: Pair = undefined;
    for (0..13) |k| {
        const lo = 256 * k;
        const got = try pair.span(&sc, iw, x, qr, lo);
        const w = try iw.weights_proj.apply(&sc, try sc.slice(x, 0, lo, lo + 256));
        const q = try iw.wq_b.apply(&sc, try sc.slice(qr, 0, lo, lo + 256));
        for ([_]A{ w, q }, [_]A{ got.w, got.q }) |ref, val| {
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, ref, val, false, sc.s));
            try mlx.check(mlx.mlx_array_eval(eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            try std.testing.expect(same);
        }
    }
}
