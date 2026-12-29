//! A resident encoder-only chunk can queue its compressor behind the last layer on the same stream.

const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const A = mlx.mlx_array;
const width = 256;

fn supported(ly: *const d.Layer) bool {
    if (ly.ratio != 1 or ly.comp == null or ly.idx == null or ly.idx.?.wk == null) return false;
    const kv = &ly.comp.?.wkv;
    const wk = &ly.idx.?.wk.?;
    return kv.ext == null and kv.s.ctx == null and mlx.mlx_array_dtype(kv.w) == .bfloat16 and
        wk.ext == null and wk.s.ctx == null and mlx.mlx_array_dtype(wk.w) == .bfloat16 and
        std.mem.eql(c_int, mlx.getShape(kv.w), &.{ 512, 5120 }) and std.mem.eql(c_int, mlx.getShape(wk.w), &.{ 128, 512 });
}

pub fn fits(m: *const d.Dsv41Model, st: *const d.State, sp: *const d.Spans, li: usize) bool {
    if (sp.p0 != 0 or sp.L != 8192 or sp.span != width or m.act != .bfloat16 or !mlx.streamIsGpu(m.s)) return false;
    if (m.streamed != null or m.tp != null or m.pair != null or m.trace != null or m.stream_tap != null or
        m.ablation != null or st.verify != null) return false;
    if (st.snap_at) |at| if (at <= sp.L) return false;
    const dev = device.device();
    return dev.nax and dev.gen == 17 and dev.dies == 2 and device.tf32Matmul() and supported(&m.layers[li]);
}

pub fn compress(sc: *d.Scope, m: *d.Dsv41Model, st: *d.State, li: usize, xs: []const A, pres: []const A) !void {
    const ly = &m.layers[li];
    // hcNorm collapses with the previous mix. Only its discarded split reads the new mix logits.
    const z = try sc.zeros(&.{ width, mlx.getShape(ly.hc_attn.fn_w)[0] }, .float32);
    const eps = try d.hcEps(sc, m);
    var hs: [4]A = undefined;
    std.debug.assert(xs.len % hs.len == 0);
    for (xs, pres, 0..) |x, pre, k| {
        const sx = if (li > 0) try d.glp.steerFold(sc, m, li - 1, x) else x;
        hs[k % hs.len] = (try d.hcNorm(sc, m, z, sx, pre, ly.attn_norm, eps)).h;
        if ((k + 1) % hs.len == 0)
            try d.compress(sc, m, st, li, &ly.comp.?, try sc.concat(&hs, 0), (k + 1 - hs.len) * width);
    }
}

test "dsv41 CED compression preserves both caches across four-span groups" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dev = device.device();
    if (!dev.nax or dev.gen != 17 or dev.dies != 2 or !device.tf32Matmul()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const fx = try @import("../decode/fixture.zig").Fixture.init(a, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(20);
    try std.testing.expect(supported(ly));
    {
        const pair = fx.m.pair;
        fx.m.pair = null;
        defer fx.m.pair = pair;
        const sp: d.Spans = .{ .xs = &.{}, .pres = &.{}, .topks = &.{}, .cands = &.{}, .mh = &.{}, .span = width, .L = 8192, .p0 = 0, .eng_ids = &.{}, .ncols = 0 };
        defer fx.state().snap_at = null;
        fx.state().snap_at = 8787;
        try std.testing.expect(fits(fx.m, fx.state(), &sp, 20));
        fx.state().snap_at = sp.L;
        try std.testing.expect(!fits(fx.m, fx.state(), &sp, 20));
    }
    var got = try d.initState(fx.m, a);
    defer got.deinit();
    var sc = d.Scope.init(a, fx.m.s);
    defer sc.deinit();
    var xs: [8]A = undefined;
    var pres: [8]A = undefined;
    for (&xs, &pres, 0..) |*x, *pre, k| {
        x.* = try sc.keep(try fx.stream(width));
        pre.* = try sc.keep(try fx.cpre(width));
        const pa = try d.hcPreNormWide(&sc, fx.m, x.*, pre.*, &ly.hc_attn, ly.attn_norm);
        try d.compress(&sc, fx.m, fx.state(), 20, &ly.comp.?, pa.h, k * width);
    }
    try compress(&sc, fx.m, &got, 20, &xs, &pres);
    inline for (.{ "comp", "idx_k" }) |field| {
        const ref = @field(fx.state().layers[20], field).?;
        const result = @field(got.layers[20], field).?;
        try std.testing.expectEqual(xs.len * width, result.used);
        const n = result.used * result.width;
        try d.evalAll(&.{ ref.array(), result.array() });
        try std.testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(ref.array()).?[0..n], mlx.mlx_array_data_bfloat16(result.array()).?[0..n]);
    }
}
