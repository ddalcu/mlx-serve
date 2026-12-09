//! The probe's own test executable reaches the server's facilities through the process's `Host` table, as its dylib
//! does in a served load (`zig build gpu-test -Dmlx-lib=<dir>`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const testing = std.testing;

test "outside probe: a plugin's own test process makes an event, allocates and reaches row_qmv through Host" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try kit.host.Host.process();
    const g = h.gpu();
    var word: i64 align(8) = 0;
    var ev: kit.abi.host.Event = .{};
    try testing.expect(g.event_host(g.ctx, &word, std.time.ns_per_s, &ev).isOk());
    g.event_set(g.ctx, ev, 3);
    try testing.expectEqual(@as(u64, 3), g.event_value(g.ctx, ev.id));

    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    const shape = [_]i32{ 4, 256 };
    try testing.expect(g.alloc_uninit(g.ctx, &shape, shape.len, @intFromEnum(mlx.mlx_dtype.uint8), @ptrCast(&a)).isOk());
    try testing.expectEqual(@as(usize, 1024), mlx.mlx_array_size(a));

    // The kernel takes bf16 rows only: the refusal comes back from the server's shim as a verdict.
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, 256 }, 2, .float32, s));
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    const row_qmv = h.rowQmv() orelse return error.NoRowQmv;
    const v = row_qmv(g.ctx, .{ .ctx = x.ctx }, .{ .ctx = a.ctx }, .{ .ctx = a.ctx }, .{}, 64, 8, .of("mxfp8"), .{ .ctx = s.ctx }, @ptrCast(&out));
    try testing.expectEqual(kit.abi.common.Verdict.Code.failed, v.code);
}
