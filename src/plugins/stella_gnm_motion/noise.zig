//! MLX's `random.normal` on the CPU, value for value, so the noise a chunk draws is the reference's on any thread.

const std = @import("std");

/// `mx.random.normal([out.len], key=mx.random.split(mx.random.key(seed))[1])`.
pub fn normal(seed: u64, out: []f32) void {
    const root = [2]u32{ @intCast(seed >> 32), @truncate(seed) };
    const key = [2]u32{ hash(root, 0, 2)[1], hash(root, 1, 3)[1] };
    const half = out.len / 2;
    const odd = out.len % 2;
    for (0..half) |i| {
        const two = hash(key, @intCast(i), @intCast(half + odd + i));
        out[i] = gauss(two[0]);
        out[half + odd + i] = gauss(two[1]);
    }
    if (odd == 1) out[half] = gauss(hash(key, @intCast(half), 0)[0]);
}

/// Threefry-2x32, 20 rounds.
fn hash(key: [2]u32, a: u32, b: u32) [2]u32 {
    const ks = [3]u32{ key[0], key[1], key[0] ^ key[1] ^ 0x1BD11BDA };
    var x = a +% ks[0];
    var y = b +% ks[1];
    inline for (0..5) |i| {
        inline for (([2][4]u5{ .{ 13, 15, 26, 6 }, .{ 17, 29, 16, 24 } })[i % 2]) |r| {
            x +%= y;
            y = std.math.rotl(u32, y, r) ^ x;
        }
        x +%= ks[(i + 1) % 3];
        y +%= ks[(i + 2) % 3] +% @as(u32, i + 1);
    }
    return .{ x, y };
}

/// A uniform word as a normal value: MLX's uniform over (-1, 1), then its inverse error function.
fn gauss(word: u32) f32 {
    const unit = @min(@as(f32, @floatFromInt(word)) / 4294967296.0, 1 - 0x1p-24);
    const a = 2 * unit - (1 - 0x1p-24);
    const t = @log(@mulAdd(f32, a, -a, 1));
    const p: []const f32 = if (@abs(t) > 6.125)
        &.{ 3.03697567e-10, 2.93243101e-8, 1.22150334e-6, 2.84108955e-5, 3.93552968e-4, 3.02698812e-3, 4.83185798e-3, -2.64646143e-1, 8.40016484e-1 }
    else
        &.{ 5.43877832e-9, 1.43285448e-7, 1.22774793e-6, 1.12963626e-7, -5.61530760e-5, -1.47697632e-4, 2.31468678e-3, 1.15392581e-2, -2.32015476e-1, 8.86226892e-1 };
    var v = p[0];
    for (p[1..]) |c| v = @mulAdd(f32, v, t, c);
    return std.math.sqrt2 * (a * v);
}

test "stella noise: MLX's normal, at even and odd lengths" {
    const mlx = @import("../../mlx/ffi.zig");
    const ops = @import("../../mlx/ops.zig");
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    for ([_]usize{ 1, 7, 24 * 129 }) |n| for ([_]u64{ 21, 0x9e3779b97f4a7c15 }) |seed| {
        const key = try g.call(mlx.mlx_random_key, .{seed});
        const want = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{@intCast(n)}, @as(usize, 1), ops.Dtype.float32, @as(f32, 0), @as(f32, 1), (try g.splitKey(key))[1] });
        try ops.eval(want);
        var got: [24 * 129]f32 = undefined;
        normal(seed, got[0..n]);
        for ((mlx.mlx_array_data_float32(want) orelse return error.MlxFailure)[0..n], got[0..n]) |w, v| try std.testing.expectApproxEqAbs(w, v, 2e-6);
    };
}
