const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");

/// MLX Python retains the first key after each split and draws with the second.
/// Replaying the zero-based draw avoids allocating unused video or audio noise.
pub fn normal(shape: []const c_int, seed: u64, draw: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(state);
    try mlx.check(mlx.mlx_random_key(&state, seed));
    for (0..draw + 1) |i| {
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_split(&next, &key, state, s));
        if (i == draw) {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_random_normal(&out, shape.ptr, shape.len, .float32, 0, 1, key, s));
            return out;
        }
        std.mem.swap(mlx.mlx_array, &state, &next);
    }
    unreachable;
}

test "minimax_h3 staged draws are distinct and replay independently of caller order" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const a = try normal(&.{16}, 42, 1, s);
    defer _ = mlx.mlx_array_free(a);
    const b = try normal(&.{16}, 42, 0, s);
    defer _ = mlx.mlx_array_free(b);
    const c = try normal(&.{16}, 42, 1, s);
    defer _ = mlx.mlx_array_free(c);
    for ([_]mlx.mlx_array{ a, b, c }) |x| try mlx.check(mlx.mlx_array_eval(x));
    const first = (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..16];
    try std.testing.expect(!std.mem.eql(f32, first, (mlx.mlx_array_data_float32(b) orelse return error.NoData)[0..16]));
    try std.testing.expectEqualSlices(f32, first, (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..16]);
}
