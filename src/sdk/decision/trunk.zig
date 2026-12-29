//! What the decision plugins run beside a trunk: the state once then each question from its snapshot
//! (`scoreBranches`), and the few MLX calls their heads make.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const trunk_mod = @import("../bases/trunk.zig");
pub const Trunk = trunk_mod.Trunk;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const none: A = .{ .ctx = null };

/// The state runs once; each branch then runs from a restored snapshot of the state's caches (KV, conv/SSM
/// entries and position), so no branch sees another. `media`: rows for the state's placeholder ids, or none. `emit(ctx, i, h)` gets branch i's final-norm hidden
/// `[1, L, H]`, evaluated; the helper frees it once `emit` returns.
pub fn scoreBranches(
    a: std.mem.Allocator,
    trunk: *Trunk,
    state_ids: []const u32,
    media: A,
    branches: []const []const u32,
    ctx: anytype,
    comptime emit: fn (@TypeOf(ctx), usize, A) anyerror!void,
) !void {
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const h_state = try forwardIds(trunk, &cache, state_ids, media);
    free(h_state);
    var snap = try cache.snapshot();
    defer snap.deinit();
    for (branches, 0..) |ids, i| {
        try cache.restore(&snap);
        const h = try forwardIds(trunk, &cache, ids, none);
        defer free(h);
        try emit(ctx, i, h);
    }
}

/// The final-norm hidden `[1, L, H]` of `ids` after what `cache` holds, evaluated.
pub fn forwardIds(trunk: *Trunk, cache: *trunk_mod.Cache, ids: []const u32, media: A) !A {
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
    defer free(arr);
    const h = try trunk.forward(cache, arr, .{ .media = media });
    errdefer free(h);
    try mlx.check(mlx.mlx_array_eval(h));
    return h;
}

pub fn free(x: A) void {
    _ = mlx.mlx_array_free(x);
}

pub fn matmul(x: A, w_t: A, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&out, x, w_t, s));
    return out;
}

fn add(x: A, y: A, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&out, x, y, s));
    return out;
}

/// `x @ w^T + b` with `w_t` already stored as `[in, out]`.
pub fn linear(x: A, w_t: A, b: ?A, s: S) !A {
    const y = try matmul(x, w_t, s);
    if (b) |bias| {
        defer free(y);
        return add(y, bias, s);
    }
    return y;
}

pub fn layerNorm(x: A, w: A, b: ?A, eps: f32, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_layer_norm(&out, x, w, b orelse none, eps, s));
    return out;
}

pub fn reshape(x: A, shape: []const c_int, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, x, shape.ptr, shape.len, s));
    return out;
}

pub fn transposeAxes(x: A, axes: []const c_int, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&out, x, axes.ptr, axes.len, s));
    return out;
}

pub fn take(x: A, idx: A, axis: c_int, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_take_axis(&out, x, idx, axis, s));
    return out;
}

pub fn astype(x: A, dt: mlx.mlx_dtype, s: S) !A {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    return out;
}
