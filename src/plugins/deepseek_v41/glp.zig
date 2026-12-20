//! GLP v3 (`hc_fold_pre_engram`) control-vector steering on DeepSeek-V4.1 (`--glp` / saved model settings,
//! `sdk/weights/glp.zig`). Each steered layer `N` (`1 <= N < n_layers`) projects out `direction.N` at two paired sites:
//! 1. The fold consuming layer `N`'s FFN write (post-fold, pre-Engram at layer `N + 1`, or post-loop for the final
//!    layer): `h = mean_c(x)`, `x_c <- x_c - alpha (h . d_N) d_N` broadcast across all hyper-connection copies.
//! 2. Layer `N`'s companion attention output writer (`wo_b`): `ao <- ao - alpha (ao . d_N) d_N`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glp_mod = @import("../../sdk/weights/glp.zig");
const project_out = @import("../../sdk/blocks/project_out.zig");
const log = @import("../../sdk/util/log.zig");
const dsv41 = @import("deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

/// One steered layer's unit direction in f32: `[hidden, 1]` for the dot product and `[hidden]` for the subtraction.
const Layer = struct { col: A, row: A };

pub const Glp = struct {
    allocator: std.mem.Allocator,
    /// Per decoder layer; null where no direction steers it.
    layers: []?Layer,
    /// Steering strength, 0-d f32.
    alpha: A,

    /// Arms `v`'s directions at `alpha`. Alpha 0 leaves every layer null so passes add no ops.
    pub fn init(a: std.mem.Allocator, v: *const glp_mod.Vector, n_layers: usize, alpha: f32) !Glp {
        const layers = try a.alloc(?Layer, n_layers);
        @memset(layers, null);
        const g: Glp = .{ .allocator = a, .layers = layers, .alpha = mlx.mlx_array_new_float(alpha) };
        if (alpha == 0) return g;
        for (v.layers, 0..) |id, i| {
            const d = v.directions[i * v.width ..][0..v.width];
            const w: c_int = @intCast(v.width);
            layers[id] = .{
                .col = mlx.mlx_array_new_data(d.ptr, &[_]c_int{ w, 1 }, 2, .float32),
                .row = mlx.mlx_array_new_data(d.ptr, &[_]c_int{w}, 1, .float32),
            };
        }
        return g;
    }

    pub fn deinit(self: *Glp) void {
        for (self.layers) |l| if (l) |x| {
            _ = mlx.mlx_array_free(x.col);
            _ = mlx.mlx_array_free(x.row);
        };
        _ = mlx.mlx_array_free(self.alpha);
        self.allocator.free(self.layers);
    }

    pub fn has(self: *const Glp, layer: usize) bool {
        return layer < self.layers.len and self.layers[layer] != null;
    }
};

/// Resident bytes billed for an armed GLP vector: one column and one row per direction in f32.
pub fn residentBytes(armed: glp_mod.Armed) u64 {
    if (armed.alpha == 0) return 0;
    return @as(u64, armed.vector.layers.len) * armed.vector.width * 2 * 4;
}

pub const FitError = error{ GlpHook, GlpWidth, GlpLayerRange };

/// Checks that `v` targets DeepSeek-V4.1's `hc_fold_pre_engram` site, matches `hidden_size`, and steers only valid
/// layers `1 .. n_layers - 1`.
pub fn fit(v: *const glp_mod.Vector, hidden_size: usize, n_layers: u32) FitError!void {
    if (v.hook != .hc_fold_pre_engram) return error.GlpHook;
    if (v.width != hidden_size) return error.GlpWidth;
    if (v.layers.len == 0 or v.layers[0] == 0 or v.layers[v.layers.len - 1] >= n_layers) return error.GlpLayerRange;
}

/// Arms the launch's GLP vector on `m`, logging any refusal by name.
pub fn arm(m: *dsv41.Dsv41Model, armed: glp_mod.Armed) !void {
    const v = armed.vector;
    const n_layers: u32 = @intCast(m.n_layers);
    fit(v, m.cfg.hidden_size, n_layers) catch |e| {
        switch (e) {
            error.GlpHook => log.err("[glp] {s}: hook_point '{s}' is not supported by deepseek_v41 (requires {s})\n", .{ v.name, v.hook.name(), glp_mod.hook_hc_fold }),
            error.GlpWidth => log.err("[glp] {s}: a direction is {d} wide, this model's hidden_size is {d}\n", .{ v.name, v.width, m.cfg.hidden_size }),
            error.GlpLayerRange => log.err("[glp] {s}: layers [{d}..{d}] do not fit deepseek_v41 (valid range 1..{d})\n", .{ v.name, v.layers[0], v.layers[v.layers.len - 1], n_layers - 1 }),
        }
        return e;
    };
    m.glp = try Glp.init(m.gpa, v, m.n_layers, armed.alpha);
    log.info("[glp] deepseek_v41: {s} steers {d} of {d} layers at {s} (with o_proj companion), alpha {d}\n", .{ v.name, if (armed.alpha == 0) 0 else v.layers.len, n_layers, glp_mod.hook_hc_fold, armed.alpha });
}

pub fn has(m: *const dsv41.Dsv41Model, layer: usize) bool {
    const g = active(m) orelse return false;
    return g.has(layer);
}

/// The armed vector when the running pass is a `+glp` request's.
fn active(m: *const dsv41.Dsv41Model) ?*const Glp {
    if (!m.glp_on) return null;
    return if (m.glp) |*g| g else null;
}

/// Post-fold, pre-Engram steering for layer `layer` on multi-copy stream `x` `[T, C, H]`.
pub fn steerFold(sc: *Scope, m: *const dsv41.Dsv41Model, layer: usize, x: A) !A {
    const g = active(m) orelse return x;
    const l = (if (layer < g.layers.len) g.layers[layer] else null) orelse return x;
    return sc.keep(try project_out.projectOutMean(x, l.col, g.alpha, l.row, sc.s));
}

/// Companion attention output writer (`wo_b`) steering for layer `layer` on `ao` `[T, H]`.
pub fn steerAttnOut(sc: *Scope, m: *const dsv41.Dsv41Model, layer: usize, ao: A) !A {
    const g = active(m) orelse return ao;
    const l = (if (layer < g.layers.len) g.layers[layer] else null) orelse return ao;
    return sc.keep(try project_out.projectOut(ao, l.col, g.alpha, l.row, sc.s));
}

// ── tests ──

const testing = std.testing;

test "deepseek_v41 glp: fit enforces hc_fold_pre_engram, hidden width and 1..n_layers-1 range; alpha 0 arms no layer" {
    const width = 8;
    const dirs: [2 * width]f32 = @splat(0);
    const v: glp_mod.Vector = .{ .width = width, .layers = &.{ 1, 3 }, .directions = &dirs, .alpha_default = 1, .name = "test", .hook = .hc_fold_pre_engram };
    var g = try Glp.init(testing.allocator, &v, 4, 0);
    defer g.deinit();
    for (g.layers) |l| try testing.expect(l == null);
    try fit(&v, width, 4);
    var bad_hook = v;
    bad_hook.hook = .residual_stream_post_layer;
    try testing.expectError(error.GlpHook, fit(&bad_hook, width, 4));
    try testing.expectError(error.GlpWidth, fit(&v, width + 1, 4));
    try testing.expectError(error.GlpLayerRange, fit(&v, width, 3));
    var has_zero = v;
    has_zero.layers = &.{ 0, 1 };
    try testing.expectError(error.GlpLayerRange, fit(&has_zero, width, 4));
    try testing.expectEqual(@as(u64, 2 * 2 * width * 4), residentBytes(.{ .vector = &v, .alpha = 1 }));
    try testing.expectEqual(@as(u64, 0), residentBytes(.{ .vector = &v, .alpha = 0 }));
}

test "deepseek_v41 glp: steerFold and steerAttnOut shift mean and o_proj along direction.N and leave unsteered layers alone" {
    const parity = @import("../../sdk/testing/parity.zig");
    const st = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(st);
    const width = 4;
    const dir = [_]f32{ 0, 0.6, 0.8, 0 };
    const v: glp_mod.Vector = .{ .width = width, .layers = &.{1}, .directions = &dir, .alpha_default = 1, .name = "t", .hook = .hc_fold_pre_engram };
    var m: dsv41.Dsv41Model = undefined;
    m.glp = try Glp.init(testing.allocator, &v, 3, 1.0);
    defer m.glp.?.deinit();
    m.glp_on = false;

    var sc = Scope.init(testing.allocator, st);
    defer sc.deinit();

    // Unsteered layer returns the same handle.
    const x_data = [_]f32{
        1, 2, 3, 4,
        5, 6, 7, 8,
        1, 0, 2, 0,
        1, 0, 0, 0,
    }; // [1, 4, 4] -> mean = [2, 2, 3, 3], mean.d = 0.6*2 + 0.8*3 = 3.6
    const x = try sc.keep(mlx.mlx_array_new_data(&x_data, &[_]c_int{ 1, 4, 4 }, 3, .float32));
    const untouched = try steerFold(&sc, &m, 0, x);
    try testing.expectEqual(x.ctx, untouched.ctx);
    // A plain request's pass leaves even a steered layer alone.
    try testing.expectEqual(x.ctx, (try steerFold(&sc, &m, 1, x)).ctx);
    m.glp_on = true;

    const folded = try steerFold(&sc, &m, 1, x);
    const got = try parity.evalToF32(testing.allocator, folded, x_data.len, st);
    defer testing.allocator.free(got);
    // Every copy loses 3.6 * d = [0, 2.16, 2.88, 0], so the new mean has zero dot product with d.
    var new_mean: [4]f64 = @splat(0);
    for (0..4) |c| {
        for (0..4) |j| {
            const want: f32 = x_data[c * 4 + j] - 3.6 * dir[j];
            try testing.expectApproxEqAbs(want, got[c * 4 + j], 1e-4);
            new_mean[j] += got[c * 4 + j] / 4.0;
        }
    }
    var dot: f64 = 0;
    for (new_mean, dir) |mv, dv| dot += mv * dv;
    try testing.expectApproxEqAbs(@as(f64, 0), dot, 1e-4);

    // Companion attention writer projection.
    const ao_data = [_]f32{ 1, 5, 10, 2 }; // ao.d = 3 + 8 = 11
    const ao = try sc.keep(mlx.mlx_array_new_data(&ao_data, &[_]c_int{ 1, 4 }, 2, .float32));
    try testing.expectEqual(ao.ctx, (try steerAttnOut(&sc, &m, 2, ao)).ctx);
    const ao_steered = try steerAttnOut(&sc, &m, 1, ao);
    const got_ao = try parity.evalToF32(testing.allocator, ao_steered, ao_data.len, st);
    defer testing.allocator.free(got_ao);
    for (ao_data, dir, got_ao) |av, dv, gv| try testing.expectApproxEqAbs(av - 11.0 * dv, gv, 1e-4);
}
