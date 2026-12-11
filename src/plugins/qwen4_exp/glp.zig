//! The GLP control vector armed on the trunk (the launch's `--glp`, `sdk/weights/glp.zig`): `direction.N` takes alpha
//! times its component out of layer N's post-layer stream, `h <- h - alpha (h . d) d` over the `[hc*hidden]`
//! concatenation of the hyper-connection streams (stream-major, as a vector is). The trunk calls `steer` where a
//! decoder layer's writes are all folded in (`forward.zig`), on every pass that runs the layers: the stock path leaves
//! the write deferred to the next read's kernel, a steered layer folds it in there.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const glp_mod = @import("../../sdk/weights/glp.zig");
const log = @import("../../sdk/util/log.zig");
const HcPending = @import("hc_fused.zig").HcPending;
const streamF32 = @import("forward.zig").streamF32;
const streamF32Lever = @import("forward.zig").streamF32Lever;
const Trunk = @import("trunk.zig").Trunk;

const Array = mlx.mlx_array;

/// One steered layer's direction in the stream's dtype: the unit vector as a column `[width, 1]`, for the coefficient
/// `h . d`, and alpha times it as a row `[width]`, what leaves the stream.
const Layer = struct { col: Array, row: Array };

pub const Glp = struct {
    allocator: std.mem.Allocator,
    /// Per decoder layer; null where no direction steers it.
    layers: []?Layer,

    /// `v`'s directions at `alpha`, each below `n_layers`. Alpha 0 steers nothing: no layer is armed, so no pass
    /// folds a write or adds an op.
    pub fn init(a: std.mem.Allocator, v: *const glp_mod.Vector, n_layers: usize, alpha: f32, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !Glp {
        const layers = try a.alloc(?Layer, n_layers);
        errdefer a.free(layers);
        @memset(layers, null);
        errdefer for (layers) |l| if (l) |x| {
            _ = mlx.mlx_array_free(x.col);
            _ = mlx.mlx_array_free(x.row);
        };
        if (alpha == 0) return .{ .allocator = a, .layers = layers };
        const alpha_arr = mlx.mlx_array_new_float(alpha);
        defer _ = mlx.mlx_array_free(alpha_arr);
        for (v.layers, 0..) |id, i| {
            const d = v.directions[i * v.width ..][0..v.width];
            const shape = [_]c_int{@intCast(v.width)};
            const unit = mlx.mlx_array_new_data(d.ptr, &shape, 1, .float32);
            defer _ = mlx.mlx_array_free(unit);
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, unit, alpha_arr, s));
            var row = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_astype(&row, scaled, dtype, s));
            var col = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(col);
            try mlx.check(mlx.mlx_astype(&col, unit, dtype, s));
            var column = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(column);
            try mlx.check(mlx.mlx_reshape(&column, col, &[_]c_int{ @intCast(v.width), 1 }, 2, s));
            _ = mlx.mlx_array_free(col);
            layers[id] = .{ .col = column, .row = row };
        }
        return .{ .allocator = a, .layers = layers };
    }

    pub fn deinit(self: *Glp) void {
        for (self.layers) |l| if (l) |x| {
            _ = mlx.mlx_array_free(x.col);
            _ = mlx.mlx_array_free(x.row);
        };
        self.allocator.free(self.layers);
    }

    pub fn steeredAt(self: *const Glp, layer: usize) bool {
        return layer < self.layers.len and self.layers[layer] != null;
    }

    /// `h - alpha (h . d) d` over the last axis of `h` (`[..., width]`), in `h`'s dtype; `h` is consumed.
    pub fn project(self: *const Glp, layer: usize, h: Array, s: mlx.mlx_stream) !Array {
        const l = self.layers[layer].?;
        var coef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(coef);
        try mlx.check(mlx.mlx_matmul(&coef, h, l.col, s));
        var proj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(proj);
        try mlx.check(mlx.mlx_multiply(&proj, coef, l.row, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_subtract(&out, h, proj, s));
        _ = mlx.mlx_array_free(h);
        return out;
    }
};

/// What an armed vector holds once loaded: a column and a row per direction, in the stream's dtype (f32 under the
/// `QWEN4_STREAM_F32` lever, bf16 otherwise).
pub fn residentBytes(armed: glp_mod.Armed) u64 {
    if (armed.alpha == 0) return 0;
    return @as(u64, armed.vector.layers.len) * armed.vector.width * 2 * (if (streamF32Lever()) @as(u64, 4) else 2);
}

pub const FitError = error{ GlpWidth, GlpLayerRange, GlpUnknown };

/// Whether the vector is this trunk's: a direction is as wide as the post-layer stream (`hc_count` streams of
/// `hidden_size`) and steers no layer past the model's depth.
pub fn fit(v: *const glp_mod.Vector, stream_width: usize, n_layers: u32) FitError!void {
    if (v.width != stream_width) return error.GlpWidth;
    if (v.layers[v.layers.len - 1] >= n_layers) return error.GlpLayerRange;
}

/// `v` at `alpha` for this trunk, or the refusal that says why it is not one of its vectors.
fn build(self: *Trunk, v: *const glp_mod.Vector, alpha: f32) !Glp {
    const stream_width = @as(usize, @intCast(self.config.hc_count)) * @as(usize, @intCast(self.config.hidden_size));
    fit(v, stream_width, self.config.num_hidden_layers) catch |e| {
        switch (e) {
            error.GlpWidth => log.err("[glp] {s}: a direction is {d} wide, this model's post-layer stream is {d} (hc_count x hidden_size)\n", .{ v.name, v.width, stream_width }),
            error.GlpLayerRange => log.err("[glp] {s}: it steers layer {d}, this model has {d} layers\n", .{ v.name, v.layers[v.layers.len - 1], self.config.num_hidden_layers }),
            error.GlpUnknown => {},
        }
        return e;
    };
    return Glp.init(self.allocator, v, self.config.num_hidden_layers, alpha, if (streamF32(self)) .float32 else .bfloat16, self.s);
}

/// Arms the launch's vector on the trunk, logging what `fit` refuses by name.
pub fn armGlp(self: *Trunk, armed: glp_mod.Armed) !void {
    self.glp = try build(self, armed.vector, armed.alpha);
    log.info("[glp] qwen4_exp: {s} steers {d} of {d} layers at residual_stream_post_layer, alpha {d}\n", .{ armed.vector.name, if (armed.alpha == 0) 0 else armed.vector.layers.len, self.config.num_hidden_layers, armed.alpha });
}

/// A (vector, alpha) pair a request named, built once and kept while the trunk lives.
pub const Cached = struct { vector: u64 = 0, alpha: f32 = 0, used: u64 = 0, glp: ?Glp = null };

/// Steering nothing: no layer is armed, so a forward under it folds no write and adds no op.
const off_state = Glp{ .allocator = std.heap.c_allocator, .layers = &.{} };

/// The steering a forward asks for (`abi.Forward.glp`), on the trunk until the caller puts the returned state back.
/// A request names one of the server's loaded vectors by id, at an alpha; the last few pairs stay built.
pub fn begin(self: *Trunk, state: abi.Glp) !?*const Glp {
    const prev = self.glp_now;
    errdefer self.glp_now = prev;
    self.glp_now = try resolve(self, state);
    return prev;
}

fn resolve(self: *Trunk, state: abi.Glp) !?*const Glp {
    if (state.off) return &off_state;
    if (state.vector == 0) {
        if (self.glp) |*own| return own;
        return null;
    }
    for (&self.glp_cache) |*c| if (c.glp != null and c.vector == state.vector and c.alpha == state.alpha) return &c.glp.?;
    var oldest: usize = 0;
    for (self.glp_cache, 0..) |c, i| if (c.glp == null or c.used < self.glp_cache[oldest].used) {
        oldest = i;
    };
    const v = glp_mod.vectorOf(state.vector) orelse return error.GlpUnknown;
    if (self.glp_cache[oldest].glp) |*old| old.deinit();
    self.glp_clock += 1;
    self.glp_cache[oldest] = .{ .vector = state.vector, .alpha = state.alpha, .used = self.glp_clock, .glp = try build(self, v, state.alpha) };
    return &self.glp_cache[oldest].glp.?;
}

/// What a forward says when the request's vector is not this model's; null for any other failure.
pub fn refusalText(e: anyerror) ?[]const u8 {
    return switch (e) {
        error.GlpWidth, error.GlpLayerRange => "qwen4_exp: the GLP vector does not fit this model",
        error.GlpUnknown => "qwen4_exp: the GLP vector is not loaded",
        else => null,
    };
}

/// The end of decoder layer `layer`: a vector that steers it folds the layer's deferred write in and takes the
/// direction out of the stream; an unsteered layer keeps the write deferred for the next read's kernel.
pub fn steer(self: *Trunk, layer: usize, h: *mlx.mlx_array, batch: c_int, seq_len: c_int, pending: *?HcPending) !void {
    const g = if (self.glp_now) |now| now else if (self.glp) |*own| own else return;
    if (!g.steeredAt(layer)) return;
    try self.hcFlush(h, batch, seq_len, pending);
    h.* = try g.project(layer, h.*, self.s);
}

// ── tests ──

const testing = std.testing;

const width = 8;

/// Unit, across `width` values 1..width.
fn unitRow(d: *[width]f32) []const f32 {
    var norm: f32 = 0;
    for (d, 0..) |*x, i| {
        x.* = @floatFromInt(i + 1);
        norm += x.* * x.*;
    }
    const inv = 1 / @sqrt(norm);
    for (d) |*x| x.* *= inv;
    return d;
}

fn vector(ids: []const u32, d: []const f32) glp_mod.Vector {
    return .{ .hook = .residual_stream_post_layer, .spec_version = 1, .width = width, .layers = ids, .directions = d, .alpha_default = 1, .name = "test", .base_model = "" };
}

/// Both steered layers' rows: `d` each.
fn twice(d: []const f32, out: *[2 * width]f32) []const f32 {
    @memcpy(out[0..width], d);
    @memcpy(out[width..], d);
    return out;
}

fn arrayF32(data: []const f32, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    const f = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dtype, s));
    return out;
}

test "qwen4_exp glp: a steered layer's rows lose alpha times their component along the direction, in the stream's dtype" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var d: [width]f32 = undefined;
    var dirs: [2 * width]f32 = undefined;
    const v = vector(&.{ 0, 2 }, twice(unitRow(&d), &dirs));
    // Two tokens of `width` values: the projection is per token.
    var h: [2 * width]f32 = undefined;
    for (&h, 0..) |*x, i| x.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.7) * 2);
    const parity = @import("../../sdk/testing/parity.zig");
    inline for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
        var g = try Glp.init(a, &v, 4, 1.5, dt, s);
        defer g.deinit();
        try testing.expect(g.steeredAt(0) and !g.steeredAt(1) and g.steeredAt(2) and !g.steeredAt(3) and !g.steeredAt(4));
        // The stream holds `h` in `dt`: the reference reads the same rounded values.
        const held_in = try arrayF32(&h, &.{ 1, 2, width }, dt, s);
        const held = try parity.evalToF32(a, held_in, h.len, s);
        _ = mlx.mlx_array_free(held_in);
        defer a.free(held);
        const got = try parity.evalToF32(a, try g.project(2, try arrayF32(&h, &.{ 1, 2, width }, dt, s), s), h.len, s);
        defer a.free(got);
        for (0..2) |r| {
            const row = held[r * width ..][0..width];
            var coef: f64 = 0;
            for (row, d) |x, dj| coef += @as(f64, x) * dj;
            var max_abs: f32 = 0;
            for (row) |x| max_abs = @max(max_abs, @abs(x));
            // One step of the dtype at the row's largest value: the output's own rounding.
            const tol: f32 = if (dt == .bfloat16) max_abs / 64 else max_abs * 1e-5 + 1e-6;
            for (row, d, 0..) |x, dj, j| {
                const want: f64 = @as(f64, x) - 1.5 * coef * dj;
                try testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got[r * width + j], tol);
            }
        }
    }
}

test "qwen4_exp glp: alpha 0 arms no layer, and a vector must be the stream's width and inside the model's depth" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var d: [width]f32 = undefined;
    var dirs: [2 * width]f32 = undefined;
    const v = vector(&.{ 0, 2 }, twice(unitRow(&d), &dirs));
    var g = try Glp.init(a, &v, 4, 0, .bfloat16, s);
    defer g.deinit();
    for (0..4) |l| try testing.expect(!g.steeredAt(l));
    try fit(&v, width, 4);
    try testing.expectError(error.GlpWidth, fit(&v, width + 1, 4));
    try testing.expectError(error.GlpLayerRange, fit(&v, width, 2));
}

test "qwen4_exp glp: the resident bytes are a column and a row per direction, in the stream's dtype" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var d: [width]f32 = undefined;
    var dirs: [2 * width]f32 = undefined;
    const v = vector(&.{ 0, 2 }, twice(unitRow(&d), &dirs));
    try testing.expectEqual(@as(u64, 2 * 2 * width * 2), residentBytes(.{ .vector = &v, .alpha = 1 }));
    try testing.expectEqual(@as(u64, 0), residentBytes(.{ .vector = &v, .alpha = 0 }));
}
