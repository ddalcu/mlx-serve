//! The GLP control vector armed on the trunk (the launch's `--glp`, `sdk/weights/glp.zig`): `direction.N` takes alpha
//! times its component out of layer N's post-layer stream, `h <- h - alpha (h . d) d` over the `[hc*hidden]`
//! concatenation of the hyper-connection streams (stream-major, as a vector is). The trunk calls `steer` where a
//! decoder layer's writes are all folded in (`forward.zig`), on every pass that runs the layers: the stock path leaves
//! the write deferred to the next read's kernel, a steered layer folds it in there.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glp_mod = @import("../../sdk/weights/glp.zig");
const projectOut = @import("../../sdk/blocks/project_out.zig").projectOut;
const log = @import("../../sdk/util/log.zig");
const HcPending = @import("hc_fused.zig").HcPending;
const Trunk = @import("trunk.zig").Trunk;

const Array = mlx.mlx_array;

/// One steered layer's unit direction in f32: as a column `[width, 1]`, for the coefficient `h . d`, and as a row
/// `[width]`, what leaves the stream.
const Layer = struct { col: Array, row: Array };

pub const Glp = struct {
    allocator: std.mem.Allocator,
    /// Per decoder layer; null where no direction steers it.
    layers: []?Layer,
    /// The strength, 0-d f32.
    alpha: Array,

    /// `v`'s directions at `alpha`, each below `n_layers`. Alpha 0 steers nothing: no layer is armed, so no pass
    /// folds a write or adds an op.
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
};

/// What an armed vector holds once loaded: a column and a row per direction, in f32.
pub fn residentBytes(armed: glp_mod.Armed) u64 {
    if (armed.alpha == 0) return 0;
    return @as(u64, armed.vector.layers.len) * armed.vector.width * 2 * 4;
}

pub const FitError = error{ GlpHook, GlpWidth, GlpLayerRange };

/// Whether the vector is this trunk's: a `residual_stream_post_layer` vector whose direction is as wide as the
/// post-layer stream (`hc_count` streams of `hidden_size`) and steers no layer past the model's depth.
pub fn fit(v: *const glp_mod.Vector, stream_width: usize, n_layers: u32) FitError!void {
    if (v.hook != .residual_stream_post_layer) return error.GlpHook;
    if (v.width != stream_width) return error.GlpWidth;
    if (v.layers[v.layers.len - 1] >= n_layers) return error.GlpLayerRange;
}

/// Arms the launch's vector on the trunk, logging what `fit` refuses by name.
pub fn armGlp(self: *Trunk, armed: glp_mod.Armed) !void {
    const v = armed.vector;
    const stream_width = @as(usize, @intCast(self.config.hc_count)) * @as(usize, @intCast(self.config.hidden_size));
    fit(v, stream_width, self.config.num_hidden_layers) catch |e| {
        switch (e) {
            error.GlpHook => log.err("[glp] {s}: hook_point '{s}' is not supported by qwen4_exp (requires {s})\n", .{ v.name, v.hook.name(), glp_mod.hook }),
            error.GlpWidth => log.err("[glp] {s}: a direction is {d} wide, this model's post-layer stream is {d} (hc_count x hidden_size)\n", .{ v.name, v.width, stream_width }),
            error.GlpLayerRange => log.err("[glp] {s}: it steers layer {d}, this model has {d} layers\n", .{ v.name, v.layers[v.layers.len - 1], self.config.num_hidden_layers }),
        }
        return e;
    };
    self.glp = try Glp.init(self.allocator, v, self.config.num_hidden_layers, armed.alpha);
    log.info("[glp] qwen4_exp: {s} steers {d} of {d} layers at residual_stream_post_layer, alpha {d}\n", .{ v.name, if (armed.alpha == 0) 0 else v.layers.len, self.config.num_hidden_layers, armed.alpha });
}

/// The end of decoder layer `layer`: a vector that steers it folds the layer's deferred write in and takes the
/// direction out of the stream; an unsteered layer keeps the write deferred for the next read's kernel.
pub fn steer(self: *Trunk, layer: usize, h: *mlx.mlx_array, batch: c_int, seq_len: c_int, pending: *?HcPending) !void {
    if (!self.glp_on) return;
    const g = if (self.glp) |*g| g else return;
    const l = (if (layer < g.layers.len) g.layers[layer] else null) orelse return;
    try self.hcFlush(h, batch, seq_len, pending);
    const out = try projectOut(h.*, l.col, g.alpha, l.row, self.s);
    _ = mlx.mlx_array_free(h.*);
    h.* = out;
}

// ── tests ──

const testing = std.testing;

test "qwen4_exp glp: alpha 0 arms no layer, a vector must fit the stream and the depth, and bills a column and a row per direction" {
    const width = 8;
    const dirs: [2 * width]f32 = @splat(0);
    const v: glp_mod.Vector = .{ .width = width, .layers = &.{ 0, 2 }, .directions = &dirs, .alpha_default = 1, .name = "test" };
    var g = try Glp.init(testing.allocator, &v, 4, 0);
    defer g.deinit();
    for (g.layers) |l| try testing.expect(l == null);
    try fit(&v, width, 4);
    var fold_v = v;
    fold_v.hook = .hc_fold_pre_engram;
    try testing.expectError(error.GlpHook, fit(&fold_v, width, 4));
    try testing.expectError(error.GlpWidth, fit(&v, width + 1, 4));
    try testing.expectError(error.GlpLayerRange, fit(&v, width, 2));
    try testing.expectEqual(@as(u64, 2 * 2 * width * 4), residentBytes(.{ .vector = &v, .alpha = 1 }));
    try testing.expectEqual(@as(u64, 0), residentBytes(.{ .vector = &v, .alpha = 0 }));
}
