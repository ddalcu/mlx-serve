//! The GLP control vector armed on the trunk (the launch's `--glp`, `sdk/weights/glp.zig`): `direction.N` takes alpha
//! times its component out of layer N's post-layer stream, `h <- h - alpha (h . d) d` over the `[hc*hidden]`
//! concatenation of the hyper-connection streams (stream-major, as a vector is). The trunk calls `steer` where a
//! decoder layer's writes are all folded in (`forward.zig`), on every pass that runs the layers: the stock path leaves
//! the write deferred to the next read's kernel, a steered layer folds it in there.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const glp_mod = @import("../../sdk/weights/glp.zig");
const project_out = @import("../../sdk/blocks/project_out.zig");
const log = @import("../../sdk/util/log.zig");
const HcPending = @import("hc_fused.zig").HcPending;
const Trunk = @import("trunk.zig").Trunk;

pub const Glp = project_out.GlpStack;
pub const residentBytes = Glp.residentBytes;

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
    log.info("[glp] qwen4_exp: {s} steers {d} of {d} layers (rank {d}) at residual_stream_post_layer, alpha {d}\n", .{ v.name, if (armed.alpha == 0) 0 else v.layers.len, self.config.num_hidden_layers, v.rank, armed.alpha });
}

/// The end of decoder layer `layer`: a vector that steers it folds the layer's deferred write in and takes the
/// direction out of the stream; an unsteered layer keeps the write deferred for the next read's kernel.
pub fn steer(self: *Trunk, layer: usize, h: *mlx.mlx_array, batch: c_int, seq_len: c_int, pending: *?HcPending) !void {
    if (!self.glp_on) return;
    const g = if (self.glp) |*g| g else return;
    const l = g.at(layer) orelse return;
    try self.hcFlush(h, batch, seq_len, pending);
    const out = try l.project(h.*, g.rank, self.s);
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
