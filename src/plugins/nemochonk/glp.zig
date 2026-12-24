//! GLP control-vector steering for NemoChonk (`--glp` / saved model settings, `sdk/weights/glp.zig`).
//! `direction.N` steers the learned wide-residual readouts (`attn_conn.readout` and MoE `shortcut_read`) that consume
//! block `N`'s post-write hyperstream (`N + 1` for `N < num_blocks - 1`, and `final_read` for the last block), in FP32
//! before RMSNorm. Block 0's input readouts, mid-block `ffn_conn` reads, the hyperstream buffer, and MTP draft weights
//! stay unsteered, matching Weightless's NemoChonk learned-read adapter (`residual_stream_post_layer`, width `hidden_size`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const glp_mod = @import("../../sdk/weights/glp.zig");
const project_out = @import("../../sdk/blocks/project_out.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const wide = @import("wide_residual.zig");

const Array = mlx.mlx_array;

pub const Glp = project_out.GlpStack;
pub const residentBytes = Glp.residentBytes;

pub const FitError = error{ GlpHook, GlpWidth, GlpLayerRange };

/// Whether `v` fits this NemoChonk trunk: `residual_stream_post_layer`, direction width equal to `hidden_size`
/// (post-readout width), and all layer indices within `0 .. n_blocks - 1`.
pub fn fit(v: *const glp_mod.Vector, hidden_size: usize, n_blocks: u32) FitError!void {
    if (v.hook != .residual_stream_post_layer) return error.GlpHook;
    if (v.width != hidden_size) return error.GlpWidth;
    if (v.layers.len == 0 or v.layers[v.layers.len - 1] >= n_blocks) return error.GlpLayerRange;
}

/// Validates `armed` against `cfg`, logging any refusal by name before weights are read.
pub fn validate(cfg: *const config.Config, armed: glp_mod.Armed) FitError!void {
    const v = armed.vector;
    fit(v, cfg.hidden_size, cfg.num_blocks) catch |e| {
        switch (e) {
            error.GlpHook => log.err("[glp] {s}: hook_point '{s}' is not supported by nemochonk (requires {s})\n", .{ v.name, v.hook.name(), glp_mod.hook }),
            error.GlpWidth => log.err("[glp] {s}: a direction is {d} wide, nemochonk learned readouts are {d} wide (hidden_size)\n", .{ v.name, v.width, cfg.hidden_size }),
            error.GlpLayerRange => log.err("[glp] {s}: it steers block {d}, this model has {d} blocks\n", .{ v.name, v.layers[v.layers.len - 1], cfg.num_blocks }),
        }
        return e;
    };
}

/// Arms `armed` on a loaded trunk.
pub fn initArmed(a: std.mem.Allocator, cfg: *const config.Config, armed: glp_mod.Armed) !Glp {
    try validate(cfg, armed);
    const v = armed.vector;
    const g = try Glp.init(a, v, cfg.num_blocks, armed.alpha);
    log.info("[glp] nemochonk: {s} steers {d} of {d} blocks (rank {d}) at {s}, alpha {d}\n", .{
        v.name,
        if (armed.alpha == 0) 0 else v.layers.len,
        cfg.num_blocks,
        v.rank,
        glp_mod.hook,
        armed.alpha,
    });
    return g;
}

/// Readout + FP32 GLP projection + RMSNorm for a steered post-write readout.
pub fn readSteeredNormed(
    sc: *Scope,
    r_streams: Array,
    ro: *const wide.Readout,
    norm_w: Array,
    eps: f32,
    layer: project_out.GlpLayer,
    rank: u32,
) !Array {
    const out_dt = mlx.mlx_array_dtype(norm_w);
    const mix = try wide.readMix(sc, r_streams, ro, out_dt);
    const projected = try sc.keep(try layer.project(mix, rank, sc.s));
    return sc.rms(projected, norm_w, eps);
}

// ── tests ──

const testing = std.testing;

test "nemochonk glp: fit enforces residual_stream_post_layer, hidden_size width and block range; alpha 0 arms nothing" {
    const width = 8;
    const dirs: [2 * 3 * width]f32 = @splat(0);
    const v: glp_mod.Vector = .{
        .width = width,
        .layers = &.{ 1, 3 },
        .directions = &dirs,
        .alpha_default = 1,
        .name = "test",
        .rank = 3,
    };
    var g = try Glp.init(testing.allocator, &v, 4, 0);
    defer g.deinit();
    for (g.layers) |l| try testing.expect(l == null);

    try fit(&v, width, 4);
    var fold_v = v;
    fold_v.hook = .hc_fold_pre_engram;
    try testing.expectError(error.GlpHook, fit(&fold_v, width, 4));
    try testing.expectError(error.GlpWidth, fit(&v, width * 3, 4));
    try testing.expectError(error.GlpLayerRange, fit(&v, width, 3));
    try testing.expectEqual(@as(u64, 2 * 3 * width * 2 * 4), residentBytes(.{ .vector = &v, .alpha = 1 }));
    try testing.expectEqual(@as(u64, 0), residentBytes(.{ .vector = &v, .alpha = 0 }));
}
