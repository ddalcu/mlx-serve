//! All 52 physical layers, sharing the bytes of equally shaped tensors.
//! Only the vocabulary shrinks. The Metal kernels run at the released widths.
const std = @import("std");
const sdk = @import("../../sdk/root.zig");
const config = @import("config.zig");
const model = @import("plugin.zig");
const Tensors = sdk.tensors.Tensors;

fn add(t: *Tensors, name: []const u8, shape: []const u64, kind: enum { words, scale, bias, norm }) !void {
    for (t.list.items) |e| {
        if (e.alias != null or e.dtype != (if (kind == .words) sdk.tensors.Dtype.U32 else sdk.tensors.Dtype.BF16)) continue;
        if (!std.mem.eql(u64, e.shape, shape)) continue;
        if (std.mem.endsWith(u8, e.name, ".scales") != (kind == .scale)) continue;
        if (std.mem.endsWith(u8, e.name, ".biases") != (kind == .bias)) continue;
        return t.alias("{s}", .{name}, e.name);
    }
    switch (kind) {
        .words => try t.words("{s}", .{name}, shape),
        .scale => try t.fill("{s}", .{name}, shape, .BF16, 0.00006103515625),
        .bias => try t.fill("{s}", .{name}, shape, .BF16, -0.0078125),
        .norm => try t.fill("{s}", .{name}, shape, .BF16, 0.5),
    }
}
fn proj(t: *Tensors, prefix: []const u8, name: []const u8, cols: u64, rows: u64, bias: bool) !void {
    const root = try std.fmt.allocPrint(t.a, "{s}{s}", .{ prefix, name });
    try add(t, try std.mem.concat(t.a, u8, &.{ root, ".weight" }), &.{ rows, cols / 4 }, .words);
    try add(t, try std.mem.concat(t.a, u8, &.{ root, ".scales" }), &.{ rows, cols / 64 }, .scale);
    try add(t, try std.mem.concat(t.a, u8, &.{ root, ".biases" }), &.{ rows, cols / 64 }, .bias);
    if (bias) try add(t, try std.mem.concat(t.a, u8, &.{ root, ".bias" }), &.{rows}, .norm);
}

pub fn make(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const json = try std.mem.replaceOwned(u8, a, config.pack, "131072", "64");
    var t = Tensors.init(a, 37);
    try proj(&t, "", "model.embed_tokens", 3072, 64, false);
    try proj(&t, "", "lm_head", 3072, 64, false);
    for ([_][]const u8{ "model.norm_f.weight", "model.loop_seam.entry_norm.weight", "model.state_update.base_alpha_raw" }) |key| try add(&t, key, &.{3072}, .norm);
    try proj(&t, "", "model.state_update.proj", 3072, 3072, true);
    try proj(&t, "", "model.loop_conditioner.mlp.0", 512, 256, true);
    try proj(&t, "", "model.loop_conditioner.mlp.2", 256, 256, true);
    for ([_][]const u8{ "entry_gamma", "entry_beta", "input_mix", "exit_gate" }) |key| try proj(&t, "model.loop_seam.", key, 256, 3072, true);
    for (config.pattern, 0..) |kind, i| {
        const layer = try std.fmt.allocPrint(a, "model.layers.{d}.", .{i});
        try add(&t, try std.mem.concat(a, u8, &.{ layer, "norm.weight" }), &.{3072}, .norm);
        const m = try std.mem.concat(a, u8, &.{ layer, "mixer." });
        switch (kind) {
            'l' => {
                for (model.projections, model.widths) |key, w| try proj(&t, m, key, 3072, @intCast(w), false);
                try proj(&t, m, "out_proj", 3072, 3072, false);
                try add(&t, try std.mem.concat(a, u8, &.{ m, "conv1d.weight" }), &.{ 11264, 4, 1 }, .norm);
                for ([_][]const u8{ "dt_bias", "A_log" }) |key| try add(&t, try std.mem.concat(a, u8, &.{ m, key }), &.{96}, .norm);
                try add(&t, try std.mem.concat(a, u8, &.{ m, "norm.weight" }), &.{3072}, .norm);
            },
            'f' => {
                for ([_][]const u8{ "q_proj", "o_proj" }) |key| try proj(&t, m, key, 3072, 3072, false);
                for ([_][]const u8{ "k_proj", "v_proj" }) |key| try proj(&t, m, key, 3072, 1024, false);
            },
            else => {
                try proj(&t, m, "up_proj", 3072, 12288, false);
                try proj(&t, m, "down_proj", 12288, 3072, false);
            },
        }
        if (i < 14) continue;
        const c = try std.mem.concat(a, u8, &.{ layer, "loop_conditioning." });
        try proj(&t, c, "down_proj", 3072, 256, false);
        try proj(&t, c, "up_proj", 256, 3072, false);
        try proj(&t, c, "adapter_gate", 256, 256, true);
        for ([_][]const u8{ "gamma_head", "beta_head", "gate_head" }) |key| try proj(&t, c, key, 256, 3072, true);
    }
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = json },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }) };
}
