//! A layer-split pipeline over any decoder base (`--dist pipeline`): each Mac loads a contiguous span of the
//! checkpoint's layers. Rank 0's span starts at layer 0 and it alone holds the embedding, the final norm and the head;
//! the engine drives the three stages through `DistHooks.serve` (`run.tableServe`, `engines/mlx/plugin/driver.zig`).
const std = @import("std");
const abi = @import("../../abi/plugin.zig");

/// This process's layers `[first, first + count)` of the checkpoint's `total`.
pub const Span = struct {
    first: u32 = 0,
    count: u32,
    total: u32,

    /// `span` read against `total` layers; null = all of them. `error.SpanOutOfRange` past the checkpoint.
    pub fn of(span: ?*const abi.LayerSpan, total: u32) !Span {
        const sp = span orelse return .{ .count = total, .total = total };
        if (sp.count == 0 or sp.first >= total or sp.count > total - sp.first) return error.SpanOutOfRange;
        return .{ .first = sp.first, .count = sp.count, .total = total };
    }

    /// The embedding, the final norm and the head: rank 0's.
    pub fn holdsEnds(self: Span) bool {
        return self.first == 0;
    }

    /// The checkpoint's index of this span's `j`th layer.
    pub fn layer(self: Span, j: usize) u32 {
        return self.first + @as(u32, @intCast(j));
    }

    /// The tensor a loader finds the pack's prefix by: the embedding, which a worker's span does not load, or its
    /// first layer's input norm.
    pub fn probe(self: Span, buf: []u8) []const u8 {
        if (self.holdsEnds()) return "embed_tokens.weight";
        return std.fmt.bufPrint(buf, "layers.{d}.input_layernorm.weight", .{self.first}) catch unreachable;
    }

    /// Whether this span loads tensor `key`: a `layers.<i>.` tensor when `i` is one of its layers, any other tensor
    /// (embedding, final norm, head) when it holds the ends.
    pub fn keeps(self: Span, key: []const u8) bool {
        const i = layerIndex(key) orelse return self.holdsEnds();
        return i >= self.first and i - self.first < self.count;
    }
};

/// `DistHooks.plan` for a plugin whose spans the engine cuts (by free memory, `chooseSplits`).
pub fn planByEngine(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

/// The `<i>` of a key's `layers.<i>.` component; null when it names no layer.
fn layerIndex(key: []const u8) ?u32 {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, key, at, "layers.")) |p| {
        at = p + "layers.".len;
        if (p > 0 and key[p - 1] != '.') continue;
        const end = std.mem.indexOfScalarPos(u8, key, at, '.') orelse continue;
        return std.fmt.parseInt(u32, key[at..end], 10) catch continue;
    }
    return null;
}

test "Span: rank 0 keeps the ends and its layers, a worker only its own layers" {
    const total = 8;
    const head: Span = try .of(&.{ .first = 0, .count = 3 }, total);
    const tail: Span = try .of(&.{ .first = 3, .count = 5 }, total);
    try std.testing.expect(head.keeps("model.embed_tokens.weight") and head.keeps("lm_head.weight") and head.keeps("model.norm.weight"));
    try std.testing.expect(head.keeps("model.layers.2.mlp.down_proj.weight") and !head.keeps("model.layers.3.mlp.down_proj.weight"));
    try std.testing.expect(!tail.keeps("model.embed_tokens.weight") and !tail.keeps("lm_head.weight"));
    try std.testing.expect(tail.keeps("language_model.model.layers.7.self_attn.q_proj.scales") and !tail.keeps("model.layers.2.input_layernorm.weight"));
    try std.testing.expectEqual(@as(u32, 4), tail.layer(1));
    var pb: [64]u8 = undefined;
    try std.testing.expectEqualStrings("embed_tokens.weight", head.probe(&pb));
    try std.testing.expectEqualStrings("layers.3.input_layernorm.weight", tail.probe(&pb));
    try std.testing.expectError(error.SpanOutOfRange, Span.of(&.{ .first = 6, .count = 3 }, total));
    try std.testing.expectError(error.SpanOutOfRange, Span.of(&.{ .first = 0, .count = 0 }, total));
    const whole: Span = try .of(null, total);
    try std.testing.expect(whole.holdsEnds() and whole.count == total);
}
