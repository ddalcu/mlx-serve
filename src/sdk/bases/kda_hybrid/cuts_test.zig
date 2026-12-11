//! The KDA-hybrid trunk's cuts: what the base reads in place of a plugin or a format.

const std = @import("std");
const testing = std.testing;
const trunk = @import("trunk.zig");
const layout = @import("../../quant/layout.zig");
const native = @import("../../quant/native.zig");
const fp8_block128 = @import("../../quant/fp8_block128.zig");
const fp8_claim = @import("../../quant/fp8_block128_claim.zig");
const fp8_grid = @import("../../quant/fp8_block128_gemv.zig");

test "kda_hybrid cuts: the base's Layout is native's own type, every value in its place" {
    try testing.expect(layout.Layout == native.Layout);
    const want = [_][]const u8{ "dense", "affine", "nvfp4", "mxfp4", "mxfp8", "fp8_rows", "fp8_block128" };
    inline for (want, 0..) |name, i| try testing.expectEqual(@as(u8, i), @intFromEnum(@field(native.Layout, name)));
}

test "kda_hybrid cuts: the fp8 claim the trunk reads is fp8_block128's, on the GEMV plan's 64 x 128 grid" {
    try testing.expect(&fp8_block128.isBlockScaled == &fp8_claim.isBlockScaled);
    try testing.expectEqual(fp8_grid.scale_rows, fp8_claim.block_rows);
    try testing.expectEqual(fp8_grid.scale_cols, fp8_claim.block_cols);
    try testing.expectEqual(fp8_block128.block_rows, fp8_claim.block_rows);
    try testing.expectEqual(fp8_block128.block_cols, fp8_claim.block_cols);
}
