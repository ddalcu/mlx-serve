//! Wide HC mixes at the release width. A 256-thread group computes four stripes of the stock reduction.
const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");

pub const source = @import("../../../mlx/kernels.zig").source("plugins/deepseek_v41/kernels/hc_mix_tiled.metal");
pub const norm_header = "#define HC_NORM 1\n";
pub const Plan = enum {
    off,
    r4,
    r8,

    pub fn rows(p: Plan) usize {
        return if (p == .r8) 8 else 4;
    }

    pub fn threads(p: Plan, stock: usize) usize {
        return if (p == .off) stock else 256;
    }

    pub fn normGroups(p: Plan) usize {
        return if (p == .off) 1 else p.rows();
    }

    pub fn serves(p: Plan, tg: usize, n: usize, hc: usize, d: usize, dtype: mlx.mlx_dtype) bool {
        return p != .off and tg == 1024 and n >= 256 and hc == 4 and d == 5120 and dtype == .bfloat16;
    }
};

var mix_kernel: ?mlx.mlx_fast_metal_kernel = null;
var norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var engaged = std.EnumArray(Plan, struct { mix: bool = false, norm: bool = false }).initFill(.{});

pub fn kernel(comptime norm: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (norm) &norm_kernel else &mix_kernel;
    if (slot.* == null) slot.* = if (norm)
        try dz.buildKernel("dsv41_hc_mix_norm_tiled", &.{ "x", "fn", "scale", "base", "eps", "cpre", "w", "w2" }, &.{ "z", "h_out", "h2" }, source, norm_header)
    else
        try dz.buildKernel("dsv41_hc_mix_tiled", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, source, "");
    return slot.*.?;
}

pub fn note(p: Plan, comptime norm: bool) void {
    const stage = engaged.getPtr(p);
    const seen = if (norm) &stage.norm else &stage.mix;
    if (seen.*) return;
    seen.* = true;
    log.info("[dsv41] HC_T={s} engaged for {s}\n", .{ @tagName(p), if (norm) "mix_norm" else "mix" });
}

test "dsv41 HC tiles require the stock reduction and a wide release stream" {
    for ([_]Plan{ .r4, .r8 }) |p| {
        try std.testing.expect(p.serves(1024, 257, 4, 5120, .bfloat16));
        try std.testing.expect(!p.serves(512, 2048, 4, 5120, .bfloat16));
        try std.testing.expect(!p.serves(1024, 255, 4, 5120, .bfloat16));
        try std.testing.expect(!p.serves(1024, 2048, 4, 6144, .bfloat16));
        try std.testing.expect(!p.serves(1024, 2048, 4, 5120, .float32));
    }
    try std.testing.expect(!Plan.off.serves(1024, 4096, 4, 5120, .bfloat16));
}
