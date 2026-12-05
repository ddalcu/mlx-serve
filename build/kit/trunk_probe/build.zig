//! Builds the trunk probe from the staged kit: `zig build` writes zig-out/lib/lib_trunk_probe.dylib.

pub fn build(b: *@import("std").Build) void {
    _ = @import("mlx_serve_kit").plugin(b, .{ .name = "_trunk_probe" });
}
