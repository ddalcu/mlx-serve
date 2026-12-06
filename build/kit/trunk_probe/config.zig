//! The trunk probe's claim, caps and bills: its own model type, nothing routed, nothing billed. MLX-free.

const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const model_types = [_][]const u8{"_trunk_probe"};

pub const claims = kit.sdk.mediaClaimsByType(&model_types);

pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{};
}

pub fn billLoad(_: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return 0;
}

pub fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return 0;
}
