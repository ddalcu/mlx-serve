//! Supertonic 3 speech packs converted to channels-last MLX.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");
pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "supertonic",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"local/Supertonic-3-8bit"},
};
pub const model_types = [_][]const u8{"supertonic"};
pub const modality: abi.Modality = .audio;
pub const required_file = "model.safetensors";
pub const claims = sdk.mediaClaimsByType(&model_types);
pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true }, .pcm_stream = true };
}
const voices = [_][]const u8{ "F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5" };
pub const languages = "ar bg cs da de el en es et fi fr hi hr hu id it ja ko lt lv nl pl pt ro ru sk sl sv tr uk vi";
pub fn speechInfo(_: *const abi.PackDir, out: *abi.SpeechInfo) callconv(.c) void {
    for (voices) |v| out.voice(out.ctx, .of(v));
    var langs = std.mem.tokenizeScalar(u8, languages, ' ');
    while (langs.next()) |l| out.language(out.ctx, .of(l));
}
pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return bill.safetensorsIn(dir, "") *| 2 +| (16 << 20);
}
pub fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return 128 << 20;
}
