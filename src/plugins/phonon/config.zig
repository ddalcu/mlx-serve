//! Phonon audio packs. The small English checkpoint may have only the native flow_lm config.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "phonon",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"gradium/phonon-31m-en"},
};
pub const model_types = [_][]const u8{"gradium_phonon_tts"};
pub const modality: abi.Modality = .audio;
pub const required_file = "model.safetensors";
pub fn claims(t: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    if (std.mem.eql(u8, t.slice(), model_types[0])) return .by_type;
    if (t.slice().len != 0) return .no;
    const pack = @import("../../sdk/media/pack_claims.zig");
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = pack.readJson(arena.allocator(), dir, "config.json") orelse return .no;
    if (pack.path(v, &.{ "flow_lm", "flow_depth" }) != null and pack.path(v, &.{ "mimi", "ratios" }) != null and pack.path(v, &.{"lsd_decode_steps"}) != null) return .by_marker;
    return .no;
}
pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true }, .pcm_stream = true };
}
pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return bill.safetensorsIn(dir, "") *| 3 +| (16 << 20);
}
pub fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return 48 << 20;
}
