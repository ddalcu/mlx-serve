//! Phonon audio packs. The small English checkpoint may have only the native flow_lm config.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const pack = @import("../../sdk/media/pack_claims.zig");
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
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = pack.readJson(arena.allocator(), dir, "config.json") orelse return .no;
    if (pack.path(v, &.{ "flow_lm", "flow_depth" }) != null and pack.path(v, &.{ "mimi", "ratios" }) != null and pack.path(v, &.{"lsd_decode_steps"}) != null) return .by_marker;
    return .no;
}
pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true }, .pcm_stream = true };
}
/// The voices are files beside a default one, or the values of the `voice_name` condition.
pub fn speechInfo(dir: *const abi.PackDir, out: *abi.SpeechInfo) callconv(.c) void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = pack.readJson(a, dir, "config.json") orelse return;
    if (pack.path(v, &.{"languages"})) |langs| {
        if (langs == .array) for (langs.array.items) |l| if (l == .string) out.language(out.ctx, .of(l.string));
    } else out.language(out.ctx, .of("en"));
    if (dir.has("default-voice.safetensors")) {
        out.voice(out.ctx, .of("default"));
        var files = dir.entries("voices", a.alloc(u8, 64 << 10) catch return) orelse return;
        while (files.next()) |f| if (std.mem.endsWith(u8, f, ".safetensors")) out.voice(out.ctx, .of(f[0 .. f.len - ".safetensors".len]));
        return;
    }
    const conditioners = pack.path(v, &.{"conditioners"}) orelse return;
    if (conditioners != .array) return;
    for (conditioners.array.items) |c| {
        const name = pack.path(c, &.{"name"}) orelse continue;
        const values = pack.path(c, &.{ "lut", "possible_values" }) orelse continue;
        if (name != .string or !std.mem.eql(u8, name.string, "voice_name") or values != .array) continue;
        const default = pack.path(c, &.{ "lut", "default_value" }) orelse std.json.Value.null;
        for ([_]bool{ true, false }) |first| for (values.array.items) |x| {
            if (x == .string and first == (default == .string and std.mem.eql(u8, x.string, default.string))) out.voice(out.ctx, .of(x.string));
        };
    }
}
pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return bill.safetensorsIn(dir, "") *| 3 +| (16 << 20);
}
pub fn billRequest(_: *const abi.PackDir, _: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return 48 << 20;
}
