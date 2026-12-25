//! Qwen3-TTS's claims, caps and bills, MLX-free: a `qwen3_tts` config.json, complete once the speech tokenizer's
//! decoder lands; the speech route; the talker, predictor and codec decoder all resident.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "qwen3_tts",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"},
};

pub const modality: abi.Modality = .audio;

pub const model_types = [_][]const u8{"qwen3_tts"};

pub const claims = sdk.mediaClaimsByType(&model_types);

/// No completeness marker: the pack counts as discovered (legacy had none).
pub const required_file = "";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .speech = true } };
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return bill.safetensorsIn(dir, "");
}

/// What encoding a clip takes at its peak, a byte of the body (base64 PCM16, 3/8 of a sample): ~62 MB a second of clip.
const clip_peak_per_byte = 970;

/// What encoding `body`'s clip takes: only a transcript clone encodes one, at most 30 s of it.
pub fn clipPeak(body: []const u8) u64 {
    if (std.mem.indexOf(u8, body, "\"ref_text\"") == null) return 0;
    return @as(u64, @min(body.len, 30 * 64000)) * clip_peak_per_byte;
}

/// The load bill covers a job, but for a transcript clone: that one may encode its clip.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    const clip = clipPeak(body.slice());
    return if (clip == 0) 0 else billLoad(dir, m) + clip;
}

const fixture = @import("../../sdk/testing/fixture.zig");

test "qwen3_tts bills: a transcript clone adds its clip's encode, up to the longest clip" {
    const none: fixture.MemDir = .{ .files = &.{} };
    const dir = none.packDir();
    const m: abi.Machine = .{};
    const load = billLoad(&dir, &m);
    try std.testing.expectEqual(0, billRequest(&dir, &m, .of("{\"input\":\"hi\",\"ref_audio\":\"AAAA\"}")));
    const body = "{\"input\":\"hi\",\"ref_audio\":\"AAAA\",\"ref_text\":\"so\"}";
    try std.testing.expectEqual(load + body.len * clip_peak_per_byte, billRequest(&dir, &m, .of(body)));
    const long = body ++ @as([1 << 21]u8, @splat(' '));
    try std.testing.expectEqual(load + 30 * 64000 * clip_peak_per_byte, billRequest(&dir, &m, .of(long)));
}
