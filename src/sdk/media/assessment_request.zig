//! Structural checks shared by the HTTP preflight and the media table. The full WAV is decoded only by the plugin.
const std = @import("std");

pub fn reject(o: std.json.ObjectMap) ?[]const u8 {
    const missing = "'audio' must be a nonempty base64 WAV";
    const audio = o.get("audio") orelse return missing;
    if (audio != .string or audio.string.len == 0) return missing;
    if (audio.string.len > 32 << 20) return "base64 WAV exceeds 32 MiB";
    var header: [12]u8 = undefined;
    if (audio.string.len < 60 or audio.string.len % 4 != 0) return missing;
    std.base64.standard.Decoder.decode(&header, audio.string[0..16]) catch return missing;
    if (!std.mem.eql(u8, header[0..4], "RIFF") or !std.mem.eql(u8, header[8..], "WAVE")) return missing;
    const bytes = std.base64.standard.Decoder.calcSizeForSlice(audio.string) catch return missing;
    if (std.mem.readInt(u32, header[4..8], .little) != bytes - 8) return "'audio' must contain a complete WAV";
    if (o.get("stream")) |v| if (v != .bool or v.bool) return "streaming is not supported for audio assessments";
    for (o.keys()) |key| {
        if (!std.mem.eql(u8, key, "model") and !std.mem.eql(u8, key, "audio") and !std.mem.eql(u8, key, "stream")) return "audio assessments take 'model' and 'audio' only";
    }
    return null;
}
