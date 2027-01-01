//! Qwen3-TTS's claims, caps and bills, MLX-free: a `qwen3_tts` config.json, complete once the speech tokenizer's
//! decoder lands; the speech route; the talker, predictor and codec decoder all resident.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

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

/// `tts_model_type`: what sets the voice (a reference clip, a built-in speaker, a description).
pub const Kind = enum { base, custom_voice, voice_design };

pub const default_codec_vocab = 3072;
/// The most names read from one of the talker's tables, and the longest.
pub const max_names = 32;
pub const max_name_len = 24;

/// The names one of `talker_config`'s tables (`spk_id`, `codec_language_id`) gives to codec ids inside the
/// vocabulary. A dialect among the languages is its speaker's own, not a request's to name, and is left out.
pub const CodecNames = struct {
    it: std.json.ObjectMap.Iterator,
    vocab: i64,
    left: usize = max_names,
    languages: bool,

    pub fn of(talker: std.json.ObjectMap, table_name: []const u8, vocab: i64) ?CodecNames {
        const t = talker.get(table_name) orelse return null;
        if (t != .object) return null;
        return .{ .it = t.object.iterator(), .vocab = vocab, .languages = std.mem.eql(u8, table_name, "codec_language_id") };
    }

    pub fn next(self: *CodecNames) ?struct { name: []const u8, id: i32 } {
        while (self.left > 0) {
            const kv = self.it.next() orelse return null;
            const name = kv.key_ptr.*;
            const id = kv.value_ptr.*;
            if (id != .integer or id.integer < 0 or id.integer >= self.vocab or name.len > max_name_len) continue;
            if (self.languages and std.mem.indexOf(u8, name, "dialect") != null) continue;
            self.left -= 1;
            return .{ .name = name, .id = @intCast(id.integer) };
        }
        return null;
    }
};

pub fn speechInfo(dir: *const abi.PackDir, out: *abi.SpeechInfo) callconv(.c) void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = pack_claims.readJson(arena.allocator(), dir, "config.json") orelse return;
    const type_name = pack_claims.path(v, &.{"tts_model_type"}) orelse std.json.Value.null;
    const kind = if (type_name == .string) std.meta.stringToEnum(Kind, type_name.string) orelse .base else .base;
    out.clones = kind == .base and pack_claims.shardsName(dir, "", "speaker_encoder.fc.weight");
    const talker = pack_claims.path(v, &.{"talker_config"}) orelse return;
    if (talker != .object) return;
    const size = talker.object.get("vocab_size") orelse std.json.Value.null;
    const vocab = if (size == .integer) size.integer else default_codec_vocab;
    if (kind == .custom_voice) if (CodecNames.of(talker.object, "spk_id", vocab)) |speakers| {
        var names = speakers;
        while (names.next()) |n| out.voice(out.ctx, .of(n.name));
    };
    if (CodecNames.of(talker.object, "codec_language_id", vocab)) |languages| {
        var names = languages;
        while (names.next()) |n| out.language(out.ctx, .of(n.name));
    }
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
