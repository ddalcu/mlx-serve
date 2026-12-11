//! ACE-Music-V1-Flash's claims, caps and bills, MLX-free. The pack is the published repo as is
//! (huggingface.co/ACE-Music/ACE-Music-V1-Flash): no `model_type`, claimed by its root config.json's
//! `"model": "ace-music-v1-flash"`; the music route; the three resident parts (the looped LM quantized at load,
//! the DiT, the decoder in FP16) plus the working set of a 10-minute song.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "acemusic",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"ACE-Music/ACE-Music-V1-Flash"},
};

pub const modality: abi.Modality = .audio;

/// The name a converted pack would carry; the published repo has none and is claimed by its marker.
pub const model_types = [_][]const u8{"acemusic"};

/// The root config.json's `model` value.
pub const marker = "ace-music-v1-flash";

/// The DiT's weights sort last of the parts the engine reads.
pub const required_file = "dit/weights.safetensors";

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "acemusic")) return .by_type;
    if (mt.len == 0 and pack_claims.jsonStringIs(dir, "config.json", &.{"model"}, marker)) return .by_marker;
    return .no;
}

pub const MAX_SECONDS = 600;
/// The shortest song a request may ask for (the model's own floor for a duration it picks is 30 s).
pub const MIN_SECONDS = 5;
pub const MAX_STEPS = 100;
pub const DEFAULT_STEPS = 15;
/// Characters of prompt + lyrics the LM's user turn holds.
pub const MAX_TEXT = 4096;

/// The working set at the 600 s cap, the stages one after another: the LM's 32 K/V caches over a 24576-token
/// context (8 full-attention visits x 2 KV heads x 256 x 2 x bf16, ~0.8 GB, plus the GDN states), then the DiT over
/// 15000 frames (~6 GB of activations with the 16-head GDN and the attention scores in chunks), then one FP16
/// decoder chunk (~2 GB at its widest map). Billed at the largest, with room for the sampler's latents.
pub const gen_buffer_bytes: u64 = 8 * 1024 * 1024 * 1024;

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .music = true } };
}

/// The parts this engine loads, not the repo's other LM exports or the draft model: the LM's checkpoint (its bf16
/// bytes are resident while each layer is quantized, then fall to a quarter), the DiT as stored, the decoder's f32
/// weights at half in FP16.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const lm = bill.safetensorsIn(dir, "lm");
    const dit = bill.safetensorsIn(dir, "dit");
    const dec = bill.safetensorsIn(dir, "decoder");
    if (lm == 0 or dit == 0 or dec == 0) return 0; // unknown dir: never block
    return lm + dit + dec / 2 + gen_buffer_bytes;
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 0;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "acemusic config: the published repo is claimed by its marker, another configless pack is not" {
    const ours: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model\": \"ace-music-v1-flash\", \"components\": {}}" }} };
    const other: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model\": \"something-else\"}" }} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(""), &ours.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of(""), &other.packDir()));
    try testing.expectEqual(abi.Claim.by_type, claims(.of("acemusic"), &other.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("acestep"), &ours.packDir()));
}
