//! ACE-Music-V1-Flash's claims, caps and bills, MLX-free. The pack is the published repo as is
//! (huggingface.co/ACE-Music/ACE-Music-V1-Flash): no `model_type`, claimed by its root config.json's
//! `"model": "ace-music-v1-flash"`; the music route; the three resident parts (the looped LM quantized at load,
//! the DiT, the decoder in FP16) plus a 30 s song's working set at load, each request's own length after.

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

/// A song's working set beyond the weights, measured on an 8 GB M1 (footprint over the loaded engine): ~3 GB for 30 s
/// and for 40 s alike. The LM's caches stay small at these lengths; the DiT's activations and one FP16 decoder chunk
/// at its widest map set the peak, and the decoder's is the same for any length.
pub const request_base_bytes: u64 = 3 * 1024 * 1024 * 1024;
/// What each second adds: the DiT's activations over 25 more frames (the 16-head GDN and the attention scores in
/// chunks), ~6 GB over the 15000 frames of the 600 s cap.
pub const request_bytes_per_second: u64 = 10 * 1024 * 1024;
/// The shortest song the model picks for itself, the length the load bills.
pub const LOAD_SECONDS = 30;

/// The working set of a `seconds`-long song.
pub fn workingSet(seconds: u64) u64 {
    return request_base_bytes + @min(seconds, MAX_SECONDS) * request_bytes_per_second;
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .music = true } };
}

/// The parts this engine keeps, not the repo's other LM exports or the draft model: the LM's checkpoint at 4 bits
/// (quantized at load in groups of 64, 4.5 bits a weight; the bf16 source is freed layer by layer), the DiT as
/// stored, the decoder's f32 weights at half in FP16. Measured: 6.8 GB tracked once loaded.
pub fn residentBytes(dir: *const abi.PackDir) u64 {
    const lm = bill.safetensorsIn(dir, "lm");
    const dit = bill.safetensorsIn(dir, "dit");
    const dec = bill.safetensorsIn(dir, "decoder");
    if (lm == 0 or dit == 0 or dec == 0) return 0; // unknown dir: never block
    return lm / 32 * 9 + dit + dec / 2;
}

/// The weights plus a 30 s song's working set; each request bills its own length (`billRequest`).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const resident = residentBytes(dir);
    if (resident == 0) return 0;
    return resident + workingSet(LOAD_SECONDS);
}

/// The request's whole peak: the weights plus its song's working set, at the cap when the model picks the length
/// (or when the body is not one the route takes, which it refuses anyway).
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = m;
    const resident = residentBytes(dir);
    if (resident == 0) return 0;
    return resident + workingSet(requestSeconds(body.slice()));
}

/// The body's `duration_seconds`, rounded up; else the cap.
fn requestSeconds(body: []const u8) u64 {
    var buf: [1 << 16]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), body, .{}) catch return MAX_SECONDS;
    if (v != .object) return MAX_SECONDS;
    const d = v.object.get("duration_seconds") orelse return MAX_SECONDS;
    const f: f64 = switch (d) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => return MAX_SECONDS,
    };
    if (!(f >= MIN_SECONDS and f <= MAX_SECONDS)) return MAX_SECONDS;
    return @intFromFloat(@ceil(f));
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

test "acemusic config: the load bills the 4-bit LM and a 30 s song; a request bills its own length, the cap without one" {
    const lm = "x" ** 3200;
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "lm/model.safetensors", .bytes = lm },
        .{ .name = "dit/weights.safetensors", .bytes = "y" ** 500 },
        .{ .name = "decoder/weights.safetensors", .bytes = "z" ** 70 },
    } };
    const dir = mem.packDir();
    const resident: u64 = 3200 / 32 * 9 + 500 + 35;
    try testing.expectEqual(resident, residentBytes(&dir));
    try testing.expectEqual(resident + request_base_bytes + 30 * request_bytes_per_second, billLoad(&dir, &.{}));
    try testing.expectEqual(resident + workingSet(46), billRequest(&dir, &.{}, .of("{\"prompt\":\"p\",\"duration_seconds\":45.5}")));
    try testing.expectEqual(resident + workingSet(MAX_SECONDS), billRequest(&dir, &.{}, .of("{\"prompt\":\"p\"}")));
    try testing.expectEqual(resident + workingSet(MAX_SECONDS), billRequest(&dir, &.{}, .of("{\"duration_seconds\":\"60\"}")));
    try testing.expect(billRequest(&dir, &.{}, .of("{\"duration_seconds\":5}")) < billLoad(&dir, &.{}));
    // An unknown dir never blocks.
    const empty: fixture.MemDir = .{ .files = &.{} };
    try testing.expectEqual(@as(u64, 0), billLoad(&empty.packDir(), &.{}));
    try testing.expectEqual(@as(u64, 0), billRequest(&empty.packDir(), &.{}, .of("{}")));
}
