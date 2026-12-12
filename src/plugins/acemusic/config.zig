//! ACE-Music-V1-Flash's claims, caps and bills, MLX-free. The pack is the published repo as is
//! (huggingface.co/ACE-Music/ACE-Music-V1-Flash): no `model_type`, claimed by its root config.json's
//! `"model": "ace-music-v1-flash"`; the music route; the three resident parts (the looped LM quantized at load,
//! the DiT, the decoder in FP16) plus a 30 s song's working set at load, each request's own length after.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const pack_bytes = @import("../../sdk/media/pack_bytes.zig");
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

/// A song's working set beyond the weights at any length: one FP16 decoder chunk at its widest map, the DiT's fixed
/// buffers and the LM's caches, which stay small.
pub const request_base_bytes: u64 = 3 * 1024 * 1024 * 1024;
/// What each second adds: the DiT's activations over 25 more frames, the attention scores' chunks growing with the
/// frames (~2.3 GB more at the 600 s cap).
pub const request_bytes_per_second: u64 = 4 * 1024 * 1024;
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

// Both text towers pack their embeddings and projections in groups of 64:
// 128 bytes of bf16 become 32 bytes of weights and two bf16 parameters.
fn textSavings(dir: *const abi.PackDir) u64 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const buf = a.alloc(u8, 1 << 20) catch return 0;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(required_file), buf.ptr, buf.len, &len).isOk()) return 0;
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, buf[0..len], .{}) catch return 0;
    if (h != .object) return 0;
    var saved: u64 = 0;
    var it = h.object.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (!std.mem.startsWith(u8, key, "prompt_encoder.") and !std.mem.startsWith(u8, key, "lyrics_encoder.")) continue;
        if (!std.mem.endsWith(u8, key, ".weight") or e.value_ptr.* != .object) continue;
        const dt = e.value_ptr.object.get("dtype") orelse continue;
        const sh = e.value_ptr.object.get("shape") orelse continue;
        if (dt != .string or !std.mem.eql(u8, dt.string, "BF16") or sh != .array or sh.array.items.len != 2) continue;
        const rows, const cols = sh.array.items[0..2].*;
        if (rows != .integer or cols != .integer or rows.integer <= 0 or cols.integer <= 0 or @mod(cols.integer, 64) != 0) continue;
        const groups: u64 = @intCast(@divExact(cols.integer, 64));
        saved +|= @as(u64, @intCast(rows.integer)) *| groups *| (128 - 36);
    }
    return saved;
}

/// Preflight counts the drafter independently: only the loader can verify which tables match.
pub fn residentBytes(dir: *const abi.PackDir, m: *const abi.Machine) u64 {
    const lm = bill.safetensorsIn(dir, "lm");
    const stored = bill.safetensorsIn(dir, "dit");
    const dit = if (m.w8a8) pack_bytes.int8Resident(dir, required_file) orelse stored else stored;
    const dec = bill.safetensorsIn(dir, "decoder");
    if (lm == 0 or stored == 0 or dec == 0) return 0; // unknown dir: never block
    const saved = textSavings(dir);
    return (lm + bill.safetensorsIn(dir, "drafter")) / 32 * 9 + (if (saved < dit) dit - saved else dit) + dec / 2;
}

/// The weights plus a 30 s song's working set; each request bills its own length (`billRequest`).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    const resident = residentBytes(dir, m);
    if (resident == 0) return 0;
    return resident + workingSet(LOAD_SECONDS);
}

/// The request's whole peak: the weights plus its song's working set, at the cap when the model picks the length
/// (or when the body is not one the route takes, which it refuses anyway).
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    const resident = residentBytes(dir, m);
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
const tensors = @import("../../sdk/testing/tensors.zig");

test "acemusic config: text towers bill packed rows independently of backbone W8A8" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var dit = tensors.Tensors.init(arena.allocator(), 1);
    try dit.rand("model.transformer.layers.0.mlp.up_proj.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    try dit.rand("model.transformer.layers.0.linear_attn.conv1d.weight", .{}, &.{ 64, 1, 4 }, .BF16, 1);
    try dit.rand("prompt_encoder.transformer.layers.0.mlp.up_proj.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    try dit.rand("lyrics_encoder.embed_tokens.weight", .{}, &.{ 32, 128 }, .BF16, 1);
    try dit.rand("lyrics_encoder.transformer.layers.0.linear_attn.conv1d.weight", .{}, &.{ 64, 1, 4 }, .BF16, 1);
    try dit.rand("prompt_encoder.transformer.layers.0.mlp.down_proj.weight", .{}, &.{ 64, 96 }, .BF16, 1);
    const dit_bytes = try dit.bytes();
    const lm: [3200]u8 = @splat('x');
    const dec: [70]u8 = @splat('z');
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "lm/model.safetensors", .bytes = &lm },
        .{ .name = "dit/weights.safetensors", .bytes = dit_bytes },
        .{ .name = "decoder/weights.safetensors", .bytes = &dec },
    } };
    const dir = mem.packDir();
    const off = residentBytes(&dir, &.{});
    try testing.expectEqual(@as(u64, 3200 / 32 * 9 + dit_bytes.len - (64 * 256 + 32 * 128) / 64 * (128 - 36) + 35), off);
    // The one backbone projection (32 KiB of bf16) becomes 64x256 int8 + 4 bytes per row.
    try testing.expectEqual(off - 64 * 256 * 2 + 64 * 256 + 4 * 64, residentBytes(&dir, &.{ .w8a8 = true }));
}

test "acemusic config: the published repo is claimed by its marker, another configless pack is not" {
    const ours: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model\": \"ace-music-v1-flash\", \"components\": {}}" }} };
    const other: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model\": \"something-else\"}" }} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(""), &ours.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of(""), &other.packDir()));
    try testing.expectEqual(abi.Claim.by_type, claims(.of("acemusic"), &other.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("acestep"), &ours.packDir()));
}

test "acemusic config: the load bills the 4-bit LM and drafter and a 30 s song; a request bills its own length, the cap without one" {
    const lm: [3200]u8 = @splat('x');
    const draft: [640]u8 = @splat('w');
    const dit: [500]u8 = @splat('y');
    const dec: [70]u8 = @splat('z');
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "lm/model.safetensors", .bytes = &lm },
        .{ .name = "dit/weights.safetensors", .bytes = &dit },
        .{ .name = "decoder/weights.safetensors", .bytes = &dec },
        .{ .name = "drafter/model.safetensors", .bytes = &draft },
    } };
    const dir = mem.packDir();
    const resident: u64 = (3200 + 640) / 32 * 9 + 500 + 35;
    try testing.expectEqual(resident, residentBytes(&dir, &.{}));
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
