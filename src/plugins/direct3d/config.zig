//! Direct3D-V3's claims, caps and bills: MLX-free (discovery and admission run them with no device). The pack's
//! `model_index.json` names the pipeline (its root `config.json` only points there).

const std = @import("std");
const abi = @import("../../abi/media.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "direct3d",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"wushuang98/Direct3D-V3-1.1"},
};

pub const modality: abi.Modality = .mesh;

pub const model_types = [_][]const u8{"direct3d_v3"};

/// The first stage's weights: the cascade cannot start without them.
pub const required_file = "shape_transformers_512/model.safetensors";

pub const DEFAULT_RESOLUTION: u32 = 1024;
const CLASS = "Direct3DV3Pipeline";

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, model_types[0])) return .by_type;
    if (mt.len == 0 and pack_claims.modelIndexClassIs(dir, CLASS)) return .by_marker;
    return .no;
}

/// A photo and a mesh to a refined GLB; no edit, guidance knob or LoRA on the shared controls.
pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

/// A stage's fixed MLX peak: its bf16 transformer, the conditioning and the cross-attention keys.
const BASE_BYTES: u64 = 9 << 29;
/// What each patch token adds (measured on a figure at 512, 1024 and 1536: the skip stack is a third of it).
const BYTES_PER_TOKEN: u64 = 120 << 10;

/// Patch tokens a stage runs at most: the reference's 180k at 1536, tighter below so the cheaper levels bill less.
/// A mesh with more is scaled down inside the grid until it fits, as the reference does at its own cap.
pub fn maxTokens(resolution: u32) usize {
    return switch (resolution) {
        512 => 30_000,
        1024 => 90_000,
        else => 180_000,
    };
}

/// A request's MLX peak: its last stage's weights and most tokens (stages run one at a time, each smaller).
pub fn peakBytes(resolution: u32) u64 {
    return BASE_BYTES + maxTokens(resolution) * BYTES_PER_TOKEN;
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    if (!dir.has("model_index.json")) return 0; // unknown pack: never block
    return peakBytes(DEFAULT_RESOLUTION);
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m };
    return peakBytes(resolutionOf(body.slice()));
}

/// The body's `resolution` (the default when absent or not a whole number).
pub fn resolutionOf(body: []const u8) u32 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return DEFAULT_RESOLUTION;
    const r = if (v == .object) v.object.get("resolution") else null;
    if (r == null or r.? != .integer or r.?.integer < 0 or r.?.integer > std.math.maxInt(u32)) return DEFAULT_RESOLUTION;
    return @intCast(r.?.integer);
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "direct3d config: model_index.json's class claims the pack; the bill follows the resolution" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "model_index.json", .bytes = "{\"_class_name\":\"Direct3DV3Pipeline\"}" }} };
    const d = mem.packDir();
    try testing.expectEqual(abi.Claim.by_marker, claims(.{}, &d));
    try testing.expectEqual(abi.Claim.by_type, claims(.of("direct3d_v3"), &d));
    const other: fixture.MemDir = .{ .files = &.{.{ .name = "model_index.json", .bytes = "{\"_class_name\":\"FluxPipeline\"}" }} };
    try testing.expectEqual(abi.Claim.no, claims(.{}, &other.packDir()));
    const m: abi.Machine = .{};
    try testing.expectEqual(peakBytes(1024), billLoad(&d, &m));
    try testing.expectEqual(peakBytes(1536), billRequest(&d, &m, .of("{\"resolution\":1536}")));
    try testing.expectEqual(peakBytes(1024), billRequest(&d, &m, .of("{}")));
}
