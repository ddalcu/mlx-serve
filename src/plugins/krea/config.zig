//! Krea 2's claims, caps and bills: MLX-free (discovery and admission run them with no device). The pack is
//! assembled with a synthesized config.json: `krea2_turbo`, or `krea2_raw` for the undistilled base.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const pack_bytes = @import("../../sdk/media/pack_bytes.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "krea",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{ "krea/Krea-2-Turbo", "krea/Krea-2-Raw" },
};

pub const modality: abi.Modality = .image;

pub const model_types = [_][]const u8{ "krea2_turbo", "krea2_raw" };

/// No marker (as discovery has always treated these packs).
pub const required_file = "";

pub const max_dim = 2048;
/// The encoder's tapped layers: one `cond_weights` value each.
pub const cond_weight_count = 12;
/// The turbo checkpoint's step count when the request names none.
pub const default_steps = 4;
/// Raw's reference run: 52 steps at Krea's `cfg` 3.5, which is `guidance_scale` 4.5 here (Krea blends
/// `cond + cfg·(cond − uncond)`, ours `uncond + scale·(cond − uncond)`, so 1.0 is off).
pub const raw_steps: u32 = 52;
pub const raw_guidance = 4.5;

pub const Defaults = struct { steps: u32, guidance: f32 };

/// What a job runs when the request names no `steps` or `guidance_scale`.
pub fn defaults(raw: bool) Defaults {
    return if (raw) .{ .steps = raw_steps, .guidance = raw_guidance } else .{ .steps = default_steps, .guidance = 1 };
}

pub fn isRaw(dir: *const abi.PackDir) bool {
    return pack_claims.jsonStringIs(dir, "config.json", &.{"model_type"}, "krea2_raw");
}

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = dir;
    return if (std.mem.startsWith(u8, model_type.slice(), "krea")) .by_type else .no;
}

/// Variation rides the VAE encoder; no edit training; only Raw takes `guidance_scale` (a `negative_prompt` acts only under it).
pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    const raw = isRaw(dir);
    out.* = .{
        .img2img = pack_claims.shardsName(dir, "vae", "encoder.conv_in.weight"),
        .cond_weights = true,
        .guidance = raw,
        .default_guidance = defaults(raw).guidance,
        .max_dim = max_dim,
        .lora_arch = .of("krea2"),
    };
}

/// Whether the DiT's block linears load as MXFP8 copies.
pub const fp8 = pack_bytes.fitsMxfp8;

/// Everything stays resident; the DiT at its MXFP8 copy where `fp8` says so, else at its int8 size under `--w8a8`,
/// unless `--ane-image` keeps a quantized DiT packed for the ANE seam (a bf16 one converts as without it).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    if (fp8(dir, m)) return pack_bytes.residentMxfp8(dir);
    return pack_bytes.residentWeights(dir, m, !m.ane_image or !pack_bytes.ditQuantized(dir));
}

/// No per-request term: the load bill is the model's peak.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = dir;
    _ = m;
    _ = body;
    return 0;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "krea config: claimed by type, variation only with the VAE encoder" {
    const empty: fixture.MemDir = .{ .files = &.{} };
    const dir = empty.packDir();
    try testing.expectEqual(abi.Claim.by_type, claims(.of("krea2_turbo"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.of("flux2"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.{}, &dir));
    var c: abi.MediaCaps = .{};
    caps(&dir, &c);
    try testing.expect(!c.img2img and !c.edit and !c.guidance and c.cond_weights and c.max_dim == 2048);
}

test "krea config: a krea2_raw pack runs real CFG at Krea's scale" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"krea2_raw\"}" }} };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_type, claims(.of("krea2_raw"), &dir));
    var c: abi.MediaCaps = .{};
    caps(&dir, &c);
    try testing.expect(c.guidance and c.default_guidance == 4.5);
}

test "krea config: the bill is the MXFP8 copies' where they load" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var dit = @import("../../sdk/testing/tensors.zig").Tensors.init(arena.allocator(), 1);
    try dit.rand("blocks.0.attn.wq.weight", .{}, &.{ 64, 256 }, .BF16, 1);
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "transformer_bf16.safetensors", .bytes = try dit.bytes() }} };
    const dir = mem.packDir();
    const copies = pack_bytes.residentMxfp8(&dir);
    try testing.expectEqual(copies, billLoad(&dir, &.{ .mxfp8 = true, .gpu_working_set = copies * 2 }));
    try testing.expect(billLoad(&dir, &.{ .mxfp8 = true, .gpu_working_set = copies }) != copies);
}
