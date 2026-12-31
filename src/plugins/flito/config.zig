//! FLiTo's claims, caps, bills, and pack configuration: strictly MLX-free
//! (discovery and admission run these with no device).

const std = @import("std");
const abi = @import("../../abi/media.zig");
const pack_claims = @import("../../sdk/media/pack_claims.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "flito",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"apple/FLiTo"},
};

pub const modality: abi.Modality = .mesh;

pub const model_types = [_][]const u8{"flito"};

/// Generator weights required for any FLiTo pack.
pub const required_file = "generator.safetensors";

pub const DEFAULT_LATENT_MEAN: f32 = 0.0661;
pub const DEFAULT_LATENT_STD: f32 = 1.6464;
pub const DEFAULT_IMAGE_SIZE: u32 = 518;
pub const MAX_STEPS: u32 = 64;

pub const Arch = enum {
    dit_imf,
    dit,

    pub fn defaultSteps(self: Arch) u32 {
        return switch (self) {
            .dit_imf => 1,
            .dit => 4,
        };
    }

    pub fn defaultTEps(self: Arch) f32 {
        return switch (self) {
            .dit_imf => 0.0,
            .dit => 1e-4,
        };
    }
};

/// Structural and sampling parameters parsed from a pack's `config.json`.
/// Defaults match released `apple/FLiTo` `flito_1step`; synthetic conformance
/// fixtures override structural dimensions explicitly.
pub const PackConfig = struct {
    arch: Arch = .dit_imf,
    steps: u32 = 1,
    t_eps: f32 = 0.0,
    latent_mean: f32 = DEFAULT_LATENT_MEAN,
    latent_std: f32 = DEFAULT_LATENT_STD,
    has_mesh_decoder: bool = false,
    has_ft_voxel: bool = false,
    has_pos_proj: bool = false,

    // DINOv2 ViT-L/14 reg4 condition encoder.
    dino_embed_dim: u32 = 1024,
    dino_heads: u32 = 16,
    dino_blocks: u32 = 24,
    dino_num_registers: u32 = 4,
    dino_mlp_ratio: f32 = 4.0,
    dino_patch_size: u32 = 14,
    dino_image_size: u32 = DEFAULT_IMAGE_SIZE,
    dino_layer_indices: [4]u32 = .{ 4, 11, 17, 23 },

    // Generator DiT.
    num_latents: u32 = 8192,
    latent_dim: u32 = 32,
    dit_hidden_size: u32 = 1536,
    dit_heads: u32 = 24,
    dit_blocks: u32 = 30,
    dit_cond_dim: u32 = 5120,
    dit_learnable_dim: u32 = 1024,

    // Voxel + Gaussian + Mesh decoders.
    voxel_res: u32 = 64,
    voxel_hidden_dim: u32 = 512,
    voxel_heads: u32 = 8,
    voxel_blocks: u32 = 4,
    gs_hidden_dim: u32 = 512,
    gs_heads: u32 = 8,
    gs_blocks: u32 = 6,
    gs_per_voxel: u32 = 64,
    gs_sh_degree: u32 = 3,
    mesh_heads: u32 = 16,

    /// Parse `config.json` bytes into a `PackConfig`. Unknown fields are ignored.
    pub fn parse(a: std.mem.Allocator, json_bytes: []const u8) !PackConfig {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json_bytes, .{});
        if (root != .object) return error.InvalidConfig;
        const obj = root.object;

        var cfg: PackConfig = .{};
        if (getStr(obj, "arch")) |s| {
            if (std.mem.eql(u8, s, "dit_imf")) {
                cfg.arch = .dit_imf;
            } else if (std.mem.eql(u8, s, "dit")) {
                cfg.arch = .dit;
            } else return error.InvalidConfig;
        }
        cfg.steps = cfg.arch.defaultSteps();
        cfg.t_eps = cfg.arch.defaultTEps();

        if (getU32(obj, "steps")) |v| cfg.steps = v;
        if (getF32(obj, "t_eps")) |v| cfg.t_eps = v;
        if (getF32(obj, "latent_mean")) |v| cfg.latent_mean = v;
        if (getF32(obj, "latent_std")) |v| cfg.latent_std = v;
        if (getBool(obj, "has_mesh_decoder")) |v| cfg.has_mesh_decoder = v;
        if (getBool(obj, "has_ft_voxel")) |v| cfg.has_ft_voxel = v;
        if (getBool(obj, "has_pos_proj")) |v| cfg.has_pos_proj = v;

        if (getU32(obj, "dino_embed_dim")) |v| cfg.dino_embed_dim = v;
        if (getU32(obj, "dino_heads")) |v| cfg.dino_heads = v;
        if (getU32(obj, "dino_blocks")) |v| cfg.dino_blocks = v;
        if (getU32(obj, "dino_num_registers")) |v| cfg.dino_num_registers = v;
        if (getF32(obj, "dino_mlp_ratio")) |v| cfg.dino_mlp_ratio = v;
        if (getU32(obj, "dino_patch_size")) |v| cfg.dino_patch_size = v;
        if (getU32(obj, "dino_image_size")) |v| cfg.dino_image_size = v;
        if (obj.get("dino_layer_indices")) |arr_val| {
            if (arr_val != .array or arr_val.array.items.len != 4) return error.InvalidConfig;
            for (arr_val.array.items, 0..) |item, i| {
                if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) return error.InvalidConfig;
                cfg.dino_layer_indices[i] = @intCast(item.integer);
            }
        }

        if (getU32(obj, "num_latents")) |v| cfg.num_latents = v;
        if (getU32(obj, "latent_dim")) |v| cfg.latent_dim = v;
        if (getU32(obj, "dit_hidden_size")) |v| cfg.dit_hidden_size = v;
        if (getU32(obj, "dit_heads")) |v| cfg.dit_heads = v;
        if (getU32(obj, "dit_blocks")) |v| cfg.dit_blocks = v;
        if (getU32(obj, "dit_cond_dim")) |v| cfg.dit_cond_dim = v;
        if (getU32(obj, "dit_learnable_dim")) |v| cfg.dit_learnable_dim = v;

        if (getU32(obj, "voxel_res")) |v| cfg.voxel_res = v;
        if (getU32(obj, "voxel_hidden_dim")) |v| cfg.voxel_hidden_dim = v;
        if (getU32(obj, "voxel_heads")) |v| cfg.voxel_heads = v;
        if (getU32(obj, "voxel_blocks")) |v| cfg.voxel_blocks = v;
        if (getU32(obj, "gs_hidden_dim")) |v| cfg.gs_hidden_dim = v;
        if (getU32(obj, "gs_heads")) |v| cfg.gs_heads = v;
        if (getU32(obj, "gs_blocks")) |v| cfg.gs_blocks = v;
        if (getU32(obj, "gs_per_voxel")) |v| cfg.gs_per_voxel = v;
        if (getU32(obj, "gs_sh_degree")) |v| cfg.gs_sh_degree = v;
        if (getU32(obj, "mesh_heads")) |v| cfg.mesh_heads = v;

        try cfg.validate();
        return cfg;
    }

    /// Verify structural invariants so malformed configs fail cleanly instead of panicking at load.
    pub fn validate(self: PackConfig) !void {
        if (self.steps == 0 or self.steps > MAX_STEPS) return error.InvalidConfig;
        if (!std.math.isFinite(self.t_eps) or self.t_eps < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.latent_mean)) return error.InvalidConfig;
        if (!std.math.isFinite(self.latent_std) or self.latent_std <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.dino_mlp_ratio) or self.dino_mlp_ratio <= 0.0) return error.InvalidConfig;

        if (self.dino_patch_size == 0 or self.dino_image_size == 0) return error.InvalidConfig;
        if (self.dino_image_size % self.dino_patch_size != 0) return error.InvalidConfig;
        if (self.dino_embed_dim == 0 or self.dino_heads == 0 or self.dino_blocks == 0) return error.InvalidConfig;
        if (self.dino_embed_dim % self.dino_heads != 0) return error.InvalidConfig;
        for (self.dino_layer_indices) |idx| {
            if (idx >= self.dino_blocks) return error.InvalidConfig;
        }

        if (self.num_latents == 0 or self.latent_dim == 0) return error.InvalidConfig;
        if (self.dit_hidden_size == 0 or self.dit_heads == 0 or self.dit_blocks == 0) return error.InvalidConfig;
        if (self.dit_hidden_size % self.dit_heads != 0) return error.InvalidConfig;

        if (self.voxel_res == 0) return error.InvalidConfig;
        if (self.voxel_hidden_dim < 4 or self.voxel_heads == 0) return error.InvalidConfig;
        if (self.voxel_hidden_dim % self.voxel_heads != 0) return error.InvalidConfig;

        if (self.gs_hidden_dim == 0 or self.gs_heads == 0 or self.gs_per_voxel == 0 or self.mesh_heads == 0) return error.InvalidConfig;
        if (self.gs_hidden_dim % self.gs_heads != 0) return error.InvalidConfig;
        if (self.gs_hidden_dim % self.mesh_heads != 0) return error.InvalidConfig;
    }

    /// Read and parse `<dir>/config.json`.
    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8) !PackConfig {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
        defer a.free(bytes);
        return parse(a, bytes);
    }
};

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return null;
    return @intCast(v.integer);
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "flito")) return .by_type;
    if (mt.len == 0 and pack_claims.jsonStringIs(dir, "config.json", &.{"model_type"}, "flito")) return .by_marker;
    return .no;
}

/// One image to a 3D Gaussian splat or vertex-colored SDF mesh; no edit or LoRA.
pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

fn packBytes(dir: *const abi.PackDir) u64 {
    var total: u64 = 0;
    for ([_][]const u8{
        "generator.safetensors",
        "dinov2.safetensors",
        "gs_decoder.safetensors",
        "mesh_decoder.safetensors",
        "birefnet.safetensors",
    }) |f| {
        total += dir.fileBytes(f);
    }
    return total;
}

/// Resident weight bytes plus load headroom. Always > 0 when a pack is present.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const w = packBytes(dir);
    return if (w == 0) 0 else w + w / 8 + (1 << 30);
}

/// Activation headroom on top of resident weights (9662-token DiT + voxel/GS decoders).
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 6 << 30;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

test "flito config: claims by model_type or marker" {
    const rel: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"flito\",\"arch\":\"dit_imf\"}" }} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.{}, &rel.packDir()));
    try testing.expectEqual(abi.Claim.by_type, claims(.of("flito"), &rel.packDir()));
    const other: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"idol\"}" }} };
    try testing.expectEqual(abi.Claim.no, claims(.{}, &other.packDir()));
    const none: fixture.MemDir = .{ .files = &.{} };
    try testing.expectEqual(abi.Claim.no, claims(.{}, &none.packDir()));
}

test "flito config: PackConfig parses defaults, arch overrides, and synthetic dims" {
    const imf = try PackConfig.parse(testing.allocator, "{\"model_type\":\"flito\"}");
    try testing.expectEqual(Arch.dit_imf, imf.arch);
    try testing.expectEqual(@as(u32, 1), imf.steps);
    try testing.expectApproxEqAbs(@as(f32, 0.0), imf.t_eps, 1e-6);
    try testing.expectApproxEqAbs(DEFAULT_LATENT_MEAN, imf.latent_mean, 1e-6);
    try testing.expectApproxEqAbs(DEFAULT_LATENT_STD, imf.latent_std, 1e-6);
    try testing.expectEqual(@as(u32, 8192), imf.num_latents);

    const dit = try PackConfig.parse(testing.allocator, "{\"arch\":\"dit\",\"has_mesh_decoder\":true,\"has_pos_proj\":true,\"mesh_heads\":16,\"dino_embed_dim\":32,\"num_latents\":16,\"dino_layer_indices\":[0,1,2,3]}");
    try testing.expectEqual(Arch.dit, dit.arch);
    try testing.expectEqual(@as(u32, 4), dit.steps);
    try testing.expectApproxEqAbs(@as(f32, 1e-4), dit.t_eps, 1e-7);
    try testing.expect(dit.has_mesh_decoder);
    try testing.expect(dit.has_pos_proj);
    try testing.expectEqual(@as(u32, 16), dit.mesh_heads);
    try testing.expectEqual(@as(u32, 32), dit.dino_embed_dim);
    try testing.expectEqual(@as(u32, 16), dit.num_latents);
    try testing.expectEqual([4]u32{ 0, 1, 2, 3 }, dit.dino_layer_indices);

    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"arch\":\"unknown\"}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_layer_indices\":[0,1]}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_layer_indices\":[0,1,-2,3]}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_blocks\":4,\"dino_layer_indices\":[0,1,2,4]}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"steps\":0}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"steps\":65}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_image_size\":519,\"dino_patch_size\":14}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_embed_dim\":32,\"dino_heads\":6}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dit_hidden_size\":128,\"dit_heads\":3}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"voxel_hidden_dim\":2,\"voxel_heads\":1}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"voxel_hidden_dim\":16,\"voxel_heads\":3}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"gs_hidden_dim\":32,\"gs_heads\":0}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"gs_hidden_dim\":32,\"mesh_heads\":6}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"dino_mlp_ratio\":0}"));
    try testing.expectError(error.InvalidConfig, PackConfig.parse(testing.allocator, "{\"latent_std\":0}"));
}

test "flito config: billLoad and billRequest" {
    const dir: fixture.MemDir = .{ .files = &.{.{ .name = "generator.safetensors", .bytes = "01234567" }} };
    try testing.expect(billLoad(&dir.packDir(), &.{}) > 0);
    try testing.expectEqual(@as(u64, 6 << 30), billRequest(&dir.packDir(), &.{}, .of("{}")));
}
