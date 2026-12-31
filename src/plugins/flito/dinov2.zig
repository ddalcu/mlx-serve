//! FLiTo image condition encoder: wraps `sdk/vision/dinov2.zig` (frozen `dinov2_vitl14_reg`)
//! and adds ONLY FLiTo's learnable RGBA patch branch (`patch_encoder.*`).
//! Mirrors `ml-flito/src/lito/mlx/models/spatial_dino.py`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const dinov2 = @import("../../sdk/vision/dinov2.zig");
const C = @import("common.zig");

const A = C.A;
const Scope = C.Scope;
const Weights = C.Weights;

pub const DinoCfg = struct {
    embed_dim: u32 = 1024,
    patch_size: u32 = 14,
    num_heads: u32 = 16,
    num_blocks: u32 = 24,
    num_register_tokens: u32 = 4,
    mlp_ratio: f32 = 4.0,
    ln_eps: f32 = 1e-6,
    concat_ln_eps: f32 = 1e-5,
    tap_layers: [4]u32 = .{ 4, 11, 17, 23 },
    num_taps: u32 = 4,
    learnable_in_channels: u32 = 4,
    learnable_out_channels: u32 = 1024,
    dino_use_cls: bool = true,
    dino_use_registers: bool = true,
    dino_normalize_concat_tokens: bool = true,
    learnable_model_first_transforms_rgb: bool = true,

    pub fn numExtraTokens(self: DinoCfg) u32 {
        return (if (self.dino_use_cls) @as(u32, 1) else 0) +
            (if (self.dino_use_registers) self.num_register_tokens else 0);
    }

    pub fn outDim(self: DinoCfg) u32 {
        return self.embed_dim * self.num_taps + self.learnable_out_channels;
    }

    fn backboneCfg(self: DinoCfg) dinov2.Cfg {
        var taps: [dinov2.MAX_TAPS]u32 = @splat(0);
        for (0..self.num_taps) |i| taps[i] = self.tap_layers[i];
        return .{
            .hidden = self.embed_dim,
            .layers = self.num_blocks,
            .heads = self.num_heads,
            .patch = self.patch_size,
            .image_size = 0, // allow arbitrary square/non-square grids matching pos_embed slice
            .mlp_hidden = @intFromFloat(@as(f64, @floatFromInt(self.embed_dim)) * @as(f64, self.mlp_ratio)),
            .num_register_tokens = self.num_register_tokens,
            .ln_eps = self.ln_eps,
            .concat_ln_eps = self.concat_ln_eps,
            .act_dtype = .float32,
            .layout = .fused_qkv,
            .apply_final_norm = false,
            .use_cls = self.dino_use_cls,
            .use_registers = self.dino_use_registers,
            .normalize_concat_tokens = self.dino_normalize_concat_tokens,
            .tap_layers = taps,
            .num_taps = self.num_taps,
            .eval_per_block = true,
        };
    }
};

pub const SpatialDino = struct {
    gpa: std.mem.Allocator,
    cfg: DinoCfg,
    backbone: dinov2.Encoder,

    // Learnable RGBA branch (`patch_encoder.*` from generator.safetensors)
    learnable_w: A, // OHWI [out_ch, patch_size, patch_size, 4]
    learnable_b: ?A,
    learnable_paddings: ?A, // (n_extra, out_ch)
    learnable_ln_w: ?A,
    learnable_ln_b: ?A,
    joint_ln_w: ?A,
    joint_ln_b: ?A,

    pub fn load(gpa: std.mem.Allocator, dino_w: *const Weights, gen_w: *const Weights, cfg: DinoCfg) !SpatialDino {
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        var backbone = try dinov2.Encoder.load(gpa, dino_w, cfg.backboneCfg(), s);
        errdefer backbone.deinit();
        return .{
            .gpa = gpa,
            .cfg = cfg,
            .backbone = backbone,
            .learnable_w = try C.getW(gen_w, "patch_encoder.learnable_model.weight", .{}),
            .learnable_b = C.getOptW(gen_w, "patch_encoder.learnable_model.bias", .{}),
            .learnable_paddings = C.getOptW(gen_w, "patch_encoder.learnable_paddings", .{}),
            .learnable_ln_w = C.getOptW(gen_w, "patch_encoder.learnable_linear_layernorm.weight", .{}),
            .learnable_ln_b = C.getOptW(gen_w, "patch_encoder.learnable_linear_layernorm.bias", .{}),
            .joint_ln_w = C.getOptW(gen_w, "patch_encoder.learnable_joint_layernorm.weight", .{}),
            .joint_ln_b = C.getOptW(gen_w, "patch_encoder.learnable_joint_layernorm.bias", .{}),
        };
    }

    pub fn deinit(self: *SpatialDino) void {
        self.backbone.deinit();
    }

    /// Encode premultiplied RGB `(1, H, W, 3)` and alpha `(1, H, W, 1)` in `[0, 1]` (NHWC).
    /// Returns a newly owned fp32 handle `(1, n_extra + ph*pw, out_dim)` that caller frees.
    pub fn forward(self: *const SpatialDino, stream: C.Stream, rgb_premul_nhwc: A, alpha_nhwc: A) !A {
        var sc = Scope.init(self.gpa, stream);
        defer sc.deinit();

        const rgb_f = try C.asDtype(&sc, rgb_premul_nhwc, .float32);
        const alpha_f = try C.asDtype(&sc, alpha_nhwc, .float32);
        const sh = mlx.getShape(rgb_f);
        const b = sh[0];
        const ps: c_int = @intCast(self.cfg.patch_size);
        const n_patches = @divExact(sh[1], ps) * @divExact(sh[2], ps);

        const mean = try sc.fromF32(&C.IMAGENET_MEAN, &.{ 1, 1, 1, 3 });
        const std_a = try sc.fromF32(&C.IMAGENET_STD, &.{ 1, 1, 1, 3 });
        const rgb_norm = try sc.div(try sc.sub(rgb_f, mean), std_a);

        const dino_feat = try sc.keep(try self.backbone.encode(stream, rgb_norm));

        // Learnable RGBA branch: Conv2d(4 -> learnable_out_channels, k=ps, s=ps).
        const rgb_branch = if (self.cfg.learnable_model_first_transforms_rgb) rgb_norm else rgb_f;
        const rgba = try sc.concat(&.{ rgb_branch, alpha_f }, -1);
        var learn = try sc.conv2d(rgba, try C.asDtype(&sc, self.learnable_w, .float32), ps, 0);
        if (self.learnable_b) |lb| learn = try sc.add(learn, try C.asDtype(&sc, lb, .float32));
        if (self.learnable_ln_w) |lw| learn = try C.layerNorm(&sc, learn, lw, self.learnable_ln_b, self.cfg.ln_eps);

        const d_learn: c_int = @intCast(self.cfg.learnable_out_channels);
        learn = try sc.reshape(learn, &.{ b, n_patches, d_learn });
        const n_extra: c_int = @intCast(self.cfg.numExtraTokens());
        if (n_extra > 0) {
            if (self.learnable_paddings) |pad_w| {
                const pad_b = try sc.broadcast(
                    try sc.reshape(try C.asDtype(&sc, pad_w, .float32), &.{ 1, n_extra, d_learn }),
                    &.{ b, n_extra, d_learn },
                );
                learn = try sc.concat(&.{ pad_b, learn }, 1);
            }
        }

        var out = try sc.concat(&.{ dino_feat, learn }, -1);
        if (self.joint_ln_w) |jw| out = try C.layerNorm(&sc, out, jw, self.joint_ln_b, self.cfg.ln_eps);
        try mlx.check(mlx.mlx_array_eval(out));
        return sc.out(out);
    }
};
