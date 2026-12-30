//! VoxCPM2's split MiniCPM and causal audio VAE geometry.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");

pub const plugin = sdk.Plugin{
    .name = "voxcpm2",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"mlx-community/VoxCPM2-bf16"},
};
pub const model_types = [_][]const u8{"voxcpm2"};
pub const claims = sdk.mediaClaimsByType(&model_types);
pub const required_file = "tokenizer.json";
pub const modality: abi.Modality = .audio;

pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true } };
}

pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return bill.safetensorsIn(dir, "") + (64 << 20);
}

// KV over at most 1,024 prompt positions and 600 patches, plus bounded VAE windows and prefill.
pub fn billRequest(dir: *const abi.PackDir, machine: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    return billLoad(dir, machine) + (3 << 30);
}

pub const enc_rates = [_]c_int{ 2, 5, 8, 8 };
pub const dec_rates = [_]c_int{ 8, 6, 5, 2, 2, 2 };
pub const Stack = struct {
    hidden_dim: u16,
    ffn_dim: u16,
    num_heads: u8,
    num_layers: u8,
    kv_channels: u8,
    mean_mode: bool = false,
    dit_mean_mode: bool = false,

    fn valid(s: Stack, kv: u8, hd: u8) bool {
        return s.hidden_dim >= 8 and s.hidden_dim <= 2048 and s.hidden_dim % 2 == 0 and
            s.ffn_dim > 0 and s.ffn_dim <= 6144 and s.num_heads > 0 and s.num_heads <= 16 and s.num_heads % kv == 0 and
            s.num_layers > 0 and s.num_layers <= 28 and s.kv_channels == hd and !s.mean_mode and !s.dit_mean_mode;
    }
};

const Quant = struct {
    mode: []const u8 = "affine",
    bits: u8,
    group_size: u8,
};

pub const Config = struct {
    model_type: []const u8,
    patch_size: u8,
    feat_dim: u8,
    scalar_quantization_latent_dim: u16,
    scalar_quantization_scale: u8,
    residual_lm_num_layers: u8,
    residual_lm_no_rope: bool,
    lm_config: struct {
        hidden_size: u16,
        intermediate_size: u16,
        num_attention_heads: u8,
        num_key_value_heads: u8,
        num_hidden_layers: u8,
        kv_channels: u8,
        vocab_size: u32,
        rms_norm_eps: f32,
        use_mup: bool,
        no_rope: bool = false,
        max_position_embeddings: u32,
        rope_scaling: struct { original_max_position_embeddings: u32 },
    },
    encoder_config: Stack,
    dit_config: Stack,
    audio_vae_config: struct {
        encoder_dim: u16,
        decoder_dim: u16,
        encoder_rates: [4]c_int,
        decoder_rates: [6]c_int,
        latent_dim: u8,
        sample_rate: u32,
        out_sample_rate: u32,
        sr_bin_boundaries: [3]u32,
        depthwise: bool = true,
        use_noise_block: bool = false,
        cond_type: []const u8 = "scale_bias",
        cond_out_layer: bool = false,
    },
    quantization: ?Quant = null,
    quantization_config: ?Quant = null,

    pub fn base(c: Config) Stack {
        const l = c.lm_config;
        return .{ .hidden_dim = l.hidden_size, .ffn_dim = l.intermediate_size, .num_heads = l.num_attention_heads, .num_layers = l.num_hidden_layers, .kv_channels = l.kv_channels };
    }
};

pub fn parse(a: std.mem.Allocator, json: []const u8) !Config {
    const c = std.json.parseFromSliceLeaky(Config, a, json, .{ .ignore_unknown_fields = true }) catch return error.InvalidConfig;
    const l = c.lm_config;
    const v = c.audio_vae_config;
    if (!std.mem.eql(u8, c.model_type, "voxcpm2") or c.patch_size != 4 or c.feat_dim != 64 or
        c.scalar_quantization_latent_dim == 0 or c.scalar_quantization_latent_dim > 512 or c.scalar_quantization_scale != 9 or
        c.residual_lm_num_layers == 0 or c.residual_lm_num_layers > 8 or !c.residual_lm_no_rope or
        l.num_key_value_heads == 0 or l.num_key_value_heads > 2 or l.kv_channels < 4 or l.kv_channels > 128 or l.kv_channels % 2 != 0 or
        l.max_position_embeddings != l.rope_scaling.original_max_position_embeddings or l.max_position_embeddings < 2048 or
        l.vocab_size < 256 or l.vocab_size > 100000 or l.use_mup or l.no_rope or l.rms_norm_eps != 1e-5) return error.InvalidConfig;
    for ([_]Stack{ c.base(), c.encoder_config, c.dit_config }) |s| if (!s.valid(l.num_key_value_heads, l.kv_channels)) return error.InvalidConfig;
    if (v.encoder_dim == 0 or v.encoder_dim > 128 or v.decoder_dim == 0 or v.decoder_dim > 2048 or v.decoder_dim % 64 != 0 or
        v.latent_dim != 64 or v.sample_rate != 16000 or v.out_sample_rate != 48000 or
        !std.mem.eql(c_int, &v.encoder_rates, &enc_rates) or !std.mem.eql(c_int, &v.decoder_rates, &dec_rates) or
        !std.mem.eql(u32, &v.sr_bin_boundaries, &.{ 20000, 30000, 40000 }) or !v.depthwise or v.use_noise_block or
        !std.mem.eql(u8, v.cond_type, "scale_bias") or v.cond_out_layer) return error.InvalidConfig;
    for ([_]?Quant{ c.quantization, c.quantization_config }) |q| if (q) |p| {
        if (!std.mem.eql(u8, p.mode, "affine")) return error.UnservedQuantMode;
        switch (p.bits) {
            2, 3, 4, 5, 6, 8 => {},
            else => return error.UnservedQuantMode,
        }
        switch (p.group_size) {
            32, 64, 128 => {},
            else => return error.UnservedQuantMode,
        }
    };
    return c;
}
