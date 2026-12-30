//! MLX Audio Fish Drama 3 checkpoints. The original fish_omni FP8 export uses a different layout.
const std = @import("std");
const abi = @import("../../abi/media.zig");
const bill = @import("../../sdk/media/bill.zig");
const sdk = @import("../../sdk/plugin.zig");

pub const plugin = sdk.Plugin{
    .name = "fish_drama3",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"mlx-community/fish-audio-drama-3-4bit"},
};
pub const modality: abi.Modality = .audio;
pub const model_types = [_][]const u8{"fish_drama3"};
pub const required_file = "codec.safetensors";
pub const claims = sdk.mediaClaimsByType(&model_types);

pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true }, .pcm_stream = true };
}

pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return bill.safetensorsIn(dir, "");
}

pub const prefix_budget: u64 = 512 << 20;

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, _: abi.Str) callconv(.c) u64 {
    // Appending the next turn can privatize the entire retained system prefix.
    return billLoad(dir, m) +| (8 << 30) +| prefix_budget;
}

pub const Config = struct {
    semantic_start_token_id: i32,
    semantic_end_token_id: i32,
    eos_token_id: i32,
    speech_template_version: []const u8,
    text_config: struct {
        vocab_size: i32,
        hidden_size: i32,
        num_hidden_layers: u32,
        layer_types: []const []const u8,
        mlp_layer_types: ?[]const []const u8 = null,
        rotary_interleaved: bool = false,
        shared_expert_gate: bool = true,
        layernorm_zero_centered_gamma: bool = true,
        use_qk_norm: bool = true,
    },
    audio_decoder_config: struct {
        decoder_type: []const u8,
        dim: i32,
        n_head: i32,
        n_local_heads: i32,
        head_dim: i32,
        intermediate_size: i32,
        num_codebooks: i32,
        shared_enrichment_layers: i32,
        vq_backbone_codebooks: i32,
        vocab_size: i32,
        norm_eps: f32 = 1e-6,
        rope_base: f32 = 1e7,
        rotary_percent: f32 = 0.25,
    },

    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Config {
        const c = try std.json.parseFromSliceLeaky(Config, a, bytes, .{ .ignore_unknown_fields = true });
        const d = c.audio_decoder_config;
        const t = c.text_config;
        if (!std.mem.eql(u8, c.speech_template_version, "reference-bracket-v1") or
            !std.mem.eql(u8, d.decoder_type, "codebook_mtp_shared") or
            c.semantic_start_token_id < 0 or c.semantic_end_token_id >= t.vocab_size or
            @as(i64, c.semantic_end_token_id) - c.semantic_start_token_id != 4095 or
            c.eos_token_id < 0 or c.eos_token_id >= c.semantic_start_token_id or
            t.layer_types.len != t.num_hidden_layers or t.rotary_interleaved or
            !t.shared_expert_gate or !t.layernorm_zero_centered_gamma or !t.use_qk_norm or
            d.dim != t.hidden_size or d.dim < 1 or d.dim > 8192 or d.n_head < 1 or d.n_head > 64 or
            d.n_local_heads < 1 or @mod(d.n_head, d.n_local_heads) != 0 or d.head_dim < 8 or d.head_dim > 512 or @mod(d.head_dim, 8) != 0 or
            d.intermediate_size < 1 or d.intermediate_size > 65536 or
            d.vocab_size != 4096 or d.num_codebooks != 10 or d.shared_enrichment_layers != 4 or
            d.vq_backbone_codebooks != 1 or d.rotary_percent != 0.25 or d.rope_base != 1e7 or d.norm_eps != 1e-6) return error.InvalidDramaConfig;
        for (t.layer_types, 0..) |kind, i| if (!std.mem.eql(u8, kind, if (i % 4 == 3) "full_attention" else "linear_attention")) return error.InvalidDramaConfig;
        if (t.mlp_layer_types) |layers| {
            if (layers.len != t.num_hidden_layers) return error.InvalidDramaConfig;
            for (layers) |kind| if (!std.mem.eql(u8, kind, "moe")) return error.InvalidDramaConfig;
        }
        return c;
    }
};

pub const tiny =
    \\{"model_type":"fish_drama3","semantic_start_token_id":288,"semantic_end_token_id":4383,"eos_token_id":257,
    \\ "speech_template_version":"reference-bracket-v1",
    \\ "text_config":{"model_type":"fish_omni_text","vocab_size":4384,"hidden_size":64,"intermediate_size":128,
    \\ "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"rms_norm_eps":1e-6,
    \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
    \\ "linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,
    \\ "linear_conv_kernel_dim":4,"max_position_embeddings":4096,"hidden_act":"silu","eos_token_id":257,
    \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}},
    \\ "audio_decoder_config":{"decoder_type":"codebook_mtp_shared","dim":64,"n_head":2,"n_local_heads":1,
    \\ "head_dim":32,"intermediate_size":128,"num_codebooks":10,"shared_enrichment_layers":4,
    \\ "vq_backbone_codebooks":1,"vocab_size":4096}}
;

test "fish_drama3 refuses a different rotary layout and mixed MLP layers" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    const json = tiny;
    for ([_][]const u8{ "\"rotary_interleaved\":true,", "\"mlp_layer_types\":[\"moe\",\"dense\",\"moe\",\"moe\"],", "\"layernorm_zero_centered_gamma\":false,", "\"use_qk_norm\":false,", "\"shared_expert_gate\":false," }) |field| {
        const bad = try std.mem.replaceOwned(u8, a, json, "\"text_config\":{", try std.mem.concat(a, u8, &.{ "\"text_config\":{", field }));
        try std.testing.expectError(error.InvalidDramaConfig, Config.parse(a, bad));
    }
}

test "fish_drama3 reserves the retained system prefix alongside active generation" {
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{
        .{ .name = "model.safetensors", .bytes = "model" },
        .{ .name = "codec.safetensors", .bytes = "codec" },
    } };
    const dir = mem.packDir();
    try std.testing.expectEqual(10 + (@as(u64, 8) << 30) + prefix_budget, billRequest(&dir, &.{}, .of("{}")));
}
