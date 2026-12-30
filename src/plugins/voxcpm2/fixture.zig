//! One layer per stack and a narrow VAE with the shipped strides and feature dimensions.
const std = @import("std");
const sdk = @import("../../sdk/root.zig");
const config = @import("config.zig");
const Network = @import("model.zig").Network;

const json =
    \\{"model_type":"voxcpm2","patch_size":4,"feat_dim":64,"residual_lm_num_layers":1,"residual_lm_no_rope":true,
    \\ "scalar_quantization_latent_dim":32,"scalar_quantization_scale":9,
    \\ "lm_config":{"vocab_size":256,"hidden_size":32,"intermediate_size":64,"num_attention_heads":4,
    \\ "num_key_value_heads":2,"num_hidden_layers":1,"kv_channels":8,"use_mup":false,"rms_norm_eps":0.00001,
    \\ "max_position_embeddings":32768,"rope_scaling":{"original_max_position_embeddings":32768}},
    \\ "encoder_config":{"hidden_dim":32,"ffn_dim":64,"num_layers":1,"num_heads":4,"kv_channels":8},
    \\ "dit_config":{"hidden_dim":32,"ffn_dim":64,"num_layers":1,"num_heads":4,"kv_channels":8},
    \\ "audio_vae_config":{"encoder_dim":4,"decoder_dim":64,"encoder_rates":[2,5,8,8],"decoder_rates":[8,6,5,2,2,2],
    \\ "sample_rate":16000,"out_sample_rate":48000,"latent_dim":64,"sr_bin_boundaries":[20000,30000,40000]}}
;

pub fn tiny(a: std.mem.Allocator, bits: u32) !sdk.fixture.Fixture {
    var t = sdk.tensors.Tensors.init(a, 19);
    _ = try Network.bind(.{ .fixture = &t, .a = a, .bits = bits }, try config.parse(a, json));
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = json },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
        }),
        .body = "{\"input\":\"Hi\",\"instructions\":\"slowly\",\"max_tokens\":1,\"steps\":2,\"seed\":73}",
    };
}
