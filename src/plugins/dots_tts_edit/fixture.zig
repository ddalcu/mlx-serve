//! Narrow transformer layers, the same 128-channel latents, patch size and codec strides as the release.
const std = @import("std");
const fixture = @import("../../sdk/testing/fixture.zig");
const byte = @import("../../sdk/testing/byte_tokenizer.zig");
const wav = @import("../../sdk/media/wav.zig");
const weights = @import("weights.zig");

pub fn make(a: std.mem.Allocator) !fixture.Fixture {
    const cfg =
        \\{"model_type":"dots_tts","latent_dim":128,"patch_size":4,"campplus_embedding_size":512,
        \\"PatchEncoder":{"num_layers":1,"num_heads":1,"hidden_size":32,"ffn_hidden_size":64,"modulation":false},
        \\"DiT":{"num_layers":1,"num_heads":1,"hidden_size":32,"ffn_hidden_size":64,"modulation":true},
        \\"vocoder":{"sample_rate":48000,"upsample_rates":[10,6,4,2,2,2],"downsample_rates":[2,2,2,4,6,10],
        \\"upsample_initial_channel":64,"downsample_channels":[2,2,4,4,8,8,16],"mi_num_layers":1}}
    ;
    const lm =
        \\{"model_type":"qwen2","vocab_size":260,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":64}
    ;
    const files = try a.alloc(fixture.File, 8);
    files[0] = .{ .name = "config.json", .bytes = cfg };
    files[1] = .{ .name = "llm_config.json", .bytes = lm };
    files[2] = .{ .name = "source.json", .bytes = "{\"repo\":\"dots-studio/dots.tts.edit\"}" };
    const dir = fixture.MemDir{ .files = files[0..3] };
    const config = try @import("config.zig").Config.read(a, &dir.packDir());
    var core = weights.Pack{ .t = .init(a, 17) };
    _ = try @import("model.zig").Model.load(.{ .a = a, .pack = &core }, config);
    files[3] = .{ .name = "core.safetensors", .bytes = try core.t.bytes() };
    var voc = weights.Pack{ .t = .init(a, 18) };
    _ = try @import("vae.zig").Codec.load(.{ .a = a, .pack = &voc }, config);
    files[4] = .{ .name = "vocoder.safetensors", .bytes = try voc.t.bytes() };
    var speaker = weights.Pack{ .t = .init(a, 19) };
    try @import("../../sdk/media/campplus.zig").fixtureDots(&speaker);
    files[5] = .{ .name = "speaker.safetensors", .bytes = try speaker.t.bytes() };
    files[6] = .{ .name = "latent_stats.npz", .bytes = try @import("stats.zig").fixture(a) };
    files[7] = .{ .name = "tokenizer/tokenizer.json", .bytes = try byte.json(a, &.{
        .{ .id = 256, .content = "<|audio_gen_start|>" }, .{ .id = 257, .content = "<|audio_gen_end|>" }, .{ .id = 258, .content = "<|audio_gen_span|>" },
    }) };
    const enc = std.base64.standard.Encoder;
    const clip = try wav.encodePcm16Mono(a, try fixture.randomF32(a, 21, 2400, 0.05), 24000);
    const b64 = enc.encode(try a.alloc(u8, enc.calcSize(clip.len)), clip);
    const body = try std.fmt.allocPrint(a,
        \\{{"input":"Hi","instructions":"Hey","source_audio":"{s}","ref_audio":"{s}","max_frames":1,"steps":2}}
    , .{ b64, b64 });
    return .{ .files = files, .body = body };
}
