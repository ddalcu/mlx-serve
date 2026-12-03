//! OmniVoice's claims, caps, bills and geometry, MLX-free: an `omnivoice` config.json, complete once the audio
//! tokenizer's weights land; the speech route; the trunk, audio tables and codec decoder all resident.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const bill = @import("../../sdk/media/bill.zig");
const json = @import("../../sdk/config/json.zig");

pub const plugin = @import("../../sdk/plugin.zig").Plugin{
    .name = "omnivoice",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"mlx-community/OmniVoice-bf16"},
};

pub const modality: abi.Modality = .audio;

pub const model_types = [_][]const u8{"omnivoice"};

pub const claims = sdk.mediaClaimsByType(&model_types);

/// The codec's weights, which land after the trunk's.
pub const required_file = "audio_tokenizer/model.safetensors";

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .speech = true } };
}

/// The trunk, the audio tables and the codec stay resident (the codec file also holds its unused encoders).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return bill.safetensorsIn(dir, "");
}

/// Two trunk passes a step over at most ~30 s of codes, and the f32 codec decoding one such chunk.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 1 << 30;
}

pub const max_codebooks = 16;

/// The trunk's and the audio tables' geometry: `config.json`'s `llm_config` and its root audio keys.
pub const Geometry = struct {
    hidden: u32,
    inter: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    vocab: u32,
    codebooks: u32,
    audio_vocab: u32,
};

pub fn parse(arena: std.mem.Allocator, config_json: []const u8) !Geometry {
    const root = try json.parseRoot(arena, config_json);
    const llm = json.object(json.field(root, "llm_config")) orelse return error.NoLlmConfig;
    const hidden = (try json.intField(llm, "hidden_size")) orelse return error.MissingKey;
    const heads = (try json.intField(llm, "num_attention_heads")) orelse return error.MissingKey;
    const g: Geometry = .{
        .hidden = hidden,
        .inter = (try json.intField(llm, "intermediate_size")) orelse return error.MissingKey,
        .layers = (try json.intField(llm, "num_hidden_layers")) orelse return error.MissingKey,
        .heads = heads,
        .kv_heads = (try json.intField(llm, "num_key_value_heads")) orelse heads,
        .head_dim = (try json.intField(llm, "head_dim")) orelse if (heads == 0) 0 else hidden / heads,
        .eps = @floatCast((try json.floatField(llm, "rms_norm_eps")) orelse 1e-6),
        .theta = @floatCast(try json.ropeTheta(llm, 1_000_000)),
        .vocab = (try json.intField(llm, "vocab_size")) orelse return error.MissingKey,
        .codebooks = (try json.intField(root, "num_audio_codebook")) orelse 8,
        .audio_vocab = (try json.intField(root, "audio_vocab_size")) orelse 1025,
    };
    if (g.hidden == 0 or g.inter == 0 or g.layers == 0 or g.layers > 256 or g.heads == 0 or g.kv_heads == 0 or
        g.heads % g.kv_heads != 0 or g.head_dim == 0 or g.head_dim % 2 != 0 or g.vocab == 0 or g.codebooks == 0 or
        g.codebooks > max_codebooks or g.audio_vocab < 2 or !(g.eps > 0) or !(g.theta > 0)) return error.BadGeometry;
    // The scoring drops the last class as the mask.
    const mask = (try json.intField(root, "audio_mask_id")) orelse g.audio_vocab - 1;
    if (mask != g.audio_vocab - 1) return error.UnsupportedMaskId;
    // The trunk attends both ways over the whole sequence.
    if (!json.allFullAttention(llm) or (json.boolean(json.field(llm, "use_sliding_window")) orelse false)) return error.UnsupportedAttention;
    const q = try json.quant(root);
    if (q.bits != 0 and q.mode != .affine) return error.UnsupportedQuant;
    return g;
}

/// `audio_tokenizer/config.json`'s output rate (24 kHz when absent).
pub fn codecRate(arena: std.mem.Allocator, codec_json: []const u8) !u32 {
    return (try json.intField(try json.parseRoot(arena, codec_json), "sample_rate")) orelse 24000;
}

// ── tests ──

const testing = std.testing;

const published =
    \\{"model_type":"omnivoice","num_audio_codebook":8,"audio_vocab_size":1025,"audio_mask_id":1024,
    \\ "llm_config":{"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,
    \\ "num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":1000000,
    \\ "rope_type":"default"},"vocab_size":151676,"layer_types":["full_attention","full_attention"],
    \\ "use_sliding_window":false},"quantization":{"group_size":64,"bits":8}}
;

test "omnivoice config: the published geometry reads; a pack the forward cannot run is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = try parse(a, published);
    try testing.expectEqual(Geometry{ .hidden = 1024, .inter = 3072, .layers = 28, .heads = 16, .kv_heads = 8, .head_dim = 128, .eps = 1e-6, .theta = 1e6, .vocab = 151676, .codebooks = 8, .audio_vocab = 1025 }, g);
    const cases = [_]struct { from: []const u8, to: []const u8, err: anyerror }{
        .{ .from = "\"llm_config\"", .to = "\"llm\"", .err = error.NoLlmConfig },
        .{ .from = "\"audio_mask_id\":1024", .to = "\"audio_mask_id\":0", .err = error.UnsupportedMaskId },
        .{ .from = "\"num_key_value_heads\":8", .to = "\"num_key_value_heads\":3", .err = error.BadGeometry },
        .{ .from = "\"num_audio_codebook\":8", .to = "\"num_audio_codebook\":17", .err = error.BadGeometry },
        .{ .from = "\"use_sliding_window\":false", .to = "\"use_sliding_window\":true", .err = error.UnsupportedAttention },
        .{ .from = "\"bits\":8}", .to = "\"bits\":4,\"mode\":\"mxfp4\"}", .err = error.UnsupportedQuant },
        .{ .from = "\"hidden_size\":1024", .to = "\"hidden_size\":-1", .err = error.Invalid },
    };
    for (cases) |c| {
        const bad = try std.mem.replaceOwned(u8, a, published, c.from, c.to);
        try testing.expectError(c.err, parse(a, bad));
    }
    try testing.expectEqual(@as(u32, 24000), try codecRate(a, "{\"sample_rate\":24000}"));
    try testing.expectEqual(@as(u32, 24000), try codecRate(a, "{}"));
}
