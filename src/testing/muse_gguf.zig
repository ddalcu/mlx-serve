//! A `.gguf` small enough for a test that every reader of a Muse-Glimmer 1.5 header takes: no weights behind it.

const std = @import("std");
const gguf_meta = @import("../sdk/quant/gguf/engine_pick.zig");

/// A Muse-Glimmer 1.5 GGUF trained for `context`, with `tokens` as its whole vocabulary: header, then one q_norm (3.87)
/// and one k_norm (ones) every layer's tensors point at.
pub fn build(a: std.mem.Allocator, context: u32, tokens: []const []const u8, types: []const u32) ![]u8 {
    const p = "muse-glimmer.";
    const kvs = [_]gguf_meta.KV{
        .{ .key = "general.architecture", .value = .{ .str = "muse-glimmer" } },
        .{ .key = p ++ "block_count", .value = .{ .u32_v = 52 } },
        .{ .key = p ++ "context_length", .value = .{ .u32_v = context } },
        .{ .key = p ++ "embedding_length", .value = .{ .u32_v = 6656 } },
        .{ .key = p ++ "feed_forward_length", .value = .{ .u32_v = 19968 } },
        .{ .key = p ++ "attention.head_count", .value = .{ .u32_v = 32 } },
        .{ .key = p ++ "attention.head_count_kv", .value = .{ .u32_v = 2 } },
        .{ .key = p ++ "attention.key_length", .value = .{ .u32_v = 128 } },
        .{ .key = p ++ "attention.sliding_window", .value = .{ .u32_v = 2048 } },
        .{ .key = p ++ "attention.layer_norm_rms_epsilon", .value = .{ .f32_v = 1e-5 } },
        .{ .key = p ++ "rope.freq_base", .value = .{ .f32_v = 500000 } },
        .{ .key = p ++ "final_logit_softcapping", .value = .{ .f32_v = 20 } },
        .{ .key = p ++ "logit_scale", .value = .{ .f32_v = 0.19611613 } },
        .{ .key = "tokenizer.ggml.model", .value = .{ .str = "gpt2" } },
        .{ .key = "tokenizer.ggml.pre", .value = .{ .str = "llama4" } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .str_array = tokens } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .u32_array = types } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .str_array = &.{"h i"} } },
        .{ .key = "tokenizer.ggml.bos_token_id", .value = .{ .u32_v = 3 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = .{ .u32_v = 4 } },
        .{ .key = "tokenizer.chat_template", .value = .{ .str = "{{ messages[0].content }}" } },
        .{ .key = "general.sampling.top_k", .value = .{ .u32_v = 64 } },
    };
    var tensors: [105]gguf_meta.TensorInfo = undefined;
    var names: [105][40]u8 = undefined;
    tensors[104] = .{ .name = "output.weight", .ggml_type = 0, .dims = &.{32}, .offset = 0 };
    for (0..52) |i| for ([_][]const u8{ "q", "k" }, 0..) |qk, j| {
        const n = i * 2 + j;
        tensors[n] = .{ .name = try std.fmt.bufPrint(&names[n], "blk.{d}.attn_{s}_norm.weight", .{ i, qk }), .ggml_type = 0, .dims = &.{128}, .offset = j * 512 };
    };
    const header = try gguf_meta.buildHeaderWithTensors(a, &kvs, &tensors);
    defer a.free(header);
    const data: [2][128]f32 = .{ @splat(3.87), @splat(1) };
    const file = try a.alloc(u8, std.mem.alignForward(usize, header.len, 32) + @sizeOf(@TypeOf(data)));
    @memset(file, 0);
    @memcpy(file[0..header.len], header);
    @memcpy(file[file.len - @sizeOf(@TypeOf(data)) ..], std.mem.asBytes(&data));
    return file;
}
