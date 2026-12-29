//! One hybrid attention cycle and a full ten-codebook tower, both width 64.
const std = @import("std");
const sdk = @import("../../sdk/root.zig");
const Tensors = sdk.tensors.Tensors;
const h = 64;
const hd = 32;
const ff = 128;

fn backbone(t: *Tensors) !void {
    const p = "backbone.model.layers.{d}.";
    try t.rand("backbone.model.embed_tokens.weight", .{}, &.{ 4384, h }, .BF16, 0.5);
    try t.fill("backbone.model.norm.weight", .{}, &.{h}, .F32, 1);
    for (0..4) |i| {
        for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |norm|
            try t.fill(p ++ "{s}.weight", .{ i, norm }, &.{h}, .F32, 1);
        for ([_][]const u8{ "gate", "up" }) |proj|
            try t.rand(p ++ "mlp.{s}_proj.weight", .{ i, proj }, &.{ ff, h }, .BF16, 0.1);
        try t.rand(p ++ "mlp.down_proj.weight", .{i}, &.{ h, ff }, .BF16, 0.1);
    }
    const gdn = p ++ "linear_attn.";
    for (0..3) |i| {
        try t.rand(gdn ++ "in_proj_qkv.weight", .{i}, &.{ 4 * hd, h }, .BF16, 0.1);
        try t.rand(gdn ++ "in_proj_z.weight", .{i}, &.{ 2 * hd, h }, .BF16, 0.1);
        try t.rand(gdn ++ "in_proj_a.weight", .{i}, &.{ 2, h }, .BF16, 0.1);
        try t.rand(gdn ++ "in_proj_b.weight", .{i}, &.{ 2, h }, .BF16, 0.1);
        try t.rand(gdn ++ "conv1d.weight", .{i}, &.{ 4 * hd, 4, 1 }, .BF16, 0.3);
        try t.rand(gdn ++ "A_log", .{i}, &.{2}, .BF16, 0.5);
        try t.rand(gdn ++ "dt_bias", .{i}, &.{2}, .BF16, 0.5);
        try t.fill(gdn ++ "norm.weight", .{i}, &.{hd}, .BF16, 1);
        try t.rand(gdn ++ "out_proj.weight", .{i}, &.{ h, 2 * hd }, .BF16, 0.1);
    }
    const att = "backbone.model.layers.3.self_attn.";
    try t.rand(att ++ "q_proj.weight", .{}, &.{ 4 * hd, h }, .BF16, 0.1);
    try t.rand(att ++ "k_proj.weight", .{}, &.{ hd, h }, .BF16, 0.1);
    try t.rand(att ++ "v_proj.weight", .{}, &.{ hd, h }, .BF16, 0.1);
    try t.rand(att ++ "o_proj.weight", .{}, &.{ h, 2 * hd }, .BF16, 0.1);
    try t.fill(att ++ "q_norm.weight", .{}, &.{hd}, .F32, 1);
    try t.fill(att ++ "k_norm.weight", .{}, &.{hd}, .F32, 1);
}

fn tower(t: *Tensors) !void {
    try t.rand("semantic_head.weight", .{}, &.{ 4097, h }, .BF16, 0.1);
    try t.rand("tower.codebook_embeddings.weight", .{}, &.{ 40960, h }, .BF16, 0.1);
    for (0..13) |i| {
        const shared = i < 4;
        const key = .{ if (shared) "shared" else "residual", if (shared) i else i - 4 };
        const p = "tower.{s}_layers.{d}.";
        const block = p ++ "transformer_layer.";
        const att = block ++ "attention.";
        const mlp = block ++ "feed_forward.";
        if (!shared) try t.rand("tower.codebook_heads.{d}.weight", .{i - 4}, &.{ 4096, h }, .BF16, 0.1);
        try t.rand(p ++ "{s}_embedding.weight", key ++ .{if (shared) "semantic" else "codebook"}, &.{ 4096, h }, .BF16, 0.1);
        for ([_][]const u8{ "enorm", "hnorm", "final_layernorm", "transformer_layer.attention_norm", "transformer_layer.ffn_norm" }) |norm|
            try t.fill(p ++ "{s}.weight", key ++ .{norm}, &.{h}, .F32, 1);
        try t.rand(p ++ "eh_proj.weight", key, &.{ h, 2 * h }, .BF16, 0.1);
        try t.fill(att ++ "q_norm.weight", key, &.{hd}, .F32, 1);
        try t.fill(att ++ "k_norm.weight", key, &.{hd}, .F32, 1);
        try t.rand(att ++ "wqkv.weight", key, &.{ 6 * hd, h }, .BF16, 0.1);
        try t.rand(att ++ "wo.weight", key, &.{ h, 2 * hd }, .BF16, 0.1);
        try t.rand(mlp ++ "w1.weight", key, &.{ ff, h }, .BF16, 0.1);
        try t.rand(mlp ++ "w2.weight", key, &.{ h, ff }, .BF16, 0.1);
        try t.rand(mlp ++ "w3.weight", key, &.{ ff, h }, .BF16, 0.1);
    }
}

pub fn make(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var t = Tensors.init(a, 35);
    try backbone(&t);
    try tower(&t);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = @import("config.zig").tiny },
            .{ .name = "tokenizer.json", .bytes = try @import("prompt.zig").tinyTokenizer(a) },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "codec.safetensors", .bytes = try @import("codec.zig").tiny(a) },
        }),
        .body = "{\"input\":\"Hi\",\"seed\":1,\"max_frames\":1}",
    };
}
