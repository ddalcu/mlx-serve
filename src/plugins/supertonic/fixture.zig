//! All four networks at width 16 on the conformance suite's CPU stream.
const std = @import("std");
const sdk = @import("../../sdk/root.zig");
const T = sdk.tensors.Tensors;
const Str = []const u8;
fn linear(t: *T, p: Str, i: u64, o: u64) !void {
    try t.rand("{s}.weight", .{p}, &.{ o, i }, .F32, 0.02);
}
fn norm(t: *T, p: Str) !void {
    try t.fill("{s}.weight", .{p}, &.{16}, .F32, 1);
    try t.fill("{s}.bias", .{p}, &.{16}, .F32, 0);
}
fn block(t: *T, p: Str, decoder: bool) !void {
    const dw = if (decoder) "dwconv.net" else "dwconv";
    try t.rand("{s}.{s}.weight", .{ p, dw }, &.{ 16, if (decoder) 7 else 5, 1 }, .F32, 0.1);
    try t.fill("{s}.{s}.bias", .{ p, dw }, &.{16}, .F32, 0);
    try t.fill("{s}.gamma", .{p}, &.{ 1, 1, 16 }, .F32, 0.1);
    try norm(t, try std.fmt.allocPrint(t.a, "{s}.norm.norm", .{p}));
    for ([_]Str{ "pwconv1", "pwconv2" }) |k| try t.rand("{s}.{s}.weight", .{ p, k }, &.{ 16, 16 }, .F32, 0.1);
}
fn attn(t: *T, p: Str) !void {
    for ([_]Str{ "W_query", "W_key", "W_value", "out_fc" }) |k| try t.rand("{s}.{s}.linear.weight", .{ p, k }, &.{ 16, 16 }, .F32, 0.1);
}
pub fn make(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var t = T.init(a, 12);
    const fmt = std.fmt.allocPrint;
    const dp = "dp.sentence_encoder";
    for ([_]Str{ dp, "ttl.text_encoder" }, 0..) |p, j| {
        try t.rand("{s}.text_embedder.char_embedder.weight", .{p}, &.{ 2, 16 }, .F32, 0.1);
        for (0..6) |i| try block(&t, try fmt(a, "{s}.convnext.convnext.{d}", .{ p, i }), false);
        for (0..if (j == 0) @as(usize, 2) else 4) |i| {
            const k = try fmt(a, "{s}.attn_encoder", .{p});
            for ("qkvo") |c| try t.rand("{s}.attn_layers.{d}.conv_{c}.weight", .{ k, i, c }, &.{ 16, 16 }, .F32, 0.1);
            for ("kv") |c| try t.rand("{s}.attn_layers.{d}.emb_rel_{c}", .{ k, i, c }, &.{ 1, 9, if (j == 0) 8 else 4 }, .F32, 0.1);
            for (1..3) |n| {
                try t.rand("{s}.ffn_layers.{d}.conv_{d}.weight", .{ k, i, n }, &.{ 16, 16 }, .F32, 0.1);
                try norm(&t, try fmt(a, "{s}.norm_layers_{d}.{d}.norm", .{ k, n, i }));
            }
        }
    }
    try t.rand(dp ++ ".sentence_token", .{}, &.{ 1, 1, 16 }, .F32, 0.1);
    try linear(&t, dp ++ ".proj_out.net", 16, 16);
    try linear(&t, "dp.predictor.layers.0", 32, 16);
    try linear(&t, "dp.predictor.layers.1", 16, 1);
    try t.fill("dp.predictor.layers.1.bias", .{}, &.{1}, .F32, -2);
    try t.fill("dp.predictor.activation.weight", .{}, &.{1}, .F32, 0.2);
    try t.rand("voices.F1.style_dp", .{}, &.{ 1, 1, 16 }, .F32, 0.1);
    try t.rand("ttl.uncond_masker.text_special_token", .{}, &.{ 1, 1, 16 }, .F32, 0.1);
    for ([_]Str{ "voices.F1.style_ttl", "ttl.style_encoder.style_token_layer.style_key", "ttl.uncond_masker.style_key_special_token", "ttl.uncond_masker.style_value_special_token" }) |s| try t.rand("{s}", .{s}, &.{ 1, 2, 16 }, .F32, 0.1);
    try attn(&t, "ttl.speech_prompted_text_encoder.attention1");
    try attn(&t, "ttl.speech_prompted_text_encoder.attention2");
    try norm(&t, "ttl.speech_prompted_text_encoder.norm.norm");
    const vf = "ttl.vector_field.";
    try linear(&t, vf ++ "proj_in.net", 144, 16);
    try linear(&t, vf ++ "proj_out.net", 16, 144);
    try t.rand(vf ++ "freq", .{}, &.{ 1, 8 }, .F32, 0.2);
    try t.rand(vf ++ "main_blocks.3.attn.theta", .{}, &.{ 1, 1, 1 }, .F32, 0.2);
    try linear(&t, vf ++ "time_encoder.mlp.0.linear", 16, 16);
    try linear(&t, vf ++ "time_encoder.mlp.2.linear", 16, 16);
    for (0..4) |i| {
        const m = vf ++ "main_blocks.";
        const b = i * 6;
        for (0..4) |j| try block(&t, try fmt(a, m ++ "{d}.convnext.{d}", .{ b, j }), false);
        try linear(&t, try fmt(a, m ++ "{d}.linear.linear", .{b + 1}), 16, 16);
        for ([_]Str{ "attn", "attention" }, 0..) |s, k| {
            const n = b + 2 + 2 * k;
            try block(&t, try fmt(a, m ++ "{d}.convnext.0", .{n}), false);
            try attn(&t, try fmt(a, m ++ "{d}.{s}", .{ n + 1, s }));
            try norm(&t, try fmt(a, m ++ "{d}.norm.norm", .{n + 1}));
        }
        try block(&t, try fmt(a, vf ++ "last_convnext.convnext.{d}", .{i}), false);
    }
    const dec = "ae.decoder.";
    try t.fill("ae.latent_std", .{}, &.{ 1, 1, 24 }, .F32, 1);
    try t.fill("ae.latent_mean", .{}, &.{ 1, 1, 24 }, .F32, 0);
    try t.rand(dec ++ "embed.weight", .{}, &.{ 16, 7, 24 }, .F32, 0.1);
    try t.fill(dec ++ "embed.bias", .{}, &.{16}, .F32, 0);
    for (0..10) |i| try block(&t, try fmt(a, dec ++ "convnext.{d}", .{i}), true);
    try norm(&t, dec ++ "final_norm.norm");
    try t.fill(dec ++ "final_norm.norm.running_mean", .{}, &.{16}, .F32, 0);
    try t.fill(dec ++ "final_norm.norm.running_var", .{}, &.{16}, .F32, 1);
    try linear(&t, dec ++ "head.layer1.net", 48, 16);
    try t.fill(dec ++ "head.slope", .{}, &.{1}, .F32, 0.1);
    try linear(&t, dec ++ "head.layer2", 16, 512);
    const tok = try a.alloc(u32, 65538);
    @memset(tok[0 .. 'h' + 1], 0);
    @memset(tok['h' + 1 .. 65537], 1);
    tok[65537] = 1;
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"supertonic\",\"version\":3}" },
        .{ .name = "tokenizer.bin", .bytes = std.mem.sliceAsBytes(tok) },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    }), .body = "{\"input\":\"hello\"}" };
}
