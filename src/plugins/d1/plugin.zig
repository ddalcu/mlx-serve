//! d1 typed decisions on the media table: `POST /v1/decisions` through LiquidAI's D1-3B (an LFM2-VL trunk) or d1-2B /
//! d1-Omni-2B (LFM3, set attention); the answer is a softmax over each option's token group, no new weights. Text, and
//! pictures on d1-2B; one request at a time.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const d1 = @import("d1.zig");
const decision = @import("../../sdk/decision/job.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

const Backend = struct {
    pub const Engine = d1.Engine;
    pub const pre = null;
    pub const Extra = []d1.Image;

    pub fn prepare(e: *Engine, a: std.mem.Allocator, body: *const decision.Body) !Extra {
        for ([_][]const u8{ "video", "videos", "audio" }) |k| if (body.get(k) != null) return error.D1TextOnly;
        return d1.decodeImages(a, body.get("images"), e.variant.vision);
    }
    pub fn freeExtra(a: std.mem.Allocator, x: Extra) void {
        d1.freeImages(a, x);
    }

    pub fn predict(e: *Engine, a: std.mem.Allocator, model_id: []const u8, body: *const decision.Body, qs: *const d1.Questions, x: Extra, limits: *const decision.Limits) ![]u8 {
        return e.predict(a, model_id, body.state, qs, x, limits.max_input_tokens);
    }

    pub fn refusal(req: *const abi.Request, l: decision.Limits, err: anyerror) abi.Verdict {
        if (err == error.D1TextOnly) return abi.Verdict.refuse(.unsupported, "d1 reads text, and pictures on d1-2B; video and audio are not served yet");
        return decision.refusal(req, l, err, d1.errorMessage);
    }
};

const J = decision.Single(plugin.name, Backend);

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &J.load,
    .unload = &J.unload,
    .step = &J.step,
    .encode = &J.encode,
};

const H = 128;
const INTER = 256;
const VOCAB = 260;

/// A tiny random D1: a two-layer LFM2 trunk (a gated short conv, then attention) at 128 under LFM2-VL's config with
/// the card's `auto_map`, over a byte tokenizer with the chat markers as added tokens.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var t = sdk.tensors.Tensors.init(a, 81);
    const p = "language_model.model.";
    try t.rand(p ++ "embed_tokens.weight", .{}, &.{ VOCAB, H }, .BF16, 0.5);
    try t.rand(p ++ "embedding_norm.weight", .{}, &.{H}, .BF16, 0.1);
    for (0..2) |i| {
        try t.rand(p ++ "layers.{d}.operator_norm.weight", .{i}, &.{H}, .BF16, 0.1);
        try t.rand(p ++ "layers.{d}.ffn_norm.weight", .{i}, &.{H}, .BF16, 0.1);
        try t.rand(p ++ "layers.{d}.feed_forward.w1.weight", .{i}, &.{ INTER, H }, .BF16, 0.08);
        try t.rand(p ++ "layers.{d}.feed_forward.w3.weight", .{i}, &.{ INTER, H }, .BF16, 0.08);
        try t.rand(p ++ "layers.{d}.feed_forward.w2.weight", .{i}, &.{ H, INTER }, .BF16, 0.06);
    }
    try t.rand(p ++ "layers.0.conv.in_proj.weight", .{}, &.{ 3 * H, H }, .BF16, 0.08);
    try t.rand(p ++ "layers.0.conv.conv.weight", .{}, &.{ H, 3, 1 }, .BF16, 0.5);
    try t.rand(p ++ "layers.0.conv.out_proj.weight", .{}, &.{ H, H }, .BF16, 0.08);
    inline for (.{ .{ "q_proj", 4 * 32, H }, .{ "k_proj", 2 * 32, H }, .{ "v_proj", 2 * 32, H }, .{ "out_proj", H, 4 * 32 } }) |l|
        try t.rand(p ++ "layers.1.self_attn." ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .BF16, 0.08);
    try t.rand(p ++ "layers.1.self_attn.q_layernorm.weight", .{}, &.{32}, .BF16, 0.1);
    try t.rand(p ++ "layers.1.self_attn.k_layernorm.weight", .{}, &.{32}, .BF16, 0.1);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = 
            \\{"model_type":"lfm2_vl","auto_map":{"AutoModel":"modeling_d1.D1Model"},"tie_word_embeddings":true,
            \\ "text_config":{"model_type":"lfm2","hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,
            \\ "num_attention_heads":4,"num_key_value_heads":2,"vocab_size":260,"norm_eps":1e-5,"rope_theta":1000000.0,
            \\ "max_position_embeddings":4096,"conv_L_cache":3,"layer_types":["conv","full_attention"],"tie_word_embeddings":true}}
            },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{
                .{ .id = 256, .content = "<|startoftext|>" }, .{ .id = 257, .content = "<|im_start|>" },
                .{ .id = 258, .content = "<|im_end|>" },      .{ .id = 259, .content = "<|pad|>" },
            }) },
            .{ .name = "tokenizer_config.json", .bytes = "{}" },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
        }),
        // Byte tokens hold every letter and digit as one token, never "yes": choice and score only.
        .body =
        \\{"state":{"order":"arrived broken"},"questions":{"tone":{"type":"choice","instructions":"tone","criteria":["calm","angry"]},"urgency":{"type":"score","instructions":"how urgent","criteria":["low","mid","high"]}}}
        ,
    };
}

// ── tests ──

const testing = std.testing;

test "d1 plugin: a decision on the tiny pack is deterministic JSON; images are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), first, .{});
    try testing.expect(parsed.value.object.get("answers") != null);
    try testing.expectEqualStrings(first, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("d1 reads text, and pictures on d1-2B; video and audio are not served yet", (try pack.run("{\"state\":\"s\",\"questions\":{},\"images\":[\"AAAA\"]}")).refused.why.slice());
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

const SET_CONFIG =
    \\{"model_type":"lfm3_vl","auto_map":{"AutoModel":"modeling_d1_lfm3_vl.D1Model"},"d1_attention":"set",
    \\ "d1_set_size":2,"d1_codes":2,"d1_numbers":true,"tie_word_embeddings":true,
    \\ "text_config":{"model_type":"lfm3","hidden_size":128,"intermediate_size":256,"num_hidden_layers":3,
    \\ "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":260,"norm_eps":1e-5,
    \\ "conv_L_cache":3,"conv_bias":false,"use_sandwich_norm":true,"sliding_window":4,"tie_word_embeddings":true,
    \\ "max_position_embeddings":4096,"layer_types":["conv","full_attention","sliding_attention"],
    \\ "rope_parameters":{"full_attention":{"rope_theta":10.0,"partial_rotary_factor":0.5,"rope_type":"default"},
    \\ "sliding_attention":{"rope_theta":100.0,"rope_type":"default"}}}}
;

/// A tiny random d1-2B: an LFM3 trunk (conv, full, sliding) at 128 under the card's LFM3-VL config, no tower, two
/// questions a row, over the conformance pack's byte tokenizer.
fn setFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var t = sdk.tensors.Tensors.init(a, 82);
    const p = "language_model.model.";
    try t.rand(p ++ "embed_tokens.weight", .{}, &.{ VOCAB, H }, .BF16, 0.5);
    try t.rand(p ++ "embedding_norm.weight", .{}, &.{H}, .BF16, 0.1);
    for (0..3) |i| {
        inline for (.{ "operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm" }) |n|
            try t.rand(p ++ "layers.{d}." ++ n ++ ".weight", .{i}, &.{H}, .BF16, 0.1);
        try t.rand(p ++ "layers.{d}.feed_forward.w1.weight", .{i}, &.{ INTER, H }, .BF16, 0.08);
        try t.rand(p ++ "layers.{d}.feed_forward.w3.weight", .{i}, &.{ INTER, H }, .BF16, 0.08);
        try t.rand(p ++ "layers.{d}.feed_forward.w2.weight", .{i}, &.{ H, INTER }, .BF16, 0.06);
    }
    try t.rand(p ++ "layers.0.conv.in_proj.weight", .{}, &.{ 3 * H, H }, .BF16, 0.08);
    try t.rand(p ++ "layers.0.conv.conv.weight", .{}, &.{ H, 3, 1 }, .BF16, 0.5);
    try t.rand(p ++ "layers.0.conv.out_proj.weight", .{}, &.{ H, H }, .BF16, 0.08);
    for (1..3) |i| {
        inline for (.{ .{ "q_proj", 4 * 32, H }, .{ "k_proj", 2 * 32, H }, .{ "v_proj", 2 * 32, H }, .{ "o_proj", H, 4 * 32 }, .{ "gate_proj", 4, H } }) |l|
            try t.rand(p ++ "layers.{d}.self_attn." ++ l[0] ++ ".weight", .{i}, &.{ l[1], l[2] }, .BF16, 0.08);
        try t.rand(p ++ "layers.{d}.self_attn.q_norm.weight", .{i}, &.{32}, .BF16, 0.1);
        try t.rand(p ++ "layers.{d}.self_attn.k_norm.weight", .{i}, &.{32}, .BF16, 0.1);
    }
    const base = try conformanceFixture(a);
    const files = try a.dupe(sdk.fixture.File, base.files);
    for (files) |*f| {
        if (std.mem.eql(u8, f.name, "model.safetensors")) f.bytes = try t.bytes();
        if (std.mem.eql(u8, f.name, "config.json")) f.bytes = SET_CONFIG;
    }
    return .{ .files = files, .body =
    \\{"state":{"order":"arrived broken"},"questions":{"tone":{"type":"choice","instructions":"tone","criteria":{"calm":null,"angry":null}},
    \\ "urgency":{"type":"score","instructions":"how urgent","criteria":["low","mid","high"]},
    \\ "refund":{"type":"number","instructions":"refund","range":[0,40],"step":10}}}
    };
}

// Bar: d1-2B's set path (prompt, rows of `d1_set_size`, slots, readout) answers every question deterministically,
// each distribution summing to 1; three questions at two a row read two rows.
test "d1 plugin: a d1-2B pack answers choice, score and number over two set rows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.openFixture(arena.allocator(), try setFixture(arena.allocator()));
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings(first, (try pack.run(pack.fx.body)).ok);
    const v = (try std.json.parseFromSlice(std.json.Value, arena.allocator(), first, .{})).value;
    const answers = v.object.get("answers").?.object;
    for ([_][]const u8{ "tone", "urgency" }) |id| {
        var sum: f64 = 0;
        var it = answers.get(id).?.object.get("probabilities").?.object.iterator();
        while (it.next()) |e| sum += switch (e.value_ptr.*) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => return error.TestUnexpectedResult,
        };
        try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-3);
    }
    const refund = answers.get("refund").?.object;
    const num = struct {
        fn of(x: std.json.Value) f64 {
            return if (x == .integer) @floatFromInt(x.integer) else x.float;
        }
    }.of;
    const n = num(refund.get("number").?);
    const iv = refund.get("interval").?.array.items;
    try testing.expect(@rem(n, 10) == 0 and num(iv[0]) <= n and n <= num(iv[1]) and num(iv[1]) <= 40);
    const one = try arena.allocator().dupe(u8, (try pack.run(
        \\{"state":{"order":"arrived broken"},"questions":{"tone":{"type":"choice","instructions":"tone","criteria":{"calm":null,"angry":null}}}}
    )).ok);
    const usage = struct {
        fn of(a: std.mem.Allocator, body: []const u8) !i64 {
            const x = (try std.json.parseFromSlice(std.json.Value, a, body, .{})).value;
            return x.object.get("usage").?.object.get("input_tokens").?.integer;
        }
    }.of;
    // The second row re-reads the state: three questions cost more than one row's worth of the first.
    try testing.expect(try usage(arena.allocator(), first) > 2 * try usage(arena.allocator(), one));
}

// Bar: the served LFM2 trunk scores branches bit-equal to the engine's deleted legacy trunk: every branch's last-row
// logits through the trunk head, replayed from `fixtures/trunk.tape`.
test "d1 plugin: the served LFM2 trunk scores branches bit-equal to the engine's own trunk" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const mlx = @import("../../mlx/ffi.zig");
    const dtrunk = @import("../../sdk/decision/trunk.zig");
    const Tape = @import("../../sdk/testing/tape.zig").Tape;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const state = [_]u32{ 256, 257, 72, 101, 108, 108, 111, 10, 83, 58, 32, 120 };
    const branches = [_][]const u32{ &.{ 81, 58, 32, 65 }, &.{ 81, 58, 32, 66, 67 }, &.{ 258, 10 } };
    const Collect = struct {
        eng: *d1.Engine,
        out: [branches.len]mlx.mlx_array = undefined,
        fn run(self: *@This(), i: usize, h: mlx.mlx_array) !void {
            const sh = mlx.getShape(h);
            var last = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last);
            try mlx.check(mlx.mlx_slice(&last, h, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.eng.trunk.s));
            self.out[i] = try self.eng.headLogits(last);
            try mlx.check(mlx.mlx_array_eval(self.out[i]));
        }
    };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const eng = try d1.Engine.load(io, a, dir, s);
    defer eng.deinit();
    var got: Collect = .{ .eng = eng };
    try dtrunk.scoreBranches(a, &eng.trunk, &state, &branches, &got, Collect.run);
    defer for (got.out) |x| {
        _ = mlx.mlx_array_free(x);
    };

    var tape = try Tape.player(@embedFile("fixtures/trunk.tape"));
    for (got.out) |x| try tape.expectNext(x, false);
    try tape.expectDone();
}
