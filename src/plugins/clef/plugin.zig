//! Cloudflare Clef joint schema decisions on the media table: `POST /v1/decisions` through a qwen3_5 trunk (with its
//! Qwen3-VL tower when the pack has one) and the joint head; images ride the body. One request at a time.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const clef = @import("clef.zig");
const json = @import("../../sdk/decision/json.zig");
const chat = @import("../../host/chat/chat.zig");
const decision = @import("../../sdk/decision/job.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

fn setMaxLength(limits: *decision.Limits, max_positions: u32, value: ?std.json.Value) !void {
    limits.max_input_tokens = @min(clef.MAX_LENGTH, limits.max_input_tokens);
    if (max_positions != 0) limits.max_input_tokens = @min(max_positions, limits.max_input_tokens);
    const v = value orelse return;
    // Decision JSON preserves numeric literals as text.
    if (v != .number_string) return error.BadMaxLength;
    const n = std.fmt.parseInt(usize, v.number_string, 10) catch return error.BadMaxLength;
    if (n == 0 or n > limits.max_input_tokens) return error.BadMaxLength;
    limits.max_input_tokens = n;
}

const Backend = struct {
    pub const Engine = clef.Engine;
    pub const Extra = struct { truncate: bool, images: []chat.ImageData };

    pub fn pre(obj: std.json.ObjectMap) ?abi.Verdict {
        const v = obj.get("truncate") orelse return null;
        return if (v == .bool) null else abi.Verdict.refuse(.unsupported, "truncate must be a boolean");
    }

    pub fn prepare(e: *Engine, a: std.mem.Allocator, body: *const decision.Body) !Extra {
        const t = body.get("truncate");
        return .{ .truncate = if (t) |v| v.bool else true, .images = try e.prepareImages(a, body.parsed.value) };
    }

    pub fn freeExtra(a: std.mem.Allocator, x: Extra) void {
        for (x.images) |im| a.free(im.pixels);
        a.free(x.images);
    }

    pub fn predict(e: *Engine, a: std.mem.Allocator, model_id: []const u8, body: *const decision.Body, qs: *const clef.Questions, x: Extra, limits: *decision.Limits) ![]u8 {
        try setMaxLength(limits, e.config.max_position_embeddings, body.get("max_length"));
        return e.predict(a, model_id, body.state, qs, limits.max_input_tokens, x.truncate, x.images);
    }

    fn message(err: anyerror) ?[]const u8 {
        return clef.errorMessage(err) orelse json.errorMessage(err);
    }

    pub fn refusal(req: *const abi.Request, l: decision.Limits, err: anyerror) abi.Verdict {
        if (err == error.BadMaxLength) return req.refuseFmt(.unsupported, "invalid max_length", "max_length must be an integer from 1 to {d}", .{l.max_input_tokens});
        if (err == error.TooManyInputTokens) return req.refuseFmt(.unsupported, "Clef schema and state exceed the context limit", "Clef schema and state exceed the {d}-token context limit", .{l.max_input_tokens});
        return decision.refusal(req, l, err, message);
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

/// The tiny trunk's config as a Clef pack declares it: a vision config and M-RoPE sections (the pack ships no tower).
const config_json =
    \\{"model_type":"qwen3_5","image_token_id":263,"vision_config":{"depth":1},"text_config":{"model_type":"qwen3_5",
    \\ "hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
    \\ "head_dim":256,"vocab_size":264,"rms_norm_eps":1e-6,"full_attention_interval":2,"linear_num_key_heads":2,
    \\ "linear_num_value_heads":8,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    \\ "max_position_embeddings":4096,"rope_parameters":{"rope_theta":100000.0,"partial_rotary_factor":0.25,
    \\ "mrope_section":[11,11,10],"mrope_interleaved":true},"tie_word_embeddings":false},"tie_word_embeddings":false}
;

/// A tiny random Clef: `sdk/testing/tiny_qwen35` (no vision tower) and a joint head at 32 with one routing layer and
/// one decoder layer.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const hidden = sdk.tiny_qwen35.hidden;
    const w = 32;
    const ff = 64;
    var t = sdk.tensors.Tensors.init(a, 91);
    try sdk.tiny_qwen35.weights(&t);
    var h = sdk.tensors.Tensors.init(a, 92);
    const Norm = struct {
        fn add(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, n: u64) !void {
            try x.fill(base ++ ".weight", args, &.{n}, .F32, 1);
            try x.fill(base ++ ".bias", args, &.{n}, .F32, 0);
        }
        fn lin(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, in: u64, out: u64, bias: bool) !void {
            try x.rand(base ++ ".weight", args, &.{ out, in }, .F32, 0.2);
            if (bias) try x.rand(base ++ ".bias", args, &.{out}, .F32, 0.1);
        }
        fn attn(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, n: u64) !void {
            try x.rand(base ++ ".in_proj_weight", args, &.{ 3 * n, n }, .F32, 0.2);
            try x.rand(base ++ ".in_proj_bias", args, &.{3 * n}, .F32, 0.1);
            try x.rand(base ++ ".out_proj.weight", args, &.{ n, n }, .F32, 0.2);
            try x.rand(base ++ ".out_proj.bias", args, &.{n}, .F32, 0.1);
        }
    };
    try Norm.add(&h, "hidden_norm", .{}, hidden);
    inline for (.{ "memory_projection", "question_projection", "option_question_projection", "global_projection", "option_context_projection", "option_lexical_projection" }) |n|
        try Norm.lin(&h, n, .{}, hidden, w, false);
    try h.rand("type_embedding.weight", .{}, &.{ 3, w }, .F32, 0.2);
    inline for (.{ "option_summary_norm", "field_norm", "option_norm" }) |n| try Norm.add(&h, n, .{}, w);
    try Norm.lin(&h, "residual_scorer.0", .{}, 4 * w, w, true);
    try Norm.lin(&h, "residual_scorer.3", .{}, w, 1, true);
    inline for (.{ "prior_logit_scale", "joint_logit_scale", "residual_gate" }) |n| try h.fill(n, .{}, &.{}, .F32, 1);
    inline for (.{ "query_norm", "memory_norm", "feedforward_norm" }) |n| try Norm.add(&h, "evidence_layers.0." ++ n, .{}, w);
    try Norm.attn(&h, "evidence_layers.0.attention", .{}, w);
    try Norm.lin(&h, "evidence_layers.0.feedforward.0", .{}, w, ff, true);
    try Norm.lin(&h, "evidence_layers.0.feedforward.3", .{}, ff, w, true);
    inline for (.{ "norm1", "norm2", "norm3" }) |n| try Norm.add(&h, "layers.0." ++ n, .{}, w);
    inline for (.{ "self_attn", "multihead_attn" }) |n| try Norm.attn(&h, "layers.0." ++ n, .{}, w);
    try Norm.lin(&h, "layers.0.linear1", .{}, w, ff, true);
    try Norm.lin(&h, "layers.0.linear2", .{}, ff, w, true);
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = config_json },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{
                .{ .id = 256, .content = "<|im_start|>" }, .{ .id = 257, .content = "<|im_end|>" },
                .{ .id = 258, .content = "<think>" },      .{ .id = 259, .content = "</think>" },
            }) },
            .{ .name = "tokenizer_config.json", .bytes = "{}" },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "joint_head.safetensors", .bytes = try h.bytes() },
            .{ .name = "joint_head_config.json", .bytes = "{\"hidden_size\":256,\"width\":32,\"routing_layers\":1,\"layers\":1,\"heads\":2,\"feedforward\":64}" },
        }),
        .body =
        \\{"state":"the order arrived broken","questions":{"refund":{"type":"noul","instructions":"refund?"},"tone":{"type":"choice","instructions":"tone","criteria":{"calm":"","angry":""}}}}
        ,
    };
}

// ── tests ──

const testing = std.testing;

test "clef plugin: a decision on the tiny pack is deterministic JSON; truncate and images are checked by name" {
    if (@import("../../mlx/ffi.zig").virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), first, .{});
    try testing.expect(parsed.value.object.get("answers") != null);
    try testing.expectEqualStrings(first, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("truncate must be a boolean", (try pack.run("{\"truncate\":1}")).refused.why.slice());
    try testing.expectEqualStrings("this Clef checkpoint has no vision tower", (try pack.run("{\"state\":\"s\",\"questions\":{},\"images\":[\"AAAA\"]}")).refused.why.slice());
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());

test "clef plugin: a cut counts only dropped state tokens and truncate false refuses it" {
    if (@import("../../mlx/ffi.zig").virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    const full = try a.dupe(u8, (try pack.run(pack.fx.body)).ok);
    const reply = try std.json.parseFromSliceLeaky(std.json.Value, a, full, .{});
    const usage = reply.object.get("usage").?.object;
    const n = usage.get("input_tokens").?.integer;
    try testing.expectEqual(2, usage.count());
    const fmt = "{{\"max_length\":{d},{s}";
    const exact = try std.fmt.allocPrint(a, fmt, .{ n, pack.fx.body[1..] });
    try testing.expectEqualStrings(full, (try pack.run(exact)).ok);
    const cut = try std.fmt.allocPrint(a, fmt, .{ n - 3, pack.fx.body[1..] });
    const short = try std.json.parseFromSliceLeaky(std.json.Value, a, (try pack.run(cut)).ok, .{});
    const counts = short.object.get("usage").?.object;
    try testing.expectEqual(n - 3, counts.get("input_tokens").?.integer);
    try testing.expectEqual(3, counts.get("truncated_tokens").?.integer);
    const strict = try std.mem.concat(a, u8, &.{ "{\"truncate\":false,", cut[1..] });
    try testing.expect((try pack.run(strict)) == .refused);
}

test "clef plugin: max_length rejects non-integers and values outside the pack's context" {
    if (@import("../../mlx/ffi.zig").virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    for ([_][]const u8{ "0", "-1", "3.5", "1e2", "4097", "16385", "32769", "18446744073709551616", "\"64\"", "null", "true" }) |value| {
        const body = try std.fmt.allocPrint(a, "{{\"max_length\":{s},{s}", .{ value, pack.fx.body[1..] });
        try testing.expect((try pack.run(body)) == .refused);
    }
}

test "clef max_length respects the joint head's training window and a lower server limit" {
    for ([_]u32{ 262144, 0 }) |positions| {
        var defaults: decision.Limits = .{};
        try setMaxLength(&defaults, positions, null);
        try testing.expectEqual(16384, defaults.max_input_tokens);
        var exact: decision.Limits = .{};
        try setMaxLength(&exact, positions, .{ .number_string = "16384" });
        var over: decision.Limits = .{};
        try testing.expectError(error.BadMaxLength, setMaxLength(&over, positions, .{ .number_string = "16385" }));
        try testing.expectEqual(16384, over.max_input_tokens);
    }
    var lower: decision.Limits = .{ .max_input_tokens = 1024 };
    try testing.expectError(error.BadMaxLength, setMaxLength(&lower, 262144, .{ .number_string = "1025" }));
    try testing.expectEqual(1024, lower.max_input_tokens);
}

test "clef refusal names the effective limit without a request body" {
    var buf: [128]u8 = undefined;
    var len: usize = 0;
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    _ = Backend.refusal(&req, .{ .max_input_tokens = 523 }, error.TooManyInputTokens);
    try testing.expectEqualStrings("Clef schema and state exceed the 523-token context limit", buf[0..len]);
}
