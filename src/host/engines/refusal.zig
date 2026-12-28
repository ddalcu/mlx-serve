//! The refusal a connection thread last met from an engine that does not declare what its request needs, named
//! once in the 400 (`refusalMessage`).

const std = @import("std");
const served_mod = @import("served.zig");
const Kind = served_mod.Kind;
const SharedThreadLocal = @import("../../sdk/util/shared.zig").SharedThreadLocal;

pub const Refused = ?struct { kind: Kind, cap: []const u8 };

/// Set by the engine on the connection thread that submitted; read by `mapGenerationError` on the same thread.
pub const refused_tls = SharedThreadLocal(Refused, "engine_refused", null, @This());

pub fn refused() *Refused {
    return refused_tls.get();
}

/// How to get what Splash does not serve.
pub const splash_to_mlx = "To use MLX instead, set this model's engine to \"mlx\" in its settings, or turn Splash off (--no-splash, or Settings → Engines).";

/// The 400 for `refused`: the engine, the feature, the fix.
pub fn refusalMessage(buf: []u8) []const u8 {
    const r = refused().* orelse return "This model's engine does not serve this request.";
    refused().* = null;
    const fix = switch (r.kind) {
        .ane => "Use a GPU model for that.",
        .mlx => "Use a GGUF model for that.",
        // MLX does not serve logit_bias either.
        .splash => if (std.mem.eql(u8, r.cap, "logit_bias")) "Use a GGUF model for that." else splash_to_mlx,
        else => "Use an MLX model for that.",
    };
    return std.fmt.bufPrint(buf, "This model runs on {s}, which does not serve {s}. {s}", .{ served_mod.displayName(r.kind), feature(r.cap), fix }) catch
        "This model's engine does not serve this request.";
}

fn feature(cap: []const u8) []const u8 {
    const names = .{
        .{ "penalties", "repetition, frequency or presence penalties" },
        .{ "logit_bias", "logit_bias" },
        .{ "logprobs", "logprobs" },
        .{ "grammar", "structured output (response_format, grammars)" },
        .{ "think_budget", "a reasoning budget" },
        .{ "tool_gate", "forced tool calls (tool_choice)" },
        .{ "prompt_logprobs", "prompt logprobs" },
        .{ "video", "video input" },
        .{ "audio", "audio input" },
        .{ "images", "this image" },
    };
    inline for (names) |n| if (std.mem.eql(u8, cap, n[0])) return n[1];
    return cap;
}

// ── tests ──

const testing = std.testing;

test "refusalMessage: names the engine, the feature and the fix, once" {
    var buf: [320]u8 = undefined;
    refused().* = .{ .kind = .ane, .cap = "tool_gate" };
    try testing.expectEqualStrings("This model runs on the Neural Engine, which does not serve forced tool calls (tool_choice). Use a GPU model for that.", refusalMessage(&buf));
    try testing.expect(refused().* == null);
    refused().* = .{ .kind = .llama, .cap = "penalties" };
    try testing.expectEqualStrings("This model runs on the embedded llama.cpp engine (GGUF), which does not serve repetition, frequency or presence penalties. Use an MLX model for that.", refusalMessage(&buf));
    refused().* = .{ .kind = .mlx, .cap = "logit_bias" };
    try testing.expectEqualStrings("This model runs on MLX, which does not serve logit_bias. Use a GGUF model for that.", refusalMessage(&buf));
}

test "refusalMessage: a Splash model says how to use MLX instead" {
    var buf: [320]u8 = undefined;
    const fix = " To use MLX instead, set this model's engine to \"mlx\" in its settings, or turn Splash off (--no-splash, or Settings → Engines).";
    inline for (.{
        .{ "grammar", "structured output (response_format, grammars)" },
        .{ "tool_gate", "forced tool calls (tool_choice)" },
        .{ "logprobs", "logprobs" },
        .{ "think_budget", "a reasoning budget" },
        .{ "video", "video input" },
        .{ "audio", "audio input" },
        .{ "embeddings", "embeddings" },
    }) |case| {
        refused().* = .{ .kind = .splash, .cap = case[0] };
        try testing.expectEqualStrings("This model runs on Splash (Metal 4), which does not serve " ++ case[1] ++ "." ++ fix, refusalMessage(&buf));
    }
    // MLX does not serve logit_bias either.
    refused().* = .{ .kind = .splash, .cap = "logit_bias" };
    try testing.expectEqualStrings("This model runs on Splash (Metal 4), which does not serve logit_bias. Use a GGUF model for that.", refusalMessage(&buf));
}
