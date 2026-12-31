//! Explicit budget for an idle-only chat request.
const std = @import("std");

pub fn cap(value: ?std.json.Value, streaming: bool) ?u32 {
    if (streaming) return null;
    const tokens = value orelse return null;
    if (tokens != .integer or tokens.integer <= 0) return null;
    return std.math.cast(u32, tokens.integer);
}

pub fn fits(prompt_tokens: usize, output_tokens: u32, context: u32) bool {
    return output_tokens > 0 and prompt_tokens <= context and output_tokens <= context - prompt_tokens;
}

test "local model admission: an idle-only chat requires a positive explicit nonstreaming budget" {
    try std.testing.expectEqual(@as(?u32, 10), cap(.{ .integer = 10 }, false));
    try std.testing.expectEqual(null, cap(.{ .integer = 10 }, true));
    try std.testing.expectEqual(null, cap(.{ .integer = 0 }, false));
    try std.testing.expectEqual(null, cap(.{ .integer = 1 << 32 }, false));
    try std.testing.expectEqual(null, cap(null, false));
}

test "local model admission: exact chat admission charges both the rendered prompt and the full requested completion" {
    try std.testing.expect(fits(60, 4, 64));
    try std.testing.expect(!fits(60, 5, 64));
    try std.testing.expect(!fits(64, 1, 64));
    try std.testing.expect(!fits(1, 1, 0));
    try std.testing.expect(!fits(std.math.maxInt(usize), 1, 64));
}
