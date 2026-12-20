const std = @import("std");

// Keep failure diagnostics from generating a recursive formatter for an entire model.
inline fn status(result: anytype) anyerror!void {
    _ = try result;
}

pub inline fn expectError(expected: anyerror, result: anytype) !void {
    try std.testing.expectError(expected, status(result));
}

test "discarding a large payload preserves success and the exact error" {
    const Result = error{ Invalid, Missing }![4096]u8;
    try std.testing.expectError(error.Missing, status(@as(Result, error.Missing)));
    try std.testing.expectError(error.Invalid, status(@as(Result, error.Invalid)));
    try status(@as(Result, @splat(1)));
}
