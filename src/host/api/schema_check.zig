//! A request whose JSON schema the grammar cannot enforce is a 400 on every surface, before any tokenization.

const std = @import("std");
const json_schema = @import("../../sdk/grammar/json_schema.zig");

/// The 400 message for a schema `json_schema.parse` rejects, null when it parses.
pub fn grammarSchemaError(allocator: std.mem.Allocator, schema: std.json.Value) ?[]const u8 {
    var parsed = json_schema.parse(allocator, schema) catch |err| return switch (err) {
        error.UnsupportedConstruct => "JSON schema cannot be enforced (UnsupportedConstruct): an unknown type, tuple items or another construct the grammar does not support",
        error.InvalidSchema => "JSON schema is invalid (InvalidSchema)",
        error.OutOfMemory => null,
    };
    parsed.deinit();
    return null;
}

fn check(src: []const u8) !?[]const u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, src, .{});
    defer parsed.deinit();
    return grammarSchemaError(std.testing.allocator, parsed.value);
}

test "schema check: schemas the grammar rejects get a named message, valid ones pass" {
    try std.testing.expect((try check("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"strng\"}},\"required\":[\"a\"]}")) != null);
    try std.testing.expect((try check("{\"type\":\"array\",\"items\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}")) != null);
    try std.testing.expect((try check("{\"type\":\"string\",\"pattern\":\"(?<=x)y\"}")) == null);
    try std.testing.expect((try check("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":\"a\"}")) != null);
    try std.testing.expect((try check("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"]}")) == null);
}

test "schema check accepts viable values and alternatives" {
    for ([_][]const u8{
        "{\"type\":\"object\",\"additionalProperties\":false,\"maxProperties\":4294967296}",
        \\{"type":["null","object"],"properties":{},"additionalProperties":false,"minProperties":1}
        ,
        \\{"anyOf":[{"type":"object","properties":{},"additionalProperties":false,"minProperties":1},{"type":"boolean"}]}
        ,
        \\{"type":"object","properties":{"optional":{"type":"object","properties":{},"additionalProperties":false,"minProperties":1}},"additionalProperties":false}
        ,
        \\{"type":["null","string"],"minLength":1,"maxLength":0}
        ,
        \\{"type":["null","array"],"minItems":1,"maxItems":0}
        ,
        \\{"type":"object","properties":{"text":{"type":"string","minLength":1,"maxLength":0},"list":{"type":"array","minItems":1,"maxItems":0}},"additionalProperties":false}
        ,
        \\{"type":"string","minLength":0,"maxLength":0}
        ,
        \\{"type":"array","minItems":0,"maxItems":0}
        ,
        \\{"type":["null","object"],"properties":{"a\"b":{"type":"boolean"}},"additionalProperties":false,"minProperties":1}
        ,
        "{\"type\":[\"null\",\"object\"],\"properties\":{},\"required\":[\"x\"],\"additionalProperties\":false}",
        "{\"type\":[\"null\",\"object\"],\"required\":[\"x\"],\"additionalProperties\":false}",
        "{\"type\":\"object\",\"properties\":{},\"required\":[\"x\"],\"additionalProperties\":true}",
        "{\"type\":\"object\",\"required\":[\"x\"],\"additionalProperties\":true}",
        "{\"type\":\"object\",\"required\":[\"x\"]}",
    }) |raw| try std.testing.expectEqual(null, try check(raw));
}

test "schema check reports invalid schemas and unsupported alternatives" {
    const invalid = "JSON schema is invalid (InvalidSchema)";
    const unsupported = "JSON schema cannot be enforced (UnsupportedConstruct): an unknown type, tuple items or another construct the grammar does not support";
    for ([_]struct { raw: []const u8, expected: []const u8 = invalid }{
        .{ .raw = "{\"type\":\"object\",\"properties\":{},\"required\":[\"x\"],\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":\"object\",\"required\":[\"x\"],\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":[\"null\",\"object\"],\"required\":\"x\",\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":\"object\",\"additionalProperties\":false,\"maxProperties\":4294967296.5}" },
        .{ .raw = "{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"child\":{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1}},\"required\":[\"child\"],\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"child\":{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1}},\"minProperties\":1,\"additionalProperties\":false}" },
        .{ .raw = "{\"anyOf\":[{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1},{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":2}]}" },
        .{ .raw = "{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1}}" },
        .{ .raw = "{\"anyOf\":[{\"$ref\":\"#\"},{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1}]}" },
        .{ .raw = "{\"type\":[\"null\",\"object\"],\"additionalProperties\":false,\"minProperties\":-1}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"child\":{\"type\":\"object\",\"additionalProperties\":false,\"maxProperties\":\"1\"}},\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":\"string\",\"minLength\":1,\"maxLength\":0}" },
        .{ .raw = "{\"type\":\"array\",\"minItems\":1,\"maxItems\":0}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":0}},\"required\":[\"text\"],\"additionalProperties\":false}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"list\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":0}},\"required\":[\"list\"],\"additionalProperties\":true}" },
        .{ .raw = "{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":0}},\"minProperties\":1,\"additionalProperties\":false}" },
        .{ .raw = "{\"anyOf\":[{\"type\":\"object\",\"additionalProperties\":false,\"minProperties\":1},{\"type\":\"bool\"}]}", .expected = unsupported },
    }) |case| {
        const actual = (try check(case.raw)) orelse return error.TestExpectedError;
        try std.testing.expectEqualStrings(case.expected, actual);
    }
}
