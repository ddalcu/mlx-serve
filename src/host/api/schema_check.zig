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

test "schema check accepts null when an object in a type list is impossible" {
    try std.testing.expectEqual(null, try check(
        \\{"type":["null","object"],"properties":{},"additionalProperties":false,"minProperties":1}
    ));
}

test "schema check accepts a viable anyOf sibling of an impossible object" {
    try std.testing.expectEqual(null, try check(
        \\{"anyOf":[{"type":"object","properties":{},"additionalProperties":false,"minProperties":1},{"type":"boolean"}]}
    ));
}

test "schema check accepts omission of an impossible optional property" {
    try std.testing.expectEqual(null, try check(
        \\{"type":"object","properties":{"optional":{"type":"object","properties":{},"additionalProperties":false,"minProperties":1}},"additionalProperties":false}
    ));
}

test "schema check rejects schemas with no remaining value" {
    for ([_][]const u8{
        \\{"type":"object","additionalProperties":false,"minProperties":1}
        ,
        \\{"type":"object","properties":{"child":{"type":"object","additionalProperties":false,"minProperties":1}},"required":["child"],"additionalProperties":false}
        ,
        \\{"type":"object","properties":{"child":{"type":"object","additionalProperties":false,"minProperties":1}},"minProperties":1,"additionalProperties":false}
        ,
        \\{"anyOf":[{"type":"object","additionalProperties":false,"minProperties":1},{"type":"object","additionalProperties":false,"minProperties":2}]}
        ,
        \\{"type":"array","minItems":1,"items":{"type":"object","additionalProperties":false,"minProperties":1}}
        ,
        \\{"anyOf":[{"$ref":"#"},{"type":"object","additionalProperties":false,"minProperties":1}]}
        ,
    }) |raw| try std.testing.expectEqualStrings("JSON schema is invalid (InvalidSchema)", (try check(raw)) orelse return error.TestExpectedError);
}

test "schema check still rejects malformed or unsupported alternatives" {
    try std.testing.expectEqualStrings("JSON schema is invalid (InvalidSchema)", (try check(
        \\{"type":["null","object"],"additionalProperties":false,"minProperties":-1}
    )) orelse return error.TestExpectedError);
    try std.testing.expectEqualStrings("JSON schema is invalid (InvalidSchema)", (try check(
        \\{"type":"object","properties":{"child":{"type":"object","additionalProperties":false,"maxProperties":"1"}},"additionalProperties":false}
    )) orelse return error.TestExpectedError);
    try std.testing.expectEqualStrings("JSON schema cannot be enforced (UnsupportedConstruct): an unknown type, tuple items or another construct the grammar does not support", (try check(
        \\{"anyOf":[{"type":"object","additionalProperties":false,"minProperties":1},{"type":"bool"}]}
    )) orelse return error.TestExpectedError);
}

test "schema check keeps viable siblings and optional properties with contradictory length bounds" {
    for ([_][]const u8{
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
    }) |raw| try std.testing.expectEqual(null, try check(raw));
}

test "schema check rejects sole and required properties with contradictory length bounds" {
    for ([_][]const u8{
        \\{"type":"string","minLength":1,"maxLength":0}
        ,
        \\{"type":"array","minItems":1,"maxItems":0}
        ,
        \\{"type":"object","properties":{"text":{"type":"string","minLength":1,"maxLength":0}},"required":["text"],"additionalProperties":false}
        ,
        \\{"type":"object","properties":{"list":{"type":"array","minItems":1,"maxItems":0}},"required":["list"],"additionalProperties":true}
        ,
        \\{"type":"object","properties":{"text":{"type":"string","minLength":1,"maxLength":0}},"minProperties":1,"additionalProperties":false}
        ,
    }) |raw| try std.testing.expectEqualStrings("JSON schema is invalid (InvalidSchema)", (try check(raw)) orelse return error.TestExpectedError);
}
