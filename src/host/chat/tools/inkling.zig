//! The Inkling tool-call dialect and its name helpers.

const std = @import("std");
const testing = std.testing;

const log = @import("../../../sdk/util/log.zig");
const INKLING_END_TAG = @import("../reasoning/inkling.zig").INKLING_END_TAG;
const INKLING_INVOKE_TAG = @import("../reasoning/inkling.zig").INKLING_INVOKE_TAG;
const parseToolCalls = @import("parse.zig").parseToolCalls;
const ParsedToolCall = @import("parse.zig").ParsedToolCall;
const balancedJsonObject = @import("json_infer.zig").balancedJsonObject;
const looseRepairToolCallJson = @import("json_repair.zig").looseRepairToolCallJson;

/// A tool-name character per the identifier alphabet every template family's
/// names draw from. The Inkling NAME is glued directly to the invoke marker,
/// so anything outside this set (a channel marker's `>`, a payload's `}`,
/// prose punctuation) terminates the name run.
pub fn inklingIsNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-';
}

/// The trailing identifier run ending at `end` (exclusive). Live:
/// the boundary-based prefix scan swallowed the `<|content_text|>` marker
/// (name `<|content_text|>bash`), and a dropped `<|end_message|>` between
/// calls produced `}}write` — both resolve to the bare NAME here.
pub fn inklingTrailingNameRun(text: []const u8, end: usize) []const u8 {
    var start = end;
    while (start > 0 and inklingIsNameChar(text[start - 1])) start -= 1;
    return text[start..end];
}

pub fn parseInklingToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, INKLING_INVOKE_TAG)) |inv| {
        const prefix_name = inklingTrailingNameRun(text, inv);

        // Body = the balanced JSON object right after the marker (string-aware
        // brace scan). The next <|end_message|> is NOT a reliable terminator:
        // the model drops it between back-to-back calls (live,
        // `{…}}write<|content_invoke_tool_json|>{…}`), and an end-tag-bounded
        // body then swallows the following call whole. No balance by end of
        // text = truncation → the NAME + `{}` salvage below.
        const body_start = inv + INKLING_INVOKE_TAG.len;
        var body: []const u8 = "";
        var balanced = false;
        const after = std.mem.trimStart(u8, text[body_start..], "\n ");
        if (std.mem.startsWith(u8, after, "{")) {
            if (balancedJsonObject(after)) |obj| {
                body = obj;
                balanced = true;
                pos = (body_start + (text.len - body_start - after.len)) + obj.len;
            } else {
                // Unpaired quotes (a dropped `,"`) or truncation: the payload runs to its end tag or the next call.
                const end_tag = std.mem.indexOfPos(u8, text, body_start, INKLING_END_TAG) orelse text.len;
                const next_call = std.mem.indexOfPos(u8, text, body_start, INKLING_INVOKE_TAG) orelse text.len;
                pos = @min(end_tag, next_call);
                body = std.mem.trim(u8, text[body_start..pos], "\n ");
            }
        } else {
            // No object after the marker at all: keep the old end-tag-bounded
            // read so a non-JSON payload still gets a parse attempt.
            const body_end = std.mem.indexOfPos(u8, text, body_start, INKLING_END_TAG) orelse text.len;
            body = std.mem.trim(u8, text[body_start..body_end], "\n ");
            pos = body_end;
        }

        var name: []const u8 = prefix_name;
        var args_json: ?[]const u8 = null; // allocated when set
        if (std.json.parseFromSlice(std.json.Value, allocator, body, .{})) |parsed| {
            defer parsed.deinit();
            const extracted = try extractInklingFields(allocator, parsed.value, prefix_name);
            name = extracted.name;
            args_json = extracted.args_json;
        } else |_| {
            // Only a balanced body is loose-repaired; a truncated one still ships NAME + `{}` (never fragments).
            var recovered = false;
            if (balanced and isCleanBodyEnd(text[pos..])) {
                if (looseRepairToolCallJson(allocator, body)) |repaired| {
                    defer allocator.free(repaired);
                    if (std.json.parseFromSlice(std.json.Value, allocator, repaired, .{})) |reparsed| {
                        defer reparsed.deinit();
                        if (reparsed.value == .object) {
                            const extracted = try extractInklingFields(allocator, reparsed.value, prefix_name);
                            if (extracted.args_json != null) {
                                name = extracted.name;
                                args_json = extracted.args_json;
                                recovered = true;
                                log.info("  [tool-parse] loose-repair recovered mangled Inkling tool-call JSON\n", .{});
                            } else {
                                allocator.free(extracted.name);
                            }
                        }
                    } else |_| {}
                }
            }
            if (!recovered) {
                args_json = try salvageArgs(allocator, body);
                if (args_json == null and balanced) {
                    log.info("  [tool-parse] unrepairable Inkling args for '{s}' -> empty object\n", .{name});
                }
                name = try allocator.dupe(u8, name);
            }
        }
        errdefer allocator.free(name);
        if (name.len == 0) {
            allocator.free(name);
            if (args_json) |a| allocator.free(a);
            continue;
        }
        const arguments = args_json orelse try allocator.dupe(u8, "{}");
        try calls.append(allocator, .{ .name = name, .arguments = arguments, .inferred = false });
    }
}

const ExtractedInkling = struct {
    name: []const u8,
    args_json: ?[]const u8,
};

fn isCleanBodyEnd(after_body: []const u8) bool {
    const rest = std.mem.trimStart(u8, after_body, " \t\r\n");
    if (rest.len == 0 or std.mem.startsWith(u8, rest, INKLING_END_TAG)) return true;
    var i: usize = 0;
    while (i < rest.len and inklingIsNameChar(rest[i])) i += 1;
    return std.mem.startsWith(u8, rest[i..], INKLING_INVOKE_TAG);
}

fn extractInklingFields(allocator: std.mem.Allocator, val: std.json.Value, prefix_name: []const u8) !ExtractedInkling {
    var name: []const u8 = prefix_name;
    var args_json: ?[]const u8 = null;
    errdefer if (args_json) |a| allocator.free(a);
    if (val == .object) {
        if (val.object.get("name")) |nv| {
            if (nv == .string and nv.string.len > 0) {
                name = nv.string;
                // No real tool name contains `<|`; strip any echoed marker prefix
                // by keeping the trailing identifier run, or fall back to prefix_name.
                if (std.mem.indexOf(u8, name, "<|") != null) {
                    name = inklingTrailingNameRun(name, name.len);
                    if (name.len == 0) name = prefix_name;
                }
            }
        }
        if (val.object.get("args")) |av| {
            if (av == .object) {
                // Re-serialize through Stringify: escaping + key dedup
                // by construction (the tag-converter invariant).
                args_json = std.json.Stringify.valueAlloc(allocator, av, .{}) catch null;
            }
        }
    }
    // `name` may borrow from `val` — dupe before caller deinits `val`.
    return .{
        .name = try allocator.dupe(u8, name),
        .args_json = args_json,
    };
}

/// The balanced object after the first `args"` key that parses whole
/// (strict or via looseRepairToolCallJson), re-serialized; null otherwise.
fn salvageArgs(allocator: std.mem.Allocator, body: []const u8) !?[]const u8 {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, body, from, "args\"")) |k| {
        from = k + 1;
        const rest = std.mem.trimStart(u8, body[k + "args\"".len ..], " \t\r\n");
        if (rest.len == 0 or rest[0] != ':') continue;
        const value = std.mem.trimStart(u8, rest[1..], " \t\r\n");
        if (!std.mem.startsWith(u8, value, "{")) continue;
        const obj = balancedJsonObject(value) orelse return null;
        if (std.json.parseFromSlice(std.json.Value, allocator, obj, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                return try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
            }
        } else |_| {}
        const after_obj = std.mem.trim(u8, value[obj.len..], " \t\r\n");
        if (after_obj.len == 0 or std.mem.eql(u8, after_obj, "}")) {
            if (looseRepairToolCallJson(allocator, obj)) |repaired| {
                defer allocator.free(repaired);
                if (std.json.parseFromSlice(std.json.Value, allocator, repaired, .{})) |reparsed| {
                    defer reparsed.deinit();
                    if (reparsed.value == .object) {
                        log.info("  [tool-parse] loose-repair salvaged Inkling args object\n", .{});
                        return try std.json.Stringify.valueAlloc(allocator, reparsed.value, .{});
                    }
                } else |_| {}
            }
        }
    }
    return null;
}

// ── tests ──

test "parseToolCalls: Inkling invoke_tool_json family" {
    const allocator = testing.allocator;
    // Canonical shape from the chat template: NAME<|content_invoke_tool_json|>
    // {"name":...,"args":{...}}<|end_message|>, optionally after a thinking message.
    {
        const text = "<|content_thinking|>Need the time.<|end_message|><|message_model|>get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"timezone\":\"UTC\"}}<|end_message|>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("get_time", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("UTC", parsed.value.object.get("timezone").?.string);
    }
    // Two calls in one turn (parallel) — each its own message.
    {
        const text = "<|message_model|>alpha<|content_invoke_tool_json|>{\"name\":\"alpha\",\"args\":{\"a\":1}}<|end_message|><|message_model|>beta<|content_invoke_tool_json|>{\"name\":\"beta\",\"args\":{}}<|end_message|>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqualStrings("alpha", calls[0].name);
        try testing.expectEqualStrings("beta", calls[1].name);
    }
    // Truncated mid-args: salvage NAME + {} — never partial values.
    {
        const text = "<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"path\":\"/tmp/x\",\"content\":\"half-writ";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write_file", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }
}

test "parseToolCalls: Inkling name is the trailing identifier run" {
    const allocator = testing.allocator;
    // Live pi session: the tool message opens with the
    // <|content_text|> marker glued to the NAME. When the payload is
    // truncated, the salvage name must be the bare identifier — never
    // `<|content_text|>bash` (pi's "Tool <|content_text|>bash not found"
    // reply taught the model to echo that garbage name back).
    {
        const text = "<|message_model|><|content_text|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("bash", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }
    // Marker echoed INTO the payload's "name" (the self-reinforcing loop's
    // second stage): sanitize to the trailing identifier run.
    {
        const text = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"<|content_text|>bash\",\"args\":{}}<|end_message|>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("bash", calls[0].name);
    }
    // Payload name that is ONLY a marker, no prefix name either → the call
    // has no recoverable name and is skipped.
    {
        const text = "<|message_model|><|content_invoke_tool_json|>{\"name\":\"<|content_text|>\",\"args\":{}}<|end_message|>";
        const calls = try parseToolCalls(allocator, text);
        try testing.expect(calls == null);
    }
}

test "parseToolCalls: Inkling back-to-back invokes without <|end_message|>" {
    const allocator = testing.allocator;
    // The model drops the <|end_message|> between two calls
    // (`{…}}write<|content_invoke_tool_json|>{…}`). Body extraction must stop
    // at the balanced object — an end-tag-bounded body swallows call 2 whole.
    const text = "<|message_model|><|content_text|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"path\":\"a.js\",\"content\":\"x\"}}write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"path\":\"b.js\",\"content\":\"y\"}}<|end_message|>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    try testing.expectEqualStrings("write", calls[1].name);
    const p0 = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer p0.deinit();
    try testing.expectEqualStrings("a.js", p0.value.object.get("path").?.string);
    const p1 = try std.json.parseFromSlice(std.json.Value, allocator, calls[1].arguments, .{});
    defer p1.deinit();
    try testing.expectEqualStrings("b.js", p1.value.object.get("path").?.string);
}

test "parseToolCalls: an Inkling payload missing the comma before args keeps its args" {
    const allocator = testing.allocator;
    // Live (Inkling 2 Mini, temp 0, serial decode too): `"read_file"args"` drops the `,"` between the two keys.
    const text = "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\"args\":{\"path\":\"README.md\"}}<|end_message|>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("read_file", calls[0].name);
    try testing.expectEqualStrings("{\"path\":\"README.md\"}", calls[0].arguments);
}

test "parseToolCalls: Inkling balanced body recovers invalid backslash escape and raw control bytes" {
    const allocator = testing.allocator;
    // Go code contains `\'` (invalid in RFC 8259 JSON) and raw newline/tab inside string values.
    const text = "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"path\":\"a.go\",\"content\":\"case c == '\\'':\n\treturn nil\"}}<|end_message|>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("a.go", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("case c == '\\'':\n\treturn nil", parsed.value.object.get("content").?.string);
}

test "parseToolCalls: Inkling dropped comma before args AND invalid escape inside args recovers" {
    const allocator = testing.allocator;
    const text = "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\"args\":{\"path\":\"a.go\",\"content\":\"case '\\'':\"}}<|end_message|>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("a.go", parsed.value.object.get("path").?.string);
    try testing.expectEqualStrings("case '\\'':", parsed.value.object.get("content").?.string);
}

test "parseToolCalls: truncated Inkling write with inner braces or odd quotes still ships empty args" {
    const allocator = testing.allocator;
    // Truncated payloads must never ship partial content via loose repair, even if inner quotes mimic a close brace.
    const cases = [_][]const u8{
        "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"path\":\"a.js\",\"content\":\"const o = {b: \"x\"}};\nconst p = ",
        "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"path\":\"a.py\",\"content\":\"s = \"x\" + \"}; more code",
    };
    for (cases) |text| {
        const calls = (try parseToolCalls(allocator, text)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }
}
