//! Mistral v11+ / v15 tool-call parser (`[TOOL_CALLS]<name>[ARGS]{...}`).

const std = @import("std");
const testing = std.testing;

const MISTRAL_TOOL_OPEN = @import("../reasoning/think_tags.zig").MISTRAL_TOOL_OPEN;
const MISTRAL_ARGS_SEP = @import("../reasoning/think_tags.zig").MISTRAL_ARGS_SEP;
const ParsedToolCall = @import("parse.zig").ParsedToolCall;
const parseToolCalls = @import("parse.zig").parseToolCalls;
const balancedJsonObject = @import("json_infer.zig").balancedJsonObject;
const balancedJsonArray = @import("json_repair.zig").balancedJsonArray;
const looseRepairToolCallJson = @import("json_repair.zig").looseRepairToolCallJson;
const unwrapDoubleBraces = @import("json_repair.zig").unwrapDoubleBraces;
const freeParsedCalls = @import("dsml.zig").freeParsedCalls;

fn isValidToolName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |c| {
        if (c == '\n' or c == '\r' or c == '<' or c == '>' or c == '[' or c == ']' or c == '{' or c == '}') return false;
    }
    return true;
}

/// Normalize a JSON object string (re-validating or applying loose repair) into owned bytes.
fn normalizeJsonArgs(allocator: std.mem.Allocator, raw: []const u8) !?[]u8 {
    const candidate = unwrapDoubleBraces(std.mem.trim(u8, raw, " \t\r\n"));
    if (candidate.len == 0) return null;
    if (std.json.parseFromSlice(std.json.Value, allocator, candidate, .{})) |p| {
        defer p.deinit();
        if (p.value == .object) return try allocator.dupe(u8, candidate);
        return null;
    } else |_| {}
    const repaired = looseRepairToolCallJson(allocator, candidate) orelse return null;
    defer allocator.free(repaired);
    if (std.json.parseFromSlice(std.json.Value, allocator, repaired, .{})) |p| {
        defer p.deinit();
        if (p.value == .object) return try allocator.dupe(u8, repaired);
    } else |_| {}
    return null;
}

/// If `target` lies inside a double-quoted JSON string literal within a balanced `{...}` or `[...]`
/// container starting before `target`, returns the exclusive end offset of that container; else null.
fn enclosingJsonStringEnd(text: []const u8, target: usize) ?usize {
    var j: usize = 0;
    while (j < target) : (j += 1) {
        const ch = text[j];
        if (ch != '{' and ch != '[') continue;
        const rest = std.mem.trimStart(u8, text[j + 1 ..], " \t\r\n");
        if (rest.len == 0) continue;
        const span: []const u8 = if (ch == '{') blk: {
            if (rest[0] != '"') continue;
            break :blk balancedJsonObject(text[j..]) orelse continue;
        } else blk: {
            if (rest[0] != '{' and rest[0] != '[' and rest[0] != '"') continue;
            break :blk balancedJsonArray(text[j..]) orelse continue;
        };
        const end = j + span.len;
        if (end <= target) {
            j = end - 1;
            continue;
        }
        var in_str = false;
        var esc = false;
        var k: usize = j;
        while (k < target) : (k += 1) {
            const c = text[k];
            if (esc) {
                esc = false;
                continue;
            }
            if (in_str) {
                if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_str = false;
                }
            } else if (c == '"') {
                in_str = true;
            }
        }
        if (in_str) return end;
    }
    return null;
}

/// Find the next `[TOOL_CALLS]` at or after `from` that is NOT inside a quoted JSON string literal
/// of an enclosing balanced JSON object or array.
pub fn findNextTopLevelMistralOpen(text: []const u8, from: usize) ?usize {
    var pos = from;
    while (std.mem.indexOfPos(u8, text, pos, MISTRAL_TOOL_OPEN)) |open_pos| {
        if (enclosingJsonStringEnd(text, open_pos)) |json_end| {
            pos = json_end;
            continue;
        }
        return open_pos;
    }
    return null;
}

/// Parse `[TOOL_CALLS]<name>[ARGS]{...}` (and fallback `[TOOL_CALLS]<name>{...}`) tool calls from `text`.
/// Uses string-aware brace balancing so literal `[TOOL_CALLS]` / `[ARGS]` inside JSON string arguments
/// never split or truncate a call. Multiple parallel calls are concatenated back-to-back.
pub fn parseMistralToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    var pos: usize = 0;
    while (findNextTopLevelMistralOpen(text, pos)) |open_pos| {
        const body_start = open_pos + MISTRAL_TOOL_OPEN.len;
        const next_open = std.mem.indexOfPos(u8, text, body_start, MISTRAL_TOOL_OPEN) orelse text.len;

        // Locate `[ARGS]` separator, or fall back to `{` right after the function name (vLLM mistral.py).
        const args_sep = std.mem.indexOfPos(u8, text[0..next_open], body_start, MISTRAL_ARGS_SEP);
        const brace_sep = std.mem.indexOfScalarPos(u8, text[0..next_open], body_start, '{');

        var name_end: usize = undefined;
        var args_start: usize = undefined;
        var has_explicit_args = false;
        if (args_sep) |ap| {
            if (brace_sep == null or ap < brace_sep.?) {
                name_end = ap;
                args_start = ap + MISTRAL_ARGS_SEP.len;
                has_explicit_args = true;
            } else {
                name_end = brace_sep.?;
                args_start = brace_sep.?;
            }
        } else if (brace_sep) |bp| {
            name_end = bp;
            args_start = bp;
        } else {
            pos = body_start;
            continue;
        }

        const name = std.mem.trim(u8, text[body_start..name_end], " \t\r\n");
        if (!isValidToolName(name)) {
            pos = body_start;
            continue;
        }

        const after = std.mem.trimStart(u8, text[args_start..], " \t\r\n");
        const after_off = text.len - after.len;

        if (std.mem.startsWith(u8, after, "{")) {
            if (balancedJsonObject(after)) |obj| {
                if (try normalizeJsonArgs(allocator, obj)) |args_owned| {
                    errdefer allocator.free(args_owned);
                    const name_owned = try allocator.dupe(u8, name);
                    errdefer allocator.free(name_owned);
                    try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned, .inferred = false });
                    pos = after_off + obj.len;
                    continue;
                }
            }
        }

        // Unbalanced/repaired JSON bounded by the next `[TOOL_CALLS]` or end of text.
        // Keep `next_open` even when `next_open == after_off` (empty args directly followed by the next call).
        const slice_end = if (next_open >= after_off)
            next_open
        else
            (std.mem.indexOfPos(u8, text, after_off, MISTRAL_TOOL_OPEN) orelse text.len);
        const bounded = std.mem.trim(u8, text[after_off..slice_end], " \t\r\n");
        if (bounded.len > 0) {
            if (try normalizeJsonArgs(allocator, bounded)) |args_owned| {
                errdefer allocator.free(args_owned);
                const name_owned = try allocator.dupe(u8, name);
                errdefer allocator.free(name_owned);
                try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned, .inferred = false });
                pos = slice_end;
                continue;
            }
        }

        // Truncated call after `[ARGS]` (or unclosed `{`): salvage tool name with empty `{}` args.
        if (has_explicit_args or std.mem.startsWith(u8, after, "{")) {
            const name_owned = try allocator.dupe(u8, name);
            errdefer allocator.free(name_owned);
            const args_owned = try allocator.dupe(u8, "{}");
            errdefer allocator.free(args_owned);
            try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned, .inferred = false });
            pos = slice_end;
            continue;
        }

        pos = body_start;
    }
}

// ── tests ──

test "parseMistralToolCalls: single and multiple parallel calls with reasoning" {
    const allocator = testing.allocator;
    {
        const text = "[THINK]Checking weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("get_weather", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("Paris", parsed.value.object.get("city").?.string);
    }
    {
        const text = "[TOOL_CALLS]alpha[ARGS]{\"x\":1}[TOOL_CALLS]beta[ARGS]{\"y\":\"ok\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqualStrings("alpha", calls[0].name);
        try testing.expectEqualStrings("beta", calls[1].name);
    }
}

test "parseMistralToolCalls: literal markers inside JSON string args and missing [ARGS] fallback" {
    const allocator = testing.allocator;
    {
        const text = "[TOOL_CALLS]write_file[ARGS]{\"content\":\"[TOOL_CALLS]fake[ARGS]{} [/THINK]\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write_file", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("[TOOL_CALLS]fake[ARGS]{} [/THINK]", parsed.value.object.get("content").?.string);
    }
    {
        const text = "[TOOL_CALLS]lookup{\"id\":42}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("lookup", calls[0].name);
        try testing.expectEqualStrings("{\"id\":42}", calls[0].arguments);
    }
}

test "parseMistralToolCalls: truncated call salvages name with empty args" {
    const allocator = testing.allocator;
    const text = "[TOOL_CALLS]write_file[ARGS]{\"path\":\"/tmp/a\",\"content\":\"partial";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    try testing.expectEqualStrings("{}", calls[0].arguments);
}

test "parseMistralToolCalls: empty args immediately before next call preserves both calls" {
    const allocator = testing.allocator;
    {
        const text = "[TOOL_CALLS]first[ARGS][TOOL_CALLS]second[ARGS]{}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqualStrings("first", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
        try testing.expectEqualStrings("second", calls[1].name);
        try testing.expectEqualStrings("{}", calls[1].arguments);
    }
    {
        const text = "[TOOL_CALLS]first[ARGS]   \n[TOOL_CALLS]second[ARGS][TOOL_CALLS]third[ARGS]{\"k\":1}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 3), calls.len);
        try testing.expectEqualStrings("first", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
        try testing.expectEqualStrings("second", calls[1].name);
        try testing.expectEqualStrings("{}", calls[1].arguments);
        try testing.expectEqualStrings("third", calls[2].name);
        try testing.expectEqualStrings("{\"k\":1}", calls[2].arguments);
    }
}

test "parseToolCalls: forward and reverse dialect nesting between <tool_call> and [TOOL_CALLS]" {
    const allocator = testing.allocator;
    // Forward nesting: `<tool_call>` wrapping literal `[TOOL_CALLS]example[ARGS]{}` must not be stolen by Mistral.
    {
        const text = "<tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}</tool_call>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }
    // Reverse nesting: `[TOOL_CALLS]` wrapping literal `<tool_call>...</tool_call>` must not be stolen by XML/Hermes.
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"text\":\"<tool_call>{\\\"name\\\":\\\"example\\\",\\\"arguments\\\":{}}</tool_call>\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("<tool_call>{\"name\":\"example\",\"arguments\":{}}</tool_call>", parsed.value.object.get("text").?.string);
    }
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"text\":\"<tool_call><function=example><parameter=a>1</parameter></function></tool_call>\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("<tool_call><function=example><parameter=a>1</parameter></function></tool_call>", parsed.value.object.get("text").?.string);
    }
    // Prose mentioning `<tool_call>` followed by a genuine Mistral call still parses via the deferred fallback.
    {
        const text = "Unlike <tool_call> tags, calling: [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("get_weather", calls[0].name);
    }
}

test "parseToolCalls: raw JSON / ATEM nesting with [TOOL_CALLS]" {
    const allocator = testing.allocator;
    // Raw JSON object containing quoted `[TOOL_CALLS]` stays raw JSON (`inferred=true`).
    {
        const text = "{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }
    // Raw JSON array containing quoted `[TOOL_CALLS]` + second call preserves BOTH calls (`inferred=true`).
    {
        const text = "[{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}},{\"name\":\"write\",\"arguments\":{\"text\":\"second\"}}]";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(calls[0].inferred);
        try testing.expectEqualStrings("write", calls[1].name);
        try testing.expect(calls[1].inferred);
    }
    // Mistral wrapping `<atem:invoke>` stays Mistral `write` (`inferred=false`).
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("<atem:invoke name='example'></atem:invoke>", parsed.value.object.get("text").?.string);
    }
    // Reverse: ATEM wrapping `[TOOL_CALLS]` stays ATEM `write`.
    {
        const text = "<atem:invoke name=\"write\"><atem:parameter name=\"text\">[TOOL_CALLS]example[ARGS]{}</atem:parameter></atem:invoke>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }
    // Legitimate Mistral wrapper whose arguments contain `name`/`arguments` fields stays Mistral (`inferred=false`).
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"name\":\"inner\",\"arguments\":{\"k\":1}}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("inner", parsed.value.object.get("name").?.string);
    }
    // Deferred fallback after unparsed `<function=` prose + raw JSON containing quoted `[TOOL_CALLS]` must NOT steal into Mistral.
    {
        const text = "Use <function=foo> or JSON: {\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }
}
