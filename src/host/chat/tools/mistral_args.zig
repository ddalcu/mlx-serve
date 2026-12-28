//! Mistral v11+ / v15 tool-call parser (`[TOOL_CALLS]<name>[ARGS]{...}`).

const std = @import("std");
const testing = std.testing;
const log = @import("../../../sdk/util/log.zig");

const MISTRAL_TOOL_OPEN = @import("../reasoning/think_tags.zig").MISTRAL_TOOL_OPEN;
const MISTRAL_ARGS_SEP = @import("../reasoning/think_tags.zig").MISTRAL_ARGS_SEP;
const ParsedToolCall = @import("parse.zig").ParsedToolCall;
const parseToolCalls = @import("parse.zig").parseToolCalls;
const balancedJsonObject = @import("json_infer.zig").balancedJsonObject;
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

/// One line for a call whose args stay unread: what broke and where, never the text itself.
fn logUnreadArgs(allocator: std.mem.Allocator, name: []const u8, args: []const u8) void {
    if (!log.enabled(.info)) return;
    var scanner = std.json.Scanner.initCompleteInput(allocator, args);
    defer scanner.deinit();
    var diag = std.json.Diagnostics{};
    scanner.enableDiagnostics(&diag);
    const reason = if (std.json.parseFromTokenSource(std.json.Value, allocator, &scanner, .{})) |p| blk: {
        p.deinit();
        break :blk "not an object";
    } else |err| @errorName(err);
    log.info("  [tool-parse] unread args for '{s}' → empty object ({s} at byte {d} of {d})\n", .{ name, reason, diag.getByteOffset(), args.len });
}

fn isJsonOutsideByte(c: u8) bool {
    return switch (c) {
        ' ', '\t', '\n', '\r', '{', '}', '[', ']', ':', ',', '"', '0'...'9', '-', '+', '.', 'e', 'E', 't', 'r', 'u', 'f', 'a', 'l', 's', 'n' => true,
        else => false,
    };
}

/// If `target` lies inside a double-quoted JSON string literal within a `{...}` or `[...]`
/// container starting before `target` (balanced OR truncated at EOF), returns the exclusive end
/// offset of that container (or `text.len` when truncated); else null.
/// Validates JSON syntax outside strings (including `,`/`}`/`]`/`:` after closing quotes) so
/// stray prose like `{"k": "val [TOOL_CALLS]write[ARGS]{"text":"ok"}` is never misclassified.
fn enclosingJsonStringEnd(text: []const u8, target: usize) ?usize {
    var j: usize = 0;
    while (j < target) : (j += 1) {
        const ch = text[j];
        if (ch != '{' and ch != '[') continue;
        const rest = std.mem.trimStart(u8, text[j + 1 ..], " \t\r\n");
        if (rest.len == 0) continue;
        if (ch == '{') {
            if (rest[0] != '"') continue;
        } else {
            if (rest[0] != '{' and rest[0] != '[' and rest[0] != '"') continue;
        }

        var depth: usize = 0;
        var in_str = false;
        var esc = false;
        var expect_delim = false;
        var target_in_str = false;
        var valid = true;
        var closed_end: ?usize = null;

        var k: usize = j;
        while (k < text.len) : (k += 1) {
            if (k == target) {
                if (!in_str) {
                    valid = false;
                    break;
                }
                target_in_str = true;
            }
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
                    expect_delim = true;
                }
                continue;
            }
            if (expect_delim) {
                if (c == ' ' or c == '\t' or c == '\n' or c == '\r') continue;
                if (c != ',' and c != '}' and c != ']' and c != ':') {
                    valid = false;
                    break;
                }
                expect_delim = false;
            }
            if (!isJsonOutsideByte(c)) {
                valid = false;
                break;
            }
            switch (c) {
                '"' => in_str = true,
                '{', '[' => depth += 1,
                '}', ']' => {
                    if (depth == 0) {
                        valid = false;
                        break;
                    }
                    depth -= 1;
                    if (depth == 0) {
                        closed_end = k + 1;
                        break;
                    }
                },
                else => {},
            }
        }

        if (!valid) continue;
        if (closed_end) |end| {
            if (end <= target) {
                j = end - 1;
                continue;
            }
            if (target_in_str) return end;
        } else if (target_in_str and depth > 0) {
            return text.len;
        }
    }
    return null;
}

/// Find the next `[TOOL_CALLS]` at or after `json_start` that occurs OUTSIDE a JSON string literal
/// (starting at the `{` of an unbalanced/truncated JSON object), or `text.len` if none.
fn findNextUnquotedMistralOpen(text: []const u8, json_start: usize) usize {
    var in_str = false;
    var esc = false;
    var i = json_start;
    while (i < text.len) : (i += 1) {
        const c = text[i];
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
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (std.mem.startsWith(u8, text[i..], MISTRAL_TOOL_OPEN)) return i;
    }
    return text.len;
}

/// Find the next `[TOOL_CALLS]` at or after `from` that is NOT inside a quoted JSON string literal
/// of an enclosing JSON object or array (balanced or truncated).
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

        // Unbalanced/repaired JSON bounded by the next unquoted `[TOOL_CALLS]` or end of text.
        // When `after` begins a JSON object (`{`), walk string-aware so a quoted `[TOOL_CALLS]`
        // inside a truncated JSON string never splits the call or spawns a phantom second call.
        // When `after` does not begin `{`, keep `next_open` even when `next_open == after_off`
        // (empty args directly followed by the next call).
        const slice_end = if (std.mem.startsWith(u8, after, "{"))
            findNextUnquotedMistralOpen(text, after_off)
        else if (next_open >= after_off)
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
            if (bounded.len > 0) logUnreadArgs(allocator, name, bounded);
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
        const text = "Use <function=foo> or JSON:\n{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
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

test "parseToolCalls: truncated quoted [TOOL_CALLS] prefixes and prose tag before outer Mistral" {
    const allocator = testing.allocator;
    // Every prefix of raw JSON or Mistral wrapping a quoted `[TOOL_CALLS]example[ARGS]{}` must NEVER emit `example`.
    const full_raw = "{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
    for (0..full_raw.len + 1) |n| {
        if (try parseToolCalls(allocator, full_raw[0..n])) |calls| {
            defer freeParsedCalls(calls);
            try testing.expectEqual(@as(usize, 1), calls.len);
            try testing.expectEqualStrings("write", calls[0].name);
            try testing.expect(calls[0].inferred);
        }
    }
    const full_mistral = "[TOOL_CALLS]write[ARGS]{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}";
    for (0..full_mistral.len + 1) |n| {
        if (try parseToolCalls(allocator, full_mistral[0..n])) |calls| {
            defer freeParsedCalls(calls);
            try testing.expectEqual(@as(usize, 1), calls.len);
            try testing.expectEqualStrings("write", calls[0].name);
            try testing.expect(!calls[0].inferred);
        }
    }
    // Prose mentioning `<tool_call>` before an outer Mistral call wrapping `<atem:invoke>` stays Mistral `write`.
    {
        const text = "I'll write the <tool_call> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("<atem:invoke name='example'></atem:invoke>", parsed.value.object.get("text").?.string);
    }
    // Fake `[TOOL_CALLS]` prose before a real `<atem:invoke>` call still falls back to ATEM.
    {
        const text = "Skip [TOOL_CALLS] syntax here. <atem:invoke name=\"write\"><atem:parameter name=\"text\">ok</atem:parameter></atem:invoke>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("write", calls[0].name);
    }
}

test "parseMistralToolCalls: a call whose args cannot be read leaves one log line without their text" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root: [512]u8 = undefined;
    const path = try std.fmt.allocPrint(allocator, "{s}/args.log", .{root[0..try tmp.dir.realPath(testing.io, &root)]});
    defer allocator.free(path);
    try log.openFile(path, 0);
    defer log.closeFile();
    for ([_][]const u8{
        "[TOOL_CALLS]write_file[ARGS]{\"path\":\"/tmp/secret",
        "[TOOL_CALLS]read_file[ARGS]{\"path\":\"/tmp/b\"}",
        "[TOOL_CALLS]now[ARGS]",
    }) |text| freeParsedCalls((try parseToolCalls(allocator, text)).?);
    const out = try tmp.dir.readFileAlloc(testing.io, "args.log", allocator, .limited(1 << 16));
    defer allocator.free(out);
    try testing.expectEqual(1, std.mem.count(u8, out, "[tool-parse] unread args for"));
    try testing.expect(std.mem.indexOf(u8, out, "unread args for 'write_file'") != null);
    try testing.expect(std.mem.indexOf(u8, out, "secret") == null);
}
