//! `tool_choice` enforcement: `ForcedTool`, the forced opener, the tool system prompt.

const std = @import("std");
const testing = std.testing;

/// `tool_choice` that obliges a call: any declared tool, or the named one.
pub const ForcedTool = union(enum) { any, name: []const u8 };

/// The prompt line for a forced choice; the caller frees it.
pub fn toolChoiceInstruction(allocator: std.mem.Allocator, forced: ForcedTool) ![]u8 {
    return switch (forced) {
        .any => allocator.dupe(u8, "\nYou MUST call one of the available functions. Do not respond with text."),
        .name => |n| std.fmt.allocPrint(allocator, "\nYou MUST call the function \"{s}\". Do not respond with text.", .{n}),
    };
}

/// Whether a request's `tools` array declares `name`, as `function.name`
/// (chat completions) or a top-level `name` (Anthropic, Responses).
pub fn toolsDeclare(tools: ?std.json.Value, name: []const u8) bool {
    const arr = tools orelse return false;
    if (arr != .array) return false;
    for (arr.array.items) |t| {
        if (std.mem.eql(u8, toolName(t) orelse continue, name)) return true;
    }
    return false;
}

pub fn declaresTools(tools: ?std.json.Value) bool {
    const t = tools orelse return false;
    return t == .array and t.array.items.len > 0;
}

fn toolName(t: std.json.Value) ?[]const u8 {
    if (t != .object) return null;
    const holder = if (t.object.get("function")) |f| f else t;
    if (holder != .object) return null;
    const n = holder.object.get("name") orelse return null;
    return if (n == .string) n.string else null;
}

/// A forced choice over a request that declares ONE tool is that tool, so the opener spells its name: a bare opener
/// leaves the name to the model, and an off-topic prompt drew `call` (#1153). The name borrows from `tools`.
pub fn narrowForced(forced: ForcedTool, tools: ?std.json.Value) ForcedTool {
    if (forced != .any) return forced;
    const arr = tools orelse return forced;
    if (arr != .array or arr.array.items.len != 1) return forced;
    return .{ .name = toolName(arr.array.items[0]) orelse return forced };
}

/// The assistant text that commits a tool call in the template's own dialect,
/// or null for a dialect we cannot spell (the instruction line alone asks then).
pub fn forcedToolOpener(allocator: std.mem.Allocator, template: []const u8, forced: ForcedTool) !?[]u8 {
    // The pair, escaped or literal: Llama 3.1 spells a different `<function=` dialect.
    if (std.mem.indexOf(u8, template, "<tool_call>\\n<function=") != null or
        std.mem.indexOf(u8, template, "<tool_call>\n<function=") != null)
    {
        return switch (forced) {
            // Not past `=`: the pre-tokenizer joins it to the name (`=get`), so a lone `=` steers the name.
            .any => try allocator.dupe(u8, "<tool_call>\n<function"),
            .name => |n| try std.fmt.allocPrint(allocator, "<tool_call>\n<function={s}>\n", .{n}),
        };
    }
    if (std.mem.indexOf(u8, template, "<ctrl3>") != null and
        std.mem.indexOf(u8, template, "<ctrl4>") != null)
    {
        return switch (forced) {
            .any => try allocator.dupe(u8, "<ctrl3>{\"name\":\""),
            .name => |n| try std.fmt.allocPrint(allocator, "<ctrl3>{{\"name\":\"{s}\",\"arguments\":", .{n}),
        };
    }
    if (std.mem.indexOf(u8, template, "[TOOL_CALLS]") != null and
        std.mem.indexOf(u8, template, "[ARGS]") != null)
    {
        return switch (forced) {
            .any => try allocator.dupe(u8, "[TOOL_CALLS]"),
            // Not past `[ARGS]`: the tokenizer writes `{"` as one token, and a lone `{` splits it.
            .name => |n| try std.fmt.allocPrint(allocator, "[TOOL_CALLS]{s}[ARGS]", .{n}),
        };
    }
    return null;
}

/// The call opener the name window opens after: an atomic token in the XML dialect.
pub const NAME_WINDOW_OPENER = "<tool_call>";

/// What follows `NAME_WINDOW_OPENER` up to each declared name's `>`, in the XML dialect (`forcedToolOpener`'s
/// first arm); null for another dialect, or when a tool has no name or one the dialect cannot close. `aliases` are
/// the other names the server resolves a call by (a namespaced tool's bare name): leaving one out would force the
/// model that types it into another tool.
pub fn nameWindowSpellings(allocator: std.mem.Allocator, template: []const u8, tools_json: []const u8, aliases: []const []const u8) !?[]const []const u8 {
    const any = (try forcedToolOpener(allocator, template, .any)) orelse return null;
    defer allocator.free(any);
    if (!std.mem.eql(u8, any, NAME_WINDOW_OPENER ++ "\n<function")) return null;
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .array or parsed.value.array.items.len == 0) return null;
    const tools = parsed.value.array.items;
    const out = try allocator.alloc([]const u8, tools.len + aliases.len);
    var n: usize = 0;
    errdefer {
        for (out[0..n]) |sp| allocator.free(sp);
        allocator.free(out);
    }
    for (0..out.len) |i| {
        const name = if (i < tools.len) toolName(tools[i]) orelse "" else aliases[i - tools.len];
        if (name.len == 0 or std.mem.indexOfAny(u8, name, ">\n") != null) {
            for (out[0..n]) |sp| allocator.free(sp);
            allocator.free(out);
            return null;
        }
        out[n] = try std.fmt.allocPrint(allocator, "\n<function={s}>", .{name});
        n += 1;
    }
    return out;
}

/// Append tool definitions as a system prompt section.
pub fn appendToolSystemPrompt(allocator: std.mem.Allocator, result_buf: *std.ArrayList(u8), tools_json: []const u8, tool_choice_instruction: ?[]const u8) !void {
    try result_buf.appendSlice(allocator,
        \\You are a helpful assistant with access to the following functions. To call a function, respond with a JSON object in the following format:
        \\<tool_call>
        \\{"name": "function_name", "arguments": {"arg1": "value1"}}
        \\</tool_call>
        \\
        \\Available functions:
        \\
    );
    try result_buf.appendSlice(allocator, tools_json);
    if (tool_choice_instruction) |instr| {
        try result_buf.appendSlice(allocator, instr);
    }
}

// ── Tests ──

// ── tests ──

test "toolChoiceInstruction: one line per forced choice" {
    const allocator = testing.allocator;
    const any = try toolChoiceInstruction(allocator, .any);
    defer allocator.free(any);
    try testing.expectEqualStrings("\nYou MUST call one of the available functions. Do not respond with text.", any);
    const named = try toolChoiceInstruction(allocator, .{ .name = "calculator" });
    defer allocator.free(named);
    try testing.expectEqualStrings("\nYou MUST call the function \"calculator\". Do not respond with text.", named);
}

test "toolsDeclare: a name in the OpenAI, Anthropic or Responses tool shape" {
    const body =
        \\{"chat":[{"type":"function","function":{"name":"calculator"}}],"flat":[{"name":"probe_ping"}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const chat = parsed.value.object.get("chat");
    const flat = parsed.value.object.get("flat");
    try testing.expect(toolsDeclare(chat, "calculator"));
    try testing.expect(!toolsDeclare(chat, "bogus"));
    try testing.expect(toolsDeclare(flat, "probe_ping"));
    try testing.expect(!toolsDeclare(null, "calculator"));
}

test "nameWindowSpellings: one spelling per declared name and alias in the XML dialect, none elsewhere or for a nameless tool" {
    const a = testing.allocator;
    const xml = "{{ '<tool_call>\\n<function=' + name + '>' }}";
    const sp = (try nameWindowSpellings(a, xml, "[{\"type\":\"function\",\"function\":{\"name\":\"read\"}},{\"name\":\"fs__read_file\"}]", &.{"read_file"})).?;
    defer {
        for (sp) |x| a.free(x);
        a.free(sp);
    }
    try testing.expectEqual(@as(usize, 3), sp.len);
    try testing.expectEqualStrings("\n<function=read>", sp[0]);
    try testing.expectEqualStrings("\n<function=fs__read_file>", sp[1]);
    try testing.expectEqualStrings("\n<function=read_file>", sp[2]);
    try testing.expect(try nameWindowSpellings(a, xml, "[{\"type\":\"web_search\"}]", &.{}) == null);
    try testing.expect(try nameWindowSpellings(a, xml, "[]", &.{}) == null);
    try testing.expect(try nameWindowSpellings(a, "[TOOL_CALLS] [ARGS]", "[{\"name\":\"read\"}]", &.{}) == null);
}

test "narrowForced: a forced choice over one declared tool names it; several tools or a named choice stay" {
    const body =
        \\{"one":[{"type":"function","function":{"name":"get_weather"}}],"flat":[{"name":"probe_ping"}],
        \\ "two":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"b"}}],"odd":[{"type":"web_search"}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try testing.expectEqualStrings("get_weather", narrowForced(.any, o.get("one")).name);
    try testing.expectEqualStrings("probe_ping", narrowForced(.any, o.get("flat")).name);
    try testing.expect(narrowForced(.any, o.get("two")) == .any);
    try testing.expect(narrowForced(.any, o.get("odd")) == .any);
    try testing.expect(narrowForced(.any, null) == .any);
    try testing.expectEqualStrings("b", narrowForced(.{ .name = "b" }, o.get("one")).name);
}

test "forcedToolOpener: the Mistral dialect stops at [ARGS] and leaves the object to the model" {
    const a = testing.allocator;
    const named = (try forcedToolOpener(a, "[TOOL_CALLS] [ARGS]", .{ .name = "get_weather" })).?;
    defer a.free(named);
    // Tekken writes `{"` as one token: after a lone `{` the model answered `{...}`, so the call had no arguments.
    try testing.expectEqualStrings("[TOOL_CALLS]get_weather[ARGS]", named);
    const any = (try forcedToolOpener(a, "[TOOL_CALLS] [ARGS]", .any)).?;
    defer a.free(any);
    try testing.expectEqualStrings("[TOOL_CALLS]", any);
}

test "forcedToolOpener: the XML dialect commits a call in the template's own spelling" {
    const allocator = testing.allocator;
    const qwen = @embedFile("../../../fixtures/qwen38_chat_template.jinja");
    const any = (try forcedToolOpener(allocator, qwen, .any)).?;
    defer allocator.free(any);
    try testing.expectEqualStrings("<tool_call>\n<function", any);
    const named = (try forcedToolOpener(allocator, qwen, .{ .name = "calculator" })).?;
    defer allocator.free(named);
    try testing.expectEqualStrings("<tool_call>\n<function=calculator>\n", named);
    try testing.expect(try forcedToolOpener(allocator, "<function=example>{}</function>", .any) == null);
    // A dialect we cannot spell keeps the instruction line only.
    try testing.expect(try forcedToolOpener(allocator, @embedFile("../../../fixtures/glm5_next_chat_template.jinja"), .any) == null);
}
