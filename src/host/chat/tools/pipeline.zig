//! parseToolCallsForRequest chokepoint, finish reason, tool deltas

const std = @import("std");
const crt = @import("../../../sdk/util/crt.zig");
const chat_mod = @import("../chat.zig");
const log = @import("../../../sdk/util/log.zig");
const http_server = @import("../../http/server.zig");

const json_text = @import("../../../sdk/util/json_text.zig");

/// The auto budget's own tightness question: under a quarter of the window left.
pub fn autoBudgetWindowTight(remaining: u32, effective_ctx: u32) bool {
    return remaining < effective_ctx / 4;
}

/// Finish reason for a response whose generated text yielded tool calls.
/// A TRUNCATED generation ("length": max_tokens or the request timeout) must
/// keep reporting "length" even when the cut-off text salvaged a partial tool
/// call (the truncated-opener recovery in chat.parseToolCalls) — clients key
/// their truncation recovery on it (the app's chunk-and-retry nudge fires on
/// finish_reason "length" + tool calls present). Overriding to "tool_calls"
/// hides the cut: the client executes a half-argument call, blames the model
/// ("you sent no content"), and the model re-emits the same doomed mega-call.
pub fn toolCallFinishReason(pre_parse: []const u8) []const u8 {
    return if (std.mem.eql(u8, pre_parse, "length")) "length" else "tool_calls";
}

/// The `tool_calls` array of one streamed chat-completions delta. The caller
/// supplies a generated id; the name and arguments are encoded as JSON strings.
pub fn streamToolCallDelta(allocator: std.mem.Allocator, index: usize, id: []const u8, name: []const u8, arguments: []const u8) ![]u8 {
    const prefix = "[{{\"index\":{d},\"id\":\"{s}\",\"type\":\"function\",\"function\":{{\"name\":";
    const between = ",\"arguments\":";
    const suffix = "}}]";
    const overhead = comptime std.fmt.count(prefix, .{ std.math.maxInt(usize), "" }) + between.len + suffix.len + 4;
    var out = try std.Io.Writer.Allocating.initCapacity(allocator, overhead + id.len + name.len + arguments.len);
    defer out.deinit();
    const writer = &out.writer;
    writer.print(prefix, .{ index, id }) catch return error.OutOfMemory;
    json_text.write(writer, name) catch return error.OutOfMemory;
    writer.writeAll(between) catch return error.OutOfMemory;
    json_text.write(writer, arguments) catch return error.OutOfMemory;
    writer.writeAll(suffix) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

/// A repetition-loop cut may land inside an otherwise recognizable tool call.
/// Never emit that buffer as executable work: unlike a genuine max-token cut,
/// this intentional stop must not ask clients to recover by compacting/retrying.
pub fn shouldParseToolCalls(finish_details: ?[]const u8) bool {
    const d = finish_details orelse return true;
    return !std.mem.eql(u8, d, "repetition_loop");
}

/// The text a finished generation's tool calls are parsed from. A thought the TEMPLATE opened and the model
/// never closed is reasoning to its last byte, so a call written in it is not work, also when the generation
/// ended on EOS (finish "stop"): a call inside the think block is never recovered (docs/gotchas/tool-calling.md).
pub fn toolParseText(text: []const u8, opened_by_template: bool) []const u8 {
    if (opened_by_template and chat_mod.splitThinkBlockKeepingMarkup(text, true, true, null).content.len == 0) return "";
    return text;
}

/// The `finish_details` object emitted BESIDE `finish_reason` on a choice,
/// or "" when there is nothing to say. Comes with its leading comma so call
/// sites splice it straight into the choice literal.
///
/// The loop guard uses `finish_reason: "stop"`; the sibling preserves why the
/// server stopped without overloading "length" (which makes agents run output-
/// or context-exhaustion recovery). OpenAI's deprecated `finish_details` is the
/// closest precedent, and conforming clients ignore keys they don't know.
pub fn finishDetailsField(reason: []const u8, details: ?[]const u8) []const u8 {
    const d = details orelse return "";
    // Every emitter can override the slot's reason after the fact. Gate on the
    // reason actually being emitted so a cause never accompanies a genuine
    // length exhaustion, tool completion, or client disconnect.
    if (!std.mem.eql(u8, reason, "stop")) return "";
    // One known value today; a switch here keeps an unknown string from
    // reaching the wire as an unescaped literal.
    if (std.mem.eql(u8, d, "repetition_loop")) return ",\"finish_details\":{\"type\":\"repetition_loop\"}";
    return "";
}

/// Tokens a client should be shown after a loop cut: everything before the
/// degenerate span. `start` is an index into the SAME emitted-token sequence,
/// but it is computed from the generator's own list, so it is clamped rather
/// than trusted — a mismatch must degrade to "emit everything", never to a
/// slice out of bounds.
pub fn loopTrimmedIds(ids: []const u32, start: ?usize) []const u32 {
    const s = start orelse return ids;
    if (s >= ids.len) return ids;
    return ids[0..s];
}

/// Debug-only corpus-harvest aid (`MLX_SERVE_RAW_DUMP_FILE`). Appends ONE framed
/// record per tools request: the DECLARED TOOLS SCHEMA and the raw pre-parse text
/// together, written at the one site where both are in scope. Correlating them
/// any other way is unsound — the debug log truncates lines at 16 KB (so a large
/// request body never re-parses, and a harvester silently pairs a model output
/// with some EARLIER request's schema), and concurrent requests interleave.
///
/// Framing is by byte COUNT, never a delimiter: both payloads are arbitrary bytes
/// and any sentinel can occur inside them. libc `write(2)` like log.zig's sink
/// (callers here carry no `Io`); O_APPEND keeps conn threads from interleaving.
pub fn appendRawToolDump(path: []const u8, tools_json: ?[]const u8, text: []const u8) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len == 0 or path.len >= path_buf.len) return;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);

    const fd = crt.openWrite(path_z, false);
    if (fd < 0) return;
    defer crt.close(fd);

    const tools = tools_json orelse "";
    var hdr: [96]u8 = undefined;
    const h = std.fmt.bufPrint(&hdr, "\n===MLX_RAW_DUMP tools={d} raw={d}===\n", .{ tools.len, text.len }) catch return;
    _ = crt.write(fd, h);
    if (tools.len > 0) _ = crt.write(fd, tools);
    if (text.len > 0) _ = crt.write(fd, text);
}

/// The ONE tool-call extraction path for every HTTP surface: parse, fall back to
/// bare-JSON inference, then coerce the arguments to the schema the request
/// declared. Every surface must go through this — a site that calls
/// `chat_mod.parseToolCalls` directly silently reintroduces the value-spelling
/// type-inference bug (a boolean param arriving as the string "False") on that
/// surface alone, which no output-equality test can see.
pub fn parseToolCallsForRequest(
    allocator: std.mem.Allocator,
    text: []const u8,
    tools_json: ?[]const u8,
    /// OpenAI `parallel_tool_calls` (Anthropic spelling:
    /// !tool_choice.disable_parallel_tool_use). false = the client accepts AT
    /// MOST ONE call per response, so the chokepoint keeps the first parsed
    /// call and drops the rest (the model re-issues them next round after the
    /// first result). Deliberately NOT gated by --no-tool-autocorrect:
    /// client-requested behavior, not a repair heuristic.
    allow_parallel: bool,
) !?[]chat_mod.ParsedToolCall {
    return parseToolCallsForRequestOpts(allocator, text, tools_json, allow_parallel, true, true);
}

/// Same chokepoint for post-think content whose reasoning block was already removed.
pub fn parseToolCallsForRequestContent(
    allocator: std.mem.Allocator,
    text: []const u8,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) !?[]chat_mod.ParsedToolCall {
    return parseToolCallsForRequestOpts(allocator, text, tools_json, allow_parallel, false, false);
}

const SplitResponse = @import("../reasoning/request.zig").SplitResponse;

/// Parse tool calls after splitting reasoning once by dialect: `.bare_think` and `.gemma` pass
/// only the separated answer without re-scanning for reasoning tags; channel-header dialects
/// keep their segment headers (with Muse's `to=self` reasoning stripped before parsing).
pub fn parseToolCallsForDialect(
    allocator: std.mem.Allocator,
    raw_text: []const u8,
    split_content: []const u8,
    dialect: ?chat_mod.Dialect,
    opens_think: bool,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) !?[]chat_mod.ParsedToolCall {
    const d = dialect orelse return parseToolCallsForRequest(allocator, toolParseText(raw_text, opens_think), tools_json, allow_parallel);
    return switch (d) {
        .bare_think, .suffixed_think, .gemma => parseToolCallsForRequestContent(allocator, split_content, tools_json, allow_parallel),
        .muse => parseToolCallsForRequestOpts(allocator, raw_text, tools_json, allow_parallel, false, true),
        .harmony, .inkling => parseToolCallsForRequestContent(allocator, raw_text, tools_json, allow_parallel),
    };
}

/// Shared end-of-stream tool parse over `ReasoningGate.toolParsePlan`.
pub fn parseToolCallsFromPlan(
    allocator: std.mem.Allocator,
    plan: chat_mod.ToolParsePlan,
    dialect: ?chat_mod.Dialect,
    opens_think: bool,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) !?[]chat_mod.ParsedToolCall {
    if (plan.content_only) {
        if (plan.text.len == 0) return null;
        return parseToolCallsForRequestContent(allocator, plan.text, tools_json, allow_parallel);
    }
    return parseToolCallsForDialect(allocator, plan.raw_text, plan.text, dialect, opens_think, tools_json, allow_parallel);
}

/// Shared non-stream / Responses tool parse over `SplitResponse`.
pub fn parseToolCallsFromSplit(
    allocator: std.mem.Allocator,
    split: SplitResponse,
    dialect: ?chat_mod.Dialect,
    opens_think: bool,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) !?[]chat_mod.ParsedToolCall {
    if (split.parse_content_only) {
        if (split.content_for_tools.len == 0) return null;
        return parseToolCallsForRequestContent(allocator, split.content_for_tools, tools_json, allow_parallel);
    }
    return parseToolCallsForDialect(allocator, split.final_text, split.content_for_tools, dialect, opens_think, tools_json, allow_parallel);
}

fn parseToolCallsForRequestOpts(
    allocator: std.mem.Allocator,
    text: []const u8,
    tools_json: ?[]const u8,
    allow_parallel: bool,
    strip_think: bool,
    strip_muse_reasoning: bool,
) !?[]chat_mod.ParsedToolCall {
    // Muse plans its call inside the private to=self segment before making it: only the other segments call.
    const stripped = if (strip_muse_reasoning) try chat_mod.withoutMuseReasoning(allocator, text) else null;
    defer if (stripped) |t| allocator.free(t);
    const src = stripped orelse text;
    var parsed_calls = try @import("parse.zig").parseToolCallsWithSchema(allocator, src, strip_think, if (http_server.g_tool_autocorrect) tools_json else null);
    // Heuristically-inferred raw-JSON calls must name a DECLARED tool — a
    // truncated data object ({"name": "George Washington", …}) is not a call.
    // Deliberately NOT gated on g_tool_autocorrect: this corrects our own
    // heuristic's false positive, not the model's output.
    if (parsed_calls) |c| {
        if (tools_json) |tj| parsed_calls = try chat_mod.filterInferredBySchema(allocator, c, tj);
    }
    var calls = parsed_calls orelse
        (if (tools_json) |tj|
            (if (strip_think)
                try chat_mod.inferBareJsonToolCalls(allocator, src, tj)
            else
                try chat_mod.inferBareJsonToolCallsFromContent(allocator, src, tj))
        else
            null) orelse
        return null;
    if (!allow_parallel and calls.len > 1) {
        log.info("  parallel_tool_calls=false: clamping {d} parsed calls to the first\n", .{calls.len});
        for (calls[1..]) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        const kept = calls[0];
        allocator.free(calls);
        const one = try allocator.alloc(chat_mod.ParsedToolCall, 1);
        one[0] = kept;
        calls = one;
    }
    if (http_server.g_tool_autocorrect) {
        if (tools_json) |tj| {
            // Order matters: put a buried required param back where the schema
            // says it lives BEFORE coercing types, so the hoisted value is
            // type-checked like any other top-level arg.
            try chat_mod.hoistMisplacedRequiredParams(allocator, calls, tj);
            try chat_mod.coerceToolArgsToSchema(allocator, calls, tj);
        }
    }
    return calls;
}

// ── tests ──

test "streamed tool-call delta escapes the name and arguments (#748)" {
    const allocator = std.testing.allocator;
    const name = "read_file\n</parameter \"x\" \\";
    const args = "{\"path\":\"a\\nb\"}";
    const delta = try streamToolCallDelta(allocator, 0, "call_1_0", name, args);
    defer allocator.free(delta);
    try std.testing.expect(std.mem.indexOfScalar(u8, delta, '\n') == null);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, delta, .{});
    defer parsed.deinit();
    const function = parsed.value.array.items[0].object.get("function").?.object;
    try std.testing.expectEqualStrings(name, function.get("name").?.string);
    try std.testing.expectEqualStrings(args, function.get("arguments").?.string);
}

test "streamed tool-call delta preserves the wire bytes" {
    const allocator = std.testing.allocator;
    const delta = try streamToolCallDelta(allocator, 42, "call_1_42", "né\xff\"\x00", "a\\b\n\t🙂");
    defer allocator.free(delta);
    try std.testing.expectEqualStrings(
        \\[{"index":42,"id":"call_1_42","type":"function","function":{"name":"né�\"\u0000","arguments":"a\\b\n\t🙂"}}]
    , delta);
}

test "streamed tool-call delta grows for escape-heavy arguments" {
    const allocator = std.testing.allocator;
    var args: [4096]u8 = undefined;
    for (0..1024) |i| @memcpy(args[i * 4 ..][0..4], "\"\\\n\x1b");
    const delta = try streamToolCallDelta(allocator, 0, "call_1_0", "", &args);
    defer allocator.free(delta);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, delta, .{});
    defer parsed.deinit();
    const function = parsed.value.array.items[0].object.get("function").?.object;
    try std.testing.expectEqualStrings("", function.get("name").?.string);
    try std.testing.expectEqualStrings(&args, function.get("arguments").?.string);
}

test "parseToolCallsForRequest coerces args to the schema (server-side chokepoint wiring)" {
    // The chokepoint every HTTP surface routes through must actually invoke the
    // schema coercion — not just parse. This pins the WIRING (a mis-wire that
    // parsed but skipped coerce would reintroduce the string-"False" bug on every
    // surface at once). Uses the exact Hermes-XML `replace_all=False` shape from
    // the live Claude Code failure.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path"]}}}]
    ;
    const text = "<tool_call>\n<function=Edit>\n<parameter=replace_all>\nFalse\n</parameter>\n" ++
        "<parameter=file_path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>";
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    const ra = parsed.value.object.get("replace_all").?;
    try std.testing.expect(ra == .bool); // coerced from the STRING "False"
    try std.testing.expectEqual(false, ra.bool);
    // Null tools_json path must still parse (no coercion, no crash).
    const calls2 = try parseToolCallsForRequest(allocator, text, null, true);
    defer if (calls2) |cs| {
        for (cs) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(cs);
    };
    try std.testing.expect(calls2 != null);
}

test "parseToolCallsForRequest hoists a misplaced required param (server-side chokepoint wiring)" {
    // Live pi session, gemma-4-26B-A4B: the model buried `path` inside
    // each edits[] item and emitted none at the top level, so pi rejected three
    // consecutive multi-thousand-token generations with
    //   Validation failed for tool "edit": - path: must have required properties path
    // This pins the WIRING — every HTTP surface reaches the hoist through this one
    // function, and the hoist must run BEFORE coercion so the lifted value is
    // type-checked like any other top-level arg.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},"required":["oldText","newText"]}}},"required":["path","edits"]}}}]
    ;
    const text = "<tool_call>{\"name\":\"edit\",\"arguments\":{\"edits\":[{\"newText\":\"new\",\"oldText\":\"old\"," ++
        "\"path\":\"us_presidents/generate_site.sh\"}]}}</tool_call>";

    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    const path = parsed.value.object.get("path") orelse return error.PathNotHoisted;
    try std.testing.expectEqualStrings("us_presidents/generate_site.sh", path.string);
    try std.testing.expect(parsed.value.object.get("edits").?.array.items[0].object.get("path") == null);
    try std.testing.expect(chat_mod.toolCallConformsToSchema(allocator, calls[0], tools));

    // The escape hatch covers this correction too: it repairs the MODEL's output
    // (unlike the inferred-name filter, which corrects our own heuristic).
    http_server.g_tool_autocorrect = false;
    defer http_server.g_tool_autocorrect = true;
    const raw_calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (raw_calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(raw_calls);
    }
    const raw_parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_calls[0].arguments, .{});
    defer raw_parsed.deinit();
    try std.testing.expect(raw_parsed.value.object.get("path") == null); // verbatim: still buried
}

test "parseToolCallsForRequest: --no-tool-autocorrect leaves args verbatim" {
    // The escape hatch: with g_tool_autocorrect off, the schema coercion is
    // skipped and the model's value passes through EXACTLY (here the STRING
    // "False", which is what a strict client would then reject — the user's
    // choice). Parse-repair + valid-JSON safety net still run, so args stay
    // well-formed JSON regardless.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path"]}}}]
    ;
    const text = "<tool_call>\n<function=Edit>\n<parameter=replace_all>\nFalse\n</parameter>\n" ++
        "<parameter=file_path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>";

    http_server.g_tool_autocorrect = false;
    defer http_server.g_tool_autocorrect = true; // restore the default for other tests
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    const ra = parsed.value.object.get("replace_all").?;
    try std.testing.expect(ra == .string); // NOT coerced — verbatim
    try std.testing.expectEqualStrings("False", ra.string);
}

test "parseToolCallsForRequest: truncated DATA object is not promoted to a tool call (George Washington class)" {
    // Live pi capture (Qwen3.6-35B-A3B distilled): generation hit
    // max_tokens midway through a presidents data script. The raw-JSON fallback
    // found the first balanced object — {"name": "George Washington", "num": 1,
    // …} — and the flat-shape synthesis promoted it to a TOOL CALL named
    // "George Washington" (args = every key but "name"). pi answered "Tool
    // George Washington not found", the model retried the identical mega-write,
    // and the session burned two full 16K-token turns making zero progress.
    // A HEURISTICALLY inferred call (no tag syntax — the model never said
    // "tool call") must carry a name the request actually declared; otherwise
    // the text stays visible and finish_reason="length" reaches the client
    // untouched, so its truncation recovery fires instead of a bogus tool loop.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    const text = "Now let me build a generator script that creates all 46 president pages with real historical data:\n\n" ++
        "presidents = [\n" ++
        "  {\"name\": \"George Washington\", \"num\": 1, \"party\": \"None (Federalist-leaning)\", \"term\": \"1789\u{2013}1797\", \"vice\": \"John Adams\"},\n" ++
        "  {\"name\": \"John Adams\", \"num\": 2, \"party\": \"Federalist\",";
    const calls = try parseToolCallsForRequest(allocator, text, tools, true);
    defer if (calls) |cs| {
        for (cs) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(cs);
    };
    try std.testing.expect(calls == null);
}

test "parseToolCallsForRequest: raw-JSON call with a DECLARED name still parses" {
    // The counterweight to the George Washington guard: models without a
    // trained tool format (Gemma 3) emit fenced raw-JSON calls, and those must
    // keep working when the name matches a declared tool.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]
    ;
    const text = "```json\n{\"name\": \"write\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"hi\"}}\n```";
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)) orelse
        return error.ExpectedToolCall;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqualStrings("write", calls[0].name);
}

test "parseToolCallsForRequest: JSON mid-sentence is an example; prose then the call on its own line is a call" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    const call = "{\"name\":\"read_file\",\"arguments\":{\"path\":\"x\"}}";
    for ([_][]const u8{
        "To read it you would send " ++ call ++ " and wait.",
        "The payload is `" ++ call ++ "`.",
        "A batch looks like [" ++ call ++ "] on the wire.",
    }) |text| {
        try std.testing.expect(try parseToolCallsForRequest(a, text, tools, true) == null);
    }
    // Models without a trained tool format write prose, then the call in a fenced
    // block; a marker may be glued to the object.
    for ([_][]const u8{
        "I'll read it.\n\n```tool_call\n" ++ call ++ "\n```",
        "I'll read it.\n```json\n[" ++ call ++ "]\n```",
        "I'll read it.\n" ++ call,
        "<|python_tag|>" ++ call,
        "functools[" ++ call ++ "]",
    }) |text| {
        const calls = (try parseToolCallsForRequest(a, text, tools, true)) orelse return error.ExpectedToolCall;
        try std.testing.expectEqualStrings("read_file", calls[0].name);
    }
}

test "parseToolCallsForRequest: tag-format call with an UNDECLARED name is kept" {
    // An EXPLICIT tag-format call (<tool_call>…) to a name the request never
    // declared still goes to the client — "tool not found" is model-visible
    // feedback the model can correct from. Only HEURISTIC raw-JSON inference
    // gets schema-name validation; this pins the filter against over-reach.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    const text = "<tool_call>{\"name\":\"searchWeb\",\"arguments\":{\"q\":\"zig\"}}</tool_call>";
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)) orelse
        return error.ExpectedToolCall;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqualStrings("searchWeb", calls[0].name);
}

test "parseToolCallsForRequest: parallel_tool_calls=false clamps to the FIRST call" {
    // OpenAI contract: parallel_tool_calls=false means AT MOST ONE call per
    // response (the SDK sets it in strict structured-output mode; those
    // clients execute tool_calls[0] and assume length 1). We can't constrain
    // generation, so the chokepoint clamps post-parse: keep the first, drop
    // the rest — the model re-issues them next round after seeing the first
    // result. Whole valid calls only; nothing partial ships.
    const allocator = std.testing.allocator;
    const text = "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}</tool_call>\n" ++
        "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"b\"}}</tool_call>";

    // allow_parallel=true (default wiring): both calls survive.
    const both = (try parseToolCallsForRequest(allocator, text, null, true)).?;
    defer {
        for (both) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(both);
    }
    try std.testing.expectEqual(@as(usize, 2), both.len);

    // allow_parallel=false: only the FIRST survives, intact.
    const one = (try parseToolCallsForRequest(allocator, text, null, false)).?;
    defer {
        for (one) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(one);
    }
    try std.testing.expectEqual(@as(usize, 1), one.len);
    try std.testing.expectEqualStrings("read", one[0].name);

    // A single call with the flag off passes through untouched.
    const single_text = "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}</tool_call>";
    const single = (try parseToolCallsForRequest(allocator, single_text, null, false)).?;
    defer {
        for (single) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(single);
    }
    try std.testing.expectEqual(@as(usize, 1), single.len);
}

test "parseToolCallsForRequest: MiniCPM5 V3 XML through the real server chokepoint" {
    // Exercises the EXACT function every HTTP dispatch site in this file calls,
    // proving the new dialect is wired all the way through — not just reachable
    // from chat.parseToolCalls in isolation. Uses the Agent shell tool's real
    // declared schema shape.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
    ;
    const text = "<function name=\"shell\">\n  <param name=\"command\">git status</param>\n</function>";
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)) orelse
        return error.ExpectedToolCall;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqualStrings("shell", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("git status", parsed.value.object.get("command").?.string);
}

test "parseToolCallsForRequest: coercion fires across think on/off × qwen/gemma" {
    // The tool-call parse strips the leading think block BEFORE parsing args, and
    // the two families strip DIFFERENTLY (Qwen `<think>…</think>`, Gemma
    // `<|channel>thought…<channel|>`). Pin that a preceding reasoning block never
    // blocks the schema coercion, for BOTH families, WITH and WITHOUT thinking.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path"]}}}]
    ;
    const gtools =
        \\[{"type":"function","function":{"name":"Edit","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["file_path"]}}}]
    ;

    const Case = struct { name: []const u8, text: []const u8, tools: []const u8 };
    const cases = [_]Case{
        // Qwen3.6-MoE thinking OFF — Hermes XML, no reasoning block.
        .{ .name = "qwen think-off", .tools = tools, .text = "<tool_call>\n<function=Edit>\n<parameter=replace_all>\nFalse\n</parameter>\n<parameter=file_path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>" },
        // Qwen3.6-MoE thinking ON — a `<think>…</think>` block precedes the call.
        .{ .name = "qwen think-on", .tools = tools, .text = "<think>\nThe user wants replace_all disabled, so I'll pass it false.\n</think>\n<tool_call>\n<function=Edit>\n<parameter=replace_all>\nFalse\n</parameter>\n<parameter=file_path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>" },
        // Gemma thinking OFF — custom `call:` form, no channel block.
        .{ .name = "gemma think-off", .tools = gtools, .text = "<|tool_call>call:Edit{file_path:<|\"|>/tmp/x<|\"|>,replace_all:False}<tool_call|>" },
        // Gemma thinking ON — a `<|channel>thought…<channel|>` block precedes.
        .{ .name = "gemma think-on", .tools = gtools, .text = "<|channel>thought\nI should disable replace_all for a single edit.<channel|>\n<|tool_call>call:Edit{file_path:<|\"|>/tmp/x<|\"|>,replace_all:False}<tool_call|>" },
    };

    for (cases) |c| {
        const calls = (try parseToolCallsForRequest(allocator, c.text, c.tools, true)) orelse {
            std.debug.print("\n[{s}] no tool call parsed\n", .{c.name});
            return error.NoToolCall;
        };
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try std.testing.expectEqualStrings("Edit", calls[0].name);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        const ra = parsed.value.object.get("replace_all") orelse {
            std.debug.print("\n[{s}] replace_all missing in {s}\n", .{ c.name, calls[0].arguments });
            return error.ArgMissing;
        };
        if (ra != .bool or ra.bool != false) {
            std.debug.print("\n[{s}] replace_all NOT coerced to bool false: {s}\n", .{ c.name, calls[0].arguments });
            return error.NotCoerced;
        }
    }
}

test "toolCallFinishReason preserves truncation over parsed tool calls" {
    // A truncated generation ("length": max_tokens OR request timeout) whose
    // cut-off text still salvaged a partial tool call must KEEP reporting
    // "length" — clients key their truncation recovery (chunk-and-retry
    // nudges) on it. Reporting "tool_calls" hides the cut: the client
    // executes a half-argument call and tells the model IT made a mistake.
    // Live capture Qwen3.6-27B 33KB writeFile guillotined by the
    // 300s default timeout arrived as {"path":...} with finish "tool_calls".
    try std.testing.expectEqualStrings("length", toolCallFinishReason("length"));
    // Everything else stays the normal tool-call finish.
    try std.testing.expectEqualStrings("tool_calls", toolCallFinishReason("stop"));
    try std.testing.expectEqualStrings("tool_calls", toolCallFinishReason("tool_calls"));
    try std.testing.expectEqualStrings("tool_calls", toolCallFinishReason("client_disconnect"));
}

test "repetition-loop cuts decline tool-call parsing" {
    // The loop detector can fire inside a tool argument. The response must
    // remain a safe terminal stop without emitting an executable fragment.
    try std.testing.expect(shouldParseToolCalls(null));
    try std.testing.expect(!shouldParseToolCalls("repetition_loop"));
    try std.testing.expect(shouldParseToolCalls("unknown_future_detail"));
}

test "finishDetailsField: the loop cause rides beside finish_reason, and only a known cause reaches the wire" {
    // Absent = the field is not emitted at all, so every ordinary response
    // is byte-identical to what it was before this existed.
    try std.testing.expectEqualStrings("", finishDetailsField("stop", null));
    try std.testing.expectEqualStrings(
        ",\"finish_details\":{\"type\":\"repetition_loop\"}",
        finishDetailsField("stop", "repetition_loop"),
    );
    // An unknown value is DROPPED rather than interpolated: this string is
    // spliced into a JSON literal, and a literal is arbitrary bytes too (the
    // media-gen `sendError` class). A future cause adds an arm here.
    try std.testing.expectEqualStrings("", finishDetailsField("stop", "something new"));
    try std.testing.expectEqualStrings("", finishDetailsField("stop", "\",\"x\":\""));
    // The cause belongs only beside the intentional loop stop.
    try std.testing.expectEqualStrings("", finishDetailsField("length", "repetition_loop"));
    try std.testing.expectEqualStrings("", finishDetailsField("tool_calls", "repetition_loop"));
    try std.testing.expectEqualStrings("", finishDetailsField("client_disconnect", "repetition_loop"));
}

test "loopTrimmedIds: the degenerate span is cut, and a bad index degrades to emitting everything" {
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    // No cut → untouched (identity for every non-loop response).
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, null));
    try std.testing.expectEqualSlices(u32, ids[0..3], loopTrimmedIds(&ids, 3));
    // A whole-generation loop leaves nothing: honest, and finish_reason
    // "length" already says the server cut it.
    try std.testing.expectEqualSlices(u32, ids[0..0], loopTrimmedIds(&ids, 0));
    // The index comes from the generator's own token list, so a mismatch
    // must emit everything rather than slice out of bounds.
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, 5));
    try std.testing.expectEqualSlices(u32, &ids, loopTrimmedIds(&ids, 99));
}

test "a call in a thought the template opened and the model never closed is not parsed" {
    const allocator = std.testing.allocator;
    const sketch = "Plan: <tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf build\n</parameter>\n</function>\n</tool_call> but first check";
    try std.testing.expect(try parseToolCallsForRequest(allocator, toolParseText(sketch, true), null, true) == null);
    const answered = sketch ++ "</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
    inline for (.{ .{ sketch, false }, .{ answered, true } }) |c| {
        const calls = (try parseToolCallsForRequest(allocator, toolParseText(c[0], c[1]), null, true)).?;
        defer {
            for (calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            allocator.free(calls);
        }
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("Bash", calls[0].name);
    }
}

test "Muse ATEM preserves JSON text for string fields before interpreting containers" {
    const a = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"save","parameters":{"type":"object","properties":{
        \\ "content":{"type":"string"},"list":{"type":["null","string"]},"nested":{"type":"object"},
        \\ "items":{"type":"array"},"mixed":{"type":["string","object"]}}}}},
        \\ {"name":"other","input_schema":{"properties":{"content":{"type":"array"},"list":{"type":"string"}}}}]
    ;
    const obj = "  {\n  \"name\": \"demo\", \"cost\": 0.30\n}\n";
    const list = "[ \"A\",  \"B\" ]";
    const text = "<atem:invoke name=\"save\">" ++
        "<atem:parameter name=\"content\">" ++ obj ++ "</atem:parameter>" ++
        "<atem:parameter name=\"list\">" ++ list ++ "</atem:parameter>" ++
        "<atem:parameter name=\"nested\">" ++ obj ++ "</atem:parameter>" ++
        "<atem:parameter name=\"items\">" ++ list ++ "</atem:parameter>" ++
        "<atem:parameter name=\"mixed\">" ++ obj ++ "</atem:parameter></atem:invoke>" ++
        "<atem:invoke name=\"other\"><atem:parameter name=\"content\">" ++ list ++ "</atem:parameter>" ++
        "<atem:parameter name=\"list\">" ++ obj ++ "</atem:parameter></atem:invoke>";
    for ([_]bool{ true, false }) |strip| {
        const calls = (try parseToolCallsForRequestOpts(a, text, tools, true, strip, strip)).?;
        defer @import("dsml.zig").freeParsedCalls(calls);
        try std.testing.expectEqual(@as(usize, 2), calls.len);
        const first = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
        defer first.deinit();
        const args = first.value.object;
        try std.testing.expect(args.get("content").? == .string and args.get("list").? == .string);
        try std.testing.expectEqualStrings(obj, args.get("content").?.string);
        try std.testing.expectEqualStrings(list, args.get("list").?.string);
        try std.testing.expect(args.get("nested").? == .object and args.get("items").? == .array);
        try std.testing.expect(args.get("mixed").? == .object);
        const second = try std.json.parseFromSlice(std.json.Value, a, calls[1].arguments, .{});
        defer second.deinit();
        try std.testing.expect(second.value.object.get("content").? == .array);
        try std.testing.expectEqualStrings(obj, second.value.object.get("list").?.string);
    }
    const old = http_server.g_tool_autocorrect;
    defer http_server.g_tool_autocorrect = old;
    http_server.g_tool_autocorrect = false;
    const calls = (try parseToolCallsForRequest(a, text, tools, true)).?;
    defer @import("dsml.zig").freeParsedCalls(calls);
    const raw = try std.json.parseFromSlice(std.json.Value, a, calls[0].arguments, .{});
    defer raw.deinit();
    try std.testing.expect(raw.value.object.get("content").? == .object);
}

test "parseToolCallsForRequest: an ATEM block planned in Muse's to=self reasoning is not a call" {
    // Muse-Glimmer 1.5 4-bit packs write the call they plan inside the reasoning segment, then make it in the tool
    // segment: one call, not two.
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}}]
    ;
    const block = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n" ++
        "<atem:parameter name=\"units\">celsius</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const text = " to=self<|message|>Probably:\n\n" ++ block ++ "\n\nWe should do that.<|eom|>" ++
        "<|start|>assistant to=commentary<|message|>Checking the weather.<|eom|>" ++
        "<|start|>assistant to=get_weather<|message|>" ++ block;
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    try std.testing.expectEqualStrings("get_weather", calls[0].name);
    // A plan alone, with no tool segment, calls nothing.
    const plan_only = " to=self<|message|>Plan: " ++ block ++ "<|eom|><|start|>assistant to=user<|message|>Done.";
    try std.testing.expect(try parseToolCallsForRequest(allocator, plan_only, tools, true) == null);
    // The dialect-routed chokepoint strips Muse `to=self` reasoning the same way.
    const d_calls = (try parseToolCallsForDialect(allocator, text, "", .muse, false, tools, true)).?;
    defer {
        for (d_calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(d_calls);
    }
    try std.testing.expectEqual(@as(usize, 1), d_calls.len);
    try std.testing.expectEqualStrings("get_weather", d_calls[0].name);
    try std.testing.expect(try parseToolCallsForDialect(allocator, plan_only, "Done.", .muse, false, tools, true) == null);
}

test "parseToolCallsForRequest: bare <invoke> string params keep their bytes (package.json class)" {
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"Write","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"},"old":{"type":"string"},"replace_all":{"type":"boolean"}}}}}]
    ;
    const text = "<function_calls>\n<invoke name=\"Write\">\n<parameter name=\"file_path\">/tmp/p.json</parameter>\n" ++
        "<parameter name=\"content\">{\n  \"name\": \"x\"\n}</parameter>\n<parameter name=\"old\">\"version\"</parameter>\n" ++
        "<parameter name=\"replace_all\">true</parameter>\n</invoke>\n</function_calls>";
    const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings("{\n  \"name\": \"x\"\n}", obj.get("content").?.string);
    try std.testing.expectEqualStrings("\"version\"", obj.get("old").?.string);
    try std.testing.expectEqual(true, obj.get("replace_all").?.bool);
}

test "parseToolCallsForRequestContent: prose JSON after quoted </think> is not promoted, foreign <channel|> preserves call" {
    const allocator = std.testing.allocator;
    const read_tools =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    // Prose example quoting `</think>` before a JSON snippet must not trigger bare-JSON inference.
    const prose = "Example after </think> {\"path\":\"demo\"}";
    try std.testing.expect(try parseToolCallsForRequestContent(allocator, prose, read_tools, true) == null);

    // Non-atomic bare-think thinking-off answer mentioning foreign `<channel|>` keeps its tool call.
    const write_tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{}}}}]
    ;
    const raw = "<tool_call>{\"name\":\"write\",\"arguments\":{}}</tool_call> mention <channel|>";
    const split = chat_mod.splitThinkBlockKeepingMarkup(raw, false, false, .bare_think);
    const calls = (try parseToolCallsForDialect(allocator, raw, split.content, .bare_think, false, write_tools, true)) orelse
        return error.TestExpectedEqual;
    defer {
        for (calls) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        allocator.free(calls);
    }
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    try std.testing.expectEqualStrings("write", calls[0].name);
    try std.testing.expectEqualStrings("{}", calls[0].arguments);
}

test "parseToolCallsForRequest: raw JSON, ATEM, and Mistral [TOOL_CALLS] nesting with schema filter" {
    const allocator = std.testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"},"name":{"type":"string"},"arguments":{"type":"object"}}}}}]
    ;
    const freeCalls = struct {
        fn free(a: std.mem.Allocator, calls: []chat_mod.ParsedToolCall) void {
            for (calls) |tc| {
                a.free(tc.name);
                a.free(tc.arguments);
            }
            a.free(calls);
        }
    }.free;

    // 1. Repro A: raw JSON object containing quoted `[TOOL_CALLS]` keeps outer `write` (`inferred=true`).
    {
        const text = "{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 2. Raw JSON array with Repro A + second call preserves BOTH outer calls (`inferred=true`).
    {
        const text = "[{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}},{\"name\":\"write\",\"arguments\":{\"text\":\"ok\"}}]";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 2), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(calls[0].inferred);
        try std.testing.expectEqualStrings("write", calls[1].name);
        try std.testing.expect(calls[1].inferred);
        const p0 = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer p0.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", p0.value.object.get("text").?.string);
        const p1 = try std.json.parseFromSlice(std.json.Value, allocator, calls[1].arguments, .{});
        defer p1.deinit();
        try std.testing.expectEqualStrings("ok", p1.value.object.get("text").?.string);
    }

    // 3. Repro B: Mistral wrapping `<atem:invoke>` stays Mistral `write` (`inferred=false`).
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("<atem:invoke name='example'></atem:invoke>", parsed.value.object.get("text").?.string);
    }

    // 4. Reverse ATEM wrapping `[TOOL_CALLS]` stays ATEM `write`.
    {
        const text = "<atem:invoke name=\"write\"><atem:parameter name=\"text\">[TOOL_CALLS]example[ARGS]{}</atem:parameter></atem:invoke>";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 5. Legitimate Mistral wrapper whose args themselves contain `name`/`arguments` stays Mistral (`inferred=false`).
    {
        const text = "[TOOL_CALLS]write[ARGS]{\"name\":\"inner\",\"arguments\":{\"k\":1}}";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("inner", parsed.value.object.get("name").?.string);
    }

    // 6. Deferred fallback: unparsed `<function=` prose + raw JSON containing quoted `[TOOL_CALLS]` keeps raw JSON `write` (`inferred=true`).
    {
        const text = "Do not use <function=foo> here:\n{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 7. Prefix sweep: truncated raw JSON wrapping quoted `[TOOL_CALLS]` must NEVER emit `example` on any prefix.
    {
        const full = "{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}";
        for (0..full.len + 1) |n| {
            if (try parseToolCallsForRequest(allocator, full[0..n], tools, true)) |calls| {
                defer freeCalls(allocator, calls);
                try std.testing.expectEqual(@as(usize, 1), calls.len);
                try std.testing.expectEqualStrings("write", calls[0].name);
                try std.testing.expect(calls[0].inferred);
            }
        }
        const full_calls = (try parseToolCallsForRequest(allocator, full, tools, true)).?;
        defer freeCalls(allocator, full_calls);
        try std.testing.expectEqual(@as(usize, 1), full_calls.len);
        try std.testing.expectEqualStrings("write", full_calls[0].name);
        try std.testing.expect(full_calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, full_calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 8. Prefix sweep: truncated Mistral wrapping quoted `[TOOL_CALLS]` must NEVER emit `example` on any prefix.
    {
        const full = "[TOOL_CALLS]write[ARGS]{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}";
        for (0..full.len + 1) |n| {
            if (try parseToolCallsForRequest(allocator, full[0..n], tools, true)) |calls| {
                defer freeCalls(allocator, calls);
                try std.testing.expectEqual(@as(usize, 1), calls.len);
                try std.testing.expectEqualStrings("write", calls[0].name);
                try std.testing.expect(!calls[0].inferred);
            }
        }
        const full_calls = (try parseToolCallsForRequest(allocator, full, tools, true)).?;
        defer freeCalls(allocator, full_calls);
        try std.testing.expectEqual(@as(usize, 1), full_calls.len);
        try std.testing.expectEqualStrings("write", full_calls[0].name);
        try std.testing.expect(!full_calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, full_calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 9. Prose tag mentions before an outer Mistral call wrapping ATEM / XML / Hermes / JSON stay Mistral `write`.
    const prose_mistral_cases = [_]struct { text: []const u8, expected_text: []const u8 }{
        .{
            .text = "I'll write the <tool_call> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}",
            .expected_text = "<atem:invoke name='example'></atem:invoke>",
        },
        .{
            .text = "I'll write the <function=foo> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}",
            .expected_text = "<atem:invoke name='example'></atem:invoke>",
        },
        .{
            .text = "I'll write the <atem:invoke> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}",
            .expected_text = "<atem:invoke name='example'></atem:invoke>",
        },
        .{
            .text = "I'll write the <atem:invoke ...> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<atem:invoke name='example'></atem:invoke>\"}",
            .expected_text = "<atem:invoke name='example'></atem:invoke>",
        },
        .{
            .text = "I'll write the <tool_call> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<tool_call>{\\\"name\\\":\\\"example\\\",\\\"arguments\\\":{}}</tool_call>\"}",
            .expected_text = "<tool_call>{\"name\":\"example\",\"arguments\":{}}</tool_call>",
        },
        .{
            .text = "I'll write the <tool_call> example. [TOOL_CALLS]write[ARGS]{\"text\":\"<function=example><parameter=a>1</parameter></function>\"}",
            .expected_text = "<function=example><parameter=a>1</parameter></function>",
        },
    };
    for (prose_mistral_cases) |tc| {
        const calls = (try parseToolCallsForRequest(allocator, tc.text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(tc.expected_text, parsed.value.object.get("text").?.string);
    }

    // 10. Prose `<atem:invoke>` before `<tool_call>` wrapping `[TOOL_CALLS]` keeps `<tool_call>` `write`.
    {
        const text = "I'll mention <atem:invoke> in prose. <tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"[TOOL_CALLS]example[ARGS]{}\"}}</tool_call>";
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("[TOOL_CALLS]example[ARGS]{}", parsed.value.object.get("text").?.string);
    }

    // 11. Prose edge cases (`{x}`, `"[a]"`, unbalanced delimiters, prior JSON/array, stray `{"k": "val`) before real Mistral call.
    const prose_prefixes = [_][]const u8{
        "Note {x} here. ",
        "Quote \"[a]\" here. ",
        "Unbalanced { and [ and \" here. ",
        "Prior {\"a\":\"x\\\"\"} done. ",
        "Array [\"a\",\"b\"] done. ",
        "Stray unclosed {\"k\": \"val ",
    };
    for (prose_prefixes) |prefix| {
        const text = try std.fmt.allocPrint(allocator, "{s}[TOOL_CALLS]write[ARGS]{{\"text\":\"ok\"}}", .{prefix});
        defer allocator.free(text);
        const calls = (try parseToolCallsForRequest(allocator, text, tools, true)).?;
        defer freeCalls(allocator, calls);
        try std.testing.expectEqual(@as(usize, 1), calls.len);
        try std.testing.expectEqualStrings("write", calls[0].name);
        try std.testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("ok", parsed.value.object.get("text").?.string);
    }
}
