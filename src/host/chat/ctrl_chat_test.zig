//! End-to-end tests for control-tag (`<ctrl0>`..`<ctrl100>`) chat templates, reasoning splits,
//! streaming gates, and `<ctrl3>`/`<ctrl4>` tool-call parsing.

const std = @import("std");
const testing = std.testing;

const chat = @import("chat.zig");
const think_tags = @import("reasoning/think_tags.zig");
const stream_gate = @import("reasoning/stream_gate.zig");
const freeParsedCalls = @import("tools/dsml.zig").freeParsedCalls;

const ctrl_chat_template =
    \\{#- Ergo chat format. Each turn is `Label<ctrl0>...<ctrl100>` and turns are joined by a newline. -#}
    \\{%- set labels = {'system': 'System', 'developer': 'System', 'user': 'User', 'assistant': 'Assistant', 'tool': 'CodeExecutor', 'function': 'CodeExecutor'} -%}
    \\{%- set default_system_prompt = 'You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.' -%}
    \\
    \\{#- Message content is a string or a list of text parts. -#}
    \\{%- macro text_of(content) -%}
    \\    {%- if content is string -%}
    \\        {{- content -}}
    \\    {%- elif content is defined and content is not none -%}
    \\        {%- for part in content -%}
    \\            {%- if part is string -%}
    \\                {{- part -}}
    \\            {%- elif part.type == 'text' -%}
    \\                {{- part.text -}}
    \\            {%- else -%}
    \\                {{- raise_exception('Ergo supports text content only, got ' ~ part.type) -}}
    \\            {%- endif -%}
    \\        {%- endfor -%}
    \\    {%- endif -%}
    \\{%- endmacro -%}
    \\
    \\{#- Preserve complete tool schemas in client key order, adding missing root defaults. -#}
    \\{%- macro tool_definitions(tools) -%}
    \\    {%- set out = namespace(definitions=[]) -%}
    \\    {%- for tool in tools -%}
    \\        {%- set function = tool.function -%}
    \\        {%- set parameters = function.get('parameters') -%}
    \\        {%- if parameters is none -%}
    \\            {%- set parameters = {} -%}
    \\        {%- endif -%}
    \\        {%- if parameters is not mapping -%}
    \\            {{- raise_exception('Tool parameters must be a JSON object') -}}
    \\        {%- endif -%}
    \\        {%- set schema = namespace(value={}) -%}
    \\        {%- if 'type' not in parameters -%}
    \\            {%- set schema.value = {'type': 'object'} -%}
    \\            {%- if 'properties' not in parameters -%}
    \\                {%- set schema.value = dict(schema.value, properties={}) -%}
    \\            {%- endif -%}
    \\        {%- endif -%}
    \\        {%- for key, value in parameters.items() -%}
    \\            {%- set schema.value = dict(schema.value, **{key: value}) -%}
    \\            {%- if key == 'type' and 'properties' not in parameters -%}
    \\                {%- set schema.value = dict(schema.value, properties={}) -%}
    \\            {%- endif -%}
    \\        {%- endfor -%}
    \\        {%- set definition = {'type': 'function', 'function': {'name': function.name, 'description': function.get('description') or '', 'parameters': schema.value}} -%}
    \\        {%- set out.definitions = out.definitions + [definition] -%}
    \\    {%- endfor -%}
    \\    {{- '\nThe tool definition is:\n\n```json\n' ~ (out.definitions | tojson(ensure_ascii=false, separators=(',', ':'), sort_keys=false)) ~ '\n```' -}}
    \\{%- endmacro -%}
    \\
    \\{%- macro turn(message, state) -%}
    \\    {%- if message.role not in labels -%}
    \\        {{- raise_exception('Unsupported Ergo chat role: ' ~ message.role) -}}
    \\    {%- endif -%}
    \\    {{- ('\n' if state.started else '') ~ labels[message.role] ~ '<ctrl0>' -}}
    \\    {%- set state.started = true -%}
    \\    {%- if message.role == 'assistant' -%}
    \\        {#- Every assistant turn has a reasoning block, empty when there is no reasoning. -#}
    \\        {{- '<ctrl1>' ~ text_of(message.reasoning_content) ~ '<ctrl2>' ~ text_of(message.content) -}}
    \\        {%- for call in message.tool_calls or [] -%}
    \\            {%- set arguments = call.function.arguments or {} -%}
    \\            {%- if arguments is string -%}
    \\                {{- '<ctrl3>{"name":' ~ (call.function.name | tojson) ~ ',"arguments":' ~ arguments ~ '}<ctrl4>' -}}
    \\            {%- else -%}
    \\                {{- '<ctrl3>' ~ ({'name': call.function.name, 'arguments': arguments} | tojson(separators=(',', ':'))) ~ '<ctrl4>' -}}
    \\            {%- endif -%}
    \\        {%- endfor -%}
    \\    {%- else -%}
    \\        {{- text_of(message.content) -}}
    \\        {#- The tool definitions go at the end of the first system turn. -#}
    \\        {%- if labels[message.role] == 'System' and state.tools -%}
    \\            {{- tool_definitions(state.tools) -}}
    \\            {%- set state.tools = none -%}
    \\        {%- endif -%}
    \\    {%- endif -%}
    \\    {{- '<ctrl100>' -}}
    \\{%- endmacro -%}
    \\
    \\{%- set state = namespace(started=false, tools=tools, answered=false) -%}
    \\{%- if messages | selectattr('role', 'in', ['system', 'developer']) | list | length == 0 -%}
    \\    {{- turn({'role': 'system', 'content': default_system_prompt}, state) -}}
    \\{%- endif -%}
    \\{%- for message in messages -%}
    \\    {%- if message.role in ['tool', 'function'] and state.answered -%}
    \\        {#- Already written right after the assistant turn it answers. -#}
    \\        {%- continue -%}
    \\    {%- endif -%}
    \\    {%- set state.answered = false -%}
    \\    {{- turn(message, state) -}}
    \\    {%- if message.role == 'assistant' and message.tool_calls -%}
    \\        {#- The format has no call id: the n-th tool result answers the n-th call. Write the results that follow
    \\            in the order of the calls, then the results that match no call. -#}
    \\        {%- set state.answered = true -%}
    \\        {%- set results = namespace(messages=[]) -%}
    \\        {%- for result in messages[loop.index:] -%}
    \\            {%- if result.role not in ['tool', 'function'] -%}
    \\                {%- break -%}
    \\            {%- endif -%}
    \\            {%- set results.messages = results.messages + [result] -%}
    \\        {%- endfor -%}
    \\        {%- set call_ids = message.tool_calls | selectattr('id', 'defined') | map(attribute='id') | unique | list -%}
    \\        {%- for call_id in call_ids -%}
    \\            {%- for result in results.messages if result.tool_call_id == call_id -%}
    \\                {{- turn(result, state) -}}
    \\            {%- endfor -%}
    \\        {%- endfor -%}
    \\        {%- for result in results.messages if result.tool_call_id not in call_ids -%}
    \\            {{- turn(result, state) -}}
    \\        {%- endfor -%}
    \\    {%- endif -%}
    \\{%- endfor -%}
    \\{%- if add_generation_prompt -%}
    \\    {{- '\nAssistant<ctrl0><ctrl1>' -}}
    \\    {%- if enable_thinking is defined and not enable_thinking -%}
    \\        {{- '<ctrl2>' -}}
    \\    {%- endif -%}
    \\{%- endif -%}
;

fn ctrlChatConfig(a: std.mem.Allocator) chat.ChatConfig {
    return .{
        .chat_template = ctrl_chat_template,
        .bos_token = null,
        .eos_token = "<ctrl100>",
        .add_bos_token = false,
        .allocator = a,
    };
}

test "ctrl chat template: default system, explicit system, multi-turn reasoning, thinking on/off" {
    const a = testing.allocator;
    const cfg = ctrlChatConfig(a);

    // Default system + thinking ON opens `<ctrl1>`.
    {
        const msgs = [_]chat.Message{.{ .role = "user", .content = "Hello!" }};
        const out = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, null, false);
        defer a.free(out);
        try testing.expectEqualStrings(
            "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.<ctrl100>\nUser<ctrl0>Hello!<ctrl100>\nAssistant<ctrl0><ctrl1>",
            out,
        );
        try testing.expect(chat.promptTailOpensThink(out));
        try testing.expectEqual(think_tags.ThinkTailClass.ctrl, chat.promptThinkTailClass(out));
    }

    // Thinking OFF closes `<ctrl1><ctrl2>` natively.
    {
        const msgs = [_]chat.Message{.{ .role = "user", .content = "Hello!" }};
        const out = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, false, null, false);
        defer a.free(out);
        try testing.expect(std.mem.endsWith(u8, out, "\nAssistant<ctrl0><ctrl1><ctrl2>"));
        try testing.expect(!chat.promptTailOpensThink(out));
        try testing.expectEqual(think_tags.ThinkTailClass.none, chat.promptThinkTailClass(out));
    }

    // Explicit system prompt suppresses the default system turn.
    {
        const msgs = [_]chat.Message{
            .{ .role = "system", .content = "Be brief." },
            .{ .role = "user", .content = "2+2?" },
        };
        const out = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, null, false);
        defer a.free(out);
        try testing.expectEqualStrings(
            "System<ctrl0>Be brief.<ctrl100>\nUser<ctrl0>2+2?<ctrl100>\nAssistant<ctrl0><ctrl1>",
            out,
        );
    }

    // Multi-turn with `reasoning_content` round-tripped inside `<ctrl1>...<ctrl2>`.
    {
        const msgs = [_]chat.Message{
            .{ .role = "system", .content = "Sys." },
            .{ .role = "user", .content = "What is 2+2?" },
            .{ .role = "assistant", .reasoning_content = "2+2=4.", .content = "4" },
            .{ .role = "user", .content = "And 3+3?" },
        };
        const out = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, null, false);
        defer a.free(out);
        try testing.expectEqualStrings(
            "System<ctrl0>Sys.<ctrl100>\nUser<ctrl0>What is 2+2?<ctrl100>\nAssistant<ctrl0><ctrl1>2+2=4.<ctrl2>4<ctrl100>\nUser<ctrl0>And 3+3?<ctrl100>\nAssistant<ctrl0><ctrl1>",
            out,
        );
    }
}

test "ctrl chat template: tool definitions (dict + **kwargs) and reordered tool results" {
    const a = testing.allocator;
    const cfg = ctrlChatConfig(a);
    const tools_json =
        \\[{"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"}}}}},{"type":"function","function":{"name":"partial","description":"Missing type and properties","parameters":{"required":["x"],"additionalProperties":false}}}]
    ;
    const calls = [_]chat.ToolCall{
        .{ .id = "c1", .name = "weather", .arguments = "{\"city\":\"Paris\"}" },
        .{ .id = "c2", .name = "weather", .arguments = "{\"city\":\"Tokyo\"}" },
        .{ .id = "", .name = "partial", .arguments = "{}" },
    };
    const msgs = [_]chat.Message{
        .{ .role = "system", .content = "Use tools." },
        .{ .role = "user", .content = "Weather?" },
        .{ .role = "assistant", .reasoning_content = "Call both.", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .tool_call_id = "c2", .content = "22C" },
        .{ .role = "tool", .tool_call_id = "orphan", .content = "extra" },
        .{ .role = "tool", .content = "no_id_res" },
        .{ .role = "tool", .tool_call_id = "c1", .content = "18C" },
    };
    const out = try chat.renderChatTemplate(a, &msgs, &cfg, tools_json, null, true, null, false);
    defer a.free(out);

    const expected =
        "System<ctrl0>Use tools.\nThe tool definition is:\n\n```json\n" ++
        "[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"required\":[\"city\"],\"properties\":{\"city\":{\"type\":\"string\"}}}}}," ++
        "{\"type\":\"function\",\"function\":{\"name\":\"partial\",\"description\":\"Missing type and properties\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[\"x\"],\"additionalProperties\":false}}}]" ++
        "\n```<ctrl100>\n" ++
        "User<ctrl0>Weather?<ctrl100>\n" ++
        "Assistant<ctrl0><ctrl1>Call both.<ctrl2>" ++
        "<ctrl3>{\"name\":\"weather\",\"arguments\":{\"city\":\"Paris\"}}<ctrl4>" ++
        "<ctrl3>{\"name\":\"weather\",\"arguments\":{\"city\":\"Tokyo\"}}<ctrl4>" ++
        "<ctrl3>{\"name\":\"partial\",\"arguments\":{}}<ctrl4><ctrl100>\n" ++
        "CodeExecutor<ctrl0>18C<ctrl100>\n" ++
        "CodeExecutor<ctrl0>22C<ctrl100>\n" ++
        "CodeExecutor<ctrl0>extra<ctrl100>\n" ++
        "CodeExecutor<ctrl0>no_id_res<ctrl100>\n" ++
        "Assistant<ctrl0><ctrl1>";
    try testing.expectEqualStrings(expected, out);
}

test "ctrl reasoning split: template-opened, literal opener, empty, unclosed, thinking off, and <ctrl100>" {
    // Template-opened closed block + trailing `<ctrl100>`.
    {
        const s = chat.splitThinkBlock("Let me think.<ctrl2>The answer is 4.<ctrl100>", true, true);
        try testing.expectEqualStrings("Let me think.", s.reasoning_content.?);
        try testing.expectEqualStrings("The answer is 4.", s.content);
    }
    // Literal opener + closer.
    {
        const s = chat.splitThinkBlock("<ctrl1>Step 1<ctrl2>Done.", false, false);
        try testing.expectEqualStrings("Step 1", s.reasoning_content.?);
        try testing.expectEqualStrings("Done.", s.content);
    }
    // Empty `<ctrl1><ctrl2>` block -> null reasoning.
    {
        const s = chat.splitThinkBlock("<ctrl1><ctrl2>Direct answer.", true, false);
        try testing.expect(s.reasoning_content == null);
        try testing.expectEqualStrings("Direct answer.", s.content);
    }
    // Template-opened empty reasoning (`<ctrl2>` immediately).
    {
        const s = chat.splitThinkBlock("<ctrl2>Direct answer.", true, true);
        try testing.expect(s.reasoning_content == null);
        try testing.expectEqualStrings("Direct answer.", s.content);
    }
    // Unclosed `<ctrl1>` literal opener -> reasoning, empty content.
    {
        const s = chat.splitThinkBlock("<ctrl1>still thinking...", true, false);
        try testing.expectEqualStrings("still thinking...", s.reasoning_content.?);
        try testing.expectEqualStrings("", s.content);
    }
    // Unclosed template-opened reasoning -> reasoning, empty content.
    {
        const s = chat.splitThinkBlock("still thinking...", true, true);
        try testing.expectEqualStrings("still thinking...", s.reasoning_content.?);
        try testing.expectEqualStrings("", s.content);
    }
    // Thinking off (template emitted `<ctrl1><ctrl2>`): plain content + `<ctrl100>` stripped.
    {
        const s = chat.splitThinkBlock("42.<ctrl100>", false, false);
        try testing.expect(s.reasoning_content == null);
        try testing.expectEqualStrings("42.", s.content);
    }
    // Trailing unclosed `<ctrl1>` after prose never leaks.
    {
        const s = chat.splitThinkBlock("Answer.<ctrl1>dangling", true, false);
        try testing.expectEqualStrings("Answer.", s.content);
        try testing.expectEqualStrings("dangling", s.reasoning_content.?);
    }
    // Embedded re-opened `<ctrl1>...<ctrl2>` merges into one leading block.
    {
        const norm = (try chat.normalizeEmbeddedThinkBlocks(testing.allocator, "R1<ctrl2>Part A.<ctrl1>R2<ctrl2>Part B.", null)).?;
        defer testing.allocator.free(norm);
        const s = chat.splitThinkBlock(norm, true, false);
        try testing.expectEqualStrings("R1\n\nR2", s.reasoning_content.?);
        try testing.expectEqualStrings("Part A.\nPart B.", s.content);
    }
    // Continuation closes an open `<ctrl1>` tail with `<ctrl2>`.
    try testing.expectEqualStrings("<ctrl2>", think_tags.contentChannelTail(ctrl_chat_template, "Assistant<ctrl0><ctrl1>", true));
    try testing.expectEqualStrings("", think_tags.contentChannelTail(ctrl_chat_template, "Assistant<ctrl0><ctrl1><ctrl2>", true));
}

test "ctrl streaming: partial close holdback, marker tokens, and ThinkScan prefix parity" {
    try testing.expectEqual(@as(usize, 0), chat.partialThinkCloseSuffixLen("thinking", null));
    try testing.expectEqual(@as(usize, 1), chat.partialThinkCloseSuffixLen("thinking<", null));
    try testing.expectEqual(@as(usize, 2), chat.partialThinkCloseSuffixLen("thinking<c", null));
    try testing.expectEqual(@as(usize, 5), chat.partialThinkCloseSuffixLen("thinking<ctrl", null));
    try testing.expectEqual(@as(usize, 6), chat.partialThinkCloseSuffixLen("thinking<ctrl2", null));
    try testing.expectEqual(@as(usize, 0), chat.partialThinkCloseSuffixLen("thinking<ctrl2>", null));
    try testing.expectEqualStrings("thinking", chat.streamableReasoning("thinking<ctrl2"));

    try testing.expect(chat.endsWithPartialThinkOpen("prose<ctrl1"));
    try testing.expect(!chat.endsWithPartialThinkOpen("prose<ctrl1>"));
    try testing.expectEqualStrings("<ctrl1>", chat.modelThinkOpener(false, "<ctrl1>", null).?);
    try testing.expect(chat.isChannelMarkerToken("<ctrl1>", null));
    try testing.expect(chat.isChannelMarkerToken("<ctrl2>", null));
    try testing.expect(chat.isChannelMarkerToken("<ctrl100>", null));

    // Byte-by-byte parity between memoized ThinkScan and fresh streamThinkGate2.
    const samples = [_][]const u8{
        "thinking step 1<ctrl2>Answer here.",
        "<ctrl1>reason<ctrl2>Visible.",
        "prose before<ctrl1>reopened<ctrl2>after",
        "Answer<ctrl3>{\"name\":\"w\",\"arguments\":{\"text\":\"has <ctrl2> inside\"}}<ctrl4>",
    };
    for (samples) |sample| {
        for ([_]bool{ false, true }) |prompt_opened| {
            var scan: chat.ThinkScan = .{};
            for (0..sample.len + 1) |n| {
                const prefix = sample[0..n];
                const fast = chat.streamThinkGateScan(prefix, true, false, prompt_opened, &scan);
                const fresh = stream_gate.streamThinkGate2(prefix, true, false, prompt_opened);
                try testing.expectEqual(fresh, fast);
            }
        }
    }
}

test "ctrl tool calls: streaming gate, markup trim, and forced opener" {
    // Streaming tool hold covers complete `<ctrl3>`/`<ctrl4>` and every partial prefix,
    // without holding ordinary prose or `<ctrl2>`.
    for ([_][]const u8{ "<", "<c", "<ct", "<ctr", "<ctrl", "<ctrl3", "<ctrl3>", "<ctrl4", "<ctrl4>", "Hi<ctrl3>{\"name\":\"f\"" }) |s| {
        try testing.expect(chat.streamShouldBufferForTools(s));
    }
    try testing.expect(!chat.streamShouldBufferForTools("Checking <code>x</code>"));
    try testing.expect(!chat.streamShouldBufferForTools("reason<ctrl2>"));
    try testing.expect(!chat.streamShouldBufferForTools("Hello world"));

    // Markup trim strips leaked `<ctrl3>`, `<ctrl4>`, and `<ctrl100>`.
    try testing.expectEqualStrings("Done.", chat.trimLeakedToolMarkup("Done.<ctrl3>{\"name\":\"x\""));
    try testing.expectEqualStrings("Done.", chat.trimLeakedToolMarkup("Done.<ctrl4>"));
    try testing.expectEqualStrings("Done.", chat.trimLeakedToolMarkup("Done.<ctrl100>"));
    try testing.expectEqualStrings("plan", chat.splitThinkBlock("<ctrl1>plan<ctrl3>{\"name\":\"x\"}<ctrl4><ctrl2>Answer.", true, false).reasoning_content.?);

    // Forced tool opener spells `<ctrl3>{"name":...`.
    const any = (try chat.forcedToolOpener(testing.allocator, ctrl_chat_template, .any)).?;
    defer testing.allocator.free(any);
    try testing.expectEqualStrings("<ctrl3>{\"name\":\"", any);
    const named = (try chat.forcedToolOpener(testing.allocator, ctrl_chat_template, .{ .name = "get_weather" })).?;
    defer testing.allocator.free(named);
    try testing.expectEqualStrings("<ctrl3>{\"name\":\"get_weather\",\"arguments\":", named);

    // Full assistant turn with reasoning + prose + two calls: split strips tool markup,
    // KeepingMarkup preserves calls, and parseToolCalls extracts both explicitly.
    const turn = "Need two calls.<ctrl2>Checking both.<ctrl3>{\"name\":\"a\",\"arguments\":{\"k\":1}}<ctrl4><ctrl3>{\"name\":\"b\",\"arguments\":{}}<ctrl4><ctrl100>";
    const split = chat.splitThinkBlock(turn, true, true);
    try testing.expectEqualStrings("Need two calls.", split.reasoning_content.?);
    try testing.expectEqualStrings("Checking both.", split.content);
    const keeping = chat.splitThinkBlockKeepingMarkup(turn, true, true, null);
    try testing.expect(std.mem.indexOf(u8, keeping.content, "<ctrl3>") != null);
    const calls = (try chat.parseToolCalls(testing.allocator, turn)).?;
    defer freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 2), calls.len);
    try testing.expectEqualStrings("a", calls[0].name);
    try testing.expectEqualStrings("{\"k\":1}", calls[0].arguments);
    try testing.expectEqualStrings("b", calls[1].name);
    try testing.expectEqualStrings("{}", calls[1].arguments);
}
