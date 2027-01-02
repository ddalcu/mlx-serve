//! usage, timings, cachedFormatChat, jsonEscape

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const request_mod = @import("../../sdk/request/request.zig");
const chat_mod = @import("../chat/chat.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const log = @import("../../sdk/util/log.zig");
const tokenize_cache_mod = @import("../tokenizer/cache.zig");
const engine_prompt = @import("../engines/prompt.zig");
const Served = @import("../engines/served.zig").Served;
const model_registry_mod = @import("../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const ollama_mod = @import("ollama/translate.zig");
const testing = std.testing;

/// Returns the number of trailing bytes that form an incomplete UTF-8 sequence.
/// If the string ends with a complete codepoint (or is empty), returns 0.
pub fn utf8TrailingIncomplete(s: []const u8) usize {
    if (s.len == 0) return 0;
    // Walk backwards to find the last leading byte (one with bit pattern 11xxxxxx or 0xxxxxxx)
    var i: usize = s.len;
    // Check up to 3 trailing continuation bytes (10xxxxxx)
    var cont: usize = 0;
    while (cont < 3 and i > 0) {
        i -= 1;
        if (s[i] & 0xC0 != 0x80) break; // found a non-continuation byte
        cont += 1;
    }
    // i now points to the last leading byte (or the byte that broke the loop)
    if (i >= s.len) return 0;
    const lead = s[i];
    // Determine expected sequence length from leading byte
    const expected: usize = if (lead & 0x80 == 0) 1 // 0xxxxxxx — ASCII
        else if (lead & 0xE0 == 0xC0) 2 // 110xxxxx
        else if (lead & 0xF0 == 0xE0) 3 // 1110xxxx
        else if (lead & 0xF8 == 0xF0) 4 // 11110xxx
        else return 0; // invalid leading byte, don't buffer
    const actual = s.len - i;
    return if (actual < expected) actual else 0;
}

/// Bytes of a streamed think buffer safe to emit now: hold back the last 9
/// bytes (the longest possible partial close tag) and cut on a UTF-8
/// boundary; the escaper turns a split character into U+FFFD.
pub fn thinkHoldBackLen(buf: []const u8) usize {
    const max_partial: usize = 9;
    var safe_len: usize = if (buf.len > max_partial) buf.len - max_partial else 0;
    if (safe_len > 0) safe_len -= utf8TrailingIncomplete(buf[0..safe_len]);
    return safe_len;
}

/// Build a llama.cpp-style `timings` JSON object (no surrounding key) from
/// raw nanosecond counts and token totals. Caller frees. Returns an empty
/// string when `prefill_ns`, `decode_ns`, AND `tokenize_ns` are all zero
/// (legacy paths that don't measure timing) so the field can be omitted.
///
/// `tokenize_ns` is the wall-clock cost of the synchronous
/// `renderChatTemplate + tokenizer.encode` step on the request thread.
/// Phase 4 #1 of `performance-plan.md` calls for instrumentation-first:
/// before we move tokenize onto a worker thread, we need numbers per
/// engine / prompt length. Pass 0 for legacy paths that don't measure it
/// (the field is then omitted from the JSON; existing callers stay shape-
/// compatible while the new ones surface the metric).
///
/// Iteration 2: chat-template render+tokenize wrapper that consults a
/// per-LoadedModel LRU cache before calling the underlying engine's
/// encoder. On hit the returned slice is a fresh allocation owned by the
/// caller (drop-in replacement for the engine encoders). On miss it
/// stores a copy of the result in the cache.
pub fn cachedFormatChat(
    allocator: std.mem.Allocator,
    io: std.Io,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    chat_config: *const chat_mod.ChatConfig,
    messages: []const chat_mod.Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    reasoning_effort: ?[]const u8,
    /// Extend the trailing assistant message rather than answering after it.
    continue_final: bool,
) ![]u32 {
    const cache_ptr: ?*tokenize_cache_mod.TokenizeCache = if (lm.tokenize_cache) |*tc| tc else null;
    const key_opt: ?u64 = if (cache_ptr != null)
        tokenize_cache_mod.TokenizeCache.keyFor(messages, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final, chat_config.chat_template_kwargs)
    else
        null;
    if (cache_ptr) |cache| if (key_opt) |key| {
        if (try cache.get(io, key, allocator)) |cached| return cached;
    };
    // An engine-owned template never reads
    // the effort string — only the Jinja paths thread it.
    // Backstop only. Both surfaces consult `continuationRejectReason` before
    // they get here, because an error returned from this depth reaches no
    // handler that can answer it — it unwinds to `handleConnectionThread`,
    // which logs and closes the socket, so the client sees a dropped
    // connection instead of a status line. A NEW surface that wires
    // continuation without asking first gets that ugly failure rather than a
    // silently doubled assistant turn; the scan below is what stops it
    // shipping.
    const engine: ?*const Served = if (lm.engine) |e| (if (e.caps().owns_tokenizer) e else null) else null;
    if (continue_final and engine != null and engine.?.caps().owns_template) return error.ContinuationUnsupported;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const turns = if (chat_config.tool_reminder != null and tools_json != null)
        try chat_mod.applyToolReminder(arena.allocator(), messages, chat_config.tool_reminder.?, chat_config.partSeparator())
    else
        messages;
    var out: Tokenizer.Encoded = .{};
    defer out.deinit(allocator);
    var rendered: []const u8 = "";
    defer allocator.free(rendered);
    if (engine) |e| {
        out.ids = .fromOwnedSlice(try engine_prompt.encodeChat(allocator, e, chat_config, turns, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final));
    } else {
        rendered = try chat_mod.renderMarkedChat(allocator, tok, turns, chat_config, tools_json, tool_choice_instruction, enable_thinking, reasoning_effort, continue_final);
        if (key_opt != null) try cache_ptr.?.start(io, allocator, rendered, tok.borderReach(), &out);
        try chat_mod.encodeRenderedChat(allocator, tok, chat_config, rendered, &out);
    }
    if (cache_ptr) |cache| if (key_opt) |key| {
        // Insert is best-effort; an OOM in the cache shouldn't fail the
        // request — the user already has their tokenized prompt.
        cache.put(io, key, rendered, &out) catch |err| {
            log.warn("[tokenize-cache] put failed: {s}\n", .{@errorName(err)});
        };
    };
    return out.ids.toOwnedSlice(allocator);
}

/// `formatChatUsage` with `completion_tokens_details.reasoning_tokens` when the reply reasoned; a re-encoded count can
/// overshoot the generated one, so it is capped at `completion_tokens`.
pub fn formatChatUsageWithReasoning(allocator: std.mem.Allocator, prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32, reasoning_tokens: u32) ![]u8 {
    const n = @min(reasoning_tokens, completion_tokens);
    if (n == 0) return formatChatUsage(allocator, prompt_tokens, completion_tokens, cached_tokens, "");
    var buf: [64]u8 = undefined;
    const details = try std.fmt.bufPrint(&buf, ",\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}", .{n});
    return formatChatUsage(allocator, prompt_tokens, completion_tokens, cached_tokens, details);
}

/// The chat-completions `usage` object, shared by the non-stream, tool-call
/// and streaming-final-chunk emitters so the shape never drifts per path.
/// `prompt_tokens_details.cached_tokens` is ALWAYS present (0 when cold) —
/// OpenAI emits it unconditionally, and black-box conformance/cost tooling
/// (llmprobe) treats a missing field as "no prompt caching" even though the
/// engine caches. `extra_details` is a pre-formatted `,"key":{...}` fragment
/// (completion_tokens_details) or "".
pub fn formatChatUsage(
    allocator: std.mem.Allocator,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    extra_details: []const u8,
) ![]u8 {
    return try std.fmt.allocPrint(allocator,
        \\{{"prompt_tokens":{d},"completion_tokens":{d},"total_tokens":{d},"prompt_tokens_details":{{"cached_tokens":{d}}}{s}}}
    , .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens, extra_details });
}

/// `thinking_tokens` is Anthropic's share of `output_tokens` spent thinking; a re-encoded count can overshoot the
/// generated one, so it is capped there.
pub fn formatAnthropicUsage(allocator: std.mem.Allocator, prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32, thinking_tokens: u32) ![]u8 {
    return try std.fmt.allocPrint(allocator,
        \\{{"input_tokens":{d},"output_tokens":{d},"output_tokens_details":{{"thinking_tokens":{d}}},"cache_creation_input_tokens":0,"cache_read_input_tokens":{d}}}
    , .{ prompt_tokens -| cached_tokens, completion_tokens, @min(thinking_tokens, completion_tokens), @min(cached_tokens, prompt_tokens) });
}

pub fn formatTimingsObject(
    allocator: std.mem.Allocator,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prefill_ns: u64,
    decode_ns: u64,
    tokenize_ns: u64,
) ![]u8 {
    if (prefill_ns == 0 and decode_ns == 0 and tokenize_ns == 0) return try allocator.alloc(u8, 0);
    const ns_per_ms_f: f64 = @as(f64, @floatFromInt(std.time.ns_per_ms));
    const p_ms = @as(f64, @floatFromInt(prefill_ns)) / ns_per_ms_f;
    const d_ms = @as(f64, @floatFromInt(decode_ns)) / ns_per_ms_f;
    const t_ms = @as(f64, @floatFromInt(tokenize_ns)) / ns_per_ms_f;
    // prompt_per_second reflects compute: divide by the tokens actually run
    // (prompt minus the KV-cache prefix). `cached_n` exposes the reuse so a
    // bench / client can tell a warm hit from a cold prefill.
    const p_tps = request_mod.prefillTokensPerSec(prompt_tokens, cached_tokens, prefill_ns);
    const d_tps = request_mod.tokensPerSec(completion_tokens, decode_ns);
    // Always emit `tokenize_ms` (even at 0.0) so clients can rely on the key
    // being present — they can branch on the value, not on presence/absence.
    return try std.fmt.allocPrint(
        allocator,
        \\{{"prompt_n":{d},"cached_n":{d},"prompt_ms":{d:.3},"prompt_per_second":{d:.3},"predicted_n":{d},"predicted_ms":{d:.3},"predicted_per_second":{d:.3},"tokenize_ms":{d:.3}}}
    ,
        .{ prompt_tokens, cached_tokens, p_ms, p_tps, completion_tokens, d_ms, d_tps, t_ms },
    );
}

/// Format the "prefill: X tok/s [(C cached / P total)], decode: Y tok/s" perf
/// bracket into `buf` so every API path logs prefill compute (and any prefix
/// reuse) identically. `cached > 0` adds the cached/total hint; otherwise the
/// short form keeps the existing log shape for cold prefills. Single source of
/// truth so the format never drifts across the chat/anthropic/streaming logs.
pub fn formatPerfBracket(
    buf: []u8,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prefill_ns: u64,
    decode_ns: u64,
) []const u8 {
    const p_tps = request_mod.prefillTokensPerSec(prompt_tokens, cached_tokens, prefill_ns);
    const d_tps = request_mod.tokensPerSec(completion_tokens, decode_ns);
    const s = if (cached_tokens > 0)
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s ({d} cached / {d} total), decode: {d:.1} tok/s", .{ p_tps, cached_tokens, prompt_tokens, d_tps })
    else
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s, decode: {d:.1} tok/s", .{ p_tps, d_tps });
    return s catch buf[0..0];
}

/// THE JSON string escaper for every response body. Every string here is model bytes
/// somewhere and a token is a BPE fragment, so invalid UTF-8 is sanitized INSIDE the
/// escaper (one U+FFFD per bad sequence); valid input passes through byte for byte.
pub fn jsonEscape(allocator: std.mem.Allocator, input: []const u8) ![]const u8 {
    var out: std.Io.Writer.Allocating = try .initCapacity(allocator, std.math.add(usize, input.len, 2) catch return error.OutOfMemory);
    errdefer out.deinit();
    json_text.write(&out.writer, input) catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

// ── tests ──

test "EVERY JSON string escaper survives bytes that are not valid UTF-8" {
    // Class guard over the three escapers (OpenAI/Anthropic/Responses, the prompt
    // render, Ollama NDJSON): one passing bytes through loses a whole reply.
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "near\xe8\x91\xe4\xb8\x89 in", // 3-byte lead, one continuation, then another lead
        "\xff\xfe", // never-valid lead bytes
        "tail\xf0\x9f", // first half of a 4-byte emoji, cut by max_tokens
    };
    for (cases) |bad| {
        const a1 = try jsonEscape(a, bad);
        defer a.free(a1);
        try std.testing.expect(std.unicode.utf8ValidateSlice(a1));

        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(a);
        try chat_mod.appendJsonString(a, &buf, bad);
        try std.testing.expect(std.unicode.utf8ValidateSlice(buf.items));

        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        try ollama_mod.writeJsonString(&out.writer, bad);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.written()));
    }
    // Valid input is passed through byte for byte.
    const good = try jsonEscape(a, "héllo \u{1F600}");
    defer a.free(good);
    try std.testing.expectEqualStrings("\"héllo \u{1F600}\"", good);
}

test "jsonEscape basic string" {
    const allocator = testing.allocator;
    const result = try jsonEscape(allocator, "hello");
    defer allocator.free(result);
    try testing.expectEqualStrings("\"hello\"", result);
}

test "jsonEscape special characters" {
    const allocator = testing.allocator;
    const result = try jsonEscape(allocator, "line1\nline2\t\"quoted\"\\back");
    defer allocator.free(result);
    try testing.expectEqualStrings("\"line1\\nline2\\t\\\"quoted\\\"\\\\back\"", result);
}

test "jsonEscape control characters" {
    const allocator = testing.allocator;
    const input = &[_]u8{ 0x01, 0x02 };
    const result = try jsonEscape(allocator, input);
    defer allocator.free(result);
    try testing.expectEqualStrings("\"\\u0001\\u0002\"", result);
}

test "jsonEscape empty string" {
    const allocator = testing.allocator;
    const result = try jsonEscape(allocator, "");
    defer allocator.free(result);
    try testing.expectEqualStrings("\"\"", result);
}

test "utf8TrailingIncomplete complete ASCII" {
    try testing.expectEqual(@as(usize, 0), utf8TrailingIncomplete("hello"));
}

test "utf8TrailingIncomplete complete multibyte" {
    // 🎉 = F0 9F 8E 89 (4-byte sequence, complete)
    try testing.expectEqual(@as(usize, 0), utf8TrailingIncomplete("\xF0\x9F\x8E\x89"));
}

test "utf8TrailingIncomplete partial 4-byte" {
    // First 3 bytes of a 4-byte sequence
    try testing.expectEqual(@as(usize, 3), utf8TrailingIncomplete("\xF0\x9F\x8E"));
    // First 2 bytes
    try testing.expectEqual(@as(usize, 2), utf8TrailingIncomplete("\xF0\x9F"));
    // First 1 byte
    try testing.expectEqual(@as(usize, 1), utf8TrailingIncomplete("\xF0"));
}

test "utf8TrailingIncomplete partial after complete" {
    // "hi" + first 2 bytes of emoji
    try testing.expectEqual(@as(usize, 2), utf8TrailingIncomplete("hi\xF0\x9F"));
}

test "utf8TrailingIncomplete empty" {
    try testing.expectEqual(@as(usize, 0), utf8TrailingIncomplete(""));
}

test "responses think hold-back never cuts a multibyte character" {
    // A CJK thought replayed token-by-token through the hold-back: every emitted
    // prefix must be valid UTF-8, and the stream must reassemble byte-exact.
    const allocator = testing.allocator;
    const tokens = [_][]const u8{
        "\xE7\x94\xA8",
        "\xE6\x88\xB7\xE9\x97\xAE",
        "\xE7\x9A\x84 9.11",
        "\xE8\xBF\x98\xE6\x98\xAF 9.9",
        "\xEF\xBC\x8C\xE5\x85\x88\xE6\xAF\x94",
        "\xE6\x95\xB4\xE6\x95\xB0",
        "\xEF\xBC\x8C\xE5\x86\x8D",
        "<|im_",
        "end|>",
    };
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    var reconstituted = std.ArrayList(u8).empty;
    defer reconstituted.deinit(allocator);
    for (tokens) |tok| {
        try buf.appendSlice(allocator, tok);
        const safe_len = thinkHoldBackLen(buf.items);
        if (safe_len == 0) continue;
        // The emitted prefix must be valid UTF-8 standing alone.
        try testing.expect(std.unicode.utf8ValidateSlice(buf.items[0..safe_len]));
        try reconstituted.appendSlice(allocator, buf.items[0..safe_len]);
        const remaining = try allocator.dupe(u8, buf.items[safe_len..]);
        defer allocator.free(remaining);
        buf.clearRetainingCapacity();
        try buf.appendSlice(allocator, remaining);
    }
    try reconstituted.appendSlice(allocator, buf.items);
    const want = "\xE7\x94\xA8\xE6\x88\xB7\xE9\x97\xAE\xE7\x9A\x84 9.11\xE8\xBF\x98\xE6\x98\xAF 9.9\xEF\xBC\x8C\xE5\x85\x88\xE6\xAF\x94\xE6\x95\xB4\xE6\x95\xB0\xEF\xBC\x8C\xE5\x86\x8D<|im_end|>";
    try testing.expectEqualStrings(want, reconstituted.items);
}

test "formatChatUsage: prompt_tokens_details.cached_tokens always present (llmprobe chat caching)" {
    const t = std.testing;
    const a = t.allocator;

    // Cold request: field present with 0, matching OpenAI's unconditional emission.
    const cold = try formatChatUsage(a, 100, 5, 0, "");
    defer a.free(cold);
    try t.expectEqualStrings(
        \\{"prompt_tokens":100,"completion_tokens":5,"total_tokens":105,"prompt_tokens_details":{"cached_tokens":0}}
    , cold);

    // Warm request: cached count surfaces; cached ≤ prompt by construction
    // (scheduler folds cached into prompt_tokens).
    const warm = try formatChatUsage(a, 300, 12, 250, "");
    defer a.free(warm);
    try t.expectEqualStrings(
        \\{"prompt_tokens":300,"completion_tokens":12,"total_tokens":312,"prompt_tokens_details":{"cached_tokens":250}}
    , warm);

    // Reasoning responses append completion_tokens_details after the prompt details.
    const with_details = try formatChatUsage(a, 10, 20, 4, ",\"completion_tokens_details\":{\"reasoning_tokens\":7}");
    defer a.free(with_details);
    try t.expectEqualStrings(
        \\{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":7}}
    , with_details);
}

test "Chat usage: completion_tokens_details.reasoning_tokens is part of completion_tokens" {
    const a = testing.allocator;
    for ([_]struct { reasoning: u32, want: ?i64 }{
        .{ .reasoning = 0, .want = null },
        .{ .reasoning = 40, .want = 40 },
        .{ .reasoning = 126, .want = 126 },
        .{ .reasoning = 127, .want = 126 },
    }) |case| {
        const json = try formatChatUsageWithReasoning(a, 100, 126, 30, case.reasoning);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const usage = parsed.value.object;
        const details = usage.get("completion_tokens_details");
        try testing.expectEqual(case.want, if (details) |d| d.object.get("reasoning_tokens").?.integer else null);
        try testing.expectEqual(@as(i64, 126), usage.get("completion_tokens").?.integer);
    }
}

test "Anthropic usage: cached input is a separate bucket, unlike OpenAI" {
    const a = testing.allocator;
    for ([_]struct { prompt: u32, cached: u32, input: u32 }{
        .{ .prompt = 100, .cached = 0, .input = 100 },
        .{ .prompt = 100, .cached = 40, .input = 60 },
        .{ .prompt = 92934, .cached = 91863, .input = 1071 },
        .{ .prompt = 100, .cached = 100, .input = 0 },
        .{ .prompt = 100, .cached = 101, .input = 0 },
    }) |case| {
        const json = try formatAnthropicUsage(a, case.prompt, 126, case.cached, 0);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const usage = parsed.value.object;
        const input = usage.get("input_tokens").?.integer;
        const created = if (usage.get("cache_creation_input_tokens")) |v| v.integer else 0;
        const cached = usage.get("cache_read_input_tokens").?.integer;
        try testing.expectEqual(@as(i64, case.prompt), input + created + cached);
        try testing.expectEqual(@as(i64, case.input), input);
        try testing.expectEqual(@as(i64, 0), created);
        try testing.expectEqual(@as(i64, @min(case.cached, case.prompt)), cached);
        try testing.expectEqual(@as(i64, 126), usage.get("output_tokens").?.integer);

        const openai = try formatChatUsage(a, case.prompt, 126, case.cached, "");
        defer a.free(openai);
        const chat_usage = try std.json.parseFromSlice(std.json.Value, a, openai, .{});
        defer chat_usage.deinit();
        const obj = chat_usage.value.object;
        try testing.expectEqual(@as(i64, case.prompt), obj.get("prompt_tokens").?.integer);
        try testing.expectEqual(@as(i64, case.prompt) + 126, obj.get("total_tokens").?.integer);
        try testing.expectEqual(@as(i64, case.cached), obj.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer);
    }
}

test "Anthropic usage: output_tokens_details.thinking_tokens is part of output_tokens" {
    const a = testing.allocator;
    for ([_]struct { thinking: u32, want: i64 }{
        .{ .thinking = 0, .want = 0 },
        .{ .thinking = 40, .want = 40 },
        .{ .thinking = 126, .want = 126 },
        .{ .thinking = 127, .want = 126 },
    }) |case| {
        const json = try formatAnthropicUsage(a, 100, 126, 30, case.thinking);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const usage = parsed.value.object;
        const details = usage.get("output_tokens_details");
        try testing.expectEqual(@as(?i64, case.want), if (details) |d| d.object.get("thinking_tokens").?.integer else null);
        try testing.expectEqual(@as(i64, 126), usage.get("output_tokens").?.integer);
    }
}

test "cachedFormatChat: a chat that grew takes the ids of its start from the cache" {
    // Bar: an id changed in the kept chat shows in the grown one (it was not encoded again); unchanged, every chat's ids are
    // `formatChat`'s, also after an edit in the middle and with a BOS the template does not write.
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        try tok.vocab.put(try a.dupe(u8, buf[0..try std.unicode.utf8Encode(cp, &buf)]), @intCast(byte));
    }
    for ([_][]const u8{ "<s>", "<|turn|>", "<|end|>" }, 900..) |t, id| try tok.special_tokens.put(try a.dupe(u8, t), @intCast(id));
    tok.bos_id = 900;
    const config = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}<|turn|>{{ m.role }}\n{{ m.content }}<|end|>{% endfor %}<|turn|>assistant\n",
        .bos_token = null, .eos_token = null, .add_bos_token = true, .allocator = a, .renders_tool_turn = true,
    };
    const first = [_]chat_mod.Message{ .{ .role = "system", .content = "Be <|end|> brief." }, .{ .role = "user", .content = "One" } };
    const grown = first ++ [_]chat_mod.Message{ .{ .role = "assistant", .content = "Two" }, .{ .role = "user", .content = "Three" } };
    const edited = [_]chat_mod.Message{ first[0], .{ .role = "user", .content = "One more" }, grown[2], grown[3] };
    for ([_]bool{ false, true }) |mark| {
        var lm: LoadedModel = undefined;
        lm.engine = null;
        lm.tokenize_cache = .init(a, 4);
        defer lm.tokenize_cache.?.deinit();
        for ([_][]const chat_mod.Message{ &first, &grown, &edited }, 0..) |chat, k| {
            const got = try cachedFormatChat(a, io, &lm, &tok, &config, chat, null, null, false, null, false);
            defer a.free(got);
            const want = try chat_mod.formatChat(a, &tok, chat, &config, null, null, false, null, false);
            defer a.free(want);
            if (mark and k > 0) want[2] = 7777;
            try testing.expectEqualSlices(u32, want, got);
            if (mark and k == 0) lm.tokenize_cache.?.entries.items[0].tokens[2] = 7777;
        }
    }
}

test "cachedFormatChat: a model's tool_reminder stands behind the tool results where the request has tools, whoever tokenizes" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        try tok.vocab.put(try a.dupe(u8, buf[0..try std.unicode.utf8Encode(cp, &buf)]), @intCast(byte));
    }
    const abi = @import("../../abi/engine.zig");
    var table = @import("../../testing/fake_engine.zig").own_thread;
    table.tokenize = struct {
        fn bytes(_: *anyopaque, text: abi.Str, _: bool, out: [*]u32, cap: usize) callconv(.c) usize {
            const s = abi.items(u8, text);
            for (s[0..@min(s.len, cap)], 0..) |c, i| out[i] = c;
            return s.len;
        }
    }.bytes;
    var served: Served = undefined;
    served.kind = .llama;
    served.table = &table;
    served.handle = &table;
    served.info.caps = .{ .owns_tokenizer = true };
    const config = chat_mod.ChatConfig{
        .chat_template = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}",
        .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .renders_tool_turn = true,
        .tool_reminder = "after {step}",
    };
    const chat = [_]chat_mod.Message{ .{ .role = "user", .content = "go" }, .{ .role = "assistant", .content = "ok" }, .{ .role = "tool", .content = "42", .tool_call_id = "c" } };
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]";
    for ([_]?*Served{ null, &served }) |engine| for ([_]?[]const u8{ tools, null }) |t| {
        var lm: LoadedModel = undefined;
        lm.engine = engine;
        lm.tokenize_cache = null;
        const ids = try cachedFormatChat(a, io, &lm, &tok, &config, &chat, t, null, false, null, false);
        defer a.free(ids);
        const text = try a.alloc(u8, ids.len);
        defer a.free(text);
        for (ids, text) |id, *c| c.* = @intCast(id);
        try testing.expectEqual(t != null, std.mem.endsWith(u8, text, "[tool]42[user]after 1"));
    };
}
