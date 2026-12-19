//! `splitThinkBlock`, `answerStopIndex`, and reasoning/content normalization.

const std = @import("std");
const testing = std.testing;

const lastUnclosedThinkOpen = @import("think_tags.zig").lastUnclosedThinkOpen;
const thinkOpenTagLenAt = @import("think_tags.zig").thinkOpenTagLenAt;
const indexOfThinkOpenTag = @import("think_tags.zig").indexOfThinkOpenTag;
const indexOfThinkCloseTag = @import("think_tags.zig").indexOfThinkCloseTag;
const indexOfChannelCloseTag = @import("think_tags.zig").indexOfChannelCloseTag;
const nextCleanReasoningChunk = @import("think_tags.zig").nextCleanReasoningChunk;
const trimLeakedToolMarkup = @import("../tools/markup_trim.zig").trimLeakedToolMarkup;
const trimTrailingThinkClosers = @import("think_tags.zig").trimTrailingThinkClosers;
const stripTrailingThinkOpen = @import("think_tags.zig").stripTrailingThinkOpen;
const ThinkSplit = @import("think_tags.zig").ThinkSplit;
const Dialect = @import("think_tags.zig").Dialect;
const isBareThinkDialect = @import("think_tags.zig").isBareThinkDialect;
const CTRL_THINK_OPEN = @import("think_tags.zig").CTRL_THINK_OPEN;
const CTRL_THINK_CLOSE = @import("think_tags.zig").CTRL_THINK_CLOSE;
const CTRL_TURN_END = @import("think_tags.zig").CTRL_TURN_END;
const MISTRAL_THINK_OPEN = @import("think_tags.zig").MISTRAL_THINK_OPEN;
const MISTRAL_THINK_CLOSE = @import("think_tags.zig").MISTRAL_THINK_CLOSE;
const MISTRAL_TOOL_OPEN = @import("think_tags.zig").MISTRAL_TOOL_OPEN;
const splitInklingChannels = @import("inkling.zig").splitInklingChannels;
const splitHarmonyChannels = @import("harmony.zig").splitHarmonyChannels;
const splitHarmonyChannelsVisible = @import("harmony.zig").splitHarmonyChannelsVisible;
const splitMuseChannels = @import("muse.zig").splitMuseChannels;
const streamContentLead = @import("stream_gate.zig").streamContentLead;

/// Split model output into reasoning_content and content.
/// Handles both `<think>...</think>` and Gemma 4's `<|channel>thought\n...<channel|>`.
/// `opened_by_template`: the generation prompt ended with a template-injected
/// think opener (see `promptTailOpensThink`), so output with no literal opener
/// and no close tag is still reasoning — generation started inside the block.
pub fn splitThinkBlock(text: []const u8, thinking: bool, opened_by_template: bool) ThinkSplit {
    return splitThinkBlockFor(text, thinking, opened_by_template, null);
}

pub fn splitThinkBlockFor(text: []const u8, thinking: bool, opened_by_template: bool, dialect: ?Dialect) ThinkSplit {
    const split = splitThinkBlockInner(text, thinking, opened_by_template, dialect, false);
    const reasoning: ?[]const u8 = if (split.reasoning_content) |r| blk: {
        const t = trimLeakedToolMarkup(r);
        break :blk if (t.len > 0) t else null;
    } else null;
    return .{ .reasoning_content = reasoning, .content = trimLeakedToolMarkup(split.content) };
}

/// Content slice for a gated-stream EOS flush: restores leading whitespace
/// trimmed by `splitThinkBlock` when visible content already started and
/// nothing but whitespace preceded `split.content` in `flush_text`.
pub fn streamTailContent(flush_text: []const u8, split: ThinkSplit, content_started: bool) []const u8 {
    if (!content_started or split.content.len == 0) return split.content;
    const base = @intFromPtr(flush_text.ptr);
    const cur = @intFromPtr(split.content.ptr);
    if (cur <= base or cur > base + flush_text.len) return split.content;
    const lead = flush_text[0 .. cur - base];
    if (std.mem.trim(u8, lead, "\n ").len != 0) return split.content;
    return flush_text[0 .. (cur - base) + split.content.len];
}

/// First match of a client stop string at or after `from` that the split delivers as
/// answer content, never reasoning. Judged on the text up to the match only, so a
/// stream and its finished text cut at the same byte.
pub fn answerStopIndex(text: []const u8, from: usize, stop: []const u8, opened_by_template: bool, thinking: bool, dialect: ?Dialect) ?usize {
    var pos = from;
    while (std.mem.indexOfPos(u8, text, pos, stop)) |idx| : (pos = idx + 1) {
        const head = text[0 .. idx + stop.len];
        const c = splitThinkBlockKeepingMarkup(head, thinking, opened_by_template, dialect).content;
        const start = @intFromPtr(c.ptr) -% @intFromPtr(head.ptr);
        if (c.len == 0 or start > idx) continue;
        // The split trims trailing whitespace off the content; a match right after it is still answer.
        const end = start + c.len;
        if (idx <= end or std.mem.trim(u8, head[end..idx], " \t\r\n").len == 0) return idx;
    }
    return null;
}

/// The split WITHOUT the leaked-markup cut — for callers that need the raw
/// post-think text (no-tools passthrough or `content_for_tools`).
/// Every arm below returns raw slices; the cut is applied ONCE in
/// `splitThinkBlockFor` above so a new arm cannot forget it.
pub fn splitThinkBlockKeepingMarkup(text: []const u8, thinking: bool, opened_by_template: bool, dialect: ?Dialect) ThinkSplit {
    return splitThinkBlockInner(text, thinking, opened_by_template, dialect, true);
}

fn splitThinkBlockInner(text: []const u8, thinking: bool, opened_by_template: bool, dialect: ?Dialect, keep_markup: bool) ThinkSplit {
    // gpt_oss / harmony channel segments (`analysis` / `final` /
    // `commentary to=functions.X`). Keyed on `<|channel|>`; must run BEFORE
    // the muse arm, which shares the `<|message|>` marker.
    if (dialect == null or dialect == .harmony) {
        const maybe = if (keep_markup) splitHarmonyChannels(text) else splitHarmonyChannelsVisible(text);
        if (maybe) |split| return split;
    }
    // Muse-Glimmer channel segments (`to=self` / `to=user` / tool). Keyed on
    // the `<|message|>` marker, minus harmony's `<|channel|>`; runs regardless
    // of the `thinking` flag because the headers need stripping either way.
    if (dialect == null or dialect == .muse) {
        if (splitMuseChannels(text)) |split| return split;
    }
    // Inkling (inkling_mm_model) message channels: the model emits role-less
    // MESSAGES — `<|content_thinking|>R<|end_message|>` then
    // `<|message_model|><|content_text|>C<|end_message|>` — not a tag pair.
    // Keyed on channel openers no other family emits; runs regardless of the
    // `thinking` flag because the content marker needs stripping either way.
    if (dialect == null or dialect == .inkling) {
        if (splitInklingChannels(text)) |split| return split;
    }
    // Gemma 4 style: <|channel>thought\n...<channel|>\n<|channel>\ncontent
    if (dialect == null or dialect == .gemma) {
        if (indexOfChannelCloseTag(text, 0)) |end| {
            const think_tag = "<|channel>thought\n";
            const reasoning_start: usize = if (std.mem.startsWith(u8, text, think_tag)) think_tag.len else if (std.mem.startsWith(u8, text, "<|channel>thought")) "<|channel>thought".len else 0;
            const reasoning = std.mem.trim(u8, text[reasoning_start..end], "\n ");
            var content = std.mem.trimStart(u8, text[end + 10 ..], "\n ");
            // Strip the content channel tag: <|channel>\n or <|channel>. A
            // re-opened THOUGHT channel (`<|channel>thought…`) is NOT a content
            // opener — stripping its `<|channel>` prefix here left a bare "thought"
            // in visible content ( live); leave it for stripTrailingThinkOpen.
            if (std.mem.startsWith(u8, content, "<|channel>\n")) {
                content = content[11..];
            } else if (std.mem.startsWith(u8, content, "<|channel>") and !std.mem.startsWith(u8, content, "<|channel>thought")) {
                content = content[10..];
            }
            content = std.mem.trimStart(u8, content, "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = trimTrailingThinkClosers(stripTrailingThinkOpen(content, dialect), dialect),
            };
        }
    }
    // Standard style: <think>...</think> (or the Hy3-suffixed / ctrl / Mistral variant).
    // When thinking is off and the prompt did not open a block, require a pos-0
    // opener so literal mid-prose `</think>` never splits content.
    const is_bare = isBareThinkDialect(dialect);
    if ((dialect == null or is_bare) and (thinking or opened_by_template or thinkOpenTagLenAt(text) != null)) {
        if (indexOfThinkCloseTag(text, 0)) |close| {
            const reasoning_start: usize = thinkOpenTagLenAt(text) orelse 0;
            const reasoning = std.mem.trim(u8, text[reasoning_start..close.pos], "\n ");
            const content = std.mem.trimStart(u8, text[close.pos + close.len ..], "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = if (is_bare)
                    (if (std.mem.endsWith(u8, content, CTRL_TURN_END)) content[0 .. content.len - CTRL_TURN_END.len] else content)
                else
                    trimTrailingThinkClosers(stripTrailingThinkOpen(content, dialect), dialect),
            };
        }
    }
    // Pos-0 unclosed `<think>` / `<|channel>thought` is still reasoning even when thinking=false.
    const open_think = (dialect == null or is_bare) and thinkOpenTagLenAt(text) != null;
    const open_gemma = (dialect == null or dialect == .gemma) and std.mem.startsWith(u8, text, "<|channel>thought");
    if (open_think or open_gemma) {
        const start: usize = if (open_think) thinkOpenTagLenAt(text).? else if (std.mem.startsWith(u8, text, "<|channel>thought\n")) "<|channel>thought\n".len else "<|channel>thought".len;
        // Mistral v15: `[TOOL_CALLS]` inside unclosed `[THINK]` implicitly ends reasoning.
        if (open_think and std.mem.startsWith(u8, text, MISTRAL_THINK_OPEN)) {
            if (std.mem.indexOfPos(u8, text, start, MISTRAL_TOOL_OPEN)) |tp| {
                const reasoning = std.mem.trim(u8, text[start..tp], "\n ");
                return .{
                    .reasoning_content = if (reasoning.len > 0) reasoning else null,
                    .content = std.mem.trimStart(u8, text[tp..], "\n "),
                };
            }
        }
        const reasoning = std.mem.trimStart(u8, text[start..], "\n ");
        return .{ .reasoning_content = if (reasoning.len > 0) reasoning else null, .content = "" };
    }
    if (thinking or opened_by_template or dialect == .gemma) {
        if (opened_by_template) {
            const reasoning = std.mem.trimStart(u8, text, "\n ");
            return .{ .reasoning_content = if (reasoning.len > 0) reasoning else null, .content = "" };
        }
        // Prose answer that ENDS by opening a new, unclosed thought block
        // (Gemma 12B tail behavior): the text before the opener is the
        // answer; the dangling thought is reasoning. The raw opener tag must
        // never leak into visible content.
        if (!is_bare) if (lastUnclosedThinkOpen(text, dialect)) |o| {
            const content = std.mem.trimEnd(u8, std.mem.trimStart(u8, text[0..o.pos], "\n "), "\n ");
            const reasoning = std.mem.trim(u8, text[o.after..], "\n ");
            return .{
                .reasoning_content = if (reasoning.len > 0) reasoning else null,
                .content = content,
            };
        };
        // No thought block, but the model may have emitted (or been truncated
        // right after) a dangling Gemma 4 *content* channel opener `<|channel>`
        // / `<|channel>\n`. Strip it so a cut-off reply never leaks the raw
        // control tag into visible content; whatever follows is the answer.
        var content = std.mem.trimStart(u8, text, "\n ");
        if (dialect == null or dialect == .gemma) {
            if (std.mem.startsWith(u8, content, "<|channel>\n")) {
                content = content[11..];
            } else if (std.mem.startsWith(u8, content, "<|channel>")) {
                content = content[10..];
            }
        }
        var out_content = std.mem.trimStart(u8, content, "\n ");
        if ((dialect == null or is_bare) and std.mem.endsWith(u8, std.mem.trimEnd(u8, out_content, "\n \t\r"), CTRL_TURN_END)) {
            out_content = trimTrailingThinkClosers(out_content, dialect);
        }
        return .{ .reasoning_content = null, .content = out_content };
    }
    return .{ .reasoning_content = null, .content = if ((dialect == null or is_bare) and std.mem.endsWith(u8, text, CTRL_TURN_END)) text[0 .. text.len - CTRL_TURN_END.len] else text };
}

pub const ThinkStyle = enum { think, channel, ctrl, mistral };
const ThinkOpen = struct { pos: usize, after: usize, style: ThinkStyle };

/// Earliest think/thought opener at or after `from`, scoped by dialect.
pub fn nextThinkOpen(text: []const u8, from: usize, dialect: ?Dialect) ?ThinkOpen {
    const chan = if (dialect == null or dialect == .gemma) std.mem.indexOfPos(u8, text, from, "<|channel>thought") else null;
    const think = if (dialect == null or isBareThinkDialect(dialect)) indexOfThinkOpenTag(text, from) else null;
    if (chan == null and think == null) return null;
    if (think == null or (chan != null and chan.? < think.?.pos)) {
        return .{ .pos = chan.?, .after = chan.? + "<|channel>thought".len, .style = .channel };
    }
    const at = text[think.?.pos..];
    const style: ThinkStyle = if (std.mem.startsWith(u8, at, CTRL_THINK_OPEN)) .ctrl else if (std.mem.startsWith(u8, at, MISTRAL_THINK_OPEN)) .mistral else .think;
    return .{ .pos = think.?.pos, .after = think.?.pos + think.?.len, .style = style };
}

/// Earliest close tag at or after `from` (scoped by dialect).
fn nextThinkClose(text: []const u8, from: usize, dialect: ?Dialect) ?ThinkOpen {
    const chan = if (dialect == null or dialect == .gemma) std.mem.indexOfPos(u8, text, from, "<channel|>") else null;
    const think = if (dialect == null or isBareThinkDialect(dialect)) indexOfThinkCloseTag(text, from) else null;
    if (chan == null and think == null) return null;
    if (think == null or (chan != null and chan.? < think.?.pos)) {
        return .{ .pos = chan.?, .after = chan.? + "<channel|>".len, .style = .channel };
    }
    const at = text[think.?.pos..];
    const style: ThinkStyle = if (std.mem.startsWith(u8, at, CTRL_THINK_CLOSE)) .ctrl else if (std.mem.startsWith(u8, at, MISTRAL_THINK_CLOSE)) .mistral else .think;
    return .{ .pos = think.?.pos, .after = think.?.pos + think.?.len, .style = style };
}

/// Skip an optional Gemma 4 CONTENT channel opener (`<|channel>` not followed
/// by `thought`) plus surrounding newlines, right after a thought close.
fn skipContentChannelTag(text: []const u8, start: usize) usize {
    var pos = start;
    while (pos < text.len and (text[pos] == '\n' or text[pos] == ' ')) pos += 1;
    const tag = "<|channel>";
    if (pos + tag.len <= text.len and std.mem.eql(u8, text[pos .. pos + tag.len], tag)) {
        const rest = text[pos + tag.len ..];
        if (!std.mem.startsWith(u8, rest, "thought")) {
            pos += tag.len;
            while (pos < text.len and (text[pos] == '\n' or text[pos] == ' ')) pos += 1;
        }
    }
    return pos;
}

/// Merge ALL closed think/thought blocks in `text` into one leading block.
///
/// The split/strip layer understands exactly one leading block plus an
/// optional UNCLOSED trailing opener. Gemma 4 12B, however, re-opens a thought
/// channel mid-turn and closes it again (`…content<|channel>thought\n…
/// <channel|>more content`) — observed live via Claude Code on /v1/messages,
/// where the raw pair leaked verbatim into the visible text block. This pass
/// rewrites such output to `<|channel>thought\n{all thought text}<channel|>
/// {all content}` so every downstream consumer (splitThinkBlock,
/// parseToolCalls) handles it unchanged.
///
/// Returns null when no rewrite is needed (zero or one LEADING closed block —
/// the overwhelmingly common case, zero-cost). An unclosed trailing opener is
/// left in place for the existing trailing-strip logic.
pub fn normalizeEmbeddedThinkBlocks(allocator: std.mem.Allocator, text: []const u8, dialect: ?Dialect) !?[]u8 {
    if (dialect != null and dialect != .gemma) return null;
    var reasoning_parts = std.ArrayList([]const u8).empty;
    defer reasoning_parts.deinit(allocator);
    var content_parts = std.ArrayList([]const u8).empty;
    defer content_parts.deinit(allocator);

    var style: ThinkStyle = .channel;
    var style_set = false;
    var closed_blocks: usize = 0;
    var first_block_leading = false;
    var has_interior_channel_thought = false;
    var pos: usize = 0;

    // Template-opened leading block: a close tag BEFORE any opener (Qwen
    // renders `…assistant\n<think>\n` into the prompt, so output starts
    // mid-thought and contains only the close).
    if (nextThinkClose(text, 0, dialect)) |lc| {
        const open_pos = if (nextThinkOpen(text, 0, dialect)) |o| o.pos else text.len;
        if (lc.pos < open_pos) {
            const part = std.mem.trim(u8, text[0..lc.pos], "\n ");
            if (std.mem.indexOf(u8, part, "<|channel>thought") != null) has_interior_channel_thought = true;
            try reasoning_parts.append(allocator, part);
            style = lc.style;
            style_set = true;
            closed_blocks += 1;
            first_block_leading = true;
            pos = if (lc.style == .channel) skipContentChannelTag(text, lc.after) else lc.after;
        }
    }

    while (true) {
        const o = nextThinkOpen(text, pos, dialect) orelse {
            try content_parts.append(allocator, text[pos..]);
            break;
        };
        const close_tag: []const u8 = switch (o.style) {
            .think => "</think>",
            .channel => "<channel|>",
            .ctrl => CTRL_THINK_CLOSE,
            .mistral => MISTRAL_THINK_CLOSE,
        };
        const close_pos = std.mem.indexOfPos(u8, text, o.after, close_tag) orelse {
            // An unclosed thought block containing nested `<|channel>thought`
            // markers gets only those interior markers stripped; otherwise keep
            // the trailing unclosed opener verbatim for trailing-strip logic.
            if (closed_blocks == 0 and o.style == .channel and
                std.mem.indexOfPos(u8, text, o.after, "<|channel>thought") != null)
            {
                var out = std.ArrayList(u8).empty;
                errdefer out.deinit(allocator);
                try out.appendSlice(allocator, text[0..o.after]);
                var cur: usize = 0;
                const tail = text[o.after..];
                while (nextCleanReasoningChunk(tail, &cur, dialect)) |chunk| {
                    try out.appendSlice(allocator, chunk);
                }
                return try out.toOwnedSlice(allocator);
            }
            try content_parts.append(allocator, text[pos..]);
            break;
        };
        try content_parts.append(allocator, text[pos..o.pos]);
        const part = std.mem.trim(u8, text[o.after..close_pos], "\n ");
        if (std.mem.indexOf(u8, part, "<|channel>thought") != null) has_interior_channel_thought = true;
        try reasoning_parts.append(allocator, part);
        if (!style_set) {
            style = o.style;
            style_set = true;
        }
        closed_blocks += 1;
        if (o.pos == 0) first_block_leading = true;
        pos = if (o.style == .channel) skipContentChannelTag(text, close_pos + close_tag.len) else close_pos + close_tag.len;
    }

    // Rewrite only when merging blocks or cleaning interior `<|channel>thought`.
    if (closed_blocks == 0) return null;
    if (closed_blocks == 1 and first_block_leading and !has_interior_channel_thought) return null;

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, switch (style) {
        .think => "<think>\n",
        .channel => "<|channel>thought\n",
        .ctrl => CTRL_THINK_OPEN,
        .mistral => MISTRAL_THINK_OPEN,
    });
    var first = true;
    for (reasoning_parts.items) |r| {
        if (r.len == 0) continue;
        if (!first) try out.appendSlice(allocator, "\n\n");
        var cur: usize = 0;
        while (nextCleanReasoningChunk(r, &cur, dialect)) |chunk| {
            try out.appendSlice(allocator, chunk);
        }
        first = false;
    }
    try out.appendSlice(allocator, switch (style) {
        .think => "</think>\n",
        .channel => "<channel|>\n",
        .ctrl => CTRL_THINK_CLOSE,
        .mistral => MISTRAL_THINK_CLOSE,
    });
    first = true;
    for (content_parts.items) |c| {
        const trimmed = std.mem.trim(u8, c, "\n ");
        if (trimmed.len == 0) continue;
        if (!first) try out.append(allocator, '\n');
        try out.appendSlice(allocator, trimmed);
        first = false;
    }
    return try out.toOwnedSlice(allocator);
}

/// Streaming-only: the head of a think block can no longer grow into any
/// opener the stream strips (`<…` markers, muse `assistant`/`to=` headers), so
/// a short first token is reasoning now instead of waiting for 7 bytes.
pub fn cannotOpenThink(buf: []const u8) bool {
    const rest = std.mem.trimStart(u8, buf, " \n");
    if (rest.len == 0 or rest[0] == '<' or rest[0] == '[') return false;
    for ([_][]const u8{ "assistant", "to=" }) |w| {
        if (std.mem.startsWith(u8, w, rest[0..@min(rest.len, w.len)])) return false;
    }
    return true;
}

// ── tests ──

test "split content: think tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock("<think>reasoning</think>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock("<think>reasoning</think>\nHello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock("<think>reasoning</think>\n\nHello", true, false).content);
}

test "split content: empty for open think tag (truncated thought is never content)" {
    try testing.expectEqualStrings("", splitThinkBlock("<think>still thinking...", true, false).content);
}

test "split content: text without think tags passes through" {
    try testing.expectEqualStrings("Hello world", splitThinkBlock("Hello world", true, false).content);
}

test "splitThinkBlock with complete think block" {
    const result = splitThinkBlock("<think>reasoning here</think>answer here", false, false);
    try testing.expectEqualStrings("reasoning here", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock with empty reasoning" {
    const result = splitThinkBlock("<think>\n\n</think>\n\nactual content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("actual content", result.content);
}

test "splitThinkBlock thinking=true no close tag, literal opener present" {
    // Model entered thinking but ran out of tokens before closing.
    const result = splitThinkBlock("<think>partial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, template-opened block" {
    // Qwen 3.6 truncated-thinking leak (regression): the chat template injects
    // `<think>\n` into the generation prompt, so the model's output starts
    // INSIDE the think block with no literal opener. If generation stops
    // (length) before `</think>`, every token so far is reasoning — it must
    // land in reasoning_content, never in content. Matches the streaming path.
    const result = splitThinkBlock("The user wants 17*23. Let me compute", true, true);
    try testing.expectEqualStrings("The user wants 17*23. Let me compute", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock thinking=true no close tag, no opener, template did NOT open" {
    // Gemma-style direct answer: thinking enabled but the template injects no
    // opener and the model answered without a thought channel. The answer must
    // stay visible as content.
    const result = splitThinkBlock("It is currently 8:15 AM PDT.", true, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("It is currently 8:15 AM PDT.", result.content);
}

test "splitThinkBlock template-opened block with close tag still splits" {
    // Normal Qwen 3.6 round: no literal opener (template-injected), close tag
    // present — reasoning before it, content after.
    const result = splitThinkBlock("compute 340+51=391</think>\n\n391.", true, true);
    try testing.expectEqualStrings("compute 340+51=391", result.reasoning_content.?);
    try testing.expectEqualStrings("391.", result.content);
}

test "splitThinkBlock thinking=false no tags" {
    const result = splitThinkBlock("just content", false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("just content", result.content);
}

test "splitThinkBlock strips think prefix in thinking mode" {
    const result = splitThinkBlock("<think>my reasoning", true, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock: Inkling message channels (thinking + text + truncation)" {
    // Real REAP25 captures: the model emits role-less MESSAGES —
    // a thinking message, then a fresh <|message_model|> text message — not a
    // tag pair. Channel markers must never leak into content or reasoning.
    {
        const out = "<|content_thinking|>Shorter wavelengths scatter more.<|end_message|><|message_model|><|content_text|>Rayleigh scattering.<|end_message|>";
        const split = splitThinkBlock(out, true, false);
        try testing.expectEqualStrings("Shorter wavelengths scatter more.", split.reasoning_content.?);
        try testing.expectEqualStrings("Rayleigh scattering.", split.content);
    }
    // Thinking-off shape (live capture: chat 2+2)
    {
        const out = "<|content_text|>4<|end_message|>";
        const split = splitThinkBlock(out, false, false);
        try testing.expect(split.reasoning_content == null);
        try testing.expectEqualStrings("4", split.content);
    }
    // Length-truncated mid-thought: reasoning, never content
    {
        const out = "<|content_thinking|>The user is asking for";
        const split = splitThinkBlock(out, true, false);
        try testing.expectEqualStrings("The user is asking for", split.reasoning_content.?);
        try testing.expectEqualStrings("", split.content);
    }
    // Raw-completion shape: leading <|end_message|><|message_model|> before
    // the first channel marker (no template context).
    {
        const out = "<|end_message|><|message_model|><|content_thinking|>Standard implementation.<|end_message|><|message_model|><|content_text|>def fib(n): ...<|end_message|>";
        const split = splitThinkBlock(out, true, false);
        try testing.expectEqualStrings("Standard implementation.", split.reasoning_content.?);
        try testing.expectEqualStrings("def fib(n): ...", split.content);
    }
}

test "cannotOpenThink decides a short think head only once no opener can follow" {
    try testing.expect(cannotOpenThink("The"));
    try testing.expect(cannotOpenThink("\nOk"));
    try testing.expect(!cannotOpenThink("<"));
    try testing.expect(!cannotOpenThink("<thi"));
    try testing.expect(!cannotOpenThink(" \n"));
    try testing.expect(!cannotOpenThink("to"));
    try testing.expect(!cannotOpenThink("assis"));
    try testing.expect(!cannotOpenThink(""));
}

test "splitThinkBlock with think block before tool call" {
    const text = "<think>I need to call the calculator</think>\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"a\": 5}}\n</tool_call>";
    const result = splitThinkBlock(text, false, false);
    try testing.expectEqualStrings("I need to call the calculator", result.reasoning_content.?);
    // `content` is VISIBLE text, so the call block is cut: parseToolCalls runs
    // on the raw output, and whatever it leaves behind is markup the client
    // must never render.
    try testing.expectEqualStrings("", result.content);
    // The keeping-markup variant is what the one parse-from-content caller
    // (/v1/messages non-streaming) uses, and it still hands over the block.
    const raw = splitThinkBlockKeepingMarkup(text, false, false, null);
    try testing.expect(std.mem.startsWith(u8, raw.content, "<tool_call>"));
}

test "splitThinkBlock with think block before regular content" {
    const text = "<think>Let me think about this</think>\n\nThe answer is 42.";
    const result = splitThinkBlock(text, false, false);
    try testing.expectEqualStrings("Let me think about this", result.reasoning_content.?);
    try testing.expectEqualStrings("The answer is 42.", result.content);
}

test "splitThinkBlock with empty think block" {
    const text = "<think>\n\n</think>\n\nJust content here.";
    const result = splitThinkBlock(text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("Just content here.", result.content);
}

test "splitThinkBlock no think tags with tool call" {
    const text = "<tool_call>\n{\"name\": \"search\", \"arguments\": {}}\n</tool_call>";
    const result = splitThinkBlock(text, false, false);
    try testing.expect(result.reasoning_content == null);
    try testing.expectEqualStrings("", result.content);
    try testing.expectEqualStrings(text, splitThinkBlockKeepingMarkup(text, false, false, null).content);
}

test "split content: Gemma 4 channel tags never reach content" {
    try testing.expectEqualStrings("Hello", splitThinkBlock("<|channel>thought\nreasoning here<channel|>Hello", true, false).content);
    try testing.expectEqualStrings("Hello", splitThinkBlock("<|channel>thought\nreasoning<channel|>\nHello", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock("<|channel>thought\nstill thinking...", true, false).content);
}

test "splitThinkBlock Gemma 4 channel tags" {
    const result = splitThinkBlock("<|channel>thought\nmy reasoning<channel|>answer here", false, false);
    try testing.expectEqualStrings("my reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("answer here", result.content);
}

test "splitThinkBlock Gemma 4 thinking in progress" {
    const result = splitThinkBlock("<|channel>thought\npartial reasoning", true, false);
    try testing.expectEqualStrings("partial reasoning", result.reasoning_content.?);
    try testing.expectEqualStrings("", result.content);
}

test "splitThinkBlock truncated mid-thinking does not leak channel tag" {
    // Truncation regression: the model emitted the Gemma 4 *content* channel
    // opener (`<|channel>\n…`) directly — no thought block and no `<channel|>`
    // close — then hit the output cap. The raw `<|channel>` control tag must
    // never reach visible content.
    {
        const r = splitThinkBlock("<|channel>\nThe answer is 42.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("The answer is 42.", r.content);
    }
    // Bare dangling opener (cut off right after the tag) → nothing visible.
    {
        const r = splitThinkBlock("<|channel>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        const r = splitThinkBlock("<|channel>\n", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    // The template-injected-but-no-tags case must still pass through untouched.
    {
        const r = splitThinkBlock("It is currently 8:15 AM PDT.", true, false);
        try testing.expect(r.reasoning_content == null);
        try testing.expectEqualStrings("It is currently 8:15 AM PDT.", r.content);
    }
}

test "splitThinkBlock trailing unclosed thought opener does not leak (Gemma 12B pi regression)" {
    // Gemma 4 12B answers in prose, then opens a NEW thought channel right
    // before the turn ends (its known channel-thought tail behavior). The raw
    // `<|channel>thought` opener — and any unclosed thought text after it —
    // must never reach visible content; pi rendered the literal tag to users.
    {
        // Bare trailing opener, nothing after.
        const r = splitThinkBlock("Here is the design.\n<|channel>thought", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expect(r.reasoning_content == null);
    }
    {
        // Trailing opener with unclosed thought text → thought is reasoning.
        const r = splitThinkBlock("Here is the design.\n<|channel>thought\nI should now write the file", true, false);
        try testing.expectEqualStrings("Here is the design.", r.content);
        try testing.expectEqualStrings("I should now write the file", r.reasoning_content.?);
    }
    {
        // Same shape for the <think> family.
        const r = splitThinkBlock("Done.\n<think>wait, maybe I", true, false);
        try testing.expectEqualStrings("Done.", r.content);
        try testing.expectEqualStrings("wait, maybe I", r.reasoning_content.?);
    }
}

test "split content: trailing unclosed thought opener does not leak" {
    // The visible text must be truncated at a trailing unclosed opener (the
    // tag and dangling thought are reasoning, never content).
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock("Here is the design.\n<|channel>thought", true, false).content);
    try testing.expectEqualStrings("Here is the design.", splitThinkBlock("Here is the design.\n<|channel>thought\nI should now write", true, false).content);
    try testing.expectEqualStrings("Done.", splitThinkBlock("Done.\n<think>hmm", true, false).content);
}

test "in-thought tool markup never rides out as reasoning" {
    // Live (DeepSeek-V4-Flash-0731 agent session): the model
    // emitted a complete DSML call INSIDE its think block, closed the block,
    // then issued a different call in content. parseToolCalls works on the
    // post-think text, so the in-thought call is deliberately skipped — but
    // it rode out verbatim in reasoning_content, and the client round-tripped
    // it into every later prompt.
    const raw = "Let me check the directory.<｜DSML｜tool_calls>\n" ++
        "<｜DSML｜invoke name=\"listFiles\">\n" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">quake</｜DSML｜parameter>\n" ++
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls></think>I'll build it.";
    const split = splitThinkBlock(raw, true, true);
    try testing.expectEqualStrings("Let me check the directory.", split.reasoning_content.?);
    try testing.expectEqualStrings("I'll build it.", split.content);

    // Reasoning that is NOTHING but markup reports no reasoning at all.
    const only_markup = splitThinkBlock("<｜DSML｜tool_calls>\n</｜DSML｜tool_calls></think>answer", true, true);
    try testing.expectEqual(@as(?[]const u8, null), only_markup.reasoning_content);
    try testing.expectEqualStrings("answer", only_markup.content);
}

test "splitThinkBlock re-opened thought opener right after close does not leak" {
    // live regression (gemma-4): the model closed its thought
    // channel and IMMEDIATELY re-opened a fresh one with nothing between, then
    // the turn ended. The leading-strip consumed the first closed block,
    // leaving the bare re-opened opener at pos 0 of the remainder — it must
    // still vanish, and `<|channel>thought` must never be mis-stripped as a
    // CONTENT channel (`<|channel>`), which leaked a glued "thought".
    {
        const r = splitThinkBlock("<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false);
        try testing.expectEqualStrings("", r.content);
        try testing.expectEqualStrings("Let me plan.", r.reasoning_content.?);
    }
    {
        // <think> family equivalent.
        const r = splitThinkBlock("<think>plan</think>\n<think>", true, false);
        try testing.expectEqualStrings("", r.content);
    }
    {
        // Content BETWEEN the close and the re-open must survive the cut.
        const r = splitThinkBlock("<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false);
        try testing.expectEqualStrings("Ready.", r.content);
    }
}

test "split content: re-opened thought opener right after close does not leak" {
    // Same regression, content side — this is the exact form that reached
    // chat-history.json (`<|channel>thought\n` as the whole content).
    try testing.expectEqualStrings("", splitThinkBlock("<|channel>thought\nLet me plan.<channel|>\n<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("Ready.", splitThinkBlock("<|channel>thought\nPlan.<channel|>\nReady.<|channel>thought\n", true, false).content);
    try testing.expectEqualStrings("", splitThinkBlock("<think>plan</think>\n<think>", true, false).content);
}

test "split content: trailing <channel|> close-marker spam never leaks (degenerate model output)" {
    // Live soak capture (record 2151, a Gemma reasoning variant): the model emitted
    // reasoning, one <channel|> close, a scrap of content, then SPAMMED 16 more bare
    // <channel|> close markers. The leading cut takes the FIRST close, and the
    // trailing-open cut only handles unclosed OPENERS — so the 16 stray CLOSE markers
    // leaked into visible content. A close marker is never valid at the tail of
    // content; trailing closers (and openers) are trimmed so <channel|> can't leak.
    const text = "Reasoning here about the file.\n<channel|>`glob` `./game.js`\n\n" ++
        "<channel|><channel|><channel|><channel|><channel|>";
    const content = splitThinkBlock(text, true, false).content;
    try testing.expect(std.mem.indexOf(u8, content, "<channel|>") == null);
    // The scrap of real content before the spam survives.
    try testing.expect(std.mem.indexOf(u8, content, "glob") != null);
}

test "split content: trailing </think> close spam never leaks" {
    const text = "<think>plan</think>The answer.</think></think></think>";
    const content = splitThinkBlock(text, true, false).content;
    try testing.expect(std.mem.indexOf(u8, content, "</think>") == null);
    try testing.expect(std.mem.indexOf(u8, content, "The answer.") != null);
}

test "split content: orphan Gemma <tool_call|> close never leaks (no-tag-leak)" {
    // Live soak (gemma-4-26B-A4B-it-qat-4bit, tools present, a "no
    // tools needed" probe at temp 0.7): the model degenerated into a bare
    // 1-token <tool_call|> CLOSE with NO <|tool_call> opener, so parseToolCalls
    // found no call and the orphan control token leaked as the ENTIRE visible
    // content (server response content == "<tool_call|>"). A tool CLOSE marker is
    // never valid at the tail of content — same class as the <channel|> spam.
    // parseToolCalls already extracted any real call before this split runs, so
    // any residual <tool_call|> here is orphan by construction.
    try testing.expectEqualStrings("", splitThinkBlock("<tool_call|>", true, false).content);
    try testing.expectEqualStrings("Sure.", splitThinkBlock("Sure.<tool_call|>", true, false).content);
    // Legit prose (no control token) is untouched.
    try testing.expectEqualStrings("2 + 2 = 4", splitThinkBlock("2 + 2 = 4", true, false).content);
}

test "splitThinkBlock content never keeps trailing channel close spam" {
    const text = "<|channel>thought\nplan<channel|>\n<|channel>\nThe answer.<channel|><channel|><channel|>";
    const split = splitThinkBlock(text, true, false);
    try testing.expect(std.mem.indexOf(u8, split.content, "<channel|>") == null);
    try testing.expect(std.mem.indexOf(u8, split.content, "The answer.") != null);
}

// ── Hy3 (hy_v3 / Hunyuan 3) suffixed think tags + tag-format tool calls ──

test "hy3 think: splitThinkBlock splits on </think:opensource>" {
    const out = "I reason here.</think:opensource>The answer is 4.";
    const split = splitThinkBlock(out, true, true);
    try testing.expectEqualStrings("I reason here.", split.reasoning_content.?);
    try testing.expectEqualStrings("The answer is 4.", split.content);
}

test "hy3 think: literal suffixed opener + close" {
    const out = "<think:opensource>hmm</think:opensource>Answer.";
    const split = splitThinkBlock(out, true, false);
    try testing.expectEqualStrings("hmm", split.reasoning_content.?);
    try testing.expectEqualStrings("Answer.", split.content);
}

test "hy3 think: trailing suffixed close spam trimmed from content" {
    const out = "r</think:opensource>Answer.</think:opensource></think:opensource>";
    const split = splitThinkBlock(out, true, true);
    try testing.expectEqualStrings("Answer.", split.content);
}

test "hy3 think: dangling re-opened suffixed opener never leaks" {
    const out = "r</think:opensource>Answer.\n<think:opensource>\nnew thought";
    const split = splitThinkBlock(out, true, true);
    try testing.expectEqualStrings("Answer.", split.content);
    try testing.expect(std.mem.indexOf(u8, split.content, "<think") == null);
}

test "splitMuseChannels: to=self reasoning + to=user content, headers stripped" {
    // The exact shape muse emits after the prompt's `<|start|>assistant`.
    const text = " to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>The answer is 4.";
    const split = splitThinkBlock(text, true, false);
    try testing.expectEqualStrings("Let me think.", split.reasoning_content.?);
    try testing.expectEqualStrings("The answer is 4.", split.content);

    // Direct answer: no reasoning segment at all.
    const direct = splitThinkBlock(" to=user<|message|>Hi there.", true, false);
    try testing.expect(direct.reasoning_content == null);
    try testing.expectEqualStrings("Hi there.", direct.content);

    // Length-truncated mid-thought: reasoning so far, never content.
    const cut = splitThinkBlock(" to=self<|message|>Half a thou", true, false);
    try testing.expectEqualStrings("Half a thou", cut.reasoning_content.?);
    try testing.expectEqualStrings("", cut.content);

    // A trailing partial header after <|eom|> is dropped, not content.
    const partial = splitThinkBlock(" to=self<|message|>R done.<|eom|><|start|>assistant to=us", true, false);
    try testing.expectEqualStrings("R done.", partial.reasoning_content.?);
    try testing.expectEqualStrings("", partial.content);

    // Non-muse text (no <|message|> marker) is never claimed.
    const plain = splitThinkBlock("just prose with to=user in it", true, false);
    try testing.expect(plain.reasoning_content == null);
    try testing.expectEqualStrings("just prose with to=user in it", plain.content);
}

test "splitMuseChannels: tool segment markup never rides out as content (wrapper cut)" {
    const text = " to=self<|message|>Need the tool.<|eom|><|start|>assistant to=weather.get<|message|><atem:function_calls>\n<atem:invoke name=\"weather.get\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    // Display split: the ATEM markup is CUT from content.
    const split = splitThinkBlock(text, true, false);
    try testing.expectEqualStrings("Need the tool.", split.reasoning_content.?);
    try testing.expectEqualStrings("", split.content);
    // KeepingMarkup split: the markup survives for the tool parser.
    const keeping = splitThinkBlockKeepingMarkup(text, true, false, null);
    try testing.expect(std.mem.indexOf(u8, keeping.content, "<atem:invoke") != null);
}

test "streaming content agrees with the non-streaming split on leading whitespace" {
    // LFM2.5 class: the template opens <think> unconditionally, so the first
    // generated token is the newline pair after the closer. The non-streaming
    // split drops it; the stream must reach the same bytes.
    const out = "\n\nOne, two, three.";
    const expected = splitThinkBlock(out, true, false).content;
    try testing.expectEqualStrings("One, two, three.", expected);

    const tokens = [_][]const u8{ "\n\n", "One", ", two", ", three." };
    var streamed: std.ArrayList(u8) = .empty;
    defer streamed.deinit(testing.allocator);
    var content_started = false;
    for (tokens) |tt| {
        const emit = streamContentLead(tt, content_started);
        if (emit.len == 0) continue;
        content_started = true;
        try streamed.appendSlice(testing.allocator, emit);
    }
    try testing.expectEqualStrings(expected, streamed.items);
}
test "answerStopIndex: a stop after trailing whitespace in the answer still cuts" {
    const t = std.testing;
    const text = "</think>\n\nHi \n\nmore";
    try t.expectEqual(@as(?usize, std.mem.indexOf(u8, text, "Hi ").? + 3), answerStopIndex(text, 0, "\n\n", true, true, null));
    const hard_break = "</think>\n\nline  \nnext";
    try t.expectEqual(@as(?usize, std.mem.indexOf(u8, hard_break, "  \n").? + 2), answerStopIndex(hard_break, 0, "\n", true, true, null));
    // Whitespace leading the answer is never delivered, so it never matches.
    try t.expectEqual(@as(?usize, null), answerStopIndex("</think>\n\nHi", 0, "\n\n", true, true, null));
}

test "splitThinkBlock: a Gemma <channel|> inside a tool argument does not close the thought" {
    const text = "Reasoning.\n</think>\n\n<tool_call>\n<function=Edit>\n<parameter=old_string>\nif (std.mem.indexOf(u8, text, \"<channel|>\")) |end| {\n</parameter>\n</function>\n</tool_call>";
    const split = splitThinkBlockKeepingMarkup(text, true, true, null);
    try testing.expectEqualStrings("Reasoning.", split.reasoning_content.?);
    try testing.expect(std.mem.startsWith(u8, split.content, "<tool_call>\n<function=Edit>"));
}

test "splitThinkBlock: thinking=false mid-prose closer is literal content" {
    const text = "Page 7: models close reasoning with </think> before answering.";
    const split = splitThinkBlockKeepingMarkup(text, false, false, null);
    try testing.expect(split.reasoning_content == null);
    try testing.expectEqualStrings(text, split.content);
}

test "splitThinkBlockFor: dialect scoping blocks foreign splitters and thinking=false protects prose tags" {
    // Foreign Harmony/Gemma/Inkling/Muse markers stay verbatim content on a bare_think model.
    const harmony_prose = "Page 18: GPT-OSS uses <|end|><|start|>assistant<|channel|>final<|message|>hello";
    for ([_]bool{ false, true }) |thinking| {
        const s = splitThinkBlockKeepingMarkup(harmony_prose, thinking, false, .bare_think);
        try testing.expect(s.reasoning_content == null);
        try testing.expectEqualStrings(harmony_prose, s.content);
    }
    const gemma_prose = "Gemma uses <|channel>thought\nplan<channel|>answer.";
    for ([_]bool{ false, true }) |thinking| {
        const s = splitThinkBlockKeepingMarkup(gemma_prose, thinking, false, .bare_think);
        try testing.expect(s.reasoning_content == null);
        try testing.expectEqualStrings(gemma_prose, s.content);
    }
    const inkling_prose = "Inkling uses <|content_thinking|>r<|end_message|><|content_text|>a<|end_message|>";
    try testing.expectEqualStrings(inkling_prose, splitThinkBlockKeepingMarkup(inkling_prose, false, false, .bare_think).content);

    // thinking=false with no template opener preserves mid-prose <think> and </think> verbatim.
    const open_prose = "Page 2: models emit <think> to start reasoning.";
    const s_open = splitThinkBlockKeepingMarkup(open_prose, false, false, .bare_think);
    try testing.expect(s_open.reasoning_content == null);
    try testing.expectEqualStrings(open_prose, s_open.content);

    // A genuine pos-0 opener (closed or unclosed) still splits even when thinking=false.
    const leading = splitThinkBlockKeepingMarkup("<think>thought</think>answer", false, false, .bare_think);
    try testing.expectEqualStrings("thought", leading.reasoning_content.?);
    try testing.expectEqualStrings("answer", leading.content);
    const leading_open = splitThinkBlockKeepingMarkup("<think>partial thought", false, false, .bare_think);
    try testing.expectEqualStrings("partial thought", leading_open.reasoning_content.?);
    try testing.expectEqualStrings("", leading_open.content);

    // Gemma 4 keeps channel splitting on thinking=false (unclosed, closed, trailing re-open).
    const g_unclosed = splitThinkBlockKeepingMarkup("<|channel>thought\npartial", false, false, .gemma);
    try testing.expectEqualStrings("partial", g_unclosed.reasoning_content.?);
    try testing.expectEqualStrings("", g_unclosed.content);
    const g_tail = splitThinkBlockKeepingMarkup("Here.\n<|channel>thought\nwait", false, false, .gemma);
    try testing.expectEqualStrings("Here.", g_tail.content);
    try testing.expectEqualStrings("wait", g_tail.reasoning_content.?);

    // normalizeEmbeddedThinkBlocks skips bare_think (only Gemma re-opens channels mid-answer),
    // and splitThinkBlockKeepingMarkup keeps post-close bare_think content verbatim.
    const norm = try normalizeEmbeddedThinkBlocks(testing.allocator, gemma_prose, .bare_think);
    defer if (norm) |n| testing.allocator.free(n);
    try testing.expect(norm == null);
    const bare_reopen = "plan</think>Use <think> and </think>";
    try testing.expect(try normalizeEmbeddedThinkBlocks(testing.allocator, bare_reopen, .bare_think) == null);
    const bare_split = splitThinkBlockKeepingMarkup(bare_reopen, true, true, .bare_think);
    try testing.expectEqualStrings("plan", bare_split.reasoning_content.?);
    try testing.expectEqualStrings("Use <think> and </think>", bare_split.content);
}

test "normalizeEmbeddedThinkBlocks strips interior <|channel>thought re-opened inside reasoning" {
    const a = testing.allocator;
    {
        const raw = "<|channel>thought\nFirst step.\n<|channel>thought\nSecond step.<channel|>The answer is 42.";
        const norm = (try normalizeEmbeddedThinkBlocks(a, raw, null)) orelse return error.ExpectedNormalization;
        defer a.free(norm);
        const split = splitThinkBlock(norm, true, false);
        try testing.expectEqualStrings("The answer is 42.", split.content);
        try testing.expect(std.mem.indexOf(u8, split.reasoning_content.?, "<|channel>thought") == null);
        try testing.expectEqualStrings("First step.\nSecond step.", split.reasoning_content.?);
    }
    {
        const raw = "I'll start.\n<|channel>thought\nNeed context.\n<|channel>thought\nCheck directory.";
        const norm = (try normalizeEmbeddedThinkBlocks(a, raw, null)) orelse return error.ExpectedNormalization;
        defer a.free(norm);
        const split = splitThinkBlock(norm, true, false);
        try testing.expectEqualStrings("I'll start.", split.content);
        try testing.expect(std.mem.indexOf(u8, split.reasoning_content.?, "<|channel>thought") == null);
        try testing.expectEqualStrings("Need context.\nCheck directory.", split.reasoning_content.?);
    }
}

test "streamTailContent preserves mid-stream leading whitespace only when nothing preceded content" {
    // Mid-stream held prose keeps its leading space or newline.
    const spaced = " <function=search> starts a call.";
    try testing.expectEqualStrings(spaced, streamTailContent(spaced, splitThinkBlock(spaced, true, false), true));
    // Start of turn still trims leading whitespace to match non-stream splitThinkBlock.
    try testing.expectEqualStrings("<function=search> starts a call.", streamTailContent(spaced, splitThinkBlock(spaced, true, false), false));

    const nl = "\n<function=search> y";
    try testing.expectEqualStrings(nl, streamTailContent(nl, splitThinkBlock(nl, true, false), true));

    // Leading think block or channel opener is never restored as whitespace.
    const after_think = "<think>plan</think>\nanswer";
    try testing.expectEqualStrings("answer", streamTailContent(after_think, splitThinkBlock(after_think, true, false), true));
    const after_chan = " <|channel>\nanswer";
    try testing.expectEqualStrings("answer", streamTailContent(after_chan, splitThinkBlock(after_chan, true, false), true));

    // Empty content (e.g. scrubbed markup) never flushes dangling leading whitespace.
    const scrubbed = " <function=Write></function>";
    try testing.expectEqualStrings("", streamTailContent(scrubbed, splitThinkBlock(scrubbed, true, false), true));
}

test "splitThinkBlock: Mistral [THINK]...[/THINK] closed, unclosed, and implicit close before [TOOL_CALLS]" {
    {
        const s = splitThinkBlock("[THINK]Step 1.[/THINK]Answer.", true, false);
        try testing.expectEqualStrings("Step 1.", s.reasoning_content.?);
        try testing.expectEqualStrings("Answer.", s.content);
    }
    {
        const s = splitThinkBlock("[THINK]Still thinking...", true, false);
        try testing.expectEqualStrings("Still thinking...", s.reasoning_content.?);
        try testing.expectEqualStrings("", s.content);
    }
    {
        const s = splitThinkBlockKeepingMarkup("[THINK]Need a tool.[TOOL_CALLS]fn[ARGS]{\"a\":1}", true, false, null);
        try testing.expectEqualStrings("Need a tool.", s.reasoning_content.?);
        try testing.expectEqualStrings("[TOOL_CALLS]fn[ARGS]{\"a\":1}", s.content);
    }
}
