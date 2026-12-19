//! Think-tag scanning: openers, closers, partial tags, trailing closers, `ThinkSplit`, and the
//! prompt-tail classes (K2 openers, `noThinkTailSuffix`).

const std = @import("std");
const testing = std.testing;

const BARE_THINK_OPENER = @import("muse.zig").BARE_THINK_OPENER;
const INKLING_THINKING_TAG = @import("inkling.zig").INKLING_THINKING_TAG;
const splitThinkBlock = @import("split.zig").splitThinkBlock;
const nextThinkOpen = @import("split.zig").nextThinkOpen;
const cannotOpenThink = @import("split.zig").cannotOpenThink;
const endsWithPartialThinkOpenAt = @import("stream_gate.zig").endsWithPartialThinkOpenAt;
const harmonyThinkOpenerAt = @import("harmony.zig").harmonyThinkOpenerAt;
const stripHarmonySegmentHeader = @import("harmony.zig").stripHarmonySegmentHeader;
const museThinkOpenerAt = @import("muse.zig").museThinkOpenerAt;
const HARMONY_END_TAG = @import("harmony.zig").HARMONY_END_TAG;
const HARMONY_RETURN_TAG = @import("harmony.zig").HARMONY_RETURN_TAG;
const MUSE_EOM_TAG = @import("muse.zig").MUSE_EOM_TAG;
const isMuseTemplate = @import("muse.zig").isMuseTemplate;
const INKLING_MODEL_TAG = @import("inkling.zig").INKLING_MODEL_TAG;
const INKLING_TEXT_TAG = @import("inkling.zig").INKLING_TEXT_TAG;
const INKLING_END_TAG = @import("inkling.zig").INKLING_END_TAG;

pub const Dialect = @import("../../../sdk/grammar/protocol.zig").Kind;

/// True when `dialect` is the `<think>` / `<think:S>` / `<ctrl1>` / `[THINK]` bare-think family.
pub fn isBareThinkDialect(dialect: ?Dialect) bool {
    return dialect == .bare_think or dialect == .suffixed_think;
}

/// Active reasoning dialect inferred from a model's chat template (empty template -> null, any dialect).
pub fn dialectForTemplate(template: []const u8) ?Dialect {
    if (template.len == 0) return null;
    if (std.mem.indexOf(u8, template, INKLING_THINKING_TAG) != null) return .inkling;
    if (std.mem.indexOf(u8, template, "<|channel|>") != null) return .harmony;
    if (std.mem.indexOf(u8, template, "<|eom|>") != null) return .muse;
    if (std.mem.indexOf(u8, template, "<|channel>") != null) return .gemma;
    return .bare_think;
}

pub const CTRL_THINK_OPEN = "<ctrl1>";
pub const CTRL_THINK_CLOSE = "<ctrl2>";
pub const CTRL_TOOL_OPEN = "<ctrl3>";
pub const CTRL_TOOL_CLOSE = "<ctrl4>";
pub const CTRL_TURN_END = "<ctrl100>";

pub const MISTRAL_THINK_OPEN = "[THINK]";
pub const MISTRAL_THINK_CLOSE = "[/THINK]";
pub const MISTRAL_TOOL_OPEN = "[TOOL_CALLS]";
pub const MISTRAL_ARGS_SEP = "[ARGS]";

/// The FIRST unclosed think/thought opener: the earliest `<|channel>thought`,
/// `<think>`, or `<ctrl1>` in `text` with no matching close tag anywhere after it.
/// Gemma 4 opens a NEW thought channel at the very end of a prose turn (its
/// channel-thought tail behavior) — and sometimes SEVERAL in a row, none of
/// them closed (seen live from the 26B GGUF via pi). Everything from the
/// first such opener onward is dangling thought; cutting at the LAST opener
/// instead leaks the earlier raw tags into visible content. A pos-0 opener is
/// reported too: callers (the split arms / stripTrailingThinkOpen) strip
/// their leading CLOSED block first, so an unclosed opener at the start of the
/// remainder is a genuine dangling re-open (`…<channel|>\n<|channel>thought\n`,
/// live) — excluding it leaked the bare opener into content.
const TrailingThinkOpen = struct { pos: usize, after: usize };
pub fn lastUnclosedThinkOpen(text: []const u8, dialect: ?Dialect) ?TrailingThinkOpen {
    var from: usize = 0;
    while (nextThinkOpen(text, from, dialect)) |o| {
        const close: ?TagAt = switch (o.style) {
            .think => indexOfThinkCloseTag(text, o.after),
            .channel => if (std.mem.indexOfPos(u8, text, o.after, "<channel|>")) |p|
                TagAt{ .pos = p, .len = "<channel|>".len }
            else
                null,
            .ctrl => if (std.mem.indexOfPos(u8, text, o.after, CTRL_THINK_CLOSE)) |p|
                TagAt{ .pos = p, .len = CTRL_THINK_CLOSE.len }
            else
                null,
            .mistral => blk: {
                var k = o.after;
                while (std.mem.indexOfPos(u8, text, k, MISTRAL_THINK_CLOSE)) |p| {
                    if (!thinkCloseIsToolCallPayload(text, p)) break :blk TagAt{ .pos = p, .len = MISTRAL_THINK_CLOSE.len };
                    k = p + MISTRAL_THINK_CLOSE.len;
                }
                break :blk null;
            },
        };
        if (close) |c| {
            // This block IS closed — keep scanning past its close.
            from = c.pos + c.len;
            continue;
        }
        return .{ .pos = o.pos, .after = o.after };
    }
    return null;
}

// ── Suffixed think/tool tag matching (Hy3 / Hunyuan 3) ──
//
// Hy3 templates suffix every control tag with a release marker:
// `<think:opensource>`, `</think:opensource>`, `<tool_call:opensource>`, …
// (HYTK in chat_template.jinja; future releases may carry a different
// suffix). The helpers below match `BASE>` or `BASE:[A-Za-z0-9_-]+>` so the
// shared think machinery handles both the canonical and suffixed families
// without hardcoding any specific suffix.

pub const TagAt = struct { pos: usize, len: usize };

fn tagSuffixChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9') or c == '_' or c == '-';
}

/// Length of a complete tag at the START of `text` whose base is `base`
/// (e.g. base "<think" matches "<think>" and "<think:opensource>").
pub fn suffixedTagLenAt(text: []const u8, comptime base: []const u8) ?usize {
    if (!std.mem.startsWith(u8, text, base)) return null;
    var i: usize = base.len;
    if (i < text.len and text[i] == '>') return i + 1;
    if (i >= text.len or text[i] != ':') return null;
    i += 1;
    const suffix_start = i;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '>') return if (i > suffix_start) i + 1 else null;
        if (!tagSuffixChar(c)) return null;
    }
    return null;
}

/// True when `text` could still GROW into a `base`-tag with more streamed
/// bytes (strict prefix: "<th", "<think", "<think:", "<think:opensou").
pub fn isPartialSuffixedTag(text: []const u8, comptime base: []const u8) bool {
    if (text.len == 0) return false;
    if (text.len <= base.len) return std.mem.startsWith(u8, base, text);
    if (!std.mem.startsWith(u8, text, base)) return false;
    if (text[base.len] != ':') return false;
    for (text[base.len + 1 ..]) |c| {
        if (!tagSuffixChar(c)) return false;
    }
    return true;
}

pub fn thinkOpenTagLenAt(text: []const u8) ?usize {
    if (suffixedTagLenAt(text, "<think")) |l| return l;
    if (std.mem.startsWith(u8, text, CTRL_THINK_OPEN)) return CTRL_THINK_OPEN.len;
    if (std.mem.startsWith(u8, text, MISTRAL_THINK_OPEN)) return MISTRAL_THINK_OPEN.len;
    return null;
}

pub fn thinkCloseTagLenAt(text: []const u8) ?usize {
    if (suffixedTagLenAt(text, "</think")) |l| return l;
    if (std.mem.startsWith(u8, text, CTRL_THINK_CLOSE)) return CTRL_THINK_CLOSE.len;
    if (std.mem.startsWith(u8, text, MISTRAL_THINK_CLOSE)) return MISTRAL_THINK_CLOSE.len;
    return null;
}

pub fn indexOfThinkOpenTag(text: []const u8, from: usize) ?TagAt {
    var best: ?TagAt = null;
    var i = from;
    while (std.mem.indexOfPos(u8, text, i, "<think")) |p| {
        if (suffixedTagLenAt(text[p..], "<think")) |l| {
            best = .{ .pos = p, .len = l };
            break;
        }
        i = p + "<think".len;
    }
    if (std.mem.indexOfPos(u8, text, from, CTRL_THINK_OPEN)) |p| {
        if (best == null or p < best.?.pos) best = .{ .pos = p, .len = CTRL_THINK_OPEN.len };
    }
    if (std.mem.indexOfPos(u8, text, from, MISTRAL_THINK_OPEN)) |p| {
        if (best == null or p < best.?.pos) best = .{ .pos = p, .len = MISTRAL_THINK_OPEN.len };
    }
    return best;
}

pub fn indexOfThinkCloseTag(text: []const u8, from: usize) ?TagAt {
    var best: ?TagAt = null;
    var i = from;
    while (std.mem.indexOfPos(u8, text, i, "</think")) |p| {
        if (suffixedTagLenAt(text[p..], "</think")) |l| {
            if (!thinkCloseIsToolCallPayload(text, p)) {
                best = .{ .pos = p, .len = l };
                break;
            }
        }
        i = p + "</think".len;
    }
    var j = from;
    while (std.mem.indexOfPos(u8, text, j, CTRL_THINK_CLOSE)) |p| {
        if (best != null and p >= best.?.pos) break;
        if (!thinkCloseIsToolCallPayload(text, p)) {
            best = .{ .pos = p, .len = CTRL_THINK_CLOSE.len };
            break;
        }
        j = p + CTRL_THINK_CLOSE.len;
    }
    var k = from;
    while (std.mem.indexOfPos(u8, text, k, MISTRAL_THINK_CLOSE)) |p| {
        if (best != null and p >= best.?.pos) break;
        if (!thinkCloseIsToolCallPayload(text, p)) {
            best = .{ .pos = p, .len = MISTRAL_THINK_CLOSE.len };
            break;
        }
        k = p + MISTRAL_THINK_CLOSE.len;
    }
    return best;
}

pub fn indexOfChannelCloseTag(text: []const u8, from: usize) ?usize {
    var i = from;
    while (std.mem.indexOfPos(u8, text, i, "<channel|>")) |p| {
        if (!thinkCloseIsToolCallPayload(text, p)) return p;
        i = p + "<channel|>".len;
    }
    return null;
}

/// Whether a `</think>` at `pos` is an ARGUMENT VALUE rather than a block close.
///
/// The think split runs before tool parse, and this is the shared close-tag
/// scan every surface uses — so a model writing about its own prompt format
/// (`<arg_value>…closes a thought with </think>…</arg_value>`) had the split cut
/// straight through the call, losing it entirely and leaking the fragments.
/// Agent traffic writes files about prompts.
///
/// Payload ⟺ the nearest tool opener before `pos` is still OPEN there (no
/// `</tool_call` between it and `pos`) AND the block does close afterwards.
/// Both halves are load-bearing:
///   • without the first, a call the model emitted and CLOSED inside its
///     thought would make the real `</think>` after it look like payload;
///   • without the second, an unclosed opener inside a thought (the leaked-
///     markup case, which `trimLeakedToolMarkup` handles downstream) would
///     swallow the answer that follows the close.
fn thinkCloseIsToolCallPayload(text: []const u8, pos: usize) bool {
    // `streamThinkGate2` calls the close scan once per TOKEN on a growing
    // buffer, so the common case — text with no tool markup at all — must cost
    // cheap substring checks, not a walk per opener spelling.
    if (std.mem.indexOf(u8, text[0..pos], "tool_call") != null) {
        var open: ?usize = null;
        for ([_][]const u8{ "<tool_call", "<|tool_call" }) |m| {
            var i: usize = 0;
            while (std.mem.indexOfPos(u8, text, i, m)) |p| {
                if (p >= pos) break;
                if (open == null or p > open.?) open = p;
                i = p + 1;
            }
        }
        if (open) |o| {
            if (std.mem.indexOfPos(u8, text, o, "</tool_call")) |c| {
                if (c >= pos) return true;
            }
        }
    }
    if (std.mem.lastIndexOf(u8, text[0..pos], CTRL_TOOL_OPEN)) |o| {
        if (std.mem.indexOfPos(u8, text, o + CTRL_TOOL_OPEN.len, CTRL_TOOL_CLOSE)) |c| {
            if (c >= pos) return true;
        }
    }
    if (std.mem.indexOf(u8, text[0..pos], MISTRAL_TOOL_OPEN) != null) {
        var i: usize = 0;
        while (std.mem.indexOfPos(u8, text[0..pos], i, MISTRAL_TOOL_OPEN)) |o| {
            const body = o + MISTRAL_TOOL_OPEN.len;
            const limit = std.mem.indexOfPos(u8, text[0..pos], body, MISTRAL_TOOL_OPEN) orelse pos;
            if (std.mem.indexOfScalarPos(u8, text[0..limit], body, '{')) |b| {
                const header = text[body..b];
                if (header.len <= 144 and std.mem.indexOfScalar(u8, header, '\n') == null) {
                    if (@import("../tools/json_infer.zig").balancedJsonObject(text[b..])) |obj| {
                        if (b + obj.len > pos) return true;
                        i = b + obj.len;
                        continue;
                    }
                }
            }
            i = body;
        }
    }
    return false;
}

/// Length of the trailing bytes of `buf` that could still GROW into a think
/// close tag with more streamed bytes — `</think>`, the Hy3-suffixed
/// `</think:opensource>`, Gemma's `<channel|>`, or `<ctrl2>`. Streaming
/// reasoning flushes must hold this suffix back: flushing half a close tag
/// splits it across the flush boundary, so the retained remainder never
/// matches and the stream stays "inside thinking" forever (tag bytes leak
/// into reasoning_content). 0 = safe to flush everything.
pub fn partialThinkCloseSuffixLen(buf: []const u8, dialect: ?Dialect) usize {
    const allow_think = dialect == null or isBareThinkDialect(dialect);
    const allow_gemma = dialect == null or dialect == .gemma;
    if (allow_gemma) {
        var end = buf.len;
        while (end > 0 and buf[end - 1] == '\n') end -= 1;
        if (std.mem.endsWith(u8, buf[0..end], "<|channel>thought")) {
            return buf.len - (end - "<|channel>thought".len);
        }
    }
    // Any real close or partial opener tag is well under 32 bytes; a longer '<'-run is prose.
    const window_start = if (buf.len > 32) buf.len - 32 else 0;
    var i = buf.len;
    while (i > window_start) {
        i -= 1;
        const c = buf[i];
        if (c == '<') {
            const tail = buf[i..];
            if (allow_think and isPartialSuffixedTag(tail, "</think")) return tail.len;
            if (allow_gemma and tail.len < "<channel|>".len and std.mem.startsWith(u8, "<channel|>", tail)) return tail.len;
            if (allow_gemma and tail.len < "<|channel>thought".len and std.mem.startsWith(u8, "<|channel>thought", tail)) return tail.len;
            if (allow_think and tail.len < CTRL_THINK_CLOSE.len and std.mem.startsWith(u8, CTRL_THINK_CLOSE, tail)) return tail.len;
        } else if (allow_think and c == '[') {
            const tail = buf[i..];
            if (tail.len < MISTRAL_THINK_CLOSE.len and std.mem.startsWith(u8, MISTRAL_THINK_CLOSE, tail)) return tail.len;
        }
    }
    return 0;
}

/// Safe prefix length of a streamed think buffer to emit now: holds back
/// partial close tags, partial or newline-trailing `<|channel>thought`, and
/// any split UTF-8 codepoint at the cut.
pub fn thinkFlushSafeLen(buf: []const u8, dialect: ?Dialect) usize {
    var safe_len = buf.len - partialThinkCloseSuffixLen(buf, dialect);
    while (safe_len > 0 and safe_len < buf.len and (buf[safe_len] & 0xC0) == 0x80) safe_len -= 1;
    return safe_len;
}

/// Next reasoning segment in `buf` starting at `cursor.*`, skipping any
/// interior `<|channel>thought` re-openers and their trailing newlines.
pub fn nextCleanReasoningChunk(buf: []const u8, cursor: *usize, dialect: ?Dialect) ?[]const u8 {
    if (dialect != null and dialect != .gemma) {
        if (cursor.* >= buf.len) return null;
        const chunk = buf[cursor.*..];
        cursor.* = buf.len;
        return chunk;
    }
    while (cursor.* < buf.len) {
        if (std.mem.startsWith(u8, buf[cursor.*..], "<|channel>thought")) {
            var k = cursor.* + "<|channel>thought".len;
            while (k < buf.len and buf[k] == '\n') k += 1;
            cursor.* = k;
            continue;
        }
        const next = std.mem.indexOfPos(u8, buf, cursor.*, "<|channel>thought") orelse buf.len;
        const chunk = buf[cursor.*..next];
        var after = next;
        if (after < buf.len) {
            after += "<|channel>thought".len;
            while (after < buf.len and buf[after] == '\n') after += 1;
        }
        cursor.* = after;
        if (chunk.len > 0) return chunk;
    }
    return null;
}

pub const CloseContentAfter = union(enum) {
    content: []const u8,
    arm_channel,
    reopen_thought: []const u8,
};

/// Classify trimmed post-close text: strips Gemma's `<|channel>` content tag,
/// holds a bare `<|channel>` to arm a potential thought re-open, or re-latches
/// `<|channel>thought` directly into reasoning instead of leaking "thought".
pub fn classifyCloseChannelAfter(trimmed_after: []const u8, dialect: ?Dialect) CloseContentAfter {
    if (dialect != null and dialect != .gemma) return .{ .content = trimmed_after };
    if (std.mem.startsWith(u8, trimmed_after, "<|channel>thought")) {
        return .{ .reopen_thought = trimmed_after };
    }
    if (std.mem.eql(u8, trimmed_after, "<|channel>")) return .arm_channel;
    if (std.mem.startsWith(u8, trimmed_after, "<|channel>\n")) {
        return .{ .content = trimmed_after[11..] };
    }
    if (std.mem.startsWith(u8, trimmed_after, "<|channel>")) {
        return .{ .content = trimmed_after[10..] };
    }
    return .{ .content = trimmed_after };
}

pub fn consumePrefix(buf: *std.ArrayList(u8), n: usize) void {
    const rem = buf.items.len - n;
    if (rem > 0) std.mem.copyForwards(u8, buf.items[0..rem], buf.items[n..]);
    buf.shrinkRetainingCapacity(rem);
}

/// Strip an unconsumed leading think opener (plus trailing newlines) before
/// flushing residual think_buf at EOS.
pub fn stripLeadingThinkOpenerForEos(buf: []const u8, dialect: ?Dialect) []const u8 {
    var skip: usize = 0;
    if ((dialect == null or isBareThinkDialect(dialect)) and thinkOpenTagLenAt(buf) != null) {
        skip = thinkOpenTagLenAt(buf).?;
    } else if ((dialect == null or dialect == .inkling) and std.mem.startsWith(u8, buf, INKLING_THINKING_TAG)) {
        skip = INKLING_THINKING_TAG.len;
    } else if ((dialect == null or dialect == .gemma) and std.mem.startsWith(u8, buf, "<|channel>thought")) {
        skip = "<|channel>thought".len;
    } else return buf;
    while (skip < buf.len and buf[skip] == '\n') skip += 1;
    return buf[skip..];
}

pub const PlainOpenerStep = enum { waiting, stripped };

/// Consume a leading think/channel opener from `think_buf` (once enough bytes
/// have arrived to resolve it), updating close tag and `saw_think_open`.
pub fn stripLeadingThinkOpenerStep(
    think_buf: *std.ArrayList(u8),
    think_close_tag: *[]const u8,
    saw_think_open: *bool,
    dialect: ?Dialect,
) PlainOpenerStep {
    if (think_buf.items.len < 7 and !cannotOpenThink(think_buf.items)) return .waiting;
    const allow_think = dialect == null or isBareThinkDialect(dialect);
    const allow_inkling = dialect == null or dialect == .inkling;
    const allow_harmony = dialect == null or dialect == .harmony;
    const allow_muse = dialect == null or dialect == .muse;
    const allow_gemma = dialect == null or dialect == .gemma;
    var skip: usize = 0;
    if (allow_think and thinkOpenTagLenAt(think_buf.items) != null) {
        saw_think_open.* = true;
        skip = thinkOpenTagLenAt(think_buf.items).?;
    } else if (allow_inkling and std.mem.startsWith(u8, think_buf.items, INKLING_THINKING_TAG)) {
        saw_think_open.* = true;
        think_close_tag.* = INKLING_END_TAG;
        skip = INKLING_THINKING_TAG.len;
    } else if (allow_harmony and harmonyThinkOpenerAt(think_buf.items) == .analysis) {
        saw_think_open.* = true;
        think_close_tag.* = HARMONY_END_TAG;
        skip = switch (harmonyThinkOpenerAt(think_buf.items)) {
            .analysis => |hl| hl,
            else => unreachable,
        };
    } else if (allow_harmony and harmonyThinkOpenerAt(think_buf.items) == .growing) {
        return .waiting;
    } else if (allow_muse and museThinkOpenerAt(think_buf.items) == .self_opened) {
        saw_think_open.* = true;
        think_close_tag.* = MUSE_EOM_TAG;
        skip = switch (museThinkOpenerAt(think_buf.items)) {
            .self_opened => |hl| hl,
            else => unreachable,
        };
    } else if (allow_muse and museThinkOpenerAt(think_buf.items) == .growing) {
        return .waiting;
    } else if (allow_gemma and think_buf.items.len >= 17 and std.mem.startsWith(u8, think_buf.items, "<|channel>thought")) {
        saw_think_open.* = true;
        think_close_tag.* = "<channel|>";
        skip = "<|channel>thought".len;
    } else if (allow_gemma and think_buf.items.len < 17 and std.mem.startsWith(u8, "<|channel>thought", think_buf.items)) {
        return .waiting;
    } else if (think_buf.items.len < 32 and endsWithPartialThinkOpenAt(think_buf.items, std.mem.lastIndexOfScalar(u8, think_buf.items, '<'), dialect)) {
        return .waiting;
    } else {
        // Prompt template opened the block; close tag detection handles the end.
        return .stripped;
    }
    while (skip < think_buf.items.len and think_buf.items[skip] == '\n') skip += 1;
    consumePrefix(think_buf, skip);
    return .stripped;
}

pub const PlainCloseMatch = struct { pos: usize, len: usize, is_channel: bool };

/// Locate the earliest active think/channel close marker inside `buf`.
pub fn findPlainThinkClose(buf: []const u8, think_close_tag: []const u8, dialect: ?Dialect) ?PlainCloseMatch {
    if ((dialect == null or dialect == .harmony) and std.mem.eql(u8, think_close_tag, HARMONY_END_TAG)) {
        if (std.mem.indexOf(u8, buf, HARMONY_END_TAG)) |q|
            return .{ .pos = q, .len = HARMONY_END_TAG.len, .is_channel = false };
        if (std.mem.indexOf(u8, buf, HARMONY_RETURN_TAG)) |q|
            return .{ .pos = q, .len = HARMONY_RETURN_TAG.len, .is_channel = false };
    }
    if (dialect == null or dialect == .muse) {
        switch (museThinkOpenerAt(buf)) {
            .direct => |hl| return .{ .pos = 0, .len = hl, .is_channel = false },
            else => {},
        }
        if (std.mem.eql(u8, think_close_tag, MUSE_EOM_TAG)) {
            if (std.mem.indexOf(u8, buf, MUSE_EOM_TAG)) |p|
                return .{ .pos = p, .len = MUSE_EOM_TAG.len, .is_channel = false };
        }
    }
    if (dialect == null or dialect == .inkling) {
        if (std.mem.startsWith(u8, buf, INKLING_TEXT_TAG)) {
            return .{ .pos = 0, .len = INKLING_TEXT_TAG.len, .is_channel = false };
        }
        if (std.mem.eql(u8, think_close_tag, INKLING_END_TAG)) {
            if (std.mem.indexOf(u8, buf, INKLING_END_TAG)) |p|
                return .{ .pos = p, .len = INKLING_END_TAG.len, .is_channel = false };
        }
    }
    const tp = if (dialect == null or isBareThinkDialect(dialect)) indexOfThinkCloseTag(buf, 0) else null;
    const cp = if (dialect == null or dialect == .gemma) std.mem.indexOf(u8, buf, "<channel|>") else null;
    if (tp == null and cp == null) return null;
    if (tp == null) return .{ .pos = cp.?, .len = "<channel|>".len, .is_channel = true };
    if (cp == null) return .{ .pos = tp.?.pos, .len = tp.?.len, .is_channel = false };
    if (tp.?.pos <= cp.?) return .{ .pos = tp.?.pos, .len = tp.?.len, .is_channel = false };
    return .{ .pos = cp.?, .len = "<channel|>".len, .is_channel = true };
}

/// Strip Inkling/Harmony segment markers that immediately follow a think close.
pub fn stripPostCloseMarkers(raw: []const u8, dialect: ?Dialect) []const u8 {
    var s = raw;
    if (dialect == null or dialect == .inkling) {
        if (std.mem.startsWith(u8, s, INKLING_MODEL_TAG)) s = s[INKLING_MODEL_TAG.len..];
        if (std.mem.startsWith(u8, s, INKLING_TEXT_TAG)) s = s[INKLING_TEXT_TAG.len..];
    }
    if (dialect == null or dialect == .harmony) {
        s = stripHarmonySegmentHeader(s);
    }
    if (dialect == null or dialect == .inkling) {
        if (std.mem.indexOf(u8, s, INKLING_END_TAG)) |em| s = s[0..em];
    }
    return s;
}

/// Tag length when `text` ENDS with a complete think-close tag.
fn endsWithThinkCloseTag(text: []const u8) ?usize {
    if (std.mem.endsWith(u8, text, MISTRAL_THINK_CLOSE)) return MISTRAL_THINK_CLOSE.len;
    if (text.len == 0 or text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkCloseTagLenAt(text[lt..]) orelse return null;
    return if (lt + l == text.len) l else null;
}

/// Tag length when `text` ENDS with a complete think-open tag.
fn endsWithThinkOpenTag(text: []const u8) ?usize {
    if (std.mem.endsWith(u8, text, MISTRAL_THINK_OPEN)) return MISTRAL_THINK_OPEN.len;
    if (text.len == 0 or text[text.len - 1] != '>') return null;
    const lt = std.mem.lastIndexOfScalar(u8, text, '<') orelse return null;
    const l = thinkOpenTagLenAt(text[lt..]) orelse return null;
    return if (lt + l == text.len) l else null;
}

/// Trim trailing think/channel/tool CLOSE markers (and surrounding whitespace)
/// from visible content. A close marker is never valid at the tail of content —
/// but a degenerate model can spam them (live: a Gemma variant emitted 16 bare
/// `<channel|>` after its answer; the leading strip cuts the FIRST close, the
/// trailing-OPEN strip ignores closes, so they leaked). The Gemma tool CLOSE
/// `<tool_call|>` is here too: a degenerate 1-token bare close with no
/// `<|tool_call>` opener leaked as the entire content (live soak,
/// gemma-4-26B). parseToolCalls runs BEFORE this strip and extracts any real
/// call, so any residual `<tool_call|>` reaching here is orphan by construction.
/// Loops so a run of closers is fully removed. Returns a prefix slice (no alloc).
pub fn trimTrailingThinkClosers(content: []const u8, dialect: ?Dialect) []const u8 {
    const allow_gemma = dialect == null or dialect == .gemma;
    const allow_think = dialect == null or isBareThinkDialect(dialect);
    var s = content;
    while (true) {
        const t = std.mem.trimEnd(u8, s, "\n \t\r");
        if (allow_gemma and std.mem.endsWith(u8, t, "<channel|>")) {
            s = t[0 .. t.len - "<channel|>".len];
        } else if (allow_gemma and std.mem.endsWith(u8, t, "<tool_call|>")) {
            s = t[0 .. t.len - "<tool_call|>".len];
        } else if (allow_think and std.mem.endsWith(u8, t, CTRL_TURN_END)) {
            s = t[0 .. t.len - CTRL_TURN_END.len];
        } else if (allow_think and std.mem.endsWith(u8, t, CTRL_TOOL_CLOSE)) {
            s = t[0 .. t.len - CTRL_TOOL_CLOSE.len];
        } else if (allow_think) {
            if (endsWithThinkCloseTag(t)) |l| {
                s = t[0 .. t.len - l];
            } else return t;
        } else {
            return t;
        }
    }
}

/// Truncate a trailing unclosed thought opener (and its dangling thought)
/// out of visible content. Used by the split arms after the leading block has
/// been handled.
pub fn stripTrailingThinkOpen(content: []const u8, dialect: ?Dialect) []const u8 {
    if (lastUnclosedThinkOpen(content, dialect)) |o| {
        return std.mem.trimEnd(u8, content[0..o.pos], "\n ");
    }
    return content;
}

pub const ThinkSplit = struct {
    reasoning_content: ?[]const u8,
    content: []const u8,
};

/// A think block the MODEL opens when the template did not: a bare `<think>` token, `<ctrl1>`,
/// Inkling's `<|content_thinking|>`, or Gemma 4's TWO tokens, the `<|channel>` marker (dropped
/// from visible deltas) then the word `thought`. `channel_armed` = the previous delta was that
/// marker and nothing visible has been emitted. Returns the opener to seed `think_buf` with.
pub fn modelThinkOpener(channel_armed: bool, token_text: []const u8, dialect: ?Dialect) ?[]const u8 {
    if (dialect == null or isBareThinkDialect(dialect)) {
        const trimmed = std.mem.trimEnd(u8, token_text, "\n");
        if (std.mem.eql(u8, trimmed, "<think>")) return "<think>";
        if (std.mem.eql(u8, trimmed, CTRL_THINK_OPEN)) return CTRL_THINK_OPEN;
        if (std.mem.eql(u8, trimmed, MISTRAL_THINK_OPEN)) return MISTRAL_THINK_OPEN;
    }
    if ((dialect == null or dialect == .inkling) and std.mem.eql(u8, token_text, INKLING_THINKING_TAG)) return INKLING_THINKING_TAG;
    if ((dialect == null or dialect == .gemma) and channel_armed and std.mem.eql(u8, token_text, "thought")) return "<|channel>thought";
    return null;
}

/// template opened (Qwen 3.5/3.6 style: `…assistant\n<think>\n`). Callers
/// decode the last few prompt tokens and pass the tail here. A thinking-off
/// render ends with a CLOSED `</think>` block and must not match.
pub fn promptTailOpensThink(tail: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");
    return endsWithThinkOpenTag(trimmed) != null or k2ThinkOpenerAt(trimmed) != null;
}

/// K2-Horizon's three RENDERED think openers (one per effort). The tokenizer
/// decodes them all to `<think>`, so generated text never carries them; only
/// the rendered prompt bytes do, and the closer must spell the same variant.
const k2_think_openers = [_][]const u8{ "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>" };

fn k2ThinkOpenerAt(trimmed_tail: []const u8) ?[]const u8 {
    for (k2_think_openers) |opener| {
        if (std.mem.endsWith(u8, trimmed_tail, opener)) return opener;
    }
    return null;
}

/// Narrow form used by generation-side phase switches. A suffixed reasoning
/// family (for example Hy3's `<think:opensource>`) has a different close token
/// and must not be armed against Qwen's bare `</think>` boundary.
pub fn promptTailOpensBareThink(tail: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, tail, "\n\r\t ");
    return std.mem.endsWith(u8, trimmed, "<think>");
}

/// Which reasoning opener a rendered generation prompt ENDS with (trailing
/// whitespace ignored): a bare `<think>`, a complete suffixed `<think:S>`, or
/// nothing. Generation-side protocol resolution consumes this — the suffix is
/// carried into the close delimiter (`</think:S>`) so a close with a different
/// suffix is never treated as the boundary. The returned suffix borrows the
/// caller's buffer.
pub const ThinkTailClass = union(enum) {
    bare,
    suffixed: []const u8,
    ctrl,
    mistral,
    none,
};

pub fn promptThinkTailClass(tail: []const u8) ThinkTailClass {
    const trimmed_tail = std.mem.trimEnd(u8, tail, "\n\r\t ");
    if (endsWithThinkOpenTag(trimmed_tail)) |l| {
        const tag = trimmed_tail[trimmed_tail.len - l ..];
        if (std.mem.eql(u8, tag, BARE_THINK_OPENER)) return .bare;
        if (std.mem.eql(u8, tag, CTRL_THINK_OPEN)) return .ctrl;
        if (std.mem.eql(u8, tag, MISTRAL_THINK_OPEN)) return .mistral;
        return .{ .suffixed = tag["<think:".len .. tag.len - 1] };
    }
    return .none;
}

/// Suffix that COMMITS the no-think channel in the rendered prompt, or null.
/// Thinking-off on an always-thinking template otherwise means generating the
/// whole reasoning pass and discarding it — the prompt-side commit is what
/// makes thinking-off a real skip.
///   • Muse: the generation prompt ends bare `<|start|>assistant`; spending
///     the header (` to=user<|message|>`, byte-exactly what the template
///     renders for history content turns) makes `to=self` unreachable. Never
///     with tools — a tool call is a `to=<fn>` header.
///   • Inkling: effort 0 is only a hint, so commit `<|message_model|><|content_text|>`. Never
///     with tools — a tool call is a `<|message_model|>NAME` message.
///   • Unconditional think opener (LFM2.5 class): close the block the
///     template opened. Thinking-off Qwen-style renders end CLOSED and never
///     match; no tools gate — tool calls ride outside the think block.
pub fn noThinkTailSuffix(tpl: []const u8, rendered: []const u8, enable_thinking: bool, has_tools: bool) ?[]const u8 {
    if (enable_thinking) return null;
    const tail = contentChannelTail(tpl, rendered, !has_tools);
    return if (tail.len > 0) tail else null;
}

/// What must be appended to a rendered prompt so generation resumes in the
/// assistant's VISIBLE CONTENT channel rather than inside a reasoning block.
///
/// Two callers, one rule, deliberately: thinking-off enforces the content
/// channel so no reasoning pass runs, and a CONTINUATION needs the same thing
/// for a different reason — the partial text is prose the user has already
/// read, so a prompt that lands inside a think block would return the rest of
/// their answer as reasoning. Written twice, the muse and LFM2.5 cases would
/// drift apart the first time a third family joined.
///
/// `allow_channel_commit` is thinking-off's extra gate: with tools present it
/// declines to commit muse's `to=user`, since that would forbid the tool call
/// the model may be about to make. A continuation always passes true — it is
/// resuming prose by construction.
pub fn contentChannelTail(tpl: []const u8, rendered: []const u8, allow_channel_commit: bool) []const u8 {
    if (allow_channel_commit and isMuseTemplate(tpl) and
        std.mem.endsWith(u8, rendered, "<|start|>assistant"))
    {
        return " to=user<|message|>";
    }
    // Inkling: commit the model's text message, byte-exactly as the template renders a history
    // answer. Inkling Small's template ends at `<|message_model|>`, Inkling 2's after the last turn.
    if (allow_channel_commit and std.mem.indexOf(u8, tpl, "Thinking effort level") != null) {
        if (std.mem.endsWith(u8, rendered, INKLING_MODEL_TAG)) return INKLING_TEXT_TAG;
        if (std.mem.endsWith(u8, rendered, INKLING_END_TAG)) return INKLING_MODEL_TAG ++ INKLING_TEXT_TAG;
    }
    const tail = std.mem.trimEnd(u8, rendered[rendered.len -| 64..], "\n\r\t ");
    if (k2ThinkOpenerAt(tail)) |opener| {
        inline for (k2_think_openers) |o| {
            if (std.mem.eql(u8, opener, o)) return "</" ++ o[1..];
        }
    }
    if (std.mem.endsWith(u8, tail, CTRL_THINK_OPEN)) return CTRL_THINK_CLOSE;
    if (std.mem.endsWith(u8, tail, MISTRAL_THINK_OPEN)) return MISTRAL_THINK_CLOSE;
    if (promptTailOpensThink(tail)) return "</think>";
    return "";
}

// ── tests ──

test "partialThinkCloseSuffixLen holds back growing close tags, ignores prose" {
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen("plain reasoning text", null));
    try testing.expectEqual(@as(usize, 7), partialThinkCloseSuffixLen("thinking…</think", null));
    try testing.expectEqual(@as(usize, 15), partialThinkCloseSuffixLen("thinking…</think:opensou", null));
    try testing.expectEqual(@as(usize, 5), partialThinkCloseSuffixLen("thinking…<chan", null));
    // A COMPLETE tag is not a partial — the scan-side indexOf owns it.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen("done</think:opensource>", null));
    // A '<' too far back is prose, not a growing tag.
    try testing.expectEqual(@as(usize, 0), partialThinkCloseSuffixLen("a < b and then lots of ordinary words follow here", null));
}

test "indexOfThinkCloseTag: a close inside an OPEN tool call is argument payload, not a block close" {
    // Agent traffic writes files about prompts, and the think split runs
    // BEFORE the tool parse — so this cut used to destroy the whole call.
    const payload = "<tool_call>write\n<arg_key>content</arg_key>\n" ++
        "<arg_value>a thought ends with </think> here</arg_value>\n</tool_call>";
    try testing.expect(indexOfThinkCloseTag(payload, 0) == null);

    // A call the model emitted and CLOSED inside its thought: the `</think>`
    // after it is a REAL close and the answer stays content.
    const in_thought = "<think>let me try <tool_call>read</tool_call> hmm</think>The answer is 4.";
    const c = indexOfThinkCloseTag(in_thought, 0) orelse return error.MissingClose;
    try testing.expectEqualStrings("The answer is 4.", in_thought[c.pos + c.len ..]);
    try testing.expectEqualStrings("The answer is 4.", splitThinkBlock(in_thought, true, false).content);

    // An opener that NEVER closes is leaked markup, not a payload container:
    // the close still ends the block, and trimLeakedToolMarkup takes the tail.
    const unclosed = "<think>starting <tool_call>partial</think>Answer.";
    try testing.expect(indexOfThinkCloseTag(unclosed, 0) != null);

    // Ordinary shapes are untouched.
    try testing.expect(indexOfThinkCloseTag("<think>r</think>a", 0).?.pos == 8);
    try testing.expect(indexOfThinkCloseTag("<think>r</think>a<tool_call>x</tool_call>", 0).?.pos == 8);
}

test "promptTailOpensThink detects template-injected opener" {
    // Qwen 3.6 generation prompt tail with thinking on
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>\n"));
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
    // Thinking off renders a CLOSED empty block — must not match
    try testing.expect(!promptTailOpensThink("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    // Gemma 4 prompt tail (no injected opener)
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    try testing.expect(!promptTailOpensThink(""));
}

test "promptThinkTailClass resolves bare, suffixed, and plain tails" {
    try testing.expectEqual(ThinkTailClass.bare, promptThinkTailClass("<|im_start|>assistant\n<think>\n"));
    const s = promptThinkTailClass("<think:opensource>");
    try testing.expectEqualStrings("opensource", s.suffixed);
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|im_start|>assistant\n"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<|start|>assistant"));
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass(""));
    // A PARTIAL opener is not an opener.
    try testing.expectEqual(ThinkTailClass.none, promptThinkTailClass("<think:open"));
}

test "promptTailOpensThink does not match Gemma's channel opener" {
    // The containment boundary for the prompt-opened-think stream arm: it
    // detects the close with `</think>` ONLY, which is sound exactly because
    // the flag can only be set by a `<think`-family opener. Gemma 4 opens with
    // `<|channel>thought` and closes with `<channel|>`, so it never enters
    // that arm and its streaming is byte-unchanged.
    //
    // If `thinkOpenTagLenAt` ever grows the channel opener, this test fails —
    // and `server.zig`'s arm then needs `<channel|>` in its close check, or a
    // Gemma turn would be held forever waiting for a tag that never arrives.
    try testing.expect(!promptTailOpensThink("<|turn>model\n<|channel>thought\n"));
    try testing.expect(!promptTailOpensThink("<|turn>model\n"));
    // The `<think>` family it DOES match — bare and suffixed (hy3).
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think>"));
    try testing.expect(promptTailOpensThink("<|im_start|>assistant\n<think:opensource>"));
}

test "hy3 think: promptTailOpensThink recognizes the suffixed opener, not a closed no_think tail" {
    try testing.expect(promptTailOpensThink("<\xEF\xBD\x9Chy_Assistant:opensource\xEF\xBD\x9C><think:opensource>"));
    try testing.expect(!promptTailOpensThink("<\xEF\xBD\x9Chy_Assistant:opensource\xEF\xBD\x9C><think:opensource></think:opensource>"));
    try testing.expect(!promptTailOpensBareThink("<\xEF\xBD\x9Chy_Assistant:opensource\xEF\xBD\x9C><think:opensource>"));
    try testing.expect(promptTailOpensBareThink("assistant\n<think>\n"));
}

test "a model-opened think block latches from its own opener token" {
    // The openers are dropped from visible deltas as channel markers, so without
    // this latch the whole thought streams as the answer (LFM2.5-8B-A1B, Gemma 4, Inkling).
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(false, "<think>", null).?);
    try std.testing.expectEqualStrings("<think>", modelThinkOpener(false, "<think>\n", null).?);
    try std.testing.expectEqualStrings("<|channel>thought", modelThinkOpener(true, "thought", null).?);
    try std.testing.expect(modelThinkOpener(false, "thought", null) == null);
    try std.testing.expectEqualStrings("<|content_thinking|>", modelThinkOpener(false, "<|content_thinking|>", null).?);
    // Prose that merely BEGINS with the word is not the opener token.
    try std.testing.expect(modelThinkOpener(true, "thoughts", null) == null);
    try std.testing.expect(modelThinkOpener(true, "\n", null) == null);
    try std.testing.expect(modelThinkOpener(false, "<think>x", null) == null);
}

test "K2-Horizon: the rendered prompt opens one of three think tags; thinking-off closes the SAME one" {
    try testing.expect(promptTailOpensThink("<|ifm|im_start|>assistant\n<ifm|think>\n"));
    try testing.expect(promptTailOpensThink("<|ifm|im_start|>assistant\n<ifm|think_fast>\n"));
    try testing.expect(promptTailOpensThink("<|ifm|im_start|>assistant\n<ifm|think_faster>\n"));
    try testing.expect(!promptTailOpensThink("<|ifm|im_start|>assistant\n<ifm|thinker>\n"));
    try testing.expectEqualStrings("</ifm|think_fast>", contentChannelTail("", "<|ifm|im_start|>assistant\n<ifm|think_fast>\n", true));
    try testing.expectEqualStrings("</ifm|think>", contentChannelTail("", "x<ifm|think>\n", true));
    try testing.expectEqualStrings("</think>", contentChannelTail("", "x<think>\n", true));
}

test "dialectForTemplate classifies each template family and scopes model openers" {
    try testing.expectEqual(@as(?Dialect, null), dialectForTemplate(""));
    try testing.expectEqual(@as(?Dialect, .bare_think), dialectForTemplate("<|im_start|>assistant\n<think>\n"));
    try testing.expectEqual(@as(?Dialect, .gemma), dialectForTemplate("<|turn>model\n<|channel>thought\n"));
    try testing.expectEqual(@as(?Dialect, .harmony), dialectForTemplate("<|start|>assistant<|channel|>analysis<|message|>"));
    try testing.expectEqual(@as(?Dialect, .muse), dialectForTemplate("<|start|>assistant to=self<|message|>...<|eom|>"));
    try testing.expectEqual(@as(?Dialect, .inkling), dialectForTemplate("<|message_model|><|content_thinking|>"));

    try testing.expect(modelThinkOpener(true, "thought", .bare_think) == null);
    try testing.expect(modelThinkOpener(false, INKLING_THINKING_TAG, .bare_think) == null);
    try testing.expect(modelThinkOpener(false, "<think>", .gemma) == null);
    try testing.expectEqualStrings("<think>", modelThinkOpener(false, "<think>", .bare_think).?);
    try testing.expectEqualStrings("<|channel>thought", modelThinkOpener(true, "thought", .gemma).?);
}

test "thinkFlushSafeLen, nextCleanReasoningChunk, and classifyCloseChannelAfter re-latch channel thoughts" {
    const t = std.testing;
    // UTF-8 safe and holds partial/trailing `<|channel>thought` even past 32 bytes.
    try t.expectEqual(@as(usize, 0), thinkFlushSafeLen("<|channel>thought\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n", null));
    try t.expectEqual("h\xc3\xa9llo ".len, thinkFlushSafeLen("h\xc3\xa9llo <|channel>thought\n", null));
    try t.expectEqual("\xe4\xb8\xad".len, thinkFlushSafeLen("\xe4\xb8\xad<|channel>", null));

    // Strips interior `<|channel>thought\n*` without copying.
    var cur: usize = 0;
    const raw = "First.\n<|channel>thought\n\nSecond.<|channel>thought\n";
    try t.expectEqualStrings("First.\n", nextCleanReasoningChunk(raw, &cur, null).?);
    try t.expectEqualStrings("Second.", nextCleanReasoningChunk(raw, &cur, null).?);
    try t.expect(nextCleanReasoningChunk(raw, &cur, null) == null);

    // Non-Gemma dialects preserve literal `<|channel>thought` in reasoning and post-close text.
    var bare_cur: usize = 0;
    try t.expectEqualStrings(raw, nextCleanReasoningChunk(raw, &bare_cur, .bare_think).?);
    try t.expect(nextCleanReasoningChunk(raw, &bare_cur, .bare_think) == null);
    try t.expectEqualStrings("<|channel>thought\nmore", classifyCloseChannelAfter("<|channel>thought\nmore", .bare_think).content);

    // Post-close classification keeps `<|channel>thought` out of content.
    try t.expectEqual(CloseContentAfter.arm_channel, classifyCloseChannelAfter("<|channel>", null));
    try t.expectEqualStrings("hi", classifyCloseChannelAfter("<|channel>\nhi", null).content);
    try t.expectEqualStrings("<|channel>thought\nmore", classifyCloseChannelAfter("<|channel>thought\nmore", null).reopen_thought);
}
