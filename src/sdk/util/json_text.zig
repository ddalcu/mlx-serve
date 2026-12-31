//! JSON literals, UTF-8 sanitizing, and `appendJsonString`.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

/// A parameter name from a well-formed `<parameter=NAME>` tag is a short token
/// with no whitespace or markup. Reject names carrying a newline, angle bracket,
/// quote, or whitespace — those signal the `>`-scan spilled past a malformed tag.
pub fn isPlausibleParamName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |c| {
        switch (c) {
            '\n', '\r', '\t', ' ', '<', '>', '"' => return false,
            else => {},
        }
    }
    return true;
}

pub fn isJsonLiteral(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    // Objects/arrays are handled by brace-matching in the caller, not here
    return isJsonNumber(s);
}

/// JSON's number grammar; `parseFloat` is wider (`Infinity`, `0755`, `.5`) and the literal is spliced UNQUOTED.
pub fn isJsonNumber(s: []const u8) bool {
    var i: usize = 0;
    if (i < s.len and s[i] == '-') i += 1;
    if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
    if (s[i] == '0') {
        i += 1;
    } else {
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    }
    return i == s.len;
}

/// Python's `json.dump` writes non-finite floats as bare `Infinity`, `-Infinity`, or `NaN`, which JSON rejects (e.g.,
/// mlx-lm's Nemotron-H configs carry `"time_step_limit": [0.0, Infinity]`): a copy of `text` with each bare token
/// outside a string quoted (`"Infinity"`, `"-Infinity"`, `"NaN"`, `"-NaN"`). Caller frees.
pub fn quoteNonFinite(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var in_string = false;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (in_string) {
            if (c == '\\' and i + 1 < text.len) {
                try out.appendSlice(a, text[i..][0..2]);
                i += 1;
                continue;
            }
            if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (i == 0 or !isWordChar(text[i - 1])) {
            if (matchNonFinite(text[i..])) |n| {
                if (i + n == text.len or !isWordChar(text[i + n])) {
                    try out.append(a, '"');
                    try out.appendSlice(a, text[i..][0..n]);
                    try out.append(a, '"');
                    i += n - 1;
                    continue;
                }
            }
        }
        try out.append(a, c);
    }
    return out.toOwnedSlice(a);
}

/// Sanitizes bare non-finite floats (`Infinity`, `-Infinity`, `NaN`, `-NaN`) and parses `text` into `arena`.
pub fn parseValue(arena: std.mem.Allocator, text: []const u8) !std.json.Value {
    const clean = try quoteNonFiniteIfNeeded(arena, text);
    return std.json.parseFromSliceLeaky(std.json.Value, arena, clean, .{});
}

/// Fast-path sanitizer into `arena`: returns `text` unchanged when neither `Infinity` nor `NaN` appears anywhere in
/// it, otherwise allocates a sanitized copy via `quoteNonFinite`.
pub fn quoteNonFiniteIfNeeded(arena: std.mem.Allocator, text: []const u8) ![]const u8 {
    if (std.mem.indexOf(u8, text, "Infinity") == null and std.mem.indexOf(u8, text, "NaN") == null) return text;
    return try quoteNonFinite(arena, text);
}

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn matchNonFinite(rest: []const u8) ?usize {
    const start: usize = if (rest.len > 0 and rest[0] == '-') 1 else 0;
    for ([_][]const u8{ "Infinity", "NaN" }) |word| {
        if (std.mem.startsWith(u8, rest[start..], word)) return start + word.len;
    }
    return null;
}

/// One UTF-8 sequence starting at `i`: `valid` = well-formed, else `end` is the maximal
/// subpart to replace with U+FFFD (a character split across two tokens costs ONE replacement).
pub const Utf8Seq = struct { end: usize, valid: bool };

pub fn utf8Next(s: []const u8, i: usize) Utf8Seq {
    const len = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .end = i + 1, .valid = false };
    if (i + len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + len])) return .{ .end = i + len, .valid = true };
    var j = i + 1;
    while (j < s.len and j < i + len and s[j] & 0xC0 == 0x80) j += 1;
    return .{ .end = j, .valid = false };
}

/// The lossy view of bytes that are not valid UTF-8: one U+FFFD per invalid sequence.
/// A token is a BPE fragment, so ANY string built from model bytes can end mid-character;
/// raw, that makes a response body unparseable and a prompt render fall back silently.
pub fn utf8Sanitize(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var clean = std.ArrayList(u8).empty;
    errdefer clean.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        const seq = utf8Next(input, i);
        try clean.appendSlice(allocator, if (seq.valid) input[i..seq.end] else "\u{FFFD}");
        i = seq.end;
    }
    return clean.toOwnedSlice(allocator);
}

inline fn write2(w: *std.Io.Writer, a: u8, b: u8) std.Io.Writer.Error!void {
    if (w.buffer.len - w.end >= 2) {
        @branchHint(.likely);
        w.buffer[w.end] = a;
        w.buffer[w.end + 1] = b;
        w.end += 2;
        return;
    }
    const buf = [2]u8{ a, b };
    try w.writeAll(&buf);
}

inline fn emitAsciiEscape(w: *std.Io.Writer, c: u8) std.Io.Writer.Error!void {
    const b: u8 = switch (c) {
        '"' => '"',
        '\\' => '\\',
        '\n' => 'n',
        '\r' => 'r',
        '\t' => 't',
        // Every other control char (e.g. ESC from ANSI codes in tool
        // results) must be \u-escaped: strict JSON parsers reject raw
        // control bytes.
        0...8, 0x0B, 0x0C, 0x0E...0x1F => {
            @branchHint(.unlikely);
            const hex = "0123456789abcdef";
            const esc6 = [6]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0F] };
            return w.writeAll(&esc6);
        },
        else => unreachable,
    };
    try write2(w, '\\', b);
}

inline fn flushRun(w: *std.Io.Writer, slice: []const u8) std.Io.Writer.Error!void {
    if (slice.len == 0) return;
    if (slice.len == 1) return w.writeByte(slice[0]);
    try w.writeAll(slice);
}

/// Escape a fragment of a larger JSON string without adding surrounding quotes.
pub fn writeBody(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    const V16 = @Vector(16, u8);
    const I16 = @Vector(16, i8);
    const B16 = @Vector(16, bool);
    const all_true: B16 = @splat(true);

    var run_start: usize = 0;
    var i: usize = 0;

    while (i + 16 <= s.len) {
        const v: V16 = s[i..][0..16].*;
        // Signed i8 < 0x20 matches both 0x00..0x1F (0..31) and 0x80..0xFF (-128..-1) in one compare.
        const need_esc: B16 = @select(
            bool,
            @as(I16, @bitCast(v)) < @as(I16, @splat(0x20)),
            all_true,
            @select(bool, v == @as(V16, @splat('"')), all_true, v == @as(V16, @splat('\\'))),
        );
        if (!@reduce(.Or, need_esc)) {
            i += 16;
            continue;
        }
        const raw_mask: u16 = @bitCast(need_esc);
        var mask: u16 = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw_mask) else raw_mask;
        const base = i;
        while (mask != 0) {
            const lane: usize = @ctz(mask);
            const pos = base + lane;
            const c = s[pos];
            if (c >= 0x80) {
                // Strict JSON parsers reject ill-formed UTF-8 like a raw control byte.
                const seq = utf8Next(s, pos);
                if (!seq.valid) {
                    @branchHint(.unlikely);
                    try flushRun(w, s[run_start..pos]);
                    try w.writeAll("\u{FFFD}");
                    run_start = seq.end;
                }
                const skip = seq.end - base;
                if (skip >= 16) {
                    i = seq.end;
                    break;
                }
                mask &= ~((@as(u16, 1) << @intCast(skip)) - 1);
            } else {
                try flushRun(w, s[run_start..pos]);
                try emitAsciiEscape(w, c);
                run_start = pos + 1;
                mask &= mask - 1;
            }
        } else {
            i = base + 16;
        }
    }

    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
            const seq = utf8Next(s, i);
            if (!seq.valid) {
                @branchHint(.unlikely);
                try flushRun(w, s[run_start..i]);
                try w.writeAll("\u{FFFD}");
                run_start = seq.end;
            }
            i = seq.end;
        } else if (c < 0x20 or c == '"' or c == '\\') {
            @branchHint(.unlikely);
            try flushRun(w, s[run_start..i]);
            try emitAsciiEscape(w, c);
            i += 1;
            run_start = i;
        } else {
            i += 1;
        }
    }

    try flushRun(w, s[run_start..]);
}

/// Core JSON string writer: wraps `s` in quotes, escapes `"`, `\`, `\n`, `\r`, `\t`,
/// and all other control bytes < 0x20 as `\u00xx`, passes valid UTF-8 through verbatim,
/// and replaces ill-formed UTF-8 subparts with U+FFFD.
pub fn write(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    try writeBody(w, s);
    try w.writeByte('"');
}

/// THE JSON string escaper (quoted, control bytes \u-escaped). Public so other
/// request builders reuse it instead of hand-rolling a second one — a duplicate
/// escaper is exactly how the control-byte class shipped twice before.
pub fn appendJsonString(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) std.mem.Allocator.Error!void {
    try buf.ensureUnusedCapacity(allocator, std.math.add(usize, s.len, 2) catch return error.OutOfMemory);
    var out: std.Io.Writer.Allocating = .fromArrayList(allocator, buf);
    errdefer buf.* = out.toArrayList();
    write(&out.writer, s) catch return error.OutOfMemory;
    buf.* = out.toArrayList();
}

// ── tests ──

test "quoteNonFinite: Python's bare Infinity and -Infinity become quoted words; strings, escapes and keys keep theirs" {
    const fixed = try quoteNonFinite(testing.allocator, "{\"limit\": [0.0, Infinity, -Infinity], \"s\": \"Infinity \\\" Infinity\", \"Infinity\": 1}");
    defer testing.allocator.free(fixed);
    try testing.expectEqualStrings("{\"limit\": [0.0, \"Infinity\", \"-Infinity\"], \"s\": \"Infinity \\\" Infinity\", \"Infinity\": 1}", fixed);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, fixed, .{});
    parsed.deinit();
}

test "quoteNonFinite: bare NaN and -NaN become quoted words; strings with NaN or Infinity stay untouched" {
    const input = "{\"a\": NaN, \"b\": -NaN, \"c\": [Infinity, -Infinity], \"s\": \"NaN \\\" Infinity -Infinity\", \"NaN\": \"NaN\"}";
    const fixed = try quoteNonFinite(testing.allocator, input);
    defer testing.allocator.free(fixed);
    try testing.expectEqualStrings("{\"a\": \"NaN\", \"b\": \"-NaN\", \"c\": [\"Infinity\", \"-Infinity\"], \"s\": \"NaN \\\" Infinity -Infinity\", \"NaN\": \"NaN\"}", fixed);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, fixed, .{});
    parsed.deinit();
}

test "parseValue: parses bare Infinity and NaN into arena" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const val = try parseValue(arena.allocator(), "{\"time_step_limit\": [0.0, Infinity], \"bad\": NaN}");
    try testing.expect(val == .object);
    try testing.expectEqualStrings("Infinity", val.object.get("time_step_limit").?.array.items[1].string);
    try testing.expectEqualStrings("NaN", val.object.get("bad").?.string);
}

test "isJsonLiteral" {
    try testing.expect(isJsonLiteral("true"));
    try testing.expect(isJsonLiteral("false"));
    try testing.expect(isJsonLiteral("null"));
    // Objects/arrays are now handled by brace-matching in convertGemma4ArgsToJson, not isJsonLiteral
    try testing.expect(!isJsonLiteral("{\"key\":1}"));
    try testing.expect(!isJsonLiteral("[1,2,3]"));
    try testing.expect(isJsonLiteral("42"));
    try testing.expect(isJsonLiteral("3.14"));
    try testing.expect(!isJsonLiteral("hello"));
    try testing.expect(!isJsonLiteral(""));
}

test "appendJsonString escapes special chars" {
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try appendJsonString(allocator, &buf, "hello \"world\"\nnew\\line");
    try testing.expectEqualStrings("\"hello \\\"world\\\"\\nnew\\\\line\"", buf.items);
}

test "appendJsonString empty string" {
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    try appendJsonString(allocator, &buf, "");
    try testing.expectEqualStrings("\"\"", buf.items);
}

test "appendJsonString escapes ALL control characters (2026-06-11 ESC-byte regression)" {
    // Live failure: a tool result carrying raw ANSI terminal codes (ESC = 0x1B
    // from `\x1b[?25l`) passed through unescaped, nlohmann::json rejected the
    // messages JSON inside jinja_render_chat, and the prompt silently fell
    // back to the wrong-format fallbackFormatChat — gemma-4-31b then
    // hallucinated entire conversations. JSON strings must escape EVERY
    // control char < 0x20, not just \n \r \t.
    const allocator = testing.allocator;

    var input: [0x20]u8 = undefined;
    for (&input, 0..) |*c, i| c.* = @intCast(i);

    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try appendJsonString(allocator, &buf, &input);

    // No raw control byte may survive in the serialized form.
    for (buf.items) |c| {
        try testing.expect(c >= 0x20);
    }

    // And the result must round-trip through a strict JSON parser byte-exact.
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, buf.items, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings(&input, parsed.value.string);
}

test "appendJsonString: invalid UTF-8 becomes U+FFFD, valid multibyte is byte-exact" {
    // Bar: the escaper's output is always well-formed UTF-8 (nlohmann rejects
    // anything else), and every valid sequence survives unchanged.
    const allocator = testing.allocator;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try appendJsonString(allocator, &buf, "\xff\xfe\x80 binary");
    try testing.expect(std.unicode.utf8ValidateSlice(buf.items));
    try testing.expectEqualStrings("\"\u{FFFD}\u{FFFD}\u{FFFD} binary\"", buf.items);

    buf.clearRetainingCapacity();
    const valid = "héllo \u{4e2d}\u{6587} \u{1F600} ok";
    try appendJsonString(allocator, &buf, valid);
    try testing.expectEqualStrings("\"" ++ valid ++ "\"", buf.items);

    // A truncated multibyte sequence at end-of-input is one replacement.
    buf.clearRetainingCapacity();
    try appendJsonString(allocator, &buf, "a\xe4\xb8");
    try testing.expectEqualStrings("\"a\u{FFFD}\"", buf.items);
}

test "json text: vectorized write matches JSON round-trip across 16-byte UTF-8 and escape boundaries" {
    const a = testing.allocator;
    const input =
        "0123456789abcd\u{1F600}ef" ++
        "0123456789abcde\xe4\xb8\xad" ++
        "0123456789abcde\xff\xfe\"\\\n\r\t\x00\x08\x0c\x1b\x1f" ++
        "clean_ascii_run_longer_than_thirty_two_bytes_for_simd_fast_path";
    const want =
        "\"0123456789abcd\u{1F600}ef" ++
        "0123456789abcde\xe4\xb8\xad" ++
        "0123456789abcde\u{FFFD}\u{FFFD}\\\"\\\\\\n\\r\\t\\u0000\\u0008\\u000c\\u001b\\u001f" ++
        "clean_ascii_run_longer_than_thirty_two_bytes_for_simd_fast_path\"";

    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try write(&out.writer, input);
    try testing.expectEqualStrings(want, out.written());

    // Fixed tiny buffer exercises write2/flushRun across buffer wraps.
    var fixed_buf: [256]u8 = undefined;
    var fw: std.Io.Writer = .fixed(&fixed_buf);
    try write(&fw, input);
    try testing.expectEqualStrings(want, fw.buffered());
}
