//! The decision plugins' shared JSON (`/v1/decisions`): requests read as Python's `json.loads` reads them, states and
//! answers written as its `json.dumps` writes them (the text is tokenized, so spelling must match), probabilities
//! rounded as `round(x, 4)` rounds them.

const std = @import("std");

/// Python `json.dumps(v, separators=(", ", ": "))` — key order, spacing,
/// escaping and number spelling must match because the result is TOKENIZED.
/// `ascii` mirrors `ensure_ascii`. Request bodies come from `parseRequestJson`
/// (numbers kept as text). A number past the f64 range is `error.NonFiniteNumber`:
/// Python would write `Infinity`, which is not JSON.
/// Nesting past `MAX_JSON_DEPTH` is `error.NestingTooDeep` (one call frame per level).
pub fn pyJson(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, ascii: bool) !void {
    return pyJsonDepth(a, out, v, ascii, false, 0);
}

/// Python `json.dumps(v, ensure_ascii=ascii, indent=2)`: one item a line, two spaces a level, empty containers inline.
pub fn pyJsonIndent(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, ascii: bool) !void {
    return pyJsonDepth(a, out, v, ascii, true, 0);
}

fn pyJsonDepth(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, ascii: bool, indent: bool, depth: usize) !void {
    if ((v == .array or v == .object) and depth >= MAX_JSON_DEPTH) return error.NestingTooDeep;
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| try out.print(a, "{d}", .{i}),
        .float => |f| try pyFloat(a, out, f),
        .number_string => |s| try pyNumber(a, out, s),
        .string => |s| try pyJsonString(a, out, s, ascii),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(a, if (indent) "," else ", ");
                if (indent) try newlineIndent(a, out, depth + 1);
                try pyJsonDepth(a, out, item, ascii, indent, depth + 1);
            }
            if (indent and arr.items.len > 0) try newlineIndent(a, out, depth);
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |kv| : (i += 1) {
                if (i > 0) try out.appendSlice(a, if (indent) "," else ", ");
                if (indent) try newlineIndent(a, out, depth + 1);
                try pyJsonString(a, out, kv.key_ptr.*, ascii);
                try out.appendSlice(a, ": ");
                try pyJsonDepth(a, out, kv.value_ptr.*, ascii, indent, depth + 1);
            }
            if (indent and i > 0) try newlineIndent(a, out, depth);
            try out.append(a, '}');
        },
    }
}

fn newlineIndent(a: std.mem.Allocator, out: *std.ArrayList(u8), depth: usize) !void {
    try out.append(a, '\n');
    try out.appendNTimes(a, ' ', 2 * depth);
}
/// A JSON number's text as Python writes the value `json.loads` makes of it (`-0` -> `0`, `1e5` -> `100000.0`).
pub fn pyNumber(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    if (std.mem.eql(u8, s, "-0")) {
        try out.append(a, '0');
    } else if (std.json.isNumberFormattedLikeAnInteger(s)) {
        // JSON integers have no leading zeros: the text is Python's `int` repr.
        try out.appendSlice(a, s);
    } else {
        try pyFloat(a, out, std.fmt.parseFloat(f64, s) catch return error.NonFiniteNumber);
    }
}

/// Python `float.__repr__`: shortest round-trip digits; exponent form (`1e-05`,
/// `1.5e+300`) when the decimal point position is <= -4 or > 16, else fixed
/// notation with at least one fraction digit (`1.0`, `-0.0`).
pub fn pyFloat(a: std.mem.Allocator, out: *std.ArrayList(u8), f: f64) !void {
    if (!std.math.isFinite(f)) return error.NonFiniteNumber;
    var buf: [std.fmt.float.min_buffer_size]u8 = undefined;
    var sci = std.fmt.float.render(&buf, f, .{ .mode = .scientific }) catch unreachable; // "[-]D[.DDD]e[-]X"
    if (sci[0] == '-') {
        try out.append(a, '-');
        sci = sci[1..];
    }
    const e_at = std.mem.indexOfScalar(u8, sci, 'e').?;
    const exp10 = std.fmt.parseInt(i32, sci[e_at + 1 ..], 10) catch unreachable;
    var digits_buf: [24]u8 = undefined;
    var nd: usize = 0;
    for (sci[0..e_at]) |c| if (c != '.') {
        digits_buf[nd] = c;
        nd += 1;
    };
    const digits = digits_buf[0..nd];
    const decpt = exp10 + 1; // value = 0.DIGITS * 10^decpt
    if (decpt <= -4 or decpt > 16) {
        try out.append(a, digits[0]);
        if (nd > 1) {
            try out.append(a, '.');
            try out.appendSlice(a, digits[1..]);
        }
        try out.print(a, "e{c}{d:0>2}", .{ @as(u8, if (exp10 < 0) '-' else '+'), @abs(exp10) });
    } else if (decpt <= 0) {
        try out.appendSlice(a, "0.");
        try out.appendNTimes(a, '0', @intCast(-decpt));
        try out.appendSlice(a, digits);
    } else {
        const int_len: usize = @intCast(decpt);
        if (int_len >= nd) {
            try out.appendSlice(a, digits);
            try out.appendNTimes(a, '0', int_len - nd);
            try out.appendSlice(a, ".0");
        } else {
            try out.appendSlice(a, digits[0..int_len]);
            try out.append(a, '.');
            try out.appendSlice(a, digits[int_len..]);
        }
    }
}

fn pyJsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8, ascii: bool) !void {
    try out.append(a, '"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c >= 0x80) {
            const n = std.unicode.utf8ByteSequenceLength(c) catch 1;
            const end = @min(i + n, s.len);
            if (ascii) {
                // WTF-8 (`parseRequestJson`): a lone surrogate re-emits as its `\udXXX` escape, like Python.
                const cp = std.unicode.wtf8Decode(s[i..end]) catch 0xFFFD;
                if (cp >= 0x10000) {
                    const u = cp - 0x10000;
                    try out.print(a, "\\u{x:0>4}\\u{x:0>4}", .{ 0xD800 + (u >> 10), 0xDC00 + (u & 0x3FF) });
                } else try out.print(a, "\\u{x:0>4}", .{cp});
            } else try out.appendSlice(a, s[i..end]);
            i = end;
            continue;
        }
        i += 1;
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0C => try out.appendSlice(a, "\\f"),
            0...7, 0x0B, 0x0E...0x1F => try out.print(a, "\\u{x:0>4}", .{c}),
            // ensure_ascii escapes everything outside ' '..'~', DEL included.
            0x7F => if (ascii) try out.appendSlice(a, "\\u007f") else try out.append(a, c),
            else => try out.append(a, c),
        }
    }
    try out.append(a, '"');
}

/// A string in the response body: raw UTF-8, except a string holding a lone surrogate (a
/// question id sent as `"\ud800"`), which goes out `\u`-escaped as Python's `json.dumps` writes it.
pub fn wireString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    return pyJsonString(a, out, s, !std.unicode.utf8ValidateSlice(s));
}

/// Parse a `/v1/decisions` body the way Python's `json.loads` reads it, for `pyJson`:
/// numbers keep their text, a repeated key keeps its LAST value at its FIRST position, and a
/// lone UTF-16 surrogate escape (`"\ud800"`, which `std.json` rejects) is kept as WTF-8.
pub fn parseRequestJson(a: std.mem.Allocator, body: []const u8) !std.json.Parsed(std.json.Value) {
    const opts: std.json.ParseOptions = .{ .parse_numbers = false, .duplicate_field_behavior = .use_last, .allocate = .alloc_always };
    if (!try scanLoneSurrogates(body, null)) return std.json.parseFromSlice(std.json.Value, a, body, opts);
    // `std.json` sees each lone surrogate as NUL + its 4 hex digits, and a real `\u0000` as
    // NUL + "0000", so every NUL in a parsed string is followed by its marker; then the
    // strings are decoded back.
    var marked: std.ArrayList(u8) = .empty;
    defer marked.deinit(a);
    try marked.ensureTotalCapacity(a, body.len + body.len / 2);
    _ = try scanLoneSurrogates(body, .{ .a = a, .out = &marked });
    var parsed = try std.json.parseFromSlice(std.json.Value, a, marked.items, opts);
    errdefer parsed.deinit();
    try unmarkValue(parsed.arena.allocator(), &parsed.value);
    return parsed;
}

const MarkedOut = struct { a: std.mem.Allocator, out: *std.ArrayList(u8) };

/// Whether a string in the JSON text holds a lone surrogate escape; with `mark`, also
/// writes the body with the NUL markers of `parseRequestJson`. Malformed escapes are
/// copied as they are for the parser to reject.
fn scanLoneSurrogates(body: []const u8, mark: ?MarkedOut) !bool {
    var in_string = false;
    var lone = false;
    var i: usize = 0;
    var copied: usize = 0; // body[0..copied] already written to `mark`
    while (i < body.len) : (i += 1) {
        const c = body[i];
        if (c == '"') {
            in_string = !in_string;
            continue;
        }
        if (!in_string or c != '\\' or i + 1 >= body.len) continue;
        i += 1;
        if (body[i] != 'u') continue;
        const cp = hex4(body, i + 1) orelse continue;
        const esc_start = i - 1;
        i += 4; // at the last hex digit
        if (cp >= 0xD800 and cp <= 0xDBFF and i + 6 < body.len and body[i + 1] == '\\' and body[i + 2] == 'u') {
            if (hex4(body, i + 3)) |lo| if (lo >= 0xDC00 and lo <= 0xDFFF) {
                i += 6; // a proper pair
                continue;
            };
        }
        const surrogate = cp >= 0xD800 and cp <= 0xDFFF;
        lone = lone or surrogate;
        if (mark) |m| if (surrogate or cp == 0) {
            try m.out.appendSlice(m.a, body[copied..esc_start]);
            try m.out.print(m.a, "\\u0000{x:0>4}", .{cp});
            copied = i + 1;
        };
    }
    if (mark) |m| try m.out.appendSlice(m.a, body[copied..]);
    return lone;
}

fn hex4(body: []const u8, at: usize) ?u16 {
    if (at + 4 > body.len) return null;
    return std.fmt.parseInt(u16, body[at .. at + 4], 16) catch null;
}

/// Decode the NUL markers of `parseRequestJson` in every string and key under `v`.
fn unmarkValue(arena: std.mem.Allocator, v: *std.json.Value) !void {
    switch (v.*) {
        .string => |s| v.* = .{ .string = try unmarkString(arena, s) },
        .array => |*arr| for (arr.items) |*item| try unmarkValue(arena, item),
        .object => |*obj| {
            for (obj.keys()) |*k| k.* = try unmarkString(arena, k.*);
            try obj.reIndex(arena);
            for (obj.values()) |*item| try unmarkValue(arena, item);
        },
        else => {},
    }
}

fn unmarkString(arena: std.mem.Allocator, s: []const u8) ![]const u8 {
    if (std.mem.indexOfScalar(u8, s, 0) == null) return s;
    var out: std.ArrayList(u8) = try .initCapacity(arena, s.len);
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] != 0 or i + 5 > s.len) {
            out.appendAssumeCapacity(s[i]);
            i += 1;
            continue;
        }
        const cp = std.fmt.parseInt(u16, s[i + 1 .. i + 5], 16) catch {
            out.appendAssumeCapacity(0);
            i += 1;
            continue;
        };
        var buf: [4]u8 = undefined;
        const n = std.unicode.wtf8Encode(cp, &buf) catch unreachable; // cp < 0x10000
        out.appendSliceAssumeCapacity(buf[0..n]);
        i += 5;
    }
    return out.items;
}

/// Deepest `[`/`{` nesting a request may carry. Python's `json` stops at its recursion
/// limit; the serializer here takes one call frame per level.
pub const MAX_JSON_DEPTH = 512;

/// `error.NestingTooDeep` when JSON text nests past `MAX_JSON_DEPTH`. A byte scan, so it
/// runs before any recursive parse, serialize or free; brackets inside strings do not count.
pub fn checkJsonDepth(body: []const u8) !void {
    var depth: usize = 0;
    var in_string = false;
    var i: usize = 0;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            '"' => in_string = !in_string,
            '\\' => if (in_string) {
                i += 1;
            },
            '[', '{' => if (!in_string) {
                depth += 1;
                if (depth > MAX_JSON_DEPTH) return error.NestingTooDeep;
            },
            ']', '}' => if (!in_string) {
                depth -|= 1;
            },
            else => {},
        }
    }
}

/// Python `round(x, 4)`: x·10⁴ rounded on its EXACT binary value, ties to even (0.03125 -> 0.0312), then the
/// decimal read back correctly rounded. Zig's decimal formatting rounds ties away from zero, so it cannot be used.
pub fn roundProb(x: f64) f64 {
    if (!std.math.isFinite(x) or x == 0) return x;
    const parts = std.math.frexp(@abs(x)); // |x| = f · 2^e, f in [0.5, 1)
    const m: u128 = @intFromFloat(std.math.ldexp(parts.significand, 53)); // exact: 53-bit integer
    const n = m * 10_000; // |x|·10⁴ = n · 2^(e-53), n < 2^67
    const shift = @as(i32, parts.exponent) - 53;
    const q: u128 = if (shift >= 0) n << @intCast(shift) else if (shift <= -127) 0 else blk: {
        const k: u7 = @intCast(-shift);
        const fl = n >> k;
        const rem = n - (fl << k);
        const half = @as(u128, 1) << (k - 1);
        break :blk if (rem > half or (rem == half and fl & 1 == 1)) fl + 1 else fl;
    };
    var buf: [48]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}e-4", .{q}) catch unreachable;
    const r = std.fmt.parseFloat(f64, s) catch unreachable;
    return if (x < 0) -r else r;
}


/// The message for a 400 the shared request handling raises, or null for the ones a plugin words itself.
pub fn errorMessage(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NonFiniteNumber => "a number in the request is outside the float64 range",
        error.LoneSurrogate => "a text the model reads holds a lone UTF-16 surrogate escape (\\ud800-\\udfff)",
        error.NestingTooDeep => std.fmt.comptimePrint("the request nests arrays/objects more than {d} levels deep", .{MAX_JSON_DEPTH}),
        else => null,
    };
}

// ── tests ──

const testing = std.testing;

test "decision json: pyJsonIndent writes json.dumps(indent=2) layout, empty containers inline" {
    const a = testing.allocator;
    const v = try parseRequestJson(a, "{\"a\":[1,\"x\"],\"b\":{}}");
    defer v.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try pyJsonIndent(a, &out, v.value, false);
    try testing.expectEqualStrings("{\n  \"a\": [\n    1,\n    \"x\"\n  ],\n  \"b\": {}\n}", out.items);
}


test "decision json: pyJson matches Python json.dumps spacing, escaping and ensure_ascii" {
    const a = testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"body": "I was \"charged\"\n twice", "n": 3, "f": 1.5, "ok": true, "z": null, "l": [1, "é"], "w": 2.0}
    , .{});
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try pyJson(a, &out, parsed.value, false);
    try testing.expectEqualStrings(
        \\{"body": "I was \"charged\"\n twice", "n": 3, "f": 1.5, "ok": true, "z": null, "l": [1, "é"], "w": 2.0}
    , out.items);
    out.clearRetainingCapacity();
    try pyJson(a, &out, parsed.value.object.get("l").?, true);
    try testing.expectEqualStrings("[1, \"\\u00e9\"]", out.items);

    // Numbers as the HTTP handler parses them (text kept): Python repr spelling.
    var nums = try parseRequestJson(a,
        \\[1e-5, 0.0001, 1e16, 1e15, 1.0, -0.0, -0, 1.5e300, 12345678901234567890, 5e-324, 1E5]
    );
    defer nums.deinit();
    out.clearRetainingCapacity();
    try pyJson(a, &out, nums.value, false);
    try testing.expectEqualStrings("[1e-05, 0.0001, 1e+16, 1000000000000000.0, 1.0, -0.0, 0, 1.5e+300, 12345678901234567890, 5e-324, 100000.0]", out.items);
    var inf = try parseRequestJson(a, "{\"x\": 1e999}");
    defer inf.deinit();
    out.clearRetainingCapacity();
    try testing.expectError(error.NonFiniteNumber, pyJson(a, &out, inf.value, false));
}

test "decision json: request JSON reads like Python json.loads (repeated keys, lone surrogates, DEL)" {
    const a = testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);

    var dup = try parseRequestJson(a, "{\"k\": 1, \"j\": 2, \"k\": [3]}");
    defer dup.deinit();
    try pyJson(a, &out, dup.value, false);
    try testing.expectEqualStrings("{\"k\": [3], \"j\": 2}", out.items);

    // Lone surrogates re-emit as escapes; a real NUL, a proper pair and marker-like text do not change.
    var lone = try parseRequestJson(a,
        \\{"\udfff": ["a\ud800b", "\u0000", "\ud83d\ude00", "\uDBFF\ud800", "x\u0000d800", "\\ud800"]}
    );
    defer lone.deinit();
    out.clearRetainingCapacity();
    try pyJson(a, &out, lone.value, true);
    try testing.expectEqualStrings(
        \\{"\udfff": ["a\ud800b", "\u0000", "\ud83d\ude00", "\udbff\ud800", "x\u0000d800", "\\ud800"]}
    , out.items);
    out.clearRetainingCapacity();
    try wireString(a, &out, lone.value.object.keys()[0]);
    try testing.expectEqualStrings("\"\\udfff\"", out.items);

    out.clearRetainingCapacity();
    try pyJsonString(a, &out, "a\x7fb", true);
    try testing.expectEqualStrings("\"a\\u007fb\"", out.items);

    for ([_][]const u8{ "{\"a\": \"\\ud800\"", "[\"\\uZZZZ\"]", "[\"\\ud800\" 1]" }) |bad| {
        if (parseRequestJson(a, bad)) |p| {
            var pp = p;
            pp.deinit();
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

test "decision json: nesting past MAX_JSON_DEPTH is refused before parsing or serializing" {
    const a = testing.allocator;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"state\": ");
    try body.appendNTimes(a, '[', 100_000);
    try body.appendNTimes(a, ']', 100_000);
    try body.append(a, '}');
    try testing.expectError(error.NestingTooDeep, checkJsonDepth(body.items));
    // Exactly MAX_JSON_DEPTH levels pass; brackets inside strings do not count.
    var ok: std.ArrayList(u8) = .empty;
    defer ok.deinit(a);
    try ok.appendNTimes(a, '[', MAX_JSON_DEPTH - 1);
    try ok.appendSlice(a, "[\"[[[[{{{{\\\"[[\"]");
    try ok.appendNTimes(a, ']', MAX_JSON_DEPTH - 1);
    try checkJsonDepth(ok.items);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, ok.items, .{});
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try pyJson(a, &out, parsed.value, false);
    // A deeper value handed to the serializer directly is refused too.
    try ok.insert(a, 0, '[');
    try ok.append(a, ']');
    try testing.expectError(error.NestingTooDeep, checkJsonDepth(ok.items));
    var deeper = try std.json.parseFromSlice(std.json.Value, a, ok.items, .{});
    defer deeper.deinit();
    try testing.expectError(error.NestingTooDeep, pyJson(a, &out, deeper.value, false));
}

test "decision json: roundProb matches Python round(x, 4) on the exact binary value" {
    try testing.expectEqual(@as(f64, 0.0312), roundProb(0.03125)); // exact tie -> even
    try testing.expectEqual(@as(f64, 0.0001), roundProb(0.00015)); // 1.4999..e-4 in binary
    try testing.expectEqual(@as(f64, 0.0003), roundProb(0.00025)); // 2.5000..01e-4 in binary
    try testing.expectEqual(@as(f64, 0.9632), roundProb(0.96315005));
    try testing.expectEqual(@as(f64, 1.0), roundProb(0.99996));
    try testing.expectEqual(@as(f64, 0.0), roundProb(0.00004999));
    try testing.expectEqual(@as(f64, 0.9688), roundProb(0.96875)); // exact tie -> even
    try testing.expectEqual(@as(f64, 254.0), roundProb(253.99999));
    try testing.expectEqual(@as(f64, 0.0), roundProb(1e-300));
}
