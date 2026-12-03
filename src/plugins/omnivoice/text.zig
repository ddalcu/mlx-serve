//! OmniVoice's text side, on the CPU, after k2-fsa/OmniVoice (Apache-2.0) `omnivoice/utils/duration.py`,
//! `utils/text.py`, `utils/voice_design.py` and `models/omnivoice.py`: the rule-based duration estimate that sizes the
//! masked target, the prompt text cleanup (`_combine_text`), the non-verbal tag split, the punctuation chunker for long
//! inputs, and the voice-design instruct check (`_resolve_instruct`).

const std = @import("std");
const pre = @import("../../sdk/tokenizer/pretokenize.zig");

const Allocator = std.mem.Allocator;

/// Codec frames per second (24 kHz, 960 samples a frame).
pub const frame_rate = 25;

// ── code points ──

const Cp = struct { cp: u21, len: usize };

/// The code point at `i`; an invalid byte reads as itself, one byte long.
fn decodeAt(s: []const u8, i: usize) Cp {
    const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .cp = s[i], .len = 1 };
    if (i + n > s.len) return .{ .cp = s[i], .len = 1 };
    const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return .{ .cp = s[i], .len = 1 };
    return .{ .cp = cp, .len = n };
}

fn cpCount(s: []const u8) usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < s.len) : (n += 1) i += decodeAt(s, i).len;
    return n;
}

/// U+4E00..U+9FFF, the reference's `[一-鿿]`.
pub fn hasCjk(s: []const u8) bool {
    var i: usize = 0;
    while (i < s.len) {
        const c = decodeAt(s, i);
        if (pre.isCjk(c.cp)) return true;
        i += c.len;
    }
    return false;
}

/// Python's `str.isspace` (and so `\s` and `strip()`): Unicode White_Space plus the ASCII separators U+1C..U+1F.
fn isSpace(cp: u21) bool {
    return pre.isWhitespaceCp(cp) or (cp >= 0x1C and cp <= 0x1F);
}

fn strip(s: []const u8) []const u8 {
    var lo: usize = 0;
    while (lo < s.len) {
        const c = decodeAt(s, lo);
        if (!isSpace(c.cp)) break;
        lo += c.len;
    }
    var hi = s.len;
    while (hi > lo) {
        var start = hi - 1;
        while (start > lo and (s[start] & 0xC0) == 0x80) start -= 1;
        if (!isSpace(decodeAt(s, start).cp)) break;
        hi = start;
    }
    return s[lo..hi];
}

// ── duration ──

const Script = enum { cjk, hangul, kana, ethiopic, yi, indic, thai_lao, khmer_myanmar, arabic, hebrew, latin, cyrillic, greek, armenian, georgian, default };

fn scriptWeight(s: Script) f64 {
    return switch (s) {
        .cjk, .ethiopic, .yi => 3.0,
        .hangul => 2.5,
        .kana => 2.2,
        .indic, .khmer_myanmar => 1.8,
        .thai_lao, .arabic, .hebrew => 1.5,
        .latin, .cyrillic, .greek, .armenian, .georgian, .default => 1.0,
    };
}

/// `RuleDurationEstimator.ranges`: the first block whose top is at or above a code point names its script.
const blocks = [_]struct { u21, Script }{
    .{ 0x02AF, .latin }, .{ 0x03FF, .greek }, .{ 0x052F, .cyrillic }, .{ 0x058F, .armenian },
    .{ 0x05FF, .hebrew }, .{ 0x077F, .arabic }, .{ 0x089F, .arabic }, .{ 0x08FF, .arabic },
    .{ 0x097F, .indic }, .{ 0x09FF, .indic }, .{ 0x0A7F, .indic }, .{ 0x0AFF, .indic },
    .{ 0x0B7F, .indic }, .{ 0x0BFF, .indic }, .{ 0x0C7F, .indic }, .{ 0x0CFF, .indic },
    .{ 0x0D7F, .indic }, .{ 0x0DFF, .indic }, .{ 0x0EFF, .thai_lao }, .{ 0x0FFF, .indic },
    .{ 0x109F, .khmer_myanmar }, .{ 0x10FF, .georgian }, .{ 0x11FF, .hangul }, .{ 0x137F, .ethiopic },
    .{ 0x139F, .ethiopic }, .{ 0x13FF, .default }, .{ 0x167F, .default }, .{ 0x169F, .default },
    .{ 0x16FF, .default }, .{ 0x171F, .default }, .{ 0x173F, .default }, .{ 0x175F, .default },
    .{ 0x177F, .default }, .{ 0x17FF, .khmer_myanmar }, .{ 0x18AF, .default }, .{ 0x18FF, .default },
    .{ 0x194F, .indic }, .{ 0x19DF, .indic }, .{ 0x19FF, .khmer_myanmar }, .{ 0x1A1F, .indic },
    .{ 0x1AAF, .indic }, .{ 0x1B7F, .indic }, .{ 0x1BBF, .indic }, .{ 0x1BFF, .indic },
    .{ 0x1C4F, .indic }, .{ 0x1C7F, .indic }, .{ 0x1C8F, .cyrillic }, .{ 0x1CBF, .georgian },
    .{ 0x1CCF, .indic }, .{ 0x1CFF, .indic }, .{ 0x1D7F, .latin }, .{ 0x1DBF, .latin },
    .{ 0x1DFF, .default }, .{ 0x1EFF, .latin }, .{ 0x309F, .kana }, .{ 0x30FF, .kana },
    .{ 0x312F, .cjk }, .{ 0x318F, .hangul }, .{ 0x9FFF, .cjk }, .{ 0xA4CF, .yi },
    .{ 0xA4FF, .default }, .{ 0xA63F, .default }, .{ 0xA69F, .cyrillic }, .{ 0xA6FF, .default },
    .{ 0xA7FF, .latin }, .{ 0xA82F, .indic }, .{ 0xA87F, .default }, .{ 0xA8DF, .indic },
    .{ 0xA8FF, .indic }, .{ 0xA92F, .indic }, .{ 0xA95F, .indic }, .{ 0xA97F, .hangul },
    .{ 0xA9DF, .indic }, .{ 0xA9FF, .khmer_myanmar }, .{ 0xAA5F, .indic }, .{ 0xAA7F, .khmer_myanmar },
    .{ 0xAADF, .indic }, .{ 0xAAFF, .indic }, .{ 0xAB2F, .ethiopic }, .{ 0xAB6F, .latin },
    .{ 0xABBF, .default }, .{ 0xABFF, .indic }, .{ 0xD7AF, .hangul }, .{ 0xFAFF, .cjk },
    .{ 0xFDFF, .arabic }, .{ 0xFE6F, .default }, .{ 0xFEFF, .arabic }, .{ 0xFFEF, .latin },
};

/// `\p{Z}`: space, line and paragraph separators (U+0020 is handled before this).
fn isSeparator(cp: u21) bool {
    return switch (cp) {
        0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// `\p{C}` that can occur in text: controls, format characters (Unicode 15.1), surrogates and private use.
fn isOther(cp: u21) bool {
    return switch (cp) {
        0x00...0x1F, 0x7F...0x9F => true,
        0xAD, 0x600...0x605, 0x61C, 0x6DD, 0x70F, 0x890...0x891, 0x8E2, 0x180E, 0x200B...0x200F, 0x202A...0x202E => true,
        0x2060...0x2064, 0x2066...0x206F, 0xFEFF, 0xFFF9...0xFFFB, 0x110BD, 0x110CD, 0x13430...0x1343F => true,
        0x1BCA0...0x1BCA3, 0x1D173...0x1D17A, 0xE0001, 0xE0020...0xE007F => true,
        0xD800...0xDFFF, 0xE000...0xF8FF, 0xF0000...0xFFFFD, 0x100000...0x10FFFD => true,
        else => false,
    };
}

/// `RuleDurationEstimator._get_char_weight`: Latin letters 1, space 0.2, marks (and the tatweel) 0, punctuation and
/// symbols 0.5, other separators 0.2, numbers 3.5, everything else by its script's block.
/// shortcut: an unassigned code point weighs as punctuation (the reference looks up its block); none are spoken.
fn charWeight(cp: u21) f64 {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return 1.0;
    if (cp == ' ') return 0.2;
    if (cp == 0x640 or pre.isMark(cp)) return 0.0;
    if (isSeparator(cp)) return 0.2;
    if (pre.isDigit(cp)) return 3.5;
    if (!pre.isLetter(cp) and !isOther(cp)) return 0.5;
    for (blocks) |b| if (cp <= b[0]) return scriptWeight(b[1]);
    return if (cp > 0x20000) scriptWeight(.cjk) else scriptWeight(.default);
}

pub fn weight(text: []const u8) f64 {
    var total: f64 = 0;
    var i: usize = 0;
    while (i < text.len) {
        const c = decodeAt(text, i);
        total += charWeight(c.cp);
        i += c.len;
    }
    return total;
}

/// A spoken reference: its text and how many frames it took.
pub const Ref = struct { text: []const u8, frames: f64 };

/// The pace `_estimate_target_tokens` assumes without a reference: "Nice to meet you." in 25 frames.
pub const default_ref: Ref = .{ .text = "Nice to meet you.", .frames = 25 };

/// `estimate_duration` in frames: `text` at `ref`'s pace, an estimate under 50 frames raised along a cube-root curve.
pub fn estimateFrames(text: []const u8, ref: Ref) f64 {
    const ref_w = weight(ref.text);
    if (ref.frames <= 0 or ref_w == 0) return 0;
    const est = weight(text) / (ref_w / ref.frames);
    const low = 50.0;
    return if (est < low) low * std.math.pow(f64, est / low, 1.0 / 3.0) else est;
}

/// `_estimate_target_tokens`: the frames to unmask for `text` at `speed` (after `ref` when one is given).
pub fn targetFrames(text: []const u8, ref: ?Ref, speed: f64) u32 {
    const r = if (ref) |x| (if (x.text.len == 0) default_ref else x) else default_ref;
    var est = estimateFrames(text, r);
    if (speed > 0 and speed != 1.0) est /= speed;
    return @max(1, @as(u32, @intFromFloat(@min(est, 1e9))));
}

// ── prompt text ──

/// `_combine_text`: `ref_text` and `text` joined by one space (each stripped), line breaks dropped, full-width
/// parentheses folded, runs of spaces and tabs collapsed, and whitespace beside a CJK ideograph removed. Owned by `a`.
pub fn combine(a: Allocator, text: []const u8, ref_text: ?[]const u8) ![]u8 {
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(a);
    if (ref_text) |r| if (r.len > 0) {
        try joined.appendSlice(a, strip(r));
        try joined.append(a, ' ');
    };
    try joined.appendSlice(a, strip(text));

    // Line breaks go first, so the spaces on both sides of one collapse together.
    var flat: std.ArrayList(u8) = .empty;
    defer flat.deinit(a);
    var i: usize = 0;
    while (i < joined.items.len) {
        const c = decodeAt(joined.items, i);
        const piece = joined.items[i .. i + c.len];
        i += c.len;
        switch (c.cp) {
            '\r', '\n' => {},
            ' ', '\t' => if (flat.items.len == 0 or flat.items[flat.items.len - 1] != ' ') try flat.append(a, ' '),
            0xFF08 => try flat.append(a, '('),
            0xFF09 => try flat.append(a, ')'),
            else => try flat.appendSlice(a, piece),
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var prev: u21 = 0;
    i = 0;
    while (i < flat.items.len) {
        const c = decodeAt(flat.items, i);
        if (!isSpace(c.cp)) {
            try out.appendSlice(a, flat.items[i .. i + c.len]);
            prev = c.cp;
            i += c.len;
            continue;
        }
        var j = i;
        while (j < flat.items.len) {
            const d = decodeAt(flat.items, j);
            if (!isSpace(d.cp)) break;
            j += d.len;
        }
        const next: u21 = if (j < flat.items.len) decodeAt(flat.items, j).cp else 0;
        if (!pre.isCjk(prev) and !pre.isCjk(next)) try out.appendSlice(a, flat.items[i..j]);
        i = j;
    }
    return out.toOwnedSlice(a);
}

/// The non-verbal tags `_tokenize_with_nonverbal_tags` tokenizes on their own.
const nonverbal = [_][]const u8{
    "laughter",    "sigh",        "confirmation-en", "question-en", "question-ah", "question-oh",         "question-ei",
    "question-yi", "surprise-ah", "surprise-oh",     "surprise-wa", "surprise-yo", "dissatisfaction-hnn",
};

/// The byte range of the first `[tag]` at or after `from`, or null.
pub fn nextTag(text: []const u8, from: usize) ?[2]usize {
    var i = from;
    while (std.mem.indexOfScalarPos(u8, text, i, '[')) |open| : (i = open + 1) {
        for (nonverbal) |tag| {
            const end = open + 1 + tag.len;
            if (end < text.len and text[end] == ']' and std.mem.eql(u8, text[open + 1 .. end], tag)) return .{ open, end + 1 };
        }
    }
    return null;
}

// ── chunks ──

const split_marks = ".,;:!?。，；：！？";
const closing_marks = "\"'“”‘’）]》>」】";

fn isIn(set: []const u8, cp: u21) bool {
    var i: usize = 0;
    while (i < set.len) {
        const c = decodeAt(set, i);
        if (c.cp == cp) return true;
        i += c.len;
    }
    return false;
}

const abbreviations = [_][]const u8{
    "Mr.",  "Mrs.", "Ms.",   "Dr.",   "Prof.", "Sr.",   "Jr.",     "Rev.", "Fr.",  "Hon.", "Pres.", "Gov.", "Capt.",
    "Gen.", "Sen.", "Rep.",  "Col.",  "Maj.",  "Lt.",   "Cmdr.",   "Sgt.", "Cpl.", "Co.",  "Corp.", "Inc.", "Ltd.",
    "Est.", "Dept.", "St.",  "Ave.",  "Blvd.", "Rd.",   "Mt.",     "Ft.",  "No.",  "Jan.", "Feb.",  "Mar.", "Apr.",
    "Aug.", "Sep.", "Sept.", "Oct.",  "Nov.",  "Dec.",  "i.e.",    "e.g.", "vs.",  "Vs.",  "Etc.",  "approx.", "fig.",
    "def.",
};

/// The last whitespace-separated word of `s`.
fn lastWord(s: []const u8) []const u8 {
    const t = strip(s);
    var start = t.len;
    while (start > 0) {
        var b = start - 1;
        while (b > 0 and (t[b] & 0xC0) == 0x80) b -= 1;
        if (isSpace(decodeAt(t, b).cp)) break;
        start = b;
    }
    return t[start..];
}

const Span = struct { lo: usize, hi: usize, n: usize };

/// `chunk_text_punctuation(text, chunk_len, min_chunk_len=3)`: sentences end after `. , ; : ! ?` (and their
/// full-width forms) unless a '.' closes a known abbreviation, a leading mark sticks to the sentence before, sentences
/// merge greedily up to `chunk_len` code points, and a chunk under 3 code points joins its neighbor. The chunks are
/// stripped slices of `text`; the list is owned by `a`.
pub fn chunk(a: Allocator, text: []const u8, chunk_len: usize) ![][]const u8 {
    var sentences: std.ArrayList(Span) = .empty;
    defer sentences.deinit(a);
    var cur: Span = .{ .lo = 0, .hi = 0, .n = 0 };
    var i: usize = 0;
    while (i < text.len) {
        const c = decodeAt(text, i);
        const end = i + c.len;
        defer i = end;
        if (cur.n == 0 and sentences.items.len > 0 and (isIn(split_marks, c.cp) or isIn(closing_marks, c.cp))) {
            const last = &sentences.items[sentences.items.len - 1];
            last.hi = end;
            last.n += 1;
            cur = .{ .lo = end, .hi = end, .n = 0 };
            continue;
        }
        if (cur.n == 0) cur.lo = i;
        cur.hi = end;
        cur.n += 1;
        if (!isIn(split_marks, c.cp)) continue;
        if (c.cp == '.') {
            const word = lastWord(text[cur.lo..cur.hi]);
            var abbr = false;
            for (abbreviations) |ab| abbr = abbr or std.mem.eql(u8, ab, word);
            if (abbr) continue;
        }
        try sentences.append(a, cur);
        cur = .{ .lo = end, .hi = end, .n = 0 };
    }
    if (cur.n > 0) try sentences.append(a, cur);

    var merged: std.ArrayList(Span) = .empty;
    defer merged.deinit(a);
    var acc: Span = .{ .lo = 0, .hi = 0, .n = 0 };
    for (sentences.items) |s| {
        if (acc.n + s.n <= chunk_len) {
            if (acc.n == 0) acc.lo = s.lo;
            acc.hi = s.hi;
            acc.n += s.n;
        } else {
            if (acc.n > 0) try merged.append(a, acc);
            acc = s;
        }
    }
    if (acc.n > 0) try merged.append(a, acc);

    var final: std.ArrayList(Span) = .empty;
    defer final.deinit(a);
    const min_len = 3;
    const first_short = merged.items.len > 0 and merged.items[0].n < min_len;
    for (merged.items, 0..) |m, k| {
        if ((k == 1 and first_short) or (m.n < min_len and final.items.len > 0)) {
            const last = &final.items[final.items.len - 1];
            last.hi = m.hi;
            last.n += m.n;
        } else try final.append(a, m);
    }

    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    for (final.items) |f| {
        const s = strip(text[f.lo..f.hi]);
        if (s.len > 0) try out.append(a, s);
    }
    return out.toOwnedSlice(a);
}

/// The characters `_generate_chunked` sizes a chunk at: `chunk_s` seconds at the text's estimated pace.
pub fn chunkChars(text: []const u8, frames: u32, chunk_s: f64) usize {
    const per_char = @as(f64, @floatFromInt(frames)) / @as(f64, @floatFromInt(@max(1, cpCount(text))));
    return @intFromFloat(@min(chunk_s * frame_rate / per_char, 1e9));
}

// ── voice design ──

/// One voice-design item, in English and/or Chinese, and the category it may appear in once.
const Item = struct { en: ?[]const u8, zh: ?[]const u8, cat: u3 };

const items = [_]Item{
    .{ .en = "male", .zh = "男", .cat = 0 },                       .{ .en = "female", .zh = "女", .cat = 0 },
    .{ .en = "child", .zh = "儿童", .cat = 1 },                    .{ .en = "teenager", .zh = "少年", .cat = 1 },
    .{ .en = "young adult", .zh = "青年", .cat = 1 },              .{ .en = "middle-aged", .zh = "中年", .cat = 1 },
    .{ .en = "elderly", .zh = "老年", .cat = 1 },                  .{ .en = "very low pitch", .zh = "极低音调", .cat = 2 },
    .{ .en = "low pitch", .zh = "低音调", .cat = 2 },              .{ .en = "moderate pitch", .zh = "中音调", .cat = 2 },
    .{ .en = "high pitch", .zh = "高音调", .cat = 2 },             .{ .en = "very high pitch", .zh = "极高音调", .cat = 2 },
    .{ .en = "whisper", .zh = "耳语", .cat = 3 },                  .{ .en = "american accent", .zh = null, .cat = 4 },
    .{ .en = "british accent", .zh = null, .cat = 4 },             .{ .en = "australian accent", .zh = null, .cat = 4 },
    .{ .en = "chinese accent", .zh = null, .cat = 4 },             .{ .en = "canadian accent", .zh = null, .cat = 4 },
    .{ .en = "indian accent", .zh = null, .cat = 4 },              .{ .en = "korean accent", .zh = null, .cat = 4 },
    .{ .en = "portuguese accent", .zh = null, .cat = 4 },          .{ .en = "russian accent", .zh = null, .cat = 4 },
    .{ .en = "japanese accent", .zh = null, .cat = 4 },            .{ .en = null, .zh = "河南话", .cat = 5 },
    .{ .en = null, .zh = "陕西话", .cat = 5 },                     .{ .en = null, .zh = "四川话", .cat = 5 },
    .{ .en = null, .zh = "贵州话", .cat = 5 },                     .{ .en = null, .zh = "云南话", .cat = 5 },
    .{ .en = null, .zh = "桂林话", .cat = 5 },                     .{ .en = null, .zh = "济南话", .cat = 5 },
    .{ .en = null, .zh = "石家庄话", .cat = 5 },                   .{ .en = null, .zh = "甘肃话", .cat = 5 },
    .{ .en = null, .zh = "宁夏话", .cat = 5 },                     .{ .en = null, .zh = "青岛话", .cat = 5 },
    .{ .en = null, .zh = "东北话", .cat = 5 },
};

fn eqlOpt(x: ?[]const u8, y: []const u8) bool {
    return if (x) |s| std.mem.eql(u8, s, y) else false;
}

pub const Instruct = union(enum) {
    /// The normalized instruct (owned), or null for an empty one.
    ok: ?[]u8,
    /// An item no category knows: a slice of the request's string.
    unknown: []const u8,
    dialect_and_accent,
    /// Two items of one category (two genders, two ages, ...).
    same_category,
};

/// `_resolve_instruct`: comma-separated items (`,` or `，`), each lowercased and checked against the voice-design
/// categories; a dialect makes the whole instruct Chinese, an accent English, otherwise `use_zh` (the text holds an
/// ideograph) decides; English items join with ", ", Chinese with "，".
pub fn resolveInstruct(a: Allocator, raw: []const u8, use_zh_text: bool) !Instruct {
    var picked: std.ArrayList(*const Item) = .empty;
    defer picked.deinit(a);
    var lower: std.ArrayList(u8) = .empty;
    defer lower.deinit(a);
    var rest = strip(raw);
    while (true) {
        const comma = std.mem.indexOfScalar(u8, rest, ',');
        const wide = std.mem.indexOf(u8, rest, "，");
        const cut = if (comma == null) wide else if (wide == null) comma else @min(comma.?, wide.?);
        const piece = strip(if (cut) |c| rest[0..c] else rest);
        if (piece.len > 0) {
            lower.clearRetainingCapacity();
            for (piece) |b| try lower.append(a, std.ascii.toLower(b));
            const found = for (&items) |*it| {
                if (eqlOpt(it.en, lower.items) or eqlOpt(it.zh, lower.items)) break it;
            } else null;
            try picked.append(a, found orelse return .{ .unknown = piece });
        }
        const c = cut orelse break;
        rest = rest[c + (if (rest[c] == ',') @as(usize, 1) else "，".len) ..];
    }
    if (picked.items.len == 0) return .{ .ok = null };

    var dialect = false;
    var accent = false;
    var seen: [6]u8 = @splat(0);
    for (picked.items) |it| {
        dialect = dialect or it.cat == 5;
        accent = accent or it.cat == 4;
        seen[it.cat] += 1;
        if (seen[it.cat] > 1) return .same_category;
    }
    if (dialect and accent) return .dialect_and_accent;
    const zh = if (dialect) true else if (accent) false else use_zh_text;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    // Every Chinese form is ideographs, so the separator is Chinese once any item is written in Chinese.
    var any_zh = false;
    for (picked.items) |it| any_zh = any_zh or (zh and it.zh != null);
    for (picked.items, 0..) |it, k| {
        if (k > 0) try out.appendSlice(a, if (any_zh) "，" else ", ");
        try out.appendSlice(a, if (zh) (it.zh orelse it.en.?) else (it.en orelse it.zh.?));
    }
    return .{ .ok = try out.toOwnedSlice(a) };
}

// ── tests ──

const testing = std.testing;

test "omnivoice text: character weights and frame estimates match the reference estimator" {
    // python: RuleDurationEstimator().calculate_total_weight(t), and _estimate_target_tokens at speed 1, 1.5, 0.5.
    const cases = [_]struct { t: []const u8, w: f64, f: [3]u32 }{
        .{ .t = "Hello world.", .w = 10.7, .f = .{ 36, 24, 72 } },
        .{ .t = "Hello, this is a longer sentence that should take a few seconds to say out loud.", .w = 67.0, .f = .{ 118, 79, 237 } },
        .{ .t = "你好，世界！", .w = 13.0, .f = .{ 38, 25, 77 } },
        .{ .t = "नमस्ते दुनिया", .w = 12.8, .f = .{ 38, 25, 76 } },
        .{ .t = "Chào thế giới", .w = 11.4, .f = .{ 36, 24, 73 } },
        .{ .t = "مَرْحَبًا بِالْعَالَم", .w = 18.2, .f = .{ 43, 28, 86 } },
        .{ .t = "Hello 🌍! 42 is fun 🎉", .w = 19.5, .f = .{ 44, 29, 88 } },
        .{ .t = "Zażółć gęślą jaźń.", .w = 15.9, .f = .{ 41, 27, 82 } },
        .{ .t = "こんにちは、元気ですか？", .w = 24.6, .f = .{ 47, 31, 95 } },
        .{ .t = "안녕하세요", .w = 12.5, .f = .{ 38, 25, 76 } },
    };
    for (cases) |c| {
        try testing.expectApproxEqAbs(c.w, weight(c.t), 1e-9);
        try testing.expectEqual(c.f[0], targetFrames(c.t, null, 1.0));
        try testing.expectEqual(c.f[1], targetFrames(c.t, null, 1.5));
        try testing.expectEqual(c.f[2], targetFrames(c.t, null, 0.5));
    }
    try testing.expectEqual(@as(u32, 1), targetFrames("", null, 1.0));
}

test "omnivoice text: combine joins, flattens and drops the spaces beside ideographs" {
    const a = testing.allocator;
    const cases = [_]struct { t: []const u8, r: ?[]const u8, want: []const u8 }{
        .{ .t = "  Hello \t  world \r\n again ", .r = null, .want = "Hello world again" },
        .{ .t = "你好 世界 ok", .r = null, .want = "你好世界ok" },
        .{ .t = "（注意）this", .r = " Before. ", .want = "Before. (注意)this" },
        .{ .t = "a\n\nb", .r = "", .want = "ab" },
    };
    for (cases) |c| {
        const got = try combine(a, c.t, c.r);
        defer a.free(got);
        try testing.expectEqualStrings(c.want, got);
    }
}

test "omnivoice text: non-verbal tags are found whole, not by prefix" {
    const t = "Ha [laugh] then [laughter] and [sigh]";
    const first = nextTag(t, 0).?;
    try testing.expectEqualStrings("[laughter]", t[first[0]..first[1]]);
    const second = nextTag(t, first[1]).?;
    try testing.expectEqualStrings("[sigh]", t[second[0]..second[1]]);
    try testing.expect(nextTag(t, second[1]) == null);
}

test "omnivoice text: chunks split at punctuation, keep abbreviations and merge to the target length" {
    const a = testing.allocator;
    const once = "First sentence here. Second one, with a comma! Mr. Smith went to Washington. Is it 3:30? Yes; it is. ";
    const long = once ++ once ++ once;
    const got = try chunk(a, long, 60);
    defer a.free(got);
    // python: chunk_text_punctuation(long, 60, 3)
    const want = [_][]const u8{ "First sentence here. Second one, with a comma!", "Mr. Smith went to Washington. Is it 3:30? Yes; it is." };
    try testing.expectEqual(@as(usize, 6), got.len);
    for (got, 0..) |g, k| try testing.expectEqualStrings(want[k % 2], g);

    const zh = try chunk(a, "你好。今天天气很好，我们去公园吧！好的。", 8);
    defer a.free(zh);
    const want_zh = [_][]const u8{ "你好。", "今天天气很好，", "我们去公园吧！", "好的。" };
    try testing.expectEqual(want_zh.len, zh.len);
    for (zh, want_zh) |g, w| try testing.expectEqualStrings(w, g);
}

test "omnivoice text: voice-design instructs normalize to one language and refuse by name" {
    const a = testing.allocator;
    const ok = [_]struct { raw: []const u8, zh: bool, want: []const u8 }{
        .{ .raw = "Female, Young Adult, high pitch", .zh = false, .want = "female, young adult, high pitch" },
        .{ .raw = "female，low pitch", .zh = true, .want = "女，低音调" },
        .{ .raw = "男，四川话", .zh = false, .want = "男，四川话" },
        .{ .raw = "male, british accent", .zh = true, .want = "male, british accent" },
        .{ .raw = " whisper , ", .zh = false, .want = "whisper" },
    };
    for (ok) |c| {
        const r = try resolveInstruct(a, c.raw, c.zh);
        defer if (r.ok) |s| a.free(s);
        try testing.expectEqualStrings(c.want, r.ok.?);
    }
    try testing.expectEqualStrings("robot", (try resolveInstruct(a, "male, robot", false)).unknown);
    try testing.expect((try resolveInstruct(a, "male, female", false)) == .same_category);
    try testing.expect((try resolveInstruct(a, "四川话, indian accent", false)) == .dialect_and_accent);
    try testing.expect((try resolveInstruct(a, " , ", false)).ok == null);
}
